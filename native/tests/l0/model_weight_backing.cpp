#include "common/gpu_support.h"
#include "core/check.h"
#include "core/os.h"
#include "core/spill_file_cuda.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/lora_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace tela;

namespace {

constexpr int side = 64, rank = 8;
constexpr std::size_t elements = side * side, bytes = elements * sizeof(std::uint16_t);
const lora::Linear lin{"diffusion_model.blocks.0.mlp.fc1", side, side};
const std::string key = "blocks.0.mlp.fc1.weight";

using Tensors = std::vector<std::pair<std::string, TensorView>>;
TensorView view(const std::vector<std::uint16_t>& data, Dtype type, int rows, int cols) {
  return {type, {rows, cols}, reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(data[0])};
}

void check_weights(const std::filesystem::path& base, const Safetensors* overlay, const lora::Stack& stack,
                   bool borrowed, std::uint16_t first_half, std::uint16_t second_half) {
  auto owner = std::make_shared<Safetensors>(base);
#ifndef _WIN32
  borrowed = false;
#endif
  Heap heap, scratch;
  heap.alloc(256);
  heap.align_granularity();
  const std::size_t start = heap.used();
  heap.reserve_host(start + 256 + bytes);
  model::detail::Load load{.path = base, .file = *owner, .stack = stack, .heap = heap, .stream = nullptr,
                           .checkpoint_owner = owner, .root = "", .overlay_path = overlay ? &overlay->path() : nullptr,
                           .overlay = overlay};
  const std::size_t factors = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
  if (!stack.files.empty()) check::require(factors > 0, "fold fixture must bind to the tested linear");
  load.block_host_direct = factors == 0;
  load.block_base_offset = start;
  load.block_stage_bytes = 256 + bytes;
  if (factors) {
    load.block_stage = static_cast<std::byte*>(scratch.alloc(load.block_stage_bytes));
    load.stage = scratch.alloc(bytes);
    load.values = static_cast<float*>(scratch.alloc(elements * sizeof(float)));
    load.factors = scratch.alloc(factors);
  }
  load.alloc(256);
  const auto loaded = model::detail::load_linear(load, lin, linear::Format::bf16);
  check::require(heap.borrowed_bytes() == (borrowed ? bytes : 0), "unexpected checkpoint alias");
  std::vector<std::uint16_t> result(elements);
  if (factors) {
    CUDA_CHECK(cudaMemcpy(result.data(), loaded.codes, bytes, cudaMemcpyDeviceToHost));
  } else {
    const auto copies = heap.host_copies(start + 256, bytes);
    check::require(copies.size() == 1 && (copies.front().file != nullptr) == borrowed, "unexpected heap backing");
    if (borrowed) check::require(copies.front().host == owner->at(key).data, "must alias checkpoint payload");
    std::memcpy(result.data(), copies.front().host, bytes);
  }
  for (std::size_t i = 0; i < elements; ++i)
    check::require(result[i] == (i < elements / 2 ? first_half : second_half), "wrong BF16 output bytes");
}

void check_failed_reload(const std::filesystem::path& checkpoint) {
  model::Model model;
  auto file = std::make_shared<os::MappedFile>(checkpoint);
  std::weak_ptr<os::MappedFile> owner = file;
  model.heap.alloc_unmapped(1, 256, std::move(file));
  model.stream_pieces.slot_bytes = 1;
  model.stream_pieces.copies.push_back(model.heap.host_copies(0, 1));
  const auto error = check::error_of([&] { model::load(model, checkpoint, {}, nullptr, {}); });
  check::require(error.find("blocks.0.attn.qkv_proj.weight") != std::string::npos, error);
  check::require(owner.expired() && model.heap.used() == 0, "reload must have reset the old heap");
  check::require(model.stream_pieces.copies.empty() && model.stream_pieces.slot_bytes == 0,
                 "failed reload retained old file-backed pieces");
}

void check_int8_and_spill_backing() {
  const auto i8_base = check::scratch("backing_int8.safetensors");
  constexpr int i_rows = 64, i_cols = 256;
  const lora::Linear i8_lin{"diffusion_model.blocks.0.mlp.fc1", i_rows, i_cols};
  std::vector<std::uint16_t> bf_data(std::size_t(i_rows) * i_cols, 0x3f80);
  write_safetensors(i8_base, Tensors{{key, view(bf_data, Dtype::bf16, i_rows, i_cols)}});
  {
    auto owner = std::make_shared<Safetensors>(i8_base);
    Heap heap, scratch;
    const std::size_t q_bytes = linear::weight_bytes(linear::Format::int8, i_rows, i_cols);
    const std::size_t s_bytes = std::size_t(i_rows) * sizeof(float);
    const std::size_t stage_bytes = round_up(q_bytes, std::size_t(256)) + round_up(s_bytes, std::size_t(256)) + 512;
    heap.alloc(256);
    heap.align_granularity();
    const std::size_t start = heap.used();
    heap.reserve_host(start + stage_bytes);
    model::detail::Load load{.path = i8_base, .file = *owner, .stack = {}, .heap = heap, .stream = nullptr,
                             .checkpoint_owner = owner, .root = ""};
    load.block_host_direct = false;
    load.block_base_offset = start;
    load.block_stage_bytes = stage_bytes;
    load.block_stage = static_cast<std::byte*>(scratch.alloc(stage_bytes));
    load.stage = scratch.alloc(bf_data.size() * 2);
    load.values = static_cast<float*>(scratch.alloc(bf_data.size() * sizeof(float)));
    load.alloc(256);
    const auto loaded = model::detail::load_linear(load, i8_lin, linear::Format::int8);
    check::require(loaded.codes != nullptr && loaded.scale != nullptr && loaded.rows == i_rows && loaded.cols == i_cols,
                   "Format::int8 load_linear must populate codes and scale");
    test_gpu::DeviceBuf<float> d_deq(bf_data.size());
    linear::int8::dequantize_weight(loaded, d_deq.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (float v : d_deq.download()) check::require(std::fabs(v - 1.0f) < 0.02f, "Format::int8 dequant mismatch");
  }
  std::filesystem::remove(i8_base);

  const check::ScratchDir spill_root("backing_spill");
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  try {
    constexpr std::size_t k_layer_bytes = 64 * 1024;
    LayerTable tbl = LayerTable::open(k_layer_bytes, 2, spill_root.dir);
    check::require(tbl.spilled(), "LayerTable must spill under 1-byte RAM budget");
    std::vector<std::byte> pat0(k_layer_bytes), pat1(k_layer_bytes);
    for (std::size_t i = 0; i < k_layer_bytes; ++i) {
      pat0[i] = static_cast<std::byte>((i * 31u + 7u) & 0xffu);
      pat1[i] = static_cast<std::byte>((i * 17u + 13u) & 0xffu);
    }
    std::memcpy(tbl.stage(0), pat0.data(), k_layer_bytes);
    tbl.commit(0);
    tbl.commit(1, pat1.data());
    const ByteSource s0 = tbl.source(0), s1 = tbl.source(1);
    check::require(s0.bytes == k_layer_bytes && s1.bytes == k_layer_bytes && s0.file != nullptr && s1.file != nullptr,
                   "spilled LayerTable sources must be file-backed");
    check::require(std::memcmp(s0.ptr(), pat0.data(), k_layer_bytes) == 0 &&
                       std::memcmp(s1.ptr(), pat1.data(), k_layer_bytes) == 0,
                   "spilled LayerTable payload mismatch");
  } catch (...) {
    os::set_host_ram_budget_bytes(0);
    throw;
  }
  os::set_host_ram_budget_bytes(0);
  std::size_t leftover = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(spill_root.dir))
    if (entry.is_regular_file()) ++leftover;
  check::require(leftover == 0, "spilled LayerTable left " + std::to_string(leftover) + " files behind");
}

}

int main() {
  return test_gpu::run("model_weight_backing", [] {
    const auto base = check::scratch("backing_base.safetensors");
    const auto alt = check::scratch("backing_overlay.safetensors");
    const auto lora_path = check::scratch("backing_fold.safetensors");
    std::vector<std::uint16_t> data(elements, 0x3f80);
    write_safetensors(base, Tensors{{key, view(data, Dtype::bf16, side, side)}});
    check_failed_reload(base);
    check_weights(base, nullptr, {}, true, 0x3f80, 0x3f80);

    std::fill_n(data.begin(), elements / 2, 0x4000);
    write_safetensors(alt, Tensors{{"transformer_blocks.0.ff.net.0.proj.weight", view(data, Dtype::bf16, side, side)}});
    {
      const Safetensors overlay(alt);
      check_weights(base, &overlay, {}, false, 0x3f80, 0x4000);
    }

    const std::vector<std::uint16_t> ab(rank * side, 0x3f80);
    write_safetensors(lora_path, Tensors{{"blocks.0.mlp.fc1.lora_A.weight", view(ab, Dtype::bf16, rank, side)},
                                        {"blocks.0.mlp.fc1.lora_B.weight", view(ab, Dtype::bf16, side, rank)}});
    check_weights(base, nullptr, lora::open(std::array{lora::File{lora_path, 1.f, lora::Apply::fold}},
                                           std::span(&lin, 1), model::lora_policy()), false, 0x4110, 0x4110);

    std::fill(data.begin(), data.end(), 0x4200);
    write_safetensors(base, Tensors{{key, view(data, Dtype::f16, side, side)}});
    check_weights(base, nullptr, {}, false, 0x4040, 0x4040);
    for (const auto& file : {base, alt, lora_path}) std::filesystem::remove(file);
    check_int8_and_spill_backing();
  });
}
