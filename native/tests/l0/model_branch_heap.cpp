#include "common/test_support.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void add_bf16(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c, float val) {
  std::vector<__nv_bfloat16> vals(std::size_t(r) * std::size_t(c), __float2bfloat16(val));
  std::vector<std::byte> raw(vals.size() * sizeof(__nv_bfloat16));
  std::memcpy(raw.data(), vals.data(), raw.size());
  out.push_back({name, Dtype::bf16, {r, c}, std::move(raw)});
}

void add_alpha_f32(std::vector<TensorBuf>& out, const std::string& name, float value) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, Dtype::f32, {}, std::move(b)});
}

void write_blocks_only_lora(const fs::path& path, const std::vector<lora::Linear>& linears) {
  constexpr std::int64_t k_rank = 8;
  std::vector<TensorBuf> bufs;
  auto add_target = [&](std::size_t idx, const std::string& prefix, float val) {
    require(idx < linears.size(), "linear index out of range");
    const lora::Linear& lin = linears[idx];
    add_bf16(bufs, prefix + ".lora_down.weight", k_rank, lin.cols, val);
    add_bf16(bufs, prefix + ".lora_up.weight", lin.rows, k_rank, val);
    add_alpha_f32(bufs, prefix + ".alpha", float(k_rank));
  };
  add_target(0u * 4u + 0u, "lora_unet_blocks_0_attn_qkv_proj", 0.02f);
  add_target(10u * 4u + 1u, "lora_unet_blocks_10_attn_out_proj", 0.03f);
  add_target(49u * 4u + 3u, "lora_unet_blocks_49_mlp_fc2", 0.04f);

  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs)
    views.push_back({b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  write_safetensors(path, views);
}

void verify_attach(model::Model& m, const lora::Stack& stack, cudaStream_t stream, int resident_blocks) {
  m.resident_blocks = resident_blocks;
  model::attach_branches(m, stack, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::size_t gran = m.branch_heap.granularity();
  require(gran > 0, "branch_heap granularity must be initialized for blocks-only branch LoRA");
  require(m.weights.branch_non_block_bytes == 0, "blocks-only branch LoRA must have 0 non-block bytes");
  require(m.branch_resident_blocks == resident_blocks, "branch_resident_blocks mismatch");

  for (int b : {0, 10, 49}) {
    require(m.weights.branch_block_bytes[b] > 0, "targeted block must have non-zero branch_block_bytes");
    require((m.weights.branch_block_offset[b] % gran) == 0, "branch_block_offset must align to VMM granularity");
  }
  require(m.weights.block_span[0].branch_bytes[0] > 0, "block 0 qkv branch_bytes must be non-zero");
  require(m.weights.block_span[10].branch_bytes[1] > 0, "block 10 out branch_bytes must be non-zero");
  require(m.weights.block_span[49].branch_bytes[3] > 0, "block 49 fc2 branch_bytes must be non-zero");
  require(!m.weights.blocks[0].branch[0].empty(), "block 0 qkv branch factors must be bound");
  require(!m.weights.blocks[10].branch[1].empty(), "block 10 out branch factors must be bound");
  require(!m.weights.blocks[49].branch[3].empty(), "block 49 fc2 branch factors must be bound");
  if (resident_blocks < model::block_count) {
    require(m.branch_heap.has_host(), "non-resident branch blocks must reserve host shadow");
  }
}

void test_heap_ensure_granularity() {
  Heap heap;
  require(heap.granularity() == 0, "fresh Heap starts with granularity == 0");
  const std::size_t g1 = heap.ensure_granularity();
  require(g1 > 0 && heap.granularity() == g1, "ensure_granularity reserves VA and populates granularity");
  heap.release_va();
  require(heap.granularity() == 0, "release_va resets granularity to 0");
  const std::size_t g2 = heap.ensure_granularity();
  require(g2 == g1, "ensure_granularity after release_va restores granularity");
  heap.release_va();
}

void test_blocks_only_branch_attach() {
  const check::ScratchDir tmp("model_branch_heap");
  const std::vector<lora::Linear> linears = model::linears();
  const fs::path lora_path = tmp.dir / "blocks_only_branch.safetensors";
  write_blocks_only_lora(lora_path, linears);
  const std::vector<lora::File> files = {{lora_path, 1.0f, lora::Apply::branch}};
  const lora::Stack stack = lora::open(files, linears, model::lora_policy());

  auto stream = gpu::Stream::create(false, true);
  for (int res : {0, 10, 50}) {
    model::Model fresh;
    verify_attach(fresh, stack, stream.get(), res);
    model::clear_branches(fresh, true);
    require(fresh.branch_heap.granularity() == 0, "clear_branches(release_va=true) releases branch_heap VA");
    verify_attach(fresh, stack, stream.get(), res);
    model::clear_branches(fresh, true);
  }
}

}

int main() {
  return test_gpu::run("model_branch_heap", [] {
    test_gpu::VramScope vram;
    test_heap_ensure_granularity();
    test_blocks_only_branch_attach();
  });
}
