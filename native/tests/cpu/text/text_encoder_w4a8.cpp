#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace te = tela::text_encoder;
namespace fs = std::filesystem;
using check::require;

void check_slot_layout_and_views() {
  const te::Config cfg = te::Config::qwen3vl_32b();
  const std::size_t i8_bytes = te::layer_slot_bytes(te::WeightPrecision::int8, cfg);
  const std::size_t w4_bytes = te::layer_slot_bytes(te::WeightPrecision::int4, cfg);
  const std::size_t g256_r0 = te::layer_slot_bytes(te::WeightPrecision::w4a8, cfg, 256, 0, true);
  const std::size_t g256_r32 = te::layer_slot_bytes(te::WeightPrecision::w4a8, cfg, 256, 32, true);
  const std::size_t g128_r32 = te::layer_slot_bytes(te::WeightPrecision::w4a8, cfg, 128, 32, true);
  require(g256_r0 < g256_r32 && g256_r32 < g128_r32, "W4A8 slot bytes must grow with rank and finer group size");
  require(g128_r32 < w4_bytes && w4_bytes < i8_bytes, "W4A8 slot bytes must stay below W4A16 and INT8");

  std::vector<std::byte> dummy(g256_r32);
  const te::LayerW4A8 l = te::layer_w4a8_at(dummy.data(), 256, 32, true, true, cfg);
  require(l.qkv.rows == cfg.qkv_rows() && l.qkv.cols == cfg.hidden && l.qkv.group_size == 256 && l.qkv.rank == 32,
          "qkv W4A8 view mismatch");
  require(l.o.rows == cfg.hidden && l.o.cols == cfg.q_dim(), "o W4A8 view mismatch");
  require(l.gate_up.rows == 2 * cfg.ffn && l.gate_up.cols == cfg.hidden, "gate_up W4A8 view mismatch");
  require(l.down.rows == cfg.hidden && l.down.cols == cfg.ffn, "down W4A8 view mismatch");
  require(l.qkv.codes != nullptr && l.qkv.w_scale != nullptr && l.qkv.lora_up != nullptr &&
              l.qkv.lora_down != nullptr && l.qkv.smooth_scale != nullptr,
          "W4A8 r=32 smooth pointers must be populated");
  require(l.ln1 != nullptr && l.ln2 != nullptr && l.q_norm != nullptr && l.k_norm != nullptr,
          "W4A8 norm pointers must be populated");

  const te::LayerW4A8 l0 = te::layer_w4a8_at(dummy.data(), 256, 0, false, true, cfg);
  require(l0.qkv.rank == 0 && l0.qkv.lora_up == nullptr && l0.qkv.lora_down == nullptr &&
              l0.qkv.smooth_scale == nullptr,
          "W4A8 r=0 no-smooth optional pointers must be null");

  const std::size_t vram_w4a8 = te::estimate_vram_bytes(te::WeightPrecision::w4a8, 512, 0, 0, 0, false);
  const std::size_t vram_w4a16 = te::estimate_vram_bytes(te::WeightPrecision::int4, 512, 0, 0, 0, false);
  const std::size_t vram_i8 = te::estimate_vram_bytes(te::WeightPrecision::int8, 512, 0, 0, 0, false);
  require(vram_w4a8 < vram_w4a16 && vram_w4a8 < vram_i8,
          "W4A8 VRAM estimate must beat both W4A16 (unpack scratch) and INT8");
  std::printf("  slot_mb: int8=%.2f w4a16=%.2f w4a8(g256,r0)=%.2f w4a8(g256,r32)=%.2f w4a8(g128,r32)=%.2f\n",
              double(i8_bytes) / 1048576.0, double(w4_bytes) / 1048576.0, double(g256_r0) / 1048576.0,
              double(g256_r32) / 1048576.0, double(g128_r32) / 1048576.0);
}

void check_checkpoint_detection() {
  check::ScratchDir scratch("qwen3vl_w4a8_detect");
  const fs::path& dir = scratch.dir;
  const fs::path i8_path = dir / "mock_i8.safetensors";
  const fs::path w4_path = dir / "mock_w4.safetensors";

  const std::vector<std::uint8_t> small(64, 0);
  const TensorView tv_bf16{Dtype::bf16, {4}, reinterpret_cast<const std::byte*>(small.data()), 8};
  const TensorView tv_u8{Dtype::u8, {4}, reinterpret_cast<const std::byte*>(small.data()), 4};
  const TensorView tv_f16{Dtype::f16, {4}, reinterpret_cast<const std::byte*>(small.data()), 8};

  {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight", tv_bf16},
        {"model.layers.0.input_layernorm.weight", tv_bf16},
        {"visual.patch_embed.proj.weight", tv_bf16},
    };
    write_safetensors(i8_path, tensors);
    const Safetensors st(i8_path);
    require(te::is_qwen3vl_checkpoint(st), "INT8 mock must detect as Qwen3-VL");
    require(!te::is_w4a8_checkpoint(st), "INT8 mock must not detect as W4A8");
  }
  {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight", tv_u8},
        {"model.layers.0.input_layernorm.weight", tv_bf16},
        {"visual.patch_embed.proj.weight", tv_bf16},
        {"model.layers.0.self_attn.qkv_proj.q_weight", tv_u8},
        {"model.layers.0.self_attn.qkv_proj.w_scale", tv_f16},
    };
    write_safetensors(w4_path, tensors);
    const Safetensors st(w4_path);
    require(te::is_qwen3vl_checkpoint(st), "W4A8 mock must detect as Qwen3-VL");
    require(te::is_w4a8_checkpoint(st), "W4A8 mock must detect as W4A8");
  }
}

void check_embed_i8_scale_shapes_and_auto_pick() {
  check::ScratchDir scratch("qwen3vl_embed_scale");
  const fs::path& dir = scratch.dir;
  fs::create_directories(dir / "text_encoders");

  const auto touch = [](const fs::path& p) {
    std::ofstream f(p, std::ios::binary);
    f << "x";
  };
  require(model::find_default_text_encoder(dir) == model::k_text_int8_file,
          "empty models dir must fall back to INT8 filename");
  const fs::path i8_file = dir / "text_encoders" / model::k_text_int8_file;
  touch(i8_file);
  require(model::find_default_text_encoder(dir) == i8_file, "INT8-only models dir must pick INT8");
  const fs::path w4_file = dir / "text_encoders" / model::k_text_w4a8_file;
  touch(w4_file);
  require(model::find_default_text_encoder(dir) == w4_file, "installed W4A8 must take priority over INT8");

  const fs::path root_tela = dir / "root_tela";
  const fs::path root_comfy = dir / "root_comfy";
  fs::create_directories(root_tela / "text_encoders");
  fs::create_directories(root_comfy / "text_encoders");
  const parse::ModelRoot roots[2] = {{root_tela, "tela"}, {root_comfy, "comfyui"}};
  const fs::path tela_i8 = root_tela / "text_encoders" / model::k_text_int8_file;
  const fs::path comfy_w4 = root_comfy / "text_encoders" / model::k_text_w4a8_file;
  const fs::path tela_w4 = root_tela / "text_encoders" / model::k_text_w4a8_file;
  touch(tela_i8);
  require(model::find_default_text_encoder(roots) == tela_i8, "multi-root INT8-only must pick tela root");
  touch(comfy_w4);
  require(model::find_default_text_encoder(roots) == comfy_w4, "W4A8 in comfyui root must beat INT8 in tela root");
  touch(tela_w4);
  require(model::find_default_text_encoder(roots) == tela_w4, "W4A8 in tela root must beat W4A8 in comfyui root");

  const te::Config cfg = te::Config::qwen3vl_32b();
  const fs::path tok_dir = check::repo("native/assets/qwen2-tokenizer");
  const std::vector<std::int8_t> embed_codes(std::size_t(4) * cfg.hidden, 10);
  const float scalar_scale = 0.05f;
  const std::vector<float> row_scales = {0.01f, 0.02f, 0.03f, 0.04f};
  const std::vector<float> bad_scales = {0.01f, 0.02f};

  auto write_embed_only = [&](const fs::path& p, const std::vector<std::int64_t>& scale_shape, const float* scale_ptr,
                              std::size_t scale_count) {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight",
         {Dtype::i8, {4, cfg.hidden}, reinterpret_cast<const std::byte*>(embed_codes.data()), embed_codes.size()}},
        {"model.embed_tokens.weight_scale",
         {Dtype::f32, scale_shape, reinterpret_cast<const std::byte*>(scale_ptr), scale_count * sizeof(float)}},
    };
    write_safetensors(p, tensors);
  };

  const fs::path scalar_0d = dir / "embed_scalar_0d.safetensors";
  const fs::path scalar_1d = dir / "embed_scalar_1d.safetensors";
  const fs::path per_row = dir / "embed_per_row.safetensors";
  const fs::path bad_row = dir / "embed_bad_scale.safetensors";
  write_embed_only(scalar_0d, {}, &scalar_scale, 1);
  write_embed_only(scalar_1d, {1}, &scalar_scale, 1);
  write_embed_only(per_row, {4, 1}, row_scales.data(), row_scales.size());
  write_embed_only(bad_row, {2, 1}, bad_scales.data(), bad_scales.size());

  const auto expect_past_embed = [&](const fs::path& p, const char* label) {
    const std::string err = check::error_of([&] {
      (void)te::open(p, tok_dir, te::OpenOptions{.precision = te::WeightPrecision::int8});
    });
    require(!err.empty(), std::string(label) + ": incomplete checkpoint must still fail downstream");
    require(err.find("embed_tokens") == std::string::npos,
            std::string(label) + ": valid INT8 embed_tokens rejected: " + err);
  };
  expect_past_embed(scalar_0d, "scalar [] scale");
  expect_past_embed(scalar_1d, "scalar [1] scale");
  expect_past_embed(per_row, "per-row [vocab, 1] scale");

  const std::string bad_err = check::error_of([&] {
    (void)te::open(bad_row, tok_dir, te::OpenOptions{.precision = te::WeightPrecision::int8});
  });
  require(bad_err.find("embed_tokens.weight_scale") != std::string::npos,
          "mismatched embed_tokens.weight_scale must fail validation, got: " + bad_err);
}

void check_w4_tight_ram_spill_and_cache_mmap() {
  const fs::path root = check::disk_scratch("qwen3vl_w4_spill_test_" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  struct RootCleanup {
    fs::path dir;
    ~RootCleanup() noexcept {
      std::error_code rm_ec;
      fs::remove_all(dir, rm_ec);
    }
  } root_cleanup{root};

  const fs::path ckpt_path = root / "tiny_w4.safetensors";
  const fs::path spill_dir = root / "spill";
  const fs::path cache_dir = root / "cache";

  te::Config cfg{};
  cfg.hidden = 64;
  cfg.layers = 2;
  cfg.q_heads = 2;
  cfg.kv_heads = 1;
  cfg.head_dim = 32;
  cfg.ffn = 128;
  cfg.vocab = 16;
  cfg.has_qk_norm = true;
  cfg.has_final_norm = false;

  std::vector<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_i8 = [&](const std::string& name, int rows, int cols, std::uint32_t seed) {
    std::vector<std::byte> buf(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < buf.size(); ++i) {
      buf[i] = static_cast<std::byte>(static_cast<std::int8_t>(((i * 37u + seed) % 127u) - 63));
    }
    backing.push_back(std::move(buf));
    tensors.push_back({name, {Dtype::i8, {rows, cols}, backing.back().data(), backing.back().size()}});
    std::vector<std::byte> sbuf(static_cast<std::size_t>(rows) * sizeof(float));
    auto* sp = reinterpret_cast<float*>(sbuf.data());
    for (int r = 0; r < rows; ++r) sp[r] = 0.01f + 0.001f * float((r + seed) % 8);
    backing.push_back(std::move(sbuf));
    tensors.push_back({name + "_scale", {Dtype::f32, {rows, 1}, backing.back().data(), backing.back().size()}});
  };
  auto add_bf16 = [&](const std::string& name, int n, std::uint32_t seed) {
    std::vector<std::byte> buf(static_cast<std::size_t>(n) * sizeof(__nv_bfloat16));
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(buf.data());
    for (int i = 0; i < n; ++i) ptr[i] = __float2bfloat16(0.5f + 0.01f * float((i + seed) % 16));
    backing.push_back(std::move(buf));
    tensors.push_back({name, {Dtype::bf16, {n}, backing.back().data(), backing.back().size()}});
  };

  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_i8(p + "self_attn.q_proj.weight", cfg.q_dim(), cfg.hidden, static_cast<std::uint32_t>(l * 10 + 1));
    add_i8(p + "self_attn.k_proj.weight", cfg.kv_dim(), cfg.hidden, static_cast<std::uint32_t>(l * 10 + 2));
    add_i8(p + "self_attn.v_proj.weight", cfg.kv_dim(), cfg.hidden, static_cast<std::uint32_t>(l * 10 + 3));
    add_i8(p + "self_attn.o_proj.weight", cfg.hidden, cfg.q_dim(), static_cast<std::uint32_t>(l * 10 + 4));
    add_i8(p + "mlp.gate_proj.weight", cfg.ffn, cfg.hidden, static_cast<std::uint32_t>(l * 10 + 5));
    add_i8(p + "mlp.up_proj.weight", cfg.ffn, cfg.hidden, static_cast<std::uint32_t>(l * 10 + 6));
    add_i8(p + "mlp.down_proj.weight", cfg.hidden, cfg.ffn, static_cast<std::uint32_t>(l * 10 + 7));
    add_bf16(p + "input_layernorm.weight", cfg.hidden, static_cast<std::uint32_t>(l * 10 + 8));
    add_bf16(p + "post_attention_layernorm.weight", cfg.hidden, static_cast<std::uint32_t>(l * 10 + 9));
    add_bf16(p + "self_attn.q_norm.weight", cfg.head_dim, static_cast<std::uint32_t>(l * 10 + 10));
    add_bf16(p + "self_attn.k_norm.weight", cfg.head_dim, static_cast<std::uint32_t>(l * 10 + 11));
  }
  write_safetensors(ckpt_path, tensors);

  const check::EnvGuard env_guard("TELA_CACHE", cache_dir.string());
  struct RamBudgetGuard {
    ~RamBudgetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } ram_budget_guard;

  const Safetensors st(ckpt_path);

  const fs::path blocked_cache = root / "blocked_cache_file";
  { std::ofstream(blocked_cache) << "x"; }
  os::set_env("TELA_CACHE", blocked_cache.string().c_str());
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  te::Host spilled = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(spilled.data() == nullptr && spilled.store.spilled(), "unwritable-cache tight-RAM load_w4 spills via LayerTable");
  require(spilled.pieces.copies.size() == static_cast<std::size_t>(cfg.layers), "tight-RAM load_w4 piece count");
  os::set_env("TELA_CACHE", cache_dir.string().c_str());
  te::Host streamed = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(!streamed.store && streamed.data() == nullptr && streamed.mapped_files.size() == 1,
          "tight-RAM load_w4 streams directly into PackedLayerCache and mmaps it");
  streamed = {};

  os::set_host_ram_budget_bytes(std::size_t(64) << 30);
  te::Host ram_host = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(ram_host.store && !ram_host.store.spilled() && ram_host.data() != nullptr,
          "roomy-RAM load_w4 populates LayerTable RAM and writes W4 cache");

  for (int l = 0; l < cfg.layers; ++l) {
    const Copy& c_sp = spilled.pieces.copies[static_cast<std::size_t>(l)][0];
    const Copy& c_ram = ram_host.pieces.copies[static_cast<std::size_t>(l)][0];
    require(c_sp.file != nullptr && c_sp.bytes == c_ram.bytes, "spilled layer piece size matches RAM piece");
    require(std::memcmp(c_sp.host, c_ram.host, c_sp.bytes) == 0, "spilled W4 layer bytes match RAM bit-for-bit");
  }

  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  te::Host cached = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(!cached.store && cached.data() == nullptr && cached.mapped_files.size() == 1,
          "tight-RAM load_w4 hits W4CacheHeader mmap cache with zero spill session");
  for (int l = 0; l < cfg.layers; ++l) {
    const Copy& c_hit = cached.pieces.copies[static_cast<std::size_t>(l)][0];
    const Copy& c_ram = ram_host.pieces.copies[static_cast<std::size_t>(l)][0];
    require(c_hit.file != nullptr && c_hit.bytes == c_ram.bytes, "cached mmap piece size matches RAM piece");
    require(std::memcmp(c_hit.host, c_ram.host, c_hit.bytes) == 0, "W4CacheHeader mmap piece matches RAM bit-for-bit");
  }

  spilled = {};
  cached = {};
  ram_host = {};
}

}

int main() {
  return check::run("text_encoder_w4a8", [] {
    check_slot_layout_and_views();
    check_checkpoint_detection();
    check_embed_i8_scale_shapes_and_auto_pick();
    check_w4_tight_ram_spill_and_cache_mmap();
  });
}
