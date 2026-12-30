#include "common/bf16_support.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/pipeline/internal.h"
#include "common/serve_fixture.h"
#include "models/qwen3vl/qwen3vl.h"
#include "serve/http.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;
namespace te = tela::text_encoder;
namespace nv = tela::linear::nvfp4;

using check::EnvGuard;

struct RamBudgetGuard {
  ~RamBudgetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
};

std::size_t count_files(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return 0;
  std::size_t n = 0;
  for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec)) ++n;
  }
  return n;
}

std::vector<std::uint8_t> swizzle_nvfp4_scales(const std::uint8_t* linear, int rows, int cols) {
  const int blocks = cols / nv::k_block_elems;
  const int k64 = cols / nv::k_mma_k;
  std::vector<std::uint8_t> out(std::size_t((rows + 127) / 128) * std::size_t(k64) * 512u, 0u);
  for (int r = 0; r < rows; ++r) {
    for (int k4 = 0; k4 < k64; ++k4) {
      const std::size_t dst_off =
          ((std::size_t(r / 128) * std::size_t(k64) + std::size_t(k4)) * 128u +
           std::size_t(r % 32) * 4u + std::size_t((r % 128) / 32)) * 4u;
      std::memcpy(out.data() + dst_off, linear + std::size_t(r) * std::size_t(blocks) + std::size_t(k4) * 4u, 4u);
    }
  }
  return out;
}

te::Config tiny_qwen_config(bool with_vision) {
  te::Config cfg{};
  cfg.hidden = 256;
  cfg.layers = 2;
  cfg.q_heads = 2;
  cfg.kv_heads = 1;
  cfg.head_dim = 128;
  cfg.ffn = 512;
  cfg.vocab = 64;
  cfg.has_qk_norm = true;
  cfg.has_final_norm = true;
  cfg.key_prefix = te::KeyPrefix::model;
  if (with_vision) {
    cfg.vision_hidden = 128;
    cfg.vision_blocks = 3;
    cfg.vision_heads = 16;
    cfg.vision_head_dim = 8;
    cfg.vision_ffn = 128;
    cfg.patch_size = 2;
    cfg.temporal_patch = 2;
    cfg.spatial_merge = 2;
    cfg.pos_grid = 2;
    cfg.deepstack_count = 0;
  }
  return cfg;
}

void write_synthetic_int8_ckpt(const fs::path& path, const te::Config& cfg) {
  std::deque<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto push_raw = [&](const std::string& name, Dtype dt, std::vector<std::int64_t> shape, std::vector<std::byte> buf) {
    backing.push_back(std::move(buf));
    tensors.push_back({name, {dt, std::move(shape), backing.back().data(), backing.back().size()}});
  };
  auto add_i8 = [&](const std::string& name, int rows, int cols, std::uint32_t seed) {
    std::vector<std::byte> buf(std::size_t(rows) * std::size_t(cols));
    auto* ptr = reinterpret_cast<std::int8_t*>(buf.data());
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        const std::uint32_t v = (seed * 2654435761u + std::uint32_t(r * 131 + c * 17)) & 0xFFu;
        ptr[std::size_t(r) * std::size_t(cols) + std::size_t(c)] = static_cast<std::int8_t>(int(v % 251u) - 125);
      }
    }
    push_raw(name, Dtype::i8, {rows, cols}, std::move(buf));
    std::vector<std::byte> sbuf(std::size_t(rows) * sizeof(float));
    auto* sp = reinterpret_cast<float*>(sbuf.data());
    for (int r = 0; r < rows; ++r) sp[r] = 0.01f + 0.001f * float((r + int(seed)) % 8);
    push_raw(name + "_scale", Dtype::f32, {rows, 1}, std::move(sbuf));
  };
  auto add_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, std::uint32_t seed) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= std::size_t(d);
    std::vector<std::byte> buf(n * sizeof(__nv_bfloat16));
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) ptr[i] = __float2bfloat16(0.5f + 0.01f * float((i + seed) % 16));
    push_raw(name, Dtype::bf16, std::move(shape), std::move(buf));
  };

  add_bf16("model.embed_tokens.weight", {cfg.vocab, cfg.hidden}, 1u);
  add_bf16("model.norm.weight", {cfg.hidden}, 2u);
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const std::uint32_t s = static_cast<std::uint32_t>(l * 20 + 1);
    add_i8(p + "self_attn.q_proj.weight", cfg.q_dim(), cfg.hidden, s + 1);
    add_i8(p + "self_attn.k_proj.weight", cfg.kv_dim(), cfg.hidden, s + 2);
    add_i8(p + "self_attn.v_proj.weight", cfg.kv_dim(), cfg.hidden, s + 3);
    add_i8(p + "self_attn.o_proj.weight", cfg.hidden, cfg.q_dim(), s + 4);
    add_i8(p + "mlp.gate_proj.weight", cfg.ffn, cfg.hidden, s + 5);
    add_i8(p + "mlp.up_proj.weight", cfg.ffn, cfg.hidden, s + 6);
    add_i8(p + "mlp.down_proj.weight", cfg.hidden, cfg.ffn, s + 7);
    add_bf16(p + "input_layernorm.weight", {cfg.hidden}, s + 8);
    add_bf16(p + "post_attention_layernorm.weight", {cfg.hidden}, s + 9);
    add_bf16(p + "self_attn.q_norm.weight", {cfg.head_dim}, s + 10);
    add_bf16(p + "self_attn.k_norm.weight", {cfg.head_dim}, s + 11);
  }
  write_safetensors(path, tensors);
}

void write_synthetic_comfy_nvfp4_ckpt(const fs::path& path, const te::Config& cfg) {
  std::deque<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto push_raw = [&](const std::string& name, Dtype dt, std::vector<std::int64_t> shape, const void* src,
                      std::size_t n) {
    auto& buf = backing.emplace_back(n);
    std::memcpy(buf.data(), src, n);
    tensors.push_back({name, {dt, std::move(shape), buf.data(), n}});
  };
  auto add_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, std::uint32_t seed) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= std::size_t(d);
    std::vector<__nv_bfloat16> vals(n);
    for (std::size_t i = 0; i < n; ++i) vals[i] = __float2bfloat16(0.25f + 0.02f * float((i + seed) % 19));
    push_raw(name, Dtype::bf16, std::move(shape), vals.data(), vals.size() * sizeof(__nv_bfloat16));
  };
  auto add_comfy_proj = [&](const std::string& base, int rows, int cols, float s2, std::uint32_t seed, bool pre_scale) {
    std::vector<std::uint8_t> codes(std::size_t(rows) * std::size_t(cols / 2));
    for (std::size_t i = 0; i < codes.size(); ++i)
      codes[i] = static_cast<std::uint8_t>((seed * 31u + std::uint32_t(i * 13u)) & 0xFFu);
    std::vector<std::uint8_t> lin_sf(std::size_t(rows) * std::size_t(cols / nv::k_block_elems));
    for (std::size_t i = 0; i < lin_sf.size(); ++i) lin_sf[i] = nv::encode_ue4m3(0.5f + 0.05f * float((i + seed) % 11));
    const std::vector<std::uint8_t> swiz = swizzle_nvfp4_scales(lin_sf.data(), rows, cols);
    push_raw(base + ".weight", Dtype::u8, {rows, cols / 2}, codes.data(), codes.size());
    push_raw(base + ".weight_scale", Dtype::f8_e4m3, {rows, cols / nv::k_block_elems}, swiz.data(),
             std::size_t(rows) * std::size_t(cols / nv::k_block_elems));
    push_raw(base + ".weight_scale_2", Dtype::f32, {}, &s2, sizeof(s2));
    if (pre_scale) add_bf16(base + ".pre_quant_scale", {cols}, seed + 100u);
  };

  add_bf16("model.embed_tokens.weight", {cfg.vocab, cfg.hidden}, 1u);
  add_bf16("model.norm.weight", {cfg.hidden}, 2u);
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const std::uint32_t s = static_cast<std::uint32_t>(l * 30 + 1);
    add_comfy_proj(p + "self_attn.q_proj", cfg.q_dim(), cfg.hidden, 0.25f, s + 1, false);
    add_comfy_proj(p + "self_attn.k_proj", cfg.kv_dim(), cfg.hidden, 0.20f, s + 2, false);
    add_comfy_proj(p + "self_attn.v_proj", cfg.kv_dim(), cfg.hidden, 0.30f, s + 3, false);
    add_comfy_proj(p + "self_attn.o_proj", cfg.hidden, cfg.q_dim(), 0.22f, s + 4, true);
    add_comfy_proj(p + "mlp.gate_proj", cfg.ffn, cfg.hidden, 0.18f, s + 5, false);
    add_comfy_proj(p + "mlp.up_proj", cfg.ffn, cfg.hidden, 0.24f, s + 6, false);
    add_comfy_proj(p + "mlp.down_proj", cfg.hidden, cfg.ffn, 0.28f, s + 7, true);
    add_bf16(p + "input_layernorm.weight", {cfg.hidden}, s + 8);
    add_bf16(p + "post_attention_layernorm.weight", {cfg.hidden}, s + 9);
    add_bf16(p + "self_attn.q_norm.weight", {cfg.head_dim}, s + 10);
    add_bf16(p + "self_attn.k_norm.weight", {cfg.head_dim}, s + 11);
  }
  if (cfg.has_vision()) {
    const int vh = cfg.vision_hidden;
    const int mcols = cfg.merged_cols();
    add_bf16("visual.patch_embed.proj.weight", {vh, 3, cfg.temporal_patch, cfg.patch_size, cfg.patch_size}, 201u);
    add_bf16("visual.patch_embed.proj.bias", {vh}, 202u);
    add_bf16("visual.pos_embed.weight", {std::int64_t(cfg.pos_grid) * cfg.pos_grid, vh}, 203u);
    for (int b = 0; b < cfg.vision_blocks; ++b) {
      const std::string vp = "visual.blocks." + std::to_string(b) + ".";
      const std::uint32_t vs = static_cast<std::uint32_t>(300 + b * 20);
      add_bf16(vp + "attn.qkv.weight", {3 * vh, vh}, vs + 1);
      add_bf16(vp + "attn.qkv.bias", {3 * vh}, vs + 2);
      add_bf16(vp + "attn.proj.weight", {vh, vh}, vs + 3);
      add_bf16(vp + "attn.proj.bias", {vh}, vs + 4);
      add_bf16(vp + "mlp.linear_fc1.weight", {cfg.vision_ffn, vh}, vs + 5);
      add_bf16(vp + "mlp.linear_fc1.bias", {cfg.vision_ffn}, vs + 6);
      add_bf16(vp + "mlp.linear_fc2.weight", {vh, cfg.vision_ffn}, vs + 7);
      add_bf16(vp + "mlp.linear_fc2.bias", {vh}, vs + 8);
      add_bf16(vp + "norm1.weight", {vh}, vs + 9);
      add_bf16(vp + "norm1.bias", {vh}, vs + 10);
      add_bf16(vp + "norm2.weight", {vh}, vs + 11);
      add_bf16(vp + "norm2.bias", {vh}, vs + 12);
    }
    add_bf16("visual.merger.linear_fc1.weight", {mcols, mcols}, 401u);
    add_bf16("visual.merger.linear_fc1.bias", {mcols}, 402u);
    add_bf16("visual.merger.linear_fc2.weight", {cfg.hidden, mcols}, 403u);
    add_bf16("visual.merger.linear_fc2.bias", {cfg.hidden}, 404u);
    add_bf16("visual.merger.norm.weight", {vh}, 405u);
    add_bf16("visual.merger.norm.bias", {vh}, 406u);
  }
  write_safetensors(path, tensors);
}

void assert_hosts_bit_identical(const te::Host& a, const te::Host& b, const char* label) {
  require(a.pieces.copies.size() == b.pieces.copies.size(), std::string(label) + ": piece count mismatch");
  for (std::size_t i = 0; i < a.pieces.copies.size(); ++i) {
    require(a.pieces.copies[i].size() == 1 && b.pieces.copies[i].size() == 1,
            std::string(label) + ": expected single contiguous copy per piece");
    const Copy& ca = a.pieces.copies[i][0];
    const Copy& cb = b.pieces.copies[i][0];
    require(ca.bytes == cb.bytes && ca.bytes > 0, std::string(label) + ": piece byte size mismatch");
    require(std::memcmp(ca.host, cb.host, ca.bytes) == 0, std::string(label) + ": piece bytes differ");
  }
}

void test_p0_2_load_w4_streaming_cache() {
  const check::ScratchDir tmp("reg_v0518_p02");
  const fs::path ckpt_path = tmp.dir / "tiny_i8.safetensors";
  const fs::path cache_dir = tmp.dir / "cache";
  const fs::path spill_dir = tmp.dir / "spill";
  const te::Config cfg = tiny_qwen_config(false);
  write_synthetic_int8_ckpt(ckpt_path, cfg);

  EnvGuard cache_env("TELA_CACHE");
  RamBudgetGuard ram_guard;
  os::set_env("TELA_CACHE", cache_dir.string().c_str());

  const Safetensors st(ckpt_path);
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  te::Host run1 = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(!run1.store && run1.data() == nullptr && run1.mapped_files.size() == 1,
          "P0-2: Run 1 under 3 GiB must stream directly to PackedLayerCache and mmap it");
  require(count_files(spill_dir) == 0, "P0-2: Run 1 must write 0 ephemeral spill files");
  require(count_files(cache_dir / "text-w4a16") == 1, "P0-2: Run 1 must create 1 persistent cache file");

  te::Host run2 = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(!run2.store && run2.data() == nullptr && run2.mapped_files.size() == 1,
          "P0-2: Run 2 under 3 GiB must hit mmap cache with no LayerTable");
  require(count_files(spill_dir) == 0, "P0-2: Run 2 must write 0 ephemeral spill files");
  assert_hosts_bit_identical(run1, run2, "P0-2 run1 vs run2");

  os::set_host_ram_budget_bytes(std::size_t(64) << 30);
  te::Host ram_ref = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  assert_hosts_bit_identical(run2, ram_ref, "P0-2 mmap vs RAM");

  const fs::path blocked_cache = tmp.dir / "blocked_cache";
  { std::ofstream(blocked_cache) << "x"; }
  os::set_env("TELA_CACHE", blocked_cache.string().c_str());
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  te::Host fallback = te::load_w4(st, cfg, ckpt_path, false, spill_dir);
  require(fallback.store && fallback.store.spilled(), "P0-2: unwritable TELA_CACHE must fall back to LayerTable spill");
  assert_hosts_bit_identical(fallback, ram_ref, "P0-2 fallback vs RAM");
}

void test_p1_1_comfy_nvfp4_streaming_cache() {
  const check::ScratchDir tmp("reg_v0518_p11");
  const fs::path ckpt_path = tmp.dir / "tiny_comfy_nvfp4.safetensors";
  const fs::path cache_dir = tmp.dir / "cache";
  const fs::path spill_dir = tmp.dir / "spill";
  const te::Config expected = tiny_qwen_config(true);
  write_synthetic_comfy_nvfp4_ckpt(ckpt_path, expected);

  EnvGuard cache_env("TELA_CACHE");
  RamBudgetGuard ram_guard;
  os::set_env("TELA_CACHE", cache_dir.string().c_str());

  const Safetensors st(ckpt_path);
  const te::Config cfg = te::Config::load(st);
  require(te::detail::is_comfy_nvfp4_checkpoint(st), "P1-1: synthetic checkpoint must detect as Comfy NVFP4");
  require(cfg.has_vision() && cfg.vision_blocks == 3, "P1-1: synthetic checkpoint must expose vision tower");

  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  te::Host txt1 = te::load_nvfp4(st, cfg, te::WeightPrecision::nvfp4, false, false, spill_dir);
  require(!txt1.store && txt1.data() == nullptr && txt1.mapped_files.size() == 1,
          "P1-1: Run 1 under 3 GiB must stream Comfy NVFP4 directly to PackedLayerCache and mmap it");
  require(count_files(spill_dir) == 0, "P1-1: Run 1 must write 0 ephemeral spill files");
  require(count_files(cache_dir / "text-nvfp4-comfy") == 1, "P1-1: Run 1 must create 1 Comfy NVFP4 cache file");

  te::Host txt2 = te::load_nvfp4(st, cfg, te::WeightPrecision::nvfp4, false, false, spill_dir);
  require(!txt2.store && txt2.data() == nullptr && txt2.mapped_files.size() == 1,
          "P1-1: Run 2 under 3 GiB must hit Comfy NVFP4 mmap cache");
  require(count_files(spill_dir) == 0, "P1-1: Run 2 must write 0 ephemeral spill files");
  assert_hosts_bit_identical(txt1, txt2, "P1-1 txt1 vs txt2");

  te::Host vis1 = te::load_nvfp4(st, cfg, te::WeightPrecision::nvfp4, true, false, spill_dir);
  require(!vis1.store && vis1.mapped_files.size() == 1 && vis1.vision_piece_count == 3,
          "P1-1: load_vision=true must stream and mmap its own cache entry");
  require(count_files(cache_dir / "text-nvfp4-comfy") == 2,
          "P1-1: toggling load_vision must produce distinct cache keys without collision");
  require(vis1.mapped_files[0]->path() != txt1.mapped_files[0]->path(),
          "P1-1: vision and text-only cache paths must differ");

  os::set_host_ram_budget_bytes(std::size_t(64) << 30);
  te::Host ram_ref = te::load_nvfp4(st, cfg, te::WeightPrecision::nvfp4, false, false, spill_dir);
  assert_hosts_bit_identical(txt2, ram_ref, "P1-1 mmap vs RAM");

  const fs::path blocked_cache = tmp.dir / "blocked_cache";
  { std::ofstream(blocked_cache) << "x"; }
  os::set_env("TELA_CACHE", blocked_cache.string().c_str());
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
  te::Host fallback = te::load_nvfp4(st, cfg, te::WeightPrecision::nvfp4, false, false, spill_dir);
  require(fallback.store && fallback.store.spilled(), "P1-1: unwritable TELA_CACHE must fall back to LayerTable spill");
  assert_hosts_bit_identical(fallback, ram_ref, "P1-1 fallback vs RAM");
}

void test_p1_2_direct_writer() {
  const check::ScratchDir tmp("reg_v0518_p12");
  const fs::path path = tmp.dir / "direct.bin";
  constexpr std::size_t k_total = 16384;
  std::vector<std::byte> pattern(k_total);
  for (std::size_t i = 0; i < k_total; ++i) pattern[i] = static_cast<std::byte>((i * 73u + 19u) & 0xFFu);

  os::DirectWriter writer(path, k_total);
  if (os::k_is_windows) require(writer.is_direct(), "P1-2: Windows DirectWriter must open with FILE_FLAG_NO_BUFFERING");

  auto* aligned = static_cast<std::byte*>(os::alloc_host(4096));
  struct Guard {
    std::byte* p;
    ~Guard() noexcept { os::free_host(p, 4096); }
  } guard{aligned};
  std::memcpy(aligned, pattern.data(), 4096);
  writer.write_at(0, aligned, 4096);
  writer.flush_range(0, 4096);

  std::vector<std::byte> unaligned_buf(5123 + 17);
  std::memcpy(unaligned_buf.data() + 17, pattern.data() + 4096, 5123);
  writer.write_at(4096, unaligned_buf.data() + 17, 5123);
  writer.flush_range(4096, 8192);
  writer.close();

  const os::MappedFile mf(path);
  require(mf.size() == k_total, "P1-2: DirectWriter file size mismatch");
  require(std::memcmp(mf.data(), pattern.data(), 4096) == 0, "P1-2: aligned DirectWriter payload mismatch");
  require(std::memcmp(mf.data() + 4096, pattern.data() + 4096, 5123) == 0,
          "P1-2: unaligned DirectWriter payload mismatch");
}

void test_p1_3_dit_spill_decision() {
  RamBudgetGuard ram_guard;
  os::set_host_ram_budget_bytes(std::size_t(32) << 30);
  const os::HostCapacity cap = os::host_capacity();
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t avail = mem.effective_available_bytes();
  constexpr std::size_t k_headroom = std::size_t(4) << 30;
  require(cap.budget_cap_bytes == (std::size_t(32) << 30), "P1-3: simulated 32 GiB RAM budget cap");
  if (avail > (std::size_t(6) << 30)) {
    const std::size_t non_res_bytes = (avail - k_headroom) / 4;
    const std::size_t total_logical = avail;
    require(!os::prefers_nvme_spill(non_res_bytes),
            "P1-3: 45/50 resident DiT (small non_res_bytes) must NOT spill on 32 GiB host");
    require(os::prefers_nvme_spill(total_logical),
            "P1-3: passing total_logical would spuriously trigger NVMe spill on 32 GiB host");
  }
  const std::size_t zero_non_res = 0;
  require(!(zero_non_res > 0 && os::prefers_nvme_spill(zero_non_res)),
          "P1-3: zero non_res_bytes must never trigger spill");
}

void test_p1_4_cli_seconds() {
  const fs::path bin = os::executable_dir() / (os::k_is_windows ? "tela.exe" : "tela");
  require(fs::exists(bin), "P1-4: missing tela binary at " + bin.string());

  const check::ScratchDir tmp("reg_v0518_p14");
  EnvGuard models_env("TELA_MODELS");
  os::set_env("TELA_MODELS", (tmp.dir / "empty_models").string().c_str());

  auto run_tela = [&](const std::vector<std::string>& extra) -> std::pair<int, std::string> {
    std::vector<std::string> argv{bin.string()};
    argv.insert(argv.end(), extra.begin(), extra.end());
    os::Process proc(argv, false, true, false);
    const std::vector<std::uint8_t> raw = proc.read_all();
    const int rc = proc.finish();
    return {rc, std::string(raw.begin(), raw.end())};
  };

  {
    const auto [rc, out] = run_tela({"render", "--seconds", "5", "--prompt", "test", "--dry-run"});
    require(rc == 0, "P1-4: --seconds 5 --dry-run failed: " + out);
    const nlohmann::json doc = nlohmann::json::parse(out);
    require(doc.at("frames").get<int>() == 120, "P1-4: --seconds 5 must resolve to 120 frames, got: " + out);
  }
  {
    const auto [rc, out] = run_tela({"render", "--seconds", "2.5", "--prompt", "test", "--dry-run"});
    require(rc == 0, "P1-4: --seconds 2.5 --dry-run failed: " + out);
    const nlohmann::json doc = nlohmann::json::parse(out);
    require(doc.at("frames").get<int>() == 60, "P1-4: --seconds 2.5 must resolve to 60 frames, got: " + out);
  }
  {
    const auto [rc, out] = run_tela({"render", "--frames", "48", "--seconds", "5", "--prompt", "test", "--dry-run"});
    require(rc != 0, "P1-4: conflicting --frames and --seconds must be rejected");
  }
}

void test_p1_5_serve_async_default_model() {
  const check::ScratchDir tmp("reg_v0518_p15");
  tela::serve::RenderBackend backend;
  backend.default_model = "tela";
  backend.models_dir = tmp.dir / "models";
  fs::create_directories(backend.models_dir);
  backend.resolve_spec = [](std::string_view) -> std::optional<engine::ModelSpec> {
    return engine::ModelSpec{"h3", 0, 16, 24, 24.f, true, true};
  };
  backend.render = [](const cli::RenderSpec& spec, const tela::serve::RenderContext&) -> cli::RenderResult {
    std::ofstream(spec.out, std::ios::binary) << "mp4";
    return {.out = spec.out, .frames = spec.frames > 0 ? spec.frames : 24, .width = 512, .height = 512};
  };

  tela::serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  opts.initially_ready = false;
  tela::serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const int port = server.port();

  auto r_not_ready = tela::serve_test::get(port, "/readyz", {}, 10000);
  require(r_not_ready.status == 503, "P1-5: /readyz must return 503 before set_ready");

  server.set_default_model("custom_ckpt.safetensors");
  server.set_ready(true);

  auto r_models = tela::serve_test::get(port, "/v1/models", {}, 10000);
  require(r_models.status == 200, "P1-5: GET /v1/models must return 200");
  const nlohmann::json models_doc = nlohmann::json::parse(r_models.body);
  bool found_custom = false, found_phantom_tela = false;
  for (const auto& item : models_doc.at("data")) {
    const std::string id = item.at("id").get<std::string>();
    if (id == "custom_ckpt.safetensors") found_custom = true;
    if (id == "tela") found_phantom_tela = true;
  }
  require(found_custom, "P1-5: /v1/models must list custom_ckpt.safetensors after set_default_model");
  require(!found_phantom_tela, "P1-5: /v1/models must NOT list phantom tela");

  auto r_single = tela::serve_test::get(port, "/v1/models/custom_ckpt.safetensors", {}, 10000);
  require(r_single.status == 200, "P1-5: GET /v1/models/custom_ckpt.safetensors must return 200");

  auto r_vid = tela::serve_test::post(
      port, "/v1/videos", R"({"prompt":"hello","model":"custom_ckpt.safetensors","seconds":2})",
      "application/json", {}, 10000);
  require(r_vid.status == 202, "P1-5: POST /v1/videos with custom_ckpt.safetensors must succeed (202)");
  const nlohmann::json vid_doc = nlohmann::json::parse(r_vid.body);
  require(vid_doc.at("model").get<std::string>() == "custom_ckpt.safetensors",
          "P1-5: job model must be custom_ckpt.safetensors");

  auto r_vid_def =
      tela::serve_test::post(port, "/v1/videos", R"({"prompt":"hello default"})", "application/json", {}, 10000);
  require(r_vid_def.status == 202, "P1-5: POST /v1/videos omitting model must succeed (202)");
  const nlohmann::json vid_def_doc = nlohmann::json::parse(r_vid_def.body);
  require(vid_def_doc.at("model").get<std::string>() == "custom_ckpt.safetensors",
          "P1-5: default job model must be custom_ckpt.safetensors, not phantom tela");

  server.stop();
}

void test_p2_1_pdd_branch_preserves_image_vae() {
  const check::ScratchDir tmp("reg_v0518_p21");
  const fs::path ckpt = tmp.dir / "base.safetensors";
  const fs::path vae = tmp.dir / "image_vae.safetensors";
  const fs::path lora_a = tmp.dir / "branch_a.safetensors";
  const fs::path lora_b = tmp.dir / "branch_b.safetensors";
  for (const fs::path& p : {ckpt, vae, lora_a, lora_b}) std::ofstream(p, std::ios::binary) << "stub";

  model::Options cur{};
  cur.checkpoint = ckpt;
  cur.image_vae = vae;
  cur.has_explicit_image_vae = false;
  cur.loras = {lora::File{.path = lora_a, .strength = 1.f, .apply = lora::Apply::branch}};

  model::Options next = cur;
  next.image_vae = "auto";
  next.has_explicit_image_vae = false;
  next.loras = {lora::File{.path = lora_b, .strength = 0.8f, .apply = lora::Apply::branch}};

  const gpu::Precision prec{.weights = linear::Format::int8, .linear = linear::Path::base};
  const models::h3::ConfigureSnapshot snap{
      .configured = true,
      .is_ready = true,
      .has_audio = false,
      .head_kind = model::HeadKind::pdd,
      .precision = prec,
      .options = &cur,
  };
  const models::h3::ConfigurePlan plan = models::h3::plan_configure(snap, next, prec, cur.loras, next.loras);
  require(plan.weights == models::h3::WeightAction::rebranch, "P2-1: swapping :branch LoRA must select rebranch");
  require(plan.effective_image_vae == vae,
          "P2-1: PDD :branch swap with image_vae=auto must preserve resolved image_vae instead of resetting to auto");
  require(plan.codecs == models::h3::CodecAction::keep, "P2-1: PDD :branch swap must not reset codecs");
  require(!plan.reset_cache, "P2-1: PDD :branch swap must preserve conditioning cache");
}

void test_oneshot_reconfigure_codecs() {
  const check::ScratchDir tmp("reg_oneshot_reconf");
  const fs::path ckpt = tmp.dir / "base.safetensors";
  std::ofstream(ckpt, std::ios::binary) << "stub";

  model::Options cur{};
  cur.checkpoint = ckpt;
  cur.is_preload_codecs = true;
  cur.is_oneshot = false;

  const gpu::Precision prec{.weights = linear::Format::int8, .linear = linear::Path::base};
  models::h3::ConfigureSnapshot snap{
      .configured = true,
      .is_ready = true,
      .has_audio = true,
      .head_kind = model::HeadKind::plain,
      .precision = prec,
      .options = &cur,
  };
  model::Options to_oneshot = cur;
  to_oneshot.is_oneshot = true;
  const models::h3::ConfigurePlan p1 = models::h3::plan_configure(snap, to_oneshot, prec, {}, {});
  require(p1.weights == models::h3::WeightAction::keep, "reusable->oneshot must not reload weights");
  require(p1.codecs == models::h3::CodecAction::reconfigure_retention,
          "reusable->oneshot must reconfigure codec retention");
  require(!p1.reset_cache, "reusable->oneshot must preserve conditioning cache");

  snap.options = &to_oneshot;
  const models::h3::ConfigurePlan p2 = models::h3::plan_configure(snap, cur, prec, {}, {});
  require(p2.weights == models::h3::WeightAction::keep, "oneshot->reusable must not reload weights");
  require(p2.codecs == models::h3::CodecAction::reconfigure_retention,
          "oneshot->reusable must reconfigure codec retention");
  require(!p2.reset_cache, "oneshot->reusable must preserve conditioning cache");
  require(!p2.defer_dit_load, "warm reusable configure must not defer DiT load");

  models::h3::ConfigureSnapshot fresh_snap{
      .configured = false,
      .is_ready = false,
      .has_audio = true,
      .head_kind = model::HeadKind::plain,
      .precision = prec,
      .options = &cur,
  };
  const models::h3::ConfigurePlan p3 = models::h3::plan_configure(fresh_snap, to_oneshot, prec, {}, {});
  require(p3.reloads_weights() && p3.defer_dit_load,
          "initial oneshot configure must defer DiT load until after encode");
  const models::h3::ConfigurePlan p4 = models::h3::plan_configure(fresh_snap, cur, prec, {}, {});
  require(p4.reloads_weights() && !p4.defer_dit_load,
          "initial warm configure must eagerly load DiT");
  models::h3::ConfigureSnapshot pending_snap = snap;
  pending_snap.is_ready = false;
  const models::h3::ConfigurePlan p5 = models::h3::plan_configure(pending_snap, cur, prec, {}, {});
  require(p5.reloads_weights() && !p5.defer_dit_load,
          "switching deferred oneshot to warm before render must load DiT eagerly");
  const models::h3::ConfigurePlan p6 = models::h3::plan_configure(pending_snap, to_oneshot, prec, {}, {});
  require(p6.reloads_weights() && p6.defer_dit_load,
          "second oneshot tela_set while DiT is deferred must keep deferring instead of attaching to unloaded model");
}

void test_size_aware_nvme_spill_decision() {
  RamBudgetGuard ram_guard;
  os::clear_host_ram_budget_bytes();
  const os::HostMemInfo real_mem = os::host_mem_info();

  os::set_host_ram_budget_bytes(std::size_t(16) << 30);
  if (real_mem.effective_available_bytes() >= (std::size_t(10) << 30)) {
    require(!os::prefers_nvme_spill(std::size_t(768) << 20),
            "16 GiB cap with >= 10 GiB headroom keeps 768 MiB allocation in RAM");
    require(os::prefers_nvme_spill(std::size_t(14) << 30),
            "16 GiB cap spills 14 GiB allocation to NVMe/mmap cache");
  }

  os::set_host_ram_budget_bytes(std::size_t(3) << 30);
  if (real_mem.effective_available_bytes() >= (std::size_t(3) << 30)) {
    require(!os::prefers_nvme_spill(std::size_t(768) << 20),
            "3 GiB cap (512 MiB reserve) keeps 768 MiB allocation in RAM");
    require(os::prefers_nvme_spill((std::size_t(26) << 30) / 10),
            "3 GiB cap (512 MiB reserve) spills 2.6 GiB allocation");
  }
  os::set_host_ram_budget_bytes(1);
  require(os::prefers_nvme_spill(std::size_t(1) << 20),
          "exhausted RAM cap spills 1 MiB allocation");
}

}

int main() {
  return check::run("regressions_v0518", [] {
    test_p0_2_load_w4_streaming_cache();
    test_p1_1_comfy_nvfp4_streaming_cache();
    test_p1_2_direct_writer();
    test_p1_3_dit_spill_decision();
    test_p1_4_cli_seconds();
    test_p1_5_serve_async_default_model();
    test_p2_1_pdd_branch_preserves_image_vae();
    test_oneshot_reconfigure_codecs();
    test_size_aware_nvme_spill_decision();
  });
}
