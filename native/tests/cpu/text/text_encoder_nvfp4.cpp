#include "common/bf16_support.h"
#include "core/bf16.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "gpu/profile.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace te = tela::text_encoder;
namespace fs = std::filesystem;

using check::TempDir;

enum class ProbeKind { int8, w4a8, nvfp4_native, nvfp4_comfy, dit, qwen35_gdn_alog, qwen35_gdn_qkv, qwen35_gdn_packed };

void write_probe_ckpt(const fs::path& file, ProbeKind kind) {
  std::vector<std::byte> dummy(64, std::byte{0});
  std::vector<std::pair<std::string, TensorView>> tensors;
  if (kind != ProbeKind::dit) {
    tensors.push_back({"model.embed_tokens.weight", {Dtype::bf16, {2, 16}, dummy.data(), 64}});
    tensors.push_back({"model.layers.0.input_layernorm.weight", {Dtype::bf16, {16}, dummy.data(), 32}});
    tensors.push_back({"visual.patch_embed.proj.weight", {Dtype::bf16, {2, 16}, dummy.data(), 64}});
    if (kind == ProbeKind::qwen35_gdn_alog) {
      tensors.push_back({"model.layers.0.linear_attn.A_log", {Dtype::f32, {16}, dummy.data(), 64}});
    } else if (kind == ProbeKind::qwen35_gdn_qkv) {
      tensors.push_back({"model.layers.0.linear_attn.in_proj_qkv.weight", {Dtype::bf16, {2, 16}, dummy.data(), 64}});
    } else if (kind == ProbeKind::qwen35_gdn_packed) {
      tensors.push_back({"model.layers.0.linear_attn.in_proj_qkv.packed", {Dtype::u8, {8, 8}, dummy.data(), 64}});
    } else if (kind == ProbeKind::nvfp4_native) {
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight", {Dtype::u8, {8, 8}, dummy.data(), 64}});
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight_scale", {Dtype::f8_e4m3, {8, 1}, dummy.data(), 8}});
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight_scale_2", {Dtype::f32, {1}, dummy.data(), 4}});
    } else if (kind == ProbeKind::nvfp4_comfy) {
      tensors.push_back({"model.layers.0.self_attn.q_proj.weight", {Dtype::u8, {8, 8}, dummy.data(), 64}});
      tensors.push_back({"model.layers.0.self_attn.q_proj.weight_scale", {Dtype::f8_e4m3, {8, 1}, dummy.data(), 8}});
      tensors.push_back({"model.layers.0.self_attn.q_proj.weight_scale_2", {Dtype::f32, {}, dummy.data(), 4}});
    } else if (kind == ProbeKind::w4a8) {
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.q_weight", {Dtype::u8, {8, 8}, dummy.data(), 64}});
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.w_scale", {Dtype::f16, {8, 1}, dummy.data(), 16}});
    } else {
      tensors.push_back({"model.layers.0.self_attn.q_proj.weight", {Dtype::i8, {8, 8}, dummy.data(), 64}});
    }
  } else {
    tensors.push_back({"blocks.0.attn.qkv_proj.weight", {Dtype::i8, {8, 8}, dummy.data(), 64}});
  }
  write_safetensors(file, tensors);
}

void test_nvfp4_layout() {
  const te::Config cfg = te::Config::qwen3vl_32b();
  const std::size_t int8_slot = te::layer_slot_bytes(te::WeightPrecision::int8, cfg);
  const std::size_t nvfp4_slot = te::layer_slot_bytes(te::WeightPrecision::nvfp4, cfg);
  const std::size_t nvfp4a8_slot = te::layer_slot_bytes(te::WeightPrecision::nvfp4a8, cfg);
  require(nvfp4_slot == nvfp4a8_slot, "nvfp4 and nvfp4a8 must share identical weight slot layout");
  require(nvfp4_slot > 0 && nvfp4_slot < int8_slot, "nvfp4 slot must be strictly smaller than int8 slot");

  constexpr std::size_t k_align = 256;
  auto proj_bytes = [&](int rows, int cols) {
    return round_up(std::size_t(rows) * (cols / 2), k_align) +
           round_up(std::size_t(rows) * (cols / linear::nvfp4::k_block_elems), k_align) +
           round_up(sizeof(float), k_align);
  };
  const std::size_t expected_slot =
      proj_bytes(cfg.qkv_rows(), cfg.hidden) + proj_bytes(cfg.hidden, cfg.q_dim()) +
      proj_bytes(2 * cfg.ffn, cfg.hidden) + proj_bytes(cfg.hidden, cfg.ffn) +
      round_up(std::size_t(cfg.hidden) * 2, k_align) + round_up(std::size_t(cfg.hidden) * 2, k_align) +
      round_up(std::size_t(cfg.head_dim) * 2, k_align) + std::size_t(cfg.head_dim) * 2;
  require(nvfp4_slot == expected_slot, "Placer nvfp4 slot bytes mismatch");

  alignas(256) std::byte dummy_base[256]{};
  const te::LayerNvfp4 l = te::layer_nvfp4_at(dummy_base, linear::nvfp4::k_block_elems, false, false, cfg);
  require(l.qkv.rows == cfg.qkv_rows() && l.qkv.cols == cfg.hidden, "qkv shape");
  require(l.o.rows == cfg.hidden && l.o.cols == cfg.q_dim(), "o shape");
  require(l.gate_up.rows == 2 * cfg.ffn && l.gate_up.cols == cfg.hidden, "gate_up shape");
  require(l.down.rows == cfg.hidden && l.down.cols == cfg.ffn, "down shape");
  require(!l.scales_packed, "scales_packed flag must propagate");
  for (const linear::Weight* w : {&l.qkv, &l.o, &l.gate_up, &l.down}) {
    require(w->hadamard == linear::nvfp4::k_block_elems && w->group_size == linear::nvfp4::k_block_elems,
            "nvfp4 weight metadata");
    require(reinterpret_cast<std::uintptr_t>(w->codes) % k_align == 0 &&
                reinterpret_cast<std::uintptr_t>(w->block_scale) % k_align == 0 &&
                reinterpret_cast<std::uintptr_t>(w->scale) % k_align == 0,
            "nvfp4 pointers must be 256-byte aligned");
  }
  const auto end_ptr = reinterpret_cast<std::uintptr_t>(l.k_norm) + std::size_t(cfg.head_dim) * 2;
  const auto base_ptr = reinterpret_cast<std::uintptr_t>(dummy_base);
  require(end_ptr - base_ptr == nvfp4_slot, "layer_nvfp4_at end offset must match layer_slot_bytes");
  require(l.o.smooth_scale == nullptr && l.down.smooth_scale == nullptr, "native layout has null smooth_scale");

  const std::size_t pre_slot = te::layer_slot_bytes(te::WeightPrecision::nvfp4, cfg, 0, 0, false, true);
  const std::size_t expected_pre = round_up(nvfp4_slot, k_align) +
                                   round_up(std::size_t(cfg.q_dim()) * 2, k_align) + std::size_t(cfg.ffn) * 2;
  require(pre_slot == expected_pre, "pre_scale nvfp4 slot bytes mismatch");
  const te::LayerNvfp4 lp = te::layer_nvfp4_at(dummy_base, 0, true, true, cfg);
  require(lp.o.smooth_scale != nullptr && lp.down.smooth_scale != nullptr, "comfy layout populates smooth_scale");
  require(reinterpret_cast<std::uintptr_t>(lp.o.smooth_scale) % k_align == 0 &&
              reinterpret_cast<std::uintptr_t>(lp.down.smooth_scale) % k_align == 0,
          "smooth_scale pointers must be 256-byte aligned");
  const auto pre_end_ptr = reinterpret_cast<std::uintptr_t>(lp.down.smooth_scale) + std::size_t(cfg.ffn) * 2;
  require(pre_end_ptr - base_ptr == pre_slot, "pre_scale layer_nvfp4_at end offset mismatch");

  const std::size_t vram_w4 = te::estimate_vram_bytes(te::WeightPrecision::int4, 512, 0, 0, std::size_t(24) << 30, false);
  const std::size_t vram_nvfp4 =
      te::estimate_vram_bytes(te::WeightPrecision::nvfp4, 512, 0, 0, std::size_t(24) << 30, false);
  if (gpu::has_fp4_device(0)) {
    require(vram_nvfp4 < vram_w4, "sm120 nvfp4 peak VRAM estimate must be smaller than int4 (no unpack scratch)");
  } else {
    require(vram_nvfp4 > vram_w4, "non-Blackwell nvfp4 peak VRAM estimate must include BF16 dequant scratch");
  }
  std::printf("  [PASS] layout: nvfp4_slot=%.2f MiB (int8=%.2f MiB) est_vram_nvfp4=%.1f MiB (int4=%.1f MiB)\n",
              double(nvfp4_slot) / 1048576.0, double(int8_slot) / 1048576.0, double(vram_nvfp4) / 1048576.0,
              double(vram_w4) / 1048576.0);
}

void test_checkpoint_detection() {
  TempDir dir("tela_test_qwen3vl_nvfp4_cpu");
  const fs::path p_i8 = dir.dir / "qwen3vl_i8.safetensors";
  const fs::path p_w4 = dir.dir / "qwen3vl_w4a8.safetensors";
  const fs::path p_fp4 = dir.dir / "qwen3vl_nvfp4.safetensors";
  const fs::path p_comfy = dir.dir / "qwen3vl_comfy_nvfp4.safetensors";
  const fs::path p_dit = dir.dir / "dit.safetensors";
  write_probe_ckpt(p_i8, ProbeKind::int8);
  write_probe_ckpt(p_w4, ProbeKind::w4a8);
  write_probe_ckpt(p_fp4, ProbeKind::nvfp4_native);
  write_probe_ckpt(p_comfy, ProbeKind::nvfp4_comfy);
  write_probe_ckpt(p_dit, ProbeKind::dit);

  const Safetensors s_i8(p_i8), s_w4(p_w4), s_fp4(p_fp4), s_comfy(p_comfy), s_dit(p_dit);
  require(te::is_qwen3vl_checkpoint(s_i8) && !te::is_w4a8_checkpoint(s_i8) && !te::is_nvfp4_checkpoint(s_i8) &&
              !te::detail::is_comfy_nvfp4_checkpoint(s_i8),
          "int8 qwen3vl detection");
  require(te::is_qwen3vl_checkpoint(s_w4) && te::is_w4a8_checkpoint(s_w4) && !te::is_nvfp4_checkpoint(s_w4),
          "w4a8 qwen3vl detection");
  require(te::is_qwen3vl_checkpoint(s_fp4) && te::is_nvfp4_checkpoint(s_fp4) && !te::is_w4a8_checkpoint(s_fp4) &&
              !te::detail::is_comfy_nvfp4_checkpoint(s_fp4),
          "native nvfp4 qwen3vl detection");
  require(te::is_qwen3vl_checkpoint(s_comfy) && te::is_nvfp4_checkpoint(s_comfy) && !te::is_w4a8_checkpoint(s_comfy) &&
              te::detail::is_comfy_nvfp4_checkpoint(s_comfy),
          "comfy nvfp4 qwen3vl detection");
  require(!te::is_qwen3vl_checkpoint(s_dit) && !te::is_nvfp4_checkpoint(s_dit), "non-qwen3vl detection");

  const fs::path p_gdn_a = dir.dir / "qwen35_gdn_alog.safetensors";
  const fs::path p_gdn_w = dir.dir / "qwen35_gdn_qkv.safetensors";
  const fs::path p_gdn_p = dir.dir / "qwen35_gdn_packed.safetensors";
  write_probe_ckpt(p_gdn_a, ProbeKind::qwen35_gdn_alog);
  write_probe_ckpt(p_gdn_w, ProbeKind::qwen35_gdn_qkv);
  write_probe_ckpt(p_gdn_p, ProbeKind::qwen35_gdn_packed);
  require(!te::is_qwen3vl_checkpoint(Safetensors(p_gdn_a)), "qwen35 GDN A_log must not detect as qwen3vl");
  require(!te::is_qwen3vl_checkpoint(Safetensors(p_gdn_w)), "qwen35 GDN in_proj_qkv.weight must not detect as qwen3vl");
  require(!te::is_qwen3vl_checkpoint(Safetensors(p_gdn_p)), "qwen35 GDN in_proj_qkv.packed must not detect as qwen3vl");
  std::printf("  [PASS] checkpoint detection (int8 / w4a8 / native nvfp4 / comfy nvfp4 / non-qwen3vl / qwen35-gdn)\n");
}

void test_int8_embed_tokens() {
  constexpr int k_vocab = 6;
  constexpr int k_hidden = te::Config::qwen3vl_32b().hidden;
  std::vector<__nv_bfloat16> bf16_tbl(std::size_t(k_vocab) * k_hidden);
  std::vector<std::int8_t> i8_tbl(std::size_t(k_vocab) * k_hidden);
  std::vector<float> scales(k_vocab);
  for (int r = 0; r < k_vocab; ++r) {
    for (int c = 0; c < k_hidden; ++c) {
      const float v = (r == 0) ? 0.0f : (std::sin(float(r * 131 + c) * 0.017f) * (r == 3 ? 2.5f : 0.08f));
      bf16_tbl[std::size_t(r) * k_hidden + c] = bf16::from_f32<__nv_bfloat16>(v);
    }
    scales[r] = te::detail::quant_embed_int8(bf16_tbl.data() + std::size_t(r) * k_hidden,
                                             i8_tbl.data() + std::size_t(r) * k_hidden, k_hidden);
  }

  std::vector<__nv_bfloat16> deq_row(k_hidden);
  for (int r = 0; r < k_vocab; ++r) {
    te::detail::dequant_embed_int8(i8_tbl.data() + std::size_t(r) * k_hidden, scales[r], deq_row.data(), k_hidden);
    if (r == 0) {
      for (int c = 0; c < k_hidden; ++c)
        require(bf16::to_f32(deq_row[c]) == 0.0f, "zero embed row must round-trip exactly");
      continue;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < k_hidden; ++c) {
      const double a = bf16::to_f32(bf16_tbl[std::size_t(r) * k_hidden + c]);
      const double b = bf16::to_f32(deq_row[c]);
      dot += a * b;
      na += a * a;
      nb += b * b;
    }
    const double cos = dot / std::sqrt(na * nb);
    require(cos >= 0.9999, "INT8 embed_tokens round-trip cosine below 0.9999");
  }

  TempDir dir("tela_test_qwen3vl_embed_cpu");
  const fs::path p_bf16 = dir.dir / "embed_bf16.safetensors";
  const fs::path p_i8_2d = dir.dir / "embed_i8_2d.safetensors";
  const fs::path p_i8_1d = dir.dir / "embed_i8_1d.safetensors";
  const fs::path p_i8_0d = dir.dir / "embed_i8_0d.safetensors";
  const fs::path p_i8_1s = dir.dir / "embed_i8_1s.safetensors";
  const fs::path p_bad = dir.dir / "embed_bad.safetensors";
  const float scalar_scale = 0.0075f;

  using TList = std::vector<std::pair<std::string, TensorView>>;
  write_safetensors(p_bf16,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::bf16, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(bf16_tbl.data()),
                            bf16_tbl.size() * sizeof(__nv_bfloat16)}}});
  write_safetensors(p_i8_2d,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::i8, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(i8_tbl.data()),
                            i8_tbl.size()}},
                          {"model.embed_tokens.weight_scale",
                           {Dtype::f32, {k_vocab, 1}, reinterpret_cast<const std::byte*>(scales.data()),
                            scales.size() * sizeof(float)}}});
  write_safetensors(p_i8_1d,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::i8, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(i8_tbl.data()),
                            i8_tbl.size()}},
                          {"model.embed_tokens.weight_scale",
                           {Dtype::f32, {k_vocab}, reinterpret_cast<const std::byte*>(scales.data()),
                            scales.size() * sizeof(float)}}});
  write_safetensors(p_i8_0d,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::i8, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(i8_tbl.data()),
                            i8_tbl.size()}},
                          {"model.embed_tokens.weight_scale",
                           {Dtype::f32, {}, reinterpret_cast<const std::byte*>(&scalar_scale), sizeof(float)}}});
  write_safetensors(p_i8_1s,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::i8, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(i8_tbl.data()),
                            i8_tbl.size()}},
                          {"model.embed_tokens.weight_scale",
                           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&scalar_scale), sizeof(float)}}});
  write_safetensors(p_bad,
                    TList{{"model.embed_tokens.weight",
                           {Dtype::i8, {k_vocab, k_hidden}, reinterpret_cast<const std::byte*>(i8_tbl.data()),
                            i8_tbl.size()}},
                          {"model.embed_tokens.weight_scale",
                           {Dtype::f32, {k_vocab - 1, 1}, reinterpret_cast<const std::byte*>(scales.data()),
                            (scales.size() - 1) * sizeof(float)}}});

  const te::detail::EmbedMeta m_bf16 = te::detail::read_embed_meta(Safetensors(p_bf16));
  require(m_bf16.dtype == Dtype::bf16 && m_bf16.vocab_rows == k_vocab && m_bf16.scales.empty(), "bf16 embed meta");
  for (const fs::path& p : {p_i8_2d, p_i8_1d}) {
    const te::detail::EmbedMeta m = te::detail::read_embed_meta(Safetensors(p));
    require(m.dtype == Dtype::i8 && m.vocab_rows == k_vocab && m.scales == scales, "i8 embed meta");
  }
  const std::vector<float> expected_scalar(k_vocab, scalar_scale);
  for (const fs::path& p : {p_i8_0d, p_i8_1s}) {
    const te::detail::EmbedMeta m = te::detail::read_embed_meta(Safetensors(p));
    require(m.dtype == Dtype::i8 && m.vocab_rows == k_vocab && m.scales == expected_scalar, "scalar i8 embed meta");
  }
  bool bad_threw = false;
  try {
    (void)te::detail::read_embed_meta(Safetensors(p_bad));
  } catch (const std::runtime_error&) {
    bad_threw = true;
  }
  require(bad_threw, "mismatched embed weight_scale shape must throw");
  std::printf("  [PASS] INT8 embed_tokens quantize/dequantize + BF16/I8([V,1],[V],[],[1]) metadata\n");
}

void test_comfy_nvfp4_transforms() {
  std::vector<std::uint8_t> hi_bytes(131), lo_bytes(131), back_bytes(131);
  for (std::size_t i = 0; i < hi_bytes.size(); ++i) {
    const auto even_nib = static_cast<std::uint8_t>((i * 3 + 1) & 0xFu);
    const auto odd_nib = static_cast<std::uint8_t>((i * 5 + 7) & 0xFu);
    hi_bytes[i] = static_cast<std::uint8_t>((even_nib << 4) | odd_nib);
  }
  te::detail::swap_fp4_nibbles(hi_bytes.data(), lo_bytes.data(), hi_bytes.size());
  for (std::size_t i = 0; i < hi_bytes.size(); ++i) {
    require(linear::nvfp4::unpack_e2m1_lo(lo_bytes[i]) == ((hi_bytes[i] >> 4) & 0xFu) &&
                linear::nvfp4::unpack_e2m1_hi(lo_bytes[i]) == (hi_bytes[i] & 0xFu),
            "hi_first -> lo_first nibble swap mismatch");
  }
  te::detail::swap_fp4_nibbles(lo_bytes.data(), back_bytes.data(), hi_bytes.size());
  require(back_bytes == hi_bytes, "nibble swap must be involutive");

  constexpr int k_rows_a = 256, k_rows_b = 128, k_total_rows = k_rows_a + k_rows_b;
  constexpr int k_cols = 256, k_blocks = k_cols / linear::nvfp4::k_block_elems, k_k64 = k_cols / linear::nvfp4::k_mma_k;
  auto make_swizzled = [&](int rows, int seed, std::vector<std::uint8_t>& linear_out) {
    linear_out.resize(std::size_t(rows) * k_blocks);
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < k_blocks; ++b) {
        linear_out[std::size_t(r) * k_blocks + b] = static_cast<std::uint8_t>(16 + ((r * 7 + b * 13 + seed) % 90));
      }
    }
    const int row_blocks = (rows + 127) / 128;
    std::vector<std::uint8_t> swizzled(std::size_t(row_blocks) * k_k64 * 512, 0u);
    for (int r = 0; r < rows; ++r) {
      const int rb = r / 128, g = (r % 128) / 32, r32 = r % 32;
      for (int k4 = 0; k4 < k_k64; ++k4) {
        const std::size_t dst_off = ((std::size_t(rb) * k_k64 + k4) * 128 + r32 * 4 + g) * 4;
        for (int j = 0; j < 4; ++j) swizzled[dst_off + j] = linear_out[std::size_t(r) * k_blocks + k4 * 4 + j];
      }
    }
    return swizzled;
  };

  std::vector<std::uint8_t> lin_a, lin_b;
  const std::vector<std::uint8_t> swz_a = make_swizzled(k_rows_a, 1, lin_a);
  const std::vector<std::uint8_t> swz_b = make_swizzled(k_rows_b, 29, lin_b);
  std::vector<std::uint32_t> packed(std::size_t(k_k64) * k_total_rows, 0u);
  te::detail::repack_swizzled_nvfp4_scales(swz_a.data(), packed.data(), k_rows_a, k_cols, 0, k_total_rows, 1.0f);
  te::detail::repack_swizzled_nvfp4_scales(swz_b.data(), packed.data(), k_rows_b, k_cols, k_rows_a, k_total_rows, 0.5f);

  for (int r = 0; r < k_rows_a; ++r) {
    for (int k4 = 0; k4 < k_k64; ++k4) {
      const std::uint32_t w = packed[std::size_t(k4) * k_total_rows + r];
      for (int j = 0; j < 4; ++j) {
        const auto got = static_cast<std::uint8_t>((w >> (8 * j)) & 0xFFu);
        require(got == lin_a[std::size_t(r) * k_blocks + k4 * 4 + j], "SWIZZLE_32_4_4 repack mismatch (ratio=1)");
      }
    }
  }
  for (int r = 0; r < k_rows_b; ++r) {
    for (int k4 = 0; k4 < k_k64; ++k4) {
      const std::uint32_t w = packed[std::size_t(k4) * k_total_rows + k_rows_a + r];
      for (int j = 0; j < 4; ++j) {
        const auto got = static_cast<std::uint8_t>((w >> (8 * j)) & 0xFFu);
        const std::uint8_t orig = lin_b[std::size_t(r) * k_blocks + k4 * 4 + j];
        const std::uint8_t want = linear::nvfp4::encode_ue4m3(linear::nvfp4::decode_ue4m3(orig) * 0.5f);
        require(got == want, "SWIZZLE_32_4_4 rescaled repack mismatch (ratio=0.5)");
      }
    }
  }

  const float pre_vals[5] = {0.0625f, 0.75f, 1.0f, 16.5f, 0.0f};
  __nv_bfloat16 pre_bf[5], smooth_bf[5];
  for (int i = 0; i < 5; ++i) pre_bf[i] = bf16::from_f32<__nv_bfloat16>(pre_vals[i]);
  te::detail::invert_pre_quant_scale(pre_bf, smooth_bf, 5);
  for (int i = 0; i < 4; ++i) {
    const float x = 1.375f;
    const float want = x * bf16::to_f32(pre_bf[i]);
    const float got = x / bf16::to_f32(smooth_bf[i]);
    require(std::fabs(got - want) / std::fabs(want) < 0.005f, "invert_pre_quant_scale accuracy mismatch");
  }
  require((1.375f / bf16::to_f32(smooth_bf[4])) == 0.0f, "zero pre_quant_scale must map to zero output");
  std::printf("  [PASS] comfy NVFP4 transforms (hi_first swap + SWIZZLE_32_4_4 repack + split rescale + pre_scale)\n");
}

void test_nvfp4_profile_gate() {
  const gpu::Facts sm86{.cc = 86, .sms = 82, .l2 = 6 << 20, .smem = 100 << 10, .vram = std::size_t(24) << 30};
  const gpu::Facts sm89{.cc = 89, .sms = 128, .l2 = 72 << 20, .smem = 100 << 10, .vram = std::size_t(24) << 30, .has_fp8 = true};
  const gpu::Facts sm120{.cc = 120, .sms = 170, .l2 = 96 << 20, .smem = 100 << 10, .vram = std::size_t(32) << 30, .has_fp8 = true, .has_fp4 = true};

  for (const std::string_view q : {"quant=text=nvfp4", "quant=text=nvfp4a8"}) {
    const std::string_view pair[1] = {q};
    const model::Options opts = model::parse(pair);
    for (const gpu::Facts& f : {sm86, sm89, sm120}) (void)model::pick_profile(f, opts);
  }
  std::printf("  [PASS] text=nvfp4/nvfp4a8 accepted on sm_86, sm_89, and sm_120\n");
}

void test_auto_text_encoder_selection() {
  TempDir dir("tela_test_qwen3vl_auto_select");
  const fs::path te_dir = dir.dir / "text_encoders";
  fs::create_directories(te_dir);
  const fs::path p_bf16 = te_dir / model::k_text_bf16_file;
  const fs::path p_i8 = te_dir / model::k_text_int8_file;
  const fs::path p_w4 = te_dir / model::k_text_w4a8_file;
  const fs::path p_fp4 = te_dir / model::k_text_nvfp4_file;
  const fs::path p_awq = te_dir / model::k_text_nvfp4_awq_file;

  require(model::find_default_text_encoder(dir.dir, true) == model::k_text_int8_file,
          "empty text_encoders dir falls back to int8 filename");
  require(model::find_default_text_encoder(dir.dir, false) == model::k_text_int8_file,
          "empty text_encoders dir falls back to int8 filename on non-Blackwell");

  write_probe_ckpt(p_bf16, ProbeKind::int8);
  require(model::find_default_text_encoder(dir.dir, true) == p_bf16, "sm120 picks bf16 when only bf16 exists");
  require(model::find_default_text_encoder(dir.dir, false) == p_bf16, "non-sm120 picks bf16 when only bf16 exists");

  write_probe_ckpt(p_fp4, ProbeKind::nvfp4_native);
  require(model::find_default_text_encoder(dir.dir, true) == p_fp4, "sm120 prefers nvfp4 over bf16");
  require(model::find_default_text_encoder(dir.dir, false) == p_fp4, "non-sm120 falls back to nvfp4 over bf16");

  write_probe_ckpt(p_awq, ProbeKind::nvfp4_comfy);
  require(model::find_default_text_encoder(dir.dir, true) == p_awq, "sm120 prefers nvfp4_awq over nvfp4");
  require(model::find_default_text_encoder(dir.dir, false) == p_awq, "non-sm120 prefers nvfp4_awq over nvfp4");

  write_probe_ckpt(p_i8, ProbeKind::int8);
  require(model::find_default_text_encoder(dir.dir, true) == p_awq, "sm120 prefers nvfp4_awq over int8");
  require(model::find_default_text_encoder(dir.dir, false) == p_i8, "non-sm120 prefers native int8 over nvfp4_awq");

  write_probe_ckpt(p_w4, ProbeKind::w4a8);
  require(model::find_default_text_encoder(dir.dir, true) == p_awq, "sm120 prefers nvfp4_awq over w4a8");
  require(model::find_default_text_encoder(dir.dir, false) == p_w4, "non-sm120 prefers w4a8 over int8 and nvfp4_awq");

  TempDir awq_only("tela_test_qwen3vl_awq_only");
  fs::create_directories(awq_only.dir / "text_encoders");
  const fs::path only_awq = awq_only.dir / "text_encoders" / model::k_text_nvfp4_awq_file;
  write_probe_ckpt(only_awq, ProbeKind::nvfp4_comfy);
  require(model::find_default_text_encoder(awq_only.dir, false) == only_awq,
          "non-sm120 selects nvfp4_awq when w4a8 and int8 are absent");

  const fs::path root_tela = dir.dir / "root_tela";
  const fs::path root_comfy = dir.dir / "root_comfy";
  fs::create_directories(root_tela / "text_encoders");
  fs::create_directories(root_comfy / "text_encoders");
  const parse::ModelRoot roots[2] = {{root_tela, "tela"}, {root_comfy, "comfyui"}};
  const fs::path tela_fp4 = root_tela / "text_encoders" / model::k_text_nvfp4_file;
  const fs::path comfy_awq = root_comfy / "text_encoders" / model::k_text_nvfp4_awq_file;
  const fs::path comfy_w4 = root_comfy / "text_encoders" / model::k_text_w4a8_file;
  write_probe_ckpt(tela_fp4, ProbeKind::nvfp4_native);
  write_probe_ckpt(comfy_w4, ProbeKind::w4a8);
  require(model::find_default_text_encoder(roots, true) == tela_fp4, "sm120 multi-root picks nvfp4 over w4a8");
  require(model::find_default_text_encoder(roots, false) == comfy_w4, "non-sm120 multi-root skips nvfp4 and picks w4a8");
  write_probe_ckpt(comfy_awq, ProbeKind::nvfp4_comfy);
  require(model::find_default_text_encoder(roots, true) == comfy_awq,
          "sm120 multi-root prefers nvfp4_awq in comfyui over native nvfp4 in tela");

  model::Options opts{};
  opts.text_encoder = p_awq;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::nvfp4a8,
          "auto-detect comfy nvfp4 on sm120 defaults to nvfp4a8");
  require(model::resolve_text_precision(opts, false) == te::WeightPrecision::nvfp4,
          "auto-detect comfy nvfp4 on non-sm120 resolves to nvfp4 BF16 fallback");
  opts.text_encoder = p_fp4;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::nvfp4a8,
          "auto-detect native nvfp4 on sm120 defaults to nvfp4a8");
  require(model::resolve_text_precision(opts, false) == te::WeightPrecision::nvfp4,
          "auto-detect native nvfp4 on non-sm120 resolves to nvfp4 BF16 fallback");
  opts.text_encoder = p_w4;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::w4a8, "auto-detect w4a8 on sm120");
  require(model::resolve_text_precision(opts, false) == te::WeightPrecision::w4a8, "auto-detect w4a8 on non-sm120");
  opts.text_encoder = p_i8;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::int8, "auto-detect int8 on sm120");

  opts.text_precision = te::WeightPrecision::nvfp4;
  opts.has_explicit_text_precision = true;
  opts.text_encoder = p_awq;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::nvfp4,
          "explicit text=nvfp4 W4A4 preserved");
  opts.text_precision = te::WeightPrecision::nvfp4a8;
  require(model::resolve_text_precision(opts, true) == te::WeightPrecision::nvfp4a8,
          "explicit text=nvfp4a8 preserved");
  std::printf("  [PASS] auto text encoder selection & precision detection (Blackwell nvfp4a8 default vs universal w4a8)\n");
}

}

int main() {
  return check::run("text_encoder_nvfp4", [] {
    test_nvfp4_layout();
    test_checkpoint_detection();
    test_int8_embed_tokens();
    test_comfy_nvfp4_transforms();
    test_auto_text_encoder_selection();
    test_nvfp4_profile_gate();
  });
}
