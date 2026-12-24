#include "models/h3/video_vae_fast.h"

#include "models/common/vram.h"
#include "models/h3/kernels/video_vae_fast_kernels.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae_config.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::vae {
namespace {

constexpr int k_fast_ring = 2;
constexpr int k_fast_ff_rows = 4096;
constexpr int k_anchor_heads = 4;
constexpr int k_anchor_head_dim = 64;
constexpr int k_anchor_ch = 512;
constexpr int k_anchor_blocks = 3;
constexpr int k_anchor_groups = 32;
constexpr int k_anchor_time_chunk = 8;
constexpr int k_detail_frames_chunk = 3;
constexpr int k_detail_q_ch = 48;
constexpr int k_detail_h_ch = 24;
constexpr int k_detail_f_ch = 16;
constexpr int k_detail_h_blocks = 2;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

std::string detect_fast_prefix(const Safetensors& st) noexcept {
  if (st.has("blocks.0.attn.to_qkv.weight")) return "";
  if (st.has("decoder.blocks.0.attn.to_qkv.weight")) return "decoder.";
  return "";
}

bool has_fast_probe(const Safetensors& st) noexcept {
  return st.has("blocks.0.attn.to_qkv.weight") || st.has("decoder.blocks.0.attn.to_qkv.weight");
}

std::string resolve_key(const Safetensors& st, const std::string& prefix, std::string_view key) {
  if (!prefix.empty()) {
    std::string pref = prefix + std::string(key);
    if (st.has(pref)) return pref;
  }
  return std::string(key);
}

const TensorView& expect_scale_float(const Safetensors& st, std::string_view name, int rows) {
  return st.at(name).shape.size() == 2 ? expect_float(st, name, {rows, 1}) : expect_float(st, name, {rows});
}

void validate_convrot_marker(const Safetensors& st, const std::string& stem) {
  const std::string mk = stem + ".comfy_quant";
  if (!st.has(mk)) return;
  const TensorView& mv = st.at(mk);
  if (mv.dtype != Dtype::u8 || mv.bytes == 0) return;
  const std::string text(reinterpret_cast<const char*>(mv.data), mv.bytes);
  if (text.find("int8_tensorwise") == std::string::npos)
    throw std::runtime_error(mk + ": unsupported quantization format in fast VAE checkpoint: " + text);
  if (text.find("\"convrot\"") != std::string::npos && text.find("true") == std::string::npos)
    throw std::runtime_error(mk + ": non-convrot int8 fast VAE weights are not supported");
}

std::vector<std::pair<int, int>> build_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = div_up(n + shift, size);
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

void gemm_bf16(nn::Ctx& c, const __nv_bfloat16* w, const __nv_bfloat16* x, __nv_bfloat16* y,
               const __nv_bfloat16* bias, int m, int n, int k, void* blas_ws) {
  if (c.is_measuring() || m <= 0) return;
  linear::DenseGemm g{};
  g.w = w;
  g.x = x;
  g.y = y;
  g.bias = bias;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.workspace = blas_ws;
  g.workspace_bytes = k_blas_ws_bytes;
  if (linear::try_dense_gemm(g, c.stream)) return;
  g.bias = nullptr;
  linear::dense_gemm(g, c.stream);
  if (bias) norm::add_bias(y, bias, m, n, c.stream);
}

// ------------------------------------------------------------------ weight layouts

struct FastLayerBf16 {
  __nv_bfloat16 *qkv_w = nullptr, *qkv_b = nullptr;
  __nv_bfloat16 *out_w = nullptr, *out_b = nullptr;
  __nv_bfloat16 *w1_w = nullptr, *w1_b = nullptr;
  __nv_bfloat16 *w2_w = nullptr, *w2_b = nullptr;

  static FastLayerBf16 carve(Bump& b) {
    return {
        .qkv_w = b.alloc<__nv_bfloat16>(std::size_t(k_dec_qkv_dim) * k_dec_dim, 128),
        .qkv_b = b.alloc<__nv_bfloat16>(k_dec_qkv_dim, 128),
        .out_w = b.alloc<__nv_bfloat16>(std::size_t(k_dec_dim) * k_dec_dim, 128),
        .out_b = b.alloc<__nv_bfloat16>(k_dec_dim, 128),
        .w1_w = b.alloc<__nv_bfloat16>(std::size_t(k_dec_ff_w1_dim) * k_dec_dim, 128),
        .w1_b = b.alloc<__nv_bfloat16>(k_dec_ff_w1_dim, 128),
        .w2_w = b.alloc<__nv_bfloat16>(std::size_t(k_dec_dim) * k_dec_ff_dim, 128),
        .w2_b = b.alloc<__nv_bfloat16>(k_dec_dim, 128),
    };
  }
};

nn::Linear carve_int8_linear(Bump& b, int rows, int cols) {
  linear::Weight w{};
  w.rows = rows;
  w.cols = cols;
  w.codes = b.alloc<std::int8_t>(std::size_t(rows) * cols, 128);
  w.scale = b.alloc<float>(std::size_t(rows), 128);
  w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
  return {.w = w, .format = linear::Format::int8, .path = linear::Path::base, .branch = {}, .chunk_rows = 0};
}

struct FastLayerInt8 {
  nn::Linear qkv{}, out{}, w1{}, w2{};

  static FastLayerInt8 carve(Bump& b) {
    return {
        .qkv = carve_int8_linear(b, k_dec_qkv_dim, k_dec_dim),
        .out = carve_int8_linear(b, k_dec_dim, k_dec_dim),
        .w1 = carve_int8_linear(b, k_dec_ff_w1_dim, k_dec_dim),
        .w2 = carve_int8_linear(b, k_dec_dim, k_dec_ff_dim),
    };
  }
};

struct AnchorWeights {
  __nv_bfloat16* k_proj_w = nullptr;     // [256, 2048]
  float* query = nullptr;                // [4, 64]
  __nv_bfloat16* proj_w = nullptr;       // [512, 6144]
  __nv_bfloat16* proj_b = nullptr;       // [512]
  __nv_bfloat16* conv_w[k_anchor_blocks] = {};
  __nv_bfloat16* conv_b[k_anchor_blocks] = {};
  float* norm_w[k_anchor_blocks] = {};
  float* norm_b[k_anchor_blocks] = {};
  __nv_bfloat16* tap_gate_w[2] = {};     // [512, 2560]
  __nv_bfloat16* tap_gate_b[2] = {};     // [512]
  __nv_bfloat16* tap_up_w[2] = {};       // [2048, 512]
  __nv_bfloat16* tap_up_b[2] = {};       // [2048]
};

struct DenseResWeights {
  __nv_bfloat16 *conv_w = nullptr, *conv_b = nullptr;
  __nv_bfloat16 *tconv_w = nullptr, *tconv_b = nullptr;
  float *norm_w = nullptr, *norm_b = nullptr;
};

struct DWResWeights {
  __nv_bfloat16 *dw_w = nullptr, *dw_b = nullptr;
  float* tdw_w = nullptr;  // [3, 16]
  __nv_bfloat16 *pw1_w = nullptr, *pw1_b = nullptr;
  __nv_bfloat16 *pw2_w = nullptr, *pw2_b = nullptr;
};

struct DetailWeights {
  __nv_bfloat16 *detail_in_w = nullptr, *detail_in_b = nullptr;  // [3072, 2048]
  __nv_bfloat16 *rgb_q_w = nullptr, *rgb_q_b = nullptr;          // [48, 3]
  std::vector<DenseResWeights> q_blocks;
  __nv_bfloat16 *up_h_w = nullptr, *up_h_b = nullptr;            // [96, 48]
  __nv_bfloat16 *rgb_h_w = nullptr, *rgb_h_b = nullptr;          // [24, 3]
  DenseResWeights h_blocks[k_detail_h_blocks];
  __nv_bfloat16 *up_f_w = nullptr, *up_f_b = nullptr;            // [64, 24]
  __nv_bfloat16 *rgb_f_w = nullptr, *rgb_f_b = nullptr;          // [16, 3]
  std::vector<DWResWeights> f_blocks;
  __nv_bfloat16 *out_w = nullptr, *out_b = nullptr;              // [3, 16, 3, 3]
};

struct FastStaticWeights {
  float *lat_mean = nullptr, *lat_std = nullptr;
  float *post_q_w = nullptr, *post_q_b = nullptr;
  float *x_emb_w = nullptr, *x_emb_b = nullptr;
  __nv_bfloat16* reg_tokens = nullptr;  // [4, 2048]
  float *norm1 = nullptr, *scale1 = nullptr, *norm2 = nullptr, *scale2 = nullptr;
  float *norm_out_w = nullptr, *norm_out_b = nullptr;
  __nv_bfloat16 *proj_out_w = nullptr, *proj_out_b = nullptr;
  AnchorWeights anchor{};
  DetailWeights detail{};
};

FastStaticWeights carve_fast_static(Bump& b, const FastConfig& cfg) {
  FastStaticWeights sw{};
  const std::size_t vec_l = std::size_t(cfg.num_layers) * k_dec_dim;
  sw.lat_mean = b.alloc<float>(k_latent_channels, 256);
  sw.lat_std = b.alloc<float>(k_latent_channels, 256);
  sw.post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels, 256);
  sw.post_q_b = b.alloc<float>(k_latent_channels, 256);
  sw.x_emb_w = b.alloc<float>(std::size_t(k_dec_dim) * k_latent_channels, 256);
  sw.x_emb_b = b.alloc<float>(k_dec_dim, 256);
  sw.reg_tokens = b.alloc<__nv_bfloat16>(std::size_t(cfg.num_registers) * k_dec_dim, 256);
  sw.norm1 = b.alloc<float>(vec_l, 256);
  sw.scale1 = b.alloc<float>(vec_l, 256);
  sw.norm2 = b.alloc<float>(vec_l, 256);
  sw.scale2 = b.alloc<float>(vec_l, 256);
  sw.norm_out_w = b.alloc<float>(k_dec_dim, 256);
  sw.norm_out_b = b.alloc<float>(k_dec_dim, 256);
  sw.proj_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_dec_proj_out_dim) * k_dec_dim, 256);
  sw.proj_out_b = b.alloc<__nv_bfloat16>(k_dec_proj_out_dim, 256);

  if (cfg.use_anchor) {
    auto& a = sw.anchor;
    a.k_proj_w = b.alloc<__nv_bfloat16>(std::size_t(k_anchor_heads * k_anchor_head_dim) * k_dec_dim, 128);
    a.query = b.alloc<float>(k_anchor_heads * k_anchor_head_dim, 128);
    a.proj_w = b.alloc<__nv_bfloat16>(std::size_t(k_anchor_ch) * (3 * k_dec_dim), 128);
    a.proj_b = b.alloc<__nv_bfloat16>(k_anchor_ch, 128);
    for (int i = 0; i < k_anchor_blocks; ++i) {
      a.conv_w[i] = b.alloc<__nv_bfloat16>(std::size_t(k_anchor_ch) * k_anchor_ch * 9, 128);
      a.conv_b[i] = b.alloc<__nv_bfloat16>(k_anchor_ch, 128);
      a.norm_w[i] = b.alloc<float>(k_anchor_ch, 128);
      a.norm_b[i] = b.alloc<float>(k_anchor_ch, 128);
    }
    for (int i = 0; i < 2; ++i) {
      a.tap_gate_w[i] = b.alloc<__nv_bfloat16>(std::size_t(k_anchor_ch) * (k_dec_dim + k_anchor_ch), 128);
      a.tap_gate_b[i] = b.alloc<__nv_bfloat16>(k_anchor_ch, 128);
      a.tap_up_w[i] = b.alloc<__nv_bfloat16>(std::size_t(k_dec_dim) * k_anchor_ch, 128);
      a.tap_up_b[i] = b.alloc<__nv_bfloat16>(k_dec_dim, 128);
    }
  }
  if (cfg.use_detail) {
    auto& d = sw.detail;
    d.detail_in_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_q_ch * 64) * k_dec_dim, 128);
    d.detail_in_b = b.alloc<__nv_bfloat16>(k_detail_q_ch * 64, 128);
    d.rgb_q_w = b.alloc<__nv_bfloat16>(k_detail_q_ch * 3, 128);
    d.rgb_q_b = b.alloc<__nv_bfloat16>(k_detail_q_ch, 128);
    d.q_blocks.resize(cfg.q_dil.size());
    for (auto& qb : d.q_blocks) {
      qb.conv_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_q_ch) * k_detail_q_ch * 9, 128);
      qb.conv_b = b.alloc<__nv_bfloat16>(k_detail_q_ch, 128);
      qb.tconv_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_q_ch) * (3 * k_detail_q_ch), 128);
      qb.tconv_b = b.alloc<__nv_bfloat16>(k_detail_q_ch, 128);
      qb.norm_w = b.alloc<float>(k_detail_q_ch, 128);
      qb.norm_b = b.alloc<float>(k_detail_q_ch, 128);
    }
    d.up_h_w = b.alloc<__nv_bfloat16>(std::size_t(96) * k_detail_q_ch, 128);
    d.up_h_b = b.alloc<__nv_bfloat16>(96, 128);
    d.rgb_h_w = b.alloc<__nv_bfloat16>(k_detail_h_ch * 3, 128);
    d.rgb_h_b = b.alloc<__nv_bfloat16>(k_detail_h_ch, 128);
    for (auto& hb : d.h_blocks) {
      hb.conv_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_h_ch) * k_detail_h_ch * 9, 128);
      hb.conv_b = b.alloc<__nv_bfloat16>(k_detail_h_ch, 128);
      hb.tconv_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_h_ch) * (3 * k_detail_h_ch), 128);
      hb.tconv_b = b.alloc<__nv_bfloat16>(k_detail_h_ch, 128);
      hb.norm_w = b.alloc<float>(k_detail_h_ch, 128);
      hb.norm_b = b.alloc<float>(k_detail_h_ch, 128);
    }
    d.up_f_w = b.alloc<__nv_bfloat16>(std::size_t(64) * k_detail_h_ch, 128);
    d.up_f_b = b.alloc<__nv_bfloat16>(64, 128);
    d.rgb_f_w = b.alloc<__nv_bfloat16>(k_detail_f_ch * 3, 128);
    d.rgb_f_b = b.alloc<__nv_bfloat16>(k_detail_f_ch, 128);
    d.f_blocks.resize(std::size_t(cfg.f_depth));
    for (auto& fb : d.f_blocks) {
      fb.dw_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_f_ch) * 9, 128);
      fb.dw_b = b.alloc<__nv_bfloat16>(k_detail_f_ch, 128);
      fb.tdw_w = b.alloc<float>(std::size_t(3) * k_detail_f_ch, 128);
      fb.pw1_w = b.alloc<__nv_bfloat16>(std::size_t(32) * k_detail_f_ch, 128);
      fb.pw1_b = b.alloc<__nv_bfloat16>(32, 128);
      fb.pw2_w = b.alloc<__nv_bfloat16>(std::size_t(k_detail_f_ch) * 32, 128);
      fb.pw2_b = b.alloc<__nv_bfloat16>(k_detail_f_ch, 128);
    }
    d.out_w = b.alloc<__nv_bfloat16>(std::size_t(3) * k_detail_f_ch * 9, 128);
    d.out_b = b.alloc<__nv_bfloat16>(3, 128);
  }
  return sw;
}

std::size_t fast_static_bytes(const FastConfig& cfg) {
  Bump b = Bump::measure();
  (void)carve_fast_static(b, cfg);
  return b.bytes();
}

std::size_t fast_layer_slot_bytes(bool is_int8) {
  Bump b = Bump::measure();
  if (is_int8) (void)FastLayerInt8::carve(b);
  else (void)FastLayerBf16::carve(b);
  return b.bytes();
}

// ------------------------------------------------------------------ execution helpers

struct FastPersistent {
  std::byte *dev_static = nullptr, *dev_layers = nullptr, *dev_ring = nullptr;
  void* dev_blas_ws = nullptr;
  float* dev_z = nullptr;           // [24, T_eff, H, W]
  __nv_bfloat16* dev_x = nullptr;   // [N, 2048]
  __nv_bfloat16* dev_anchor = nullptr;  // [H*W, 512] if use_anchor
  float2* dev_rope[2] = {};         // [N, 24] per parity
  int* dev_starts = nullptr;        // [nb + 1]
};

FastPersistent carve_fast_persistent(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo,
                                     std::size_t static_bytes, std::size_t slot_bytes, bool resident) {
  FastPersistent p{};
  p.dev_static = static_cast<std::byte*>(c.alloc_ws(static_bytes).data);
  if (resident)
    p.dev_layers = static_cast<std::byte*>(c.alloc_ws(std::size_t(cfg.num_layers) * slot_bytes).data);
  else
    p.dev_ring = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_ring_slots) * slot_bytes).data);
  p.dev_blas_ws = c.alloc_ws(k_blas_ws_bytes).data;
  p.dev_z = c.alloc<float>(k_latent_channels * geo.T, geo.H * geo.W).data;
  p.dev_x = c.alloc<__nv_bfloat16>(geo.N, k_dec_dim).data;
  if (cfg.use_anchor) p.dev_anchor = c.alloc<__nv_bfloat16>(geo.H * geo.W, k_anchor_ch).data;
  p.dev_rope[0] = c.alloc<float2>(geo.N, k_dec_rope_pairs).data;
  p.dev_rope[1] = c.alloc<float2>(geo.N, k_dec_rope_pairs).data;
  p.dev_starts = c.alloc<int>(geo.nb + 1, 1).data;
  return p;
}

void run_anchor_2d(nn::Ctx& c, const FastStaticWeights& sw, const FastPersistent& pers, int T, int H, int W) {
  auto scope = c.scope();
  const int hw = H * W;
  const int tc_max = std::min(k_anchor_time_chunk, T);
  auto logits = c.alloc<float>(T * hw, k_anchor_heads);
  auto e_buf = c.alloc<__nv_bfloat16>(tc_max * hw, k_dec_dim);
  auto kk_buf = c.alloc<__nv_bfloat16>(tc_max * hw, k_anchor_heads * k_anchor_head_dim);
  if (!c.is_measuring()) {
    for (int t0 = 0; t0 < T; t0 += k_anchor_time_chunk) {
      const int tc = std::min(k_anchor_time_chunk, T - t0);
      launch_fast_embed_block(pers.dev_z, T, t0, tc, H, W, sw.lat_mean, sw.lat_std, sw.post_q_w, sw.post_q_b,
                              sw.x_emb_w, sw.x_emb_b, nullptr, 0, e_buf.data, c.stream);
      gemm_bf16(c, sw.anchor.k_proj_w, e_buf.data, kk_buf.data, nullptr, tc * hw,
                k_anchor_heads * k_anchor_head_dim, k_dec_dim, pers.dev_blas_ws);
      launch_anchor_logits(kk_buf.data, sw.anchor.query, tc, hw, k_anchor_heads, k_anchor_head_dim,
                           logits.data + std::size_t(t0) * hw * k_anchor_heads, c.stream);
    }
    launch_anchor_softmax_t(logits.data, T, hw, k_anchor_heads, c.stream);
  }

  auto s1 = c.alloc<float>(hw, k_dec_dim);
  auto s2 = c.alloc<float>(hw, k_dec_dim);
  auto pool = c.alloc<float>(hw, k_dec_dim);
  if (!c.is_measuring()) {
    for (int t0 = 0; t0 < T; t0 += k_anchor_time_chunk) {
      const int tc = std::min(k_anchor_time_chunk, T - t0);
      launch_fast_embed_block(pers.dev_z, T, t0, tc, H, W, sw.lat_mean, sw.lat_std, sw.post_q_w, sw.post_q_b,
                              sw.x_emb_w, sw.x_emb_b, nullptr, 0, e_buf.data, c.stream);
      launch_anchor_accum(e_buf.data, logits.data + std::size_t(t0) * hw * k_anchor_heads, tc, hw, k_dec_dim,
                          k_anchor_heads, t0 == 0, s1.data, s2.data, pool.data, c.stream);
    }
  }

  {
    auto feat_scope = c.scope();
    auto feat = c.alloc<__nv_bfloat16>(hw, 3 * k_dec_dim);
    if (!c.is_measuring())
      launch_anchor_finalize_feat(s1.data, s2.data, pool.data, T, hw, k_dec_dim, feat.data, c.stream);
    gemm_bf16(c, sw.anchor.proj_w, feat.data, pers.dev_anchor, sw.anchor.proj_b, hw, k_anchor_ch,
              3 * k_dec_dim, pers.dev_blas_ws);
  }

  // 3 residual 3x3 Conv2D + GroupNorm(32, 512) + SiLU blocks over [1, H, W, 512]
  auto col = c.alloc<__nv_bfloat16>(hw, k_anchor_ch * 9);
  auto conv_out = c.alloc<__nv_bfloat16>(hw, k_anchor_ch);
  auto gn_out = c.alloc<__nv_bfloat16>(hw, k_anchor_ch);
  auto gn_ws = c.alloc_ws(norm::group_norm_workspace_bytes(1, hw, k_anchor_groups));
  if (!c.is_measuring()) {
    for (int i = 0; i < k_anchor_blocks; ++i) {
      launch_im2col_nhwc_bf16(pers.dev_anchor, 1, H, W, k_anchor_ch, 1, col.data, c.stream);
      gemm_bf16(c, sw.anchor.conv_w[i], col.data, conv_out.data, sw.anchor.conv_b[i], hw, k_anchor_ch,
                k_anchor_ch * 9, pers.dev_blas_ws);
      norm::group_norm_bf16(conv_out.data, sw.anchor.norm_w[i], sw.anchor.norm_b[i], gn_out.data, gn_ws.data,
                            1, hw, k_anchor_ch, k_anchor_groups, k_dec_eps, true, c.stream);
      norm::add_inplace(pers.dev_anchor, gn_out.data, std::size_t(hw) * k_anchor_ch, c.stream);
    }
  }
}

void run_tap(nn::Ctx& c, const FastStaticWeights& sw, const FastPersistent& pers, const FastGeometry& geo,
             int tap_idx) {
  auto scope = c.scope();
  const int hw = geo.H * geo.W;
  const int max_n_t = std::min(5, geo.T);
  const int max_rows = max_n_t * hw;
  auto cat_buf = c.alloc<__nv_bfloat16>(max_rows, k_dec_dim + k_anchor_ch);
  auto gate_buf = c.alloc<__nv_bfloat16>(max_rows, k_anchor_ch);
  auto up_buf = c.alloc<__nv_bfloat16>(max_rows, k_dec_dim);
  if (c.is_measuring()) return;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.rows[b].first;
    const int r1 = geo.rows[b].second;
    const int tok_rows = (r1 - r0) - geo.S;
    const int n_t = tok_rows / hw;
    __nv_bfloat16* h = pers.dev_x + std::size_t(r0) * k_dec_dim;
    launch_tap_cat_bf16(h, pers.dev_anchor, n_t, hw, k_dec_dim, k_anchor_ch, cat_buf.data, c.stream);
    gemm_bf16(c, sw.anchor.tap_gate_w[tap_idx], cat_buf.data, gate_buf.data, sw.anchor.tap_gate_b[tap_idx],
              tok_rows, k_anchor_ch, k_dec_dim + k_anchor_ch, pers.dev_blas_ws);
    launch_tap_gate_mul_bf16(gate_buf.data, pers.dev_anchor, n_t, hw, k_anchor_ch, gate_buf.data, c.stream);
    gemm_bf16(c, sw.anchor.tap_up_w[tap_idx], gate_buf.data, up_buf.data, sw.anchor.tap_up_b[tap_idx],
              tok_rows, k_dec_dim, k_anchor_ch, pers.dev_blas_ws);
    norm::add_inplace(h, up_buf.data, std::size_t(tok_rows) * k_dec_dim, c.stream);
  }
}

void run_qkv_bf16(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerBf16& lw,
                  const FastPersistent& pers, __nv_bfloat16* x_rows, int nrows, __nv_bfloat16* qkv_dst) {
  auto scope = c.scope();
  auto n1 = c.alloc<__nv_bfloat16>(nrows, k_dec_dim);
  if (!c.is_measuring())
    norm::rms_norm(x_rows, sw.norm1 + std::size_t(l) * k_dec_dim, nrows, k_dec_dim, k_dec_eps, n1.data, c.stream);
  gemm_bf16(c, lw.qkv_w, n1.data, qkv_dst, lw.qkv_b, nrows, k_dec_qkv_dim, k_dec_dim, pers.dev_blas_ws);
}

void run_qkv_int8(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerInt8& lw,
                  __nv_bfloat16* x_rows, int nrows, __nv_bfloat16* qkv_dst) {
  auto scope = c.scope();
  auto ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, nrows, k_dec_dim));
  const auto coded = nn::CodedTensor::at(linear::Format::int8, linear::Path::base, ws.data, nrows, k_dec_dim);
  if (!c.is_measuring()) {
    launch_fast_rms_norm_quant_int8(nrows, x_rows, sw.norm1 + std::size_t(l) * k_dec_dim,
                                    static_cast<std::int8_t*>(coded.codes), coded.scale, c.stream);
  }
  nn::Tensor<__nv_bfloat16> qkv_t{qkv_dst, nrows, k_dec_qkv_dim};
  lw.qkv.forward_coded(c, coded, qkv_t);
}

void run_post_bf16(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerBf16& lw,
                   const FastPersistent& pers, __nv_bfloat16* attn_rows, __nv_bfloat16* x_rows, int nrows) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int i = 0; i < nrows; i += k_fast_ff_rows) {
    auto scope = c.scope();
    const int sr = std::min(k_fast_ff_rows, nrows - i);
    __nv_bfloat16* x_sub = x_rows + std::size_t(i) * k_dec_dim;
    __nv_bfloat16* a_sub = attn_rows + std::size_t(i) * k_dec_dim;
    auto tmp = c.alloc<__nv_bfloat16>(sr, k_dec_dim);
    gemm_bf16(c, lw.out_w, a_sub, tmp.data, lw.out_b, sr, k_dec_dim, k_dec_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) launch_fast_add_scaled_bf16(x_sub, tmp.data, sw.scale1 + vec_off, sr, k_dec_dim, c.stream);

    if (!c.is_measuring())
      norm::rms_norm(x_sub, sw.norm2 + vec_off, sr, k_dec_dim, k_dec_eps, tmp.data, c.stream);
    auto mid = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
    {
      auto w1_scope = c.scope();
      auto w1 = c.alloc<__nv_bfloat16>(sr, k_dec_ff_w1_dim);
      gemm_bf16(c, lw.w1_w, tmp.data, w1.data, lw.w1_b, sr, k_dec_ff_w1_dim, k_dec_dim, pers.dev_blas_ws);
      if (!c.is_measuring()) norm::swiglu(w1.data, mid.data, sr, k_dec_ff_dim, c.stream);
    }
    gemm_bf16(c, lw.w2_w, mid.data, tmp.data, lw.w2_b, sr, k_dec_dim, k_dec_ff_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) launch_fast_add_scaled_bf16(x_sub, tmp.data, sw.scale2 + vec_off, sr, k_dec_dim, c.stream);
  }
}

void run_post_int8(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerInt8& lw,
                   __nv_bfloat16* attn_rows, __nv_bfloat16* x_rows, int nrows) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int i = 0; i < nrows; i += k_fast_ff_rows) {
    auto scope = c.scope();
    const int sr = std::min(k_fast_ff_rows, nrows - i);
    __nv_bfloat16* x_sub = x_rows + std::size_t(i) * k_dec_dim;
    __nv_bfloat16* a_sub = attn_rows + std::size_t(i) * k_dec_dim;
    {
      auto out_scope = c.scope();
      auto out_y = lw.out(c, nn::Tensor<const __nv_bfloat16>{a_sub, sr, k_dec_dim});
      if (!c.is_measuring())
        launch_fast_add_scaled_bf16(x_sub, out_y.data, sw.scale1 + vec_off, sr, k_dec_dim, c.stream);
    }
    auto mid = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
    {
      auto w1_scope = c.scope();
      auto ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, sr, k_dec_dim));
      const auto cur8 = nn::CodedTensor::at(linear::Format::int8, linear::Path::base, ws.data, sr, k_dec_dim);
      if (!c.is_measuring()) {
        launch_fast_rms_norm_quant_int8(sr, x_sub, sw.norm2 + vec_off, static_cast<std::int8_t*>(cur8.codes),
                                        cur8.scale, c.stream);
        linear::int8::multiply_swiglu(cur8.view(), lw.w1.w, mid.data, c.stream);
      }
    }
    auto w2_y = lw.w2(c, nn::Tensor<const __nv_bfloat16>{mid.data, sr, k_dec_ff_dim});
    if (!c.is_measuring())
      launch_fast_add_scaled_bf16(x_sub, w2_y.data, sw.scale2 + vec_off, sr, k_dec_dim, c.stream);
  }
}

void run_backbone_stream(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo,
                         const FastStaticWeights& sw, const FastPersistent& pers,
                         Ring* ring, const gpu::Event* layer_ready, std::size_t slot_bytes) {
  auto scope = c.scope();
  const int ring_rows = k_fast_ring * geo.slot_rows;
  auto ring_qkv = c.alloc<__nv_bfloat16>(ring_rows, k_dec_qkv_dim);
  auto ring_attn_out = c.alloc<__nv_bfloat16>(ring_rows, k_dec_dim);

  int max_win_rows = 1, max_segs = 2;
  for (int p = 0; p < 2; ++p)
    for (const auto& bv : geo.shifts[p].windows_at)
      for (const auto& wb : bv) {
        max_win_rows = std::max(max_win_rows, int(wb.qi.size()));
        max_segs = std::max(max_segs, int(wb.segs.size()));
      }

  auto win_qkv = c.alloc<__nv_bfloat16>(max_win_rows, k_dec_qkv_dim);
  auto win_out = c.alloc<__nv_bfloat16>(max_win_rows, k_dec_dim);
  auto dev_qi = c.alloc<int>(max_win_rows, 1);
  auto dev_segs = c.alloc<int>(max_segs, 1);
  auto dev_gk = c.alloc<int>(2 * geo.S, 1);
  auto prefix_kv = c.alloc<__nv_bfloat16>(2 * k_dec_heads * (2 * geo.S), k_dec_head_dim);

  if (c.is_measuring()) {
    Bump lb = Bump::measure();
    if (cfg.is_int8) {
      const auto lw = FastLayerInt8::carve(lb);
      run_qkv_int8(c, 0, sw, lw, nullptr, geo.slot_rows, nullptr);
      run_post_int8(c, 0, sw, lw, nullptr, nullptr, geo.slot_rows);
    } else {
      const auto lw = FastLayerBf16::carve(lb);
      run_qkv_bf16(c, 0, sw, lw, pers, nullptr, geo.slot_rows, nullptr);
      run_post_bf16(c, 0, sw, lw, pers, nullptr, nullptr, geo.slot_rows);
    }
    if (cfg.use_anchor) run_tap(c, sw, pers, geo, 0);
    return;
  }

  gpu::PaceWindow pace_window;
  for (int l = 0; l < cfg.num_layers; ++l) {
    if (cfg.use_anchor && l == cfg.tap_at) run_tap(c, sw, pers, geo, 0);

    if (layer_ready) layer_ready[l].wait_on(c.stream);
    Ring::Guard lease = ring ? ring->lease(l) : Ring::Guard{};
    std::byte* lptr = pers.dev_layers ? (pers.dev_layers + std::size_t(l) * slot_bytes)
                                      : const_cast<std::byte*>(lease.ptr);
    Bump lb = Bump::over(lptr, slot_bytes);
    const FastLayerInt8 lw_i8 = cfg.is_int8 ? FastLayerInt8::carve(lb) : FastLayerInt8{};
    const FastLayerBf16 lw_bf = !cfg.is_int8 ? FastLayerBf16::carve(lb) : FastLayerBf16{};

    const FastShiftPlan& sh = geo.shifts[l & 1];
    const float2* rope_tbl = pers.dev_rope[l & 1];

    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.rows[b].first;
      const int r1 = geo.rows[b].second;
      const int nrows = r1 - r0;
      const int s0 = (b % k_fast_ring) * geo.slot_rows;
      __nv_bfloat16* x_blk = pers.dev_x + std::size_t(r0) * k_dec_dim;
      __nv_bfloat16* qkv_slot = ring_qkv.row(s0);

      if (cfg.is_int8) run_qkv_int8(c, l, sw, lw_i8, x_blk, nrows, qkv_slot);
      else run_qkv_bf16(c, l, sw, lw_bf, pers, x_blk, nrows, qkv_slot);

      // In-place per-head RMSNorm + split-half RoPE on qkv_slot
      {
        flash::Args prep = nn::interleaved_qkv(nn::Tensor<__nv_bfloat16>{qkv_slot, nrows, k_dec_qkv_dim},
                                               nn::Tensor<__nv_bfloat16>{nullptr, nrows, k_dec_dim},
                                               k_dec_heads, k_dec_head_dim,
                                               rope_tbl + std::size_t(r0) * k_dec_rope_pairs, k_dec_rope_pairs);
        prep.qk_rms(k_dec_eps);
        prep.prepare_only = true;
        nn::attend(c, prep);
      }

      // Window attention batches triggered at block b
      for (const FastWindowBatch& wb : sh.windows_at[b]) {
        const int w_rows = int(wb.qi.size());
        const int n_wins = int(wb.segs.size()) - 1;
        const int p_rows = int(wb.gk.size());
        CUDA_CHECK(cudaMemcpyAsync(dev_qi.data, wb.qi.data(), std::size_t(w_rows) * sizeof(int),
                                   cudaMemcpyHostToDevice, c.stream));
        CUDA_CHECK(cudaMemcpyAsync(dev_gk.data, wb.gk.data(), std::size_t(p_rows) * sizeof(int),
                                   cudaMemcpyHostToDevice, c.stream));
        if (n_wins > 1) {
          CUDA_CHECK(cudaMemcpyAsync(dev_segs.data, wb.segs.data(), wb.segs.size() * sizeof(int),
                                     cudaMemcpyHostToDevice, c.stream));
        }
        launch_fast_gather_rows(ring_qkv.data, dev_qi.data, w_rows, k_dec_qkv_dim, win_qkv.data, c.stream);
        launch_fast_pack_prefix_kv(ring_qkv.data, dev_gk.data, p_rows, k_dec_heads, k_dec_head_dim,
                                   prefix_kv.data, c.stream);
        flash::Args fa = nn::interleaved_qkv(win_qkv.slice(0, w_rows), win_out.slice(0, w_rows),
                                             k_dec_heads, k_dec_head_dim);
        fa.full().prefix_kv(prefix_kv.data, p_rows);
        if (n_wins > 1) fa.with_segments(dev_segs.data, n_wins);
        nn::attend(c, fa);
        launch_fast_scatter_rows(win_out.data, dev_qi.data, w_rows, k_dec_dim, ring_attn_out.data, c.stream);
      }

      // Global tokens attend to all rows of their own native block
      {
        const int g_slot0 = s0 + nrows - geo.S;
        flash::Args ga{};
        ga.q = ring_qkv.row(g_slot0);
        ga.k = qkv_slot + k_dec_head_dim;
        ga.v = qkv_slot + 2 * k_dec_head_dim;
        ga.row_stride = k_dec_qkv_dim;
        ga.head_stride = 3 * k_dec_head_dim;
        ga.kv_row_stride = k_dec_qkv_dim;
        ga.kv_head_stride = 3 * k_dec_head_dim;
        ga.rows = geo.S;
        ga.kv_rows = nrows;
        ga.q_heads = k_dec_heads;
        ga.kv_heads = k_dec_heads;
        ga.head_dim = k_dec_head_dim;
        ga.mask = flash::Mask::full;
        ga.out = ring_attn_out.row(g_slot0);
        nn::attend(c, ga);
      }

      // Post-attention + MLP for blocks finished at step b
      for (int blk_c : sh.blocks_at[b]) {
        const int c0 = geo.rows[blk_c].first;
        const int c1 = geo.rows[blk_c].second;
        const int cn = c1 - c0;
        const int cs = (blk_c % k_fast_ring) * geo.slot_rows;
        if (cfg.is_int8)
          run_post_int8(c, l, sw, lw_i8, ring_attn_out.row(cs), pers.dev_x + std::size_t(c0) * k_dec_dim, cn);
        else
          run_post_bf16(c, l, sw, lw_bf, pers, ring_attn_out.row(cs), pers.dev_x + std::size_t(c0) * k_dec_dim, cn);
      }
    }
    gpu::pace(c.stream);
  }
}

// ------------------------------------------------------------------ DetailHead execution

struct DetailStateBufs {
  struct Slot {
    __nv_bfloat16* cur = nullptr;
    __nv_bfloat16* next = nullptr;
    bool valid = false;
  };
  std::vector<Slot> q_st;
  Slot h_st[k_detail_h_blocks];
  std::vector<Slot> f_st;

  void carve(nn::Ctx& c, const FastConfig& cfg, int H_lat, int W_lat) {
    const int hw_q = (H_lat * 4) * (W_lat * 4);
    const int hw_h = (H_lat * 8) * (W_lat * 8);
    const int hw_f = (H_lat * 16) * (W_lat * 16);
    q_st.resize(cfg.q_dil.size());
    for (auto& s : q_st) {
      s.cur = c.alloc<__nv_bfloat16>(2 * hw_q, k_detail_q_ch).data;
      s.next = c.alloc<__nv_bfloat16>(2 * hw_q, k_detail_q_ch).data;
      s.valid = false;
    }
    for (auto& s : h_st) {
      s.cur = c.alloc<__nv_bfloat16>(2 * hw_h, k_detail_h_ch).data;
      s.next = c.alloc<__nv_bfloat16>(2 * hw_h, k_detail_h_ch).data;
      s.valid = false;
    }
    f_st.resize(std::size_t(cfg.f_depth));
    for (auto& s : f_st) {
      s.cur = c.alloc<__nv_bfloat16>(2 * hw_f, k_detail_f_ch).data;
      s.next = c.alloc<__nv_bfloat16>(2 * hw_f, k_detail_f_ch).data;
      s.valid = false;
    }
  }
};

void run_dense_res_block(nn::Ctx& c, const DenseResWeights& bw, DetailStateBufs::Slot& slot, int F, int H, int W,
                         int C, int groups, int dil, __nv_bfloat16* x_inout, void* blas_ws) {
  auto scope = c.scope();
  const int hw = H * W;
  auto conv_out = c.alloc<__nv_bfloat16>(F * hw, C);
  // Frame-by-frame im2col + BF16 TensorCore GEMM keeps peak workspace tiny
  {
    auto col_scope = c.scope();
    auto col = c.alloc<__nv_bfloat16>(hw, C * 9);
    if (!c.is_measuring()) {
      for (int f = 0; f < F; ++f) {
        launch_im2col_nhwc_bf16(x_inout + std::size_t(f) * hw * C, 1, H, W, C, dil, col.data, c.stream);
        gemm_bf16(c, bw.conv_w, col.data, conv_out.data + std::size_t(f) * hw * C, bw.conv_b, hw, C, C * 9,
                  blas_ws);
      }
    }
  }
  auto mix_out = c.alloc<__nv_bfloat16>(F * hw, C);
  {
    auto t_scope = c.scope();
    auto cat3 = c.alloc<__nv_bfloat16>(F * hw, 3 * C);
    if (!c.is_measuring()) {
      launch_temporal_concat_nhwc_bf16(slot.valid ? slot.cur : nullptr, conv_out.data, F, hw, C, cat3.data,
                                       slot.next, c.stream);
      std::swap(slot.cur, slot.next);
      slot.valid = true;
    }
    gemm_bf16(c, bw.tconv_w, cat3.data, mix_out.data, bw.tconv_b, F * hw, C, 3 * C, blas_ws);
  }
  auto gn_ws = c.alloc_ws(norm::group_norm_workspace_bytes(F, hw, groups));
  if (!c.is_measuring()) {
    norm::group_norm_bf16(mix_out.data, bw.norm_w, bw.norm_b, conv_out.data, gn_ws.data, F, hw, C, groups,
                          k_dec_eps, true, c.stream);
    norm::add_inplace(x_inout, conv_out.data, std::size_t(F) * hw * C, c.stream);
  }
}

void run_detail_chunk(nn::Ctx& c, const FastConfig& cfg, const DetailWeights& dw, DetailStateBufs& st,
                      const __nv_bfloat16* q_in, const __nv_bfloat16* base_in, int F, int H_lat, int W_lat,
                      __nv_bfloat16* delta_out, void* blas_ws) {
  auto scope = c.scope();
  const int Hq = H_lat * 4, Wq = W_lat * 4, hw_q = Hq * Wq;
  const int Hh = H_lat * 8, Wh = W_lat * 8, hw_h = Hh * Wh;
  const int Hf = H_lat * 16, Wf = W_lat * 16, hw_f = Hf * Wf;

  // 1/4-res stage
  auto xq = c.alloc<__nv_bfloat16>(F * hw_q, k_detail_q_ch);
  {
    auto p_scope = c.scope();
    auto rgb_q = c.alloc<__nv_bfloat16>(F * hw_q, 3);
    if (!c.is_measuring()) {
      launch_avg_pool2d_nhwc_bf16(base_in, F, Hf, Wf, 3, 4, rgb_q.data, c.stream);
      launch_conv1x1_direct_nhwc_bf16(rgb_q.data, dw.rgb_q_w, dw.rgb_q_b, F * hw_q, 3, k_detail_q_ch, xq.data,
                                      c.stream);
      norm::add_inplace(xq.data, q_in, std::size_t(F) * hw_q * k_detail_q_ch, c.stream);
    }
  }
  for (std::size_t i = 0; i < cfg.q_dil.size(); ++i)
    run_dense_res_block(c, dw.q_blocks[i], st.q_st[i], F, Hq, Wq, k_detail_q_ch, 16, cfg.q_dil[i], xq.data, blas_ws);

  // 1/2-res stage
  auto xh = c.alloc<__nv_bfloat16>(F * hw_h, k_detail_h_ch);
  {
    auto u_scope = c.scope();
    auto up_q = c.alloc<__nv_bfloat16>(F * hw_q, 96);
    auto rgb_h = c.alloc<__nv_bfloat16>(F * hw_h, 3);
    auto skip_h = c.alloc<__nv_bfloat16>(F * hw_h, k_detail_h_ch);
    gemm_bf16(c, dw.up_h_w, xq.data, up_q.data, dw.up_h_b, F * hw_q, 96, k_detail_q_ch, blas_ws);
    if (!c.is_measuring()) {
      launch_avg_pool2d_nhwc_bf16(base_in, F, Hf, Wf, 3, 2, rgb_h.data, c.stream);
      launch_conv1x1_direct_nhwc_bf16(rgb_h.data, dw.rgb_h_w, dw.rgb_h_b, F * hw_h, 3, k_detail_h_ch, skip_h.data,
                                      c.stream);
      launch_pixel_shuffle2_add_nhwc_bf16(up_q.data, skip_h.data, F, Hq, Wq, k_detail_h_ch, xh.data, c.stream);
    }
  }
  for (int i = 0; i < k_detail_h_blocks; ++i)
    run_dense_res_block(c, dw.h_blocks[i], st.h_st[i], F, Hh, Wh, k_detail_h_ch, 8, 1, xh.data, blas_ws);

  // Full-res stage
  auto xf = c.alloc<__nv_bfloat16>(F * hw_f, k_detail_f_ch);
  {
    auto u_scope = c.scope();
    auto up_h = c.alloc<__nv_bfloat16>(F * hw_h, 64);
    auto skip_f = c.alloc<__nv_bfloat16>(F * hw_f, k_detail_f_ch);
    gemm_bf16(c, dw.up_f_w, xh.data, up_h.data, dw.up_f_b, F * hw_h, 64, k_detail_h_ch, blas_ws);
    if (!c.is_measuring()) {
      launch_conv1x1_direct_nhwc_bf16(base_in, dw.rgb_f_w, dw.rgb_f_b, F * hw_f, 3, k_detail_f_ch, skip_f.data,
                                      c.stream);
      launch_pixel_shuffle2_add_nhwc_bf16(up_h.data, skip_f.data, F, Hh, Wh, k_detail_f_ch, xf.data, c.stream);
    }
  }
  for (int i = 0; i < cfg.f_depth; ++i) {
    auto f_scope = c.scope();
    const auto& fb = dw.f_blocks[std::size_t(i)];
    auto& fslot = st.f_st[std::size_t(i)];
    auto dw_out = c.alloc<__nv_bfloat16>(F * hw_f, k_detail_f_ch);
    auto tdw_out = c.alloc<__nv_bfloat16>(F * hw_f, k_detail_f_ch);
    auto pw1_out = c.alloc<__nv_bfloat16>(F * hw_f, 32);
    if (!c.is_measuring()) {
      launch_dw_conv2d_3x3_nhwc_bf16(xf.data, fb.dw_w, fb.dw_b, F, Hf, Wf, k_detail_f_ch, dw_out.data, c.stream);
      launch_dw_temporal_nhwc_bf16(fslot.valid ? fslot.cur : nullptr, dw_out.data, fb.tdw_w, F, hw_f, k_detail_f_ch,
                                   tdw_out.data, fslot.next, c.stream);
      std::swap(fslot.cur, fslot.next);
      fslot.valid = true;
    }
    gemm_bf16(c, fb.pw1_w, tdw_out.data, pw1_out.data, fb.pw1_b, F * hw_f, 32, k_detail_f_ch, blas_ws);
    if (!c.is_measuring()) norm::silu(pw1_out.data, std::size_t(F) * hw_f * 32, c.stream);
    gemm_bf16(c, fb.pw2_w, pw1_out.data, dw_out.data, fb.pw2_b, F * hw_f, k_detail_f_ch, 32, blas_ws);
    if (!c.is_measuring()) norm::add_inplace(xf.data, dw_out.data, std::size_t(F) * hw_f * k_detail_f_ch, c.stream);
  }

  if (!c.is_measuring())
    launch_conv2d_3x3_direct_nhwc_bf16(xf.data, dw.out_w, dw.out_b, F, Hf, Wf, k_detail_f_ch, 3, delta_out, c.stream);
}

void run_decode_head(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo, const FastStaticWeights& sw,
                     const FastPersistent& pers, bool only_first_frame, std::uint8_t* host_u8,
                     float* host_f32) {
  if (cfg.use_anchor) run_tap(c, sw, pers, geo, 1);

  auto scope = c.scope();
  const int H = geo.H, W = geo.W, hw = H * W;
  const int Hf = H * k_vae_ratio, Wf = W * k_vae_ratio;
  const int max_n_t = std::min(cfg.block, geo.T);
  const int max_tok = max_n_t * hw;
  const int max_fb = only_first_frame ? 1 : (max_n_t * k_vae_ratio_t - cfg.frames_to_trim);

  DetailStateBufs dstate;
  if (cfg.use_detail) dstate.carve(c, cfg, H, W);

  auto u_buf = c.alloc<__nv_bfloat16>(max_tok, k_dec_dim);
  auto proj_buf = c.alloc<__nv_bfloat16>(max_tok, k_dec_proj_out_dim);
  auto base_buf = c.alloc<__nv_bfloat16>(max_fb * Hf, Wf * k_rgb_channels);
  auto q_buf = cfg.use_detail ? c.alloc<__nv_bfloat16>(max_fb * (H * 4), (W * 4) * k_detail_q_ch)
                              : nn::Tensor<__nv_bfloat16>{};
  const int chunk_f = cfg.use_detail ? std::min(k_detail_frames_chunk, max_fb) : max_fb;
  auto delta_buf = cfg.use_detail ? c.alloc<__nv_bfloat16>(chunk_f * Hf, Wf * k_rgb_channels)
                                  : nn::Tensor<__nv_bfloat16>{};
  auto out_u8_dev = c.alloc<std::uint8_t>(chunk_f * Hf, Wf * k_rgb_channels);
  auto out_f32_dev = host_f32 ? c.alloc<float>(chunk_f * Hf, Wf * k_rgb_channels) : nn::Tensor<float>{};

  if (c.is_measuring()) {
    if (cfg.use_detail)
      run_detail_chunk(c, cfg, sw.detail, dstate, nullptr, nullptr, chunk_f, H, W, nullptr, pers.dev_blas_ws);
    return;
  }

  int f_write = 0;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.rows[b].first;
    const int r1 = geo.rows[b].second;
    const int tok_rows = (r1 - r0) - geo.S;
    const int n_t = tok_rows / hw;
    const int F_b = only_first_frame ? 1 : (n_t * k_vae_ratio_t - cfg.frames_to_trim);

    norm::layer_norm(pers.dev_x + std::size_t(r0) * k_dec_dim, sw.norm_out_w, sw.norm_out_b, tok_rows, k_dec_dim,
                     k_dec_eps, u_buf.data, c.stream);
    gemm_bf16(c, sw.proj_out_w, u_buf.data, proj_buf.data, sw.proj_out_b, tok_rows, k_dec_proj_out_dim, k_dec_dim,
              pers.dev_blas_ws);
    launch_fast_unpatchify_nhwc_bf16(proj_buf.data, n_t, H, W, k_rgb_channels, k_vae_ratio_t, k_vae_ratio,
                                     cfg.frames_to_trim, only_first_frame, base_buf.data, c.stream);
    if (cfg.use_detail) {
      gemm_bf16(c, sw.detail.detail_in_w, u_buf.data, proj_buf.data, sw.detail.detail_in_b, tok_rows,
                k_detail_q_ch * 64, k_dec_dim, pers.dev_blas_ws);
      launch_fast_unpatchify_nhwc_bf16(proj_buf.data, n_t, H, W, k_detail_q_ch, 4, 4, cfg.frames_to_trim,
                                       only_first_frame, q_buf.data, c.stream);
    }

    const int step_f = cfg.use_detail ? k_detail_frames_chunk : F_b;
    for (int f0 = 0; f0 < F_b; f0 += step_f) {
      const int fn = std::min(step_f, F_b - f0);
      const __nv_bfloat16* base_slice = base_buf.data + std::size_t(f0) * Hf * Wf * k_rgb_channels;
      const __nv_bfloat16* delta_ptr = nullptr;
      if (cfg.use_detail) {
        const __nv_bfloat16* q_slice = q_buf.data + std::size_t(f0) * (H * 4) * (W * 4) * k_detail_q_ch;
        run_detail_chunk(c, cfg, sw.detail, dstate, q_slice, base_slice, fn, H, W, delta_buf.data, pers.dev_blas_ws);
        delta_ptr = delta_buf.data;
      }
      launch_fast_finalize_nhwc_bf16(base_slice, delta_ptr, fn, Hf, Wf, out_u8_dev.data,
                                     host_f32 ? out_f32_dev.data : nullptr, c.stream);
      const std::size_t frame_elems = std::size_t(fn) * Hf * Wf * k_rgb_channels;
      const std::size_t dst_off = std::size_t(f_write) * Hf * Wf * k_rgb_channels;
      CUDA_CHECK(cudaMemcpyAsync(host_u8 + dst_off, out_u8_dev.data, frame_elems * sizeof(std::uint8_t),
                                 cudaMemcpyDeviceToHost, c.stream));
      if (host_f32) {
        CUDA_CHECK(cudaMemcpyAsync(host_f32 + dst_off, out_f32_dev.data, frame_elems * sizeof(float),
                                   cudaMemcpyDeviceToHost, c.stream));
      }
      f_write += fn;
    }
    if (only_first_frame) break;
  }
}

std::size_t measure_fast_decode(const FastConfig& cfg, const FastGeometry& geo, std::size_t static_bytes,
                                std::size_t slot_bytes, bool resident, bool only_first, bool need_f32) {
  nn::Ctx c = nn::Ctx::measure();
  const FastPersistent pers = carve_fast_persistent(c, cfg, geo, static_bytes, slot_bytes, resident);
  const FastStaticWeights dummy_sw{};
  if (cfg.use_anchor) run_anchor_2d(c, dummy_sw, pers, geo.T, geo.H, geo.W);
  run_backbone_stream(c, cfg, geo, dummy_sw, pers, nullptr, nullptr, slot_bytes);
  float dummy_f32 = 0.f;
  run_decode_head(c, cfg, geo, dummy_sw, pers, only_first, nullptr, need_f32 ? &dummy_f32 : nullptr);
  return c.total_bytes();
}

}  // namespace

// ------------------------------------------------------------------ public API

FastGeometry FastGeometry::build(int T, int H, int W, int window, int block, int time_shift, int S, int ring) {
  if (T <= 0 || H <= 0 || W <= 0) throw std::invalid_argument("fast vae: invalid latent shape");
  FastGeometry geo{};
  geo.T = T;
  geo.H = H;
  geo.W = W;
  geo.S = S;
  geo.nb = div_up(T, block);
  const int hw = H * W;
  geo.slot_rows = block * hw + S;
  geo.starts.resize(std::size_t(geo.nb) + 1);
  geo.rows.resize(std::size_t(geo.nb));
  for (int b = 0; b <= geo.nb; ++b) geo.starts[std::size_t(b)] = std::min(b * block, T) * hw + b * S;
  for (int b = 0; b < geo.nb; ++b) geo.rows[std::size_t(b)] = {geo.starts[std::size_t(b)], geo.starts[std::size_t(b + 1)]};
  geo.N = geo.starts[std::size_t(geo.nb)];

  auto slot_of = [&](int t, int y, int x) -> int {
    const int b = t / block;
    const int lt = t - b * block;
    return (b % ring) * geo.slot_rows + lt * hw + y * W + x;
  };
  auto gslot_of = [&](int b, int si) -> int {
    const int n_t = (geo.rows[std::size_t(b)].second - geo.rows[std::size_t(b)].first - S) / hw;
    return (b % ring) * geo.slot_rows + n_t * hw + si;
  };

  for (int p = 0; p < 2; ++p) {
    FastShiftPlan& sp = geo.shifts[p];
    sp.s = p ? (window / 2) : 0;
    sp.st = p ? time_shift : 0;
    sp.windows_at.resize(std::size_t(geo.nb));
    sp.blocks_at.resize(std::size_t(geo.nb));
    std::vector<int> done_at(std::size_t(geo.nb), 0);

    const auto t_spans = build_spans(T, sp.st, block);
    const auto y_spans = build_spans(H, sp.s, window);
    const auto x_spans = build_spans(W, sp.s, window);

    for (const auto& [t_lo, t_hi] : t_spans) {
      const int b0 = t_lo / block;
      const int b1 = (t_hi - 1) / block;
      FastWindowBatch batch;
      for (int si = 0; si < S; ++si) batch.gk.push_back(gslot_of(b0, si));
      if (b1 != b0) {
        for (int si = 0; si < S; ++si) batch.gk.push_back(gslot_of(b1, si));
      }
      batch.segs.push_back(0);
      for (const auto& [y_lo, y_hi] : y_spans) {
        for (const auto& [x_lo, x_hi] : x_spans) {
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) batch.qi.push_back(slot_of(t, y, x));
          batch.segs.push_back(int(batch.qi.size()));
        }
      }
      sp.windows_at[std::size_t(b1)].push_back(std::move(batch));
      done_at[std::size_t(b0)] = std::max(done_at[std::size_t(b0)], b1);
      done_at[std::size_t(b1)] = std::max(done_at[std::size_t(b1)], b1);
    }
    for (int c = 0; c < geo.nb; ++c) sp.blocks_at[std::size_t(done_at[std::size_t(c)])].push_back(c);
  }
  return geo;
}

FastConfig parse_fast_config(const std::vector<std::string>& keys,
                             const std::unordered_map<std::string, std::string>& metadata,
                             bool probe_is_int8) {
  FastConfig cfg{};
  cfg.is_int8 = probe_is_int8;
  bool has_anchor_key = false, has_detail_key = false;
  std::set<int> block_ids;
  for (const std::string& raw : keys) {
    std::string_view k = raw;
    if (k.starts_with("decoder.")) {
      cfg.prefix = "decoder.";
      k.remove_prefix(8);
    }
    if (k == "anchor.query") has_anchor_key = true;
    if (k == "detail.out_conv.weight") has_detail_key = true;
    if (k.starts_with("blocks.")) {
      const std::size_t dot = k.find('.', 7);
      if (dot != std::string_view::npos) {
        try {
          block_ids.insert(std::stoi(std::string(k.substr(7, dot - 7))));
        } catch (...) {
        }
      }
    }
  }
  auto meta_int = [&](const char* name, int def) {
    auto it = metadata.find(name);
    if (it == metadata.end() || it->second.empty()) return def;
    return std::stoi(it->second);
  };
  auto meta_flag = [&](const char* name, bool def) {
    auto it = metadata.find(name);
    if (it == metadata.end() || it->second.empty()) return def;
    return it->second == "1" || it->second == "true";
  };

  cfg.num_layers = meta_int("tela.num_layers", block_ids.empty() ? 24 : int(block_ids.size()));
  cfg.tap_at = meta_int("tela.tap_at", cfg.num_layers == 24 ? 20 : cfg.num_layers / 2);
  cfg.f_depth = meta_int("tela.f_depth", 1);
  cfg.use_anchor = meta_flag("tela.use_anchor", has_anchor_key);
  cfg.use_detail = meta_flag("tela.use_detail", has_detail_key);
  if (auto it = metadata.find("tela.q_dil"); it != metadata.end() && !it->second.empty()) {
    cfg.q_dil.clear();
    std::size_t pos = 0;
    while (pos < it->second.size()) {
      const std::size_t comma = it->second.find(',', pos);
      const std::string tok = it->second.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (!tok.empty()) cfg.q_dil.push_back(std::stoi(tok));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    if (cfg.q_dil.empty()) cfg.q_dil = {1, 1, 2, 4};
  }
  return cfg;
}

struct FastDecoder::Impl {
  FastConfig cfg{};
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = 0;
  std::size_t slot_bytes = 0;
  std::unique_ptr<Pinned> static_buf;
  LayerTable layers;
  mutable PinnedUploader uploader;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("fast_vae_dec_uploader", k_upload_slot_bytes, threads) {}

  bool populate_host(const std::filesystem::path& checkpoint, DecodePrecision prec,
                     const std::atomic<bool>* cancel, const std::filesystem::path& spill_dir) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;
    (void)prec;

    const Safetensors st(checkpoint);
    const std::string pref = detect_fast_prefix(st);
    const std::string probe_key = pref + "blocks.0.attn.to_qkv.weight";
    const TensorView& probe_w = st.at(probe_key);
    const bool is_i8 = (probe_w.dtype == Dtype::i8);
    if (!is_i8 && !is_float_dtype(probe_w.dtype))
      throw std::runtime_error(checkpoint.string() + ": unsupported Sol/CrispVAE weight dtype");

    cfg = parse_fast_config(st.names(), st.metadata(), is_i8);
    cfg.prefix = pref;

    static_bytes = fast_static_bytes(cfg);
    slot_bytes = fast_layer_slot_bytes(cfg.is_int8);
    static_buf = Pinned::unpinned(static_bytes);
    layers = LayerTable::open(slot_bytes, cfg.num_layers, spill_dir);

    Bump sb = Bump::over(static_buf->data(), static_bytes);
    const FastStaticWeights sw = carve_fast_static(sb, cfg);

    std::vector<HostCopy> batch;
    batch.reserve(128);
    auto k = [&](std::string_view name) { return resolve_key(st, cfg.prefix, name); };

    if (st.has("latents_mean") && st.has("latents_std")) {
      queue_or_convert(st, "latents_mean", {k_latent_channels}, sw.lat_mean, batch);
      queue_or_convert(st, "latents_std", {k_latent_channels}, sw.lat_std, batch);
    } else {
      std::memcpy(sw.lat_mean, k_default_latents_mean.data(), k_latent_channels * sizeof(float));
      std::memcpy(sw.lat_std, k_default_latents_std.data(), k_latent_channels * sizeof(float));
    }

    const std::string pq_w_key = k("post_quant_conv.weight");
    if (st.at(pq_w_key).shape.size() == 5)
      queue_or_convert(st, pq_w_key, {k_latent_channels, k_latent_channels, 1, 1, 1}, sw.post_q_w, batch);
    else
      queue_or_convert(st, pq_w_key, {k_latent_channels, k_latent_channels}, sw.post_q_w, batch);
    queue_or_convert(st, k("post_quant_conv.bias"), {k_latent_channels}, sw.post_q_b, batch);

    std::vector<float> tmp_emb(std::size_t(k_dec_dim) * k_latent_channels);
    queue_or_convert(st, k("x_embedder.weight"), {k_dec_dim, k_latent_channels}, tmp_emb.data(), batch);
    queue_or_convert(st, k("x_embedder.bias"), {k_dec_dim}, sw.x_emb_b, batch);
    queue_or_convert(st, k("register_tokens"), {1, cfg.num_registers, k_dec_dim}, sw.reg_tokens, batch);
    queue_or_convert(st, k("norm_out.weight"), {k_dec_dim}, sw.norm_out_w, batch);
    queue_or_convert(st, k("norm_out.bias"), {k_dec_dim}, sw.norm_out_b, batch);
    queue_or_convert(st, k("proj_out.weight"), {k_dec_proj_out_dim, k_dec_dim}, sw.proj_out_w, batch);
    queue_or_convert(st, k("proj_out.bias"), {k_dec_proj_out_dim}, sw.proj_out_b, batch);

    if (cfg.use_anchor) {
      const auto& a = sw.anchor;
      queue_or_convert(st, k("anchor.k_proj.weight"), {k_anchor_heads * k_anchor_head_dim, k_dec_dim}, a.k_proj_w,
                       batch);
      queue_or_convert(st, k("anchor.query"), {k_anchor_heads, k_anchor_head_dim}, a.query, batch);
      queue_or_convert(st, k("anchor.proj.weight"), {k_anchor_ch, 3 * k_dec_dim}, a.proj_w, batch);
      queue_or_convert(st, k("anchor.proj.bias"), {k_anchor_ch}, a.proj_b, batch);
      for (int i = 0; i < k_anchor_blocks; ++i) {
        const std::string ci = "anchor.convs." + std::to_string(i);
        const std::string ni = "anchor.norms." + std::to_string(i);
        queue_or_convert(st, k(ci + ".weight"), {k_anchor_ch, k_anchor_ch, 3, 3}, a.conv_w[i], batch);
        queue_or_convert(st, k(ci + ".bias"), {k_anchor_ch}, a.conv_b[i], batch);
        queue_or_convert(st, k(ni + ".weight"), {k_anchor_ch}, a.norm_w[i], batch);
        queue_or_convert(st, k(ni + ".bias"), {k_anchor_ch}, a.norm_b[i], batch);
      }
      for (int i = 0; i < 2; ++i) {
        const std::string gi = "tap_gate." + std::to_string(i);
        const std::string ui = "tap_up." + std::to_string(i);
        queue_or_convert(st, k(gi + ".weight"), {k_anchor_ch, k_dec_dim + k_anchor_ch}, a.tap_gate_w[i], batch);
        queue_or_convert(st, k(gi + ".bias"), {k_anchor_ch}, a.tap_gate_b[i], batch);
        queue_or_convert(st, k(ui + ".weight"), {k_dec_dim, k_anchor_ch}, a.tap_up_w[i], batch);
        queue_or_convert(st, k(ui + ".bias"), {k_dec_dim}, a.tap_up_b[i], batch);
      }
    }

    if (cfg.use_detail) {
      const auto& d = sw.detail;
      queue_or_convert(st, k("detail.detail_in.weight"), {k_detail_q_ch * 64, k_dec_dim}, d.detail_in_w, batch);
      queue_or_convert(st, k("detail.detail_in.bias"), {k_detail_q_ch * 64}, d.detail_in_b, batch);
      queue_or_convert(st, k("detail.rgb_q_proj.weight"), {k_detail_q_ch, 3, 1, 1}, d.rgb_q_w, batch);
      queue_or_convert(st, k("detail.rgb_q_proj.bias"), {k_detail_q_ch}, d.rgb_q_b, batch);
      for (std::size_t i = 0; i < d.q_blocks.size(); ++i) {
        const std::string bp = "detail.q_blocks." + std::to_string(i);
        queue_or_convert(st, k(bp + ".conv.weight"), {k_detail_q_ch, k_detail_q_ch, 3, 3}, d.q_blocks[i].conv_w,
                         batch);
        queue_or_convert(st, k(bp + ".conv.bias"), {k_detail_q_ch}, d.q_blocks[i].conv_b, batch);
        queue_or_convert(st, k(bp + ".tconv.mix.weight"), {k_detail_q_ch, 3 * k_detail_q_ch, 1, 1},
                         d.q_blocks[i].tconv_w, batch);
        queue_or_convert(st, k(bp + ".tconv.mix.bias"), {k_detail_q_ch}, d.q_blocks[i].tconv_b, batch);
        queue_or_convert(st, k(bp + ".norm.weight"), {k_detail_q_ch}, d.q_blocks[i].norm_w, batch);
        queue_or_convert(st, k(bp + ".norm.bias"), {k_detail_q_ch}, d.q_blocks[i].norm_b, batch);
      }
      queue_or_convert(st, k("detail.up_h.weight"), {96, k_detail_q_ch, 1, 1}, d.up_h_w, batch);
      queue_or_convert(st, k("detail.up_h.bias"), {96}, d.up_h_b, batch);
      queue_or_convert(st, k("detail.rgb_h_proj.weight"), {k_detail_h_ch, 3, 1, 1}, d.rgb_h_w, batch);
      queue_or_convert(st, k("detail.rgb_h_proj.bias"), {k_detail_h_ch}, d.rgb_h_b, batch);
      for (int i = 0; i < k_detail_h_blocks; ++i) {
        const std::string bp = "detail.h_blocks." + std::to_string(i);
        queue_or_convert(st, k(bp + ".conv.weight"), {k_detail_h_ch, k_detail_h_ch, 3, 3}, d.h_blocks[i].conv_w,
                         batch);
        queue_or_convert(st, k(bp + ".conv.bias"), {k_detail_h_ch}, d.h_blocks[i].conv_b, batch);
        queue_or_convert(st, k(bp + ".tconv.mix.weight"), {k_detail_h_ch, 3 * k_detail_h_ch, 1, 1},
                         d.h_blocks[i].tconv_w, batch);
        queue_or_convert(st, k(bp + ".tconv.mix.bias"), {k_detail_h_ch}, d.h_blocks[i].tconv_b, batch);
        queue_or_convert(st, k(bp + ".norm.weight"), {k_detail_h_ch}, d.h_blocks[i].norm_w, batch);
        queue_or_convert(st, k(bp + ".norm.bias"), {k_detail_h_ch}, d.h_blocks[i].norm_b, batch);
      }
      queue_or_convert(st, k("detail.up_f.weight"), {64, k_detail_h_ch, 1, 1}, d.up_f_w, batch);
      queue_or_convert(st, k("detail.up_f.bias"), {64}, d.up_f_b, batch);
      queue_or_convert(st, k("detail.rgb_f_proj.weight"), {k_detail_f_ch, 3, 1, 1}, d.rgb_f_w, batch);
      queue_or_convert(st, k("detail.rgb_f_proj.bias"), {k_detail_f_ch}, d.rgb_f_b, batch);
      for (std::size_t i = 0; i < d.f_blocks.size(); ++i) {
        const std::string bp = "detail.f_blocks." + std::to_string(i);
        queue_or_convert(st, k(bp + ".dw.weight"), {k_detail_f_ch, 1, 3, 3}, d.f_blocks[i].dw_w, batch);
        queue_or_convert(st, k(bp + ".dw.bias"), {k_detail_f_ch}, d.f_blocks[i].dw_b, batch);
        queue_or_convert(st, k(bp + ".tdw.w"), {3, k_detail_f_ch, 1, 1}, d.f_blocks[i].tdw_w, batch);
        queue_or_convert(st, k(bp + ".pw1.weight"), {32, k_detail_f_ch, 1, 1}, d.f_blocks[i].pw1_w, batch);
        queue_or_convert(st, k(bp + ".pw1.bias"), {32}, d.f_blocks[i].pw1_b, batch);
        queue_or_convert(st, k(bp + ".pw2.weight"), {k_detail_f_ch, 32, 1, 1}, d.f_blocks[i].pw2_w, batch);
        queue_or_convert(st, k(bp + ".pw2.bias"), {k_detail_f_ch}, d.f_blocks[i].pw2_b, batch);
      }
      queue_or_convert(st, k("detail.out_conv.weight"), {3, k_detail_f_ch, 3, 3}, d.out_w, batch);
      queue_or_convert(st, k("detail.out_conv.bias"), {3}, d.out_b, batch);
    }

    if (!batch.empty()) {
      uploader.read_host_batch(batch);
      batch.clear();
    }
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];

    for (int l = 0; l < cfg.num_layers; ++l) {
      if (cancelled()) return false;
      const std::string p = cfg.prefix + "blocks." + std::to_string(l);
      queue_or_convert(st, p + ".norm1.weight", {k_dec_dim}, sw.norm1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".norm2.weight", {k_dec_dim}, sw.norm2 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale1", {k_dec_dim}, sw.scale1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale2", {k_dec_dim}, sw.scale2 + std::size_t(l) * k_dec_dim, batch);

      Bump lb = Bump::over(layers.stage(l), slot_bytes);
      if (cfg.is_int8) {
        const FastLayerInt8 lw = FastLayerInt8::carve(lb);
        auto load_lin = [&](const char* sub, const nn::Linear& lin) {
          const linear::Weight& w = lin.w;
          const std::string stem = p + sub;
          validate_convrot_marker(st, stem);
          queue_or_convert(st, stem + ".bias", {w.rows}, const_cast<__nv_bfloat16*>(w.bias), batch);
          const TensorView& wv = expect_tensor(st, stem + ".weight", Dtype::i8, {w.rows, w.cols});
          const TensorView& sv = expect_scale_float(st, stem + ".weight_scale", w.rows);
          batch.push_back({w.codes, st.slice(wv)});
          if (sv.dtype == Dtype::f32) batch.push_back({w.scale, st.slice(sv)});
          else read_into(st, stem + ".weight_scale", w.scale, std::size_t(w.rows));
        };
        load_lin(".attn.to_qkv", lw.qkv);
        load_lin(".attn.to_out", lw.out);
        load_lin(".ff.w1", lw.w1);
        load_lin(".ff.w2", lw.w2);
      } else {
        const FastLayerBf16 lw = FastLayerBf16::carve(lb);
        queue_or_convert(st, p + ".attn.to_qkv.weight", {k_dec_qkv_dim, k_dec_dim}, lw.qkv_w, batch);
        queue_or_convert(st, p + ".attn.to_qkv.bias", {k_dec_qkv_dim}, lw.qkv_b, batch);
        queue_or_convert(st, p + ".attn.to_out.weight", {k_dec_dim, k_dec_dim}, lw.out_w, batch);
        queue_or_convert(st, p + ".attn.to_out.bias", {k_dec_dim}, lw.out_b, batch);
        queue_or_convert(st, p + ".ff.w1.weight", {k_dec_ff_w1_dim, k_dec_dim}, lw.w1_w, batch);
        queue_or_convert(st, p + ".ff.w1.bias", {k_dec_ff_w1_dim}, lw.w1_b, batch);
        queue_or_convert(st, p + ".ff.w2.weight", {k_dec_dim, k_dec_ff_dim}, lw.w2_w, batch);
        queue_or_convert(st, p + ".ff.w2.bias", {k_dec_dim}, lw.w2_b, batch);
      }
      if (!batch.empty() && (layers.spilled() || (l + 1) % 4 == 0 || l + 1 == cfg.num_layers)) {
        uploader.read_host_batch(batch);
        batch.clear();
      }
      layers.commit(l);
    }
    st.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
    return !cancelled();
  }

  bool choose_resident(int t_eff, int h, int w, std::size_t limit_bytes, bool only_first, bool need_f32) const {
    const FastGeometry geo = FastGeometry::build(t_eff, h, w, cfg.window, cfg.block, cfg.time_shift,
                                                 cfg.num_registers + 1, k_fast_ring);
    const std::size_t res_bytes =
        measure_fast_decode(cfg, geo, static_bytes, slot_bytes, true, only_first, need_f32);
    return res_bytes <= limit_bytes;
  }
};

bool FastDecoder::is_fast_checkpoint(const Safetensors& st) noexcept { return has_fast_probe(st); }

bool FastDecoder::is_float_checkpoint(const Safetensors& st) noexcept {
  if (!has_fast_probe(st)) return false;
  const std::string key = detect_fast_prefix(st) + "blocks.0.attn.to_qkv.weight";
  return is_float_dtype(st.at(key).dtype);
}

FastDecoder::FastDecoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
FastDecoder::~FastDecoder() = default;

std::unique_ptr<FastDecoder> FastDecoder::load(const std::filesystem::path& checkpoint, DecodePrecision precision,
                                               int threads, const std::atomic<bool>* cancel,
                                               const std::filesystem::path& spill_dir) {
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  if (!impl->populate_host(checkpoint, precision, cancel, spill_dir)) return nullptr;
  return std::unique_ptr<FastDecoder>(new FastDecoder(std::move(impl)));
}

void FastDecoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void FastDecoder::release_gpu() const noexcept { impl_->uploader.release_gpu(); }

std::size_t FastDecoder::host_bytes() const noexcept {
  return impl_->static_bytes + LayerTable::ram_bytes(impl_->slot_bytes, impl_->cfg.num_layers);
}

const FastConfig& FastDecoder::config() const noexcept { return impl_->cfg; }

std::string FastDecoder::label() const {
  const char* arch = (impl_->cfg.use_anchor || impl_->cfg.use_detail) ? "CrispVAE" : "Sol-H3-VAE";
  const char* prec = impl_->cfg.is_int8 ? "int8" : "bf16";
  return std::format("{} {}L {}", arch, impl_->cfg.num_layers, prec);
}

std::size_t FastDecoder::scratch_bytes(int t, int h, int w) const {
  const bool still = (t == 1);
  const int t_eff = still ? impl_->cfg.block : t;
  const FastGeometry geo = FastGeometry::build(t_eff, h, w, impl_->cfg.window, impl_->cfg.block,
                                               impl_->cfg.time_shift, impl_->cfg.num_registers + 1, k_fast_ring);
  const std::size_t limit = impl_->vram_budget_bytes > 0
                                ? vram::usable_bytes_or_fallback(-1, 0, impl_->vram_budget_bytes)
                                : std::numeric_limits<std::size_t>::max();
  const std::size_t res_bytes =
      measure_fast_decode(impl_->cfg, geo, impl_->static_bytes, impl_->slot_bytes, true, still, true);
  if (res_bytes <= limit) return res_bytes;
  return measure_fast_decode(impl_->cfg, geo, impl_->static_bytes, impl_->slot_bytes, false, still, true);
}

std::vector<std::uint8_t> FastDecoder::decode(const float* latent, int t, int h, int w, void* scratch,
                                              std::size_t scratch_bytes, cudaStream_t stream,
                                              std::vector<float>* frames_f32) const {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("fast vae decoder: invalid latent shape");
  const bool still = (t == 1);
  const int t_eff = still ? impl_->cfg.block : t;
  const FastGeometry geo = FastGeometry::build(t_eff, h, w, impl_->cfg.window, impl_->cfg.block,
                                               impl_->cfg.time_shift, impl_->cfg.num_registers + 1, k_fast_ring);
  const bool need_f32 = (frames_f32 != nullptr);
  const std::size_t limit = std::min(
      scratch_bytes, impl_->vram_budget_bytes > 0
                         ? vram::usable_bytes_or_fallback(-1, scratch_bytes, impl_->vram_budget_bytes)
                         : std::numeric_limits<std::size_t>::max());
  const bool resident = impl_->choose_resident(t_eff, h, w, limit, still, need_f32);
  if (!resident) (void)impl_->layers.pin(os::host_pin_headroom_bytes(), "fast_vae_pin");
  Pinned::UnpinGuard unpin_guard(!resident ? impl_->layers.ram() : nullptr);

  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const FastPersistent pers =
      carve_fast_persistent(c, impl_->cfg, geo, impl_->static_bytes, impl_->slot_bytes, resident);

  gpu::Stream copy_stream;
  gpu::Event start_ev;
  std::vector<gpu::Event> layer_ready;
  gpu::StreamSyncGuard stream_guard{stream};
  PinnedUploader::DrainGuard drain_guard(impl_->uploader, &copy_stream);

  impl_->uploader.upload(pers.dev_static, impl_->static_buf->data(), impl_->static_bytes, stream);
  Bump sb = Bump::over(pers.dev_static, impl_->static_bytes);
  const FastStaticWeights sw = carve_fast_static(sb, impl_->cfg);

  // Upload latent [24, t_eff, h, w] (repeating the single frame 5x when t == 1)
  std::vector<float> still_z;
  const float* z_host = latent;
  if (still) {
    const std::size_t hw = std::size_t(h) * w;
    still_z.resize(std::size_t(k_latent_channels) * t_eff * hw);
    for (int ch = 0; ch < k_latent_channels; ++ch)
      for (int ti = 0; ti < t_eff; ++ti)
        std::memcpy(still_z.data() + (std::size_t(ch) * t_eff + ti) * hw,
                    latent + std::size_t(ch) * hw, hw * sizeof(float));
    z_host = still_z.data();
  }
  const std::size_t z_bytes = std::size_t(k_latent_channels) * t_eff * h * w * sizeof(float);
  impl_->uploader.upload(pers.dev_z, z_host, z_bytes, stream);
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_starts, geo.starts.data(), geo.starts.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));

  for (int p = 0; p < 2; ++p) {
    launch_fast_build_rope(geo.T, geo.H, geo.W, impl_->cfg.block, impl_->cfg.window, geo.shifts[p].s,
                           geo.shifts[p].st, geo.S, pers.dev_starts, geo.nb, pers.dev_rope[p], stream);
  }

  // Kick off async layer upload while embedding & anchor run
  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (resident) {
    copy_stream = gpu::Stream::create(true, true);
    start_ev = gpu::Event::create();
    start_ev.record(stream);
    start_ev.wait_on(copy_stream);
    layer_ready.resize(std::size_t(impl_->cfg.num_layers));
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
      layer_ready[std::size_t(l)] = gpu::Event::create();
      impl_->uploader.upload(pers.dev_layers + std::size_t(l) * impl_->slot_bytes, impl_->layers.source(l),
                             copy_stream);
      layer_ready[std::size_t(l)].record(copy_stream);
    }
  } else {
    ring_pieces = impl_->layers.pieces(1);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &impl_->uploader);
  }

  // Embed tokens + global rows block by block into pers.dev_x
  const int hw = h * w;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.rows[std::size_t(b)].first;
    const int r1 = geo.rows[std::size_t(b)].second;
    const int n_t = (r1 - r0 - geo.S) / hw;
    launch_fast_embed_block(pers.dev_z, t_eff, b * impl_->cfg.block, n_t, h, w, sw.lat_mean, sw.lat_std,
                            sw.post_q_w, sw.post_q_b, sw.x_emb_w, sw.x_emb_b, sw.reg_tokens, geo.S,
                            pers.dev_x + std::size_t(r0) * k_dec_dim, stream);
  }

  if (impl_->cfg.use_anchor) run_anchor_2d(c, sw, pers, t_eff, h, w);

  run_backbone_stream(c, impl_->cfg, geo, sw, pers, ring.get(), resident ? layer_ready.data() : nullptr,
                      impl_->slot_bytes);

  const int out_frames = Decoder::output_frames(t);
  const std::size_t out_elems = std::size_t(out_frames) * (h * k_vae_ratio) * (w * k_vae_ratio) * k_rgb_channels;
  std::vector<std::uint8_t> out_u8(out_elems);
  if (frames_f32) frames_f32->resize(out_elems);

  run_decode_head(c, impl_->cfg, geo, sw, pers, still, out_u8.data(), frames_f32 ? frames_f32->data() : nullptr);

  gpu::sync_download(stream);
  impl_->uploader.drain();
  if (copy_stream) gpu::sync_download(copy_stream);
  stream_guard.dismiss();
  return out_u8;
}

}  // namespace tela::vae
