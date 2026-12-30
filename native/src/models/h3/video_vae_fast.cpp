#include "models/h3/video_vae_fast.h"

#include "models/common/quantize.h"
#include "models/h3/kernels/video_vae_fast_kernels.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae_config.h"

#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "core/spill_file_cuda.h"
#include "gpu/memory_plan.h"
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
#include <charconv>
#include <cstring>
#include <format>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::vae {
namespace {

constexpr int k_fast_ring = 2;
constexpr int k_fast_max_windows = 32;
constexpr int k_fast_ff_rows_hi = 8192;
constexpr int k_fast_ff_rows_default = 4096;
constexpr int k_fast_ff_rows_low = 1024;
constexpr int k_anchor_heads = 4;
constexpr int k_anchor_head_dim = 64;
constexpr int k_anchor_ch = 512;
constexpr int k_anchor_blocks = 3;
constexpr int k_anchor_groups = 32;
constexpr int k_detail_frames_chunk = 3;
constexpr int k_detail_q_ch = 48;
constexpr int k_detail_h_ch = 24;
constexpr int k_detail_f_ch = 16;
constexpr int k_detail_h_blocks = 2;
constexpr int k_max_layers = 64;
constexpr int k_max_q_blocks = 16;
constexpr int k_max_f_depth = 16;
constexpr int k_max_dilation = 32;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;
constexpr std::size_t k_pinned_io_bytes = std::size_t(64) << 20;
constexpr std::size_t k_max_pinned_io_bytes = std::size_t(256) << 20;

int checked_mul_i32(std::int64_t a, std::int64_t b, const char* what) {
  constexpr std::int64_t k_max = std::numeric_limits<int>::max();
  if (a < 0 || b < 0 || (b > 0 && a > k_max / b))
    throw std::overflow_error(std::string("fast vae: integer overflow in ") + what);
  return int(a * b);
}

int checked_add_i32(std::int64_t a, std::int64_t b, const char* what) {
  constexpr std::int64_t k_max = std::numeric_limits<int>::max();
  if (a < 0 || b < 0 || a > k_max - b)
    throw std::overflow_error(std::string("fast vae: integer overflow in ") + what);
  return int(a + b);
}

std::string detect_fast_prefix(const Safetensors& st) noexcept {
  if (st.has("blocks.0.attn.to_qkv.weight")) return "";
  if (st.has("decoder.blocks.0.attn.to_qkv.weight")) return "decoder.";
  return "";
}

bool has_fast_probe(const Safetensors& st) noexcept {
  return st.has("blocks.0.attn.to_qkv.weight") || st.has("decoder.blocks.0.attn.to_qkv.weight");
}

std::string fast_key(const Safetensors& st, const std::string& prefix, std::string_view key) {
  if (!prefix.empty()) {
    std::string pref = prefix + std::string(key);
    if (st.has(pref)) return pref;
  }
  return std::string(key);
}

int parse_strict_int(std::string_view sv, const char* key) {
  if (sv.empty()) throw std::runtime_error(std::string("fast vae metadata '") + key + "': empty integer");
  int v = 0;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
  if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
    throw std::runtime_error(std::string("fast vae metadata '") + key + "': invalid integer '" + std::string(sv) +
                             "'");
  }
  return v;
}

int parse_meta_int(const std::unordered_map<std::string, std::string>& meta, const char* key, int def, int lo,
                   int hi) {
  auto it = meta.find(key);
  if (it == meta.end() || it->second.empty()) return def;
  const int v = parse_strict_int(it->second, key);
  if (v < lo || v > hi) {
    throw std::runtime_error(std::format("fast vae metadata '{}': {} out of bounds [{}, {}]", key, v, lo, hi));
  }
  return v;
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
  nn::dense_gemm(c, {.w = w,
                     .x = x,
                     .y = y,
                     .bias = bias,
                     .m = m,
                     .n = n,
                     .k = k,
                     .ab_type = CUDA_R_16BF,
                     .cd_type = CUDA_R_16BF,
                     .compute = CUBLAS_COMPUTE_32F,
                     .workspace = blas_ws,
                     .workspace_bytes = k_blas_ws_bytes});
}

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
  __nv_bfloat16* k_proj_w = nullptr;
  float* query = nullptr;
  __nv_bfloat16* proj_w = nullptr;
  __nv_bfloat16* proj_b = nullptr;
  __nv_bfloat16* conv_w[k_anchor_blocks] = {};
  __nv_bfloat16* conv_b[k_anchor_blocks] = {};
  float* norm_w[k_anchor_blocks] = {};
  float* norm_b[k_anchor_blocks] = {};
  __nv_bfloat16* tap_gate_w[2] = {};
  __nv_bfloat16* tap_gate_b[2] = {};
  __nv_bfloat16* tap_up_w[2] = {};
  __nv_bfloat16* tap_up_b[2] = {};
};

struct DenseResWeights {
  __nv_bfloat16 *conv_w = nullptr, *conv_b = nullptr;
  __nv_bfloat16 *tconv_w = nullptr, *tconv_b = nullptr;
  float *norm_w = nullptr, *norm_b = nullptr;
};

struct DWResWeights {
  __nv_bfloat16 *dw_w = nullptr, *dw_b = nullptr;
  float* tdw_w = nullptr;
  __nv_bfloat16 *pw1_w = nullptr, *pw1_b = nullptr;
  __nv_bfloat16 *pw2_w = nullptr, *pw2_b = nullptr;
};

struct DetailWeights {
  __nv_bfloat16 *detail_in_w = nullptr, *detail_in_b = nullptr;
  __nv_bfloat16 *rgb_q_w = nullptr, *rgb_q_b = nullptr;
  std::vector<DenseResWeights> q_blocks;
  __nv_bfloat16 *up_h_w = nullptr, *up_h_b = nullptr;
  __nv_bfloat16 *rgb_h_w = nullptr, *rgb_h_b = nullptr;
  DenseResWeights h_blocks[k_detail_h_blocks];
  __nv_bfloat16 *up_f_w = nullptr, *up_f_b = nullptr;
  __nv_bfloat16 *rgb_f_w = nullptr, *rgb_f_b = nullptr;
  std::vector<DWResWeights> f_blocks;
  __nv_bfloat16 *out_w = nullptr, *out_b = nullptr;
};

struct FastStaticWeights {
  float *lat_mean = nullptr, *lat_std = nullptr;
  float *post_q_w = nullptr, *post_q_b = nullptr;
  float *x_emb_w = nullptr, *x_emb_b = nullptr;
  __nv_bfloat16* reg_tokens = nullptr;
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
  return b.bytes(256);
}

std::size_t fast_layer_slot_bytes(bool is_int8) {
  Bump b = Bump::measure();
  if (is_int8) (void)FastLayerInt8::carve(b);
  else (void)VitBf16Layer::carve(b, k_dec_dim, k_dec_ff_dim);
  return b.bytes(256);
}

struct FastPersistent {
  std::byte *dev_static = nullptr, *dev_layers = nullptr, *dev_ring = nullptr;
  void* dev_blas_ws = nullptr;
  float* dev_z = nullptr;
  nn::Tensor<__nv_bfloat16> dev_x{};
  __nv_bfloat16* dev_anchor = nullptr;
  float2* dev_rope[2] = {};
  int *dev_starts = nullptr, *dev_qi = nullptr, *dev_segs = nullptr, *dev_gk = nullptr;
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
  p.dev_z = c.alloc<float>(checked_mul_i32(k_latent_channels, geo.T, "dev_z"), geo.H * geo.W).data;
  p.dev_x = c.alloc<__nv_bfloat16>(geo.N, k_dec_dim);
  if (cfg.use_anchor) p.dev_anchor = c.alloc<__nv_bfloat16>(geo.H * geo.W, k_anchor_ch).data;
  p.dev_rope[0] = c.alloc<float2>(geo.N, k_dec_rope_pairs).data;
  p.dev_rope[1] = c.alloc<float2>(geo.N, k_dec_rope_pairs).data;
  p.dev_starts = c.alloc<int>(geo.nb + 1, 1).data;
  p.dev_qi = c.alloc<int>(std::max(1, int(geo.flat_qi.size())), 1).data;
  p.dev_segs = c.alloc<int>(std::max(1, int(geo.flat_segs.size())), 1).data;
  p.dev_gk = c.alloc<int>(std::max(1, int(geo.flat_gk.size())), 1).data;
  return p;
}

void run_anchor_2d(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo, const FastStaticWeights& sw,
                   const FastPersistent& pers) {
  auto scope = c.scope();
  const int hw = geo.H * geo.W;
  const int max_n_t = std::min(cfg.block, geo.T);
  auto logits = c.alloc<float>(geo.T * hw, k_anchor_heads);
  auto kk_buf = c.alloc<__nv_bfloat16>(max_n_t * hw, k_anchor_heads * k_anchor_head_dim);
  if (!c.is_measuring()) {
    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.rows[std::size_t(b)].first;
      const int r1 = geo.rows[std::size_t(b)].second;
      const int tok_rows = (r1 - r0) - geo.S;
      const int n_t = tok_rows / hw;
      const int t0 = b * cfg.block;
      const __nv_bfloat16* e_blk = pers.dev_x.row(r0);
      gemm_bf16(c, sw.anchor.k_proj_w, e_blk, kk_buf.data, nullptr, tok_rows,
                k_anchor_heads * k_anchor_head_dim, k_dec_dim, pers.dev_blas_ws);
      launch_anchor_logits(kk_buf.data, sw.anchor.query, n_t, hw, k_anchor_heads, k_anchor_head_dim,
                           logits.data + std::size_t(t0) * hw * k_anchor_heads, c.stream);
    }
    launch_anchor_softmax_t(logits.data, geo.T, hw, k_anchor_heads, c.stream);
  }

  auto s1 = c.alloc<float>(hw, k_dec_dim);
  auto s2 = c.alloc<float>(hw, k_dec_dim);
  auto pool = c.alloc<float>(hw, k_dec_dim);
  if (!c.is_measuring()) {
    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.rows[std::size_t(b)].first;
      const int r1 = geo.rows[std::size_t(b)].second;
      const int n_t = (r1 - r0 - geo.S) / hw;
      const int t0 = b * cfg.block;
      launch_anchor_accum(pers.dev_x.row(r0), logits.data + std::size_t(t0) * hw * k_anchor_heads, n_t, hw,
                          k_dec_dim, k_anchor_heads, b == 0, s1.data, s2.data, pool.data, c.stream);
    }
  }

  {
    auto feat_scope = c.scope();
    auto feat = c.alloc<__nv_bfloat16>(hw, 3 * k_dec_dim);
    if (!c.is_measuring())
      launch_anchor_finalize_feat(s1.data, s2.data, pool.data, geo.T, hw, k_dec_dim, feat.data, c.stream);
    gemm_bf16(c, sw.anchor.proj_w, feat.data, pers.dev_anchor, sw.anchor.proj_b, hw, k_anchor_ch,
              3 * k_dec_dim, pers.dev_blas_ws);
  }

  auto col = c.alloc<__nv_bfloat16>(hw, k_anchor_ch * 9);
  auto conv_out = c.alloc<__nv_bfloat16>(hw, k_anchor_ch);
  auto gn_out = c.alloc<__nv_bfloat16>(hw, k_anchor_ch);
  auto gn_ws = c.alloc_ws(norm::group_norm_workspace_bytes(1, hw, k_anchor_groups));
  if (!c.is_measuring()) {
    for (int i = 0; i < k_anchor_blocks; ++i) {
      launch_im2col_nhwc_bf16(pers.dev_anchor, 1, geo.H, geo.W, k_anchor_ch, 1, col.data, c.stream);
      gemm_bf16(c, sw.anchor.conv_w[i], col.data, conv_out.data, sw.anchor.conv_b[i], hw, k_anchor_ch,
                k_anchor_ch * 9, pers.dev_blas_ws);
      norm::group_norm_bf16(conv_out.data, sw.anchor.norm_w[i], sw.anchor.norm_b[i], gn_out.data, gn_ws.data,
                            1, hw, k_anchor_ch, k_anchor_groups, k_dec_eps, true, c.stream);
      norm::add_inplace(pers.dev_anchor, gn_out.data, std::size_t(hw) * k_anchor_ch, c.stream);
    }
  }
}

void run_tap(nn::Ctx& c, const FastConfig& cfg, const FastStaticWeights& sw, const FastPersistent& pers,
             const FastGeometry& geo, int tap_idx) {
  auto scope = c.scope();
  const int hw = geo.H * geo.W;
  const int max_rows = std::min(cfg.block, geo.T) * hw;
  auto cat_buf = c.alloc<__nv_bfloat16>(max_rows, k_dec_dim + k_anchor_ch);
  auto gate_buf = c.alloc<__nv_bfloat16>(max_rows, k_anchor_ch);
  auto up_buf = c.alloc<__nv_bfloat16>(max_rows, k_dec_dim);
  if (c.is_measuring()) return;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.rows[std::size_t(b)].first;
    const int r1 = geo.rows[std::size_t(b)].second;
    const int tok_rows = (r1 - r0) - geo.S;
    const int n_t = tok_rows / hw;
    __nv_bfloat16* h = pers.dev_x.row(r0);
    launch_tap_cat_bf16(h, pers.dev_anchor, n_t, hw, k_dec_dim, k_anchor_ch, cat_buf.data, c.stream);
    gemm_bf16(c, sw.anchor.tap_gate_w[tap_idx], cat_buf.data, gate_buf.data, sw.anchor.tap_gate_b[tap_idx],
              tok_rows, k_anchor_ch, k_dec_dim + k_anchor_ch, pers.dev_blas_ws);
    launch_tap_gate_mul_inplace_bf16(gate_buf.data, pers.dev_anchor, n_t, hw, k_anchor_ch, c.stream);
    gemm_bf16(c, sw.anchor.tap_up_w[tap_idx], gate_buf.data, up_buf.data, sw.anchor.tap_up_b[tap_idx],
              tok_rows, k_dec_dim, k_anchor_ch, pers.dev_blas_ws);
    norm::add_inplace(h, up_buf.data, std::size_t(tok_rows) * k_dec_dim, c.stream);
  }
}

void run_qkv_bf16(nn::Ctx& c, int l, const FastStaticWeights& sw, const VitBf16Layer& lw,
                  const FastPersistent& pers, nn::Tensor<__nv_bfloat16> x_blk,
                  nn::Tensor<__nv_bfloat16> qkv_dst) {
  auto scope = c.scope();
  auto n1 = c.alloc<__nv_bfloat16>(x_blk.rows, k_dec_dim);
  if (!c.is_measuring()) {
    norm::rms_norm(x_blk.data, sw.norm1 + std::size_t(l) * k_dec_dim, x_blk.rows, k_dec_dim, k_dec_eps,
                   n1.data, c.stream);
  }
  gemm_bf16(c, lw.qkv_w, n1.data, qkv_dst.data, lw.qkv_b, x_blk.rows, k_dec_qkv_dim, k_dec_dim,
            pers.dev_blas_ws);
}

void run_qkv_int8(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerInt8& lw,
                  nn::Tensor<__nv_bfloat16> x_blk, nn::Tensor<__nv_bfloat16> qkv_dst) {
  auto scope = c.scope();
  auto ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, x_blk.rows, k_dec_dim));
  const auto coded = nn::CodedTensor::at(linear::Format::int8, linear::Path::base, ws.data, x_blk.rows, k_dec_dim);
  if (!c.is_measuring()) {
    launch_fast_rms_norm_quant_int8(x_blk.rows, x_blk.data, sw.norm1 + std::size_t(l) * k_dec_dim,
                                    static_cast<std::int8_t*>(coded.codes), coded.scale, c.stream);
  }
  lw.qkv.forward_coded(c, coded, qkv_dst);
}

void run_post_bf16(nn::Ctx& c, int l, const FastStaticWeights& sw, const VitBf16Layer& lw,
                   const FastPersistent& pers, nn::Tensor<__nv_bfloat16> attn_blk,
                   nn::Tensor<__nv_bfloat16> x_blk, int ff_rows) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int i = 0; i < x_blk.rows; i += ff_rows) {
    auto scope = c.scope();
    const int sr = std::min(ff_rows, x_blk.rows - i);
    auto x_sub = x_blk.slice(i, sr);
    auto a_sub = attn_blk.slice(i, sr);
    auto tmp = c.alloc<__nv_bfloat16>(sr, k_dec_dim);
    gemm_bf16(c, lw.out_w, a_sub.data, tmp.data, lw.out_b, sr, k_dec_dim, k_dec_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) norm::gate_broadcast(x_sub.data, tmp.data, sw.scale1 + vec_off, sr, k_dec_dim, c.stream);

    if (!c.is_measuring())
      norm::rms_norm(x_sub.data, sw.norm2 + vec_off, sr, k_dec_dim, k_dec_eps, tmp.data, c.stream);
    auto mid = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
    {
      auto w1_scope = c.scope();
      auto w1 = c.alloc<__nv_bfloat16>(sr, k_dec_ff_w1_dim);
      gemm_bf16(c, lw.w1_w, tmp.data, w1.data, lw.w1_b, sr, k_dec_ff_w1_dim, k_dec_dim, pers.dev_blas_ws);
      if (!c.is_measuring()) norm::swiglu_strip(w1.data, 0, sr, k_dec_ff_dim, mid.data, c.stream);
    }
    gemm_bf16(c, lw.w2_w, mid.data, tmp.data, lw.w2_b, sr, k_dec_dim, k_dec_ff_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) norm::gate_broadcast(x_sub.data, tmp.data, sw.scale2 + vec_off, sr, k_dec_dim, c.stream);
  }
}

void run_post_int8(nn::Ctx& c, int l, const FastStaticWeights& sw, const FastLayerInt8& lw,
                   nn::Tensor<__nv_bfloat16> attn_blk, nn::Tensor<__nv_bfloat16> x_blk, int ff_rows) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int i = 0; i < x_blk.rows; i += ff_rows) {
    auto scope = c.scope();
    const int sr = std::min(ff_rows, x_blk.rows - i);
    auto x_sub = x_blk.slice(i, sr);
    auto a_sub = attn_blk.slice(i, sr);
    auto cur8_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, sr, k_dec_dim));
    const auto cur8 = nn::CodedTensor::at(linear::Format::int8, linear::Path::base, cur8_ws.data, sr, k_dec_dim);
    {
      auto out_scope = c.scope();
      auto out_y = lw.out(c, nn::Tensor<const __nv_bfloat16>{a_sub.data, sr, k_dec_dim});
      if (!c.is_measuring()) {
        launch_fast_add_scaled_norm_quant_int8(sr, x_sub.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                               static_cast<std::int8_t*>(cur8.codes), cur8.scale, c.stream);
      }
    }
    auto mid = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
    if (!c.is_measuring()) linear::int8::multiply_swiglu(cur8.view(), lw.w1.w, mid.data, c.stream);
    auto w2_y = lw.w2(c, nn::Tensor<const __nv_bfloat16>{mid.data, sr, k_dec_ff_dim});
    if (!c.is_measuring()) norm::gate_broadcast(x_sub.data, w2_y.data, sw.scale2 + vec_off, sr, k_dec_dim, c.stream);
  }
}

void run_window_span(nn::Ctx& c, const FastPersistent& pers, const FastWindowSpan& wb,
                     nn::Tensor<__nv_bfloat16> ring_qkv, nn::Tensor<__nv_bfloat16> ring_attn_out,
                     nn::Tensor<__nv_bfloat16> win_qkv, nn::Tensor<__nv_bfloat16> win_out,
                     nn::Tensor<__nv_bfloat16> prefix_kv) {
  const int n_wins = wb.segs_count - 1;
  const int* qi_ptr = pers.dev_qi + wb.qi_off;
  const int* gk_ptr = pers.dev_gk + wb.gk_off;
  launch_fast_gather_rows(ring_qkv.data, qi_ptr, wb.qi_count, k_dec_qkv_dim, win_qkv.data, c.stream);
  launch_fast_pack_prefix_kv(ring_qkv.data, gk_ptr, wb.gk_count, k_dec_heads, k_dec_head_dim,
                             prefix_kv.data, c.stream);
  flash::Args fa = nn::interleaved_qkv(win_qkv.slice(0, wb.qi_count), win_out.slice(0, wb.qi_count),
                                       k_dec_heads, k_dec_head_dim);
  fa.full().prefix_kv(prefix_kv.data, wb.gk_count);
  if (n_wins > 1) fa.with_segments(pers.dev_segs + wb.segs_off, n_wins);
  nn::attend(c, fa);
  launch_fast_scatter_rows(win_out.data, qi_ptr, wb.qi_count, k_dec_dim, ring_attn_out.data, c.stream);
}

void run_global_attention(nn::Ctx& c, nn::Tensor<__nv_bfloat16> ring_qkv,
                          nn::Tensor<__nv_bfloat16> ring_attn_out, int s0, int nrows, int S,
                          void* global_ws) {
  if (S <= 8 && global_ws) {
    launch_fast_global_attn_bf16(ring_qkv.data, s0, nrows, S, k_dec_heads, global_ws, ring_attn_out.data,
                                 c.stream);
    return;
  }
  const int g_slot0 = s0 + nrows - S;
  __nv_bfloat16* qkv_slot = ring_qkv.row(s0);
  flash::Args ga{};
  ga.q = ring_qkv.row(g_slot0);
  ga.k = qkv_slot + k_dec_head_dim;
  ga.v = qkv_slot + 2 * k_dec_head_dim;
  ga.row_stride = k_dec_qkv_dim;
  ga.head_stride = 3 * k_dec_head_dim;
  ga.kv_row_stride = k_dec_qkv_dim;
  ga.kv_head_stride = 3 * k_dec_head_dim;
  ga.rows = S;
  ga.kv_rows = nrows;
  ga.q_heads = k_dec_heads;
  ga.kv_heads = k_dec_heads;
  ga.head_dim = k_dec_head_dim;
  ga.mask = flash::Mask::full;
  ga.out = ring_attn_out.row(g_slot0);
  nn::attend(c, ga);
}

void run_backbone_stream(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo,
                         const FastStaticWeights& sw, const FastPersistent& pers, Ring* ring,
                         RingFeeder* resident_feeder, const gpu::Event* layer_ready,
                         std::size_t slot_bytes, int ff_rows, const std::atomic<bool>* cancel) {
  auto scope = c.scope();
  const int ring_rows = checked_mul_i32(k_fast_ring, geo.slot_rows, "ring_rows");
  auto ring_qkv = c.alloc<__nv_bfloat16>(ring_rows, k_dec_qkv_dim);
  auto ring_attn_out = c.alloc<__nv_bfloat16>(ring_rows, k_dec_dim);
  auto win_qkv = c.alloc<__nv_bfloat16>(geo.max_win_rows, k_dec_qkv_dim);
  auto win_out = c.alloc<__nv_bfloat16>(geo.max_win_rows, k_dec_dim);
  auto prefix_kv = c.alloc<__nv_bfloat16>(2 * k_dec_heads * (2 * geo.S), k_dec_head_dim);
  auto global_ws = c.alloc_ws(fast_global_attn_workspace_bytes(geo.S, k_dec_heads));

  if (c.is_measuring()) {
    Bump lb = Bump::measure();
    const auto x_dummy = nn::Tensor<__nv_bfloat16>{nullptr, geo.slot_rows, k_dec_dim};
    const auto qkv_dummy = nn::Tensor<__nv_bfloat16>{nullptr, geo.slot_rows, k_dec_qkv_dim};
    if (cfg.is_int8) {
      const auto lw = FastLayerInt8::carve(lb);
      run_qkv_int8(c, 0, sw, lw, x_dummy, qkv_dummy);
      run_post_int8(c, 0, sw, lw, x_dummy, x_dummy, ff_rows);
    } else {
      const auto lw = VitBf16Layer::carve(lb, k_dec_dim, k_dec_ff_dim);
      run_qkv_bf16(c, 0, sw, lw, pers, x_dummy, qkv_dummy);
      run_post_bf16(c, 0, sw, lw, pers, x_dummy, x_dummy, ff_rows);
    }
    if (cfg.use_anchor) run_tap(c, cfg, sw, pers, geo, 0);
    return;
  }

  gpu::PaceWindow pace_window;
  for (int l = 0; l < cfg.num_layers; ++l) {
    throw_if_cancelled(cancel);
    if (cfg.use_anchor && l == cfg.tap_at) run_tap(c, cfg, sw, pers, geo, 0);

    if (resident_feeder) resident_feeder->wait_issued(l);
    if (layer_ready) layer_ready[l].wait_on(c.stream);
    Ring::Guard lease = ring ? ring->lease(l) : Ring::Guard{};
    std::byte* lptr = pers.dev_layers ? (pers.dev_layers + std::size_t(l) * slot_bytes)
                                      : const_cast<std::byte*>(lease.ptr);
    Bump lb = Bump::over(lptr, slot_bytes);
    const FastLayerInt8 lw_i8 = cfg.is_int8 ? FastLayerInt8::carve(lb) : FastLayerInt8{};
    const VitBf16Layer lw_bf = !cfg.is_int8 ? VitBf16Layer::carve(lb, k_dec_dim, k_dec_ff_dim) : VitBf16Layer{};
    const FastShiftPlan& sh = geo.shifts[l & 1];
    const float2* rope_tbl = pers.dev_rope[l & 1];

    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.rows[std::size_t(b)].first;
      const int r1 = geo.rows[std::size_t(b)].second;
      const int nrows = r1 - r0;
      const int s0 = (b % k_fast_ring) * geo.slot_rows;
      auto x_blk = pers.dev_x.slice(r0, nrows);
      auto qkv_blk = ring_qkv.slice(s0, nrows);

      if (cfg.is_int8) run_qkv_int8(c, l, sw, lw_i8, x_blk, qkv_blk);
      else run_qkv_bf16(c, l, sw, lw_bf, pers, x_blk, qkv_blk);

      flash::Args prep = nn::interleaved_qkv(qkv_blk, nn::Tensor<__nv_bfloat16>{nullptr, nrows, k_dec_dim},
                                             k_dec_heads, k_dec_head_dim,
                                             rope_tbl + std::size_t(r0) * k_dec_rope_pairs, k_dec_rope_pairs);
      prep.qk_rms(k_dec_eps);
      prep.prepare_only = true;
      nn::attend(c, prep);

      for (const FastWindowSpan& wb : sh.windows_at[std::size_t(b)])
        run_window_span(c, pers, wb, ring_qkv, ring_attn_out, win_qkv, win_out, prefix_kv);
      run_global_attention(c, ring_qkv, ring_attn_out, s0, nrows, geo.S, global_ws.data);

      for (int blk_c : sh.blocks_at[std::size_t(b)]) {
        const int c0 = geo.rows[std::size_t(blk_c)].first;
        const int cn = geo.rows[std::size_t(blk_c)].second - c0;
        const int cs = (blk_c % k_fast_ring) * geo.slot_rows;
        if (cfg.is_int8)
          run_post_int8(c, l, sw, lw_i8, ring_attn_out.slice(cs, cn), pers.dev_x.slice(c0, cn), ff_rows);
        else
          run_post_bf16(c, l, sw, lw_bf, pers, ring_attn_out.slice(cs, cn), pers.dev_x.slice(c0, cn), ff_rows);
      }
    }
    gpu::pace(c.stream);
  }
}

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
    const int hw_q = checked_mul_i32(H_lat * 4, W_lat * 4, "detail hw_q");
    const int hw_h = checked_mul_i32(H_lat * 8, W_lat * 8, "detail hw_h");
    const int hw_f = checked_mul_i32(H_lat * 16, W_lat * 16, "detail hw_f");
    q_st.resize(cfg.q_dil.size());
    for (auto& s : q_st) {
      s.cur = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_q, "q_st"), k_detail_q_ch).data;
      s.next = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_q, "q_st"), k_detail_q_ch).data;
      s.valid = false;
    }
    for (auto& s : h_st) {
      s.cur = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_h, "h_st"), k_detail_h_ch).data;
      s.next = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_h, "h_st"), k_detail_h_ch).data;
      s.valid = false;
    }
    f_st.resize(std::size_t(cfg.f_depth));
    for (auto& s : f_st) {
      s.cur = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_f, "f_st"), k_detail_f_ch).data;
      s.next = c.alloc<__nv_bfloat16>(checked_mul_i32(2, hw_f, "f_st"), k_detail_f_ch).data;
      s.valid = false;
    }
  }
};

void run_dense_res_block(nn::Ctx& c, const DenseResWeights& bw, DetailStateBufs::Slot& slot, int F, int H, int W,
                         int C, int groups, int dil, __nv_bfloat16* x_inout, void* blas_ws) {
  auto scope = c.scope();
  const int hw = H * W;
  const int f_hw = checked_mul_i32(F, hw, "detail f_hw");
  auto conv_out = c.alloc<__nv_bfloat16>(f_hw, C);
  {
    auto col_scope = c.scope();
    auto col = c.alloc<__nv_bfloat16>(f_hw, C * 9);
    if (!c.is_measuring()) {
      launch_im2col_nhwc_bf16(x_inout, F, H, W, C, dil, col.data, c.stream);
      gemm_bf16(c, bw.conv_w, col.data, conv_out.data, bw.conv_b, f_hw, C, C * 9, blas_ws);
    }
  }
  auto mix_out = c.alloc<__nv_bfloat16>(f_hw, C);
  {
    auto t_scope = c.scope();
    auto cat3 = c.alloc<__nv_bfloat16>(f_hw, 3 * C);
    if (!c.is_measuring()) {
      launch_temporal_concat_nhwc_bf16(slot.valid ? slot.cur : nullptr, conv_out.data, F, hw, C, cat3.data,
                                       slot.next, c.stream);
      std::swap(slot.cur, slot.next);
      slot.valid = true;
    }
    gemm_bf16(c, bw.tconv_w, cat3.data, mix_out.data, bw.tconv_b, f_hw, C, 3 * C, blas_ws);
  }
  if (C == groups * 3 && (C == 24 || C == 48)) {
    auto gn_ws = c.alloc_ws(fast_gn3_workspace_bytes(F, hw, groups));
    if (!c.is_measuring()) {
      launch_fast_group_norm_silu_add_c3_nhwc_bf16(mix_out.data, bw.norm_w, bw.norm_b, x_inout, gn_ws.data, F, hw, C,
                                                   groups, k_dec_eps, c.stream);
    }
  } else {
    auto gn_ws = c.alloc_ws(norm::group_norm_workspace_bytes(F, hw, groups));
    if (!c.is_measuring()) {
      norm::group_norm_bf16(mix_out.data, bw.norm_w, bw.norm_b, conv_out.data, gn_ws.data, F, hw, C, groups,
                            k_dec_eps, true, c.stream);
      norm::add_inplace(x_inout, conv_out.data, std::size_t(f_hw) * C, c.stream);
    }
  }
}

void run_dw_res_block(nn::Ctx& c, const DWResWeights& fb, DetailStateBufs::Slot& fslot, int F, int Hf, int Wf,
                      __nv_bfloat16* xf) {
  auto scope = c.scope();
  const int hw_f = Hf * Wf;
  const int f_hw = checked_mul_i32(F, hw_f, "detail f_hw_full");
  auto dw_out = c.alloc<__nv_bfloat16>(f_hw, k_detail_f_ch);
  if (!c.is_measuring()) {
    launch_dw_conv2d_3x3_nhwc_bf16(xf, fb.dw_w, fb.dw_b, F, Hf, Wf, k_detail_f_ch, dw_out.data, c.stream);
    launch_dw_temporal_mlp_add_c16_nhwc_bf16(fslot.valid ? fslot.cur : nullptr, dw_out.data, fb.tdw_w, fb.pw1_w,
                                             fb.pw1_b, fb.pw2_w, fb.pw2_b, F, hw_f, xf, fslot.next, c.stream);
    std::swap(fslot.cur, fslot.next);
    fslot.valid = true;
  }
}

void run_detail_chunk(nn::Ctx& c, const FastConfig& cfg, const DetailWeights& dw, DetailStateBufs& st,
                      const __nv_bfloat16* q_in, const __nv_bfloat16* base_in, int F, int H_lat, int W_lat,
                      __nv_bfloat16* delta_out, void* blas_ws) {
  auto scope = c.scope();
  const int Hq = H_lat * 4, Wq = W_lat * 4, f_hw_q = checked_mul_i32(F, Hq * Wq, "f_hw_q");
  const int Hh = H_lat * 8, Wh = W_lat * 8, f_hw_h = checked_mul_i32(F, Hh * Wh, "f_hw_h");
  const int Hf = H_lat * 16, Wf = W_lat * 16, f_hw_f = checked_mul_i32(F, Hf * Wf, "f_hw_f");

  auto xh = c.alloc<__nv_bfloat16>(f_hw_h, k_detail_h_ch);
  {
    auto q_scope = c.scope();
    auto xq = c.alloc<__nv_bfloat16>(f_hw_q, k_detail_q_ch);
    {
      auto p_scope = c.scope();
      auto rgb_q = c.alloc<__nv_bfloat16>(f_hw_q, 3);
      if (!c.is_measuring()) {
        launch_avg_pool2d_nhwc_bf16(base_in, F, Hf, Wf, 3, 4, rgb_q.data, c.stream);
        launch_conv1x1_direct_nhwc_bf16(rgb_q.data, dw.rgb_q_w, dw.rgb_q_b, f_hw_q, 3, k_detail_q_ch, xq.data,
                                        c.stream);
        norm::add_inplace(xq.data, q_in, std::size_t(f_hw_q) * k_detail_q_ch, c.stream);
      }
    }
    for (std::size_t i = 0; i < cfg.q_dil.size(); ++i)
      run_dense_res_block(c, dw.q_blocks[i], st.q_st[i], F, Hq, Wq, k_detail_q_ch, 16, cfg.q_dil[i], xq.data, blas_ws);

    auto up_q = c.alloc<__nv_bfloat16>(f_hw_q, 96);
    auto rgb_h = c.alloc<__nv_bfloat16>(f_hw_h, 3);
    gemm_bf16(c, dw.up_h_w, xq.data, up_q.data, dw.up_h_b, f_hw_q, 96, k_detail_q_ch, blas_ws);
    if (!c.is_measuring()) {
      launch_avg_pool2d_nhwc_bf16(base_in, F, Hf, Wf, 3, 2, rgb_h.data, c.stream);
      launch_pixel_shuffle2_add_rgb_nhwc_bf16(up_q.data, rgb_h.data, dw.rgb_h_w, dw.rgb_h_b, F, Hq, Wq,
                                              k_detail_h_ch, xh.data, c.stream);
    }
  }
  for (int i = 0; i < k_detail_h_blocks; ++i)
    run_dense_res_block(c, dw.h_blocks[i], st.h_st[i], F, Hh, Wh, k_detail_h_ch, 8, 1, xh.data, blas_ws);

  auto xf = c.alloc<__nv_bfloat16>(f_hw_f, k_detail_f_ch);
  {
    auto u_scope = c.scope();
    auto up_h = c.alloc<__nv_bfloat16>(f_hw_h, 64);
    gemm_bf16(c, dw.up_f_w, xh.data, up_h.data, dw.up_f_b, f_hw_h, 64, k_detail_h_ch, blas_ws);
    if (!c.is_measuring()) {
      launch_pixel_shuffle2_add_rgb_nhwc_bf16(up_h.data, base_in, dw.rgb_f_w, dw.rgb_f_b, F, Hh, Wh,
                                              k_detail_f_ch, xf.data, c.stream);
    }
  }
  for (int i = 0; i < cfg.f_depth; ++i)
    run_dw_res_block(c, dw.f_blocks[std::size_t(i)], st.f_st[std::size_t(i)], F, Hf, Wf, xf.data);

  if (!c.is_measuring())
    launch_conv2d_3x3_direct_nhwc_bf16(xf.data, dw.out_w, dw.out_b, F, Hf, Wf, k_detail_f_ch, 3, delta_out, c.stream);
}

void run_decode_head(nn::Ctx& c, const FastConfig& cfg, const FastGeometry& geo, const FastStaticWeights& sw,
                     const FastPersistent& pers, bool only_first_frame, D2hStager* stager,
                     std::uint8_t* host_u8, float* host_f32, Decoder::FrameCallback on_frame, void* on_frame_ctx,
                     const std::atomic<bool>* cancel, std::vector<std::uint8_t>& chunk_u8) {
  if (cfg.use_anchor) run_tap(c, cfg, sw, pers, geo, 1);

  auto scope = c.scope();
  const int H = geo.H, W = geo.W, hw = H * W;
  const int Hf = checked_mul_i32(H, k_vae_ratio, "Hf"), Wf = checked_mul_i32(W, k_vae_ratio, "Wf");
  const int max_n_t = std::min(cfg.block, geo.T);
  const int max_tok = max_n_t * hw;
  const int max_fb = only_first_frame ? 1 : (max_n_t * k_vae_ratio_t - cfg.frames_to_trim);

  DetailStateBufs dstate;
  if (cfg.use_detail) dstate.carve(c, cfg, H, W);

  auto base_buf = c.alloc<__nv_bfloat16>(checked_mul_i32(max_fb, Hf, "base_rows"), Wf * k_rgb_channels);
  auto q_buf = cfg.use_detail
                   ? c.alloc<__nv_bfloat16>(checked_mul_i32(max_fb, H * 4, "q_rows"), (W * 4) * k_detail_q_ch)
                   : nn::Tensor<__nv_bfloat16>{};
  const int chunk_f = cfg.use_detail ? std::min(k_detail_frames_chunk, max_fb) : max_fb;

  if (c.is_measuring()) {
    {
      auto proj_scope = c.scope();
      (void)c.alloc<__nv_bfloat16>(max_tok, k_dec_dim);
      (void)c.alloc<__nv_bfloat16>(max_tok, k_dec_proj_out_dim);
    }
    {
      auto chunk_scope = c.scope();
      if (cfg.use_detail) {
        (void)c.alloc<__nv_bfloat16>(checked_mul_i32(chunk_f, Hf, "delta_rows"), Wf * k_rgb_channels);
        run_detail_chunk(c, cfg, sw.detail, dstate, nullptr, nullptr, chunk_f, H, W, nullptr, pers.dev_blas_ws);
      }
      {
        auto fin_scope = c.scope();
        (void)c.alloc<std::uint8_t>(checked_mul_i32(chunk_f, Hf, "u8_rows"), Wf * k_rgb_channels);
        if (host_f32) (void)c.alloc<float>(checked_mul_i32(chunk_f, Hf, "f32_rows"), Wf * k_rgb_channels);
      }
    }
    return;
  }
  TELA_CHECK(stager != nullptr, "fast vae: null D2hStager");

  int f_write = 0;
  for (int b = 0; b < geo.nb; ++b) {
    throw_if_cancelled(cancel);
    const int r0 = geo.rows[std::size_t(b)].first;
    const int tok_rows = (geo.rows[std::size_t(b)].second - r0) - geo.S;
    const int n_t = tok_rows / hw;
    const int F_b = only_first_frame ? 1 : (n_t * k_vae_ratio_t - cfg.frames_to_trim);

    {
      auto proj_scope = c.scope();
      auto u_buf = c.alloc<__nv_bfloat16>(max_tok, k_dec_dim);
      auto proj_buf = c.alloc<__nv_bfloat16>(max_tok, k_dec_proj_out_dim);
      norm::layer_norm(pers.dev_x.row(r0), sw.norm_out_w, sw.norm_out_b, tok_rows, k_dec_dim, k_dec_eps,
                       u_buf.data, c.stream);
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
    }

    const int step_f = cfg.use_detail ? k_detail_frames_chunk : F_b;
    auto chunk_scope = c.scope();
    auto delta_buf = cfg.use_detail
                         ? c.alloc<__nv_bfloat16>(checked_mul_i32(chunk_f, Hf, "delta_rows"), Wf * k_rgb_channels)
                         : nn::Tensor<__nv_bfloat16>{};
    for (int f0 = 0; f0 < F_b; f0 += step_f) {
      throw_if_cancelled(cancel);
      const int fn = std::min(step_f, F_b - f0);
      const __nv_bfloat16* base_slice = base_buf.data + std::size_t(f0) * Hf * Wf * k_rgb_channels;
      const __nv_bfloat16* delta_ptr = nullptr;
      if (cfg.use_detail) {
        const __nv_bfloat16* q_slice = q_buf.data + std::size_t(f0) * (H * 4) * (W * 4) * k_detail_q_ch;
        run_detail_chunk(c, cfg, sw.detail, dstate, q_slice, base_slice, fn, H, W, delta_buf.data, pers.dev_blas_ws);
        delta_ptr = delta_buf.data;
      }
      {
        auto fin_scope = c.scope();
        auto out_u8_dev = c.alloc<std::uint8_t>(checked_mul_i32(fn, Hf, "u8_rows"), Wf * k_rgb_channels);
        auto out_f32_dev =
            host_f32 ? c.alloc<float>(checked_mul_i32(fn, Hf, "f32_rows"), Wf * k_rgb_channels) : nn::Tensor<float>{};
        launch_fast_finalize_nhwc_bf16(base_slice, delta_ptr, fn, Hf, Wf, out_u8_dev.data,
                                       host_f32 ? out_f32_dev.data : nullptr, c.stream);
        const std::size_t frame_bytes = std::size_t(Hf) * Wf * k_rgb_channels;
        const std::size_t chunk_bytes = std::size_t(fn) * frame_bytes;
        if (on_frame != nullptr) {
          if (chunk_u8.size() < chunk_bytes) chunk_u8.resize(chunk_bytes);
          stager->copy_async(chunk_u8.data(), out_u8_dev.data, chunk_bytes, c.stream);
          stager->flush_all();
          if (!stager->is_pinned()) gpu::sync_download(c.stream);
          for (int fi = 0; fi < fn; ++fi) {
            throw_if_cancelled(cancel);
            on_frame(on_frame_ctx, chunk_u8.data() + std::size_t(fi) * frame_bytes, f_write + fi);
          }
        } else {
          const std::size_t dst_off = std::size_t(f_write) * frame_bytes;
          stager->copy_async(host_u8 + dst_off, out_u8_dev.data, chunk_bytes, c.stream);
          if (host_f32) stager->copy_async(host_f32 + dst_off, out_f32_dev.data, chunk_bytes * sizeof(float), c.stream);
        }
      }
      f_write += fn;
    }
    if (only_first_frame) break;
  }
  TELA_CHECK(only_first_frame ? (f_write == 1) : (f_write == Decoder::output_frames(geo.T)),
             "fast vae: output frame count mismatch");
}

std::size_t measure_fast_decode(const FastConfig& cfg, const FastGeometry& geo, std::size_t static_bytes,
                                std::size_t slot_bytes, bool resident, int ff_rows, bool only_first, bool need_f32) {
  nn::Ctx c = nn::Ctx::measure();
  const FastPersistent pers = carve_fast_persistent(c, cfg, geo, static_bytes, slot_bytes, resident);
  Bump sb = Bump::measure();
  const FastStaticWeights dummy_sw = carve_fast_static(sb, cfg);
  if (cfg.use_anchor) run_anchor_2d(c, cfg, geo, dummy_sw, pers);
  run_backbone_stream(c, cfg, geo, dummy_sw, pers, nullptr, nullptr, nullptr, slot_bytes, ff_rows, nullptr);
  float dummy_f32 = 0.f;
  std::vector<std::uint8_t> dummy_chunk;
  run_decode_head(c, cfg, geo, dummy_sw, pers, only_first, nullptr, nullptr, need_f32 ? &dummy_f32 : nullptr, nullptr,
                  nullptr, nullptr, dummy_chunk);
  return c.total_bytes();
}

struct FastDecodePlan {
  bool resident = true;
  int ff_rows = k_fast_ff_rows_default;
  std::size_t bytes = 0;
};

FastDecodePlan select_fast_plan(const FastConfig& cfg, const FastGeometry& geo, std::size_t static_bytes,
                                std::size_t slot_bytes, std::size_t limit_bytes, bool only_first, bool need_f32) {
  const std::size_t res_hi =
      measure_fast_decode(cfg, geo, static_bytes, slot_bytes, true, k_fast_ff_rows_hi, only_first, need_f32);
  if (res_hi <= limit_bytes) return {true, k_fast_ff_rows_hi, res_hi};

  std::vector<FastDecodePlan> cands;
  std::vector<vram::Option> opts;
  auto add = [&](bool resident, int ff_rows, double penalty) {
    const std::size_t bytes =
        measure_fast_decode(cfg, geo, static_bytes, slot_bytes, resident, ff_rows, only_first, need_f32);
    opts.push_back({.workspace_bytes = bytes, .extra_ms = penalty});
    cands.push_back({resident, ff_rows, bytes});
  };
  add(true, k_fast_ff_rows_hi, 0.0);
  add(true, k_fast_ff_rows_default, 0.5);
  add(true, k_fast_ff_rows_low, 1.5);
  add(false, k_fast_ff_rows_default, 20.0);
  add(false, k_fast_ff_rows_low, 25.0);
  const vram::Pick picked = vram::pick(limit_bytes, {}, opts, 22.0, 1.0);
  return cands[picked.index >= 0 ? std::size_t(picked.index) : (cands.size() - 1)];
}

struct FastHeaderInfo {
  FastConfig cfg{};
  std::size_t static_bytes = 0;
  std::size_t slot_bytes = 0;
};

FastHeaderInfo inspect_fast_header(const Safetensors& st, const std::filesystem::path& path) {
  const std::string path_u8 = parse::utf8_from_path(path);
  if (!has_fast_probe(st)) throw std::runtime_error(path_u8 + ": not a Sol/CrispVAE checkpoint");
  const std::string pref = detect_fast_prefix(st);
  const TensorView& probe_w = st.at(pref + "blocks.0.attn.to_qkv.weight");
  const bool is_i8 = (probe_w.dtype == Dtype::i8);
  if (!is_i8 && !is_float_dtype(probe_w.dtype))
    throw std::runtime_error(path_u8 + ": unsupported Sol/CrispVAE weight dtype");
  FastHeaderInfo info;
  info.cfg = parse_fast_config(st.names(), st.metadata(), is_i8);
  info.cfg.prefix = pref;
  info.static_bytes = fast_static_bytes(info.cfg);
  info.slot_bytes = fast_layer_slot_bytes(info.cfg.is_int8);
  return info;
}

FastHeaderInfo cached_fast_header(const std::filesystem::path& path) {
  return cached_vae_header<FastHeaderInfo>(path, inspect_fast_header);
}

void validate_precision_for_fast(const std::filesystem::path& path, DecodePrecision prec, bool ckpt_is_int8) {
  const std::string path_u8 = parse::utf8_from_path(path);
  if (prec == DecodePrecision::int4) {
    throw std::runtime_error(path_u8 +
                             ": --quant vae-video-dec=int4 is not supported for Sol/CrispVAE checkpoints; "
                             "use int8 (for int8_convrot) or fp16 (for bf16/f32)");
  }
  if (prec == DecodePrecision::fp16 && ckpt_is_int8) {
    throw std::runtime_error(path_u8 +
                             ": quantized INT8 Sol/CrispVAE checkpoint cannot run with --quant vae-video-dec=fp16; "
                             "pass --quant vae-video-dec=int8 or a BF16/F32 checkpoint");
  }
  if (prec != DecodePrecision::fp16 && !ckpt_is_int8) {
    throw std::runtime_error(path_u8 +
                             ": floating-point Sol/CrispVAE checkpoint requires --quant vae-video-dec=fp16 "
                             "(or pass an int8_convrot checkpoint for int8)");
  }
}

void load_anchor_weights(const Safetensors& st, const FastConfig& cfg, const AnchorWeights& a,
                         std::vector<HostCopy>& batch) {
  auto k = [&](std::string_view name) { return fast_key(st, cfg.prefix, name); };
  queue_or_convert(st, k("anchor.k_proj.weight"), {k_anchor_heads * k_anchor_head_dim, k_dec_dim}, a.k_proj_w, batch);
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

void load_detail_weights(const Safetensors& st, const FastConfig& cfg, const DetailWeights& d,
                         std::vector<HostCopy>& batch) {
  auto k = [&](std::string_view name) { return fast_key(st, cfg.prefix, name); };
  queue_or_convert(st, k("detail.detail_in.weight"), {k_detail_q_ch * 64, k_dec_dim}, d.detail_in_w, batch);
  queue_or_convert(st, k("detail.detail_in.bias"), {k_detail_q_ch * 64}, d.detail_in_b, batch);
  queue_or_convert(st, k("detail.rgb_q_proj.weight"), {k_detail_q_ch, 3, 1, 1}, d.rgb_q_w, batch);
  queue_or_convert(st, k("detail.rgb_q_proj.bias"), {k_detail_q_ch}, d.rgb_q_b, batch);
  for (std::size_t i = 0; i < d.q_blocks.size(); ++i) {
    const std::string bp = "detail.q_blocks." + std::to_string(i);
    queue_or_convert(st, k(bp + ".conv.weight"), {k_detail_q_ch, k_detail_q_ch, 3, 3}, d.q_blocks[i].conv_w, batch);
    queue_or_convert(st, k(bp + ".conv.bias"), {k_detail_q_ch}, d.q_blocks[i].conv_b, batch);
    queue_or_convert(st, k(bp + ".tconv.mix.weight"), {k_detail_q_ch, 3 * k_detail_q_ch, 1, 1}, d.q_blocks[i].tconv_w,
                     batch);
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
    queue_or_convert(st, k(bp + ".conv.weight"), {k_detail_h_ch, k_detail_h_ch, 3, 3}, d.h_blocks[i].conv_w, batch);
    queue_or_convert(st, k(bp + ".conv.bias"), {k_detail_h_ch}, d.h_blocks[i].conv_b, batch);
    queue_or_convert(st, k(bp + ".tconv.mix.weight"), {k_detail_h_ch, 3 * k_detail_h_ch, 1, 1}, d.h_blocks[i].tconv_w,
                     batch);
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

void load_layer_weights(const Safetensors& st, const FastConfig& cfg, int l, const FastStaticWeights& sw,
                        Bump& lb, std::vector<HostCopy>& batch) {
  const std::string p = cfg.prefix + "blocks." + std::to_string(l);
  queue_or_convert(st, p + ".norm1.weight", {k_dec_dim}, sw.norm1 + std::size_t(l) * k_dec_dim, batch);
  queue_or_convert(st, p + ".norm2.weight", {k_dec_dim}, sw.norm2 + std::size_t(l) * k_dec_dim, batch);
  queue_or_convert(st, p + ".scale1", {k_dec_dim}, sw.scale1 + std::size_t(l) * k_dec_dim, batch);
  queue_or_convert(st, p + ".scale2", {k_dec_dim}, sw.scale2 + std::size_t(l) * k_dec_dim, batch);

  if (cfg.is_int8) {
    const FastLayerInt8 lw = FastLayerInt8::carve(lb);
    auto load_lin = [&](const char* sub, const nn::Linear& lin) {
      const linear::Weight& w = lin.w;
      const std::string stem = p + sub;
      quant::verify_convrot_256(st, stem, w.cols);
      queue_or_convert(st, stem + ".bias", {w.rows}, const_cast<__nv_bfloat16*>(w.bias), batch);
      const TensorView& wv = expect_tensor(st, stem + ".weight", Dtype::i8, {w.rows, w.cols});
      batch.push_back({w.codes, st.slice(wv)});
      quant::read_int8_row_scales(st, stem, w.rows, w.scale);
    };
    load_lin(".attn.to_qkv", lw.qkv);
    load_lin(".attn.to_out", lw.out);
    load_lin(".ff.w1", lw.w1);
    load_lin(".ff.w2", lw.w2);
  } else {
    const VitBf16Layer lw = VitBf16Layer::carve(lb, k_dec_dim, k_dec_ff_dim);
    queue_vit_float_layer(st, p + ".", k_dec_dim, k_dec_ff_dim, lw, batch);
  }
}

}

FastGeometry FastGeometry::build(int T, int H, int W, int window, int block, int time_shift, int S, int ring,
                                 int max_windows) {
  if (T <= 0 || H <= 0 || W <= 0 || window <= 0 || block <= 0 || time_shift < 0 || S < 0 || ring < 2 ||
      max_windows <= 0) {
    throw std::invalid_argument("fast vae: invalid geometry parameters");
  }
  FastGeometry geo{};
  geo.T = T;
  geo.H = H;
  geo.W = W;
  geo.S = S;
  geo.nb = div_up(T, block);
  const int hw = checked_mul_i32(H, W, "H*W");
  geo.slot_rows = checked_add_i32(checked_mul_i32(block, hw, "block*HW"), S, "slot_rows");
  (void)checked_mul_i32(ring, geo.slot_rows, "ring*slot_rows");
  geo.starts.resize(std::size_t(geo.nb) + 1);
  geo.rows.resize(std::size_t(geo.nb));
  for (int b = 0; b <= geo.nb; ++b) {
    const int tok = checked_mul_i32(std::min(b * block, T), hw, "starts_tok");
    const int glb = checked_mul_i32(b, S, "starts_glb");
    geo.starts[std::size_t(b)] = checked_add_i32(tok, glb, "starts");
  }
  for (int b = 0; b < geo.nb; ++b)
    geo.rows[std::size_t(b)] = {geo.starts[std::size_t(b)], geo.starts[std::size_t(b + 1)]};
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
      const int gk_off = int(geo.flat_gk.size());
      for (int si = 0; si < S; ++si) geo.flat_gk.push_back(gslot_of(b0, si));
      if (b1 != b0) {
        for (int si = 0; si < S; ++si) geo.flat_gk.push_back(gslot_of(b1, si));
      }
      const int gk_count = int(geo.flat_gk.size()) - gk_off;

      std::vector<std::array<int, 4>> swins;
      swins.reserve(y_spans.size() * x_spans.size());
      for (const auto& [y_lo, y_hi] : y_spans)
        for (const auto& [x_lo, x_hi] : x_spans) swins.push_back({y_lo, y_hi, x_lo, x_hi});

      for (std::size_t wi = 0; wi < swins.size(); wi += std::size_t(max_windows)) {
        const std::size_t wend = std::min(swins.size(), wi + std::size_t(max_windows));
        FastWindowSpan span{};
        span.qi_off = int(geo.flat_qi.size());
        span.segs_off = int(geo.flat_segs.size());
        span.gk_off = gk_off;
        span.gk_count = gk_count;
        int cur_len = 0;
        geo.flat_segs.push_back(0);
        for (std::size_t k = wi; k < wend; ++k) {
          const auto [y_lo, y_hi, x_lo, x_hi] = swins[k];
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) geo.flat_qi.push_back(slot_of(t, y, x));
          cur_len = int(geo.flat_qi.size()) - span.qi_off;
          geo.flat_segs.push_back(cur_len);
        }
        span.qi_count = cur_len;
        span.segs_count = int(geo.flat_segs.size()) - span.segs_off;
        geo.max_win_rows = std::max(geo.max_win_rows, span.qi_count);
        sp.windows_at[std::size_t(b1)].push_back(span);
      }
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
  bool has_unprefixed = false, has_prefixed = false;
  for (const std::string& raw : keys) {
    if (raw == "blocks.0.attn.to_qkv.weight") has_unprefixed = true;
    else if (raw == "decoder.blocks.0.attn.to_qkv.weight") has_prefixed = true;
  }
  cfg.prefix = (!has_unprefixed && has_prefixed) ? "decoder." : "";

  bool has_anchor_key = false, has_detail_key = false;
  std::set<int> block_ids;
  for (const std::string& raw : keys) {
    std::string_view k = raw;
    if (!cfg.prefix.empty() && k.starts_with(cfg.prefix)) k.remove_prefix(cfg.prefix.size());
    if (k == "anchor.query") has_anchor_key = true;
    if (k == "detail.out_conv.weight") has_detail_key = true;
    if (k.starts_with("blocks.")) {
      const std::size_t dot = k.find('.', 7);
      if (dot != std::string_view::npos) {
        std::size_t pos = 0;
        const std::string idx_s(k.substr(7, dot - 7));
        try {
          const int idx = std::stoi(idx_s, &pos);
          if (pos == idx_s.size() && idx >= 0) block_ids.insert(idx);
        } catch (const std::exception&) {
        }
      }
    }
  }
  auto meta_flag = [&](const char* name, bool def) {
    auto it = metadata.find(name);
    if (it == metadata.end() || it->second.empty()) return def;
    if (it->second == "1" || it->second == "true") return true;
    if (it->second == "0" || it->second == "false") return false;
    throw std::runtime_error(std::string("fast vae metadata '") + name + "': invalid boolean '" + it->second + "'");
  };

  const int inferred_layers = block_ids.empty() ? 24 : int(block_ids.size());
  cfg.num_layers = parse_meta_int(metadata, "tela.num_layers", inferred_layers, 1, k_max_layers);
  if (!block_ids.empty()) {
    for (int l = 0; l < cfg.num_layers; ++l) {
      if (!block_ids.contains(l))
        throw std::runtime_error(std::format("fast vae checkpoint missing contiguous block {}", l));
    }
  }
  cfg.tap_at = parse_meta_int(metadata, "tela.tap_at", cfg.num_layers == 24 ? 20 : cfg.num_layers / 2, 0,
                              cfg.num_layers - 1);
  cfg.f_depth = parse_meta_int(metadata, "tela.f_depth", 1, 0, k_max_f_depth);
  cfg.use_anchor = meta_flag("tela.use_anchor", has_anchor_key);
  cfg.use_detail = meta_flag("tela.use_detail", has_detail_key);
  if (auto it = metadata.find("tela.q_dil"); it != metadata.end() && !it->second.empty()) {
    cfg.q_dil.clear();
    const std::string_view sv = it->second;
    std::size_t pos = 0;
    for (;;) {
      const std::size_t comma = sv.find(',', pos);
      const std::string_view tok = sv.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
      const int d = parse_strict_int(tok, "tela.q_dil");
      if (d < 1 || d > k_max_dilation)
        throw std::runtime_error(std::format("fast vae metadata 'tela.q_dil': dilation {} out of range [1, {}]", d,
                                             k_max_dilation));
      cfg.q_dil.push_back(d);
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    if (cfg.q_dil.empty() || int(cfg.q_dil.size()) > k_max_q_blocks)
      throw std::runtime_error("fast vae metadata 'tela.q_dil': invalid block count");
  }
  return cfg;
}

// dead-wiring-ok: test-hook
std::size_t measure_fast_scratch(const FastConfig& cfg, int t, int h, int w, bool resident, bool need_f32) {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("measure_fast_scratch: invalid dims");
  const bool still = (t == 1);
  const int t_eff = still ? cfg.block : t;
  const FastGeometry geo = FastGeometry::build(t_eff, h, w, cfg.window, cfg.block, cfg.time_shift,
                                               cfg.num_registers + 1, k_fast_ring, k_fast_max_windows);
  return measure_fast_decode(cfg, geo, fast_static_bytes(cfg), fast_layer_slot_bytes(cfg.is_int8), resident,
                             k_fast_ff_rows_default, still, need_f32);
}

struct FastDecoder::Impl {
  FastConfig cfg{};
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = 0;
  std::size_t slot_bytes = 0;
  std::unique_ptr<Pinned> static_buf;
  mutable LayerTable layers;
  mutable std::unique_ptr<Pinned> pinned_io;
  mutable PinnedUploader uploader;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("fast_vae_dec_uploader", k_upload_slot_bytes, threads) {}

  void ensure_pinned_io(std::size_t min_io_bytes = k_pinned_io_bytes) const {
    const std::size_t headroom = os::host_pin_headroom_bytes();
    const std::size_t want_io =
        std::clamp(round_up(min_io_bytes, std::size_t(8192)), k_pinned_io_bytes, k_max_pinned_io_bytes);
    if (!pinned_io || pinned_io->size() < want_io) {
      pinned_io.reset();
      pinned_io = try_pin(want_io, headroom);
      if (want_io > k_pinned_io_bytes && (!pinned_io || !pinned_io->is_pinned()))
        pinned_io = try_pin(k_pinned_io_bytes, headroom);
      if (pinned_io && !pinned_io->is_pinned()) pinned_io.reset();
    }
  }

  bool populate_host(const Safetensors& st, DecodePrecision prec, const std::atomic<bool>* cancel,
                     const std::filesystem::path& spill_dir) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;

    const FastHeaderInfo hdr = inspect_fast_header(st, st.path());
    validate_precision_for_fast(st.path(), prec, hdr.cfg.is_int8);
    cfg = hdr.cfg;
    static_bytes = hdr.static_bytes;
    slot_bytes = hdr.slot_bytes;
    static_buf = Pinned::unpinned(static_bytes);
    layers = LayerTable::open(slot_bytes, cfg.num_layers, spill_dir);

    Bump sb = Bump::over(static_buf->data(), static_bytes);
    const FastStaticWeights sw = carve_fast_static(sb, cfg);
    std::vector<HostCopy> batch;
    batch.reserve(128);
    auto k = [&](std::string_view name) { return fast_key(st, cfg.prefix, name); };

    if (const std::string mk = k("latents_mean"); st.has(mk))
      queue_or_convert(st, mk, {k_latent_channels}, sw.lat_mean, batch);
    else std::memcpy(sw.lat_mean, k_default_latents_mean.data(), k_latent_channels * sizeof(float));
    if (const std::string sk = k("latents_std"); st.has(sk))
      queue_or_convert(st, sk, {k_latent_channels}, sw.lat_std, batch);
    else std::memcpy(sw.lat_std, k_default_latents_std.data(), k_latent_channels * sizeof(float));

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
    if (cfg.use_anchor) load_anchor_weights(st, cfg, sw.anchor, batch);
    if (cfg.use_detail) load_detail_weights(st, cfg, sw.detail, batch);

    if (!batch.empty()) {
      uploader.read_host_batch(batch);
      batch.clear();
    }
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];

    for (int l = 0; l < cfg.num_layers; ++l) {
      if (cancelled()) return false;
      Bump lb = Bump::over(layers.stage(l), slot_bytes);
      load_layer_weights(st, cfg, l, sw, lb, batch);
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

  void decode_impl(const float* latent, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                   cudaStream_t stream, std::vector<std::uint8_t>& out_u8, std::vector<float>* frames_f32,
                   Decoder::FrameCallback on_frame, void* on_frame_ctx, const std::atomic<bool>* cancel) const {
    if (!latent || t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("FastDecoder::decode: invalid input");
    if (!scratch || scratch_bytes == 0) throw std::invalid_argument("FastDecoder::decode: missing scratch");
    throw_if_cancelled(cancel);

    const bool still = (t == 1);
    const int t_eff = still ? cfg.block : t;
    const FastGeometry geo = FastGeometry::build(t_eff, h, w, cfg.window, cfg.block, cfg.time_shift,
                                                 cfg.num_registers + 1, k_fast_ring, k_fast_max_windows);
    const bool need_f32 = (frames_f32 != nullptr);
    const std::size_t limit_bytes =
        std::min(scratch_bytes, usable_decode_budget(vram_budget_bytes, scratch_bytes));
    const FastDecodePlan plan =
        select_fast_plan(cfg, geo, static_bytes, slot_bytes, limit_bytes, still, need_f32);
    if (plan.bytes > scratch_bytes) {
      throw std::runtime_error(std::format("FastDecoder::decode: scratch {} B < required {} B", scratch_bytes,
                                           plan.bytes));
    }

    const int max_n_t = std::min(cfg.block, geo.T);
    const int max_fb = still ? 1 : (max_n_t * k_vae_ratio_t - cfg.frames_to_trim);
    const int chunk_f = cfg.use_detail ? std::min(k_detail_frames_chunk, max_fb) : max_fb;
    const std::size_t chunk_u8_bytes = std::size_t(chunk_f) * (std::size_t(h) * k_vae_ratio) *
                                       (std::size_t(w) * k_vae_ratio) * k_rgb_channels;
    ensure_pinned_io(chunk_u8_bytes * 2);
    if (!plan.resident) (void)layers.pin(os::host_pin_headroom_bytes(), "fast_vae_pin");
    Pinned::UnpinGuard unpin_guard(!plan.resident ? layers.ram() : nullptr);

    const int out_frames = Decoder::output_frames(t);
    const std::size_t out_elems = std::size_t(out_frames) * (std::size_t(h) * k_vae_ratio) *
                                  (std::size_t(w) * k_vae_ratio) * k_rgb_channels;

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

    gpu::Stream copy_stream;
    gpu::Event start_ev;
    std::vector<gpu::Event> layer_ready;
    std::vector<std::uint8_t> chunk_u8;
    D2hStager stager(pinned_io ? pinned_io->data() : nullptr, pinned_io ? pinned_io->size() : 0,
                     pinned_io && pinned_io->is_pinned());
    PinnedUploader::DrainGuard drain_guard(uploader, &copy_stream);
    gpu::StreamSyncGuard stream_guard{stream};
    std::unique_ptr<RingFeeder> resident_feeder;

    nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
    const FastPersistent pers =
        carve_fast_persistent(c, cfg, geo, static_bytes, slot_bytes, plan.resident);

    uploader.upload(pers.dev_static, static_buf->data(), static_bytes, stream);
    Bump sb = Bump::over(pers.dev_static, static_bytes);
    const FastStaticWeights sw = carve_fast_static(sb, cfg);

    const std::size_t z_bytes = std::size_t(k_latent_channels) * t_eff * h * w * sizeof(float);
    uploader.upload(pers.dev_z, z_host, z_bytes, stream);
    uploader.upload(pers.dev_starts, geo.starts.data(), geo.starts.size() * sizeof(int), stream);
    if (!geo.flat_qi.empty())
      uploader.upload(pers.dev_qi, geo.flat_qi.data(), geo.flat_qi.size() * sizeof(int), stream);
    if (!geo.flat_segs.empty())
      uploader.upload(pers.dev_segs, geo.flat_segs.data(), geo.flat_segs.size() * sizeof(int), stream);
    if (!geo.flat_gk.empty())
      uploader.upload(pers.dev_gk, geo.flat_gk.data(), geo.flat_gk.size() * sizeof(int), stream);

    Pieces ring_pieces;
    std::unique_ptr<Ring> ring;
    if (plan.resident) {
      copy_stream = gpu::Stream::create(true, true);
      start_ev = gpu::Event::create();
      start_ev.record(stream);
      start_ev.wait_on(copy_stream);
      layer_ready.resize(std::size_t(cfg.num_layers));
      for (int l = 0; l < cfg.num_layers; ++l) layer_ready[std::size_t(l)] = gpu::Event::create();
      int dev_id = 0;
      CUDA_CHECK(cudaGetDevice(&dev_id));
      resident_feeder = std::make_unique<RingFeeder>(
          cfg.num_layers, cfg.num_layers,
          [this, dev_id, dev_layers = pers.dev_layers, &copy_stream, &layer_ready](int l) {
            CUDA_CHECK(cudaSetDevice(dev_id));
            uploader.upload(dev_layers + std::size_t(l) * slot_bytes, layers.source(l), copy_stream);
            layer_ready[std::size_t(l)].record(copy_stream);
          });
      resident_feeder->prefetch();
    } else {
      ring_pieces = layers.pieces(1);
      ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &uploader);
      ring->prefetch();
    }

    for (int p = 0; p < 2; ++p) {
      launch_fast_build_rope(geo.T, geo.H, geo.W, cfg.block, cfg.window, geo.shifts[p].s, geo.shifts[p].st, geo.S,
                             pers.dev_starts, geo.nb, pers.dev_rope[p], stream);
    }
    const int hw = h * w;
    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.rows[std::size_t(b)].first;
      const int n_t = (geo.rows[std::size_t(b)].second - r0 - geo.S) / hw;
      launch_fast_embed_block(pers.dev_z, t_eff, b * cfg.block, n_t, h, w, sw.lat_mean, sw.lat_std, sw.post_q_w,
                              sw.post_q_b, sw.x_emb_w, sw.x_emb_b, sw.reg_tokens, geo.S, pers.dev_x.row(r0), stream);
    }
    if (cfg.use_anchor) run_anchor_2d(c, cfg, geo, sw, pers);

    run_backbone_stream(c, cfg, geo, sw, pers, ring.get(), resident_feeder.get(),
                        plan.resident ? layer_ready.data() : nullptr, slot_bytes, plan.ff_rows, cancel);

    if (on_frame == nullptr) {
      out_u8.resize(out_elems);
      if (frames_f32) frames_f32->resize(out_elems);
    }
    if (resident_feeder) resident_feeder->stop();

    run_decode_head(c, cfg, geo, sw, pers, still, &stager, on_frame ? nullptr : out_u8.data(),
                    frames_f32 ? frames_f32->data() : nullptr, on_frame, on_frame_ctx, cancel, chunk_u8);

    stager.flush_all();
    gpu::sync_download(stream);
    if (copy_stream) gpu::sync_download(copy_stream);
    uploader.drain();
    stream_guard.dismiss();
  }
};

bool FastDecoder::is_fast_checkpoint(const Safetensors& st) noexcept { return has_fast_probe(st); }

bool FastDecoder::is_float_checkpoint(const Safetensors& st) noexcept {
  if (!has_fast_probe(st)) return false;
  const std::string key = detect_fast_prefix(st) + "blocks.0.attn.to_qkv.weight";
  return is_float_dtype(st.at(key).dtype);
}

bool FastDecoder::is_fast_checkpoint(const std::filesystem::path& checkpoint) noexcept {
  try {
    (void)cached_fast_header(checkpoint);
    return true;
  } catch (...) {
    return false;
  }
}

std::size_t FastDecoder::host_bytes(const std::filesystem::path& checkpoint) {
  const FastHeaderInfo info = cached_fast_header(checkpoint);
  return info.static_bytes + LayerTable::ram_bytes(info.slot_bytes, info.cfg.num_layers);
}

std::size_t FastDecoder::scratch_bytes(const std::filesystem::path& checkpoint, int t, int h, int w,
                                       std::size_t vram_budget, std::size_t owned_bytes) {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("FastDecoder::scratch_bytes: invalid dims");
  const FastHeaderInfo info = cached_fast_header(checkpoint);
  const bool still = (t == 1);
  const int t_eff = still ? info.cfg.block : t;
  const FastGeometry geo = FastGeometry::build(t_eff, h, w, info.cfg.window, info.cfg.block, info.cfg.time_shift,
                                               info.cfg.num_registers + 1, k_fast_ring, k_fast_max_windows);
  return select_fast_plan(info.cfg, geo, info.static_bytes, info.slot_bytes,
                          usable_decode_budget(vram_budget, owned_bytes), still, false)
      .bytes;
}

FastDecoder::FastDecoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
FastDecoder::~FastDecoder() = default;

std::unique_ptr<FastDecoder> FastDecoder::load(const Safetensors& st, DecodePrecision precision, int threads,
                                               const std::atomic<bool>* cancel,
                                               const std::filesystem::path& spill_dir) {
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  if (!impl->populate_host(st, precision, cancel, spill_dir)) return nullptr;
  return std::unique_ptr<FastDecoder>(new FastDecoder(std::move(impl)));
}

void FastDecoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void FastDecoder::release_gpu() const noexcept {
  impl_->uploader.release_gpu();
  impl_->pinned_io.reset();
}

std::size_t FastDecoder::host_bytes() const noexcept {
  return impl_->static_bytes + LayerTable::ram_bytes(impl_->slot_bytes, impl_->cfg.num_layers);
}

std::string FastDecoder::label() const {
  const char* arch = (impl_->cfg.use_anchor || impl_->cfg.use_detail) ? "CrispVAE" : "Sol-H3-VAE";
  const char* prec = impl_->cfg.is_int8 ? "int8" : "bf16";
  return std::format("{} {}L {}", arch, impl_->cfg.num_layers, prec);
}

std::size_t FastDecoder::scratch_bytes(int t, int h, int w, std::size_t owned_bytes) const {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("FastDecoder::scratch_bytes: invalid dims");
  const bool still = (t == 1);
  const int t_eff = still ? impl_->cfg.block : t;
  const FastGeometry geo = FastGeometry::build(t_eff, h, w, impl_->cfg.window, impl_->cfg.block,
                                               impl_->cfg.time_shift, impl_->cfg.num_registers + 1, k_fast_ring,
                                               k_fast_max_windows);
  return select_fast_plan(impl_->cfg, geo, impl_->static_bytes, impl_->slot_bytes,
                          usable_decode_budget(impl_->vram_budget_bytes, owned_bytes), still, false)
      .bytes;
}

std::vector<std::uint8_t> FastDecoder::decode(const float* latent, int t, int h, int w, void* scratch,
                                              std::size_t scratch_bytes, cudaStream_t stream,
                                              std::vector<float>* frames_f32) const {
  std::vector<std::uint8_t> out_u8;
  impl_->decode_impl(latent, t, h, w, scratch, scratch_bytes, stream, out_u8, frames_f32, nullptr, nullptr, nullptr);
  return out_u8;
}

void FastDecoder::decode(const float* latent, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                         cudaStream_t stream, Decoder::FrameCallback on_frame, void* ctx,
                         const std::atomic<bool>* cancel) const {
  if (!on_frame) throw std::invalid_argument("FastDecoder::decode: null frame callback");
  std::vector<std::uint8_t> unused_out;
  impl_->decode_impl(latent, t, h, w, scratch, scratch_bytes, stream, unused_out, nullptr, on_frame, ctx, cancel);
}

}
