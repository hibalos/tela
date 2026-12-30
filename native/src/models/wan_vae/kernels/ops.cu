#include "models/wan_vae/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstdint>

namespace tela::wan_vae::ops {
namespace {

constexpr int k_block_threads = 256;
constexpr int k_warp_size = 32;
constexpr int k_warps_per_block = 4;
constexpr int k_patch_channels = 12;
constexpr float k_rms_eps = 1e-12f;

using kernels::FastDiv;
using kernels::is_aligned16;
using kernels::is_aligned8;

__device__ __forceinline__ float ramp_weight(int pos, int len, int ov_lo, int ov_hi) {
  float w = 1.0f;
  if (ov_lo > 0 && pos < ov_lo) w *= (float(pos) + 0.5f) / float(ov_lo);
  if (ov_hi > 0 && pos >= len - ov_hi) w *= (float(len - pos) - 0.5f) / float(ov_hi);
  return w;
}

template <bool Accum>
__device__ __forceinline__ void store_bf16x8_accum(uint4* dst, std::size_t idx, float (&v)[8]) {
  if constexpr (Accum) {
    float cur[8];
    kernels::unpack_bf16x8(dst[idx], cur);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] += cur[k];
  }
  dst[idx] = kernels::pack_bf16x8(v);
}

__device__ __forceinline__ void load_avg2x2_bf16x8(const uint4* x, std::size_t base0, std::size_t w_in_vecs,
                                                   std::size_t c_vecs, float (&avg)[8]) {
  float f0[8], f1[8], f2[8], f3[8];
  kernels::unpack_bf16x8(__ldg(&x[base0]), f0);
  kernels::unpack_bf16x8(__ldg(&x[base0 + c_vecs]), f1);
  kernels::unpack_bf16x8(__ldg(&x[base0 + w_in_vecs]), f2);
  kernels::unpack_bf16x8(__ldg(&x[base0 + w_in_vecs + c_vecs]), f3);
#pragma unroll
  for (int k = 0; k < 8; ++k) avg[k] = 0.25f * (f0[k] + f1[k] + f2[k] + f3[k]);
}

__global__ void patchify2_kernel(const float* __restrict__ rgb_tchw, __nv_bfloat16* __restrict__ out_thwc, int frames,
                                 int full_h, int full_w, int y0, int x0, int ph, int pw) {
  const std::size_t total = std::size_t(frames) * ph * pw * k_patch_channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int out_c = int(idx % k_patch_channels);
  std::size_t rem = idx / k_patch_channels;
  const int w = int(rem % pw);
  rem /= pw;
  const int h = int(rem % ph);
  const int t = int(rem / ph);

  const int c = out_c >> 2;
  const int r = (out_c >> 1) & 1;
  const int q = out_c & 1;
  const int sy = y0 + h * 2 + q;
  const int sx = x0 + w * 2 + r;
  const std::size_t in_idx = ((std::size_t(t) * 3 + c) * full_h + sy) * full_w + sx;
  out_thwc[idx] = from_f32<__nv_bfloat16>(rgb_tchw[in_idx]);
}

__global__ void unpatchify2_kernel(const __nv_bfloat16* __restrict__ in_thwc, float* __restrict__ rgb_tchw,
                                   float* __restrict__ weight_acc, int frames, int full_h, int full_w, int tile_h,
                                   int tile_w, FeatherSpec feather, bool accumulate, bool clamp_output) {
  const std::size_t total = std::size_t(frames) * 3 * tile_h * tile_w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int dx = int(idx % tile_w);
  std::size_t rem = idx / tile_w;
  const int dy = int(rem % tile_h);
  rem /= tile_h;
  const int c = int(rem % 3);
  const int t = int(rem / 3);

  const int ph = tile_h >> 1;
  const int pw = tile_w >> 1;
  const int in_c = (c << 2) | ((dx & 1) << 1) | (dy & 1);
  const std::size_t src_idx = ((std::size_t(t) * ph + (dy >> 1)) * pw + (dx >> 1)) * k_patch_channels + in_c;
  float val = to_f32(in_thwc[src_idx]);
  if (clamp_output) val = fminf(fmaxf(val, -1.0f), 1.0f);

  const int oy = feather.y0 + dy;
  const int ox = feather.x0 + dx;
  const std::size_t dst_idx = ((std::size_t(t) * 3 + c) * full_h + oy) * full_w + ox;
  if (!accumulate) {
    rgb_tchw[dst_idx] = val;
  } else {
    const float w = ramp_weight(dy, tile_h, feather.ov_top, feather.ov_bottom) *
                    ramp_weight(dx, tile_w, feather.ov_left, feather.ov_right);
    rgb_tchw[dst_idx] += w * val;
    if (weight_acc != nullptr && t == 0 && c == 0) weight_acc[std::size_t(oy) * full_w + ox] += w;
  }
}

__global__ void normalize_feathered_kernel(float* __restrict__ data, const float* __restrict__ weight_acc, int planes,
                                           int hw) {
  const std::size_t total = std::size_t(planes) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float w = weight_acc[idx % hw];
  if (w > 0.0f) data[idx] /= w;
}

template <NormAct Act>
__device__ __forceinline__ float apply_norm_act(float v) {
  if constexpr (Act == NormAct::silu) return __fdiv_rn(v, 1.0f + expf(-v));
  if constexpr (Act == NormAct::relu) return fmaxf(v, 0.0f);
  return v;
}

template <bool HasGamma, NormAct Act>
__global__ void rms_norm_3d_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma,
                                   __nv_bfloat16* __restrict__ out, int rows, int cols, float scale_or_inv_cols,
                                   float eps) {
  const int lane = threadIdx.x & (k_warp_size - 1);
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * k_warps_per_block + warp;
  if (row >= rows) return;

  const __nv_bfloat16* row_in = x + std::size_t(row) * cols;
  __nv_bfloat16* row_out = out + std::size_t(row) * cols;

  float sum_sq = 0.0f;
  for (int c = lane; c < cols; c += k_warp_size) {
    const float v = to_f32(row_in[c]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum_sq = kernels::warp_reduce_sum(sum_sq);
  float inv = 0.0f;
  if constexpr (HasGamma) {
    (void)eps;
    inv = scale_or_inv_cols / fmaxf(sqrtf(sum_sq), k_rms_eps);
  } else {
    (void)gamma;
    inv = rsqrtf(sum_sq * scale_or_inv_cols + eps);
  }

  for (int c = lane; c < cols; c += k_warp_size) {
    float v = to_f32(row_in[c]) * inv;
    if constexpr (HasGamma) v *= gamma[c];
    row_out[c] = from_f32<__nv_bfloat16>(apply_norm_act<Act>(v));
  }
}

template <bool HasGamma, NormAct Act, int SubWarp, int MaxVecsPerLane>
__global__ void rms_norm_3d_vec8_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma,
                                        __nv_bfloat16* __restrict__ out, int rows, int cols_vec,
                                        float scale_or_inv_cols, float eps) {
  constexpr int k_rows_per_block = 128 / SubWarp;
  const int sub_lane = threadIdx.x & (SubWarp - 1);
  const int sub_id = threadIdx.x / SubWarp;
  const int row = int(blockIdx.x) * k_rows_per_block + sub_id;
  const bool valid = (row < rows);

  const uint4* row_in = valid ? (reinterpret_cast<const uint4*>(x) + std::size_t(row) * cols_vec) : nullptr;
  uint4* row_out = valid ? (reinterpret_cast<uint4*>(out) + std::size_t(row) * cols_vec) : nullptr;
  const float4* g4 = HasGamma ? reinterpret_cast<const float4*>(gamma) : nullptr;

  uint4 cached[MaxVecsPerLane];
  float sum_sq = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxVecsPerLane; ++it) {
    const int cv = sub_lane + it * SubWarp;
    if (valid && cv < cols_vec) {
      const uint4 raw = row_in[cv];
      cached[it] = raw;
      float fv[8];
      kernels::unpack_bf16x8(raw, fv);
#pragma unroll
      for (int k = 0; k < 8; ++k) sum_sq = fmaf(fv[k], fv[k], sum_sq);
    }
  }
#pragma unroll
  for (int mask = SubWarp >> 1; mask > 0; mask >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
  }
  if (!valid) return;
  float inv = 0.0f;
  if constexpr (HasGamma) {
    (void)eps;
    inv = scale_or_inv_cols / fmaxf(sqrtf(sum_sq), k_rms_eps);
  } else {
    (void)g4;
    inv = rsqrtf(sum_sq * scale_or_inv_cols + eps);
  }

#pragma unroll
  for (int it = 0; it < MaxVecsPerLane; ++it) {
    const int cv = sub_lane + it * SubWarp;
    if (cv < cols_vec) {
      float fv[8];
      kernels::unpack_bf16x8(cached[it], fv);
      if constexpr (HasGamma) {
        const float4 ga = g4[cv * 2];
        const float4 gb = g4[cv * 2 + 1];
        const float g[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) fv[k] = apply_norm_act<Act>(fv[k] * inv * g[k]);
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) fv[k] = apply_norm_act<Act>(fv[k] * inv);
      }
      row_out[cv] = kernels::pack_bf16x8(fv);
    }
  }
}

template <bool HasGamma, NormAct Act>
void launch_rms_norm_3d(const __nv_bfloat16* x, const float* gamma, __nv_bfloat16* out, int rows, int cols,
                        float scale_or_inv_cols, float eps, cudaStream_t stream) {
  const bool gamma_aligned = !HasGamma || is_aligned16(gamma);
  if ((cols % 8 == 0) && cols <= 768 && is_aligned16(x) && gamma_aligned && is_aligned16(out)) {
    const int cols_vec = cols / 8;
    if (cols_vec <= 8) {
      const unsigned grid = blocks_for(std::size_t(rows), 16);
      rms_norm_3d_vec8_kernel<HasGamma, Act, 8, 1>
          <<<grid, 128, 0, stream>>>(x, gamma, out, rows, cols_vec, scale_or_inv_cols, eps);
    } else if (cols_vec <= 16) {
      const unsigned grid = blocks_for(std::size_t(rows), 8);
      rms_norm_3d_vec8_kernel<HasGamma, Act, 16, 1>
          <<<grid, 128, 0, stream>>>(x, gamma, out, rows, cols_vec, scale_or_inv_cols, eps);
    } else if (cols_vec <= 32) {
      const unsigned grid = blocks_for(std::size_t(rows), 4);
      rms_norm_3d_vec8_kernel<HasGamma, Act, 32, 1>
          <<<grid, 128, 0, stream>>>(x, gamma, out, rows, cols_vec, scale_or_inv_cols, eps);
    } else {
      const unsigned grid = blocks_for(std::size_t(rows), 4);
      rms_norm_3d_vec8_kernel<HasGamma, Act, 32, 3>
          <<<grid, 128, 0, stream>>>(x, gamma, out, rows, cols_vec, scale_or_inv_cols, eps);
    }
    return;
  }
  const unsigned grid = blocks_for(std::size_t(rows), k_warps_per_block);
  const unsigned threads = k_warps_per_block * k_warp_size;
  rms_norm_3d_kernel<HasGamma, Act><<<grid, threads, 0, stream>>>(x, gamma, out, rows, cols, scale_or_inv_cols, eps);
}

__global__ void f32_bias_to_bf16_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                                        const __nv_bfloat16* residual, __nv_bfloat16* dst, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  float v = src[idx];
  if (bias != nullptr) v += bias[idx % cols];
  if (residual != nullptr) v += to_f32(residual[idx]);
  dst[idx] = from_f32<__nv_bfloat16>(v);
}

template <bool HasBias, bool HasRes>
__global__ void f32_bias_to_bf16_vec4_kernel(const float4* __restrict__ src, const float4* __restrict__ bias,
                                             const uint2* residual, uint2* dst, std::size_t total_vecs,
                                             FastDiv fd_cvec) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;

  float4 v = src[idx];
  if constexpr (HasBias) {
    std::uint32_t q = 0, cv = 0;
    fd_cvec.divmod(static_cast<std::uint32_t>(idx), q, cv);
    const float4 b = __ldg(&bias[cv]);
    v.x += b.x;
    v.y += b.y;
    v.z += b.z;
    v.w += b.w;
  }
  if constexpr (HasRes) {
    const uint2 rraw = residual[idx];
    v.x += kernels::bf16_lo_to_f32(rraw.x);
    v.y += kernels::bf16_hi_to_f32(rraw.x);
    v.z += kernels::bf16_lo_to_f32(rraw.y);
    v.w += kernels::bf16_hi_to_f32(rraw.y);
  }
  dst[idx] = make_uint2(kernels::pack_bf16x2(v.x, v.y), kernels::pack_bf16x2(v.z, v.w));
}

__global__ void f32_bias_interleave_t2_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                                              __nv_bfloat16* __restrict__ dst, int t_in, int hw, int channels) {
  const std::size_t total = std::size_t(t_in * 2) * hw * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int pix = int(rem % hw);
  const int t_out = int(rem / hw);

  const int ti = t_out >> 1;
  const int half = t_out & 1;
  const int src_c = half * channels + c;
  const std::size_t src_idx = (std::size_t(ti) * hw + pix) * (channels * 2) + src_c;
  float v = src[src_idx];
  if (bias != nullptr) v += bias[src_c];
  dst[idx] = from_f32<__nv_bfloat16>(v);
}

template <bool Accum>
__global__ void avg_down_3d_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int t_in,
                                   int h_in, int w_in, int in_c, int out_c, int factor_t, int factor_s, int pad_t,
                                   int t_out, int h_out, int w_out, int group_size) {
  const std::size_t total = std::size_t(t_out) * h_out * w_out * out_c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int co = int(idx % out_c);
  std::size_t rem = idx / out_c;
  const int wo = int(rem % w_out);
  rem /= w_out;
  const int ho = int(rem % h_out);
  const int to = int(rem / h_out);

  float sum = 0.0f;
  const int base = co * group_size;
  for (int g = 0; g < group_size; ++g) {
    int flat = base + g;
    const int dw = flat % factor_s;
    flat /= factor_s;
    const int dh = flat % factor_s;
    flat /= factor_s;
    const int dt = flat % factor_t;
    const int ci = flat / factor_t;

    const int ti = to * factor_t + dt - pad_t;
    if (ti >= 0 && ti < t_in) {
      const int hi = ho * factor_s + dh;
      const int wi = wo * factor_s + dw;
      const std::size_t src_idx = ((std::size_t(ti) * h_in + hi) * w_in + wi) * in_c + ci;
      sum += to_f32(x[src_idx]);
    }
  }
  float val = sum / float(group_size);
  if constexpr (Accum) val += to_f32(y[idx]);
  y[idx] = from_f32<__nv_bfloat16>(val);
}

template <bool Accum>
__global__ void avg_down_2x2_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int h_in, int w_in,
                                         int w_out, int c_vecs, FastDiv fd_c, FastDiv fd_h) {
  std::uint32_t to = 0, ho = 0;
  fd_h.divmod(std::uint32_t(blockIdx.y), to, ho);
  const std::uint32_t row_vecs = std::uint32_t(w_out) * std::uint32_t(c_vecs);
  const std::uint32_t pos = std::uint32_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= row_vecs) return;

  std::uint32_t wo = 0, cv = 0;
  fd_c.divmod(pos, wo, cv);
  const std::size_t base0 = ((std::size_t(to) * h_in + (ho * 2)) * w_in + (wo * 2)) * c_vecs + cv;
  float avg[8];
  load_avg2x2_bf16x8(x, base0, std::size_t(w_in) * c_vecs, std::size_t(c_vecs), avg);
  store_bf16x8_accum<Accum>(y, std::size_t(blockIdx.y) * row_vecs + pos, avg);
}

template <bool Accum, int FactorT>
__global__ void avg_down_double_c_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int t_in, int h_in,
                                              int w_in, int w_out, int in_c_vecs, int pad_t, FastDiv fd_c,
                                              FastDiv fd_h) {
  static_assert(FactorT == 1 || FactorT == 2);
  std::uint32_t to = 0, ho = 0;
  fd_h.divmod(std::uint32_t(blockIdx.y), to, ho);
  const std::uint32_t row_in_vecs = std::uint32_t(w_out) * std::uint32_t(in_c_vecs);
  const std::uint32_t pos = std::uint32_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= row_in_vecs) return;

  std::uint32_t wo = 0, cv = 0;
  fd_c.divmod(pos, wo, cv);

  float a_even[8];
  float a_odd[8];
  const std::size_t w_in_vecs = std::size_t(w_in) * in_c_vecs;
  if constexpr (FactorT == 2) {
    const int ti0 = int(to) * 2 - pad_t;
    auto load_frame = [&](int ti, float (&avg)[8]) {
      if (ti >= 0 && ti < t_in) {
        const std::size_t base0 = ((std::size_t(ti) * h_in + (ho * 2)) * w_in + (wo * 2)) * in_c_vecs + cv;
        load_avg2x2_bf16x8(x, base0, w_in_vecs, std::size_t(in_c_vecs), avg);
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) avg[k] = 0.0f;
      }
    };
    load_frame(ti0, a_even);
    load_frame(ti0 + 1, a_odd);
  } else {
    const std::size_t base0 = ((std::size_t(to) * h_in + (ho * 2)) * w_in + (wo * 2)) * in_c_vecs + cv;
    float f0[8], f1[8], f2[8], f3[8];
    kernels::unpack_bf16x8(__ldg(&x[base0]), f0);
    kernels::unpack_bf16x8(__ldg(&x[base0 + in_c_vecs]), f1);
    kernels::unpack_bf16x8(__ldg(&x[base0 + w_in_vecs]), f2);
    kernels::unpack_bf16x8(__ldg(&x[base0 + w_in_vecs + in_c_vecs]), f3);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      a_even[k] = 0.5f * (f0[k] + f1[k]);
      a_odd[k] = 0.5f * (f2[k] + f3[k]);
    }
  }

  const std::size_t dst_base = (std::size_t(blockIdx.y) * row_in_vecs + pos) * 2;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float out_f[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      out_f[2 * k] = a_even[half * 4 + k];
      out_f[2 * k + 1] = a_odd[half * 4 + k];
    }
    store_bf16x8_accum<Accum>(y, dst_base + half, out_f);
  }
}

template <bool Accum>
__global__ void dup_up_3d_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int h_in, int w_in,
                                 int in_c, int out_c, int factor_t, int factor_s, int t_start, int t_out, int h_out,
                                 int w_out, int repeats) {
  const std::size_t total = std::size_t(t_out) * h_out * w_out * out_c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int co = int(idx % out_c);
  std::size_t rem = idx / out_c;
  const int wo = int(rem % w_out);
  rem /= w_out;
  const int ho = int(rem % h_out);
  const int to = int(rem / h_out);

  const int t_full = to + t_start;
  const int ti = t_full / factor_t;
  const int dt = t_full - ti * factor_t;
  const int hi = ho / factor_s;
  const int dh = ho - hi * factor_s;
  const int wi = wo / factor_s;
  const int dw = wo - wi * factor_s;

  const int flat = ((co * factor_t + dt) * factor_s + dh) * factor_s + dw;
  const int ci = flat / repeats;
  const std::size_t src_idx = ((std::size_t(ti) * h_in + hi) * w_in + wi) * in_c + ci;
  float val = to_f32(x[src_idx]);
  if constexpr (Accum) val += to_f32(y[idx]);
  y[idx] = from_f32<__nv_bfloat16>(val);
}

template <bool Accum>
__global__ void dup_up_same_c_2x2_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int h_in, int w_in,
                                              int w_out, int c_vecs, int factor_t, int t_start, FastDiv fd_c,
                                              FastDiv fd_h) {
  std::uint32_t to = 0, ho = 0;
  fd_h.divmod(std::uint32_t(blockIdx.y), to, ho);
  const std::uint32_t row_vecs = std::uint32_t(w_out) * std::uint32_t(c_vecs);
  const std::uint32_t pos = std::uint32_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= row_vecs) return;

  std::uint32_t wo = 0, cv = 0;
  fd_c.divmod(pos, wo, cv);
  const int ti = (factor_t == 2) ? ((int(to) + t_start) >> 1) : int(to);
  const std::size_t src_idx = ((std::size_t(ti) * h_in + (ho >> 1)) * w_in + (wo >> 1)) * c_vecs + cv;
  const std::size_t dst_idx = std::size_t(blockIdx.y) * row_vecs + pos;
  const uint4 xv = __ldg(&x[src_idx]);
  if constexpr (!Accum) {
    y[dst_idx] = xv;
  } else {
    float fx[8];
    kernels::unpack_bf16x8(xv, fx);
    store_bf16x8_accum<true>(y, dst_idx, fx);
  }
}

template <bool Accum>
__global__ void dup_up_half_c_2x2_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int h_in, int w_in,
                                              int w_out, int out_c_vecs, FastDiv fd_c, FastDiv fd_h) {
  std::uint32_t to = 0, ho = 0;
  fd_h.divmod(std::uint32_t(blockIdx.y), to, ho);
  const std::uint32_t row_vecs = std::uint32_t(w_out) * std::uint32_t(out_c_vecs);
  const std::uint32_t pos = std::uint32_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= row_vecs) return;

  std::uint32_t wo = 0, cv = 0;
  fd_c.divmod(pos, wo, cv);
  const std::size_t in_base =
      (((std::size_t(to) * h_in + (ho >> 1)) * w_in + (wo >> 1)) * out_c_vecs + cv) * 2;
  float f0[8], f1[8];
  kernels::unpack_bf16x8(__ldg(&x[in_base]), f0);
  kernels::unpack_bf16x8(__ldg(&x[in_base + 1]), f1);
  const int dh = int(ho & 1u);
  float xv[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    xv[k] = dh ? f0[2 * k + 1] : f0[2 * k];
    xv[k + 4] = dh ? f1[2 * k + 1] : f1[2 * k];
  }
  store_bf16x8_accum<Accum>(y, std::size_t(blockIdx.y) * row_vecs + pos, xv);
}

__global__ void nearest_up_2d_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int frames,
                                     int h_in, int w_in, int channels) {
  const int h_out = h_in * 2;
  const int w_out = w_in * 2;
  const std::size_t total = std::size_t(frames) * h_out * w_out * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int ow = int(rem % w_out);
  rem /= w_out;
  const int oh = int(rem % h_out);
  const int t = int(rem / h_out);

  const std::size_t src_idx = ((std::size_t(t) * h_in + (oh >> 1)) * w_in + (ow >> 1)) * channels + c;
  y[idx] = x[src_idx];
}

__global__ void softmax_rows_to_bf16_kernel(const float* __restrict__ scores, __nv_bfloat16* __restrict__ probs,
                                            int rows, int cols, int cols_pad) {
  const int lane = threadIdx.x & (k_warp_size - 1);
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * k_warps_per_block + warp;
  if (row >= rows) return;

  const float* row_in = scores + std::size_t(row) * cols_pad;
  __nv_bfloat16* row_out = probs + std::size_t(row) * cols_pad;

  float mx = -INFINITY;
  for (int c = lane; c < cols; c += k_warp_size) mx = fmaxf(mx, row_in[c]);
  mx = kernels::warp_reduce_max(mx);

  float sum = 0.0f;
  for (int c = lane; c < cols; c += k_warp_size) sum += expf(row_in[c] - mx);
  sum = kernels::warp_reduce_sum(sum);
  const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

  for (int c = lane; c < cols_pad; c += k_warp_size) {
    const float p = (c < cols) ? (expf(row_in[c] - mx) * inv) : 0.0f;
    row_out[c] = from_f32<__nv_bfloat16>(p);
  }
}

__global__ void normalize_latent_kernel(const float* __restrict__ mu_hwc, const float* __restrict__ bias,
                                        const float* __restrict__ mean, const float* __restrict__ std_dev,
                                        float* __restrict__ latent_cthw, float* __restrict__ weight_acc, int t_idx,
                                        int lat_t, int full_h, int full_w, int tile_h, int tile_w, int z_dim,
                                        FeatherSpec feather, bool accumulate) {
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % z_dim);
  std::size_t rem = idx / z_dim;
  const int dx = int(rem % tile_w);
  const int dy = int(rem / tile_w);

  float v = mu_hwc[idx];
  if (bias != nullptr) v += bias[c];
  v = (v - mean[c]) / std_dev[c];

  const int oy = feather.y0 + dy;
  const int ox = feather.x0 + dx;
  const std::size_t dst_idx = ((std::size_t(c) * lat_t + t_idx) * full_h + oy) * full_w + ox;
  if (!accumulate) {
    latent_cthw[dst_idx] = v;
  } else {
    const float w = ramp_weight(dy, tile_h, feather.ov_top, feather.ov_bottom) *
                    ramp_weight(dx, tile_w, feather.ov_left, feather.ov_right);
    latent_cthw[dst_idx] += w * v;
    if (weight_acc != nullptr && c == 0) weight_acc[std::size_t(oy) * full_w + ox] += w;
  }
}

__global__ void denormalize_latent_kernel(const float* __restrict__ latent_cthw, const float* __restrict__ mean,
                                          const float* __restrict__ std_dev, __nv_bfloat16* __restrict__ dst_hwc,
                                          int t_idx, int lat_t, int full_h, int full_w, int y0, int x0, int tile_h,
                                          int tile_w, int z_dim) {
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % z_dim);
  std::size_t rem = idx / z_dim;
  const int dx = int(rem % tile_w);
  const int dy = int(rem / tile_w);

  const std::size_t src_idx = ((std::size_t(c) * lat_t + t_idx) * full_h + (y0 + dy)) * full_w + (x0 + dx);
  dst_hwc[idx] = from_f32<__nv_bfloat16>(latent_cthw[src_idx] * std_dev[c] + mean[c]);
}

}

void patchify2(const float* rgb_tchw, __nv_bfloat16* out_thwc, int frames, int full_h, int full_w, int y0, int x0,
               int tile_h, int tile_w, cudaStream_t stream) {
  TELA_CHECK(rgb_tchw != nullptr && out_thwc != nullptr, "patchify2: null pointer");
  TELA_CHECK(frames > 0 && tile_h > 0 && tile_w > 0 && (tile_h % 2 == 0) && (tile_w % 2 == 0),
           "patchify2: invalid tile dimensions");
  TELA_CHECK(y0 >= 0 && x0 >= 0 && y0 + tile_h <= full_h && x0 + tile_w <= full_w,
           "patchify2: tile crop out of bounds");
  const int ph = tile_h >> 1;
  const int pw = tile_w >> 1;
  const std::size_t total = std::size_t(frames) * ph * pw * k_patch_channels;
  patchify2_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      rgb_tchw, out_thwc, frames, full_h, full_w, y0, x0, ph, pw);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify2(const __nv_bfloat16* in_thwc, float* rgb_tchw, float* weight_acc, int frames, int full_h, int full_w,
                 int tile_h, int tile_w, const FeatherSpec& feather, bool accumulate, bool clamp_output,
                 cudaStream_t stream) {
  TELA_CHECK(in_thwc != nullptr && rgb_tchw != nullptr, "unpatchify2: null pointer");
  TELA_CHECK(frames > 0 && tile_h > 0 && tile_w > 0 && (tile_h % 2 == 0) && (tile_w % 2 == 0),
           "unpatchify2: invalid tile dimensions");
  TELA_CHECK(feather.y0 >= 0 && feather.x0 >= 0 && feather.y0 + tile_h <= full_h && feather.x0 + tile_w <= full_w,
           "unpatchify2: tile out of bounds");
  const std::size_t total = std::size_t(frames) * 3 * tile_h * tile_w;
  unpatchify2_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      in_thwc, rgb_tchw, weight_acc, frames, full_h, full_w, tile_h, tile_w, feather, accumulate, clamp_output);
  CUDA_CHECK(cudaGetLastError());
}

void normalize_feathered(float* data, const float* weight_acc, int dim0, int dim1, int height, int width,
                         cudaStream_t stream) {
  TELA_CHECK(data != nullptr && weight_acc != nullptr, "normalize_feathered: null pointer");
  TELA_CHECK(dim0 > 0 && dim1 > 0 && height > 0 && width > 0, "normalize_feathered: invalid dimensions");
  const int planes = dim0 * dim1;
  const int hw = height * width;
  const std::size_t total = std::size_t(planes) * hw;
  normalize_feathered_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      data, weight_acc, planes, hw);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_3d(const __nv_bfloat16* x, const float* gamma, __nv_bfloat16* out, int rows, int cols, bool apply_silu,
                 cudaStream_t stream) {
  TELA_CHECK(x != nullptr && gamma != nullptr && out != nullptr, "rms_norm_3d: null pointer");
  TELA_CHECK(rows > 0 && cols > 0, "rms_norm_3d: invalid dimensions");
  const std::size_t x_bytes = std::size_t(rows) * cols * sizeof(__nv_bfloat16);
  const std::size_t g_bytes = std::size_t(cols) * sizeof(float);
  TELA_CHECK(!overlaps(out, x_bytes, x, x_bytes) && !overlaps(out, x_bytes, gamma, g_bytes),
           "rms_norm_3d: out overlaps x or gamma");
  const float scale = std::sqrt(float(cols));
  if (apply_silu) launch_rms_norm_3d<true, NormAct::silu>(x, gamma, out, rows, cols, scale, 0.0f, stream);
  else launch_rms_norm_3d<true, NormAct::none>(x, gamma, out, rows, cols, scale, 0.0f, stream);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_no_affine_3d(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols, float eps, NormAct act,
                           cudaStream_t stream) {
  TELA_CHECK(x != nullptr && out != nullptr, "rms_norm_no_affine_3d: null pointer");
  TELA_CHECK(rows > 0 && cols > 0 && eps > 0.0f && std::isfinite(eps), "rms_norm_no_affine_3d: invalid dimensions");
  const std::size_t x_bytes = std::size_t(rows) * cols * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(out, x_bytes, x, x_bytes), "rms_norm_no_affine_3d: out overlaps x");
  const float inv_cols = 1.0f / float(cols);
  switch (act) {
    case NormAct::none:
      launch_rms_norm_3d<false, NormAct::none>(x, nullptr, out, rows, cols, inv_cols, eps, stream);
      break;
    case NormAct::silu:
      launch_rms_norm_3d<false, NormAct::silu>(x, nullptr, out, rows, cols, inv_cols, eps, stream);
      break;
    case NormAct::relu:
      launch_rms_norm_3d<false, NormAct::relu>(x, nullptr, out, rows, cols, inv_cols, eps, stream);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

void f32_bias_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst, int rows,
                      int cols, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && dst != nullptr && rows > 0 && cols > 0, "f32_bias_to_bf16: invalid args");
  const std::size_t total = std::size_t(rows) * cols;
  if ((cols % 4 == 0) && is_aligned16(src) && is_aligned8(dst) && (bias == nullptr || is_aligned16(bias)) &&
      (residual == nullptr || is_aligned8(residual)) && (total / 4) <= 0x7fffffffu) {
    const std::size_t total_vecs = total / 4;
    const FastDiv fd_cvec = FastDiv::make(std::uint32_t(cols / 4));
    kernels::dispatch_bool(bias != nullptr, [&](auto b_tag) {
      kernels::dispatch_bool(residual != nullptr, [&](auto r_tag) {
        f32_bias_to_bf16_vec4_kernel<decltype(b_tag)::value, decltype(r_tag)::value>
            <<<blocks_for(total_vecs, k_block_threads), k_block_threads, 0, stream>>>(
                reinterpret_cast<const float4*>(src), reinterpret_cast<const float4*>(bias),
                reinterpret_cast<const uint2*>(residual), reinterpret_cast<uint2*>(dst), total_vecs, fd_cvec);
      });
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  f32_bias_to_bf16_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      src, bias, residual, dst, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void f32_bias_interleave_t2(const float* src, const float* bias, __nv_bfloat16* dst, int t_in, int hw, int channels,
                            cudaStream_t stream) {
  TELA_CHECK(src != nullptr && dst != nullptr && t_in > 0 && hw > 0 && channels > 0,
           "f32_bias_interleave_t2: invalid args");
  const std::size_t total = std::size_t(t_in * 2) * hw * channels;
  f32_bias_interleave_t2_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      src, bias, dst, t_in, hw, channels);
  CUDA_CHECK(cudaGetLastError());
}

void avg_down_3d(const __nv_bfloat16* x, __nv_bfloat16* y, int t_in, int h_in, int w_in, int in_c, int out_c,
                 int factor_t, int factor_s, bool accumulate, cudaStream_t stream) {
  TELA_CHECK(x != nullptr && y != nullptr, "avg_down_3d: null pointer");
  TELA_CHECK(t_in > 0 && h_in > 0 && w_in > 0 && in_c > 0 && out_c > 0 && factor_t > 0 && factor_s > 0,
           "avg_down_3d: invalid dimensions");
  TELA_CHECK(h_in % factor_s == 0 && w_in % factor_s == 0, "avg_down_3d: spatial dims not divisible by factor_s");
  const int factor = factor_t * factor_s * factor_s;
  TELA_CHECK((in_c * factor) % out_c == 0, "avg_down_3d: channels not divisible");
  const int group_size = (in_c * factor) / out_c;
  const int pad_t = (factor_t - (t_in % factor_t)) % factor_t;
  const int t_out = (t_in + pad_t) / factor_t;
  const int h_out = h_in / factor_s;
  const int w_out = w_in / factor_s;
  const std::size_t in_bytes = std::size_t(t_in) * h_in * w_in * in_c * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(t_out) * h_out * w_out * out_c * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(y, out_bytes, x, in_bytes), "avg_down_3d: y overlaps x");
  const std::size_t gy_rows = std::size_t(t_out) * std::size_t(h_out);
  if (factor_t == 1 && factor_s == 2 && in_c == out_c && (out_c % 8 == 0) && is_aligned16(x) && is_aligned16(y) &&
      gy_rows <= 65535u) {
    const int c_vecs = out_c / 8;
    const std::size_t row_vecs = std::size_t(w_out) * c_vecs;
    if (row_vecs <= 0x7fffffffu) {
      const dim3 grid(blocks_for(row_vecs, k_block_threads), unsigned(gy_rows));
      kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
        avg_down_2x2_vec8_kernel<decltype(accum_tag)::value><<<grid, k_block_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), h_in, w_in, w_out, c_vecs,
            FastDiv::make(std::uint32_t(c_vecs)), FastDiv::make(std::uint32_t(h_out)));
      });
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  if ((factor_t == 1 || factor_t == 2) && factor_s == 2 && out_c == 2 * in_c && (in_c % 8 == 0) && is_aligned16(x) &&
      is_aligned16(y) && gy_rows <= 65535u) {
    const int in_c_vecs = in_c / 8;
    const std::size_t row_in_vecs = std::size_t(w_out) * in_c_vecs;
    if (row_in_vecs <= 0x7fffffffu) {
      const dim3 grid(blocks_for(row_in_vecs, k_block_threads), unsigned(gy_rows));
      kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
        kernels::dispatch_bool(factor_t == 2, [&](auto ft2_tag) {
          constexpr int k_ft = decltype(ft2_tag)::value ? 2 : 1;
          avg_down_double_c_vec8_kernel<decltype(accum_tag)::value, k_ft><<<grid, k_block_threads, 0, stream>>>(
              reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), t_in, h_in, w_in, w_out, in_c_vecs, pad_t,
              FastDiv::make(std::uint32_t(in_c_vecs)), FastDiv::make(std::uint32_t(h_out)));
        });
      });
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  const std::size_t total = std::size_t(t_out) * h_out * w_out * out_c;
  kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
    avg_down_3d_kernel<decltype(accum_tag)::value><<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
        x, y, t_in, h_in, w_in, in_c, out_c, factor_t, factor_s, pad_t, t_out, h_out, w_out, group_size);
  });
  CUDA_CHECK(cudaGetLastError());
}

void dup_up_3d(const __nv_bfloat16* x, __nv_bfloat16* y, int t_in, int h_in, int w_in, int in_c, int out_c,
               int factor_t, int factor_s, bool first_chunk, bool accumulate, cudaStream_t stream) {
  TELA_CHECK(x != nullptr && y != nullptr, "dup_up_3d: null pointer");
  TELA_CHECK(t_in > 0 && h_in > 0 && w_in > 0 && in_c > 0 && out_c > 0 && factor_t > 0 && factor_s > 0,
           "dup_up_3d: invalid dimensions");
  const int factor = factor_t * factor_s * factor_s;
  TELA_CHECK((out_c * factor) % in_c == 0, "dup_up_3d: channels not divisible");
  const int repeats = (out_c * factor) / in_c;
  const int t_start = first_chunk ? (factor_t - 1) : 0;
  const int t_out = t_in * factor_t - t_start;
  const int h_out = h_in * factor_s;
  const int w_out = w_in * factor_s;
  const std::size_t in_bytes = std::size_t(t_in) * h_in * w_in * in_c * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(t_out) * h_out * w_out * out_c * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(y, out_bytes, x, in_bytes), "dup_up_3d: y overlaps x");
  const std::size_t gy_rows = std::size_t(t_out) * std::size_t(h_out);
  if (in_c == out_c && factor_s == 2 && (factor_t == 1 || factor_t == 2) && (out_c % 8 == 0) && is_aligned16(x) &&
      is_aligned16(y) && gy_rows <= 65535u) {
    const int c_vecs = out_c / 8;
    const std::size_t row_vecs = std::size_t(w_out) * c_vecs;
    if (row_vecs <= 0x7fffffffu) {
      const dim3 grid(blocks_for(row_vecs, k_block_threads), unsigned(gy_rows));
      kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
        dup_up_same_c_2x2_vec8_kernel<decltype(accum_tag)::value><<<grid, k_block_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), h_in, w_in, w_out, c_vecs, factor_t, t_start,
            FastDiv::make(std::uint32_t(c_vecs)), FastDiv::make(std::uint32_t(h_out)));
      });
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  if (in_c == 2 * out_c && factor_t == 1 && factor_s == 2 && (out_c % 8 == 0) && is_aligned16(x) && is_aligned16(y) &&
      gy_rows <= 65535u) {
    const int out_c_vecs = out_c / 8;
    const std::size_t row_vecs = std::size_t(w_out) * out_c_vecs;
    if (row_vecs <= 0x7fffffffu) {
      const dim3 grid(blocks_for(row_vecs, k_block_threads), unsigned(gy_rows));
      kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
        dup_up_half_c_2x2_vec8_kernel<decltype(accum_tag)::value><<<grid, k_block_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), h_in, w_in, w_out, out_c_vecs,
            FastDiv::make(std::uint32_t(out_c_vecs)), FastDiv::make(std::uint32_t(h_out)));
      });
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  const std::size_t total = std::size_t(t_out) * h_out * w_out * out_c;
  kernels::dispatch_bool(accumulate, [&](auto accum_tag) {
    dup_up_3d_kernel<decltype(accum_tag)::value><<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
        x, y, h_in, w_in, in_c, out_c, factor_t, factor_s, t_start, t_out, h_out, w_out, repeats);
  });
  CUDA_CHECK(cudaGetLastError());
}

void nearest_up_2d(const __nv_bfloat16* x, __nv_bfloat16* y, int frames, int h_in, int w_in, int channels,
                   cudaStream_t stream) {
  TELA_CHECK(x != nullptr && y != nullptr && frames > 0 && h_in > 0 && w_in > 0 && channels > 0,
           "nearest_up_2d: invalid args");
  const std::size_t in_bytes = std::size_t(frames) * h_in * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t total = std::size_t(frames) * (h_in * 2) * (w_in * 2) * channels;
  TELA_CHECK(!overlaps(y, total * sizeof(__nv_bfloat16), x, in_bytes), "nearest_up_2d: y overlaps x");
  nearest_up_2d_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      x, y, frames, h_in, w_in, channels);
  CUDA_CHECK(cudaGetLastError());
}

void softmax_rows_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, int cols_pad,
                          cudaStream_t stream) {
  TELA_CHECK(scores != nullptr && probs != nullptr && rows > 0 && cols > 0 && cols_pad >= cols,
           "softmax_rows_to_bf16: invalid args");
  const unsigned grid = blocks_for(std::size_t(rows), k_warps_per_block);
  const unsigned threads = k_warps_per_block * k_warp_size;
  softmax_rows_to_bf16_kernel<<<grid, threads, 0, stream>>>(scores, probs, rows, cols, cols_pad);
  CUDA_CHECK(cudaGetLastError());
}

void normalize_latent(const float* mu_hwc, const float* bias, const float* mean, const float* std_dev,
                      float* latent_cthw, float* weight_acc, int t_idx, int lat_t, int full_h, int full_w, int tile_h,
                      int tile_w, int z_dim, const FeatherSpec& feather, bool accumulate, cudaStream_t stream) {
  TELA_CHECK(mu_hwc != nullptr && mean != nullptr && std_dev != nullptr && latent_cthw != nullptr,
           "normalize_latent: null pointer");
  TELA_CHECK(t_idx >= 0 && t_idx < lat_t && tile_h > 0 && tile_w > 0 && z_dim > 0,
           "normalize_latent: invalid dimensions");
  TELA_CHECK(feather.y0 >= 0 && feather.x0 >= 0 && feather.y0 + tile_h <= full_h && feather.x0 + tile_w <= full_w,
           "normalize_latent: tile out of bounds");
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  normalize_latent_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      mu_hwc, bias, mean, std_dev, latent_cthw, weight_acc, t_idx, lat_t, full_h, full_w, tile_h, tile_w, z_dim,
      feather, accumulate);
  CUDA_CHECK(cudaGetLastError());
}

void denormalize_latent(const float* latent_cthw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc,
                        int t_idx, int lat_t, int full_h, int full_w, int y0, int x0, int tile_h, int tile_w, int z_dim,
                        cudaStream_t stream) {
  TELA_CHECK(latent_cthw != nullptr && mean != nullptr && std_dev != nullptr && dst_hwc != nullptr,
           "denormalize_latent: null pointer");
  TELA_CHECK(t_idx >= 0 && t_idx < lat_t && tile_h > 0 && tile_w > 0 && z_dim > 0,
           "denormalize_latent: invalid dimensions");
  TELA_CHECK(y0 >= 0 && x0 >= 0 && y0 + tile_h <= full_h && x0 + tile_w <= full_w,
           "denormalize_latent: tile out of bounds");
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  denormalize_latent_kernel<<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
      latent_cthw, mean, std_dev, dst_hwc, t_idx, lat_t, full_h, full_w, y0, x0, tile_h, tile_w, z_dim);
  CUDA_CHECK(cudaGetLastError());
}

}
