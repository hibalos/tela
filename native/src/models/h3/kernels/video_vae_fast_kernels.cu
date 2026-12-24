#include "models/h3/kernels/video_vae_fast_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "models/h3/kernels/video_vae_common.cuh"
#include "models/h3/video_vae_config.h"

#include <cmath>
#include <cstddef>

namespace tela::vae {
namespace {

constexpr int k_threads = 256;

__global__ void __launch_bounds__(k_threads)
fast_build_rope_kernel(int H, int W, int block, int window, int s, int st, int S,
                       const int* __restrict__ blk_starts, int nb, float2* __restrict__ rope) {
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = blk_starts[nb];
  if (row >= total) return;

  int lo = 0, hi = nb - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (blk_starts[mid] <= row) lo = mid;
    else hi = mid - 1;
  }
  const int b = lo;
  const int r0 = blk_starts[b];
  const int r1 = blk_starts[b + 1];
  const int n_tok = (r1 - r0) - S;
  const int local = row - r0;
  float2* out = rope + std::size_t(row) * k_dec_rope_pairs;
  if (local >= n_tok) {
#pragma unroll
    for (int j = 0; j < k_dec_rope_pairs; ++j) out[j] = float2{1.f, 0.f};
    return;
  }
  const int hw = H * W;
  const int t = b * block + (local / hw);
  const int rem = local % hw;
  const int y = rem / W;
  const int x = rem % W;
  const float coords[3] = {
      2.f * ((float((t + st) % block) + 0.5f) / float(block)) - 1.f,
      2.f * ((float((y + s) % window) + 0.5f) / float(window)) - 1.f,
      2.f * ((float((x + s) % window) + 0.5f) / float(window)) - 1.f,
  };
  constexpr float two_pi = 6.2831853071795864769f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float inv_f = powf(k_dec_rope_theta, -float(k) * 0.125f);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      float si, co;
      sincosf(two_pi * coords[a] * inv_f, &si, &co);
      out[a * 8 + k] = float2{co, si};
    }
  }
}

__global__ void __launch_bounds__(256)
fast_embed_block_kernel(const float* __restrict__ z_cthw, int T_total, int t0, int n_t, int H, int W,
                        const float* __restrict__ lat_mean, const float* __restrict__ lat_std,
                        const float* __restrict__ post_q_w, const float* __restrict__ post_q_b,
                        const float* __restrict__ x_emb_w, const float* __restrict__ x_emb_b,
                        const __nv_bfloat16* __restrict__ reg_tokens, int S,
                        __nv_bfloat16* __restrict__ x_out) {
  const int hw = H * W;
  const int n_tok = n_t * hw;
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float tok24[k_latent_channels];
  if (row < n_tok && tid < k_latent_channels) {
    const int lt = row / hw;
    const int p = row - lt * hw;
    const int t = t0 + lt;
    float acc = post_q_b[tid];
    const float* wrow = post_q_w + tid * k_latent_channels;
#pragma unroll
    for (int c = 0; c < k_latent_channels; ++c) {
      const float z_raw = z_cthw[(std::size_t(c) * T_total + t) * hw + p];
      const float z_den = fmaf(z_raw, lat_std[c], lat_mean[c]);
      acc = fmaf(z_den, wrow[c], acc);
    }
    tok24[tid] = __bfloat162float(__float2bfloat16_rn(acc));
  }
  __syncthreads();

  __nv_bfloat16* dst = x_out + std::size_t(row) * k_dec_dim;
  if (row < n_tok) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      float acc = x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c)
        acc = fmaf(tok24[c], x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      dst[ch] = __float2bfloat16_rn(acc);
    }
  } else if (row < n_tok + S - 1) {
    const __nv_bfloat16* rt = reg_tokens + std::size_t(row - n_tok) * k_dec_dim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      dst[ch] = rt[ch];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      dst[ch] = __float2bfloat16_rn(0.f);
    }
  }
}

__global__ void __launch_bounds__(k_threads)
fast_gather_rows_vec8_kernel(const uint4* __restrict__ src, const int* __restrict__ idx,
                             int count, int cols8, uint4* __restrict__ dst) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(count) * cols8;
  if (tid >= total) return;
  const int r = int(tid / cols8);
  const int c = int(tid - std::size_t(r) * cols8);
  const int sr = idx[r];
  dst[tid] = src[std::size_t(sr) * cols8 + c];
}

__global__ void __launch_bounds__(k_threads)
fast_scatter_rows_vec8_kernel(const uint4* __restrict__ src, const int* __restrict__ idx,
                              int count, int cols8, uint4* __restrict__ dst) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(count) * cols8;
  if (tid >= total) return;
  const int r = int(tid / cols8);
  const int c = int(tid - std::size_t(r) * cols8);
  const int dr = idx[r];
  dst[std::size_t(dr) * cols8 + c] = src[tid];
}

__global__ void __launch_bounds__(k_threads)
fast_pack_prefix_kv_kernel(const __nv_bfloat16* __restrict__ ring_qkv,
                           const int* __restrict__ gslot_idx, int prefix_rows, int heads,
                           int head_dim, __nv_bfloat16* __restrict__ prefix_kv) {
  const int d8 = head_dim / 8;
  const std::size_t total = std::size_t(2) * heads * prefix_rows * d8;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int c8 = int(tid % d8);
  const std::size_t tmp0 = tid / d8;
  const int p = int(tmp0 % prefix_rows);
  const std::size_t tmp1 = tmp0 / prefix_rows;
  const int h = int(tmp1 % heads);
  const int kv = int(tmp1 / heads);

  const int src_row = gslot_idx[p];
  const std::size_t src_off =
      (std::size_t(src_row) * heads * 3 + std::size_t(h) * 3 + (1 + kv)) * head_dim + c8 * 8;
  reinterpret_cast<uint4*>(prefix_kv)[tid] = *reinterpret_cast<const uint4*>(ring_qkv + src_off);
}

__global__ void __launch_bounds__(k_threads)
fast_add_scaled_bf16_vec2_kernel(__nv_bfloat162* __restrict__ x,
                                 const __nv_bfloat162* __restrict__ y,
                                 const float2* __restrict__ scale, int rows, int dim2) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim2;
  if (tid >= total) return;
  const int d2 = int(tid % dim2);
  const float2 xv = __bfloat1622float2(x[tid]);
  const float2 yv = __bfloat1622float2(y[tid]);
  const float2 sv = scale[d2];
  x[tid] = __floats2bfloat162_rn(fmaf(yv.x, sv.x, xv.x), fmaf(yv.y, sv.y, xv.y));
}

__global__ void __launch_bounds__(128)
fast_rms_norm_quant_int8_kernel(int rows, const __nv_bfloat16* __restrict__ x,
                                const float* __restrict__ norm_w, std::int8_t* __restrict__ q_codes,
                                float* __restrict__ q_scale) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const __nv_bfloat16* row_ptr = x + std::size_t(row) * k_dec_dim + tid * 16;
  const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(row_ptr);
  float v[16], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = __bfloat1622float2(p2[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
    ss = fmaf(f.x, f.x, ss);
    ss = fmaf(f.y, f.y, ss);
  }
  rms_norm_convrot_quant_int8(v, ss, row, norm_w, q_codes, q_scale);
}

__global__ void __launch_bounds__(k_threads)
anchor_logits_kernel(const __nv_bfloat16* __restrict__ kk, const float* __restrict__ query,
                     int t_chunk, int hw, int heads, int head_dim,
                     float* __restrict__ logits_out) {
  const std::size_t total = std::size_t(t_chunk) * hw * heads;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int h = int(tid % heads);
  const __nv_bfloat16* kptr = kk + tid * head_dim;
  const float* qptr = query + h * head_dim;
  float acc = 0.f;
  for (int d = 0; d < head_dim; ++d) acc = fmaf(__bfloat162float(kptr[d]), qptr[d], acc);
  logits_out[tid] = acc * rsqrtf(float(head_dim));
}

__global__ void __launch_bounds__(k_threads)
anchor_softmax_t_kernel(float* __restrict__ logits, int T, int hw, int heads) {
  const int stride = hw * heads;
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= stride) return;
  float mx = -3e38f;
  for (int t = 0; t < T; ++t) mx = fmaxf(mx, logits[std::size_t(t) * stride + idx]);
  float sum = 0.f;
  for (int t = 0; t < T; ++t) {
    const float ex = expf(logits[std::size_t(t) * stride + idx] - mx);
    logits[std::size_t(t) * stride + idx] = ex;
    sum += ex;
  }
  const float inv = 1.f / sum;
  for (int t = 0; t < T; ++t) logits[std::size_t(t) * stride + idx] *= inv;
}

__global__ void __launch_bounds__(k_threads)
anchor_accum_kernel(const __nv_bfloat16* __restrict__ e, const float* __restrict__ w, int t_chunk,
                    int hw, int dim, int heads, bool first_chunk, float* __restrict__ s1,
                    float* __restrict__ s2, float* __restrict__ pool) {
  const std::size_t total = std::size_t(hw) * dim;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int p = int(tid / dim);
  const int d = int(tid - std::size_t(p) * dim);
  const int h = d / (dim / heads);
  float a1 = first_chunk ? 0.f : s1[tid];
  float a2 = first_chunk ? 0.f : s2[tid];
  float ap = first_chunk ? 0.f : pool[tid];
  const std::size_t hw_dim = std::size_t(hw) * dim;
  const std::size_t hw_heads = std::size_t(hw) * heads;
  for (int t = 0; t < t_chunk; ++t) {
    const float ev = __bfloat162float(e[std::size_t(t) * hw_dim + tid]);
    const float wv = w[std::size_t(t) * hw_heads + std::size_t(p) * heads + h];
    a1 += ev;
    a2 = fmaf(ev, ev, a2);
    ap = fmaf(wv, ev, ap);
  }
  s1[tid] = a1;
  s2[tid] = a2;
  pool[tid] = ap;
}

__global__ void __launch_bounds__(k_threads)
anchor_finalize_feat_kernel(const float* __restrict__ s1, const float* __restrict__ s2,
                            const float* __restrict__ pool, int T, int hw, int dim,
                            __nv_bfloat16* __restrict__ feat_out) {
  const std::size_t total = std::size_t(hw) * dim;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int p = int(tid / dim);
  const int d = int(tid - std::size_t(p) * dim);
  const float inv_t = 1.f / float(T);
  const float mean = s1[tid] * inv_t;
  const float rms = sqrtf(fmaxf(s2[tid] * inv_t - mean * mean, 0.f) + 1e-6f);
  const std::size_t base = std::size_t(p) * (3 * dim);
  feat_out[base + d] = __float2bfloat16_rn(mean);
  feat_out[base + dim + d] = __float2bfloat16_rn(rms);
  feat_out[base + 2 * dim + d] = __float2bfloat16_rn(pool[tid]);
}

__global__ void __launch_bounds__(k_threads)
tap_cat_bf16_kernel(const __nv_bfloat16* __restrict__ h,
                    const __nv_bfloat16* __restrict__ anchor_hw, int n_t, int hw, int dim, int ch,
                    __nv_bfloat16* __restrict__ cat_out) {
  const int out_dim = dim + ch;
  const std::size_t total = std::size_t(n_t) * hw * out_dim;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int r = int(tid / out_dim);
  const int c = int(tid - std::size_t(r) * out_dim);
  if (c < dim) {
    cat_out[tid] = h[std::size_t(r) * dim + c];
  } else {
    const int p = r % hw;
    cat_out[tid] = anchor_hw[std::size_t(p) * ch + (c - dim)];
  }
}

__global__ void __launch_bounds__(k_threads)
tap_gate_mul_inplace_bf16_kernel(__nv_bfloat16* __restrict__ gate_io,
                                 const __nv_bfloat16* __restrict__ anchor_hw, int n_t, int hw,
                                 int ch) {
  const std::size_t total = std::size_t(n_t) * hw * ch;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int r = int(tid / ch);
  const int c = int(tid - std::size_t(r) * ch);
  const int p = r % hw;
  const float g = 1.f / (1.f + expf(-__bfloat162float(gate_io[tid])));
  const float a = __bfloat162float(anchor_hw[std::size_t(p) * ch + c]);
  gate_io[tid] = __float2bfloat16_rn(g * a);
}

__global__ void __launch_bounds__(k_threads)
im2col_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x, int N, int H, int W, int C, int dil,
                        __nv_bfloat16* __restrict__ col) {
  const int K = C * 9;
  const std::size_t total = std::size_t(N) * H * W * K;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int k = int(tid % K);
  const std::size_t row = tid / K;
  const int ci = k / 9;
  const int k9 = k - ci * 9;
  const int kh = k9 / 3;
  const int kw = k9 - kh * 3;
  const int wx = int(row % W);
  const std::size_t tmp = row / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);
  const int iy = wy + (kh - 1) * dil;
  const int ix = wx + (kw - 1) * dil;
  if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
    col[tid] = x[((std::size_t(n) * H + iy) * W + ix) * C + ci];
  } else {
    col[tid] = __float2bfloat16_rn(0.f);
  }
}

__global__ void __launch_bounds__(k_threads)
conv1x1_direct_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w_oi,
                                const __nv_bfloat16* __restrict__ bias, int rows, int C_in,
                                int C_out, __nv_bfloat16* __restrict__ y) {
  const std::size_t total = std::size_t(rows) * C_out;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int co = int(tid % C_out);
  const std::size_t row = tid / C_out;
  float acc = bias ? __bfloat162float(bias[co]) : 0.f;
  const __nv_bfloat16* x_row = x + row * C_in;
  const __nv_bfloat16* w_row = w_oi + std::size_t(co) * C_in;
  for (int ci = 0; ci < C_in; ++ci)
    acc = fmaf(__bfloat162float(x_row[ci]), __bfloat162float(w_row[ci]), acc);
  y[tid] = __float2bfloat16_rn(acc);
}

__global__ void __launch_bounds__(k_threads)
conv2d_3x3_direct_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w_oihw,
                                   const __nv_bfloat16* __restrict__ bias, int N, int H, int W,
                                   int C_in, int C_out, __nv_bfloat16* __restrict__ y) {
  const std::size_t total = std::size_t(N) * H * W * C_out;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int co = int(tid % C_out);
  const std::size_t row = tid / C_out;
  const int wx = int(row % W);
  const std::size_t tmp = row / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);

  float acc = bias ? __bfloat162float(bias[co]) : 0.f;
  const __nv_bfloat16* w_co = w_oihw + std::size_t(co) * C_in * 9;
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = wy + kh - 1;
    if (iy < 0 || iy >= H) continue;
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = wx + kw - 1;
      if (ix < 0 || ix >= W) continue;
      const __nv_bfloat16* x_pix = x + ((std::size_t(n) * H + iy) * W + ix) * C_in;
      const int k9 = kh * 3 + kw;
      for (int ci = 0; ci < C_in; ++ci)
        acc = fmaf(__bfloat162float(x_pix[ci]), __bfloat162float(w_co[ci * 9 + k9]), acc);
    }
  }
  y[tid] = __float2bfloat16_rn(acc);
}

__global__ void __launch_bounds__(k_threads)
dw_conv2d_3x3_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w_c133,
                               const __nv_bfloat16* __restrict__ bias, int N, int H, int W, int C,
                               __nv_bfloat16* __restrict__ y) {
  const std::size_t total = std::size_t(N) * H * W * C;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int c = int(tid % C);
  const std::size_t row = tid / C;
  const int wx = int(row % W);
  const std::size_t tmp = row / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);

  float acc = bias ? __bfloat162float(bias[c]) : 0.f;
  const __nv_bfloat16* wc = w_c133 + std::size_t(c) * 9;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = wy + kh - 1;
    if (iy < 0 || iy >= H) continue;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = wx + kw - 1;
      if (ix < 0 || ix >= W) continue;
      const __nv_bfloat16 xv = x[((std::size_t(n) * H + iy) * W + ix) * C + c];
      acc = fmaf(__bfloat162float(xv), __bfloat162float(wc[kh * 3 + kw]), acc);
    }
  }
  y[tid] = __float2bfloat16_rn(acc);
}

__device__ __forceinline__ __nv_bfloat16 xp_elem(const __nv_bfloat16* prev2, const __nv_bfloat16* x,
                                                 int idx, std::size_t frame_elems,
                                                 std::size_t off) {
  if (idx < 2) return prev2 ? prev2[std::size_t(idx) * frame_elems + off] : x[off];
  return x[std::size_t(idx - 2) * frame_elems + off];
}

__global__ void __launch_bounds__(k_threads)
temporal_concat_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ prev2,
                                 const __nv_bfloat16* __restrict__ x, int F, int hw, int C,
                                 __nv_bfloat16* __restrict__ out3,
                                 __nv_bfloat16* __restrict__ next_prev2) {
  const std::size_t frame_elems = std::size_t(hw) * C;
  const std::size_t total = std::size_t(F) * frame_elems;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < total) {
    const int f = int(tid / frame_elems);
    const std::size_t off = tid - std::size_t(f) * frame_elems;
    const int p = int(off / C);
    const int c = int(off - std::size_t(p) * C);
    const std::size_t dst_base = (std::size_t(f) * hw + p) * (3 * C);
    out3[dst_base + c] = xp_elem(prev2, x, f, frame_elems, off);
    out3[dst_base + C + c] = xp_elem(prev2, x, f + 1, frame_elems, off);
    out3[dst_base + 2 * C + c] = xp_elem(prev2, x, f + 2, frame_elems, off);
  }
  if (next_prev2 && tid < frame_elems) {
    next_prev2[tid] = xp_elem(prev2, x, F, frame_elems, tid);
    next_prev2[frame_elems + tid] = xp_elem(prev2, x, F + 1, frame_elems, tid);
  }
}

__global__ void __launch_bounds__(k_threads)
dw_temporal_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ prev2,
                             const __nv_bfloat16* __restrict__ x, const float* __restrict__ w_3c,
                             int F, int hw, int C, __nv_bfloat16* __restrict__ out,
                             __nv_bfloat16* __restrict__ next_prev2) {
  const std::size_t frame_elems = std::size_t(hw) * C;
  const std::size_t total = std::size_t(F) * frame_elems;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < total) {
    const int f = int(tid / frame_elems);
    const std::size_t off = tid - std::size_t(f) * frame_elems;
    const int c = int(off % C);
    const float v0 = __bfloat162float(xp_elem(prev2, x, f, frame_elems, off));
    const float v1 = __bfloat162float(xp_elem(prev2, x, f + 1, frame_elems, off));
    const float v2 = __bfloat162float(xp_elem(prev2, x, f + 2, frame_elems, off));
    const float acc = fmaf(v0, w_3c[c], fmaf(v1, w_3c[C + c], v2 * w_3c[2 * C + c]));
    out[tid] = __float2bfloat16_rn(acc);
  }
  if (next_prev2 && tid < frame_elems) {
    next_prev2[tid] = xp_elem(prev2, x, F, frame_elems, tid);
    next_prev2[frame_elems + tid] = xp_elem(prev2, x, F + 1, frame_elems, tid);
  }
}

__global__ void __launch_bounds__(k_threads)
avg_pool2d_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x, int F, int H, int W, int C, int k,
                            __nv_bfloat16* __restrict__ out) {
  const int oh = H / k;
  const int ow = W / k;
  const std::size_t total = std::size_t(F) * oh * ow * C;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int c = int(tid % C);
  const std::size_t row = tid / C;
  const int ox = int(row % ow);
  const std::size_t tmp = row / ow;
  const int oy = int(tmp % oh);
  const int f = int(tmp / oh);
  float acc = 0.f;
  for (int dy = 0; dy < k; ++dy) {
    for (int dx = 0; dx < k; ++dx) {
      const int iy = oy * k + dy;
      const int ix = ox * k + dx;
      acc += __bfloat162float(x[((std::size_t(f) * H + iy) * W + ix) * C + c]);
    }
  }
  out[tid] = __float2bfloat16_rn(acc / float(k * k));
}

__global__ void __launch_bounds__(k_threads)
pixel_shuffle2_add_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x4,
                                    const __nv_bfloat16* __restrict__ skip, int F, int H, int W,
                                    int C_out, __nv_bfloat16* __restrict__ out) {
  const int oh = H * 2;
  const int ow = W * 2;
  const std::size_t total = std::size_t(F) * oh * ow * C_out;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int c = int(tid % C_out);
  const std::size_t row = tid / C_out;
  const int ox = int(row % ow);
  const std::size_t tmp = row / ow;
  const int oy = int(tmp % oh);
  const int f = int(tmp / oh);
  const int iy = oy >> 1, dy = oy & 1;
  const int ix = ox >> 1, dx = ox & 1;
  const int c_in = c * 4 + dy * 2 + dx;
  const float v = __bfloat162float(x4[((std::size_t(f) * H + iy) * W + ix) * (4 * C_out) + c_in]);
  const float s = skip ? __bfloat162float(skip[tid]) : 0.f;
  out[tid] = __float2bfloat16_rn(v + s);
}

__global__ void __launch_bounds__(k_threads)
fast_unpatchify_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ patches, int H, int W, int C,
                                 int pt, int p, int trim, int F_out,
                                 __nv_bfloat16* __restrict__ out_nhwc) {
  const int oh = H * p;
  const int ow = W * p;
  const std::size_t total = std::size_t(F_out) * oh * ow * C;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int c = int(tid % C);
  const std::size_t row = tid / C;
  const int ox = int(row % ow);
  const std::size_t tmp = row / ow;
  const int oy = int(tmp % oh);
  const int f_out = int(tmp / oh);
  const int f_full = f_out + trim;
  const int lt = f_full / pt;
  const int dt = f_full - lt * pt;
  const int hy = oy / p, py = oy - hy * p;
  const int wx = ox / p, px = ox - wx * p;
  const std::size_t tok = (std::size_t(lt) * H + hy) * W + wx;
  const int patch_dim = C * pt * p * p;
  const int col = ((c * pt + dt) * p + py) * p + px;
  out_nhwc[tid] = patches[tok * patch_dim + col];
}

__global__ void __launch_bounds__(k_threads)
fast_finalize_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ base,
                               const __nv_bfloat16* __restrict__ delta, int F, int H, int W,
                               std::uint8_t* __restrict__ out_u8, float* __restrict__ out_f32) {
  constexpr float k_mean[3] = {0.485f, 0.456f, 0.406f};
  constexpr float k_std[3] = {0.229f, 0.224f, 0.225f};
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_pix = std::size_t(F) * H * W;
  if (pix >= total_pix) return;
  const std::size_t off = pix * 3;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float v = __bfloat162float(base[off + c]);
    if (delta) v += __bfloat162float(delta[off + c]);
    v = fminf(1.f, fmaxf(0.f, fmaf(v, k_std[c], k_mean[c])));
    if (out_f32) out_f32[off + c] = v;
    out_u8[off + c] = static_cast<std::uint8_t>(rintf(v * 255.f));
  }
}

}

void launch_fast_build_rope(int T, int H, int W, int block, int window, int s, int st, int S,
                            const int* blk_starts, int nb, float2* rope, cudaStream_t stream) {
  TELA_CHECK(T > 0 && H > 0 && W > 0 && block > 0 && window > 0 && S >= 0 && nb > 0,
             "fast_build_rope: invalid dimensions");
  TELA_CHECK(blk_starts != nullptr && rope != nullptr, "fast_build_rope: null pointer");
  const std::size_t max_n = std::size_t(T) * H * W + std::size_t(nb) * S;
  fast_build_rope_kernel<<<blocks_for(max_n, k_threads), k_threads, 0, stream>>>(
      H, W, block, window, s, st, S, blk_starts, nb, rope);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_embed_block(const float* z_cthw, int T_total, int t0, int n_t, int H, int W,
                             const float* lat_mean, const float* lat_std, const float* post_q_w,
                             const float* post_q_b, const float* x_emb_w, const float* x_emb_b,
                             const __nv_bfloat16* reg_tokens, int S, __nv_bfloat16* x_out,
                             cudaStream_t stream) {
  TELA_CHECK(T_total > 0 && t0 >= 0 && n_t > 0 && t0 + n_t <= T_total && H > 0 && W > 0 && S >= 0,
             "fast_embed_block: invalid dimensions");
  TELA_CHECK(z_cthw && lat_mean && lat_std && post_q_w && post_q_b && x_emb_w && x_emb_b && x_out,
             "fast_embed_block: null pointer");
  TELA_CHECK(S <= 1 || reg_tokens != nullptr, "fast_embed_block: null reg_tokens");
  const int rows = n_t * H * W + S;
  fast_embed_block_kernel<<<rows, 256, 0, stream>>>(
      z_cthw, T_total, t0, n_t, H, W, lat_mean, lat_std, post_q_w, post_q_b, x_emb_w, x_emb_b,
      reg_tokens, S, x_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_gather_rows(const __nv_bfloat16* src, const int* row_idx, int count, int cols,
                             __nv_bfloat16* dst, cudaStream_t stream) {
  if (count <= 0) return;
  TELA_CHECK(src && row_idx && dst, "fast_gather_rows: null pointer");
  TELA_CHECK(cols > 0 && cols % 8 == 0, "fast_gather_rows: cols must be positive multiple of 8");
  TELA_CHECK(aligned16(src) && aligned16(dst), "fast_gather_rows: pointers must be 16-byte aligned");
  const int cols8 = cols / 8;
  const std::size_t total = std::size_t(count) * cols8;
  fast_gather_rows_vec8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(src), row_idx, count, cols8, reinterpret_cast<uint4*>(dst));
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_scatter_rows(const __nv_bfloat16* src, const int* row_idx, int count, int cols,
                              __nv_bfloat16* dst, cudaStream_t stream) {
  if (count <= 0) return;
  TELA_CHECK(src && row_idx && dst, "fast_scatter_rows: null pointer");
  TELA_CHECK(cols > 0 && cols % 8 == 0, "fast_scatter_rows: cols must be positive multiple of 8");
  TELA_CHECK(aligned16(src) && aligned16(dst), "fast_scatter_rows: pointers must be 16-byte aligned");
  const int cols8 = cols / 8;
  const std::size_t total = std::size_t(count) * cols8;
  fast_scatter_rows_vec8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(src), row_idx, count, cols8, reinterpret_cast<uint4*>(dst));
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_pack_prefix_kv(const __nv_bfloat16* ring_qkv, const int* gslot_idx, int prefix_rows,
                                int heads, int head_dim, __nv_bfloat16* prefix_kv, cudaStream_t stream) {
  if (prefix_rows <= 0) return;
  TELA_CHECK(ring_qkv && gslot_idx && prefix_kv, "fast_pack_prefix_kv: null pointer");
  TELA_CHECK(heads > 0 && head_dim > 0 && head_dim % 8 == 0, "fast_pack_prefix_kv: invalid head dims");
  TELA_CHECK(aligned16(ring_qkv) && aligned16(prefix_kv), "fast_pack_prefix_kv: pointers must be 16-byte aligned");
  const std::size_t total = std::size_t(2) * heads * prefix_rows * (head_dim / 8);
  fast_pack_prefix_kv_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      ring_qkv, gslot_idx, prefix_rows, heads, head_dim, prefix_kv);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_add_scaled_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* scale,
                                 int rows, int dim, cudaStream_t stream) {
  if (rows <= 0) return;
  TELA_CHECK(x && y && scale, "fast_add_scaled_bf16: null pointer");
  TELA_CHECK(dim > 0 && dim % 2 == 0, "fast_add_scaled_bf16: dim must be positive even");
  TELA_CHECK(aligned16(x) && aligned16(y) && aligned16(scale), "fast_add_scaled_bf16: 16-byte alignment required");
  const int dim2 = dim / 2;
  const std::size_t total = std::size_t(rows) * dim2;
  fast_add_scaled_bf16_vec2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat162*>(x), reinterpret_cast<const __nv_bfloat162*>(y),
      reinterpret_cast<const float2*>(scale), rows, dim2);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_rms_norm_quant_int8(int rows, const __nv_bfloat16* x, const float* norm_w,
                                     std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  if (rows <= 0) return;
  TELA_CHECK(x && norm_w && q_codes && q_scale, "fast_rms_norm_quant_int8: null pointer");
  TELA_CHECK(aligned16(x) && aligned16(norm_w) && aligned16(q_codes),
             "fast_rms_norm_quant_int8: 16-byte alignment required");
  fast_rms_norm_quant_int8_kernel<<<rows, 128, 0, stream>>>(rows, x, norm_w, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_anchor_logits(const __nv_bfloat16* kk, const float* query, int t_chunk, int hw,
                          int heads, int head_dim, float* logits_out, cudaStream_t stream) {
  TELA_CHECK(t_chunk > 0 && hw > 0 && heads > 0 && head_dim > 0, "anchor_logits: invalid dims");
  TELA_CHECK(kk && query && logits_out, "anchor_logits: null pointer");
  const std::size_t total = std::size_t(t_chunk) * hw * heads;
  anchor_logits_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      kk, query, t_chunk, hw, heads, head_dim, logits_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_anchor_softmax_t(float* logits, int T, int hw, int heads, cudaStream_t stream) {
  TELA_CHECK(logits && T > 0 && hw > 0 && heads > 0, "anchor_softmax_t: invalid args");
  const int stride = hw * heads;
  anchor_softmax_t_kernel<<<div_up(stride, k_threads), k_threads, 0, stream>>>(logits, T, hw, heads);
  CUDA_CHECK(cudaGetLastError());
}

void launch_anchor_accum(const __nv_bfloat16* e, const float* w, int t_chunk, int hw, int dim,
                         int heads, bool first_chunk, float* s1, float* s2, float* pool,
                         cudaStream_t stream) {
  TELA_CHECK(e && w && s1 && s2 && pool, "anchor_accum: null pointer");
  TELA_CHECK(t_chunk > 0 && hw > 0 && dim > 0 && heads > 0 && dim % heads == 0, "anchor_accum: invalid dims");
  const std::size_t total = std::size_t(hw) * dim;
  anchor_accum_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      e, w, t_chunk, hw, dim, heads, first_chunk, s1, s2, pool);
  CUDA_CHECK(cudaGetLastError());
}

void launch_anchor_finalize_feat(const float* s1, const float* s2, const float* pool, int T, int hw,
                                 int dim, __nv_bfloat16* feat_out, cudaStream_t stream) {
  TELA_CHECK(s1 && s2 && pool && feat_out && T > 0 && hw > 0 && dim > 0, "anchor_finalize_feat: invalid args");
  const std::size_t total = std::size_t(hw) * dim;
  anchor_finalize_feat_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      s1, s2, pool, T, hw, dim, feat_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tap_cat_bf16(const __nv_bfloat16* h, const __nv_bfloat16* anchor_hw, int n_t, int hw,
                         int dim, int ch, __nv_bfloat16* cat_out, cudaStream_t stream) {
  TELA_CHECK(h && anchor_hw && cat_out && n_t > 0 && hw > 0 && dim > 0 && ch > 0, "tap_cat: invalid args");
  const std::size_t total = std::size_t(n_t) * hw * (dim + ch);
  tap_cat_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      h, anchor_hw, n_t, hw, dim, ch, cat_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tap_gate_mul_inplace_bf16(__nv_bfloat16* gate_io, const __nv_bfloat16* anchor_hw,
                                      int n_t, int hw, int ch, cudaStream_t stream) {
  TELA_CHECK(gate_io && anchor_hw && n_t > 0 && hw > 0 && ch > 0, "tap_gate_mul: invalid args");
  TELA_CHECK(gate_io != anchor_hw, "tap_gate_mul: gate_io must not alias anchor_hw");
  const std::size_t total = std::size_t(n_t) * hw * ch;
  tap_gate_mul_inplace_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      gate_io, anchor_hw, n_t, hw, ch);
  CUDA_CHECK(cudaGetLastError());
}

void launch_im2col_nhwc_bf16(const __nv_bfloat16* x, int N, int H, int W, int C, int dil,
                             __nv_bfloat16* col, cudaStream_t stream) {
  TELA_CHECK(x && col && N > 0 && H > 0 && W > 0 && C > 0 && dil > 0, "im2col_nhwc: invalid args");
  const std::size_t total = std::size_t(N) * H * W * C * 9;
  im2col_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, N, H, W, C, dil, col);
  CUDA_CHECK(cudaGetLastError());
}

void launch_conv1x1_direct_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_oi,
                                     const __nv_bfloat16* bias, int rows, int C_in, int C_out,
                                     __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(x && w_oi && y && rows > 0 && C_in > 0 && C_out > 0, "conv1x1_direct: invalid args");
  const std::size_t total = std::size_t(rows) * C_out;
  conv1x1_direct_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, w_oi, bias, rows, C_in, C_out, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_conv2d_3x3_direct_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_oihw,
                                        const __nv_bfloat16* bias, int N, int H, int W, int C_in,
                                        int C_out, __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(x && w_oihw && y && N > 0 && H > 0 && W > 0 && C_in > 0 && C_out > 0, "conv2d_3x3: invalid args");
  const std::size_t total = std::size_t(N) * H * W * C_out;
  conv2d_3x3_direct_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, w_oihw, bias, N, H, W, C_in, C_out, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_dw_conv2d_3x3_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_c133,
                                    const __nv_bfloat16* bias, int N, int H, int W, int C,
                                    __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(x && w_c133 && y && N > 0 && H > 0 && W > 0 && C > 0, "dw_conv2d_3x3: invalid args");
  const std::size_t total = std::size_t(N) * H * W * C;
  dw_conv2d_3x3_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, w_c133, bias, N, H, W, C, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_temporal_concat_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x, int F,
                                      int hw, int C, __nv_bfloat16* out3, __nv_bfloat16* next_prev2,
                                      cudaStream_t stream) {
  TELA_CHECK(x && out3 && F > 0 && hw > 0 && C > 0, "temporal_concat: invalid args");
  TELA_CHECK(!prev2 || !next_prev2 || prev2 != next_prev2, "temporal_concat: prev2 must not alias next_prev2");
  const std::size_t total = std::size_t(F) * hw * C;
  temporal_concat_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      prev2, x, F, hw, C, out3, next_prev2);
  CUDA_CHECK(cudaGetLastError());
}

void launch_dw_temporal_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x,
                                  const float* w_3c, int F, int hw, int C, __nv_bfloat16* out,
                                  __nv_bfloat16* next_prev2, cudaStream_t stream) {
  TELA_CHECK(x && w_3c && out && F > 0 && hw > 0 && C > 0, "dw_temporal: invalid args");
  TELA_CHECK(!prev2 || !next_prev2 || prev2 != next_prev2, "dw_temporal: prev2 must not alias next_prev2");
  const std::size_t total = std::size_t(F) * hw * C;
  dw_temporal_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      prev2, x, w_3c, F, hw, C, out, next_prev2);
  CUDA_CHECK(cudaGetLastError());
}

void launch_avg_pool2d_nhwc_bf16(const __nv_bfloat16* x, int F, int H, int W, int C, int k,
                                 __nv_bfloat16* out, cudaStream_t stream) {
  TELA_CHECK(x && out && F > 0 && H > 0 && W > 0 && C > 0 && k > 0 && H % k == 0 && W % k == 0,
             "avg_pool2d: invalid args");
  const std::size_t total = std::size_t(F) * (H / k) * (W / k) * C;
  avg_pool2d_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, F, H, W, C, k, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_pixel_shuffle2_add_nhwc_bf16(const __nv_bfloat16* x4, const __nv_bfloat16* skip,
                                         int F, int H, int W, int C_out, __nv_bfloat16* out,
                                         cudaStream_t stream) {
  TELA_CHECK(x4 && out && F > 0 && H > 0 && W > 0 && C_out > 0, "pixel_shuffle2_add: invalid args");
  const std::size_t total = std::size_t(F) * (H * 2) * (W * 2) * C_out;
  pixel_shuffle2_add_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x4, skip, F, H, W, C_out, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_unpatchify_nhwc_bf16(const __nv_bfloat16* patches, int n_t, int H, int W, int C,
                                      int pt, int p, int trim, bool only_first,
                                      __nv_bfloat16* out_nhwc, cudaStream_t stream) {
  TELA_CHECK(patches && out_nhwc && n_t > 0 && H > 0 && W > 0 && C > 0 && pt > 0 && p > 0,
             "fast_unpatchify: invalid args");
  TELA_CHECK(trim >= 0 && trim < n_t * pt, "fast_unpatchify: trim out of range");
  const int F_out = only_first ? 1 : (n_t * pt - trim);
  const std::size_t total = std::size_t(F_out) * (H * p) * (W * p) * C;
  fast_unpatchify_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      patches, H, W, C, pt, p, trim, F_out, out_nhwc);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_finalize_nhwc_bf16(const __nv_bfloat16* base, const __nv_bfloat16* delta, int F,
                                    int H, int W, std::uint8_t* out_u8, float* out_f32,
                                    cudaStream_t stream) {
  TELA_CHECK(base && out_u8 && F > 0 && H > 0 && W > 0, "fast_finalize: invalid args");
  const std::size_t total_pix = std::size_t(F) * H * W;
  fast_finalize_nhwc_bf16_kernel<<<blocks_for(total_pix, k_threads), k_threads, 0, stream>>>(
      base, delta, F, H, W, out_u8, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

}
