#include "models/h3/kernels/video_vae_fast_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "models/h3/kernels/video_vae_common.cuh"
#include "models/h3/video_vae_config.h"

#include <algorithm>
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
  const int c = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= cols8) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int r = int(blockIdx.y); r < count; r += int(gridDim.y)) {
    const int sr = __ldg(idx + r);
    const uint4 v = l2::ld_stream<l2::Evict::first>(src + std::size_t(sr) * cols8 + c, pol);
    l2::st16<l2::Evict::first>(dst + std::size_t(r) * cols8 + c, v, pol);
  }
}

__global__ void __launch_bounds__(k_threads)
fast_scatter_rows_vec8_kernel(const uint4* __restrict__ src, const int* __restrict__ idx,
                              int count, int cols8, uint4* __restrict__ dst) {
  const int c = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= cols8) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int r = int(blockIdx.y); r < count; r += int(gridDim.y)) {
    const int dr = __ldg(idx + r);
    const uint4 v = l2::ld_stream<l2::Evict::first>(src + std::size_t(r) * cols8 + c, pol);
    l2::st16<l2::Evict::first>(dst + std::size_t(dr) * cols8 + c, v, pol);
  }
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

__global__ void __launch_bounds__(128)
fast_add_scaled_norm_quant_int8_kernel(int rows, __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ y,
                                       const float* __restrict__ scale,
                                       const float* __restrict__ next_norm,
                                       std::int8_t* __restrict__ q_codes,
                                       float* __restrict__ q_scale) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x), col0 = tid * 16;
  uint4* x_vec = reinterpret_cast<uint4*>(x + std::size_t(row) * k_dec_dim + col0);
  const uint4* y_vec = reinterpret_cast<const uint4*>(y + std::size_t(row) * k_dec_dim + col0);
  const uint4 x0 = x_vec[0], x1 = x_vec[1], y0 = y_vec[0], y1 = y_vec[1];
  float sc[16];
  const float4* sc4 = reinterpret_cast<const float4*>(scale + col0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = sc4[i];
    sc[4 * i] = f.x, sc[4 * i + 1] = f.y, sc[4 * i + 2] = f.z, sc[4 * i + 3] = f.w;
  }

  float v[16], ss = 0.f;
  uint4 ox[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(p == 0 ? &x0 : &x1);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(p == 0 ? &y0 : &y1);
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ox[p]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(xb[i]), yf = __bfloat1622float2(yb[i]);
      const int idx = p * 8 + 2 * i;
      const __nv_bfloat162 nb2 = __floats2bfloat162_rn(fmaf(yf.x, sc[idx], xf.x), fmaf(yf.y, sc[idx + 1], xf.y));
      ob[i] = nb2;
      const float2 nf = __bfloat1622float2(nb2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
    }
  }
  x_vec[0] = ox[0];
  x_vec[1] = ox[1];
  if (!next_norm) return;
  rms_norm_convrot_quant_int8(v, ss, row, next_norm, q_codes, q_scale);
}

constexpr int k_global_max_splits = 32;
constexpr int k_global_max_s = 8;

__global__ void __launch_bounds__(256)
fast_global_attn_split_kernel(const __nv_bfloat16* __restrict__ ring_qkv, int s0, int nrows, int S,
                              int heads, int splits, float* __restrict__ part_o,
                              float* __restrict__ part_m, float* __restrict__ part_l) {
  const int sp = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_slot0 = s0 + nrows - S;
  const std::size_t row_stride = std::size_t(heads) * 3 * k_dec_head_dim;

  __shared__ float sq[k_global_max_s][k_dec_head_dim];
  __shared__ float sm_o[8][k_global_max_s][k_dec_head_dim];
  __shared__ float sm_m[8][k_global_max_s];
  __shared__ float sm_l[8][k_global_max_s];

  if (warp < S) {
    const __nv_bfloat16* q_ptr = ring_qkv + std::size_t(g_slot0 + warp) * row_stride + std::size_t(h) * 3 * k_dec_head_dim;
    const float2 qf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_ptr)[lane]);
    sq[warp][2 * lane] = qf.x * 0.125f;
    sq[warp][2 * lane + 1] = qf.y * 0.125f;
  }
  __syncthreads();

  const int chunk = (nrows + splits - 1) / splits;
  const int k0 = sp * chunk;
  const int k1 = min(nrows, k0 + chunk);

  float wm[k_global_max_s], wl[k_global_max_s], wo0[k_global_max_s], wo1[k_global_max_s];
#pragma unroll
  for (int q = 0; q < k_global_max_s; ++q) {
    wm[q] = -3e38f;
    wl[q] = 0.f;
    wo0[q] = 0.f;
    wo1[q] = 0.f;
  }

  const std::size_t h_kv_off = (std::size_t(h) * 3 + 1) * k_dec_head_dim;
  for (int k = k0 + warp; k < k1; k += 8) {
    const __nv_bfloat16* kv_ptr = ring_qkv + std::size_t(s0 + k) * row_stride + h_kv_off;
    const float2 kf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(kv_ptr) + lane));
    const float2 vf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(kv_ptr + k_dec_head_dim) + lane));
#pragma unroll
    for (int q = 0; q < k_global_max_s; ++q) {
      if (q < S) {
        float dot = fmaf(kf.x, sq[q][2 * lane], kf.y * sq[q][2 * lane + 1]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float nm = fmaxf(wm[q], dot);
        const float alpha = (wl[q] > 0.f) ? __expf(wm[q] - nm) : 0.f;
        const float p = __expf(dot - nm);
        wl[q] = fmaf(wl[q], alpha, p);
        wo0[q] = fmaf(p, vf.x, wo0[q] * alpha);
        wo1[q] = fmaf(p, vf.y, wo1[q] * alpha);
        wm[q] = nm;
      }
    }
  }

#pragma unroll
  for (int q = 0; q < k_global_max_s; ++q) {
    if (q < S) {
      sm_o[warp][q][2 * lane] = wo0[q];
      sm_o[warp][q][2 * lane + 1] = wo1[q];
      if (lane == 0) {
        sm_m[warp][q] = wm[q];
        sm_l[warp][q] = wl[q];
      }
    }
  }
  __syncthreads();

  if (warp < S) {
    float m_all = -3e38f;
#pragma unroll
    for (int w = 0; w < 8; ++w)
      if (sm_l[w][warp] > 0.f) m_all = fmaxf(m_all, sm_m[w][warp]);
    float l_all = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_l[w][warp] > 0.f) {
        const float sc = __expf(sm_m[w][warp] - m_all);
        l_all += sm_l[w][warp] * sc;
        o0 = fmaf(sm_o[w][warp][2 * lane], sc, o0);
        o1 = fmaf(sm_o[w][warp][2 * lane + 1], sc, o1);
      }
    }
    const std::size_t idx = (std::size_t(sp) * heads + h) * S + warp;
    if (lane == 0) {
      part_m[idx] = m_all;
      part_l[idx] = l_all;
    }
    part_o[idx * k_dec_head_dim + 2 * lane] = o0;
    part_o[idx * k_dec_head_dim + 2 * lane + 1] = o1;
  }
}

__global__ void __launch_bounds__(32)
fast_global_attn_reduce_kernel(const float* __restrict__ part_o, const float* __restrict__ part_m,
                               const float* __restrict__ part_l, int g_slot0, int S, int heads,
                               int splits, __nv_bfloat16* __restrict__ ring_attn_out) {
  const int q = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  float m_all = -3e38f;
  for (int sp = 0; sp < splits; ++sp) {
    const std::size_t idx = (std::size_t(sp) * heads + h) * S + q;
    if (part_l[idx] > 0.f) m_all = fmaxf(m_all, part_m[idx]);
  }
  float l_all = 0.f, o0 = 0.f, o1 = 0.f;
  for (int sp = 0; sp < splits; ++sp) {
    const std::size_t idx = (std::size_t(sp) * heads + h) * S + q;
    const float pl = part_l[idx];
    if (pl > 0.f) {
      const float sc = __expf(part_m[idx] - m_all);
      l_all += pl * sc;
      o0 = fmaf(part_o[idx * k_dec_head_dim + 2 * lane], sc, o0);
      o1 = fmaf(part_o[idx * k_dec_head_dim + 2 * lane + 1], sc, o1);
    }
  }
  const float inv = l_all > 0.f ? (1.f / l_all) : 0.f;
  __nv_bfloat16* dst = ring_attn_out + (std::size_t(g_slot0 + q) * heads + h) * k_dec_head_dim;
  reinterpret_cast<__nv_bfloat162*>(dst)[lane] = __floats2bfloat162_rn(o0 * inv, o1 * inv);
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
  const std::size_t total_rc = std::size_t(N) * H * W * C;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total_rc) return;
  const int ci = int(tid % C);
  const std::size_t row = tid / C;
  const int wx = int(row % W);
  const std::size_t tmp = row / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);
  __nv_bfloat16* dst = col + (row * C + ci) * 9;
  const __nv_bfloat16 zero = __float2bfloat16_rn(0.f);
  const std::size_t n_base = std::size_t(n) * H;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = wy + (kh - 1) * dil;
    const bool y_ok = (iy >= 0 && iy < H);
    const std::size_t y_base = (n_base + iy) * W;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = wx + (kw - 1) * dil;
      dst[kh * 3 + kw] = (y_ok && ix >= 0 && ix < W) ? x[(y_base + ix) * C + ci] : zero;
    }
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
conv2d_3x3_c16_to_c3_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ w_oihw,
                                      const __nv_bfloat16* __restrict__ bias, int N, int H, int W,
                                      __nv_bfloat16* __restrict__ y) {
  __shared__ float sw[3][9][16];
  __shared__ float sb[3];
  const int ltid = int(threadIdx.x);
  for (int i = ltid; i < 3 * 16 * 9; i += k_threads) {
    const int k9 = i % 9;
    const int rem = i / 9;
    const int ci = rem % 16;
    const int co = rem / 16;
    sw[co][k9][ci] = __bfloat162float(w_oihw[i]);
  }
  if (ltid < 3) sb[ltid] = bias ? __bfloat162float(bias[ltid]) : 0.f;
  __syncthreads();

  const std::size_t total = std::size_t(N) * H * W;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + ltid;
  if (pix >= total) return;
  const int wx = int(pix % W);
  const std::size_t tmp = pix / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);

  float acc0 = sb[0], acc1 = sb[1], acc2 = sb[2];
  const auto* x4 = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = wy + kh - 1;
    if (iy < 0 || iy >= H) continue;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = wx + kw - 1;
      if (ix < 0 || ix >= W) continue;
      const int k9 = kh * 3 + kw;
      const std::size_t p_off = ((std::size_t(n) * H + iy) * W + ix) * 2;
      const uint4 u0 = __ldg(x4 + p_off);
      const uint4 u1 = __ldg(x4 + p_off + 1);
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        const int c0 = 2 * i, c1 = 8 + 2 * i;
        acc0 = fmaf(f0.x, sw[0][k9][c0], fmaf(f0.y, sw[0][k9][c0 + 1], acc0));
        acc0 = fmaf(f1.x, sw[0][k9][c1], fmaf(f1.y, sw[0][k9][c1 + 1], acc0));
        acc1 = fmaf(f0.x, sw[1][k9][c0], fmaf(f0.y, sw[1][k9][c0 + 1], acc1));
        acc1 = fmaf(f1.x, sw[1][k9][c1], fmaf(f1.y, sw[1][k9][c1 + 1], acc1));
        acc2 = fmaf(f0.x, sw[2][k9][c0], fmaf(f0.y, sw[2][k9][c0 + 1], acc2));
        acc2 = fmaf(f1.x, sw[2][k9][c1], fmaf(f1.y, sw[2][k9][c1 + 1], acc2));
      }
    }
  }
  const std::size_t out_off = pix * 3;
  y[out_off] = __float2bfloat16_rn(acc0);
  y[out_off + 1] = __float2bfloat16_rn(acc1);
  y[out_off + 2] = __float2bfloat16_rn(acc2);
}

__global__ void __launch_bounds__(k_threads)
dw_conv2d_3x3_c16_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w_c133,
                                   const __nv_bfloat16* __restrict__ bias, int N, int H, int W,
                                   __nv_bfloat16* __restrict__ y) {
  __shared__ float sw[9][16];
  __shared__ float sb[16];
  const int ltid = int(threadIdx.x);
  if (ltid < 16 * 9) sw[ltid % 9][ltid / 9] = __bfloat162float(w_c133[ltid]);
  if (ltid < 16) sb[ltid] = bias ? __bfloat162float(bias[ltid]) : 0.f;
  __syncthreads();

  const std::size_t total = std::size_t(N) * H * W * 2;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + ltid;
  if (tid >= total) return;
  const int half = int(tid & 1);
  const std::size_t pix = tid >> 1;
  const int wx = int(pix % W);
  const std::size_t tmp = pix / W;
  const int wy = int(tmp % H);
  const int n = int(tmp / H);
  const int c_off = half * 8;

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = sb[c_off + i];

  const auto* x4 = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = wy + kh - 1;
    if (iy < 0 || iy >= H) continue;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = wx + kw - 1;
      if (ix < 0 || ix >= W) continue;
      const int k9 = kh * 3 + kw;
      const uint4 u = __ldg(x4 + ((std::size_t(n) * H + iy) * W + ix) * 2 + half);
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b[i]);
        acc[2 * i] = fmaf(f.x, sw[k9][c_off + 2 * i], acc[2 * i]);
        acc[2 * i + 1] = fmaf(f.y, sw[k9][c_off + 2 * i + 1], acc[2 * i + 1]);
      }
    }
  }
  uint4 out_u;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  reinterpret_cast<uint4*>(y)[tid] = out_u;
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

__device__ __forceinline__ uint4 xp_vec8(const uint4* prev2, const uint4* x, int idx,
                                         std::size_t frame_vecs, std::size_t off) {
  if (idx < 2) return prev2 ? __ldg(prev2 + std::size_t(idx) * frame_vecs + off) : __ldg(x + off);
  return __ldg(x + std::size_t(idx - 2) * frame_vecs + off);
}

__global__ void __launch_bounds__(k_threads)
temporal_concat_nhwc_vec8_bf16_kernel(const uint4* __restrict__ prev2,
                                      const uint4* __restrict__ x, int F, int hw, int c8,
                                      uint4* __restrict__ out3, uint4* __restrict__ next_prev2) {
  const std::size_t frame_vecs = std::size_t(hw) * c8;
  const std::size_t total = std::size_t(F) * frame_vecs;
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < total) {
    const int f = int(tid / frame_vecs);
    const std::size_t off = tid - std::size_t(f) * frame_vecs;
    const int p = int(off / c8);
    const int c = int(off - std::size_t(p) * c8);
    const std::size_t dst_base = (std::size_t(f) * hw + p) * (3 * c8);
    out3[dst_base + c] = xp_vec8(prev2, x, f, frame_vecs, off);
    out3[dst_base + c8 + c] = xp_vec8(prev2, x, f + 1, frame_vecs, off);
    out3[dst_base + 2 * c8 + c] = xp_vec8(prev2, x, f + 2, frame_vecs, off);
  }
  if (next_prev2 && tid < frame_vecs) {
    next_prev2[tid] = xp_vec8(prev2, x, F, frame_vecs, tid);
    next_prev2[frame_vecs + tid] = xp_vec8(prev2, x, F + 1, frame_vecs, tid);
  }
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
dw_temporal_mlp_add_c16_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ prev2,
                                         const __nv_bfloat16* __restrict__ x_dw,
                                         const float* __restrict__ tdw_w,
                                         const __nv_bfloat16* __restrict__ pw1_w,
                                         const __nv_bfloat16* __restrict__ pw1_b,
                                         const __nv_bfloat16* __restrict__ pw2_w,
                                         const __nv_bfloat16* __restrict__ pw2_b, int F, int hw,
                                         __nv_bfloat16* __restrict__ xf_inout,
                                         __nv_bfloat16* __restrict__ next_prev2) {
  __shared__ float s_tdw[3][16];
  __shared__ float s_pw1_w[32][16];
  __shared__ float s_pw1_b[32];
  __shared__ float s_pw2_w[16][32];
  __shared__ float s_pw2_b[16];

  const int ltid = int(threadIdx.x);
  if (ltid < 48) s_tdw[ltid / 16][ltid % 16] = tdw_w[ltid];
  for (int i = ltid; i < 32 * 16; i += k_threads) {
    s_pw1_w[i / 16][i % 16] = __bfloat162float(pw1_w[i]);
    s_pw2_w[i / 32][i % 32] = __bfloat162float(pw2_w[i]);
  }
  if (ltid < 32) s_pw1_b[ltid] = pw1_b ? __bfloat162float(pw1_b[ltid]) : 0.f;
  if (ltid < 16) s_pw2_b[ltid] = pw2_b ? __bfloat162float(pw2_b[ltid]) : 0.f;
  __syncthreads();

  const std::size_t total_pix = std::size_t(F) * hw;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + ltid;
  const auto* p2_v = reinterpret_cast<const uint4*>(prev2);
  const auto* x_v = reinterpret_cast<const uint4*>(x_dw);
  const std::size_t frame_vecs = std::size_t(hw) * 2;

  if (pix < total_pix) {
    const int f = int(pix / hw);
    const std::size_t p_off = (pix - std::size_t(f) * hw) * 2;
    float tval[16];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4 u0 = xp_vec8(p2_v, x_v, f, frame_vecs, p_off + half);
      const uint4 u1 = xp_vec8(p2_v, x_v, f + 1, frame_vecs, p_off + half);
      const uint4 u2 = xp_vec8(p2_v, x_v, f + 2, frame_vecs, p_off + half);
      const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
      const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
      const int c_off = half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        const float2 f2 = __bfloat1622float2(b2[i]);
        const int c0 = c_off + 2 * i, c1 = c0 + 1;
        tval[c0] = __bfloat162float(__float2bfloat16_rn(
            fmaf(f0.x, s_tdw[0][c0], fmaf(f1.x, s_tdw[1][c0], f2.x * s_tdw[2][c0]))));
        tval[c1] = __bfloat162float(__float2bfloat16_rn(
            fmaf(f0.y, s_tdw[0][c1], fmaf(f1.y, s_tdw[1][c1], f2.y * s_tdw[2][c1]))));
      }
    }

    float out[16];
#pragma unroll
    for (int o = 0; o < 16; ++o) out[o] = s_pw2_b[o];
    for (int j = 0; j < 32; ++j) {
      float h = s_pw1_b[j];
#pragma unroll
      for (int i = 0; i < 16; ++i) h = fmaf(tval[i], s_pw1_w[j][i], h);
      h = __bfloat162float(__float2bfloat16_rn(h));
      h = __bfloat162float(__float2bfloat16_rn(h * __frcp_rn(1.f + __expf(-h))));
#pragma unroll
      for (int o = 0; o < 16; ++o) out[o] = fmaf(h, s_pw2_w[o][j], out[o]);
    }

    auto* xf_v = reinterpret_cast<uint4*>(xf_inout) + pix * 2;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4 rx = xf_v[half];
      const auto* rb = reinterpret_cast<const __nv_bfloat162*>(&rx);
      uint4 wx;
      auto* wb = reinterpret_cast<__nv_bfloat162*>(&wx);
      const int c_off = half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rb[i]);
        const float d0 = __bfloat162float(__float2bfloat16_rn(out[c_off + 2 * i]));
        const float d1 = __bfloat162float(__float2bfloat16_rn(out[c_off + 2 * i + 1]));
        wb[i] = __floats2bfloat162_rn(rf.x + d0, rf.y + d1);
      }
      xf_v[half] = wx;
    }
  }

  if (next_prev2 && pix < std::size_t(hw)) {
    auto* np_v = reinterpret_cast<uint4*>(next_prev2);
    const std::size_t off0 = pix * 2;
    np_v[off0] = xp_vec8(p2_v, x_v, F, frame_vecs, off0);
    np_v[off0 + 1] = xp_vec8(p2_v, x_v, F, frame_vecs, off0 + 1);
    np_v[frame_vecs + off0] = xp_vec8(p2_v, x_v, F + 1, frame_vecs, off0);
    np_v[frame_vecs + off0 + 1] = xp_vec8(p2_v, x_v, F + 1, frame_vecs, off0 + 1);
  }
}

constexpr int k_gn3_threads = 192;
constexpr int k_gn3_max_tiles = 128;

struct Gn3Partial {
  double mean;
  double m2;
  std::uint64_t count;
};

__device__ __forceinline__ Gn3Partial gn3_from_shifted(float ref, double dsum, double dsum2, std::uint64_t count) {
  if (count == 0) return {0.0, 0.0, 0};
  const double dn = double(count);
  return {double(ref) + dsum / dn, fmax(0.0, dsum2 - (dsum * dsum) / dn), count};
}

__device__ __forceinline__ Gn3Partial gn3_merge(Gn3Partial a, Gn3Partial b) {
  if (b.count == 0) return a;
  if (a.count == 0) return b;
  const double na = double(a.count), nb = double(b.count), n = na + nb;
  const double delta = b.mean - a.mean;
  return {a.mean + delta * (nb / n), a.m2 + b.m2 + delta * delta * (na * nb / n), a.count + b.count};
}

__global__ void __launch_bounds__(k_gn3_threads)
gn3_stats_vec8_kernel(const uint4* __restrict__ x, Gn3Partial* __restrict__ partials, int frames, int hw,
                      int c_vec, int groups, int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;
  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);
  const int tid = int(threadIdx.x);
  const int c_v = tid % c_vec;
  const int p_lane = tid / c_vec;
  const int p_step = k_gn3_threads / c_vec;
  const int c0 = c_v * 8;
  const int g_base = c0 / 3;
  const uint4* frame_ptr = x + std::size_t(f) * hw * c_vec;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  __shared__ float s_ref[16];
  __shared__ double s_dx[k_gn3_threads][4];
  __shared__ double s_dx2[k_gn3_threads][4];

  if (row_begin < row_end) {
    if (tid < groups) {
      const auto* row0 = reinterpret_cast<const __nv_bfloat16*>(frame_ptr + std::size_t(row_begin) * c_vec);
      s_ref[tid] = __bfloat162float(row0[tid * 3]);
    }
  } else if (tid < groups) {
    s_ref[tid] = 0.f;
  }
  __syncthreads();

  const int phase = c0 % 3;
  const float r0 = s_ref[g_base];
  const float r1 = s_ref[g_base + 1];
  const float r2 = s_ref[g_base + 2];
  const float r3 = (phase == 2) ? s_ref[g_base + 3] : 0.f;
  const float ref0 = r0;
  const float ref1 = (phase == 2) ? r1 : r0;
  const float ref2 = (phase == 0) ? r0 : r1;
  const float ref3 = r1;
  const float ref4 = (phase == 2) ? r2 : r1;
  const float ref5 = (phase == 0) ? r1 : r2;
  const float ref6 = r2;
  const float ref7 = (phase == 2) ? r3 : r2;

  double dx0 = 0.0, dx1 = 0.0, dx2 = 0.0, dx3 = 0.0;
  double dx2_0 = 0.0, dx2_1 = 0.0, dx2_2 = 0.0, dx2_3 = 0.0;

  for (int r = row_begin + p_lane; r < row_end; r += p_step) {
    const uint4 u = l2::ld_stream<l2::Evict::first>(frame_ptr + std::size_t(r) * c_vec + c_v, pol);
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(b[0]);
    const float2 f1 = __bfloat1622float2(b[1]);
    const float2 f2 = __bfloat1622float2(b[2]);
    const float2 f3 = __bfloat1622float2(b[3]);
    const double d0 = double(f0.x - ref0), d1 = double(f0.y - ref1);
    const double d2 = double(f1.x - ref2), d3 = double(f1.y - ref3);
    const double d4 = double(f2.x - ref4), d5 = double(f2.y - ref5);
    const double d6 = double(f3.x - ref6), d7 = double(f3.y - ref7);
    const double s0 = d0 * d0, s1 = d1 * d1, s2 = d2 * d2, s3 = d3 * d3;
    const double s4 = d4 * d4, s5 = d5 * d5, s6 = d6 * d6, s7 = d7 * d7;
    if (phase == 0) {
      dx0 += d0 + d1 + d2;
      dx2_0 += s0 + s1 + s2;
      dx1 += d3 + d4 + d5;
      dx2_1 += s3 + s4 + s5;
      dx2 += d6 + d7;
      dx2_2 += s6 + s7;
    } else if (phase == 1) {
      dx0 += d0 + d1;
      dx2_0 += s0 + s1;
      dx1 += d2 + d3 + d4;
      dx2_1 += s2 + s3 + s4;
      dx2 += d5 + d6 + d7;
      dx2_2 += s5 + s6 + s7;
    } else {
      dx0 += d0;
      dx2_0 += s0;
      dx1 += d1 + d2 + d3;
      dx2_1 += s1 + s2 + s3;
      dx2 += d4 + d5 + d6;
      dx2_2 += s4 + s5 + s6;
      dx3 += d7;
      dx2_3 += s7;
    }
  }

  s_dx[tid][0] = dx0;
  s_dx[tid][1] = dx1;
  s_dx[tid][2] = dx2;
  s_dx[tid][3] = dx3;
  s_dx2[tid][0] = dx2_0;
  s_dx2[tid][1] = dx2_1;
  s_dx2[tid][2] = dx2_2;
  s_dx2[tid][3] = dx2_3;
  __syncthreads();

  if (tid < groups) {
    const int g = tid;
    const int cv0 = (g * 3) / 8;
    const int cv1 = (g * 3 + 2) / 8;
    const int slot0 = g - (cv0 * 8) / 3;
    const int slot1 = g - (cv1 * 8) / 3;
    double sum_dx = 0.0, sum_dx2 = 0.0;
    for (int p = 0; p < p_step; ++p) {
      sum_dx += s_dx[p * c_vec + cv0][slot0];
      sum_dx2 += s_dx2[p * c_vec + cv0][slot0];
      if (cv1 != cv0) {
        sum_dx += s_dx[p * c_vec + cv1][slot1];
        sum_dx2 += s_dx2[p * c_vec + cv1][slot1];
      }
    }
    const std::uint64_t cnt = (row_begin < row_end) ? std::uint64_t(row_end - row_begin) * 3 : 0;
    partials[std::size_t(f * groups + g) * tiles + tile] = gn3_from_shifted(s_ref[g], sum_dx, sum_dx2, cnt);
  }
}

__global__ void __launch_bounds__(128)
gn3_finalize_stats_kernel(const Gn3Partial* __restrict__ partials, float2* __restrict__ stats, int tiles,
                          float eps) {
  const int fg = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const Gn3Partial* src = partials + std::size_t(fg) * tiles;
  Gn3Partial acc{0.0, 0.0, 0};
  for (int t = tid; t < tiles; t += 128) acc = gn3_merge(acc, src[t]);
  __shared__ Gn3Partial smem[128];
  smem[tid] = acc;
  __syncthreads();
#pragma unroll
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] = gn3_merge(smem[tid], smem[tid + stride]);
    __syncthreads();
  }
  if (tid == 0) {
    const double mean = smem[0].mean;
    const double var = (smem[0].count > 0) ? fmax(smem[0].m2 / double(smem[0].count), 0.0) : 0.0;
    stats[fg] = {float(mean), float(1.0 / sqrt(var + double(eps)))};
  }
}

__global__ void __launch_bounds__(k_gn3_threads)
gn3_apply_silu_add_vec8_kernel(const uint4* __restrict__ x_in, const float2* __restrict__ stats,
                               const float* __restrict__ weight, const float* __restrict__ bias,
                               uint4* __restrict__ x_inout, int frames, int hw, int c_vec, int groups,
                               int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;
  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);
  const int tid = int(threadIdx.x);
  const int c_v = tid % c_vec;
  const int p_lane = tid / c_vec;
  const int p_step = k_gn3_threads / c_vec;
  const int c0 = c_v * 8;

  float a[8], d[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = c0 + k;
    const float2 st = __ldg(&stats[f * groups + c / 3]);
    const float w = weight ? weight[c] : 1.f;
    const float b = bias ? bias[c] : 0.f;
    a[k] = st.y * w;
    d[k] = fmaf(-st.x, a[k], b);
  }

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4* in_base = x_in + std::size_t(f) * hw * c_vec;
  uint4* io_base = x_inout + std::size_t(f) * hw * c_vec;
  for (int r = row_begin + p_lane; r < row_end; r += p_step) {
    const std::size_t idx = std::size_t(r) * c_vec + c_v;
    const uint4 u_in = l2::ld_stream<l2::Evict::first>(in_base + idx, pol);
    const uint4 u_io = l2::ld_kv<l2::Evict::first>(io_base + idx, pol);
    const auto* bi = reinterpret_cast<const __nv_bfloat162*>(&u_in);
    const auto* bo = reinterpret_cast<const __nv_bfloat162*>(&u_io);
    uint4 u_out;
    auto* bw = reinterpret_cast<__nv_bfloat162*>(&u_out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fi = __bfloat1622float2(bi[i]);
      const float2 fo = __bfloat1622float2(bo[i]);
      const int k0 = 2 * i, k1 = k0 + 1;
      const float n0 = fmaf(fi.x, a[k0], d[k0]);
      const float n1 = fmaf(fi.y, a[k1], d[k1]);
      const float s0 = __bfloat162float(__float2bfloat16_rn(n0 * __frcp_rn(1.f + __expf(-n0))));
      const float s1 = __bfloat162float(__float2bfloat16_rn(n1 * __frcp_rn(1.f + __expf(-n1))));
      bw[i] = __floats2bfloat162_rn(fo.x + s0, fo.y + s1);
    }
    l2::st16<l2::Evict::first>(io_base + idx, u_out, pol);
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
pixel_shuffle2_add_rgb_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x4,
                                        const __nv_bfloat16* __restrict__ rgb,
                                        const __nv_bfloat16* __restrict__ rgb_w,
                                        const __nv_bfloat16* __restrict__ rgb_b, int F, int H, int W,
                                        int C_out, __nv_bfloat16* __restrict__ out) {
  __shared__ float sw[64][3];
  __shared__ float sb[64];
  const int ltid = int(threadIdx.x);
  if (ltid < C_out * 3) sw[ltid / 3][ltid % 3] = __bfloat162float(rgb_w[ltid]);
  if (ltid < C_out) sb[ltid] = rgb_b ? __bfloat162float(rgb_b[ltid]) : 0.f;
  __syncthreads();

  const int oh = H * 2, ow = W * 2;
  const std::size_t total_pix = std::size_t(F) * oh * ow;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + ltid;
  if (pix >= total_pix) return;
  const int ox = int(pix % ow);
  const std::size_t tmp = pix / ow;
  const int oy = int(tmp % oh);
  const int f = int(tmp / oh);
  const int iy = oy >> 1, dy = oy & 1;
  const int ix = ox >> 1, dx = ox & 1;
  const int sub = dy * 2 + dx;

  const __nv_bfloat16* rgb_p = rgb + pix * 3;
  const float r0 = __bfloat162float(rgb_p[0]);
  const float r1 = __bfloat162float(rgb_p[1]);
  const float r2 = __bfloat162float(rgb_p[2]);
  const __nv_bfloat16* x4_p = x4 + ((std::size_t(f) * H + iy) * W + ix) * (4 * C_out);
  __nv_bfloat16* out_p = out + pix * C_out;
  for (int c = 0; c < C_out; ++c) {
    const float skip = __bfloat162float(
        __float2bfloat16_rn(fmaf(r0, sw[c][0], fmaf(r1, sw[c][1], fmaf(r2, sw[c][2], sb[c])))));
    const float v = __bfloat162float(x4_p[c * 4 + sub]);
    out_p[c] = __float2bfloat16_rn(v + skip);
  }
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
  const dim3 grid(unsigned(div_up(cols8, k_threads)), unsigned(std::min(count, 65535)));
  fast_gather_rows_vec8_kernel<<<grid, k_threads, 0, stream>>>(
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
  const dim3 grid(unsigned(div_up(cols8, k_threads)), unsigned(std::min(count, 65535)));
  fast_scatter_rows_vec8_kernel<<<grid, k_threads, 0, stream>>>(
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

void launch_fast_rms_norm_quant_int8(int rows, const __nv_bfloat16* x, const float* norm_w,
                                     std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  if (rows <= 0) return;
  TELA_CHECK(x && norm_w && q_codes && q_scale, "fast_rms_norm_quant_int8: null pointer");
  TELA_CHECK(aligned16(x) && aligned16(norm_w) && aligned16(q_codes),
             "fast_rms_norm_quant_int8: 16-byte alignment required");
  fast_rms_norm_quant_int8_kernel<<<rows, 128, 0, stream>>>(rows, x, norm_w, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fast_add_scaled_norm_quant_int8(int rows, __nv_bfloat16* x, const __nv_bfloat16* y,
                                            const float* scale, const float* next_norm,
                                            std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  if (rows <= 0) return;
  TELA_CHECK(x && y && scale, "fast_add_scaled_norm_quant_int8: null pointer");
  TELA_CHECK(!next_norm || (q_codes && q_scale), "fast_add_scaled_norm_quant_int8: null quant out");
  TELA_CHECK(aligned16(x) && aligned16(y) && aligned16(scale),
             "fast_add_scaled_norm_quant_int8: 16-byte alignment required");
  if (next_norm) TELA_CHECK(aligned16(next_norm) && aligned16(q_codes), "fast_add_scaled_norm_quant_int8: align");
  fast_add_scaled_norm_quant_int8_kernel<<<rows, 128, 0, stream>>>(rows, x, y, scale, next_norm, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t fast_global_attn_workspace_bytes(int max_S, int heads) noexcept {
  const std::size_t slots = std::size_t(k_global_max_splits) * heads * std::max(1, max_S);
  return round_up(slots * k_dec_head_dim * sizeof(float), std::size_t(256)) +
         round_up(slots * sizeof(float), std::size_t(256)) * 2;
}

void launch_fast_global_attn_bf16(const __nv_bfloat16* ring_qkv, int s0, int nrows, int S, int heads,
                                  void* workspace, __nv_bfloat16* ring_attn_out, cudaStream_t stream) {
  TELA_CHECK(ring_qkv && workspace && ring_attn_out, "fast_global_attn: null pointer");
  TELA_CHECK(s0 >= 0 && nrows > 0 && S > 0 && S <= k_global_max_s && S <= nrows && heads > 0,
             "fast_global_attn: invalid dimensions");
  const int splits = std::clamp(div_up(nrows, 256), 1, k_global_max_splits);
  const std::size_t slots = std::size_t(k_global_max_splits) * heads * S;
  auto* base = static_cast<std::byte*>(workspace);
  const std::size_t o_bytes = round_up(slots * k_dec_head_dim * sizeof(float), std::size_t(256));
  const std::size_t ml_bytes = round_up(slots * sizeof(float), std::size_t(256));
  auto* part_o = reinterpret_cast<float*>(base);
  auto* part_m = reinterpret_cast<float*>(base + o_bytes);
  auto* part_l = reinterpret_cast<float*>(base + o_bytes + ml_bytes);
  fast_global_attn_split_kernel<<<dim3(unsigned(splits), unsigned(heads)), 256, 0, stream>>>(
      ring_qkv, s0, nrows, S, heads, splits, part_o, part_m, part_l);
  CUDA_CHECK(cudaGetLastError());
  fast_global_attn_reduce_kernel<<<dim3(unsigned(S), unsigned(heads)), 32, 0, stream>>>(
      part_o, part_m, part_l, s0 + nrows - S, S, heads, splits, ring_attn_out);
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
  const std::size_t total_rc = std::size_t(N) * H * W * C;
  im2col_nhwc_bf16_kernel<<<blocks_for(total_rc, k_threads), k_threads, 0, stream>>>(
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
  if (C_in == 16 && C_out == 3 && aligned16(x)) {
    const std::size_t total_pix = std::size_t(N) * H * W;
    conv2d_3x3_c16_to_c3_nhwc_bf16_kernel<<<blocks_for(total_pix, k_threads), k_threads, 0, stream>>>(
        x, w_oihw, bias, N, H, W, y);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const std::size_t total = std::size_t(N) * H * W * C_out;
  conv2d_3x3_direct_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, w_oihw, bias, N, H, W, C_in, C_out, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_dw_conv2d_3x3_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_c133,
                                    const __nv_bfloat16* bias, int N, int H, int W, int C,
                                    __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(x && w_c133 && y && N > 0 && H > 0 && W > 0 && C > 0, "dw_conv2d_3x3: invalid args");
  if (C == 16 && aligned16(x) && aligned16(y)) {
    const std::size_t total = std::size_t(N) * H * W * 2;
    dw_conv2d_3x3_c16_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        x, w_c133, bias, N, H, W, y);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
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
  if (C % 8 == 0 && aligned16(x) && aligned16(out3) && (!prev2 || aligned16(prev2)) &&
      (!next_prev2 || aligned16(next_prev2))) {
    const int c8 = C / 8;
    const std::size_t total = std::size_t(F) * hw * c8;
    temporal_concat_nhwc_vec8_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(prev2), reinterpret_cast<const uint4*>(x), F, hw, c8,
        reinterpret_cast<uint4*>(out3), reinterpret_cast<uint4*>(next_prev2));
    CUDA_CHECK(cudaGetLastError());
    return;
  }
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

void launch_dw_temporal_mlp_add_c16_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x_dw,
                                              const float* tdw_w, const __nv_bfloat16* pw1_w,
                                              const __nv_bfloat16* pw1_b, const __nv_bfloat16* pw2_w,
                                              const __nv_bfloat16* pw2_b, int F, int hw,
                                              __nv_bfloat16* xf_inout, __nv_bfloat16* next_prev2,
                                              cudaStream_t stream) {
  TELA_CHECK(x_dw && tdw_w && pw1_w && pw2_w && xf_inout && F > 0 && hw > 0, "dw_temporal_mlp_add: invalid args");
  TELA_CHECK(!prev2 || !next_prev2 || prev2 != next_prev2, "dw_temporal_mlp_add: aliasing");
  TELA_CHECK(aligned16(x_dw) && aligned16(xf_inout) && (!prev2 || aligned16(prev2)) &&
                 (!next_prev2 || aligned16(next_prev2)),
             "dw_temporal_mlp_add: 16-byte alignment required");
  const std::size_t total_pix = std::size_t(F) * hw;
  dw_temporal_mlp_add_c16_nhwc_bf16_kernel<<<blocks_for(total_pix, k_threads), k_threads, 0, stream>>>(
      prev2, x_dw, tdw_w, pw1_w, pw1_b, pw2_w, pw2_b, F, hw, xf_inout, next_prev2);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t fast_gn3_workspace_bytes(int F, int hw, int groups) noexcept {
  const int tiles = std::clamp(div_up(hw, 256), 1, k_gn3_max_tiles);
  const std::size_t fg = std::size_t(std::max(1, F)) * std::max(1, groups);
  return round_up(fg * tiles * sizeof(Gn3Partial), std::size_t(256)) +
         round_up(fg * sizeof(float2), std::size_t(256));
}

void launch_fast_group_norm_silu_add_c3_nhwc_bf16(const __nv_bfloat16* x_in, const float* weight,
                                                  const float* bias, __nv_bfloat16* x_inout,
                                                  void* workspace, int F, int hw, int C, int groups,
                                                  float eps, cudaStream_t stream) {
  TELA_CHECK(x_in && x_inout && workspace && F > 0 && hw > 0 && C > 0 && groups > 0, "fast_gn3: invalid args");
  TELA_CHECK(C == groups * 3 && (C == 24 || C == 48), "fast_gn3: requires C in {24,48} with C/G==3");
  TELA_CHECK(aligned16(x_in) && aligned16(x_inout), "fast_gn3: 16-byte alignment required");
  const int tiles = std::clamp(div_up(hw, 256), 1, k_gn3_max_tiles);
  const int c_vec = C / 8;
  const std::size_t fg = std::size_t(F) * groups;
  const std::size_t part_bytes = round_up(fg * tiles * sizeof(Gn3Partial), std::size_t(256));
  auto* base = static_cast<std::byte*>(workspace);
  auto* partials = reinterpret_cast<Gn3Partial*>(base);
  auto* stats = reinterpret_cast<float2*>(base + part_bytes);
  gn3_stats_vec8_kernel<<<dim3(unsigned(tiles), unsigned(F)), k_gn3_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_in), partials, F, hw, c_vec, groups, tiles);
  CUDA_CHECK(cudaGetLastError());
  gn3_finalize_stats_kernel<<<unsigned(fg), 128, 0, stream>>>(partials, stats, tiles, eps);
  CUDA_CHECK(cudaGetLastError());
  gn3_apply_silu_add_vec8_kernel<<<dim3(unsigned(tiles), unsigned(F)), k_gn3_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_in), stats, weight, bias, reinterpret_cast<uint4*>(x_inout), F, hw, c_vec,
      groups, tiles);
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

void launch_pixel_shuffle2_add_rgb_nhwc_bf16(const __nv_bfloat16* x4, const __nv_bfloat16* rgb,
                                             const __nv_bfloat16* rgb_w, const __nv_bfloat16* rgb_b,
                                             int F, int H, int W, int C_out, __nv_bfloat16* out,
                                             cudaStream_t stream) {
  TELA_CHECK(x4 && rgb && rgb_w && out && F > 0 && H > 0 && W > 0 && C_out > 0 && C_out <= 64,
             "pixel_shuffle2_add_rgb: invalid args");
  const std::size_t total_pix = std::size_t(F) * (H * 2) * (W * 2);
  pixel_shuffle2_add_rgb_nhwc_bf16_kernel<<<blocks_for(total_pix, k_threads), k_threads, 0, stream>>>(
      x4, rgb, rgb_w, rgb_b, F, H, W, C_out, out);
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
