#include "models/h3/kernels/dwd_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"

#include <cmath>
#include <cstddef>
#include <numbers>

namespace tela::model::dwd {
namespace {

__device__ __constant__ float k_color_mean[3] = {-0.03f, -0.088f, -0.188f};
__device__ __constant__ float k_color_std[3] = {0.458f, 0.448f, 0.45f};
static_assert(k_rope_theta == 100.f);
__device__ __constant__ float k_rope_inv_freq[8] = {
    1.0f,
    0.5623413251903491f,
    0.31622776601683794f,
    0.17782794100389228f,
    0.1f,
    0.05623413251903491f,
    0.03162277660168379f,
    0.01778279410038923f,
};

__global__ void project_norm_params_kernel(const float* __restrict__ t_emb, const float* __restrict__ weight,
                                           const float* __restrict__ bias, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(bias[col]);
  const float* w_row = weight + std::size_t(col) * k_t_dim;
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    acc = fma(double(tk / (1.f + expf(-tk))), double(w_row[k]), acc);
  }
  out[col] = __double2float_rn(acc);
}

__global__ void expand_permute_kernel(const __nv_bfloat16* __restrict__ src, int n_b, int ph, int pw,
                                      __nv_bfloat16* __restrict__ dst) {
  const int h = ph * 2, w = pw * 2;
  const std::size_t total = std::size_t(n_b) * h * w * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % k_dim);
  std::size_t rem = idx / k_dim;
  const int x = int(rem % w);
  rem /= w;
  const int y = int(rem % h);
  const int t = int(rem / h);
  const std::size_t src_row = (std::size_t(t) * ph + (y >> 1)) * pw + (x >> 1);
  const int src_col = (((y & 1) * 2 + (x & 1)) * k_dim) + d;
  dst[idx] = src[src_row * k_expand_dim + src_col];
}

__global__ void build_block_rope_kernel(int t0, int n_b, int h, int w, int shift_s, int shift_t,
                                        float2* __restrict__ rope) {
  const int tok_rows = n_b * h * w;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (tok_rows + k_global) * k_rope_pairs) return;
  const int row = idx / k_rope_pairs, pair = idx % k_rope_pairs;
  if (row >= tok_rows) {
    rope[idx] = make_float2(1.f, 0.f);
    return;
  }
  const int x = row % w, rem = row / w, y = rem % h, t = t0 + rem / h;
  const int axis = pair / 8, freq_i = pair % 8;
  float coord = 0.f;
  if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
  else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  const float angle = 2.f * std::numbers::pi_v<float> * coord * k_rope_inv_freq[freq_i];
  float s = 0.f, c = 1.f;
  __sincosf(angle, &s, &c);
  rope[idx] = make_float2(c, s);
}

__global__ void split_rms_rope_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope,
                                          int rows, __nv_bfloat16* __restrict__ q_dst,
                                          __nv_bfloat16* __restrict__ k_dst, __nv_bfloat16* __restrict__ v_dst) {
  const int rh = blockIdx.x;
  if (rh >= rows * k_heads) return;
  const int lane = threadIdx.x, row = rh / k_heads, head = rh % k_heads;
  const __nv_bfloat16* base = qkv + std::size_t(row) * k_qkv_dim + std::size_t(head) * (3 * k_head_dim);
  const std::size_t dst_off = std::size_t(rh) * k_head_dim;

  reinterpret_cast<__nv_bfloat162*>(v_dst + dst_off)[lane] =
      reinterpret_cast<const __nv_bfloat162*>(base + 2 * k_head_dim)[lane];

  const float2* rp = rope + std::size_t(row) * k_rope_pairs;
  for (int which = 0; which < 2; ++which) {
    const __nv_bfloat16* src = base + which * k_head_dim;
    __nv_bfloat16* dst = (which == 0 ? q_dst : k_dst) + dst_off;
    const float a = __bfloat162float(src[lane]), b = __bfloat162float(src[lane + 32]);
    float ss = a * a + b * b;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / float(k_head_dim) + k_dec_eps);

    __shared__ float s_val[64];
    s_val[lane] = a * inv;
    s_val[lane + 32] = b * inv;
    __syncwarp();
    float out_lo = s_val[lane], out_hi = s_val[lane + 32];
    if (lane < k_rope_pairs) {
      const float2 cs = rp[lane];
      out_lo = s_val[lane] * cs.x - s_val[lane + k_rope_pairs] * cs.y;
    } else if (lane < 2 * k_rope_pairs) {
      const int p = lane - k_rope_pairs;
      const float2 cs = rp[p];
      out_lo = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    if (lane + 32 < 2 * k_rope_pairs) {
      const int p = lane + 32 - k_rope_pairs;
      const float2 cs = rp[p];
      out_hi = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    dst[lane] = __float2bfloat16_rn(out_lo);
    dst[lane + 32] = __float2bfloat16_rn(out_hi);
    __syncwarp();
  }
}

__global__ void __launch_bounds__(128, 2)
indexed_attn_kernel(const __nv_bfloat16* __restrict__ q_ring, const __nv_bfloat16* __restrict__ k_ring,
                    const __nv_bfloat16* __restrict__ v_ring, const int* __restrict__ q_idx,
                    const int* __restrict__ k_idx, const WindowSpec* __restrict__ descs,
                    const int* __restrict__ tile_win, const int* __restrict__ tile_q0, int total_tiles,
                    __nv_bfloat16* __restrict__ out_ring) {
  namespace ptx = tela::attn::ptx;
  constexpr int k_tile = 64;
  constexpr int k_row_bytes = k_head_dim * 2;
  constexpr int k_half_bytes = k_tile * k_row_bytes;
  constexpr int k_stage_bytes = 2 * k_half_bytes;
  constexpr float k_scale_log2 = 0.125f * 1.4426950408889634f;

  const int tile = blockIdx.x, head = blockIdx.y;
  if (tile >= total_tiles) return;

  const WindowSpec desc = descs[tile_win[tile]];
  const int q0 = tile_q0[tile];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;

  __shared__ __align__(128) unsigned char smem[2 * k_stage_bytes];
  const std::uint32_t base = ptx::to_smem(smem);

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3, c = idx & 7;
    const int ql = q0 + r;
    const bool valid = ql < desc.q_len;
    const std::size_t off = valid ? (std::size_t(q_idx[desc.q_off + ql]) * k_heads + head) * k_head_dim + c * 8 : 0;
    ptx::cp_async16_z(base + ptx::swizzle_xor8(r, c, k_row_bytes), q_ring + off, valid ? 16 : 0);
  }
  ptx::cp_commit();
  ptx::cp_wait<0>();
  __syncthreads();

  std::uint32_t qa[4][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      ptx::ldsm4(qa[kc], base + ptx::swizzle_xor8(warp * 16 + row_in_16, 2 * kc + half, k_row_bytes));
  }
  __syncthreads();

  auto issue_kv = [&](int k0, int st) {
    const std::uint32_t kbase = base + std::uint32_t(st * k_stage_bytes);
    const std::uint32_t vbase = kbase + k_half_bytes;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 3, c = idx & 7;
      const int kl = k0 + r;
      const bool valid = kl < desc.k_len;
      const std::size_t off = valid ? (std::size_t(k_idx[desc.k_off + kl]) * k_heads + head) * k_head_dim + c * 8 : 0;
      const std::uint32_t sw = ptx::swizzle_xor8(r, c, k_row_bytes);
      ptx::cp_async16_z(kbase + sw, k_ring + off, valid ? 16 : 0);
      ptx::cp_async16_z(vbase + sw, v_ring + off, valid ? 16 : 0);
    }
  };

  const int n_tiles = (desc.k_len + k_tile - 1) >> 6;
  if (n_tiles > 0) issue_kv(0, 0);
  ptx::cp_commit();

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  const int k_key_in_16 = (lane >> 4) * 8 + (lane & 7);
  const int k_chunk_half = (lane >> 3) & 1;
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;

#pragma unroll 1
  for (int t = 0; t < n_tiles; ++t) {
    const int cur = t & 1;
    ptx::cp_wait<0>();
    __syncthreads();
    if (t + 1 < n_tiles) issue_kv((t + 1) * k_tile, cur ^ 1);
    ptx::cp_commit();

    const std::uint32_t kbase = base + std::uint32_t(cur * k_stage_bytes);
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        std::uint32_t b[4];
        ptx::ldsm4(b, kbase + ptx::swizzle_xor8(nt2 * 16 + k_key_in_16, 2 * kc + k_chunk_half, k_row_bytes));
        ptx::mma_bf16(s[2 * nt2], qa[kc], b[0], b[1]);
        ptx::mma_bf16(s[2 * nt2 + 1], qa[kc], b[2], b[3]);
      }
    }

    const int k0 = t * k_tile;
    if (k0 + k_tile > desc.k_len) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c0 = k0 + nt * 8 + 2 * t4;
        if (c0 >= desc.k_len) s[nt][0] = s[nt][2] = -INFINITY;
        if (c0 + 1 >= desc.k_len) s[nt][1] = s[nt][3] = -INFINITY;
      }
    }

    ptx::online_softmax_rescale(s, k_scale_log2, m, l, o);

    std::uint32_t pa[4][4];
    float sum[2] = {0.f, 0.f};
    const float ref0 = -m[0], ref1 = -m[1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ptx::pack_p_chunk<ptx::pack_f16>(s, kk, k_scale_log2, ref0, ref1, sum, pa[kk]);
    l[0] += sum[0];
    l[1] += sum[1];

    auto bf16x2_to_f16x2 = [](std::uint32_t u) -> std::uint32_t {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      return ptx::pack_f16(f.x, f.y);
    };
    const std::uint32_t vbase = kbase + k_half_bytes;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        std::uint32_t b[4];
        ptx::ldsm4_t(b, vbase + ptx::swizzle_xor8(16 * kk + v_key_in_16, 2 * dp + v_chunk_half, k_row_bytes));
        ptx::mma_f16(o[2 * dp], pa[kk], bf16x2_to_f16x2(b[0]), bf16x2_to_f16x2(b[1]));
        ptx::mma_f16(o[2 * dp + 1], pa[kk], bf16x2_to_f16x2(b[2]), bf16x2_to_f16x2(b[3]));
      }
    }
  }
  ptx::cp_wait<0>();

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q0 + warp * 16 + gid + 8 * rr;
    if (ql >= desc.q_len) continue;
    const int q_slot = q_idx[desc.q_off + ql];
    const float inv = l[rr] > 0.f ? 1.f / l[rr] : 0.f;
    __nv_bfloat16* dst = out_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

__global__ void unpatchify_rgb_kernel(const __nv_bfloat16* __restrict__ patches, int n_lat, int h, int w, int pt,
                                      std::uint8_t* __restrict__ rgb_out) {
  const int img_h = h * k_patch, img_w = w * k_patch;
  const std::size_t total = std::size_t(n_lat * pt) * img_h * img_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;
  const int px = int(pix % img_w);
  std::size_t rem = pix / img_w;
  const int py = int(rem % img_h), pf = int(rem / img_h);
  const std::size_t row = (std::size_t(pf / pt) * h + (py / k_patch)) * w + (px / k_patch);
  const __nv_bfloat16* pr = patches + row * (3 * pt * k_patch * k_patch);
  std::uint8_t* out = rgb_out + pix * 3;
  for (int c = 0; c < 3; ++c) {
    const int col = (((c * pt + (pf % pt)) * k_patch + (py % k_patch)) * k_patch) + (px % k_patch);
    const float v = fminf(fmaxf(__bfloat162float(pr[col]) * k_color_std[c] + k_color_mean[c], -1.f), 1.f);
    out[c] = std::uint8_t(min(max(int(rintf((v * 0.5f + 0.5f) * 255.f)), 0), 255));
  }
}

}

void project_norm_params(const float* t_emb, const float* weight, const float* bias, float* out,
                         cudaStream_t stream) {
  project_norm_params_kernel<<<blocks_for(2 * k_dit_hidden, 256), 256, 0, stream>>>(t_emb, weight, bias, out);
  CUDA_CHECK(cudaGetLastError());
}

void expand_permute(const __nv_bfloat16* src, int n_b, int ph, int pw, __nv_bfloat16* dst,
                    cudaStream_t stream) {
  if (n_b <= 0 || ph <= 0 || pw <= 0) return;
  const std::size_t total = std::size_t(n_b) * (ph * 2) * (pw * 2) * k_dim;
  expand_permute_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src, n_b, ph, pw, dst);
  CUDA_CHECK(cudaGetLastError());
}

void build_block_rope(int t0, int n_b, int h, int w, int shift_s, int shift_t, float2* rope,
                      cudaStream_t stream) {
  const int total = (n_b * h * w + k_global) * k_rope_pairs;
  if (total <= 0) return;
  build_block_rope_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(t0, n_b, h, w, shift_s, shift_t, rope);
  CUDA_CHECK(cudaGetLastError());
}

void split_rms_rope_qkv(const __nv_bfloat16* qkv, const float2* rope, int rows,
                        __nv_bfloat16* q_dst, __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                        cudaStream_t stream) {
  if (rows <= 0) return;
  split_rms_rope_qkv_kernel<<<rows * k_heads, 32, 0, stream>>>(qkv, rope, rows, q_dst, k_dst, v_dst);
  CUDA_CHECK(cudaGetLastError());
}

void indexed_attend(const __nv_bfloat16* q_ring, const __nv_bfloat16* k_ring,
                    const __nv_bfloat16* v_ring, const int* q_idx, const int* k_idx,
                    const WindowSpec* descs, const int* tile_win, const int* tile_q0,
                    int total_tiles, __nv_bfloat16* out_ring, cudaStream_t stream) {
  if (total_tiles <= 0) return;
  indexed_attn_kernel<<<dim3(total_tiles, k_heads), 128, 0, stream>>>(
      q_ring, k_ring, v_ring, q_idx, k_idx, descs, tile_win, tile_q0, total_tiles, out_ring);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_rgb(const __nv_bfloat16* patches, int n_lat, int h, int w, int pt,
                    std::uint8_t* rgb_out, cudaStream_t stream) {
  if (n_lat <= 0 || h <= 0 || w <= 0 || pt <= 0) return;
  const std::size_t total = std::size_t(n_lat * pt) * (h * k_patch) * (w * k_patch);
  unpatchify_rgb_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(patches, n_lat, h, w, pt, rgb_out);
  CUDA_CHECK(cudaGetLastError());
}

}
