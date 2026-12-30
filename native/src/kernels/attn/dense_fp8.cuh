#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::attn::detail {

inline constexpr int k_bytes = tile * head_dim;
inline constexpr float k_log2e = 1.4426950408889634f;
inline constexpr float scale_log2 = 0.08838834764831845f * k_log2e;

struct DenseParams {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads, out_heads, kv_heads;
  __nv_bfloat16* out;
  const float* sinks;
  float pv_tau;
  float pv_eps;
  bool reverse_kv;
  std::uint32_t* tile_counter;
  int q_blocks;
  int total_tiles;
  tela::kernels::FastDiv q_blocks_div;
};

struct PvFp8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr int f16_flush_tiles = 4;
  static constexpr float slack = 0.0f, shift = 8.0f, pv_tau = -11.0f;
  static constexpr bool has_tile_v = false, has_f16_buf = true;

  __device__ static std::uint32_t v_dst(int tid) { return ptx::swizzle64(tid >> 2, tid & 3); }

  __device__ static void pack_half0(const float (&t)[8][4], const float (&qs)[2], float ref0, float ref1,
                                    std::uint32_t (&pa)[4], float (&sum)[2]) {
    {
      const float v00 = ptx::ex2(fmaf(t[0][0], qs[0], ref0)), v01 = ptx::ex2(fmaf(t[0][1], qs[0], ref0));
      const float v10 = ptx::ex2(fmaf(t[1][0], qs[0], ref0)), v11 = ptx::ex2(fmaf(t[1][1], qs[0], ref0));
      pa[0] = ptx::pack_e4m3(v00, v01, v10, v11);
      float s = (v00 + v01) + (v10 + v11);
      const float v20 = ptx::ex2(fmaf(t[2][0], qs[0], ref0)), v21 = ptx::ex2(fmaf(t[2][1], qs[0], ref0));
      const float v30 = ptx::ex2(fmaf(t[3][0], qs[0], ref0)), v31 = ptx::ex2(fmaf(t[3][1], qs[0], ref0));
      pa[2] = ptx::pack_e4m3(v20, v21, v30, v31);
      s += v20 + v21;
      s += v30 + v31;
      sum[0] = s;
    }
    {
      const float v02 = ptx::ex2(fmaf(t[0][2], qs[1], ref1)), v03 = ptx::ex2(fmaf(t[0][3], qs[1], ref1));
      const float v12 = ptx::ex2(fmaf(t[1][2], qs[1], ref1)), v13 = ptx::ex2(fmaf(t[1][3], qs[1], ref1));
      pa[1] = ptx::pack_e4m3(v02, v03, v12, v13);
      float s = (v02 + v03) + (v12 + v13);
      const float v22 = ptx::ex2(fmaf(t[2][2], qs[1], ref1)), v23 = ptx::ex2(fmaf(t[2][3], qs[1], ref1));
      const float v32 = ptx::ex2(fmaf(t[3][2], qs[1], ref1)), v33 = ptx::ex2(fmaf(t[3][3], qs[1], ref1));
      pa[3] = ptx::pack_e4m3(v22, v23, v32, v33);
      s += v22 + v23;
      s += v32 + v33;
      sum[1] = s;
    }
  }

  __device__ static void softmax_pv_prepacked(const float (&t)[8][4], const float (&qs)[2], const float (&m)[2],
                                              std::uint32_t v, int lane, float (&l)[2], std::uint32_t (&o16)[16][2],
                                              const std::uint32_t (&pa0)[4], float (&sum)[2]) {
    const float ref0 = shift - m[0], ref1 = shift - m[1];
    const std::uint32_t v_lo = v + ptx::swizzle64(lane & 7, (lane >> 3) & 1) + std::uint32_t((lane >> 4) * 8 * tile);
    const std::uint32_t v_hi = v_lo ^ 32u;
    std::uint32_t pa1[4];
    std::uint32_t b[2][4];
    ptx::ldsm4(b[0], v_lo);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ptx::ldsm4(b[cur ^ 1], v_lo + std::uint32_t((dp + 1) * 16 * tile));
      else ptx::ldsm4(b[cur ^ 1], v_hi);
      ptx::mma_e4m3_f16(o16[2 * dp], pa0, b[cur][0], b[cur][1]);
      if (dp == 0) {
        const float v0 = ptx::ex2(fmaf(t[4][0], qs[0], ref0)), v1 = ptx::ex2(fmaf(t[4][1], qs[0], ref0));
        const float v2 = ptx::ex2(fmaf(t[5][0], qs[0], ref0)), v3 = ptx::ex2(fmaf(t[5][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[0] = ptx::pack_e4m3(v0, v1, v2, v3);
        const float w0 = ptx::ex2(fmaf(t[4][2], qs[1], ref1)), w1 = ptx::ex2(fmaf(t[4][3], qs[1], ref1));
        const float w2 = ptx::ex2(fmaf(t[5][2], qs[1], ref1)), w3 = ptx::ex2(fmaf(t[5][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[1] = ptx::pack_e4m3(w0, w1, w2, w3);
      } else if (dp == 2) {
        const float v0 = ptx::ex2(fmaf(t[6][0], qs[0], ref0)), v1 = ptx::ex2(fmaf(t[6][1], qs[0], ref0));
        const float v2 = ptx::ex2(fmaf(t[7][0], qs[0], ref0)), v3 = ptx::ex2(fmaf(t[7][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[2] = ptx::pack_e4m3(v0, v1, v2, v3);
        const float w0 = ptx::ex2(fmaf(t[6][2], qs[1], ref1)), w1 = ptx::ex2(fmaf(t[6][3], qs[1], ref1));
        const float w2 = ptx::ex2(fmaf(t[7][2], qs[1], ref1)), w3 = ptx::ex2(fmaf(t[7][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[3] = ptx::pack_e4m3(w0, w1, w2, w3);
      }
      ptx::mma_e4m3_f16(o16[2 * dp + 1], pa0, b[cur][2], b[cur][3]);
    }
    l[0] += sum[0];
    l[1] += sum[1];
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ptx::ldsm4(b[cur ^ 1], v_hi + std::uint32_t((dp + 1) * 16 * tile));
      ptx::mma_e4m3_f16(o16[2 * dp], pa1, b[cur][0], b[cur][1]);
      ptx::mma_e4m3_f16(o16[2 * dp + 1], pa1, b[cur][2], b[cur][3]);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands& ops, int h, int dim) {
    return *reinterpret_cast<const float2*>(ops.v_scale + h * head_dim + dim);
  }
};

template <class Pv, int stages>
struct Smem {
  static constexpr int stage = k_bytes + Pv::v_bytes;
  static constexpr int scales = stages * stage;
  static constexpr int per_stage = tile * 8 + (Pv::has_tile_v ? head_dim * 4 : 0);
  static constexpr int bytes = scales + stages * per_stage;
  static constexpr int total_bytes = bytes + (std::is_same_v<Pv, PvFp8> ? 16 : 0);
};

template <class Pv, int warps, int stages>
constexpr int min_ctas = (2 * (Smem<Pv, stages>::total_bytes + 1024) <= 100 * 1024 && 2 * warps <= 8) ? 2 : 1;

// Speculative half-0 pack uses ex2_pinned so ptxas overlaps MUFU.EX2 with row-max SHFL/FMNMX/VOTE
// instead of sinking it past the active/rescale branches; recomputed on the cold rescale path.
__device__ __forceinline__ void scores_and_scale_fp8_spec(std::uint32_t kt, std::uint32_t ks_s,
                                                          const std::uint32_t (&qa)[4][4], const float (&qs)[2],
                                                          const float (&m)[2], int lane, float (&t)[8][4],
                                                          float (&top)[2], std::uint32_t (&pa0)[4], float (&sum0)[2]) {
  const std::uint32_t ks_lane = ks_s + std::uint32_t(16 * (lane & 3));
  const int r = lane & 7, col = lane >> 3;
  const float ref0 = PvFp8::shift - m[0], ref1 = PvFp8::shift - m[1];
  top[0] = top[1] = -3e38f;
  std::uint32_t b[2][4];
  ptx::ldsm4(b[0], kt + ptx::swizzle_xor8(r, col, head_dim));
  float e00 = 0.f, e01 = 0.f, e10 = 0.f, e11 = 0.f;
  float e02 = 0.f, e03 = 0.f, e12 = 0.f, e13 = 0.f;
  float s0_acc = 0.f, s1_acc = 0.f;
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int base_n = grp * 4;
    int s[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, col, head_dim));
      else ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(base_n * 8 + r, 4 + col, head_dim));
      ptx::mma_s8(s[n], qa[0], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(fmaf(t[0][0], qs[0], ref0));
        else if (n == 1) e10 = ptx::ex2_pinned(fmaf(t[1][0], qs[0], ref0));
        else if (n == 2) e02 = ptx::ex2_pinned(fmaf(t[0][2], qs[1], ref1));
        else e12 = ptx::ex2_pinned(fmaf(t[1][2], qs[1], ref1));
      }
      ptx::mma_s8(s[n], qa[1], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(fmaf(t[0][1], qs[0], ref0));
        else if (n == 1) {
          e11 = ptx::ex2_pinned(fmaf(t[1][1], qs[0], ref0));
          pa0[0] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc = (e00 + e01) + (e10 + e11);
        } else if (n == 2) e03 = ptx::ex2_pinned(fmaf(t[0][3], qs[1], ref1));
        else {
          e13 = ptx::ex2_pinned(fmaf(t[1][3], qs[1], ref1));
          pa0[1] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc = (e02 + e03) + (e12 + e13);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, 4 + col, head_dim));
      else if (grp == 0) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(4 * 8 + r, col, head_dim));
      ptx::mma_s8(s[n], qa[2], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(fmaf(t[2][0], qs[0], ref0));
        else if (n == 1) e10 = ptx::ex2_pinned(fmaf(t[3][0], qs[0], ref0));
        else if (n == 2) e02 = ptx::ex2_pinned(fmaf(t[2][2], qs[1], ref1));
        else e12 = ptx::ex2_pinned(fmaf(t[3][2], qs[1], ref1));
      }
      ptx::mma_s8(s[n], qa[3], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(fmaf(t[2][1], qs[0], ref0));
        else if (n == 1) {
          e11 = ptx::ex2_pinned(fmaf(t[3][1], qs[0], ref0));
          pa0[2] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc += e00 + e01;
          s0_acc += e10 + e11;
          sum0[0] = s0_acc;
        } else if (n == 2) e03 = ptx::ex2_pinned(fmaf(t[2][3], qs[1], ref1));
        else {
          e13 = ptx::ex2_pinned(fmaf(t[3][3], qs[1], ref1));
          pa0[3] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc += e02 + e03;
          s1_acc += e12 + e13;
          sum0[1] = s1_acc;
        }
      }
      float4 kq;
      asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
          : "=f"(kq.x), "=f"(kq.y), "=f"(kq.z), "=f"(kq.w)
          : "r"(ks_lane + std::uint32_t((base_n + n) * 64)));
      t[base_n + n][0] = fmaf(ptx::s32_to_f32_biased(s[n][0]), kq.x, kq.y);
      t[base_n + n][1] = fmaf(ptx::s32_to_f32_biased(s[n][1]), kq.z, kq.w);
      t[base_n + n][2] = fmaf(ptx::s32_to_f32_biased(s[n][2]), kq.x, kq.y);
      t[base_n + n][3] = fmaf(ptx::s32_to_f32_biased(s[n][3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[base_n + n][0], t[base_n + n][1]));
      top[1] = fmaxf(top[1], fmaxf(t[base_n + n][2], t[base_n + n][3]));
    }
  }
}

__device__ __forceinline__ void apply_max_rescale(const float (&top)[2], const bool (&up)[2], float (&m)[2],
                                                  float (&l)[2], float (&o)[16][4]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float alpha = up[r] ? ptx::ex2(m[r] - top[r]) : 1.f;
    m[r] = up[r] ? top[r] : m[r];
    l[r] *= alpha;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
  }
}

__device__ __forceinline__ void reduce_top(float (&top)[2], const float (&qs)[2]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
  }
}

__device__ __forceinline__ void process_fp8_tile(std::uint32_t kt, std::uint32_t ks_s, const std::uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float pv_tau, int lane, float (&m)[2],
                                                 float (&l)[2], float (&o)[16][4], std::uint32_t (&o16)[16][2],
                                                 int& acc_n) {
  float t[8][4], top[2], sum0[2];
  std::uint32_t pa0[4];
  scores_and_scale_fp8_spec(kt, ks_s, qa, qs, m, lane, t, top, pa0, sum0);
  reduce_top(top, qs);
  const bool active = __any_sync(0xffffffffu, top[0] > m[0] + pv_tau || top[1] > m[1] + pv_tau);
  if (!active) return;
  const bool up[2] = {top[0] > m[0] + PvFp8::slack, top[1] > m[1] + PvFp8::slack};
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
    if (acc_n > 0) {
      ptx::flush_f16(o16, o);
      acc_n = 0;
    }
    apply_max_rescale(top, up, m, l, o);
    PvFp8::pack_half0(t, qs, PvFp8::shift - m[0], PvFp8::shift - m[1], pa0, sum0);
  }
  PvFp8::softmax_pv_prepacked(t, qs, m, kt + k_bytes, lane, l, o16, pa0, sum0);
  if (++acc_n == PvFp8::f16_flush_tiles) {
    ptx::flush_f16(o16, o);
    acc_n = 0;
  }
}

template <int warps, bool no_unroll_q, bool with_sinks = false>
__device__ __forceinline__ bool load_q_stage(const DenseParams& p, unsigned char* smem, int h, int kv_h, int row0,
                                             int warp, int lane, int gid, std::uint32_t (&qa)[4][4], float (&qs)[2],
                                             float* eff_sink = nullptr) {
  constexpr int block_rows = warps * 16;
  unsigned char* q8 = smem + warp * 16 * head_dim;
  float* qscale = reinterpret_cast<float*>(smem + block_rows * head_dim) + warp * 16;
  float* qsink = reinterpret_cast<float*>(smem + block_rows * head_dim) + block_rows + warp * 16;
  bool any_query = false;
  if (p.ops.q) {
    float km_rot[4] = {0.f, 0.f, 0.f, 0.f};
    float sink_log2 = 0.f;
    const bool use_sinks = with_sinks && (p.sinks != nullptr);
    if (use_sinks) {
      sink_log2 = p.sinks[h] * k_log2e;
      if (p.src.input != Input::centred) {
        const float4 km = *reinterpret_cast<const float4*>(p.ops.k_mean + kv_h * head_dim + 4 * lane);
        km_rot[0] = km.x;
        km_rot[1] = km.y;
        km_rot[2] = km.z;
        km_rot[3] = km.w;
        rotate(km_rot, lane);
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll(no_unroll_q ? 1 : 16)
#endif
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i;
      std::uint32_t word = 0u;
      float qs_i = -1.f;
      if (r < p.rows) {
        qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
        if (qs_i >= 0.f) {
          any_query = true;
          word = *reinterpret_cast<const std::uint32_t*>(p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + 4 * lane);
        }
      }
      *reinterpret_cast<std::uint32_t*>(q8 + ptx::swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) = word;
      if (use_sinks) {
        float dot = 0.f;
        if (qs_i >= 0.f && p.src.input != Input::centred) {
          dot = float(static_cast<std::int8_t>(word & 0xffu)) * km_rot[0] +
                float(static_cast<std::int8_t>((word >> 8) & 0xffu)) * km_rot[1] +
                float(static_cast<std::int8_t>((word >> 16) & 0xffu)) * km_rot[2] +
                float(static_cast<std::int8_t>(word >> 24)) * km_rot[3];
#pragma unroll
          for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        }
        if (lane == 0) qsink[i] = sink_log2 - dot * qs_i;
      }
      if (lane == 0) qscale[i] = qs_i >= 0.f ? fmaxf(qs_i, 1e-30f) : -1.f;
    }
  } else {
    float4 km = make_float4(0.f, 0.f, 0.f, 0.f);
    float sink_log2 = 0.f;
    const bool use_sinks = with_sinks && (p.sinks != nullptr);
    if (use_sinks) {
      sink_log2 = p.sinks[h] * k_log2e;
      if (p.src.input != Input::centred) {
        km = *reinterpret_cast<const float4*>(p.ops.k_mean + kv_h * head_dim + 4 * lane);
      }
    }
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i, e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      const bool live = e >= 0 && e < p.src.queries;
      if (live) {
        any_query = true;
        load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
      }
      if (use_sinks) {
        float dot = 0.f;
        if (live && p.src.input != Input::centred) {
          dot = x[0] * km.x + x[1] * km.y + x[2] * km.z + x[3] * km.w;
#pragma unroll
          for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        }
        if (lane == 0) qsink[i] = sink_log2 - dot * scale_log2;
      }
      rotate(x, lane);
      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<std::uint32_t*>(q8 + ptx::swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) =
          pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      if (lane == 0) qscale[i] = live ? fmaxf(a * (scale_log2 / 127.f), 1e-30f) : -1.f;
    }
  }
  __syncwarp();
  const int row = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
  for (int kc = 0; kc < 4; ++kc)
    ptx::ldsm4(qa[kc], ptx::to_smem(q8) + ptx::swizzle_xor8(row, 2 * kc + (lane >> 4), head_dim));
  qs[0] = qscale[gid];
  qs[1] = qscale[gid + 8];
  if constexpr (with_sinks) {
    if (p.sinks != nullptr && eff_sink != nullptr) {
      eff_sink[0] = qsink[gid];
      eff_sink[1] = qsink[gid + 8];
    }
  } else {
    (void)eff_sink;
  }
  return __syncthreads_or(any_query);
}

bool try_launch_dense_fp8_tma_120a(DenseParams p, cudaStream_t stream);

}  // namespace tela::attn::detail
