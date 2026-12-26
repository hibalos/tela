#pragma once

#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/find_mod.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::linear::nvfp4::detail {

inline constexpr int k_quant_threads = 256;
inline constexpr int k_quant_warps = k_quant_threads / 32;
inline constexpr int k_fast_threads = 512;
inline constexpr int k_fast_warps = k_fast_threads / 32;
inline constexpr unsigned k_all_lanes = 0xffffffffu;

__device__ __forceinline__ float block16_amax(const float (&v)[16], float acc = 0.0f) {
#pragma unroll
  for (int j = 0; j < 16; ++j) acc = fmaxf(acc, fabsf(v[j]));
  return acc;
}

__device__ __forceinline__ void pack_block16_e2m1(const float (&v)[16], std::uint8_t sf_code, float s2,
                                                  std::uint8_t* codes_dst) {
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
  const std::uint32_t w0 = pack_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                             v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  const std::uint32_t w1 = pack_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                                             v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
#else
  std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w0 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv))) << (8 * j);
    w1 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv))) << (8 * j);
  }
#endif
  l2::store_u32x2_cs(codes_dst, make_uint2(w0, w1));
}

__device__ __forceinline__ uint2 encode_block16_e2m1_mse(const float (&v)[16], std::uint8_t sf_code, float s2,
                                                         float& mse_out) {
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
  float q[8];
  const std::uint32_t w0 = pack_and_decode_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                                        v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv, q);
  float mse = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d = fmaf(q[j], eff, -v[j]);
    mse = fmaf(d, d, mse);
  }
  const std::uint32_t w1 = pack_and_decode_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                                                        v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv, q);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d = fmaf(q[j], eff, -v[8 + j]);
    mse = fmaf(d, d, mse);
  }
#else
  std::uint32_t w0 = 0, w1 = 0;
  float mse = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint8_t c0 = encode_e2m1(v[2 * j] * inv);
    const std::uint8_t c1 = encode_e2m1(v[2 * j + 1] * inv);
    const std::uint8_t c2 = encode_e2m1(v[8 + 2 * j] * inv);
    const std::uint8_t c3 = encode_e2m1(v[8 + 2 * j + 1] * inv);
    w0 |= std::uint32_t(pack_e2m1_pair(c0, c1)) << (8 * j);
    w1 |= std::uint32_t(pack_e2m1_pair(c2, c3)) << (8 * j);
    const float d0 = decode_e2m1(c0) * eff - v[2 * j];
    const float d1 = decode_e2m1(c1) * eff - v[2 * j + 1];
    const float d2 = decode_e2m1(c2) * eff - v[8 + 2 * j];
    const float d3 = decode_e2m1(c3) * eff - v[8 + 2 * j + 1];
    mse += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
#endif
  mse_out = mse;
  return make_uint2(w0, w1);
}

__device__ __forceinline__ std::uint8_t quantize_block16_4over6(const float (&v)[16], float s2,
                                                                std::uint8_t* codes_dst) {
  const float blk_max = block16_amax(v);
  const std::uint8_t sf6 = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  const std::uint8_t sf4 = encode_ue4m3(blk_max / (4.0f * s2));
  if (sf4 == sf6) {
    pack_block16_e2m1(v, sf6, s2, codes_dst);
    return sf6;
  }
  float mse6 = 0.0f, mse4 = 0.0f;
  const uint2 pk6 = encode_block16_e2m1_mse(v, sf6, s2, mse6);
  const uint2 pk4 = encode_block16_e2m1_mse(v, sf4, s2, mse4);
  const bool use4 = mse4 < mse6;
  l2::store_u32x2_cs(codes_dst, use4 ? pk4 : pk6);
  return use4 ? sf4 : sf6;
}

template <bool kSearch4Over6>
__device__ __forceinline__ std::uint8_t quantize_block16(const float (&v)[16], float s2, std::uint8_t* codes_dst) {
  if constexpr (kSearch4Over6) {
    return quantize_block16_4over6(v, s2, codes_dst);
  } else {
    const std::uint8_t sf_code = encode_ue4m3(block16_amax(v) / (k_e2m1_max * s2));
    pack_block16_e2m1(v, sf_code, s2, codes_dst);
    return sf_code;
  }
}

__device__ __forceinline__ std::uint16_t pack_e4m3_pair(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
#else
  return static_cast<std::uint16_t>(encode_e4m3(a)) | (static_cast<std::uint16_t>(encode_e4m3(b)) << 8);
#endif
}

__device__ __forceinline__ uint4 pack_e4m3_16(const float (&v)[16], float inv) {
  auto pack4 = [&](int o) {
    return std::uint32_t(pack_e4m3_pair(v[o] * inv, v[o + 1] * inv)) |
           (std::uint32_t(pack_e4m3_pair(v[o + 2] * inv, v[o + 3] * inv)) << 16);
  };
  return make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
}

__device__ __forceinline__ std::uint8_t quantize_block32_mxfp8(const float (&v0)[16], const float (&v1)[16],
                                                               std::uint8_t* codes_dst) {
  const float blk_max = block16_amax(v1, block16_amax(v0));
  if (!(blk_max > 0.0f)) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst), z);
    l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst + 16), z);
    return 127u;
  }
  const std::uint8_t sf = encode_ue8m0_ceil(fmaxf(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
  const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
  const uint4 p0 = pack_e4m3_16(v0, inv);
  const uint4 p1 = pack_e4m3_16(v1, inv);
  l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst), *reinterpret_cast<const float4*>(&p0));
  l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst + 16), *reinterpret_cast<const float4*>(&p1));
  return sf;
}

__device__ __forceinline__ void store_packed_sf2_u16(std::uint8_t sf_code, int b, int k64_blocks2, int row, int rows,
                                                     int s_stride, std::uint16_t* packed_sfs) {
  const auto sf1 = static_cast<std::uint8_t>(__shfl_down_sync(k_all_lanes, static_cast<unsigned>(sf_code), 1));
  if ((threadIdx.x & 1) == 0 && b < k64_blocks2) {
    const int k64 = b >> 1;
    packed_sfs[std::size_t(k64) * s_stride + row] =
        static_cast<std::uint16_t>(sf_code) | (static_cast<std::uint16_t>(sf1) << 8);
    if (row == rows - 1) {
      for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0x7F7Fu;
    }
  }
}

__device__ __forceinline__ void store_packed_sf2_from16(std::uint8_t sf_code, int b16, int k64_blocks2, int row,
                                                        int rows, int s_stride, std::uint16_t* packed_sfs) {
  const auto sf1 = static_cast<std::uint8_t>(__shfl_down_sync(k_all_lanes, static_cast<unsigned>(sf_code), 2));
  if ((b16 & 3) == 0 && (b16 >> 1) < k64_blocks2) {
    const int k64 = b16 >> 2;
    packed_sfs[std::size_t(k64) * s_stride + row] =
        static_cast<std::uint16_t>(sf_code) | (static_cast<std::uint16_t>(sf1) << 8);
    if (row == rows - 1) {
      for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0x7F7Fu;
    }
  }
}

__device__ __forceinline__ void store_packed_sf4(std::uint8_t sf_code, int b, int k64_blocks, int row, int rows,
                                                 int s_stride, std::uint32_t* packed_sfs) {
  const int lane = threadIdx.x & 31, base = lane & ~3;
  const auto s0 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 0));
  const auto s1 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 1));
  const auto s2 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 2));
  const auto s3 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 3));
  if ((lane & 3) == 0 && b < k64_blocks) {
    const int k64 = b >> 2;
    packed_sfs[std::size_t(k64) * s_stride + row] = pack_sf4(s0, s1, s2, s3);
    if (row == rows - 1) {
      for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0u;
    }
  }
}

template <bool kHadamard16>
__device__ __forceinline__ void apply_smooth_hadamard16(float (&a)[8], float (&c)[8],
                                                        const __nv_bfloat16* smooth_scale, int col, float (&v)[16]) {
  if (smooth_scale) {
    float s0[8], s1[8];
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col)), s0);
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col + 8)), s1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      a[j] *= int4::detail::rcp_approx(s0[j]);
      c[j] *= int4::detail::rcp_approx(s1[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = a[j];
    v[j + 8] = c[j];
  }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool kHadamard16, bool kWriteSwiglu = false>
__device__ __forceinline__ void load_block16(Input input, const __nv_bfloat16* x,
                                             const __nv_bfloat16* smooth_scale, __nv_bfloat16* swiglu_out, int row,
                                             int col, int cols, std::uint64_t pf, float (&v)[16]) {
  float a[8], c[8];
  if (input == Input::plain) {
    unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col, pf), a);
    unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col + 8, pf), c);
  } else {
    read_input8(input, x, row, col, cols, a);
    read_input8(input, x, row, col + 8, cols, c);
    if constexpr (kWriteSwiglu) {
      uint4 r0, r1;
      pack_bf16_8(a, r0);
      pack_bf16_8(c, r1);
      l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col),
                         *reinterpret_cast<const float4*>(&r0));
      l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col + 8),
                         *reinterpret_cast<const float4*>(&r1));
    }
  }
  apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
}

struct NormRow {
  __nv_bfloat16* x;
  const __nv_bfloat16* y;
  const float *shift, *scale, *gate;
};

template <bool HasResidual>
__device__ __forceinline__ NormRow make_norm_row(const NormArgs& a, __nv_bfloat16* x, int row, int cols) {
  int mod = 0;
  if ((threadIdx.x & 31) == 0) mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  mod = __shfl_sync(k_all_lanes, mod, 0);
  const std::size_t base = std::size_t(row) * cols, m_off = std::size_t(mod) * a.stride;
  return {x + base, HasResidual ? (a.y + base) : nullptr, a.shift + m_off, a.scale + m_off,
          HasResidual ? (a.gate + m_off) : nullptr};
}

template <bool HasResidual>
__device__ __forceinline__ float load_x_residual_raw16(const NormRow& nr, int col, std::uint64_t pf, uint4& raw0,
                                                       uint4& raw1) {
  float sum_sq = 0.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = col + h * 8;
    uint4 raw = l2::ld_stream_256b<l2::Evict::first>(nr.x + c, pf);
    float hv[8];
    unpack_bf16(raw, hv);
    if constexpr (HasResidual) {
      float yv[8];
      unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(nr.y + c, pf), yv);
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(nr.gate + c));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(nr.gate + c + 4));
      hv[0] = fmaf(yv[0], g0.x, hv[0]); hv[1] = fmaf(yv[1], g0.y, hv[1]);
      hv[2] = fmaf(yv[2], g0.z, hv[2]); hv[3] = fmaf(yv[3], g0.w, hv[3]);
      hv[4] = fmaf(yv[4], g1.x, hv[4]); hv[5] = fmaf(yv[5], g1.y, hv[5]);
      hv[6] = fmaf(yv[6], g1.z, hv[6]); hv[7] = fmaf(yv[7], g1.w, hv[7]);
      pack_bf16_8(hv, raw);
      l2::store_f32x4_cs(reinterpret_cast<float*>(nr.x + c), *reinterpret_cast<const float4*>(&raw));
      unpack_bf16(raw, hv);
    }
    if (h == 0) raw0 = raw;
    else raw1 = raw;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum_sq = fmaf(hv[k], hv[k], sum_sq);
  }
  return sum_sq;
}

template <bool kHadamard16, bool kWriteNormOut, bool kUpdateRaw = false>
__device__ __forceinline__ void norm_raw16(const NormArgs& a, const NormRow& nr, const __nv_bfloat16* smooth_scale,
                                           __nv_bfloat16* norm_out_row, int col, float inv_rms, uint4& raw0,
                                           uint4& raw1, float (&v)[16]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = col + h * 8;
    float hv[8], wv[8];
    unpack_bf16(h == 0 ? raw0 : raw1, hv);
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(a.weight + c)), wv);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(nr.shift + c));
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(nr.shift + c + 4));
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(nr.scale + c));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(nr.scale + c + 4));
    hv[0] = fmaf(hv[0] * inv_rms * wv[0], 1.0f + sc0.x, sh0.x);
    hv[1] = fmaf(hv[1] * inv_rms * wv[1], 1.0f + sc0.y, sh0.y);
    hv[2] = fmaf(hv[2] * inv_rms * wv[2], 1.0f + sc0.z, sh0.z);
    hv[3] = fmaf(hv[3] * inv_rms * wv[3], 1.0f + sc0.w, sh0.w);
    hv[4] = fmaf(hv[4] * inv_rms * wv[4], 1.0f + sc1.x, sh1.x);
    hv[5] = fmaf(hv[5] * inv_rms * wv[5], 1.0f + sc1.y, sh1.y);
    hv[6] = fmaf(hv[6] * inv_rms * wv[6], 1.0f + sc1.z, sh1.z);
    hv[7] = fmaf(hv[7] * inv_rms * wv[7], 1.0f + sc1.w, sh1.w);
    uint4 rounded;
    pack_bf16_8(hv, rounded);
    if constexpr (kWriteNormOut)
      l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out_row + c), *reinterpret_cast<const float4*>(&rounded));
    if constexpr (kUpdateRaw) {
      if (h == 0) raw0 = rounded;
      else raw1 = rounded;
    }
    unpack_bf16(rounded, hv);
    if (smooth_scale) {
      float sv[8];
      unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + c)), sv);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] *= int4::detail::rcp_approx(sv[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
  }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool kHadamard16, bool kWriteAct, bool kIs120a>
__global__ void __launch_bounds__(k_quant_threads, kIs120a ? 2 : 1)
    quantize_activations_slow_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ smooth_scale,
                                     __nv_bfloat16* __restrict__ swiglu_out, std::uint8_t* __restrict__ codes,
                                     std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2, int rows,
                                     int cols, int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    load_block16<kHadamard16, kWriteAct>(input, x, smooth_scale, swiglu_out, row, b * 16, cols, pf, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<k_quant_threads>(row_max, smem));
  if constexpr (kIs120a) kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[row] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      load_block16<kHadamard16, false>(input, x, smooth_scale, nullptr, row, b * 16, cols, pf, v);
      sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

template <bool HasResidual, bool kHadamard16, bool kWriteNormOut, bool kIs120a>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_norm_slow_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                              __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                              std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                              float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem[k_fast_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_fast_threads) {
    uint4 r0, r1;
    sum_sq += load_x_residual_raw16<HasResidual>(nr, b * 16, pf, r0, r1);
  }
  const float inv_rms =
      rsqrtf(kernels::block_reduce_sum<k_fast_threads>(sum_sq, smem) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_fast_threads) {
    uint4 r0 = *reinterpret_cast<const uint4*>(nr.x + b * 16);
    uint4 r1 = *reinterpret_cast<const uint4*>(nr.x + b * 16 + 8);
    float v[16];
    norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 16, inv_rms, r0, r1, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<k_fast_threads>(row_max, smem));
  if constexpr (kIs120a) kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[index] = s2;

  for (int b = tid; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      uint4 r0 = *reinterpret_cast<const uint4*>(nr.x + b * 16);
      uint4 r1 = *reinterpret_cast<const uint4*>(nr.x + b * 16 + 8);
      float v[16];
      norm_raw16<kHadamard16, false>(a, nr, smooth_scale, nullptr, b * 16, inv_rms, r0, r1, v);
      sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16, bool kWriteSwiglu, bool kIs120a>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_mxfp8_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ smooth_scale, __nv_bfloat16* __restrict__ swiglu_out,
                          std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs, int rows, int cols,
                          int s_stride) {
  const int row = blockIdx.x, blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  for (int b = threadIdx.x; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16];
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, b * 32, cols, pf, v0);
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, b * 32 + 16, cols, pf, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, row, rows, s_stride, packed_sfs);
  }
  if constexpr (kIs120a) kernels::pdl_launch_dependents();
}

template <bool HasResidual, bool kHadamard16, bool kWriteNormOut, bool kIs120a>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_norm_mxfp8_slow_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ smooth_scale,
                                    __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                                    std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs, int cols,
                                    int s_stride) {
  __shared__ float smem[k_fast_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks32; b += k_fast_threads) {
    uint4 r0, r1, r2, r3;
    sum_sq += load_x_residual_raw16<HasResidual>(nr, b * 32, pf, r0, r1) +
              load_x_residual_raw16<HasResidual>(nr, b * 32 + 16, pf, r2, r3);
  }
  const float inv_rms = rsqrtf(kernels::block_reduce_sum<k_fast_threads>(sum_sq, smem) / static_cast<float>(cols) + a.eps);
  if constexpr (kIs120a) kernels::pdl_launch_dependents();

  for (int b = tid; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      uint4 r0 = *reinterpret_cast<const uint4*>(nr.x + b * 32);
      uint4 r1 = *reinterpret_cast<const uint4*>(nr.x + b * 32 + 8);
      uint4 r2 = *reinterpret_cast<const uint4*>(nr.x + b * 32 + 16);
      uint4 r3 = *reinterpret_cast<const uint4*>(nr.x + b * 32 + 24);
      float v0[16], v1[16];
      norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 32, inv_rms, r0, r1, v0);
      norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 32 + 16, inv_rms, r2, r3, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
}

using tela::kernels::dispatch_bool;

}
