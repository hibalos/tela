#include "core/check.h"
#include "core/perf.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/tma.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/find_mod.cuh"

#include <cuda.h>
#include <cute/arch/mma_sm120.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tela::linear::nvfp4::detail {
namespace {

constexpr int k_bm = 128;
constexpr int k_bn = 256;
constexpr int k_a8_bm = 256;
constexpr int k_a8_bn = 128;
constexpr int k_bk = 128;
constexpr int k_bk_bytes = k_bk / 2;
constexpr int k_stages = 3;
constexpr int k_a8_stages_a = 4;
constexpr int k_a8_stages_b = 3;
constexpr int k_a8_stages_braw = 3;
constexpr int k_a8_stages_be4 = 2;
constexpr int k_threads = 256;
constexpr int k_ws_threads = 384;
constexpr int k_max_branches = 4;

struct SmemMain {
  alignas(128) std::uint8_t A[k_stages][k_bm * k_bk_bytes];
  alignas(128) std::uint8_t B[k_stages][k_bn * k_bk_bytes];
  alignas(128) std::uint32_t sA[k_stages][2][k_bm];
  alignas(128) std::uint32_t sB[k_stages][2][k_bn];
};

struct SmemTmaWsMain {
  alignas(128) std::uint8_t A[k_stages][k_bm * k_bk_bytes];
  alignas(128) std::uint8_t B[k_stages][k_bn * k_bk_bytes];
  alignas(128) std::uint32_t sA[k_stages][2][k_bm];
  alignas(128) std::uint32_t sB[k_stages][2][k_bn];
  alignas(128) std::uint64_t full[k_stages];
  std::uint64_t empty[k_stages];
};

struct SmemA8Main {
  alignas(128) std::uint8_t A[k_a8_stages_a][k_a8_bm * 64];
  alignas(128) std::uint8_t B_e4m3[k_a8_stages_b][k_a8_bn * 64];
  alignas(128) std::uint16_t sA[k_a8_stages_a][k_a8_bm];
  alignas(128) std::uint16_t sB[k_a8_stages_b][k_a8_bn];
};

struct SmemA8WsMain {
  alignas(128) std::uint8_t A[k_a8_stages_a][k_a8_bm * 64];
  alignas(128) std::uint8_t B_e4m3[k_a8_stages_be4][k_a8_bn * 64];
  alignas(128) std::uint8_t B_raw[k_a8_stages_braw][k_a8_bn * 32];
  alignas(128) std::uint16_t sA[k_a8_stages_a][k_a8_bm];
  alignas(128) std::uint32_t sB_raw[k_a8_stages_braw][k_a8_bn];
  alignas(128) std::uint16_t sB[k_a8_stages_be4][k_a8_bn];
  alignas(128) std::uint64_t full_a[k_a8_stages_a];
  std::uint64_t empty_a[k_a8_stages_a];
  std::uint64_t full_braw[k_a8_stages_braw];
  std::uint64_t empty_braw[k_a8_stages_braw];
  std::uint64_t full_b[k_a8_stages_be4];
  std::uint64_t empty_b[k_a8_stages_be4];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[k_bm * (k_bn + 8)];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

union SmemTmaWsUnion {
  SmemTmaWsMain main;
  SmemEpilogue epi;
};

union SmemA8Union {
  SmemA8Main main;
  SmemEpilogue epi;
};

union SmemA8WsUnion {
  SmemA8WsMain main;
  SmemEpilogue epi;
};

constexpr std::size_t k_smem_bytes = sizeof(SmemUnion);
constexpr std::size_t k_smem_tma_ws_bytes = sizeof(SmemTmaWsUnion);
constexpr std::size_t k_smem_a8_bytes = sizeof(SmemA8Union);
constexpr std::size_t k_smem_a8_ws_bytes = sizeof(SmemA8WsUnion);
static_assert(k_smem_bytes == 82944 && k_smem_bytes >= 24576 && k_smem_bytes <= 101376);
static_assert(k_smem_tma_ws_bytes == 83072 && k_smem_tma_ws_bytes <= 101376);
static_assert(k_smem_a8_bytes == 92928 && k_smem_a8_bytes <= 101376);
static_assert(k_smem_a8_ws_bytes == 98560 && k_smem_a8_ws_bytes <= 101376);

struct GemmArgs {
  const std::uint8_t* q_x;
  const std::uint32_t* s_x_u32;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank, grp_n;
  bool m_major;
};

struct GemmA8Args {
  const std::uint8_t* q_x;
  const std::uint16_t* s_x_u16;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank, grp_n;
};

bool make_tma_desc_2d(kernels::tma::TensorMap& desc, const void* ptr, int rows, int row_bytes, int box_cols, int box_rows,
                      CUtensorMapSwizzle swizzle) noexcept {
  return rows > 0 && tela::kernels::tma::make_desc_2d(desc, ptr, static_cast<std::uint64_t>(rows), row_bytes, box_cols,
                                                      box_rows, swizzle);
}

bool make_tma_desc_2d_sw64(kernels::tma::TensorMap& desc, const void* ptr, int rows, int k_bytes, int box_rows) noexcept {
  return make_tma_desc_2d(desc, ptr, rows, k_bytes, k_bk_bytes, box_rows, CU_TENSOR_MAP_SWIZZLE_64B);
}

int pick_fp4_grp_n(int dev, int k, int n_tiles) {
  const int l2_bytes = kernels::device_attr<cudaDevAttrL2CacheSize>(dev);
  if (l2_bytes < (16 << 20)) return 4;
  int g = (l2_bytes < (32 << 20) && k >= 10240) ? 6 : 8;
  if (g >= 8 && n_tiles > g && n_tiles <= 24) {
    const int half_n = (n_tiles + 1) / 2;
    if (std::size_t(half_n) * (k_bn / 2) * std::size_t(k) <= std::size_t(l2_bytes / 2)) g = half_n;
  }
  return g;
}

int pick_a8_grp_n(int dev, int k) {
  const int l2_bytes = kernels::device_attr<cudaDevAttrL2CacheSize>(dev);
  if (l2_bytes < (16 << 20)) return 8;
  return (k >= 10240) ? 12 : 16;
}

using w4a8::detail::map_cta_group;
using w4a8::detail::sync_consumers_256;

using tela::kernels::tma::mbarrier_arrive;
using tela::kernels::tma::mbarrier_arrive_expect_tx;
using tela::kernels::tma::mbarrier_fence_init;
using tela::kernels::tma::mbarrier_init;
using tela::kernels::tma::mbarrier_wait_parity;

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_inc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RegCount));
#endif
}

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_dec() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RegCount));
#endif
}

__device__ __forceinline__ void zero_acc(float (&acc)[4][8][4]) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;
}

template <bool k_dual, class SmemMainT>
__device__ __forceinline__ void zero_fp4_tail_scales(SmemMainT& main, std::uint32_t sa_bytes, std::uint32_t sb_bytes,
                                                     int tid) {
  if ((sa_bytes < static_cast<std::uint32_t>(k_bm * 4) ||
       sb_bytes < static_cast<std::uint32_t>((k_dual ? 128 : k_bn) * 4)) &&
      tid < k_bn) {
#pragma unroll
    for (int s = 0; s < k_stages; ++s) {
      if (tid < k_bm) {
        main.sA[s][0][tid] = 0u;
        main.sA[s][1][tid] = 0u;
      }
      main.sB[s][0][tid] = 0u;
      main.sB[s][1][tid] = 0u;
    }
  }
}

template <bool k_dual, class SmemMainT>
__device__ __forceinline__ void load_fp4_stage0(const SmemMainT& main, int wm, int wn, int a_off0, int b_off0,
                                                int sfa_lane, int sfb_lane, std::uint32_t (&fa)[4][4],
                                                std::uint32_t (&sfa)[4], std::uint32_t (&fb)[4][4],
                                                std::uint32_t (&sfb)[4][2]) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], main.A[0] + a_off0 + mi * 1024);
    sfa[mi] = main.sA[0][0][wm * 64 + mi * 16 + sfa_lane];
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
    int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                              main.B[0] + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
    sfb[ni2][0] = main.sB[0][0][b_base + sfb_lane];
    sfb[ni2][1] = main.sB[0][0][b_base + 8 + sfb_lane];
  }
}

__device__ __forceinline__ void scale_fp4_acc(float (&acc)[4][8][4], const float* x_scale_2, const float* w_scale_2,
                                              int M, int bm, int wm, int gid) {
  const float w_s2 = *w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int gr0 = bm + wm * 64 + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    const float sc0 = (gr0 < M ? x_scale_2[gr0] : 0.0f) * w_s2;
    const float sc1 = (gr1 < M ? x_scale_2[gr1] : 0.0f) * w_s2;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] *= sc0;
      acc[mi][ni][1] *= sc0;
      acc[mi][ni][2] *= sc1;
      acc[mi][ni][3] *= sc1;
    }
  }
}

__device__ __forceinline__ void scale_a8_acc(float (&acc)[4][8][4], float w_s2) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= w_s2;
}

template <bool k_dual>
__device__ __forceinline__ void issue_fp4_tma_stage(SmemTmaWsMain& main, std::uint64_t* mbar,
                                                    const kernels::tma::TensorMap* tma_a, const kernels::tma::TensorMap* tma_b0,
                                                    const kernels::tma::TensorMap* tma_b1,
                                                    const GemmArgs& a, int kt, int st, int bm, int bn, int n_half,
                                                    std::uint32_t sa_bytes, std::uint32_t sb_bytes,
                                                    std::uint32_t stage_tx_bytes, std::uint64_t pol_b) {
  const int k_byte = kt * k_bk_bytes;
  const int k64_0 = kt * 2;
  mbarrier_arrive_expect_tx(mbar, stage_tx_bytes);
  kernels::tma::load_2d(main.A[st], tma_a, mbar, k_byte, bm);
  kernels::tma::load_2d_hint(main.B[st], tma_b0, mbar, k_byte, bn, pol_b);
  if constexpr (k_dual) kernels::tma::load_2d_hint(main.B[st] + 128 * k_bk_bytes, tma_b1, mbar, k_byte, bn, pol_b);
  kernels::tma::load_1d(main.sA[st][0], a.s_x_u32 + w4a8::detail::wide_off(k64_0, a.s_x_stride, bm), sa_bytes, mbar);
  kernels::tma::load_1d(main.sA[st][1], a.s_x_u32 + w4a8::detail::wide_off(k64_0 + 1, a.s_x_stride, bm), sa_bytes, mbar);
  kernels::tma::load_1d(main.sB[st][0], a.s_w_u32 + w4a8::detail::wide_off(k64_0, a.s_w_stride, bn), sb_bytes, mbar);
  kernels::tma::load_1d(main.sB[st][1], a.s_w_u32 + w4a8::detail::wide_off(k64_0 + 1, a.s_w_stride, bn), sb_bytes, mbar);
  if constexpr (k_dual) {
    kernels::tma::load_1d(main.sB[st][0] + 128, a.s_w_u32 + w4a8::detail::wide_off(k64_0, a.s_w_stride, n_half + bn),
                          sb_bytes, mbar);
    kernels::tma::load_1d(main.sB[st][1] + 128,
                          a.s_w_u32 + w4a8::detail::wide_off(k64_0 + 1, a.s_w_stride, n_half + bn), sb_bytes, mbar);
  }
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint32_t sfa,
                                                   std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // SM120/SM121 block-scaled E2M1xE2M1 UE4M3 4X MMA (m16n8k64, tidA=0, tidB=0).
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

template <bool k_dual, int kNextSub, bool kWaitFull = false, class SmemMainT>
__device__ __forceinline__ void mma_fp4_ksub(const SmemMainT& main, int st_load, bool do_load, int wm, int wn,
                                             int a_off_load, int b_off_load, int sfa_lane, int sfb_lane,
                                             float (&acc)[4][8][4], std::uint32_t (&fa)[4][4],
                                             std::uint32_t (&sfa)[4], std::uint32_t (&fb)[4][4],
                                             std::uint32_t (&sfb)[4][2], std::uint64_t* full_nxt = nullptr,
                                             std::uint32_t ph_nxt = 0u) {
  const std::uint8_t* sA = main.A[st_load];
  const std::uint8_t* sB = main.B[st_load];
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int m = (ni2 & 1) ? (3 - mi) : mi;
      mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                         fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
      mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                         fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
      if (ni2 == 3 && do_load) {
        int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + a_off_load + m * 1024);
        sfa[m] = main.sA[st_load][kNextSub][wm * 64 + m * 16 + sfa_lane];
      }
    }
    if constexpr (kWaitFull) {
      if (ni2 == 0 && do_load) mbarrier_wait_parity(full_nxt, ph_nxt);
    }
    if (do_load) {
      const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB + b_off_load + w4a8::detail::b_ni2_delta<k_dual>(ni2));
      sfb[ni2][0] = main.sB[st_load][kNextSub][b_base + sfb_lane];
      sfb[ni2][1] = main.sB[st_load][kNextSub][b_base + 8 + sfb_lane];
    }
  }
}

template <std::uint16_t kBidA, std::uint16_t kBidB>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint32_t sfa,
                                                   std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr std::uint16_t kTid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(kBidA), "h"(kTid), "r"(sfb), "h"(kBidB), "h"(kTid));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ uint2 build_e4m3_lut(float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint16_t e01, e23, e45, e67;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(s * 0.5f), "f"(0.0f));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(s * 1.5f), "f"(s));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e45) : "f"(s * 3.0f), "f"(s * 2.0f));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e67) : "f"(s * 6.0f), "f"(s * 4.0f));
  return make_uint2(std::uint32_t(e01) | (std::uint32_t(e23) << 16),
                    std::uint32_t(e45) | (std::uint32_t(e67) << 16));
#else
  (void)s;
  __trap();
  return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ std::uint32_t prmt_e2m1x8_to_e4m3x8(std::uint32_t w, uint2 lut, std::uint32_t& out_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t shl = w << 4;
  std::uint32_t mag_lo, sgn_lo, out_lo, mag_hi, sgn_hi;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag_lo) : "r"(lut.x), "r"(lut.y), "r"(w & 0x7777u));
  asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(sgn_lo) : "r"(w), "r"(shl));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xF8;" : "=r"(out_lo) : "r"(mag_lo), "r"(sgn_lo));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag_hi) : "r"(lut.x), "r"(lut.y), "r"((w >> 16) & 0x7777u));
  asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(sgn_hi) : "r"(w), "r"(shl));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xF8;" : "=r"(out_hi) : "r"(mag_hi), "r"(sgn_hi));
  return out_lo;
#else
  (void)w; (void)lut;
  out_hi = 0u;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ float2 rescale_sf_half(std::uint16_t sf_pair, std::uint32_t& e_sh_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t sf_h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_h2_u32) : "h"(sf_pair));
  __half2 sf_h2;
  std::memcpy(&sf_h2, &sf_h2_u32, sizeof(sf_h2));
  const float2 f01 = __half22float2(sf_h2);
  const float fmax = fmaxf(f01.x, f01.y);
  const bool nz = (fmax > 0.0f);
  const std::uint32_t t_bits = __float_as_uint(fmax * (k_e2m1_max / k_ue4m3_max));
  const std::uint32_t e_sh = nz ? ((t_bits + 0x7FFFFFu) >> 23) : 127u;
  const float inv_sh = nz ? __uint_as_float((254u - e_sh) << 23) : 0.0f;
  e_sh_out = e_sh;
  return make_float2(f01.x * inv_sh, f01.y * inv_sh);
#else
  (void)sf_pair;
  e_sh_out = 127u;
  __trap();
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ float2 rescale_sf_pair(std::uint32_t sw_raw, std::uint16_t* sb_dst, int row, int b_h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t e_sh = 127u;
  const std::uint16_t sf_pair = static_cast<std::uint16_t>(b_h ? (sw_raw >> 16) : (sw_raw & 0xFFFFu));
  const float2 out = rescale_sf_half(sf_pair, e_sh);
  const std::uint32_t e_hi = __shfl_down_sync(0xffffffffu, e_sh, 1);
  if (b_h == 0) sb_dst[row] = static_cast<std::uint16_t>(e_sh | (e_hi << 8));
  return out;
#else
  (void)sw_raw; (void)sb_dst; (void)row; (void)b_h;
  __trap();
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void store_lut_16(std::uint32_t w0, std::uint32_t w1, uint2 lut, std::uint8_t* dst) {
  uint4 u;
  u.x = prmt_e2m1x8_to_e4m3x8(w0, lut, u.y);
  u.z = prmt_e2m1x8_to_e4m3x8(w1, lut, u.w);
  *reinterpret_cast<uint4*>(dst) = u;
}

template <bool k_dual>
__device__ __forceinline__ int map_n_row_a8(int bn, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r) : (n_half + bn + (r - 64));
  else return bn + r;
}

template <bool k_dual>
__device__ __forceinline__ bool valid_n_row_a8(int bn, int N, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r < n_half) : (bn + (r - 64) < n_half);
  else return (bn + r) < N;
}

template <bool k_dual>
__device__ __forceinline__ int warp_n_base_a8(int wn, int ni) {
  if constexpr (k_dual) return (ni < 4) ? (wn * 32 + ni * 8) : (64 + wn * 32 + (ni - 4) * 8);
  else return wn * 64 + ni * 8;
}

template <bool k_dual>
__device__ __forceinline__ constexpr int b_ni2_delta_a8(int ni2) {
  if constexpr (k_dual) return (ni2 < 2) ? (ni2 * 1024) : (4096 + (ni2 - 2) * 1024);
  else return ni2 * 1024;
}

template <bool k_dual, class SmemA8MainT>
__device__ __forceinline__ void load_a8_stage0(const SmemA8MainT& main, int wm, int wn, int a_off0, int b_off0,
                                               int sfa_lane, int sfb_lane, std::uint32_t (&fa)[4][4],
                                               std::uint32_t (&sfa)[4], std::uint32_t (&fb)[4][4],
                                               std::uint32_t (&sfb)[4][2]) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], main.A[0] + a_off0 + mi * 1024);
    sfa[mi] = main.sA[0][wm * 64 + mi * 16 + sfa_lane];
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int b_base = warp_n_base_a8<k_dual>(wn, ni2 * 2);
    int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                              main.B_e4m3[0] + b_off0 + b_ni2_delta_a8<k_dual>(ni2));
    sfb[ni2][0] = main.sB[0][b_base + sfb_lane];
    sfb[ni2][1] = main.sB[0][b_base + 8 + sfb_lane];
  }
}

template <bool k_dual>
__device__ __forceinline__ void run_a8_mainloop(SmemA8Main& main, const std::uint8_t* q_x,
                                                const std::uint16_t* s_x_u16, const std::uint8_t* q_w,
                                                const std::uint32_t* s_w_u32, int M, int N, int K, int s_x_stride,
                                                int s_w_stride, int bm, int bn, float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1, k_bytes = K >> 1, num_k_tiles = K >> 6;

  const int a_r0 = tid >> 2, a_c = tid & 3;
  const int a_sm0 = int4::detail::swizzle64_offset(a_r0, a_c);
  const int b_r0 = tid >> 1, b_h = tid & 1;
  const int bs8_0a = int4::detail::swizzle64_offset(b_r0, b_h * 2);

  const bool a_v0 = (bm + a_r0) < M;
  const bool a_v1 = (bm + a_r0 + 64) < M;
  const bool a_v2 = (bm + a_r0 + 128) < M;
  const bool a_v3 = (bm + a_r0 + 192) < M;
  const int a_gr0 = min(bm + a_r0, M - 1);
  const int a_gr1 = min(bm + a_r0 + 64, M - 1);
  const int a_gr2 = min(bm + a_r0 + 128, M - 1);
  const int a_gr3 = min(bm + a_r0 + 192, M - 1);
  const bool b_v0 = valid_n_row_a8<k_dual>(bn, N, n_half, b_r0);
  const int b_gr0 = min(map_n_row_a8<k_dual>(bn, n_half, b_r0), N - 1);

  auto issue_a = [&](int kt, int st) {
    const int k_col = kt * 64 + a_c * 16;
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0, q_x + w4a8::detail::wide_off(a_gr0, K, k_col), a_v0);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 4096, q_x + w4a8::detail::wide_off(a_gr1, K, k_col), a_v1);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 8192, q_x + w4a8::detail::wide_off(a_gr2, K, k_col), a_v2);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 12288, q_x + w4a8::detail::wide_off(a_gr3, K, k_col), a_v3);
    if (tid < 32) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      w4a8::detail::cp_async_l2(&main.sA[st][r],
                                s_x_u16 + w4a8::detail::wide_off(kt, s_x_stride, pred ? (bm + r) : 0), pred);
    }
    int4::detail::cp_async_commit();
  };

  auto load_b = [&](int kt, uint4& p0, std::uint32_t& sw_raw) {
    const int k_col = kt * 32 + b_h * 16;
    p0 = b_v0 ? *reinterpret_cast<const uint4*>(q_w + w4a8::detail::wide_off(b_gr0, k_bytes, k_col))
              : make_uint4(0u, 0u, 0u, 0u);
    sw_raw = b_v0 ? *(s_w_u32 + w4a8::detail::wide_off(kt, s_w_stride, b_gr0)) : 0u;
  };

  auto unpack_full = [&](const uint4& p0, std::uint32_t sw_raw, int st_b) {
    const float2 sc0 = rescale_sf_pair(sw_raw, main.sB[st_b], b_r0, b_h);
    store_lut_16(p0.x, p0.y, build_e4m3_lut(sc0.x), main.B_e4m3[st_b] + bs8_0a);
    store_lut_16(p0.z, p0.w, build_e4m3_lut(sc0.y), main.B_e4m3[st_b] + (bs8_0a ^ 16));
  };

  zero_acc(acc);

  uint4 bp0 = make_uint4(0u, 0u, 0u, 0u);
  std::uint32_t sw0 = 0u;

  issue_a(0, 0);
  load_b(0, bp0, sw0);
  if (num_k_tiles > 1) issue_a(1, 1);
  else int4::detail::cp_async_commit();
  if (num_k_tiles > 2) issue_a(2, 2);
  else int4::detail::cp_async_commit();
  unpack_full(bp0, sw0, 0);
  if (num_k_tiles > 1) {
    load_b(1, bp0, sw0);
    unpack_full(bp0, sw0, 1);
  }
  if (num_k_tiles > 2) load_b(2, bp0, sw0);
  int4::detail::cp_async_wait<2>();
  __syncthreads();

  // swizzle64_offset XOR bit 5 (32 B) switches between k_sub=0 [0..31] and k_sub=1 [32..63].
  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      warp_n_base_a8<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  std::uint32_t fa[4][4], fb[4][4];
  std::uint32_t sfa[4];
  std::uint32_t sfb[4][2];
  load_a8_stage0<k_dual>(main, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane, fa, sfa, fb, sfb);

  int st_a = 0;
  int st_b = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_a_nxt = (st_a + 1) & 3;
    const int st_a_iss = (st_a + 3) & 3;
    const int st_b_nxt = (st_b == 2) ? 0 : (st_b + 1);
    const int st_b_iss = (st_b_nxt == 2) ? 0 : (st_b_nxt + 1);
    const std::uint8_t* sA = main.A[st_a];
    const std::uint8_t* sB = main.B_e4m3[st_b];
    std::uint8_t* dstB = main.B_e4m3[st_b_iss];

    if (kt + 3 < num_k_tiles) issue_a(kt + 3, st_a_iss);
    else int4::detail::cp_async_commit();

    float2 sc = make_float2(0.0f, 0.0f);
    uint2 lut = make_uint2(0u, 0u);
    uint4 u = make_uint4(0u, 0u, 0u, 0u);
    const bool has_nxt_ld = (kt + 3 < num_k_tiles);
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 0 && mi == 0) sc = rescale_sf_pair(sw0, main.sB[st_b_iss], b_r0, b_h);
        else if (ni2 == 0 && mi == 2) lut = build_e4m3_lut(sc.x);
        else if (ni2 == 1 && mi == 0) u.x = prmt_e2m1x8_to_e4m3x8(bp0.x, lut, u.y);
        else if (ni2 == 1 && mi == 2) {
          u.z = prmt_e2m1x8_to_e4m3x8(bp0.y, lut, u.w);
          *reinterpret_cast<uint4*>(dstB + bs8_0a) = u;
        }
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + (a_off0 ^ 32) + m * 1024);
        }
      }
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB + (b_off0 ^ 32) + b_ni2_delta_a8<k_dual>(ni2));
    }

    int4::detail::cp_async_wait<2>();
    __syncthreads();
    const std::uint8_t* sA_n = main.A[st_a_nxt];
    const std::uint8_t* sB_n = main.B_e4m3[st_b_nxt];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 0 && mi == 0) lut = build_e4m3_lut(sc.y);
        else if (ni2 == 0 && mi == 2) u.x = prmt_e2m1x8_to_e4m3x8(bp0.z, lut, u.y);
        else if (ni2 == 1 && mi == 0) {
          u.z = prmt_e2m1x8_to_e4m3x8(bp0.w, lut, u.w);
          *reinterpret_cast<uint4*>(dstB + (bs8_0a ^ 16)) = u;
        }
        if (ni2 == 2 && mi == 0 && has_nxt_ld) load_b(kt + 3, bp0, sw0);
        if (ni2 == 3 && kt + 1 < num_k_tiles) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
          sfa[m] = main.sA[st_a_nxt][wm * 64 + m * 16 + sfa_lane];
        }
      }
      if (kt + 1 < num_k_tiles) {
        const int b_base = warp_n_base_a8<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_n + b_off0 + b_ni2_delta_a8<k_dual>(ni2));
        sfb[ni2][0] = main.sB[st_b_nxt][b_base + sfb_lane];
        sfb[ni2][1] = main.sB[st_b_nxt][b_base + 8 + sfb_lane];
      }
    }
    st_a = st_a_nxt;
    st_b = st_b_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();
}

template <bool k_dual, bool k_ws = false>
__device__ __forceinline__ void add_lowrank_a8(std::uint8_t* smem_raw, const __nv_bfloat16* mid,
                                               const __nv_bfloat16* up, int M, int N, int rank, int bm, int bn,
                                               float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1;
  auto* sT = smem_raw;
  auto* sL = sT + k_a8_bm * 64;

  for (int r0 = 0; r0 < rank; r0 += 32) {
    const int r_rem = min(32, rank - r0);
    const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, c4 = idx & 3;
      const int g_row = bm + row;
      const bool pred = (g_row < M) && (c4 < r_chunks);
      int4::detail::cp_async_cg_16(sT + int4::detail::swizzle64_offset(row, c4),
                                   mid + std::size_t(min(g_row, M - 1)) * rank + (pred ? r0 + c4 * 8 : 0), pred);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, c4 = idx & 3;
      const int g_row = map_n_row_a8<k_dual>(bn, n_half, row);
      const bool pred = valid_n_row_a8<k_dual>(bn, N, n_half, row) && (c4 < r_chunks);
      int4::detail::cp_async_cg_16(sL + int4::detail::swizzle64_offset(row, c4),
                                   up + std::size_t(min(g_row, N - 1)) * rank + (pred ? r0 + c4 * 8 : 0), pred);
    }
    int4::detail::cp_async_commit();
    int4::detail::cp_async_wait<0>();
    sync_consumers_256<k_ws>();

    const int k_steps = (r_rem + 15) >> 4;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int br = warp_n_base_a8<k_dual>(wn, ni2 * 2) + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t lb00, lb10, lb01, lb11;
        int4::detail::ldmatrix_x4(lb00, lb10, lb01, lb11,
                                  sL + int4::detail::swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          std::uint32_t a0, a1, a2, a3;
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          int4::detail::ldmatrix_x4(a0, a1, a2, a3, sT + int4::detail::swizzle64_offset(ra, ks * 2 + (lane >> 4)));
          int4::detail::mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                          a0, a1, a2, a3, lb00, lb10);
          int4::detail::mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                          a0, a1, a2, a3, lb01, lb11);
        }
      }
    }
    sync_consumers_256<k_ws>();
  }
}

template <EpilogueKind Epilogue, bool HasBias, bool k_ws = false>
__device__ __forceinline__ void store_epilogue_a8(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                                  const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                                  int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                                  int t4) {
  const int warp = tid >> 5, lane = tid & 31;
  const int n_half = N >> 1;
  if constexpr (Epilogue == EpilogueKind::dual_swiglu) {
    constexpr int kLD = 72;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((wm >> 1) == half_m) {
        const int row_base = (wm & 1) * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int c = wn * 32 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(
                swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]), swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]));
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(
                swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]), swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]));
          }
        }
      }
      sync_consumers_256<k_ws>();
      const int t8 = tid & 7, r_base = tid >> 3;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 32, c = t8 * 8;
        const int g_row = bm + half_m * 128 + r, g_col = bn + c;
        if (g_row < M && g_col < n_half) {
          const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
          l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * n_half + g_col), vo);
        }
      }
      if (half_m == 0) sync_consumers_256<k_ws>();
    }
  } else {
    constexpr int kLD = 136;
    const int warp_n = bn + wn * 64;
    const int t16 = tid & 15, sub = (lane >> 4) & 1;
    const unsigned hmask = sub ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((wm >> 1) == half_m)
        int4::detail::store_plain_smem<kLD, HasBias>(acc, bias, sC, (wm & 1) * 64, warp_n, wn, gid, t4, N);
      sync_consumers_256<k_ws>();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = warp * 2 + sub + it * 16, c = t16 * 8;
        const int g_row = bm + half_m * 128 + r, g_col = bn + c;
        if constexpr (Epilogue == EpilogueKind::gate) {
          int mod = 0;
          if (t16 == 0 && g_row < M)
            mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + g_row);
          mod = __shfl_sync(hmask, mod, sub * 16);
          if (g_row < M && g_col < N) int4::detail::apply_gate_epilogue8(sC + r * kLD + c, gate, g_row, g_col, N, mod);
        } else {
          if (g_row < M && g_col < N) {
            const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
            l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * N + g_col), vo);
          }
        }
      }
      if (half_m == 0) sync_consumers_256<k_ws>();
    }
  }
}

template <EpilogueKind Epilogue, bool HasBias, bool k_ws = false>
__device__ __forceinline__ void store_epilogue(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                               const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                               int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                               int t4) {
  w4a8::detail::store_epilogue_256<Epilogue == EpilogueKind::dual_swiglu, Epilogue == EpilogueKind::gate, HasBias,
                                   false, k_ws>(sC, acc, bias, y, gate, M, N, bm, bn, tid, wm, wn, gid, t4);
}

template <bool IsDualSwiGLU, bool HasBranch, bool DoubleBuf = true, bool k_ws = false>
__device__ __forceinline__ void add_branches(std::uint8_t* smem_raw, const SwiGLUBranch (&branches)[k_max_branches],
                                             int branch_count, int M, int N, int bm, int bn, float (&acc)[4][8][4]) {
  if constexpr (HasBranch)
    w4a8::detail::add_branches_bf16<IsDualSwiGLU, DoubleBuf, k_ws>(smem_raw, branches, branch_count, M, N, bm, bn, acc);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_kernel(TELA_GRID_CONSTANT GemmArgs a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 127) / 128) : ((a.N + k_bn - 1) / k_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  const int total_tiles = m_tiles * n_tiles;
  if (int(blockIdx.x) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;

  const int ab_r0 = tid >> 2;
  const int ab_c = tid & 3;
  const int ab_sm0 = int4::detail::swizzle64_offset(ab_r0, ab_c);
  const bool is_sf_a = tid < 64;
  const bool is_sf_b = (tid >= 64) && (tid < 192);
  const int sa_sub = tid >> 5;
  const int sa_r = (tid & 31) * 4;
  const int t_sb = tid - 64;
  const int sb_sub = t_sb >> 6;
  const int sb_r = (t_sb & 63) * 4;

  // swizzle64_offset XOR bit 5 (32 B) switches between k_sub=0 [0..31] and k_sub=1 [32..63].
  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      w4a8::detail::warp_n_base<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  kernels::pdl_wait();

  for (int cta_id = int(blockIdx.x); cta_id < total_tiles; cta_id += int(gridDim.x)) {
    int tile_m = 0, tile_n = 0;
    if (a.m_major) map_cta_group(cta_id, n_tiles, m_tiles, a.grp_n, tile_n, tile_m);
    else map_cta_group(cta_id, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

    const int bm = tile_m * k_bm;
    const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);

    const bool a_v0 = (bm + ab_r0) < a.M;
    const bool a_v1 = (bm + ab_r0 + 64) < a.M;
    const std::uint8_t* a_row0 = a.q_x + w4a8::detail::wide_off(min(bm + ab_r0, a.M - 1), k_bytes, ab_c * 16);
    const std::uint8_t* a_row1 = a.q_x + w4a8::detail::wide_off(min(bm + ab_r0 + 64, a.M - 1), k_bytes, ab_c * 16);

    const std::uint8_t* b_row[4];
    std::uint32_t b_vmask = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int r = ab_r0 + q * 64;
      if (w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, r)) b_vmask |= (1u << q);
      const int b_gr = min(w4a8::detail::map_n_row<k_dual>(bn, n_half, r), a.N - 1);
      b_row[q] = a.q_w + w4a8::detail::wide_off(b_gr, k_bytes, ab_c * 16);
    }

    const bool sa_row_v = (bm + sa_r) < a.M;
    const int sa_gr = sa_row_v ? (bm + sa_r) : 0;
    const bool sb_row_v = is_sf_b && w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, sb_r);
    const int sb_gr = sb_row_v ? w4a8::detail::map_n_row<k_dual>(bn, n_half, sb_r) : 0;

    auto issue_a = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0, c_valid ? (a_row0 + k_off) : a.q_x, a_v0 && c_valid);
      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0 + 4096, c_valid ? (a_row1 + k_off) : a.q_x, a_v1 && c_valid);
    };
    auto issue_b01 = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0, c_valid ? (b_row[0] + k_off) : a.q_w,
                                ((b_vmask & 1u) != 0u) && c_valid);
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 4096, c_valid ? (b_row[1] + k_off) : a.q_w,
                                ((b_vmask & 2u) != 0u) && c_valid);
    };
    auto issue_b23 = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 8192, c_valid ? (b_row[2] + k_off) : a.q_w,
                                ((b_vmask & 4u) != 0u) && c_valid);
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 12288, c_valid ? (b_row[3] + k_off) : a.q_w,
                                ((b_vmask & 8u) != 0u) && c_valid);
    };
    auto issue_sf_commit = [&](int kt, int st) {
      const int k64_0 = kt * 2;
      const bool has_k64_1 = (k64_0 + 1) < num_k64;
      if (is_sf_a) {
        const bool pred = sa_row_v && (sa_sub == 0 || has_k64_1);
        const int k64 = pred ? (k64_0 + sa_sub) : 0;
        w4a8::detail::cp_async_l2(&sm.main.sA[st][sa_sub][sa_r],
                                  a.s_x_u32 + w4a8::detail::wide_off(k64, a.s_x_stride, pred ? sa_gr : 0), pred);
      } else if (is_sf_b) {
        const bool pred = sb_row_v && (sb_sub == 0 || has_k64_1);
        const int k64 = pred ? (k64_0 + sb_sub) : 0;
        w4a8::detail::cp_async_l2(&sm.main.sB[st][sb_sub][sb_r],
                                  a.s_w_u32 + w4a8::detail::wide_off(k64, a.s_w_stride, pred ? sb_gr : 0), pred);
      }
      int4::detail::cp_async_commit();
    };
    auto issue_tile = [&](int kt, int st) {
      issue_a(kt, st);
      issue_b01(kt, st);
      issue_b23(kt, st);
      issue_sf_commit(kt, st);
    };

    float acc[4][8][4];
    zero_acc(acc);

    issue_tile(0, 0);
    if (num_k_tiles > 1) issue_tile(1, 1);
    else int4::detail::cp_async_commit();
    int4::detail::cp_async_wait<1>();
    __syncthreads();

    std::uint32_t fa[4][4], fb[4][4];
    std::uint32_t sfa[4];
    std::uint32_t sfb[4][2];
    load_fp4_stage0<k_dual>(sm.main, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane, fa, sfa, fb, sfb);

    int st = 0;
#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
      const int st_nxt = (st == 2) ? 0 : (st + 1);
      const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
      const bool has_k2 = (kt + 2 < num_k_tiles);

      const std::uint8_t* sA_ptr = sm.main.A[st];
      const std::uint8_t* sB_ptr = sm.main.B[st];

#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int n0 = ni2 * 2;
        const int n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
          mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
          if (mi == 0) {
            if (ni2 == 0 && has_k2) issue_a(kt + 2, st_iss);
            else if (ni2 == 1 && has_k2) issue_b01(kt + 2, st_iss);
            else if (ni2 == 2 && has_k2) issue_b23(kt + 2, st_iss);
            else if (ni2 == 3) {
              if (has_k2) issue_sf_commit(kt + 2, st_iss);
              else int4::detail::cp_async_commit();
            }
          }
          if (ni2 == 3) {
            int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_ptr + (a_off0 ^ 32) + m * 1024);
            sfa[m] = sm.main.sA[st][1][wm * 64 + m * 16 + sfa_lane];
          }
        }
        const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_ptr + (b_off0 ^ 32) + w4a8::detail::b_ni2_delta<k_dual>(ni2));
        sfb[ni2][0] = sm.main.sB[st][1][b_base + sfb_lane];
        sfb[ni2][1] = sm.main.sB[st][1][b_base + 8 + sfb_lane];
      }

      int4::detail::cp_async_wait<1>();
      __syncthreads();
      mma_fp4_ksub<k_dual, 0>(sm.main, st_nxt, kt + 1 < num_k_tiles, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane, acc,
                              fa, sfa, fb, sfb);
      st = st_nxt;
    }
    int4::detail::cp_async_wait<0>();
    __syncthreads();

    scale_fp4_acc(acc, a.x_scale_2, a.w_scale_2, a.M, bm, wm, gid);
    if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
      w4a8::detail::add_svd_r32<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);
    add_branches<k_dual, HasBranch>(smem_raw, a.branches, a.branch_count, a.M, a.N, bm, bn, acc);

    store_epilogue<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
    if (cta_id + int(gridDim.x) < total_tiles) __syncthreads();
  }
  kernels::pdl_launch_dependents();
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_ws_threads, 1)
    nvfp4_gemm_tma_ws_kernel(TELA_GRID_CONSTANT kernels::tma::TensorMap tma_a, TELA_GRID_CONSTANT kernels::tma::TensorMap tma_b0,
                             TELA_GRID_CONSTANT kernels::tma::TensorMap tma_b1, TELA_GRID_CONSTANT GemmArgs a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemTmaWsUnion& sm = *reinterpret_cast<SmemTmaWsUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 127) / 128) : ((a.N + k_bn - 1) / k_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  int tile_m = 0, tile_n = 0;
  map_cta_group(blockIdx.x, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

  const int bm = tile_m * k_bm;
  const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_k_tiles = a.K / k_bk;

  // Clamp 1D TMA scale loads to active view rows so slice_rows views never read past block_scale.
  const int sa_limit = min(a.s_x_stride, scale_row_stride(a.M));
  const int sb_limit = min(a.s_w_stride, scale_row_stride(a.N));
  const std::uint32_t sa_bytes = static_cast<std::uint32_t>(min(k_bm, sa_limit - bm)) * 4u;
  const std::uint32_t sb_bytes =
      k_dual ? static_cast<std::uint32_t>(min(128, n_half - bn)) * 4u
             : static_cast<std::uint32_t>(min(k_bn, sb_limit - bn)) * 4u;
  const std::uint32_t stage_tx_bytes =
      static_cast<std::uint32_t>(k_bm * k_bk_bytes + k_bn * k_bk_bytes) + 2u * sa_bytes + (k_dual ? 4u : 2u) * sb_bytes;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < k_stages; ++s) {
      mbarrier_init(&sm.main.full[s], 1);
      mbarrier_init(&sm.main.empty[s], k_threads);
    }
    mbarrier_fence_init();
  }
  zero_fp4_tail_scales<k_dual>(sm.main, sa_bytes, sb_bytes, tid);
  __syncthreads();
  kernels::pdl_wait();

  if (warp >= 8) {
    warpgroup_reg_dec<40>();
    if (warp == 8 && lane == 0) {
      const std::uint64_t pol_b = l2::policy<l2::Evict::last>();
      int st = 0;
      std::uint32_t ph = 0u;
#pragma unroll 1
      for (int kt = 0; kt < num_k_tiles; ++kt) {
        if (kt >= k_stages) mbarrier_wait_parity(&sm.main.empty[st], ph ^ 1u);
        issue_fp4_tma_stage<k_dual>(sm.main, &sm.main.full[st], &tma_a, &tma_b0, &tma_b1, a, kt, st, bm, bn, n_half,
                                    sa_bytes, sb_bytes, stage_tx_bytes, pol_b);
        if (++st == k_stages) {
          st = 0;
          ph ^= 1u;
        }
      }
    }
    return;
  }

  warpgroup_reg_inc<224>();
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  float acc[4][8][4];
  zero_acc(acc);

  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      w4a8::detail::warp_n_base<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  std::uint32_t fa[4][4], fb[4][4];
  std::uint32_t sfa[4];
  std::uint32_t sfb[4][2];

  mbarrier_wait_parity(&sm.main.full[0], 0u);
  load_fp4_stage0<k_dual>(sm.main, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane, fa, sfa, fb, sfb);

  int st = 0;
  std::uint32_t ph = 0u;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const std::uint32_t ph_nxt = ph ^ ((st == 2) ? 1u : 0u);

    mma_fp4_ksub<k_dual, 1>(sm.main, st, true, wm, wn, a_off0 ^ 32, b_off0 ^ 32, sfa_lane, sfb_lane, acc, fa, sfa, fb,
                            sfb);
    mbarrier_arrive(&sm.main.empty[st]);
    mma_fp4_ksub<k_dual, 0, true>(sm.main, st_nxt, kt + 1 < num_k_tiles, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane,
                                  acc, fa, sfa, fb, sfb, &sm.main.full[st_nxt], ph_nxt);
    st = st_nxt;
    ph = ph_nxt;
  }
  sync_consumers_256<true>();

  scale_fp4_acc(acc, a.x_scale_2, a.w_scale_2, a.M, bm, wm, gid);
  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    w4a8::detail::add_svd_r32<k_dual, true>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);
  add_branches<k_dual, HasBranch, true, true>(smem_raw, a.branches, a.branch_count, a.M, a.N, bm, bn, acc);
  store_epilogue<Epilogue, HasBias, true>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
  kernels::pdl_launch_dependents();
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_threads, 1) nvfp4a8_gemm_kernel(TELA_GRID_CONSTANT GemmA8Args a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8Union& sm = *reinterpret_cast<SmemA8Union*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 63) / 64) : ((a.N + k_a8_bn - 1) / k_a8_bn);
  const int m_tiles = (a.M + k_a8_bm - 1) / k_a8_bm;
  int tile_m = 0, tile_n = 0;
  map_cta_group(blockIdx.x, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

  const int bm = tile_m * k_a8_bm;
  const int bn = k_dual ? (tile_n * 64) : (tile_n * k_a8_bn);
  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<1>();

  kernels::pdl_wait();

  float acc[4][8][4];
  run_a8_mainloop<k_dual>(sm.main, a.q_x, a.s_x_u16, a.q_w, a.s_w_u32, a.M, a.N, a.K, a.s_x_stride, a.s_w_stride, bm,
                          bn, acc);

  scale_a8_acc(acc, *a.w_scale_2);

  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    add_lowrank_a8<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, k_default_rank, bm, bn, acc);
  if constexpr (HasBranch) {
#pragma unroll 1
    for (int bi = 0; bi < a.branch_count; ++bi) {
      const auto& br = a.branches[bi];
      add_lowrank_a8<k_dual>(smem_raw, br.mid, br.up, a.M, a.N, br.rank, bm, bn, acc);
    }
  }

  store_epilogue_a8<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
  kernels::pdl_launch_dependents();
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_ws_threads, 1)
    nvfp4a8_gemm_ws_kernel(TELA_GRID_CONSTANT kernels::tma::TensorMap tma_a, TELA_GRID_CONSTANT kernels::tma::TensorMap tma_b0,
                           TELA_GRID_CONSTANT kernels::tma::TensorMap tma_b1, TELA_GRID_CONSTANT GemmA8Args a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8WsUnion& sm = *reinterpret_cast<SmemA8WsUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 63) / 64) : ((a.N + k_a8_bn - 1) / k_a8_bn);
  const int m_tiles = (a.M + k_a8_bm - 1) / k_a8_bm;
  int tile_m = 0, tile_n = 0;
  map_cta_group(blockIdx.x, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

  const int bm = tile_m * k_a8_bm;
  const int bn = k_dual ? (tile_n * 64) : (tile_n * k_a8_bn);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_k_tiles = a.K >> 6;

  // Clamp 1D TMA scale loads to active view rows so slice_rows views never read past block_scale.
  const int sa_limit = min(a.s_x_stride, mxfp8_scale_stride(a.M));
  const int sb_limit = min(a.s_w_stride, scale_row_stride(a.N));
  const std::uint32_t sa_bytes = static_cast<std::uint32_t>(min(k_a8_bm, sa_limit - bm)) * 2u;
  const std::uint32_t sb_bytes =
      k_dual ? static_cast<std::uint32_t>(min(64, n_half - bn)) * 4u
             : static_cast<std::uint32_t>(min(k_a8_bn, sb_limit - bn)) * 4u;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < k_a8_stages_a; ++s) {
      mbarrier_init(&sm.main.full_a[s], 1);
      mbarrier_init(&sm.main.empty_a[s], k_threads);
    }
#pragma unroll
    for (int s = 0; s < k_a8_stages_braw; ++s) {
      mbarrier_init(&sm.main.full_braw[s], 1);
      mbarrier_init(&sm.main.empty_braw[s], 64);
    }
#pragma unroll
    for (int s = 0; s < k_a8_stages_be4; ++s) {
      mbarrier_init(&sm.main.full_b[s], 64);
      mbarrier_init(&sm.main.empty_b[s], k_threads);
    }
    mbarrier_fence_init();
  }
  if (sa_bytes < static_cast<std::uint32_t>(k_a8_bm * 2) && tid < k_a8_bm) {
#pragma unroll
    for (int s = 0; s < k_a8_stages_a; ++s) sm.main.sA[s][tid] = 0u;
  }
  if (sb_bytes < static_cast<std::uint32_t>((k_dual ? 64 : k_a8_bn) * 4) && tid < k_a8_bn) {
#pragma unroll
    for (int s = 0; s < k_a8_stages_braw; ++s) sm.main.sB_raw[s][tid] = 0u;
  }
  __syncthreads();
  kernels::pdl_wait();

  if (warp >= 8) {
    warpgroup_reg_dec<48>();
    if (warp == 8) {
      if (lane == 0) {
        const std::uint32_t a_tx_bytes = static_cast<std::uint32_t>(k_a8_bm * 64) + sa_bytes;
        const std::uint32_t braw_tx_bytes = static_cast<std::uint32_t>(k_a8_bn * 32) + (k_dual ? 2u : 1u) * sb_bytes;
        int st_r = 0;
        std::uint32_t ph_r = 0u;
#pragma unroll 1
        for (int kt = 0; kt < num_k_tiles; ++kt) {
          if (kt >= k_a8_stages_braw) mbarrier_wait_parity(&sm.main.empty_braw[st_r], ph_r ^ 1u);
          mbarrier_arrive_expect_tx(&sm.main.full_braw[st_r], braw_tx_bytes);
          if constexpr (k_dual) {
            kernels::tma::load_2d(sm.main.B_raw[st_r], &tma_b0, &sm.main.full_braw[st_r], kt * 32, bn);
            kernels::tma::load_2d(sm.main.B_raw[st_r] + 64 * 32, &tma_b1, &sm.main.full_braw[st_r], kt * 32, bn);
            kernels::tma::load_1d(sm.main.sB_raw[st_r], a.s_w_u32 + w4a8::detail::wide_off(kt, a.s_w_stride, bn),
                                  sb_bytes, &sm.main.full_braw[st_r]);
            kernels::tma::load_1d(sm.main.sB_raw[st_r] + 64,
                                  a.s_w_u32 + w4a8::detail::wide_off(kt, a.s_w_stride, n_half + bn), sb_bytes,
                                  &sm.main.full_braw[st_r]);
          } else {
            kernels::tma::load_2d(sm.main.B_raw[st_r], &tma_b0, &sm.main.full_braw[st_r], kt * 32, bn);
            kernels::tma::load_1d(sm.main.sB_raw[st_r], a.s_w_u32 + w4a8::detail::wide_off(kt, a.s_w_stride, bn),
                                  sb_bytes, &sm.main.full_braw[st_r]);
          }
          if (++st_r == k_a8_stages_braw) {
            st_r = 0;
            ph_r ^= 1u;
          }

          const int st_a = kt & 3;
          if (kt >= k_a8_stages_a) mbarrier_wait_parity(&sm.main.empty_a[st_a], ((kt >> 2) ^ 1) & 1);
          mbarrier_arrive_expect_tx(&sm.main.full_a[st_a], a_tx_bytes);
          kernels::tma::load_2d(sm.main.A[st_a], &tma_a, &sm.main.full_a[st_a], kt * 64, bm);
          kernels::tma::load_1d(sm.main.sA[st_a], a.s_x_u16 + w4a8::detail::wide_off(kt, a.s_x_stride, bm), sa_bytes,
                                &sm.main.full_a[st_a]);
        }
      }
      return;
    }
    if (warp > 10) return;

    const int u_tid = tid - 288;
    const int bs8_0 = int4::detail::swizzle64_offset(u_tid, 0);

    auto unpack_one = [&](const uint4& lo, const uint4& hi, std::uint32_t sw, std::uint8_t* dstB,
                          std::uint16_t* dstSB, int row, int off) {
      std::uint32_t e_lo = 127u, e_hi = 127u;
      const float2 sc_lo = rescale_sf_half(static_cast<std::uint16_t>(sw & 0xFFFFu), e_lo);
      const float2 sc_hi = rescale_sf_half(static_cast<std::uint16_t>(sw >> 16), e_hi);
      dstSB[row] = static_cast<std::uint16_t>(e_lo | (e_hi << 8));
      store_lut_16(lo.x, lo.y, build_e4m3_lut(sc_lo.x), dstB + off);
      store_lut_16(lo.z, lo.w, build_e4m3_lut(sc_lo.y), dstB + (off ^ 16));
      store_lut_16(hi.x, hi.y, build_e4m3_lut(sc_hi.x), dstB + (off ^ 32));
      store_lut_16(hi.z, hi.w, build_e4m3_lut(sc_hi.y), dstB + (off ^ 48));
    };

    int st_r = 0;
    std::uint32_t ph_r = 0u;
#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
      mbarrier_wait_parity(&sm.main.full_braw[st_r], ph_r);
      const std::uint8_t* raw0 = sm.main.B_raw[st_r] + u_tid * 32;
      const std::uint8_t* raw1 = raw0 + 64 * 32;
      const uint4 lo0 = *reinterpret_cast<const uint4*>(raw0);
      const uint4 hi0 = *reinterpret_cast<const uint4*>(raw0 + 16);
      const std::uint32_t sw0 = sm.main.sB_raw[st_r][u_tid];
      const uint4 lo1 = *reinterpret_cast<const uint4*>(raw1);
      const uint4 hi1 = *reinterpret_cast<const uint4*>(raw1 + 16);
      const std::uint32_t sw1 = sm.main.sB_raw[st_r][u_tid + 64];
      mbarrier_arrive(&sm.main.empty_braw[st_r]);

      const int st_b = kt & 1;
      if (kt >= k_a8_stages_be4) mbarrier_wait_parity(&sm.main.empty_b[st_b], ((kt >> 1) ^ 1) & 1);
      std::uint8_t* dstB = sm.main.B_e4m3[st_b];
      std::uint16_t* dstSB = sm.main.sB[st_b];
      unpack_one(lo0, hi0, sw0, dstB, dstSB, u_tid, bs8_0);
      unpack_one(lo1, hi1, sw1, dstB, dstSB, u_tid + 64, bs8_0 + 4096);
      mbarrier_arrive(&sm.main.full_b[st_b]);

      if (++st_r == k_a8_stages_braw) {
        st_r = 0;
        ph_r ^= 1u;
      }
    }
    return;
  }

  warpgroup_reg_inc<224>();
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  float acc[4][8][4];
  zero_acc(acc);

  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      warp_n_base_a8<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  std::uint32_t fa[4][4], fb[4][4];
  std::uint32_t sfa[4];
  std::uint32_t sfb[4][2];

  mbarrier_wait_parity(&sm.main.full_a[0], 0u);
  mbarrier_wait_parity(&sm.main.full_b[0], 0u);
  load_a8_stage0<k_dual>(sm.main, wm, wn, a_off0, b_off0, sfa_lane, sfb_lane, fa, sfa, fb, sfb);

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_a = kt & 3;
    const int st_a_nxt = (kt + 1) & 3;
    const std::uint32_t ph_a_nxt = ((kt + 1) >> 2) & 1;
    const int st_b = kt & 1;
    const int st_b_nxt = (kt + 1) & 1;
    const std::uint32_t ph_b_nxt = ((kt + 1) >> 1) & 1;
    const std::uint8_t* sA = sm.main.A[st_a];
    const std::uint8_t* sB = sm.main.B_e4m3[st_b];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + (a_off0 ^ 32) + m * 1024);
        }
      }
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB + (b_off0 ^ 32) + b_ni2_delta_a8<k_dual>(ni2));
    }

    mbarrier_arrive(&sm.main.empty_a[st_a]);
    mbarrier_arrive(&sm.main.empty_b[st_b]);

    const bool has_nxt = (kt + 1 < num_k_tiles);
    const std::uint8_t* sA_n = sm.main.A[st_a_nxt];
    const std::uint8_t* sB_n = sm.main.B_e4m3[st_b_nxt];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
      if (ni2 == 3 && has_nxt) mbarrier_wait_parity(&sm.main.full_a[st_a_nxt], ph_a_nxt);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 3 && has_nxt) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
          sfa[m] = sm.main.sA[st_a_nxt][wm * 64 + m * 16 + sfa_lane];
        }
      }
      if (ni2 == 0 && has_nxt) mbarrier_wait_parity(&sm.main.full_b[st_b_nxt], ph_b_nxt);
      if (has_nxt) {
        const int b_base = warp_n_base_a8<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_n + b_off0 + b_ni2_delta_a8<k_dual>(ni2));
        sfb[ni2][0] = sm.main.sB[st_b_nxt][b_base + sfb_lane];
        sfb[ni2][1] = sm.main.sB[st_b_nxt][b_base + 8 + sfb_lane];
      }
    }
  }
  sync_consumers_256<true>();

  scale_a8_acc(acc, *a.w_scale_2);

  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    add_lowrank_a8<k_dual, true>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, k_default_rank, bm, bn, acc);
  if constexpr (HasBranch) {
#pragma unroll 1
    for (int bi = 0; bi < a.branch_count; ++bi) {
      const auto& br = a.branches[bi];
      add_lowrank_a8<k_dual, true>(smem_raw, br.mid, br.up, a.M, a.N, br.rank, bm, bn, acc);
    }
  }

  store_epilogue_a8<Epilogue, HasBias, true>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid,
                                             t4);
  kernels::pdl_launch_dependents();
}

void note_tma_fallback(const char* reason) {
  static std::once_flag once;
  std::call_once(once, [reason]() { perf::state().note("nvfp4_tma_fallback", reason); });
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, int s_x_stride, cudaStream_t stream,
                  Path path, const SwiGLUBranch* branches = nullptr, int branch_count = 0) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  const bool pdl = kernels::device_supports_pdl();
  const int s_w_stride = scale_row_stride(w.scale_stride > 0 ? w.scale_stride : w.rows);

  if (path == Path::w4a8) {
    const int m_tiles = (x.rows + k_a8_bm - 1) / k_a8_bm;
    const int n_tiles = k_dual ? (((w.rows / 2) + 63) / 64) : ((w.rows + k_a8_bn - 1) / k_a8_bn);
    const int grid = m_tiles * n_tiles;
    if (grid <= 0) return;
    GemmA8Args args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint16_t*>(x.block_scale),
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride, s_w_stride, w.rank,
        0,
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];

    const bool smem_ok = kernels::device_smem_per_block_optin() >= int(k_smem_a8_ws_bytes);
    if (smem_ok) {
      const int k_bytes = w.cols >> 1;
      kernels::tma::TensorMap tma_a{}, tma_b0{}, tma_b1{};
      bool tma_ok = make_tma_desc_2d_sw64(tma_a, x.codes, x.rows, w.cols, k_a8_bm);
      if constexpr (k_dual) {
        const int n_half = w.rows >> 1;
        tma_ok = tma_ok &&
                 make_tma_desc_2d(tma_b0, w.codes, n_half, k_bytes, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE) &&
                 make_tma_desc_2d(tma_b1, static_cast<const std::uint8_t*>(w.codes) + std::size_t(n_half) * k_bytes,
                                  n_half, k_bytes, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE);
      } else {
        tma_ok = tma_ok && make_tma_desc_2d(tma_b0, w.codes, w.rows, k_bytes, 32, k_a8_bn, CU_TENSOR_MAP_SWIZZLE_NONE);
      }
      if (tma_ok) {
        const int dev =
            kernels::configure_smem<nvfp4a8_gemm_ws_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_a8_ws_bytes));
        args.grp_n = pick_a8_grp_n(dev, w.cols);
        CUDA_CHECK(kernels::pdl_launch(nvfp4a8_gemm_ws_kernel<Epilogue, HasBias, HasBranch>, dim3(grid),
                                       dim3(k_ws_threads), k_smem_a8_ws_bytes, stream, pdl, tma_a, tma_b0, tma_b1,
                                       args));
        return;
      }
      note_tma_fallback("w4a8_tma_desc_failed");
    } else {
      note_tma_fallback("w4a8_smem_insufficient");
    }
    const int dev = kernels::configure_smem<nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_a8_bytes));
    args.grp_n = pick_a8_grp_n(dev, w.cols);
    CUDA_CHECK(kernels::pdl_launch(nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_a8_bytes, stream, pdl, args));
  } else {
    const int m_tiles = (x.rows + k_bm - 1) / k_bm;
    const int n_tiles = k_dual ? (((w.rows / 2) + 127) / 128) : ((w.rows + k_bn - 1) / k_bn);
    const int total_tiles = m_tiles * n_tiles;
    if (total_tiles <= 0) return;
    GemmArgs args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale,
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride, s_w_stride, w.rank,
        0, false,
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];

    if ((w.cols % k_bk) == 0) {
      if (kernels::device_smem_per_block_optin() >= int(k_smem_tma_ws_bytes)) {
        const int k_bytes = w.cols >> 1;
        kernels::tma::TensorMap tma_a{}, tma_b0{}, tma_b1{};
        bool tma_ok = make_tma_desc_2d_sw64(tma_a, x.codes, x.rows, k_bytes, k_bm);
        if constexpr (k_dual) {
          const int n_half = w.rows >> 1;
          tma_ok = tma_ok && make_tma_desc_2d_sw64(tma_b0, w.codes, n_half, k_bytes, 128) &&
                   make_tma_desc_2d_sw64(tma_b1, static_cast<const std::uint8_t*>(w.codes) + std::size_t(n_half) * k_bytes,
                                         n_half, k_bytes, 128);
        } else {
          tma_ok = tma_ok && make_tma_desc_2d_sw64(tma_b0, w.codes, w.rows, k_bytes, k_bn);
        }
        if (tma_ok) {
          const int dev = kernels::configure_smem<nvfp4_gemm_tma_ws_kernel<Epilogue, HasBias, HasBranch>, true>(
              int(k_smem_tma_ws_bytes));
          args.grp_n = pick_fp4_grp_n(dev, w.cols, n_tiles);
          CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_tma_ws_kernel<Epilogue, HasBias, HasBranch>, dim3(total_tiles),
                                         dim3(k_ws_threads), k_smem_tma_ws_bytes, stream, pdl, tma_a, tma_b0, tma_b1,
                                         args));
          return;
        }
        note_tma_fallback("fp4_tma_desc_failed");
      } else {
        note_tma_fallback("fp4_smem_insufficient");
      }
    }

    const int sm_count = kernels::device_sm_count();
    const std::size_t l2_bytes = kernels::device_l2_bytes();
    const std::size_t b_bytes = std::size_t(w.rows) * std::size_t(w.cols) / 2;
    const std::size_t a_bytes = std::size_t(x.rows) * std::size_t(w.cols) / 2;
    args.m_major = (b_bytes <= l2_bytes) && (a_bytes > b_bytes) && (m_tiles > n_tiles);
    const int grid = std::min(total_tiles, sm_count);
    const int dev = kernels::configure_smem<nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_bytes));
    args.grp_n = pick_fp4_grp_n(dev, w.cols, n_tiles);
    CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_bytes, stream, pdl, args));
  }
}

void validate_rank_pair(const Coded& x, const Weight& w, const char* fn) {
  if (w.rank == 0) return;
  if (w.rank != k_default_rank)
    throw std::invalid_argument(std::string(fn) + ": unsupported rank " + std::to_string(w.rank) + " (expected 0 or 32)");
  if (x.rank != w.rank || !x.lora_t || !w.lora_up || !is_aligned_16(x.lora_t) || !is_aligned_16(w.lora_up))
    throw std::invalid_argument(std::string(fn) + ": rank-32 weight requires matching 16-byte-aligned x.lora_t and w.lora_up");
}

}

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path, const SwiGLUBranch* branches, int branch_count) {
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemm: invalid dimensions");
  if (branch_count < 0 || branch_count > k_max_branches || (branch_count > 0 && !branches))
    throw std::invalid_argument("nvfp4 gemm: invalid branch count");
  if (x.cols != w.cols)
    throw std::runtime_error("nvfp4 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.hadamard != w.hadamard)
    throw std::invalid_argument("nvfp4 gemm: activation hadamard (" + std::to_string(x.hadamard) +
                                ") disagrees with weight hadamard (" + std::to_string(w.hadamard) + ")");
  if (epilogue == EpilogueKind::dual_swiglu && w.bias)
    throw std::invalid_argument("nvfp4 gemm: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % k_mma_k != 0)
    throw std::runtime_error("nvfp4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  if (w.scale_stride != 0 && (w.scale_stride < w.rows || (w.scale_stride % 4) != 0))
    throw std::invalid_argument("nvfp4 gemm: invalid weight scale_stride");
  const bool is_a8 = (path == Path::w4a8);
  if (!x.codes || !x.block_scale || (!is_a8 && !x.scale) || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemm: null operand or scale pointer");
  if (is_a8 && x.group_size != k_mxfp8_block)
    throw std::invalid_argument("nvfp4a8 gemm: expected MXFP8 coded activations (group_size=32)");
  if (!is_a8 && x.group_size != 0 && x.group_size != k_block_elems)
    throw std::invalid_argument("nvfp4 gemm: expected NVFP4 coded activations (group_size=16)");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes) || !is_aligned_16(x.block_scale) ||
      !is_aligned_16(w.block_scale))
    throw std::invalid_argument("nvfp4 gemm: operand codes and block_scale must be 16-byte aligned");
  validate_rank_pair(x, w, "nvfp4 gemm");
  const int stride_align = is_a8 ? 8 : 4;
  const int s_x_stride = (x.scale_stride > 0) ? x.scale_stride : (is_a8 ? mxfp8_scale_stride(x.rows) : scale_row_stride(x.rows));
  if (s_x_stride < x.rows || (s_x_stride % stride_align) != 0)
    throw std::invalid_argument("nvfp4 gemm: invalid activation scale_stride");
  if (epilogue == EpilogueKind::gate) {
    if (!gate.h || !gate.table || (!gate.ranges && !gate.row_mod) || gate.count < 0 || gate.begin < 0 ||
        (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemm: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemm: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::gate, true>(x, w, y, gate, s_x_stride, stream, path);
    else launch_typed<EpilogueKind::gate, false>(x, w, y, gate, s_x_stride, stream, path);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemm: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemm: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::dual_swiglu) {
      if ((w.rows % 16) != 0)
        throw std::runtime_error("nvfp4 gemm: DualSwiGLU rows (" + std::to_string(w.rows) + ") must be divisible by 16");
      if (branch_count > 0)
        launch_typed<EpilogueKind::dual_swiglu, false, true>(x, w, y, gate, s_x_stride, stream, path, branches, branch_count);
      else
        launch_typed<EpilogueKind::dual_swiglu, false, false>(x, w, y, gate, s_x_stride, stream, path);
    } else {
      if (w.bias) launch_typed<EpilogueKind::plain, true>(x, w, y, gate, s_x_stride, stream, path);
      else launch_typed<EpilogueKind::plain, false>(x, w, y, gate, s_x_stride, stream, path);
    }
  }
}

}
