#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/w4a8_signmag_common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace tela::kernels::moe {
namespace {

enum class GemmDir : std::uint8_t { up, down };

constexpr int k_tn = 128;
constexpr int k_nt = 256;
constexpr int k_bf16_bk = 64;
constexpr int k_sm_bk = 128;
constexpr int k_sm_wstride = 80;

__device__ __forceinline__ float gelu_exact_f32(float x) {
  constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * k_inv_sqrt2));
}

template <GemmDir k_dir>
__device__ __forceinline__ void store_pair_out(__nv_bfloat16* out, int pb, int row, int r_idx, int r_count, int ne,
                                               int col0, float c0, float c1, const RouteWork& work, bool u32_ok) {
  if constexpr (k_dir == GemmDir::up) {
    const int stride = r_count * ne;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(pb + row) * stride + r_idx * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, gelu_exact_f32(c0), gelu_exact_f32(c1), u32_ok);
  } else {
    const int dst_row = work.pair_dst[pb + row];
    __nv_bfloat16* dst = out + static_cast<std::size_t>(dst_row) * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, c0, c1, u32_ok);
  }
}

struct Bf16Args {
  const __nv_bfloat16* w;
  const __nv_bfloat16* a;
  __nv_bfloat16* out;
  RouteWork work;
  int ne;
  int k_cols;
  int r_count;
};

template <GemmDir k_dir, int k_tm>
__global__ void __launch_bounds__(k_nt, 2) bf16_grouped_kernel(const Bf16Args g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_bf16_bk * sizeof(__nv_bfloat16);
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_bf16_bk * sizeof(__nv_bfloat16);

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_b_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileSpec tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = (g.k_cols + k_bf16_bk - 1) / k_bf16_bk;
  const std::size_t exp_elems = static_cast<std::size_t>(g.ne) * g.k_cols;
  const __nv_bfloat16* w_exp =
      g.w + (static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert) * exp_elems;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(b_row, (lane >> 3) & 1));
  const int ch = tid & 7;
  const int r0 = tid >> 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t b_base = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const int k_col = ks * k_bf16_bk + ch * 8;
      const int safe_k = k_col < g.k_cols ? k_col : 0;
#pragma unroll
      for (int i = 0; i < k_tm / 32; ++i) {
        const int r = r0 + 32 * i;
        const int safe_r = r < n ? r : 0;
        const int src_row = (k_dir == GemmDir::up) ? g.work.pair_token[pb + safe_r] : (pb + safe_r);
        const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, g.a + static_cast<std::size_t>(src_row) * g.k_cols + safe_k,
                   (r < n && k_col < g.k_cols) ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + 32 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t dst = b_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, w_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k,
                   (gn < g.ne && k_col < g.k_cols) ? 16 : 0);
      }
    };

    float acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t b_stage = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        std::uint32_t b_frag[4];
        ldmatrix_x4(b_frag, b_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bf16_bk * 2));
          mma_m16n8k16_bf16(acc[mt][0], a_frag, b_frag[0], b_frag[1]);
          mma_m16n8k16_bf16(acc[mt][1], a_frag, b_frag[2], b_frag[3]);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          store_pair_out<k_dir>(g.out, pb, row, r_idx, g.r_count, g.ne, col0, acc[mt][nt][2 * half],
                                acc[mt][nt][2 * half + 1], g.work, u32_ok);
        }
      }
    }
  }
}

template <bool k_gather>
__global__ void __launch_bounds__(256)
quantize_grouped_tile_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ inv_smooth,
                             RouteWork work, std::int8_t* __restrict__ q_out, float* __restrict__ s_out,
                             int total_pairs, int cols, int padded_cols, int r_count, bool row_sharded) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= *work.tiles_n) return;

  const TileSpec tile = work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int inv_rank = row_sharded ? r_idx : 0;
  const float* inv_e =
      inv_smooth + (static_cast<std::size_t>(inv_rank) * work.shape.experts + tile.expert) * padded_cols;
  const int x_stride = (!k_gather && row_sharded) ? (r_count * cols) : cols;
  const int x_col_off = (!k_gather && row_sharded) ? (r_idx * cols) : 0;

  for (int row = warp; row < tile.pairs; row += 8) {
    const int p = tile.pair_begin + row;
    const int src_row = k_gather ? work.pair_token[p] : p;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(src_row) * x_stride + x_col_off;
    const std::size_t dst_row = static_cast<std::size_t>(r_idx) * total_pairs + p;
    std::int8_t* q_row = q_out + dst_row * padded_cols;

    float amax = 0.0f;
    for (int col = lane; col < cols; col += 32) {
      const float v = __bfloat162float(x_row[col]) * __ldg(inv_e + col);
      amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max(amax);
    const float scale = fmaxf(amax, 1.0e-8f) * (1.0f / 127.0f);
    if (lane == 0) s_out[dst_row] = scale;

    for (int col = lane; col < cols; col += 32) {
      q_row[col] = linear::w4a8_signmag::quant_f32_to_i8(__bfloat162float(x_row[col]) * __ldg(inv_e + col), scale);
    }
    for (int col = cols + lane; col < padded_cols; col += 32) {
      q_row[col] = 0;
    }
  }
}

struct SignMagArgs {
  const std::uint8_t* packed;
  const std::uint8_t* group_scale;
  const float* channel_scale;
  const std::int8_t* q_a;
  const float* s_a;
  __nv_bfloat16* out;
  RouteWork work;
  int total_pairs;
  int ne;
  int padded_k;
  int r_count;
};

template <GemmDir k_dir, int k_tm, bool k_row_sharded>
__global__ void __launch_bounds__(k_nt, (k_row_sharded && k_tm == 64) ? 1 : 2)
signmag_grouped_kernel(const SignMagArgs g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_sm_bk;
  constexpr std::size_t k_w_stage_bytes = static_cast<std::size_t>(k_tn) * k_sm_wstride;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  std::uint8_t* const w_smem_base = smem + 2 * k_a_stage_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileSpec tile = g.work.tiles[tile_idx];
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_sm_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;
  const int experts = g.work.shape.experts;
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    float out_acc[k_row_sharded ? k_mt : 1][2][4];
    if constexpr (k_row_sharded) {
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          out_acc[mt][nt][0] = out_acc[mt][nt][1] = out_acc[mt][nt][2] = out_acc[mt][nt][3] = 0.0f;
        }
      }
    }

    const int ranks_n = k_row_sharded ? g.r_count : 1;
    const int block_r_idx = k_row_sharded ? 0 : static_cast<int>(blockIdx.y);

    for (int ri = 0; ri < ranks_n; ++ri) {
      if constexpr (k_row_sharded) {
        if (ri > 0) __syncthreads();
      }
      const int r_idx = k_row_sharded ? ri : block_r_idx;
      const int q_rank_idx = k_row_sharded ? ri : 0;
      const std::int8_t* q_rank = g.q_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * g.padded_k;
      const std::size_t rank_exp_ld = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const std::uint8_t* w_exp = g.packed + rank_exp_ld * static_cast<std::size_t>(g.ne) * code_row_bytes;
      const std::uint8_t* gs_exp = g.group_scale + rank_exp_ld * static_cast<std::size_t>(g.ne) * gs_row_bytes;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        std::uint8_t* w_slot = w_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
          const int r = a_r0 + 32 * i;
          const int safe_r = r < n ? r : 0;
          const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, a_ch));
          cp_async16(dst, q_rank + static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_sm_bk + a_ch * 16,
                     r < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = w_r0 + 64 * i;
          const int gn = n0 + r;
          const int safe_n = gn < g.ne ? gn : (g.ne - 1);
          cp_async16(w_slot + r * k_sm_wstride + w_ch * 16,
                     w_exp + static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16,
                     gn < g.ne ? 16 : 0);
        }
        if (tid < k_tn) {
          std::uint8_t* gs_dst = w_slot + tid * k_sm_wstride + 64;
          if (n0 + tid < g.ne) {
            cp_async8(gs_dst, gs_exp + static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8);
          } else {
            *reinterpret_cast<uint2*>(gs_dst) = make_uint2(0u, 0u);
          }
        }
      };

      std::int32_t iacc[k_mt][2][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
      }

      load_stage(0, 0);
      cp_async_commit();

#pragma unroll 1
      for (int ks = 0; ks < n_ks; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < n_ks) {
          load_stage(cur ^ 1, ks + 1);
          cp_async_commit();
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
        const std::uint8_t* w_stage = w_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
        const std::uint8_t* wr0 = w_stage + (warp * 16 + grp) * k_sm_wstride;
        const std::uint8_t* wr1 = w_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
        const uint2 gs0 = *reinterpret_cast<const uint2*>(wr0 + 64);
        const uint2 gs1 = *reinterpret_cast<const uint2*>(wr1 + 64);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int p_off = (kk & 1) * 32 + c * 4;
          const bool upper = kk >= 2;
          const std::uint32_t gw0 = upper ? gs0.y : gs0.x;
          const std::uint32_t gw1 = upper ? gs1.y : gs1.x;
          const int gsh = (kk & 1) * 16;
          const std::uint32_t b00 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off), (gw0 >> gsh) & 0xFFu, upper);
          const std::uint32_t b01 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off + 16), (gw0 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t b10 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off), (gw1 >> gsh) & 0xFFu, upper);
          const std::uint32_t b11 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off + 16), (gw1 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            std::uint32_t a_frag[4];
            ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
            mma_m16n8k32_s8(iacc[mt][0], a_frag, b00, b01);
            mma_m16n8k32_s8(iacc[mt][1], a_frag, b10, b11);
          }
        }
        if (ks + 1 < n_ks) __syncthreads();
      }

      const std::size_t rank_exp_ep = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const float* cs_exp = g.channel_scale + rank_exp_ep * g.ne;
      const float* rs_rank = g.s_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs;
      const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);
      float cs[2][2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
        cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + col0) : 0.0f;
        cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + col0 + 1) : 0.0f;
      }

#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = mt * 16 + grp + half * 8;
          if (row >= n) continue;
          const float rs = __ldg(rs_rank + pb + row);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            if (col0 >= g.ne) continue;
            const int acc_mt = k_row_sharded ? mt : 0;
            const float2 v = linear::w4a8_signmag::dequant_pair<k_row_sharded>(
                iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs, cs[nt][0], cs[nt][1],
                out_acc[acc_mt][nt][2 * half], out_acc[acc_mt][nt][2 * half + 1]);
            if (!k_row_sharded || ri + 1 == ranks_n) {
              store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count,
                                    g.ne, col0, v.x, v.y, g.work, u32_ok);
            }
          }
        }
      }
    }
  }
}

template <GemmDir k_dir>
void launch_bf16(const ExpertWeight& weight, const __nv_bfloat16* x, const RouteWork& work, __nv_bfloat16* out,
                 int tr, int grid_x, int r_count, cudaStream_t stream, const char* tag) {
  TELA_CHECK(!weight.row_sharded || r_count == 1, std::string(tag) + ": bf16 weight cannot be multi-rank row_sharded");
  TELA_CHECK((weight.cols & 7) == 0, std::string(tag) + ": bf16 weight cols must be a multiple of 8");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u,
           std::string(tag) + ": bf16 weights and input must be 16-byte aligned");
  const unsigned grid_y = static_cast<unsigned>(k_dir == GemmDir::up ? r_count : 1);
  TELA_CHECK(grid_y <= 65535u, std::string(tag) + ": bf16 grid.y exceeds 65535");
  const Bf16Args g{static_cast<const __nv_bfloat16*>(weight.weights), x, out, work, weight.rows, weight.cols, r_count};
  const dim3 grid(static_cast<unsigned>(grid_x), grid_y);
  dispatch_bool(tr == 32, [&](auto tr32_c) {
    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
    constexpr int k_smem = 2 * (k_tm * k_bf16_bk * 2 + k_tn * k_bf16_bk * 2);
    configure_smem<bf16_grouped_kernel<k_dir, k_tm>>(k_smem);
    bf16_grouped_kernel<k_dir, k_tm><<<grid, k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  });
}

template <GemmDir k_dir>
void launch_signmag(const ExpertWeight& weight, const __nv_bfloat16* x, std::int64_t pairs, std::size_t x_bytes,
                    std::size_t out_bytes, const RouteWork& work, __nv_bfloat16* out, void* workspace, int tr,
                    int row_tiles, int grid_x, int r_count, cudaStream_t stream, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  const int padded_cols = weight.padded_cols > 0 ? weight.padded_cols : tela::round_up(weight.cols, 128);
  TELA_CHECK(padded_cols >= weight.cols && (padded_cols % 128) == 0,
           std::string(tag) + ": signmag padded_cols must be >= cols and multiple of 128");
  TELA_CHECK(workspace != nullptr && weight.group_scale != nullptr && weight.channel_scale != nullptr &&
               weight.inv_smooth != nullptr,
           std::string(tag) + ": signmag null workspace or scale pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(weight.group_scale) & 7u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
           std::string(tag) + ": signmag weights/workspace must be 16-byte aligned and group_scale 8-byte aligned");

  TELA_CHECK(pairs <= std::numeric_limits<int>::max(), std::string(tag) + ": tokens * top_k exceeds INT_MAX");
  const int total_pairs = static_cast<int>(pairs);
  const int q_ranks = weight.row_sharded ? r_count : 1;
  TELA_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, std::string(tag) + ": signmag quantize grid.y exceeds 65535");
  const std::size_t ws_bytes = linear::w4a8_signmag::workspace_bytes(
      static_cast<std::size_t>(pairs), weight.cols, padded_cols, r_count, weight.row_sharded);
  const std::size_t inv_bytes = static_cast<std::size_t>(q_ranks) * static_cast<std::size_t>(work.shape.experts) *
                                static_cast<std::size_t>(padded_cols) * sizeof(float);
  TELA_CHECK(!tela::overlaps(workspace, ws_bytes, x, x_bytes) && !tela::overlaps(workspace, ws_bytes, out, out_bytes) &&
               !tela::overlaps(workspace, ws_bytes, weight.inv_smooth, inv_bytes),
           std::string(tag) + ": signmag workspace overlaps x, out, or inv_smooth");

  const std::size_t q_bytes =
      linear::w4a8_signmag::signmag_q_bytes(static_cast<std::size_t>(pairs), padded_cols, q_ranks);
  auto* q_a = static_cast<std::int8_t*>(workspace);
  auto* s_a = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);

  const dim3 q_grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(q_ranks));
  quantize_grouped_tile_kernel<k_is_up><<<q_grid, 256, 0, stream>>>(
      x, weight.inv_smooth, work, q_a, s_a, total_pairs, weight.cols, padded_cols, r_count, weight.row_sharded);
  CUDA_CHECK(cudaGetLastError());

  const SignMagArgs g{static_cast<const std::uint8_t*>(weight.weights),
                      weight.group_scale,
                      weight.channel_scale,
                      q_a,
                      s_a,
                      out,
                      work,
                      total_pairs,
                      weight.rows,
                      padded_cols,
                      r_count};
  const unsigned grid_y = static_cast<unsigned>(weight.row_sharded ? 1 : r_count);
  TELA_CHECK(grid_y <= 65535u, std::string(tag) + ": signmag GEMM grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(grid_x), grid_y);
  auto launch = [&](auto rsh_c, auto tr32_c) {
    constexpr bool k_rsh = std::decay_t<decltype(rsh_c)>::value;
    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
    constexpr int k_smem = 2 * (k_tm * k_sm_bk + k_tn * k_sm_wstride);
    configure_smem<signmag_grouped_kernel<k_dir, k_tm, k_rsh>>(k_smem);
    signmag_grouped_kernel<k_dir, k_tm, k_rsh><<<grid, k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  };
  if constexpr (k_is_up) {
    if (tr == 32) launch(std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{});
  } else if (weight.row_sharded && r_count > 1) {
    if (tr == 32) launch(std::true_type{}, std::true_type{});
    else launch(std::true_type{}, std::false_type{});
  } else {
    if (tr == 32) launch(std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{});
  }
}

template <GemmDir k_dir>
void run_grouped(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
                 __nv_bfloat16* out, void* workspace, cudaStream_t stream, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  TELA_CHECK(tokens >= 0, std::string(tag) + ": negative tokens");
  if (tokens == 0) return;

  const Shape& s = work.shape;
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, std::string(tag) + ": invalid shape");
  TELA_CHECK(weight.weights != nullptr && x != nullptr && out != nullptr && work.tiles_n != nullptr &&
               work.tiles != nullptr && (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
           std::string(tag) + ": null pointer");
  TELA_CHECK(weight.rows > 0 && weight.cols > 0 && weight.num_ranks > 0, std::string(tag) + ": invalid weight dims");

  const int r_count = weight.num_ranks;
  if constexpr (k_is_up) {
    TELA_CHECK(!weight.row_sharded && weight.cols == s.hidden,
             std::string(tag) + ": up weight must be col-sharded with cols == hidden");
    TELA_CHECK(weight.num_ranks * weight.rows == s.inter,
             std::string(tag) + ": up weight rows mismatch activation dim");
  } else {
    TELA_CHECK(weight.rows == s.hidden, std::string(tag) + ": down weight rows must equal hidden");
    if (weight.row_sharded) {
      TELA_CHECK(weight.num_ranks * weight.cols == s.inter,
               std::string(tag) + ": row-sharded down weight cols must sum to inter");
    } else {
      TELA_CHECK(weight.cols == s.inter && r_count == 1,
               std::string(tag) + ": unsharded down weight must have cols == inter and r_count == 1");
    }
  }

  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  TELA_CHECK(tr == 32 || tr == 128, std::string(tag) + ": tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  const std::int64_t row_tiles_64 = (pairs + tr - 1) / tr + s.experts;
  TELA_CHECK(row_tiles_64 <= std::numeric_limits<int>::max() &&
                 (work.max_tiles == 0 || row_tiles_64 <= work.max_tiles),
             std::string(tag) + ": row_tiles exceeds capacity");
  const int row_tiles = static_cast<int>(row_tiles_64);
  const std::int64_t grid_x_64 = static_cast<std::int64_t>(tela::div_up(weight.rows, k_tn)) * row_tiles_64;
  TELA_CHECK(grid_x_64 <= std::numeric_limits<int>::max(), std::string(tag) + ": grid_x exceeds INT_MAX");
  const int grid_x = static_cast<int>(grid_x_64);
  const std::size_t x_bytes =
      static_cast<std::size_t>(k_is_up ? std::int64_t(tokens) : pairs) *
      static_cast<std::size_t>(k_is_up ? s.hidden : s.inter) * sizeof(__nv_bfloat16);
  const std::size_t out_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(k_is_up ? s.inter : s.hidden) *
      sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(out, out_bytes, x, x_bytes), std::string(tag) + ": out overlaps x");

  if (s.fmt == Format::bf16) {
    launch_bf16<k_dir>(weight, x, work, out, tr, grid_x, r_count, stream, tag);
  } else {
    launch_signmag<k_dir>(weight, x, pairs, x_bytes, out_bytes, work, out, workspace, tr, row_tiles, grid_x, r_count,
                          stream, tag);
  }
}

}

void wgemm_up(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
              __nv_bfloat16* act, void* workspace, cudaStream_t stream) {
  run_grouped<GemmDir::up>(weight, x, tokens, work, act, workspace, stream, "moe::wgemm_up");
}

void wgemm_down(const ExpertWeight& weight, const __nv_bfloat16* act, int tokens, const RouteWork& work,
                __nv_bfloat16* down, void* workspace, cudaStream_t stream) {
  run_grouped<GemmDir::down>(weight, act, tokens, work, down, workspace, stream, "moe::wgemm_down");
}

}
