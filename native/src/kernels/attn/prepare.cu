#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/phases.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>

namespace tela::attn {
namespace {

constexpr int warps = 8, rows_per_warp = tile / warps;
constexpr int k_sample_target = 31;
constexpr int k_fp8_sum_group = 4;

__host__ __device__ constexpr bool is_8bit(Path path) { return path != Path::mma_int8_f16; }
std::size_t v_bytes(Path path) { return is_8bit(path) ? 1 : 2; }

__host__ __device__ constexpr float v_max(Path path) { return path == Path::mma_fp8 ? 0.98f : 127.f; }
__device__ __forceinline__ std::uint8_t v_code(Path path, float x) {
  if (path == Path::mma_fp8) return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  return std::uint8_t(std::int8_t(max(-127, min(127, __float2int_rn(x)))));
}

__device__ __forceinline__ void load_v(const Source& src, int e, int h, int lane, float (&v)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane), v);
}

__device__ __forceinline__ void store_k_row_128(std::int8_t* dst, uint32_t w0, int lane) {
  const uint32_t w1 = __shfl_xor_sync(0xffffffffu, w0, 1);
  const uint32_t w2 = __shfl_xor_sync(0xffffffffu, w0, 2);
  const uint32_t w3 = __shfl_xor_sync(0xffffffffu, w1, 2);
  if ((lane & 3) == 0) {
    l2::st16<l2::Evict::none>(dst + 4 * lane, make_uint4(w0, w1, w2, w3), 0ull);
  }
}

__device__ __forceinline__ void store_k_scales_tile(const float2* ks_s, float2* dst, int tid) {
  if (tid < tile / 2) {
    const float4 v = reinterpret_cast<const float4*>(ks_s)[tid];
    l2::st16<l2::Evict::none>(dst + 2 * tid,
                              make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z),
                                         __float_as_uint(v.w)),
                              0ull);
  }
}

template <Path path>
__device__ __forceinline__ void transpose_store_v(const __nv_bfloat16* sv, uint32_t* vt, float inv_scale,
                                                  void* v_out, int h, int t, int tiles, int tid) {
  constexpr int half_g = tile / 8;
  const int ch = tid & (head_dim - 1), half = tid >> 7;
  uint32_t vq[half_g];
#pragma unroll
  for (int g = 0; g < half_g; ++g) {
    const int base_i = (half * half_g + g) * 4;
    const float v0 = __bfloat162float(sv[(base_i + 0) * head_dim + ch]) * inv_scale;
    const float v1 = __bfloat162float(sv[(base_i + 1) * head_dim + ch]) * inv_scale;
    const float v2 = __bfloat162float(sv[(base_i + 2) * head_dim + ch]) * inv_scale;
    const float v3 = __bfloat162float(sv[(base_i + 3) * head_dim + ch]) * inv_scale;
    if constexpr (path == Path::mma_fp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      vq[g] = ptx::pack_e4m3(v0, v1, v2, v3);
#else
      vq[g] = 0u;
#endif
    } else {
      vq[g] = static_cast<uint32_t>(v_code(path, v0)) | (static_cast<uint32_t>(v_code(path, v1)) << 8) |
              (static_cast<uint32_t>(v_code(path, v2)) << 16) | (static_cast<uint32_t>(v_code(path, v3)) << 24);
    }
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < half_g; ++g) vt[ch * k_vt8_stride + half * half_g + g] = vq[g];
  __syncthreads();
  store_vt8_tile(vt, static_cast<unsigned char*>(v_out) + (std::size_t(h) * tiles + t) * (head_dim * tile), tid);
}

__global__ void __launch_bounds__(warps * 32)
    sample_k_int8(const Source src, const std::int32_t* order, int rows, int tiles, int n_samples, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, s_idx = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = tiles <= n_samples ? s_idx : (s_idx * (tiles - 1)) / (n_samples - 1);
  __shared__ float part[warps][head_dim];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < rows_per_warp; ++i) {
    const int r = t * tile + warp * rows_per_warp + i;
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
      float x[4];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[c] += x[c];
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = acc[c];
  __syncthreads();
  if (threadIdx.x < head_dim) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) sum += part[w][threadIdx.x];
    ops.k_sum[(std::size_t(h) * n_samples + s_idx) * head_dim + threadIdx.x] = sum;
  }
  tela::kernels::pdl_launch_dependents();
}

__global__ void reduce_tiles_int8(int rows, int tiles, int n_samples, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  int sampled_rows = 0;
  for (int i = 0; i < n_samples; ++i) {
    const int t = tiles <= n_samples ? i : (i * (tiles - 1)) / (n_samples - 1);
    sampled_rows += min(tile, rows - t * tile);
    sum += ops.k_sum[(std::size_t(h) * n_samples + i) * head_dim + d];
  }
  float center = sampled_rows > 0 ? sum / float(sampled_rows) : 0.f;
  if (n_samples >= 3) {
    auto tile_mean = [&](int i) {
      const int t = tiles <= n_samples ? i : (i * (tiles - 1)) / (n_samples - 1);
      const int count = min(tile, rows - t * tile);
      return ops.k_sum[(std::size_t(h) * n_samples + i) * head_dim + d] / float(count);
    };
    __shared__ float s[k_sample_target][head_dim];
    for (int i = 0; i < n_samples; ++i) {
      const float v = tile_mean(i);
      int j = i;
      while (j > 0 && s[j - 1][d] > v) {
        s[j][d] = s[j - 1][d];
        --j;
      }
      s[j][d] = v;
    }
    const float med = s[n_samples / 2][d];
    __shared__ float red[2][4];
    __shared__ int use_med;
    float n0 = 0.f, n1 = 0.f;
    const int warp = d >> 5, lane = d & 31;
    for (int i = 0; i < n_samples; ++i) {
      const float tm = tile_mean(i);
      float sq0 = (tm - center) * (tm - center), sq1 = (tm - med) * (tm - med);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, o);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);
      }
      if (lane == 0) red[0][warp] = sq0, red[1][warp] = sq1;
      __syncthreads();
      if (d == 0) {
        n0 += sqrtf(red[0][0] + red[0][1] + red[0][2] + red[0][3]);
        n1 += sqrtf(red[1][0] + red[1][1] + red[1][2] + red[1][3]);
      }
      __syncthreads();
    }
    if (d == 0) use_med = n1 < n0;
    __syncthreads();
    if (use_med) center = med;
  }
  ops.k_mean[h * head_dim + d] = center;
  tela::kernels::pdl_launch_dependents();
}

// Shared union (16 KB) + peak/inv_u_s/ks_s (3.0 KB) = 19.5 KB smem -> 5 CTAs/SM (40 warps/SM).
__global__ void __launch_bounds__(warps * 32)
    prepare_kv_int8(const Source src, const std::int32_t* order, int rows, int tiles, bool is_centred, DenseOperands ops) {
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[tile * head_dim];
    uint32_t vt[head_dim * k_vt8_stride];
  } smem;
  __shared__ float peak[4][head_dim];
  __shared__ float inv_u_s[head_dim];
  __shared__ __align__(16) float2 ks_s[tile];

  tela::kernels::pdl_wait();
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float4 mean = is_centred ? make_float4(0.f, 0.f, 0.f, 0.f)
                                 : *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  std::int8_t* k_tile = ops.k + (std::size_t(h) * tiles + t) * (tile * head_dim);
  float top[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < rows_per_warp; ++i) {
    const int key = warp * rows_per_warp + i, r = t * tile + key;
    const int slot = slot_of(key);
    float x[4] = {0.f, 0.f, 0.f, 0.f}, v[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      vraw = l2::load_u32x2_cs(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane);
      unpack_bf16x4(vraw, v);
    }
    *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));

    rotate(x, lane);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    store_k_row_128(k_tile + std::size_t(slot) * head_dim, pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv),
                    lane);
    if (lane == 0) ks_s[slot] = r < rows ? make_float2(scale, -12582912.f * scale) : make_float2(0.f, -3e38f);
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) peak[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) peak[warp - 4][4 * lane + c] = fmaxf(peak[warp - 4][4 * lane + c], top[c]);
  }
  store_k_scales_tile(ks_s, ops.k_scale + (std::size_t(h) * tiles + t) * tile, tid);
  __syncthreads();

  if (tid < head_dim) {
    const float most = fmaxf(fmaxf(peak[0][tid], peak[1][tid]), fmaxf(peak[2][tid], peak[3][tid]));
    ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + tid] = most;
    inv_u_s[tid] = most > 0.f ? 127.f / most : 1.f;
  }
  __syncthreads();

  transpose_store_v<Path::mma_int8>(smem.sv, smem.vt, inv_u_s[tid & (head_dim - 1)], ops.v, h, t, tiles, tid);
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void __launch_bounds__(warps * 32, 4)
    sum_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, int k_stride, int t_group,
          DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t_begin = blockIdx.y * t_group;
  const int t_end = min(tiles, t_begin + t_group);
  __shared__ float part[warps][head_dim];
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, top[4] = {0.f, 0.f, 0.f, 0.f};
  bool any_k = false;
  for (int t = t_begin; t < t_end; ++t) {
    const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
    any_k |= do_k;
    for (int i = 0; i < rows_per_warp; ++i) {
      const int r = t * tile + warp * rows_per_warp + i;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (r < rows) {
        const int e = order ? order[std::size_t(h) * rows + r] : r;
        if (do_k) {
          float x[4];
          load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[c] += x[c];
        }
        load_v(src, e, h, lane, v);
      }
      if constexpr (path == Path::mma_int8_f16) {
        const __half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + (std::size_t(h) * tiles * tile + r) * head_dim +
                                  4 * lane) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      }
    }
  }
  if (any_k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = acc[c];
    __syncthreads();
    if (tid < head_dim) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) sum += part[w][tid];
      ops.k_sum[(std::size_t(h) * gridDim.y + blockIdx.y) * head_dim + tid] = sum;
    }
    if constexpr (is_8bit(path)) __syncthreads();
  }
  if constexpr (is_8bit(path)) {
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = top[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part[warp - 4][4 * lane + c] = fmaxf(part[warp - 4][4 * lane + c], top[c]);
    }
    __syncthreads();
    if (tid < head_dim) {
      const float most = fmaxf(fmaxf(part[0][tid], part[1][tid]), fmaxf(part[2][tid], part[3][tid]));
      if constexpr (path == Path::mma_fp8) {
        const unsigned int bits = __float_as_uint(most);
        if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(ops.v_peak + std::size_t(h) * head_dim + tid), bits);
      }
    }
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void reduce_tiles(int rows, int tiles, int h0, int k_stride, int t_group, int k_groups, bool is_centred,
                             DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  int sampled_rows = 0;
  if (!is_centred) {
    const int step = k_stride > 1 ? k_stride : 1;
    if (t_group == 1) {
      for (int t = 0; t < tiles; t += step) {
        sum += ops.k_sum[(std::size_t(h) * k_groups + t) * head_dim + d];
        sampled_rows += min(tile, rows - t * tile);
      }
    } else {
      for (int g = 0; g < k_groups; ++g) {
        const int t0 = g * t_group;
        const int t1 = min(tiles, t0 + t_group);
        int g_rows = 0;
        for (int t = t0; t < t1; ++t) {
          if (step == 1 || (t % step == 0)) g_rows += min(tile, rows - t * tile);
        }
        if (g_rows > 0) {
          sum += ops.k_sum[(std::size_t(h) * k_groups + g) * head_dim + d];
          sampled_rows += g_rows;
        }
      }
    }
  }
  ops.k_mean[h * head_dim + d] = (is_centred || sampled_rows == 0) ? 0.f : sum / float(sampled_rows);
  if constexpr (path == Path::mma_fp8) {
    const float most = ops.v_peak[std::size_t(h) * head_dim + d];
    ops.v_scale[h * head_dim + d] = most > 0.f ? most / v_max(path) : 1.f;
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    quantize_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[path == Path::mma_fp8 ? tile * head_dim : 8];
    uint32_t vt[path == Path::mma_fp8 ? head_dim * k_vt8_stride : 4];
  } smem;
  __shared__ __align__(16) float2 ks_s[tile];
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  std::int8_t* k_tile = ops.k + (std::size_t(h) * tiles + t) * (tile * head_dim);
  for (int i = 0; i < rows_per_warp; ++i) {
    const int key = warp * rows_per_warp + i, r = t * tile + key;
    const int slot = is_8bit(path) ? slot_of(key) : key;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      if constexpr (path == Path::mma_fp8) {
        vraw = l2::load_u32x2_cs(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane);
      }
    }
    if constexpr (path == Path::mma_fp8) {
      *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
    }
    rotate(x, lane);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    store_k_row_128(k_tile + std::size_t(slot) * head_dim, pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv),
                    lane);
    if (lane == 0) ks_s[slot] = r < rows ? make_float2(scale, -12582912.f * scale) : make_float2(0.f, -3e38f);
  }
  __syncthreads();
  store_k_scales_tile(ks_s, ops.k_scale + (std::size_t(h) * tiles + t) * tile, tid);
  if constexpr (path == Path::mma_fp8) {
    transpose_store_v<Path::mma_fp8>(smem.sv, smem.vt, 1.f / ops.v_scale[h * head_dim + (tid & (head_dim - 1))],
                                     ops.v, h, t, tiles, tid);
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
void prepare(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
             cudaStream_t stream) {
  const int tiles = div_up(rows, tile);
  const bool pdl = tela::kernels::device_supports_pdl();
  if constexpr (path == Path::mma_int8) {
    if (src.input != Input::centred) {
      const int n_samples = std::min(tiles, k_sample_target);
      CUDA_CHECK(tela::kernels::pdl_launch(sample_k_int8, dim3(heads, n_samples), dim3(warps * 32), 0, stream, pdl,
                                           src, order, rows, tiles, n_samples, ops));
      CUDA_CHECK(tela::kernels::pdl_launch(reduce_tiles_int8, dim3(heads), dim3(head_dim), 0, stream, pdl, rows, tiles,
                                           n_samples, ops));
    }
    CUDA_CHECK(tela::kernels::pdl_launch(prepare_kv_int8, dim3(heads, tiles), dim3(warps * 32), 0, stream, pdl, src,
                                         order, rows, tiles, src.input == Input::centred, ops));
  } else {
    const int k_stride = (path == Path::mma_fp8 && tiles > k_sample_target) ? std::max(1, tiles / k_sample_target) : 1;
    const int t_group = (path == Path::mma_fp8 && k_stride >= k_fp8_sum_group) ? k_fp8_sum_group : 1;
    const int sum_groups = div_up(tiles, t_group);
    if constexpr (path == Path::mma_fp8) {
      CUDA_CHECK(cudaMemsetAsync(ops.v_peak, 0, std::size_t(heads) * head_dim * sizeof(float), stream));
    }
    CUDA_CHECK(tela::kernels::pdl_launch(sum_k<path>, dim3(heads, sum_groups), dim3(warps * 32), 0, stream, pdl, src,
                                         order, rows, tiles, 0, k_stride, t_group, ops));
    CUDA_CHECK(tela::kernels::pdl_launch(reduce_tiles<path>, dim3(heads), dim3(head_dim), 0, stream, pdl, rows, tiles,
                                         0, k_stride, t_group, sum_groups, src.input == Input::centred, ops));
    CUDA_CHECK(tela::kernels::pdl_launch(quantize_k<path>, dim3(heads, tiles), dim3(warps * 32), 0, stream, pdl, src,
                                         order, rows, tiles, 0, ops));
  }
}

DenseOperands layout_dense(Bump& b, Path path, int rows, int heads) {
  const std::size_t tiles = div_up(rows, tile), rows_p = tiles * tile, h = heads;
  DenseOperands ops;
  ops.k = b.alloc<std::int8_t>(h * rows_p * head_dim);
  ops.v = b.alloc<std::byte>(h * rows_p * head_dim * v_bytes(path));
  ops.k_scale = b.alloc<float2>(h * rows_p);
  ops.k_sum = b.alloc<float>(h * tiles * head_dim);
  ops.k_mean = b.alloc<float>(h * head_dim);
  if (is_8bit(path)) {
    ops.v_peak = b.alloc<float>(h * tiles * head_dim);
    ops.v_scale = b.alloc<float>(h * head_dim);
  }
  if (path == Path::mma_fp4) {
    ops.k_tile_s2 = b.alloc<float>(h * tiles);
    ops.v_sf = b.alloc<std::uint32_t>(h * tiles * head_dim);
    ops.v_mean = b.alloc<float>(h * head_dim);
  }
  return ops;
}

}

std::size_t dense_bytes(Path path, int rows, int heads) {
  Bump b = Bump::measure();
  layout_dense(b, path, rows, heads);
  return b.bytes();
}

DenseOperands carve_dense(Path path, void* workspace, int rows, int heads) {
  Bump b = Bump::over(workspace, dense_bytes(path, rows, heads));
  return layout_dense(b, path, rows, heads);
}

void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream, bool center_v) {
  switch (path) {
    case Path::mma_int8_f16: return prepare<Path::mma_int8_f16>(src, order, rows, heads, ops, stream);
    case Path::mma_fp8: return prepare<Path::mma_fp8>(src, order, rows, heads, ops, stream);
    case Path::mma_int8: return prepare<Path::mma_int8>(src, order, rows, heads, ops, stream);
    case Path::mma_fp4:
      return prepare_dense_fp4_120a(src, order, rows, heads, ops, k_default_fp4_pv_mode, stream, center_v);
  }
}

}
