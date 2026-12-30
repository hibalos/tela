#include "kernels/norm/norm.h"
#include "kernels/norm/find_mod.cuh"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/reduce.cuh"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::norm {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int vector_width = 8;

struct Floats8 {
  float v[vector_width];
};

__device__ __forceinline__ Floats8 unpack(uint4 raw) {
  Floats8 out;
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    out.v[2 * i] = pair.x;
    out.v[2 * i + 1] = pair.y;
  }
  return out;
}

__device__ __forceinline__ uint4 pack(const Floats8& in) {
  uint4 raw;
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(in.v[2 * i], in.v[2 * i + 1]);
  return raw;
}

template <class T>
__device__ __forceinline__ Floats8 unpack_16x8(uint4 raw) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return unpack(raw);
  } else {
    Floats8 out;
    const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 pair = __half22float2(pairs[i]);
      out.v[2 * i] = pair.x;
      out.v[2 * i + 1] = pair.y;
    }
    return out;
  }
}

template <class T>
__device__ __forceinline__ uint4 pack_16x8(const Floats8& in) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return pack(in);
  } else {
    uint4 raw;
    __half2* pairs = reinterpret_cast<__half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) pairs[i] = __float22half2_rn(make_float2(in.v[2 * i], in.v[2 * i + 1]));
    return raw;
  }
}

__device__ __forceinline__ Floats8 load_floats(const float* p) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}

template <class WeightT>
__device__ __forceinline__ Floats8 load_param8(const WeightT* p, int vec_idx, float fallback) {
  if (!p) return {{fallback, fallback, fallback, fallback, fallback, fallback, fallback, fallback}};
  if constexpr (std::is_same_v<WeightT, float>) {
    return load_floats(p + vec_idx * vector_width);
  } else {
    return unpack_16x8<WeightT>(reinterpret_cast<const uint4*>(p)[vec_idx]);
  }
}

__global__ void project_kernel_rank8(const float* __restrict__ curve, int n, const uint4* __restrict__ w,
                                     const float* __restrict__ bias, int outputs, float* __restrict__ out) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= outputs) return;
  const Floats8 weights = unpack(w[column]);
  const double b = bias[column];
  for (int row = 0; row < n; ++row) {
    const Floats8 c = load_floats(curve + std::size_t(row) * vector_width);
    double sum = b;
    for (int k = 0; k < vector_width; ++k) sum = fma(double(c.v[k]), double(weights.v[k]), sum);
    out[std::size_t(row) * outputs + column] = __double2float_rn(sum);
  }
}

__global__ void __launch_bounds__(block_threads)
project_kernel_generic(const float* __restrict__ curve, int n, const __nv_bfloat16* __restrict__ w,
                       const float* __restrict__ bias, int outputs, int curve_dim, float* __restrict__ out) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= outputs) return;
  const std::size_t width = static_cast<std::size_t>(curve_dim);
  const __nv_bfloat16* w_row = w + static_cast<std::size_t>(column) * width;
  const double b = bias[column];
  for (int row = 0; row < n; ++row) {
    const float* c_row = curve + static_cast<std::size_t>(row) * width;
    double sum = b;
    for (int k = 0; k < curve_dim; ++k) sum = fma(double(c_row[k]), double(__bfloat162float(w_row[k])), sum);
    out[static_cast<std::size_t>(row) * static_cast<std::size_t>(outputs) + column] = __double2float_rn(sum);
  }
}

template <bool PerRow, int Threads, int MaxPerThread>
__global__ void __launch_bounds__(Threads)
modulate_cta_kernel(const uint4* __restrict__ x, const uint4* __restrict__ weight, float eps, const float* shift,
                    const float* scale, int stride,
                    const std::conditional_t<PerRow, std::int32_t, Range>* __restrict__ spec, int count_or_rows,
                    int width, uint4* __restrict__ out) {
  constexpr int n_warps = Threads / warp_size;
  __shared__ float shared[2][n_warps];
  [[maybe_unused]] __shared__ int s_mod[2];
  const int vectors = width / vector_width;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  int buf = 0;
  for (int r = 0; r < (PerRow ? 1 : count_or_rows); ++r) {
    int begin = 0, end = count_or_rows;
    const float* range_shift = nullptr;
    const float* range_scale = nullptr;
    if constexpr (!PerRow) {
      const Range range = spec[r];
      begin = range.begin;
      end = range.end;
      const std::size_t mod_off = std::size_t(range.mod) * stride;
      range_shift = shift + mod_off;
      range_scale = scale + mod_off;
    }
    for (int row = begin + int(blockIdx.x); row < end; row += int(gridDim.x)) {
      const uint4* in = x + std::size_t(row) * vectors;
      uint4 held[MaxPerThread];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < MaxPerThread; ++i) {
        const int v = tid + i * Threads;
        if (v < vectors) {
          held[i] = l2::ld_stream<l2::Evict::first>(in + v, pol);
          const Floats8 a = unpack(held[i]);
#pragma unroll
          for (int k = 0; k < vector_width; ++k) sum = fmaf(a.v[k], a.v[k], sum);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
      if (lane == 0) shared[buf][warp] = sum;
      if constexpr (PerRow) {
        if (tid == 0) s_mod[buf] = spec[row];
      }
      __syncthreads();
      float total_ss = 0.f;
#pragma unroll
      for (int w = 0; w < n_warps; ++w) total_ss += shared[buf][w];
      const float* row_shift = range_shift;
      const float* row_scale = range_scale;
      if constexpr (PerRow) {
        const std::size_t mod_off = std::size_t(s_mod[buf]) * stride;
        row_shift = shift + mod_off;
        row_scale = scale + mod_off;
      }
      buf ^= 1;
      const float inverse = rsqrtf(total_ss / float(width) + eps);
      uint4* dst = out + std::size_t(row) * vectors;
#pragma unroll
      for (int i = 0; i < MaxPerThread; ++i) {
        const int v = tid + i * Threads;
        if (v < vectors) {
          const Floats8 a = unpack(held[i]), g = unpack(weight[v]);
          const Floats8 sh = load_floats(row_shift + v * vector_width);
          const Floats8 sc = load_floats(row_scale + v * vector_width);
          Floats8 result;
#pragma unroll
          for (int k = 0; k < vector_width; ++k) result.v[k] = fmaf(a.v[k] * inverse * g.v[k], 1.f + sc.v[k], sh.v[k]);
          l2::st16<l2::Evict::first>(dst + v, pack(result), pol);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(block_threads)
gate_rows_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float* gate, int stride,
                 const std::int32_t* __restrict__ row_mod, int rows, int width) {
  const std::size_t vectors = width / vector_width;
  const std::size_t total = std::size_t(rows) * vectors;
  const std::size_t thread = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t threads = std::size_t(gridDim.x) * blockDim.x;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (std::size_t i = thread; i < total; i += threads) {
    const int row = int(i / vectors);
    const std::size_t v = i % vectors;
    const float* row_gate = gate + std::size_t(row_mod[row]) * stride;
    const Floats8 a = unpack(l2::ld_kv<l2::Evict::first>(x + i, pol));
    const Floats8 b = unpack(l2::ld_stream<l2::Evict::first>(y + i, pol));
    const Floats8 g = load_floats(row_gate + v * vector_width);
    Floats8 result;
#pragma unroll
    for (int k = 0; k < vector_width; ++k) result.v[k] = fmaf(b.v[k], g.v[k], a.v[k]);
    l2::st16<l2::Evict::first>(x + i, pack(result), pol);
  }
}

__global__ void __launch_bounds__(block_threads)
gate_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float* gate, int stride, const Range* ranges,
            int count, int width) {
  const std::size_t vectors = width / vector_width;
  const std::size_t thread = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t threads = std::size_t(gridDim.x) * blockDim.x;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int r = 0; r < count; ++r) {
    const Range range = ranges[r];
    const float* row_gate = gate + std::size_t(range.mod) * stride;
    for (std::size_t i = std::size_t(range.begin) * vectors + thread; i < std::size_t(range.end) * vectors;
         i += threads) {
      const Floats8 a = unpack(l2::ld_kv<l2::Evict::first>(x + i, pol));
      const Floats8 b = unpack(l2::ld_stream<l2::Evict::first>(y + i, pol));
      const Floats8 g = load_floats(row_gate + (i % vectors) * vector_width);
      Floats8 result;
#pragma unroll
      for (int k = 0; k < vector_width; ++k) result.v[k] = fmaf(b.v[k], g.v[k], a.v[k]);
      l2::st16<l2::Evict::first>(x + i, pack(result), pol);
    }
  }
}

template <class ActT, class WeightT, bool CenterMean, int Threads, int VecsPerThread>
__global__ void __launch_bounds__(Threads)
row_norm_vec8_kernel(const uint4* x, const WeightT* __restrict__ weight, const WeightT* __restrict__ bias,
                     int rows, int cols, float eps, uint4* out) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int vectors = cols / vector_width;
  const int tid = int(threadIdx.x);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4* xr = x + std::size_t(row) * vectors;
  uint4* yr = out + std::size_t(row) * vectors;
  __shared__ float shared[Threads / warp_size];

  uint4 held[VecsPerThread];
  float sum = 0.f;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * Threads;
    if (v < vectors) {
      held[i] = l2::ld_kv<l2::Evict::first>(xr + v, pol);
      const Floats8 a = unpack_16x8<ActT>(held[i]);
      if constexpr (CenterMean) {
#pragma unroll
        for (int k = 0; k < vector_width; ++k) sum += a.v[k];
      } else {
#pragma unroll
        for (int k = 0; k < vector_width; ++k) ss = fmaf(a.v[k], a.v[k], ss);
      }
    }
  }

  float mean = 0.f;
  if constexpr (CenterMean) {
    mean = kernels::block_reduce_sum<Threads>(sum, shared) / float(cols);
#pragma unroll
    for (int i = 0; i < VecsPerThread; ++i) {
      const int v = tid + i * Threads;
      if (v < vectors) {
        const Floats8 a = unpack_16x8<ActT>(held[i]);
#pragma unroll
        for (int k = 0; k < vector_width; ++k) {
          const float d = a.v[k] - mean;
          ss = fmaf(d, d, ss);
        }
      }
    }
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<Threads>(ss, shared) / float(cols) + eps);

#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * Threads;
    if (v < vectors) {
      const Floats8 a = unpack_16x8<ActT>(held[i]);
      const Floats8 w = load_param8<WeightT>(weight, v, 1.f);
      Floats8 res;
      if constexpr (CenterMean) {
        const Floats8 b = load_param8<WeightT>(bias, v, 0.f);
#pragma unroll
        for (int k = 0; k < vector_width; ++k) res.v[k] = fmaf((a.v[k] - mean) * inv, w.v[k], b.v[k]);
      } else {
#pragma unroll
        for (int k = 0; k < vector_width; ++k) res.v[k] = a.v[k] * inv * w.v[k];
      }
      l2::st16<l2::Evict::first>(yr + v, pack_16x8<ActT>(res), pol);
    }
  }
}

template <class ActT, class WeightT, bool CenterMean>
__global__ void __launch_bounds__(block_threads)
row_norm_kernel(const ActT* x, const WeightT* __restrict__ weight, const WeightT* __restrict__ bias,
                int rows, int cols, float eps, ActT* out) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const ActT* xr = x + std::size_t(row) * cols;
  ActT* yr = out + std::size_t(row) * cols;
  __shared__ float shared[block_threads / warp_size];

  float mean = 0.f;
  if constexpr (CenterMean) {
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += block_threads) sum += to_f32(xr[c]);
    mean = kernels::block_reduce_sum<block_threads>(sum, shared) / float(cols);
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float d = to_f32(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<block_threads>(ss, shared) / float(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float w = weight ? to_f32(weight[c]) : 1.f;
    if constexpr (CenterMean) {
      const float b = bias ? to_f32(bias[c]) : 0.f;
      yr[c] = from_f32<ActT>(fmaf((to_f32(xr[c]) - mean) * inv, w, b));
    } else {
      yr[c] = from_f32<ActT>(to_f32(xr[c]) * inv * w);
    }
  }
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_vec8_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, std::size_t n_vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= n_vecs) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const Floats8 a = unpack(l2::ld_kv<l2::Evict::first>(dst + i, pol));
  const Floats8 b = unpack(l2::ld_stream<l2::Evict::first>(src + i, pol));
  Floats8 r;
#pragma unroll
  for (int k = 0; k < vector_width; ++k) r.v[k] = a.v[k] + b.v[k];
  l2::st16<l2::Evict::first>(dst + i, pack(r), pol);
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_vec2_kernel(__nv_bfloat162* __restrict__ dst, const __nv_bfloat162* __restrict__ src,
                             std::size_t pairs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= pairs) return;
  const float2 a = __bfloat1622float2(dst[i]);
  const float2 b = __bfloat1622float2(src[i]);
  dst[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

template <bool CenterMean>
__global__ void __launch_bounds__(block_threads)
ada_norm_kernel(__nv_bfloat16* h, const __nv_bfloat16* __restrict__ res_y, const float* __restrict__ res_gate,
                const __nv_bfloat16* __restrict__ weight, float eps, const float* __restrict__ shift,
                const float* __restrict__ scale, int stride, const Range* __restrict__ ranges, int count,
                const std::int32_t* __restrict__ row_mod, int row_begin, int row_count, int cols, __nv_bfloat16* out) {
  const int local = int(blockIdx.x);
  if (local >= row_count) return;
  const int row = row_begin + local;
  const std::size_t mod_off = (row_mod || (ranges && count > 0)) ? (std::size_t(find_mod(ranges, count, row_mod, row)) * stride) : 0;
  __nv_bfloat16* hr = h + std::size_t(row) * cols;
  __nv_bfloat16* yr = out + std::size_t(local) * cols;
  __shared__ float shared[block_threads / warp_size];

  if (res_y) {
    const __nv_bfloat16* ry = res_y + std::size_t(row) * cols;
    const float* rg = res_gate ? (res_gate + mod_off) : nullptr;
    for (int c = threadIdx.x; c < cols; c += block_threads) {
      const float g = rg ? rg[c] : 1.f;
      hr[c] = __float2bfloat16_rn(fmaf(__bfloat162float(ry[c]), g, __bfloat162float(hr[c])));
    }
    __syncthreads();
  }

  float mean = 0.f;
  if constexpr (CenterMean) {
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += block_threads) sum += __bfloat162float(hr[c]);
    mean = kernels::block_reduce_sum<block_threads>(sum, shared) / float(cols);
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float d = __bfloat162float(hr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<block_threads>(ss, shared) / float(cols) + eps);
  const float* row_shift = shift ? (shift + mod_off) : nullptr;
  const float* row_scale = scale ? (scale + mod_off) : nullptr;

  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float w = weight ? __bfloat162float(weight[c]) : 1.f;
    const float sh = row_shift ? row_shift[c] : 0.f;
    const float sc = row_scale ? row_scale[c] : 0.f;
    const float normed = (__bfloat162float(hr[c]) - mean) * inv * w;
    yr[c] = __float2bfloat16_rn(fmaf(normed, 1.f + sc, sh));
  }
}

template <bool HasResidual>
__global__ void __launch_bounds__(block_threads, 1)
ada_norm_slice_vec8_kernel(uint4* __restrict__ h, const uint4* __restrict__ res_y, const float* __restrict__ res_gate,
                           const uint4* __restrict__ weight, float eps, const float* __restrict__ shift,
                           const float* __restrict__ scale, int stride, const Range* __restrict__ ranges,
                           int range_count, const std::int32_t* __restrict__ row_mod, int row_begin, int row_count,
                           int width, uint4* __restrict__ out) {
  constexpr int k_max_norm_vecs = 24;
  const int vectors = width / vector_width, lane = int(threadIdx.x) & 31;
  const int warp = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int warps = (int(gridDim.x) * int(blockDim.x)) >> 5;
  for (int local = warp; local < row_count; local += warps) {
    const int row = row_begin + local;
    int mod = 0;
    if (lane == 0) mod = find_mod(ranges, range_count, row_mod, row);
    mod = __shfl_sync(0xffffffffu, mod, 0);
    const std::size_t mod_off = std::size_t(mod) * stride;
    uint4 held[k_max_norm_vecs];
    float sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < k_max_norm_vecs; ++i) {
      const int v = lane + i * warp_size;
      if (v >= vectors) continue;
      const std::size_t h_idx = std::size_t(row) * vectors + v;
      held[i] = h[h_idx];
      Floats8 a = unpack(held[i]);
      if constexpr (HasResidual) {
        const Floats8 yv = unpack(res_y[h_idx]);
        const Floats8 gv = load_floats(res_gate + mod_off + v * vector_width);
#pragma unroll
        for (int k = 0; k < vector_width; ++k) a.v[k] = fmaf(yv.v[k], gv.v[k], a.v[k]);
        held[i] = pack(a);
        h[h_idx] = held[i];
        a = unpack(held[i]);
      }
#pragma unroll
      for (int k = 0; k < vector_width; ++k) sum_sq = fmaf(a.v[k], a.v[k], sum_sq);
    }
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    const float inv = rsqrtf(sum_sq / float(width) + eps);
#pragma unroll
    for (int i = 0; i < k_max_norm_vecs; ++i) {
      const int v = lane + i * warp_size;
      if (v >= vectors) continue;
      const Floats8 a = unpack(held[i]);
      const Floats8 g = unpack(weight[v]);
      const Floats8 sh = load_floats(shift + mod_off + v * vector_width);
      const Floats8 sc = load_floats(scale + mod_off + v * vector_width);
      Floats8 res;
#pragma unroll
      for (int k = 0; k < vector_width; ++k) res.v[k] = fmaf(a.v[k] * inv * g.v[k], 1.f + sc.v[k], sh.v[k]);
      out[std::size_t(local) * vectors + v] = pack(res);
    }
  }
}

__global__ void __launch_bounds__(block_threads)
gate_broadcast_vec8_kernel(uint4* __restrict__ h, const uint4* __restrict__ y, const float* __restrict__ scale,
                           int stride, const Range* __restrict__ ranges, int count,
                           const std::int32_t* __restrict__ row_mod, int row_begin, int rows, int vec_cols) {
  const int vc = int(blockIdx.x) * block_threads + threadIdx.x;
  if (vc >= vec_cols) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int local = int(blockIdx.y); local < rows; local += int(gridDim.y)) {
    const std::size_t mod_off =
        (row_mod || (ranges && count > 0)) ? (std::size_t(find_mod(ranges, count, row_mod, row_begin + local)) * stride) : 0;
    const std::size_t idx = std::size_t(local) * vec_cols + vc;
    const Floats8 hv = unpack(l2::ld_kv<l2::Evict::first>(h + idx, pol));
    const Floats8 yv = unpack(l2::ld_stream<l2::Evict::first>(y + idx, pol));
    Floats8 res;
    if (scale) {
      const Floats8 gv = load_floats(scale + mod_off + vc * vector_width);
#pragma unroll
      for (int k = 0; k < vector_width; ++k) res.v[k] = fmaf(yv.v[k], gv.v[k], hv.v[k]);
    } else {
#pragma unroll
      for (int k = 0; k < vector_width; ++k) res.v[k] = yv.v[k] + hv.v[k];
    }
    l2::st16<l2::Evict::first>(h + idx, pack(res), pol);
  }
}

__global__ void __launch_bounds__(block_threads)
gate_broadcast_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                      const float* __restrict__ scale, int stride, const Range* __restrict__ ranges, int count,
                      const std::int32_t* __restrict__ row_mod, int row_begin, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) return;
  const int local = int(i / std::size_t(cols));
  const int c = int(i % std::size_t(cols));
  const std::size_t mod_off =
      (row_mod || (ranges && count > 0)) ? (std::size_t(find_mod(ranges, count, row_mod, row_begin + local)) * stride) : 0;
  const float g = scale ? scale[mod_off + c] : 1.f;
  h[i] = __float2bfloat16_rn(fmaf(__bfloat162float(y[i]), g, __bfloat162float(h[i])));
}

enum class ActKind : int { gelu_tanh, gelu_exact, silu };

template <ActKind Kind, bool FastExp = false>
__device__ __forceinline__ float apply_act(float x) {
  if constexpr (Kind == ActKind::gelu_tanh) {
    constexpr float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
  } else if constexpr (Kind == ActKind::gelu_exact) {
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
  } else {
    if constexpr (FastExp) return x / (1.0f + __expf(-x));
    else return x / (1.0f + expf(-x));
  }
}

template <ActKind Kind>
__global__ void __launch_bounds__(block_threads)
act_inplace_bf16_vec8_kernel(__nv_bfloat16* __restrict__ x, std::size_t count) {
  const std::size_t n_vecs = count >> 3;
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < n_vecs) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    uint4* xv = reinterpret_cast<uint4*>(x);
    Floats8 v = unpack(l2::ld_kv<l2::Evict::first>(xv + i, pol));
#pragma unroll
    for (int k = 0; k < vector_width; ++k) v.v[k] = apply_act<Kind, true>(v.v[k]);
    l2::st16<l2::Evict::first>(xv + i, pack(v), pol);
  } else if (i < n_vecs + (count & 7u)) {
    const std::size_t idx = (n_vecs << 3) + (i - n_vecs);
    x[idx] = __float2bfloat16_rn(apply_act<Kind, true>(__bfloat162float(x[idx])));
  }
}

template <ActKind Kind>
__global__ void __launch_bounds__(block_threads)
act_inplace_f32_vec4_kernel(float* __restrict__ x, std::size_t count) {
  const std::size_t n_vecs = count >> 2;
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < n_vecs) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    uint4* xv = reinterpret_cast<uint4*>(x);
    const uint4 raw = l2::ld_kv<l2::Evict::first>(xv + i, pol);
    float4 v = *reinterpret_cast<const float4*>(&raw);
    v.x = apply_act<Kind, false>(v.x);
    v.y = apply_act<Kind, false>(v.y);
    v.z = apply_act<Kind, false>(v.z);
    v.w = apply_act<Kind, false>(v.w);
    l2::st16<l2::Evict::first>(xv + i, *reinterpret_cast<const uint4*>(&v), pol);
  } else if (i < n_vecs + (count & 3u)) {
    const std::size_t idx = (n_vecs << 2) + (i - n_vecs);
    x[idx] = apply_act<Kind, false>(x[idx]);
  }
}

template <class T, ActKind Kind>
__global__ void __launch_bounds__(block_threads)
act_inplace_kernel(T* __restrict__ x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) x[i] = from_f32<T>(apply_act<Kind, std::is_same_v<T, __nv_bfloat16>>(to_f32(x[i])));
}

__global__ void __launch_bounds__(block_threads)
swiglu_strip_vec8_kernel(const __nv_bfloat16* __restrict__ fc1, int row_begin, int row_count, int cols,
                         __nv_bfloat16* __restrict__ out) {
  const std::size_t vecs = std::size_t(cols) / vector_width;
  const std::size_t idx = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (idx >= std::size_t(row_count) * vecs) return;
  const int row = row_begin + int(idx / vecs), col = int((idx % vecs) * vector_width);
  const __nv_bfloat16* r = fc1 + std::size_t(row) * (std::size_t(cols) * 2);
  const Floats8 g = unpack(*reinterpret_cast<const uint4*>(r + col));
  const Floats8 u = unpack(*reinterpret_cast<const uint4*>(r + cols + col));
  Floats8 res;
#pragma unroll
  for (int k = 0; k < vector_width; ++k) res.v[k] = apply_act<ActKind::silu, true>(g.v[k]) * u.v[k];
  reinterpret_cast<uint4*>(out)[idx] = pack(res);
}

template <int Threads = block_threads, class Kernel>
int resident_blocks_cached(Kernel kernel) {
  static std::atomic<int> cached[16]{};
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  if (device >= 0 && device < 16) {
    const int n = cached[device].load(std::memory_order_relaxed);
    if (n > 0) return n;
  }
  int sms = 0, per_sm = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, reinterpret_cast<const void*>(kernel), Threads, 0));
  const int blocks = sms * (per_sm > 0 ? per_sm : 1);
  if (device >= 0 && device < 16) cached[device].store(blocks, std::memory_order_relaxed);
  return blocks;
}

void require_vectors(const void* pointer, const char* name, int width) {
  if (width % vector_width != 0 || reinterpret_cast<std::uintptr_t>(pointer) % 16 != 0)
    throw std::invalid_argument(std::string("norm: ") + name + " needs a width of a multiple of 8 and a 16-byte aligned pointer");
}

template <bool CenterMean, class ActT, class WeightT>
void launch_row_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,
                     float eps, ActT* out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  if constexpr (std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<ActT, __half>) {
    const bool aligned16 = (cols % vector_width == 0) && (cols <= 8192) &&
                           (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(out) % 16 == 0) &&
                           (!weight || reinterpret_cast<std::uintptr_t>(weight) % 16 == 0) &&
                           (!bias || reinterpret_cast<std::uintptr_t>(bias) % 16 == 0);
    if (aligned16) {
      const int vecs = cols / vector_width;
      const auto* xv = reinterpret_cast<const uint4*>(x);
      auto* ov = reinterpret_cast<uint4*>(out);
      if (vecs <= 128) {
        row_norm_vec8_kernel<ActT, WeightT, CenterMean, 128, 1><<<rows, 128, 0, stream>>>(
            xv, weight, bias, rows, cols, eps, ov);
      } else if (vecs <= 256) {
        row_norm_vec8_kernel<ActT, WeightT, CenterMean, 256, 1><<<rows, 256, 0, stream>>>(
            xv, weight, bias, rows, cols, eps, ov);
      } else if (vecs <= 512) {
        row_norm_vec8_kernel<ActT, WeightT, CenterMean, 256, 2><<<rows, 256, 0, stream>>>(
            xv, weight, bias, rows, cols, eps, ov);
      } else {
        row_norm_vec8_kernel<ActT, WeightT, CenterMean, 256, 4><<<rows, 256, 0, stream>>>(
            xv, weight, bias, rows, cols, eps, ov);
      }
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  row_norm_kernel<ActT, WeightT, CenterMean><<<rows, block_threads, 0, stream>>>(
      x, weight, bias, rows, cols, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

template <class T, ActKind Kind>
void launch_act(T* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  if (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      if (count >= 8) {
        const std::size_t total = (count >> 3) + (count & 7u);
        act_inplace_bf16_vec8_kernel<Kind><<<blocks_for(total, block_threads), block_threads, 0, stream>>>(x, count);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    } else if constexpr (std::is_same_v<T, float>) {
      if (count >= 4) {
        const std::size_t total = (count >> 2) + (count & 3u);
        act_inplace_f32_vec4_kernel<Kind><<<blocks_for(total, block_threads), block_threads, 0, stream>>>(x, count);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
  }
  act_inplace_kernel<T, Kind><<<blocks_for(count, block_threads), block_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

template <bool PerRow, int Threads, int MaxPerThread>
void dispatch_modulate(const uint4* x, const uint4* weight, float eps, const float* shift, const float* scale,
                       int stride, const std::conditional_t<PerRow, std::int32_t, Range>* spec, int count_or_rows,
                       int width, uint4* out, cudaStream_t stream) {
  auto k = modulate_cta_kernel<PerRow, Threads, MaxPerThread>;
  k<<<resident_blocks_cached<Threads>(k), Threads, 0, stream>>>(
      x, weight, eps, shift, scale, stride, spec, count_or_rows, width, out);
}

template <bool PerRow>
void launch_modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                     const float* scale, int stride,
                     const std::conditional_t<PerRow, std::int32_t, Range>* spec, int count_or_rows, int width,
                     __nv_bfloat16* out, cudaStream_t stream) {
  if constexpr (PerRow) {
    if (count_or_rows <= 0) return;
  }
  require_vectors(x, "x", width);
  require_vectors(weight, "weight", width);
  require_vectors(out, "out", width);
  require_vectors(shift, "shift", width);
  require_vectors(scale, "scale", width);
  const int vectors = width / vector_width;
  if (vectors > 3 * block_threads)
    throw std::invalid_argument(PerRow ? "norm: modulate_rows holds rows up to 6144 wide"
                                       : "norm: modulate holds rows up to 6144 wide");
  const auto* xv = reinterpret_cast<const uint4*>(x);
  const auto* wv = reinterpret_cast<const uint4*>(weight);
  auto* ov = reinterpret_cast<uint4*>(out);
  constexpr int k_norm_threads = 224;
  if (width % 256 == 0) {
    const int n_groups = width / 256;
    if (n_groups <= 7) dispatch_modulate<PerRow, k_norm_threads, 1>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
    else if (n_groups <= 14) dispatch_modulate<PerRow, k_norm_threads, 2>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
    else if (n_groups <= 21) dispatch_modulate<PerRow, k_norm_threads, 3>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
    else dispatch_modulate<PerRow, k_norm_threads, 4>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
  } else if (vectors <= block_threads) {
    dispatch_modulate<PerRow, block_threads, 1>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
  } else if (vectors <= 2 * block_threads) {
    dispatch_modulate<PerRow, block_threads, 2>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
  } else if constexpr (PerRow) {
    dispatch_modulate<PerRow, k_norm_threads, 4>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
  } else {
    dispatch_modulate<PerRow, block_threads, 3>(xv, wv, eps, shift, scale, stride, spec, count_or_rows, width, ov, stream);
  }
  CUDA_CHECK(cudaGetLastError());
}

}

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream, int curve_dim) {
  if (curve_dim <= 0) throw std::invalid_argument("norm::project_adaln: curve_dim must be positive");
  if (n < 0 || outputs < 0) throw std::invalid_argument("norm::project_adaln: n and outputs must be non-negative");
  if (!curve || !w || !bias || !out) throw std::invalid_argument("norm::project_adaln: null pointer");
  if (n == 0 || outputs == 0) return;
  const bool aligned16 =
      (reinterpret_cast<std::uintptr_t>(curve) & 15u) == 0 && (reinterpret_cast<std::uintptr_t>(w) & 15u) == 0;
  if (curve_dim == vector_width && aligned16) {
    project_kernel_rank8<<<blocks_for(outputs, block_threads), block_threads, 0, stream>>>(
        curve, n, reinterpret_cast<const uint4*>(w), bias, outputs, out);
  } else {
    project_kernel_generic<<<blocks_for(outputs, block_threads), block_threads, 0, stream>>>(
        curve, n, w, bias, outputs, curve_dim, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
              const float* scale, int stride, const Range* ranges, int count, int width, __nv_bfloat16* out,
              cudaStream_t stream) {
  launch_modulate<false>(x, weight, eps, shift, scale, stride, ranges, count, width, out, stream);
}

void modulate_rows(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                   const float* scale, int stride, const std::int32_t* row_mod, int rows, int width,
                   __nv_bfloat16* out, cudaStream_t stream) {
  launch_modulate<true>(x, weight, eps, shift, scale, stride, row_mod, rows, width, out, stream);
}

void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
          int width, cudaStream_t stream) {
  require_vectors(x, "x", width);
  require_vectors(y, "y", width);
  require_vectors(gate, "gate", width);
  gate_kernel<<<resident_blocks_cached(gate_kernel), block_threads, 0, stream>>>(
      reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(y), gate, stride, ranges, count, width);
  CUDA_CHECK(cudaGetLastError());
}

void gate_rows(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride,
               const std::int32_t* row_mod, int rows, int width, cudaStream_t stream) {
  if (rows <= 0) return;
  require_vectors(x, "x", width);
  require_vectors(y, "y", width);
  require_vectors(gate, "gate", width);
  gate_rows_kernel<<<resident_blocks_cached(gate_rows_kernel), block_threads, 0, stream>>>(
      reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(y), gate, stride, row_mod, rows, width);
  CUDA_CHECK(cudaGetLastError());
}

#define TELA_DEFINE_RMS_NORM(ActT, WeightT)                                                           \
  void rms_norm(const ActT* x, const WeightT* weight, int rows, int cols, float eps, ActT* out,     \
                cudaStream_t stream) {                                                              \
    launch_row_norm<false>(x, weight, static_cast<const WeightT*>(nullptr), rows, cols, eps, out,   \
                           stream);                                                                 \
  }
TELA_DEFINE_RMS_NORM(__nv_bfloat16, __nv_bfloat16)
TELA_DEFINE_RMS_NORM(__half, __half)
TELA_DEFINE_RMS_NORM(__nv_bfloat16, float)
TELA_DEFINE_RMS_NORM(__half, float)
#undef TELA_DEFINE_RMS_NORM

#define TELA_DEFINE_LAYER_NORM(ActT, WeightT)                                                         \
  void layer_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,    \
                  float eps, ActT* out, cudaStream_t stream) {                                      \
    launch_row_norm<true>(x, weight, bias, rows, cols, eps, out, stream);                           \
  }
TELA_DEFINE_LAYER_NORM(__nv_bfloat16, __nv_bfloat16)
TELA_DEFINE_LAYER_NORM(__nv_bfloat16, __half)
TELA_DEFINE_LAYER_NORM(__nv_bfloat16, float)
TELA_DEFINE_LAYER_NORM(__half, __nv_bfloat16)
TELA_DEFINE_LAYER_NORM(__half, __half)
TELA_DEFINE_LAYER_NORM(__half, float)
TELA_DEFINE_LAYER_NORM(float, __nv_bfloat16)
TELA_DEFINE_LAYER_NORM(float, __half)
TELA_DEFINE_LAYER_NORM(float, float)
#undef TELA_DEFINE_LAYER_NORM

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(dst) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(src) % 16 == 0) && ((count & 7u) == 0);
  if (aligned16) {
    const std::size_t n_vecs = count >> 3;
    add_inplace_bf16_vec8_kernel<<<blocks_for(n_vecs, block_threads), block_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), n_vecs);
  } else {
    const bool aligned4 = (reinterpret_cast<std::uintptr_t>(dst) % 4 == 0) &&
                          (reinterpret_cast<std::uintptr_t>(src) % 4 == 0) && ((count & 1u) == 0);
    if (aligned4) {
      const std::size_t pairs = count >> 1;
      add_inplace_bf16_vec2_kernel<<<blocks_for(pairs, block_threads), block_threads, 0, stream>>>(
          reinterpret_cast<__nv_bfloat162*>(dst), reinterpret_cast<const __nv_bfloat162*>(src), pairs);
    } else {
      add_inplace_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(dst, src, count);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void ada_norm_slice(__nv_bfloat16* h, const __nv_bfloat16* res_y, const float* res_gate, const __nv_bfloat16* weight,
                    float eps, const float* shift, const float* scale, int stride, const Range* ranges, int count,
                    int row_begin, int row_count, int cols, bool center_mean, __nv_bfloat16* out, cudaStream_t stream,
                    const std::int32_t* row_mod) {
  if (row_count <= 0 || cols <= 0) return;
  auto aligned16 = [](const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
  const bool fast_vec8 = !center_mean && cols <= 6144 && (cols % vector_width) == 0 && (stride % vector_width) == 0 &&
                         weight != nullptr && shift != nullptr && scale != nullptr && aligned16(h) && aligned16(out) &&
                         aligned16(weight) && aligned16(shift) && aligned16(scale) &&
                         (!res_y || (res_gate != nullptr && aligned16(res_y) && aligned16(res_gate)));
  if (fast_vec8) {
    const int grid = std::min(1024, std::max(1, div_up(row_count, block_threads / warp_size)));
    if (res_y) {
      ada_norm_slice_vec8_kernel<true><<<grid, block_threads, 0, stream>>>(
          reinterpret_cast<uint4*>(h), reinterpret_cast<const uint4*>(res_y), res_gate,
          reinterpret_cast<const uint4*>(weight), eps, shift, scale, stride, ranges, count, row_mod, row_begin,
          row_count, cols, reinterpret_cast<uint4*>(out));
    } else {
      ada_norm_slice_vec8_kernel<false><<<grid, block_threads, 0, stream>>>(
          reinterpret_cast<uint4*>(h), nullptr, nullptr, reinterpret_cast<const uint4*>(weight), eps, shift, scale,
          stride, ranges, count, row_mod, row_begin, row_count, cols, reinterpret_cast<uint4*>(out));
    }
  } else if (center_mean) {
    ada_norm_kernel<true><<<row_count, block_threads, 0, stream>>>(
        h, res_y, res_gate, weight, eps, shift, scale, stride, ranges, count, row_mod, row_begin, row_count, cols, out);
  } else {
    ada_norm_kernel<false><<<row_count, block_threads, 0, stream>>>(
        h, res_y, res_gate, weight, eps, shift, scale, stride, ranges, count, row_mod, row_begin, row_count, cols, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rms_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                       const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  ada_norm_slice(const_cast<__nv_bfloat16*>(x), nullptr, nullptr, weight, eps, shift, scale, 0, nullptr, 0, 0, rows,
                 cols, false, out, stream);
}

void layer_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                         const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  ada_norm_slice(const_cast<__nv_bfloat16*>(x), nullptr, nullptr, weight, eps, shift, scale, 0, nullptr, 0, 0, rows,
                 cols, true, out, stream);
}

void gate_broadcast(__nv_bfloat16* h, const __nv_bfloat16* y, const float* scale, int rows, int cols,
                    cudaStream_t stream, int stride, const Range* ranges, int count, int row_begin,
                    const std::int32_t* row_mod) {
  if (rows <= 0 || cols <= 0) return;
  const bool aligned16 = (cols % vector_width == 0) &&
                         (reinterpret_cast<std::uintptr_t>(h) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(y) % 16 == 0) &&
                         (!scale || (reinterpret_cast<std::uintptr_t>(scale) % 16 == 0 && (stride % vector_width == 0)));
  if (aligned16) {
    const int vec_cols = cols / vector_width;
    const dim3 grid(static_cast<unsigned>(blocks_for(vec_cols, block_threads)),
                    static_cast<unsigned>(std::min(rows, 65535)));
    gate_broadcast_vec8_kernel<<<grid, block_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(h), reinterpret_cast<const uint4*>(y), scale, stride, ranges, count, row_mod,
        row_begin, rows, vec_cols);
  } else {
    const std::size_t total = std::size_t(rows) * cols;
    gate_broadcast_kernel<<<blocks_for(total, block_threads), block_threads, 0, stream>>>(
        h, y, scale, stride, ranges, count, row_mod, row_begin, rows, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream) {
  if (row_count <= 0 || cols <= 0) return;
  if (cols % vector_width != 0) throw std::invalid_argument("norm::swiglu_strip: cols must be divisible by 8");
  swiglu_strip_vec8_kernel<<<blocks_for(std::size_t(row_count) * (std::size_t(cols) / vector_width), block_threads),
                             block_threads, 0, stream>>>(fc1, row_begin, row_count, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

#define TELA_DEFINE_ACT(Name)                                                      \
  void Name(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {          \
    launch_act<__nv_bfloat16, ActKind::Name>(x, count, stream);                  \
  }                                                                              \
  void Name(float* x, std::size_t count, cudaStream_t stream) {                  \
    launch_act<float, ActKind::Name>(x, count, stream);                          \
  }
TELA_DEFINE_ACT(gelu_tanh)
TELA_DEFINE_ACT(gelu_exact)
TELA_DEFINE_ACT(silu)
#undef TELA_DEFINE_ACT

namespace {

__global__ void __launch_bounds__(block_threads)
add_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + src[i]);
}

template <class Src, class Dst>
__global__ void __launch_bounds__(block_threads)
cast_kernel(const Src* __restrict__ src, Dst* __restrict__ dst, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = tela::from_f32<Dst>(tela::to_f32(src[i]));
}

template <class Src, class Dst>
void launch_cast(const Src* src, Dst* dst, std::size_t count, cudaStream_t stream, const char* op) {
  if (count == 0) return;
  TELA_CHECK(src != nullptr && dst != nullptr, std::string(op) + ": null pointer");
  TELA_CHECK(!tela::overlaps(src, count * sizeof(Src), dst, count * sizeof(Dst)),
             std::string(op) + ": src overlaps dst");
  cast_kernel<Src, Dst><<<blocks_for(count, block_threads), block_threads, 0, stream>>>(src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(block_threads)
f16_to_bf16_inplace_vec8_kernel(uint4* data, std::size_t n_vec8) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= n_vec8) return;
  const uint4 u = data[i];
  const std::uint32_t words[4] = {u.x, u.y, u.z, u.w};
  std::uint32_t out_w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[k]));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    out_w[k] = *reinterpret_cast<const std::uint32_t*>(&b);
  }
  data[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

__global__ void __launch_bounds__(block_threads)
f16_to_bf16_inplace_scalar_kernel(std::uint16_t* data, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= count) return;
  const __half h = *reinterpret_cast<const __half*>(&data[i]);
  const __nv_bfloat16 b = __float2bfloat16_rn(__half2float(h));
  data[i] = *reinterpret_cast<const std::uint16_t*>(&b);
}

}  // namespace

void add_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(dst != nullptr && src != nullptr, "norm::add_f32_to_bf16: null pointer");
  TELA_CHECK(!tela::overlaps(dst, count * sizeof(__nv_bfloat16), src, count * sizeof(float)),
           "norm::add_f32_to_bf16: dst overlaps src");
  add_f32_to_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  launch_cast(src, dst, count, stream, "norm::f32_to_bf16");
}

void bf16_to_f32(const __nv_bfloat16* x, float* out, std::size_t count, cudaStream_t stream) {
  launch_cast(x, out, count, stream, "norm::bf16_to_f32");
}

void f16_to_f32(const __half* src, float* dst, std::size_t count, cudaStream_t stream) {
  launch_cast(src, dst, count, stream, "norm::f16_to_f32");
}

void f16_to_bf16_inplace(void* data, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(data != nullptr, "norm::f16_to_bf16_inplace: null pointer");
  if ((count & 7u) == 0 && (reinterpret_cast<std::uintptr_t>(data) & 15u) == 0) {
    const std::size_t n8 = count >> 3;
    f16_to_bf16_inplace_vec8_kernel<<<blocks_for(n8, block_threads), block_threads, 0, stream>>>(
        static_cast<uint4*>(data), n8);
  } else {
    f16_to_bf16_inplace_scalar_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(
        static_cast<std::uint16_t*>(data), count);
  }
  CUDA_CHECK(cudaGetLastError());
}

}
