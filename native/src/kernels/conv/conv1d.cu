#include "kernels/conv/conv1d.h"
#include "kernels/conv/conv1d_device.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::kernels {

namespace {

constexpr int k_block = 256;

__device__ __forceinline__ float snake_inv_alpha(float a) {
  const float d = a + 1e-9f;
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  return fmaf(r, fmaf(-d, r, 1.f), r);
}

__device__ __forceinline__ float snake_op(float x, float a, float inv_b) {
  return fmaf(sin_sq_fast(a * x), inv_b, x);
}

template <bool HasInvBeta>
__global__ void __launch_bounds__(k_block, 4)
snake1d_vec4_rows4_kernel(Seq1d x, const float* __restrict__ alpha, const float* __restrict__ inv_beta, Seq1d y) {
  if constexpr (!HasInvBeta) (void)inv_beta;
  const int vcols = x.cols >> 2;
  const int rows_per_cta = k_block / vcols;
  const int vc = int(threadIdx.x) % vcols;
  const int r_in = int(threadIdx.x) / vcols;
  const int base_r = int(blockIdx.x) * (rows_per_cta * 4) + r_in;
  if (base_r >= x.rows) return;
  const int s = int(blockIdx.y);
  const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + vc);
  float4 ia;
  if constexpr (HasInvBeta) {
    ia = __ldg(reinterpret_cast<const float4*>(inv_beta) + vc);
  } else {
    ia = make_float4(snake_inv_alpha(a.x), snake_inv_alpha(a.y), snake_inv_alpha(a.z), snake_inv_alpha(a.w));
  }
  const auto* xs = reinterpret_cast<const float4*>(seq1d_at(x, s));
  auto* ys = reinterpret_cast<float4*>(seq1d_at(y, s));
  auto apply = [&](const float4& v) -> float4 {
    return make_float4(snake_op(v.x, a.x, ia.x), snake_op(v.y, a.y, ia.y), snake_op(v.z, a.z, ia.z),
                       snake_op(v.w, a.w, ia.w));
  };
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r0 = base_r + (2 * p) * rows_per_cta;
    const int r1 = base_r + (2 * p + 1) * rows_per_cta;
    const bool ok0 = r0 < x.rows, ok1 = r1 < x.rows;
    const std::size_t vi0 = std::size_t(r0) * std::size_t(vcols) + std::size_t(vc);
    const std::size_t vi1 = std::size_t(r1) * std::size_t(vcols) + std::size_t(vc);
    const float4 v0 = ok0 ? xs[vi0] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 v1 = ok1 ? xs[vi1] : make_float4(0.f, 0.f, 0.f, 0.f);
    if (ok0) ys[vi0] = apply(v0);
    if (ok1) ys[vi1] = apply(v1);
  }
}

template <bool HasInvBeta>
__global__ void __launch_bounds__(k_block, 4)
snake1d_vec4_kernel(Seq1d x, const float* __restrict__ alpha, const float* __restrict__ inv_beta, Seq1d y) {
  if constexpr (!HasInvBeta) (void)inv_beta;
  const int vcols = x.cols >> 2;
  const std::size_t total = std::size_t(x.rows) * std::size_t(vcols);
  const std::size_t vi = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (vi >= total) return;
  const int s = int(blockIdx.y);
  const int vc = int(vi % std::size_t(vcols));
  const float4 v = l2::load_f32x4_cs(seq1d_at(x, s) + vi * 4u);
  const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + vc);
  float4 ia;
  if constexpr (HasInvBeta) {
    ia = __ldg(reinterpret_cast<const float4*>(inv_beta) + vc);
  } else {
    ia = make_float4(snake_inv_alpha(a.x), snake_inv_alpha(a.y), snake_inv_alpha(a.z), snake_inv_alpha(a.w));
  }
  const float4 out = make_float4(snake_op(v.x, a.x, ia.x), snake_op(v.y, a.y, ia.y), snake_op(v.z, a.z, ia.z),
                                 snake_op(v.w, a.w, ia.w));
  l2::store_f32x4_cs(seq1d_at(y, s) + vi * 4u, out);
}

template <bool HasInvBeta>
__global__ void __launch_bounds__(k_block)
snake1d_scalar_kernel(Seq1d x, const float* __restrict__ alpha, const float* __restrict__ inv_beta, Seq1d y) {
  if constexpr (!HasInvBeta) (void)inv_beta;
  const std::size_t row_elems = std::size_t(x.rows) * std::size_t(x.cols);
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= row_elems) return;
  const int s = int(blockIdx.y);
  const int c = int(i % std::size_t(x.cols));
  const int r = int(i / std::size_t(x.cols));
  const float a = alpha[c];
  float ia;
  if constexpr (HasInvBeta) {
    ia = inv_beta[c];
  } else {
    ia = snake_inv_alpha(a);
  }
  seq1d_at(y, s, r)[c] = snake_op(seq1d_at(x, s, r)[c], a, ia);
}

template <bool HasInvBeta>
void launch_snake1d(const Seq1d& x, const float* alpha, const float* inv_beta, const Seq1d& y, cudaStream_t stream) {
  const bool vec4_ok = (x.cols & 3) == 0 && is_aligned16(x.at(0)) && is_aligned16(y.at(0)) && is_aligned16(alpha) &&
                       (!HasInvBeta || is_aligned16(inv_beta));
  if (vec4_ok) {
    const int vcols = x.cols >> 2;
    if (vcols > 0 && (k_block % vcols) == 0) {
      const int rows_per_cta = (k_block / vcols) * 4;
      const dim3 grid(blocks_for(std::size_t(x.rows), rows_per_cta), unsigned(x.streams));
      snake1d_vec4_rows4_kernel<HasInvBeta><<<grid, k_block, 0, stream>>>(x, alpha, inv_beta, y);
    } else {
      const dim3 grid(blocks_for(std::size_t(x.rows) * std::size_t(vcols), k_block), unsigned(x.streams));
      snake1d_vec4_kernel<HasInvBeta><<<grid, k_block, 0, stream>>>(x, alpha, inv_beta, y);
    }
  } else {
    const dim3 grid(blocks_for(std::size_t(x.rows) * std::size_t(x.cols), k_block), unsigned(x.streams));
    snake1d_scalar_kernel<HasInvBeta><<<grid, k_block, 0, stream>>>(x, alpha, inv_beta, y);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_block)
grouped_conv1d_kernel(Seq1d x, const float* __restrict__ weight, const float* __restrict__ bias, Conv1dParams p,
                      Seq1d y) {
  const std::size_t row_elems = std::size_t(y.rows) * std::size_t(p.out_ch);
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= row_elems) return;
  const int s = int(blockIdx.y);
  const int oc = int(i % std::size_t(p.out_ch));
  const int r = int(i / std::size_t(p.out_ch));
  const int out_g = p.out_ch / p.groups;
  const int in_g = p.in_ch / p.groups;
  const int g = oc / out_g;
  const int ic0 = g * in_g;
  const std::size_t tap_stride = std::size_t(p.out_ch) * std::size_t(in_g);

  float acc = bias != nullptr ? bias[oc] : 0.f;
  const int base_in = r * p.stride - p.pad;
  for (int t = 0; t < p.taps; ++t) {
    const int in_r = base_in + t * p.dilation;
    if (in_r < 0 || in_r >= x.rows) continue;
    const float* xp = seq1d_at(x, s, in_r) + ic0;
    const float* wp = weight + std::size_t(t) * tap_stride + std::size_t(oc) * std::size_t(in_g);
    for (int ic = 0; ic < in_g; ++ic) acc = fmaf(xp[ic], wp[ic], acc);
  }
  float* dst = seq1d_at(y, s, r) + oc;
  *dst = p.accumulate ? (*dst + acc) : acc;
}

__global__ void __launch_bounds__(k_block)
transpose1d_kernel(Seq1d x, const float* __restrict__ weight, const float* __restrict__ bias, Conv1dParams p,
                   Seq1d y) {
  const std::size_t row_elems = std::size_t(y.rows) * std::size_t(p.out_ch);
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= row_elems) return;
  const int s = int(blockIdx.y);
  const int oc = int(i % std::size_t(p.out_ch));
  const int o = int(i / std::size_t(p.out_ch));
  const std::size_t tap_stride = std::size_t(p.out_ch) * std::size_t(p.in_ch);

  float acc = bias != nullptr ? bias[oc] : 0.f;
  for (int t = 0; t < p.taps; ++t) {
    const int num = o + p.pad - t;
    if (num < 0 || (num % p.stride) != 0) continue;
    const int in_r = num / p.stride;
    if (in_r >= x.rows) continue;
    const float* xp = seq1d_at(x, s, in_r);
    const float* wp = weight + std::size_t(t) * tap_stride + std::size_t(oc) * std::size_t(p.in_ch);
    for (int ic = 0; ic < p.in_ch; ++ic) acc = fmaf(xp[ic], wp[ic], acc);
  }
  float* dst = seq1d_at(y, s, o) + oc;
  *dst = p.accumulate ? (*dst + acc) : acc;
}

}

void zero_seq1d_halos(const Seq1d& seq, cudaStream_t stream) {
  TELA_CHECK(seq.data != nullptr && seq.rows >= 0 && seq.cols > 0 && seq.pad >= 0 && seq.streams > 0,
             "zero_seq1d_halos: invalid Seq1d");
  if (seq.pad == 0) return;
  const std::size_t pad_bytes = std::size_t(seq.pad) * std::size_t(seq.cols) * sizeof(float);
  const std::size_t band_stride = std::size_t(seq.rows + seq.pad) * std::size_t(seq.cols);
  for (int k = 0; k <= seq.streams; ++k) {
    CUDA_CHECK(cudaMemsetAsync(seq.data + std::size_t(k) * band_stride, 0, pad_bytes, stream));
  }
}

void snake1d(const Seq1d& x, const float* alpha, const Seq1d& y, cudaStream_t stream, const float* inv_beta) {
  TELA_CHECK(x.data != nullptr && alpha != nullptr && y.data != nullptr, "snake1d: null pointer");
  TELA_CHECK(x.rows > 0 && x.cols > 0 && x.streams > 0, "snake1d: invalid shape");
  TELA_CHECK(x.rows == y.rows && x.cols == y.cols && x.streams == y.streams, "snake1d: shape mismatch");
  if (inv_beta != nullptr) launch_snake1d<true>(x, alpha, inv_beta, y, stream);
  else launch_snake1d<false>(x, alpha, nullptr, y, stream);
}

void grouped_conv1d_f32(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p,
                        const Seq1d& y, cudaStream_t stream) {
  const dim3 grid(blocks_for(std::size_t(y.rows) * std::size_t(p.out_ch), k_block), unsigned(x.streams));
  grouped_conv1d_kernel<<<grid, k_block, 0, stream>>>(x, weight, bias, p, y);
  CUDA_CHECK(cudaGetLastError());
}

void transpose1d_f32(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
                     cudaStream_t stream) {
  const dim3 grid(blocks_for(std::size_t(y.rows) * std::size_t(p.out_ch), k_block), unsigned(x.streams));
  transpose1d_kernel<<<grid, k_block, 0, stream>>>(x, weight, bias, p, y);
  CUDA_CHECK(cudaGetLastError());
}

}
