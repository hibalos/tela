#include "models/h3/kernels/looped.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/blas.h"
#include "models/h3/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::model::looped {
namespace {

constexpr int k_threads = 256;
constexpr int k_warps = k_threads / 32;

__global__ void reentry_kernel(History s, Bf* h, int width, float mix, bool first) {
  const std::size_t start = std::size_t(blockIdx.x) * width;
  __shared__ float sums[k_warps];
  float e2 = 0, d2 = 0, a2 = 0;
  for (int j = threadIdx.x; j < width; j += k_threads) {
    const auto i = start + j;
    const float entry = float(s.entry[i]), cur = float(h[i]);
    const float delta = cur - (first ? entry : float(s.previous[i]));
    const float anchor = entry + mix * (cur - entry);
    e2 += entry * entry;
    d2 += delta * delta;
    a2 += anchor * anchor;
  }
  const float inv = 1.f / float(width);
  const float entry_rms = sqrtf(kernels::block_reduce_sum<k_threads>(e2, sums) * inv + 1e-6f);
  const float dn = rsqrtf(kernels::block_reduce_sum<k_threads>(d2, sums) * inv + 1e-6f);
  const float scale = entry_rms * rsqrtf(kernels::block_reduce_sum<k_threads>(a2, sums) * inv + 1e-6f);
  for (int j = threadIdx.x; j < width; j += k_threads) {
    const auto i = start + j;
    const float entry = float(s.entry[i]), cur = float(h[i]);
    s.delta[i] = __float2bfloat16((cur - (first ? entry : float(s.previous[i]))) * dn);
    s.previous[i] = h[i];
    h[i] = s.anchor[i] = __float2bfloat16((entry + mix * (cur - entry)) * scale);
  }
}

__global__ void silu_bias_kernel(Bf* x, const Bf* bias, int rank, int count) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  const float a = float(x[i]) + float(bias[i % rank]);
  x[i] = __float2bfloat16(a / (1.f + expf(-a)));
}

__global__ void ram_kernel(Bf* h, const Bf* params, int width, float eta, int count) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  const int j = i + (i / width) * width;
  const float gamma = eta * tanhf(float(params[j])), beta = eta * tanhf(float(params[j + width]));
  h[i] = __float2bfloat16(float(h[i]) * (1.f + gamma) + beta);
}

__global__ void update_kernel(Bf* h, History s, int width, const float* alpha, float audio_alpha,
                              const std::uint8_t* kinds, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float a = kinds[i / width] == 2 ? audio_alpha : alpha[i % width];
  h[i] = __float2bfloat16(float(s.previous[i]) + a * (float(h[i]) - float(s.anchor[i])));
}

__global__ void xsa_kernel(Bf* __restrict__ out, const Bf* __restrict__ value, int group_heads,
                           int out_stride, int value_stride, const std::uint8_t* kinds, float gate) {
  const int row = blockIdx.x, head = int(blockIdx.y) * k_warps + int(threadIdx.x / 32);
  if (head >= group_heads || kinds[row] != 1) return;
  const int col = head * head_dim + 4 * int(threadIdx.x & 31);
  auto* dst = reinterpret_cast<uint2*>(out + std::size_t(row) * out_stride + col);
  float o[4], v[4];
  attn::unpack_bf16x4(*dst, o);
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(value + std::size_t(row) * value_stride + col), v);
  float dot = 0.f, norm = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dot += o[i] * v[i];
    norm += v[i] * v[i];
  }
  const float a = gate * kernels::warp_reduce_sum(dot) / fmaxf(kernels::warp_reduce_sum(norm), 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] -= a * v[i];
  *dst = attn::pack_bf16x4(o);
}

__global__ void integrate_kernel(float* x, const float* rows, int frames, float dt, float* previous, float ratio) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(audio_in) * audio_streams * frames) return;
  const std::size_t n = std::size_t(frames) * audio_streams;
  const float v = rows[(i % n) * audio_in + i / n];
  const float slope = ratio != 0.f ? (1.f + ratio) * v - ratio * previous[i] : v;
  x[i] += dt * slope;
  if (previous) previous[i] = v;
}

}

void reenter(History state, Bf* h, int rows, int width, float mix, bool first, cudaStream_t stream) {
  if (!state.entry || !state.previous || !state.anchor || !state.delta || !h || rows <= 0 || width <= 0)
    throw std::invalid_argument("invalid recurrent state");
  reentry_kernel<<<rows, k_threads, 0, stream>>>(state, h, width, mix, first);
  CUDA_CHECK(cudaGetLastError());
}

void modulate(Bf* h, const Bf* delta, int rows, int width, Ram ram, int pass, float eta,
              Bf* scratch, int chunk, cudaStream_t stream) {
  if (!h || !delta || !ram.down || !ram.up || !ram.bias || !scratch || chunk <= 0 || width <= 0 ||
      ram.rank <= 0 || pass < 0 || rows <= 0)
    throw std::invalid_argument("invalid RAM projection");
  Bf* params = scratch + std::size_t(chunk) * ram.rank;
  for (int r = 0; r < rows; r += chunk) {
    const int n = std::min(chunk, rows - r);
    const auto offset = std::size_t(r) * width;
    linear::dense_gemm({.w = ram.down, .x = delta + offset, .y = scratch, .m = n, .n = ram.rank, .k = width,
                        .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF}, stream);
    silu_bias_kernel<<<blocks_for(std::size_t(n) * ram.rank, k_threads), k_threads, 0, stream>>>(
        scratch, ram.bias + std::size_t(pass) * ram.rank, ram.rank, n * ram.rank);
    CUDA_CHECK(cudaGetLastError());
    linear::dense_gemm({.w = ram.up, .x = scratch, .y = params, .m = n, .n = 2 * width, .k = ram.rank,
                        .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF}, stream);
    ram_kernel<<<blocks_for(std::size_t(n) * width, k_threads), k_threads, 0, stream>>>(
        h + offset, params, width, eta, n * width);
    CUDA_CHECK(cudaGetLastError());
  }
}

void write_back(Bf* h, const History& state, int rows, int width, const float* alpha, float audio_alpha,
                const std::uint8_t* kinds, cudaStream_t stream) {
  if (!h || !state.previous || !state.anchor || !alpha || !kinds || rows <= 0 || width <= 0)
    throw std::invalid_argument("invalid recurrent output");
  const auto count = std::size_t(rows) * width;
  update_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(h, state, width, alpha, audio_alpha, kinds, count);
  CUDA_CHECK(cudaGetLastError());
}

void xsa(Bf* out, const Bf* v, int rows, int group_heads, int out_stride, int value_stride,
         const std::uint8_t* kinds, float gate, cudaStream_t stream) {
  if (!out || !v || !kinds || rows <= 0 || group_heads <= 0 ||
      std::min(out_stride, value_stride) < group_heads * head_dim || out_stride % 4 || value_stride % 4)
    throw std::invalid_argument("invalid XSA layout");
  xsa_kernel<<<dim3(rows, div_up(group_heads, k_warps)), k_threads, 0, stream>>>(
      out, v, group_heads, out_stride, value_stride, kinds, gate);
  CUDA_CHECK(cudaGetLastError());
}

void integrate_audio(float* x, const float* rows, int frames, float dt, float* previous, float ratio,
                     cudaStream_t stream) {
  if (!x || !rows || frames < 1 || (ratio != 0.f && !previous)) throw std::invalid_argument("invalid audio state");
  integrate_kernel<<<blocks_for(std::size_t(frames) * audio_in * audio_streams, k_threads), k_threads, 0, stream>>>(
      x, rows, frames, dt, previous, ratio);
  CUDA_CHECK(cudaGetLastError());
}

}
