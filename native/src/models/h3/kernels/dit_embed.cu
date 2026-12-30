#include "models/h3/kernels/dit_embed.h"

#include "core/check.h"
#include "core/math.h"
#include "models/h3/config.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::embed {
namespace {

using model::audio_in;
using model::hidden;
using model::latent_channels;
using model::video_in;
constexpr int k_block = 256;

__device__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

void require(bool is_ok, const std::string& message) {
  if (!is_ok) throw std::invalid_argument("embed: " + message);
}

__global__ void patchify_kernel(const float* latent, int t, int h, int w, float* rows) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(t) * (h / 2) * (w / 2) * video_in) return;
  const int column = int(i % video_in);
  const std::size_t row = i / video_in;
  const int c = column / 4, dy = column / 2 % 2, dx = column % 2;
  const int x = int(row % (w / 2)), y = int(row / (w / 2) % (h / 2)), frame = int(row / (std::size_t(w / 2) * (h / 2)));
  rows[i] = round_bf16(latent[((std::size_t(c) * t + frame) * h + 2 * y + dy) * w + 2 * x + dx]);
}

__global__ void pack_audio_kernel(const float* latent, int a, float scale, float* rows) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(2) * a * audio_in) return;
  const int c = int(i % audio_in);
  const std::size_t row = i / audio_in;
  const int pair = int(row / a), step = int(row % a);
  rows[i] = round_bf16(round_bf16(latent[(std::size_t(c) * 2 + pair) * a + step]) * round_bf16(scale));
}

__global__ void denoise_kernel(const float* rows, int t, int h, int w, const float* x, float sigma,
                               const float* mask, float* out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(latent_channels) * t * h * w) return;
  const int px = int(i % w), py = int(i / w % h);
  const int frame = int(i / (std::size_t(w) * h) % t), c = int(i / (std::size_t(w) * h * t));
  const std::size_t row = (std::size_t(frame) * (h / 2) + py / 2) * (w / 2) + px / 2;
  float velocity = round_bf16(rows[row * video_in + c * 4 + py % 2 * 2 + px % 2]);
  if (mask) {
    const float m = mask[i];
    if (m < 1.f) velocity = __fmul_rn(velocity, fmaxf(m, 0.f));
  }
  out[i] = __fadd_rn(x[i], __fmul_rn(sigma, velocity));
}

constexpr int k_step_k = 16;

// 16x16 thread tile maps (tx, ty) to rows ty+16i / cols tx+16j with a_tile[k_step_k][BM+4] padding for bank-conflict-free smem reads.
template <int BM, int BN, class LoadA>
__device__ void multiply_tile(LoadA a, const __nv_bfloat16* w, int row0, int col0, int k, float (&acc)[BM / 16][BN / 16]) {
  __shared__ float a_tile[k_step_k][BM + 4];
  __shared__ float w_tile[k_step_k][BN];
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  for (int k0 = 0; k0 < k; k0 += k_step_k) {
    for (int e = threadIdx.x; e < BM * k_step_k; e += k_block) a_tile[e % k_step_k][e / k_step_k] = a(row0 + e / k_step_k, k0 + e % k_step_k);
    for (int e = threadIdx.x; e < BN * k_step_k; e += k_block)
      w_tile[e % k_step_k][e / k_step_k] = __bfloat162float(w[std::size_t(col0 + e / k_step_k) * k + k0 + e % k_step_k]);
    __syncthreads();
    for (int kk = 0; kk < k_step_k; ++kk) {
      float left[BM / 16], right[BN / 16];
      for (int i = 0; i < BM / 16; ++i) left[i] = a_tile[kk][ty + 16 * i];
      for (int j = 0; j < BN / 16; ++j) right[j] = w_tile[kk][tx + 16 * j];
      for (int i = 0; i < BM / 16; ++i)
        for (int j = 0; j < BN / 16; ++j) acc[i][j] = fmaf(left[i], right[j], acc[i][j]);
    }
    __syncthreads();
  }
}

constexpr int k_project_tile = 128;

struct PlainRows {
  const float* rows;
  int m, k;
  __device__ float operator()(int row, int column) const { return row < m ? rows[std::size_t(row) * k + column] : 0.f; }
};

__global__ void __launch_bounds__(k_block) project_kernel(PlainRows a, const __nv_bfloat16* w, const float* bias, __nv_bfloat16* y) {
  const int row0 = blockIdx.y * k_project_tile, col0 = blockIdx.x * k_project_tile;
  float acc[k_project_tile / 16][k_project_tile / 16] = {};
  multiply_tile<k_project_tile, k_project_tile>(a, w, row0, col0, a.k, acc);
  for (int i = 0; i < k_project_tile / 16; ++i) {
    const int row = row0 + threadIdx.x / 16 + 16 * i;
    if (row >= a.m) continue;
    for (int j = 0; j < k_project_tile / 16; ++j) {
      const int col = col0 + threadIdx.x % 16 + 16 * j;

      y[std::size_t(row) * hidden + col] = __float2bfloat16(acc[i][j] + round_bf16(bias[col]));
    }
  }
}

constexpr int k_head_rows = 64;

struct ModulatedRows {
  const __nv_bfloat16* x;
  const __nv_bfloat16* norm_weight;
  const float* shift;
  const float* scale;
  const float* rstd;
  const int* s_row_t;
  int m, row0;
  __device__ float operator()(int row, int column) const {
    if (row >= m) return 0.f;
    const std::size_t off = s_row_t ? std::size_t(s_row_t[row - row0]) * (2 * hidden) : 0;
    const float normed = round_bf16(__fmul_rn(__fmul_rn(__bfloat162float(x[std::size_t(row) * hidden + column]), rstd[row - row0]),
                                              __bfloat162float(norm_weight[column])));
    return __fadd_rn(__fmul_rn(normed, __fadd_rn(1.f, scale[off + column])), shift[off + column]);
  }
};

template <int OutDim>
__global__ void __launch_bounds__(k_block)
    head_kernel(const __nv_bfloat16* x, int m, const __nv_bfloat16* norm_weight, float eps, const float* shift, const float* scale,
                const __nv_bfloat16* w, const float* bias, const std::int32_t* row_t, float* y) {
  __shared__ float rstd[k_head_rows];
  __shared__ int s_row_t[k_head_rows];
  const int row0 = blockIdx.x * k_head_rows;

  if (row_t) {
    for (int r = threadIdx.x; r < k_head_rows; r += k_block)
      s_row_t[r] = (row0 + r < m) ? int(row_t[row0 + r]) : 0;
  }
  for (int r = threadIdx.x / 32; r < k_head_rows; r += k_block / 32) {
    float sum = 0.f;
    if (row0 + r < m)
      for (int c = threadIdx.x % 32; c < hidden; c += 32) {
        const float v = __bfloat162float(x[std::size_t(row0 + r) * hidden + c]);
        sum = fmaf(v, v, sum);
      }
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (threadIdx.x % 32 == 0) rstd[r] = rsqrtf(sum / hidden + eps);
  }
  __syncthreads();
  float acc[k_head_rows / 16][OutDim / 16] = {};
  multiply_tile<k_head_rows, OutDim>(ModulatedRows{x, norm_weight, shift, scale, rstd, row_t ? s_row_t : nullptr, m, row0},
                                     w, row0, 0, hidden, acc);
  for (int i = 0; i < k_head_rows / 16; ++i) {
    const int row = row0 + threadIdx.x / 16 + 16 * i;
    if (row >= m) continue;
    for (int j = 0; j < OutDim / 16; ++j) {
      const int col = threadIdx.x % 16 + 16 * j;
      y[std::size_t(row) * OutDim + col] = acc[i][j] + bias[col];
    }
  }
}

constexpr int k_rope_pairs = 48;

__global__ void rope_kernel(const double* positions, int rows, const float* inv_freq, __nv_bfloat16* out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(rows) * k_rope_pairs) return;
  const int pair = int(i % k_rope_pairs);
  const float angle = float(positions[i / k_rope_pairs * 3 + pair / 16]) * inv_freq[pair % 16];
  const float c = cosf(angle), s = sinf(angle);
  __nv_bfloat16* matrix = out + i * 4;
  matrix[0] = __float2bfloat16(c);
  matrix[1] = __float2bfloat16(-s);
  matrix[2] = __float2bfloat16(s);
  matrix[3] = __float2bfloat16(c);
}

constexpr int k_curve_points = 1025;

__global__ void curve_kernel(const float* __restrict__ table, const float* __restrict__ t, int n, int curve_dim,
                             float* __restrict__ out) {
  const std::size_t width = static_cast<std::size_t>(curve_dim);
  const std::size_t total = static_cast<std::size_t>(n) * width;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::size_t row = i / width;
  const std::size_t col = i % width;
  const float position = fminf(fmaxf(t[row], 0.f), 1.f) * float(k_curve_points - 1);
  const int low = min(int(floorf(position)), k_curve_points - 2);
  const float weight = position - float(low);
  const float start = table[static_cast<std::size_t>(low) * width + col];
  const float end = table[static_cast<std::size_t>(low + 1) * width + col];
  out[i] = fabsf(weight) < 0.5f ? start + weight * (end - start) : end - (end - start) * (1.f - weight);
}

__global__ void denoise_audio_kernel(const float* rows, int audio_t, const float* x_audio, float sigma_v, float sigma_a,
                                     float audio_scale, float* out, const float* vel_mask) {
  const std::size_t total = std::size_t(audio_in) * 2 * audio_t;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int step = int(i % audio_t);
  const int pair = int(i / audio_t % 2);
  const int c = int(i / (std::size_t(audio_t) * 2));
  const std::size_t row = std::size_t(pair) * audio_t + step;
  const float raw_out = -round_bf16(rows[row * audio_in + c]);
  const float masked_raw = vel_mask != nullptr ? __fmul_rn(raw_out, fmaxf(vel_mask[i], 0.f)) : raw_out;
  const float x_src = x_audio[i];
  float vel = masked_raw;
  if (audio_scale != 1.f) {
    const float carry = sigma_a / fmaxf(sigma_v, 1e-6f);
    const float x_real = round_bf16(round_bf16(x_src) * round_bf16(carry));
    const float vel_scale = round_bf16(1.f + (audio_scale - 1.f) * sigma_a);
    vel = __fadd_rn(__fmul_rn(1.f - audio_scale, x_real), __fmul_rn(vel_scale, masked_raw));
  }
  out[i] = __fadd_rn(x_src, __fmul_rn(-sigma_v, vel));
}

struct PddWeights {
  float w[64];
  int count;
};

constexpr int k_vec = 8;
static_assert(hidden % k_vec == 0);

__global__ void __launch_bounds__(k_block) broadcast_kernel(const float* __restrict__ bias, std::size_t vectors,
                                                            uint4* __restrict__ out) {
  const std::size_t v = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= vectors) return;
  const int col = int(v % (hidden / k_vec)) * k_vec;
  uint4 packed;
  auto* lanes = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
  for (int k = 0; k < k_vec; ++k) lanes[k] = __float2bfloat16(bias[col + k]);
  out[v] = packed;
}

__global__ void __launch_bounds__(k_block) add_control_skip_kernel(const uint4* __restrict__ skip,
                                                                   const float* __restrict__ bias, float scale,
                                                                   const uint4* base, std::size_t vectors, uint4* out) {
  const std::size_t v = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= vectors) return;
  const int col = int(v % (hidden / k_vec)) * k_vec;
  const uint4 s = skip[v], h = base[v];
  const auto* s_lanes = reinterpret_cast<const __nv_bfloat16*>(&s);
  const auto* h_lanes = reinterpret_cast<const __nv_bfloat16*>(&h);
  uint4 packed;
  auto* lanes = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
  for (int k = 0; k < k_vec; ++k) {
    const float hint = round_bf16(round_bf16(__bfloat162float(s_lanes[k]) + bias[col + k]) * scale);
    lanes[k] = __float2bfloat16(__bfloat162float(h_lanes[k]) + hint);
  }
  out[v] = packed;
}

template <class T>
__global__ void blend_pdd_kernel(const T* bank, std::size_t stride, int start, PddWeights pw, T* out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= stride) return;
  float acc = 0.f;
  for (int k = 0; k < pw.count; ++k) {
    const T v = bank[std::size_t(start + k) * stride + i];
    acc += pw.w[k] * (std::is_same_v<T, __nv_bfloat16> ? __bfloat162float(v) : float(v));
  }
  if constexpr (std::is_same_v<T, __nv_bfloat16>) out[i] = __float2bfloat16_rn(acc);
  else out[i] = acc;
}

}

void patchify(const float* latent, int t, int h, int w, float* rows, cudaStream_t stream) {
  require(t > 0 && h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0, "patchify needs a positive latent with even height and width");
  patchify_kernel<<<blocks_for(std::size_t(t) * (h / 2) * (w / 2) * video_in, k_block), k_block, 0, stream>>>(latent, t, h, w, rows);
  CUDA_CHECK(cudaGetLastError());
}

void broadcast(const float* bias, int rows, __nv_bfloat16* out, cudaStream_t stream) {
  require(rows > 0 && bias && out, "broadcast needs rows, a bias and an output");
  require(reinterpret_cast<std::uintptr_t>(out) % alignof(uint4) == 0, "broadcast output must be 16-byte aligned");
  const std::size_t vectors = std::size_t(rows) * (hidden / k_vec);
  broadcast_kernel<<<blocks_for(vectors, k_block), k_block, 0, stream>>>(bias, vectors, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void add_control_skip(const __nv_bfloat16* skip, const float* bias, float scale, const __nv_bfloat16* base, int rows,
                      __nv_bfloat16* out, cudaStream_t stream) {
  require(rows > 0 && skip && bias && base && out, "add_control_skip needs rows, a skip, a bias, a base and an output");
  const std::uintptr_t skip_lo = reinterpret_cast<std::uintptr_t>(skip);
  const std::uintptr_t out_lo = reinterpret_cast<std::uintptr_t>(out);
  const std::size_t bytes = std::size_t(rows) * hidden * sizeof(__nv_bfloat16);
  require(out_lo + bytes <= skip_lo || skip_lo + bytes <= out_lo,
          "add_control_skip output range must not overlap skip");
  require((skip_lo | reinterpret_cast<std::uintptr_t>(base) | out_lo) % alignof(uint4) == 0,
          "add_control_skip pointers must be 16-byte aligned");
  const std::size_t vectors = std::size_t(rows) * (hidden / k_vec);
  add_control_skip_kernel<<<blocks_for(vectors, k_block), k_block, 0, stream>>>(
      reinterpret_cast<const uint4*>(skip), bias, scale, reinterpret_cast<const uint4*>(base), vectors,
      reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void pack_audio(const float* latent, int a, float scale, float* rows, cudaStream_t stream) {
  require(a > 0, "pack_audio needs a positive length");
  pack_audio_kernel<<<blocks_for(std::size_t(2) * a * audio_in, k_block), k_block, 0, stream>>>(latent, a, scale, rows);
  CUDA_CHECK(cudaGetLastError());
}

void project(const float* rows, int n, int k, const __nv_bfloat16* w, const float* b, __nv_bfloat16* y,
             cudaStream_t stream) {
  require(n > 0 && k > 0 && k % k_step_k == 0, "project needs k a multiple of " + std::to_string(k_step_k));
  project_kernel<<<dim3(hidden / k_project_tile, blocks_for(n, k_project_tile)), k_block, 0, stream>>>(PlainRows{rows, n, k}, w, b, y);
  CUDA_CHECK(cudaGetLastError());
}

void build_rope(const double* positions, int rows, const float* inv_freq, __nv_bfloat16* out, cudaStream_t stream) {
  require(rows > 0, "build_rope needs rows");
  rope_kernel<<<blocks_for(std::size_t(rows) * k_rope_pairs, k_block), k_block, 0, stream>>>(positions, rows, inv_freq, out);
  CUDA_CHECK(cudaGetLastError());
}

void sample_curve(const float* table, const float* t, int n, float* out, cudaStream_t stream, int curve_dim) {
  require(n > 0, "sample_curve needs rows");
  require(curve_dim > 0, "sample_curve needs positive curve_dim");
  require(table != nullptr && t != nullptr && out != nullptr, "sample_curve needs non-null pointers");
  curve_kernel<<<blocks_for(static_cast<std::size_t>(n) * static_cast<std::size_t>(curve_dim), k_block), k_block, 0,
                 stream>>>(table, t, n, curve_dim, out);
  CUDA_CHECK(cudaGetLastError());
}

void run_head(const __nv_bfloat16* x, int n, const __nv_bfloat16* norm_weight, float eps, const float* shift,
              const float* scale, const __nv_bfloat16* w, const float* b, int outputs, float* y, cudaStream_t stream,
              const std::int32_t* row_t) {
  require(n > 0 && (outputs == video_in || outputs == audio_in),
          "run_head writes " + std::to_string(video_in) + " or " + std::to_string(audio_in) + " outputs per row");
  if (outputs == video_in) {
    head_kernel<video_in><<<blocks_for(n, k_head_rows), k_block, 0, stream>>>(x, n, norm_weight, eps, shift, scale, w, b, row_t, y);
  } else {
    head_kernel<audio_in><<<blocks_for(n, k_head_rows), k_block, 0, stream>>>(x, n, norm_weight, eps, shift, scale, w, b, row_t, y);
  }
  CUDA_CHECK(cudaGetLastError());
}

void denoise(const float* rows, int t, int h, int w, const float* x, float sigma, float* out, cudaStream_t stream,
             const float* mask) {
  require(t > 0 && h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0, "denoise needs a positive latent with even height and width");
  denoise_kernel<<<blocks_for(std::size_t(latent_channels) * t * h * w, k_block), k_block, 0, stream>>>(
      rows, t, h, w, x, sigma, mask, out);
  CUDA_CHECK(cudaGetLastError());
}

void denoise_audio(const float* rows, int audio_t, const float* x_audio, float sigma_v, float sigma_a,
                   float audio_scale, float* out, cudaStream_t stream, const float* vel_mask) {
  require(audio_t > 0, "denoise_audio needs a positive audio length");
  denoise_audio_kernel<<<blocks_for(std::size_t(audio_in) * 2 * audio_t, k_block), k_block, 0, stream>>>(
      rows, audio_t, x_audio, sigma_v, sigma_a, audio_scale, out, vel_mask);
  CUDA_CHECK(cudaGetLastError());
}

void blend_pdd_head_gpu(const __nv_bfloat16* head_bank, const float* bias_bank, std::size_t one_w, std::size_t one_b,
                        int start, int count, const float* host_weights, __nv_bfloat16* out_w, float* out_b,
                        cudaStream_t stream) {
  if (count <= 0 || count > 64) throw std::runtime_error("blend_pdd_head_gpu: span count out of range [1, 64]");
  PddWeights pw{};
  pw.count = count;
  for (int k = 0; k < count; ++k) pw.w[k] = host_weights[k];
  blend_pdd_kernel<<<blocks_for(one_w, 256), 256, 0, stream>>>(head_bank, one_w, start, pw, out_w);
  CUDA_CHECK(cudaGetLastError());
  blend_pdd_kernel<<<blocks_for(one_b, 256), 256, 0, stream>>>(bias_bank, one_b, start, pw, out_b);
  CUDA_CHECK(cudaGetLastError());
}

}
