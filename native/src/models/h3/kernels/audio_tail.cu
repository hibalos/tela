#include "models/h3/kernels/looped.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/rows.cuh"
#include "models/h3/config.h"

#include <cuda_fp8.h>
#include <stdexcept>

namespace tela::model::looped {
namespace {

constexpr int k_threads = 256;
constexpr int k_warps = k_threads / 32;
static_assert(head_dim == 128);

__global__ void collect_kernel(Bf* dst, const Bf* k, const Bf* v, const Bf* norm, const Bf* rope,
                               const int* index, int start, int stride, int rows, int group_heads) {
  const int local = blockIdx.x, row = local + start, h = int(blockIdx.y) * k_warps + int(threadIdx.x / 32);
  const int pos = index[row], lane = int(threadIdx.x & 31);
  if (pos < 0 || pos >= rows || h >= group_heads) return;
  const auto in = std::size_t(local) * stride + h * head_dim + lane * 4;
  const auto out = (std::size_t(h) * rows + pos) * head_dim + lane * 4;
  float x[4];
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(k + in), x);
  attn::apply_norm_rope(x, norm, rope, eps, row, lane);
  *reinterpret_cast<uint2*>(dst + out) = attn::pack_bf16x4(x);
  *reinterpret_cast<uint2*>(dst + out + std::size_t(group_heads) * rows * head_dim) =
      *reinterpret_cast<const uint2*>(v + in);
}

__global__ void prepare_audio_kernel(Bf* qkv, int group_heads, const Bf* q_norm, const Bf* k_norm, const Bf* rope) {
  const int row = blockIdx.x, h = int(blockIdx.y) * k_warps + int(threadIdx.x / 32);
  if (h >= group_heads * 2) return;
  const int lane = int(threadIdx.x & 31);
  auto* p = reinterpret_cast<uint2*>(qkv + (std::size_t(row) * 3 * group_heads + h) * head_dim + lane * 4);
  float x[4];
  attn::unpack_bf16x4(*p, x);
  attn::apply_norm_rope(x, h < group_heads ? q_norm : k_norm, rope, eps, row, lane);
  *p = attn::pack_bf16x4(x);
}

__global__ void scales_kernel(float* scales, const Bf* src, int keep, int video, float limit) {
  const int col = int(threadIdx.x % head_dim), lane = int(threadIdx.x / head_dim);
  const auto offset = (std::size_t(blockIdx.x) * (keep + video) + keep) * head_dim + col;
  __shared__ float peak[8][head_dim];
  float a = 0;
  for (int i = lane; i < video; i += 8) a = fmaxf(a, fabsf(float(src[offset + std::size_t(i) * head_dim])));
  peak[lane][col] = a;
  __syncthreads();
  if (lane != 0) return;
#pragma unroll
  for (int j = 1; j < 8; ++j) a = fmaxf(a, peak[j][col]);
  scales[blockIdx.x * head_dim + col] = fmaxf(1e-8f, a / limit);
}

template <bool Encode, bool Fp8>
__global__ void convert_kernel(Bf* full, float* scales, int keep, int video, int planes) {
  const int plane = blockIdx.y;
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(keep + video) * head_dim) return;
  auto* exact = reinterpret_cast<Bf*>(scales + planes * head_dim);
  auto* codes = reinterpret_cast<std::int8_t*>(exact + std::size_t(planes) * keep * head_dim);
  Bf* element = full + std::size_t(plane) * (keep + video) * head_dim + i;
  if (i < std::size_t(keep) * head_dim) {
    Bf* dst = exact + std::size_t(plane) * keep * head_dim + i;
    if constexpr (Encode) *dst = *element;
    else *element = *dst;
    return;
  }
  const auto j = std::size_t(plane) * video * head_dim + i - std::size_t(keep) * head_dim;
  const float scale = scales[plane * head_dim + i % head_dim];
  if constexpr (Encode) {
    const float x = float(*element) / scale;
    if constexpr (Fp8) reinterpret_cast<__nv_fp8_e4m3*>(codes)[j] = __nv_fp8_e4m3(x);
    else codes[j] = std::int8_t(__float2int_rn(fminf(127.f, fmaxf(-127.f, x))));
  } else {
    float x;
    if constexpr (Fp8) x = float(reinterpret_cast<const __nv_fp8_e4m3*>(codes)[j]);
    else x = float(codes[j]);
    *element = __float2bfloat16(x * scale);
  }
}

template <bool Encode>
void convert(Bf* full, std::byte* packed, KvShape shape, cudaStream_t stream) {
  if (!full || !packed || !shape.elements()) throw std::invalid_argument("invalid KV tensors");
  if (shape.storage == Storage::bf16) {
    if constexpr (Encode)
      CUDA_CHECK(cudaMemcpyAsync(packed, full, shape.bytes(), cudaMemcpyDeviceToDevice, stream));
    else
      CUDA_CHECK(cudaMemcpyAsync(full, packed, shape.bytes(), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  auto* scales = reinterpret_cast<float*>(packed);
  const bool fp8 = shape.storage == Storage::fp8;
  const int planes = shape.group_heads * 2;
  if constexpr (Encode) {
    scales_kernel<<<planes, 8 * head_dim, 0, stream>>>(scales, full, shape.keep, shape.video, fp8 ? 448.f : 127.f);
    CUDA_CHECK(cudaGetLastError());
  }
  const dim3 grid(blocks_for(shape.elements() / planes, k_threads), planes);
  if (fp8)
    convert_kernel<Encode, true><<<grid, k_threads, 0, stream>>>(full, scales, shape.keep, shape.video, planes);
  else
    convert_kernel<Encode, false><<<grid, k_threads, 0, stream>>>(full, scales, shape.keep, shape.video, planes);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t KvShape::elements() const {
  if (keep < 0 || video < 1 || group_heads < 1 || group_heads > heads || keep > INT_MAX - video)
    throw std::invalid_argument("invalid audio KV layout");
  return std::size_t(2) * group_heads * head_dim * (keep + video);
}

std::size_t KvShape::bytes() const {
  const auto n = elements();
  return storage == Storage::bf16 ? n * sizeof(Bf) :
         n + std::size_t(2) * group_heads * head_dim * (sizeof(float) + std::size_t(keep));
}

void collect_kv(Bf* dst, const Bf* k, const Bf* v, const Bf* norm, const Bf* rope, const int* index,
                int start, int rows, int stride, KvShape shape, cudaStream_t stream) {
  if (!dst || !k || !v || !norm || !rope || !index || rows <= 0 || start < 0 || !shape.elements() ||
      stride < shape.group_heads * head_dim || stride % 4)
    throw std::invalid_argument("invalid KV input");
  collect_kernel<<<dim3(rows, div_up(shape.group_heads, k_warps)), k_threads, 0, stream>>>(
      dst, k, v, norm, rope, index, start, stride, shape.keep + shape.video, shape.group_heads);
  CUDA_CHECK(cudaGetLastError());
}

void prepare_audio(Bf* qkv, int rows, int group_heads, const Bf* q_norm, const Bf* k_norm, const Bf* rope,
                   cudaStream_t stream) {
  if (!qkv || !q_norm || !k_norm || !rope || group_heads <= 0 || rows <= 0)
    throw std::invalid_argument("invalid audio attention input");
  prepare_audio_kernel<<<dim3(rows, div_up(group_heads * 2, k_warps)), k_threads, 0, stream>>>(
      qkv, group_heads, q_norm, k_norm, rope);
  CUDA_CHECK(cudaGetLastError());
}

void store_kv(std::byte* dst, const Bf* src, KvShape shape, cudaStream_t stream) {
  convert<true>(const_cast<Bf*>(src), dst, shape, stream);
}

void restore_kv(Bf* dst, const std::byte* src, KvShape shape, cudaStream_t stream) {
  convert<false>(dst, const_cast<std::byte*>(src), shape, stream);
}

}
