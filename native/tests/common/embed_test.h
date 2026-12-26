#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "core/check.h"
#include "core/safetensors.h"
#include "common/gpu_support.h"

namespace embed_test {

using tela::Dtype;
using tela::TensorView;

inline std::vector<double> values(const TensorView& view) {
  std::size_t count = 1;
  for (const std::int64_t d : view.shape) count *= std::size_t(d);
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (view.dtype == Dtype::f64) std::memcpy(&out[i], view.data + i * 8, 8);
    if (view.dtype == Dtype::f32) {
      float v;
      std::memcpy(&v, view.data + i * 4, 4);
      out[i] = v;
    }
    if (view.dtype == Dtype::i32) {
      std::int32_t v;
      std::memcpy(&v, view.data + i * 4, 4);
      out[i] = v;
    }
    if (view.dtype == Dtype::f16) {
      __half v;
      std::memcpy(&v, view.data + i * 2, 2);
      out[i] = __half2float(v);
    }
    if (view.dtype == Dtype::bf16) {
      std::uint16_t bits;
      std::memcpy(&bits, view.data + i * 2, 2);
      out[i] = std::bit_cast<float>(std::uint32_t(bits) << 16);
    }
  }
  return out;
}

inline float scalar(const TensorView& view) { return float(values(view)[0]); }

template <class T>
inline test_gpu::DeviceBuf<T> upload(const TensorView& view) {
  test_gpu::DeviceBuf<T> buf(view.bytes / sizeof(T));
  CUDA_CHECK(cudaMemcpy(buf.ptr, view.data, view.bytes, cudaMemcpyHostToDevice));
  return buf;
}

template <class T>
inline std::vector<double> download_f64(const test_gpu::DeviceBuf<T>& buf, std::vector<unsigned char>& raw) {
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<T> host = buf.download();
  const auto* bytes = reinterpret_cast<const unsigned char*>(host.data());
  raw.insert(raw.end(), bytes, bytes + host.size() * sizeof(T));
  std::vector<double> out(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) out[i] = check::scalar_f64(host[i]);
  return out;
}

inline double max_abs(const std::vector<double>& got, const std::vector<double>& oracle) {
  double worst = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) worst = std::fmax(worst, std::fabs(got[i] - oracle[i]));
  return worst;
}

}  // namespace embed_test
