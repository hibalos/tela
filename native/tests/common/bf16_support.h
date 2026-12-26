#pragma once

#include "common/test_support.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace check {

template <class T>
inline double scalar_f64(const T& v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return static_cast<double>(__bfloat162float(v));
  else if constexpr (std::is_same_v<T, __half>) return static_cast<double>(__half2float(v));
  else return static_cast<double>(v);
}

template <class A, class B>
inline double rel_l2(const A* got, const B* want, std::size_t n) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = scalar_f64(got[i]), b = scalar_f64(want[i]), d = a - b;
    diff += d * d;
    norm += b * b;
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

template <class A, class B>
inline double rel_l2(const std::vector<A>& got, const std::vector<B>& want) {
  require(got.size() == want.size(), "rel_l2: size mismatch");
  return rel_l2(got.data(), want.data(), want.size());
}

template <class T>
std::vector<T> read(const tela::Safetensors& file, const std::string& name) {
  using tela::Dtype;
  constexpr Dtype dtype = std::is_same_v<T, float> ? Dtype::f32
                        : std::is_same_v<T, double> ? Dtype::f64
                        : std::is_same_v<T, __nv_bfloat16> ? Dtype::bf16
                        : std::is_same_v<T, __half> ? Dtype::f16
                        : std::is_same_v<T, std::int8_t> ? Dtype::i8
                        : std::is_same_v<T, std::int32_t> ? Dtype::i32
                        : std::is_same_v<T, std::int64_t> ? Dtype::i64
                        : Dtype::u8;
  const tela::TensorView& view = file.at(name);
  require(view.dtype == dtype, name + ": not the dtype the test reads it as");
  std::vector<T> out(view.bytes / sizeof(T));
  std::memcpy(out.data(), view.data, view.bytes);
  return out;
}

}  // namespace check
