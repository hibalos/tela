#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <string_view>

namespace tela {

template <>
struct DtypeOf<__half> {
  static constexpr bool k_supported = true;
  static constexpr Dtype k_dtype = Dtype::f16;
};

template <>
struct DtypeOf<__nv_bfloat16> {
  static constexpr bool k_supported = true;
  static constexpr Dtype k_dtype = Dtype::bf16;
};

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count);
void write_dev(SafetensorsStreamWriter& writer, const void* dev_ptr, std::size_t bytes, cudaStream_t stream);

}  // namespace tela
