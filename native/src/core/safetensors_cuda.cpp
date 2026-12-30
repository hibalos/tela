#include "core/safetensors_cuda.h"

#include "core/check.h"

#include <cstdint>
#include <type_traits>

namespace tela {

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count) {
  static_assert(sizeof(__half) == sizeof(std::uint16_t) && std::is_trivially_copyable_v<__half>);
  read_f16_bits_into(file, name, reinterpret_cast<std::uint16_t*>(dst), count);
}

void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  static_assert(sizeof(__nv_bfloat16) == sizeof(std::uint16_t) && std::is_trivially_copyable_v<__nv_bfloat16>);
  read_bf16_bits_into(file, name, reinterpret_cast<std::uint16_t*>(dst), count);
}

void write_dev(SafetensorsStreamWriter& writer, const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  auto& stage = writer.staging_buffer();
  if (stage.size() < bytes) stage.resize(bytes);
  CUDA_CHECK(cudaMemcpyAsync(stage.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  writer.write_host(stage.data(), bytes);
}

}  // namespace tela
