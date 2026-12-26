#pragma once

#include "common/bf16_support.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace test_synth {

struct StBuilder {
  std::deque<std::vector<std::byte>> owned;
  std::vector<std::pair<std::string, tela::TensorView>> views;
  std::vector<std::pair<std::string, std::string>> metadata;

  template <class T>
  void add_raw(std::string name, tela::Dtype dtype, std::vector<std::int64_t> shape, std::span<const T> vals) {
    const std::size_t nbytes = vals.size() * sizeof(T);
    auto& buf = owned.emplace_back(nbytes);
    if (nbytes > 0) std::memcpy(buf.data(), vals.data(), nbytes);
    views.emplace_back(std::move(name), tela::TensorView{dtype, std::move(shape), buf.data(), nbytes, 0});
  }

  void add_bf16(std::string name, std::vector<std::int64_t> shape, std::span<const __nv_bfloat16> vals) {
    add_raw(std::move(name), tela::Dtype::bf16, std::move(shape), vals);
  }

  void add_bf16(std::string name, std::vector<std::int64_t> shape, std::span<const float> vals) {
    std::vector<__nv_bfloat16> b(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) b[i] = __float2bfloat16_rn(vals[i]);
    add_raw<__nv_bfloat16>(std::move(name), tela::Dtype::bf16, std::move(shape), b);
  }

  void add_bf16_raw(std::string name, std::vector<std::int64_t> shape, std::span<const __nv_bfloat16> vals) {
    add_raw<__nv_bfloat16>(std::move(name), tela::Dtype::bf16, std::move(shape), vals);
  }

  void add_f16(std::string name, std::vector<std::int64_t> shape, std::span<const float> vals) {
    std::vector<__half> h(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) h[i] = __float2half_rn(vals[i]);
    add_raw<__half>(std::move(name), tela::Dtype::f16, std::move(shape), h);
  }

  void add_f32(std::string name, std::vector<std::int64_t> shape, std::span<const float> vals) {
    add_raw(std::move(name), tela::Dtype::f32, std::move(shape), vals);
  }

  void add_f8(std::string name, std::vector<std::int64_t> shape, std::span<const std::uint8_t> vals) {
    add_raw<std::uint8_t>(std::move(name), tela::Dtype::f8_e4m3, std::move(shape), vals);
  }

  void add_i8(std::string name, std::vector<std::int64_t> shape, std::span<const std::int8_t> vals) {
    add_raw(std::move(name), tela::Dtype::i8, std::move(shape), vals);
  }

  void add_u8(std::string name, std::vector<std::int64_t> shape, std::span<const std::uint8_t> vals) {
    add_raw(std::move(name), tela::Dtype::u8, std::move(shape), vals);
  }

  void add_u8(std::string name, std::string_view text) {
    auto& buf = owned.emplace_back(text.size());
    if (!text.empty()) std::memcpy(buf.data(), text.data(), text.size());
    views.emplace_back(std::move(name),
                       tela::TensorView{tela::Dtype::u8, {static_cast<std::int64_t>(text.size())}, buf.data(), buf.size(), 0});
  }

  template <class T>
  void add_scalar(std::string name, tela::Dtype dtype, T value, bool as_1d = false) {
    std::vector<std::int64_t> sh = as_1d ? std::vector<std::int64_t>{1} : std::vector<std::int64_t>{};
    add_raw<T>(std::move(name), dtype, std::move(sh), std::span<const T>(&value, 1));
  }

  void add_zeros(std::string name, tela::Dtype dtype, std::vector<std::int64_t> shape) {
    const std::size_t elem_bytes =
        (dtype == tela::Dtype::f32 || dtype == tela::Dtype::i32) ? 4u
        : (dtype == tela::Dtype::f64 || dtype == tela::Dtype::i64) ? 8u
        : (dtype == tela::Dtype::i8 || dtype == tela::Dtype::u8 || dtype == tela::Dtype::f8_e4m3) ? 1u : 2u;
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    auto& buf = owned.emplace_back(count * elem_bytes, std::byte{0});
    views.emplace_back(std::move(name), tela::TensorView{dtype, std::move(shape), buf.data(), buf.size(), 0});
  }

  void add_meta(std::string k, std::string v) { metadata.emplace_back(std::move(k), std::move(v)); }

  void write(const std::filesystem::path& path,
             std::span<const std::pair<std::string, std::string>> extra_meta = {}) const {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    if (extra_meta.empty()) {
      tela::write_safetensors(path, views, metadata);
    } else if (metadata.empty()) {
      tela::write_safetensors(path, views, extra_meta);
    } else {
      std::vector<std::pair<std::string, std::string>> merged = metadata;
      merged.insert(merged.end(), extra_meta.begin(), extra_meta.end());
      tela::write_safetensors(path, views, merged);
    }
  }
};

}  // namespace test_synth
