#pragma once

#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela {

enum class Dtype : std::uint8_t { f32, f16, bf16, i8, u8, i32, i64, f64, f8_e4m3 };
inline constexpr std::size_t k_dtype_count = static_cast<std::size_t>(Dtype::f8_e4m3) + 1;
static_assert(k_dtype_count == 9 && static_cast<std::size_t>(Dtype::f32) == 0);

const char* dtype_name(Dtype dtype);
inline bool is_float_dtype(Dtype dtype) noexcept {
  return dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32;
}
std::string format_shape(std::span<const std::int64_t> shape);

struct TensorView {
  Dtype dtype;
  std::vector<std::int64_t> shape;
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
  std::uint16_t shard = 0;
};

class Safetensors {
 public:
  explicit Safetensors(const std::filesystem::path& file, std::string_view key_prefix = {});
  ~Safetensors();
  Safetensors(const Safetensors&) = delete;
  Safetensors& operator=(const Safetensors&) = delete;
  Safetensors(Safetensors&& other) noexcept;

  static std::optional<std::filesystem::path> try_resolve_checkpoint_path(const std::filesystem::path& path) noexcept;
  static std::filesystem::path resolve_checkpoint_path(const std::filesystem::path& path);

  bool has(std::string_view name) const;
  const TensorView& at(std::string_view name) const;
  const os::MappedFile& mapped() const;
  std::size_t shard_count() const noexcept { return maps_.size(); }
  const os::MappedFile& shard(std::size_t index) const;
  std::size_t total_bytes() const noexcept;
  ByteSource slice(const TensorView& v) const noexcept;
  ByteSource slice(const void* ptr, std::size_t bytes) const noexcept;
  const std::filesystem::path& path() const noexcept { return file_; }
  std::filesystem::path config_dir() const { return file_.parent_path(); }
  const std::vector<std::string>& names() const { return names_; }
  const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }
  void advise_dontneed(const std::byte* data = nullptr, std::size_t bytes = 0) const noexcept;
  void drop_pages(std::size_t trim_min_bytes = std::size_t(256) << 20) const noexcept;

 private:
  void load_shard(const std::filesystem::path& shard_path, std::uint16_t shard_idx, std::string_view key_prefix);
  void load_index(const std::filesystem::path& index_path, std::string_view key_prefix);

  std::filesystem::path file_;
  std::vector<std::unique_ptr<os::MappedFile>> maps_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, TensorView> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                std::span<const std::int64_t> shape);
inline const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                       std::initializer_list<std::int64_t> shape) {
  return expect_tensor(file, name, dtype, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
const TensorView& expect_float(const Safetensors& file, std::string_view name,
                               std::span<const std::int64_t> shape);
inline const TensorView& expect_float(const Safetensors& file, std::string_view name,
                                      std::initializer_list<std::int64_t> shape) {
  return expect_float(file, name, std::span<const std::int64_t>(shape.begin(), shape.size()));
}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count);
void read_bf16_bits_into(const Safetensors& file, std::string_view name, std::uint16_t* dst, std::size_t count);
void read_f16_bits_into(const Safetensors& file, std::string_view name, std::uint16_t* dst, std::size_t count);
double read_scalar_f64(const Safetensors& file, std::string_view name);

template <class T>
std::vector<T> read_as(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<T> out(count);
  read_into(file, name, out.data(), count);
  return out;
}

template <class T>
struct DtypeOf {
  static constexpr bool k_supported = false;
};

template <>
struct DtypeOf<float> {
  static constexpr bool k_supported = true;
  static constexpr Dtype k_dtype = Dtype::f32;
};

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::span<const std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  static_assert(DtypeOf<T>::k_supported, "queue_or_convert: unsupported float type");
  const TensorView& v = expect_float(file, name, shape);
  if (v.dtype == DtypeOf<T>::k_dtype) {
    batch.push_back({dst, file.slice(v)});
  } else {
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
    read_into(file, name, dst, count);
  }
}

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::initializer_list<std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  queue_or_convert(file, name, std::span<const std::int64_t>(shape.begin(), shape.size()), dst, batch);
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors,
                       std::span<const std::pair<std::string, std::string>> metadata = {});

struct TensorSpec {
  std::string name;
  const char* dtype = "BF16";
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0;
};

class SafetensorsStreamWriter {
 public:
  SafetensorsStreamWriter(const std::filesystem::path& final_path, std::span<const TensorSpec> specs,
                          std::span<const std::pair<std::string, std::string>> metadata = {});
  ~SafetensorsStreamWriter();
  SafetensorsStreamWriter(const SafetensorsStreamWriter&) = delete;
  SafetensorsStreamWriter& operator=(const SafetensorsStreamWriter&) = delete;

  void write_host(const void* data, std::size_t bytes);
  std::vector<std::byte>& staging_buffer() noexcept { return dev_stage_; }
  void finish();

 private:
  std::filesystem::path final_path_, tmp_path_;
  std::FILE* fp_ = nullptr;
  std::vector<char> io_buf_;
  std::vector<std::byte> dev_stage_;
  std::uint64_t expected_bytes_ = 0;
  std::uint64_t bytes_written_ = 0;
  bool finished_ = false;
};

}  // namespace tela
