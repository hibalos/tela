#include "core/safetensors.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace tela {
namespace {

struct DtypeInfo {
  Dtype dtype;
  const char* name;
  std::size_t size;
};
constexpr std::array<DtypeInfo, 9> k_dtypes = {{
    {Dtype::f32, "F32", 4},
    {Dtype::f16, "F16", 2},
    {Dtype::bf16, "BF16", 2},
    {Dtype::i8, "I8", 1},
    {Dtype::u8, "U8", 1},
    {Dtype::i32, "I32", 4},
    {Dtype::i64, "I64", 8},
    {Dtype::f64, "F64", 8},
    {Dtype::f8_e4m3, "F8_E4M3", 1},
}};

const DtypeInfo& info(Dtype dtype) { return k_dtypes[static_cast<std::size_t>(dtype)]; }

[[noreturn]] void fail(const std::filesystem::path& file, const std::string& message) {
  throw std::runtime_error(parse::utf8_from_path(file) + ": " + message);
}

bool byte_size_checked(const std::vector<std::int64_t>& shape, std::size_t elem_bytes, std::size_t& out) {
  std::size_t bytes = elem_bytes;
  for (std::int64_t dim : shape) {
    if (dim < 0) return false;
    const auto u = static_cast<std::size_t>(dim);
    if (u != 0 && bytes > std::size_t(-1) / u) return false;
    bytes *= u;
  }
  out = bytes;
  return true;
}

void check_bytes(std::string_view name, const TensorView& v, std::size_t count, std::size_t elem_bytes) {
  if (v.bytes != count * elem_bytes)
    throw std::runtime_error(std::string(name) + ": got " + std::to_string(v.bytes) + " bytes, expected " +
                             std::to_string(count * elem_bytes));
}

template <class T>
constexpr Dtype float_dtype() {
  if constexpr (std::is_same_v<T, float>) return Dtype::f32;
  else if constexpr (std::is_same_v<T, __half>) return Dtype::f16;
  else return Dtype::bf16;
}

template <class Src>
Src load_unaligned(const std::byte* p) {
  Src val;
  std::memcpy(&val, p, sizeof(Src));
  return val;
}

template <class Src, class T>
void convert_float(std::string_view name, const TensorView& v, T* dst, std::size_t count) {
  check_bytes(name, v, count, sizeof(Src));
  for (std::size_t i = 0; i < count; ++i)
    dst[i] = from_f32<T>(to_f32(load_unaligned<Src>(v.data + i * sizeof(Src))));
}

template <class T>
void read_float_into(const Safetensors& file, std::string_view name, T* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == float_dtype<T>()) {
    check_bytes(name, v, count, sizeof(T));
    if (v.bytes > 0) std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    convert_float<float>(name, v, dst, count);
  } else if (v.dtype == Dtype::f16) {
    convert_float<__half>(name, v, dst, count);
  } else if (v.dtype == Dtype::bf16) {
    convert_float<__nv_bfloat16>(name, v, dst, count);
  } else if (v.dtype == Dtype::f8_e4m3) {
    check_bytes(name, v, count, 1);
    for (std::size_t i = 0; i < count; ++i)
      dst[i] = from_f32<T>(decode_e4m3(static_cast<std::uint8_t>(v.data[i])));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype " + dtype_name(v.dtype) + " for " +
                             dtype_name(float_dtype<T>()) + " read");
  }
}

namespace fs = std::filesystem;

constexpr std::string_view k_index_suffix = ".safetensors.index.json";
constexpr std::string_view k_safetensors_suffix = ".safetensors";

bool ends_with_ci(std::string_view text, std::string_view suffix) noexcept {
  if (text.size() < suffix.size()) return false;
  const std::size_t off = text.size() - suffix.size();
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    unsigned char a = static_cast<unsigned char>(text[off + i]);
    unsigned char b = static_cast<unsigned char>(suffix[i]);
    if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a + 32);
    if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b + 32);
    if (a != b) return false;
  }
  return true;
}

bool is_checkpoint_filename(std::string_view fname) noexcept {
  return ends_with_ci(fname, k_safetensors_suffix) || ends_with_ci(fname, k_index_suffix);
}

bool is_safe_relative_shard(const std::string& name) {
  if (name.empty() || !name.ends_with(k_safetensors_suffix)) return false;
  const fs::path p = parse::path_from_utf8(name);
  if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) return false;
  for (const auto& part : p) {
    if (part == "..") return false;
  }
  return true;
}

std::optional<fs::path> resolve_checkpoint_dir(const fs::path& dir, bool allow_subdirs, std::string* err) {
  auto find_named = [&](std::initializer_list<const char*> names) -> std::optional<fs::path> {
    std::error_code ec;
    for (const char* name : names) {
      if (const fs::path cand = dir / name; fs::is_regular_file(cand, ec)) return cand;
    }
    return std::nullopt;
  };
  if (auto hit = find_named({"diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"}))
    return hit;

  std::error_code iter_ec;
  std::vector<fs::path> index_files, single_files;
  for (const auto& entry : fs::directory_iterator(dir, iter_ec)) {
    std::error_code entry_ec;
    if (!entry.is_regular_file(entry_ec)) continue;
    const std::string fname = parse::utf8_from_path(entry.path().filename());
    if (ends_with_ci(fname, k_index_suffix)) index_files.push_back(entry.path());
    else if (ends_with_ci(fname, k_safetensors_suffix)) single_files.push_back(entry.path());
  }
  if (iter_ec) {
    if (err) *err = "failed listing directory: " + iter_ec.message();
    return std::nullopt;
  }
  if (index_files.size() == 1) return index_files[0];
  if (index_files.size() > 1) {
    if (err) *err = "ambiguous .safetensors.index.json files in directory";
    return std::nullopt;
  }

  if (auto hit = find_named({"diffusion_pytorch_model.safetensors", "model.safetensors"})) return hit;
  if (single_files.size() == 1) return single_files[0];

  if (allow_subdirs) {
    std::error_code sub_ec;
    for (const char* sub_name : {"transformer", "backbone"}) {
      const fs::path sub = dir / sub_name;
      if (!fs::is_directory(sub, sub_ec)) continue;
      std::string sub_err;
      if (auto hit = resolve_checkpoint_dir(sub, false, &sub_err)) return hit;
      if (sub_err.find("ambiguous") != std::string::npos) {
        if (err) *err = std::move(sub_err);
        return std::nullopt;
      }
    }
  }
  if (err) *err = "directory contains no .safetensors or .safetensors.index.json";
  return std::nullopt;
}

}

std::optional<std::filesystem::path> Safetensors::try_resolve_checkpoint_path(
    const std::filesystem::path& path) noexcept {
  try {
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
      if (is_checkpoint_filename(parse::utf8_from_path(path.filename()))) return path;
      return std::nullopt;
    }
    if (fs::is_directory(path, ec)) return resolve_checkpoint_dir(path, true, nullptr);
    return std::nullopt;
  } catch (...) {
    return std::nullopt;
  }
}

std::filesystem::path Safetensors::resolve_checkpoint_path(const std::filesystem::path& path) {
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) return path;
  if (fs::is_directory(path, ec)) {
    std::string err;
    if (auto hit = resolve_checkpoint_dir(path, true, &err)) return *hit;
    fail(path, err);
  }
  fail(path, "no such file or directory");
}

Safetensors::Safetensors(const std::filesystem::path& input, std::string_view key_prefix)
    : file_(resolve_checkpoint_path(input)) {
  if (ends_with_ci(parse::utf8_from_path(file_.filename()), k_index_suffix)) {
    load_index(file_, key_prefix);
  } else {
    maps_.push_back(std::make_unique<os::MappedFile>(file_));
    load_shard(file_, 0, key_prefix);
  }
  if (!key_prefix.empty() && tensors_.empty()) {
    fail(file_, "no tensors matching prefix '" + std::string(key_prefix) + "'");
  }
}

void Safetensors::load_shard(const std::filesystem::path& shard_path, std::uint16_t shard_idx,
                             std::string_view key_prefix) {
  const os::MappedFile& map = *maps_[shard_idx];
  if (map.size() < 8) fail(shard_path, "not a safetensors file (shorter than the 8-byte header length)");
  const std::size_t map_bytes = map.size();
  const std::byte* bytes = map.data();
  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, bytes, 8);
  if (header_bytes > map_bytes - 8)
    fail(shard_path, "header length " + std::to_string(header_bytes) + " runs past the file");
  const std::byte* data = bytes + 8 + header_bytes;
  const std::size_t data_bytes = map_bytes - 8 - static_cast<std::size_t>(header_bytes);

  const auto header = nlohmann::ordered_json::parse(reinterpret_cast<const char*>(bytes + 8),
                                                    reinterpret_cast<const char*>(data), nullptr, false);
  if (!header.is_object()) fail(shard_path, "malformed header");
  for (const auto& [name, entry] : header.items()) {
    if (name == "__metadata__") {
      if (entry.is_object()) {
        for (const auto& [k, v] : entry.items()) {
          if (v.is_string()) metadata_.emplace(k, v.get<std::string>());
          else if (v.is_number() || v.is_boolean()) metadata_.emplace(k, v.dump());
        }
      }
      continue;
    }
    if (!key_prefix.empty() && !name.starts_with(key_prefix)) continue;
    const std::string who = "tensor " + name + ": ";
    if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") || !entry.contains("data_offsets") ||
        !entry["dtype"].is_string() || !entry["shape"].is_array() || !entry["data_offsets"].is_array() ||
        entry["data_offsets"].size() != 2)
      fail(shard_path, who + "malformed entry");

    const std::string dtype_str = entry["dtype"];
    const auto found =
        std::find_if(k_dtypes.begin(), k_dtypes.end(), [&](const DtypeInfo& d) { return dtype_str == d.name; });
    if (found == k_dtypes.end()) fail(shard_path, who + "unsupported dtype " + dtype_str);

    TensorView view{.dtype = found->dtype, .shard = shard_idx};
    for (const auto& dim : entry["shape"]) {
      if (!dim.is_number_unsigned()) fail(shard_path, who + "malformed shape");
      view.shape.push_back(dim.get<std::int64_t>());
    }
    const auto& offsets = entry["data_offsets"];
    if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned())
      fail(shard_path, who + "malformed data_offsets");
    const std::size_t begin = offsets[0], end = offsets[1];
    if (begin > end || end > data_bytes) fail(shard_path, who + "data_offsets run past the file");
    view.bytes = end - begin;
    std::size_t expected_bytes = 0;
    if (!byte_size_checked(view.shape, found->size, expected_bytes) || view.bytes != expected_bytes)
      fail(shard_path, who + "data_offsets disagree with shape and dtype");
    view.data = data + begin;

    if (!tensors_.emplace(name, std::move(view)).second) fail(shard_path, who + "duplicate tensor across shards");
    names_.push_back(name);
  }
}

void Safetensors::load_index(const std::filesystem::path& index_path, std::string_view key_prefix) {
  const os::MappedFile idx_map(index_path);
  const auto root = nlohmann::ordered_json::parse(reinterpret_cast<const char*>(idx_map.data()),
                                                  reinterpret_cast<const char*>(idx_map.data() + idx_map.size()),
                                                  nullptr, false);
  if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object())
    fail(index_path, "malformed safetensors index (missing weight_map object)");
  const auto& weight_map = root["weight_map"];
  if (weight_map.empty()) fail(index_path, "empty weight_map in safetensors index");

  std::set<std::string> unique_shards;
  for (const auto& [tensor_name, shard_val] : weight_map.items()) {
    if (!key_prefix.empty() && !tensor_name.starts_with(key_prefix)) continue;
    if (!shard_val.is_string()) fail(index_path, "weight_map entry for " + tensor_name + " is not a string");
    const std::string shard_name = shard_val.get<std::string>();
    if (!is_safe_relative_shard(shard_name))
      fail(index_path, "unsafe or invalid shard filename: " + shard_name);
    unique_shards.insert(shard_name);
  }
  if (unique_shards.empty()) {
    if (!key_prefix.empty()) fail(index_path, "no tensors matching prefix '" + std::string(key_prefix) + "'");
    fail(index_path, "invalid shard count 0");
  }
  if (unique_shards.size() > std::numeric_limits<std::uint16_t>::max())
    fail(index_path, "invalid shard count " + std::to_string(unique_shards.size()));

  std::vector<std::string> shard_files(unique_shards.begin(), unique_shards.end());
  std::unordered_map<std::string, std::uint16_t> shard_index_of;
  shard_index_of.reserve(shard_files.size());
  for (std::size_t i = 0; i < shard_files.size(); ++i)
    shard_index_of.emplace(shard_files[i], static_cast<std::uint16_t>(i));

  const fs::path dir = index_path.parent_path();
  maps_.reserve(shard_files.size());
  for (const std::string& name : shard_files)
    maps_.push_back(std::make_unique<os::MappedFile>(dir / parse::path_from_utf8(name)));
  for (std::size_t i = 0; i < shard_files.size(); ++i)
    load_shard(dir / parse::path_from_utf8(shard_files[i]), static_cast<std::uint16_t>(i), key_prefix);

  for (const auto& [tensor_name, shard_val] : weight_map.items()) {
    if (!key_prefix.empty() && !tensor_name.starts_with(key_prefix)) continue;
    const auto found = tensors_.find(tensor_name);
    const std::uint16_t expected_shard = shard_index_of.at(shard_val.get<std::string>());
    if (found == tensors_.end() || found->second.shard != expected_shard)
      fail(index_path, "weight_map entry " + tensor_name + " does not match shard " + shard_val.get<std::string>());
  }
}

Safetensors::~Safetensors() = default;

Safetensors::Safetensors(Safetensors&& other) noexcept = default;

const char* dtype_name(Dtype dtype) { return info(dtype).name; }

bool Safetensors::has(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& Safetensors::at(std::string_view name) const {
  const auto found = tensors_.find(std::string(name));
  if (found == tensors_.end()) fail(file_, "no tensor " + std::string(name));
  return found->second;
}

const os::MappedFile& Safetensors::mapped() const {
  if (maps_.size() != 1)
    fail(file_, "mapped() requires single-shard safetensors (has " + std::to_string(maps_.size()) + " shards)");
  return *maps_[0];
}

const os::MappedFile& Safetensors::shard(std::size_t index) const {
  if (index >= maps_.size())
    throw std::out_of_range(parse::utf8_from_path(file_) + ": shard index " + std::to_string(index) + " out of range");
  return *maps_[index];
}

std::size_t Safetensors::total_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& m : maps_) {
    if (m) total += m->size();
  }
  return total;
}

ByteSource Safetensors::slice(const TensorView& v) const noexcept {
  ByteSource src{v.data, v.bytes, nullptr, 0};
  if (v.shard < maps_.size() && maps_[v.shard]) {
    if (const auto off = maps_[v.shard]->offset_of(v.data, v.bytes)) {
      src.file = maps_[v.shard].get();
      src.offset_bytes = *off;
    }
  }
  return src;
}

ByteSource Safetensors::slice(const void* ptr, std::size_t bytes) const noexcept {
  ByteSource src{static_cast<const std::byte*>(ptr), bytes, nullptr, 0};
  for (const auto& m : maps_) {
    if (!m) continue;
    if (const auto off = m->offset_of(ptr, bytes)) {
      src.file = m.get();
      src.offset_bytes = *off;
      break;
    }
  }
  return src;
}

void Safetensors::advise_dontneed(const std::byte* data, std::size_t bytes) const noexcept {
  if (maps_.empty()) return;
  if (!data) {
    for (const auto& m : maps_) {
      if (m && !m->empty()) m->advise_dontneed();
    }
    return;
  }
  for (const auto& m : maps_) {
    if (!m || m->empty()) continue;
    if (const auto off = m->offset_of(data, bytes)) {
      m->advise_dontneed(*off, bytes);
      return;
    }
  }
}

void Safetensors::drop_pages(std::size_t trim_min_bytes) const noexcept {
  advise_dontneed();
  os::trim_working_set(trim_min_bytes);
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors,
                       std::span<const std::pair<std::string, std::string>> metadata) {
  std::vector<const std::pair<std::string, TensorView>*> order;
  order.reserve(tensors.size());
  for (const auto& tensor : tensors) order.push_back(&tensor);
  std::stable_sort(order.begin(), order.end(),
                   [](auto* a, auto* b) { return info(a->second.dtype).size > info(b->second.dtype).size; });

  std::vector<TensorSpec> specs;
  specs.reserve(order.size());
  for (const auto* tensor : order) {
    const auto& [name, view] = *tensor;
    std::size_t expected_bytes = 0;
    if (!byte_size_checked(view.shape, info(view.dtype).size, expected_bytes) || view.bytes != expected_bytes)
      fail(file, "tensor " + name + ": bytes disagree with shape and dtype");
    specs.push_back({name, info(view.dtype).name, view.shape, view.bytes});
  }

  SafetensorsStreamWriter writer(file, specs, metadata);
  for (const auto* tensor : order) writer.write_host(tensor->second.data, tensor->second.bytes);
  writer.finish();
}

namespace {

std::atomic<std::uint64_t> g_stream_writer_seq{0};

}

SafetensorsStreamWriter::SafetensorsStreamWriter(const std::filesystem::path& final_path,
                                                 std::span<const TensorSpec> specs,
                                                 std::span<const std::pair<std::string, std::string>> metadata)
    : final_path_(final_path) {
  if (!final_path_.parent_path().empty()) std::filesystem::create_directories(final_path_.parent_path());
  const std::uint64_t seq = g_stream_writer_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  tmp_path_ = final_path_;
  tmp_path_ += ".tmp." + std::to_string(os::process_id()) + "." + std::to_string(seq);

  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  if (!metadata.empty()) {
    nlohmann::ordered_json meta = nlohmann::ordered_json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    header["__metadata__"] = std::move(meta);
  }
  std::uint64_t off = 0;
  for (const TensorSpec& s : specs) {
    header[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + s.bytes}}};
    off += s.bytes;
  }
  expected_bytes_ = off;
  std::string text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');

  try {
    fp_ = os::open_file_write(tmp_path_);
    if (!fp_) fail(tmp_path_, "cannot open for write");
    io_buf_.resize(4ull << 20);
    std::setvbuf(fp_, io_buf_.data(), _IOFBF, io_buf_.size());
    const std::uint64_t hdr_len = text.size();
    if (std::fwrite(&hdr_len, 8, 1, fp_) != 1 || std::fwrite(text.data(), 1, text.size(), fp_) != text.size())
      fail(tmp_path_, "failed writing header");
  } catch (...) {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
    throw;
  }
}

SafetensorsStreamWriter::~SafetensorsStreamWriter() {
  if (fp_) std::fclose(fp_);
  if (!finished_ && !tmp_path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
  }
}

void SafetensorsStreamWriter::write_host(const void* data, std::size_t bytes) {
  if (bytes == 0) return;
  if (std::fwrite(data, 1, bytes, fp_) != bytes) fail(tmp_path_, "write failed");
  bytes_written_ += bytes;
}

void SafetensorsStreamWriter::write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (dev_stage_.size() < bytes) dev_stage_.resize(bytes);
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  write_host(dev_stage_.data(), bytes);
}

void SafetensorsStreamWriter::finish() {
  if (finished_) return;
  if (bytes_written_ != expected_bytes_) {
    fail(tmp_path_, "byte count mismatch (wrote " + std::to_string(bytes_written_) + ", expected " +
                        std::to_string(expected_bytes_) + ")");
  }
  if (std::fflush(fp_) != 0) fail(tmp_path_, "fflush failed");
  os::sync_file(fp_, tmp_path_);
  if (std::fclose(fp_) != 0) {
    fp_ = nullptr;
    fail(tmp_path_, "fclose failed");
  }
  fp_ = nullptr;
  os::atomic_replace(tmp_path_, final_path_, true);
  finished_ = true;
}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

double read_scalar_f64(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  const bool is_scalar = v.shape.empty() || (v.shape.size() == 1 && v.shape[0] == 1);
  if (!is_scalar)
    throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) + " has shape " +
                             format_shape(v.shape) + ", expected scalar [] or [1]");
  switch (v.dtype) {
    case Dtype::f32: check_bytes(name, v, 1, 4); return double(load_unaligned<float>(v.data));
    case Dtype::f16: check_bytes(name, v, 1, 2); return double(to_f32(load_unaligned<__half>(v.data)));
    case Dtype::bf16: check_bytes(name, v, 1, 2); return double(to_f32(load_unaligned<__nv_bfloat16>(v.data)));
    case Dtype::f64: check_bytes(name, v, 1, 8); return load_unaligned<double>(v.data);
    case Dtype::i32: check_bytes(name, v, 1, 4); return double(load_unaligned<std::int32_t>(v.data));
    case Dtype::i64: check_bytes(name, v, 1, 8); return double(load_unaligned<std::int64_t>(v.data));
    default:
      throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) +
                               " has unsupported scalar dtype " + dtype_name(v.dtype));
  }
}

std::string format_shape(std::span<const std::int64_t> shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += ']';
  return out;
}

namespace {
void check_shape(const Safetensors& file, std::string_view name, const TensorView& view,
                 std::span<const std::int64_t> shape) {
  if (view.shape.size() != shape.size() || !std::equal(view.shape.begin(), view.shape.end(), shape.begin()))
    throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) + " has shape " +
                             format_shape(view.shape) + ", expected " + format_shape(shape));
}
}

const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                std::span<const std::int64_t> shape) {
  const TensorView& view = file.at(name);
  if (view.dtype != dtype)
    throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) + " has dtype " +
                             dtype_name(view.dtype) + ", expected " + dtype_name(dtype));
  check_shape(file, name, view, shape);
  return view;
}

const TensorView& expect_float(const Safetensors& file, std::string_view name,
                               std::span<const std::int64_t> shape) {
  const TensorView& view = file.at(name);
  if (!is_float_dtype(view.dtype))
    throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) +
                             " has non-float dtype " + dtype_name(view.dtype));
  check_shape(file, name, view, shape);
  return view;
}

}
