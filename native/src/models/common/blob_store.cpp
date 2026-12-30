#include "models/common/blob_store.h"

#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela {
namespace {

namespace fs = std::filesystem;
constexpr char k_magic[8] = {'T', 'E', 'L', 'A', 'B', 'L', 'O', 'B'};
constexpr std::size_t k_header_bytes = 52;

struct FileGuard {
  std::FILE* fp = nullptr;
  ~FileGuard() noexcept { if (fp) std::fclose(fp); }
};

bool decode_key(std::string_view hex, std::array<std::uint8_t, 32>& out) noexcept {
  if (hex.size() != 64) return false;
  auto nib = [](char c) noexcept { return (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1; };
  for (std::size_t i = 0; i < 32; ++i) {
    const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
  }
  return true;
}

bool read_exact(os::FileReader& reader, std::span<std::byte> dst) {
  std::size_t off = 0;
  while (off < dst.size()) {
    const std::size_t n = reader.read_some(dst.subspan(off));
    if (n == 0) return false;
    off += n;
  }
  return true;
}

bool read_entry(const fs::path& path, const std::array<std::uint8_t, 32>& key, std::uint32_t version,
                std::vector<std::byte>& out, bool& opened, bool& sized) {
  os::FileReader in;
  try {
    in = os::FileReader(path);
  } catch (const std::exception&) {
    opened = false;
    sized = false;
    return false;
  }
  opened = true;
  const std::size_t size = in.size_bytes();
  sized = true;
  if (size < k_header_bytes) return false;
  std::array<std::byte, k_header_bytes> hdr{};
  if (!read_exact(in, hdr)) return false;
  std::uint32_t ver = 0;
  std::uint64_t bytes = 0;
  std::memcpy(&ver, hdr.data() + 8, 4);
  std::memcpy(&bytes, hdr.data() + 44, 8);
  if (std::memcmp(hdr.data(), k_magic, 8) != 0 || ver != version ||
      std::memcmp(hdr.data() + 12, key.data(), 32) != 0 || bytes != static_cast<std::uint64_t>(size) - k_header_bytes)
    return false;
  std::vector<std::byte> buf(static_cast<std::size_t>(bytes));
  if (bytes > 0 && !read_exact(in, buf)) return false;
  out = std::move(buf);
  return true;
}

}

void BlobStore::sweep_once() const noexcept {
  if (!swept_.exchange(true, std::memory_order_acq_rel)) os::sweep_stale_temps(dir_, "blob_store");
}

bool BlobStore::load(std::string_view key_hex, std::vector<std::byte>& out) const noexcept {
  std::array<std::uint8_t, 32> key{};
  if (!enabled() || !decode_key(key_hex, key)) return false;
  sweep_once();
  const fs::path path = entry_path(key_hex);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) return false;
  bool opened = false, sized = false, valid = false;
  try { valid = read_entry(path, key, format_version_, out, opened, sized); } catch (...) {}
  if (opened && sized && !valid) fs::remove(path, ec);
  else if (valid) fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
  return valid;
}

void BlobStore::store(std::string_view key_hex, std::span<const std::byte> payload) const noexcept {
  std::array<std::uint8_t, 32> key{};
  if (!enabled() || !decode_key(key_hex, key)) return;
  sweep_once();
  static std::atomic<std::uint64_t> s_seq{0};
  const fs::path final_path = entry_path(key_hex);
  const fs::path tmp_path =
      dir_ / std::format("{}.blob.tmp.{}.{}", key_hex, os::process_id(), s_seq.fetch_add(1, std::memory_order_relaxed));
  try {
    fs::create_directories(dir_);
    std::array<std::byte, k_header_bytes> hdr{};
    const std::uint64_t bytes = payload.size();
    std::memcpy(hdr.data(), k_magic, 8);
    std::memcpy(hdr.data() + 8, &format_version_, 4);
    std::memcpy(hdr.data() + 12, key.data(), 32);
    std::memcpy(hdr.data() + 44, &bytes, 8);
    FileGuard fg{os::open_file_write(tmp_path)};
    if (!fg.fp || std::fwrite(hdr.data(), 1, hdr.size(), fg.fp) != hdr.size() ||
        (!payload.empty() && std::fwrite(payload.data(), 1, payload.size(), fg.fp) != payload.size()) ||
        std::fflush(fg.fp) != 0)
      throw std::runtime_error("write failed");
    os::sync_file(fg.fp, tmp_path);
    if (std::fclose(std::exchange(fg.fp, nullptr)) != 0) throw std::runtime_error("fclose failed");
    os::atomic_replace(tmp_path, final_path, true);
  } catch (const std::exception&) {
    std::error_code ec;
    fs::remove(tmp_path, ec);
    if (!skip_logged_.exchange(true, std::memory_order_acq_rel)) {
      perf::state().note("blob_store_skip", "write_failed");
      log("blob_store", std::format("skip write_failed dir={}", dir_.string()));
    }
    return;
  }
  evict_over_cap(final_path);
}

void BlobStore::evict_over_cap(const fs::path& keep) const noexcept {
  if (cap_bytes_ == 0) return;
  try {
    std::error_code ec;
    struct Item { fs::path path; std::size_t bytes; fs::file_time_type mtime; };
    std::vector<Item> items;
    std::size_t total = 0;
    for (const auto& de : fs::directory_iterator(dir_, ec)) {
      if (ec) break;
      std::error_code fec;
      if (!de.is_regular_file(fec) || fec || de.path().extension() != ".blob") continue;
      const auto sz = de.file_size(fec);
      if (fec) continue;
      const auto mt = de.last_write_time(fec);
      if (fec) continue;
      total += static_cast<std::size_t>(sz);
      items.push_back({de.path(), static_cast<std::size_t>(sz), mt});
    }
    if (total <= cap_bytes_) return;
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
      return a.mtime != b.mtime ? a.mtime < b.mtime : a.path < b.path;
    });
    const fs::path keep_name = keep.filename();
    for (const Item& it : items) {
      if (total <= cap_bytes_) break;
      if (it.path.filename() == keep_name) continue;
      std::error_code rec;
      if (fs::remove(it.path, rec) || !fs::exists(it.path, rec)) total -= std::min(total, it.bytes);
    }
  } catch (...) {}
}

}
