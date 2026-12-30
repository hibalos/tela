#pragma once

#include "core/admission.h"
#include "core/os.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace tela {

struct SpillRange {
  std::shared_ptr<const os::MappedFile> file;
  std::size_t file_offset = 0;
  std::size_t bytes = 0;

  ByteSource source() const noexcept {
    return file ? ByteSource{file->data() + file_offset, bytes, file.get(), file_offset} : ByteSource{};
  }
};

class SpillSession {
 public:
  static constexpr std::size_t k_align_bytes = os::DirectWriter::k_align_bytes;
  static constexpr std::size_t k_min_shard_bytes = std::size_t(64) << 20;
  static constexpr std::size_t k_max_shard_bytes = std::size_t(4) << 30;

  using WriteSpanFn = void (*)(void* ctx, os::DirectWriter& writer, std::size_t offset);

  explicit SpillSession(const std::filesystem::path& spill_root, std::size_t min_free_bytes = 0,
                        bool allow_sparse = true);
  static std::shared_ptr<SpillSession> open(const std::filesystem::path& spill_dir, std::size_t min_free_bytes = 0);
  ~SpillSession() noexcept;
  SpillSession(const SpillSession&) = delete;
  SpillSession& operator=(const SpillSession&) = delete;
  SpillSession(SpillSession&&) = delete;
  SpillSession& operator=(SpillSession&&) = delete;

  SpillRange write_host(const std::byte* data, std::size_t bytes);
  SpillRange write_span(std::size_t bytes, WriteSpanFn fn, void* ctx);

  void unlink_all() noexcept;
  static void sweep_stale(const std::filesystem::path& spill_root) noexcept;
  const std::filesystem::path& dir() const noexcept { return dir_; }
  std::size_t written_bytes() const noexcept { return written_bytes_.load(std::memory_order_acquire); }

 private:
  struct Shard {
    std::filesystem::path path;
    os::DirectWriter writer;
    std::shared_ptr<const os::MappedFile> mapped;
    std::size_t capacity = 0;
    std::size_t cursor = 0;
    admission::Ledger::Grant disk_grant;
  };
  struct Reservation {
    SpillSession* owner = nullptr;
    std::shared_ptr<Shard> shard;
    std::size_t offset = 0;
    std::size_t aligned_bytes = 0;
    Reservation() = default;
    Reservation(SpillSession* o, std::shared_ptr<Shard> s, std::size_t off, std::size_t ab) noexcept
        : owner(o), shard(std::move(s)), offset(off), aligned_bytes(ab) {}
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept
        : owner(std::exchange(other.owner, nullptr)),
          shard(std::move(other.shard)),
          offset(other.offset),
          aligned_bytes(other.aligned_bytes) {}
    ~Reservation() noexcept;
  };

  Reservation reserve_span(std::size_t bytes);
  SpillRange finish_range(const Reservation& res, std::size_t bytes) noexcept;
  void finish_write() noexcept;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::filesystem::path dir_;
  std::vector<std::shared_ptr<Shard>> shards_;
  std::atomic<std::size_t> written_bytes_{0};
  std::uint64_t shard_seq_ = 0;
  std::size_t active_writes_ = 0;
  bool allow_sparse_ = true;
  bool sparse_supported_ = true;
  bool closed_ = false;
};

}  // namespace tela
