#pragma once

#include "core/admission.h"
#include "core/os.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace tela {

class PinnedUploader;

struct SpillRange {
  std::shared_ptr<const os::MappedFile> file;
  std::size_t file_offset = 0;
  std::size_t bytes = 0;

  ByteSource source() const noexcept {
    return file ? ByteSource{file->data() + file_offset, bytes, file.get(), file_offset} : ByteSource{};
  }
  Copy copy(std::size_t dst_offset = 0) const noexcept {
    return file ? Copy{file->data() + file_offset, dst_offset, bytes, file.get()} : Copy{};
  }
};

class SpillSession {
 public:
  static constexpr std::size_t k_align_bytes = os::DirectWriter::k_align_bytes;
  static constexpr std::size_t k_min_shard_bytes = std::size_t(64) << 20;
  static constexpr std::size_t k_max_shard_bytes = std::size_t(4) << 30;

  explicit SpillSession(const std::filesystem::path& spill_root, std::size_t min_free_bytes = 0,
                        bool allow_sparse = true);
  static std::shared_ptr<SpillSession> open(const std::filesystem::path& spill_dir, std::size_t min_free_bytes = 0);
  ~SpillSession() noexcept;
  SpillSession(const SpillSession&) = delete;
  SpillSession& operator=(const SpillSession&) = delete;
  SpillSession(SpillSession&&) = delete;
  SpillSession& operator=(SpillSession&&) = delete;

  SpillRange write_host(const std::byte* data, std::size_t bytes);
  SpillRange write_device(const void* dev_ptr, std::size_t bytes, cudaStream_t stream, PinnedUploader& bounce);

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

class LayerTable {
 public:
  static constexpr std::size_t k_align_bytes = 256;

  LayerTable() = default;
  LayerTable(const LayerTable&) = delete;
  LayerTable& operator=(const LayerTable&) = delete;
  LayerTable(LayerTable&&) noexcept = default;
  LayerTable& operator=(LayerTable&&) noexcept = default;
  ~LayerTable() noexcept = default;

  static LayerTable open(std::size_t layer_bytes, int count, const std::filesystem::path& spill_dir = {},
                         std::size_t peer_host_need_bytes = 0);
  static LayerTable open(std::span<const std::size_t> layer_bytes, const std::filesystem::path& spill_dir = {},
                         std::size_t peer_host_need_bytes = 0);
  static std::size_t ram_bytes(std::size_t layer_bytes, int count) noexcept;

  std::byte* stage(int layer);
  void commit(int layer);
  void commit(int layer, const std::byte* data);

  ByteSource source(int layer) const;
  Pieces pieces(int passes = 1) const;

  bool pin(std::size_t headroom_bytes = 0, const char* perf_key = "layer_table_pin");

  explicit operator bool() const noexcept { return !sizes_.empty(); }
  bool spilled() const noexcept { return session_ != nullptr; }
  bool is_pinned() const noexcept { return ram_ && ram_->is_pinned(); }
  int count() const noexcept { return static_cast<int>(sizes_.size()); }
  std::size_t slot_bytes() const noexcept { return slot_bytes_; }
  std::size_t total_bytes() const noexcept { return total_bytes_; }
  std::size_t stage_bytes() const noexcept { return stage_ ? stage_->size() : 0; }
  Pinned* ram() const noexcept { return ram_.get(); }

 private:
  void check_layer(int layer, const char* fn) const;
  void mark_committed(int layer);

  std::shared_ptr<SpillSession> session_;
  std::vector<SpillRange> spilled_;
  std::unique_ptr<Pinned> ram_;
  std::unique_ptr<Pinned> stage_;
  std::vector<std::size_t> sizes_;
  std::vector<std::size_t> offsets_;
  std::vector<std::uint8_t> done_;
  std::size_t committed_ = 0;
  std::size_t slot_bytes_ = 0;
  std::size_t total_bytes_ = 0;
  int staged_ = -1;
};

}
