#pragma once

#include "core/admission.h"
#include "core/arena.h"
#include "core/checked.h"
#include "core/pinned_uploader.h"
#include "core/spill_file.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace tela {

inline constexpr std::size_t k_wddm_max_grow_chunk_bytes = std::size_t(2) << 20;
inline constexpr std::size_t k_wddm_static_grow_chunk_bytes = std::size_t(32) << 20;
inline constexpr std::size_t k_wddm_regrow_cushion_bytes = std::size_t(64) << 20;
inline constexpr int k_wddm_unmap_settle_ms = 5;

constexpr std::size_t choose_vmm_grow_step_bytes(std::size_t remain_bytes, std::size_t chunk_bytes,
                                                 std::size_t granularity_bytes, bool is_wddm,
                                                 bool is_elastic = true) noexcept {
  if (granularity_bytes == 0 || remain_bytes == 0) return 0;
  std::size_t step = granularity_bytes;
  if (chunk_bytes > 0) {
    const std::size_t capped = chunk_bytes < remain_bytes ? chunk_bytes : remain_bytes;
    const std::size_t rem = capped % granularity_bytes;
    step = rem == 0 ? capped : (capped > std::numeric_limits<std::size_t>::max() - (granularity_bytes - rem)
                                    ? remain_bytes : capped + (granularity_bytes - rem));
  }
  if (is_wddm) {
    const std::size_t raw_cap = is_elastic ? k_wddm_max_grow_chunk_bytes : k_wddm_static_grow_chunk_bytes;
    const std::size_t cap =
        raw_cap >= granularity_bytes ? (raw_cap / granularity_bytes) * granularity_bytes : granularity_bytes;
    if (step > cap) step = cap;
  }
  return step;
}

constexpr bool needs_wddm_regrow_settle(bool is_wddm, bool recently_unmapped, std::size_t free_vram_bytes,
                                        std::size_t need_bytes) noexcept {
  return is_wddm && recently_unmapped && need_bytes > 0 &&
         free_vram_bytes < vram::sat_add(need_bytes, k_wddm_regrow_cushion_bytes);
}

enum class HostPin : std::uint8_t { tail, unpinned };

class Heap {
 public:
  static constexpr std::size_t k_no_tail = std::numeric_limits<std::size_t>::max();

  Heap() noexcept = default;
  ~Heap() noexcept;
  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;
  Heap(Heap&& other) noexcept;
  Heap& operator=(Heap&& other) noexcept;

  void reserve(std::size_t bytes);
  void grow(std::size_t target_bytes, std::size_t chunk_bytes = 0, bool is_elastic = true);
  void shrink(std::size_t target_bytes);
  void trim();
  void release() noexcept;

  void* alloc(std::size_t bytes, std::size_t align = 256);
  void* reserve_slice(std::size_t bytes, std::size_t align = 256);
  void* alloc_unmapped(std::size_t bytes, std::size_t align = 256, std::shared_ptr<const os::MappedFile> file = {},
                       std::size_t file_offset = 0, bool defer_host_commit = false);
  void set_spill_dir(std::filesystem::path dir) noexcept { spill_dir_ = std::move(dir); }
  void set_spill_session(std::shared_ptr<SpillSession> session) noexcept { spill_session_ = std::move(session); }
  std::shared_ptr<SpillSession> spill_session() const noexcept { return spill_session_; }
  SpillSession& ensure_spill_session(std::size_t min_free_bytes = 0);
  void borrow_range(std::size_t offset, std::size_t bytes, std::shared_ptr<const os::MappedFile> file,
                    std::size_t file_offset);
  void spill_device_range(std::size_t offset, std::size_t bytes, const void* src_dev, cudaStream_t stream);
  std::vector<Copy> host_copies(std::size_t offset, std::size_t bytes) const;
  std::size_t borrowed_bytes() const noexcept;
  std::size_t spill_bytes() const noexcept;
  std::size_t host_shadow_bytes() const noexcept;
  PinnedUploader* stream_uploader() const noexcept { return uploader_.get(); }
  void reserve_host(std::size_t bytes, std::size_t pin_from_bytes = k_no_tail);
  void pin_host_tail(std::size_t from_bytes, std::size_t slice_bytes = cuda::k_pin_slice_bytes);
  void unpin_host() noexcept;
  void align_granularity();
  void reset();
  void reset_nothrow() noexcept;
  void release_va() noexcept { release(); }
  void set_resident(std::size_t keep_bytes, cudaStream_t stream, HostPin pin = HostPin::tail);
  void park(cudaStream_t stream, HostPin pin = HostPin::tail);
  void restore(cudaStream_t stream);
  void* base() const noexcept { return reinterpret_cast<void*>(base_); }
  std::size_t used() const noexcept { return used_; }
  std::size_t used_bytes() const noexcept { return used_; }
  std::size_t mapped() const noexcept { return mapped_; }
  std::size_t mapped_bytes() const noexcept { return mapped_; }
  std::size_t reserved() const noexcept { return reserved_; }
  std::size_t granularity() const noexcept { return granularity_; }
  std::size_t ensure_granularity();
  std::size_t granularity_bytes() const noexcept { return granularity_; }
  std::uintptr_t base_address() const noexcept { return base_; }
  int device() const noexcept { return device_; }
  bool is_fallback() const noexcept { return is_fallback_; }
  std::byte* host_mut_at(std::size_t offset, std::size_t commit_bytes = 0);
  bool is_parked() const noexcept { return is_parked_; }
  bool has_host() const noexcept { return host_ != nullptr; }
  bool host_is_pinned() const noexcept { return host_ && host_->is_pinned(); }
  std::size_t host_pinned_bytes() const noexcept { return host_ ? host_->pinned_bytes() : 0; }
  std::size_t host_pinned_offset() const noexcept { return host_ ? host_->pinned_offset() : 0; }

 private:
  struct Borrowed {
    std::size_t offset, bytes;
    std::shared_ptr<const os::MappedFile> file;
    std::size_t file_offset;
    bool is_spill = false;
  };
  std::filesystem::path spill_dir_;
  std::shared_ptr<SpillSession> spill_session_;
  std::vector<Borrowed> borrowed_;
  std::unique_ptr<PinnedUploader> uploader_;
  void insert_borrowed(std::size_t offset, std::size_t bytes, std::shared_ptr<const os::MappedFile> file,
                       std::size_t file_offset, bool is_spill = false);
  std::vector<Copy> sources(std::size_t offset, std::size_t bytes) const;
  void ensure_reserved();
  void* bump_alloc(std::size_t bytes, std::size_t align, bool commit, const char* op);
  void ensure_host(std::size_t bytes, std::size_t pin_from_bytes = k_no_tail,
                   std::size_t commit_from = 0, std::size_t commit_bytes = 0);
  struct VmmChunk {
    unsigned long long handle = 0;
    admission::Ledger::Grant grant;
  };
  void unmap_from(std::size_t keep_chunks, bool is_nothrow, bool need_sync = true);
  void unmap_range(std::size_t from_chunk, std::size_t from_offset, bool need_sync = false,
                   bool is_nothrow = true);
  void clear_allocations() noexcept;
  void unpin_shadow() noexcept;
  void apply_pin_tail(std::size_t from_bytes, std::size_t end, std::size_t slice_bytes = cuda::k_pin_slice_bytes);
  void enter_fallback();
  void maybe_settle_wddm_regrow(std::size_t need_bytes) noexcept;
  VmmChunk map_chunk_with_settle(std::uintptr_t address, std::size_t size);

  std::uintptr_t base_ = 0;
  std::size_t reserved_ = 0, mapped_ = 0, virtual_mapped_ = 0, used_ = 0, granularity_ = 0;
  std::size_t tail_start_ = k_no_tail, host_valid_from_ = k_no_tail, host_reserved_ = 0;
  std::size_t host_pin_from_ = k_no_tail, host_pin_end_ = 0, host_pin_failed_span_ = k_no_tail;
  int device_ = -1;
  std::vector<VmmChunk> chunks_;
  std::vector<std::size_t> sizes_;
  Arena fallback_buf_;
  std::unique_ptr<Pinned> host_;
  bool is_parked_ = false, host_defer_pin_ = false, is_fallback_ = false, fallback_noted_ = false, is_wddm_ = false, unmapped_since_grow_ = false;
};

}
