#pragma once

#include "core/admission.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring_feeder.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela {

namespace cuda {

inline constexpr std::size_t k_pin_slice_bytes = std::size_t(2) << 30;
inline constexpr std::size_t k_pin_max_slices = 256;

struct PinSlice { std::size_t offset_bytes = 0, bytes = 0; };

using HostRangeEmitFn = std::function<void(std::size_t offset_bytes, std::size_t bytes)>;

std::vector<PinSlice> plan_pin_slices(std::size_t total_bytes, std::size_t page_bytes,
                                      std::size_t slice_bytes = k_pin_slice_bytes,
                                      std::size_t max_slices = k_pin_max_slices);

void split_registered_host_range(std::size_t offset_bytes, std::size_t bytes, bool is_pinned,
                                 std::size_t pin_offset_bytes, std::size_t pin_bytes,
                                 std::span<const PinSlice> slices, const HostRangeEmitFn& emit);

struct SlicedPinnedHost {
  static bool register_slices(std::byte* base, std::size_t span_bytes, unsigned flags,
                              std::vector<PinSlice>& out_slices, std::vector<void*>* out_dev_ptrs = nullptr,
                              std::size_t slice_bytes = k_pin_slice_bytes) noexcept;
  static void unregister_slices(std::byte* base, std::vector<PinSlice>& slices) noexcept;
};

}  // namespace cuda

class PinnedUploader;

struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
  const os::MappedFile* file = nullptr;
};

class Pinned {
 public:
  class UnpinGuard {
   public:
    explicit UnpinGuard(Pinned* buf = nullptr) noexcept : buf_(buf) {}
    ~UnpinGuard() noexcept {
      if (buf_) buf_->unpin();
    }
    UnpinGuard(const UnpinGuard&) = delete;
    UnpinGuard& operator=(const UnpinGuard&) = delete;

   private:
    Pinned* buf_ = nullptr;
  };
  explicit Pinned(std::size_t bytes, std::size_t headroom_bytes = 0, const char* perf_key = "host_pin_pageable");
  ~Pinned() noexcept;
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;

  static std::unique_ptr<Pinned> unpinned(std::size_t bytes);
  static std::unique_ptr<Pinned> reserved(std::size_t bytes);
  static std::size_t total_pinned_bytes() noexcept;

  void commit(std::size_t offset_bytes, std::size_t bytes);
  void decommit(std::size_t offset_bytes, std::size_t bytes) noexcept;
  bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
           const char* perf_key = "host_pin_pageable",
           std::size_t slice_bytes = cuda::k_pin_slice_bytes);
  void unpin() noexcept;
  void append_copies(std::size_t offset_bytes, std::size_t dst_offset_bytes, std::size_t bytes,
                     std::vector<Copy>& out) const;

  std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool is_pinned() const noexcept { return is_pinned_; }
  std::size_t pinned_bytes() const noexcept { return pinned_bytes_; }
  std::size_t pinned_offset() const noexcept {
    return pinned_base_ ? std::size_t(pinned_base_ - data_) : 0;
  }
  std::span<const cuda::PinSlice> pinned_slices() const noexcept { return pinned_slices_; }

 private:
  struct UnpinnedTag {};
  struct ReservedTag {};
  Pinned(std::size_t bytes, UnpinnedTag);
  Pinned(std::size_t bytes, ReservedTag);

  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::byte* pinned_base_ = nullptr;
  std::size_t pinned_bytes_ = 0;
  std::vector<cuda::PinSlice> pinned_slices_;
  std::vector<std::pair<std::size_t, std::size_t>> committed_ranges_;
  admission::Ledger::Grant commit_grant_;
  admission::Ledger::Grant pin_grant_;
  bool is_pinned_ = false;
  bool is_reserved_ = false;
};

inline std::unique_ptr<Pinned> try_pin(std::size_t bytes, std::size_t headroom_bytes = 0,
                                       const char* perf_key = "host_pin_pageable") {
  return bytes > 0 ? std::make_unique<Pinned>(bytes, headroom_bytes, perf_key) : nullptr;
}

struct Pieces {
  std::vector<std::vector<Copy>> copies;
  std::size_t slot_bytes = 0;

  static Pieces uniform(const std::byte* base, std::size_t piece_bytes, int count, int passes = 1) {
    Pieces p;
    p.slot_bytes = piece_bytes;
    if (count <= 0 || passes <= 0 || piece_bytes == 0) return p;
    p.copies.reserve(std::size_t(passes) * std::size_t(count));
    for (int pass = 0; pass < passes; ++pass)
      for (int i = 0; i < count; ++i)
        p.copies.push_back({Copy{base + std::size_t(i) * piece_bytes, 0, piece_bytes}});
    return p;
  }
};

class Ring {
 public:
  class Guard {
   public:
    Guard() = default;
    Guard(Ring* ring, int piece, const std::byte* p) noexcept : ptr(p), ring_(ring), piece_(piece) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&& o) noexcept
        : ptr(std::exchange(o.ptr, nullptr)), ring_(std::exchange(o.ring_, nullptr)), piece_(o.piece_) {}
    Guard& operator=(Guard&& o) noexcept {
      if (this != &o) {
        if (ring_) ring_->release_nothrow(piece_);
        ptr = std::exchange(o.ptr, nullptr);
        ring_ = std::exchange(o.ring_, nullptr);
        piece_ = o.piece_;
      }
      return *this;
    }
    ~Guard() noexcept {
      if (ring_) ring_->release_nothrow(piece_);
    }

    void release() {
      if (Ring* r = std::exchange(ring_, nullptr)) {
        ptr = nullptr;
        r->release(piece_);
      }
    }

    const std::byte* ptr = nullptr;

   private:
    Ring* ring_ = nullptr;
    int piece_ = -1;
  };

  class DualGuard {
   public:
    DualGuard() = default;
    DualGuard(DualGuard&& o) noexcept
        : first(std::exchange(o.first, nullptr)), second(std::exchange(o.second, nullptr)),
          g1_(std::move(o.g1_)), g0_(std::move(o.g0_)) {}
    DualGuard& operator=(DualGuard&& o) noexcept {
      if (this != &o) {
        g0_ = std::move(o.g0_);
        g1_ = std::move(o.g1_);
        first = std::exchange(o.first, nullptr);
        second = std::exchange(o.second, nullptr);
      }
      return *this;
    }
    void release() { first = second = nullptr; g0_.release(); g1_.release(); }
    const std::byte *first = nullptr, *second = nullptr;
   private:
    friend class Ring;
    DualGuard(Guard a, Guard b) noexcept : first(a.ptr), second(b.ptr), g1_(std::move(b)), g0_(std::move(a)) {}
    Guard g1_, g0_;
  };

  Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute, PinnedUploader* uploader = nullptr);
  ~Ring() noexcept;
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  const std::byte* slot(int piece) const { return device_ + std::size_t(window_.slot_of(piece)) * pieces_.slot_bytes; }
  void prefetch();
  void reset(cudaStream_t compute);
  const std::byte* acquire(int piece);
  [[nodiscard]] Guard lease(int piece) { return Guard(this, piece, acquire(piece)); }
  [[nodiscard]] DualGuard lease_pair(int p0, int p1) {
    Guard g0 = lease(p0);
    return DualGuard(std::move(g0), lease(p1));
  }
  void release(int piece);
  void release_nothrow(int piece) noexcept;

 private:
  const Pieces& pieces_;
  PinnedUploader* uploader_;
  RingWindow window_;
  std::byte* device_;
  cudaStream_t compute_;
  std::vector<gpu::Event> copied_, freed_;
  std::vector<std::uint8_t> pending_release_;
  gpu::Stream copy_;
  gpu::Event start_;
  std::exception_ptr issue_error_;
  int dev_ = 0;
  bool copy_dirty_ = false;
  bool uploader_used_ = false;
  std::unique_ptr<RingFeeder> feeder_;
  void upload_piece(int piece);
  void issue();
};

}
