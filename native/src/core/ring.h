#pragma once

#include "core/admission.h"
#include "core/cuda_raii.h"
#include "core/os.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tela {

namespace cuda {

inline constexpr std::size_t k_pin_slice_bytes = std::size_t(2) << 30;
inline constexpr std::size_t k_pin_max_slices = 16;

struct PinSlice { std::size_t offset_bytes = 0, bytes = 0; };

std::vector<PinSlice> plan_pin_slices(std::size_t total_bytes, std::size_t page_bytes,
                                      std::size_t slice_bytes = k_pin_slice_bytes,
                                      std::size_t max_slices = k_pin_max_slices);

struct SlicedPinnedHost {
  static bool register_slices(std::byte* base, std::size_t span_bytes, unsigned flags,
                              std::vector<PinSlice>& out_slices, std::vector<void*>* out_dev_ptrs = nullptr) noexcept;
  static void unregister_slices(std::byte* base, std::vector<PinSlice>& slices) noexcept;
};

}  // namespace cuda

class PinnedUploader;

struct RingWindow {
  int count = 0;
  int slots = 0;
  int issued = 0;
  int released = 0;

  int slot_of(int piece) const noexcept { return piece % slots; }
  bool can_issue() const noexcept { return issued < count && issued < released + slots; }
  int next_issue() noexcept { return issued++; }
  void check_acquire_range(int piece) const {
    if (piece < 0 || piece >= count)
      throw std::out_of_range("Ring::acquire: no piece " + std::to_string(piece));
  }
  void check_acquired(int piece) const {
    if (piece >= issued)
      throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                             std::to_string(piece - slots) + " to be released");
  }
  void check_release(int piece) const {
    if (piece != released)
      throw std::logic_error("Ring::release: pieces are released in order, expected " + std::to_string(released));
  }
};

class RingFeeder {
 public:
  using UploadFn = std::function<void(int)>;
  using OnErrorFn = std::function<void()>;

  RingFeeder(int count, int slots, UploadFn upload, OnErrorFn on_error = {})
      : count_(count), slots_(slots), upload_(std::move(upload)), on_error_(std::move(on_error)) {
    thread_ = std::thread([this] { loop(); });
  }
  ~RingFeeder() noexcept { stop(); }
  RingFeeder(const RingFeeder&) = delete;
  RingFeeder& operator=(const RingFeeder&) = delete;

  void prefetch() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      active_ = true;
    }
    cv_feeder_.notify_one();
  }

  void wait_issued(int piece) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!active_) {
      active_ = true;
      cv_feeder_.notify_one();
    }
    cv_main_.wait(lock, [&] { return issued_ > piece || error_ != nullptr || stop_; });
    if (error_) std::rethrow_exception(error_);
  }

  void notify_released(int released, bool rethrow_error) {
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lock(mu_);
      released_ = released;
      if (rethrow_error) err = error_;
    }
    cv_feeder_.notify_one();
    if (err) std::rethrow_exception(err);
  }

  void stop() noexcept {
    if (!thread_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_feeder_.notify_all();
    thread_.join();
  }

  bool had_activity() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return issued_ > 0 || active_;
  }

 private:
  void loop() noexcept {
    try {
      for (;;) {
        int piece = -1;
        {
          std::unique_lock<std::mutex> lock(mu_);
          cv_feeder_.wait(lock, [&] {
            return stop_ || (active_ && issued_ < count_ && issued_ < released_ + slots_);
          });
          if (stop_ || issued_ >= count_) return;
          piece = issued_;
        }
        upload_(piece);
        {
          std::lock_guard<std::mutex> lock(mu_);
          ++issued_;
        }
        cv_main_.notify_all();
      }
    } catch (...) {
      if (on_error_) {
        try {
          on_error_();
        } catch (...) {
        }
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        error_ = std::current_exception();
      }
      cv_main_.notify_all();
    }
  }

  int count_ = 0;
  int slots_ = 0;
  UploadFn upload_;
  OnErrorFn on_error_;
  mutable std::mutex mu_;
  std::condition_variable cv_feeder_;
  std::condition_variable cv_main_;
  std::thread thread_;
  int issued_ = 0;
  int released_ = 0;
  bool active_ = false;
  bool stop_ = false;
  std::exception_ptr error_;
};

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
           const char* perf_key = "host_pin_pageable");
  void unpin() noexcept;

  std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool is_pinned() const noexcept { return is_pinned_; }
  std::size_t pinned_bytes() const noexcept { return pinned_bytes_; }
  std::size_t pinned_offset() const noexcept {
    return pinned_base_ ? std::size_t(pinned_base_ - data_) : 0;
  }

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
  std::exception_ptr issue_error_;
  int dev_ = 0;
  bool copy_dirty_ = false;
  std::unique_ptr<RingFeeder> feeder_;
  void upload_piece(int piece);
  void issue();
};

}
