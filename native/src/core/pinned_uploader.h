#pragma once

#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace tela {

struct DevCopy {
  void* dst_dev = nullptr;
  ByteSource src;
};

class PinnedUploader {
 public:
  static constexpr std::size_t k_default_slot_bytes = std::size_t(64) << 20;
  static constexpr std::size_t k_min_chunk_bytes = std::size_t(256) << 10;
  static constexpr std::size_t k_parallel_min_bytes = std::size_t(4) << 20;
  static constexpr std::size_t k_direct_align_bytes = 4096;
  static constexpr std::size_t k_coalesce_gap_bytes = std::size_t(64) << 10;
  static constexpr std::size_t k_host_bounce_bytes = std::size_t(16) << 20;
  static constexpr int k_default_threads = 4;

  class DrainGuard {
   public:
    explicit DrainGuard(PinnedUploader& up, gpu::Stream* copy_stream = nullptr) noexcept
        : up_(&up), copy_(copy_stream) {}
    ~DrainGuard() noexcept {
      if (up_) up_->drain();
      if (copy_ && *copy_) gpu::drain_teardown(*copy_);
    }
    DrainGuard(const DrainGuard&) = delete;
    DrainGuard& operator=(const DrainGuard&) = delete;

   private:
    PinnedUploader* up_ = nullptr;
    gpu::Stream* copy_ = nullptr;
  };

  explicit PinnedUploader(const char* note_tag = "uploader_unpinned",
                          std::size_t slot_bytes = k_default_slot_bytes,
                          int threads = k_default_threads);
  ~PinnedUploader() noexcept;
  PinnedUploader(const PinnedUploader&) = delete;
  PinnedUploader& operator=(const PinnedUploader&) = delete;

  void upload(void* dst_dev, const ByteSource& src, cudaStream_t stream);
  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream) {
    upload(dst_dev, ByteSource{static_cast<const std::byte*>(src_host), bytes, nullptr, 0}, stream);
  }
  void upload_streamed(void* dst_dev, const Copy& copy, cudaStream_t stream);
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream);
  using DownloadChunkFn = void (*)(void* ctx, const std::byte* aligned_data, std::size_t bytes);
  void download(void* dst_host, const void* src_dev, std::size_t bytes, cudaStream_t stream);
  void download_chunks(const void* src_dev, std::size_t bytes, cudaStream_t stream,
                       DownloadChunkFn on_chunk, void* ctx);
  void read_host(void* dst_host, const ByteSource& src);
  void read_host_batch(std::span<const HostCopy> copies);
  void drain() noexcept;
  void release_gpu() noexcept;
  void release_staging() noexcept;
  bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }

 private:
  enum class JobKind : std::uint8_t { copy_warm, read_direct, read_cached };
  struct FilePlan {
    JobKind kind = JobKind::copy_warm;
    std::size_t align = 0;
  };
  struct Job {
    JobKind kind = JobKind::copy_warm;
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    const os::MappedFile* file = nullptr;
    std::size_t file_off = 0;
    std::size_t bytes = 0;
    std::size_t align = 64;
  };

  static FilePlan plan_read(const os::MappedFile* file, std::size_t file_off, std::size_t bytes) noexcept;
  bool ensure_gpu();
  std::size_t host_bounce_limit() const noexcept;
  std::byte* ensure_host_bounce();
  std::byte* acquire_slot();
  void submit_slot(cudaStream_t stream);
  void record_or_sync_slot(cudaStream_t stream) noexcept;
  std::size_t fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                             std::size_t span_bytes, FilePlan plan);
  void read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                       FilePlan plan);
  void upload_staged(void* dst_dev, const ByteSource& src, cudaStream_t stream);
  void upload_bounce(void* dst_dev, const os::MappedFile* file, std::size_t file_offset, std::size_t bytes, cudaStream_t stream);
  void run_copy(std::byte* dst, const std::byte* src, std::size_t bytes);
  void run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                  std::size_t align);
  void run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes);
  static void run_slice(const Job& j, int tid, int nthreads);
  void run_job(const Job& job);
  void worker_loop(int tid);
  void drain_locked() noexcept;
  void release_gpu_locked() noexcept;
  void release_staging_locked() noexcept;
  void clear_gpu_buffers() noexcept;
  void stop_workers() noexcept;
  void release() noexcept;

  std::string note_tag_;
  std::size_t slot_bytes_ = k_default_slot_bytes;
  int threads_ = k_default_threads;
  std::unique_ptr<Pinned> buf_[2];
  gpu::Event done_[2];
  bool in_flight_[2] = {false, false};
  int slot_ = 0;
  bool gpu_init_attempted_ = false;
  std::atomic<bool> ready_{false};
  std::unique_ptr<Pinned> host_bounce_;
  std::size_t host_bounce_payload_bytes_ = 0;
  std::vector<std::thread> workers_;
  std::mutex op_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  Job job_{};
  std::exception_ptr job_err_;
  std::uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

}
