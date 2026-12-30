#include "core/pinned_uploader.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace tela {
namespace {

bool can_direct_into(const void* dst, std::size_t off, std::size_t bytes, std::size_t align) noexcept {
  const std::size_t mask = align - 1;
  return ((reinterpret_cast<std::uintptr_t>(dst) | off | bytes) & mask) == 0;
}

template <class CopyT>
std::vector<std::size_t> sort_indices(std::span<const CopyT> copies) {
  std::vector<std::size_t> order;
  order.reserve(copies.size());
  for (std::size_t i = 0; i < copies.size(); ++i) {
    if (copies[i].src.bytes > 0) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    const auto& sa = copies[a].src;
    const auto& sb = copies[b].src;
    if (sa.file != sb.file) return reinterpret_cast<std::uintptr_t>(sa.file) < reinterpret_cast<std::uintptr_t>(sb.file);
    return sa.offset_bytes < sb.offset_bytes;
  });
  return order;
}

template <class CopyT>
std::size_t coalesce_span(std::span<const CopyT> copies, const std::vector<std::size_t>& order, std::size_t start_idx,
                          std::size_t max_span_bytes, std::size_t& span_start, std::size_t& span_end) noexcept {
  const auto& first = copies[order[start_idx]].src;
  span_start = first.offset_bytes;
  span_end = first.offset_bytes + first.bytes;
  std::size_t j = start_idx + 1;
  while (j < order.size()) {
    const auto& next = copies[order[j]].src;
    if (next.file != first.file) break;
    if (next.offset_bytes > span_end + PinnedUploader::k_coalesce_gap_bytes) break;
    const std::size_t cand_end = std::max(span_end, next.offset_bytes + next.bytes);
    if (cand_end - span_start > max_span_bytes) break;
    span_end = cand_end;
    ++j;
  }
  return j;
}

}

PinnedUploader::PinnedUploader(const char* note_tag, std::size_t slot_bytes, int threads)
    : note_tag_(note_tag ? note_tag : "uploader_unpinned"),
      slot_bytes_(((slot_bytes > 0 ? slot_bytes : k_default_slot_bytes) + k_direct_align_bytes - 1) &
                  ~(k_direct_align_bytes - 1)),
      threads_(threads > 0 ? threads : 1) {
  try {
    for (int t = 1; t < threads_; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
  } catch (const std::exception&) {
    stop_workers();
    threads_ = 1;
    stop_ = false;
    const std::string detail = note_tag_ + ": worker_thread_failed";
    perf::state().note("uploader_worker_thread_failed", detail.c_str());
  }
}

PinnedUploader::~PinnedUploader() noexcept { release(); }

bool PinnedUploader::ensure_gpu() {
  if (gpu_init_attempted_) return ready_.load(std::memory_order_acquire);
  gpu_init_attempted_ = true;
  const std::size_t alloc_bytes = slot_bytes_ + 2 * k_direct_align_bytes;
  auto fail = [&](const char* reason, bool clear) {
    const std::string detail = note_tag_ + ": " + reason;
    perf::state().note("uploader_unpinned", detail.c_str());
    if (clear) clear_gpu_buffers();
    return false;
  };
  try {
    const std::size_t headroom_bytes = os::host_pin_headroom_bytes();
    for (int i = 0; i < 2; ++i) {
      buf_[i] = try_pin(alloc_bytes, headroom_bytes);
      if (!buf_[i] || !buf_[i]->is_pinned()) return fail("pinned_alloc_failed", true);
      done_[i] = gpu::Event::create(cudaEventDisableTiming);
    }
  } catch (const std::exception&) {
    return fail("pinned_alloc_failed", true);
  }
  ready_.store(true, std::memory_order_release);
  return true;
}

std::size_t PinnedUploader::host_bounce_limit() const noexcept {
  if (host_bounce_) return host_bounce_payload_bytes_;
  std::size_t payload = std::min(k_host_bounce_bytes, slot_bytes_);
  if (const auto ram = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0}); ram && ram->account.cap_bytes) {
    const std::size_t rem = vram::sat_sub(*ram->account.cap_bytes, ram->account.owned_bytes);
    if (rem > 2 * k_direct_align_bytes) {
      const std::size_t max_pay = ((rem - 2 * k_direct_align_bytes) / k_direct_align_bytes) * k_direct_align_bytes;
      if (max_pay >= (std::size_t(64) << 10) && max_pay < payload) payload = max_pay;
    }
  }
  return std::max(payload, k_direct_align_bytes);
}

std::byte* PinnedUploader::ensure_host_bounce() {
  if (!host_bounce_) {
    const std::size_t payload = host_bounce_limit();
    host_bounce_ = Pinned::unpinned(payload + 2 * k_direct_align_bytes);
    host_bounce_payload_bytes_ = payload;
  }
  return host_bounce_->data();
}

std::byte* PinnedUploader::acquire_slot() {
  if (in_flight_[slot_]) {
    done_[slot_].sync();
    in_flight_[slot_] = false;
  }
  return buf_[slot_]->data();
}

void PinnedUploader::record_or_sync_slot(cudaStream_t stream) noexcept {
  try {
    done_[slot_].record(stream);
    in_flight_[slot_] = true;
    slot_ ^= 1;
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[slot_] = false;
  }
}

void PinnedUploader::submit_slot(cudaStream_t stream) {
  try {
    done_[slot_].record(stream);
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[slot_] = false;
    throw;
  }
  in_flight_[slot_] = true;
  slot_ ^= 1;
}

void PinnedUploader::run_copy(std::byte* dst, const std::byte* src, std::size_t bytes) {
  run_job({JobKind::copy_warm, dst, src, nullptr, 0, bytes, 64});
}

void PinnedUploader::run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                                std::size_t align) {
  run_job({JobKind::read_direct, dst, nullptr, file, file_off, bytes, align});
}

void PinnedUploader::run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes) {
  run_job({JobKind::read_cached, dst, nullptr, file, file_off, bytes, 64});
}

PinnedUploader::FilePlan PinnedUploader::plan_read(const os::MappedFile* file, std::size_t file_off,
                                                   std::size_t bytes) noexcept {
  if (!file || bytes == 0) return {};
  if (file->prefers_cached_read() && file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  if (file->is_cached(file_off, bytes)) {
    return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
  }
  if (file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  const std::size_t align = file->direct_align_bytes();
  if (align > 0 && align <= k_direct_align_bytes && is_pow2(align)) {
    return {JobKind::read_direct, align};
  }
  return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
}

std::size_t PinnedUploader::fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                                           std::size_t span_bytes, FilePlan plan) {
  if (plan.kind == JobKind::read_direct) {
    const std::size_t aligned_off = span_start & ~(plan.align - 1);
    const std::size_t read_len = round_up((span_start - aligned_off) + span_bytes, plan.align);
    run_direct(dst, file, aligned_off, read_len, plan.align);
    return aligned_off;
  }
  if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, span_start, span_bytes);
    return span_start;
  }
  run_copy(dst, file->data() + span_start, span_bytes);
  return span_start;
}

void PinnedUploader::read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                                     std::size_t bytes, FilePlan plan) {
  if (plan.kind == JobKind::copy_warm) {
    run_copy(dst, file->data() + file_off, bytes);
  } else if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, file_off, bytes);
  } else if (can_direct_into(dst, file_off, bytes, plan.align)) {
    run_direct(dst, file, file_off, bytes, plan.align);
  } else {
    std::byte* bounce = ensure_host_bounce();
    const std::size_t base_off = fill_from_file(bounce, file, file_off, bytes, plan);
    run_copy(dst, bounce + (file_off - base_off), bytes);
  }
}

void PinnedUploader::upload(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  if (src.bytes == 0) return;
  const DevCopy item{dst_dev, src};
  upload_batch(std::span<const DevCopy>(&item, 1), stream);
}

void PinnedUploader::upload_streamed(void* dst_dev, const Copy& copy, cudaStream_t stream) {
  if (copy.bytes == 0) return;
  if (!copy.file || !copy.file->prefers_cached_read()) {
    upload(dst_dev, copy.host, copy.bytes, stream);
    return;
  }
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const auto offset = copy.file->offset_of(copy.host, copy.bytes);
  if (!offset) throw std::invalid_argument("upload_streamed: source outside checkpoint");
  if (ensure_gpu()) {
    upload_staged(dst_dev, {copy.host, copy.bytes, copy.file, *offset}, stream);
    return;
  }

  upload_bounce(dst_dev, copy.file, *offset, copy.bytes, stream);
}

void PinnedUploader::upload_bounce(void* dst_dev, const os::MappedFile* file, std::size_t file_offset,
                                   std::size_t bytes, cudaStream_t stream) {
  auto* dst = static_cast<std::byte*>(dst_dev);
  auto* bounce = ensure_host_bounce();
  for (std::size_t off = 0; off < bytes;) {
    const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
    const std::size_t file_off = file_offset + off;
    const FilePlan plan = plan_read(file, file_off, chunk);
    const std::size_t base_off = fill_from_file(bounce, file, file_off, chunk, plan);
    CUDA_CHECK(cudaMemcpyAsync(dst + off, bounce + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_staged(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  auto* dst = static_cast<std::byte*>(dst_dev);
  for (std::size_t off = 0; off < src.bytes;) {
    const std::size_t chunk = std::min(slot_bytes_, src.bytes - off);
    std::byte* slot_buf = acquire_slot();
    std::size_t delta = 0;
    if (src.file) {
      const std::size_t file_off = src.offset_bytes + off;
      const FilePlan plan = plan_read(src.file, file_off, chunk);
      const std::size_t base_off = fill_from_file(slot_buf, src.file, file_off, chunk, plan);
      delta = file_off - base_off;
    } else {
      run_copy(slot_buf, src.data + off, chunk);
    }
    CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + delta, chunk, cudaMemcpyHostToDevice, stream));
    submit_slot(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_batch(std::span<const DevCopy> copies, cudaStream_t stream) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  if (!ensure_gpu()) {
    bool needs_sync = false;
    for (std::size_t idx : order) {
      const DevCopy& c = copies[idx];
      if (c.src.file && c.src.file->prefers_cached_read()) {
        upload_bounce(c.dst_dev, c.src.file, c.src.offset_bytes, c.src.bytes, stream);
        needs_sync = false;
        continue;
      }
      needs_sync = true;
      CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, stream));
    }
    if (needs_sync) gpu::sync_setup(stream);
    return;
  }

  for (std::size_t i = 0; i < order.size();) {
    const DevCopy& first = copies[order[i]];
    if (!first.src.file) {
      if (first.src.bytes > slot_bytes_) {
        upload_staged(first.dst_dev, first.src, stream);
        ++i;
        continue;
      }
      std::byte* slot_buf = acquire_slot();
      std::size_t used = 0;
      bool queued = false;
      try {
        while (i < order.size()) {
          const DevCopy& item = copies[order[i]];
          if (item.src.file != nullptr) break;
          const std::size_t aligned_used = round_up(used, std::size_t(16));
          if (aligned_used + item.src.bytes > slot_bytes_) break;
          run_copy(slot_buf + aligned_used, item.src.data, item.src.bytes);
          CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used, item.src.bytes,
                                     cudaMemcpyHostToDevice, stream));
          used = aligned_used + item.src.bytes;
          queued = true;
          ++i;
        }
      } catch (...) {
        if (queued) record_or_sync_slot(stream);
        throw;
      }
      if (queued) submit_slot(stream);
      continue;
    }

    if (first.src.bytes > slot_bytes_) {
      auto* dst = static_cast<std::byte*>(first.dst_dev);
      const os::MappedFile* file = first.src.file;
      for (std::size_t off = 0; off < first.src.bytes;) {
        const std::size_t chunk = std::min(slot_bytes_, first.src.bytes - off);
        const std::size_t file_off = first.src.offset_bytes + off;
        const FilePlan plan = plan_read(file, file_off, chunk);
        std::byte* slot_buf = acquire_slot();
        const std::size_t base_off = fill_from_file(slot_buf, file, file_off, chunk, plan);
        CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
        submit_slot(stream);
        off += chunk;
      }
      ++i;
      continue;
    }

    std::byte* slot_buf = acquire_slot();
    std::size_t used = 0;
    bool queued = false;
    try {
      while (i < order.size()) {
        const DevCopy& cur = copies[order[i]];
        if (!cur.src.file || cur.src.bytes > slot_bytes_) break;
        std::size_t span_start = 0, span_end = 0;
        const std::size_t j = coalesce_span(copies, order, i, slot_bytes_, span_start, span_end);
        const std::size_t span_bytes = span_end - span_start;
        const FilePlan plan = plan_read(cur.src.file, span_start, span_bytes);
        const std::size_t align = (plan.kind == JobKind::read_direct) ? plan.align : std::size_t(16);
        const std::size_t aligned_used = round_up(used, align);
        const std::size_t read_len =
            (plan.kind == JobKind::read_direct)
                ? round_up((span_start - (span_start & ~(plan.align - 1))) + span_bytes, plan.align)
                : span_bytes;
        if (queued && aligned_used + read_len > slot_bytes_) break;
        const std::size_t base_off = fill_from_file(slot_buf + aligned_used, cur.src.file, span_start, span_bytes, plan);
        for (std::size_t k = i; k < j; ++k) {
          const DevCopy& item = copies[order[k]];
          CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used + (item.src.offset_bytes - base_off),
                                     item.src.bytes, cudaMemcpyHostToDevice, stream));
          queued = true;
        }
        used = aligned_used + read_len;
        i = j;
      }
    } catch (...) {
      if (queued) record_or_sync_slot(stream);
      throw;
    }
    if (queued) submit_slot(stream);
  }
}

void PinnedUploader::download_chunks(const void* src_dev, std::size_t bytes, cudaStream_t stream,
                                     DownloadChunkFn on_chunk, void* ctx) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  if (bytes == 0) return;
  if (!src_dev || !on_chunk) throw std::invalid_argument("PinnedUploader::download_chunks: null argument");
  const auto* src = static_cast<const std::byte*>(src_dev);
  if (!ensure_gpu()) {
    std::byte* bounce = ensure_host_bounce();
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(bounce, src + off, chunk, cudaMemcpyDeviceToHost, stream));
      gpu::sync_setup(stream);
      on_chunk(ctx, bounce, chunk);
      off += chunk;
    }
    return;
  }
  drain_locked();
  std::size_t pending[2] = {0, 0};
  auto flush_slot = [&](int s) {
    if (!in_flight_[s]) return;
    done_[s].sync();
    in_flight_[s] = false;
    const std::size_t n = std::exchange(pending[s], 0);
    if (n > 0) on_chunk(ctx, buf_[s]->data(), n);
  };
  try {
    for (std::size_t off = 0; off < bytes;) {
      const int s = slot_;
      flush_slot(s);
      const std::size_t chunk = std::min(slot_bytes_, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(buf_[s]->data(), src + off, chunk, cudaMemcpyDeviceToHost, stream));
      pending[s] = chunk;
      submit_slot(stream);
      off += chunk;
    }
    flush_slot(slot_);
    flush_slot(slot_ ^ 1);
  } catch (...) {
    drain_locked();
    throw;
  }
}

void PinnedUploader::download(void* dst_host, const void* src_dev, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!dst_host || !src_dev) throw std::invalid_argument("PinnedUploader::download: null pointer");
  struct CopyCtx {
    PinnedUploader* self;
    std::byte* dst;
    std::size_t off;
  } ctx{this, static_cast<std::byte*>(dst_host), 0};
  download_chunks(
      src_dev, bytes, stream,
      [](void* raw, const std::byte* data, std::size_t n) {
        auto* c = static_cast<CopyCtx*>(raw);
        c->self->run_copy(c->dst + c->off, data, n);
        c->off += n;
      },
      &ctx);
}

void PinnedUploader::read_host(void* dst_host, const ByteSource& src) {
  if (src.bytes == 0) return;
  const HostCopy item{dst_host, src};
  read_host_batch(std::span<const HostCopy>(&item, 1));
}

void PinnedUploader::read_host_batch(std::span<const HostCopy> copies) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  for (std::size_t i = 0; i < order.size();) {
    const HostCopy& first = copies[order[i]];
    if (!first.src.file) {
      run_copy(static_cast<std::byte*>(first.dst_host), first.src.data, first.src.bytes);
      ++i;
      continue;
    }

    const std::size_t bounce_cap = host_bounce_limit();
    if (first.src.bytes > bounce_cap) {
      auto* dst = static_cast<std::byte*>(first.dst_host);
      const os::MappedFile* file = first.src.file;
      for (std::size_t off = 0; off < first.src.bytes;) {
        const std::size_t chunk = std::min(bounce_cap, first.src.bytes - off);
        const std::size_t file_off = first.src.offset_bytes + off;
        read_host_chunk(dst + off, file, file_off, chunk, plan_read(file, file_off, chunk));
        off += chunk;
      }
      ++i;
      continue;
    }

    std::size_t span_start = 0, span_end = 0;
    const std::size_t j = coalesce_span(copies, order, i, bounce_cap, span_start, span_end);
    const std::size_t span_bytes = span_end - span_start;
    const os::MappedFile* file = first.src.file;
    const FilePlan plan = plan_read(file, span_start, span_bytes);
    if (j == i + 1) {
      read_host_chunk(static_cast<std::byte*>(first.dst_host), file, first.src.offset_bytes, first.src.bytes, plan);
    } else if (plan.kind == JobKind::copy_warm) {
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), item.src.ptr(), item.src.bytes);
      }
    } else {
      std::byte* bounce = ensure_host_bounce();
      const std::size_t base_off = fill_from_file(bounce, file, span_start, span_bytes, plan);
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), bounce + (item.src.offset_bytes - base_off), item.src.bytes);
      }
    }
    i = j;
  }
}

void PinnedUploader::drain_locked() noexcept {
  for (int i = 0; i < 2; ++i) {
    if (in_flight_[i] && done_[i]) {
      done_[i].sync_nothrow();
      in_flight_[i] = false;
    }
  }
}

void PinnedUploader::drain() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  drain_locked();
}

void PinnedUploader::run_slice(const Job& j, int tid, int nthreads) {
  const std::size_t t = static_cast<std::size_t>(tid);
  const std::size_t nt = static_cast<std::size_t>(nthreads);
  if (j.kind == JobKind::read_direct) {
    const std::size_t units = j.bytes / j.align;
    const std::size_t begin = ((units * t) / nt) * j.align;
    const std::size_t end = (tid + 1 == nthreads) ? j.bytes : ((units * (t + 1)) / nt) * j.align;
    if (end > begin) j.file->read_direct(j.file_off + begin, j.dst + begin, end - begin);
    return;
  }
  constexpr std::size_t k_line = 64;
  const std::size_t units = (j.bytes + k_line - 1) / k_line;
  const std::size_t begin = std::min(j.bytes, ((units * t) / nt) * k_line);
  const std::size_t end = (tid + 1 == nthreads) ? j.bytes : std::min(j.bytes, ((units * (t + 1)) / nt) * k_line);
  if (end <= begin) return;
  if (j.kind == JobKind::read_cached) j.file->read_cached(j.file_off + begin, j.dst + begin, end - begin);
  else os::copy_stream(j.dst + begin, j.src + begin, end - begin);
}

void PinnedUploader::run_job(const Job& job) {
  if (job.bytes == 0) return;
  if (job.kind == JobKind::read_direct && !os::prefers_parallel_direct()) {
    run_slice(job, 0, 1);
    return;
  }
  const std::size_t min_parallel = (job.kind == JobKind::copy_warm) ? k_parallel_min_bytes : k_min_chunk_bytes;
  if (job.bytes < min_parallel || workers_.empty()) {
    run_slice(job, 0, 1);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    job_ = job;
    job_err_ = nullptr;
    pending_ = threads_ - 1;
    ++gen_;
  }
  cv_.notify_all();
  std::exception_ptr main_err;
  try {
    run_slice(job, 0, threads_);
  } catch (...) {
    main_err = std::current_exception();
  }
  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    worker_err = std::exchange(job_err_, nullptr);
  }
  if (main_err) std::rethrow_exception(main_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void PinnedUploader::worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    Job j{};
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      j = job_;
    }
    std::exception_ptr err;
    try {
      run_slice(j, tid, threads_);
    } catch (...) {
      err = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (err && !job_err_) job_err_ = err;
    if (--pending_ == 0) done_cv_.notify_one();
  }
}

void PinnedUploader::clear_gpu_buffers() noexcept {
  drain_locked();
  for (int i = 0; i < 2; ++i) {
    done_[i].reset();
    buf_[i].reset();
  }
  ready_.store(false, std::memory_order_release);
}

void PinnedUploader::release_gpu_locked() noexcept {
  clear_gpu_buffers();
  gpu_init_attempted_ = false;
}

void PinnedUploader::release_gpu() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_gpu_locked();
}

void PinnedUploader::stop_workers() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& w : workers_)
    if (w.joinable()) w.join();
  workers_.clear();
}

void PinnedUploader::release_staging_locked() noexcept {
  release_gpu_locked();
  host_bounce_.reset();
  host_bounce_payload_bytes_ = 0;
}

void PinnedUploader::release_staging() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_staging_locked();
}

void PinnedUploader::release() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  stop_workers();
  release_staging_locked();
}

}
