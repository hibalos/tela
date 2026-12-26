#include "core/ring.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace tela {
namespace {

constexpr std::size_t k_huge_bytes = std::size_t(2) << 20;

std::size_t align_page_checked(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Pinned: size must be nonzero");
  const std::size_t page = os::page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (page - 1)) throw std::bad_alloc();
  return (bytes + page - 1) / page * page;
}

void note_pin_exhausted(const char* perf_key, const admission::Exhausted& e) {
  if (perf_key)
    perf::state().note(perf_key, e.resource.kind == admission::ResourceKind::pin ? "cudaHostRegister_fallback" : "low_host_ram");
}

struct PinRegisterFailed {};

void register_host_range(std::byte* base, std::size_t span, std::vector<cuda::PinSlice>& slices) {
  slices.clear();
  if (cudaHostRegister(base, span, cudaHostRegisterPortable) == cudaSuccess) return;
  (void)cudaGetLastError();
  if (span > cuda::k_pin_slice_bytes &&
      cuda::SlicedPinnedHost::register_slices(base, span,
                                              cudaHostRegisterPortable | cudaHostRegisterMapped, slices))
    return;
  throw PinRegisterFailed{};
}

void note_pin_rollback_failed() noexcept {
  static std::once_flag once;
  std::call_once(once, [] { perf::state().note("host_pin_rollback_failed", "previous_pin_lost"); });
}

std::size_t uncovered_bytes(const std::vector<std::pair<std::size_t, std::size_t>>& ranges, std::size_t a, std::size_t b) noexcept {
  std::size_t total = b > a ? b - a : 0;
  for (const auto& [lo, hi] : ranges)
    if (hi > a && lo < b) total -= std::min(b, hi) - std::max(a, lo);
  return total;
}

void merge_range_inplace(std::vector<std::pair<std::size_t, std::size_t>>& ranges, std::size_t a, std::size_t b) noexcept {
  if (a >= b) return;
  std::size_t i = 0;
  while (i < ranges.size() && ranges[i].second < a) ++i;
  std::size_t j = i;
  for (; j < ranges.size() && ranges[j].first <= b; ++j) { a = std::min(a, ranges[j].first); b = std::max(b, ranges[j].second); }
  if (i == j) ranges.insert(ranges.begin() + static_cast<std::ptrdiff_t>(i), {a, b});
  else { ranges[i] = {a, b}; ranges.erase(ranges.begin() + static_cast<std::ptrdiff_t>(i + 1), ranges.begin() + static_cast<std::ptrdiff_t>(j)); }
}

std::size_t subtract_range_inplace(std::vector<std::pair<std::size_t, std::size_t>>& ranges, std::size_t a, std::size_t b,
                                   bool& split_oom) noexcept {
  split_oom = false;
  if (a >= b || ranges.empty()) return 0;
  std::size_t removed = 0;
  for (std::size_t i = 0; i < ranges.size();) {
    auto& [lo, hi] = ranges[i];
    if (hi <= a) { ++i; continue; }
    if (lo >= b) break;
    if (lo < a && hi > b) {
      if (ranges.size() == ranges.capacity()) { try { ranges.reserve(ranges.size() + 1); } catch (...) { split_oom = true; return 0; } }
      const std::size_t right_hi = ranges[i].second;
      ranges[i].second = a;
      ranges.insert(ranges.begin() + static_cast<std::ptrdiff_t>(i + 1), {b, right_hi});
      return b - a;
    }
    removed += std::min(hi, b) - std::max(lo, a);
    if (lo < a) { hi = a; ++i; } else if (hi > b) { lo = b; ++i; } else ranges.erase(ranges.begin() + static_cast<std::ptrdiff_t>(i));
  }
  return removed;
}

}

Pinned::Pinned(std::size_t bytes, UnpinnedTag) {
  size_ = align_page_checked(bytes);
  committed_ranges_.reserve(1);
  auto alloc = [&] { data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::alloc_host(size_)); };
  try { admission::Ledger::Grant g = cuda::reserve_host_ram(size_); g.back(alloc); commit_grant_ = std::move(g); }
  catch (const admission::Exhausted&) { alloc(); }
  committed_ranges_.emplace_back(0, size_);
}

Pinned::Pinned(std::size_t bytes, ReservedTag) : is_reserved_(true) {
  size_ = align_page_checked(bytes);
#ifdef __linux__
  data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::reserve_host(size_));
#else
  data_ = static_cast<std::byte*>(os::reserve_host(size_));
#endif
}

std::unique_ptr<Pinned> Pinned::unpinned(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, UnpinnedTag{}));
}

std::unique_ptr<Pinned> Pinned::reserved(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, ReservedTag{}));
}

std::size_t Pinned::total_pinned_bytes() noexcept { return os::currently_pinned_bytes(); }

Pinned::Pinned(std::size_t bytes, std::size_t headroom_bytes, const char* perf_key)
    : Pinned(bytes, UnpinnedTag{}) {
  (void)pin(0, size_, headroom_bytes, perf_key);
}

void Pinned::commit(std::size_t offset_bytes, std::size_t bytes) {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  const std::size_t clamped = std::min(bytes, size_ - offset_bytes);
  const std::size_t page = os::page_size_bytes();
  const std::size_t start = (offset_bytes / page) * page;
  const std::size_t end = std::min(size_, checked::round_up(checked::add(offset_bytes, clamped), page));
  const std::size_t delta = uncovered_bytes(committed_ranges_, start, end);
  if (delta == 0) return;
  committed_ranges_.reserve(committed_ranges_.size() + 2);
  admission::Ledger::Grant grant = cuda::reserve_host_ram(delta);
  grant.back([&] { os::commit_host(data_, start, end - start); });
  commit_grant_.absorb(std::move(grant));
  merge_range_inplace(committed_ranges_, start, end);
}

void Pinned::decommit(std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  const std::size_t page = os::page_size_bytes();
  const std::size_t req_end = offset_bytes + std::min(bytes, size_ - offset_bytes);
  if (offset_bytes > std::numeric_limits<std::size_t>::max() - (page - 1)) return;
  const std::size_t begin = ((offset_bytes + page - 1) / page) * page;
  const std::size_t end = (req_end / page) * page;
  if (begin >= end) return;
  auto decommit_span = [&](std::size_t lo, std::size_t hi) noexcept {
    if (lo >= hi) return;
    bool split_oom = false;
    const std::size_t freed = subtract_range_inplace(committed_ranges_, lo, hi, split_oom);
    if (!split_oom) commit_grant_.teardown_bytes(freed, [&] { os::decommit_host(data_, lo, hi - lo); });
  };
  if (!is_pinned_ || !pinned_base_ || pinned_bytes_ == 0) {
    decommit_span(begin, end);
    return;
  }
  const std::size_t pin_start = static_cast<std::size_t>(pinned_base_ - data_);
  const std::size_t pin_end = pin_start + pinned_bytes_;
  if (begin < pin_start) decommit_span(begin, std::min(end, pin_start));
  if (end > pin_end) decommit_span(std::max(begin, pin_end), end);
}

bool Pinned::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes, const char* perf_key) {
  if (!data_ || bytes == 0 || offset_bytes >= size_) {
    unpin();
    return true;
  }
  const std::size_t clamped_bytes = std::min(bytes, size_ - offset_bytes);
  const std::size_t page = os::page_size_bytes();
  const std::size_t start = (offset_bytes / page) * page;
  const std::size_t end = std::min(size_, ((offset_bytes + clamped_bytes + page - 1) / page) * page);
  const std::size_t span = end - start;
  if (span == 0) {
    unpin();
    return true;
  }
  if (is_pinned_ && pinned_base_ == data_ + start && pinned_bytes_ == span) return true;

  if (is_reserved_) {
    try { commit(start, span); }
    catch (const admission::Exhausted& e) { note_pin_exhausted(perf_key, e); return false; }
  } else if (!commit_grant_) {
    if (perf_key) perf::state().note(perf_key, "low_host_ram");
    return false;
  }

  const bool had_pin = is_pinned_ && pinned_base_ != nullptr;
  std::byte* const old_base = had_pin ? pinned_base_ : nullptr;
  const std::size_t old_bytes = had_pin ? pinned_bytes_ : 0;
  const bool old_sliced = had_pin && !pinned_slices_.empty();
  if (had_pin) {
    const std::size_t delta = span > old_bytes ? span - old_bytes : 0;
    try {
      const admission::Ledger::Grant pre_check = cuda::reserve_host_pin(delta, headroom_bytes);
      (void)pre_check;
    } catch (const admission::Exhausted& e) {
      note_pin_exhausted(perf_key, e);
      return false;
    }
  }

  auto rollback_old = [&]() noexcept {
    if (!had_pin) return;
    try {
      admission::Ledger::Grant rb_grant = cuda::reserve_host_pin(old_bytes, 0);
      std::vector<cuda::PinSlice> rb_slices;
      rb_grant.back([&] {
        if (old_sliced) {
          if (!cuda::SlicedPinnedHost::register_slices(
                  old_base, old_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped, rb_slices))
            throw PinRegisterFailed{};
        } else {
          register_host_range(old_base, old_bytes, rb_slices);
        }
      });
      pin_grant_ = std::move(rb_grant);
      pinned_base_ = old_base;
      pinned_bytes_ = old_bytes;
      pinned_slices_ = std::move(rb_slices);
      is_pinned_ = true;
    } catch (...) {
      pinned_slices_.clear();
      pinned_base_ = nullptr;
      pinned_bytes_ = 0;
      is_pinned_ = false;
      note_pin_rollback_failed();
    }
  };

  unpin();
  admission::Ledger::Grant pin_grant;
  try { pin_grant = cuda::reserve_host_pin(span, headroom_bytes); }
  catch (const admission::Exhausted& e) {
    note_pin_exhausted(perf_key, e);
    rollback_old();
    return false;
  }
  std::vector<cuda::PinSlice> new_slices;
  try {
    pin_grant.back([&] { register_host_range(data_ + start, span, new_slices); });
  } catch (const PinRegisterFailed&) {
    if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    rollback_old();
    return false;
  }
  pin_grant_ = std::move(pin_grant);
  pinned_slices_ = std::move(new_slices);
  pinned_base_ = data_ + start; pinned_bytes_ = span; is_pinned_ = true;
  return true;
}

void Pinned::unpin() noexcept {
  if (is_pinned_ && pinned_base_) {
    pin_grant_.teardown([&] {
      if (!pinned_slices_.empty()) cuda::SlicedPinnedHost::unregister_slices(pinned_base_, pinned_slices_);
      else (void)cudaHostUnregister(pinned_base_);
    });
  }
  pinned_slices_.clear();
  pinned_base_ = nullptr;
  pinned_bytes_ = 0;
  is_pinned_ = false;
}

namespace cuda {

std::vector<PinSlice> plan_pin_slices(std::size_t total_bytes, std::size_t page_bytes, std::size_t slice_bytes,
                                      std::size_t max_slices) {
  if (total_bytes == 0 || page_bytes == 0 || slice_bytes == 0 || max_slices == 0) return {};
  const std::size_t aligned = checked::round_up(std::max(slice_bytes, page_bytes), page_bytes);
  const std::size_t count = checked::ceil_div(total_bytes, aligned);
  if (count > max_slices) return {};
  std::vector<PinSlice> out;
  out.reserve(count);
  for (std::size_t off = 0; off < total_bytes;) {
    const std::size_t len = std::min(aligned, total_bytes - off);
    out.push_back({off, len});
    off += len;
  }
  return out;
}

bool SlicedPinnedHost::register_slices(std::byte* base, std::size_t span_bytes, unsigned flags,
                                       std::vector<PinSlice>& out_slices, std::vector<void*>* out_dev_ptrs) noexcept {
  out_slices.clear();
  if (out_dev_ptrs) out_dev_ptrs->clear();
  if (!base || span_bytes == 0) return false;
  auto rollback = [&]() noexcept { unregister_slices(base, out_slices); if (out_dev_ptrs) out_dev_ptrs->clear(); return false; };
  try {
    auto planned = plan_pin_slices(span_bytes, os::page_size_bytes());
    if (planned.empty()) return false;
    out_slices.reserve(planned.size());
    if (out_dev_ptrs) out_dev_ptrs->reserve(planned.size());
    for (const PinSlice& s : planned) {
      if (cudaHostRegister(base + s.offset_bytes, s.bytes, flags) != cudaSuccess) { (void)cudaGetLastError(); return rollback(); }
      if (out_dev_ptrs) {
        void* dev = nullptr;
        if (cudaHostGetDevicePointer(&dev, base + s.offset_bytes, 0) != cudaSuccess) { (void)cudaGetLastError(); dev = nullptr; }
        out_dev_ptrs->push_back(dev);
      }
      out_slices.push_back(s);
    }
    return true;
  } catch (...) { return rollback(); }
}

void SlicedPinnedHost::unregister_slices(std::byte* base, std::vector<PinSlice>& slices) noexcept {
  for (std::size_t i = slices.size(); i > 0; --i) (void)cudaHostUnregister(base + slices[i - 1].offset_bytes);
  slices.clear();
}

}  // namespace cuda

Pinned::~Pinned() noexcept {
  unpin();
  if (data_) {
    std::byte* ptr = std::exchange(data_, nullptr);
    const std::size_t sz = std::exchange(size_, 0);
    const bool res = is_reserved_;
    commit_grant_.teardown([ptr, sz, res] { if (res) os::release_host(ptr, sz); else os::free_host(ptr, sz); });
  }
}

Ring::Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute, PinnedUploader* uploader)
    : pieces_(pieces),
      uploader_(uploader),
      window_{static_cast<int>(pieces.copies.size()), slots, 0, 0},
      device_(device),
      compute_(compute),
      pending_release_(pieces.copies.size(), 0) {
  if (slots < 1 || pieces.copies.empty() || pieces.slot_bytes == 0)
    throw std::invalid_argument("Ring: needs slots, pieces and a slot size");
  for (const auto& copies : pieces.copies)
    for (const Copy& copy : copies) {
      if (copy.file && !uploader_) throw std::invalid_argument("Ring: file-backed copy needs an uploader");
      if (copy.offset > pieces.slot_bytes || copy.bytes > pieces.slot_bytes - copy.offset)
        throw std::invalid_argument("Ring: a copy does not fit its slot");
    }
  copy_ = gpu::Stream::create(true, true);
  copied_.reserve(pieces.copies.size());
  freed_.reserve(pieces.copies.size());
  for (std::size_t i = 0; i < pieces.copies.size(); ++i) {
    copied_.push_back(gpu::Event::create());
    freed_.push_back(gpu::Event::create());
  }
  const gpu::Event start = gpu::Event::create();
  start.record(compute_);
  start.wait_on(copy_);
  CUDA_CHECK(cudaGetDevice(&dev_));
  if (uploader_) {
    feeder_ = std::make_unique<RingFeeder>(
        window_.count, window_.slots,
        [this, dev_set = false](int piece) mutable {
          if (!dev_set) {
            CUDA_CHECK(cudaSetDevice(dev_));
            dev_set = true;
          }
          upload_piece(piece);
        },
        [this] {
          gpu::drain_teardown(copy_);
          if (uploader_) uploader_->release_staging();
        });
  }
}

Ring::~Ring() noexcept {
  if (feeder_) {
    feeder_->stop();
    if (feeder_->had_activity() || copy_dirty_) {
      int prev_dev = -1;
      const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_);
      if (switched) (void)cudaSetDevice(dev_);
      gpu::drain_teardown(copy_);
      copy_dirty_ = false;
      if (uploader_) uploader_->drain();
      if (switched) (void)cudaSetDevice(prev_dev);
    }
  } else if (window_.issued > window_.released || copy_dirty_) {
    int prev_dev = -1;
    const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_);
    if (switched) (void)cudaSetDevice(dev_);
    gpu::drain_teardown(copy_);
    copy_dirty_ = false;
    if (switched) (void)cudaSetDevice(prev_dev);
  }
}

void Ring::upload_piece(int piece) {
  if (piece >= window_.slots) freed_[static_cast<std::size_t>(piece - window_.slots)].wait_on(copy_);
  std::byte* dst = device_ + static_cast<std::size_t>(window_.slot_of(piece)) * pieces_.slot_bytes;
  const auto& copies = pieces_.copies[static_cast<std::size_t>(piece)];
  if (uploader_ && copies.size() > 1) {
    std::vector<DevCopy> batch;
    batch.reserve(copies.size());
    for (const Copy& copy : copies) {
      if (copy.file) {
        const auto off = copy.file->offset_of(copy.host, copy.bytes);
        if (!off) throw std::invalid_argument("Ring: source outside mapped file");
        batch.push_back(DevCopy{dst + copy.offset, {copy.host, copy.bytes, copy.file, *off}});
      } else {
        batch.push_back(DevCopy{dst + copy.offset, {copy.host, copy.bytes, nullptr, 0}});
      }
    }
    uploader_->upload_batch(batch, copy_);
  } else {
    for (const Copy& copy : copies) {
      if (copy.file) uploader_->upload_streamed(dst + copy.offset, copy, copy_);
      else {
        if (!copy.host && copy.bytes > 0) throw std::invalid_argument("Ring: null host copy pointer");
        CUDA_CHECK(cudaMemcpyAsync(dst + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_));
      }
    }
  }
  copied_[static_cast<std::size_t>(piece)].record(copy_);
}

void Ring::prefetch() {
  if (!feeder_) {
    issue();
    return;
  }
  feeder_->prefetch();
}

void Ring::issue() try {
  if (issue_error_) std::rethrow_exception(issue_error_);
  while (window_.can_issue()) {
    copy_dirty_ = true;
    upload_piece(window_.issued);
    window_.next_issue();
  }
} catch (...) {
  if (uploader_) {
    gpu::drain_teardown(copy_);
    copy_dirty_ = false;
    uploader_->release_staging();
  }
  throw;
}

const std::byte* Ring::acquire(int piece) {
  window_.check_acquire_range(piece);
  if (!feeder_) {
    issue();
    window_.check_acquired(piece);
    copied_[static_cast<std::size_t>(piece)].wait_on(compute_);
    return slot(piece);
  }
  if (piece >= window_.released + window_.slots) {
    throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                           std::to_string(piece - window_.slots) + " to be released");
  }
  feeder_->wait_issued(piece);
  copied_[static_cast<std::size_t>(piece)].wait_on(compute_);
  return slot(piece);
}

void Ring::release(int piece) {
  window_.check_release(piece);
  freed_[static_cast<std::size_t>(piece)].record(compute_);
  ++window_.released;
  while (window_.released < window_.count && pending_release_[static_cast<std::size_t>(window_.released)]) {
    pending_release_[static_cast<std::size_t>(window_.released)] = 0;
    ++window_.released;
  }
  if (!feeder_) {
    issue();
    return;
  }
  feeder_->notify_released(window_.released, true);
}

void Ring::release_nothrow(int piece) noexcept {
  if (piece < window_.released || piece >= window_.count) return;
  const auto idx = static_cast<std::size_t>(piece);
  if (pending_release_[idx]) return;
  if (cudaEventRecord(freed_[idx], compute_) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  pending_release_[idx] = 1;
  bool advanced = false;
  while (window_.released < window_.count && pending_release_[static_cast<std::size_t>(window_.released)]) {
    pending_release_[static_cast<std::size_t>(window_.released)] = 0;
    ++window_.released;
    advanced = true;
  }
  if (!advanced) return;
  if (!feeder_) {
    try { issue(); } catch (...) { issue_error_ = std::current_exception(); }
    return;
  }
  feeder_->notify_released(window_.released, false);
}

}
