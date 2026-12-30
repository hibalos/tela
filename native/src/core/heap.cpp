#include "core/heap.h"

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/spill_file_cuda.h"

namespace tela {

static_assert(static_cast<int>(CUDA_SUCCESS) == 0);
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == 2);
static_assert(static_cast<int>(CUDA_ERROR_OPERATING_SYSTEM) == 304);
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == 801);

namespace {

template <class T>
void reserve_one(std::vector<T>& table) {
  if (table.size() == table.capacity()) table.reserve(std::max<std::size_t>(1, 2 * table.size()));
}

constexpr std::size_t k_bounce_min_bytes = std::size_t(4) << 20;
constexpr std::size_t k_fallback_granularity_bytes = 256;

struct Driver {
  CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
  CUresult(CUDAAPI* device_get)(CUdevice*, int) = nullptr;
  CUresult(CUDAAPI* device_get_attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
  CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
  CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long) = nullptr;
};

const Driver& driver() {
  static const Driver api = [] {
    const char* lib_name = os::cuda_driver_library_name();
    void* lib = os::load_library(lib_name);
    if (!lib) throw std::runtime_error(std::string("Heap: cannot load ") + lib_name);
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::load_symbol(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
    Driver d;
    load(d.get_error_name, "cuGetErrorName");
    load(d.device_get, "cuDeviceGet");
    load(d.device_get_attribute, "cuDeviceGetAttribute");
    load(d.mem_create, "cuMemCreate");
    load(d.mem_map, "cuMemMap");
    load(d.mem_release, "cuMemRelease");
    load(d.mem_set_access, "cuMemSetAccess");
    load(d.mem_unmap, "cuMemUnmap");
    load(d.mem_address_free, "cuMemAddressFree");
    load(d.mem_get_granularity, "cuMemGetAllocationGranularity");
    load(d.mem_address_reserve, "cuMemAddressReserve");
    return d;
  }();
  return api;
}

void check_driver(CUresult result, const char* what, int device = -1) {
  if (result == CUDA_SUCCESS) return;
  if (cuda::classify_vmm_error(static_cast<int>(result)) == cuda::VmmErrorKind::exhausted) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    throw std::runtime_error(oom_message(dev, std::string("Heap: ") + what));
  }
  const char* name = "unknown error";
  driver().get_error_name(result, &name);
  throw std::runtime_error(std::string("Heap: ") + what + " failed: " + name);
}

CUmemAllocationProp device_prop(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

void set_access_range(int device, std::uintptr_t address, std::size_t bytes) {
  if (bytes == 0) return;
  CUmemAccessDesc access{};
  access.location = device_prop(device).location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check_driver(driver().mem_set_access(CUdeviceptr(address), bytes, &access, 1), "access", device);
}

bool device_supports_vmm(int device) noexcept {
  try {
    const Driver& cu = driver();
    CUdevice cu_dev = 0;
    int supported = 0;
    return cu.device_get(&cu_dev, device) == CUDA_SUCCESS &&
           cu.device_get_attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) ==
               CUDA_SUCCESS &&
           supported != 0;
  } catch (...) { return false; }
}

}

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept { *this = std::move(other); }

Heap& Heap::operator=(Heap&& o) noexcept {
  if (this != &o) {
    release();
    spill_dir_ = std::move(o.spill_dir_); spill_session_ = std::move(o.spill_session_);
    borrowed_ = std::move(o.borrowed_); uploader_ = std::move(o.uploader_);
    base_ = std::exchange(o.base_, 0); reserved_ = std::exchange(o.reserved_, 0);
    mapped_ = std::exchange(o.mapped_, 0); virtual_mapped_ = std::exchange(o.virtual_mapped_, 0);
    used_ = std::exchange(o.used_, 0); granularity_ = std::exchange(o.granularity_, 0);
    tail_start_ = std::exchange(o.tail_start_, k_no_tail); host_valid_from_ = std::exchange(o.host_valid_from_, k_no_tail);
    host_reserved_ = std::exchange(o.host_reserved_, 0); host_pin_from_ = std::exchange(o.host_pin_from_, k_no_tail);
    host_pin_end_ = std::exchange(o.host_pin_end_, 0); host_pin_failed_span_ = std::exchange(o.host_pin_failed_span_, k_no_tail);
    device_ = std::exchange(o.device_, -1); chunks_ = std::move(o.chunks_);
    sizes_ = std::move(o.sizes_); fallback_buf_ = std::move(o.fallback_buf_); host_ = std::move(o.host_);
    is_parked_ = std::exchange(o.is_parked_, false); host_defer_pin_ = std::exchange(o.host_defer_pin_, false);
    is_fallback_ = std::exchange(o.is_fallback_, false);
    fallback_noted_ = std::exchange(o.fallback_noted_, false); is_wddm_ = std::exchange(o.is_wddm_, false);
    unmapped_since_grow_ = std::exchange(o.unmapped_since_grow_, false);
  }
  return *this;
}

void Heap::enter_fallback() {
  is_fallback_ = true;
  granularity_ = k_fallback_granularity_bytes;
  if (!fallback_noted_) {
    fallback_noted_ = true;
    perf::state().note("vmm_fallback", "cuda: VMM unavailable; using cudaMalloc fallback");
  }
}

void Heap::maybe_settle_wddm_regrow(std::size_t need_bytes) noexcept {
  if (!is_wddm_ || !unmapped_since_grow_ || need_bytes == 0) return;
  const auto info = cuda::try_device_vram_info(device_);
  if (!info || !needs_wddm_regrow_settle(is_wddm_, unmapped_since_grow_, info->free_bytes, need_bytes)) return;
  std::this_thread::sleep_for(std::chrono::milliseconds(k_wddm_unmap_settle_ms));
  (void)cuda::try_device_vram_info(device_);
  unmapped_since_grow_ = false;
}

Heap::VmmChunk Heap::map_chunk_with_settle(std::uintptr_t address, std::size_t size) {
  const Driver& cu = driver();
  const CUmemAllocationProp prop = device_prop(device_);
  admission::Ledger::Grant grant;
  for (int attempt = 0;; ++attempt) {
    try { grant = cuda::reserve_device_vram(device_, size); break; }
    catch (const admission::Exhausted&) {
      if (attempt > 0 || !is_wddm_ || !unmapped_since_grow_) throw std::runtime_error(oom_message(device_, "Heap: physical allocation"));
      unmapped_since_grow_ = false;
      std::this_thread::sleep_for(std::chrono::milliseconds(k_wddm_unmap_settle_ms));
    }
  }
  CUmemGenericAllocationHandle handle = 0;
  grant.back(
      [&] {
        CUresult rc = cu.mem_create(&handle, size, &prop, 0);
        if (cuda::classify_vmm_error(static_cast<int>(rc)) == cuda::VmmErrorKind::exhausted && is_wddm_ &&
            unmapped_since_grow_) {
          unmapped_since_grow_ = false;
          std::this_thread::sleep_for(std::chrono::milliseconds(k_wddm_unmap_settle_ms));
          rc = cu.mem_create(&handle, size, &prop, 0);
        }
        check_driver(rc, "physical allocation", device_);
        check_driver(cu.mem_map(CUdeviceptr(address), size, 0, handle, 0), "map", device_);
      },
      [&] {
        if (handle) (void)cu.mem_release(handle);
      });
  return {static_cast<unsigned long long>(handle), std::move(grant)};
}

void Heap::clear_allocations() noexcept {
  sizes_.clear();
  mapped_ = virtual_mapped_ = used_ = host_reserved_ = 0;
  tail_start_ = host_valid_from_ = k_no_tail;
  uploader_.reset(); borrowed_.clear(); spill_session_.reset(); host_.reset();
  unpin_shadow();
  is_parked_ = host_defer_pin_ = unmapped_since_grow_ = false;
}

void Heap::release() noexcept {
  reset_nothrow();
  if (is_fallback_) {
    fallback_buf_.release();
    is_fallback_ = false;
    fallback_noted_ = false;
  } else if (base_ != 0) {
    (void)driver().mem_address_free(CUdeviceptr(base_), reserved_);
  }
  base_ = 0; reserved_ = granularity_ = 0; device_ = -1; is_wddm_ = false;
}

void Heap::reset_nothrow() noexcept {
  if (!chunks_.empty()) {
    int prev_device = -1;
    const bool switched = (device_ >= 0 && cudaGetDevice(&prev_device) == cudaSuccess && prev_device != device_);
    if (switched) (void)cudaSetDevice(device_);
    unmap_from(0, true);
    if (switched) (void)cudaSetDevice(prev_device);
    (void)cudaGetLastError();
  }
  clear_allocations();
}

void Heap::unmap_from(std::size_t keep_chunks, bool is_nothrow, bool need_sync) {
  if (is_fallback_ || keep_chunks >= chunks_.size()) return;
  std::size_t offset = 0;
  for (std::size_t i = 0; i < keep_chunks; ++i) offset += sizes_[i];
  unmap_range(keep_chunks, offset, need_sync, is_nothrow);
  if (tail_start_ == k_no_tail) {
    sizes_.resize(keep_chunks);
    virtual_mapped_ = offset;
  }
  mapped_ = offset;
}

void Heap::unmap_range(std::size_t from_chunk, std::size_t from_offset, bool need_sync, bool is_nothrow) {
  if (is_fallback_ || from_chunk >= chunks_.size()) return;
  const Driver& cu = driver();
  std::size_t at = from_offset;
  for (std::size_t i = from_chunk; i < chunks_.size(); ++i) {
    const std::uintptr_t addr = base_ + at;
    const std::size_t sz = sizes_[i];
    const unsigned long long handle = chunks_[i].handle;
    const bool do_sync = need_sync && i == from_chunk;
    auto drop_chunk = [&, addr, sz, handle, do_sync] {
      if (do_sync) {
        const cudaError_t sync_err = cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
        if (!is_nothrow) CUDA_CHECK(sync_err);
      }
      (void)cu.mem_unmap(CUdeviceptr(addr), sz);
      (void)cu.mem_release(CUmemGenericAllocationHandle(handle));
    };
    if (is_nothrow || !chunks_[i].grant.is_backed()) chunks_[i].grant.teardown(drop_chunk);
    else chunks_[i].grant.release(drop_chunk);
    at += sz;
  }
  chunks_.resize(from_chunk);
  unmapped_since_grow_ = true;
}

void Heap::reserve(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Heap::reserve: bytes must be nonzero");
  if (base_ != 0) {
    if (used_ == 0 && chunks_.empty()) {
      int cur = -1;
      if (cudaGetDevice(&cur) != cudaSuccess) (void)cudaGetLastError();
      else if (cur != device_) release();
    }
    if (base_ != 0) {
      if (bytes <= reserved_) return;
      throw std::logic_error("Heap::reserve: already reserved with smaller VA range");
    }
  }
  int dev = -1;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!device_supports_vmm(dev)) {
    fallback_buf_.resize(bytes);
    device_ = dev;
    is_wddm_ = cuda::is_wddm_device(dev);
    base_ = reinterpret_cast<std::uintptr_t>(fallback_buf_.at(0));
    reserved_ = bytes;
    mapped_ = 0;
    enter_fallback();
    return;
  }
  const Driver& cu = driver();
  const CUmemAllocationProp prop = device_prop(dev);
  std::size_t gran = 0;
  check_driver(cu.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity", dev);
  const std::size_t res = round_up(bytes, gran);
  CUdeviceptr address = 0;
  check_driver(cu.mem_address_reserve(&address, res, gran, 0, 0), "address reserve", dev);
  device_ = dev;
  is_wddm_ = cuda::is_wddm_device(dev);
  granularity_ = gran;
  reserved_ = res;
  base_ = std::uintptr_t(address);
}

std::size_t Heap::ensure_granularity() {
  ensure_reserved();
  return granularity_;
}

void Heap::ensure_reserved() {
  if (base_ != 0) {
    if (used_ == 0 && chunks_.empty()) {
      int cur = -1;
      if (cudaGetDevice(&cur) != cudaSuccess) (void)cudaGetLastError();
      else if (cur != device_) release();
    }
    if (base_ != 0) return;
  }
  int dev = -1;
  CUDA_CHECK(cudaGetDevice(&dev));
  const cuda::DeviceVramInfo vram = cuda::device_vram_info(dev);
  if (!device_supports_vmm(dev)) {
    reserve(std::min<std::size_t>(std::max<std::size_t>(vram.free_bytes / 2, std::size_t(16) << 20), std::size_t(64) << 20));
    return;
  }
  reserve(std::max<std::size_t>(vram.total_bytes + os::host_mem_info().total_bytes, std::size_t(128) << 30));
}

void Heap::grow(std::size_t target_bytes, std::size_t chunk_bytes, bool is_elastic) {
  if (target_bytes == 0) return;
  if (is_parked_ || chunks_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap::grow while parked or partially unmapped");
  if (is_fallback_ && base_ == 0) reserve(target_bytes);
  else ensure_reserved();
  if (is_fallback_) {
    if (target_bytes > reserved_) throw std::bad_alloc();
    mapped_ = std::max(mapped_, target_bytes);
    virtual_mapped_ = mapped_;
    return;
  }
  const std::size_t aligned_target = checked::align_up(target_bytes, granularity_);
  if (aligned_target > reserved_) throw std::bad_alloc();
  if (aligned_target <= mapped_) return;
  const std::size_t remain = aligned_target - mapped_;
  maybe_settle_wddm_regrow(remain);
  const std::size_t step = choose_vmm_grow_step_bytes(remain, chunk_bytes, granularity_, is_wddm_, is_elastic);
  const std::size_t prev_chunks = chunks_.size();
  const std::size_t start_offset = mapped_;
  const std::size_t extra_chunks = checked::ceil_div(remain, step);
  chunks_.reserve(checked::add(prev_chunks, extra_chunks));
  sizes_.reserve(checked::add(prev_chunks, extra_chunks));
  bool access_granted = false;
  try {
    while (mapped_ < aligned_target) {
      const std::size_t delta = std::min(step, aligned_target - mapped_);
      chunks_.push_back(map_chunk_with_settle(checked::add(base_, mapped_), delta));
      sizes_.push_back(delta);
      mapped_ += delta;
      virtual_mapped_ = mapped_;
    }
    set_access_range(device_, checked::add(base_, start_offset), mapped_ - start_offset);
    access_granted = true;
    if (is_wddm_) gpu::sync_setup(nullptr);
    unmapped_since_grow_ = false;
  } catch (...) {
    unmap_from(prev_chunks, true, access_granted);
    throw;
  }
}

void Heap::shrink(std::size_t target_bytes) {
  if (is_fallback_ || chunks_.empty()) return;
  if (is_parked_ || chunks_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap::shrink while parked or partially unmapped");
  const std::size_t keep_bytes = std::max(target_bytes, used_);
  std::size_t keep_chunks = 0;
  std::size_t covered = 0;
  while (keep_chunks < sizes_.size() && covered < keep_bytes) {
    covered += sizes_[keep_chunks++];
  }
  unmap_from(keep_chunks, false);
}

void Heap::trim() { shrink(used_); }

void Heap::apply_pin_tail(std::size_t from_bytes, std::size_t end, std::size_t slice_bytes) {
  if (!borrowed_.empty() && borrowed_.back().offset + borrowed_.back().bytes > from_bytes) {
    unpin_shadow();
    return;
  }
  const bool ok = host_->pin(from_bytes, end - from_bytes, 0, "heap_host_pageable", slice_bytes);
  host_pin_from_ = from_bytes;
  host_pin_end_ = end;
  host_pin_failed_span_ = ok ? k_no_tail : std::min(host_pin_failed_span_, end - from_bytes);
}

void Heap::unpin_host() noexcept {
  if (uploader_) uploader_->release_staging();
  unpin_shadow();
}

void Heap::unpin_shadow() noexcept {
  if (host_) host_->unpin();
  host_pin_from_ = k_no_tail;
  host_pin_end_ = 0;
  host_pin_failed_span_ = k_no_tail;
}

void Heap::ensure_host(std::size_t bytes, std::size_t pin_from_bytes,
                       std::size_t commit_from, std::size_t commit_bytes) {
  std::unique_ptr<Pinned> replacement;
  if (!host_ || bytes > host_->size()) {
    replacement = Pinned::reserved(bytes);
    if (host_) {
      const std::size_t from = std::min(host_valid_from_, used_);
      for (const Copy& copy : sources(from, used_ - from)) {
        if (copy.file) continue;
        replacement->commit(from + copy.offset, copy.bytes);
        std::memcpy(replacement->data() + from + copy.offset, copy.host, copy.bytes);
      }
    }
  }
  (replacement ? replacement : host_)->commit(commit_from, commit_bytes);
  const bool replacing = bool(replacement);
  if (replacing) {
    unpin_shadow();
    host_.swap(replacement);
  }

  const std::size_t reserved = std::max(host_reserved_, bytes);
  const std::size_t end = std::max(used_, reserved);
  if (pin_from_bytes != k_no_tail) {
    if (pin_from_bytes >= end) {
      unpin_shadow();
    } else if (host_pin_from_ != pin_from_bytes ||
               (host_pin_end_ < end && (host_->is_pinned() || end - pin_from_bytes < host_pin_failed_span_))) {
      try {
        apply_pin_tail(pin_from_bytes, end);
      } catch (...) {
        unpin_shadow();
        if (replacing) host_.swap(replacement);
        throw;
      }
    }
  }
  host_reserved_ = reserved;
}

void Heap::reserve_host(std::size_t bytes, std::size_t pin_from_bytes) {
  host_defer_pin_ = (pin_from_bytes == k_no_tail);
  if (bytes > 0) ensure_host(bytes, pin_from_bytes);
}

void Heap::pin_host_tail(std::size_t from_bytes, std::size_t slice_bytes) {
  host_defer_pin_ = false;
  if (!host_) {
    unpin_shadow();
    return;
  }
  const std::size_t end = used_ > 0 ? used_ : host_reserved_;
  if (from_bytes >= end) {
    unpin_shadow();
    return;
  }
  const bool want_direct_slices = slice_bytes > 0 && slice_bytes < cuda::k_pin_slice_bytes &&
                                  slice_bytes < (end - from_bytes);
  if (host_->is_pinned() && host_pin_from_ == from_bytes && host_pin_end_ >= end &&
      host_pin_end_ - end <= granularity_ && (!want_direct_slices || !host_->pinned_slices().empty())) {
    return;
  }
  host_pin_failed_span_ = k_no_tail;
  apply_pin_tail(from_bytes, end, slice_bytes);
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align, bool commit, const char* op) {
  if (bytes == 0) throw std::invalid_argument(std::string("Heap::") + op + ": allocation must be nonzero");
  if (!is_pow2(align)) throw std::invalid_argument(std::string("Heap::") + op + ": alignment must be a power of two");
  if (is_parked_ || chunks_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error(std::string("Heap::") + op + " while parked or partially unmapped");
  ensure_reserved();

  const std::size_t offset = round_up(base_ + used_, align) - base_;
  if (bytes > reserved_ || offset > reserved_ - bytes) throw std::bad_alloc();
  const std::size_t end = offset + bytes;
  if (commit) grow(end);
  used_ = end;
  host_valid_from_ = k_no_tail;
  return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align) { return bump_alloc(bytes, align, true, "alloc"); }

void* Heap::reserve_slice(std::size_t bytes, std::size_t align) {
  return bump_alloc(bytes, align, false, "reserve_slice");
}

void* Heap::alloc_unmapped(std::size_t bytes, std::size_t align, std::shared_ptr<const os::MappedFile> file,
                           std::size_t file_offset, bool defer_host_commit) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (!is_pow2(align)) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (file && (file_offset > file->size() || bytes > file->size() - file_offset))
    throw std::out_of_range("Heap: borrowed span exceeds its file mapping");
  if (is_parked_) throw std::logic_error("Heap: alloc_unmapped while parked");
  ensure_reserved();
  const bool starting_tail = (tail_start_ == k_no_tail);
  if (starting_tail && chunks_.size() < sizes_.size())
    throw std::logic_error("Heap: alloc_unmapped on partially unmapped heap");
  const std::size_t cur_used = starting_tail ? mapped_ : used_;
  const std::size_t pad = (align - ((base_ + cur_used) & (align - 1))) & (align - 1);
  if (pad > reserved_ - cur_used || bytes > reserved_ - cur_used - pad) throw std::bad_alloc();
  const std::size_t offset = cur_used + pad, end = offset + bytes;

  std::unique_ptr<PinnedUploader> first_uploader;
  if (end > virtual_mapped_) reserve_one(sizes_);
  if (file) {
    reserve_one(borrowed_);
    if (!uploader_) first_uploader = std::make_unique<PinnedUploader>("heap_borrowed");
  }
  const bool defer_commit = (file != nullptr) || defer_host_commit;
  const std::size_t pin_from = (defer_commit || host_defer_pin_) ? k_no_tail : (starting_tail ? mapped_ : tail_start_);
  ensure_host(end, pin_from, cur_used, defer_commit ? pad : (end - cur_used));

  if (file) {
    if (first_uploader) uploader_ = std::move(first_uploader);
    unpin_shadow();
    host_->decommit(offset, bytes);
    insert_borrowed(offset, bytes, std::move(file), file_offset);
  }
  if (starting_tail) {
    tail_start_ = mapped_;
    host_valid_from_ = std::min(host_valid_from_, tail_start_);
  }
  if (end > virtual_mapped_) {
    const std::size_t size = round_up(end - virtual_mapped_, granularity_);
    sizes_.push_back(size);
    virtual_mapped_ += size;
  }
  used_ = end;
  return reinterpret_cast<void*>(base_ + offset);
}

void Heap::align_granularity() {
  if (is_parked_) throw std::logic_error("Heap: align_granularity while parked");
  if (chunks_.size() < sizes_.size() && tail_start_ == k_no_tail)
    throw std::logic_error("Heap: align_granularity while partially unmapped");
  if (used_ == 0) return;

  if (tail_start_ != k_no_tail && virtual_mapped_ > used_) {
    ensure_host(virtual_mapped_, k_no_tail);
    host_->commit(used_, virtual_mapped_ - used_);
  }
  used_ = virtual_mapped_;
  if (tail_start_ == k_no_tail) host_valid_from_ = k_no_tail;
}

void Heap::reset() {
  int cur_device = -1;
  const bool has_cur = (cudaGetDevice(&cur_device) == cudaSuccess);
  if (!has_cur) (void)cudaGetLastError();
  if (base_ != 0 && has_cur && cur_device != device_) {
    release();
    return;
  }
  if (!chunks_.empty()) unmap_range(0, 0, true, false);
  clear_allocations();
}

SpillSession& Heap::ensure_spill_session(std::size_t min_free_bytes) {
  if (!spill_session_) spill_session_ = SpillSession::open(spill_dir_, min_free_bytes);
  return *spill_session_;
}

void Heap::insert_borrowed(std::size_t offset, std::size_t bytes, std::shared_ptr<const os::MappedFile> file,
                           std::size_t file_offset, bool is_spill) {
  const auto it = std::lower_bound(borrowed_.begin(), borrowed_.end(), offset,
                                   [](const Borrowed& span, std::size_t off) { return span.offset < off; });
  if (it != borrowed_.begin()) {
    const Borrowed& prev = *std::prev(it);
    if (prev.offset + prev.bytes > offset)
      throw std::logic_error("Heap::borrow_range: overlapping borrowed span");
  }
  if (it != borrowed_.end() && offset + bytes > it->offset)
    throw std::logic_error("Heap::borrow_range: overlapping borrowed span");

  const std::ptrdiff_t pos = it - borrowed_.begin();
  if (pos > 0) {
    Borrowed& prev = borrowed_[static_cast<std::size_t>(pos - 1)];
    if (prev.is_spill == is_spill && prev.file.get() == file.get() && prev.offset + prev.bytes == offset &&
        prev.file_offset + prev.bytes == file_offset) {
      prev.bytes += bytes;
      if (static_cast<std::size_t>(pos) < borrowed_.size()) {
        const Borrowed& next = borrowed_[static_cast<std::size_t>(pos)];
        if (next.is_spill == prev.is_spill && next.file.get() == prev.file.get() &&
            prev.offset + prev.bytes == next.offset && prev.file_offset + prev.bytes == next.file_offset) {
          prev.bytes += next.bytes;
          borrowed_.erase(borrowed_.begin() + pos);
        }
      }
      return;
    }
  }
  if (static_cast<std::size_t>(pos) < borrowed_.size()) {
    Borrowed& next = borrowed_[static_cast<std::size_t>(pos)];
    if (next.is_spill == is_spill && next.file.get() == file.get() && offset + bytes == next.offset &&
        file_offset + bytes == next.file_offset) {
      next.offset = offset;
      next.file_offset = file_offset;
      next.bytes += bytes;
      return;
    }
  }
  borrowed_.reserve(borrowed_.size() + 1);
  borrowed_.insert(borrowed_.begin() + pos, {offset, bytes, std::move(file), file_offset, is_spill});
}

void Heap::borrow_range(std::size_t offset, std::size_t bytes, std::shared_ptr<const os::MappedFile> file,
                        std::size_t file_offset) {
  if (bytes == 0) throw std::invalid_argument("Heap::borrow_range: bytes must be nonzero");
  if (!file) throw std::invalid_argument("Heap::borrow_range: null file");
  const std::size_t limit = used_ > 0 ? used_ : host_reserved_;
  if (offset > limit || bytes > limit - offset)
    throw std::out_of_range("Heap::borrow_range: range exceeds heap");
  if (file_offset > file->size() || bytes > file->size() - file_offset)
    throw std::out_of_range("Heap::borrow_range: file range past EOF");
  std::unique_ptr<PinnedUploader> first_uploader;
  if (!uploader_) first_uploader = std::make_unique<PinnedUploader>("heap_borrow");
  insert_borrowed(offset, bytes, std::move(file), file_offset);
  if (first_uploader) uploader_ = std::move(first_uploader);
  unpin_shadow();
  if (host_) host_->decommit(offset, bytes);
}

void Heap::spill_device_range(std::size_t offset, std::size_t bytes, const void* src_dev, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!src_dev) throw std::invalid_argument("Heap::spill_device_range: null device pointer");
  const std::size_t limit = used_ > 0 ? used_ : host_reserved_;
  if (offset > limit || bytes > limit - offset)
    throw std::out_of_range("Heap::spill_device_range: range exceeds heap");
  std::vector<std::pair<std::size_t, std::size_t>> unborrowed;
  std::size_t unborrowed_bytes = 0;
  const std::size_t end = offset + bytes;
  std::size_t cursor = offset;
  for (const Borrowed& span : borrowed_) {
    if (span.offset >= end) break;
    const std::size_t from = std::max(cursor, span.offset);
    const std::size_t to = std::min(end, span.offset + span.bytes);
    if (from >= to) continue;
    if (cursor < from) {
      unborrowed.push_back({cursor - offset, from - cursor});
      unborrowed_bytes += from - cursor;
    }
    cursor = to;
  }
  if (cursor < end) {
    unborrowed.push_back({cursor - offset, end - cursor});
    unborrowed_bytes += end - cursor;
  }
  if (unborrowed_bytes == 0) {
    if (host_) host_->decommit(offset, bytes);
    return;
  }
  SpillSession& session = ensure_spill_session(unborrowed_bytes);
  ensure_host(limit, k_no_tail);
  if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("heap_spill");
  const auto* base_dev = static_cast<const std::byte*>(src_dev);
  struct StagedSpan {
    std::size_t abs_off;
    SpillRange range;
  };
  std::vector<StagedSpan> staged;
  staged.reserve(unborrowed.size());
  for (const auto& [rel_off, span_bytes] : unborrowed) {
    SpillRange spilled = write_device(session, base_dev + rel_off, span_bytes, stream, *uploader_);
    staged.push_back({offset + rel_off, std::move(spilled)});
  }
  borrowed_.reserve(borrowed_.size() + staged.size());
  for (StagedSpan& s : staged) {
    insert_borrowed(s.abs_off, s.range.bytes, std::move(s.range.file), s.range.file_offset, true);
  }
  if (!staged.empty()) unpin_shadow();
  if (host_) host_->decommit(offset, bytes);
}

std::size_t Heap::borrowed_bytes() const noexcept {
  std::size_t bytes = 0;
  for (const Borrowed& span : borrowed_) bytes += span.bytes;
  return bytes;
}

std::size_t Heap::spill_bytes() const noexcept {
  std::size_t bytes = 0;
  for (const Borrowed& span : borrowed_)
    if (span.is_spill) bytes += span.bytes;
  return bytes;
}

std::size_t Heap::host_shadow_bytes() const noexcept {
  if (!host_ || host_valid_from_ >= used_) return 0;
  const std::size_t span_bytes = used_ - host_valid_from_;
  std::size_t borrowed_overlap = 0;
  for (const Borrowed& span : borrowed_) {
    if (span.offset >= used_) break;
    const std::size_t lo = std::max(host_valid_from_, span.offset);
    const std::size_t hi = std::min(used_, span.offset + span.bytes);
    if (hi > lo) borrowed_overlap += (hi - lo);
  }
  return span_bytes > borrowed_overlap ? (span_bytes - borrowed_overlap) : 0;
}

std::vector<Copy> Heap::sources(std::size_t offset, std::size_t bytes) const {
  std::vector<Copy> copies;
  const std::size_t end = offset + bytes;
  std::size_t cursor = offset;
  for (const Borrowed& span : borrowed_) {
    if (span.offset >= end) break;
    const std::size_t from = std::max(cursor, span.offset);
    const std::size_t to = std::min(end, span.offset + span.bytes);
    if (from >= to) continue;
    if (cursor < from) host_->append_copies(cursor, cursor - offset, from - cursor, copies);
    copies.push_back({span.file->data() + span.file_offset + (from - span.offset), from - offset, to - from,
                      span.file.get()});
    cursor = to;
  }
  if (cursor < end) host_->append_copies(cursor, cursor - offset, end - cursor, copies);
  return copies;
}

std::vector<Copy> Heap::host_copies(std::size_t offset, std::size_t bytes) const {
  if (!host_ || offset > used_ || bytes > used_ - offset || offset < host_valid_from_)
    throw std::logic_error("Heap: host_copies requires a valid host range");
  return sources(offset, bytes);
}

std::byte* Heap::host_mut_at(std::size_t offset, std::size_t commit_bytes) {
  if (!host_ || offset > host_->size() || offset < tail_start_)
    throw std::logic_error("Heap: host_mut_at requires an offset inside the unmapped host tail");
  for (const Borrowed& span : borrowed_) {
    if (span.offset > offset) break;
    if (offset - span.offset < span.bytes) throw std::logic_error("Heap: borrowed bytes are read-only");
  }
  if (commit_bytes > 0) host_->commit(offset, commit_bytes);
  return host_->data() + offset;
}

void Heap::set_resident(std::size_t keep_bytes, cudaStream_t stream, HostPin pin) {
  if (used_ == 0 || is_fallback_) {
    is_parked_ = false;
    return;
  }
  if (keep_bytes == 0 && os::is_wsl() && !os::supports_vmm_ram_parking()) {
    perf::state().note("vmm_ram_park_disabled_wsl2", "WSL2 /dev/dxg disables VMM RAM parking");
    return;
  }
  const std::size_t target = std::min(used_, keep_bytes);
  std::size_t keep_chunks = 0, target_mapped = 0;
  while (keep_chunks < sizes_.size() && target_mapped < target) target_mapped += sizes_[keep_chunks++];
  const std::size_t cur = chunks_.size();
  if (cur == keep_chunks) {
    if (pin == HostPin::unpinned && host_ && host_->is_pinned()) {
      gpu::sync_setup(stream);
      unpin_shadow();
    }
  } else if (keep_chunks < cur) {
    const std::size_t snap_end = std::min({mapped_, used_, host_valid_from_});
    if (target_mapped < snap_end) {
      if (cur < sizes_.size() && host_valid_from_ > mapped_)
        throw std::logic_error("Heap: cannot snapshot partially unmapped heap");
      if (host_ != nullptr && host_->is_pinned()) gpu::sync_setup(stream);
      ensure_host(used_, k_no_tail);
      const std::size_t snap_bytes = snap_end - target_mapped;
      const std::size_t ram_floor = cuda::refresh_host_memory();
      const bool spill_to_nvme =
          os::prefers_nvme_spill(snap_bytes) ||
          admission::available_ram_above_floor(&cuda::memory_ledger(), os::host_mem_info(), ram_floor) < snap_bytes;
      if (spill_to_nvme) {
        spill_device_range(target_mapped, snap_bytes, reinterpret_cast<const void*>(base_ + target_mapped), stream);
      } else {
        const std::vector<Copy> copies = sources(target_mapped, snap_bytes);
        bool need_bounce = false;
        if (!host_->is_pinned()) {
          for (const Copy& copy : copies) {
            if (!copy.file && copy.bytes >= k_bounce_min_bytes) {
              need_bounce = true;
              break;
            }
          }
        }
        PinnedUploader* d2h_up = uploader_.get();
        std::unique_ptr<PinnedUploader> temp_up;
        if (need_bounce && !d2h_up) {
          temp_up = std::make_unique<PinnedUploader>("heap_evict", PinnedUploader::k_default_slot_bytes);
          d2h_up = temp_up.get();
        }
        for (const Copy& copy : copies) {
          if (copy.file) continue;
          const std::size_t abs_off = target_mapped + copy.offset;
          host_->commit(abs_off, copy.bytes);
          if (d2h_up && !host_->is_pinned() && copy.bytes >= k_bounce_min_bytes) {
            d2h_up->download(host_->data() + abs_off, reinterpret_cast<const void*>(base_ + abs_off), copy.bytes, stream);
          } else {
            CUDA_CHECK(cudaMemcpyAsync(host_->data() + abs_off, reinterpret_cast<const void*>(base_ + abs_off),
                                       copy.bytes, cudaMemcpyDeviceToHost, stream));
          }
        }
      }
    }

    gpu::sync_setup(stream);
    host_valid_from_ = std::min(host_valid_from_, target_mapped);
    unmap_range(keep_chunks, target_mapped);
    mapped_ = target_mapped;
    if (pin == HostPin::tail) pin_host_tail(mapped_);
    else unpin_shadow();
  } else {
    const std::size_t old_mapped = mapped_;
    if (!host_ || old_mapped < host_valid_from_)
      throw std::logic_error("Heap: cannot restore without a valid host snapshot");
    const std::size_t copy_end = std::min(target_mapped, used_);
    const std::size_t copy_bytes = copy_end - old_mapped;
    const bool need_unpin =
        host_->is_pinned() && (target_mapped >= used_ || pin == HostPin::unpinned || host_pin_from_ < target_mapped);
    std::size_t at = old_mapped;
    try {
      maybe_settle_wddm_regrow(target_mapped - old_mapped);
      chunks_.reserve(keep_chunks);
      for (std::size_t i = cur; i < keep_chunks; ++i) {
        chunks_.push_back(map_chunk_with_settle(checked::add(base_, at), sizes_[i]));
        at += sizes_[i];
      }
      set_access_range(device_, checked::add(base_, old_mapped), at - old_mapped);
      if (is_wddm_) gpu::sync_setup(nullptr);
      unmapped_since_grow_ = false;
      if (copy_bytes > 0) {
        if (uploader_) {
          for (const Copy& copy : sources(old_mapped, copy_bytes))
            uploader_->upload_streamed(reinterpret_cast<void*>(base_ + old_mapped + copy.offset), copy, stream);
        } else if (!host_->is_pinned() && copy_bytes >= k_bounce_min_bytes) {
          PinnedUploader uploader("heap_restore", PinnedUploader::k_default_slot_bytes);
          uploader.upload(reinterpret_cast<void*>(base_ + old_mapped), host_->data() + old_mapped, copy_bytes, stream);
          uploader.drain();
        } else {
          for (const Copy& copy : sources(old_mapped, copy_bytes)) {
            if (copy.bytes == 0) continue;
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + old_mapped + copy.offset), copy.host, copy.bytes,
                                       cudaMemcpyHostToDevice, stream));
          }
        }
      }
      if (need_unpin || copy_bytes > 0) gpu::sync_setup(stream);
    } catch (...) {
      gpu::drain_stream(stream);
      unmap_range(cur, old_mapped);
      if (uploader_) uploader_->release_staging();
      throw;
    }
    mapped_ = at;
    if (need_unpin) unpin_shadow();
    if (copy_bytes > 0) {
      host_->decommit(0, mapped_ >= used_ ? host_->size() : copy_end);
      host_valid_from_ = (mapped_ < used_) ? mapped_ : k_no_tail;
      tail_start_ = (mapped_ < used_) ? mapped_ : k_no_tail;
    }
    if (mapped_ >= used_ || pin == HostPin::unpinned) {
      unpin_shadow();
    } else {
      pin_host_tail(mapped_);
    }
  }
  is_parked_ = (mapped_ == 0 && used_ > 0);
  if (uploader_ && (is_parked_ || mapped_ >= used_ || pin == HostPin::unpinned)) uploader_->release_staging();
}

void Heap::park(cudaStream_t stream, HostPin pin) { set_resident(0, stream, pin); }

void Heap::restore(cudaStream_t stream) { set_resident(used_, stream); }

}
