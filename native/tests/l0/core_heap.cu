#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "core/arena.h"
#include <cuda_runtime.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/gpu_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "gpu/profile.h"

namespace {

using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t k_integrated_dirty_max_bytes = std::size_t(2) << 30;

std::size_t free_bytes() {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

bool is_integrated() {
  int device = 0, integrated = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device));
  return integrated != 0;
}

struct Buffer {
  std::uint32_t* pointer;
  std::size_t words;
  std::uint32_t seed;
};

__global__ void fill_kernel(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < words) out[i] = std::uint32_t(i) * 2654435761u + seed;
}

void fill(cudaStream_t stream, const Buffer& buffer) {
  fill_kernel<<<unsigned((buffer.words + 255) / 256), 256, 0, stream>>>(buffer.pointer, buffer.words, buffer.seed);
  CUDA_CHECK(cudaGetLastError());
}

void require_pattern(const Buffer& buffer, const std::string& when) {
  std::vector<std::uint32_t> host(buffer.words);
  CUDA_CHECK(cudaMemcpy(host.data(), buffer.pointer, buffer.words * 4, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < buffer.words; ++i)
    if (host[i] != std::uint32_t(i) * 2654435761u + buffer.seed) throw std::runtime_error("pattern changed " + when + " at word " + std::to_string(i));
}

void dirty_free_pages() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (tela::gpu::read(dev).is_wddm) return;
  void* memory = nullptr;
  const std::size_t free = free_bytes();
  const std::size_t avail = free > 256 * MiB ? free - 256 * MiB : 0;
  const std::size_t bytes = is_integrated() ? std::min(avail, k_integrated_dirty_max_bytes) : avail;
  if (bytes == 0) return;
  CUDA_CHECK(cudaMalloc(&memory, bytes));
  CUDA_CHECK(cudaMemset(memory, 0xFF, bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(memory));
}

void test_random_allocations(std::mt19937& random) {
  tela::Heap heap;
  const std::size_t aligns[] = {1, 16, 256, 4096, 2 * MiB};
  std::vector<std::pair<std::uintptr_t, std::size_t>> ranges;
  for (int i = 0; i < 200; ++i) {
    const std::size_t bytes = std::uniform_int_distribution<std::size_t>(1, 5 * MiB)(random);
    const std::size_t align = aligns[std::uniform_int_distribution<int>(0, 4)(random)];
    const std::uintptr_t address = std::uintptr_t(heap.alloc(bytes, align));
    require(address % align == 0, "allocation " + std::to_string(i) + " not aligned");
    ranges.push_back({address, bytes});
    require(heap.mapped() >= heap.used() && heap.mapped() - heap.used() < 2 * MiB, "mapped - used is 2 MiB or more after allocation " + std::to_string(i));
  }
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) require(ranges[i - 1].first + ranges[i - 1].second <= ranges[i].first, "two allocations overlap");
}

void test_park_restore_reset(std::mt19937& random) {
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  std::vector<Buffer> buffers;
  auto add_buffers = [&](int count) {
    for (int i = 0; i < count; ++i) {
      const std::size_t words = std::uniform_int_distribution<std::size_t>(1, 40 * MiB / 4)(random);
      buffers.push_back({static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())});
      fill(stream, buffers.back());
    }
  };
  const bool wsl = tela::os::is_wsl();
  const bool counts_pages = !is_integrated() && !wsl;
  const std::size_t free_before = free_bytes();
  add_buffers(40);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t used = heap.used(), mapped = heap.mapped(), free_held = free_bytes();
  if (counts_pages) require(free_before - free_held >= mapped, "the heap's pages are not taken from the card");

  heap.park(stream);
  if (!wsl) {
    require(heap.is_parked() && heap.used() == used, "park changed used() or did not set is_parked()");
    const std::size_t free_parked = free_bytes();
    if (counts_pages)
      require(free_parked - free_held >= mapped - 64 * MiB, "park did not free the pages: only " + std::to_string((free_parked - free_held) / MiB) + " MiB came back of " + std::to_string(mapped / MiB));
  } else {
    require(!heap.is_parked() && heap.used() == used, "WSL2 disables VMM RAM parking");
  }
  dirty_free_pages();
  heap.restore(stream);
  require(!heap.is_parked() && heap.used() == used, "restore changed used() or left is_parked()");
  if (counts_pages) require(free_held - free_bytes() <= 64 * MiB, "restore did not take the pages back");
  for (std::size_t i = 0; i < buffers.size(); ++i) require_pattern(buffers[i], "after restore, buffer " + std::to_string(i));

  add_buffers(10);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  heap.park(stream);
  dirty_free_pages();
  heap.restore(stream);
  for (std::size_t i = 0; i < buffers.size(); ++i) require_pattern(buffers[i], "after park, restore of the grown heap, buffer " + std::to_string(i));

  heap.reset();
  require(heap.used() == 0 && heap.mapped() == 0 && !heap.is_parked(), "reset left bytes behind");
  require(free_bytes() >= free_before - 64 * MiB, "reset did not free the pages");
  buffers.clear();
  add_buffers(5);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (const Buffer& buffer : buffers) require_pattern(buffer, "after reset and a new allocation");

  heap.park(stream);
  heap.reset();
  require(heap.used() == 0 && !heap.is_parked(), "reset while parked left the heap parked");
  Buffer again{static_cast<std::uint32_t*>(heap.alloc(1 * MiB)), 1 * MiB / 4, 7};
  fill(stream, again);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require_pattern(again, "after reset while parked");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_partial_residency(std::mt19937& random) {
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  constexpr int k_blocks = 6;
  std::vector<Buffer> blocks;
  std::vector<std::size_t> offsets(k_blocks), sizes(k_blocks);
  for (int i = 0; i < k_blocks; ++i) {
    heap.align_granularity();
    offsets[i] = heap.used();
    const std::size_t words = (3 * MiB + std::size_t(i) * 512 * 1024) / 4;
    blocks.push_back({static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())});
    fill(stream, blocks.back());
    sizes[i] = heap.used() - offsets[i];
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t full_mapped = heap.mapped();

  heap.set_resident(offsets[3], stream);
  require(!heap.is_parked() && heap.mapped() == offsets[3], "set_resident(offsets[3]) mapped wrong byte count");
  for (int i = 0; i < 3; ++i) require_pattern(blocks[i], "after shrink to 3 blocks, block " + std::to_string(i));
  for (int i = 3; i < k_blocks; ++i) {
    const auto copies = heap.host_copies(offsets[i], blocks[i].words * 4);
    require(copies.size() == 1 && !copies[0].file, "single contiguous host copy for evicted block " + std::to_string(i));
    const auto* host_words = reinterpret_cast<const std::uint32_t*>(copies[0].host);
    for (std::size_t w = 0; w < blocks[i].words; ++w)
      if (host_words[w] != std::uint32_t(w) * 2654435761u + blocks[i].seed)
        throw std::runtime_error("host_copies mismatch for evicted block " + std::to_string(i) + " word " + std::to_string(w));
  }

  heap.park(stream);
  if (!tela::os::is_wsl()) require(heap.is_parked() && heap.mapped() == 0, "park from partial residency failed");
  dirty_free_pages();
  heap.set_resident(offsets[5], stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && heap.mapped() == offsets[5], "partial restore to 5 blocks mapped wrong byte count");
  for (int i = 0; i < 5; ++i) require_pattern(blocks[i], "after partial restore to 5 blocks, block " + std::to_string(i));

  heap.restore(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && heap.mapped() == full_mapped, "full restore from 5 blocks failed");
  for (int i = 0; i < k_blocks; ++i) require_pattern(blocks[i], "after full restore, block " + std::to_string(i));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

using check::EnvGuard;

bool has_perf_note(const char* key, const char* reason = nullptr) {
  const tela::perf::Snapshot snap = tela::perf::state().snapshot();
  if (snap.note_count(key) == 0) return false;
  return !reason || snap.note_reason(key) == reason;
}

void test_pageable_host_fallback(std::mt19937& random) {
  EnvGuard pin_limit_guard("TELA_HOST_PIN_LIMIT_MB");
  EnvGuard ram_guard("TELA_RAM_BUDGET");
  tela::os::unset_env("TELA_RAM_BUDGET");
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");

  tela::perf::state().reset();
  tela::Pinned buf(4 * MiB);
  require(buf.data() != nullptr && !buf.is_pinned(), "TELA_HOST_PIN_LIMIT_MB=0 must fall back to pageable host memory");
  require(has_perf_note("host_pin_pageable", "cudaHostRegister_fallback"),
          "TELA_HOST_PIN_LIMIT_MB=0 must record cudaHostRegister_fallback note");

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  constexpr std::size_t words = 2 * MiB / 4;
  Buffer resident{static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())};
  fill(stream, resident);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  heap.align_granularity();
  const std::size_t tail_off = heap.used();
  (void)heap.alloc_unmapped(words * 4);
  auto* tail_words = reinterpret_cast<std::uint32_t*>(heap.host_mut_at(tail_off));
  const std::uint32_t tail_seed = std::uint32_t(random());
  for (std::size_t i = 0; i < words; ++i) tail_words[i] = std::uint32_t(i) * 2654435761u + tail_seed;

  heap.park(stream);
  if (!tela::os::is_wsl()) require(heap.is_parked(), "pageable heap park failed");
  dirty_free_pages();
  heap.restore(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked(), "pageable heap restore failed");
  require_pattern(resident, "after pageable park/restore resident");
  require_pattern(Buffer{reinterpret_cast<std::uint32_t*>(heap.base_address() + tail_off), words, tail_seed},
                  "after pageable park/restore unmapped tail");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_host_pin_budgets() {
  EnvGuard pin_limit_guard("TELA_HOST_PIN_LIMIT_MB");
  EnvGuard ram_guard("TELA_RAM_BUDGET");
  tela::os::unset_env("TELA_HOST_PIN_LIMIT_MB");

  {
    tela::perf::state().reset();
    const std::size_t priv_mb = (tela::os::process_private_rss_bytes() + MiB - 1) / MiB;
    const std::size_t target_mb = std::max<std::size_t>(10, ((priv_mb + 8) * 4 + 2) / 3);
    tela::os::set_env("TELA_RAM_BUDGET", (std::to_string(target_mb) + "mb").c_str());
    tela::Heap heap;
    heap.reserve_host(12 * MiB, 8 * MiB);
    require(heap.has_host() && heap.host_is_pinned() && heap.host_pinned_offset() == 8 * MiB &&
                heap.host_pinned_bytes() == 4 * MiB,
            "reserve_host tail pin must succeed when only tail fits host RAM budget");
    require(!has_perf_note("heap_host_pageable"), "tail pin within host RAM budget must emit zero pageable notes");
  }

  {
    tela::perf::state().reset();
    tela::os::set_env("TELA_RAM_BUDGET", "4mb");
    tela::Pinned buf(6 * MiB, 0);
    require(buf.data() != nullptr && !buf.is_pinned(), "Pinned over host RAM budget must fall back to pageable");
    require(has_perf_note("host_pin_pageable", "low_host_ram"), "Pinned over host RAM budget must note low_host_ram");

    tela::perf::state().reset();
    tela::Pinned buf_hr(4 * MiB, 2 * MiB);
    require(buf_hr.data() != nullptr && !buf_hr.is_pinned(), "Pinned headroom over host RAM budget must fall back");
    require(has_perf_note("host_pin_pageable", "low_host_ram"), "Pinned headroom over host RAM must note low_host_ram");
  }

  {
    tela::perf::state().reset();
    tela::os::unset_env("TELA_RAM_BUDGET");
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
    tela::Pinned buf(4 * MiB);
    require(buf.data() != nullptr && !buf.is_pinned(), "Pinned over pin limit must fall back to pageable");
    require(has_perf_note("host_pin_pageable", "cudaHostRegister_fallback"),
            "Pinned over pin limit must note cudaHostRegister_fallback");
  }
}


void test_tail_pinning_pr25(std::mt19937& random) {
  tela::perf::state().reset();
  {
    auto p = tela::Pinned::unpinned(6 * MiB);
    require(!p->is_pinned() && p->pinned_bytes() == 0, "Pinned::unpinned must start unpinned");
    require(p->pin(2 * MiB + 123, 2 * MiB + 456), "Pinned::pin unaligned subrange");
    require(p->is_pinned() && p->pinned_offset() == 2 * MiB && p->pinned_bytes() >= 2 * MiB + 456 &&
                p->pinned_bytes() < p->size(),
            "Pinned::pin page-aligns down and up without pinning whole buffer");
    p->unpin();
    require(!p->is_pinned() && p->pinned_bytes() == 0, "Pinned::unpin clears pinned state");
  }

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  {
    tela::Heap heap;
    constexpr int k_blocks = 6;
    constexpr std::size_t k_blk_bytes = 2 * MiB;
    std::vector<std::size_t> offsets(k_blocks);
    for (int i = 0; i < 3; ++i) {
      heap.align_granularity();
      offsets[i] = heap.used();
      Buffer b{static_cast<std::uint32_t*>(heap.alloc(k_blk_bytes)), k_blk_bytes / 4, std::uint32_t(random())};
      fill(stream, b);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    heap.align_granularity();
    const std::size_t tail_off = heap.used();
    const std::size_t total_est = tail_off + 3 * k_blk_bytes;
    heap.reserve_host(total_est, tail_off);
    require(heap.has_host() && heap.host_is_pinned() && heap.host_pinned_offset() == tail_off &&
                heap.host_pinned_bytes() == total_est - tail_off,
            "reserve_host pins only the unmapped tail");

    for (int i = 3; i < k_blocks; ++i) {
      heap.align_granularity();
      offsets[i] = heap.used();
      (void)heap.alloc_unmapped(k_blk_bytes);
      auto* dst = reinterpret_cast<std::uint32_t*>(heap.host_mut_at(offsets[i]));
      for (std::size_t w = 0; w < k_blk_bytes / 4; ++w) dst[w] = std::uint32_t(w) + std::uint32_t(i);
    }
    const std::size_t used = heap.used();
    require(heap.host_is_pinned() && heap.host_pinned_offset() == tail_off &&
                heap.host_pinned_bytes() == used - tail_off && heap.host_pinned_bytes() < used,
            "alloc_unmapped keeps tail-only pin");

    const std::size_t bytes_at_3 = heap.host_pinned_bytes();
    heap.pin_host_tail(offsets[4]);
    require(heap.host_is_pinned() && heap.host_pinned_offset() == offsets[4] &&
                heap.host_pinned_bytes() < bytes_at_3,
            "pin_host_tail shrink reduces pinned bytes");

    const std::size_t bytes_at_4 = heap.host_pinned_bytes();
    heap.pin_host_tail(offsets[2]);
    require(heap.host_is_pinned() && heap.host_pinned_offset() == offsets[2] &&
                heap.host_pinned_bytes() > bytes_at_4,
            "pin_host_tail expand increases pinned bytes");

    heap.pin_host_tail(used);
    require(!heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
            "pin_host_tail(used) unpins full-resident heap");

    heap.reset();
    require(!heap.has_host() && !heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
            "Heap::reset releases host shadow");
  }

  {
    tela::Heap heap;
    constexpr int k_blocks = 6;
    constexpr std::size_t k_blk_bytes = 2 * MiB;
    std::vector<Buffer> blocks;
    std::vector<std::size_t> offsets(k_blocks);
    for (int i = 0; i < k_blocks; ++i) {
      heap.align_granularity();
      offsets[i] = heap.used();
      blocks.push_back({static_cast<std::uint32_t*>(heap.alloc(k_blk_bytes)), k_blk_bytes / 4, std::uint32_t(random())});
      fill(stream, blocks.back());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::size_t used = heap.used();
    require(!heap.has_host(), "full-resident load allocates no host shadow");

    heap.set_resident(offsets[3], stream);
    require(heap.host_is_pinned() && heap.host_pinned_offset() == offsets[3] &&
                heap.host_pinned_bytes() == used - offsets[3],
            "load-resident to runtime-stream pins only evicted tail");

    heap.park(stream);
    if (!tela::os::is_wsl())
      require(heap.is_parked() && heap.host_is_pinned() && heap.host_pinned_offset() == 0 &&
                  heap.host_pinned_bytes() == used,
              "park pins full host shadow for fast restore");
    dirty_free_pages();

    heap.restore(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(!heap.is_parked() && !heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
            "restore unpins host shadow after full H2D restore");
    for (int i = 0; i < k_blocks; ++i) require_pattern(blocks[i], "after tail-pin park/restore block " + std::to_string(i));
  }

  {
    require(tela::perf::state().snapshot().notes.empty(), "happy-path tail pinning must emit zero perf:warn notes");
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

std::size_t perf_note_count(const char* key) {
  return tela::perf::state().snapshot().note_count(key);
}

void test_tail_pin_idempotency_granularity(std::mt19937& random) {
  tela::perf::state().reset();
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  constexpr std::size_t k_blk = 3 * MiB;
  for (int i = 0; i < 2; ++i) {
    heap.align_granularity();
    Buffer b{static_cast<std::uint32_t*>(heap.alloc(k_blk)), k_blk / 4, std::uint32_t(random())};
    fill(stream, b);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  heap.align_granularity();
  const std::size_t tail_off = heap.used();
  const std::size_t gran = heap.granularity();
  const std::size_t total_est = tail_off + 2 * gran;
  heap.reserve_host(total_est, tail_off);
  require(heap.host_is_pinned() && heap.host_pinned_offset() == tail_off &&
              heap.host_pinned_bytes() == total_est - tail_off,
          "initial tail pin covers estimated logical tail");

  (void)heap.alloc_unmapped(gran + gran / 2);
  const std::size_t pinned_before = heap.host_pinned_bytes();
  heap.pin_host_tail(tail_off);
  require(heap.host_is_pinned() && heap.host_pinned_offset() == tail_off && heap.host_pinned_bytes() == pinned_before,
          "pin_host_tail within granularity slack must be an idempotent no-op");
  require(perf_note_count("heap_host_pageable") == 0, "idempotent tail pin emits zero notes");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_failed_pin_retry_latch() {
  EnvGuard pin_limit_guard("TELA_HOST_PIN_LIMIT_MB");
  EnvGuard ram_guard("TELA_RAM_BUDGET");
  tela::os::unset_env("TELA_RAM_BUDGET");
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
  tela::perf::state().reset();

  tela::Heap heap;
  (void)heap.alloc(2 * MiB);
  heap.align_granularity();
  const std::size_t tail_off = heap.used();
  heap.reserve_host(tail_off + 50 * 256 * 1024, tail_off);
  for (int i = 0; i < 50; ++i) (void)heap.alloc_unmapped(256 * 1024);
  require(!heap.host_is_pinned(), "TELA_HOST_PIN_LIMIT_MB=0 keeps host tail pageable");
  require(perf_note_count("heap_host_pageable") == 1,
          "50x alloc_unmapped under failed pin must latch after 1 attempt, got " +
              std::to_string(perf_note_count("heap_host_pageable")));
}

void test_unpinned_evict_park_restore(std::mt19937& random) {
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  constexpr int k_blocks = 4;
  std::vector<Buffer> blocks;
  std::vector<std::size_t> offsets(k_blocks);
  for (int i = 0; i < k_blocks; ++i) {
    heap.align_granularity();
    offsets[i] = heap.used();
    const std::size_t words = (2 * MiB) / 4;
    blocks.push_back({static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())});
    fill(stream, blocks.back());
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  heap.set_resident(offsets[2], stream, tela::HostPin::unpinned);
  require(!heap.is_parked() && heap.mapped() == offsets[2] && !heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
          "set_resident(HostPin::unpinned) evicts without pinning host tail");
  for (int i = 0; i < 2; ++i) require_pattern(blocks[i], "unpinned evict resident block " + std::to_string(i));

  heap.park(stream, tela::HostPin::unpinned);
  if (!tela::os::is_wsl())
    require(heap.is_parked() && heap.mapped() == 0 && !heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
            "park(HostPin::unpinned) parks with zero pinned bytes");
  dirty_free_pages();

  heap.restore(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && !heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
          "restore after unpinned park clears parked state with zero pinned bytes");
  for (int i = 0; i < k_blocks; ++i) require_pattern(blocks[i], "after unpinned park/restore block " + std::to_string(i));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_deferred_reserve_align_and_restore(std::mt19937& random) {
  EnvGuard pin_limit_guard("TELA_HOST_PIN_LIMIT_MB");
  EnvGuard ram_guard("TELA_RAM_BUDGET");
  tela::os::unset_env("TELA_RAM_BUDGET");
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::Heap heap;
  constexpr std::size_t k_res_words = (2 * MiB) / 4;
  Buffer res{static_cast<std::uint32_t*>(heap.alloc(k_res_words * 4)), k_res_words, std::uint32_t(random())};
  fill(stream, res);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  heap.align_granularity();
  const std::size_t gran = heap.granularity();
  const std::size_t est_total = heap.used() + 3 * gran;
  heap.reserve_host(est_total);
  require(!heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
          "deferred reserve_host must leave host unpinned");

  struct TailChunk {
    std::size_t off;
    std::size_t words;
    std::uint32_t seed;
  };
  std::vector<TailChunk> chunks;
  for (int i = 0; i < 4; ++i) {
    const std::size_t bytes = 300 * 1024 + std::size_t(i) * 4096;
    const std::size_t align = (i % 2 == 0) ? 256 : 4096;
    void* va = heap.alloc_unmapped(bytes, align);
    const std::size_t off = reinterpret_cast<std::uintptr_t>(va) - heap.base_address();
    const std::size_t words = bytes / 4;
    const std::uint32_t seed = std::uint32_t(random());
    auto* dst = reinterpret_cast<std::uint32_t*>(heap.host_mut_at(off));
    for (std::size_t w = 0; w < words; ++w) dst[w] = std::uint32_t(w) * 2654435761u + seed;
    chunks.push_back({off, words, seed});
    if (i == 1) heap.align_granularity();
  }
  heap.align_granularity();
  require(!heap.host_is_pinned(), "deferred alloc_unmapped + align_granularity stays unpinned");

  heap.park(stream, tela::HostPin::unpinned);
  if (!tela::os::is_wsl()) require(heap.is_parked() && !heap.host_is_pinned(), "unpinned park after deferred reserve");
  dirty_free_pages();

  heap.set_resident(heap.used(), stream, tela::HostPin::unpinned);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && !heap.host_is_pinned(), "unpinned restore after deferred reserve");
  require_pattern(res, "deferred reserve resident prefix after restore");
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    require_pattern(Buffer{reinterpret_cast<std::uint32_t*>(heap.base_address() + chunks[i].off), chunks[i].words,
                           chunks[i].seed},
                    "deferred reserve tail chunk " + std::to_string(i));
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_borrowed_tail() {
  constexpr std::size_t chunk = 512 * 1024;
  auto stream = tela::gpu::Stream::create(false, true);
  tela::Heap heap;
  void* prefix = heap.alloc(chunk);
  CUDA_CHECK(cudaMemsetAsync(prefix, 0x37, chunk, stream));
  heap.align_granularity();
  const auto offset = heap.used();
  heap.reserve_host(offset + 3 * chunk);

  const auto path = check::scratch("heap_borrowed.bin");
  {
    std::ofstream out(path, std::ios::binary);
    std::vector<char> data(chunk, 0x21);
    out.write(data.data(), data.size());
    std::fill(data.begin(), data.end(), 0x49);
    out.write(data.data(), data.size());
    require(out.good(), "write borrowed heap fixture");
  }
  auto file = std::make_shared<tela::os::MappedFile>(path);
  std::weak_ptr<tela::os::MappedFile> lifetime = file;
  auto* first = heap.alloc_unmapped(chunk, 256, file);
  (void)heap.alloc_unmapped(chunk);
  std::fill_n(heap.host_mut_at(offset + chunk), chunk, std::byte{0x63});
  (void)heap.alloc_unmapped(chunk, 256, file, chunk);
  file.reset();

  heap.pin_host_tail(offset);
  require(heap.host_pinned_bytes() == 0 && heap.borrowed_bytes() == 2 * chunk, "borrowed holes must stay unpinned");
  tela::Pieces pieces;
  pieces.slot_bytes = 3 * chunk;
  const auto copies = heap.host_copies(offset, pieces.slot_bytes);
  require(copies.size() == 3 && copies[0].file && !copies[1].file && copies[2].file,
          "mixed tail must keep both borrowed spans and its owned middle");
  pieces.copies.assign(3, copies);
  tela::Arena slot;
  slot.resize(pieces.slot_bytes);
  std::vector<std::byte> got(pieces.slot_bytes);
  require(check::error_of([&] { tela::Ring ring(pieces, 1, static_cast<std::byte*>(slot.at(0)), stream); })
              .find("file-backed copy needs an uploader") != std::string::npos, "file-backed copies need staged reads");
  auto verify = [&] {
    for (const auto& copy : copies)
      require(std::memcmp(got.data() + copy.offset, copy.host, copy.bytes) == 0, "mixed tail bytes differ");
  };
  EnvGuard pin_limit("TELA_HOST_PIN_LIMIT_MB");
  const auto pins_before = tela::Pinned::total_pinned_bytes();
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "256");
  auto replay = [&](int count) {
    tela::Ring ring(pieces, 1, static_cast<std::byte*>(slot.at(0)), stream, heap.stream_uploader());
    for (int piece = 0; piece < count; ++piece) {
      auto guard = ring.lease(piece);
      CUDA_CHECK(cudaMemcpyAsync(got.data(), guard.ptr, got.size(), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      verify();
    }
  };

  replay(1);
  const auto slot_pins = heap.stream_uploader()->ready()
                             ? 2 * (tela::PinnedUploader::k_default_slot_bytes + 2 * tela::PinnedUploader::k_direct_align_bytes)
                             : 0;
  require(tela::Pinned::total_pinned_bytes() == pins_before + slot_pins, "ring slot pin count");
  if (slot_pins == 0) std::fputs("pinned replay unavailable; checking pageable replay and release\n", stderr);
  heap.park(stream, tela::HostPin::unpinned);
  require(tela::Pinned::total_pinned_bytes() == pins_before, "unmapped uploader pins survived park");
  heap.set_resident(offset, stream, tela::HostPin::unpinned);
  require(tela::Pinned::total_pinned_bytes() == pins_before, "partial restore retained staging under unpinned policy");
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
  replay(3);
  require(tela::Pinned::total_pinned_bytes() == pins_before, "pageable replay unexpectedly pinned pages");
  heap.unpin_host();
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "256");
  replay(3);
  require(tela::Pinned::total_pinned_bytes() == pins_before + slot_pins,
          "released uploader did not restore its previous pin count");
  heap.unpin_host();
  require(tela::Pinned::total_pinned_bytes() == pins_before, "explicit host unpin retained staging");
  heap.park(stream);
  replay(1);
  const auto pins_streaming = tela::Pinned::total_pinned_bytes();
  require(pins_streaming == pins_before + slot_pins, "unexpected staging before full restore");
  heap.restore(stream);
  const auto pins_restored = tela::Pinned::total_pinned_bytes();
  std::fprintf(stderr, "full restore pinned bytes: before=%zu streaming=%zu restored=%zu\n",
               pins_before, pins_streaming, pins_restored);
  require(pins_restored == pins_before, "full restore retained uploader staging");
  CUDA_CHECK(cudaMemcpy(got.data(), first, got.size(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < got.size(); ++i) {
    constexpr std::byte expected[] = {std::byte{0x21}, std::byte{0x63}, std::byte{0x49}};
    require(got[i] == expected[i / chunk], "restore changed a borrowed or owned span");
  }
  heap.set_resident(offset, stream);
  heap.park(stream);
  heap.restore(stream);
  CUDA_CHECK(cudaMemcpy(got.data(), prefix, chunk, cudaMemcpyDeviceToHost));
  require(std::all_of(got.begin(), got.begin() + chunk, [](std::byte b) { return b == std::byte{0x37}; }),
          "mixed backing corrupted the resident prefix");
  heap.reset();
  require(lifetime.expired(), "reset must release the source mapping");
  require(tela::Pinned::total_pinned_bytes() == pins_before, "reset retained staging");
  std::filesystem::remove(path);
}

void test_seppia_elastic_vmm(std::mt19937& random) {
  auto stream = tela::gpu::Stream::create(false, true);
  tela::Heap heap;
  heap.reserve(64 * MiB);
  const std::size_t gran = heap.granularity();
  require(heap.reserved() >= 64 * MiB && heap.mapped() == 0 && gran > 0,
          "reserve establishes VA without mapping");
  heap.grow(8 * MiB, gran);
  require(heap.mapped() >= 8 * MiB, "grow maps physical pages");
  void* p0 = heap.reserve_slice(6 * MiB, 256);
  require(reinterpret_cast<std::uintptr_t>(p0) == heap.base_address() && heap.used() == 6 * MiB,
          "reserve_slice bumps offset");
  Buffer b0{static_cast<std::uint32_t*>(p0), (6 * MiB) / 4, std::uint32_t(random())};
  fill(stream, b0);
  void* p1 = heap.reserve_slice(6 * MiB, 256);
  const std::size_t off2 = reinterpret_cast<std::uintptr_t>(p1) - heap.base_address();
  heap.grow(off2 + 6 * MiB, gran);
  Buffer b1{static_cast<std::uint32_t*>(p1), (6 * MiB) / 4, std::uint32_t(random())};
  fill(stream, b1);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require_pattern(b0, "elastic slice 0 before shrink");
  require_pattern(b1, "elastic slice 1 before shrink");

  const std::size_t keep = (off2 / gran) * gran;
  heap.set_resident(keep, stream, tela::HostPin::unpinned);
  require(heap.mapped() == keep, "partial unpinned set_resident shrinks to boundary");
  heap.set_resident(heap.used(), stream, tela::HostPin::unpinned);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require_pattern(b0, "elastic slice 0 after partial shrink+restore");
  require_pattern(b1, "elastic slice 1 after partial shrink+restore");

  tela::Heap moved(std::move(heap));
  require(heap.reserved() == 0 && heap.used() == 0 && moved.used() == off2 + 6 * MiB, "move ctor transfers Heap");
  require_pattern(b0, "moved Heap slice 0");
  require_pattern(b1, "moved Heap slice 1");

  moved.grow(24 * MiB, gran);
  require(moved.mapped() == 24 * MiB, "grow extends over-provisioned tail");
  moved.shrink(16 * MiB);
  require(moved.mapped() == 16 * MiB, "shrink unmaps over-provisioned tail");
  moved.trim();
  require(moved.mapped() == ((moved.used() + gran - 1) / gran) * gran, "trim reclaims unused tail");
  moved.release();
  require(moved.reserved() == 0 && moved.mapped() == 0 && moved.used() == 0, "release frees VA and pages");
}

void test_wave_d4_sliced_pinning() {
  const std::size_t pins_before = tela::Pinned::total_pinned_bytes();
  {
    const auto plan = tela::cuda::plan_pin_slices(6 * MiB, 4096, 2 * MiB);
    require(plan.size() == 3 && plan[0].bytes == 2 * MiB && plan[2].offset_bytes == 4 * MiB,
            "plan_pin_slices splits 6 MiB into 3x2 MiB slices");
    auto* raw = static_cast<std::byte*>(tela::os::alloc_host(6 * MiB));
    std::vector<tela::cuda::PinSlice> slices;
    std::vector<void*> dev_ptrs;
    require(tela::cuda::SlicedPinnedHost::register_slices(
                raw, 6 * MiB, cudaHostRegisterPortable | cudaHostRegisterMapped, slices, &dev_ptrs) &&
                !slices.empty() && dev_ptrs.size() == slices.size(),
            "SlicedPinnedHost::register_slices pins host buffer");
    for (void* dp : dev_ptrs) require(dp != nullptr, "each registered slice exposes a device pointer");
    tela::cuda::SlicedPinnedHost::unregister_slices(raw, slices);
    require(slices.empty(), "SlicedPinnedHost::unregister_slices clears slice list");
    tela::os::free_host(raw, 6 * MiB);

    tela::Pinned pinned(6 * MiB, 0, nullptr);
    require(pinned.is_pinned() && pinned.size() == 6 * MiB, "Pinned(6 MiB) pins host buffer");
    require(tela::Pinned::total_pinned_bytes() >= pins_before + 6 * MiB, "Pinned accounts total pinned bytes");
  }
  require(tela::Pinned::total_pinned_bytes() == pins_before, "Pinned destructor restores pinned accounting");

  EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
  tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
  tela::perf::state().reset();
  auto probe = std::make_unique<tela::Pinned>(4 * MiB, 0, nullptr);
  require(probe && !probe->is_pinned(), "Pinned(perf_key=nullptr) returns pageable under pin_limit=0");
  require(tela::perf::state().snapshot().notes.empty(),
          "Pinned(perf_key=nullptr) emits zero fallback perf notes");
  probe.reset();
  require(tela::Pinned::total_pinned_bytes() == pins_before, "probe.reset() restores pin accounting");
}

}

int main() {
  return test_gpu::run("core_heap", [] {
    std::mt19937 random(20261127);
    test_random_allocations(random);
    test_park_restore_reset(random);
    test_partial_residency(random);
    test_tail_pinning_pr25(random);
    test_host_pin_budgets();
    test_borrowed_tail();
    test_pageable_host_fallback(random);
    test_tail_pin_idempotency_granularity(random);
    test_failed_pin_retry_latch();
    test_unpinned_evict_park_restore(random);
    test_deferred_reserve_align_and_restore(random);
    test_seppia_elastic_vmm(random);
    test_wave_d4_sliced_pinning();
  });
}
