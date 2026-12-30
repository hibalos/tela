#include "common/gpu_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/spill_file_cuda.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

__global__ void fill_block_pattern(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < words) out[i] = static_cast<std::uint32_t>(i * 2654435761u + seed);
}

std::size_t read_vm_hwm_bytes() {
  std::ifstream in("/proc/self/status");
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return static_cast<std::size_t>(std::strtoull(line.c_str() + 6, nullptr, 10)) * 1024ULL;
    }
  }
  return 0;
}

void verify_device_pattern(const void* dev_ptr, std::size_t bytes, std::uint32_t seed, cudaStream_t stream,
                           const char* label) {
  const std::size_t words = bytes / sizeof(std::uint32_t);
  std::vector<std::uint32_t> got(words);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (std::size_t w = 0; w < words; ++w) {
    if (got[w] != static_cast<std::uint32_t>(w * 2654435761u + seed)) {
      throw std::runtime_error(std::string("bit-exact mismatch in ") + label);
    }
  }
}

void test_heap_shadow_decommit_on_borrow(const fs::path& spill_root) {
  constexpr std::size_t k_span = std::size_t(4) << 20;
  auto session = std::make_shared<tela::SpillSession>(spill_root, k_span * 2);
  tela::Heap heap;
  heap.set_spill_session(session);
  heap.reserve(std::size_t(32) << 20);
  (void)heap.alloc_unmapped(k_span, 256, {}, 0, false);
  std::byte* host_ptr = heap.host_mut_at(0, k_span);
  std::memset(host_ptr, 0x5a, k_span);
  const os::HostRangeResidency before = os::host_range_residency(host_ptr, k_span);
  require(before.resident_bytes > 0, "Heap shadow pages resident after write");

  std::vector<std::byte> payload(k_span, std::byte{0x33});
  const tela::SpillRange r = session->write_host(payload.data(), payload.size());
  heap.borrow_range(0, k_span, r.file, r.file_offset);
  const os::HostRangeResidency after = os::host_range_residency(host_ptr, k_span);
  require(after.resident_bytes == 0, "Heap::borrow_range decommits Heap shadow pages to 0 resident");
}

void test_large_multi_chunk_and_unborrowed_park(const fs::path& spill_root, tela::gpu::Stream& stream) {
  constexpr std::size_t k_big_bytes = std::size_t(80) << 20;
  constexpr std::size_t k_blk_bytes = std::size_t(64) << 20;
  constexpr int k_extra_blocks = 8;
  constexpr std::size_t k_unborrowed_bytes = std::size_t(16) << 20;
  constexpr std::size_t k_total_spilled = k_big_bytes + std::size_t(k_extra_blocks) * k_blk_bytes;

  const std::size_t hwm_before = read_vm_hwm_bytes();
  fs::path session_dir;
  {
    auto session = std::make_shared<tela::SpillSession>(spill_root, k_total_spilled + k_unborrowed_bytes);
    session_dir = session->dir();

    tela::Heap heap;
    heap.set_spill_session(session);
    heap.reserve(std::size_t(2) << 30);

    test_gpu::DeviceBuf<std::uint32_t> stage(k_big_bytes / sizeof(std::uint32_t));
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> sizes;
    std::vector<std::uint32_t> seeds;

    heap.align_granularity();
    const std::size_t big_off = heap.used();
    (void)heap.alloc_unmapped(k_big_bytes, 256, {}, 0, true);
    const std::size_t big_words = k_big_bytes / sizeof(std::uint32_t);
    fill_block_pattern<<<static_cast<unsigned>((big_words + 255) / 256), 256, 0, stream>>>(stage.ptr, big_words, 777u);
    CUDA_CHECK(cudaGetLastError());
    heap.spill_device_range(big_off, k_big_bytes, stage.ptr, stream);
    offsets.push_back(big_off);
    sizes.push_back(k_big_bytes);
    seeds.push_back(777u);

    for (int i = 0; i < k_extra_blocks; ++i) {
      heap.align_granularity();
      const std::size_t off = heap.used();
      (void)heap.alloc_unmapped(k_blk_bytes, 256, {}, 0, true);
      const std::size_t words = k_blk_bytes / sizeof(std::uint32_t);
      const std::uint32_t seed = static_cast<std::uint32_t>(i * 1009 + 13);
      fill_block_pattern<<<static_cast<unsigned>((words + 255) / 256), 256, 0, stream>>>(stage.ptr, words, seed);
      CUDA_CHECK(cudaGetLastError());
      heap.spill_device_range(off, k_blk_bytes, stage.ptr, stream);
      offsets.push_back(off);
      sizes.push_back(k_blk_bytes);
      seeds.push_back(seed);
    }
    require(session->written_bytes() == k_total_spilled, "written_bytes matches 592 MiB multi-chunk spill");
    require(heap.borrowed_bytes() == k_total_spilled, "borrowed_bytes matches 592 MiB multi-chunk spill");

    heap.restore(stream);
    heap.align_granularity();
    const std::size_t unborrowed_off = heap.used();
    void* unborrowed_ptr = heap.alloc(k_unborrowed_bytes, 256);
    const std::size_t unborrowed_words = k_unborrowed_bytes / sizeof(std::uint32_t);
    fill_block_pattern<<<static_cast<unsigned>((unborrowed_words + 255) / 256), 256, 0, stream>>>(
        static_cast<std::uint32_t*>(unborrowed_ptr), unborrowed_words, 4242u);
    CUDA_CHECK(cudaGetLastError());

    heap.park(stream);
    require(heap.mapped() == 0, "park unmaps all device chunks");
    require(heap.borrowed_bytes() >= k_total_spilled + k_unborrowed_bytes, "park spills unborrowed device range");

    heap.restore(stream);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + offsets[i]), sizes[i], seeds[i],
                            stream, "spilled_block");
    }
    verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + unborrowed_off), k_unborrowed_bytes,
                          4242u, stream, "unborrowed_parked_block");

    const std::size_t hwm_after = read_vm_hwm_bytes();
    if (hwm_before > 0 && hwm_after >= hwm_before) {
      require(hwm_after - hwm_before < (std::size_t(256) << 20), "delta VmHWM < 256 MiB while spilling 608 MiB");
      require(hwm_after <= (std::size_t(11) << 30) + (std::size_t(512) << 20), "VmHWM <= 11.5 GiB");
    }
  }
  require(!fs::exists(session_dir), "0 leftover spill files after multi-chunk teardown");
}

void test_mixed_partial_span_and_rollback(const fs::path& spill_root, tela::gpu::Stream& stream) {
  constexpr std::size_t k_part = std::size_t(4) << 20;
  constexpr std::size_t k_total = 3 * k_part;
  const std::size_t part_words = k_part / sizeof(std::uint32_t);

  auto session = std::make_shared<tela::SpillSession>(spill_root, k_total * 2);
  tela::Heap heap;
  heap.set_spill_session(session);
  heap.reserve(std::size_t(64) << 20);
  (void)heap.alloc_unmapped(k_total, 256, {}, 0, true);

  std::vector<std::uint32_t> mid_host(part_words);
  for (std::size_t w = 0; w < part_words; ++w) mid_host[w] = static_cast<std::uint32_t>(w * 2654435761u + 222u);
  const tela::SpillRange mid_range = session->write_host(reinterpret_cast<const std::byte*>(mid_host.data()), k_part);
  heap.borrow_range(k_part, k_part, mid_range.file, mid_range.file_offset);

  test_gpu::DeviceBuf<std::uint32_t> stage(k_total / sizeof(std::uint32_t));
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(stage.ptr, part_words, 111u);
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(
      stage.ptr + part_words, part_words, 999u);
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(
      stage.ptr + 2 * part_words, part_words, 333u);
  CUDA_CHECK(cudaGetLastError());

  heap.spill_device_range(0, k_total, stage.ptr, stream);
  require(heap.borrowed_bytes() == k_total, "mixed partial-span fills prefix and suffix");

  heap.restore(stream);
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address()), k_part, 111u, stream, "mixed_prefix");
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + k_part), k_part, 222u, stream,
                        "mixed_preserved_mid");
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + 2 * k_part), k_part, 333u, stream,
                        "mixed_suffix");

  heap.align_granularity();
  const std::size_t fail_off = heap.used();
  (void)heap.alloc_unmapped(k_part, 256, {}, 0, true);
  const std::size_t borrowed_before = heap.borrowed_bytes();
  session->unlink_all();
  require(!check::error_of([&] { heap.spill_device_range(fail_off, k_part, stage.ptr, stream); }).empty(),
          "spill_device_range throws on closed session");
  require(heap.borrowed_bytes() == borrowed_before, "failed spill_device_range preserves borrowed_");
}

void test_restore_failure_rollback(const fs::path& spill_root, tela::gpu::Stream& stream) {
  constexpr std::size_t k_span = std::size_t(4) << 20;
  auto session = std::make_shared<tela::SpillSession>(spill_root, k_span * 2);
  const fs::path shard_dir = session->dir();
  tela::Heap heap;
  heap.set_spill_session(session);
  heap.reserve(std::size_t(32) << 20);
  (void)heap.alloc_unmapped(k_span, 256, {}, 0, true);

  std::vector<std::byte> payload(k_span, std::byte{0x6b});
  const tela::SpillRange r = session->write_host(payload.data(), payload.size());
  heap.borrow_range(0, k_span, r.file, r.file_offset);
  require(heap.mapped() == 0, "unmapped borrowed heap starts with mapped == 0");

  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(shard_dir, ec)) {
    if (entry.is_regular_file(ec)) fs::resize_file(entry.path(), 0, ec);
  }
  require(!check::error_of([&] { heap.restore(stream); }).empty(), "restore throws on truncated spill shard");
  require(heap.mapped() == 0, "failed restore rolls back mapped chunks to 0");
  require(heap.borrowed_bytes() == k_span, "failed restore preserves borrowed_bytes");
}

void test_async_ring_with_spilled_ranges(const fs::path& spill_root, tela::gpu::Stream& stream) {
  constexpr std::size_t k_slot = std::size_t(2) << 20;
  constexpr std::size_t k_half = k_slot / 2;
  constexpr int k_count = 8;

  tela::SpillSession session(spill_root, k_slot * (k_count + 2));
  tela::PinnedUploader uploader("l0_async_ring", std::size_t(1) << 20, 2);

  std::vector<std::vector<std::uint32_t>> expected(k_count);
  tela::Pieces pieces;
  pieces.slot_bytes = k_slot;
  pieces.copies.resize(k_count);

  for (int i = 0; i < k_count; ++i) {
    expected[i].resize(k_slot / sizeof(std::uint32_t));
    const std::uint32_t seed = static_cast<std::uint32_t>(i * 997 + 5);
    for (std::size_t w = 0; w < expected[i].size(); ++w) {
      expected[i][w] = static_cast<std::uint32_t>(w * 2654435761u + seed);
    }
    const auto* raw = reinterpret_cast<const std::byte*>(expected[i].data());
    if ((i & 1) == 0) {
      const tela::SpillRange r = session.write_host(raw, k_slot);
      pieces.copies[i] = {tela::spill_copy(r, 0)};
    } else {
      const tela::SpillRange r0 = session.write_host(raw, k_half);
      const tela::SpillRange r1 = session.write_host(raw + k_half, k_half);
      pieces.copies[i] = {tela::spill_copy(r0, 0), tela::spill_copy(r1, k_half)};
    }
  }

  test_gpu::DeviceBuf<std::byte> dev_ring(2 * k_slot);
  {
    tela::Ring ring(pieces, 2, dev_ring.ptr, stream, &uploader);
    ring.prefetch();
    for (int i = 0; i < k_count; i += 2) {
      auto pair = ring.lease_pair(i, i + 1);
      verify_device_pattern(pair.first, k_slot, static_cast<std::uint32_t>(i * 997 + 5), stream, "ring_pair_first");
      verify_device_pattern(pair.second, k_slot, static_cast<std::uint32_t>((i + 1) * 997 + 5), stream,
                            "ring_pair_second");
      pair.release();
    }
  }

  {
    tela::Ring early(pieces, 2, dev_ring.ptr, stream, &uploader);
    early.prefetch();
    auto g0 = early.lease(0);
    verify_device_pattern(g0.ptr, k_slot, 5u, stream, "ring_early_unwind_p0");
  }

  {
    tela::Pieces bad_pieces;
    bad_pieces.slot_bytes = k_slot;
    const tela::Copy good = pieces.copies[0][0];
    const tela::Copy bad{good.host + good.file->size(), 0, good.bytes, good.file};
    bad_pieces.copies = {{good}, {bad}};
    tela::Ring bad_ring(bad_pieces, 2, dev_ring.ptr, stream, &uploader);
    bad_ring.prefetch();
    const std::string err = check::error_of([&] {
      auto g0 = bad_ring.lease(0);
      auto g1 = bad_ring.lease(1);
      (void)g0;
      (void)g1;
    });
    require(!err.empty(), "async Ring propagates feeder upload error");
  }
}

void test_unaligned_upload_streamed_both_modes(const fs::path& spill_root, tela::gpu::Stream& stream) {
  constexpr std::size_t k_file_bytes = std::size_t(1) << 20;
  std::vector<std::byte> payload(k_file_bytes);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::byte>((i * 197u + (i >> 5) + 3u) & 0xffu);
  }

  tela::SpillSession session(spill_root, k_file_bytes * 2);
  const tela::SpillRange r = session.write_host(payload.data(), payload.size());

  check::EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");

  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 1) os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
    else os::unset_env("TELA_HOST_PIN_LIMIT_MB");

    tela::PinnedUploader up("l0_unaligned", std::size_t(256) << 10, 2);
    for (std::size_t sub_off : {std::size_t(256), std::size_t(4608)}) {
      const std::size_t len = (std::size_t(300) << 10) + 128;
      test_gpu::DeviceBuf<std::byte> dst(len);
      const tela::Copy cp{r.file->data() + r.file_offset + sub_off, 0, len, r.file.get()};
      up.upload_streamed(dst.ptr, cp, stream);
      up.drain();
      CUDA_CHECK(cudaStreamSynchronize(stream));

      std::vector<std::byte> got(len);
      CUDA_CHECK(cudaMemcpy(got.data(), dst.ptr, len, cudaMemcpyDeviceToHost));
      require(std::memcmp(got.data(), payload.data() + sub_off, len) == 0,
              mode == 0 ? "unaligned upload_streamed pinned matches" : "unaligned upload_streamed bounce matches");
    }
    if (r.file->direct_align_bytes() > 0) {
      require(!r.file->is_cached(r.file_offset, r.bytes), "unaligned upload_streamed keeps page cache cold");
    }
  }
}

void test_vram_usable_bytes_l0() {
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  const std::size_t u3 = tela::vram::usable_bytes(0, 0, 3 * k_gib, 0);
  require(u3 > 0 && u3 <= 3 * k_gib - tela::vram::k_min_safety_bytes, "usable_bytes(3 GiB) bounded by cap - floor");
  require(tela::vram::usable_bytes(0, 0, 3 * k_gib, 100 * k_gib) == 0, "usable_bytes saturates to 0 on large fixed");
  require(tela::vram::usable_bytes(0, 0, 128 * k_mib, 0) == 0, "usable_bytes clamps tiny cap to 0");
  const std::size_t u0 = tela::vram::usable_bytes(0, 0, 0, 0);
  const std::size_t u_owned = tela::vram::usable_bytes(0, k_gib, 0, 0);
  require(u_owned >= u0, "usable_bytes adds owned_bytes to hardware free VRAM");
}

void test_heap_spill_and_shadow_telemetry_park_restore_park(const fs::path& spill_root, cudaStream_t stream) {
  tela::Heap main_heap;
  main_heap.set_spill_dir(spill_root);
  const std::size_t g = main_heap.ensure_granularity();
  const std::size_t main_bytes = 2 * g;
  void* d_main0 = main_heap.alloc(g, 256);
  void* d_main1 = main_heap.alloc(g, 256);
  CUDA_CHECK(cudaMemsetAsync(d_main0, 0x5a, g, stream));
  CUDA_CHECK(cudaMemsetAsync(d_main1, 0x5a, g, stream));

  tela::Heap branch_heap;
  branch_heap.set_spill_dir(spill_root);
  const std::size_t branch_bytes = g;
  void* d_branch = branch_heap.alloc(branch_bytes, 256);
  CUDA_CHECK(cudaMemsetAsync(d_branch, 0x33, branch_bytes, stream));
  tela::gpu::sync_setup(stream);

  require(main_heap.spill_bytes() == 0 && main_heap.host_shadow_bytes() == 0,
          "fresh mapped heap reports 0 spill_bytes and 0 host_shadow_bytes");

  main_heap.park(stream, tela::HostPin::unpinned);
  require(main_heap.spill_bytes() == main_bytes && main_heap.host_shadow_bytes() == 0,
          "park 1 under tight RAM reports exact spill_bytes and 0 host_shadow_bytes");

  branch_heap.set_spill_session(main_heap.spill_session());
  branch_heap.park(stream, tela::HostPin::unpinned);
  require(branch_heap.spill_bytes() == branch_bytes, "branch_heap reports its own spill_bytes");
  require(main_heap.spill_bytes() + branch_heap.spill_bytes() == main_bytes + branch_bytes,
          "shared SpillSession does not double-count across main_heap + branch_heap");

  main_heap.set_resident(g, stream, tela::HostPin::unpinned);
  require(main_heap.spill_bytes() == main_bytes && main_heap.host_shadow_bytes() == 0,
          "partial set_resident keeps spill_bytes exact and 0 host_shadow_bytes");

  main_heap.restore(stream);
  require(main_heap.spill_bytes() == main_bytes && main_heap.host_shadow_bytes() == 0,
          "restore 1 preserves spill_bytes and reports 0 host_shadow_bytes");

  const std::size_t written_before_park2 = main_heap.spill_session()->written_bytes();
  main_heap.park(stream, tela::HostPin::unpinned);
  require(main_heap.spill_bytes() == main_bytes, "park 2 keeps spill_bytes exact without doubling");
  require(main_heap.spill_session()->written_bytes() == written_before_park2,
          "park 2 skips redundant NVMe re-write of already-spilled range");

  os::set_host_ram_budget_bytes(std::size_t(64) << 30);
  if (os::host_mem_info().effective_available_bytes() > main_bytes + (std::size_t(4) << 30)) {
    tela::Heap ram_heap;
    void* d_ram0 = ram_heap.alloc(g, 256);
    void* d_ram1 = ram_heap.alloc(g, 256);
    CUDA_CHECK(cudaMemsetAsync(d_ram0, 0x11, g, stream));
    CUDA_CHECK(cudaMemsetAsync(d_ram1, 0x11, g, stream));
    tela::gpu::sync_setup(stream);
    ram_heap.set_resident(g, stream, tela::HostPin::unpinned);
    require(ram_heap.spill_bytes() == 0 && ram_heap.host_shadow_bytes() == g,
            "partial RAM shadow reports exact host_shadow_bytes");
    ram_heap.park(stream, tela::HostPin::unpinned);
    require(ram_heap.spill_bytes() == 0 && ram_heap.host_shadow_bytes() == main_bytes,
            "full RAM park reports full host_shadow_bytes");
    ram_heap.restore(stream);
    require(ram_heap.spill_bytes() == 0 && ram_heap.host_shadow_bytes() == 0,
            "RAM restore clears host_shadow_bytes to 0");
  }
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
}

void run_test() {
  CUDA_CHECK(cudaFree(0));
  test_gpu::VramScope scope;

  const fs::path spill_root = check::disk_scratch("heap_fold_spill_l0");
  std::error_code ec;
  fs::remove_all(spill_root, ec);

  struct BudgetGuard {
    ~BudgetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } budget_guard;
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  {
    tela::gpu::Stream stream = tela::gpu::Stream::create();
    test_heap_shadow_decommit_on_borrow(spill_root);
    test_large_multi_chunk_and_unborrowed_park(spill_root, stream);
    test_mixed_partial_span_and_rollback(spill_root, stream);
    test_restore_failure_rollback(spill_root, stream);
    test_async_ring_with_spilled_ranges(spill_root, stream);
    test_unaligned_upload_streamed_both_modes(spill_root, stream);
    test_heap_spill_and_shadow_telemetry_park_restore_park(spill_root, stream);
    test_vram_usable_bytes_l0();
  }

  fs::remove_all(spill_root, ec);
  scope.check_clean("heap_fold_spill_under_cgroup");
}

}

int main() {
  return test_gpu::run("heap_fold_spill_under_cgroup", [] { run_test(); });
}
