#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tela;

void exercise_cold_heap_and_arena(cudaStream_t stream) {
  Heap heap;
  const std::size_t granule = heap.ensure_granularity();
  if (granule == 0 || heap.is_fallback()) throw std::runtime_error("SKIP_NO_VMM");

  heap.reserve(4 * granule);
  void* head = heap.alloc(granule / 2, 256);
  heap.align_granularity();
  const std::size_t keep_bytes = heap.used();
  void* blk0 = heap.alloc(granule, 256);
  void* blk1 = heap.alloc(granule, 256);
  CUDA_CHECK(cudaMemsetAsync(head, 0x11, granule / 2, stream));
  CUDA_CHECK(cudaMemsetAsync(blk0, 0x22, granule, stream));
  CUDA_CHECK(cudaMemsetAsync(blk1, 0x33, granule, stream));
  gpu::sync_setup(stream);

  heap.set_resident(keep_bytes, stream, HostPin::unpinned);
  heap.pin_host_tail(keep_bytes);
  heap.set_resident(heap.used(), stream, HostPin::unpinned);
  heap.park(stream, HostPin::unpinned);
  heap.restore(stream);
  gpu::sync_setup(stream);
  heap.release();

  const std::size_t page = os::page_size_bytes();
  const std::array<Slot, 3> slots{{{4 * page, 0, 1}, {2 * page, 2, 3}, {page + 13, 0, 3}}};
  const Placement placed = arena::pack_slots(slots, 256);
  Arena arena;
  arena.resize(placed.peak);
  CUDA_CHECK(cudaMemsetAsync(arena.at(placed.offsets[0]), 0x41, slots[0].bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(arena.at(placed.offsets[2]), 0x42, slots[2].bytes, stream));
  gpu::sync_setup(stream);
  CUDA_CHECK(cudaMemsetAsync(arena.at(placed.offsets[1]), 0x43, slots[1].bytes, stream));
  gpu::sync_setup(stream);
}

void exercise_cold_pinned_and_uploader(const std::filesystem::path& path, cudaStream_t stream) {
  const std::size_t page = os::page_size_bytes();
  auto host = Pinned::unpinned(4 * page);
  if (!host->pin(page, page)) throw std::runtime_error("partial host pin failed");
  host->unpin();
  if (!host->pin(0, host->size())) throw std::runtime_error("full host pin failed");
  for (std::size_t i = 0; i < page; ++i) host->data()[i] = static_cast<std::byte>((i * 13 + 7) & 0xFF);

  auto lazy = Pinned::reserved(4 * page);
  lazy->commit(0, 2 * page);
  std::memcpy(lazy->data(), host->data(), page);
  lazy->decommit(0, 2 * page);

  {
    std::FILE* fp = os::open_file_write(path);
    if (!fp) throw std::runtime_error("open_file_write failed");
    const bool ok = std::fwrite(host->data(), 1, page, fp) == page;
    const int rc = std::fclose(fp);
    if (!ok || rc != 0) throw std::runtime_error("write scratch file failed");
  }
  const os::MappedFile view(path);
  if (view.size() != page || std::memcmp(view.data(), host->data(), page) != 0)
    throw std::runtime_error("mapped file content mismatch");

  Arena dst_arena;
  dst_arena.resize(2 * page);
  PinnedUploader uploader("formal_trace", 256 * 1024);
  const Copy c{view.data(), 0, page, &view};
  uploader.upload_streamed(dst_arena.at(0), c, stream);
  gpu::sync_setup(stream);
  uploader.drain();

  std::vector<std::byte> roundtrip(page);
  CUDA_CHECK(cudaMemcpyAsync(roundtrip.data(), dst_arena.at(0), page, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  if (std::memcmp(roundtrip.data(), host->data(), page) != 0)
    throw std::runtime_error("PinnedUploader roundtrip mismatch");
}

void exercise_hot_window_dit_and_controlnet(cudaStream_t stream) {
  constexpr std::size_t k_piece_bytes = 64 * 1024;
  constexpr int k_dit_pieces = 6;
  constexpr int k_cn_pieces = 3;

  auto dit_host = std::make_unique<Pinned>(std::size_t(k_dit_pieces) * k_piece_bytes);
  auto cn_host = std::make_unique<Pinned>(std::size_t(k_cn_pieces) * k_piece_bytes);
  for (std::size_t i = 0; i < dit_host->size(); ++i) dit_host->data()[i] = static_cast<std::byte>((i + 1) & 0xFF);
  for (std::size_t i = 0; i < cn_host->size(); ++i) cn_host->data()[i] = static_cast<std::byte>((i + 5) & 0xFF);

  const Pieces dit_pieces = Pieces::uniform(dit_host->data(), k_piece_bytes, k_dit_pieces);
  const Pieces cn_pieces = Pieces::uniform(cn_host->data(), k_piece_bytes, k_cn_pieces);

  const std::array<Slot, 3> slots{{{2 * k_piece_bytes, 1, 2}, {2 * k_piece_bytes, 0, 2}, {k_piece_bytes, 0, 2}}};
  const Placement placed = arena::pack_slots(slots, 256);
  Arena arena;
  arena.resize(placed.peak);

  std::byte* dit_ring_buf = arena.at(placed.offsets[0]);
  std::byte* cn_ring_buf = arena.at(placed.offsets[1]);
  std::byte* act_buf = arena.at(placed.offsets[2]);

  Ring dit_ring(dit_pieces, 2, dit_ring_buf, stream, nullptr);
  Ring cn_ring(cn_pieces, 2, cn_ring_buf, stream, nullptr);
  gpu::sync_setup(stream);

  std::puts("trace hot_begin");
  std::fflush(stdout);
  dit_ring.prefetch();
  cn_ring.prefetch();
  for (int blk = 0; blk < k_dit_pieces; ++blk) {
    const Ring::Guard dit_g = dit_ring.lease(blk);
    CUDA_CHECK(cudaMemcpyAsync(act_buf, dit_g.ptr, k_piece_bytes, cudaMemcpyDeviceToDevice, stream));
    if ((blk % 2) == 0 && (blk / 2) < k_cn_pieces) {
      const Ring::Guard cn_g = cn_ring.lease(blk / 2);
      CUDA_CHECK(cudaMemcpyAsync(act_buf, cn_g.ptr, k_piece_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }
  std::puts("trace hot_end");
  std::fflush(stdout);

  gpu::sync_setup(stream);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::invalid_argument("expected scratch file path argument");
  if (!os::has_cuda_driver()) return 77;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;

  std::puts("trace begin");
  std::fflush(stdout);
  {
    gpu::Stream stream = gpu::Stream::create(false);
    exercise_cold_heap_and_arena(stream);
    exercise_cold_pinned_and_uploader(argv[1], stream);
    exercise_hot_window_dit_and_controlnet(stream);
  }
  std::puts("trace end");
  std::fflush(stdout);
  return 0;
} catch (const std::exception& e) {
  if (std::string(e.what()) == "SKIP_NO_VMM") return 77;
  std::fprintf(stderr, "allocation_trace error: %s\n", e.what());
  return 1;
}
