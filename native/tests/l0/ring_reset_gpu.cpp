#include "common/l0_harness.h"
#include "core/capacity_host.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

void test_ring_reset_cancel_before_pass2_no_uaf(cudaStream_t stream) {
  constexpr int k_pieces = 4;
  constexpr int k_slots = 2;
  constexpr std::size_t k_slot_bytes = 64u << 10;

  auto host = Pinned::unpinned(k_pieces * k_slot_bytes);
  for (int p = 0; p < k_pieces; ++p) {
    std::memset(host->data() + std::size_t(p) * k_slot_bytes, 0x20 + p, k_slot_bytes);
  }
  const Pieces pieces = Pieces::uniform(host->data(), k_slot_bytes, k_pieces, 1);
  auto dev = DeviceArray<std::byte>::zeroed(k_slots * k_slot_bytes);

  {
    Ring ring(pieces, k_slots, dev.get(), stream);
    ring.prefetch();
    for (int p = 0; p < k_pieces; ++p) {
      auto g = ring.lease(p);
      g.release();
    }
    ring.reset(stream);
  }
  gpu::sync_download(stream);
}

void test_ring_reset_active_lease_rejected_and_multipass(cudaStream_t stream) {
  constexpr int k_pieces = 4;
  constexpr int k_slots = 2;
  constexpr std::size_t k_slot_bytes = 8192;

  auto host = Pinned::unpinned(k_pieces * k_slot_bytes);
  for (int p = 0; p < k_pieces; ++p) {
    std::memset(host->data() + std::size_t(p) * k_slot_bytes, 0x40 + p, k_slot_bytes);
  }
  const Pieces pieces = Pieces::uniform(host->data(), k_slot_bytes, k_pieces, 1);
  auto dev = DeviceArray<std::byte>::zeroed(k_slots * k_slot_bytes);
  std::vector<std::byte> readback(k_slot_bytes);

  auto stream2 = gpu::Stream::create();
  Ring ring(pieces, k_slots, dev.get(), stream);
  for (int pass = 0; pass < 3; ++pass) {
    cudaStream_t cur = (pass & 1) ? stream2.get() : stream;
    if (pass > 0) ring.reset(cur);
    ring.prefetch();
    for (int p = 0; p < k_pieces; ++p) {
      auto g = ring.lease(p);
      if (p == 0 && pass == 0) {
        require(!error_of([&] { ring.reset(cur); }).empty(), "Ring::reset rejects active lease");
      }
      CUDA_CHECK(cudaMemcpyAsync(readback.data(), g.ptr, k_slot_bytes, cudaMemcpyDeviceToHost, cur));
      gpu::sync_download(cur);
      require(readback.front() == std::byte(0x40 + p) && readback.back() == std::byte(0x40 + p),
              "Ring::reset cross-stream DMA data exact");
      g.release();
    }
  }
}

void test_ring_reset_with_pinned_uploader_and_error(cudaStream_t stream) {
  constexpr int k_pieces = 4;
  constexpr int k_slots = 2;
  constexpr std::size_t k_slot_bytes = 16u << 10;

  auto host = Pinned::unpinned(k_pieces * k_slot_bytes);
  for (int p = 0; p < k_pieces; ++p) {
    std::memset(host->data() + std::size_t(p) * k_slot_bytes, 0x50 + p, k_slot_bytes);
  }
  const Pieces pieces = Pieces::uniform(host->data(), k_slot_bytes, k_pieces, 1);
  auto dev = DeviceArray<std::byte>::zeroed(k_slots * k_slot_bytes);
  std::vector<std::byte> readback(k_slot_bytes);

  PinnedUploader uploader("ring_reset_gpu_test");
  {
    Ring ring(pieces, k_slots, dev.get(), stream, &uploader);
    for (int pass = 0; pass < 3; ++pass) {
      if (pass > 0) ring.reset(stream);
      ring.prefetch();
      for (int p = 0; p < k_pieces; ++p) {
        auto g = ring.lease(p);
        CUDA_CHECK(cudaMemcpyAsync(readback.data(), g.ptr, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
        require(readback.front() == std::byte(0x50 + p) && readback.back() == std::byte(0x50 + p),
                "PinnedUploader Ring::reset multipass DMA data exact");
        g.release();
      }
    }
    ring.reset(stream);
  }
  gpu::sync_download(stream);

  Pieces bad_pieces;
  bad_pieces.slot_bytes = k_slot_bytes;
  bad_pieces.copies = {
      {Copy{host->data(), 0, k_slot_bytes, nullptr}},
      {Copy{host->data() + k_slot_bytes, 0, k_slot_bytes, nullptr}},
      {Copy{nullptr, 0, k_slot_bytes, nullptr}},
  };
  {
    Ring ring(bad_pieces, k_slots, dev.get(), stream, &uploader);
    ring.prefetch();
    {
      auto g0 = ring.lease(0);
      g0.release();
    }
    const std::string err_acq = error_of([&] { (void)ring.acquire(2); });
    require(err_acq.find("null host copy pointer") != std::string::npos,
            "acquire surfaced feeder upload exception");
    const std::string err_reset = error_of([&] { ring.reset(stream); });
    require(err_reset.find("null host copy pointer") != std::string::npos &&
                err_reset.find("previous pass not fully released") == std::string::npos,
            "Ring::reset surfaced real feeder upload error instead of masking with logic_error");
  }
  gpu::sync_download(stream);
}

}  // namespace

int main() {
  return run_gpu("ring_reset_gpu", [] {
    VramScope vram;
    auto stream = gpu::Stream::create();
    test_ring_reset_cancel_before_pass2_no_uaf(stream);
    test_ring_reset_active_lease_rejected_and_multipass(stream);
    test_ring_reset_with_pinned_uploader_and_error(stream);
    stream.reset();
    vram.check_clean("ring_reset_gpu");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}
