#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using check::require;
using tela::Arena;
using tela::Copy;
using tela::Pieces;
using tela::Pinned;
using tela::Ring;

constexpr std::size_t k_slot_bytes = std::size_t(1) << 20;

void test_non_feeder_mid_piece0_unwind_drains_copy_stream() {
  auto stream = tela::gpu::Stream::create(false, true);
  {
    Pinned host(k_slot_bytes);
    std::memset(host.data(), 0xA5, k_slot_bytes);

    Arena dev;
    dev.resize(2 * k_slot_bytes);
    auto* dev_ptr = static_cast<std::byte*>(dev.at(0));

    Pieces pieces;
    pieces.slot_bytes = k_slot_bytes;
    pieces.copies.push_back({
        Copy{host.data(), 0, k_slot_bytes / 2},
        Copy{nullptr, k_slot_bytes / 2, 64},
    });

    Ring ring(pieces, 2, dev_ptr, stream);
    bool threw = false;
    try {
      (void)ring.acquire(0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "copy 1 with null host ptr must throw mid-upload_piece(0)");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void test_out_of_order_release_nothrow_fifo_drain() {
  constexpr int k_pieces = 6;
  Pinned host(std::size_t(k_pieces) * k_slot_bytes);
  for (int p = 0; p < k_pieces; ++p) {
    std::memset(host.data() + std::size_t(p) * k_slot_bytes, 0x10 + p, k_slot_bytes);
  }
  Pieces pieces = Pieces::uniform(host.data(), k_slot_bytes, k_pieces);

  Arena dev;
  dev.resize(2 * k_slot_bytes);
  auto* dev_ptr = static_cast<std::byte*>(dev.at(0));
  auto stream = tela::gpu::Stream::create(false, true);
  Pinned verify_a(k_slot_bytes);
  Pinned verify_b(k_slot_bytes);

  {
    Ring ring(pieces, 2, dev_ptr, stream);
    const std::byte* p0 = ring.acquire(0);
    const std::byte* p1 = ring.acquire(1);
    require(p0 != nullptr && p1 != nullptr && p0 != p1, "acquired pieces 0 and 1");

    ring.release_nothrow(1);
    bool blocked_before_p0 = false;
    try {
      (void)ring.acquire(2);
    } catch (const std::logic_error&) {
      blocked_before_p0 = true;
    }
    require(blocked_before_p0, "piece 2 must remain blocked while piece 0 is still unreleased");

    ring.release_nothrow(0);

    const std::byte* p2 = ring.acquire(2);
    const std::byte* p3 = ring.acquire(3);
    CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), p2, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(verify_b.data(), p3, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(verify_a.data(), pieces.copies[2][0].host, k_slot_bytes) == 0, "piece 2 payload mismatch");
    require(std::memcmp(verify_b.data(), pieces.copies[3][0].host, k_slot_bytes) == 0, "piece 3 payload mismatch");

    ring.release_nothrow(3);
    ring.release(2);

    const std::byte* p4 = ring.acquire(4);
    const std::byte* p5 = ring.acquire(5);
    CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), p4, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(verify_b.data(), p5, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(verify_a.data(), pieces.copies[4][0].host, k_slot_bytes) == 0, "piece 4 payload mismatch");
    require(std::memcmp(verify_b.data(), pieces.copies[5][0].host, k_slot_bytes) == 0, "piece 5 payload mismatch");

    ring.release_nothrow(5);
    ring.release_nothrow(4);
  }

  {
    Ring ring(pieces, 2, dev_ptr, stream);
    (void)ring.acquire(0);
    (void)ring.acquire(1);
    bool threw_ooo = false;
    try {
      ring.release(1);
    } catch (const std::logic_error&) {
      threw_ooo = true;
    }
    require(threw_ooo, "throwing Ring::release(1) out-of-order must still enforce check_release");
    ring.release(0);
    ring.release(1);
  }
}

}  // namespace

int main() {
  return test_gpu::run("ring_mid_piece0_unwind_and_fifo", [] {
    test_gpu::VramScope vram;
    test_non_feeder_mid_piece0_unwind_drains_copy_stream();
    test_out_of_order_release_nothrow_fifo_drain();
    vram.check_clean("ring_mid_piece0_unwind_and_fifo");
  });
}
