#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/ring.h"
#include "common/gpu_support.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using check::require;
using tela::Copy;
using tela::Pieces;
using tela::Ring;

constexpr std::size_t k_slot_bytes = std::size_t(1) << 20;

Pieces make_pieces(tela::Pinned& host, int count) {
  std::mt19937_64 rng(42);
  for (std::size_t i = 0; i < host.size() / 8; ++i)
    reinterpret_cast<std::uint64_t*>(host.data())[i] = rng();
  Pieces pieces;
  pieces.slot_bytes = k_slot_bytes;
  for (int p = 0; p < count; ++p) {
    const std::size_t off = std::size_t(p % 8) * k_slot_bytes;
    pieces.copies.push_back({Copy{host.data() + off, 0, k_slot_bytes}});
  }
  return pieces;
}

void check_multi_block_dual_lease() {
  constexpr int k_blocks = 6;
  constexpr int k_pieces = k_blocks * 4;
  tela::Pinned host(8 * k_slot_bytes);
  const Pieces pieces = make_pieces(host, k_pieces);

  tela::Arena arena;
  arena.resize(2 * k_slot_bytes);
  auto* dev = static_cast<std::byte*>(arena.at(0));
  auto stream = tela::gpu::Stream::create(false, true);

  tela::Pinned verify_a(k_slot_bytes), verify_b(k_slot_bytes);
  {
    Ring ring(pieces, 2, dev, stream);
    for (int blk = 0; blk < k_blocks; ++blk) {
      const int p = blk * 4;
      {
        auto g0 = ring.lease(p + 0);
        CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), g0.ptr, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::memcmp(verify_a.data(), pieces.copies[p + 0][0].host, k_slot_bytes) == 0, "p0 mismatch");
      }
      {
        auto g1 = ring.lease(p + 1);
        CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), g1.ptr, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::memcmp(verify_a.data(), pieces.copies[p + 1][0].host, k_slot_bytes) == 0, "p1 mismatch");
      }
      {
        auto g23 = ring.lease_pair(p + 2, p + 3);
        require(g23.first != nullptr && g23.second != nullptr && g23.first != g23.second,
                "dual lease must return two distinct slots");
        CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), g23.first, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(verify_b.data(), g23.second, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::memcmp(verify_a.data(), pieces.copies[p + 2][0].host, k_slot_bytes) == 0, "p2 mismatch");
        require(std::memcmp(verify_b.data(), pieces.copies[p + 3][0].host, k_slot_bytes) == 0, "p3 mismatch");
        Ring::DualGuard moved = std::move(g23);
        require(g23.first == nullptr && g23.second == nullptr, "moved-from DualGuard must be empty");
        moved.release();
      }
    }
  }
}

struct RingFixture {
  tela::Pinned host;
  Pieces pieces;
  tela::Arena arena;
  tela::gpu::Stream stream;
  explicit RingFixture(int n) : host(8 * k_slot_bytes), pieces(make_pieces(host, n)), stream(false, true) {
    arena.resize(2 * k_slot_bytes);
  }
  Ring make_ring() { return Ring(pieces, 2, static_cast<std::byte*>(arena.at(0)), stream); }
};

void check_exception_inside_scope_fifo_unwind() {
  RingFixture fx(6);
  Ring ring = fx.make_ring();
  bool caught = false;
  try {
    auto g = ring.lease_pair(0, 1);
    require(g.first != nullptr && g.second != nullptr, "acquired pair before throw");
    throw std::runtime_error("forced_body_throw");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "body exception must propagate");

  auto g2 = ring.lease(2);
  require(g2.ptr != nullptr, "subsequent acquire after FIFO unwind must succeed");
  g2.release();
  auto g34 = ring.lease_pair(3, 4);
  g34.release();
  auto g5 = ring.lease(5);
  g5.release();
}

void check_partial_acquire_rollback() {
  RingFixture fx(3);
  Ring ring = fx.make_ring();
  bool threw = false;
  try {
    auto bad = ring.lease_pair(0, 99);
    (void)bad;
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "out-of-range p1 must throw after acquiring p0");
  auto g1 = ring.lease(1);
  require(g1.ptr != nullptr, "p0 rollback must allow subsequent piece 1 acquire");
  g1.release();
  auto g2 = ring.lease(2);
  g2.release();
}

}

int main() {
  return test_gpu::run("ring_dual_lease", [] {
    test_gpu::VramScope vram;
    check_multi_block_dual_lease();
    check_exception_inside_scope_fifo_unwind();
    check_partial_acquire_rollback();
    vram.check_clean("ring_dual_lease");
  });
}
