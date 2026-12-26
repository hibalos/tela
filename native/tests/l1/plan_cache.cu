#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/h3/config.h"
#include "plan/cache.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace tela;

namespace {

constexpr int blocks = 30;
constexpr int reusable_rows = 6440;  // 0.92 MP crush tail (guide 5280 + sheet 918 + ref_audio 242)
constexpr int heads = model::heads;
constexpr double compute_ms = 226.0;

__device__ __forceinline__ std::uint32_t hash_u32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void fill_pattern(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < words; i += stride) out[i] = hash_u32(std::uint32_t(i) ^ (seed * 0x9e3779b9u));
}

__global__ void check_pattern(const std::uint32_t* in, std::size_t words, std::uint32_t seed, unsigned* errors) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  unsigned bad = 0;
  for (std::size_t i = idx; i < words; i += stride)
    bad += in[i] != hash_u32(std::uint32_t(i) ^ (seed * 0x9e3779b9u));
  if (bad) atomicAdd(errors, bad);
}

// Spins one block on clock64() so it holds the compute stream busy for a fixed duration without competing for
// PCIe or DRAM bandwidth, matching the overlap test specification in plan-2-kv-cache.md.
__global__ void busy_wait(long long cycles) {
  const long long start = clock64();
  while (clock64() - start < cycles) {
  }
}

double measure_stream_ms(cudaStream_t stream, auto&& work) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a, stream));
  work();
  CUDA_CHECK(cudaEventRecord(b, stream));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return double(ms);
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("plan_cache", [&] {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    auto compute = gpu::Stream::create();

    const std::size_t ring_bytes = plan::ReuseCache::slot_bytes(reusable_rows, heads, model::head_dim);
    const std::size_t h_bytes = std::size_t(reusable_rows) * model::hidden * sizeof(__nv_bfloat16);
    test_gpu::DeviceBuf<std::byte> ring_dev(ring_bytes);
    test_gpu::DeviceBuf<__nv_bfloat16> h_dev(std::size_t(reusable_rows) * model::hidden);
    test_gpu::DeviceBuf<unsigned> err_dev(1);

    plan::ReuseCache cache;
    cache.prepare(blocks, reusable_rows, heads, model::head_dim, model::hidden, ring_dev.ptr, compute);
    const std::size_t kv_words = cache.copy_bytes() / sizeof(std::uint32_t);
    const std::size_t h_words = h_bytes / sizeof(std::uint32_t);

    CUDA_CHECK(cudaMemsetAsync(err_dev.ptr, 0, sizeof(unsigned), compute));
    check_pattern<<<1, 32, 0, compute>>>(reinterpret_cast<const std::uint32_t*>(ring_dev.ptr), 1, 0u, err_dev.ptr);
    CUDA_CHECK(cudaStreamSynchronize(compute));

    for (int b = 0; b < blocks; ++b) {
      __nv_bfloat16* slot = cache.acquire_store(b, compute);
      fill_pattern<<<256, 256, 0, compute>>>(reinterpret_cast<std::uint32_t*>(slot), kv_words, std::uint32_t(b + 1));
      CUDA_CHECK(cudaGetLastError());
      cache.commit_store(b, compute);
    }
    fill_pattern<<<256, 256, 0, compute>>>(reinterpret_cast<std::uint32_t*>(h_dev.ptr), h_words, 0x12345678u);
    CUDA_CHECK(cudaGetLastError());
    cache.store_boundary(h_dev.ptr, compute);
    CUDA_CHECK(cudaStreamSynchronize(compute));
    CUDA_CHECK(cudaStreamSynchronize(cache.copy_stream()));

    CUDA_CHECK(cudaMemsetAsync(ring_dev.ptr, 0, ring_bytes, compute));
    CUDA_CHECK(cudaMemsetAsync(err_dev.ptr, 0, sizeof(unsigned), compute));
    const double h2d_ms = measure_stream_ms(compute, [&] {
      cache.begin_load_step(compute);
      for (int b = 0; b < blocks; ++b) {
        const __nv_bfloat16* slot = cache.acquire_load(b, compute);
        check_pattern<<<256, 256, 0, compute>>>(reinterpret_cast<const std::uint32_t*>(slot), kv_words,
                                                std::uint32_t(b + 1), err_dev.ptr);
        CUDA_CHECK(cudaGetLastError());
        cache.release_load(b, compute);
      }
    });
    unsigned fast_errors = 0;
    CUDA_CHECK(cudaMemcpyAsync(&fast_errors, err_dev.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, compute));
    CUDA_CHECK(cudaStreamSynchronize(compute));
    CUDA_CHECK(cudaStreamSynchronize(cache.copy_stream()));
    check::require(fast_errors == 0,
                   "back-to-back load bit-exact check failed: " + std::to_string(fast_errors) + " mismatched words");
    const double total_gb = double(blocks) * double(cache.copy_bytes()) / 1e9;
    const double h2d_gbps = total_gb / (h2d_ms / 1e3);

    long long cycles = 200'000'000LL;
    busy_wait<<<1, 1, 0, compute>>>(cycles);
    CUDA_CHECK(cudaStreamSynchronize(compute));
    const double probe_ms = measure_stream_ms(compute, [&] { busy_wait<<<1, 1, 0, compute>>>(cycles); });
    cycles = static_cast<long long>(double(cycles) * (compute_ms / probe_ms));

    const double base_ms = measure_stream_ms(compute, [&] {
      for (int b = 0; b < blocks; ++b) {
        busy_wait<<<1, 1, 0, compute>>>(cycles);
      }
    });

    CUDA_CHECK(cudaMemsetAsync(ring_dev.ptr, 0, ring_bytes, compute));
    CUDA_CHECK(cudaMemsetAsync(h_dev.ptr, 0, h_bytes, compute));
    CUDA_CHECK(cudaMemsetAsync(err_dev.ptr, 0, sizeof(unsigned), compute));
    const double overlap_ms = measure_stream_ms(compute, [&] {
      cache.begin_load_step(compute);
      for (int b = 0; b < blocks; ++b) {
        const __nv_bfloat16* slot = cache.acquire_load(b, compute);
        check_pattern<<<256, 256, 0, compute>>>(reinterpret_cast<const std::uint32_t*>(slot), kv_words,
                                                std::uint32_t(b + 1), err_dev.ptr);
        CUDA_CHECK(cudaGetLastError());
        cache.release_load(b, compute);
        busy_wait<<<1, 1, 0, compute>>>(cycles);
      }
    });
    cache.load_boundary(h_dev.ptr, compute);
    check_pattern<<<256, 256, 0, compute>>>(reinterpret_cast<const std::uint32_t*>(h_dev.ptr), h_words, 0x12345678u,
                                            err_dev.ptr);
    CUDA_CHECK(cudaGetLastError());
    unsigned errors = 0;
    CUDA_CHECK(cudaMemcpyAsync(&errors, err_dev.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, compute));
    CUDA_CHECK(cudaStreamSynchronize(compute));
    CUDA_CHECK(cudaStreamSynchronize(cache.copy_stream()));

    const double overhead_pct = (overlap_ms - base_ms) / base_ms * 100.0;
    std::printf("plan_cache: %d blocks x %.2f MiB (ring %.2f MiB, host %.2f GiB), H2D %.2f GB/s (%.1f ms), "
                "compute %.1f ms, overlapped %.1f ms (overhead %+.2f%%), errors=%u\n",
                blocks, double(cache.copy_bytes()) / (1024.0 * 1024.0), double(ring_bytes) / (1024.0 * 1024.0),
                double(cache.host_bytes()) / (1024.0 * 1024.0 * 1024.0), h2d_gbps, h2d_ms, base_ms, overlap_ms,
                overhead_pct, errors);

    check::require(errors == 0, "overlapped bit-exact check failed: " + std::to_string(errors) + " mismatched words");
    if (bench)
      check::require(overhead_pct <= 2.0,
                     "prefetch overhead " + std::to_string(overhead_pct) + "% exceeded 2.0% bar");
  });
}
