#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "plan/cache.h"
#include "plan/plan.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using check::require;

__device__ __forceinline__ std::uint32_t hash_u32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void fill_pattern_kernel(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < words; i += stride) out[i] = hash_u32(std::uint32_t(i) ^ (seed * 0x9e3779b9u));
}

__global__ void check_pattern_kernel(const std::uint32_t* in, std::size_t words, std::uint32_t seed,
                                     unsigned* errors) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  unsigned bad = 0;
  for (std::size_t i = idx; i < words; i += stride)
    bad += in[i] != hash_u32(std::uint32_t(i) ^ (seed * 0x9e3779b9u));
  if (bad) atomicAdd(errors, bad);
}

void test_store_boundary_war_race() {
  auto compute = gpu::Stream::create(true);
  constexpr int k_blocks = 8, k_reusable = 4096, k_heads = 16, k_head_dim = 128, k_hidden = 5376;
  const std::size_t ring_bytes = plan::ReuseCache::slot_bytes(k_reusable, k_heads, k_head_dim);
  const std::size_t h_elems = std::size_t(k_reusable) * k_hidden;
  const std::size_t h_words = (h_elems * sizeof(__nv_bfloat16)) / sizeof(std::uint32_t);

  test_gpu::DeviceBuf<std::byte> ring_dev(ring_bytes);
  test_gpu::DeviceBuf<__nv_bfloat16> h_dev(h_elems), h_out(h_elems);
  test_gpu::DeviceBuf<unsigned> err_dev(1);

  plan::ReuseCache cache;
  cache.prepare(k_blocks, k_reusable, k_heads, k_head_dim, k_hidden, ring_dev.ptr, compute);
  CUDA_CHECK(cudaMemsetAsync(err_dev.ptr, 0, sizeof(unsigned), compute));

  constexpr int k_iters = 50;
  for (int i = 0; i < k_iters; ++i) {
    const std::uint32_t seed = 0x1000u + std::uint32_t(i);
    fill_pattern_kernel<<<256, 256, 0, compute>>>(reinterpret_cast<std::uint32_t*>(h_dev.ptr), h_words, seed);
    CUDA_CHECK(cudaGetLastError());
    cache.store_boundary(h_dev.ptr, compute);
    fill_pattern_kernel<<<256, 256, 0, compute>>>(reinterpret_cast<std::uint32_t*>(h_dev.ptr), h_words,
                                                  seed ^ 0xdeadbeefu);
    CUDA_CHECK(cudaGetLastError());
    cache.load_boundary(h_out.ptr, compute);
    check_pattern_kernel<<<256, 256, 0, compute>>>(reinterpret_cast<const std::uint32_t*>(h_out.ptr), h_words, seed,
                                                   err_dev.ptr);
    CUDA_CHECK(cudaGetLastError());
  }
  unsigned errs = 0;
  CUDA_CHECK(cudaMemcpyAsync(&errs, err_dev.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, compute));
  CUDA_CHECK(cudaStreamSynchronize(compute));
  std::printf("  [PASS] store_boundary_war_race iters=%d words=%zu errors=%u\n", k_iters, h_words, errs);
  require(errs == 0, "ReuseCache::store_boundary WAR race corrupted host_h: " + std::to_string(errs) + " words");
}

void test_adaptive_fallback_without_ab() {
  auto compute = gpu::Stream::create(true);
  constexpr int k_blocks = 50, k_rows = 128, k_tail = 64, k_heads = 4, k_head_dim = 128, k_hidden = 256;
  plan::Layout lay;
  lay.rows = k_rows;
  lay.reusable_begin = k_tail;
  lay.segments = {{0, k_tail, false}, {k_tail, k_rows, false}};
  lay.engine_row.resize(k_rows);
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);

  plan::Settings sc;
  require(plan::set(sc, "step-cache", "reuse", k_blocks) && sc.reuse_adaptive, "adaptive reuse setup");
  const plan::ModelDims dims{k_blocks, k_heads, k_head_dim, k_hidden};

  plan::Resources res = plan::open(sc);
  test_gpu::DeviceBuf<std::byte> state_dev(plan::state_bytes(sc, lay, dims));
  plan::begin(sc, lay, dims, res, state_dev.ptr, compute, false);
  plan::release_caches(res);
  res.cache->prepare(36, k_rows - k_tail, k_heads, k_head_dim, k_hidden,
                     state_dev.ptr + round_up(plan::dense_state_bytes(lay, k_heads), std::size_t(256)), compute);

  const std::size_t qkv_elems = std::size_t(k_rows) * 3 * k_heads * k_head_dim;
  test_gpu::DeviceBuf<__nv_bfloat16> h_dev(std::size_t(k_rows) * k_hidden);
  test_gpu::DeviceBuf<__nv_bfloat16> qkv_dev(qkv_elems);
  const test_gpu::DeviceBuf<__nv_bfloat16> k_norm_dev(
      std::vector<__nv_bfloat16>(k_head_dim, __float2bfloat16_rn(1.0f)));
  const test_gpu::DeviceBuf<__nv_bfloat16> rope_dev(
      std::vector<__nv_bfloat16>(std::size_t(k_rows) * 192, __float2bfloat16_rn(0.0f)));
  CUDA_CHECK(cudaMemsetAsync(h_dev.ptr, 0, h_dev.bytes(), compute));
  CUDA_CHECK(cudaMemsetAsync(qkv_dev.ptr, 0, qkv_dev.bytes(), compute));

  attn::Args args{};
  args.qkv = qkv_dev.ptr;
  args.k_norm = k_norm_dev.ptr;
  args.rope = rope_dev.ptr;
  args.eps = 1e-6f;
  args.rows = k_rows;
  args.heads = k_heads;

  for (int blk = 0; blk < k_blocks; ++blk) {
    const plan::Position at{0, 6, blk, k_blocks, &lay};
    const attn::Rows rows = plan::begin_block(sc, at, res, state_dev.ptr, h_dev.ptr, compute);
    if (blk < 36) {
      require(rows.reuse == attn::Reuse::store && rows.active_rows == k_rows,
              "step 0 block " + std::to_string(blk) + " must store");
      const std::vector<__nv_bfloat16> blk_qkv(qkv_elems, __float2bfloat16_rn(float(blk + 1) * 0.25f));
      CUDA_CHECK(cudaMemcpyAsync(qkv_dev.ptr, blk_qkv.data(), qkv_dev.bytes(), cudaMemcpyHostToDevice, compute));
    } else {
      require(rows.reuse == attn::Reuse::none && rows.active_rows == k_rows,
              "step 0 block " + std::to_string(blk) + " must be none");
    }
    (void)plan::make(sc, at, rows, args, res, state_dev.ptr, nullptr, compute);
  }
  CUDA_CHECK(cudaStreamSynchronize(compute));

  for (int blk = 0; blk < k_blocks; ++blk) {
    const plan::Position at{1, 6, blk, k_blocks, &lay};
    const attn::Rows rows = plan::begin_block(sc, at, res, state_dev.ptr, h_dev.ptr, compute);
    if (blk < 36) {
      require(rows.reuse == attn::Reuse::load && rows.active_rows == k_tail,
              "step 1 without AdaptiveBoundary must promote block " + std::to_string(blk) + " to Reuse::load");
    } else {
      require(rows.reuse == attn::Reuse::none && rows.active_rows == k_rows,
              "step 1 block " + std::to_string(blk) + " past eff_max=36 must be Reuse::none");
    }
    CUDA_CHECK(cudaMemsetAsync(qkv_dev.ptr, 0, qkv_dev.bytes(), compute));
    (void)plan::make(sc, at, rows, args, res, state_dev.ptr, nullptr, compute);
    if (blk == 24 || blk == 35) {
      CUDA_CHECK(cudaStreamSynchronize(compute));
      const auto got_qkv = qkv_dev.download();
      const std::size_t v_off =
          std::size_t(k_tail) * 3 * k_heads * k_head_dim + 2 * std::size_t(k_heads) * k_head_dim;
      const float v0 = __bfloat162float(got_qkv[v_off]);
      const float want = float(blk + 1) * 0.25f;
      require(std::fabs(v0 - want) < 0.15f,
              "block " + std::to_string(blk) + " KV prefetch read stale slot (got=" + std::to_string(v0) +
                  " want=" + std::to_string(want) + ")");
    }
  }
  plan::close(res);
  CUDA_CHECK(cudaStreamSynchronize(compute));
  std::printf("  [PASS] adaptive_fallback_without_ab promoted blocks 0..35 & prefetched block 24 cleanly\n");
}

}

int main() {
  return test_gpu::run("plan_cache_war", [] {
    test_store_boundary_war_race();
    test_adaptive_fallback_without_ab();
  });
}
