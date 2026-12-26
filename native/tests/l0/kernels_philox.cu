#include "common/test_support.h"
#include "core/check.h"
#include "core/sha256.h"
#include "kernels/common/philox.cuh"
#include "common/gpu_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using check::require;
using test_gpu::DeviceBuf;

std::uint64_t refiner_frame_seed(std::uint64_t seed, int frame_idx) {
  const std::string key = "astra-windowed-refiner-v1:" + std::to_string(seed) + ":" + std::to_string(frame_idx);
  const auto digest = tela::Sha256::bytes(key.data(), key.size());
  std::uint64_t raw = 0;
  for (int i = 0; i < 8; ++i) raw |= static_cast<std::uint64_t>(digest[i]) << (8 * i);
  return raw & ((std::uint64_t{1} << 63) - 1u);
}

float2 box_muller_host(std::uint32_t x, std::uint32_t y) {
  constexpr float k_inv = 2.3283064e-10f;
  constexpr float k_inv_2pi = 2.3283064e-10f * 6.2831855f;
  const float u = static_cast<float>(x) * k_inv + (k_inv * 0.5f);
  const float v = static_cast<float>(y) * k_inv_2pi + (k_inv_2pi * 0.5f);
  const float s = std::sqrt(-2.0f * std::log(u));
  return make_float2(std::sin(v) * s, std::cos(v) * s);
}

std::vector<float> pytorch_philox_cpu_oracle(std::size_t count, std::uint64_t seed, std::uint64_t offset,
                                             std::uint64_t grid_x) {
  std::vector<float> out(count, 0.0f);
  if (count == 0) return out;
  constexpr std::uint64_t k_block = 256;
  const std::uint64_t stride = grid_x * k_block;
  const std::uint64_t step = stride * 4u;
  const std::uint64_t rounded = ((static_cast<std::uint64_t>(count) - 1u) / step + 1u) * step;
  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
  const std::uint32_t phase = static_cast<std::uint32_t>(offset & 3u);

  for (std::uint64_t idx = 0; idx < stride; ++idx) {
    uint4 ctr = make_uint4(0u, 0u, static_cast<std::uint32_t>(idx), static_cast<std::uint32_t>(idx >> 32));
    tela::kernels::detail::philox_add_ctr(ctr, offset >> 2);
    uint4 cur = tela::kernels::detail::philox4x32_10_eval(ctr, key);
    for (std::uint64_t linear = idx; linear < rounded; linear += step) {
      uint4 words = cur;
      const bool need_next = (phase != 0u) || (linear + step < rounded);
      uint4 nxt{};
      if (need_next) {
        tela::kernels::detail::philox_add_ctr(ctr, 1u);
        nxt = tela::kernels::detail::philox4x32_10_eval(ctr, key);
      }
      if (phase == 1u) words = make_uint4(cur.y, cur.z, cur.w, nxt.x);
      else if (phase == 2u) words = make_uint4(cur.z, cur.w, nxt.x, nxt.y);
      else if (phase == 3u) words = make_uint4(cur.w, nxt.x, nxt.y, nxt.z);
      cur = nxt;

      const float2 a = box_muller_host(words.x, words.y);
      const float2 b = box_muller_host(words.z, words.w);
      if (linear < count) out[linear] = a.x;
      if (linear + stride < count) out[linear + stride] = a.y;
      if (linear + stride * 2u < count) out[linear + stride * 2u] = b.x;
      if (linear + stride * 3u < count) out[linear + stride * 3u] = b.y;
    }
  }
  return out;
}

}  // namespace

int main() {
  return test_gpu::run("vidu_philox_parity", [] {
    test_gpu::VramScope vram;

    const uint4 kat = tela::kernels::detail::philox4x32_10_eval(make_uint4(0u, 0u, 0u, 0u), make_uint2(0u, 0u));
    require(kat.x == 0x6627e8d5u && kat.y == 0xe169c58du && kat.z == 0xbc57ac4cu && kat.w == 0x9b00dbd8u,
            "Philox4x32-10 zero-key/counter KAT mismatch");

    constexpr std::uint64_t k_expected_seeds[3] = {
        0x482e22569f64081dULL,
        0x0f78715431d9a16dULL,
        0x61684e2028ed2c5dULL,
    };
    constexpr std::size_t k_probe_idx[6] = {0, 1, 255, 256, 1024, 196607};
    constexpr float k_frozen_golden[3][6] = {
        {-0.74078792f, -0.59821552f, 1.72075152f, -3.04536033f, 1.09503341f, -1.31851470f},
        {0.40818727f, -0.23300174f, 0.56991524f, -0.39724654f, -0.51358891f, 0.49266231f},
        {0.37365571f, -0.54826623f, -0.16985452f, -0.38951024f, 0.42537838f, -1.05261910f},
    };

    constexpr std::size_t k_frame_elems = std::size_t{48} * 64u * 64u;
    constexpr int k_frames = 3;
    const std::uint64_t frame_grid = tela::kernels::philox_grid_x(k_frame_elems);

    {
      DeviceBuf<float> d_frames(k_frames * k_frame_elems);
    for (int f = 0; f < k_frames; ++f) {
      const std::uint64_t frame_seed = refiner_frame_seed(42ULL, f);
      require(frame_seed == k_expected_seeds[f], "Sha256 refiner frame seed mismatch");
      tela::kernels::fill_normal_philox(d_frames.ptr + f * k_frame_elems, k_frame_elems, frame_seed, 0ULL, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto all_frames = d_frames.download();

    for (int f = 0; f < k_frames; ++f) {
      const auto oracle = pytorch_philox_cpu_oracle(k_frame_elems, k_expected_seeds[f], 0ULL, frame_grid);
      float max_abs = 0.0f;
      double sum = 0.0;
      double sum_sq = 0.0;
      for (std::size_t i = 0; i < k_frame_elems; ++i) {
        const float got = all_frames[f * k_frame_elems + i];
        require(std::isfinite(got), "fill_normal_philox produced non-finite value");
        max_abs = std::max(max_abs, std::fabs(got - oracle[i]));
        sum += got;
        sum_sq += static_cast<double>(got) * got;
      }
      const double mean = sum / static_cast<double>(k_frame_elems);
      const double var = sum_sq / static_cast<double>(k_frame_elems) - mean * mean;
      require(max_abs <= 5e-6f, "fill_normal_philox frame oracle max_abs > 5e-6");
      require(std::fabs(mean) < 0.02 && std::fabs(std::sqrt(var) - 1.0) < 0.02,
              "fill_normal_philox frame N(0,1) moments out of range");

      if (frame_grid >= 768u) {
        for (int p = 0; p < 6; ++p) {
          const float got = all_frames[f * k_frame_elems + k_probe_idx[p]];
          require(std::fabs(got - k_frozen_golden[f][p]) <= 1e-6f, "frozen PyTorch CUDA golden mismatch");
        }
      }
      std::printf("  frame=%d seed=0x%016llx max_abs=%.2e mean=%.4f std=%.4f\n", f,
                  static_cast<unsigned long long>(k_expected_seeds[f]), max_abs, mean, std::sqrt(var));
    }

    const std::size_t multi_count = std::size_t{k_frames} * k_frame_elems;
    DeviceBuf<float> d_multi(multi_count);
    for (std::uint64_t off : {0ULL, 4ULL, 1ULL, 3ULL, 12ULL}) {
      tela::kernels::fill_normal_philox(d_multi.ptr, multi_count, 0x123456789ABCDEF0ULL, off, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto got = d_multi.download();
      const auto oracle =
          pytorch_philox_cpu_oracle(multi_count, 0x123456789ABCDEF0ULL, off, tela::kernels::philox_grid_x(multi_count));
      float max_abs = 0.0f;
      for (std::size_t i = 0; i < multi_count; ++i) max_abs = std::max(max_abs, std::fabs(got[i] - oracle[i]));
      require(max_abs <= 5e-6f, "fill_normal_philox multi-iter/offset parity failed");
    }

    for (std::size_t edge : {std::size_t{1}, std::size_t{7}, std::size_t{255}, std::size_t{257}, std::size_t{1025}}) {
      DeviceBuf<float> d_edge(edge);
      tela::kernels::fill_normal_philox(d_edge.ptr, edge, 999ULL, 0ULL, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto got = d_edge.download();
      const auto oracle = pytorch_philox_cpu_oracle(edge, 999ULL, 0ULL, tela::kernels::philox_grid_x(edge));
      for (std::size_t i = 0; i < edge; ++i) {
        require(std::fabs(got[i] - oracle[i]) <= 5e-6f, "fill_normal_philox edge count parity failed");
      }
    }

    tela::kernels::fill_normal_philox(nullptr, 0, 0ULL, 0ULL, 0);
      require(!check::error_of([] { tela::kernels::fill_normal_philox(nullptr, 16, 0ULL, 0ULL, 0); }).empty(),
              "fill_normal_philox must reject null out for count > 0");
    }
    vram.check_clean("kernels_philox");
  });
}
