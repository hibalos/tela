#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "common/gpu_support.h"
#include "core/check.h"
#include "models/h3/config.h"
#include "models/h3/kernels/dit_embed.h"

namespace {

using check::require;
using test_gpu::DeviceBuf;
using bf16 = __nv_bfloat16;
namespace embed = tela::embed;
constexpr int hidden = tela::model::hidden;

float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

std::vector<bf16> random_rows(int rows, float scale, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.f, scale);
  std::vector<bf16> out(std::size_t(rows) * hidden);
  for (bf16& v : out) v = __float2bfloat16(normal(rng));
  return out;
}

std::size_t mismatches(const std::vector<bf16>& got, const std::vector<float>& want) {
  std::size_t bad = 0;
  for (std::size_t i = 0; i < want.size(); ++i) bad += __bfloat162float(got[i]) != want[i];
  return bad;
}

void test_add_control_skip(std::mt19937& rng) {
  std::normal_distribution<float> normal(0.f, 0.5f);
  std::vector<float> bias(hidden);
  for (float& b : bias) b = normal(rng);
  const DeviceBuf<float> d_bias(bias);
  for (const int rows : {1, 3, 37, 4097}) {
    for (const float scale : {1.f, 1.5f, 0.f}) {
      const std::vector<bf16> skip = random_rows(rows, 2.f, rng), base = random_rows(rows, 8.f, rng);
      std::vector<float> want(skip.size());
      for (std::size_t i = 0; i < want.size(); ++i) {
        const float hint = round_bf16(round_bf16(__bfloat162float(skip[i]) + bias[i % hidden]) * scale);
        want[i] = round_bf16(__bfloat162float(base[i]) + hint);
      }
      const DeviceBuf<bf16> d_skip(skip), d_base(base), d_out(skip.size());
      embed::add_control_skip(d_skip.ptr, d_bias.ptr, scale, d_base.ptr, rows, d_out.ptr, nullptr);
      embed::add_control_skip(d_skip.ptr, d_bias.ptr, scale, d_base.ptr, rows, d_base.ptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const std::size_t out_of_place = mismatches(d_out.download(), want), in_place = mismatches(d_base.download(), want);
      std::printf("add_control_skip rows=%-5d scale=%.1f: %zu / %zu out-of-place and %zu in-place values differ from the host\n",
                  rows, scale, out_of_place, want.size(), in_place);
      require(out_of_place == 0 && in_place == 0, "add_control_skip must match the host BF16 rounding sequence bit for bit");
    }
  }
  const DeviceBuf<bf16> d_rows(static_cast<std::size_t>(hidden) * 3);
  require(!check::error_of([&] { embed::add_control_skip(d_rows.ptr, d_bias.ptr, 1.f, d_rows.ptr, 1, d_rows.ptr, nullptr); }).empty(),
          "add_control_skip refuses to overwrite its skip input");
  require(!check::error_of([&] {
             embed::add_control_skip(d_rows.ptr, d_bias.ptr, 1.f, d_rows.ptr + hidden, 2, d_rows.ptr + hidden, nullptr);
           }).empty(),
          "add_control_skip refuses a partially overlapping skip/out interval");
  require(!check::error_of([&] {
             embed::add_control_skip(d_rows.ptr + 1, d_bias.ptr, 1.f, d_rows.ptr + hidden, 1, d_rows.ptr + hidden, nullptr);
           }).empty(),
          "add_control_skip refuses misaligned uint4 pointers");
  require(!check::error_of([&] { embed::add_control_skip(d_rows.ptr, d_bias.ptr, 1.f, d_rows.ptr, 0, d_rows.ptr, nullptr); }).empty(),
          "add_control_skip refuses an empty row range");
  require(!check::error_of([&] { embed::broadcast(d_bias.ptr, 1, d_rows.ptr + 1, nullptr); }).empty(),
          "broadcast refuses misaligned uint4 output pointer");
}

void test_broadcast(std::mt19937& rng) {
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> bias(hidden);
  for (float& b : bias) b = normal(rng);
  const DeviceBuf<float> d_bias(bias);
  for (const int rows : {1, 16, 1031}) {
    const DeviceBuf<bf16> d_out(std::size_t(rows) * hidden);
    embed::broadcast(d_bias.ptr, rows, d_out.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> want(std::size_t(rows) * hidden);
    for (std::size_t i = 0; i < want.size(); ++i) want[i] = round_bf16(bias[i % hidden]);
    const std::size_t bad = mismatches(d_out.download(), want);
    std::printf("broadcast rows=%-5d: %zu / %zu values differ from the host\n", rows, bad, want.size());
    require(bad == 0, "broadcast writes the BF16-rounded bias into every row");
  }
}

}  // namespace

int main() {
  return test_gpu::run("kernels_controlnet", [] {
    std::mt19937 rng(126);
    test_add_control_skip(rng);
    test_broadcast(rng);
  });
}
