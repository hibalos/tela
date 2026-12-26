#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/norm/norm.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using bf16 = __nv_bfloat16;

constexpr int width = 5376, curve_dim = 8, tables = 6;
constexpr float eps = 1e-5f;
constexpr const char* names[tables] = {"shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"};

template <class T>
std::vector<T> read(const Safetensors& file, const std::string& name, Dtype dtype) {
  const TensorView& view = file.at(name);
  require(view.dtype == dtype, name + ": unexpected dtype");
  std::vector<T> out(view.bytes / sizeof(T));
  std::memcpy(out.data(), view.data, view.bytes);
  return out;
}

template <class T>
T* upload(const std::vector<T>& host) {
  T* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

template <class T>
std::vector<T> download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

double value(bf16 v) { return double(__bfloat162float(v)); }

void report(const std::string& what, double to_golden, double bar, double ours_to_oracle, double golden_to_oracle) {
  std::printf("  %-26s to golden %.3e (bar %.3e)  to FP64: ours %.3e, golden %.3e\n", what.c_str(), to_golden, bar,
              ours_to_oracle, golden_to_oracle);
  require(to_golden <= bar, what + ": over the spread");
  require(ours_to_oracle <= golden_to_oracle, what + ": farther from the oracle than the golden");
}

struct Golden {
  const Safetensors& ops;
  std::string block;
  std::vector<float> table[tables];
  std::vector<norm::Range> ranges;
  float* d_table[tables];
  norm::Range* d_ranges;
  double bar;

  std::vector<bf16> tensor(const std::string& name) const { return read<bf16>(ops, block + "." + name, Dtype::bf16); }
};

std::vector<double> oracle_modulate(const Golden& g, const std::vector<bf16>& x, const std::vector<bf16>& weight, int shift, int scale) {
  std::vector<double> out(x.size());
  for (const norm::Range& range : g.ranges)
    for (int row = range.begin; row < range.end; ++row) {
      const bf16* in = &x[std::size_t(row) * width];
      double sum = 0;
      for (int i = 0; i < width; ++i) sum += value(in[i]) * value(in[i]);
      const double inverse = 1.0 / std::sqrt(sum / width + double(eps));
      for (int i = 0; i < width; ++i)
        out[std::size_t(row) * width + i] = value(in[i]) * inverse * value(weight[i]) *
                                              (1.0 + g.table[scale][std::size_t(range.mod) * width + i]) + g.table[shift][std::size_t(range.mod) * width + i];
    }
  return out;
}

std::vector<double> oracle_gate(const Golden& g, const std::vector<bf16>& x, const std::vector<bf16>& y, int gate) {
  std::vector<double> out(x.size());
  for (const norm::Range& range : g.ranges)
    for (std::size_t i = std::size_t(range.begin) * width; i < std::size_t(range.end) * width; ++i)
      out[i] = value(x[i]) + value(y[i]) * g.table[gate][std::size_t(range.mod) * width + i % width];
  return out;
}

void check_modulate(const Golden& g, const std::string& what, const std::vector<bf16>& x, const std::vector<bf16>& weight,
                    int shift, int scale, const std::vector<bf16>& golden) {
  bf16 *d_x = upload(x), *d_weight = upload(weight), *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, x.size() * sizeof(bf16)));
  norm::modulate(d_x, d_weight, eps, g.d_table[shift], g.d_table[scale], width, g.d_ranges, int(g.ranges.size()), width, d_out, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<bf16> got = download(d_out, x.size());
  const std::vector<double> oracle = oracle_modulate(g, x, weight, shift, scale);
  report(what, check::rel_l2(got, golden), g.bar, check::rel_l2(got, oracle), check::rel_l2(golden, oracle));
  for (bf16* p : {d_x, d_weight, d_out}) CUDA_CHECK(cudaFree(p));
}

void check_gate(const Golden& g, const std::string& what, const std::vector<bf16>& x, const std::vector<bf16>& y, int gate,
                const std::vector<bf16>& golden) {
  bf16 *d_x = upload(x), *d_y = upload(y);
  norm::gate(d_x, d_y, g.d_table[gate], width, g.d_ranges, int(g.ranges.size()), width, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<bf16> got = download(d_x, x.size());
  const std::vector<double> oracle = oracle_gate(g, x, y, gate);
  report(what, check::rel_l2(got, golden), g.bar, check::rel_l2(got, oracle), check::rel_l2(golden, oracle));
  CUDA_CHECK(cudaFree(d_x)), CUDA_CHECK(cudaFree(d_y));
}

void check_project(const Golden& g, const Safetensors& checkpoint, const std::vector<float>& curve, int block) {
  const std::string prefix = "model.diffusion_model.blocks." + std::to_string(block) + ".adaln_proj.linear.";
  const std::vector<bf16> w = read<bf16>(checkpoint, prefix + "weight", Dtype::bf16);
  const std::vector<__half> half_bias = read<__half>(checkpoint, prefix + "bias", Dtype::f16);
  const int n = int(curve.size() / curve_dim), outputs = int(w.size() / curve_dim);
  require(outputs == 3 * tables * width, "the AdaLN weight is not [3 * 6 * 5376, 8]");
  float* d_curve = upload(curve);
  bf16* d_w = upload(w);
  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, std::size_t(n) * outputs * sizeof(float)));
  for (const bool is_reference_bias : {true, false}) {
    std::vector<float> bias;
    for (__half h : half_bias) bias.push_back(is_reference_bias ? __bfloat162float(__float2bfloat16_rn(__half2float(h))) : __half2float(h));
    float* d_bias = upload(bias);
    norm::project_adaln(d_curve, n, d_w, d_bias, outputs, d_out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got = download(d_out, std::size_t(n) * outputs);
    for (int k = 0; k < tables; ++k) {
      std::vector<float> ours(std::size_t(3 * n) * width);
      std::vector<double> oracle(ours.size());
      for (int m = 0; m < 3 * n; ++m)
        for (int j = 0; j < width; ++j) {
          const std::size_t column = std::size_t(m % 3) * tables * width + std::size_t(k) * width + j;
          ours[std::size_t(m) * width + j] = got[std::size_t(m / 3) * outputs + column];
          double sum = bias[column];
          for (int c = 0; c < curve_dim; ++c) sum += double(curve[std::size_t(m / 3) * curve_dim + c]) * value(w[column * curve_dim + c]);
          oracle[std::size_t(m) * width + j] = sum;
        }
      const auto& golden = g.table[k];
      double diff = 0, norm = 0, golden_diff = 0, ours_diff = 0;
      for (std::size_t i = 0; i < ours.size(); ++i) {
        diff += (ours[i] - golden[i]) * (ours[i] - golden[i]), norm += double(golden[i]) * golden[i];
        golden_diff += (golden[i] - oracle[i]) * (golden[i] - oracle[i]), ours_diff += (ours[i] - oracle[i]) * (ours[i] - oracle[i]);
      }
      const std::string what = std::string("adaln ") + names[k] + (is_reference_bias ? " (BF16 bias)" : " (FP16 bias)");
      std::printf("  %-34s to golden %.3e (bar %.3e)  to FP64: ours %.3e, golden %.3e\n", what.c_str(), std::sqrt(diff / norm), g.bar,
                  std::sqrt(ours_diff / norm), std::sqrt(golden_diff / norm));
      require(std::sqrt(diff / norm) <= g.bar, what + ": over the spread");
      if (is_reference_bias) require(std::sqrt(ours_diff / norm) <= std::sqrt(golden_diff / norm), what + ": farther from the oracle than the golden");
    }
    CUDA_CHECK(cudaFree(d_bias));
  }
  for (void* p : {static_cast<void*>(d_curve), static_cast<void*>(d_w), static_cast<void*>(d_out)}) CUDA_CHECK(cudaFree(p));
}

}  // namespace

int main() {
  return test_gpu::run("kernels_norm_golden", [] {
    const std::filesystem::path golden_dir = check::data("p01/crush-05mp");
    const std::filesystem::path checkpoint_path = check::checkpoint();
    std::ifstream spread_file(check::data("S1-01/published/spread-3090.json"));
    const nlohmann::json spread = nlohmann::json::parse(spread_file)["kernel_only"]["data"]["L1_blocks"];
    const Safetensors checkpoint(checkpoint_path), steps(golden_dir / "steps.safetensors");

    for (const int step : {0, 2}) {
      const Safetensors ops(golden_dir / ("ops-step" + std::to_string(step) + ".safetensors"));
      const std::string prefix = "step" + std::to_string(step);
      const std::vector<std::int32_t> flat = read<std::int32_t>(steps, prefix + ".mod_segments", Dtype::i32);
      std::vector<norm::Range> ranges;
      for (std::size_t i = 0; i + 2 < flat.size(); i += 3) ranges.push_back({flat[i], flat[i + 1], flat[i + 2]});
      const std::vector<float> curve = read<float>(steps, prefix + ".t_emb", Dtype::f32);

      for (const int block : {0, 1, 49}) {
        const std::string key = prefix + "/block" + std::to_string(block == 1 ? 0 : block);
        Golden g{ops, "block" + std::to_string(block), {}, ranges, {}, nullptr, spread.at(key).at("x_out_rel_l2")};
        for (int k = 0; k < tables; ++k) {
          g.table[k] = read<float>(ops, g.block + "." + names[k], Dtype::f32);
          g.d_table[k] = upload(g.table[k]);
        }
        g.d_ranges = upload(ranges);
        std::printf("step %d block %2d (bar %.5f)\n", step, block, g.bar);

        const std::string weights = "model.diffusion_model.blocks." + std::to_string(block) + ".";
        const std::vector<bf16> norm1 = read<bf16>(checkpoint, weights + "norm1.weight", Dtype::bf16);
        const std::vector<bf16> norm2 = read<bf16>(checkpoint, weights + "norm2.weight", Dtype::bf16);
        const std::vector<bf16> x_in = g.tensor("x_in"), attn_proj = g.tensor("attn_proj"), x1 = g.tensor("x1"), mlp_out = g.tensor("mlp_out");
        check_project(g, checkpoint, curve, block);
        check_modulate(g, "modulate norm1 -> h1", x_in, norm1, 0, 1, g.tensor("h1"));
        check_gate(g, "gate msa -> x1", x_in, attn_proj, 2, x1);
        check_modulate(g, "modulate norm2 -> h2", x1, norm2, 3, 4, g.tensor("h2"));
        check_gate(g, "gate mlp -> x_out", x1, mlp_out, 5, g.tensor("x_out"));
        for (float* p : g.d_table) CUDA_CHECK(cudaFree(p));
        CUDA_CHECK(cudaFree(g.d_ranges));
      }
    }
  });
}
