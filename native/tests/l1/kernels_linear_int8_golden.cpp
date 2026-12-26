#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "common/int8_oracle.h"
#include "kernels/linear/linear.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using oracle::Buffer;

constexpr const char* capture = "p01/crush-05mp";    // the capture's folder under the data root
constexpr const char* weight_set = "pika_1+slider_1.5";  // the render's chain: Pika at 1, then the Realism Slider at 1.5
constexpr int checked_rows = 8;

struct Linear {
  const char* name;
  const char* weight;  // the layer's name in the weights file
  const char* input;   // the dumped tensors, per block
  const char* output;
  bool is_swiglu;
};
constexpr Linear linears[] = {{"qkv", "attn.qkv_proj", "h1", "qkv_out", false},
                              {"out", "attn.out_proj", "attn_out", "attn_proj", false},
                              {"fc1", "mlp.fc1", "h2", "fc1_out", false},
                              {"fc2", "mlp.fc2", "fc1_out", "mlp_out", true}};

const __nv_bfloat16* bf16(const TensorView& view) {
  require(view.dtype == Dtype::bf16, "expected a BF16 tensor");
  return reinterpret_cast<const __nv_bfloat16*>(view.data);
}

std::vector<double> to_double(const __nv_bfloat16* row, std::int64_t cols) {
  std::vector<double> out(cols);
  for (std::int64_t c = 0; c < cols; ++c) out[c] = double(__bfloat162float(row[c]));
  return out;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_linear_int8_golden", [] {
    const Safetensors ops(check::data(std::string(capture) + "/ops-step0.safetensors"));
    const Safetensors weights(check::data(std::string(capture) + "/weights.safetensors"));
    std::ifstream spread_file(check::data("S1-01/published/spread-3090.json"));
    const nlohmann::json spread = nlohmann::json::parse(spread_file)["kernel_only"]["data"]["L1_blocks"];

    std::string failures;
    for (int block : {0, 49}) {
      const double bar = spread["step0/block" + std::to_string(block)]["x_out_rel_l2"];
      const std::string prefix = "block" + std::to_string(block) + ".";
      for (const Linear& linear : linears) {
        const std::string name = std::string(weight_set) + "/blocks." + std::to_string(block) + "." + linear.weight + ".weight";
        const TensorView& codes = weights.at(name);
        const TensorView& scales = weights.at(name + "_scale");
        const TensorView& x = ops.at(prefix + linear.input);
        const TensorView& golden = ops.at(prefix + linear.output);
        const int n = int(codes.shape[0]), k = int(codes.shape[1]), m = int(x.shape[0]);
        require(codes.dtype == Dtype::i8 && scales.dtype == Dtype::f32 && int(scales.shape[0]) == n, name + ": unexpected weight layout");
        require(int(x.shape[1]) == (linear.is_swiglu ? 2 * k : k) && golden.shape[0] == m && int(golden.shape[1]) == n, name + ": unexpected tensor shapes");

        Buffer<std::int8_t> device_codes(codes.bytes);
        Buffer<float> device_scales(scales.bytes / sizeof(float));
        CUDA_CHECK(cudaMemcpy(device_codes.pointer, codes.data, codes.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(device_scales.pointer, scales.data, scales.bytes, cudaMemcpyHostToDevice));
        Buffer<__nv_bfloat16> device_x(std::size_t(m) * x.shape[1]), y(std::size_t(m) * n);
        CUDA_CHECK(cudaMemcpy(device_x.pointer, x.data, x.bytes, cudaMemcpyHostToDevice));
        const linear::Input input = linear.is_swiglu ? linear::Input::swiglu : linear::Input::plain;
        Buffer<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, k));
        const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.pointer, m, k, memory.pointer, 0);
        linear::multiply(linear::Format::int8, linear::Path::base, coded, {.codes = device_codes.pointer, .scale = device_scales.pointer, .rows = n, .cols = k}, y.pointer, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<__nv_bfloat16> ours = y.download();

        const __nv_bfloat16* theirs = bf16(golden);
        double diff = 0, norm = 0;
        for (std::size_t i = 0; i < ours.size(); ++i) {
          const double a = __bfloat162float(ours[i]), b = __bfloat162float(theirs[i]);
          diff += (a - b) * (a - b), norm += b * b;
        }
        const double to_reference = std::sqrt(diff / norm);

        std::vector<std::vector<double>> rows;
        std::vector<double> got, ref;
        for (int i = 0; i < checked_rows; ++i) {
          const int r = int(std::int64_t(i) * m / checked_rows);
          std::vector<double> row = to_double(bf16(x) + std::size_t(r) * x.shape[1], x.shape[1]);
          rows.push_back(linear.is_swiglu ? oracle::swiglu(row) : row);
          for (int c = 0; c < n; ++c) got.push_back(double(__bfloat162float(ours[std::size_t(r) * n + c]))), ref.push_back(double(__bfloat162float(theirs[std::size_t(r) * n + c])));
        }
        const oracle::Products products = oracle::products(rows, reinterpret_cast<const std::int8_t*>(codes.data), reinterpret_cast<const float*>(scales.data), n, k, {});
        const double ours_error = check::rel_l2(got, products.exact), reference_error = check::rel_l2(ref, products.exact);
        std::printf("  block %-2d %-4s m=%d  vs dump %.3e (spread %.1e)  oracle: ours %.3e  dump %.3e  floor %.3e\n", block, linear.name, m, to_reference, bar, ours_error,
                    reference_error, check::rel_l2(products.floor, products.exact));
        if (to_reference > std::max(bar, reference_error)) failures += name + ": farther from the dump than the reference's block spread and its own error\n";
        if (ours_error > reference_error) failures += name + ": our error against the oracle is above the reference kernel's\n";
      }
    }
    require(failures.empty(), "\n" + failures);
  });
}
