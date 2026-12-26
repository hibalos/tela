#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "common/linear_oracle.cuh"
#include "nlohmann/json.hpp"

namespace {

using check::require;
using tela::linear::Coded;
using tela::linear::Input;
using tela::linear::Weight;
using test_gpu::DeviceBuf;

constexpr const char* lora_set = "pika_1+slider_1.5/";  // the render's LoRA list; the slider leaves the refiner untouched

struct Case {
  const char* name;
  const char* in;       // the reference's input, a tensor of the ops file
  const char* out;      // the reference's output
  const char* weight;   // under the LoRA set in the weights file
  const char* bias;     // null when the layer has none
  Input input;          // how the layer reads `in`
};
constexpr Case cases[] = {
    {"condition_proj", "condition_in", "condition_out", "condition_proj.weight", "condition_proj.bias", Input::plain},
    {"qkv", "refiner0.attn.qkv_proj.in", "refiner0.attn.qkv_proj.out", "token_refiner.blocks.0.attn.qkv_proj.weight", nullptr, Input::plain},
    {"out", "refiner0.attn.out_proj.in", "refiner0.attn.out_proj.out", "token_refiner.blocks.0.attn.out_proj.weight", nullptr, Input::plain},
    {"fc1", "refiner0.mlp.fc1.in", "refiner0.mlp.fc1.out", "token_refiner.blocks.0.mlp.fc1.weight", nullptr, Input::plain},
    {"fc2", "refiner0.mlp.fc2.in", "refiner0.mlp.fc2.out", "token_refiner.blocks.0.mlp.fc2.weight", nullptr, Input::plain},
    {"fc2 (swiglu)", "refiner0.mlp.fc1.out", "refiner0.mlp.fc2.out", "token_refiner.blocks.0.mlp.fc2.weight", nullptr, Input::swiglu},
};

void upload(DeviceBuf<__nv_bfloat16>& device, const tela::TensorView& view) {
  require(view.dtype == tela::Dtype::bf16, "a golden tensor is not BF16");
  CUDA_CHECK(cudaMemcpy(device.ptr, view.data, view.bytes, cudaMemcpyHostToDevice));
}

struct Distance {
  double rel;        // relative L2
  double equal_pct;  // entries equal bit for bit
};
Distance distance(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double diff = 0, norm = 0;
  std::size_t equal = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
    diff += (x - y) * (x - y);
    norm += y * y;
    equal += __bfloat162float(a[i]) == __bfloat162float(b[i]);
  }
  return {std::sqrt(diff / norm), 100.0 * double(equal) / double(a.size())};
}

void check_case(const Case& c, const tela::Safetensors& ops, const tela::Safetensors& weights, double bar) {
  const tela::TensorView &in = ops.at(c.in), &out = ops.at(c.out), &stored = weights.at(lora_set + std::string(c.weight));
  const int rows = int(in.shape[0]), cols = int(stored.shape[1]), n = int(stored.shape[0]);
  require(in.shape[1] == (c.input == Input::swiglu ? 2 * cols : cols) && out.shape[0] == rows && out.shape[1] == n, std::string(c.name) + ": golden shapes do not fit");

  DeviceBuf<__nv_bfloat16> w(std::size_t(n) * cols), bias(c.bias ? n : 1), stored_codes(std::size_t(n) * cols), x(in.bytes / 2), y(std::size_t(rows) * n);
  DeviceBuf<float> scratch(std::size_t(n) * cols);
  upload(stored_codes, stored);
  tela::linear::bf16::dequantize_weight({stored_codes.ptr, nullptr, nullptr, n, cols}, scratch.ptr, nullptr);
  tela::linear::bf16::quantize_weight(scratch.ptr, {w.ptr, nullptr, nullptr, n, cols}, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const Distance load = distance(w.download(), stored_codes.download());
  require(load.equal_pct == 100.0, std::string(c.name) + ": weight changed on the dequantize + quantize round trip");
  if (c.bias) upload(bias, weights.at(lora_set + std::string(c.bias)));
  upload(x, in);

  DeviceBuf<__nv_bfloat16> memory(tela::linear::bf16::coded_bytes(c.input, rows, cols) / 2 + 1);
  const Weight weight{w.ptr, nullptr, c.bias ? bias.ptr : nullptr, n, cols};
  const Coded coded = tela::linear::bf16::quantize(c.input, x.ptr, rows, cols, memory.ptr, nullptr);
  tela::linear::bf16::multiply(coded, weight, y.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  DeviceBuf<__nv_bfloat16> golden(std::size_t(rows) * n);
  upload(golden, out);
  const Distance d = distance(y.download(), golden.download());
  const oracle::Errors e = oracle::compare(static_cast<const __nv_bfloat16*>(coded.codes), w.ptr, weight.bias, y.ptr, golden.ptr, rows, n, cols);
  std::printf("  %-14s rel L2 to the reference %.3e (%.1f %% of entries equal); vs FP64: ours %.4e, reference %.4e (+ spread %.1e)\n", c.name, d.rel,
              d.equal_pct, e.a.rel, e.b.rel, e.b.spread);
  require(d.rel <= bar, std::string(c.name) + ": rel L2 to the reference above the block-0 spread");
  require(e.a.rel <= e.b.rel + e.b.spread, std::string(c.name) + ": error vs FP64 above the reference's");
}

void check_activation(const tela::Safetensors& ops, double bar) {
  const tela::TensorView &fc1 = ops.at("refiner0.mlp.fc1.out"), &fc2_in = ops.at("refiner0.mlp.fc2.in");
  const int rows = int(fc2_in.shape[0]), cols = int(fc2_in.shape[1]);
  DeviceBuf<__nv_bfloat16> x(fc1.bytes / 2), memory(std::size_t(rows) * cols), golden(std::size_t(rows) * cols);
  upload(x, fc1);
  upload(golden, fc2_in);
  const Coded coded = tela::linear::bf16::quantize(Input::swiglu, x.ptr, rows, cols, memory.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const Distance d = distance(test_gpu::download_vec<__nv_bfloat16>(coded.codes, std::size_t(rows) * cols), golden.download());
  std::printf("  swiglu input   rel L2 to the reference's fc2 input %.3e (%.1f %% equal)\n", d.rel, d.equal_pct);
  require(d.rel <= bar, "swiglu activation above the block-0 spread");
}

}  // namespace

int main() {
  return test_gpu::run("kernels_linear_bf16_golden", [] {
    const auto ops_file = check::data("p01/crush-05mp/ops-step2.safetensors");
    const auto weights_file = check::data("p01/crush-05mp/weights.safetensors");
    const auto spread_file = check::data("S1-01/published/spread-3090.json");
    std::ifstream stream(spread_file);
    const double bar = nlohmann::json::parse(stream)["kernel_only"]["data"]["L1_blocks"]["step0/block0"]["x_out_rel_l2"];
    std::printf("  bar: block 0 of the spread, rel L2 %.3e\n", bar);
    const tela::Safetensors ops(ops_file), weights(weights_file);
    for (const Case& c : cases) check_case(c, ops, weights, bar);
    check_activation(ops, bar);
  });
}
