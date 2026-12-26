#include "common/gpu_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "common/int8_oracle.h"
#include "lora/lora.h"
#include "models/h3/lora_policy.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
using linear::Format;
using oracle::Buffer;

const std::filesystem::path loras = check::models_dir() / "loras";
const std::filesystem::path pika = loras / "pika_h3_flex_ref2va_v1_bf16.safetensors";
const std::filesystem::path slider = loras / "MMH3-RealismSlider-V1.safetensors";
constexpr const char* capture = "p01/crush-05mp/weights.safetensors";
constexpr const char* render_set = "pika_1+slider_1.5";
const std::string root = "model.diffusion_model.";

struct Bytes {
  std::vector<std::byte> codes, scale;
};

Bytes from_file(const TensorView& codes, const TensorView* scale) {
  Bytes out{{codes.data, codes.data + codes.bytes}, {}};
  if (scale) out.scale.assign(scale->data, scale->data + scale->bytes);
  return out;
}

Bytes from_device(const linear::Weight& w, std::size_t code_bytes) {
  Bytes out{std::vector<std::byte>(code_bytes), std::vector<std::byte>(w.scale ? std::size_t(w.rows) * sizeof(float) : 0)};
  CUDA_CHECK(cudaMemcpy(out.codes.data(), w.codes, out.codes.size(), cudaMemcpyDeviceToHost));
  if (w.scale) CUDA_CHECK(cudaMemcpy(out.scale.data(), w.scale, out.scale.size(), cudaMemcpyDeviceToHost));
  return out;
}

bool is_equal(const Bytes& a, const Bytes& b) { return a.codes == b.codes && a.scale == b.scale; }

Bytes recipe(const Safetensors& checkpoint, const lora::Stack& stack, const lora::Linear& linear, Format format, std::uint64_t salt,
             cudaStream_t stream) {
  const std::string name = "model." + linear.key + ".weight";
  const TensorView& codes = checkpoint.at(name);
  const bool is_int8 = format == Format::int8;
  Buffer<std::uint8_t> in_codes(codes.bytes), out_codes(codes.bytes);
  Buffer<float> in_scale(is_int8 ? linear.rows : 1), out_scale(is_int8 ? linear.rows : 1), values(std::size_t(linear.rows) * linear.cols);
  CUDA_CHECK(cudaMemcpy(in_codes.pointer, codes.data, codes.bytes, cudaMemcpyHostToDevice));
  if (is_int8) CUDA_CHECK(cudaMemcpy(in_scale.pointer, checkpoint.at(name + "_scale").data, linear.rows * sizeof(float), cudaMemcpyHostToDevice));
  const linear::Weight in{.codes = in_codes.pointer, .scale = is_int8 ? in_scale.pointer : nullptr, .rows = linear.rows, .cols = linear.cols};
  const linear::Weight out{.codes = out_codes.pointer, .scale = is_int8 ? out_scale.pointer : nullptr, .rows = linear.rows, .cols = linear.cols};
  linear::dequantize_weight(format, in, values.pointer, stream);
  Buffer<std::uint8_t> scratch(std::max<std::size_t>(1, lora::factor_bytes(stack, lora::Apply::fold, linear.key)));
  lora::fold(values.pointer, linear.rows, linear.cols, lora::read_factors(stack, lora::Apply::fold, linear.key, scratch.pointer, stream), stream);
  linear::quantize_weight(format, values.pointer, std::uint64_t(lora::seed_of(linear.key)) ^ salt, out, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return from_device(out, codes.bytes);
}

float widen(unsigned short bits) {
  const unsigned word = unsigned(bits) << 16;
  float value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

struct Distance {
  double same = 0, same_scale = 1, rel = 0;
};

Distance distance(const Bytes& a, const Bytes& b, Format format, int rows, int cols) {
  const std::size_t n = std::size_t(rows) * cols;
  double same = 0, diff = 0, norm = 0;
  for (std::size_t i = 0; i < n; ++i) {
    float x, y;
    if (format == Format::int8) {
      const auto p = reinterpret_cast<const std::int8_t*>(a.codes.data())[i], q = reinterpret_cast<const std::int8_t*>(b.codes.data())[i];
      x = float(p) * reinterpret_cast<const float*>(a.scale.data())[i / cols], y = float(q) * reinterpret_cast<const float*>(b.scale.data())[i / cols];
      same += p == q;
    } else {
      const auto p = reinterpret_cast<const unsigned short*>(a.codes.data())[i], q = reinterpret_cast<const unsigned short*>(b.codes.data())[i];
      x = widen(p), y = widen(q);
      same += p == q;
    }
    diff += double(x - y) * (x - y), norm += double(y) * y;
  }
  Distance out{.same = same / double(n), .rel = std::sqrt(diff / norm)};
  if (format == Format::int8) {
    std::size_t equal = 0;
    for (int r = 0; r < rows; ++r) equal += std::memcmp(a.scale.data() + std::size_t(r) * 4, b.scale.data() + std::size_t(r) * 4, 4) == 0;
    out.same_scale = double(equal) / rows;
  }
  return out;
}

std::vector<const linear::Weight*> in_order(const model::Weights& w) {
  std::vector<const linear::Weight*> out;
  for (const model::Block& b : w.blocks) out.insert(out.end(), {&b.qkv, &b.out, &b.fc1, &b.fc2});
  for (const model::RefinerBlock& b : w.refiner) out.insert(out.end(), {&b.qkv, &b.out, &b.fc1, &b.fc2});
  out.push_back(&w.condition);
  return out;
}

Format format_of(const std::string& key, const model::Model& model) {
  return key.starts_with("diffusion_model.blocks.") ? model.profile.precision.weights : Format::bf16;
}

std::string short_name(const std::string& key) { return key.substr(std::string("diffusion_model.").size()); }

std::vector<std::byte> download(const void* device, std::size_t bytes) {
  std::vector<std::byte> host(bytes);
  CUDA_CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
  return host;
}

struct Cost {
  double seconds = 0;
  std::size_t used = 0, mapped = 0, free_before = 0, free_after = 0;
};

Cost timed_load(model::Model& model, const std::filesystem::path& file, const lora::Stack& stack, cudaStream_t stream) {
  model.heap.reset();
  Cost cost;
  std::size_t total = 0;
  CUDA_CHECK(cudaMemGetInfo(&cost.free_before, &total));
  const auto begin = std::chrono::steady_clock::now();
  model::load(model, file, stack, stream);
  cost.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  CUDA_CHECK(cudaMemGetInfo(&cost.free_after, &total));
  cost.used = model.heap.used(), cost.mapped = model.heap.mapped();
  return cost;
}

void check_memory(const Cost& cost, const Safetensors& checkpoint) {
  std::size_t bytes = 0, tensors = 0;
  for (const std::string& name : checkpoint.names()) {
    if (name.ends_with(".comfy_quant")) continue;
    const TensorView& view = checkpoint.at(name);
    bytes += view.bytes * (view.dtype == Dtype::f16 ? 2 : 1), ++tensors;
  }
  constexpr std::size_t slack = 2 << 20;
  require(cost.used >= bytes, "the heap holds " + std::to_string(cost.used) + " bytes, fewer than the checkpoint's " + std::to_string(bytes));
  require(cost.used <= bytes + tensors * 256 + slack, "the heap holds " + std::to_string(cost.used) + " bytes, more than the checkpoint's " + std::to_string(bytes) + " plus alignment");
  require(cost.free_before - cost.free_after == cost.mapped,
          "the card lost " + std::to_string(cost.free_before - cost.free_after) + " bytes, the heap mapped " + std::to_string(cost.mapped));
}

void check_small_tensors(const model::Weights& w, const Safetensors& checkpoint) {
  std::vector<std::pair<std::string, const void*>> as_stored, rounded;
  auto both = [&](const std::string& at, const auto& block) {
    as_stored.insert(as_stored.end(), {{at + "norm1.weight", block.norm1}, {at + "norm2.weight", block.norm2}, {at + "attn.q_norm.weight", block.q_norm}, {at + "attn.k_norm.weight", block.k_norm}});
  };
  for (int i = 0; i < model::block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    both(at, w.blocks[i]);
    as_stored.push_back({at + "adaln_proj.linear.weight", w.blocks[i].adaln});
    rounded.push_back({at + "adaln_proj.linear.bias", w.blocks[i].adaln_bias});
  }
  for (int i = 0; i < model::refiner_block_count; ++i) both("token_refiner.blocks." + std::to_string(i) + ".", w.refiner[i]);
  as_stored.insert(as_stored.end(), {{"adaln_t_table", w.curve_table}, {"rope.inv_freq", w.inv_freq}, {"video_patch_proj.weight", w.io.video_patch}, {"video_patch_proj.bias", w.io.video_patch_bias},
      {"audio_patch_proj.weight", w.io.audio_patch}, {"audio_patch_proj.bias", w.io.audio_patch_bias}, {"final_layer.norm.weight", w.head_norm}, {"final_layer.adaln_proj.linear.weight", w.io.head_adaln},
      {"final_layer.video_out.weight", w.head.video_w}, {"final_layer.video_out.bias", w.head.video_b}, {"final_layer.audio_out.weight", w.head.audio_w}, {"final_layer.audio_out.bias", w.head.audio_b},
      {"token_refiner.final_norm.weight", w.refiner_norm}, {"condition_proj.bias", w.condition.bias}});
  rounded.push_back({"final_layer.adaln_proj.linear.bias", w.io.head_adaln_bias});
  for (const auto& [name, pointer] : as_stored) {
    const TensorView& view = checkpoint.at(root + name);
    require(std::memcmp(download(pointer, view.bytes).data(), view.data, view.bytes) == 0, name + ": the heap's bytes are not the checkpoint's");
  }
  for (const auto& [name, pointer] : rounded) {
    const TensorView& view = checkpoint.at(root + name);
    const auto* half = reinterpret_cast<const __half*>(view.data);
    const std::vector<std::byte> got = download(pointer, view.shape[0] * sizeof(float));
    for (std::int64_t i = 0; i < view.shape[0]; ++i) {
      const float want = __bfloat162float(__float2bfloat16_rn(__half2float(half[i])));
      require(std::memcmp(got.data() + i * sizeof(float), &want, sizeof want) == 0, name + ": element " + std::to_string(i) + " is not the FP16 value rounded to BF16");
    }
  }
}

void check_no_lora(const model::Model& model, const Safetensors& checkpoint) {
  const std::vector<lora::Linear> linears = model::linears();
  const std::vector<const linear::Weight*> loaded = in_order(model.weights);
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const std::string name = "model." + linears[i].key + ".weight";
    const bool is_int8 = format_of(linears[i].key, model) == Format::int8;
    const TensorView& codes = checkpoint.at(name);
    require(is_equal(from_device(*loaded[i], codes.bytes), from_file(codes, is_int8 ? &checkpoint.at(name + "_scale") : nullptr)), name + ": the heap's bytes are not the checkpoint's");
  }
  check_small_tensors(model.weights, checkpoint);
}

std::string check_lora(const model::Model& model, const Safetensors& checkpoint, const Safetensors& merged, const lora::Stack& stack, cudaStream_t stream) {
  const std::vector<lora::Linear> linears = model::linears();
  const std::vector<const linear::Weight*> loaded = in_order(model.weights);
  std::string failures;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const std::string name = short_name(linears[i].key);
    if (!(name.starts_with("blocks.0.") || name.starts_with("blocks.49.") || name.starts_with("token_refiner.blocks.0.") || name == "condition_proj")) continue;
    const Format format = format_of(linears[i].key, model);
    const bool is_int8 = format == Format::int8;
    const std::string at = std::string(render_set) + "/" + name + ".weight";
    const std::size_t code_bytes = merged.at(at).bytes;
    const Bytes ours = from_device(*loaded[i], code_bytes);
    if (!is_equal(ours, recipe(checkpoint, stack, linears[i], format, 0, stream))) failures += name + ": the loaded weight is not the fold recipe's\n";
    const Bytes golden = from_file(merged.at(at), is_int8 ? &merged.at(at + "_scale") : nullptr);
    const Distance own = distance(ours, golden, format, linears[i].rows, linears[i].cols);
    const Distance redraw = distance(recipe(checkpoint, stack, linears[i], format, 1, stream), golden, format, linears[i].rows, linears[i].cols);
    std::printf("%-34s vs capture: codes equal %7.3f%%  scales equal %7.3f%%  rel L2 %.3e | another seed: rel L2 %.3e\n", name.c_str(), 100 * own.same, 100 * own.same_scale, own.rel, redraw.rel);
    if (!is_int8 && own.same < 0.999) failures += name + ": only " + std::to_string(100 * own.same) + " % of the values equal the capture's\n";
    if (is_int8 && own.same_scale < 0.8) failures += name + ": only " + std::to_string(100 * own.same_scale) + " % of the rows have the capture's scale\n";
    if (is_int8 && own.rel > redraw.rel) failures += name + ": farther from the capture than another seed's draw of the same merge\n";
  }
  return failures;
}

using Tensors = std::vector<std::pair<std::string, TensorView>>;
std::string load_error(model::Model& model, const Tensors& tensors, const lora::Stack& stack, cudaStream_t stream) {
  const std::filesystem::path file = check::scratch("changed.safetensors");
  write_safetensors(file, tensors);
  const std::string error = check::error_of([&] { model::load(model, file, stack, stream); });
  std::filesystem::remove(file);
  return error;
}

void check_shape_errors(model::Model& model, const Safetensors& checkpoint, const lora::Stack& stack, cudaStream_t stream) {
  Tensors tables;  // the checkpoint's tensors that are neither a block's nor condition_proj's: small, so a file of them is quick to write
  for (const std::string& name : checkpoint.names())
    if (name.find("blocks.") == std::string::npos && name.find("condition_proj") == std::string::npos) tables.push_back({name, checkpoint.at(name)});
  auto reshaped = [](TensorView view, std::vector<std::int64_t> shape) { return view.shape = std::move(shape), view; };

  Tensors table = tables;  // a table: the AdaLN curve basis, [1025, 8] stored as [8, 1025]
  for (auto& [name, view] : table)
    if (name == root + "adaln_t_table") view = reshaped(view, {8, 1025});
  std::string error = load_error(model, table, stack, stream);
  require(error.find("adaln_t_table") != std::string::npos && error.find("[8, 1025]") != std::string::npos, "a changed table: the error '" + error + "' does not name it and its shape");

  const std::string qkv = root + "blocks.0.attn.qkv_proj";  // a linear: [21504, 5376] stored as [5376, 21504], the same bytes
  Tensors linear = tables;
  linear.push_back({qkv + ".weight", reshaped(checkpoint.at(qkv + ".weight"), {5376, 21504})});
  linear.push_back({qkv + ".weight_scale", checkpoint.at(qkv + ".weight_scale")});
  linear.push_back({qkv + ".comfy_quant", checkpoint.at(qkv + ".comfy_quant")});
  error = load_error(model, linear, stack, stream);
  require(error.find(qkv + ".weight") != std::string::npos && error.find("[5376, 21504]") != std::string::npos && error.find("[21504, 5376]") != std::string::npos,
          "a changed linear: the error '" + error + "' does not name it and both shapes");
}

}  // namespace

int main() {
  return test_gpu::run("model_load", [] {
    for (const auto& path : {pika, slider})
      if (!std::filesystem::exists(path)) throw check::Skip{"missing " + path.string()};
    const std::filesystem::path file = check::checkpoint();
    const Safetensors checkpoint(file), merged(check::data(capture));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    model::Model model;
    model.profile = gpu::pick(gpu::read(0), gpu::Overrides{.weights = linear::Format::int8});
    const std::vector<lora::Linear> linears = model::linears();
    const lora::Stack none = lora::open(std::vector<lora::File>{}, linears, model::lora_policy());
    const lora::Stack chain = lora::open(std::vector<lora::File>{{pika, 1.f}, {slider, 1.5f}}, linears, model::lora_policy());

    for (const lora::Stack* stack : {&none, &chain}) std::printf("%s, first load: %.1f s\n", stack == &none ? "no LoRA" : render_set, timed_load(model, file, *stack, stream).seconds);
    const Cost plain = timed_load(model, file, none, stream);
    std::printf("no LoRA, warm:      %.1f s, heap %.3f GiB (%zu bytes), mapped %.3f GiB\n", plain.seconds, double(plain.used) / (1 << 30), plain.used, double(plain.mapped) / (1 << 30));
    check_memory(plain, checkpoint);
    check_no_lora(model, checkpoint);

    const Cost folded = timed_load(model, file, chain, stream);
    std::printf("%s, warm: %.1f s, heap %.3f GiB (%zu bytes), mapped %.3f GiB\n", render_set, folded.seconds, double(folded.used) / (1 << 30), folded.used, double(folded.mapped) / (1 << 30));
    check_memory(folded, checkpoint);
    require(folded.used == plain.used, "the folded heap is not the size of the plain one");
    const std::string failures = check_lora(model, checkpoint, merged, chain, stream);
    require(failures.empty(), "\n" + failures);

    check_shape_errors(model, checkpoint, none, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
