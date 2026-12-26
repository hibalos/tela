#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "common/int8_oracle.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/h3/lora_policy.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using linear::Format;
using oracle::Buffer;

const std::filesystem::path loras = check::models_dir() / "loras";
const std::filesystem::path pika = loras / "pika_h3_flex_ref2va_v1_bf16.safetensors";
const std::filesystem::path slider = loras / "MMH3-RealismSlider-V1.safetensors";
constexpr const char* capture = "p01/crush-05mp";
constexpr const char* render_set = "pika_1+slider_1.5";  // the render's chain, the one the dumped block inputs belong to

struct Set {
  std::string name;
  std::vector<lora::File> files;
};

std::vector<Set> sets() {
  return {{"none", {}},
          {"pika_1", {{pika, 1.f}}},
          {"pika_0.5", {{pika, 0.5f}}},
          {"pika_1+slider_1.5", {{pika, 1.f}, {slider, 1.5f}}},
          {"slider_1.5+pika_1", {{slider, 1.5f}, {pika, 1.f}}}};
}

struct Held {
  Format format;
  int rows, cols;
  Buffer<std::uint8_t> codes;
  Buffer<float> scale;
  Held(Format format, int rows, int cols)
      : format(format), rows(rows), cols(cols), codes(std::size_t(rows) * cols * (format == Format::int8 ? 1 : 2)), scale(format == Format::int8 ? rows : 1) {}
  linear::Weight view() const { return {.codes = codes.pointer, .scale = format == Format::int8 ? scale.pointer : nullptr, .rows = rows, .cols = cols}; }
};

std::unique_ptr<Held> upload(Format format, const TensorView& codes, const TensorView* scale) {
  auto held = std::make_unique<Held>(format, int(codes.shape[0]), int(codes.shape[1]));
  require(codes.bytes == held->codes.count, "an uploaded weight has the wrong size");
  CUDA_CHECK(cudaMemcpy(held->codes.pointer, codes.data, codes.bytes, cudaMemcpyHostToDevice));
  if (scale) CUDA_CHECK(cudaMemcpy(held->scale.pointer, scale->data, scale->bytes, cudaMemcpyHostToDevice));
  return held;
}

struct Totals {
  double int8_elements = 0, int8_same = 0, int8_rows = 0, int8_same_rows = 0, int8_scale_diff = 0, bf16_elements = 0, bf16_same = 0;
};

struct Folded {
  std::unique_ptr<Held> weight;
  std::unique_ptr<Buffer<float>> merged;  // the fold's FP32 values before they were quantized; null for an unpatched linear
  float ms = 0;                           // the fold kernels alone
};

Folded fold_linear(const Held& stored, const lora::Stack& stack, const std::string& key, std::uint64_t salt, cudaStream_t stream) {
  const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::fold, key);
  Folded out{std::make_unique<Held>(stored.format, stored.rows, stored.cols)};
  if (bytes == 0) {
    CUDA_CHECK(cudaMemcpy(out.weight->codes.pointer, stored.codes.pointer, stored.codes.count, cudaMemcpyDeviceToDevice));
    if (stored.format == Format::int8) CUDA_CHECK(cudaMemcpy(out.weight->scale.pointer, stored.scale.pointer, stored.rows * sizeof(float), cudaMemcpyDeviceToDevice));
    return out;
  }
  Buffer<std::uint8_t> scratch(bytes);
  out.merged = std::make_unique<Buffer<float>>(std::size_t(stored.rows) * stored.cols);
  float* w = out.merged->pointer;
  linear::dequantize_weight(stored.format, stored.view(), w, stream);
  const std::vector<lora::Factors> factors = lora::read_factors(stack, lora::Apply::fold, key, scratch.pointer, stream);
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin)), CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(begin, stream));
  lora::fold(w, stored.rows, stored.cols, factors, stream);
  CUDA_CHECK(cudaEventRecord(end, stream));
  linear::quantize_weight(stored.format, w, std::uint64_t(lora::seed_of(key)) ^ salt, out.weight->view(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventElapsedTime(&out.ms, begin, end));
  CUDA_CHECK(cudaEventDestroy(begin)), CUDA_CHECK(cudaEventDestroy(end));
  return out;
}

__global__ void compare_kernel(Format format, linear::Weight a, linear::Weight b, double* sums) {
  double diff = 0, norm = 0, same = 0;
  const std::size_t n = std::size_t(a.rows) * a.cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    float x, y;
    bool is_same;
    if (format == Format::int8) {
      const std::int8_t p = static_cast<const std::int8_t*>(a.codes)[i], q = static_cast<const std::int8_t*>(b.codes)[i];
      x = float(p) * a.scale[i / a.cols], y = float(q) * b.scale[i / a.cols], is_same = p == q;
    } else {
      const unsigned short p = static_cast<const unsigned short*>(a.codes)[i], q = static_cast<const unsigned short*>(b.codes)[i];
      x = __uint_as_float(unsigned(p) << 16), y = __uint_as_float(unsigned(q) << 16), is_same = p == q;
    }
    diff += double(x - y) * double(x - y), norm += double(y) * double(y), same += is_same;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    diff += __shfl_down_sync(~0u, diff, offset), norm += __shfl_down_sync(~0u, norm, offset), same += __shfl_down_sync(~0u, same, offset);
  }
  if (threadIdx.x % 32 == 0) atomicAdd(sums, diff), atomicAdd(sums + 1, norm), atomicAdd(sums + 2, same);
}

struct Distance {
  double rel = 0;         // relative L2 of a against b (INT8: of the dequantized rows in the rotated basis; the rotation keeps norms)
  double same = 0;        // fraction of codes (BF16: of values) bit-equal
  double same_scale = 1;  // fraction of rows whose FP32 scale is bit-equal (INT8)
  double scale_diff = 0;  // the largest relative difference between two rows' scales (INT8)
  std::size_t elements = 0, rows = 0;
};

Distance distance(const Held& a, const Held& b) {
  Buffer<double> sums(3);
  CUDA_CHECK(cudaMemset(sums.pointer, 0, 3 * sizeof(double)));
  compare_kernel<<<2048, 256>>>(a.format, a.view(), b.view(), sums.pointer);
  CUDA_CHECK(cudaGetLastError());
  const std::vector<double> host = sums.download();
  Distance out{.rel = std::sqrt(host[0] / host[1]), .same = host[2] / (double(a.rows) * a.cols), .elements = std::size_t(a.rows) * a.cols};
  if (a.format == Format::int8) {
    const std::vector<float> x = a.scale.download(), y = b.scale.download();
    std::size_t equal = 0;
    for (int r = 0; r < a.rows; ++r) equal += x[r] == y[r], out.scale_diff = std::max(out.scale_diff, std::fabs(double(x[r]) - y[r]) / y[r]);
    out.same_scale = double(equal) / a.rows, out.rows = a.rows;
  }
  return out;
}

__global__ void l2_kernel(const float* a, const float* b, std::size_t n, double* sums) {
  double diff = 0, norm = 0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x)
    diff += double(a[i] - b[i]) * double(a[i] - b[i]), norm += double(b[i]) * double(b[i]);
  for (int offset = 16; offset > 0; offset >>= 1) diff += __shfl_down_sync(~0u, diff, offset), norm += __shfl_down_sync(~0u, norm, offset);
  if (threadIdx.x % 32 == 0) atomicAdd(sums, diff), atomicAdd(sums + 1, norm);
}

double error_to(const Held& weight, const Buffer<float>& values, cudaStream_t stream) {
  Buffer<float> dequantized(values.count);
  linear::dequantize_weight(weight.format, weight.view(), dequantized.pointer, stream);
  Buffer<double> sums(2);
  CUDA_CHECK(cudaMemsetAsync(sums.pointer, 0, 2 * sizeof(double), stream));
  l2_kernel<<<2048, 256, 0, stream>>>(dequantized.pointer, values.pointer, values.count, sums.pointer);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<double> host = sums.download();
  return std::sqrt(host[0] / host[1]);
}

struct Op {
  const char* weight;
  const char* input;
  const char* output;
  bool is_swiglu;
};
constexpr Op block_ops[] = {{"attn.qkv_proj", "h1", "qkv_out", false}, {"attn.out_proj", "attn_out", "attn_proj", false},
                            {"mlp.fc1", "h2", "fc1_out", false}, {"mlp.fc2", "fc1_out", "mlp_out", true}};

double op_error(const Held& w, const TensorView& x, const TensorView& dumped, bool is_swiglu, cudaStream_t stream) {
  const int m = int(x.shape[0]);
  const linear::Input input = is_swiglu ? linear::Input::swiglu : linear::Input::plain;
  Buffer<__nv_bfloat16> device_x(std::size_t(m) * x.shape[1]), y(std::size_t(m) * w.rows);
  CUDA_CHECK(cudaMemcpy(device_x.pointer, x.data, x.bytes, cudaMemcpyHostToDevice));
  Buffer<std::uint8_t> memory(linear::coded_bytes(Format::int8, input, m, w.cols));
  const linear::Coded coded = linear::quantize(Format::int8, linear::Path::base, input, device_x.pointer, m, w.cols, memory.pointer, stream);
  linear::multiply(Format::int8, linear::Path::base, coded, w.view(), y.pointer, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<__nv_bfloat16> got = y.download();
  const auto* want = reinterpret_cast<const __nv_bfloat16*>(dumped.data);
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(want[i]);
    diff += (a - b) * (a - b), norm += b * b;
  }
  return std::sqrt(diff / norm);
}

void check_alpha(const Safetensors& pika_file, cudaStream_t stream) {
  const std::string key = "diffusion_model.blocks.0.attn.out_proj";
  const TensorView &a = pika_file.at(key + ".lora_A.weight"), &b = pika_file.at(key + ".lora_B.weight");
  const float alpha = 32;  // the rank is 128
  const TensorView alpha_view{Dtype::f32, {}, reinterpret_cast<const std::byte*>(&alpha), sizeof alpha};
  const std::filesystem::path file = std::filesystem::temp_directory_path() / "p10_alpha.safetensors";
  write_safetensors(file, std::vector<std::pair<std::string, TensorView>>{{key + ".lora_A.weight", a}, {key + ".lora_B.weight", b}, {key + ".alpha", alpha_view}});
  const lora::Stack stack = lora::open(std::vector<lora::File>{{file, 2.f}}, model::linears(), model::lora_policy());
  require(lora::factor_bytes(stack, lora::Apply::branch, key) == 0, "a fold file counted for the branch list");
  Buffer<std::uint8_t> memory(lora::factor_bytes(stack, lora::Apply::fold, key));
  const std::vector<lora::Factors> factors = lora::read_factors(stack, lora::Apply::fold, key, memory.pointer, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(factors.size() == 1 && factors[0].lora.rank == 128, "alpha file: one factor of rank 128 expected");
  require(factors[0].scale == 0.5f, "alpha file: scale is not strength * alpha / rank = 0.5, it is " + std::to_string(factors[0].scale));
  std::vector<std::uint8_t> back(std::max(a.bytes, b.bytes));
  CUDA_CHECK(cudaMemcpy(back.data(), factors[0].lora.a, a.bytes, cudaMemcpyDeviceToHost));
  require(std::memcmp(back.data(), a.data, a.bytes) == 0, "alpha file: lora_A on the device is not the file's");
  CUDA_CHECK(cudaMemcpy(back.data(), factors[0].lora.b, b.bytes, cudaMemcpyDeviceToHost));
  require(std::memcmp(back.data(), b.data, b.bytes) == 0, "alpha file: lora_B on the device is not the file's");
  std::filesystem::remove(file);
}

void test_fold_tc_parity() {
  auto stream = gpu::Stream::create(false, true);
  auto round_bf16 = [](float x) { return __bfloat162float(__float2bfloat16_rn(x)); };
  const struct {
    int rows, cols, rank, row_off, out_rows;
  } cases[] = {
      {256, 256, 64, 0, 256},
      {512, 384, 64, 128, 256},
      {3072, 3072, 64, 0, 3072},
      {9216, 3072, 64, 0, 9216},
      {12288, 3072, 64, 0, 12288},
  };
  Buffer<std::byte> scratch(std::size_t(64) << 20);
  double total_4lin_ms = 0.0;
  for (std::size_t ci = 0; ci < std::size(cases); ++ci) {
    const auto& c = cases[ci];
    const std::size_t wn = std::size_t(c.rows) * c.cols;
    const std::size_t an = std::size_t(c.rank) * c.cols;
    const std::size_t bn = std::size_t(c.out_rows) * c.rank;
    std::vector<float> hw(wn);
    std::vector<__nv_bfloat16> ha(an), hb(bn);
    std::uint32_t rng = 0x9e3779b9u + std::uint32_t(ci * 17);
    auto next_f = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      return (float(rng & 0xffffu) / 32768.f - 1.f) * 0.25f;
    };
    for (float& v : hw) v = round_bf16(next_f());
    for (__nv_bfloat16& v : ha) v = __float2bfloat16_rn(next_f());
    for (__nv_bfloat16& v : hb) v = __float2bfloat16_rn(next_f());
    const float scale = 0.75f;

    Buffer<float> dw(wn);
    Buffer<__nv_bfloat16> da(an), db(bn);
    CUDA_CHECK(cudaMemcpy(dw.pointer, hw.data(), wn * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.pointer, ha.data(), an * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.pointer, hb.data(), bn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    const lora::Factors f = lora::Factors::make_lora(da.pointer, db.pointer, c.rank, c.out_rows, scale, scale, 1.f, c.row_off);
    const lora::Factors arr[1] = {f};

    lora::fold(dw.pointer, c.rows, c.cols, arr, stream, scratch.pointer, scratch.count);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (ci < 2) {
      const std::vector<float> got = dw.download();
      double mse = 0.0, peak = 0.0;
      std::size_t exact = 0;
      for (int r = 0; r < c.rows; ++r) {
        for (int col = 0; col < c.cols; ++col) {
          const std::size_t idx = std::size_t(r) * c.cols + col;
          float want = hw[idx];
          if (r >= c.row_off && r < c.row_off + c.out_rows) {
            float sum = 0.f;
            const int br = r - c.row_off;
            for (int k = 0; k < c.rank; ++k)
              sum += __bfloat162float(hb[std::size_t(br) * c.rank + k]) * __bfloat162float(ha[std::size_t(k) * c.cols + col]);
            want = round_bf16(round_bf16(want) + round_bf16(scale * round_bf16(sum)));
          }
          const double d = double(got[idx]) - double(want);
          mse += d * d;
          peak = std::max(peak, std::abs(double(want)));
          if (got[idx] == want) ++exact;
        }
      }
      mse /= double(wn);
      const double psnr = mse == 0.0 ? 999.0 : 10.0 * std::log10((peak * peak) / mse);
      std::printf("lora_fold tc_parity [%dx%d r=%d off=%d..%d]: exact=%.4f%% PSNR=%.2f dB\n",
                  c.rows, c.cols, c.rank, c.row_off, c.row_off + c.out_rows, 100.0 * double(exact) / double(wn), psnr);
      require(psnr >= 60.0, "lora::fold TC parity PSNR below 60 dB: " + std::to_string(psnr));
    } else {
      if (ci == 2) {
        const std::vector<float> got = dw.download();
        double diff_sq = 0.0, ref_sq = 0.0;
        for (int r = 0; r < c.rows; r += 32) {
          for (int col = 0; col < c.cols; col += 16) {
            const std::size_t idx = std::size_t(r) * c.cols + col;
            double sum = 0.0;
            for (int k = 0; k < c.rank; ++k)
              sum += double(__bfloat162float(hb[std::size_t(r) * c.rank + k])) *
                     double(__bfloat162float(ha[std::size_t(k) * c.cols + col]));
            const double want = double(round_bf16(round_bf16(hw[idx]) + round_bf16(scale * round_bf16(float(sum)))));
            const double d = double(got[idx]) - want;
            diff_sq += d * d;
            ref_sq += want * want;
          }
        }
        const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
        std::printf("lora_fold tc_parity [%dx%d r=%d]: sampled rel_l2=%.3e\n", c.rows, c.cols, c.rank, rel);
        require(rel < 5e-3, "lora::fold 3072x3072 TC parity rel_l2 exceeded 5e-3: " + std::to_string(rel));
      }
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0));
      CUDA_CHECK(cudaEventCreate(&t1));
      CUDA_CHECK(cudaEventRecord(t0, stream));
      lora::fold(dw.pointer, c.rows, c.cols, arr, stream, scratch.pointer, scratch.count);
      CUDA_CHECK(cudaEventRecord(t1, stream));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
      CUDA_CHECK(cudaEventDestroy(t0));
      CUDA_CHECK(cudaEventDestroy(t1));
      std::printf("lora_fold tc_bench [%dx%d r=%d]: %.3f ms\n", c.rows, c.cols, c.rank, ms);
      total_4lin_ms += (ci == 4 ? 2.0 : 1.0) * double(ms);
    }
  }
  std::printf("lora_fold 50-block projected TC kernel time (4 linears/block, r=64): %.1f ms\n", total_4lin_ms * 50.0);
}

}  // namespace

int main() {
  return test_gpu::run("model_lora_fold", [] {
    test_fold_tc_parity();
    for (const auto& path : {pika, slider})
      if (!std::filesystem::exists(path)) throw check::Skip{"missing " + path.string()};
    const Safetensors merged(check::data(std::string(capture) + "/weights.safetensors"));
    const Safetensors ops(check::data(std::string(capture) + "/ops-step0.safetensors"));
    const Safetensors checkpoint(check::checkpoint());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const std::vector<Set> all = sets();
    const std::vector<lora::Linear> model_linears = model::linears();
    std::vector<lora::Stack> stacks;
    stacks.reserve(all.size());
    for (const Set& set : all) stacks.push_back(lora::open(set.files, model_linears, model::lora_policy()));
    check_alpha(Safetensors(pika), stream);

    std::string failures;
    double block_ms[2] = {0, 0}, kernel_ms[2] = {0, 0};  // the render's chain, summed over a block's four linears
    bool is_warm = false;
    std::vector<Totals> totals(all.size());
    for (const lora::Linear& linear : model_linears) {
      const std::string name = linear.key.substr(std::string("diffusion_model.").size());
      const bool is_block = name.starts_with("blocks.0.") || name.starts_with("blocks.49."), is_refiner = name.starts_with("token_refiner.blocks.0.");
      if (!is_block && !is_refiner && name != "condition_proj") continue;
      const Format format = is_block ? Format::int8 : Format::bf16;
      const std::string stored_name = "model.diffusion_model." + name + ".weight";
      const auto stored = upload(format, checkpoint.at(stored_name), is_block ? &checkpoint.at(stored_name + "_scale") : nullptr);
      if (!is_warm) fold_linear(*stored, stacks[1], linear.key, 0, stream), is_warm = true;  // the first launch loads the kernels
      std::vector<std::unique_ptr<Held>> golden;
      for (const Set& set : all) {
        const std::string at = set.name + "/" + name + ".weight";
        golden.push_back(upload(format, merged.at(at), is_block ? &merged.at(at + "_scale") : nullptr));
      }
      for (std::size_t s = 0; s < all.size(); ++s) {
        cudaEvent_t begin, end;
        CUDA_CHECK(cudaEventCreate(&begin)), CUDA_CHECK(cudaEventCreate(&end));
        CUDA_CHECK(cudaEventRecord(begin, stream));
        const Folded ours = fold_linear(*stored, stacks[s], linear.key, 0, stream);
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float recipe_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&recipe_ms, begin, end));
        CUDA_CHECK(cudaEventDestroy(begin)), CUDA_CHECK(cudaEventDestroy(end));
        const Folded other_seed = fold_linear(*stored, stacks[s], linear.key, 1, stream);

        const Distance own = distance(*ours.weight, *golden[s]), redraw = distance(*other_seed.weight, *golden[s]);
        std::printf("%-18s %-34s own: codes equal %7.3f%% scales equal %7.3f%% rel L2 %.3e | other seed: codes equal %7.3f%% rel L2 %.3e | %.1f ms (fold %.1f)\n", all[s].name.c_str(),
                    name.c_str(), 100 * own.same, 100 * own.same_scale, own.rel, 100 * redraw.same, redraw.rel, recipe_ms, ours.ms);
        Totals& total = totals[s];
        if (is_block) {
          total.int8_elements += own.elements, total.int8_same += own.same * own.elements, total.int8_rows += own.rows, total.int8_same_rows += own.same_scale * own.rows;
          total.int8_scale_diff = std::max(total.int8_scale_diff, own.scale_diff);
        } else {
          total.bf16_elements += own.elements, total.bf16_same += own.same * own.elements;
        }
        const std::string where = all[s].name + " " + name;
        if (all[s].name == "none") {
          if (own.same != 1 || own.same_scale != 1) failures += where + ": no LoRA changed the stored weight\n";
          continue;
        }
        if (!is_block && own.same < 0.999) failures += where + ": only " + std::to_string(100 * own.same) + " % of the values equal the capture's\n";
        if (is_block && own.same_scale < 0.8) failures += where + ": only " + std::to_string(100 * own.same_scale) + " % of the rows have the capture's scale\n";
        if (is_block && own.rel > redraw.rel) failures += where + ": farther from the capture than another seed's draw of the same merge\n";
        for (std::size_t o = 0; o < all.size(); ++o) {
          if (o == s) continue;
          const Distance other = distance(*ours.weight, *golden[o]);
          if (is_block ? own.same_scale < other.same_scale : own.same < other.same) failures += where + ": closer to the capture of " + all[o].name + " than to its own\n";
          if (is_block && all[o].name != "none" && own.same < other.same) failures += where + ": closer in codes to the capture of " + all[o].name + " than to its own\n";
        }

        if (all[s].name != render_set || !is_block) continue;
        block_ms[name.starts_with("blocks.0.") ? 0 : 1] += recipe_ms, kernel_ms[name.starts_with("blocks.0.") ? 0 : 1] += ours.ms;
        const std::string block = name.substr(0, name.find('.', 7)), tag = "block" + block.substr(7) + ".";
        for (const Op& op : block_ops) {
          if (name != block + "." + op.weight) continue;
          const TensorView &x = ops.at(tag + op.input), &dumped = ops.at(tag + op.output);
          const double e_ours = op_error(*ours.weight, x, dumped, op.is_swiglu, stream), e_seed = op_error(*other_seed.weight, x, dumped, op.is_swiglu, stream);
          const double e_golden = op_error(*golden[s], x, dumped, op.is_swiglu, stream);
          std::printf("    %s output vs ComfyUI's dump: our fold %.4e, the capture's weights %.4e, our fold with another seed %.4e\n", name.c_str(), e_ours, e_golden, e_seed);
          std::printf("    %s quantizer noise against the fold's FP32 values: ours %.4e, the capture's %.4e, ours with another seed %.4e\n", name.c_str(), error_to(*ours.weight, *ours.merged, stream),
                      error_to(*golden[s], *ours.merged, stream), error_to(*other_seed.weight, *ours.merged, stream));
          if (e_ours > e_seed) failures += where + ": output farther from the dump than the same fold with another seed\n";
        }
      }
    }
    for (std::size_t s = 0; s < all.size(); ++s) {
      const Totals& t = totals[s];
      std::printf("SET %-18s INT8 codes equal %7.3f%%  scales equal %7.3f%% (worst relative difference %.2e)  BF16 values equal %9.5f%%\n", all[s].name.c_str(), 100 * t.int8_same / t.int8_elements,
                  100 * t.int8_same_rows / t.int8_rows, t.int8_scale_diff, 100 * t.bf16_same / t.bf16_elements);
    }
    std::printf("fold per block, %s (dequantize + fold + quantize, 4 linears; the fold kernels alone): block 0 %.1f ms (%.1f), block 49 %.1f ms (%.1f)\n", render_set, block_ms[0], kernel_ms[0],
                block_ms[1], kernel_ms[1]);
    CUDA_CHECK(cudaStreamDestroy(stream));
    require(failures.empty(), "\n" + failures);
  });
}
