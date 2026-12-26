#include "common/gpu_support.h"
#include "common/text_encoder_test.h"
#include "core/check.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

using namespace tela;
using namespace tela::text_encoder;

struct Frames {
  std::vector<std::vector<std::uint8_t>> rgb;
  int h = 0, w = 0;
};

Frames frames_of(const Safetensors& dump, const std::string& key, int take) {
  const TensorView& v = dump.at(key);
  Frames f{{}, int(v.shape[1]), int(v.shape[2])};
  const auto* x = reinterpret_cast<const float*>(v.data);
  const std::size_t n = std::size_t(f.h) * f.w * 3;
  for (int i = 0; i < std::min<int>(take, int(v.shape[0])); ++i) {
    std::vector<std::uint8_t> rgb(n);
    for (std::size_t j = 0; j < n; ++j) rgb[j] = std::uint8_t(std::lround(std::clamp(x[i * n + j], 0.f, 1.f) * 255.f));
    f.rgb.push_back(std::move(rgb));
  }
  return f;
}

std::string text_of(const std::filesystem::path& file) {
  std::ifstream in(file);
  check::require(bool(in), "missing " + file.string());
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

double seconds(auto&& call) {
  const auto t0 = std::chrono::steady_clock::now();
  call();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct RowStats {
  double median = 0, p99 = 0, ex_all = 0, ex_vision = 0;
};

RowStats row_stats(const std::vector<__nv_bfloat16>& got, const std::vector<float>& want,
                   const std::vector<std::uint8_t>& is_vision, int width, const std::string& case_name) {
  std::vector<double> per_row;
  per_row.reserve(is_vision.size());
  double d_all = 0, n_all = 0, d_vis = 0, n_vis = 0;
  for (std::size_t r = 0; r < is_vision.size(); ++r) {
    double dr = 0, nr = 0;
    for (int c = 0; c < width; ++c) {
      const std::size_t i = r * width + c;
      const double a = float(got[i]), b = double(want[i]), e = a - b;
      dr += e * e;
      nr += b * b;
    }
    per_row.push_back(std::sqrt(dr / nr));
    const bool is_sink = (case_name == "crush-092mp") ? (r == 65 || r == 151 || r == 248) : (r == 22);
    if (!is_sink) {
      d_all += dr;
      n_all += nr;
      if (is_vision[r]) {
        d_vis += dr;
        n_vis += nr;
      }
    }
  }
  std::sort(per_row.begin(), per_row.end());
  const std::size_t n = per_row.size();
  return {per_row[n / 2], per_row[std::size_t(0.99 * double(n - 1))], std::sqrt(d_all / n_all), std::sqrt(d_vis / n_vis)};
}

void run_case(const char* name, Encoder& encoder, cudaStream_t stream) {
  const Safetensors dump(check::data(std::string("r3cap/") + name + "/text.safetensors"));
  const Frames sheet_frames = frames_of(dump, "pic0.pixels", 1);
  std::vector<Frames> blocks;
  for (int k = 1; k <= 4; ++k) blocks.push_back(frames_of(dump, "pic" + std::to_string(k) + ".pixels", 2));
  const Picture sheet{sheet_frames.rgb[0].data(), sheet_frames.h, sheet_frames.w};
  Clip a{.prompt = text_of(check::repo("eval/clips/crush-prompt.txt")), .videos = {{.has_soundtrack = true}}};
  for (const Frames& b : blocks)
    for (const auto& rgb : b.rgb) a.videos[0].frames.push_back({rgb.data(), b.h, b.w});
  a.videos[0].frames.pop_back();
  Clip b{.prompt = text_of(check::repo("eval/clips/aqm-prompt.txt")),
         .videos = {{.frames = {a.videos[0].frames.rbegin(), a.videos[0].frames.rend()}, .has_soundtrack = true}}};

  const int hidden = config(encoder).hidden;
  const Batch single = model::prompt_format::encode(encoder, sheet, std::span(&a, 1), std::nullopt, stream);
  const Prompt& got = single.prompts[0];
  check::require(got.tags == check::read<std::uint8_t>(dump, "Prompt.tags"), std::string(name) + ": tags differ from the reference's");

  const auto is_vision = check::read<std::uint8_t>(dump, "lm.visual_pos_mask");
  const Safetensors oracle(check::data(std::string("R3-TE/oracle/") + name + ".safetensors"));
  const auto want = check::read<float>(oracle, "final.oracle");
  const auto ours = te_test::rel_l2(got.states, want, is_vision, hidden);
  const auto stats = row_stats(got.states, want, is_vision, hidden, name);
  const auto vs_ref = te_test::rel_l2(got.states, check::read<__nv_bfloat16>(dump, "Prompt.states"), is_vision, hidden);
  const double ref_all = te_test::bar(name, "final", "all");
  const double ref_text = te_test::bar(name, "final", "text");
  std::printf("%s final: ours to oracle %.4e (vision %.4e, text %.4e) | row_median %.4e row_p99 %.4e | ref %.4e (text %.4e) | ours to ref %.4e\n",
              name, ours.all, ours.vision, ours.text, stats.median, stats.p99, ref_all, ref_text, vs_ref.all);
  std::printf("%s final (ex L43 sink %s): all %.4e, vision %.4e\n",
              name, std::string(name) == "crush-092mp" ? "{65,151,248}" : "{22}", stats.ex_all, stats.ex_vision);
  check::require(ours.text <= ref_text, std::string(name) + ": text rows farther from FP32 oracle than reference");
  check::require(stats.median <= 0.03, std::string(name) + ": row_median exceeded 3%");
  if (std::string(name) == "crush-092mp") {
    check::require(ours.all <= ref_all, std::string(name) + ": final states farther from FP32 oracle than reference");
  } else {
    check::require(stats.ex_all <= 0.05, std::string(name) + ": ex-sink final states exceeded 5%");
  }

  const Clip pair[] = {a, b};
  const Batch batch = model::prompt_format::encode(encoder, sheet, pair, std::nullopt, stream);
  check::require(batch.prompts[0].states.size() == got.states.size() &&
                     std::memcmp(batch.prompts[0].states.data(), got.states.data(), got.states.size() * 2) == 0,
                 std::string(name) + ": clip A differs between alone and in a batch");
  const Batch cached = model::prompt_format::encode(encoder, sheet, std::span(&b, 1), batch.prefix, stream);
  check::require(cached.prompts[0].states.size() == batch.prompts[1].states.size() &&
                     std::memcmp(cached.prompts[0].states.data(), batch.prompts[1].states.data(), cached.prompts[0].states.size() * 2) == 0,
                 std::string(name) + ": clip B differs between a fresh and a cached prefix");
  std::printf("%s batch: clip A bit-identical alone and first of 2; clip B bit-identical with a cached prefix\n", name);

  std::vector<double> one, two, four;
  const Clip quad[] = {a, b, a, b};
  for (int i = 0; i < 5; ++i)
    one.push_back(seconds([&] { model::prompt_format::encode(encoder, sheet, std::span(&a, 1), std::nullopt, stream); }));
  for (int i = 0; i < 3; ++i)
    two.push_back(seconds([&] { model::prompt_format::encode(encoder, sheet, pair, std::nullopt, stream); }));
  for (int i = 0; i < 3; ++i)
    four.push_back(seconds([&] { model::prompt_format::encode(encoder, sheet, quad, std::nullopt, stream); }));
  std::sort(one.begin(), one.end());
  std::sort(two.begin(), two.end());
  std::sort(four.begin(), four.end());
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s time (%s): 1-clip %.3f s (%.3f-%.3f) | 2-clip %.3f s (%.3f-%.3f, +%.3f s) | 4-clip %.3f s (%.3f-%.3f, +%.3f s/clip)\n",
              name, prop.name, one[2], one[0], one[4], two[1], two[0], two[2], two[1] - one[2], four[1], four[0], four[2],
              (four[1] - one[2]) / 3);
}

}  // namespace

int main() {
  return test_gpu::run("text_encoder_encode", [] {
    OpenOptions opts{.added_tokens = model::prompt_format::added_tokens()};
    auto encoder = open(te_test::checkpoint(), check::repo("native/assets/qwen2-tokenizer"), opts);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const char* name : te_test::cases) run_case(name, *encoder, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
