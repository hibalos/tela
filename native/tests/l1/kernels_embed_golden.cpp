#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "common/embed_test.h"
#include "models/h3/layout.h"
#include "models/h3/dit.h"
#include "models/h3/kernels/dit_embed.h"
#include "nlohmann/json.hpp"

namespace {

using check::rel_l2;
using check::require;
using embed_test::download_f64;
using embed_test::scalar;
using embed_test::upload;
using embed_test::values;
using tela::Safetensors;
using tela::TensorView;
using test_gpu::DeviceBuf;
namespace embed = tela::embed;
namespace layout = tela::layout;


constexpr std::string_view prefix = "model.diffusion_model.";
constexpr int hidden = 5376, video_in = 96, audio_in = 32;
constexpr float eps = 1e-5f;

double spread_bar() {
  std::ifstream file(check::data("S1-01/published/spread-3090.json"));
  return nlohmann::json::parse(file)["kernel_only"]["data"]["L1_blocks"]["step0/block0"]["x_out_rel_l2"];
}

bool within(const std::string& what, const std::vector<double>& ours, const TensorView& reference, double bar) {
  const auto want = values(reference);
  require(ours.size() == want.size(), what + ": size differs from the reference's");
  std::size_t equal = 0;
  for (std::size_t i = 0; i < want.size(); ++i) equal += ours[i] == want[i];
  const double distance = rel_l2(ours, want);
  std::printf("  %-24s rel L2 %.3e (bar %.3e), %.2f%% of elements equal\n", what.c_str(), distance, bar, 100.0 * double(equal) / double(want.size()));
  return distance <= bar;
}

TensorView rows_of(const TensorView& view, int begin, int n) {
  TensorView out = view;
  out.data += std::size_t(begin) * hidden * 2;
  out.shape = {n, hidden};
  out.bytes = std::size_t(n) * hidden * 2;
  return out;
}

std::vector<float> head_modulation(const Safetensors& model, const TensorView& curve, int row) {
  const auto w = values(model.at(std::string(prefix) + "final_layer.adaln_proj.linear.weight"));
  const auto bias = values(model.at(std::string(prefix) + "final_layer.adaln_proj.linear.bias"));
  const auto t = values(curve);
  std::vector<float> out(2 * hidden);
  for (int o = 0; o < 2 * hidden; ++o) {
    double sum = bias[o];
    for (int k = 0; k < 8; ++k) sum += t[std::size_t(row) * 8 + k] * w[std::size_t(o) * 8 + k];
    out[o] = float(sum);
  }
  return out;
}

int test_step(const Safetensors& request, const Safetensors& steps, const Safetensors& ops, const Safetensors& model, int step, double bar) {
  std::printf("step %d\n", step);
  const std::string name = "step" + std::to_string(step);
  const auto weight = [&](const char* tensor) { return std::string(prefix) + tensor; };
  const auto segments = values(request.at("segments"));
  const float sigma = float(values(request.at("sigmas"))[step]);
  const TensorView& x_view = steps.at(name + ".x_in_video");
  const int t = int(x_view.shape[1]), lat_h = int(x_view.shape[2]), lat_w = int(x_view.shape[3]);
  const int audio_t = int(steps.at(name + ".x_in_audio").shape[2]);
  std::vector<unsigned char> unused;
  int failures = 0;

  const auto video_w = upload<__nv_bfloat16>(model.at(weight("video_patch_proj.weight"))),
             audio_w = upload<__nv_bfloat16>(model.at(weight("audio_patch_proj.weight")));
  const auto video_b = upload<float>(model.at(weight("video_patch_proj.bias"))),
             audio_b = upload<float>(model.at(weight("audio_patch_proj.bias")));
  const auto latent = upload<float>(x_view), audio = upload<float>(steps.at(name + ".x_in_audio")),
             cond_video = upload<float>(request.at("cond_video")), cond_audio = upload<float>(request.at("cond_audio"));
  const DeviceBuf<float> video_rows(std::size_t(t) * (lat_h / 2) * (lat_w / 2) * video_in),
      audio_rows(std::size_t(2) * audio_t * audio_in);
  const float sigma_v = std::fmax(sigma, 1e-6f);
  const float audio_scale = scalar(request.at("audio_scale"));
  const float carry = audio_scale == 1.f
                          ? 1.f
                          : tela::model::shift_sigma(sigma_v, scalar(request.at("shift_video")), scalar(request.at("shift_audio"))) / sigma_v;
  embed::patchify(latent.ptr, t, lat_h, lat_w, video_rows.ptr, nullptr);
  embed::pack_audio(audio.ptr, audio_t, carry, audio_rows.ptr, nullptr);

  int cond_video_next = 0, cond_audio_next = 0;
  for (std::size_t s = 0; s < segments.size() / 6; ++s) {
    const int begin = int(segments[s * 6]), n = int(segments[s * 6 + 1]) - begin;
    const auto kind = static_cast<layout::Kind>(int(segments[s * 6 + 2]));
    if (kind == layout::Kind::text) continue;
    const bool is_audio = kind == layout::Kind::audio || kind == layout::Kind::cond_audio || kind == layout::Kind::ref_audio;
    const float* rows = nullptr;
    if (kind == layout::Kind::video) rows = video_rows.ptr;
    else if (kind == layout::Kind::audio) rows = audio_rows.ptr;
    else if (is_audio) rows = cond_audio.ptr + std::size_t(std::exchange(cond_audio_next, cond_audio_next + n)) * audio_in;
    else rows = cond_video.ptr + std::size_t(std::exchange(cond_video_next, cond_video_next + n)) * video_in;
    const DeviceBuf<__nv_bfloat16> y(std::size_t(n) * hidden);
    embed::project(rows, n, is_audio ? audio_in : video_in, is_audio ? audio_w.ptr : video_w.ptr, is_audio ? audio_b.ptr : video_b.ptr, y.ptr, nullptr);
    failures += !within("rows " + std::to_string(begin) + ".." + std::to_string(begin + n), download_f64(y, unused), rows_of(ops.at("h"), begin, n), bar);
  }

  const TensorView& positions_view = request.at("positions");
  const int rope_rows = int(positions_view.shape[0]);
  const auto positions = upload<double>(positions_view);
  const auto inv_freq = upload<float>(model.at(weight("rope.inv_freq"))), table = upload<float>(model.at(weight("adaln_t_table")));
  const DeviceBuf<__nv_bfloat16> rope(std::size_t(rope_rows) * 48 * 4);
  embed::build_rope(positions.ptr, rope_rows, inv_freq.ptr, rope.ptr, nullptr);
  failures += !within("rope table", download_f64(rope, unused), ops.at("rope_table"), bar);

  const auto unique_t = values(steps.at(name + ".unique_t"));
  const std::vector<float> t_floats(unique_t.begin(), unique_t.end());
  const DeviceBuf<float> curve_t(t_floats), curve(t_floats.size() * 8);
  embed::sample_curve(table.ptr, curve_t.ptr, int(t_floats.size()), curve.ptr, nullptr);
  failures += !within("curve rows", download_f64(curve, unused), ops.at("t_emb"), bar);

  const auto mod_segments = values(steps.at(name + ".mod_segments"));
  const int video_mod_row = int(mod_segments.back()) / 3;
  const int video_begin = int(segments[segments.size() - 6]), n = int(segments[segments.size() - 5]) - video_begin;
  const auto shift_scale = head_modulation(model, ops.at("t_emb"), video_mod_row);
  DeviceBuf<float> shift(hidden), scale(hidden), head_rows(std::size_t(n) * video_in);
  const auto head_b = upload<float>(model.at(weight("final_layer.video_out.bias")));
  shift.upload(shift_scale.data(), hidden);
  scale.upload(shift_scale.data() + hidden, hidden);
  const auto norm_weight = upload<__nv_bfloat16>(model.at(weight("final_layer.norm.weight"))),
             head_w = upload<__nv_bfloat16>(model.at(weight("final_layer.video_out.weight")));
  const TensorView x_out = rows_of(ops.at("block49.x_out"), video_begin, n);
  const auto x = upload<__nv_bfloat16>(x_out);
  embed::run_head(x.ptr, n, norm_weight.ptr, eps, shift.ptr, scale.ptr, head_w.ptr, head_b.ptr, video_in, head_rows.ptr, nullptr);
  failures += !within("final layer rows", download_f64(head_rows, unused), ops.at("final_video"), bar);

  const auto gold_rows = upload<float>(ops.at("final_video"));
  const DeviceBuf<float> denoised(latent.count);
  embed::denoise(gold_rows.ptr, t, lat_h, lat_w, latent.ptr, sigma, denoised.ptr, nullptr);
  failures += !within("denoised (golden rows)", download_f64(denoised, unused), steps.at(name + ".denoised_video"), 0.0);
  embed::denoise(head_rows.ptr, t, lat_h, lat_w, latent.ptr, sigma, denoised.ptr, nullptr);
  failures += !within("denoised (our head)", download_f64(denoised, unused), steps.at(name + ".denoised_video"), bar);
  return failures;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_embed_golden", [] {
    const double bar = spread_bar();
    const std::filesystem::path checkpoint = check::checkpoint();
    const Safetensors request(check::data("p01/crush-05mp/request.safetensors")), steps(check::data("p01/crush-05mp/steps.safetensors")),
        model(checkpoint);
    int failures = 0;
    for (const int step : {0, 2}) {
      const Safetensors ops(check::data("p01/crush-05mp/ops-step" + std::to_string(step) + ".safetensors"));
      failures += test_step(request, steps, ops, model, step, bar);
    }
    require(failures == 0, std::to_string(failures) + " tensors outside the bar");
  });
}
