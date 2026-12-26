#include "common/gpu_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/layout.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

constexpr const char* k_controlnet = "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors";

model::Request make_small_control_request() {
  constexpr int text_rows = 16;
  constexpr int vt = 2, vh = 8, vw = 8;
  constexpr int v_rows = vt * (vh / 2) * (vw / 2);
  constexpr int audio_t = 4;
  constexpr int a_rows = model::audio_streams * audio_t;

  const std::vector<layout::Segment> segs = {
      {0, text_rows, layout::Kind::text, 0, 0, 0, false},
      {text_rows, text_rows + a_rows, layout::Kind::audio, 0, 0, 0, false},
      {text_rows + a_rows, text_rows + a_rows + v_rows, layout::Kind::video, vt, vh / 2, vw / 2, false},
  };
  const int total_rows = text_rows + a_rows + v_rows;
  std::vector<double> pos(std::size_t(total_rows) * 3, 0.0);
  for (int i = 0; i < v_rows; ++i) {
    const int r = text_rows + a_rows + i;
    pos[std::size_t(r) * 3 + 0] = double(i / 16);
    pos[std::size_t(r) * 3 + 1] = double((i / 4) % 4);
    pos[std::size_t(r) * 3 + 2] = double(i % 4);
  }
  const std::vector<std::uint8_t> tags(text_rows, 0);

  model::Request req;
  req.layout = layout::regroup(segs, pos, tags);
  req.video_t = vt;
  req.video_h = vh;
  req.video_w = vw;
  req.audio_t = audio_t;
  req.sigmas = {1.0f, 0.5f, 0.0f};
  req.sampler = model::Sampler::euler;
  req.shift_video = model::shift_video;
  req.shift_audio = model::shift_audio;
  req.control = {.strength = 1.5f, .start = 0.0f, .end = 1.0f};

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.f, 0.5f);

  req.text.resize(std::size_t(text_rows) * model::text_dim);
  for (__nv_bfloat16& v : req.text) v = __float2bfloat16(dist(rng));

  const std::size_t vf = std::size_t(model::latent_channels) * vt * vh * vw;
  const std::size_t af = std::size_t(model::audio_in) * model::audio_streams * audio_t;
  req.video.resize(vf);
  req.audio.resize(af);
  req.control_latent.resize(vf);
  for (float& v : req.video) v = dist(rng);
  for (float& v : req.audio) v = dist(rng);
  for (float& v : req.control_latent) v = dist(rng);
  req.noise_video = req.clean_video = req.video;
  req.noise_audio = req.clean_audio = req.audio;
  return req;
}

void check_finite_and_parity(const char* label, const std::vector<float>& ref, const std::vector<float>& got,
                             int resident) {
  check::require(ref.size() == got.size() && !ref.empty(), "video latent sizes must match");
  std::size_t non_finite = 0;
  double max_abs_diff = 0.0;
  double l2_sum = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float a = ref[i], b = got[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      ++non_finite;
      continue;
    }
    max_abs_diff = std::max(max_abs_diff, std::fabs(double(a) - double(b)));
    l2_sum += double(b) * double(b);
  }
  const double rms = std::sqrt(l2_sum / double(ref.size()));
  std::printf("%s (resident=%d/%d): non_finite=%zu max_abs_diff=%g rms=%.4f\n", label, resident, model::block_count,
              non_finite, max_abs_diff, rms);
  check::require(non_finite == 0, std::string(label) + ": must produce 0 NaN/Inf values");
  check::require(rms > 0.05, std::string(label) + ": output must be non-degenerate (non-black)");
  check::require(max_abs_diff == 0.0, std::string(label) + ": must match reference bit-exact");
}

}  // namespace

int main() {
  return test_gpu::run("controlnet_stream_parity", [] {
    const fs::path ckpt = check::checkpoint();
    const fs::path cn_path = check::model(k_controlnet);
    const gpu::Profile profile = gpu::pick(gpu::read(0), {.weights = linear::Format::int8});
    if (profile.precision.weights != linear::Format::int8)
      throw check::Skip{"stream parity regression requires an INT8-capable GPU"};

    gpu::Stream stream = gpu::Stream::create(false);
    model::Model model;
    model.profile = profile;
    model.plan = plan::open(plan::Settings{});
    model.controlnet = model::controlnet::load(cn_path, linear::Format::int8, stream);
    const lora::Stack empty_lora;
    model::load(model, ckpt, empty_lora, stream);

    const model::Request req = make_small_control_request();
    const plan::Settings attention{};

    model.vram_budget = 0;
    model::prepare(model, req, attention, 0, stream);
    const int base_resident = model.resident_blocks;
    const model::Result base_res = model::render(model, req, attention, stream);
    check_finite_and_parity("base", base_res.video, base_res.video, base_resident);

    const std::size_t budget_16gb = std::size_t(13824) << 20;
    model.vram_budget = budget_16gb;
    model::prepare(model, req, attention, 0, stream);
    const int res_16gb = model.resident_blocks;
    check::require(res_16gb < model::block_count && model.buffers.stream_ring != nullptr,
                   "13.5 GiB budget must stream DiT blocks with active stream_ring");
    check::require(res_16gb < base_resident, "13.5 GiB budget must stream more blocks than full VRAM");
    const model::Result streamed_16gb = model::render(model, req, attention, stream);
    check_finite_and_parity("stream_13.5gb", base_res.video, streamed_16gb.video, res_16gb);

    const std::size_t budget_tight =
        model.controlnet->heap.used() + model.weights.non_block_bytes + (std::size_t(2) << 30);
    model.vram_budget = budget_tight;
    model::prepare(model, req, attention, 0, stream);
    const int res_tight = model.resident_blocks;
    check::require(res_tight < res_16gb && model.buffers.stream_ring != nullptr,
                   "tight budget must exercise deeper streaming residency");
    const model::Result streamed_tight = model::render(model, req, attention, stream);
    check_finite_and_parity("stream_tight", base_res.video, streamed_tight.video, res_tight);

    plan::close(model.plan);
    model.controlnet.reset();
  });
}
