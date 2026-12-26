#include "common/gpu_support.h"

#include "models/common/sampler.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using test_gpu::DeviceBuf;

constexpr double k_rel_l2_bar = 1e-6;

float range_timestep_for(const Modulation& mod, int row) {
  for (const norm::Range& rng : mod.ranges) {
    if (row >= rng.begin && row < rng.end) {
      const int idx = rng.mod / modalities;
      check::require(idx >= 0 && idx < int(mod.timesteps.size()), "modulation timestep index in bounds");
      return mod.timesteps[std::size_t(idx)];
    }
  }
  check::require(false, "row not covered by modulation ranges");
  return 0.f;
}

Request build_test_request(int video_t, int video_h, int video_w, int audio_t, int pin_t, int pin_a) {
  Request req;
  req.video_t = video_t;
  req.video_h = video_h;
  req.video_w = video_w;
  req.audio_t = audio_t;
  req.visual_aug = k_visual_pin;
  req.audio_aug = 1.f;
  req.shift_video = 12.f;
  req.shift_audio = 3.f;
  req.audio_scale = req.shift_video / req.shift_audio;
  req.sampler = Sampler::euler;
  req.sigmas = {0.8f, 0.05f, 0.02f, 5e-4f, 0.0f};

  const int text_rows = 4;
  const int ref_rows = 4;
  const int v_patches = video_t * (video_h / 2) * (video_w / 2);
  const int a_rows = audio_streams * audio_t;
  const int total_rows = text_rows + ref_rows + v_patches + a_rows;
  const std::array<layout::Segment, 4> segs{{
      {0, text_rows, layout::Kind::text, 0, 0, 0, false},
      {text_rows, text_rows + ref_rows, layout::Kind::ref_img, 1, 2, 2, false},
      {text_rows + ref_rows, text_rows + ref_rows + a_rows, layout::Kind::audio, 0, 0, 0, false},
      {text_rows + ref_rows + a_rows, total_rows, layout::Kind::video, video_t, video_h / 2, video_w / 2, false},
  }};
  const std::vector<double> pos(std::size_t(total_rows) * 3, 0.0);
  const std::vector<std::uint8_t> tags(std::size_t(text_rows), 1);
  req.layout = layout::regroup(segs, pos, tags);

  const std::size_t hw = std::size_t(video_h) * std::size_t(video_w);
  const std::size_t video_floats = std::size_t(latent_channels) * std::size_t(video_t) * hw;
  const std::size_t a_lanes = std::size_t(audio_in) * std::size_t(audio_streams);
  const std::size_t audio_floats = a_lanes * std::size_t(audio_t);

  req.mask_video.assign(video_floats, 1.f);
  for (int c = 0; c < latent_channels; ++c)
    for (int t = 0; t < pin_t; ++t)
      std::fill_n(req.mask_video.data() + (std::size_t(c) * video_t + t) * hw, hw, 0.f);

  req.mask_audio.assign(audio_floats, 1.f);
  for (std::size_t l = 0; l < a_lanes; ++l)
    std::fill_n(req.mask_audio.data() + l * std::size_t(audio_t), pin_a, 0.f);

  return req;
}

void run_prefix_noise_aug_gpu_oracle() {
  constexpr int k_video_t = 7, k_video_h = 8, k_video_w = 8, k_audio_t = 20;
  constexpr int k_pin_t = 3, k_pin_a = 8;
  const std::size_t hw = std::size_t(k_video_h) * std::size_t(k_video_w);
  const std::size_t video_floats = std::size_t(latent_channels) * std::size_t(k_video_t) * hw;
  const std::size_t audio_floats = std::size_t(audio_in) * std::size_t(audio_streams) * std::size_t(k_audio_t);
  const std::size_t floats = video_floats + audio_floats;

  Request req = build_test_request(k_video_t, k_video_h, k_video_w, k_audio_t, k_pin_t, k_pin_a);
  const int v_first = req.layout.engine_row[req.layout.segments[3].begin];
  const int ref_first = req.layout.engine_row[req.layout.segments[1].begin];
  const int patches_per_frame = (k_video_h / 2) * (k_video_w / 2);

  test_gpu::Rng rng(0x5A17C0DEULL);
  const std::vector<float> h_x = test_gpu::rand_f32(rng, floats, 1.5, -0.2);
  const std::vector<float> h_noise = test_gpu::rand_f32(rng, floats, 1.0, 0.0);
  const std::vector<float> h_clean = test_gpu::rand_f32(rng, floats, 1.2, 0.3);
  const std::vector<float> h_model_out = test_gpu::rand_f32(rng, floats, 1.3, -0.1);
  std::vector<float> h_mask(floats);
  std::copy(req.mask_video.begin(), req.mask_video.end(), h_mask.begin());
  std::copy(req.mask_audio.begin(), req.mask_audio.end(), h_mask.begin() + std::ptrdiff_t(video_floats));

  test_gpu::VramScope vram;
  {
    const DeviceBuf<float> d_x(h_x), d_noise(h_noise), d_clean(h_clean), d_mask(h_mask);
    DeviceBuf<float> d_x_in(floats), d_x_legacy(floats), d_den(floats), d_den_legacy(floats);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, video_floats, floats};
    cudaStream_t stream = nullptr;

    std::vector<std::vector<float>> baseline_in(4), baseline_out(4);
    for (int step = 0; step < 4; ++step) {
      const float sigma = req.sigmas[std::size_t(step)];
      req.prefix_noise_aug = 0.f;
      req.visual_aug = k_visual_pin;
      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);

      const float sigma_v = std::max(sigma, 1e-6f);
      const float audio_factor = (sigma_v / shift_sigma(sigma_v, req.shift_video, req.shift_audio)) / req.audio_scale;
      d_x_legacy.poison_nan(stream);
      steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_x_legacy.ptr, video_floats, floats,
                        req.visual_aug, audio_factor, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      baseline_in[std::size_t(step)] = d_x_in.download();
      const std::vector<float> legacy_in = d_x_legacy.download();
      check::require(test_gpu::max_abs(baseline_in[std::size_t(step)], legacy_in) == 0.0,
                     "aug=0 mask_input must be bit-exact vs legacy at step " + std::to_string(step));

      d_den.upload(h_model_out);
      mask_output(req, lat, step, d_den.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      baseline_out[std::size_t(step)] = d_den.download();

      req.visual_aug = 1.0f;
      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);
      steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_x_legacy.ptr, video_floats, floats, 1.0f,
                        audio_factor, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      check::require(test_gpu::max_abs(d_x_in.download(), d_x_legacy.download()) == 0.0,
                     "aug=0 with visual_aug=1.0 must be bit-exact vs legacy");
    }

    req.visual_aug = k_visual_pin;
    req.prefix_noise_aug = 0.05f;
    for (int step = 0; step < 4; ++step) {
      const float sigma = req.sigmas[std::size_t(step)];
      const float t_v = 1.f - std::max(sigma, 1e-6f);
      const float t_pin = pinned_video_timestep(req.prefix_noise_aug, sigma, k_visual_pin);

      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);
      d_den.upload(h_model_out);
      mask_output(req, lat, step, d_den.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> got_in = d_x_in.download();
      const std::vector<float> got_out = d_den.download();

      std::vector<float> pin_got, active_got, active_want, out_pin_got, out_pin_want, out_act_got, out_act_want;
      std::vector<double> pin_want_f64;
      for (std::size_t i = 0; i < video_floats; ++i) {
        if (h_mask[i] == 0.f) {
          pin_got.push_back(got_in[i]);
          pin_want_f64.push_back(double(t_pin) * double(h_clean[i]) + (1.0 - double(t_pin)) * double(h_noise[i]));
          out_pin_got.push_back(got_out[i]);
          out_pin_want.push_back(h_clean[i]);
        } else {
          active_got.push_back(got_in[i]);
          active_want.push_back(h_x[i]);
          out_act_got.push_back(got_out[i]);
          out_act_want.push_back(h_model_out[i]);
        }
      }

      const test_gpu::Parity p_pin = test_gpu::compare_parity(pin_got.data(), pin_want_f64.data(), pin_got.size(), true);
      check::require(p_pin.rel_l2 <= k_rel_l2_bar,
                     "pinned mask_input rel_l2 exceeded bar at step " + std::to_string(step) + ": " +
                         std::to_string(p_pin.rel_l2));
      check::require(test_gpu::max_abs(out_pin_got, out_pin_want) == 0.0,
                     "pinned mask_output must equal clean bit-exact at step " + std::to_string(step));
      check::require(test_gpu::max_abs(active_got, active_want) == 0.0,
                     "active mask_input must equal x bit-exact at step " + std::to_string(step));
      check::require(test_gpu::max_abs(out_act_got, out_act_want) == 0.0,
                     "active mask_output must equal model_out bit-exact at step " + std::to_string(step));

      check::require(test_gpu::max_abs(got_in.data() + video_floats,
                                       baseline_in[std::size_t(step)].data() + video_floats, audio_floats) == 0.0,
                     "audio mask_input must be bit-exact invariant to prefix_noise_aug at step " + std::to_string(step));
      check::require(test_gpu::max_abs(got_out.data() + video_floats,
                                       baseline_out[std::size_t(step)].data() + video_floats, audio_floats) == 0.0,
                     "audio mask_output must be bit-exact invariant to prefix_noise_aug at step " +
                         std::to_string(step));

      const Modulation mod = assign_modulation(req, sigma);
      check::require(range_timestep_for(mod, v_first) == t_pin,
                     "assign_modulation pinned video timestep must match mask_input t_pin");
      check::require(range_timestep_for(mod, v_first + k_pin_t * patches_per_frame) == t_v,
                     "assign_modulation active video timestep must equal t_v");
      check::require(range_timestep_for(mod, ref_first) == std::max(t_v, req.visual_aug),
                     "assign_modulation ref_img must remain at max(t_v, visual_aug)");
    }
  }
  vram.check_clean("h3_prefix_noise_aug");
}

}

int main() {
  return test_gpu::run("h3_prefix_noise_aug", [] { run_prefix_noise_aug_gpu_oracle(); });
}
