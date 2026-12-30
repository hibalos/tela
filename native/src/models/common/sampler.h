#pragma once

#include "models/common/spectral.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {

enum class Sampler : std::uint8_t {
  lcm,
  euler,
  piflow,
  res_multistep,
  res_2s,
  er_sde,
  euler_ancestral,
  dpmpp_2m,
  dpmpp_2m_sde,
  dpmpp_3m_sde,
};
inline constexpr std::size_t k_sampler_count = static_cast<std::size_t>(Sampler::dpmpp_3m_sde) + 1;
static_assert(k_sampler_count == 10 && static_cast<std::size_t>(Sampler::lcm) == 0);

inline constexpr std::pair<std::string_view, Sampler> sampler_names[] = {
    {"lcm", Sampler::lcm},
    {"euler", Sampler::euler},
    {"piflow", Sampler::piflow},
    {"res_multistep", Sampler::res_multistep},
    {"res_2s", Sampler::res_2s},
    {"er_sde", Sampler::er_sde},
    {"euler_ancestral", Sampler::euler_ancestral},
    {"dpmpp_2m", Sampler::dpmpp_2m},
    {"dpmpp_2m_sde", Sampler::dpmpp_2m_sde},
    {"dpmpp_3m_sde", Sampler::dpmpp_3m_sde},
};
static_assert(std::size(sampler_names) == k_sampler_count);

inline constexpr double k_res_2s_c2 = 0.5;

constexpr int history_count(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_2s:
    case Sampler::euler_ancestral: return 0;
    case Sampler::res_multistep:
    case Sampler::dpmpp_2m:
    case Sampler::dpmpp_2m_sde: return 1;
    case Sampler::er_sde:
    case Sampler::dpmpp_3m_sde: return 2;
  }
  return 0;
}

constexpr int stage_count(Sampler sampler) noexcept {
  return sampler == Sampler::res_2s ? 2 : 1;
}

constexpr bool needs_step_noise(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::er_sde:
    case Sampler::euler_ancestral:
    case Sampler::dpmpp_2m_sde:
    case Sampler::dpmpp_3m_sde: return true;
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_multistep:
    case Sampler::res_2s:
    case Sampler::dpmpp_2m: return false;
  }
  return false;
}

constexpr bool supports_spectral_trace(Sampler sampler) noexcept {
  return stage_count(sampler) == 1 && (!needs_step_noise(sampler) || sampler == Sampler::lcm);
}

constexpr spectral::TailConfig spectral_tail_policy(Sampler sampler) noexcept {
  return sampler == Sampler::lcm ? spectral::TailConfig{2, 0.5} : spectral::TailConfig{1, 0.0};
}

constexpr bool is_posterior_mean_sampler(Sampler sampler) noexcept {
  return sampler == Sampler::euler || sampler == Sampler::res_multistep || sampler == Sampler::dpmpp_2m;
}

struct EvalPoint {
  int step = 0;
  int stage = 0;
  float sigma = 0.f;
  float sigma_next = 0.f;
};

int noise_count(Sampler sampler, std::span<const float> sigmas);
bool has_substep(Sampler sampler, std::span<const float> sigmas, int step);
int nfe_count(Sampler sampler, std::span<const float> sigmas);
float substep_sigma(Sampler sampler, std::span<const float> sigmas, int step);
std::vector<EvalPoint> eval_schedule(Sampler sampler, std::span<const float> sigmas);

struct StepCoeffs {
  float c_x = 0.f;
  float w0 = 0.f;
  float w1 = 0.f;
  float w2 = 0.f;
  float c_eps = 0.f;
};

StepCoeffs substep_coeffs(Sampler sampler, std::span<const float> sigmas, int step);
StepCoeffs step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift = 0.f);

inline float shift_sigma(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

inline float diff_threshold_for_step(std::span<const float> sigmas, int step, bool diff_diffusion,
                                     bool for_output = false) noexcept {
  if (!diff_diffusion || sigmas.size() < 2 || !(sigmas.front() > 0.f)) return -1.f;
  const int steps = int(sigmas.size()) - 1;
  if (step < 0 || step >= steps) return -1.f;
  const float sigma_next = sigmas[std::size_t(step + 1)];
  if (for_output && (step + 1 >= steps || sigma_next <= 0.f)) return -1.f;
  return std::clamp(sigma_next / sigmas.front(), 0.f, 1.f);
}

std::vector<float> shifted_schedule(int steps, float shift, float max_raw_t = 1.f,
                                    float final_step_size_scale = 0.5f, float min_raw_t = 0.f);

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold = -1.f);
void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold = -1.f, std::size_t video_floats = 0);
void linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps, std::size_t floats,
            StepCoeffs coeffs, cudaStream_t stream);
void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

}

}
