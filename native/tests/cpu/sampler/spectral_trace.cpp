#include "common/bf16_support.h"
#include "core/math.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/spark/reblock.h"
#include "models/common/spectral.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/pack.h"
#include "common/spectral_oracle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace tela::spectral;
using namespace tela::model::coarse;
using tela::model::Sampler;
namespace model = tela::model;

namespace {

std::vector<float> gaussian(std::mt19937_64& rng, std::size_t count, double scale = 1.0) {
  std::normal_distribution<double> dist(0.0, scale);
  std::vector<float> out(count);
  for (float& v : out) v = float(dist(rng));
  return out;
}

double mean_square(const std::vector<float>& v) {
  double sum = 0.0;
  for (float x : v) sum += double(x) * x;
  return sum / double(v.size());
}

void require_near(double got, double want, double tol, const std::string& what) {
  check::require(std::abs(got - want) <= tol,
                 what + ": got " + std::to_string(got) + ", want " + std::to_string(want) + " +- " + std::to_string(tol));
}

void require_throw(auto&& call, const std::string& part, const std::string& what) {
  const std::string message = check::error_of(call);
  check::require(!message.empty() && message.find(part) != std::string::npos,
                 what + ": expected a throw naming \"" + part + "\", got \"" + message + "\"");
}

void test_noise_floor() {
  require_near(noise_floor(0.8, 0.01), 0.1414, 1e-4, "floor at t=0.8");
  require_near(noise_floor(0.9231, 0.01), 0.803, 1e-3, "floor at t=0.9231");
  check::require(noise_floor(0.0, 0.01) == 0.0 && noise_floor(-0.5, 0.01) == 0.0, "floor is 0 at t<=0");
  check::require(std::isinf(noise_floor(1.0, 0.01)) && std::isinf(noise_floor(1.5, 0.01)), "floor is inf at t>=1");
  check::require(noise_floor(0.3, 0.01) < noise_floor(0.6, 0.01), "floor grows with t");
}

void test_kappa() {
  for (const double t : {0.05, 0.3, 0.5, 0.9, 1.0})
    for (const double r : {1.0, 1.2, 1.7, 2.5}) {
      const double k = kappa(t, r), tilde = align_timestep(t, r);
      require_near(k * (1.0 - t) / r, 1.0 - tilde, 1e-12, "kappa(1-t)/r == 1-t_tilde");
      require_near(k * t, tilde, 1e-12, "kappa t == t_tilde");
    }
  require_near(effective_ratio(30, 54, 60, 108), 2.0, 1e-12, "effective ratio");
}

void test_dct() {
  std::mt19937_64 rng(11);
  for (const auto& [h, w] : {std::pair{32, 32}, std::pair{30, 54}, std::pair{46, 80}}) {
    const std::size_t count = std::size_t(h) * w * 3;
    const std::vector<float> x = gaussian(rng, count);
    std::vector<float> freq(count), back(count);
    oracle::dct2d_ortho(x.data(), freq.data(), 3, h, w);
    oracle::idct2d_ortho(freq.data(), back.data(), 3, h, w);
    check::require(check::rel_l2(back, x) < 1e-5, "dct round trip " + std::to_string(h) + "x" + std::to_string(w));
    require_near(mean_square(freq) / mean_square(x), 1.0, 1e-5, "Parseval");
  }
}

void test_expand_pure_noise() {
  std::mt19937_64 rng(21);
  const int slices = 16, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), coarse(std::size_t(slices) * h0 * w0), next(std::size_t(slices) * h1 * w1);
  oracle::init_coarse(noise.data(), eps_dct.data(), coarse.data(), slices, full_h, full_w, h0, w0);
  require_near(mean_square(coarse), 1.0, 0.06, "coarse noise variance");
  oracle::expand_and_align(coarse.data(), eps_dct.data(), next.data(), slices, full_h, full_w, h0, w0, h1, w1, 1.0f);
  require_near(mean_square(next), 1.0, 0.06, "expanded noise variance");
  std::vector<float> freq_cur(coarse.size()), freq_next(next.size());
  oracle::dct2d_ortho(coarse.data(), freq_cur.data(), slices, h0, w0);
  oracle::dct2d_ortho(next.data(), freq_next.data(), slices, h1, w1);
  double worst = 0.0;
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int x = 0; x < w0; ++x)
        worst = std::max(worst, std::abs(double(freq_next[(std::size_t(s) * h1 + y) * w1 + x]) - freq_cur[(std::size_t(s) * h0 + y) * w0 + x]));
  check::require(worst < 1e-4, "low band of the expanded noise equals x_cur: " + std::to_string(worst));
}

void test_expand_signal() {
  std::mt19937_64 rng(31);
  const int slices = 4, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const double t = 0.6;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), eps_cur(std::size_t(slices) * h0 * w0);
  oracle::init_coarse(noise.data(), eps_dct.data(), eps_cur.data(), slices, full_h, full_w, h0, w0);
  std::vector<float> x0_freq_cur(eps_cur.size(), 0.f), x0_freq_next(std::size_t(slices) * h1 * w1, 0.f);
  const std::vector<float> low = gaussian(rng, std::size_t(slices) * 6 * 8, 4.0);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < 6; ++y)
      for (int x = 0; x < 8; ++x) {
        const float v = low[(std::size_t(s) * 6 + y) * 8 + x];
        x0_freq_cur[(std::size_t(s) * h0 + y) * w0 + x] = v;
        x0_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = v;
      }
  std::vector<float> x0_cur(eps_cur.size()), x0_next(x0_freq_next.size()), x_cur(eps_cur.size());
  oracle::idct2d_ortho(x0_freq_cur.data(), x0_cur.data(), slices, h0, w0);
  oracle::idct2d_ortho(x0_freq_next.data(), x0_next.data(), slices, h1, w1);
  for (std::size_t i = 0; i < x_cur.size(); ++i) x_cur[i] = float((1.0 - t) * x0_cur[i] + t * eps_cur[i]);
  std::vector<float> got(x0_next.size()), eps_freq_next(x0_next.size(), 0.f), eps_next(x0_next.size());
  oracle::expand_and_align(x_cur.data(), eps_dct.data(), got.data(), slices, full_h, full_w, h0, w0, h1, w1, float(t));
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h1; ++y)
      for (int x = 0; x < w1; ++x)
        eps_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = eps_dct[(std::size_t(s) * full_h + y) * full_w + x];
  oracle::idct2d_ortho(eps_freq_next.data(), eps_next.data(), slices, h1, w1);
  const double r = effective_ratio(h0, w0, h1, w1), tilde = align_timestep(float(t), r);
  std::vector<float> want(got.size());
  for (std::size_t i = 0; i < want.size(); ++i) want[i] = float((1.0 - tilde) * r * x0_next[i] + tilde * eps_next[i]);
  check::require(check::rel_l2(got, want) < 1e-5, "expanded latent == (1-t~) r x0 + t~ eps");
}

void test_ring_stats() {
  std::mt19937_64 rng(41);
  const int slices = 64, h = 32, w = 32;
  const std::size_t count = std::size_t(slices) * h * w;
  const std::vector<float> noise = gaussian(rng, count);
  const RingStats white = oracle::ring_stats(noise.data(), noise.data(), slices, h, w);
  check::require(white.counts.size() == white.cross_re.size() && white.counts.size() == white.x0_power.size(), "ring vectors share a size");
  int total = 0;
  for (std::size_t ring = 0; ring < white.counts.size(); ++ring) {
    total += white.counts[ring];
    const double tol = 6.0 * std::sqrt(4.0 / (double(white.counts[ring]) * slices));
    require_near(white.x0_power[ring], 1.0, tol, "white ring power " + std::to_string(ring));
    require_near(white.cross_re[ring], white.x0_power[ring], 1e-9, "x_t == x0 cross equals power");
  }
  check::require(total == h * w, "counts cover every pixel once per slice");

  const std::vector<float> x0 = gaussian(rng, count, 2.0), eps = gaussian(rng, count);
  const double t = 0.6;
  std::vector<float> x_t(count), clean(count);
  for (std::size_t i = 0; i < count; ++i) {
    x_t[i] = float((1.0 - t) * x0[i] + t * eps[i]);
    clean[i] = float((1.0 - t) * x0[i]);
  }
  const RingStats mixed = oracle::ring_stats(x_t.data(), x0.data(), slices, h, w);
  const RingStats exact = oracle::ring_stats(clean.data(), x0.data(), slices, h, w);
  for (std::size_t ring = 0; ring < mixed.counts.size(); ++ring) {
    require_near(exact.cross_re[ring] / (1.0 - t), exact.x0_power[ring], 1e-6 * exact.x0_power[ring], "noise-free C_w == x0 power");
    const double n = double(mixed.counts[ring]) * slices;
    const double tol = 6.0 * (t / (1.0 - t)) * std::sqrt(2.0 * mixed.x0_power[ring] / n);
    require_near(mixed.cross_re[ring] / (1.0 - t), mixed.x0_power[ring], tol, "unbiased cross power ring " + std::to_string(ring));
  }
}

model::Request valid_request() {
  model::Request request;
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@0,64x112@2";
  request.sampler = model::Sampler::euler;
  request.sigmas = {1.f, 0.75f, 0.5f, 0.25f, 0.f};
  request.video_t = 4;
  request.video_h = 64;
  request.video_w = 112;
  return request;
}

RingStats law_stats(int full_side, double t, double p1, double s_area, bool alternate_sign) {
  RingStats stats;
  const int rings = full_side / 2 + 2;
  for (int w = 0; w < rings; ++w) {
    const double u = double(w) / (0.5 * full_side);
    const double power = w == 0 ? 0.0 : p1 * std::pow(u, -k_prior_alpha);
    const double wobble = alternate_sign ? (w % 2 == 0 ? 1.5 : -1.5) : 0.0;
    stats.x0_power.push_back(power * s_area);
    stats.cross_re.push_back(power * (1.0 - t) * s_area * (1.0 + wobble));
    stats.counts.push_back(w == 0 ? 0 : 16);
  }
  return stats;
}

void test_nyquist_power() {
  const double k_area = (46.0 * 80.0) / (72.0 * 128.0);
  const double prior_mu = std::log(k_prior_p1);
  const PowerEstimate none = estimate_nyquist_power(nullptr, 0.5, 46, 80, 72, 128, 48, 4);
  check::require(none.valid && none.mu == prior_mu && none.eta == 0.5 && none.mode == k_prior_p1, "null stats return the prior");
  const RingStats stats = law_stats(72, 0.5, 0.3, k_area, false);
  const PowerEstimate hot_t = estimate_nyquist_power(&stats, 0.95, 46, 80, 72, 128, 48, 4);
  check::require(hot_t.mode == k_prior_p1, "t_cur above 0.90 ignores the statistics");
  check::require(estimate_nyquist_power(&stats, 0.0, 46, 80, 72, 128, 48, 4).mode == k_prior_p1, "t_cur<=0 returns the prior");
  const RingStats empty;
  check::require(estimate_nyquist_power(&empty, 0.5, 46, 80, 72, 128, 48, 4).mode == k_prior_p1, "empty stats return the prior");

  const PowerEstimate mid = estimate_nyquist_power(&stats, 0.5, 46, 80, 72, 128, 48, 4);
  const RingStats strong = law_stats(72, 0.5, 0.4, k_area, false), weak = law_stats(72, 0.5, 0.2, k_area, false);
  const PowerEstimate up = estimate_nyquist_power(&strong, 0.5, 46, 80, 72, 128, 48, 4);
  const PowerEstimate down = estimate_nyquist_power(&weak, 0.5, 46, 80, 72, 128, 48, 4);
  check::require(mid.valid && mid.mode > k_prior_p1 && mid.mode < 0.3, "observation pulls the prior toward 0.3 and no further");
  check::require(up.mode > mid.mode && mid.mode > down.mode && down.mode > k_prior_p1, "mode is monotone in the observed power");
  check::require(mid.eta > 0.0 && mid.eta < 0.5, "observation tightens the posterior");
  const RingStats huge = law_stats(72, 0.5, 40.0, k_area, false), tiny = law_stats(72, 0.5, 1e-4, k_area, false);
  check::require(estimate_nyquist_power(&huge, 0.5, 46, 80, 72, 128, 48, 4).mode == 0.60, "mode is clamped above");
  check::require(estimate_nyquist_power(&tiny, 0.5, 46, 80, 72, 128, 48, 4).mode == 0.05, "mode is clamped below");

  const RingStats quarter = law_stats(72, 0.5, 0.3, 0.25, false);
  const PowerEstimate from_quarter = estimate_nyquist_power(&quarter, 0.5, 36, 64, 72, 128, 48, 4);
  check::require(from_quarter.mode > 0.25 && from_quarter.mode < 0.3,
                 "a 0.25x-area coarse plane recovers P1 instead of underestimating it 4x in area");
  const RingStats wobbly = law_stats(72, 0.5, 0.3, k_area, true);
  require_near(estimate_nyquist_power(&wobbly, 0.5, 46, 80, 72, 128, 48, 4).mu, mid.mu, 1e-9,
               "rings with negative cross power stay in the average (no truncation bias)");
  RingStats all_negative = stats;
  for (double& c : all_negative.cross_re) c = -std::abs(c);
  check::require(estimate_nyquist_power(&all_negative, 0.5, 46, 80, 72, 128, 48, 4).mode == k_prior_p1,
                 "a non-positive average falls back to the prior");
}

GrowthDecision decide(const RingStats* stats, double t_cur, double t_end, int cur_h, int cur_w, int full_h, int full_w) {
  return choose_next_size(stats, t_cur, t_end, 0.01, cur_h, cur_w, full_h, full_w, 48, 4);
}

void test_growth() {
  const GrowthDecision last = decide(nullptr, 0.3, 0.0, 30, 52, 46, 80);
  check::require(last.next_h == 46 && last.next_w == 80 && last.grow, "t_end<=0 goes to full");
  check::require(!decide(nullptr, 0.3, 0.0, 46, 80, 46, 80).grow, "already full does not grow");
  const GrowthDecision early = decide(nullptr, 0.9730, 0.9231, 30, 52, 46, 80);
  check::require(!early.grow && early.next_h == 30 && early.next_w == 52, "a high t_end keeps the current size");
  require_near(early.floor_val, noise_floor(0.9231, 0.01), 1e-15, "the decision carries the floor");
  const GrowthDecision late = decide(nullptr, 0.9231, 0.8, 30, 52, 46, 80);
  check::require(late.grow && late.next_h == 46 && late.next_w == 80, "floor under the prior power jumps to full");
  const GrowthDecision mid = decide(nullptr, 0.9, 0.86, 30, 52, 72, 128);
  check::require(mid.grow && mid.next_h > 30 && mid.next_h < 72, "an intermediate floor picks an intermediate size");
  const GrowthDecision thrash = decide(nullptr, 0.9, 0.9, 30, 52, 46, 80);
  check::require(!thrash.grow, "a +2 pixel step is not worth a resize");
  const RingStats strong = law_stats(46, 0.5, 0.6, 1560.0 / 3680.0, false), weak = law_stats(46, 0.5, 0.05, 1560.0 / 3680.0, false);
  const GrowthDecision grows = decide(&strong, 0.5, 0.7, 30, 52, 46, 80), stays = decide(&weak, 0.5, 0.7, 30, 52, 46, 80);
  check::require(grows.grow && grows.nyquist_power > stays.nyquist_power, "a high-power scene grows earlier than a low-power scene");
}

model::Request online_request(Sampler sampler, std::vector<float> sigmas, int full_h, int full_w, int frames) {
  model::Request request = valid_request();
  request.spectral = Config{.mode = Mode::online};
  request.sampler = sampler;
  request.sigmas = std::move(sigmas);
  request.video_h = full_h, request.video_w = full_w, request.video_t = frames;
  return request;
}

std::vector<std::pair<int, int>> trajectory(const model::Request& request) {
  const RunPlan plan = make_run_plan(request);
  std::vector<std::pair<int, int>> sizes{initial_size(plan)};
  for (int step = 0; step + 1 < plan.steps; ++step)
    sizes.push_back(next_size(plan, step, plan.sigmas[std::size_t(step)], sizes.back().first, sizes.back().second, nullptr));
  return sizes;
}

void test_trajectories() {
  const std::vector<float> lcm6 = {1.0f, 0.9730f, 0.9231f, 0.8000f, 0.5714f, 0.3333f, 0.0f};
  const std::vector<float> pi4 = {1.0f, 0.9545f, 0.8750f, 0.7000f, 0.0f};
  for (const auto& [full_h, full_w] : {std::pair{46, 80}, std::pair{54, 70}, std::pair{72, 128}, std::pair{222, 296}}) {
    const std::string tag = std::to_string(full_h) + "x" + std::to_string(full_w);
    const auto start = size_for_side(int(std::lround(0.65 * std::min(full_h, full_w))), full_h, full_w);
    const auto lcm = trajectory(online_request(Sampler::lcm, lcm6, full_h, full_w, 4));
    check::require(lcm.size() == 6 && lcm[0] == start && lcm[1] == start && lcm[2] == std::pair(full_h, full_w),
                   tag + ": 6-step lcm starts at 0.65 and jumps once to full after step 1");
    check::require(lcm[3] == lcm[2] && lcm[4] == lcm[2] && lcm[5] == lcm[2], tag + ": 6-step lcm stays full");
    const auto pi = trajectory(online_request(Sampler::piflow, pi4, full_h, full_w, 4));
    check::require(pi.size() == 4 && pi[0] == start && pi[1] == start && pi[2] == std::pair(full_h, full_w) && pi[3] == pi[2],
                   tag + ": 4-step piflow holds 0.65 then jumps once to full");
  }
  check::require(trajectory(online_request(Sampler::euler, {1.f, 0.9f, 0.5f, 0.f}, 222, 296, 1)).front() == size_for_side(144, 222, 296),
                 "the default still starts at 0.65, not 0.25");
  model::Request tiny = online_request(Sampler::lcm, {1.f, 0.f}, 46, 80, 4);
  check::require(trajectory(tiny).front() == std::pair(46, 80), "a single step runs at full size");

  std::vector<float> ramp(31);
  for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = 1.f - float(i) / 30.f;
  for (const auto& [full_h, full_w, frames, min_scale] : {std::tuple{222, 296, 1, 0.25f}, std::tuple{222, 296, 1, 0.f}, std::tuple{72, 128, 4, 0.f},
                                                         std::tuple{46, 80, 4, 0.4f}}) {
    model::Request request = online_request(Sampler::euler, ramp, full_h, full_w, frames);
    request.spectral.min_scale = min_scale;
    const auto sizes = trajectory(request);
    std::vector<std::pair<int, int>> distinct;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      if (i > 0) check::require(sizes[i].first >= sizes[i - 1].first && sizes[i].second >= sizes[i - 1].second, "ramp never shrinks");
      if (distinct.empty() || distinct.back() != sizes[i]) distinct.push_back(sizes[i]);
    }
    check::require(distinct.size() >= 3 && distinct.back() == std::pair(full_h, full_w),
                   "a 30-step euler run ramps through intermediate sizes to full: " + std::to_string(full_h) + "x" + std::to_string(full_w));
  }
}

void test_schedule() {
  const auto sized = parse_schedule("30x54@0, 38x68@1 ,46x80@2", 64, 112, 4);
  check::require(sized.size() == 3 && sized[0].h == 30 && sized[0].w == 54 && sized[2].step == 2 && sized[2].w == 80, "HxW@step");
  const auto scaled = parse_schedule("0.5@0,1.0@2", 64, 112, 4);
  check::require(scaled.size() == 2 && scaled[0].h == 32 && scaled[0].w == 56 && scaled[1].h == 64 && scaled[1].w == 112, "scale@step");
  const auto unordered = parse_schedule("46x80@2,30x54@0", 64, 112, 4);
  check::require(unordered[0].step == 0 && unordered[1].step == 2, "stages sorted by step");
  require_throw([] { parse_schedule("31x54@0", 64, 112, 4); }, "even", "odd height");
  require_throw([] { parse_schedule("30x55@0", 64, 112, 4); }, "even", "odd width");
  require_throw([] { parse_schedule("46x80@0,30x54@1", 64, 112, 4); }, "shrink", "decreasing size");
  require_throw([] { parse_schedule("66x54@0", 64, 112, 4); }, "exceeds", "height over full");
  require_throw([] { parse_schedule("30x54@4", 64, 112, 4); }, "start at step 0", "first stage must be step 0");
  require_throw([] { parse_schedule("30x54@0,40x60@4", 64, 112, 4); }, "out of range", "step past the last");
  require_throw([] { parse_schedule("0.65@0,", 64, 112, 4); }, "empty", "trailing comma");
  require_throw([] { parse_schedule(",0.65@0", 64, 112, 4); }, "empty", "leading comma");
  require_throw([] { parse_schedule("0.65@0,,1.0@2", 64, 112, 4); }, "empty", "double comma");
  require_throw([] { parse_schedule("0.65@4294967296", 64, 112, 4); }, "whole number", "step overflow");
  require_throw([] { parse_schedule("4294967296x64@0", 64, 112, 4); }, "whole number", "dimension overflow");
  require_throw([] { parse_schedule("1.0@0,0.5@2", 64, 112, 4); }, "shrink", "decreasing scale");
  validate_schedule_syntax("0.65@0,1.0@2");
  validate_schedule_syntax("30x52@0, 46x80@2");
  for (const char* bad : {"garbage", "0.65@0,", "0.5@1", "0.5@0,0.5@0", "0.5@0,0.4@1", "31x54@0", "0.5@x"})
    require_throw([bad] { validate_schedule_syntax(bad); }, "", std::string("validate_schedule_syntax rejects ") + bad);
  require_throw([] { parse_schedule("30x54@-1", 64, 112, 4); }, "step", "negative step");
  require_throw([] { parse_schedule("30x54@1,32x56@1", 64, 112, 4); }, "duplicate", "duplicate step");
  require_throw([] { parse_schedule("30x54", 64, 112, 4); }, "@", "missing step");
  require_throw([] { parse_schedule("", 64, 112, 4); }, "empty", "empty spec");
  require_throw([] { parse_schedule("1.5@0", 64, 112, 4); }, "scale", "scale over one");
  require_throw([] { parse_schedule("abcx54@0", 64, 112, 4); }, "whole number", "garbage number");
}

void test_size_for_side() {
  check::require(size_for_side(32, 64, 112) == std::pair(32, 56), "aspect preserved");
  check::require(size_for_side(33, 64, 112) == std::pair(34, 60), "rounded to even");
  check::require(size_for_side(500, 64, 112) == std::pair(64, 112), "clamped to full");
  check::require(size_for_side(32, 112, 64) == std::pair(56, 32), "portrait");
  check::require(size_for_side(0, 64, 112) == std::pair(2, 4), "clamped to the step multiple");
}

void require_rejected(const std::string& part, const std::string& what, auto&& mutate) {
  model::Request request = valid_request();
  mutate(request);
  require_throw([&] { check_request(request); }, part, what);
}

void test_lcm_upsample() {
  const int slices = 2, h0 = 12, w0 = 20, h1 = 24, w1 = 40, full_h = 24, full_w = 40;
  const std::vector<float> ones(std::size_t(slices) * h0 * w0, 1.f), eps(std::size_t(slices) * full_h * full_w, 3.f);
  std::vector<float> up(std::size_t(slices) * h1 * w1);
  oracle::expand_and_align(ones.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (const float v : up) require_near(v, 1.0, 1e-5, "a constant field keeps its amplitude through the t=0 upsample");
  std::mt19937_64 rng(7);
  const std::vector<float> x = gaussian(rng, ones.size());
  std::vector<float> freq(x.size()), padded(up.size(), 0.f), want(up.size());
  oracle::dct2d_ortho(x.data(), freq.data(), slices, h0, w0);
  const double ratio = effective_ratio(h0, w0, h1, w1);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int xx = 0; xx < w0; ++xx)
        padded[(std::size_t(s) * h1 + y) * w1 + xx] = float(ratio * freq[(std::size_t(s) * h0 + y) * w0 + xx]);
  oracle::idct2d_ortho(padded.data(), want.data(), slices, h1, w1);
  oracle::expand_and_align(x.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (std::size_t i = 0; i < up.size(); ++i) require_near(up[i], want[i], 1e-5, "t=0 expand is the exact zero-padded DCT upsample");
}

void test_request_guards() {
  check_request(valid_request());
  model::Request large = valid_request();
  large.video_h = 222;
  large.video_w = 296;
  large.spectral.schedule_spec = "100x134@0,222x296@2";
  check_request(large);
  model::Request off = valid_request();
  off.spectral.mode = Mode::off;
  off.sampler = model::Sampler::res_2s;
  off.stop_after_step = 2;
  check_request(off);
  check::require(!footprint(off).active() && footprint(valid_request()).active(), "footprint is active only when spectral is on");

  for (const model::Sampler ok : {model::Sampler::lcm, model::Sampler::euler, model::Sampler::piflow, model::Sampler::res_multistep,
                                  model::Sampler::dpmpp_2m}) {
    model::Request accepted = valid_request();
    accepted.sampler = ok;
    check_request(accepted);
  }
  for (const model::Sampler bad : {model::Sampler::res_2s, model::Sampler::euler_ancestral, model::Sampler::er_sde,
                                   model::Sampler::dpmpp_2m_sde, model::Sampler::dpmpp_3m_sde})
    require_rejected("single-stage sampler", "unsupported sampler", [bad](model::Request& r) { r.sampler = bad; });
  require_rejected("--stop-after-step", "early stop", [](model::Request& r) { r.stop_after_step = 2; });
  require_rejected("mask", "video mask", [](model::Request& r) { r.mask_video = {0.f}; });
  require_rejected("diff-diffusion", "diff-diffusion", [](model::Request& r) { r.diff_diffusion = true; });
  require_rejected("windowed", "windowed", [](model::Request& r) { r.extra_layouts.resize(1); });
  require_rejected("keyframe-until", "keyframe-until", [](model::Request& r) { r.layout_no_kf.rows = 8; });
  require_rejected("pure-noise", "partial-noise start", [](model::Request& r) { r.sigmas.front() = 0.6f; });
  require_rejected("denoise step", "single sigma", [](model::Request& r) { r.sigmas = {1.f}; });
  require_rejected("even", "odd latent", [](model::Request& r) { r.video_h = 63; });
  require_rejected("at most", "latent over the kernel limit", [](model::Request& r) { r.video_w = 514; });
  require_rejected("--guidance", "guidance stage", [](model::Request& r) { r.guidance.mode = tela::model::CfgMode::apg; });
  require_rejected("--guidance", "slg", [](model::Request& r) { r.guidance.slg_scale = 3.f, r.guidance.slg_block_mask = 1; });
  require_rejected("out of range", "fixed step past the last step", [](model::Request& r) { r.spectral.schedule_spec = "30x54@0,64x112@4"; });
  require_rejected("exceeds", "fixed size over the latent", [](model::Request& r) { r.spectral.schedule_spec = "30x54@0,66x112@2"; });
  require_rejected("start at step 0", "fixed schedule opening late", [](model::Request& r) { r.spectral.schedule_spec = "30x54@1,64x112@2"; });
  require_rejected("--controlnet", "controlnet", [](model::Request& r) { r.control_latent = {0.f}; });
  require_rejected("at most", "no frames", [](model::Request& r) { r.video_t = 0; });
}

void test_check_shape() {
  const Config fixed{.mode = Mode::fixed, .schedule_spec = "30x52@0,46x80@2"};
  check_shape(fixed, 4, 46, 80, 4);
  check_shape(Config{.mode = Mode::online}, 1, 222, 296, 28);
  require_throw([&] { check_shape(fixed, 4, 45, 80, 4); }, "even", "odd latent height");
  require_throw([&] { check_shape(fixed, 4, 46, 514, 4); }, "at most", "latent over the kernel limit");
  for (const int bad : {0, -2}) {
    require_throw([&] { check_shape(fixed, 4, bad, 80, 4); }, "even", "non-positive latent height " + std::to_string(bad));
    require_throw([&] { check_shape(fixed, 4, 46, bad, 4); }, "even", "non-positive latent width " + std::to_string(bad));
  }
  require_throw([&] { check_shape(fixed, 0, 46, 80, 4); }, "at most", "no frames");
  require_throw([&] { check_shape(fixed, 4, 46, 80, 2); }, "out of range", "schedule step past the steps");
  require_throw([&] { check_shape(fixed, 4, 40, 80, 4); }, "exceeds", "schedule size over the latent");
}

void test_audio_head_indices() {
  using tela::layout::Kind;
  const std::vector<tela::layout::Segment> segments = {{0, 4, Kind::text, 0, 0, 0}, {4, 8, Kind::audio, 0, 0, 0},
                                                       {8, 16, Kind::video, 2, 2, 2}};
  std::vector<double> positions;
  for (int r = 0; r < 16; ++r) positions.insert(positions.end(), {double(r), 0.0, 0.0});
  const std::vector<std::uint8_t> tags(4, 1);
  const tela::layout::Layout layout = tela::layout::regroup(segments, positions, tags);
  model::Request request;
  request.audio_t = 2, request.video_t = 2, request.video_h = 4, request.video_w = 4;
  request.shift_video = 12.f, request.shift_audio = 3.f;
  request.mask_audio.assign(std::size_t(tela::model::audio_in) * tela::model::audio_streams * request.audio_t, 1.f);
  for (std::size_t c = 0; c < std::size_t(tela::model::audio_in) * tela::model::audio_streams; ++c) request.mask_audio[c * 2] = 0.f;
  const model::StepView view{&layout, 4, 4, {0.4f, 0.8f, 0.3f, 0.7f}};
  const model::StepView same{&layout, 4, 4, {0.4f, 0.4f, 0.3f, 0.3f}};
  const model::Modulation mod = model::assign_modulation(request, view);
  const model::Modulation aligned = model::assign_modulation(request, same);
  check::require(view.sigmas.video != view.sigmas.audio, "setup: video and audio sit on different sigmas");
  check::require(mod.audio_head_t.size() == std::size_t(tela::model::audio_streams) * request.audio_t,
                 "a non-uniform audio mask yields one head timestep per stream frame");
  for (const std::int32_t row : mod.audio_head_t)
    check::require(row >= 0 && row < int(mod.timesteps.size()), "audio_head_t indexes stay inside mod.timesteps");
  check::require(mod.audio_head_t[1] != aligned.audio_head_t[1],
                 "different video and audio sigmas reorder mod.timesteps, so the free-frame head index moves");
  check::require(mod.audio_head_t[0] != mod.audio_head_t[1] && mod.audio_head_t[0] == mod.audio_head_t[2],
                 "the pinned frame and the free frame get different timesteps, identically in each stream");
  check::require(mod.audio_t >= 0 && mod.audio_t < int(mod.timesteps.size()), "audio_t stays inside mod.timesteps");
}

void test_stage_attention() {
  model::Request on = valid_request();
  tela::plan::Settings spark;
  spark.variant = tela::plan::Variant::spark;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::dense,
                 "a workspace without Spark scratch stays dense across spectral stages");
  on.spectral.mode = Mode::off;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::spark, "spectral off leaves the attention plan alone");
  tela::plan::Settings dense;
  dense.variant = tela::plan::Variant::dense;
  const auto in_spark_range = [](model::Request& r, bool is_uncond) {
    tela::plan::Layout& plan = is_uncond ? r.layout_uncond.plan : r.layout.plan;
    plan.rows = 1 << 15;
    plan.segments = {{0, 1 << 15, true}};
  };
  model::Request cfg = valid_request();
  in_spark_range(cfg, false);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "a Spark-sized layout keeps Spark");
  cfg.cfg_scale = 2.f;
  cfg.text_uncond.resize(1);
  cfg.layout_uncond.rows = 1;
  check::require(cfg.has_cfg() && stage_attention(cfg, spark).variant == tela::plan::Variant::dense,
                 "a dense-only uncond layout forces dense even when the cond layout fits Spark");
  in_spark_range(cfg, true);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "Spark stays when cond and uncond both fit");
  check::require(stage_attention(valid_request(), dense).variant == tela::plan::Variant::dense, "dense stays dense");
}

void test_fixed_plan() {
  model::Request request = valid_request();
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@1,64x112@2";
  require_throw([&] { make_run_plan(request); }, "step 0", "fixed schedule must open at step 0");
  const RunPlan plan = [] {
    model::Request ok = valid_request();
    return make_run_plan(ok);
  }();
  check::require(initial_size(plan) == std::pair(30, 54), "the fixed plan opens at its first stage");
  check::require(next_size(plan, 0, 1.f, 30, 54, nullptr) == std::pair(30, 54), "no growth before the next stage");
  check::require(next_size(plan, 2, 0.5f, 30, 54, nullptr) == std::pair(64, 112), "the last two steps run at full size");
}

void test_dct_shrink_invariants() {
  const std::vector<float> id = dct_shrink_matrix(16, 16);
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 16; ++i)
      require_near(id[std::size_t(j) * 16 + i], j == i ? 1.0 : 0.0, 1e-6, "dct_shrink_matrix(n, n) is identity");

  const std::vector<float> p = dct_shrink_matrix(30, 46);
  for (int j = 0; j < 30; ++j) {
    double row_sum = 0.0;
    for (int i = 0; i < 46; ++i) row_sum += p[std::size_t(j) * 46 + i];
    require_near(row_sum, 1.0, 1e-5, "dct_shrink_matrix row sum equals 1 (DC amplitude preservation)");
  }

  const int slices = 4, in_h = 24, in_w = 32, out_h = 16, out_w = 20;
  const std::vector<float> constant(std::size_t(slices) * in_h * in_w, 3.25f);
  std::vector<float> const_out(std::size_t(slices) * out_h * out_w);
  shrink_planes_dct(constant.data(), const_out.data(), slices, in_h, in_w, out_h, out_w);
  for (const float v : const_out) require_near(v, 3.25, 1e-5, "constant plane preserves exact amplitude");

  std::vector<float> low_wave(std::size_t(in_h) * in_w), high_wave(std::size_t(in_h) * in_w);
  for (int y = 0; y < in_h; ++y)
    for (int x = 0; x < in_w; ++x) {
      low_wave[std::size_t(y) * in_w + x] =
          float(std::cos(oracle::k_pi * (y + 0.5) * 3 / in_h) * std::cos(oracle::k_pi * (x + 0.5) * 5 / in_w));
      high_wave[std::size_t(y) * in_w + x] =
          float(std::cos(oracle::k_pi * (y + 0.5) * (out_h + 2) / in_h) * std::cos(oracle::k_pi * (x + 0.5) * 2 / in_w));
    }
  std::vector<float> low_got(std::size_t(out_h) * out_w), high_got(std::size_t(out_h) * out_w);
  shrink_planes_dct(low_wave.data(), low_got.data(), 1, in_h, in_w, out_h, out_w);
  shrink_planes_dct(high_wave.data(), high_got.data(), 1, in_h, in_w, out_h, out_w);
  for (int y = 0; y < out_h; ++y)
    for (int x = 0; x < out_w; ++x) {
      const double want =
          std::cos(oracle::k_pi * (y + 0.5) * 3 / out_h) * std::cos(oracle::k_pi * (x + 0.5) * 5 / out_w);
      require_near(low_got[std::size_t(y) * out_w + x], want, 1e-5, "low-band cosine preserves exact unit amplitude");
      require_near(high_got[std::size_t(y) * out_w + x], 0.0, 1e-5, "out-of-band cosine is annihilated without aliasing");
    }

  std::mt19937_64 rng(77);
  const std::vector<float> rand_in = gaussian(rng, std::size_t(slices) * in_h * in_w);
  std::vector<float> got(std::size_t(slices) * out_h * out_w);
  shrink_planes_dct(rand_in.data(), got.data(), slices, in_h, in_w, out_h, out_w);

  std::vector<float> freq(rand_in.size()), cropped(got.size()), want(got.size());
  oracle::dct2d_ortho(rand_in.data(), freq.data(), slices, in_h, in_w);
  const double amp = std::sqrt((double(out_h) * out_w) / (double(in_h) * in_w));
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < out_h; ++y)
      for (int x = 0; x < out_w; ++x)
        cropped[(std::size_t(s) * out_h + y) * out_w + x] =
            float(amp * freq[(std::size_t(s) * in_h + y) * in_w + x]);
  oracle::idct2d_ortho(cropped.data(), want.data(), slices, out_h, out_w);
  check::require(check::rel_l2(got, want) < 1e-5, "shrink_planes_dct matches FP64 orthonormal 2D-DCT oracle");

  require_throw([] { (void)dct_shrink_matrix(0, 16); }, "invalid", "zero out_dim rejected");
  require_throw([] { (void)dct_shrink_matrix(18, 16); }, "invalid", "out_dim > in_dim rejected");
  require_throw([&] { shrink_planes_dct(nullptr, got.data(), 1, in_h, in_w, out_h, out_w); }, "invalid",
                "null src rejected");
}

tela::layout::Layout build_test_layout(bool include_cond, bool include_sheet, bool include_guide,
                                       bool sparse_guide, int video_t, int lat_h, int lat_w) {
  using tela::layout::Kind;
  using tela::layout::Segment;
  const int ph = lat_h / model::patch, pw = lat_w / model::patch;
  const std::vector<double> row_at = tela::layout::spatial_axis(lat_h, lat_h, lat_w);
  const std::vector<double> col_at = tela::layout::spatial_axis(lat_w, lat_h, lat_w);
  std::vector<Segment> segments;
  std::vector<double> positions;
  int cursor = 0;
  auto push_text = [&](int n) {
    segments.push_back({cursor, cursor + n, Kind::text, 0, 0, 0, false});
    for (int i = 0; i < n; ++i) positions.insert(positions.end(), {double(i), 0.0, 0.0});
    cursor += n;
  };
  auto push_grid = [&](Kind kind, int t, double t0, bool is_sparse) {
    const int full_n = t * ph * pw;
    const int n = is_sparse ? std::max(1, full_n / 2) : full_n;
    segments.push_back({cursor, cursor + n, kind, t, ph, pw, is_sparse});
    int emitted = 0;
    for (int k = 0; k < t && emitted < n; ++k)
      for (int i = 0; i < ph && emitted < n; ++i)
        for (int j = 0; j < pw && emitted < n; ++j, ++emitted)
          positions.insert(positions.end(), {t0 + double(k) * 5.0, row_at[i], col_at[j]});
    cursor += n;
  };
  push_text(8);
  if (include_cond) push_grid(Kind::cond, 1, 100.0, false);
  if (include_sheet) push_grid(Kind::ref_img, 1, 10.0, false);
  if (include_guide) push_grid(Kind::ref_img, video_t, 20.0, sparse_guide);
  segments.push_back({cursor, cursor + 4, Kind::audio, 0, 0, 0, false});
  for (int i = 0; i < 4; ++i) positions.insert(positions.end(), {100.0 + double(i), 0.0, 0.0});
  cursor += 4;
  push_grid(Kind::video, video_t, 100.0, false);
  return tela::layout::regroup(segments, positions, std::vector<std::uint8_t>(8, 1));
}

void test_spectral_speed_refs() {
  using tela::layout::Kind;
  const auto t2v = build_test_layout(false, false, false, false, 4, 16, 24);
  const auto i2v = build_test_layout(true, false, false, false, 4, 16, 24);
  const auto tiny_sheet = build_test_layout(false, true, false, false, 19, 16, 24);
  const auto ref2va = build_test_layout(true, true, true, false, 4, 16, 24);
  const auto sparse_only = build_test_layout(false, false, true, true, 4, 16, 24);
  const auto still_i2i = build_test_layout(false, true, false, false, 1, 16, 24);

  check::require(!should_shrink_refs(t2v), "T2V has no ref_img rows -> zero overhead");
  check::require(!should_shrink_refs(i2v), "--first-frame I2V has only cond rows -> zero overhead");
  check::require(!should_shrink_refs(tiny_sheet), "single 1-frame sheet on 19-frame clip (<10%) stays full-res");
  check::require(!should_shrink_refs(sparse_only), "sparse ref_img segments are never shrunk");
  check::require(should_shrink_refs(ref2va), "Ref2VA guide+sheet (>=10%) activates speed ref shrinking");
  check::require(should_shrink_refs(still_i2i), "I2I still with ref sheet (>=10%) activates speed ref shrinking");

  const double scale = ref_scale_for_stage(10, 16, 16, 24);
  check::require(scale < 1.0 && ref_scale_for_stage(16, 24, 16, 24) == 1.0, "ref_scale_for_stage tracks coarse vs full");
  check::require(ref_stage_size(46, 80, ref_scale_for_stage(30, 52, 46, 80)) == std::pair(30, 52),
                 "matching-aspect guide shrinks to exact coarse video latent dims");

  const auto on_lay = resize_layout(ref2va, 10, 16);
  const auto speed_lay = resize_layout(ref2va, 10, 16, scale);
  check::require(on_lay.segments.size() == ref2va.segments.size() && speed_lay.segments.size() == ref2va.segments.size(),
                 "resize_layout never drops any segment");
  check::require(speed_lay.rows < on_lay.rows && on_lay.rows < ref2va.rows,
                 "on shrinks video+target cond, speed also shrinks ref_img");

  const auto [exp_h, exp_w] = ref_stage_size(16, 24, scale);
  const std::vector<double> exp_row_at = tela::layout::aligned_spatial_axis(16, 16, 24, exp_h);
  const std::vector<double> exp_col_at = tela::layout::aligned_spatial_axis(24, 16, 24, exp_w);
  int on_cond_rows = 0, speed_cond_rows = 0;
  for (std::size_t i = 0; i < speed_lay.segments.size(); ++i) {
    const auto& s_full = ref2va.segments[i];
    const auto& s_on = on_lay.segments[i];
    const auto& s_spd = speed_lay.segments[i];
    check::require(s_on.kind == s_full.kind && s_on.t == s_full.t && s_spd.kind == s_full.kind && s_spd.t == s_full.t,
                   "segment kinds and temporal lengths preserved");
    if (s_spd.kind == Kind::cond) {
      check::require(s_on.h == 5 && s_on.w == 8 && s_spd.h == 5 && s_spd.w == 8,
                     "target-grid Kind::cond shrinks to coarse video patch grid in both on and speed");
      on_cond_rows += s_on.end - s_on.begin;
      speed_cond_rows += s_spd.end - s_spd.begin;
    } else if (s_spd.kind == Kind::ref_img) {
      check::require(s_on.h == s_full.h && s_on.w == s_full.w, "on mode keeps ref_img at full patch grid");
      check::require(s_spd.h == exp_h / model::patch && s_spd.w == exp_w / model::patch,
                     "speed mode shrinks dense ref_img to expected patch grid");
      on_cond_rows += s_on.end - s_on.begin;
      speed_cond_rows += s_spd.end - s_spd.begin;
      for (int k = 0; k < s_spd.t; ++k) {
        const int row0 = s_spd.begin + k * s_spd.h * s_spd.w;
        const int full_row0 = s_full.begin + k * s_full.h * s_full.w;
        const std::size_t eng = std::size_t(speed_lay.engine_row[row0]) * 3;
        const std::size_t full_eng = std::size_t(ref2va.engine_row[full_row0]) * 3;
        require_near(speed_lay.positions[eng], ref2va.positions[full_eng], 1e-12, "shrunk ref preserves exact t_coord");
        require_near(speed_lay.positions[eng + 1], exp_row_at[0], 1e-12, "shrunk ref uses aligned_spatial_axis y");
        require_near(speed_lay.positions[eng + 2], exp_col_at[0], 1e-12, "shrunk ref uses aligned_spatial_axis x");
      }
    }
  }

  int full_cond_rows = 0;
  for (const auto& s : ref2va.segments)
    if (s.kind == Kind::cond || s.kind == Kind::ref_img) full_cond_rows += s.end - s.begin;
  std::mt19937_64 rng(99);
  std::vector<float> cond_video = gaussian(rng, std::size_t(full_cond_rows) * model::video_in);
  const int first_cond_rows = ref2va.segments[1].end - ref2va.segments[1].begin;
  const int sheet_rows = ref2va.segments[2].end - ref2va.segments[2].begin;
  std::fill_n(cond_video.data(), std::size_t(first_cond_rows) * model::video_in, 1.75f);
  std::fill_n(cond_video.data() + std::size_t(first_cond_rows) * model::video_in,
              std::size_t(sheet_rows) * model::video_in, 2.5f);

  const std::vector<float> shrunk_on = shrink_cond_video(ref2va, cond_video, 10, 16);
  check::require(shrunk_on.size() == std::size_t(on_cond_rows) * model::video_in,
                 "on-mode shrunk cond_video matches resized layout");
  const int on_first_rows = on_lay.segments[1].end - on_lay.segments[1].begin;
  for (std::size_t i = 0; i < std::size_t(on_first_rows) * model::video_in; ++i)
    require_near(shrunk_on[i], 1.75, 1e-5, "on-mode constant Kind::cond preserves amplitude through DCT shrink");
  const std::size_t ref_floats = std::size_t(full_cond_rows - first_cond_rows) * model::video_in;
  check::require(std::memcmp(shrunk_on.data() + std::size_t(on_first_rows) * model::video_in,
                             cond_video.data() + std::size_t(first_cond_rows) * model::video_in,
                             ref_floats * sizeof(float)) == 0,
                 "on-mode keeps ref_img rows bit-exact");

  const std::vector<float> shrunk_spd = shrink_cond_video(ref2va, cond_video, 10, 16, scale);
  check::require(shrunk_spd.size() == std::size_t(speed_cond_rows) * model::video_in,
                 "speed-mode shrunk cond_video row count matches resized layout exactly");
  const int spd_first_rows = speed_lay.segments[1].end - speed_lay.segments[1].begin;
  const int spd_sheet_rows = speed_lay.segments[2].end - speed_lay.segments[2].begin;
  for (std::size_t i = 0; i < std::size_t(spd_sheet_rows) * model::video_in; ++i)
    require_near(shrunk_spd[std::size_t(spd_first_rows) * model::video_in + i], 2.5, 1e-5,
                 "constant ref_img sheet preserves amplitude through patchified DCT shrink");

  const std::vector<float> restored = shrink_cond_video(ref2va, cond_video, 16, 24, 1.0);
  check::require(restored == cond_video, "full-res restore preserves cond_video bit-exact");
  const auto full_restored = resize_layout(ref2va, 16, 24, 1.0);
  check::require(full_restored.rows == ref2va.rows && full_restored.positions == ref2va.positions &&
                     full_restored.engine_row == ref2va.engine_row &&
                     full_restored.segments.size() == ref2va.segments.size(),
                 "full-res restore is bit-exact on sharp detail steps");
  require_throw([&] { (void)shrink_cond_video(ref2va, std::span<const float>(cond_video.data(), 1), 10, 16, scale); },
                "mismatch", "mismatched cond_video size is rejected");
}

std::vector<float> unpatchify_h3_frames(const float* rows, int t, int rows_h, int rows_w) {
  const int h = rows_h * model::patch, w = rows_w * model::patch;
  std::vector<float> out(std::size_t(t) * model::latent_channels * h * w);
  const std::size_t plane = std::size_t(h) * w;
  for (int f = 0; f < t; ++f) {
    const float* frame_rows = rows + std::size_t(f) * rows_h * rows_w * model::video_in;
    float* frame_planes = out.data() + std::size_t(f) * model::latent_channels * plane;
    for (int py = 0; py < rows_h; ++py)
      for (int px = 0; px < rows_w; ++px) {
        const float* r = frame_rows + (std::size_t(py) * rows_w + px) * model::video_in;
        for (int c = 0; c < model::latent_channels; ++c) {
          float* dst = frame_planes + std::size_t(c) * plane;
          const std::size_t base = std::size_t(py * 2) * w + px * 2;
          dst[base] = r[c * 4 + 0];
          dst[base + 1] = r[c * 4 + 1];
          dst[base + w] = r[c * 4 + 2];
          dst[base + w + 1] = r[c * 4 + 3];
        }
      }
  }
  return out;
}

std::vector<float> make_textured_latent(std::mt19937_64& rng, int t, int h, int w) {
  std::normal_distribution<double> dist(0.0, 0.5);
  std::vector<float> out(std::size_t(model::latent_channels) * t * h * w);
  for (int c = 0; c < model::latent_channels; ++c)
    for (int f = 0; f < t; ++f)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          const double wave = std::cos(oracle::k_pi * (y + 0.5) * (1 + (c % 4)) / h) *
                              std::cos(oracle::k_pi * (x + 0.5) * (1 + ((c + f) % 5)) / w);
          out[((std::size_t(c) * t + f) * h + y) * w + x] = float(dist(rng) + 1.5 * wave);
        }
  return out;
}

void check_target_cond_matches_video(const tela::layout::Layout& lay, const tela::layout::Layout& full,
                                     const std::string& label) {
  using tela::layout::Kind;
  const auto& vid = lay.segments.back();
  check::require(vid.kind == Kind::video, label + ": trailing segment is video");
  const auto pos_of = [](const tela::layout::Layout& l, int row) -> std::array<double, 3> {
    const double* p = l.positions.data() + std::size_t(l.engine_row[row]) * 3;
    return {p[0], p[1], p[2]};
  };
  for (std::size_t si = 0; si < lay.segments.size(); ++si) {
    const auto& s = lay.segments[si];
    const auto& sf = full.segments[si];
    if (s.kind != Kind::cond || s.is_sparse || sf.h != full.segments.back().h || sf.w != full.segments.back().w) continue;
    check::require(s.h == vid.h && s.w == vid.w && (s.end - s.begin) == s.t * vid.h * vid.w,
                   label + ": target-grid cond matches video patch grid");
    for (int k = 0; k < s.t; ++k) {
      const double full_t = pos_of(full, sf.begin + k * sf.h * sf.w)[0];
      int vid_k = -1;
      for (int vk = 0; vk < vid.t; ++vk) {
        if (std::abs(pos_of(lay, vid.begin + vk * vid.h * vid.w)[0] - full_t) <= 1e-12) {
          vid_k = vk;
          break;
        }
      }
      for (int i = 0; i < s.h; ++i)
        for (int j = 0; j < s.w; ++j) {
          const auto pc = pos_of(lay, s.begin + (k * s.h + i) * s.w + j);
          const auto pv = pos_of(lay, vid.begin + ((vid_k >= 0 ? vid_k : 0) * vid.h + i) * vid.w + j);
          require_near(pc[0], full_t, 1e-12, label + ": cond preserves exact t");
          if (vid_k >= 0) require_near(pc[0], pv[0], 1e-12, label + ": cond t matches video t");
          require_near(pc[1], pv[1], 1e-12, label + ": cond y matches video y");
          require_near(pc[2], pv[2], 1e-12, label + ": cond x matches video x");
        }
    }
  }
}

void test_pack_target_grid_cond_resize() {
  using tela::layout::Kind;
  using tela::layout::Segment;
  std::mt19937_64 rng(468);

  const std::tuple<int, int, int, int, const char*> geometries[] = {
      {84, 46, 54, 30, "portrait_468"},
      {46, 80, 30, 52, "landscape"},
  };
  for (const auto& [full_h, full_w, coarse_h, coarse_w, tag] : geometries) {
    const int frames = 22;
    tela_inputs in{};
    in.height = full_h * model::latent_pixels;
    in.width = full_w * model::latent_pixels;
    in.frames = frames;
    in.seed = 42;
    in.prompt = "issue 468 target-grid cond alignment";

    tela::engine::PackSettings ps;
    ps.knots = {1.0f, 0.9730f, 0.9231f, 0.8000f, 0.5714f, 0.3333f, 0.0f};
    ps.audio_mode = tela::engine::AudioMode::generate;

    tela::engine::Prompt neg;
    neg.tags.assign(25, 1);
    neg.states.assign(std::size_t(25) * model::text_dim, __nv_bfloat16(0.f));

    auto run_packed_case = [&](const char* kind_tag, std::vector<tela::engine::Keyframe> kfs) {
      tela::engine::Encoded enc;
      enc.prompt.tags.assign(40, 1);
      enc.prompt.states.assign(std::size_t(40) * model::text_dim, __nv_bfloat16(0.f));
      enc.keyframes = std::move(kfs);
      const model::Request req = tela::engine::pack(enc, in, ps);
      const tela::layout::Layout uncond = tela::engine::build_uncond_layout(req.layout, neg);
      const std::string label = std::string(tag) + "/" + kind_tag;

      for (const double ref_scale : {1.0, ref_scale_for_stage(coarse_h, coarse_w, full_h, full_w)}) {
        const tela::layout::Layout r_cond = resize_layout(req.layout, coarse_h, coarse_w, ref_scale);
        const tela::layout::Layout r_uncond = resize_layout(uncond, coarse_h, coarse_w, ref_scale);
        check_target_cond_matches_video(r_cond, req.layout, label + "/cond");
        check_target_cond_matches_video(r_uncond, uncond, label + "/uncond");

        const std::vector<float> shrunk = shrink_cond_video(req.layout, req.cond_video, coarse_h, coarse_w, ref_scale);
        std::size_t exp_rows = 0;
        for (const Segment& s : r_cond.segments)
          if (s.kind == Kind::cond || s.kind == Kind::ref_img) exp_rows += std::size_t(s.end - s.begin);
        check::require(shrunk.size() == exp_rows * model::video_in, label + ": shrunk cond_video matches layout rows");

        std::size_t src_off = 0, dst_off = 0;
        for (std::size_t si = 0; si < req.layout.segments.size(); ++si) {
          const Segment& sf = req.layout.segments[si];
          const Segment& sc = r_cond.segments[si];
          if (sf.kind != Kind::cond && sf.kind != Kind::ref_img) continue;
          const std::size_t src_n = std::size_t(sf.end - sf.begin);
          const std::size_t dst_n = std::size_t(sc.end - sc.begin);
          if (sf.kind == Kind::cond) {
            const std::vector<float> src_planes =
                unpatchify_h3_frames(req.cond_video.data() + src_off * model::video_in, sf.t, sf.h, sf.w);
            const std::vector<float> got_planes =
                unpatchify_h3_frames(shrunk.data() + dst_off * model::video_in, sc.t, sc.h, sc.w);
            const int slices = sf.t * model::latent_channels;
            std::vector<float> freq(src_planes.size()), crop(got_planes.size()), want(got_planes.size());
            oracle::dct2d_ortho(src_planes.data(), freq.data(), slices, full_h, full_w);
            const double amp = std::sqrt((double(coarse_h) * coarse_w) / (double(full_h) * full_w));
            for (int s = 0; s < slices; ++s)
              for (int y = 0; y < coarse_h; ++y)
                for (int x = 0; x < coarse_w; ++x)
                  crop[(std::size_t(s) * coarse_h + y) * coarse_w + x] =
                      float(amp * freq[(std::size_t(s) * full_h + y) * full_w + x]);
            oracle::idct2d_ortho(crop.data(), want.data(), slices, coarse_h, coarse_w);
            check::require(check::rel_l2(got_planes, want) < 1e-5,
                           label + ": shrunk Kind::cond matches FP64 2D-DCT oracle");
          }
          src_off += src_n;
          dst_off += dst_n;
        }
      }

      const tela::layout::Layout restored_lay = resize_layout(req.layout, full_h, full_w, 1.0);
      const std::vector<float> restored_cv = shrink_cond_video(req.layout, req.cond_video, full_h, full_w, 1.0);
      check::require(restored_lay.positions == req.layout.positions &&
                         restored_lay.engine_row == req.layout.engine_row && restored_cv == req.cond_video,
                     label + ": full-res restore is bit-exact");

      const tela::layout::Layout one_axis_h = resize_layout(req.layout, coarse_h, full_w, 1.0);
      const tela::layout::Layout one_axis_w = resize_layout(req.layout, full_h, coarse_w, 1.0);
      check_target_cond_matches_video(one_axis_h, req.layout, label + "/1axis_h");
      check_target_cond_matches_video(one_axis_w, req.layout, label + "/1axis_w");
    };

    run_packed_case("first_frame", {{0, make_textured_latent(rng, 1, full_h, full_w), 1, full_h, full_w}});
    run_packed_case("first_and_last", {{0, make_textured_latent(rng, 1, full_h, full_w), 1, full_h, full_w},
                                       {frames - 1, make_textured_latent(rng, 1, full_h, full_w), 1, full_h, full_w}});
    run_packed_case("kf_t7", {{0, make_textured_latent(rng, 7, full_h, full_w), 7, full_h, full_w}});
  }

  const int full_h = 84, full_w = 46, coarse_h = 54, coarse_w = 30;
  const int ph = full_h / 2, pw = full_w / 2;
  const int alt_ph = ph - 4, alt_pw = pw - 4;
  const std::vector<double> row_at = tela::layout::spatial_axis(full_h, full_h, full_w);
  const std::vector<double> col_at = tela::layout::spatial_axis(full_w, full_h, full_w);
  const std::vector<double> alt_r = tela::layout::spatial_axis(alt_ph * 2, alt_ph * 2, alt_pw * 2);
  const std::vector<double> alt_c = tela::layout::spatial_axis(alt_pw * 2, alt_ph * 2, alt_pw * 2);
  std::vector<Segment> segs;
  std::vector<double> pos;
  int cur = 0;
  segs.push_back({cur, cur + 8, Kind::text, 0, 0, 0, false});
  for (int i = 0; i < 8; ++i) pos.insert(pos.end(), {double(i), 0.0, 0.0});
  cur += 8;
  auto push_seg = [&](Kind k, int t, int sh, int sw, bool sparse, const std::vector<double>& ra,
                      const std::vector<double>& ca, double t0) {
    const int n = t * sh * sw;
    segs.push_back({cur, cur + n, k, t, sh, sw, sparse});
    for (int f = 0; f < t; ++f)
      for (int i = 0; i < sh; ++i)
        for (int j = 0; j < sw; ++j) pos.insert(pos.end(), {t0 + double(f) * 5.0, ra[i], ca[j]});
    cur += n;
  };
  push_seg(Kind::cond, 1, ph, pw, false, row_at, col_at, 100.0);
  push_seg(Kind::cond, 1, ph, pw, true, row_at, col_at, 105.0);
  push_seg(Kind::cond, 1, alt_ph, alt_pw, false, alt_r, alt_c, 110.0);
  push_seg(Kind::ref_img, 1, alt_ph, alt_pw, false, alt_r, alt_c, 20.0);
  segs.push_back({cur, cur + 4, Kind::audio, 0, 0, 0, false});
  for (int i = 0; i < 4; ++i) pos.insert(pos.end(), {100.0 + double(i), 0.0, 0.0});
  cur += 4;
  push_seg(Kind::video, 2, ph, pw, false, row_at, col_at, 100.0);
  const tela::layout::Layout mixed = tela::layout::regroup(segs, pos, std::vector<std::uint8_t>(8, 1));

  std::size_t cond_rows = 0;
  for (const Segment& s : mixed.segments)
    if (s.kind == Kind::cond || s.kind == Kind::ref_img) cond_rows += std::size_t(s.end - s.begin);
  const std::vector<float> cv = gaussian(rng, cond_rows * model::video_in);

  const tela::layout::Layout on_l = resize_layout(mixed, coarse_h, coarse_w, 1.0);
  check::require(on_l.segments[1].h == coarse_h / 2 && on_l.segments[1].w == coarse_w / 2,
                 "on shrinks target-grid dense cond");
  check::require(on_l.segments[2].is_sparse && on_l.segments[2].h == ph && on_l.segments[2].w == pw,
                 "on keeps 100%-kept sparse PCRG cond untouched");
  check::require(on_l.segments[3].h == alt_ph && on_l.segments[3].w == alt_pw,
                 "on keeps non-target-grid dense cond untouched");
  check::require(on_l.segments[4].h == alt_ph && on_l.segments[4].w == alt_pw, "on keeps dense ref_img untouched");

  const std::vector<float> on_cv = shrink_cond_video(mixed, cv, coarse_h, coarse_w, 1.0);
  const std::size_t seg1_src = std::size_t(mixed.segments[1].end - mixed.segments[1].begin) * model::video_in;
  const std::size_t seg1_dst = std::size_t(on_l.segments[1].end - on_l.segments[1].begin) * model::video_in;
  const std::size_t tail_floats = cv.size() - seg1_src;
  check::require(std::memcmp(on_cv.data() + seg1_dst, cv.data() + seg1_src, tail_floats * sizeof(float)) == 0,
                 "on keeps sparse PCRG, non-target cond, and ref_img bit-exact");

  const double spd_scale = ref_scale_for_stage(coarse_h, coarse_w, full_h, full_w);
  const tela::layout::Layout spd_l = resize_layout(mixed, coarse_h, coarse_w, spd_scale);
  check::require(spd_l.segments[1].h == coarse_h / 2 && spd_l.segments[1].w == coarse_w / 2,
                 "speed shrinks target-grid dense cond");
  check::require(spd_l.segments[2].is_sparse && spd_l.segments[2].h == ph && spd_l.segments[2].w == pw,
                 "speed keeps 100%-kept sparse PCRG cond untouched");
  check::require(spd_l.segments[3].h == alt_ph && spd_l.segments[3].w == alt_pw,
                 "speed keeps non-target-grid dense cond untouched");
  check::require(spd_l.segments[4].h < alt_ph && spd_l.segments[4].w < alt_pw, "speed shrinks dense ref_img");
  const std::vector<float> spd_cv = shrink_cond_video(mixed, cv, coarse_h, coarse_w, spd_scale);
  const std::size_t pcrg_n = std::size_t(mixed.segments[2].end - mixed.segments[2].begin) * model::video_in;
  const std::size_t non_tgt_n = std::size_t(mixed.segments[3].end - mixed.segments[3].begin) * model::video_in;
  check::require(std::memcmp(spd_cv.data() + seg1_dst, cv.data() + seg1_src, (pcrg_n + non_tgt_n) * sizeof(float)) == 0,
                 "speed keeps sparse PCRG and non-target cond bit-exact");

  require_throw([&] { (void)resize_layout(mixed, full_h + 2, full_w); }, "exceeds", "upsize h rejected");
  require_throw([&] { (void)resize_layout(mixed, full_h, full_w + 2); }, "exceeds", "upsize w rejected");
  require_throw([&] { (void)resize_layout(mixed, 53, 30); }, "2x2 patches", "odd h rejected");
  require_throw([&] { (void)resize_layout(mixed, 54, 29); }, "2x2 patches", "odd w rejected");
  require_throw([&] { (void)resize_layout(mixed, 0, 30); }, "2x2 patches", "zero h rejected");
  require_throw([&] { (void)resize_layout(mixed, 54, -2); }, "2x2 patches", "negative w rejected");
  for (const double bad_s : {0.0, -0.5, 1.01, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
    require_throw([&] { (void)resize_layout(mixed, coarse_h, coarse_w, bad_s); }, "ref_scale", "bad ref_scale in resize_layout");
    require_throw([&] { (void)shrink_cond_video(mixed, cv, coarse_h, coarse_w, bad_s); }, "ref_scale",
                  "bad ref_scale in shrink_cond_video");
  }
  tela::layout::Layout bad_grid = mixed;
  bad_grid.segments[1].end -= 1;
  require_throw([&] { (void)resize_layout(bad_grid, coarse_h, coarse_w); }, "disagrees", "corrupt dense grid rejected");
  tela::layout::Layout trailing = mixed;
  trailing.segments.push_back({mixed.rows, mixed.rows + 2, Kind::audio, 0, 0, 0, false});
  require_throw([&] { (void)resize_layout(trailing, coarse_h, coarse_w); }, "trailing", "non-trailing video rejected");
  require_throw([&] { (void)shrink_cond_video(mixed, std::span<const float>(cv.data(), cv.size() - 1), coarse_h, coarse_w); },
                "mismatch", "truncated cond_video rejected");
}

void test_cfg_uncond_and_no_kf_request_guards() {
  using tela::layout::Kind;
  std::mt19937_64 rng(777);
  tela_inputs in{};
  in.height = 16 * model::latent_pixels;
  in.width = 24 * model::latent_pixels;
  in.frames = 10;
  in.seed = 7;
  in.prompt = "cfg guard";
  tela::engine::PackSettings ps;
  ps.knots = {1.f, 0.75f, 0.5f, 0.25f, 0.f};
  ps.audio_mode = tela::engine::AudioMode::generate;
  tela::engine::Encoded enc;
  enc.prompt.tags.assign(16, 1);
  enc.prompt.states.assign(std::size_t(16) * model::text_dim, __nv_bfloat16(0.f));
  enc.keyframes = {{0, make_textured_latent(rng, 1, 16, 24), 1, 16, 24}};
  model::Request base = tela::engine::pack(enc, in, ps);
  base.spectral = Config{.mode = Mode::online};
  base.cfg_scale = 3.0f;
  tela::engine::Prompt neg;
  neg.tags.assign(10, 1);
  neg.states.assign(std::size_t(10) * model::text_dim, __nv_bfloat16(0.f));
  base.text_uncond = neg.states;
  base.layout_uncond = tela::engine::build_uncond_layout(base.layout, neg);
  check_request(base);

  const auto expect_bad = [&](const char* part, const char* what, auto&& mutate) {
    model::Request r = base;
    mutate(r);
    require_throw([&] { check_request(r); }, part, what);
  };
  expect_bad("keyframe-until", "layout_no_kf", [](model::Request& r) { r.layout_no_kf.rows = 8; });
  expect_bad("keyframe-until", "layout_uncond_no_kf", [](model::Request& r) { r.layout_uncond_no_kf.rows = 8; });
  expect_bad("keyframe-until", "keyframe_until", [](model::Request& r) { r.keyframe_until = 0.2f; });
  expect_bad("keyframe-until", "cond_video_no_kf_rows", [](model::Request& r) { r.cond_video_no_kf_rows = 4; });
  expect_bad("keyframe-until", "cond_audio_no_kf_rows", [](model::Request& r) { r.cond_audio_no_kf_rows = 4; });

  expect_bad("cond_video", "truncated cond_video", [](model::Request& r) { r.cond_video.pop_back(); });
  expect_bad("cond_video", "extra cond_video", [](model::Request& r) { r.cond_video.push_back(0.f); });
  expect_bad("layout_uncond", "mismatched uncond cond grid", [](model::Request& r) { r.layout_uncond.segments[1].w -= 1; });
  expect_bad("layout_uncond", "mismatched uncond cond kind",
             [](model::Request& r) { r.layout_uncond.segments[1].kind = Kind::ref_img; });
  expect_bad("layout_uncond", "mismatched uncond cond sparsity",
             [](model::Request& r) { r.layout_uncond.segments[1].is_sparse = true; });
  expect_bad("layout_uncond", "mismatched uncond video grid",
             [](model::Request& r) { r.layout_uncond.segments.back().h -= 1; });
  expect_bad("layout_uncond", "missing uncond video segment",
             [](model::Request& r) { r.layout_uncond.segments.pop_back(); });
}

void test_validate_config_and_sigmas() {
  validate_config(Config{.mode = Mode::off, .delta = -99.f, .min_scale = 99.f, .schedule_spec = "garbage"});
  validate_config(Config{.mode = Mode::online, .delta = k_max_delta, .min_scale = 0.f});
  validate_config(Config{.mode = Mode::online, .delta = std::nextafter(0.f, 1.f), .min_scale = -0.0f});
  validate_config(Config{.mode = Mode::online, .delta = 0.01f, .min_scale = 1.f});
  validate_config(Config{.mode = Mode::fixed, .schedule_spec = "0.65@0,1.0@2"});

  require_throw([] { validate_config(Config{.mode = static_cast<Mode>(99)}); }, "unknown", "unknown enum");
  for (const float bad_d : {0.f, -0.0f, -0.01f, std::nextafter(k_max_delta, 1.f), 0.8f,
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
    require_throw([bad_d] { validate_config(Config{.mode = Mode::online, .delta = bad_d}); }, "0.25",
                  "invalid delta rejected");
  }
  const std::string msg = check::error_of([] { validate_config(Config{.mode = Mode::online, .delta = 0.8f}); });
  check::require(msg.find("on:0.01:") != std::string::npos && msg.find("0.8@0,1.0@2") != std::string::npos,
                 "delta error gives actionable min_scale and schedule hints");

  for (const float bad_ms : {-std::nextafter(0.f, 1.f), std::nextafter(1.f, 2.f),
                             std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
    require_throw([bad_ms] { validate_config(Config{.mode = Mode::online, .delta = 0.01f, .min_scale = bad_ms}); },
                  "min_scale", "invalid min_scale rejected");
  }
  require_throw([] { validate_config(Config{.mode = Mode::online, .delta = 0.01f, .schedule_spec = "0.65@0,1.0@2"}); },
                "schedule", "online mode with schedule_spec rejected");

  const std::vector<float> ok_s = {1.f, 0.5f, 0.f};
  validate_sigmas(ok_s);
  const std::vector<float> eps_top = {1.f + 5e-7f, 0.5f, 0.f};
  validate_sigmas(eps_top);
  const std::vector<float> min_top = {0.999f, 0.f};
  validate_sigmas(min_top);

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  require_throw([] { validate_sigmas(std::vector<float>{}); }, "denoise step", "empty sigmas");
  require_throw([] { validate_sigmas(std::vector<float>{1.f}); }, "denoise step", "1-element sigmas");
  require_throw([nan_f] { validate_sigmas(std::vector<float>{nan_f, 0.5f, 0.f}); }, "finite", "NaN at idx 0");
  require_throw([nan_f] { validate_sigmas(std::vector<float>{1.f, nan_f, 0.f}); }, "finite", "NaN in middle");
  require_throw([inf_f] { validate_sigmas(std::vector<float>{inf_f, 0.5f, 0.f}); }, "finite", "+Inf sigma");
  require_throw([inf_f] { validate_sigmas(std::vector<float>{1.f, 0.5f, -inf_f}); }, "finite", "-Inf sigma");
  require_throw([] { validate_sigmas(std::vector<float>{1.f, 0.5f, 0.5f, 0.f}); }, "decrease", "duplicate sigma");
  require_throw([] { validate_sigmas(std::vector<float>{1.f, 0.4f, 0.6f, 0.f}); }, "decrease", "non-decreasing sigma");
  require_throw([] { validate_sigmas(std::vector<float>{1.f, 0.5f, -1e-5f}); }, "non-negative", "negative tail sigma");
  require_throw([] { validate_sigmas(std::vector<float>{1.001f, 0.5f, 0.f}); }, "at most 1", "sigma > 1");
  require_throw([] { validate_sigmas(std::vector<float>{0.998f, 0.5f, 0.f}); }, "pure-noise", "sigma < min_start_sigma");
}

void test_lcm_tail_and_short_schedules() {
  const std::pair<int, int> full{84, 46};
  const Sampler allowed[] = {Sampler::lcm, Sampler::euler, Sampler::piflow, Sampler::res_multistep, Sampler::dpmpp_2m};
  const Sampler rejected[] = {Sampler::res_2s, Sampler::euler_ancestral, Sampler::er_sde, Sampler::dpmpp_2m_sde,
                              Sampler::dpmpp_3m_sde};

  for (int steps = 1; steps <= 6; ++steps) {
    std::vector<float> sigmas(std::size_t(steps) + 1);
    for (int i = 0; i <= steps; ++i) sigmas[std::size_t(i)] = 1.f - float(i) / float(steps);
    for (const Sampler s : allowed) {
      const RunPlan plan = make_run_plan(online_request(s, sigmas, full.first, full.second, 4));
      check::require(plan.forced_full_step >= 0 && plan.forced_full_step <= std::max(0, steps - 1),
                     "forced_full_step in bounds");
      const auto sizes = trajectory(online_request(s, sigmas, full.first, full.second, 4));
      check::require(int(sizes.size()) == steps && sizes.back() == full, "trajectory ends at full");
      if (s == Sampler::lcm && steps >= 2)
        check::require(sizes[std::size_t(steps - 2)] == full && sizes[std::size_t(steps - 1)] == full,
                       "online LCM guarantees >= 2 full-res steps for steps=" + std::to_string(steps));
    }
    for (const Sampler s : rejected) {
      require_throw([&] { (void)make_run_plan(online_request(s, sigmas, full.first, full.second, 4)); },
                    "single-stage sampler", "rejected sampler for steps=" + std::to_string(steps));
    }
  }

  for (const std::vector<float>& s2 : {std::vector<float>{1.f, 0.5f, 0.f}, std::vector<float>{1.f, 0.8f, 0.f}}) {
    const RunPlan p = make_run_plan(online_request(Sampler::lcm, s2, full.first, full.second, 4));
    check::require(p.forced_full_step == 0 && initial_size(p) == full, "2-step online LCM runs 0 coarse steps");
  }

  const RunPlan p3 = make_run_plan(online_request(Sampler::lcm, {1.f, 0.95f, 0.85f, 0.f}, full.first, full.second, 4));
  check::require(p3.forced_full_step == 1, "3-step high-sigma LCM forces full at step 1");
  const auto t3 = trajectory(online_request(Sampler::lcm, {1.f, 0.95f, 0.85f, 0.f}, full.first, full.second, 4));
  check::require(t3[0] != full && t3[1] == full && t3[2] == full, "3-step high-sigma LCM gets >= 2 full steps");

  const std::vector<float> lcm6 = {1.0f, 0.9730f, 0.9231f, 0.8000f, 0.5714f, 0.3333f, 0.0f};
  const double coarse_area = (54.0 * 30.0) / (84.0 * 46.0);
  const RingStats low_1e4 = law_stats(46, 0.5, 1e-4, coarse_area, false);
  const RingStats low_005 = law_stats(46, 0.5, 0.05, coarse_area, false);
  RingStats all_neg = low_005;
  for (double& c : all_neg.cross_re) c = -std::abs(c);
  const std::array<const RingStats*, 4> adv_stats = {&low_1e4, &low_005, &all_neg, nullptr};
  for (const float delta : {0.005f, 0.01f, 0.05f, 0.1f, 0.2f, 0.25f}) {
    model::Request req = online_request(Sampler::lcm, lcm6, full.first, full.second, 4);
    req.spectral.delta = delta;
    const RunPlan plan = make_run_plan(req);
    check::require(plan.forced_full_step == 4, "6-step LCM forces full at step 4");
    for (const RingStats* adv : adv_stats) {
      std::vector<std::pair<int, int>> sizes{initial_size(plan)};
      for (int step = 0; step + 1 < plan.steps; ++step)
        sizes.push_back(next_size(plan, step, plan.sigmas[std::size_t(step)], sizes.back().first, sizes.back().second, adv));
      check::require(sizes[4] == full && sizes[5] == full,
                     "6-step LCM keeps >= 2 full-res tail steps under adversarial RingStats & delta=" +
                         std::to_string(delta));
    }
  }

  std::vector<float> lin10(11);
  for (int i = 0; i <= 10; ++i) lin10[std::size_t(i)] = 1.f - float(i) / 10.f;
  model::Request req10 = online_request(Sampler::lcm, lin10, full.first, full.second, 4);
  req10.spectral.delta = 0.25f;
  const RunPlan plan10 = make_run_plan(req10);
  check::require(plan10.forced_full_step == 5, "10-step linear LCM forces full when sigma <= 0.5 (step 5)");
  const auto t10 = trajectory(req10);
  for (int s = 5; s < 10; ++s)
    check::require(t10[std::size_t(s)] == full, "10-step linear LCM snaps full at t_next <= 0.5");

  std::vector<float> lin30(31);
  for (int i = 0; i <= 30; ++i) lin30[std::size_t(i)] = 1.f - float(i) / 30.f;
  const RunPlan plan_euler = make_run_plan(online_request(Sampler::euler, lin30, full.first, full.second, 4));
  check::require(plan_euler.forced_full_step == 29, "30-step euler forced_full_step remains steps - 1");

  model::Request fixed_lcm = valid_request();
  fixed_lcm.sampler = Sampler::lcm;
  fixed_lcm.sigmas = lcm6;
  fixed_lcm.video_h = full.first, fixed_lcm.video_w = full.second;
  fixed_lcm.spectral.schedule_spec = "54x30@0,84x46@5";
  const RunPlan plan_fixed = make_run_plan(fixed_lcm);
  check::require(plan_fixed.forced_full_step == 5 && next_size(plan_fixed, 3, 0.8f, 54, 30, nullptr) == std::pair(54, 30) &&
                     next_size(plan_fixed, 4, 0.5714f, 54, 30, nullptr) == full,
                 "Mode::fixed honors explicit user schedule even on Sampler::lcm");

  require_throw([&] { (void)next_size(plan_fixed, -1, 1.f, 54, 30, nullptr); }, "invalid", "negative step rejected");
  RunPlan bad_plan = plan_fixed;
  bad_plan.steps += 1;
  require_throw([&] { (void)next_size(bad_plan, 0, 1.f, 54, 30, nullptr); }, "invalid",
                "mismatched plan.steps vs sigmas rejected");
}

void test_spark_cold_workspace_layout() {
  using namespace tela::attn;
  const std::tuple<int, int, int> shapes[] = {
      {1280, 1088, 4},
      {10600, 9720, 24},
      {23171, 22464, 24},
      {23171, 22464, 6},
      {65536, 65024, 24},
  };
  for (const auto& [rows, sparse_rows, heads] : shapes) {
    const spark::Dims dims = spark::make_dims(rows, rows, heads, sparse_rows, 0.2f);
    const spark::Buffers b0 = spark::carve(nullptr, dims);
    const std::size_t rb_b = sparse_rows >= k_spark_min_sparse_rows ? tela::round_up(reblock_bytes(sparse_rows, heads), 256) : 0;
    const std::size_t vt_off = reinterpret_cast<std::uintptr_t>(b0.v_t);
    const std::size_t even_q_off = std::max(rb_b, vt_off);
    const std::size_t q_eng_b = tela::round_up(std::size_t(dims.tiles) * tile * heads * head_dim, 256);
    const std::size_t sc_b = tela::round_up(std::size_t(rows) * heads * sizeof(float), 256);
    const std::size_t qs_b = tela::round_up(std::size_t(std::max(1, sparse_rows / tile)) * heads * head_dim * sizeof(__nv_bfloat16), 256);
    const std::size_t k_eng_b = tela::round_up(std::size_t(rows) * heads * head_dim, 256);
    const std::size_t v_bf16_b = tela::round_up(std::size_t(rows) * heads * head_dim * sizeof(__nv_bfloat16), 256);

    const std::size_t aliased_need = even_q_off + q_eng_b + 2 * sc_b + qs_b + k_eng_b;
    const std::size_t unaliased_need = aliased_need + v_bf16_b;
    const std::size_t aliased_ws = chunked::spark_workspace_bytes(rows, sparse_rows, heads, false);
    const std::size_t unaliased_ws = chunked::spark_workspace_bytes(rows, sparse_rows, heads, true);
    check::require(aliased_ws >= aliased_need, "G=1 cold Spark workspace must fit k_eng after q_samples_bf16");
    check::require(unaliased_ws >= unaliased_need, "G>1 cold Spark workspace must fit k_eng + BF16 v_bf16");
    check::require(unaliased_ws > aliased_ws, "unaliased cold Spark workspace must reserve extra BF16 V staging");
  }
  for (bool unaliased : {false, true}) {
    const std::size_t coarse_ws = chunked::spark_workspace_bytes(10600, 9720, 24, unaliased);
    const std::size_t full_ws = chunked::spark_workspace_bytes(23171, 22464, 24, unaliased);
    check::require(coarse_ws <= full_ws, "coarse spectral Spark workspace must fit inside full-res workspace");
  }
}

}

int main() {
  return check::run("spectral_trace", [] {
    test_noise_floor();
    test_kappa();
    test_size_for_side();
    test_dct();
    test_expand_pure_noise();
    test_expand_signal();
    test_ring_stats();
    test_nyquist_power();
    test_growth();
    test_trajectories();
    test_schedule();
    test_lcm_upsample();
    test_request_guards();
    test_check_shape();
    test_audio_head_indices();
    test_stage_attention();
    test_fixed_plan();
    test_dct_shrink_invariants();
    test_spectral_speed_refs();
    test_pack_target_grid_cond_resize();
    test_cfg_uncond_and_no_kf_request_guards();
    test_validate_config_and_sigmas();
    test_lcm_tail_and_short_schedules();
    test_spark_cold_workspace_layout();
  });
}
