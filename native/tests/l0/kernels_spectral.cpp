#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common/gpu_support.h"
#include "core/check.h"
#include "models/common/spectral_kernels.h"
#include "models/common/spectral.h"
#include "common/spectral_oracle.h"

namespace {

using check::require;
using test_gpu::DeviceBuf;
namespace spectral = tela::spectral;
namespace kernels = tela::spectral::kernels;
namespace oracle = tela::spectral::oracle;

constexpr double k_abs_tol = 1e-4;
constexpr double k_rel_tol = 1e-4;
constexpr double k_dc_tol = 1e-5;
constexpr int k_slices = 4;
constexpr float k_t_transition = 0.6f;
constexpr double k_x0_mix = 0.7;
constexpr double k_noise_mix = 0.3;
constexpr std::uint64_t k_seed = 0x5eed5eedull;

struct Shape {
  int h;
  int w;
};

struct Hop {
  Shape from;
  Shape to;
};

struct Case {
  Shape full;
  int max_rings;
  std::vector<Hop> hops;
};

const std::vector<Case> k_cases = {
    {{4, 4}, 16, {{{2, 2}, {4, 4}}}},
    {{68, 120}, 128, {{{30, 54}, {46, 80}}, {{46, 80}, {68, 120}}}},
    {{84, 46}, 128, {{{54, 30}, {54, 46}}, {{54, 30}, {84, 46}}}},
    {{86, 50}, 128, {{{58, 34}, {86, 50}}}},
    {{222, 296}, kernels::k_max_spectral_rings, {{{96, 128}, {222, 296}}}},
    {{512, 16}, kernels::k_max_spectral_rings, {{{256, 16}, {512, 16}}}},
    {{16, 512}, kernels::k_max_spectral_rings, {{{16, 256}, {16, 512}}}},
};

std::vector<float> gaussian(std::mt19937_64& rng, std::size_t count, float stddev = 1.f) {
  std::normal_distribution<float> normal(0.f, stddev);
  std::vector<float> values(count);
  for (float& value : values) value = normal(rng);
  return values;
}

double worst_excess(const std::vector<double>& got, const std::vector<double>& want, double rel_tol = k_rel_tol) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, std::abs(got[i] - want[i]) - rel_tol * std::abs(want[i]));
  return worst;
}

std::vector<double> widen(const std::vector<float>& values) { return std::vector<double>(values.begin(), values.end()); }

void expect_close(const char* name, const std::vector<double>& got, const std::vector<double>& want,
                  double abs_tol = k_abs_tol, double rel_tol = k_rel_tol) {
  require(got.size() == want.size(), std::string(name) + ": size differs");
  const double excess = worst_excess(got, want, rel_tol);
  std::printf("%-28s worst excess over %.0e + %.0e*|ref|: %.3e%s\n", name, abs_tol, rel_tol, excess,
              excess <= abs_tol ? "" : "  FAIL");
  require(excess <= abs_tol, std::string(name) + ": GPU differs from the CPU reference");
}

void test_init_coarse(std::mt19937_64& rng, const Shape& full, const Shape& coarse) {
  const std::size_t full_count = std::size_t(k_slices) * full.h * full.w;
  const std::size_t coarse_count = std::size_t(k_slices) * coarse.h * coarse.w;
  const auto noise = gaussian(rng, full_count);
  std::vector<float> want_eps(full_count), want_coarse(coarse_count);
  oracle::init_coarse(noise.data(), want_eps.data(), want_coarse.data(), k_slices, full.h, full.w,
                            coarse.h, coarse.w);
  const DeviceBuf<float> d_noise(noise);
  DeviceBuf<float> d_eps(full_count), d_coarse(coarse_count);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
  kernels::init_coarse(d_noise.ptr, d_eps.ptr, d_coarse.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h,
                       coarse.w, nullptr);
  const std::string tag = std::to_string(coarse.h) + "x" + std::to_string(coarse.w);
  expect_close(("init eps_dct " + tag).c_str(), widen(d_eps.download()), widen(want_eps));
  expect_close(("init coarse " + tag).c_str(), widen(d_coarse.download()), widen(want_coarse));

  const std::vector<float> eps_kept = d_eps.download(), coarse_with_eps = d_coarse.download();
  DeviceBuf<float> d_coarse_only(coarse_count);
  kernels::init_coarse(d_noise.ptr, nullptr, d_coarse_only.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h,
                       coarse.w, nullptr);
  expect_close(("init coarse, no eps_dct " + tag).c_str(), widen(d_coarse_only.download()), widen(want_coarse));
  require(d_coarse_only.download() == coarse_with_eps, "init_coarse without eps_dct is bit-identical to the one with it");
  require(d_eps.download() == eps_kept, "init_coarse without eps_dct leaves an unrelated eps_dct buffer untouched");
}

void test_expand(std::mt19937_64& rng, const Shape& full, const Hop& hop) {
  const std::size_t full_count = std::size_t(k_slices) * full.h * full.w;
  const std::size_t cur_count = std::size_t(k_slices) * hop.from.h * hop.from.w;
  const std::size_t next_count = std::size_t(k_slices) * hop.to.h * hop.to.w;
  const auto x_cur = gaussian(rng, cur_count), eps = gaussian(rng, full_count);
  std::vector<float> want(next_count);
  oracle::expand_and_align(x_cur.data(), eps.data(), want.data(), k_slices, full.h, full.w, hop.from.h,
                                 hop.from.w, hop.to.h, hop.to.w, k_t_transition);
  const double ratio = spectral::effective_ratio(hop.from.h, hop.from.w, hop.to.h, hop.to.w);
  const float scale_kappa = float(spectral::kappa(k_t_transition, ratio));
  const DeviceBuf<float> d_cur(x_cur), d_eps(eps);
  DeviceBuf<float> d_next(next_count);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
  kernels::expand_and_align(d_cur.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, full.h, full.w, hop.from.h,
                            hop.from.w, hop.to.h, hop.to.w, k_t_transition, scale_kappa, nullptr);
  const std::string tag = std::to_string(hop.from.h) + "x" + std::to_string(hop.from.w) + "->" +
                          std::to_string(hop.to.h) + "x" + std::to_string(hop.to.w);
  expect_close(("expand " + tag).c_str(), widen(d_next.download()), widen(want));
}

void test_ring_stats(std::mt19937_64& rng, const Shape& full, const Shape& shape, int max_rings) {
  const std::size_t count = std::size_t(k_slices) * shape.h * shape.w;
  const auto x0 = gaussian(rng, count), noise = gaussian(rng, count);
  std::vector<float> x_t(count);
  for (std::size_t i = 0; i < count; ++i) x_t[i] = float(k_x0_mix * x0[i] + k_noise_mix * noise[i]);
  const spectral::RingStats want = oracle::ring_stats(x_t.data(), x0.data(), k_slices, shape.h, shape.w);
  const int rings = int(want.counts.size());
  require(rings <= max_rings, "ring_stats: CPU rings exceed the test ring budget");
  const DeviceBuf<float> d_t(x_t), d_x0(x0);
  DeviceBuf<double> d_cross(max_rings), d_pow(max_rings);
  DeviceBuf<int> d_counts(max_rings);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
  kernels::ring_stats(d_t.ptr, d_x0.ptr, d_cross.ptr, d_pow.ptr, d_counts.ptr, max_rings, scratch.ptr, k_slices,
                      shape.h, shape.w, nullptr);
  const auto cross = d_cross.download(), power = d_pow.download();
  const auto counts = d_counts.download();
  std::vector<double> got_cross(rings, 0.0), got_power(rings, 0.0);
  for (int r = 0; r < rings; ++r) {
    require(counts[r] == want.counts[r], "ring_stats: ring pixel count differs from the CPU reference");
    if (counts[r] == 0) continue;
    const double samples = double(counts[r]) * k_slices;
    got_cross[r] = cross[r] / samples;
    got_power[r] = power[r] / samples;
  }
  for (int r = rings; r < max_rings; ++r) require(counts[r] == 0, "ring_stats: pixels counted past the last ring");
  const std::string tag = std::to_string(shape.h) + "x" + std::to_string(shape.w);
  expect_close(("ring cross " + tag).c_str(), got_cross, want.cross_re);
  expect_close(("ring x0 power " + tag).c_str(), got_power, want.x0_power);
}

void test_upsample(std::mt19937_64& rng, const Shape& full, const Hop& hop) {
  const std::size_t cur_count = std::size_t(k_slices) * hop.from.h * hop.from.w;
  const std::size_t next_count = std::size_t(k_slices) * hop.to.h * hop.to.w;
  const std::size_t full_count = std::size_t(k_slices) * full.h * full.w;
  const double ratio = spectral::effective_ratio(hop.from.h, hop.from.w, hop.to.h, hop.to.w);
  const std::string tag = std::to_string(hop.from.h) + "x" + std::to_string(hop.from.w) + "->" + std::to_string(hop.to.h) +
                          "x" + std::to_string(hop.to.w);
  const DeviceBuf<float> d_eps(gaussian(rng, full_count));
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
  const auto run = [&](const std::vector<float>& x_cur) {
    const DeviceBuf<float> d_cur(x_cur);
    DeviceBuf<float> d_next(next_count);
    kernels::expand_and_align(d_cur.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, full.h, full.w, hop.from.h,
                              hop.from.w, hop.to.h, hop.to.w, 0.f, float(ratio), nullptr);
    return d_next.download();
  };

  const auto x_cur = gaussian(rng, cur_count);
  std::vector<float> freq(cur_count);
  oracle::dct2d_ortho(x_cur.data(), freq.data(), k_slices, hop.from.h, hop.from.w);
  std::vector<float> padded(next_count, 0.f), want(next_count);
  for (int s = 0; s < k_slices; ++s)
    for (int y = 0; y < hop.from.h; ++y)
      for (int x = 0; x < hop.from.w; ++x)
        padded[(std::size_t(s) * hop.to.h + y) * hop.to.w + x] =
            float(ratio * freq[(std::size_t(s) * hop.from.h + y) * hop.from.w + x]);
  oracle::idct2d_ortho(padded.data(), want.data(), k_slices, hop.to.h, hop.to.w);
  expect_close(("zero-pad upsample " + tag).c_str(), widen(run(x_cur)), widen(want));

  const std::vector<float> ones(cur_count, 1.f);
  const std::vector<float> flat = run(ones);
  double worst = 0.0;
  for (const float v : flat) worst = std::max(worst, std::abs(double(v) - 1.0));
  std::printf("%-24s worst |x-1|: %.3e\n", ("constant field " + tag).c_str(), worst);
  require(worst <= k_dc_tol, "a constant field must keep its amplitude through the zero-pad upsample");
}

void test_t0_nan_eps_mutation_proof(std::mt19937_64& rng) {
  const Shape full{84, 46};
  const Hop hop{{54, 30}, {84, 46}};
  const std::size_t cur_count = std::size_t(k_slices) * hop.from.h * hop.from.w;
  const std::size_t next_count = std::size_t(k_slices) * hop.to.h * hop.to.w;
  const std::size_t full_count = std::size_t(k_slices) * full.h * full.w;
  const double ratio = spectral::effective_ratio(hop.from.h, hop.from.w, hop.to.h, hop.to.w);
  const auto x_cur = gaussian(rng, cur_count);
  const std::vector<float> nan_eps(full_count, std::numeric_limits<float>::quiet_NaN());
  const DeviceBuf<float> d_cur(x_cur), d_eps(nan_eps);
  DeviceBuf<float> d_next(next_count);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
  kernels::expand_and_align(d_cur.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, full.h, full.w, hop.from.h,
                            hop.from.w, hop.to.h, hop.to.w, 0.f, float(ratio), nullptr);
  const std::vector<float> got = d_next.download();
  for (const float v : got) require(std::isfinite(v), "t=0 expand with NaN eps_dct must produce zero NaNs");

  std::vector<float> freq(cur_count), padded(next_count, 0.f), want(next_count);
  oracle::dct2d_ortho(x_cur.data(), freq.data(), k_slices, hop.from.h, hop.from.w);
  for (int s = 0; s < k_slices; ++s)
    for (int y = 0; y < hop.from.h; ++y)
      for (int x = 0; x < hop.from.w; ++x)
        padded[(std::size_t(s) * hop.to.h + y) * hop.to.w + x] =
            float(ratio * freq[(std::size_t(s) * hop.from.h + y) * hop.from.w + x]);
  oracle::idct2d_ortho(padded.data(), want.data(), k_slices, hop.to.h, hop.to.w);
  expect_close("t=0 NaN eps_dct 54x30->84x46", widen(got), widen(want));
}

void test_wide_dynamic_range(std::mt19937_64& rng) {
  const Shape full{84, 46}, coarse{54, 30};
  const int max_rings = 128;
  for (const float scale : {1e-4f, 1e3f}) {
    const std::string tag = scale < 1.f ? "1e-4" : "1e3";
    const double abs_tol = k_abs_tol * double(scale);
    const std::size_t full_count = std::size_t(k_slices) * full.h * full.w;
    const std::size_t coarse_count = std::size_t(k_slices) * coarse.h * coarse.w;
    const auto noise = gaussian(rng, full_count, scale);
    std::vector<float> want_eps(full_count), want_coarse(coarse_count);
    oracle::init_coarse(noise.data(), want_eps.data(), want_coarse.data(), k_slices, full.h, full.w, coarse.h, coarse.w);
    const DeviceBuf<float> d_noise(noise);
    DeviceBuf<float> d_eps(full_count), d_coarse(coarse_count), d_next(full_count);
    DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
    kernels::init_coarse(d_noise.ptr, d_eps.ptr, d_coarse.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h, coarse.w,
                         nullptr);
    expect_close(("init_coarse " + tag).c_str(), widen(d_coarse.download()), widen(want_coarse), abs_tol);

    std::vector<float> want_next(full_count);
    oracle::expand_and_align(want_coarse.data(), want_eps.data(), want_next.data(), k_slices, full.h, full.w, coarse.h,
                             coarse.w, full.h, full.w, k_t_transition);
    const double ratio = spectral::effective_ratio(coarse.h, coarse.w, full.h, full.w);
    kernels::expand_and_align(d_coarse.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h,
                              coarse.w, full.h, full.w, k_t_transition, float(spectral::kappa(k_t_transition, ratio)),
                              nullptr);
    expect_close(("expand " + tag).c_str(), widen(d_next.download()), widen(want_next), abs_tol);

    const auto x0 = gaussian(rng, coarse_count, scale), x_t = gaussian(rng, coarse_count, scale);
    const spectral::RingStats want_r = oracle::ring_stats(x_t.data(), x0.data(), k_slices, coarse.h, coarse.w);
    const int rings = int(want_r.counts.size());
    const DeviceBuf<float> d_t(x_t), d_x0(x0);
    DeviceBuf<double> d_cross(max_rings), d_pow(max_rings);
    DeviceBuf<int> d_counts(max_rings);
    kernels::ring_stats(d_t.ptr, d_x0.ptr, d_cross.ptr, d_pow.ptr, d_counts.ptr, max_rings, scratch.ptr, k_slices,
                        coarse.h, coarse.w, nullptr);
    const auto cross = d_cross.download(), power = d_pow.download();
    const auto counts = d_counts.download();
    std::vector<double> got_cross(rings, 0.0), got_power(rings, 0.0);
    for (int r = 0; r < rings; ++r) {
      require(counts[r] == want_r.counts[r], "wide range ring_stats counts match");
      if (counts[r] == 0) continue;
      const double samples = double(counts[r]) * k_slices;
      got_cross[r] = cross[r] / samples;
      got_power[r] = power[r] / samples;
    }
    const double sq_tol = k_abs_tol * double(scale) * double(scale);
    expect_close(("ring cross " + tag).c_str(), got_cross, want_r.cross_re, sq_tol);
    expect_close(("ring power " + tag).c_str(), got_power, want_r.x0_power, sq_tol);
  }
}

void test_production_slices_1608(std::mt19937_64& rng) {
  constexpr int k_prod_slices = 1608;
  const Shape full{84, 46}, coarse{54, 30};
  const std::size_t full_plane = std::size_t(full.h) * full.w;
  const std::size_t coarse_plane = std::size_t(coarse.h) * coarse.w;
  const auto noise = gaussian(rng, std::size_t(k_prod_slices) * full_plane);
  const DeviceBuf<float> d_noise(noise);
  DeviceBuf<float> d_eps(noise.size()), d_coarse(std::size_t(k_prod_slices) * coarse_plane), d_next(noise.size());
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_prod_slices, full.h, full.w));
  kernels::init_coarse(d_noise.ptr, d_eps.ptr, d_coarse.ptr, scratch.ptr, k_prod_slices, full.h, full.w, coarse.h,
                       coarse.w, nullptr);
  const double ratio = spectral::effective_ratio(coarse.h, coarse.w, full.h, full.w);
  kernels::expand_and_align(d_coarse.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_prod_slices, full.h, full.w, coarse.h,
                            coarse.w, full.h, full.w, k_t_transition, float(spectral::kappa(k_t_transition, ratio)),
                            nullptr);
  const int max_rings = 128;
  DeviceBuf<double> d_cross(max_rings), d_pow(max_rings);
  DeviceBuf<int> d_counts(max_rings);
  DeviceBuf<float> d_x0(d_coarse.download());
  kernels::ring_stats(d_coarse.ptr, d_x0.ptr, d_cross.ptr, d_pow.ptr, d_counts.ptr, max_rings, scratch.ptr,
                      k_prod_slices, coarse.h, coarse.w, nullptr);

  const std::vector<float> got_eps = d_eps.download(), got_coarse = d_coarse.download(), got_next = d_next.download();
  for (const int s : {0, 1, 803, 804, k_prod_slices - 2, k_prod_slices - 1}) {
    std::vector<float> w_eps(full_plane), w_coarse(coarse_plane), w_next(full_plane);
    oracle::init_coarse(noise.data() + std::size_t(s) * full_plane, w_eps.data(), w_coarse.data(), 1, full.h, full.w,
                        coarse.h, coarse.w);
    oracle::expand_and_align(w_coarse.data(), w_eps.data(), w_next.data(), 1, full.h, full.w, coarse.h, coarse.w, full.h,
                             full.w, k_t_transition);
    const std::vector<float> g_e(got_eps.begin() + std::size_t(s) * full_plane,
                                 got_eps.begin() + std::size_t(s + 1) * full_plane);
    const std::vector<float> g_c(got_coarse.begin() + std::size_t(s) * coarse_plane,
                                 got_coarse.begin() + std::size_t(s + 1) * coarse_plane);
    const std::vector<float> g_n(got_next.begin() + std::size_t(s) * full_plane,
                                 got_next.begin() + std::size_t(s + 1) * full_plane);
    expect_close(("slices=1608 eps_dct s=" + std::to_string(s)).c_str(), widen(g_e), widen(w_eps));
    expect_close(("slices=1608 coarse s=" + std::to_string(s)).c_str(), widen(g_c), widen(w_coarse));
    expect_close(("slices=1608 expand s=" + std::to_string(s)).c_str(), widen(g_n), widen(w_next));
  }
  const auto counts = d_counts.download();
  int total_cells = 0;
  for (const int c : counts) total_cells += c;
  require(total_cells == coarse.h * coarse.w, "slices=1608 ring_stats counts cover every cell");
}

void test_validation() {
  DeviceBuf<float> a(16), b(16), c(16);
  DeviceBuf<double> r1(16), r2(16);
  DeviceBuf<int> rc(16);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(1, 4, 4));
  require(!check::error_of([&] {
            kernels::expand_and_align(a.ptr, b.ptr, a.ptr, scratch.ptr, 1, 4, 4, 4, 4, 4, 4, 0.5f, 1.f, nullptr);
          }).empty(),
          "expand_and_align must reject x_next aliasing x_cur");
  require(!check::error_of([&] {
            kernels::expand_and_align(a.ptr, b.ptr, b.ptr, scratch.ptr, 1, 4, 4, 2, 2, 4, 4, 0.5f, 1.f, nullptr);
          }).empty(),
          "expand_and_align must reject x_next aliasing eps_dct");
  require(!check::error_of([&] {
            kernels::expand_and_align(a.ptr, b.ptr, c.ptr, scratch.ptr, 1, 4, 4, 4, 4, 2, 2, 0.5f, 1.f, nullptr);
          }).empty(),
          "expand_and_align must reject h_next < h_cur");
  require(!check::error_of([&] {
            kernels::expand_and_align(a.ptr, b.ptr, c.ptr, scratch.ptr, 1, 4, 4, 2, 2, 6, 4, 0.5f, 1.f, nullptr);
          }).empty(),
          "expand_and_align must reject h_next > full_h");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, nullptr, scratch.ptr, 1, 4, 4, 2, 2, nullptr);
          }).empty(),
          "init_coarse must reject a null pointer");
  require(check::error_of([&] { kernels::init_coarse(a.ptr, nullptr, c.ptr, scratch.ptr, 1, 4, 4, 2, 2, nullptr); }).empty(),
          "init_coarse must accept a null eps_dct");
  require(!check::error_of([&] { kernels::init_coarse(a.ptr, nullptr, a.ptr, scratch.ptr, 1, 4, 4, 2, 2, nullptr); }).empty(),
          "init_coarse must reject coarse_out aliasing the noise even without eps_dct");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, c.ptr, scratch.ptr, 1, kernels::k_max_spectral_dim + 2, 4, 2, 2, nullptr);
          }).empty(),
          "init_coarse must reject a plane past the kernel size limit");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, c.ptr, scratch.ptr, 0, 4, 4, 2, 2, nullptr);
          }).empty(),
          "init_coarse must reject slices == 0");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, c.ptr, scratch.ptr, kernels::k_max_spectral_slices + 1, 4, 4, 2, 2, nullptr);
          }).empty(),
          "init_coarse must reject slices > k_max_spectral_slices");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, c.ptr, scratch.ptr, 1, 4, 4, 1, 2, nullptr);
          }).empty(),
          "init_coarse must reject dim < 2");
  require(!check::error_of([&] {
            kernels::ring_stats(a.ptr, b.ptr, nullptr, nullptr, nullptr, 0, scratch.ptr, 1, 4, 4, nullptr);
          }).empty(),
          "ring_stats must reject null outputs");
  require(!check::error_of([&] {
            kernels::ring_stats(a.ptr, a.ptr, r1.ptr, r2.ptr, rc.ptr, 16, scratch.ptr, 1, 4, 4, nullptr);
          }).empty(),
          "ring_stats must reject x_t aliasing x0_hat");
  require(!check::error_of([&] {
            kernels::ring_stats(a.ptr, b.ptr, r1.ptr, r2.ptr, rc.ptr, 0, scratch.ptr, 1, 4, 4, nullptr);
          }).empty(),
          "ring_stats must reject max_rings == 0");
  require(!check::error_of([&] {
            kernels::ring_stats(a.ptr, b.ptr, r1.ptr, r2.ptr, rc.ptr, kernels::k_max_spectral_rings + 1, scratch.ptr, 1,
                                4, 4, nullptr);
          }).empty(),
          "ring_stats must reject max_rings > k_max_spectral_rings");
}

void test_vram_leak_bar(std::mt19937_64& rng) {
  CUDA_CHECK(cudaDeviceSynchronize());
  const test_gpu::VramScope vram;
  {
    const Shape full{84, 46}, coarse{54, 30};
    const std::size_t full_n = std::size_t(k_slices) * full.h * full.w;
    const std::size_t coarse_n = std::size_t(k_slices) * coarse.h * coarse.w;
    const DeviceBuf<float> d_noise(gaussian(rng, full_n));
    DeviceBuf<float> d_eps(full_n), d_coarse(coarse_n), d_next(full_n);
    DeviceBuf<double> d_cross(128), d_pow(128);
    DeviceBuf<int> d_counts(128);
    DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, full.h, full.w));
    kernels::init_coarse(d_noise.ptr, d_eps.ptr, d_coarse.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h, coarse.w,
                         nullptr);
    const double ratio = spectral::effective_ratio(coarse.h, coarse.w, full.h, full.w);
    kernels::expand_and_align(d_coarse.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, full.h, full.w, coarse.h,
                              coarse.w, full.h, full.w, k_t_transition, float(spectral::kappa(k_t_transition, ratio)),
                              nullptr);
    kernels::ring_stats(d_coarse.ptr, d_eps.ptr, d_cross.ptr, d_pow.ptr, d_counts.ptr, 128, scratch.ptr, k_slices,
                        coarse.h, coarse.w, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  vram.check_clean("kernels_spectral");
}

}

int main() {
  return test_gpu::run("kernels_spectral", [] {
    std::mt19937_64 rng(k_seed);
    for (const Case& c : k_cases) {
      for (const Hop& hop : c.hops) {
        test_init_coarse(rng, c.full, hop.from);
        test_expand(rng, c.full, hop);
        test_upsample(rng, c.full, hop);
      }
      test_ring_stats(rng, c.full, c.hops.front().from, c.max_rings);
      test_ring_stats(rng, c.full, c.hops.back().to, c.max_rings);
    }
    test_t0_nan_eps_mutation_proof(rng);
    test_wide_dynamic_range(rng);
    test_production_slices_1608(rng);
    test_validation();
    test_vram_leak_bar(rng);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("spectral kernels ok\n");
  });
}
