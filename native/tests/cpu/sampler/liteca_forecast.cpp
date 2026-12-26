#include "models/common/liteca.h"
#include "common/test_support.h"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

using namespace tela::liteca;

void test_forecast_weights() {
  const int one[1] = {7};
  const auto w1 = forecast_weights(one, 10);
  check::require(w1[0] == 1.0 && w1[1] == 0.0, "H=1 weights must be [1, 0]");

  const int two[2] = {3, 8};
  const auto w_at_s1 = forecast_weights(two, 8);
  check::require(std::fabs(w_at_s1[0]) < 1e-15 && std::fabs(w_at_s1[1] - 1.0) < 1e-15, "q == s1 must yield [0, 1]");

  const auto w_at_s0 = forecast_weights(two, 3);
  check::require(std::fabs(w_at_s0[0] - 1.0) < 1e-15 && std::fabs(w_at_s0[1]) < 1e-15, "q == s0 must yield [1, 0]");

  const auto w_extrap = forecast_weights(two, 10);
  const double r = 2.0 / 5.0;
  check::require(std::fabs(w_extrap[0] - (-r)) < 1e-15 && std::fabs(w_extrap[1] - (1.0 + r)) < 1e-15,
                 "H=2 linear Taylor extrapolation must match [-r, 1+r]");
  check::require(std::fabs((w_extrap[0] + w_extrap[1]) - 1.0) < 1e-15, "weights must sum to 1");
}

void test_transported_direction_algebra() {
  constexpr int k_steps = 12;
  constexpr int k_rank = 3;
  std::vector<double> alpha(std::size_t(k_steps) * k_rank, 0.0);
  for (int t = 0; t < k_steps; ++t) {
    alpha[std::size_t(t) * k_rank + 0] = 0.5 * double(t);
    alpha[std::size_t(t) * k_rank + 1] = -0.2 * double(t * t);
    alpha[std::size_t(t) * k_rank + 2] = std::sin(0.3 * double(t));
  }
  const std::array<double, k_rank> coeffs{1.2, -0.5, 0.8};
  const int anchors[2] = {4, 7};

  const ForecastScalars at_s1 = forecast_scalars(anchors, 7, alpha, k_rank, coeffs);
  for (int k = 0; k < k_rank; ++k) {
    check::require(at_s1.b[1][std::size_t(k)] == 0.f, "q == s1 must zero transported direction for slot 1");
    check::require(at_s1.b[0][std::size_t(k)] == 0.f, "q == s1 has w[0]==0 so slot 0 direction is also 0");
  }

  const ForecastScalars at_s0 = forecast_scalars(anchors, 4, alpha, k_rank, coeffs);
  for (int k = 0; k < k_rank; ++k) {
    check::require(at_s0.b[0][std::size_t(k)] == 0.f, "q == s0 must zero transported direction for slot 0");
  }

  const ForecastScalars at_q = forecast_scalars(anchors, 9, alpha, k_rank, coeffs);
  const double r = double(9 - 7) / double(7 - 4);
  const double w[2] = {-r, 1.0 + r};
  for (int i = 0; i < 2; ++i) {
    check::require(std::fabs(double(at_q.a[std::size_t(i)]) - w[i]) < 1e-6, "scalar a[i] mismatch");
    for (int k = 0; k < k_rank; ++k) {
      const double da = alpha[std::size_t(9) * k_rank + k] - alpha[std::size_t(anchors[i]) * k_rank + k];
      const double expected = coeffs[std::size_t(k)] * w[i] * da;
      check::require(std::fabs(double(at_q.b[std::size_t(i)][std::size_t(k)]) - expected) < 1e-5,
                     "transported direction scalar b[i][k] mismatch");
    }
  }
}

void test_schedule_and_sampling() {
  const Schedule s25 = default_schedule(25);
  check::require(s25.warmup == 8 && s25.refresh == 5 && s25.k_rank == 3,
                 "25-step default schedule must be FE8/N5 K=3");
  int skips25 = 0;
  for (int step = 0; step < 25; ++step) {
    const bool anchor = is_anchor_step(step, 25, s25);
    const bool expected = (step < 8) || ((step - 8) % 5 == 0) || (step == 24);
    check::require(anchor == expected, "25-step anchor mismatch at step " + std::to_string(step));
    if (!anchor) ++skips25;
  }
  check::require(skips25 == 12, "25-step schedule must skip 12 steps");

  const Schedule s12 = default_schedule(12);
  check::require(s12.warmup == 4 && s12.refresh == 3 && s12.k_rank == 3,
                 "12-step default schedule must be FE4/N3/O1 K=3");
  int skips12 = 0;
  for (int step = 0; step < 12; ++step)
    if (!is_anchor_step(step, 12, s12)) ++skips12;
  check::require(skips12 == 4, "12-step schedule must skip 4 steps");

  const auto rows = sample_even_rows(100, 1000, 256);
  check::require(rows.size() == 256 && rows.front() == 100 && rows.back() == 1099,
                 "sample_even_rows must cover endpoints evenly");
  for (std::size_t i = 1; i < rows.size(); ++i)
    check::require(rows[i] > rows[i - 1], "sample_even_rows must be strictly increasing");
}

}

int main() {
  test_forecast_weights();
  test_transported_direction_algebra();
  test_schedule_and_sampling();
  std::cout << "PASS: liteca_forecast\n";
  return 0;
}
