#include "models/common/liteca.h"
#include "common/test_support.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace tela::liteca;

void test_interior_spd_solution() {
  const std::vector<double> upper = {4.0, 1.0, 0.5, 3.0, 0.2, 2.0};
  const std::vector<double> gram = unpack_upper_gram(upper, 3);
  const std::vector<double> rhs = {2.0, -1.5, 1.0};
  const BoxRidgeResult sol = solve_box_ridge(gram, rhs, 3, {.ridge = 0.1, .lo = -5.0, .hi = 5.0});
  check::require(sol.converged, "SPD interior problem must converge");
  check::require(sol.kkt_residual < 1e-10, "KKT residual must be < 1e-10");
  for (int i = 0; i < 3; ++i) {
    double lhs = 0.0;
    for (int j = 0; j < 3; ++j) lhs += (gram[std::size_t(i) * 3 + j] + (i == j ? 0.1 : 0.0)) * sol.coeffs[std::size_t(j)];
    check::require(std::fabs(lhs - rhs[std::size_t(i)]) < 1e-10, "interior solution must satisfy (G + ridge*I)*c = rhs");
  }
}

void test_box_clamps() {
  const std::vector<double> gram = {
      1.0, 0.2, 0.0,
      0.2, 1.0, -0.3,
      0.0, -0.3, 1.0,
  };
  const std::vector<double> rhs = {100.0, -80.0, 0.5};
  const BoxRidgeResult sol = solve_box_ridge(gram, rhs, 3, {.ridge = 0.1, .lo = -5.0, .hi = 5.0});
  check::require(sol.converged, "box-clamped problem must converge");
  check::require(sol.kkt_residual < 1e-10, "box-clamped KKT residual must be < 1e-10");
  check::require(std::fabs(sol.coeffs[0] - 5.0) < 1e-12, "coord 0 must clamp to +5.0");
  check::require(std::fabs(sol.coeffs[1] - (-5.0)) < 1e-12, "coord 1 must clamp to -5.0");
  check::require(sol.coeffs[2] > -5.0 && sol.coeffs[2] < 5.0, "coord 2 must stay interior");
  const double expected_c2 = (0.5 - (-0.3) * (-5.0)) / 1.1;
  check::require(std::fabs(sol.coeffs[2] - expected_c2) < 1e-10, "free coordinate must satisfy reduced KKT");
}

void test_ridge_and_singular_gram() {
  const std::vector<double> singular = {
      1.0, 2.0, 3.0,
      2.0, 4.0, 6.0,
      3.0, 6.0, 9.0,
  };
  const std::vector<double> rhs = {1.0, 2.0, 3.0};
  const BoxRidgeResult r_small = solve_box_ridge(singular, rhs, 3, {.ridge = 0.1, .lo = -5.0, .hi = 5.0});
  const BoxRidgeResult r_large = solve_box_ridge(singular, rhs, 3, {.ridge = 10.0, .lo = -5.0, .hi = 5.0});
  check::require(r_small.converged && r_large.converged, "singular Gram with ridge > 0 must converge");
  check::require(r_small.kkt_residual < 1e-10 && r_large.kkt_residual < 1e-10, "singular+ridge KKT must be < 1e-10");
  const double norm_small =
      std::hypot(r_small.coeffs[0], std::hypot(r_small.coeffs[1], r_small.coeffs[2]));
  const double norm_large =
      std::hypot(r_large.coeffs[0], std::hypot(r_large.coeffs[1], r_large.coeffs[2]));
  check::require(norm_large < norm_small, "larger ridge must shrink coefficient norm");

  const BoxRidgeResult r_zero = solve_box_ridge(singular, rhs, 3, {.ridge = 0.0, .lo = -5.0, .hi = 5.0});
  for (int i = 0; i < 3; ++i) {
    check::require(std::isfinite(r_zero.coeffs[std::size_t(i)]), "singular Gram with ridge=0 must stay finite");
    check::require(r_zero.coeffs[std::size_t(i)] >= -5.0 && r_zero.coeffs[std::size_t(i)] <= 5.0,
                   "singular Gram with ridge=0 must respect bounds");
  }
}

void test_non_finite_rejected() {
  const std::vector<double> nan_gram = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0};
  const std::vector<double> rhs = {1.0, 1.0};
  const BoxRidgeResult sol = solve_box_ridge(nan_gram, rhs, 2);
  check::require(!sol.converged, "NaN Gram must report converged == false");
}

}

int main() {
  test_interior_spd_solution();
  test_box_clamps();
  test_ridge_and_singular_gram();
  test_non_finite_rejected();
  std::cout << "PASS: liteca_solver\n";
  return 0;
}
