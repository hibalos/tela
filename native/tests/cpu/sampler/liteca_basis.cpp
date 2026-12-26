#include "models/common/liteca.h"
#include "common/bf16_support.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace tela::liteca;

void test_jacobi_eigen() {
  const int n = 4;
  std::vector<double> a = {
      4.0, 1.0, -2.0, 2.0,
      1.0, 2.0,  0.0, 1.0,
     -2.0, 0.0,  3.0, -2.0,
      2.0, 1.0, -2.0, -1.0,
  };
  const SymmetricEigen eig = jacobi_eigen_symmetric(a, n);
  for (int i = 1; i < n; ++i) {
    check::require(eig.values[std::size_t(i - 1)] >= eig.values[std::size_t(i)] - 1e-12,
                   "eigenvalues must be sorted descending");
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      double dot = 0.0;
      for (int r = 0; r < n; ++r) dot += eig.vectors[std::size_t(r) * n + i] * eig.vectors[std::size_t(r) * n + j];
      const double expected = (i == j) ? 1.0 : 0.0;
      check::require(std::fabs(dot - expected) < 1e-12, "eigenvectors must be orthonormal");
    }
    for (int r = 0; r < n; ++r) {
      double av = 0.0;
      for (int c = 0; c < n; ++c) av += a[std::size_t(r) * n + c] * eig.vectors[std::size_t(c) * n + i];
      const double lv = eig.values[std::size_t(i)] * eig.vectors[std::size_t(r) * n + i];
      check::require(std::fabs(av - lv) < 1e-11, "A*v must equal lambda*v");
    }
  }
}

void test_svd_orthogonality_and_sign() {
  constexpr int k_steps = 12;
  constexpr int k_dim = 64;
  constexpr int k_rank = 3;

  std::vector<float> gates(std::size_t(k_steps) * k_dim, 0.f);
  for (int t = 0; t < k_steps; ++t) {
    const double u = double(t) / double(k_steps - 1);
    for (int d = 0; d < k_dim; ++d) {
      const double f1 = std::sin(0.17 * double(d + 1));
      const double f2 = std::cos(0.31 * double(d + 1));
      const double f3 = std::sin(0.53 * double(d + 1) + 0.4);
      const double bias = 0.25 * double((d % 7) - 3);
      gates[std::size_t(t) * k_dim + d] = float(bias + (1.0 - u) * f1 + (u * u) * f2 + std::sin(3.0 * u) * f3);
    }
  }

  const Basis b = build_basis(gates, k_steps, k_dim, k_rank);
  check::require(b.live_rank == k_rank, "rank-3 gates must yield live_rank == 3");

  for (int i = 0; i < k_rank; ++i) {
    for (int j = 0; j < k_rank; ++j) {
      double dot = 0.0;
      for (int d = 0; d < k_dim; ++d)
        dot += double(b.weights[std::size_t(i) * k_dim + d]) * double(b.weights[std::size_t(j) * k_dim + d]);
      const double expected = (i == j) ? 1.0 : 0.0;
      check::require(std::fabs(dot - expected) < 1e-5, "basis rows W must be orthonormal");
    }
    int pivot = 0;
    double best = std::fabs(b.alpha[std::size_t(i)]);
    for (int t = 1; t < k_steps; ++t) {
      const double mag = std::fabs(b.alpha[std::size_t(t) * k_rank + i]);
      if (mag > best) {
        best = mag;
        pivot = t;
      }
    }
    check::require(b.alpha[std::size_t(pivot) * k_rank + i] > 0.0,
                   "largest-magnitude entry of each alpha column must be positive");
  }

  std::vector<double> mean(k_dim, 0.0);
  for (int t = 0; t < k_steps; ++t)
    for (int d = 0; d < k_dim; ++d) mean[std::size_t(d)] += double(gates[std::size_t(t) * k_dim + d]) / double(k_steps);

  double max_err = 0.0;
  for (int t = 0; t < k_steps; ++t) {
    for (int d = 0; d < k_dim; ++d) {
      double recon = 0.0;
      for (int k = 0; k < k_rank; ++k)
        recon += b.alpha[std::size_t(t) * k_rank + k] * double(b.weights[std::size_t(k) * k_dim + d]);
      const double centered = double(gates[std::size_t(t) * k_dim + d]) - mean[std::size_t(d)];
      max_err = std::max(max_err, std::fabs(recon - centered));
    }
  }
  check::require(max_err < 1e-5, "rank-3 centered gates must reconstruct accurately");

  const Basis b2 = build_basis(gates, k_steps, k_dim, k_rank);
  for (std::size_t i = 0; i < b.alpha.size(); ++i)
    check::require(b.alpha[i] == b2.alpha[i], "build_basis must be deterministic");
}

void test_rank_truncation_and_zero_pad() {
  constexpr int k_steps = 10;
  constexpr int k_dim = 32;
  constexpr int k_rank = 4;

  std::vector<float> rank1(std::size_t(k_steps) * k_dim, 0.f);
  for (int t = 0; t < k_steps; ++t)
    for (int d = 0; d < k_dim; ++d)
      rank1[std::size_t(t) * k_dim + d] = float(2.0 + double(t) * (double(d + 1) * 0.1));

  const Basis b1 = build_basis(rank1, k_steps, k_dim, k_rank);
  check::require(b1.live_rank == 1, "rank-1 gates must truncate live_rank to 1");
  for (int k = 1; k < k_rank; ++k) {
    for (int t = 0; t < k_steps; ++t)
      check::require(b1.alpha[std::size_t(t) * k_rank + k] == 0.0, "truncated alpha columns must be zero-padded");
    for (int d = 0; d < k_dim; ++d)
      check::require(b1.weights[std::size_t(k) * k_dim + d] == 0.f, "truncated weight rows must be zero-padded");
  }

  std::vector<float> constant(std::size_t(k_steps) * k_dim, 3.5f);
  const Basis b0 = build_basis(constant, k_steps, k_dim, k_rank);
  check::require(b0.live_rank == 0, "constant gates must yield live_rank == 0");
  for (double a : b0.alpha) check::require(a == 0.0, "zero-rank alpha must be all zero");
  for (float w : b0.weights) check::require(w == 0.f, "zero-rank weights must be all zero");
}

void test_active_module_mask_and_fp16_oracle() {
  constexpr int k_mods = 4;
  constexpr int k_rank = 3;
  constexpr int k_nmods = 2;
  constexpr int k_hidden = 16;
  const std::size_t per_mod = std::size_t(k_rank) * k_nmods * k_hidden;
  std::vector<__nv_bfloat16> w(std::size_t(k_mods) * per_mod, __float2bfloat16_rn(0.f));
  w[0 * per_mod + 3] = __float2bfloat16_rn(1e-2f);
  w[1 * per_mod + 5] = __float2bfloat16_rn(1e-7f);
  w[3 * per_mod + 1] = __float2bfloat16_rn(-5e-4f);
  const std::vector<std::uint8_t> mask = compute_active_modules(w, k_mods, k_rank, k_nmods, k_hidden, 1e-5f);
  check::require(mask.size() == 4 && mask[0] == 1 && mask[1] == 0 && mask[2] == 0 && mask[3] == 1,
                 "compute_active_modules must skip dead/near-constant modules (< 1e-5)");

  constexpr int k_100 = 100;
  constexpr int k_n = 2048;
  std::uint64_t rng = 0xabcdef1234567890ULL;
  auto rand_f = [&]() {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return float(int((rng >> 33) & 0x7fffffff) % 2001 - 1000) * 0.001f;
  };
  std::vector<double> ref64(k_n, 0.0);
  std::vector<float> acc32(k_n, 0.f);
  std::vector<__half> acc16(k_n, __float2half_rn(0.f));
  for (int m = 0; m < k_100; ++m) {
    for (int j = 0; j < k_n; ++j) {
      const float p = rand_f() * (0.1f * rand_f());
      ref64[std::size_t(j)] += double(p);
      acc32[std::size_t(j)] += p;
      acc16[std::size_t(j)] = __float2half_rn(__half2float(acc16[std::size_t(j)]) + p);
    }
  }
  double e32 = 0.0, e16 = 0.0, r2 = 0.0;
  for (int j = 0; j < k_n; ++j) {
    const double d32 = double(acc32[std::size_t(j)]) - ref64[std::size_t(j)];
    const double d16 = double(__half2float(acc16[std::size_t(j)])) - ref64[std::size_t(j)];
    e32 += d32 * d32;
    e16 += d16 * d16;
    r2 += ref64[std::size_t(j)] * ref64[std::size_t(j)];
  }
  const double rel32 = std::sqrt(e32 / r2);
  const double rel16 = std::sqrt(e16 / r2);
  check::require(rel32 < 1e-5, "FP32 100-module active bank rel_l2 must stay << 1e-3");
  check::require(rel16 > 1e-3, "FP16 100-module active bank drift exceeds 1e-3 bar (justifying FP32 active banks)");
}

}

int main() {
  test_jacobi_eigen();
  test_svd_orthogonality_and_sign();
  test_rank_truncation_and_zero_pad();
  test_active_module_mask_and_fp16_oracle();
  std::cout << "PASS: liteca_basis\n";
  return 0;
}
