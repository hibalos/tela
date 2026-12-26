#pragma once

#include "core/cast.cuh"
#include "core/safetensors.h"
#include "common/synth_safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace lora_oracle {

struct Rng {
  std::uint64_t state = 0x9e3779b97f4a7c15ull;
  explicit Rng(std::uint64_t seed) : state(seed ? seed : 1ull) {}

  std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  float uniform(float lo, float hi) noexcept {
    const double u = double(next_u64() >> 11) * (1.0 / double(1ull << 53));
    return float(lo + u * (hi - lo));
  }
};

inline float round_bf16(float x) noexcept { return __bfloat162float(__float2bfloat16_rn(x)); }

inline std::vector<float> rand_f32(Rng& rng, std::size_t n, float mag = 0.5f) {
  std::vector<float> out(n);
  for (float& v : out) v = rng.uniform(-mag, mag);
  return out;
}

inline std::vector<float> rand_pos_f32(Rng& rng, std::size_t n, float lo = 0.5f, float hi = 1.5f) {
  std::vector<float> out(n);
  for (float& v : out) v = rng.uniform(lo, hi);
  return out;
}

inline std::vector<__nv_bfloat16> to_bf16(std::span<const float> src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(src[i]);
  return out;
}

inline std::vector<__half> to_f16(std::span<const float> src) {
  std::vector<__half> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2half_rn(src[i]);
  return out;
}

inline std::vector<double> bf16_to_f64(std::span<const __nv_bfloat16> src) {
  std::vector<double> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = double(__bfloat162float(src[i]));
  return out;
}

inline std::vector<double> f32_to_f64(std::span<const float> src) {
  std::vector<double> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = double(src[i]);
  return out;
}

inline std::uint8_t encode_e4m3_nearest(float x) noexcept {
  std::uint8_t best = 0;
  float best_err = std::numeric_limits<float>::infinity();
  for (int code = 0; code < 256; ++code) {
    if ((code & 0x7F) == 0x7F) continue;
    const float v = tela::decode_e4m3(static_cast<std::uint8_t>(code));
    const float err = std::fabs(v - x);
    if (err < best_err) {
      best_err = err;
      best = static_cast<std::uint8_t>(code);
    }
  }
  return best;
}

inline std::vector<std::uint8_t> to_e4m3(std::span<const float> src) {
  std::vector<std::uint8_t> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = encode_e4m3_nearest(src[i]);
  return out;
}

inline std::vector<double> e4m3_to_f64(std::span<const std::uint8_t> src) {
  std::vector<double> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = double(tela::decode_e4m3(src[i]));
  return out;
}

using test_synth::StBuilder;

inline std::vector<double> matmul(std::span<const double> a, int m, int k, std::span<const double> b, int n) {
  std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += a[std::size_t(i) * k + p] * b[std::size_t(p) * n + j];
      out[std::size_t(i) * n + j] = s;
    }
  return out;
}

inline std::vector<double> matmul_nt(std::span<const double> a, int m, int k, std::span<const double> b_nk, int n) {
  std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += a[std::size_t(i) * k + p] * b_nk[std::size_t(j) * k + p];
      out[std::size_t(i) * n + j] = s;
    }
  return out;
}

inline std::vector<double> swap_halves_f64(std::span<const double> x, int rows, int cols) {
  std::vector<double> out(x.begin(), x.end());
  const std::size_t half = std::size_t(rows / 2) * std::size_t(cols);
  std::rotate(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(half), out.end());
  return out;
}

inline std::vector<double> kron_delta(std::span<const double> w1, int r1, int c1, std::span<const double> w2, int r2,
                                      int c2, bool swap_halves = false) {
  const int rows = r1 * r2, cols = c1 * c2;
  std::vector<double> out(std::size_t(rows) * std::size_t(cols), 0.0);
  for (int i1 = 0; i1 < r1; ++i1)
    for (int i2 = 0; i2 < r2; ++i2)
      for (int j1 = 0; j1 < c1; ++j1)
        for (int j2 = 0; j2 < c2; ++j2) {
          int dst_r = i1 * r2 + i2;
          if (swap_halves) dst_r = (dst_r < rows / 2) ? (dst_r + rows / 2) : (dst_r - rows / 2);
          out[std::size_t(dst_r) * cols + (j1 * c2 + j2)] =
              w1[std::size_t(i1) * c1 + j1] * w2[std::size_t(i2) * c2 + j2];
        }
  return out;
}

inline std::vector<double> tucker_contract_wa(std::span<const double> wa, int ra, int out_dim,
                                              std::span<const double> t2d, int rb) {
  std::vector<double> out(std::size_t(out_dim) * std::size_t(rb), 0.0);
  for (int p = 0; p < out_dim; ++p)
    for (int j = 0; j < rb; ++j) {
      double s = 0.0;
      for (int i = 0; i < ra; ++i) s += wa[std::size_t(i) * out_dim + p] * t2d[std::size_t(i) * rb + j];
      out[std::size_t(p) * rb + j] = s;
    }
  return out;
}

inline std::vector<double> loha_delta(std::span<const double> w1a, std::span<const double> w1b, int r1,
                                      std::span<const double> w2a, std::span<const double> w2b, int r2, int rows,
                                      int cols) {
  const auto p1 = matmul(w1a, rows, r1, w1b, cols);
  const auto p2 = matmul(w2a, rows, r2, w2b, cols);
  std::vector<double> out(p1.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = p1[i] * p2[i];
  return out;
}

inline void apply_fold_f64(std::vector<double>& w, int rows, int cols, std::span<const double> delta, int out_rows,
                           int row_offset, double scale, double alpha_scale, double strength,
                           std::span<const double> dora_scale = {}, bool dora_input_axis = false) {
  if (strength == 0.0) return;
  if (dora_scale.empty()) {
    for (int r = 0; r < out_rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        const std::size_t wi = std::size_t(row_offset + r) * cols + c;
        const std::size_t di = std::size_t(r) * cols + c;
        w[wi] = double(round_bf16(float(round_bf16(float(w[wi])) + round_bf16(float(scale * delta[di])))));
      }
    }
    return;
  }
  if (!dora_input_axis) {
    for (int r = 0; r < out_rows; ++r) {
      double sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double v = w[std::size_t(row_offset + r) * cols + c] + alpha_scale * delta[std::size_t(r) * cols + c];
        sq += v * v;
      }
      const double norm = std::sqrt(sq);
      const double inv = norm > 1e-12 ? (dora_scale[static_cast<std::size_t>(r)] / norm) : 0.0;
      for (int c = 0; c < cols; ++c) {
        const std::size_t wi = std::size_t(row_offset + r) * cols + c;
        const double base = w[wi];
        const double v = base + alpha_scale * delta[std::size_t(r) * cols + c];
        w[wi] = double(round_bf16(float(base + strength * (v * inv - base))));
      }
    }
    return;
  }
  std::vector<double> col_sq(static_cast<std::size_t>(cols), 0.0);
  for (int r = 0; r < out_rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const double v = w[std::size_t(row_offset + r) * cols + c] + alpha_scale * delta[std::size_t(r) * cols + c];
      col_sq[static_cast<std::size_t>(c)] += v * v;
    }
  for (int r = 0; r < out_rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const double norm = std::sqrt(col_sq[static_cast<std::size_t>(c)]);
      const double inv = norm > 1e-12 ? (dora_scale[static_cast<std::size_t>(c)] / norm) : 0.0;
      const std::size_t wi = std::size_t(row_offset + r) * cols + c;
      const double base = w[wi];
      const double v = base + alpha_scale * delta[std::size_t(r) * cols + c];
      w[wi] = double(round_bf16(float(base + strength * (v * inv - base))));
    }
  }
  (void)rows;
}

inline std::vector<double> swiglu_f64(std::span<const double> x, int rows, int half_cols) {
  std::vector<double> out(std::size_t(rows) * std::size_t(half_cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < half_cols; ++c) {
      const double g = x[std::size_t(r) * (2 * half_cols) + c];
      const double v = x[std::size_t(r) * (2 * half_cols) + half_cols + c];
      const double silu = g / (1.0 + std::exp(-g));
      out[std::size_t(r) * half_cols + c] = silu * v;
    }
  }
  return out;
}

inline std::vector<double> gelu_tanh_f64(std::span<const double> x) {
  constexpr double k_sqrt_2_over_pi = 0.79788456080286535588;
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double v = x[i];
    out[i] = 0.5 * v * (1.0 + std::tanh(k_sqrt_2_over_pi * (v + 0.044715 * v * v * v)));
  }
  return out;
}

inline void add_branch_f64(std::vector<double>& y, int rows, int ldy, std::span<const double> x, int cols,
                           std::span<const double> delta, int out_rows, int row_offset, double scale,
                           std::span<const double> gate_row = {}) {
  const auto prod = matmul_nt(x, rows, cols, delta, out_rows);
  for (int r = 0; r < rows; ++r) {
    for (int o = 0; o < out_rows; ++o) {
      const double g = gate_row.empty() ? 1.0 : gate_row[static_cast<std::size_t>(row_offset + o)];
      y[std::size_t(r) * ldy + (row_offset + o)] += g * scale * prod[std::size_t(r) * out_rows + o];
    }
  }
}

inline double psnr_db(std::span<const float> got, std::span<const double> ref) {
  double mse = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = double(got[i]) - ref[i];
    mse += d * d;
    peak = std::max(peak, std::fabs(ref[i]));
  }
  mse /= double(std::max<std::size_t>(1, got.size()));
  if (mse == 0.0) return 120.0;
  return 20.0 * std::log10(std::max(peak, 1e-6) / std::sqrt(mse));
}

inline double rel_l2(std::span<const float> got, std::span<const double> ref) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

inline double rel_l2_bf16(std::span<const __nv_bfloat16> got, std::span<const double> ref) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = double(__bfloat162float(got[i])) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

}
