#include "common/bf16_support.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/common/plato_key.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;

tela::TensorView view_f32(const std::vector<float>& v, std::vector<std::int64_t> shape) {
  return {tela::Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)};
}

std::vector<double> oracle_affine_f64(std::span<const __nv_bfloat16> x_bf16, int rows, int d_src, int d_dst,
                                      std::span<const float> w_ds, std::span<const float> mu_x,
                                      std::span<const float> mu_y, double contrast) {
  std::vector<double> out(std::size_t(rows) * std::size_t(d_dst), 0.0);
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < d_dst; ++j) {
      double acc = 0.0;
      for (int k = 0; k < d_src; ++k) {
        const double xk = static_cast<double>(__bfloat162float(x_bf16[std::size_t(r) * d_src + k]));
        acc += (xk - static_cast<double>(mu_x[std::size_t(k)])) *
               static_cast<double>(w_ds[std::size_t(j) * d_src + k]);
      }
      out[std::size_t(r) * d_dst + j] = contrast * acc + static_cast<double>(mu_y[std::size_t(j)]);
    }
  }
  return out;
}

void check_parity(std::span<const __nv_bfloat16> got, std::span<const double> ref, int rows, int d_dst,
                  double min_cos, double max_abs_limit, const char* label) {
  require(got.size() == ref.size(), std::string(label) + ": output size mismatch");
  double worst_abs = 0.0;
  double worst_cos = 1.0;
  for (int r = 0; r < rows; ++r) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int j = 0; j < d_dst; ++j) {
      const double g = static_cast<double>(__bfloat162float(got[std::size_t(r) * d_dst + j]));
      const double e = ref[std::size_t(r) * d_dst + j];
      const double d = std::fabs(g - e);
      worst_abs = std::max(worst_abs, d);
      dot += g * e;
      na += g * g;
      nb += e * e;
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    worst_cos = std::min(worst_cos, cos);
  }
  require(worst_cos > min_cos, std::string(label) + ": cos=" + std::to_string(worst_cos) + " <= " + std::to_string(min_cos));
  require(worst_abs < max_abs_limit,
          std::string(label) + ": max_abs=" + std::to_string(worst_abs) + " >= " + std::to_string(max_abs_limit));
}

void test_single_matrix_outlier_parity(const fs::path& dir, cudaStream_t stream) {
  constexpr int k_rows = 32;
  constexpr int k_src = 64;
  constexpr int k_dst = 128;
  constexpr float k_contrast = 1.15f;

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.2f);
  std::vector<float> w(std::size_t(k_dst) * k_src);
  std::vector<float> mu_x(k_src);
  std::vector<float> mu_y(k_dst);
  for (float& v : w) v = dist(rng);
  for (int k = 0; k < k_src; ++k) mu_x[std::size_t(k)] = (k % 16 == 0) ? 180.0f : dist(rng);
  for (int j = 0; j < k_dst; ++j) mu_y[std::size_t(j)] = (j % 32 == 0) ? -2.0f : dist(rng);

  std::vector<__nv_bfloat16> x(std::size_t(k_rows) * k_src);
  for (int r = 0; r < k_rows; ++r) {
    for (int k = 0; k < k_src; ++k) {
      x[std::size_t(r) * k_src + k] = __float2bfloat16_rn(mu_x[std::size_t(k)] + dist(rng));
    }
  }

  const fs::path p = dir / "single.safetensors";
  tela::write_safetensors(p,
                        std::vector<std::pair<std::string, tela::TensorView>>{
                            {"weight", view_f32(w, {k_dst, k_src})},
                            {"mu_x", view_f32(mu_x, {k_src})},
                            {"mu_y", view_f32(mu_y, {k_dst})},
                        },
                        std::vector<std::pair<std::string, std::string>>{{"plato.contrast", "1.15"}});

  const tela::PlatoKey key = tela::PlatoKey::load(p, k_src, k_dst);
  const std::vector<__nv_bfloat16> got = key.project(x, {}, stream);
  const std::vector<double> ref = oracle_affine_f64(x, k_rows, k_src, k_dst, w, mu_x, mu_y, k_contrast);
  check_parity(got, ref, k_rows, k_dst, 0.9999, 2e-2, "single_matrix_outlier");

  key.release_gpu();
  const std::vector<__nv_bfloat16> got2 = key.project(x, {}, stream);
  check_parity(got2, ref, k_rows, k_dst, 0.9999, 2e-2, "single_matrix_after_release");
}

void test_dual_vision_and_sink_parity(const fs::path& dir, cudaStream_t stream) {
  constexpr int k_rows = 24;
  constexpr int k_src = 48;
  constexpr int k_dst = 96;
  constexpr float k_scale = 1.5f;

  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 0.15f);
  std::vector<float> r_mat(std::size_t(k_src) * k_dst);
  std::vector<float> w_text(std::size_t(k_dst) * k_src);
  std::vector<float> w_vis(std::size_t(k_dst) * k_src);
  std::vector<float> mx_t(k_src), my_t(k_dst), mx_v(k_src), my_v(k_dst), sink(k_dst);

  for (int s = 0; s < k_src; ++s) {
    for (int t = 0; t < k_dst; ++t) {
      const float val = dist(rng);
      r_mat[std::size_t(s) * k_dst + t] = val;
      w_text[std::size_t(t) * k_src + s] = val * k_scale;
    }
  }
  for (float& v : w_vis) v = dist(rng);
  for (float& v : mx_t) v = dist(rng);
  for (float& v : my_t) v = dist(rng);
  for (float& v : mx_v) v = dist(rng);
  for (float& v : my_v) v = dist(rng);
  for (int j = 0; j < k_dst; ++j) sink[std::size_t(j)] = -1.5f + 0.02f * float(j);

  std::vector<__nv_bfloat16> x(std::size_t(k_rows) * k_src);
  for (auto& v : x) v = __float2bfloat16_rn(dist(rng));

  std::vector<std::uint8_t> tags(k_rows, 1);
  for (int r = 1; r < k_rows; r += 3) tags[std::size_t(r)] = 0;

  const std::vector<float> scale_vec = {k_scale};
  const fs::path p = dir / "dual_h3.safetensors";
  tela::write_safetensors(p, std::vector<std::pair<std::string, tela::TensorView>>{
                               {"R", view_f32(r_mat, {k_src, k_dst})},
                               {"donor_mean", view_f32(mx_t, {k_src})},
                               {"target_mean", view_f32(my_t, {k_dst})},
                               {"scale", view_f32(scale_vec, {1})},
                               {"weight_vision", view_f32(w_vis, {k_dst, k_src})},
                               {"mu_x_vision", view_f32(mx_v, {k_src})},
                               {"mu_y_vision", view_f32(my_v, {k_dst})},
                               {"token0_sink", view_f32(sink, {k_dst})},
                           });

  const tela::PlatoKey key = tela::PlatoKey::load(p, k_src, k_dst);
  const std::vector<double> ref_text = oracle_affine_f64(x, k_rows, k_src, k_dst, w_text, mx_t, my_t, 1.0);
  const std::vector<double> ref_vis = oracle_affine_f64(x, k_rows, k_src, k_dst, w_vis, mx_v, my_v, 1.0);

  std::vector<double> ref_no_sink(std::size_t(k_rows) * k_dst);
  for (int r = 0; r < k_rows; ++r) {
    const auto& src = (tags[std::size_t(r)] == 0) ? ref_vis : ref_text;
    std::copy_n(src.data() + std::size_t(r) * k_dst, k_dst, ref_no_sink.data() + std::size_t(r) * k_dst);
  }

  const std::vector<__nv_bfloat16> got_no_sink = key.project(x, tags, stream, false);
  check_parity(got_no_sink, ref_no_sink, k_rows, k_dst, 0.9999, 2e-2, "dual_vision_no_sink");

  std::vector<double> ref_with_sink = ref_no_sink;
  for (int j = 0; j < k_dst; ++j) ref_with_sink[std::size_t(j)] = static_cast<double>(sink[std::size_t(j)]);
  const std::vector<__nv_bfloat16> got_with_sink = key.project(x, tags, stream, true);
  check_parity(got_with_sink, ref_with_sink, k_rows, k_dst, 0.9999, 2e-2, "dual_vision_with_sink");
}

void test_production_shape_h3(const fs::path& dir, cudaStream_t stream) {
  constexpr int k_rows = 16;
  constexpr int k_src = 2560;
  constexpr int k_dst = 5120;

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 0.02f);
  std::vector<float> w(std::size_t(k_dst) * k_src);
  std::vector<float> mx(k_src, 0.1f);
  std::vector<float> my(k_dst, -0.1f);
  for (float& v : w) v = dist(rng);

  std::vector<__nv_bfloat16> x(std::size_t(k_rows) * k_src);
  for (auto& v : x) v = __float2bfloat16_rn(dist(rng));

  const fs::path p = dir / "prod_2560_5120.safetensors";
  tela::write_safetensors(p, std::vector<std::pair<std::string, tela::TensorView>>{
                               {"weight", view_f32(w, {k_dst, k_src})},
                               {"mu_x", view_f32(mx, {k_src})},
                               {"mu_y", view_f32(my, {k_dst})},
                           });

  const tela::PlatoKey key = tela::PlatoKey::load(p, k_src, k_dst);
  const std::vector<__nv_bfloat16> got = key.project(x, {}, stream);
  const std::vector<double> ref = oracle_affine_f64(x, k_rows, k_src, k_dst, w, mx, my, 1.0);
  check_parity(got, ref, k_rows, k_dst, 0.9999, 2e-2, "production_2560_to_5120");
}

}

int main() {
  return check::run("plato_key_gpu", [] {
    check::ScratchDir tmp("plato_key_gpu");
    tela::gpu::Stream stream = tela::gpu::Stream::create(true, true);
    test_single_matrix_outlier_parity(tmp.dir, stream);
    test_dual_vision_and_sink_parity(tmp.dir, stream);
    test_production_shape_h3(tmp.dir, stream);
  });
}
