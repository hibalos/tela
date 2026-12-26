#include "common/bf16_support.h"
#include "common/synth_safetensors.h"

#include "lora/lora.h"
#include "models/common/quantize.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/lora_policy.h"
#include "models/h3/step_head.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::model;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

std::vector<int> sample_curve_knots() {
  std::vector<int> ks;
  for (int k = 0; k < curve_rows; k += 32) ks.push_back(k);
  if (ks.back() != curve_rows - 1) ks.push_back(curve_rows - 1);
  return ks;
}

std::vector<double> oracle_time_embedder(const std::vector<float>& w_in, const std::vector<float>& b_in,
                                         const std::vector<float>& w_out, const std::vector<float>& b_out,
                                         std::span<const int> ks) {
  auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
  constexpr int k_half = k_time_freq_dim / 2;
  std::array<double, k_half> freqs{};
  const double log_max = std::log(10000.0);
  for (int j = 0; j < k_half; ++j) freqs[static_cast<std::size_t>(j)] = std::exp(-log_max * double(j) / double(k_half));

  std::vector<double> e(ks.size() * k_time_out_dim, 0.0);
  std::array<double, k_time_freq_dim> sin_emb{};
  std::vector<double> h1(static_cast<std::size_t>(k_time_hidden_dim));
  for (std::size_t ki = 0; ki < ks.size(); ++ki) {
    const double tv = double(ks[ki]) / double(curve_rows - 1);
    for (int j = 0; j < k_half; ++j) {
      const double a = tv * freqs[static_cast<std::size_t>(j)];
      sin_emb[static_cast<std::size_t>(j)] = std::cos(a);
      sin_emb[static_cast<std::size_t>(k_half + j)] = std::sin(a);
    }
    for (int m = 0; m < k_time_hidden_dim; ++m) {
      double acc = double(b_in[static_cast<std::size_t>(m)]);
      const float* wm = w_in.data() + std::size_t(m) * k_time_freq_dim;
      for (int j = 0; j < k_time_freq_dim; ++j) acc += sin_emb[static_cast<std::size_t>(j)] * double(wm[j]);
      h1[static_cast<std::size_t>(m)] = silu(acc);
    }
    double* dst = e.data() + ki * k_time_out_dim;
    for (int d = 0; d < k_time_out_dim; ++d) {
      double acc = double(b_out[static_cast<std::size_t>(d)]);
      const float* wd = w_out.data() + std::size_t(d) * k_time_hidden_dim;
      for (int m = 0; m < k_time_hidden_dim; ++m) acc += h1[static_cast<std::size_t>(m)] * double(wd[m]);
      dst[d] = silu(acc);
    }
  }
  return e;
}

void add_synth_time_embedder(test_synth::StBuilder& sb, std::string_view pfx, const std::vector<float>& w_in,
                             const std::vector<float>& b_in, const std::vector<float>& w_out,
                             const std::vector<float>& b_out) {
  const std::string p(pfx);
  sb.add_f32(p + "time_embedder.proj_in.weight", {k_time_hidden_dim, k_time_freq_dim}, w_in);
  sb.add_f32(p + "time_embedder.proj_in.bias", {k_time_hidden_dim}, b_in);
  sb.add_f32(p + "time_embedder.proj_out.weight", {k_time_out_dim, k_time_hidden_dim}, w_out);
  sb.add_f32(p + "time_embedder.proj_out.bias", {k_time_out_dim}, b_out);
}

void quantize_rot_rows(const std::vector<float>& w_full, int rows, int group_size,
                       std::vector<std::int8_t>& w_i8, std::vector<float>& scales) {
  w_i8.resize(std::size_t(rows) * k_time_out_dim);
  scales.resize(static_cast<std::size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    std::vector<float> row(w_full.begin() + std::size_t(r) * k_time_out_dim,
                           w_full.begin() + std::size_t(r + 1) * k_time_out_dim);
    if (group_size > 0) quant::convrot_inplace(row.data(), k_time_out_dim, group_size);
    float rmax = 0.f;
    for (float v : row) rmax = std::max(rmax, std::fabs(v));
    const float sc = std::max(rmax / 127.0f, 1e-6f);
    scales[static_cast<std::size_t>(r)] = sc;
    for (int j = 0; j < k_time_out_dim; ++j) {
      const int q = std::clamp(int(std::lrint(row[static_cast<std::size_t>(j)] / sc)), -127, 127);
      w_i8[std::size_t(r) * k_time_out_dim + j] = static_cast<std::int8_t>(q);
    }
  }
}

void test_projection_parity() {
  check::ScratchDir td("h3_adaln_parity");
  std::mt19937 rng(42);
  const auto w_in = rand_vec(rng, std::size_t(k_time_hidden_dim) * k_time_freq_dim, 0.04f);
  const auto b_in = rand_vec(rng, std::size_t(k_time_hidden_dim), 0.05f);
  const auto w_out = rand_vec(rng, std::size_t(k_time_out_dim) * k_time_hidden_dim, 0.015f);
  const auto b_out = rand_vec(rng, std::size_t(k_time_out_dim), 0.05f);

  const std::vector<int> knots = sample_curve_knots();
  const std::vector<double> e_exact = oracle_time_embedder(w_in, b_in, w_out, b_out, knots);

  constexpr int k_rows_small = 64;
  constexpr int k_rows_mt = 4096;
  const auto w_full = rand_vec(rng, std::size_t(k_rows_small) * k_time_out_dim, 0.03f);
  const auto b_full = rand_vec(rng, std::size_t(k_rows_small), 0.1f);
  const auto w_mt = rand_vec(rng, std::size_t(k_rows_mt) * k_time_out_dim, 0.03f);
  const auto b_mt = rand_vec(rng, std::size_t(k_rows_mt), 0.1f);

  std::vector<std::int8_t> w_i8_rot64, w_i8_rot16, w_i8_plain(std::size_t(k_rows_small) * k_time_out_dim);
  std::vector<float> sc_rot64, sc_rot16;
  quantize_rot_rows(w_full, k_rows_small, 64, w_i8_rot64, sc_rot64);
  quantize_rot_rows(w_full, k_rows_small, 16, w_i8_rot16, sc_rot16);

  float max_plain = 0.f;
  for (float v : w_full) max_plain = std::max(max_plain, std::fabs(v));
  const float sc_plain = max_plain / 127.0f;
  for (std::size_t i = 0; i < w_full.size(); ++i)
    w_i8_plain[i] = static_cast<std::int8_t>(std::clamp(int(std::lrint(w_full[i] / sc_plain)), -127, 127));

  test_synth::StBuilder sb;
  add_synth_time_embedder(sb, "", w_in, b_in, w_out, b_out);
  sb.add_bf16("bf16.weight", {k_rows_small, k_time_out_dim}, w_full);
  sb.add_f32("bf16.bias", {k_rows_small}, b_full);
  sb.add_bf16("bf16_mt.weight", {k_rows_mt, k_time_out_dim}, w_mt);
  sb.add_f32("bf16_mt.bias", {k_rows_mt}, b_mt);
  sb.add_f16("f16.weight", {k_rows_small, k_time_out_dim}, w_full);
  sb.add_f16("f16.bias", {k_rows_small}, b_full);
  sb.add_f32("f32.weight", {k_rows_small, k_time_out_dim}, w_full);
  sb.add_f32("f32.bias", {k_rows_small}, b_full);
  sb.add_i8("rot64.weight", {k_rows_small, k_time_out_dim}, w_i8_rot64);
  sb.add_f32("rot64.weight_scale", {k_rows_small, 1}, sc_rot64);
  sb.add_u8("rot64.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})");
  sb.add_f32("rot64.bias", {k_rows_small}, b_full);
  sb.add_i8("rot16.weight", {k_rows_small, k_time_out_dim}, w_i8_rot16);
  sb.add_f32("rot16.weight_scale", {k_rows_small, 1}, sc_rot16);
  sb.add_u8("rot16.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16})");
  sb.add_f32("rot16.bias", {k_rows_small}, b_full);
  sb.add_i8("plain_i8.weight", {k_rows_small, k_time_out_dim}, w_i8_plain);
  sb.add_scalar<float>("plain_i8.weight_scale", Dtype::f32, sc_plain, true);
  sb.add_u8("plain_i8.comfy_quant", R"({"format":"int8_tensorwise","convrot":false})");
  sb.add_f32("plain_i8.bias", {k_rows_small}, b_full);
  sb.add_i8("plain_i8_nocq.weight", {k_rows_small, k_time_out_dim}, w_i8_plain);
  sb.add_scalar<float>("plain_i8_nocq.weight_scale", Dtype::f32, sc_plain, true);
  sb.add_f32("plain_i8_nocq.bias", {k_rows_small}, b_full);

  const fs::path ckpt_path = td.dir / "unpruned.safetensors";
  sb.write(ckpt_path);
  const Safetensors st(ckpt_path);

  const auto basis_ptr = build_unpruned_adaln(st, "", ckpt_path);
  require(basis_ptr != nullptr, "build_unpruned_adaln must succeed on unpruned file");
  const UnprunedAdaln& basis = *basis_ptr;

  double svd_max_abs = 0.0;
  for (std::size_t ki = 0; ki < knots.size(); ++ki) {
    const int k = knots[ki];
    for (int d = 0; d < k_time_out_dim; ++d) {
      double rec = double(basis.mu[static_cast<std::size_t>(d)]);
      for (int c = 0; c < curve_dim; ++c) {
        rec += double(basis.table[std::size_t(k) * curve_dim + c]) *
               double(basis.v8[std::size_t(c) * k_time_out_dim + d]);
      }
      svd_max_abs = std::max(svd_max_abs, std::fabs(rec - e_exact[ki * k_time_out_dim + d]));
    }
  }
  require(svd_max_abs < 1e-4, "rank-8 SVD reconstruction max_abs must be < 1e-4");

  std::vector<double> y_exact(knots.size() * k_rows_small, 0.0);
  for (int r = 0; r < k_rows_small; ++r) {
    const float* wr = w_full.data() + std::size_t(r) * k_time_out_dim;
    double w_dot_mu = double(b_full[static_cast<std::size_t>(r)]);
    for (int d = 0; d < k_time_out_dim; ++d) w_dot_mu += double(wr[d]) * double(basis.mu[static_cast<std::size_t>(d)]);
    std::array<double, curve_dim> w_v{};
    for (int c = 0; c < curve_dim; ++c) {
      double acc = 0.0;
      for (int d = 0; d < k_time_out_dim; ++d)
        acc += double(wr[d]) * double(basis.v8[std::size_t(c) * k_time_out_dim + d]);
      w_v[static_cast<std::size_t>(c)] = acc;
    }
    double fp32_dot_max = 0.0;
    for (std::size_t ki = 0; ki < knots.size(); ++ki) {
      const int k = knots[ki];
      double exact = double(b_full[static_cast<std::size_t>(r)]);
      const double* ek = e_exact.data() + ki * k_time_out_dim;
      for (int d = 0; d < k_time_out_dim; ++d) exact += ek[d] * double(wr[d]);
      y_exact[ki * k_rows_small + r] = exact;
      double approx = w_dot_mu;
      for (int c = 0; c < curve_dim; ++c)
        approx += double(basis.table[std::size_t(k) * curve_dim + c]) * w_v[static_cast<std::size_t>(c)];
      fp32_dot_max = std::max(fp32_dot_max, std::fabs(approx - exact));
    }
    require(fp32_dot_max < 1e-4, "unrounded FP32 rank-8 projection must be < 1e-4");
  }

  auto eval_metrics = [&](const ProjectedAdaln& proj, int rows, const std::vector<double>& ref_y) {
    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (std::size_t ki = 0; ki < knots.size(); ++ki) {
      const int k = knots[ki];
      for (int r = 0; r < rows; ++r) {
        double pred = double(proj.bias[static_cast<std::size_t>(r)]);
        for (int c = 0; c < curve_dim; ++c) {
          pred += double(basis.table[std::size_t(k) * curve_dim + c]) *
                  double(__bfloat162float(proj.weight[std::size_t(r) * curve_dim + c]));
        }
        const double ref = ref_y[ki * rows + r];
        const double err = pred - ref;
        max_abs = std::max(max_abs, std::fabs(err));
        sum_sq_err += err * err;
        sum_sq_ref += ref * ref;
      }
    }
    return std::pair{max_abs, std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12))};
  };

  for (const char* name : {"bf16", "f16", "f32"}) {
    const ProjectedAdaln proj = project_unpruned_adaln(basis, st, ckpt_path, name, k_rows_small);
    const auto [max_abs, rel_rms] = eval_metrics(proj, k_rows_small, y_exact);
    require(max_abs < 1e-2, std::string(name) + " projection max_abs must be < 1e-2");
    require(rel_rms < 1e-2, std::string(name) + " projection rel_rms must be < 1e-2");
  }

  for (const char* name : {"rot64", "rot16", "plain_i8", "plain_i8_nocq"}) {
    const ProjectedAdaln proj = project_unpruned_adaln(basis, st, ckpt_path, name, k_rows_small);
    const auto [max_abs, rel_rms] = eval_metrics(proj, k_rows_small, y_exact);
    require(rel_rms < 0.02, std::string(name) + " INT8 projection rel_rms must be < 0.02");
    require(max_abs < 0.1, std::string(name) + " INT8 projection max_abs sanity");
  }

  const ProjectedAdaln proj_mt = project_unpruned_adaln(basis, st, ckpt_path, "bf16_mt", k_rows_mt);
  require(proj_mt.weight.size() == std::size_t(k_rows_mt) * curve_dim, "mt weight size");
  require(proj_mt.bias.size() == std::size_t(k_rows_mt), "mt bias size");
  const std::size_t mid_ki = 512 / 32;
  require(knots[mid_ki] == 512 && knots.back() == curve_rows - 1, "knot alignment");
  for (int r : {0, 17, 2048, k_rows_mt - 1}) {
    const float* wr = w_mt.data() + std::size_t(r) * k_time_out_dim;
    for (std::size_t ki : {std::size_t(0), mid_ki, knots.size() - 1}) {
      const int k = knots[ki];
      double exact = double(b_mt[static_cast<std::size_t>(r)]);
      const double* ek = e_exact.data() + ki * k_time_out_dim;
      for (int d = 0; d < k_time_out_dim; ++d) exact += ek[d] * double(wr[d]);
      double pred = double(proj_mt.bias[static_cast<std::size_t>(r)]);
      for (int c = 0; c < curve_dim; ++c) {
        pred += double(basis.table[std::size_t(k) * curve_dim + c]) *
                double(__bfloat162float(proj_mt.weight[std::size_t(r) * curve_dim + c]));
      }
      require(std::fabs(pred - exact) < 1e-2, "mt projection parity");
    }
  }
}

void test_numeric_edge_cases() {
  check::ScratchDir td("h3_adaln_edges");

  for (float bad_val : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    test_synth::StBuilder sb;
    std::vector<float> b_out(static_cast<std::size_t>(k_time_out_dim), 0.f);
    b_out[7] = bad_val;
    sb.add_zeros("time_embedder.proj_in.weight", Dtype::f32, {k_time_hidden_dim, k_time_freq_dim});
    sb.add_zeros("time_embedder.proj_in.bias", Dtype::f32, {k_time_hidden_dim});
    sb.add_zeros("time_embedder.proj_out.weight", Dtype::f32, {k_time_out_dim, k_time_hidden_dim});
    sb.add_f32("time_embedder.proj_out.bias", {k_time_out_dim}, b_out);
    const fs::path p = td.dir / (std::isnan(bad_val) ? "nan.safetensors" : "inf.safetensors");
    sb.write(p);
    const Safetensors st(p);
    const std::string err = error_of([&] { (void)build_unpruned_adaln(st, "", p); });
    require(err.find("non-finite") != std::string::npos, "NaN/Inf in time_embedder must throw");
  }

  {
    std::vector<float> w_in(std::size_t(k_time_hidden_dim) * k_time_freq_dim, 0.f);
    std::vector<float> b_in(static_cast<std::size_t>(k_time_hidden_dim), 0.f);
    std::vector<float> w_out(std::size_t(k_time_out_dim) * k_time_hidden_dim, 0.f);
    std::vector<float> b_out(static_cast<std::size_t>(k_time_out_dim), 0.f);
    w_in[0] = 1e-4f;
    w_in[std::size_t(1) * k_time_freq_dim + 128] = 1e-4f;
    for (int d = 0; d < k_time_out_dim; ++d) {
      w_out[std::size_t(d) * k_time_hidden_dim + 0] = 1e-4f * std::sin(0.01f * float(d));
      w_out[std::size_t(d) * k_time_hidden_dim + 1] = 1e-4f * std::cos(0.02f * float(d));
    }
    const std::vector<int> knots = sample_curve_knots();
    const std::vector<double> e_tiny = oracle_time_embedder(w_in, b_in, w_out, b_out, knots);
    test_synth::StBuilder sb;
    add_synth_time_embedder(sb, "", w_in, b_in, w_out, b_out);
    const fs::path p = td.dir / "tiny_scale.safetensors";
    sb.write(p);
    const Safetensors st(p);
    const auto basis = build_unpruned_adaln(st, "", p);
    require(basis != nullptr, "tiny-scale basis must build");
    double sq_err = 0.0, sq_ref = 0.0;
    for (std::size_t ki = 0; ki < knots.size(); ++ki) {
      const int k = knots[ki];
      for (int d = 0; d < k_time_out_dim; ++d) {
        double rec = double(basis->mu[static_cast<std::size_t>(d)]);
        for (int c = 0; c < curve_dim; ++c) {
          rec += double(basis->table[std::size_t(k) * curve_dim + c]) *
                 double(basis->v8[std::size_t(c) * k_time_out_dim + d]);
        }
        const double ref = e_tiny[ki * k_time_out_dim + d];
        sq_err += (rec - ref) * (rec - ref);
        sq_ref += ref * ref;
      }
    }
    require(sq_ref > 0.0 && std::sqrt(sq_err / sq_ref) < 1e-4, "1e-8 scale SVD must preserve relative accuracy");
  }

  {
    std::vector<float> w_in(std::size_t(k_time_hidden_dim) * k_time_freq_dim, 0.f);
    std::vector<float> b_in(static_cast<std::size_t>(k_time_hidden_dim), 0.f);
    std::vector<float> w_out(std::size_t(k_time_out_dim) * k_time_hidden_dim, 0.f);
    std::vector<float> b_out(static_cast<std::size_t>(k_time_out_dim), 0.05f);
    w_in[0] = 0.5f;
    w_in[std::size_t(1) * k_time_freq_dim + 128] = 0.5f;
    for (int d = 0; d < k_time_out_dim; ++d) {
      w_out[std::size_t(d) * k_time_hidden_dim + 0] = 0.1f * std::sin(0.03f * float(d));
      w_out[std::size_t(d) * k_time_hidden_dim + 1] = 0.1f * std::cos(0.05f * float(d));
    }
    const std::array<int, 4> rank2_ks = {0, 256, 768, curve_rows - 1};
    const std::vector<double> e_rank2 = oracle_time_embedder(w_in, b_in, w_out, b_out, rank2_ks);
    std::mt19937 rng(7);
    constexpr int k_rows = 32;
    const auto w_ad = rand_vec(rng, std::size_t(k_rows) * k_time_out_dim, 0.02f);
    const auto b_ad = rand_vec(rng, std::size_t(k_rows), 0.1f);
    test_synth::StBuilder sb;
    add_synth_time_embedder(sb, "", w_in, b_in, w_out, b_out);
    sb.add_bf16("ad.weight", {k_rows, k_time_out_dim}, w_ad);
    sb.add_f32("ad.bias", {k_rows}, b_ad);
    const fs::path p = td.dir / "rank2.safetensors";
    sb.write(p);
    const Safetensors st(p);
    const auto basis = build_unpruned_adaln(st, "", p);
    require(basis != nullptr, "rank-2 basis must build");
    const ProjectedAdaln proj = project_unpruned_adaln(*basis, st, p, "ad", k_rows);
    for (float bval : proj.bias) require(std::isfinite(bval), "rank-2 projected bias finite");
    for (std::size_t ki = 0; ki < rank2_ks.size(); ++ki) {
      const int k = rank2_ks[ki];
      for (int r = 0; r < k_rows; ++r) {
        double exact = double(b_ad[static_cast<std::size_t>(r)]);
        for (int d = 0; d < k_time_out_dim; ++d)
          exact += e_rank2[ki * k_time_out_dim + d] * double(w_ad[std::size_t(r) * k_time_out_dim + d]);
        double pred = double(proj.bias[static_cast<std::size_t>(r)]);
        for (int c = 0; c < curve_dim; ++c) {
          const float wv = __bfloat162float(proj.weight[std::size_t(r) * curve_dim + c]);
          require(std::isfinite(wv), "rank-2 projected weight finite");
          pred += double(basis->table[std::size_t(k) * curve_dim + c]) * double(wv);
        }
        require(std::fabs(pred - exact) < 1e-2, "rank-2 project_unpruned_adaln parity");
      }
    }
  }
}

void test_detection_and_guards() {
  check::ScratchDir td("h3_adaln_guards");

  {
    test_synth::StBuilder bare;
    bare.add_zeros("time_embedder.proj_in.weight", Dtype::bf16, {k_time_hidden_dim, k_time_freq_dim});
    bare.add_zeros("token_refiner.final_norm.weight", Dtype::bf16, {hidden});
    bare.add_zeros("condition_proj.weight", Dtype::bf16, {hidden, text_dim});
    bare.add_zeros("audio_patch_proj.weight", Dtype::bf16, {hidden, audio_in});
    bare.add_zeros("final_layer.video_out.weight", Dtype::bf16, {video_in, hidden});
    bare.add_zeros("final_layer.audio_out.weight", Dtype::bf16, {audio_in, hidden});
    const fs::path p = td.dir / "bare.safetensors";
    bare.write(p);
    const Safetensors st(p);
    require(detect_h3_root(st).empty(), "bare unpruned root must be empty");
    require(is_unpruned_adaln_checkpoint(st), "bare unpruned detected");
    require(detail::has_non_block_tensors(st), "bare unpruned must satisfy has_non_block_tensors");
    bool has_audio = false;
    const PddConfig pdd = probe_checkpoint_pdd(st, has_audio);
    require(has_audio && pdd.steps == 1, "bare unpruned PDD probe");

    const std::string dwd_err =
        error_of([&] { validate_head_compat(st, p, {}, td.dir / "fake_dwd.safetensors", {}); });
    require(dwd_err.find("--dwd-adapter") != std::string::npos, "dwd-adapter must be rejected on unpruned checkpoint");
  }

  {
    test_synth::StBuilder pfx;
    const std::string r(k_h3_default_root);
    pfx.add_zeros(r + "time_embedder.proj_in.weight", Dtype::bf16, {k_time_hidden_dim, k_time_freq_dim});
    pfx.add_zeros(r + "token_refiner.final_norm.weight", Dtype::bf16, {hidden});
    pfx.add_zeros(r + "condition_proj.weight", Dtype::bf16, {hidden, text_dim});
    pfx.add_zeros(r + "final_layer.video_out.weight", Dtype::bf16, {4 * video_in, hidden});
    const fs::path p = td.dir / "prefixed.safetensors";
    pfx.write(p);
    const Safetensors st(p);
    require(detect_h3_root(st) == k_h3_default_root, "prefixed unpruned root");
    require(is_unpruned_adaln_checkpoint(st), "prefixed unpruned detected");
    require(detail::has_non_block_tensors(st), "prefixed unpruned must satisfy has_non_block_tensors");
    bool has_audio = true;
    const PddConfig pdd = probe_checkpoint_pdd(st, has_audio);
    require(!has_audio && pdd.steps == 4, "prefixed unpruned PDD probe");
  }

  {
    test_synth::StBuilder sidecar;
    sidecar.add_zeros("token_refiner.final_norm.weight", Dtype::bf16, {hidden});
    sidecar.add_zeros("condition_proj.weight", Dtype::bf16, {hidden, text_dim});
    const fs::path p = td.dir / "sidecar.safetensors";
    sidecar.write(p);
    const Safetensors st(p);
    require(!detail::has_non_block_tensors(st), "missing both adaln_t_table and time_embedder must return false");
    require(build_unpruned_adaln(st, "", p) == nullptr, "absent time_embedder returns nullptr");
  }

  {
    test_synth::StBuilder bad;
    bad.add_zeros("time_embedder.proj_in.weight", Dtype::bf16, {k_time_hidden_dim, 128});
    bad.add_zeros("time_embedder.proj_in.bias", Dtype::bf16, {k_time_hidden_dim});
    bad.add_zeros("time_embedder.proj_out.weight", Dtype::bf16, {k_time_out_dim, k_time_hidden_dim});
    bad.add_zeros("time_embedder.proj_out.bias", Dtype::bf16, {k_time_out_dim});
    const fs::path p = td.dir / "bad_shape.safetensors";
    bad.write(p);
    const Safetensors st(p);
    require(!error_of([&] { (void)build_unpruned_adaln(st, "", p); }).empty(), "bad time_embedder shape must throw");
  }

  {
    test_synth::StBuilder bad_i8;
    bad_i8.add_zeros("layer.weight", Dtype::i8, {16, k_time_out_dim});
    bad_i8.add_scalar<float>("layer.weight_scale", Dtype::f32, 0.1f, true);
    bad_i8.add_u8("layer.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})");
    bad_i8.add_zeros("layer.bias", Dtype::f32, {16});
    bad_i8.add_zeros("nobias.weight", Dtype::bf16, {16, k_time_out_dim});
    const fs::path p = td.dir / "bad_i8.safetensors";
    bad_i8.write(p);
    const Safetensors st(p);
    require(!error_of([&] { validate_unpruned_adaln_layer(st, p, "layer", 16); }).empty(),
            "convrot_groupsize=128 must throw");
    require(!error_of([&] { validate_unpruned_adaln_layer(st, p, "nobias", 16); }).empty(),
            "missing adaln bias must throw");
  }

  {
    const H3Linears h3_lin = linears_for(true, 1, 1);
    const fs::path qkv_lora = td.dir / "qkv_lora.safetensors";
    {
      test_synth::StBuilder lb;
      lb.add_zeros("blocks.0.attn.qkv_proj.lora_A.weight", Dtype::bf16, {4, hidden});
      lb.add_zeros("blocks.0.attn.qkv_proj.lora_B.weight", Dtype::bf16, {3 * heads * head_dim, 4});
      lb.write(qkv_lora);
    }
    const lora::File ok_files[2] = {{qkv_lora, 1.f, lora::Apply::fold}, {qkv_lora, 1.f, lora::Apply::branch}};
    const lora::Stack ok_stack = lora::open(ok_files, h3_lin.all, lora_policy());
    reject_adaln_loras(ok_stack, td.dir / "ckpt.safetensors");

    const fs::path blk_adaln_lora = td.dir / "blk_adaln.safetensors";
    {
      test_synth::StBuilder lb;
      lb.add_zeros("blocks.0.adaln_proj.linear.lora_A.weight", Dtype::bf16, {4, curve_dim});
      lb.add_zeros("blocks.0.adaln_proj.linear.lora_B.weight", Dtype::bf16, {6 * modalities * hidden, 4});
      lb.write(blk_adaln_lora);
    }
    for (lora::Apply apply : {lora::Apply::fold, lora::Apply::branch}) {
      const lora::File f{blk_adaln_lora, 1.f, apply};
      const lora::Stack st = lora::open(std::span(&f, 1), h3_lin.all, lora_policy());
      const std::string err = error_of([&] { reject_adaln_loras(st, td.dir / "ckpt.safetensors"); });
      require(err.find("adaln_proj.linear") != std::string::npos, "block adaln LoRA must be rejected");
    }

    const fs::path head_adaln_bias = td.dir / "head_adaln_bias.safetensors";
    {
      test_synth::StBuilder lb;
      lb.add_zeros("final_layer.adaln_proj.linear.diff_b", Dtype::f32, {2 * hidden});
      lb.write(head_adaln_bias);
    }
    const lora::File bf{head_adaln_bias, 1.f, lora::Apply::branch};
    const lora::Stack bstack = lora::open(std::span(&bf, 1), h3_lin.all, lora_policy());

    test_synth::StBuilder unpruned_min;
    unpruned_min.add_zeros("time_embedder.proj_in.weight", Dtype::bf16, {k_time_hidden_dim, k_time_freq_dim});
    unpruned_min.add_zeros("time_embedder.proj_in.bias", Dtype::bf16, {k_time_hidden_dim});
    unpruned_min.add_zeros("time_embedder.proj_out.weight", Dtype::bf16, {k_time_out_dim, k_time_hidden_dim});
    unpruned_min.add_zeros("time_embedder.proj_out.bias", Dtype::bf16, {k_time_out_dim});
    const fs::path up_path = td.dir / "up_min.safetensors";
    unpruned_min.write(up_path);
    const Safetensors up_st(up_path);

    Heap dummy_heap;
    std::optional<Safetensors> ov_owner;
    const detail::Load ok_load = detail::make_load(up_path, up_st, ok_stack, dummy_heap, nullptr, {}, ov_owner);
    require(ok_load.unpruned_adaln != nullptr, "make_load must populate unpruned_adaln");
    const std::string ml_err =
        error_of([&] { (void)detail::make_load(up_path, up_st, bstack, dummy_heap, nullptr, {}, ov_owner); });
    require(ml_err.find("adaln_proj.linear") != std::string::npos, "make_load must reject adaln LoRA on unpruned");

    const fs::path ov_bad = td.dir / "ov_adaln.safetensors";
    {
      test_synth::StBuilder ob;
      ob.add_zeros("blocks.0.adaln_proj.linear.weight", Dtype::bf16, {16, curve_dim});
      ob.write(ov_bad);
    }
    std::optional<Safetensors> ov_bad_owner;
    const std::string ov_err =
        error_of([&] { (void)detail::make_load(up_path, up_st, ok_stack, dummy_heap, nullptr, ov_bad, ov_bad_owner); });
    require(ov_err.find("adaln_proj.linear") != std::string::npos, "overlay overriding adaln without table must fail");

    const fs::path ov_ok = td.dir / "ov_qkv.safetensors";
    {
      test_synth::StBuilder ob;
      ob.add_zeros("blocks.0.attn.qkv_proj.weight", Dtype::bf16, {16, 16});
      ob.write(ov_ok);
    }
    std::optional<Safetensors> ov_ok_owner;
    const detail::Load ov_load = detail::make_load(up_path, up_st, ok_stack, dummy_heap, nullptr, ov_ok, ov_ok_owner);
    require(ov_load.unpruned_adaln != nullptr, "overlay not touching adaln must succeed");
  }

  {
    Model m;
    m.weights.has_audio = true;
    m.weights.adaln_unpruned = true;
    m.controlnet = std::make_unique<ControlNet>();
    Request req;
    req.control_latent = {0.f};
    req.video = {0.f};
    const std::string cn_err = error_of([&] { controlnet::prepare(m, req, plan::Settings{}, nullptr); });
    require(cn_err.find("--controlnet requires a pruned") != std::string::npos,
            "controlnet::prepare must reject unpruned checkpoint");
  }
}

}

int main() {
  return check::run("h3_unpruned_adaln", [] {
    test_projection_parity();
    test_numeric_edge_cases();
    test_detection_and_guards();
  });
}
