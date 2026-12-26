#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::linear;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct CalibHostOut {
  std::vector<std::uint8_t> qw;
  std::vector<__half> ws;
  std::vector<__nv_bfloat16> lu, ld, sm;
  std::vector<double> iter_errs;
  double best_err = 0.0;
};

CalibHostOut run_calibrator(const std::vector<float>& w_host, const std::vector<__nv_bfloat16>& x_rms_host, int n,
                            int k, const tela::linear::int4::CalibrateOptions& opts, int layer_idx, cudaStream_t stream) {
  const int rank = opts.rank, grp = opts.group_size;
  const DeviceBuf<float> d_w(w_host);
  const DeviceBuf<__nv_bfloat16> d_x(x_rms_host);
  DeviceBuf<std::byte> d_out(tela::linear::int4::weight_bytes(n, k, rank, grp));
  tela::linear::int4::Calibrator cal(n, k, rank, opts);
  const auto raw = cal.calibrate_layer(d_w.ptr, d_x.ptr, n, k, layer_idx, tela::linear::int4::place_weight(d_out.ptr, n, k, rank, grp), stream);
  return {test_gpu::download_vec<std::uint8_t>(raw.q_weight, sz(n, k / 2), stream),
          test_gpu::download_vec<__half>(raw.w_scale_nk, sz(n, k / grp), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.lora_up, sz(n, rank), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.lora_down_raw, sz(rank, k), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.smooth_scale, sz(k), stream),
          cal.last_iter_errors(),
          cal.last_best_error()};
}

std::vector<float> reconstruct_smoothed(const CalibHostOut& out, int n, int k, int rank, int grp) {
  const int groups = k / grp;
  std::vector<float> w_hat(sz(n, k), 0.f);
  std::vector<double> blk(sz(grp));
  for (int row = 0; row < n; ++row) {
    const std::uint8_t* qw_row = out.qw.data() + sz(row, k / 2);
    float* dst = w_hat.data() + sz(row, k);
    for (int g = 0; g < groups; ++g) {
      const double sf = test_gpu::scalar_f64(out.ws[sz(row, groups) + sz(g)]);
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        blk[sz(j)] = static_cast<double>(test_gpu::unpack_s4(qw_row[col >> 1], col & 1)) * sf;
      }
      test_gpu::hadamard_f64(blk.data(), grp);
      for (int j = 0; j < grp; ++j) dst[g * grp + j] = static_cast<float>(blk[sz(j)]);
    }
    for (int r = 0; r < rank; ++r) {
      const float u = __bfloat162float(out.lu[sz(row, rank) + sz(r)]);
      const __nv_bfloat16* ld_r = out.ld.data() + sz(r, k);
      for (int c = 0; c < k; ++c) dst[c] += u * __bfloat162float(ld_r[c]);
    }
  }
  return w_hat;
}

double diag_hessian_rel_err(const std::vector<float>& w_orig, const std::vector<__nv_bfloat16>& x_rms,
                            const CalibHostOut& out, int n, int k, int rank, int grp, double damping) {
  const auto w_hat = reconstruct_smoothed(out, n, k, rank, grp);
  std::vector<double> h(sz(k));
  double sum_h = 0.0;
  for (int c = 0; c < k; ++c) {
    const double d = std::max(test_gpu::scalar_f64(x_rms[sz(c)]), 1e-5) / std::max(test_gpu::scalar_f64(out.sm[sz(c)]), 1e-5);
    h[sz(c)] = d * d;
    sum_h += h[sz(c)];
  }
  const double mean_h = std::max(sum_h / static_cast<double>(k), 1e-30);
  double num = 0.0, den = 0.0;
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) {
      const std::size_t idx = sz(r, k) + sz(c);
      const double ws = static_cast<double>(w_orig[idx]) * test_gpu::scalar_f64(out.sm[sz(c)]);
      const double diff = ws - static_cast<double>(w_hat[idx]), hd = h[sz(c)] + damping * mean_h;
      num += diff * diff * hd;
      den += ws * ws * hd;
    }
  return std::sqrt(num / std::max(den, 1e-30));
}

void check_finite_and_bounded(const CalibHostOut& out, float max_ld_abs) {
  for (auto v : out.ws) require(std::isfinite(__half2float(v)), "non-finite w_scale");
  for (auto v : out.lu) require(std::isfinite(__bfloat162float(v)), "non-finite lora_up");
  float ld_max = 0.f;
  for (auto v : out.ld) {
    const float f = __bfloat162float(v);
    require(std::isfinite(f), "non-finite lora_down");
    ld_max = std::max(ld_max, std::fabs(f));
  }
  for (auto v : out.sm) require(std::isfinite(__bfloat162float(v)), "non-finite smooth_scale");
  require(ld_max <= max_ld_abs, "lora_down blew up: max |lora_down|=" + std::to_string(ld_max) + " > " + std::to_string(max_ld_abs));
}

void test_blowup_regression(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 512;
  Rng rng(101);
  const auto w = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.04);
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c)
    x_rms[sz(c)] = __float2bfloat16_rn(c < 24 ? 54.75f : (c < 64 ? 1.5f : (c < 192 ? 0.08f : 0.003876f)));

  tela::linear::int4::CalibrateOptions base_opts{}, def_opts{};
  base_opts.gamma = 0.f;
  base_opts.iters = 0;
  base_opts.clip_w = 0.90f;
  base_opts.diag_gptq = false;
  const auto out_base = run_calibrator(w, x_rms, k_n, k_k, base_opts, 0, stream);
  const auto out_def = run_calibrator(w, x_rms, k_n, k_k, def_opts, 0, stream);
  check_finite_and_bounded(out_def, 50.f);

  const double err_base = diag_hessian_rel_err(w, x_rms, out_base, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double err_def = diag_hessian_rel_err(w, x_rms, out_def, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double cut_pct = (1.0 - err_def / err_base) * 100.0;
  std::printf("  blowup_14126x: base=%.5f def=%.5f cut=%.1f%%\n", err_base, err_def, cut_pct);
  require(cut_pct >= 25.0, "damped HSVD+DiagGPTQ must cut >=25% error on 14,126x spread");
}

void test_rank_deficient_quasar(cudaStream_t stream) {
  constexpr int k_n = 256, k_k = 512;
  Rng rng(202);
  const auto a = test_gpu::rand_f32_g4(rng, sz(k_n, 12), 0.1), b = test_gpu::rand_f32_g4(rng, sz(12, k_k), 0.1);
  std::vector<float> w(sz(k_n, k_k), 0.f);
  for (int r = 0; r < k_n; ++r)
    for (int j = 0; j < 12; ++j)
      for (int c = 0; c < k_k - 64; ++c) w[sz(r, k_k) + sz(c)] += a[sz(r, 12) + sz(j)] * b[sz(j, k_k) + sz(c)];

  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c) x_rms[sz(c)] = __float2bfloat16_rn(c < k_k - 64 ? 1.0f : 0.0f);

  const auto out = run_calibrator(w, x_rms, k_n, k_k, tela::linear::int4::CalibrateOptions{}, 1, stream);
  check_finite_and_bounded(out, 50.f);
  std::printf("  rank_deficient_quasar: ok (best_err=%.6g)\n", out.best_err);
}

void test_monotonic_and_l2_ablation(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 1024;
  Rng rng(303);
  std::vector<float> w(sz(k_n, k_k));
  for (float& v : w) {
    const double g = test_gpu::gaussian4(rng);
    v = static_cast<float>(0.025 * g * (1.0 + 0.35 * g * g));
  }
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c)
    x_rms[sz(c)] = __float2bfloat16_rn((c % 256 < 16) ? 20.0f : ((c % 256 < 64) ? 2.5f : 0.2f));

  tela::linear::int4::CalibrateOptions l1_opts{}, l1_clip_opts{}, full_opts{}, no_iter_opts{};
  l1_opts.clip_w = 0.90f;
  l1_opts.diag_gptq = false;
  l1_clip_opts.clip_w = 0.0f;
  l1_clip_opts.diag_gptq = false;
  no_iter_opts.iters = 0;

  const auto out_no_iter = run_calibrator(w, x_rms, k_n, k_k, no_iter_opts, 2, stream);
  const auto out_l1 = run_calibrator(w, x_rms, k_n, k_k, l1_opts, 2, stream);
  const auto out_clip = run_calibrator(w, x_rms, k_n, k_k, l1_clip_opts, 2, stream);
  const auto out_full = run_calibrator(w, x_rms, k_n, k_k, full_opts, 2, stream);

  require(out_full.iter_errs.size() == 3, "iters=3 must record 3 iteration errors");
  const double min_iter = *std::min_element(out_full.iter_errs.begin(), out_full.iter_errs.end());
  require(std::fabs(out_full.best_err - min_iter) <= 1e-9 * std::max(min_iter, 1.0), "best_err must match min across iterations");
  require(out_full.iter_errs[2] <= out_full.iter_errs[0] * 1.001, "T=3 alternating loop must improve over T=1");

  const double e_no_iter = diag_hessian_rel_err(w, x_rms, out_no_iter, k_n, k_k, 32, 256, 0.01);
  const double e_l1 = diag_hessian_rel_err(w, x_rms, out_l1, k_n, k_k, 32, 256, 0.01);
  const double e_clip = diag_hessian_rel_err(w, x_rms, out_clip, k_n, k_k, 32, 256, 0.01);
  const double e_full = diag_hessian_rel_err(w, x_rms, out_full, k_n, k_k, 32, 256, 0.01);
  std::printf("  synth_ablation: iters0=%.5f L1=%.5f L1+clip=%.5f L1+clip+DiagGPTQ=%.5f (iters=[%.4g, %.4g, %.4g])\n",
              e_no_iter, e_l1, e_clip, e_full, out_full.iter_errs[0], out_full.iter_errs[1], out_full.iter_errs[2]);
  require(e_full < e_no_iter, "T=3 must beat iters=0");
  require(e_clip <= e_l1 + 1e-5, "10-pt weighted clip search must not regress over fixed 0.90");
  require(e_full < e_clip, "Diag-Hadamard-Block256 GPTQ must strictly beat weighted RTN on non-uniform channels");
}

void test_h3_width_and_guards(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 5376;
  Rng rng(404);
  const auto w = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.03);
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c) x_rms[sz(c)] = __float2bfloat16_rn((c % 256 < 8) ? 18.0f : 0.4f);

  const tela::linear::int4::CalibrateOptions def_opts{};
  const auto out = run_calibrator(w, x_rms, k_n, k_k, def_opts, 3, stream);
  check_finite_and_bounded(out, 50.f);
  require(out.iter_errs.size() == 3 && out.iter_errs[2] <= out.iter_errs[0] * 1.001, "H3-width K=5376 calibration must converge cleanly");

  const DeviceBuf<float> d_w(std::vector<float>(sz(256, 512), 0.01f));
  const DeviceBuf<__nv_bfloat16> d_x(std::vector<__nv_bfloat16>(512u, __float2bfloat16_rn(1.0f)));
  DeviceBuf<std::byte> d_out(tela::linear::int4::weight_bytes(256, 512, 32, 256));
  tela::linear::int4::Calibrator cal(256, 512, 32, def_opts);
  const Weight ok_w = tela::linear::int4::place_weight(d_out.ptr, 256, 512, 32, 256);
  Weight bad_rank = ok_w;
  bad_rank.rank = 64;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 512, 0, bad_rank, stream); }).empty(),
          "rank > calibrator max rank must throw");
  Weight bad_grp = ok_w;
  bad_grp.group_size = 96;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 512, 0, bad_grp, stream); }).empty(),
          "unsupported group_size=96 must throw");
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 384, 0, ok_w, stream); }).empty(),
          "k not divisible by group_size must throw");
  std::printf("  h3_width_5376_and_guards: ok\n");
}

void test_group_sizes_64_128(cudaStream_t stream, bool fast = false) {
  const int k_n = fast ? 64 : 256, k_k = fast ? 256 : 512;
  Rng rng(505);
  const auto w = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.03);
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c) x_rms[sz(c)] = __float2bfloat16_rn((c % 64 < 8) ? 14.0f : 0.35f);

  const std::vector<int> grps = fast ? std::vector<int>{256} : std::vector<int>{64, 128};
  for (int grp : grps) {
    tela::linear::int4::CalibrateOptions rtn_opts{}, full_opts{};
    rtn_opts.group_size = grp;
    rtn_opts.gamma = 0.f;
    rtn_opts.iters = 0;
    rtn_opts.clip_w = 0.90f;
    rtn_opts.diag_gptq = false;
    full_opts.group_size = grp;
    if (fast) full_opts.iters = 1;
    const auto out_rtn = run_calibrator(w, x_rms, k_n, k_k, rtn_opts, 4, stream);
    const auto out_full = run_calibrator(w, x_rms, k_n, k_k, full_opts, 4, stream);
    check_finite_and_bounded(out_full, 50.f);
    const double err_rtn = diag_hessian_rel_err(w, x_rms, out_rtn, k_n, k_k, full_opts.rank, grp, 0.01);
    const double err_full = diag_hessian_rel_err(w, x_rms, out_full, k_n, k_k, full_opts.rank, grp, 0.01);
    std::printf("  group_size=%-3d: rtn=%.5f full=%.5f\n", grp, err_rtn, err_full);
    require(err_full < err_rtn, "calibrated g=" + std::to_string(grp) + " must strictly beat RTN");
  }
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_calibrate_int4", [&] {
    if (!gpu::supported(Format::int4, gpu::read(0))) throw check::Skip{"unsupported GPU"};
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    const auto stream = gpu::Stream::create(false);
    if (fast) {
      test_group_sizes_64_128(stream, true);
      return;
    }
    test_blowup_regression(stream);
    test_rank_deficient_quasar(stream);
    test_monotonic_and_l2_ablation(stream);
    test_group_sizes_64_128(stream);
    test_h3_width_and_guards(stream);
  });
}
