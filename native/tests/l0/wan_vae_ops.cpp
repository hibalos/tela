#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/wan_vae/wan_vae.h"
#include "models/wan_vae/kernels/ops.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::wan_vae;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

double host_ramp(int pos, int len, int ov_lo, int ov_hi) {
  double w = 1.0;
  if (ov_lo > 0 && pos < ov_lo) w *= (double(pos) + 0.5) / double(ov_lo);
  if (ov_hi > 0 && pos >= len - ov_hi) w *= (double(len - pos) - 0.5) / double(ov_hi);
  return w;
}

void check_f32_close(const std::vector<float>& got, const std::vector<double>& ref, double tol, const std::string& tag) {
  require(got.size() == ref.size(), tag + ": size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    require(std::isfinite(got[i]), tag + ": non-finite output");
    worst = std::max(worst, std::abs(double(got[i]) - ref[i]));
  }
  require(worst <= tol, tag + ": max_abs=" + std::to_string(worst) + " > " + std::to_string(tol));
}

void check_bf16_close(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, double rel_bar,
                      double abs_bar, const std::string& tag) {
  const double mabs = test_gpu::max_abs(got, ref);
  const double rl2 = test_gpu::rel_l2(got, ref, true);
  require(std::isfinite(mabs) && std::isfinite(rl2), tag + ": non-finite output");
  require(rl2 <= rel_bar || mabs <= abs_bar,
          tag + ": rel_l2=" + std::to_string(rl2) + " max_abs=" + std::to_string(mabs));
}

void test_patchify_unpatchify_feather(Rng& rng, cudaStream_t stream) {
  constexpr int frames = 2, full_h = 12, full_w = 16;
  constexpr int tile_h = 8, tile_w = 10;
  std::vector<float> rgb(sz(frames, 3 * full_h * full_w));
  for (float& v : rgb) v = static_cast<float>(rng.uniform() * 2.6 - 1.3);

  const DeviceBuf<float> rgb_d(rgb);
  DeviceBuf<float> acc_d(rgb.size()), wt_d(sz(full_h, full_w));
  CUDA_CHECK(cudaMemsetAsync(acc_d.ptr, 0, acc_d.bytes(), stream));
  CUDA_CHECK(cudaMemsetAsync(wt_d.ptr, 0, wt_d.bytes(), stream));

  const ops::FeatherSpec tiles[4] = {
      {0, 0, 0, 4, 0, 4},
      {0, 6, 0, 4, 4, 0},
      {4, 0, 4, 0, 0, 4},
      {4, 6, 4, 0, 4, 0},
  };

  DeviceBuf<__nv_bfloat16> patch_d(sz(frames, (tile_h / 2) * (tile_w / 2) * 12));
  std::vector<double> ref_acc(rgb.size(), 0.0);
  std::vector<double> ref_wt(sz(full_h, full_w), 0.0);

  for (const ops::FeatherSpec& f : tiles) {
    ops::patchify2(rgb_d.ptr, patch_d.ptr, frames, full_h, full_w, f.y0, f.x0, tile_h, tile_w, stream);
    ops::unpatchify2(patch_d.ptr, acc_d.ptr, wt_d.ptr, frames, full_h, full_w, tile_h, tile_w, f, true, true, stream);
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < tile_h; ++dy) {
          for (int dx = 0; dx < tile_w; ++dx) {
            const int oy = f.y0 + dy, ox = f.x0 + dx;
            const std::size_t idx = ((std::size_t(t) * 3 + c) * full_h + oy) * full_w + ox;
            const double val = std::clamp<double>(double(__bfloat162float(__float2bfloat16_rn(rgb[idx]))), -1.0, 1.0);
            const double w = host_ramp(dy, tile_h, f.ov_top, f.ov_bottom) * host_ramp(dx, tile_w, f.ov_left, f.ov_right);
            ref_acc[idx] += w * val;
            if (t == 0 && c == 0) ref_wt[sz(oy, full_w) + sz(ox)] += w;
          }
        }
      }
    }
  }
  ops::normalize_feathered(acc_d.ptr, wt_d.ptr, frames, 3, full_h, full_w, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  for (int t = 0; t < frames; ++t) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < full_h; ++y) {
        for (int x = 0; x < full_w; ++x) {
          const std::size_t idx = ((std::size_t(t) * 3 + c) * full_h + y) * full_w + x;
          ref_acc[idx] /= ref_wt[sz(y, full_w) + sz(x)];
        }
      }
    }
  }
  check_f32_close(acc_d.download(stream), ref_acc, 1e-4, "wan_vae patchify/unpatchify/feather");
}

void test_rms_norm_3d(Rng& rng, cudaStream_t stream) {
  for (int cols : {13, 64, 128, 384}) {
    constexpr int rows = 11;
    const auto x_h = test_gpu::rand_bf16_g4(rng, sz(rows, cols), 0.7);
    std::vector<float> gamma_h(sz(cols));
    for (float& g : gamma_h) g = static_cast<float>(0.5 + rng.uniform());
    const DeviceBuf<__nv_bfloat16> x_d(x_h);
    const DeviceBuf<float> g_d(gamma_h);
    DeviceBuf<__nv_bfloat16> out_d(sz(rows, cols));

    for (bool silu : {false, true}) {
      out_d.poison_nan(stream);
      ops::rms_norm_3d(x_d.ptr, g_d.ptr, out_d.ptr, rows, cols, silu, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      std::vector<double> ref(sz(rows, cols));
      const double scale = std::sqrt(double(cols));
      for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
          const double v = check::scalar_f64(x_h[sz(r, cols) + sz(c)]);
          ss += v * v;
        }
        const double inv = scale / std::max(std::sqrt(ss), 1e-12);
        for (int c = 0; c < cols; ++c) {
          double v = check::scalar_f64(x_h[sz(r, cols) + sz(c)]) * inv * double(gamma_h[sz(c)]);
          if (silu) v = v / (1.0 + std::exp(-v));
          ref[sz(r, cols) + sz(c)] = v;
        }
      }
      check_bf16_close(out_d.download(stream), ref, 0.015, 0.015,
                       "wan_vae rms_norm_3d c=" + std::to_string(cols) + " silu=" + std::to_string(silu));
    }
    const std::string ov_err =
        check::error_of([&] { ops::rms_norm_3d(x_d.ptr, g_d.ptr, const_cast<__nv_bfloat16*>(x_d.ptr), rows, cols, false, stream); });
    require(!ov_err.empty(), "rms_norm_3d must reject overlapping in/out");
  }
}

void test_bias_and_interleave(Rng& rng, cudaStream_t stream) {
  for (int cols : {13, 64}) {
    constexpr int rows = 9;
    std::vector<float> src_h(sz(rows, cols)), bias_h(sz(cols));
    for (float& v : src_h) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
    for (float& v : bias_h) v = static_cast<float>(rng.uniform() - 0.5);
    const auto res_h = test_gpu::rand_bf16_g4(rng, sz(rows, cols), 0.5);

    const DeviceBuf<float> src_d(src_h), bias_d(bias_h);
    const DeviceBuf<__nv_bfloat16> res_d(res_h);
    DeviceBuf<__nv_bfloat16> dst_d(sz(rows, cols));

    for (bool hb : {false, true}) {
      for (bool hr : {false, true}) {
        dst_d.poison_nan(stream);
        ops::f32_bias_to_bf16(src_d.ptr, hb ? bias_d.ptr : nullptr, hr ? res_d.ptr : nullptr, dst_d.ptr, rows, cols,
                              stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<double> ref(sz(rows, cols));
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) {
            double v = double(src_h[sz(r, cols) + sz(c)]);
            if (hb) v += double(bias_h[sz(c)]);
            if (hr) v += check::scalar_f64(res_h[sz(r, cols) + sz(c)]);
            ref[sz(r, cols) + sz(c)] = v;
          }
        }
        check_bf16_close(dst_d.download(stream), ref, 0.01, 0.01, "wan_vae f32_bias_to_bf16");
      }
    }
  }

  constexpr int t_in = 3, hw = 7, ch = 16;
  std::vector<float> src_h(sz(t_in * hw, ch * 2)), bias_h(sz(ch * 2));
  for (float& v : src_h) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : bias_h) v = static_cast<float>(rng.uniform() - 0.5);
  const DeviceBuf<float> src_d(src_h), bias_d(bias_h);
  DeviceBuf<__nv_bfloat16> dst_d(sz(t_in * 2 * hw, ch));
  ops::f32_bias_interleave_t2(src_d.ptr, bias_d.ptr, dst_d.ptr, t_in, hw, ch, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> ref(sz(t_in * 2 * hw, ch));
  for (int to = 0; to < t_in * 2; ++to) {
    for (int p = 0; p < hw; ++p) {
      for (int c = 0; c < ch; ++c) {
        const int src_c = (to & 1) * ch + c;
        ref[(sz(to, hw) + sz(p)) * sz(ch) + sz(c)] =
            double(src_h[(sz(to >> 1, hw) + sz(p)) * sz(ch * 2) + sz(src_c)]) + double(bias_h[sz(src_c)]);
      }
    }
  }
  check_bf16_close(dst_d.download(stream), ref, 0.01, 0.01, "wan_vae f32_bias_interleave_t2");
}

void test_avg_down_and_dup_up_and_nearest(Rng& rng, cudaStream_t stream) {
  struct AvgCase { int t, h, w, ic, oc, ft, fs; };
  const AvgCase avg_cases[] = {{2, 4, 6, 16, 16, 1, 2}, {3, 4, 4, 16, 32, 2, 2}, {3, 4, 4, 6, 12, 2, 2}};
  for (const AvgCase& c : avg_cases) {
    const int pad_t = (c.ft - (c.t % c.ft)) % c.ft;
    const int to = (c.t + pad_t) / c.ft, ho = c.h / c.fs, wo = c.w / c.fs;
    const int grp = (c.ic * c.ft * c.fs * c.fs) / c.oc;
    const auto x_h = test_gpu::rand_bf16_g4(rng, sz(c.t * c.h * c.w, c.ic), 0.8);
    const auto y0_h = test_gpu::rand_bf16_g4(rng, sz(to * ho * wo, c.oc), 0.3);
    const DeviceBuf<__nv_bfloat16> x_d(x_h);
    for (bool acc : {false, true}) {
      DeviceBuf<__nv_bfloat16> y_d(y0_h);
      ops::avg_down_3d(x_d.ptr, y_d.ptr, c.t, c.h, c.w, c.ic, c.oc, c.ft, c.fs, acc, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<double> ref(y0_h.size(), 0.0);
      for (int tt = 0; tt < to; ++tt) {
        for (int hh = 0; hh < ho; ++hh) {
          for (int ww = 0; ww < wo; ++ww) {
            for (int co = 0; co < c.oc; ++co) {
              double sum = 0.0;
              for (int g = 0; g < grp; ++g) {
                int flat = co * grp + g;
                const int dw = flat % c.fs; flat /= c.fs;
                const int dh = flat % c.fs; flat /= c.fs;
                const int dt = flat % c.ft;
                const int ci = flat / c.ft;
                const int ti = tt * c.ft + dt - pad_t;
                if (ti >= 0 && ti < c.t) {
                  const std::size_t si = ((std::size_t(ti) * c.h + (hh * c.fs + dh)) * c.w + (ww * c.fs + dw)) * c.ic + ci;
                  sum += check::scalar_f64(x_h[si]);
                }
              }
              const std::size_t di = ((std::size_t(tt) * ho + hh) * wo + ww) * c.oc + co;
              ref[di] = sum / double(grp) + (acc ? check::scalar_f64(y0_h[di]) : 0.0);
            }
          }
        }
      }
      check_bf16_close(y_d.download(stream), ref, 0.015, 0.015, "wan_vae avg_down_3d");
    }
  }

  struct DupCase { int t, h, w, ic, oc, ft, fs; bool first; };
  const DupCase dup_cases[] = {
      {2, 3, 4, 16, 16, 2, 2, true},
      {2, 3, 4, 16, 16, 2, 2, false},
      {2, 3, 4, 32, 16, 1, 2, false},
      {2, 3, 3, 12, 6, 2, 2, true},
  };
  for (const DupCase& c : dup_cases) {
    const int t_start = c.first ? (c.ft - 1) : 0;
    const int to = c.t * c.ft - t_start, ho = c.h * c.fs, wo = c.w * c.fs;
    const int reps = (c.oc * c.ft * c.fs * c.fs) / c.ic;
    const auto x_h = test_gpu::rand_bf16_g4(rng, sz(c.t * c.h * c.w, c.ic), 0.8);
    const auto y0_h = test_gpu::rand_bf16_g4(rng, sz(to * ho * wo, c.oc), 0.3);
    const DeviceBuf<__nv_bfloat16> x_d(x_h);
    for (bool acc : {false, true}) {
      DeviceBuf<__nv_bfloat16> y_d(y0_h);
      ops::dup_up_3d(x_d.ptr, y_d.ptr, c.t, c.h, c.w, c.ic, c.oc, c.ft, c.fs, c.first, acc, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<double> ref(y0_h.size(), 0.0);
      for (int tt = 0; tt < to; ++tt) {
        for (int hh = 0; hh < ho; ++hh) {
          for (int ww = 0; ww < wo; ++ww) {
            for (int co = 0; co < c.oc; ++co) {
              const int tf = tt + t_start, ti = tf / c.ft, dt = tf - ti * c.ft;
              const int hi = hh / c.fs, dh = hh - hi * c.fs;
              const int wi = ww / c.fs, dw = ww - wi * c.fs;
              const int ci = (((co * c.ft + dt) * c.fs + dh) * c.fs + dw) / reps;
              const std::size_t si = ((std::size_t(ti) * c.h + hi) * c.w + wi) * c.ic + ci;
              const std::size_t di = ((std::size_t(tt) * ho + hh) * wo + ww) * c.oc + co;
              ref[di] = check::scalar_f64(x_h[si]) + (acc ? check::scalar_f64(y0_h[di]) : 0.0);
            }
          }
        }
      }
      check_bf16_close(y_d.download(stream), ref, 0.015, 0.015, "wan_vae dup_up_3d");
    }
  }

  constexpr int nf = 2, nh = 5, nw = 7, nc = 12;
  const auto nx_h = test_gpu::rand_bf16_g4(rng, sz(nf * nh * nw, nc), 0.8);
  const DeviceBuf<__nv_bfloat16> nx_d(nx_h);
  DeviceBuf<__nv_bfloat16> ny_d(sz(nf * (nh * 2) * (nw * 2), nc));
  ops::nearest_up_2d(nx_d.ptr, ny_d.ptr, nf, nh, nw, nc, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto ny_h = ny_d.download(stream);
  for (int t = 0; t < nf; ++t)
    for (int y = 0; y < nh * 2; ++y)
      for (int x = 0; x < nw * 2; ++x)
        for (int c = 0; c < nc; ++c) {
          const std::size_t si = ((std::size_t(t) * nh + (y >> 1)) * nw + (x >> 1)) * nc + c;
          const std::size_t di = ((std::size_t(t) * (nh * 2) + y) * (nw * 2) + x) * nc + c;
          require(check::scalar_f64(ny_h[di]) == check::scalar_f64(nx_h[si]), "wan_vae nearest_up_2d mismatch");
        }
}

void test_softmax_and_latents(Rng& rng, cudaStream_t stream) {
  constexpr int rows = 9, cols = 19, cols_pad = 32;
  std::vector<float> scores(sz(rows, cols_pad), 999.0f);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) scores[sz(r, cols_pad) + sz(c)] = static_cast<float>(rng.uniform() * 6.0 - 3.0 + 50.0);
  const DeviceBuf<float> sc_d(scores);
  DeviceBuf<__nv_bfloat16> pr_d(sz(rows, cols_pad));
  pr_d.poison_nan(stream);
  ops::softmax_rows_to_bf16(sc_d.ptr, pr_d.ptr, rows, cols, cols_pad, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = pr_d.download(stream);
  std::vector<double> ref(sz(rows, cols_pad), 0.0);
  for (int r = 0; r < rows; ++r) {
    double mx = -1e30;
    for (int c = 0; c < cols; ++c) mx = std::max(mx, double(scores[sz(r, cols_pad) + sz(c)]));
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += std::exp(double(scores[sz(r, cols_pad) + sz(c)]) - mx);
    for (int c = 0; c < cols; ++c) ref[sz(r, cols_pad) + sz(c)] = std::exp(double(scores[sz(r, cols_pad) + sz(c)]) - mx) / sum;
    for (int c = cols; c < cols_pad; ++c) require(check::scalar_f64(got[sz(r, cols_pad) + sz(c)]) == 0.0, "softmax tail not zero");
  }
  check_bf16_close(got, ref, 0.015, 0.005, "wan_vae softmax_rows_to_bf16");

  constexpr int lat_t = 2, h = 6, w = 8, z_dim = 48;
  std::vector<float> mu(sz(h * w, z_dim)), bias(sz(z_dim)), mean(k_latent_mean.begin(), k_latent_mean.end()),
      stdv(k_latent_std.begin(), k_latent_std.end());
  for (float& v : mu) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : bias) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  const DeviceBuf<float> mu_d(mu), bias_d(bias), mean_d(mean), stdv_d(stdv);
  DeviceBuf<float> lat_d(sz(z_dim * lat_t, h * w));
  DeviceBuf<__nv_bfloat16> denorm_d(sz(h * w, z_dim));
  CUDA_CHECK(cudaMemsetAsync(lat_d.ptr, 0, lat_d.bytes(), stream));
  const ops::FeatherSpec full_f{0, 0, 0, 0, 0, 0};
  ops::normalize_latent(mu_d.ptr, bias_d.ptr, mean_d.ptr, stdv_d.ptr, lat_d.ptr, nullptr, 1, lat_t, h, w, h, w, z_dim,
                        full_f, false, stream);
  ops::denormalize_latent(lat_d.ptr, mean_d.ptr, stdv_d.ptr, denorm_d.ptr, 1, lat_t, h, w, 0, 0, h, w, z_dim, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> expected_mu(sz(h * w, z_dim));
  for (int i = 0; i < h * w; ++i)
    for (int c = 0; c < z_dim; ++c) expected_mu[sz(i, z_dim) + sz(c)] = double(mu[sz(i, z_dim) + sz(c)]) + double(bias[sz(c)]);
  check_bf16_close(denorm_d.download(stream), expected_mu, 0.015, 0.015, "wan_vae normalize/denormalize_latent");
}

}  // namespace

int main() {
  return test_gpu::run("wan_vae_ops", [] {
    test_gpu::VramScope vram;
    const gpu::Stream stream = gpu::Stream::create(true);
    Rng rng{0x57414E56414501ULL};
    test_patchify_unpatchify_feather(rng, stream.get());
    test_rms_norm_3d(rng, stream.get());
    test_bias_and_interleave(rng, stream.get());
    test_avg_down_and_dup_up_and_nearest(rng, stream.get());
    test_softmax_and_latents(rng, stream.get());
    vram.check_clean("wan_vae_ops");
    std::printf("PASS wan_vae_ops: all 12 Wan VAE GPU kernels verified against FP64 oracle\n");
  });
}
