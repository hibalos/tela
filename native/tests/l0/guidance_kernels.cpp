#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/common/guidance.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace tela;
using namespace tela::model;

namespace {

double max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
  check::require(a.size() == b.size(), "size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(double(a[i]) - b[i]));
  return worst;
}

std::vector<float> make_vec(std::size_t n, int seed_offset) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = std::sin(0.13f * float(i + seed_offset)) + 0.35f * std::cos(0.29f * float(i * 3 + seed_offset));
  return v;
}

std::vector<double> oracle_tcfg(const std::vector<float>& x, const std::vector<float>& cond,
                                const std::vector<float>& uncond, std::size_t off, std::size_t n) {
  double uu = 0.0, cc = 0.0, uc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double u = double(x[off + i]) - double(uncond[off + i]);
    const double c = double(x[off + i]) - double(cond[off + i]);
    uu += u * u;
    cc += c * c;
    uc += u * c;
  }
  const double tr = uu + cc, diff = uu - cc;
  const double lam1 = 0.5 * (tr + std::sqrt(diff * diff + 4.0 * uc * uc));
  double a = 0.0, b = 0.0;
  if (std::fabs(uc) > 1e-12) {
    a = lam1 - cc;
    b = uc;
  } else if (uu >= cc) {
    a = 1.0;
  } else {
    b = 1.0;
  }
  const double vnorm2 = a * a * uu + 2.0 * a * b * uc + b * b * cc;
  double ka = 1.0, kb = 0.0;
  if (vnorm2 > 1e-24) {
    const double proj = (a * uu + b * uc) / vnorm2;
    ka = proj * a;
    kb = proj * b;
  }
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = double(x[off + i]);
    const double u = xi - double(uncond[off + i]);
    const double c = xi - double(cond[off + i]);
    out[i] = xi - (ka * u + kb * c);
  }
  return out;
}

}

int main() {
  return check::run("guidance_kernels", [] {
    gpu::Stream stream = gpu::Stream::create(true);
    constexpr int v_ch = 24, a_ch = 32;
    constexpr std::size_t v_sp = 64, a_sp = 40;
    constexpr std::size_t v_n = std::size_t(v_ch) * v_sp;
    constexpr std::size_t a_n = std::size_t(a_ch) * a_sp;
    constexpr std::size_t tot = v_n + a_n;

    const std::vector<float> h_x = make_vec(tot, 1);
    const std::vector<float> h_c = make_vec(tot, 7);
    const std::vector<float> h_u = make_vec(tot, 19);
    const std::vector<float> h_s = make_vec(tot, 31);

    Arena arena;
    arena.resize(tot * 8 * sizeof(float) + 4096);
    Bump bm = Bump::over(arena.at(0), arena.capacity());
    auto* d_x = bm.alloc<float>(tot, 256);
    auto* d_c = bm.alloc<float>(tot, 256);
    auto* d_u = bm.alloc<float>(tot, 256);
    auto* d_s = bm.alloc<float>(tot, 256);
    auto* d_saved = bm.alloc<float>(tot, 256);
    auto* d_mom = bm.alloc<float>(tot, 256);
    auto* d_scr = bm.alloc<double>(guidance::k_scratch_doubles, 256);

    auto upload = [&](float* dst, const std::vector<float>& src) {
      CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    };
    auto download = [&](const float* src, std::size_t n) {
      std::vector<float> out(n);
      CUDA_CHECK(cudaMemcpyAsync(out.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      return out;
    };

    upload(d_x, h_x);
    upload(d_s, h_s);

    {
      upload(d_c, h_c);
      upload(d_u, h_u);
      guidance::tcfg_pre(d_x, d_c, d_u, 0, v_n, d_scr, stream);
      guidance::tcfg_pre(d_x, d_c, d_u, v_n, a_n, d_scr, stream);
      const std::vector<float> got = download(d_u, tot);
      const std::vector<double> ref_v = oracle_tcfg(h_x, h_c, h_u, 0, v_n);
      const std::vector<double> ref_a = oracle_tcfg(h_x, h_c, h_u, v_n, a_n);
      check::require(max_abs_diff({got.begin(), got.begin() + v_n}, ref_v) < 1e-5, "tcfg video matches FP64 oracle");
      check::require(max_abs_diff({got.begin() + v_n, got.end()}, ref_a) < 1e-5, "tcfg audio matches FP64 oracle");

      std::vector<float> h_u_pert = h_u;
      for (std::size_t i = v_n; i < tot; ++i) h_u_pert[i] *= 100.f;
      upload(d_u, h_u_pert);
      guidance::tcfg_pre(d_x, d_c, d_u, 0, v_n, d_scr, stream);
      const std::vector<float> got_v2 = download(d_u, v_n);
      check::require(std::equal(got_v2.begin(), got_v2.end(), got.begin()),
                     "tcfg video stream is bit-exact independent of audio magnitude");
    }

    {
      upload(d_c, h_c);
      upload(d_u, h_u);
      guidance::cfg_zero_star(d_x, d_c, d_u, 3.5f, true, true, 0, v_n, d_scr, stream);
      const std::vector<float> z0 = download(d_c, v_n);
      check::require(std::equal(z0.begin(), z0.end(), h_x.begin()),
                     "cfg_zero_star init_zero sets x0 = x (v = 0) on the first evaluation");

      upload(d_c, h_c);
      guidance::cfg_zero_star(d_x, d_c, d_u, 3.5f, true, false, 0, v_n, d_scr, stream);
      const std::vector<float> got = download(d_c, v_n);
      double dot = 0.0, den = 0.0;
      for (std::size_t i = 0; i < v_n; ++i) {
        const double vc = double(h_x[i]) - double(h_c[i]);
        const double vu = double(h_x[i]) - double(h_u[i]);
        dot += vc * vu;
        den += vu * vu;
      }
      const double alpha = dot / (den + 1e-8);
      std::vector<double> ref(v_n);
      for (std::size_t i = 0; i < v_n; ++i)
        ref[i] = 3.5 * double(h_c[i]) + (1.0 - 3.5) * (alpha * double(h_u[i]) + (1.0 - alpha) * double(h_x[i]));
      check::require(max_abs_diff(got, ref) < 1e-5, "cfg_zero_star matches FP64 velocity-space oracle");

      const std::vector<float> ones(v_n, 1.f);
      CUDA_CHECK(cudaMemcpyAsync(d_x, ones.data(), v_n * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_c, ones.data(), v_n * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_u, ones.data(), v_n * sizeof(float), cudaMemcpyHostToDevice, stream));
      guidance::cfg_zero_star(d_x, d_c, d_u, 5.f, false, false, 0, v_n, d_scr, stream);
      const std::vector<float> fp = download(d_c, v_n);
      for (float v : fp) check::require(std::abs(v - 1.f) < 1e-5f, "cfg_zero_star preserves fixed point x=cond=uncond=1");
      upload(d_x, h_x);
    }

    {
      constexpr float s = 4.0f, eta = 0.5f, thresh = 2.0f, mom = -0.5f;
      upload(d_c, h_c);
      upload(d_u, h_u);
      guidance::apg_combine(d_c, d_u, s, eta, thresh, mom, d_mom, false, 0, v_n, d_scr, stream);
      const std::vector<float> got0 = download(d_c, v_n);
      upload(d_c, h_c);
      guidance::apg_combine(d_c, d_u, s, eta, thresh, mom, d_mom, true, 0, v_n, d_scr, stream);
      const std::vector<float> got1 = download(d_c, v_n);

      std::vector<double> prev_d(v_n);
      for (int step = 0; step < 2; ++step) {
        double dd = 0.0, dc = 0.0, cc = 0.0;
        std::vector<double> d(v_n);
        for (std::size_t i = 0; i < v_n; ++i) {
          const double raw = double(h_c[i]) - double(h_u[i]);
          d[i] = step == 0 ? raw : (raw + double(mom) * prev_d[i]);
          prev_d[i] = d[i];
          dd += d[i] * d[i];
          dc += d[i] * double(h_c[i]);
          cc += double(h_c[i]) * double(h_c[i]);
        }
        const double nd = std::sqrt(dd);
        const double sc = nd > double(thresh) ? double(thresh) / (nd + 1e-8) : 1.0;
        const double pc = (sc * dc) / (cc + 1e-8);
        std::vector<double> ref(v_n);
        for (std::size_t i = 0; i < v_n; ++i) {
          const double ds = sc * d[i];
          const double pp = pc * double(h_c[i]);
          const double po = ds - pp;
          ref[i] = double(h_c[i]) + (double(s) - 1.0) * (double(eta) * pp + po);
        }
        check::require(max_abs_diff(step == 0 ? got0 : got1, ref) < 1e-5, "apg matches FP64 oracle");
      }
    }

    for (const bool pre : {false, true}) {
      upload(d_saved, h_c);
      upload(d_c, h_u);
      guidance::cfg_norm(d_saved, d_c, 0.8f, pre, 0, v_ch, v_sp, stream);
      const std::vector<float> got = download(d_c, v_n);
      std::vector<double> ref(v_n);
      for (std::size_t p = 0; p < v_sp; ++p) {
        double nc2 = 0.0, no2 = 0.0;
        for (int c = 0; c < v_ch; ++c) {
          const std::size_t idx = std::size_t(c) * v_sp + p;
          nc2 += double(h_c[idx]) * double(h_c[idx]);
          no2 += double(h_u[idx]) * double(h_u[idx]);
        }
        const double nc = std::sqrt(nc2), no = std::sqrt(no2);
        const double mult = pre ? (0.8 * (nc / std::max(no, 1e-12)) + 0.2) : (std::min(1.0, nc / (no + 1e-8)) * 0.8);
        for (int c = 0; c < v_ch; ++c) {
          const std::size_t idx = std::size_t(c) * v_sp + p;
          ref[idx] = double(h_u[idx]) * mult;
        }
      }
      check::require(max_abs_diff(got, ref) < 1e-5, pre ? "cfg_norm pre matches oracle" : "cfg_norm post matches oracle");
    }

    {
      upload(d_saved, h_c);
      upload(d_c, h_u);
      guidance::slg_combine(d_saved, d_s, d_c, 2.5f, 0.7f, 0, v_n, d_scr, stream);
      const std::vector<float> got = download(d_c, v_n);
      std::vector<double> ref(v_n);
      double sc = 0.0, sc2 = 0.0, so = 0.0, so2 = 0.0;
      for (std::size_t i = 0; i < v_n; ++i) {
        ref[i] = double(h_u[i]) + (double(h_c[i]) - double(h_s[i])) * 2.5;
        sc += double(h_c[i]);
        sc2 += double(h_c[i]) * double(h_c[i]);
        so += ref[i];
        so2 += ref[i] * ref[i];
      }
      const double inv = 1.0 / double(v_n);
      const double std_c = std::sqrt(std::max(0.0, sc2 * inv - (sc * inv) * (sc * inv)));
      const double std_o = std::sqrt(std::max(0.0, so2 * inv - (so * inv) * (so * inv)));
      const double f = 0.7 * (std_c / std::max(std_o, 1e-8)) + 0.3;
      for (double& v : ref) v *= f;
      check::require(max_abs_diff(got, ref) < 1e-5, "slg_combine + rescale matches FP64 oracle");
    }

    {
      GuidanceConfig cfg{};
      cfg.mode = CfgMode::zero_star;
      cfg.tcfg = true;
      cfg.cfg_norm_strength = 1.0f;
      const guidance::StreamLayout streams[2] = {{0, v_n, v_ch, v_sp}, {v_n, a_n, a_ch, a_sp}};
      guidance::Workspace ws{d_scr, d_mom, false};
      upload(d_c, h_c);
      upload(d_u, h_u);
      guidance::apply_cfg_pipeline(cfg, d_x, d_c, d_u, d_saved, 3.0f, false, streams, ws, stream);
      const std::vector<float> got = download(d_c, tot);
      for (float v : got) check::require(std::isfinite(v), "composed guidance pipeline produces finite values");
    }

    {
      GuidanceConfig cfg{};
      cfg.cfg_norm_strength = 1.f;
      const guidance::StreamLayout streams[1] = {{0, v_n, v_ch, v_sp}};
      guidance::Workspace ws{d_scr, nullptr, false};
      const std::string err = check::error_of([&] {
        guidance::apply_cfg_pipeline(cfg, d_x, d_c, d_u, nullptr, 3.0f, false, streams, ws, stream);
      });
      check::require(err.find("saved cond") != std::string::npos, "cfg_norm without a saved cond buffer is rejected");
    }

    {
      for (const std::size_t n : {std::size_t(1), std::size_t(7), std::size_t(31), std::size_t(33), std::size_t(1025)}) {
        std::vector<float> x(n), c(n), u(n);
        for (std::size_t i = 0; i < n; ++i) {
          x[i] = 0.5f + 0.01f * float(i % 5);
          u[i] = x[i] - 0.5f;
          c[i] = 2.f * u[i];
        }
        const std::size_t bytes = n * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(d_x, x.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_c, c.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_u, u.data(), bytes, cudaMemcpyHostToDevice, stream));
        guidance::tcfg_pre(d_x, d_c, d_u, 0, n, d_scr, stream);
        const std::vector<float> got = download(d_u, n);
        const std::vector<double> ref = oracle_tcfg(x, c, u, 0, n);
        check::require(max_abs_diff(got, ref) < 1e-5, "tcfg collinear pair matches oracle at n=" + std::to_string(n));

        CUDA_CHECK(cudaMemcpyAsync(d_c, c.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_u, u.data(), bytes, cudaMemcpyHostToDevice, stream));
        guidance::apg_combine(d_c, d_u, 3.0f, 0.5f, 0.f, 0.f, nullptr, false, 0, n, d_scr, stream);
        for (float v : download(d_c, n))
          check::require(std::isfinite(v), "apg with norm_threshold 0 stays finite at n=" + std::to_string(n));

        CUDA_CHECK(cudaMemcpyAsync(d_c, c.data(), bytes, cudaMemcpyHostToDevice, stream));
        guidance::slg_combine(d_c, d_u, d_saved, 3.f, 0.5f, 0, n, d_scr, stream);
        for (float v : download(d_saved, n))
          check::require(std::isfinite(v), "slg_combine stays finite at n=" + std::to_string(n));
      }
    }

    {
      const std::vector<float> x = make_vec(v_n, 3);
      auto fill = [&](float* dst, float value) {
        const std::vector<float> v(v_n, value);
        CUDA_CHECK(cudaMemcpyAsync(dst, v.data(), v_n * sizeof(float), cudaMemcpyHostToDevice, stream));
      };
      auto put = [&](float* dst, const std::vector<float>& v) {
        CUDA_CHECK(cudaMemcpyAsync(dst, v.data(), v_n * sizeof(float), cudaMemcpyHostToDevice, stream));
      };

      put(d_x, x);
      put(d_c, x);
      put(d_u, x);
      guidance::tcfg_pre(d_x, d_c, d_u, 0, v_n, d_scr, stream);
      const std::vector<float> flat = download(d_u, v_n);
      check::require(std::equal(flat.begin(), flat.end(), x.begin()), "tcfg zero v_norm2 leaves x untouched");

      put(d_c, std::vector<float>(h_c.begin(), h_c.begin() + v_n));
      put(d_u, x);
      guidance::cfg_zero_star(d_x, d_c, d_u, 3.f, false, false, 0, v_n, d_scr, stream);
      const std::vector<float> zs = download(d_c, v_n);
      for (std::size_t i = 0; i < v_n; ++i) {
        const double want = 3.0 * double(h_c[i]) + (1.0 - 3.0) * double(x[i]);
        check::require(std::abs(double(zs[i]) - want) < 1e-5,
                       "cfg_zero_star zero den (alpha=0) yields s*cond + (1-s)*x");
      }

      fill(d_c, 0.f);
      put(d_u, std::vector<float>(h_u.begin(), h_u.begin() + v_n));
      guidance::apg_combine(d_c, d_u, 4.f, 0.5f, 2.f, 0.f, nullptr, false, 0, v_n, d_scr, stream);
      const std::vector<float> ap = download(d_c, v_n);
      double dd = 0.0;
      for (std::size_t i = 0; i < v_n; ++i) dd += double(h_u[i]) * double(h_u[i]);
      const double norm_d = std::sqrt(dd);
      const double sc = norm_d > 2.0 ? 2.0 / (norm_d + 1e-8) : 1.0;
      for (std::size_t i = 0; i < v_n; ++i) {
        const double want = (4.0 - 1.0) * sc * -double(h_u[i]);
        check::require(std::abs(double(ap[i]) - want) < 1e-5, "apg zero s_cc drops the parallel term");
      }

      fill(d_c, 0.f);
      put(d_saved, std::vector<float>(h_u.begin(), h_u.begin() + v_n));
      guidance::cfg_norm(d_c, d_saved, 0.8f, false, 0, v_ch, v_sp, stream);
      for (float v : download(d_saved, v_n))
        check::require(v == 0.f, "cfg_norm zero cond norm zeroes the post multiplier");
      put(d_saved, std::vector<float>(h_u.begin(), h_u.begin() + v_n));
      guidance::cfg_norm(d_c, d_saved, 0.8f, true, 0, v_ch, v_sp, stream);
      const std::vector<float> pre_out = download(d_saved, v_n);
      for (std::size_t i = 0; i < v_n; ++i)
        check::require(std::abs(double(pre_out[i]) - 0.2 * double(h_u[i])) < 1e-5,
                       "cfg_norm zero cond norm falls back to 1 - strength");

      put(d_c, std::vector<float>(h_c.begin(), h_c.begin() + v_n));
      fill(d_saved, 0.f);
      guidance::cfg_norm(d_c, d_saved, 0.8f, true, 0, v_ch, v_sp, stream);
      for (float v : download(d_saved, v_n)) check::require(std::isfinite(v), "cfg_norm zero out norm stays finite");

      fill(d_c, 2.f);
      fill(d_u, 1.f);
      fill(d_saved, 0.f);
      guidance::slg_combine(d_c, d_u, d_saved, 3.f, 0.5f, 0, v_n, d_scr, stream);
      for (float v : download(d_saved, v_n))
        check::require(std::abs(v - 1.5f) < 1e-5f, "slg rescale zero std_o falls back to 1 - rescale");
    }
  });
}
