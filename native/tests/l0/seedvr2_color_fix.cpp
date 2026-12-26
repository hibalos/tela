#include "common/test_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/seedvr2/kernels/color_fix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::seedvr2;

std::vector<double> cpu_blur_2d(const std::vector<double>& img, int h, int w, int r) {
  std::vector<double> out(img.size(), 0.0);
  const double k[3][3] = {{0.0625, 0.125, 0.0625}, {0.125, 0.25, 0.125}, {0.0625, 0.125, 0.0625}};
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < 3; ++c) {
        double s = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
          const int yy = std::clamp(y + dy * r, 0, h - 1);
          for (int dx = -1; dx <= 1; ++dx) {
            const int xx = std::clamp(x + dx * r, 0, w - 1);
            s += k[dy + 1][dx + 1] * img[(std::size_t(yy) * w + xx) * 3 + c];
          }
        }
        out[(std::size_t(y) * w + x) * 3 + c] = s;
      }
    }
  }
  return out;
}

std::vector<double> cpu_wavelet(const std::vector<float>& content, const std::vector<float>& style, int h, int w) {
  std::vector<double> c(content.begin(), content.end()), s(style.begin(), style.end());
  std::vector<double> c_high(c.size(), 0.0), s_cur = s, c_cur = c;
  const int max_r = std::max(1, std::min(h, w) / 8);
  for (int i = 0; i < 5; ++i) {
    const int r = std::min(1 << i, max_r);
    auto cl = cpu_blur_2d(c_cur, h, w, r);
    for (std::size_t j = 0; j < c.size(); ++j) c_high[j] += c_cur[j] - cl[j];
    c_cur = std::move(cl);
    s_cur = cpu_blur_2d(s_cur, h, w, r);
  }
  std::vector<double> out(c.size());
  for (std::size_t j = 0; j < c.size(); ++j) out[j] = std::clamp(c_high[j] + s_cur[j], -1.0, 1.0);
  return out;
}

std::vector<double> cpu_adain(const std::vector<float>& content, const std::vector<float>& style, int n_px) {
  std::vector<double> out(content.size());
  for (int c = 0; c < 3; ++c) {
    double mc = 0, ms = 0;
    for (int i = 0; i < n_px; ++i) {
      mc += content[std::size_t(i) * 3 + c];
      ms += style[std::size_t(i) * 3 + c];
    }
    mc /= n_px;
    ms /= n_px;
    double vc = 0, vs = 0;
    for (int i = 0; i < n_px; ++i) {
      const double dc = content[std::size_t(i) * 3 + c] - mc;
      const double ds = style[std::size_t(i) * 3 + c] - ms;
      vc += dc * dc;
      vs += ds * ds;
    }
    const double sc = std::sqrt(vc / n_px + 1e-5);
    const double ss = std::sqrt(vs / n_px + 1e-5);
    for (int i = 0; i < n_px; ++i)
      out[std::size_t(i) * 3 + c] = std::clamp((content[std::size_t(i) * 3 + c] - mc) / sc * ss + ms, -1.0, 1.0);
  }
  return out;
}

std::vector<double> cpu_lab(const std::vector<float>& content, const std::vector<float>& style, int h, int w) {
  const auto wav = cpu_wavelet(content, style, h, w);
  const int n = h * w;
  constexpr double delta = 6.0 / 29.0;
  constexpr double delta3 = delta * delta * delta;
  constexpr double kappa = (29.0 / 3.0) * (29.0 / 3.0) * (29.0 / 3.0);
  auto to_lab = [&](const std::vector<double>& img, std::vector<double>& L, std::vector<double>& A,
                    std::vector<double>& B) {
    L.resize(n);
    A.resize(n);
    B.resize(n);
    for (int i = 0; i < n; ++i) {
      auto lin = [](double v) {
        v = std::clamp((v + 1.0) * 0.5, 0.0, 1.0);
        return (v > 0.04045) ? std::pow((v + 0.055) / 1.055, 2.4) : (v / 12.92);
      };
      const double r = lin(img[i * 3 + 0]), g = lin(img[i * 3 + 1]), b = lin(img[i * 3 + 2]);
      const double x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
      const double y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
      const double z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
      auto f = [&](double t) { return (t > delta3) ? std::cbrt(t) : ((t * kappa + 16.0) / 116.0); };
      const double fx = f(x), fy = f(y), fz = f(z);
      L[i] = fy * 116.0 - 16.0;
      A[i] = (fx - fy) * 500.0;
      B[i] = (fy - fz) * 200.0;
    }
  };
  std::vector<double> cL, cA, cB, sL, sA, sB;
  to_lab(wav, cL, cA, cB);
  to_lab(std::vector<double>(style.begin(), style.end()), sL, sA, sB);

  auto match = [&](const std::vector<double>& src, const std::vector<double>& ref) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return src[a] < src[b]; });
    std::vector<double> rs = ref;
    std::sort(rs.begin(), rs.end());
    std::vector<double> out(n);
    for (int r = 0; r < n; ++r) out[idx[r]] = rs[r];
    return out;
  };
  auto mA = match(cA, sA);
  auto mB = match(cB, sB);
  auto mL = match(cL, sL);
  std::vector<double> out(std::size_t(n) * 3);
  for (int i = 0; i < n; ++i) {
    const double L = 0.8 * cL[i] + 0.2 * mL[i];
    const double fy = (L + 16.0) / 116.0;
    const double fx = mA[i] / 500.0 + fy;
    const double fz = fy - mB[i] / 200.0;
    auto fi = [&](double t) { return (t > delta) ? (t * t * t) : ((t * 116.0 - 16.0) / kappa); };
    const double x = fi(fx) * 0.95047, y = fi(fy), z = fi(fz) * 1.08883;
    auto srgb = [](double v) {
      const double u = (v > 0.0031308) ? (std::pow(std::max(v, 0.0), 1.0 / 2.4) * 1.055 - 0.055) : (v * 12.92);
      return std::clamp(u, 0.0, 1.0) * 2.0 - 1.0;
    };
    out[i * 3 + 0] = srgb(3.2404542 * x - 1.5371385 * y - 0.4985314 * z);
    out[i * 3 + 1] = srgb(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z);
    out[i * 3 + 2] = srgb(0.0556434 * x - 0.2040259 * y + 1.0572252 * z);
  }
  return out;
}

}

int main() {
  return check::run("seedvr2_color_fix", [] {
    gpu::Stream stream = gpu::Stream::create(false);
    constexpr int H = 48, W = 64, N = H * W;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.9f, 0.9f);
    std::vector<float> content(std::size_t(N) * 3), style(std::size_t(N) * 3);
    for (std::size_t i = 0; i < content.size(); ++i) {
      content[i] = dist(rng);
      style[i] = dist(rng) * 0.8f + 0.1f;
    }

    Arena dc, ds, dout, dws;
    dc.resize(content.size() * sizeof(float));
    ds.resize(style.size() * sizeof(float));
    dout.resize(content.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(dc.at(0), content.data(), content.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ds.at(0), style.data(), style.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    auto run_check = [&](ColorFixKind kind, const std::vector<double>& ref, double tol, const char* name) {
      const std::size_t wsb = color_fix::workspace_bytes(H, W, kind);
      if (wsb > 0) dws.resize(wsb);
      color_fix::apply(reinterpret_cast<const float*>(dc.at(0)), reinterpret_cast<const float*>(ds.at(0)),
                       reinterpret_cast<float*>(dout.at(0)), wsb > 0 ? dws.at(0) : nullptr, wsb, H, W, kind, stream);
      std::vector<float> got(content.size());
      CUDA_CHECK(cudaMemcpyAsync(got.data(), dout.at(0), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      double max_abs = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
      require(max_abs < tol, std::string(name) + " max_abs=" + std::to_string(max_abs));
    };

    run_check(ColorFixKind::wavelet, cpu_wavelet(content, style, H, W), 1e-4, "wavelet");
    run_check(ColorFixKind::adain, cpu_adain(content, style, N), 1e-4, "adain");
    run_check(ColorFixKind::lab, cpu_lab(content, style, H, W), 2e-3, "lab");
  });
}
