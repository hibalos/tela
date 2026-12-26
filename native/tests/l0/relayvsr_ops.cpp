#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/schedule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::relayvsr;

// On a ramp, bilinear returns the sampled coordinate, so align_corners=false fixes every output in closed
// form and this anchor shares no expression with the kernel: a wrong phase, factor or clamp moves it.
void check_lq_x4_against_definition() {
  const int f = 1, h_in = 4, w_in = 12, unshuffle = 16, cols = 3 * unshuffle * unshuffle;
  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, 4);
  std::vector<std::uint8_t> rgb(std::size_t(f) * h_in * w_in * 3);
  for (int y = 0; y < h_in; ++y)
    for (int x = 0; x < w_in; ++x)
      for (int c = 0; c < 3; ++c) rgb[(std::size_t(y) * w_in + x) * 3 + c] = static_cast<std::uint8_t>(x);

  Arena d_in, d_out;
  d_in.resize(rgb.size());
  const std::size_t rows = std::size_t(f) * h_lat * w_lat;
  d_out.resize(rows * std::size_t(cols) * 2);
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_in.at(0), rgb.data(), rgb.size(), cudaMemcpyHostToDevice, st.get()));
  ops::u8_to_lq(reinterpret_cast<const std::uint8_t*>(d_in.at(0)), reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), f,
                h_in, w_in, h_lat, w_lat, 4, st.get());
  std::vector<__nv_bfloat16> got(rows * std::size_t(cols));
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out.at(0), got.size() * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  for (int ly = 0; ly < h_lat; ++ly) {
    for (int lx = 0; lx < w_lat; ++lx) {
      for (int dy = 0; dy < unshuffle; ++dy) {
        for (int dx = 0; dx < unshuffle; ++dx) {
          const double x_src = std::clamp((double(lx * unshuffle + dx) + 0.5) / 4.0 - 0.5, 0.0, double(w_in - 1));
          const float ref = std::fma(float(x_src), 2.0f / 255.0f, -1.0f);
          const std::size_t r = std::size_t(ly) * w_lat + lx;
          const float g = __bfloat162float(got[r * std::size_t(cols) + (0 * unshuffle + dy) * unshuffle + dx]);
          require(std::fabs(g - ref) < 8e-3f, "lq x4 matches align_corners=false bilinear by definition");
        }
      }
    }
  }
  std::printf("  lq x4    ramp anchor: %d columns match clamp((X+0.5)/4-0.5) in closed form\n", w_lat * unshuffle);
}

void check_lq(int upscale) {
  const int f = 2, h_in = 13, w_in = 19;
  const int unshuffle = 4 * upscale, cols = 3 * unshuffle * unshuffle, stride = 16 / upscale;
  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, stride);
  const std::string tag = "lq x" + std::to_string(upscale);
  std::vector<std::uint8_t> rgb(std::size_t(f) * h_in * w_in * 3);
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 37 + 11) & 255);

  Arena d_in, d_out;
  d_in.resize(rgb.size());
  const std::size_t rows = std::size_t(f) * h_lat * w_lat;
  d_out.resize(rows * std::size_t(cols) * 2);
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_in.at(0), rgb.data(), rgb.size(), cudaMemcpyHostToDevice, st.get()));
  ops::u8_to_lq(reinterpret_cast<const std::uint8_t*>(d_in.at(0)), reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), f,
                h_in, w_in, h_lat, w_lat, upscale, st.get());
  std::vector<__nv_bfloat16> got(rows * std::size_t(cols));
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out.at(0), got.size() * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  const auto px = [&](int fi, int y, int x, int c) {
    const int sy = std::min(std::max(y, 0), h_in - 1), sx = std::min(std::max(x, 0), w_in - 1);
    return float(rgb[((std::size_t(fi) * h_in + sy) * w_in + sx) * 3 + c]);
  };
  for (int fi = 0; fi < f; ++fi) {
    for (int ly = 0; ly < h_lat; ++ly) {
      for (int lx = 0; lx < w_lat; ++lx) {
        const std::size_t r = (std::size_t(fi) * h_lat + ly) * w_lat + lx;
        for (int c = 0; c < 3; ++c) {
          for (int dy = 0; dy < unshuffle; ++dy) {
            for (int dx = 0; dx < unshuffle; ++dx) {
              float v;
              if (upscale == 2) {
                v = px(fi, std::min(ly * unshuffle + dy, h_in - 1), std::min(lx * unshuffle + dx, w_in - 1), c);
              } else {
                const double fy = (double(ly * unshuffle + dy) + 0.5) / 4.0 - 0.5;
                const double fx = (double(lx * unshuffle + dx) + 0.5) / 4.0 - 0.5;
                const int y0 = int(std::floor(fy)), x0 = int(std::floor(fx));
                const double wy = fy - y0, wx = fx - x0;
                const double top = px(fi, y0, x0, c) * (1.0 - wx) + px(fi, y0, x0 + 1, c) * wx;
                const double bot = px(fi, y0 + 1, x0, c) * (1.0 - wx) + px(fi, y0 + 1, x0 + 1, c) * wx;
                v = float(top * (1.0 - wy) + bot * wy);
              }
              const float ref = std::fma(v, 2.0f / 255.0f, -1.0f);
              const float g = __bfloat162float(got[r * std::size_t(cols) + (c * unshuffle + dy) * unshuffle + dx]);
              require(std::fabs(g - ref) < 8e-3f, tag + " parity");
            }
          }
        }
      }
    }
  }
  std::printf("  %-8s unshuffle %2d, grid %dx%d, %zu rows x %d cols: matches the host reference\n", tag.c_str(),
              unshuffle, h_lat, w_lat, rows, cols);
}

void test_unshuffle_and_patch_flow() {
  check_lq(2);
  check_lq(4);
  check_lq_x4_against_definition();
}

void test_full_rmsnorm_rope_and_kv_cache() {
  constexpr int rows = 6;
  constexpr int dim = 3072;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<__nv_bfloat16> x(rows * dim), w(dim);
  for (auto& v : x) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : w) v = __float2bfloat16_rn(0.5f + 0.2f * dist(rng));
  const auto rope = build_dit_rope_3d(1, 2, 3);

  Arena dx, dw, dr;
  dx.resize(x.size() * 2);
  dw.resize(w.size() * 2);
  dr.resize(rope.size() * sizeof(float2));
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(dx.at(0), x.data(), x.size() * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(dw.at(0), w.data(), w.size() * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(dr.at(0), rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice, st.get()));

  ops::full_rmsnorm_rope_hd128(reinterpret_cast<__nv_bfloat16*>(dx.at(0)),
                               reinterpret_cast<const __nv_bfloat16*>(dw.at(0)),
                               reinterpret_cast<const float2*>(dr.at(0)), rows, dim, 1e-6f, st.get());
  std::vector<__nv_bfloat16> got(rows * dim);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dx.at(0), got.size() * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int c = 0; c < dim; ++c) {
      const double v = __bfloat162float(x[std::size_t(r) * dim + c]);
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / double(dim) + 1e-6);
    for (int p = 0; p < dim / 2; ++p) {
      const double y0 = __bfloat162float(x[std::size_t(r) * dim + 2 * p]) * inv * __bfloat162float(w[2 * p]);
      const double y1 = __bfloat162float(x[std::size_t(r) * dim + 2 * p + 1]) * inv * __bfloat162float(w[2 * p + 1]);
      const float2 cs = rope[std::size_t(r) * 64 + (p & 63)];
      const double r0 = y0 * cs.x - y1 * cs.y;
      const double r1 = y0 * cs.y + y1 * cs.x;
      require(std::fabs(__bfloat162float(got[std::size_t(r) * dim + 2 * p]) - r0) < 2e-2, "full RMSNorm+RoPE r0");
      require(std::fabs(__bfloat162float(got[std::size_t(r) * dim + 2 * p + 1]) - r1) < 2e-2, "full RMSNorm+RoPE r1");
    }
  }

  Arena dk_src, dv_src, dk_c, dk_s, dv_c, dv_s, dk_deq, dv_deq;
  const int f = 2, hw = 4, heads = 4, hd = 128;
  const std::size_t n = std::size_t(f) * hw * heads * hd;
  std::vector<__nv_bfloat16> sk(n), sv(n);
  for (auto& v : sk) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : sv) v = __float2bfloat16_rn(dist(rng));
  dk_src.resize(n * 2);
  dv_src.resize(n * 2);
  dk_c.resize(n);
  dv_c.resize(n);
  dk_s.resize(std::size_t(f) * hw * heads * 2);
  dv_s.resize(std::size_t(f) * hw * heads * 2);
  dk_deq.resize(n * 2);
  dv_deq.resize(n * 2);
  CUDA_CHECK(cudaMemcpyAsync(dk_src.at(0), sk.data(), n * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(dv_src.at(0), sv.data(), n * 2, cudaMemcpyHostToDevice, st.get()));
  ops::kv_cache_quantize(reinterpret_cast<const __nv_bfloat16*>(dk_src.at(0)),
                         reinterpret_cast<const __nv_bfloat16*>(dv_src.at(0)),
                         reinterpret_cast<std::int8_t*>(dk_c.at(0)), reinterpret_cast<__nv_bfloat16*>(dk_s.at(0)),
                         reinterpret_cast<std::int8_t*>(dv_c.at(0)), reinterpret_cast<__nv_bfloat16*>(dv_s.at(0)), f, f,
                         0, hw, heads, hd, st.get());
  ops::kv_cache_dequantize(reinterpret_cast<const std::int8_t*>(dk_c.at(0)),
                           reinterpret_cast<const __nv_bfloat16*>(dk_s.at(0)),
                           reinterpret_cast<const std::int8_t*>(dv_c.at(0)),
                           reinterpret_cast<const __nv_bfloat16*>(dv_s.at(0)),
                           reinterpret_cast<__nv_bfloat16*>(dk_deq.at(0)),
                           reinterpret_cast<__nv_bfloat16*>(dv_deq.at(0)), f, hw, heads, hd, st.get());
  std::vector<__nv_bfloat16> rk(n), rv(n);
  CUDA_CHECK(cudaMemcpyAsync(rk.data(), dk_deq.at(0), n * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(rv.data(), dv_deq.at(0), n * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));
  for (std::size_t i = 0; i < n; ++i) {
    require(std::fabs(__bfloat162float(rk[i]) - __bfloat162float(sk[i])) < 0.04f, "kv cache K round-trip");
    require(std::fabs(__bfloat162float(rv[i]) - __bfloat162float(sv[i])) < 0.04f, "kv cache V round-trip");
  }
}

int host_taps(int p, int scale, double (&w)[4]) {
  constexpr double a = -0.75;
  const double src = (double(p) + 0.5) / double(scale) - 0.5;
  const double base = std::floor(src);
  const double t = src - base, u = 1.0 - t, t1 = t + 1.0;
  w[0] = ((a * t1 - 5.0 * a) * t1 + 8.0 * a) * t1 - 4.0 * a;
  w[1] = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
  w[2] = ((a + 2.0) * u - (a + 3.0)) * u * u + 1.0;
  w[3] = 1.0 - w[0] - w[1] - w[2];
  return int(base) - 1;
}

void check_bicubic(int upscale, int lat, int out_h, int out_w) {
  const int stride = 16 / upscale;
  const int h_lat = lat, w_lat = lat;
  const int h_lq = h_lat * stride, w_lq = w_lat * stride;
  const std::string tag = "bicubic x" + std::to_string(upscale) + " lat" + std::to_string(lat);
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  std::vector<__nv_bfloat16> lr(std::size_t(h_lq) * w_lq * 3);
  std::vector<__nv_bfloat16> res(std::size_t(h_lat) * w_lat * 768);
  for (auto& v : lr) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : res) v = __float2bfloat16_rn(0.1f * dist(rng));

  Arena d_lr, d_res, d_f32;
  d_lr.resize(lr.size() * 2);
  d_res.resize(res.size() * 2);
  d_f32.resize(std::size_t(3) * out_h * out_w * sizeof(float));
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_lr.at(0), lr.data(), lr.size() * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_res.at(0), res.data(), res.size() * 2, cudaMemcpyHostToDevice, st.get()));
  const float detail = 0.6f;
  ops::fused_residual_bicubic_f32(reinterpret_cast<const __nv_bfloat16*>(d_res.at(0)),
                                  reinterpret_cast<const __nv_bfloat16*>(d_lr.at(0)),
                                  reinterpret_cast<float*>(d_f32.at(0)), h_lat, w_lat, out_h, out_w, detail, upscale,
                                  st.get());
  std::vector<float> got(std::size_t(3) * out_h * out_w);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_f32.at(0), got.size() * sizeof(float), cudaMemcpyDeviceToHost, st.get()));

  Arena d_u8;
  d_u8.resize(std::size_t(out_h) * out_w * 3);
  ops::fused_residual_bicubic_u8(reinterpret_cast<const __nv_bfloat16*>(d_res.at(0)),
                                 reinterpret_cast<const __nv_bfloat16*>(d_lr.at(0)),
                                 reinterpret_cast<std::uint8_t*>(d_u8.at(0)), h_lat, w_lat, out_h, out_w, detail,
                                 upscale, st.get());
  std::vector<std::uint8_t> got_u8(std::size_t(out_h) * out_w * 3);
  CUDA_CHECK(cudaMemcpyAsync(got_u8.data(), d_u8.at(0), got_u8.size(), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  if (upscale == 2) {
    constexpr double w_even[4] = {-9.0 / 256.0, 67.0 / 256.0, 225.0 / 256.0, -27.0 / 256.0};
    constexpr double w_odd[4] = {-27.0 / 256.0, 225.0 / 256.0, 67.0 / 256.0, -9.0 / 256.0};
    double w[4];
    require(host_taps(4, 2, w) == 0, "x2 even tap origin");
    for (int i = 0; i < 4; ++i) require(w[i] == w_even[i], "x2 even weights unchanged");
    require(host_taps(5, 2, w) == 1, "x2 odd tap origin");
    for (int i = 0; i < 4; ++i) require(w[i] == w_odd[i], "x2 odd weights unchanged");
  }

  for (int y = 0; y < out_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      double wy[4], wx[4];
      const int ky0 = host_taps(y, upscale, wy), kx0 = host_taps(x, upscale, wx);
      for (int c = 0; c < 3; ++c) {
        double acc = 0.0;
        for (int i = 0; i < 4; ++i) {
          const int sy = std::clamp(ky0 + i, 0, h_lq - 1);
          for (int j = 0; j < 4; ++j) {
            const int sx = std::clamp(kx0 + j, 0, w_lq - 1);
            acc += wy[i] * wx[j] * double(__bfloat162float(lr[(std::size_t(sy) * w_lq + sx) * 3 + c]));
          }
        }
        const int ly = y >> 4, lx = x >> 4, sub = ((y & 15) << 4) | (x & 15);
        acc += double(detail) * double(__bfloat162float(res[(std::size_t(ly) * w_lat + lx) * 768 + c * 256 + sub]));
        const float g = got[(std::size_t(c) * out_h + y) * out_w + x];
        require(std::fabs(double(g) - acc) < 1e-5, tag + " + residual FP32 parity");
        const double u = std::clamp((acc + 1.0) * 0.5, 0.0, 1.0) * 255.0 + 0.5;
        const int want = int(u);
        const int have = int(got_u8[(std::size_t(y) * out_w + x) * 3 + c]);
        require(std::abs(have - want) <= 1, tag + " + residual u8 parity (shared-memory tile)");
      }
    }
  }
  std::printf("  %-16s lr %dx%d -> out %dx%d: matches the host reference\n", tag.c_str(), h_lq, w_lq, out_h, out_w);
}

void test_bicubic_and_conv2d_3ch() {
  check_bicubic(2, 2, 26, 30);
  check_bicubic(4, 2, 26, 30);
  check_bicubic(4, 6, 96, 96);
}

}

int main() {
  return check::run("relayvsr_ops", [] {
    test_unshuffle_and_patch_flow();
    test_full_rmsnorm_rope_and_kv_cache();
    test_bicubic_and_conv2d_3ch();
  });
}
