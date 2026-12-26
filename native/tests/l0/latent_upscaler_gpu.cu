#include "common/bf16_support.h"
#include "common/latent_upscaler_oracle.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/norm/norm.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "models/h3/kernels/latent_upscaler_kernels.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/video_vae_config.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
using namespace tela;

struct Metrics {
  double max_abs = 0.0;
  double cos_sim = 1.0;
  double psnr = 100.0;
};

Metrics compare_f64(const std::vector<float>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "size mismatch");
  double max_abs = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0, mse = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = double(got[i]);
    const double b = ref[i];
    max_abs = std::max(max_abs, std::abs(a - b));
    dot += a * b;
    n1 += a * a;
    n2 += b * b;
    mse += (a - b) * (a - b);
    peak = std::max(peak, std::abs(b));
  }
  mse /= std::max<std::size_t>(1, got.size());
  const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
  const double psnr = (mse > 0.0 && peak > 0.0) ? (20.0 * std::log10(peak / std::sqrt(mse))) : 100.0;
  return {max_abs, cos_sim, psnr};
}

using check::TempDir;

void test_conv3d_symmetric_tail_pad(cudaStream_t stream) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  struct Shape { int t, c_in, c_out; bool fused_res; };
  const Shape cases[] = {
      {1, 32, 32, true},
      {2, 32, 24, false},
      {5, 32, 32, true},
      {17, 512, 24, false},
      {5, 512, 512, true},
  };
  for (const Shape& cs : cases) {
    const int h = 4, w = 4;
    std::vector<__nv_bfloat16> x_bf16(std::size_t(cs.t) * h * w * cs.c_in);
    std::vector<double> x_f64(x_bf16.size());
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
      x_bf16[i] = __float2bfloat16_rn(dist(rng));
      x_f64[i] = double(__bfloat162float(x_bf16[i]));
    }
    const std::size_t w_elems = std::size_t(cs.c_out) * cs.c_in * 27;
    std::vector<__nv_bfloat16> w_raw_bf16(w_elems);
    std::vector<double> w_f64(w_elems);
    const float w_scale = 0.08f / std::sqrt(float(cs.c_in) / 32.0f);
    for (std::size_t i = 0; i < w_elems; ++i) {
      w_raw_bf16[i] = __float2bfloat16_rn(dist(rng) * w_scale);
      w_f64[i] = double(__bfloat162float(w_raw_bf16[i]));
    }
    std::vector<float> b_f32(static_cast<std::size_t>(cs.c_out), 0.0f);
    std::vector<double> b_f64(static_cast<std::size_t>(cs.c_out), 0.0);
    for (int i = 0; i < cs.c_out; ++i) {
      b_f32[std::size_t(i)] = dist(rng) * 0.2f;
      b_f64[std::size_t(i)] = double(b_f32[std::size_t(i)]);
    }
    std::vector<__nv_bfloat16> res_bf16;
    std::vector<double> res_f64;
    if (cs.fused_res) {
      res_bf16.resize(std::size_t(cs.t) * h * w * cs.c_out);
      res_f64.resize(res_bf16.size());
      for (std::size_t i = 0; i < res_bf16.size(); ++i) {
        res_bf16[i] = __float2bfloat16_rn(dist(rng));
        res_f64[i] = double(__bfloat162float(res_bf16[i]));
      }
    }

    const std::vector<double> ref = test_oracle::conv3d_ndhwc_f64(
        x_f64, w_f64, b_f64, cs.fused_res ? &res_f64 : nullptr, cs.t, cs.t, h, w, cs.c_in, cs.c_out, 1, 1);

    Arena arena;
    const std::size_t out_elems = std::size_t(cs.t) * h * w * cs.c_out;
    arena.resize(x_bf16.size() * 2 + w_elems * 4 + out_elems * 2 + cs.c_out * 4 + 4096);
    Bump bm = Bump::over(arena.at(0), arena.capacity());
    auto* d_x = bm.alloc<__nv_bfloat16>(x_bf16.size(), 256);
    auto* d_w_raw = bm.alloc<__nv_bfloat16>(w_elems, 256);
    auto* d_w = bm.alloc<__nv_bfloat16>(w_elems, 256);
    auto* d_b = bm.alloc<float>(std::size_t(cs.c_out), 256);
    auto* d_out = bm.alloc<__nv_bfloat16>(out_elems, 256);

    CUDA_CHECK(cudaMemcpyAsync(d_x, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w_raw, w_raw_bf16.data(), w_elems * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b, b_f32.data(), b_f32.size() * 4, cudaMemcpyHostToDevice, stream));
    if (cs.fused_res)
      CUDA_CHECK(cudaMemcpyAsync(d_out, res_bf16.data(), out_elems * 2, cudaMemcpyHostToDevice, stream));

    model::latent_upscaler::transpose_conv3d_weight_to_bf16(d_w_raw, Dtype::bf16, d_w, cs.c_out, cs.c_in, cs.c_in, 3,
                                                            stream);
    conv::Conv3dParams cp{};
    cp.x = d_x;
    cp.weight = d_w;
    cp.bias = d_b;
    cp.residual = cs.fused_res ? d_out : nullptr;
    cp.out = d_out;
    cp.frames = cs.t;
    cp.frames_in = cs.t;
    cp.h_in = h;
    cp.w_in = w;
    cp.h_out = h;
    cp.w_out = w;
    cp.c_in = cs.c_in;
    cp.c_out = cs.c_out;
    cp.kt = 3;
    cp.stride = 1;
    cp.pad_top = 1;
    cp.pad_left = 1;
    cp.pad_t = 1;
    cp.pad_t_back = 1;
    conv::conv3d_bf16(cp, stream);

    std::vector<__nv_bfloat16> got_bf16(out_elems);
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), d_out, out_elems * 2, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    std::vector<float> got_f32(out_elems);
    for (std::size_t i = 0; i < out_elems; ++i) got_f32[i] = __bfloat162float(got_bf16[i]);
    const Metrics m = compare_f64(got_f32, ref);
    require(m.max_abs <= 2e-2 && m.cos_sim >= 0.9999, "conv3d_bf16 symmetric tail pad parity");
  }
}

void test_gn_wide_dynamic_range_chan_fp64(cudaStream_t stream) {
  constexpr int k_hw = 1200000;
  constexpr int k_c = 512;
  constexpr int k_g = 32;
  constexpr float k_eps = 1e-5f;

  std::vector<__nv_bfloat16> x_bf16(std::size_t(k_hw) * k_c);
  std::vector<double> mean_ref(k_g, 0.0), m2_ref(k_g, 0.0);
  const int cpg = k_c / k_g;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(10.0f, 0.05f);
  std::vector<__nv_bfloat16> row_tpl(k_c * 64);
  for (auto& v : row_tpl) v = __float2bfloat16_rn(nd(rng));
  for (int p = 0; p < k_hw; ++p) {
    const __nv_bfloat16* src = row_tpl.data() + std::size_t(p & 63) * k_c;
    std::memcpy(x_bf16.data() + std::size_t(p) * k_c, src, std::size_t(k_c) * 2);
  }
  const int repeats = k_hw / 64;
  const int rem = k_hw % 64;
  for (int g = 0; g < k_g; ++g) {
    double sum = 0.0;
    std::uint64_t cnt = 0;
    for (int r = 0; r < 64; ++r) {
      const std::uint64_t mult = std::uint64_t(repeats + (r < rem ? 1 : 0));
      for (int k = 0; k < cpg; ++k) {
        sum += double(__bfloat162float(row_tpl[std::size_t(r) * k_c + g * cpg + k])) * double(mult);
        cnt += mult;
      }
    }
    const double mu = sum / double(cnt);
    double m2 = 0.0;
    for (int r = 0; r < 64; ++r) {
      const std::uint64_t mult = std::uint64_t(repeats + (r < rem ? 1 : 0));
      for (int k = 0; k < cpg; ++k) {
        const double d = double(__bfloat162float(row_tpl[std::size_t(r) * k_c + g * cpg + k])) - mu;
        m2 += d * d * double(mult);
      }
    }
    mean_ref[std::size_t(g)] = mu;
    m2_ref[std::size_t(g)] = 1.0 / std::sqrt(m2 / double(cnt) + double(k_eps));
  }

  Arena arena;
  const std::size_t ws_bytes = norm::group_norm_stats_workspace_bytes(1, k_hw, k_g);
  arena.resize(x_bf16.size() * 2 + ws_bytes + k_g * sizeof(float2) + 4096);
  Bump bm = Bump::over(arena.at(0), arena.capacity());
  auto* d_x = bm.alloc<__nv_bfloat16>(x_bf16.size(), 256);
  auto* d_stats = bm.alloc<float2>(k_g, 256);
  void* d_ws = bm.alloc<std::byte>(ws_bytes, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_x, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
  norm::group_norm_stats_bf16(d_x, d_stats, d_ws, 1, k_hw, k_c, k_g, k_eps, stream);

  std::vector<float2> got_stats(k_g);
  CUDA_CHECK(cudaMemcpyAsync(got_stats.data(), d_stats, k_g * sizeof(float2), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (int g = 0; g < k_g; ++g) {
    require(std::abs(double(got_stats[std::size_t(g)].x) - mean_ref[std::size_t(g)]) < 1e-4, "wide-range GN mean");
    require(std::abs(double(got_stats[std::size_t(g)].y) - m2_ref[std::size_t(g)]) < 1e-2, "wide-range GN inv_std");
  }

  constexpr int k_c_scalar = 96;
  constexpr int k_hw_scalar = 4096;
  std::vector<__nv_bfloat16> xs(std::size_t(k_hw_scalar) * k_c_scalar);
  std::vector<double> xs_f64(xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i) {
    xs[i] = __float2bfloat16_rn(nd(rng));
    xs_f64[i] = double(__bfloat162float(xs[i]));
  }
  const std::vector<double> ref_s = test_oracle::group_norm_clip_f64(xs_f64, {}, {}, k_hw_scalar, k_c_scalar, k_g, k_eps, true);
  Arena sa;
  const std::size_t sws = norm::group_norm_workspace_bytes(1, k_hw_scalar, k_g);
  sa.resize(xs.size() * 4 + sws + 4096);
  Bump sbm = Bump::over(sa.at(0), sa.capacity());
  auto* d_xs = sbm.alloc<__nv_bfloat16>(xs.size(), 256);
  auto* d_os = sbm.alloc<__nv_bfloat16>(xs.size(), 256);
  void* d_sws = sbm.alloc<std::byte>(sws, 256);
  CUDA_CHECK(cudaMemcpyAsync(d_xs, xs.data(), xs.size() * 2, cudaMemcpyHostToDevice, stream));
  norm::group_norm_bf16(d_xs, nullptr, nullptr, d_os, d_sws, 1, k_hw_scalar, k_c_scalar, k_g, k_eps, true, stream);
  std::vector<__nv_bfloat16> os_h(xs.size());
  CUDA_CHECK(cudaMemcpyAsync(os_h.data(), d_os, xs.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  std::vector<float> os_f32(xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i) os_f32[i] = __bfloat162float(os_h[i]);
  const Metrics ms = compare_f64(os_f32, ref_s);
  require(ms.max_abs <= 2e-2 && ms.cos_sim >= 0.9999, "scalar GN wide-range parity");
}

void test_five_leaves_and_non_monotonic_resize(cudaStream_t stream) {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const std::pair<std::pair<int, int>, std::pair<int, int>> resize_cases[] = {
      {{48, 84}, {90, 160}},
      {{84, 48}, {64, 96}},
  };
  for (const auto& [in_sz, out_sz] : resize_cases) {
    const int t = 3, h1 = in_sz.first, w1 = in_sz.second, h2 = out_sz.first, w2 = out_sz.second, c = 64;
    std::vector<__nv_bfloat16> src(std::size_t(t) * h1 * w1 * c);
    std::vector<double> src_f64(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      src[i] = __float2bfloat16_rn(dist(rng));
      src_f64[i] = double(__bfloat162float(src[i]));
    }
    const auto ref = test_oracle::resize_bilinear_f64(src_f64, t, h1, w1, h2, w2, c);
    const std::size_t max_elems = std::size_t(t) * std::max(h1 * w1, h2 * w2) * c;
    Arena arena;
    arena.resize(max_elems * 4 + 4096);
    Bump bm = Bump::over(arena.at(0), arena.capacity());
    auto* d_a = bm.alloc<__nv_bfloat16>(max_elems, 256);
    auto* d_b = bm.alloc<__nv_bfloat16>(max_elems, 256);
    CUDA_CHECK(cudaMemcpyAsync(d_a, src.data(), src.size() * 2, cudaMemcpyHostToDevice, stream));
    model::latent_upscaler::resize_bilinear_ndhwc_bf16(d_a, d_b, t, h1, w1, h2, w2, c, stream);
    std::vector<__nv_bfloat16> dst(std::size_t(t) * h2 * w2 * c);
    CUDA_CHECK(cudaMemcpyAsync(dst.data(), d_b, dst.size() * 2, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::vector<float> dst_f32(dst.size());
    for (std::size_t i = 0; i < dst.size(); ++i) dst_f32[i] = __bfloat162float(dst[i]);
    const Metrics m = compare_f64(dst_f32, ref);
    require(m.max_abs <= 1e-2 && m.cos_sim >= 0.9999, "resize_bilinear parity (monotonic + non-monotonic)");
  }

  constexpr int k_t = 7, k_h = 4, k_w = 4, k_ci = 24, k_cpad = 32;
  std::vector<float> z_in(std::size_t(k_ci) * k_t * k_h * k_w);
  for (float& v : z_in) v = dist(rng);
  Arena ra;
  ra.resize(z_in.size() * 8 + std::size_t(k_t) * k_h * k_w * k_cpad * 4 + 4096);
  Bump rbm = Bump::over(ra.at(0), ra.capacity());
  auto* d_z = rbm.alloc<float>(z_in.size(), 256);
  auto* d_mean = rbm.alloc<float>(k_ci, 256);
  auto* d_std = rbm.alloc<float>(k_ci, 256);
  auto* d_ndhwc = rbm.alloc<__nv_bfloat16>(std::size_t(k_t) * k_h * k_w * k_cpad, 256);
  CUDA_CHECK(cudaMemcpyAsync(d_z, z_in.data(), z_in.size() * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_mean, vae::k_default_latents_mean.data(), k_ci * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_std, vae::k_default_latents_std.data(), k_ci * 4, cudaMemcpyHostToDevice, stream));
  model::latent_upscaler::renorm_video_to_ndhwc_bf16(d_z, d_mean, d_std, d_ndhwc, k_t, k_h, k_w, k_ci, k_cpad, stream);
  std::vector<__nv_bfloat16> nd_h(std::size_t(k_t) * k_h * k_w * k_cpad);
  CUDA_CHECK(cudaMemcpyAsync(nd_h.data(), d_ndhwc, nd_h.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (int p = 0; p < k_t * k_h * k_w; ++p)
    for (int c = k_ci; c < k_cpad; ++c)
      require(__bfloat162float(nd_h[std::size_t(p) * k_cpad + c]) == 0.0f, "renorm pad channels == 0");

  constexpr int k_tc = 64, k_kt = 5;
  std::vector<__nv_bfloat16> tc_x(std::size_t(k_t) * k_h * k_w * k_tc);
  std::vector<double> tc_x64(tc_x.size());
  for (std::size_t i = 0; i < tc_x.size(); ++i) {
    tc_x[i] = __float2bfloat16_rn(dist(rng));
    tc_x64[i] = double(__bfloat162float(tc_x[i]));
  }
  std::vector<float> tc_w(k_tc * k_kt), tc_b(k_tc);
  for (float& v : tc_w) v = dist(rng) * 0.3f;
  for (float& v : tc_b) v = dist(rng) * 0.2f;
  const auto tc_ref = test_oracle::temporal_dwconv_f64(tc_x64, {tc_w.begin(), tc_w.end()}, {tc_b.begin(), tc_b.end()},
                                                       k_t, k_h * k_w, k_tc, k_kt);
  Arena ta;
  ta.resize(tc_x.size() * 4 + (tc_w.size() + tc_b.size()) * 4 + 4096);
  Bump tbm = Bump::over(ta.at(0), ta.capacity());
  auto* d_tx = tbm.alloc<__nv_bfloat16>(tc_x.size(), 256);
  auto* d_ty = tbm.alloc<__nv_bfloat16>(tc_x.size(), 256);
  auto* d_tw = tbm.alloc<float>(tc_w.size(), 256);
  auto* d_tb = tbm.alloc<float>(tc_b.size(), 256);
  CUDA_CHECK(cudaMemcpyAsync(d_tx, tc_x.data(), tc_x.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tw, tc_w.data(), tc_w.size() * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tb, tc_b.data(), tc_b.size() * 4, cudaMemcpyHostToDevice, stream));
  model::latent_upscaler::temporal_dwconv_ndhwc_bf16(d_tx, d_tw, d_tb, d_ty, k_t, k_t, 0, k_h * k_w, k_tc, k_kt, stream);
  std::vector<__nv_bfloat16> tc_y(tc_x.size());
  CUDA_CHECK(cudaMemcpyAsync(tc_y.data(), d_ty, tc_y.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  std::vector<float> tc_yf32(tc_y.size());
  for (std::size_t i = 0; i < tc_y.size(); ++i) tc_yf32[i] = __bfloat162float(tc_y[i]);
  const Metrics mtc = compare_f64(tc_yf32, tc_ref);
  require(mtc.max_abs <= 1e-2 && mtc.cos_sim >= 0.9999, "temporal_dwconv parity");
}

void write_mini_upscaler_ckpt(const fs::path& path, Dtype dt, std::uint32_t seed, int c = 64, int emb = 16, int kt = 5,
                              bool with_spatial_residual = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::uniform_real_distribution<float> pw_bias_dist(-3.0f, 3.0f);
  std::vector<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;

  auto add_vals = [&](std::string name, std::vector<std::int64_t> shape, float scale, bool is_pw_bias = false,
                      bool is_norm_w = false) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t esz = (dt == Dtype::f32) ? 4u : 2u;
    backing.emplace_back(elems * esz);
    std::byte* dst = backing.back().data();
    for (std::size_t i = 0; i < elems; ++i) {
      const float v = is_norm_w ? (1.0f + dist(rng) * 0.1f) : (is_pw_bias ? pw_bias_dist(rng) : dist(rng) * scale);
      if (dt == Dtype::f32) {
        std::memcpy(dst + i * 4, &v, 4);
      } else if (dt == Dtype::f16) {
        const __half h = __float2half_rn(v);
        std::memcpy(dst + i * 2, &h, 2);
      } else {
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        std::memcpy(dst + i * 2, &b, 2);
      }
    }
    tensors.emplace_back(std::move(name), TensorView{dt, std::move(shape), dst, elems * esz});
  };

  constexpr int k_ci = model::latent_channels;
  add_vals("conv_in.weight", {c, k_ci, 3, 3, 3}, 0.2f);
  add_vals("conv_in.bias", {c}, 0.1f);
  add_vals("embed.0.weight", {emb, 1}, 0.4f);
  add_vals("embed.0.bias", {emb}, 0.1f);
  add_vals("embed.2.weight", {emb, emb}, 0.25f);
  add_vals("embed.2.bias", {emb}, 0.1f);
  add_vals("norm_out.weight", {c}, 1.0f, false, true);
  add_vals("norm_out.bias", {c}, 0.1f);
  add_vals("conv_out.weight", {k_ci, c, 3, 3, 3}, 0.15f);
  add_vals("conv_out.bias", {k_ci}, 0.1f);

  for (const char* stage : {"in_blocks", "out_blocks"}) {
    for (int idx : {0, 2}) {
      const std::string p = std::string(stage) + "." + std::to_string(idx) + ".";
      add_vals(p + "in_layers.0.weight", {c}, 1.0f, false, true);
      add_vals(p + "in_layers.0.bias", {c}, 0.1f);
      add_vals(p + "in_layers.2.weight", {c, c, 3, 3, 3}, 0.08f);
      add_vals(p + "in_layers.2.bias", {c}, 0.1f);
      add_vals(p + "emb_layers.1.weight", {c * 2, emb}, 0.15f);
      add_vals(p + "emb_layers.1.bias", {c * 2}, 0.1f);
      add_vals(p + "out_norm.weight", {c}, 1.0f, false, true);
      add_vals(p + "out_norm.bias", {c}, 0.1f);
      add_vals(p + "out_layers.2.weight", {c, c, 3, 3, 3}, 0.08f);
      add_vals(p + "out_layers.2.bias", {c}, 0.1f);
    }
    const std::string p1 = std::string(stage) + ".1.";
    add_vals(p1 + "norm.weight", {c}, 1.0f, false, true);
    add_vals(p1 + "norm.bias", {c}, 0.1f);
    add_vals(p1 + "dwconv.weight", {c, 1, kt, 1, 1}, 0.3f);
    add_vals(p1 + "dwconv.bias", {c}, 0.1f);
    add_vals(p1 + "pwconv.weight", {c, c, 1, 1, 1}, 0.12f);
    add_vals(p1 + "pwconv.bias", {c}, 1.0f, true);
  }
  if (with_spatial_residual) {
    add_vals("spatial_residual.depthwise.weight", {c, 1, 1, 3, 3}, 0.25f);
    add_vals("spatial_residual.depthwise.bias", {c}, 0.1f);
    add_vals("spatial_residual.pointwise.weight", {c, c, 1, 1, 1}, 0.12f);
    add_vals("spatial_residual.pointwise.bias", {c}, 0.2f);
  }
  write_safetensors(path, tensors);
}

void test_e2e_mini_upscaler_and_streaming_exactness(cudaStream_t stream) {
  TempDir td("mini");
  constexpr int k_t = 5, k_h1 = 4, k_w1 = 6, k_h2 = 8, k_w2 = 10, k_c = 64, k_emb = 16, k_kt = 5;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> zdist(-1.5f, 1.5f);
  std::vector<float> z_in(std::size_t(model::latent_channels) * k_t * k_h1 * k_w1);
  for (float& v : z_in) v = zdist(rng);

  for (Dtype dt : {Dtype::bf16, Dtype::f16, Dtype::f32}) {
    const fs::path ckpt = td.dir / (std::string("mini_") + dtype_name(dt) + ".safetensors");
    write_mini_upscaler_ckpt(ckpt, dt, 100u + std::uint32_t(dt), k_c, k_emb, k_kt);
    const Safetensors st(ckpt);
    const auto ref = test_oracle::mini_upscaler_forward_f64(st, z_in, k_t, k_h1, k_w1, k_h2, k_w2, k_c, k_emb, k_kt);

    model::UpscaleExecOpts res_s16{};
    res_s16.force_resident = true;
    res_s16.force_slab = 16;
    const auto out_res16 =
        model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, res_s16, stream);
    const Metrics m = compare_f64(out_res16, ref);
    require(m.psnr >= 46.0 && m.cos_sim >= 0.9999,
            std::string("mini upscaler oracle parity failed for ") + dtype_name(dt));

    model::UpscaleExecOpts str_s16{};
    str_s16.force_resident = false;
    str_s16.force_slab = 16;
    str_s16.force_host_tier = os::HostTier::disk;
    const auto out_str16 =
        model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, str_s16, stream);
    require(out_res16 == out_str16,
            std::string("resident SLAB=16 vs streamed disk SLAB=16 must be 0 ULP identical for ") + dtype_name(dt));

    model::UpscaleExecOpts res_s1{};
    res_s1.force_resident = true;
    res_s1.force_slab = 1;
    const auto out_res1 =
        model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, res_s1, stream);

    model::UpscaleExecOpts str_s1{};
    str_s1.force_resident = false;
    str_s1.force_slab = 1;
    str_s1.force_host_tier = os::HostTier::disk;
    const auto out_str1 =
        model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, str_s1, stream);
    require(out_res1 == out_str1,
            std::string("resident SLAB=1 vs streamed disk SLAB=1 must be 0 ULP identical for ") + dtype_name(dt));

    const Metrics m1 = compare_f64(out_str1, ref);
    require(m1.psnr >= 46.0 && m1.cos_sim >= 0.9999,
            std::string("SLAB=1 oracle parity failed for ") + dtype_name(dt));
    std::vector<double> res16_f64(out_res16.begin(), out_res16.end());
    const Metrics m_slab = compare_f64(out_str1, res16_f64);
    require(m_slab.psnr >= 50.0 && m_slab.cos_sim >= 0.99995,
            std::string("SLAB=1 vs SLAB=16 drift exceeded cuBLASLt BF16 rounding for ") + dtype_name(dt));
  }
}

void test_ring_cancel_raii_unwind(cudaStream_t stream) {
  TempDir td("cancel");
  const fs::path ckpt = td.dir / "mini_cancel.safetensors";
  write_mini_upscaler_ckpt(ckpt, Dtype::bf16, 303u, 64, 16, 5);
  constexpr int k_t = 5, k_h1 = 4, k_w1 = 4, k_h2 = 8, k_w2 = 8;
  std::vector<float> z_in(std::size_t(model::latent_channels) * k_t * k_h1 * k_w1, 0.25f);

  for (int iter = 0; iter < 5; ++iter) {
    std::atomic<bool> cancel{false};
    std::atomic<bool> threw{false};
    std::thread killer([&] {
      std::this_thread::yield();
      cancel.store(true, std::memory_order_release);
    });
    try {
      model::UpscaleExecOpts opts{};
      opts.force_resident = false;
      opts.force_slab = 1;
      opts.force_host_tier = os::HostTier::disk;
      opts.cancel_flag = &cancel;
      (void)model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, opts, stream);
    } catch (const std::runtime_error&) {
      threw.store(true, std::memory_order_release);
    }
    killer.join();
    (void)threw.load(std::memory_order_acquire);
  }
  std::atomic<bool> immediate_cancel{true};
  bool caught = false;
  try {
    model::UpscaleExecOpts opts{};
    opts.force_resident = false;
    opts.cancel_flag = &immediate_cancel;
    (void)model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, opts, stream);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "immediate cancel throws cleanly");
}

void test_locked_latent_audio_mask_roundtrip(cudaStream_t stream) {
  constexpr std::size_t k_vfloats = 1024;
  constexpr std::size_t k_afloats = 32 * 2 * 16;
  constexpr std::size_t k_total = k_vfloats + k_afloats;
  constexpr float k_alpha = 4.0f;

  std::mt19937 rng(555);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> clean_v(k_vfloats), clean_a_vae(k_afloats), clean_a_scaled(k_afloats);
  std::vector<float> noise_all(k_total), x_all(k_total), mask_all(k_total, 1.0f);
  for (float& v : clean_v) v = dist(rng);
  for (std::size_t i = 0; i < k_afloats; ++i) {
    clean_a_vae[i] = dist(rng);
    clean_a_scaled[i] = clean_a_vae[i] * k_alpha;
  }
  for (float& v : noise_all) v = dist(rng);
  for (float& v : x_all) v = dist(rng);
  std::fill(mask_all.begin() + k_vfloats, mask_all.end(), 0.0f);

  std::vector<float> clean_all = clean_v;
  clean_all.insert(clean_all.end(), clean_a_scaled.begin(), clean_a_scaled.end());

  Arena arena;
  arena.resize(k_total * 6 * sizeof(float) + 4096);
  Bump bm = Bump::over(arena.at(0), arena.capacity());
  auto* d_x = bm.alloc<float>(k_total, 256);
  auto* d_noise = bm.alloc<float>(k_total, 256);
  auto* d_clean = bm.alloc<float>(k_total, 256);
  auto* d_mask = bm.alloc<float>(k_total, 256);
  auto* d_xin = bm.alloc<float>(k_total, 256);
  auto* d_den = bm.alloc<float>(k_total, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_x, x_all.data(), k_total * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_noise, noise_all.data(), k_total * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_clean, clean_all.data(), k_total * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_mask, mask_all.data(), k_total * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_den, noise_all.data(), k_total * 4, cudaMemcpyHostToDevice, stream));

  model::steps::mask_input(d_x, d_noise, d_clean, d_mask, d_xin, k_vfloats, k_total, 0.999f, 1.0f, stream);
  model::steps::mask_output(d_clean, d_mask, d_den, k_total, stream);

  std::vector<float> out_den(k_total);
  CUDA_CHECK(cudaMemcpyAsync(out_den.data(), d_den, k_total * 4, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (std::size_t i = 0; i < k_afloats; ++i) {
    const float unscaled = out_den[k_vfloats + i] / k_alpha;
    require(std::abs(unscaled - clean_a_vae[i]) < 1e-5f, "locked_latent audio round-trip");
  }
}

void test_spatial_residual_kernel_and_e2e(cudaStream_t stream) {
  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  for (int c : {64, 12}) {
    constexpr int k_t = 3, k_h = 5, k_w = 7;
    const std::size_t elems = std::size_t(k_t) * k_h * k_w * c;
    std::vector<__nv_bfloat16> x_bf16(elems);
    std::vector<double> x_f64(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      x_bf16[i] = __float2bfloat16_rn(dist(rng));
      x_f64[i] = double(__bfloat162float(x_bf16[i]));
    }
    std::vector<float> w_f32(std::size_t(c) * 9);
    std::vector<float> b_f32(static_cast<std::size_t>(c));
    for (float& v : w_f32) v = dist(rng);
    for (float& v : b_f32) v = dist(rng) * 0.5f;
    const std::vector<double> ref = test_oracle::spatial_dwconv3x3_silu_f64(
        x_f64, std::vector<double>(w_f32.begin(), w_f32.end()), std::vector<double>(b_f32.begin(), b_f32.end()), k_t,
        k_h, k_w, c);

    Arena arena;
    arena.resize(elems * 4 + w_f32.size() * 4 + b_f32.size() * 4 + 4096);
    Bump bm = Bump::over(arena.at(0), arena.capacity());
    auto* d_x = bm.alloc<__nv_bfloat16>(elems, 256);
    auto* d_w = bm.alloc<float>(w_f32.size(), 256);
    auto* d_b = bm.alloc<float>(b_f32.size(), 256);
    auto* d_y = bm.alloc<__nv_bfloat16>(elems, 256);
    CUDA_CHECK(cudaMemcpyAsync(d_x, x_bf16.data(), elems * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, w_f32.data(), w_f32.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b, b_f32.data(), b_f32.size() * 4, cudaMemcpyHostToDevice, stream));
    model::latent_upscaler::spatial_dwconv3x3_silu_ndhwc_bf16(d_x, d_w, d_b, d_y, k_t, k_h, k_w, c, stream);
    std::vector<__nv_bfloat16> got_bf16(elems);
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), d_y, elems * 2, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::vector<float> got_f32(elems);
    for (std::size_t i = 0; i < elems; ++i) got_f32[i] = __bfloat162float(got_bf16[i]);
    const Metrics m = compare_f64(got_f32, ref);
    require(m.max_abs <= 1e-2 && m.cos_sim >= 0.9999, "spatial_dwconv3x3_silu parity");
  }

  TempDir td("mini_sr");
  constexpr int k_t = 5, k_h1 = 4, k_w1 = 6, k_h2 = 8, k_w2 = 12, k_c = 64, k_emb = 16, k_kt = 5;
  std::uniform_real_distribution<float> zdist(-1.2f, 1.2f);
  std::vector<float> z_in(std::size_t(model::latent_channels) * k_t * k_h1 * k_w1);
  for (float& v : z_in) v = zdist(rng);

  const fs::path ckpt = td.dir / "mini_sr_f32.safetensors";
  write_mini_upscaler_ckpt(ckpt, Dtype::f32, 426u, k_c, k_emb, k_kt, true);
  const Safetensors st(ckpt);
  const auto ref = test_oracle::mini_upscaler_forward_f64(st, z_in, k_t, k_h1, k_w1, k_h2, k_w2, k_c, k_emb, k_kt);

  model::UpscaleExecOpts res_opts{};
  res_opts.force_resident = true;
  res_opts.force_slab = 16;
  const auto out_res = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, res_opts, stream);
  const Metrics m = compare_f64(out_res, ref);
  require(m.psnr >= 46.0 && m.cos_sim >= 0.9999, "mini upscaler with spatial_residual oracle parity");

  model::UpscaleExecOpts str_opts{};
  str_opts.force_resident = false;
  str_opts.force_slab = 16;
  str_opts.force_host_tier = os::HostTier::disk;
  const auto out_str = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, str_opts, stream);
  require(out_res == out_str, "spatial_residual resident vs streamed disk must be 0 ULP identical");
}

}

int main() {
  gpu::Stream stream = gpu::Stream::create(true);
  test_conv3d_symmetric_tail_pad(stream);
  test_gn_wide_dynamic_range_chan_fp64(stream);
  test_five_leaves_and_non_monotonic_resize(stream);
  test_e2e_mini_upscaler_and_streaming_exactness(stream);
  test_ring_cancel_raii_unwind(stream);
  test_locked_latent_audio_mask_roundtrip(stream);
  test_spatial_residual_kernel_and_e2e(stream);
  return 0;
}
