#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "common/gpu_support.h"
#include "common/embed_test.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/kernels/dit_embed.h"

namespace {

using check::rel_l2;
using check::require;
using embed_test::download_f64;
using embed_test::max_abs;
using embed_test::scalar;
using embed_test::upload;
using embed_test::values;
using tela::TensorView;
using test_gpu::DeviceBuf;
namespace embed = tela::embed;

constexpr std::uint64_t locked_hash = 0x450fe47d9cdd9a22ull;

struct Run {
  std::vector<unsigned char> raw;  // every output, for the hash
  int failures = 0;
};

void judge(Run& run, const char* name, const std::vector<double>& got, const TensorView& ref_view, const TensorView& oracle_view,
           bool is_exact) {
  const auto ref = values(ref_view), oracle = values(oracle_view);
  require(got.size() == oracle.size() && ref.size() == oracle.size(), std::string(name) + ": output size differs from the oracle's");
  std::size_t different = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) different += got[i] != ref[i];
  const double ours = rel_l2(got, oracle), theirs = rel_l2(ref, oracle);
  const bool is_ok = ours <= theirs && (!is_exact || different == 0);
  std::printf("%-10s rel L2 vs FP64: ours %.3e, reference %.3e; max abs: ours %.3e, reference %.3e; differs from the reference in %zu of %zu%s\n",
              name, ours, theirs, max_abs(got, oracle), max_abs(ref, oracle), different, ref.size(), is_ok ? "" : "  FAIL");
  run.failures += !is_ok;
}

void test_patchify(Run& run, const tela::Safetensors& cases) {
  for (int i = 0; i < 2; ++i) {
    const std::string name = "patchify" + std::to_string(i);
    const TensorView& in = cases.at(name + ".in");
    const int t = int(in.shape[1]), h = int(in.shape[2]), w = int(in.shape[3]);
    const auto latent = upload<float>(in);
    const DeviceBuf<float> rows(std::size_t(t) * (h / 2) * (w / 2) * 96);
    embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
    judge(run, name.c_str(), download_f64(rows, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_pack_audio(Run& run, const tela::Safetensors& cases) {
  for (int i = 0; i < 3; ++i) {
    const std::string name = "pack" + std::to_string(i);
    const TensorView& in = cases.at(name + ".in");
    const int a = int(in.shape[2]);
    const auto latent = upload<float>(in);
    const DeviceBuf<float> rows(std::size_t(2) * a * 32);
    embed::pack_audio(latent.ptr, a, scalar(cases.at(name + ".scale")), rows.ptr, nullptr);
    judge(run, name.c_str(), download_f64(rows, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_project(Run& run, const tela::Safetensors& cases) {
  for (int i = 0; i < 2; ++i) {
    const std::string name = "project" + std::to_string(i);
    const TensorView& rows_view = cases.at(name + ".rows");
    const int n = int(rows_view.shape[0]), k = int(rows_view.shape[1]);
    const auto rows = upload<float>(rows_view), bias = upload<float>(cases.at(name + ".b"));
    const auto w = upload<__nv_bfloat16>(cases.at(name + ".w"));
    const DeviceBuf<__nv_bfloat16> y(std::size_t(n) * 5376);
    embed::project(rows.ptr, n, k, w.ptr, bias.ptr, y.ptr, nullptr);
    judge(run, name.c_str(), download_f64(y, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), false);
  }
}

void test_curve(Run& run, const tela::Safetensors& cases) {
  const TensorView& t_view = cases.at("curve.t");
  const int n = int(t_view.shape[0]);
  const auto table = upload<float>(cases.at("curve.table")), t = upload<float>(t_view);
  const DeviceBuf<float> out(std::size_t(n) * 8);
  embed::sample_curve(table.ptr, t.ptr, n, out.ptr, nullptr);
  judge(run, "curve", download_f64(out, run.raw), cases.at("curve.ref"), cases.at("curve.oracle"), false);
}

void test_rope(Run& run, const tela::Safetensors& cases) {
  const TensorView& positions_view = cases.at("rope.positions");
  const int rows = int(positions_view.shape[0]);
  const auto positions = upload<double>(positions_view);
  const auto inv_freq = upload<float>(cases.at("rope.inv_freq"));
  const DeviceBuf<__nv_bfloat16> out(std::size_t(rows) * 48 * 4);
  embed::build_rope(positions.ptr, rows, inv_freq.ptr, out.ptr, nullptr);
  judge(run, "rope", download_f64(out, run.raw), cases.at("rope.ref"), cases.at("rope.oracle"), false);
}

void test_head(Run& run, const tela::Safetensors& cases) {
  const TensorView& x_view = cases.at("head.x");
  const int n = int(x_view.shape[0]);
  const auto x = upload<__nv_bfloat16>(x_view), norm_weight = upload<__nv_bfloat16>(cases.at("head.norm_weight")),
             w = upload<__nv_bfloat16>(cases.at("head.w"));
  const auto shift = upload<float>(cases.at("head.shift")), scale = upload<float>(cases.at("head.scale")),
             bias = upload<float>(cases.at("head.b"));
  const DeviceBuf<float> y(std::size_t(n) * 96);
  embed::run_head(x.ptr, n, norm_weight.ptr, scalar(cases.at("head.eps")), shift.ptr, scale.ptr, w.ptr, bias.ptr, 96, y.ptr, nullptr);
  judge(run, "head", download_f64(y, run.raw), cases.at("head.ref"), cases.at("head.oracle"), false);
}

void test_denoise(Run& run, const tela::Safetensors& cases) {
  const TensorView& x_view = cases.at("denoise.x");
  const int t = int(x_view.shape[1]), h = int(x_view.shape[2]), w = int(x_view.shape[3]);
  const auto rows = upload<float>(cases.at("denoise.rows")), x = upload<float>(x_view);
  const DeviceBuf<float> out(x.count);
  embed::denoise(rows.ptr, t, h, w, x.ptr, scalar(cases.at("denoise.sigma")), out.ptr, nullptr);
  judge(run, "denoise", download_f64(out, run.raw), cases.at("denoise.ref"), cases.at("denoise.oracle"), true);
}

void test_round_trip(const tela::Safetensors& cases) {
  const TensorView& in = cases.at("patchify1.in");
  const int t = int(in.shape[1]), h = int(in.shape[2]), w = int(in.shape[3]);
  const auto latent = upload<float>(in);
  DeviceBuf<float> rows(std::size_t(t) * (h / 2) * (w / 2) * 96), zero(latent.count), out(latent.count);
  zero.zero();
  embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
  embed::denoise(rows.ptr, t, h, w, zero.ptr, 1.f, out.ptr, nullptr);
  std::vector<unsigned char> unused;
  const auto got = download_f64(out, unused);
  const auto want = values(in);
  for (std::size_t i = 0; i < want.size(); ++i)
    require(got[i] == double(__bfloat162float(__float2bfloat16(float(want[i])))), "round trip differs from bf16(L) at element " + std::to_string(i));
}

std::uint64_t fnv1a(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const unsigned char b : bytes) hash = (hash ^ b) * 1099511628211ull;
  return hash;
}

void test_inpaint_embed() {
  constexpr int k_n = 37;
  constexpr int k_dim = 5376;
  constexpr int k_out = 96;
  std::vector<__nv_bfloat16> hx(std::size_t(k_n) * k_dim), hnw(k_dim), hw(std::size_t(k_out) * k_dim);
  std::vector<float> hbias(k_out), htbl(2 * 2 * k_dim);
  for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(std::sin(float(i) * 0.013f));
  for (int c = 0; c < k_dim; ++c) {
    hnw[c] = __float2bfloat16(1.f + 0.1f * std::cos(float(c) * 0.01f));
    htbl[c] = 0.05f * std::sin(float(c) * 0.02f);
    htbl[k_dim + c] = 0.15f * std::cos(float(c) * 0.03f);
    htbl[2 * k_dim + c] = -0.08f * std::cos(float(c) * 0.015f);
    htbl[3 * k_dim + c] = -0.12f * std::sin(float(c) * 0.025f);
  }
  for (std::size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.02f * std::sin(float(i) * 0.007f));
  for (int c = 0; c < k_out; ++c) hbias[c] = 0.01f * float(c - 48);
  std::vector<std::int32_t> hrt(k_n);
  for (int r = 0; r < k_n; ++r) hrt[r] = (r % 3 == 0) ? 1 : 0;

  DeviceBuf<__nv_bfloat16> dx(hx.size()), dnw(hnw.size()), dw(hw.size());
  DeviceBuf<float> dbias(hbias.size()), dtbl(htbl.size()), y0(std::size_t(k_n) * k_out), y1(std::size_t(k_n) * k_out),
      yr(std::size_t(k_n) * k_out);
  DeviceBuf<std::int32_t> drt(hrt.size());
  CUDA_CHECK(cudaMemcpy(dx.ptr, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dnw.ptr, hnw.data(), hnw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw.ptr, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbias.ptr, hbias.data(), hbias.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dtbl.ptr, htbl.data(), htbl.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(drt.ptr, hrt.data(), hrt.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr, dtbl.ptr + k_dim, dw.ptr, dbias.ptr, k_out, y0.ptr, nullptr);
  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr + 2 * k_dim, dtbl.ptr + 3 * k_dim, dw.ptr, dbias.ptr, k_out, y1.ptr, nullptr);
  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr, dtbl.ptr + k_dim, dw.ptr, dbias.ptr, k_out, yr.ptr, nullptr, drt.ptr);
  std::vector<unsigned char> unused;
  const auto g0 = download_f64(y0, unused), g1 = download_f64(y1, unused), gr = download_f64(yr, unused);
  for (int r = 0; r < k_n; ++r)
    for (int c = 0; c < k_out; ++c)
      require(gr[std::size_t(r) * k_out + c] == (hrt[r] ? g1[std::size_t(r) * k_out + c] : g0[std::size_t(r) * k_out + c]),
              "per-row head_adaln bit-identical to uniform row selection");

  constexpr int dt = 2, dh = 8, dw_sz = 8;
  constexpr std::size_t k_lat = std::size_t(24) * dt * dh * dw_sz;
  std::vector<float> hrows(k_lat), hlat(k_lat), hmask(k_lat);
  for (std::size_t i = 0; i < k_lat; ++i) {
    hrows[i] = std::sin(float(i) * 0.011f);
    hlat[i] = std::cos(float(i) * 0.017f);
    hmask[i] = (i % 3 == 0) ? 0.5f : ((i % 3 == 1) ? 0.f : 1.f);
  }
  DeviceBuf<float> drows(k_lat), dlat(k_lat), dmask(k_lat), dfull(k_lat), dhalf(k_lat), dzero(k_lat), dmasked(k_lat);
  CUDA_CHECK(cudaMemcpy(drows.ptr, hrows.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dlat.ptr, hlat.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dmask.ptr, hmask.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  constexpr float k_sig = 0.625f;
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig, dfull.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig * 0.5f, dhalf.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, 0.f, dzero.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig, dmasked.ptr, nullptr, dmask.ptr);
  const auto of = download_f64(dfull, unused), oh = download_f64(dhalf, unused), oz = download_f64(dzero, unused),
             om = download_f64(dmasked, unused);
  for (std::size_t i = 0; i < k_lat; ++i) {
    const double want = (i % 3 == 0) ? oh[i] : ((i % 3 == 1) ? oz[i] : of[i]);
    require(std::abs(om[i] - want) <= 1e-5, "feathered velocity scaling matches sigma*m");
  }

  constexpr int k_at = 9;
  constexpr std::size_t k_alat = std::size_t(32) * 2 * k_at;
  std::vector<float> harows(k_alat), halat(k_alat), hamask(k_alat);
  for (std::size_t i = 0; i < k_alat; ++i) {
    harows[i] = std::sin(float(i) * 0.019f);
    halat[i] = std::cos(float(i) * 0.013f);
    hamask[i] = (i % 3 == 0) ? 0.5f : ((i % 3 == 1) ? 0.f : 1.f);
  }
  DeviceBuf<float> darows(k_alat), dalat(k_alat), damask(k_alat), daout(k_alat);
  CUDA_CHECK(cudaMemcpy(darows.ptr, harows.data(), k_alat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dalat.ptr, halat.data(), k_alat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(damask.ptr, hamask.data(), k_alat * sizeof(float), cudaMemcpyHostToDevice));
  constexpr float k_sig_v = 0.625f, k_sig_a = 0.45f, k_a_scale = 2.0f;
  embed::denoise_audio(darows.ptr, k_at, dalat.ptr, k_sig_v, k_sig_a, k_a_scale, daout.ptr, nullptr, damask.ptr);
  const auto oam = download_f64(daout, unused);
  const auto rbf16 = [](float v) { return __bfloat162float(__float2bfloat16(v)); };
  const float carry = k_sig_a / k_sig_v;
  const float vel_scale = rbf16(1.f + (k_a_scale - 1.f) * k_sig_a);
  for (std::size_t i = 0; i < k_alat; ++i) {
    const int step = int(i % k_at), pair = int((i / k_at) % 2), c = int(i / (std::size_t(k_at) * 2));
    const std::size_t row = std::size_t(pair) * k_at + step;
    const float raw_out = -rbf16(harows[row * 32 + c]);
    const float masked_raw = raw_out * std::max(hamask[i], 0.f);
    const float x_real = rbf16(rbf16(halat[i]) * rbf16(carry));
    const float vel = (1.f - k_a_scale) * x_real + vel_scale * masked_raw;
    const double want = double(halat[i] - k_sig_v * vel);
    require(std::abs(oam[i] - want) <= 1e-5, "denoise_audio vel_mask scales raw_out before audio_scale unscaling");
  }
  std::printf("inpaint_embed (per-row head_adaln + feathered denoise + masked denoise_audio) ok\n");
}

void test_synthetic_oracles() {
  constexpr int t = 2, h = 6, w = 8;
  constexpr std::size_t lat_n = std::size_t(24) * t * h * w;
  std::vector<float> lat(lat_n);
  for (std::size_t i = 0; i < lat_n; ++i) lat[i] = 0.7f * std::sin(float(i) * 0.017f) + 0.3f * std::cos(float(i) * 0.005f);
  const DeviceBuf<float> d_lat(lat);
  const std::size_t rows_n = std::size_t(t) * (h / 2) * (w / 2);
  DeviceBuf<float> d_rows(rows_n * 96);
  embed::patchify(d_lat.ptr, t, h, w, d_rows.ptr, nullptr);
  std::vector<unsigned char> unused;
  const auto got_patch = download_f64(d_rows, unused);
  for (std::size_t i = 0; i < rows_n * 96; ++i) {
    const int col = int(i % 96);
    const std::size_t row = i / 96;
    const int c = col / 4, dy = (col / 2) % 2, dx = col % 2;
    const int px = int(row % (w / 2)), py = int((row / (w / 2)) % (h / 2)), fr = int(row / (std::size_t(w / 2) * (h / 2)));
    const double want = double(__bfloat162float(__float2bfloat16(lat[((std::size_t(c) * t + fr) * h + 2 * py + dy) * w + 2 * px + dx])));
    require(got_patch[i] == want, "synthetic patchify mismatch at " + std::to_string(i));
  }

  DeviceBuf<float> d_zero(lat_n), d_rt(lat_n);
  d_zero.zero();
  embed::denoise(d_rows.ptr, t, h, w, d_zero.ptr, 1.f, d_rt.ptr, nullptr);
  const auto got_rt = download_f64(d_rt, unused);
  for (std::size_t i = 0; i < lat_n; ++i)
    require(got_rt[i] == double(__bfloat162float(__float2bfloat16(lat[i]))), "synthetic round_trip mismatch");

  constexpr int a_len = 13;
  std::vector<float> audio_lat(std::size_t(32) * 2 * a_len);
  for (std::size_t i = 0; i < audio_lat.size(); ++i) audio_lat[i] = 0.5f * std::cos(float(i) * 0.023f);
  const float a_scale = 0.375f;
  const DeviceBuf<float> d_alat(audio_lat);
  DeviceBuf<float> d_apack(std::size_t(2) * a_len * 32);
  embed::pack_audio(d_alat.ptr, a_len, a_scale, d_apack.ptr, nullptr);
  const auto got_audio = download_f64(d_apack, unused);
  const float sc_bf = __bfloat162float(__float2bfloat16(a_scale));
  for (std::size_t i = 0; i < got_audio.size(); ++i) {
    const int c = int(i % 32), pair = int((i / 32) / a_len), step = int((i / 32) % a_len);
    const float v = __bfloat162float(__float2bfloat16(audio_lat[(std::size_t(c) * 2 + pair) * a_len + step]));
    const double want = double(__bfloat162float(__float2bfloat16(v * sc_bf)));
    require(got_audio[i] == want, "synthetic pack_audio mismatch at " + std::to_string(i));
  }

  constexpr int proj_n = 19, proj_k = 96, hidden = 5376;
  std::vector<float> pr_in(std::size_t(proj_n) * proj_k), pr_b(hidden);
  std::vector<__nv_bfloat16> pr_w(std::size_t(hidden) * proj_k);
  for (std::size_t i = 0; i < pr_in.size(); ++i) pr_in[i] = 0.25f * std::sin(float(i) * 0.031f);
  for (std::size_t i = 0; i < pr_w.size(); ++i) pr_w[i] = __float2bfloat16(0.05f * std::cos(float(i) * 0.007f));
  for (int c = 0; c < hidden; ++c) pr_b[c] = 0.02f * std::sin(float(c) * 0.011f);
  const DeviceBuf<float> d_prin(pr_in), d_prb(pr_b);
  const DeviceBuf<__nv_bfloat16> d_prw(pr_w);
  DeviceBuf<__nv_bfloat16> d_pry(std::size_t(proj_n) * hidden);
  embed::project(d_prin.ptr, proj_n, proj_k, d_prw.ptr, d_prb.ptr, d_pry.ptr, nullptr);
  const auto got_proj = download_f64(d_pry, unused);
  std::vector<double> ref_proj(std::size_t(proj_n) * hidden, 0.0);
  for (int r = 0; r < proj_n; ++r)
    for (int c = 0; c < hidden; ++c) {
      double acc = double(__bfloat162float(__float2bfloat16(pr_b[c])));
      for (int kk = 0; kk < proj_k; ++kk)
        acc += double(pr_in[std::size_t(r) * proj_k + kk]) * double(__bfloat162float(pr_w[std::size_t(c) * proj_k + kk]));
      ref_proj[std::size_t(r) * hidden + c] = acc;
    }
  const auto pp = test_gpu::compare_parity(got_proj.data(), ref_proj.data(), ref_proj.size());
  require(pp.rel_l2 < 5e-3 && pp.rms_ratio >= 0.99 && pp.rms_ratio <= 1.01,
          "synthetic project FP64 parity failed: rel_l2=" + std::to_string(pp.rel_l2));

  std::vector<float> c_t(34);
  for (std::size_t i = 0; i < 31; ++i) c_t[i] = -0.1f + 1.2f * float(i) / 30.f;
  c_t[31] = 0.f;
  c_t[32] = 1.f;
  c_t[33] = std::numeric_limits<float>::quiet_NaN();
  const DeviceBuf<float> d_ct(c_t);
  for (int rank : {1, 8, 12, 16, 24}) {
    const std::size_t r = static_cast<std::size_t>(rank);
    std::vector<float> c_tbl(std::size_t(1025) * r);
    for (std::size_t i = 0; i < c_tbl.size(); ++i)
      c_tbl[i] = std::sin(float(i) * 0.009f + float(rank) * 0.17f);
    const DeviceBuf<float> d_ctbl(c_tbl);
    DeviceBuf<float> d_cout(c_t.size() * r);
    embed::sample_curve(d_ctbl.ptr, d_ct.ptr, int(c_t.size()), d_cout.ptr, nullptr, rank);
    const auto got_curve = download_f64(d_cout, unused);
    std::vector<double> ref_curve(c_t.size() * r);
    for (std::size_t i = 0; i < ref_curve.size(); ++i) {
      const float tv = c_t[i / r];
      const double clamped = std::isnan(tv) ? 0.0 : std::clamp(double(tv), 0.0, 1.0);
      const double pos = clamped * 1024.0;
      const int lo = std::min(int(std::floor(pos)), 1023);
      const double wt = pos - double(lo);
      const double s = double(c_tbl[std::size_t(lo) * r + i % r]);
      const double e = double(c_tbl[std::size_t(lo + 1) * r + i % r]);
      ref_curve[i] = s + wt * (e - s);
    }
    for (double v : got_curve) require(std::isfinite(v), "sample_curve produced non-finite value");
    const auto pc = test_gpu::compare_parity(got_curve.data(), ref_curve.data(), ref_curve.size());
    require(pc.rel_l2 < 1e-6 && pc.max_abs < 1e-5,
            "synthetic sample_curve FP64 parity failed for rank=" + std::to_string(rank));
  }
  {
    const DeviceBuf<float> d_ctbl(std::vector<float>(1025 * 8, 0.f));
    DeviceBuf<float> d_cout(34 * 8);
    require(!check::error_of([&] { embed::sample_curve(d_ctbl.ptr, d_ct.ptr, 4, d_cout.ptr, nullptr, 0); }).empty(),
            "sample_curve curve_dim=0 must throw");
    require(!check::error_of([&] { embed::sample_curve(d_ctbl.ptr, d_ct.ptr, 4, d_cout.ptr, nullptr, -4); }).empty(),
            "sample_curve negative curve_dim must throw");
    require(!check::error_of([&] { embed::sample_curve(nullptr, d_ct.ptr, 4, d_cout.ptr, nullptr, 8); }).empty(),
            "sample_curve null table must throw");
  }

  constexpr int r_rows = 23;
  std::vector<double> r_pos(std::size_t(r_rows) * 3);
  std::vector<float> r_inv(16);
  for (int r = 0; r < r_rows; ++r) {
    r_pos[std::size_t(r) * 3 + 0] = double(r % 5);
    r_pos[std::size_t(r) * 3 + 1] = double((r * 3) % 11);
    r_pos[std::size_t(r) * 3 + 2] = double((r * 7) % 13);
  }
  for (int f = 0; f < 16; ++f) r_inv[f] = std::pow(10000.0f, -float(f) / 16.0f);
  const DeviceBuf<double> d_rpos(r_pos);
  const DeviceBuf<float> d_rinv(r_inv);
  DeviceBuf<__nv_bfloat16> d_rout(std::size_t(r_rows) * 48 * 4);
  embed::build_rope(d_rpos.ptr, r_rows, d_rinv.ptr, d_rout.ptr, nullptr);
  const auto got_rope = download_f64(d_rout, unused);
  std::vector<double> ref_rope(std::size_t(r_rows) * 48 * 4);
  for (std::size_t i = 0; i < std::size_t(r_rows) * 48; ++i) {
    const int pair = int(i % 48);
    const double ang = r_pos[(i / 48) * 3 + pair / 16] * double(r_inv[pair % 16]);
    const double cv = std::cos(ang), sv = std::sin(ang);
    ref_rope[i * 4 + 0] = cv;
    ref_rope[i * 4 + 1] = -sv;
    ref_rope[i * 4 + 2] = sv;
    ref_rope[i * 4 + 3] = cv;
  }
  const auto prp = test_gpu::compare_parity(got_rope.data(), ref_rope.data(), ref_rope.size());
  require(prp.rel_l2 < 5e-3 && prp.rms_ratio >= 0.99 && prp.rms_ratio <= 1.01,
          "synthetic build_rope FP64 parity failed: rel_l2=" + std::to_string(prp.rel_l2));
  std::printf("synthetic embed oracles ok (patchify, round_trip, pack_audio, project, curve, rope)\n");
}

}  // namespace

int main() {
  return test_gpu::run("kernels_embed", [] {
    test_synthetic_oracles();
    test_inpaint_embed();
    const std::filesystem::path root = check::data_root();
    const std::filesystem::path cases_path = root.empty() ? std::filesystem::path{} : (root / "p07/cases.safetensors");
    if (cases_path.empty() || !std::filesystem::exists(cases_path)) return;
    const tela::Safetensors cases(cases_path);
    Run run;
    test_patchify(run, cases);
    test_pack_audio(run, cases);
    test_project(run, cases);
    test_curve(run, cases);
    test_rope(run, cases);
    test_head(run, cases);
    test_denoise(run, cases);
    require(run.failures == 0, std::to_string(run.failures) + " outputs worse than the reference or not equal to it");
    test_round_trip(cases);
    const std::uint64_t hash = fnv1a(run.raw);
    std::printf("bit-lock hash 0x%016llx\n", static_cast<unsigned long long>(hash));
    require(hash == locked_hash, "outputs changed since the recorded build: hash differs from the locked one");
  });
}
