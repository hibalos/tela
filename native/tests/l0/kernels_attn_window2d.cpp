#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/attn/window2d.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

using check::require;
using namespace tela;

bool g_fast = false;

std::vector<__nv_bfloat16> rand_bf16(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<__nv_bfloat16> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
  return out;
}

std::vector<float> window2d_ref_f64(const std::vector<__nv_bfloat16>& q, const std::vector<std::vector<__nv_bfloat16>>& ks,
                                    const std::vector<std::vector<__nv_bfloat16>>& vs,
                                    const std::vector<std::pair<int, int>>& wins, int t_q, int h, int w, int q_heads,
                                    int kv_heads, int d, bool clamp, int temporal_window, int past_frames) {
  const int gqa = q_heads / kv_heads;
  const double scale = 1.0 / std::sqrt(double(d));
  std::vector<float> out(std::size_t(t_q) * h * w * q_heads * d, 0.0f);
  const bool explicit_planes = (temporal_window <= 0);
  const int tk = int(ks.size());

  for (int t = 0; t < t_q; ++t) {
    const int last = t + past_frames;
    const int p0 = explicit_planes ? 0 : std::max(0, last - temporal_window + 1);
    const int p1 = explicit_planes ? tk : (last + 1);
    for (int qy = 0; qy < h; ++qy) {
      for (int qx = 0; qx < w; ++qx) {
        for (int qh = 0; qh < q_heads; ++qh) {
          const int kvh = qh / gqa;
          const __nv_bfloat16* qp = q.data() + (((std::size_t(t) * h + qy) * w + qx) * q_heads + qh) * d;
          std::vector<double> scores;
          std::vector<const __nv_bfloat16*> v_ptrs;
          for (int p = p0; p < p1; ++p) {
            const int rwh = wins[static_cast<std::size_t>(p)].first;
            const int rww = wins[static_cast<std::size_t>(p)].second;
            const int wh = clamp ? std::min(rwh, h) : rwh;
            const int ww = clamp ? std::min(rww, w) : rww;
            const int hy = wh / 2, hx = ww / 2;
            const int y0 = clamp ? std::clamp(qy - hy, 0, h - wh) : std::max(0, qy - hy);
            const int y1 = clamp ? (y0 + wh) : std::min(h, qy - hy + wh);
            const int x0 = clamp ? std::clamp(qx - hx, 0, w - ww) : std::max(0, qx - hx);
            const int x1 = clamp ? (x0 + ww) : std::min(w, qx - hx + ww);
            for (int ky = y0; ky < y1; ++ky) {
              for (int kx = x0; kx < x1; ++kx) {
                const std::size_t off = ((std::size_t(ky) * w + kx) * kv_heads + kvh) * d;
                const __nv_bfloat16* kp = ks[static_cast<std::size_t>(p)].data() + off;
                const __nv_bfloat16* vp = vs[static_cast<std::size_t>(p)].data() + off;
                double dot = 0.0;
                for (int c = 0; c < d; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
                scores.push_back(dot * scale);
                v_ptrs.push_back(vp);
              }
            }
          }
          double mx = -1e300;
          for (double s : scores) mx = std::max(mx, s);
          double denom = 0.0;
          std::vector<double> probs(scores.size());
          for (std::size_t i = 0; i < scores.size(); ++i) {
            probs[i] = std::exp(scores[i] - mx);
            denom += probs[i];
          }
          float* dst = out.data() + (((std::size_t(t) * h + qy) * w + qx) * q_heads + qh) * d;
          for (int c = 0; c < d; ++c) {
            double acc = 0.0;
            for (std::size_t i = 0; i < v_ptrs.size(); ++i) acc += probs[i] * double(__bfloat162float(v_ptrs[i][c]));
            dst[c] = float(acc / denom);
          }
        }
      }
    }
  }
  return out;
}

void check_parity(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref, const char* tag) {
  require(got.size() == ref.size(), std::string(tag) + ": size mismatch");
  double max_abs = 0.0;
  double dot = 0.0, ng = 0.0, nr = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = double(__bfloat162float(got[i]));
    const double r = double(ref[i]);
    require(std::isfinite(g), std::string(tag) + ": non-finite output");
    max_abs = std::max(max_abs, std::fabs(g - r));
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
  require(max_abs < 2e-2 && cos_sim > 0.9999,
          std::string(tag) + ": parity failed max_abs=" + std::to_string(max_abs) +
              " cos_sim=" + std::to_string(cos_sim));
}

void run_dit_case(int t_q, int past, int h, int w, int heads, int wh, int ww, int tw, std::uint32_t seed,
                  const char* tag) {
  constexpr int D = 128;
  const std::size_t q_n = std::size_t(t_q) * h * w * heads * D;
  const std::size_t kv_plane = std::size_t(h) * w * heads * D;
  const auto q_h = rand_bf16(q_n, seed);
  std::vector<std::vector<__nv_bfloat16>> ks, vs;
  std::vector<std::pair<int, int>> wins;
  for (int p = 0; p < past + t_q; ++p) {
    ks.push_back(rand_bf16(kv_plane, seed + 100 + p));
    vs.push_back(rand_bf16(kv_plane, seed + 200 + p));
    wins.push_back({wh, ww});
  }
  std::vector<__nv_bfloat16> kp_flat, vp_flat, kc_flat, vc_flat;
  for (int p = 0; p < past; ++p) {
    kp_flat.insert(kp_flat.end(), ks[static_cast<std::size_t>(p)].begin(), ks[static_cast<std::size_t>(p)].end());
    vp_flat.insert(vp_flat.end(), vs[static_cast<std::size_t>(p)].begin(), vs[static_cast<std::size_t>(p)].end());
  }
  for (int p = 0; p < t_q; ++p) {
    kc_flat.insert(kc_flat.end(), ks[static_cast<std::size_t>(past + p)].begin(),
                   ks[static_cast<std::size_t>(past + p)].end());
    vc_flat.insert(vc_flat.end(), vs[static_cast<std::size_t>(past + p)].begin(),
                   vs[static_cast<std::size_t>(past + p)].end());
  }

  Arena aq, ak, av, akp, avp, ao;
  aq.resize(q_n * 2);
  ak.resize(kc_flat.size() * 2);
  av.resize(vc_flat.size() * 2);
  ao.resize(q_n * 2);
  if (past > 0) {
    akp.resize(kp_flat.size() * 2);
    avp.resize(vp_flat.size() * 2);
  }
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(aq.at(0), q_h.data(), q_n * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(ak.at(0), kc_flat.data(), kc_flat.size() * 2, cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(av.at(0), vc_flat.data(), vc_flat.size() * 2, cudaMemcpyHostToDevice, st.get()));
  if (past > 0) {
    CUDA_CHECK(cudaMemcpyAsync(akp.at(0), kp_flat.data(), kp_flat.size() * 2, cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(avp.at(0), vp_flat.data(), vp_flat.size() * 2, cudaMemcpyHostToDevice, st.get()));
  }

  attn::window2d::Args wa{};
  wa.q = reinterpret_cast<const __nv_bfloat16*>(aq.at(0));
  wa.out = reinterpret_cast<__nv_bfloat16*>(ao.at(0));
  wa.t_q = t_q;
  wa.height = h;
  wa.width = w;
  wa.q_heads = heads;
  wa.kv_heads = heads;
  wa.head_dim = D;
  wa.clamp = true;
  wa.k_past = (past > 0) ? reinterpret_cast<const __nv_bfloat16*>(akp.at(0)) : nullptr;
  wa.v_past = (past > 0) ? reinterpret_cast<const __nv_bfloat16*>(avp.at(0)) : nullptr;
  wa.past_frames = past;
  wa.k = reinterpret_cast<const __nv_bfloat16*>(ak.at(0));
  wa.v = reinterpret_cast<const __nv_bfloat16*>(av.at(0));
  wa.win_h = wh;
  wa.win_w = ww;
  wa.temporal_window = tw;
  attn::window2d::attend(wa, st.get());

  std::vector<__nv_bfloat16> got(q_n);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), ao.at(0), q_n * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  const auto ref = window2d_ref_f64(q_h, ks, vs, wins, t_q, h, w, heads, heads, D, true, tw, past);
  check_parity(got, ref, tag);
}

void run_flash_case(int h, int w, int q_heads, int kv_heads, const std::vector<std::pair<int, int>>& wins,
                    std::uint32_t seed, const char* tag) {
  constexpr int D = 64;
  const std::size_t q_n = std::size_t(h) * w * q_heads * D;
  const std::size_t kv_n = std::size_t(h) * w * kv_heads * D;
  const auto q_h = rand_bf16(q_n, seed);
  std::vector<std::vector<__nv_bfloat16>> ks, vs;
  std::vector<Arena> aks(wins.size()), avs(wins.size());
  Arena aq, ao;
  aq.resize(q_n * 2);
  ao.resize(q_n * 2);
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(aq.at(0), q_h.data(), q_n * 2, cudaMemcpyHostToDevice, st.get()));

  attn::window2d::Args wa{};
  wa.q = reinterpret_cast<const __nv_bfloat16*>(aq.at(0));
  wa.out = reinterpret_cast<__nv_bfloat16*>(ao.at(0));
  wa.t_q = 1;
  wa.height = h;
  wa.width = w;
  wa.q_heads = q_heads;
  wa.kv_heads = kv_heads;
  wa.head_dim = D;
  wa.clamp = false;
  wa.num_planes = int(wins.size());
  for (std::size_t p = 0; p < wins.size(); ++p) {
    ks.push_back(rand_bf16(kv_n, seed + 300 + static_cast<std::uint32_t>(p)));
    vs.push_back(rand_bf16(kv_n, seed + 400 + static_cast<std::uint32_t>(p)));
    aks[p].resize(kv_n * 2);
    avs[p].resize(kv_n * 2);
    CUDA_CHECK(cudaMemcpyAsync(aks[p].at(0), ks[p].data(), kv_n * 2, cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(avs[p].at(0), vs[p].data(), kv_n * 2, cudaMemcpyHostToDevice, st.get()));
    wa.planes[p] = {reinterpret_cast<const __nv_bfloat16*>(aks[p].at(0)),
                    reinterpret_cast<const __nv_bfloat16*>(avs[p].at(0)), wins[p].first, wins[p].second};
  }
  attn::window2d::attend(wa, st.get());
  std::vector<__nv_bfloat16> got(q_n);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), ao.at(0), q_n * 2, cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  const auto ref = window2d_ref_f64(q_h, ks, vs, wins, 1, h, w, q_heads, kv_heads, D, false, 0, 0);
  check_parity(got, ref, tag);
}

void test_dit_clamped_causal() {
  run_dit_case(2, 0, 9, 11, 2, 22, 40, 4, 11, "dit_small_clamp_gt_grid");
  run_dit_case(2, 2, 13, 15, 2, 6, 8, 4, 22, "dit_past_causal_interior_and_border");
  if (!g_fast) {
    run_dit_case(3, 1, 25, 43, 2, 22, 40, 4, 33, "dit_22x40_mixed_border");
  }
}

void test_flash_unclamped_gqa() {
  run_flash_case(10, 12, 8, 2, {{48, 48}}, 44, "flash_gqa4_1plane_small");
  run_flash_case(15, 19, 8, 2, {{12, 12}, {12, 12}, {7, 9}, {7, 9}}, 55, "flash_gqa4_4plane_mixed");
  run_flash_case(13, 11, 2, 2, {{8, 8}, {5, 7}}, 66, "flash_mha_1to1_unclamped");
  run_flash_case(11, 13, 4, 2, {{9, 9}}, 77, "flash_gqa2_unclamped");
  if (!g_fast) {
    run_flash_case(28, 30, 8, 2, {{48, 48}, {48, 48}, {24, 24}, {24, 24}}, 88, "flash_gqa4_4plane_48_24");
  }
}

}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--fast") g_fast = true;
  }
  return check::run("kernels_attn_window2d", [] {
    test_dit_clamped_causal();
    test_flash_unclamped_gqa();
  });
}
