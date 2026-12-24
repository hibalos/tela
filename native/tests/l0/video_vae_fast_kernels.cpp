#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/h3/kernels/video_vae_fast_kernels.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae_config.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

float bf16_to_f(const __nv_bfloat16 v) { return __bfloat162float(v); }
__nv_bfloat16 f_to_bf16(float v) { return __float2bfloat16_rn(v); }

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, float scale = 1.0f) {
  std::vector<__nv_bfloat16> out(n);
  for (auto& v : out) v = f_to_bf16(static_cast<float>((rng.uniform() * 2.0 - 1.0) * scale));
  return out;
}

void test_rope_and_embed(Rng& rng, cudaStream_t stream) {
  constexpr int T = 7, H = 2, W = 3, block = 5, win = 4, s = 2, st = 2, S = 5;
  constexpr int hw = H * W;
  const std::vector<int> starts = {0, 5 * hw + S, 7 * hw + 2 * S};
  const int total = starts.back();
  const DeviceBuf<int> starts_d(starts);
  DeviceBuf<float2> rope_d(sz(total, vae::k_dec_rope_pairs));
  vae::launch_fast_build_rope(T, H, W, block, win, s, st, S, starts_d.ptr, 2, rope_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto rope = rope_d.download(stream);
  constexpr double two_pi = 6.2831853071795864769;
  for (int b = 0; b < 2; ++b) {
    const int r0 = starts[sz(b)], r1 = starts[sz(b + 1)], n_tok = (r1 - r0) - S;
    for (int local = 0; local < r1 - r0; ++local) {
      const int row = r0 + local;
      if (local >= n_tok) {
        for (int j = 0; j < vae::k_dec_rope_pairs; ++j) {
          const float2 v = rope[sz(row, vae::k_dec_rope_pairs) + sz(j)];
          require(v.x == 1.0f && v.y == 0.0f, "fast_build_rope global token identity");
        }
      } else {
        const int t = b * block + (local / hw);
        const int rem = local % hw, y = rem / W, x = rem % W;
        const double coords[3] = {
            2.0 * ((double((t + st) % block) + 0.5) / double(block)) - 1.0,
            2.0 * ((double((y + s) % win) + 0.5) / double(win)) - 1.0,
            2.0 * ((double((x + s) % win) + 0.5) / double(win)) - 1.0,
        };
        for (int k = 0; k < 8; ++k) {
          const double inv_f = std::pow(double(vae::k_dec_rope_theta), -double(k) * 0.125);
          for (int a = 0; a < 3; ++a) {
            const float2 v = rope[sz(row, vae::k_dec_rope_pairs) + sz(a * 8 + k)];
            require(std::abs(double(v.x) - std::cos(two_pi * coords[a] * inv_f)) < 1e-5 &&
                        std::abs(double(v.y) - std::sin(two_pi * coords[a] * inv_f)) < 1e-5,
                    "fast_build_rope trig mismatch");
          }
        }
      }
    }
  }

  constexpr int C = vae::k_latent_channels, D = vae::k_dec_dim;
  std::vector<float> z_h(sz(C * T, hw)), mean_h(C), std_h(C), pq_w(sz(C, C)), pq_b(C), emb_w(sz(C, D)), emb_b(D);
  for (float& v : z_h) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : mean_h) v = static_cast<float>(rng.uniform() - 0.5);
  for (float& v : std_h) v = static_cast<float>(0.5 + rng.uniform());
  for (float& v : pq_w) v = static_cast<float>((rng.uniform() - 0.5) * 0.2);
  for (float& v : pq_b) v = static_cast<float>((rng.uniform() - 0.5) * 0.1);
  for (float& v : emb_w) v = static_cast<float>((rng.uniform() - 0.5) * 0.2);
  for (float& v : emb_b) v = static_cast<float>((rng.uniform() - 0.5) * 0.1);
  const auto reg_h = rand_bf16(rng, sz(S - 1, D), 0.5f);

  const DeviceBuf<float> z_d(z_h), mean_d(mean_h), std_d(std_h), pqw_d(pq_w), pqb_d(pq_b), ew_d(emb_w), eb_d(emb_b);
  const DeviceBuf<__nv_bfloat16> reg_d(reg_h);
  constexpr int t0 = 5, n_t = 2, rows = n_t * hw + S;
  DeviceBuf<__nv_bfloat16> x_d(sz(rows, D));
  vae::launch_fast_embed_block(z_d.ptr, T, t0, n_t, H, W, mean_d.ptr, std_d.ptr, pqw_d.ptr, pqb_d.ptr, ew_d.ptr,
                               eb_d.ptr, reg_d.ptr, S, x_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto x_h = x_d.download(stream);
  for (int r = 0; r < rows; ++r) {
    if (r < n_t * hw) {
      const int lt = r / hw, p = r % hw, t = t0 + lt;
      float tok[C];
      for (int co = 0; co < C; ++co) {
        float acc = pq_b[sz(co)];
        for (int ci = 0; ci < C; ++ci) {
          const float zd = z_h[(sz(ci) * T + t) * hw + p] * std_h[sz(ci)] + mean_h[sz(ci)];
          acc += zd * pq_w[sz(co, C) + sz(ci)];
        }
        tok[co] = bf16_to_f(f_to_bf16(acc));
      }
      for (int d = 0; d < D; ++d) {
        float acc = emb_b[sz(d)];
        for (int c = 0; c < C; ++c) acc += tok[c] * emb_w[sz(c, D) + sz(d)];
        require(std::abs(bf16_to_f(x_h[sz(r, D) + sz(d)]) - bf16_to_f(f_to_bf16(acc))) <= 2e-2f,
                "fast_embed_block token mismatch");
      }
    } else if (r < n_t * hw + S - 1) {
      for (int d = 0; d < D; ++d)
        require(bf16_to_f(x_h[sz(r, D) + sz(d)]) == bf16_to_f(reg_h[sz(r - n_t * hw, D) + sz(d)]),
                "fast_embed_block reg mismatch");
    } else {
      for (int d = 0; d < D; ++d) require(bf16_to_f(x_h[sz(r, D) + sz(d)]) == 0.0f, "fast_embed_block zero tok");
    }
  }
}

void test_gather_scatter_prefix_and_quant(Rng& rng, cudaStream_t stream) {
  constexpr int R = 6, cols = 32, cnt = 4;
  const auto src_h = rand_bf16(rng, sz(R, cols));
  const std::vector<int> idx_h = {4, 1, 5, 0};
  const DeviceBuf<__nv_bfloat16> src_d(src_h);
  const DeviceBuf<int> idx_d(idx_h);
  DeviceBuf<__nv_bfloat16> g_d(sz(cnt, cols)), s_d(sz(R, cols));
  CUDA_CHECK(cudaMemsetAsync(s_d.ptr, 0, sz(R, cols) * sizeof(__nv_bfloat16), stream));
  vae::launch_fast_gather_rows(src_d.ptr, idx_d.ptr, cnt, cols, g_d.ptr, stream);
  vae::launch_fast_scatter_rows(g_d.ptr, idx_d.ptr, cnt, cols, s_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto g_h = g_d.download(stream);
  const auto s_h = s_d.download(stream);
  for (int i = 0; i < cnt; ++i) {
    for (int c = 0; c < cols; ++c) {
      const float expected = bf16_to_f(src_h[sz(idx_h[sz(i)], cols) + sz(c)]);
      require(bf16_to_f(g_h[sz(i, cols) + sz(c)]) == expected, "gather mismatch");
      require(bf16_to_f(s_h[sz(idx_h[sz(i)], cols) + sz(c)]) == expected, "scatter mismatch");
    }
  }

  constexpr int heads = 4, hd = 16, prefix_rows = 3;
  const auto qkv_h = rand_bf16(rng, sz(R, heads * 3 * hd));
  const std::vector<int> gidx = {5, 2, 0};
  const DeviceBuf<__nv_bfloat16> qkv_d(qkv_h);
  const DeviceBuf<int> gidx_d(gidx);
  DeviceBuf<__nv_bfloat16> pref_d(sz(2 * heads * prefix_rows, hd));
  vae::launch_fast_pack_prefix_kv(qkv_d.ptr, gidx_d.ptr, prefix_rows, heads, hd, pref_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto pref_h = pref_d.download(stream);
  for (int kv = 0; kv < 2; ++kv)
    for (int h = 0; h < heads; ++h)
      for (int p = 0; p < prefix_rows; ++p)
        for (int d = 0; d < hd; ++d) {
          const std::size_t dst = ((sz(kv) * heads + h) * prefix_rows + p) * hd + d;
          const std::size_t src = (sz(gidx[sz(p)]) * heads * 3 + sz(h) * 3 + (1 + kv)) * hd + d;
          require(bf16_to_f(pref_h[dst]) == bf16_to_f(qkv_h[src]), "pack_prefix_kv mismatch");
        }

  constexpr int qrows = 4;
  const auto xq_h = rand_bf16(rng, sz(qrows, vae::k_dec_dim));
  std::vector<float> nw_h(vae::k_dec_dim, 1.0f);
  const DeviceBuf<__nv_bfloat16> xq_d(xq_h);
  const DeviceBuf<float> nw_d(nw_h);
  DeviceBuf<std::int8_t> codes_d(sz(qrows, vae::k_dec_dim));
  DeviceBuf<float> scales_d(qrows);
  vae::launch_fast_rms_norm_quant_int8(qrows, xq_d.ptr, nw_d.ptr, codes_d.ptr, scales_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto scales_h = scales_d.download(stream);
  for (float sc : scales_h) require(std::isfinite(sc) && sc > 0.0f, "rms_norm_quant_int8 finite scale");
}

void test_anchor_and_tap(Rng& rng, cudaStream_t stream) {
  constexpr int T = 3, hw = 4, heads = 4, hd = 8, dim = 32, ch = 8;
  const auto kk_h = rand_bf16(rng, sz(T * hw, heads * hd));
  std::vector<float> q_h(sz(heads, hd));
  for (float& v : q_h) v = static_cast<float>(rng.uniform() - 0.5);
  const auto e_h = rand_bf16(rng, sz(T * hw, dim));
  const DeviceBuf<__nv_bfloat16> kk_d(kk_h), e_d(e_h);
  const DeviceBuf<float> q_d(q_h);
  DeviceBuf<float> logits_d(sz(T * hw, heads)), s1_d(sz(hw, dim)), s2_d(sz(hw, dim)), pool_d(sz(hw, dim));
  DeviceBuf<__nv_bfloat16> feat_d(sz(hw, 3 * dim));

  vae::launch_anchor_logits(kk_d.ptr, q_d.ptr, T, hw, heads, hd, logits_d.ptr, stream);
  vae::launch_anchor_softmax_t(logits_d.ptr, T, hw, heads, stream);
  vae::launch_anchor_accum(e_d.ptr, logits_d.ptr, T, hw, dim, heads, true, s1_d.ptr, s2_d.ptr, pool_d.ptr, stream);
  vae::launch_anchor_finalize_feat(s1_d.ptr, s2_d.ptr, pool_d.ptr, T, hw, dim, feat_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto w_h = logits_d.download(stream);
  for (int p = 0; p < hw * heads; ++p) {
    float sum = 0.0f;
    for (int t = 0; t < T; ++t) sum += w_h[sz(t) * hw * heads + p];
    require(std::abs(sum - 1.0f) < 1e-4f, "anchor softmax sum");
  }
  const auto feat_h = feat_d.download(stream);
  for (int p = 0; p < hw; ++p) {
    for (int d = 0; d < dim; ++d) {
      const int h = d / (dim / heads);
      double a1 = 0.0, a2 = 0.0, ap = 0.0;
      for (int t = 0; t < T; ++t) {
        const double ev = bf16_to_f(e_h[(sz(t) * hw + p) * dim + d]);
        const double wv = w_h[(sz(t) * hw + p) * heads + h];
        a1 += ev;
        a2 += ev * ev;
        ap += wv * ev;
      }
      const double mean = a1 / T;
      const double rms = std::sqrt(std::max(a2 / T - mean * mean, 0.0) + 1e-6);
      const std::size_t base = sz(p) * (3 * dim);
      require(std::abs(bf16_to_f(feat_h[base + d]) - mean) < 2e-2, "anchor mean");
      require(std::abs(bf16_to_f(feat_h[base + dim + d]) - rms) < 2e-2, "anchor rms");
      require(std::abs(bf16_to_f(feat_h[base + 2 * dim + d]) - ap) < 2e-2, "anchor pool");
    }
  }

  const auto anc_h = rand_bf16(rng, sz(hw, ch));
  auto gate_h = rand_bf16(rng, sz(T * hw, ch));
  const DeviceBuf<__nv_bfloat16> anc_d(anc_h);
  DeviceBuf<__nv_bfloat16> cat_d(sz(T * hw, dim + ch)), gate_d(gate_h);
  vae::launch_tap_cat_bf16(e_d.ptr, anc_d.ptr, T, hw, dim, ch, cat_d.ptr, stream);
  vae::launch_tap_gate_mul_inplace_bf16(gate_d.ptr, anc_d.ptr, T, hw, ch, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto cat_h = cat_d.download(stream);
  const auto gmul_h = gate_d.download(stream);
  for (int r = 0; r < T * hw; ++r) {
    const int p = r % hw;
    for (int c = 0; c < ch; ++c) {
      require(bf16_to_f(cat_h[sz(r, dim + ch) + dim + c]) == bf16_to_f(anc_h[sz(p, ch) + c]), "tap_cat mismatch");
      const float g = 1.0f / (1.0f + std::exp(-bf16_to_f(gate_h[sz(r, ch) + c])));
      const float ref = g * bf16_to_f(anc_h[sz(p, ch) + c]);
      require(std::abs(bf16_to_f(gmul_h[sz(r, ch) + c]) - ref) < 2e-2f, "tap_gate_mul mismatch");
    }
  }
}

void test_detail_and_head_kernels(Rng& rng, cudaStream_t stream) {
  constexpr int H = 4, W = 4, hw = H * W, C = 4;
  const auto x_h = rand_bf16(rng, sz(3 * hw, C));
  const auto w1_h = rand_bf16(rng, sz(6, C));
  const auto b1_h = rand_bf16(rng, 6);
  const auto w3_h = rand_bf16(rng, sz(3 * C, 9));
  const auto b3_h = rand_bf16(rng, 3);
  const auto dw_h = rand_bf16(rng, sz(C, 9));
  const auto db_h = rand_bf16(rng, C);
  std::vector<float> tdw_h(sz(3, C));
  for (float& v : tdw_h) v = static_cast<float>(rng.uniform() - 0.5);

  const DeviceBuf<__nv_bfloat16> x_d(x_h), w1_d(w1_h), b1_d(b1_h), w3_d(w3_h), b3_d(b3_h), dw_d(dw_h), db_d(db_h);
  const DeviceBuf<float> tdw_d(tdw_h);
  DeviceBuf<__nv_bfloat16> col_d(sz(hw, C * 9)), y1_d(sz(hw, 6)), y3_d(sz(hw, 3)), ydw_d(sz(hw, C));
  vae::launch_im2col_nhwc_bf16(x_d.ptr, 1, H, W, C, 2, col_d.ptr, stream);
  vae::launch_conv1x1_direct_nhwc_bf16(x_d.ptr, w1_d.ptr, b1_d.ptr, hw, C, 6, y1_d.ptr, stream);
  vae::launch_conv2d_3x3_direct_nhwc_bf16(x_d.ptr, w3_d.ptr, b3_d.ptr, 1, H, W, C, 3, y3_d.ptr, stream);
  vae::launch_dw_conv2d_3x3_nhwc_bf16(x_d.ptr, dw_d.ptr, db_d.ptr, 1, H, W, C, ydw_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto y1_h = y1_d.download(stream);
  for (int r = 0; r < hw; ++r) {
    for (int co = 0; co < 6; ++co) {
      float acc = bf16_to_f(b1_h[sz(co)]);
      for (int ci = 0; ci < C; ++ci) acc += bf16_to_f(x_h[sz(r, C) + ci]) * bf16_to_f(w1_h[sz(co, C) + ci]);
      require(std::abs(bf16_to_f(y1_h[sz(r, 6) + co]) - acc) < 2e-2f, "conv1x1 mismatch");
    }
  }

  for (int F : {1, 2, 3}) {
    DeviceBuf<__nv_bfloat16> cat3_d(sz(F * hw, 3 * C)), next_a(sz(2 * hw, C)), next_b(sz(2 * hw, C));
    DeviceBuf<__nv_bfloat16> tdw_out(sz(F * hw, C));
    vae::launch_temporal_concat_nhwc_bf16(nullptr, x_d.ptr, F, hw, C, cat3_d.ptr, next_a.ptr, stream);
    vae::launch_temporal_concat_nhwc_bf16(next_a.ptr, x_d.ptr, F, hw, C, cat3_d.ptr, next_b.ptr, stream);
    vae::launch_dw_temporal_nhwc_bf16(nullptr, x_d.ptr, tdw_d.ptr, F, hw, C, tdw_out.ptr, next_a.ptr, stream);
    vae::launch_dw_temporal_nhwc_bf16(next_a.ptr, x_d.ptr, tdw_d.ptr, F, hw, C, tdw_out.ptr, next_b.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  DeviceBuf<__nv_bfloat16> pool_d(sz(1 * 2 * 2, C)), shuf_d(sz(1 * 4 * 4, 1));
  vae::launch_avg_pool2d_nhwc_bf16(x_d.ptr, 1, H, W, C, 2, pool_d.ptr, stream);
  vae::launch_pixel_shuffle2_add_nhwc_bf16(pool_d.ptr, nullptr, 1, 2, 2, 1, shuf_d.ptr, stream);

  constexpr int pt = 4, p = 2, trim = 3, n_t = 2, pdim = 3 * pt * p * p;
  const auto pat_h = rand_bf16(rng, sz(n_t * 2 * 2, pdim));
  const DeviceBuf<__nv_bfloat16> pat_d(pat_h);
  const int F_out = n_t * pt - trim;
  DeviceBuf<__nv_bfloat16> base_d(sz(F_out * 4 * 4, 3));
  DeviceBuf<std::uint8_t> u8_d(sz(F_out * 4 * 4, 3));
  DeviceBuf<float> f32_d(sz(F_out * 4 * 4, 3));
  vae::launch_fast_unpatchify_nhwc_bf16(pat_d.ptr, n_t, 2, 2, 3, pt, p, trim, false, base_d.ptr, stream);
  vae::launch_fast_finalize_nhwc_bf16(base_d.ptr, nullptr, F_out, 4, 4, u8_d.ptr, f32_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto u8_h = u8_d.download(stream);
  const auto f32_h = f32_d.download(stream);
  for (std::size_t i = 0; i < f32_h.size(); ++i) {
    require(f32_h[i] >= 0.0f && f32_h[i] <= 1.0f, "finalize range");
    require(u8_h[i] == static_cast<std::uint8_t>(std::rintf(f32_h[i] * 255.0f)), "finalize u8/f32 consistency");
  }
}

}

int main() {
  gpu::Stream stream = gpu::Stream::create(false);
  Rng rng(0x501c515bull);
  test_rope_and_embed(rng, stream);
  test_gather_scatter_prefix_and_quant(rng, stream);
  test_anchor_and_tap(rng, stream);
  test_detail_and_head_kernels(rng, stream);
  std::printf("video_vae_fast_kernels: ok\n");
  return 0;
}
