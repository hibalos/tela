#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/linear/linear.h"
#include "models/ideogram4/kernels/attn_d256.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::ideogram4;

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

std::vector<float> qk_norm_rope_oracle(const std::vector<float>& qkv_in, const std::vector<__nv_bfloat16>& nq_h,
                                       const std::vector<__nv_bfloat16>& nk_h, const std::vector<float>& cos_h,
                                       const std::vector<float>& sin_h, int L, int H, float eps, float q_scale) {
  constexpr int D = 256;
  constexpr int HALF = D / 2;
  std::vector<float> ref = qkv_in;
  for (int t = 0; t < L; ++t) {
    for (int qk = 0; qk < 2; ++qk) {
      const auto& nw = (qk == 0) ? nq_h : nk_h;
      const double scale = (qk == 0) ? double(q_scale) : 1.0;
      for (int h = 0; h < H; ++h) {
        const std::size_t base = ((static_cast<std::size_t>(t) * 3u + qk) * H + h) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += double(ref[base + d]) * double(ref[base + d]);
        const double inv = (1.0 / std::sqrt(ss / double(D) + double(eps))) * scale;
        std::vector<double> tmp(D);
        for (int d = 0; d < D; ++d) tmp[d] = double(ref[base + d]) * inv * double(__bfloat162float(nw[d]));
        for (int k = 0; k < HALF; ++k) {
          const double c = cos_h[static_cast<std::size_t>(t) * HALF + k];
          const double s = sin_h[static_cast<std::size_t>(t) * HALF + k];
          const double x0 = tmp[k], x1 = tmp[k + HALF];
          ref[base + k] = static_cast<float>(x0 * c - x1 * s);
          ref[base + k + HALF] = static_cast<float>(x1 * c + x0 * s);
        }
      }
    }
  }
  return ref;
}

void test_qk_norm_rope_d256_to_f16_inplace() {
  constexpr int L = 97;
  constexpr int H = 4;
  constexpr int D = 256;
  constexpr int HALF = D / 2;
  constexpr float EPS = 1e-5f;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<__nv_bfloat16> qkv_h(static_cast<std::size_t>(L) * 3u * H * D);
  std::vector<float> qkv_f32(qkv_h.size());
  for (std::size_t i = 0; i < qkv_h.size(); ++i) {
    qkv_h[i] = __float2bfloat16_rn(dist(rng));
    qkv_f32[i] = __bfloat162float(qkv_h[i]);
  }
  std::vector<__nv_bfloat16> nq_h(D), nk_h(D);
  for (int i = 0; i < D; ++i) {
    nq_h[i] = __float2bfloat16_rn(0.5f + dist(rng) * 0.2f);
    nk_h[i] = __float2bfloat16_rn(0.5f + dist(rng) * 0.2f);
  }

  std::vector<float> cos_h(static_cast<std::size_t>(L) * HALF), sin_h(static_cast<std::size_t>(L) * HALF);
  for (int t = 0; t < L; ++t) {
    const double pos = (t < 30) ? double(t) : double(65536 + t);
    for (int k = 0; k < HALF; ++k) {
      const double freq = 1.0 / std::pow(5000000.0, double(2 * k) / double(D));
      const float ang = static_cast<float>(pos * freq);
      cos_h[static_cast<std::size_t>(t) * HALF + k] = std::cos(ang);
      sin_h[static_cast<std::size_t>(t) * HALF + k] = std::sin(ang);
    }
  }

  const std::vector<float> ref =
      qk_norm_rope_oracle(qkv_f32, nq_h, nk_h, cos_h, sin_h, L, H, EPS, kernels::k_attn_d256_scale_log2);

  Arena d_qkv, d_nq, d_nk, d_cos, d_sin;
  d_qkv.resize(qkv_h.size() * sizeof(__nv_bfloat16));
  d_nq.resize(D * sizeof(__nv_bfloat16));
  d_nk.resize(D * sizeof(__nv_bfloat16));
  d_cos.resize(cos_h.size() * sizeof(float));
  d_sin.resize(sin_h.size() * sizeof(float));

  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_qkv.at(0), qkv_h.data(), qkv_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_nq.at(0), nq_h.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_nk.at(0), nk_h.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_cos.at(0), cos_h.data(), cos_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_sin.at(0), sin_h.data(), sin_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));

  kernels::qk_norm_rope_d256_to_f16(reinterpret_cast<const __nv_bfloat16*>(d_qkv.at(0)),
                                    reinterpret_cast<__half*>(d_qkv.at(0)),
                                    reinterpret_cast<const __nv_bfloat16*>(d_nq.at(0)),
                                    reinterpret_cast<const __nv_bfloat16*>(d_nk.at(0)),
                                    reinterpret_cast<const float*>(d_cos.at(0)),
                                    reinterpret_cast<const float*>(d_sin.at(0)), L, H, EPS, st.get());
  std::vector<__half> got_f16(qkv_h.size());
  CUDA_CHECK(cudaMemcpyAsync(got_f16.data(), d_qkv.at(0), qkv_h.size() * sizeof(__half), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  std::vector<float> got(got_f16.size());
  float max_abs = 0.0f;
  for (std::size_t i = 0; i < got.size(); ++i) {
    got[i] = __half2float(got_f16[i]);
    max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
  }
  require(cosine_sim(got, ref) > 0.99999, "qk_norm_rope_d256_to_f16 inplace cosine > 0.99999");
  require(max_abs < 0.01f, "qk_norm_rope_d256_to_f16 inplace max_abs < 0.01");
}

void test_int8_multiply_qkv_rope_d256_f16() {
  constexpr int L = 135;
  constexpr int H = 2;
  constexpr int D = 256;
  constexpr int K = H * D;
  constexpr int N = 3 * K;
  constexpr int HALF = D / 2;
  constexpr float EPS = 1e-5f;

  std::mt19937 rng(456);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<__nv_bfloat16> x_h(static_cast<std::size_t>(L) * K);
  for (auto& v : x_h) v = __float2bfloat16_rn(dist(rng));
  std::vector<float> w_h(static_cast<std::size_t>(N) * K);
  for (float& v : w_h) v = dist(rng);
  std::vector<__nv_bfloat16> nq_h(D), nk_h(D);
  for (int i = 0; i < D; ++i) {
    nq_h[i] = __float2bfloat16_rn(0.8f + dist(rng));
    nk_h[i] = __float2bfloat16_rn(0.8f + dist(rng));
  }
  std::vector<float> cos_h(static_cast<std::size_t>(L) * HALF), sin_h(static_cast<std::size_t>(L) * HALF);
  for (int t = 0; t < L; ++t) {
    for (int k = 0; k < HALF; ++k) {
      const float ang = static_cast<float>(double(t + 1) / std::pow(5000000.0, double(2 * k) / double(D)));
      cos_h[static_cast<std::size_t>(t) * HALF + k] = std::cos(ang);
      sin_h[static_cast<std::size_t>(t) * HALF + k] = std::sin(ang);
    }
  }

  std::vector<float> qkv_gemm(static_cast<std::size_t>(L) * N, 0.0f);
  for (int m = 0; m < L; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += double(__bfloat162float(x_h[static_cast<std::size_t>(m) * K + k])) *
               double(w_h[static_cast<std::size_t>(n) * K + k]);
      }
      qkv_gemm[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }
  const std::vector<float> ref =
      qk_norm_rope_oracle(qkv_gemm, nq_h, nk_h, cos_h, sin_h, L, H, EPS, kernels::k_attn_d256_scale_log2);

  Arena dx, dw_f32, dw_codes, dw_sc, dcoded, d_nq, d_nk, d_cos, d_sin, dy;
  dx.resize(x_h.size() * sizeof(__nv_bfloat16));
  dw_f32.resize(w_h.size() * sizeof(float));
  dw_codes.resize(static_cast<std::size_t>(N) * K);
  dw_sc.resize(static_cast<std::size_t>(N) * sizeof(float));
  dcoded.resize(linear::int8::coded_bytes(linear::Input::plain, L, K));
  d_nq.resize(D * sizeof(__nv_bfloat16));
  d_nk.resize(D * sizeof(__nv_bfloat16));
  d_cos.resize(cos_h.size() * sizeof(float));
  d_sin.resize(sin_h.size() * sizeof(float));
  dy.resize(static_cast<std::size_t>(L) * N * sizeof(__half));

  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(dx.at(0), x_h.data(), x_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(dw_f32.at(0), w_h.data(), w_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_nq.at(0), nq_h.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_nk.at(0), nk_h.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_cos.at(0), cos_h.data(), cos_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_sin.at(0), sin_h.data(), sin_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));

  linear::Weight w{};
  w.codes = dw_codes.at(0);
  w.scale = reinterpret_cast<float*>(dw_sc.at(0));
  w.rows = N;
  w.cols = K;
  linear::int8::quantize_weight(reinterpret_cast<const float*>(dw_f32.at(0)), std::nullopt, w, st.get());
  const linear::Coded cx = linear::int8::quantize(linear::Input::plain, reinterpret_cast<const __nv_bfloat16*>(dx.at(0)),
                                                  L, K, dcoded.at(0), st.get());
  const linear::int8::QkvRopeD256 rope{reinterpret_cast<const __nv_bfloat16*>(d_nq.at(0)),
                                       reinterpret_cast<const __nv_bfloat16*>(d_nk.at(0)),
                                       reinterpret_cast<const float*>(d_cos.at(0)),
                                       reinterpret_cast<const float*>(d_sin.at(0)),
                                       H,
                                       EPS,
                                       kernels::k_attn_d256_scale_log2};
  linear::int8::multiply_qkv_rope_d256_f16(cx, w, rope, reinterpret_cast<__half*>(dy.at(0)), st.get());

  std::vector<__half> got_f16(static_cast<std::size_t>(L) * N);
  CUDA_CHECK(cudaMemcpyAsync(got_f16.data(), dy.at(0), got_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  std::vector<float> got(got_f16.size());
  for (std::size_t i = 0; i < got.size(); ++i) got[i] = __half2float(got_f16[i]);
  require(cosine_sim(got, ref) > 0.999, "multiply_qkv_rope_d256_f16 cosine > 0.999");
}

void test_attn_d256_case(int L, int H, std::uint32_t seed, bool check_full_oracle) {
  constexpr int D = 256;
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.8f);
  std::vector<__nv_bfloat16> qkv_h(static_cast<std::size_t>(L) * 3u * H * D);
  for (auto& v : qkv_h) v = __float2bfloat16_rn(dist(rng));

  std::vector<__half> qkv_f16_h(qkv_h.size());
  for (int t = 0; t < L; ++t) {
    for (int qkv_id = 0; qkv_id < 3; ++qkv_id) {
      const float mul = (qkv_id == 0) ? kernels::k_attn_d256_scale_log2 : 1.0f;
      for (int h = 0; h < H; ++h) {
        const std::size_t base = ((static_cast<std::size_t>(t) * 3u + qkv_id) * H + h) * D;
        for (int d = 0; d < D; ++d) {
          qkv_f16_h[base + d] = __float2half_rn(__bfloat162float(qkv_h[base + d]) * mul);
        }
      }
    }
  }

  Arena d_qkv_f16, d_out;
  d_qkv_f16.resize(qkv_f16_h.size() * sizeof(__half));
  d_out.resize(static_cast<std::size_t>(L) * H * D * sizeof(__nv_bfloat16));

  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_qkv_f16.at(0), qkv_f16_h.data(), qkv_f16_h.size() * sizeof(__half),
                             cudaMemcpyHostToDevice, st.get()));
  kernels::attn_d256(reinterpret_cast<const __half*>(d_qkv_f16.at(0)),
                     reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), L, H, st.get());
  std::vector<__nv_bfloat16> got_bf16(static_cast<std::size_t>(L) * H * D);
  CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), d_out.at(0), got_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  const double scale = 1.0 / std::sqrt(double(D));
  const int check_rows = check_full_oracle ? L : std::min(L, 16);
  std::vector<float> got_sub, ref_sub;
  got_sub.reserve(static_cast<std::size_t>(check_rows) * H * D);
  ref_sub.reserve(static_cast<std::size_t>(check_rows) * H * D);

  float max_abs = 0.0f;
  for (int r = 0; r < check_rows; ++r) {
    const int qi = check_full_oracle ? r : ((r * (L - 1)) / std::max(1, check_rows - 1));
    for (int h = 0; h < H; ++h) {
      std::vector<double> scores(L);
      double smax = -1e30;
      const std::size_t q_base = ((static_cast<std::size_t>(qi) * 3u + 0u) * H + h) * D;
      for (int kj = 0; kj < L; ++kj) {
        const std::size_t k_base = ((static_cast<std::size_t>(kj) * 3u + 1u) * H + h) * D;
        double acc = 0.0;
        for (int d = 0; d < D; ++d) {
          acc += double(__bfloat162float(qkv_h[q_base + d])) * double(__bfloat162float(qkv_h[k_base + d]));
        }
        scores[kj] = acc * scale;
        smax = std::max(smax, scores[kj]);
      }
      double ssum = 0.0;
      for (int kj = 0; kj < L; ++kj) {
        scores[kj] = std::exp(scores[kj] - smax);
        ssum += scores[kj];
      }
      const double inv_s = 1.0 / ssum;
      const std::size_t o_base = (static_cast<std::size_t>(qi) * H + h) * D;
      for (int d = 0; d < D; ++d) {
        double o = 0.0;
        for (int kj = 0; kj < L; ++kj) {
          const std::size_t v_base = ((static_cast<std::size_t>(kj) * 3u + 2u) * H + h) * D;
          o += (scores[kj] * inv_s) * double(__bfloat162float(qkv_h[v_base + d]));
        }
        const float rf = static_cast<float>(o);
        const float gf = __bfloat162float(got_bf16[o_base + d]);
        require(std::isfinite(gf), "attn_d256 output finite");
        got_sub.push_back(gf);
        ref_sub.push_back(rf);
        max_abs = std::max(max_abs, std::abs(gf - rf));
      }
    }
  }
  require(cosine_sim(got_sub, ref_sub) > 0.9998, "attn_d256 FP64 oracle cosine > 0.9998");
  require(max_abs < 0.025f, "attn_d256 FP64 oracle max_abs < 0.025");

  if (kernels::fp8_attn_supported()) {
    Arena d_ws;
    const std::size_t ws_bytes = kernels::fp8_attn_workspace_bytes(L, H);
    d_ws.resize(ws_bytes);
    CUDA_CHECK(cudaMemsetAsync(d_out.at(0), 0, static_cast<std::size_t>(L) * H * D * sizeof(__nv_bfloat16), st.get()));
    kernels::attn_d256_fp8(reinterpret_cast<const __half*>(d_qkv_f16.at(0)),
                           reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), d_ws.at(0), ws_bytes, L, H, st.get());
    std::vector<__nv_bfloat16> fp8_bf16(static_cast<std::size_t>(L) * H * D);
    CUDA_CHECK(cudaMemcpyAsync(fp8_bf16.data(), d_out.at(0), fp8_bf16.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));

    std::vector<float> fp8_sub;
    fp8_sub.reserve(ref_sub.size());
    float fp8_max_abs = 0.0f;
    std::size_t idx = 0;
    for (int r = 0; r < check_rows; ++r) {
      const int qi = check_full_oracle ? r : ((r * (L - 1)) / std::max(1, check_rows - 1));
      for (int h = 0; h < H; ++h) {
        const std::size_t o_base = (static_cast<std::size_t>(qi) * H + h) * D;
        for (int d = 0; d < D; ++d) {
          const float gf = __bfloat162float(fp8_bf16[o_base + d]);
          require(std::isfinite(gf), "attn_d256_fp8 output finite");
          fp8_sub.push_back(gf);
          fp8_max_abs = std::max(fp8_max_abs, std::abs(gf - ref_sub[idx++]));
        }
      }
    }
    const double fp8_cos = cosine_sim(fp8_sub, ref_sub);
    std::printf("attn_d256_fp8 L=%d H=%d cos=%.6f max_abs=%.5f\n", L, H, fp8_cos, fp8_max_abs);
    require(fp8_cos >= 0.999, "attn_d256_fp8 FP64 oracle cosine >= 0.999");
    require(fp8_max_abs < 0.08f, "attn_d256_fp8 FP64 oracle max_abs < 0.08");
  }
}

void test_attn_d256_fp8_adversarial() {
  if (!kernels::fp8_attn_supported()) return;
  constexpr int L = 193;
  constexpr int H = 2;
  constexpr int D = 256;
  std::vector<__half> qkv_f16_h(static_cast<std::size_t>(L) * 3u * H * D);
  for (int t = 0; t < L; ++t) {
    for (int h = 0; h < H; ++h) {
      const std::size_t q_base = ((static_cast<std::size_t>(t) * 3u + 0u) * H + h) * D;
      const std::size_t k_base = ((static_cast<std::size_t>(t) * 3u + 1u) * H + h) * D;
      const std::size_t v_base = ((static_cast<std::size_t>(t) * 3u + 2u) * H + h) * D;
      for (int d = 0; d < D; ++d) {
        qkv_f16_h[q_base + d] = __float2half_rn(0.05f * kernels::k_attn_d256_scale_log2);
        qkv_f16_h[k_base + d] = __float2half_rn(1.0f + ((d == 0) ? 20.0f : 0.0f));
        qkv_f16_h[v_base + d] = __float2half_rn(3.5f + ((t == 0 && d == 1) ? 40.0f : 0.05f * float(t % 7)));
      }
    }
  }
  Arena d_qkv, d_out, d_ws;
  d_qkv.resize(qkv_f16_h.size() * sizeof(__half));
  d_out.resize(static_cast<std::size_t>(L) * H * D * sizeof(__nv_bfloat16));
  const std::size_t ws_bytes = kernels::fp8_attn_workspace_bytes(L, H);
  d_ws.resize(ws_bytes);
  gpu::Stream st;
  CUDA_CHECK(cudaMemcpyAsync(d_qkv.at(0), qkv_f16_h.data(), qkv_f16_h.size() * sizeof(__half),
                             cudaMemcpyHostToDevice, st.get()));
  kernels::attn_d256_fp8(reinterpret_cast<const __half*>(d_qkv.at(0)),
                         reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), d_ws.at(0), ws_bytes, L, H, st.get());
  std::vector<__nv_bfloat16> got(static_cast<std::size_t>(L) * H * D);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out.at(0), got.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float v = __bfloat162float(got[i]);
    require(std::isfinite(v), "attn_d256_fp8 adversarial all-equal/outlier output finite (no FP16 overflow)");
  }
}

}

int main() {
  test_qk_norm_rope_d256_to_f16_inplace();
  test_int8_multiply_qkv_rope_d256_f16();
  test_attn_d256_case(17, 2, 101, true);
  test_attn_d256_case(64, 2, 102, true);
  test_attn_d256_case(129, 2, 103, true);
  test_attn_d256_case(1024, 2, 104, false);
  test_attn_d256_case(4200, 1, 105, false);
  test_attn_d256_case(16450, 1, 106, false);
  test_attn_d256_fp8_adversarial();
  return 0;
}
