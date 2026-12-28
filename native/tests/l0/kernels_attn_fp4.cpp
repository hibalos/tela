#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using check::require;

struct Rng {
  std::uint64_t s = 0x9E3779B97F4A7C15ull;
  double uniform() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double(s >> 11) + 0.5) * 0x1p-53;
  }
  float gauss() {
    return float(std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
  }
};

void make_realistic_qkv(int heads, int rows, std::vector<__nv_bfloat16>& q, std::vector<__nv_bfloat16>& k,
                        std::vector<__nv_bfloat16>& v, Rng& rng) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  q.resize(n);
  k.resize(n);
  v.resize(n);
  for (int h = 0; h < heads; ++h) {
    float k_bias[attn::head_dim], v_bias[attn::head_dim], ch_gain[attn::head_dim];
    for (int d = 0; d < attn::head_dim; ++d) {
      k_bias[d] = (d % 17 == 0) ? (3.5f * rng.gauss()) : (0.6f * rng.gauss());
      v_bias[d] = (d % 13 == 0) ? (2.5f * rng.gauss()) : (0.4f * rng.gauss());
      ch_gain[d] = (d % 29 == 0) ? 3.0f : 1.0f;
    }
    for (int r = 0; r < rows; ++r) {
      const float cluster = float((r / 32) % 8) * 0.25f;
      for (int d = 0; d < attn::head_dim; ++d) {
        const std::size_t idx = (std::size_t(h) * rows + r) * attn::head_dim + d;
        const float qv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f;
        const float kv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f + k_bias[d];
        const float vv = rng.gauss() * (d % 19 == 0 ? 2.2f : 0.8f) + v_bias[d];
        q[idx] = __float2bfloat16(qv);
        k[idx] = __float2bfloat16(kv);
        v[idx] = __float2bfloat16(vv);
      }
    }
  }
}

using test_gpu::DeviceBuf;

std::vector<double> cpu_oracle_rows(int heads, int rows, const std::vector<__nv_bfloat16>& q,
                                    const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v,
                                    const std::vector<int>& q_rows) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  const int nq = int(q_rows.size());
  std::vector<double> out(std::size_t(heads) * nq * attn::head_dim, 0.0);
  std::vector<double> scores(rows);
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      double mx = -1e300;
      for (int kr = 0; kr < rows; ++kr) {
        double dot = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          const float qf = __bfloat162float(q[(std::size_t(h) * rows + qr) * attn::head_dim + d]);
          const float kf = __bfloat162float(k[(std::size_t(h) * rows + kr) * attn::head_dim + d]);
          dot += double(qf) * double(kf);
        }
        scores[kr] = dot * scale;
        mx = std::max(mx, scores[kr]);
      }
      double den = 0.0;
      for (int kr = 0; kr < rows; ++kr) {
        scores[kr] = std::exp(scores[kr] - mx);
        den += scores[kr];
      }
      for (int d = 0; d < attn::head_dim; ++d) {
        double acc = 0.0;
        for (int kr = 0; kr < rows; ++kr) {
          const float vf = __bfloat162float(v[(std::size_t(h) * rows + kr) * attn::head_dim + d]);
          acc += scores[kr] * double(vf);
        }
        out[(std::size_t(h) * nq + qi) * attn::head_dim + d] = acc / den;
      }
    }
  }
  return out;
}

test_gpu::Parity parity_vs_oracle_rows(const std::vector<double>& oracle, const std::vector<__nv_bfloat16>& got,
                                       int heads, const std::vector<int>& q_rows) {
  const int nq = int(q_rows.size());
  double diff = 0.0, norm = 0.0, got2 = 0.0, max_abs = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * nq + qi) * attn::head_dim + d];
        const double g = check::scalar_f64(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]);
        require(std::isfinite(g), "non-finite output element in fp4 attention");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
        got2 += g * g;
        max_abs = std::max(max_abs, std::fabs(e));
      }
    }
  }
  return {max_abs, std::sqrt(diff / std::max(norm, 1e-30)), std::sqrt(got2 / std::max(norm, 1e-30))};
}

void test_dense_accuracy(const gpu::Facts& facts, int heads, int rows) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  const int check_rows = std::min(rows, 128);
  std::vector<int> q_rows(check_rows);
  for (int qi = 0; qi < check_rows; ++qi) q_rows[qi] = (qi * rows) / check_rows;
  const std::vector<double> oracle = cpu_oracle_rows(heads, rows, hq, hk, hv, q_rows);

  const DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv);
  std::vector<std::int32_t> horder(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) horder[std::size_t(h) * rows + r] = r;
  const DeviceBuf<std::int32_t> dorder(horder);

  const std::size_t ws_bytes = std::max(attn::dense_bytes(attn::Path::mma_fp8, rows, heads),
                                        attn::dense_bytes(attn::Path::mma_fp4, rows, heads));
  DeviceBuf<char> dws(ws_bytes);
  DeviceBuf<__nv_bfloat16> dout(hq.size());
  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = attn::head_dim,
                         .head_stride = 1LL * rows * attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::Device dev{facts.sms, facts.smem_per_sm, facts.l2};

  std::vector<__nv_bfloat16> out_fp8, out_hyb, out_full;
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp8, dws.ptr, rows, heads);
    attn::prepare_dense(attn::Path::mma_fp8, src, dorder.ptr, rows, heads, ops, nullptr);
    attn::run_dense(attn::Path::mma_fp8, src, dorder.ptr, rows, heads, ops, attn::pick_shape(attn::Path::mma_fp8, dev),
                    dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_fp8 = dout.download();
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Fp4PvMode::fp8, nullptr);
    attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp8),
                             attn::Fp4PvMode::fp8, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_hyb = dout.download();
    attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Shape{8, 3}, attn::Fp4PvMode::fp8, dout.ptr,
                             nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto out_alt = dout.download();
    require(test_gpu::count_diff_bytes(out_alt.data(), out_hyb.data(), out_hyb.size() * sizeof(out_hyb[0])) == 0,
            "fp4 dense hybrid shape determinism mismatch");
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr);
    attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Shape{12, 3}, attn::Fp4PvMode::fp4, dout.ptr,
                             nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_full = dout.download();
    for (attn::Shape s : std::vector<attn::Shape>{{4, 3}, {8, 3}, {8, 4}}) {
      attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, s, attn::Fp4PvMode::fp4, dout.ptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out_alt = dout.download();
      require(test_gpu::count_diff_bytes(out_alt.data(), out_full.data(), out_full.size() * 2) == 0,
              "fp4 dense full shape determinism mismatch");
    }
  }

  const auto p_fp8 = parity_vs_oracle_rows(oracle, out_fp8, heads, q_rows);
  const auto p_hyb = parity_vs_oracle_rows(oracle, out_hyb, heads, q_rows);
  const auto p_full = parity_vs_oracle_rows(oracle, out_full, heads, q_rows);
  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "dense accuracy (heads=%d rows=%d): fp8=%.4f | fp4_hyb=%.4f (rms=%.4f, vs_fp8=%.4f) | "
      "fp4_full=%.4f (rms=%.4f, vs_fp8=%.4f)\n",
      heads, rows, p_fp8.rel_l2, p_hyb.rel_l2, p_hyb.rms_ratio, hyb_vs_fp8.rel_l2, p_full.rel_l2, p_full.rms_ratio,
      full_vs_fp8.rel_l2);
  require(p_hyb.rel_l2 < 0.08 && p_hyb.rms_ratio >= 0.95 && p_hyb.rms_ratio <= 1.05,
          "fp4 hybrid dense rel_l2/rms_ratio vs FP64 oracle failed");
  require(p_full.rel_l2 < 0.09 && p_full.rms_ratio >= 0.95 && p_full.rms_ratio <= 1.05,
          "fp4 full dense rel_l2/rms_ratio vs FP64 oracle failed");
}

void test_spark_accuracy(int heads, int rows, int video_tokens) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  std::vector<__nv_bfloat16> rq(hq.size()), rk(hk.size()), rv(hv.size());
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) {
      std::memcpy(&rq[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hq[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
      std::memcpy(&rk[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hk[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
      std::memcpy(&rv[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hv[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
    }

  const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
  std::vector<std::int32_t> hperm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < video_tokens; ++i) hperm[std::size_t(h) * video_tokens + i] = i;
  const DeviceBuf<std::int32_t> dperm(hperm);
  DeviceBuf<char> dws(attn::spark_bytes(rows, heads));
  DeviceBuf<__nv_bfloat16> dout(rq.size());

  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::SparkArgs sa{.rows = rows,
                           .heads = heads,
                           .video_tokens = video_tokens,
                           .topk = 0.2f,
                           .query_permutation = dperm.ptr,
                           .key_permutation = dperm.ptr};
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.2f);
  const attn::spark::Buffers bufs = attn::spark::carve(dws.ptr, dims);

  attn::spark::run_spark_ordered(src, sa, nullptr, dws.ptr, dout.ptr, attn::Path::mma_fp8, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_fp8 = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp8,
                                  nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_hyb = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp4,
                                  nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_full = dout.download();

  std::vector<int> suffix_rows;
  for (int r = video_tokens; r < rows; r += 4) suffix_rows.push_back(r);
  const auto suffix_oracle = cpu_oracle_rows(heads, rows, hq, hk, hv, suffix_rows);
  const auto p_hyb_orc = parity_vs_oracle_rows(suffix_oracle, out_hyb, heads, suffix_rows);
  const auto p_full_orc = parity_vs_oracle_rows(suffix_oracle, out_full, heads, suffix_rows);

  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "spark accuracy (heads=%d rows=%d vt=%d): hyb_orc=%.4f (vs_fp8=%.4f) | full_orc=%.4f (vs_fp8=%.4f)\n",
      heads, rows, video_tokens, p_hyb_orc.rel_l2, hyb_vs_fp8.rel_l2, p_full_orc.rel_l2, full_vs_fp8.rel_l2);
  require(p_hyb_orc.rel_l2 < 0.08 && p_hyb_orc.rms_ratio >= 0.95 && p_hyb_orc.rms_ratio <= 1.05,
          "fp4 hybrid spark suffix FP64 oracle failed");
  require(p_full_orc.rel_l2 < 0.09 && p_full_orc.rms_ratio >= 0.95 && p_full_orc.rms_ratio <= 1.05,
          "fp4 full spark suffix FP64 oracle failed");
  require(hyb_vs_fp8.rel_l2 < 0.08, "fp4 hybrid spark rel_l2 vs fp8 too high");
  require(full_vs_fp8.rel_l2 < 0.11, "fp4 full spark rel_l2 vs fp8 too high");
}

}

int main() {
  return test_gpu::run("kernels_attn_fp4", [] {
    const gpu::Facts facts = gpu::read(0);
    if (!gpu::supported(attn::Path::mma_fp4, facts))
      throw check::Skip{"mma_fp4 requires Blackwell sm_120/sm_121 (detected sm_" + std::to_string(facts.cc) + ")"};
    test_dense_accuracy(facts, 8, 1024);
    test_dense_accuracy(facts, 8, 1053);
    test_spark_accuracy(8, 2077, 1920);
  });
}
