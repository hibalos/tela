#include "common/attn_oracle.h"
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
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Parity;

struct Qkv {
  std::vector<__nv_bfloat16> q, k, v;
};

Qkv make_asymmetric_quad_qkv(int heads, int rows) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  Qkv qkv{std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n)};
  test_gpu::Rng rng{0x14500001ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool lane0_key = (r & 7) < 2;
      const float tile_phase = (r < rows / 2) ? 1.0f : -0.75f;
      const float lane_sign = lane0_key ? 1.0f : -0.6f;
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float qv = (d < 32) ? (1.0f + 0.05f * float(rng.gaussian())) : (0.15f * float(rng.gaussian()));
        const float kv =
            (d < 32) ? ((lane0_key ? 0.72f : 0.12f) + 0.04f * float(rng.gaussian())) : (0.15f * float(rng.gaussian()));
        const float ch = std::cos(0.17f * float(d) + 0.7f * float(h));
        const float vv = (0.7f * tile_phase + 0.4f * lane_sign) * ch + 0.15f * float(rng.gaussian());
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(vv);
      }
    }
  }
  return qkv;
}

Qkv make_long_seq_qkv(int heads, int rows) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  Qkv qkv{std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n)};
  test_gpu::Rng rng{0x14500002ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool cluster = (r % 2048) < 128;
      const bool hot = cluster && (r & 7) < 2;
      const bool warm = cluster && (r & 7) >= 2;
      const float wave = 0.5f + 0.5f * std::sin(0.0013f * float(r) + 0.9f * float(h));
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float qv = (d < 32 ? 1.0f : 0.0f) + 0.10f * float(rng.gaussian());
        const float k_sig = hot ? 1.25f : (warm ? 0.55f : -1.20f);
        const float kv = (d < 32 ? k_sig : 0.0f) + 0.10f * float(rng.gaussian());
        const float vv =
            (0.7f * wave + (hot ? 0.35f : -0.25f)) * std::cos(0.11f * float(d)) + 0.10f * float(rng.gaussian());
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(vv);
      }
    }
  }
  return qkv;
}

Qkv make_coherent_v_qkv(int heads, int rows) {
  Qkv qkv{std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim)};
  test_gpu::Rng rng{0x16500001ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float sign = (d & 1) ? -1.0f : 1.0f;
        qkv.q[base + d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        qkv.k[base + d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        qkv.v[base + d] = __float2bfloat16(sign * 0.60f + 0.15f * float(rng.gaussian()));
      }
    }
  }
  return qkv;
}

std::vector<double> oracle_heads(int heads, int rows, const Qkv& qkv, std::span<const int> q_rows) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  const std::size_t head_elems = std::size_t(rows) * attn::head_dim;
  std::vector<double> out;
  out.reserve(std::size_t(heads) * q_rows.size() * attn::head_dim);
  for (int h = 0; h < heads; ++h) {
    const std::size_t off = std::size_t(h) * head_elems;
    const auto head = tela::oracle::exact(qkv.q.data() + off, qkv.k.data() + off, qkv.v.data() + off, rows, scale, q_rows);
    out.insert(out.end(), head.begin(), head.end());
  }
  return out;
}

Parity compare_oracle(const std::vector<double>& oracle, const std::vector<__nv_bfloat16>& got, int heads,
                      std::span<const int> q_rows) {
  const std::size_t nq = q_rows.size();
  double diff = 0.0, norm = 0.0, max_abs = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (std::size_t qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * nq + qi) * attn::head_dim + d];
        const double g = check::scalar_f64(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]);
        require(std::isfinite(g), "non-finite attention output");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
        max_abs = std::max(max_abs, std::fabs(e));
      }
    }
  }
  return {max_abs, norm > 0.0 ? std::sqrt(diff / norm) : 0.0};
}

std::vector<__nv_bfloat16> run_dense(attn::Path path, const gpu::Facts& facts, int heads, int rows, const Qkv& qkv) {
  DeviceBuf<__nv_bfloat16> dq(qkv.q), dk(qkv.k), dv(qkv.v), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = std::int32_t(i % rows);
  DeviceBuf<std::int32_t> dorder(order);
  DeviceBuf<char> ws(attn::dense_bytes(path, rows, heads));
  attn::DenseOperands ops = attn::carve_dense(path, ws.ptr, rows, heads);
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = attn::head_dim,
                   .head_stride = 1LL * rows * attn::head_dim,
                   .input = attn::Input::normed,
                   .queries = rows};
  const attn::Shape shape = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
  attn::prepare_dense(path, src, dorder.ptr, rows, heads, ops, nullptr);
  attn::run_dense(path, src, dorder.ptr, rows, heads, ops, shape, dout.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  return dout.download();
}

std::vector<__nv_bfloat16> run_spark(attn::Path path, int heads, int rows, int video_tokens, float topk,
                                     const Qkv& qkv) {
  DeviceBuf<__nv_bfloat16> dq(qkv.q), dk(qkv.k), dv(qkv.v), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int t = 0; t < video_tokens; ++t) perm[std::size_t(h) * video_tokens + t] = t;
  DeviceBuf<std::int32_t> dperm(perm);
  DeviceBuf<char> ws(attn::spark_bytes(rows, heads));
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = attn::head_dim,
                   .head_stride = 1LL * rows * attn::head_dim,
                   .input = attn::Input::normed,
                   .queries = rows};
  attn::SparkArgs args{.rows = rows,
                       .heads = heads,
                       .video_tokens = video_tokens,
                       .topk = topk,
                       .query_permutation = dperm.ptr,
                       .key_permutation = dperm.ptr};
  attn::spark::run_spark_ordered(src, args, nullptr, ws.ptr, dout.ptr, path, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  return dout.download();
}

void check_bar(const char* name, int rows, Parity st, double rel_bar, double max_bar, int& failed) {
  std::printf("%s (rows=%d): rel L2 %.4e (bar %.2e), max abs %.4e (bar %.2e)\n", name, rows, st.rel_l2, rel_bar,
              st.max_abs, max_bar);
  if (!(st.rel_l2 <= rel_bar && st.max_abs <= max_bar)) ++failed;
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_attn_quad_overflow", [fast] {
    const gpu::Facts facts = gpu::read(0);
    int failed = 0;
    constexpr double k_int8_rel = 2.5e-2, k_int8_max = 6.0e-2;
    constexpr double k_fp8_rel = 2.5e-2, k_fp8_max = 6.0e-2;
    constexpr double k_fp4_rel = 7.0e-2, k_fp4_max = 1.0e-1;
    const bool has_fp8 = gpu::supported(attn::Path::mma_fp8, facts);
    const bool has_fp4 = gpu::supported(attn::Path::mma_fp4, facts);

    {
      constexpr int heads = 4, rows = 1024, video_tokens = 896;
      const Qkv qkv = make_asymmetric_quad_qkv(heads, rows);

      std::vector<int> q_rows(64);
      for (int i = 0; i < 64; ++i) q_rows[i] = i * 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      check_bar("dense_int8_quad_asym", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                k_int8_rel, k_int8_max, failed);
      check_bar("dense_int8_f16_quad_asym", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8_f16, facts, heads, rows, qkv), heads, q_rows),
                k_int8_rel, k_int8_max, failed);
      if (has_fp8) {
        check_bar("dense_fp8_quad_asym", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                  k_fp8_rel, k_fp8_max, failed);
      }
      if (has_fp4) {
        check_bar("dense_fp4_quad_asym", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp4, facts, heads, rows, qkv), heads, q_rows),
                  k_fp4_rel, k_fp4_max, failed);
      }

      std::vector<int> suffix_rows(32);
      for (int i = 0; i < 32; ++i) suffix_rows[i] = video_tokens + i * 4;
      const auto suffix_oracle = oracle_heads(heads, rows, qkv, suffix_rows);
      const auto out_int8 = run_spark(attn::Path::mma_int8, heads, rows, video_tokens, 0.9f, qkv);
      check_bar("spark_int8_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_int8, heads, suffix_rows),
                k_int8_rel, k_int8_max, failed);
      if (has_fp8) {
        const auto out_fp8 = run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv);
        check_bar("spark_fp8_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_fp8, heads, suffix_rows),
                  k_fp8_rel, k_fp8_max, failed);
        check_bar("spark_fp8_quad_asym_vs_int8", rows,
                  test_gpu::compare_parity(out_fp8.data(), out_int8.data(), out_fp8.size(), true), k_fp8_rel, k_fp8_max,
                  failed);
      }
      if (has_fp4) {
        const auto out_fp4 = run_spark(attn::Path::mma_fp4, heads, rows, video_tokens, 0.9f, qkv);
        check_bar("spark_fp4_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_fp4, heads, suffix_rows),
                  k_fp4_rel, k_fp4_max, failed);
      }
    }

    if (!fast && has_fp8) {
      constexpr int heads = 2, rows = 24576;
      const Qkv qkv = make_long_seq_qkv(heads, rows);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      check_bar("dense_fp8_long_seq", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                k_fp8_rel, k_fp8_max, failed);
    }

    {
      const int heads = 2;
      const int rows = fast ? 2048 : 22400;
      const int video_tokens = rows - 256;
      const Qkv qkv = make_coherent_v_qkv(heads, rows);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      std::vector<int> suffix_rows(16);
      for (int i = 0; i < 16; ++i) suffix_rows[i] = video_tokens + i * 16;
      const auto suffix_oracle = oracle_heads(heads, rows, qkv, suffix_rows);

      check_bar("dense_int8_coherent_v", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                1.5e-2, 3.0e-2, failed);
      check_bar("dense_int8_f16_coherent_v", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8_f16, facts, heads, rows, qkv), heads, q_rows),
                1.5e-2, 3.0e-2, failed);
      check_bar("spark_int8_coherent_v", rows,
                compare_oracle(suffix_oracle, run_spark(attn::Path::mma_int8, heads, rows, video_tokens, 0.9f, qkv),
                               heads, suffix_rows),
                1.5e-2, 3.0e-2, failed);
      if (has_fp8) {
        check_bar("dense_fp8_coherent_v", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                  5.0e-3, 1.5e-2, failed);
        check_bar("spark_fp8_coherent_v", rows,
                  compare_oracle(suffix_oracle, run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv),
                                 heads, suffix_rows),
                  5.0e-3, 1.5e-2, failed);
      }
      if (has_fp4) {
        check_bar("dense_fp4_coherent_v", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp4, facts, heads, rows, qkv), heads, q_rows),
                  3.0e-2, 8.0e-2, failed);
      }
    }

    require(failed == 0, std::to_string(failed) + " failing quad-overflow attention case(s)");
  });
}
