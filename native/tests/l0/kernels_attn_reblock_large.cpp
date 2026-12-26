#include "common/attn_oracle.h"
#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"
#include "kernels/attn/spark/reblock_project.h"
#include "common/reblock_probe.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;

namespace {

constexpr int k_dim = attn::head_dim;

struct Rng {
  std::uint64_t s = 0x9e3779b97f4a7c15ULL;
  std::uint32_t next_u32() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(s >> 32);
  }
  float uniform() { return float(next_u32() & 0xffffffu) / float(0x1000000u) * 2.f - 1.f; }
};

void fill_bf16_qk(int rows, int heads, std::uint64_t seed, std::vector<__nv_bfloat16>& q,
                  std::vector<__nv_bfloat16>& k, std::vector<__nv_bfloat16>* v = nullptr) {
  const std::size_t n = std::size_t(rows) * heads * k_dim;
  q.resize(n);
  k.resize(n);
  if (v) v->resize(n);
  Rng rng{seed};
  for (int r = 0; r < rows; ++r) {
    const float row_scale = (r % 997 == 13) ? 3.5f : (0.5f + 0.5f * float((r * 29) % 17) / 16.f);
    for (int h = 0; h < heads; ++h) {
      const std::size_t off = (std::size_t(r) * heads + h) * k_dim;
      const float phase = float((r * 7 + h * 19) % 64) * 0.09817477f;
      for (int d = 0; d < k_dim; ++d) {
        const float qv = 0.6f * std::sin(phase + float(d) * 0.13f) + 0.25f * rng.uniform();
        const float kv = row_scale * (0.6f * std::cos(phase + float(d) * 0.11f) + 0.25f * rng.uniform());
        q[off + d] = __float2bfloat16_rn(qv);
        k[off + d] = __float2bfloat16_rn(kv);
        if (v) (*v)[off + d] = __float2bfloat16_rn(0.5f * std::sin(phase + float(d) * 0.07f) + 0.25f * rng.uniform());
      }
    }
  }
}

void verify_bijection(const std::vector<std::int32_t>& perm, int tokens, int heads, const std::string& label) {
  require(perm.size() == std::size_t(heads) * tokens, label + ": permutation size mismatch");
  std::vector<std::uint8_t> seen(std::size_t(tokens), 0);
  for (int h = 0; h < heads; ++h) {
    std::fill(seen.begin(), seen.end(), 0);
    const std::int32_t* p = perm.data() + std::size_t(h) * tokens;
    for (int i = 0; i < tokens; ++i) {
      const int idx = p[i];
      require(idx >= 0 && idx < tokens, label + ": out-of-range index " + std::to_string(idx));
      require(seen[std::size_t(idx)] == 0, label + ": duplicate index " + std::to_string(idx));
      seen[std::size_t(idx)] = 1;
    }
  }
}

void verify_aside_top_norms(const std::vector<std::int32_t>& perm, const std::vector<__nv_bfloat16>& k,
                            const std::vector<__nv_bfloat16>& factor, int tokens, int heads,
                            const std::string& label) {
  const int rest = tokens % attn::tile;
  if (rest == 0) return;
  const int active = tokens - rest;
  std::vector<float> projected(k_dim);
  std::vector<float> norms(static_cast<std::size_t>(tokens));
  for (int h = 0; h < heads; ++h) {
    const __nv_bfloat16* f = factor.data() + std::size_t(h) * k_dim * k_dim;
    for (int r = 0; r < tokens; ++r) {
      const __nv_bfloat16* kr = k.data() + (std::size_t(r) * heads + h) * k_dim;
      float norm2 = 0.f;
      for (int col = 0; col < k_dim; ++col) {
        float acc = 0.f;
        for (int row = col; row < k_dim; ++row)
          acc += __bfloat162float(kr[row]) * __bfloat162float(f[row * k_dim + col]);
        const float bf = __bfloat162float(__float2bfloat16_rn(acc));
        norm2 += bf * bf;
      }
      norms[std::size_t(r)] = norm2;
    }
    const std::int32_t* p = perm.data() + std::size_t(h) * tokens;
    float min_aside = norms[std::size_t(p[active])];
    for (int i = active + 1; i < tokens; ++i) min_aside = std::min(min_aside, norms[std::size_t(p[i])]);
    float max_active = 0.f;
    for (int i = 0; i < active; ++i) max_active = std::max(max_active, norms[std::size_t(p[i])]);
    require(min_aside >= max_active * (1.f - 1e-2f),
            label + ": head " + std::to_string(h) + " aside tail does not hold top-norm rows");
  }
}

void test_device_smem_parity() {
  const gpu::Facts facts = gpu::read(0);
  const int dev0_false = attn::reblock_max_node_rows(0, false);
  const int dev0_true = attn::reblock_max_node_rows(0, true);
  require(dev0_false == attn::reblock_max_node_rows_for_smem(facts.smem, false),
          "reblock_max_node_rows(0, false) mismatch with gpu::read(0).smem");
  require(dev0_true == attn::reblock_max_node_rows_for_smem(facts.smem, true),
          "reblock_max_node_rows(0, true) mismatch with gpu::read(0).smem");
  require(attn::reblock_max_node_rows(-1, false) == dev0_false,
          "reblock_max_node_rows(-1) must match device 0");
  require(!check::error_of([] { (void)attn::reblock_max_node_rows(-2, false); }).empty(),
          "reblock_max_node_rows(-2) must throw");
  std::printf("device_smem_parity: smem=%zu B -> max_node_rows=%d (teacher=%d)\n",
              facts.smem, dev0_false, dev0_true);
}

void test_smem_vs_global_bit_exact(bool fast) {
  const int heads = fast ? 1 : 4;
  constexpr int cap_override = 1280;
  const std::vector<int> sizes = fast ? std::vector<int>{40037} : std::vector<int>{40000, 40037};
  for (const int tokens : sizes) {
    std::vector<__nv_bfloat16> hq, hk;
    fill_bf16_qk(tokens, heads, 0x1001ULL + std::uint64_t(tokens), hq, hk);
    std::vector<std::int32_t> id(static_cast<std::size_t>(tokens));
    std::iota(id.begin(), id.end(), 0);
    const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, tokens});

    DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dfactor(std::size_t(heads) * k_dim * k_dim);
    DeviceBuf<std::int32_t> drows(id), dsamples(samples);
    DeviceBuf<std::int32_t> dperm_smem(std::size_t(heads) * tokens);
    DeviceBuf<std::int32_t> dperm_q(std::size_t(heads) * tokens), dperm_k(std::size_t(heads) * tokens);
    const std::size_t scratch_bytes =
        std::max(attn::reblock_bytes(tokens, heads), attn::reblock_bytes_for_cap(tokens, heads, cap_override));
    DeviceBuf<unsigned char> dscratch(scratch_bytes);

    attn::Source src{.q = dq.ptr, .k = dk.ptr, .row_stride = 1LL * heads * k_dim, .head_stride = k_dim,
                     .input = attn::Input::normed, .queries = tokens};
    const attn::Domain domain{drows.ptr, dsamples.ptr, tokens, heads};
    attn::fit_factor(src, domain, dfactor.ptr, nullptr);

    attn::reblock(src, domain, dfactor.ptr, dscratch.ptr, dperm_smem.ptr, dperm_smem.ptr, nullptr);
    attn::reblock_probed(src, domain, dfactor.ptr, dscratch.ptr, dperm_q.ptr, dperm_k.ptr, nullptr, nullptr, nullptr,
                         cap_override);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<std::int32_t> p_smem = dperm_smem.download();
    const std::vector<std::int32_t> p_glob_k = dperm_k.download();
    const std::vector<std::int32_t> p_glob_q = dperm_q.download();
    verify_bijection(p_smem, tokens, heads, "smem_" + std::to_string(tokens));
    verify_aside_top_norms(p_smem, hk, dfactor.download(), tokens, heads, "smem_" + std::to_string(tokens));
    require(p_smem == p_glob_k, "SMEM vs Global L1 key_perm mismatch at tokens=" + std::to_string(tokens));
    require(p_smem == p_glob_q, "SMEM vs Global L1 query_perm mismatch at tokens=" + std::to_string(tokens));
    std::printf("smem_vs_global: tokens=%d heads=%d -> 0 differing indices\n", tokens, heads);
    std::fflush(stdout);
  }
}

void test_multilevel_pingpong(bool fast) {
  constexpr int tokens = 280037, cap_override = 1088;
  const int heads = fast ? 1 : 2;
  std::vector<__nv_bfloat16> hq, hk;
  fill_bf16_qk(tokens, heads, 0x2002ULL, hq, hk);
  std::vector<std::int32_t> id(static_cast<std::size_t>(tokens));
  std::iota(id.begin(), id.end(), 0);
  const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, tokens});

  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk);
  DeviceBuf<std::int32_t> drows(id), dsamples(samples);
  DeviceBuf<std::int32_t> dperm_def(std::size_t(heads) * tokens), dperm_2lvl(std::size_t(heads) * tokens);
  const std::size_t scratch_bytes =
      std::max(attn::reblock_bytes(tokens, heads), attn::reblock_bytes_for_cap(tokens, heads, cap_override));
  DeviceBuf<unsigned char> dscratch(scratch_bytes);

  attn::Source src{.q = dq.ptr, .k = dk.ptr, .row_stride = 1LL * heads * k_dim, .head_stride = k_dim,
                   .input = attn::Input::normed, .queries = tokens};
  const attn::Domain domain{drows.ptr, dsamples.ptr, tokens, heads};

  attn::reblock(src, domain, nullptr, dscratch.ptr, dperm_def.ptr, dperm_def.ptr, nullptr);
  attn::reblock_probed(src, domain, nullptr, dscratch.ptr, dperm_2lvl.ptr, dperm_2lvl.ptr, nullptr, nullptr, nullptr,
                       cap_override);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<std::int32_t> p_def = dperm_def.download();
  const std::vector<std::int32_t> p_2lvl = dperm_2lvl.download();
  verify_bijection(p_def, tokens, heads, "pingpong_280037");
  require(p_def == p_2lvl, "2-level global ping-pong differs from default reblock at 280,037 rows");
  std::printf("multilevel_pingpong: tokens=%d heads=%d cap=%d -> 0 differing indices\n", tokens, heads, cap_override);
  std::fflush(stdout);
}

void test_boundary_and_spark_e2e(bool fast) {
  const int heads = fast ? 1 : 2;
  const gpu::Facts facts = gpu::read(0);
  const std::vector<int> sizes = fast ? std::vector<int>{220037} : std::vector<int>{197632, 197696, 220037};
  for (const int rows : sizes) {
    std::vector<__nv_bfloat16> hq, hk, hv;
    fill_bf16_qk(rows, heads, 0x3003ULL + std::uint64_t(rows), hq, hk, &hv);
    std::vector<std::int32_t> id(static_cast<std::size_t>(rows));
    std::iota(id.begin(), id.end(), 0);
    const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, rows});

    DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(hq.size()), dfactor(std::size_t(heads) * k_dim * k_dim);
    DeviceBuf<std::int32_t> drows(id), dsamples(samples), dperm(std::size_t(heads) * rows);
    const std::size_t ws_bytes = std::max(attn::reblock_bytes(rows, heads), attn::spark_bytes(rows, heads));
    DeviceBuf<unsigned char> dws(ws_bytes);

    attn::Source src{.q = dq.ptr, .k = dk.ptr, .v = dv.ptr, .row_stride = 1LL * heads * k_dim, .head_stride = k_dim,
                     .input = attn::Input::normed, .queries = rows};
    const attn::Domain domain{drows.ptr, dsamples.ptr, rows, heads};
    attn::fit_factor(src, domain, dfactor.ptr, nullptr);
    attn::reblock(src, domain, dfactor.ptr, dws.ptr, dperm.ptr, dperm.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<std::int32_t> perm = dperm.download();
    verify_bijection(perm, rows, heads, "boundary_" + std::to_string(rows));
    if (rows == 220037) verify_aside_top_norms(perm, hk, dfactor.download(), rows, heads, "boundary_220037");

    if (rows != 220037 && fast) continue;

    std::vector<attn::Path> paths = {attn::Path::mma_int8};
    if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);

    std::vector<int> probe_queries = {0, 63, 64, rows / 4, rows / 2, rows - 65, rows - 1};
    std::vector<std::vector<double>> oracle_by_head;
    if (rows == 220037 && !fast) {
      const double scale = 1.0 / std::sqrt(double(k_dim));
      std::vector<__nv_bfloat16> qh(std::size_t(rows) * k_dim), kh(std::size_t(rows) * k_dim),
          vh(std::size_t(rows) * k_dim);
      for (int h = 0; h < heads; ++h) {
        for (int r = 0; r < rows; ++r) {
          std::memcpy(&qh[std::size_t(r) * k_dim], &hq[(std::size_t(r) * heads + h) * k_dim], k_dim * 2);
          std::memcpy(&kh[std::size_t(r) * k_dim], &hk[(std::size_t(r) * heads + h) * k_dim], k_dim * 2);
          std::memcpy(&vh[std::size_t(r) * k_dim], &hv[(std::size_t(r) * heads + h) * k_dim], k_dim * 2);
        }
        oracle_by_head.push_back(tela::oracle::exact(qh.data(), kh.data(), vh.data(), rows, scale, probe_queries));
      }
    }

    for (const attn::Path path : paths) {
      const float sanity_topk = fast ? 0.01f : 0.2f;
      const attn::SparkArgs sa_real{.rows = rows, .heads = heads, .video_tokens = rows, .topk = sanity_topk,
                                    .query_permutation = dperm.ptr, .key_permutation = dperm.ptr};
      attn::spark::run_spark_ordered(src, sa_real, nullptr, dws.ptr, dout.ptr, path, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const std::vector<__nv_bfloat16> got_real = dout.download();
      for (std::size_t i = 0; i < got_real.size(); i += 97)
        require(std::isfinite(__bfloat162float(got_real[i])), "non-finite Spark sanity output");

      if (rows == 220037 && !fast) {
        const attn::SparkArgs sa_hi{.rows = rows, .heads = heads, .video_tokens = rows, .topk = 0.9f,
                                    .query_permutation = dperm.ptr, .key_permutation = dperm.ptr};
        attn::spark::run_spark_ordered(src, sa_hi, nullptr, dws.ptr, dout.ptr, path, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<__nv_bfloat16> got = dout.download();
        double err_sq = 0.0, ref_sq = 0.0;
        for (int h = 0; h < heads; ++h) {
          for (std::size_t qi = 0; qi < probe_queries.size(); ++qi) {
            const int r = probe_queries[qi];
            for (int d = 0; d < k_dim; ++d) {
              const float gf = __bfloat162float(got[(std::size_t(r) * heads + h) * k_dim + d]);
              require(std::isfinite(gf), "non-finite Spark topk=0.9 output");
              const double rf = oracle_by_head[std::size_t(h)][qi * k_dim + d];
              const double diff = double(gf) - rf;
              err_sq += diff * diff;
              ref_sq += rf * rf;
            }
          }
        }
        const double rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : 0.0;
        std::printf("spark_e2e: rows=%d path=%d topk=0.9 rel_l2=%.3e (bar 2.5e-2)\n", rows, int(path), rel_l2);
        std::fflush(stdout);
        require(rel_l2 <= 2.5e-2, "Spark >200k FP64 oracle rel_l2 exceeded 2.5e-2");
      }
    }
    std::printf("boundary_ok: rows=%d heads=%d\n", rows, heads);
    std::fflush(stdout);
  }
}

void test_reblock_chunked_large(bool fast) {
  constexpr int tokens = 220037;
  const int heads = fast ? 1 : 2;
  const int sample_count = tokens / attn::tile;
  std::vector<__nv_bfloat16> hq_samples(std::size_t(sample_count) * heads * k_dim);
  std::vector<std::int8_t> hk_int8(std::size_t(tokens) * heads * k_dim);
  std::vector<float> hk_scale(std::size_t(tokens) * heads);
  Rng rng{0x4004ULL};
  for (std::size_t i = 0; i < hq_samples.size(); ++i) hq_samples[i] = __float2bfloat16_rn(rng.uniform());
  for (int r = 0; r < tokens; ++r) {
    for (int h = 0; h < heads; ++h) {
      hk_scale[std::size_t(r) * heads + h] = 0.01f + 0.005f * float((r + h) % 7);
      const std::size_t off = (std::size_t(r) * heads + h) * k_dim;
      for (int d = 0; d < k_dim; ++d) hk_int8[off + d] = static_cast<std::int8_t>(int(rng.next_u32() % 251u) - 125);
    }
  }
  std::vector<std::int32_t> id(static_cast<std::size_t>(tokens));
  std::iota(id.begin(), id.end(), 0);

  DeviceBuf<__nv_bfloat16> dq_samples(hq_samples);
  DeviceBuf<std::int8_t> dk_int8(hk_int8);
  DeviceBuf<float> dk_scale(hk_scale);
  DeviceBuf<std::int32_t> drows(id), dperm(std::size_t(heads) * tokens);
  DeviceBuf<unsigned char> dscratch(attn::reblock_bytes(tokens, heads));

  const attn::Domain domain{drows.ptr, nullptr, tokens, heads};
  attn::reblock_chunked(dq_samples.ptr, dk_int8.ptr, dk_scale.ptr, domain, dscratch.ptr, dperm.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  verify_bijection(dperm.download(), tokens, heads, "reblock_chunked_220037");
  std::printf("reblock_chunked_large: tokens=%d heads=%d -> bijection OK\n", tokens, heads);
  std::fflush(stdout);
}

void test_centered_covariance_factor() {
  require(attn::detail::factor_smem_bytes() + 2 * sizeof(float) <= 64 * 1024, "factor exceeds 64 KiB per block");
  constexpr int tokens = 33 * attn::tile, heads = 2;
  std::vector<__nv_bfloat16> hq_shift(std::size_t(tokens) * heads * k_dim), hq_const(hq_shift.size());
  Rng rng{0x5005ULL};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < tokens; ++r) {
      const std::size_t off = (std::size_t(r) * heads + h) * k_dim;
      for (int d = 0; d < k_dim; ++d) {
        const float base = 0.5f * rng.uniform();
        const float shift = (d < 16) ? ((d & 1) ? 4.0f : -4.0f) : 0.f;
        hq_shift[off + d] = __float2bfloat16_rn(base + shift);
        hq_const[off + d] = __float2bfloat16_rn(shift);
      }
    }
  }
  std::vector<std::int32_t> id(static_cast<std::size_t>(tokens));
  std::iota(id.begin(), id.end(), 0);
  const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, tokens});

  const std::size_t f_elems = std::size_t(heads) * k_dim * k_dim;
  DeviceBuf<__nv_bfloat16> dqs(hq_shift), dqc(hq_const);
  DeviceBuf<__nv_bfloat16> df1(f_elems), dfc(f_elems);
  DeviceBuf<std::int32_t> drows(id), dsamples(samples);
  const attn::Domain dom{drows.ptr, dsamples.ptr, tokens, heads};
  auto run_fit = [&](const __nv_bfloat16* q_ptr, __nv_bfloat16* out) {
    const attn::Source src{.q = q_ptr, .k = q_ptr, .row_stride = 1LL * heads * k_dim, .head_stride = k_dim,
                           .input = attn::Input::normed, .queries = tokens};
    attn::fit_factor(src, dom, out, nullptr);
  };
  run_fit(dqs.ptr, df1.ptr);
  run_fit(dqc.ptr, dfc.ptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto f1 = df1.download(), fc = dfc.download();
  std::vector<__nv_bfloat16> packed(samples.size() * heads * k_dim);
  for (std::size_t i = 0; i < samples.size(); ++i)
    std::copy_n(hq_shift.data() + std::size_t(samples[i]) * heads * k_dim, heads * k_dim,
                packed.data() + i * heads * k_dim);
  DeviceBuf<__nv_bfloat16> dq_packed(packed);
  attn::detail::launch_factor_samples(dq_packed.ptr, dom, df1.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto sampled = df1.download();
  require(std::memcmp(f1.data(), sampled.data(), f_elems * sizeof(__nv_bfloat16)) == 0,
          "sampled and direct factors disagree");
  const int count = int(samples.size());
  double diff_sq = 0.0, ref_sq = 0.0;
  for (int h = 0; h < heads; ++h) {
    std::vector<double> mean(k_dim, 0.0), cov(std::size_t(k_dim) * k_dim, 0.0);
    for (int s : samples) {
      const std::size_t off = (std::size_t(s) * heads + h) * k_dim;
      for (int d = 0; d < k_dim; ++d) mean[d] += double(__bfloat162float(hq_shift[off + d]));
    }
    for (double& x : mean) x /= double(count);
    for (int s : samples) {
      const std::size_t off = (std::size_t(s) * heads + h) * k_dim;
      for (int i = 0; i < k_dim; ++i) {
        const double xi = double(__bfloat162float(hq_shift[off + i])) - mean[i];
        for (int j = 0; j <= i; ++j)
          cov[std::size_t(i) * k_dim + j] += xi * (double(__bfloat162float(hq_shift[off + j])) - mean[j]);
      }
    }
    double trace = 0.0;
    for (int i = 0; i < k_dim; ++i) {
      for (int j = 0; j <= i; ++j) cov[std::size_t(i) * k_dim + j] /= double(count);
      trace += cov[std::size_t(i) * k_dim + i];
    }
    const double ridge = std::max(1e-3 * (trace / double(k_dim)), 1e-6);
    for (int i = 0; i < k_dim; ++i) cov[std::size_t(i) * k_dim + i] += ridge;
    std::vector<double> chol(std::size_t(k_dim) * k_dim, 0.0);
    for (int j = 0; j < k_dim; ++j) {
      double s = cov[std::size_t(j) * k_dim + j];
      for (int k = 0; k < j; ++k) s -= chol[std::size_t(j) * k_dim + k] * chol[std::size_t(j) * k_dim + k];
      const double diag = std::sqrt(std::max(s, 1e-12));
      chol[std::size_t(j) * k_dim + j] = diag;
      for (int i = j + 1; i < k_dim; ++i) {
        double dot = 0.0;
        for (int k = 0; k < j; ++k) dot += chol[std::size_t(i) * k_dim + k] * chol[std::size_t(j) * k_dim + k];
        chol[std::size_t(i) * k_dim + j] = (cov[std::size_t(i) * k_dim + j] - dot) / diag;
      }
    }
    for (int i = 0; i < k_dim; ++i)
      for (int j = 0; j < k_dim; ++j) {
        const double got = double(__bfloat162float(f1[(std::size_t(h) * k_dim + i) * k_dim + j]));
        const double want = chol[std::size_t(i) * k_dim + j];
        require(std::isfinite(got), "fit_factor produced non-finite value");
        diff_sq += (got - want) * (got - want);
        ref_sq += want * want;
      }
  }
  const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
  require(rel < 1e-2, "centered Sigma_Q factor disagrees with FP64 oracle: rel_l2=" + std::to_string(rel));
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < k_dim; ++r) {
      const float diag = __bfloat162float(fc[(std::size_t(h) * k_dim + r) * k_dim + r]);
      require(std::isfinite(diag) && diag > 5e-4f && diag < 2e-3f,
              "constant-Q centered ridge Cholesky diagonal out of expected ~1e-3 range");
    }
  }
  std::printf("centered_covariance_factor: FP64 oracle rel_l2=%.3e, constant-Q ridge OK\n", rel);
}

void test_failfast_guards() {
  constexpr int tokens = 2048, heads = 2;
  constexpr std::int32_t k_sentinel = 0x5A5A5A5A;
  std::vector<std::int32_t> id(static_cast<std::size_t>(tokens));
  std::iota(id.begin(), id.end(), 0);
  const std::vector<std::int32_t> samples = attn::hilbert_samples({1, 1, tokens});
  const std::vector<std::int32_t> sentinel_buf(std::size_t(heads) * tokens, k_sentinel);

  DeviceBuf<__nv_bfloat16> dq(std::size_t(tokens) * heads * k_dim), dk(std::size_t(tokens) * heads * k_dim);
  DeviceBuf<std::int32_t> drows(id), dsamples(samples), dperm(sentinel_buf), dteacher(sentinel_buf);
  DeviceBuf<unsigned char> dscratch(attn::reblock_bytes(tokens, heads));

  attn::Source src{.q = dq.ptr, .k = dk.ptr, .row_stride = 1LL * heads * k_dim, .head_stride = k_dim,
                   .input = attn::Input::normed, .queries = tokens};
  const attn::Domain base_domain{drows.ptr, dsamples.ptr, tokens, heads};

  auto check_throws_and_untouched = [&](const char* name, auto&& fn) {
    dperm.upload(sentinel_buf);
    const std::string err = check::error_of(fn);
    require(!err.empty(), std::string("guard ") + name + " must throw");
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<std::int32_t> after = dperm.download();
    require(after == sentinel_buf, std::string("guard ") + name + " mutated key_permutation before throwing");
  };

  check_throws_and_untouched("teacher_exceeds_smem", [&] {
    const attn::Domain big{drows.ptr, dsamples.ptr, 200000, heads};
    attn::reblock_probed(src, big, nullptr, dscratch.ptr, dperm.ptr, dperm.ptr, nullptr, dteacher.ptr, nullptr, 0);
  });
  check_throws_and_untouched("overlap_scratch_perm", [&] {
    auto* alias = reinterpret_cast<std::int32_t*>(dscratch.ptr);
    attn::reblock_probed(src, base_domain, nullptr, dscratch.ptr, alias, alias, nullptr, nullptr, nullptr, 0);
  });
  check_throws_and_untouched("heads_gt_65535", [&] {
    const attn::Domain bad{drows.ptr, dsamples.ptr, tokens, 65536};
    attn::reblock_probed(src, bad, nullptr, dscratch.ptr, dperm.ptr, dperm.ptr, nullptr, nullptr, nullptr, 0);
  });
  check_throws_and_untouched("tokens_gt_24bit", [&] {
    const attn::Domain bad{drows.ptr, dsamples.ptr, (1 << 24) + 64, heads};
    attn::reblock_probed(src, bad, nullptr, dscratch.ptr, dperm.ptr, dperm.ptr, nullptr, nullptr, nullptr, 0);
  });
  check_throws_and_untouched("override_le_1024", [&] {
    attn::reblock_probed(src, base_domain, nullptr, dscratch.ptr, dperm.ptr, dperm.ptr, nullptr, nullptr, nullptr, 512);
  });
  check_throws_and_untouched("override_not_mult_64", [&] {
    attn::reblock_probed(src, base_domain, nullptr, dscratch.ptr, dperm.ptr, dperm.ptr, nullptr, nullptr, nullptr,
                         1100);
  });
  std::printf("failfast_guards: all 6 guards threw atomically with zero GPU mutation\n");
}

}

int main(int argc, char** argv) {
  bool fast = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--fast") == 0) fast = true;
  return test_gpu::run("kernels_attn_reblock_large", [&] {
    test_device_smem_parity();
    test_smem_vs_global_bit_exact(fast);
    test_multilevel_pingpong(fast);
    test_boundary_and_spark_e2e(fast);
    test_reblock_chunked_large(fast);
    test_centered_covariance_factor();
    test_failfast_guards();
  });
}
