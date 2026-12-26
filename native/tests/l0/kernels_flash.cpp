#include "common/test_support.h"
#include "core/check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/flash/flash.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using json = nlohmann::json;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(std::size_t count) : n(count) {
    if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void upload(const T* src, std::size_t count) {
    CUDA_CHECK(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* dst, std::size_t count) const {
    CUDA_CHECK(cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  double u01() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double(s >> 11) + 0.5) * 0x1p-53;
  }
  float gauss() {
    const double u1 = std::max(u01(), 1e-12), u2 = u01();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
};

std::uint64_t fnv1a_bf16(const std::vector<__nv_bfloat16>& v) {
  std::uint64_t h = 14695981039346656037ull;
  const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
  const std::size_t bytes = v.size() * sizeof(__nv_bfloat16);
  for (std::size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

void oracle_prepare_vec(std::vector<double>& vec, flash::Norm norm, const __nv_bfloat16* w, double eps,
                        const float2* rope_row, int rope_pairs) {
  const int d = int(vec.size());
  if (norm != flash::Norm::none) {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += vec[i] * vec[i];
    const double inv = 1.0 / std::sqrt(ss / double(d) + eps);
    for (int i = 0; i < d; ++i) {
      vec[i] *= inv;
      if (norm == flash::Norm::rms_weight) vec[i] *= double(float(w[i]));
    }
  }
  if (rope_row != nullptr && rope_pairs > 0) {
    for (int j = 0; j < rope_pairs; ++j) {
      const double c = double(rope_row[j].x), s = double(rope_row[j].y);
      const double x1 = vec[j], x2 = vec[j + rope_pairs];
      vec[j] = x1 * c - x2 * s;
      vec[j + rope_pairs] = x2 * c + x1 * s;
    }
  }
}

struct HostCase {
  int rows = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
  long long row_stride = 0, head_stride = 0;
  long long k_offset = 0, v_offset = 0;
  flash::Norm norm = flash::Norm::none;
  float eps = 0.f;
  int rope_pairs = 0;
  flash::Mask mask = flash::Mask::causal;
  std::vector<__nv_bfloat16> qkv;
  std::vector<__nv_bfloat16> q_norm, k_norm;
  std::vector<float2> rope;
  std::vector<std::int32_t> segments;
  int prefix_rows = 0;
  std::vector<__nv_bfloat16> prefix_qkv;
  std::vector<float2> prefix_rope;
  std::vector<float> key_bias;
  int bias_row0 = 0, bias_row1 = 0;
};

std::vector<double> run_fp64_oracle(const HostCase& c) {
  const int D = c.head_dim;
  const int group = c.q_heads / c.kv_heads;
  const double scale = 1.0 / std::sqrt(double(D));
  const std::vector<std::int32_t> segs = c.segments.empty() ? std::vector<std::int32_t>{0, c.rows} : c.segments;

  auto prep_all = [&](const std::vector<__nv_bfloat16>& buf, int rows, const std::vector<float2>& rope,
                      std::vector<double>& q64, std::vector<double>& k64, std::vector<double>& v64) {
    q64.resize(std::size_t(rows) * c.q_heads * D);
    k64.resize(std::size_t(rows) * c.kv_heads * D);
    v64.resize(std::size_t(rows) * c.kv_heads * D);
    std::vector<double> tmp(D);
    for (int r = 0; r < rows; ++r) {
      const float2* rp = rope.empty() ? nullptr : (rope.data() + std::size_t(r) * c.rope_pairs);
      for (int h = 0; h < c.q_heads; ++h) {
        const __nv_bfloat16* p = buf.data() + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) tmp[d] = double(float(p[d]));
        oracle_prepare_vec(tmp, c.norm, c.q_norm.empty() ? nullptr : c.q_norm.data(), c.eps, rp, c.rope_pairs);
        std::copy(tmp.begin(), tmp.end(), q64.begin() + (std::size_t(r) * c.q_heads + h) * D);
      }
      for (int h = 0; h < c.kv_heads; ++h) {
        const __nv_bfloat16* pk = buf.data() + c.k_offset + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) tmp[d] = double(float(pk[d]));
        oracle_prepare_vec(tmp, c.norm, c.k_norm.empty() ? nullptr : c.k_norm.data(), c.eps, rp, c.rope_pairs);
        std::copy(tmp.begin(), tmp.end(), k64.begin() + (std::size_t(r) * c.kv_heads + h) * D);
        const __nv_bfloat16* pv = buf.data() + c.v_offset + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) v64[(std::size_t(r) * c.kv_heads + h) * D + d] = double(float(pv[d]));
      }
    }
  };

  std::vector<double> q64, k64, v64, pq64, pk64, pv64;
  prep_all(c.qkv, c.rows, c.rope, q64, k64, v64);
  if (c.prefix_rows > 0) prep_all(c.prefix_qkv, c.prefix_rows, c.prefix_rope, pq64, pk64, pv64);

  std::vector<double> out(std::size_t(c.rows) * c.q_heads * D, 0.0);
  const int P = c.prefix_rows;

  for (std::size_t s = 0; s + 1 < segs.size(); ++s) {
    const int sb = segs[s], se = segs[s + 1], slen = se - sb;
    const int lk = P + slen;
    std::vector<double> scores(lk);
    for (int h = 0; h < c.q_heads; ++h) {
      const int kvh = h / group;
      for (int qi = 0; qi < slen; ++qi) {
        const double* qv = &q64[(std::size_t(sb + qi) * c.q_heads + h) * D];
        const int k_end = (c.mask == flash::Mask::causal) ? (P + qi + 1) : lk;
        double peak = -INFINITY;
        for (int ki = 0; ki < k_end; ++ki) {
          const double* kv =
              (ki < P) ? &pk64[(std::size_t(ki) * c.kv_heads + kvh) * D] : &k64[(std::size_t(sb + ki - P) * c.kv_heads + kvh) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
          scores[ki] = dot * scale;
          if (!c.key_bias.empty() && sb + qi >= c.bias_row0 && sb + qi < c.bias_row1)
            scores[ki] += double(c.key_bias[ki]);
          if (scores[ki] > peak) peak = scores[ki];
        }
        double sum = 0.0;
        double* ov = &out[(std::size_t(sb + qi) * c.q_heads + h) * D];
        for (int ki = 0; ki < k_end; ++ki) {
          const double w = std::exp(scores[ki] - peak);
          sum += w;
          const double* vv =
              (ki < P) ? &pv64[(std::size_t(ki) * c.kv_heads + kvh) * D] : &v64[(std::size_t(sb + ki - P) * c.kv_heads + kvh) * D];
          for (int d = 0; d < D; ++d) ov[d] += w * vv[d];
        }
        for (int d = 0; d < D; ++d) ov[d] /= sum;
      }
    }
  }
  return out;
}

struct ErrStats {
  double median = 0.0, max = 0.0;
};

template <class GotT, class OracleT>
ErrStats per_head_rel_l2(const std::vector<GotT>& got, const OracleT* oracle, int rows, int heads, int D) {
  std::vector<double> vals(heads);
  for (int h = 0; h < heads; ++h) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
      const std::size_t base = (std::size_t(r) * heads + h) * D;
      for (int d = 0; d < D; ++d) {
        const double o = double(oracle[base + d]);
        const double diff = check::scalar_f64(got[base + d]) - o;
        num += diff * diff;
        den += o * o;
      }
    }
    vals[h] = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
  }
  std::sort(vals.begin(), vals.end());
  const double med = (heads % 2 == 1) ? vals[heads / 2] : 0.5 * (vals[heads / 2 - 1] + vals[heads / 2]);
  return {med, vals.back()};
}

std::vector<__nv_bfloat16> run_gpu(const HostCase& c) {
  DevBuf<__nv_bfloat16> d_qkv(c.qkv.size());
  d_qkv.upload(c.qkv.data(), c.qkv.size());
  DevBuf<__nv_bfloat16> d_qn(c.q_norm.size()), d_kn(c.k_norm.size());
  if (!c.q_norm.empty()) d_qn.upload(c.q_norm.data(), c.q_norm.size());
  if (!c.k_norm.empty()) d_kn.upload(c.k_norm.data(), c.k_norm.size());
  DevBuf<float2> d_rope(c.rope.size());
  if (!c.rope.empty()) d_rope.upload(c.rope.data(), c.rope.size());
  DevBuf<std::int32_t> d_segs(c.segments.size());
  if (!c.segments.empty()) d_segs.upload(c.segments.data(), c.segments.size());

  DevBuf<__nv_bfloat16> d_kv_cache(c.prefix_rows > 0 ? std::size_t(2) * c.kv_heads * c.prefix_rows * c.head_dim : 0);
  if (c.prefix_rows > 0) {
    DevBuf<__nv_bfloat16> d_pqkv(c.prefix_qkv.size());
    d_pqkv.upload(c.prefix_qkv.data(), c.prefix_qkv.size());
    DevBuf<float2> d_prope(c.prefix_rope.size());
    if (!c.prefix_rope.empty()) d_prope.upload(c.prefix_rope.data(), c.prefix_rope.size());
    DevBuf<__nv_bfloat16> d_pout(std::size_t(c.prefix_rows) * c.q_heads * c.head_dim);
    flash::Args pa{};
    pa.q = d_pqkv.ptr;
    pa.k = d_pqkv.ptr + c.k_offset;
    pa.v = d_pqkv.ptr + c.v_offset;
    pa.row_stride = c.row_stride;
    pa.head_stride = c.head_stride;
    pa.rows = c.prefix_rows;
    pa.q_heads = c.q_heads;
    pa.kv_heads = c.kv_heads;
    pa.head_dim = c.head_dim;
    pa.norm = c.norm;
    pa.q_norm = d_qn.ptr;
    pa.k_norm = d_kn.ptr;
    pa.eps = c.eps;
    pa.rope = d_prope.ptr;
    pa.rope_pairs = c.rope_pairs;
    pa.mask = flash::Mask::causal;
    pa.kv_out = d_kv_cache.ptr;
    pa.out = d_pout.ptr;
    flash::attend(pa, nullptr);
  }

  DevBuf<__nv_bfloat16> d_out(std::size_t(c.rows) * c.q_heads * c.head_dim);
  flash::Args a{};
  a.q = d_qkv.ptr;
  a.k = d_qkv.ptr + c.k_offset;
  a.v = d_qkv.ptr + c.v_offset;
  a.row_stride = c.row_stride;
  a.head_stride = c.head_stride;
  a.rows = c.rows;
  a.q_heads = c.q_heads;
  a.kv_heads = c.kv_heads;
  a.head_dim = c.head_dim;
  a.norm = c.norm;
  a.q_norm = d_qn.ptr;
  a.k_norm = d_kn.ptr;
  a.eps = c.eps;
  a.rope = d_rope.ptr;
  a.rope_pairs = c.rope_pairs;
  a.mask = c.mask;
  a.segments = d_segs.ptr;
  a.segment_count = c.segments.empty() ? 1 : int(c.segments.size()) - 1;
  a.prefix = c.prefix_rows > 0 ? d_kv_cache.ptr : nullptr;
  a.prefix_rows = c.prefix_rows;
  DevBuf<float> d_bias(c.key_bias.size());
  if (!c.key_bias.empty()) {
    d_bias.upload(c.key_bias.data(), c.key_bias.size());
    a.logit_bias(d_bias.ptr, c.bias_row0, c.bias_row1);
  }
  a.out = d_out.ptr;
  flash::attend(a, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out(std::size_t(c.rows) * c.q_heads * c.head_dim);
  d_out.download(out.data(), out.size());
  return out;
}

HostCase make_random_case(std::uint64_t seed, int rows, int qh, int kvh, int D, bool interleaved_qkv, flash::Norm norm,
                          float eps, int rope_pairs, flash::Mask mask, std::vector<std::int32_t> segs, int prefix_rows = 0) {
  Rng rng(seed);
  HostCase c;
  c.rows = rows;
  c.q_heads = qh;
  c.kv_heads = kvh;
  c.head_dim = D;
  c.row_stride = interleaved_qkv ? long(qh) * 3 * D : long(qh + 2 * kvh) * D;
  c.head_stride = interleaved_qkv ? 3 * D : D;
  c.k_offset = interleaved_qkv ? D : long(qh) * D;
  c.v_offset = interleaved_qkv ? 2 * D : long(qh + kvh) * D;
  c.norm = norm;
  c.eps = eps;
  c.rope_pairs = rope_pairs;
  c.mask = mask;
  c.segments = std::move(segs);
  c.prefix_rows = prefix_rows;

  c.qkv.resize(std::size_t(rows) * c.row_stride);
  for (auto& x : c.qkv) x = __float2bfloat16_rn(rng.gauss());
  if (norm == flash::Norm::rms_weight) {
    c.q_norm.resize(D);
    c.k_norm.resize(D);
    for (int d = 0; d < D; ++d) {
      c.q_norm[d] = __float2bfloat16_rn(1.0f + 0.2f * rng.gauss());
      c.k_norm[d] = __float2bfloat16_rn(1.0f + 0.2f * rng.gauss());
    }
  }
  auto make_rope = [&](int n, int pos0) {
    std::vector<float2> r(std::size_t(n) * rope_pairs);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < rope_pairs; ++j) {
        const float freq = 1.0f / std::pow(10000.0f, float(2 * j) / float(2 * rope_pairs));
        const float ang = float(pos0 + i) * freq;
        r[std::size_t(i) * rope_pairs + j] = make_float2(std::cos(ang), std::sin(ang));
      }
    }
    return r;
  };
  if (rope_pairs > 0) c.rope = make_rope(rows, prefix_rows);
  if (prefix_rows > 0) {
    c.prefix_qkv.resize(std::size_t(prefix_rows) * c.row_stride);
    for (auto& x : c.prefix_qkv) x = __float2bfloat16_rn(rng.gauss());
    if (rope_pairs > 0) c.prefix_rope = make_rope(prefix_rows, 0);
  }
  return c;
}

void check_or_die(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

void test_builtin_oracles() {
  std::printf("=== Built-in FP64 oracle tests (all 3 users + edge cases) ===\n");
  struct Spec {
    const char* name;
    HostCase c;
    double bar;
  };
  std::vector<Spec> specs;
  specs.push_back({"builtin_lm_causal_195",
                   make_random_case(101, 195, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal, {0, 195}),
                   1.5e-2});
  specs.push_back({"builtin_lm_prefix_segs",
                   make_random_case(102, 203, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal,
                                    {0, 67, 68, 203}, 75),
                   1.5e-2});
  specs.push_back({"builtin_vision_72_1row",
                   make_random_case(103, 213, 16, 16, 72, false, flash::Norm::none, 0.f, 36, flash::Mask::full,
                                    {0, 1, 17, 81, 82, 213}),
                   1.5e-2});
  specs.push_back({"builtin_vae_64_rms_rope24",
                   make_random_case(104, 261, 32, 32, 64, true, flash::Norm::rms, 1e-5f, 24, flash::Mask::full, {0, 131, 132, 261}),
                   1.5e-2});
  specs.push_back({"builtin_noprep_64",
                   make_random_case(105, 133, 8, 8, 64, false, flash::Norm::none, 0.f, 0, flash::Mask::full, {0, 133}),
                   1.5e-2});
  specs.push_back({"builtin_blockcausal_prefix",
                   make_random_case(106, 197, 32, 32, 128, false, flash::Norm::rms_weight, 1e-6f, 64,
                                    flash::Mask::full, {0, 197}, 83),
                   1.5e-2});
  specs.push_back({"builtin_blockcausal_segs_prefix",
                   make_random_case(107, 211, 16, 16, 128, false, flash::Norm::rms_weight, 1e-6f, 64,
                                    flash::Mask::full, {0, 53, 54, 211}, 61),
                   1.5e-2});

  for (const auto& sp : specs) {
    const auto oracle = run_fp64_oracle(sp.c);
    const auto got = run_gpu(sp.c);
    const auto err = per_head_rel_l2(got, oracle.data(), sp.c.rows, sp.c.q_heads, sp.c.head_dim);
    const auto hash = fnv1a_bf16(got);
    std::printf("  %-26s med=%.5e max=%.5e bar=%.2e hash=%016llx\n", sp.name, err.median, err.max, sp.bar,
                (unsigned long long)hash);
    check_or_die(std::isfinite(err.max) && err.max <= sp.bar, std::string(sp.name) + " exceeded FP64 oracle bar");
    const int cc = gpu::read(0).cc;
    if (cc == 86 || cc == 89) {
      if (std::strcmp(sp.name, "builtin_lm_causal_195") == 0)
        check_or_die(hash == 0xc7d62ec80adfb4d8ull, "regression bit-lock mismatch on builtin_lm_causal_195 (sm_86/sm_89)");
      if (std::strcmp(sp.name, "builtin_vision_72_1row") == 0)
        check_or_die(hash == 0x5ea9bd2eb22d12e9ull, "regression bit-lock mismatch on builtin_vision_72_1row (sm_86/sm_89)");
      if (std::strcmp(sp.name, "builtin_vae_64_rms_rope24") == 0)
        check_or_die(hash == 0xc5c3989b58dedb7eull, "regression bit-lock mismatch on builtin_vae_64_rms_rope24 (sm_86/sm_89)");
    }
  }
}

void test_logit_bias() {
  std::printf("=== Additive logit bias ===\n");

  constexpr int rows = 712, qh = 24, kvh = 8, D = 128;
  constexpr int tgt0 = 120, tgt1 = 460, ref0 = 460;

  const auto base = make_random_case(90210, rows, qh, kvh, D, false, flash::Norm::rms_weight, 1e-6f, 64,
                                     flash::Mask::full, {0, rows});

  {
    HostCase c = base;
    c.key_bias.assign(rows, 0.f);
    c.bias_row0 = tgt0;
    c.bias_row1 = tgt1;
    check_or_die(fnv1a_bf16(run_gpu(c)) == fnv1a_bf16(run_gpu(base)),
                 "log(1) on every key leaves the result bit-identical");
  }

  {
    HostCase c = base;
    c.key_bias.assign(rows, std::log(3.7f));
    c.bias_row0 = 0;
    c.bias_row1 = rows;
    const ErrStats e = per_head_rel_l2(run_gpu(c), run_fp64_oracle(base).data(), rows, qh, D);
    check_or_die(e.max < 6e-3, "a weight on every key of a row renormalizes away, got rel_l2 " +
                                          std::to_string(e.max));
  }

  {
    HostCase c = base;
    c.key_bias.assign(rows, 0.f);
    for (int k = ref0; k < rows; ++k) c.key_bias[k] = std::log(0.25f + 0.02f * float(k - ref0));
    c.bias_row0 = tgt0;
    c.bias_row1 = tgt1;
    const auto oracle = run_fp64_oracle(c);
    const ErrStats e = per_head_rel_l2(run_gpu(c), oracle.data(), rows, qh, D);
    std::printf("  graded bias on %d reference keys, read by rows [%d, %d): rel_l2 %.3e\n", rows - ref0, tgt0,
                tgt1, e.max);
    check_or_die(e.max < 6e-3, "the biased attention matches fp64, got rel_l2 " + std::to_string(e.max));

    const auto got = run_gpu(c), plain = run_gpu(base);
    const std::size_t per_row = std::size_t(qh) * D;
    auto differs = [&](int r) {
      for (std::size_t i = 0; i < per_row; ++i)
        if (float(got[std::size_t(r) * per_row + i]) != float(plain[std::size_t(r) * per_row + i])) return true;
      return false;
    };
    check_or_die(!differs(tgt0 - 1) && !differs(tgt1), "rows outside the range are bit-identical");
    check_or_die(differs(tgt0) && differs(tgt1 - 1), "rows inside the range moved");
  }
}

void test_prefix_stride_and_prepare_only() {
  std::printf("=== Prefix stride and prepare-only ===\n");

  constexpr int prefix_rows = 192, rows = 712, qh = 24, kvh = 8, D = 128;
  constexpr int pad = 37;

  const HostCase c = make_random_case(4711, rows, qh, kvh, D, false, flash::Norm::rms_weight, 1e-6f, 64,
                                      flash::Mask::full, {0, rows}, prefix_rows);

  DevBuf<__nv_bfloat16> d_qkv(c.qkv.size()), d_pqkv(c.prefix_qkv.size());
  d_qkv.upload(c.qkv.data(), c.qkv.size());
  d_pqkv.upload(c.prefix_qkv.data(), c.prefix_qkv.size());
  DevBuf<__nv_bfloat16> d_qn(c.q_norm.size()), d_kn(c.k_norm.size());
  d_qn.upload(c.q_norm.data(), c.q_norm.size());
  d_kn.upload(c.k_norm.data(), c.k_norm.size());
  DevBuf<float2> d_rope(c.rope.size()), d_prope(c.prefix_rope.size());
  d_rope.upload(c.rope.data(), c.rope.size());
  d_prope.upload(c.prefix_rope.data(), c.prefix_rope.size());
  DevBuf<std::int32_t> d_segs(c.segments.size());
  d_segs.upload(c.segments.data(), c.segments.size());

  // `prepare` normalizes and ropes q and k in place, so each pass starts from the raw rows again.
  auto prefill = [&](__nv_bfloat16* cache, __nv_bfloat16* out, bool prepare_only) {
    d_pqkv.upload(c.prefix_qkv.data(), c.prefix_qkv.size());
    flash::Args pa{};
    pa.q = d_pqkv.ptr;
    pa.k = d_pqkv.ptr + c.k_offset;
    pa.v = d_pqkv.ptr + c.v_offset;
    pa.row_stride = c.row_stride;
    pa.head_stride = c.head_stride;
    pa.rows = prefix_rows;
    pa.q_heads = qh;
    pa.kv_heads = kvh;
    pa.head_dim = D;
    pa.norm = c.norm;
    pa.q_norm = d_qn.ptr;
    pa.k_norm = d_kn.ptr;
    pa.eps = c.eps;
    pa.rope = d_prope.ptr;
    pa.rope_pairs = c.rope_pairs;
    pa.mask = flash::Mask::causal;
    pa.kv_out = cache;
    pa.out = out;
    pa.prepare_only = prepare_only;
    flash::attend(pa, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  };

  const std::size_t tight_n = std::size_t(2) * kvh * prefix_rows * D;
  DevBuf<__nv_bfloat16> d_full_cache(tight_n), d_prep_cache(tight_n);
  DevBuf<__nv_bfloat16> d_pout(std::size_t(prefix_rows) * qh * D);
  prefill(d_full_cache.ptr, d_pout.ptr, false);
  prefill(d_prep_cache.ptr, nullptr, true);

  std::vector<__nv_bfloat16> full_cache(tight_n), prep_cache(tight_n);
  d_full_cache.download(full_cache.data(), tight_n);
  d_prep_cache.download(prep_cache.data(), tight_n);
  check_or_die(fnv1a_bf16(full_cache) == fnv1a_bf16(prep_cache),
               "prepare_only writes the same cache a full call does, with no out buffer");

  const int stride = prefix_rows + pad;
  std::vector<__nv_bfloat16> padded(std::size_t(2) * kvh * stride * D,
                                    __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN()));
  for (int head = 0; head < 2 * kvh; ++head)
    for (int r = 0; r < prefix_rows; ++r)
      std::memcpy(&padded[(std::size_t(head) * stride + r) * D], &prep_cache[(std::size_t(head) * prefix_rows + r) * D],
                  std::size_t(D) * sizeof(__nv_bfloat16));
  DevBuf<__nv_bfloat16> d_padded(padded.size());
  d_padded.upload(padded.data(), padded.size());

  DevBuf<__nv_bfloat16> d_out(std::size_t(rows) * qh * D);
  flash::Args a{};
  a.q = d_qkv.ptr;
  a.k = d_qkv.ptr + c.k_offset;
  a.v = d_qkv.ptr + c.v_offset;
  a.row_stride = c.row_stride;
  a.head_stride = c.head_stride;
  a.rows = rows;
  a.q_heads = qh;
  a.kv_heads = kvh;
  a.head_dim = D;
  a.norm = c.norm;
  a.q_norm = d_qn.ptr;
  a.k_norm = d_kn.ptr;
  a.eps = c.eps;
  a.rope = d_rope.ptr;
  a.rope_pairs = c.rope_pairs;
  a.mask = flash::Mask::full;
  a.segments = d_segs.ptr;
  a.segment_count = 1;
  a.out = d_out.ptr;
  a.prefix_kv(d_padded.ptr, prefix_rows, stride);
  flash::attend(a, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> wide(std::size_t(rows) * qh * D);
  d_out.download(wide.data(), wide.size());

  const auto tight_out = run_gpu(c);
  check_or_die(fnv1a_bf16(wide) == fnv1a_bf16(tight_out),
               "a cache padded with NaN past prefix_rows gives the bit-identical result");

  const ErrStats e = per_head_rel_l2(wide, run_fp64_oracle(c).data(), rows, qh, D);
  std::printf("  prefix %d rows at stride %d, %d query rows: rel_l2 %.3e\n", prefix_rows, stride, rows, e.max);
  check_or_die(e.max < 6e-3, "the wide-stride prefix matches fp64, got rel_l2 " + std::to_string(e.max));
}

void test_isolation_and_batch_identity() {
  std::printf("=== Bit-exact segment isolation & prefix batch identity ===\n");

  {
    const int p_rows = 926, c_rows = 1954, full_rows = p_rows + c_rows;
    auto full = make_random_case(2026, full_rows, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal,
                                 {0, full_rows});
    const auto out_full = run_gpu(full);

    HostCase split = full;
    split.rows = c_rows;
    split.prefix_rows = p_rows;
    split.segments = {0, c_rows};
    split.prefix_qkv.assign(full.qkv.begin(), full.qkv.begin() + std::size_t(p_rows) * full.row_stride);
    split.prefix_rope.assign(full.rope.begin(), full.rope.begin() + std::size_t(p_rows) * 64);
    split.qkv.assign(full.qkv.begin() + std::size_t(p_rows) * full.row_stride, full.qkv.end());
    split.rope.assign(full.rope.begin() + std::size_t(p_rows) * 64, full.rope.end());
    const auto out_split_alone = run_gpu(split);

    std::vector<double> full_suffix(std::size_t(c_rows) * 64 * 128);
    const std::size_t off = std::size_t(p_rows) * 64 * 128;
    for (std::size_t i = 0; i < full_suffix.size(); ++i) full_suffix[i] = double(float(out_full[off + i]));
    const auto diff = per_head_rel_l2(out_split_alone, full_suffix.data(), c_rows, 64, 128);
    std::printf("  LM split(926+1954) vs single(2880): med=%.5e max=%.5e\n", diff.median, diff.max);
    check_or_die(diff.max <= 5e-3, "LM prefix split diverged from single-call 2880");

    HostCase batch = split;
    batch.rows = 4 * c_rows;
    batch.segments = {0, c_rows, 2 * c_rows, 3 * c_rows, 4 * c_rows};
    Rng rng(7777);
    batch.qkv.resize(std::size_t(batch.rows) * batch.row_stride);
    for (auto& x : batch.qkv) x = __float2bfloat16_rn(rng.gauss());
    batch.rope.resize(std::size_t(batch.rows) * 64);
    for (int cl = 0; cl < 4; ++cl)
      std::copy(split.rope.begin(), split.rope.end(), batch.rope.begin() + std::size_t(cl) * c_rows * 64);
    std::copy(split.qkv.begin(), split.qkv.end(), batch.qkv.begin() + std::size_t(2 * c_rows) * batch.row_stride);
    const auto out_batch = run_gpu(batch);

    const std::size_t clip_elems = std::size_t(c_rows) * 64 * 128;
    const bool exact = std::memcmp(out_split_alone.data(), out_batch.data() + 2 * clip_elems, clip_elems * 2) == 0;
    std::printf("  LM clip 3 of 4 bit-identical to solo: %s (hash=%016llx)\n", exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_split_alone));
    check_or_die(exact, "LM 4-clip batch clip 3 is NOT bit-identical to solo clip");
  }

  {
    const int tile = 1797;
    auto solo = make_random_case(3030, tile, 32, 32, 64, true, flash::Norm::rms, 1e-5f, 24, flash::Mask::full, {0, tile});
    const auto out_solo = run_gpu(solo);

    HostCase b24 = solo;
    b24.rows = 24 * tile;
    b24.segments.resize(25);
    for (int i = 0; i <= 24; ++i) b24.segments[i] = i * tile;
    Rng rng(3031);
    b24.qkv.resize(std::size_t(b24.rows) * b24.row_stride);
    for (auto& x : b24.qkv) x = __float2bfloat16_rn(rng.gauss());
    b24.rope.resize(std::size_t(b24.rows) * 24);
    for (int i = 0; i < 24; ++i)
      std::copy(solo.rope.begin(), solo.rope.end(), b24.rope.begin() + std::size_t(i) * tile * 24);
    const int slot = 13;
    std::copy(solo.qkv.begin(), solo.qkv.end(), b24.qkv.begin() + std::size_t(slot * tile) * b24.row_stride);
    const auto out_b24 = run_gpu(b24);

    const std::size_t elems = std::size_t(tile) * 32 * 64;
    const bool exact = std::memcmp(out_solo.data(), out_b24.data() + slot * elems, elems * 2) == 0;
    std::printf("  VAE decoder tile %d of 24 bit-identical to solo: %s (hash=%016llx)\n", slot, exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_solo));
    check_or_die(exact, "VAE decoder 24-tile batch is NOT bit-identical to solo tile");
  }

  {
    const int seg_len = 960;
    auto solo = make_random_case(4040, seg_len, 16, 16, 72, false, flash::Norm::none, 0.f, 36, flash::Mask::full, {0, seg_len});
    const auto out_solo = run_gpu(solo);

    HostCase multi = solo;
    multi.segments = {0, 3672, 4632, 5592, 6552, 7512};
    multi.rows = 7512;
    Rng rng(4041);
    multi.qkv.resize(std::size_t(multi.rows) * multi.row_stride);
    for (auto& x : multi.qkv) x = __float2bfloat16_rn(rng.gauss());
    multi.rope.resize(std::size_t(multi.rows) * 36);
    for (auto& cs : multi.rope) cs = make_float2(1.f, 0.f);
    std::copy(solo.qkv.begin(), solo.qkv.end(), multi.qkv.begin() + std::size_t(4632) * multi.row_stride);
    std::copy(solo.rope.begin(), solo.rope.end(), multi.rope.begin() + std::size_t(4632) * 36);
    const auto out_multi = run_gpu(multi);

    const std::size_t elems = std::size_t(seg_len) * 16 * 72;
    const bool exact = std::memcmp(out_solo.data(), out_multi.data() + std::size_t(4632) * 16 * 72, elems * 2) == 0;
    std::printf("  Vision 960-row seg 2 of 5 bit-identical to solo: %s (hash=%016llx)\n", exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_solo));
    check_or_die(exact, "Vision segment isolation is NOT bit-identical");
  }
}

fs::path find_repo_root() {
  fs::path p = fs::current_path();
  for (int i = 0; i < 6; ++i) {
    if (fs::exists(p / "results/R3-TE")) return p;
    if (!p.has_parent_path()) break;
    p = p.parent_path();
  }
  return fs::current_path();
}

void test_golden_files() {
  const fs::path data_root = check::data_root();
  if (data_root.empty()) {
    std::printf("=== Golden files skipped (H3_DATA is not set) ===\n");
    return;
  }
  const fs::path gdir = data_root / "R3-TE/flash";
  const fs::path bar_path = find_repo_root() / "results/R3-TE/flash-errors-4090.json";
  if (!fs::exists(gdir) || !fs::exists(bar_path)) {
    std::printf("=== Golden files skipped (missing %s or %s) ===\n", parse::utf8_from_path(gdir).c_str(),
                parse::utf8_from_path(bar_path).c_str());
    return;
  }

  std::printf("=== Golden cases from %s (bars: %s) ===\n", parse::utf8_from_path(gdir).c_str(),
              parse::utf8_from_path(bar_path).c_str());
  json bars;
  {
    std::ifstream f(bar_path);
    f >> bars;
  }

  for (auto& [name, meta] : bars["cases"].items()) {
    const fs::path sf_path = gdir / (name + ".safetensors");
    if (!fs::exists(sf_path)) {
      std::printf("  [skip missing] %s\n", name.c_str());
      continue;
    }
    Safetensors sf(sf_path);
    HostCase c;
    c.rows = meta["rows"].get<int>();
    c.q_heads = meta["q_heads"].get<int>();
    c.kv_heads = meta["kv_heads"].get<int>();
    c.head_dim = meta["head_dim"].get<int>();
    const bool interleaved = meta.contains("head_stride") && meta["head_stride"].get<int>() == 3 * c.head_dim;
    c.row_stride = meta.value("row_stride", long(c.q_heads + 2 * c.kv_heads) * c.head_dim);
    c.head_stride = meta.value("head_stride", c.head_dim);
    c.k_offset = interleaved ? c.head_dim : long(c.q_heads) * c.head_dim;
    c.v_offset = interleaved ? 2 * c.head_dim : long(c.q_heads + c.kv_heads) * c.head_dim;
    const std::string nm = meta["norm"].get<std::string>();
    c.norm = (nm == "rms") ? flash::Norm::rms : (nm == "rms_weight" ? flash::Norm::rms_weight : flash::Norm::none);
    c.eps = meta["eps"].get<float>();
    c.rope_pairs = meta["rope_pairs"].get<int>();
    c.mask = (meta["mask"].get<std::string>() == "causal") ? flash::Mask::causal : flash::Mask::full;
    c.prefix_rows = meta.value("prefix_rows", 0);

    auto copy_bf16 = [&](const char* key) {
      const auto& t = sf.at(key);
      std::vector<__nv_bfloat16> out(t.bytes / 2);
      std::memcpy(out.data(), t.data, t.bytes);
      return out;
    };
    auto copy_f2 = [&](const char* key) {
      const auto& t = sf.at(key);
      std::vector<float2> out(t.bytes / sizeof(float2));
      std::memcpy(out.data(), t.data, t.bytes);
      return out;
    };
    c.qkv = copy_bf16("qkv");
    if (c.norm == flash::Norm::rms_weight) {
      c.q_norm = copy_bf16("q_norm");
      c.k_norm = copy_bf16("k_norm");
    }
    if (c.rope_pairs > 0) c.rope = copy_f2("rope");
    {
      const auto& ts = sf.at("segments");
      c.segments.resize(ts.bytes / 4);
      std::memcpy(c.segments.data(), ts.data, ts.bytes);
    }
    if (c.prefix_rows > 0) {
      c.prefix_qkv = copy_bf16("prefix_qkv");
      if (c.rope_pairs > 0) c.prefix_rope = copy_f2("prefix_rope");
    }

    const auto got = run_gpu(c);
    const auto& torc = sf.at("oracle");
    const auto* orc = reinterpret_cast<const float*>(torc.data);
    const auto err = per_head_rel_l2(got, orc, c.rows, c.q_heads, c.head_dim);
    const double ref_med = meta["sdpa_error"]["median"].get<double>();
    const double ref_max = meta["sdpa_error"]["max"].get<double>();
    const double med_bar = ref_med * 1.10 + 1e-6;
    const double max_bar = ref_max * 1.10 + 1e-6;
    const auto hash = fnv1a_bf16(got);
    std::printf("  %-18s med=%.5e (bar %.5e) max=%.5e (bar %.5e) hash=%016llx\n", name.c_str(), err.median, med_bar, err.max,
                max_bar, (unsigned long long)hash);
    check_or_die(std::isfinite(err.max) && err.median <= med_bar && err.max <= max_bar,
                 name + " exceeded reference SDPA error bar (+10%)");
  }
}

std::vector<double> run_fp64_oracle_f16(const std::vector<__half>& qkv, int rows, int heads, int D,
                                        long long row_stride, long long head_stride, long long k_offset,
                                        long long v_offset, flash::Norm norm, float eps,
                                        const std::vector<float2>& rope, int rope_pairs,
                                        const std::vector<std::int32_t>& segs) {
  const double scale = 1.0 / std::sqrt(double(D));
  std::vector<double> q64(std::size_t(rows) * heads * D), k64(std::size_t(rows) * heads * D),
      v64(std::size_t(rows) * heads * D), tmp(D);
  for (int r = 0; r < rows; ++r) {
    const float2* rp = rope.empty() ? nullptr : (rope.data() + std::size_t(r) * rope_pairs);
    for (int h = 0; h < heads; ++h) {
      const __half* pq = qkv.data() + std::size_t(r) * row_stride + std::size_t(h) * head_stride;
      for (int d = 0; d < D; ++d) tmp[d] = double(__half2float(pq[d]));
      oracle_prepare_vec(tmp, norm, nullptr, eps, rp, rope_pairs);
      std::copy(tmp.begin(), tmp.end(), q64.begin() + (std::size_t(r) * heads + h) * D);

      const __half* pk = pq + k_offset;
      for (int d = 0; d < D; ++d) tmp[d] = double(__half2float(pk[d]));
      oracle_prepare_vec(tmp, norm, nullptr, eps, rp, rope_pairs);
      std::copy(tmp.begin(), tmp.end(), k64.begin() + (std::size_t(r) * heads + h) * D);

      const __half* pv = pq + v_offset;
      for (int d = 0; d < D; ++d) v64[(std::size_t(r) * heads + h) * D + d] = double(__half2float(pv[d]));
    }
  }
  std::vector<double> out(std::size_t(rows) * heads * D, 0.0);
  for (std::size_t s = 0; s + 1 < segs.size(); ++s) {
    const int sb = segs[s], se = segs[s + 1], slen = se - sb;
    std::vector<double> scores(slen);
    for (int h = 0; h < heads; ++h) {
      for (int qi = 0; qi < slen; ++qi) {
        const double* qv = &q64[(std::size_t(sb + qi) * heads + h) * D];
        double peak = -INFINITY;
        for (int ki = 0; ki < slen; ++ki) {
          const double* kv = &k64[(std::size_t(sb + ki) * heads + h) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
          scores[ki] = dot * scale;
          peak = std::max(peak, scores[ki]);
        }
        double sum = 0.0;
        double* ov = &out[(std::size_t(sb + qi) * heads + h) * D];
        for (int ki = 0; ki < slen; ++ki) {
          const double w = std::exp(scores[ki] - peak);
          sum += w;
          const double* vv = &v64[(std::size_t(sb + ki) * heads + h) * D];
          for (int d = 0; d < D; ++d) ov[d] += w * vv[d];
        }
        for (int d = 0; d < D; ++d) ov[d] /= sum;
      }
    }
  }
  return out;
}

void test_fp16_fused_oracles(bool fast = false) {
  std::printf("=== FP16 fused D=64 oracle tests (S<=288 & S>288) ===\n");
  struct Fp16Spec {
    const char* name;
    int rows, heads, rope_pairs;
    flash::Norm norm;
    std::vector<std::int32_t> segs;
  };
  const std::vector<Fp16Spec> specs =
      fast ? std::vector<Fp16Spec>{{"fp16_img_vae_350_multi_cta", 350 + 131, 4, 16, flash::Norm::rms, {0, 350, 481}}}
           : std::vector<Fp16Spec>{
                 {"fp16_img_vae_261x4", 4 * 261, 16, 16, flash::Norm::rms, {0, 261, 522, 783, 1044}},
                 {"fp16_img_vae_350_multi_cta", 350 + 131, 8, 16, flash::Norm::rms, {0, 350, 481}},
                 {"fp16_noprep_261", 261, 8, 0, flash::Norm::none, {0, 261}},
             };
  for (const auto& sp : specs) {
    HostCase c = make_random_case(5050 + sp.rows, sp.rows, sp.heads, sp.heads, 64, true, sp.norm, 1e-5f,
                                  sp.rope_pairs, flash::Mask::full, sp.segs);
    Rng rng(7070 + std::uint64_t(sp.rows));
    std::vector<__half> qkv_h(c.qkv.size());
    for (std::size_t i = 0; i < qkv_h.size(); ++i) qkv_h[i] = __float2half_rn(rng.gauss());
    const auto oracle = run_fp64_oracle_f16(qkv_h, c.rows, c.q_heads, 64, c.row_stride, c.head_stride, c.k_offset,
                                            c.v_offset, c.norm, c.eps, c.rope, c.rope_pairs, c.segments);

    DevBuf<__half> d_qkv(qkv_h.size());
    d_qkv.upload(qkv_h.data(), qkv_h.size());
    DevBuf<float2> d_rope(c.rope.size());
    if (!c.rope.empty()) d_rope.upload(c.rope.data(), c.rope.size());
    DevBuf<std::int32_t> d_segs(c.segments.size());
    d_segs.upload(c.segments.data(), c.segments.size());
    DevBuf<__half> d_out(std::size_t(c.rows) * c.q_heads * 64);

    flash::Args a{};
    a.q = reinterpret_cast<__nv_bfloat16*>(d_qkv.ptr);
    a.k = reinterpret_cast<__nv_bfloat16*>(d_qkv.ptr + c.k_offset);
    a.v = reinterpret_cast<__nv_bfloat16*>(d_qkv.ptr + c.v_offset);
    a.row_stride = c.row_stride;
    a.head_stride = c.head_stride;
    a.rows = c.rows;
    a.q_heads = c.q_heads;
    a.kv_heads = c.kv_heads;
    a.head_dim = 64;
    a.norm = c.norm;
    a.eps = c.eps;
    a.rope = d_rope.ptr;
    a.rope_pairs = c.rope_pairs;
    a.mask = flash::Mask::full;
    a.dtype = flash::Dtype::fp16;
    a.segments = d_segs.ptr;
    a.segment_count = int(c.segments.size()) - 1;
    a.out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr);
    flash::attend(a, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> got_h(d_out.n);
    d_out.download(got_h.data(), got_h.size());
    const auto err = per_head_rel_l2(got_h, oracle.data(), c.rows, c.q_heads, 64);
    const auto p = test_gpu::compare_parity(got_h.data(), oracle.data(), oracle.size(), true);
    std::printf("  %-26s med=%.5e max=%.5e rms_ratio=%.4f bar=5.00e-03\n", sp.name, err.median, err.max, p.rms_ratio);
    check_or_die(std::isfinite(err.max) && err.max <= 5.0e-3 && p.rms_ratio >= 0.99 && p.rms_ratio <= 1.01,
                 std::string(sp.name) + " exceeded FP16->FP64 oracle bar");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_flash", [fast] {
    const auto facts = gpu::read(0);
    std::printf("GPU cc=%d sms=%d smem_per_sm=%zu KB\n", facts.cc, facts.sms, facts.smem_per_sm / 1024);

    test_builtin_oracles();
    test_fp16_fused_oracles(fast);
    if (!fast) {
      test_isolation_and_batch_identity();
      test_logit_bias();
      test_prefix_stride_and_prepare_only();
      test_golden_files();
    }
  });
}
