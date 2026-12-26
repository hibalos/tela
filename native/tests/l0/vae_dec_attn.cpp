#include "common/test_support.h"
#include "core/check.h"
#include "common/int8_oracle.h"
#include "kernels/flash/flash.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::vae;
using test_gpu::DeviceBuf;
using test_gpu::sz;

void prep_qk_f64(const __nv_bfloat16* src, const float2* rope_row, double* dst) {
  double ss = 0.0;
  for (int d = 0; d < k_dec_head_dim; ++d) {
    const double v = check::scalar_f64(src[d]);
    dst[d] = v;
    ss += v * v;
  }
  const double inv = 1.0 / std::sqrt(ss / double(k_dec_head_dim) + double(k_dec_eps));
  for (int d = 0; d < k_dec_head_dim; ++d) dst[d] *= inv;
  for (int j = 0; j < k_dec_rope_pairs; ++j) {
    const double c = double(rope_row[j].x), s = double(rope_row[j].y);
    const double x0 = dst[j], x1 = dst[j + k_dec_rope_pairs];
    dst[j] = x0 * c - x1 * s;
    dst[j + k_dec_rope_pairs] = x1 * c + x0 * s;
  }
}

std::vector<double> oracle_dec_attn_f64(const std::vector<__nv_bfloat16>& qkv, const std::vector<float2>& rope_one,
                                        int batch, int seq, const std::vector<int>& q_rows) {
  const double scale = 1.0 / std::sqrt(double(k_dec_head_dim));
  const int nq = int(q_rows.size());
  std::vector<double> out(sz(batch * nq, k_dec_dim), 0.0);
  std::vector<double> k_all(sz(seq, k_dec_head_dim)), qv(k_dec_head_dim), scores(sz(seq));
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < k_dec_heads; ++h) {
      for (int s = 0; s < seq; ++s) {
        const __nv_bfloat16* base =
            qkv.data() + sz(b * seq + s, k_dec_qkv_dim) + sz(h, 3 * k_dec_head_dim);
        prep_qk_f64(base + k_dec_head_dim, rope_one.data() + sz(s, k_dec_rope_pairs),
                    k_all.data() + sz(s, k_dec_head_dim));
      }
      for (int qi = 0; qi < nq; ++qi) {
        const int qr = q_rows[sz(qi)];
        const __nv_bfloat16* qbase =
            qkv.data() + sz(b * seq + qr, k_dec_qkv_dim) + sz(h, 3 * k_dec_head_dim);
        prep_qk_f64(qbase, rope_one.data() + sz(qr, k_dec_rope_pairs), qv.data());
        double mx = -1e300;
        for (int ks = 0; ks < seq; ++ks) {
          const double* kv = k_all.data() + sz(ks, k_dec_head_dim);
          double dot = 0.0;
          for (int d = 0; d < k_dec_head_dim; ++d) dot += qv[d] * kv[d];
          scores[sz(ks)] = dot * scale;
          mx = std::max(mx, scores[sz(ks)]);
        }
        double denom = 0.0;
        for (int ks = 0; ks < seq; ++ks) {
          scores[sz(ks)] = std::exp(scores[sz(ks)] - mx);
          denom += scores[sz(ks)];
        }
        double* dst = out.data() + sz(b * nq + qi, k_dec_dim) + sz(h, k_dec_head_dim);
        for (int ks = 0; ks < seq; ++ks) {
          const double w = scores[sz(ks)] / denom;
          const __nv_bfloat16* vb = qkv.data() + sz(b * seq + ks, k_dec_qkv_dim) + sz(h, 3 * k_dec_head_dim) +
                                    2 * k_dec_head_dim;
          for (int d = 0; d < k_dec_head_dim; ++d) dst[d] += w * check::scalar_f64(vb[d]);
        }
      }
    }
  }
  return out;
}

std::vector<double> dequant_dec_quant(const std::vector<std::uint8_t>& q_out, const std::vector<__half>& s_out,
                                      int s_out_stride, int batch, int seq, const std::vector<int>& q_rows) {
  const int nq = int(q_rows.size());
  std::vector<double> out(sz(batch * nq, k_dec_dim));
  std::vector<double> blk(k_dec_head_dim);
  for (int b = 0; b < batch; ++b) {
    for (int qi = 0; qi < nq; ++qi) {
      const int g_row = b * seq + q_rows[sz(qi)];
      const std::uint8_t* qrow = q_out.data() + sz(g_row, k_dec_dim / 2);
      for (int h = 0; h < k_dec_heads; ++h) {
        const double sf = check::scalar_f64(s_out[sz(h, s_out_stride) + sz(g_row)]);
        const std::uint8_t* qh = qrow + sz(h, k_dec_head_dim / 2);
        for (int d = 0; d < k_dec_head_dim; ++d) blk[sz(d)] = double(test_gpu::unpack_s4(qh[d >> 1], d & 1)) * sf;
        test_gpu::hadamard_f64(blk.data(), k_dec_head_dim);
        std::copy(blk.begin(), blk.end(), out.begin() + sz(b * nq + qi, k_dec_dim) + sz(h, k_dec_head_dim));
      }
    }
  }
  return out;
}

std::vector<__nv_bfloat16> gather_rows(const std::vector<__nv_bfloat16>& full, int batch, int seq,
                                       const std::vector<int>& q_rows) {
  const int nq = int(q_rows.size());
  std::vector<__nv_bfloat16> out(sz(batch * nq, k_dec_dim));
  for (int b = 0; b < batch; ++b)
    for (int qi = 0; qi < nq; ++qi) {
      const std::size_t src_off = sz(b * seq + q_rows[sz(qi)], k_dec_dim);
      const std::size_t dst_off = sz(b * nq + qi, k_dec_dim);
      std::copy_n(full.data() + src_off, sz(k_dec_dim), out.data() + dst_off);
    }
  return out;
}

struct DecOutputs {
  std::vector<__nv_bfloat16> bf16;
  std::vector<std::uint8_t> quant_codes;
  std::vector<__half> quant_scales;
  int scale_stride = 0;
};

DecOutputs run_dec_both(const std::vector<__nv_bfloat16>& qkv, const float2* rope_one, int batch, int seq,
                        cudaStream_t stream) {
  const int total_rows = batch * seq;
  const int s_stride = total_rows;
  DeviceBuf<__nv_bfloat16> d_qkv(qkv), d_bf16(sz(total_rows, k_dec_dim));
  DeviceBuf<std::uint8_t> d_qout(sz(total_rows, k_dec_dim / 2));
  DeviceBuf<__half> d_sout(sz(k_dec_heads, s_stride));
  DeviceBuf<std::byte> d_ws(dec_attn_workspace_bytes(batch, seq));
  launch_dec_attend_bf16(d_qkv.ptr, rope_one, batch, seq, d_ws.ptr, d_bf16.ptr, stream);
  launch_dec_attend_quant(d_qkv.ptr, rope_one, batch, seq, d_ws.ptr, d_qout.ptr, d_sout.ptr, s_stride, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return {d_bf16.download(), d_qout.download(), d_sout.download(), s_stride};
}

void verify_dec_attn(cudaStream_t stream) {
  constexpr int B = 4, T = 2, th = 4, tw = 4, S = T * th * tw + k_dec_suffix_tokens;
  oracle::Random rng(20261203ULL);
  std::vector<__nv_bfloat16> qkv(sz(B * S, k_dec_qkv_dim));
  for (auto& v : qkv) v = __float2bfloat16(float(rng.gaussian() * 0.5));

  DeviceBuf<float2> d_rope_one(sz(S, k_dec_rope_pairs));
  launch_build_rope(1, T, th, tw, d_rope_one.ptr, nullptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto rope_one = d_rope_one.download();

  std::vector<int> all_rows(sz(S));
  for (int i = 0; i < S; ++i) all_rows[sz(i)] = i;
  const auto ref = oracle_dec_attn_f64(qkv, rope_one, B, S, all_rows);
  const DecOutputs got = run_dec_both(qkv, d_rope_one.ptr, B, S, stream);

  const auto st_bf16 = test_gpu::compare_parity(got.bf16.data(), ref.data(), ref.size(), true);
  std::printf("vae_dec_attn_bf16  (B=%d S=%d): rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              B, S, st_bf16.rel_l2, st_bf16.max_abs, st_bf16.rms_ratio);
  check::require(st_bf16.rel_l2 <= 3.5e-2 && st_bf16.max_abs <= 6.0e-2 &&
                     st_bf16.rms_ratio >= 0.95 && st_bf16.rms_ratio <= 1.05,
                 "VAE decoder attention BF16 failed FP64 oracle");

  const auto deq_q = dequant_dec_quant(got.quant_codes, got.quant_scales, got.scale_stride, B, S, all_rows);
  const auto st_q = test_gpu::compare_parity(deq_q.data(), ref.data(), ref.size(), true);
  std::printf("vae_dec_attn_quant (B=%d S=%d): rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              B, S, st_q.rel_l2, st_q.max_abs, st_q.rms_ratio);
  check::require(st_q.rel_l2 <= 1.6e-1 && st_q.max_abs <= 1.5e-1 &&
                     st_q.rms_ratio >= 0.95 && st_q.rms_ratio <= 1.05,
                 "VAE decoder attention INT4 quant failed FP64 oracle");
}

void verify_dec_attn_quad_overflow(cudaStream_t stream) {
  constexpr int B = 1, S = 1024;
  oracle::Random rng(20261207ULL);
  std::vector<__nv_bfloat16> qkv(sz(B * S, k_dec_qkv_dim));
  for (int s = 0; s < S; ++s) {
    const bool lane0_key = (s & 7) < 2;
    const float tile_phase = (s < S / 2) ? 1.0f : -0.75f;
    const float lane_sign = lane0_key ? 1.0f : -0.6f;
    for (int h = 0; h < k_dec_heads; ++h) {
      __nv_bfloat16* base = qkv.data() + sz(s, k_dec_qkv_dim) + sz(h, 3 * k_dec_head_dim);
      for (int d = 0; d < k_dec_head_dim; ++d) {
        const float qv = (d < 32 ? 1.0f : 0.0f) + 0.05f * float(rng.gaussian());
        const float kv =
            (d < 32 ? (lane0_key ? 1.0f : 0.2f) : (lane0_key ? 0.0f : 1.0f)) + 0.05f * float(rng.gaussian());
        const float vv = (0.7f * tile_phase + 0.4f * lane_sign) * std::cos(0.19f * float(d) + 0.5f * float(h)) +
                         0.1f * float(rng.gaussian());
        base[d] = __float2bfloat16(qv);
        base[k_dec_head_dim + d] = __float2bfloat16(kv);
        base[2 * k_dec_head_dim + d] = __float2bfloat16(vv);
      }
    }
  }

  const std::vector<float2> rope_one(sz(S, k_dec_rope_pairs), make_float2(1.0f, 0.0f));
  const DeviceBuf<float2> d_rope(rope_one);
  std::vector<int> q_rows;
  for (int i = 0; i < 32; ++i) q_rows.push_back((i * S) / 32);
  const auto ref = oracle_dec_attn_f64(qkv, rope_one, B, S, q_rows);
  const DecOutputs got = run_dec_both(qkv, d_rope.ptr, B, S, stream);
  const auto bf16_sub = gather_rows(got.bf16, B, S, q_rows);
  const auto st = test_gpu::compare_parity(bf16_sub.data(), ref.data(), ref.size(), true);
  std::printf("vae_dec_attn_quad_asym (S=%d): rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              S, st.rel_l2, st.max_abs, st.rms_ratio);
  check::require(st.rel_l2 <= 2.5e-2 && st.max_abs <= 6.0e-2 && st.rms_ratio >= 0.95 && st.rms_ratio <= 1.05,
                 "VAE decoder attention quad-overflow drift exceeded tolerance");
}

void verify_dec_attn_coherent_v(cudaStream_t stream, int S = 4096) {
  constexpr int B = 1;
  oracle::Random rng(20261209ULL);
  std::vector<__nv_bfloat16> qkv(sz(B * S, k_dec_qkv_dim));
  for (int s = 0; s < S; ++s) {
    for (int h = 0; h < k_dec_heads; ++h) {
      __nv_bfloat16* base = qkv.data() + sz(s, k_dec_qkv_dim) + sz(h, 3 * k_dec_head_dim);
      for (int d = 0; d < k_dec_head_dim; ++d) {
        const float sign = (d & 1) ? -1.0f : 1.0f;
        base[d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        base[k_dec_head_dim + d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        base[2 * k_dec_head_dim + d] = __float2bfloat16(sign * 0.60f + 0.15f * float(rng.gaussian()));
      }
    }
  }

  const std::vector<float2> rope_one(sz(S, k_dec_rope_pairs), make_float2(1.0f, 0.0f));
  const DeviceBuf<float2> d_rope(rope_one);
  std::vector<int> q_rows;
  for (int i = 0; i < 16; ++i) q_rows.push_back((i * S) / 16);
  const auto ref = oracle_dec_attn_f64(qkv, rope_one, B, S, q_rows);
  const DecOutputs got = run_dec_both(qkv, d_rope.ptr, B, S, stream);

  const auto bf16_sub = gather_rows(got.bf16, B, S, q_rows);
  const auto st_bf = test_gpu::compare_parity(bf16_sub.data(), ref.data(), ref.size(), true);
  std::printf("vae_dec_attn_coherent_v_bf16  (S=%d): rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              S, st_bf.rel_l2, st_bf.max_abs, st_bf.rms_ratio);
  check::require(st_bf.rel_l2 <= 2.5e-2 && st_bf.max_abs <= 6.0e-2 && st_bf.rms_ratio >= 0.95 && st_bf.rms_ratio <= 1.05,
                 "VAE decoder BF16 coherent-V S=4096 drifted vs FP64 oracle");

  const auto deq_q = dequant_dec_quant(got.quant_codes, got.quant_scales, got.scale_stride, B, S, q_rows);
  const auto st_q = test_gpu::compare_parity(deq_q.data(), ref.data(), ref.size(), true);
  std::printf("vae_dec_attn_coherent_v_quant (S=%d): rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              S, st_q.rel_l2, st_q.max_abs, st_q.rms_ratio);
  check::require(st_q.rel_l2 <= 1.6e-1 && st_q.max_abs <= 2.5e-1 && st_q.rms_ratio >= 0.95 && st_q.rms_ratio <= 1.05,
                 "VAE decoder INT4 quant coherent-V S=4096 drifted vs FP64 oracle");
}

}

int main(int argc, char** argv) {
  return test_gpu::run("vae_dec_attn", [&] {
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    auto stream = gpu::Stream::create();
    verify_dec_attn(stream);
    verify_dec_attn_quad_overflow(stream);
    verify_dec_attn_coherent_v(stream, fast ? 512 : 4096);
  });
}
