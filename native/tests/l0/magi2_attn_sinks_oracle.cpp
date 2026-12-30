#include "common/l0_harness.h"
#include "core/capacity_host.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

std::vector<double> fp64_gqa_sinks_oracle(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                                          const std::vector<__nv_bfloat16>& v, int rows, int kv_rows, int heads,
                                          int kv_heads, const std::vector<float>* sinks, bool flip_sink_sign = false) {
  constexpr int D = attn::head_dim;
  const int group = heads / kv_heads;
  const double scale = 1.0 / std::sqrt(double(D));
  std::vector<double> out(sz(rows, heads * D), 0.0);
  std::vector<double> scores(static_cast<std::size_t>(kv_rows));

  for (int h = 0; h < heads; ++h) {
    const int kvh = h / group;
    const double sink_logit = sinks ? (flip_sink_sign ? -double((*sinks)[h]) : double((*sinks)[h]))
                                    : -std::numeric_limits<double>::infinity();
    for (int qi = 0; qi < rows; ++qi) {
      const __nv_bfloat16* qp = q.data() + (sz(qi, heads) + sz(h)) * D;
      double peak = sink_logit;
      for (int ki = 0; ki < kv_rows; ++ki) {
        const __nv_bfloat16* kp = k.data() + (sz(ki, kv_heads) + sz(kvh)) * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += to_f64(qp[d]) * to_f64(kp[d]);
        scores[static_cast<std::size_t>(ki)] = dot * scale;
        peak = std::max(peak, scores[static_cast<std::size_t>(ki)]);
      }
      double den = sinks ? std::exp(sink_logit - peak) : 0.0;
      double acc[D] = {};
      for (int ki = 0; ki < kv_rows; ++ki) {
        const double w = std::exp(scores[static_cast<std::size_t>(ki)] - peak);
        den += w;
        const __nv_bfloat16* vp = v.data() + (sz(ki, kv_heads) + sz(kvh)) * D;
        for (int d = 0; d < D; ++d) acc[d] += w * to_f64(vp[d]);
      }
      double* op = out.data() + (sz(qi, heads) + sz(h)) * D;
      const double inv = den > 0.0 ? (1.0 / den) : 0.0;
      for (int d = 0; d < D; ++d) op[d] = acc[d] * inv;
    }
  }
  return out;
}

void test_pick_dense_kernel_router_and_guards(cudaStream_t stream) {
  const attn::Device ampere{.sms = 82, .smem_per_sm = 100 << 10, .l2 = 6 << 20, .has_fp8 = false, .has_fp4 = false};
  const attn::Device ada{.sms = 128, .smem_per_sm = 100 << 10, .l2 = 72 << 20, .has_fp8 = true, .has_fp4 = false};
  const attn::Device blackwell{.sms = 170, .smem_per_sm = 100 << 10, .l2 = 96 << 20, .has_fp8 = true, .has_fp4 = true};

  float dummy_sink = 0.0f;
  attn::Args base{.rows = 64, .heads = 64, .path = attn::Path::mma_fp8, .kv_heads = 8, .sinks = &dummy_sink};

  require(attn::pick_dense_kernel(ada, attn::Args{.rows = 0, .heads = 64, .path = attn::Path::mma_fp8}) ==
              attn::DenseKernel::none,
          "rows==0 routes to none");
  require(attn::pick_dense_kernel(ada, attn::Args{.rows = 64, .heads = 64, .path = attn::Path::mma_fp8, .kv_heads = 7}) ==
              attn::DenseKernel::none,
          "non-divisible kv_heads routes to none");
  require(attn::pick_dense_kernel(ampere, base) == attn::DenseKernel::none,
          "Ampere fails closed on mma_fp8");
  attn::Args ampere_int8 = base;
  ampere_int8.path = attn::Path::mma_int8;
  require(attn::pick_dense_kernel(ampere, ampere_int8) == attn::DenseKernel::int8,
          "Ampere int8 GQA+sinks routes to int8");
  require(attn::pick_dense_kernel(ada, base) == attn::DenseKernel::fp8, "Ada fp8 GQA+sinks routes to fp8");
  require(attn::pick_dense_kernel(blackwell, base) == attn::DenseKernel::fp8,
          "Blackwell fp8 GQA+sinks bypasses TMA to dense fp8");
  require(attn::pick_dense_kernel(blackwell, attn::Args{.rows = 64, .heads = 64, .path = attn::Path::mma_fp8}) ==
              attn::DenseKernel::fp8_tma_120a,
          "Blackwell fp8 standard MHA uses TMA");
  attn::Args fp4_sinks = base;
  fp4_sinks.path = attn::Path::mma_fp4;
  require(attn::pick_dense_kernel(blackwell, fp4_sinks) == attn::DenseKernel::fp8,
          "Blackwell fp4 with sinks routes to dense fp8");
  require(attn::pick_dense_kernel(blackwell, attn::Args{.rows = 64, .heads = 64, .path = attn::Path::mma_fp4}) ==
              attn::DenseKernel::fp4_120a,
          "Blackwell fp4 without sinks uses fp4_120a");

  const std::size_t ws_mha = attn::workspace_bytes(attn::Path::mma_int8, 256, 64, 256, 64);
  const std::size_t ws_gqa = attn::workspace_bytes(attn::Path::mma_int8, 256, 64, 256, 8);
  require(ws_gqa * 4u < ws_mha, "workspace_bytes sizes K/V by kv_heads (no 8x bloat)");

  auto dummy = DeviceArray<__nv_bfloat16>::zeroed(128);
  attn::Args bad_s0{.rows = 0, .heads = 8, .path = attn::Path::mma_int8, .workspace = dummy.get(),
                    .workspace_bytes = 128, .out = dummy.get(), .q = dummy.get(), .k = dummy.get(), .v = dummy.get()};
  attn::Plan plan{.keys = attn::Keys::all, .rows = {.active_rows = 1}};
  require(!error_of([&] { attn::attend(bad_s0, plan, stream); }).empty(), "S=0 rejected");

  const attn::Source probe_src{.q = dummy.get(), .k = dummy.get(), .v = dummy.get(), .row_stride = 64 * 128,
                               .head_stride = 128, .input = attn::Input::normed, .queries = 64,
                               .kv_row_stride = 8 * 128};
  const attn::DenseOperands empty_ops{};
  const std::string fp4_sinks_err = error_of([&] {
    attn::run_dense(attn::Path::mma_fp4, probe_src, nullptr, 64, 64, empty_ops, attn::Shape{8, 3}, dummy.get(), stream,
                    0, 64, 8, &dummy_sink, false);
  });
  require(fp4_sinks_err.find("mma_fp4") != std::string::npos,
          "run_dense rejects mma_fp4 with sinks/GQA fail-closed");
}

void test_gqa_zero_q_and_no_sinks(Rng& rng, cudaStream_t stream) {
  constexpr int k_rows = 65;
  constexpr int k_heads = 64;
  constexpr int k_kv_heads = 8;
  constexpr int D = attn::head_dim;

  const gpu::Facts facts = gpu::read(0);
  const attn::Device dev = gpu::device(facts);
  std::vector<attn::Path> paths = {attn::Path::mma_int8_f16, attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);

  std::vector<__nv_bfloat16> q_h = randn_bf16(rng, sz(k_rows, k_heads * D), 0.7);
  for (int h = 0; h < k_heads; ++h) {
    std::fill_n(q_h.data() + sz(h, D), D, __float2bfloat16_rn(0.0f));
    std::fill_n(q_h.data() + (sz(k_rows - 1, k_heads) + sz(h)) * D, D, __float2bfloat16_rn(0.0f));
  }
  std::vector<__nv_bfloat16> k_h = randn_bf16(rng, sz(k_rows, k_kv_heads * D), 0.7);
  std::vector<__nv_bfloat16> v_h = randn_bf16(rng, sz(k_rows, k_kv_heads * D), 0.7);
  for (std::size_t i = 0; i < k_h.size(); ++i) {
    k_h[i] = __float2bfloat16_rn(float(to_f64(k_h[i]) + 0.8));
    v_h[i] = __float2bfloat16_rn(float(to_f64(v_h[i]) - 0.5));
  }
  const std::vector<float> sinks_h(k_heads, 0.25f);

  const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
  const DeviceArray<float> sinks_d(sinks_h);
  auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(k_rows, k_heads * D));

  const std::vector<double> ref_sinks =
      fp64_gqa_sinks_oracle(q_h, k_h, v_h, k_rows, k_rows, k_heads, k_kv_heads, &sinks_h);
  const std::vector<double> ref_no_sinks =
      fp64_gqa_sinks_oracle(q_h, k_h, v_h, k_rows, k_rows, k_heads, k_kv_heads, nullptr);

  for (attn::Path path : paths) {
    const std::size_t ws_bytes = attn::workspace_bytes(path, k_rows, k_heads, k_rows, k_kv_heads);
    auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);
    const double rel_bar = (path == attn::Path::mma_fp8) ? 2.5e-2 : 5e-3;
    const double abs_bar = (path == attn::Path::mma_fp8) ? 8e-2 : 3e-2;
    const double cos_bar = (path == attn::Path::mma_fp8) ? 0.9995 : 0.9999;

    auto run_case = [&](const float* sinks_ptr, bool center_v, const std::vector<double>& ref, const char* label) {
      attn::Args args{};
      args.rows = k_rows;
      args.heads = k_heads;
      args.device = dev;
      args.path = path;
      args.workspace = ws_d.get();
      args.workspace_bytes = ws_bytes;
      args.out = out_d.get();
      args.q = q_d.get();
      args.k = k_d.get();
      args.v = v_d.get();
      args.kv_rows = k_rows;
      args.kv_heads = k_kv_heads;
      args.sinks = sinks_ptr;
      args.center_v = center_v;
      const attn::Plan plan{.keys = attn::Keys::all, .rows = {.active_rows = k_rows}};
      out_d.poison_nan(stream);
      attn::attend(args, plan, stream);
      gpu::sync_download(stream);
      out_d.check_guards(label);
      const std::vector<__nv_bfloat16> got = out_d.download();
      for (__nv_bfloat16 val : got) require(std::isfinite(__bfloat162float(val)), std::string(label) + " finite");
      const double rl2 = rel_l2(got, ref);
      const double mabs = max_abs(got, ref);
      const double cos_sim = cosine(got, ref);
      require(rl2 <= rel_bar && mabs <= abs_bar && cos_sim >= cos_bar,
              std::string(label) + " path=" + std::to_string(int(path)) + " rel_l2=" + std::to_string(rl2) +
                  " max_abs=" + std::to_string(mabs) + " cos=" + std::to_string(cos_sim));
    };

    run_case(sinks_d.get(), false, ref_sinks, "gqa_zero_q_with_sinks");
    run_case(nullptr, true, ref_no_sinks, "gqa_no_sinks_center_v_on");
    run_case(nullptr, false, ref_no_sinks, "gqa_no_sinks_center_v_off");
  }
}

void test_gqa_sinks_oracles(Rng& rng, cudaStream_t stream) {
  constexpr int k_heads = 64;
  constexpr int k_kv_heads = 8;
  constexpr int D = attn::head_dim;

  const gpu::Facts facts = gpu::read(0);
  const attn::Device dev = gpu::device(facts);

  std::vector<attn::Path> paths = {attn::Path::mma_int8_f16, attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);

  const int seq_lens[] = {1, 7, 17, 31, 33, 63, 65, 129, 257};
  const float sink_modes[] = {-20.0f, 0.0f, 20.0f};

  for (int rows : seq_lens) {
    const std::vector<__nv_bfloat16> q_h = randn_bf16(rng, sz(rows, k_heads * D), 0.7);
    std::vector<__nv_bfloat16> k_h = randn_bf16(rng, sz(rows, k_kv_heads * D), 0.7);
    std::vector<__nv_bfloat16> v_h = randn_bf16(rng, sz(rows, k_kv_heads * D), 0.7);
    for (std::size_t i = 0; i < k_h.size(); ++i) {
      k_h[i] = __float2bfloat16_rn(float(to_f64(k_h[i]) + 0.8));
      v_h[i] = __float2bfloat16_rn(float(to_f64(v_h[i]) - 0.5));
    }

    const DeviceArray<__nv_bfloat16> q_d(q_h);
    const DeviceArray<__nv_bfloat16> k_d(k_h);
    const DeviceArray<__nv_bfloat16> v_d(v_h);
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, k_heads * D));

    for (float sink_val : sink_modes) {
      std::vector<float> sinks_h(k_heads, sink_val);
      if (sink_val == 0.0f) {
        for (int h = 0; h < k_heads; ++h) sinks_h[static_cast<std::size_t>(h)] = -2.0f + 0.08f * float(h);
      }
      const DeviceArray<float> sinks_d(sinks_h);
      const std::vector<double> ref = fp64_gqa_sinks_oracle(q_h, k_h, v_h, rows, rows, k_heads, k_kv_heads, &sinks_h);

      for (attn::Path path : paths) {
        const std::size_t ws_bytes = attn::workspace_bytes(path, rows, k_heads, rows, k_kv_heads);
        auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);

        attn::Args args{};
        args.rows = rows;
        args.heads = k_heads;
        args.device = dev;
        args.path = path;
        args.workspace = ws_d.get();
        args.workspace_bytes = ws_bytes;
        args.out = out_d.get();
        args.q = q_d.get();
        args.k = k_d.get();
        args.v = v_d.get();
        args.kv_rows = rows;
        args.kv_heads = k_kv_heads;
        args.sinks = sinks_d.get();
        args.center_v = false;
        const attn::Plan plan{.keys = attn::Keys::all, .rows = {.active_rows = rows}};

        out_d.poison_nan(stream);
        attn::attend(args, plan, stream);
        gpu::sync_download(stream);
        out_d.check_guards("magi2_attn_sinks");
        const std::vector<__nv_bfloat16> got = out_d.download();

        const double mabs = max_abs(got, ref);
        const double rl2 = rel_l2(got, ref);
        const double cos_sim = cosine(got, ref);
        if (sink_val >= 19.0f) {
          require(mabs <= 3e-2, "sink=+20 max_abs near zero");
        } else {
          // FP8 E4M3 has 3 mantissa bits on Q/K/P/V (matching ideogram4_attn_d256.cpp: max_abs < 0.08, cos >= 0.999).
          const double rel_bar = (path == attn::Path::mma_fp8) ? 2.5e-2 : 5e-3;
          const double abs_bar = (path == attn::Path::mma_fp8) ? 8e-2 : 3e-2;
          const double cos_bar = (path == attn::Path::mma_fp8) ? 0.9995 : 0.9999;
          require(rl2 <= rel_bar && mabs <= abs_bar && cos_sim >= cos_bar,
                  "GQA+sinks oracle failed at rows=" + std::to_string(rows) + " path=" + std::to_string(int(path)) +
                      " rel_l2=" + std::to_string(rl2) + " max_abs=" + std::to_string(mabs) +
                      " cos=" + std::to_string(cos_sim));
        }

        if (rows == 65 && sink_val == 0.0f && path == paths.back()) {
          verify_graph_capture_parity(stream, [&] { attn::attend(args, plan, stream); }, out_d, [] {});
          const std::vector<double> bad_ref =
              fp64_gqa_sinks_oracle(q_h, k_h, v_h, rows, rows, k_heads, k_kv_heads, &sinks_h, true);
          require(rel_l2(got, bad_ref) > 0.05, "mutation kill-proof: flipping sink sign must fail >10x");
        }
      }
    }
  }
}

void test_blackwell_fallback_note_if_supported(Rng& rng, cudaStream_t stream) {
  const gpu::Facts facts = gpu::read(0);
  if (!facts.has_fp4) return;
  constexpr int rows = 64;
  constexpr int heads = 64;
  constexpr int kv_heads = 8;
  constexpr int D = attn::head_dim;

  const auto q_h = randn_bf16(rng, sz(rows, heads * D), 0.7);
  const auto k_h = randn_bf16(rng, sz(rows, kv_heads * D), 0.7);
  const auto v_h = randn_bf16(rng, sz(rows, kv_heads * D), 0.7);
  const std::vector<float> sinks_h(heads, 0.5f);
  const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
  const DeviceArray<float> sinks_d(sinks_h);
  auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, heads * D));
  const std::size_t ws_bytes = attn::workspace_bytes(attn::Path::mma_fp4, rows, heads, rows, kv_heads);
  auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);

  perf::RunScope scope;
  attn::Args args{};
  args.rows = rows;
  args.heads = heads;
  args.device = gpu::device(facts);
  args.path = attn::Path::mma_fp4;
  args.workspace = ws_d.get();
  args.workspace_bytes = ws_bytes;
  args.out = out_d.get();
  args.q = q_d.get();
  args.k = k_d.get();
  args.v = v_d.get();
  args.kv_rows = rows;
  args.kv_heads = kv_heads;
  args.sinks = sinks_d.get();
  args.center_v = false;
  const attn::Plan plan{.keys = attn::Keys::all, .rows = {.active_rows = rows}};

  attn::attend(args, plan, stream);
  attn::attend(args, plan, stream);
  gpu::sync_download(stream);
  const std::size_t count = perf::state().snapshot().note_count("attn_sinks_fp8_fallback");
  require(count == 1u, "Blackwell fp4+sinks fallback note latched exactly once");
}

}  // namespace

int main() {
  return run_gpu("magi2_attn_sinks_oracle", [] {
    VramScope vram;
    auto stream = gpu::Stream::create();
    Rng rng(0xA774514CULL);
    test_pick_dense_kernel_router_and_guards(stream);
    test_gqa_zero_q_and_no_sinks(rng, stream);
    test_gqa_sinks_oracles(rng, stream);
    test_blackwell_fallback_note_if_supported(rng, stream);
    stream.reset();
    vram.check_clean("magi2_attn_sinks_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}
