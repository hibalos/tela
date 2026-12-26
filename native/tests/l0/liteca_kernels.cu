#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "kernels/norm/norm.h"
#include "models/common/liteca.h"
#include "models/h3/dit_liteca.h"
#include "models/h3/kernels/liteca_gate.h"
#include "common/bf16_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace tela;
using namespace tela::liteca;

float rand_unit(std::uint64_t& s) noexcept {
  s = s * 6364136223846793005ULL + 1442695040888963407ULL;
  return float(int((s >> 33) & 0x7fffffff) % 2001 - 1000) * 0.001f;
}

void test_liteca_fp32_accum_100mod(cudaStream_t stream) {
  constexpr int k_mods = 100;
  constexpr int k_a_rows = 32;
  constexpr int k_v_rows = 48;
  constexpr int k_m_va = k_a_rows + k_v_rows;
  constexpr int k_hidden = 5376;
  constexpr int k_rank = 3;
  constexpr std::size_t k_elems = std::size_t(k_m_va) * k_hidden;

  std::uint64_t rng = 0x123456789abcdef0ULL;
  std::vector<__nv_bfloat16> h_in(k_elems), h_out(k_elems);
  for (std::size_t i = 0; i < k_elems; ++i) {
    h_in[i] = __float2bfloat16_rn(rand_unit(rng));
    h_out[i] = __float2bfloat16_rn(rand_unit(rng));
  }

  std::vector<__nv_bfloat16> w_all(std::size_t(k_mods) * k_rank * 2 * k_hidden);
  for (auto& v : w_all) v = __float2bfloat16_rn(rand_unit(rng) * 0.1f);

  std::vector<__nv_bfloat16> y_mod(k_elems);
  std::vector<double> accum_oracle(std::size_t(k_rank) * k_elems, 0.0);

  Arena arena;
  const std::size_t y_bytes = k_elems * sizeof(__nv_bfloat16);
  const std::size_t w_bytes = w_all.size() * sizeof(__nv_bfloat16);
  const std::size_t acc_bytes = std::size_t(k_rank) * k_elems * sizeof(float);
  arena.resize(w_bytes + 4 * y_bytes + 2 * std::size_t(k_rank) * y_bytes + acc_bytes + (1ull << 20));
  Bump b = Bump::over(arena.at(0), arena.capacity());
  auto* d_w = b.alloc<__nv_bfloat16>(w_all.size(), 256);
  auto* d_y = b.alloc<__nv_bfloat16>(k_elems, 256);
  auto* d_h_in = b.alloc<__nv_bfloat16>(k_elems, 256);
  auto* d_h_out = b.alloc<__nv_bfloat16>(k_elems, 256);
  auto* d_res = b.alloc<__nv_bfloat16>(k_elems, 256);
  auto* d_banks = b.alloc<__nv_bfloat16>(std::size_t(k_rank) * k_elems, 256);
  auto* d_skip_out = b.alloc<__nv_bfloat16>(k_elems, 256);
  auto* d_acc = b.alloc<float>(std::size_t(k_rank) * k_elems, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_w, w_all.data(), w_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h_in, h_in.data(), y_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h_out, h_out.data(), y_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(d_acc, 0, acc_bytes, stream));

  ModalityLayout ml{};
  ml.slices[0] = {0, k_a_rows, 1};
  ml.slices[1] = {k_a_rows, k_m_va, 0};
  ml.count = 2;
  ml.num_modalities = 2;
  for (int m = 0; m < k_mods; ++m) {
    for (std::size_t i = 0; i < k_elems; ++i) y_mod[i] = __float2bfloat16_rn(rand_unit(rng) * 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_y, y_mod.data(), y_bytes, cudaMemcpyHostToDevice, stream));
    accum_banks_f32(d_y, d_w + std::size_t(m) * k_rank * 2 * k_hidden, d_acc, k_m_va, ml, k_hidden, k_rank, stream);

    for (int r = 0; r < k_m_va; ++r) {
      const int mod = (r < k_a_rows) ? 1 : 0;
      for (int k = 0; k < k_rank; ++k) {
        const __nv_bfloat16* wm = w_all.data() + ((std::size_t(m) * k_rank + k) * 2 + mod) * k_hidden;
        double* dst = accum_oracle.data() + (std::size_t(k) * k_m_va + r) * k_hidden;
        const __nv_bfloat16* yr = y_mod.data() + std::size_t(r) * k_hidden;
        for (int d = 0; d < k_hidden; ++d) dst[d] += double(__bfloat162float(yr[d])) * double(__bfloat162float(wm[d]));
      }
    }
  }

  residual_diff_bf16(d_h_out, d_h_in, d_res, k_elems, stream);
  norm::f32_to_bf16(d_acc, d_banks, std::size_t(k_rank) * k_elems, stream);

  SkipArgs args{};
  args.history = 1;
  args.k_rank = k_rank;
  args.res[0] = d_res;
  args.banks[0] = d_banks;
  args.a[0] = 1.0f;
  args.b[0][0] = 0.35f;
  args.b[0][1] = -0.25f;
  args.b[0][2] = 0.15f;
  reconstruct_skip_bf16(d_h_in, args, d_skip_out, k_elems, stream);

  std::vector<__nv_bfloat16> got_skip(k_elems);
  CUDA_CHECK(cudaMemcpyAsync(got_skip.data(), d_skip_out, y_bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < k_elems; ++i) {
    const double res_d = double(__bfloat162float(h_out[i])) - double(__bfloat162float(h_in[i]));
    double ref = double(__bfloat162float(h_in[i])) + double(args.a[0]) * res_d;
    for (int k = 0; k < k_rank; ++k) ref += double(args.b[0][k]) * accum_oracle[std::size_t(k) * k_elems + i];
    const double diff = double(__bfloat162float(got_skip[i])) - ref;
    err2 += diff * diff;
    ref2 += ref * ref;
  }
  const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
  check::require(rel_l2 < 5e-3, "100-mod FP32 accum + BF16 skip rel_l2 too high: " + std::to_string(rel_l2));
}

void test_liteca_fused_gate_add_accum(cudaStream_t stream) {
  constexpr int k_text = 16;
  constexpr int k_a_rows = 24;
  constexpr int k_v_rows = 32;
  constexpr int k_tail = 8;
  constexpr int k_total = k_text + k_a_rows + k_v_rows + k_tail;
  constexpr int k_m_va = k_a_rows + k_v_rows;
  constexpr int k_hidden = 5376;
  constexpr int k_rank = 3;
  constexpr int k_stride = 6 * k_hidden;
  constexpr std::size_t k_full_elems = std::size_t(k_total) * k_hidden;
  constexpr std::size_t k_va_elems = std::size_t(k_m_va) * k_hidden;

  std::uint64_t rng = 0x55aa55aa11223344ULL;
  std::vector<__nv_bfloat16> h0(k_full_elems), y(k_full_elems);
  for (auto& v : h0) v = __float2bfloat16_rn(rand_unit(rng));
  for (auto& v : y) v = __float2bfloat16_rn(rand_unit(rng) * 0.5f);
  std::vector<float> gate_tbl(std::size_t(3) * k_stride);
  for (auto& v : gate_tbl) v = rand_unit(rng);
  std::vector<__nv_bfloat16> w_mod(std::size_t(k_rank) * 2 * k_hidden);
  for (auto& v : w_mod) v = __float2bfloat16_rn(rand_unit(rng) * 0.2f);
  const std::vector<norm::Range> ranges = {
      {0, k_text, 1},
      {k_text, k_text + k_a_rows, 2},
      {k_text + k_a_rows, k_total, 0},
  };

  Arena arena;
  arena.resize(std::size_t(16) << 20);
  Bump b = Bump::over(arena.at(0), arena.capacity());
  auto* d_h_ref = b.alloc<__nv_bfloat16>(k_full_elems, 256);
  auto* d_h_fused = b.alloc<__nv_bfloat16>(k_full_elems, 256);
  auto* d_y = b.alloc<__nv_bfloat16>(k_full_elems, 256);
  auto* d_gate = b.alloc<float>(gate_tbl.size(), 256);
  auto* d_ranges = b.alloc<norm::Range>(ranges.size(), 256);
  auto* d_w = b.alloc<__nv_bfloat16>(w_mod.size(), 256);
  auto* d_acc_ref = b.alloc<float>(std::size_t(k_rank) * k_va_elems, 256);
  auto* d_acc_fused = b.alloc<float>(std::size_t(k_rank) * k_va_elems, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_h_ref, h0.data(), k_full_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_h_fused, h0.data(), k_full_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_y, y.data(), k_full_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_gate, gate_tbl.data(), gate_tbl.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_ranges, ranges.data(), ranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_w, w_mod.data(), w_mod.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(d_acc_ref, 0, std::size_t(k_rank) * k_va_elems * sizeof(float), stream));
  CUDA_CHECK(cudaMemsetAsync(d_acc_fused, 0, std::size_t(k_rank) * k_va_elems * sizeof(float), stream));

  ModalityLayout ml{};
  ml.slices[0] = {0, k_a_rows, 1};
  ml.slices[1] = {k_a_rows, k_m_va, 0};
  ml.count = 2;
  ml.num_modalities = 2;
  norm::gate(d_h_ref, d_y, d_gate, k_stride, d_ranges, int(ranges.size()), k_hidden, stream);
  accum_banks_f32(d_y + std::size_t(k_text) * k_hidden, d_w, d_acc_ref, k_m_va, ml, k_hidden, k_rank, stream);
  model::gate_add_accum_f32(d_h_fused, d_y, d_gate, k_stride, d_ranges, int(ranges.size()), nullptr, k_total, d_w,
                            d_acc_fused, k_text, k_m_va, ml, k_hidden, k_rank, stream);

  std::vector<__nv_bfloat16> h_ref(k_full_elems), h_fused(k_full_elems);
  std::vector<float> a_ref(std::size_t(k_rank) * k_va_elems), a_fused(std::size_t(k_rank) * k_va_elems);
  CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_h_ref, k_full_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_fused.data(), d_h_fused, k_full_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(a_ref.data(), d_acc_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(a_fused.data(), d_acc_fused, a_fused.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  check::require(std::memcmp(h_ref.data(), h_fused.data(), k_full_elems * sizeof(__nv_bfloat16)) == 0,
                 "fused gate_add_accum_f32 must be bit-exact with norm::gate on h");
  check::require(std::memcmp(a_ref.data(), a_fused.data(), a_ref.size() * sizeof(float)) == 0,
                 "fused gate_add_accum_f32 must be bit-exact with accum_banks_f32 on accum");
}

void test_liteca_jvp_fd(cudaStream_t stream) {
  constexpr int k_rows = 16;
  constexpr int k_hidden = 512;
  constexpr int k_out = 96;
  constexpr float k_eps = 1e-5f;

  std::uint64_t rng = 0xfedcba9876543210ULL;
  std::vector<float> h_s(std::size_t(k_rows) * k_hidden);
  std::vector<float> v_s(std::size_t(k_rows) * k_hidden);
  std::vector<__nv_bfloat16> norm_w(k_hidden);
  std::vector<float> scale(k_hidden);
  std::vector<__nv_bfloat16> head_w(std::size_t(k_out) * k_hidden);

  for (auto& x : h_s) x = rand_unit(rng);
  for (auto& x : v_s) x = rand_unit(rng) * 0.5f;
  for (auto& x : norm_w) x = __float2bfloat16_rn(1.0f + 0.2f * rand_unit(rng));
  for (auto& x : scale) x = 0.3f * rand_unit(rng);
  for (auto& x : head_w) x = __float2bfloat16_rn(0.1f * rand_unit(rng));

  Arena arena;
  arena.resize(std::size_t(8) << 20);
  Bump b = Bump::over(arena.at(0), arena.capacity());
  auto* d_h = b.alloc<float>(h_s.size(), 256);
  auto* d_v = b.alloc<float>(v_s.size(), 256);
  auto* d_nw = b.alloc<__nv_bfloat16>(norm_w.size(), 256);
  auto* d_sc = b.alloc<float>(scale.size(), 256);
  auto* d_hw = b.alloc<__nv_bfloat16>(head_w.size(), 256);
  auto* d_out = b.alloc<float>(std::size_t(k_rows) * k_out, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_h, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_v, v_s.data(), v_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_nw, norm_w.data(), norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_sc, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_hw, head_w.data(), head_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  auto run_jvp_case = [&](HeadNorm norm_kind, bool has_nw, bool has_sc, const char* label) {
    CUDA_CHECK(cudaMemcpyAsync(d_v, v_s.data(), v_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    norm_adaln_jvp_f32(norm_kind, d_h, d_v, has_nw ? d_nw : nullptr, has_sc ? d_sc : nullptr, k_eps, k_rows, k_hidden,
                       stream);
    project_jvp_f32(d_v, d_hw, d_out, k_rows, k_hidden, k_out, stream);

    std::vector<float> got(std::size_t(k_rows) * k_out);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    auto eval_head = [&](int r, double delta) {
      std::vector<double> u(k_hidden), z(k_hidden);
      double mean = 0.0;
      for (int d = 0; d < k_hidden; ++d) {
        u[std::size_t(d)] =
            double(h_s[std::size_t(r) * k_hidden + d]) + delta * double(v_s[std::size_t(r) * k_hidden + d]);
        mean += u[std::size_t(d)];
      }
      mean = (norm_kind == HeadNorm::layer) ? (mean / double(k_hidden)) : 0.0;
      double ss = 0.0;
      for (int d = 0; d < k_hidden; ++d) {
        u[std::size_t(d)] -= mean;
        ss += u[std::size_t(d)] * u[std::size_t(d)];
      }
      const double s = 1.0 / std::sqrt(ss / double(k_hidden) + double(k_eps));
      for (int d = 0; d < k_hidden; ++d) {
        const double nw = has_nw ? double(__bfloat162float(norm_w[std::size_t(d)])) : 1.0;
        const double sc = has_sc ? (1.0 + double(scale[std::size_t(d)])) : 1.0;
        z[std::size_t(d)] = u[std::size_t(d)] * s * nw * sc;
      }
      std::vector<double> out(k_out, 0.0);
      for (int c = 0; c < k_out; ++c) {
        double acc = 0.0;
        for (int d = 0; d < k_hidden; ++d)
          acc += double(__bfloat162float(head_w[std::size_t(c) * k_hidden + d])) * z[std::size_t(d)];
        out[std::size_t(c)] = acc;
      }
      return out;
    };

    constexpr double k_delta = 1e-5;
    double max_abs = 0.0;
    for (int r = 0; r < k_rows; ++r) {
      const auto fp = eval_head(r, k_delta);
      const auto fm = eval_head(r, -k_delta);
      for (int c = 0; c < k_out; ++c) {
        const double fd = (fp[std::size_t(c)] - fm[std::size_t(c)]) / (2.0 * k_delta);
        max_abs = std::max(max_abs, std::fabs(double(got[std::size_t(r) * k_out + c]) - fd));
      }
    }
    check::require(max_abs < 1e-3, std::string(label) + " JVP FD mismatch: " + std::to_string(max_abs));
  };
  run_jvp_case(HeadNorm::rms, true, true, "rmsnorm+affine+scale");
  run_jvp_case(HeadNorm::layer, false, true, "layernorm+no_affine+scale");
  run_jvp_case(HeadNorm::layer, true, false, "layernorm+affine+no_scale");
}

void test_liteca_streamed_basis(cudaStream_t stream) {
  model::Model m;
  constexpr std::size_t k_adaln_elems = std::size_t(6) * model::modalities * model::hidden * model::curve_dim;
  constexpr std::size_t k_adaln_bytes = k_adaln_elems * sizeof(__nv_bfloat16);
  constexpr std::size_t k_curve_bytes = std::size_t(model::curve_rows) * model::curve_dim * sizeof(float);

  const std::size_t gran = m.heap.ensure_granularity();
  const std::size_t blk_gran = ((k_adaln_bytes + gran - 1) / gran) * gran;
  const std::size_t total_heap = std::size_t(model::block_count) * blk_gran + k_curve_bytes + 4 * gran;
  m.heap.reserve(total_heap);
  m.heap.reserve_host(total_heap);
  m.branch_heap.reserve(blk_gran + 2 * gran);
  m.branch_heap.reserve_host(blk_gran + 2 * gran);

  std::vector<float> curve_h(std::size_t(model::curve_rows) * model::curve_dim);
  for (int r = 0; r < model::curve_rows; ++r) {
    const float t = float(r) / float(model::curve_rows - 1);
    for (int c = 0; c < model::curve_dim; ++c)
      curve_h[std::size_t(r) * model::curve_dim + c] = std::sin(float(c + 1) * 3.14159f * t);
  }
  void* curve_dev = m.heap.alloc(k_curve_bytes, 256);
  CUDA_CHECK(cudaMemcpyAsync(curve_dev, curve_h.data(), k_curve_bytes, cudaMemcpyHostToDevice, stream));
  m.weights.curve_table = static_cast<const float*>(curve_dev);
  m.heap.align_granularity();
  m.weights.non_block_bytes = m.heap.used();

  std::vector<__nv_bfloat16> adaln_base(k_adaln_elems, __float2bfloat16_rn(0.05f));
  std::vector<__nv_bfloat16> adaln_branch(k_adaln_elems, __float2bfloat16_rn(0.15f));
  for (int blk = 0; blk < model::block_count; ++blk) {
    m.heap.align_granularity();
    m.weights.block_offset[std::size_t(blk)] = m.heap.used();
    void* ptr = m.heap.alloc(k_adaln_bytes, 256);
    CUDA_CHECK(cudaMemcpyAsync(ptr, adaln_base.data(), k_adaln_bytes, cudaMemcpyHostToDevice, stream));
    m.weights.blocks[std::size_t(blk)].adaln = static_cast<const __nv_bfloat16*>(ptr);
    m.weights.blocks[std::size_t(blk)].base_adaln = m.weights.blocks[std::size_t(blk)].adaln;
    m.weights.block_bytes[std::size_t(blk)] = k_adaln_bytes;
  }
  m.heap.align_granularity();

  void* br_ptr = m.branch_heap.alloc(k_adaln_bytes, 256);
  CUDA_CHECK(cudaMemcpyAsync(br_ptr, adaln_branch.data(), k_adaln_bytes, cudaMemcpyHostToDevice, stream));
  m.weights.blocks[1].adaln = static_cast<const __nv_bfloat16*>(br_ptr);
  gpu::sync_setup(stream);

  const std::size_t keep = m.weights.block_offset[2];
  m.heap.set_resident(keep, stream, HostPin::unpinned);
  m.resident_blocks = 2;

  std::vector<__nv_bfloat16> read_br(k_adaln_elems), read_unmapped(k_adaln_elems);
  model::read_model_tensor_to_host(m, m.weights.blocks[1].adaln, k_adaln_bytes, read_br.data(), nullptr, stream);
  model::read_model_tensor_to_host(m, m.weights.blocks[40].adaln, k_adaln_bytes, read_unmapped.data(), nullptr, stream);
  check::require(std::fabs(__bfloat162float(read_br[0]) - 0.15f) < 1e-3f,
                 "heap-aware reader must read :branch adaln from branch_heap");
  check::require(std::fabs(__bfloat162float(read_unmapped[0]) - 0.05f) < 1e-3f,
                 "heap-aware reader must read streamed block adaln from host shadow without touching unmapped VA");

  model::Request req;
  req.sigmas.resize(13);
  for (int i = 0; i <= 12; ++i) req.sigmas[std::size_t(i)] = float(12 - i) / 12.f;
  req.shift_video = model::shift_video;
  req.shift_audio = model::shift_audio;
  const liteca::Basis basis = model::build_h3_basis(m, req, 3, true, stream);
  check::require(basis.live_rank >= 1 && basis.weights_bf16.size() == std::size_t(100) * 3 * 2 * model::hidden,
                 "build_h3_basis must succeed with resident_blocks < 50 and :branch LoRA");

  plan::Settings s_off, s_lc;
  s_lc.step_cache = plan::StepCache::liteca;
  const model::FitEstimate f_off = model::estimate_fit(m, 4096, 64, 0, 0, 1 << 18, 25, s_off, false);
  const model::FitEstimate f_lc = model::estimate_fit(m, 4096, 64, 0, 0, 1 << 18, 25, s_lc, false);
  check::require(f_lc.peak_bytes > f_off.peak_bytes, "estimate_fit must include LiteCa VRAM footprint");
}

}

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
  gpu::Stream stream = gpu::Stream::create();
  test_liteca_fp32_accum_100mod(stream);
  test_liteca_fused_gate_add_accum(stream);
  test_liteca_jvp_fd(stream);
  test_liteca_streamed_basis(stream);
  std::cout << "PASS: liteca_kernels\n";
  return 0;
}
