#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/cuda_raii.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using bf16 = __nv_bfloat16;

void require_exact(const std::vector<bf16>& got, const std::vector<bf16>& want, const std::string& label) {
  require(got.size() == want.size(), label + ": size mismatch");
  const double diff = test_gpu::max_abs(got, want);
  require(diff == 0.0, label + ": max_abs=" + std::to_string(diff));
}

void run_single_graph_suite() {
  gpu::Stream stream = gpu::Stream::create(cudaStreamNonBlocking);
  test_gpu::Rng rng(7331);

  constexpr int k_rows = 128;
  constexpr int k_cols = 128;
  constexpr int k_out = 128;
  constexpr int k_rank_fast = 16;
  constexpr int k_rank_slow = 12;
  constexpr int k_rank_mt = 128;
  constexpr int k_slice_width = 64;
  constexpr int k_slices_out = 3 * k_slice_width;
  constexpr float k_scale = 0.7f;
  constexpr lora::SigmaGate k_gate{0.5f, 1.0f};
  constexpr lora::SigmaGate k_hi{0.60f, 1.0f};
  constexpr lora::SigmaGate k_lo{0.10f, 0.75f};

  const std::vector<bf16> x_host = test_gpu::rand_bf16(rng, test_gpu::sz(k_rows, k_cols), 0.4);
  const std::vector<bf16> x_swiglu_host = test_gpu::rand_bf16(rng, test_gpu::sz(k_rows, 2 * k_cols), 0.4);
  const std::vector<bf16> y0_host = test_gpu::rand_bf16(rng, test_gpu::sz(k_rows, k_out), 0.25);
  const std::vector<bf16> fc1_host = test_gpu::rand_bf16(rng, test_gpu::sz(k_rows, 2 * k_out), 0.35);
  const std::vector<bf16> slice0_host = test_gpu::rand_bf16(rng, test_gpu::sz(k_rows, k_slice_width), 0.25);
  const std::vector<float> gate_host = test_gpu::rand_f32(rng, test_gpu::sz(k_out), 0.6);
  const std::vector<norm::Range> ranges_host{{0, k_rows, 0}};

  const DeviceBuf<bf16> d_x(x_host);
  const DeviceBuf<bf16> d_x_swiglu(x_swiglu_host);
  const DeviceBuf<bf16> d_y0(y0_host);
  const DeviceBuf<bf16> d_fc1_init(fc1_host);
  const DeviceBuf<bf16> d_slice0(slice0_host);
  const DeviceBuf<float> d_gate_tbl(gate_host);
  const DeviceBuf<norm::Range> d_ranges(ranges_host);

  const DeviceBuf<bf16> d_a_fast(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_fast, k_cols), 0.15));
  const DeviceBuf<bf16> d_b_fast(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_fast), 0.15));
  const DeviceBuf<bf16> d_a_hi(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_fast, k_cols), 0.15));
  const DeviceBuf<bf16> d_b_hi(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_fast), 0.15));
  const DeviceBuf<bf16> d_a_lo(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_fast, k_cols), 0.15));
  const DeviceBuf<bf16> d_b_lo(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_fast), 0.15));
  const DeviceBuf<bf16> d_a_mt_hi(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_mt, k_cols), 0.12));
  const DeviceBuf<bf16> d_b_mt_hi(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_mt), 0.12));
  const DeviceBuf<bf16> d_a_mt_lo(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_mt, k_cols), 0.12));
  const DeviceBuf<bf16> d_b_mt_lo(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_mt), 0.12));
  const DeviceBuf<bf16> d_a_slow(test_gpu::rand_bf16(rng, test_gpu::sz(k_rank_slow, k_cols), 0.15));
  const DeviceBuf<bf16> d_b_slow(test_gpu::rand_bf16(rng, test_gpu::sz(k_out, k_rank_slow), 0.15));
  const DeviceBuf<bf16> d_b_slices(test_gpu::rand_bf16(rng, test_gpu::sz(k_slices_out, k_rank_fast), 0.15));

  constexpr int k_r1 = 8, k_c1 = 8, k_r2 = 16, k_c2 = 16;
  static_assert(k_r1 * k_r2 == k_out && k_c1 * k_c2 == k_cols);
  const DeviceBuf<bf16> d_kron_w1(test_gpu::rand_bf16(rng, test_gpu::sz(k_r1, k_c1), 0.2));
  const DeviceBuf<bf16> d_kron_w2(test_gpu::rand_bf16(rng, test_gpu::sz(k_r2, k_c2), 0.2));

  constexpr int k_sw_r1 = 16, k_sw_c1 = 8, k_sw_r2 = 16, k_sw_c2 = 16;
  static_assert(k_sw_r1 * k_sw_r2 == 2 * k_out && k_sw_c1 * k_sw_c2 == k_cols);
  const DeviceBuf<bf16> d_sw_w1(test_gpu::rand_bf16(rng, test_gpu::sz(k_sw_r1, k_sw_c1), 0.2));
  const DeviceBuf<bf16> d_sw_w1_zero(std::vector<bf16>(test_gpu::sz(k_sw_r1, k_sw_c1), __float2bfloat16_rn(0.f)));
  const DeviceBuf<bf16> d_sw_w2(test_gpu::rand_bf16(rng, test_gpu::sz(k_sw_r2, k_sw_c2), 0.2));

  const lora::Factors f_fast_ungated =
      lora::Factors::make_lora(d_a_fast.ptr, d_b_fast.ptr, k_rank_fast, k_out, k_scale, 1.f, k_scale);
  const lora::Factors f_fast_gated = lora::Factors::make_lora(d_a_fast.ptr, d_b_fast.ptr, k_rank_fast, k_out, k_scale,
                                                              1.f, k_scale, 0, nullptr, false, k_gate);
  const lora::Factors f_hi_ungated =
      lora::Factors::make_lora(d_a_hi.ptr, d_b_hi.ptr, k_rank_fast, k_out, 1.f, 1.f, 1.f);
  const lora::Factors f_lo_ungated =
      lora::Factors::make_lora(d_a_lo.ptr, d_b_lo.ptr, k_rank_fast, k_out, 1.f, 1.f, 1.f);
  const std::array<lora::Factors, 2> f_multi_ungated{f_hi_ungated, f_lo_ungated};
  const std::array<lora::Factors, 2> f_multi_gated{
      lora::Factors::make_lora(d_a_hi.ptr, d_b_hi.ptr, k_rank_fast, k_out, 1.f, 1.f, 1.f, 0, nullptr, false, k_hi),
      lora::Factors::make_lora(d_a_lo.ptr, d_b_lo.ptr, k_rank_fast, k_out, 1.f, 1.f, 1.f, 0, nullptr, false, k_lo),
  };
  const lora::Factors f_mt_hi_ungated =
      lora::Factors::make_lora(d_a_mt_hi.ptr, d_b_mt_hi.ptr, k_rank_mt, k_out, 1.f, 1.f, 1.f);
  const lora::Factors f_mt_lo_ungated =
      lora::Factors::make_lora(d_a_mt_lo.ptr, d_b_mt_lo.ptr, k_rank_mt, k_out, 1.f, 1.f, 1.f);
  const std::array<lora::Factors, 2> f_mt_ungated{f_mt_hi_ungated, f_mt_lo_ungated};
  const std::array<lora::Factors, 2> f_mt_gated{
      lora::Factors::make_lora(d_a_mt_hi.ptr, d_b_mt_hi.ptr, k_rank_mt, k_out, 1.f, 1.f, 1.f, 0, nullptr, false, k_hi),
      lora::Factors::make_lora(d_a_mt_lo.ptr, d_b_mt_lo.ptr, k_rank_mt, k_out, 1.f, 1.f, 1.f, 0, nullptr, false, k_lo),
  };
  const lora::Factors f_slow_ungated =
      lora::Factors::make_lora(d_a_slow.ptr, d_b_slow.ptr, k_rank_slow, k_out, k_scale, 1.f, k_scale);
  const lora::Factors f_slow_gated = lora::Factors::make_lora(d_a_slow.ptr, d_b_slow.ptr, k_rank_slow, k_out, k_scale,
                                                              1.f, k_scale, 0, nullptr, false, k_gate);
  const lora::Factors f_slices_ungated =
      lora::Factors::make_lora(d_a_fast.ptr, d_b_slices.ptr, k_rank_fast, k_slices_out, k_scale, 1.f, k_scale);
  const lora::Factors f_slices_gated = lora::Factors::make_lora(d_a_fast.ptr, d_b_slices.ptr, k_rank_fast, k_slices_out,
                                                                k_scale, 1.f, k_scale, 0, nullptr, false, k_gate);
  const lora::Factors f_kron_ungated =
      lora::Factors::make_kron(d_kron_w1.ptr, d_kron_w2.ptr, k_r1, k_c1, k_r2, k_c2, false, k_scale, 1.f, k_scale);
  const lora::Factors f_kron_gated = lora::Factors::make_kron(
      d_kron_w1.ptr, d_kron_w2.ptr, k_r1, k_c1, k_r2, k_c2, false, k_scale, 1.f, k_scale, 0, nullptr, false, k_gate);
  const lora::Factors f_kron_sw_ungated = lora::Factors::make_kron(
      d_sw_w1.ptr, d_sw_w2.ptr, k_sw_r1, k_sw_c1, k_sw_r2, k_sw_c2, false, k_scale, 1.f, k_scale);
  const lora::Factors f_kron_sw_zero = lora::Factors::make_kron(
      d_sw_w1_zero.ptr, d_sw_w2.ptr, k_sw_r1, k_sw_c1, k_sw_r2, k_sw_c2, false, k_scale, 1.f, k_scale);
  const lora::Factors f_kron_sw_gated = lora::Factors::make_kron(
      d_sw_w1.ptr, d_sw_w2.ptr, k_sw_r1, k_sw_c1, k_sw_r2, k_sw_c2, false, k_scale, 1.f, k_scale, 0, nullptr, false,
      k_gate);

  const std::size_t ws_fast = lora::branch_scratch_bytes(std::span(&f_fast_gated, 1), k_rows, k_cols,
                                                         linear::Input::plain, false, k_out);
  const std::size_t ws_swiglu_in = lora::branch_scratch_bytes(std::span(&f_fast_gated, 1), k_rows, k_cols,
                                                              linear::Input::swiglu, false, k_out);
  const std::size_t ws_multi =
      lora::branch_scratch_bytes(f_multi_gated, k_rows, k_cols, linear::Input::plain, false, k_out);
  const std::size_t ws_mt_branch =
      lora::branch_scratch_bytes(f_mt_gated, k_rows, k_cols, linear::Input::plain, false, k_out);
  const std::size_t ws_mt_down = lora::down_scratch_bytes(f_mt_gated, k_rows);
  const std::size_t ws_slow = lora::branch_scratch_bytes(std::span(&f_slow_gated, 1), k_rows, k_cols,
                                                         linear::Input::plain, false, k_out);
  const std::size_t ws_gate = lora::branch_scratch_bytes(std::span(&f_fast_gated, 1), k_rows, k_cols,
                                                         linear::Input::plain, true, k_out);
  const std::size_t ws_down_fast = lora::down_scratch_bytes(std::span(&f_fast_gated, 1), k_rows);
  const std::size_t ws_down_slow = lora::down_scratch_bytes(std::span(&f_slow_gated, 1), k_rows);
  const std::size_t ws_slices = lora::branch_scratch_bytes(std::span(&f_slices_gated, 1), k_rows, k_cols,
                                                           linear::Input::plain, false, k_slices_out);
  const std::size_t ws_packed = lora::down_packed_bytes(std::span(&f_slices_gated, 1), k_rows);
  const std::size_t ws_kron = lora::branch_scratch_bytes(std::span(&f_kron_gated, 1), k_rows, k_cols,
                                                         linear::Input::plain, false, k_out);
  const std::size_t ws_kron_sw = lora::branch_scratch_bytes(std::span(&f_kron_sw_gated, 1), k_rows, k_cols,
                                                            linear::Input::plain, false, 2 * k_out);

  DeviceBuf<std::uint8_t> d_ws_fast(std::max<std::size_t>(ws_fast, 256));
  DeviceBuf<std::uint8_t> d_ws_swiglu_in(std::max<std::size_t>(ws_swiglu_in, 256));
  DeviceBuf<std::uint8_t> d_ws_multi(std::max<std::size_t>(ws_multi, 256));
  DeviceBuf<std::uint8_t> d_ws_mt_branch(std::max<std::size_t>(ws_mt_branch, 256));
  DeviceBuf<std::uint8_t> d_ws_mt_down(std::max<std::size_t>(ws_mt_down, 256));
  DeviceBuf<std::uint8_t> d_ws_slow(std::max<std::size_t>(ws_slow, 256));
  DeviceBuf<std::uint8_t> d_ws_gate(std::max<std::size_t>(ws_gate, 256));
  DeviceBuf<std::uint8_t> d_ws_down_fast(std::max<std::size_t>(ws_down_fast, 256));
  DeviceBuf<std::uint8_t> d_ws_down_slow(std::max<std::size_t>(ws_down_slow, 256));
  DeviceBuf<std::uint8_t> d_ws_slices(std::max<std::size_t>(ws_slices, 256));
  DeviceBuf<std::uint8_t> d_ws_packed(std::max<std::size_t>(ws_packed, 256));
  DeviceBuf<std::uint8_t> d_ws_kron(std::max<std::size_t>(ws_kron, 256));
  DeviceBuf<std::uint8_t> d_ws_kron_sw(std::max<std::size_t>(ws_kron_sw, 256));

  DeviceBuf<bf16> d_y_fast(y0_host.size());
  DeviceBuf<bf16> d_y_swiglu_in(y0_host.size());
  DeviceBuf<bf16> d_y_multi(y0_host.size());
  DeviceBuf<bf16> d_y_mt(y0_host.size());
  DeviceBuf<bf16> d_y_slow(y0_host.size());
  DeviceBuf<bf16> d_y_gate(y0_host.size());
  DeviceBuf<bf16> d_y_kron(y0_host.size());
  DeviceBuf<bf16> d_fc1_work(fc1_host.size());
  DeviceBuf<bf16> d_y_kron_sw(y0_host.size());
  std::array<DeviceBuf<bf16>, 3> d_slices{DeviceBuf<bf16>(slice0_host.size()), DeviceBuf<bf16>(slice0_host.size()),
                                          DeviceBuf<bf16>(slice0_host.size())};
  std::array<DeviceBuf<bf16>, 3> d_packed_slices{DeviceBuf<bf16>(slice0_host.size()),
                                                 DeviceBuf<bf16>(slice0_host.size()),
                                                 DeviceBuf<bf16>(slice0_host.size())};

  auto reset_outputs = [&](cudaStream_t st) {
    const std::size_t y_bytes = y0_host.size() * sizeof(bf16);
    const std::size_t fc1_bytes = fc1_host.size() * sizeof(bf16);
    const std::size_t sl_bytes = slice0_host.size() * sizeof(bf16);
    CUDA_CHECK(cudaMemcpyAsync(d_y_fast.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_swiglu_in.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_multi.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_mt.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_slow.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_gate.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y_kron.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_fc1_work.ptr, d_fc1_init.ptr, fc1_bytes, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_y_kron_sw.ptr, 0x5A, y_bytes, st));
    for (int p = 0; p < 3; ++p) {
      CUDA_CHECK(cudaMemcpyAsync(d_slices[p].ptr, d_slice0.ptr, sl_bytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_packed_slices[p].ptr, d_slice0.ptr, sl_bytes, cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaMemsetAsync(d_ws_down_fast.ptr, 0x5A, test_gpu::sz(k_rows, k_rank_fast) * sizeof(bf16), st));
    CUDA_CHECK(cudaMemsetAsync(d_ws_down_slow.ptr, 0x5A, test_gpu::sz(k_rows, k_rank_slow) * sizeof(bf16), st));
    CUDA_CHECK(cudaMemsetAsync(d_ws_mt_down.ptr, 0x5A, test_gpu::sz(k_rows, 2 * k_rank_mt) * sizeof(bf16), st));
  };

  const linear::Gate gate_desc{
      .h = d_y_gate.ptr, .table = d_gate_tbl.ptr, .stride = k_out, .ranges = d_ranges.ptr, .count = 1, .begin = 0};
  const std::array<lora::BranchSlice, 3> slices_desc{{
      {0, d_slices[0].ptr},
      {k_slice_width, d_slices[1].ptr},
      {2 * k_slice_width, d_slices[2].ptr},
  }};
  const std::array<lora::BranchSlice, 3> packed_slices_desc{{
      {0, d_packed_slices[0].ptr},
      {k_slice_width, d_packed_slices[1].ptr},
      {2 * k_slice_width, d_packed_slices[2].ptr},
  }};

  reset_outputs(stream);
  lora::branch(std::span(&f_fast_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_fast.ptr,
               d_ws_fast.ptr, stream, k_out);
  lora::branch(std::span(&f_fast_ungated, 1), linear::Input::swiglu, d_x_swiglu.ptr, k_rows, k_cols, d_y_swiglu_in.ptr,
               d_ws_swiglu_in.ptr, stream, k_out);
  lora::branch(std::span(&f_hi_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_multi.ptr,
               d_ws_multi.ptr, stream, k_out);
  lora::branch(std::span(&f_mt_hi_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_mt.ptr,
               d_ws_mt_branch.ptr, stream, k_out);
  lora::branch(std::span(&f_slow_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_slow.ptr,
               d_ws_slow.ptr, stream, k_out);
  lora::branch_gate(std::span(&f_fast_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, gate_desc,
                    d_ws_gate.ptr, stream, k_out);
  linear::SwiGLUBranch down_fast_ref{};
  require(lora::branch_down(std::span(&f_fast_ungated, 1), d_x.ptr, k_rows, k_cols, d_ws_down_fast.ptr, &down_fast_ref,
                            1, stream) == 1,
          "ungated fast branch_down count");
  linear::SwiGLUBranch down_slow_ref{};
  require(lora::branch_down(std::span(&f_slow_ungated, 1), d_x.ptr, k_rows, k_cols, d_ws_down_slow.ptr, &down_slow_ref,
                            1, stream) == 1,
          "ungated slow branch_down count");
  std::array<linear::SwiGLUBranch, 2> down_mt_ref{};
  require(lora::branch_down(f_mt_ungated, d_x.ptr, k_rows, k_cols, d_ws_mt_down.ptr, down_mt_ref.data(), 2, stream) ==
              2,
          "ungated multi-tile branch_down count");
  lora::branch_slices(std::span(&f_slices_ungated, 1), d_x.ptr, k_rows, k_cols, k_slice_width, slices_desc,
                      d_ws_slices.ptr, stream);
  lora::branch_down_packed(std::span(&f_slices_ungated, 1), d_x.ptr, k_rows, k_cols,
                           reinterpret_cast<bf16*>(d_ws_packed.ptr), stream);
  lora::branch_up_slices(std::span(&f_slices_ungated, 1), reinterpret_cast<const bf16*>(d_ws_packed.ptr), 0, k_rows,
                         k_slice_width, packed_slices_desc, stream);
  lora::branch(std::span(&f_kron_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_kron.ptr,
               d_ws_kron.ptr, stream, k_out);
  require(lora::try_branch_swiglu(std::span(&f_kron_sw_ungated, 1), d_x.ptr, k_rows, k_cols, d_fc1_work.ptr,
                                  d_y_kron_sw.ptr, d_ws_kron_sw.ptr, stream, 2 * k_out),
          "try_branch_swiglu must take fused LoKr path");
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<bf16> ref_fast = d_y_fast.download(stream);
  const std::vector<bf16> ref_swiglu_in = d_y_swiglu_in.download(stream);
  const std::vector<bf16> ref_hi = d_y_multi.download(stream);
  const std::vector<bf16> ref_mt_hi = d_y_mt.download(stream);
  const std::vector<bf16> ref_slow = d_y_slow.download(stream);
  const std::vector<bf16> ref_gate = d_y_gate.download(stream);
  const std::vector<bf16> ref_down_fast =
      test_gpu::download_vec<bf16>(down_fast_ref.mid, test_gpu::sz(k_rows, k_rank_fast), stream);
  const std::vector<bf16> ref_down_slow =
      test_gpu::download_vec<bf16>(down_slow_ref.mid, test_gpu::sz(k_rows, k_rank_slow), stream);
  const std::vector<bf16> ref_mt_down_hi =
      test_gpu::download_vec<bf16>(down_mt_ref[0].mid, test_gpu::sz(k_rows, k_rank_mt), stream);
  const std::vector<bf16> ref_mt_down_lo =
      test_gpu::download_vec<bf16>(down_mt_ref[1].mid, test_gpu::sz(k_rows, k_rank_mt), stream);
  std::array<std::vector<bf16>, 3> ref_slices, ref_packed;
  for (int p = 0; p < 3; ++p) {
    ref_slices[p] = d_slices[p].download(stream);
    ref_packed[p] = d_packed_slices[p].download(stream);
  }
  const std::vector<bf16> ref_kron = d_y_kron.download(stream);
  const std::vector<bf16> ref_kron_sw = d_y_kron_sw.download(stream);

  const std::size_t y_bytes = y0_host.size() * sizeof(bf16);
  const std::size_t fc1_bytes = fc1_host.size() * sizeof(bf16);
  CUDA_CHECK(cudaMemcpyAsync(d_y_multi.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, stream));
  lora::branch(std::span(&f_lo_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_multi.ptr,
               d_ws_multi.ptr, stream, k_out);
  CUDA_CHECK(cudaMemcpyAsync(d_y_mt.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, stream));
  lora::branch(std::span(&f_mt_lo_ungated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_mt.ptr,
               d_ws_mt_branch.ptr, stream, k_out);
  CUDA_CHECK(cudaMemcpyAsync(d_fc1_work.ptr, d_fc1_init.ptr, fc1_bytes, cudaMemcpyDeviceToDevice, stream));
  require(lora::try_branch_swiglu(std::span(&f_kron_sw_zero, 1), d_x.ptr, k_rows, k_cols, d_fc1_work.ptr,
                                  d_y_kron_sw.ptr, d_ws_kron_sw.ptr, stream, 2 * k_out),
          "try_branch_swiglu baseline must take fused LoKr path");
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<bf16> ref_lo = d_y_multi.download(stream);
  const std::vector<bf16> ref_mt_lo = d_y_mt.download(stream);
  const std::vector<bf16> ref_kron_sw_base = d_y_kron_sw.download(stream);

  CUDA_CHECK(cudaMemcpyAsync(d_y_multi.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, stream));
  lora::branch(f_multi_ungated, linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_multi.ptr, d_ws_multi.ptr, stream,
               k_out);
  CUDA_CHECK(cudaMemcpyAsync(d_y_mt.ptr, d_y0.ptr, y_bytes, cudaMemcpyDeviceToDevice, stream));
  lora::branch(f_mt_ungated, linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_mt.ptr, d_ws_mt_branch.ptr, stream,
               k_out);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<bf16> ref_both = d_y_multi.download(stream);
  const std::vector<bf16> ref_mt_both = d_y_mt.download(stream);

  require(test_gpu::max_abs(ref_fast, y0_host) > 1e-2, "fast LoRA must visibly alter output");
  require(test_gpu::max_abs(ref_swiglu_in, y0_host) > 1e-2, "swiglu-input LoRA must visibly alter output");
  require(test_gpu::max_abs(ref_hi, ref_lo) > 1e-2, "multi-factor LoRAs must differ");
  require(test_gpu::max_abs(ref_both, ref_hi) > 1e-2 && test_gpu::max_abs(ref_both, ref_lo) > 1e-2,
          "overlapping multi-factor LoRA must differ from either factor alone");
  require(test_gpu::max_abs(ref_mt_both, ref_mt_hi) > 1e-2 && test_gpu::max_abs(ref_mt_both, ref_mt_lo) > 1e-2,
          "multi-tile LoRA must differ across regimes");
  require(test_gpu::max_abs(ref_kron, y0_host) > 1e-2, "LoKr must visibly alter output");
  require(test_gpu::max_abs(ref_kron_sw, ref_kron_sw_base) > 1e-2, "LoKr SwiGLU must visibly alter output");

  DeviceBuf<float> d_sigma_buf(1);
  linear::SwiGLUBranch down_fast_out{}, down_slow_out{};
  std::array<linear::SwiGLUBranch, 2> down_mt_out{};
  auto run_gated_body = [&](cudaStream_t st) {
    reset_outputs(st);
    const float* s_dev = d_sigma_buf.ptr;
    lora::branch(std::span(&f_fast_gated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_fast.ptr,
                 d_ws_fast.ptr, st, k_out, s_dev);
    lora::branch(std::span(&f_fast_gated, 1), linear::Input::swiglu, d_x_swiglu.ptr, k_rows, k_cols, d_y_swiglu_in.ptr,
                 d_ws_swiglu_in.ptr, st, k_out, s_dev);
    lora::branch(f_multi_gated, linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_multi.ptr, d_ws_multi.ptr, st, k_out,
                 s_dev);
    lora::branch(f_mt_gated, linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_mt.ptr, d_ws_mt_branch.ptr, st, k_out,
                 s_dev);
    lora::branch(std::span(&f_slow_gated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_slow.ptr,
                 d_ws_slow.ptr, st, k_out, s_dev);
    lora::branch_gate(std::span(&f_fast_gated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, gate_desc,
                      d_ws_gate.ptr, st, k_out, s_dev);
    (void)lora::branch_down(std::span(&f_fast_gated, 1), d_x.ptr, k_rows, k_cols, d_ws_down_fast.ptr, &down_fast_out, 1,
                            st, s_dev);
    (void)lora::branch_down(std::span(&f_slow_gated, 1), d_x.ptr, k_rows, k_cols, d_ws_down_slow.ptr, &down_slow_out, 1,
                            st, s_dev);
    (void)lora::branch_down(f_mt_gated, d_x.ptr, k_rows, k_cols, d_ws_mt_down.ptr, down_mt_out.data(), 2, st, s_dev);
    lora::branch_slices(std::span(&f_slices_gated, 1), d_x.ptr, k_rows, k_cols, k_slice_width, slices_desc,
                        d_ws_slices.ptr, st, s_dev);
    lora::branch_down_packed(std::span(&f_slices_gated, 1), d_x.ptr, k_rows, k_cols,
                             reinterpret_cast<bf16*>(d_ws_packed.ptr), st, s_dev);
    lora::branch_up_slices(std::span(&f_slices_gated, 1), reinterpret_cast<const bf16*>(d_ws_packed.ptr), 0, k_rows,
                           k_slice_width, packed_slices_desc, st, s_dev);
    lora::branch(std::span(&f_kron_gated, 1), linear::Input::plain, d_x.ptr, k_rows, k_cols, d_y_kron.ptr,
                 d_ws_kron.ptr, st, k_out, s_dev);
    require(lora::try_branch_swiglu(std::span(&f_kron_sw_gated, 1), d_x.ptr, k_rows, k_cols, d_fc1_work.ptr,
                                    d_y_kron_sw.ptr, d_ws_kron_sw.ptr, st, 2 * k_out, s_dev),
            "gated try_branch_swiglu must take fused LoKr path");
  };

  lora::set_sigma(d_sigma_buf.ptr, 0.8f, stream);
  run_gated_body(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  test_gpu::detail::GraphHandle graph;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  {
    test_gpu::detail::GraphCaptureGuard cap_guard(stream);
    run_gated_body(stream);
    cap_guard.disarm();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
  }
  require(graph.graph != nullptr, "captured sigma gate graph must be non-null");
  test_gpu::detail::GraphExecHandle exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec.exec, graph.graph, 0));

  const std::vector<bf16> zero_down_fast(test_gpu::sz(k_rows, k_rank_fast), __float2bfloat16_rn(0.f));
  const std::vector<bf16> zero_down_slow(test_gpu::sz(k_rows, k_rank_slow), __float2bfloat16_rn(0.f));
  const std::vector<bf16> zero_down_mt(test_gpu::sz(k_rows, k_rank_mt), __float2bfloat16_rn(0.f));

  struct StepExpect {
    float sigma;
    bool single_on;
    bool hi_on;
    bool lo_on;
  };
  const std::array<StepExpect, 5> steps{{
      {0.00f, false, false, false},
      {0.25f, false, false, true},
      {0.50f, true, false, true},
      {0.70f, true, true, true},
      {0.90f, true, true, false},
  }};

  for (const StepExpect& st : steps) {
    lora::set_sigma(d_sigma_buf.ptr, st.sigma, stream);
    CUDA_CHECK(cudaGraphLaunch(exec.exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string tag = "sigma=" + std::to_string(st.sigma);
    require_exact(d_y_fast.download(stream), st.single_on ? ref_fast : y0_host, tag + " branch_fast");
    require_exact(d_y_swiglu_in.download(stream), st.single_on ? ref_swiglu_in : y0_host, tag + " branch_swiglu_in");
    require_exact(d_y_slow.download(stream), st.single_on ? ref_slow : y0_host, tag + " branch_slow");
    require_exact(d_y_gate.download(stream), st.single_on ? ref_gate : y0_host, tag + " branch_gate");
    require_exact(test_gpu::download_vec<bf16>(down_fast_out.mid, zero_down_fast.size(), stream),
                  st.single_on ? ref_down_fast : zero_down_fast, tag + " branch_down_fast");
    require_exact(test_gpu::download_vec<bf16>(down_slow_out.mid, zero_down_slow.size(), stream),
                  st.single_on ? ref_down_slow : zero_down_slow, tag + " branch_down_slow");
    for (int p = 0; p < 3; ++p) {
      require_exact(d_slices[p].download(stream), st.single_on ? ref_slices[p] : slice0_host,
                    tag + " branch_slices_" + std::to_string(p));
      require_exact(d_packed_slices[p].download(stream), st.single_on ? ref_packed[p] : slice0_host,
                    tag + " branch_packed_" + std::to_string(p));
    }
    require_exact(d_y_kron.download(stream), st.single_on ? ref_kron : y0_host, tag + " kron");
    require_exact(d_y_kron_sw.download(stream), st.single_on ? ref_kron_sw : ref_kron_sw_base, tag + " kron_swiglu");
    const std::vector<bf16>& multi_want = (st.hi_on && st.lo_on) ? ref_both
                                          : st.hi_on             ? ref_hi
                                          : st.lo_on             ? ref_lo
                                                                 : y0_host;
    require_exact(d_y_multi.download(stream), multi_want, tag + " multi_factor");
    const std::vector<bf16>& mt_want = (st.hi_on && st.lo_on) ? ref_mt_both
                                       : st.hi_on             ? ref_mt_hi
                                       : st.lo_on             ? ref_mt_lo
                                                              : y0_host;
    require_exact(d_y_mt.download(stream), mt_want, tag + " multi_tile_branch");
    require_exact(test_gpu::download_vec<bf16>(down_mt_out[0].mid, zero_down_mt.size(), stream),
                  st.hi_on ? ref_mt_down_hi : zero_down_mt, tag + " multi_tile_down_hi");
    require_exact(test_gpu::download_vec<bf16>(down_mt_out[1].mid, zero_down_mt.size(), stream),
                  st.lo_on ? ref_mt_down_lo : zero_down_mt, tag + " multi_tile_down_lo");
  }
}

}  // namespace

int main() {
  return test_gpu::run("lora_sigma_gate", [] {
    run_single_graph_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    test_gpu::VramScope vram;
    run_single_graph_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    vram.check_clean("lora_sigma_gate");
    std::cout << "PASS: lora_sigma_gate (1 CUDA Graph, 5 sigma replays, 13 paths bit-exact)\n";
  });
}
