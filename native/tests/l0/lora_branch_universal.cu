#include "common/test_support.h"
#include "core/cuda_raii.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"
#include "common/lora_oracle.h"
#include "models/h3/ref_lora.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using lora_oracle::Rng;
using lora_oracle::StBuilder;
using test_gpu::DeviceBuf;
namespace fs = std::filesystem;
using bf16 = __nv_bfloat16;

std::vector<bf16> run_branch_plain(const DeviceBuf<bf16>& dx, const std::vector<bf16>& y0, int rows, int ldy, int cols,
                                   std::span<const lora::Factors> factors, linear::Input in, cudaStream_t stream) {
  DeviceBuf<bf16> dy(y0);
  const std::size_t ws_bytes = lora::branch_scratch_bytes(factors, rows, cols, in, false, ldy);
  DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(ws_bytes, 256));
  lora::branch(factors, in, dx.ptr, rows, cols, dy.ptr, ws.ptr, stream, ldy);
  return test_gpu::download_vec<bf16>(dy.ptr, y0.size(), stream);
}

std::vector<bf16> run_branch_gated(const DeviceBuf<bf16>& dx, const std::vector<bf16>& y0, int rows, int ldy, int cols,
                                   std::span<const lora::Factors> factors, const DeviceBuf<float>& d_gate,
                                   const DeviceBuf<norm::Range>& d_ranges, linear::Input in, cudaStream_t stream) {
  DeviceBuf<bf16> dy(y0);
  const std::size_t ws_bytes = lora::branch_scratch_bytes(factors, rows, cols, in, true, ldy);
  DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(ws_bytes, 256));
  const linear::Gate gate{.h = dy.ptr, .table = d_gate.ptr, .stride = ldy, .ranges = d_ranges.ptr, .count = 1, .begin = 0};
  lora::branch_gate(factors, in, dx.ptr, rows, cols, gate, ws.ptr, stream, ldy);
  return test_gpu::download_vec<bf16>(dy.ptr, y0.size(), stream);
}

void check_branch_parity(std::span<const bf16> got, std::span<const double> want, const std::string& label,
                         double max_rel = 8e-3) {
  for (bf16 v : got) require(std::isfinite(__bfloat162float(v)), label + ": non-finite output");
  const double rel = lora_oracle::rel_l2_bf16(got, want);
  require(rel < max_rel, label + ": rel_l2=" + std::to_string(rel));
}

void test_lora_rank_sweeps(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(4001);
  struct Case {
    const char* tag;
    std::vector<int> ranks;
    bool gated;
    linear::Input input;
  };
  const Case suite[] = {
      {"ranks_small_plain", {1, 2, 4, 7}, false, linear::Input::plain},
      {"ranks_mid_plain", {8, 12, 16, 24}, false, linear::Input::plain},
      {"ranks_hi_plain", {32, 48, 64, 96}, false, linear::Input::plain},
      {"ranks_wide_plain", {128, 256, 384}, false, linear::Input::plain},
      {"ranks_small_gated", {1, 7, 12}, true, linear::Input::plain},
      {"ranks_wide_gated", {64, 128, 256, 384}, true, linear::Input::plain},
      {"ranks_small_swiglu", {1, 4, 8, 16}, false, linear::Input::swiglu},
      {"ranks_wide_swiglu_gated", {32, 128, 256}, true, linear::Input::swiglu},
      {"ranks_small_gelu_tanh", {1, 4, 8, 16}, false, linear::Input::gelu_tanh},
      {"ranks_wide_gelu_tanh_gated", {32, 128}, true, linear::Input::gelu_tanh},
  };

  for (const Case& tc : suite) {
    for (int r : tc.ranks) {
      const int rows = 64, ldy = 128, cols = 128;
      const int x_cols = tc.input == linear::Input::swiglu ? 2 * cols : cols;
      const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(rows) * x_cols, 0.4f));
      const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(rows) * ldy, 0.2f));
      const auto a_f = lora_oracle::rand_f32(rng, std::size_t(r) * cols, 0.12f);
      const auto b_f = lora_oracle::rand_f32(rng, std::size_t(ldy) * r, 0.12f);
      const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", ldy, cols}};
      StBuilder st;
      st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {r, cols}, a_f);
      st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {ldy, r}, b_f);
      const fs::path p = dir / (std::string(tc.tag) + "_r" + std::to_string(r) + ".safetensors");
      st.write(p);
      const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.7f, lora::Apply::branch}}, lins);
      DeviceBuf<std::uint8_t> fmem(lora::factor_bytes(stack, lora::Apply::branch, lins[0].key));
      const auto factors = lora::read_factors(stack, lora::Apply::branch, lins[0].key, fmem.ptr, stream);

      DeviceBuf<bf16> dx(x_bf);
      auto want = lora_oracle::bf16_to_f64(y0_bf);
      auto x_eff = lora_oracle::bf16_to_f64(x_bf);
      if (tc.input == linear::Input::swiglu) x_eff = lora_oracle::swiglu_f64(x_eff, rows, cols);
      else if (tc.input == linear::Input::gelu_tanh) x_eff = lora_oracle::gelu_tanh_f64(x_eff);
      const auto delta = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b_f)), ldy, r,
                                             lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a_f)), cols);
      std::vector<bf16> got;
      if (tc.gated) {
        const auto gate_f = lora_oracle::rand_f32(rng, ldy, 0.8f);
        const norm::Range rg{0, rows};
        DeviceBuf<float> dg(gate_f);
        DeviceBuf<norm::Range> dr(std::vector<norm::Range>{rg});
        got = run_branch_gated(dx, y0_bf, rows, ldy, cols, factors, dg, dr, tc.input, stream);
        lora_oracle::add_branch_f64(want, rows, ldy, x_eff, cols, delta, ldy, 0, 0.7, lora_oracle::f32_to_f64(gate_f));
      } else {
        got = run_branch_plain(dx, y0_bf, rows, ldy, cols, factors, tc.input, stream);
        lora_oracle::add_branch_f64(want, rows, ldy, x_eff, cols, delta, ldy, 0, 0.7);
      }
      check_branch_parity(got, want, std::string(tc.tag) + "_r" + std::to_string(r));
    }
    ++cases;
  }
}

void test_stacks_slices_and_strip_cap(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(4002);
  {
    constexpr int rows = 48, ldy = 128, cols = 64;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", ldy, cols}};
    const auto a1 = lora_oracle::rand_f32(rng, 3 * cols, 0.12f), b1 = lora_oracle::rand_f32(rng, ldy * 3, 0.12f);
    const auto a2 = lora_oracle::rand_f32(rng, 13 * cols, 0.12f), b2 = lora_oracle::rand_f32(rng, ldy * 13, 0.12f);
    StBuilder s1, s2;
    s1.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {3, cols}, a1);
    s1.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {ldy, 3}, b1);
    s2.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {13, cols}, a2);
    s2.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {ldy, 13}, b2);
    const fs::path p1 = dir / "br_mix1.safetensors", p2 = dir / "br_mix2.safetensors";
    s1.write(p1);
    s2.write(p2);
    const lora::Stack stack = lora::open(std::array<lora::File, 2>{lora::File{p1, 0.6f, lora::Apply::branch},
                                                    lora::File{p2, -0.5f, lora::Apply::branch}}, lins);
    DeviceBuf<std::uint8_t> fmem(lora::factor_bytes(stack, lora::Apply::branch, lins[0].key));
    const auto factors = lora::read_factors(stack, lora::Apply::branch, lins[0].key, fmem.ptr, stream);
    require(factors.size() == 1 && factors[0].lora.rank == 16, "same-slice packed to rank 16");
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.4f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    DeviceBuf<bf16> dx(x_bf);
    const auto got = run_branch_plain(dx, y0_bf, rows, ldy, cols, factors, linear::Input::plain, stream);
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    const auto x_d = lora_oracle::bf16_to_f64(x_bf);
    lora_oracle::add_branch_f64(want, rows, ldy, x_d, cols,
                                lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b1)), ldy, 3,
                                                    lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a1)), cols), ldy, 0, 0.6);
    lora_oracle::add_branch_f64(want, rows, ldy, x_d, cols,
                                lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b2)), ldy, 13,
                                                    lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a2)), cols), ldy, 0, -0.5);
    check_branch_parity(got, want, "branch_packed_mixed_rank");
    ++cases;
  }

  {
    constexpr int rows = 48, slice = 32, slices = 6, ldy = slice * slices + 32, cols = 64, R = 8;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.4f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    std::vector<DeviceBuf<bf16>> as, bs;
    std::vector<lora::Factors> factors;
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    const auto x_d = lora_oracle::bf16_to_f64(x_bf);
    for (int s = 0; s < slices; ++s) {
      const auto af = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, R * cols, 0.12f));
      const auto bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, slice * R, 0.12f));
      as.emplace_back(af);
      bs.emplace_back(bf);
      factors.push_back(lora::Factors::make_lora(as.back().ptr, bs.back().ptr, R, slice, 0.5f, 0.5f, 1.f, s * slice));
      const auto d = lora_oracle::matmul(lora_oracle::bf16_to_f64(bf), slice, R, lora_oracle::bf16_to_f64(af), cols);
      lora_oracle::add_branch_f64(want, rows, ldy, x_d, cols, d, slice, s * slice, 0.5);
    }
    DeviceBuf<bf16> dx(x_bf);
    const auto got = run_branch_plain(dx, y0_bf, rows, ldy, cols, factors, linear::Input::plain, stream);
    for (int r = 0; r < rows; ++r)
      for (int c = slice * slices; c < ldy; ++c)
        require(std::memcmp(&got[r * ldy + c], &y0_bf[r * ldy + c], sizeof(bf16)) == 0, "untouched tail cols changed");
    check_branch_parity(got, want, "branch_gt4_slices");
    ++cases;
  }

  {
    constexpr int rows = 32768, ldy = 64, cols = 64, R = 384;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(rows) * cols, 0.25f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(rows) * ldy, 0.2f));
    const auto a_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(R) * cols, 0.04f));
    const auto b_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(ldy) * R, 0.04f));
    DeviceBuf<bf16> dx(x_bf), da(a_bf), db(b_bf);
    const lora::Factors f = lora::Factors::make_lora(da.ptr, db.ptr, R, ldy, 0.5f, 0.5f, 1.f, 0);
    const std::size_t ws_bytes = lora::branch_scratch_bytes(std::span(&f, 1), rows, cols, linear::Input::plain, true, ldy);
    require(ws_bytes <= (std::size_t(36) << 20), "strip-capped mid_bytes exceeded 32 MiB cap");
    const auto gate_f = lora_oracle::rand_f32(rng, ldy, 0.8f);
    const norm::Range rg{0, rows};
    DeviceBuf<float> dg(gate_f);
    DeviceBuf<norm::Range> dr(std::vector<norm::Range>{rg});
    const auto got = run_branch_gated(dx, y0_bf, rows, ldy, cols, std::span(&f, 1), dg, dr, linear::Input::plain, stream);
    const auto delta = lora_oracle::matmul(lora_oracle::bf16_to_f64(b_bf), ldy, R, lora_oracle::bf16_to_f64(a_bf), cols);
    for (int sample_r : {0, 17, 16383, 16384, 32767}) {
      std::vector<double> row_want(ldy);
      for (int c = 0; c < ldy; ++c) row_want[c] = double(__bfloat162float(y0_bf[std::size_t(sample_r) * ldy + c]));
      const auto x_row = lora_oracle::bf16_to_f64({x_bf.data() + std::size_t(sample_r) * cols, cols});
      lora_oracle::add_branch_f64(row_want, 1, ldy, x_row, cols, delta, ldy, 0, 0.5, lora_oracle::f32_to_f64(gate_f));
      check_branch_parity({got.data() + std::size_t(sample_r) * ldy, ldy}, row_want, "strip_cap_row_" + std::to_string(sample_r));
    }
    ++cases;
  }
}

void test_lokr_mixed_and_branch_down(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(4003);
  struct KronCase {
    const char* tag;
    int r1, c1, r2, c2;
    bool gated;
    linear::Input input;
  };
  const KronCase kcases[] = {
      {"lokr_small_plain", 8, 8, 8, 16, false, linear::Input::plain},
      {"lokr_small_swiglu_gated", 8, 16, 8, 8, true, linear::Input::swiglu},
      {"lokr_small_gelu_tanh_gated", 8, 16, 8, 8, true, linear::Input::gelu_tanh},
      {"lokr_large_batched_plain", 64, 64, 4, 8, false, linear::Input::plain},
      {"lokr_large_batched_gated_unaligned", 64, 64, 4, 3, true, linear::Input::plain},
  };
  for (const KronCase& kc : kcases) {
    const int rows = 48, ldy = kc.r1 * kc.r2, cols = kc.c1 * kc.c2;
    const int x_cols = kc.input == linear::Input::swiglu ? 2 * cols : cols;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * x_cols, 0.35f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    const auto w1_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, kc.r1 * kc.c1, 0.15f));
    const auto w2_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, kc.r2 * kc.c2, 0.15f));
    DeviceBuf<bf16> dx(x_bf), dw1(w1_bf), dw2(w2_bf);
    const lora::Factors f =
        lora::Factors::make_kron(dw1.ptr, dw2.ptr, kc.r1, kc.c1, kc.r2, kc.c2, false, 0.6f, 1.f, 0.6f, 0);
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    auto x_eff = lora_oracle::bf16_to_f64(x_bf);
    if (kc.input == linear::Input::swiglu) x_eff = lora_oracle::swiglu_f64(x_eff, rows, cols);
    else if (kc.input == linear::Input::gelu_tanh) x_eff = lora_oracle::gelu_tanh_f64(x_eff);
    const auto delta = lora_oracle::kron_delta(lora_oracle::bf16_to_f64(w1_bf), kc.r1, kc.c1,
                                               lora_oracle::bf16_to_f64(w2_bf), kc.r2, kc.c2, false);
    std::vector<bf16> got;
    if (kc.gated) {
      const auto gate_f = lora_oracle::rand_f32(rng, ldy, 0.8f);
      const norm::Range rg{0, rows};
      DeviceBuf<float> dg(gate_f);
      DeviceBuf<norm::Range> dr(std::vector<norm::Range>{rg});
      got = run_branch_gated(dx, y0_bf, rows, ldy, cols, std::span(&f, 1), dg, dr, kc.input, stream);
      lora_oracle::add_branch_f64(want, rows, ldy, x_eff, cols, delta, ldy, 0, 0.6, lora_oracle::f32_to_f64(gate_f));
    } else {
      got = run_branch_plain(dx, y0_bf, rows, ldy, cols, std::span(&f, 1), kc.input, stream);
      lora_oracle::add_branch_f64(want, rows, ldy, x_eff, cols, delta, ldy, 0, 0.6);
    }
    check_branch_parity(got, want, kc.tag, 1.5e-2);
    ++cases;
  }

  {
    constexpr int rows = 32, r1 = 8, c1 = 8, r2 = 8, c2 = 8, ldy = 64, cols = 64;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", ldy, cols}};
    const auto w1a = lora_oracle::rand_f32(rng, r1 * 2, 0.2f), w1b = lora_oracle::rand_f32(rng, 2 * c1, 0.2f);
    const auto w2a = lora_oracle::rand_f32(rng, r2 * 3, 0.2f), w2b = lora_oracle::rand_f32(rng, 3 * c2, 0.2f);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1_a", {r1, 2}, w1a);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1_b", {2, c1}, w1b);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_a", {r2, 3}, w2a);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_b", {3, c2}, w2b);
    st.add_scalar<float>("lycoris_blocks_0_attn_out_proj.alpha", Dtype::f32, 3.f);
    const fs::path p = dir / "br_lokr_decomp.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.8f, lora::Apply::branch}}, lins);
    DeviceBuf<std::uint8_t> fmem(lora::factor_bytes(stack, lora::Apply::branch, lins[0].key));
    const auto factors = lora::read_factors(stack, lora::Apply::branch, lins[0].key, fmem.ptr, stream);
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.35f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    DeviceBuf<bf16> dx(x_bf);
    const auto got = run_branch_plain(dx, y0_bf, rows, ldy, cols, factors, linear::Input::plain, stream);
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    const auto w1 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1a)), r1, 2,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1b)), c1);
    const auto w2 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)), r2, 3,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), c2);
    lora_oracle::add_branch_f64(want, rows, ldy, lora_oracle::bf16_to_f64(x_bf), cols,
                                lora_oracle::kron_delta(w1, r1, c1, w2, r2, c2), ldy, 0, 0.8);
    check_branch_parity(got, want, "branch_decomposed_lokr", 1.5e-2);
    ++cases;
  }

  {
    constexpr int rows = 32, ldy = 64, cols = 64;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.35f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    const auto a_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, 8 * cols, 0.12f));
    const auto b_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, ldy * 8, 0.12f));
    const auto w1_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, 8 * 8, 0.12f));
    const auto w2_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, 8 * 8, 0.12f));
    DeviceBuf<bf16> dx(x_bf), da(a_bf), db(b_bf), dw1(w1_bf), dw2(w2_bf);
    const lora::Factors arr[2] = {
        lora::Factors::make_lora(da.ptr, db.ptr, 8, ldy, 0.5f, 0.5f, 1.f, 0),
        lora::Factors::make_kron(dw1.ptr, dw2.ptr, 8, 8, 8, 8, false, 0.4f, 1.f, 0.4f, 0),
    };
    const auto got = run_branch_plain(dx, y0_bf, rows, ldy, cols, arr, linear::Input::plain, stream);
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    const auto xd = lora_oracle::bf16_to_f64(x_bf);
    lora_oracle::add_branch_f64(want, rows, ldy, xd, cols,
                                lora_oracle::matmul(lora_oracle::bf16_to_f64(b_bf), ldy, 8, lora_oracle::bf16_to_f64(a_bf), cols),
                                ldy, 0, 0.5);
    lora_oracle::add_branch_f64(want, rows, ldy, xd, cols,
                                lora_oracle::kron_delta(lora_oracle::bf16_to_f64(w1_bf), 8, 8, lora_oracle::bf16_to_f64(w2_bf), 8, 8),
                                ldy, 0, 0.4);
    check_branch_parity(got, want, "branch_mixed_lora_lokr", 1.5e-2);
    ++cases;
  }

  {
    constexpr int rows = 24, ldy = 32, cols = 13, R = 8;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.35f));
    const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * ldy, 0.2f));
    const auto a_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, R * cols, 0.12f));
    const auto b_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, ldy * R, 0.12f));
    DeviceBuf<bf16> dx(x_bf), da(a_bf), db(b_bf);
    const lora::Factors f = lora::Factors::make_lora(da.ptr, db.ptr, R, ldy, 0.7f, 0.7f, 1.f, 0);
    const auto got = run_branch_plain(dx, y0_bf, rows, ldy, cols, std::span(&f, 1), linear::Input::plain, stream);
    auto want = lora_oracle::bf16_to_f64(y0_bf);
    lora_oracle::add_branch_f64(want, rows, ldy, lora_oracle::bf16_to_f64(x_bf), cols,
                                lora_oracle::matmul(lora_oracle::bf16_to_f64(b_bf), ldy, R, lora_oracle::bf16_to_f64(a_bf), cols),
                                ldy, 0, 0.7);
    check_branch_parity(got, want, "branch_odd_cols13", 1.5e-2);
    ++cases;
  }

  {
    constexpr int rows = 48, cols = 64, out_dim = 64;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.4f));
    DeviceBuf<bf16> dx(x_bf);
    for (int r : {8, 32, 256}) {
      const auto a_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, r * cols, 0.1f));
      const auto b_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, out_dim * r, 0.1f));
      DeviceBuf<bf16> da(a_bf), db(b_bf);
      const lora::Factors f = lora::Factors::make_lora(da.ptr, db.ptr, r, out_dim, 0.5f, 0.5f, 1.f, 0);
      const std::size_t ws_bytes = lora::down_scratch_bytes(std::span(&f, 1), rows);
      DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(ws_bytes, 256));
      linear::SwiGLUBranch out[4]{};
      const int n = lora::branch_down(std::span(&f, 1), dx.ptr, rows, cols, ws.ptr, out, 4, stream);
      require(n == 1 && out[0].rank == r && out[0].mid != nullptr, "branch_down returned 1 branch");
      const auto got = test_gpu::download_vec<bf16>(out[0].mid, std::size_t(rows) * r, stream);
      auto want = lora_oracle::matmul_nt(lora_oracle::bf16_to_f64(x_bf), rows, cols, lora_oracle::bf16_to_f64(a_bf), r);
      for (double& v : want) v *= 0.5;
      check_branch_parity(got, want, "branch_down_r" + std::to_string(r), 1.5e-2);
    }
    ++cases;
  }

  {
    constexpr int rows = 48, cols = 64, width = 64, slices = 3, out_dim = slices * width;
    const auto x_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * cols, 0.35f));
    DeviceBuf<bf16> dx(x_bf);
    std::vector<DeviceBuf<bf16>> as, bs;
    std::vector<std::vector<bf16>> ha, hb;
    std::vector<lora::Factors> all_factors;
    const int ranks[5] = {8, 16, 24, 32, 8};
    const float scales[5] = {0.5f, -0.35f, 0.4f, 0.25f, 0.2f};
    for (int i = 0; i < 5; ++i) {
      ha.push_back(lora_oracle::to_bf16(lora_oracle::rand_f32(rng, ranks[i] * cols, 0.1f)));
      hb.push_back(lora_oracle::to_bf16(lora_oracle::rand_f32(rng, out_dim * ranks[i], 0.1f)));
      as.emplace_back(ha.back());
      bs.emplace_back(hb.back());
      all_factors.push_back(lora::Factors::make_lora(as.back().ptr, bs.back().ptr, ranks[i], out_dim, scales[i],
                                                     scales[i], 1.f, 0));
    }
    require(!lora::can_share_down(all_factors, cols, out_dim), "5 active LoRAs must exceed k_max_batched_factors");
    for (int n_active : {1, 2, 3, 4}) {
      const auto fspan = std::span<const lora::Factors>(all_factors.data(), std::size_t(n_active));
      require(lora::can_share_down(fspan, cols, out_dim), "1..4 active LoRAs must support can_share_down");
      const auto y0_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, rows * width, 0.2f));
      std::array<DeviceBuf<bf16>, slices> dy_s{DeviceBuf<bf16>(y0_bf), DeviceBuf<bf16>(y0_bf), DeviceBuf<bf16>(y0_bf)};
      std::array<DeviceBuf<bf16>, slices> dy_p{DeviceBuf<bf16>(y0_bf), DeviceBuf<bf16>(y0_bf), DeviceBuf<bf16>(y0_bf)};
      std::array<lora::BranchSlice, slices> sl_s{{{0, dy_s[0].ptr}, {width, dy_s[1].ptr}, {2 * width, dy_s[2].ptr}}};
      std::array<lora::BranchSlice, slices> sl_p{{{0, dy_p[0].ptr}, {width, dy_p[1].ptr}, {2 * width, dy_p[2].ptr}}};

      DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(
          lora::branch_scratch_bytes(fspan, rows, cols, linear::Input::plain, false, out_dim), 256));
      lora::branch_slices(fspan, dx.ptr, rows, cols, width, sl_s, ws.ptr, stream);

      DeviceBuf<std::uint8_t> mid_buf(std::max<std::size_t>(lora::down_packed_bytes(fspan, rows), 256));
      auto* mid_ptr = reinterpret_cast<bf16*>(mid_buf.ptr);
      lora::branch_down_packed(fspan, dx.ptr, rows, cols, mid_ptr, stream);
      lora::branch_up_slices(fspan, mid_ptr, 0, rows, width, sl_p, stream);

      const auto x_d = lora_oracle::bf16_to_f64(x_bf);
      for (int p = 0; p < slices; ++p) {
        const auto got_s = test_gpu::download_vec<bf16>(dy_s[p].ptr, y0_bf.size(), stream);
        const auto got_p = test_gpu::download_vec<bf16>(dy_p[p].ptr, y0_bf.size(), stream);
        require(std::memcmp(got_s.data(), got_p.data(), got_s.size() * sizeof(bf16)) == 0,
                "branch_down_packed+branch_up_slices must be bit-exact with branch_slices");
        auto want = lora_oracle::bf16_to_f64(y0_bf);
        for (int i = 0; i < n_active; ++i) {
          const auto b_slice = std::span<const bf16>(hb[i].data() + std::size_t(p * width) * ranks[i],
                                                     std::size_t(width) * ranks[i]);
          const auto d = lora_oracle::matmul(lora_oracle::bf16_to_f64(b_slice), width, ranks[i],
                                             lora_oracle::bf16_to_f64(ha[i]), cols);
          lora_oracle::add_branch_f64(want, rows, width, x_d, cols, d, width, 0, double(scales[i]));
        }
        check_branch_parity(got_s, want, "branch_slices_n" + std::to_string(n_active) + "_p" + std::to_string(p));
      }
    }
    ++cases;
  }

  {
    std::vector<lora::Factors> out;
    const lora::Factors f_lora = lora::Factors::make_lora(
        reinterpret_cast<const bf16*>(0x1000), reinterpret_cast<const bf16*>(0x2000), 8, 512, 1.f, 1.f, 1.f, 0);
    require(lora::try_slice_factors(std::span(&f_lora, 1), 128, 128, out) && out.size() == 1 && out[0].out_rows == 128,
            "try_slice_factors LoRA");
    lora::Factors f_dora = f_lora;
    f_dora.dora_scale = reinterpret_cast<const float*>(0x3000);
    require(!lora::try_slice_factors(std::span(&f_dora, 1), 128, 128, out), "try_slice_factors rejects DoRA");
    ++cases;
  }
}

void test_ref_lora(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(4004);
  constexpr int k_blk = 2, k_h = 64, k_ffn = 128, k_heads = 2, k_hd = 32, k_in = k_heads * k_hd, k_rows = 32, k_ref = 16;
  const model::RefDims dims{k_blk, k_h, k_ffn, k_heads, k_hd};

  {
    constexpr int R = 7;
    const auto aq = lora_oracle::rand_f32(rng, R * k_h, 0.1f), bq = lora_oracle::rand_f32(rng, k_in * R, 0.1f);
    const auto ak = lora_oracle::rand_f32(rng, R * k_h, 0.1f), bk = lora_oracle::rand_f32(rng, k_in * R, 0.1f);
    const auto av = lora_oracle::rand_f32(rng, R * k_h, 0.1f), bv = lora_oracle::rand_f32(rng, k_in * R, 0.1f);
    const auto ao = lora_oracle::rand_f32(rng, R * k_in, 0.1f), bo = lora_oracle::rand_f32(rng, k_h * R, 0.1f);
    const auto af1 = lora_oracle::rand_f32(rng, R * k_h, 0.1f), bf1 = lora_oracle::rand_f32(rng, 2 * k_ffn * R, 0.1f);
    const auto af2 = lora_oracle::rand_f32(rng, R * k_ffn, 0.1f), bf2 = lora_oracle::rand_f32(rng, k_h * R, 0.1f);
    StBuilder st;
    st.add_bf16("lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight", {R, k_h}, aq);
    st.add_bf16("lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight", {k_in, R}, bq);
    st.add_bf16("transformer_blocks.0.attn.to_k.lora_A.default.weight", {R, k_h}, ak);
    st.add_bf16("transformer_blocks.0.attn.to_k.lora_B.default.weight", {k_in, R}, bk);
    st.add_bf16("transformer_blocks.0.attn.to_v.lora_A.weight", {R, k_h}, av);
    st.add_bf16("transformer_blocks.0.attn.to_v.lora_B.weight", {k_in, R}, bv);
    st.add_bf16("transformer_blocks.0.attn.to_out.0.lora_A.weight", {R, k_in}, ao);
    st.add_bf16("transformer_blocks.0.attn.to_out.0.lora_B.weight", {k_h, R}, bo);
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lora_A.weight", {R, k_h}, af1);
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lora_B.weight", {2 * k_ffn, R}, bf1);
    st.add_bf16("transformer_blocks.0.ff.net.2.lora_A.weight", {R, k_ffn}, af2);
    st.add_bf16("transformer_blocks.0.ff.net.2.lora_B.weight", {k_h, R}, bf2);
    const fs::path p = dir / "ref_lora_all.safetensors";
    st.write(p);

    auto ref = model::RefLora::open(p, dims, 1.0f);
    DeviceBuf<std::uint8_t> sc(ref->scratch_bytes(k_ref));
    const model::RefBlock blk = ref->acquire(0, sc.ptr, stream);

    const auto h_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, k_rows * k_h, 0.4f));
    const auto nw_bf = lora_oracle::to_bf16(std::vector<float>(k_h, 1.f));
    const std::vector<float> zero_s(k_h, 0.f), gate_f = lora_oracle::rand_f32(rng, k_h, 0.8f);
    const norm::Range rg{0, k_rows};
    DeviceBuf<bf16> dh(h_bf), dnw(nw_bf);
    DeviceBuf<float> dsh(zero_s), dsc(zero_s), dgt(gate_f);
    DeviceBuf<norm::Range> dr(std::vector<norm::Range>{rg});
    const linear::Norm ln{.weight = dnw.ptr, .eps = 1e-5f, .shift = dsh.ptr, .scale = dsc.ptr,
                          .stride = k_h, .ranges = dr.ptr, .count = 1};

    const auto qkv0 = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, k_rows * 3 * k_in, 0.2f));
    DeviceBuf<bf16> dqkv(qkv0);
    ref->add_qkv(blk, ln, dh.ptr, 8, 8 + k_ref, dqkv.ptr, sc.ptr, stream);
    const auto qkv_got = test_gpu::download_vec<bf16>(dqkv.ptr, qkv0.size(), stream);
    for (int r = 0; r < 8; ++r)
      for (int c = 0; c < 3 * k_in; ++c)
        require(std::memcmp(&qkv_got[r * 3 * k_in + c], &qkv0[r * 3 * k_in + c], sizeof(bf16)) == 0, "non-ref row modified");
    for (int r = 8 + k_ref; r < k_rows; ++r)
      for (int c = 0; c < 3 * k_in; ++c)
        require(std::memcmp(&qkv_got[r * 3 * k_in + c], &qkv0[r * 3 * k_in + c], sizeof(bf16)) == 0, "tail non-ref row modified");

    const auto attn_bf = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, k_rows * k_in, 0.3f));
    DeviceBuf<bf16> dattn(attn_bf), dh_out(h_bf), dfc1(lora_oracle::to_bf16(lora_oracle::rand_f32(rng, k_rows * 2 * k_ffn, 0.2f)));
    const linear::Gate gt{.h = dh_out.ptr, .table = dgt.ptr, .stride = k_h, .ranges = dr.ptr, .count = 1, .begin = 0};
    ref->add_out_gate(blk, dattn.ptr, 8, 8 + k_ref, gt, sc.ptr, stream);
    ref->add_fc1(blk, ln, dh.ptr, 0, k_rows, 8, 8 + k_ref, dfc1.ptr, sc.ptr, stream);
    ref->add_fc2_gate(blk, dfc1.ptr, 0, k_rows, 8, 8 + k_ref, gt, sc.ptr, stream);
    ref->release(0, stream);
    const auto h_got = test_gpu::download_vec<bf16>(dh_out.ptr, h_bf.size(), stream);
    for (bf16 v : h_got) require(std::isfinite(__bfloat162float(v)), "RefLora non-finite");
    ++cases;
  }

  {
    StBuilder st;
    st.add_bf16("lycoris_transformer_blocks_0_attn_to_out_0.lokr_w1", {8, 8}, lora_oracle::rand_f32(rng, 64));
    st.add_bf16("lycoris_transformer_blocks_0_attn_to_out_0.lokr_w2", {8, 8}, lora_oracle::rand_f32(rng, 64));
    const fs::path p = dir / "ref_lora_reject_lokr.safetensors";
    st.write(p);
    const std::string err = check::error_of([&] { (void)model::RefLora::open(p, dims, 1.0f); });
    require(!err.empty() && err.find("LoKr") != std::string::npos, "RefLora must reject LoKr, got: " + err);
    ++cases;
  }
}

}

int main() {
  return test_gpu::run("lora_branch_universal", [] {
    const check::ScratchDir scratch("lora_branch_universal");
    auto stream = gpu::Stream::create(false, true);
    int cases = 0;
    test_lokr_mixed_and_branch_down(scratch.dir, stream.get(), cases);
    test_gpu::VramScope vram;
    test_lora_rank_sweeps(scratch.dir, stream.get(), cases);
    test_stacks_slices_and_strip_cap(scratch.dir, stream.get(), cases);
    test_ref_lora(scratch.dir, stream.get(), cases);
    require(cases == 26, "expected 26 GPU branch cases, ran " + std::to_string(cases));
    vram.check_clean("lora_branch_universal");
  });
}
