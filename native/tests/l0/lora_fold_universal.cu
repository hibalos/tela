#include "common/test_support.h"
#include "core/cuda_raii.h"
#include "lora/lora.h"
#include "common/lora_oracle.h"
#include "models/h3/lora_policy.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

std::vector<float> run_fold_gpu(const lora::Stack& stack, std::string_view key, int rows, int cols,
                                std::span<const float> init_w, cudaStream_t stream,
                                std::size_t scratch_cap = std::size_t(4) << 20) {
  DeviceBuf<float> dw(std::vector<float>(init_w.begin(), init_w.end()));
  const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, key);
  DeviceBuf<std::uint8_t> fmem(std::max<std::size_t>(fbytes, 256));
  const auto factors = lora::read_factors(stack, lora::Apply::fold, key, fmem.ptr, stream);
  DeviceBuf<std::uint8_t> ws(scratch_cap);
  lora::fold(dw.ptr, rows, cols, factors, stream, ws.ptr, ws.bytes());
  return test_gpu::download_vec<float>(dw.ptr, init_w.size(), stream);
}

void check_fold_parity(std::span<const float> got, std::span<const double> want, const std::string& label,
                       double min_psnr = 60.0, double max_rel = 5e-3) {
  for (float v : got) require(std::isfinite(v), label + ": non-finite output");
  const double psnr = lora_oracle::psnr_db(got, want);
  const double rel = lora_oracle::rel_l2(got, want);
  require(psnr >= min_psnr && rel < max_rel,
          label + ": PSNR=" + std::to_string(psnr) + " rel_l2=" + std::to_string(rel));
}

void test_lora_ranks_and_stacks(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(1001);
  const int ranks[] = {1, 4, 7, 16, 32, 64, 128, 384};
  for (int r : ranks) {
    const int rows = r > 128 ? 512 : 96;
    const int cols = r > 128 ? 512 : 128;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, std::size_t(rows) * cols, 0.5f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto a = lora_oracle::rand_f32(rng, std::size_t(r) * cols, 0.1f);
    const auto b = lora_oracle::rand_f32(rng, std::size_t(rows) * r, 0.1f);
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {r, cols}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {rows, r}, b);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, float(r) * 1.5f);
    const fs::path p = dir / ("fold_r" + std::to_string(r) + ".safetensors");
    st.write(p);

    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.5f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto delta = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b)), rows, r,
                                           lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a)), cols);
    lora_oracle::apply_fold_f64(want, rows, cols, delta, rows, 0, 0.75, 1.5, 0.5);
    check_fold_parity(got, want, "fold_rank_" + std::to_string(r));
    ++cases;
  }

  {
    constexpr int rows = 128, cols = 96;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.5f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto a1 = lora_oracle::rand_f32(rng, 3 * cols, 0.15f), b1 = lora_oracle::rand_f32(rng, rows * 3, 0.15f);
    const auto a2 = lora_oracle::rand_f32(rng, 11 * cols, 0.12f), b2 = lora_oracle::rand_f32(rng, rows * 11, 0.12f);
    StBuilder st1, st2;
    st1.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {3, cols}, a1);
    st1.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {rows, 3}, b1);
    st2.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {11, cols}, a2);
    st2.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {rows, 11}, b2);
    const fs::path p1 = dir / "mix_1.safetensors", p2 = dir / "mix_2.safetensors";
    st1.write(p1);
    st2.write(p2);
    const lora::Stack stack = lora::open(std::array<lora::File, 2>{lora::File{p1, 0.8f}, lora::File{p2, -0.4f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto d1 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b1)), rows, 3,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a1)), cols);
    const auto d2 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b2)), rows, 11,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a2)), cols);
    lora_oracle::apply_fold_f64(want, rows, cols, d1, rows, 0, 0.8, 1.0, 0.8);
    lora_oracle::apply_fold_f64(want, rows, cols, d2, rows, 0, -0.4, 1.0, -0.4);
    check_fold_parity(got, want, "fold_multi_mixed_rank");
    ++cases;
  }
  {
    constexpr int slice = 48, rows = 3 * slice, cols = 64, R = 8;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.qkv_proj", rows, cols}};
    const lora::KeyPolicy pol{
        .alias = [](const void*, std::string_view k) -> std::optional<lora::Alias> {
          if (k == "q") return lora::Alias{"blocks.0.attn.qkv_proj", 0, false};
          if (k == "k") return lora::Alias{"blocks.0.attn.qkv_proj", 48, false};
          if (k == "v") return lora::Alias{"blocks.0.attn.qkv_proj", 96, false};
          return std::nullopt;
        }};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto ak = lora_oracle::rand_f32(rng, R * cols, 0.2f), bk = lora_oracle::rand_f32(rng, slice * R, 0.2f);
    StBuilder st;
    st.add_bf16("k.lora_A.weight", {R, cols}, ak);
    st.add_bf16("k.lora_B.weight", {slice, R}, bk);
    const fs::path p = dir / "qkv_k_only.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 1.f}}, lins, pol);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto dk = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(bk)), slice, R,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(ak)), cols);
    lora_oracle::apply_fold_f64(want, rows, cols, dk, slice, slice, 1.0, 1.0, 1.0);
    for (int r = 0; r < slice; ++r)
      for (int c = 0; c < cols; ++c) require(got[r * cols + c] == w0[r * cols + c], "untouched Q slice modified");
    check_fold_parity(got, want, "fold_row_offset_qkv");
    ++cases;
  }
  {
    constexpr int rows = 64, cols = 48, R = 6;
    const std::vector<lora::Linear> lins{{"blocks.0.mlp.fc1", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto a = lora_oracle::rand_f32(rng, R * cols, 0.2f), b = lora_oracle::rand_f32(rng, rows * R, 0.2f);
    StBuilder st;
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lora_A.weight", {R, cols}, a);
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lora_B.weight", {rows, R}, b);
    const fs::path p = dir / "fc1_swap.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 1.f}}, lins, model::lora_policy());
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto b_sw = lora_oracle::swap_halves_f64(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b)), rows, R);
    const auto d = lora_oracle::matmul(b_sw, rows, R, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a)), cols);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 1.0, 1.0, 1.0);
    check_fold_parity(got, want, "fold_swiglu_swap");
    ++cases;
  }
}

void test_lokr_and_loha_fold(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(2002);
  {
    constexpr int r1 = 8, c1 = 4, r2 = 8, c2 = 16, rows = r1 * r2, cols = c1 * c2;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto w1 = lora_oracle::rand_f32(rng, r1 * c1, 0.3f), w2 = lora_oracle::rand_f32(rng, r2 * c2, 0.3f);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1", {r1, c1}, w1);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2", {r2, c2}, w2);
    const fs::path p = dir / "lokr_even.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.7f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto d = lora_oracle::kron_delta(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1)), r1, c1,
                                           lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2)), r2, c2, false);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 0.7, 1.0, 0.7);
    check_fold_parity(got, want, "fold_lokr_even");
    ++cases;
  }
  {
    constexpr int r1 = 5, c1 = 4, r2 = 8, c2 = 16, rows = r1 * r2, cols = c1 * c2;
    const std::vector<lora::Linear> lins{{"blocks.0.mlp.fc1", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto w1 = lora_oracle::rand_f32(rng, r1 * c1, 0.3f), w2 = lora_oracle::rand_f32(rng, r2 * c2, 0.3f);
    StBuilder st;
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lokr_w1", {r1, c1}, w1);
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.lokr_w2", {r2, c2}, w2);
    const fs::path p = dir / "lokr_odd_swap.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.8f}}, lins, model::lora_policy());
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto d = lora_oracle::kron_delta(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1)), r1, c1,
                                           lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2)), r2, c2, true);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 0.8, 1.0, 0.8);
    check_fold_parity(got, want, "fold_lokr_odd_swap");
    ++cases;
  }
  {
    constexpr int r1 = 6, c1 = 4, r2 = 8, c2 = 12, rows = r1 * r2, cols = c1 * c2;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto w1a = lora_oracle::rand_f32(rng, r1 * 2, 0.3f), w1b = lora_oracle::rand_f32(rng, 2 * c1, 0.3f);
    const auto w2a = lora_oracle::rand_f32(rng, r2 * 3, 0.3f), w2b = lora_oracle::rand_f32(rng, 3 * c2, 0.3f);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1_a", {r1, 2}, w1a);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1_b", {2, c1}, w1b);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_a", {r2, 3}, w2a);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_b", {3, c2}, w2b);
    st.add_scalar<float>("lycoris_blocks_0_attn_out_proj.alpha", Dtype::f32, 6.f);
    const fs::path p = dir / "lokr_decomp.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.5f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto w1 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1a)), r1, 2,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1b)), c1);
    const auto w2 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)), r2, 3,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), c2);
    const auto d = lora_oracle::kron_delta(w1, r1, c1, w2, r2, c2, false);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 1.0, 2.0, 0.5);
    check_fold_parity(got, want, "fold_lokr_decomposed");
    ++cases;
  }
  {
    constexpr int r1 = 4, c1 = 4, r2 = 8, c2 = 12, ra = 3, rb = 4, rows = r1 * r2, cols = c1 * c2;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    const auto w1 = lora_oracle::rand_f32(rng, r1 * c1, 0.3f), t2 = lora_oracle::rand_f32(rng, ra * rb, 0.3f);
    const auto w2a = lora_oracle::rand_f32(rng, ra * r2, 0.3f), w2b = lora_oracle::rand_f32(rng, rb * c2, 0.3f);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w1", {r1, c1}, w1);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_t2", {ra, rb, 1, 1}, t2);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_a", {ra, r2}, w2a);
    st.add_bf16("lycoris_blocks_0_attn_out_proj.lokr_w2_b", {rb, c2}, w2b);
    st.add_scalar<float>("lycoris_blocks_0_attn_out_proj.alpha", Dtype::f32, 4.f);
    const fs::path p = dir / "lokr_tucker_fold.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 1.f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto wa = lora_oracle::tucker_contract_wa(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)), ra, r2,
                                                    lora_oracle::bf16_to_f64(lora_oracle::to_bf16(t2)), rb);
    const auto w2 = lora_oracle::matmul(wa, r2, rb, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), c2);
    const auto d = lora_oracle::kron_delta(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1)), r1, c1, w2, r2, c2);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 1.0, 1.0, 1.0);
    check_fold_parity(got, want, "fold_lokr_tucker");
    ++cases;
  }
  for (bool tucker : {false, true}) {
    constexpr int rows = 64, cols = 48, ra = 4, rb = 6;
    const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
    auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
    for (float& v : w0) v = lora_oracle::round_bf16(v);
    StBuilder st;
    std::vector<double> d;
    if (!tucker) {
      const auto w1a = lora_oracle::rand_f32(rng, rows * rb, 0.2f), w1b = lora_oracle::rand_f32(rng, rb * cols, 0.2f);
      const auto w2a = lora_oracle::rand_f32(rng, rows * ra, 0.2f), w2b = lora_oracle::rand_f32(rng, ra * cols, 0.2f);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w1_a", {rows, rb}, w1a);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w1_b", {rb, cols}, w1b);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w2_a", {rows, ra}, w2a);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w2_b", {ra, cols}, w2b);
      d = lora_oracle::loha_delta(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1a)),
                                  lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1b)), rb,
                                  lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)),
                                  lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), ra, rows, cols);
    } else {
      const auto t1 = lora_oracle::rand_f32(rng, ra * rb, 0.2f), w1a = lora_oracle::rand_f32(rng, ra * rows, 0.2f),
                 w1b = lora_oracle::rand_f32(rng, rb * cols, 0.2f);
      const auto t2 = lora_oracle::rand_f32(rng, ra * rb, 0.2f), w2a = lora_oracle::rand_f32(rng, ra * rows, 0.2f),
                 w2b = lora_oracle::rand_f32(rng, rb * cols, 0.2f);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_t1", {ra, rb, 1, 1}, t1);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w1_a", {ra, rows}, w1a);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w1_b", {rb, cols}, w1b);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_t2", {ra, rb, 1, 1}, t2);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w2_a", {ra, rows}, w2a);
      st.add_bf16("lycoris_blocks_0_attn_out_proj.hada_w2_b", {rb, cols}, w2b);
      const auto e1 = lora_oracle::tucker_contract_wa(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1a)), ra, rows,
                                                      lora_oracle::bf16_to_f64(lora_oracle::to_bf16(t1)), rb);
      const auto e2 = lora_oracle::tucker_contract_wa(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)), ra, rows,
                                                      lora_oracle::bf16_to_f64(lora_oracle::to_bf16(t2)), rb);
      d = lora_oracle::loha_delta(e1, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1b)), rb,
                                  e2, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), rb, rows, cols);
    }
    const fs::path p = dir / (tucker ? "loha_tucker_fold.safetensors" : "loha_std_fold.safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.9f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    lora_oracle::apply_fold_f64(want, rows, cols, d, rows, 0, 0.9, 1.0, 0.9);
    check_fold_parity(got, want, tucker ? "fold_loha_tucker" : "fold_loha_std");
    ++cases;
  }
}

void test_dora_and_diff_and_h3_shapes(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(3003);
  constexpr int rows = 64, cols = 96, R = 8;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", rows, cols}};
  auto w0 = lora_oracle::rand_f32(rng, rows * cols, 0.4f);
  for (float& v : w0) v = lora_oracle::round_bf16(v);
  const auto a = lora_oracle::rand_f32(rng, R * cols, 0.15f), b = lora_oracle::rand_f32(rng, rows * R, 0.15f);
  const auto ds_out = lora_oracle::rand_pos_f32(rng, rows, 0.7f, 1.4f);
  const auto delta_lora = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b)), rows, R,
                                              lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a)), cols);

  for (float strength : {1.0f, 0.6f, 0.0f}) {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, cols}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {rows, R}, b);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 16.f);
    st.add_f32("blocks.0.attn.out_proj.dora_scale", {rows}, ds_out);
    const fs::path p = dir / ("dora_lora_" + std::to_string(int(strength * 10)) + ".safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, strength}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    lora_oracle::apply_fold_f64(want, rows, cols, delta_lora, rows, 0, strength * 2.0, 2.0, strength,
                                lora_oracle::f32_to_f64(ds_out), false);
    check_fold_parity(got, want, "dora_lora_str_" + std::to_string(strength));
    ++cases;
  }

  {
    const auto diff_w = lora_oracle::rand_f32(rng, rows * cols, 0.1f);
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.diff", {rows, cols}, diff_w);
    st.add_f32("blocks.0.attn.out_proj.dora_scale", {rows, 1}, ds_out);
    const fs::path p = dir / "dora_diff.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.75f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    lora_oracle::apply_fold_f64(want, rows, cols, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(diff_w)), rows, 0,
                                0.75, 1.0, 0.75, lora_oracle::f32_to_f64(ds_out), false);
    check_fold_parity(got, want, "dora_diff");
    ++cases;
  }

  {
    constexpr int in_rows = 256, in_cols = 5376, r = 4;
    const std::vector<lora::Linear> big_lins{{"blocks.0.attn.out_proj", in_rows, in_cols}};
    auto wb = lora_oracle::rand_f32(rng, std::size_t(in_rows) * in_cols, 0.3f);
    for (float& v : wb) v = lora_oracle::round_bf16(v);
    const auto ai = lora_oracle::rand_f32(rng, r * in_cols, 0.08f), bi = lora_oracle::rand_f32(rng, in_rows * r, 0.08f);
    const auto dsi = lora_oracle::rand_pos_f32(rng, in_cols, 0.8f, 1.2f);
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {r, in_cols}, ai);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {in_rows, r}, bi);
    st.add_f32("blocks.0.attn.out_proj.dora_scale", {1, in_cols}, dsi);
    const fs::path p = dir / "dora_input_multistrip.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 0.7f}}, big_lins);
    const auto got1 = run_fold_gpu(stack, big_lins[0].key, in_rows, in_cols, wb, stream, std::size_t(1) << 20);
    const auto got2 = run_fold_gpu(stack, big_lins[0].key, in_rows, in_cols, wb, stream, std::size_t(1) << 20);
    require(got1 == got2, "input-axis DoRA 2-pass strip must be bit-deterministic");
    auto want = lora_oracle::f32_to_f64(wb);
    const auto di = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(bi)), in_rows, r,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(ai)), in_cols);
    lora_oracle::apply_fold_f64(want, in_rows, in_cols, di, in_rows, 0, 0.7, 1.0, 0.7, lora_oracle::f32_to_f64(dsi), true);
    check_fold_parity(got1, want, "dora_input_axis_5376_multistrip");
    ++cases;
  }

  {
    const auto a8 = lora_oracle::to_e4m3(a), b8 = lora_oracle::to_e4m3(b);
    StBuilder st;
    st.add_f8("blocks.0.attn.out_proj.lora_A.weight", {R, cols}, a8);
    st.add_f8("blocks.0.attn.out_proj.lora_B.weight", {rows, R}, b8);
    const fs::path p = dir / "fold_fp8.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 1.f}}, lins);
    const auto got = run_fold_gpu(stack, lins[0].key, rows, cols, w0, stream);
    auto want = lora_oracle::f32_to_f64(w0);
    const auto d8 = lora_oracle::matmul(lora_oracle::e4m3_to_f64(b8), rows, R, lora_oracle::e4m3_to_f64(a8), cols);
    lora_oracle::apply_fold_f64(want, rows, cols, d8, rows, 0, 1.0, 1.0, 1.0);
    check_fold_parity(got, want, "fold_f8_e4m3", 55.0, 1e-2);
    ++cases;
  }

  {
    constexpr int adaln_rows = 96768, adaln_cols = 8, ar = 4;
    const std::vector<lora::Linear> h3_lins{
        {"diffusion_model.blocks.0.adaln_proj.linear", adaln_rows, adaln_cols, 0, lora::BranchKind::shadow_fold, true},
        {"diffusion_model.final_layer.video_out", 384, 5376, 96, lora::BranchKind::shadow_fold, true},
    };
    auto wa = lora_oracle::rand_f32(rng, adaln_rows * adaln_cols, 0.3f);
    for (float& v : wa) v = lora_oracle::round_bf16(v);
    const auto aa = lora_oracle::rand_f32(rng, ar * adaln_cols, 0.15f), ba = lora_oracle::rand_f32(rng, adaln_rows * ar, 0.15f);
    auto wp = lora_oracle::rand_f32(rng, 384 * 5376, 0.2f);
    for (float& v : wp) v = lora_oracle::round_bf16(v);
    const auto ap = lora_oracle::rand_f32(rng, 4 * 5376, 0.1f), bp = lora_oracle::rand_f32(rng, 96 * 4, 0.1f);
    StBuilder st;
    st.add_bf16("diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight", {ar, adaln_cols}, aa);
    st.add_bf16("diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight", {adaln_rows, ar}, ba);
    st.add_bf16("diffusion_model.final_layer.video_out.lora_A.weight", {4, 5376}, ap);
    st.add_bf16("diffusion_model.final_layer.video_out.lora_B.weight", {96, 4}, bp);
    const fs::path p = dir / "fold_h3_adaln_pdd.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{p, 1.f}}, h3_lins);
    const auto got_a = run_fold_gpu(stack, h3_lins[0].key, adaln_rows, adaln_cols, wa, stream);
    auto want_a = lora_oracle::f32_to_f64(wa);
    const auto da = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(ba)), adaln_rows, ar,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(aa)), adaln_cols);
    lora_oracle::apply_fold_f64(want_a, adaln_rows, adaln_cols, da, adaln_rows, 0, 1.0, 1.0, 1.0);
    check_fold_parity(got_a, want_a, "fold_h3_adaln_96768x8");

    const auto got_p = run_fold_gpu(stack, h3_lins[1].key, 384, 5376, wp, stream);
    auto want_p = lora_oracle::f32_to_f64(wp);
    const auto dp = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(bp)), 96, 4,
                                        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(ap)), 5376);
    lora_oracle::apply_fold_f64(want_p, 384, 5376, dp, 96, 0, 1.0, 1.0, 1.0);
    for (std::size_t i = std::size_t(96) * 5376; i < wp.size(); ++i)
      require(got_p[i] == wp[i], "PDD untouched heads 1..3 modified");
    check_fold_parity(got_p, want_p, "fold_h3_pdd_384x5376");
    ++cases;
  }
}

}

int main() {
  return test_gpu::run("lora_fold_universal", [] {
    const check::ScratchDir scratch("lora_fold_universal");
    auto stream = gpu::Stream::create(false, true);
    int cases = 0;
    test_lora_ranks_and_stacks(scratch.dir, stream.get(), cases);
    test_gpu::VramScope vram;
    test_lokr_and_loha_fold(scratch.dir, stream.get(), cases);
    test_dora_and_diff_and_h3_shapes(scratch.dir, stream.get(), cases);
    require(cases == 24, "expected 24 GPU fold cases, ran " + std::to_string(cases));
    vram.check_clean("lora_fold_universal");
  });
}
