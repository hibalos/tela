#include "common/test_support.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/safetensors_cuda.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"
#include "common/lora_oracle.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/lora_policy.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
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

constexpr int k_adaln_rows = 18 * model::hidden;
constexpr int k_adaln_cols = model::curve_dim;

void populate_minimal_h3_heap(model::Model& m, Rng& rng, int pdd_steps, cudaStream_t stream,
                              std::vector<bf16>& out_adaln0, std::vector<float>& out_adaln0_b,
                              std::vector<bf16>& out_vp, std::vector<float>& out_vp_b,
                              std::vector<bf16>& out_ha, std::vector<float>& out_ha_b,
                              std::vector<bf16>& out_vo_bank, std::vector<float>& out_vo_b_bank,
                              std::vector<float>& out_vo_raw, std::vector<float>& out_vo_b_raw) {
  auto alloc_upload_bf16 = [&](const std::vector<bf16>& h) -> const bf16* {
    void* p = m.heap.alloc(h.size() * sizeof(bf16), 256);
    test_gpu::upload_vec(p, h, stream);
    return static_cast<const bf16*>(p);
  };
  auto alloc_upload_f32 = [&](const std::vector<float>& h) -> const float* {
    void* p = m.heap.alloc(h.size() * sizeof(float), 256);
    test_gpu::upload_vec(p, h, stream);
    return static_cast<const float*>(p);
  };

  out_adaln0 = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(k_adaln_rows) * k_adaln_cols, 0.25f));
  out_adaln0_b = lora_oracle::rand_f32(rng, k_adaln_rows, 0.25f);
  for (float& v : out_adaln0_b) v = lora_oracle::round_bf16(v);
  out_vp = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(model::hidden) * model::video_in, 0.25f));
  out_vp_b = lora_oracle::rand_f32(rng, model::hidden, 0.25f);
  out_ha = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, std::size_t(2 * model::hidden) * k_adaln_cols, 0.25f));
  out_ha_b = lora_oracle::rand_f32(rng, 2 * model::hidden, 0.25f);
  for (float& v : out_ha_b) v = lora_oracle::round_bf16(v);

  const std::size_t one_w = std::size_t(model::video_in) * model::hidden, one_b = model::video_in;
  out_vo_raw = lora_oracle::rand_f32(rng, std::size_t(pdd_steps) * one_w, 0.2f);
  for (float& v : out_vo_raw) v = lora_oracle::round_bf16(v);
  out_vo_b_raw = lora_oracle::rand_f32(rng, std::size_t(pdd_steps) * one_b, 0.2f);
  out_vo_bank.resize(out_vo_raw.size());
  out_vo_b_bank = out_vo_b_raw;
  for (int k = 0; k < pdd_steps; ++k) {
    for (std::size_t i = 0; i < one_w; ++i)
      out_vo_bank[std::size_t(k) * one_w + i] =
          __float2bfloat16_rn(k == 0 ? out_vo_raw[i] : out_vo_raw[i] + out_vo_raw[std::size_t(k) * one_w + i]);
    if (k > 0)
      for (std::size_t i = 0; i < one_b; ++i) out_vo_b_bank[std::size_t(k) * one_b + i] += out_vo_b_raw[i];
  }

  model::Weights& w = m.weights;
  w.has_audio = false;
  w.head.pdd_steps = pdd_steps;
  w.head.pdd_audio_steps = 1;
  w.head.kind = pdd_steps > 1 ? model::HeadKind::pdd : model::HeadKind::plain;
  w.io.video_patch = alloc_upload_bf16(out_vp);
  w.io.video_patch_bias = alloc_upload_f32(out_vp_b);
  w.io.head_adaln = alloc_upload_bf16(out_ha);
  w.io.head_adaln_bias = alloc_upload_f32(out_ha_b);
  w.base_io = w.io;
  w.head.video_w = alloc_upload_bf16(out_vo_bank);
  w.head.video_b = alloc_upload_f32(out_vo_b_bank);
  w.head.base_video_w = w.head.video_w;
  w.head.base_video_b = w.head.video_b;
  w.blocks[0].adaln = alloc_upload_bf16(out_adaln0);
  w.blocks[0].adaln_bias = alloc_upload_f32(out_adaln0_b);
  w.blocks[0].base_adaln = w.blocks[0].adaln;
  w.blocks[0].base_adaln_bias = w.blocks[0].adaln_bias;
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void test_shadow_fold_parity_and_pdd(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(5001);
  model::Model m;
  std::vector<bf16> ad0, vp, ha, vo_bank;
  std::vector<float> ad0_b, vp_b, ha_b, vo_b_bank, vo_raw, vo_b_raw;
  populate_minimal_h3_heap(m, rng, 1, stream, ad0, ad0_b, vp, vp_b, ha, ha_b, vo_bank, vo_b_bank, vo_raw, vo_b_raw);

  const auto aa = lora_oracle::rand_f32(rng, 4 * k_adaln_cols, 0.1f), ba = lora_oracle::rand_f32(rng, k_adaln_rows * 4, 0.1f);
  const auto avp = lora_oracle::rand_f32(rng, 4 * model::video_in, 0.1f), bvp = lora_oracle::rand_f32(rng, model::hidden * 4, 0.1f);
  const auto aha = lora_oracle::rand_f32(rng, 4 * k_adaln_cols, 0.1f), bha = lora_oracle::rand_f32(rng, 2 * model::hidden * 4, 0.1f);
  const auto ad0_db = lora_oracle::rand_f32(rng, k_adaln_rows, 0.1f);
  StBuilder st;
  st.add_bf16("blocks.0.adaln_proj.linear.lora_A.weight", {4, k_adaln_cols}, aa);
  st.add_bf16("blocks.0.adaln_proj.linear.lora_B.weight", {k_adaln_rows, 4}, ba);
  st.add_f32("blocks.0.adaln_proj.linear.diff_b", {k_adaln_rows}, ad0_db);
  st.add_bf16("video_patch_proj.lora_A.weight", {4, model::video_in}, avp);
  st.add_bf16("video_patch_proj.lora_B.weight", {model::hidden, 4}, bvp);
  st.add_bf16("final_layer.adaln_proj.linear.lora_A.weight", {4, k_adaln_cols}, aha);
  st.add_bf16("final_layer.adaln_proj.linear.lora_B.weight", {2 * model::hidden, 4}, bha);
  const fs::path lp = dir / "shadow_parity.safetensors";
  st.write(lp);

  const auto h3_lin = model::linears_for(m.weights);
  const lora::Stack br_stack = lora::open(std::array<lora::File, 1>{lora::File{lp, 0.8f, lora::Apply::branch}}, h3_lin.all, model::lora_policy());
  model::attach_branches(m, br_stack, stream);
  require(m.weights.blocks[0].adaln != m.weights.blocks[0].base_adaln, "adaln shadow-folded");
  require(m.weights.blocks[0].adaln_bias != m.weights.blocks[0].base_adaln_bias, "adaln_bias shadow-folded");
  require(m.weights.io.video_patch != m.weights.base_io.video_patch, "video_patch shadow-folded");
  require(m.weights.io.head_adaln != m.weights.base_io.head_adaln, "head_adaln shadow-folded");

  const auto got_ad0 = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
  auto want_ad0 = lora_oracle::bf16_to_f64(ad0);
  const auto d_ad0 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(ba)), k_adaln_rows, 4,
                                         lora_oracle::bf16_to_f64(lora_oracle::to_bf16(aa)), k_adaln_cols);
  lora_oracle::apply_fold_f64(want_ad0, k_adaln_rows, k_adaln_cols, d_ad0, k_adaln_rows, 0, 0.8, 1.0, 0.8);
  std::vector<float> got_ad0_f(got_ad0.size());
  for (std::size_t i = 0; i < got_ad0.size(); ++i) got_ad0_f[i] = __bfloat162float(got_ad0[i]);
  require(lora_oracle::psnr_db(got_ad0_f, want_ad0) >= 55.0, "adaln shadow-fold PSNR >= 55 dB");

  const auto got_ad0_b = test_gpu::download_vec<float>(m.weights.blocks[0].adaln_bias, ad0_b.size(), stream);
  for (std::size_t i = 0; i < ad0_b.size(); ++i)
    require(std::fabs(got_ad0_b[i] - lora_oracle::round_bf16(ad0_b[i] + 0.8f * ad0_db[i])) < 1e-4f, "adaln diff_b parity");
  ++cases;

  model::Model mp;
  std::vector<bf16> p_ad0, p_vp, p_ha, p_vo_bank;
  std::vector<float> p_ad0_b, p_vp_b, p_ha_b, p_vo_b_bank, p_vo_raw, p_vo_b_raw;
  populate_minimal_h3_heap(mp, rng, 4, stream, p_ad0, p_ad0_b, p_vp, p_vp_b, p_ha, p_ha_b, p_vo_bank, p_vo_b_bank,
                           p_vo_raw, p_vo_b_raw);
  const auto p_h3 = model::linears_for(mp.weights);
  const auto avo = lora_oracle::rand_f32(rng, 4 * model::hidden, 0.08f), bvo = lora_oracle::rand_f32(rng, model::video_in * 4, 0.08f);
  const auto dora_vo = lora_oracle::rand_pos_f32(rng, model::video_in, 0.8f, 1.2f);
  const auto db_vo = lora_oracle::rand_f32(rng, model::video_in, 0.1f);
  StBuilder stp;
  stp.add_bf16("final_layer.video_out.lora_A.weight", {4, model::hidden}, avo);
  stp.add_bf16("final_layer.video_out.lora_B.weight", {model::video_in, 4}, bvo);
  stp.add_f32("final_layer.video_out.dora_scale", {model::video_in}, dora_vo);
  stp.add_f32("final_layer.video_out.diff_b", {model::video_in}, db_vo);
  const fs::path pp = dir / "pdd4_single_dora.safetensors";
  stp.write(pp);
  const lora::Stack p_stack = lora::open(std::array<lora::File, 1>{lora::File{pp, 0.7f, lora::Apply::branch}}, p_h3.all, model::lora_policy());
  model::attach_branches(mp, p_stack, stream);
  const auto got_vo_b = test_gpu::download_vec<float>(mp.weights.head.video_b, p_vo_b_bank.size(), stream);
  for (int k = 0; k < 4; ++k) {
    for (int i = 0; i < model::video_in; ++i) {
      const float base_sum = (k == 0 ? p_vo_b_raw[i] : p_vo_b_raw[i] + p_vo_b_raw[std::size_t(k) * model::video_in + i]);
      const float want_b = base_sum + 0.7f * db_vo[i];
      require(std::fabs(got_vo_b[std::size_t(k) * model::video_in + i] - want_b) < 1e-4f, "PDD4 diff_b propagated to all 4 heads");
    }
  }
  const auto got_vo_w = test_gpu::download_vec<bf16>(mp.weights.head.video_w, p_vo_bank.size(), stream);
  auto raw_ref = lora_oracle::f32_to_f64(p_vo_raw);
  const auto dvo = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(bvo)), model::video_in, 4,
                                       lora_oracle::bf16_to_f64(lora_oracle::to_bf16(avo)), model::hidden);
  lora_oracle::apply_fold_f64(raw_ref, 4 * model::video_in, model::hidden, dvo, model::video_in, 0, 0.7, 1.0, 0.7,
                              lora_oracle::f32_to_f64(dora_vo), false);
  const std::size_t one_w = std::size_t(model::video_in) * model::hidden;
  std::vector<double> bank_ref(raw_ref.size());
  std::vector<float> got_vo_f(got_vo_w.size());
  for (int k = 0; k < 4; ++k) {
    for (std::size_t i = 0; i < one_w; ++i) {
      bank_ref[std::size_t(k) * one_w + i] = k == 0 ? raw_ref[i] : (raw_ref[i] + raw_ref[std::size_t(k) * one_w + i]);
      got_vo_f[std::size_t(k) * one_w + i] = __bfloat162float(got_vo_w[std::size_t(k) * one_w + i]);
    }
  }
  require(lora_oracle::psnr_db(got_vo_f, bank_ref) >= 50.0, "PDD4 DoRA shadow-fold across all 4 heads");
  ++cases;
}

void test_streamed_parked_borrowed_rollback_clear_hotswap(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(5002);
  {
    model::Block b{};
    b.norm1 = reinterpret_cast<const bf16*>(0x10000);
    b.base_adaln = reinterpret_cast<const bf16*>(0x12000);
    b.adaln = reinterpret_cast<const bf16*>(0x90000);
    b.base_adaln_bias = reinterpret_cast<const float*>(0x14000);
    b.adaln_bias = reinterpret_cast<const float*>(0x94000);
    const model::Block rb = model::rebase_block_header(b, 0x10000, 0x50000);
    require(reinterpret_cast<std::uintptr_t>(rb.norm1) == 0x50000, "norm1 rebased");
    require(rb.adaln == b.adaln && rb.adaln_bias == b.adaln_bias, "branch_heap adaln pointers preserved on rebase");

    model::Block b_base = b;
    b_base.adaln = b_base.base_adaln;
    b_base.adaln_bias = b_base.base_adaln_bias;
    const model::Block rb2 = model::rebase_block_header(b_base, 0x10000, 0x50000);
    require(reinterpret_cast<std::uintptr_t>(rb2.adaln) == 0x52000 &&
                reinterpret_cast<std::uintptr_t>(rb2.adaln_bias) == 0x54000, "base adaln pointers rebased");
    ++cases;
  }

  model::Model m;
  std::vector<bf16> ad0, vp, ha, vo_bank;
  std::vector<float> ad0_b, vp_b, ha_b, vo_b_bank, vo_raw, vo_b_raw;
  populate_minimal_h3_heap(m, rng, 1, stream, ad0, ad0_b, vp, vp_b, ha, ha_b, vo_bank, vo_b_bank, vo_raw, vo_b_raw);
  const auto h3_lin = model::linears_for(m.weights);

  StBuilder st_a, st_b;
  st_a.add_bf16("blocks.0.adaln_proj.linear.lora_A.weight", {4, k_adaln_cols}, lora_oracle::rand_f32(rng, 4 * k_adaln_cols, 0.1f));
  st_a.add_bf16("blocks.0.adaln_proj.linear.lora_B.weight", {k_adaln_rows, 4}, lora_oracle::rand_f32(rng, k_adaln_rows * 4, 0.1f));
  st_b.add_bf16("blocks.0.adaln_proj.linear.lora_A.weight", {4, k_adaln_cols}, lora_oracle::rand_f32(rng, 4 * k_adaln_cols, 0.1f));
  st_b.add_bf16("blocks.0.adaln_proj.linear.lora_B.weight", {k_adaln_rows, 4}, lora_oracle::rand_f32(rng, k_adaln_rows * 4, 0.1f));
  const fs::path pa = dir / "swap_a.safetensors", pb = dir / "swap_b.safetensors";
  st_a.write(pa);
  st_b.write(pb);
  const lora::Stack sa = lora::open(std::array<lora::File, 1>{lora::File{pa, 1.f, lora::Apply::branch}}, h3_lin.all, model::lora_policy());
  const lora::Stack sb = lora::open(std::array<lora::File, 1>{lora::File{pb, 1.f, lora::Apply::branch}}, h3_lin.all, model::lora_policy());

  m.heap.park(stream);
  require(m.heap.is_parked() && m.heap.mapped() == 0, "heap parked");
  model::attach_branches(m, sa, stream);
  require(m.weights.blocks[0].adaln != m.weights.blocks[0].base_adaln, "attach_branches succeeded while heap parked");
  const auto parked_got = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
  m.heap.restore(stream);
  model::attach_branches(m, sa, stream);
  const auto restored_got = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
  require(std::memcmp(parked_got.data(), restored_got.data(), ad0.size() * sizeof(bf16)) == 0,
          "parked vs mapped attach_branches bit-identical");
  ++cases;

  {
    model::Model mb;
    const fs::path raw_file = dir / "borrowed_adaln.bin";
    {
      FILE* f = os::open_file_write(raw_file);
      require(f != nullptr, "open_file_write borrowed_adaln.bin");
      require(std::fwrite(ad0.data(), sizeof(bf16), ad0.size(), f) == ad0.size(), "fwrite borrowed_adaln.bin");
      require(std::fclose(f) == 0, "fclose borrowed_adaln.bin");
    }
    auto mapped = std::make_shared<os::MappedFile>(raw_file);
    mb.heap.ensure_granularity();
    const std::size_t ad_bytes = ad0.size() * sizeof(bf16);
    mb.heap.reserve_host(ad_bytes + 4096);
    void* va = mb.heap.alloc_unmapped(ad_bytes, 256, mapped, 0, false);
    mb.weights.has_audio = false;
    mb.weights.blocks[0].adaln = static_cast<const bf16*>(va);
    mb.weights.blocks[0].base_adaln = static_cast<const bf16*>(va);
    model::attach_branches(mb, sa, stream);
    const auto borrowed_got = test_gpu::download_vec<bf16>(mb.weights.blocks[0].adaln, ad0.size(), stream);
    require(std::memcmp(borrowed_got.data(), restored_got.data(), ad0.size() * sizeof(bf16)) == 0,
            "borrowed file-backed base read matches mapped base read");
    ++cases;
  }

  {
    const auto prev_gen = m.weights.branch_generation;
    const bf16* prev_adaln = m.weights.blocks[0].adaln;
    const std::uintptr_t prev_heap_base = m.branch_heap.base_address();
    StBuilder bad_basis;
    bad_basis.add_bf16("proj_out.basis_proj.lora_A.weight", {8, model::hidden}, lora_oracle::rand_f32(rng, 8 * model::hidden, 0.05f));
    const fs::path bad_p = dir / "bad_basis_rollback.safetensors";
    bad_basis.write(bad_p);
    const lora::Stack bad_stack = lora::open(std::array<lora::File, 1>{lora::File{bad_p, 1.f, lora::Apply::branch}}, h3_lin.all, model::lora_policy());
    const std::string err = check::error_of([&] { model::attach_branches(m, bad_stack, stream); });
    require(!err.empty(), "bad_basis must throw");
    require(m.weights.branch_generation == prev_gen && m.weights.blocks[0].adaln == prev_adaln &&
                m.branch_heap.base_address() == prev_heap_base, "atomic rollback preserved prior live branches");
    ++cases;
  }

  {
    static_assert(noexcept(model::clear_branches(m, false)), "clear_branches must be noexcept");
    const auto gen_before = m.weights.branch_generation;
    model::clear_branches(m, false);
    require(m.weights.branch_generation == gen_before + 1, "clear_branches bumps generation");
    require(m.weights.blocks[0].adaln == m.weights.blocks[0].base_adaln &&
                m.weights.io.video_patch == m.weights.base_io.video_patch, "base pointers restored");
    const auto base_now = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
    require(std::memcmp(base_now.data(), ad0.data(), ad0.size() * sizeof(bf16)) == 0, "base bytes bit-identical");
    ++cases;
  }

  {
    model::attach_branches(m, sa, stream);
    const auto g1 = m.weights.branch_generation;
    const auto out_a = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
    model::attach_branches(m, sb, stream);
    const auto g2 = m.weights.branch_generation;
    const auto out_b = test_gpu::download_vec<bf16>(m.weights.blocks[0].adaln, ad0.size(), stream);
    model::clear_branches(m, false);
    const auto g3 = m.weights.branch_generation;
    require(g1 < g2 && g2 < g3, "hot-swap monotonically bumps branch_generation");
    require(std::memcmp(out_a.data(), out_b.data(), ad0.size() * sizeof(bf16)) != 0, "hot-swap changed active weights");
    const lora::Factors f1 = lora::Factors::make_lora(reinterpret_cast<const bf16*>(0x1000), reinterpret_cast<const bf16*>(0x2000), 8, 64, 1.f, 1.f, 1.f, 0);
    const lora::Factors f2 = lora::Factors::make_lora(reinterpret_cast<const bf16*>(0x1000), reinterpret_cast<const bf16*>(0x3000), 8, 64, 1.f, 1.f, 1.f, 0);
    require(lora::hash(f1) != lora::hash(f2), "lora::hash distinguishes factor pointers");
    ++cases;
  }
}

void test_quantize_export_cond_bias_and_blas_stride_w(const fs::path& dir, cudaStream_t stream, int& cases) {
  Rng rng(5003);
  {
    const auto h3_lin = model::linears_for(false, 1, 1);
    StBuilder st;
    st.add_bf16("blocks.0.adaln_proj.linear.lora_A.weight", {4, k_adaln_cols}, lora_oracle::rand_f32(rng, 4 * k_adaln_cols, 0.1f));
    st.add_bf16("blocks.0.adaln_proj.linear.lora_B.weight", {k_adaln_rows, 4}, lora_oracle::rand_f32(rng, k_adaln_rows * 4, 0.1f));
    const fs::path lp = dir / "adaln_only_fold.safetensors";
    st.write(lp);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{lp, 1.f, lora::Apply::fold}}, h3_lin.all, model::lora_policy());
    require(lora::factor_bytes(stack, lora::Apply::fold, h3_lin.block_adalns()[0].key) > 0, "adaln-only fold factor_bytes > 0");
    require(lora::factor_bytes(stack, lora::Apply::fold, h3_lin.block_gemms()[0].key) == 0, "block gemms untouched");
    ++cases;
  }

  {
    const std::string pfx = "model.diffusion_model.";
    StBuilder ckpt;
    const auto ad_w = lora_oracle::rand_f32(rng, std::size_t(k_adaln_rows) * k_adaln_cols, 0.2f);
    const auto ad_b = lora_oracle::rand_f32(rng, k_adaln_rows, 0.2f);
    const auto vp_w = lora_oracle::rand_f32(rng, std::size_t(model::hidden) * model::video_in, 0.2f);
    const auto vp_b = lora_oracle::rand_f32(rng, model::hidden, 0.2f);
    const auto ha_w = lora_oracle::rand_f32(rng, std::size_t(2 * model::hidden) * k_adaln_cols, 0.2f);
    const auto ha_b = lora_oracle::rand_f32(rng, 2 * model::hidden, 0.2f);
    const auto vo_w = lora_oracle::rand_f32(rng, std::size_t(model::video_in) * model::hidden, 0.2f);
    const auto vo_b = lora_oracle::rand_f32(rng, model::video_in, 0.2f);
    const auto cond_b = lora_oracle::rand_f32(rng, model::hidden, 0.2f);
    ckpt.add_f32(pfx + "adaln_t_table", {model::curve_rows, k_adaln_cols}, std::vector<float>(model::curve_rows * k_adaln_cols, 0.f));
    ckpt.add_f32(pfx + "rope.inv_freq", {model::rope_freqs}, std::vector<float>(model::rope_freqs, 1.f));
    ckpt.add_bf16(pfx + "final_layer.norm.weight", {model::hidden}, std::vector<float>(model::hidden, 1.f));
    ckpt.add_bf16(pfx + "token_refiner.final_norm.weight", {model::hidden}, std::vector<float>(model::hidden, 1.f));
    ckpt.add_bf16(pfx + "video_patch_proj.weight", {model::hidden, model::video_in}, vp_w);
    ckpt.add_f32(pfx + "video_patch_proj.bias", {model::hidden}, vp_b);
    ckpt.add_bf16(pfx + "final_layer.adaln_proj.linear.weight", {2 * model::hidden, k_adaln_cols}, ha_w);
    ckpt.add_f32(pfx + "final_layer.adaln_proj.linear.bias", {2 * model::hidden}, ha_b);
    ckpt.add_bf16(pfx + "final_layer.video_out.weight", {model::video_in, model::hidden}, vo_w);
    ckpt.add_f32(pfx + "final_layer.video_out.bias", {model::video_in}, vo_b);
    ckpt.add_bf16(pfx + "condition_proj.weight", {model::hidden, model::text_dim}, std::vector<float>(std::size_t(model::hidden) * model::text_dim, 0.f));
    ckpt.add_bf16(pfx + "condition_proj.bias", {model::hidden}, cond_b);

    const std::vector<float> zero_h(model::hidden, 0.f), zero_hd(model::head_dim, 0.f);
    for (int i = 0; i < model::refiner_block_count; ++i) {
      const std::string at = pfx + "token_refiner.blocks." + std::to_string(i) + ".";
      ckpt.add_bf16(at + "norm1.weight", {model::hidden}, zero_h);
      ckpt.add_bf16(at + "norm2.weight", {model::hidden}, zero_h);
      ckpt.add_bf16(at + "attn.q_norm.weight", {model::head_dim}, zero_hd);
      ckpt.add_bf16(at + "attn.k_norm.weight", {model::head_dim}, zero_hd);
      ckpt.add_bf16(at + "attn.qkv_proj.weight", {3 * model::heads * model::head_dim, model::hidden},
                    std::vector<float>(std::size_t(3 * model::heads * model::head_dim) * model::hidden, 0.f));
      ckpt.add_bf16(at + "attn.out_proj.weight", {model::hidden, model::heads * model::head_dim},
                    std::vector<float>(std::size_t(model::hidden) * model::heads * model::head_dim, 0.f));
      ckpt.add_bf16(at + "mlp.fc1.weight", {2 * model::ffn, model::hidden},
                    std::vector<float>(std::size_t(2 * model::ffn) * model::hidden, 0.f));
      ckpt.add_bf16(at + "mlp.fc2.weight", {model::hidden, model::ffn},
                    std::vector<float>(std::size_t(model::hidden) * model::ffn, 0.f));
    }
    const std::vector<float> zero_ad(std::size_t(k_adaln_rows) * k_adaln_cols, 0.f), zero_adb(k_adaln_rows, 0.f);
    for (int i = 0; i < model::block_count; ++i) {
      const std::string at = pfx + "blocks." + std::to_string(i) + ".";
      ckpt.add_bf16(at + "norm1.weight", {model::hidden}, zero_h);
      ckpt.add_bf16(at + "norm2.weight", {model::hidden}, zero_h);
      ckpt.add_bf16(at + "attn.q_norm.weight", {model::head_dim}, zero_hd);
      ckpt.add_bf16(at + "attn.k_norm.weight", {model::head_dim}, zero_hd);
      ckpt.add_bf16(at + "adaln_proj.linear.weight", {k_adaln_rows, k_adaln_cols}, i == 0 ? ad_w : zero_ad);
      ckpt.add_f32(at + "adaln_proj.linear.bias", {k_adaln_rows}, i == 0 ? ad_b : zero_adb);
    }
    const fs::path ckpt_p = dir / "export_prefix_ckpt.safetensors";
    ckpt.write(ckpt_p);

    const auto db_vp = lora_oracle::rand_f32(rng, model::hidden, 0.25f);
    const auto db_cond = lora_oracle::rand_f32(rng, model::hidden, 0.25f);
    const auto avp = lora_oracle::rand_f32(rng, 4 * model::video_in, 0.1f), bvp = lora_oracle::rand_f32(rng, model::hidden * 4, 0.1f);
    StBuilder lp_st;
    lp_st.add_bf16("video_patch_proj.lora_A.weight", {4, model::video_in}, avp);
    lp_st.add_bf16("video_patch_proj.lora_B.weight", {model::hidden, 4}, bvp);
    lp_st.add_f32("video_patch_proj.diff_b", {model::hidden}, db_vp);
    lp_st.add_f32("condition_proj.diff_b", {model::hidden}, db_cond);
    const fs::path lp = dir / "export_prefix_lora.safetensors";
    lp_st.write(lp);

    const Safetensors st_ckpt(ckpt_p);
    const auto h3_lin = model::linears_for(false, 1, 1);
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{lp, 1.f, lora::Apply::fold}}, h3_lin.all, model::lora_policy());
    std::optional<Safetensors> ov;
    Heap dummy_heap, sc;
    auto load = model::detail::make_load(ckpt_p, st_ckpt, stack, dummy_heap, stream, {}, ov);
    const auto prefix = model::detail::prepare_export_prefix(load, h3_lin, false);
    require(prefix.folded_biases.size() == 2, "export prefix folds video_patch_proj.bias and condition_proj.bias");
    load.values = static_cast<float*>(sc.alloc(prefix.max_value_bytes));
    load.stage = sc.alloc(prefix.max_stage_bytes);
    load.factors = sc.alloc(prefix.max_factor_bytes);
    load.fold_scratch_bytes = std::size_t(16) << 20;
    load.fold_scratch = sc.alloc(load.fold_scratch_bytes);
    void* d_ref_out = sc.alloc(prefix.max_ref_bf16_bytes);
    const fs::path out_p = dir / "exported_prefix.safetensors";
    SafetensorsStreamWriter writer(out_p, prefix.specs, {});
    model::detail::write_export_prefix(load, prefix, d_ref_out, writer);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    writer.finish();

    const Safetensors exported(out_p);
    std::vector<float> got_vpb(model::hidden), got_condb(model::hidden);
    read_into(exported, pfx + "video_patch_proj.bias", got_vpb.data(), model::hidden);
    read_into(exported, pfx + "condition_proj.bias", got_condb.data(), model::hidden);
    for (int i = 0; i < model::hidden; ++i) {
      require(std::fabs(got_vpb[i] - (vp_b[i] + db_vp[i])) < 1e-4f, "exported video_patch_proj.bias folded");
      require(std::fabs(got_condb[i] - lora_oracle::round_bf16(lora_oracle::round_bf16(cond_b[i]) + db_cond[i])) < 1e-2f,
              "exported condition_proj.bias folded");
    }
    ++cases;
    ++cases;
  }

  {
    constexpr int B = 4, M = 32, N = 16, K = 32;
    const auto w_batched = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, B * K * N, 0.3f));
    const auto x_mat = lora_oracle::to_bf16(lora_oracle::rand_f32(rng, M * K, 0.3f));
    DeviceBuf<bf16> dw(w_batched), dx(x_mat), dy0(B * M * N), dy1(B * M * N);
    DeviceBuf<std::uint8_t> ws(std::size_t(4) << 20);
    linear::DenseGemm g{};
    g.w = dw.ptr; g.x = dx.ptr; g.y = dy0.ptr;
    g.m = M; g.n = N; g.k = K;
    g.ab_type = CUDA_R_16BF; g.cd_type = CUDA_R_16BF; g.compute = CUBLAS_COMPUTE_32F;
    g.ldx = K; g.stride_x = 0; g.ldy = N; g.stride_y = M * N; g.batches = B;
    g.alpha = 1.f; g.beta = 0.f; g.min_align = 16;
    g.workspace = ws.ptr; g.workspace_bytes = ws.bytes();
    g.ldw = N; g.stride_w = 0; g.trans_w = false; g.trans_x = false;
    require(linear::try_dense_gemm(g, stream), "stride_w == 0 batched GEMM");
    g.y = dy1.ptr;
    g.stride_w = std::int64_t(K) * N;
    require(linear::try_dense_gemm(g, stream), "stride_w != 0 batched GEMM");
    const auto h0 = test_gpu::download_vec<bf16>(dy0.ptr, B * M * N, stream);
    const auto h1 = test_gpu::download_vec<bf16>(dy1.ptr, B * M * N, stream);
    require(std::memcmp(h0.data(), h1.data(), M * N * sizeof(bf16)) == 0, "batch 0 matches between stride_w 0 and nonzero");
    require(std::memcmp(h0.data() + M * N, h1.data() + M * N, M * N * sizeof(bf16)) != 0,
            "batch 1 diverges when stride_w != 0 (AlgoKey cache isolated)");
    ++cases;
  }
}

}

int main() {
  return test_gpu::run("lora_h3_lifecycle", [] {
    const check::ScratchDir scratch("lora_h3_lifecycle");
    auto stream = gpu::Stream::create(false, true);
    int cases = 0;
    test_shadow_fold_parity_and_pdd(scratch.dir, stream.get(), cases);
    test_gpu::VramScope vram;
    test_streamed_parked_borrowed_rollback_clear_hotswap(scratch.dir, stream.get(), cases);
    test_quantize_export_cond_bias_and_blas_stride_w(scratch.dir, stream.get(), cases);
    require(cases == 12, "expected 12 H3 lifecycle cases, ran " + std::to_string(cases));
    vram.check_clean("lora_h3_lifecycle");
  });
}
