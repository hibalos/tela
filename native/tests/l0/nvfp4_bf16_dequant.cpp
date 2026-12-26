#include "common/test_support.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/qwen3vl/qwen3vl.h"
#include "common/nvfp4_oracle.h"
#include "common/gpu_support.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace te = tela::text_encoder;
namespace nv = tela::linear::nvfp4;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct Quant { std::vector<std::uint8_t> codes, sf; std::vector<float> f32; float s2 = 0.0f; };

Quant quantize_ref(Rng& rng, int rows, int cols, double scale, bool had16 = false) {
  const auto src = test_gpu::rand_uniform_f32(rng, sz(rows, cols), scale);
  Quant q{std::vector<std::uint8_t>(sz(rows, cols / 2)), std::vector<std::uint8_t>(sz(rows, cols / nv::k_block_elems)),
          std::vector<float>(sz(rows, cols)), 0.0f};
  nv::quantize_host(src.data(), rows, cols, q.codes.data(), q.sf.data(), &q.s2, had16, true);
  nv::dequantize_host(q.codes.data(), q.sf.data(), q.s2, rows, cols, q.f32.data(), had16);
  return q;
}

// Power-of-two weight_scale_2 and one power-of-two scale per 32-column pair make the W4A8 e4m3 re-expression
// exact, so native W4A8 and the FP32 emulation see identical weights.
void snap_w4a8_exact(Quant& q, int rows, int cols) {
  const float s2_old = q.s2;
  q.s2 = 2.0f * std::exp2(std::ceil(std::log2(q.s2)));
  const int blocks = cols / nv::k_block_elems;
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < blocks; b += 2) {
      std::uint8_t* sf = q.sf.data() + sz(r, blocks) + sz(b);
      const float v = std::max(nv::decode_ue4m3(sf[0]), nv::decode_ue4m3(sf[1])) * s2_old / q.s2;
      const std::uint8_t code = nv::encode_ue4m3(std::exp2(std::ceil(std::log2(std::max(v, 1e-3f)))));
      const float eff = nv::decode_ue4m3(code) * q.s2;
      sf[0] = sf[1] = code;
      for (int c = b * nv::k_block_elems; c < (b + 2) * nv::k_block_elems; c += 2) {
        float* f = q.f32.data() + sz(r, cols) + sz(c);
        const std::uint8_t lo = nv::encode_e2m1(f[0] / eff), hi = nv::encode_e2m1(f[1] / eff);
        q.codes[sz(r, cols / 2) + sz(c / 2)] = nv::pack_e2m1_pair(lo, hi);
        f[0] = nv::decode_e2m1(lo) * eff;
        f[1] = nv::decode_e2m1(hi) * eff;
      }
    }
}

std::vector<std::uint8_t> swizzle_32_4_4(const std::uint8_t* linear, int rows, int cols) {
  const int blocks = cols / nv::k_block_elems, k64 = cols / nv::k_mma_k;
  std::vector<std::uint8_t> out(sz((rows + 127) / 128, k64 * 512), 0u);
  for (int r = 0; r < rows; ++r)
    for (int k4 = 0; k4 < k64; ++k4)
      std::memcpy(out.data() + ((sz(r / 128, k64) + k4) * 128 + (r % 32) * 4 + (r % 128) / 32) * 4,
                  linear + sz(r, blocks) + k4 * 4, 4);
  return out;
}

std::vector<__nv_bfloat16> make_smooth(Rng& rng, int cols, double lo, double span, bool zero_pre = false,
                                       std::vector<__nv_bfloat16>* pre_out = nullptr) {
  std::vector<__nv_bfloat16> pre(sz(cols)), sm(sz(cols));
  for (int c = 0; c < cols; ++c)
    pre[sz(c)] = __float2bfloat16_rn((zero_pre && c % 17 == 0) ? 0.0f : float(lo + span * rng.uniform()));
  te::detail::invert_pre_quant_scale(pre.data(), sm.data(), cols);
  if (pre_out) *pre_out = std::move(pre);
  return sm;
}

std::vector<__nv_bfloat16> unsmoothed_bf16(const std::vector<float>& ref, const std::vector<__nv_bfloat16>& sm, int rows, int cols) {
  std::vector<__nv_bfloat16> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[sz(r, cols) + sz(c)] = __float2bfloat16_rn(sm.empty() ? ref[sz(r, cols) + sz(c)] : ref[sz(r, cols) + sz(c)] / __bfloat162float(sm[sz(c)]));
  return out;
}

template <class SfT>
DeviceBuf<__nv_bfloat16> dequant_gpu(const std::vector<std::uint8_t>& codes, const std::vector<SfT>& sf, float s2,
                                     const std::vector<__nv_bfloat16>& sm, int rows, int cols, int had = 0) {
  DeviceBuf<std::uint8_t> d_c(codes);
  DeviceBuf<SfT> d_sf(sf);
  DeviceBuf<float> d_s2(std::vector<float>{s2});
  DeviceBuf<__nv_bfloat16> d_sm(sm), d_out(sz(rows, cols));
  nv::dequantize_weight({.codes = d_c.ptr, .scale = d_s2.ptr, .rows = rows, .cols = cols,
                         .smooth_scale = sm.empty() ? nullptr : d_sm.ptr, .group_size = nv::k_block_elems,
                         .block_scale = reinterpret_cast<const std::uint8_t*>(d_sf.ptr), .hadamard = had}, d_out.ptr, 0);
  CUDA_CHECK(cudaStreamSynchronize(0));
  return d_out;
}

void test_dequant_oracle() {
  Rng rng(20260417ull);
  struct Case { int rows, cols, had; bool smooth, zero_pre; };
  auto ord = [](__nv_bfloat16 v) { const std::uint16_t b = static_cast<__nv_bfloat16_raw>(v).x; return (b & 0x8000u) ? -std::int32_t(b & 0x7FFFu) : std::int32_t(b); };
  for (const Case tc : std::initializer_list<Case>{{128, 256, 0, false, false}, {130, 192, 0, false, false}, {128, 256, 16, false, false},
                                                   {130, 256, 0, true, false},  {128, 256, 0, true, true},   {128, 256, 16, true, false}}) {
    const Quant q = quantize_ref(rng, tc.rows, tc.cols, 1.5, tc.had == 16);
    std::vector<std::uint8_t> sf(sz(nv::scale_k64_count(tc.cols), nv::scale_row_stride(tc.rows)) * 4u);
    nv::pack_scales_host(q.sf.data(), sf.data(), tc.rows, tc.cols);
    const auto sm = tc.smooth ? make_smooth(rng, tc.cols, 0.25, 3.5, tc.zero_pre) : std::vector<__nv_bfloat16>{};
    const auto got = dequant_gpu(q.codes, sf, q.s2, sm, tc.rows, tc.cols, tc.had).download();
    int max_ulp = 0;
    for (int r = 0; r < tc.rows; ++r)
      for (int c = 0; c < tc.cols; ++c) {
        const std::size_t i = sz(r, tc.cols) + sz(c);
        const double ref = double(q.f32[i]) / (tc.smooth ? check::scalar_f64(sm[sz(c)]) : 1.0);
        const float gf = __bfloat162float(got[i]);
        require(std::isfinite(gf), "non-finite bf16 dequant output");
        if (tc.zero_pre && c % 17 == 0) require(gf == 0.0f, "zero pre_quant_scale must yield 0.0");
        if (std::fabs(double(gf) - ref) >= 1e-5) max_ulp = std::max(max_ulp, std::abs(ord(got[i]) - ord(__float2bfloat16_rn(float(ref)))));
      }
    require(max_ulp <= 1, "bf16 dequant exceeded 1 ULP vs FP64 oracle");
  }
}

void test_comfy_gemm_parity() {
  Rng rng(20260418ull);
  constexpr int m = 37, ra = 128, rb = 128, n = ra + rb, k = 512;
  const Quant qa = quantize_ref(rng, ra, k, 0.45), qb = quantize_ref(rng, rb, k, 0.12);
  require(std::fabs(qa.s2 - qb.s2) > 0.1f * std::max(qa.s2, qb.s2), "fused slices must have unequal weight_scale_2");
  std::vector<std::uint8_t> codes = qa.codes, unpacked_sf(sz(n, k / nv::k_block_elems));
  codes.insert(codes.end(), qb.codes.begin(), qb.codes.end());
  const float s2 = std::max(qa.s2, qb.s2);
  std::vector<std::uint32_t> packed_sf(sz(k / nv::k_mma_k, n), 0u);
  te::detail::repack_swizzled_nvfp4_scales(swizzle_32_4_4(qa.sf.data(), ra, k).data(), packed_sf.data(), ra, k, 0, n, qa.s2 / s2);
  te::detail::repack_swizzled_nvfp4_scales(swizzle_32_4_4(qb.sf.data(), rb, k).data(), packed_sf.data(), rb, k, ra, n, qb.s2 / s2);
  nv::unpack_scales_host(reinterpret_cast<const std::uint8_t*>(packed_sf.data()), unpacked_sf.data(), n, k);
  const auto sm = make_smooth(rng, k, 0.35, 2.5);
  std::vector<float> w_deq(sz(n, k));
  nv::dequantize_host(codes.data(), unpacked_sf.data(), s2, n, k, w_deq.data(), false);
  const auto x = test_gpu::rand_bf16(rng, sz(m, k), 0.25);
  auto y_ref = test_gpu::gemm_ref_f64(x.data(), unsmoothed_bf16(w_deq, sm, n, k).data(), m, n, k);
  for (double& v : y_ref) v = check::scalar_f64(__float2bfloat16_rn(float(v)));
  DeviceBuf<__nv_bfloat16> d_w = dequant_gpu(codes, packed_sf, s2, sm, n, k), d_x(x), d_y(sz(m, n));
  linear::bf16::multiply({d_x.ptr, nullptr, m, k}, {.codes = d_w.ptr, .rows = n, .cols = k}, d_y.ptr, 0);
  const auto p = test_gpu::compare_parity(d_y.download().data(), y_ref.data(), y_ref.size(), true);
  std::printf("  comfy_gemm rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n", p.rel_l2, p.max_abs, p.rms_ratio);
  require(p.rel_l2 < 2e-3 && p.max_abs < 5e-2 && p.rms_ratio >= 0.99 && p.rms_ratio <= 1.01,
          "ComfyUI NVFP4-AWQ dequant+BF16 GEMM parity failed");
}

void test_safetensors_e2e() {
  const bool native_fp4 = gpu::read(0).has_fp4;
  check::ScratchDir dir("comfy_nvfp4_e2e");
  const auto p_nv = dir.dir / "nvfp4_awq.safetensors", p_bf = dir.dir / "bf16.safetensors";
  const auto spill_dir = dir.dir / "spill";
  std::filesystem::create_directories(spill_dir);
  Rng rng(20260419ull);
  std::deque<std::vector<std::byte>> bufs;
  std::vector<std::pair<std::string, TensorView>> nv_v, bf_v;
  auto push = [&](auto& v, std::string name, Dtype dt, std::vector<std::int64_t> sh, const void* src, std::size_t n) {
    auto& b = bufs.emplace_back(n);
    std::memcpy(b.data(), src, n);
    v.push_back({std::move(name), TensorView{dt, std::move(sh), b.data(), n}});
  };
  const auto embed = test_gpu::rand_bf16(rng, sz(64, 256), 0.25);
  const std::vector<__nv_bfloat16> ones(256, __float2bfloat16_rn(1.0f));
  for (auto* v : {&nv_v, &bf_v}) push(*v, "model.embed_tokens.weight", Dtype::bf16, {64, 256}, embed.data(), embed.size() * 2);
  struct Proj { const char* name; int r, c; double scale; bool pre; };
  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    for (const auto& [suf, dim] : std::initializer_list<std::pair<const char*, int>>{
             {"input_layernorm.weight", 256}, {"post_attention_layernorm.weight", 256}, {"self_attn.q_norm.weight", 128}, {"self_attn.k_norm.weight", 128}})
      for (auto* v : {&nv_v, &bf_v}) push(*v, p + suf, Dtype::bf16, {dim}, ones.data(), sz(dim) * 2);
    for (const Proj& pr : std::initializer_list<Proj>{
             {"self_attn.q_proj", 512, 256, 0.30, false}, {"self_attn.k_proj", 256, 256, 0.11, false},
             {"self_attn.v_proj", 256, 256, 0.21, false}, {"self_attn.o_proj", 256, 512, 0.16, true},
             {"mlp.gate_proj", 512, 256, 0.28, false},    {"mlp.up_proj", 512, 256, 0.09, false},
             {"mlp.down_proj", 256, 512, 0.15, true}}) {
      Quant q = quantize_ref(rng, pr.r, pr.c, pr.scale);
      snap_w4a8_exact(q, pr.r, pr.c);
      te::detail::swap_fp4_nibbles(q.codes.data(), q.codes.data(), q.codes.size());
      const auto swiz = swizzle_32_4_4(q.sf.data(), pr.r, pr.c);
      const std::string base = p + pr.name;
      push(nv_v, base + ".weight", Dtype::u8, {pr.r, pr.c / 2}, q.codes.data(), q.codes.size());
      push(nv_v, base + ".weight_scale", Dtype::f8_e4m3, {pr.r, pr.c / nv::k_block_elems}, swiz.data(), swiz.size());
      push(nv_v, base + ".weight_scale_2", Dtype::f32, {}, &q.s2, sizeof(float));
      std::vector<__nv_bfloat16> pre, sm;
      if (pr.pre) { sm = make_smooth(rng, pr.c, 0.4, 2.2, false, &pre); push(nv_v, base + ".pre_quant_scale", Dtype::bf16, {pr.c}, pre.data(), pre.size() * 2); }
      const auto bf_w = unsmoothed_bf16(q.f32, sm, pr.r, pr.c);
      push(bf_v, base + ".weight", Dtype::bf16, {pr.r, pr.c}, bf_w.data(), bf_w.size() * 2);
    }
  }
  write_safetensors(p_nv, nv_v);
  write_safetensors(p_bf, bf_v);
  const auto tok = check::repo("native/assets/qwen2-tokenizer");
  const std::vector<std::int32_t> ids = {1, 5, 12, 3, 27, 41, 8, 19, 33, 60, 2, 14};
  const te::TokenBatch batch{.ids = ids, .apply_final_norm = false};
  const auto out_bf = te::encode(*te::open(p_bf, tok, {.precision = te::WeightPrecision::bf16, .load_vision = false}), batch, 0);

  const std::vector<te::WeightPrecision> precs =
      native_fp4 ? std::vector<te::WeightPrecision>{te::WeightPrecision::nvfp4, te::WeightPrecision::nvfp4a8}
                 : std::vector<te::WeightPrecision>{te::WeightPrecision::nvfp4};
  for (const te::WeightPrecision prec : precs) {
    std::vector<__nv_bfloat16> ram_out;
    for (const bool pin : {true, false}) {
      const auto out_nv = te::encode(*te::open(p_nv, tok, {.precision = prec, .allow_pin = pin, .load_vision = false}), batch, 0);
      require(out_nv.size() == out_bf.size() && !out_nv.empty(), "e2e output size mismatch");
      const auto p = test_gpu::compare_parity(out_nv.data(), out_bf.data(), out_bf.size(), true);
      // Native FP4 quantizes activations every layer: two random layers measure 0.28 (FP4) and 0.088 (MXFP8).
      const double rel_bar = native_fp4 ? (prec == te::WeightPrecision::nvfp4a8 ? 0.12 : 0.36) : 7.0e-2;
      const double rms_tol = native_fp4 ? 0.05 : 0.03;
      std::printf("  comfy_e2e prec=%d pin=%d native_fp4=%d rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
                  int(prec), int(pin), int(native_fp4), p.rel_l2, p.max_abs, p.rms_ratio);
      require(p.rel_l2 < rel_bar && p.rms_ratio >= (1.0 - rms_tol) && p.rms_ratio <= (1.0 + rms_tol),
              "ComfyUI NVFP4-AWQ e2e encode diverged from BF16 twin");
      if (pin && native_fp4) {
        const bool a8 = prec == te::WeightPrecision::nvfp4a8;
        const auto emu = te::detail::open_nvfp4_emulated(p_nv, tok, a8 ? linear::Path::w4a8 : linear::Path::base, linear::Path::w4a8);
        const auto pe = test_gpu::compare_parity(out_nv.data(), te::encode(*emu, batch, 0).data(), out_nv.size(), true);
        std::printf("  comfy_e2e prec=%d native_vs_emulated rel_l2=%.4e max_abs=%.4e\n", int(prec), pe.rel_l2, pe.max_abs);
        // W4A8 matches the emulation bit for bit; W4A4 MMA accumulation order flips a few downstream FP4 roundings (0.053).
        require(pe.rel_l2 < (a8 ? 1.0e-2 : 0.1), "native NVFP4 text encoder diverged from its FP32 emulation");
      }
      if (pin) ram_out = out_nv;
    }

    struct BudgetReset {
      ~BudgetReset() noexcept { os::clear_host_ram_budget_bytes(); }
    } reset_budget;
    os::set_host_ram_budget_bytes(os::process_private_rss_bytes());
    std::vector<__nv_bfloat16> spill_out;
    {
      auto enc = te::open(p_nv, tok, {.precision = prec, .allow_pin = false, .load_vision = false, .spill_dir = spill_dir});
      spill_out = te::encode(*enc, batch, 0);
    }
    os::clear_host_ram_budget_bytes();
    const auto sp = test_gpu::compare_parity(spill_out.data(), ram_out.data(), ram_out.size(), true);
    require(sp.max_abs == 0.0, "ComfyUI NVFP4-AWQ spill pass must be bit-exact vs RAM load");
    int leftover = 0;
    for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
      (void)entry;
      ++leftover;
    }
    require(leftover == 0, "ComfyUI NVFP4-AWQ spill_dir has leftover spill files after close");
  }
}

}

int main() { return test_gpu::run("nvfp4_bf16_dequant", [&] { test_dequant_oracle(); test_comfy_gemm_parity(); test_safetensors_e2e(); }); }
