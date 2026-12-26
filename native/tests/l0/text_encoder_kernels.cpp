#include "common/test_kernels.h"
#include "common/test_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "common/gpu_support.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

std::vector<__nv_bfloat16> rms_norm_bf16_ref(const std::vector<float>& h, const std::vector<__nv_bfloat16>& weight,
                                             int rows, int cols, float eps) {
  std::vector<__nv_bfloat16> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const float* x = h.data() + sz(r, cols);
    __nv_bfloat16* y = out.data() + sz(r, cols);
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) ss += double(x[c]) * double(x[c]);
    const float inv = 1.0f / std::sqrt(float(ss / double(cols)) + eps);
    for (int c = 0; c < cols; ++c) y[c] = __float2bfloat16_rn(x[c] * inv * __bfloat162float(weight[sz(c)]));
  }
  return out;
}

void check_rms_norm_quantize_int8(Rng& rng, int rows, int cols) {
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  const DeviceBuf<__nv_bfloat16> d_normed(rms_norm_bf16_ref(x_host, w_host, rows, cols, eps));
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, rows, cols);
  DeviceBuf<std::uint8_t> d_ref(bytes), d_fus(bytes), d_fus2(bytes);

  const linear::Coded ref =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, d_normed.ptr, rows, cols,
                       d_ref.ptr, 0);
  const linear::Coded fus = text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, cols, eps, d_fus.ptr, 0);
  text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, cols, eps, d_fus2.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  require(fus.rows == rows && fus.cols == cols, "rms_norm_quantize_int8 shape mismatch");
  const auto b_ref = d_ref.download(), b_fus = d_fus.download(), b_fus2 = d_fus2.download();
  const std::size_t det_diffs = test_gpu::count_diff_bytes(b_fus.data(), b_fus2.data(), b_fus.size());
  require(det_diffs == 0, "rms_norm_quantize_int8 is nondeterministic across back-to-back runs");

  const auto ref_codes = test_gpu::download_vec<std::int8_t>(ref.codes, sz(rows, cols));
  const auto fus_codes = test_gpu::download_vec<std::int8_t>(fus.codes, sz(rows, cols));
  const auto ref_scale = test_gpu::download_vec<float>(ref.scale, sz(rows));
  const auto fus_scale = test_gpu::download_vec<float>(fus.scale, sz(rows));

  double max_scale_rel = 0.0;
  int max_code_diff = 0;
  std::size_t code_diffs = 0;
  for (int r = 0; r < rows; ++r) {
    const double rel = std::abs(double(fus_scale[sz(r)]) - double(ref_scale[sz(r)])) /
                       std::max(1e-12, std::abs(double(ref_scale[sz(r)])));
    max_scale_rel = std::max(max_scale_rel, rel);
  }
  for (std::size_t i = 0; i < ref_codes.size(); ++i) {
    const int d = std::abs(int(fus_codes[i]) - int(ref_codes[i]));
    if (d > 0) ++code_diffs;
    max_code_diff = std::max(max_code_diff, d);
  }
  std::printf("  [PASS] rms_norm_quantize_int8 rows=%-4d cols=%-4d det_diffs=%zu code_diffs=%zu/%zu max_d=%d scale_rel=%.3e\n",
              rows, cols, det_diffs, code_diffs, ref_codes.size(), max_code_diff, max_scale_rel);
  require(max_code_diff <= 1 && max_scale_rel < 1e-4, "rms_norm_quantize_int8 drifted vs rms_norm_bf16 + quantize");
}

void check_rms_norm_f32_to_bf16(Rng& rng, int rows, int cols) {
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);
  const auto ref = rms_norm_bf16_ref(x_host, w_host, rows, cols, eps);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  DeviceBuf<__nv_bfloat16> d_out(sz(rows, cols));
  text_encoder::rms_norm_f32_to_bf16(d_x.ptr, d_w.ptr, rows, cols, eps, d_out.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got = d_out.download();
  double max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    max_abs = std::max(max_abs, std::abs(double(float(got[i])) - double(float(ref[i]))));
  std::printf("  [PASS] rms_norm_f32_to_bf16   rows=%-4d cols=%-4d max_abs=%.3e\n", rows, cols, max_abs);
  require(max_abs < 0.02, "rms_norm_f32_to_bf16 exceeded BF16 tolerance");
}

void check_accumulate_col_sq_bf16(Rng& rng, int rows, int cols) {
  const auto x_host = test_gpu::rand_outlier_rows(rng, rows, cols, 1.5, -1, false);
  const DeviceBuf<__nv_bfloat16> d_x(x_host);
  DeviceBuf<double> d_sq(static_cast<std::size_t>(cols));
  CUDA_CHECK(cudaMemset(d_sq.ptr, 0, static_cast<std::size_t>(cols) * sizeof(double)));
  test_kernels::accumulate_col_sq_bf16(d_x.ptr, rows, cols, d_sq.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = d_sq.download();
  double max_rel = 0.0;
  for (int c = 0; c < cols; ++c) {
    double ref = 0.0;
    for (int r = 0; r < rows; ++r) {
      const double v = double(float(x_host[sz(r, cols) + static_cast<std::size_t>(c)]));
      ref += v * v;
    }
    max_rel = std::max(max_rel, std::abs(got[static_cast<std::size_t>(c)] - ref) / std::max(ref, 1e-12));
  }
  std::printf("  [PASS] accumulate_col_sq_bf16 rows=%-4d cols=%-5d max_rel=%.3e\n", rows, cols, max_rel);
  require(max_rel < 1e-10, "accumulate_col_sq_bf16 drifted vs FP64 reference");
}

void check_nvfp4_dequant_and_swiglu(Rng& rng) {
  constexpr int rows = 32, cols = 512;
  const auto x_f32 = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 1.5);
  std::vector<__nv_bfloat16> x_bf16(x_f32.size());
  for (std::size_t i = 0; i < x_f32.size(); ++i) x_bf16[i] = __float2bfloat16_rn(x_f32[i]);
  const DeviceBuf<__nv_bfloat16> d_x(x_bf16);
  DeviceBuf<float> d_deq(x_f32.size());

  for (int had : {0, linear::nvfp4::k_block_elems}) {
    for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
      const std::size_t cbytes = linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols, path);
      DeviceBuf<std::uint8_t> d_ws(cbytes);
      const linear::Coded coded =
          linear::nvfp4::quantize(linear::Input::plain, d_x.ptr, rows, cols, d_ws.ptr, 0, had, nullptr, path);
      text_encoder::detail::dequantize_nvfp4_coded_f32(coded, path, d_deq.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto deq = d_deq.download();
      const auto st = test_gpu::compare_parity(deq.data(), x_f32.data(), x_f32.size(), true);
      const double rel_bar = (path == linear::Path::w4a8) ? 3.5e-2 : 1.5e-1;
      const double max_bar = (path == linear::Path::w4a8) ? 1.5e-1 : 6.0e-1;
      std::printf("  [PASS] nvfp4 coded dequant had=%-2d path=%-4s rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
                  had, path == linear::Path::w4a8 ? "w4a8" : "base", st.rel_l2, st.max_abs, st.rms_ratio);
      require(st.rel_l2 <= rel_bar && st.max_abs <= max_bar && st.rms_ratio >= 0.95 && st.rms_ratio <= 1.05,
              "nvfp4 coded dequant exceeded FP64 rel_l2/max_abs/rms_ratio bar");
    }
  }

  constexpr int half_cols = 256;
  const DeviceBuf<float> d_gu(x_f32);
  DeviceBuf<__nv_bfloat16> d_sw(sz(rows, half_cols));
  text_encoder::detail::dual_swiglu_f32_to_bf16(d_gu.ptr, d_sw.ptr, rows, half_cols, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto sw = d_sw.download();
  std::vector<double> sw_ref(sz(rows, half_cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < half_cols; ++c) {
      const double g = x_f32[sz(r, cols) + sz(c)];
      const double u = x_f32[sz(r, cols) + sz(half_cols + c)];
      sw_ref[sz(r, half_cols) + sz(c)] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  const auto sw_st = test_gpu::compare_parity(sw.data(), sw_ref.data(), sw_ref.size(), true);
  std::printf("  [PASS] dual_swiglu_f32_to_bf16 rel_l2=%.3e max_abs=%.3e rms_ratio=%.4f\n",
              sw_st.rel_l2, sw_st.max_abs, sw_st.rms_ratio);
  require(sw_st.rel_l2 < 5e-3 && sw_st.max_abs < 2e-2 && sw_st.rms_ratio >= 0.98 && sw_st.rms_ratio <= 1.02,
          "dual_swiglu_f32_to_bf16 drifted vs FP64 reference");

  const std::size_t wbytes = linear::nvfp4::weight_bytes(rows, cols);
  DeviceBuf<std::uint8_t> d_wmem(wbytes);
  DeviceBuf<std::uint8_t> d_lin(sz(rows, cols / linear::nvfp4::k_block_elems));
  DeviceBuf<std::uint8_t> d_repacked(sz(rows, cols / linear::nvfp4::k_block_elems));
  const DeviceBuf<float> d_wf32(x_f32);
  const linear::Weight w = linear::nvfp4::place_weight(d_wmem.ptr, rows, cols, linear::nvfp4::k_block_elems, false);
  linear::nvfp4::quantize_weight(d_wf32.ptr, w, 0, true);
  linear::nvfp4::unpack_weight_scales(w.block_scale, d_lin.ptr, rows, cols, 0);
  linear::nvfp4::pack_weight_scales(d_lin.ptr, d_repacked.ptr, rows, cols, 0);
  linear::Weight w2 = w;
  w2.block_scale = d_repacked.ptr;
  linear::nvfp4::dequantize_weight(w2, d_deq.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto wst = test_gpu::compare_parity(d_deq.download().data(), x_f32.data(), x_f32.size(), true);
  std::printf("  [PASS] nvfp4 weight quant+unpack+pack+dequant had=16 rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
              wst.rel_l2, wst.max_abs, wst.rms_ratio);
  require(wst.rel_l2 <= 1.3e-1 && wst.max_abs <= 5.5e-1 && wst.rms_ratio >= 0.95 && wst.rms_ratio <= 1.05,
          "nvfp4 weight round-trip exceeded FP64 rel_l2/max_abs/rms_ratio bar");

  std::vector<__nv_bfloat16> pre_host(cols), smooth_host(cols);
  std::vector<float> scaled_ref(x_f32.size());
  for (int c = 0; c < cols; ++c) pre_host[c] = __float2bfloat16_rn(0.15f + 3.5f * float((c * 29) % 100) / 100.0f);
  text_encoder::detail::invert_pre_quant_scale(pre_host.data(), smooth_host.data(), cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      scaled_ref[sz(r, cols) + sz(c)] = float(x_bf16[sz(r, cols) + sz(c)]) * float(pre_host[c]);
    }
  }
  const DeviceBuf<__nv_bfloat16> d_smooth(smooth_host);
  for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    const std::size_t cbytes = linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols, path);
    DeviceBuf<std::uint8_t> d_ws(cbytes);
    const linear::Coded coded =
        linear::nvfp4::quantize(linear::Input::plain, d_x.ptr, rows, cols, d_ws.ptr, 0, 0, d_smooth.ptr, path);
    text_encoder::detail::dequantize_nvfp4_coded_f32(coded, path, d_deq.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pst = test_gpu::compare_parity(d_deq.download().data(), scaled_ref.data(), scaled_ref.size(), true);
    const double rel_bar = (path == linear::Path::w4a8) ? 3.5e-2 : 1.5e-1;
    const double max_bar = (path == linear::Path::w4a8) ? 5.0e-1 : 2.0;
    std::printf("  [PASS] nvfp4 pre_quant_scale path=%-4s rel_l2=%.4e max_abs=%.4e rms_ratio=%.4f\n",
                path == linear::Path::w4a8 ? "w4a8" : "base", pst.rel_l2, pst.max_abs, pst.rms_ratio);
    require(pst.rel_l2 <= rel_bar && pst.max_abs <= max_bar && pst.rms_ratio >= 0.95 && pst.rms_ratio <= 1.05,
            "nvfp4 pre_quant_scale activation quant exceeded FP64 bar");
  }
}

void check_multiclip_cached_prefix_kv_no_overflow(Rng& rng) {
  namespace te = tela::text_encoder;
  check::ScratchDir dir("qwen3vl_prefix_kv_overflow");
  const auto ckpt = dir.dir / "tiny_qwen3vl.safetensors";

  constexpr int k_vocab = 64, k_hidden = 256, k_layers = 8, k_q_dim = 512, k_kv_dim = 256, k_ffn = 512;
  std::deque<std::vector<std::byte>> bufs;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto push = [&](std::string name, std::vector<std::int64_t> sh, const std::vector<__nv_bfloat16>& src) {
    const std::size_t nbytes = src.size() * sizeof(__nv_bfloat16);
    auto& b = bufs.emplace_back(nbytes);
    std::memcpy(b.data(), src.data(), nbytes);
    tensors.push_back({std::move(name), TensorView{Dtype::bf16, std::move(sh), b.data(), nbytes}});
  };

  push("model.embed_tokens.weight", {k_vocab, k_hidden}, test_gpu::rand_bf16(rng, sz(k_vocab, k_hidden), 0.25));
  const std::vector<__nv_bfloat16> ones_h(k_hidden, __float2bfloat16_rn(1.f));
  const std::vector<__nv_bfloat16> ones_d(128, __float2bfloat16_rn(1.f));
  for (int l = 0; l < k_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    push(p + "input_layernorm.weight", {k_hidden}, ones_h);
    push(p + "post_attention_layernorm.weight", {k_hidden}, ones_h);
    push(p + "self_attn.q_norm.weight", {128}, ones_d);
    push(p + "self_attn.k_norm.weight", {128}, ones_d);
    push(p + "self_attn.q_proj.weight", {k_q_dim, k_hidden}, test_gpu::rand_bf16(rng, sz(k_q_dim, k_hidden), 0.15));
    push(p + "self_attn.k_proj.weight", {k_kv_dim, k_hidden}, test_gpu::rand_bf16(rng, sz(k_kv_dim, k_hidden), 0.15));
    push(p + "self_attn.v_proj.weight", {k_kv_dim, k_hidden}, test_gpu::rand_bf16(rng, sz(k_kv_dim, k_hidden), 0.15));
    push(p + "self_attn.o_proj.weight", {k_hidden, k_q_dim}, test_gpu::rand_bf16(rng, sz(k_hidden, k_q_dim), 0.15));
    push(p + "mlp.gate_proj.weight", {k_ffn, k_hidden}, test_gpu::rand_bf16(rng, sz(k_ffn, k_hidden), 0.15));
    push(p + "mlp.up_proj.weight", {k_ffn, k_hidden}, test_gpu::rand_bf16(rng, sz(k_ffn, k_hidden), 0.15));
    push(p + "mlp.down_proj.weight", {k_hidden, k_ffn}, test_gpu::rand_bf16(rng, sz(k_hidden, k_ffn), 0.15));
  }
  write_safetensors(ckpt, tensors);

  auto enc = te::open(ckpt, check::repo("native/assets/qwen2-tokenizer"),
                      {.precision = te::WeightPrecision::bf16, .allow_pin = false, .load_vision = false});

  auto make_tokens = [](std::initializer_list<std::int32_t> ids, float pos0) {
    te::Tokens t;
    t.ids.assign(ids);
    t.tags.assign(t.ids.size(), 1);
    t.positions.resize(t.ids.size() * 3);
    for (std::size_t i = 0; i < t.ids.size(); ++i) {
      const float p = pos0 + float(i);
      t.positions[3 * i + 0] = p;
      t.positions[3 * i + 1] = p;
      t.positions[3 * i + 2] = p;
    }
    t.next = pos0 + float(t.ids.size());
    return t;
  };

  const te::Tokens head = make_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 0.f);
  const std::vector<std::uint8_t> rgb(32 * 32 * 3, 128);
  const te::Picture sheets[1] = {{rgb.data(), 32, 32, {}, 0}};
  const te::Tokens ctoks[3] = {
      make_tokens({9, 10, 11}, head.next),
      make_tokens({12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, head.next),
      make_tokens({31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41}, head.next),
  };
  const te::Clip clips[3] = {{.prompt = "clip0_short"}, {.prompt = "clip1_long"}, {.prompt = "clip2_mid"}};

  const te::Batch fresh = te::encode(*enc, head, sheets, ctoks, clips, std::nullopt, 0, true);
  require(!fresh.prefix.kv.empty() && fresh.prompts.size() == 3, "fresh multi-clip encode must populate prefix.kv");

  const te::Batch reused = te::encode(*enc, head, sheets, ctoks, clips, fresh.prefix, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(reused.prompts.size() == 3 && reused.prefix.kv.empty(),
          "cached multi-clip encode with save_prefix=false must return 3 prompts and clear prefix.kv");
  auto bf16_ulp = [](double x) {
    const double ax = std::fabs(x);
    if (ax == 0.0) return std::ldexp(1.0, -133);
    int exp = 0;
    (void)std::frexp(ax, &exp);
    return std::ldexp(1.0, std::max(exp - 8, -133));
  };
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& ref = fresh.prompts[i].states;
    const auto& got = reused.prompts[i].states;
    require(got.size() == ref.size() && !ref.empty(), "cached clip state size mismatch");
    double peak_ref = 0.0;
    for (const auto& v : ref) peak_ref = std::max(peak_ref, std::fabs(check::scalar_f64(v)));
    const auto st = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
    const double max_abs_bar = std::max(5e-2, 4.0 * bf16_ulp(peak_ref));
    std::printf(
        "  [PASS] multiclip cached prefix_kv save_prefix=false clip=%zu len=%zu rel_l2=%.3e max_abs=%.3e "
        "(bar=%.3e) cos=%.6f rms_ratio=%.4f\n",
        i, ctoks[i].ids.size(), st.rel_l2, st.max_abs, max_abs_bar, st.cosine, st.rms_ratio);
    require(st.max_abs <= max_abs_bar && st.cosine >= 0.999 && st.rms_ratio >= 0.98 && st.rms_ratio <= 1.02,
            "multiclip cached prefix_kv diverged vs fresh encode (possible arena overflow)");
  }
}

}

int main() {
  return test_gpu::run("text_encoder_kernels", [] {
    Rng rng(0x51573356ULL);
    const auto cfg = text_encoder::Config::qwen3vl_32b();
    for (int rows : {1, 17, 128, 300}) {
      check_rms_norm_quantize_int8(rng, rows, cfg.hidden);
      check_rms_norm_f32_to_bf16(rng, rows, cfg.hidden);
    }
    for (int cols : {1536, 2048, 2560, 3584, 4096}) {
      check_rms_norm_quantize_int8(rng, 17, cols);
      check_rms_norm_f32_to_bf16(rng, 17, cols);
    }
    check_accumulate_col_sq_bf16(rng, 37, cfg.hidden);
    check_accumulate_col_sq_bf16(rng, 19, cfg.ffn);
    check_nvfp4_dequant_and_swiglu(rng);
    check_multiclip_cached_prefix_kv_no_overflow(rng);
  });
}
