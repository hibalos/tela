#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "common/lora_oracle.h"
#include "models/common/dial.h"
#include "models/common/plato_key.h"
#include "models/h3/config.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/h3/options.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Int8DeviceWeight;
using test_gpu::Rng;
using test_gpu::sz;
using bf16 = __nv_bfloat16;

constexpr int k_m = 32;
constexpr int k_n = 256;
constexpr int k_k = 256;
constexpr int k_rank = 16;

TensorView view_f32(const std::vector<float>& v, std::vector<std::int64_t> shape) {
  return {Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)};
}

std::vector<bf16> run_int8_base(const std::vector<bf16>& x_h, const Int8DeviceWeight& dw, int m, int k,
                                cudaStream_t stream) {
  const DeviceBuf<bf16> x_dev(x_h);
  DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, k, linear::Path::base));
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_dev.ptr, m, k, cm.ptr, stream);
  DeviceBuf<bf16> y_dev(sz(m, dw.view.rows));
  linear::multiply(linear::Format::int8, linear::Path::base, coded, dw.view, y_dev.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return y_dev.download();
}

std::vector<bf16> run_w4a8_base(const std::vector<bf16>& x_h, const Int4DeviceWeight& dw, int m, int k, int rank,
                                int grp, cudaStream_t stream) {
  const DeviceBuf<bf16> x_dev(x_h);
  DeviceBuf<std::uint8_t> cm(linear::w4a8::coded_bytes(linear::Input::plain, m, k, rank, grp));
  const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                               x_dev.ptr, m, k, cm.ptr, stream, &dw.view);
  DeviceBuf<bf16> y_dev(sz(m, dw.view.rows));
  linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, dw.view, y_dev.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return y_dev.download();
}

std::vector<bf16> run_branch_over_base(const std::vector<bf16>& x_h, const std::vector<bf16>& y_base,
                                       const lora::Stack& stack, std::string_view key, int m, int n, int k,
                                       cudaStream_t stream) {
  const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::branch, key);
  if (fbytes == 0) return y_base;
  DeviceBuf<std::uint8_t> fmem(fbytes);
  const auto factors = lora::read_factors(stack, lora::Apply::branch, key, fmem.ptr, stream);
  if (factors.empty()) return y_base;
  const DeviceBuf<bf16> dx(x_h);
  DeviceBuf<bf16> dy(y_base);
  const std::size_t ws_bytes = lora::branch_scratch_bytes(factors, m, k, linear::Input::plain, false, n);
  DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(ws_bytes, 256));
  lora::branch(factors, linear::Input::plain, dx.ptr, m, k, dy.ptr, ws.ptr, stream, n);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return dy.download();
}

void test_lora_fold_and_branch_matrix(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  lora_oracle::Rng lrng(777);
  auto w_f32 = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.2);
  for (float& v : w_f32) v = lora_oracle::round_bf16(v);
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.6);

  const auto a_f = lora_oracle::rand_f32(lrng, sz(k_rank, k_k), 0.15f);
  const auto b_f = lora_oracle::rand_f32(lrng, sz(k_n, k_rank), 0.15f);
  const std::vector<float> b_zero(sz(k_n, k_rank), 0.0f);

  const fs::path lora_active_p = dir / "lora_active.safetensors";
  const fs::path lora_zero_b_p = dir / "lora_zero_b.safetensors";
  {
    lora_oracle::StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {k_rank, k_k}, a_f);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {k_n, k_rank}, b_f);
    st.write(lora_active_p);
  }
  {
    lora_oracle::StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {k_rank, k_k}, a_f);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {k_n, k_rank}, b_zero);
    st.write(lora_zero_b_p);
  }

  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", k_n, k_k}};
  const Int8DeviceWeight base_int8(w_f32, k_n, k_k);
  const std::vector<bf16> y_int8_base = run_int8_base(x_h, base_int8, k_m, k_k, stream);

  const Int4HostWeight hw_w4 = test_gpu::make_int4_weight(rng, k_n, k_k, 16, 64, false);
  const Int4DeviceWeight base_w4(hw_w4);
  const std::vector<bf16> y_w4_base = run_w4a8_base(x_h, base_w4, k_m, k_k, 16, 64, stream);

  const auto delta_f64 = lora_oracle::matmul(lora_oracle::bf16_to_f64(lora_oracle::to_bf16(b_f)), k_n, k_rank,
                                             lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a_f)), k_k);

  for (const auto& [tag, lora_path, strength] : std::array<std::tuple<const char*, fs::path, float>, 2>{
           {{"fold_scale0", lora_active_p, 0.0f}, {"fold_zeroB", lora_zero_b_p, 1.0f}}}) {
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{lora_path, strength, lora::Apply::fold}}, lins);
    DeviceBuf<float> dw(w_f32);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lins[0].key);
    if (fbytes > 0) {
      DeviceBuf<std::uint8_t> fmem(fbytes);
      const auto factors = lora::read_factors(stack, lora::Apply::fold, lins[0].key, fmem.ptr, stream);
      DeviceBuf<std::uint8_t> ws(std::size_t(4) << 20);
      lora::fold(dw.ptr, k_n, k_k, factors, stream, ws.ptr, ws.bytes());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> w_after = dw.download();
    require(test_gpu::count_diff_bytes(w_after.data(), w_f32.data(), w_f32.size() * sizeof(float)) == 0,
            std::string(tag) + ": folded weights must match base bit-for-bit at zero delta");
    const Int8DeviceWeight i8_after(w_after, k_n, k_k);
    const std::vector<bf16> y_after = run_int8_base(x_h, i8_after, k_m, k_k, stream);
    require(test_gpu::count_diff_bytes(y_after.data(), y_int8_base.data(), y_after.size() * sizeof(bf16)) == 0,
            std::string(tag) + ": INT8 output must match base bit-for-bit at zero delta");
  }

  {
    const float strength = 0.75f;
    const lora::Stack stack = lora::open(std::array<lora::File, 1>{lora::File{lora_active_p, strength, lora::Apply::fold}}, lins);
    DeviceBuf<float> dw(w_f32);
    DeviceBuf<std::uint8_t> fmem(lora::factor_bytes(stack, lora::Apply::fold, lins[0].key));
    const auto factors = lora::read_factors(stack, lora::Apply::fold, lins[0].key, fmem.ptr, stream);
    DeviceBuf<std::uint8_t> ws(std::size_t(4) << 20);
    lora::fold(dw.ptr, k_n, k_k, factors, stream, ws.ptr, ws.bytes());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> w_folded = dw.download();

    const Int8DeviceWeight i8_folded(w_folded, k_n, k_k);
    const std::vector<bf16> y_got = run_int8_base(x_h, i8_folded, k_m, k_k, stream);

    std::vector<double> w_want = lora_oracle::f32_to_f64(w_f32);
    lora_oracle::apply_fold_f64(w_want, k_n, k_k, delta_f64, k_n, 0, strength, 1.0, strength);
    const auto x_f64 = lora_oracle::bf16_to_f64(x_h);
    std::vector<double> y_want(sz(k_m, k_n), 0.0);
    for (int r = 0; r < k_m; ++r) {
      for (int o = 0; o < k_n; ++o) {
        double acc = 0.0;
        for (int c = 0; c < k_k; ++c) acc += x_f64[sz(r, k_k) + sz(c)] * w_want[sz(o, k_k) + sz(c)];
        y_want[sz(r, k_n) + sz(o)] = acc;
      }
    }
    const auto par = test_gpu::compare_parity(y_got.data(), y_want.data(), y_want.size(), true);
    std::printf("[adapters_zero_delta] fold_active_int8   rel_l2=%.3e cos=%.6f\n", par.rel_l2, par.cosine);
    require(par.rel_l2 < 3.0e-2 && par.cosine > 0.999, "fold_active_int8 parity failure");
    require(test_gpu::max_abs(y_got, y_int8_base) > 1e-2, "fold_active_int8 must visibly alter output");
  }

  for (const auto& [base_name, y_base] :
       std::array<std::pair<const char*, const std::vector<bf16>*>, 2>{{{"int8", &y_int8_base}, {"w4a8", &y_w4_base}}}) {
    for (const auto& [ztag, lpath, strength] : std::array<std::tuple<const char*, fs::path, float>, 2>{
             {{"branch_scale0", lora_active_p, 0.0f}, {"branch_zeroB", lora_zero_b_p, 1.0f}}}) {
      const lora::Stack stack =
          lora::open(std::array<lora::File, 1>{lora::File{lpath, strength, lora::Apply::branch}}, lins);
      const std::vector<bf16> y_z = run_branch_over_base(x_h, *y_base, stack, lins[0].key, k_m, k_n, k_k, stream);
      require(test_gpu::count_diff_bytes(y_z.data(), y_base->data(), y_base->size() * sizeof(bf16)) == 0,
              std::string(ztag) + "_" + base_name + ": branch output must match base bit-for-bit at zero delta");
    }

    const float active_s = 0.75f;
    const lora::Stack stack =
        lora::open(std::array<lora::File, 1>{lora::File{lora_active_p, active_s, lora::Apply::branch}}, lins);
    const std::vector<bf16> y_act = run_branch_over_base(x_h, *y_base, stack, lins[0].key, k_m, k_n, k_k, stream);
    std::vector<double> y_want = lora_oracle::bf16_to_f64(*y_base);
    lora_oracle::add_branch_f64(y_want, k_m, k_n, lora_oracle::bf16_to_f64(x_h), k_k, delta_f64, k_n, 0, active_s);
    const auto par = test_gpu::compare_parity(y_act.data(), y_want.data(), y_want.size(), true);
    std::printf("[adapters_zero_delta] branch_active_%-4s rel_l2=%.3e cos=%.6f\n", base_name, par.rel_l2, par.cosine);
    require(par.rel_l2 < 8.0e-3 && par.cosine > 0.9999,
            std::string("branch_active_") + base_name + " parity failure");
    require(test_gpu::max_abs(y_act, *y_base) > 1e-2,
            std::string("branch_active_") + base_name + " must visibly alter output");
  }
}

void test_controlnet_zero_delta_and_active(Rng& rng, cudaStream_t stream) {
  constexpr int k_rows = 8;
  constexpr int k_h = model::hidden;
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, k_k), 0.5);
  const auto w_f32 = test_gpu::rand_f32_g4(rng, sz(k_h, k_k), 0.12);
  const Int8DeviceWeight i8_w(w_f32, k_h, k_k);
  const std::vector<bf16> h_i8 = run_int8_base(x_h, i8_w, k_rows, k_k, stream);

  const Int4HostWeight hw_w4 = test_gpu::make_int4_weight(rng, k_h, k_k, 16, 64, false);
  const Int4DeviceWeight w4_w(hw_w4);
  const std::vector<bf16> h_w4 = run_w4a8_base(x_h, w4_w, k_rows, k_k, 16, 64, stream);

  const auto skip = test_gpu::rand_bf16_g4(rng, sz(k_rows, k_h), 1.2);
  const auto bias = test_gpu::rand_f32_g4(rng, sz(k_h), 0.3);
  const DeviceBuf<bf16> d_skip(skip);
  const DeviceBuf<float> d_bias(bias);

  auto round_bf16 = [](float v) { return __bfloat162float(__float2bfloat16(v)); };

  for (const auto& [base_name, h_base] :
       std::array<std::pair<const char*, const std::vector<bf16>*>, 2>{{{"int8", &h_i8}, {"w4a8", &h_w4}}}) {
    const DeviceBuf<bf16> d_base(*h_base);
    DeviceBuf<bf16> d_out(h_base->size());

    embed::add_control_skip(d_skip.ptr, d_bias.ptr, 0.0f, d_base.ptr, k_rows, d_out.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got0 = d_out.download();
    require(test_gpu::count_diff_bytes(got0.data(), h_base->data(), h_base->size() * sizeof(bf16)) == 0,
            std::string("controlnet_scale0_") + base_name + ": must match base bit-for-bit");

    const float scale = 1.25f;
    embed::add_control_skip(d_skip.ptr, d_bias.ptr, scale, d_base.ptr, k_rows, d_out.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got1 = d_out.download();
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < got1.size(); ++i) {
      const float hint = round_bf16(round_bf16(__bfloat162float(skip[i]) + bias[i % k_h]) * scale);
      const float want = round_bf16(__bfloat162float((*h_base)[i]) + hint);
      if (__bfloat162float(got1[i]) != want) ++diffs;
    }
    std::printf("[adapters_zero_delta] controlnet_%-4s    scale0=0_diff active_diffs=%zu\n", base_name, diffs);
    require(diffs == 0, std::string("controlnet_active_") + base_name + ": host BF16 sequence mismatch");
    require(test_gpu::max_abs(got1, *h_base) > 1e-2, "controlnet active must alter hidden state");
  }
}

void test_platokey_zero_delta_and_active(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  constexpr int k_rows = 24;
  constexpr int k_d = 128;
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, k_d), 0.7);

  std::vector<float> eye(sz(k_d, k_d), 0.0f);
  for (int i = 0; i < k_d; ++i) eye[sz(i, k_d) + sz(i)] = 1.0f;
  const std::vector<float> zeros(k_d, 0.0f);

  const fs::path p_id = dir / "plato_identity.safetensors";
  write_safetensors(p_id,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"weight", view_f32(eye, {k_d, k_d})},
                        {"mu_x", view_f32(zeros, {k_d})},
                        {"mu_y", view_f32(zeros, {k_d})},
                    },
                    std::vector<std::pair<std::string, std::string>>{{"plato.contrast", "1.0"}});
  const PlatoKey id_key = PlatoKey::load(p_id, k_d, k_d);
  const std::vector<bf16> y_id = id_key.project(x_h, {}, stream);
  require(test_gpu::count_diff_bytes(y_id.data(), x_h.data(), x_h.size() * sizeof(bf16)) == 0,
          "PlatoKey identity must preserve input bit-for-bit");

  const fs::path p_bad_contrast = dir / "plato_bad_contrast.safetensors";
  write_safetensors(p_bad_contrast,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"weight", view_f32(eye, {k_d, k_d})},
                        {"mu_x", view_f32(zeros, {k_d})},
                        {"mu_y", view_f32(zeros, {k_d})},
                    },
                    std::vector<std::pair<std::string, std::string>>{{"plato.contrast", "0.0"}});
  require(!check::error_of([&] { (void)PlatoKey::load(p_bad_contrast, k_d, k_d); }).empty(),
          "PlatoKey must fail closed on non-positive plato.contrast=0.0");

  const std::vector<float> zero_w(sz(k_d, k_d), 0.0f);
  const fs::path p_zero_w = dir / "plato_zero_w.safetensors";
  write_safetensors(p_zero_w,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"weight", view_f32(zero_w, {k_d, k_d})},
                        {"mu_x", view_f32(zeros, {k_d})},
                        {"mu_y", view_f32(zeros, {k_d})},
                    },
                    std::vector<std::pair<std::string, std::string>>{{"plato.contrast", "1.0"}});
  const PlatoKey zero_key = PlatoKey::load(p_zero_w, k_d, k_d);
  const std::vector<bf16> y_zero = zero_key.project(x_h, {}, stream);
  for (bf16 v : y_zero) require(__bfloat162float(v) == 0.0f, "PlatoKey W=0 mu_y=0 must output exact zero");

  const auto w = test_gpu::rand_f32_g4(rng, sz(k_d, k_d), 0.15);
  const auto mu_x = test_gpu::rand_f32_g4(rng, sz(k_d), 0.5);
  const auto mu_y = test_gpu::rand_f32_g4(rng, sz(k_d), 0.25);
  const fs::path p_act = dir / "plato_active.safetensors";
  write_safetensors(p_act,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"weight", view_f32(w, {k_d, k_d})},
                        {"mu_x", view_f32(mu_x, {k_d})},
                        {"mu_y", view_f32(mu_y, {k_d})},
                    },
                    std::vector<std::pair<std::string, std::string>>{{"plato.contrast", "1.2"}});
  const PlatoKey act_key = PlatoKey::load(p_act, k_d, k_d);
  const std::vector<bf16> y_act = act_key.project(x_h, {}, stream);
  std::vector<double> ref(sz(k_rows, k_d), 0.0);
  for (int r = 0; r < k_rows; ++r) {
    for (int j = 0; j < k_d; ++j) {
      double acc = 0.0;
      for (int c = 0; c < k_d; ++c) {
        acc += (test_gpu::scalar_f64(x_h[sz(r, k_d) + sz(c)]) - double(mu_x[sz(c)])) * double(w[sz(j, k_d) + sz(c)]);
      }
      ref[sz(r, k_d) + sz(j)] = 1.2 * acc + double(mu_y[sz(j)]);
    }
  }
  const auto par = test_gpu::compare_parity(y_act.data(), ref.data(), ref.size(), true);
  std::printf("[adapters_zero_delta] platokey_active    rel_l2=%.3e cos=%.6f\n", par.rel_l2, par.cosine);
  require(par.rel_l2 < 1.0e-2 && par.cosine > 0.9999, "PlatoKey active parity failure");
}

void test_dial_zero_delta_and_active(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  constexpr int k_h = model::hidden;
  const auto shift_bf = test_gpu::rand_bf16_g4(rng, sz(k_h), 0.35);
  const auto bias_bf = test_gpu::rand_bf16_g4(rng, sz(k_h), 0.2);

  const fs::path dial_p = dir / "test_dial.safetensors";
  auto view_bf16 = [](const std::vector<bf16>& v, std::vector<std::int64_t> shape) -> TensorView {
    return {Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(bf16)};
  };
  write_safetensors(dial_p,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"token_refiner.dials_shift", view_bf16(shift_bf, {k_h})},
                        {"condition_proj.diff_b", view_bf16(bias_bf, {k_h})},
                    },
                    std::vector<std::pair<std::string, std::string>>{{"model_family", "minimax_h3"}});

  const dial::Spec zero_spec{.path = dial_p, .strength = 0.0};
  const dial::Result zero_res = dial::build(std::span(&zero_spec, 1), {}, model::k_h3_dial_schema, false);
  for (float v : zero_res.shift) require(v == 0.0f, "dial strength=0 must yield zero shift");
  for (float v : zero_res.condition_bias) require(v == 0.0f, "dial strength=0 must yield zero condition_bias");

  const dial::Spec act_spec{.path = dial_p, .strength = 0.8};
  const dial::Result act_res = dial::build(std::span(&act_spec, 1), {}, model::k_h3_dial_schema, false);
  require(act_res.shift.size() == sz(k_h) && act_res.condition_bias.size() == sz(k_h),
          "dial active must populate full hidden-sized shift and condition_bias");
  for (int i = 0; i < k_h; ++i) {
    require(std::fabs(act_res.shift[sz(i)] - __bfloat162float(shift_bf[sz(i)]) * 0.8f) < 1e-5f,
            "dial shift scaling mismatch");
    require(std::fabs(act_res.condition_bias[sz(i)] - __bfloat162float(bias_bf[sz(i)]) * 0.8f) < 1e-5f,
            "dial bias scaling mismatch");
  }

  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.5);
  std::vector<bf16> x_shifted(x_h.size());
  for (int r = 0; r < k_m; ++r) {
    for (int c = 0; c < k_k; ++c) {
      x_shifted[sz(r, k_k) + sz(c)] = __float2bfloat16_rn(__bfloat162float(x_h[sz(r, k_k) + sz(c)]) + act_res.shift[sz(c)]);
    }
  }
  const auto w_f32 = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.2);
  const Int8DeviceWeight i8_w(w_f32, k_n, k_k);
  const Int4HostWeight hw_w4 = test_gpu::make_int4_weight(rng, k_n, k_k, 16, 64, false);
  const Int4DeviceWeight w4_w(hw_w4);

  const std::vector<bf16> y_i8_0 = run_int8_base(x_h, i8_w, k_m, k_k, stream);
  const std::vector<bf16> y_i8_d = run_int8_base(x_shifted, i8_w, k_m, k_k, stream);
  const std::vector<bf16> y_w4_0 = run_w4a8_base(x_h, w4_w, k_m, k_k, 16, 64, stream);
  const std::vector<bf16> y_w4_d = run_w4a8_base(x_shifted, w4_w, k_m, k_k, 16, 64, stream);

  std::vector<double> ref_i8_d(sz(k_m, k_n), 0.0);
  for (int r = 0; r < k_m; ++r) {
    for (int o = 0; o < k_n; ++o) {
      double acc = 0.0;
      for (int c = 0; c < k_k; ++c) {
        acc += test_gpu::scalar_f64(x_shifted[sz(r, k_k) + sz(c)]) * double(w_f32[sz(o, k_k) + sz(c)]);
      }
      ref_i8_d[sz(r, k_n) + sz(o)] = acc;
    }
  }
  const auto par_i8 = test_gpu::compare_parity(y_i8_d.data(), ref_i8_d.data(), ref_i8_d.size(), true);
  double worst_w4 = 0.0;
  for (int r = 0; r < k_m; ++r) {
    const auto row_ref = test_gpu::oracle_row_int4(x_shifted.data() + sz(r, k_k), hw_w4, linear::Path::w4a8);
    worst_w4 = std::max(worst_w4, test_gpu::rel_l2(y_w4_d.data() + sz(r, k_n), row_ref.data(), row_ref.size(), true));
  }
  std::printf("[adapters_zero_delta] dial_active_int8   rel_l2=%.3e dial_active_w4a8 rel_l2=%.3e\n", par_i8.rel_l2,
              worst_w4);
  require(par_i8.rel_l2 < 3.0e-2 && worst_w4 < 3.0e-2, "dial active quantized forward parity failure");
  require(test_gpu::max_abs(y_i8_d, y_i8_0) > 1e-2 && test_gpu::max_abs(y_w4_d, y_w4_0) > 1e-2,
          "dial active shift must visibly alter quantized forward outputs");
}

}

int main() {
  return test_gpu::run("adapters_zero_delta_matrix", [] {
    check::ScratchDir scratch("adapters_zero_delta_matrix");
    gpu::Stream stream = gpu::Stream::create(false);
    Rng rng(20260421ull);
    test_lora_fold_and_branch_matrix(scratch.dir, rng, stream);
    test_controlnet_zero_delta_and_active(rng, stream);
    test_platokey_zero_delta_and_active(scratch.dir, rng, stream);
    test_dial_zero_delta_and_active(scratch.dir, rng, stream);
  });
}
