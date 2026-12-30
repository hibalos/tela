#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"
#include "core/safetensors_cuda.h"
#include "gpu/profile.h"
#include "common/int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "models/common/quantize.h"
#include "common/nvfp4_oracle.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_m = 48;
constexpr int k_n = 256;
constexpr int k_k = 512;

template <class T>
TensorView make_view(Dtype dtype, std::vector<std::int64_t> shape, const std::vector<T>& data) {
  return {dtype, std::move(shape), reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(T)};
}

std::vector<double> matmul_bf16_ref(const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& w,
                                    int m, int n, int k) {
  std::vector<double> out(sz(m, n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int o = 0; o < n; ++o) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) {
        acc += test_gpu::scalar_f64(x[sz(r, k) + sz(c)]) * test_gpu::scalar_f64(w[sz(o, k) + sz(c)]);
      }
      out[sz(r, n) + sz(o)] = acc;
    }
  }
  return out;
}

void test_bf16_loader_roundtrip(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.7);
  const auto w_f32 = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.25);
  std::vector<__nv_bfloat16> w_bf16(sz(k_n, k_k));
  std::vector<__half> w_f16(sz(k_n, k_k));
  for (std::size_t i = 0; i < w_f32.size(); ++i) {
    w_bf16[i] = __float2bfloat16_rn(w_f32[i]);
    w_f16[i] = __float2half_rn(w_f32[i]);
  }

  struct Variant {
    const char* tag;
    Dtype dtype;
  };
  constexpr Variant k_variants[] = {
      {"bf16_from_bf16", Dtype::bf16},
      {"bf16_from_f16", Dtype::f16},
      {"bf16_from_f32", Dtype::f32},
  };

  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  const std::vector<double> ref = matmul_bf16_ref(x_h, w_bf16, k_m, k_n, k_k);

  for (const Variant& v : k_variants) {
    const fs::path st_path = dir / (std::string(v.tag) + ".safetensors");
    TensorView tv{};
    if (v.dtype == Dtype::bf16) tv = make_view(Dtype::bf16, {k_n, k_k}, w_bf16);
    else if (v.dtype == Dtype::f16) tv = make_view(Dtype::f16, {k_n, k_k}, w_f16);
    else tv = make_view(Dtype::f32, {k_n, k_k}, w_f32);
    write_safetensors(st_path, std::vector<std::pair<std::string, TensorView>>{{"blk.lin.weight", tv}});

    const Safetensors st(st_path);
    Arena dev_arena;
    dev_arena.resize(sz(k_n, k_k) * sizeof(__nv_bfloat16));
    auto* dev_base = static_cast<std::byte*>(dev_arena.at(0));

    quant::StagedSmall small;
    std::vector<DevCopy> copies;
    std::vector<quant::F16Range> f16_ranges;
    quant::queue_matrix_resident(st, "blk.lin", k_n, k_k, linear::Format::bf16, dev_base, 0, 0, small, copies,
                                 f16_ranges, v.tag);
    small.append_copies(copies);
    PinnedUploader uploader;
    uploader.upload_batch(copies, stream);
    uploader.drain();
    quant::cast_f16_ranges(f16_ranges, dev_base, stream);

    linear::Weight w_view{};
    w_view.codes = dev_base;
    w_view.rows = k_n;
    w_view.cols = k_k;

    DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::bf16, linear::Input::plain, k_m, k_k, linear::Path::base));
    const linear::Coded coded =
        linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain, x_dev.ptr, k_m, k_k, cm.ptr, stream);
    DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
    linear::multiply(linear::Format::bf16, linear::Path::base, coded, w_view, y_dev.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto got = y_dev.download();
    const auto par = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
    std::printf("[quant_loader_roundtrip] %-18s rel_l2=%.3e cos=%.6f max_abs=%.3e\n", v.tag, par.rel_l2, par.cosine,
                par.max_abs);
    require(par.rel_l2 < 1.2e-2 && par.cosine > 0.9999,
            std::string(v.tag) + ": parity failure rel_l2=" + std::to_string(par.rel_l2));
  }
}

void test_int8_convrot_loader_roundtrip(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.8);
  const auto w_raw = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.25);

  std::vector<std::int8_t> q_row(sz(k_n, k_k));
  std::vector<float> s_row(sz(k_n));
  for (int r = 0; r < k_n; ++r) {
    std::vector<float> row(w_raw.begin() + std::ptrdiff_t(sz(r, k_k)),
                           w_raw.begin() + std::ptrdiff_t(sz(r + 1, k_k)));
    quant::convrot_256_inplace(row.data(), k_k);
    float amax = 0.0f;
    for (float v : row) amax = std::max(amax, std::fabs(v));
    const float sc = std::max(amax / 127.0f, 1e-8f);
    s_row[sz(r)] = sc;
    for (int c = 0; c < k_k; ++c) {
      q_row[sz(r, k_k) + sz(c)] =
          static_cast<std::int8_t>(std::clamp(static_cast<int>(std::lrint(row[sz(c)] / sc)), -127, 127));
    }
  }

  const std::string cq_good = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
  const std::vector<std::uint8_t> cq_bytes(cq_good.begin(), cq_good.end());
  const fs::path st_path = dir / "int8_convrot.safetensors";
  write_safetensors(st_path,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_row)},
                        {"blk.lin.weight_scale", make_view(Dtype::f32, {k_n, 1}, s_row)},
                        {"blk.lin.comfy_quant", make_view(Dtype::u8, {static_cast<std::int64_t>(cq_bytes.size())}, cq_bytes)},
                    });

  const Safetensors st(st_path);
  quant::verify_convrot_256(st, "blk.lin", k_k);

  const std::size_t w_bytes = sz(k_n, k_k);
  const std::size_t sc_off = round_up(w_bytes, std::size_t(256));
  const std::size_t total_bytes = sc_off + sz(k_n) * sizeof(float);
  Arena dev_arena;
  dev_arena.resize(total_bytes);
  auto* dev_base = static_cast<std::byte*>(dev_arena.at(0));

  quant::StagedSmall small;
  std::vector<DevCopy> copies;
  std::vector<quant::F16Range> f16_ranges;
  quant::queue_matrix_resident(st, "blk.lin", k_n, k_k, linear::Format::int8, dev_base, 0, sc_off, small, copies,
                               f16_ranges, "int8_convrot");
  small.append_copies(copies);
  PinnedUploader uploader;
  uploader.upload_batch(copies, stream);
  uploader.drain();

  linear::Weight w_view{};
  w_view.codes = dev_base;
  w_view.scale = reinterpret_cast<float*>(dev_base + sc_off);
  w_view.rows = k_n;
  w_view.cols = k_k;

  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::int8, linear::Input::plain, k_m, k_k, linear::Path::base));
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_dev.ptr, k_m, k_k, cm.ptr, stream);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
  linear::multiply(linear::Format::int8, linear::Path::base, coded, w_view, y_dev.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::vector<double>> act_rows;
  act_rows.reserve(sz(k_m));
  std::vector<double> unrot_ref(sz(k_m, k_n), 0.0);
  std::vector<double> rot_inner_ref(sz(k_m, k_n), 0.0);
  std::vector<float> w_rot_f32(sz(k_n, k_k));
  for (int o = 0; o < k_n; ++o) {
    std::copy_n(w_raw.data() + sz(o, k_k), sz(k_k), w_rot_f32.data() + sz(o, k_k));
    quant::convrot_256_inplace(w_rot_f32.data() + sz(o, k_k), k_k);
  }
  for (int r = 0; r < k_m; ++r) {
    auto x_row_f64 = test_gpu::to_f64(x_h.data() + sz(r, k_k), sz(k_k));
    std::vector<float> x_rot(sz(k_k));
    for (int c = 0; c < k_k; ++c) x_rot[sz(c)] = static_cast<float>(x_row_f64[sz(c)]);
    quant::convrot_256_inplace(x_rot.data(), k_k);
    for (int o = 0; o < k_n; ++o) {
      double acc_raw = 0.0;
      double acc_rot = 0.0;
      for (int c = 0; c < k_k; ++c) {
        acc_raw += x_row_f64[sz(c)] * double(w_raw[sz(o, k_k) + sz(c)]);
        acc_rot += double(x_rot[sz(c)]) * double(w_rot_f32[sz(o, k_k) + sz(c)]);
      }
      unrot_ref[sz(r, k_n) + sz(o)] = acc_raw;
      rot_inner_ref[sz(r, k_n) + sz(o)] = acc_rot;
    }
    act_rows.push_back(std::move(x_row_f64));
  }
  const double ortho_rel = test_gpu::rel_l2(rot_inner_ref, unrot_ref, true);
  require(ortho_rel < 1.0e-5, "convrot_256 orthogonality (Rx)(Rw)^T == x w^T failed: rel_l2=" + std::to_string(ortho_rel));

  const auto ref = oracle::products(act_rows, q_row.data(), s_row.data(), k_n, k_k, {});
  const auto got = y_dev.download();
  const auto par_q = test_gpu::compare_parity(got.data(), ref.exact.data(), ref.exact.size(), true);
  const auto par_raw = test_gpu::compare_parity(got.data(), unrot_ref.data(), unrot_ref.size(), true);
  std::printf("[quant_loader_roundtrip] %-18s rel_q=%.3e rel_raw=%.3e ortho=%.2e cos=%.6f\n", "int8_convrot",
              par_q.rel_l2, par_raw.rel_l2, ortho_rel, par_raw.cosine);
  require(par_q.rel_l2 < 2.0e-2 && par_raw.rel_l2 < 2.5e-2 && par_raw.cosine > 0.9995,
          "int8_convrot loader parity failure rel_q=" + std::to_string(par_q.rel_l2) +
              " rel_raw=" + std::to_string(par_raw.rel_l2));

  const std::string cq_bad = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})";
  const std::vector<std::uint8_t> cq_bad_bytes(cq_bad.begin(), cq_bad.end());
  const fs::path bad_path = dir / "int8_bad_gs.safetensors";
  write_safetensors(bad_path,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_row)},
                        {"blk.lin.weight_scale", make_view(Dtype::f32, {k_n, 1}, s_row)},
                        {"blk.lin.comfy_quant",
                         make_view(Dtype::u8, {static_cast<std::int64_t>(cq_bad_bytes.size())}, cq_bad_bytes)},
                    });
  const Safetensors bad_st(bad_path);
  require(!check::error_of([&] { quant::verify_convrot_256(bad_st, "blk.lin", k_k); }).empty(),
          "verify_convrot_256 must fail closed on convrot_groupsize=64");
}

void test_int8_scale_shapes_and_dtypes_roundtrip(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.7);
  const auto w_raw = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.25);

  float global_amax = 0.0f;
  for (float v : w_raw) global_amax = std::max(global_amax, std::fabs(v));
  const float scalar_sc = std::max(global_amax / 127.0f, 1e-4f);

  std::vector<std::int8_t> q_mat(sz(k_n, k_k));
  for (std::size_t i = 0; i < w_raw.size(); ++i) {
    q_mat[i] = static_cast<std::int8_t>(std::clamp(static_cast<int>(std::lrint(w_raw[i] / scalar_sc)), -127, 127));
  }

  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::int8, linear::Input::plain, k_m, k_k, linear::Path::base));
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_dev.ptr, k_m, k_k, cm.ptr, stream);

  auto run_variant = [&](const std::string& tag, const TensorView& scale_view) -> std::vector<__nv_bfloat16> {
    const fs::path st_path = dir / ("scale_mat_" + tag + ".safetensors");
    write_safetensors(st_path,
                      std::vector<std::pair<std::string, TensorView>>{
                          {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_mat)},
                          {"blk.lin.weight_scale", scale_view},
                      });
    const Safetensors st(st_path);
    const std::size_t w_bytes = sz(k_n, k_k);
    const std::size_t sc_off = round_up(w_bytes, std::size_t(256));
    Arena dev_arena;
    dev_arena.resize(sc_off + sz(k_n) * sizeof(float));
    auto* dev_base = static_cast<std::byte*>(dev_arena.at(0));

    quant::StagedSmall small;
    std::vector<DevCopy> copies;
    std::vector<quant::F16Range> f16_ranges;
    quant::queue_matrix_resident(st, "blk.lin", k_n, k_k, linear::Format::int8, dev_base, 0, sc_off, small, copies,
                                 f16_ranges, tag);
    small.append_copies(copies);
    PinnedUploader uploader;
    uploader.upload_batch(copies, stream);
    uploader.drain();

    linear::Weight w_view{};
    w_view.codes = dev_base;
    w_view.scale = reinterpret_cast<float*>(dev_base + sc_off);
    w_view.rows = k_n;
    w_view.cols = k_k;

    DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
    linear::multiply(linear::Format::int8, linear::Path::base, coded, w_view, y_dev.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return y_dev.download();
  };

  const std::vector<float> ref_f32_rows(sz(k_n), scalar_sc);
  const std::vector<float> ref_f16_rows(sz(k_n), __half2float(__float2half_rn(scalar_sc)));
  const std::vector<float> ref_bf16_rows(sz(k_n), __bfloat162float(__float2bfloat16_rn(scalar_sc)));

  const auto y_ref_f32 = run_variant("ref_f32_2d", make_view(Dtype::f32, {k_n, 1}, ref_f32_rows));
  const auto y_ref_f16 = run_variant("ref_f16_2d", make_view(Dtype::f32, {k_n, 1}, ref_f16_rows));
  const auto y_ref_bf16 = run_variant("ref_bf16_2d", make_view(Dtype::f32, {k_n, 1}, ref_bf16_rows));

  auto require_exact = [&](const std::string& tag, const std::vector<__nv_bfloat16>& got,
                           const std::vector<__nv_bfloat16>& expected) {
    const auto expected_f64 = test_gpu::to_f64(expected.data(), expected.size());
    const auto par = test_gpu::compare_parity(got.data(), expected_f64.data(), expected_f64.size(), true);
    require(par.rel_l2 == 0.0 && par.max_abs == 0.0,
            tag + ": expected exact match vs rowwise F32 oracle, rel_l2=" + std::to_string(par.rel_l2) +
                " max_abs=" + std::to_string(par.max_abs));
  };

  struct ShapeSpec {
    const char* name;
    std::vector<std::int64_t> shape;
    std::size_t elems;
  };
  const std::vector<ShapeSpec> shapes = {
      {"2d_row", {k_n, 1}, sz(k_n)},
      {"1d_row", {k_n}, sz(k_n)},
      {"2d_scalar", {1, 1}, 1},
      {"1d_scalar", {1}, 1},
      {"0d_scalar", {}, 1},
  };

  for (const auto& sp : shapes) {
    {
      const std::vector<float> vals(sp.elems, scalar_sc);
      const std::string tag = std::string("f32_") + sp.name;
      require_exact(tag, run_variant(tag, make_view(Dtype::f32, sp.shape, vals)), y_ref_f32);
    }
    {
      const std::vector<__half> vals(sp.elems, __float2half_rn(scalar_sc));
      const std::string tag = std::string("f16_") + sp.name;
      require_exact(tag, run_variant(tag, make_view(Dtype::f16, sp.shape, vals)), y_ref_f16);
    }
    {
      const std::vector<__nv_bfloat16> vals(sp.elems, __float2bfloat16_rn(scalar_sc));
      const std::string tag = std::string("bf16_") + sp.name;
      require_exact(tag, run_variant(tag, make_view(Dtype::bf16, sp.shape, vals)), y_ref_bf16);
    }
  }

  for (const auto& [tag, dt, shape] : std::vector<std::tuple<const char*, Dtype, std::vector<std::int64_t>>>{
           {"kept_f32_scalar", Dtype::f32, {1}},
           {"kept_f16_scalar", Dtype::f16, {}},
           {"kept_bf16_row", Dtype::bf16, {k_n}},
       }) {
    const fs::path src_p = dir / (std::string(tag) + "_src.safetensors");
    const std::size_t elems = (!shape.empty() && shape[0] == k_n) ? sz(k_n) : 1u;
    if (dt == Dtype::f32) {
      const std::vector<float> vals(elems, scalar_sc);
      write_safetensors(src_p, std::vector<std::pair<std::string, TensorView>>{
                                   {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_mat)},
                                   {"blk.lin.weight_scale", make_view(Dtype::f32, shape, vals)},
                               });
    } else if (dt == Dtype::f16) {
      const std::vector<__half> vals(elems, __float2half_rn(scalar_sc));
      write_safetensors(src_p, std::vector<std::pair<std::string, TensorView>>{
                                   {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_mat)},
                                   {"blk.lin.weight_scale", make_view(Dtype::f16, shape, vals)},
                               });
    } else {
      const std::vector<__nv_bfloat16> vals(elems, __float2bfloat16_rn(scalar_sc));
      write_safetensors(src_p, std::vector<std::pair<std::string, TensorView>>{
                                   {"blk.lin.weight", make_view(Dtype::i8, {k_n, k_k}, q_mat)},
                                   {"blk.lin.weight_scale", make_view(Dtype::bf16, shape, vals)},
                               });
    }
    const Safetensors src_st(src_p);
    std::vector<float> expanded;
    const std::span<const std::byte> sc_bytes = quant::read_int8_row_scale_bytes(src_st, "blk.lin", k_n, expanded);
    const TensorView& w_tv = src_st.at("blk.lin.weight");
    const fs::path exp_p = dir / (std::string(tag) + "_exp.safetensors");
    const std::vector<TensorSpec> exp_specs = {
        {"blk.lin.weight", "I8", {k_n, k_k}, static_cast<std::uint64_t>(w_tv.bytes)},
        {"blk.lin.weight_scale", "F32", {k_n, 1}, static_cast<std::uint64_t>(sc_bytes.size())},
    };
    const std::vector<std::pair<std::string, std::string>> exp_meta = {{"format", "pt"}};
    SafetensorsStreamWriter writer(exp_p, exp_specs, exp_meta);
    writer.write_host(w_tv.data, w_tv.bytes);
    writer.write_host(sc_bytes.data(), sc_bytes.size());
    writer.finish();

    const DeviceBuf<std::int8_t> d_w(q_mat);
    DeviceBuf<float> d_sc(sz(k_n));
    CUDA_CHECK(cudaMemcpyAsync(d_sc.ptr, sc_bytes.data(), sc_bytes.size(), cudaMemcpyHostToDevice, stream));
    linear::Weight w_view{};
    w_view.codes = d_w.ptr;
    w_view.scale = d_sc.ptr;
    w_view.rows = k_n;
    w_view.cols = k_k;
    DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
    linear::multiply(linear::Format::int8, linear::Path::base, coded, w_view, y_dev.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& y_ref = (dt == Dtype::f32) ? y_ref_f32 : (dt == Dtype::f16 ? y_ref_f16 : y_ref_bf16);
    require_exact(tag, y_dev.download(), y_ref);
  }
  std::printf("[quant_loader_roundtrip] int8_scale_matrix 15/15 + kept_int8 3/3 exact (rel_l2=0.0 max_abs=0.0)\n");
}

void test_w4a8_loader_roundtrip(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  constexpr int k_rank = 32;
  constexpr int k_grp = 64;
  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, k_n, k_k, k_rank, k_grp, true);
  const fs::path st_path = dir / "w4a8_int4.safetensors";
  write_safetensors(st_path,
                    std::vector<std::pair<std::string, TensorView>>{
                        {"blk.lin.qweight", make_view(Dtype::u8, {k_n, k_k / 2}, hw.q_weight)},
                        {"blk.lin.scales", make_view(Dtype::f16, {k_n, k_k / k_grp}, hw.w_scale_nk)},
                        {"blk.lin.smooth", make_view(Dtype::bf16, {k_k}, hw.smooth_scale)},
                        {"blk.lin.lora_up", make_view(Dtype::bf16, {k_n, k_rank}, hw.lora_up)},
                        {"blk.lin.lora_down", make_view(Dtype::bf16, {k_rank, k_k}, hw.lora_down)},
                        {"blk.lin.bias", make_view(Dtype::bf16, {k_n}, hw.bias)},
                    });

  const Safetensors st(st_path);
  std::vector<std::uint8_t> qw(sz(k_n, k_k / 2));
  std::vector<__half> sc(sz(k_n, k_k / k_grp));
  std::vector<__nv_bfloat16> sm(sz(k_k)), lu(sz(k_n, k_rank)), ld(sz(k_rank, k_k)), bias(sz(k_n));
  quant::read_tensor_bytes(st, "blk.lin.qweight", qw.data(), qw.size(), "w4a8");
  quant::read_tensor_bytes(st, "blk.lin.scales", sc.data(), sc.size() * sizeof(__half), "w4a8");
  read_into(st, "blk.lin.smooth", sm.data(), sm.size());
  read_into(st, "blk.lin.lora_up", lu.data(), lu.size());
  read_into(st, "blk.lin.lora_down", ld.data(), ld.size());
  read_into(st, "blk.lin.bias", bias.data(), bias.size());

  DeviceBuf<std::uint8_t> mem(linear::int4::weight_bytes(k_n, k_k, k_rank, k_grp));
  linear::Weight w_view = linear::int4::place_weight(mem.ptr, k_n, k_k, k_rank, k_grp);
  test_gpu::upload_vec(const_cast<void*>(w_view.codes), qw);
  test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w_view.lora_up), lu);
  const DeviceBuf<__half> sc_dev(sc);
  const DeviceBuf<__nv_bfloat16> ld_dev(ld), sm_dev(sm), bias_dev(bias);
  CUDA_CHECK(cudaStreamSynchronize(0));
  linear::int4::prepare_weight(sc_dev.ptr, ld_dev.ptr, sm_dev.ptr, w_view, stream);
  w_view.bias = bias_dev.ptr;

  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.7);
  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  DeviceBuf<std::uint8_t> cm(linear::w4a8::coded_bytes(linear::Input::plain, k_m, k_k, k_rank, k_grp));
  const linear::Coded coded =
      linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain, x_dev.ptr, k_m, k_k, cm.ptr, stream, &w_view);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
  linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, w_view, y_dev.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto got = y_dev.download();
  double worst_rel = 0.0;
  double worst_cos = 1.0;
  for (int r = 0; r < k_m; ++r) {
    const auto ref_row = test_gpu::oracle_row_int4(x_h.data() + sz(r, k_k), hw, linear::Path::w4a8);
    const auto par = test_gpu::compare_parity(got.data() + sz(r, k_n), ref_row.data(), ref_row.size(), true);
    worst_rel = std::max(worst_rel, par.rel_l2);
    worst_cos = std::min(worst_cos, par.cosine);
  }
  std::printf("[quant_loader_roundtrip] %-18s rel_l2=%.3e min_cos=%.6f\n", "w4a8_int4", worst_rel, worst_cos);
  require(worst_rel < 2.5e-2 && worst_cos > 0.999,
          "w4a8_int4 loader parity failure rel_l2=" + std::to_string(worst_rel));
}

void test_nvfp4_loader_roundtrip(const fs::path& dir, Rng& rng, cudaStream_t stream) {
  const gpu::Facts facts = gpu::read(0);
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.6);
  const auto x_f32 = test_gpu::to_f32(x_h);
  const auto w_f32 = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.25);

  for (const int hadamard : {0, 16}) {
    std::vector<std::uint8_t> qw(sz(k_n, k_k / 2));
    std::vector<std::uint8_t> sw(sz(k_n, k_k / linear::nvfp4::k_block_elems));
    float sw2 = 1.0f;
    linear::nvfp4::quantize_host(w_f32.data(), k_n, k_k, qw.data(), sw.data(), &sw2, hadamard == 16, true);
    const std::vector<float> sw2_vec{sw2};

    const std::string tag = hadamard == 16 ? "nvfp4_h16" : "nvfp4_h0";
    const fs::path st_path = dir / (tag + ".safetensors");
    write_safetensors(st_path,
                      std::vector<std::pair<std::string, TensorView>>{
                          {"blk.lin.weight", make_view(Dtype::u8, {k_n, k_k / 2}, qw)},
                          {"blk.lin.weight_scale",
                           make_view(Dtype::u8, {k_n, k_k / linear::nvfp4::k_block_elems}, sw)},
                          {"blk.lin.weight_scale_2", make_view(Dtype::f32, {1}, sw2_vec)},
                      });

    const Safetensors st(st_path);
    std::vector<std::uint8_t> qw_rd(sz(k_n, k_k / 2));
    std::vector<std::uint8_t> sw_rd(sz(k_n, k_k / linear::nvfp4::k_block_elems));
    quant::read_tensor_bytes(st, "blk.lin.weight", qw_rd.data(), qw_rd.size(), tag);
    quant::read_tensor_bytes(st, "blk.lin.weight_scale", sw_rd.data(), sw_rd.size(), tag);
    const float sw2_rd = static_cast<float>(read_scalar_f64(st, "blk.lin.weight_scale_2"));

    std::vector<std::uint8_t> sw_packed(
        sz(linear::nvfp4::scale_k64_count(k_k), linear::nvfp4::scale_row_stride(k_n)) * 4u, 0u);
    linear::nvfp4::pack_scales_host(sw_rd.data(), sw_packed.data(), k_n, k_k);

    const DeviceBuf<std::uint8_t> d_qw(qw_rd), d_sw(sw_packed);
    const DeviceBuf<float> d_sw2(std::vector<float>{sw2_rd});
    const linear::Weight w_nv{
        .codes = d_qw.ptr,
        .scale = d_sw2.ptr,
        .rows = k_n,
        .cols = k_k,
        .group_size = linear::nvfp4::k_block_elems,
        .block_scale = d_sw.ptr,
        .hadamard = hadamard,
    };

    const DeviceBuf<__nv_bfloat16> x_dev(x_h);
    DeviceBuf<__nv_bfloat16> y_dev(sz(k_m, k_n));
    std::vector<double> ref(sz(k_m, k_n), 0.0);

    if (facts.has_fp4) {
      DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, k_m, k_k, linear::Path::base));
      const linear::Coded coded = linear::quantize(linear::Format::nvfp4, linear::Path::base, linear::Input::plain,
                                                   x_dev.ptr, k_m, k_k, cm.ptr, stream, &w_nv);
      linear::multiply(linear::Format::nvfp4, linear::Path::base, coded, w_nv, y_dev.ptr, stream);
      std::vector<std::uint8_t> qx(sz(k_m, k_k / 2)), sx(sz(k_m, k_k / 16));
      std::vector<float> sx2(sz(k_m));
      linear::nvfp4::quantize_rows_host(x_f32.data(), k_m, k_k, qx.data(), sx.data(), sx2.data(), hadamard == 16, true);
      linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw_rd.data(), sw_rd.data(), sw2_rd, k_m, k_n,
                                         k_k, ref.data());
    } else {
      DeviceBuf<__nv_bfloat16> w_deq_dev(sz(k_n, k_k));
      linear::nvfp4::dequantize_weight(w_nv, w_deq_dev.ptr, stream);
      linear::Weight w_bf16{.codes = w_deq_dev.ptr, .rows = k_n, .cols = k_k};
      DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::bf16, linear::Input::plain, k_m, k_k, linear::Path::base));
      const linear::Coded coded = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain,
                                                   x_dev.ptr, k_m, k_k, cm.ptr, stream);
      linear::multiply(linear::Format::bf16, linear::Path::base, coded, w_bf16, y_dev.ptr, stream);

      std::vector<float> w_deq_host(sz(k_n, k_k));
      linear::nvfp4::dequantize_host(qw_rd.data(), sw_rd.data(), sw2_rd, k_n, k_k, w_deq_host.data(), hadamard == 16);
      std::vector<__nv_bfloat16> w_deq_bf16(sz(k_n, k_k));
      for (std::size_t i = 0; i < w_deq_host.size(); ++i) w_deq_bf16[i] = __float2bfloat16_rn(w_deq_host[i]);
      ref = matmul_bf16_ref(x_h, w_deq_bf16, k_m, k_n, k_k);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = y_dev.download();
    const auto par = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
    std::printf("[quant_loader_roundtrip] %-18s path=%s rel_l2=%.3e cos=%.6f\n", tag.c_str(),
                facts.has_fp4 ? "native_fp4" : "bf16_dequant", par.rel_l2, par.cosine);
    require(par.rel_l2 < 2.5e-2 && par.cosine > 0.999,
            tag + ": parity failure rel_l2=" + std::to_string(par.rel_l2));
  }
}

}

int main() {
  return test_gpu::run("quant_loader_roundtrip", [] {
    check::ScratchDir scratch("quant_loader_roundtrip");
    gpu::Stream stream = gpu::Stream::create(false);
    Rng rng(20260420ull);
    test_bf16_loader_roundtrip(scratch.dir, rng, stream);
    test_int8_convrot_loader_roundtrip(scratch.dir, rng, stream);
    test_int8_scale_shapes_and_dtypes_roundtrip(scratch.dir, rng, stream);
    test_w4a8_loader_roundtrip(scratch.dir, rng, stream);
    test_nvfp4_loader_roundtrip(scratch.dir, rng, stream);
  });
}
