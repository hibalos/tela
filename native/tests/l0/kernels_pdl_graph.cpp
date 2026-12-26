#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int8DeviceWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_waves = 30;

struct PdlForceOffGuard {
  bool prev = false;
  explicit PdlForceOffGuard(bool force_off) noexcept
      : prev(perf::state().pdl.force_off.exchange(force_off, std::memory_order_acq_rel)) {}
  ~PdlForceOffGuard() noexcept { perf::state().pdl.force_off.store(prev, std::memory_order_release); }
  PdlForceOffGuard(const PdlForceOffGuard&) = delete;
  PdlForceOffGuard& operator=(const PdlForceOffGuard&) = delete;
};

void require_all_finite_bf16(const std::vector<__nv_bfloat16>& values, const char* label) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    require(std::isfinite(__bfloat162float(values[i])),
            std::string(label) + ": non-finite output at index " + std::to_string(i));
  }
}

void require_waves_bit_exact(const std::vector<std::vector<__nv_bfloat16>>& a,
                             const std::vector<std::vector<__nv_bfloat16>>& b, const char* label) {
  require(a.size() == b.size(), std::string(label) + ": wave count mismatch");
  for (std::size_t w = 0; w < a.size(); ++w) {
    require(a[w].size() == b[w].size(), std::string(label) + ": wave size mismatch");
    require(a[w].empty() || std::memcmp(a[w].data(), b[w].data(), a[w].size() * sizeof(__nv_bfloat16)) == 0,
            std::string(label) + ": wave " + std::to_string(w) + " differed between PDL OFF and ON");
  }
}

void test_int8_norm_swiglu_gate_chain(cudaStream_t stream, Rng& rng) {
  constexpr int k_hidden = 256;
  constexpr int k_inter = 256;
  const Int8DeviceWeight fc1(test_gpu::rand_f32_g4(rng, sz(2 * k_inter, k_hidden), 0.08), 2 * k_inter, k_hidden);
  const Int8DeviceWeight fc2(test_gpu::rand_f32_g4(rng, sz(k_hidden, k_inter), 0.08), k_hidden, k_inter);
  const DeviceBuf<__nv_bfloat16> nw_dev(test_gpu::rand_bf16_g4(rng, sz(k_hidden), 0.1, 1.0));
  const DeviceBuf<__nv_bfloat16> out_nw_dev(test_gpu::rand_bf16_g4(rng, sz(k_hidden), 0.1, 1.0));
  const DeviceBuf<float> shift_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> scale_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> res_gate_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.25));
  const DeviceBuf<float> mlp_gate_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.25));
  const bool use_fused_sq = linear::swiglu_quant_supported(linear::Format::int8, linear::Path::base);

  for (int m : {1, 33}) {
    const std::vector<norm::Range> ranges =
        m > 1 ? std::vector<norm::Range>{{0, m / 2, 0}, {m / 2, m, 1}} : std::vector<norm::Range>{{0, 1, 0}};
    const int n_tbl = static_cast<int>(ranges.size());
    const DeviceBuf<norm::Range> ranges_dev(ranges);

    std::vector<DeviceBuf<__nv_bfloat16>> x_waves, res_waves, h_waves;
    x_waves.reserve(k_waves);
    res_waves.reserve(k_waves);
    h_waves.reserve(k_waves);
    for (int w = 0; w < k_waves; ++w) {
      x_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(m, k_hidden), 0.5));
      res_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(m, k_hidden), 0.3));
      h_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(m, k_hidden), 0.4));
    }

    DeviceBuf<__nv_bfloat16> x_work(sz(m, k_hidden));
    DeviceBuf<__nv_bfloat16> mid_buf(sz(m, k_inter));
    DeviceBuf<__nv_bfloat16> h_work(sz(m, k_hidden));
    DeviceBuf<__nv_bfloat16> y_out(sz(m, k_hidden));
    DeviceBuf<std::uint8_t> coded1_mem(linear::int8::coded_bytes(linear::Input::plain, m, k_hidden));
    DeviceBuf<std::uint8_t> coded2_mem(linear::int8::coded_bytes(linear::Input::plain, m, k_inter));
    DeviceBuf<std::uint8_t> sq_scratch(std::max<std::size_t>(linear::int8::swiglu_quant_scratch_bytes(m, k_inter), 256));

    auto prep_wave = [&](int w) {
      gpu::copy_d2d(x_work.ptr, x_waves[w].ptr, x_work.bytes(), stream);
      gpu::copy_d2d(h_work.ptr, h_waves[w].ptr, h_work.bytes(), stream);
      coded1_mem.poison(0xFF, stream);
      coded2_mem.poison(0xFF, stream);
      mid_buf.poison_nan(stream);
      sq_scratch.poison(0xFF, stream);
    };

    auto launch_chain = [&](int w) {
      const linear::Norm ncfg{nw_dev.ptr, 1e-6f, shift_dev.ptr, scale_dev.ptr, k_hidden, ranges_dev.ptr, n_tbl,
                              linear::Residual{res_waves[w].ptr, res_gate_dev.ptr}};
      const linear::Coded c1 = linear::int8::quantize_norm(ncfg, x_work.ptr, 0, m, k_hidden, coded1_mem.ptr, stream);
      linear::Coded c2{};
      if (use_fused_sq) {
        c2 = linear::int8::multiply_swiglu_quantize(c1, fc1.view, coded2_mem.ptr, sq_scratch.ptr, stream);
      } else {
        linear::int8::multiply_swiglu(c1, fc1.view, mid_buf.ptr, stream);
        c2 = linear::int8::quantize(linear::Input::plain, mid_buf.ptr, m, k_inter, coded2_mem.ptr, stream);
      }
      const linear::Gate gate{h_work.ptr, mlp_gate_dev.ptr, k_hidden, ranges_dev.ptr, n_tbl, 0};
      linear::int8::multiply_gate(c2, fc2.view, gate, stream);
      norm::rms_norm(h_work.ptr, out_nw_dev.ptr, m, k_hidden, 1e-6f, y_out.ptr, stream);
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard pdl_guard(force_pdl_off);
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w = 0; w < k_waves; ++w) {
        prep_wave(w);
        y_out.poison_nan(stream);
        launch_chain(w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w] = y_out.download(stream);
        require_all_finite_bf16(outs[w], "int8_norm_swiglu_gate");
      }
      return outs;
    };

    const auto off_waves = run_waves(true);
    const auto on_waves = run_waves(false);
    require_waves_bit_exact(off_waves, on_waves, "int8_norm_swiglu_gate");

    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch_chain(0); }, y_out, [&] { prep_wave(0); });
  }
  std::printf("PASS pdl_graph int8 norm+swiglu+gate (30 waves x M=1,33 + CUDA graph)\n");
}

void test_int4_w4a8_chain(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr int k_hidden = 256;
  constexpr int k_inter = 256;
  constexpr int k_grp = 256;
  constexpr int k_rank = 32;
  constexpr int k_m = 17;

  const Int4DeviceWeight fc1(test_gpu::make_int4_weight(rng, 2 * k_inter, k_hidden, k_rank, k_grp));
  const Int4DeviceWeight fc2(test_gpu::make_int4_weight(rng, k_hidden, k_inter, k_rank, k_grp));
  const DeviceBuf<__nv_bfloat16> nw_dev(test_gpu::rand_bf16_g4(rng, sz(k_hidden), 0.1, 1.0));
  const DeviceBuf<__nv_bfloat16> out_nw_dev(test_gpu::rand_bf16_g4(rng, sz(k_hidden), 0.1, 1.0));
  const DeviceBuf<float> shift_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> scale_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> res_gate_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.25));
  const DeviceBuf<float> mlp_gate_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.25));
  const DeviceBuf<norm::Range> ranges_dev(std::vector<norm::Range>{{0, k_m / 2, 0}, {k_m / 2, k_m, 1}});

  std::vector<linear::Path> paths = {linear::Path::w4a8};
  if (facts.cc < 90) paths.push_back(linear::Path::base);

  for (linear::Path path : paths) {
    const char* tag = path == linear::Path::w4a8 ? "w4a8" : "w4a4";
    const bool use_fused_sq = linear::swiglu_quant_supported(linear::Format::int4, path, k_grp);

    std::vector<DeviceBuf<__nv_bfloat16>> x_waves, res_waves, h_waves;
    x_waves.reserve(k_waves);
    res_waves.reserve(k_waves);
    h_waves.reserve(k_waves);
    for (int w = 0; w < k_waves; ++w) {
      x_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_hidden), 0.4));
      res_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_hidden), 0.25));
      h_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_hidden), 0.35));
    }

    DeviceBuf<__nv_bfloat16> x_work(sz(k_m, k_hidden));
    DeviceBuf<__nv_bfloat16> smooth_out(sz(k_m, k_hidden));
    DeviceBuf<__nv_bfloat16> mid_buf(sz(k_m, k_inter));
    DeviceBuf<__nv_bfloat16> h_work(sz(k_m, k_hidden));
    DeviceBuf<__nv_bfloat16> y_out(sz(k_m, k_hidden));
    DeviceBuf<std::uint8_t> coded1_mem(test_gpu::int4_coded_bytes(path, k_m, k_hidden, k_rank, k_grp));
    DeviceBuf<std::uint8_t> coded2_mem(test_gpu::int4_coded_bytes(path, k_m, k_inter, k_rank, k_grp));
    DeviceBuf<std::uint8_t> sq_scratch(
        std::max<std::size_t>(linear::int4::swiglu_quant_scratch_bytes(k_m, k_inter, k_grp, k_rank), 256));

    auto prep_wave = [&](int w) {
      gpu::copy_d2d(x_work.ptr, x_waves[w].ptr, x_work.bytes(), stream);
      gpu::copy_d2d(h_work.ptr, h_waves[w].ptr, h_work.bytes(), stream);
      smooth_out.poison_nan(stream);
      mid_buf.poison_nan(stream);
      coded1_mem.poison(0xFF, stream);
      coded2_mem.poison(0xFF, stream);
      sq_scratch.poison(0xFF, stream);
    };

    auto launch_chain = [&](int w) {
      const linear::Norm ncfg{nw_dev.ptr, 1e-6f, shift_dev.ptr, scale_dev.ptr, k_hidden, ranges_dev.ptr, 2,
                              linear::Residual{res_waves[w].ptr, res_gate_dev.ptr}};
      const linear::Coded c1 = linear::quantize_norm(linear::Format::int4, path, ncfg, x_work.ptr, 0, k_m, k_hidden,
                                                     coded1_mem.ptr, stream, &fc1.view, smooth_out.ptr);
      linear::Coded c2{};
      if (use_fused_sq) {
        c2 = path == linear::Path::w4a8
                 ? linear::w4a8::multiply_swiglu_quantize(c1, fc1.view, fc2.view, coded2_mem.ptr, sq_scratch.ptr,
                                                          stream)
                 : linear::int4::multiply_swiglu_quantize(c1, fc1.view, fc2.view, coded2_mem.ptr, sq_scratch.ptr,
                                                          stream);
      } else {
        linear::multiply_swiglu(linear::Format::int4, path, c1, fc1.view, mid_buf.ptr, stream);
        c2 = linear::quantize(linear::Format::int4, path, linear::Input::plain, mid_buf.ptr, k_m, k_inter,
                              coded2_mem.ptr, stream, &fc2.view);
      }
      const linear::Gate gate{h_work.ptr, mlp_gate_dev.ptr, k_hidden, ranges_dev.ptr, 2, 0};
      linear::multiply_gate(linear::Format::int4, path, c2, fc2.view, gate, stream);
      norm::rms_norm(h_work.ptr, out_nw_dev.ptr, k_m, k_hidden, 1e-6f, y_out.ptr, stream);
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard pdl_guard(force_pdl_off);
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w = 0; w < k_waves; ++w) {
        prep_wave(w);
        y_out.poison_nan(stream);
        launch_chain(w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w] = y_out.download(stream);
        require_all_finite_bf16(outs[w], tag);
      }
      return outs;
    };

    const auto off_waves = run_waves(true);
    const auto on_waves = run_waves(false);
    require_waves_bit_exact(off_waves, on_waves, tag);

    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch_chain(0); }, y_out, [&] { prep_wave(0); });
    std::printf("PASS pdl_graph %s norm+swiglu+gate (30 waves M=%d + CUDA graph)\n", tag, k_m);
  }
}

void test_attn_pdl_chain(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr int k_heads = 2;
  constexpr int k_rows = 128;
  const std::size_t qkv_elems = sz(k_heads, k_rows) * sz(attn::head_dim);

  std::vector<std::int32_t> order_h(sz(k_heads, k_rows));
  for (int h = 0; h < k_heads; ++h)
    for (int r = 0; r < k_rows; ++r) order_h[sz(h, k_rows) + sz(r)] = r;
  const DeviceBuf<std::int32_t> order_dev(order_h);

  std::vector<DeviceBuf<__nv_bfloat16>> q_bufs, k_bufs, v_bufs;
  q_bufs.reserve(k_waves);
  k_bufs.reserve(k_waves);
  v_bufs.reserve(k_waves);
  for (int w = 0; w < k_waves; ++w) {
    q_bufs.emplace_back(test_gpu::rand_bf16_g4(rng, qkv_elems, 0.7));
    k_bufs.emplace_back(test_gpu::rand_bf16_g4(rng, qkv_elems, 0.7));
    v_bufs.emplace_back(test_gpu::rand_bf16_g4(rng, qkv_elems, 0.6));
  }

  const attn::Device dev = gpu::device(facts);
  std::vector<attn::Path> paths = {attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);
  if (facts.has_fp4) paths.push_back(attn::Path::mma_fp4);

  for (attn::Path path : paths) {
    const char* tag = path == attn::Path::mma_fp4 ? "attn_mma_fp4"
                      : path == attn::Path::mma_fp8 ? "attn_mma_fp8"
                                                    : "attn_mma_int8";
    DeviceBuf<std::uint8_t> ws_dev(attn::dense_bytes(path, k_rows, k_heads));
    const attn::DenseOperands ops = attn::carve_dense(path, ws_dev.ptr, k_rows, k_heads);
    DeviceBuf<__nv_bfloat16> out_dev(qkv_elems);
    const attn::Shape shape = path == attn::Path::mma_fp4
                                  ? attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp4)
                                  : attn::pick_shape(path, dev);

    auto launch_wave = [&](int w) {
      const attn::Source src{.q = q_bufs[w].ptr,
                             .k = k_bufs[w].ptr,
                             .v = v_bufs[w].ptr,
                             .row_stride = attn::head_dim,
                             .head_stride = 1LL * k_rows * attn::head_dim,
                             .input = attn::Input::normed,
                             .queries = k_rows};
      if (path == attn::Path::mma_fp4) {
        attn::prepare_dense_fp4_120a(src, order_dev.ptr, k_rows, k_heads, ops, attn::Fp4PvMode::fp4, stream);
        attn::run_dense_fp4_120a(src, order_dev.ptr, k_rows, k_heads, ops, shape, attn::Fp4PvMode::fp4, out_dev.ptr,
                                 stream);
      } else {
        attn::prepare_dense(path, src, order_dev.ptr, k_rows, k_heads, ops, stream);
        attn::run_dense(path, src, order_dev.ptr, k_rows, k_heads, ops, shape, out_dev.ptr, stream);
      }
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard pdl_guard(force_pdl_off);
      perf::state().pdl.reset();
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w = 0; w < k_waves; ++w) {
        ws_dev.poison(0xFF, stream);
        out_dev.poison_nan(stream);
        launch_wave(w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w] = out_dev.download(stream);
        require_all_finite_bf16(outs[w], tag);
      }
      const std::size_t launches = perf::state().pdl.launches.load(std::memory_order_acquire);
      if (force_pdl_off) {
        require(launches == 0, std::string(tag) + ": expected 0 PDL launches when force_off=true");
      } else if (facts.cc >= 90) {
        require(launches > 0, std::string(tag) + ": expected PDL launches > 0 on sm >= 90");
      }
      return outs;
    };

    const auto off_waves = run_waves(true);
    const auto on_waves = run_waves(false);
    require_waves_bit_exact(off_waves, on_waves, tag);

    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch_wave(0); }, out_dev, [&] { ws_dev.poison(0xFF, stream); });
    std::printf("PASS pdl_graph %s (30 waves H=%d N=%d + CUDA graph)\n", tag, k_heads, k_rows);
  }
}

void test_nvfp4_pdl_chain(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  if (!facts.has_fp4) return;
  constexpr int k_hidden = 256;
  constexpr int k_inter = 256;
  constexpr int k_m = 17;

  DeviceBuf<std::uint8_t> w1_mem(linear::nvfp4::weight_bytes(2 * k_inter, k_hidden));
  DeviceBuf<std::uint8_t> w2_mem(linear::nvfp4::weight_bytes(k_hidden, k_inter));
  const linear::Weight w1 = linear::nvfp4::place_weight(w1_mem.ptr, 2 * k_inter, k_hidden, 16);
  const linear::Weight w2 = linear::nvfp4::place_weight(w2_mem.ptr, k_hidden, k_inter, 16);
  const DeviceBuf<float> w1_f32(test_gpu::rand_f32_g4(rng, sz(2 * k_inter, k_hidden), 0.1));
  const DeviceBuf<float> w2_f32(test_gpu::rand_f32_g4(rng, sz(k_hidden, k_inter), 0.1));
  linear::nvfp4::quantize_weight(w1_f32.ptr, w1, stream, true);
  linear::nvfp4::quantize_weight(w2_f32.ptr, w2, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const DeviceBuf<__nv_bfloat16> nw_dev(test_gpu::rand_bf16_g4(rng, sz(k_hidden), 0.1, 1.0));
  const DeviceBuf<float> shift_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> scale_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.1));
  const DeviceBuf<float> res_gate_dev(test_gpu::rand_f32_g4(rng, sz(2, k_hidden), 0.25));
  const DeviceBuf<norm::Range> ranges_dev(std::vector<norm::Range>{{0, k_m / 2, 0}, {k_m / 2, k_m, 1}});

  for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    const char* tag = path == linear::Path::w4a8 ? "nvfp4a8" : "nvfp4";
    std::vector<DeviceBuf<__nv_bfloat16>> x_waves, res_waves;
    x_waves.reserve(k_waves);
    res_waves.reserve(k_waves);
    for (int w = 0; w < k_waves; ++w) {
      x_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_hidden), 0.4));
      res_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_hidden), 0.25));
    }

    DeviceBuf<__nv_bfloat16> x_work(sz(k_m, k_hidden));
    DeviceBuf<__nv_bfloat16> mid_buf(sz(k_m, k_inter));
    DeviceBuf<__nv_bfloat16> y_out(sz(k_m, k_hidden));
    DeviceBuf<std::uint8_t> coded1_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, k_m, k_hidden, path));
    DeviceBuf<std::uint8_t> coded2_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, k_m, k_inter, path));

    auto prep_wave = [&](int w) {
      gpu::copy_d2d(x_work.ptr, x_waves[w].ptr, x_work.bytes(), stream);
      mid_buf.poison_nan(stream);
      coded1_mem.poison(0xFF, stream);
      coded2_mem.poison(0xFF, stream);
    };

    auto launch_chain = [&](int w) {
      const linear::Norm ncfg{nw_dev.ptr, 1e-6f, shift_dev.ptr, scale_dev.ptr, k_hidden, ranges_dev.ptr, 2,
                              linear::Residual{res_waves[w].ptr, res_gate_dev.ptr}};
      const linear::Coded c1 = linear::quantize_norm(linear::Format::nvfp4, path, ncfg, x_work.ptr, 0, k_m, k_hidden,
                                                     coded1_mem.ptr, stream, &w1, nullptr);
      linear::multiply_swiglu(linear::Format::nvfp4, path, c1, w1, mid_buf.ptr, stream);
      const linear::Coded c2 = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, mid_buf.ptr, k_m,
                                                k_inter, coded2_mem.ptr, stream, &w2);
      linear::multiply(linear::Format::nvfp4, path, c2, w2, y_out.ptr, stream);
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard pdl_guard(force_pdl_off);
      perf::state().pdl.reset();
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w = 0; w < k_waves; ++w) {
        prep_wave(w);
        y_out.poison_nan(stream);
        launch_chain(w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w] = y_out.download(stream);
        require_all_finite_bf16(outs[w], tag);
      }
      const std::size_t launches = perf::state().pdl.launches.load(std::memory_order_acquire);
      if (force_pdl_off) require(launches == 0, std::string(tag) + ": expected 0 PDL launches when force_off=true");
      else require(launches > 0, std::string(tag) + ": expected PDL launches > 0 on sm >= 120");
      return outs;
    };

    const auto off_waves = run_waves(true);
    const auto on_waves = run_waves(false);
    require_waves_bit_exact(off_waves, on_waves, tag);

    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch_chain(0); }, y_out, [&] { prep_wave(0); });
    std::printf("PASS pdl_graph %s norm+swiglu+gemm (30 waves M=%d + CUDA graph)\n", tag, k_m);
  }
}

}  // namespace

int main() {
  return test_gpu::run("kernels_pdl_graph", [] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create();
    Rng rng{0x9D16AA9FULL};

    test_int8_norm_swiglu_gate_chain(stream.get(), rng);
    test_int4_w4a8_chain(facts, stream.get(), rng);
    test_attn_pdl_chain(facts, stream.get(), rng);
    test_nvfp4_pdl_chain(facts, stream.get(), rng);
  });
}
