#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/norm.h"
#include "models/qwen3vl/qwen3vl.h"
#include "common/nvfp4_oracle.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

const char* path_tag(linear::Path path) { return path == linear::Path::w4a8 ? "nvfp4a8" : "nvfp4"; }

struct Nvfp4Weight {
  DeviceBuf<std::uint8_t> mem;
  DeviceBuf<__nv_bfloat16> bias_dev;
  linear::Weight dev{};
  std::vector<std::uint8_t> qw, sw;
  float sw2 = 1.0f;
  std::vector<__nv_bfloat16> bias_h, lu_h, ld_h;
  int rank = 0;

  Nvfp4Weight(Rng& rng, int n, int k, int hadamard, float scale = 0.1f, bool has_bias = false, bool host_oracle = true,
              int rank_ = 0)
      : mem(linear::nvfp4::weight_bytes(n, k, false, rank_)),
        dev(linear::nvfp4::place_weight(mem.ptr, n, k, hadamard, false, rank_)),
        rank(rank_) {
    const auto w_f32 = test_gpu::rand_f32(rng, sz(n, k), scale);
    if (host_oracle) {
      qw.resize(sz(n, k / 2));
      sw.resize(sz(n, k / 16));
      linear::nvfp4::quantize_host(w_f32.data(), n, k, qw.data(), sw.data(), &sw2, hadamard == 16, true);
    }
    const DeviceBuf<float> w_f32_dev(w_f32);
    linear::nvfp4::quantize_weight(w_f32_dev.ptr, dev, 0, true);
    if (rank > 0) {
      lu_h = test_gpu::rand_bf16(rng, sz(n, rank), 0.15);
      ld_h = test_gpu::rand_bf16(rng, sz(rank, k), 0.15);
      test_gpu::upload_vec(const_cast<__nv_bfloat16*>(dev.lora_up), lu_h);
      test_gpu::upload_vec(const_cast<__nv_bfloat16*>(dev.lora_down), ld_h);
    }
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (has_bias) {
      bias_h = test_gpu::rand_bf16(rng, sz(n), 0.2);
      bias_dev = DeviceBuf<__nv_bfloat16>(bias_h);
      dev.bias = bias_dev.ptr;
    }
  }
};

std::vector<__nv_bfloat16> run_linear(linear::Path path, linear::Input input, const std::vector<__nv_bfloat16>& x_h,
                                      const linear::Weight& w, int m, int k) {
  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  DeviceBuf<__nv_bfloat16> y_dev(sz(m, w.rows));
  if (w.rank > 0) {
    DeviceBuf<std::uint8_t> cm(linear::nvfp4::coded_bytes(input, m, k, path, w.rank));
    const linear::Coded c = linear::nvfp4::quantize(input, x_dev.ptr, m, k, w, cm.ptr, 0, path);
    linear::nvfp4::multiply(c, w, y_dev.ptr, 0, path);
  } else {
    DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, input, m, k, path));
    const linear::Coded c = linear::quantize(linear::Format::nvfp4, path, input, x_dev.ptr, m, k, cm.ptr, 0, &w);
    linear::multiply(linear::Format::nvfp4, path, c, w, y_dev.ptr, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  return y_dev.download();
}

std::vector<double> gemm_ref(linear::Path path, const std::vector<float>& x_f32, const Nvfp4Weight& w, int m, int n,
                             int k, bool use_h16) {
  std::vector<double> y_ref(sz(m, n), 0.0);
  if (path == linear::Path::w4a8) {
    std::vector<std::uint8_t> qx(sz(m, k)), sx(sz(m, k / 32));
    linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), use_h16);
    linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), w.qw.data(), w.sw.data(), w.sw2, m, n, k, y_ref.data());
  } else {
    std::vector<std::uint8_t> qx(sz(m, k / 2)), sx(sz(m, k / 16));
    std::vector<float> sx2(sz(m));
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), sx2.data(), use_h16, true);
    linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), w.qw.data(), w.sw.data(), w.sw2, m, n, k, y_ref.data());
  }
  if (w.rank > 0) {
    const auto lu_f = test_gpu::to_f32(w.lu_h), ld_f = test_gpu::to_f32(w.ld_h);
    linear::nvfp4::add_low_rank_host(x_f32.data(), ld_f.data(), lu_f.data(), m, n, k, w.rank, y_ref.data());
  }
  if (!w.bias_h.empty())
    for (int mi = 0; mi < m; ++mi)
      for (int ni = 0; ni < n; ++ni) y_ref[sz(mi, n) + sz(ni)] += test_gpu::scalar_f64(w.bias_h[sz(ni)]);
  return y_ref;
}

void verify_coded_nvfp4(const linear::Coded& coded, const std::vector<float>& ref_f32, int rows, int cols, bool use_h16) {
  const std::size_t q_bytes = sz(rows, cols / 2), s_bytes = sz(rows, cols / 16);
  const auto qx_got = test_gpu::download_vec<std::uint8_t>(coded.codes, q_bytes);
  const auto sx_packed = test_gpu::download_vec<std::uint8_t>(
      coded.block_scale, sz(linear::nvfp4::scale_k64_count(cols), coded.scale_stride) * 4u);
  const auto sx2_got = test_gpu::download_vec<float>(coded.scale, sz(rows));

  std::vector<std::uint8_t> sx_got(s_bytes), qx_ref(q_bytes), sx_ref(s_bytes);
  linear::nvfp4::unpack_scales_host(sx_packed.data(), sx_got.data(), rows, cols);
  std::vector<float> sx2_ref(sz(rows)), deq_got(sz(rows, cols)), deq_ref(sz(rows, cols));
  linear::nvfp4::quantize_rows_host(ref_f32.data(), rows, cols, qx_ref.data(), sx_ref.data(), sx2_ref.data(), use_h16, true);
  for (int r = 0; r < rows; ++r) {
    linear::nvfp4::dequantize_host(qx_got.data() + sz(r, cols / 2), sx_got.data() + sz(r, cols / 16), sx2_got[sz(r)], 1,
                                   cols, deq_got.data() + sz(r, cols), use_h16);
    linear::nvfp4::dequantize_host(qx_ref.data() + sz(r, cols / 2), sx_ref.data() + sz(r, cols / 16), sx2_ref[sz(r)], 1,
                                   cols, deq_ref.data() + sz(r, cols), use_h16);
  }
  const double rel_q = test_gpu::rel_l2(deq_got, deq_ref, true);
  require(rel_q < 5.0e-3, "NVFP4 quantize_norm coded mismatch at cols=" + std::to_string(cols) + ": rel_q=" + std::to_string(rel_q));
}

void test_gemm_shapes() {
  struct Case {
    const char* name;
    int m, n, k;
    bool bias;
  };
  Rng rng{42};
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16})
      for (const Case& c : {Case{"tiny_k64", 1, 64, 64, false}, {"odd_m_n_k192", 17, 136, 192, true},
                            {"tile_boundary", 128, 128, 256, false}, {"non_mult_tile", 131, 264, 512, true},
                            {"dit_qkv_slice", 145, 512, 5376, false}}) {
        const Nvfp4Weight w(rng, c.n, c.k, hadamard, 0.1f, c.bias);
        const auto x_bf16 = test_gpu::rand_bf16(rng, sz(c.m, c.k));
        const double rel = test_gpu::rel_l2(run_linear(path, linear::Input::plain, x_bf16, w.dev, c.m, c.k),
                                            gemm_ref(path, test_gpu::to_f32(x_bf16), w, c.m, c.n, c.k, hadamard == 16), true);
        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " GEMM oracle mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));
      }
}

void test_fused_swiglu() {
  Rng rng{1337};
  const int m = 133, n_half = 272, n = n_half * 2, k = 512;
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16}) {
      Nvfp4Weight w(rng, n, k, hadamard, 0.1f, false, false);
      const DeviceBuf<__nv_bfloat16> x_dev(test_gpu::rand_bf16(rng, sz(m, k)));
      DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
      const linear::Coded coded = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.ptr, m, k, cm.ptr, 0, &w.dev);
      DeviceBuf<__nv_bfloat16> y_full(sz(m, n)), y_swi(sz(m, n_half));
      linear::multiply(linear::Format::nvfp4, path, coded, w.dev, y_full.ptr, 0);
      linear::multiply_swiglu(linear::Format::nvfp4, path, coded, w.dev, y_swi.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      const double rel_swi = test_gpu::rel_l2(y_swi.download(), test_gpu::swiglu_host(y_full.download().data(), m, n_half), true);
      std::printf("  [%-7s h=%-2d DualSwiGLU ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, m, n, k, rel_swi);
      require(rel_swi < 5.0e-3, std::string(path_tag(path)) + " DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));
      {
        const int br_rank = 32;
        const auto mid_h = test_gpu::rand_bf16(rng, sz(m, br_rank), 0.2);
        const auto up_h = test_gpu::rand_bf16(rng, sz(n, br_rank), 0.2);
        const DeviceBuf<__nv_bfloat16> mid_d(mid_h), up_d(up_h);
        const linear::SwiGLUBranch br{mid_d.ptr, up_d.ptr, br_rank};
        DeviceBuf<__nv_bfloat16> y_br(sz(m, n_half));
        linear::nvfp4::multiply_swiglu(coded, w.dev, y_br.ptr, 0, path, &br, 1);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto full_h = test_gpu::to_f32(y_full.download());
        const auto mid_f = test_gpu::to_f32(mid_h), up_f = test_gpu::to_f32(up_h);
        std::vector<__nv_bfloat16> full_br(sz(m, n));
        for (int r = 0; r < m; ++r) {
          for (int c = 0; c < n; ++c) {
            double acc = full_h[sz(r, n) + sz(c)];
            for (int rk = 0; rk < br_rank; ++rk) acc += double(mid_f[sz(r, br_rank) + rk]) * double(up_f[sz(c, br_rank) + rk]);
            full_br[sz(r, n) + sz(c)] = __float2bfloat16_rn(static_cast<float>(acc));
          }
        }
        const double rel_br = test_gpu::rel_l2(y_br.download(), test_gpu::swiglu_host(full_br.data(), m, n_half), true);
        std::printf("  [%-7s h=%-2d SwiGLU+Br  ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, m, n, k, rel_br);
        require(rel_br < 5.0e-3, std::string(path_tag(path)) + " DualSwiGLU+branch mismatch: rel_l2=" + std::to_string(rel_br));
      }
      if (hadamard == 0) {
        const DeviceBuf<__nv_bfloat16> dummy_bias(sz(n));
        w.dev.bias = dummy_bias.ptr;
        require(!error_of([&] { linear::multiply_swiglu(linear::Format::nvfp4, path, coded, w.dev, y_swi.ptr, 0); }).empty(),
                "DualSwiGLU must throw when w.bias != nullptr");
      }
    }
}

void test_multiply_gate() {
  Rng rng{2027};
  const int total_rows = 180, begin = 17, m = 133, n = 264, k = 512, stride = n + 8;
  const std::vector<norm::Range> ranges = {{0, 60, 0}, {60, 120, 1}, {120, total_rows, 2}};

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16})
      for (const bool has_bias : {false, true}) {
        const Nvfp4Weight w(rng, n, k, hadamard, 0.1f, has_bias);
        const auto x_bf16 = test_gpu::rand_bf16(rng, sz(m, k));
        const auto h_init = test_gpu::rand_bf16(rng, sz(total_rows, n), 0.5);
        const auto table_h = test_gpu::rand_f32(rng, sz(3, stride), 0.3, 0.4);
        const DeviceBuf<__nv_bfloat16> x_dev(x_bf16);
        DeviceBuf<__nv_bfloat16> h_dev(h_init);
        const DeviceBuf<float> table_dev(table_h);
        const DeviceBuf<norm::Range> ranges_dev(ranges);
        DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
        const linear::Coded coded = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.ptr, m, k, cm.ptr, 0, &w.dev);
        linear::multiply_gate(linear::Format::nvfp4, path, coded, w.dev,
                              {h_dev.ptr, table_dev.ptr, stride, ranges_dev.ptr, static_cast<int>(ranges.size()), begin}, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto h_got = h_dev.download();
        test_gpu::require_untouched_rows(h_got, h_init, total_rows, begin, m, n, "multiply_gate");
        const auto h_ref = test_gpu::gate_residual_host(
            h_init, gemm_ref(path, test_gpu::to_f32(x_bf16), w, m, n, k, hadamard == 16), table_h, stride, ranges, begin, m, n);
        const double rel = test_gpu::rel_l2(h_got.data() + sz(begin, n), h_ref.data(), h_ref.size(), true);
        std::printf("  [%-7s h=%-2d Gate b=%d ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, has_bias ? 1 : 0, m, n, k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " multiply_gate mismatch: rel_l2=" + std::to_string(rel));
      }
}

void test_quantize_norm() {
  Rng rng{31415};
  const int total_rows = 40, begin = 7, rows = 25, n_out = 128;
  const float eps = 1e-6f;
  const std::vector<norm::Range> ranges = {{0, 20, 0}, {20, total_rows, 1}};

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int cols : {3072, 5376, 14336}) {
      const int stride = cols + 16;
      for (const int hadamard : {0, 16})
        for (const bool has_residual : {false, true}) {
          const auto x_init = test_gpu::rand_bf16(rng, sz(total_rows, cols));
          const auto w_norm = test_gpu::rand_bf16(rng, sz(cols), 0.2, 0.8);
          const auto shift_h = test_gpu::rand_f32(rng, sz(2, stride), 0.1), scale_h = test_gpu::rand_f32(rng, sz(2, stride), 0.2);
          const auto y_res = has_residual ? test_gpu::rand_bf16(rng, sz(total_rows, cols), 0.5) : std::vector<__nv_bfloat16>{};
          const auto gate_h = has_residual ? test_gpu::rand_f32(rng, sz(2, stride), 0.2, 0.4) : std::vector<float>{};

          DeviceBuf<__nv_bfloat16> x_dev(x_init), w_norm_dev(w_norm), y_res_dev(y_res), y_dev(sz(rows, n_out));
          const DeviceBuf<float> shift_dev(shift_h), scale_dev(scale_h), gate_dev(gate_h);
          const DeviceBuf<norm::Range> ranges_dev(ranges);
          DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, rows, cols, path));
          const linear::Norm norm_cfg{
              w_norm_dev.ptr, eps, shift_dev.ptr, scale_dev.ptr, stride, ranges_dev.ptr, static_cast<int>(ranges.size()),
              has_residual ? std::optional<linear::Residual>(linear::Residual{y_res_dev.ptr, gate_dev.ptr}) : std::nullopt};
          const Nvfp4Weight w(rng, n_out, cols, hadamard, 0.05f);
          const linear::Coded coded = linear::quantize_norm(linear::Format::nvfp4, path, norm_cfg, x_dev.ptr, begin, rows, cols, cm.ptr, 0, &w.dev);
          linear::multiply(linear::Format::nvfp4, path, coded, w.dev, y_dev.ptr, 0);
          CUDA_CHECK(cudaDeviceSynchronize());

          const auto x_after = x_dev.download(), y_got = y_dev.download();
          test_gpu::require_untouched_rows(x_after, x_init, total_rows, begin, has_residual ? rows : 0, cols, "quantize_norm");
          std::vector<double> x_res_ref;
          const auto norm_ref = test_gpu::rmsnorm_adaln_host(
              x_init, begin, rows, cols, w_norm, eps, shift_h, scale_h, stride, ranges,
              has_residual ? &y_res : nullptr, has_residual ? &gate_h : nullptr, has_residual ? &x_res_ref : nullptr);
          if (has_residual) {
            const double rel_res = test_gpu::rel_l2(x_after.data() + sz(begin, cols), x_res_ref.data(), x_res_ref.size(), true);
            require(rel_res < 1.0e-4, "quantize_norm residual update mismatch: rel_l2=" + std::to_string(rel_res));
          }
          if (path == linear::Path::base) verify_coded_nvfp4(coded, norm_ref, rows, cols, hadamard == 16);
          const double rel_y = test_gpu::rel_l2(y_got, gemm_ref(path, norm_ref, w, rows, n_out, cols, hadamard == 16), true);
          std::printf("  [%-7s h=%-2d Norm r=%d ] rows=%-3d cols=%-5d rel_y=%.3e\n", path_tag(path), hadamard, has_residual ? 1 : 0, rows, cols, rel_y);
          require(rel_y < 5.0e-3, std::string(path_tag(path)) + " quantize_norm GEMM mismatch at cols=" +
                                      std::to_string(cols) + ": rel_y=" + std::to_string(rel_y));
        }
    }
}

void test_quantize_swiglu() {
  Rng rng{7777};
  const int m = 67, n = 128, k = 3072;
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16}) {
      const auto x_dual = test_gpu::rand_bf16(rng, sz(m, 2 * k));
      const Nvfp4Weight w(rng, n, k, hadamard, 0.05f);
      const auto swi_f64 = test_gpu::swiglu_host(x_dual.data(), m, k);
      std::vector<float> x_swi(swi_f64.size());
      for (std::size_t i = 0; i < swi_f64.size(); ++i) x_swi[i] = static_cast<float>(swi_f64[i]);
      const double rel = test_gpu::rel_l2(run_linear(path, linear::Input::swiglu, x_dual, w.dev, m, k),
                                          gemm_ref(path, x_swi, w, m, n, k, hadamard == 16), true);
      std::printf("  [%-7s h=%-2d Input::swiglu] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, m, n, k, rel);
      require(rel < 5.0e-3, std::string(path_tag(path)) + " quantize(Input::swiglu) mismatch: rel_l2=" + std::to_string(rel));
    }
}

void test_zero_roundtrip_and_guards() {
  Rng rng{9001};
  const int m = 35, n = 128, k = 256;
  {
    const DeviceBuf<float> w_f32_dev(std::vector<float>(sz(n, k), 0.0f));
    DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.ptr, n, k);
    linear::nvfp4::quantize_weight(w_f32_dev.ptr, w_dev, 0);
    for (const __nv_bfloat16 b : run_linear(linear::Path::base, linear::Input::plain, test_gpu::rand_bf16(rng, sz(m, k)), w_dev, m, k))
      require(std::isfinite(__bfloat162float(b)) && __bfloat162float(b) == 0.0f, "all-zero weight produced non-zero or NaN output");
  }

  const Nvfp4Weight w(rng, n, k, 0);
  DeviceBuf<std::uint8_t> sw_lin_dev(sz(n, k / 16));
  DeviceBuf<std::uint8_t> sw_pack_dev(sz(linear::nvfp4::scale_k64_count(k), linear::nvfp4::scale_row_stride(n)) * 4u);
  linear::nvfp4::unpack_weight_scales(w.dev.block_scale, sw_lin_dev.ptr, n, k, 0);
  linear::nvfp4::pack_weight_scales(sw_lin_dev.ptr, sw_pack_dev.ptr, n, k, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(sw_lin_dev.download() == w.sw, "unpack_weight_scales disagrees with quantize_host");

  std::vector<__nv_bfloat16> x_h(sz(m, k), __float2bfloat16_rn(0.0f));
  for (int r = 0; r < m; ++r)
    if (r != 0 && r != 17 && r != m - 1)
      for (int blk = 1; blk < k / 16; blk += 2)
        for (int j = 0; j < 16; ++j) x_h[sz(r, k) + sz(blk * 16 + j)] = __float2bfloat16_rn(static_cast<float>(rng.gaussian()));
  const DeviceBuf<__nv_bfloat16> x_dev(x_h);
  DeviceBuf<__nv_bfloat16> y_dev(sz(m, n));
  DeviceBuf<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
  const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.ptr, m, k, cm.ptr, 0, 0);
  linear::nvfp4::multiply(coded, w.dev, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto y_got = y_dev.download();
  for (const int zr : {0, 17, m - 1})
    for (int c = 0; c < n; ++c) {
      const float v = __bfloat162float(y_got[sz(zr, n) + sz(c)]);
      require(std::isfinite(v) && v == 0.0f, "all-zero activation row produced non-zero or NaN");
    }
  const double rel = test_gpu::rel_l2(y_got, gemm_ref(linear::Path::base, test_gpu::to_f32(x_h), w, m, n, k, false), true);
  std::printf("  [nvfp4 zero-blk/row   ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", m, n, k, rel);
  require(rel < 5.0e-3, "NVFP4 zero-block/zero-row mismatch: rel_l2=" + std::to_string(rel));

  {
    const int zrows = 8, zcols = 3072;
    DeviceBuf<__nv_bfloat16> zx_dev(std::vector<__nv_bfloat16>(sz(zrows, zcols), __float2bfloat16_rn(0.0f)));
    const DeviceBuf<__nv_bfloat16> zw_dev(std::vector<__nv_bfloat16>(sz(zcols), __float2bfloat16_rn(1.0f)));
    const DeviceBuf<float> zs_dev(std::vector<float>(sz(zcols), 0.0f)), zsc_dev(std::vector<float>(sz(zcols), 0.0f));
    const DeviceBuf<norm::Range> zr_dev(std::vector<norm::Range>{{0, zrows, 0}});
    DeviceBuf<std::uint8_t> zcm(linear::nvfp4::coded_bytes(linear::Input::plain, zrows, zcols));
    const linear::Coded zc = linear::nvfp4::quantize_norm({zw_dev.ptr, 1e-6f, zs_dev.ptr, zsc_dev.ptr, zcols, zr_dev.ptr, 1, std::nullopt},
                                                          zx_dev.ptr, 0, zrows, zcols, zcm.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (float s : test_gpu::download_vec<float>(zc.scale, sz(zrows)))
      require(std::isfinite(s) && s > 0.0f, "all-zero quantize_norm produced invalid scale");
  }

  require(!error_of([&] { linear::nvfp4::multiply(coded, w.dev, nullptr, 0); }).empty(), "null y must throw");
  require(!error_of([&] { linear::nvfp4::multiply_gate(coded, w.dev, linear::Gate{}, 0); }).empty(), "null gate pointers must throw");
  linear::Coded bad_x = coded, bad_h = coded;
  bad_x.rows = -1;
  bad_h.hadamard = 16;
  require(!error_of([&] { linear::nvfp4::multiply(bad_x, w.dev, y_dev.ptr, 0); }).empty(), "negative x.rows must throw");
  require(!error_of([&] { linear::nvfp4::multiply(bad_h, w.dev, y_dev.ptr, 0); }).empty(), "mismatched hadamard must throw");
  DeviceBuf<std::uint8_t> cm_a8(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, linear::Path::w4a8));
  const linear::Coded coded_a8 = linear::quantize(linear::Format::nvfp4, linear::Path::w4a8, linear::Input::plain, x_dev.ptr, m, k, cm_a8.ptr, 0, &w.dev);
  require(!error_of([&] { linear::multiply(linear::Format::nvfp4, linear::Path::base, coded_a8, w.dev, y_dev.ptr, 0); }).empty(),
          "passing MXFP8 coded to Path::base NVFP4 GEMM must throw");
}

void test_calibrated_smooth_gemm() {
  Rng rng{12345};
  const int m = 64, n = 256, k = 512;
  const float eps = 1e-6f;
  const std::size_t plain_bytes = linear::nvfp4::weight_bytes(n, k, false), smooth_bytes = linear::nvfp4::weight_bytes(n, k, true);
  require(smooth_bytes >= plain_bytes + sz(k) * sizeof(__nv_bfloat16), "weight_bytes(n, k, true) must reserve smooth_scale storage");

  DeviceBuf<std::uint8_t> w_cal_mem(smooth_bytes), w_rtn_mem(plain_bytes);
  const linear::Weight w_cal = linear::nvfp4::place_weight(w_cal_mem.ptr, n, k, 0, true);
  const linear::Weight w_rtn = linear::nvfp4::place_weight(w_rtn_mem.ptr, n, k, 0, false);
  require(w_cal.smooth_scale != nullptr && (reinterpret_cast<std::uintptr_t>(w_cal.smooth_scale) & 15u) == 0u,
          "place_weight(..., true) must set 16-byte-aligned smooth_scale");
  require(w_rtn.smooth_scale == nullptr, "place_weight(..., false) must leave smooth_scale null");

  const auto w_f32 = test_gpu::rand_f32(rng, sz(n, k), 0.05), shift_h = test_gpu::rand_f32(rng, sz(k), 0.05), scale_h = test_gpu::rand_f32(rng, sz(k), 0.1);
  const auto x_in = test_gpu::rand_bf16(rng, sz(m, k));
  std::vector<__nv_bfloat16> w_norm(sz(k));
  for (int c = 0; c < k; ++c) w_norm[sz(c)] = __float2bfloat16_rn((c % 32) == 0 ? 40.0f : 1.0f);

  const std::vector<norm::Range> ranges = {{0, m, 0}};
  const auto x_norm_f32 = test_gpu::rmsnorm_adaln_host(x_in, 0, m, k, w_norm, eps, shift_h, scale_h, k, ranges);
  const auto x_norm = test_gpu::to_bf16(x_norm_f32);
  const auto y_fp64 = test_gpu::gemm_ref_f64(x_norm_f32.data(), w_f32.data(), m, n, k);

  const DeviceBuf<float> w_f32_dev(w_f32), shift_dev(shift_h), scale_dev(scale_h);
  const DeviceBuf<__nv_bfloat16> x_rms_dev(test_gpu::channel_rms_bf16(x_norm_f32, m, k, 1e-5f)), w_norm_dev(w_norm);
  DeviceBuf<__nv_bfloat16> x_in_dev(x_in);
  const DeviceBuf<norm::Range> ranges_dev(ranges);
  linear::nvfp4::calibrate_weight(w_f32_dev.ptr, x_rms_dev.ptr, w_cal, 0);
  linear::nvfp4::quantize_weight(w_f32_dev.ptr, w_rtn, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto sm_got = test_gpu::download_vec<__nv_bfloat16>(w_cal.smooth_scale, sz(k));
  for (int c = 0; c < k; ++c)
    require(std::isfinite(__bfloat162float(sm_got[sz(c)])) && __bfloat162float(sm_got[sz(c)]) > 0.0f,
            "smooth_scale must be finite and positive at col " + std::to_string(c));

  const linear::Norm norm_cfg{w_norm_dev.ptr, eps, shift_dev.ptr, scale_dev.ptr, k, ranges_dev.ptr, 1, std::nullopt};
  auto run_norm = [&](linear::Path path) {
    DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
    DeviceBuf<__nv_bfloat16> y_dev(sz(m, n));
    const linear::Coded c = linear::quantize_norm(linear::Format::nvfp4, path, norm_cfg, x_in_dev.ptr, 0, m, k, cm.ptr, 0, &w_cal);
    linear::multiply(linear::Format::nvfp4, path, c, w_cal, y_dev.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return y_dev.download();
  };

  const auto y_cal = run_linear(linear::Path::base, linear::Input::plain, x_norm, w_cal, m, k);
  const auto y_norm = run_norm(linear::Path::base);
  const double rel_cal = test_gpu::rel_l2(y_cal, y_fp64, true);
  const double rel_norm = test_gpu::rel_l2(y_norm, y_fp64, true);
  const double rel_rtn = test_gpu::rel_l2(run_linear(linear::Path::base, linear::Input::plain, x_norm, w_rtn, m, k), y_fp64, true);
  const double rel_norm_vs_plain = test_gpu::rel_l2(y_norm, y_cal, true);

  std::printf("  [nvfp4 cal 40x-out   ] m=%-4d n=%-4d k=%-4d rtn=%.4f cal=%.4f norm=%.4f norm_vs_plain=%.3e\n",
              m, n, k, rel_rtn, rel_cal, rel_norm, rel_norm_vs_plain);
  require(rel_cal < 0.08, "calibrated NVFP4 GEMM rel_l2 too high: " + std::to_string(rel_cal));
  require(rel_norm < 0.08, "calibrated NVFP4 quantize_norm GEMM rel_l2 too high: " + std::to_string(rel_norm));
  require(rel_norm_vs_plain < 1.0e-2, "calibrated NVFP4 quantize_norm disagrees with plain quantize: " + std::to_string(rel_norm_vs_plain));
  require(rel_cal < rel_rtn && rel_norm < rel_rtn, "calibrated NVFP4 must strictly beat uncalibrated RTN on 40x outliers");

  const double rel_a8 = test_gpu::rel_l2(run_linear(linear::Path::w4a8, linear::Input::plain, x_norm, w_cal, m, k), y_fp64, true);
  const double rel_a8_norm = test_gpu::rel_l2(run_norm(linear::Path::w4a8), y_fp64, true);
  std::printf("  [nvfp4a8 cal 40x-out ] m=%-4d n=%-4d k=%-4d a4=%.4f a8=%.4f a8_norm=%.4f\n", m, n, k, rel_cal, rel_a8, rel_a8_norm);
  require(rel_a8 < 0.06 && rel_a8 < rel_rtn, "NVFP4A8 must beat RTN and stay <6% on 40x outliers: rel_a8=" + std::to_string(rel_a8));
  require(rel_a8_norm < 0.06 && rel_a8_norm < rel_rtn, "NVFP4A8 quantize_norm must beat RTN and stay <6%: rel_a8_norm=" + std::to_string(rel_a8_norm));
}

void test_svd_rank32_gemm() {
  Rng rng{202604};
  constexpr int r32 = linear::nvfp4::k_default_rank;
  struct Case {
    const char* name;
    int m, n, k;
    bool bias;
  };
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16})
      for (const Case& c : {Case{"odd_r32", 133, 264, 512, true}, {"h3_qkv_r32", 65, 256, 5376, false}}) {
        const Nvfp4Weight w(rng, c.n, c.k, hadamard, 0.08f, c.bias, true, r32);
        const auto x_bf16 = test_gpu::rand_bf16(rng, sz(c.m, c.k));
        const DeviceBuf<__nv_bfloat16> x_dev(x_bf16);
        DeviceBuf<__nv_bfloat16> y_dev(sz(c.m, c.n));
        DeviceBuf<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, c.m, c.k, path, r32));
        const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.ptr, c.m, c.k, w.dev, cm.ptr, 0, path);
        linear::nvfp4::multiply(coded, w.dev, y_dev.ptr, 0, path);
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto y_got = y_dev.download();
        const double rel = test_gpu::rel_l2(y_got, gemm_ref(path, test_gpu::to_f32(x_bf16), w, c.m, c.n, c.k, hadamard == 16), true);
        std::printf("  [%-7s r=32 h=%-2d %-10s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " r=32 GEMM mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));

        if (!c.bias && hadamard == 0) {
          DeviceBuf<__nv_bfloat16> y_swi(sz(c.m, c.n / 2));
          linear::nvfp4::multiply_swiglu(coded, w.dev, y_swi.ptr, 0, path);
          CUDA_CHECK(cudaDeviceSynchronize());
          const double rel_swi = test_gpu::rel_l2(y_swi.download(), test_gpu::swiglu_host(y_got.data(), c.m, c.n / 2), true);
          require(rel_swi < 5.0e-3, std::string(path_tag(path)) + " r=32 DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));
          linear::Coded bad_r = coded;
          bad_r.rank = 0;
          require(!error_of([&] { linear::nvfp4::multiply(bad_r, w.dev, y_dev.ptr, 0, path); }).empty(),
                  "rank-32 weight with rank-0 coded must throw");
        }
      }
}

void test_hsvd_calibration_r32() {
  Rng rng{54321};
  constexpr int r32 = linear::nvfp4::k_default_rank;
  const int m = 96, n = 256, k = 576;

  auto w_f32 = test_gpu::rand_f32(rng, sz(n, k), 0.04);
  for (int r = 0; r < 16; ++r) {
    const auto u = test_gpu::rand_f32(rng, sz(n), 0.35), v = test_gpu::rand_f32(rng, sz(k), 0.35);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < k; ++j) w_f32[sz(i, k) + sz(j)] += u[sz(i)] * v[sz(j)];
  }
  std::vector<__nv_bfloat16> x_bf16(sz(m, k));
  for (int mi = 0; mi < m; ++mi)
    for (int c = 0; c < k; ++c) {
      const double g = rng.gaussian(), u = rng.gaussian(), scale = (c < 8) ? 0.0 : ((c % 32 == 0) ? 35.0 : 1.0);
      x_bf16[sz(mi, k) + sz(c)] = __float2bfloat16_rn(static_cast<float>(scale * test_gpu::silu(g) * u));
    }
  const auto x_f32 = test_gpu::to_f32(x_bf16);
  const auto y_fp64 = test_gpu::gemm_ref_f64(x_f32.data(), w_f32.data(), m, n, k);
  const DeviceBuf<float> w_dev(w_f32);
  const DeviceBuf<__nv_bfloat16> x_rms_dev(test_gpu::channel_rms_bf16(x_f32, m, k));

  for (const int hadamard : {0, 16}) {
    DeviceBuf<std::uint8_t> m_v1(linear::nvfp4::weight_bytes(n, k, true, 0));
    DeviceBuf<std::uint8_t> m_v2a(linear::nvfp4::weight_bytes(n, k, true, r32)), m_v2b(linear::nvfp4::weight_bytes(n, k, true, r32));
    const linear::Weight w_v1 = linear::nvfp4::place_weight(m_v1.ptr, n, k, hadamard, true, 0);
    const linear::Weight w_v2a = linear::nvfp4::place_weight(m_v2a.ptr, n, k, hadamard, true, r32);
    const linear::Weight w_v2b = linear::nvfp4::place_weight(m_v2b.ptr, n, k, hadamard, true, r32);
    linear::nvfp4::calibrate_weight(w_dev.ptr, x_rms_dev.ptr, w_v1, 0);
    linear::nvfp4::calibrate_weight(w_dev.ptr, x_rms_dev.ptr, w_v2a, 0);
    linear::nvfp4::calibrate_weight(w_dev.ptr, x_rms_dev.ptr, w_v2b, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    require(m_v2a.download() == m_v2b.download(), "HSVD r=32 calibration must be bit-exact deterministic");

    for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
      const double rel_v1 = test_gpu::rel_l2(run_linear(path, linear::Input::plain, x_bf16, w_v1, m, k), y_fp64, true);
      const double rel_v2 = test_gpu::rel_l2(run_linear(path, linear::Input::plain, x_bf16, w_v2a, m, k), y_fp64, true);
      const double drop_pct = 100.0 * (1.0 - rel_v2 / rel_v1);
      std::printf("  [%-7s h=%-2d HSVD r=32] v1_rel=%.4f v2_rel=%.4f drop=%.1f%%\n", path_tag(path), hadamard, rel_v1, rel_v2, drop_pct);
      require(rel_v2 < rel_v1 * 0.70,
              std::string(path_tag(path)) + " HSVD r=32 must reduce rel_l2 by >=30% vs v1 (got " + std::to_string(drop_pct) + "%)");
    }
  }
}

void test_comfy_awq_native_gemm() {
  Rng rng{202607};
  constexpr int m = 37, n0 = 128, n1 = 128, n = n0 + n1, k = 512;
  const auto w0_f = test_gpu::rand_f32(rng, sz(n0, k), 0.12f);
  const auto w1_f = test_gpu::rand_f32(rng, sz(n1, k), 0.04f);
  std::vector<std::uint8_t> q0(sz(n0, k / 2)), s0(sz(n0, k / 16));
  std::vector<std::uint8_t> q1(sz(n1, k / 2)), s1(sz(n1, k / 16));
  float s2_0 = 1.0f, s2_1 = 1.0f;
  linear::nvfp4::quantize_host(w0_f.data(), n0, k, q0.data(), s0.data(), &s2_0, false, true);
  linear::nvfp4::quantize_host(w1_f.data(), n1, k, q1.data(), s1.data(), &s2_1, false, true);
  require(std::fabs(s2_0 - s2_1) > 0.25f * std::min(s2_0, s2_1), "test requires unequal weight_scale_2 across fused slices");

  std::vector<std::uint8_t> q0_comfy(q0.size()), q1_comfy(q1.size());
  text_encoder::detail::swap_fp4_nibbles(q0.data(), q0_comfy.data(), q0.size());
  text_encoder::detail::swap_fp4_nibbles(q1.data(), q1_comfy.data(), q1.size());

  auto swizzle_cutlass = [](const std::vector<std::uint8_t>& lin, int rows, int cols) {
    const int k_blk = cols / 16;
    const int row_tiles = (rows + 127) / 128;
    const int k_tiles = (k_blk + 3) / 4;
    std::vector<std::uint8_t> out(std::size_t(row_tiles) * k_tiles * 512, 0);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < k_blk; ++c) {
        const std::size_t dst = ((std::size_t(r / 128) * k_tiles + (c / 4)) * 32 + (r % 32)) * 16 +
                                std::size_t((r % 128) / 32) * 4 + (c % 4);
        out[dst] = lin[std::size_t(r) * k_blk + c];
      }
    return out;
  };
  const auto sw0 = swizzle_cutlass(s0, n0, k);
  const auto sw1 = swizzle_cutlass(s1, n1, k);

  std::vector<__nv_bfloat16> pre_scale(k);
  for (int c = 0; c < k; ++c) pre_scale[c] = __float2bfloat16_rn((c % 16 == 0) ? 2.5f : (0.5f + 0.01f * float(c % 31)));

  DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k, true, 0));
  const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, n, k, 0, true, 0);

  std::vector<std::uint8_t> q_packed(sz(n, k / 2));
  text_encoder::detail::swap_fp4_nibbles(q0_comfy.data(), q_packed.data(), q0_comfy.size());
  text_encoder::detail::swap_fp4_nibbles(q1_comfy.data(), q_packed.data() + q0_comfy.size(), q1_comfy.size());

  const float max_s2 = std::max(s2_0, s2_1);
  const std::size_t packed_u32 = sz(linear::nvfp4::scale_k64_count(k), linear::nvfp4::scale_row_stride(n));
  std::vector<std::uint32_t> s_packed(packed_u32, 0u);
  text_encoder::detail::repack_swizzled_nvfp4_scales(sw0.data(), s_packed.data(), n0, k, 0, n, s2_0 / max_s2);
  text_encoder::detail::repack_swizzled_nvfp4_scales(sw1.data(), s_packed.data(), n1, k, n0, n, s2_1 / max_s2);

  std::vector<__nv_bfloat16> smooth_h(k);
  text_encoder::detail::invert_pre_quant_scale(pre_scale.data(), smooth_h.data(), k);

  test_gpu::upload_vec(const_cast<void*>(w.codes), q_packed);
  test_gpu::upload_vec(const_cast<std::uint8_t*>(w.block_scale), s_packed);
  CUDA_CHECK(cudaMemcpy(const_cast<float*>(w.scale), &max_s2, sizeof(float), cudaMemcpyHostToDevice));
  test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.smooth_scale), smooth_h);

  std::vector<float> deq_ref(sz(n, k));
  linear::nvfp4::dequantize_host(q0.data(), s0.data(), s2_0, n0, k, deq_ref.data(), false);
  linear::nvfp4::dequantize_host(q1.data(), s1.data(), s2_1, n1, k, deq_ref.data() + sz(n0, k), false);

  const auto x_bf16 = test_gpu::rand_bf16(rng, sz(m, k), 0.5);
  std::vector<float> x_scaled(sz(m, k));
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < k; ++c)
      x_scaled[sz(r, k) + c] = __bfloat162float(x_bf16[sz(r, k) + c]) * __bfloat162float(pre_scale[c]);
  const auto y_fp64 = test_gpu::gemm_ref_f64(x_scaled.data(), deq_ref.data(), m, n, k);

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    const auto y_got = run_linear(path, linear::Input::plain, x_bf16, w, m, k);
    const auto p = test_gpu::compare_parity(y_got.data(), y_fp64.data(), y_fp64.size());
    // Activation quantization alone puts these inputs at 0.086 (FP4) and 0.033 (MXFP8) rel_l2 in host emulation.
    const double bar = (path == linear::Path::w4a8) ? 0.04 : 0.10;
    std::printf("  [comfy-awq %-7s] m=%-3d n=%-3d k=%-3d rel_l2=%.4f rms_ratio=%.4f\n", path_tag(path), m, n, k, p.rel_l2,
                p.rms_ratio);
    require(p.rel_l2 < bar && p.rms_ratio >= 0.95 && p.rms_ratio <= 1.05,
            std::string("Comfy AWQ native ") + path_tag(path) + " GEMM mismatch: rel_l2=" + std::to_string(p.rel_l2));
  }
}

void test_portable_nvfp4_quant_guards_and_gelu() {
  Rng rng{9090};
  const gpu::Facts facts = gpu::read(0);
  const bool native_fp4 = gpu::supported(linear::Format::nvfp4, facts);
  constexpr int rows = 17, cols = 512, n_out = 128, rank = linear::nvfp4::k_default_rank;
  constexpr double k_c = 0.7978845608028654;

  {
    const Nvfp4Weight w(rng, n_out, cols, 0, 0.1f, false, false, rank);
    const auto x_h = test_gpu::rand_bf16(rng, sz(rows, cols), 1.0);
    const auto wn_h = test_gpu::rand_bf16(rng, sz(cols), 0.2, 0.8);
    const auto sh_h = test_gpu::rand_f32(rng, sz(cols), 0.1);
    const auto sc_h = test_gpu::rand_f32(rng, sz(cols), 0.2);
    DeviceBuf<__nv_bfloat16> x_d(x_h), wn_d(wn_h);
    const DeviceBuf<float> sh_d(sh_h), sc_d(sc_h);
    const DeviceBuf<norm::Range> rng_d(std::vector<norm::Range>{{0, rows, 0}});
    DeviceBuf<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols, linear::Path::base, rank));
    const linear::Norm norm_cfg{wn_d.ptr, 1e-6f, sh_d.ptr, sc_d.ptr, cols, rng_d.ptr, 1, std::nullopt};
    if (!native_fp4) {
      const std::string err = error_of([&] {
        (void)linear::nvfp4::quantize_norm(norm_cfg, x_d.ptr, 0, rows, cols, w.dev, cm.ptr, nullptr, 0,
                                           linear::Path::base);
      });
      require(err.find("norm_out") != std::string::npos,
              "non-sm120 nvfp4::quantize_norm with rank=32 and norm_out=nullptr must throw, got: " + err);
      std::printf("  [PASS] non-sm120 nvfp4::quantize_norm null norm_out rejected cleanly\n");
    }
  }

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      const Nvfp4Weight w(rng, n_out, cols, hadamard, 0.1f, false, false, rank);
      const auto x_h = test_gpu::rand_bf16(rng, sz(rows, cols), 1.5);
      std::vector<__nv_bfloat16> x_gelu(x_h.size());
      std::vector<float> x_gelu_f32(x_h.size()), x_plain_f32(x_h.size());
      for (std::size_t i = 0; i < x_h.size(); ++i) {
        const double v = test_gpu::scalar_f64(x_h[i]);
        const double g = 0.5 * v * (1.0 + std::tanh(k_c * (v + 0.044715 * v * v * v)));
        x_plain_f32[i] = static_cast<float>(v);
        x_gelu_f32[i] = static_cast<float>(g);
        x_gelu[i] = __float2bfloat16_rn(x_gelu_f32[i]);
      }
      const DeviceBuf<__nv_bfloat16> x_d(x_h), x_gelu_d(x_gelu);
      DeviceBuf<std::uint8_t> cm_g(linear::nvfp4::coded_bytes(linear::Input::gelu_tanh, rows, cols, path, rank));
      DeviceBuf<std::uint8_t> cm_r(linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols, path, rank));
      const linear::Coded cg = linear::nvfp4::quantize(linear::Input::gelu_tanh, x_d.ptr, rows, cols, w.dev, cm_g.ptr, 0, path);
      const linear::Coded cr = linear::nvfp4::quantize(linear::Input::plain, x_gelu_d.ptr, rows, cols, w.dev, cm_r.ptr, 0, path);
      DeviceBuf<float> deq_g(sz(rows, cols)), deq_r(sz(rows, cols));
      text_encoder::detail::dequantize_nvfp4_coded_f32(cg, path, deq_g.ptr, 0);
      text_encoder::detail::dequantize_nvfp4_coded_f32(cr, path, deq_r.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      if (path == linear::Path::base) verify_coded_nvfp4(cg, x_gelu_f32, rows, cols, hadamard == 16);
      const auto deq_g_h = deq_g.download(), deq_r_h = deq_r.download();
      const double q_rel = test_gpu::rel_l2(deq_g_h, deq_r_h);
      const double plain_rel = test_gpu::rel_l2(deq_g_h, x_plain_f32);
      const auto lt_g = test_gpu::download_vec<__nv_bfloat16>(cg.lora_t, sz(rows, rank));
      const auto lt_r = test_gpu::download_vec<__nv_bfloat16>(cr.lora_t, sz(rows, rank));
      const double lt_rel = test_gpu::rel_l2(lt_g, lt_r);
      require(q_rel < 5.0e-2 && plain_rel > 0.4,
              std::string(path_tag(path)) + " gelu_tanh activation quantization mismatch: deq_rel=" +
                  std::to_string(q_rel) + " plain_rel=" + std::to_string(plain_rel));
      require(lt_rel < 5.0e-3, std::string(path_tag(path)) + " gelu_tanh lora_down received pre-GeLU input");
      std::printf("  [PASS] %-7s h=%-2d gelu_tanh r=%d -> deq_rel=%.3e lora_t_rel=%.3e\n",
                  path_tag(path), hadamard, rank, q_rel, lt_rel);
    }
  }
}

void test_slice_rows_tma_bounds() {
  Rng rng{27400};
  const int m = 133, n_full = 512, k = 512;
  struct SliceCase {
    int row_begin;
    int count;
  };
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8})
    for (const int hadamard : {0, 16}) {
      const Nvfp4Weight w(rng, n_full, k, hadamard, 0.1f, false, true, 0);
      const auto x_bf16 = test_gpu::rand_bf16(rng, sz(m, k));
      const auto y_full_ref = gemm_ref(path, test_gpu::to_f32(x_bf16), w, m, n_full, k, hadamard == 16);
      const DeviceBuf<__nv_bfloat16> x_dev(x_bf16);
      DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
      const linear::Coded coded =
          linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.ptr, m, k, cm.ptr, 0, &w.dev);

      for (const SliceCase& sc : {SliceCase{384, 128}, {128, 128}, {128, 384}}) {
        const linear::Weight w_slice = linear::slice_rows(w.dev, linear::Format::nvfp4, sc.row_begin, sc.count);
        DeviceBuf<__nv_bfloat16> y_dev(sz(m, sc.count));
        linear::multiply(linear::Format::nvfp4, path, coded, w_slice, y_dev.ptr, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> y_ref(sz(m, sc.count));
        for (int r = 0; r < m; ++r)
          for (int c = 0; c < sc.count; ++c)
            y_ref[sz(r, sc.count) + sz(c)] = y_full_ref[sz(r, n_full) + sz(sc.row_begin + c)];
        const double rel = test_gpu::rel_l2(y_dev.download(), y_ref, true);
        std::printf("  [%-7s h=%-2d slice %3d+%3d] m=%-3d k=%-3d rel_l2=%.3e\n", path_tag(path), hadamard,
                    sc.row_begin, sc.count, m, k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " slice_rows(" + std::to_string(sc.row_begin) + "," +
                                  std::to_string(sc.count) + ") mismatch: rel_l2=" + std::to_string(rel));
      }

      const linear::Weight w_swi = linear::slice_rows(w.dev, linear::Format::nvfp4, 256, 256);
      DeviceBuf<__nv_bfloat16> y_swi(sz(m, 128));
      linear::multiply_swiglu(linear::Format::nvfp4, path, coded, w_swi, y_swi.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> full_tail_bf16(sz(m, 256));
      for (int r = 0; r < m; ++r)
        for (int c = 0; c < 256; ++c)
          full_tail_bf16[sz(r, 256) + sz(c)] = __float2bfloat16_rn(static_cast<float>(y_full_ref[sz(r, n_full) + sz(256 + c)]));
      const double rel_swi = test_gpu::rel_l2(y_swi.download(), test_gpu::swiglu_host(full_tail_bf16.data(), m, 128), true);
      std::printf("  [%-7s h=%-2d slice SwiGLU ] m=%-3d k=%-3d rel_l2=%.3e\n", path_tag(path), hadamard, m, k, rel_swi);
      require(rel_swi < 5.0e-3, std::string(path_tag(path)) + " slice_rows DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));
    }
}

void run_bench() {
  constexpr int r32 = linear::nvfp4::k_default_rank;
  struct Shape {
    const char* name;
    int m, n, k;
    bool swiglu;
  };
  for (const Shape& s : {Shape{"qkv_proj", 6144, 21504, 5376, false}, {"out_proj", 6144, 5376, 7168, false},
                         {"mlp_fc1", 6144, 28672, 5376, true}, {"mlp_fc2", 6144, 5376, 14336, false}}) {
    const DeviceBuf<float> wf_dev(std::vector<float>(sz(s.n, s.k), 0.05f));
    DeviceBuf<__nv_bfloat16> x_dev(std::vector<__nv_bfloat16>(sz(s.m, s.k), __float2bfloat16_rn(0.5f)));
    const DeviceBuf<__nv_bfloat16> w_norm(std::vector<__nv_bfloat16>(sz(s.k), __float2bfloat16_rn(1.0f)));
    const DeviceBuf<float> shift_d(std::vector<float>(sz(s.k), 0.0f)), scale_d(std::vector<float>(sz(s.k), 0.0f));
    const DeviceBuf<norm::Range> ranges_d(std::vector<norm::Range>{{0, s.m, 0}});
    const linear::Norm norm_cfg{w_norm.ptr, 1e-6f, shift_d.ptr, scale_d.ptr, s.k, ranges_d.ptr, 1, std::nullopt};
    DeviceBuf<__nv_bfloat16> y_dev(sz(s.m, s.swiglu ? s.n / 2 : s.n));
    const DeviceBuf<__nv_bfloat16> sm_one(std::vector<__nv_bfloat16>(sz(s.k), __float2bfloat16_rn(1.0f)));

    for (const int rank : {0, r32}) {
      DeviceBuf<std::uint8_t> wm(linear::nvfp4::weight_bytes(s.n, s.k, true, rank));
      const linear::Weight w = linear::nvfp4::place_weight(wm.ptr, s.n, s.k, 0, true, rank);
      linear::nvfp4::quantize_weight(wf_dev.ptr, w, 0, false);
      CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.smooth_scale), sm_one.ptr, sm_one.bytes(), cudaMemcpyDeviceToDevice));
      if (rank > 0) {
        CUDA_CHECK(cudaMemset(const_cast<__nv_bfloat16*>(w.lora_up), 0, sz(s.n, rank) * 2u));
        CUDA_CHECK(cudaMemset(const_cast<__nv_bfloat16*>(w.lora_down), 0, sz(rank, s.k) * 2u));
      }
      DeviceBuf<__nv_bfloat16> norm_out(rank > 0 ? sz(s.m, s.k) : 0u);
      for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
        DeviceBuf<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, s.m, s.k, path, rank));
        const double q_ms = test_gpu::bench_ms([&] { linear::nvfp4::quantize(linear::Input::plain, x_dev.ptr, s.m, s.k, w, cm.ptr, 0, path); });
        const double qn_ms = test_gpu::bench_ms([&] {
          linear::nvfp4::quantize_norm(norm_cfg, x_dev.ptr, 0, s.m, s.k, w, cm.ptr, rank > 0 ? norm_out.ptr : nullptr, 0, path);
        });
        const linear::Coded c = linear::nvfp4::quantize(linear::Input::plain, x_dev.ptr, s.m, s.k, w, cm.ptr, 0, path);
        const double g_ms = test_gpu::bench_ms([&] {
          if (s.swiglu) linear::nvfp4::multiply_swiglu(c, w, y_dev.ptr, 0, path);
          else linear::nvfp4::multiply(c, w, y_dev.ptr, 0, path);
        });
        std::printf("  [bench %-7s r=%-2d %-8s] m=%-4d n=%-5d k=%-5d q=%.3fms qn=%.3fms gemm=%.3fms (%.1f TFLOP/s)\n",
                    path_tag(path), rank, s.name, s.m, s.n, s.k, q_ms, qn_ms, g_ms, (2.0 * static_cast<double>(s.m) * s.n * s.k) / (g_ms * 1e9));
      }
    }
  }
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_nvfp4", [&] {
    test_portable_nvfp4_quant_guards_and_gelu();
    const gpu::Facts facts = gpu::read(0);
    if (!gpu::supported(linear::Format::nvfp4, facts))
      throw check::Skip{"requires Blackwell sm_120/sm_121, got sm_" + std::to_string(facts.cc)};
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    test_gemm_shapes();
    test_fused_swiglu();
    test_multiply_gate();
    test_quantize_norm();
    test_quantize_swiglu();
    test_zero_roundtrip_and_guards();
    test_calibrated_smooth_gemm();
    test_svd_rank32_gemm();
    test_hsvd_calibration_r32();
    test_comfy_awq_native_gemm();
    test_slice_rows_tma_bounds();
    if (bench) run_bench();
  });
}
