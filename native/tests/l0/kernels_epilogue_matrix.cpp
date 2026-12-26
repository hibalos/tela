#include "common/gpu_support.h"
#include "common/int8_oracle.h"
#include "common/nvfp4_oracle.h"
#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

enum class Epilogue : std::uint8_t { plain, swiglu, gelu_tanh, gate, swiglu_quant };

const char* epi_name(Epilogue e) noexcept {
  switch (e) {
    case Epilogue::plain: return "plain";
    case Epilogue::swiglu: return "swiglu";
    case Epilogue::gelu_tanh: return "gelu_tanh";
    case Epilogue::gate: return "gate";
    case Epilogue::swiglu_quant: return "swiglu_quant";
  }
  return "?";
}

struct FormatSpec {
  const char* label;
  linear::Format format;
  linear::Path path;
};

constexpr std::array<FormatSpec, 6> k_formats{{
    {"bf16/base", linear::Format::bf16, linear::Path::base},
    {"int8/base", linear::Format::int8, linear::Path::base},
    {"int4/w4a8", linear::Format::int4, linear::Path::w4a8},
    {"int4/base", linear::Format::int4, linear::Path::base},
    {"nvfp4/base", linear::Format::nvfp4, linear::Path::base},
    {"nvfp4/w4a8", linear::Format::nvfp4, linear::Path::w4a8},
}};

constexpr std::array<Epilogue, 5> k_epilogues{{
    Epilogue::plain,
    Epilogue::swiglu,
    Epilogue::gelu_tanh,
    Epilogue::gate,
    Epilogue::swiglu_quant,
}};

struct ShapeSpec {
  int m, n, k;
};

constexpr std::array<ShapeSpec, 5> k_shapes{{
    {1, 128, 256},
    {7, 256, 256},
    {17, 128, 512},
    {63, 256, 512},
    {129, 256, 256},
}};

bool expect_supported(const gpu::Facts& facts, const FormatSpec& fs, Epilogue epi, const ShapeSpec& sh) noexcept {
  if (!gpu::supported(fs.format, fs.path, facts)) return false;
  if (epi == Epilogue::gate) return fs.format != linear::Format::bf16;
  if (epi == Epilogue::swiglu) return fs.format != linear::Format::bf16 && (sh.n % 128) == 0;
  if (epi == Epilogue::swiglu_quant) {
    if (fs.format != linear::Format::int8 && fs.format != linear::Format::int4) return false;
    if ((sh.n % 256) != 0 || (sh.k % 256) != 0) return false;
    return linear::swiglu_quant_gate_for(fs.format, fs.path, 256, facts.cc, facts.smem) ==
           linear::SwiGLUQuantGate::ready;
  }
  return true;
}

double gelu_tanh_f64(double x) noexcept {
  constexpr double k_c = 0.79788456080286535588;
  return 0.5 * x * (1.0 + std::tanh(k_c * (x + 0.044715 * x * x * x)));
}

double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

std::vector<int> sample_rows(int m) {
  std::vector<int> rows;
  if (m <= 8) {
    for (int r = 0; r < m; ++r) rows.push_back(r);
    return rows;
  }
  const std::array<int, 8> cands{0, 1, 2, m / 3, m / 2, (2 * m) / 3, m - 2, m - 1};
  for (int r : cands)
    if (r >= 0 && r < m && (rows.empty() || rows.back() != r)) rows.push_back(r);
  return rows;
}

std::vector<__nv_bfloat16> gather_rows_bf16(const std::vector<__nv_bfloat16>& full, const std::vector<int>& rows,
                                            int cols) {
  for (const __nv_bfloat16& v : full)
    require(std::isfinite(__bfloat162float(v)), "non-finite GPU output value");
  std::vector<__nv_bfloat16> out;
  out.reserve(rows.size() * sz(cols));
  for (int r : rows) {
    const auto* src = full.data() + sz(r, cols);
    out.insert(out.end(), src, src + cols);
  }
  return out;
}

std::vector<double> matmul_rows_f64(const std::vector<double>& x, const std::vector<double>& w,
                                    const std::vector<int>& rows, int n, int k) {
  std::vector<double> out(rows.size() * sz(n), 0.0);
  for (std::size_t ri = 0; ri < rows.size(); ++ri) {
    const int r = rows[ri];
    for (int o = 0; o < n; ++o) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += x[sz(r, k) + sz(c)] * w[sz(o, k) + sz(c)];
      out[ri * sz(n) + sz(o)] = acc;
    }
  }
  return out;
}

std::vector<double> swiglu_dual_f64(const std::vector<double>& y2n, int m, int n) {
  std::vector<double> out(sz(m, n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      const double g = y2n[sz(r, 2 * n) + sz(c)];
      const double u = y2n[sz(r, 2 * n) + sz(n) + sz(c)];
      out[sz(r, n) + sz(c)] = silu_f64(g) * u;
    }
  }
  return out;
}

void run_cell(const FormatSpec& fs, Epilogue epi, const ShapeSpec& sh, Rng& rng) {
  const int m = sh.m, n = sh.n, k = sh.k;
  const int w_rows = (epi == Epilogue::swiglu || epi == Epilogue::swiglu_quant) ? 2 * n : n;
  const std::vector<int> check_rows = sample_rows(m);
  const int sm = static_cast<int>(check_rows.size());

  const auto x_bf16 = test_gpu::rand_bf16(rng, sz(m, k), 0.5);
  const DeviceBuf<__nv_bfloat16> d_x(x_bf16);
  std::vector<double> x_f64 = test_gpu::to_f64(x_bf16.data(), sz(m, k));
  if (epi == Epilogue::gelu_tanh) {
    for (double& v : x_f64) v = gelu_tanh_f64(v);
  }
  const linear::Input in_kind = (epi == Epilogue::gelu_tanh) ? linear::Input::gelu_tanh : linear::Input::plain;

  auto build_gate_ref = [&](const std::vector<double>& y_ref, std::vector<__nv_bfloat16>& h_init,
                            std::vector<float>& g_tbl) {
    h_init = test_gpu::rand_bf16(rng, sz(m, n), 0.25);
    g_tbl = test_gpu::rand_f32(rng, sz(n), 0.75);
    std::vector<double> out(sz(sm, n));
    for (int ri = 0; ri < sm; ++ri) {
      const int r = check_rows[std::size_t(ri)];
      for (int c = 0; c < n; ++c)
        out[sz(ri, n) + sz(c)] =
            test_gpu::scalar_f64(h_init[sz(r, n) + sz(c)]) + double(g_tbl[sz(c)]) * y_ref[sz(ri, n) + sz(c)];
    }
    return out;
  };

  double rel = 0.0;
  double bar = 0.0;

  if (fs.format == linear::Format::bf16) {
    const auto w_f32 = test_gpu::rand_f32(rng, sz(w_rows, k), 0.15);
    std::vector<__nv_bfloat16> w_bf16(sz(w_rows, k));
    for (std::size_t i = 0; i < w_bf16.size(); ++i) w_bf16[i] = __float2bfloat16_rn(w_f32[i]);
    const DeviceBuf<__nv_bfloat16> d_w(w_bf16);
    const linear::Weight w{.codes = d_w.ptr, .rows = w_rows, .cols = k};
    DeviceBuf<std::uint8_t> cmem(linear::coded_bytes(fs.format, in_kind, m, k, fs.path));
    const linear::Coded coded = linear::quantize(fs.format, fs.path, in_kind, d_x.ptr, m, k, cmem.ptr, 0);
    DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
    linear::multiply(fs.format, fs.path, coded, w, d_y.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto w_f64 = test_gpu::to_f64(w_bf16.data(), sz(w_rows, k));
    const auto ref = matmul_rows_f64(x_f64, w_f64, check_rows, n, k);
    rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), ref, true);
    bar = 2.0e-2;
  } else if (fs.format == linear::Format::int8) {
    const auto w_f32 = test_gpu::rand_f32(rng, sz(w_rows, k), 0.15);
    const test_gpu::Int8DeviceWeight dw(w_f32, w_rows, k);
    DeviceBuf<std::uint8_t> cmem(linear::coded_bytes(fs.format, in_kind, m, k, fs.path));
    const linear::Coded coded = linear::quantize(fs.format, fs.path, in_kind, d_x.ptr, m, k, cmem.ptr, 0);

    const auto w_codes = test_gpu::download_vec<std::int8_t>(dw.view.codes, sz(w_rows, k));
    const auto w_scale = test_gpu::download_vec<float>(dw.view.scale, sz(w_rows));
    std::vector<std::vector<double>> x_rows;
    x_rows.reserve(sz(sm));
    for (int r : check_rows)
      x_rows.emplace_back(x_f64.begin() + std::ptrdiff_t(sz(r, k)), x_f64.begin() + std::ptrdiff_t(sz(r + 1, k)));
    const auto prod = oracle::products(x_rows, w_codes.data(), w_scale.data(), w_rows, k, {});

    if (epi == Epilogue::gate) {
      std::vector<__nv_bfloat16> h_init;
      std::vector<float> g_tbl;
      const auto ref = build_gate_ref(prod.exact, h_init, g_tbl);
      DeviceBuf<__nv_bfloat16> d_h(h_init);
      const DeviceBuf<float> d_g(g_tbl);
      const std::vector<norm::Range> rngs{{0, m, 0}};
      const DeviceBuf<norm::Range> d_r(rngs);
      const linear::Gate g{.h = d_h.ptr, .table = d_g.ptr, .stride = n, .ranges = d_r.ptr, .count = 1, .begin = 0};
      linear::multiply_gate(fs.format, fs.path, coded, dw.view, g, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_h.download(), check_rows, n), ref, true);
      bar = 3.0e-2;
    } else if (epi == Epilogue::swiglu) {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply_swiglu(fs.format, fs.path, coded, dw.view, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), swiglu_dual_f64(prod.exact, sm, n), true);
      bar = 3.5e-2;
    } else if (epi == Epilogue::swiglu_quant) {
      DeviceBuf<std::uint8_t> fc2_mem(linear::int8::coded_bytes(linear::Input::plain, m, n));
      DeviceBuf<std::uint8_t> sq_ws(std::max<std::size_t>(linear::int8::swiglu_quant_scratch_bytes(m, n), 256));
      DeviceBuf<__nv_bfloat16> d_act(sz(m, n));
      const linear::Coded out_c =
          linear::int8::multiply_swiglu_quantize(coded, dw.view, fc2_mem.ptr, sq_ws.ptr, 0, nullptr, 0, d_act.ptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      require(out_c.codes != nullptr && out_c.scale != nullptr && out_c.rows == m && out_c.cols == n,
              "int8 swiglu_quant returned invalid Coded");
      rel = test_gpu::rel_l2(gather_rows_bf16(d_act.download(), check_rows, n), swiglu_dual_f64(prod.exact, sm, n), true);
      bar = 3.5e-2;
    } else {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply(fs.format, fs.path, coded, dw.view, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), prod.exact, true);
      bar = 3.0e-2;
    }
  } else if (fs.format == linear::Format::int4) {
    const Int4HostWeight hw = test_gpu::make_int4_weight(rng, w_rows, k, 32, 256, false);
    const Int4DeviceWeight dw(hw);
    const std::size_t cb = fs.path == linear::Path::w4a8
                               ? linear::w4a8::coded_bytes(in_kind, m, k, 32, 256)
                               : linear::int4::coded_bytes(in_kind, m, k, 32, 256);
    DeviceBuf<std::uint8_t> cmem(cb);
    const linear::Coded coded = linear::quantize(fs.format, fs.path, in_kind, d_x.ptr, m, k, cmem.ptr, 0, &dw.view);
    std::vector<__nv_bfloat16> act_bf16(sz(m, k));
    for (std::size_t i = 0; i < act_bf16.size(); ++i)
      act_bf16[i] = __float2bfloat16_rn(static_cast<float>(x_f64[i]));
    std::vector<double> prod(sz(sm, w_rows));
    for (int ri = 0; ri < sm; ++ri) {
      const int r = check_rows[std::size_t(ri)];
      const auto row_ref = test_gpu::oracle_row_int4(act_bf16.data() + sz(r, k), hw, fs.path);
      for (int c = 0; c < w_rows; ++c) prod[sz(ri, w_rows) + sz(c)] = row_ref[sz(c)];
    }

    if (epi == Epilogue::gate) {
      std::vector<__nv_bfloat16> h_init;
      std::vector<float> g_tbl;
      const auto ref = build_gate_ref(prod, h_init, g_tbl);
      DeviceBuf<__nv_bfloat16> d_h(h_init);
      const DeviceBuf<float> d_g(g_tbl);
      const std::vector<norm::Range> rngs{{0, m, 0}};
      const DeviceBuf<norm::Range> d_r(rngs);
      const linear::Gate g{.h = d_h.ptr, .table = d_g.ptr, .stride = n, .ranges = d_r.ptr, .count = 1, .begin = 0};
      linear::multiply_gate(fs.format, fs.path, coded, dw.view, g, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_h.download(), check_rows, n), ref, true);
      bar = 3.0e-2;
    } else if (epi == Epilogue::swiglu) {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply_swiglu(fs.format, fs.path, coded, dw.view, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), swiglu_dual_f64(prod, sm, n), true);
      bar = 3.5e-2;
    } else if (epi == Epilogue::swiglu_quant) {
      const Int4HostWeight hw2 = test_gpu::make_int4_weight(rng, k, n, 32, 256, false);
      const Int4DeviceWeight dw2(hw2);
      const std::size_t fc2_cb = fs.path == linear::Path::w4a8
                                     ? linear::w4a8::coded_bytes(linear::Input::plain, m, n, 32, 256)
                                     : linear::int4::coded_bytes(linear::Input::plain, m, n, 32, 256);
      DeviceBuf<std::uint8_t> fc2_mem(fc2_cb);
      DeviceBuf<std::uint8_t> sq_ws(
          std::max<std::size_t>(linear::int4::swiglu_quant_scratch_bytes(m, n, 256, 32), 256));
      DeviceBuf<__nv_bfloat16> d_act(sz(m, n));
      const linear::Coded out_c =
          fs.path == linear::Path::w4a8
              ? linear::w4a8::multiply_swiglu_quantize(coded, dw.view, dw2.view, fc2_mem.ptr, sq_ws.ptr, 0, nullptr, 0,
                                                       d_act.ptr)
              : linear::int4::multiply_swiglu_quantize(coded, dw.view, dw2.view, fc2_mem.ptr, sq_ws.ptr, 0, nullptr, 0,
                                                       d_act.ptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      require(out_c.codes != nullptr && out_c.rows == m && out_c.cols == n, "int4/w4a8 swiglu_quant returned invalid Coded");
      rel = test_gpu::rel_l2(gather_rows_bf16(d_act.download(), check_rows, n), swiglu_dual_f64(prod, sm, n), true);
      bar = 3.5e-2;
    } else {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply(fs.format, fs.path, coded, dw.view, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), prod, true);
      bar = 2.5e-2;
    }
  } else if (fs.format == linear::Format::nvfp4) {
    const auto w_f32 = test_gpu::rand_f32(rng, sz(w_rows, k), 0.15);
    DeviceBuf<std::uint8_t> wmem(linear::nvfp4::weight_bytes(w_rows, k, false));
    const linear::Weight w = linear::nvfp4::place_weight(wmem.ptr, w_rows, k, 0, false);
    const DeviceBuf<float> d_wf32(w_f32);
    linear::nvfp4::quantize_weight(d_wf32.ptr, w, 0, false);
    DeviceBuf<float> d_wdeq(sz(w_rows, k));
    linear::nvfp4::dequantize_weight(w, d_wdeq.ptr, 0);
    DeviceBuf<std::uint8_t> cmem(linear::nvfp4::coded_bytes(in_kind, m, k, fs.path, 0));
    const linear::Coded coded = linear::quantize(fs.format, fs.path, in_kind, d_x.ptr, m, k, cmem.ptr, 0, &w);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto w_deq = d_wdeq.download();
    std::vector<double> w_f64(w_deq.size());
    for (std::size_t i = 0; i < w_deq.size(); ++i) w_f64[i] = double(w_deq[i]);
    const auto prod = matmul_rows_f64(x_f64, w_f64, check_rows, w_rows, k);

    if (epi == Epilogue::gate) {
      std::vector<__nv_bfloat16> h_init;
      std::vector<float> g_tbl;
      const auto ref = build_gate_ref(prod, h_init, g_tbl);
      DeviceBuf<__nv_bfloat16> d_h(h_init);
      const DeviceBuf<float> d_g(g_tbl);
      const std::vector<norm::Range> rngs{{0, m, 0}};
      const DeviceBuf<norm::Range> d_r(rngs);
      const linear::Gate g{.h = d_h.ptr, .table = d_g.ptr, .stride = n, .ranges = d_r.ptr, .count = 1, .begin = 0};
      linear::multiply_gate(fs.format, fs.path, coded, w, g, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_h.download(), check_rows, n), ref, true);
      bar = 0.25;
    } else if (epi == Epilogue::swiglu) {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply_swiglu(fs.format, fs.path, coded, w, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), swiglu_dual_f64(prod, sm, n), true);
      bar = 0.30;
    } else {
      DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
      linear::multiply(fs.format, fs.path, coded, w, d_y.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      rel = test_gpu::rel_l2(gather_rows_bf16(d_y.download(), check_rows, n), prod, true);
      bar = 0.25;
    }
  }

  std::printf("  %-11s %-12s M=%-3d N=%-3d K=%-3d rel_l2=%.4e (bar=%.2e)\n", fs.label, epi_name(epi), m, n, k, rel,
              bar);
  require(std::isfinite(rel) && rel <= bar,
          std::string("epilogue matrix error for ") + fs.label + "/" + epi_name(epi) + " M=" + std::to_string(m));
}

}  // namespace

int main() {
  return test_gpu::run("kernels_epilogue_matrix", [] {
    const gpu::Facts facts = gpu::read(0);
    Rng rng(2026060);
    int ran = 0, unsupported = 0;

    for (const FormatSpec& fs : k_formats) {
      const bool fmt_ok = gpu::supported(fs.format, fs.path, facts);
      const bool expect_fmt =
          fs.format == linear::Format::nvfp4 ? facts.has_fp4
                                             : !(fs.format == linear::Format::int4 && fs.path == linear::Path::base && facts.cc >= 90);
      require(fmt_ok == expect_fmt, std::string("gpu::supported mismatch for ") + fs.label);

      for (const Epilogue epi : k_epilogues) {
        for (const ShapeSpec& sh : k_shapes) {
          const bool exp = expect_supported(facts, fs, epi, sh);
          if (!exp) {
            ++unsupported;
            std::printf("  %-11s %-12s M=%-3d N=%-3d K=%-3d [expected-unsupported cc=%d]\n", fs.label, epi_name(epi),
                        sh.m, sh.n, sh.k, facts.cc);
            continue;
          }
          run_cell(fs, epi, sh, rng);
          ++ran;
        }
      }
    }
    require(ran > 0, "kernels_epilogue_matrix must execute supported cells");
    std::printf("kernels_epilogue_matrix: PASS (ran=%d expected_unsupported=%d)\n", ran, unsupported);
  });
}
