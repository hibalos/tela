#include "common/test_support.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "common/gpu_support.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int8DeviceWeight;
using test_gpu::Rng;
using test_gpu::sz;
using bf16 = __nv_bfloat16;

constexpr float k_eps = 1e-5f;

struct ModTables {
  int stride = 0, count = 0;
  DeviceBuf<float> table;
  DeviceBuf<norm::Range> ranges;

  ModTables(Rng& rng, int rows, int cols, int tables = 12) : stride(6 * cols) {
    table = DeviceBuf<float>(test_gpu::rand_uniform_f32(rng, sz(tables, stride), 0.2));
    const auto range_host = test_gpu::rand_ranges(rng, rows, tables);
    count = static_cast<int>(range_host.size());
    ranges = DeviceBuf<norm::Range>(range_host);
  }
  const float* slot(int k, int cols) const { return table.ptr + k * cols; }
};

struct Case {
  int rows, cols, begin, count;
  bool has_residual;
};

void check_case(const Case& c, Rng& rng) {
  const auto h_host = test_gpu::rand_outlier_rows(rng, c.rows, c.cols, 1.0, c.rows / 2, false);
  const DeviceBuf<bf16> y(test_gpu::rand_outlier_rows(rng, c.rows, c.cols, 0.5, -1, false));
  const DeviceBuf<bf16> weight(test_gpu::rand_outlier_rows(rng, 1, c.cols, 0.3, -1, false));
  const ModTables mod(rng, c.rows, c.cols);
  DeviceBuf<bf16> h_fused(h_host), h_unfused(h_host), normed(sz(c.rows, c.cols));
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.count, c.cols);
  DeviceBuf<std::uint8_t> fused(bytes), unfused(bytes);
  const float *gate = mod.slot(2, c.cols), *shift = mod.slot(3, c.cols), *scale = mod.slot(4, c.cols);

  if (c.has_residual) norm::gate(h_unfused.ptr, y.ptr, gate, mod.stride, mod.ranges.ptr, mod.count, c.cols, 0);
  norm::modulate(h_unfused.ptr, weight.ptr, k_eps, shift, scale, mod.stride, mod.ranges.ptr, mod.count, c.cols, normed.ptr, 0);
  linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                   normed.ptr + sz(c.begin, c.cols), c.count, c.cols, unfused.ptr, 0);

  linear::Norm norm_cfg{.weight = weight.ptr, .eps = k_eps, .shift = shift, .scale = scale, .stride = mod.stride,
                        .ranges = mod.ranges.ptr, .count = mod.count};
  if (c.has_residual) norm_cfg.residual = linear::Residual{.y = y.ptr, .gate = gate};
  const linear::Coded coded = linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_cfg, h_fused.ptr,
                                                    c.begin, c.count, c.cols, fused.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(coded.codes == fused.ptr && coded.rows == c.count && coded.cols == c.cols,
          "quantize_norm returned a view of other memory");

  const std::string name = "rows " + std::to_string(c.rows) + " cols " + std::to_string(c.cols) + " [" +
                           std::to_string(c.begin) + ", +" + std::to_string(c.count) + ")" +
                           (c.has_residual ? " with residual" : "");
  const auto a = fused.download(), b = unfused.download();
  const std::size_t differing = test_gpu::count_diff_bytes(a.data(), b.data(), a.size());
  const auto hf = h_fused.download(), hu = h_unfused.download();
  const std::size_t first = sz(c.begin, c.cols), span = sz(c.count, c.cols);
  const bool is_h_equal = !c.has_residual
                              ? std::memcmp(hf.data(), h_host.data(), hf.size() * sizeof(bf16)) == 0
                              : std::memcmp(hf.data() + first, hu.data() + first, span * sizeof(bf16)) == 0;
  std::printf("  %-48s codes+scales differing bytes %zu of %zu, h %s\n", name.c_str(), differing, a.size(),
              is_h_equal ? "equal" : "DIFFERS");
  require(differing == 0, name + ": codes or scales differ from gate + modulate + quantize");
  require(is_h_equal, name + ": the updated rows differ from norm::gate's");
}

struct GateCase {
  int total_rows, n, k, begin, count;
};

void check_gate_case(const GateCase& c, Rng& rng) {
  const auto h_host = test_gpu::rand_outlier_rows(rng, c.total_rows, c.n, 1.0, c.total_rows / 2, false);
  const DeviceBuf<bf16> x_dev(test_gpu::rand_outlier_rows(rng, c.count, c.k, 0.5, -1, false));
  const Int8DeviceWeight w(test_gpu::rand_uniform_f32(rng, sz(c.n, c.k), 0.05), c.n, c.k);
  const ModTables mod(rng, c.total_rows, c.n);

  DeviceBuf<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.count, c.k));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                               x_dev.ptr, c.count, c.k, x_codes.ptr, 0);
  DeviceBuf<bf16> h_fused(h_host), h_unfused(h_host), y_full(sz(c.total_rows, c.n));
  const float* gate_table = mod.slot(5, c.n);

  linear::multiply(linear::Format::int8, linear::Path::base, coded, w.view, y_full.ptr + sz(c.begin, c.n), 0);
  norm::gate(h_unfused.ptr, y_full.ptr, gate_table, mod.stride, mod.ranges.ptr, mod.count, c.n, 0);
  linear::multiply_gate(linear::Format::int8, linear::Path::base, coded, w.view,
                        {.h = h_fused.ptr, .table = gate_table, .stride = mod.stride, .ranges = mod.ranges.ptr,
                         .count = mod.count, .begin = c.begin}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto hf = h_fused.download(), hu = h_unfused.download();
  const std::size_t first = sz(c.begin, c.n), last = first + sz(c.count, c.n);
  std::size_t diff_covered = 0, diff_outside = 0;
  for (std::size_t i = 0; i < hf.size(); ++i) {
    const bool inside = (i >= first && i < last);
    const bf16& want = inside ? hu[i] : h_host[i];
    if (std::memcmp(&hf[i], &want, sizeof(bf16)) != 0) (inside ? diff_covered : diff_outside)++;
  }
  const std::string name = "multiply_gate n=" + std::to_string(c.n) + " k=" + std::to_string(c.k) + " [" +
                           std::to_string(c.begin) + ", +" + std::to_string(c.count) + ")/" + std::to_string(c.total_rows);
  std::printf("  %-48s covered diff %zu, outside diff %zu\n", name.c_str(), diff_covered, diff_outside);
  require(diff_covered == 0, name + ": covered rows differ from multiply + norm::gate");
  require(diff_outside == 0, name + ": rows outside [begin, begin + count) were modified");
}

struct SwiGLUCase {
  int m, h, k;
  bool with_bias;
};

void check_swiglu_case(const SwiGLUCase& c, Rng& rng) {
  const DeviceBuf<bf16> x_dev(test_gpu::rand_outlier_rows(rng, c.m, c.k, 0.5, c.m / 2, false));
  const auto w_host = test_gpu::rand_uniform_f32(rng, sz(2 * c.h, c.k), 0.05);
  const auto bias_host = c.with_bias ? test_gpu::rand_outlier_rows(rng, 1, 2 * c.h, 0.2, -1, false) : std::vector<bf16>{};
  const Int8DeviceWeight w(w_host, 2 * c.h, c.k, bias_host);

  DeviceBuf<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.m, c.k));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                               x_dev.ptr, c.m, c.k, x_codes.ptr, 0);
  DeviceBuf<bf16> y_fused(sz(c.m, c.h));
  linear::multiply_swiglu(linear::Format::int8, linear::Path::base, coded, w.view, y_fused.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto w_bytes = w.mem.download(), x_bytes = x_codes.download();
  const auto* w_q = reinterpret_cast<const std::int8_t*>(w_bytes.data());
  const auto* w_s = reinterpret_cast<const float*>(w_bytes.data() + w.codes_bytes);
  const auto* x_q = reinterpret_cast<const std::int8_t*>(x_bytes.data());
  const auto* x_s = reinterpret_cast<const float*>(x_bytes.data() + (sz(c.m, c.k) + 255u) / 256u * 256u);
  const auto hf = y_fused.download();

  std::vector<int> check_rows;
  const int sample_n = std::min(c.m, 6);
  for (int i = 0; i < sample_n; ++i) check_rows.push_back(static_cast<int>(std::int64_t(i) * c.m / sample_n));
  if (c.m > 1 && check_rows.back() != c.m - 1) check_rows.push_back(c.m - 1);
  if (c.m > 2) check_rows.push_back(c.m / 2);

  std::vector<bf16> got_vals, want_vals;
  got_vals.reserve(check_rows.size() * sz(c.h));
  want_vals.reserve(check_rows.size() * sz(c.h));
  double max_mag = 0.0;
  for (int r : check_rows) {
    const std::int8_t* xr = x_q + sz(r, c.k);
    const double xs = static_cast<double>(x_s[r]);
    for (int col = 0; col < c.h; ++col) {
      const std::int8_t *wg = w_q + sz(col, c.k), *wu = w_q + sz(c.h + col, c.k);
      std::int64_t dg = 0, du = 0;
      for (int kk = 0; kk < c.k; ++kk) {
        dg += static_cast<std::int32_t>(xr[kk]) * static_cast<std::int32_t>(wg[kk]);
        du += static_cast<std::int32_t>(xr[kk]) * static_cast<std::int32_t>(wu[kk]);
      }
      const double g = static_cast<double>(dg) * xs * w_s[col] + (c.with_bias ? test_gpu::scalar_f64(bias_host[sz(col)]) : 0.0);
      const double u = static_cast<double>(du) * xs * w_s[c.h + col] + (c.with_bias ? test_gpu::scalar_f64(bias_host[sz(c.h + col)]) : 0.0);
      const bf16 want = __float2bfloat16_rn(static_cast<float>(test_gpu::silu(g) * u));
      want_vals.push_back(want);
      got_vals.push_back(hf[sz(r, c.h) + sz(col)]);
      max_mag = std::max(max_mag, std::fabs(test_gpu::scalar_f64(want)));
    }
  }
  const auto p = test_gpu::compare_parity(got_vals.data(), want_vals.data(), got_vals.size());
  const std::string name = "multiply_swiglu m=" + std::to_string(c.m) + " h=" + std::to_string(c.h) +
                           " k=" + std::to_string(c.k) + (c.with_bias ? " bias" : "");
  std::printf("  %-48s rel_l2 %.2e, max_abs %.2e\n", name.c_str(), p.rel_l2, p.max_abs);
  require(p.rel_l2 <= 1e-5 && p.max_abs <= std::max(1e-5, 1e-2 * max_mag),
          name + ": differs from FP64 exact SwiGLU oracle");
}

void check_out_gate_norm_case(int total_rows, int n, int k, int chunk, Rng& rng) {
  const auto h_host = test_gpu::rand_outlier_rows(rng, total_rows, n, 1.0, total_rows / 2, false);
  const DeviceBuf<bf16> attn_dev(test_gpu::rand_outlier_rows(rng, total_rows, k, 0.5, -1, false));
  const DeviceBuf<bf16> norm_w(test_gpu::rand_outlier_rows(rng, 1, n, 0.3, -1, false));
  const Int8DeviceWeight w(test_gpu::rand_uniform_f32(rng, sz(n, k), 0.05), n, k);
  const ModTables mod(rng, total_rows, n);

  DeviceBuf<std::uint8_t> attn_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, total_rows, k));
  const linear::Coded coded_attn = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                                    attn_dev.ptr, total_rows, k, attn_codes.ptr, 0);
  const float *gate_tbl = mod.slot(2, n), *shift_tbl = mod.slot(3, n), *scale_tbl = mod.slot(4, n);

  DeviceBuf<bf16> h_unfused(h_host), h_fused(h_host), y_dev(sz(total_rows, n));
  linear::multiply(linear::Format::int8, linear::Path::base, coded_attn, w.view, y_dev.ptr, 0);
  linear::multiply_gate(linear::Format::int8, linear::Path::base, coded_attn, w.view,
                        {.h = h_fused.ptr, .table = gate_tbl, .stride = mod.stride, .ranges = mod.ranges.ptr,
                         .count = mod.count, .begin = 0}, 0);
  const linear::Norm norm_res{.weight = norm_w.ptr, .eps = k_eps, .shift = shift_tbl, .scale = scale_tbl,
                              .stride = mod.stride, .ranges = mod.ranges.ptr, .count = mod.count,
                              .residual = linear::Residual{.y = y_dev.ptr, .gate = gate_tbl}};
  const linear::Norm norm_nores{.weight = norm_w.ptr, .eps = k_eps, .shift = shift_tbl, .scale = scale_tbl,
                                .stride = mod.stride, .ranges = mod.ranges.ptr, .count = mod.count, .residual = std::nullopt};

  const std::size_t max_bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, chunk, n);
  DeviceBuf<std::uint8_t> fc1_u(max_bytes), fc1_f(max_bytes);
  std::size_t diff_codes = 0;
  for (int beg = 0; beg < total_rows; beg += chunk) {
    const int m = std::min(chunk, total_rows - beg);
    const std::size_t cb = linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, n);
    linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_res, h_unfused.ptr, beg, m, n, fc1_u.ptr, 0);
    linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_nores, h_fused.ptr, beg, m, n, fc1_f.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto vu = fc1_u.download(cb), vf = fc1_f.download(cb);
    diff_codes += test_gpu::count_diff_bytes(vu.data(), vf.data(), cb);
  }
  const auto hu = h_unfused.download(), hf = h_fused.download();
  const bool h_eq = std::memcmp(hu.data(), hf.data(), hu.size() * sizeof(bf16)) == 0;
  const std::string name = "out_gate+norm2 rows=" + std::to_string(total_rows) + " chunk=" + std::to_string(chunk);
  std::printf("  %-48s codes+scales diff %zu, h %s\n", name.c_str(), diff_codes, h_eq ? "equal" : "DIFFERS");
  require(diff_codes == 0, name + ": fused out_gate + residual-free quantize_norm2 differs from unfused");
  require(h_eq, name + ": updated h differs from unfused");
}

void check_swiglu_quant_case(int m, int h, int k, bool with_bias, bool emit_act, Rng& rng) {
  const DeviceBuf<bf16> x_dev(test_gpu::rand_outlier_rows(rng, m, k, 0.5, m / 2, false));
  const Int8DeviceWeight fc1(test_gpu::rand_uniform_f32(rng, sz(2 * h, k), 0.05), 2 * h, k);
  const Int8DeviceWeight fc2(test_gpu::rand_uniform_f32(rng, sz(k, h), 0.05), k, h);
  const auto bias_host = test_gpu::rand_outlier_rows(rng, 1, 2 * h, 0.05, -1, false);
  const DeviceBuf<bf16> bias_dev(bias_host);
  linear::Weight fc1_w = fc1.view;
  if (with_bias) fc1_w.bias = bias_dev.ptr;

  DeviceBuf<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, k));
  const linear::Coded cx =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_dev.ptr, m, k, x_codes.ptr, 0);

  DeviceBuf<bf16> act_ref(sz(m, h)), act_got(emit_act ? sz(m, h) : 1);
  linear::multiply_swiglu(linear::Format::int8, linear::Path::base, cx, fc1_w, act_ref.ptr, 0);
  DeviceBuf<std::uint8_t> fc2_ref_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, h));
  const linear::Coded c_ref = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                               act_ref.ptr, m, h, fc2_ref_codes.ptr, 0);

  DeviceBuf<std::uint8_t> fc2_got_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, h));
  DeviceBuf<std::uint8_t> sq_ws(linear::int8::swiglu_quant_scratch_bytes(m, h));
  const linear::Coded c_got = linear::int8::multiply_swiglu_quantize(
      cx, fc1_w, fc2_got_codes.ptr, sq_ws.ptr, 0, nullptr, 0, emit_act ? act_got.ptr : nullptr);

  DeviceBuf<bf16> y_ref(sz(m, k)), y_got(sz(m, k));
  linear::multiply(linear::Format::int8, linear::Path::base, c_ref, fc2.view, y_ref.ptr, 0);
  linear::multiply(linear::Format::int8, linear::Path::base, c_got, fc2.view, y_got.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto yr = y_ref.download(), yg = y_got.download();
  const auto py = test_gpu::compare_parity(yg.data(), yr.data(), yr.size());
  const std::string name = "swiglu_quant m=" + std::to_string(m) + " h=" + std::to_string(h) + " k=" + std::to_string(k) +
                           (with_bias ? " bias" : "") + (emit_act ? " emit" : "");
  std::printf("  %-48s fc2 y rel_l2 %.2e, max_abs %.2e, rms_ratio %.4f\n", name.c_str(), py.rel_l2, py.max_abs, py.rms_ratio);
  require(py.rel_l2 <= 1.8e-2 && py.rms_ratio >= 0.99 && py.rms_ratio <= 1.01,
          name + ": fused swiglu_quant fc2 output diverged from unfused");
  if (emit_act) {
    const auto ar = act_ref.download(), ag = act_got.download();
    const auto pa = test_gpu::compare_parity(ag.data(), ar.data(), ar.size());
    require(pa.rel_l2 <= 1e-5, name + ": emitted act_out diverged from multiply_swiglu");
  }
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_norm", [&] {
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    Rng rng(20261127);
    if (fast) {
      for (const Case& c : {Case{1, 1024, 0, 1, false}, {128, 1024, 0, 128, true}, {200, 1024, 64, 37, false}})
        check_case(c, rng);
      for (const GateCase& gc : {GateCase{1, 1024, 512, 0, 1}, {128, 1024, 512, 32, 64}})
        check_gate_case(gc, rng);
      for (const SwiGLUCase& sc : {SwiGLUCase{1, 256, 256, false}, {32, 256, 256, true}})
        check_swiglu_case(sc, rng);
      check_out_gate_norm_case(128, 1024, 512, 64, rng);
      check_swiglu_quant_case(1, 256, 256, false, false, rng);
      check_swiglu_quant_case(32, 256, 256, true, true, rng);
      return;
    }
    for (const Case& c : {Case{1, 5376, 0, 1, false}, {300, 5376, 0, 300, false}, {300, 5376, 0, 300, true},
                          {4096, 5376, 0, 4096, true}, {9000, 5376, 4096, 4096, true}, {9000, 5376, 8192, 808, true},
                          {700, 1024, 0, 700, true}, {700, 1024, 100, 37, false}})
      check_case(c, rng);
    for (const GateCase& gc : {GateCase{1, 5376, 14336, 0, 1}, {300, 5376, 14336, 0, 300},
                               {4096, 5376, 14336, 0, 4096}, {9000, 5376, 14336, 4096, 4096}, {300, 5376, 7168, 0, 300}})
      check_gate_case(gc, rng);
    require(!check::error_of([] {
              linear::quantize_norm(linear::Format::bf16, linear::Path::base, {}, nullptr, 0, 1, 256, nullptr, 0);
            }).empty(),
            "bf16 quantize_norm must refuse");
    require(!check::error_of([] {
              linear::multiply_gate(linear::Format::bf16, linear::Path::base, {}, {}, {}, 0);
            }).empty(),
            "bf16 multiply_gate must refuse");
    for (const SwiGLUCase& sc : {SwiGLUCase{1, 512, 256, false}, {64, 512, 256, true}, {277, 14336, 5376, false},
                                 {277, 8192, 2048, true}, {4096, 8192, 2048, true}})
      check_swiglu_case(sc, rng);
    check_out_gate_norm_case(6500, 5376, 7168, 6144, rng);
    check_out_gate_norm_case(300, 5376, 7168, 256, rng);
    check_swiglu_quant_case(1, 512, 256, false, false, rng);
    check_swiglu_quant_case(277, 14336, 5376, false, true, rng);
    check_swiglu_quant_case(277, 8192, 2048, true, false, rng);
    require(!check::error_of([] {
              linear::multiply_swiglu(linear::Format::bf16, linear::Path::base, {}, {}, nullptr, 0);
            }).empty(),
            "bf16 multiply_swiglu must refuse");
    require(!check::error_of([] {
              linear::multiply_swiglu(linear::Format::int8, linear::Path::base, {.rows = 1, .cols = 256},
                                      {.rows = 128, .cols = 256}, nullptr, 0);
            }).empty(),
            "multiply_swiglu must refuse weight rows not a multiple of 256");
  });
}
