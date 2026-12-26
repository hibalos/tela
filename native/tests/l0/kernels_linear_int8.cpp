#include "common/test_support.h"
#include "core/check.h"
#include "common/int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Fnv1a64;
using test_gpu::Rng;
using test_gpu::sz;

struct Shape {
  const char* name;
  int n, k;
  bool is_swiglu;
};

constexpr Shape k_shapes[] = {{"qkv", 21504, 5376, false}, {"out", 5376, 7168, false},
                              {"fc1", 28672, 5376, false}, {"fc2", 5376, 14336, true}};
constexpr int k_row_counts[] = {1, 64, 4096};
constexpr double k_floor_margin = 1.02;
constexpr int k_checked_rows = 8;
constexpr std::uint64_t k_locked_hash = 0xd330409edd5e6473ull;

struct Weights {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
  DeviceBuf<std::int8_t> device_codes;
  DeviceBuf<float> device_scale;
  int rows, cols;

  Weights(Rng& rng, int rows_, int cols_) : codes(sz(rows_, cols_)), scale(sz(rows_)), rows(rows_), cols(cols_) {
    for (std::int8_t& c : codes) c = static_cast<std::int8_t>(std::lround(std::clamp(30.0 * test_gpu::gaussian4(rng), -127.0, 127.0)));
    for (float& s : scale) s = static_cast<float>((0.5 + rng.uniform()) * 1e-3);
    device_codes = DeviceBuf<std::int8_t>(codes);
    device_scale = DeviceBuf<float>(scale);
  }
  linear::Weight view(const __nv_bfloat16* bias = nullptr) const {
    return {.codes = device_codes.ptr, .scale = device_scale.ptr, .bias = bias, .rows = rows, .cols = cols};
  }
};

struct Errors {
  double ours, floor;
};

Errors score(const Weights& weights, const Shape& shape, int m, Rng& rng, const std::vector<__nv_bfloat16>& bias_host,
             const std::string& label) {
  const int cols_in = shape.is_swiglu ? 2 * shape.k : shape.k;
  const linear::Input input = shape.is_swiglu ? linear::Input::swiglu : linear::Input::plain;
  const auto x = test_gpu::rand_outlier_rows(rng, m, cols_in, 1.0, m > 1 ? 0 : -1, true);
  const DeviceBuf<__nv_bfloat16> device_x(x), device_bias(bias_host);
  DeviceBuf<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, shape.k));
  DeviceBuf<__nv_bfloat16> y(sz(m, shape.n));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.ptr, m, shape.k, memory.ptr, 0);
  linear::multiply(linear::Format::int8, linear::Path::base, coded, weights.view(bias_host.empty() ? nullptr : device_bias.ptr), y.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const int count = std::min(m, k_checked_rows);
  std::vector<std::vector<double>> rows;
  std::vector<double> got;
  for (int i = 0; i < count; ++i) {
    const int r = static_cast<int>(std::int64_t(i) * m / count);
    auto row = test_gpu::to_f64(x.data() + sz(r, cols_in), sz(cols_in));
    rows.push_back(shape.is_swiglu ? oracle::swiglu(row) : std::move(row));
    const auto out = test_gpu::download_vec<__nv_bfloat16>(y.ptr + sz(r, shape.n), sz(shape.n));
    for (const __nv_bfloat16& v : out) got.push_back(test_gpu::scalar_f64(v));
    if (m > 1 && r == 0 && bias_host.empty())
      require(std::all_of(out.begin(), out.end(), [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }),
              label + ": the all-zero row did not give zeros");
  }
  const auto reference = oracle::products(rows, weights.codes.data(), weights.scale.data(), shape.n, shape.k,
                                          test_gpu::to_f64(bias_host.data(), bias_host.size()));
  const Errors errors{check::rel_l2(got, reference.exact), check::rel_l2(reference.floor, reference.exact)};
  std::printf("  %-8s m=%-5d  ours %.4e  floor %.4e  ratio %.4f  (ours vs floor %.2e)\n", label.c_str(), m,
              errors.ours, errors.floor, errors.ours / errors.floor, check::rel_l2(got, reference.floor));
  return errors;
}

void test_bias(Rng& rng) {
  const Shape narrow{"bias", 1024, 5376, false};
  const Weights weights(rng, narrow.n, narrow.k);
  const Errors errors = score(weights, narrow, 100, rng, test_gpu::rand_bf16_g4(rng, sz(narrow.n), 5.0), "bias");
  require(errors.ours <= k_floor_margin * errors.floor, "bias: error above the INT8 floor");
}

void test_linear(Rng& rng) {
  for (const Shape& shape : k_shapes) {
    const Weights weights(rng, shape.n, shape.k);
    for (int m : k_row_counts) {
      const Errors errors = score(weights, shape, m, rng, {}, shape.name);
      require(errors.ours <= k_floor_margin * errors.floor,
              std::string(shape.name) + " m=" + std::to_string(m) + ": error above the INT8 floor");
    }
  }
}

struct Round {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
};

Round code_weights(const DeviceBuf<float>& w, std::optional<std::uint64_t> seed, int rows, int cols,
                   DeviceBuf<std::int8_t>& codes, DeviceBuf<float>& scale) {
  linear::quantize_weight(linear::Format::int8, w.ptr, seed, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return {codes.download(), scale.download()};
}

void test_weight_round_trip(Rng& rng) {
  for (int cols : {5376, 14336}) {
    const int rows = cols == 5376 ? 96 : 24;
    std::vector<float> w(sz(rows, cols));
    for (std::size_t i = 0; i < w.size(); ++i)
      w[i] = static_cast<float>(0.02 * test_gpu::gaussian4(rng) * ((i % sz(cols)) % 61u == 3u ? 8.0 : 1.0));
    const DeviceBuf<float> device_w(w);
    DeviceBuf<std::int8_t> codes(w.size());
    DeviceBuf<float> scale(sz(rows));
    const std::string tag = "cols=" + std::to_string(cols) + " ";

    const Round nearest = code_weights(device_w, std::nullopt, rows, cols, codes, scale);
    const Round seeded = code_weights(device_w, 77, rows, cols, codes, scale);
    require(code_weights(device_w, 77, rows, cols, codes, scale).codes == seeded.codes, tag + "the same seed gave different codes");
    require(code_weights(device_w, 78, rows, cols, codes, scale).codes != seeded.codes, tag + "another seed gave the same codes");

    for (const Round* round : {&nearest, &seeded}) {
      const bool is_seeded = round == &seeded;
      double largest = 0, sum = 0;
      for (int r = 0; r < rows; ++r) {
        const std::size_t off = sz(r, cols);
        const auto rotated = oracle::rotate(std::vector<double>(w.begin() + static_cast<std::ptrdiff_t>(off),
                                                                w.begin() + static_cast<std::ptrdiff_t>(off + sz(cols))));
        double peak = 0;
        for (double v : rotated) peak = std::max(peak, std::fabs(v));
        const double step = peak / 127.0;
        require(std::fabs(static_cast<double>(round->scale[sz(r)]) - step) <= 1e-6 * step,
                tag + "row scale is not largest rotated magnitude / 127");
        for (int c = 0; c < cols; ++c) {
          const double off_c = static_cast<double>(round->codes[off + sz(c)]) - rotated[sz(c)] / step;
          largest = std::max(largest, std::fabs(off_c));
          sum += off_c;
        }
      }
      const double count = static_cast<double>(rows) * static_cast<double>(cols);
      std::printf("  weights %s%s  largest code error %.4f step, mean %.2e step\n", tag.c_str(),
                  is_seeded ? "seeded " : "nearest", largest, sum / count);
      require(largest <= (is_seeded ? 1.0 : 0.5) + 2e-3, tag + "a code is farther than the rounding allows from the rotated weight");
      if (is_seeded) require(std::fabs(sum / count) <= 5.0 * 0.5 / std::sqrt(count), tag + "stochastic rounding is biased");
    }
    require(test_gpu::count_diffs(nearest.codes, seeded.codes) > w.size() / 10u,
            tag + "seeded codes barely differ from nearest: no noise was added");

    for (const Round* round : {&nearest, &seeded}) {
      codes.upload(round->codes);
      scale.upload(round->scale);
      DeviceBuf<float> back(w.size());
      linear::dequantize_weight(linear::Format::int8, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols}, back.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto got = back.download();
      for (int r = 0; r < rows; ++r) {
        const std::size_t off = sz(r, cols);
        std::vector<double> coded(sz(cols));
        for (int c = 0; c < cols; ++c) coded[sz(c)] = static_cast<double>(round->codes[off + sz(c)]) * round->scale[sz(r)];
        const auto want = oracle::rotate(coded);
        double widest = 0, error = 0;
        for (double v : want) widest = std::max(widest, std::fabs(v));
        for (int c = 0; c < cols; ++c) {
          const double g = static_cast<double>(got[off + sz(c)]), d = g - static_cast<double>(w[off + sz(c)]);
          require(std::fabs(g - want[sz(c)]) <= 1e-5 * widest, tag + "dequantize differs from the oracle's un-rotation");
          error += d * d;
        }
        require(std::sqrt(error / static_cast<double>(cols)) <= static_cast<double>(round->scale[sz(r)]),
                tag + "the round trip moved a row by more than one INT8 step (rms)");
      }
    }
  }
}

std::uint64_t lock_case() {
  Rng rng(20261127);
  Fnv1a64 hash;
  auto run = [&](linear::Input input, int m, int n, int k, std::optional<std::uint64_t> seed) {
    const std::size_t w_elems = sz(n, k);
    const DeviceBuf<float> device_w(test_gpu::rand_f32_g4(rng, w_elems, 0.02));
    DeviceBuf<std::int8_t> codes(w_elems);
    DeviceBuf<float> scale(sz(n)), back(w_elems);
    const linear::Weight w_view{.codes = codes.ptr, .scale = scale.ptr, .rows = n, .cols = k};
    linear::quantize_weight(linear::Format::int8, device_w.ptr, seed, w_view, 0);
    linear::dequantize_weight(linear::Format::int8, w_view, back.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    hash.add(codes.download());
    hash.add(scale.download());
    hash.add(back.download());

    const DeviceBuf<__nv_bfloat16> device_x(
        test_gpu::rand_outlier_rows(rng, m, input == linear::Input::swiglu ? 2 * k : k, 1.0, 0, true));
    DeviceBuf<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, k));
    DeviceBuf<__nv_bfloat16> y(sz(m, n));
    const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.ptr, m, k, memory.ptr, 0);
    linear::multiply(linear::Format::int8, linear::Path::base, coded, w_view, y.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    hash.add(test_gpu::download_vec<std::int8_t>(coded.codes, sz(m, k)));
    hash.add(test_gpu::download_vec<float>(coded.scale, sz(m)));
    hash.add(y.download());
  };
  run(linear::Input::plain, 100, 1000, 5376, std::nullopt);
  run(linear::Input::swiglu, 70, 512, 14336, 12345);
  return hash.value;
}

void test_direct_gemm_narrow(Rng& rng) {
  for (int n : {1024, 1792, 3584, 5376, 7168}) {
    const Shape shape{"narrow", n, 5376, false};
    const Weights weights(rng, shape.n, shape.k);
    const auto bias = test_gpu::rand_bf16_g4(rng, sz(shape.n), 0.5);
    const Errors e_nobias = score(weights, shape, 137, rng, {}, "narrow_" + std::to_string(n));
    require(e_nobias.ours <= k_floor_margin * e_nobias.floor, "narrow direct_gemm without bias above INT8 floor");
    const Errors e_bias = score(weights, shape, 137, rng, bias, "narrow_b_" + std::to_string(n));
    require(e_bias.ours <= k_floor_margin * e_bias.floor, "narrow direct_gemm with bias above INT8 floor");
  }
}

void test_quantize_norm_emit(Rng& rng) {
  struct NormCase {
    int rows, cols, begin, count;
    bool has_residual;
  };
  const NormCase cases[] = {
      {64, 1024, 0, 64, false},
      {300, 5376, 0, 300, false},
      {300, 5376, 37, 131, false},
      {300, 5376, 17, 129, true},
      {64, 7680, 0, 64, false},
  };
  constexpr float k_eps = 1e-5f;
  for (const NormCase& c : cases) {
    const int stride = 6 * c.cols;
    const auto h_host = test_gpu::rand_outlier_rows(rng, c.rows, c.cols, 1.0, c.rows / 2, false);
    const auto w_host = test_gpu::rand_outlier_rows(rng, 1, c.cols, 0.3, -1, false);
    const auto t_host = test_gpu::rand_uniform_f32(rng, sz(8, stride), 0.2);
    const DeviceBuf<__nv_bfloat16> y(test_gpu::rand_outlier_rows(rng, c.rows, c.cols, 0.5, -1, false));
    const DeviceBuf<__nv_bfloat16> weight(w_host);
    const DeviceBuf<float> table(t_host);
    const auto range_host = test_gpu::rand_ranges(rng, c.rows, 8);
    const DeviceBuf<norm::Range> ranges(range_host);
    const float *gate = table.ptr + 2 * c.cols, *shift = table.ptr + 3 * c.cols, *scale = table.ptr + 4 * c.cols;

    DeviceBuf<__nv_bfloat16> h_fused(h_host), h_unfused(h_host), normed_got(sz(c.count, c.cols));
    const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.count, c.cols);
    DeviceBuf<std::uint8_t> fused(bytes), unfused(bytes);

    const auto compare_coded = [&](const linear::Coded& ca, const linear::Coded& cb) {
      const auto a_codes = test_gpu::download_vec<std::int8_t>(ca.codes, sz(c.count, c.cols));
      const auto b_codes = test_gpu::download_vec<std::int8_t>(cb.codes, sz(c.count, c.cols));
      const auto a_scale = test_gpu::download_vec<float>(ca.scale, sz(c.count));
      const auto b_scale = test_gpu::download_vec<float>(cb.scale, sz(c.count));
      return test_gpu::count_diff_bytes(a_codes.data(), b_codes.data(), a_codes.size()) +
             test_gpu::count_diff_bytes(a_scale.data(), b_scale.data(), a_scale.size() * sizeof(float));
    };

    linear::Norm cfg{.weight = weight.ptr, .eps = k_eps, .shift = shift, .scale = scale, .stride = stride,
                     .ranges = ranges.ptr, .count = int(range_host.size())};
    if (c.has_residual) cfg.residual = linear::Residual{.y = y.ptr, .gate = gate};
    const linear::Coded c_fused =
        linear::int8::quantize_norm(cfg, h_fused.ptr, c.begin, c.count, c.cols, fused.ptr, 0, normed_got.ptr);

    if (c.cols <= 6144) {
      DeviceBuf<__nv_bfloat16> normed_ref(sz(c.rows, c.cols));
      if (c.has_residual) norm::gate(h_unfused.ptr, y.ptr, gate, stride, ranges.ptr, int(range_host.size()), c.cols, 0);
      norm::modulate(h_unfused.ptr, weight.ptr, k_eps, shift, scale, stride, ranges.ptr, int(range_host.size()), c.cols,
                     normed_ref.ptr, 0);
      const linear::Coded c_unfused =
          linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                           normed_ref.ptr + sz(c.begin, c.cols), c.count, c.cols, unfused.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const std::size_t code_diffs = compare_coded(c_fused, c_unfused);
      const auto nr = normed_ref.download(), ng = normed_got.download();
      const std::size_t norm_diffs =
          test_gpu::count_diff_bytes(ng.data(), nr.data() + sz(c.begin, c.cols), ng.size() * sizeof(__nv_bfloat16));
      std::printf("  quantize_norm_emit cols=%-4d [%d,+%d) res=%d  code_diffs=%zu norm_diffs=%zu\n", c.cols, c.begin,
                  c.count, int(c.has_residual), code_diffs, norm_diffs);
      require(code_diffs == 0, "quantize_norm(EmitNorm): coded bytes differ from unfused");
      require(norm_diffs == 0, "quantize_norm(EmitNorm): emitted norm_out differs from norm::modulate");
    } else {
      const linear::Coded c_unfused = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                                       normed_got.ptr, c.count, c.cols, unfused.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const std::size_t code_diffs = compare_coded(c_fused, c_unfused);
      const auto ng = normed_got.download();
      std::vector<double> ref(sz(c.count, c.cols)), got(sz(c.count, c.cols));
      for (int i = 0; i < c.count; ++i) {
        const int row = c.begin + i;
        int mod = 0;
        for (const norm::Range& rg : range_host)
          if (row >= rg.begin && row < rg.end) { mod = rg.mod; break; }
        double ss = 0.0;
        for (int j = 0; j < c.cols; ++j) {
          const double hv = __bfloat162float(h_host[sz(row, c.cols) + j]);
          ss += hv * hv;
        }
        const double inv = 1.0 / std::sqrt(ss / double(c.cols) + double(k_eps));
        for (int j = 0; j < c.cols; ++j) {
          const double hv = __bfloat162float(h_host[sz(row, c.cols) + j]);
          const double wv = __bfloat162float(w_host[j]);
          const double sh = t_host[sz(mod, stride) + 3 * c.cols + j];
          const double sc = t_host[sz(mod, stride) + 4 * c.cols + j];
          ref[sz(i, c.cols) + j] = hv * inv * wv * (1.0 + sc) + sh;
          got[sz(i, c.cols) + j] = __bfloat162float(ng[sz(i, c.cols) + j]);
        }
      }
      const double rel = check::rel_l2(got, ref);
      std::printf("  quantize_norm_emit cols=%-4d [%d,+%d) res=%d  code_diffs=%zu fp64_rel_l2=%.3e\n", c.cols, c.begin,
                  c.count, int(c.has_residual), code_diffs, rel);
      require(code_diffs == 0, "quantize_norm(EmitNorm, wide): coded bytes differ from quantize(norm_out)");
      require(rel < 4e-3, "quantize_norm(EmitNorm, wide): emitted norm_out diverges from FP64 oracle");
    }
  }
}

void test_swiglu_quant_branches(Rng& rng, bool fast) {
  if (linear::swiglu_quant_gate(linear::Format::int8, linear::Path::base) != linear::SwiGLUQuantGate::ready) return;
  struct BranchCase {
    int m, h, k;
    std::vector<int> ranks;
    bool with_bias;
    bool emit_act;
  };
  std::vector<BranchCase> cases = {
      {137, 512, 256, {8}, false, true},
      {137, 512, 256, {16, 32}, true, true},
      {137, 512, 256, {8, 16, 24}, false, false},
      {137, 512, 256, {8, 16, 32, 48}, true, true},
  };
  if (!fast) cases.push_back({277, 14336, 5376, {16, 64}, true, true});

  for (const BranchCase& tc : cases) {
    const int n_br = int(tc.ranks.size());
    const DeviceBuf<__nv_bfloat16> x_dev(test_gpu::rand_outlier_rows(rng, tc.m, tc.k, 0.5, tc.m / 2, false));
    const test_gpu::Int8DeviceWeight fc1(test_gpu::rand_uniform_f32(rng, sz(2 * tc.h, tc.k), 0.05), 2 * tc.h, tc.k);
    const test_gpu::Int8DeviceWeight fc2(test_gpu::rand_uniform_f32(rng, sz(tc.k, tc.h), 0.05), tc.k, tc.h);
    const auto bias_host = tc.with_bias ? test_gpu::rand_outlier_rows(rng, 1, 2 * tc.h, 0.05, -1, false)
                                        : std::vector<__nv_bfloat16>{};
    const DeviceBuf<__nv_bfloat16> bias_dev(bias_host);
    linear::Weight fc1_w = fc1.view;
    if (tc.with_bias) fc1_w.bias = bias_dev.ptr;

    std::vector<std::vector<__nv_bfloat16>> h_mids, h_ups;
    std::vector<DeviceBuf<__nv_bfloat16>> d_mids, d_ups;
    std::vector<linear::SwiGLUBranch> brs(static_cast<std::size_t>(n_br));
    for (int bi = 0; bi < n_br; ++bi) {
      const int r = tc.ranks[std::size_t(bi)];
      h_mids.push_back(test_gpu::rand_bf16(rng, sz(tc.m, r), 0.15));
      h_ups.push_back(test_gpu::rand_bf16(rng, sz(2 * tc.h, r), 0.15));
      d_mids.emplace_back(h_mids.back());
      d_ups.emplace_back(h_ups.back());
      brs[std::size_t(bi)] = {.mid = d_mids.back().ptr, .up = d_ups.back().ptr, .rank = r};
    }

    DeviceBuf<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, tc.m, tc.k));
    const linear::Coded cx = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                              x_dev.ptr, tc.m, tc.k, x_codes.ptr, 0);

    DeviceBuf<__nv_bfloat16> fc1_unfused(sz(tc.m, 2 * tc.h));
    linear::multiply(linear::Format::int8, linear::Path::base, cx, fc1_w, fc1_unfused.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto fc1_h = fc1_unfused.download();
    std::vector<__nv_bfloat16> act_ref(sz(tc.m, tc.h));
    for (int row = 0; row < tc.m; ++row) {
      for (int col = 0; col < tc.h; ++col) {
        double g = test_gpu::scalar_f64(fc1_h[sz(row, 2 * tc.h) + sz(col)]);
        double u = test_gpu::scalar_f64(fc1_h[sz(row, 2 * tc.h) + sz(tc.h + col)]);
        for (int bi = 0; bi < n_br; ++bi) {
          const int r = tc.ranks[std::size_t(bi)];
          const __nv_bfloat16* mp = h_mids[std::size_t(bi)].data() + sz(row, r);
          const __nv_bfloat16* ug = h_ups[std::size_t(bi)].data() + sz(col, r);
          const __nv_bfloat16* uu = h_ups[std::size_t(bi)].data() + sz(tc.h + col, r);
          for (int k = 0; k < r; ++k) {
            const double mv = test_gpu::scalar_f64(mp[k]);
            g += mv * test_gpu::scalar_f64(ug[k]);
            u += mv * test_gpu::scalar_f64(uu[k]);
          }
        }
        act_ref[sz(row, tc.h) + sz(col)] = __float2bfloat16_rn(static_cast<float>(test_gpu::silu(g) * u));
      }
    }

    const DeviceBuf<__nv_bfloat16> d_act_ref(act_ref);
    DeviceBuf<std::uint8_t> fc2_ref_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, tc.m, tc.h));
    const linear::Coded c_ref = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                                 d_act_ref.ptr, tc.m, tc.h, fc2_ref_codes.ptr, 0);

    DeviceBuf<__nv_bfloat16> act_got(tc.emit_act ? sz(tc.m, tc.h) : 1);
    DeviceBuf<std::uint8_t> fc2_got_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, tc.m, tc.h));
    DeviceBuf<std::uint8_t> sq_ws(linear::int8::swiglu_quant_scratch_bytes(tc.m, tc.h));
    const linear::Coded c_got = linear::int8::multiply_swiglu_quantize(
        cx, fc1_w, fc2_got_codes.ptr, sq_ws.ptr, 0, brs.data(), n_br, tc.emit_act ? act_got.ptr : nullptr);

    DeviceBuf<__nv_bfloat16> y_ref(sz(tc.m, tc.k)), y_got(sz(tc.m, tc.k));
    linear::multiply(linear::Format::int8, linear::Path::base, c_ref, fc2.view, y_ref.ptr, 0);
    linear::multiply(linear::Format::int8, linear::Path::base, c_got, fc2.view, y_got.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto yr = y_ref.download(), yg = y_got.download();
    const auto py = test_gpu::compare_parity(yg.data(), yr.data(), yr.size());
    double act_rel = 0.0;
    if (tc.emit_act) {
      const auto ag = act_got.download();
      act_rel = test_gpu::compare_parity(ag.data(), act_ref.data(), act_ref.size()).rel_l2;
    }
    std::printf("  swiglu_quant_br m=%-3d h=%-5d n_br=%d bias=%d emit=%d  act_rel=%.2e fc2_rel=%.2e rms=%.4f\n",
                tc.m, tc.h, n_br, int(tc.with_bias), int(tc.emit_act), act_rel, py.rel_l2, py.rms_ratio);
    require(py.rel_l2 <= 2.0e-2 && py.rms_ratio >= 0.99 && py.rms_ratio <= 1.01,
            "swiglu_quant+branch: fc2 output diverged from oracle");
    if (tc.emit_act) require(act_rel <= 5.0e-3, "swiglu_quant+branch: act_out diverged from oracle");
  }
}

void test_direct_gemm_swizzle_parity(Rng& rng, bool fast) {
  struct Nk {
    int n, k;
  };
  const std::vector<Nk> shapes = fast ? std::vector<Nk>{{1536, 1536}}
                                      : std::vector<Nk>{{1536, 1536}, {8960, 1536}, {1536, 8960}, {8960, 8960}};
  const std::vector<int> ms = fast ? std::vector<int>{1, 129, 8192, 8487}
                                   : std::vector<int>{1, 127, 128, 129, 4715, 8191, 8192, 8193, 8487, 9430};
  const int max_m = *std::max_element(ms.begin(), ms.end());

  int cases_checked = 0;
  for (const Nk& nk : shapes) {
    Weights weights(rng, nk.n, nk.k);
    for (int r = 0; r < nk.n; ++r) {
      const double exp_pow = -4.0 + 5.0 * (double(r % 17) / 16.0);
      weights.scale[sz(r)] = static_cast<float>(std::pow(10.0, exp_pow) * (0.5 + rng.uniform()) * 1e-1);
    }
    weights.device_scale.upload(weights.scale);

    const auto x_full = test_gpu::rand_outlier_rows(rng, max_m, nk.k, 1.0, 0, true);
    const auto bias_host = test_gpu::rand_bf16_g4(rng, sz(nk.n), 5.0);
    const DeviceBuf<__nv_bfloat16> x_dev(x_full);
    const DeviceBuf<__nv_bfloat16> bias_dev(bias_host);
    DeviceBuf<std::uint8_t> cm(linear::coded_bytes(linear::Format::int8, linear::Input::plain, max_m, nk.k));
    DeviceBuf<__nv_bfloat16> y4(sz(max_m, nk.n));
    DeviceBuf<__nv_bfloat16> y8(sz(max_m, nk.n));

    for (int m : ms) {
      const linear::Coded coded = linear::int8::quantize(linear::Input::plain, x_dev.ptr, m, nk.k, cm.ptr, 0);
      for (bool use_bias : {false, true}) {
        const linear::Weight wv = weights.view(use_bias ? bias_dev.ptr : nullptr);
        linear::int8::multiply(coded, wv, y4.ptr, 0, linear::int8::Swizzle::s4);
        linear::int8::multiply(coded, wv, y8.ptr, 0, linear::int8::Swizzle::s8);
        CUDA_CHECK(cudaDeviceSynchronize());

        const std::size_t elems = sz(m, nk.n);
        const auto h4 = test_gpu::download_vec<__nv_bfloat16>(y4.ptr, elems);
        const auto h8 = test_gpu::download_vec<__nv_bfloat16>(y8.ptr, elems);
        double max_abs = 0.0;
        std::size_t diffs = 0;
        for (std::size_t i = 0; i < elems; ++i) {
          std::uint16_t b4 = 0, b8 = 0;
          std::memcpy(&b4, &h4[i], sizeof(b4));
          std::memcpy(&b8, &h8[i], sizeof(b8));
          if (b4 != b8) {
            ++diffs;
            max_abs = std::max(max_abs, std::fabs(double(__bfloat162float(h4[i])) - double(__bfloat162float(h8[i]))));
          }
        }
        require(diffs == 0 && max_abs == 0.0,
                "Swizzle<4> vs Swizzle<8> mismatch for M=" + std::to_string(m) + " N=" + std::to_string(nk.n) +
                    " K=" + std::to_string(nk.k) + " bias=" + std::to_string(int(use_bias)) +
                    " diffs=" + std::to_string(diffs) + " max_abs=" + std::to_string(max_abs));

        const int sample_n = std::min(m, 4);
        std::vector<std::vector<double>> rows;
        std::vector<double> got;
        for (int i = 0; i < sample_n; ++i) {
          const int r = static_cast<int>(std::int64_t(i) * m / sample_n);
          rows.push_back(test_gpu::to_f64(x_full.data() + sz(r, nk.k), sz(nk.k)));
          for (int c = 0; c < nk.n; ++c) got.push_back(test_gpu::scalar_f64(h4[sz(r, nk.n) + sz(c)]));
        }
        const auto ref = oracle::products(rows, weights.codes.data(), weights.scale.data(), nk.n, nk.k,
                                          use_bias ? test_gpu::to_f64(bias_host.data(), bias_host.size())
                                                   : std::vector<double>{});
        const double ours = check::rel_l2(got, ref.exact);
        const double floor = check::rel_l2(ref.floor, ref.exact);
        require(ours <= k_floor_margin * std::max(floor, 1e-6),
                "Swizzle<4> oracle drift for M=" + std::to_string(m) + " N=" + std::to_string(nk.n) +
                    " K=" + std::to_string(nk.k) + " ours=" + std::to_string(ours) +
                    " floor=" + std::to_string(floor));
        ++cases_checked;
      }
    }
  }
  std::printf("  swizzle_parity: %d cases exact (Swizzle<4> == Swizzle<8>, max_abs=0.0)\n", cases_checked);
}

void test_fast_shapes(Rng& rng) {
  const Shape fast_shapes[] = {
      {"fast_plain", 256, 512, false},
      {"fast_swiglu", 256, 512, true},
      {"fast_m1_plain", 384, 768, false},
      {"fast_m1_swiglu", 384, 768, true},
  };
  for (const Shape& shape : fast_shapes) {
    const Weights weights(rng, shape.n, shape.k);
    const int m = (shape.n == 256) ? 33 : 1;
    const auto bias = (shape.n == 256 && !shape.is_swiglu) ? test_gpu::rand_bf16_g4(rng, sz(shape.n), 5.0)
                                                           : std::vector<__nv_bfloat16>{};
    const Errors errors = score(weights, shape, m, rng, bias, shape.name);
    require(errors.ours <= k_floor_margin * errors.floor,
            std::string(shape.name) + ": fast error above the INT8 floor");
  }

  constexpr int rows = 32, cols = 512;
  const auto w = test_gpu::rand_f32_g4(rng, sz(rows, cols), 0.02);
  const DeviceBuf<float> device_w(w);
  DeviceBuf<std::int8_t> codes(w.size());
  DeviceBuf<float> scale(sz(rows)), back(w.size());
  const Round nearest = code_weights(device_w, std::nullopt, rows, cols, codes, scale);
  const Round seeded = code_weights(device_w, 77, rows, cols, codes, scale);
  require(nearest.codes != seeded.codes, "fast seeded codes must differ from nearest");
  codes.upload(nearest.codes);
  scale.upload(nearest.scale);
  linear::dequantize_weight(linear::Format::int8, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols},
                            back.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = back.download();
  const auto p = test_gpu::compare_parity(got.data(), w.data(), w.size(), true);
  require(p.rel_l2 < 5e-2 && p.rms_ratio >= 0.95 && p.rms_ratio <= 1.05,
          "fast int8 weight round-trip drifted vs input");
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_linear_int8", [fast] {
    Rng rng(20261127);
    if (fast) {
      test_fast_shapes(rng);
      test_quantize_norm_emit(rng);
      test_swiglu_quant_branches(rng, true);
      test_direct_gemm_swizzle_parity(rng, true);
      return;
    }
    test_weight_round_trip(rng);
    test_bias(rng);
    test_direct_gemm_narrow(rng);
    test_direct_gemm_swizzle_parity(rng, false);
    test_quantize_norm_emit(rng);
    test_swiglu_quant_branches(rng, false);
    const std::uint64_t hash = lock_case();
    std::printf("  bit-lock %016llx\n", static_cast<unsigned long long>(hash));
    require(hash == k_locked_hash, "bit-lock: this build's outputs differ from the locked ones");
    test_linear(rng);
  });
}
