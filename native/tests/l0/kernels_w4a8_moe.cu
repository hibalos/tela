#include "common/test_support.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/w4a8_signmag.h"
#include "kernels/moe/moe.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

float gelu_exact_cpu(float x) {
  constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + std::erff(x * k_inv_sqrt2));
}

std::int8_t decode_planar_w4a8(const std::uint8_t* packed_row, const std::uint8_t* gs_row, int k) {
  const int byte_idx = (k / 128) * 64 + (k % 64);
  const int shift = ((k % 128) / 64) * 4;
  const int nib = (packed_row[byte_idx] >> shift) & 0x0F;
  const int mag = (nib & 7) * static_cast<int>(gs_row[k / 16]);
  return static_cast<std::int8_t>((nib & 8) ? -mag : mag);
}

void quantize_row_cpu(const __nv_bfloat16* x_row, const float* inv_smooth, int cols, int padded_cols,
                      std::vector<std::int8_t>& q_row, float& row_scale) {
  q_row.assign(static_cast<std::size_t>(padded_cols), 0);
  float amax = 0.0f;
  for (int c = 0; c < cols; ++c) {
    const float v = __bfloat162float(x_row[c]) * inv_smooth[c];
    amax = std::max(amax, std::fabs(v));
  }
  row_scale = std::max(amax, 1.0e-8f) * (1.0f / 127.0f);
  for (int c = 0; c < cols; ++c) {
    const float v = __bfloat162float(x_row[c]) * inv_smooth[c];
    const float qf = std::clamp(std::nearbyintf(v / row_scale), -127.0f, 127.0f);
    q_row[c] = static_cast<std::int8_t>(static_cast<int>(qf));
  }
}

struct HostSignMagWeight {
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> group_scale;
  std::vector<float> channel_scale;
  std::vector<float> inv_smooth;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
};

HostSignMagWeight make_signmag_weight(Rng& rng, int rows, int cols, int num_ranks, bool row_sharded,
                                      int experts = 1) {
  HostSignMagWeight w;
  w.rows = rows;
  w.cols = cols;
  w.padded_cols = tela::round_up(cols, 128);
  w.num_ranks = num_ranks;
  w.row_sharded = row_sharded;

  const std::size_t slices = static_cast<std::size_t>(num_ranks) * experts;
  w.packed.resize(slices * rows * (w.padded_cols / 2));
  w.group_scale.resize(slices * rows * (w.padded_cols / 16));
  w.channel_scale.resize(slices * rows);
  const std::size_t inv_slices = static_cast<std::size_t>(row_sharded ? num_ranks : 1) * experts;
  w.inv_smooth.resize(inv_slices * w.padded_cols);

  for (std::size_t i = 0; i < w.packed.size(); ++i) {
    const std::uint32_t r = static_cast<std::uint32_t>(rng.uniform() * 256.0);
    w.packed[i] = static_cast<std::uint8_t>((i % 37 == 0) ? 0x88u : (r & 0xFFu));
  }
  for (std::size_t i = 0; i < w.group_scale.size(); ++i) {
    w.group_scale[i] = static_cast<std::uint8_t>(1 + static_cast<int>(rng.uniform() * 17.0));
  }
  const double cs_scale = 0.02 / std::sqrt(static_cast<double>(cols));
  for (std::size_t i = 0; i < w.channel_scale.size(); ++i) {
    w.channel_scale[i] = static_cast<float>((0.25 + 0.75 * rng.uniform()) * cs_scale);
  }
  for (std::size_t i = 0; i < w.inv_smooth.size(); ++i) {
    w.inv_smooth[i] = static_cast<float>(0.5 + 1.5 * rng.uniform());
  }
  return w;
}

std::vector<float> ref_w4a8_dense_rows(const HostSignMagWeight& w, const std::vector<__nv_bfloat16>& x,
                                       const std::vector<int>& sample_rows, int r_begin, int r_count) {
  const int total_n = w.row_sharded ? w.rows : (r_count * w.rows);
  const int x_stride = w.row_sharded ? (r_count * w.cols) : w.cols;
  const std::size_t code_rb = static_cast<std::size_t>(w.padded_cols / 2);
  const std::size_t gs_rb = static_cast<std::size_t>(w.padded_cols / 16);
  std::vector<float> out(sample_rows.size() * total_n, 0.0f);
  std::vector<std::int8_t> q_row;

  for (std::size_t si = 0; si < sample_rows.size(); ++si) {
    const int row = sample_rows[si];
    if (w.row_sharded) {
      for (int ri = 0; ri < r_count; ++ri) {
        const int rank = r_begin + ri;
        float rs = 0.0f;
        quantize_row_cpu(x.data() + sz(row, x_stride) + ri * w.cols,
                         w.inv_smooth.data() + static_cast<std::size_t>(rank) * w.padded_cols, w.cols, w.padded_cols,
                         q_row, rs);
        const std::uint8_t* p_base = w.packed.data() + static_cast<std::size_t>(rank) * w.rows * code_rb;
        const std::uint8_t* g_base = w.group_scale.data() + static_cast<std::size_t>(rank) * w.rows * gs_rb;
        const float* c_base = w.channel_scale.data() + static_cast<std::size_t>(rank) * w.rows;
        for (int n = 0; n < w.rows; ++n) {
          std::int32_t acc = 0;
          for (int k = 0; k < w.padded_cols; ++k) {
            acc += static_cast<std::int32_t>(q_row[k]) *
                   static_cast<std::int32_t>(decode_planar_w4a8(p_base + n * code_rb, g_base + n * gs_rb, k));
          }
          out[si * total_n + n] += (static_cast<float>(acc) * rs) * c_base[n];
        }
      }
    } else {
      float rs = 0.0f;
      quantize_row_cpu(x.data() + sz(row, x_stride), w.inv_smooth.data(), w.cols, w.padded_cols, q_row, rs);
      for (int ri = 0; ri < r_count; ++ri) {
        const int rank = r_begin + ri;
        const std::uint8_t* p_base = w.packed.data() + static_cast<std::size_t>(rank) * w.rows * code_rb;
        const std::uint8_t* g_base = w.group_scale.data() + static_cast<std::size_t>(rank) * w.rows * gs_rb;
        const float* c_base = w.channel_scale.data() + static_cast<std::size_t>(rank) * w.rows;
        for (int n = 0; n < w.rows; ++n) {
          std::int32_t acc = 0;
          for (int k = 0; k < w.padded_cols; ++k) {
            acc += static_cast<std::int32_t>(q_row[k]) *
                   static_cast<std::int32_t>(decode_planar_w4a8(p_base + n * code_rb, g_base + n * gs_rb, k));
          }
          out[si * total_n + ri * w.rows + n] = (static_cast<float>(acc) * rs) * c_base[n];
        }
      }
    }
  }
  return out;
}

double check_rows_max_abs(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref,
                          const std::vector<int>& sample_rows, int cols) {
  double worst = 0.0;
  for (std::size_t si = 0; si < sample_rows.size(); ++si) {
    const int row = sample_rows[si];
    for (int c = 0; c < cols; ++c) {
      const double g = static_cast<double>(__bfloat162float(got[sz(row, cols) + c]));
      const double r = static_cast<double>(__bfloat162float(__float2bfloat16_rn(ref[si * cols + c])));
      worst = std::max(worst, std::fabs(g - r));
    }
  }
  return worst;
}

void test_w4a8_dense_parity(Rng& rng) {
  struct Case {
    int m, n, k;
  };
  const Case cases[] = {{17, 192, 192}, {64, 129, 512}, {576, 4096, 4096}};
  for (const auto& tc : cases) {
    const auto hw = make_signmag_weight(rng, tc.n, tc.k, 1, false);
    auto hx = test_gpu::rand_bf16_g4(rng, sz(tc.m, tc.k), 1.0);
    for (int c = 0; c < tc.k; ++c) hx[c] = __float2bfloat16_rn(0.0f);
    if (tc.m > 1) hx[tc.k] = __float2bfloat16_rn(128.0f);

    const DeviceBuf<__nv_bfloat16> dx(hx);
    const DeviceBuf<std::uint8_t> dp(hw.packed), dg(hw.group_scale);
    const DeviceBuf<float> dc(hw.channel_scale), di(hw.inv_smooth);
    DeviceBuf<__nv_bfloat16> dy(sz(tc.m, tc.n));

    const linear::w4a8_signmag::Weight dw{dp.ptr, dg.ptr, dc.ptr, di.ptr, hw.rows, hw.cols, hw.padded_cols, 1, false};
    DeviceBuf<std::uint8_t> ws(linear::w4a8_signmag::workspace_bytes(tc.m, dw));
    linear::w4a8_signmag::multiply(dx.ptr, tc.m, dw, dy.ptr, ws.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto hy = dy.download();
    std::vector<int> sample_rows = {0, 1, tc.m / 2, tc.m - 1};
    const auto ref = ref_w4a8_dense_rows(hw, hx, sample_rows, 0, 1);
    const double worst = check_rows_max_abs(hy, ref, sample_rows, tc.n);
    std::printf("  [PASS] w4a8_signmag dense M=%d N=%d K=%d (padded=%d) -> max_abs=%.6f\n", tc.m, tc.n, tc.k,
                hw.padded_cols, worst);
    require(worst < 1e-3, "w4a8_signmag dense mismatch vs CPU reference");
  }
}

void test_w4a8_tp4_sharded(Rng& rng) {
  {
    const int m = 37, rows = 256, cols = 512, ranks = 4;
    const auto hw = make_signmag_weight(rng, rows, cols, ranks, false);
    const auto hx = test_gpu::rand_bf16_g4(rng, sz(m, cols), 1.0);
    const DeviceBuf<__nv_bfloat16> dx(hx);
    const DeviceBuf<std::uint8_t> dp(hw.packed), dg(hw.group_scale);
    const DeviceBuf<float> dc(hw.channel_scale), di(hw.inv_smooth);
    const linear::w4a8_signmag::Weight dw{dp.ptr, dg.ptr, dc.ptr, di.ptr, rows, cols, hw.padded_cols, ranks, false};
    DeviceBuf<std::uint8_t> ws(linear::w4a8_signmag::workspace_bytes(m, dw));
    DeviceBuf<__nv_bfloat16> dy_full(sz(m, ranks * rows));
    linear::w4a8_signmag::multiply(dx.ptr, m, dw, dy_full.ptr, ws.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto hy_full = dy_full.download();

    const std::vector<int> sample_rows = {0, 17, m - 1};
    const auto ref = ref_w4a8_dense_rows(hw, hx, sample_rows, 0, ranks);
    const double worst = check_rows_max_abs(hy_full, ref, sample_rows, ranks * rows);
    std::printf("  [PASS] w4a8_signmag TP4 col-sharded M=%d N=%dx%d K=%d -> max_abs=%.6f\n", m, ranks, rows, cols,
                worst);
    require(worst < 1e-3, "col-sharded TP4 mismatch vs CPU oracle");
  }

  {
    const int m = 49, rows = 4096, cols = 1024, ranks = 4;
    const auto hw = make_signmag_weight(rng, rows, cols, ranks, true);
    const auto hx = test_gpu::rand_bf16_g4(rng, sz(m, ranks * cols), 1.0);
    const DeviceBuf<__nv_bfloat16> dx(hx);
    const DeviceBuf<std::uint8_t> dp(hw.packed), dg(hw.group_scale);
    const DeviceBuf<float> dc(hw.channel_scale), di(hw.inv_smooth);
    const linear::w4a8_signmag::Weight dw{dp.ptr, dg.ptr, dc.ptr, di.ptr, rows, cols, hw.padded_cols, ranks, true};
    DeviceBuf<std::uint8_t> ws(linear::w4a8_signmag::workspace_bytes(m, dw));
    DeviceBuf<__nv_bfloat16> dy_full(sz(m, rows));
    linear::w4a8_signmag::multiply(dx.ptr, m, dw, dy_full.ptr, ws.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto hy_full = dy_full.download();

    const std::vector<int> sample_rows = {0, 17, m - 1};
    const auto ref = ref_w4a8_dense_rows(hw, hx, sample_rows, 0, ranks);
    const double worst = check_rows_max_abs(hy_full, ref, sample_rows, rows);
    std::printf("  [PASS] w4a8_signmag TP4 row-sharded FP32 sum M=%d N=%d K=%dx%d -> oracle=%.6f\n", m, rows, ranks,
                cols, worst);
    require(worst < 1e-3, "row-sharded TP4 FP32 sum mismatch vs oracle");
  }
}

void ref_topk_cpu(const std::vector<float>& logits, const std::vector<float>& bias, int tokens, int experts, int top_k,
                  float weight_scale, std::vector<std::int32_t>& idx, std::vector<float>& wts,
                  std::vector<std::int32_t>& counts) {
  idx.resize(sz(tokens, top_k));
  wts.resize(sz(tokens, top_k));
  counts.assign(static_cast<std::size_t>(experts), 0);
  for (int t = 0; t < tokens; ++t) {
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::vector<float> sig(experts), sc(experts);
    for (int e = 0; e < experts; ++e) {
      sig[e] = 1.0f / (1.0f + std::exp(-logits[sz(t, experts) + e]));
      sc[e] = sig[e] + (bias.empty() ? 0.0f : bias[e]);
    }
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
      if (sc[a] != sc[b]) return sc[a] > sc[b];
      return a < b;
    });
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += sig[order[k]];
    const float scale = weight_scale / (sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) {
      idx[sz(t, top_k) + k] = order[k];
      wts[sz(t, top_k) + k] = sig[order[k]] * scale;
      ++counts[order[k]];
    }
  }
}

std::pair<int, double> verify_route_and_combine(Rng& rng, const tela::kernels::moe::RouteWork& work,
                                                const tela::kernels::moe::Shape& shape, int tokens,
                                                const std::vector<std::int32_t>& got_idx,
                                                const std::vector<std::int32_t>& ref_counts,
                                                const std::vector<float>& got_wts, const float* d_wts_ptr,
                                                const char* tag) {
  namespace moe = tela::kernels::moe;
  const int experts = shape.experts, top_k = shape.top_k, hidden = shape.hidden;
  const auto route_counts = test_gpu::download_vec<std::int32_t>(work.counts, static_cast<std::size_t>(experts));
  require(route_counts == ref_counts, std::string(tag) + ": route counts mismatch");
  const auto tiles_n = test_gpu::download_vec<std::int32_t>(work.tiles_n, 1)[0];
  require(tiles_n > 0 && tiles_n <= work.max_tiles, std::string(tag) + ": invalid tiles_n");
  const auto tiles = test_gpu::download_vec<moe::TileDesc>(work.tiles, static_cast<std::size_t>(tiles_n));
  const auto pair_tok = test_gpu::download_vec<std::int32_t>(work.pair_token, sz(tokens, top_k));
  const auto pair_dst = test_gpu::download_vec<std::int32_t>(work.pair_dst, sz(tokens, top_k));
  const int expected_tr = moe::tile_rows(tokens);
  std::vector<int> seen(sz(tokens, top_k), 0);
  int total_covered = 0;
  for (const auto& td : tiles) {
    require(td.expert >= 0 && td.expert < experts && td.pairs > 0 && td.pairs <= expected_tr,
            std::string(tag) + ": bad TileDesc");
    for (int i = 0; i < td.pairs; ++i) {
      const int p = td.pair_begin + i;
      const int dst = pair_dst[p];
      require(dst >= 0 && dst < tokens * top_k && pair_tok[p] == dst / top_k, std::string(tag) + ": bad pair map");
      require(got_idx[dst] == td.expert, std::string(tag) + ": pair routed to wrong expert");
      ++seen[dst];
    }
    total_covered += td.pairs;
  }
  require(total_covered == tokens * top_k, std::string(tag) + ": route tile coverage mismatch");
  for (int s : seen) require(s == 1, std::string(tag) + ": duplicate or missing routed pair");

  const auto h_down = test_gpu::rand_bf16_g4(rng, sz(tokens * top_k, hidden), 0.5);
  const DeviceBuf<__nv_bfloat16> d_down(h_down);
  DeviceBuf<__nv_bfloat16> d_out(sz(tokens, hidden));
  moe::combine(d_down.ptr, d_wts_ptr, tokens, d_out.ptr, 0, shape);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got_out = d_out.download();
  double comb_err = 0.0;
  for (int t = 0; t < tokens; ++t) {
    for (int c = 0; c < hidden; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        acc += __bfloat162float(h_down[sz(t * top_k + k, hidden) + c]) * got_wts[sz(t, top_k) + k];
      }
      comb_err = std::max(comb_err, std::fabs(static_cast<double>(__bfloat162float(got_out[sz(t, hidden) + c])) -
                                              static_cast<double>(__bfloat162float(__float2bfloat16_rn(acc)))));
    }
  }
  require(comb_err < 1e-3, std::string(tag) + ": moe::combine mismatch");
  return {tiles_n, comb_err};
}

void test_moe_topk_route_combine(Rng& rng) {
  namespace moe = tela::kernels::moe;
  const int experts = 256, top_k = 8, hidden = 512;
  for (int tokens : {1, 37, 576}) {
    const moe::Shape shape{hidden, 256, experts, top_k, moe::Format::w4a8_signmag, moe::ActKind::gelu_exact};
    const auto h_logits = test_gpu::rand_f32_g4(rng, sz(tokens, experts), 2.0);
    const auto h_bias = test_gpu::rand_f32_g4(rng, static_cast<std::size_t>(experts), 0.25);

    const DeviceBuf<float> d_logits(h_logits), d_bias(h_bias);
    DeviceBuf<std::int32_t> d_idx(sz(tokens, top_k)), d_counts(experts);
    DeviceBuf<float> d_wts(sz(tokens, top_k));

    moe::topk(d_logits.ptr, d_bias.ptr, tokens, d_idx.ptr, d_wts.ptr, d_counts.ptr, 0, shape, 1.0f);
    DeviceBuf<std::uint8_t> route_buf(moe::route_bytes(tokens, shape));
    const moe::RouteWork work = moe::bind_route_work(route_buf.ptr, route_buf.bytes(), tokens, shape);
    moe::route(d_idx.ptr, tokens, work, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::int32_t> ref_idx, ref_counts;
    std::vector<float> ref_wts;
    ref_topk_cpu(h_logits, h_bias, tokens, experts, top_k, 1.0f, ref_idx, ref_wts, ref_counts);

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    const auto got_counts = d_counts.download();
    require(got_idx == ref_idx, "moe::topk idx mismatch");
    require(got_counts == ref_counts, "moe::topk counts mismatch");
    double w_err = 0.0;
    for (std::size_t i = 0; i < ref_wts.size(); ++i) {
      w_err = std::max(w_err, std::fabs(static_cast<double>(got_wts[i]) - ref_wts[i]));
    }
    require(w_err < 1e-6, "moe::topk weights mismatch");
    require(work.tile_rows == 0, "bind_route_work must leave tile_rows dynamic");

    const auto [tiles_n, comb_err] =
        verify_route_and_combine(rng, work, shape, tokens, got_idx, ref_counts, got_wts, d_wts.ptr, "moe");
    std::printf("  [PASS] moe topk+route+combine E=%d K=%d T=%d tiles=%d -> w_err=%.2e comb_err=%.6f\n", experts,
                top_k, tokens, tiles_n, w_err, comb_err);
  }
}

void test_moe_generic_scatter_and_nan_topk(Rng& rng) {
  namespace moe = tela::kernels::moe;
  {
    const int experts = 1152, top_k = 4, tokens = 129, hidden = 256;
    const moe::Shape shape{hidden, 128, experts, top_k, moe::Format::w4a8_signmag, moe::ActKind::gelu_exact};
    const auto h_logits = test_gpu::rand_f32_g4(rng, sz(tokens, experts), 2.0);
    const auto h_bias = test_gpu::rand_f32_g4(rng, static_cast<std::size_t>(experts), 0.25);

    const DeviceBuf<float> d_logits(h_logits), d_bias(h_bias);
    DeviceBuf<std::int32_t> d_idx(sz(tokens, top_k)), d_topk_counts(experts);
    DeviceBuf<float> d_wts(sz(tokens, top_k));

    moe::topk(d_logits.ptr, d_bias.ptr, tokens, d_idx.ptr, d_wts.ptr, d_topk_counts.ptr, 0, shape, 1.0f);
    DeviceBuf<std::uint8_t> route_buf(moe::route_bytes(1024, shape));
    const moe::RouteWork work = moe::bind_route_work(route_buf.ptr, route_buf.bytes(), 1024, shape);
    moe::route(d_idx.ptr, tokens, work, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::int32_t> ref_idx, ref_counts;
    std::vector<float> ref_wts;
    ref_topk_cpu(h_logits, h_bias, tokens, experts, top_k, 1.0f, ref_idx, ref_wts, ref_counts);

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    const auto got_topk_counts = d_topk_counts.download();
    require(got_idx == ref_idx, "generic scatter topk idx mismatch");
    require(got_topk_counts == ref_counts, "generic scatter topk counts mismatch");

    const auto [tiles_n, comb_err] = verify_route_and_combine(
        rng, work, shape, tokens, got_idx, ref_counts, got_wts, d_wts.ptr, "generic_scatter");
    std::printf("  [PASS] moe generic_scatter + combine E=%d K=%d T=%d tiles=%d -> comb_err=%.6f\n", experts, top_k,
                tokens, tiles_n, comb_err);
  }

  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int experts = 8, top_k = 8, tokens = 3;
    const moe::Shape shape{64, 64, experts, top_k, moe::Format::w4a8_signmag, moe::ActKind::gelu_exact};
    std::vector<float> h_logits(sz(tokens, experts), 0.0f);
    for (int e = 0; e < experts; ++e) h_logits[e] = qnan;
    for (int e = 0; e < experts - 1; ++e) h_logits[experts + e] = static_cast<float>(e) - 3.0f;
    h_logits[experts + (experts - 1)] = qnan;
    std::vector<float> h_bias(static_cast<std::size_t>(experts), 0.0f);
    h_bias[experts - 1] = qnan;

    const DeviceBuf<float> d_logits(h_logits), d_bias(h_bias);
    DeviceBuf<std::int32_t> d_idx(sz(tokens, top_k)), d_counts(experts);
    DeviceBuf<float> d_wts(sz(tokens, top_k));
    moe::topk(d_logits.ptr, d_bias.ptr, tokens, d_idx.ptr, d_wts.ptr, d_counts.ptr, 0, shape, 1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    const auto got_counts = d_counts.download();
    for (int t = 0; t < tokens; ++t) {
      std::vector<int> seen(static_cast<std::size_t>(experts), 0);
      for (int k = 0; k < top_k; ++k) {
        const int e = got_idx[sz(t, top_k) + k];
        require(e >= 0 && e < experts, "NaN topk index out of range");
        require(seen[static_cast<std::size_t>(e)] == 0, "NaN topk produced duplicate expert index");
        require(std::isfinite(got_wts[sz(t, top_k) + k]), "NaN topk produced non-finite weight");
        ++seen[static_cast<std::size_t>(e)];
      }
    }
    for (int e = 0; e < experts; ++e) {
      require(got_counts[static_cast<std::size_t>(e)] == tokens, "NaN topk counts mismatch");
    }
    std::printf("  [PASS] moe topk NaN logits/bias zero-duplicate E=%d K=%d T=%d\n", experts, top_k, tokens);
  }
}

void run_moe_w4a8_case(Rng& rng, int tokens, int experts, int hidden, int inter_per_rank, int num_ranks,
                       const std::vector<int>& sample_tokens) {
  namespace moe = tela::kernels::moe;
  const int top_k = 8;
  const int inter = num_ranks * inter_per_rank;
  const moe::Shape shape{hidden, inter, experts, top_k, moe::Format::w4a8_signmag, moe::ActKind::gelu_exact};

  const auto h_logits = test_gpu::rand_f32_g4(rng, sz(tokens, experts), 2.0);
  const auto h_bias = test_gpu::rand_f32_g4(rng, static_cast<std::size_t>(experts), 0.2);
  const auto h_x = test_gpu::rand_bf16_g4(rng, sz(tokens, hidden), 1.0);
  const auto w1_h = make_signmag_weight(rng, inter_per_rank, hidden, num_ranks, false, experts);
  const auto w2_h = make_signmag_weight(rng, hidden, inter_per_rank, num_ranks, true, experts);

  const DeviceBuf<float> d_logits(h_logits), d_bias(h_bias);
  const DeviceBuf<__nv_bfloat16> d_x(h_x);
  const DeviceBuf<std::uint8_t> d_w1p(w1_h.packed), d_w1g(w1_h.group_scale);
  const DeviceBuf<float> d_w1c(w1_h.channel_scale), d_w1i(w1_h.inv_smooth);
  const DeviceBuf<std::uint8_t> d_w2p(w2_h.packed), d_w2g(w2_h.group_scale);
  const DeviceBuf<float> d_w2c(w2_h.channel_scale), d_w2i(w2_h.inv_smooth);

  const moe::ExpertWeight ew1{d_w1p.ptr, d_w1g.ptr, d_w1c.ptr, d_w1i.ptr, inter_per_rank, hidden, w1_h.padded_cols,
                              num_ranks, false};
  const moe::ExpertWeight ew2{d_w2p.ptr, d_w2g.ptr, d_w2c.ptr, d_w2i.ptr, hidden, inter_per_rank, w2_h.padded_cols,
                              num_ranks, true};

  DeviceBuf<std::int32_t> d_idx(sz(tokens, top_k));
  DeviceBuf<float> d_wts(sz(tokens, top_k));
  DeviceBuf<std::uint8_t> route_buf(moe::route_bytes(tokens, shape));
  const moe::RouteWork work = moe::bind_route_work(route_buf.ptr, route_buf.bytes(), tokens, shape);
  const std::size_t ws_bytes =
      std::max(moe::wgemm_workspace_bytes(tokens, shape, ew1), moe::wgemm_workspace_bytes(tokens, shape, ew2));
  DeviceBuf<std::uint8_t> ws(ws_bytes);
  DeviceBuf<__nv_bfloat16> d_act(sz(tokens * top_k, inter)), d_down(sz(tokens * top_k, hidden)),
      d_out(sz(tokens, hidden));

  moe::topk(d_logits.ptr, d_bias.ptr, tokens, d_idx.ptr, d_wts.ptr, nullptr, 0, shape, 1.0f);
  moe::route(d_idx.ptr, tokens, work, 0);
  moe::wgemm_up(ew1, d_x.ptr, tokens, work, d_act.ptr, ws.ptr, 0);
  moe::wgemm_down(ew2, d_act.ptr, tokens, work, d_down.ptr, ws.ptr, 0);
  moe::combine(d_down.ptr, d_wts.ptr, tokens, d_out.ptr, 0, shape);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_idx = d_idx.download();
  const auto got_wts = d_wts.download();
  const auto got_out = d_out.download();

  const std::size_t w1_cb = static_cast<std::size_t>(w1_h.padded_cols / 2);
  const std::size_t w1_gb = static_cast<std::size_t>(w1_h.padded_cols / 16);
  const std::size_t w2_cb = static_cast<std::size_t>(w2_h.padded_cols / 2);
  const std::size_t w2_gb = static_cast<std::size_t>(w2_h.padded_cols / 16);
  std::vector<std::int8_t> q_row;
  double worst = 0.0;

  for (int t : sample_tokens) {
    std::vector<float> tok_acc(hidden, 0.0f);
    for (int slot = 0; slot < top_k; ++slot) {
      const int e = got_idx[sz(t, top_k) + slot];
      const float wt = got_wts[sz(t, top_k) + slot];

      float rs1 = 0.0f;
      quantize_row_cpu(h_x.data() + sz(t, hidden), w1_h.inv_smooth.data() + static_cast<std::size_t>(e) * w1_h.padded_cols,
                       hidden, w1_h.padded_cols, q_row, rs1);
      std::vector<__nv_bfloat16> act_row(inter);
      for (int r = 0; r < num_ranks; ++r) {
        const std::size_t re = static_cast<std::size_t>(r) * experts + e;
        const std::uint8_t* p1 = w1_h.packed.data() + re * inter_per_rank * w1_cb;
        const std::uint8_t* g1 = w1_h.group_scale.data() + re * inter_per_rank * w1_gb;
        const float* c1 = w1_h.channel_scale.data() + re * inter_per_rank;
        for (int n = 0; n < inter_per_rank; ++n) {
          std::int32_t acc = 0;
          for (int k = 0; k < w1_h.padded_cols; ++k) {
            acc += static_cast<std::int32_t>(q_row[k]) *
                   static_cast<std::int32_t>(decode_planar_w4a8(p1 + n * w1_cb, g1 + n * w1_gb, k));
          }
          act_row[r * inter_per_rank + n] = __float2bfloat16_rn(gelu_exact_cpu((static_cast<float>(acc) * rs1) * c1[n]));
        }
      }

      std::vector<float> down_f32(hidden, 0.0f);
      for (int r = 0; r < num_ranks; ++r) {
        const std::size_t re = static_cast<std::size_t>(r) * experts + e;
        float rs2 = 0.0f;
        quantize_row_cpu(act_row.data() + r * inter_per_rank, w2_h.inv_smooth.data() + re * w2_h.padded_cols,
                         inter_per_rank, w2_h.padded_cols, q_row, rs2);
        const std::uint8_t* p2 = w2_h.packed.data() + re * hidden * w2_cb;
        const std::uint8_t* g2 = w2_h.group_scale.data() + re * hidden * w2_gb;
        const float* c2 = w2_h.channel_scale.data() + re * hidden;
        for (int n = 0; n < hidden; ++n) {
          std::int32_t acc = 0;
          for (int k = 0; k < w2_h.padded_cols; ++k) {
            acc += static_cast<std::int32_t>(q_row[k]) *
                   static_cast<std::int32_t>(decode_planar_w4a8(p2 + n * w2_cb, g2 + n * w2_gb, k));
          }
          down_f32[n] += (static_cast<float>(acc) * rs2) * c2[n];
        }
      }
      for (int n = 0; n < hidden; ++n) {
        tok_acc[n] += __bfloat162float(__float2bfloat16_rn(down_f32[n])) * wt;
      }
    }
    for (int n = 0; n < hidden; ++n) {
      const double g = static_cast<double>(__bfloat162float(got_out[sz(t, hidden) + n]));
      const double r = static_cast<double>(__bfloat162float(__float2bfloat16_rn(tok_acc[n])));
      worst = std::max(worst, std::fabs(g - r));
    }
  }
  std::printf("  [PASS] moe w4a8_signmag TP4 E=%d K=%d H=%d I=%dx%d T=%d -> max_abs=%.6f\n", experts, top_k, hidden,
              num_ranks, inter_per_rank, tokens, worst);
  require(worst < 1e-3, "moe w4a8_signmag TP4 mismatch vs CPU oracle");
}

void test_moe_bf16_gelu(Rng& rng) {
  namespace moe = tela::kernels::moe;
  const int tokens = 41, experts = 32, top_k = 8, hidden = 512, inter = 256;
  const moe::Shape shape{hidden, inter, experts, top_k, moe::Format::bf16, moe::ActKind::gelu_exact};
  const auto h_logits = test_gpu::rand_f32_g4(rng, sz(tokens, experts), 2.0);
  const auto h_x = test_gpu::rand_bf16_g4(rng, sz(tokens, hidden), 0.5);
  const auto h_w1 = test_gpu::rand_bf16_g4(rng, static_cast<std::size_t>(experts) * inter * hidden,
                                           0.2 / std::sqrt(static_cast<double>(hidden)));
  const auto h_w2 = test_gpu::rand_bf16_g4(rng, static_cast<std::size_t>(experts) * hidden * inter,
                                           0.2 / std::sqrt(static_cast<double>(inter)));

  const DeviceBuf<float> d_logits(h_logits);
  const DeviceBuf<__nv_bfloat16> d_x(h_x), d_w1(h_w1), d_w2(h_w2);
  DeviceBuf<std::int32_t> d_idx(sz(tokens, top_k));
  DeviceBuf<float> d_wts(sz(tokens, top_k));
  DeviceBuf<std::uint8_t> route_buf(moe::route_bytes(tokens, shape));
  const moe::RouteWork work = moe::bind_route_work(route_buf.ptr, route_buf.bytes(), tokens, shape);
  DeviceBuf<__nv_bfloat16> d_act(sz(tokens * top_k, inter)), d_down(sz(tokens * top_k, hidden)),
      d_out(sz(tokens, hidden));

  const moe::ExpertWeight ew1{d_w1.ptr, nullptr, nullptr, nullptr, inter, hidden, 0, 1, false};
  const moe::ExpertWeight ew2{d_w2.ptr, nullptr, nullptr, nullptr, hidden, inter, 0, 1, false};
  require(moe::wgemm_workspace_bytes(tokens, shape, ew1) == 0, "bf16 workspace must be 0");

  moe::topk(d_logits.ptr, nullptr, tokens, d_idx.ptr, d_wts.ptr, nullptr, 0, shape, 1.0f);
  moe::route(d_idx.ptr, tokens, work, 0);
  moe::wgemm_up(ew1, d_x.ptr, tokens, work, d_act.ptr, nullptr, 0);
  moe::wgemm_down(ew2, d_act.ptr, tokens, work, d_down.ptr, nullptr, 0);
  moe::combine(d_down.ptr, d_wts.ptr, tokens, d_out.ptr, 0, shape);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_idx = d_idx.download();
  const auto got_wts = d_wts.download();
  const auto got_out = d_out.download();
  double worst = 0.0;
  for (int t : {0, 19, tokens - 1}) {
    std::vector<float> tok_acc(hidden, 0.0f);
    for (int slot = 0; slot < top_k; ++slot) {
      const int e = got_idx[sz(t, top_k) + slot];
      const float wt = got_wts[sz(t, top_k) + slot];
      std::vector<float> act_v(inter, 0.0f);
      for (int n = 0; n < inter; ++n) {
        float s = 0.0f;
        for (int k = 0; k < hidden; ++k) {
          s += __bfloat162float(h_x[sz(t, hidden) + k]) *
               __bfloat162float(h_w1[(static_cast<std::size_t>(e) * inter + n) * hidden + k]);
        }
        act_v[n] = __bfloat162float(__float2bfloat16_rn(gelu_exact_cpu(s)));
      }
      for (int n = 0; n < hidden; ++n) {
        float s = 0.0f;
        for (int k = 0; k < inter; ++k) {
          s += act_v[k] * __bfloat162float(h_w2[(static_cast<std::size_t>(e) * hidden + n) * inter + k]);
        }
        tok_acc[n] += __bfloat162float(__float2bfloat16_rn(s)) * wt;
      }
    }
    for (int n = 0; n < hidden; ++n) {
      const double g = static_cast<double>(__bfloat162float(got_out[sz(t, hidden) + n]));
      worst = std::max(worst, std::fabs(g - static_cast<double>(tok_acc[n])));
    }
  }
  std::printf("  [PASS] moe bf16 act=gelu_exact E=%d H=%d I=%d T=%d -> max_abs=%.6f\n", experts, hidden, inter, tokens,
              worst);
  require(worst < 1e-3, "moe bf16 mismatch vs FP32 oracle");
}

void test_negative_guards() {
  linear::w4a8_signmag::Weight bad_w{};
  bad_w.rows = 128;
  bad_w.cols = 128;
  bad_w.padded_cols = 130;
  require(!error_of([&] { linear::w4a8_signmag::multiply(nullptr, 1, bad_w, nullptr, nullptr, 0); }).empty(),
          "invalid padded_cols must throw");

  DeviceBuf<__nv_bfloat16> dx(128);
  DeviceBuf<std::uint8_t> dp(128 * 64), dg(128 * 8), ws(1024);
  DeviceBuf<float> dc(128), di(128);
  const linear::w4a8_signmag::Weight ok_w{dp.ptr, dg.ptr, dc.ptr, di.ptr, 128, 128, 128, 1, false};
  require(!error_of([&] {
            linear::w4a8_signmag::multiply(dx.ptr, 1, ok_w, reinterpret_cast<__nv_bfloat16*>(ws.ptr), ws.ptr, 0);
          }).empty(),
          "y overlapping workspace must throw");

  const kernels::moe::Shape bad_shape{512, 256, 4, 8};
  require(!error_of([&] {
            kernels::moe::topk(nullptr, nullptr, 1, nullptr, nullptr, nullptr, 0, bad_shape);
          }).empty(),
          "top_k > experts must throw");
  std::printf("  [PASS] upfront guard throws (dims, overlap, top_k)\n");
}

}

int main() {
  return test_gpu::run("vidu_w4a8_moe", [] {
    test_gpu::VramScope scope;
    Rng rng(0x5A17C0DE12345678ULL);
    test_w4a8_dense_parity(rng);
    test_w4a8_tp4_sharded(rng);
    test_moe_topk_route_combine(rng);
    test_moe_generic_scatter_and_nan_topk(rng);
    run_moe_w4a8_case(rng, 576, 256, 512, 128, 4, {0, 17, 289, 575});
    run_moe_w4a8_case(rng, 35, 16, 4096, 512, 4, {0, 17, 34});
    test_moe_bf16_gelu(rng);
    test_negative_guards();
    scope.check_clean("vidu_w4a8_moe");
  });
}
