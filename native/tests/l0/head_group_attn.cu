#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "lora/lora.h"
#include "models/h3/config.h"
#include "models/h3/qkv.h"
#include "nn/linear.h"
#include "plan/cache.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct LinearFixture {
  linear::Format fmt;
  linear::Path path;
  linear::Weight w{};
  DeviceBuf<std::byte> storage;
  DeviceBuf<__nv_bfloat16> bias;

  LinearFixture(Rng& rng, linear::Format fmt_, linear::Path path_, int out_rows, int in_cols, cudaStream_t stream)
      : fmt(fmt_), path(path_), storage(1), bias(out_rows) {
    const auto wf = test_gpu::rand_f32(rng, sz(out_rows, in_cols), 0.06);
    const DeviceBuf<float> d_wf(wf);
    const auto hb = test_gpu::rand_bf16(rng, sz(out_rows), 0.05);
    test_gpu::upload_vec(bias.ptr, hb);

    if (fmt == linear::Format::bf16) {
      const std::size_t wb = linear::weight_bytes(fmt, out_rows, in_cols);
      storage = DeviceBuf<std::byte>(wb);
      w.codes = storage.ptr;
      w.rows = out_rows;
      w.cols = in_cols;
      w.bias = bias.ptr;
      linear::bf16::quantize_weight(d_wf.ptr, w, stream);
    } else if (fmt == linear::Format::int8) {
      const std::size_t cb = round_up(linear::weight_bytes(fmt, out_rows, in_cols), std::size_t(256));
      const std::size_t sb = round_up(std::size_t(out_rows) * sizeof(float), std::size_t(256));
      storage = DeviceBuf<std::byte>(cb + sb);
      w.codes = storage.ptr;
      w.scale = reinterpret_cast<float*>(storage.ptr + cb);
      w.rows = out_rows;
      w.cols = in_cols;
      w.bias = bias.ptr;
      linear::int8::quantize_weight(d_wf.ptr, std::nullopt, w, stream);
    } else if (fmt == linear::Format::int4) {
      constexpr int grp = 64;
      const auto hw = test_gpu::make_int4_weight(rng, out_rows, in_cols, 16, grp, false, false, 0.01, 0.04, 0.05, 0.25);
      storage = DeviceBuf<std::byte>(linear::int4::weight_bytes(out_rows, in_cols, 16, grp));
      w = linear::int4::place_weight(storage.ptr, out_rows, in_cols, 16, grp);
      test_gpu::upload_vec(const_cast<void*>(w.codes), hw.q_weight, stream);
      test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.lora_up), hw.lora_up, stream);
      const DeviceBuf<__half> ws_tmp(hw.w_scale_nk);
      const DeviceBuf<__nv_bfloat16> ld_tmp(hw.lora_down), sm_tmp(hw.smooth_scale);
      linear::int4::prepare_weight(ws_tmp.ptr, ld_tmp.ptr, sm_tmp.ptr, w, stream);
      w.bias = bias.ptr;
    } else if (fmt == linear::Format::nvfp4) {
      constexpr int rank = linear::nvfp4::k_default_rank;
      storage = DeviceBuf<std::byte>(linear::nvfp4::weight_bytes(out_rows, in_cols, false, rank));
      w = linear::nvfp4::place_weight(storage.ptr, out_rows, in_cols, 0, false, rank);
      linear::nvfp4::quantize_weight(d_wf.ptr, w, stream, true);
      const auto lu = test_gpu::rand_bf16(rng, sz(out_rows, rank), 0.1);
      const auto ld = test_gpu::rand_bf16(rng, sz(rank, in_cols), 0.1);
      test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.lora_up), lu);
      test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.lora_down), ld);
      w.bias = bias.ptr;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
};

void check_lokr_slicing_rules() {
  std::vector<lora::Factors> dst;
  const lora::Factors ok_lokr = lora::Factors::make_kron(
      reinterpret_cast<const __nv_bfloat16*>(0x10000), reinterpret_cast<const __nv_bfloat16*>(0x20000),
      16, 8, 64, 32, false, 1.f, 1.f, 1.f, 0);
  require(lora::try_slice_factors(std::span(&ok_lokr, 1), 256, 256, dst), "divisible LoKr must slice");
  require(dst.size() == 1 && dst[0].kron.r1 == 4 && dst[0].out_rows == 256, "sliced LoKr shape mismatch");

  lora::Factors bad_swap = ok_lokr;
  bad_swap.kron.swap_halves = true;
  require(!lora::try_slice_factors(std::span(&bad_swap, 1), 256, 256, dst),
          "swap_kron_halves LoKr must be rejected");

  lora::Factors bad_div = ok_lokr;
  bad_div.kron.r2 = 96;
  require(!lora::try_slice_factors(std::span(&bad_div, 1), 256, 256, dst),
          "non-divisible LoKr r2 must be rejected");
}

void check_partial_lokr_scratch() {
  constexpr int inner = model::heads * model::head_dim, width = inner / 4;
  const auto x = nn::CodedTensor::at(linear::Format::int8, linear::Path::base, nullptr, 1024, model::hidden);
  std::array<__nv_bfloat16, 8 * 16> w1{};
  std::vector<__nv_bfloat16> w2(256 * (model::hidden / 16));
  for (int p = 0; p < 3; ++p) {
    const auto f = lora::Factors::make_kron(w1.data(), w2.data(), 8, 16, 256, model::hidden / 16,
                                            false, 1.f, 1.f, 1.f, p * inner);
    const nn::Linear qkv{.w = {.rows = 3 * inner, .cols = model::hidden}, .format = linear::Format::int8,
                         .branch = {&f, 1}};
    auto plan = nn::Ctx::measure();
    model::QkvGroup::measure(plan, qkv, x, width);
    std::array<std::vector<lora::Factors>, 3> branches;
    auto actual = nn::Ctx::measure();
    for (int begin = 0; begin < inner; begin += width) {
      auto scope = actual.scope();
      model::QkvGroup group{};
      group.slice(qkv, begin, width, branches);
      group.forward(actual, x);
    }
    std::printf("  partial LoKr plane=%d planned=%zu peak=%zu\n", p, plan.total_bytes(), actual.total_bytes());
    require(plan.total_bytes() == actual.total_bytes(), "partial LoKr grouped scratch mismatch");
  }
}

void check_linear_slice_parity(Rng& rng, const gpu::Facts& facts, cudaStream_t stream, bool fast = false) {
  const int k_rows = fast ? 64 : 192;
  constexpr int k_in = 512;
  constexpr int k_heads = 8;
  constexpr int k_inner = k_heads * attn::head_dim;
  constexpr int k_out = 3 * k_inner;

  const DeviceBuf<__nv_bfloat16> d_h(test_gpu::rand_bf16(rng, sz(k_rows, k_in), 0.4));
  const DeviceBuf<__nv_bfloat16> d_nw(test_gpu::rand_bf16(rng, sz(k_in), 0.2));
  const DeviceBuf<float> d_shift(test_gpu::rand_f32(rng, sz(k_in), 0.1));
  const DeviceBuf<float> d_scale(test_gpu::rand_f32(rng, sz(k_in), 0.1));
  const DeviceBuf<norm::Range> d_range(std::vector<norm::Range>{{0, k_rows, 0}});
  const nn::AdaNorm norm1{.weight = d_nw.ptr, .eps = 1e-5f, .shift = d_shift.ptr, .scale = d_scale.ptr,
                          .stride = 2 * k_in, .ranges = d_range.ptr, .count = 1};
  const nn::Tensor<__nv_bfloat16> h_t{const_cast<__nv_bfloat16*>(d_h.ptr), k_rows, k_in};

  constexpr int rank = 128;
  const DeviceBuf<__nv_bfloat16> d_lora_a(test_gpu::rand_bf16(rng, sz(rank, k_in), 0.08));
  const DeviceBuf<__nv_bfloat16> d_lora_b(test_gpu::rand_bf16(rng, sz(k_out, rank), 0.08));
  const DeviceBuf<__nv_bfloat16> d_w1(test_gpu::rand_bf16(rng, sz(k_out / 32, 4), 0.08));
  const DeviceBuf<__nv_bfloat16> d_w2(test_gpu::rand_bf16(rng, sz(32, k_in / 4), 0.08));
  const auto small = lora::Factors::make_lora(d_lora_a.ptr, d_lora_b.ptr, 8, k_out, 0.5f, 0.5f, 1.f);
  const auto mid2 = lora::Factors::make_lora(d_lora_a.ptr, d_lora_b.ptr, 16, k_out, 0.25f, 0.25f, 1.f);
  const auto mid3 = lora::Factors::make_lora(d_lora_a.ptr, d_lora_b.ptr, 24, k_out, -0.2f, -0.2f, 1.f);
  const auto wide = lora::Factors::make_lora(d_lora_a.ptr, d_lora_b.ptr, rank, k_out, -0.371f, 1.f, -0.371f);
  const auto partial = lora::Factors::make_lora(d_lora_a.ptr, d_lora_b.ptr, rank, k_inner, 0.7f, 1.f, 0.7f, k_inner);
  const auto kron = lora::Factors::make_kron(d_w1.ptr, d_w2.ptr, k_out / 32, 4, 32, k_in / 4, false, 0.25f, 0.25f, 1.f);
  const std::array stacked{small, wide};
  const std::array stacked4{small, mid2, mid3, wide};
  const std::array stacked5{small, mid2, mid3, wide, small};

  struct Combo {
    const char* name;
    linear::Format fmt;
    linear::Path path;
    bool need_fp4;
  };
  const Combo combos[] = {
      {"BF16", linear::Format::bf16, linear::Path::base, false},
      {"INT8", linear::Format::int8, linear::Path::base, false},
      {"W4A8", linear::Format::int4, linear::Path::w4a8, false},
      {"NVFP4", linear::Format::nvfp4, linear::Path::base, true},
      {"NVFP4A8", linear::Format::nvfp4, linear::Path::w4a8, true},
  };

  Arena scratch;
  scratch.resize(std::size_t(64) << 20);
  DeviceBuf<__nv_bfloat16> d_ref(sz(k_rows, k_out));

  for (const Combo& cb : combos) {
    if (cb.need_fp4 && !facts.has_fp4) continue;
    if (fast && cb.fmt == linear::Format::bf16) continue;
    LinearFixture lf(rng, cb.fmt, cb.path, k_out, k_in, stream);
    struct BranchCase {
      const char* name;
      std::span<const lora::Factors> factors;
      bool share_int8;
    };
    const BranchCase branch_cases[] = {
        {"lora", {&small, 1}, true}, {"lokr", {&kron, 1}, false},
        {"lora128", {&wide, 1}, true}, {"stacked", stacked, true},
        {"stacked4", stacked4, true}, {"stacked5", stacked5, false},
        {"partial", {&partial, 1}, false},
    };
    const auto cases = std::span(branch_cases).first(cb.fmt == linear::Format::int8 ? std::size(branch_cases) : 2);
    for (const auto& [bname, bspan, share_int8] : cases) {
      if (fast && ((cb.fmt == linear::Format::int8 && !share_int8) ||
                   (cb.fmt == linear::Format::int4 && share_int8))) continue;
      const nn::Linear full{.w = lf.w, .format = cb.fmt, .path = cb.path, .branch = bspan};
      {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
        full.forward_slice(c, norm1, h_t, 0, k_rows, {d_ref.ptr, k_rows, k_out});
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<__nv_bfloat16> h_ref(sz(k_rows, k_out));
      CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.ptr, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

      const std::vector<int> g_list = fast ? std::vector<int>{2} : std::vector<int>{2, 4};
      for (int g_cnt : g_list) {
        const int g_dim = (k_heads / g_cnt) * attn::head_dim;
        std::vector<__nv_bfloat16> h_got(sz(k_rows, k_out));
        std::vector<__nv_bfloat16> h_part(sz(k_rows, g_dim));
        std::array<std::vector<lora::Factors>, 3> br_s;
        const bool can_hoist = cb.fmt != linear::Format::nvfp4;
        const bool hoist_mid = can_hoist && cb.fmt == linear::Format::int8 && share_int8;
        auto run_groups = [&](nn::Ctx& c, bool copy_out) {
          nn::CodedTensor xq_full{};
          const __nv_bfloat16* mid_ptr = nullptr;
          if (can_hoist) {
            if (hoist_mid) {
              auto xq_ws = c.alloc_ws(
                  nn::detail::coded_bytes_for(full.format, full.path, linear::Input::plain, k_rows, k_in, full.w));
              auto mid_ws = c.alloc_ws(lora::down_packed_bytes(full.branch, k_rows));
              {
                auto ns = c.scope();
                xq_full = full.quantize_norm_into(c, norm1, h_t, 0, k_rows, xq_ws);
                if (!c.is_measuring())
                  lora::branch_down_packed(full.branch, xq_full.plain.data, k_rows, k_in,
                                           static_cast<__nv_bfloat16*>(mid_ws.data), stream);
                xq_full.plain = {};
              }
              static const __nv_bfloat16 k_measure_mid{};
              mid_ptr = c.is_measuring() ? &k_measure_mid
                                         : static_cast<const __nv_bfloat16*>(mid_ws.data);
            } else {
              xq_full = full.quantize_norm(c, norm1, h_t, 0, k_rows);
            }
          }
          const int k_chunk = (cb.fmt == linear::Format::bf16 || bspan[0].kind == lora::AdapterKind::kron) ? k_rows : 32;
          for (int g = 0; g < g_cnt; ++g) {
            const int h0 = g * (k_heads / g_cnt);
            model::QkvGroup group{};
            group.slice(full, h0 * attn::head_dim, g_dim, br_s);
            const bool shared = cb.fmt == linear::Format::int8 && share_int8;
            require(group.shared.empty() != shared, "wrong shared down dispatch");
            for (int r0 = 0; r0 < k_rows; r0 += k_chunk) {
              auto cs = c.scope();
              const int len = std::min(k_chunk, k_rows - r0);
              const auto parts = can_hoist ? group.forward(c, xq_full.slice(r0, len), mid_ptr, r0)
                                           : group.forward(c, full.quantize_norm(c, norm1, h_t, r0, len));
              if (copy_out) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int p = 0; p < 3; ++p) {
                  const int row0 = p * k_inner + h0 * attn::head_dim;
                  CUDA_CHECK(cudaMemcpy(h_part.data(), parts[p].data, sz(len, g_dim) * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToHost));
                  for (int r = 0; r < len; ++r) {
                    std::copy_n(h_part.data() + sz(r, g_dim), g_dim, h_got.data() + sz(r0 + r, k_out) + row0);
                  }
                }
              }
            }
          }
        };
        auto measure = nn::Ctx::measure();
        run_groups(measure, false);
        require(measure.total_bytes() <= scratch.capacity(), "grouped QKV scratch too large");
        auto c = nn::Ctx::over(scratch.at(0), measure.total_bytes(), stream);
        run_groups(c, true);
        const double err = test_gpu::rel_l2(h_got, h_ref);
        std::printf("  [PASS] linear_slice %s+%s G=%d -> rel_l2=%.9f\n", cb.name, bname, g_cnt, err);
        require(std::memcmp(h_got.data(), h_ref.data(), h_ref.size() * sizeof(__nv_bfloat16)) == 0,
                std::string("linear slice mismatch for ") + cb.name + "+" + bname);
      }
    }
  }
}

void check_attn_paths_and_caches(Rng& rng, const gpu::Facts& facts, cudaStream_t stream, int k_rows = 1280,
                                 int k_active = 1152, bool fast = false) {
  const int k_heads = fast ? 2 : 8;
  const int k_inner = k_heads * attn::head_dim;
  const int k_reuse = k_rows - k_active;
  constexpr int k_chunk = 128;

  const std::vector<__nv_bfloat16> h_qkv = test_gpu::rand_bf16(rng, sz(k_rows, 3 * k_inner), 0.35);
  const DeviceBuf<__nv_bfloat16> d_qkv(h_qkv);
  const DeviceBuf<__nv_bfloat16> d_qn(test_gpu::rand_bf16(rng, sz(attn::head_dim), 0.25));
  const DeviceBuf<__nv_bfloat16> d_kn(test_gpu::rand_bf16(rng, sz(attn::head_dim), 0.25));
  std::vector<__nv_bfloat16> h_rope(sz(k_rows, 3 * 16 * 4));
  for (std::size_t i = 0; i < h_rope.size(); ++i)
    h_rope[i] = __float2bfloat16(((i % 4) == 0 || (i % 4) == 3) ? 1.f : 0.f);
  const DeviceBuf<__nv_bfloat16> d_rope(h_rope);

  std::vector<std::int32_t> h_order(sz(k_heads, k_rows));
  for (int h = 0; h < k_heads; ++h)
    std::iota(h_order.begin() + sz(h, k_rows), h_order.begin() + sz(h + 1, k_rows), 0);
  const DeviceBuf<std::int32_t> d_order(h_order);

  const std::size_t stats_n = attn::chunked::stats_floats_per_slot(k_heads);
  DeviceBuf<float> d_stats_ref(stats_n), d_stats_grp(stats_n);
  DeviceBuf<float> d_vnext(sz(k_heads, attn::head_dim));
  DeviceBuf<__nv_bfloat16> d_out_ref(sz(k_rows, k_inner)), d_out_grp(sz(k_rows, k_inner));

  std::vector<attn::Path> paths;
  if (fast) {
    paths.push_back(attn::Path::mma_int8);
  } else {
    paths = {attn::Path::mma_int8_f16, attn::Path::mma_int8};
    if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);
    if (facts.has_fp4) paths.push_back(attn::Path::mma_fp4);
  }

  auto make_planar = [&](int g_heads, int h0) {
    const int g_dim = g_heads * attn::head_dim;
    std::vector<__nv_bfloat16> pq(sz(k_rows, g_dim)), pk(sz(k_rows, g_dim)), pv(sz(k_rows, g_dim));
    for (int r = 0; r < k_rows; ++r) {
      const __nv_bfloat16* row = h_qkv.data() + sz(r, 3 * k_inner);
      std::copy_n(row + h0 * attn::head_dim, g_dim, pq.data() + sz(r, g_dim));
      std::copy_n(row + k_inner + h0 * attn::head_dim, g_dim, pk.data() + sz(r, g_dim));
      std::copy_n(row + 2 * k_inner + h0 * attn::head_dim, g_dim, pv.data() + sz(r, g_dim));
    }
    return std::tuple{DeviceBuf<__nv_bfloat16>(pq), DeviceBuf<__nv_bfloat16>(pk), DeviceBuf<__nv_bfloat16>(pv)};
  };

  for (attn::Path path : paths) {
    const attn::Shape shape = attn::pick_shape(path, gpu::device(facts));
    const std::size_t ws_ref_b = attn::chunked::dense_workspace_bytes(path, k_rows, k_heads, false);
    DeviceBuf<std::byte> d_ws_ref(ws_ref_b);

    plan::ReuseCache rc_ref, rc_grp;
    DeviceBuf<std::byte> d_rslot_ref(plan::ReuseCache::slot_bytes(k_reuse, k_heads, attn::head_dim));
    DeviceBuf<std::byte> d_rslot_grp(plan::ReuseCache::slot_bytes(k_reuse, k_heads, attn::head_dim));
    rc_ref.prepare(1, k_reuse, k_heads, attn::head_dim, k_inner, d_rslot_ref.ptr, stream);
    rc_grp.prepare(1, k_reuse, k_heads, attn::head_dim, k_inner, d_rslot_grp.ptr, stream);

    const auto run_dense_pass = [&](int g_cnt, bool load_reuse, plan::ReuseCache& rc,
                                    DeviceBuf<__nv_bfloat16>& d_out, DeviceBuf<float>& d_stats) {
      const int g_heads = k_heads / g_cnt;
      const int g_dim = g_heads * attn::head_dim;
      const bool unaliased = g_cnt > 1;
      DeviceBuf<std::byte> d_ws(attn::chunked::dense_workspace_bytes(path, k_rows, g_heads, unaliased));
      __nv_bfloat16* reuse_dst = load_reuse ? nullptr : rc.acquire_store(0, stream);
      const __nv_bfloat16* reuse_src = load_reuse ? rc.acquire_load(0, stream) : nullptr;
      const int q_rows = load_reuse ? k_active : k_rows;
      for (int g = 0; g < g_cnt; ++g) {
        const int h0 = g * g_heads;
        auto [dq, dk, dv] = make_planar(g_heads, h0);
        float* k_mean = d_stats.ptr + std::size_t(h0) * attn::head_dim;
        float* v_peak = d_stats.ptr + std::size_t(k_heads) * attn::head_dim + std::size_t(h0) * attn::head_dim;
        float* v_next = d_vnext.ptr + std::size_t(h0) * attn::head_dim;
        const auto dctx = attn::chunked::dense_begin(
            path, k_rows, q_rows, g_heads, load_reuse, d_ws.ptr,
            d_order.ptr + std::size_t(h0) * k_rows, d_order.ptr + std::size_t(h0) * k_rows,
            d_qn.ptr, d_kn.ptr, d_rope.ptr, 1e-5f, d_out.ptr, k_mean, v_peak, v_next, stream,
            unaliased, k_heads, h0);
        for (int r0 = 0; r0 < q_rows; r0 += k_chunk) {
          const int len = std::min(k_chunk, q_rows - r0);
          const attn::chunked::QkvChunkView qv =
              g_cnt == 1 ? attn::chunked::QkvChunkView::interleaved(d_qkv.ptr + sz(r0, 3 * k_inner), k_heads)
                         : attn::chunked::QkvChunkView::planar(dq.ptr + sz(r0, g_dim), dk.ptr + sz(r0, g_dim),
                                                               dv.ptr + sz(r0, g_dim), g_heads);
          attn::chunked::dense_consume_chunk(dctx, qv, r0, len, stream);
          if (reuse_dst)
            attn::chunked::extract_reuse_kv_chunk(qv, d_kn.ptr, d_rope.ptr, 1e-5f, r0, len, k_active, k_rows,
                                                  g_heads, reuse_dst, stream, k_heads, h0);
        }
        if (reuse_src) attn::chunked::dense_consume_reuse_tail(dctx, reuse_src, stream);
        attn::chunked::dense_finish_and_run(dctx, shape, d_out.ptr + std::size_t(h0) * attn::head_dim, stream,
                                            k_heads);
      }
      if (reuse_dst) rc.commit_store(0, stream);
      if (reuse_src) rc.release_load(0, stream, false);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    const std::vector<int> groups_to_test = fast ? std::vector<int>{2} : std::vector<int>{2, 4};
    if (!fast || k_rows < 1000) {
      for (int g_cnt : groups_to_test) {
        run_dense_pass(1, false, rc_ref, d_out_ref, d_stats_ref);
        run_dense_pass(g_cnt, false, rc_grp, d_out_grp, d_stats_grp);
        const double e_store = test_gpu::rel_l2(d_out_grp.download(), d_out_ref.download());
        require(e_store == 0.0, "Dense store-step head_groups must be bit-exact");

        rc_ref.begin_load_step(stream);
        rc_grp.begin_load_step(stream);
        run_dense_pass(1, true, rc_ref, d_out_ref, d_stats_ref);
        run_dense_pass(g_cnt, true, rc_grp, d_out_grp, d_stats_grp);
        const double e_load = test_gpu::rel_l2(d_out_grp.download(sz(k_active, k_inner)),
                                               d_out_ref.download(sz(k_active, k_inner)));
        require(e_load == 0.0, "Dense reuse-load-step head_groups must be bit-exact");
        std::printf("  [PASS] Dense path=%d G=%d store=%.9f reuse_load=%.9f\n", int(path), g_cnt, e_store, e_load);
      }
    }

    if (path != attn::Path::mma_int8_f16 && k_active >= 1088) {
      const int k_video = k_active;
      const int k_samples = k_video / 64;
      std::vector<std::int32_t> h_qsamples(k_samples), h_slot(k_rows, -1);
      for (int i = 0; i < k_samples; ++i) {
        h_qsamples[i] = i * 64;
        h_slot[i * 64] = i;
      }
      const DeviceBuf<std::int32_t> d_qsamples(h_qsamples), d_slot(h_slot);
      DeviceBuf<std::int32_t> d_qperm_ref(sz(k_heads, k_video)), d_kperm_ref(sz(k_heads, k_video));
      DeviceBuf<std::int32_t> d_qperm_grp(sz(k_heads, k_video)), d_kperm_grp(sz(k_heads, k_video));
      plan::ReblockCache rb_ref, rb_grp;
      rb_ref.prepare(1, k_video, k_heads, true);
      rb_grp.prepare(1, k_video, k_heads, true);

      const auto run_spark_pass = [&](int g_cnt, bool odd, plan::ReblockCache& rb, DeviceBuf<std::int32_t>& d_qp,
                                      DeviceBuf<std::int32_t>& d_kp, DeviceBuf<__nv_bfloat16>& d_out,
                                      DeviceBuf<float>& d_stats) {
        const int g_heads = k_heads / g_cnt;
        const int g_dim = g_heads * attn::head_dim;
        const bool unaliased = g_cnt > 1;
        DeviceBuf<std::byte> d_ws(attn::chunked::spark_workspace_bytes(k_rows, k_video, g_heads, unaliased));
        if (odd) rb.load_async(0, 1, d_qp.ptr, stream);
        for (int g = 0; g < g_cnt; ++g) {
          const int h0 = g * g_heads;
          auto [dq, dk, dv] = make_planar(g_heads, h0);
          float* k_mean = d_stats.ptr + std::size_t(h0) * attn::head_dim;
          float* v_peak = d_stats.ptr + std::size_t(k_heads) * attn::head_dim + std::size_t(h0) * attn::head_dim;
          float* v_next = d_vnext.ptr + std::size_t(h0) * attn::head_dim;
          const auto sctx = attn::chunked::spark_begin(
              path, k_rows, k_rows, g_heads, k_video, 0.5f, odd, odd, d_ws.ptr, d_out.ptr,
              d_order.ptr + std::size_t(h0) * k_rows, d_qsamples.ptr, d_slot.ptr, k_samples,
              d_qp.ptr + std::size_t(h0) * k_video, d_qp.ptr + std::size_t(h0) * k_video,
              d_qn.ptr, d_kn.ptr, d_rope.ptr, 1e-5f, k_mean, v_peak, v_next, stream, unaliased, k_heads, h0);
          for (int r0 = 0; r0 < k_rows; r0 += k_chunk) {
            const int len = std::min(k_chunk, k_rows - r0);
            const attn::chunked::QkvChunkView qv =
                g_cnt == 1 ? attn::chunked::QkvChunkView::interleaved(d_qkv.ptr + sz(r0, 3 * k_inner), k_heads)
                           : attn::chunked::QkvChunkView::planar(dq.ptr + sz(r0, g_dim), dk.ptr + sz(r0, g_dim),
                                                                 dv.ptr + sz(r0, g_dim), g_heads);
            attn::chunked::spark_consume_chunk(sctx, qv, r0, len, stream);
          }
          if (!odd) attn::chunked::spark_even_reblock(sctx, stream);
          attn::chunked::spark_finish_and_run(sctx, d_out.ptr + std::size_t(h0) * attn::head_dim, stream, k_heads);
        }
        if (!odd) {
          rb.store_async(0, 0, d_qp.ptr, stream);
          rb.wait_d2h(stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
      };

      for (int g_cnt : groups_to_test) {
        run_spark_pass(1, false, rb_ref, d_qperm_ref, d_kperm_ref, d_out_ref, d_stats_ref);
        run_spark_pass(g_cnt, false, rb_grp, d_qperm_grp, d_kperm_grp, d_out_grp, d_stats_grp);
        std::vector<__nv_bfloat16> o1(sz(k_rows, k_inner)), o2(sz(k_rows, k_inner));
        CUDA_CHECK(cudaMemcpy(o1.data(), d_out_ref.ptr, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), d_out_grp.ptr, o2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const double e_even = test_gpu::rel_l2(o2, o1);
        require(e_even == 0.0, "Spark even-step head_groups must be bit-exact");

        run_spark_pass(1, true, rb_ref, d_qperm_ref, d_kperm_ref, d_out_ref, d_stats_ref);
        run_spark_pass(g_cnt, true, rb_grp, d_qperm_grp, d_kperm_grp, d_out_grp, d_stats_grp);
        CUDA_CHECK(cudaMemcpy(o1.data(), d_out_ref.ptr, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), d_out_grp.ptr, o2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const double e_odd = test_gpu::rel_l2(o2, o1);
        require(e_odd == 0.0, "Spark odd-step ReblockCache head_groups must be bit-exact");
        std::printf("  [PASS] Spark path=%d G=%d even=%.9f odd=%.9f\n", int(path), g_cnt, e_even, e_odd);
      }
    }
  }
}

void test_spark_cold_heterogeneous_v(const gpu::Facts& facts, cudaStream_t stream, bool fast = false) {
  Rng rng(45501);
  constexpr int k_rows = 1280;
  constexpr int k_video = 1088;
  constexpr int k_chunk = 320;
  constexpr int k_heads = 4;
  constexpr int k_inner = k_heads * attn::head_dim;
  constexpr int k_samples = k_video / attn::tile;
  constexpr float k_topk = 0.5f;

  std::vector<__nv_bfloat16> h_qkv = test_gpu::rand_bf16(rng, sz(k_rows, 3 * k_inner), 0.35);
  std::vector<float> expected_v_peak(sz(k_heads, attn::head_dim), 0.f);
  for (int r = 0; r < k_rows; ++r) {
    const int chunk_id = r / k_chunk;
    const float base_scale = chunk_id == 0 ? 0.05f : (chunk_id == 1 ? 5.0f : 1.0f);
    __nv_bfloat16* v_row = h_qkv.data() + sz(r, 3 * k_inner) + 2 * k_inner;
    for (int h = 0; h < k_heads; ++h) {
      for (int d = 0; d < attn::head_dim; ++d) {
        const float ch_mult = (chunk_id == 1 && (d % 16 == 0)) ? 20.0f : 1.0f;
        const float raw = __bfloat162float(v_row[h * attn::head_dim + d]);
        const __nv_bfloat16 val = __float2bfloat16(raw * (base_scale * ch_mult / 0.35f));
        v_row[h * attn::head_dim + d] = val;
        float& pk = expected_v_peak[sz(h, attn::head_dim) + d];
        pk = std::max(pk, std::fabs(__bfloat162float(val)));
      }
    }
  }

  const DeviceBuf<__nv_bfloat16> d_qkv(h_qkv);
  const DeviceBuf<__nv_bfloat16> d_qn(test_gpu::rand_bf16(rng, sz(attn::head_dim), 0.25));
  const DeviceBuf<__nv_bfloat16> d_kn(test_gpu::rand_bf16(rng, sz(attn::head_dim), 0.25));
  std::vector<__nv_bfloat16> h_rope(sz(k_rows, 3 * 16 * 4));
  for (std::size_t i = 0; i < h_rope.size(); ++i)
    h_rope[i] = __float2bfloat16(((i % 4) == 0 || (i % 4) == 3) ? 1.f : 0.f);
  const DeviceBuf<__nv_bfloat16> d_rope(h_rope);

  std::vector<std::int32_t> h_order(sz(k_heads, k_rows));
  for (int h = 0; h < k_heads; ++h)
    std::iota(h_order.begin() + sz(h, k_rows), h_order.begin() + sz(h + 1, k_rows), 0);
  const DeviceBuf<std::int32_t> d_order(h_order);

  std::vector<std::int32_t> h_qsamples(k_samples), h_slot(k_rows, -1);
  for (int i = 0; i < k_samples; ++i) {
    h_qsamples[i] = i * attn::tile;
    h_slot[i * attn::tile] = i;
  }
  const DeviceBuf<std::int32_t> d_qsamples(h_qsamples), d_slot(h_slot);

  auto make_planar = [&](int g_heads, int h0) {
    const int g_dim = g_heads * attn::head_dim;
    std::vector<__nv_bfloat16> pq(sz(k_rows, g_dim)), pk(sz(k_rows, g_dim)), pv(sz(k_rows, g_dim));
    for (int r = 0; r < k_rows; ++r) {
      const __nv_bfloat16* row = h_qkv.data() + sz(r, 3 * k_inner);
      std::copy_n(row + h0 * attn::head_dim, g_dim, pq.data() + sz(r, g_dim));
      std::copy_n(row + k_inner + h0 * attn::head_dim, g_dim, pk.data() + sz(r, g_dim));
      std::copy_n(row + 2 * k_inner + h0 * attn::head_dim, g_dim, pv.data() + sz(r, g_dim));
    }
    return std::tuple{DeviceBuf<__nv_bfloat16>(pq), DeviceBuf<__nv_bfloat16>(pk), DeviceBuf<__nv_bfloat16>(pv)};
  };

  std::vector<attn::Path> paths = {attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);
  const std::vector<int> g_list = fast ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4};

  const std::size_t stats_n = attn::chunked::stats_floats_per_slot(k_heads);
  DeviceBuf<float> d_stats(stats_n), d_vnext(sz(k_heads, attn::head_dim));
  DeviceBuf<std::int32_t> d_perm(sz(k_heads, k_video));
  DeviceBuf<__nv_bfloat16> d_out_ref(sz(k_rows, k_inner)), d_out_g1(sz(k_rows, k_inner)), d_out(sz(k_rows, k_inner));

  for (attn::Path path : paths) {
    const DeviceBuf<std::byte> d_ws_ref(attn::spark_bytes(k_rows, k_heads));
    for (bool odd_cached : {false, true}) {
      for (int g_cnt : g_list) {
        const int g_heads = k_heads / g_cnt;
        const int g_dim = g_heads * attn::head_dim;
        const bool unaliased = g_cnt > 1;
        DeviceBuf<std::byte> d_ws(attn::chunked::spark_workspace_bytes(k_rows, k_video, g_heads, unaliased));
        CUDA_CHECK(cudaMemsetAsync(d_stats.ptr, 0, stats_n * sizeof(float), stream));
        for (int g = 0; g < g_cnt; ++g) {
          const int h0 = g * g_heads;
          auto [dq, dk, dv] = make_planar(g_heads, h0);
          float* k_mean = d_stats.ptr + std::size_t(h0) * attn::head_dim;
          float* v_peak = d_stats.ptr + std::size_t(k_heads) * attn::head_dim + std::size_t(h0) * attn::head_dim;
          float* v_next = d_vnext.ptr + std::size_t(h0) * attn::head_dim;
          const auto sctx = attn::chunked::spark_begin(
              path, k_rows, k_rows, g_heads, k_video, k_topk, odd_cached, /*has_lagged=*/false, d_ws.ptr, d_out.ptr,
              d_order.ptr + std::size_t(h0) * k_rows, d_qsamples.ptr, d_slot.ptr, k_samples,
              d_perm.ptr + std::size_t(h0) * k_video, d_perm.ptr + std::size_t(h0) * k_video,
              d_qn.ptr, d_kn.ptr, d_rope.ptr, 1e-5f, k_mean, v_peak, v_next, stream, unaliased, k_heads, h0);
          for (int r0 = 0; r0 < k_rows; r0 += k_chunk) {
            const int len = std::min(k_chunk, k_rows - r0);
            const attn::chunked::QkvChunkView qv =
                g_cnt == 1 ? attn::chunked::QkvChunkView::interleaved(d_qkv.ptr + sz(r0, 3 * k_inner), k_heads)
                           : attn::chunked::QkvChunkView::planar(dq.ptr + sz(r0, g_dim), dk.ptr + sz(r0, g_dim),
                                                                 dv.ptr + sz(r0, g_dim), g_heads);
            attn::chunked::spark_consume_chunk(sctx, qv, r0, len, stream);
          }
          if (!odd_cached) attn::chunked::spark_even_reblock(sctx, stream);
          attn::chunked::spark_finish_and_run(sctx, d_out.ptr + std::size_t(h0) * attn::head_dim, stream, k_heads);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (!odd_cached && g_cnt == 1) {
          const attn::Source src{
              .q = d_qkv.ptr, .k = d_qkv.ptr + k_inner, .v = d_qkv.ptr + 2 * k_inner,
              .row_stride = 3 * k_inner, .head_stride = attn::head_dim, .input = attn::Input::qkv,
              .q_norm = d_qn.ptr, .k_norm = d_kn.ptr, .rope = d_rope.ptr, .eps = 1e-5f, .queries = k_rows,
          };
          const attn::SparkArgs sa{
              .rows = k_rows, .heads = k_heads, .video_tokens = k_video, .topk = k_topk,
              .query_permutation = d_perm.ptr, .key_permutation = d_perm.ptr,
          };
          attn::spark::run_spark_ordered(src, sa, d_order.ptr, d_ws_ref.ptr, d_out_ref.ptr, path, stream);
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        const auto got = d_out.download();
        const auto ref = d_out_ref.download();
        const double err = test_gpu::rel_l2(got, ref);
        const auto got_stats = d_stats.download();
        const float* got_vpeak = got_stats.data() + sz(k_heads, attn::head_dim);
        double max_vp_err = 0.0;
        for (std::size_t i = 0; i < expected_v_peak.size(); ++i)
          max_vp_err = std::max(max_vp_err, std::fabs(double(got_vpeak[i]) - double(expected_v_peak[i])));
        std::printf("  Spark cold heterogeneous V: path=%d odd=%d G=%d rel_l2=%.6f vpeak_err=%.6f\n",
                    int(path), int(odd_cached), g_cnt, err, max_vp_err);
        require(max_vp_err < 1e-4, "cold Spark must record exact full-sequence V peak across all chunks");
        require(err < 0.03, "cold Spark heterogeneous V must match non-chunked Spark (no chunk-0 V clipping)");
        if (g_cnt == 1) {
          CUDA_CHECK(cudaMemcpy(d_out_g1.ptr, d_out.ptr, sz(k_rows, k_inner) * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice));
        } else {
          const double grp_err = test_gpu::rel_l2(got, d_out_g1.download());
          require(grp_err == 0.0, "cold Spark head_groups must be bit-exact with G=1");
        }
      }
    }
  }
}

void test_dense_full_k_mean_and_int8_tile_vpeak(const gpu::Facts& facts, cudaStream_t stream) {
  Rng rng(45502);
  constexpr int k_rows = 1280;
  constexpr int k_chunk = 320;
  constexpr int k_heads = 4;
  constexpr int k_inner = k_heads * attn::head_dim;

  auto make_step_qkv = [&](float k_bias_c0, float k_bias_rest, float v_outlier_c0, float v_rest) {
    std::vector<__nv_bfloat16> qkv = test_gpu::rand_bf16(rng, sz(k_rows, 3 * k_inner), 0.35);
    for (int r = 0; r < k_rows; ++r) {
      const bool in_c0 = r < k_chunk;
      __nv_bfloat16* k_row = qkv.data() + sz(r, 3 * k_inner) + k_inner;
      __nv_bfloat16* v_row = qkv.data() + sz(r, 3 * k_inner) + 2 * k_inner;
      const float kb = in_c0 ? k_bias_c0 : k_bias_rest;
      const float vs = (r == 0) ? v_outlier_c0 : (in_c0 ? 0.5f : v_rest);
      for (int i = 0; i < k_inner; ++i) {
        k_row[i] = __float2bfloat16(__bfloat162float(k_row[i]) * 0.25f + kb);
        v_row[i] = __float2bfloat16(__bfloat162float(v_row[i]) * (vs / 0.35f));
      }
    }
    return qkv;
  };

  const std::vector<__nv_bfloat16> h_qkv0 = make_step_qkv(0.1f, 4.0f, 50.0f, 0.1f);
  const std::vector<__nv_bfloat16> h_qkv1 = make_step_qkv(0.1f, -3.5f, 50.0f, 0.1f);
  const DeviceBuf<__nv_bfloat16> d_qkv0(h_qkv0), d_qkv1(h_qkv1);
  const std::vector<__nv_bfloat16> h_ones(attn::head_dim, __float2bfloat16(1.f));
  const DeviceBuf<__nv_bfloat16> d_qn(h_ones), d_kn(h_ones);
  std::vector<__nv_bfloat16> h_rope(sz(k_rows, 3 * 16 * 4));
  for (std::size_t i = 0; i < h_rope.size(); ++i)
    h_rope[i] = __float2bfloat16(((i % 4) == 0 || (i % 4) == 3) ? 1.f : 0.f);
  const DeviceBuf<__nv_bfloat16> d_rope(h_rope);

  std::vector<std::int32_t> h_order(sz(k_heads, k_rows));
  for (int h = 0; h < k_heads; ++h)
    std::iota(h_order.begin() + sz(h, k_rows), h_order.begin() + sz(h + 1, k_rows), 0);
  const DeviceBuf<std::int32_t> d_order(h_order);

  auto expected_k_mean = [&](const std::vector<__nv_bfloat16>& qkv) {
    std::vector<double> sum(sz(k_heads, attn::head_dim), 0.0);
    for (int r = 0; r < k_rows; ++r) {
      const __nv_bfloat16* kr = qkv.data() + sz(r, 3 * k_inner) + k_inner;
      for (int h = 0; h < k_heads; ++h) {
        double ss = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          const double v = double(__bfloat162float(kr[h * attn::head_dim + d]));
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(attn::head_dim) + 1e-5);
        for (int d = 0; d < attn::head_dim; ++d)
          sum[sz(h, attn::head_dim) + d] += double(__bfloat162float(kr[h * attn::head_dim + d])) * inv;
      }
    }
    std::vector<float> out(sum.size());
    for (std::size_t i = 0; i < sum.size(); ++i) out[i] = float(sum[i] / double(k_rows));
    return out;
  };
  const std::vector<float> km0_ref = expected_k_mean(h_qkv0);
  const std::vector<float> km1_ref = expected_k_mean(h_qkv1);

  const attn::Path path = attn::Path::mma_int8;
  const attn::Shape shape = attn::pick_shape(path, gpu::device(facts));
  const std::size_t stats_n = attn::chunked::stats_floats_per_slot(k_heads);
  DeviceBuf<float> d_stats(stats_n), d_vnext(sz(k_heads, attn::head_dim));
  DeviceBuf<__nv_bfloat16> d_out(sz(k_rows, k_inner)), d_out_ref(sz(k_rows, k_inner));
  DeviceBuf<std::byte> d_ws(attn::chunked::dense_workspace_bytes(path, k_rows, k_heads, false));
  DeviceBuf<std::byte> d_ws_ref(attn::dense_bytes(path, k_rows, k_heads));

  auto run_chunked = [&](const DeviceBuf<__nv_bfloat16>& d_qkv, bool has_lagged) {
    float* k_mean = d_stats.ptr;
    float* v_peak = d_stats.ptr + sz(k_heads, attn::head_dim);
    const auto dctx = attn::chunked::dense_begin(
        path, k_rows, k_rows, k_heads, has_lagged, d_ws.ptr, d_order.ptr, d_order.ptr, d_qn.ptr, d_kn.ptr,
        d_rope.ptr, 1e-5f, d_out.ptr, k_mean, v_peak, d_vnext.ptr, stream, false, k_heads, 0);
    for (int r0 = 0; r0 < k_rows; r0 += k_chunk) {
      const auto qv = attn::chunked::QkvChunkView::interleaved(d_qkv.ptr + sz(r0, 3 * k_inner), k_heads);
      attn::chunked::dense_consume_chunk(dctx, qv, r0, std::min(k_chunk, k_rows - r0), stream);
    }
    attn::chunked::dense_finish_and_run(dctx, shape, d_out.ptr, stream, k_heads);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
  };

  run_chunked(d_qkv0, false);
  const auto st0 = d_stats.download();
  const double km0_err = max_abs(st0, km0_ref);

  run_chunked(d_qkv1, true);
  const auto st1 = d_stats.download();
  const double km1_err = max_abs(st1, km1_ref);

  const attn::Source src1{
      .q = d_qkv1.ptr, .k = d_qkv1.ptr + k_inner, .v = d_qkv1.ptr + 2 * k_inner,
      .row_stride = 3 * k_inner, .head_stride = attn::head_dim, .input = attn::Input::qkv,
      .q_norm = d_qn.ptr, .k_norm = d_kn.ptr, .rope = d_rope.ptr, .eps = 1e-5f, .queries = k_rows,
  };
  const attn::DenseOperands ops_ref = attn::carve_dense(path, d_ws_ref.ptr, k_rows, k_heads);
  attn::prepare_dense(path, src1, d_order.ptr, k_rows, k_heads, ops_ref, stream);
  attn::run_dense(path, src1, d_order.ptr, k_rows, k_heads, ops_ref, shape, d_out_ref.ptr, stream, k_heads);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto got1 = d_out.download();
  const auto ref1 = d_out_ref.download();
  const std::vector<__nv_bfloat16> got_rest(got1.begin() + sz(k_chunk, k_inner), got1.end());
  const std::vector<__nv_bfloat16> ref_rest(ref1.begin() + sz(k_chunk, k_inner), ref1.end());
  const double tile_v_err = test_gpu::rel_l2(got_rest, ref_rest);
  std::printf("  Dense full k_mean & int8 per-tile V: km0_err=%.6f km1_err=%.6f step1_video_rel_l2=%.6f\n",
              km0_err, km1_err, tile_v_err);
  require(km0_err < 1e-3, "Dense step 0 must save full-sequence k_mean (not chunk-0 only)");
  require(km1_err < 1e-3, "Dense step 1 must refresh full-sequence k_mean (not freeze step 0)");
  require(tile_v_err < 0.02, "Dense mma_int8 step 1+ must preserve per-tile V precision under chunk-0 outlier");
}

}

int main(int argc, char** argv) {
  return test_gpu::run("head_group_attn", [&] {
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    const gpu::Facts facts = gpu::read(0);
    auto stream = gpu::Stream::create(false, true);
    Rng rng(1337);
    check_lokr_slicing_rules();
    check_partial_lokr_scratch();
    check_linear_slice_parity(rng, facts, stream, fast);
    test_gpu::VramScope vram;
    if (fast) {
      check_attn_paths_and_caches(rng, facts, stream, 256, 192, true);
      check_attn_paths_and_caches(rng, facts, stream, 1216, 1152, true);
    } else {
      check_attn_paths_and_caches(rng, facts, stream, 1280, 1152, false);
      check_attn_paths_and_caches(rng, facts, stream, 1293, 1152, false);
    }
    test_spark_cold_heterogeneous_v(facts, stream, fast);
    test_dense_full_k_mean_and_int8_tile_vpeak(facts, stream);
    if (!fast) vram.check_clean("head_group_attn");
  });
}
