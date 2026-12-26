#include "models/seedvr2/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/seedvr2/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

constexpr int k_default_mlp_chunk = 8192;

std::array<__nv_bfloat16, k_sinusoidal_dim> build_sinusoidal_256(float timestep) noexcept {
  std::array<__nv_bfloat16, k_sinusoidal_dim> out{};
  constexpr int k_half = k_sinusoidal_dim / 2;
  const double log_max = std::log(10000.0);
  for (int i = 0; i < k_half; ++i) {
    const double freq = std::exp(-log_max * double(i) / double(k_half));
    const double arg = double(timestep) * freq;
    out[static_cast<std::size_t>(i)] = __float2bfloat16_rn(static_cast<float>(std::sin(arg)));
    out[static_cast<std::size_t>(k_half + i)] = __float2bfloat16_rn(static_cast<float>(std::cos(arg)));
  }
  return out;
}

nn::Linear make_branch_linear(const std::byte* base, std::size_t w_off, std::size_t sc_off, std::size_t b_off,
                              bool has_bias, int rows, int cols, linear::Format fmt, int chunk_rows) noexcept {
  nn::Linear l{};
  l.format = fmt;
  l.w.codes = const_cast<std::byte*>(base + w_off);
  l.w.scale = (fmt == linear::Format::int8) ? const_cast<float*>(reinterpret_cast<const float*>(base + sc_off)) : nullptr;
  l.w.bias = has_bias ? reinterpret_cast<const __nv_bfloat16*>(base + b_off) : nullptr;
  l.w.rows = rows;
  l.w.cols = cols;
  l.chunk_rows = chunk_rows;
  return l;
}

void upload_window_plan(const WindowPlan& plan, WindowGpu& dst, cudaStream_t stream) {
  Bump m{};
  (void)m.alloc<WindowRowMeta>(plan.row_meta.size());
  (void)m.alloc<std::int32_t>(plan.cu_seqlens.size());
  (void)m.alloc<std::int32_t>(plan.vid_scatter_src.size());
  (void)m.alloc<std::int32_t>(plan.txt_win_offsets.size());

  dst.buf.resize(m.bytes());
  Bump b = Bump::over(dst.buf.at(0), dst.buf.capacity());
  auto* rm = b.alloc<WindowRowMeta>(plan.row_meta.size());
  auto* cu = b.alloc<std::int32_t>(plan.cu_seqlens.size());
  auto* vs = b.alloc<std::int32_t>(plan.vid_scatter_src.size());
  auto* to = b.alloc<std::int32_t>(plan.txt_win_offsets.size());

  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(rm, plan.row_meta.data(), plan.row_meta.size() * sizeof(WindowRowMeta),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cu, plan.cu_seqlens.data(), plan.cu_seqlens.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(vs, plan.vid_scatter_src.data(), plan.vid_scatter_src.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(to, plan.txt_win_offsets.data(), plan.txt_win_offsets.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
  }
  dst.num_windows = plan.num_windows;
  dst.total_rows = plan.total_rows;
  dst.row_meta = rm;
  dst.cu_seqlens = cu;
  dst.vid_scatter_src = vs;
  dst.txt_win_offsets = to;
}

}

SeedVr2Dit::~SeedVr2Dit() noexcept { release_vram(); }

bool SeedVr2Dit::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  step_stage_.reset();
  scratch_.release();
  ring_arena_.release();
  win_even_.buf.release();
  win_odd_.buf.release();
  cached_win_t_ = cached_win_h_ = cached_win_w_ = cached_win_txt_ = 0;
  if (loaded_ && !parked_) {
    const bool was_mapped = !heap_.is_parked();
    heap_.park(stream, HostPin::unpinned);
    parked_ = true;
    return was_mapped;
  }
  return false;
}

void SeedVr2Dit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  clear_graph_cache();
  step_stage_.reset();
  scratch_.release();
  ring_arena_.release();
  win_even_.buf.release();
  win_odd_.buf.release();
  step_arena_.release();
  fixed_arena_.release();
  heap_.reset_nothrow();
  blocks_.clear();
  ring_pieces_ = {};
  fixed_ = {};
  resident_blocks_ = 0;
  ring_slots_ = 0;
  cached_win_t_ = cached_win_h_ = cached_win_w_ = cached_win_txt_ = 0;
  loaded_ = false;
  parked_ = false;
  host_pin_degraded_ = false;
  single_ring_slot_ = false;
}

void SeedVr2Dit::ensure_restored(cudaStream_t stream) {
  if (!parked_ && (resident_blocks_ == 0 || !heap_.is_parked())) return;
  clear_graph_cache();
  quant::restore_block_heap(heap_, ring_arena_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_slots_,
                            ring_pieces_, stream);
  parked_ = false;
  weights_hash_ = quant::hash_weights_fnv1a({static_cast<std::uint64_t>(arch_.depth),
                                             static_cast<std::uint64_t>(arch_.dim),
                                             static_cast<std::uint64_t>(arch_.mm_layers),
                                             static_cast<std::uint64_t>(arch_.weight_format),
                                             reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                             heap_.base_address(), static_cast<std::uint64_t>(resident_blocks_)});
}

void SeedVr2Dit::ensure_scratch(std::size_t bytes) {
  if (bytes <= scratch_.capacity()) return;
  scratch_.resize(bytes);
  clear_graph_cache();
}

void SeedVr2Dit::prepare_windows(int t_lat, int h_lat, int w_lat, int txt_len, cudaStream_t stream) {
  if (cached_win_t_ == t_lat && cached_win_h_ == h_lat && cached_win_w_ == w_lat && cached_win_txt_ == txt_len) return;
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const WindowPlan even_p = build_window_plan(t_lat, hp, wp, txt_len, false);
  const WindowPlan odd_p = build_window_plan(t_lat, hp, wp, txt_len, true);
  upload_window_plan(even_p, win_even_, stream);
  upload_window_plan(odd_p, win_odd_, stream);

  const norm::Range vr{0, t_lat * hp * wp, 0};
  const norm::Range tr{0, txt_len, 0};
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(vid_range_dev_, &vr, sizeof(vr), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(txt_range_dev_, &tr, sizeof(tr), cudaMemcpyHostToDevice, stream));
  }
  cached_win_t_ = t_lat;
  cached_win_h_ = h_lat;
  cached_win_w_ = w_lat;
  cached_win_txt_ = txt_len;
}

void SeedVr2Dit::stage_all_resident_mods(cudaStream_t stream) {
  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  const std::size_t branch_stride = std::size_t(6) * arch_.dim;
  for (int i = 0; i < resident_blocks_; ++i) {
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    const std::byte* bptr = hbase + blk.heap_offset;
    float* dst_vid = mod_staging_dev_ + std::size_t(2 * i) * branch_stride;
    ops::stage_ada_single(
        emb_6d_dev_, reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.attn_shift),
        reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.attn_scale),
        reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.attn_gate),
        reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.mlp_shift),
        reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.mlp_scale),
        reinterpret_cast<const __nv_bfloat16*>(bptr + blk.vid.mlp_gate), dst_vid, arch_.dim, stream);
    if (!blk.shared) {
      float* dst_txt = mod_staging_dev_ + std::size_t(2 * i + 1) * branch_stride;
      ops::stage_ada_single(
          emb_6d_dev_, reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.attn_shift),
          reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.attn_scale),
          reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.attn_gate),
          reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.mlp_shift),
          reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.mlp_scale),
          reinterpret_cast<const __nv_bfloat16*>(bptr + blk.txt.mlp_gate), dst_txt, arch_.dim, stream);
    }
  }
  if (arch_.has_vid_out_norm) {
    ops::stage_vid_out_ada(emb_6d_dev_, fixed_.vid_out_shift, fixed_.vid_out_scale, vid_out_shift_dev_,
                           vid_out_scale_dev_, arch_.dim, stream);
  }
}

void SeedVr2Dit::run_block(nn::Ctx& ctx, int blk_idx, const std::byte* blk_base, const float* mod_vid,
                           const float* mod_txt, nn::Tensor<__nv_bfloat16> vid, nn::Tensor<__nv_bfloat16> txt,
                           const WindowGpu& win, int txt_len, int mlp_chunk, bool is_final_block) {
  auto sc = ctx.scope();
  const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
  const BranchOffsets& bv = blk.vid;
  const BranchOffsets& bt = blk.shared ? blk.vid : blk.txt;
  const float* mv = mod_vid;
  const float* mt = blk.shared ? mod_vid : mod_txt;
  const int d = arch_.dim;
  const linear::Format fmt = arch_.weight_format;

  nn::AdaNorm vid_attn_norm{fixed_.ones, k_norm_eps, mv + 0 * d, mv + 1 * d, 0, vid_range_dev_, 1, false, std::nullopt,
                            nullptr};
  nn::AdaNorm txt_attn_norm{fixed_.ones, k_norm_eps, mt + 0 * d, mt + 1 * d, 0, txt_range_dev_, 1, false, std::nullopt,
                            nullptr};

  const nn::Linear qkv_v = make_branch_linear(blk_base, bv.qkv_w, bv.qkv_scale, 0, false, 3 * d, d, fmt, mlp_chunk);
  const nn::Linear qkv_t = make_branch_linear(blk_base, bt.qkv_w, bt.qkv_scale, 0, false, 3 * d, d, fmt, mlp_chunk);

  auto vid_qkv = ctx.alloc<__nv_bfloat16>(vid.rows, 3 * d);
  auto txt_qkv = ctx.alloc<__nv_bfloat16>(txt.rows, 3 * d);
  qkv_v.forward(ctx, vid_attn_norm, vid, vid_qkv);
  if (blk.last_vid_only) {
    auto txt_normed = ctx.alloc<__nv_bfloat16>(txt.rows, d);
    nn::RmsNorm<__nv_bfloat16>{fixed_.ones, k_norm_eps}.forward(ctx, txt, txt_normed);
    qkv_t.forward(ctx, txt_normed, txt_qkv);
  } else {
    qkv_t.forward(ctx, txt_attn_norm, txt, txt_qkv);
  }

  auto qkv_win = ctx.alloc<__nv_bfloat16>(win.total_rows, 3 * d);
  auto out_win = ctx.alloc<__nv_bfloat16>(win.total_rows, d);
  if (!ctx.is_measuring()) {
    ops::pack_window_qkv(vid_qkv.data, txt_qkv.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + bv.norm_q),
                         reinterpret_cast<const __nv_bfloat16*>(blk_base + bv.norm_k),
                         reinterpret_cast<const __nv_bfloat16*>(blk_base + bt.norm_q),
                         reinterpret_cast<const __nv_bfloat16*>(blk_base + bt.norm_k), fixed_.rope_freqs, win.row_meta,
                         qkv_win.data, win.total_rows, arch_.heads, arch_.head_dim, arch_.rope_freqs_per_axis, txt_len,
                         k_norm_eps, arch_.rope_kind, ctx.stream);
  }
  nn::attend(ctx, nn::packed_qkv(qkv_win, out_win, arch_.heads, arch_.heads, arch_.head_dim)
                      .with_segments(win.cu_seqlens, win.num_windows));

  auto vid_attn_out = ctx.alloc<__nv_bfloat16>(vid.rows, d);
  nn::Tensor<__nv_bfloat16> txt_attn_out{};
  if (!is_final_block) txt_attn_out = ctx.alloc<__nv_bfloat16>(txt.rows, d);
  if (!ctx.is_measuring()) {
    ops::unpack_window_out(out_win.data, win.vid_scatter_src, win.txt_win_offsets, vid_attn_out.data,
                           is_final_block ? nullptr : txt_attn_out.data, vid.rows, txt.rows, win.num_windows, d,
                           ctx.stream);
  }

  const nn::Linear out_v =
      make_branch_linear(blk_base, bv.out_w, bv.out_scale, bv.out_bias, true, d, d, fmt, mlp_chunk);
  out_v.add_to(ctx, vid_attn_out, nn::Gate::ranged(vid, mv + 2 * d, 0, vid_range_dev_, 1));
  if (!is_final_block) {
    const nn::Linear out_t =
        make_branch_linear(blk_base, bt.out_w, bt.out_scale, bt.out_bias, true, d, d, fmt, mlp_chunk);
    out_t.add_to(ctx, txt_attn_out, nn::Gate::ranged(txt, mt + 2 * d, 0, txt_range_dev_, 1));
  }

  const int fc1_rows = (arch_.mlp_kind == MlpKind::swiglu) ? (2 * arch_.mlp_hidden) : arch_.mlp_hidden;
  const nn::Activation act = (arch_.mlp_kind == MlpKind::swiglu) ? nn::Activation::swiglu : nn::Activation::gelu_tanh;

  nn::Mlp mlp_v{
      make_branch_linear(blk_base, bv.fc1_w, bv.fc1_scale, bv.fc1_bias, bv.has_mlp_bias, fc1_rows, d, fmt, mlp_chunk),
      make_branch_linear(blk_base, bv.fc2_w, bv.fc2_scale, bv.fc2_bias, bv.has_mlp_bias, d, arch_.mlp_hidden, fmt,
                         mlp_chunk),
      act,
      mlp_chunk,
      0,
      true,
  };
  nn::AdaNorm vid_mlp_norm{fixed_.ones, k_norm_eps, mv + 3 * d, mv + 4 * d, 0, vid_range_dev_, 1, false, std::nullopt,
                           nullptr};
  mlp_v.add_to(ctx, vid_mlp_norm, nn::Gate::ranged(vid, mv + 5 * d, 0, vid_range_dev_, 1));

  if (!is_final_block) {
    nn::Mlp mlp_t{
        make_branch_linear(blk_base, bt.fc1_w, bt.fc1_scale, bt.fc1_bias, bt.has_mlp_bias, fc1_rows, d, fmt, mlp_chunk),
        make_branch_linear(blk_base, bt.fc2_w, bt.fc2_scale, bt.fc2_bias, bt.has_mlp_bias, d, arch_.mlp_hidden, fmt,
                           mlp_chunk),
        act,
        mlp_chunk,
        0,
        true,
    };
    nn::AdaNorm txt_mlp_norm{fixed_.ones, k_norm_eps, mt + 3 * d, mt + 4 * d, 0, txt_range_dev_, 1, false, std::nullopt,
                             nullptr};
    mlp_t.add_to(ctx, txt_mlp_norm, nn::Gate::ranged(txt, mt + 5 * d, 0, txt_range_dev_, 1));
  }
}

void SeedVr2Dit::run_body(const float* x_cthw_dev, const float* cond_cthw_dev, float* v_out_cthw_dev,
                          const __nv_bfloat16* txt_src, int t_lat, int h_lat, int w_lat, int txt_len, int mlp_chunk,
                          bool all_resident, cudaStream_t stream, void (*on_block)(void* ctx, int block, int total),
                          void* on_block_ctx) {
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  const int vid_rows = t_lat * (h_lat / 2) * (w_lat / 2);
  const int d = arch_.dim;

  auto vid = ctx.alloc<__nv_bfloat16>(vid_rows, d);
  auto txt = ctx.alloc<__nv_bfloat16>(txt_len, d);
  {
    auto sc = ctx.scope();
    auto vid_patch = ctx.alloc<__nv_bfloat16>(vid_rows, k_vid_in_patch_cols);
    ops::patchify_33ch(x_cthw_dev, cond_cthw_dev, vid_patch.data, t_lat, h_lat, w_lat, stream);
    fixed_.vid_in.forward(ctx, vid_patch, vid);
    fixed_.txt_in.forward(ctx, nn::Tensor<const __nv_bfloat16>{txt_src, txt_len, k_txt_in_dim}, txt);
  }

  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  const std::size_t branch_stride = std::size_t(6) * d;

  std::unique_ptr<Ring> ring;
  if (!all_resident) {
    ring = std::make_unique<Ring>(ring_pieces_, ring_slots_, ring_arena_.at(0), stream, heap_.stream_uploader());
    ring->prefetch();
  }

  for (int i = 0; i < arch_.depth; ++i) {
    if (!all_resident) throw_if_cancelled(cancel_flag_);
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    const WindowGpu& win = ((i & 1) == 0) ? win_even_ : win_odd_;
    const bool is_final = (i == arch_.depth - 1);
    float* mod_vid = mod_staging_dev_ + std::size_t(2 * i) * branch_stride;
    float* mod_txt = mod_staging_dev_ + std::size_t(2 * i + 1) * branch_stride;

    if (i < resident_blocks_) {
      run_block(ctx, i, hbase + blk.heap_offset, mod_vid, mod_txt, vid, txt, win, txt_len, mlp_chunk, is_final);
    } else {
      auto guard = ring->lease(i - resident_blocks_);
      const std::byte* slot_ptr = guard.ptr;
      if (!blk.f16_ranges.empty()) {
        quant::cast_f16_ranges(blk.f16_ranges, const_cast<std::byte*>(slot_ptr), stream);
      }
      ops::stage_ada_single(
          emb_6d_dev_, reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.attn_shift),
          reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.attn_scale),
          reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.attn_gate),
          reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.mlp_shift),
          reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.mlp_scale),
          reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.vid.mlp_gate), mod_vid, d, stream);
      if (!blk.shared) {
        ops::stage_ada_single(
            emb_6d_dev_, reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.attn_shift),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.attn_scale),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.attn_gate),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.mlp_shift),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.mlp_scale),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.txt.mlp_gate), mod_txt, d, stream);
      }
      run_block(ctx, i, slot_ptr, mod_vid, mod_txt, vid, txt, win, txt_len, mlp_chunk, is_final);
    }
    if (on_block && !all_resident) on_block(on_block_ctx, i + 1, arch_.depth);
  }

  auto vid_out_tok = ctx.alloc<__nv_bfloat16>(vid_rows, k_vid_out_patch_rows);
  if (arch_.has_vid_out_norm) {
    if (!all_resident) {
      ops::stage_vid_out_ada(emb_6d_dev_, fixed_.vid_out_shift, fixed_.vid_out_scale, vid_out_shift_dev_,
                             vid_out_scale_dev_, d, stream);
    }
    nn::AdaNorm out_ada{fixed_.vid_out_norm, k_norm_eps, vid_out_shift_dev_, vid_out_scale_dev_, 0, vid_range_dev_, 1,
                        false, std::nullopt, nullptr};
    fixed_.vid_out.forward(ctx, out_ada, vid, vid_out_tok);
  } else {
    fixed_.vid_out.forward(ctx, vid, vid_out_tok);
  }
  ops::unpatchify_16ch(vid_out_tok.data, v_out_cthw_dev, t_lat, h_lat, w_lat, stream);
}

void SeedVr2Dit::forward(const float* x_cthw_dev, const float* cond_cthw_dev, float* v_out_cthw_dev, int t_lat,
                         int h_lat, int w_lat, float timestep, bool negative_cond, plan::CudaGraph graph_mode,
                         std::size_t vram_budget_bytes, cudaStream_t stream,
                         void (*on_block)(void* ctx, int block, int total), void* on_block_ctx, int total_calls) {
  TELA_CHECK(loaded_, "seedvr2 dit: weights not loaded");
  TELA_CHECK(x_cthw_dev && cond_cthw_dev && v_out_cthw_dev && t_lat > 0 && h_lat > 0 && w_lat > 0 && (h_lat % 2) == 0 &&
               (w_lat % 2) == 0,
           "seedvr2 dit::forward: invalid args");
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);

  const int txt_len = negative_cond ? arch_.neg_txt_len : arch_.pos_txt_len;
  const __nv_bfloat16* txt_src = negative_cond ? fixed_.neg_cond : fixed_.pos_cond;
  prepare_windows(t_lat, h_lat, w_lat, txt_len, stream);

  const int vid_rows = t_lat * (h_lat / 2) * (w_lat / 2);
  auto measure_for_chunk = [&](int mlp_chunk) -> std::size_t {
    nn::Ctx m = nn::Ctx::measure();
    auto vid = m.alloc<__nv_bfloat16>(vid_rows, arch_.dim);
    auto txt = m.alloc<__nv_bfloat16>(txt_len, arch_.dim);
    {
      auto sc = m.scope();
      auto vid_patch = m.alloc<__nv_bfloat16>(vid_rows, k_vid_in_patch_cols);
      fixed_.vid_in.forward(m, vid_patch, vid);
      fixed_.txt_in.forward(m, nn::Tensor<const __nv_bfloat16>{txt_src, txt_len, k_txt_in_dim}, txt);
    }
    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    for (int i = 0; i < arch_.depth; ++i) {
      const WindowGpu& win = ((i & 1) == 0) ? win_even_ : win_odd_;
      run_block(m, i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, mod_staging_dev_, mod_staging_dev_, vid,
                txt, win, txt_len, mlp_chunk, i == arch_.depth - 1);
    }
    auto vid_out_tok = m.alloc<__nv_bfloat16>(vid_rows, k_vid_out_patch_rows);
    if (arch_.has_vid_out_norm) {
      nn::AdaNorm out_ada{fixed_.vid_out_norm, k_norm_eps, vid_out_shift_dev_, vid_out_scale_dev_, 0, vid_range_dev_, 1,
                          false, std::nullopt, nullptr};
      fixed_.vid_out.forward(m, out_ada, vid, vid_out_tok);
    } else {
      fixed_.vid_out.forward(m, vid, vid_out_tok);
    }
    {
      auto sc = m.scope();
      auto h1 = m.alloc<__nv_bfloat16>(1, arch_.dim);
      auto h2 = m.alloc<__nv_bfloat16>(1, arch_.dim);
      fixed_.emb_in.forward(m, nn::Tensor<const __nv_bfloat16>{t_sin_dev_, 1, k_sinusoidal_dim}, h1);
      fixed_.emb_hid.forward(m, h1, h2);
      fixed_.emb_out.forward(m, h2, nn::Tensor<__nv_bfloat16>{emb_6d_dev_, 1, 6 * arch_.dim});
    }
    return m.total_bytes();
  };

  int mlp_chunk = k_default_mlp_chunk;
  std::size_t peak_scratch = measure_for_chunk(mlp_chunk);
  const std::size_t avail = vram::usable_bytes(device_, scratch_.capacity(), vram_budget_bytes);
  while (peak_scratch > avail && mlp_chunk > 512) {
    mlp_chunk /= 2;
    peak_scratch = measure_for_chunk(mlp_chunk);
  }
  ensure_scratch(peak_scratch);

  {
    const auto sin_host = build_sinusoidal_256(timestep);
    step_stage_.upload(t_sin_dev_, sin_host.data(), sizeof(sin_host), stream,
                       "seedvr2::dit: step host staging fell back to pageable H2D");
    nn::Ctx emb_ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto h1 = emb_ctx.alloc<__nv_bfloat16>(1, arch_.dim);
    auto h2 = emb_ctx.alloc<__nv_bfloat16>(1, arch_.dim);
    fixed_.emb_in.forward(emb_ctx, nn::Tensor<const __nv_bfloat16>{t_sin_dev_, 1, k_sinusoidal_dim}, h1);
    norm::silu(h1.data, static_cast<std::size_t>(arch_.dim), stream);
    fixed_.emb_hid.forward(emb_ctx, h1, h2);
    norm::silu(h2.data, static_cast<std::size_t>(arch_.dim), stream);
    fixed_.emb_out.forward(emb_ctx, h2, nn::Tensor<__nv_bfloat16>{emb_6d_dev_, 1, 6 * arch_.dim});
  }

  const bool all_resident = (resident_blocks_ == arch_.depth);
  if (!all_resident) {
    if (single_ring_slot_)
      perf::state().note("seedvr2_ring_slots", "SeedVR2 DiT using 1-slot streaming ring under tight VRAM budget");
    if (host_pin_degraded_)
      perf::state().note("seedvr2_host_pin_degraded", "SeedVR2 DiT streaming tail running pageable under host RAM cap");
  }
  stage_all_resident_mods(stream);

  const bool want_graph = all_resident && (stream != nullptr) && (graph_mode != plan::CudaGraph::off);
  if (!want_graph) {
    if (graph_mode == plan::CudaGraph::off) perf::state().record_graph_off(perf::k_off_user);
    else if (stream == nullptr) perf::state().record_graph_off(perf::k_off_default_stream);
    else if (!all_resident) perf::state().record_graph_off(perf::k_off_streamed_blocks);
    run_body(x_cthw_dev, cond_cthw_dev, v_out_cthw_dev, txt_src, t_lat, h_lat, w_lat, txt_len, mlp_chunk, all_resident,
             stream, on_block, on_block_ctx);
    return;
  }

  const WarmShapeKey shape_key{device_,     t_lat,           h_lat,        w_lat,
                               txt_len,     arch_.depth,     arch_.dim,    arch_.heads,
                               arch_.mm_layers, mlp_chunk,   arch_.weight_format, arch_.mlp_kind,
                               arch_.rope_kind};
  if (!graph_cache_.is_warmed(shape_key)) {
    run_body(x_cthw_dev, cond_cthw_dev, v_out_cthw_dev, txt_src, t_lat, h_lat, w_lat, txt_len, mlp_chunk, true, stream,
             nullptr, nullptr);
    graph_cache_.mark_warmed(shape_key);
    if (total_calls < 2) perf::state().record_graph_off(perf::k_off_single_step);
    if (on_block) on_block(on_block_ctx, arch_.depth, arch_.depth);
    return;
  }

  const GraphKey gkey{
      shape_key,
      weights_hash_,
      reinterpret_cast<std::uintptr_t>(x_cthw_dev),
      reinterpret_cast<std::uintptr_t>(cond_cthw_dev),
      reinterpret_cast<std::uintptr_t>(txt_src),
      reinterpret_cast<std::uintptr_t>(v_out_cthw_dev),
      reinterpret_cast<std::uintptr_t>(fixed_.ones),
      reinterpret_cast<std::uintptr_t>(mod_staging_dev_),
      reinterpret_cast<std::uintptr_t>(vid_out_shift_dev_),
      reinterpret_cast<std::uintptr_t>(vid_out_scale_dev_),
      reinterpret_cast<std::uintptr_t>(win_even_.row_meta),
      reinterpret_cast<std::uintptr_t>(win_odd_.row_meta),
      reinterpret_cast<std::uintptr_t>(win_even_.cu_seqlens),
      reinterpret_cast<std::uintptr_t>(win_odd_.cu_seqlens),
      reinterpret_cast<std::uintptr_t>(win_even_.vid_scatter_src),
      reinterpret_cast<std::uintptr_t>(win_odd_.vid_scatter_src),
      reinterpret_cast<std::uintptr_t>(win_even_.txt_win_offsets),
      reinterpret_cast<std::uintptr_t>(win_odd_.txt_win_offsets),
      reinterpret_cast<std::uintptr_t>(fixed_.rope_freqs),
      reinterpret_cast<std::uintptr_t>(scratch_.at(0)),
      scratch_.capacity(),
      stream,
  };

  const model::GraphCaptureResult cap = model::capture_or_replay(graph_cache_, gkey, stream, [&] {
    run_body(x_cthw_dev, cond_cthw_dev, v_out_cthw_dev, txt_src, t_lat, h_lat, w_lat, txt_len, mlp_chunk, true, stream,
             nullptr, nullptr);
  });
  if (cap.status == model::GraphReplay::fallback) {
    if (cap.error) perf::state().note("cuda_graph_error", cap.error);
    run_body(x_cthw_dev, cond_cthw_dev, v_out_cthw_dev, txt_src, t_lat, h_lat, w_lat, txt_len, mlp_chunk, true, stream,
             on_block, on_block_ctx);
    return;
  }
  if (on_block) on_block(on_block_ctx, arch_.depth, arch_.depth);
}

}
