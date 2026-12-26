#include "models/relayvsr/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "kernels/attn/window2d.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/schedule.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::relayvsr {
namespace {

constexpr int k_default_mlp_chunk = 8192;
constexpr int k_dit_rope_pairs = 64;

nn::Linear make_block_linear(const std::byte* base, const LinearOffsets& off, int rows, int cols, linear::Format fmt,
                             int chunk_rows) noexcept {
  nn::Linear l{};
  l.format = fmt;
  l.w.codes = const_cast<std::byte*>(base + off.w);
  l.w.scale = (fmt == linear::Format::int8) ? const_cast<float*>(reinterpret_cast<const float*>(base + off.scale)) : nullptr;
  l.w.bias = reinterpret_cast<const __nv_bfloat16*>(base + off.bias);
  l.w.rows = rows;
  l.w.cols = cols;
  l.chunk_rows = chunk_rows;
  return l;
}

}

RelayDit::~RelayDit() noexcept { release_vram(); }

bool RelayDit::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  step_stage_.reset();
  scratch_.release();
  ring_arena_.release();
  rope_arena_.release();
  kv_cache_arena_.release();
  kv_caches_.clear();
  rope_k_ = rope_hp_ = rope_wp_ = 0;
  rope_dev_ = nullptr;
  kv_hp_ = kv_wp_ = 0;
  if (loaded_ && !parked_) {
    const bool was_mapped = !heap_.is_parked();
    heap_.park(stream, HostPin::unpinned);
    parked_ = true;
    return was_mapped;
  }
  return false;
}

void RelayDit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  clear_graph_cache();
  step_stage_.reset();
  scratch_.release();
  ring_arena_.release();
  rope_arena_.release();
  kv_cache_arena_.release();
  kv_caches_.clear();
  step_arena_.release();
  fixed_arena_.release();
  heap_.reset_nothrow();
  blocks_.clear();
  ring_pieces_ = {};
  fixed_ = {};
  resident_blocks_ = 0;
  ring_slots_ = 0;
  rope_k_ = rope_hp_ = rope_wp_ = 0;
  rope_dev_ = nullptr;
  kv_hp_ = kv_wp_ = 0;
  context_ready_ = false;
  loaded_ = false;
  parked_ = false;
  host_pin_degraded_ = false;
  single_ring_slot_ = false;
}

void RelayDit::ensure_restored(cudaStream_t stream) {
  if (!parked_ && (resident_blocks_ == 0 || !heap_.is_parked())) return;
  clear_graph_cache();
  quant::restore_block_heap(heap_, ring_arena_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_slots_,
                            ring_pieces_, stream);
  parked_ = false;
  weights_hash_ = quant::hash_weights_fnv1a({static_cast<std::uint64_t>(arch_.depth),
                                             static_cast<std::uint64_t>(arch_.dim),
                                             static_cast<std::uint64_t>(arch_.ffn_dim),
                                             static_cast<std::uint64_t>(arch_.weight_format),
                                             reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                             heap_.base_address(), static_cast<std::uint64_t>(resident_blocks_)});
}

void RelayDit::ensure_scratch(std::size_t bytes) {
  if (bytes <= scratch_.capacity()) return;
  scratch_.resize(bytes);
  clear_graph_cache();
}

void RelayDit::ensure_rope(int k_frames, int hp, int wp, cudaStream_t stream) {
  if (rope_k_ == k_frames && rope_hp_ == hp && rope_wp_ == wp && rope_dev_ != nullptr) return;
  const std::vector<float2> host_rope = build_dit_rope_3d(k_frames, hp, wp);
  const std::size_t bytes = host_rope.size() * sizeof(float2);
  const void* prev = rope_arena_.at(0);
  rope_arena_.resize(bytes);
  if (rope_arena_.at(0) != prev) clear_graph_cache();
  rope_dev_ = reinterpret_cast<const float2*>(rope_arena_.at(0));
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(rope_arena_.at(0), host_rope.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
  rope_k_ = k_frames;
  rope_hp_ = hp;
  rope_wp_ = wp;
}

void RelayDit::ensure_kv_cache(int hp, int wp, bool needed) {
  if (!needed) {
    kv_cache_arena_.release();
    kv_caches_.clear();
    kv_hp_ = kv_wp_ = 0;
    return;
  }
  if (kv_hp_ == hp && kv_wp_ == wp && int(kv_caches_.size()) == arch_.depth) return;
  constexpr int k_past_slots = k_wan_context_frames - 1;
  const std::size_t per_tensor_rows = std::size_t(k_past_slots) * hp * wp * arch_.heads;
  const std::size_t code_elems = per_tensor_rows * static_cast<std::size_t>(arch_.head_dim);
  Bump m{};
  for (int i = 0; i < arch_.depth; ++i) {
    (void)m.alloc<std::int8_t>(code_elems);
    (void)m.alloc<__nv_bfloat16>(per_tensor_rows);
    (void)m.alloc<std::int8_t>(code_elems);
    (void)m.alloc<__nv_bfloat16>(per_tensor_rows);
  }
  kv_cache_arena_.resize(m.bytes());
  Bump b = Bump::over(kv_cache_arena_.at(0), kv_cache_arena_.capacity());
  kv_caches_.resize(static_cast<std::size_t>(arch_.depth));
  for (int i = 0; i < arch_.depth; ++i) {
    KvCacheBlock& kb = kv_caches_[static_cast<std::size_t>(i)];
    kb.k_codes = b.alloc<std::int8_t>(code_elems);
    kb.k_scale = b.alloc<__nv_bfloat16>(per_tensor_rows);
    kb.v_codes = b.alloc<std::int8_t>(code_elems);
    kb.v_scale = b.alloc<__nv_bfloat16>(per_tensor_rows);
  }
  kv_hp_ = hp;
  kv_wp_ = wp;
}

void RelayDit::stage_all_resident_mods(cudaStream_t stream) {
  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  const std::size_t stride = std::size_t(6) * arch_.dim;
  for (int i = 0; i < resident_blocks_; ++i) {
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    ops::stage_wan_block_mod(e0_dev_, reinterpret_cast<const __nv_bfloat16*>(hbase + blk.heap_offset + blk.modulation),
                             mod_staging_dev_ + std::size_t(i) * stride, arch_.dim, stream);
  }
  ops::stage_wan_head_mod(e_dev_, fixed_.head_mod, head_shift_dev_, head_scale_dev_, arch_.dim, stream);
}

void RelayDit::run_block(nn::Ctx& ctx, int blk_idx, const std::byte* blk_base, const float* mod_6d,
                         nn::Tensor<__nv_bfloat16> hidden, const float2* chunk_rope, int fc, int hp, int wp, int past,
                         bool store_kv, int mlp_chunk) {
  auto sc = ctx.scope();
  const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
  const int d = arch_.dim;
  const int rows = hidden.rows;
  const linear::Format fmt = arch_.weight_format;

  {
    auto sa_sc = ctx.scope();
    const nn::AdaNorm sa_norm = nn::AdaNorm::layer(nullptr, k_dit_norm_eps, mod_6d + 0 * d, mod_6d + 1 * d);
    const nn::Linear q_lin = make_block_linear(blk_base, blk.sa_q, d, d, fmt, mlp_chunk);
    const nn::Linear k_lin = make_block_linear(blk_base, blk.sa_k, d, d, fmt, mlp_chunk);
    const nn::Linear v_lin = make_block_linear(blk_base, blk.sa_v, d, d, fmt, mlp_chunk);
    const nn::Linear o_lin = make_block_linear(blk_base, blk.sa_o, d, d, fmt, mlp_chunk);

    auto q_buf = ctx.alloc<__nv_bfloat16>(rows, d);
    auto k_buf = ctx.alloc<__nv_bfloat16>(rows, d);
    auto v_buf = ctx.alloc<__nv_bfloat16>(rows, d);
    {
      auto proj_sc = ctx.scope();
      const nn::CodedTensor u_coded = q_lin.quantize_norm(ctx, sa_norm, hidden, 0, rows);
      q_lin.forward_coded(ctx, u_coded, q_buf);
      k_lin.forward_coded(ctx, u_coded, k_buf);
      v_lin.forward_coded(ctx, u_coded, v_buf);
    }
    if (!ctx.is_measuring()) {
      ops::full_rmsnorm_rope_hd128(q_buf.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.sa_norm_q),
                                   chunk_rope, rows, d, k_dit_norm_eps, ctx.stream);
      ops::full_rmsnorm_rope_hd128(k_buf.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.sa_norm_k),
                                   chunk_rope, rows, d, k_dit_norm_eps, ctx.stream);
    }

    nn::Tensor<__nv_bfloat16> k_past_buf{};
    nn::Tensor<__nv_bfloat16> v_past_buf{};
    if (past > 0) {
      const int past_rows = past * hp * wp;
      k_past_buf = ctx.alloc<__nv_bfloat16>(past_rows, d);
      v_past_buf = ctx.alloc<__nv_bfloat16>(past_rows, d);
      if (!ctx.is_measuring()) {
        const KvCacheBlock& kc = kv_caches_[static_cast<std::size_t>(blk_idx)];
        ops::kv_cache_dequantize(kc.k_codes, kc.k_scale, kc.v_codes, kc.v_scale, k_past_buf.data, v_past_buf.data, past,
                                 hp * wp, arch_.heads, arch_.head_dim, ctx.stream);
      }
    }

    auto sa_out = ctx.alloc<__nv_bfloat16>(rows, d);
    if (!ctx.is_measuring()) {
      attn::window2d::Args wa{};
      wa.q = q_buf.data;
      wa.out = sa_out.data;
      wa.t_q = fc;
      wa.height = hp;
      wa.width = wp;
      wa.q_heads = arch_.heads;
      wa.kv_heads = arch_.heads;
      wa.head_dim = arch_.head_dim;
      wa.clamp = true;
      wa.k_past = (past > 0) ? k_past_buf.data : nullptr;
      wa.v_past = (past > 0) ? v_past_buf.data : nullptr;
      wa.past_frames = past;
      wa.k = k_buf.data;
      wa.v = v_buf.data;
      wa.win_h = k_wan_win_h;
      wa.win_w = k_wan_win_w;
      wa.temporal_window = k_wan_context_frames;
      attn::window2d::attend(wa, ctx.stream);

      if (store_kv) {
        const KvCacheBlock& kc = kv_caches_[static_cast<std::size_t>(blk_idx)];
        const int max_past = k_wan_context_frames - 1;
        const int store_new = std::min(fc, max_past);
        const int keep_old = std::min(past, max_past - store_new);
        if (keep_old > 0) {
          const std::size_t frame_code_bytes = std::size_t(hp) * wp * d;
          const std::size_t frame_scale_bytes = std::size_t(hp) * wp * arch_.heads * sizeof(__nv_bfloat16);
          const int src0 = past - keep_old;
          for (int f = 0; f < keep_old; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(kc.k_codes + std::size_t(f) * frame_code_bytes,
                                       kc.k_codes + std::size_t(src0 + f) * frame_code_bytes, frame_code_bytes,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(kc.v_codes + std::size_t(f) * frame_code_bytes,
                                       kc.v_codes + std::size_t(src0 + f) * frame_code_bytes, frame_code_bytes,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(kc.k_scale + std::size_t(f) * hp * wp * arch_.heads,
                                       kc.k_scale + std::size_t(src0 + f) * hp * wp * arch_.heads, frame_scale_bytes,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(kc.v_scale + std::size_t(f) * hp * wp * arch_.heads,
                                       kc.v_scale + std::size_t(src0 + f) * hp * wp * arch_.heads, frame_scale_bytes,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
          }
        }
        ops::kv_cache_quantize(k_buf.data, v_buf.data, kc.k_codes, kc.k_scale, kc.v_codes, kc.v_scale, fc, store_new,
                               keep_old, hp * wp, arch_.heads, arch_.head_dim, ctx.stream);
      }
    }

    o_lin.add_to(ctx, sa_out, nn::Gate::ranged(hidden, mod_6d + 2 * d, 0, range_dev_, 1));
  }

  {
    auto ca_sc = ctx.scope();
    const nn::Linear cq_lin = make_block_linear(blk_base, blk.ca_q, d, d, fmt, mlp_chunk);
    const nn::Linear ck_lin = make_block_linear(blk_base, blk.ca_k, d, d, fmt, mlp_chunk);
    const nn::Linear cv_lin = make_block_linear(blk_base, blk.ca_v, d, d, fmt, mlp_chunk);
    const nn::Linear co_lin = make_block_linear(blk_base, blk.ca_o, d, d, fmt, mlp_chunk);

    auto q_c = ctx.alloc<__nv_bfloat16>(rows, d);
    {
      auto u_sc = ctx.scope();
      auto u_ca = ctx.alloc<__nv_bfloat16>(rows, d);
      if (!ctx.is_measuring()) {
        norm::layer_norm(hidden.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm3_w),
                         reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm3_b), rows, d, k_dit_norm_eps,
                         u_ca.data, ctx.stream);
      }
      cq_lin.forward(ctx, u_ca, q_c);
    }
    auto k_c = ctx.alloc<__nv_bfloat16>(arch_.text_len, d);
    auto v_c = ctx.alloc<__nv_bfloat16>(arch_.text_len, d);
    {
      auto kv_sc = ctx.scope();
      const nn::Tensor<const __nv_bfloat16> ctx_t{context_dev_, arch_.text_len, d};
      const nn::CodedTensor ctx_coded = ck_lin.quantize(ctx, ctx_t);
      ck_lin.forward_coded(ctx, ctx_coded, k_c);
      cv_lin.forward_coded(ctx, ctx_coded, v_c);
    }
    if (!ctx.is_measuring()) {
      ops::full_rmsnorm_rope_hd128(q_c.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.ca_norm_q), nullptr,
                                   rows, d, k_dit_norm_eps, ctx.stream);
      ops::full_rmsnorm_rope_hd128(k_c.data, reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.ca_norm_k), nullptr,
                                   arch_.text_len, d, k_dit_norm_eps, ctx.stream);
    }
    auto ca_out = ctx.alloc<__nv_bfloat16>(rows, d);
    flash::Args fa{};
    fa.q = q_c.data;
    fa.k = k_c.data;
    fa.v = v_c.data;
    fa.row_stride = d;
    fa.head_stride = arch_.head_dim;
    fa.rows = rows;
    fa.kv_rows = arch_.text_len;
    fa.kv_row_stride = d;
    fa.kv_head_stride = arch_.head_dim;
    fa.q_heads = arch_.heads;
    fa.kv_heads = arch_.heads;
    fa.head_dim = arch_.head_dim;
    fa.mask = flash::Mask::full;
    fa.out = ca_out.data;
    nn::attend(ctx, fa);

    co_lin.add_to(ctx, ca_out, nn::Gate::ranged(hidden, fixed_.ones_f32, 0, range_dev_, 1));
  }

  {
    const nn::AdaNorm ff_norm = nn::AdaNorm::layer(nullptr, k_dit_norm_eps, mod_6d + 3 * d, mod_6d + 4 * d);
    const nn::Mlp mlp{
        make_block_linear(blk_base, blk.ffn0, arch_.ffn_dim, d, fmt, mlp_chunk),
        make_block_linear(blk_base, blk.ffn2, d, arch_.ffn_dim, fmt, mlp_chunk),
        nn::Activation::gelu_tanh,
        mlp_chunk,
        0,
        false,
    };
    mlp.add_to(ctx, ff_norm, nn::Gate::ranged(hidden, mod_6d + 5 * d, 0, range_dev_, 1));
  }
}

void RelayDit::run_chunk(const std::uint8_t* kf_rgb_u8_dev, const float* x1_cthw_dev, __nv_bfloat16* z0_fhwc_dev,
                         float* v_out_cthw_dev, int k_frames, int start, int fc, int h_in, int w_in, int h_lat,
                         int w_lat, int mlp_chunk, bool all_resident, bool store_kv, cudaStream_t stream,
                         void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const int rows = fc * hp * wp;
  const int d = arch_.dim;
  const int past = std::min(start, k_wan_context_frames - 1);
  const int lq_c_in = 3 * (4 * arch_.upscale_factor) * (4 * arch_.upscale_factor);

  auto hidden = ctx.alloc<__nv_bfloat16>(rows, d);
  {
    auto st1 = ctx.scope();
    const int lq_rows = fc * h_lat * w_lat;
    auto c1_out = ctx.alloc<__nv_bfloat16>(lq_rows, arch_.lq_hidden1);
    {
      auto u_sc = ctx.scope();
      auto unshuf = ctx.alloc<__nv_bfloat16>(lq_rows, lq_c_in);
      const std::uint8_t* kf_slice = kf_rgb_u8_dev + std::size_t(start) * h_in * w_in * 3;
      ops::u8_to_lq(kf_slice, unshuf.data, fc, h_in, w_in, h_lat, w_lat, arch_.upscale_factor, stream);
      fixed_.lq_conv1.forward(ctx, unshuf, c1_out);
    }
    ops::rms_norm_silu(c1_out.data, fixed_.lq_norm1, c1_out.data, lq_rows, arch_.lq_hidden1, k_dit_norm_eps, stream);

    auto c2_out = ctx.alloc<__nv_bfloat16>(rows, arch_.lq_hidden2);
    conv::Conv3dParams cp{};
    cp.x = c1_out.data;
    cp.weight = fixed_.lq_conv2_w;
    cp.bias = fixed_.lq_conv2_bias;
    cp.out = c2_out.data;
    cp.frames = fc;
    cp.frames_in = fc;
    cp.h_in = h_lat;
    cp.w_in = w_lat;
    cp.h_out = hp;
    cp.w_out = wp;
    cp.c_in = arch_.lq_hidden1;
    cp.c_out = arch_.lq_hidden2;
    cp.kt = 1;
    cp.stride = 2;
    cp.pad_top = 1;
    cp.pad_left = 1;
    cp.pad_t = 0;
    conv::conv3d_bf16(cp, stream);

    ops::rms_norm_silu(c2_out.data, fixed_.lq_norm2, c2_out.data, rows, arch_.lq_hidden2, k_dit_norm_eps, stream);
    fixed_.lq_linear.forward(ctx, c2_out, hidden);
  }

  {
    auto p_sc = ctx.scope();
    const int patch_cols = arch_.in_channels * 4;
    auto patch_in = ctx.alloc<float>(rows, patch_cols);
    auto patch_out = ctx.alloc<float>(rows, d);
    ops::patch_gather_2x2_f32(x1_cthw_dev, patch_in.data, k_frames, start, fc, h_lat, w_lat, arch_.in_channels, stream);
    linear::sgemm_rm(false, true, rows, d, patch_cols, 1.0f, patch_in.data, patch_cols, fixed_.patch_embed_w_f32,
                     patch_cols, 0.0f, patch_out.data, d, false, nullptr, 0, stream);
    ops::add_f32_bias_to_bf16_sum(hidden.data, patch_out.data, fixed_.patch_embed_bias_f32, rows, d, stream);
  }

  const float2* chunk_rope = rope_dev_ + std::size_t(start) * hp * wp * k_dit_rope_pairs;
  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  const std::size_t mod_stride = std::size_t(6) * d;

  std::unique_ptr<Ring> ring;
  if (!all_resident) {
    ring = std::make_unique<Ring>(ring_pieces_, ring_slots_, ring_arena_.at(0), stream, heap_.stream_uploader());
    ring->prefetch();
  }

  for (int i = 0; i < arch_.depth; ++i) {
    if (!all_resident) throw_if_cancelled(cancel_flag_);
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    float* mod_ptr = mod_staging_dev_ + std::size_t(i) * mod_stride;

    if (i < resident_blocks_) {
      run_block(ctx, i, hbase + blk.heap_offset, mod_ptr, hidden, chunk_rope, fc, hp, wp, past, store_kv, mlp_chunk);
    } else {
      auto guard = ring->lease(i - resident_blocks_);
      const std::byte* slot_ptr = guard.ptr;
      if (!blk.f16_ranges.empty()) {
        quant::cast_f16_ranges(blk.f16_ranges, const_cast<std::byte*>(slot_ptr), stream);
      }
      ops::stage_wan_block_mod(e0_dev_, reinterpret_cast<const __nv_bfloat16*>(slot_ptr + blk.modulation), mod_ptr, d,
                               stream);
      run_block(ctx, i, slot_ptr, mod_ptr, hidden, chunk_rope, fc, hp, wp, past, store_kv, mlp_chunk);
    }
    if (on_block && !all_resident) on_block(on_block_ctx, i + 1, arch_.depth);
  }

  auto head_out = ctx.alloc<__nv_bfloat16>(rows, 4 * arch_.out_channels);
  const nn::AdaNorm head_ada = nn::AdaNorm::layer(nullptr, k_dit_norm_eps, head_shift_dev_, head_scale_dev_);
  fixed_.head_proj.forward(ctx, head_ada, hidden, head_out);
  ops::unpatchify_and_flow_step(head_out.data, x1_cthw_dev, z0_fhwc_dev, v_out_cthw_dev, k_frames, start, fc, h_lat,
                                w_lat, arch_.out_channels, stream);
}

void RelayDit::forward(const std::uint8_t* kf_rgb_u8_dev, const float* x1_cthw_dev, __nv_bfloat16* z0_fhwc_dev,
                       float* v_out_cthw_dev, int k_frames, int h_in, int w_in, float timestep,
                       plan::CudaGraph graph_mode, std::size_t vram_budget_bytes, cudaStream_t stream,
                       void (*on_block)(void* ctx, int block, int total), void* on_block_ctx, int force_chunk_frames) {
  TELA_CHECK(loaded_, "relayvsr dit: weights not loaded");
  TELA_CHECK(kf_rgb_u8_dev && x1_cthw_dev && (z0_fhwc_dev || v_out_cthw_dev) && k_frames > 0 && h_in > 0 && w_in > 0,
           "relayvsr dit::forward: invalid args");
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);

  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, arch_.latent_stride);
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  ensure_rope(k_frames, hp, wp, stream);

  const int chunk =
      (force_chunk_frames > 0) ? std::min(k_frames, force_chunk_frames) : relay_chunk_size(k_frames, hp, wp);
  const bool multi_chunk = (k_frames > chunk);
  ensure_kv_cache(hp, wp, multi_chunk);

  const int lq_c_in = 3 * (4 * arch_.upscale_factor) * (4 * arch_.upscale_factor);
  auto measure_for = [&](int fc, int past, int mlp_chunk) -> std::size_t {
    nn::Ctx m = nn::Ctx::measure();
    const int rows = fc * hp * wp;
    auto hidden = m.alloc<__nv_bfloat16>(rows, arch_.dim);
    {
      auto st1 = m.scope();
      const int lq_rows = fc * h_lat * w_lat;
      auto c1_out = m.alloc<__nv_bfloat16>(lq_rows, arch_.lq_hidden1);
      {
        auto u_sc = m.scope();
        auto unshuf = m.alloc<__nv_bfloat16>(lq_rows, lq_c_in);
        fixed_.lq_conv1.forward(m, unshuf, c1_out);
      }
      auto c2_out = m.alloc<__nv_bfloat16>(rows, arch_.lq_hidden2);
      fixed_.lq_linear.forward(m, c2_out, hidden);
    }
    {
      auto p_sc = m.scope();
      (void)m.alloc<float>(rows, arch_.in_channels * 4);
      (void)m.alloc<float>(rows, arch_.dim);
    }
    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    for (int i = 0; i < arch_.depth; ++i) {
      run_block(m, i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, mod_staging_dev_, hidden, rope_dev_, fc,
                hp, wp, past, false, mlp_chunk);
    }
    auto head_out = m.alloc<__nv_bfloat16>(rows, 4 * arch_.out_channels);
    const nn::AdaNorm head_ada = nn::AdaNorm::layer(nullptr, k_dit_norm_eps, head_shift_dev_, head_scale_dev_);
    fixed_.head_proj.forward(m, head_ada, hidden, head_out);
    {
      auto emb_sc = m.scope();
      auto h1 = m.alloc<__nv_bfloat16>(1, arch_.dim);
      auto e_tmp = m.alloc<__nv_bfloat16>(1, arch_.dim);
      fixed_.time_emb0.forward(m, nn::Tensor<const __nv_bfloat16>{t_sin_dev_, 1, arch_.freq_dim}, h1);
      fixed_.time_emb2.forward(m, h1, nn::Tensor<__nv_bfloat16>{e_dev_, 1, arch_.dim});
      fixed_.time_proj.forward(m, e_tmp, nn::Tensor<__nv_bfloat16>{e0_dev_, 1, 6 * arch_.dim});
      auto t1 = m.alloc<__nv_bfloat16>(arch_.text_len, arch_.dim);
      fixed_.text_emb0.forward(m, nn::Tensor<const __nv_bfloat16>{fixed_.pos_cond, arch_.text_len, arch_.text_dim}, t1);
      fixed_.text_emb2.forward(m, t1, nn::Tensor<__nv_bfloat16>{context_dev_, arch_.text_len, arch_.dim});
    }
    return m.total_bytes();
  };

  const int max_past = multi_chunk ? (k_wan_context_frames - 1) : 0;
  int mlp_chunk = k_default_mlp_chunk;
  std::size_t peak_scratch = measure_for(chunk, max_past, mlp_chunk);
  const std::size_t avail = vram::usable_bytes(device_, scratch_.capacity(), vram_budget_bytes);
  while (peak_scratch > avail && mlp_chunk > 512) {
    mlp_chunk /= 2;
    peak_scratch = measure_for(chunk, max_past, mlp_chunk);
  }
  ensure_scratch(peak_scratch);

  {
    const std::vector<__nv_bfloat16> sin_host = sinusoidal_embedding_1d_bf16(arch_.freq_dim, timestep);
    step_stage_.upload(t_sin_dev_, sin_host.data(), sin_host.size() * sizeof(__nv_bfloat16), stream,
                       "relayvsr::dit: step host staging fell back to pageable H2D");
    nn::Ctx emb_ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto h1 = emb_ctx.alloc<__nv_bfloat16>(1, arch_.dim);
    auto e_silu = emb_ctx.alloc<__nv_bfloat16>(1, arch_.dim);
    fixed_.time_emb0.forward(emb_ctx, nn::Tensor<const __nv_bfloat16>{t_sin_dev_, 1, arch_.freq_dim}, h1);
    norm::silu(h1.data, static_cast<std::size_t>(arch_.dim), stream);
    fixed_.time_emb2.forward(emb_ctx, h1, nn::Tensor<__nv_bfloat16>{e_dev_, 1, arch_.dim});
    CUDA_CHECK(cudaMemcpyAsync(e_silu.data, e_dev_, std::size_t(arch_.dim) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    norm::silu(e_silu.data, static_cast<std::size_t>(arch_.dim), stream);
    fixed_.time_proj.forward(emb_ctx, e_silu, nn::Tensor<__nv_bfloat16>{e0_dev_, 1, 6 * arch_.dim});

    if (!context_ready_) {
      auto t1 = emb_ctx.alloc<__nv_bfloat16>(arch_.text_len, arch_.dim);
      fixed_.text_emb0.forward(
          emb_ctx, nn::Tensor<const __nv_bfloat16>{fixed_.pos_cond, arch_.text_len, arch_.text_dim}, t1);
      norm::gelu_tanh(t1.data, std::size_t(arch_.text_len) * arch_.dim, stream);
      fixed_.text_emb2.forward(emb_ctx, t1, nn::Tensor<__nv_bfloat16>{context_dev_, arch_.text_len, arch_.dim});
      context_ready_ = true;
    }
  }

  const bool all_resident = (resident_blocks_ == arch_.depth);
  if (!all_resident) {
    if (single_ring_slot_)
      perf::state().note("relayvsr_ring_slots", "RelayVSR DiT using 1-slot streaming ring under tight VRAM budget");
    if (host_pin_degraded_)
      perf::state().note("relayvsr_host_pin_degraded", "RelayVSR DiT streaming tail running pageable under host RAM cap");
  }
  stage_all_resident_mods(stream);

  const bool can_graph = !multi_chunk && all_resident && (stream != nullptr) && (graph_mode != plan::CudaGraph::off);
  if (can_graph) {
    const norm::Range r0{0, k_frames * hp * wp, 0};
    step_stage_.upload(range_dev_, &r0, sizeof(r0), stream,
                       "relayvsr::dit: range staging fell back to pageable H2D");
    const WarmShapeKey shape_key{device_,     k_frames,   h_in,         w_in,         h_lat,        w_lat,
                                 arch_.depth, arch_.dim,  arch_.heads,  arch_.ffn_dim, mlp_chunk,    arch_.weight_format};
    if (!graph_cache_.is_warmed(shape_key)) {
      run_chunk(kf_rgb_u8_dev, x1_cthw_dev, z0_fhwc_dev, v_out_cthw_dev, k_frames, 0, k_frames, h_in, w_in, h_lat,
                w_lat, mlp_chunk, true, false, stream, nullptr, nullptr);
      graph_cache_.mark_warmed(shape_key);
      perf::state().record_graph_off(perf::k_off_single_step);
      if (on_block) on_block(on_block_ctx, arch_.depth, arch_.depth);
      return;
    }
    const GraphKey gkey{
        shape_key,
        weights_hash_,
        reinterpret_cast<std::uintptr_t>(kf_rgb_u8_dev),
        reinterpret_cast<std::uintptr_t>(x1_cthw_dev),
        reinterpret_cast<std::uintptr_t>(z0_fhwc_dev),
        reinterpret_cast<std::uintptr_t>(v_out_cthw_dev),
        reinterpret_cast<std::uintptr_t>(mod_staging_dev_),
        reinterpret_cast<std::uintptr_t>(head_shift_dev_),
        reinterpret_cast<std::uintptr_t>(head_scale_dev_),
        reinterpret_cast<std::uintptr_t>(context_dev_),
        reinterpret_cast<std::uintptr_t>(rope_dev_),
        reinterpret_cast<std::uintptr_t>(range_dev_),
        reinterpret_cast<std::uintptr_t>(scratch_.at(0)),
        scratch_.capacity(),
        stream,
    };
    const model::GraphCaptureResult cap = model::capture_or_replay(graph_cache_, gkey, stream, [&] {
      run_chunk(kf_rgb_u8_dev, x1_cthw_dev, z0_fhwc_dev, v_out_cthw_dev, k_frames, 0, k_frames, h_in, w_in, h_lat,
                w_lat, mlp_chunk, true, false, stream, nullptr, nullptr);
    });
    if (cap.status == model::GraphReplay::fallback) {
      if (cap.error) perf::state().note("cuda_graph_error", cap.error);
      run_chunk(kf_rgb_u8_dev, x1_cthw_dev, z0_fhwc_dev, v_out_cthw_dev, k_frames, 0, k_frames, h_in, w_in, h_lat,
                w_lat, mlp_chunk, true, false, stream, on_block, on_block_ctx);
      return;
    }
    if (on_block) on_block(on_block_ctx, arch_.depth, arch_.depth);
    return;
  }

  if (graph_mode == plan::CudaGraph::off) perf::state().record_graph_off(perf::k_off_user);
  else if (stream == nullptr) perf::state().record_graph_off(perf::k_off_default_stream);
  else if (!all_resident) perf::state().record_graph_off(perf::k_off_streamed_blocks);
  else if (multi_chunk) perf::state().record_graph_off(perf::k_off_dynamic_layout);

  for (int start = 0; start < k_frames; start += chunk) {
    throw_if_cancelled(cancel_flag_);
    const int end = std::min(start + chunk, k_frames);
    const int fc = end - start;
    const norm::Range r0{0, fc * hp * wp, 0};
    step_stage_.upload(range_dev_, &r0, sizeof(r0), stream,
                       "relayvsr::dit: chunk range staging fell back to pageable H2D");
    run_chunk(kf_rgb_u8_dev, x1_cthw_dev, z0_fhwc_dev, v_out_cthw_dev, k_frames, start, fc, h_in, w_in, h_lat, w_lat,
              mlp_chunk, all_resident, end < k_frames, stream, on_block, on_block_ctx);
  }
}

}
