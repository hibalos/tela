#include "models/h3/dit_graph.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_liteca.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/perf.h"
#include "gpu/memory_plan.h"
#include "nn/linear.h"

#include <algorithm>
#include <bit>
#include <format>
#include <memory>

namespace tela::model {

Model::Model() = default;
Model::~Model() = default;

namespace {

struct FnvHash {
  std::uint64_t value = 14695981039346656037ull;
  void mix(std::uint64_t v) noexcept { value = (value ^ v) * 1099511628211ull; }
  void mix_ptr(const void* p) noexcept { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); }
  void mix_f32(float v) noexcept { mix(static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(v))); }
};

void mix_weight(FnvHash& h, const linear::Weight& w) noexcept {
  h.mix_ptr(w.codes);
  h.mix_ptr(w.scale);
  h.mix_ptr(w.bias);
  h.mix(static_cast<std::uint64_t>(w.rows));
  h.mix(static_cast<std::uint64_t>(w.cols));
  h.mix_ptr(w.w_scale);
  h.mix_ptr(w.lora_up);
  h.mix_ptr(w.lora_down);
  h.mix_ptr(w.smooth_scale);
  h.mix(static_cast<std::uint64_t>(w.rank));
  h.mix(static_cast<std::uint64_t>(w.group_size));
  h.mix_ptr(w.block_scale);
  h.mix(static_cast<std::uint64_t>(w.hadamard));
  h.mix(static_cast<std::uint64_t>(w.scale_stride));
}

void mix_basis(FnvHash& h, const basis::Factors& f) noexcept {
  h.mix_ptr(f.a);
  h.mix_ptr(f.b);
  h.mix(static_cast<std::uint64_t>(f.basis_count));
  h.mix(static_cast<std::uint64_t>(f.out_dim));
  h.mix(static_cast<std::uint64_t>(f.in_dim));
  h.mix(static_cast<std::uint64_t>(f.rank));
  h.mix_f32(f.scale);
}

std::uint64_t hash_weights(const Model& model) {
  FnvHash h;
  h.mix(static_cast<std::uint64_t>(model.heap.base_address()));
  h.mix(static_cast<std::uint64_t>(model.heap.mapped()));
  h.mix(static_cast<std::uint64_t>(model.branch_heap.base_address()));
  h.mix(static_cast<std::uint64_t>(model.branch_heap.mapped()));
  h.mix(static_cast<std::uint64_t>(model.controlnet ? model.controlnet->heap.base_address() : 0));
  h.mix(static_cast<std::uint64_t>(model.controlnet ? model.controlnet->heap.mapped() : 0));
  h.mix(static_cast<std::uint64_t>(model.resident_blocks));
  h.mix(static_cast<std::uint64_t>(model.buffers.row_mod_stride));

  const Weights& w = model.weights;
  h.mix(w.branch_generation);
  h.mix(static_cast<std::uint64_t>(w.adaln_unpruned));
  h.mix(static_cast<std::uint64_t>(w.curve_dim));
  h.mix(static_cast<std::uint64_t>(w.has_audio));
  h.mix_ptr(w.head_norm);
  h.mix_ptr(w.curve_table);
  h.mix_ptr(w.inv_freq);
  h.mix_ptr(w.io.video_patch);
  h.mix_ptr(w.io.audio_patch);
  h.mix_ptr(w.io.head_adaln);
  h.mix_ptr(w.io.video_patch_bias);
  h.mix_ptr(w.io.audio_patch_bias);
  h.mix_ptr(w.io.head_adaln_bias);

  const StepHead& head = w.head;
  h.mix(static_cast<std::uint64_t>(head.kind));
  h.mix_ptr(head.video_w);
  h.mix_ptr(head.audio_w);
  h.mix_ptr(head.video_b);
  h.mix_ptr(head.audio_b);
  h.mix_ptr(head.base_video_w);
  h.mix_ptr(head.base_audio_w);
  h.mix_ptr(head.base_video_b);
  h.mix_ptr(head.base_audio_b);
  h.mix(static_cast<std::uint64_t>(head.pdd_steps));
  h.mix(static_cast<std::uint64_t>(head.pdd_audio_steps));
  h.mix(static_cast<std::uint64_t>(head.pdd_sigmas.size()));
  for (float s : head.pdd_sigmas) h.mix_f32(s);
  h.mix(static_cast<std::uint64_t>(head.basis_kind));
  mix_basis(h, head.video_basis);
  mix_basis(h, head.audio_basis);

  for (const Block& blk : w.blocks) {
    h.mix(static_cast<std::uint64_t>(blk.format));
    mix_weight(h, blk.qkv);
    mix_weight(h, blk.out);
    mix_weight(h, blk.fc1);
    mix_weight(h, blk.fc2);
    h.mix_ptr(blk.norm1);
    h.mix_ptr(blk.norm2);
    h.mix_ptr(blk.q_norm);
    h.mix_ptr(blk.k_norm);
    h.mix_ptr(blk.adaln);
    h.mix_ptr(blk.adaln_bias);
    h.mix_ptr(blk.base_adaln);
    h.mix_ptr(blk.base_adaln_bias);
    for (int j = 0; j < 4; ++j) {
      h.mix_ptr(blk.branch[j].data());
      h.mix(static_cast<std::uint64_t>(blk.branch[j].size()));
      for (const lora::Factors& f : blk.branch[j]) h.mix(lora::hash(f));
    }
  }
  return h.value;
}

int current_graph_device(const Model& model) {
  if (model.heap.device() >= 0) return model.heap.device();
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  return dev;
}

WarmShapeKey make_warm_shape_key(const Model& model, int rows, bool liteca_accum) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {current_graph_device(model), rows, b.qkv_chunk, b.head_groups, b.swiglu_chunk,
          b.swiglu_quant, liteca_accum, p.weights, p.linear, p.dense, p.sparse};
}

GraphKey make_graph_key(const Model& model, const layout::Layout& layout, bool has_lagged, cudaStream_t stream,
                        const LiteCaPass* liteca) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {
      .device = current_graph_device(model),
      .rows = layout.rows,
      .qkv_chunk = b.qkv_chunk,
      .head_groups = b.head_groups,
      .swiglu_chunk = b.swiglu_chunk,
      .swiglu_quant = b.swiglu_quant,
      .timesteps = b.timesteps,
      .range_count = b.range_count,
      .cfg_branch = b.qkv_cfg_branch,
      .has_lagged = has_lagged,
      .liteca_accum = liteca != nullptr,
      .liteca_va_begin = liteca ? liteca->va_begin : 0,
      .weights = p.weights,
      .linear = p.linear,
      .dense = p.dense,
      .sparse = p.sparse,
      .stream = reinterpret_cast<std::uintptr_t>(stream),
      .h_ptr = reinterpret_cast<std::uintptr_t>(b.h),
      .attn_ptr = reinterpret_cast<std::uintptr_t>(b.attn),
      .y_ptr = reinterpret_cast<std::uintptr_t>(b.y),
      .adaln_ptr = reinterpret_cast<std::uintptr_t>(b.adaln),
      .attn_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.attn_scratch),
      .out_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.out_scratch),
      .mlp_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.mlp_scratch),
      .attn_scratch_bytes = b.attn_scratch_bytes,
      .out_scratch_bytes = b.out_scratch_bytes,
      .mlp_scratch_bytes = b.mlp_scratch_bytes,
      .attn_ws_bytes = b.attn_ws_bytes,
      .rope_ptr = reinterpret_cast<std::uintptr_t>(b.rope),
      .plan_state_ptr = reinterpret_cast<std::uintptr_t>(b.plan_state),
      .plan_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.plan_scratch),
      .ref_branch_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.ref_branch_scratch),
      .step_curve_ptr = reinterpret_cast<std::uintptr_t>(b.step_curve),
      .step_ranges_ptr = reinterpret_cast<std::uintptr_t>(b.step_ranges),
      .step_row_mod_ptr = reinterpret_cast<std::uintptr_t>(b.row_mod ? b.step_row_mod : nullptr),
      .step_sigma_ptr = reinterpret_cast<std::uintptr_t>(b.step_sigma),
      .qkv_stats_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_stats),
      .qkv_v_peak_next_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_v_peak_next),
      .liteca_w_ptr = (liteca && liteca->cache) ? liteca->cache->w_ptr() : 0,
      .liteca_accum_ptr = (liteca && liteca->cache) ? liteca->cache->accum_ptr() : 0,
      .liteca_active_hash = (liteca && liteca->cache) ? liteca->cache->graph_hash() : 0,
      .weights_hash = hash_weights(model),
  };
}

void stage_step_tables(const Buffers& b, int step, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(b.step_curve, b.curve + std::size_t(step) * b.timesteps * b.curve_dim,
                             std::size_t(b.timesteps) * b.curve_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.step_ranges, b.ranges + std::size_t(step) * b.range_count,
                             std::size_t(b.range_count) * sizeof(norm::Range), cudaMemcpyDeviceToDevice, stream));
  if (b.row_mod && b.step_row_mod && b.row_mod_stride > 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.step_row_mod, b.row_mod + std::size_t(step) * b.row_mod_stride,
                               std::size_t(b.row_mod_stride) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
  }
}

struct StagingGuard {
  bool& flag;
  explicit StagingGuard(bool& f) noexcept : flag(f) { flag = true; }
  ~StagingGuard() noexcept { flag = false; }
  StagingGuard(const StagingGuard&) = delete;
  StagingGuard& operator=(const StagingGuard&) = delete;
};

bool all_qkv_stats_valid(const Buffers& b) {
  for (int blk = 0; blk < block_count; ++blk)
    if (!b.qkv_stats_valid[blk * k_qkv_branches + b.qkv_cfg_branch]) return false;
  return true;
}

}

void DitGraphCache::evict_branch(int cfg_branch) noexcept {
  evict_if([&](const GraphEntry& e) { return e.key.cfg_branch == cfg_branch; });
}

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps, float sigma,
                           const plan::Settings& attention, cudaStream_t stream, std::uint64_t skip_block_mask) {
  if (request.loop) return {false, {"request_adapters", false}};
  if (attention.cuda_graph == plan::CudaGraph::off) return {false, perf::k_off_user};
  if (skip_block_mask != 0) return {false, k_off_slg};
  if (gpu::is_paced()) return {false, perf::k_off_gpu_limit};
  if (model.hessian_capture != nullptr) return {false, nn::k_off_hessian_capture};
  if (stream == nullptr) return {false, perf::k_off_default_stream};
  if (model.resident_blocks < block_count) return {false, perf::k_off_streamed_blocks};
  if (model.buffers.branch_streamed) return {false, k_off_streamed_branch};
  if (request.layout_no_kf.rows > 0) return {false, perf::k_off_dynamic_layout};
  if (request.spectral.active()) return {false, k_off_spectral_trace};
  if (controlnet::is_on(request, sigma)) return {false, k_off_controlnet};

  const layout::Layout& layout = request.layout;
  if (((plan::reuse_max_blocks(attention, block_count) > 0 && step >= attention.reuse_anchor) ||
       plan::ref_cache_active(attention, layout.plan)) &&
      plan::reusable_begin(layout.plan) < layout.rows) {
    return {false, k_off_reuse_cache};
  }

  const plan::Position at0{.step = step, .steps = steps, .block = 0, .blocks = block_count, .layout = &layout.plan};
  if (!plan::is_dense_step(attention, at0)) return {false, k_off_spark_reblock};

  const int ref_begin = layout.ref_video_begin;
  const int ref_end = std::min(layout.ref_video_end, layout.rows);
  if (model.ref_lora != nullptr && ref_end > ref_begin) return {false, k_off_ref_lora};

  const Buffers& b = model.buffers;
  if (b.step_curve == nullptr || b.step_ranges == nullptr || b.step_sigma == nullptr || b.timesteps <= 0 ||
      b.range_count <= 0 || b.range_count > b.step_ranges_cap ||
      (b.row_mod != nullptr && b.step_row_mod == nullptr)) {
    return {false, perf::k_off_no_staging};
  }

  if (attention.cuda_graph == plan::CudaGraph::auto_) {
    constexpr int k_auto_large_tokens = 16384;
    constexpr int k_auto_min_amortize_steps = 8;
    if (model.profile.facts.cc < 90 && layout.rows > k_auto_large_tokens && steps < k_auto_min_amortize_steps)
      return {false, perf::k_off_short_run};
    const std::size_t graph_headroom =
        std::max<std::size_t>(std::size_t(block_count) * (2ull << 20), std::size_t(64) << 20);
    const int dev = current_graph_device(model);
    if (const auto info = cuda::try_device_vram_info(dev)) {
      const std::size_t lc_vram = model.liteca_cache ? model.liteca_cache->vram_bytes() : 0;
      const std::size_t owned = vram::sat_add(
          vram::sat_add(model.heap.mapped(), model.branch_heap.mapped()),
          vram::sat_add(vram::sat_add(model.arena.capacity(), lc_vram), controlnet::mapped_bytes(model)));
      const std::size_t proc_used = std::max(owned, cuda::self_used_bytes(dev));
      const std::size_t avail =
          model.vram_budget > 0 ? std::min(info->free_bytes, vram::sat_sub(model.vram_budget, proc_used))
                                : info->free_bytes;
      if (avail < graph_headroom) return {false, perf::k_off_low_vram};
    }
  }

  return {true, perf::k_off_none};
}

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, float sigma,
                         const plan::Settings& attention, cudaStream_t stream, EagerBlocksFn run_eager, void* ctx,
                         std::uint64_t skip_block_mask, const LiteCaPass* liteca) {
  const layout::Layout& layout = request.active_layout(sigma);
  const GraphGate gate = check_graph_gate(model, request, step, steps, sigma, attention, stream, skip_block_mask);
  if (!gate.eligible) {
    perf::state().record_graph_off(gate.reason);
    run_eager(ctx, true);
    return;
  }

  if (!model.graph_cache) model.graph_cache = std::make_unique<DitGraphCache>();
  DitGraphCache& cache = *model.graph_cache;
  Buffers& b = model.buffers;
  const WarmShapeKey shape = make_warm_shape_key(model, layout.rows, liteca != nullptr);
  const bool chunked_qkv = b.qkv_chunk > 0 && linear::is_quantized(model.profile.precision.weights);
  const bool has_lagged = chunked_qkv && all_qkv_stats_valid(b);

  if (chunked_qkv && !has_lagged) {
    run_eager(ctx, true);
    cache.mark_warmed(shape);
    if (steps < 2) perf::state().record_graph_off(perf::k_off_single_step);
    return;
  }

  const GraphKey key = make_graph_key(model, layout, has_lagged, stream, liteca);
  const bool cached = cache.contains(key);
  if (!cached) {
    if (!cache.is_warmed(shape)) {
      run_eager(ctx, true);
      cache.mark_warmed(shape);
      if (steps < 2) perf::state().record_graph_off(perf::k_off_single_step);
      return;
    }
    if (attention.cuda_graph == plan::CudaGraph::auto_ && steps < 2) {
      perf::state().record_graph_off(perf::k_off_single_step);
      run_eager(ctx, true);
      return;
    }
  }

  stage_step_tables(b, step, stream);
  perf::FusionList saved_fusions;
  if (!cached) {
    saved_fusions = perf::state().snapshot().fusions;
    perf::state().set_fusions({});
  }
  ScopeGuard restore_fusions([&] {
    if (!cached) perf::state().set_fusions(saved_fusions);
  });

  GraphEntry* entry = nullptr;
  const GraphCaptureResult res = capture_or_replay(
      cache, key, stream,
      [&] {
        StagingGuard stage_guard(b.use_step_staging);
        run_eager(ctx, false);
      },
      [&] {
        perf::FusionList snap = perf::state().snapshot().fusions;
        perf::state().set_fusions(saved_fusions);
        return snap;
      },
      &entry);

  if (res.status == GraphReplay::fallback) {
    (void)cudaGetLastError();
    if (!cached) perf::state().set_fusions(saved_fusions);
    restore_fusions.dismiss();
    if (attention.cuda_graph == plan::CudaGraph::on && res.error) perf::state().note("cuda_graph_error", res.error);
    run_eager(ctx, true);
    return;
  }

  restore_fusions.dismiss();
  perf::state().merge_fusions(entry->payload);
  if (res.status == GraphReplay::captured) {
    log("cuda_graph", std::format("captured nodes={} rows={}", entry->node_count, layout.rows));
  }
}

}
