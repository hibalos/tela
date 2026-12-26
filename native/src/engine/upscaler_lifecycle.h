#pragma once

#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace tela::engine::upscaler {

struct CommonOptions {
  std::filesystem::path vae;
  std::optional<float> scale;
  std::optional<linear::Format> quant;
};

inline CommonOptions parse_common_options(const Options& base) {
  CommonOptions out;
  if (base.overrides.weights) {
    const linear::Format wf = *base.overrides.weights;
    if (wf == linear::Format::int8 || wf == linear::Format::bf16) out.quant = wf;
  }
  if (!base.upscaler) return out;
  const UpscalerSpec& us = *base.upscaler;
  out.vae = us.vae;
  if (us.scale) {
    if (!std::isfinite(*us.scale) || *us.scale <= 0.f || *us.scale > 8.f)
      parse::fail("upscaler", std::to_string(*us.scale), "scale must be in (0, 8]");
    out.scale = *us.scale;
  }
  return out;
}

inline void validate_common_options(const Options& base, std::string_view tag) {
  if (!base.loras.empty()) throw parse::ValidationError(std::string(tag) + ": --lora is not supported", "lora");
  if (!base.extra.empty())
    throw parse::ValidationError(std::string(tag) + ": unsupported extra option '" + base.extra.front() + "'");
  if (base.overrides.weights && *base.overrides.weights != linear::Format::int8 &&
      *base.overrides.weights != linear::Format::bf16) {
    throw parse::ValidationError(std::string(tag) + ": --quant dit only supports int8 or bf16", "quant");
  }
}

struct Config {
  int device = 0;
  std::filesystem::path ckpt_path;
  std::filesystem::path vae_path;
  std::filesystem::path spill_dir;
  linear::Format target_format = linear::Format::bf16;
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool is_oneshot = false;
};

struct RuntimeState {
  Config cfg{};
  int cc = 0;
  std::string gpu_name;
  bool configured = false;
};

inline Config make_config(const Options& base, linear::Format default_format) {
  return Config{
      .device = base.device,
      .ckpt_path = base.checkpoint,
      .vae_path = {},
      .spill_dir = base.has_explicit_spill_dir ? base.spill_dir : parse::default_spill_dir(),
      .target_format = default_format,
      .vram_budget_bytes = base.vram_budget_bytes,
      .cuda_graph = base.cuda_graph.value_or(plan::CudaGraph::auto_),
      .is_oneshot = base.is_oneshot,
  };
}

template <class DitT, class VaeT>
inline void release_stage_vram(int device, DitT& dit, VaeT& vae, cudaStream_t stream) noexcept {
  gpu::NothrowDeviceGuard dg(device);
  if (stream) gpu::drain_teardown(stream);
  dit.release_vram();
  vae.release_vram();
}

template <class DitT, class VaeT>
inline void park_stage_vram(int device, DitT& dit, VaeT& vae, cudaStream_t stream) {
  gpu::DeviceGuard dg(device);
  if (stream) gpu::sync_setup(stream);
  dit.free_vram(stream);
  vae.release_vram();
}

template <class DitT>
inline ResidencyStatus dit_residency_status(const DitT& dit) noexcept {
  return {
      .has_aux_stages = false,
      .aux_tier = os::HostTier::none,
      .host_resident_bytes = dit.host_shadow_bytes(),
      .spill_bytes = dit.spill_bytes(),
  };
}

template <class DitT, class VaeT, class ArchT, class OptsT>
inline void apply_configure(RuntimeState& state, ArchT& cur_arch, OptsT& cur_opts, DitT& dit, VaeT& vae,
                            const std::atomic<bool>* cancel_flag, const std::shared_ptr<const Safetensors>& dit_st,
                            Config& plan, const ArchT& plan_arch, const OptsT& plan_opts,
                            std::size_t eager_vram_need_bytes, const gpu::Profile& profile, cudaStream_t stream) {
  const bool same_weights = state.configured && plan.device == state.cfg.device &&
                            plan.ckpt_path == state.cfg.ckpt_path && plan.vae_path == state.cfg.vae_path &&
                            plan_arch == cur_arch && plan.target_format == state.cfg.target_format;
  gpu::DeviceGuard dg(plan.device);
  if (same_weights) {
    if (plan.vram_budget_bytes != state.cfg.vram_budget_bytes) {
      if (dit.is_loaded()) dit.rebudget(plan.vram_budget_bytes, stream);
      state.cfg.vram_budget_bytes = plan.vram_budget_bytes;
    }
    cur_opts = plan_opts;
    state.cfg.cuda_graph = plan.cuda_graph;
    state.cfg.is_oneshot = plan.is_oneshot;
    state.cfg.spill_dir = std::move(plan.spill_dir);
    return;
  }

  release_stage_vram(state.cfg.device, dit, vae, stream);
  state.configured = false;
  bool committed = false;
  ScopeGuard rollback([&] {
    if (!committed) {
      release_stage_vram(state.cfg.device, dit, vae, stream);
      state.configured = false;
    }
  });

  state.cfg.device = plan.device;
  dit.set_device(state.cfg.device);
  vae.set_device(state.cfg.device);
  dit.set_cancel_flag(cancel_flag);
  vae.set_cancel_flag(cancel_flag);

  if (!plan.is_oneshot && vram::usable_bytes(state.cfg.device, 0, plan.vram_budget_bytes) >= eager_vram_need_bytes) {
    dit.load(dit_st, plan_arch, plan.target_format, plan.vram_budget_bytes, plan.spill_dir, stream);
  }

  std::string next_gpu_name = gpu::device_name(plan.device);
  state.cfg = std::move(plan);
  state.gpu_name = std::move(next_gpu_name);
  state.cc = profile.facts.cc;
  cur_arch = plan_arch;
  cur_opts = plan_opts;
  state.configured = true;
  committed = true;
}

inline RenderMeta build_render_meta(const char* family, const RuntimeState& state) {
  return RenderMeta{
      .family = family,
      .model = state.cfg.ckpt_path.empty() ? std::string(family) : parse::utf8_from_path(state.cfg.ckpt_path.filename()),
      .quant = (state.cfg.target_format == linear::Format::int8) ? "int8" : "bf16",
  };
}

inline ProgressMeta make_progress_meta(const RuntimeState& state, int resident_blocks, int total_blocks) noexcept {
  return ProgressMeta{
      .gpu_name = state.gpu_name.empty() ? nullptr : state.gpu_name.c_str(),
      .quant = (state.cfg.target_format == linear::Format::int8) ? "INT8" : "BF16",
      .cc = state.cc,
      .resident_blocks = resident_blocks,
      .total_blocks = total_blocks,
      .vram_budget = state.cfg.vram_budget_bytes,
  };
}

struct BlockProgress {
  tela_progress_fn fn = nullptr;
  void* ctx = nullptr;
  int step = 0, steps = 1, width = 0, height = 0, frames = 0;
  const ProgressMeta* meta = nullptr;
  cudaStream_t stream = nullptr;

  static void on_block(void* raw, int blk, int tot) noexcept {
    const auto* b = static_cast<const BlockProgress*>(raw);
    emit_progress(b->fn, b->ctx, TELA_STAGE_BLOCK, b->step, b->steps, blk, tot, b->width, b->height, b->frames,
                  *b->meta, b->stream);
  }
};

struct TargetDims {
  int height = 0;
  int width = 0;
};

inline TargetDims resolve_target_dims(int req_h, int req_w, int default_h, int default_w, std::string_view tag) {
  const int h = (req_h > 0) ? req_h : default_h;
  const int w = (req_w > 0) ? req_w : default_w;
  if (h < 2 || w < 2) throw parse::ValidationError(std::string(tag) + ": target dimensions must be at least 2x2");
  return {h, w};
}

inline TargetDims round_output_dims(int target_h, int target_w, int frames_count, std::string_view tag) {
  const int oh = (frames_count > 1) ? (target_h & ~1) : target_h;
  const int ow = (frames_count > 1) ? (target_w & ~1) : target_w;
  if (oh < 2 || ow < 2) throw parse::ValidationError(std::string(tag) + ": target dimensions must be at least 2x2");
  return {oh, ow};
}

template <class DitT>
inline void evict_or_park_dit_for_vae(DitT& dit, const RuntimeState& state, std::size_t vae_need_bytes,
                                      cudaStream_t stream) {
  if (!dit.is_loaded()) return;
  if (!state.cfg.is_oneshot && vram::usable_bytes(state.cfg.device, 0, state.cfg.vram_budget_bytes) >= vae_need_bytes)
    return;
  if (state.cfg.is_oneshot ||
      os::plan_host_tier(dit.host_bytes(), 0, cuda::probe_host_budget(state.cfg.device)) == os::HostTier::disk) {
    dit.release_vram();
  } else if (dit.free_vram(stream)) {
    perf::state().record_heap_park("vae_vram");
  }
}

template <class DitT, class ArchT>
inline bool ensure_dit_loaded(DitT& dit, const RuntimeState& state, const ArchT& arch, double& restore_ms,
                              cudaStream_t stream) {
  if (dit.is_loaded()) return false;
  const auto t_load0 = std::chrono::steady_clock::now();
  dit.load(std::make_shared<const Safetensors>(state.cfg.ckpt_path), arch, state.cfg.target_format,
           state.cfg.vram_budget_bytes, state.cfg.spill_dir, stream);
  restore_ms += elapsed_ms(t_load0);
  return true;
}

inline void finalize_render(RenderResult& res, ProgressMeta& pm, tela_progress_fn fn, void* ctx,
                            std::chrono::steady_clock::time_point t_total0,
                            std::chrono::steady_clock::time_point t_dec0, int steps, int total_blocks,
                            int streamed_blocks, int cc, int out_w, int out_h, int frames, float fps,
                            std::size_t peak_vram) {
  res.decode_ms = elapsed_ms(t_dec0);
  res.frame_count = frames;
  res.width = out_w;
  res.height = out_h;
  res.fps = fps;
  res.peak_bytes = peak_vram;
  const double total_ms = elapsed_ms(t_total0);
  pm.decode_ms = res.decode_ms;
  pm.stage_ms = res.decode_ms;
  emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, steps, steps, total_blocks, total_blocks, out_w, out_h, frames, pm);
  pm.stage_ms = total_ms;
  emit_progress(fn, ctx, TELA_STAGE_DONE, steps, steps, total_blocks, total_blocks, out_w, out_h, frames, pm);
  perf::state().emit({
      .streamed_blocks = streamed_blocks,
      .total_blocks = total_blocks,
      .cc = cc,
      .enc_ms = res.encode_ms,
      .dit_ms = res.sample_ms,
      .vae_ms = res.decode_ms,
      .total_ms = total_ms,
      .load_ms = res.restore_ms,
      .peak_vram_bytes = peak_vram,
  });
}

}
