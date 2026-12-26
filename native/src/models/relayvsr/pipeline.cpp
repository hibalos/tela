#include "models/relayvsr/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/upscaler_lifecycle.h"
#include "models/common/fit.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/flash_vae.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/options.h"
#include "models/relayvsr/schedule.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::relayvsr {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

namespace upscaler = engine::upscaler;

class RelayVsrPipeline final : public engine::Pipeline {
 public:
  RelayVsrPipeline() = default;
  ~RelayVsrPipeline() noexcept override { upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, nullptr); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override { return upscaler::build_render_meta("relayvsr", state_); }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;

    upscaler::Config plan = upscaler::make_config(base, linear::Format::int8);
    const Options plan_opts = parse(base);
    if (plan.ckpt_path.empty()) throw parse::ValidationError("relayvsr: checkpoint path is empty", "upscaler");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt)
      throw parse::ValidationError(parse::utf8_from_path(plan.ckpt_path) + ": not a RelayVSR checkpoint", "upscaler");
    const ArchConfig plan_arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan_arch, plan_opts);

    check_scale_match(plan_opts, plan_arch.upscale_factor);

    plan.vae_path = resolve_vae_path(base, plan_opts, plan_arch.upscale_factor);
    if (plan.vae_path.empty()) {
      throw parse::ValidationError("relayvsr: Flash VAE not found (pass :vae=<path>)", "upscaler");
    }
    const Safetensors vae_st(plan.vae_path);
    (void)probe_flash_config(vae_st, plan_arch.upscale_factor);

    const std::size_t elem_bytes = (plan.target_format == linear::Format::int8) ? 1u : 2u;
    const std::size_t per_blk =
        (8u * std::size_t(plan_arch.dim) * plan_arch.dim + 2u * std::size_t(plan_arch.dim) * plan_arch.ffn_dim) *
        elem_bytes;
    const std::size_t eager_need = std::size_t(plan_arch.depth) * per_blk + (std::size_t(1624) << 20);
    upscaler::apply_configure(state_, arch_, opts_, dit_, vae_, cancel_flag_, dit_st, plan, plan_arch, plan_opts,
                              eager_need, profile, stream);
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    return upscale(in, {}, stream, fn, ctx);
  }

  engine::RenderResult render_stream(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                                     tela_progress_fn fn, void* ctx) override {
    return upscale(in, io, stream, fn, ctx);
  }

 private:
  engine::RenderResult upscale(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                               tela_progress_fn fn, void* ctx) {
    if (!state_.configured) throw std::runtime_error("relayvsr: pipeline is not configured");
    gpu::DeviceGuard dg(state_.cfg.device);
    throw_if_cancelled(cancel_flag_);

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(state_.cfg.device)); };

    const std::uint8_t* src_rgb = nullptr;
    int t_in = 0;
    int h_in = 0;
    int w_in = 0;
    float in_fps = 0.f;
    int fps_num = 0;
    int fps_den = 0;

    if (io.source != nullptr) {
      h_in = io.source->height();
      w_in = io.source->width();
      in_fps = static_cast<float>(io.source->fps());
      fps_num = io.source->fps_num();
      fps_den = io.source->fps_den();
      if (h_in <= 0 || w_in <= 0) throw parse::ValidationError("relayvsr: invalid streaming source dimensions");
    } else {
      const engine::MediaInputView media = engine::require_media_input(in, "relayvsr");
      src_rgb = media.rgb;
      t_in = media.frames;
      h_in = media.height;
      w_in = media.width;
      in_fps = media.fps;
    }

    const int native_h = h_in * arch_.upscale_factor;
    const int native_w = w_in * arch_.upscale_factor;
    const auto [req_h, req_w] = upscaler::resolve_target_dims(in.height, in.width, native_h, native_w, "relayvsr");

    const int init_frames_hint = (io.source != nullptr) ? io.source->frame_count() : t_in;
    const auto [init_out_h, init_out_w] =
        upscaler::round_output_dims(req_h, req_w, std::max(1, init_frames_hint), "relayvsr");

    if (io.source == nullptr && io.sink == nullptr) {
      gpu::require_host_memory(os::checked_rgb_bytes(t_in, init_out_h, init_out_w), "relayvsr output frames");
    }

    engine::ProgressMeta pm =
        upscaler::make_progress_meta(state_, dit_.is_loaded() ? dit_.resident_blocks() : arch_.depth, arch_.depth);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, 1, 0, arch_.depth, init_out_w, init_out_h, init_frames_hint, pm);
    const auto t_enc0 = Clock::now();
    const std::size_t in_frame_bytes = os::checked_rgb_bytes(1, h_in, w_in);

    std::vector<int> keyframes;
    std::vector<std::uint8_t> kf_host;
    if (io.source != nullptr) {
      std::vector<std::uint8_t> cur(in_frame_bytes);
      std::vector<std::uint8_t> last(in_frame_bytes);
      t_in = 0;
      while (io.source->read_frame(cur.data())) {
        throw_if_cancelled(cancel_flag_);
        if ((t_in % opts_.interval) == 0) {
          gpu::require_host_memory(kf_host.size() + in_frame_bytes, "relayvsr keyframes");
          keyframes.push_back(t_in);
          kf_host.insert(kf_host.end(), cur.begin(), cur.end());
        }
        cur.swap(last);
        ++t_in;
      }
      if (t_in <= 0) throw parse::ValidationError("relayvsr: input video has 0 frames");
      if (((t_in - 1) % opts_.interval) != 0) {
        gpu::require_host_memory(kf_host.size() + in_frame_bytes, "relayvsr keyframes");
        keyframes.push_back(t_in - 1);
        kf_host.insert(kf_host.end(), last.begin(), last.end());
      }
    } else {
      keyframes = relay_keyframes(t_in, opts_.interval);
      const std::size_t kf_bytes = os::checked_rgb_bytes(int(keyframes.size()), h_in, w_in);
      gpu::require_host_memory(kf_bytes, "relayvsr keyframes");
      kf_host.resize(kf_bytes);
      for (std::size_t i = 0; i < keyframes.size(); ++i) {
        std::memcpy(kf_host.data() + i * in_frame_bytes,
                    src_rgb + std::size_t(keyframes[i]) * in_frame_bytes, in_frame_bytes);
      }
    }

    const auto [out_h, out_w] = upscaler::round_output_dims(req_h, req_w, t_in, "relayvsr");
    if (io.sink == nullptr) {
      gpu::require_host_memory(os::checked_rgb_bytes(t_in, out_h, out_w), "relayvsr output frames");
    }

    const int k_frames = int(keyframes.size());
    const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, arch_.latent_stride);

    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, 1, 0, arch_.depth, out_w, out_h, t_in, pm);

    throw_if_cancelled(cancel_flag_);
    if (vae_.is_loaded() &&
        (state_.cfg.is_oneshot || vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes) <
                                      vram::sat_add(dit_.host_bytes(), std::size_t(512) << 20)))
      vae_.release_vram();
    if (upscaler::ensure_dit_loaded(dit_, state_, arch_, res.restore_ms, stream)) sample_peak();
    pm.resident_blocks = dit_.resident_blocks();
    const int streamed_blocks = arch_.depth - dit_.resident_blocks();

    const auto t_samp0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, 1, 0, arch_.depth, out_w, out_h, t_in, pm);

    const std::size_t z0_elems = std::size_t(k_frames) * h_lat * w_lat * arch_.out_channels;
    gpu::require_host_memory(z0_elems * sizeof(__nv_bfloat16), "relayvsr keyframe latents");
    std::vector<__nv_bfloat16> z0_host(z0_elems);
    {
      const std::size_t kf_bytes = kf_host.size();
      Bump mb{};
      (void)mb.alloc<std::uint8_t>(kf_bytes);
      (void)mb.alloc<float>(z0_elems);
      (void)mb.alloc<__nv_bfloat16>(z0_elems);
      Arena io_arena;
      io_arena.resize(mb.bytes());
      Bump rb = Bump::over(io_arena.at(0), io_arena.capacity());
      auto* kf_dev = rb.alloc<std::uint8_t>(kf_bytes);
      float* x1_dev = rb.alloc<float>(z0_elems);
      auto* z0_dev = rb.alloc<__nv_bfloat16>(z0_elems);

      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(kf_dev, kf_host.data(), kf_bytes, cudaMemcpyHostToDevice, stream));
      }
      std::vector<std::uint8_t>().swap(kf_host);

      const std::uint64_t seed = opts_.seed.value_or(in.seed);
      ops::fill_normal_f32(x1_dev, z0_elems, seed, stream);

      upscaler::BlockProgress bcb{fn, ctx, 0, 1, out_w, out_h, t_in, &pm, stream};

      const auto t_step0 = Clock::now();
      dit_.forward(kf_dev, x1_dev, z0_dev, nullptr, k_frames, h_in, w_in, k_flow_timestep, state_.cfg.cuda_graph,
                   state_.cfg.vram_budget_bytes, stream, fn ? &upscaler::BlockProgress::on_block : nullptr, &bcb);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(z0_host.data(), z0_dev, z0_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                                   stream));
      }
      sample_peak();
      const double step_elapsed = elapsed_ms(t_step0);
      res.step_ms.push_back(step_elapsed);
      pm.dit_ms = step_elapsed;
      pm.stage_ms = step_elapsed;
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, 0, 1, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
    }

    res.sample_ms = elapsed_ms(t_samp0);
    pm.dit_ms = res.sample_ms;

    std::error_code vae_ec;
    const std::size_t vae_file_bytes = fs::is_regular_file(state_.cfg.vae_path, vae_ec)
                                           ? static_cast<std::size_t>(fs::file_size(state_.cfg.vae_path, vae_ec))
                                           : 0;
    const std::size_t vae_need = vram::sat_add(vae_file_bytes, std::size_t(768) << 20);
    upscaler::evict_or_park_dit_for_vae(dit_, state_, vae_need, stream);

    throw_if_cancelled(cancel_flag_);
    const auto t_dec0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 1, 1, 0, arch_.depth, out_w, out_h, t_in, pm);

    ScopeGuard release_vae_oneshot([&] {
      if (state_.cfg.is_oneshot) vae_.release_vram();
    });

    if (!vae_.is_loaded()) {
      const Safetensors vae_st(state_.cfg.vae_path);
      vae_.load(vae_st, arch_.upscale_factor, stream);
    }

    std::optional<engine::MemoryFrameSource> mem_src;
    engine::FrameSource* pass2_src = io.source;
    if (pass2_src != nullptr) {
      pass2_src->reset();
    } else {
      mem_src.emplace(src_rgb, t_in, w_in, h_in, double(in_fps > 0.f ? in_fps : 24.f));
      pass2_src = &*mem_src;
    }

    const bool need_resize = (out_h != native_h || out_w != native_w);
    std::optional<engine::MemoryFrameSink> mem_sink;
    engine::FrameSink* active_sink = io.sink;
    if (!active_sink) {
      mem_sink.emplace();
      active_sink = &*mem_sink;
    }
    active_sink->open(out_w, out_h, t_in, double(in_fps > 0.f ? in_fps : 24.f), {}, fps_num, fps_den);

    struct Pass2ReadCtx {
      engine::FrameSource* src;
    } rctx{pass2_src};
    auto read_cb = [](void* raw, std::uint8_t* dst) -> bool {
      return static_cast<Pass2ReadCtx*>(raw)->src->read_frame(dst);
    };

    struct Pass2WriteCtx {
      engine::FrameSink* sink;
      int native_w, native_h, out_w, out_h;
      bool need_resize;
      int written, expected;
    } wctx{active_sink, native_w, native_h, out_w, out_h, need_resize, 0, t_in};
    auto write_cb = [](void* raw, const std::uint8_t* native_rgb) {
      auto* w = static_cast<Pass2WriteCtx*>(raw);
      TELA_CHECK(w->written < w->expected, "relayvsr: Pass-2 emitted more frames than Pass-1");
      std::vector<std::uint8_t> resized;
      const std::uint8_t* emit_rgb = native_rgb;
      if (w->need_resize) {
        resized = tela::vae::fit_frames(native_rgb, 1, w->native_w, w->native_h, w->out_w, w->out_h);
        emit_rgb = resized.data();
      }
      w->sink->write_frame(emit_rgb);
      ++w->written;
    };

    vae_.decode(z0_host.data(), +read_cb, &rctx, t_in, h_in, w_in, keyframes, opts_.detail, state_.cfg.cuda_graph,
                +write_cb, &wctx, stream);
    std::vector<__nv_bfloat16>().swap(z0_host);
    sample_peak();

    TELA_CHECK(wctx.written == t_in, "relayvsr: Pass-2 decoded frame count mismatch (expected " +
                                         std::to_string(t_in) + ", got " + std::to_string(wctx.written) + ")");

    if (io.source != nullptr) io.source->close();
    active_sink->finish();
    if (io.sink != nullptr) res.streamed_output = true;
    else res.frames = std::move(mem_sink->frames());

    upscaler::finalize_render(res, pm, fn, ctx, t_total0, t_dec0, 1, arch_.depth, streamed_blocks, state_.cc, out_w,
                              out_h, t_in, in_fps, peak_vram);
    return res;
  }

 public:
  void free_vram(cudaStream_t stream) override { upscaler::park_stage_vram(state_.cfg.device, dit_, vae_, stream); }

  void release_vram(cudaStream_t stream) noexcept override {
    upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, stream);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.vram_mapped_bytes();
  }

  engine::ResidencyStatus residency_status() const noexcept override { return upscaler::dit_residency_status(dit_); }

 private:
  upscaler::RuntimeState state_{};
  ArchConfig arch_{};
  Options opts_{};
  const std::atomic<bool>* cancel_flag_ = nullptr;
  RelayDit dit_;
  RelayFlashVae vae_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "relayvsr";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<RelayVsrPipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}
