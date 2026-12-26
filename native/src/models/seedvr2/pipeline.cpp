#include "models/seedvr2/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/upscaler_lifecycle.h"
#include "models/common/fit.h"
#include "models/common/sampler.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/dit.h"
#include "models/seedvr2/kernels/color_fix.h"
#include "models/seedvr2/kernels/ops.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/options.h"
#include "models/seedvr2/vae.h"
#include "models/seedvr2/window.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

namespace upscaler = engine::upscaler;

int pick_auto_batch_frames(int t_lat, int h_lat, int w_lat, int dim, std::size_t usable_bytes) noexcept {
  const int t_pixel = 4 * (t_lat - 1) + 1;
  const std::size_t tok_per_frame = std::size_t(h_lat / 2) * std::size_t(w_lat / 2);
  const std::size_t bytes_per_lat_frame = tok_per_frame * std::size_t(dim) * 16u + (std::size_t(32) << 20);
  const std::size_t act_budget = (usable_bytes > (std::size_t(512) << 20)) ? (usable_bytes * 65) / 100 : (std::size_t(256) << 20);
  const int max_lat = std::max(1, static_cast<int>(act_budget / std::max<std::size_t>(bytes_per_lat_frame, 1)));
  if (t_lat <= max_lat) return 0;
  const int clamped_lat = std::min(t_lat, std::max(1, max_lat));
  return std::min(t_pixel, 4 * (clamped_lat - 1) + 1);
}

class SeedVr2Pipeline final : public engine::Pipeline {
 public:
  SeedVr2Pipeline() = default;
  ~SeedVr2Pipeline() noexcept override { upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, nullptr); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override { return upscaler::build_render_meta("seedvr2", state_); }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;

    upscaler::Config plan = upscaler::make_config(base, linear::Format::bf16);
    const Options plan_opts = parse(base);
    plan.vae_path = resolve_vae_path(base, plan_opts);

    if (plan.ckpt_path.empty()) throw parse::ValidationError("seedvr2: checkpoint path is empty", "upscaler");
    if (plan.vae_path.empty())
      throw parse::ValidationError("seedvr2: EMA VAE not found (pass :vae=<path>)", "upscaler");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt)
      throw parse::ValidationError(parse::utf8_from_path(plan.ckpt_path) + ": not a SeedVR2 checkpoint", "upscaler");
    const ArchConfig plan_arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan_arch, plan_opts);

    const Safetensors vae_st(plan.vae_path);
    if (!vae_st.has("encoder.conv_in.weight") || !vae_st.has("decoder.conv_out.weight"))
      throw parse::ValidationError(parse::utf8_from_path(plan.vae_path) + ": not a valid SeedVR2 EMA VAE checkpoint",
                                   "upscaler");

    const std::size_t elem_bytes = (plan.target_format == linear::Format::int8) ? 1u : 2u;
    const std::size_t mlp_mult = (plan_arch.mlp_kind == MlpKind::swiglu) ? 3u : 2u;
    const std::size_t per_blk =
        2u * (4u * std::size_t(plan_arch.dim) * plan_arch.dim +
              mlp_mult * std::size_t(plan_arch.dim) * plan_arch.mlp_hidden) *
        elem_bytes;
    const std::size_t eager_need = std::size_t(plan_arch.depth) * per_blk + (std::size_t(2048) << 20);
    upscaler::apply_configure(state_, arch_, opts_, dit_, vae_, cancel_flag_, dit_st, plan, plan_arch, plan_opts,
                              eager_need, profile, stream);
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!state_.configured) throw std::runtime_error("seedvr2: pipeline is not configured");
    gpu::DeviceGuard dg(state_.cfg.device);
    throw_if_cancelled(cancel_flag_);

    const engine::MediaInputView media = engine::require_media_input(in, "seedvr2");
    const std::uint8_t* src_rgb = media.rgb;
    const int t_in = media.frames;
    const int h_in = media.height;
    const int w_in = media.width;
    const float in_fps = media.fps;

    const auto [target_h, target_w] = upscaler::resolve_target_dims(
        in.height, in.width, std::max(2, static_cast<int>(std::llround(double(h_in) * opts_.scale))),
        std::max(2, static_cast<int>(std::llround(double(w_in) * opts_.scale))), "seedvr2");

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(state_.cfg.device)); };

    const auto [out_h, out_w] = upscaler::round_output_dims(target_h, target_w, t_in, "seedvr2");
    const std::size_t resized_bytes = os::checked_rgb_bytes(t_in, target_h, target_w);
    const std::size_t out_bytes = os::checked_rgb_bytes(t_in, out_h, out_w);
    constexpr std::size_t k_max_sz = std::numeric_limits<std::size_t>::max();
    const std::size_t dec_f32_bytes =
        (resized_bytes > k_max_sz / sizeof(float)) ? k_max_sz : (resized_bytes * sizeof(float));
    gpu::require_host_memory(vram::sat_add(vram::sat_add(resized_bytes, dec_f32_bytes), out_bytes),
                             "seedvr2 materialized clip");
    engine::ProgressMeta pm =
        upscaler::make_progress_meta(state_, dit_.is_loaded() ? dit_.resident_blocks() : arch_.depth, arch_.depth);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    const std::vector<std::uint8_t> resized_u8 = tela::vae::fit_frames(src_rgb, t_in, w_in, h_in, target_w, target_h);
    const auto [h_pad, w_pad] = pad_spatial_dims(target_h, target_w, 16);
    const int t_pad = pad_temporal_frames(t_in);
    const int t_lat = (t_pad - 1) / 4 + 1;
    const int h_lat = h_pad / 8;
    const int w_lat = w_pad / 8;

    const Safetensors vae_st(state_.cfg.vae_path);
    const std::size_t enc_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1) << 30);
    upscaler::evict_or_park_dit_for_vae(dit_, state_, enc_need, stream);
    const auto t_enc0 = Clock::now();
    vae_.load_encoder(vae_st, stream);
    bool enc_tiled = false;
    const std::vector<float> z_cond =
        vae_.encode(resized_u8.data(), t_in, target_h, target_w, opts_.tile_size, opts_.tile_overlap,
                    state_.cfg.vram_budget_bytes, stream, &enc_tiled);
    sample_peak();
    if (state_.cfg.is_oneshot || vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes) <
                                     vram::sat_add(dit_.host_bytes(), std::size_t(512) << 20))
      vae_.release_vram();
    else
      vae_.release_encoder();
    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    throw_if_cancelled(cancel_flag_);
    if (upscaler::ensure_dit_loaded(dit_, state_, arch_, res.restore_ms, stream)) sample_peak();
    pm.resident_blocks = dit_.resident_blocks();
    const int streamed_blocks = arch_.depth - dit_.resident_blocks();

    const auto t_samp0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);
    const std::size_t dit_avail = vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes);
    const int eff_batch = (opts_.batch_frames > 0) ? opts_.batch_frames
                                                   : pick_auto_batch_frames(t_lat, h_lat, w_lat, arch_.dim, dit_avail);
    int eff_overlap = 0;
    const std::vector<TemporalChunk> chunks = make_temporal_chunks(t_lat, eff_batch, opts_.temporal_overlap, eff_overlap);
    if (chunks.size() > 1) {
      const std::string msg = std::format("SeedVR2 DiT split {} latent frames into {} temporal chunks (overlap={})",
                                          t_lat, chunks.size(), eff_overlap);
      perf::state().note("seedvr2_temporal_chunked", msg.c_str());
    }

    const std::uint64_t base_seed = opts_.seed.value_or(in.seed);
    const std::size_t hw_l = std::size_t(h_lat) * w_lat;
    std::vector<float> z_merged(std::size_t(k_latent_channels) * t_lat * hw_l, 0.0f);
    int filled = 0;

    Arena chunk_arena;
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      throw_if_cancelled(cancel_flag_);
      const TemporalChunk& ch = chunks[ci];
      const std::size_t chunk_elems = std::size_t(k_latent_channels) * ch.len * hw_l;
      const bool do_cfg = (opts_.cfg > 1.0f);
      Bump cb{};
      (void)cb.alloc<float>(chunk_elems);
      (void)cb.alloc<float>(chunk_elems);
      (void)cb.alloc<float>(chunk_elems);
      if (do_cfg) (void)cb.alloc<float>(chunk_elems);
      chunk_arena.resize(cb.bytes());

      Bump rb = Bump::over(chunk_arena.at(0), chunk_arena.capacity());
      float* x_dev = rb.alloc<float>(chunk_elems);
      float* cond_dev = rb.alloc<float>(chunk_elems);
      float* v_dev = rb.alloc<float>(chunk_elems);
      float* v_neg_dev = do_cfg ? rb.alloc<float>(chunk_elems) : nullptr;

      std::vector<float> cond_host(chunk_elems);
      for (int c = 0; c < k_latent_channels; ++c) {
        const float* s = z_cond.data() + (std::size_t(c) * t_lat + ch.start) * hw_l;
        float* d = cond_host.data() + std::size_t(c) * ch.len * hw_l;
        std::memcpy(d, s, std::size_t(ch.len) * hw_l * sizeof(float));
      }
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(cond_dev, cond_host.data(), chunk_elems * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
      }

      ops::fill_normal(x_dev, chunk_elems, base_seed + ci, opts_.noise_scale, stream);

      const int steps = std::max(1, opts_.steps);
      for (int k = 0; k < steps; ++k) {
        throw_if_cancelled(cancel_flag_);
        const auto t_step0 = Clock::now();
        const float sigma = float(steps - k) / float(steps);
        const float sigma_next = float(steps - k - 1) / float(steps);
        const float dt = sigma_next - sigma;

        upscaler::BlockProgress bcb{fn, ctx, k, steps, out_w, out_h, t_in, &pm, stream};

        int same_len_chunks = 0;
        for (const TemporalChunk& other : chunks) same_len_chunks += (other.len == ch.len) ? 1 : 0;
        const int shape_calls = same_len_chunks * steps * (do_cfg ? 2 : 1);
        dit_.forward(x_dev, cond_dev, v_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, false, state_.cfg.cuda_graph,
                     state_.cfg.vram_budget_bytes, stream, fn ? &upscaler::BlockProgress::on_block : nullptr, &bcb,
                     shape_calls);
        if (do_cfg) {
          dit_.forward(x_dev, cond_dev, v_neg_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, true, state_.cfg.cuda_graph,
                       state_.cfg.vram_budget_bytes, stream, nullptr, nullptr, shape_calls);
          model::steps::cfg_combine(v_dev, v_neg_dev, opts_.cfg, chunk_elems, stream);
        }
        model::steps::linear(x_dev, v_dev, nullptr, nullptr, nullptr, chunk_elems, {1.0f, dt, 0.f, 0.f, 0.f}, stream);
        gpu::sync_download(stream);
        sample_peak();
        const double step_elapsed = elapsed_ms(t_step0);
        res.step_ms.push_back(step_elapsed);
        pm.dit_ms = (pm.dit_ms < 0.0 ? 0.0 : pm.dit_ms) + step_elapsed;
        pm.stage_ms = step_elapsed;
        emit_progress(fn, ctx, TELA_STAGE_STEP_X0, k, steps, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
      }

      std::vector<float> chunk_out(chunk_elems);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(chunk_out.data(), x_dev, chunk_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
      }

      if (ci == 0) {
        for (int c = 0; c < k_latent_channels; ++c) {
          std::memcpy(z_merged.data() + std::size_t(c) * t_lat * hw_l,
                      chunk_out.data() + std::size_t(c) * ch.len * hw_l, std::size_t(ch.len) * hw_l * sizeof(float));
        }
        filled = ch.len;
      } else {
        const int fade = (eff_overlap > 0) ? std::min(filled - ch.start, ch.len) : 0;
        const std::vector<float> w_prev = hann_crossfade_weights(fade);
        for (int c = 0; c < k_latent_channels; ++c) {
          float* dst_c = z_merged.data() + std::size_t(c) * t_lat * hw_l;
          const float* src_c = chunk_out.data() + std::size_t(c) * ch.len * hw_l;
          for (int fi = 0; fi < fade; ++fi) {
            const float wp = w_prev[static_cast<std::size_t>(fi)];
            const float wn = 1.0f - wp;
            float* dm = dst_c + std::size_t(ch.start + fi) * hw_l;
            const float* sm = src_c + std::size_t(fi) * hw_l;
            for (std::size_t p = 0; p < hw_l; ++p) dm[p] = dm[p] * wp + sm[p] * wn;
          }
          if (ch.len > fade) {
            std::memcpy(dst_c + std::size_t(ch.start + fade) * hw_l, src_c + std::size_t(fade) * hw_l,
                        std::size_t(ch.len - fade) * hw_l * sizeof(float));
          }
        }
        filled = ch.start + ch.len;
      }
    }
    chunk_arena.release();
    res.sample_ms = elapsed_ms(t_samp0);
    pm.dit_ms = res.sample_ms;

    const std::size_t dec_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1536) << 20);
    upscaler::evict_or_park_dit_for_vae(dit_, state_, dec_need, stream);

    throw_if_cancelled(cancel_flag_);
    const auto t_dec0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, opts_.steps, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    gpu::require_host_memory(vram::sat_add(dec_f32_bytes, out_bytes), "seedvr2 decoded f32 + output frames");
    vae_.load_decoder(vae_st, stream);
    bool dec_tiled = false;
    std::vector<float> dec_f32 =
        vae_.decode(z_merged.data(), t_lat, h_lat, w_lat, t_in, target_h, target_w, opts_.tile_size, opts_.tile_overlap,
                    state_.cfg.vram_budget_bytes, stream, &dec_tiled);
    sample_peak();
    vae_.release_vram();

    const std::size_t target_frame_elems = std::size_t(target_h) * target_w * 3;
    const std::size_t out_frame_bytes = std::size_t(out_h) * out_w * 3;
    gpu::require_host_memory(out_bytes, "seedvr2 output frames");
    res.frames.resize(out_bytes);

    const std::size_t cf_ws = color_fix::workspace_bytes(target_h, target_w, opts_.color_fix);
    Bump cf_m{};
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<std::uint8_t>(target_frame_elems);
    (void)cf_m.alloc<std::uint8_t>(out_frame_bytes);
    if (cf_ws > 0) (void)cf_m.alloc<std::byte>(cf_ws);
    Arena cf_arena;
    cf_arena.resize(cf_m.bytes());

    Bump cf_b = Bump::over(cf_arena.at(0), cf_arena.capacity());
    float* content_dev = cf_b.alloc<float>(target_frame_elems);
    float* style_dev = cf_b.alloc<float>(target_frame_elems);
    float* fixed_dev = cf_b.alloc<float>(target_frame_elems);
    auto* style_u8_dev = cf_b.alloc<std::uint8_t>(target_frame_elems);
    auto* u8_dev = cf_b.alloc<std::uint8_t>(out_frame_bytes);
    void* ws_dev = cf_ws > 0 ? cf_b.alloc<std::byte>(cf_ws) : nullptr;

    const std::size_t content_bytes = target_frame_elems * sizeof(float);
    const std::size_t cf_stage_bytes =
        round_up(content_bytes, std::size_t(256)) + round_up(target_frame_elems, std::size_t(256)) +
        round_up(out_frame_bytes, std::size_t(256));
    std::unique_ptr<Pinned> cf_stage = try_pin(cf_stage_bytes, os::host_pin_headroom_bytes());
    auto* content_pin = reinterpret_cast<float*>(cf_stage->data());
    auto* style_u8_pin = reinterpret_cast<std::uint8_t*>(cf_stage->data() + round_up(content_bytes, std::size_t(256)));
    auto* out_u8_pin = reinterpret_cast<std::uint8_t*>(cf_stage->data() + round_up(content_bytes, std::size_t(256)) +
                                                       round_up(target_frame_elems, std::size_t(256)));

    for (int f = 0; f < t_in; ++f) {
      throw_if_cancelled(cancel_flag_);
      const float* dec_frame = dec_f32.data() + std::size_t(f) * target_frame_elems;
      const std::uint8_t* ref_u8 = resized_u8.data() + std::size_t(f) * target_frame_elems;
      std::memcpy(content_pin, dec_frame, content_bytes);
      std::memcpy(style_u8_pin, ref_u8, target_frame_elems);
      CUDA_CHECK(cudaMemcpyAsync(content_dev, content_pin, content_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(style_u8_dev, style_u8_pin, target_frame_elems, cudaMemcpyHostToDevice, stream));
      vae_ops::rgb_u8_to_f32_norm(style_u8_dev, style_dev, target_frame_elems, stream);
      color_fix::apply(content_dev, style_dev, fixed_dev, ws_dev, cf_ws, target_h, target_w, opts_.color_fix, stream);
      vae_ops::f32_to_rgb_u8(fixed_dev, u8_dev, 1, target_h, target_w, out_h, out_w, stream);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(out_u8_pin, u8_dev, out_frame_bytes, cudaMemcpyDeviceToHost, stream));
      }
      std::memcpy(res.frames.data() + std::size_t(f) * out_frame_bytes, out_u8_pin, out_frame_bytes);
    }
    sample_peak();
    upscaler::finalize_render(res, pm, fn, ctx, t_total0, t_dec0, opts_.steps, arch_.depth, streamed_blocks, state_.cc,
                              out_w, out_h, t_in, in_fps, peak_vram);
    return res;
  }

  void free_vram(cudaStream_t stream) override { upscaler::park_stage_vram(state_.cfg.device, dit_, vae_, stream); }

  void release_vram(cudaStream_t stream) noexcept override {
    upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, stream);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.encoder_weight_bytes() + vae_.decoder_weight_bytes();
  }

  engine::ResidencyStatus residency_status() const noexcept override { return upscaler::dit_residency_status(dit_); }

 private:
  upscaler::RuntimeState state_{};
  ArchConfig arch_{};
  Options opts_{};
  const std::atomic<bool>* cancel_flag_ = nullptr;
  SeedVr2Dit dit_;
  SeedVr2Vae vae_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "seedvr2";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<SeedVr2Pipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}
