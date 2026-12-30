#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/perf.h"
#include "engine/inpaint.h"
#include "models/common/fit.h"
#include "models/common/liteca.h"
#include "models/common/sampler.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/h3/av_latent.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_graph.h"
#include "models/h3/latent_upscaler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::model {

std::vector<float> refvsr_sigma_schedule(float sigma, int steps, float shift) {
  TELA_CHECK(steps == 1 || steps == 2, "refvsr_sigma_schedule: steps must be 1 or 2");
  TELA_CHECK(std::isfinite(sigma) && sigma > 0.f && sigma <= 1.f, "refvsr_sigma_schedule: sigma must be in (0, 1]");
  TELA_CHECK(std::isfinite(shift) && shift > 0.f, "refvsr_sigma_schedule: shift must be positive");
  const double s = double(shift);
  const double start = double(sigma) / (s - (s - 1.0) * double(sigma));
  std::vector<float> sigmas(std::size_t(steps) + 1, 0.f);
  sigmas[0] = sigma;
  for (int i = 1; i < steps; ++i) {
    const double clock = start * double(steps - i) / double(steps);
    sigmas[std::size_t(i)] = float((s * clock) / (1.0 + (s - 1.0) * clock));
  }
  sigmas[std::size_t(steps)] = 0.f;
  return sigmas;
}

}

namespace tela::models::h3 {
namespace {

int round_to_32(double v) noexcept { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); }

bool has_explicit_knot_list(const model::Options& opts) noexcept {
  return opts.has_explicit_knots && opts.pack.knots.size() >= 2;
}

std::vector<float> build_split_full_schedule(const model::Options& opts, const model::StepHead& head, int total) {
  if (has_explicit_knot_list(opts)) {
    if (int(opts.pack.knots.size()) - 1 != total) {
      throw engine::ValidationError(
          std::format("latent-upscaler: explicit --knots has {} steps, expected {}+{}={}",
                      int(opts.pack.knots.size()) - 1, opts.latent_upscaler.stage1_steps,
                      opts.latent_upscaler.stage2_steps, total),
          "latent-upscaler");
    }
    return opts.pack.knots;
  }
  if (opts.steps > 0 && opts.steps != total) {
    throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", opts.steps,
                                              opts.latent_upscaler.stage1_steps, opts.latent_upscaler.stage2_steps,
                                              total),
                                  "latent-upscaler");
  }
  if (total == 6 && head.kind == model::HeadKind::plain && opts.steps == 0 &&
      opts.pack.sampler != model::Sampler::piflow) {
    return {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  }
  const float final_scale =
      (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
  return model::shifted_schedule(total, opts.pack.shift_video, 1.0f, final_scale);
}

std::vector<float> unscale_audio_latent(std::span<const float> audio, float audio_scale) {
  std::vector<float> out(audio.begin(), audio.end());
  if (audio_scale != 1.0f && audio_scale != 0.0f) {
    const float inv = 1.0f / audio_scale;
    for (float& v : out) v *= inv;
  }
  return out;
}

}

std::pair<int, int> resolve_upscale_target_size(const model::LatentUpscalerSpec& spec, int src_w, int src_h) {
  if (spec.same_size) return {src_w, src_h};
  if (spec.width > 0 && spec.height > 0) return {spec.width, spec.height};
  return {round_to_32(double(src_w) * spec.scale), round_to_32(double(src_h) * spec.scale)};
}

RefvsrFraming plan_refvsr_framing(int src_frames, int src_w, int src_h, int requested_frames,
                                  const model::LatentUpscalerSpec& spec) {
  TELA_CHECK(src_frames > 0 && src_w > 0 && src_h > 0, "refvsr: invalid source video geometry");
  const int count = requested_frames > 0 ? std::min(src_frames, requested_frames) : src_frames;
  const int native_frames = std::max(5, engine::round_up_frames(count));
  const bool explicit_wh = spec.width > 0 && spec.height > 0;
  const int ow = explicit_wh ? spec.width : std::max(2, (int(std::floor(double(spec.scale) * double(src_w))) / 2) * 2);
  const int oh = explicit_wh ? spec.height : std::max(2, (int(std::floor(double(spec.scale) * double(src_h))) / 2) * 2);
  const double eff_scale = explicit_wh
                               ? std::max({double(spec.scale), double(ow) / double(src_w), double(oh) / double(src_h)})
                               : double(spec.scale);
  const int cw = 128 * std::max(1, int(std::ceil(std::max(double(src_w), double(ow) / eff_scale) / 128.0)));
  const int ch = 128 * std::max(1, int(std::ceil(std::max(double(src_h), double(oh) / eff_scale) / 128.0)));
  const auto ceil32 = [](int v) { return ((v + 31) / 32) * 32; };
  const int stage2_w = std::max(round_to_32(double(cw) * eff_scale), ceil32(ow));
  const int stage2_h = std::max(round_to_32(double(ch) * eff_scale), ceil32(oh));
  return {.active = true,
          .src_frames = count,
          .native_frames = native_frames,
          .src_width = src_w,
          .src_height = src_h,
          .pad_width = cw,
          .pad_height = ch,
          .pad_left = (cw - src_w) / 2,
          .pad_top = (ch - src_h) / 2,
          .stage2_width = stage2_w,
          .stage2_height = stage2_h,
          .crop_x = (stage2_w - ow) / 2,
          .crop_y = (stage2_h - oh) / 2,
          .out_width = ow,
          .out_height = oh};
}

std::vector<std::uint8_t> edge_pad_video_rgb(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                                             const RefvsrFraming& f) {
  TELA_CHECK(rgb != nullptr && src_frames > 0 && src_w == f.src_width && src_h == f.src_height && f.active,
             "edge_pad_video_rgb: invalid input or framing");
  const int copy_frames = std::min(src_frames, f.src_frames);
  const std::size_t src_frame_bytes = std::size_t(src_h) * src_w * 3;
  const std::size_t dst_frame_bytes = std::size_t(f.pad_height) * f.pad_width * 3;
  std::vector<std::uint8_t> out(std::size_t(f.native_frames) * dst_frame_bytes);
  for (int fi = 0; fi < copy_frames; ++fi) {
    const std::uint8_t* sf = rgb + std::size_t(fi) * src_frame_bytes;
    std::uint8_t* df = out.data() + std::size_t(fi) * dst_frame_bytes;
    for (int y = 0; y < f.pad_height; ++y) {
      const int sy = std::clamp(y - f.pad_top, 0, src_h - 1);
      const std::uint8_t* srow = sf + std::size_t(sy) * src_w * 3;
      std::uint8_t* drow = df + std::size_t(y) * f.pad_width * 3;
      for (int x = 0; x < f.pad_left; ++x) std::memcpy(drow + std::size_t(x) * 3, srow, 3);
      std::memcpy(drow + std::size_t(f.pad_left) * 3, srow, std::size_t(src_w) * 3);
      const std::uint8_t* last_px = srow + std::size_t(src_w - 1) * 3;
      for (int x = f.pad_left + src_w; x < f.pad_width; ++x) std::memcpy(drow + std::size_t(x) * 3, last_px, 3);
    }
  }
  const std::uint8_t* tail = out.data() + std::size_t(copy_frames - 1) * dst_frame_bytes;
  for (int fi = copy_frames; fi < f.native_frames; ++fi)
    std::memcpy(out.data() + std::size_t(fi) * dst_frame_bytes, tail, dst_frame_bytes);
  return out;
}

void init_refvsr_canvas(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                        const model::LatentUpscalerSpec& spec, std::string_view mode_label, tela_inputs& eff,
                        CanvasState& canvas) {
  TELA_CHECK(rgb != nullptr && src_frames >= 1, "refvsr: canvas video has no frames");
  const RefvsrFraming f = plan_refvsr_framing(src_frames, src_w, src_h, eff.frames, spec);
  canvas.active = true;
  canvas.frames = f.native_frames;
  canvas.width = f.pad_width;
  canvas.height = f.pad_height;
  canvas.refvsr_framing = f;
  canvas.orig_rgb = edge_pad_video_rgb(rgb, src_frames, src_w, src_h, f);
  eff.width = f.pad_width;
  eff.height = f.pad_height;
  eff.frames = f.native_frames;
  log("refvsr", std::format("mode={} src={}x{}x{} padded={}x{}x{} stage2={}x{} out={}x{}", mode_label, f.src_width,
                            f.src_height, f.src_frames, f.pad_width, f.pad_height, f.native_frames, f.stage2_width,
                            f.stage2_height, f.out_width, f.out_height));
}

plan::Settings effective_attention(const model::Options& opts) noexcept {
  plan::Settings s = opts.attention;
  if (opts.codec_opsd.mode == engine::RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit &&
      s.step_cache != plan::StepCache::liteca) {
    s.step_cache = plan::StepCache::reuse, s.reuse_blocks = model::block_count, s.reuse_anchor = 0,
    s.reuse_adaptive = false;
  }
  return s;
}

plan::Settings stage2_attention(const model::Options& opts, const plan::Settings& base) noexcept {
  plan::Settings out = base;
  if (opts.latent_upscaler.stage2_spark_warmup) {
    out.warmup = *opts.latent_upscaler.stage2_spark_warmup;
    out.warmup_explicit = true;
    return out;
  }
  const float refvsr_sigma = opts.latent_upscaler.denoise > 0.f ? opts.latent_upscaler.denoise : 0.5f;
  if (!out.warmup_explicit &&
      (opts.latent_upscaler.mode == model::LatentUpscaleMode::split ||
       (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr && refvsr_sigma <= 0.5f))) {
    out.warmup = 0.f;
  }
  return out;
}

plan::Settings stage2_attention(const model::Options& opts) noexcept {
  return stage2_attention(opts, effective_attention(opts));
}

bool carry_standalone_canvas_audio(bool skip_stage1_dit, bool has_canvas_audio, engine::AudioMode audio_mode,
                                   engine::AudioWindow audio_window) noexcept {
  return skip_stage1_dit && has_canvas_audio && !engine::is_partial_audio_lock(audio_mode, audio_window);
}

engine::AudioMode stage2_audio_mode(model::LatentUpscaleMode mode, engine::AudioMode stage1_mode,
                                    bool has_audio_latent, engine::AudioWindow audio_window) noexcept {
  const bool stage1_generated =
      stage1_mode == engine::AudioMode::generate || engine::is_partial_audio_lock(stage1_mode, audio_window);
  if ((mode == model::LatentUpscaleMode::refine || mode == model::LatentUpscaleMode::refvsr) &&
      stage1_generated && has_audio_latent)
    return engine::AudioMode::locked_latent;
  return stage1_mode;
}

engine::PackSettings stage2_pack_settings(const model::Options& opts, const TwoStagePlan& plan,
                                          const engine::Geometry& stage1_geom, engine::PackSettings base,
                                          bool has_stage1_audio) {
  base.knots = plan.stage2_knots;
  base.denoise = 1.0f;
  base.resume_step = 0;
  base.prefix_noise_aug = 0.f;
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    base.sampler = model::Sampler::euler;
    base.visual_aug = model::k_refvsr_visual_aug;
    base.audio_aug = 1.0f;
  }
  if (opts.latent_upscaler.stage2_sampler) base.sampler = *opts.latent_upscaler.stage2_sampler;
  if (!base.sheet_megapixels && base.sheet_short_edge <= 0 && !base.is_image_model) {
    base.sheet_megapixels = double(stage1_geom.width) * double(stage1_geom.height) / (1024.0 * 1024.0);
  }
  base.audio_mode =
      stage2_audio_mode(opts.latent_upscaler.mode, base.audio_mode, has_stage1_audio, base.audio_window);
  return base;
}

void apply_split_audio_carry(model::LatentUpscaleMode mode, engine::AudioMode audio_mode, int stage1_stop_step,
                             std::vector<float>& stage1_audio_state,
                             std::vector<std::vector<float>>& stage1_step_noise_audio,
                             model::Request& stage2_req, engine::AudioWindow audio_window) noexcept {
  const bool carry =
      audio_mode == engine::AudioMode::generate || engine::is_partial_audio_lock(audio_mode, audio_window);
  if (mode != model::LatentUpscaleMode::split || !carry || stage1_audio_state.empty()) return;
  if (stage2_req.audio.size() == stage1_audio_state.size()) stage2_req.audio = std::move(stage1_audio_state);
  if (stage1_stop_step > 0 &&
      stage1_step_noise_audio.size() >= std::size_t(stage1_stop_step) + stage2_req.step_noise_audio.size()) {
    for (std::size_t i = 0; i < stage2_req.step_noise_audio.size(); ++i) {
      std::vector<float>& src = stage1_step_noise_audio[std::size_t(stage1_stop_step) + i];
      if (src.size() == stage2_req.step_noise_audio[i].size()) stage2_req.step_noise_audio[i] = std::move(src);
    }
  }
}

void resolve_latent_upscaler_mode(model::LatentUpscalerSpec& spec, bool has_spatial_residual, bool emit_log) {
  if (!spec.has_checkpoint()) return;
  if (has_spatial_residual) {
    if (spec.mode == model::LatentUpscaleMode::split)
      throw engine::ValidationError(
          "latent-upscaler: TaoMate-RefVSR upsampler cannot be combined with :<S1>+<S2> split mode",
          "latent-upscaler");
    if (spec.refine_steps > 2)
      throw engine::ValidationError(
          std::format("latent-upscaler: TaoMate-RefVSR upsampler only supports :steps=1 or :steps=2, got :steps={}",
                      spec.refine_steps),
          "latent-upscaler");
    spec.mode = model::LatentUpscaleMode::refvsr;
    if (spec.denoise <= 0.f) spec.denoise = 0.5f;
    if (emit_log)
      log("latent_upscaler",
          std::format("auto-detected TaoMate-RefVSR upsampler (denoise={:g} steps={})", spec.denoise,
                      spec.refvsr_steps()));
  } else if (spec.refine_steps > 0 && spec.mode != model::LatentUpscaleMode::refine) {
    throw engine::ValidationError(
        "latent-upscaler: :steps=<1|2> is only supported on TaoMate-RefVSR upsamplers (or with :denoise=<d>)",
        "latent-upscaler");
  }
}

void check_latent_upscaler_guards(const model::Options& parsed, const engine::Options& common) {
  const auto& lu = parsed.latent_upscaler;
  if (lu.active() && common.upscaler.has_value())
    throw engine::ValidationError("latent-upscaler: cannot be combined with pixel --upscaler", "latent-upscaler");
  if (parsed.stop_after_step > 0 && common.upscaler.has_value())
    throw engine::ValidationError("stop-after-step: cannot be combined with pixel --upscaler", "stop-after-step");
  if (lu.active() && lu.mode == model::LatentUpscaleMode::upscale_only && !parsed.dwd_adapter.empty())
    throw engine::ValidationError(
        "latent-upscaler: upscale-only mode cannot be combined with --dwd-adapter (add :<S1>+<S2> or :denoise=<d>)",
        "latent-upscaler");
  if (lu.active() && (parsed.stop_after_step > 0 || parsed.pack.resume_step > 0))
    throw engine::ValidationError("latent-upscaler: cannot be combined with --stop-after-step or --resume-step",
                                  "latent-upscaler");
  if (lu.active() && parsed.pack.is_remake)
    throw engine::ValidationError("latent-upscaler: cannot be combined with --remake", "latent-upscaler");
  if (lu.active() && parsed.pack.is_facefix)
    throw engine::ValidationError("latent-upscaler: cannot be combined with --facefix", "latent-upscaler");
  const bool stage2_mask_lock =
      (lu.mode == model::LatentUpscaleMode::split || lu.mode == model::LatentUpscaleMode::refine) &&
      !parsed.canvas.empty() && !parsed.mask.empty() && !av_latent::is_path(parsed.canvas);
  const bool refvsr_canvas = lu.mode == model::LatentUpscaleMode::refvsr && !parsed.canvas.empty() &&
                             parsed.mask.empty() && !av_latent::is_path(parsed.canvas);
  if (lu.active() && (!parsed.canvas.empty() || !parsed.mask.empty()) && !stage2_mask_lock && !refvsr_canvas)
    throw engine::ValidationError(
        "latent-upscaler: --canvas/--mask needs a two-stage mode (:<S1>+<S2> or :denoise=<d>), a media --canvas and "
        "a --mask (or a TaoMate-RefVSR upsampler with --canvas and no --mask)",
        "latent-upscaler");
  if (lu.active() && lu.mode != model::LatentUpscaleMode::upscale_only && !parsed.controlnet.empty())
    throw engine::ValidationError(
        "latent-upscaler: two-stage split/refine mode cannot be combined with --controlnet (use upscale-only :x2)",
        "controlnet");
  const bool has_knots = has_explicit_knot_list(parsed);
  if (lu.active() && lu.mode == model::LatentUpscaleMode::split) {
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("latent-upscaler: :<S1>+<S2> split mode cannot be combined with --denoise < 1.0",
                                    "latent-upscaler");
    const int total = lu.stage1_steps + lu.stage2_steps;
    if (!has_knots && parsed.steps > 0 && parsed.steps != total)
      throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", parsed.steps,
                                                lu.stage1_steps, lu.stage2_steps, total),
                                    "latent-upscaler");
    if (has_knots && int(parsed.pack.knots.size()) - 1 != total)
      throw engine::ValidationError(std::format("latent-upscaler: --knots has {} steps, expected {}+{}={}",
                                                int(parsed.pack.knots.size()) - 1, lu.stage1_steps, lu.stage2_steps,
                                                total),
                                    "latent-upscaler");
    if (lu.split_sigma > 0.f && has_knots &&
        !(lu.split_sigma < parsed.pack.knots[std::size_t(lu.stage1_steps - 1)]))
      throw engine::ValidationError("latent-upscaler: :split sigma must be < stage1 final sigma", "latent-upscaler");
  }
  const int known_steps = has_knots ? int(parsed.pack.knots.size()) - 1 : (parsed.steps > 0 ? parsed.steps : 0);
  if (parsed.stop_after_step > 0 && known_steps > 0 && parsed.stop_after_step >= known_steps)
    throw engine::ValidationError(
        std::format("stop-after-step={} must be < total steps ({})", parsed.stop_after_step, known_steps),
        "stop-after-step");
  if (parsed.pack.resume_step > 0) {
    if (parsed.canvas.empty() || !av_latent::is_path(parsed.canvas))
      throw engine::ValidationError("resume-step: requires a latent --canvas <file.safetensors>", "resume-step");
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("resume-step: cannot be combined with --denoise < 1.0", "resume-step");
    if (known_steps > 0 && parsed.pack.resume_step >= known_steps)
      throw engine::ValidationError(
          std::format("resume-step={} must be < total steps ({})", parsed.pack.resume_step, known_steps),
          "resume-step");
  }
}

void apply_stage2_canvas_lock(std::span<const float> lifted, engine::Canvas& canvas) {
  TELA_CHECK(lifted.size() == canvas.latent.size() && lifted.size() == canvas.mask.size(),
             std::format("canvas lock: {} lifted, {} canvas, {} mask values", lifted.size(), canvas.latent.size(),
                         canvas.mask.size()));
  std::vector<float> blended(lifted.size());
  for (std::size_t i = 0; i < lifted.size(); ++i) {
    const float m = std::clamp(canvas.mask[i], 0.f, 1.f);
    blended[i] =
        (m <= 0.f) ? canvas.latent[i] : (m >= 1.f) ? lifted[i] : (lifted[i] * m + canvas.latent[i] * (1.f - m));
  }
  canvas.init_latent = std::move(blended);
}

TwoStagePlan plan_two_stage_schedule(const model::Options& opts, const model::StepHead& head) {
  const model::LatentUpscalerSpec& spec = opts.latent_upscaler;
  TwoStagePlan p{};
  if (!spec.active()) return p;
  p.active = true;

  auto count_nfes = [](model::Sampler sampler, std::span<const float> knots, int stop_after = 0) {
    if (stop_after > 0 && stop_after + 1 < int(knots.size())) knots = knots.first(std::size_t(stop_after + 1));
    return knots.size() >= 2 ? model::nfe_count(sampler, knots) : 0;
  };

  if (spec.mode == model::LatentUpscaleMode::upscale_only) {
    p.stage1_knots = opts.pack.knots;
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    return p;
  }
  if (spec.mode == model::LatentUpscaleMode::refine) {
    p.stage1_knots = opts.pack.knots;
    p.stage2_knots =
        engine::inpaint::denoise_sigmas(opts.pack.knots, spec.denoise, opts.pack.shift_video, spec.refine_steps);
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(opts.pack.sampler), p.stage2_knots);
    p.split_sigma = p.stage2_knots.front();
    return p;
  }
  if (spec.mode == model::LatentUpscaleMode::refvsr) {
    const float sigma = spec.denoise > 0.f ? spec.denoise : 0.5f;
    p.stage1_knots = opts.pack.knots;
    p.stage2_knots = model::refvsr_sigma_schedule(sigma, spec.refvsr_steps(), opts.pack.shift_video);
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(model::Sampler::euler), p.stage2_knots);
    p.split_sigma = sigma;
    return p;
  }

  const int s1 = spec.stage1_steps;
  const int s2 = spec.stage2_steps;
  const std::vector<float> full = build_split_full_schedule(opts, head, s1 + s2);
  const float default_split = full[std::size_t(s1)];
  const float sigma_split = (spec.split_sigma > 0.f) ? spec.split_sigma : default_split;
  if (spec.split_sigma > 0.f && !(sigma_split > 0.f && sigma_split < full[std::size_t(s1 - 1)])) {
    throw engine::ValidationError(std::format("latent-upscaler: split={:g} must be in (0, {:.4f})", sigma_split,
                                              full[std::size_t(s1 - 1)]),
                                  "latent-upscaler");
  }

  p.stage1_stop_after_step = s1;
  p.split_sigma = sigma_split;
  if (spec.split_sigma > 0.f) {
    p.stage1_knots.assign(full.begin(), full.begin() + s1);
    p.stage1_knots.push_back(sigma_split);
    p.stage1_knots.push_back(0.f);
    if (s2 == 1) {
      p.stage2_knots = {sigma_split, 0.f};
    } else {
      const float final_scale =
          (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
      p.stage2_knots = model::shifted_schedule(s2, opts.pack.shift_video,
                                               model::shift_sigma(sigma_split, opts.pack.shift_video, 1.0f),
                                               final_scale);
      p.stage2_knots.front() = sigma_split;
    }
  } else {
    p.stage1_knots = full;
    p.stage2_knots.assign(full.begin() + s1, full.end());
  }
  p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots, p.stage1_stop_after_step);
  p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(opts.pack.sampler), p.stage2_knots);
  return p;
}

std::vector<engine::ProgressBand> planned_two_stage_bands(const TwoStagePlan& plan, int stage1_windows) {
  if (!plan.active || plan.skip_stage1_dit || plan.stage2_steps <= 0) return {{0, 1, 0.0, 1.0}};
  const double w1 = double(std::max(1, plan.stage1_steps) * std::max(1, stage1_windows));
  const double w2 = double(std::max(1, plan.stage2_steps) * std::max(1, plan.stage2_windows));
  return engine::compute_progress_bands(std::array<double, 2>{w1, w2});
}

void check_two_stage_upfront(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(), [](const engine::GuideClipSpec& gc) {
        return gc.mode == engine::AnchorMode::mask;
      }))
    throw engine::ValidationError("--extend cannot be combined with --latent-upscaler (use --extend <clip>:soft)",
                                  "extend");
  s.two_stage = plan_two_stage_schedule(opts, model.weights.head);
  s.two_stage.skip_stage1_dit = (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr && s.canvas.active);
  const auto [w2, h2] = s.canvas.refvsr_framing.active
                            ? std::pair<int, int>{s.canvas.refvsr_framing.stage2_width,
                                                  s.canvas.refvsr_framing.stage2_height}
                            : resolve_upscale_target_size(opts.latent_upscaler, s.geometry.width, s.geometry.height);
  s.two_stage.target_width = w2;
  s.two_stage.target_height = h2;
  s.eff_pack.knots = s.two_stage.stage1_knots;

  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) return;

  if ((w2 != s.geometry.width || h2 != s.geometry.height) &&
      std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return av_latent::is_path(gc.path); })) {
    throw engine::ValidationError(
        std::format("extend: latent --extend cannot be combined with geometry-changing two-stage --latent-upscaler "
                    "({}x{} -> {}x{}); use upscale-only mode, same-size refine (none:denoise=<d>), or a video --extend",
                    s.geometry.width, s.geometry.height, w2, h2),
        "extend");
  }
  if (s.canvas.active && !opts.canvas.empty() && av_latent::is_path(opts.canvas)) {
    throw engine::ValidationError(
        "latent-upscaler: latent --canvas cannot be combined with two-stage --latent-upscaler; use upscale-only mode "
        "or a pixel --canvas",
        "latent-upscaler");
  }

  tela_inputs eff2 = s.eff;
  eff2.width = w2;
  eff2.height = h2;
  const bool has_canvas_audio = s.canvas.encode_audio_locked || !s.canvas.encoded.audio_latent.empty();
  const bool has_stage1_audio =
      s.geometry.audio_t > 0 &&
      (!s.two_stage.skip_stage1_dit ||
       carry_standalone_canvas_audio(s.two_stage.skip_stage1_dit, has_canvas_audio, s.eff_pack.audio_mode,
                                     s.eff_pack.audio_window));
  engine::PackSettings pack2 = stage2_pack_settings(opts, s.two_stage, s.geometry, s.eff_pack, has_stage1_audio);
  const bool drop_kf = pack2.keyframe_until > 0.f && pack2.knots.front() < pack2.keyframe_until;
  if (drop_kf) {
    pack2.pins.clear();
    pack2.keyframe_until = 0.f;
  }
  const engine::Geometry g2 = engine::geometry(eff2, pack2, (drop_kf || s.keyframes.empty()) ? nullptr : &s.keyframes);
  const int steps2 = std::max(1, int(pack2.knots.size()) - 1);
  const plan::Settings attn2 = stage2_attention(opts);
  const WindowPlanChoice wchoice2 = plan_h3_windows(opts, model, g2, pack2, s.refmod_blocks, attn2, steps2,
                                                    eff2.cfg_scale, !opts.dwd_adapter.empty(), false);
  s.two_stage.stage2_windows = wchoice2.plan.is_windowed() ? int(wchoice2.plan.windows.size()) : 1;
  engine::check_render_compat(
      g2, wchoice2.plan,
      {.has_dwd_adapter = !opts.dwd_adapter.empty(),
       .cfg_scale = eff2.cfg_scale,
       .prompt_neg = eff2.prompt_neg ? std::string_view(eff2.prompt_neg) : std::string_view{},
       .keyframe_until = pack2.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = pack2.audio_mode,
       .audio_window = pack2.audio_window,
       .sampler = pack2.sampler,
       .window_blend = opts.window_blend,
       .steps = steps2,
       .guide_clips = opts.guide_clips});
}

namespace {

void lock_stage2_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                        std::span<const float> lifted, cudaStream_t stream, RenderState& s,
                        engine::RenderResult& out) {
  const int frames = s.geometry.frames;
  const int w2 = s.geometry.width;
  const int h2 = s.geometry.height;
  const engine::inpaint::CanvasMedia cm = engine::inpaint::load_canvas(opts.canvas, frames);
  TELA_CHECK(cm.count >= frames,
             std::format("latent-upscaler: canvas has {} frames, {} needed for stage 2", cm.count, frames));
  s.canvas.orig_rgb = vae::fit_cover(cm.frames.data(), frames, cm.width, cm.height, w2, h2);
  s.canvas.orig_mask = engine::inpaint::load_mask(opts.mask, frames, h2, w2);
  s.canvas.frames = frames;
  s.canvas.width = w2;
  s.canvas.height = h2;
  s.canvas.encoded.latent.clear();
  encode_canvas(opts, model, codecs, s.geometry, s.canvas, stream, out);
  apply_stage2_canvas_lock(lifted, s.canvas.encoded);
  log("latent_upscaler", std::format("stage2 canvas lock {}x{} frames={} mask=yes", w2, h2, frames));
}

}

bool run_latent_upscale_handoff(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                model::Result& stage1_res, cudaStream_t stream, RenderState& s,
                                engine::RenderResult& out) {
  if (!s.two_stage.active) return false;

  const int t = s.request.video_t;
  const int h1 = s.request.video_h;
  const int w1 = s.request.video_w;
  const int h2 = s.two_stage.target_height / 16;
  const int w2 = s.two_stage.target_width / 16;

  const bool standalone_refvsr = s.two_stage.skip_stage1_dit;
  std::vector<float> video_up;
  if (opts.latent_upscaler.same_size) {
    model.liteca_cache.reset();
    video_up = std::move(stage1_res.video);
    s.upscale_ms = 0.0;
    log("latent_upscaler", std::format("mode=same_size src={}x{} t={} ms=0.0", w1 * 16, h1 * 16, t));
  } else {
    model.liteca_cache.reset();
    model.arena.release();
    if (model.graph_cache) model.graph_cache->clear();

    const std::size_t mapped =
        model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model);
    const std::size_t avail_no_evict =
        vram::usable_bytes(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, mapped);
    const std::size_t avail_after_park =
        vram::usable_bytes(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, 0);

    model::UpscaleExecOpts exec{};
    exec.device = opts.device;
    exec.arena = &model.arena;
    exec.avail_no_evict_bytes = avail_no_evict;
    exec.avail_after_park_bytes = avail_after_park;
    exec.vram_budget_bytes = opts.vram_budget_bytes;
    exec.cancel_flag = s.relay.cancel;
    exec.on_release_peer_pins = [&] { release_dit_host_pins(model, stream); };
    exec.on_need_park = [&](std::size_t need) {
      ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(256) << 20, "latent_upscaler");
    };
    exec.vae_checkpoint = !opts.video_vae.empty() ? opts.video_vae : opts.video_vae_decode;

    const std::span<const float> lr_video = standalone_refvsr ? std::span<const float>(s.canvas.encoded.latent)
                                                              : std::span<const float>(stage1_res.video);
    const auto up_t0 = Clock::now();
    {
      ScopeGuard clear_up_arena{[&] {
        model.liteca_cache.reset();
        model.arena.release();
        if (model.graph_cache) model.graph_cache->clear();
      }};
      {
        perf::Range nvtx_up("latent_upscale");
        video_up = model::LatentUpscaler::upscale(opts.latent_upscaler.checkpoint, lr_video, t, h1, w1, h2, w2, exec,
                                                  stream);
      }
      s.upscale_ms = since_ms(up_t0);
      s.dit_peak_bytes = std::max(
          {s.dit_peak_bytes,
           model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model) +
               model.arena.capacity(),
           engine::current_vram_used_bytes(opts.device)});
      log("latent_upscaler", std::format("src={}x{} dst={}x{} t={} ms={:.1f}", w1 * 16, h1 * 16, w2 * 16, h2 * 16, t,
                                         s.upscale_ms));
    }
  }

  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) {
    stage1_res.video = std::move(video_up);
    s.request.video_h = h2;
    s.request.video_w = w2;
    s.geometry.width = w2 * 16;
    s.geometry.height = h2 * 16;
    return false;
  }

  std::vector<float> audio_vae;
  int audio_vae_t = 0;
  if (carry_standalone_canvas_audio(standalone_refvsr, !s.canvas.encoded.audio_latent.empty(), s.eff_pack.audio_mode,
                                    s.eff_pack.audio_window)) {
    audio_vae = std::move(s.canvas.encoded.audio_latent);
    audio_vae_t = s.canvas.encoded.audio_t;
  } else if (!stage1_res.audio.empty() && s.request.audio_t > 0) {
    audio_vae = unscale_audio_latent(stage1_res.audio, s.request.audio_scale);
    audio_vae_t = s.request.audio_t;
  }
  const int s1_stop = s.two_stage.stage1_stop_after_step;
  std::vector<std::vector<float>> stage1_step_noise_audio = std::move(s.request.step_noise_audio);

  s.eff.width = s.two_stage.target_width;
  s.eff.height = s.two_stage.target_height;
  if (!standalone_refvsr) s.eff.seed += 1;
  const model::Sampler stage1_sampler = s.eff_pack.sampler;
  if (opts.latent_upscaler.stage2_sampler && *opts.latent_upscaler.stage2_sampler != stage1_sampler)
    log("latent_upscaler",
        std::format("stage2 sampler={} (stage1 {})",
                    parse::name_of(model::sampler_names, *opts.latent_upscaler.stage2_sampler),
                    parse::name_of(model::sampler_names, stage1_sampler)));
  s.eff_pack = stage2_pack_settings(opts, s.two_stage, s.geometry, std::move(s.eff_pack), !audio_vae.empty());
  s.eff_attn = stage2_attention(opts);

  const bool stage2_mask_lock =
      s.canvas.active && !s.canvas.orig_mask.empty() && !opts.canvas.empty() && !av_latent::is_path(opts.canvas);
  std::vector<float> preserved_canvas_audio = std::move(s.canvas.audio);
  const int preserved_audio_samples = s.canvas.audio_samples;
  const int preserved_audio_rate = s.canvas.audio_rate;
  const bool preserved_encode_audio_locked = s.canvas.encode_audio_locked;
  const RefvsrFraming preserved_framing = s.canvas.refvsr_framing;
  s.canvas = {};
  s.canvas.audio = std::move(preserved_canvas_audio);
  s.canvas.audio_samples = preserved_audio_samples;
  s.canvas.audio_rate = preserved_audio_rate;
  s.canvas.encode_audio_locked = preserved_encode_audio_locked;
  s.canvas.refvsr_framing = preserved_framing;
  s.canvas.active = true;
  s.canvas.frames = s.geometry.frames;
  s.canvas.width = s.eff.width;
  s.canvas.height = s.eff.height;
  if (!stage2_mask_lock) {
    s.canvas.encoded.latent = std::move(video_up);
    s.canvas.encoded.t = t;
    s.canvas.encoded.h = h2;
    s.canvas.encoded.w = w2;
  }
  if (s.eff_pack.audio_mode == engine::AudioMode::locked_latent && !audio_vae.empty()) {
    s.canvas.encoded.audio_latent = std::move(audio_vae);
    s.canvas.encoded.audio_t = audio_vae_t;
  }

  engine::Encoded enc2 = std::move(*s.stage2_encoded);
  s.stage2_encoded.reset();
  const bool drop_kf = s.eff_pack.keyframe_until > 0.f && s.eff_pack.knots.front() < s.eff_pack.keyframe_until;
  if (drop_kf) {
    enc2.keyframes.clear();
    s.guide_clip_keyframes.clear();
    s.keyframes = {};
    s.eff_pack.pins.clear();
    s.eff_pack.keyframe_until = 0.f;
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  {
    ScopeGuard fin_enc{[&] { codecs.finish_encode(); }};
    if (stage2_mask_lock) {
      lock_stage2_canvas(opts, model, codecs, video_up, stream, s, out);
      video_up.clear();
      video_up.shrink_to_fit();
    }
    if (!drop_kf && !s.keyframes.empty()) {
      const std::size_t kf_need = codecs.encode_scratch_bytes(s.geometry, false, false, false, false, true);
      ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, kf_need, std::size_t(256) << 20,
                  "stage2_keyframes");
      const auto kf_t0 = Clock::now();
      enc2.keyframes = codecs.encode_keyframes(s.keyframes, s.geometry, model.arena, stream);
      out.encode_ms += since_ms(kf_t0);
    }
    if (!drop_kf && !opts.guide_clips.empty())
      encode_guide_clips(opts, model, codecs, s, stream, out);
  }

  const int steps2 = std::max(1, int(s.eff_pack.knots.size()) - 1);
  commit_window_plan(s, plan_h3_windows(opts, model, s.geometry, s.eff_pack, s.refmod_blocks, s.eff_attn, steps2,
                                        s.eff.cfg_scale, !opts.dwd_adapter.empty(), false));
  const std::size_t eff_budget = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  pack_request_from_encoded(opts, model, codecs, enc2, s.stage2_has_guide, s.stage2_is_pcrg,
                            s.stage2_gazes ? &*s.stage2_gazes : nullptr, s.stage2_gaze_ms, eff_budget, stream, s, out);
  apply_split_audio_carry(opts.latent_upscaler.mode, s.eff_pack.audio_mode, s1_stop, stage1_res.audio_state,
                          stage1_step_noise_audio, s.wplan.is_windowed() ? s.wpacked.base_request : s.request,
                          s.eff_pack.audio_window);
  if (!s.wplan.is_windowed()) {
    s.request.dwd_adapter = opts.dwd_adapter;
    s.request.stop_after_step = 0;
  } else {
    s.wpacked.base_request.dwd_adapter = opts.dwd_adapter;
    s.wpacked.base_request.stop_after_step = 0;
  }
  return true;
}

}
