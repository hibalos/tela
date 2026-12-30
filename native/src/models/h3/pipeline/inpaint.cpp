#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/av_latent.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::h3 {

namespace {

CanvasState read_latent_canvas(const model::Options& opts, const tela_inputs& eff) {
  av_latent::Data lat = av_latent::read(opts.canvas, "inpaint: latent --canvas");

  CanvasState next;
  next.frames = lat.info.frames;
  next.width = lat.info.width();
  next.height = lat.info.height();
  if (opts.has_explicit_megapixels)
    throw engine::ValidationError(std::format("inpaint: cannot resize {}x{} latent --canvas via megapixels",
                                              next.width, next.height), "size");
  if ((eff.width || eff.height) && (eff.width != next.width || eff.height != next.height))
    throw engine::ValidationError(std::format("inpaint: requested {}x{}, latent --canvas is {}x{}",
                                              eff.width, eff.height, next.width, next.height), "size");
  if (eff.frames != 0 && (eff.frames == 1 ? 1 : engine::round_up_frames(eff.frames)) != next.frames)
    throw engine::ValidationError(std::format("inpaint: requested {} frames, latent --canvas has {}",
                                              eff.frames, next.frames), "frames");

  next.encoded.latent = std::move(lat.video);
  next.encoded.audio_latent = std::move(lat.audio);
  next.encoded.audio_state = std::move(lat.audio_state);
  next.encoded.t = lat.info.t;
  next.encoded.h = lat.info.h;
  next.encoded.w = lat.info.w;
  next.encoded.audio_t = lat.info.audio_t;
  next.active = true;
  return next;
}

}

void check_canvas_options(const model::Options& opts) {
  if (opts.pack.prefix_noise_aug > 0.f &&
      (opts.pack.is_lock_video || !opts.dub.empty() || !opts.canvas.empty() || !opts.mask.empty() ||
       opts.pack.is_facefix))
    throw engine::ValidationError(
        "prefix-noise-aug: cannot be combined with --dub, --canvas, --mask, or --facefix",
        "prefix-noise-aug");
  if (opts.pack.is_lock_video || !opts.dub.empty()) {
    if (!opts.canvas.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --canvas", "dub");
    if (!opts.guide_clips.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --extend", "dub");
    if (opts.dub.empty())
      throw engine::ValidationError("dub: --dub requires a video file", "dub");
    if (engine::inpaint::is_image_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a still image", "dub");
    if (av_latent::is_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a latent .safetensors", "dub");
    if (!opts.dwd_adapter.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --dwd-adapter", "dub");
    if (opts.latent_upscaler.active())
      throw engine::ValidationError("dub: --dub cannot be combined with --latent-upscaler", "dub");
    if (opts.upscaler.has_value())
      throw engine::ValidationError("dub: --dub cannot be combined with --upscaler", "dub");
    if (!opts.mask.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --mask", "dub");
    if (opts.pack.is_facefix)
      throw engine::ValidationError("dub: --dub cannot be combined with --facefix", "dub");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("dub: --dub cannot be combined with --denoise < 1.0", "dub");
    if (opts.pack.audio_mode == engine::AudioMode::none)
      throw engine::ValidationError("dub: --dub cannot be combined with --audio none", "dub");
    if (opts.has_explicit_audio_mode && opts.pack.audio_mode == engine::AudioMode::forced &&
        !opts.pack.has_audio_window())
      throw engine::ValidationError(
          "dub: --dub cannot be combined with full --audio forced; use --audio generate or --audio <path>:START-END",
          "dub");
    engine::check_file(opts.dub, "dub");
    return;
  }
  if (opts.canvas.empty()) {
    if (!opts.mask.empty() || opts.pack.is_facefix)
      throw engine::ValidationError("inpaint: --mask and --facefix require --canvas <image|video>",
                                    !opts.mask.empty() ? "mask" : "facefix");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError(
          "inpaint: --denoise < 1.0 requires --canvas; a two-stage refine takes the denoise on "
          "--latent-upscaler <ckpt>:denoise=<d>",
          "denoise");
    return;
  }
  engine::check_file(opts.canvas, "canvas");
  if ((!opts.mask.empty() || opts.pack.is_facefix) && av_latent::is_path(opts.canvas))
    throw engine::ValidationError(
        "inpaint: latent --canvas cannot be combined with --mask or --facefix; masked edits need a "
        "still or video --canvas",
        !opts.mask.empty() ? "mask" : "facefix");
  if (!opts.mask.empty()) engine::check_file(opts.mask.path, "mask");
  if (opts.pack.is_facefix) {
    if (opts.mask.empty())
      throw engine::ValidationError("inpaint: --facefix requires --mask <mask.png|mask.mp4>", "mask");
    if (opts.pack.is_remake)
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --remake", "facefix");
    if (!opts.first_frame.empty() || !opts.last_frame.empty() || !opts.pack.pins.empty())
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --first-frame, --last-frame, or --pins",
                                    "facefix");
  }
}

void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, tela_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm) {
  check_canvas_options(opts);
  const std::filesystem::path& media_path = pack.is_lock_video ? opts.dub : opts.canvas;
  if (media_path.empty()) return;
  if (pack.is_lock_video && eff.frames == 1)
    throw engine::ValidationError("dub: --dub requires a multi-frame video (--frames >= 5)", "dub");
  if (!pack.is_lock_video && av_latent::is_path(media_path)) {
    CanvasState next = read_latent_canvas(opts, eff);
    log("inpaint", std::format("mode=canvas_latent shape={}x{}x{}x{} size={}x{} frames={} denoise={:.2f}",
                               model::latent_channels, next.encoded.t, next.encoded.h, next.encoded.w,
                               next.width, next.height, next.frames, pack.denoise));
    canvas = std::move(next);
    cm = {};
    eff.width = canvas.width, eff.height = canvas.height, eff.frames = canvas.frames;
    return;
  }
  if (!pack.is_lock_video && opts.latent_upscaler.active() &&
      opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    cm = engine::inpaint::load_canvas(media_path, eff.frames > 0 ? eff.frames : 0);
    init_refvsr_canvas(cm.frames.data(), cm.count, cm.width, cm.height, opts.latent_upscaler, "canvas", eff, canvas);
    if (cm.audio_samples > 0 && cm.audio_rate > 0 && cm.audio.size() >= std::size_t(cm.audio_samples) * 2) {
      canvas.audio = std::move(cm.audio);
      canvas.audio_samples = cm.audio_samples;
      canvas.audio_rate = cm.audio_rate;
      canvas.encode_audio_locked = true;
      cm.audio_samples = 0;
      cm.audio_rate = 0;
    }
    return;
  }
  const int max_frames = eff.frames > 0 ? engine::round_up_frames(eff.frames) : 0;
  engine::ClipScale canvas_scale{};
  if (eff.width > 0 && eff.height > 0) {
    canvas_scale = {engine::ClipScaleMode::cover, eff.width, eff.height, 0.0, "lanczos"};
  } else if (opts.has_explicit_megapixels && std::isfinite(pack.megapixels) && pack.megapixels > 0.0) {
    canvas_scale = {engine::ClipScaleMode::max_megapixels, 0, 0, pack.megapixels, "lanczos"};
  }
  cm = engine::inpaint::load_canvas(media_path, max_frames, 24.0, canvas_scale);
  int full_frames = 1;
  if (eff.frames > 1) full_frames = engine::round_up_frames(eff.frames);
  else if (eff.frames == 0 && cm.count >= 5) full_frames = ((cm.count - 5) / 17) * 17 + 5;
  else if (eff.frames == 0 && cm.count != 1)
    throw std::runtime_error(pack.is_lock_video
                                 ? "dub: --dub video needs at least 5 frames"
                                 : "inpaint: canvas video needs at least 5 frames (or pass --frames 1)");
  if (cm.count < full_frames)
    throw std::runtime_error((pack.is_lock_video ? "dub: --dub video has " : "inpaint: canvas has ") +
                             std::to_string(cm.count) + " frames, " + std::to_string(full_frames) + " needed");

  const double scale = opts.has_explicit_megapixels
                           ? std::sqrt(pack.megapixels * 1024.0 * 1024.0 / (double(cm.width) * cm.height))
                           : 1.0;
  const auto round32 = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
  const int full_w = (eff.width || eff.height) ? eff.width : round32(cm.width * scale);
  const int full_h = (eff.width || eff.height) ? eff.height : round32(cm.height * scale);
  if (full_w <= 0 || full_h <= 0 || full_w % 32 != 0 || full_h % 32 != 0)
    throw std::runtime_error("inpaint: canvas output size " + std::to_string(full_w) + "x" +
                             std::to_string(full_h) + " must be a positive multiple of 32");

  canvas.active = true;
  canvas.frames = full_frames, canvas.width = full_w, canvas.height = full_h;
  canvas.orig_rgb = vae::fit_cover(cm.frames.data(), full_frames, cm.width, cm.height, full_w, full_h);
  if (!opts.mask.empty())
    canvas.orig_mask = engine::inpaint::load_mask(opts.mask, full_frames, full_h, full_w);

  if (pack.is_facefix) {
    if (canvas.orig_mask.empty())
      throw std::runtime_error("inpaint: --facefix requires --mask <mask.png|mask.mp4>");
    const double explicit_mp = opts.has_explicit_megapixels ? pack.megapixels : 0.0;
    canvas.crop_plan = engine::inpaint::plan_facefix_crop(canvas.orig_mask, full_frames, full_h, full_w, explicit_mp, 32);
    canvas.render_rgb = engine::inpaint::crop_and_resize_rgb(canvas.orig_rgb.data(), full_frames, canvas.crop_plan);
    canvas.render_mask = engine::inpaint::crop_and_resize_mask(canvas.orig_mask, full_frames, canvas.crop_plan);
    eff.width = canvas.crop_plan.render_w, eff.height = canvas.crop_plan.render_h, eff.frames = full_frames;
    log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={:.2f}",
                               full_w, full_h, canvas.crop_plan.x, canvas.crop_plan.y, canvas.crop_plan.w,
                               canvas.crop_plan.h, canvas.crop_plan.render_w, canvas.crop_plan.render_h, full_frames,
                               pack.denoise));
  } else {
    eff.width = full_w, eff.height = full_h, eff.frames = full_frames;
    log(pack.is_lock_video ? "dub" : "inpaint",
        std::format("mode={} size={}x{} frames={} mask={} denoise={:.2f}", pack.is_lock_video ? "dub" : "canvas",
                    full_w, full_h, full_frames, canvas.orig_mask.empty() ? "none" : "yes", pack.denoise));
  }
}

void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out) {
  if (!canvas.active) return;
  const bool need_vid = canvas.encoded.latent.empty();
  const bool need_aud = canvas.encode_audio_locked && canvas.encoded.audio_latent.empty() &&
                        canvas.audio_samples > 0 && canvas.audio_rate > 0 && g.audio_t > 0;
  if (!need_vid && !need_aud) return;
  const auto c0 = Clock::now();
  if (need_vid) {
    const std::uint8_t* rgb = canvas.crop_plan.active ? canvas.render_rgb.data() : canvas.orig_rgb.data();
    const std::span<const float> mask =
        canvas.crop_plan.active ? std::span<const float>(canvas.render_mask) : std::span<const float>(canvas.orig_mask);
    const std::size_t need = codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(512) << 20);
    canvas.encoded.latent = codecs.encode_canvas(rgb, g.frames, g.height, g.width, model.arena, stream);
    canvas.encoded.t = g.video_t;
    canvas.encoded.h = g.height / 16;
    canvas.encoded.w = g.width / 16;
    if (!mask.empty()) {
      std::vector<int> starts;
      const engine::inpaint::MaskGrid grid = engine::h3_mask_grid(g.frames, starts);
      canvas.encoded.mask = engine::inpaint::reduce_mask_to_latent(mask, g.frames, g.height, g.width, grid);
    }
  }
  if (need_aud) {
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, std::size_t(750) << 20, std::size_t(256) << 20);
    const int orig_frames = canvas.refvsr_framing.active ? canvas.refvsr_framing.src_frames : g.frames;
    const int max_samples = std::max(1, int(std::llround(double(orig_frames) * double(canvas.audio_rate) / 24.0)));
    const int use_samples = std::min(canvas.audio_samples, max_samples);
    canvas.encoded.audio_latent =
        codecs.encode_audio_ref_aligned(canvas.audio.data(), use_samples, 2, canvas.audio_rate, g.audio_t, model.arena,
                                        stream);
    canvas.encoded.audio_t = g.audio_t;
  }
  out.encode_ms += since_ms(c0);
}

void CanvasCompositeSink::open(int width, int height, int expected_frames, double fps,
                               const engine::VideoAudioSource& audio, int fps_num, int fps_den) {
  dec_w_ = width, dec_h_ = height, out_w_ = width, out_h_ = height, out_f_ = expected_frames, frame_idx_ = 0;
  adjusted_audio_.clear(), adjusted_audio_rate_ = 0;
  engine::VideoAudioSource eff_audio = audio;
  if (canvas_.active) {
    if (canvas_.refvsr_framing.active) {
      const RefvsrFraming& f = canvas_.refvsr_framing;
      if (width != f.stage2_width || height != f.stage2_height || expected_frames != f.native_frames)
        throw std::runtime_error("refvsr: decoded output geometry does not match framing plan");
      out_w_ = f.out_width, out_h_ = f.out_height, out_f_ = f.src_frames;
      if (audio.kind == engine::AudioSourceKind::pcm_f32 && audio.pcm.pcm && audio.pcm.samples > 0 && audio.pcm.rate > 0) {
        const bool use_orig =
            canvas_.encode_audio_locked && !canvas_.audio.empty() && canvas_.audio_samples > 0 && canvas_.audio_rate > 0;
        const float* src_pcm = use_orig ? canvas_.audio.data() : audio.pcm.pcm;
        const int src_rate = use_orig ? canvas_.audio_rate : audio.pcm.rate;
        const std::size_t src_n = use_orig ? std::min(std::size_t(canvas_.audio_samples), canvas_.audio.size() / 2)
                                           : std::size_t(audio.pcm.samples);
        const std::size_t keep = std::min(src_n, std::size_t(std::max<long long>(0, std::llround(double(f.src_frames) / 24.0 * double(src_rate)))));
        adjusted_audio_.assign(src_pcm, src_pcm + keep * 2u);
        adjusted_audio_rate_ = src_rate;
        eff_audio.pcm = {adjusted_audio_.data(), int(adjusted_audio_.size() / 2), adjusted_audio_rate_};
      }
    } else if (!canvas_.orig_mask.empty()) {
      const int exp_w = canvas_.crop_plan.active ? canvas_.crop_plan.render_w : canvas_.width;
      const int exp_h = canvas_.crop_plan.active ? canvas_.crop_plan.render_h : canvas_.height;
      if (width != exp_w || height != exp_h || expected_frames != canvas_.frames)
        throw std::runtime_error(canvas_.crop_plan.active ? "inpaint: decoded facefix crop size does not match canvas plan"
                                                          : "inpaint: decoded size does not match canvas size");
      out_w_ = canvas_.crop_plan.active ? canvas_.crop_plan.full_w : canvas_.width;
      out_h_ = canvas_.crop_plan.active ? canvas_.crop_plan.full_h : canvas_.height;
      out_f_ = canvas_.frames;
    }
  }
  mid_idx_ = (mid_frame_rgb_ && out_f_ > 0) ? (out_f_ / 2) : -1;
  inner_.open(out_w_, out_h_, out_f_, fps, eff_audio, fps_num, fps_den);
}

void CanvasCompositeSink::write_frame(const std::uint8_t* rgb) {
  const int fi = frame_idx_++;
  const std::uint8_t* emit = rgb;
  if (canvas_.active) {
    if (canvas_.refvsr_framing.active) {
      const RefvsrFraming& f = canvas_.refvsr_framing;
      if (fi >= f.src_frames) return;
      if (f.crop_x != 0 || f.crop_y != 0 || f.out_width != dec_w_ || f.out_height != dec_h_) {
        const std::size_t src_s = std::size_t(dec_w_) * 3, dst_s = std::size_t(f.out_width) * 3;
        scratch_.resize(std::size_t(f.out_height) * dst_s);
        for (int y = 0; y < f.out_height; ++y)
          std::memcpy(scratch_.data() + std::size_t(y) * dst_s, rgb + std::size_t(f.crop_y + y) * src_s + std::size_t(f.crop_x) * 3, dst_s);
        emit = scratch_.data();
      }
    } else if (!canvas_.orig_mask.empty()) {
      const std::size_t px = std::size_t(out_h_) * out_w_;
      scratch_.resize(px * 3);
      if (canvas_.crop_plan.active)
        engine::inpaint::paste_back_crop_frame(canvas_.orig_rgb.data() + std::size_t(fi) * px * 3, rgb,
                                               canvas_.orig_mask.data() + std::size_t(fi) * px, canvas_.crop_plan,
                                               mask_.feather_px, scratch_.data());
      else
        engine::inpaint::composite_full_frame(canvas_.orig_rgb.data() + std::size_t(fi) * px * 3, rgb,
                                              canvas_.orig_mask.data() + std::size_t(fi) * px, canvas_.height,
                                              canvas_.width, mask_.feather_px, scratch_.data());
      emit = scratch_.data();
    }
  }
  if (mid_frame_rgb_ && fi == mid_idx_) mid_frame_rgb_->assign(emit, emit + std::size_t(out_w_) * out_h_ * 3);
  inner_.write_frame(emit);
}

void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded) {
  if (!canvas.active || decoded.frames.empty()) return;
  engine::MemoryFrameSink sink;
  CanvasCompositeSink comp(sink, canvas, mask);
  engine::VideoAudioSource audio{};
  if (!decoded.audio.empty() && decoded.audio_rate > 0) {
    audio.kind = engine::AudioSourceKind::pcm_f32;
    audio.pcm = {decoded.audio.data(), int(decoded.audio.size() / 2), decoded.audio_rate};
  }
  comp.open(decoded.width, decoded.height, decoded.frame_count, 24.0, audio);
  const std::size_t fbytes = os::checked_rgb_bytes(1, decoded.height, decoded.width);
  for (int fi = 0; fi < decoded.frame_count; ++fi)
    comp.write_frame(decoded.frames.data() + std::size_t(fi) * fbytes);
  comp.finish();
  decoded.frames = std::move(sink.frames());
  decoded.width = comp.out_width(), decoded.height = comp.out_height(), decoded.frame_count = comp.out_frames();
  if (!comp.adjusted_audio().empty()) {
    decoded.audio = comp.adjusted_audio();
    decoded.audio_rate = comp.adjusted_audio_rate();
  }
}

}
