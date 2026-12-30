#include "models/h3/pipeline/internal.h"

#include "core/capacity.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/media.h"
#include "gpu/memory_plan.h"
#include "models/h3/av_latent.h"
#include "models/h3/codecopsd.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/pack.h"
#include "models/h3/prompt_format.h"
#include "models/h3/refmod.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::h3 {
namespace {

namespace fs = std::filesystem;

struct EncodeContext {
  cudaStream_t stream = nullptr;
  const engine::GazeSet* gazes = nullptr;
  const engine::KeyframeInputs* keyframes = nullptr;
  int prompt_frames = 0;
  bool capture_saliency = false;
  std::string_view picture_label;
  const std::function<void()>* on_prompt_miss = nullptr;
};

struct ConditioningResult {
  const engine::Encoded* cached_encoded = nullptr;
  std::optional<engine::Encoded> cfg_encoded;
  std::optional<engine::GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const engine::Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)];
  const float hi = sorted[std::min(n - 1, (n * 95) / 100)];
  const float span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f)
    for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void strip_audio(RenderState& s) {
  s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;
  s.eff.audio_refs = nullptr, s.eff.audio_ref_count = 0;
  if (s.eff.guide_count > 0 && s.eff.guides) {
    s.eff_guides.assign(s.eff.guides, s.eff.guides + s.eff.guide_count);
    for (tela_video& v : s.eff_guides)
      v.audio = nullptr, v.audio_samples = v.audio_rate = v.audio_channels = 0;
    s.eff.guides = s.eff_guides.data();
  }
}

std::string format_window_blend(const engine::WindowBlend& b) {
  switch (b.mode) {
    case engine::WindowBlendMode::auto_: return "auto";
    case engine::WindowBlendMode::average: return "average";
    case engine::WindowBlendMode::pin: return b.carry_frames > 0 ? std::format("pin:{}", b.carry_frames) : "pin";
    case engine::WindowBlendMode::warmup:
      if (b.seq_steps > 0 && b.carry_frames > 0) return std::format("warmup:{}:{}", b.seq_steps, b.carry_frames);
      if (b.seq_steps > 0) return std::format("warmup:{}", b.seq_steps);
      if (b.carry_frames > 0) return std::format("warmup:auto:{}", b.carry_frames);
      return "warmup";
  }
  return "auto";
}

void apply_ref_mask_override(engine::Guide& g0, const fs::path& mask_path, int guide_frames, bool fill_cache) {
  if (mask_path.empty()) return;
  const auto rmask = engine::load_ref_mask(mask_path, g0.t, g0.h / 2, g0.w / 2, guide_frames);
  for (std::size_t i = 0; i < std::min(rmask.size(), g0.keep.size()); ++i) {
    if (!rmask[i]) continue;
    if (fill_cache) {
      if (!g0.keep[i]) g0.keep[i] = g0.cache[i] = 1;
    } else {
      g0.keep[i] = 1;
    }
  }
}

model::Request pack_pcrg(const engine::Encoded& encoded, const tela_inputs& eff, const engine::Geometry& geometry,
                         const model::Options& options) {
  if (geometry.guides.empty() || geometry.guides[0].is_prompt_only)
    throw std::runtime_error(
        "--ref-tokens pcrg scores the first guide video's VAE latents, but that guide is :prompt; drop "
        ":prompt from the first guide or use --ref-tokens full");
  engine::Encoded pruned = encoded;
  engine::Guide& g0 = pruned.guides.at(0);
  const int ph = g0.h / 2, pw = g0.w / 2, cells = ph * pw;
  const std::vector<float> r_map = engine::pcrg_redundancy_scores(g0.latent, g0.t, g0.h, g0.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const engine::PcrgAssignment asgn = engine::pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  g0.keep.resize(std::size_t(g0.t) * cells);
  g0.cache.resize(std::size_t(g0.t) * cells);
  for (int tf = 0; tf < g0.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), g0.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), g0.cache.begin() + std::size_t(tf) * cells);
  }
  apply_ref_mask_override(g0, options.codec_opsd.ref_mask, geometry.guides[0].frames, true);
  model::Request req = engine::pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_gaze(const engine::Encoded& encoded, const engine::GazeSet& gazes, double gaze_ms,
                         const tela_inputs& eff, const engine::Geometry& geometry, const model::Options& options) {
  engine::Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  for (std::size_t i = 0; i < std::min(pruned.guides.size(), gazes.guides.size()); ++i)
    pruned.guides[i].keep = gazes.guides[i].keep;
  if (pruned.guides.size() == 1 && !geometry.guides[0].is_prompt_only)
    apply_ref_mask_override(pruned.guides[0], options.codec_opsd.ref_mask, geometry.guides[0].frames, false);
  model::Request req = engine::pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0, gd_kept = 0, gd_tot = 0;
  for (const engine::Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  for (const engine::Gaze& gz : gazes.guides) gd_kept += gz.kept_count(), gd_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gd_kept, gd_tot,
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin,
                                req.layout.ref_video_end));
  return req;
}

std::vector<engine::RefModBlock> open_refmod_blocks(std::span<const refmod::Spec> specs, bool allow_audio) {
  std::vector<engine::RefModBlock> blocks;
  int total_tokens = 0;
  for (const refmod::Spec& spec : specs) {
    engine::check_file(spec.path, "RefMod");
    const std::vector<refmod::Item> items = refmod::load(spec.path, spec.filter);
    for (const refmod::Item& item : items) {
      if (item.kind == refmod::Kind::audio && !allow_audio) continue;
      const std::optional<std::vector<float>> weakened = refmod::weaken(item, spec.strength);
      if (!weakened) continue;
      for (int c = 0; c < spec.copies; ++c) {
        blocks.push_back(engine::RefModBlock{item.kind, item.t, item.h, item.w, *weakened});
        total_tokens += item.token_count();
      }
    }
  }
  if (!specs.empty())
    log("refmod", std::format("files={} blocks={} tokens={}", specs.size(), blocks.size(), total_tokens));
  return blocks;
}

void release_dit_pins_for_text(const model::Options& opts, model::Model& model, const engine::Codecs& codecs,
                               cudaStream_t stream) {
  const std::size_t enc_need =
      codecs.has_resident_text() ? 0 : text_encoder::estimate_host_bytes(opts.text_encoder, opts.text_precision);
  if (enc_need > 0 &&
      os::plan_host_tier(enc_need, enc_need, cuda::probe_host_budget(opts.device)) != os::HostTier::host_pinned)
    release_dit_host_pins(model, stream);
}

engine::Encoders make_encoders(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               EncodeContext ctx) {
  return {
      .try_prompt_cache = [&opts, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g)
          -> std::optional<engine::Prompt> {
        if (!opts.is_cache) return std::nullopt;
        engine::Geometry pg = g;
        if (ctx.prompt_frames > 0)
          for (engine::GuideGeometry& gg : pg.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
        return codecs.try_load_cached_prompt(in, pg, ctx.gazes, ctx.capture_saliency, ctx.picture_label,
                                             ctx.keyframes);
      },
      .prepare = [&opts, &model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g, bool np, bool nsh,
                                               bool ng, bool ns, bool nkf) {
        if (np) {
          invoke_on_prompt_miss(true, ctx.on_prompt_miss);
          release_dit_pins_for_text(opts, model, codecs, ctx.stream);
        }
        int pf = 0;
        for (const engine::GuideGeometry& gg : g.guides)
          pf += (ctx.prompt_frames > 0) ? std::min(gg.frames, ctx.prompt_frames) : gg.frames;
        const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, nkf);
        const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
        ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream, std::max(need, floor),
                    std::size_t(512) << 20);
        codecs.start_prep(in, g, ng, ns);
      },
      .should_overlap = [&codecs] { return codecs.should_overlap_encode(); },
      .set_overlap = [&codecs](bool active) { codecs.set_encode_overlap(active); },
      .prompt = [&opts, &model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        engine::Geometry pg = g;
        if (ctx.prompt_frames > 0)
          for (engine::GuideGeometry& gg : pg.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
        return codecs.encode_prompt(in, pg, model.arena, ctx.stream, opts.is_cache, ctx.gazes,
                                    ctx.capture_saliency, ctx.picture_label, ctx.keyframes);
      },
      .sheets = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sheets(in, g, model.arena, ctx.stream);
      },
      .guides = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_guides(in, g, model.arena, ctx.stream);
      },
      .sound = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sound(in, g, model.arena, ctx.stream);
      },
      .keyframes = [&model, &codecs, ctx](const engine::KeyframeInputs& kf, const engine::Geometry& g) {
        return codecs.encode_keyframes(kf, g, model.arena, ctx.stream);
      },
  };
}

engine::Prompt prompt_for_window(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                 const RenderState& s, const EncodeContext& ctx, const char* prompt_text,
                                 int window_index = -1) {
  tela_inputs in = s.eff;
  in.prompt = prompt_text;
  engine::Geometry g = s.geometry;
  if (ctx.prompt_frames > 0)
    for (engine::GuideGeometry& gg : g.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
  return resolve_window_prompt(
      opts.is_cache,
      [&] {
        return codecs.try_load_cached_prompt(in, g, ctx.gazes, false, ctx.picture_label, ctx.keyframes, window_index);
      },
      ctx.on_prompt_miss,
      [&] {
        release_dit_pins_for_text(opts, model, codecs, ctx.stream);
        ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream,
                    codecs.encode_scratch_bytes(g, true, false, false, false, false), std::size_t(512) << 20);
        return codecs.encode_prompt(in, g, model.arena, ctx.stream, opts.is_cache, ctx.gazes, false, ctx.picture_label,
                                    ctx.keyframes, window_index);
      });
}

ConditioningResult run_conditioning(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                    engine::Cache& cache, cudaStream_t stream, RenderState& s,
                                    engine::RenderResult& out, const std::function<void()>* on_prompt_miss) {
  const RefTokenPlan ref_plan = plan_ref_tokens(s.geometry, opts.codec_opsd, s.wplan.is_windowed());
  ConditioningResult cond;
  cond.has_guide = ref_plan.has_guide;
  cond.is_pcrg = ref_plan.is_pcrg;

  const auto mark = Clock::now();
  if (ref_plan.run_gaze) {
    const auto g0 = Clock::now();
    cond.gazes = codecs.gaze(s.eff, s.geometry, opts.codec_opsd);
    cond.gaze_ms = since_ms(g0);
  }

  const int prompt_frames = s.wplan.is_windowed() ? engine::window_pixel_frames(s.wplan.window_t) : 0;
  const EncodeContext ctx{
      .stream = stream,
      .gazes = (cond.gazes && ref_plan.pass_vlm_gazes) ? &*cond.gazes : nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = prompt_frames,
      .capture_saliency = prompt_frames == 0 && opts.codec_opsd.mode == engine::RefTokensMode::pcrg,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
      .on_prompt_miss = on_prompt_miss,
  };
  const engine::Encoders encoders = make_encoders(opts, model, codecs, ctx);
  const engine::Cache::Result encoded =
      cache.refresh(s.eff, s.geometry, !opts.is_cache, ctx.keyframes,
                    {ctx.prompt_frames, ctx.gazes != nullptr, ctx.capture_saliency}, &encoders);
  out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
  if (s.relay.fn) {
    s.relay.base.encode_ms = out.encode_ms;
    s.relay.emit(TELA_STAGE_ENCODE_DONE, out.encode_ms);
  }
  s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms,
  s.sound_ms = encoded.sound_ms, s.keyframe_ms = encoded.keyframe_ms;
  cond.cached_encoded = &encoded.encoded;

  if (s.eff.cfg_scale > 1.0f) {
    const auto neg_t0 = Clock::now();
    cond.cfg_encoded = encoded.encoded;
    cond.cfg_encoded->prompt_neg =
        prompt_for_window(opts, model, codecs, s, ctx, s.eff.prompt_neg ? s.eff.prompt_neg : "");
    const double neg_ms = since_ms(neg_t0);
    s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
  }
  return cond;
}

std::vector<engine::Prompt> window_prompts(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                           RenderState& s, cudaStream_t stream, engine::RenderResult& out,
                                           const std::function<void()>* on_prompt_miss) {
  std::vector<engine::Prompt> win_prompts;
  if (!s.eff.prompt) return win_prompts;
  const std::string_view prompt_sv(s.eff.prompt);
  const engine::PromptBeats beats = engine::split_prompt_for_windows(prompt_sv, s.wplan, !opts.is_window_rope_global);
  const int n_win = int(s.wplan.windows.size());
  if (!beats.had_separator && prompt_sv.find("||") != std::string_view::npos) {
    warn("prompt", std::format("contains `||` without surrounding whitespace; using the full prompt for all {} "
                               "windows (put spaces or newlines around `||` to split beats).",
                               n_win));
  } else if (beats.had_separator && beats.beat_count < 2) {
    warn("prompt", std::format("beat separator produced only {} non-empty beat; using the full prompt for all {} windows.",
                               beats.beat_count, n_win));
  } else if (beats.beat_count > 0 && beats.beat_count != n_win) {
    warn("prompt", std::format("has {} beats for {} context windows ({}).", beats.beat_count, n_win,
                               beats.beat_count > n_win ? "trailing beats will be dropped"
                                                        : "last beat will repeat for remaining windows"));
  }
  const bool has_beats = beats.texts.size() == s.wplan.windows.size();
  const bool has_scoped_refs =
      std::any_of(s.geometry.guides.begin(), s.geometry.guides.end(),
                  [](const engine::GuideGeometry& gg) { return gg.window_mask != 0; }) ||
      std::any_of(s.geometry.sheets.begin(), s.geometry.sheets.end(),
                  [](const engine::SheetGeometry& sh) { return sh.window_mask != 0; });
  if (!has_beats && !has_scoped_refs) return win_prompts;

  const EncodeContext ctx{
      .stream = stream,
      .gazes = nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = engine::window_pixel_frames(s.wplan.window_t),
      .capture_saliency = false,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
      .on_prompt_miss = on_prompt_miss,
  };
  const auto sp_t0 = Clock::now();
  win_prompts.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const char* text = has_beats ? beats.texts[wi].c_str() : s.eff.prompt;
    win_prompts.push_back(prompt_for_window(opts, model, codecs, s, ctx, text, int(wi)));
  }
  const double sp_ms = since_ms(sp_t0);
  s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
  log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
  return win_prompts;
}

void encode_control(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                    cudaStream_t stream, engine::RenderResult& out) {
  if (opts.controlnet.empty()) return;
  if (opts.control.empty())
    throw engine::ValidationError("controlnet: --controlnet needs --control <image|video>", "control");
  const auto c0 = Clock::now();
  const engine::Geometry& g = s.geometry;
  const engine::ControlFrames cf = engine::load_control_frames(opts.control, g.frames, g.width, g.height);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, stream,
              codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width), std::size_t(512) << 20);
  s.control_latent = codecs.encode_canvas(cf.rgb.data(), cf.frames, cf.height, cf.width, model.arena, stream);
  log("controlnet", std::format("control={} src={}x{}x{} canvas={}x{}x{} held_last={} strength={:g} start={:g} end={:g} ms={:.0f}",
                                parse::utf8_from_path(opts.control.filename()), cf.src_width, cf.src_height, cf.src_frames,
                                cf.width, cf.height, cf.frames, cf.held_last, opts.controlnet.schedule.strength,
                                opts.controlnet.schedule.start, opts.controlnet.schedule.end, since_ms(c0)));
  out.encode_ms += since_ms(c0);
}

bool extend_uses_tail(const engine::GuideClipSpec& spec, bool is_latent) noexcept {
  if (spec.anchor == engine::ClipAnchor::tail) return true;
  if (spec.anchor == engine::ClipAnchor::head) return false;
  return is_latent ? (spec.frame_index >= 0) : false;
}

void probe_latent_guide_clip(const engine::GuideClipSpec& spec, const engine::Geometry& g,
                             engine::AudioMode eff_audio) {
  const av_latent::Info info = av_latent::probe(spec.path, "extend");
  const std::string fname = parse::utf8_from_path(spec.path.filename());
  if (info.width() != g.width || info.height() != g.height)
    throw engine::ValidationError(
        std::format("extend: latent {} is {}x{}, but target geometry is {}x{} (latent --extend cannot rescale; pass "
                    "--size {}x{} or omit --size)",
                    fname, info.width(), info.height(), g.width, g.height, info.width(), info.height()),
        "extend");
  const bool allow_audio = spec.include_audio && eff_audio != engine::AudioMode::none && g.audio_t > 0;
  const av_latent::SlicePlan plan =
      av_latent::plan_slice(info, spec.max_frames, extend_uses_tail(spec, true), allow_audio, "extend");
  const int resolved = engine::resolve_guide_frame_index(spec.frame_index, g.frames, plan.out.frames);
  if (spec.mode == engine::AnchorMode::mask)
    engine::validate_mask_bridge_span(resolved, plan.out.frames, g.frames, plan.out.audio_t > 0);
}

}

void encode_guide_clips(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                        cudaStream_t stream, engine::RenderResult& out) {
  if (opts.guide_clips.empty()) return;
  const auto g0 = Clock::now();
  const engine::Geometry& g = s.geometry;
  const engine::AudioMode eff_audio = model.weights.has_audio ? s.eff_pack.audio_mode : engine::AudioMode::none;
  s.guide_clip_keyframes.clear();
  s.guide_clip_keyframes.reserve(opts.guide_clips.size());
  for (const engine::GuideClipSpec& spec : opts.guide_clips) {
    if (av_latent::is_path(spec.path)) {
      const av_latent::Data full = av_latent::read(spec.path, "extend");
      if (full.info.width() != g.width || full.info.height() != g.height)
        throw engine::ValidationError(
            std::format("extend: latent {} is {}x{}, but target geometry is {}x{}",
                        parse::utf8_from_path(spec.path.filename()), full.info.width(), full.info.height(), g.width,
                        g.height),
            "extend");
      const bool from_tail = extend_uses_tail(spec, true);
      const bool allow_audio = spec.include_audio && eff_audio != engine::AudioMode::none && g.audio_t > 0;
      av_latent::Data sliced = av_latent::slice(full, spec.max_frames, from_tail, allow_audio, "extend");
      const int resolved = engine::resolve_guide_frame_index(spec.frame_index, g.frames, sliced.info.frames);
      const bool has_audio = !sliced.audio.empty() && sliced.info.audio_t > 0;
      if (spec.mode == engine::AnchorMode::mask)
        engine::validate_mask_bridge_span(resolved, sliced.info.frames, g.frames, has_audio);
      engine::Keyframe kf;
      kf.frame_index = resolved;
      kf.latent = std::move(sliced.video);
      kf.t = sliced.info.t;
      kf.h = sliced.info.h;
      kf.w = sliced.info.w;
      kf.is_mask_bridge = (spec.mode == engine::AnchorMode::mask);
      if (has_audio) {
        kf.audio_latent = std::move(sliced.audio);
        kf.audio_t = sliced.info.audio_t;
      }
      log("extend", std::format("latent={} anchor={} frames={} at={} audio_t={}",
                                parse::utf8_from_path(spec.path.filename()), from_tail ? "tail" : "head",
                                sliced.info.frames, resolved, kf.audio_t));
      s.guide_clip_keyframes.push_back(std::move(kf));
      continue;
    }

    const bool from_tail = extend_uses_tail(spec, false);
    const engine::ClipScale extend_scale{engine::ClipScaleMode::cover, g.width, g.height, 0.0, "lanczos"};
    const engine::Clip clip = engine::read_clip(spec.path, from_tail ? 0 : spec.max_frames, 24.0, {}, extend_scale);
    if (clip.count <= 0) throw std::runtime_error("extend: video has no frames");
    const int raw_frames = spec.max_frames > 0 ? std::min(clip.count, spec.max_frames) : clip.count;
    if (clip.width != g.width || clip.height != g.height) {
      warn("extend", std::format("rescaling {} from {}x{} to {}x{}",
                                 parse::utf8_from_path(spec.path.filename()), clip.width, clip.height, g.width,
                                 g.height));
    }
    const int snapped = engine::snap_guide_frames(raw_frames);
    if (snapped != raw_frames) {
      warn("extend", std::format("snapping {} from {} to {} frames (1 or 5+17k VAE grid)",
                                 parse::utf8_from_path(spec.path.filename()), raw_frames, snapped));
    }
    const int resolved = engine::resolve_guide_frame_index(spec.frame_index, g.frames, snapped);
    const bool want_audio =
        spec.include_audio && eff_audio != engine::AudioMode::none && g.audio_t > 0 && !clip.audio.empty() &&
        clip.audio_samples > 0 && clip.audio_rate > 0;
    if (spec.mode == engine::AnchorMode::mask)
      engine::validate_mask_bridge_span(resolved, snapped, g.frames, want_audio);
    const int start_frame = from_tail ? (clip.count - snapped) : 0;
    const std::size_t frame_bytes = os::checked_rgb_bytes(1, clip.height, clip.width);
    const std::uint8_t* rgb_start = clip.frames.data() + std::size_t(start_frame) * frame_bytes;
    const engine::ControlFrames cf =
        engine::fit_control_frames(rgb_start, snapped, clip.width, clip.height, snapped, g.width, g.height);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream,
                codecs.canvas_encode_scratch_bytes(snapped, g.height, g.width), std::size_t(512) << 20);
    engine::Keyframe kf;
    kf.frame_index = resolved;
    kf.latent = codecs.encode_canvas(cf.rgb.data(), snapped, g.height, g.width, model.arena, stream);
    kf.t = engine::latent_frames(snapped);
    kf.h = g.height / 16;
    kf.w = g.width / 16;
    kf.is_mask_bridge = (spec.mode == engine::AnchorMode::mask);
    if (want_audio) {
      const int span_samples = std::max(1, int(std::llround(double(snapped) * double(clip.audio_rate) / 24.0)));
      const int use_samples = std::min(clip.audio_samples, span_samples);
      const int start_sample = from_tail ? (clip.audio_samples - use_samples) : 0;
      const float* audio_ptr = clip.audio.data() + std::size_t(start_sample) * 2;
      if (spec.mode == engine::AnchorMode::mask) {
        const int want_steps = engine::audio_ticks_for_frames(snapped);
        const int aligned_samples = from_tail ? use_samples : clip.audio_samples;
        kf.audio_latent = codecs.encode_audio_ref_aligned(audio_ptr, aligned_samples, 2, clip.audio_rate,
                                                          want_steps, model.arena, stream);
        kf.audio_t = want_steps;
      } else {
        auto [a_lat, a_steps] = codecs.encode_audio_ref(audio_ptr, use_samples, 2, clip.audio_rate,
                                                        model.arena, stream);
        kf.audio_latent = std::move(a_lat);
        kf.audio_t = a_steps;
      }
    }
    s.guide_clip_keyframes.push_back(std::move(kf));
  }
  const double gc_ms = since_ms(g0);
  s.keyframe_ms += gc_ms;
  out.encode_ms += gc_ms;
  log("extend", std::format("count={} ms={:.0f}", s.guide_clip_keyframes.size(), gc_ms));
}

void pack_request_from_encoded(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               const engine::Encoded& encoded, bool has_guide, bool is_pcrg,
                               const engine::GazeSet* gazes, double gaze_ms, std::size_t eff_budget_bytes,
                               cudaStream_t stream, RenderState& s, engine::RenderResult& out,
                               const std::function<void()>* on_prompt_miss) {
  const auto mark = Clock::now();
  std::optional<engine::Encoded> augmented;
  const engine::Encoded* src_encoded = &encoded;
  if (s.canvas.active || !s.refmod_blocks.empty() || !s.guide_clip_keyframes.empty()) {
    augmented = encoded;
    if (s.canvas.active) augmented->canvas = s.canvas.encoded;
    if (!s.refmod_blocks.empty()) augmented->refmods = s.refmod_blocks;
    if (!s.guide_clip_keyframes.empty())
      augmented->keyframes.insert(augmented->keyframes.end(), s.guide_clip_keyframes.begin(),
                                  s.guide_clip_keyframes.end());
    src_encoded = &*augmented;
  }
  if (!s.geometry.standalone_audios.empty()) {
    const char* mode_name =
        s.eff_pack.audio_mode == engine::AudioMode::generate
            ? "generate"
            : (s.eff_pack.audio_mode == engine::AudioMode::forced
                   ? "forced"
                   : (s.eff_pack.audio_mode == engine::AudioMode::locked_latent ? "locked_latent" : "none"));
    log("audio_refs", std::format("count={} mode={} ref_t={}", s.geometry.standalone_audios.size(), mode_name,
                                  s.geometry.total_ref_audio_t()));
  }
  if (!s.wplan.is_windowed()) {
    if (opts.window_frames > 0) {
      warn("window", std::format("--window-frames {} collapses to a single pass for this {}-frame clip (window covers "
                                 "the full clip); rendering single-pass.",
                                 opts.window_frames, s.geometry.frames));
    }
    model::Options pack_opts = opts;
    pack_opts.pack = s.eff_pack;
    s.request = is_pcrg ? pack_pcrg(*src_encoded, s.eff, s.geometry, pack_opts)
                        : (gazes ? pack_gaze(*src_encoded, *gazes, gaze_ms, s.eff, s.geometry, pack_opts)
                                 : engine::pack(*src_encoded, s.eff, s.eff_pack));
    s.request.control_latent = std::move(s.control_latent);
    s.request.control = opts.controlnet.schedule;
    s.request.spectral = opts.spectral;
    model::coarse::check_request(s.request);
    out.pack_ms += since_ms(mark);
    return;
  }
  if (opts.spectral.active()) throw engine::ValidationError("spectral: is incompatible with windowed mode", "spectral");

  const std::vector<engine::Prompt> win_prompts =
      window_prompts(opts, model, codecs, s, stream, out, on_prompt_miss);
  s.wpacked = engine::pack_windows(*src_encoded, s.eff, s.eff_pack, s.wplan, opts.is_window_rope_global, win_prompts);
  const int steps = std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1);
  s.window_schedule = engine::resolve_window_schedule(opts.window_blend, steps, has_guide);
  const std::string blend_label = format_window_blend(opts.window_blend);
  const int carry_tok = s.window_schedule.seq_steps <= 0
                            ? 0
                            : (s.window_schedule.carry_tokens > 0 ? s.window_schedule.carry_tokens : s.wplan.overlap_t);
  const int carry_f = carry_tok > 0 ? engine::window_pixel_frames(carry_tok) : 0;
  log("context_window",
      std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={} seq_steps={}/{} carry={}({}f)",
                  s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                  s.wplan.window_t, engine::window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                  s.wplan.windows.size(), opts.is_window_rope_global ? "global" : "local", blend_label,
                  s.window_schedule.seq_steps, steps, carry_tok, carry_f));
  if (s.wplan.auto_windowed) {
    const double need_gib = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
    const double bud_gib = double(eff_budget_bytes) / double(std::size_t(1) << 30);
    const bool is_int4 = model.profile.precision.weights == linear::Format::int4 ||
                         model.profile.precision.weights == linear::Format::nvfp4;
    warn("context_window",
         std::format("auto-windowing enabled (single-pass needs ~{:.1f} GiB > {:.1f} GiB VRAM budget; {} windows of "
                     "{}f, blend={}). Tip: separate per-window prompt beats with `||` (or `|`) so each window gets "
                     "its own prompt.{}",
                     need_gib, bud_gib, s.wplan.windows.size(), engine::window_pixel_frames(s.wplan.window_t),
                     blend_label,
                     is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                             : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.0 GiB) or lower "
                               "--size/--frames for single-pass."));
  }

  const std::vector<engine::WindowPins> pins = engine::plan_window_pins(s.wplan, s.window_schedule);
  s.ctx_windows.clear();
  s.ctx_windows.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const auto& w = s.wplan.windows[wi];
    s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                             std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                             w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                             std::move(s.wpacked.windows[wi].text), pins[wi].video, pins[wi].audio});
  }
  const auto& br = s.wpacked.base_request;
  s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
  s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
  out.pack_ms += since_ms(mark);
}

namespace {

void pack_request(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                  const ConditioningResult& cond, std::size_t eff_budget_bytes, cudaStream_t stream, RenderState& s,
                  engine::RenderResult& out, const std::function<void()>* on_prompt_miss) {
  pack_request_from_encoded(opts, model, codecs, cond.source(), cond.has_guide, cond.is_pcrg,
                            cond.gazes ? &*cond.gazes : nullptr, cond.gaze_ms, eff_budget_bytes, stream, s, out,
                            on_prompt_miss);
  const bool stage1_two = s.two_stage.active;
  const int stop_step = stage1_two ? s.two_stage.stage1_stop_after_step : opts.stop_after_step;
  if (!s.wplan.is_windowed()) {
    s.request.dwd_adapter = stage1_two ? std::filesystem::path{} : opts.dwd_adapter;
    s.request.stop_after_step = stop_step;
  } else {
    s.wpacked.base_request.dwd_adapter = stage1_two ? std::filesystem::path{} : opts.dwd_adapter;
    s.wpacked.base_request.stop_after_step = stop_step;
  }
}

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

}

RefTokenPlan plan_ref_tokens(const engine::Geometry& g, const engine::CodecOpsdSettings& settings,
                             bool is_windowed) noexcept {
  const bool has_guide = g.has_any_vae_guide();
  const bool is_pcrg = has_guide && (settings.mode == engine::RefTokensMode::pcrg);
  const bool run_gaze = !is_windowed && (has_guide || g.has_any_vae_sheet()) && settings.is_enabled &&
                        settings.mode == engine::RefTokensMode::codec;
  return {has_guide, is_pcrg, run_gaze, run_gaze && settings.is_vlm_drop};
}

void check_inputs(const tela_inputs& in) {
  if (in.request) return;
  const std::vector<tela_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const tela_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<tela_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  const std::vector<tela_audio_ref> audios = engine::input_audios(in);
  for (std::size_t i = 0; i < audios.size(); ++i) {
    const tela_audio_ref& a = audios[i];
    if (!a.pcm || a.samples <= 0 || a.rate <= 0 || a.channels <= 0)
      throw std::runtime_error(audios.size() == 1
                                   ? "inputs: the audio has no samples, rate or channels"
                                   : "inputs: audio ref " + std::to_string(i + 1) + " has no samples, rate or channels");
  }
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

WindowPlanChoice plan_windows_for_attention(
    int total_video_t, int total_audio_t, int total_ref_audio_t, int window_frames, int window_overlap,
    const model::StepCacheCheck& cache_check, const plan::Settings& attn,
    const std::function<engine::WindowFit(int, const plan::Settings&)>& fit_for) {
  const plan::Settings fit_attn = model::effective_step_attention(cache_check, attn, false);
  const plan::Settings bare_attn = model::windowed_attention(fit_attn);
  engine::WindowFitFn bare_fn;
  if (!(bare_attn == fit_attn)) {
    bare_fn = [&](int win_t) { return fit_for(win_t, bare_attn); };
  }
  engine::WindowPlan plan = engine::plan_windows(
      total_video_t, total_audio_t, total_ref_audio_t, window_frames, window_overlap,
      [&](int win_t) { return fit_for(win_t, fit_attn); }, std::move(bare_fn));
  const bool dropped = plan.dropped_step_cache;
  return {std::move(plan), dropped ? model::windowed_attention(attn) : attn, dropped};
}

WindowPlanChoice plan_h3_windows(const model::Options& opts, const model::Model& model, const engine::Geometry& g,
                                 const engine::PackSettings& pack, std::span<const engine::RefModBlock> refmods,
                                 const plan::Settings& attn, int steps, float cfg_scale, bool has_dwd,
                                 bool has_early_stop, model::looped::Run* loop) {
  std::size_t deferred_dit_bytes = 0;
  if (model.heap.used() == 0) {
    constexpr std::size_t k_inner = std::size_t(model::heads) * model::head_dim;
    constexpr std::size_t k_block_elems =
        (4u * k_inner + 3u * std::size_t(model::ffn)) * std::size_t(model::hidden);
    const linear::Format fmt = model.profile.precision.weights;
    const std::size_t one_block =
        fmt == linear::Format::bf16 ? (k_block_elems * 2u)
        : (fmt == linear::Format::int8 ? k_block_elems : ((k_block_elems * 9u) / 16u));
    constexpr std::size_t k_refiner_elems =
        std::size_t(model::refiner_block_count) * (4u * std::size_t(model::hidden) + 3u * std::size_t(model::ffn)) *
        std::size_t(model::hidden);
    constexpr std::size_t k_cond_elems = std::size_t(model::hidden) * std::size_t(model::text_dim);
    const std::size_t non_block = (k_refiner_elems + k_cond_elems) * sizeof(__nv_bfloat16);
    deferred_dit_bytes = vram::sat_add(non_block, vram::sat_add(one_block, one_block));
    if (!opts.controlnet.path.empty()) {
      deferred_dit_bytes = vram::sat_add(
          deferred_dit_bytes, model::controlnet::estimate_bytes(opts.controlnet.path, model.profile.precision.weights));
    }
  }
  const bool has_cond_guides = std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                                           [](const engine::GuideClipSpec& gc) { return gc.mode == engine::AnchorMode::cond; });
  const bool has_mask_guides = std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                                           [](const engine::GuideClipSpec& gc) { return gc.mode == engine::AnchorMode::mask; });
  const model::StepCacheCheck cache_check{
      .steps = steps,
      .sampler = pack.sampler,
      .has_dwd = has_dwd,
      .has_early_stop = has_early_stop,
      .has_control = !opts.controlnet.path.empty(),
      .has_spectral = opts.spectral.active(),
      .has_slg = pack.guidance.has_slg(),
      .has_keyframe_until = pack.keyframe_until > 0.f && (g.has_keyframes() || has_cond_guides),
      .has_heterogeneous_mask = pack.has_audio_window() || has_mask_guides || !opts.mask.empty(),
      .has_sigma_lora = std::any_of(opts.loras.begin(), opts.loras.end(), [](const lora::File& f) {
        return f.apply == lora::Apply::branch && f.strength != 0.f && f.sigma.active();
      }),
  };
  return plan_windows_for_attention(
      g.video_t, g.audio_t, g.total_ref_audio_t(), opts.window_frames, opts.window_overlap, cache_check, attn,
      [&](int win_t, const plan::Settings& probe_attn) -> engine::WindowFit {
        const engine::WindowTokenEstimate est =
            engine::estimate_window_tokens(g, refmods, win_t, opts.guide_clips);
        if (!engine::window_tokens_fit_int(est, 1024)) return {false, 0};
        const model::FitEstimate fe = model::estimate_fit(
            model, int(1024 + est.media_tokens), 1024, int(est.ref_video_tokens), int(est.media_tokens),
            est.latent_floats, steps, probe_attn, cfg_scale > 1.0f, has_dwd, !opts.controlnet.path.empty(),
            model::guidance::workspace_bytes(pack.guidance, est.latent_floats, cfg_scale > 1.0f) +
                deferred_dit_bytes, loop, loop ? std::size_t(est.audio_t) * model::audio_in * model::audio_streams : 0);
        return {fe.fits, fe.peak_bytes};
      });
}

void commit_window_plan(RenderState& s, WindowPlanChoice choice) {
  s.wplan = std::move(choice.plan);
  if (choice.dropped_cache) {
    s.eff_attn = choice.attn;
    perf::state().note("step_cache_drop", "reason=window_fit impact=step_cache_off");
  }
}

void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (!opts.first_frame.empty()) {
    engine::check_file(opts.first_frame, "first_frame");
    s.first_frame_pic = engine::read_picture(opts.first_frame);
    s.keyframes.first = {s.first_frame_pic.rgb.data(), s.first_frame_pic.width, s.first_frame_pic.height, 0.0};
  }
  if (!opts.last_frame.empty()) {
    engine::check_file(opts.last_frame, "last_frame");
    if (!opts.first_frame.empty() && same_file_path(opts.first_frame, opts.last_frame)) {
      s.keyframes.last = s.keyframes.first;
    } else {
      s.last_frame_pic = engine::read_picture(opts.last_frame);
      s.keyframes.last = {s.last_frame_pic.rgb.data(), s.last_frame_pic.width, s.last_frame_pic.height, 0.0};
    }
  }
  for (const engine::GuideClipSpec& gc : opts.guide_clips) engine::check_file(gc.path, "extend");
  if (!opts.guide_clips.empty()) {
    const fs::path& first_clip = opts.guide_clips.front().path;
    if (av_latent::is_path(first_clip)) {
      const av_latent::Info info = av_latent::probe(first_clip, "extend");
      s.eff_pack.extend_width = info.width();
      s.eff_pack.extend_height = info.height();
    } else {
      const engine::ClipProbe probe = engine::probe_clip(first_clip);
      s.eff_pack.extend_width = probe.width;
      s.eff_pack.extend_height = probe.height;
    }
  }
  engine::inpaint::CanvasMedia cm;
  if (opts.latent_upscaler.active() && opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr &&
      opts.canvas.empty() && !s.eff_pack.is_prompt_guide(0)) {
    const std::vector<tela_video> in_guides =
        engine::input_guides(s.eff, s.eff_pack.audio_mode, false, s.eff_pack.audio_window);
    if (in_guides.size() == 1 && in_guides[0].rgb != nullptr && in_guides[0].frames >= 1) {
      const tela_video& g0 = in_guides[0];
      init_refvsr_canvas(g0.rgb, g0.frames, g0.width, g0.height, opts.latent_upscaler, "guide", s.eff, s.canvas);
      if (g0.audio != nullptr && g0.audio_samples > 0 && g0.audio_rate > 0 && g0.audio_channels > 0) {
        s.canvas.audio_samples = g0.audio_samples;
        s.canvas.audio_rate = g0.audio_rate;
        s.canvas.audio.resize(std::size_t(g0.audio_samples) * 2);
        for (int i = 0; i < g0.audio_samples; ++i) {
          s.canvas.audio[std::size_t(i) * 2] = g0.audio[std::size_t(i) * g0.audio_channels];
          s.canvas.audio[std::size_t(i) * 2 + 1] =
              g0.audio[std::size_t(i) * g0.audio_channels + (g0.audio_channels > 1 ? 1 : 0)];
        }
        s.canvas.encode_audio_locked = true;
      }
      if (s.eff.audio == g0.audio) {
        s.eff.audio = nullptr;
        s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;
      }
      s.eff.guide = nullptr;
      s.eff.guides = nullptr;
      s.eff.guide_count = 0;
      s.eff.guide_frames = 0;
      s.eff.guide_width = 0;
      s.eff.guide_height = 0;
    }
  }
  prepare_canvas(opts, s.eff_pack, s.eff, s.canvas, cm);
  if (s.canvas.active && opts.latent_upscaler.active() &&
      opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    if (!s.eff_pack.sheet_megapixels) s.eff_pack.sheet_short_edge = model::k_refvsr_ref_short_edge;
    if (s.canvas.encode_audio_locked) {
      if (model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none &&
          !s.eff_pack.has_audio_window() && engine::input_audios(s.eff).empty()) {
        s.eff_pack.audio_mode = engine::AudioMode::locked_latent;
      } else {
        s.canvas.encode_audio_locked = false;
        if (s.eff_pack.has_audio_window() && engine::input_audios(s.eff).empty() && !s.canvas.audio.empty() &&
            s.canvas.audio_samples > 0 && s.canvas.audio_rate > 0) {
          s.eff.audio = s.canvas.audio.data();
          s.eff.audio_samples = s.canvas.audio_samples;
          s.eff.audio_rate = s.canvas.audio_rate;
          s.eff.audio_channels = 2;
        }
      }
    }
  }
  if (s.canvas.active &&
      std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return gc.mode == engine::AnchorMode::mask; }))
    throw engine::ValidationError("--extend cannot be combined with --canvas (use --extend <clip>:soft)", "extend");
  engine::resolve_render_audio(s.eff, s.eff_pack, opts.has_explicit_audio_mode, s.canvas.audio, cm, s.canvas.frames,
                               !s.canvas.encoded.audio_latent.empty());
  if (s.eff_pack.audio_mode == engine::AudioMode::none) strip_audio(s);
  if (!opts.refmods.empty()) {
    const bool allow_audio =
        model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none && s.eff.frames != 1;
    s.refmod_blocks = open_refmod_blocks(opts.refmods, allow_audio);
    s.eff_pack.visual_refmod_count = int(std::count_if(
        s.refmod_blocks.begin(), s.refmod_blocks.end(),
        [](const engine::RefModBlock& b) { return b.kind != refmod::Kind::audio; }));
  }
  if (!s.eff_pack.pins.empty()) {
    const std::vector<tela_picture> sheets = engine::input_sheets(s.eff);
    for (std::size_t i = 0; i < std::min(sheets.size(), s.eff_pack.pins.size()); ++i)
      if (s.eff_pack.pins[i] >= 0) s.keyframes.pinned.push_back(sheets[i]);
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  // inherited branch only:
  // no other branch can claim it
  if (s.geometry.extend_canvas_inherited)
    log("extend", std::format("geometry source={}x{} (pass --size to override)", s.geometry.width,
                              s.geometry.height));
  if (s.eff_pack.is_lock_video) {
    if (!model.weights.has_audio)
      throw engine::ValidationError("dub: --dub is not supported on image-only checkpoints without audio", "dub");
    if (s.geometry.frames <= 1 || s.geometry.audio_t <= 0)
      throw engine::ValidationError("dub: --dub requires a multi-frame video (--frames >= 5)", "dub");
  }
  if (s.eff_pack.guidance.needs_cfg() && s.eff.cfg_scale <= 1.0f)
    throw engine::ValidationError(
        "guidance: --guidance stages (zero-star, apg, tcfg, norm) require --cfg > 1.0", "guidance");
  if (s.eff_pack.guidance.has_slg() && !opts.controlnet.path.empty())
    throw engine::ValidationError(
        "guidance: --slg cannot be combined with --controlnet (skipped layers have no residual to inject into)",
        "slg");
  if (s.geometry.frames == 1) {
    if (!opts.guide_clips.empty())
      throw engine::ValidationError("--extend requires video generation (--frames >= 5)", "extend");
    if (opts.stop_after_step > 0)
      throw engine::ValidationError("stop-after-step: requires video generation (--frames >= 5)", "stop-after-step");
    s.eff_pack.audio_mode = engine::AudioMode::none;
    strip_audio(s);
  }
  if (!opts.guide_clips.empty()) {
    const engine::AudioMode eff_audio = model.weights.has_audio ? s.eff_pack.audio_mode : engine::AudioMode::none;
    for (const engine::GuideClipSpec& gc : opts.guide_clips) {
      if (av_latent::is_path(gc.path)) probe_latent_guide_clip(gc, s.geometry, eff_audio);
    }
  }
  if (opts.latent_upscaler.active()) check_two_stage_upfront(opts, model, s);
  const int steps = std::max(1, int(s.eff_pack.knots.size()) - 1);
  const int stop_step = s.two_stage.active ? s.two_stage.stage1_stop_after_step : opts.stop_after_step;
  if (stop_step > 0 && stop_step >= steps)
    throw engine::ValidationError(std::format("stop-after-step={} must be < total steps ({})", stop_step, steps),
                                  "stop-after-step");
  if (s.eff_pack.resume_step > 0 && s.eff_pack.resume_step >= steps)
    throw engine::ValidationError(
        std::format("resume-step={} must be < total steps ({})", s.eff_pack.resume_step, steps), "resume-step");
  commit_window_plan(s, plan_h3_windows(opts, model, s.geometry, s.eff_pack, s.refmod_blocks, s.eff_attn, steps,
                                        s.eff.cfg_scale, !opts.dwd_adapter.empty() && !s.two_stage.active,
                                        stop_step > 0, s.loop.get()));
  if ((opts.looped.hybrid() || opts.looped.tail_mode() != model::TailMode::off) && s.wplan.is_windowed())
    throw engine::ValidationError(
        std::format("Looped and audio tail require a single window (estimated {} bytes)", s.wplan.est_single_pass_bytes),
        opts.looped.hybrid() ? "looped-adapter" : "audio-tail");
  if (opts.spectral.active()) {
    if (s.wplan.is_windowed()) throw engine::ValidationError("spectral: is incompatible with windowed mode", "spectral");
    model::coarse::check_shape(opts.spectral, s.geometry.video_t, s.geometry.height / model::latent_pixels,
                               s.geometry.width / model::latent_pixels, steps);
  }
  if (!opts.controlnet.path.empty() && s.wplan.is_windowed())
    throw std::runtime_error("controlnet: this render needs context windowing, which --controlnet does not support yet; "
                             "lower --frames or --size, or raise --vram-budget");
  if (s.wplan.is_windowed() && opts.latent_upscaler.active() &&
      opts.latent_upscaler.mode == model::LatentUpscaleMode::split)
    throw engine::ValidationError(
        "latent-upscaler: split mode (:<S1>+<S2>) holds stage 1 at step S1 via --stop-after-step and cannot run with "
        "context windowing; use --window-frames 0, or :denoise=<d> / upscale-only with windows",
        "latent-upscaler");
  engine::check_render_compat(
      s.geometry, s.wplan,
      {.has_dwd_adapter = !opts.dwd_adapter.empty() && !s.two_stage.active,
       .cfg_scale = s.eff.cfg_scale,
       .prompt_neg = s.eff.prompt_neg ? std::string_view(s.eff.prompt_neg) : std::string_view{},
       .keyframe_until = s.eff_pack.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = s.eff_pack.audio_mode,
       .audio_window = s.eff_pack.audio_window,
       .sampler = s.eff_pack.sampler,
       .window_blend = opts.window_blend,
       .steps = steps,
       .stop_after_step = stop_step,
       .has_guidance = !s.eff_pack.guidance.is_default(),
       .guide_clips = opts.guide_clips});
  if (s.relay.fn) {
    s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
    s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16,
    s.relay.base.video_w = s.geometry.width / 16;
    s.relay.emit(TELA_STAGE_ENCODE_START);
  }
}

void invoke_on_prompt_miss(bool need_prompt, const std::function<void()>* on_prompt_miss) {
  if (need_prompt && on_prompt_miss && *on_prompt_miss) (*on_prompt_miss)();
}

engine::Prompt resolve_window_prompt(bool use_cache,
                                     const std::function<std::optional<engine::Prompt>()>& try_cache,
                                     const std::function<void()>* on_prompt_miss,
                                     const std::function<engine::Prompt()>& encode_fn) {
  if (use_cache && try_cache) {
    if (std::optional<engine::Prompt> hit = try_cache()) return std::move(*hit);
  }
  invoke_on_prompt_miss(true, on_prompt_miss);
  return encode_fn();
}

void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out,
                               const std::function<void()>* on_prompt_miss) {
  const bool has_video_guide_clip = std::any_of(
      opts.guide_clips.begin(), opts.guide_clips.end(),
      [](const engine::GuideClipSpec& gc) { return !av_latent::is_path(gc.path); });
  const bool need_video_enc = s.geometry.has_any_vae_sheet() || s.geometry.has_any_vae_guide() ||
                              s.geometry.has_keyframes() || (s.canvas.active && s.canvas.encoded.latent.empty()) ||
                              !opts.controlnet.path.empty() || has_video_guide_clip;
  const bool skip_decode = opts.skips_decode();
  const bool use_dwd = opts.uses_dwd();
  const bool need_image_dec = !skip_decode && !use_dwd && s.geometry.video_t == 1 && !opts.image_vae.empty();
  const bool guide_audio_possible = model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none;
  const bool need_guide_clip_audio =
      guide_audio_possible && s.geometry.audio_t > 0 &&
      std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return gc.include_audio && !av_latent::is_path(gc.path); });
  const bool need_canvas_audio = s.canvas.active && s.canvas.encode_audio_locked &&
                                 s.canvas.encoded.audio_latent.empty() && s.geometry.audio_t > 0;
  const bool need_audio = s.geometry.has_any_vae_audio() ||
                          (!skip_decode && s.eff_pack.needs_audio_decode() && s.geometry.audio_t > 0) ||
                          (s.geometry.is_remake && s.geometry.audio_t > 0 && s.geometry.target_audio_samples > 0) ||
                          need_guide_clip_audio || need_canvas_audio;
  codecs.check_required(need_video_enc, !skip_decode && !use_dwd && !need_image_dec && !s.eff_pack.is_lock_video,
                        need_image_dec, need_audio);

  ScopeGuard finish_codecs{[&] { codecs.finish_encode(); }};

  const std::size_t eff_budget_bytes = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  const ConditioningResult cond = run_conditioning(opts, model, codecs, cache, stream, s, out, on_prompt_miss);
  encode_canvas(opts, model, codecs, s.geometry, s.canvas, stream, out);
  if (s.two_stage.active && opts.latent_upscaler.mode != model::LatentUpscaleMode::upscale_only) {
    s.stage2_encoded = cond.source();
    s.stage2_gazes = cond.gazes;
    s.stage2_gaze_ms = cond.gaze_ms;
    s.stage2_has_guide = cond.has_guide;
    s.stage2_is_pcrg = cond.is_pcrg;
  }
  encode_control(opts, model, codecs, s, stream, out);
  encode_guide_clips(opts, model, codecs, s, stream, out);
  pack_request(opts, model, codecs, cond, eff_budget_bytes, stream, s, out, on_prompt_miss);
}

}
