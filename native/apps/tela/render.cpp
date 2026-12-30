#include "cli.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "tela/engine.h"
#include "tela/version.h"
#include "output_name.h"
#include "preview.h"
#include "spec/shots.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;

struct RenderCli {
  RenderSpec spec;
  RefBundle refs;
  std::vector<fs::path> batch_guides;
  fs::path output;
  fs::path stop_preview;
  std::string request, name, shots, from;
  bool has_prompt = false;
  bool has_name = false;
  bool dry_run = false;
  MetadataMode metadata = MetadataMode::embed;
  float preview_scale = 1.0f;
};

bool is_latent_output_ext(const fs::path& path) {
  return !path.empty() && ascii_lower(parse::utf8_from_path(path.extension())) == ".safetensors";
}

void write_latent_output(const tela_engine* eng, const tela_outputs& out, const tela_output_spec& spec,
                         const fs::path& dst, std::string_view metadata_json = {}) {
  if (!out.latent || out.latent_floats == 0 || spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 ||
      spec.latent_w <= 0)
    throw std::runtime_error("render produced no latent tensor for " + parse::utf8_from_path(dst));
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.emplace_back(
      "video", TensorView{Dtype::f32, {spec.latent_c, spec.latent_t, spec.latent_h, spec.latent_w},
                          reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)});
  const float* audio_data = nullptr;
  std::size_t audio_floats = 0;
  int audio_shape[4]{};
  int audio_ndim = 0;
  if (tela_get_audio_latent(eng, &audio_data, &audio_floats, audio_shape, &audio_ndim) == 0 && audio_data != nullptr &&
      audio_floats > 0 && audio_ndim > 0) {
    std::vector<std::int64_t> ashape(audio_shape, audio_shape + audio_ndim);
    tensors.emplace_back("audio", TensorView{Dtype::f32, std::move(ashape),
                                             reinterpret_cast<const std::byte*>(audio_data),
                                             audio_floats * sizeof(float)});
  }
  const engine::AudioStateView audio_state = engine::last_audio_state(eng);
  if (!audio_state.data.empty() && audio_state.ndim > 0 && audio_state.ndim <= int(audio_state.shape.size())) {
    std::vector<std::int64_t> sshape(audio_state.shape.begin(), audio_state.shape.begin() + audio_state.ndim);
    tensors.emplace_back("audio_state", TensorView{Dtype::f32, std::move(sshape),
                                                   reinterpret_cast<const std::byte*>(audio_state.data.data()),
                                                   audio_state.data.size() * sizeof(float)});
  }
  std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_av_latent_v1"}};
  if (spec.family && *spec.family) meta.emplace_back("family", spec.family);
  if (!metadata_json.empty()) meta.emplace_back("tela", std::string(metadata_json));
  write_safetensors(dst, tensors, meta);
}

RenderSpec make_resolved_spec(const RenderSpec& base, const engine::RenderMeta& meta, const tela_engine* eng,
                              int w, int h, int frames, const fs::path* batch_guide = nullptr) {
  RenderSpec s = base;
  if (!has_option_key(s.options, "preset") && !has_option_key(s.options, "checkpoint") && s.model.empty()) {
    if (engine::resolved_preset_label(eng).ends_with(" (auto)")) s.options.insert(s.options.begin(), "preset=default");
  }
  const fs::path ckpt = engine::resolved_checkpoint(eng);
  if (!ckpt.empty()) s.model = parse::utf8_from_path(ckpt.filename());
  else if (!meta.model.empty()) s.model = meta.model;
  if (w > 0 && h > 0) { s.width = w; s.height = h; s.size = std::to_string(w) + "x" + std::to_string(h); }
  if (frames > 0) { s.frames = frames; s.seconds.reset(); }
  if (batch_guide) s.refs.push_back(parse::utf8_from_path(*batch_guide));
  return s;
}

std::vector<std::string> collect_asset_values(std::span<const std::string> opts, std::string_view subdir) {
  std::vector<std::string> out;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (!has_eq) continue;
    const engine::OptionDef* def = find_known_option(k);
    if (!def || def->kind != engine::OptionKind::model_asset || !def->model_subdir || def->model_subdir != subdir)
      continue;
    const std::string low = ascii_lower(v);
    if (low == "none" || low == "off") out.clear();
    else out.emplace_back(v);
  }
  return out;
}

RenderCli parse_args(const std::vector<std::string>& args) {
  RenderCli cli;
  for (FlagCursor pre{args, 0, true}; !pre.done();) {
    auto [key, eq] = pre.next();
    std::string norm = ascii_lower(key);
    std::replace(norm.begin(), norm.end(), '_', '-');
    if (norm == "from") {
      if (!cli.from.empty()) usage("--from may only be specified once");
      cli.from = pre.need(key, eq);
    } else if (!eq && pre.peek()) {
      (void)pre.need(key, eq);
    }
  }
  if (!cli.from.empty()) {
    cli.spec = load_spec_file(path_from_utf8(cli.from));
    cli.has_prompt = !cli.spec.prompt.empty();
    cli.refs = parse_refs(cli.spec.refs);
  }
  bool cli_has_refs = false, cli_has_frames = false, cli_has_seconds = false, cli_has_model = false;
  auto begin_ref_override = [&] {
    if (!cli.from.empty() && !cli_has_refs) {
      cli.spec.refs.clear();
      cli.refs = {};
    }
    cli_has_refs = true;
  };
  std::vector<fs::path> guide_lists;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    std::string norm = ascii_lower(key);
    std::replace(norm.begin(), norm.end(), '_', '-');

    if (norm == "from") {
      (void)cur.need(key, eq);
    } else if (norm == "ref" || norm == "input") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.add(val);
    } else if (norm == "shots") {
      cli.shots = cur.need(key, eq);
    } else if (norm == "prompt") {
      apply_spec_field(cli.spec, "prompt", cur.need(key, eq), SpecMode::local_fs);
      cli.has_prompt = true;
    } else if (norm == "prompt-neg") {
      apply_spec_field(cli.spec, "prompt-neg", cur.need(key, eq), SpecMode::local_fs);
    } else if (norm == "guide") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.guides.push_back({val, 0.0, 0});
    } else if (norm == "guides") {
      guide_lists.push_back(cur.need(key, eq));
    } else if (norm == "sheet") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.sheets.push_back({val, 0.0, 0});
    } else if (norm == "audio") {
      try {
        const AudioSpec parsed = parse_audio_entry(cur.need(key, eq));
        if (parsed.is_mode) {
          apply_spec_field(cli.spec, "audio", parsed.option_value, SpecMode::local_fs);
        } else {
          cli.spec.refs.push_back(parsed.path);
          cli.refs.audios.push_back(parsed.path);
          if (!parsed.option_value.empty())
            apply_spec_field(cli.spec, "audio", parsed.option_value, SpecMode::local_fs);
        }
      } catch (const std::exception& e) {
        usage(e.what());
      }
    } else if (norm == "output") {
      cli.output = cur.need(key, eq);
    } else if (norm == "name") {
      cli.name = cur.need(key, eq);
      cli.has_name = true;
    } else if (norm == "request") {
      cli.request = cur.need(key, eq);
    } else if (norm == "preview-scale") {
      cli.preview_scale = parse_flag_float(key, cur.need(key, eq));
      if (cli.preview_scale < 0.5f || cli.preview_scale > 4.0f) usage("--preview-scale must be in [0.5, 4]");
    } else if (norm == "stop-preview") {
      cli.stop_preview = parse::path_from_utf8(cur.need(key, eq));
      if (ascii_lower(parse::utf8_from_path(cli.stop_preview.extension())) != ".mp4")
        usage("--stop-preview writes a video preview and needs a .mp4 path");
    } else if (norm == "metadata") {
      try { cli.metadata = parse_metadata_mode(cur.need(key, eq)); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (norm == "dry-run" || norm == "explain") {
      cli.dry_run = eq ? parse::toggle(key, *eq) : true;
    } else if (norm == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (norm == "cfg" || norm == "size" || norm == "seed" || norm == "width" || norm == "height" ||
               norm == "frames" || norm == "seconds" || norm == "crf" || norm == "pix-fmt" ||
               norm == "video-codec" || norm == "video-preset" || norm == "model") {
      try {
        if (norm == "frames") { if (!cli_has_seconds) cli.spec.seconds.reset(); cli_has_frames = true; }
        else if (norm == "seconds") { if (!cli_has_frames) cli.spec.frames = 0; cli_has_seconds = true; }
        else if (norm == "width" || norm == "height") { cli.spec.size.clear(); }
        else if (norm == "model") { cli_has_model = true; }
        apply_spec_field(cli.spec, norm, cur.need(key, eq), SpecMode::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    } else {
      const engine::OptionDef* def = find_known_option(norm);
      if (!def) usage("unknown option '" + norm + "'");
      const std::string val = (def->kind == engine::OptionKind::flag) ? cur.opt(eq) : cur.need(key, eq);
      try {
        apply_spec_field(cli.spec, norm, val, SpecMode::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    }
  }
  resolve_video_encode(cli.spec.video_encode, cli.spec.video_flags);
  if (!cli.spec.model.empty() && (cli_has_model || !has_option_key(cli.spec.options, "checkpoint")))
    cli.spec.options.push_back("checkpoint=" + cli.spec.model);

  for (const fs::path& list : guide_lists) {
    std::ifstream in(list);
    if (!in) throw std::runtime_error("cannot read " + parse::utf8_from_path(list));
    bool first_line = true;
    for (std::string line; std::getline(in, line); first_line = false) {
      if (first_line && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
      const std::string_view t = parse::trim(line);
      if (!t.empty() && t.front() != '#') cli.batch_guides.emplace_back(t);
    }
  }
  const std::string save_req = find_option_value(cli.spec.options, "save-request");
  const bool has_save_request = !is_off_token(save_req);
  if (has_save_request && !cli.request.empty()) usage("--save-request cannot be combined with --request");
  if (has_save_request && !cli.shots.empty()) usage("--save-request cannot be combined with --shots");
  if (has_save_request && !cli.batch_guides.empty()) usage("--save-request cannot be combined with --guides");
  if (!cli.stop_preview.empty() && !cli.request.empty()) usage("--stop-preview cannot be combined with --request");
  if (!cli.stop_preview.empty() && !cli.shots.empty()) usage("--stop-preview cannot be combined with --shots");
  if (!cli.stop_preview.empty() && !cli.batch_guides.empty()) usage("--stop-preview cannot be combined with --guides");
  if (!cli.batch_guides.empty() && !cli.refs.guides.empty()) usage("--guides cannot be combined with video --ref");
  if (cli.spec.width > 0 && cli.spec.height == 0) usage("--width requires --height");
  if (cli.spec.height > 0 && cli.spec.width == 0) usage("--height requires --width");
  if (!cli.request.empty() && cli.output.empty()) usage("--request requires -o <latent.safetensors>");
  if (!cli.shots.empty() && !cli.batch_guides.empty()) usage("--shots cannot be combined with --guides");
  if (!cli.shots.empty() && !cli.request.empty()) usage("--shots cannot be combined with --request");
  if (!cli.from.empty() && !cli.request.empty()) usage("--from cannot be combined with --request");
  if (!cli.from.empty() && !cli.shots.empty()) usage("--from cannot be combined with --shots");
  if (cli.spec.frames > 0 && cli.spec.seconds) usage("--frames and --seconds cannot both be set");
  if (cli.spec.seed == 0) cli.spec.seed = random_seed();
  return cli;
}

struct ProbedCliTarget {
  engine::Options parsed;
  fs::path checkpoint;
  std::optional<engine::ProbedModel> probed;
  bool standalone_upscaler = false;
};

ProbedCliTarget probe_cli_target(const std::vector<std::string>& options) {
  const fetch::ScopedOffline no_fetch;
  ProbedCliTarget out;
  std::vector<std::string_view> views;
  views.reserve(options.size());
  for (const std::string& o : options) views.emplace_back(o);
  try {
    out.parsed = engine::parse_with_auto_preset(views);
  } catch (...) {
    return out;
  }
  const auto roots = parse::model_search_roots(out.parsed.has_explicit_models ? out.parsed.models : fs::path{});
  if (!out.parsed.checkpoint.empty()) {
    out.checkpoint = out.parsed.checkpoint;
    try {
      out.checkpoint = parse::resolve_model(out.checkpoint, "diffusion_models", roots, "checkpoint", true, false);
    } catch (...) {}
  } else if (out.parsed.upscaler) {
    out.standalone_upscaler = true;
    try {
      out.checkpoint = engine::resolve_upscaler_path(out.parsed.upscaler->checkpoint, roots, false);
    } catch (...) {}
  } else {
    for (const engine::Family& f : engine::families()) {
      if (f.find_default_ckpt) {
        if (const fs::path cand = f.find_default_ckpt(roots, false); !cand.empty()) {
          out.checkpoint = cand;
          break;
        }
      }
    }
  }
  if (!out.checkpoint.empty()) out.probed = probe_cached(out.checkpoint);
  return out;
}

void validate_stop_preview_cli(const RenderCli& cli) {
  if (cli.stop_preview.empty()) return;
  if (!is_latent_output_ext(cli.output))
    throw std::runtime_error("--stop-preview decodes the early-stop x0, so -o must stay a <path.safetensors>");
  if (is_inactive_latent_only_val(find_option_value(cli.spec.options, "stop-after-step")))
    throw std::runtime_error("--stop-preview needs --stop-after-step <k>");
  if (is_decode_disabled(cli.spec.options))
    throw std::runtime_error("--stop-preview needs the VAE decode that --decode=off turns off");
  if (!dub_source_video(cli.spec.options).empty())
    throw std::runtime_error("--stop-preview cannot be combined with --dub");
  if (cli.spec.frames == 1)
    throw std::runtime_error("--stop-preview requires video generation (--frames >= 5)");
}

void run_dry_run(const RenderCli& cli) {
  const fetch::ScopedOffline no_fetch;
  validate_stop_preview_cli(cli);
  const ProbedCliTarget target = probe_cli_target(cli.spec.options);
  const bool need_prompt = target.probed ? target.probed->spec.requires_prompt : !target.standalone_upscaler;

  std::vector<ShotEntry> shots;
  if (!cli.shots.empty()) {
    shots = load_shots_json(cli.shots);
    validate_shot_media_upfront(shots);
  } else if (cli.request.empty()) {
    if (need_prompt && (!cli.has_prompt || cli.spec.prompt.empty()) && !has_prompt_source(cli.spec.options))
      usage("--prompt is missing");
    for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
    validate_local_media_inputs(cli.spec);
  } else {
    engine::check_file(cli.request, "request");
  }

  std::vector<std::string> dry_opts = cli.spec.options;
  if (cli.refs.has_prompt_refs()) dry_opts.push_back("prompt-refs=" + prompt_refs_value(cli.refs));
  if (!cli.stop_preview.empty()) dry_opts.push_back("stop-preview=on");
  std::vector<std::string_view> views;
  views.reserve(dry_opts.size());
  for (const std::string& o : dry_opts) views.emplace_back(o);
  engine::Options parsed = engine::parse_with_auto_preset(views);

  const fs::path& resolved_ckpt = target.checkpoint;
  const auto& probed = target.probed;
  if (probed) {
    engine::validate_prompt_refs(parsed, probed->spec);
    for (const ShotEntry& shot : shots) {
      const RefBundle& eff_refs = shot.has_refs ? shot.refs : cli.refs;
      if (!eff_refs.has_prompt_refs()) continue;
      const std::string pr = "prompt-refs=" + prompt_refs_value(eff_refs);
      const std::string_view pv(pr);
      engine::validate_prompt_refs(engine::parse(std::span(&pv, 1)), probed->spec);
    }
    if (probed->family && probed->family->validate) {
      engine::Options check_opts = parsed;
      check_opts.checkpoint = resolved_ckpt;
      probed->family->validate(check_opts);
    }
  }

  const double dry_fps = (probed && probed->spec.default_fps > 0.f) ? double(probed->spec.default_fps) : 24.0;
  nlohmann::json plan = {
      {"dry_run", true},
      {"version", TELA_VERSION},
      {"preset", parse::utf8_from_path(parsed.preset)},
      {"preset_auto", parsed.is_auto_preset},
      {"checkpoint", parse::utf8_from_path(resolved_ckpt)},
      {"family", probed && probed->family ? std::string(probed->family->name) : std::string{}},
      {"format", checkpoint_format_label(parse::utf8_from_path(resolved_ckpt.filename()))},
      {"device", parsed.device},
      {"vram_budget_bytes", parsed.vram_budget_bytes},
      {"ram_budget_bytes", parsed.ram_budget_bytes},
      {"prompt", cli.spec.prompt},
      {"prompt_neg", cli.spec.prompt_neg},
      {"width", cli.spec.width},
      {"height", cli.spec.height},
      {"frames", resolve_frames_for_fps(cli.spec, dry_fps)},
      {"seed", cli.spec.seed},
      {"cfg", cli.spec.cfg},
      {"refs", cli.spec.refs},
      {"options", cli.spec.options},
      {"output", parse::utf8_from_path(cli.output)},
      {"metadata", metadata_mode_name(cli.metadata)},
      {"shots_count", shots.size()},
  };
  if (!cli.stop_preview.empty()) plan["stop_preview"] = parse::utf8_from_path(cli.stop_preview);

  // #242: echo the parsed per-shot text so a dry run can prove that non-ASCII
  // prompts survived CLI parsing byte-for-byte. Before the path_from_utf8()
  // probe fix, hosts whose ANSI code page cannot represent the prompt bytes
  // threw while probing for a file path (Win32 error 1113 on zh-CN ACP=936).
  if (!shots.empty()) {
    nlohmann::json shot_plans = nlohmann::json::array();
    for (const ShotEntry& shot : shots) {
      nlohmann::json item = {
          {"prompt", shot.spec.prompt},
          {"frames", resolve_frames_for_fps(shot.spec, dry_fps)},
      };
      if (shot.spec.seconds) item["seconds"] = *shot.spec.seconds;
      if (shot.has_seed) item["seed"] = shot.spec.seed;
      if (shot.has_cfg) item["cfg"] = shot.spec.cfg;
      if (shot.chain) item["chain"] = *shot.chain;
      shot_plans.push_back(std::move(item));
    }
    plan["shots"] = std::move(shot_plans);
  }
  const std::string out = plan.dump(2) + "\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
}

struct Engine {
  tela_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, tela_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    handle = tela_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(tela_error(nullptr));
  }
  ~Engine() { tela_close(handle); }
  Engine(const Engine&) = delete;
  void set(const std::vector<std::string>& options) const {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    if (tela_set(handle, pairs.data(), int(pairs.size()))) throw std::runtime_error(tela_error(handle));
  }
  tela_outputs render(const tela_inputs& inputs, const engine::RenderIO& io = {}, bool* streamed_out = nullptr) const {
    tela_outputs outputs{};
    if (io.source || io.sink) {
      const bool streamed = engine::render_stream(handle, inputs, io, outputs);
      if (streamed_out) *streamed_out = streamed;
      return outputs;
    }
    if (tela_render(handle, &inputs, &outputs)) throw std::runtime_error(tela_error(handle));
    if (streamed_out) *streamed_out = false;
    return outputs;
  }
};

struct HudDetachGuard {
  tela_engine* handle = nullptr;
  std::unique_ptr<PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) tela_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

struct HudRelay {
  PreviewHud* hud = nullptr;
  const output_name::Spec* spec = nullptr;
  output_name::Fields fields;

  static void callback(void* ctx, const tela_progress_event* ev) {
    if (!ctx || !ev) return;
    auto* r = static_cast<HudRelay*>(ctx);
    if (ev->stage == TELA_STAGE_ENCODE_START && r->spec && ev->width > 0 && ev->height > 0) {
      try {
        r->fields.width = ev->width;
        r->fields.height = ev->height;
        r->fields.frames = ev->frames;
        r->hud->set_output_name(parse::utf8_from_path(output_name::preview(*r->spec, r->fields).filename()));
      } catch (...) {}
    }
    PreviewHud::callback(r->hud, ev);
  }
};

struct RelayDetach {
  tela_engine* handle = nullptr;
  ~RelayDetach() { if (handle) tela_set_progress(handle, nullptr, nullptr); }
};

tela_outputs render_with_hud(const Engine& engine, const tela_inputs& inputs, const std::string& name, float preview_scale,
                           HudDetachGuard& open_guard, bool& had_preview,
                           const output_name::Spec* out_spec = nullptr,
                           const output_name::Fields* preview_fields = nullptr,
                           const engine::RenderIO& io = {}, bool* streamed_out = nullptr) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_engine(engine.handle);
    open_guard.hud->set_output_name(name);
    HudRelay relay{open_guard.hud.get(), out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
    if (out_spec && preview_fields) tela_set_progress(engine.handle, HudRelay::callback, &relay);
    const RelayDetach detach_relay{out_spec && preview_fields ? engine.handle : nullptr};
    const tela_outputs out = engine.render(inputs, io, streamed_out);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<PreviewHud> clip_hud;
  HudRelay relay{nullptr, out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
  if (is_preview_enabled(tela_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<PreviewHud>(name, preview_scale);
    clip_hud->set_engine(engine.handle);
    relay.hud = clip_hud.get();
    if (out_spec && preview_fields) tela_set_progress(engine.handle, HudRelay::callback, &relay);
    else tela_set_progress(engine.handle, PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs, io, streamed_out);
}

std::string asset_stem(std::string_view spec) {
  const std::size_t sep = spec.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t colon = spec.find(':', base_start);
  return parse::utf8_from_path(parse::path_from_utf8(spec.substr(0, colon)).stem());
}

void run_request(const RenderCli& cli) {
  const Safetensors request(parse::path_from_utf8(cli.request));
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>(parse::utf8_from_path(cli.output.filename()), cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  tela_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const tela_outputs out =
      render_with_hud(engine, inputs, parse::utf8_from_path(cli.output.filename()), cli.preview_scale, detach, had_preview);
  tela_output_spec spec{};
  tela_get_output_spec(engine.handle, &spec);
  const std::vector<std::int64_t> shape = {
      spec.latent_c > 0 ? spec.latent_c : 24,
      spec.latent_t > 0 ? spec.latent_t : scalar("video_t"),
      spec.latent_h > 0 ? spec.latent_h : scalar("video_h"),
      spec.latent_w > 0 ? spec.latent_w : scalar("video_w"),
  };
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent),
                          out.latent_floats * sizeof(float)};
  std::vector<std::pair<std::string, std::string>> meta;
  if (cli.metadata == MetadataMode::embed) meta.emplace_back("tela", to_json(cli.spec).dump());
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}}, meta);
  if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(cli.output, cli.spec);
}

void run_clips(const RenderCli& cli) {
  const ProbedCliTarget pre_target = probe_cli_target(cli.spec.options);
  const auto& pre_probed = pre_target.probed;
  const bool need_prompt = pre_probed ? pre_probed->spec.requires_prompt : !pre_target.standalone_upscaler;
  if (need_prompt && (!cli.has_prompt || cli.spec.prompt.empty()) && !has_prompt_source(cli.spec.options))
    usage("--prompt is missing");
  for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
  validate_local_media_inputs(cli.spec);

  const std::string ff_val = role_value(cli.spec.options, engine::OptionRole::first_frame);
  const std::string lf_val = role_value(cli.spec.options, engine::OptionRole::last_frame);
  if ((!is_off_token(ff_val) || !is_off_token(lf_val)) && !cli.batch_guides.empty())
    throw std::runtime_error("--first-frame/--last-frame cannot be combined with batch --guides");

  check_audio_ref_mode(cli.refs.audios.size(), cli.spec.options);
  const bool target_is_h3 =
      !pre_target.standalone_upscaler &&
      (!pre_probed || (pre_probed->family && std::string_view(pre_probed->family->name) == "h3"));
  if (target_is_h3) {
    const float eff_cfg = cli.spec.cfg > 0.0f ? cli.spec.cfg : pre_target.parsed.cfg_scale;
    const std::string_view eff_prompt_neg = !cli.spec.prompt_neg.empty()
                                                ? std::string_view(cli.spec.prompt_neg)
                                                : std::string_view(pre_target.parsed.prompt_neg);
    if (eff_cfg > 1.0f && parse::trim(eff_prompt_neg).empty())
      throw engine::ValidationError("cfg: --cfg > 1.0 requires a non-empty --prompt-neg (negative prompt)",
                                    "prompt-neg");
  }

  const bool is_batch = !cli.batch_guides.empty();
  const std::size_t run_count = is_batch ? cli.batch_guides.size() : 1;
  const bool is_image_out = !cli.output.empty() && is_image_output_ext(cli.output);
  const bool is_latent_out = is_latent_output_ext(cli.output);
  if (const std::string lkey = active_latent_only_key(cli.spec.options); !lkey.empty() && !is_latent_out)
    throw std::runtime_error("--" + lkey + " outputs latents and requires -o <path.safetensors>");
  validate_stop_preview_cli(cli);
  if (is_decode_disabled(cli.spec.options) && !is_latent_out)
    throw std::runtime_error("--decode=off outputs latents and requires -o <path.safetensors>");
  const bool is_upscaler = pre_target.standalone_upscaler || (pre_probed && pre_probed->spec.is_upscaler);
  const bool image_only_model = pre_probed && !pre_probed->spec.supports_video;
  const bool upscaler_image_in = is_upscaler && cli.refs.guides.empty() && !is_batch && !cli.refs.sheets.empty();
  if (is_image_out && !dub_source_video(cli.spec.options).empty())
    throw std::runtime_error("dub: --dub cannot write to image output " + parse::utf8_from_path(cli.output));
  if (is_image_out && (!cli.refs.guides.empty() || is_batch))
    throw std::runtime_error("video --ref/--guide requires --frames >= 5 (image output " +
                             parse::utf8_from_path(cli.output) + " is not allowed; use an .mp4 output)");
  const int est_frames = (cli.spec.frames == 0 && !cli.spec.seconds &&
                          (is_image_out || image_only_model || upscaler_image_in))
                             ? 1
                             : resolve_frames_for_fps(cli.spec, 24.0);
  if (is_image_out && est_frames > 1)
    throw std::runtime_error("image output " + parse::utf8_from_path(cli.output) + " requires --frames 1");
  const int max_clip_frames = cli.spec.frames > 0 ? cli.spec.frames + 32 : 0;
  const double clip_target_fps = is_upscaler ? 0.0 : 24.0;

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, is_batch, output_name::overwrite_enabled()};
  const fs::path planned_out = output_name::preview(out_spec, output_name::Fields{.frames = est_frames});
  if (output_needs_ffmpeg(planned_out))
    engine::require_media_tool("ffmpeg", cli.output.empty()
                                             ? "output " + parse::utf8_from_path(planned_out.filename())
                                             : "-o " + parse::utf8_from_path(cli.output));
  if (!cli.stop_preview.empty())
    engine::require_media_tool("ffmpeg", "--stop-preview " + parse::utf8_from_path(cli.stop_preview));
  const std::vector<std::string> refmods = collect_asset_values(cli.spec.options, "refmods");

  auto make_fields = [&](std::size_t idx, const engine::RenderMeta& meta, int w, int h, int frames) {
    output_name::Fields f;
    f.prompt = cli.spec.prompt;
    f.model = meta.model;
    f.quant = meta.quant;
    f.seed = cli.spec.seed;
    f.width = w;
    f.height = h;
    f.frames = frames;
    if (!refmods.empty()) f.ref = asset_stem(refmods[0]);
    else if (!cli.refs.sheets.empty()) f.ref = parse::utf8_from_path(cli.refs.sheets[0].path.stem());
    if (is_batch) f.guide = parse::utf8_from_path(cli.batch_guides[idx].stem());
    else if (!cli.refs.guides.empty()) f.guide = parse::utf8_from_path(cli.refs.guides[0].path.stem());
    return f;
  };

  struct CliRamBudgetGuard {
    bool active = false;
    explicit CliRamBudgetGuard(const engine::Options& parsed) noexcept {
      if (!parsed.has_explicit_ram_budget) return;
      os::set_host_ram_budget_bytes(parsed.ram_budget_bytes);
      active = true;
    }
    ~CliRamBudgetGuard() noexcept {
      if (active) os::clear_host_ram_budget_bytes();
    }
    CliRamBudgetGuard(const CliRamBudgetGuard&) = delete;
    CliRamBudgetGuard& operator=(const CliRamBudgetGuard&) = delete;
  } cli_ram_guard(pre_target.parsed);

  const bool has_single_video_guide =
      is_batch || (cli.refs.guides.size() == 1 && cli.refs.sheets.empty() && cli.refs.audios.empty());
  const bool pre_stream_source =
      pre_probed && pre_probed->spec.supports_streaming_source && !is_image_out && !is_latent_out &&
      has_single_video_guide;

  const engine::Family* pre_family = pre_probed ? pre_probed->family : nullptr;
  RefBundle init_refs = cli.refs;
  if (is_batch) init_refs.guides = {{cli.batch_guides[0], 0.0, 0}};
  RefBundle eager_init_refs = init_refs;
  if (pre_stream_source) eager_init_refs.guides.clear();
  const std::vector<engine::ClipScale> init_guide_scales =
      resolve_guide_scales(eager_init_refs, pre_family, &pre_target.parsed, cli.spec.width, cli.spec.height);
  std::future<LoadedRefs> init_fut =
      std::async(std::launch::async, [eager_init_refs, max_clip_frames, clip_target_fps, init_guide_scales] {
        return load_refs(eager_init_refs, max_clip_frames, clip_target_fps, nullptr, init_guide_scales);
      });

  std::vector<std::string> engine_options = cli.spec.options;
  if (init_refs.has_prompt_refs()) engine_options.push_back("prompt-refs=" + prompt_refs_value(init_refs));
  if (run_count == 1 && !has_option_key(engine_options, "one-shot") && !has_option_key(engine_options, "oneshot"))
    engine_options.push_back("one-shot=on");
  if (is_latent_out && cli.stop_preview.empty() && !has_option_key(engine_options, "decode"))
    engine_options.push_back("decode=off");
  if (!cli.stop_preview.empty()) engine_options.push_back("stop-preview=on");

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(engine_options), 2))
    open_hud = std::make_unique<PreviewHud>(
        cli.output.empty() ? std::string("render") : parse::utf8_from_path(cli.output.filename()), cli.preview_scale);
  const Engine engine(engine_options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  const engine::ModelSpec live_spec = engine::active_model_spec(engine.handle);
  const std::optional<engine::ModelSpec> live_up_spec = engine::active_upscaler_spec(engine.handle);
  const fs::path remux_src = dub_source_video(cli.spec.options);
  tela_output_spec init_spec{};
  tela_get_output_spec(engine.handle, &init_spec);
  const double model_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;
  const int eff_frames = (cli.spec.frames == 0 && !cli.spec.seconds &&
                          (is_image_out || image_only_model || upscaler_image_in))
                             ? 1
                             : resolve_frames_for_fps(cli.spec, model_fps);
  if (is_image_out && eff_frames > 1)
    throw std::runtime_error("image output " + parse::utf8_from_path(cli.output) + " requires --frames 1");
  const bool can_stream_source =
      live_spec.supports_streaming_source && !is_image_out && !is_latent_out && has_single_video_guide;
  const bool can_stream_sink =
      (live_up_spec ? live_up_spec->supports_streaming_sink : live_spec.supports_streaming_sink) &&
      !is_image_out && !is_latent_out && remux_src.empty() && eff_frames != 1 && !image_only_model &&
      live_spec.supports_video;

  LoadedRefs init = init_fut.get();
  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };
  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      std::vector<engine::Clip> run_clips_vec;
      std::unique_ptr<engine::VideoReader> stream_reader;
      fs::path stream_guide_path;
      const std::atomic<bool>* cancel = engine::cancel_flag(engine.handle);
      if (can_stream_source) {
        stream_guide_path = is_batch ? cli.batch_guides[i] : cli.refs.guides[0].path;
        stream_reader = std::make_unique<engine::VideoReader>(stream_guide_path, cancel);
      } else {
        if (i == 0) {
          if (pre_stream_source && !init_refs.guides.empty()) {
            const engine::ClipScale fallback_scale = engine::guide_decode_scale(
                pre_family, pre_target.parsed, init_refs.guides[0].mp, cli.spec.width, cli.spec.height);
            run_clips_vec.push_back(
                engine::read_clip(init_refs.guides[0].path, max_clip_frames, clip_target_fps, {}, fallback_scale));
          } else {
            run_clips_vec = std::move(init.clips);
          }
        } else {
          run_clips_vec.push_back(next_clip_fut.get());
        }
        if (is_batch && i + 1 < cli.batch_guides.size()) {
          const fs::path next_guide = cli.batch_guides[i + 1];
          const engine::ClipScale next_scale =
              engine::guide_decode_scale(pre_family, pre_target.parsed, 0.0, cli.spec.width, cli.spec.height);
          next_clip_fut = std::async(std::launch::async, [next_guide, max_clip_frames, clip_target_fps, next_scale] {
            return engine::read_clip(next_guide, max_clip_frames, clip_target_fps, {}, next_scale);
          });
        }
      }
      const std::vector<tela_video> guide_views =
          is_batch ? make_guide_views(run_clips_vec, {}) : make_guide_views(run_clips_vec, cli.refs.guides);
      const output_name::Fields pre_fields = make_fields(
          i, meta, cli.spec.width > 0 ? cli.spec.width : (stream_reader ? stream_reader->width() : 0),
          cli.spec.height > 0 ? cli.spec.height : (stream_reader ? stream_reader->height() : 0),
          eff_frames > 0 ? eff_frames : (stream_reader ? stream_reader->frame_count() : 0));
      const std::string hud_name = parse::utf8_from_path(output_name::preview(out_spec, pre_fields).filename());
      const tela_inputs inputs = build_inputs(guide_views, init.sheet_views, init.audio_views, cli.spec.prompt,
                                            cli.spec.width, cli.spec.height, eff_frames, cli.spec.seed,
                                            cli.spec.prompt_neg, cli.spec.cfg);

      struct DeferredCliVideoSink final : public engine::FrameSink {
        std::function<output_name::ReservedPath(int, int, int)> reserve_fn;
        std::function<std::string(int, int, int)> metadata_fn;
        engine::VideoWriterOptions base_opts;
        std::shared_ptr<output_name::ReservedPath> reserved;
        std::optional<engine::VideoWriter> writer;
        bool image_mode = false;
        int img_w = 0, img_h = 0, img_frames = 0;
        std::string img_meta;
        void open(int w, int h, int expected_frames, double fps, const engine::VideoAudioSource& audio,
                  int fps_num, int fps_den) override {
          reserved = std::make_shared<output_name::ReservedPath>(reserve_fn(w, h, expected_frames));
          const std::string meta_json = metadata_fn ? metadata_fn(w, h, expected_frames) : std::string{};
          if (expected_frames == 1 && is_image_output_ext(reserved->path())) {
            image_mode = true, img_w = w, img_h = h, img_frames = 0, img_meta = meta_json;
            return;
          }
          engine::VideoWriterOptions wopts = base_opts;
          wopts.metadata_comment = meta_json;
          writer.emplace(reserved->path(), std::move(wopts));
          writer->open(w, h, expected_frames, fps, audio, fps_num, fps_den);
        }
        void write_frame(const std::uint8_t* rgb) override {
          if (image_mode) {
            if (!rgb) throw std::runtime_error("DeferredCliVideoSink: null image frame");
            if (++img_frames > 1) throw std::runtime_error("DeferredCliVideoSink: image output received >1 frame");
            tela_outputs view{};
            view.frames = rgb, view.frame_count = 1, view.width = img_w, view.height = img_h;
            engine::write_image(view, reserved->path(), img_meta);
            return;
          }
          writer->write_frame(rgb);
        }
        void finish() override {
          if (image_mode) {
            if (img_frames != 1) throw std::runtime_error("DeferredCliVideoSink: image output wrote 0 frames");
            return;
          }
          if (writer) writer->finish();
        }
      };

      std::unique_ptr<DeferredCliVideoSink> stream_sink;
      if (can_stream_sink) {
        flush_write();
        stream_sink = std::make_unique<DeferredCliVideoSink>();
        stream_sink->reserve_fn = [&](int w, int h, int f) {
          return output_name::reserve(out_spec, make_fields(i, meta, w, h, f));
        };
        if (cli.metadata == MetadataMode::embed) {
          const fs::path* guide_ptr = is_batch ? &cli.batch_guides[i] : nullptr;
          stream_sink->metadata_fn = [&, guide_ptr](int w, int h, int f) {
            return to_json(make_resolved_spec(cli.spec, meta, engine.handle, w, h, f, guide_ptr)).dump();
          };
        }
        stream_sink->base_opts.encode = cli.spec.video_encode;
        stream_sink->base_opts.cancel = cancel;
        if (stream_reader && stream_reader->probe().has_audio) {
          stream_sink->base_opts.default_audio = {engine::AudioSourceKind::copy_from_file, stream_guide_path,
                                                  stream_reader->probe().audio_codec, {}};
        }
      }

      const engine::RenderIO io{stream_reader.get(), stream_sink.get()};
      bool had_preview = false;
      bool streamed_output = false;
      const tela_outputs out = render_with_hud(engine, inputs, hud_name, cli.preview_scale, detach, had_preview,
                                               &out_spec, &pre_fields, io, &streamed_output);
      if (stream_reader) stream_reader->close();
      if (stream_sink && streamed_output) stream_sink->finish();

      tela_output_spec out_meta{};
      tela_get_output_spec(engine.handle, &out_meta);
      const double fps = out_meta.fps > 0.f ? double(out_meta.fps) : 24.0;
      flush_write();

      std::shared_ptr<output_name::ReservedPath> reserved;
      if (streamed_output && stream_sink && stream_sink->reserved) {
        reserved = std::move(stream_sink->reserved);
      } else {
        stream_sink.reset();
        const output_name::Fields post_fields =
            is_latent_out ? pre_fields : make_fields(i, meta, out.width, out.height, out.frame_count);
        reserved = std::make_shared<output_name::ReservedPath>(output_name::reserve(out_spec, post_fields));
      }
      const fs::path dst = reserved->path();
      const RenderSpec resolved = make_resolved_spec(
          cli.spec, meta, engine.handle, is_latent_out ? cli.spec.width : out.width,
          is_latent_out ? cli.spec.height : out.height, is_latent_out ? eff_frames : out.frame_count,
          is_batch ? &cli.batch_guides[i] : nullptr);
      const std::string embed_json = cli.metadata == MetadataMode::embed ? to_json(resolved).dump() : std::string{};
      if (streamed_output) {
        reserved->commit();
        if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(dst, resolved);
      } else if (is_latent_out) {
        write_latent_output(engine.handle, out, out_meta, dst, embed_json);
        reserved->commit();
        if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(dst, resolved);
        if (!cli.stop_preview.empty()) {
          if (!out.frames)
            throw std::runtime_error("--stop-preview decoded no frames from the early-stop x0");
          const output_name::Spec preview_spec{cli.stop_preview, {}, {}, false, output_name::overwrite_enabled()};
          const output_name::Fields preview_fields = make_fields(i, meta, out.width, out.height, out.frame_count);
          auto preview_reserved = output_name::reserve(preview_spec, preview_fields);
          write_output_media(out, preview_reserved.path(), cli.spec.video_encode, fps, {}, {});
          preview_reserved.commit();
          log("saved", parse::utf8_from_path(preview_reserved.path()));
        }
      } else {
        if (!out.frames && !(out.audio && out.audio_samples > 0) && out.latent)
          throw std::runtime_error(
              "render produced latents without decoded frames; pass -o <path.safetensors> or remove --decode=off");
        if (i + 1 < run_count) {
          auto owned = std::make_shared<OwnedOutput>(copy_output(out));
          const engine::VideoEncodeOptions encode = cli.spec.video_encode;
          const MetadataMode meta_mode = cli.metadata;
          pending_write = std::async(std::launch::async, [owned, reserved, encode, fps, embed_json, remux_src, meta_mode, resolved] {
            write_output_media(owned->view(), reserved->path(), encode, fps, embed_json, remux_src);
            reserved->commit();
            if (meta_mode == MetadataMode::sidecar) write_metadata_sidecar(reserved->path(), resolved);
          });
        } else {
          write_output_media(out, dst, cli.spec.video_encode, fps, embed_json, remux_src);
          reserved->commit();
          if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(dst, resolved);
        }
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str =
            is_batch ? parse::utf8_from_path(cli.batch_guides[i])
                     : (!cli.refs.guides.empty() ? parse::utf8_from_path(cli.refs.guides[0].path) : "none");
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + parse::utf8_from_path(dst) + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      } else {
        log("saved", parse::utf8_from_path(dst));
      }
    }
    flush_write();
  } catch (...) {
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

void run_shots(const RenderCli& cli) {
  if (!cli.batch_guides.empty()) throw std::runtime_error("--shots cannot be combined with --guides");
  if (cli.has_prompt) throw std::runtime_error("--shots cannot be combined with --prompt");
  if (is_latent_output_ext(cli.output))
    throw std::runtime_error("--shots cannot be combined with .safetensors latent output");
  engine::require_media_tool("ffmpeg", "--shots");

  const std::vector<ShotEntry> shots = load_shots_json(cli.shots);
  const ProbedCliTarget pre_target = probe_cli_target(cli.spec.options);
  engine::ModelSpec standalone_spec{};
  standalone_spec.is_upscaler = true;
  const engine::Family* pre_family = pre_target.probed ? pre_target.probed->family : nullptr;
  const engine::ModelSpec* pre_mspec =
      pre_target.probed ? &pre_target.probed->spec : (pre_target.standalone_upscaler ? &standalone_spec : nullptr);
  validate_shots_upfront(cli.spec, cli.refs, shots, SpecMode::local_fs, pre_family, pre_mspec);

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, false, output_name::overwrite_enabled()};

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>("storyboard", cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  tela_output_spec init_spec{};
  tela_get_output_spec(engine.handle, &init_spec);
  const double shot_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;

  output_name::Fields pre_fields;
  pre_fields.prompt = shots[0].spec.prompt;
  pre_fields.model = meta.model;
  pre_fields.quant = meta.quant;
  pre_fields.seed = cli.spec.seed;
  pre_fields.width = cli.spec.width;
  pre_fields.height = cli.spec.height;
  fs::path saved_path;

  (void)execute_shots(
      cli.spec, cli.refs, shots, shot_fps, {}, {}, nullptr, {},
      [&](const ShotRenderContext& ctx) -> ShotRenderOutput {
        engine.set(ctx.spec.options);
        const std::optional<engine::Options> shot_parsed =
            parse_guide_scale_options(ctx.eff_refs, pre_family, ctx.spec.options);
        const std::vector<engine::ClipScale> shot_scales = resolve_guide_scales(
            ctx.eff_refs, pre_family, shot_parsed ? &*shot_parsed : nullptr, ctx.spec.width, ctx.spec.height);
        const LoadedRefs media =
            load_refs(ctx.eff_refs, ctx.spec.frames <= 0 ? 0 : ctx.spec.frames + 32, 24.0, nullptr, shot_scales);
        const tela_inputs inputs =
            build_inputs(media.guide_views, media.sheet_views, media.audio_views, ctx.spec.prompt, ctx.spec.width,
                         ctx.spec.height, ctx.spec.frames, ctx.spec.seed, ctx.spec.prompt_neg, ctx.spec.cfg);
        bool had_preview = false;
        bool streamed_output = false;
        const engine::ModelSpec shot_spec = engine::active_model_spec(engine.handle);
        const std::optional<engine::ModelSpec> shot_up_spec = engine::active_upscaler_spec(engine.handle);
        const bool can_stream_shot_sink =
            (shot_up_spec ? shot_up_spec->supports_streaming_sink : shot_spec.supports_streaming_sink);
        std::unique_ptr<engine::VideoWriter> shot_writer;
        if (can_stream_shot_sink) {
          engine::VideoWriterOptions wopts;
          wopts.encode = cli.spec.video_encode;
          wopts.cancel = engine::cancel_flag(engine.handle);
          wopts.save_last_frame_png = ctx.last_frame_png;
          shot_writer = std::make_unique<engine::VideoWriter>(ctx.shot_mp4, std::move(wopts));
        }
        const std::string label = "shot_" + std::to_string(ctx.index + 1) + "_" + std::to_string(ctx.total);
        const tela_outputs out = render_with_hud(engine, inputs, label, cli.preview_scale, detach, had_preview,
                                                 nullptr, nullptr, {nullptr, shot_writer.get()}, &streamed_output);
        if (shot_writer && streamed_output) shot_writer->finish();
        tela_output_spec out_spec_v{};
        tela_get_output_spec(engine.handle, &out_spec_v);
        bool wrote_last = false;
        if (streamed_output) {
          std::error_code lf_ec;
          wrote_last = !ctx.last_frame_png.empty() && fs::exists(ctx.last_frame_png, lf_ec) && !lf_ec;
        } else {
          engine::write_clip(out, ctx.shot_mp4, cli.spec.video_encode,
                             out_spec_v.fps > 0.f ? double(out_spec_v.fps) : shot_fps);
          if (!ctx.last_frame_png.empty() && out.frames && out.frame_count > 0) {
            tela_outputs last_view = out;
            last_view.frames = out.frames + std::size_t(out.frame_count - 1) * out.width * out.height * 3;
            last_view.frame_count = 1;
            engine::write_image(last_view, ctx.last_frame_png);
            wrote_last = true;
          }
        }
        log("shot", std::string("i=") + std::to_string(ctx.index + 1) + "/" + std::to_string(ctx.total) +
                        " frames=" + std::to_string(out.frame_count) + " encode_ms=" + std::to_string(out.encode_ms) +
                        " sample_ms=" + std::to_string(out.sample_ms) + " decode_ms=" + std::to_string(out.decode_ms));
        return ShotRenderOutput{out.frame_count, out.width, out.height, out.encode_ms, out.pack_ms, out.restore_ms,
                                out.sample_ms, out.decode_ms, 0.0, out.is_cache_hit != 0, out.audio_samples,
                                out.audio_rate, wrote_last};
      },
      {},
      [&](std::span<const fs::path> shot_mp4s, const ShotRunStats& stats) {
        output_name::Fields fields = pre_fields;
        fields.width = stats.width;
        fields.height = stats.height;
        fields.frames = stats.frames;
        auto reserved = output_name::reserve(out_spec, fields);
        RenderSpec resolved = make_resolved_spec(cli.spec, meta, engine.handle, stats.width, stats.height, stats.frames);
        if (resolved.prompt.empty() && !shots.empty()) resolved.prompt = shots[0].spec.prompt;
        const std::string embed_json = cli.metadata == MetadataMode::embed ? to_json(resolved).dump() : std::string{};
        engine::concat_clips(shot_mp4s, reserved.path(), embed_json);
        reserved.commit();
        if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(reserved.path(), resolved);
        saved_path = reserved.path();
      });
  log("saved", parse::utf8_from_path(saved_path));
}

}

namespace render {

int run(const std::vector<std::string>& args) {
  if (!args.empty() && (args[0] == "--help" || args[0] == "-h")) {
    std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), usage_text().c_str());
    return 0;
  }
  const RenderCli cli = parse_args(args);
  if (cli.dry_run) {
    run_dry_run(cli);
    return 0;
  }
  if (!cli.request.empty()) run_request(cli);
  else if (!cli.shots.empty()) run_shots(cli);
  else run_clips(cli);
  return 0;
}

}

}
