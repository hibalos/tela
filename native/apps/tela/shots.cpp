#include "shots.h"

#include "core/check.h"
#include "core/os.h"
#include "engine/options.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;

std::string normalize_key_dash(std::string_view k) {
  std::string out = ascii_lower(k);
  std::replace(out.begin(), out.end(), '_', '-');
  return out;
}

std::optional<std::string> take_special_frame_token(nlohmann::json& obj, std::string_view role_opt_key,
                                                    bool allow_prev) {
  if (role_opt_key.empty()) return std::nullopt;
  std::string found_key;
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    if (normalize_key_dash(it.key()) == role_opt_key) {
      found_key = it.key();
      break;
    }
  }
  if (found_key.empty() || !obj[found_key].is_string()) return std::nullopt;
  const std::string low = ascii_lower(parse::trim(obj[found_key].get<std::string>()));
  if (low == "off" || low == "none" || (allow_prev && (low == "prev" || low == "chain"))) {
    obj.erase(found_key);
    return low;
  }
  return std::nullopt;
}

}

int resolve_frames_for_fps(const RenderSpec& spec, double fps) {
  if (spec.frames > 0) return spec.frames;
  if (spec.seconds) return std::max(1, int(std::nearbyint(*spec.seconds * (fps > 0.0 ? fps : 24.0))));
  return 0;
}

bool is_off_token(std::string_view s) {
  const std::string low = ascii_lower(s);
  return low.empty() || low == "none" || low == "off";
}

bool is_inactive_latent_only_val(std::string_view v) {
  const std::string low = ascii_lower(parse::trim(v));
  return low.empty() || low == "0" || low == "off" || low == "none" || low == "false";
}

std::string active_latent_only_key(std::span<const std::string> opts, const engine::Family* family) {
  std::vector<std::pair<std::string, std::string>> last;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    const engine::OptionDef* def = find_known_option(k, family);
    if (!def || def->role != engine::OptionRole::latent_only) continue;
    const std::string val = has_eq ? std::string(v) : std::string("1");
    auto it = std::find_if(last.begin(), last.end(), [&](const auto& p) { return p.first == k; });
    if (it != last.end()) it->second = val;
    else last.emplace_back(k, val);
  }
  for (const auto& [k, v] : last)
    if (!is_inactive_latent_only_val(v)) return k;
  return {};
}

bool is_decode_disabled(std::span<const std::string> opts) {
  const std::string v = find_option_value(opts, "decode");
  return !v.empty() && is_inactive_latent_only_val(v);
}

std::string role_key(engine::OptionRole role, const engine::Family* family) {
  const engine::OptionDef* def = find_known_role(role, family);
  return def ? std::string(def->key) : std::string{};
}

std::string role_value(std::span<const std::string> opts, engine::OptionRole role, const engine::Family* family) {
  const std::string k = role_key(role, family);
  return k.empty() ? std::string{} : find_option_value(opts, k);
}

ShotFrames resolve_shot_frames(const ShotEntry& sh, std::string_view cli_ff, std::string_view cli_lf,
                               std::string_view ff_key, std::string_view lf_key, std::size_t idx, std::size_t total) {
  ShotFrames out;
  const std::string sh_ff = ff_key.empty() ? std::string{} : find_option_value(sh.spec.options, ff_key);
  const std::string sh_lf = lf_key.empty() ? std::string{} : find_option_value(sh.spec.options, lf_key);
  if (!sh_ff.empty()) {
    const std::string low = ascii_lower(sh_ff);
    if (low == "prev" || low == "chain") out.chains_prev = (idx > 0);
    else if (!is_off_token(low)) out.first = sh_ff;
  } else if (idx == 0 && !is_off_token(cli_ff)) {
    out.first = std::string(cli_ff);
  } else if (idx > 0 && sh.chain.value_or(true)) {
    out.chains_prev = true;
  }
  if (!sh_lf.empty()) {
    if (!is_off_token(sh_lf)) out.last = sh_lf;
  } else if (idx + 1 == total && !is_off_token(cli_lf)) {
    out.last = std::string(cli_lf);
  }
  return out;
}

std::vector<ShotEntry> parse_shots_array(const nlohmann::json& arr, SpecPolicy policy, const engine::Family* family,
                                         const MediaResolver* resolver) {
  if (!arr.is_array() || arr.empty())
    throw BadRequest("--shots: expected a non-empty JSON array of shots", "shots");
  if (arr.size() > k_max_shots)
    throw BadRequest("--shots: too many shots (max " + std::to_string(k_max_shots) + ")", "shots");
  const std::string ff_key = role_key(engine::OptionRole::first_frame, family);
  const std::string lf_key = role_key(engine::OptionRole::last_frame, family);
  std::vector<ShotEntry> shots;
  shots.reserve(arr.size());
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const nlohmann::json& obj = arr[i];
    if (!obj.is_object() || !obj.contains("prompt") || !obj["prompt"].is_string())
      throw BadRequest("--shots: shot " + std::to_string(i + 1) + " is missing a string 'prompt'", "shots");
    nlohmann::json spec_obj = obj;
    ShotEntry entry;
    for (const char* ck : {"chain", "continue"}) {
      if (!spec_obj.contains(ck) || spec_obj[ck].is_null()) continue;
      if (!spec_obj[ck].is_boolean())
        throw BadRequest("--shots: shot " + std::to_string(i + 1) + " '" + ck + "' must be boolean", "shots");
      entry.chain = spec_obj[ck].get<bool>();
      spec_obj.erase(ck);
    }
    const auto special_ff = take_special_frame_token(spec_obj, ff_key, true);
    const auto special_lf = take_special_frame_token(spec_obj, lf_key, false);
    entry.has_refs = spec_obj.contains("ref") || spec_obj.contains("refs");
    entry.has_seed = spec_obj.contains("seed") && !spec_obj["seed"].is_null();
    entry.has_cfg = spec_obj.contains("cfg") && !spec_obj["cfg"].is_null();
    parse_spec_json(spec_obj, entry.spec, policy, family, resolver, true);
    if (special_ff) entry.spec.options.push_back(ff_key + "=" + *special_ff);
    if (special_lf) entry.spec.options.push_back(lf_key + "=" + *special_lf);
    if (entry.spec.frames > 0 && entry.spec.seconds)
      throw BadRequest("--shots: shot " + std::to_string(i + 1) + " cannot set both 'frames' and 'seconds'", "shots");
    entry.refs = parse_refs(entry.spec.refs);
    shots.push_back(std::move(entry));
  }
  return shots;
}

std::vector<ShotEntry> load_shots_json(const std::string& raw, SpecPolicy policy, const engine::Family* family,
                                       const MediaResolver* resolver) {
  std::string text;
  if (policy == SpecPolicy::http_upload) {
    text = raw;
  } else if (!raw.empty() && raw.front() == '@') {
    text = resolve_prompt_text(raw);
  } else if (raw.empty() || raw.front() == '[' || raw.front() == '{' || raw.find('\n') != std::string::npos ||
             raw.find('\r') != std::string::npos || raw.find('\0') != std::string::npos) {
    text = raw;
  } else {
    std::error_code ec;
    text = fs::is_regular_file(path_from_utf8(raw), ec) ? resolve_prompt_text("@" + raw) : raw;
  }
  nlohmann::json doc;
  try {
    doc = nlohmann::json::parse(text);
  } catch (const std::exception& e) {
    throw BadRequest(std::string("--shots: invalid JSON: ") + e.what(), "shots");
  }
  const nlohmann::json* arr = doc.is_array()
                                  ? &doc
                                  : (doc.is_object() && doc.contains("shots") && doc["shots"].is_array()
                                         ? &doc["shots"]
                                         : nullptr);
  if (!arr || arr->empty()) throw BadRequest("--shots: expected a non-empty JSON array of shots", "shots");
  return parse_shots_array(*arr, policy, family, resolver);
}

void validate_shot_media_upfront(std::span<const ShotEntry> shots, const engine::Family* family) {
  const std::string ff_key = role_key(engine::OptionRole::first_frame, family);
  for (const ShotEntry& sh : shots) {
    RenderSpec filtered = sh.spec;
    filtered.options.erase(std::remove_if(filtered.options.begin(), filtered.options.end(),
                                          [&](const std::string& o) {
                                            const auto [k, v, has_eq] = parse::split_pair(o, true);
                                            if (!has_eq || k != ff_key) return false;
                                            const std::string low = ascii_lower(v);
                                            return low == "prev" || low == "chain";
                                          }),
                           filtered.options.end());
    validate_local_media_inputs(filtered, family);
  }
}

void validate_shots_upfront(const RenderSpec& base, const RefBundle& base_refs, std::span<const ShotEntry> shots,
                            SpecPolicy policy, const engine::Family* family, const engine::ModelSpec* model_spec) {
  if (shots.empty()) throw BadRequest("--shots: expected a non-empty JSON array of shots", "shots");
  if (shots.size() > k_max_shots)
    throw BadRequest("--shots: too many shots (max " + std::to_string(k_max_shots) + ")", "shots");
  if (const std::string lkey = active_latent_only_key(base.options, family); !lkey.empty())
    throw BadRequest("--shots cannot be combined with --" + lkey, "shots");
  if (is_decode_disabled(base.options)) throw BadRequest("--shots cannot be combined with --decode=off", "shots");
  if (!is_off_token(find_option_value(base.options, "save-request")))
    throw BadRequest("--shots cannot be combined with --save-request", "shots");
  if (!dub_source_video(base.options).empty()) throw BadRequest("--shots cannot be combined with --dub", "shots");
  if (policy == SpecPolicy::local_fs) {
    check_refs_exist(base_refs);
    validate_local_media_inputs(base, family);
  }

  const std::string ff_key = role_key(engine::OptionRole::first_frame, family);
  const std::string lf_key = role_key(engine::OptionRole::last_frame, family);
  const std::string base_ff = role_value(base.options, engine::OptionRole::first_frame, family);
  const std::string base_lf = role_value(base.options, engine::OptionRole::last_frame, family);
  const bool target_is_h3 = !(model_spec && model_spec->is_upscaler) &&
                            ((!family && policy == SpecPolicy::local_fs) ||
                             (family && std::string_view(family->name) == "h3"));

  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    const std::string tag = "--shots: shot " + std::to_string(i + 1) + ": ";
    if (const std::string lkey = active_latent_only_key(sh.spec.options, family); !lkey.empty())
      throw BadRequest(tag + "cannot use --" + lkey + " in --shots", "shots");
    if (is_decode_disabled(sh.spec.options)) throw BadRequest(tag + "cannot use --decode=off in --shots", "shots");
    if (!is_off_token(find_option_value(sh.spec.options, "save-request")))
      throw BadRequest(tag + "cannot use --save-request in --shots", "shots");
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : base_refs;
    if (policy == SpecPolicy::local_fs) check_refs_exist(eff_refs, tag);
    const ShotFrames sf = resolve_shot_frames(sh, base_ff, base_lf, ff_key, lf_key, i, shots.size());
    if (sf.first != "off" && !fs::exists(path_from_utf8(sf.first)))
      throw BadRequest(tag + "no such first frame " + sf.first, "shots");
    if (sf.last != "off" && !fs::exists(path_from_utf8(sf.last)))
      throw BadRequest(tag + "no such last frame " + sf.last, "shots");
    std::vector<std::string> check_opts;
    for (const auto& list : {base.options, sh.spec.options})
      for (const std::string& o : list)
        if (const std::string k = parse::split_pair(o, true).key; k != "checkpoint" && k != "preset")
          check_opts.push_back(o);
    check_audio_ref_mode(eff_refs.audios.size(), check_opts);
    if (!ff_key.empty() && (sf.chains_prev || sf.first != "off"))
      check_opts.push_back(ff_key + "=" + (sf.chains_prev ? "chain" : sf.first));
    if (!lf_key.empty() && sf.last != "off") check_opts.push_back(lf_key + "=" + sf.last);
    if (eff_refs.has_prompt_refs()) check_opts.push_back("prompt-refs=" + prompt_refs_value(eff_refs));
    if (!dub_source_video(check_opts).empty()) throw BadRequest(tag + "cannot use --dub in --shots", "shots");
    preflight_validate_options(check_opts, family, model_spec);
    if (target_is_h3) {
      std::vector<std::string_view> views(check_opts.begin(), check_opts.end());
      const engine::Options parsed_opts = engine::parse(views);
      const float shot_cfg = sh.has_cfg ? sh.spec.cfg : (base.cfg > 0.0f ? base.cfg : parsed_opts.cfg_scale);
      const std::string_view shot_pneg = !sh.spec.prompt_neg.empty()
                                             ? std::string_view(sh.spec.prompt_neg)
                                             : (!base.prompt_neg.empty() ? std::string_view(base.prompt_neg)
                                                                         : std::string_view(parsed_opts.prompt_neg));
      if (shot_cfg > 1.0f && parse::trim(shot_pneg).empty())
        throw engine::ValidationError(tag + "cfg: --cfg > 1.0 requires a non-empty --prompt-neg (negative prompt)",
                                      policy == SpecPolicy::http_upload ? "prompt_neg" : "prompt-neg");
    }
  }
  if (policy == SpecPolicy::local_fs) validate_shot_media_upfront(shots, family);
}

ShotRunStats execute_shots(const RenderSpec& base, const RefBundle& base_refs, std::span<const ShotEntry> shots,
                           double default_fps, const fs::path& output_mp4, std::string_view metadata_json,
                           const engine::Family* family, const std::function<void(int)>& on_progress,
                           const std::function<ShotRenderOutput(const ShotRenderContext&)>& render_shot,
                           const fs::path& work_root, const ShotConcatFn& concat_fn) {
  if (shots.empty()) throw BadRequest("--shots: expected a non-empty JSON array of shots", "shots");
  const fs::path tmp_base = work_root.empty() ? fs::temp_directory_path() : work_root;
  const fs::path tmp_dir =
      tmp_base / ("tela-shots-" + std::to_string(os::process_id()) + "-" + std::to_string(random_seed()));
  fs::create_directories(tmp_dir);
  const ScopeGuard cleanup_tmp{[&] {
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
  }};

  const std::string ff_key = role_key(engine::OptionRole::first_frame, family);
  const std::string lf_key = role_key(engine::OptionRole::last_frame, family);
  const std::string base_ff = role_value(base.options, engine::OptionRole::first_frame, family);
  const std::string base_lf = role_value(base.options, engine::OptionRole::last_frame, family);
  const int base_default_frames = resolve_frames_for_fps(base, default_fps);
  const std::uint64_t base_seed = base.seed ? base.seed : random_seed();

  std::vector<double> weights;
  weights.reserve(shots.size());
  for (const ShotEntry& sh : shots) {
    const int ef = (sh.spec.frames > 0 || sh.spec.seconds) ? resolve_frames_for_fps(sh.spec, default_fps)
                                                           : base_default_frames;
    weights.push_back(ef > 0 ? double(ef) : 1.0);
  }
  const std::vector<engine::ProgressBand> bands = engine::compute_progress_bands(weights);
  int agg_last_pct = 0;
  auto emit_agg = [&](int pct) {
    if (!on_progress) return;
    const int clamped = std::clamp(pct, 1, 99);
    if (clamped > agg_last_pct) {
      agg_last_pct = clamped;
      on_progress(clamped);
    }
  };

  std::vector<fs::path> shot_mp4s;
  shot_mp4s.reserve(shots.size());
  fs::path prev_last_frame;
  ShotRunStats stats{};
  stats.width = base.width;
  stats.height = base.height;
  bool any_cache_hit = false;

  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    const ShotFrames sf = resolve_shot_frames(sh, base_ff, base_lf, ff_key, lf_key, i, shots.size());
    const std::string ff =
        sf.chains_prev ? (prev_last_frame.empty() ? "off" : parse::utf8_from_path(prev_last_frame)) : sf.first;
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : base_refs;

    const bool next_chains =
        (i + 1 < shots.size()) &&
        resolve_shot_frames(shots[i + 1], base_ff, base_lf, ff_key, lf_key, i + 1, shots.size()).chains_prev;

    const std::string label = "shot_" + std::to_string(i + 1) + "_" + std::to_string(shots.size());
    const fs::path shot_mp4 = tmp_dir / (label + ".mp4");
    const fs::path last_png = next_chains ? (tmp_dir / (label + "_last.png")) : fs::path{};

    RenderSpec shot_spec = base;
    shot_spec.prompt = sh.spec.prompt;
    shot_spec.prompt_neg = sh.spec.prompt_neg.empty() ? base.prompt_neg : sh.spec.prompt_neg;
    shot_spec.refs = sh.has_refs ? sh.spec.refs : base.refs;
    shot_spec.options =
        build_shot_options(base.options, sh.spec.options, ff_key, ff, lf_key, sf.last, prompt_refs_value(eff_refs));
    shot_spec.frames = (sh.spec.frames > 0 || sh.spec.seconds) ? resolve_frames_for_fps(sh.spec, default_fps)
                                                               : base_default_frames;
    shot_spec.seconds.reset();
    shot_spec.seed = sh.has_seed ? sh.spec.seed : (base_seed + static_cast<std::uint64_t>(i));
    shot_spec.cfg = sh.has_cfg ? sh.spec.cfg : base.cfg;
    shot_spec.out = parse::utf8_from_path(shot_mp4);
    shot_spec.last_frame_out = last_png.empty() ? std::string{} : parse::utf8_from_path(last_png);

    const engine::ProgressBand band = bands[i];
    const double lo_pct = band.start * 95.0;
    const double hi_pct = band.end * 95.0;
    std::function<void(int)> shot_progress;
    if (on_progress) {
      shot_progress = [&, lo_pct, hi_pct](int raw_pct) {
        const double frac = std::clamp(double(raw_pct) / 99.0, 0.0, 1.0);
        emit_agg(static_cast<int>(std::lround(lo_pct + frac * (hi_pct - lo_pct))));
      };
    }

    const ShotRenderContext ctx{i, shots.size(), std::move(shot_spec), eff_refs, shot_mp4, last_png,
                                std::move(shot_progress)};
    const ShotRenderOutput out = render_shot(ctx);
    emit_agg(static_cast<int>(std::lround(hi_pct)));

    if (out.width > 0) stats.width = out.width;
    if (out.height > 0) stats.height = out.height;
    stats.frames += out.frames;
    stats.encode_ms += out.encode_ms;
    stats.pack_ms += out.pack_ms;
    stats.restore_ms += out.restore_ms;
    stats.sample_ms += out.sample_ms;
    stats.decode_ms += out.decode_ms;
    stats.io_ms += out.io_ms;
    stats.audio_samples += out.audio_samples;
    if (out.audio_rate > 0) stats.audio_rate = out.audio_rate;
    any_cache_hit = any_cache_hit || out.cache_hit;

    shot_mp4s.push_back(shot_mp4);
    prev_last_frame = (out.wrote_last_frame && !last_png.empty()) ? last_png : fs::path{};
  }
  stats.cache_hit = any_cache_hit;

  if (concat_fn) {
    concat_fn(shot_mp4s, stats);
  } else {
    engine::concat_clips(shot_mp4s, output_mp4, metadata_json);
  }
  emit_agg(99);
  return stats;
}

}
