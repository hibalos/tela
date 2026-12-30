#include "cli.h"
#include "core/fetch.h"
#include "core/parse.h"
#include "engine/options.h"
#include "spec/render_spec.h"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::decode {
namespace {

constexpr const char* k_decode_usage =
    "usage: tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N|auto>] ...] -o <out.mp4|out.png|out.safetensors>\n"
    "                   [--overlap <auto|N>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p]\n"
    "                   [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>]\n"
    "                   [--models <dir>] [--device <n>] [--vram-budget <spec>] [--ram-budget <spec>] [--spill-dir <dir>]\n"
    "                   [--video-vae-decode <path>] [--image-vae auto|off|<path>] [--audio-vae <path>]\n"
    "                   [--quant vae-video-dec=int8|int8:bf16|int4|fp16] [--offline [on|off]]\n";

int parse_overlap_value(std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(parse::trim(value));
  if (low == "auto") return -1;
  int frames = 0;
  if (!read_integer(low, frames) || frames <= 0)
    throw std::runtime_error("decode: " + std::string(key) + " must be 'auto' or a positive integer (5 + 17k), got '" +
                             std::string(value) + "'");
  return frames;
}

engine::DecodeLatentInput parse_input_spec(std::string_view raw, std::size_t index, bool& has_explicit_overlap) {
  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty())
    throw std::runtime_error("decode: empty latent input path");
  engine::DecodeLatentInput in;
  in.path = parse::path_from_utf8(tokens[0]);
  has_explicit_overlap = false;
  for (std::size_t ti = 1; ti < tokens.size(); ++ti) {
    const std::string_view tok = tokens[ti];
    if (tok.empty()) throw std::runtime_error("decode: empty modifier after ':' in '" + std::string(raw) + "'");
    const std::string low_tok = parse::ascii_lower(tok);
    if (low_tok.starts_with("overlap=")) {
      if (index == 0)
        throw std::runtime_error("decode: :overlap= is not allowed on the first input segment ('" + std::string(raw) + "')");
      if (has_explicit_overlap)
        throw std::runtime_error("decode: duplicate :overlap= modifier in '" + std::string(raw) + "'");
      has_explicit_overlap = true;
      in.overlap_frames = parse_overlap_value(":overlap", tok.substr(8));
    } else {
      throw std::runtime_error("decode: unknown input modifier ':" + std::string(tok) + "' in '" + std::string(raw) +
                               "' (expected :overlap=<N|auto>)");
    }
  }
  return in;
}

bool is_allowed_decode_option(std::string_view norm) noexcept {
  if (norm == "models" || norm == "device" || norm == "vram-budget" || norm == "ram-budget" ||
      norm == "spill-dir" || norm == "quant")
    return true;
  const engine::OptionDef* def = find_known_option(norm);
  return def && def->kind == engine::OptionKind::model_asset && def->model_subdir &&
         std::string_view(def->model_subdir) == "vae";
}

bool is_toggle_word(std::string_view sv) noexcept {
  const std::string low = parse::ascii_lower(sv);
  return low == "on" || low == "off" || low == "1" || low == "0" || low == "true" || low == "false";
}

}

ParsedArgs parse_args(const std::vector<std::string>& args) {
  ParsedArgs out;
  engine::DecodeBuild& req = out.build;
  VideoEncodeFlags video_flags{};
  int default_overlap = -1;
  std::vector<bool> explicit_overlap;

  FlagCursor cur{args, 0, true};
  while (!cur.done()) {
    const std::string_view peek = args[cur.i];
    if (!peek.starts_with("--") && peek != "-o") {
      if (peek.starts_with("-") && peek.size() > 1)
        throw std::runtime_error("decode: unknown flag '" + std::string(peek) + "'");
      ++cur.i;
      bool has_exp = false;
      req.inputs.push_back(parse_input_spec(peek, req.inputs.size(), has_exp));
      explicit_overlap.push_back(has_exp);
      continue;
    }
    auto [raw_key, eq] = cur.next();
    std::string key = parse::ascii_lower(raw_key);
    std::replace(key.begin(), key.end(), '_', '-');

    if (key == "output" || key == "out") {
      req.output = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "overlap") {
      default_overlap = parse_overlap_value("--overlap", cur.need(key, eq));
    } else if (parse_video_encode_flag(key, eq, cur, req.video_encode, video_flags)) {
      continue;
    } else if (key == "offline") {
      if (eq) out.offline = parse::toggle(key, *eq);
      else if (cur.peek() && is_toggle_word(args[cur.i])) out.offline = parse::toggle(key, args[cur.i++]);
      else out.offline = true;
    } else if (is_allowed_decode_option(key)) {
      req.options.push_back(key + "=" + cur.need(key, eq));
    } else {
      throw std::runtime_error("decode: unknown option '--" + key + "'");
    }
  }

  if (req.inputs.empty()) throw std::runtime_error("decode: at least one latent .safetensors input is required");
  if (req.output.empty()) throw std::runtime_error("decode: -o <output> is required");

  for (std::size_t idx = 1; idx < req.inputs.size(); ++idx) {
    if (!explicit_overlap[idx] && default_overlap >= 0) req.inputs[idx].overlap_frames = default_overlap;
  }

  resolve_video_encode(req.video_encode, video_flags);
  return out;
}

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_decode_usage, stdout);
      return 0;
    }
  }
  const ParsedArgs parsed = parse_args(args);
  if (parsed.offline) fetch::set_offline(*parsed.offline);
  const engine::DecodeSummary s = engine::decode_latents(parsed.build);
  std::string ov_text;
  if (!s.overlap_frames.empty()) {
    ov_text = ", overlaps=[";
    for (std::size_t i = 0; i < s.overlap_frames.size(); ++i) {
      if (i > 0) ov_text += ",";
      ov_text += std::to_string(s.overlap_frames[i]);
    }
    ov_text += "]";
  }
  if (s.latent_only) {
    std::printf("saved %s (latent, %dx%d, %df, %d segment%s%s, audio=%s, %.1f ms)\n",
                parse::utf8_from_path(s.path).c_str(), s.width, s.height, s.frames, s.segments,
                s.segments == 1 ? "" : "s", ov_text.c_str(), s.has_audio ? "yes" : "no", s.elapsed_ms);
  } else {
    std::printf("saved %s (%dx%d, %df, %d segment%s%s, audio=%s, decode %.1f ms, total %.1f ms)\n",
                parse::utf8_from_path(s.path).c_str(), s.width, s.height, s.frames, s.segments,
                s.segments == 1 ? "" : "s", ov_text.c_str(), s.has_audio ? "yes" : "no", s.decode_ms, s.elapsed_ms);
  }
  return 0;
}

}
