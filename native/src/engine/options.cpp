#include "engine/options.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tela::engine {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_path;
using parse::split;
using parse::split_pair;
using parse::toggle;
using parse::trim;
using parse::budget_bytes;

lora::SigmaGate parse_lora_sigma(std::string_view key, std::string_view value, std::string_view spec) {
  const std::size_t sep = spec.find("..");
  if (sep == std::string_view::npos || spec.find("..", sep + 2) != std::string_view::npos ||
      spec.find("...") != std::string_view::npos)
    fail(key, value, "sigma must be <lo>..<hi> in [0, 1]");
  const float lo = number<float>(key, value, trim(spec.substr(0, sep)));
  const float hi = number<float>(key, value, trim(spec.substr(sep + 2)));
  if (!std::isfinite(lo) || !std::isfinite(hi) || lo < 0.f || hi > 1.f || lo > hi)
    fail(key, value, "sigma must satisfy 0 <= lo <= hi <= 1");
  return {lo == 0.f ? 0.f : lo, hi == 0.f ? 0.f : hi};
}

lora::BlockMask parse_lora_blocks(std::string_view key, std::string_view value, std::string_view spec) {
  if (spec.empty()) fail(key, value, "blocks must not be empty (e.g. blocks=0..41 or blocks=0,5..12)");
  lora::BlockMask mask;
  for (const std::string_view raw_token : split(spec, ',')) {
    const std::string_view token = trim(raw_token);
    if (token.empty()) fail(key, value, "empty block index in blocks=");
    const std::size_t dots = token.find("..");
    int lo = 0, hi = 0;
    if (dots == std::string_view::npos) {
      lo = hi = number<int>(key, value, token);
    } else {
      if (token.find("..", dots + 2) != std::string_view::npos || token.find("...") != std::string_view::npos)
        fail(key, value, "invalid block range in blocks=");
      lo = number<int>(key, value, trim(token.substr(0, dots)));
      hi = number<int>(key, value, trim(token.substr(dots + 2)));
      if (lo > hi) fail(key, value, "blocks range must satisfy start <= end");
    }
    if (lo < 0 || hi >= lora::BlockMask::k_max_blocks)
      fail(key, value, "block index must be in [0, " + std::to_string(lora::BlockMask::k_max_blocks - 1) + "]");
    for (int block = lo; block <= hi; ++block) mask.set(block);
  }
  return mask;
}

void apply_lora(Options& opts, std::string_view key, std::string_view value, bool& has_loras) {
  const std::string low = ascii_lower(value);
  if (low == "none" || low == "off") {
    opts.loras.clear();
    opts.auto_preset_lora_count = 0;
    std::erase_if(opts.extra, [](const std::string& e) { return split_pair(e, true).key == "lora"; });
    has_loras = true;
    return;
  }
  const std::size_t base_start = parse::path_modifier_start(value);
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty())
    fail(key, value, "wanted file[:strength[:fold|branch|ref]][:sigma=<lo>..<hi>][:blocks=<spec>]");
  const std::string_view path_text = value.substr(0, base_start + tail[0].size());

  lora::File file{.path = parse::path_from_utf8(path_text)};
  std::string_view strength_token;
  bool seen_apply = false, seen_sigma = false, seen_blocks = false, is_ref = false;
  std::size_t token_idx = 1;
  if (token_idx < tail.size()) {
    const std::string_view first_token = trim(tail[token_idx]);
    const std::string first_lower = ascii_lower(first_token);
    if (first_token.empty()) {
      ++token_idx;
    } else if (first_token.find('=') == std::string_view::npos && first_lower != "fold" && first_lower != "branch" &&
               first_lower != "ref") {
      file.strength = number<float>(key, value, first_token);
      strength_token = first_token;
      ++token_idx;
    }
  }
  for (; token_idx < tail.size(); ++token_idx) {
    const std::string_view token = trim(tail[token_idx]);
    if (token.empty()) fail(key, value, "empty modifier after ':'");
    const std::size_t eq = token.find('=');
    if (eq == std::string_view::npos) {
      if (seen_apply) fail(key, value, "duplicate apply mode (fold|branch|ref)");
      const std::string token_lower = ascii_lower(token);
      if (token_lower == "ref") {
        is_ref = true;
      } else {
        file.apply = named(key, value, lora::apply_names, token_lower);
      }
      seen_apply = true;
      continue;
    }
    const std::string mod_key = ascii_lower(trim(token.substr(0, eq)));
    const std::string_view mod_val = trim(token.substr(eq + 1));
    if (mod_key == "sigma") {
      if (seen_sigma) fail(key, value, "duplicate 'sigma' modifier");
      file.sigma = parse_lora_sigma(key, value, mod_val);
      seen_sigma = true;
    } else if (mod_key == "blocks") {
      if (seen_blocks) fail(key, value, "duplicate 'blocks' modifier");
      file.blocks = parse_lora_blocks(key, value, mod_val);
      seen_blocks = true;
    } else {
      fail(key, value, "unknown modifier '" + mod_key + "' (wanted fold, branch, ref, sigma=<lo>..<hi>, blocks=<spec>)");
    }
  }
  if (is_ref) {
    if (seen_sigma || seen_blocks)
      fail(key, value, ":ref cannot be combined with :sigma= or :blocks=");
    const std::string_view norm_strength = strength_token.empty() ? std::string_view("1.0") : strength_token;
    opts.extra.push_back("lora=" + std::string(path_text) + ":" + std::string(norm_strength) + ":ref");
    return;
  }
  if (seen_sigma && file.apply == lora::Apply::fold)
    fail(key, value, "sigma gating requires :branch (cannot combine :sigma=<lo>..<hi> with :fold)");
  if (!has_loras) {
    opts.loras.clear();
    opts.auto_preset_lora_count = 0;
  }
  has_loras = true;
  opts.loras.push_back(std::move(file));
}

void apply_dial(Options& opts, std::string_view key, std::string_view value, bool& has_dials) {
  const dial::Spec spec = dial::parse_spec(value, key);
  if (!has_dials) opts.dials.clear();
  has_dials = true;
  if (spec.clear) opts.dials.clear();
  else opts.dials.push_back(spec);
}

void apply_spectral(Options& opts, std::string_view key, std::string_view value) {
  const std::string_view spec = trim(value);
  const std::size_t colon = spec.find(':');
  const std::string head = ascii_lower(spec.substr(0, colon));
  const std::string_view rest = colon == std::string_view::npos ? std::string_view{} : spec.substr(colon + 1);
  spectral::Config next;
  if (head == "on" || head == "speed") {
    next.shrink_refs = (head == "speed");
    const std::string expected = "wanted " + head + "[:<delta>[:<min_scale>]|:<schedule>]";
    if (colon != std::string_view::npos && trim(rest).empty()) fail(key, value, expected);
    if (rest.find('@') != std::string_view::npos) {
      next.mode = spectral::Mode::fixed;
      next.schedule_spec = std::string(trim(rest));
    } else {
      next.mode = spectral::Mode::online;
      const std::vector<std::string_view> parts =
          colon == std::string_view::npos ? std::vector<std::string_view>{} : split(rest, ':');
      if (parts.size() > 2) fail(key, value, expected);
      if (!parts.empty()) next.delta = number<float>(key, value, parts[0]);
      if (parts.size() > 1) next.min_scale = number<float>(key, value, parts[1]);
    }
  } else if (head != "off" || colon != std::string_view::npos) {
    fail(key, value,
         "wanted off, on[:<delta>[:<min_scale>]|:<schedule>], or speed[:<delta>[:<min_scale>]|:<schedule>]");
  }
  spectral::validate_config(next);
  opts.spectral = std::move(next);
}

void apply_quant(Options& opts, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() ||
      value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type>");
  const std::string part = ascii_lower(value.substr(0, eq));
  const std::string type = ascii_lower(value.substr(eq + 1));

  static constexpr std::pair<std::string_view, std::pair<linear::Format, linear::Path>> k_dit[] = {
      {"bf16", {linear::Format::bf16, linear::Path::base}},
      {"int8", {linear::Format::int8, linear::Path::base}},
      {"w4a4", {linear::Format::int4, linear::Path::base}},
      {"w4a8", {linear::Format::int4, linear::Path::w4a8}},
      {"nvfp4", {linear::Format::nvfp4, linear::Path::base}},
      {"nvfp4a8", {linear::Format::nvfp4, linear::Path::w4a8}},
  };
  static constexpr std::pair<std::string_view, attn::Path> k_attn[] = {
      {"fp4", attn::Path::mma_fp4}, {"fp8", attn::Path::mma_fp8}, {"int8", attn::Path::mma_int8},
  };
  static constexpr std::pair<std::string_view, attn::Path> k_attn_dense[] = {
      {"f16", attn::Path::mma_int8_f16}, {"fp4", attn::Path::mma_fp4},
      {"fp8", attn::Path::mma_fp8}, {"int8", attn::Path::mma_int8},
  };

  if (part == "dit") {
    const auto [fmt, path] = named("quant", value, k_dit, type);
    opts.overrides.weights = fmt, opts.overrides.linear = path;
  } else if (part == "attn") {
    opts.overrides.dense = opts.overrides.sparse = named("quant", value, k_attn, type);
  } else if (part == "attn-dense") {
    opts.overrides.dense = named("quant", value, k_attn_dense, type);
  } else if (part == "attn-sparse") {
    opts.overrides.sparse = named("quant", value, k_attn, type);
  } else if (part == "text") {
    opts.text_quant = type;
    opts.has_explicit_text_quant = (type != "auto");
  } else {
    opts.extra.push_back("quant=" + std::string(value));
  }
}

void apply_prompt_refs(Options& opts, std::string_view key, std::string_view value) {
  opts.prompt_refs = {};
  const std::string_view trimmed = trim(value);
  const std::string low = ascii_lower(trimmed);
  if (trimmed.empty() || low == "none" || low == "off") return;
  for (const std::string_view raw_tok : split(trimmed, ',')) {
    const std::string_view tok = trim(raw_tok);
    if (tok.size() < 2) fail(key, value, "wanted none or comma-separated s<index>/g<index> entries");
    const char tag = tok[0] == 'S' ? 's' : (tok[0] == 'G' ? 'g' : tok[0]);
    if (tag != 's' && tag != 'g') fail(key, value, "wanted s<index> or g<index> entries");
    const int idx = number<int>(key, value, tok.substr(1));
    if (idx < 0) fail(key, value, "indices must be 0 or more");
    std::vector<int>& dst = (tag == 's') ? opts.prompt_refs.sheets : opts.prompt_refs.guides;
    if (std::find(dst.begin(), dst.end(), idx) == dst.end()) dst.push_back(idx);
  }
  std::sort(opts.prompt_refs.sheets.begin(), opts.prompt_refs.sheets.end());
  std::sort(opts.prompt_refs.guides.begin(), opts.prompt_refs.guides.end());
}

void apply_pair(Options& opts, std::string_view pair, RepeatState& seen);

void apply_preset_lines(Options& opts, std::string_view value,
                        std::span<const std::pair<int, std::string>> lines, RepeatState& seen, bool is_auto,
                        bool skip_checkpoint) {
  const std::filesystem::path path = resolve_preset_path(value);
  const auto begin_kind = is_auto ? OptionEvent::Kind::auto_preset_begin : OptionEvent::Kind::preset_begin;
  const auto end_kind = is_auto ? OptionEvent::Kind::auto_preset_end : OptionEvent::Kind::preset_end;
  opts.history.push_back({begin_kind, parse::utf8_from_path(path)});
  for (const auto& [line, p] : lines) {
    if (skip_checkpoint && split_pair(p, true).key == "checkpoint") continue;
    try {
      apply_pair(opts, p, seen);
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
    }
  }
  opts.preset = path;
  opts.is_auto_preset = is_auto;
  opts.auto_preset_lora_count = is_auto ? opts.loras.size() : 0;
  opts.history.push_back({end_kind, {}});
}

void apply_preset(Options& opts, std::string_view value, RepeatState& seen, bool is_auto) {
  apply_preset_lines(opts, value, read_preset_lines(value), seen, is_auto, false);
}

void apply_pair(Options& opts, std::string_view pair, RepeatState& seen) {
  auto [norm, value, has_eq] = split_pair(pair);
  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") {
      opts = Options{};
      opts.has_reset = true;
      seen = {};
    } else {
      fail(norm, value, "on");
    }
    return;
  }
  if (norm == "preset") {
    apply_preset(opts, value, seen, false);
    return;
  }
  const bool handled = apply_option(opts, norm, value, seen);
  std::string raw = has_eq ? (norm + "=" + std::string(value)) : std::move(norm);
  opts.history.push_back({OptionEvent::Kind::pair, handled ? std::move(raw) : raw});
  if (!handled) opts.extra.push_back(std::move(raw));
}

std::vector<std::filesystem::path> preset_search_dirs(const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  std::vector<fs::path> dirs;
  const fs::path root = exe_dir.empty() ? os::executable_dir() : exe_dir;
  if (!root.empty()) {
    for (const char* rel : {"../presets", "presets", "../../presets", "../../native/presets"})
      dirs.push_back(root / rel);
  }
#ifdef TELA_ASSETS_DIR
  dirs.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "../presets");
#endif
  return dirs;
}

bool ascii_equals_ci(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto lower = [](unsigned char c) noexcept {
      return c >= 'A' && c <= 'Z' ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
    };
    if (lower(static_cast<unsigned char>(a[i])) != lower(static_cast<unsigned char>(b[i]))) return false;
  }
  return true;
}

bool same_checkpoint(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  if (a == b) return true;
  const auto split_name = [](const std::filesystem::path& p) {
    const std::string s = parse::utf8_from_path(p);
    const std::size_t sep = s.find_last_of("/\\");
    const std::string_view raw = sep == std::string::npos ? std::string_view{s} : std::string_view{s}.substr(sep + 1);
    return std::pair{ascii_lower(raw), sep != std::string::npos || parse::has_drive_prefix(s)};
  };
  const auto [name_a, has_dir_a] = split_name(a);
  const auto [name_b, has_dir_b] = split_name(b);
  if (name_a.empty() || name_a != name_b) return false;
  if (!has_dir_a || !has_dir_b) return true;
  std::error_code a_ec, b_ec;
  const std::filesystem::path ca = std::filesystem::weakly_canonical(a, a_ec);
  const std::filesystem::path cb = std::filesystem::weakly_canonical(b, b_ec);
  return !a_ec && !b_ec && ascii_lower(parse::utf8_from_path(ca)) == ascii_lower(parse::utf8_from_path(cb));
}

std::filesystem::path preset_checkpoint(std::span<const std::pair<int, std::string>> lines) {
  std::filesystem::path checkpoint;
  for (const auto& [line, p] : lines) {
    const auto [k, v, has_eq] = split_pair(p, true);
    if (k == "checkpoint" && has_eq) checkpoint = parse::path_from_utf8(v);
  }
  return checkpoint;
}

bool overrides_preset_stack(std::string_view key, std::string_view value) noexcept {
  if (key == "steps" || key == "knots" || key == "sampler" || key == "cfg" || key == "shift") return true;
  return key == "lora" && (ascii_equals_ci(value, "none") || ascii_equals_ci(value, "off"));
}

std::filesystem::path resolve_default_preset(const std::filesystem::path& default_preset) {
  if (default_preset.empty()) return find_default_preset(os::executable_dir());
  std::error_code ec;
  return std::filesystem::is_regular_file(default_preset, ec) ? std::filesystem::weakly_canonical(default_preset, ec)
                                                              : find_default_preset(default_preset);
}

}

std::filesystem::path resolve_preset_path(std::string_view value) {
  const std::filesystem::path resolved = find_preset(value, os::executable_dir());
  return resolved.empty() ? parse::path_from_utf8(value) : resolved;
}

std::vector<std::pair<int, std::string>> read_preset_lines(std::string_view value) {
  std::ifstream file{resolve_preset_path(value)};
  if (!file) fail("preset", value, "cannot read the file");
  std::vector<std::pair<int, std::string>> out;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    if (line == 1 && text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
    const std::string_view pair = trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    if (pair.substr(0, pair.find('=')) == "preset") {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": preset=" + std::string(value) +
                               ": a preset cannot name a preset");
    }
    out.emplace_back(line, std::string(pair));
  }
  return out;
}

bool apply_option(Options& opts, std::string_view norm, std::string_view value, RepeatState& seen) {
  if (norm == "checkpoint") { set_path(opts.checkpoint, norm, value); return true; }
  if (norm == "models") { set_path(opts.models, norm, value); opts.has_explicit_models = true; return true; }
  if (norm == "text-encoder") { set_path(opts.text_encoder, norm, value); opts.has_explicit_text_encoder = true; return true; }
  if (norm == "tokenizer") { set_path(opts.tokenizer, norm, value); return true; }
  if (norm == "act-scales") { set_path(opts.act_scales, norm, value); return true; }
  if (norm == "hessians") { set_path(opts.hessians, norm, value); return true; }
  if (norm == "capture-hessians") { set_path(opts.capture_hessians, norm, value); return true; }
  if (norm == "lora") { apply_lora(opts, norm, value, seen.has_loras); return true; }
  if (norm == "dial") { apply_dial(opts, norm, value, seen.has_dials); return true; }
  if (norm == "spectral") { apply_spectral(opts, norm, value); return true; }
  if (norm == "format") {
    static constexpr std::pair<std::string_view, linear::Format> k_formats[] = {
        {"int4", linear::Format::int4}, {"int8", linear::Format::int8}, {"nvfp4", linear::Format::nvfp4},
    };
    opts.quantize_format = named(norm, value, k_formats, ascii_lower(value));
    return true;
  }
  if (norm == "hadamard") {
    static constexpr std::pair<std::string_view, bool> k_hadamard[] = {
        {"", true}, {"16", true}, {"on", true}, {"1", true}, {"true", true},
        {"none", false}, {"off", false}, {"0", false}, {"false", false},
    };
    opts.is_nvfp4_hadamard = named(norm, value, k_hadamard, ascii_lower(value));
    return true;
  }
  if (norm == "device") {
    opts.device = number<int>(norm, value, value);
    if (opts.device < 0) fail(norm, value, "must be 0 or more");
    return true;
  }
  if (norm == "encode-cache") { opts.is_cache = toggle(norm, value, false); return true; }
  if (norm == "preload-codecs") {
    opts.is_preload_codecs = toggle(norm, value);
    opts.has_explicit_preload_codecs = true;
    return true;
  }
  if (norm == "strict-fastpath") {
    opts.is_strict_fastpath = toggle(norm, value);
    opts.has_explicit_strict_fastpath = true;
    return true;
  }
  if (norm == "one-shot" || norm == "oneshot") {
    opts.is_oneshot = toggle(norm, value);
    return true;
  }
  if (norm == "decode") {
    opts.is_decode = toggle(norm, value);
    return true;
  }
  if (norm == "vram-budget") {
    opts.vram_budget_bytes = budget_bytes(norm, value);
    opts.has_explicit_vram_budget = true;
    return true;
  }
  if (norm == "ram-budget") {
    opts.ram_budget_bytes = budget_bytes(norm, value);
    opts.has_explicit_ram_budget = true;
    return true;
  }
  if (norm == "spill-dir") {
    set_path(opts.spill_dir, norm, value);
    opts.has_explicit_spill_dir = true;
    return true;
  }
  if (norm == "gpu-limit") {
    opts.gpu_limit = parse::gpu_limit(norm, value);
    opts.has_explicit_gpu_limit = true;
    return true;
  }
  if (norm == "preview") {
    const PreviewSpec spec = parse_preview_spec(norm, value);
    opts.preview = spec.hud;
    opts.preview_vae = spec.vae;
    return true;
  }
  if (norm == "residency") { opts.overrides.residency = named(norm, value, gpu::residency_names); return true; }
  if (norm == "cfg") {
    const float cfg = number<float>(norm, value, value);
    if (cfg < 0.f) fail(norm, value, "must be 0 or more");
    opts.cfg_scale = cfg;
    opts.has_explicit_cfg = true;
    return true;
  }
  if (norm == "prompt-neg") { opts.prompt_neg = std::string(value); return true; }
  if (norm == "quant") { apply_quant(opts, value); return true; }
  if (norm == "sampler") {
    if (value.empty()) fail(norm, value, "is empty");
    opts.sampler_name = ascii_lower(value);
    opts.has_explicit_sampler = true;
    return true;
  }
  if (norm == "steps") {
    opts.steps = number<int>(norm, value, value);
    if (opts.steps < 1) fail(norm, value, "must be 1 or more");
    return true;
  }
  if (norm == "megapixels") {
    opts.megapixels = positive<double>(norm, value, value);
    opts.has_explicit_megapixels = true;
    return true;
  }
  if (norm == "cuda-graph") {
    opts.cuda_graph = plan::parse_cuda_graph(norm, value);
    return true;
  }
  if (norm == "upscaler") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") opts.upscaler.reset();
    else opts.upscaler = parse_upscaler_spec(norm, value);
    return true;
  }
  if (norm == "controlnet") {
    const std::string low = ascii_lower(value);
    opts.controlnet = (low == "off" || low == "none") ? ControlSpec{} : parse_control_spec(norm, value);
    return true;
  }
  if (norm == "control") {
    parse::set_opt_path(opts.control, norm, value);
    return true;
  }
  if (norm == "prompt-refs") {
    apply_prompt_refs(opts, norm, value);
    return true;
  }
  return false;
}

std::span<const OptionDef> option_defs() noexcept {
  static constexpr OptionDef k_defs[] = {
      {"reset", OptionKind::flag, HttpMode::deny},
      {"preset", OptionKind::host_path, HttpMode::deny},
      {"checkpoint", OptionKind::model_asset, HttpMode::bare_model_id, OptionRole::none, "diffusion_models"},
      {"models", OptionKind::host_path, HttpMode::deny},
      {"text-encoder", OptionKind::model_asset, HttpMode::deny, OptionRole::none, "text_encoders"},
      {"tokenizer", OptionKind::model_asset, HttpMode::deny, OptionRole::none, "text_encoders"},
      {"act-scales", OptionKind::host_path, HttpMode::deny},
      {"hessians", OptionKind::host_path, HttpMode::deny},
      {"capture-hessians", OptionKind::host_path, HttpMode::deny},
      {"lora", OptionKind::model_asset, HttpMode::bare_model_id, OptionRole::none, "loras", true},
      {"dial", OptionKind::model_asset, HttpMode::bare_model_id, OptionRole::none, "dials", true, false, true},
      {"spectral", OptionKind::flag, HttpMode::allow},
      {"format", OptionKind::text, HttpMode::deny},
      {"hadamard", OptionKind::flag, HttpMode::deny},
      {"device", OptionKind::integer, HttpMode::deny},
      {"encode-cache", OptionKind::flag, HttpMode::deny},
      {"preload-codecs", OptionKind::flag, HttpMode::deny},
      {"strict-fastpath", OptionKind::flag, HttpMode::deny},
      {"one-shot", OptionKind::flag, HttpMode::deny},
      {"oneshot", OptionKind::flag, HttpMode::deny},
      {"decode", OptionKind::flag, HttpMode::deny},
      {"vram-budget", OptionKind::text, HttpMode::deny},
      {"ram-budget", OptionKind::text, HttpMode::deny},
      {"spill-dir", OptionKind::host_path, HttpMode::deny},
      {"gpu-limit", OptionKind::integer, HttpMode::deny},
      {"preview", OptionKind::text, HttpMode::deny},
      {"residency", OptionKind::text, HttpMode::deny},
      {"cfg", OptionKind::number, HttpMode::allow},
      {"prompt-neg", OptionKind::text, HttpMode::allow},
      {"quant", OptionKind::text, HttpMode::deny, OptionRole::none, nullptr, true},
      {"sampler", OptionKind::text, HttpMode::allow},
      {"steps", OptionKind::integer, HttpMode::allow},
      {"megapixels", OptionKind::number, HttpMode::allow},
      {"cuda-graph", OptionKind::text, HttpMode::deny},
      {"upscaler", OptionKind::model_asset, HttpMode::bare_model_id, OptionRole::none, "diffusion_models", false,
       false, true},
      {"controlnet", OptionKind::model_asset, HttpMode::bare_model_id, OptionRole::none, "model_patches", false,
       false, true},
      {"control", OptionKind::media_input, HttpMode::upload_only},
      {"prompt-refs", OptionKind::text, HttpMode::deny},
  };
  return k_defs;
}

const OptionDef* find_option(std::string_view normalized_key, const Family* family) noexcept {
  for (const OptionDef& def : option_defs())
    if (def.key == normalized_key) return &def;
  if (family && family->options) {
    for (const OptionDef& def : family->options())
      if (def.key == normalized_key) return &def;
  }
  return nullptr;
}

const OptionDef* find_option_by_role(OptionRole role, const Family* family) noexcept {
  if (role == OptionRole::none) return nullptr;
  for (const OptionDef& def : option_defs())
    if (def.role == role) return &def;
  if (family && family->options) {
    for (const OptionDef& def : family->options())
      if (def.role == role) return &def;
  }
  return nullptr;
}

bool is_engine_option_key(std::string_view normalized_key) noexcept {
  return find_option(normalized_key, nullptr) != nullptr;
}

std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  std::error_code ec;
  const fs::path literal = parse::path_from_utf8(name);
  if (fs::is_regular_file(literal, ec)) return fs::weakly_canonical(literal, ec);
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) return {};
  const std::string file = name.ends_with(".txt") ? std::string(name) : std::string(name) + ".txt";
  return find_data_file(file, exe_dir);
}

std::filesystem::path find_data_file(std::string_view name, const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) return {};
  if (parse::has_drive_prefix(name)) return {};
  const fs::path file = parse::path_from_utf8(name);
  if (file.is_absolute() || file.has_root_name() || file.has_root_directory()) return {};
  std::error_code ec;
  for (const fs::path& dir : preset_search_dirs(exe_dir)) {
    const fs::path p = dir / file;
    if (fs::is_regular_file(p, ec)) return fs::weakly_canonical(p, ec);
  }
  return {};
}

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir) {
  return find_preset("default.txt", exe_dir);
}

std::vector<std::string> list_presets(const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  std::set<std::string> seen;
  for (const fs::path& dir : preset_search_dirs(exe_dir)) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) continue;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (!fs::is_regular_file(entry.path(), f_ec) || f_ec) continue;
      if (ascii_lower(entry.path().extension().string()) != ".txt") continue;
      seen.insert(parse::utf8_from_path(entry.path().filename()));
    }
  }
  return {seen.begin(), seen.end()};
}

std::string preset_label(const Options& opts) {
  if (opts.preset.empty()) return {};
  const std::filesystem::path name = opts.preset.filename();
  const std::string label = parse::utf8_from_path(name.empty() ? opts.preset : name);
  return opts.is_auto_preset ? (label + " (auto)") : label;
}

void apply_env_defaults(Options& opts) {
  if (!opts.has_explicit_models) opts.models = parse::resolve_models_dir();
  if (!opts.has_explicit_vram_budget) opts.vram_budget_bytes = parse::default_vram_budget_bytes();
  if (!opts.has_explicit_ram_budget) opts.ram_budget_bytes = parse::default_ram_budget_bytes();
  if (!opts.has_explicit_spill_dir) opts.spill_dir = parse::default_spill_dir();
  if (!opts.has_explicit_gpu_limit) opts.gpu_limit = parse::default_gpu_limit();
  if (!opts.has_explicit_preload_codecs) opts.is_preload_codecs = parse::default_preload_codecs();
  if (!opts.has_explicit_strict_fastpath) opts.is_strict_fastpath = parse::default_strict_fastpath();
}

void apply_pairs(Options& opts, std::span<const std::string_view> pairs, RepeatState& seen) {
  for (const std::string_view pair : pairs) apply_pair(opts, pair, seen);
}

void dedupe_loras(std::vector<lora::File>& loras, std::size_t& auto_preset_lora_count, bool emit_warnings) {
  const std::size_t preset_n = std::min(auto_preset_lora_count, loras.size());
  auto same_file = [](const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec;
    if (std::filesystem::equivalent(a, b, ec) && !ec) return true;
    return a.lexically_normal() == b.lexically_normal();
  };

  std::vector<std::uint8_t> keep(loras.size(), 1);
  std::vector<std::uint8_t> warn_dup(loras.size(), 0);
  for (std::size_t i = 0; i < loras.size(); ++i) {
    for (std::size_t j = i + 1; j < loras.size(); ++j) {
      if (!same_file(loras[i].path, loras[j].path)) continue;
      const bool user_overrides_preset = (i < preset_n && j >= preset_n);
      if (!user_overrides_preset && (loras[i].sigma != loras[j].sigma || loras[i].blocks != loras[j].blocks))
        continue;
      keep[i] = 0;
      if (i >= preset_n) warn_dup[j] = 1;
      break;
    }
  }

  std::size_t write = 0;
  std::size_t kept_preset = 0;
  for (std::size_t i = 0; i < loras.size(); ++i) {
    if (!keep[i]) continue;
    if (emit_warnings && warn_dup[i]) {
      const std::filesystem::path fn = loras[i].path.filename();
      const std::string name = parse::utf8_from_path(fn.empty() ? loras[i].path : fn);
      tela::warn("", std::format("duplicate LoRA '{}' skipped (already loaded); to increase strength use "
                                 "--lora {}:<strength>, e.g. :2.0",
                                 name, name));
    }
    if (i < preset_n) ++kept_preset;
    if (write != i) loras[write] = std::move(loras[i]);
    ++write;
  }
  loras.resize(write);
  auto_preset_lora_count = kept_preset;
}

void resolve_loras(Options& opts, std::span<const parse::ModelRoot> roots, bool emit_warnings, bool emit_log) {
  for (lora::File& file : opts.loras)
    file.path = parse::resolve_model(file.path, "loras", roots, "lora", true, emit_log);
  dedupe_loras(opts.loras, opts.auto_preset_lora_count, emit_warnings);
}

Options parse(std::span<const std::string_view> pairs, Options base) {
  if (!pairs.empty() && !base.history.empty()) base.history.push_back({OptionEvent::Kind::call_break, {}});
  RepeatState seen;
  apply_pairs(base, pairs, seen);
  dedupe_loras(base.loras, base.auto_preset_lora_count, false);
  return base;
}

Options parse_with_auto_preset(std::span<const std::string_view> pairs, Options base, bool allow_auto_preset,
                               const std::filesystem::path& default_preset) {
  std::size_t scan_from = 0;
  bool has_reset = false;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (parse::split_pair(pairs[i], true).key == "reset") {
      has_reset = true;
      scan_from = i + 1;
    }
  }
  const bool has_existing_session = !has_reset && (!base.preset.empty() || !base.checkpoint.empty());
  bool has_preset = false;
  bool has_explicit_checkpoint = false;
  bool overrides_stack = false;
  std::filesystem::path explicit_checkpoint = has_reset ? std::filesystem::path{} : base.checkpoint;
  bool has_active_upscaler = (!has_reset && base.upscaler.has_value());
  for (std::size_t i = scan_from; i < pairs.size(); ++i) {
    const auto [k, v, has_eq] = parse::split_pair(pairs[i], true);
    if (k == "preset") has_preset = true;
    if (k == "checkpoint") {
      has_explicit_checkpoint = true;
      explicit_checkpoint = parse::path_from_utf8(v);
    }
    if (overrides_preset_stack(k, v)) overrides_stack = true;
    if (k == "upscaler" && has_eq) {
      const std::string low = parse::ascii_lower(v);
      has_active_upscaler = (low != "off" && low != "none" && !low.empty());
    }
  }
  const bool has_any_checkpoint = has_explicit_checkpoint || (!has_reset && !base.checkpoint.empty());
  std::filesystem::path auto_preset;
  std::vector<std::pair<int, std::string>> auto_preset_lines;
  bool skip_preset_checkpoint = false;
  if (allow_auto_preset && !has_preset && !has_existing_session && !has_active_upscaler) {
    const std::filesystem::path preset_file = resolve_default_preset(default_preset);
    std::error_code ec;
    const bool preset_exists = !preset_file.empty() && std::filesystem::is_regular_file(preset_file, ec);
    if (!has_any_checkpoint) {
      if (preset_exists) auto_preset = preset_file;
    } else if (preset_exists && has_explicit_checkpoint && !overrides_stack) {
      try {
        auto_preset_lines = read_preset_lines(parse::utf8_from_path(preset_file));
      } catch (const std::exception&) {
      }
      if (same_checkpoint(explicit_checkpoint, preset_checkpoint(auto_preset_lines))) {
        // Skip the preset checkpoint line so its schedule layout survives an explicit matching path.
        auto_preset = preset_file;
        skip_preset_checkpoint = true;
      }
    }
  }

  Options parsed = std::move(base);
  if ((!pairs.empty() || !auto_preset.empty()) && !parsed.history.empty())
    parsed.history.push_back({OptionEvent::Kind::call_break, {}});
  RepeatState seen;
  apply_pairs(parsed, pairs.subspan(0, scan_from), seen);
  if (!auto_preset.empty()) {
    if (skip_preset_checkpoint)
      apply_preset_lines(parsed, parse::utf8_from_path(auto_preset), auto_preset_lines, seen, true, true);
    else
      apply_preset(parsed, parse::utf8_from_path(auto_preset), seen, true);
  }
  apply_pairs(parsed, pairs.subspan(scan_from), seen);
  dedupe_loras(parsed.loras, parsed.auto_preset_lora_count, false);
  apply_env_defaults(parsed);
  return parsed;
}

PreviewSpec parse_preview_spec(std::string_view key, std::string_view value) {
  if (value.empty()) return {PreviewMode::on, {PreviewVaeMode::auto_, {}, 0.f}};

  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(value);
  if (tokens.empty() || tokens[0].empty() || tokens.size() > 2)
    fail(key, value, "wanted <auto|on|off|linear|vae|path>[:fps=<N>]");

  float parsed_fps = 0.f;
  const bool has_fps = tokens.size() == 2;
  if (has_fps) {
    const std::string_view mod = tokens[1];
    const std::string mod_low = ascii_lower(mod);
    if (!mod_low.starts_with("fps="))
      fail(key, value, "unknown modifier '" + std::string(mod) + "' (expected :fps=<N> or :fps=full)");
    const std::string_view fps_sv = mod.substr(4);
    const std::string fps_low = ascii_lower(fps_sv);
    if (fps_low.empty()) fail(key, value, ":fps value is empty (expected (0, 24] or full)");
    if (fps_low == "full" || fps_low == "auto") {
      parsed_fps = 0.f;
    } else {
      const float fps = positive<float>(key, value, fps_sv);
      if (fps > 24.f) fail(key, value, ":fps must be in (0, 24]");
      parsed_fps = fps;
    }
  }

  const std::string_view base = tokens[0];
  const std::string low = ascii_lower(base);
  if (low == "auto") return {PreviewMode::auto_, {PreviewVaeMode::auto_, {}, parsed_fps}};
  if (low == "on" || low == "1" || low == "true") return {PreviewMode::on, {PreviewVaeMode::auto_, {}, parsed_fps}};
  if (low == "off" || low == "0" || low == "false" || low == "none") {
    if (has_fps) fail(key, value, ":fps is not valid with preview=" + low);
    return {PreviewMode::off, {PreviewVaeMode::off, {}, 0.f}};
  }
  if (low == "linear") {
    if (has_fps) fail(key, value, ":fps is not valid with preview=linear");
    return {PreviewMode::on, {PreviewVaeMode::off, {}, 0.f}};
  }
  if (low == "vae") return {PreviewMode::on, {PreviewVaeMode::required, {}, parsed_fps}};

  const bool is_url = fetch::is_url(base);
  const bool looks_like_path = is_url || low.ends_with(".safetensors") ||
                               base.find('/') != std::string_view::npos || base.find('\\') != std::string_view::npos ||
                               parse::has_drive_prefix(base);
  if (!looks_like_path)
    fail(key, value, "must be auto, on, off, linear, vae, or a .safetensors path/URL (optional :fps=<N>)");
  if (is_url) {
    try {
      (void)fetch::parse_url(base);
    } catch (const std::exception& err) {
      fail(key, value, err.what());
    }
  }
  return {PreviewMode::on, {PreviewVaeMode::explicit_path, parse::path_from_utf8(base), parsed_fps}};
}

UpscalerSpec parse_upscaler_spec(std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted <name|path|off>[:x<scale>][:vae=<path>][:<k>=<v>...]");

  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(value);
  if (tokens.empty() || tokens[0].empty()) fail(key, value, "missing upscaler checkpoint before ':'");

  UpscalerSpec spec;
  spec.checkpoint = parse::path_from_utf8(tokens[0]);

  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string_view tok = tokens[i];
    if (tok.empty()) fail(key, value, "empty modifier after ':'");
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos) {
      if ((tok[0] == 'x' || tok[0] == 'X') && tok.size() > 1) {
        if (spec.scale) fail(key, value, "duplicate scale modifier");
        spec.scale = positive<float>(key, value, tok.substr(1));
        continue;
      }
      fail(key, value, "unknown modifier '" + std::string(tok) + "' (expected :x<scale> or :<key>=<value>)");
    }
    if (eq == 0 || eq + 1 == tok.size())
      fail(key, value, "modifier '" + std::string(tok) + "' must have non-empty key and value");
    std::string mk = ascii_lower(tok.substr(0, eq));
    std::replace(mk.begin(), mk.end(), '_', '-');
    const std::string_view mv = tok.substr(eq + 1);
    if (mk == "vae") {
      if (!spec.vae.empty()) fail(key, value, "duplicate vae modifier");
      spec.vae = parse::path_from_utf8(mv);
    } else {
      for (const auto& [ek, _] : spec.params)
        if (ek == mk) fail(key, value, "duplicate '" + mk + "' modifier");
      spec.params.emplace_back(std::move(mk), std::string(mv));
    }
  }
  return spec;
}

ControlSpec parse_control_spec(std::string_view key, std::string_view value) {
  const std::size_t base_begin = parse::path_modifier_start(value, true);
  const std::vector<std::string_view> tail = split(value.substr(base_begin), ':');
  if (tail.empty() || tail[0].empty() || tail.size() > 4) fail(key, value, "wanted file[:strength[:start[:end]]]");
  ControlSpec spec{.path = parse::path_from_utf8(value.substr(0, base_begin + tail[0].size()))};
  float* fields[3] = {&spec.schedule.strength, &spec.schedule.start, &spec.schedule.end};
  for (std::size_t i = 1; i < tail.size(); ++i)
    if (!tail[i].empty()) *fields[i - 1] = number<float>(key, value, tail[i]);
  validate_control_schedule(spec.schedule);
  return spec;
}

void validate_control(const Options& opts, const ModelSpec& spec, bool require_media) {
  const bool has_net = !opts.controlnet.empty();
  const bool has_media = !opts.control.empty();
  if (!has_net && !has_media) return;
  if (!spec.supports_controlnet) {
    const std::string family = (spec.family && *spec.family) ? std::string(spec.family) : std::string("this model");
    throw ValidationError("controlnet: " + family + " does not support --controlnet / --control",
                          has_net ? "controlnet" : "control");
  }
  if (!has_net) throw ValidationError("controlnet: --control needs --controlnet <file>", "controlnet");
  validate_control_schedule(opts.controlnet.schedule);
  if (require_media && !has_media)
    throw ValidationError("controlnet: --controlnet needs --control <image|video>", "control");
}

void validate_dials(const Options& opts, const ModelSpec& spec) {
  if (opts.dials.empty() || spec.supports_dials) return;
  const std::string family = (spec.family && *spec.family) ? std::string(spec.family) : std::string("this model");
  throw ValidationError("dial: " + family + " does not support --dial", "dial");
}

void validate_prompt_refs(const Options& opts, const ModelSpec& spec) {
  if (opts.prompt_refs.empty() || spec.supports_prompt_refs) return;
  const std::string family = (spec.family && *spec.family) ? std::string(spec.family) : std::string("this model");
  throw ValidationError("refs: " + family + " does not support :prompt references", "refs");
}

void validate_spectral_trace(const Options& opts, const ModelSpec& spec) {
  if (!opts.spectral.active() || spec.supports_spectral_trace) return;
  const std::string family = (spec.family && *spec.family) ? std::string(spec.family) : std::string("this model");
  throw ValidationError("spectral: " + family + " does not support --spectral", "spectral");
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& opts) {
  return gpu::pick(facts, opts.overrides);
}

}
