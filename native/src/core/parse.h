#pragma once

#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::parse {

struct ValidationError : std::runtime_error {
  std::string param;
  ValidationError(const std::string& message, std::string param_in = {})
      : std::runtime_error(message), param(std::move(param_in)) {}
};

[[noreturn]] inline void fail(std::string_view key, std::string_view value, const std::string& why) {
  throw ValidationError(std::string(key) + "=" + std::string(value) + ": " + why, std::string(key));
}

template <class T>
T number(std::string_view key, std::string_view value, std::string_view text) {
  T parsed{};
  const char* end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, parsed);
  if (error != std::errc{} || stop != end)
    fail(key, value, "'" + std::string(text) + "' is not " + (std::is_integral_v<T> ? "a whole number" : "a number"));
  if constexpr (std::is_floating_point_v<T>)
    if (!std::isfinite(parsed)) fail(key, value, "'" + std::string(text) + "' is not finite");
  return parsed;
}

template <class T, std::size_t N>
T named(std::string_view key, std::string_view value, const std::pair<std::string_view, T> (&names)[N],
        std::optional<std::string_view> text = std::nullopt) {
  std::string wanted = "must be one of";
  for (const auto& [name, choice] : names) {
    if (text.value_or(value) == name) return choice;
    wanted += " " + std::string(name);
  }
  fail(key, value, wanted);
}

template <class T, std::size_t N>
std::string_view name_of(const std::pair<std::string_view, T> (&names)[N], T choice) {
  for (const auto& [name, known] : names)
    if (known == choice) return name;
  return "?";
}

inline std::string ascii_lower(std::string_view text) {
  std::string out(text);
  for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

inline std::string_view trim(std::string_view text) noexcept {
  constexpr std::string_view k_blanks = " \t\r\n";
  const std::size_t first = text.find_first_not_of(k_blanks);
  return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(k_blanks) - first + 1);
}

inline std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> pieces;
  for (std::size_t from = 0;;) {
    const std::size_t at = text.find(separator, from);
    pieces.push_back(text.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) return pieces;
    from = at + 1;
  }
}

inline std::vector<std::string_view> split_colon_modifiers(std::string_view value) {
  std::vector<std::string_view> tokens;
  std::size_t start = 0;
  for (std::size_t i = 0; i < value.size(); ++i) {
    if (value[i] != ':') continue;
    const bool drive_at_start = (i == 1 && std::isalpha(static_cast<unsigned char>(value[0])) != 0);
    const bool drive_after_eq =
        (i >= 2 && value[i - 2] == '=' && std::isalpha(static_cast<unsigned char>(value[i - 1])) != 0);
    const bool url_scheme = (i + 2 < value.size() && value[i + 1] == '/' && value[i + 2] == '/');
    if (drive_at_start || drive_after_eq || url_scheme) continue;
    tokens.push_back(value.substr(start, i - start));
    start = i + 1;
  }
  tokens.push_back(value.substr(start));
  return tokens;
}

inline bool toggle(std::string_view key, std::string_view value, bool allow_true_false = true) {
  if (value.empty() || value == "on" || value == "1" || (allow_true_false && value == "true")) return true;
  if (value == "off" || value == "0" || (allow_true_false && value == "false")) return false;
  fail(key, value, "on or off");
}

struct TimeWindowMs {
  int start_ms = -1;
  int end_ms = -1;

  bool operator==(const TimeWindowMs&) const noexcept = default;
};

inline bool try_parse_time_ms(std::string_view token, int& out_ms) noexcept {
  if (token.size() < 2) return false;
  const char last = token.back();
  if (last != 's' && last != 'S') return false;
  const bool is_ms = token.size() >= 3 && (token[token.size() - 2] == 'm' || token[token.size() - 2] == 'M');
  if (is_ms) {
    const std::string_view digits = token.substr(0, token.size() - 2);
    if (digits.empty() ||
        !std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
      return false;
    int ms = 0;
    const auto [stop, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), ms);
    if (ec != std::errc{} || stop != digits.data() + digits.size() || ms < 0) return false;
    out_ms = ms;
    return true;
  }
  const std::string_view num = token.substr(0, token.size() - 1);
  const unsigned char c0 = static_cast<unsigned char>(num.front());
  if (!std::isdigit(c0) && c0 != '.') return false;
  if (!std::all_of(num.begin(), num.end(), [](unsigned char c) { return std::isdigit(c) != 0 || c == '.'; }))
    return false;
  double sec = 0.0;
  const auto [stop, ec] = std::from_chars(num.data(), num.data() + num.size(), sec);
  if (ec != std::errc{} || stop != num.data() + num.size() || !std::isfinite(sec) || sec < 0.0) return false;
  const double ms_d = std::round(sec * 1000.0);
  if (!std::isfinite(ms_d) || ms_d < 0.0 || ms_d > double(std::numeric_limits<int>::max())) return false;
  out_ms = int(ms_d);
  return true;
}

inline bool looks_like_time_window(std::string_view text) noexcept {
  if (text.empty() || text.find('-') == std::string_view::npos) return false;
  bool has_digit = false;
  for (unsigned char c : text) {
    if (std::isdigit(c) != 0) {
      has_digit = true;
      continue;
    }
    if (c == '.' || c == '-' || c == '+' || c == 's' || c == 'S' || c == 'm' || c == 'M') continue;
    return false;
  }
  return has_digit;
}

inline bool try_time_window_ms(std::string_view range, TimeWindowMs& out) noexcept {
  const std::size_t dash = range.find('-');
  if (dash == std::string_view::npos || range.find('-', dash + 1) != std::string_view::npos) return false;
  int start_ms = -1, end_ms = -1;
  if (!try_parse_time_ms(range.substr(0, dash), start_ms) || !try_parse_time_ms(range.substr(dash + 1), end_ms))
    return false;
  if (start_ms < 0 || end_ms <= start_ms) return false;
  out = {start_ms, end_ms};
  return true;
}

inline TimeWindowMs time_window_ms(std::string_view key, std::string_view value, std::string_view range) {
  const std::vector<std::string_view> parts = split(range, '-');
  if (parts.size() != 2 || parts[0].empty() || parts[1].empty())
    fail(key, value, "wanted START-END with explicit 's' or 'ms' units (e.g. 0.4s-2.8s or 400ms-2800ms)");
  int start_ms = -1, end_ms = -1;
  if (!try_parse_time_ms(parts[0], start_ms) || !try_parse_time_ms(parts[1], end_ms))
    fail(key, value, "wanted START-END with explicit 's' or 'ms' units (e.g. 0.4s-2.8s or 400ms-2800ms)");
  if (end_ms <= start_ms) fail(key, value, "wanted 0 <= START < END");
  return {start_ms, end_ms};
}

template <class T = float>
inline T positive(std::string_view key, std::string_view value, std::string_view text) {
  const T parsed = number<T>(key, value, text);
  if (parsed <= T(0)) fail(key, value, "must be positive");
  return parsed;
}

inline std::size_t utf8_char_len(std::string_view s, std::size_t i) noexcept {
  const auto b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80u) return 1;
  const std::size_t len = (b0 >= 0xC2u && b0 <= 0xDFu) ? 2 : (b0 >= 0xE0u && b0 <= 0xEFu) ? 3
                                                           : (b0 >= 0xF0u && b0 <= 0xF4u) ? 4 : 0;
  if (len == 0 || i + len > s.size()) return 0;
  for (std::size_t k = 1; k < len; ++k) {
    if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return 0;
  }
  const auto b1 = static_cast<unsigned char>(s[i + 1]);
  if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u) ||
      (b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u))
    return 0;
  return len;
}

inline bool is_valid_utf8(std::string_view s) noexcept {
  for (std::size_t i = 0; i < s.size();) {
    const std::size_t n = utf8_char_len(s, i);
    if (n == 0) return false;
    i += n;
  }
  return true;
}

inline std::filesystem::path path_from_utf8(std::string_view s) {
  return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

inline std::string utf8_from_path(const std::filesystem::path& p) {
  const std::u8string u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline void set_path(std::filesystem::path& target, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "is empty");
  target = path_from_utf8(value);
}

inline void set_opt_path(std::filesystem::path& target, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "off" || low == "none") target.clear();
  else set_path(target, key, value);
}

struct OptionPair {
  std::string key;
  std::string_view value;
  bool has_eq = false;
};

inline OptionPair split_pair(std::string_view raw, bool lower_key = false) {
  const std::size_t eq = raw.find('=');
  const std::string_view ksv = raw.substr(0, eq);
  std::string key = lower_key ? ascii_lower(ksv) : std::string(ksv);
  std::replace(key.begin(), key.end(), '_', '-');
  return {std::move(key), eq == std::string_view::npos ? std::string_view{} : raw.substr(eq + 1),
          eq != std::string_view::npos};
}

inline std::size_t budget_bytes(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "0" || low == "off" || low == "none") return 0;
  std::size_t unit = 0;
  std::string_view num;
  if (low.ends_with("gib")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("gb")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else if (low.ends_with("mib")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("mb")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else {
    fail(key, value, "wanted auto, <MiB>mb, or <GiB>gb (e.g. 8gb, 12gb, 16gb, 7230mb)");
  }
  if (num.empty()) fail(key, value, "missing numeric amount before unit");
  const double amount = number<double>(key, value, num);
  if (!std::isfinite(amount) || amount <= 0.0) fail(key, value, "must be positive");
  constexpr double k_size_limit = static_cast<double>(std::numeric_limits<std::size_t>::max() / 2 + 1) * 2.0;
  const double bytes = std::round(amount * double(unit));
  if (!std::isfinite(bytes) || bytes < 1.0 || bytes >= k_size_limit)
    fail(key, value, "budget out of range (overflows size_t)");
  return static_cast<std::size_t>(bytes);
}

inline std::size_t byte_env(const char* name) {
  const std::string s = ascii_lower(os::env_var(name));
  if (s.empty()) return 0;
  char* end = nullptr;
  const double val = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || !std::isfinite(val) || val <= 0.0) return 0;
  while (*end == ' ') ++end;
  if (std::strcmp(end, "gb") == 0 || std::strcmp(end, "gib") == 0 || std::strcmp(end, "g") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 30));
  if (std::strcmp(end, "mb") == 0 || std::strcmp(end, "mib") == 0 || std::strcmp(end, "m") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 20));
  return static_cast<std::size_t>(val);
}

inline std::optional<bool> bool_env(const char* name) {
  const std::string s = ascii_lower(os::env_var(name));
  if (s == "1" || s == "true" || s == "on") return true;
  if (s == "0" || s == "false" || s == "off") return false;
  return std::nullopt;
}

inline std::string clean_gpu_name(std::string_view raw) {
  if (raw.starts_with("NVIDIA GeForce ")) raw.remove_prefix(15);
  return std::string(raw);
}

struct ModelRoot {
  std::filesystem::path dir;
  const char* source;
};

inline bool has_drive_prefix(std::string_view s) noexcept {
  return s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) != 0 && s[1] == ':';
}

inline std::size_t path_modifier_start(std::string_view value, bool skip_drive = false) noexcept {
  std::size_t sep = value.find_last_of("/\\");
  if (fetch::is_url(value) && sep != std::string_view::npos &&
      (sep + 1 == value.size() || value[sep + 1] == ':')) {
    if (const std::size_t trim_end = value.find_last_not_of('/', sep); trim_end != std::string_view::npos)
      sep = value.find_last_of('/', trim_end);
  }
  const std::size_t start = (sep == std::string_view::npos) ? 0 : sep + 1;
  return (skip_drive && start == 0 && has_drive_prefix(value)) ? 2 : start;
}

inline bool is_bare_filename(const std::filesystem::path& p) {
  if (p.empty() || p.is_absolute() || p.has_parent_path() || p.has_root_name()) return false;
  const std::string s = utf8_from_path(p);
  return s != "." && s != ".." && s.find('\\') == std::string::npos && !has_drive_prefix(s);
}

inline bool is_explicit_relative_spec(std::string_view raw) noexcept {
  return raw == "." || raw == ".." ||
         (raw.size() >= 2 && raw[0] == '.' && (raw[1] == '/' || raw[1] == '\\')) ||
         (raw.size() >= 3 && raw[0] == '.' && raw[1] == '.' && (raw[2] == '/' || raw[2] == '\\'));
}

inline bool is_readonly_model_source(const char* source) noexcept {
  if (!source) return false;
  const std::string_view sv(source);
  return sv == "comfyui" || sv == "hf_cache";
}

inline bool is_isolated_roots(std::span<const ModelRoot> roots) noexcept {
  return roots.size() == 1 && roots[0].source && std::string_view(roots[0].source) == "explicit";
}

inline bool is_safe_path_component(std::string_view s) noexcept {
  if (s.empty() || s == "." || s == "..") return false;
  for (unsigned char c : s)
    if (c < 0x20u || c == 0x7fu || c == '/' || c == '\\' || c == ':') return false;
  return true;
}

inline bool is_safe_hf_id(std::string_view s) noexcept {
  return is_safe_path_component(s) && s.find('@') == std::string_view::npos;
}

inline std::string_view trim_env_value(std::string_view s) noexcept {
  constexpr std::string_view k_ws = " \t\r\n";
  const std::size_t a = s.find_first_not_of(k_ws);
  if (a == std::string_view::npos) return {};
  s = s.substr(a, s.find_last_not_of(k_ws) - a + 1);
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
    s = s.substr(1, s.size() - 2);
    const std::size_t b = s.find_first_not_of(k_ws);
    return b == std::string_view::npos ? std::string_view{} : s.substr(b, s.find_last_not_of(k_ws) - b + 1);
  }
  return s;
}

inline std::filesystem::path expand_trimmed_env_path(std::string_view s) {
  if (s.empty()) return {};
  if (s == "~") return os::home_dir();
  if (s.size() >= 2 && s[0] == '~' && (s[1] == '/' || s[1] == '\\')) {
    if (const std::filesystem::path home = os::home_dir(); !home.empty())
      return home / path_from_utf8(s.substr(2));
  }
  return path_from_utf8(s);
}

inline std::filesystem::path expand_env_path(std::string_view raw) {
  return expand_trimmed_env_path(trim_env_value(raw));
}

inline std::filesystem::path normalize_comfy_models(const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const char* sub : {"diffusion_models", "text_encoders", "vae", "loras"})
    if (fs::is_directory(p / sub, ec)) return p;
  if (fs::is_directory(p / "models", ec)) return p / "models";
  if (fs::is_directory(p / "ComfyUI" / "models", ec)) return p / "ComfyUI" / "models";
  return p;
}

std::filesystem::path hf_hub_cache_root();
std::filesystem::path resolve_hf_snapshot_dir(const std::filesystem::path& repo_dir, std::string_view rev = "main",
                                              bool allow_latest_fallback = true);
std::filesystem::path resolve_hf_hub_entry(const std::filesystem::path& hub_root, const fetch::HfHubRef& ref);
std::filesystem::path resolve_hf_hub_entry(const std::filesystem::path& hub_root, std::string_view spec);
std::vector<std::filesystem::path> hf_hub_snapshot_roots(const std::filesystem::path& hub_root,
                                                         bool comfy_layout_only = false);

inline std::filesystem::path writable_models_dir(const std::filesystem::path& explicit_dir = {}) {
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::filesystem::path env = expand_env_path(os::env_var("TELA_MODELS")); !env.empty()) return env;
  if (const std::filesystem::path home = os::home_dir(); !home.empty()) return home / ".tela" / "models";
  return {};
}

inline std::vector<ModelRoot> model_search_roots(const std::filesystem::path& explicit_dir = {}) {
  namespace fs = std::filesystem;
  if (!explicit_dir.empty()) return {{explicit_dir, "explicit"}};
  std::vector<ModelRoot> candidates = {{writable_models_dir(), "tela"}};
  const std::string comfy_raw = os::env_var("COMFYUI_MODELS");
  const std::string_view comfy_sv = trim_env_value(comfy_raw);
  const std::string comfy_low = ascii_lower(comfy_sv);
  if (comfy_low != "off" && comfy_low != "none") {
    if (!comfy_sv.empty()) {
      candidates.push_back({normalize_comfy_models(expand_trimmed_env_path(comfy_sv)), "comfyui"});
    } else if (const fs::path home = os::home_dir(); !home.empty()) {
      candidates.push_back({home / "ComfyUI" / "models", "comfyui"});
      if constexpr (os::k_is_windows)
        candidates.push_back({home / "Documents" / "ComfyUI" / "models", "comfyui"});
    }
  }
  for (fs::path& snap : hf_hub_snapshot_roots(hf_hub_cache_root(), true))
    candidates.push_back({std::move(snap), "hf_cache"});
  std::vector<ModelRoot> roots;
  std::error_code ec;
  for (ModelRoot& c : candidates) {
    if (c.dir.empty() || !fs::is_directory(c.dir, ec)) continue;
    if (std::none_of(roots.begin(), roots.end(), [&](const ModelRoot& r) {
          std::error_code eq_ec;
          return fs::equivalent(r.dir, c.dir, eq_ec) && !eq_ec;
        }))
      roots.push_back(std::move(c));
  }
  return roots;
}

inline constexpr bool allows_nested_lookup(std::string_view folder) noexcept {
  return folder == "loras" || folder == "vae";
}

inline std::vector<std::filesystem::path> sorted_subdirs(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  std::vector<fs::path> out;
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || ec) return out;
  for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
    std::error_code d_ec;
    if (fs::is_directory(entry.path(), d_ec) && !d_ec) out.push_back(entry.path());
  }
  std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
    return utf8_from_path(a.filename()) < utf8_from_path(b.filename());
  });
  return out;
}

struct ModelLookup {
  bool is_model_id = false;
  bool has_subdir = false;
  std::string_view nested_folder;
  std::filesystem::path rel_path;
};

inline ModelLookup parse_model_lookup(const std::filesystem::path& spec, std::string_view raw,
                                      std::span<const std::string_view> folders) {
  namespace fs = std::filesystem;
  if (is_bare_filename(spec)) return {.is_model_id = true, .has_subdir = false, .nested_folder = {}, .rel_path = spec};
  std::error_code ec;
  if (raw.empty() || raw.back() == '/' || raw.back() == '\\' || spec.is_absolute() || has_drive_prefix(raw) ||
      is_explicit_relative_spec(raw) || (fs::exists(spec, ec) && !ec))
    return {};
  std::vector<std::string_view> segs;
  for (std::size_t pos = 0; pos < raw.size();) {
    const std::size_t sep = raw.find_first_of("/\\", pos);
    const std::string_view seg = raw.substr(pos, sep == std::string_view::npos ? sep : sep - pos);
    if (!is_safe_path_component(seg)) return {};
    segs.push_back(seg);
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  auto find_nested_folder = [&](std::string_view name) -> std::string_view {
    if (!allows_nested_lookup(name)) return {};
    for (const std::string_view f : folders)
      if (f == name) return f;
    return {};
  };
  if (segs.size() == 2) {
    if (const std::string_view nf = find_nested_folder(segs[0]); !nf.empty())
      return {.is_model_id = true, .has_subdir = false, .nested_folder = nf, .rel_path = path_from_utf8(segs[1])};
    if (std::any_of(folders.begin(), folders.end(), allows_nested_lookup))
      return {.is_model_id = true,
              .has_subdir = true,
              .nested_folder = {},
              .rel_path = path_from_utf8(segs[0]) / path_from_utf8(segs[1])};
    return {};
  }
  if (segs.size() == 3) {
    if (const std::string_view nf = find_nested_folder(segs[0]); !nf.empty())
      return {.is_model_id = true,
              .has_subdir = true,
              .nested_folder = nf,
              .rel_path = path_from_utf8(segs[1]) / path_from_utf8(segs[2])};
  }
  return {};
}

inline std::filesystem::path resolve_model(const std::filesystem::path& spec,
                                           std::span<const std::string_view> folders,
                                           std::span<const ModelRoot> roots, std::string_view role,
                                           bool required = true, bool emit_log = true) {
  namespace fs = std::filesystem;
  if (spec.empty()) return spec;
  const std::string_view primary_folder = folders.empty() ? std::string_view{} : folders.front();
  const std::string raw = utf8_from_path(spec);
  if (fetch::is_url(raw)) return fetch::resolve_url(raw, primary_folder, roots, role, emit_log);
  const bool isolated = is_isolated_roots(roots);
  std::error_code ec;
  const ModelLookup lookup = parse_model_lookup(spec, raw, folders);
  if (!lookup.is_model_id) {
    if (!isolated && !spec.is_absolute() && !has_drive_prefix(raw) && !is_explicit_relative_spec(raw) &&
        !(fs::exists(spec, ec) && !ec)) {
      if (const fs::path hf_hit = resolve_hf_hub_entry(hf_hub_cache_root(), raw); !hf_hit.empty()) {
        if (emit_log) log("model", std::string(role) + "=" + utf8_from_path(hf_hit) + " [hf_cache]");
        return hf_hit;
      }
    }
    if (emit_log) log("model", std::string(role) + "=" + raw + " [path]");
    return spec;
  }
  fs::path hit;
  const char* hit_src = nullptr;
  std::string shadows, tried;
  auto record_candidate = [&](const fs::path& cand, const char* source, bool record_tried) {
    if (fs::exists(cand, ec) && !ec) {
      if (hit.empty()) {
        hit = cand;
        hit_src = source;
      } else {
        if (!shadows.empty()) shadows += ", ";
        shadows += utf8_from_path(cand);
      }
    } else if (record_tried) {
      if (!tried.empty()) tried += ", ";
      tried += utf8_from_path(cand) + " [" + source + "]";
    }
  };
  for (const std::string_view folder : folders) {
    if (!lookup.nested_folder.empty() && folder != lookup.nested_folder) continue;
    const bool allow_nested = allows_nested_lookup(folder);
    if (lookup.has_subdir && !allow_nested) continue;
    const fs::path sub = path_from_utf8(folder);
    for (const ModelRoot& r : roots) {
      record_candidate(r.dir / sub / lookup.rel_path, r.source, true);
      if (allow_nested && !lookup.has_subdir) {
        for (const fs::path& child : sorted_subdirs(r.dir / sub))
          record_candidate(child / lookup.rel_path, r.source, false);
      }
    }
    if (!hit.empty()) break;
  }
  if (hit.empty() && !isolated) {
    if (!lookup.has_subdir && lookup.nested_folder.empty()) {
      const fs::path hf_root = hf_hub_cache_root();
      for (const fs::path& snap : hf_hub_snapshot_roots(hf_root, false))
        record_candidate(snap / lookup.rel_path, "hf_cache", false);
      if (hit.empty() && !hf_root.empty() && fs::is_directory(hf_root, ec) && !ec) {
        if (!tried.empty()) tried += ", ";
        tried += utf8_from_path(hf_root) + " [hf_cache]";
      }
    } else if (const fs::path hf_hit = resolve_hf_hub_entry(hf_hub_cache_root(), raw); !hf_hit.empty()) {
      hit = hf_hit;
      hit_src = "hf_cache";
    }
  }
  if (!hit.empty()) {
    if (emit_log) {
      log("model", std::string(role) + "=" + utf8_from_path(hit) + " [" + hit_src + "]" +
                       (shadows.empty() ? "" : " (shadows " + shadows + ")"));
    }
    return hit;
  }
  if (!required) {
    std::string_view miss_folder = lookup.nested_folder;
    if (miss_folder.empty()) {
      if (lookup.has_subdir) {
        for (const std::string_view f : folders)
          if (allows_nested_lookup(f)) {
            miss_folder = f;
            break;
          }
      }
      if (miss_folder.empty()) miss_folder = primary_folder;
    }
    return roots.empty() ? spec : roots.front().dir / path_from_utf8(miss_folder) / lookup.rel_path;
  }
  throw std::runtime_error(std::string(role) + " '" + utf8_from_path(spec) + "' not found" +
                           (tried.empty() ? " (set TELA_MODELS or pass --models)" : " (searched: " + tried + ")"));
}

inline std::filesystem::path resolve_model(const std::filesystem::path& spec, std::string_view folder,
                                           std::span<const ModelRoot> roots, std::string_view role,
                                           bool required = true, bool emit_log = true) {
  const std::string_view f[1] = {folder};
  return resolve_model(spec, std::span<const std::string_view>(f, 1), roots, role, required, emit_log);
}

inline std::filesystem::path find_first_file(std::span<const ModelRoot> roots,
                                             std::span<const std::string_view> folders,
                                             std::span<const std::string_view> names) {
  std::error_code ec;
  for (const std::string_view folder : folders) {
    const std::filesystem::path sub = path_from_utf8(folder);
    const bool allow_nested = allows_nested_lookup(folder);
    for (const std::string_view name : names) {
      const std::filesystem::path leaf = path_from_utf8(name);
      for (const ModelRoot& rt : roots) {
        if (rt.dir.empty()) continue;
        const std::filesystem::path cand = rt.dir / sub / leaf;
        if (std::filesystem::is_regular_file(cand, ec) && !ec) return cand;
        if (allow_nested) {
          for (const std::filesystem::path& child : sorted_subdirs(rt.dir / sub)) {
            const std::filesystem::path nested_cand = child / leaf;
            if (std::filesystem::is_regular_file(nested_cand, ec) && !ec) return nested_cand;
          }
        }
      }
    }
  }
  if (!is_isolated_roots(roots)) {
    const auto snaps = hf_hub_snapshot_roots(hf_hub_cache_root(), false);
    for (const std::string_view name : names) {
      const std::filesystem::path leaf = path_from_utf8(name);
      for (const std::filesystem::path& snap : snaps) {
        const std::filesystem::path cand = snap / leaf;
        if (std::filesystem::is_regular_file(cand, ec) && !ec) return cand;
      }
    }
  }
  return {};
}

inline std::filesystem::path find_first_file(std::span<const ModelRoot> roots, std::string_view folder,
                                             std::span<const std::string_view> names) {
  const std::string_view f[1] = {folder};
  return find_first_file(roots, std::span<const std::string_view>(f, 1), names);
}

inline std::filesystem::path resolve_models_dir(const std::filesystem::path& explicit_dir = {}) {
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::filesystem::path env = expand_env_path(os::env_var("TELA_MODELS")); !env.empty()) return env;
  const auto roots = model_search_roots();
  return roots.empty() ? std::filesystem::path{} : roots.front().dir;
}

inline std::filesystem::path default_cache_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = os::env_var("TELA_CACHE"); !env.empty()) return path_from_utf8(env);
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "tela";
  return fs::temp_directory_path() / "tela";
}

inline std::filesystem::path default_spill_dir() {
  if (const std::string env = os::env_var("TELA_SPILL_DIR"); !env.empty()) return path_from_utf8(env);
  return default_cache_dir() / "spill";
}

inline std::size_t default_vram_budget_bytes() { return byte_env("TELA_VRAM_BUDGET"); }

inline std::size_t default_ram_budget_bytes() { return os::host_ram_env_bytes(); }

inline bool default_preload_codecs() { return bool_env("TELA_PRELOAD_CODECS").value_or(false); }

inline bool default_strict_fastpath() { return bool_env("TELA_STRICT_FASTPATH").value_or(false); }

inline int gpu_limit(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim_env_value(value));
  if (low == "off" || low == "auto") return 100;
  std::string_view num = low;
  if (!num.empty() && num.back() == '%') num.remove_suffix(1);
  if (num.empty()) fail(key, value, "must be 10..100[%], off, or auto");
  const int pct = number<int>(key, value, num);
  if (pct < 10 || pct > 100) fail(key, value, "must be 10..100[%], off, or auto");
  return pct;
}

inline int default_gpu_limit() {
  const std::string env = os::env_var("TELA_GPU_LIMIT");
  if (trim_env_value(env).empty()) return 100;
  return gpu_limit("TELA_GPU_LIMIT", env);
}

}
