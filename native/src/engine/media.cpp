#include "engine/media.h"
#include "engine/media/internal.h"

#include "core/os.h"
#include "core/parse.h"
#include "gpu/memory_plan.h"
#include "models/common/fit.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace tela::engine {

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("media: " + what); }

const char* tool_env_var(std::string_view name) noexcept {
  if (name == "ffmpeg") return "TELA_FFMPEG";
  if (name == "ffprobe") return "TELA_FFPROBE";
  return nullptr;
}

std::optional<std::string> probe_tool_dir(const fs::path& dir, std::string_view name) {
  if (dir.empty()) return std::nullopt;
  if constexpr (os::k_is_windows) {
    if (const fs::path exe = dir / parse::path_from_utf8(std::string(name) + ".exe"); os::is_executable(exe))
      return parse::utf8_from_path(exe);
  }
  if (const fs::path p = dir / parse::path_from_utf8(name); os::is_executable(p))
    return parse::utf8_from_path(p);
  return std::nullopt;
}

std::optional<std::string> resolve_tool(std::string_view name, bool throw_on_bad_override) {
  if (name.empty()) return std::nullopt;
  if (const char* env_name = tool_env_var(name)) {
    if (const std::string from_env = os::env_var(env_name); !from_env.empty()) {
      const fs::path p = parse::path_from_utf8(from_env);
      if (os::is_executable(p)) return parse::utf8_from_path(p);
      if (throw_on_bad_override)
        fail(std::string(env_name) + " points to '" + from_env + "', which is not an executable file");
      return std::nullopt;
    }
  }
  const std::string path_env = os::env_var("PATH");
  constexpr char k_sep = os::k_is_windows ? ';' : ':';
  for (std::size_t pos = 0; !path_env.empty() && pos <= path_env.size();) {
    const std::size_t cut = path_env.find(k_sep, pos);
    std::string_view entry = std::string_view(path_env).substr(pos, cut == std::string::npos ? std::string::npos : cut - pos);
    if constexpr (os::k_is_windows) {
      if (entry.size() >= 2 && entry.front() == '"' && entry.back() == '"') entry = entry.substr(1, entry.size() - 2);
    }
    if (!entry.empty()) {
      if (auto hit = probe_tool_dir(parse::path_from_utf8(entry), name)) return hit;
    }
    if (cut == std::string::npos) break;
    pos = cut + 1;
  }
  if (auto hit = probe_tool_dir(os::executable_dir(), name)) return hit;
  if constexpr (!os::k_is_windows) {
    if (const fs::path home = os::home_dir(); !home.empty()) {
      if (auto hit = probe_tool_dir(home / ".local" / "bin", name)) return hit;
    }
  }
  return std::nullopt;
}

std::vector<std::uint8_t> capture(const Args& args) {
  os::Process process(args, false, true);
  std::vector<std::uint8_t> out = process.read_all();
  const int rc = process.finish();
  if (rc != 0) fail(args.at(0) + " failed (status " + std::to_string(rc) + ")");
  return out;
}

Args ffmpeg_read_args(const fs::path& input, const Args& output_options) {
  const std::string u8 = parse::utf8_from_path(input);
  Args args = {require_media_tool("ffmpeg", "reading " + u8), "-v", "error", "-nostdin", "-i", u8};
  args.insert(args.end(), output_options.begin(), output_options.end());
  args.push_back("-");
  return args;
}

std::pair<int, int> probe_size(const fs::path& file) {
  const std::string u8 = parse::utf8_from_path(file);
  if (!fs::exists(file)) fail("no such file " + u8);
  const auto text = capture({require_media_tool("ffprobe", "probing " + u8), "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=width,height", "-of", "csv=p=0", u8});
  int w = 0, h = 0;
  if (std::sscanf(std::string(text.begin(), text.end()).c_str(), "%d,%d", &w, &h) != 2 || w <= 0 || h <= 0)
    fail(u8 + " has no video or picture stream");
  return {w, h};
}

std::string probe_field(const fs::path& file, const char* stream, const char* entry) {
  const std::string u8 = parse::utf8_from_path(file);
  const auto text = capture({require_media_tool("ffprobe", "probing " + u8), "-v", "error", "-select_streams", stream,
                             "-show_entries", std::string("stream=") + entry, "-of", "csv=p=0", u8});
  return std::string(text.begin(), text.end());
}

bool has_sound(const fs::path& file) { return !probe_field(file, "a:0", "codec_type").empty(); }

std::vector<float> read_stereo_pcm(const fs::path& file) {
  const auto bytes = capture(ffmpeg_read_args(file, {"-vn", "-ac", "2", "-f", "f32le"}));
  std::vector<float> pcm(bytes.size() / sizeof(float));
  std::memcpy(pcm.data(), bytes.data(), pcm.size() * sizeof(float));
  if (pcm.size() % 2) pcm.pop_back();
  return pcm;
}

std::vector<float> read_stereo(const fs::path& file, int* rate) {
  *rate = std::atoi(probe_field(file, "a:0", "sample_rate").c_str());
  if (*rate <= 0) fail(parse::utf8_from_path(file) + " has no audio sample rate");
  return read_stereo_pcm(file);
}

}

namespace media_detail {

std::string format_fps_arg(double fps, int fps_num, int fps_den) {
  if (fps_num > 0 && fps_den > 0) return std::to_string(fps_num) + "/" + std::to_string(fps_den);
  if (std::abs(fps - std::round(fps)) < 1e-6) return std::to_string(static_cast<long long>(std::llround(fps)));
  return std::format("{:.6g}", fps);
}

ClipProbe parse_clip_probe(std::string_view raw, std::string_view label) {
  ClipProbe p;
  bool got_video = false, got_audio = false;
  int avg_num = 0, avg_den = 0, r_num = 0, r_den = 0;
  double video_duration_s = 0.0, format_duration_s = 0.0;
  auto parse_rate = [](std::string_view v, int& num, int& den) noexcept -> bool {
    const std::size_t slash = v.find('/');
    if (slash == std::string_view::npos) return false;
    int n = 0, d = 0;
    const auto [s1, e1] = std::from_chars(v.data(), v.data() + slash, n);
    const auto [s2, e2] = std::from_chars(v.data() + slash + 1, v.data() + v.size(), d);
    if (e1 == std::errc{} && s1 == v.data() + slash && e2 == std::errc{} && s2 == v.data() + v.size() && n > 0 &&
        d > 0) {
      num = n;
      den = d;
      return true;
    }
    return false;
  };
  auto parse_pos_double = [](std::string_view v) noexcept -> double {
    const std::string_view trimmed = parse::trim(v);
    if (trimmed.empty()) return 0.0;
    double val = 0.0;
    const auto [stop, ec] = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val);
    return (ec == std::errc{} && stop == trimmed.data() + trimmed.size() && std::isfinite(val) && val > 0.0) ? val : 0.0;
  };
  enum class ProbeSection : std::uint8_t { none, stream, format };
  ProbeSection section = ProbeSection::none;
  struct StreamRec {
    std::string codec_type;
    std::string codec_name;
    int width = 0;
    int height = 0;
    int avg_n = 0, avg_d = 0;
    int r_n = 0, r_d = 0;
    std::int64_t nb_frames = 0;
    double duration_s = 0.0;
    int sample_rate = 0;
  } cur;
  auto commit = [&]() {
    if (cur.codec_type == "video" && !got_video) {
      got_video = true;
      p.width = cur.width;
      p.height = cur.height;
      avg_num = cur.avg_n;
      avg_den = cur.avg_d;
      r_num = cur.r_n;
      r_den = cur.r_d;
      p.nb_frames = cur.nb_frames;
      video_duration_s = cur.duration_s;
    } else if (cur.codec_type == "audio" && !got_audio) {
      got_audio = true;
      p.has_audio = true;
      p.audio_rate = cur.sample_rate;
      p.audio_codec = parse::ascii_lower(cur.codec_name);
    }
    cur = {};
  };
  for (std::size_t pos = 0; pos < raw.size();) {
    const std::size_t nl = raw.find('\n', pos);
    std::string_view line = (nl == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? raw.size() : (nl + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line == "[STREAM]") {
      commit();
      section = ProbeSection::stream;
      continue;
    }
    if (line == "[/STREAM]") {
      commit();
      section = ProbeSection::none;
      continue;
    }
    if (line == "[FORMAT]") {
      commit();
      section = ProbeSection::format;
      continue;
    }
    if (line == "[/FORMAT]") {
      section = ProbeSection::none;
      continue;
    }
    const std::size_t eq = line.find('=');
    if (eq == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, eq), val = line.substr(eq + 1);
    if (section == ProbeSection::format) {
      if (key == "duration" && format_duration_s <= 0.0) format_duration_s = parse_pos_double(val);
      continue;
    }
    if (key == "codec_type") cur.codec_type = std::string(val);
    else if (key == "codec_name") cur.codec_name = std::string(val);
    else if (key == "width") (void)std::from_chars(val.data(), val.data() + val.size(), cur.width);
    else if (key == "height") (void)std::from_chars(val.data(), val.data() + val.size(), cur.height);
    else if (key == "avg_frame_rate" && cur.avg_n <= 0) (void)parse_rate(val, cur.avg_n, cur.avg_d);
    else if (key == "r_frame_rate" && cur.r_n <= 0) (void)parse_rate(val, cur.r_n, cur.r_d);
    else if (key == "duration" && cur.duration_s <= 0.0) cur.duration_s = parse_pos_double(val);
    else if (key == "nb_frames" && cur.nb_frames <= 0) {
      std::int64_t nf = 0;
      const auto [stop, ec] = std::from_chars(val.data(), val.data() + val.size(), nf);
      if (ec == std::errc{} && stop == val.data() + val.size() && nf > 0) cur.nb_frames = nf;
    } else if (key == "sample_rate") {
      (void)std::from_chars(val.data(), val.data() + val.size(), cur.sample_rate);
    }
  }
  commit();
  const std::string label_str(label);
  if (!got_video || p.width <= 0 || p.height <= 0) fail(label_str + " has no video or picture stream");
  const bool has_avg = avg_num > 0 && avg_den > 0;
  const bool has_r = r_num > 0 && r_den > 0;
  if (has_r) {
    p.r_fps_num = r_num;
    p.r_fps_den = r_den;
    p.r_fps = double(r_num) / double(r_den);
  }
  if (has_avg) {
    p.fps_num = avg_num;
    p.fps_den = avg_den;
    p.fps = double(avg_num) / double(avg_den);
  } else if (has_r) {
    p.fps_num = r_num;
    p.fps_den = r_den;
    p.fps = p.r_fps;
  }
  if (p.fps <= 0) fail(label_str + " has no frame rate");
  p.has_avg_fps = has_avg;
  p.is_vfr = !has_avg || (has_r && std::abs(p.fps - p.r_fps) > 0.01 * std::max(p.fps, p.r_fps));
  if (video_duration_s > 0.0) p.duration_s = video_duration_s;
  else if (format_duration_s > 0.0) p.duration_s = format_duration_s;
  else if (p.nb_frames > 0 && p.fps > 0.0) p.duration_s = double(p.nb_frames) / p.fps;
  if (p.has_audio && p.audio_rate <= 0) fail(label_str + " has no audio sample rate");
  return p;
}

std::vector<int> pick_clip_frames(int source_frames, double src_fps, double target_fps) {
  if (source_frames <= 0) return {};
  const double base = 1.0 / src_fps, step = 1.0 / target_fps;
  std::vector<int> picked;
  int current = 0;
  double clock = step;
  for (;;) {
    if (clock < step) {
      if (++current >= source_frames) break;
      clock += base;
    }
    if (clock < step) continue;
    clock -= step;
    picked.push_back(current);
  }
  return picked;
}

bool resample_clip_frames(std::vector<std::uint8_t>& source, int source_frames, std::size_t frame_bytes,
                          std::span<const int> picked, std::vector<std::uint8_t>& out,
                          gpu::HostFitCredit credit) {
  if (picked.empty()) {
    out.clear();
    return true;
  }
  bool can_compact_inplace = int(picked.size()) <= source_frames;
  for (std::size_t k = 0; can_compact_inplace && k < picked.size(); ++k) {
    if (picked[k] < int(k) || picked[k] >= source_frames) can_compact_inplace = false;
  }
  if (can_compact_inplace) {
    for (std::size_t k = 0; k < picked.size(); ++k) {
      const int src_idx = picked[k];
      if (src_idx != int(k)) {
        std::memcpy(source.data() + k * frame_bytes, source.data() + std::size_t(src_idx) * frame_bytes, frame_bytes);
      }
    }
    source.resize(picked.size() * frame_bytes);
    if (&out != &source) out = std::move(source);
    return true;
  }
  const std::size_t resampled_bytes = picked.size() * frame_bytes;
  gpu::require_host_memory(resampled_bytes, "read_clip resampled frames", credit);
  std::vector<std::uint8_t> alias_tmp;
  std::vector<std::uint8_t>& dst = (&out == &source) ? alias_tmp : out;
  dst.clear();
  dst.reserve(resampled_bytes);
  for (const int src_idx : picked) {
    if (src_idx < 0 || src_idx >= source_frames)
      throw std::out_of_range("resample_clip_frames: picked frame index out of range");
    dst.insert(dst.end(), source.begin() + std::size_t(src_idx) * frame_bytes,
               source.begin() + std::size_t(src_idx + 1) * frame_bytes);
  }
  if (&out == &source) out = std::move(alias_tmp);
  return false;
}

}

namespace {

std::size_t sat_rgb_bytes(int frames, int height, int width) noexcept {
  if (frames <= 0 || height <= 0 || width <= 0) return 0;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  auto sat_mul = [](std::size_t a, std::size_t b) noexcept -> std::size_t {
    return (b != 0 && a > k_max / b) ? k_max : a * b;
  };
  return sat_mul(sat_mul(sat_mul(static_cast<std::size_t>(frames), static_cast<std::size_t>(height)),
                         static_cast<std::size_t>(width)),
                 std::size_t{3});
}

int compute_source_frame_limit(const ClipProbe& info, int max_frames, double target_fps) noexcept {
  if (max_frames <= 0) return 0;
  if (target_fps == 0.0) return max_frames;
  const double raw = std::ceil(double(max_frames) * info.fps / target_fps) + 2.0;
  if (!std::isfinite(raw) || raw >= double(std::numeric_limits<int>::max())) return std::numeric_limits<int>::max();
  return std::max(1, static_cast<int>(raw));
}

struct FramePicker {
  double base = 0.0;
  double step = 0.0;
  double clock = 0.0;
  int max_output = 0;
  int emitted = 0;
  bool active = false;

  static FramePicker make(double src_fps, double target_fps, int max_frames) noexcept {
    FramePicker p;
    if (!(src_fps > 0.0 && target_fps > 0.0)) return p;
    const double base = 1.0 / src_fps;
    const double step = 1.0 / target_fps;
    if (base > step) return p;
    p.base = base;
    p.step = step;
    p.clock = step;
    p.max_output = max_frames;
    p.active = true;
    return p;
  }

  bool take(int frame_idx) noexcept {
    if (!active) return true;
    if (frame_idx > 0) clock += base;
    if (clock < step) return false;
    clock -= step;
    if (max_output > 0 && emitted >= max_output) return false;
    ++emitted;
    return true;
  }
};

std::string build_vf_chain(std::string_view fps_filter, int src_w, int src_h, int dec_w, int dec_h,
                           const ClipScale& scale) {
  std::string vf(fps_filter);
  if (dec_w != src_w || dec_h != src_h) {
    if (!vf.empty()) vf.push_back(',');
    const char* flags = (scale.flags && scale.flags[0] != '\0') ? scale.flags : "lanczos";
    vf += "scale=" + std::to_string(dec_w) + ":" + std::to_string(dec_h) + ":flags=" + flags;
  }
  return vf;
}

std::vector<std::uint8_t> read_rgb(const fs::path& file, int width, int height, int* count,
                                   int max_source_frames = 0, std::int64_t expected_frames = 0,
                                   gpu::HostFitCredit credit = {}, std::string_view vf = {},
                                   FramePicker picker = {}) {
  const std::string u8 = parse::utf8_from_path(file);
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, height, width);
  Args opts;
  if (!vf.empty()) opts.insert(opts.end(), {"-vf", std::string(vf)});
  opts.insert(opts.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24"});
  if (max_source_frames > 0) opts.insert(opts.end(), {"-frames:v", std::to_string(max_source_frames)});
  os::Process proc(ffmpeg_read_args(file, opts), false, true, false, true);

  std::vector<std::uint8_t> rgb;
  if (expected_frames > 0 && expected_frames <= std::numeric_limits<int>::max()) {
    const std::size_t est_bytes = os::checked_rgb_bytes(static_cast<int>(expected_frames), height, width);
    gpu::require_host_memory(est_bytes, "read_clip(" + parse::utf8_from_path(file.filename()) + ")", credit);
    rgb.reserve(est_bytes);
  }
  std::vector<std::uint8_t> frame(frame_bytes);
  int src_idx = 0;
  int n_frames = 0;
  std::size_t checked_limit = rgb.capacity();
  while (proc.read_exact(frame.data(), frame_bytes)) {
    const bool keep = picker.take(src_idx++);
    if (!keep) continue;
    const std::size_t next_size = rgb.size() + frame_bytes;
    if (next_size > checked_limit) {
      const std::size_t target_cap = std::max(next_size, rgb.capacity() + std::max(frame_bytes, rgb.capacity() / 2));
      gpu::require_host_memory(target_cap, "read_clip(" + parse::utf8_from_path(file.filename()) + ")", credit);
      checked_limit = target_cap;
    }
    rgb.insert(rgb.end(), frame.begin(), frame.end());
    ++n_frames;
  }
  const int rc = proc.finish();
  if (rc != 0) {
    const std::string err = std::string(parse::trim(proc.stderr_tail()));
    fail(u8 + ": ffmpeg failed (status " + std::to_string(rc) + ")" + (err.empty() ? "" : (": " + err)));
  }
  if (n_frames <= 0) fail(u8 + ": ffmpeg produced 0 frames");
  *count = n_frames;
  return rgb;
}

ClipProbe probe_clip_stream(const fs::path& file) {
  const std::string u8 = parse::utf8_from_path(file);
  if (!fs::exists(file)) fail("no such file " + u8);
  const auto raw = capture(
      {require_media_tool("ffprobe", "probing " + u8), "-v", "error", "-show_entries",
       "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,sample_rate:format=duration",
       "-of", "default", u8});
  return media_detail::parse_clip_probe(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()), u8);
}

double probe_video_duration_s(const fs::path& file) { return probe_clip_stream(file).duration_s; }

}

void check_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + parse::utf8_from_path(file));
}

std::pair<int, int> resolve_decode_size(int src_w, int src_h, const ClipScale& scale) noexcept {
  if (src_w <= 0 || src_h <= 0) return {src_w, src_h};
  auto round_even = [](double v) noexcept -> int {
    if (!std::isfinite(v) || v <= 2.0) return 2;
    const double rounded = std::round(v * 0.5) * 2.0;
    if (rounded >= double(std::numeric_limits<int>::max() - 1)) return std::numeric_limits<int>::max() & ~1;
    return std::max(2, static_cast<int>(rounded));
  };
  switch (scale.mode) {
    case ClipScaleMode::none:
      return {src_w, src_h};
    case ClipScaleMode::exact: {
      if (scale.width <= 0 || scale.height <= 0) return {src_w, src_h};
      if (scale.width >= src_w && scale.height >= src_h) return {src_w, src_h};
      return {std::min(src_w, scale.width), std::min(src_h, scale.height)};
    }
    case ClipScaleMode::cover: {
      if (scale.width <= 0 || scale.height <= 0) return {src_w, src_h};
      const double sx = double(scale.width) / double(src_w);
      const double sy = double(scale.height) / double(src_h);
      const double s = std::max(sx, sy);
      if (!std::isfinite(s) || s >= 1.0) return {src_w, src_h};
      const int dst_w = std::clamp(round_even(double(src_w) * s), std::min(src_w, scale.width), src_w);
      const int dst_h = std::clamp(round_even(double(src_h) * s), std::min(src_h, scale.height), src_h);
      return {dst_w, dst_h};
    }
    case ClipScaleMode::max_megapixels: {
      if (!std::isfinite(scale.max_megapixels) || scale.max_megapixels <= 0.0) return {src_w, src_h};
      const double target_pixels = scale.max_megapixels * 1024.0 * 1024.0;
      const double src_pixels = double(src_w) * double(src_h);
      if (src_pixels <= target_pixels) return {src_w, src_h};
      const double s = std::sqrt(target_pixels / src_pixels);
      if (!std::isfinite(s) || s >= 1.0) return {src_w, src_h};
      return {std::min(src_w, round_even(double(src_w) * s)), std::min(src_h, round_even(double(src_h) * s))};
    }
  }
  return {src_w, src_h};
}

ClipReadBounds clip_read_bounds(const ClipProbe& info, int max_frames, double target_fps,
                                const ClipScale& scale) noexcept {
  if (info.width <= 0 || info.height <= 0 || !std::isfinite(info.fps) || info.fps <= 0.0 ||
      !std::isfinite(target_fps) || target_fps < 0.0)
    return {};
  const auto [dec_w, dec_h] = resolve_decode_size(info.width, info.height, scale);
  const bool keep_native_fps = (target_fps == 0.0);
  const double eff_fps = keep_native_fps ? info.fps : target_fps;
  if (info.is_vfr) {
    std::int64_t expected = 0;
    const bool uses_fps_filter = !keep_native_fps || info.has_avg_fps;
    if (uses_fps_filter && std::isfinite(info.duration_s) && info.duration_s > 0.0) {
      const double raw = std::ceil(info.duration_s * eff_fps);
      expected = (!std::isfinite(raw) || raw >= double(std::numeric_limits<int>::max()))
                     ? std::numeric_limits<int>::max()
                     : std::max<std::int64_t>(1, static_cast<std::int64_t>(raw));
    } else if (info.nb_frames > 0) {
      expected = info.nb_frames;
    }
    if (max_frames > 0) expected = expected > 0 ? std::min<std::int64_t>(expected, max_frames) : max_frames;
    const int frames =
        expected <= 0 ? 0 : static_cast<int>(std::min<std::int64_t>(expected, std::numeric_limits<int>::max()));
    const std::size_t bytes = sat_rgb_bytes(frames, dec_h, dec_w);
    return {
        .source_frames = frames,
        .target_frames = frames,
        .source_rgb_bytes = bytes,
        .target_rgb_bytes = bytes,
        .compacts_on_read = false,
    };
  }
  const int src_limit = compute_source_frame_limit(info, max_frames, target_fps);
  std::int64_t expected_src = info.nb_frames > 0 ? info.nb_frames : 0;
  if (src_limit > 0) expected_src = expected_src > 0 ? std::min<std::int64_t>(expected_src, src_limit) : src_limit;
  const int source_frames =
      expected_src <= 0 ? 0 : static_cast<int>(std::min<std::int64_t>(expected_src, std::numeric_limits<int>::max()));
  int target_frames = 0;
  if (source_frames > 0) {
    if (keep_native_fps) {
      target_frames = source_frames;
    } else {
      const double est = std::ceil(double(source_frames) * eff_fps / info.fps);
      int raw_target = (!std::isfinite(est) || est >= double(std::numeric_limits<int>::max()))
                           ? std::numeric_limits<int>::max()
                           : std::max(1, static_cast<int>(est));
      if (max_frames > 0) raw_target = std::min(raw_target, max_frames);
      target_frames = raw_target;
    }
  }
  const bool compacts_on_read = !keep_native_fps && (1.0 / info.fps) <= (1.0 / eff_fps);
  return {
      .source_frames = source_frames,
      .target_frames = target_frames,
      .source_rgb_bytes = sat_rgb_bytes(source_frames, dec_h, dec_w),
      .target_rgb_bytes = sat_rgb_bytes(target_frames, dec_h, dec_w),
      .compacts_on_read = compacts_on_read,
  };
}

Clip read_clip(const fs::path& video, int max_frames, double target_fps, gpu::HostFitCredit credit,
               const ClipScale& scale) {
  if (!std::isfinite(target_fps) || target_fps < 0.0) fail("target_fps must be finite and non-negative");
  const ClipProbe info = probe_clip_stream(video);
  const auto [dec_w, dec_h] = resolve_decode_size(info.width, info.height, scale);
  const bool keep_native_fps = (target_fps == 0.0);
  const double eff_fps = keep_native_fps ? info.fps : target_fps;
  const ClipReadBounds bounds = clip_read_bounds(info, max_frames, target_fps, scale);
  const FramePicker picker =
      (info.is_vfr || keep_native_fps) ? FramePicker{} : FramePicker::make(info.fps, eff_fps, max_frames);
  const int expected_frames = (info.is_vfr || picker.active) ? bounds.target_frames : bounds.source_frames;
  if (expected_frames > 0) {
    gpu::require_host_memory(os::checked_rgb_bytes(expected_frames, dec_h, dec_w),
                             "read_clip(" + parse::utf8_from_path(video.filename()) + ")", credit);
  }

  std::string fps_filter;
  if (info.is_vfr) {
    if (!keep_native_fps) {
      fps_filter = "fps=" + media_detail::format_fps_arg(eff_fps, 0, 0);
    } else if (info.has_avg_fps) {
      fps_filter = "fps=" + media_detail::format_fps_arg(info.fps, info.fps_num, info.fps_den);
    }
  }
  const std::string vf = build_vf_chain(fps_filter, info.width, info.height, dec_w, dec_h, scale);
  const int ffmpeg_limit = info.is_vfr ? max_frames : compute_source_frame_limit(info, max_frames, target_fps);

  Clip clip;
  clip.width = dec_w;
  clip.height = dec_h;
  clip.fps = eff_fps;

  std::future<std::vector<float>> audio_fut;
  if (info.has_audio) {
    audio_fut = std::async(std::launch::async, [&] { return read_stereo_pcm(video); });
  }
  int decoded_frames = 0;
  std::vector<std::uint8_t> source;
  try {
    source = read_rgb(video, clip.width, clip.height, &decoded_frames, ffmpeg_limit, expected_frames, credit, vf,
                      picker);
  } catch (...) {
    if (audio_fut.valid()) {
      try {
        (void)audio_fut.get();
      } catch (...) {
      }
    }
    throw;
  }
  if (info.is_vfr || keep_native_fps || picker.active) {
    clip.frames = std::move(source);
    clip.count = decoded_frames;
  } else {
    std::vector<int> picked = media_detail::pick_clip_frames(decoded_frames, info.fps, eff_fps);
    if (max_frames > 0 && int(picked.size()) > max_frames) picked.resize(static_cast<std::size_t>(max_frames));
    const std::size_t frame_bytes = os::checked_rgb_bytes(1, clip.height, clip.width);
    (void)media_detail::resample_clip_frames(source, decoded_frames, frame_bytes, picked, clip.frames, credit);
    clip.count = int(picked.size());
  }
  if (info.has_audio) {
    clip.audio = audio_fut.get();
    clip.audio_rate = info.audio_rate;
    clip.audio_samples = int(clip.audio.size() / 2);
  }
  return clip;
}

Picture read_picture(const fs::path& image, gpu::HostFitCredit credit, const ClipScale& scale) {
  const auto [src_w, src_h] = probe_size(image);
  const auto [dec_w, dec_h] = resolve_decode_size(src_w, src_h, scale);
  const std::string vf = build_vf_chain({}, src_w, src_h, dec_w, dec_h, scale);
  Picture picture;
  picture.width = dec_w;
  picture.height = dec_h;
  int count = 0;
  picture.rgb = read_rgb(image, picture.width, picture.height, &count, 0, 1, credit, vf);
  if (count != 1) fail(parse::utf8_from_path(image) + " is not one picture");
  return picture;
}

Pcm read_pcm(const fs::path& file) {
  const std::string u8 = parse::utf8_from_path(file);
  if (!fs::exists(file)) fail("no such file " + u8);
  if (!has_sound(file)) fail(u8 + " has no audio");
  Pcm pcm;
  pcm.samples = read_stereo(file, &pcm.rate);
  pcm.count = int(pcm.samples.size() / 2);
  return pcm;
}

void remux_video_with_audio(const fs::path& src_video, const float* pcm, int samples, int rate,
                            const fs::path& out_path, std::string_view metadata_comment) {
  if (!pcm || samples <= 0 || rate <= 0) fail("remux_video_with_audio: missing stereo audio PCM");
  if (!out_path.parent_path().empty()) fs::create_directories(out_path.parent_path());

  const std::string ext = parse::ascii_lower(parse::utf8_from_path(out_path.extension()));
  const bool audio_only =
      (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".aac" || ext == ".m4a" || ext == ".ogg");
  if (!audio_only) check_file(src_video, "dub source video");

  const std::string tag = media_detail::unique_tmp_tag();
  const fs::path parent = out_path.parent_path();
  const fs::path sound =
      parent.empty() ? parse::path_from_utf8(tag + ".f32") : (parent / parse::path_from_utf8(tag + ".f32"));
  const std::string out_ext = parse::utf8_from_path(out_path.extension());
  const fs::path tmp_out =
      parent.empty() ? parse::path_from_utf8(tag + out_ext) : (parent / parse::path_from_utf8(tag + out_ext));

  struct TempCleanup {
    fs::path p;
    bool active = true;
    ~TempCleanup() noexcept {
      if (!active) return;
      std::error_code ec;
      fs::remove(p, ec);
    }
  };
  TempCleanup clean_sound{sound, true};
  TempCleanup clean_out{tmp_out, true};

  const std::size_t audio_bytes = std::size_t(samples) * 2 * sizeof(float);
  std::FILE* file = os::open_file_write(sound);
  const bool ok = file != nullptr && std::fwrite(pcm, 1, audio_bytes, file) == audio_bytes;
  const bool closed = file == nullptr || std::fclose(file) == 0;
  if (!ok || !closed) fail("cannot write " + parse::utf8_from_path(sound));

  const std::string ffmpeg = require_media_tool("ffmpeg", "remuxing " + parse::utf8_from_path(out_path));
  Args args;
  if (audio_only) {
    args = {ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", std::to_string(rate), "-ac", "2", "-i",
            parse::utf8_from_path(sound), parse::utf8_from_path(tmp_out)};
  } else {
    const bool is_webm = (ext == ".webm");
    const double video_dur_s = probe_video_duration_s(src_video);
    const double pcm_dur_s = double(samples) / double(rate);
    args = {ffmpeg, "-nostdin", "-v", "error", "-y", "-i", parse::utf8_from_path(src_video), "-f", "f32le", "-ar",
            std::to_string(rate), "-ac", "2"};
    if (video_dur_s > 0.0 && pcm_dur_s > video_dur_s) {
      args.insert(args.end(), {"-t", std::format("{:.6f}", video_dur_s)});
    }
    args.insert(args.end(), {"-i", parse::utf8_from_path(sound), "-map", "0:v:0", "-map", "1:a:0",
                             "-c:v", "copy", "-c:a", is_webm ? "libopus" : "aac", "-b:a", "192k"});
    if (ext == ".mp4" || ext == ".mov" || ext == ".m4v") args.insert(args.end(), {"-movflags", "+faststart"});
    if (!metadata_comment.empty()) args.insert(args.end(), {"-metadata", "comment=" + std::string(metadata_comment)});
    else args.insert(args.end(), {"-metadata", "comment="});
    args.push_back(parse::utf8_from_path(tmp_out));
  }

  os::Process proc(args, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int rc = proc.finish();
  if (rc != 0) {
    const std::string err = std::string(parse::trim(std::string_view(reinterpret_cast<const char*>(raw.data()),
                                                                     raw.size())));
    fail("ffmpeg remux failed (status " + std::to_string(rc) + ")" + (err.empty() ? "" : (": " + err)));
  }
  os::atomic_replace(tmp_out, out_path);
  clean_out.active = false;
}

void write_image(const tela_outputs& out, const fs::path& image, std::string_view metadata_json, int compression) {
  if (!out.frames || out.frame_count < 1 || out.width <= 0 || out.height <= 0)
    fail("no image frame to write");
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(image.extension()));
  if (ext == ".png") {
    write_png(out.frames, out.width, out.height, image, metadata_json);
    return;
  }
  if (ext != ".jpg" && ext != ".jpeg" && ext != ".webp")
    fail("unsupported image extension '" + ext + "' (wanted .png, .jpg, .jpeg, or .webp)");
  const std::string u8 = parse::utf8_from_path(image);
  Args args = {require_media_tool("ffmpeg", "encoding " + u8), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt",
               "rgb24", "-s", std::to_string(out.width) + "x" + std::to_string(out.height), "-i", "-", "-frames:v",
               "1"};
  if (ext == ".jpg" || ext == ".jpeg") {
    const int qv = compression >= 0
                       ? std::clamp(2 + static_cast<int>(std::lround(double(100 - std::clamp(compression, 0, 100)) *
                                                                     29.0 / 100.0)),
                                    2, 31)
                       : 2;
    args.insert(args.end(), {"-q:v", std::to_string(qv)});
  } else {
    const int webp_q = compression >= 0 ? std::clamp(compression, 0, 100) : 95;
    args.insert(args.end(), {"-c:v", "libwebp", "-quality", std::to_string(webp_q)});
  }
  if (!metadata_json.empty()) args.insert(args.end(), {"-metadata", "comment=" + std::string(metadata_json)});
  args.push_back(u8);

  const int rc = os::run_subprocess_stdin(args, out.frames, os::checked_rgb_bytes(1, out.height, out.width));
  if (rc != 0) fail("ffmpeg failed (status " + std::to_string(rc) + ")");
}

void concat_clips(std::span<const fs::path> inputs, const fs::path& mp4, std::string_view metadata_comment) {
  if (inputs.empty()) fail("concat_clips: no input clips");
  const std::string u8 = parse::utf8_from_path(mp4);
  const std::string ffmpeg_bin = require_media_tool("ffmpeg", "concatenating " + u8);
  if (!mp4.parent_path().empty()) fs::create_directories(mp4.parent_path());
  const std::string tag = media_detail::unique_tmp_tag();
  const fs::path parent = mp4.parent_path();
  const fs::path list_file =
      parent.empty() ? parse::path_from_utf8(tag + ".concat.txt") : (parent / parse::path_from_utf8(tag + ".concat.txt"));
  std::string body;
  for (const fs::path& p : inputs) {
    const std::string abs = parse::utf8_from_path(fs::absolute(p));
    body += "file '";
    for (char c : abs) body += (c == '\'') ? "'\\''" : std::string(1, c);
    body += "'\n";
  }
  std::FILE* fp = os::open_file_write(list_file);
  const bool ok = fp != nullptr && std::fwrite(body.data(), 1, body.size(), fp) == body.size();
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) {
    std::error_code ec;
    fs::remove(list_file, ec);
    fail("cannot write " + parse::utf8_from_path(list_file));
  }
  Args copy_args = {ffmpeg_bin, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                    parse::utf8_from_path(list_file), "-c", "copy", "-movflags", "+faststart"};
  if (!metadata_comment.empty())
    copy_args.insert(copy_args.end(), {"-metadata", "comment=" + std::string(metadata_comment)});
  copy_args.push_back(u8);
  int rc = 1;
  try {
    os::Process proc(copy_args, false, true);
    (void)proc.read_all();
    rc = proc.finish();
  } catch (...) {
    std::error_code ec;
    fs::remove(list_file, ec);
    throw;
  }
  std::error_code ec;
  fs::remove(list_file, ec);
  if (rc != 0) fail("ffmpeg concat failed (status " + std::to_string(rc) + ")");
}

std::optional<std::string> read_media_comment(const fs::path& file) {
  const std::string u8 = parse::utf8_from_path(file);
  if (!fs::exists(file)) fail("no such file " + u8);
  const std::vector<std::uint8_t> raw =
      capture({require_media_tool("ffprobe", "reading metadata from " + u8), "-v", "error", "-show_entries",
               "format_tags=comment", "-of", "default=nw=1:nk=1", u8});
  std::string text(raw.begin(), raw.end());
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  return text.empty() ? std::nullopt : std::optional<std::string>(std::move(text));
}

bool convert_openai_rgba_mask(const fs::path& src, const fs::path& dst) {
  int w = 0, h = 0;
  if (!media_detail::probe_png_rgba_dimensions(src, w, h)) return false;

  std::vector<std::uint8_t> rgba;
  try {
    rgba = capture(ffmpeg_read_args(src, {"-f", "rawvideo", "-pix_fmt", "rgba", "-frames:v", "1"}));
  } catch (...) {
    return false;
  }
  const std::size_t pixels = std::size_t(w) * std::size_t(h);
  if (rgba.size() != pixels * 4) return false;
  bool has_transparency = false;
  for (std::size_t i = 0; i < pixels; ++i) {
    if (rgba[i * 4 + 3] < 255u) {
      has_transparency = true;
      break;
    }
  }
  if (!has_transparency) return false;
  std::vector<std::uint8_t> rgb(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint8_t v = static_cast<std::uint8_t>(255u - rgba[i * 4 + 3]);
    rgb[i * 3 + 0] = v;
    rgb[i * 3 + 1] = v;
    rgb[i * 3 + 2] = v;
  }
  write_png(rgb.data(), w, h, dst);
  return true;
}

ControlFrames fit_control_frames(const std::uint8_t* src_rgb, int src_frames, int src_w, int src_h,
                                 int target_frames, int target_w, int target_h) {
  if (!src_rgb || src_frames <= 0 || src_w <= 0 || src_h <= 0 || target_frames <= 0 || target_w <= 0 || target_h <= 0)
    throw std::invalid_argument("controlnet: invalid control frame dimensions");
  const int used = std::min(src_frames, target_frames);
  std::vector<std::uint8_t> rgb = vae::fit_cover(src_rgb, used, src_w, src_h, target_w, target_h);
  const int held_last = std::max(0, target_frames - src_frames);
  if (held_last > 0) {
    const std::size_t frame_bytes = os::checked_rgb_bytes(1, target_h, target_w);
    rgb.resize(frame_bytes * std::size_t(target_frames));
    const std::uint8_t* last = rgb.data() + frame_bytes * std::size_t(used - 1);
    for (int f = used; f < target_frames; ++f)
      std::memcpy(rgb.data() + frame_bytes * std::size_t(f), last, frame_bytes);
  }
  return {std::move(rgb), src_w, src_h, src_frames, target_w, target_h, target_frames, held_last};
}

ControlFrames load_control_frames(const std::filesystem::path& path, int target_frames, int target_w, int target_h,
                                  double target_fps) {
  check_file(path, "control");
  const ClipScale scale{ClipScaleMode::cover, target_w, target_h, 0.0, "lanczos"};
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(path.extension()));
  const bool is_img = ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp";
  if (is_img) {
    const Picture pic = read_picture(path, {}, scale);
    return fit_control_frames(pic.rgb.data(), 1, pic.width, pic.height, target_frames, target_w, target_h);
  }
  const Clip clip = read_clip(path, target_frames, target_fps, {}, scale);
  if (clip.count <= 0) throw std::runtime_error("controlnet: " + parse::utf8_from_path(path) + " has no frames");
  return fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_frames, target_w, target_h);
}

std::optional<std::string> find_media_tool(std::string_view name) { return resolve_tool(name, false); }

std::string require_media_tool(std::string_view name, std::string_view purpose) {
  if (auto resolved = resolve_tool(name, true)) return std::move(*resolved);
  const char* const env_name = tool_env_var(name);
  std::string hint = "install it on PATH, next to the tela binary";
  if constexpr (!os::k_is_windows) hint += ", or in ~/.local/bin";
  if (env_name != nullptr) hint += std::string(", or set ") + env_name;
  fail(std::string(name) + " was not found (needed for " + std::string(purpose) + "): " + hint);
}

ClipProbe probe_clip(const fs::path& file) { return probe_clip_stream(file); }

}
