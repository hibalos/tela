#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "engine/media/internal.h"


#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>

using namespace tela;
namespace fs = std::filesystem;

namespace {

void run_args(const std::vector<std::string>& args) {
  os::Process proc(args, false, true);
  (void)proc.read_all();
  check::require(proc.finish() == 0, "failed: " + args.front());
}

double psnr(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  return 10 * std::log10(255.0 * 255.0 * double(n) / std::max(sum, 1e-9));
}

double rms(const float* a, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += double(a[i]) * double(a[i]);
  return std::sqrt(sum / std::max<std::size_t>(n, 1));
}

struct VideoColorTags {
  std::string pix_fmt;
  std::string color_range;
  std::string color_space;
  std::string color_transfer;
  std::string color_primaries;
};

VideoColorTags probe_video_color_tags(const fs::path& mp4) {
  os::Process proc({"ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries",
                    "-of", "default=noprint_wrappers=1", mp4.string()},
                   false, true);
  const std::vector<std::uint8_t> out = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe failed on " + mp4.string());
  VideoColorTags tags;
  std::istringstream in(std::string(out.begin(), out.end()));
  for (std::string line; std::getline(in, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq), val = line.substr(eq + 1);
    if (key == "pix_fmt") tags.pix_fmt = val;
    else if (key == "color_range") tags.color_range = val;
    else if (key == "color_space") tags.color_space = val;
    else if (key == "color_transfer") tags.color_transfer = val;
    else if (key == "color_primaries") tags.color_primaries = val;
  }
  return tags;
}

void require_bt709_tags(const fs::path& mp4, const std::string& want_pix_fmt, const std::string& label) {
  const VideoColorTags t = probe_video_color_tags(mp4);
  check::require(t.pix_fmt == want_pix_fmt, label + ": expected pix_fmt=" + want_pix_fmt + ", got '" + t.pix_fmt + "'");
  check::require(t.color_range == "tv", label + ": expected color_range=tv, got '" + t.color_range + "'");
  check::require(t.color_space == "bt709", label + ": expected color_space=bt709, got '" + t.color_space + "'");
  check::require(t.color_transfer == "iec61966-2-1",
                 label + ": expected color_transfer=iec61966-2-1, got '" + t.color_transfer + "'");
  check::require(t.color_primaries == "bt709", label + ": expected color_primaries=bt709, got '" + t.color_primaries + "'");
}

void test_mp4_bt709_color_and_vui(const fs::path& dir) {
  constexpr int w = 64, h = 48, frames = 4;
  std::vector<std::uint8_t> bars(std::size_t(frames) * h * w * 3);
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t off = ((std::size_t(f) * h + y) * w + x) * 3;
        if (x < 22) {
          bars[off + 0] = 0, bars[off + 1] = 255, bars[off + 2] = 0;
        } else if (x < 44) {
          bars[off + 0] = 255, bars[off + 1] = 0, bars[off + 2] = 0;
        } else {
          bars[off + 0] = 0, bars[off + 1] = 0, bars[off + 2] = 255;
        }
      }
    }
  }
  tela_outputs out{};
  out.frames = bars.data(), out.frame_count = frames, out.width = w, out.height = h;

  const struct {
    const char* name;
    engine::VideoEncodeOptions opt;
  } cases[] = {
      {"bt709_yuv420p", {16, "yuv420p"}},
      {"bt709_yuv444p", {0, "yuv444p"}},
  };
  for (const auto& c : cases) {
    const fs::path mp4 = dir / (std::string(c.name) + ".mp4");
    engine::write_clip(out, mp4, c.opt);
    require_bt709_tags(mp4, c.opt.pix_fmt, c.name);

    // Force BT.709 limited-range decode to prove the YUV samples themselves use BT.709 (not BT.601).
    os::Process dec({"ffmpeg", "-v", "error", "-nostdin", "-i", mp4.string(), "-frames:v", "1",
                     "-vf", "scale=in_color_matrix=bt709:in_range=tv", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"},
                    false, true);
    const std::vector<std::uint8_t> rgb = dec.read_all();
    check::require(dec.finish() == 0, std::string(c.name) + ": forced BT.709 decode failed");
    const std::size_t frame_bytes = std::size_t(w) * h * 3;
    check::require(rgb.size() == frame_bytes, std::string(c.name) + ": unexpected decoded frame size");

    double green_g_sum = 0.0;
    int green_n = 0;
    for (int y = 8; y < 40; ++y) {
      for (int x = 4; x < 18; ++x) {
        green_g_sum += double(rgb[(std::size_t(y) * w + x) * 3 + 1]);
        ++green_n;
      }
    }
    const double green_g = green_g_sum / double(green_n);
    double mae = 0.0;
    for (std::size_t i = 0; i < frame_bytes; ++i) mae += std::abs(double(rgb[i]) - double(bars[i]));
    mae /= double(frame_bytes);
    check::require(green_g > 250.0 && mae < 2.0,
                   std::string(c.name) + ": BT.709 matrix mismatch (green_g=" + std::to_string(green_g) +
                       ", mae=" + std::to_string(mae) + ")");
  }

  // Audio-muxed encode and -c copy concat must preserve all BT.709 VUI/container tags.
  constexpr int rate = 48000, samples = 8000;
  std::vector<float> pcm(std::size_t(samples) * 2, 0.f);
  tela_outputs av_out = out;
  av_out.audio = pcm.data(), av_out.audio_samples = samples, av_out.audio_rate = rate;
  const fs::path av_mp4 = dir / "bt709_av.mp4";
  engine::write_clip(av_out, av_mp4);
  require_bt709_tags(av_mp4, "yuv420p", "bt709_av");

  const fs::path cat_mp4 = dir / "bt709_concat.mp4";
  const std::vector<fs::path> parts = {av_mp4, av_mp4};
  engine::concat_clips(parts, cat_mp4);
  require_bt709_tags(cat_mp4, "yuv420p", "bt709_concat");
}

std::string probe_pix_fmt(const fs::path& mp4) {
  return probe_video_color_tags(mp4).pix_fmt;
}

bool has_tool(const char* name) {
  try {
    os::Process proc({name, "-version"}, false, true);
    (void)proc.read_all();
    return proc.finish() == 0;
  } catch (...) {
    return false;
  }
}

fs::path make_stub_tool(const fs::path& path, bool executable = true) {
  check::write_text(path, "#!/bin/sh\necho stub\n");
  if constexpr (!os::k_is_windows) {
    std::error_code ec;
    const fs::perms p = executable ? (fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec)
                                   : (fs::perms::owner_read | fs::perms::owner_write);
    fs::permissions(path, p, fs::perm_options::replace, ec);
  }
  return path;
}

void test_media_tool_resolver(const fs::path& dir) {
  const fs::path root = dir / "resolver";
  const fs::path override_dir = root / "override";
  const fs::path path_dir = root / (os::k_is_windows ? "path_bin" : "path;semi");
  const fs::path home_dir = root / "home";
  const fs::path local_bin = home_dir / ".local" / "bin";
  const fs::path cwd_dir = root / "cwd";
  fs::create_directories(override_dir);
  fs::create_directories(path_dir);
  fs::create_directories(local_bin);
  fs::create_directories(cwd_dir / ".local" / "bin");

  const std::string ext = os::k_is_windows ? ".exe" : "";
  const fs::path ov_ff = make_stub_tool(override_dir / ("custom_ffmpeg" + ext));
  const fs::path ov_fp = make_stub_tool(override_dir / ("custom_ffprobe" + ext));
  const fs::path path_ff = make_stub_tool(path_dir / ("ffmpeg" + ext));
  const fs::path path_fp = make_stub_tool(path_dir / ("ffprobe" + ext));
  const fs::path local_ff = make_stub_tool(local_bin / ("ffmpeg" + ext));
  make_stub_tool(cwd_dir / ("ffmpeg" + ext));
  make_stub_tool(cwd_dir / ".local" / "bin" / ("ffmpeg" + ext));

  {
    check::EnvGuard g_ff("TELA_FFMPEG", parse::utf8_from_path(ov_ff));
    check::EnvGuard g_fp("TELA_FFPROBE", parse::utf8_from_path(ov_fp));
    check::EnvGuard g_path("PATH", parse::utf8_from_path(path_dir));
    check::EnvGuard g_home("HOME", parse::utf8_from_path(home_dir));
    check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(ov_ff), "TELA_FFMPEG wins over PATH");
    check::require(engine::require_media_tool("ffmpeg", "unit") == parse::utf8_from_path(ov_ff), "require returns TELA_FFMPEG");
    check::require(engine::find_media_tool("ffprobe") == parse::utf8_from_path(ov_fp), "TELA_FFPROBE wins over PATH");
    check::require(engine::require_media_tool("ffprobe", "unit") == parse::utf8_from_path(ov_fp), "require returns TELA_FFPROBE");
  }

  {
    check::EnvGuard g_path("PATH", parse::utf8_from_path(path_dir));
    check::EnvGuard g_home("HOME", parse::utf8_from_path(home_dir));
    const fs::path missing = root / "does_not_exist";
    check::EnvGuard g_ff("TELA_FFMPEG", parse::utf8_from_path(missing));
    check::require(!engine::find_media_tool("ffmpeg").has_value(), "invalid TELA_FFMPEG returns nullopt without PATH fallback");
    const std::string err = check::error_of([] { (void)engine::require_media_tool("ffmpeg", "out.mp4"); });
    check::require(err.find("TELA_FFMPEG") != std::string::npos && err.find("not an executable") != std::string::npos,
                   "invalid TELA_FFMPEG throws loudly: " + err);

    os::set_env("TELA_FFMPEG", parse::utf8_from_path(override_dir).c_str());
    check::require(!engine::find_media_tool("ffmpeg").has_value(), "directory TELA_FFMPEG rejected");
    check::require(!check::error_of([] { (void)engine::require_media_tool("ffmpeg", "out.mp4"); }).empty(),
                   "directory TELA_FFMPEG throws");

    if constexpr (!os::k_is_windows) {
      const fs::path non_exec = make_stub_tool(override_dir / "non_exec_ffmpeg", false);
      os::set_env("TELA_FFMPEG", parse::utf8_from_path(non_exec).c_str());
      check::require(!engine::find_media_tool("ffmpeg").has_value(), "non-executable TELA_FFMPEG rejected");
      check::require(check::error_of([] { (void)engine::require_media_tool("ffmpeg", "out.mp4"); }).find("TELA_FFMPEG") !=
                         std::string::npos,
                     "non-executable TELA_FFMPEG throws");
    }

    check::EnvGuard g_fp("TELA_FFPROBE", parse::utf8_from_path(missing));
    check::require(!engine::find_media_tool("ffprobe").has_value(), "invalid TELA_FFPROBE returns nullopt");
    check::require(check::error_of([] { (void)engine::require_media_tool("ffprobe", "probe"); }).find("TELA_FFPROBE") !=
                       std::string::npos,
                   "invalid TELA_FFPROBE throws");
  }

  {
    check::EnvGuard g_ff("TELA_FFMPEG");
    check::EnvGuard g_fp("TELA_FFPROBE");
    check::EnvGuard g_home("HOME", parse::utf8_from_path(home_dir));
    check::EnvGuard g_path("PATH", parse::utf8_from_path(path_dir));
    check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(path_ff),
                   "single-entry PATH lookup works (POSIX ';' / Windows ':')");
    check::require(engine::find_media_tool("ffprobe") == parse::utf8_from_path(path_fp), "single-entry PATH finds ffprobe");

    const char sep = os::k_is_windows ? ';' : ':';
    const std::string padded = std::string(2, sep) + parse::utf8_from_path(path_dir) + sep;
    os::set_env("PATH", padded.c_str());
    check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(path_ff), "empty PATH segments skipped");

    if constexpr (os::k_is_windows) {
      const std::string quoted = "\"" + parse::utf8_from_path(path_dir) + "\"";
      os::set_env("PATH", quoted.c_str());
      check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(path_ff), "quoted Windows PATH entry works");
      make_stub_tool(path_dir / "ffmpeg");
      check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(path_ff), "Windows prefers .exe over bare name");
    } else {
      os::unset_env("PATH");
      check::require(engine::find_media_tool("ffmpeg") == parse::utf8_from_path(local_ff),
                     "POSIX falls back to ~/.local/bin when PATH is empty");
    }
  }

  {
    const fs::path prev_cwd = fs::current_path();
    struct CwdGuard {
      fs::path prev;
      ~CwdGuard() noexcept { std::error_code ec; fs::current_path(prev, ec); }
    } cwd_guard{prev_cwd};
    fs::current_path(cwd_dir);

    check::EnvGuard g_ff("TELA_FFMPEG");
    check::EnvGuard g_fp("TELA_FFPROBE");
    check::EnvGuard g_path("PATH");
    check::EnvGuard g_home("HOME");
    check::EnvGuard g_up("USERPROFILE");
    check::require(!engine::find_media_tool("ffmpeg").has_value(),
                   "empty PATH and unset HOME must never match ./ffmpeg or ./.local/bin/ffmpeg in CWD");
    const std::string err = check::error_of([] { (void)engine::require_media_tool("ffmpeg", "-o clip.mp4"); });
    check::require(err.find("ffmpeg") != std::string::npos && err.find("TELA_FFMPEG") != std::string::npos,
                   "missing ffmpeg error mentions ffmpeg and TELA_FFMPEG: " + err);
  }
}

std::string probe_format_tag(const fs::path& file, const std::string& tag) {
  os::Process proc({"ffprobe", "-v", "error", "-show_entries", "format_tags=" + tag,
                    "-of", "default=nw=1:nk=1", file.string()},
                   false, true);
  const std::vector<std::uint8_t> out = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe failed on " + file.string());
  std::string text(out.begin(), out.end());
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  return text;
}

std::uint32_t ieee_crc32(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t c = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) {
    c ^= data[i];
    for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
  }
  return ~c;
}

std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

std::vector<std::uint8_t> read_file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  check::require(static_cast<bool>(in), "cannot open " + path.string());
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), {});
}

void test_png_and_mp4_metadata(const fs::path& dir) {
  constexpr int w = 32, h = 24;
  std::vector<std::uint8_t> rgb(std::size_t(w) * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const std::size_t i = (std::size_t(y) * w + x) * 3;
      rgb[i + 0] = static_cast<std::uint8_t>(x * 7);
      rgb[i + 1] = static_cast<std::uint8_t>(y * 9);
      rgb[i + 2] = static_cast<std::uint8_t>((x + y) * 3);
    }
  tela_outputs pout{};
  pout.frames = rgb.data();
  pout.frame_count = 1;
  pout.width = w;
  pout.height = h;

  const fs::path plain_a = dir / "meta_plain_a.png";
  const fs::path plain_b = dir / "meta_plain_b.png";
  const fs::path embed_png = dir / "meta_embed.png";
  const std::string payload = R"({"frames":1,"prompt":"cafe portrait","seed":42,"width":32,"height":24})";
  engine::write_image(pout, plain_a);
  engine::write_image(pout, plain_b, {});
  engine::write_image(pout, embed_png, payload);

  const std::vector<std::uint8_t> raw_a = read_file_bytes(plain_a);
  const std::vector<std::uint8_t> raw_b = read_file_bytes(plain_b);
  check::require(raw_a == raw_b, "write_image with empty metadata must be byte-identical to default");

  auto scan_png = [](const std::vector<std::uint8_t>& buf) {
    check::require(buf.size() >= 8 && std::memcmp(buf.data(), "\x89PNG\r\n\x1a\n", 8) == 0, "valid PNG signature");
    std::vector<std::pair<std::string, std::string>> chunks;
    std::size_t pos = 8;
    while (pos < buf.size()) {
      check::require(pos + 12 <= buf.size(), "truncated PNG chunk header");
      const std::uint32_t len = read_be32(buf.data() + pos);
      check::require(pos + 12 + std::size_t(len) <= buf.size(), "truncated PNG chunk body");
      const std::string type(reinterpret_cast<const char*>(buf.data() + pos + 4), 4);
      const std::uint32_t want_crc = read_be32(buf.data() + pos + 8 + len);
      const std::uint32_t got_crc = ieee_crc32(buf.data() + pos + 4, 4 + std::size_t(len));
      check::require(got_crc == want_crc, "PNG CRC32 mismatch on chunk " + type);
      chunks.emplace_back(type, std::string(reinterpret_cast<const char*>(buf.data() + pos + 8), len));
      pos += 12 + std::size_t(len);
    }
    return chunks;
  };

  const auto plain_chunks = scan_png(raw_a);
  for (const auto& [type, _] : plain_chunks)
    check::require(type != "tEXt", "default write_image must emit no tEXt chunk");

  const auto embed_chunks = scan_png(read_file_bytes(embed_png));
  check::require(embed_chunks.size() >= 4 && embed_chunks[0].first == "IHDR" && embed_chunks[1].first == "tEXt",
                 "embedded PNG must place tEXt chunk immediately after IHDR");
  const std::string want_text = std::string("tela") + '\0' + payload;
  check::require(embed_chunks[1].second == want_text, "PNG tEXt payload must equal tela\\0<json>");

  const engine::Picture decoded = engine::read_picture(embed_png);
  check::require(decoded.width == w && decoded.height == h && decoded.rgb == rgb,
                 "embedded tEXt PNG must decode bit-exact lossless");
  check::require(!engine::read_png_metadata(plain_a).has_value(), "read_png_metadata returns nullopt for plain PNG");
  check::require(engine::read_png_metadata(embed_png) == payload,
                 "read_png_metadata extracts exact JSON payload without ffmpeg");

  {
    std::vector<std::uint8_t> corrupt = read_file_bytes(embed_png);
    corrupt[8 + 25 + 8] ^= 0xFFu;
    const fs::path corrupt_png = dir / "meta_corrupt_crc.png";
    std::FILE* fp = os::open_file_write(corrupt_png);
    check::require(fp != nullptr && std::fwrite(corrupt.data(), 1, corrupt.size(), fp) == corrupt.size() &&
                       std::fclose(fp) == 0,
                   "write corrupt PNG fixture");
    const std::string err = check::error_of([&] { (void)engine::read_png_metadata(corrupt_png); });
    check::require(err.find("CRC32") != std::string::npos, "corrupt PNG tEXt CRC32 must fail loudly: " + err);
    const fs::path not_png = dir / "not_a_png.png";
    check::write_text(not_png, "not a png file");
    check::require(check::error_of([&] { (void)engine::read_png_metadata(not_png); }).find("not a valid PNG") !=
                       std::string::npos,
                   "non-PNG file rejected by read_png_metadata");
  }

  constexpr int mf = 4;
  std::vector<std::uint8_t> clip_rgb(std::size_t(mf) * h * w * 3);
  for (int f = 0; f < mf; ++f)
    std::memcpy(clip_rgb.data() + std::size_t(f) * rgb.size(), rgb.data(), rgb.size());
  tela_outputs mout{};
  mout.frames = clip_rgb.data();
  mout.frame_count = mf;
  mout.width = w;
  mout.height = h;

  const fs::path plain_mp4 = dir / "meta_plain.mp4";
  const fs::path embed_mp4 = dir / "meta_embed.mp4";
  engine::write_clip(mout, plain_mp4);
  engine::write_clip(mout, embed_mp4, {}, 24.0, payload);
  check::require(probe_format_tag(plain_mp4, "comment").empty(), "default write_clip must emit no comment tag");
  check::require(probe_format_tag(embed_mp4, "comment") == payload,
                 "write_clip with metadata_comment must embed exact JSON comment tag");
  check::require(!engine::read_media_comment(plain_mp4).has_value(),
                 "read_media_comment returns nullopt for plain MP4");
  check::require(engine::read_media_comment(embed_mp4) == payload,
                 "read_media_comment extracts exact JSON comment from MP4");
}

}  // namespace

int main() {
  return check::run("engine_media", [] {
    check::ScratchDir scratch("media");
    const fs::path& dir = scratch.dir;

    test_media_tool_resolver(dir);

    {
      const engine::VideoEncodeOptions def{};
      check::require(def.crf == 16 && def.pix_fmt == "yuv420p" && def.codec == "libx264" && def.preset.empty(),
                     "default encode options are crf=16 yuv420p libx264");

      {
        check::EnvGuard guard("TELA_CRF");
        check::EnvGuard cguard("TELA_VIDEO_CODEC");
        check::EnvGuard pguard("TELA_VIDEO_PRESET");
        check::require(engine::default_video_crf() == 16, "unset TELA_CRF defaults to 16");
        check::require(engine::default_video_codec() == "libx264", "unset TELA_VIDEO_CODEC defaults to libx264");
        check::require(engine::default_video_preset().empty(), "unset TELA_VIDEO_PRESET defaults to empty");
        os::set_env("TELA_VIDEO_CODEC", "H264_NVENC");
        check::require(engine::default_video_codec() == "h264_nvenc", "TELA_VIDEO_CODEC lowercases h264_nvenc");
        os::set_env("TELA_VIDEO_CODEC", "auto");
        check::require(engine::default_video_codec() == "auto", "TELA_VIDEO_CODEC accepts auto");
        os::set_env("TELA_VIDEO_CODEC", "vp9");
        check::require(check::error_of([] { (void)engine::default_video_codec(); }).find("TELA_VIDEO_CODEC") !=
                           std::string::npos,
                       "bad TELA_VIDEO_CODEC rejected");
        os::set_env("TELA_VIDEO_PRESET", "VeryFast");
        check::require(engine::default_video_preset() == "veryfast", "TELA_VIDEO_PRESET lowercases");
        os::set_env("TELA_CRF", "0");
        check::require(engine::default_video_crf() == 0, "TELA_CRF=0");
        os::set_env("TELA_CRF", "12");
        check::require(engine::default_video_crf() == 12, "TELA_CRF=12");
        os::set_env("TELA_CRF", "51");
        check::require(engine::default_video_crf() == 51, "TELA_CRF=51");
        for (const char* bad : {"-1", "52", "16x", "abc"}) {
          os::set_env("TELA_CRF", bad);
          const std::string err = check::error_of([] { (void)engine::default_video_crf(); });
          check::require(err.find("TELA_CRF") != std::string::npos && err.find(bad) != std::string::npos,
                         std::string("bad TELA_CRF not rejected with value: ") + bad + " -> " + err);
        }
      }

      constexpr int sw = 64, sh = 48, sf = 4;
      std::vector<std::uint8_t> synth(std::size_t(sf) * sh * sw * 3);
      for (int f = 0; f < sf; ++f)
        for (int y = 0; y < sh; ++y)
          for (int x = 0; x < sw; ++x) {
            const std::size_t idx = ((std::size_t(f) * sh + y) * sw + x) * 3;
            synth[idx + 0] = static_cast<std::uint8_t>(20 + x * 3 + f * 4);
            synth[idx + 1] = static_cast<std::uint8_t>(20 + y * 4 + f * 2);
            synth[idx + 2] = static_cast<std::uint8_t>(30 + x + y * 2 + f * 3);
          }
      tela_outputs sout{};
      sout.frames = synth.data(), sout.frame_count = sf, sout.width = sw, sout.height = sh;

      check::require(check::error_of([&] { engine::write_clip(sout, dir / "bad1.mp4", {-1, "yuv420p"}); }).find("0..51") != std::string::npos,
                     "crf=-1 must be rejected");
      check::require(check::error_of([&] { engine::write_clip(sout, dir / "bad2.mp4", {52, "yuv420p"}); }).find("0..51") != std::string::npos,
                     "crf=52 must be rejected");
      for (const char* bad_fmt : {"rgb24", "yuv422p", "", "yuv420p;echo"}) {
        const std::string err = check::error_of([&] { engine::write_clip(sout, dir / "bad3.mp4", {16, bad_fmt}); });
        check::require(err.find("pix-fmt") != std::string::npos && err.find(std::string("'") + bad_fmt + "'") != std::string::npos,
                       std::string("bad pix_fmt not rejected with value: ") + bad_fmt + " -> " + err);
      }
      for (const char* bad_codec : {"vp9", "", "libx265", "libx264;echo"}) {
        const std::string err = check::error_of([&] {
          engine::validate_video_encode({16, "yuv420p", bad_codec, ""});
        });
        check::require(err.find("video-codec") != std::string::npos,
                       std::string("bad codec not rejected: ") + bad_codec + " -> " + err);
      }
      check::require(check::error_of([] {
                       engine::validate_video_encode({16, "yuv420p", "libx264", "p4"});
                     }).find("video-preset") != std::string::npos,
                     "libx264 must reject nvenc preset p4");
      check::require(check::error_of([] {
                       engine::validate_video_encode({16, "yuv420p", "h264_nvenc", "veryfast"});
                     }).find("video-preset") != std::string::npos,
                     "h264_nvenc must reject x264 preset veryfast");
      engine::validate_video_encode({16, "yuv420p", "libx264", "veryfast"});
      engine::validate_video_encode({16, "yuv420p", "h264_nvenc", "p4"});
      engine::validate_video_encode({16, "yuv420p", "auto", "veryfast"});
      engine::validate_video_encode({16, "yuv420p", "auto", "p4"});

      check::require(has_tool("ffmpeg") && has_tool("ffprobe"), "ffmpeg and ffprobe must be on PATH");

      const fs::path def_mp4 = dir / "default-crf16.mp4";
      engine::write_clip(sout, def_mp4);
      const std::string def_fmt = probe_pix_fmt(def_mp4);
      check::require(def_fmt == "yuv420p", "default write_clip must emit yuv420p");
      const engine::Clip def_back = engine::read_clip(def_mp4);
      check::require(def_back.count == sf && def_back.width == sw && def_back.height == sh,
                     "default crf=16 clip shape mismatch");
      check::require(psnr(synth.data(), def_back.frames.data(), synth.size()) > 35.0,
                     "default crf=16 PSNR too low");
      check::require(def_back.audio.empty(), "clip written without sound must have no audio track");

      const fs::path fast_mp4 = dir / "x264-veryfast.mp4";
      engine::write_clip(sout, fast_mp4, {16, "yuv420p", "libx264", "veryfast"});
      require_bt709_tags(fast_mp4, "yuv420p", "libx264/veryfast");
      const engine::Clip fast_back = engine::read_clip(fast_mp4);
      check::require(fast_back.count == sf && psnr(synth.data(), fast_back.frames.data(), synth.size()) > 35.0,
                     "libx264 veryfast PSNR too low");

      if constexpr (!os::k_is_windows) {
        const fs::path log_file = dir / "mock_ffmpeg_args.log";
        const fs::path mock_ff = dir / "mock_ffmpeg.sh";
        check::write_text(
            mock_ff,
            "#!/bin/sh\n"
            "for a in \"$@\"; do\n"
            "  if [ \"$a\" = \"-encoders\" ]; then\n"
            "    printf ' V....D libx264\\n V....D h264_nvenc\\n'\n"
            "    exit 0\n"
            "  fi\n"
            "done\n"
            "printf '%s\\n' \"$*\" >> \"" +
                log_file.string() +
                "\"\n"
                "if [ -n \"$MOCK_FAIL_NVENC\" ]; then\n"
                "  for a in \"$@\"; do\n"
                "    if [ \"$a\" = \"h264_nvenc\" ]; then exit 1; fi\n"
                "  done\n"
                "fi\n"
                "cat > /dev/null\n"
                "last=\"\"\n"
                "for a in \"$@\"; do last=\"$a\"; done\n"
                "if [ -n \"$last\" ] && [ \"$last\" != \"-\" ]; then : > \"$last\"; fi\n"
                "exit 0\n");
        std::error_code ec;
        fs::permissions(mock_ff,
                        fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec,
                        fs::perm_options::replace, ec);
        check::EnvGuard ff_guard("TELA_FFMPEG", mock_ff.string());
        check::EnvGuard fail_guard("MOCK_FAIL_NVENC");

        engine::write_clip(sout, dir / "nvenc_vbr.mp4", {16, "yuv420p", "h264_nvenc", "p4"});
        engine::write_clip(sout, dir / "nvenc_lossless.mp4", {0, "yuv444p", "h264_nvenc", ""});
        os::set_env("MOCK_FAIL_NVENC", "1");
        std::vector<std::uint8_t> large_rgb(std::size_t(2) * 256 * 256 * 3, 0x5a);
        tela_outputs large_out{};
        large_out.frames = large_rgb.data(), large_out.frame_count = 2, large_out.width = 256, large_out.height = 256;
        engine::write_clip(large_out, dir / "auto_fallback.mp4", {16, "yuv420p", "auto", "p2"});

        std::ifstream in(log_file);
        std::vector<std::string> lines;
        for (std::string ln; std::getline(in, ln);) lines.push_back(std::move(ln));
        check::require(lines.size() == 4, "expected 4 mock ffmpeg calls (vbr, lossless, auto nvenc fail, auto x264 fallback)");
        check::require(lines[0].find("-c:v h264_nvenc") != std::string::npos &&
                           lines[0].find("-preset p4") != std::string::npos &&
                           lines[0].find("-rc vbr -cq 16 -b:v 0") != std::string::npos &&
                           lines[0].find("-colorspace bt709") != std::string::npos &&
                           lines[0].find("-color_trc iec61966-2-1") != std::string::npos &&
                           lines[0].find("-movflags +faststart") != std::string::npos,
                       "h264_nvenc VBR args mismatch: " + lines[0]);
        check::require(lines[1].find("-c:v h264_nvenc") != std::string::npos &&
                           lines[1].find("-preset p4") != std::string::npos &&
                           lines[1].find("-tune lossless -rc constqp -qp 0") != std::string::npos &&
                           lines[1].find("-profile:v high444p") != std::string::npos,
                       "h264_nvenc lossless yuv444p args mismatch: " + lines[1]);
        check::require(lines[2].find("-c:v h264_nvenc") != std::string::npos &&
                           lines[2].find("-preset p2") != std::string::npos,
                       "auto first attempt must try h264_nvenc: " + lines[2]);
        check::require(lines[3].find("-c:v libx264") != std::string::npos &&
                           lines[3].find("-preset veryfast") != std::string::npos,
                       "auto fallback must retry libx264 with mapped preset veryfast: " + lines[3]);
      }

      const fs::path loss_mp4 = dir / "lossless-yuv444p.mp4";
      engine::write_clip(sout, loss_mp4, {0, "yuv444p"});
      check::require(probe_pix_fmt(loss_mp4) == "yuv444p", "custom write_clip must emit yuv444p");
      const engine::Clip loss_back = engine::read_clip(loss_mp4);
      const double loss_psnr = psnr(synth.data(), loss_back.frames.data(), synth.size());
      std::printf("synth encode: default=%s crf0/yuv444p PSNR=%.1f dB\n",
                  def_fmt.c_str(), loss_psnr);
      check::require(loss_back.count == sf && loss_psnr > 45.0, "crf=0 yuv444p PSNR too low");

      test_mp4_bt709_color_and_vui(dir);
      test_png_and_mp4_metadata(dir);

      const struct {
        int w;
        int h;
        int mode;
      } png_cases[] = {{1, 1, 0}, {7, 5, 1}, {64, 48, 0}, {64, 48, 1}, {137, 93, 2}};
      for (const auto& c : png_cases) {
        std::vector<std::uint8_t> rgb(std::size_t(c.w) * c.h * 3);
        std::uint32_t rng = 0x12345678u ^ std::uint32_t(c.w * 131 + c.h * 17 + c.mode);
        for (int y = 0; y < c.h; ++y)
          for (int x = 0; x < c.w; ++x) {
            const std::size_t idx = (std::size_t(y) * c.w + x) * 3;
            if (c.mode == 0) {
              rgb[idx + 0] = 0x33;
              rgb[idx + 1] = 0x66;
              rgb[idx + 2] = 0x99;
            } else if (c.mode == 1) {
              rgb[idx + 0] = static_cast<std::uint8_t>((x * 7 + y * 3) & 0xff);
              rgb[idx + 1] = static_cast<std::uint8_t>((x * 2 + y * 11) & 0xff);
              rgb[idx + 2] = static_cast<std::uint8_t>((x * 5 ^ y * 9) & 0xff);
            } else {
              for (int ch = 0; ch < 3; ++ch) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                rgb[idx + ch] = static_cast<std::uint8_t>(rng & 0xff);
              }
            }
          }
        tela_outputs pout{};
        pout.frames = rgb.data();
        pout.frame_count = 1;
        pout.width = c.w;
        pout.height = c.h;
        const fs::path png_path = dir / ("fast_" + std::to_string(c.w) + "x" + std::to_string(c.h) + "_" + std::to_string(c.mode) + ".png");
        engine::write_image(pout, png_path);
        const engine::Picture back_pic = engine::read_picture(png_path);
        check::require(back_pic.width == c.w && back_pic.height == c.h && back_pic.rgb == rgb,
                       "fast lossless PNG mismatch for " + png_path.filename().string());
      }

      const fs::path color_png = dir / "color.png";
      run_args({"ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x336699:s=64x48,format=rgb24",
                "-frames:v", "1", color_png.string()});
      const engine::Picture picture = engine::read_picture(color_png);
      bool is_exact = picture.width == 64 && picture.height == 48 && picture.rgb.size() == 64 * 48 * 3;
      for (std::size_t i = 0; is_exact && i < picture.rgb.size(); i += 3)
        is_exact = picture.rgb[i] == 0x33 && picture.rgb[i + 1] == 0x66 && picture.rgb[i + 2] == 0x99;
      check::require(is_exact, "a 64x48 picture of #336699 did not read back exact");

      const fs::path tone_wav = dir / "tone.wav";
      run_args({"ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-ac", "1", tone_wav.string()});
      const engine::Pcm tone = engine::read_pcm(tone_wav);
      int crossings = 0;
      bool is_stereo = true;
      for (int i = 0; i < tone.count; ++i) {
        is_stereo = is_stereo && tone.samples[2 * i] == tone.samples[2 * i + 1];
        if (i && (tone.samples[2 * i - 2] < 0) != (tone.samples[2 * i] < 0)) ++crossings;
      }
      std::printf("tone: %d samples at %d Hz, %d zero crossings (%.1f Hz)\n",
                  tone.count, tone.rate, crossings, crossings / 2.0);
      check::require(std::abs(tone.count - 48000) <= 2 && tone.rate == 48000 && is_stereo &&
                         std::abs(crossings / 2.0 - 440) <= 2,
                     "the tone did not read back as 1 s of 440 Hz at 48 kHz, both channels equal");

      check::require(check::error_of([&] { engine::read_clip(dir / "missing.mp4"); }).find("missing.mp4") != std::string::npos,
                     "a missing file is not named");
      check::require(check::error_of([&] { engine::read_pcm(def_mp4); }).find("no audio") != std::string::npos,
                     "a file without sound is not refused as a sound");
      std::vector<std::uint8_t> odd_rgb(std::size_t(sf) * sh * 65 * 3, 128);
      tela_outputs odd_out{};
      odd_out.frames = odd_rgb.data(), odd_out.frame_count = sf, odd_out.width = 65, odd_out.height = sh;
      check::require(!check::error_of([&] { engine::write_clip(odd_out, dir / "odd.mp4"); }).empty(),
                     "an odd frame size was written as h264");
    }

    {
      constexpr int w = 64, h = 64, frames = 13, rate = 32000;
      const int samples = int(std::floor(double(frames) * rate / 24.0));
      std::vector<std::uint8_t> rgb(std::size_t(frames) * w * h * 3);
      for (int f = 0; f < frames; ++f)
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x) {
            const std::size_t off = (std::size_t(f) * w * h + std::size_t(y) * w + x) * 3;
            rgb[off] = static_cast<std::uint8_t>((x * 3 + f * 17) & 0xFF);
            rgb[off + 1] = static_cast<std::uint8_t>((y * 3 + f * 9) & 0xFF);
            rgb[off + 2] = static_cast<std::uint8_t>(((x + y) * 2) & 0xFF);
          }
      tela_outputs src_out{};
      src_out.frames = rgb.data(), src_out.frame_count = frames, src_out.width = w, src_out.height = h;
      const fs::path src_mp4 = dir / "dub_src.mp4";
      engine::write_clip(src_out, src_mp4, {}, 24.0, R"({"prompt":"stale source tag"})");

      std::vector<float> sine(std::size_t(samples) * 2);
      for (int i = 0; i < samples; ++i) {
        const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * float(i) / float(rate));
        sine[2 * std::size_t(i)] = v;
        sine[2 * std::size_t(i) + 1] = -v;
      }

      const fs::path remuxed_mp4 = dir / "dub_remux.mp4";
      const std::string dub_meta = R"({"prompt":"new dub foley","options":["dub=dub_src.mp4"]})";
      engine::remux_video_with_audio(src_mp4, sine.data(), samples, rate, remuxed_mp4, dub_meta);
      require_bt709_tags(remuxed_mp4, "yuv420p", "dub_remux");
      const std::optional<std::string> got_meta = engine::read_media_comment(remuxed_mp4);
      check::require(got_meta.has_value() && *got_meta == dub_meta,
                     "remuxed mp4 embeds new dub metadata comment instead of stale source tag");
      const fs::path remuxed_clean = dir / "dub_remux_clean.mp4";
      engine::remux_video_with_audio(src_mp4, sine.data(), samples, rate, remuxed_clean);
      const std::optional<std::string> cleared_meta = engine::read_media_comment(remuxed_clean);
      check::require(!cleared_meta.has_value() || cleared_meta->empty(),
                     "remuxed mp4 with empty metadata clears inherited source comment");
      for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        check::require(name.find(".f32") == std::string::npos, "remux left behind temp file: " + name);
      }
      const engine::Clip orig = engine::read_clip(src_mp4);
      const engine::Clip back = engine::read_clip(remuxed_mp4);
      check::require(orig.count == frames, "source mp4 holds the full non-multiple-of-3 frame count");
      check::require(back.count == orig.count && back.width == orig.width && back.height == orig.height,
                     "remuxed mp4 preserves exact video dimensions and frame count");
      check::require(back.frames == orig.frames, "lossless -c:v copy remux preserves identical decoded video frames");
      check::require(back.audio_samples > 0 && rms(back.audio.data(), back.audio.size()) > 0.05,
                     "remuxed mp4 carries non-silent generated audio track");

      const fs::path audio_wav = dir / "dub_only.wav";
      engine::remux_video_with_audio({}, sine.data(), samples, rate, audio_wav);
      check::require(fs::exists(audio_wav) && fs::file_size(audio_wav) > 1024,
                     "audio-only remux writes standalone wav without source video");
      const engine::Pcm wav_back = engine::read_pcm(audio_wav);
      check::require(wav_back.count > 0 && rms(wav_back.samples.data(), wav_back.samples.size()) > 0.05,
                     "standalone wav reads back with matching non-silent audio");

      const fs::path inplace_mp4 = dir / "dub_inplace.mp4";
      fs::copy_file(src_mp4, inplace_mp4, fs::copy_options::overwrite_existing);
      engine::remux_video_with_audio(inplace_mp4, sine.data(), samples, rate, inplace_mp4);
      const engine::Clip inplace_back = engine::read_clip(inplace_mp4);
      check::require(inplace_back.frames == orig.frames && inplace_back.audio_samples > 0 &&
                         rms(inplace_back.audio.data(), inplace_back.audio.size()) > 0.05,
                     "in-place remux atomically replaces source video without corruption");

      const fs::path remuxed_webm = dir / "dub_remux.webm";
      try {
        engine::remux_video_with_audio(src_mp4, sine.data(), samples, rate, remuxed_webm);
        const engine::Clip webm_back = engine::read_clip(remuxed_webm);
        check::require(webm_back.count == orig.count && webm_back.audio_samples > 0,
                       "webm remux preserves video and attaches opus audio");
      } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        check::require(msg.find("ffmpeg remux failed") != std::string::npos && msg.size() > 30,
                       "webm remux surfaces ffmpeg stderr diagnostics when codec/container rejects h264-in-webm");
      }
    }

    {
      constexpr int k_w = 32, k_h = 24;
      const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
      auto make_unique_frames = [&](int count) {
        std::vector<std::uint8_t> buf(std::size_t(count) * frame_bytes);
        for (int f = 0; f < count; ++f) {
          for (std::size_t i = 0; i < frame_bytes; ++i) {
            buf[std::size_t(f) * frame_bytes + i] = static_cast<std::uint8_t>((f * 37 + i * 13 + 7) & 0xFF);
          }
        }
        return buf;
      };
      auto naive_resample = [&](const std::vector<std::uint8_t>& src, const std::vector<int>& picked) {
        std::vector<std::uint8_t> out;
        out.reserve(picked.size() * frame_bytes);
        for (const int idx : picked) {
          out.insert(out.end(), src.begin() + std::size_t(idx) * frame_bytes,
                     src.begin() + std::size_t(idx + 1) * frame_bytes);
        }
        return out;
      };

      struct CompactCase {
        const char* name;
        int src_frames;
        double src_fps;
        double dst_fps;
        int max_frames;
        bool expect_inplace;
      };
      constexpr CompactCase k_cases[] = {
          {"down_30_24", 60, 30.0, 24.0, 0, true},
          {"down_60_24", 96, 60.0, 24.0, 0, true},
          {"down_2997_24", 60, 30000.0 / 1001.0, 24.0, 0, true},
          {"up_12_24", 24, 12.0, 24.0, 0, false},
          {"up_23976_24_short", 48, 24000.0 / 1001.0, 24.0, 0, true},
          {"up_23976_24_dup", 1010, 24000.0 / 1001.0, 24.0, 0, false},
          {"identity_24_24", 32, 24.0, 24.0, 0, true},
          {"trunc_max1", 30, 30.0, 24.0, 1, true},
          {"trunc_lt_picked", 60, 60.0, 24.0, 10, true},
          {"trunc_up_12_24", 24, 12.0, 24.0, 10, false},
          {"zero_frames", 0, 30.0, 24.0, 0, true},
          {"one_frame_down", 1, 60.0, 24.0, 0, true},
          {"one_frame_up", 1, 12.0, 24.0, 0, true},
          {"two_frame_up", 2, 12.0, 24.0, 0, false},
      };

      for (const CompactCase& c : k_cases) {
        std::vector<int> picked = engine::media_detail::pick_clip_frames(c.src_frames, c.src_fps, c.dst_fps);
        if (c.max_frames > 0 && int(picked.size()) > c.max_frames)
          picked.resize(static_cast<std::size_t>(c.max_frames));
        const std::vector<std::uint8_t> orig_src = make_unique_frames(c.src_frames);
        const std::vector<std::uint8_t> expected = naive_resample(orig_src, picked);
        std::vector<std::uint8_t> work = orig_src;
        const std::uint8_t* orig_ptr = work.data();
        std::vector<std::uint8_t> got;
        const bool was_inplace =
            engine::media_detail::resample_clip_frames(work, c.src_frames, frame_bytes, picked, got);
        check::require(was_inplace == c.expect_inplace,
                       std::string(c.name) + ": inplace flag mismatch (got " + std::to_string(was_inplace) + ")");
        if (c.expect_inplace && !picked.empty()) {
          check::require(got.data() == orig_ptr,
                         std::string(c.name) + ": in-place compaction must allocate 0 extra resampled_bytes");
        }
        check::require(got.size() == expected.size() &&
                           Sha256::hex_of(got.data(), got.size()) == Sha256::hex_of(expected.data(), expected.size()),
                       std::string(c.name) + ": SHA-256 parity vs naive copy");
      }

      {
        const std::vector<int> up_picked = {0, 0, 1, 1};
        std::vector<std::uint8_t> aliased = make_unique_frames(2);
        const std::vector<std::uint8_t> ref = naive_resample(aliased, up_picked);
        const bool was_inplace =
            engine::media_detail::resample_clip_frames(aliased, 2, frame_bytes, up_picked, aliased);
        check::require(!was_inplace && aliased == ref, "self-aliased upsampling preserves frames");

        const std::vector<int> down_picked = {0, 2};
        std::vector<std::uint8_t> aliased_dn = make_unique_frames(3);
        const std::uint8_t* ptr = aliased_dn.data();
        const std::vector<std::uint8_t> ref_dn = naive_resample(aliased_dn, down_picked);
        const bool dn_inplace =
            engine::media_detail::resample_clip_frames(aliased_dn, 3, frame_bytes, down_picked, aliased_dn);
        check::require(dn_inplace && aliased_dn.data() == ptr && aliased_dn == ref_dn,
                       "self-aliased downsampling compacts in-place");

        std::vector<std::uint8_t> oob_src = make_unique_frames(2);
        std::vector<std::uint8_t> oob_out;
        const std::vector<int> bad_hi = {0, 2};
        const std::vector<int> bad_lo = {-1, 0};
        check::require(!check::error_of([&] {
                         (void)engine::media_detail::resample_clip_frames(oob_src, 2, frame_bytes, bad_hi, oob_out);
                       }).empty(),
                       "picked index >= source_frames throws");
        check::require(!check::error_of([&] {
                         (void)engine::media_detail::resample_clip_frames(oob_src, 2, frame_bytes, bad_lo, oob_out);
                       }).empty(),
                       "negative picked index throws");
      }

      (void)engine::require_media_tool("ffmpeg", "engine_media CFR compaction test");
      (void)engine::require_media_tool("ffprobe", "engine_media CFR compaction test");
      {
        const fs::path down_mp4 = dir / "compact_60fps_av.mp4";
        constexpr int k_src_n = 60;
        const std::vector<std::uint8_t> rgb = make_unique_frames(k_src_n);
        std::vector<float> pcm(48000 * 2);
        for (int i = 0; i < 48000; ++i) {
          const float v = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 48000.0f);
          pcm[2 * std::size_t(i)] = v;
          pcm[2 * std::size_t(i) + 1] = -v;
        }
        tela_outputs out{};
        out.frames = rgb.data();
        out.frame_count = k_src_n;
        out.width = k_w;
        out.height = k_h;
        out.audio = pcm.data();
        out.audio_samples = 48000;
        out.audio_rate = 48000;
        engine::write_clip(out, down_mp4, {0, "yuv444p", "libx264", "ultrafast"}, 60.0);

        const engine::Clip native = engine::read_clip(down_mp4, 0, 0.0);
        const engine::Clip down = engine::read_clip(down_mp4, 0, 24.0);
        const std::vector<int> picked = engine::media_detail::pick_clip_frames(native.count, native.fps, 24.0);
        const std::vector<std::uint8_t> ref = naive_resample(native.frames, picked);
        check::require(down.count == int(picked.size()) &&
                           Sha256::hex_of(down.frames.data(), down.frames.size()) ==
                               Sha256::hex_of(ref.data(), ref.size()),
                       "end-to-end 60->24 read_clip SHA-256 parity");
        check::require(down.audio_samples > 0 && rms(down.audio.data(), down.audio.size()) > 0.05,
                       "end-to-end 60->24 read_clip preserved audio");

        const engine::Clip capped = engine::read_clip(down_mp4, 10, 24.0);
        std::vector<int> capped_picked = picked;
        capped_picked.resize(10);
        const std::vector<std::uint8_t> capped_ref = naive_resample(native.frames, capped_picked);
        check::require(capped.count == 10 &&
                           Sha256::hex_of(capped.frames.data(), capped.frames.size()) ==
                               Sha256::hex_of(capped_ref.data(), capped_ref.size()),
                       "end-to-end 60->24 max_frames=10 drains tail cleanly with SHA-256 parity");

        const fs::path up_mp4 = dir / "upsample_12fps.mp4";
        constexpr int k_up_n = 24;
        const std::vector<std::uint8_t> up_rgb = make_unique_frames(k_up_n);
        tela_outputs up_out{};
        up_out.frames = up_rgb.data();
        up_out.frame_count = k_up_n;
        up_out.width = k_w;
        up_out.height = k_h;
        engine::write_clip(up_out, up_mp4, {0, "yuv444p", "libx264", "ultrafast"}, 12.0);
        const engine::Clip up_native = engine::read_clip(up_mp4, 0, 0.0);
        const engine::Clip up_24 = engine::read_clip(up_mp4, 0, 24.0);
        const std::vector<int> up_picked = engine::media_detail::pick_clip_frames(up_native.count, up_native.fps, 24.0);
        const std::vector<std::uint8_t> up_ref = naive_resample(up_native.frames, up_picked);
        check::require(up_24.count == int(up_picked.size()) && up_24.count >= 46 &&
                           Sha256::hex_of(up_24.frames.data(), up_24.frames.size()) ==
                               Sha256::hex_of(up_ref.data(), up_ref.size()),
                       "end-to-end 12->24 CFR upsampling SHA-256 parity");
      }

      {
        const auto check_size = [](int sw, int sh, const engine::ClipScale& sc, int ew, int eh, const char* msg) {
          const auto [gw, gh] = engine::resolve_decode_size(sw, sh, sc);
          check::require(gw == ew && gh == eh,
                         std::string(msg) + ": expected " + std::to_string(ew) + "x" + std::to_string(eh) + ", got " +
                             std::to_string(gw) + "x" + std::to_string(gh));
        };
        const engine::ClipScale mp023{engine::ClipScaleMode::max_megapixels, 0, 0, 0.23, "area"};
        check_size(3840, 2160, mp023, 654, 368, "4K 16:9 0.23MP");
        check_size(2880, 2160, mp023, 568, 426, "4:3 2880x2160 0.23MP");
        check_size(1919, 1079, mp023, 654, 368, "odd 1919x1079 rounds to even");
        check_size(512, 288, mp023, 512, 288, "no-upscale invariant for max_megapixels");
        check_size(4096, 64, mp023, 3928, 62, "extreme aspect 4096x64");
        const engine::ClipScale extreme_mp{engine::ClipScaleMode::max_megapixels, 0, 0, 1e-5, "area"};
        check_size(4096, 64, extreme_mp, 26, 2, "extreme aspect small MP clamps height to 2 without rounding to 0");
        const engine::ClipScale tiny_mp{engine::ClipScaleMode::max_megapixels, 0, 0, 1e-7, "area"};
        check_size(4096, 64, tiny_mp, 2, 2, "extreme aspect tiny MP clamps to 2x2");
        check_size(4, 4, tiny_mp, 2, 2, "4x4 tiny MP clamps to 2x2");
        check_size(2, 2, tiny_mp, 2, 2, "2x2 tiny MP stays 2x2");
        check_size(1, 1, tiny_mp, 1, 1, "1x1 never upscales");
        check_size(1920, 1080, {engine::ClipScaleMode::max_megapixels, 0, 0, 0.0, "area"}, 1920, 1080, "0 MP no-op");
        check_size(1920, 1080, {engine::ClipScaleMode::max_megapixels, 0, 0, -1.0, "area"}, 1920, 1080, "neg MP no-op");
        check_size(1920, 1080,
                   {engine::ClipScaleMode::max_megapixels, 0, 0, std::numeric_limits<double>::quiet_NaN(), "area"},
                   1920, 1080, "NaN MP no-op");
        check_size(1920, 1080,
                   {engine::ClipScaleMode::max_megapixels, 0, 0, std::numeric_limits<double>::infinity(), "area"}, 1920,
                   1080, "inf MP no-op");
        check_size(3840, 2160, {engine::ClipScaleMode::cover, 1024, 1024, 0.0, "lanczos"}, 1820, 1024,
                   "cover 4K->1024x1024");
        check_size(3840, 2160, {engine::ClipScaleMode::cover, 1280, 736, 0.0, "lanczos"}, 1308, 736,
                   "cover 4K->1280x736");
        check_size(640, 360, {engine::ClipScaleMode::cover, 1280, 736, 0.0, "lanczos"}, 640, 360,
                   "cover never upscales");
        check_size(3840, 2160, {engine::ClipScaleMode::exact, 1280, 736, 0.0, "bilinear"}, 1280, 736,
                   "exact downscales");
        check_size(512, 1024, {engine::ClipScaleMode::exact, 1024, 512, 0.0, "bilinear"}, 512, 512,
                   "exact downscales only larger axis");
        check_size(320, 240, {engine::ClipScaleMode::exact, 640, 480, 0.0, "bilinear"}, 320, 240,
                   "exact never upscales");
        check_size(320, 240, {engine::ClipScaleMode::exact, 0, 480, 0.0, "bilinear"}, 320, 240,
                   "exact rejects non-positive target");
      }

      {
        const std::string ffmpeg = engine::require_media_tool("ffmpeg", "engine_media VFR/NTSC tests");
        (void)engine::require_media_tool("ffprobe", "engine_media VFR/NTSC tests");

        const fs::path seg1 = dir / "vfr_seg1.mp4";
        const fs::path seg2 = dir / "vfr_seg2.mp4";
        const fs::path concat_list = dir / "vfr_list.txt";
        const fs::path vfr_mp4 = dir / "vfr_38s_av.mp4";
        run_args({ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=48:duration=1.0",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-bf", "0",
                  "-video_track_timescale", "90000", parse::utf8_from_path(seg1)});
        run_args({ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=16:duration=2.8125",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-bf", "0",
                  "-video_track_timescale", "90000", parse::utf8_from_path(seg2)});
        {
          const std::string p1 = seg1.generic_string();
          const std::string p2 = seg2.generic_string();
          std::ofstream out_list(concat_list, std::ios::binary);
          out_list << "file '" << p1 << "'\nduration 1.0\nfile '" << p2 << "'\nduration 2.8125\n";
        }
        run_args({ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", parse::utf8_from_path(concat_list),
                  "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.8125", "-map", "0:v:0", "-map",
                  "1:a:0", "-c:v", "copy", "-c:a", "aac", parse::utf8_from_path(vfr_mp4)});

        const engine::ClipProbe vfr_probe = engine::probe_clip(vfr_mp4);
        check::require(vfr_probe.is_vfr, "concat VFR MP4 must probe is_vfr=true");
        check::require(vfr_probe.r_fps > vfr_probe.fps && vfr_probe.r_fps >= 47.0,
                       "VFR probe exposes r_fps > avg fps");
        check::require(vfr_probe.duration_s >= 3.5 && vfr_probe.duration_s <= 4.1,
                       "VFR probe captures ~3.8s duration");
        check::require(vfr_probe.has_audio && vfr_probe.audio_rate == 48000, "VFR probe captures 48 kHz audio");

        const engine::Clip vfr_24 = engine::read_clip(vfr_mp4, 0, 24.0);
        check::require(vfr_24.count >= 88 && vfr_24.count <= 96,
                       "read_clip(vfr, 0, 24.0) returns ~91 frames (not ~182), got " + std::to_string(vfr_24.count));
        const double audio_dur_s = double(vfr_24.audio_samples) / double(std::max(1, vfr_24.audio_rate));
        check::require(vfr_24.audio_rate == 48000 && audio_dur_s >= 3.5 && audio_dur_s <= 4.1 &&
                           rms(vfr_24.audio.data(), vfr_24.audio.size()) > 0.05,
                       "VFR audio remains intact (~3.8s) without truncation or desync");

        const engine::Clip vfr_30 = engine::read_clip(vfr_mp4, 30, 24.0);
        check::require(vfr_30.count == 30,
                       "read_clip(vfr, 30, 24.0) returns exact max_frames=30, got " + std::to_string(vfr_30.count));

        const engine::Clip vfr_native = engine::read_clip(vfr_mp4, 0, 0.0);
        const double native_dur_s = double(vfr_native.count) / std::max(1e-6, vfr_native.fps);
        check::require(native_dur_s >= 3.5 && native_dur_s <= 4.1 && vfr_native.count < 130,
                       "read_clip(vfr, 0, 0.0) keeps ~3.8s duration without r_fps duplication");

        const engine::Clip vfr_scaled = engine::read_clip(
            vfr_mp4, 0, 24.0, {}, {engine::ClipScaleMode::max_megapixels, 0, 0, 0.002, "area"});
        check::require(vfr_scaled.count == vfr_24.count && vfr_scaled.width < 128 && vfr_scaled.height < 96 &&
                           (vfr_scaled.width % 2) == 0 && (vfr_scaled.height % 2) == 0,
                       "VFR single -vf chain combines fps and scale cleanly");

        engine::VideoReader vfr_reader(vfr_mp4);
        std::vector<std::uint8_t> vr_frame(os::checked_rgb_bytes(1, vfr_reader.height(), vfr_reader.width()));
        int vr_count = 0;
        while (vfr_reader.read_frame(vr_frame.data())) ++vr_count;
        check::require(std::abs(vr_count - vfr_native.count) <= 2 && vr_count < 130,
                       "VideoReader VFR frame count matches native avg-fps count, got " + std::to_string(vr_count));

        const fs::path ntsc_23976 = dir / "cfr_24000_1001.mp4";
        const fs::path ntsc_2997 = dir / "cfr_30000_1001.mp4";
        run_args({ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=24000/1001:duration=1.0",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", parse::utf8_from_path(ntsc_23976)});
        run_args({ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30000/1001:duration=1.0",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", parse::utf8_from_path(ntsc_2997)});
        const engine::ClipProbe p_23976 = engine::probe_clip(ntsc_23976);
        const engine::ClipProbe p_2997 = engine::probe_clip(ntsc_2997);
        check::require(!p_23976.is_vfr && p_23976.fps > 23.9 && p_23976.fps < 24.0,
                       "24000/1001 CFR probes is_vfr=false");
        check::require(!p_2997.is_vfr && p_2997.fps > 29.9 && p_2997.fps < 30.0,
                       "30000/1001 CFR probes is_vfr=false");

        const std::string missing_avg_raw =
            "[STREAM]\r\n"
            "codec_type=video\r\n"
            "codec_name=h264\r\n"
            "width=320\r\n"
            "height=240\r\n"
            "avg_frame_rate=0/0\r\n"
            "r_frame_rate=30/1\r\n"
            "duration=N/A\r\n"
            "nb_frames=N/A\r\n"
            "[/STREAM]\r\n"
            "[FORMAT]\r\n"
            "duration=4.500000\r\n"
            "[/FORMAT]\r\n";
        const engine::ClipProbe p_no_avg = engine::media_detail::parse_clip_probe(missing_avg_raw, "missing_avg");
        check::require(p_no_avg.is_vfr && !p_no_avg.has_avg_fps &&
                           std::abs(p_no_avg.fps - 30.0) < 1e-6 && std::abs(p_no_avg.duration_s - 4.5) < 1e-6,
                       "avg_frame_rate=0/0 probes is_vfr=true with CRLF stripping and format duration fallback");
      }

      {
        const fs::path big_png = dir / "scale_320x240.png";
        const fs::path big_mp4 = dir / "scale_320x240.mp4";
        constexpr int k_bw = 320, k_bh = 240, k_bf = 8;
        std::vector<std::uint8_t> img_rgb(os::checked_rgb_bytes(1, k_bh, k_bw), 255u);
        for (int y = 0; y < k_bh; ++y) {
          for (int x = 0; x < k_bw / 2; ++x) {
            const std::size_t off = (std::size_t(y) * k_bw + x) * 3;
            img_rgb[off + 0] = 0;
            img_rgb[off + 1] = 0;
            img_rgb[off + 2] = 0;
          }
        }
        engine::write_png(img_rgb.data(), k_bw, k_bh, big_png);
        std::vector<std::uint8_t> vid_rgb(os::checked_rgb_bytes(k_bf, k_bh, k_bw));
        for (int f = 0; f < k_bf; ++f)
          std::memcpy(vid_rgb.data() + std::size_t(f) * img_rgb.size(), img_rgb.data(), img_rgb.size());
        tela_outputs vout{};
        vout.frames = vid_rgb.data();
        vout.frame_count = k_bf;
        vout.width = k_bw;
        vout.height = k_bh;
        engine::write_clip(vout, big_mp4, {16, "yuv420p", "libx264", "ultrafast"}, 24.0);

        const engine::MaskSpec img_mask{.path = big_png};
        const std::vector<float> m_img = engine::inpaint::load_mask(img_mask, 1, 48, 64);
        check::require(m_img.size() == 64u * 48u && m_img[24u * 64u + 4u] < 0.05f && m_img[24u * 64u + 60u] > 0.95f,
                       "load_mask image exact bilinear downscale preserves mask polarity");
        const engine::MaskSpec vid_mask{.path = big_mp4};
        const std::vector<float> m_vid = engine::inpaint::load_mask(vid_mask, 4, 48, 64, 24.0);
        check::require(m_vid.size() == 4u * 64u * 48u && m_vid[24u * 64u + 4u] < 0.05f &&
                           m_vid[24u * 64u + 60u] > 0.95f,
                       "load_mask video exact bilinear downscale preserves mask polarity");

        const engine::ClipScale cover_scale{engine::ClipScaleMode::cover, 128, 96, 0.0, "lanczos"};
        const engine::inpaint::CanvasMedia cm_img = engine::inpaint::load_canvas(big_png, 1, 24.0, cover_scale);
        const engine::inpaint::CanvasMedia cm_vid = engine::inpaint::load_canvas(big_mp4, 4, 24.0, cover_scale);
        check::require(cm_img.width == 128 && cm_img.height == 96 && cm_img.count == 1,
                       "load_canvas image honors ClipScale cover");
        check::require(cm_vid.width == 128 && cm_vid.height == 96 && cm_vid.count == 4,
                       "load_canvas video honors ClipScale cover");

        const engine::ControlFrames cf_img = engine::load_control_frames(big_png, 3, 64, 64, 24.0);
        const engine::ControlFrames cf_vid = engine::load_control_frames(big_mp4, 4, 64, 64, 24.0);
        check::require(cf_img.width == 64 && cf_img.height == 64 && cf_img.frames == 3 &&
                           cf_img.src_width < k_bw && cf_img.src_height < k_bh,
                       "load_control_frames image downscales at decode time via cover");
        check::require(cf_vid.width == 64 && cf_vid.height == 64 && cf_vid.frames == 4 &&
                           cf_vid.src_width < k_bw && cf_vid.src_height < k_bh,
                       "load_control_frames video downscales at decode time via cover");
      }
    }
  });
}
