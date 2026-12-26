#include "engine/media.h"
#include "engine/media/internal.h"
#include "gpu/profile.h"
#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::engine {

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

constexpr std::array<std::string_view, 10> k_x264_presets = {
    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"};
constexpr std::array<std::string_view, 7> k_nvenc_presets = {"p1", "p2", "p3", "p4", "p5", "p6", "p7"};

template <std::size_t N>
bool contains_sv(const std::array<std::string_view, N>& table, std::string_view value) noexcept {
  return std::find(table.begin(), table.end(), value) != table.end();
}

std::string map_preset_for_codec(std::string_view preset, std::string_view resolved_codec) {
  if (resolved_codec == "h264_nvenc") {
    if (preset.empty()) return "p4";
    if (contains_sv(k_nvenc_presets, preset)) return std::string(preset);
    if (preset == "ultrafast" || preset == "superfast") return "p1";
    if (preset == "veryfast") return "p2";
    if (preset == "faster" || preset == "fast") return "p3";
    if (preset == "medium") return "p4";
    if (preset == "slow") return "p5";
    if (preset == "slower") return "p6";
    return "p7";
  }
  if (preset.empty()) return {};
  if (contains_sv(k_x264_presets, preset)) return std::string(preset);
  if (preset == "p1") return "ultrafast";
  if (preset == "p2") return "veryfast";
  if (preset == "p3") return "fast";
  if (preset == "p4") return "medium";
  if (preset == "p5") return "slow";
  if (preset == "p6") return "slower";
  return "veryslow";
}

bool ffmpeg_has_encoder(const std::string& ffmpeg_bin, std::string_view encoder) {
  static std::mutex mu;
  static std::unordered_map<std::string, bool> cache;
  const std::string key = ffmpeg_bin + "|" + std::string(encoder);
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
  }
  bool found = false;
  try {
    os::Process proc({ffmpeg_bin, "-hide_banner", "-v", "error", "-encoders"}, false, true);
    const std::vector<std::uint8_t> raw = proc.read_all();
    const int rc = proc.finish();
    if (rc == 0) {
      std::istringstream in(std::string(raw.begin(), raw.end()));
      std::string line;
      while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string flags, name;
        if ((ls >> flags >> name) && name == encoder) {
          found = true;
          break;
        }
      }
    }
  } catch (...) {
    found = false;
  }
  std::lock_guard<std::mutex> lk(mu);
  cache[key] = found;
  return found;
}

void append_video_codec_args(Args& args, const VideoEncodeOptions& encode, std::string_view resolved_codec,
                             bool add_faststart) {
  const std::string color_vf =
      "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=" + encode.pix_fmt +
      ",setparams=colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1:range=tv";
  const std::string preset = map_preset_for_codec(encode.preset, resolved_codec);
  args.insert(args.end(), {"-vf", color_vf});
  if (resolved_codec == "h264_nvenc") {
    args.insert(args.end(), {"-c:v", "h264_nvenc", "-preset", preset});
    if (encode.crf == 0) args.insert(args.end(), {"-tune", "lossless", "-rc", "constqp", "-qp", "0"});
    else args.insert(args.end(), {"-rc", "vbr", "-cq", std::to_string(encode.crf), "-b:v", "0"});
    if (encode.pix_fmt == "yuv444p") args.insert(args.end(), {"-profile:v", "high444p"});
  } else {
    args.insert(args.end(), {"-c:v", "libx264"});
    if (!preset.empty()) args.insert(args.end(), {"-preset", preset});
    args.insert(args.end(), {"-crf", std::to_string(encode.crf)});
  }
  args.insert(args.end(), {"-pix_fmt", encode.pix_fmt, "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "iec61966-2-1", "-color_range", "tv"});
  if (add_faststart) args.insert(args.end(), {"-movflags", "+faststart"});
}

struct NvencProbeKey {
  std::string ffmpeg_bin;
  std::string pix_fmt;
  bool lossless = false;
  std::string preset;
  int width = 0;
  int height = 0;
  bool operator==(const NvencProbeKey&) const = default;
};

struct NvencProbeKeyHash {
  std::size_t operator()(const NvencProbeKey& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.ffmpeg_bin);
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(std::hash<std::string>{}(k.pix_fmt));
    mix(std::hash<bool>{}(k.lossless));
    mix(std::hash<std::string>{}(k.preset));
    mix(std::hash<int>{}(k.width));
    mix(std::hash<int>{}(k.height));
    return h;
  }
};

bool probe_nvenc_1frame(const std::string& ffmpeg_bin, const VideoEncodeOptions& encode, int width, int height,
                        const std::atomic<bool>* cancel) {
  constexpr std::size_t k_max_probe_cache = 64;
  static std::mutex mu;
  static std::unordered_map<NvencProbeKey, bool, NvencProbeKeyHash> cache;
  static std::deque<NvencProbeKey> order;

  const std::string preset = map_preset_for_codec(encode.preset, "h264_nvenc");
  const NvencProbeKey key{ffmpeg_bin, encode.pix_fmt, encode.crf == 0, preset, width, height};
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
  }

  if (cancel && cancel->load(std::memory_order_acquire)) fail("cancelled");
  bool ok = false;
  try {
    Args args = {ffmpeg_bin, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                 std::to_string(width) + "x" + std::to_string(height), "-r", "24", "-i", "-", "-frames:v", "1"};
    append_video_codec_args(args, encode, "h264_nvenc", false);
    args.insert(args.end(), {"-f", "null", "-"});

    os::Process proc(args, true, false, false, true);
    const std::size_t frame_bytes = os::checked_rgb_bytes(1, height, width);
    constexpr std::size_t k_zero_chunk = std::size_t(1) << 20;
    static const std::vector<std::uint8_t> zeros(k_zero_chunk, 0);
    for (std::size_t sent = 0; sent < frame_bytes;) {
      const std::size_t chunk = std::min(frame_bytes - sent, k_zero_chunk);
      proc.write_all(zeros.data(), chunk, cancel);
      sent += chunk;
    }
    ok = (proc.finish(0, cancel) == 0);
  } catch (...) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw;
    ok = false;
  }
  if (cancel && cancel->load(std::memory_order_acquire)) fail("cancelled");

  std::lock_guard<std::mutex> lk(mu);
  if (cache.find(key) == cache.end()) {
    while (cache.size() >= k_max_probe_cache && !order.empty()) {
      cache.erase(order.front());
      order.pop_front();
    }
    order.push_back(key);
  }
  cache[key] = ok;
  return ok;
}

std::string resolve_video_codec(const std::string& ffmpeg_bin, const VideoEncodeOptions& encode, int width, int height,
                                const std::atomic<bool>* cancel) {
  if (encode.codec != "auto") return encode.codec;
  constexpr int k_nvenc_max_dim = 4096;
  if (width > k_nvenc_max_dim || height > k_nvenc_max_dim) {
    perf::state().note("nvenc_fallback", "h264_nvenc_dim_exceeds_4096");
    return "libx264";
  }
  if (!ffmpeg_has_encoder(ffmpeg_bin, "h264_nvenc")) return "libx264";
  if (probe_nvenc_1frame(ffmpeg_bin, encode, width, height, cancel)) return "h264_nvenc";
  perf::state().note("nvenc_fallback", "h264_nvenc_failed");
  return "libx264";
}

bool audio_copy_compatible(std::string_view ext_lower, std::string_view audio_codec_lower) noexcept {
  if (audio_codec_lower.empty()) return false;
  if (ext_lower == ".mkv") return true;
  if (ext_lower == ".webm") return audio_codec_lower == "opus" || audio_codec_lower == "vorbis";
  if (ext_lower == ".mp4" || ext_lower == ".mov" || ext_lower == ".m4v") {
    return audio_codec_lower == "aac" || audio_codec_lower == "mp3" || audio_codec_lower == "alac" ||
           audio_codec_lower == "ac3" || audio_codec_lower == "eac3" || audio_codec_lower == "opus";
  }
  return false;
}

std::string format_fps_arg(double fps, int fps_num, int fps_den) {
  if (fps_num > 0 && fps_den > 0) return std::to_string(fps_num) + "/" + std::to_string(fps_den);
  if (std::abs(fps - std::round(fps)) < 1e-6) return std::to_string(static_cast<long long>(std::llround(fps)));
  return std::format("{:.6g}", fps);
}

double rational_duration_s(int frames, double fps, int fps_num, int fps_den) noexcept {
  if (fps_num > 0 && fps_den > 0) return (double(frames) * double(fps_den)) / double(fps_num);
  return double(frames) / fps;
}

bool wants_faststart(std::string_view ext_lower) noexcept {
  return ext_lower.empty() || ext_lower == ".mp4" || ext_lower == ".mov" || ext_lower == ".m4v";
}

}

namespace media_detail {

std::string unique_tmp_tag() {
  static std::atomic<std::uint64_t> seq{0};
  const std::uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
  return ".tela.tmp." + std::to_string(os::process_id()) + "." + std::to_string(id);
}

}

namespace {

fs::path make_temp_media_path(const fs::path& out, std::string_view forced_ext = {}) {
  const fs::path parent = out.parent_path();
  const std::string ext_raw = forced_ext.empty() ? parse::utf8_from_path(out.extension()) : std::string(forced_ext);
  const std::string ext = ext_raw.empty() ? std::string(".mp4") : ext_raw;
  const fs::path leaf = parse::path_from_utf8(media_detail::unique_tmp_tag() + ext);
  return parent.empty() ? leaf : (parent / leaf);
}

}

MemoryFrameSource::MemoryFrameSource(const std::uint8_t* rgb, int frames, int width, int height, double fps,
                                     int fps_num, int fps_den)
    : rgb_(rgb), frames_(frames), width_(width), height_(height), fps_(fps), fps_num_(fps_num), fps_den_(fps_den) {
  if (!rgb || frames <= 0 || width <= 0 || height <= 0)
    fail("MemoryFrameSource: invalid frame buffer or dimensions");
  frame_bytes_ = os::checked_rgb_bytes(1, height, width);
}

bool MemoryFrameSource::read_frame(std::uint8_t* dst_rgb) {
  if (!dst_rgb) fail("MemoryFrameSource::read_frame: null destination");
  if (cursor_ >= frames_) return false;
  std::memcpy(dst_rgb, rgb_ + std::size_t(cursor_) * frame_bytes_, frame_bytes_);
  ++cursor_;
  return true;
}

void MemoryFrameSink::open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio, int,
                           int) {
  if (width <= 0 || height <= 0 || expected_frames < 0) fail("MemoryFrameSink::open: invalid dimensions");
  width_ = width, height_ = height, expected_frames_ = expected_frames, fps_ = fps > 0.0 ? fps : 24.0;
  frame_bytes_ = os::checked_rgb_bytes(1, height, width);
  frames_.clear(), frames_written_ = 0, audio_.clear(), audio_rate_ = 0;
  if (expected_frames > 0) {
    const std::size_t total = os::checked_rgb_bytes(expected_frames, height, width);
    gpu::require_host_memory(total, "frame buffer");
    frames_.reserve(total);
  }
  if (audio.kind == AudioSourceKind::pcm_f32 && audio.pcm.pcm && audio.pcm.samples > 0 && audio.pcm.rate > 0) {
    audio_.assign(audio.pcm.pcm, audio.pcm.pcm + std::size_t(audio.pcm.samples) * 2u);
    audio_rate_ = audio.pcm.rate;
  }
  open_ = true, finished_ = false;
}
void MemoryFrameSink::write_frame(const std::uint8_t* rgb) {
  if (finished_) fail("MemoryFrameSink::write_frame: sink is already finished");
  if (!open_) fail("MemoryFrameSink::write_frame: sink is not open");
  if (!rgb) fail("MemoryFrameSink::write_frame: null RGB frame");
  if (frames_.size() + frame_bytes_ > frames_.capacity()) gpu::require_host_memory(frames_.size() + frame_bytes_, "frame buffer");
  frames_.insert(frames_.end(), rgb, rgb + frame_bytes_);
  ++frames_written_;
}

void MemoryFrameSink::finish() {
  if (finished_) return;
  if (!open_) fail("MemoryFrameSink::finish: sink was never opened");
  open_ = false;
  finished_ = true;
}

SpillFrameSource::SpillFrameSource(std::span<const SpillRange> ranges, int frames, int width, int height, double fps)
    : ranges_(ranges.begin(), ranges.end()),
      frames_(frames),
      width_(width),
      height_(height),
      fps_(fps),
      frame_bytes_(os::checked_rgb_bytes(1, height, width)) {}

bool SpillFrameSource::read_frame(std::uint8_t* dst_rgb) {
  if (!dst_rgb) fail("SpillFrameSource::read_frame: null destination");
  if (cursor_ >= frames_) return false;
  const bool per_frame = ranges_.size() == static_cast<std::size_t>(frames_);
  const SpillRange& r = per_frame ? ranges_[static_cast<std::size_t>(cursor_)] : ranges_[0];
  r.file->read_cached(r.file_offset + (per_frame ? 0 : std::size_t(cursor_) * frame_bytes_), dst_rgb, frame_bytes_);
  ++cursor_;
  return true;
}

SpillFrameSink::SpillFrameSink(fs::path spill_root) : spill_root_(std::move(spill_root)) {}

void SpillFrameSink::open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio, int,
                          int) {
  if (width <= 0 || height <= 0 || expected_frames < 0) fail("SpillFrameSink::open: invalid dimensions");
  width_ = width, height_ = height, fps_ = fps > 0.0 ? fps : 24.0;
  frame_bytes_ = os::checked_rgb_bytes(1, height, width);
  const std::size_t est = expected_frames > 0 ? os::checked_rgb_bytes(expected_frames, height, width) : frame_bytes_;
  session_ = SpillSession::open(spill_root_, vram::sat_add(est, std::size_t(64) << 20));
  ranges_.clear();
  if (expected_frames > 0) ranges_.reserve(static_cast<std::size_t>(expected_frames));
  audio_.clear(), audio_rate_ = 0;
  if (audio.kind == AudioSourceKind::pcm_f32 && audio.pcm.pcm && audio.pcm.samples > 0 && audio.pcm.rate > 0) {
    audio_.assign(audio.pcm.pcm, audio.pcm.pcm + std::size_t(audio.pcm.samples) * 2u);
    audio_rate_ = audio.pcm.rate;
  }
  open_ = true;
  finished_ = false;
}

void SpillFrameSink::write_frame(const std::uint8_t* rgb) {
  if (finished_) fail("SpillFrameSink::write_frame: sink is already finished");
  if (!open_ || !session_) fail("SpillFrameSink::write_frame: sink is not open");
  if (!rgb) fail("SpillFrameSink::write_frame: null RGB frame");
  ranges_.push_back(session_->write_host(reinterpret_cast<const std::byte*>(rgb), frame_bytes_));
}

void SpillFrameSink::finish() {
  if (finished_) return;
  if (!open_) fail("SpillFrameSink::finish: sink was never opened");
  open_ = false;
  finished_ = true;
}

void AudioAttachSink::open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio,
                           int fps_num, int fps_den) {
  VideoAudioSource eff = audio;
  if (eff.kind == AudioSourceKind::none && audio_.pcm && audio_.samples > 0 && audio_.rate > 0) {
    eff.kind = AudioSourceKind::pcm_f32;
    eff.pcm = audio_;
  }
  inner_.open(width, height, expected_frames, fps, eff, fps_num, fps_den);
}

VideoReader::VideoReader(fs::path path, const std::atomic<bool>* cancel)
    : path_(std::move(path)), cancel_(cancel) {
  probe_ = probe_clip(path_);
  frame_bytes_ = os::checked_rgb_bytes(1, probe_.height, probe_.width);
  ffmpeg_bin_ = require_media_tool("ffmpeg", "reading " + parse::utf8_from_path(path_));
  spawn();
}

VideoReader::~VideoReader() noexcept { close(); }

VideoReader::VideoReader(VideoReader&& other) noexcept
    : path_(std::move(other.path_)),
      ffmpeg_bin_(std::move(other.ffmpeg_bin_)),
      probe_(std::move(other.probe_)),
      frame_bytes_(std::exchange(other.frame_bytes_, 0)),
      cancel_(std::exchange(other.cancel_, nullptr)),
      proc_(std::move(other.proc_)),
      open_(std::exchange(other.open_, false)),
      eof_(std::exchange(other.eof_, false)) {}

VideoReader& VideoReader::operator=(VideoReader&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    ffmpeg_bin_ = std::move(other.ffmpeg_bin_);
    probe_ = std::move(other.probe_);
    frame_bytes_ = std::exchange(other.frame_bytes_, 0);
    cancel_ = std::exchange(other.cancel_, nullptr);
    proc_ = std::move(other.proc_);
    open_ = std::exchange(other.open_, false);
    eof_ = std::exchange(other.eof_, false);
  }
  return *this;
}

int VideoReader::frame_count() const noexcept {
  if (probe_.nb_frames <= 0 || probe_.nb_frames > std::numeric_limits<int>::max()) return 0;
  return static_cast<int>(probe_.nb_frames);
}

void VideoReader::spawn() {
  const Args args = {ffmpeg_bin_, "-v", "error", "-nostdin", "-i", parse::utf8_from_path(path_),
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"};
  proc_ = os::Process(args, false, true, false, true);
  open_ = true;
  eof_ = false;
}

bool VideoReader::read_frame(std::uint8_t* dst_rgb) {
  if (!dst_rgb) fail("VideoReader::read_frame: null destination");
  if (eof_) return false;
  if (!open_) fail("VideoReader::read_frame: reader is closed");
  try {
    if (proc_.read_exact(dst_rgb, frame_bytes_, cancel_)) return true;
  } catch (const std::exception& e) {
    proc_.terminate();
    open_ = false;
    const std::string tail = std::string(parse::trim(proc_.stderr_tail()));
    fail(parse::utf8_from_path(path_) + ": " + e.what() + (tail.empty() ? "" : (": " + tail)));
  }
  const int rc = proc_.finish(0, cancel_);
  open_ = false;
  eof_ = true;
  if (rc != 0) {
    const std::string tail = std::string(parse::trim(proc_.stderr_tail()));
    fail(parse::utf8_from_path(path_) + ": ffmpeg failed (status " + std::to_string(rc) + ")" +
         (tail.empty() ? "" : (": " + tail)));
  }
  return false;
}

void VideoReader::reset() {
  close();
  spawn();
}

void VideoReader::close() noexcept {
  proc_.terminate();
  open_ = false;
}

VideoWriter::VideoWriter(fs::path output_path, VideoWriterOptions opts)
    : output_path_(std::move(output_path)), opts_(std::move(opts)) {
  if (output_path_.empty()) fail("VideoWriter: empty output path");
  validate_video_encode(opts_.encode);
}

VideoWriter::~VideoWriter() noexcept { abort(); }

VideoWriter::VideoWriter(VideoWriter&& other) noexcept
    : output_path_(std::move(other.output_path_)),
      opts_(std::move(other.opts_)),
      tmp_out_(std::move(other.tmp_out_)),
      tmp_audio_(std::move(other.tmp_audio_)),
      ffmpeg_bin_(std::move(other.ffmpeg_bin_)),
      resolved_codec_(std::move(other.resolved_codec_)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      expected_frames_(std::exchange(other.expected_frames_, 0)),
      fps_(std::exchange(other.fps_, 0.0)),
      fps_num_(std::exchange(other.fps_num_, 0)),
      fps_den_(std::exchange(other.fps_den_, 0)),
      frame_bytes_(std::exchange(other.frame_bytes_, 0)),
      frames_written_(std::exchange(other.frames_written_, 0)),
      proc_(std::move(other.proc_)),
      last_frame_rgb_(std::move(other.last_frame_rgb_)),
      has_audio_(std::exchange(other.has_audio_, false)),
      has_last_frame_(std::exchange(other.has_last_frame_, false)),
      open_(std::exchange(other.open_, false)),
      finished_(std::exchange(other.finished_, false)) {}

VideoWriter& VideoWriter::operator=(VideoWriter&& other) noexcept {
  if (this != &other) {
    abort();
    output_path_ = std::move(other.output_path_);
    opts_ = std::move(other.opts_);
    tmp_out_ = std::move(other.tmp_out_);
    tmp_audio_ = std::move(other.tmp_audio_);
    ffmpeg_bin_ = std::move(other.ffmpeg_bin_);
    resolved_codec_ = std::move(other.resolved_codec_);
    width_ = std::exchange(other.width_, 0);
    height_ = std::exchange(other.height_, 0);
    expected_frames_ = std::exchange(other.expected_frames_, 0);
    fps_ = std::exchange(other.fps_, 0.0);
    fps_num_ = std::exchange(other.fps_num_, 0);
    fps_den_ = std::exchange(other.fps_den_, 0);
    frame_bytes_ = std::exchange(other.frame_bytes_, 0);
    frames_written_ = std::exchange(other.frames_written_, 0);
    proc_ = std::move(other.proc_);
    last_frame_rgb_ = std::move(other.last_frame_rgb_);
    has_audio_ = std::exchange(other.has_audio_, false);
    has_last_frame_ = std::exchange(other.has_last_frame_, false);
    open_ = std::exchange(other.open_, false);
    finished_ = std::exchange(other.finished_, false);
  }
  return *this;
}

void VideoWriter::cleanup_temps() noexcept {
  std::error_code ec;
  if (!tmp_out_.empty()) {
    fs::remove(tmp_out_, ec);
    tmp_out_.clear();
  }
  if (!tmp_audio_.empty()) {
    fs::remove(tmp_audio_, ec);
    tmp_audio_.clear();
  }
}

void VideoWriter::abort() noexcept {
  proc_.terminate();
  open_ = false;
  if (!finished_) cleanup_temps();
}

void VideoWriter::open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio,
                       int fps_num, int fps_den) {
  if (open_ || finished_) fail("VideoWriter::open: writer already opened");
  if (!std::isfinite(fps) || fps <= 0.0) fail("fps must be positive and finite");
  if (width <= 0 || height <= 0 || width % 2 || height % 2)
    fail("the frames must be a positive, even size to encode as h264");

  const fs::path parent = output_path_.parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    if (!fs::exists(parent, ec)) {
      fs::create_directories(parent, ec);
      if (ec) fail("cannot create output directory " + parse::utf8_from_path(parent) + ": " + ec.message());
    } else if (!fs::is_directory(parent, ec)) {
      fail("output parent path is not a directory: " + parse::utf8_from_path(parent));
    }
  }

  frame_bytes_ = os::checked_rgb_bytes(1, height, width);
  width_ = width;
  height_ = height;
  expected_frames_ = expected_frames;
  fps_ = fps;
  fps_num_ = fps_num;
  fps_den_ = fps_den;
  frames_written_ = 0;
  has_audio_ = false;
  has_last_frame_ = false;
  if (!opts_.save_last_frame_png.empty()) last_frame_rgb_.resize(frame_bytes_);

  ffmpeg_bin_ = require_media_tool("ffmpeg", "encoding " + parse::utf8_from_path(output_path_));
  resolved_codec_ = resolve_video_codec(ffmpeg_bin_, opts_.encode, width, height, opts_.cancel);

  const std::string ext_low = parse::ascii_lower(parse::utf8_from_path(output_path_.extension()));
  tmp_out_ = make_temp_media_path(output_path_);

  const VideoAudioSource& eff_audio =
      (audio.kind != AudioSourceKind::none) ? audio : opts_.default_audio;

  const std::string fps_str = format_fps_arg(fps, fps_num, fps_den);
  Args args = {ffmpeg_bin_, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               std::to_string(width) + "x" + std::to_string(height), "-r", fps_str, "-i", "-"};

  const bool has_expected_dur = expected_frames > 0;
  const double expected_dur_s = has_expected_dur ? rational_duration_s(expected_frames, fps, fps_num, fps_den) : 0.0;

  try {
    if (eff_audio.kind == AudioSourceKind::pcm_f32 && eff_audio.pcm.pcm && eff_audio.pcm.samples > 0 &&
        eff_audio.pcm.rate > 0) {
      has_audio_ = true;
      tmp_audio_ = make_temp_media_path(output_path_, ".f32");
      const std::size_t audio_bytes = std::size_t(eff_audio.pcm.samples) * 2 * sizeof(float);
      std::FILE* fp = os::open_file_write(tmp_audio_);
      const bool ok = fp != nullptr && std::fwrite(eff_audio.pcm.pcm, 1, audio_bytes, fp) == audio_bytes;
      const bool closed = fp == nullptr || std::fclose(fp) == 0;
      if (!ok || !closed) fail("cannot write " + parse::utf8_from_path(tmp_audio_));
      args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(eff_audio.pcm.rate), "-ac", "2"});
      const double pcm_dur_s = double(eff_audio.pcm.samples) / double(eff_audio.pcm.rate);
      if (has_expected_dur && pcm_dur_s > expected_dur_s) {
        args.insert(args.end(), {"-t", std::format("{:.6f}", expected_dur_s)});
      }
      args.insert(args.end(), {"-i", parse::utf8_from_path(tmp_audio_), "-map", "0:v:0", "-map", "1:a:0", "-c:a",
                               ext_low == ".webm" ? "libopus" : "aac", "-b:a", "192k"});
    } else if (eff_audio.kind == AudioSourceKind::copy_from_file && !eff_audio.src_file.empty()) {
      has_audio_ = true;
      if (has_expected_dur) {
        args.insert(args.end(), {"-t", std::format("{:.6f}", expected_dur_s)});
      }
      args.insert(args.end(), {"-i", parse::utf8_from_path(eff_audio.src_file), "-map", "0:v:0", "-map", "1:a:0"});
      if (audio_copy_compatible(ext_low, parse::ascii_lower(eff_audio.src_codec))) {
        args.insert(args.end(), {"-c:a", "copy"});
      } else {
        args.insert(args.end(), {"-c:a", ext_low == ".webm" ? "libopus" : "aac", "-b:a", "192k"});
      }
    }

    append_video_codec_args(args, opts_.encode, resolved_codec_, wants_faststart(ext_low));
    if (!opts_.metadata_comment.empty())
      args.insert(args.end(), {"-metadata", "comment=" + opts_.metadata_comment});
    args.push_back(parse::utf8_from_path(tmp_out_));

    proc_ = os::Process(args, true, false, false, true);
    open_ = true;
  } catch (...) {
    abort();
    throw;
  }
}

void VideoWriter::write_frame(const std::uint8_t* rgb) {
  if (!open_) fail("VideoWriter::write_frame: writer is not open");
  if (!rgb) fail("VideoWriter::write_frame: null RGB frame");
  try {
    proc_.write_all(rgb, frame_bytes_, opts_.cancel);
  } catch (const std::exception& e) {
    proc_.terminate();
    open_ = false;
    const std::string tail = std::string(parse::trim(proc_.stderr_tail()));
    cleanup_temps();
    fail(parse::utf8_from_path(output_path_) + ": " + e.what() + (tail.empty() ? "" : (": " + tail)));
  }
  if (!last_frame_rgb_.empty()) {
    std::memcpy(last_frame_rgb_.data(), rgb, frame_bytes_);
    has_last_frame_ = true;
  }
  ++frames_written_;
}

void VideoWriter::finish() {
  if (finished_) return;
  if (!open_) fail("VideoWriter::finish: writer was never opened");
  if (frames_written_ <= 0) {
    abort();
    fail("VideoWriter::finish: no frames were written for " + parse::utf8_from_path(output_path_));
  }
  open_ = false;
  int rc = -1;
  try {
    proc_.close_stdin();
    rc = proc_.finish(0, opts_.cancel);
  } catch (const std::exception& e) {
    const std::string tail = std::string(parse::trim(proc_.stderr_tail()));
    abort();
    fail(parse::utf8_from_path(output_path_) + ": " + e.what() + (tail.empty() ? "" : (": " + tail)));
  }
  if (rc != 0) {
    const std::string tail = std::string(parse::trim(proc_.stderr_tail()));
    cleanup_temps();
    fail("ffmpeg failed (status " + std::to_string(rc) + ")" + (tail.empty() ? "" : (": " + tail)));
  }
  if (has_audio_ && (expected_frames_ <= 0 || frames_written_ < expected_frames_)) {
    const double actual_dur_s = rational_duration_s(frames_written_, fps_, fps_num_, fps_den_);
    const std::string ext_low = parse::ascii_lower(parse::utf8_from_path(output_path_.extension()));
    const fs::path tmp_trim = make_temp_media_path(output_path_);
    Args trim_args = {ffmpeg_bin_, "-v", "error", "-y", "-i", parse::utf8_from_path(tmp_out_), "-map", "0", "-c",
                      "copy", "-t", std::format("{:.6f}", actual_dur_s)};
    if (wants_faststart(ext_low)) trim_args.insert(trim_args.end(), {"-movflags", "+faststart"});
    trim_args.push_back(parse::utf8_from_path(tmp_trim));
    int trim_rc = -1;
    std::string trim_tail;
    try {
      os::Process trim_proc(trim_args, false, false, false, true);
      trim_rc = trim_proc.finish(0, opts_.cancel);
      trim_tail = std::string(parse::trim(trim_proc.stderr_tail()));
    } catch (const std::exception& e) {
      std::error_code ec;
      fs::remove(tmp_trim, ec);
      cleanup_temps();
      fail(parse::utf8_from_path(output_path_) + ": " + e.what());
    }
    if (trim_rc != 0) {
      std::error_code ec;
      fs::remove(tmp_trim, ec);
      cleanup_temps();
      fail("ffmpeg trim failed (status " + std::to_string(trim_rc) + ")" +
           (trim_tail.empty() ? "" : (": " + trim_tail)));
    }
    std::error_code ec;
    fs::remove(tmp_out_, ec);
    tmp_out_ = tmp_trim;
  }
  try {
    os::atomic_replace(tmp_out_, output_path_);
    tmp_out_.clear();
  } catch (...) {
    cleanup_temps();
    throw;
  }
  cleanup_temps();
  if (!opts_.save_last_frame_png.empty() && has_last_frame_) {
    write_png(last_frame_rgb_.data(), width_, height_, opts_.save_last_frame_png);
  }
  finished_ = true;
}

void validate_video_encode(const VideoEncodeOptions& opt) {
  if (opt.crf < 0 || opt.crf > 51)
    fail("crf must be in 0..51 (0 = lossless), got " + std::to_string(opt.crf));
  if (opt.pix_fmt != "yuv420p" && opt.pix_fmt != "yuv444p")
    fail("pix-fmt must be yuv420p or yuv444p, got '" + opt.pix_fmt + "'");
  if (opt.codec != "libx264" && opt.codec != "h264_nvenc" && opt.codec != "auto")
    fail("video-codec must be libx264, h264_nvenc, or auto, got '" + opt.codec + "'");
  if (!opt.preset.empty()) {
    const bool valid =
        opt.codec == "libx264" ? contains_sv(k_x264_presets, opt.preset)
        : opt.codec == "h264_nvenc" ? contains_sv(k_nvenc_presets, opt.preset)
                                    : (contains_sv(k_x264_presets, opt.preset) || contains_sv(k_nvenc_presets, opt.preset));
    if (!valid)
      fail("video-preset '" + opt.preset + "' is not valid for video-codec '" + opt.codec + "'");
  }
}

int default_video_crf() {
  const std::string env = os::env_var("TELA_CRF");
  if (env.empty()) return k_default_video_crf;
  int crf = 0;
  const auto [stop, ec] = std::from_chars(env.data(), env.data() + env.size(), crf);
  if (ec != std::errc{} || stop != env.data() + env.size() || crf < 0 || crf > 51)
    fail("TELA_CRF must be an integer in 0..51, got '" + env + "'");
  return crf;
}

std::string default_video_codec() {
  const std::string env = parse::ascii_lower(os::env_var("TELA_VIDEO_CODEC"));
  if (env.empty()) return std::string(k_default_video_codec);
  if (env != "libx264" && env != "h264_nvenc" && env != "auto")
    fail("TELA_VIDEO_CODEC must be libx264, h264_nvenc, or auto, got '" + env + "'");
  return env;
}

std::string default_video_preset() { return parse::ascii_lower(os::env_var("TELA_VIDEO_PRESET")); }

void write_clip(const tela_outputs& out, const fs::path& mp4, const VideoEncodeOptions& encode, double fps,
                std::string_view metadata_comment) {
  validate_video_encode(encode);
  if (!std::isfinite(fps) || fps <= 0.0) fail("fps must be positive and finite");
  if (!out.frames || out.frame_count <= 0 || out.width <= 0 || out.height <= 0 || out.width % 2 || out.height % 2)
    fail("the frames must be a positive, even size to encode as h264");

  VideoWriterOptions opts;
  opts.encode = encode;
  opts.metadata_comment = std::string(metadata_comment);
  VideoWriter writer(mp4, std::move(opts));
  VideoAudioSource audio{};
  if (out.audio && out.audio_samples > 0 && out.audio_rate > 0) {
    audio.kind = AudioSourceKind::pcm_f32;
    audio.pcm = {out.audio, out.audio_samples, out.audio_rate};
  }
  writer.open(out.width, out.height, out.frame_count, fps, audio);
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, out.height, out.width);
  for (int f = 0; f < out.frame_count; ++f) {
    writer.write_frame(out.frames + std::size_t(f) * frame_bytes);
  }
  writer.finish();
}

}
