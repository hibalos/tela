#pragma once

#include "core/os.h"
#include "core/spill_file.h"
#include "gpu/memory_plan.h"
#include "tela/engine.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

inline constexpr int k_default_video_crf = 16;
inline constexpr std::string_view k_default_video_codec = "libx264";

struct VideoEncodeOptions {
  int crf = k_default_video_crf;
  std::string pix_fmt = "yuv420p";
  std::string codec = std::string(k_default_video_codec);
  std::string preset;
};

struct Clip {
  std::vector<std::uint8_t> frames;
  int count = 0;
  int width = 0;
  int height = 0;
  double fps = 0.0;
  std::vector<float> audio;
  int audio_samples = 0;
  int audio_rate = 0;
};

struct ClipProbe {
  int width = 0, height = 0;
  double fps = 0;
  int fps_num = 0, fps_den = 0;
  int r_fps_num = 0, r_fps_den = 0;
  double r_fps = 0;
  double duration_s = 0.0;
  bool has_avg_fps = false;
  bool is_vfr = false;
  std::int64_t nb_frames = 0;
  bool has_audio = false;
  int audio_rate = 0;
  std::string audio_codec;
};

enum class ClipScaleMode : std::uint8_t { none, exact, cover, max_megapixels };

struct ClipScale {
  ClipScaleMode mode = ClipScaleMode::none;
  int width = 0;
  int height = 0;
  double max_megapixels = 0.0;
  const char* flags = "lanczos";
};

struct ClipReadBounds {
  int source_frames = 0;
  int target_frames = 0;
  std::size_t source_rgb_bytes = 0;
  std::size_t target_rgb_bytes = 0;
  bool compacts_on_read = false;

  constexpr std::size_t peak_rgb_bytes() const noexcept {
    if (compacts_on_read) return target_rgb_bytes;
    return target_frames > source_frames ? vram::sat_add(source_rgb_bytes, target_rgb_bytes)
                                         : std::max(source_rgb_bytes, target_rgb_bytes);
  }
};

struct AudioSpan {
  const float* pcm = nullptr;
  int samples = 0;
  int rate = 0;
};

enum class AudioSourceKind : std::uint8_t {
  none,
  copy_from_file,
  pcm_f32,
};

struct VideoAudioSource {
  AudioSourceKind kind = AudioSourceKind::none;
  std::filesystem::path src_file;
  std::string src_codec;
  AudioSpan pcm{};
};

struct FrameSource {
  virtual ~FrameSource() = default;
  virtual int width() const noexcept = 0;
  virtual int height() const noexcept = 0;
  virtual int frame_count() const noexcept = 0;
  virtual double fps() const noexcept = 0;
  virtual int fps_num() const noexcept { return 0; }
  virtual int fps_den() const noexcept { return 0; }
  virtual bool read_frame(std::uint8_t* dst_rgb) = 0;
  virtual void reset() = 0;
  virtual void close() noexcept {}
};

struct FrameSink {
  virtual ~FrameSink() = default;
  virtual void open(int width, int height, int expected_frames, double fps,
                    const VideoAudioSource& audio = {}, int fps_num = 0, int fps_den = 0) = 0;
  virtual void write_frame(const std::uint8_t* rgb) = 0;
  virtual void finish() = 0;
};

class MemoryFrameSource final : public FrameSource {
 public:
  MemoryFrameSource(const std::uint8_t* rgb, int frames, int width, int height, double fps = 24.0,
                    int fps_num = 0, int fps_den = 0);

  int width() const noexcept override { return width_; }
  int height() const noexcept override { return height_; }
  int frame_count() const noexcept override { return frames_; }
  double fps() const noexcept override { return fps_; }
  int fps_num() const noexcept override { return fps_num_; }
  int fps_den() const noexcept override { return fps_den_; }
  bool read_frame(std::uint8_t* dst_rgb) override;
  void reset() override { cursor_ = 0; }

 private:
  const std::uint8_t* rgb_ = nullptr;
  int frames_ = 0;
  int width_ = 0;
  int height_ = 0;
  double fps_ = 24.0;
  int fps_num_ = 0;
  int fps_den_ = 0;
  std::size_t frame_bytes_ = 0;
  int cursor_ = 0;
};

class MemoryFrameSink final : public FrameSink {
 public:
  MemoryFrameSink() = default;
  void open(int width, int height, int expected_frames, double fps,
            const VideoAudioSource& audio = {}, int fps_num = 0, int fps_den = 0) override;
  void write_frame(const std::uint8_t* rgb) override;
  void finish() override;

  int width() const noexcept { return width_; }
  int height() const noexcept { return height_; }
  int frame_count() const noexcept { return frames_written_; }
  double fps() const noexcept { return fps_; }
  bool is_finished() const noexcept { return finished_; }
  std::vector<std::uint8_t>& frames() noexcept { return frames_; }
  const std::vector<std::uint8_t>& frames() const noexcept { return frames_; }
  std::vector<float>& audio() noexcept { return audio_; }
  int audio_rate() const noexcept { return audio_rate_; }

 private:
  std::vector<std::uint8_t> frames_;
  std::vector<float> audio_;
  int width_ = 0, height_ = 0, expected_frames_ = 0, frames_written_ = 0, audio_rate_ = 0;
  double fps_ = 24.0;
  std::size_t frame_bytes_ = 0;
  bool open_ = false, finished_ = false;
};

class SpillFrameSource final : public FrameSource {
 public:
  SpillFrameSource(std::span<const SpillRange> ranges, int frames, int width, int height, double fps = 24.0);

  int width() const noexcept override { return width_; }
  int height() const noexcept override { return height_; }
  int frame_count() const noexcept override { return frames_; }
  double fps() const noexcept override { return fps_; }
  bool read_frame(std::uint8_t* dst_rgb) override;
  void reset() override { cursor_ = 0; }

 private:
  std::vector<SpillRange> ranges_;
  int frames_ = 0, width_ = 0, height_ = 0, cursor_ = 0;
  double fps_ = 24.0;
  std::size_t frame_bytes_ = 0;
};

class SpillFrameSink final : public FrameSink {
 public:
  explicit SpillFrameSink(std::filesystem::path spill_root);
  void open(int width, int height, int expected_frames, double fps,
            const VideoAudioSource& audio = {}, int fps_num = 0, int fps_den = 0) override;
  void write_frame(const std::uint8_t* rgb) override;
  void finish() override;

  bool is_finished() const noexcept { return finished_; }
  int width() const noexcept { return width_; }
  int height() const noexcept { return height_; }
  int frame_count() const noexcept { return frames_written_; }
  double fps() const noexcept { return fps_; }
  std::shared_ptr<SpillSession> session() const noexcept { return session_; }
  std::vector<SpillRange>& ranges() noexcept { return ranges_; }
  std::vector<float>& audio() noexcept { return audio_; }
  int audio_rate() const noexcept { return audio_rate_; }

 private:
  std::filesystem::path spill_root_;
  std::shared_ptr<SpillSession> session_;
  std::vector<SpillRange> ranges_;
  std::vector<float> audio_;
  int width_ = 0, height_ = 0, frames_written_ = 0, audio_rate_ = 0;
  double fps_ = 24.0;
  std::size_t frame_bytes_ = 0;
  bool open_ = false, finished_ = false;
};

class AudioAttachSink final : public FrameSink {
 public:
  AudioAttachSink(FrameSink& inner, AudioSpan audio) noexcept : inner_(inner), audio_(audio) {}

  void open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio,
            int fps_num, int fps_den) override;
  void write_frame(const std::uint8_t* rgb) override { inner_.write_frame(rgb); }
  void finish() override { inner_.finish(); }

 private:
  FrameSink& inner_;
  AudioSpan audio_{};
};

class VideoReader final : public FrameSource {
 public:
  explicit VideoReader(std::filesystem::path path, const std::atomic<bool>* cancel = nullptr);
  ~VideoReader() noexcept override;
  VideoReader(const VideoReader&) = delete;
  VideoReader& operator=(const VideoReader&) = delete;
  VideoReader(VideoReader&& other) noexcept;
  VideoReader& operator=(VideoReader&& other) noexcept;

  int width() const noexcept override { return probe_.width; }
  int height() const noexcept override { return probe_.height; }
  int frame_count() const noexcept override;
  double fps() const noexcept override { return probe_.fps; }
  int fps_num() const noexcept override { return probe_.fps_num; }
  int fps_den() const noexcept override { return probe_.fps_den; }
  const ClipProbe& probe() const noexcept { return probe_; }
  const std::filesystem::path& path() const noexcept { return path_; }

  bool read_frame(std::uint8_t* dst_rgb) override;
  void reset() override;
  void close() noexcept override;

 private:
  void spawn();

  std::filesystem::path path_;
  std::string ffmpeg_bin_;
  ClipProbe probe_{};
  std::size_t frame_bytes_ = 0;
  const std::atomic<bool>* cancel_ = nullptr;
  os::Process proc_;
  bool open_ = false;
  bool eof_ = false;
};

struct VideoWriterOptions {
  VideoEncodeOptions encode{};
  std::string metadata_comment;
  std::filesystem::path save_last_frame_png;
  VideoAudioSource default_audio{};
  const std::atomic<bool>* cancel = nullptr;
};

class VideoWriter final : public FrameSink {
 public:
  explicit VideoWriter(std::filesystem::path output_path, VideoWriterOptions opts = {});
  ~VideoWriter() noexcept override;
  VideoWriter(const VideoWriter&) = delete;
  VideoWriter& operator=(const VideoWriter&) = delete;
  VideoWriter(VideoWriter&& other) noexcept;
  VideoWriter& operator=(VideoWriter&& other) noexcept;

  void open(int width, int height, int expected_frames, double fps,
            const VideoAudioSource& audio = {}, int fps_num = 0, int fps_den = 0) override;
  void write_frame(const std::uint8_t* rgb) override;
  void finish() override;
  void abort() noexcept;

  bool is_open() const noexcept { return open_; }
  bool is_finished() const noexcept { return finished_; }
  int frames_written() const noexcept { return frames_written_; }
  const std::string& resolved_codec() const noexcept { return resolved_codec_; }

 private:
  void cleanup_temps() noexcept;

  std::filesystem::path output_path_;
  VideoWriterOptions opts_{};
  std::filesystem::path tmp_out_;
  std::filesystem::path tmp_audio_;
  std::string ffmpeg_bin_;
  std::string resolved_codec_;
  int width_ = 0;
  int height_ = 0;
  int expected_frames_ = 0;
  double fps_ = 0.0;
  int fps_num_ = 0;
  int fps_den_ = 0;
  std::size_t frame_bytes_ = 0;
  int frames_written_ = 0;
  os::Process proc_;
  std::vector<std::uint8_t> last_frame_rgb_;
  bool has_audio_ = false;
  bool has_last_frame_ = false;
  bool open_ = false;
  bool finished_ = false;
};

struct Picture {
  std::vector<std::uint8_t> rgb;
  int width = 0;
  int height = 0;
};

// Short-edge cap as an equivalent pixel area, so the C ABI keeps one size field.
inline double ref_short_edge_megapixels(int width, int height, int short_edge) {
  const double scale = std::min(1.0, double(short_edge) / double(std::min(width, height)));
  return double(width) * scale * double(height) * scale / (1024.0 * 1024.0);
}

struct Pcm {
  std::vector<float> samples;
  int count = 0;
  int rate = 0;
};

struct ControlFrames {
  std::vector<std::uint8_t> rgb;
  int src_width = 0;
  int src_height = 0;
  int src_frames = 0;
  int width = 0;
  int height = 0;
  int frames = 0;
  int held_last = 0;
};

void check_file(const std::filesystem::path& file, const char* what);
void validate_video_encode(const VideoEncodeOptions& opt);
int default_video_crf();
std::string default_video_codec();
std::string default_video_preset();

std::pair<int, int> resolve_decode_size(int src_w, int src_h, const ClipScale& scale) noexcept;
ClipReadBounds clip_read_bounds(const ClipProbe& info, int max_frames = 0, double target_fps = 24.0,
                                const ClipScale& scale = {}) noexcept;
Clip read_clip(const std::filesystem::path& video, int max_frames = 0, double target_fps = 24.0,
               gpu::HostFitCredit credit = {}, const ClipScale& scale = {});
ClipProbe probe_clip(const std::filesystem::path& file);
Picture read_picture(const std::filesystem::path& image, gpu::HostFitCredit credit = {},
                     const ClipScale& scale = {});
Pcm read_pcm(const std::filesystem::path& file);
ControlFrames fit_control_frames(const std::uint8_t* src_rgb, int src_frames, int src_w, int src_h,
                                 int target_frames, int target_w, int target_h);
ControlFrames load_control_frames(const std::filesystem::path& path, int target_frames, int target_w, int target_h,
                                  double target_fps = 24.0);

void write_clip(const tela_outputs& outputs, const std::filesystem::path& mp4,
                const VideoEncodeOptions& encode = {}, double fps = 24.0,
                std::string_view metadata_comment = {});
void remux_video_with_audio(const std::filesystem::path& src_video, const float* pcm, int samples, int rate,
                            const std::filesystem::path& out_path, std::string_view metadata_comment = {});
void write_image(const tela_outputs& outputs, const std::filesystem::path& image,
                 std::string_view metadata_json = {}, int compression = -1);
void write_png(const std::uint8_t* rgb, int width, int height, const std::filesystem::path& path,
               std::string_view metadata_json = {});
std::vector<std::uint8_t> encode_png(const std::uint8_t* rgb, int width, int height,
                                     std::string_view metadata_json = {});
void concat_clips(std::span<const std::filesystem::path> inputs, const std::filesystem::path& mp4,
                  std::string_view metadata_comment = {});
std::optional<std::string> read_png_metadata(const std::filesystem::path& png);
std::optional<std::string> read_media_comment(const std::filesystem::path& file);
bool convert_openai_rgba_mask(const std::filesystem::path& src, const std::filesystem::path& dst);

std::optional<std::string> find_media_tool(std::string_view name);
std::string require_media_tool(std::string_view name, std::string_view purpose);

}
