#pragma once

#include "core/arena.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"
#include "models/h3/codecopsd.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/refmod.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::engine {

inline constexpr int k_max_guides = 16;
inline constexpr int k_max_audio_refs = 16;

inline constexpr bool window_scope_includes(std::uint64_t mask, int wi) noexcept {
  return mask == 0 || wi < 0 || (wi < 64 && ((mask >> wi) & std::uint64_t(1)) != 0);
}

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<std::uint8_t> keep;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
  int guide_blocks = 0;
};
struct Sheet {
  std::vector<float> latent;
  int h = 0, w = 0;
  std::vector<std::uint8_t> keep;
};
struct Guide {
  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;
  std::vector<std::uint8_t> cache;
};
struct GazeSet {
  std::vector<Gaze> sheets;
  std::vector<Gaze> guides;
};
struct AudioTrack {
  std::vector<float> latent;
  int steps = 0;
  bool empty() const noexcept { return steps <= 0 || latent.empty(); }
};
struct Sound {
  std::vector<AudioTrack> guide_refs;
  std::vector<AudioTrack> standalone_refs;
  AudioTrack target;
};
enum class AnchorMode : std::uint8_t { cond, mask };
enum class ClipAnchor : std::uint8_t { auto_, head, tail };

struct GuideClipSpec {
  std::filesystem::path path;
  int max_frames = 0;
  int frame_index = 0;
  bool include_audio = true;
  AnchorMode mode = AnchorMode::mask;
  ClipAnchor anchor = ClipAnchor::auto_;
  bool operator==(const GuideClipSpec&) const = default;
};

struct Keyframe {
  int frame_index = 0;
  std::vector<float> latent;
  int t = 1, h = 0, w = 0;
  std::vector<float> audio_latent;
  int audio_t = 0;
  bool is_mask_bridge = false;
};
struct KeyframeInputs {
  tela_picture first{};
  tela_picture last{};
  std::vector<tela_picture> pinned;

  bool has_first() const { return first.rgb != nullptr || first.width > 0 || first.height > 0; }
  bool has_last() const { return last.rgb != nullptr || last.width > 0 || last.height > 0; }
  bool has_pinned() const { return !pinned.empty(); }
  bool empty() const { return !has_first() && !has_last() && !has_pinned(); }
};
struct Canvas {
  std::vector<float> latent;
  std::vector<float> init_latent;
  std::vector<float> mask;
  std::vector<float> audio_latent;
  std::vector<float> audio_state;
  int t = 0, h = 0, w = 0;
  int audio_t = 0;
  bool empty() const noexcept { return latent.empty(); }
};
struct RefModBlock {
  refmod::Kind kind = refmod::Kind::image;
  int t = 1, h = 0, w = 0;
  std::vector<float> latent;
};
struct Encoded {
  Prompt prompt;
  Prompt prompt_neg;
  Sheet sheet;
  std::vector<Sheet> sheets;
  std::vector<Guide> guides;
  Sound sound;
  std::vector<Keyframe> keyframes;
  Canvas canvas;
  std::vector<RefModBlock> refmods;
};

enum class AudioMode : std::uint8_t { forced, generate, none, locked_latent };
enum class WindowBlendMode : std::uint8_t { auto_, average, pin, warmup };

struct WindowBlend {
  WindowBlendMode mode = WindowBlendMode::auto_;
  int seq_steps = -1;
  int carry_frames = 0;
  bool operator==(const WindowBlend&) const = default;
};

struct AudioWindow {
  int start_ms = -1;
  int end_ms = -1;

  constexpr bool active() const noexcept { return start_ms >= 0 && end_ms > start_ms; }
  bool operator==(const AudioWindow&) const noexcept = default;
};

constexpr bool is_partial_audio_lock(AudioMode mode, AudioWindow window) noexcept {
  return (mode == AudioMode::forced || mode == AudioMode::locked_latent) && window.active();
}

constexpr bool needs_audio_decode(AudioMode mode, AudioWindow window) noexcept {
  return mode == AudioMode::generate || mode == AudioMode::locked_latent || is_partial_audio_lock(mode, window);
}

struct PackSettings {
  model::Sampler sampler = model::Sampler::lcm;
  std::vector<float> knots;
  float shift_video = model::shift_video, shift_audio = model::shift_audio;
  double megapixels = 0.92;
  double guide_megapixels = 0.23;
  bool has_explicit_guide_megapixels = false;
  bool has_explicit_megapixels = false;
  // First --extend clip WxH
  // 0 = not probed yet
  int extend_width = 0, extend_height = 0;
  std::optional<double> sheet_megapixels;
  int sheet_short_edge = 0;
  float visual_aug = 0.999f, audio_aug = 1.f;
  float prefix_noise_aug = 0.f;
  AudioMode audio_mode = AudioMode::forced;
  AudioWindow audio_window{};
  bool is_image_model = false;
  bool is_remake = false;
  PromptRefs prompt_refs;
  int visual_refmod_count = 0;
  std::vector<int> pins;
  float keyframe_until = 0.f;
  float denoise = 1.f;
  int resume_step = 0;
  DiffDiffusion diff_diffusion = DiffDiffusion::auto_;
  bool is_facefix = false;
  bool is_lock_video = false;
  model::GuidanceConfig guidance;
  std::vector<float> dial_shift;

  bool is_prompt_sheet(std::size_t i) const noexcept {
    return std::find(prompt_refs.sheets.begin(), prompt_refs.sheets.end(), int(i)) != prompt_refs.sheets.end();
  }
  bool is_prompt_guide(std::size_t i) const noexcept {
    return std::find(prompt_refs.guides.begin(), prompt_refs.guides.end(), int(i)) != prompt_refs.guides.end();
  }
  bool has_audio_window() const noexcept { return audio_window.active(); }
  bool is_partial_audio_lock() const noexcept { return engine::is_partial_audio_lock(audio_mode, audio_window); }
  bool needs_audio_decode() const noexcept { return engine::needs_audio_decode(audio_mode, audio_window); }
};

struct AudioGeometry {
  int cut = 0, samples = 0;
  int reference_t = 0, reference_offset = 0;
};

struct GuideGeometry {
  int frames = 0;
  int width = 0, height = 0;
  int feed_width = 0, feed_height = 0;
  AudioGeometry audio;
  std::uint64_t window_mask = 0;
  bool is_prompt_only = false;
};

struct SheetGeometry {
  int width = 0, height = 0;
  int vision_width = 0, vision_height = 0;
  std::uint64_t window_mask = 0;
  bool is_prompt_only = false;
};

struct Geometry {
  int width = 0, height = 0, frames = 0;
  int video_t = 0, audio_t = 0;
  std::vector<GuideGeometry> guides;
  int sheet_width = 0, sheet_height = 0;
  std::vector<SheetGeometry> sheets;
  bool has_first_frame = false;
  bool has_last_frame = false;
  bool extend_canvas_inherited = false;
  bool is_remake = false;
  AudioMode audio_mode = AudioMode::forced;
  AudioWindow audio_window{};
  int visual_refmod_count = 0;
  std::vector<int> pins;
  std::vector<int> pinned_sheets;
  std::vector<AudioGeometry> standalone_audios;
  int target_audio_samples = 0;

  bool is_guide0_prompt_only() const noexcept { return !guides.empty() && guides[0].is_prompt_only; }
  bool has_any_vae_sheet() const noexcept {
    for (const SheetGeometry& sg : sheets)
      if (!sg.is_prompt_only) return true;
    return false;
  }
  bool has_any_vae_guide() const noexcept {
    for (const GuideGeometry& gg : guides)
      if (!gg.is_prompt_only) return true;
    return false;
  }
  bool has_keyframes() const noexcept { return has_first_frame || has_last_frame || !pins.empty(); }
  const AudioGeometry& forced_audio() const noexcept {
    static constexpr AudioGeometry k_empty{};
    if (guides.size() == 1 && !guides[0].is_prompt_only && standalone_audios.empty()) return guides[0].audio;
    if (standalone_audios.size() == 1) return standalone_audios[0];
    return k_empty;
  }
  int total_ref_audio_t() const noexcept {
    int total = 0;
    for (const GuideGeometry& gg : guides)
      if (!gg.is_prompt_only) total += gg.audio.reference_t;
    for (const AudioGeometry& sa : standalone_audios) total += sa.reference_t;
    return total;
  }
  bool has_any_audio() const noexcept {
    for (const GuideGeometry& gg : guides)
      if (gg.audio.cut > 0) return true;
    for (const AudioGeometry& sa : standalone_audios)
      if (sa.cut > 0) return true;
    return false;
  }
  bool has_any_vae_audio() const noexcept {
    for (const GuideGeometry& gg : guides)
      if (!gg.is_prompt_only && gg.audio.cut > 0) return true;
    for (const AudioGeometry& sa : standalone_audios)
      if (sa.cut > 0) return true;
    return false;
  }
};

std::vector<tela_picture> input_sheets(const tela_inputs& inputs);
std::vector<tela_video> input_guides(const tela_inputs& inputs, AudioMode audio_mode = AudioMode::forced,
                                     bool guide0_prompt_only = false, AudioWindow audio_window = {});
std::vector<tela_audio_ref> input_audios(const tela_inputs& inputs);
std::vector<tela_audio_ref> standalone_audios(const tela_inputs& inputs, AudioMode audio_mode = AudioMode::forced,
                                              bool guide0_prompt_only = false, AudioWindow audio_window = {});
tela_audio_ref forced_audio_source(const tela_inputs& inputs, AudioMode audio_mode = AudioMode::forced,
                                   bool guide0_prompt_only = false, AudioWindow audio_window = {});
void resolve_render_audio(tela_inputs& eff, PackSettings& pack, bool has_explicit_audio_mode,
                          std::vector<float>& canvas_audio_buf, inpaint::CanvasMedia& canvas, int canvas_frames,
                          bool has_canvas_audio_latent = false);

Geometry geometry(const tela_inputs& inputs, const PackSettings& settings, const KeyframeInputs* keyframes = nullptr);
// --extend may inherit WxH
// without an explicit --size/--canvas
inline bool extend_geometry_is_inherited(const PackSettings& settings) {
  return settings.extend_width > 0 && settings.extend_height > 0 && !settings.has_explicit_megapixels;
}

std::pair<int, int> size_short_edge(int width, int height, int low, int high);

int latent_frames(int frames);

int round_up_frames(int frames);

int audio_ticks_for_frames(int frames);

inline inpaint::MaskGrid h3_mask_grid(int frames, std::vector<int>& starts) {
  starts = (frames == 1) ? std::vector<int>{0} : frame_groups(frames);
  return {model::latent_channels, 16, 32, 1, starts};
}

struct Decoded {
  std::vector<std::uint8_t> frames;
  int frame_count = 0, width = 0, height = 0;
  std::vector<float> audio;
  int audio_rate = 0;
  std::string vae_label;
};

struct CodecPaths {
  std::filesystem::path text_encoder;
  std::filesystem::path plato_key;
  std::filesystem::path video_vae;
  std::filesystem::path video_vae_decode;
  std::filesystem::path image_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer;
  std::filesystem::path models;
  bool has_explicit_models = false;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  std::optional<std::size_t> vram_budget;
  std::optional<bool> is_preload_codecs;
  int device = 0;
  std::size_t peer_host_need_bytes = 0;
  std::filesystem::path spill_dir;
  std::filesystem::path prompt_dir;
  bool is_oneshot = false;
  bool is_image_model = false;
};

enum class Stage : std::uint8_t { video_dec, image_dec, audio_dec };

constexpr std::size_t k_codec_preload_vram_bytes = std::size_t(1) << 30;

class Codecs {
 public:
  class PrefetchGuard {
   public:
    PrefetchGuard() = default;
    explicit PrefetchGuard(const Codecs* codecs) noexcept : codecs_(codecs) {}
    ~PrefetchGuard() noexcept { cancel(); }
    PrefetchGuard(const PrefetchGuard&) = delete;
    PrefetchGuard& operator=(const PrefetchGuard&) = delete;
    PrefetchGuard(PrefetchGuard&& other) noexcept : codecs_(std::exchange(other.codecs_, nullptr)) {}
    PrefetchGuard& operator=(PrefetchGuard&& other) noexcept {
      if (this != &other) {
        cancel();
        codecs_ = std::exchange(other.codecs_, nullptr);
      }
      return *this;
    }

   private:
    void cancel() noexcept;
    const Codecs* codecs_ = nullptr;
  };

  explicit Codecs(const CodecPaths& paths);
  ~Codecs();
  Codecs(const Codecs&) = delete;
  Codecs& operator=(const Codecs&) = delete;

  void configure(std::size_t vram_budget, bool is_preload_codecs, std::size_t peer_host_need_bytes = 0,
                 bool is_oneshot = false);
  void set_peer_host_need(std::size_t peer_host_need_bytes) noexcept;
  static bool host_fits_codecs(const CodecPaths& paths) noexcept;
  bool has_resident_text() const noexcept;
  bool can_preload_text() const noexcept;
  bool is_comfy_nvfp4_text() const noexcept;
  text_encoder::WeightPrecision text_precision() const noexcept;
  text_encoder::Config text_config() const noexcept;
  std::size_t text_estimated_host_bytes() const noexcept;
  std::size_t peer_host_need_bytes() const noexcept;
  ResidencyStatus residency_status() const noexcept;
  void check_required(bool need_video_enc, bool need_video_dec, bool need_image_dec, bool need_audio) const;
  bool should_overlap_encode() const;
  void set_encode_overlap(bool active) noexcept;

  GazeSet gaze(const tela_inputs& inputs, const Geometry& geometry, const CodecOpsdSettings& settings) const;

  void start_prep(const tela_inputs& inputs, const Geometry& geometry, bool need_guide, bool need_sound);
  void clear_prep();
  void finish_encode();
  void finish_decode();
  std::optional<Prompt> try_load_cached_prompt(const tela_inputs& inputs, const Geometry& geometry,
                                               const GazeSet* gazes = nullptr, bool capture_saliency = false,
                                               std::string_view picture_label = "<Picture %d>: ",
                                               const KeyframeInputs* keyframes = nullptr, int window_index = -1) const;
  Prompt encode_prompt(const tela_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream,
                       bool use_prefix_cache = true, const GazeSet* gazes = nullptr, bool capture_saliency = false,
                       std::string_view picture_label = "<Picture %d>: ",
                       const KeyframeInputs* keyframes = nullptr, int window_index = -1);
  std::vector<Sheet> encode_sheets(const tela_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::vector<Keyframe> encode_keyframes(const KeyframeInputs& keyframes, const Geometry& geometry, Arena& arena,
                                         cudaStream_t stream);
  std::vector<Guide> encode_guides(const tela_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::vector<float> encode_canvas(const std::uint8_t* rgb, int frames, int height, int width, Arena& arena,
                                   cudaStream_t stream);
  std::size_t canvas_encode_scratch_bytes(int frames, int height, int width) const;
  Sound encode_sound(const tela_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::pair<std::vector<float>, int> encode_audio_ref(const float* pcm, int samples, int channels, int rate,
                                                      Arena& arena, cudaStream_t stream);
  std::vector<float> encode_audio_ref_aligned(const float* pcm, int samples, int channels, int rate, int want_steps,
                                              Arena& arena, cudaStream_t stream);

  std::size_t encode_scratch_bytes(const Geometry& geometry, bool need_prompt, bool need_sheet, bool need_guide,
                                   bool need_sound, bool need_keyframes = false) const;
  [[nodiscard]] PrefetchGuard prefetch(std::span<const Stage> stages, int threads = 4) const;
  std::size_t decode_scratch_bytes(int t, int h, int w, int audio_t = 0, AudioMode audio_mode = AudioMode::forced,
                                   AudioWindow audio_window = {}, bool lock_video = false,
                                   std::size_t arena_bytes = 0) const;
  Decoded decode_latent(std::span<const float> video, int t, int h, int w,
                        std::span<const float> audio, int audio_t, float audio_scale,
                        Arena& arena, cudaStream_t stream, FrameSink* sink = nullptr,
                        const std::atomic<bool>* cancel = nullptr) const;
  Decoded decode(const model::Result& result, const model::Request& request, const tela_inputs& inputs,
                 const Geometry& geometry, Arena& arena, cudaStream_t stream,
                 AudioMode audio_mode = AudioMode::forced, AudioWindow audio_window = {},
                 bool lock_video = false, FrameSink* sink = nullptr,
                 const std::atomic<bool>* cancel = nullptr) const;

 private:
  friend class PrefetchGuard;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::string format_preload_degraded_log(std::size_t need_bytes, const os::HostBudget& budget);

void splice_audio_window(std::vector<float>& decoded_stereo, int decoded_rate, const tela_audio_ref& src,
                         int src_cut_samples, AudioWindow window);

model::Request pack(const Encoded& encoded, const tela_inputs& inputs, const PackSettings& settings);

}
