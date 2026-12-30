#pragma once

#include "models/h3/stages.h"
#include "models/h3/dit_sampler.h"

#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace tela::engine {

struct Window {
  int video_begin = 0;
  int video_len = 0;
  int audio_begin = 0;
  int audio_len = 0;
  int ref_audio_begin = 0;
  int ref_audio_len = 0;
  double time_origin = 0.0;
  std::vector<float> video_weights;
  std::vector<float> audio_weights;
};

struct WindowPlan {
  int window_t = 0;
  int stride_t = 0;
  int overlap_t = 0;
  bool auto_windowed = false;
  bool dropped_step_cache = false;
  std::size_t est_single_pass_bytes = 0;
  std::vector<Window> windows;

  bool is_windowed() const { return windows.size() > 1; }
};

struct PackedWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  std::vector<__nv_bfloat16> text;
};

struct WindowPackContext {
  model::Request base_request;
  std::vector<PackedWindow> windows;
};

struct WindowSchedule {
  int seq_steps = 0;
  int carry_tokens = 0;
};

int snap_window_tokens(int frames);
int snap_carry_tokens(int frames);
WindowSchedule resolve_window_schedule(const WindowBlend& blend, int steps, bool has_guide);

int window_pixel_frames(int latent_t);
int window_audio_ticks(int latent_t);

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last);

struct WindowFit {
  bool fits = true;
  std::size_t peak_bytes = 0;
};
using WindowFitFn = std::function<WindowFit(int win_t)>;

struct WindowTokenEstimate {
  std::size_t media_tokens = 0;
  std::size_t ref_video_tokens = 0;
  int audio_t = 0;
  std::size_t latent_floats = 0;
};

constexpr bool window_tokens_fit_int(const WindowTokenEstimate& est, int text_tokens = 1024) noexcept {
  constexpr std::size_t k_max = std::size_t(std::numeric_limits<int>::max());
  if (text_tokens < 0) return false;
  const std::size_t text = std::size_t(text_tokens);
  return text <= k_max && est.media_tokens <= k_max - text && est.ref_video_tokens <= k_max;
}

WindowTokenEstimate estimate_window_tokens(const Geometry& g, std::span<const RefModBlock> refmods, int win_t,
                                            std::span<const engine::GuideClipSpec> guide_clips = {});

WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, WindowFitFn fit_fn = {},
                        WindowFitFn bare_fit_fn = {});

struct WindowPins {
  model::PinSpan video;
  model::PinSpan audio;
};

struct PromptBeats {
  std::vector<std::string> texts;
  int beat_count = 0;
  bool had_separator = false;
};

std::vector<WindowPins> plan_window_pins(const WindowPlan& plan, const WindowSchedule& schedule);
PromptBeats split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan, bool allow_single_pipe = true);

struct RenderCompat {
  bool has_dwd_adapter = false;
  float cfg_scale = 0.f;
  std::string_view prompt_neg = {};
  float keyframe_until = 0.f;
  RefTokensMode ref_tokens_mode = RefTokensMode::full;
  bool has_ref_mask = false;
  AudioMode audio_mode = AudioMode::forced;
  AudioWindow audio_window{};
  model::Sampler sampler = model::Sampler::lcm;
  WindowBlend window_blend{};
  int steps = 0;
  int stop_after_step = 0;
  bool has_guidance = false;
  std::span<const engine::GuideClipSpec> guide_clips = {};
};

void check_render_compat(const Geometry& g, const WindowPlan& wplan, const RenderCompat& c);

WindowPackContext pack_windows(const Encoded& encoded, const tela_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts = {});

int snap_guide_frames(int raw_frames);
int resolve_guide_frame_index(int frame_index, int total_frames, int guide_frames);
void validate_mask_bridge_span(int resolved_frame_index, int guide_frames, int total_frames, bool has_audio);

layout::Layout build_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg);

}
