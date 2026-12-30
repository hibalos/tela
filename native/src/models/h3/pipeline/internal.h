#pragma once

#include "core/check.h"
#include "engine/inpaint.h"
#include "engine/pipeline.h"
#include "gpu/memory_plan.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/looped.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/h3/tae.h"
#include "plan/plan.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace tela::models::h3 {

using Clock = std::chrono::steady_clock;
inline double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

struct ProgressRelay {
  tela_progress_fn fn = nullptr;
  void* ctx = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  tae::Decoder* tae = nullptr;
  tae::Decoder* (*try_upgrade_tae)(void*) = nullptr;
  void* upgrade_ctx = nullptr;
  engine::PreviewFramesView* tae_view = nullptr;
  std::mutex* tae_view_mu = nullptr;
  float tae_fps = 0.f;
  bool tae_allow_graph = true;
  std::size_t tae_vram_budget = 0;
  tela_progress_event base{};
  void emit(tela_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    tela_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct RefvsrFraming {
  bool active = false;
  int src_frames = 0, native_frames = 0;
  int src_width = 0, src_height = 0;
  int pad_width = 0, pad_height = 0;
  int pad_left = 0, pad_top = 0;
  int stage2_width = 0, stage2_height = 0;
  int crop_x = 0, crop_y = 0, out_width = 0, out_height = 0;
};

struct CanvasState {
  bool active = false;
  int frames = 0, width = 0, height = 0;
  engine::inpaint::CropPlan crop_plan;
  RefvsrFraming refvsr_framing;
  std::vector<std::uint8_t> orig_rgb, render_rgb;
  std::vector<float> orig_mask, render_mask, audio;
  int audio_samples = 0, audio_rate = 0;
  bool encode_audio_locked = false;
  engine::Canvas encoded;
};

struct TwoStagePlan {
  bool active = false;
  int target_width = 0;
  int target_height = 0;
  std::vector<float> stage1_knots;
  std::vector<float> stage2_knots;
  int stage1_stop_after_step = 0;
  int stage1_steps = 0;
  int stage2_steps = 0;
  int stage2_windows = 1;
  float split_sigma = 0.f;
  bool skip_stage1_dit = false;
};

struct RenderState {
  tela_inputs eff{};
  std::vector<tela_video> eff_guides;
  engine::PackSettings eff_pack;
  plan::Settings eff_attn;
  std::unique_ptr<model::looped::Run> loop;
  model::Request request;
  engine::Geometry geometry;
  engine::WindowPlan wplan;
  engine::WindowSchedule window_schedule;
  engine::WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  engine::Picture first_frame_pic, last_frame_pic;
  engine::KeyframeInputs keyframes;
  std::vector<engine::Keyframe> guide_clip_keyframes;
  CanvasState canvas;
  std::vector<engine::RefModBlock> refmod_blocks;
  TwoStagePlan two_stage;
  std::optional<engine::Encoded> stage2_encoded;
  std::optional<engine::GazeSet> stage2_gazes;
  double stage2_gaze_ms = 0.0;
  bool stage2_has_guide = false;
  bool stage2_is_pcrg = false;
  std::vector<float> control_latent;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0, upscale_ms = 0;
  std::size_t dit_peak_bytes = 0;
  int dit_resident_blocks = model::block_count;
};

struct DitReloadSpec {
  std::filesystem::path overlay;
  std::vector<lora::File> eff_loras;
  std::size_t cn_bytes = 0;
  bool has_audio = true;
  model::StepHead head{};
};

void reset_graph_cache(model::Model& model, cudaStream_t stream = nullptr, bool trim = true) noexcept;
void evict_model_for_reload(model::Model& model, const DitReloadSpec& spec, cudaStream_t stream,
                            const char* reason = nullptr);

bool same_file_path(const std::filesystem::path& a, const std::filesystem::path& b);
std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes);
bool validate_tail(const model::LoopedSettings& settings, const model::StepHead& head, const RenderState& s);
bool tail_sigma_regime_changes(std::span<const lora::Factors> factors, std::span<const float> sigmas);
void proxy_layout(model::Request& request, int nh, int nw);
using CacheFit = std::function<model::looped::PlanFit()>;
std::string_view choose_cache(const model::LoopedSettings& settings, bool has_fp8, model::Request& request,
                              const CacheFit& fit, const std::function<bool()>& try_proxy,
                              std::span<const lora::Factors> factors = {});
using ProxyAdmission = std::function<bool(gpu::Phase, std::size_t, std::size_t)>;
void refine_audio(model::Model& net, const model::Options& opts, engine::Codecs* codecs, RenderState& s,
                  model::Result& result, const ProxyAdmission& admit, cudaStream_t stream);
void release_dit_host_pins(model::Model& model, cudaStream_t stream);
void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram");

void check_canvas_options(const model::Options& opts);
void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, tela_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm);
void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out);
void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded);

class CanvasCompositeSink final : public engine::FrameSink {
 public:
  CanvasCompositeSink(engine::FrameSink& inner, const CanvasState& canvas, const engine::MaskSpec& mask,
                      std::vector<std::uint8_t>* mid_frame_rgb = nullptr) noexcept
      : inner_(inner), canvas_(canvas), mask_(mask), mid_frame_rgb_(mid_frame_rgb) {}

  void open(int width, int height, int expected_frames, double fps, const engine::VideoAudioSource& audio = {},
            int fps_num = 0, int fps_den = 0) override;
  void write_frame(const std::uint8_t* rgb) override;
  void finish() override { inner_.finish(); }

  int out_width() const noexcept { return out_w_; }
  int out_height() const noexcept { return out_h_; }
  int out_frames() const noexcept { return out_f_; }
  const std::vector<float>& adjusted_audio() const noexcept { return adjusted_audio_; }
  int adjusted_audio_rate() const noexcept { return adjusted_audio_rate_; }

 private:
  engine::FrameSink& inner_;
  const CanvasState& canvas_;
  engine::MaskSpec mask_;
  std::vector<std::uint8_t>* mid_frame_rgb_ = nullptr;
  std::vector<std::uint8_t> scratch_;
  std::vector<float> adjusted_audio_;
  int adjusted_audio_rate_ = 0;
  int dec_w_ = 0, dec_h_ = 0, out_w_ = 0, out_h_ = 0, out_f_ = 0, frame_idx_ = 0, mid_idx_ = -1;
};

enum class WeightAction : std::uint8_t { keep, rebranch, reload_same_device, reload_new_device };
enum class CodecAction : std::uint8_t { keep, reconfigure_retention, reset };

struct ConfigurePlan {
  bool first_configure = false, had_prev_branches = false;
  WeightAction weights = WeightAction::keep;
  CodecAction codecs = CodecAction::keep;
  bool reopen_plan = false, reload_ref_lora = false, reset_cache = false, defer_dit_load = false;
  std::filesystem::path effective_image_vae;
  bool reloads_weights() const noexcept {
    return weights == WeightAction::reload_same_device || weights == WeightAction::reload_new_device;
  }
};

struct ConfigureSnapshot {
  bool configured = false, is_ready = false, has_audio = false;
  model::HeadKind head_kind = model::HeadKind::plain;
  gpu::Precision precision{};
  const model::Options* options = nullptr;
};

ConfigurePlan plan_configure(const ConfigureSnapshot& cur, const model::Options& next,
                             const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                             const std::vector<lora::File>& next_eff);

struct RefTokenPlan {
  bool has_guide = false;
  bool is_pcrg = false;
  bool run_gaze = false;
  bool pass_vlm_gazes = false;
};

RefTokenPlan plan_ref_tokens(const engine::Geometry& g, const engine::CodecOpsdSettings& settings,
                             bool is_windowed) noexcept;

struct WindowPlanChoice {
  engine::WindowPlan plan;
  plan::Settings attn;
  bool dropped_cache = false;
};

void check_inputs(const tela_inputs& in);
WindowPlanChoice plan_windows_for_attention(
    int total_video_t, int total_audio_t, int total_ref_audio_t, int window_frames, int window_overlap,
    const model::StepCacheCheck& cache_check, const plan::Settings& attn,
    const std::function<engine::WindowFit(int, const plan::Settings&)>& fit_for);
WindowPlanChoice plan_h3_windows(const model::Options& opts, const model::Model& model, const engine::Geometry& g,
                                 const engine::PackSettings& pack, std::span<const engine::RefModBlock> refmods,
                                 const plan::Settings& attn, int steps, float cfg_scale, bool has_dwd,
                                 bool has_early_stop = false, model::looped::Run* loop = nullptr);
void commit_window_plan(RenderState& s, WindowPlanChoice choice);
struct EncodeEvictInputs {
  bool has_resident_text = false;
  bool dit_load_pending = false;
  bool can_preload_text = false;
  bool is_comfy_nvfp4 = false;
  text_encoder::WeightPrecision precision = text_encoder::WeightPrecision::int8;
  text_encoder::Config config = text_encoder::Config::qwen3vl_32b();
  std::size_t full_host_bytes = 0;
  std::size_t peer_host_need_bytes = 0;
  os::HostBudget host_budget{};
};

std::size_t encode_evict_host_need_bytes(const EncodeEvictInputs& in);
void invoke_on_prompt_miss(bool need_prompt, const std::function<void()>* on_prompt_miss);
engine::Prompt resolve_window_prompt(bool use_cache,
                                     const std::function<std::optional<engine::Prompt>()>& try_cache,
                                     const std::function<void()>* on_prompt_miss,
                                     const std::function<engine::Prompt()>& encode_fn);

void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s);
void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out,
                               const std::function<void()>* on_prompt_miss = nullptr);
void encode_guide_clips(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                        cudaStream_t stream, engine::RenderResult& out);

std::pair<int, int> resolve_upscale_target_size(const model::LatentUpscalerSpec& spec, int src_w, int src_h);
RefvsrFraming plan_refvsr_framing(int src_frames, int src_w, int src_h, int requested_frames,
                                  const model::LatentUpscalerSpec& spec);
std::vector<std::uint8_t> edge_pad_video_rgb(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                                             const RefvsrFraming& f);
void init_refvsr_canvas(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                        const model::LatentUpscalerSpec& spec, std::string_view mode_label, tela_inputs& eff,
                        CanvasState& canvas);
plan::Settings effective_attention(const model::Options& opts) noexcept;
plan::Settings stage2_attention(const model::Options& opts, const plan::Settings& base) noexcept;
plan::Settings stage2_attention(const model::Options& opts) noexcept;
bool carry_standalone_canvas_audio(bool skip_stage1_dit, bool has_canvas_audio, engine::AudioMode audio_mode,
                                   engine::AudioWindow audio_window = {}) noexcept;
engine::AudioMode stage2_audio_mode(model::LatentUpscaleMode mode, engine::AudioMode stage1_mode,
                                    bool has_audio_latent, engine::AudioWindow audio_window = {}) noexcept;
engine::PackSettings stage2_pack_settings(const model::Options& opts, const TwoStagePlan& plan,
                                          const engine::Geometry& stage1_geom, engine::PackSettings base,
                                          bool has_stage1_audio);
void apply_split_audio_carry(model::LatentUpscaleMode mode, engine::AudioMode audio_mode, int stage1_stop_step,
                             std::vector<float>& stage1_audio_state,
                             std::vector<std::vector<float>>& stage1_step_noise_audio,
                             model::Request& stage2_req, engine::AudioWindow audio_window = {}) noexcept;
void resolve_latent_upscaler_mode(model::LatentUpscalerSpec& spec, bool has_spatial_residual,
                                  bool emit_log = false);
void check_latent_upscaler_guards(const model::Options& parsed, const engine::Options& common);
TwoStagePlan plan_two_stage_schedule(const model::Options& opts, const model::StepHead& head);
std::vector<engine::ProgressBand> planned_two_stage_bands(const TwoStagePlan& plan, int stage1_windows = 1);
void apply_stage2_canvas_lock(std::span<const float> lifted, engine::Canvas& canvas);
void check_two_stage_upfront(const model::Options& opts, const model::Model& model, RenderState& s);
void pack_request_from_encoded(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               const engine::Encoded& encoded, bool has_guide, bool is_pcrg,
                               const engine::GazeSet* gazes, double gaze_ms, std::size_t eff_budget_bytes,
                               cudaStream_t stream, RenderState& s, engine::RenderResult& out,
                               const std::function<void()>* on_prompt_miss = nullptr);
bool run_latent_upscale_handoff(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                model::Result& stage1_res, cudaStream_t stream, RenderState& s,
                                engine::RenderResult& out);

}
