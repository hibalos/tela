#pragma once

#include "core/os.h"
#include "core/capacity.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "gpu/memory_plan.h"
#include "tela/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tela::engine {

struct Options;
struct FrameSource;
struct FrameSink;
struct DecodeBuild;
struct DecodeSummary;

struct RenderIO {
  FrameSource* source = nullptr;
  FrameSink* sink = nullptr;
};

enum class OptionKind : std::uint8_t { flag, integer, number, text, model_asset, media_input, host_path };
enum class HttpPolicy : std::uint8_t { deny, allow, bare_model_id, upload_only };
enum class OptionRole : std::uint8_t { none, first_frame, last_frame, edit_canvas, edit_mask, prompt_source, latent_only };

struct OptionDef {
  std::string_view key;
  OptionKind kind = OptionKind::text;
  HttpPolicy http = HttpPolicy::deny;
  OptionRole role = OptionRole::none;
  const char* model_subdir = nullptr;
  bool repeatable = false;
  bool allow_at_file = false;
  bool allow_colon_suffix = false;
  bool allow_latent_upload = false;
};

struct ResidencyStatus {
  bool has_aux_stages = false;
  bool preload_requested = false;
  bool aux_resident = false;
  os::HostTier aux_tier = os::HostTier::none;
  std::size_t host_resident_bytes = 0;
  std::size_t spill_bytes = 0;
  std::uint64_t aux_evictions = 0;
  std::uint64_t heap_parks = 0;
  const char* degraded_reason = "";
};
static_assert(std::is_trivially_copyable_v<ResidencyStatus>);

struct ModelSpec {
  const char* family = "";
  int total_blocks = 0;
  int spatial_multiple = 16;
  int latent_channels = 16;
  float default_fps = 0.f;
  bool supports_video = false;
  bool supports_audio = false;
  bool requires_prompt = true;
  bool is_upscaler = false;
  bool supports_image = true;
  bool supports_controlnet = false;
  bool supports_dials = false;
  bool supports_prompt_refs = false;
  bool supports_spectral_trace = false;
  bool supports_streaming_source = false;
  bool supports_streaming_sink = false;
  std::size_t min_vram_bytes = 0;
};

struct ProbedModel {
  const struct Family* family = nullptr;
  ModelSpec spec{};
  std::uint64_t total_bytes = 0;
};

struct RenderMeta {
  std::string family;
  std::string model = "tela";
  std::string quant = "int8";
};

struct RenderResult {
  std::vector<std::uint8_t> frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
  std::vector<float> audio;
  int audio_rate = 0;
  std::vector<float> latent;
  int latent_c = 0;
  int latent_t = 0;
  int latent_h = 0;
  int latent_w = 0;
  std::vector<float> audio_latent;
  std::vector<float> audio_state;
  std::array<int, 4> audio_latent_shape{};
  int audio_latent_ndim = 0;
  int is_cache_hit = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double restore_ms = 0.0;
  std::vector<double> step_ms;
  std::size_t peak_bytes = 0;
  bool streamed_output = false;
};

struct PreviewFramesView {
  const std::uint8_t* rgb = nullptr;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
};

struct ProgressBand {
  int index = 0;
  int count = 1;
  double start = 0.0;
  double end = 1.0;
};

inline std::vector<ProgressBand> compute_progress_bands(std::span<const double> weights) {
  if (weights.empty()) return {{0, 1, 0.0, 1.0}};
  double total = 0.0;
  for (double w : weights)
    if (std::isfinite(w) && w > 0.0) total += w;
  const int n = static_cast<int>(weights.size());
  std::vector<ProgressBand> bands;
  bands.reserve(weights.size());
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    const double raw = weights[static_cast<std::size_t>(i)];
    const double w = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
    const double lo = (total > 0.0) ? (acc / total) : (double(i) / double(n));
    acc += w;
    const double hi = (i + 1 == n) ? 1.0 : ((total > 0.0) ? (acc / total) : (double(i + 1) / double(n)));
    bands.push_back({i, n, std::clamp(lo, 0.0, 1.0), std::clamp(hi, std::clamp(lo, 0.0, 1.0), 1.0)});
  }
  return bands;
}

class ProgressBandTracker {
 public:
  ProgressBand current() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return band_;
  }
  void set(ProgressBand b) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    band_ = b;
  }
  void reset() noexcept { set({}); }

 private:
  mutable std::mutex mu_;
  ProgressBand band_{};
};

class ScopedProgressBand {
 public:
  ScopedProgressBand(ProgressBandTracker* tracker, ProgressBand sub) noexcept : tracker_(tracker) {
    if (!tracker_) return;
    prev_ = tracker_->current();
    const double span = std::max(0.0, prev_.end - prev_.start);
    const double lo = std::clamp(prev_.start + std::clamp(sub.start, 0.0, 1.0) * span, prev_.start, prev_.end);
    const double hi = std::clamp(prev_.start + std::clamp(sub.end, 0.0, 1.0) * span, lo, prev_.end);
    const bool parent_multi = prev_.count > 1;
    const int eff_idx = parent_multi ? (prev_.index * std::max(1, sub.count) + std::max(0, sub.index)) : sub.index;
    const int eff_cnt = parent_multi ? (prev_.count * std::max(1, sub.count)) : std::max(1, sub.count);
    tracker_->set({eff_idx, eff_cnt, lo, hi});
  }
  ~ScopedProgressBand() noexcept {
    if (tracker_) tracker_->set(prev_);
  }
  ScopedProgressBand(const ScopedProgressBand&) = delete;
  ScopedProgressBand& operator=(const ScopedProgressBand&) = delete;

 private:
  ProgressBandTracker* tracker_ = nullptr;
  ProgressBand prev_{};
};

struct Pipeline {
  virtual ~Pipeline() = default;
  virtual ModelSpec spec() const = 0;
  virtual RenderMeta meta() const = 0;
  virtual void configure(const Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                         tela_progress_fn fn, void* ctx) = 0;
  virtual RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) = 0;
  RenderResult render(const tela_inputs& in, const RenderIO& io, cudaStream_t stream, tela_progress_fn fn, void* ctx) {
    return render_stream(in, io, stream, fn, ctx);
  }
  virtual RenderResult render_stream(const tela_inputs& in, const RenderIO& io, cudaStream_t stream,
                                     tela_progress_fn fn, void* ctx) {
    if (io.source || io.sink) {
      throw std::runtime_error(std::string(spec().family ? spec().family : "pipeline") +
                               ": streaming FrameSource/FrameSink is not supported");
    }
    return render(in, stream, fn, ctx);
  }
  virtual void free_vram(cudaStream_t stream) = 0;
  virtual void release_vram(cudaStream_t stream) noexcept = 0;
  virtual void set_cancel_flag(const std::atomic<bool>* flag) noexcept { (void)flag; }
  virtual void set_progress_tracker(ProgressBandTracker* tracker) noexcept { (void)tracker; }
  virtual std::size_t vram_mapped_bytes() const noexcept { return 0; }
  virtual ResidencyStatus residency_status() const noexcept { return {}; }
  virtual PreviewFramesView preview_frames() const noexcept { return {}; }
};

struct Family {
  const char* name = "";
  std::optional<ModelSpec> (*probe)(const Safetensors& ckpt) = nullptr;
  std::span<const OptionDef> (*options)() noexcept = nullptr;
  void (*validate)(const Options& opts) = nullptr;
  std::filesystem::path (*find_default_ckpt)(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) = nullptr;
  std::unique_ptr<Pipeline> (*create)() = nullptr;
  void (*quantize)(const Options& opts, const std::filesystem::path& out, cudaStream_t stream,
                   tela_progress_fn fn, void* ctx) = nullptr;
  std::filesystem::path (*resolve_alias)(std::string_view alias, std::span<const parse::ModelRoot> roots) = nullptr;
  DecodeSummary (*decode_latents)(const DecodeBuild& req) = nullptr;
};

std::span<const Family> families();
const Family* probe_family_path(const std::filesystem::path& path);
std::optional<ProbedModel> probe_model(const std::filesystem::path& path);
std::filesystem::path resolve_upscaler_path(const std::filesystem::path& spec,
                                            std::span<const parse::ModelRoot> roots, bool emit_log = true);
bool codec_gazer_available();

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct ProgressMeta {
  const char* gpu_name = nullptr;
  const char* quant = nullptr;
  int cc = 0;
  int resident_blocks = 0;
  int total_blocks = 0;
  std::size_t vram_budget = 0;
  double stage_ms = 0.0;
  double encode_ms = -1.0;
  double dit_ms = -1.0;
  double decode_ms = -1.0;
};

inline void emit_progress(tela_progress_fn fn, void* ctx, tela_stage stage, int step = 0, int steps = 0, int block = 0,
                          int blocks = 0, int width = 0, int height = 0, int frames = 0,
                          const ProgressMeta& meta = {}, void* cuda_stream = nullptr) noexcept {
  if (!fn) return;
  tela_progress_event ev{};
  ev.stage = stage;
  ev.step = step;
  ev.steps = steps;
  ev.block = block;
  ev.blocks = blocks;
  ev.width = width;
  ev.height = height;
  ev.frames = frames;
  ev.gpu_name = meta.gpu_name;
  ev.quant = meta.quant;
  ev.cc = meta.cc;
  ev.resident_blocks = meta.resident_blocks;
  ev.total_blocks = meta.total_blocks;
  ev.vram_budget = meta.vram_budget;
  ev.stage_ms = meta.stage_ms;
  ev.encode_ms = meta.encode_ms;
  ev.dit_ms = meta.dit_ms;
  ev.decode_ms = meta.decode_ms;
  ev.cuda_stream = cuda_stream;
  fn(ctx, &ev);
}

struct MediaInputView {
  const std::uint8_t* rgb = nullptr;
  int frames = 0;
  int height = 0;
  int width = 0;
  float fps = 0.f;
};

inline MediaInputView require_media_input(const tela_inputs& in, std::string_view tag) {
  if (in.guide && in.guide_frames > 0 && in.guide_width > 0 && in.guide_height > 0) {
    return {in.guide, in.guide_frames, in.guide_height, in.guide_width, in.guide_fps};
  }
  if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) {
    return {in.sheet, 1, in.sheet_height, in.sheet_width, 0.f};
  }
  throw parse::ValidationError(std::string(tag) + ": requires -i / --ref <image|video> input");
}

inline std::size_t current_vram_used_bytes(int device = -1) noexcept {
  return cuda::self_used_bytes(device);
}

}
