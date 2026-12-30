#pragma once

#include "engine/media.h"
#include "engine/pipeline_types.h"
#include "spec/render_spec.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {

inline constexpr std::size_t k_max_shots = 64;

struct ShotEntry {
  RenderSpec spec;
  RefBundle refs;
  bool has_refs = false;
  std::optional<bool> chain;
  bool has_seed = false;
  bool has_cfg = false;
};

struct ShotFrames {
  std::string first = "off";
  std::string last = "off";
  bool chains_prev = false;
};

struct ShotRenderContext {
  std::size_t index = 0;
  std::size_t total = 0;
  RenderSpec spec;
  RefBundle eff_refs;
  std::filesystem::path shot_mp4;
  std::filesystem::path last_frame_png;
  std::function<void(int)> on_progress;
};

struct ShotRenderOutput {
  int frames = 0;
  int width = 0;
  int height = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double restore_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double io_ms = 0.0;
  bool cache_hit = false;
  int audio_samples = 0;
  int audio_rate = 0;
  bool wrote_last_frame = false;
};

struct ShotRunStats {
  int frames = 0;
  int width = 0;
  int height = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double restore_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double io_ms = 0.0;
  bool cache_hit = false;
  int audio_samples = 0;
  int audio_rate = 0;
};

using ShotConcatFn = std::function<void(std::span<const std::filesystem::path>, const ShotRunStats&)>;

int resolve_frames_for_fps(const RenderSpec& spec, double fps);
bool is_off_token(std::string_view s);
bool is_inactive_latent_only_val(std::string_view v);
std::string active_latent_only_key(std::span<const std::string> opts, const engine::Family* family = nullptr);
bool is_decode_disabled(std::span<const std::string> opts);
std::string role_key(engine::OptionRole role, const engine::Family* family = nullptr);
std::string role_value(std::span<const std::string> opts, engine::OptionRole role,
                       const engine::Family* family = nullptr);

std::vector<ShotEntry> parse_shots_array(const nlohmann::json& arr, SpecMode policy,
                                         const engine::Family* family = nullptr,
                                         const MediaResolver* resolver = nullptr);
std::vector<ShotEntry> load_shots_json(const std::string& raw, SpecMode policy = SpecMode::local_fs,
                                       const engine::Family* family = nullptr,
                                       const MediaResolver* resolver = nullptr);

ShotFrames resolve_shot_frames(const ShotEntry& sh, std::string_view cli_ff, std::string_view cli_lf,
                               std::string_view ff_key, std::string_view lf_key, std::size_t idx, std::size_t total);

void validate_shot_media_upfront(std::span<const ShotEntry> shots, const engine::Family* family = nullptr);
void validate_shots_upfront(const RenderSpec& base, const RefBundle& base_refs, std::span<const ShotEntry> shots,
                            SpecMode policy, const engine::Family* family = nullptr,
                            const engine::ModelSpec* model_spec = nullptr);

ShotRunStats execute_shots(const RenderSpec& base, const RefBundle& base_refs, std::span<const ShotEntry> shots,
                           double default_fps, const std::filesystem::path& output_mp4, std::string_view metadata_json,
                           const engine::Family* family, const std::function<void(int)>& on_progress,
                           const std::function<ShotRenderOutput(const ShotRenderContext&)>& render_shot,
                           const std::filesystem::path& work_root = {}, const ShotConcatFn& concat_fn = {});

}
