#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/seedvr2/config.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

namespace tela::models::seedvr2 {

struct Options {
  std::filesystem::path vae;
  float scale = 2.0f;
  ColorFixKind color_fix = ColorFixKind::lab;
  int batch_frames = 0;
  int temporal_overlap = 2;
  int tile_size = 0;
  int tile_overlap = 64;
  float noise_scale = 1.0f;
  int steps = 1;
  float cfg = 1.0f;
  std::optional<std::uint64_t> seed;
  std::optional<linear::Format> quant;

  bool operator==(const Options&) const = default;
};

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);
Options parse(const engine::Options& base);
std::filesystem::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots);
std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
void validate(const engine::Options& base);

}
