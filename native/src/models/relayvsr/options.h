#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/relayvsr/config.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

namespace tela::models::relayvsr {

struct Options {
  std::filesystem::path vae;
  std::optional<float> scale;
  float detail = 1.0f;
  int interval = k_default_keyframe_interval;
  std::optional<std::uint64_t> seed;
  std::optional<linear::Format> quant;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
FlashConfig probe_flash_config(const Safetensors& st, int expected_upscale_factor);
engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);
Options parse(const engine::Options& base);
linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);
void check_scale_match(const Options& opts, int upscale_factor);
std::filesystem::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots);
std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, int upscale_factor = 2,
                                       bool emit_log = true);
void validate(const engine::Options& base);

}
