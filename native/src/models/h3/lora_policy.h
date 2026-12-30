#pragma once

#include "core/safetensors.h"
#include "lora/lora.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace tela::model {

struct OverlayAliasMatch {
  std::string name;
  bool swap_row_halves = false;
};

std::optional<lora::Alias> h3_lora_alias(std::string_view raw_key);
std::optional<OverlayAliasMatch> resolve_h3_overlay_name(const Safetensors& overlay, std::string_view overlay_root,
                                                         std::string_view rel_name);
bool is_h3_overlay_tensor(std::string_view tensor_name);
bool is_h3_basis_tensor(std::string_view tensor_name) noexcept;
lora::KeyOps lora_policy() noexcept;

bool has_dit_overlay_tensors(const std::filesystem::path& path);
bool has_dit_adapter_tensors(const std::filesystem::path& path);
bool has_h3_basis_head(const std::filesystem::path& path);

}
