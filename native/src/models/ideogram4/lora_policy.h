#pragma once

#include "lora/lora.h"
#include "models/ideogram4/config.h"

#include <optional>
#include <string_view>

namespace tela::models::ideogram4 {

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key);
lora::KeyOps lora_policy(const ArchConfig& arch) noexcept;

}
