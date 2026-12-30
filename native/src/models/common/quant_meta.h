#pragma once

#include "core/safetensors.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace tela::quant {

std::array<std::string_view, 3> safetensors_prefixes() noexcept;

struct ComfyQuantSpec {
  std::string format;
  std::optional<bool> convrot;
  int convrot_groupsize = 0;
  int group_size = 0;
  std::string source;
};

bool is_power_of_four(std::int64_t value) noexcept;
bool has_comfy_quant(const Safetensors& st, std::string_view prefix);
std::optional<ComfyQuantSpec> parse_comfy_quant(const Safetensors& st, std::string_view prefix);
int require_convrot_groupsize(const Safetensors& st, std::string_view prefix, int cols,
                              std::string_view expected_format = "int8_tensorwise");
void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols,
                        std::string_view expected_format = "int8_tensorwise");

}  // namespace tela::quant
