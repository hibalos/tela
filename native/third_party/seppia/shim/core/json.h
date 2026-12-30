#pragma once

#include "../../../../src/core/json.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string_view>

namespace seppia::parse {

inline constexpr int k_default_json_max_depth = 64;
inline constexpr std::size_t k_default_json_max_bytes = std::size_t{64} << 20;

template <class JsonT = nlohmann::json>
[[nodiscard]] JsonT json_checked(std::string_view raw, int max_depth = k_default_json_max_depth,
                                 std::size_t max_bytes = k_default_json_max_bytes) {
  const std::size_t effective_bytes =
      max_bytes == 0 ? std::numeric_limits<std::size_t>::max() : max_bytes;
  return ::tela::parse::detail::parse_checked_as<JsonT>(raw, effective_bytes, max_depth);
}

template <class JsonT = nlohmann::json>
[[nodiscard]] std::optional<JsonT> try_json_checked(
    std::string_view raw, int max_depth = k_default_json_max_depth,
    std::size_t max_bytes = k_default_json_max_bytes) {
  const std::size_t effective_bytes =
      max_bytes == 0 ? std::numeric_limits<std::size_t>::max() : max_bytes;
  try {
    return ::tela::parse::detail::parse_checked_as<JsonT>(raw, effective_bytes, max_depth);
  } catch (const ::tela::parse::ValidationError&) {
    return std::nullopt;
  }
}

}  // namespace seppia::parse
