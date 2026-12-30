#pragma once

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string_view>

namespace tela::parse {

inline constexpr std::size_t k_default_max_json_bytes = std::size_t(16) << 20;
inline constexpr int k_default_max_json_depth = 64;

namespace detail {

inline void check_bounds(std::string_view sv, std::size_t max_bytes, int max_depth) {
  if (sv.size() > max_bytes) {
    throw ValidationError("json payload exceeds max_bytes limit", "json");
  }
  if (max_depth < 0) {
    throw ValidationError("json max_depth must be non-negative", "json");
  }
  bool in_string = false;
  bool escaped = false;
  int depth = 0;
  for (const char ch : sv) {
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        in_string = false;
      }
      continue;
    }
    if (ch == '"') {
      in_string = true;
    } else if (ch == '{' || ch == '[') {
      if (++depth > max_depth) {
        throw ValidationError("json nesting exceeds max_depth limit", "json");
      }
    } else if (ch == '}' || ch == ']') {
      if (depth > 0) --depth;
    }
  }
}

template <class JsonT>
JsonT parse_checked_as(std::string_view sv, std::size_t max_bytes, int max_depth) {
  check_bounds(sv, max_bytes, max_depth);
  JsonT out = JsonT::parse(sv.data(), sv.data() + sv.size(), nullptr, false);
  if (out.is_discarded()) {
    throw ValidationError("malformed json", "json");
  }
  return out;
}

}  // namespace detail

inline nlohmann::json json_checked(std::string_view sv, std::size_t max_bytes = k_default_max_json_bytes,
                                   int max_depth = k_default_max_json_depth) {
  return detail::parse_checked_as<nlohmann::json>(sv, max_bytes, max_depth);
}

inline nlohmann::ordered_json ordered_json_checked(std::string_view sv,
                                                   std::size_t max_bytes = k_default_max_json_bytes,
                                                   int max_depth = k_default_max_json_depth) {
  return detail::parse_checked_as<nlohmann::ordered_json>(sv, max_bytes, max_depth);
}

}  // namespace tela::parse
