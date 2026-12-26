#pragma once

#ifndef __CPROVER__
#include "core/math.h"
#include <algorithm>
#include <concepts>
#include <optional>
#include <stdexcept>
#include <utility>
#endif

#include <cstddef>
#include <limits>

namespace tela {
#ifndef __CPROVER__
namespace checked {

template <std::integral T>
constexpr T narrow(std::integral auto value) {
  if (std::cmp_less(value, 0) || !std::in_range<T>(value)) throw std::overflow_error("count out of range");
  return static_cast<T>(value);
}
constexpr std::size_t add(std::integral auto a, std::integral auto b) {
  const auto x = narrow<std::size_t>(a), y = narrow<std::size_t>(b);
  if (x > std::numeric_limits<std::size_t>::max() - y) throw std::overflow_error("sum overflow");
  return x + y;
}
constexpr std::size_t mul(std::integral auto a, std::integral auto b) {
  const auto x = narrow<std::size_t>(a), y = narrow<std::size_t>(b);
  if (y != 0 && x > std::numeric_limits<std::size_t>::max() / y) throw std::overflow_error("product overflow");
  return x * y;
}
constexpr std::size_t ceil_div(std::integral auto value, std::integral auto divisor) {
  const auto unit = narrow<std::size_t>(divisor);
  if (unit == 0) throw std::invalid_argument("zero divisor");
  return div_up(narrow<std::size_t>(value), unit);
}
constexpr std::size_t round_up(std::integral auto value, std::integral auto unit) {
  return mul(ceil_div(value, unit), unit);
}
constexpr std::size_t align_up(std::integral auto value, std::integral auto alignment) {
  if (!is_pow2(narrow<std::size_t>(alignment))) throw std::invalid_argument("alignment must be a power of two");
  return round_up(value, alignment);
}

}  // namespace checked
#endif

namespace vram {

constexpr std::size_t k_size_max = std::numeric_limits<std::size_t>::max();
constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept { return a > k_size_max - b ? k_size_max : a + b; }
constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept { return a > b ? a - b : std::size_t{0}; }
constexpr std::size_t usable_with_floor(std::size_t free_bytes, std::size_t floor_bytes, std::size_t cap_bytes,
                                        std::size_t fixed_bytes = 0, std::size_t owned_bytes = 0) noexcept {
  return sat_sub(cap_bytes && sat_sub(cap_bytes, owned_bytes) < sat_sub(free_bytes, floor_bytes)
                     ? sat_sub(cap_bytes, owned_bytes)
                     : sat_sub(free_bytes, floor_bytes),
                 fixed_bytes);
}
constexpr bool fits(std::size_t budget, std::size_t a, std::size_t b, std::size_t c, std::size_t d) noexcept {
  return a <= budget && b <= budget - a && c <= budget - a - b && d <= budget - a - b - c;
}

#ifndef __CPROVER__
inline constexpr std::size_t k_min_safety_bytes = std::size_t(128) << 20;
inline constexpr std::size_t k_max_safety_bytes = std::size_t(512) << 20;

constexpr std::size_t safety_bytes(std::size_t raw) noexcept {
  return std::clamp(raw / 16, k_min_safety_bytes, k_max_safety_bytes);
}
constexpr std::size_t wddm_steady_floor_bytes(std::size_t total_vram_bytes) noexcept {
  if (total_vram_bytes < (std::size_t(6) << 30)) return std::size_t(448) << 20;
  if (total_vram_bytes < (std::size_t(10) << 30)) return std::size_t(640) << 20;
  return total_vram_bytes < (std::size_t(15) << 30) ? (std::size_t(960) << 20) : (std::size_t(1280) << 20);
}
constexpr std::size_t steady_floor_bytes(bool is_wddm, std::size_t total_vram_bytes,
                                         std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
  return explicit_reserve_bytes.value_or(is_wddm ? wddm_steady_floor_bytes(total_vram_bytes) : k_min_safety_bytes);
}
constexpr std::size_t startup_floor_bytes(bool is_wddm, std::size_t usable_free_bytes, std::size_t total_vram_bytes,
                                          std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
  if (explicit_reserve_bytes) return *explicit_reserve_bytes;
  return std::max(safety_bytes(usable_free_bytes), steady_floor_bytes(is_wddm, total_vram_bytes));
}
constexpr std::size_t budget_from_raw(std::size_t raw) noexcept { return sat_sub(raw, safety_bytes(raw)); }
#endif

}  // namespace vram
}  // namespace tela
