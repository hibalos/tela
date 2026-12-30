#pragma once

#include "../../../../src/core/math.h"

#include <cstddef>
#include <cstdint>

namespace seppia::math {

constexpr bool is_pow2(std::size_t x) noexcept { return ::tela::is_pow2(x); }

inline bool overlaps(const void* a, std::size_t a_bytes, const void* b,
                     std::size_t b_bytes) noexcept {
  if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
  return ::tela::overlaps(a, a_bytes, b, b_bytes);
}

template <class T, class U>
constexpr T ceil_div(T value, U divisor) noexcept {
  return ::tela::div_up(value, divisor);
}

template <class T, class U>
constexpr T align_up(T value, U alignment) noexcept {
  return ::tela::round_up(value, alignment);
}

constexpr std::uint64_t fmix64(std::uint64_t x) noexcept {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
  return fmix64(x + 0x9e3779b97f4a7c15ULL);
}

}  // namespace seppia::math
