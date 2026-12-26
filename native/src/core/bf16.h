#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

namespace tela::bf16 {

inline float to_f32(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t from_f32(float f) noexcept {
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

template <class Bf16>
  requires(sizeof(Bf16) == sizeof(std::uint16_t) && std::is_trivially_copyable_v<Bf16> && !std::is_integral_v<Bf16>)
inline float to_f32(const Bf16& v) noexcept {
  return to_f32(std::bit_cast<std::uint16_t>(v));
}

template <class Bf16>
  requires(sizeof(Bf16) == sizeof(std::uint16_t) && std::is_trivially_copyable_v<Bf16> && !std::is_integral_v<Bf16>)
inline Bf16 from_f32(float f) noexcept {
  return std::bit_cast<Bf16>(from_f32(f));
}

}  // namespace tela::bf16
