#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <utility>

namespace tela::linear {

enum class Format : std::uint8_t {
  int8,
  bf16,
  int4,
  nvfp4,
};
inline constexpr std::size_t k_format_count = static_cast<std::size_t>(Format::nvfp4) + 1;
static_assert(k_format_count == 4 && static_cast<std::size_t>(Format::int8) == 0);
inline constexpr std::pair<std::string_view, Format> format_names[] = {
    {"int8", Format::int8}, {"bf16", Format::bf16}, {"int4", Format::int4}, {"nvfp4", Format::nvfp4}};
static_assert(std::size(format_names) == k_format_count);

enum class Path : std::uint8_t { base, w4a8 };
inline constexpr std::size_t k_path_count = static_cast<std::size_t>(Path::w4a8) + 1;
static_assert(k_path_count == 2 && static_cast<std::size_t>(Path::base) == 0);
inline constexpr std::pair<std::string_view, Path> path_names[] = {{"base", Path::base}, {"w4a8", Path::w4a8}};
static_assert(std::size(path_names) == k_path_count);

inline constexpr bool is_quantized(Format format) noexcept {
  return format == Format::int8 || format == Format::int4 || format == Format::nvfp4;
}

enum class Input : std::uint8_t {
  plain,
  swiglu,
  gelu_tanh,
};
inline constexpr std::size_t k_input_count = static_cast<std::size_t>(Input::gelu_tanh) + 1;
static_assert(k_input_count == 3 && static_cast<std::size_t>(Input::plain) == 0);
inline constexpr std::pair<std::string_view, Input> input_names[] = {
    {"plain", Input::plain}, {"swiglu", Input::swiglu}, {"gelu_tanh", Input::gelu_tanh}};
static_assert(std::size(input_names) == k_input_count);

enum class SwiGLUQuantGate : std::uint8_t { ready, old_arch, small_smem, unsupported_format, unknown };
inline constexpr std::size_t k_swiglu_quant_gate_count = static_cast<std::size_t>(SwiGLUQuantGate::unknown) + 1;
static_assert(k_swiglu_quant_gate_count == 5 && static_cast<std::size_t>(SwiGLUQuantGate::ready) == 0);

enum class QuantMode : std::uint8_t {
  bf16,
  int8,
  w4a4,
  w4a8,
  nvfp4,
  nvfp4_w4a8,
  moe_w4a8_signmag,
};
inline constexpr std::size_t k_quant_mode_count = static_cast<std::size_t>(QuantMode::moe_w4a8_signmag) + 1;
static_assert(k_quant_mode_count == 7 && static_cast<std::size_t>(QuantMode::bf16) == 0);
static_assert(k_quant_mode_count <= 32);
inline constexpr std::pair<std::string_view, QuantMode> quant_mode_names[] = {
    {"bf16", QuantMode::bf16},
    {"int8", QuantMode::int8},
    {"w4a4", QuantMode::w4a4},
    {"w4a8", QuantMode::w4a8},
    {"nvfp4", QuantMode::nvfp4},
    {"nvfp4_w4a8", QuantMode::nvfp4_w4a8},
    {"moe_w4a8_signmag", QuantMode::moe_w4a8_signmag},
};
static_assert(std::size(quant_mode_names) == k_quant_mode_count);

}  // namespace tela::linear
