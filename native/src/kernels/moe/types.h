#pragma once

#include <cstddef>
#include <cstdint>

namespace tela::kernels::moe {

enum class Format : std::uint8_t { bf16, w4a8_signmag };
inline constexpr std::size_t k_format_count = static_cast<std::size_t>(Format::w4a8_signmag) + 1;
static_assert(k_format_count == 2 && static_cast<std::size_t>(Format::bf16) == 0);

enum class ActKind : std::uint8_t { gelu_exact };
inline constexpr std::size_t k_act_kind_count = static_cast<std::size_t>(ActKind::gelu_exact) + 1;
static_assert(k_act_kind_count == 1 && static_cast<std::size_t>(ActKind::gelu_exact) == 0);

}  // namespace tela::kernels::moe
