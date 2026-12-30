#pragma once

#include <cstddef>
#include <cstdint>

namespace tela::conv {

enum class Path : std::uint8_t { base, fast };
inline constexpr std::size_t k_path_count = static_cast<std::size_t>(Path::fast) + 1;
static_assert(k_path_count == 2 && static_cast<std::size_t>(Path::base) == 0);

enum class Format : std::uint8_t {
  fp16,
  int8,
  int8_rot,
};
inline constexpr std::size_t k_format_count = static_cast<std::size_t>(Format::int8_rot) + 1;
static_assert(k_format_count == 3 && static_cast<std::size_t>(Format::fp16) == 0);

struct Shape {
  int n = 0, d = 0, h = 0, w = 0, c = 0;
};

struct Pad {
  int front = 0, top = 0, bottom = 0, left = 0, right = 0;
};

}  // namespace tela::conv
