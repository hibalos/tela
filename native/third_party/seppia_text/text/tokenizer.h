#pragma once

#include <cstdint>

namespace seppia::text {

struct Tokenizer {
  enum class SplitRule : std::uint8_t { gpt4_o200k, qwen2, cjk_numeric_v1, tekken_v15 };
};

}  // namespace seppia::text
