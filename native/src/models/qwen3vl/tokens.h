#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::text_encoder {

struct Tokens {
  std::vector<std::int32_t> ids;
  std::vector<Grid> grids;
  std::vector<std::int32_t> vision;
  std::vector<std::uint8_t> tags;
  std::vector<float> positions;
  float next = 0;
};

std::pair<int, int> smart_resize(int height, int width, int patch, int merge);
void append_text(Tokens& out, const text::Tokenizer& tokenizer, std::string_view text);
void append_vision(Tokens& out, const text::Tokenizer& tokenizer, int height, int width, int patch, int merge,
                   std::vector<std::pair<int, int>>& spans);
void fill_positions(Tokens& out, std::span<const std::pair<int, int>> spans, int prefix_rows, float prefix_position,
                    int merge);

std::vector<float2> rope(std::span<const float> positions, int rows, const Config& cfg);
std::vector<float2> rope(const Tokens& tokens, const Config& cfg);

}
