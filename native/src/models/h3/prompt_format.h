#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace tela::model::prompt_format {

inline constexpr std::string_view k_video_picture_label = "<Picture %d>: ";
inline constexpr std::string_view k_image_picture_label = "Picture %d: ";
inline constexpr std::string_view k_video_tag = "<Video {}>: ";
inline constexpr std::string_view k_audio_tag = "<Audio {}>: ";
inline constexpr std::string_view k_seconds_tag = "<{:.1f} seconds>";

std::span<const std::pair<std::string_view, std::int32_t>> added_tokens();

text_encoder::Tokens format_sheets(const seppia::text::Tokenizer& tok, std::span<const text_encoder::Picture> sheets,
                                   const text_encoder::Config& cfg,
                                   std::string_view picture_label = k_video_picture_label);

text_encoder::Tokens format_sheets(const seppia::text::Tokenizer& tok, const text_encoder::Picture& sheet,
                                   const text_encoder::Config& cfg,
                                   std::string_view picture_label = k_video_picture_label);

text_encoder::Tokens format_clip(const seppia::text::Tokenizer& tok, const text_encoder::Clip& clip,
                                 const text_encoder::Config& cfg, int prefix_rows, float prefix_position);

text_encoder::Batch encode(text_encoder::Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix = true,
                           std::string_view picture_label = k_video_picture_label);

text_encoder::Batch encode(text_encoder::Encoder& encoder, const text_encoder::Picture& sheet,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix = true,
                           std::string_view picture_label = k_video_picture_label);

}
