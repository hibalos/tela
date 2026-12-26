#pragma once

#include "text/tokenizer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::text {

inline constexpr std::size_t k_parallel_min_bytes = 64u * 1024u;
inline constexpr std::size_t k_stable_chunk_bytes = 16u * 1024u;

struct WorkChunk {
    std::size_t byte_begin = 0;
    std::size_t byte_end = 0;
    std::size_t seg_index = 0;
};

using PieceCallback = void (*)(void* ctx, std::span<const std::string_view> pieces);

const std::array<std::uint16_t, 128>& ascii_class_table() noexcept;
std::uint16_t classify_codepoint(std::int32_t cp) noexcept;

void scan_pieces(std::string_view text, Tokenizer::SplitRule rule, PieceCallback emit, void* ctx);
void split_ordinary_chunks(std::string_view seg, std::size_t base_offset, std::size_t seg_index,
                           Tokenizer::SplitRule rule, std::vector<WorkChunk>& out);

}  // namespace seppia::text
