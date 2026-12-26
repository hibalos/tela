#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::text::seppia_bridge {

inline constexpr std::size_t k_parallel_min_bytes = 64u * 1024u;
inline constexpr std::size_t k_stable_chunk_bytes = 16u * 1024u;

enum class SplitRule : std::uint8_t { gpt4_o200k, qwen2, cjk_numeric_v1, tekken_v15 };

struct WorkChunk {
  std::size_t byte_begin = 0;
  std::size_t byte_end = 0;
  std::size_t seg_index = 0;
};

using PieceCallback = void (*)(void* ctx, std::span<const std::string_view> pieces);

void scan_pieces(std::string_view text, SplitRule rule, PieceCallback emit, void* ctx);
void split_ordinary_chunks(std::string_view seg, std::size_t base_offset, std::size_t seg_index,
                           SplitRule rule, std::vector<WorkChunk>& out);

namespace unicode {

struct CodepointSpan {
  std::int32_t value = 0;
  std::size_t offset = 0;
  std::size_t length = 0;
};

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);
void append_utf8(std::string& out, std::int32_t codepoint);
std::string utf8_lossy(std::string_view bytes);
bool is_valid_utf8(std::string_view bytes) noexcept;
std::string normalize_nfc(std::string_view raw_utf8);

}  // namespace unicode

}  // namespace tela::text::seppia_bridge
