#include "seppia_pretokenize.h"

#include "text/pretokenize.h"
#include "text/unicode.h"

namespace tela::text::seppia_bridge {
namespace {

static_assert(k_parallel_min_bytes == seppia::text::k_parallel_min_bytes);
static_assert(k_stable_chunk_bytes == seppia::text::k_stable_chunk_bytes);

constexpr seppia::text::Tokenizer::SplitRule to_seppia_rule(SplitRule rule) noexcept {
  switch (rule) {
    case SplitRule::gpt4_o200k: return seppia::text::Tokenizer::SplitRule::gpt4_o200k;
    case SplitRule::qwen2: return seppia::text::Tokenizer::SplitRule::qwen2;
    case SplitRule::cjk_numeric_v1: return seppia::text::Tokenizer::SplitRule::cjk_numeric_v1;
    case SplitRule::tekken_v15: return seppia::text::Tokenizer::SplitRule::tekken_v15;
  }
  return seppia::text::Tokenizer::SplitRule::qwen2;
}

}  // namespace

void scan_pieces(std::string_view text, SplitRule rule, PieceCallback emit, void* ctx) {
  seppia::text::scan_pieces(text, to_seppia_rule(rule), emit, ctx);
}

void split_ordinary_chunks(std::string_view seg, std::size_t base_offset, std::size_t seg_index,
                           SplitRule rule, std::vector<WorkChunk>& out) {
  std::vector<seppia::text::WorkChunk> raw;
  seppia::text::split_ordinary_chunks(seg, base_offset, seg_index, to_seppia_rule(rule), raw);
  out.reserve(out.size() + raw.size());
  for (const seppia::text::WorkChunk& chunk : raw) {
    out.push_back(WorkChunk{chunk.byte_begin, chunk.byte_end, chunk.seg_index});
  }
}

namespace unicode {

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset, std::string_view context) {
  const seppia::text::unicode::CodepointSpan span =
      seppia::text::unicode::utf8_codepoint_at(text, offset, context);
  return CodepointSpan{span.value, span.offset, span.length};
}

std::string codepoint_to_utf8(std::int32_t codepoint) {
  return seppia::text::unicode::codepoint_to_utf8(codepoint);
}

void append_utf8(std::string& out, std::int32_t codepoint) {
  seppia::text::unicode::append_utf8(out, codepoint);
}

std::string utf8_lossy(std::string_view bytes) {
  return seppia::text::unicode::utf8_lossy(bytes);
}

bool is_valid_utf8(std::string_view bytes) noexcept {
  return seppia::text::unicode::is_valid_utf8(bytes);
}

std::string normalize_nfc(std::string_view raw_utf8) {
  return seppia::text::unicode::normalize_nfc(raw_utf8);
}

}  // namespace unicode

}  // namespace tela::text::seppia_bridge
