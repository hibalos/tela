#include "seppia_pretokenize.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bridge = tela::text::seppia_bridge;
namespace uni = tela::text::seppia_bridge::unicode;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

std::vector<std::string> collect_pieces(std::string_view text, bridge::SplitRule rule) {
  std::vector<std::string> out;
  auto emit = [](void* ctx, std::span<const std::string_view> pieces) {
    auto* dst = static_cast<std::vector<std::string>*>(ctx);
    for (std::string_view p : pieces) dst->emplace_back(p);
  };
  bridge::scan_pieces(text, rule, emit, &out);
  return out;
}

std::string join_pieces(const std::vector<std::string>& pieces) {
  std::string joined;
  for (const std::string& p : pieces) joined += p;
  return joined;
}

void test_all_split_rules() {
  const std::string sample =
      "HelloWorld! don't I'm we'll 1234567\n  \n\t中文テスト 987654 café 👋🌍\r\n";

  const bridge::SplitRule rules[] = {
      bridge::SplitRule::gpt4_o200k,
      bridge::SplitRule::qwen2,
      bridge::SplitRule::cjk_numeric_v1,
      bridge::SplitRule::tekken_v15,
  };
  for (bridge::SplitRule rule : rules) {
    const auto pieces = collect_pieces(sample, rule);
    require(!pieces.empty(), "scan_pieces emitted pieces");
    require(join_pieces(pieces) == sample, "scan_pieces is byte-exact lossless");
  }

  const auto qwen_digits = collect_pieces("1234567", bridge::SplitRule::qwen2);
  require(qwen_digits == (std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7"}), "qwen2 1-digit split");

  const auto gpt4_digits = collect_pieces("1234567", bridge::SplitRule::gpt4_o200k);
  require(gpt4_digits == (std::vector<std::string>{"123", "456", "7"}), "gpt4_o200k LTR 3-digit split");

  const auto tekken_digits = collect_pieces("1234567", bridge::SplitRule::tekken_v15);
  require(tekken_digits == (std::vector<std::string>{"1", "234", "567"}), "tekken_v15 RTL 3-digit split");

  const auto cjk_pieces = collect_pieces("中文テスト1234", bridge::SplitRule::cjk_numeric_v1);
  require(cjk_pieces == (std::vector<std::string>{"中文テスト", "123", "4"}), "cjk_numeric_v1 CJK + 3-digit split");

  bool threw = false;
  try {
    (void)collect_pieces(std::string_view("\xFF\xFE", 2), bridge::SplitRule::qwen2);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "scan_pieces rejects invalid UTF-8");
}

void test_chunk_splitting_parity() {
  std::string doc;
  doc.reserve(80u * 1024u);
  int line = 0;
  while (doc.size() < 76u * 1024u) {
    doc += "Line " + std::to_string(line++) + ": HelloWorld don't 1234567 café 中文テスト.\n";
  }

  const bridge::SplitRule rules[] = {
      bridge::SplitRule::gpt4_o200k,
      bridge::SplitRule::qwen2,
      bridge::SplitRule::cjk_numeric_v1,
      bridge::SplitRule::tekken_v15,
  };
  for (bridge::SplitRule rule : rules) {
    std::vector<bridge::WorkChunk> chunks;
    bridge::split_ordinary_chunks(doc, 0u, 7u, rule, chunks);
    require(chunks.size() >= 4u, "split_ordinary_chunks splits >64 KiB doc into >=4 chunks");

    std::size_t expected_begin = 0u;
    std::vector<std::string> chunked_pieces;
    for (const bridge::WorkChunk& chunk : chunks) {
      require(chunk.seg_index == 7u, "chunk seg_index preserved");
      require(chunk.byte_begin == expected_begin, "chunks contiguous");
      require(chunk.byte_end > chunk.byte_begin && chunk.byte_end <= doc.size(), "chunk non-empty in bounds");
      const auto sub = collect_pieces(
          std::string_view(doc.data() + chunk.byte_begin, chunk.byte_end - chunk.byte_begin), rule);
      chunked_pieces.insert(chunked_pieces.end(), sub.begin(), sub.end());
      expected_begin = chunk.byte_end;
    }
    require(expected_begin == doc.size(), "chunks cover entire document");

    const auto full_pieces = collect_pieces(doc, rule);
    require(chunked_pieces == full_pieces, "chunked scan_pieces matches single-pass bit-exact");
  }
}

void test_unicode_helpers() {
  const std::string nfd = "cafe\xCC\x81";
  const std::string nfc = "caf\xC3\xA9";
  require(uni::normalize_nfc(nfd) == nfc, "NFC composes e + combining acute");
  require(uni::normalize_nfc("plain ascii 123") == "plain ascii 123", "NFC ASCII fast path");
  const std::string bad_utf8("\x80\xFE", 2);
  require(uni::normalize_nfc(bad_utf8) == bad_utf8, "NFC preserves invalid UTF-8");

  require(uni::is_valid_utf8("hello 中文 👋"), "valid UTF-8 accepted");
  require(!uni::is_valid_utf8(std::string_view("\x80", 1)), "stray continuation rejected");
  require(!uni::is_valid_utf8(std::string_view("\xED\xA0\x80", 3)), "surrogate rejected");
  require(!uni::is_valid_utf8(std::string_view("\xC0\xAF", 2)), "overlong rejected");
  require(uni::utf8_lossy(std::string_view("a\xFF" "b", 3)) == "a\xEF\xBF\xBD" "b", "utf8_lossy replaces invalid byte");

  const std::int32_t cps[] = {0x41, 0x00E9, 0x4E2D, 0x1F600};
  std::string roundtrip;
  for (std::int32_t cp : cps) {
    const std::string encoded = uni::codepoint_to_utf8(cp);
    const uni::CodepointSpan span = uni::utf8_codepoint_at(encoded, 0u, "smoke");
    require(span.value == cp && span.offset == 0u && span.length == encoded.size(), "codepoint roundtrip");
    uni::append_utf8(roundtrip, cp);
  }
  require(uni::is_valid_utf8(roundtrip), "append_utf8 produces valid UTF-8");
}

}  // namespace

int main() {
  try {
    test_all_split_rules();
    test_chunk_splitting_parity();
    test_unicode_helpers();
    std::printf("PASS seppia_pretokenize_smoke\n");
    return 0;
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "FAIL seppia_pretokenize_smoke: %s\n", exc.what());
    return 1;
  }
}
