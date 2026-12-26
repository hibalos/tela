#include "text/detail.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::text::detail {
namespace {

inline std::uint64_t sp_pair_key(std::int32_t left, std::int32_t right) noexcept {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
         static_cast<std::uint32_t>(right);
}

void insert_merge(SpTables& sp, std::uint64_t key, std::int32_t rank, std::int32_t result) noexcept {
  if (result < 0) return;
  std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & sp.merge_mask;
  while (sp.merge_slots[idx].result >= 0) {
    if (sp.merge_slots[idx].key == key) return;
    idx = (idx + 1u) & sp.merge_mask;
  }
  sp.merge_slots[idx] = SpMergeEntry{key, rank, result};
}

const SpMergeEntry* find_merge(const SpTables& sp, std::uint64_t key) noexcept {
  if (sp.merge_slots.empty()) return nullptr;
  std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & sp.merge_mask;
  while (true) {
    const SpMergeEntry& entry = sp.merge_slots[idx];
    if (entry.result < 0) return nullptr;
    if (entry.key == key) return &entry;
    idx = (idx + 1u) & sp.merge_mask;
  }
}

std::string replace_metaspace_with_space(std::string_view token) {
  std::string out;
  out.reserve(token.size());
  for (std::size_t pos = 0; pos < token.size();) {
    if (token.substr(pos).starts_with(k_metaspace)) {
      out.push_back(' ');
      pos += k_metaspace.size();
    } else {
      out.push_back(token[pos++]);
    }
  }
  return out;
}

std::optional<std::uint8_t> parse_byte_fallback_token(std::string_view token) noexcept {
  if (token.size() != 6u || !token.starts_with("<0x") || token[5] != '>') return std::nullopt;
  auto hex = [](char c) noexcept -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  const int hi = hex(token[3]);
  const int lo = hex(token[4]);
  return (hi >= 0 && lo >= 0) ? std::optional<std::uint8_t>(static_cast<std::uint8_t>((hi << 4) | lo)) : std::nullopt;
}

struct SpNode {
  std::int32_t symbol = -1, previous = -1, next = -1;
  std::uint32_t generation = 0;
  bool live = true;
};

struct SpCandidate {
  std::int32_t rank = 0, left = -1, right = -1, result = -1;
  std::uint32_t left_gen = 0, right_gen = 0;
};

struct LaterSpCandidate {
  bool operator()(const SpCandidate& lhs, const SpCandidate& rhs) const noexcept {
    return lhs.rank != rhs.rank ? lhs.rank > rhs.rank : lhs.left > rhs.left;
  }
};

void merge_sp_symbols(const SpTables& sp, std::span<const std::int32_t> symbols, std::vector<std::int32_t>& out) {
  const std::size_t count = symbols.size();
  if (count == 0u) return;
  if (count == 1u) { out.push_back(symbols[0]); return; }
  if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::runtime_error("tokenizer: piece exceeds int32 symbol limit");
  }
  std::vector<SpNode> nodes(count);
  for (std::size_t i = 0; i < count; ++i) {
    nodes[i] = SpNode{symbols[i], static_cast<std::int32_t>(i) - 1,
                      (i + 1u == count) ? -1 : static_cast<std::int32_t>(i + 1u), 0u, true};
  }
  std::priority_queue<SpCandidate, std::vector<SpCandidate>, LaterSpCandidate> queue;
  const auto push = [&](std::int32_t left) {
    if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) return;
    const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
    if (right < 0) return;
    const SpMergeEntry* rule = find_merge(
        sp, sp_pair_key(nodes[static_cast<std::size_t>(left)].symbol, nodes[static_cast<std::size_t>(right)].symbol));
    if (!rule) return;
    queue.push(SpCandidate{rule->rank, left, right, rule->result,
                           nodes[static_cast<std::size_t>(left)].generation,
                           nodes[static_cast<std::size_t>(right)].generation});
  };
  for (std::size_t i = 0; i + 1u < count; ++i) push(static_cast<std::int32_t>(i));
  while (!queue.empty()) {
    const SpCandidate top = queue.top();
    queue.pop();
    SpNode& left = nodes[static_cast<std::size_t>(top.left)];
    SpNode& right = nodes[static_cast<std::size_t>(top.right)];
    if (!left.live || !right.live || left.next != top.right ||
        left.generation != top.left_gen || right.generation != top.right_gen) continue;
    left.symbol = top.result;
    ++left.generation;
    left.next = right.next;
    right.live = false;
    ++right.generation;
    if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].previous = top.left;
    push(left.previous);
    push(top.left);
  }
  for (std::int32_t i = 0; i >= 0; i = nodes[static_cast<std::size_t>(i)].next) out.push_back(nodes[static_cast<std::size_t>(i)].symbol);
}

void encode_sp_piece(const SpTables& sp, std::string_view piece, std::vector<std::int32_t>& out) {
  if (piece.empty()) return;
  if (sp.ignore_merges) {
    if (const auto it = sp.vocab.find(piece); it != sp.vocab.end()) { out.push_back(it->second); return; }
  }
  std::vector<std::int32_t> symbols;
  symbols.reserve(piece.size());
  const auto push_unk = [&]() {
    if (!sp.unk_id) throw std::invalid_argument("tokenizer: unknown symbol with no unk_token");
    if (!sp.fuse_unk || symbols.empty() || symbols.back() != *sp.unk_id) symbols.push_back(*sp.unk_id);
  };
  const auto push_byte = [&](std::uint8_t byte) {
    if (sp.byte_fallback && sp.byte_ids[byte] >= 0) symbols.push_back(sp.byte_ids[byte]);
    else push_unk();
  };

  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(piece.data());
  const std::size_t len = piece.size();
  for (std::size_t i = 0; i < len;) {
    utf8proc_int32_t codepoint = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + i, static_cast<utf8proc_ssize_t>(len - i), &codepoint);
    if (step > 0) {
      const auto clen = static_cast<std::size_t>(step);
      if (const auto it = sp.vocab.find(piece.substr(i, clen)); it != sp.vocab.end()) symbols.push_back(it->second);
      else if (sp.byte_fallback) for (std::size_t k = 0; k < clen; ++k) push_byte(bytes[i + k]);
      else push_unk();
      i += clen;
    } else {
      push_byte(bytes[i++]);
    }
  }
  merge_sp_symbols(sp, symbols, out);
}

}  // namespace

SpTables build_sp_tables(const LoadedSpec& spec, std::vector<std::string>& decoded_tokens) {
  SpTables sp{};
  sp.vocab = spec.vocab;
  sp.byte_ids.fill(-1);
  sp.unk_id = spec.unk_id;
  sp.prepend_metaspace = spec.prepend_metaspace;
  sp.replace_space_with_metaspace = spec.replace_space_with_metaspace;
  sp.byte_fallback = spec.config.byte_fallback;
  sp.apply_nfc = spec.apply_nfc;
  sp.fuse_unk = spec.fuse_unk;
  sp.ignore_merges = spec.ignore_merges;

  std::size_t cap = 2;
  const std::size_t target = std::max<std::size_t>(2u, spec.raw_merges.size() * 2u + 1u);
  while (cap < target) cap <<= 1u;
  sp.merge_slots.assign(cap, SpMergeEntry{});
  sp.merge_mask = cap - 1u;

  std::string merged;
  std::int32_t rank = 0;
  for (const auto& [left, right] : spec.raw_merges) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto lit = sp.vocab.find(std::string_view(left));
    const auto rit = sp.vocab.find(std::string_view(right));
    const auto mit = sp.vocab.find(std::string_view(merged));
    if (lit != sp.vocab.end() && rit != sp.vocab.end() && mit != sp.vocab.end()) {
      insert_merge(sp, sp_pair_key(lit->second, rit->second), rank, mit->second);
    }
    ++rank;
  }
  if (sp.byte_fallback) {
    char hex_buf[8];
    for (int b = 0; b < 256; ++b) {
      std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
      if (const auto it = sp.vocab.find(std::string_view(hex_buf, 6u)); it != sp.vocab.end()) {
        sp.byte_ids[static_cast<std::size_t>(b)] = it->second;
      }
    }
  }
  for (const auto& [symbol, id] : sp.vocab) {
    const auto idx = static_cast<std::size_t>(id);
    if (sp.byte_fallback) {
      if (const auto byte = parse_byte_fallback_token(symbol)) { decoded_tokens[idx].assign(1u, static_cast<char>(*byte)); continue; }
    }
    decoded_tokens[idx] = sp.replace_space_with_metaspace ? replace_metaspace_with_space(symbol) : symbol;
  }
  return sp;
}

void encode_sp_segment(const SpTables& sp, std::string_view segment, bool is_first_segment,
                       std::vector<std::int32_t>& out) {
  if (segment.empty()) return;
  std::string nfc_buf;
  std::string_view src = segment;
  if (sp.apply_nfc && !is_all_ascii(segment)) {
    nfc_buf = seppia_bridge::unicode::normalize_nfc(segment);
    src = nfc_buf;
  }
  const bool prepend = sp.prepend_metaspace == PrependMetaspace::always ||
                       (sp.prepend_metaspace == PrependMetaspace::first && is_first_segment);
  if (!prepend && !sp.replace_space_with_metaspace) { encode_sp_piece(sp, src, out); return; }
  std::string normalized;
  normalized.reserve(src.size() + (prepend ? k_metaspace.size() : 0u));
  if (prepend) normalized.append(k_metaspace);
  if (sp.replace_space_with_metaspace) {
    for (char ch : src) { if (ch == ' ') normalized.append(k_metaspace); else normalized.push_back(ch); }
  } else {
    normalized.append(src);
  }
  encode_sp_piece(sp, normalized, out);
}

}  // namespace tela::text::detail
