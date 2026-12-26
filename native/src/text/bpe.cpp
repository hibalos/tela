#include "text/detail.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::text::detail {
namespace {

namespace uni = seppia_bridge::unicode;

constexpr std::uint64_t k_safe_mask = 1ULL << 30U;
constexpr std::uint64_t k_id_mask = (1ULL << 30U) - 1ULL;
constexpr std::uint16_t k_empty_bucket = 0xFFFFu;
constexpr std::uint16_t k_grid_overflow = 0xFFFEu;
constexpr std::uint16_t k_grid_miss = 0xFFFFu;
constexpr std::size_t k_grid_dim = 512u;

std::uint64_t fast_hash_bytes(const char* data, std::size_t len) noexcept {
  std::uint64_t hash =
      0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
  std::size_t off = 0;
  while (off + 8u <= len) {
    std::uint64_t word = 0;
    std::memcpy(&word, data + off, 8u);
    hash = std::rotl(hash ^ (word * 0x94D049BB133111EBULL), 27) * 0xBF58476D1CE4E5B9ULL;
    off += 8u;
  }
  if (off < len) {
    std::uint64_t tail = 0;
    std::memcpy(&tail, data + off, len - off);
    hash ^= tail * 0x94D049BB133111EBULL;
  }
  return fmix64(hash);
}

std::uint64_t pack_key_and_hash(std::string_view sv, std::uint64_t& hash_out) noexcept {
  const std::size_t len = sv.size();
  if (len <= 7u) {
    std::uint64_t word = 0;
    if (len > 0u) std::memcpy(&word, sv.data(), len);
    const std::uint64_t key = (static_cast<std::uint64_t>(len) << 56U) | word;
    hash_out = fmix64(key);
    return key;
  }
  const std::uint64_t hash = fast_hash_bytes(sv.data(), len);
  hash_out = hash;
  const std::uint64_t tag = std::min<std::uint64_t>(len, 255ULL);
  return (tag << 56U) | (hash & 0x00FFFFFFFFFFFFFFULL);
}

std::array<std::int32_t, 256> byte_to_codepoint() noexcept {
  std::array<std::int32_t, 256> map{};
  std::int32_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    map[static_cast<std::size_t>(b)] = visible ? b : next++;
  }
  return map;
}

bool try_byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder,
                             std::string& out) {
  out.clear();
  out.reserve(token.size());
  for (std::size_t off = 0; off < token.size();) {
    const uni::CodepointSpan cp = uni::utf8_codepoint_at(token, off, "tokenizer vocabulary");
    const auto it = decoder.find(cp.value);
    if (it == decoder.end()) return false;
    out.push_back(it->second);
    off += cp.length;
  }
  return true;
}

inline std::uint64_t pack_pair(std::uint32_t left, std::uint32_t right) noexcept {
  return (static_cast<std::uint64_t>(left) << 32U) | static_cast<std::uint64_t>(right);
}

void cold_insert(BpeTables& bpe, std::uint64_t key, std::uint64_t val) noexcept {
  std::uint64_t idx = splitmix64(key) & bpe.cold_mask;
  while (bpe.cold_slots[idx].val != k_no_merge) {
    if (bpe.cold_slots[idx].key == key) return;
    idx = (idx + 1u) & bpe.cold_mask;
  }
  bpe.cold_slots[idx] = ColdSlot{key, val};
}

inline std::uint64_t bpe_lookup(const BpeTables& bpe, std::uint32_t a, std::uint32_t b) noexcept {
  if ((a | b) < k_grid_dim) {
    const std::uint16_t idx = bpe.top_index[(static_cast<std::size_t>(a) << 9U) | static_cast<std::size_t>(b)];
    if (idx < k_grid_overflow) return bpe.top_values[idx];
    if (idx == k_grid_miss) return k_no_merge;
  }
  const std::uint64_t key = pack_pair(a, b);
  std::uint64_t idx = splitmix64(key) & bpe.cold_mask;
  while (true) {
    const ColdSlot& slot = bpe.cold_slots[idx];
    if (slot.val == k_no_merge) return k_no_merge;
    if (slot.key == key) return slot.val;
    idx = (idx + 1u) & bpe.cold_mask;
  }
}

std::uint32_t checked_byte_sym(const BpeTables& bpe, unsigned char byte) {
  const std::uint32_t sym = bpe.byte_internal[byte];
  if (sym == k_no_rank) throw std::runtime_error("tokenizer: GPT-2 byte token missing from vocab");
  return sym;
}

void pack_word_key(std::string_view piece, std::uint64_t& key_lo, std::uint64_t& key_hi_tag) noexcept {
  const std::size_t len = piece.size();
  key_lo = 0;
  key_hi_tag = 0;
  std::memcpy(&key_lo, piece.data(), std::min<std::size_t>(len, 8u));
  if (len > 8u) std::memcpy(&key_hi_tag, piece.data() + 8u, len - 8u);
  key_hi_tag |= static_cast<std::uint64_t>(len) << 60U;
}

bool word_cache_lookup(ThreadScratch& scratch, std::string_view piece, std::vector<std::int32_t>& out) noexcept {
  constexpr std::uint64_t k_key_mask = ~0x0F00000000000000ULL;
  std::uint64_t key_lo = 0;
  std::uint64_t key_hi_tag = 0;
  pack_word_key(piece, key_lo, key_hi_tag);
  const std::size_t idx =
      static_cast<std::size_t>(fmix64(key_lo ^ fmix64(key_hi_tag)) & (k_word_cache_sets - 1u));
  WordCacheSet& set = scratch.cache_sets[idx];
  for (int way = 0; way < 2; ++way) {
    if (set.ways[way].key_lo == key_lo && (set.ways[way].key_hi & k_key_mask) == key_hi_tag) {
      if (way == 1) std::swap(set.ways[0], set.ways[1]);
      const std::size_t count = static_cast<std::size_t>((set.ways[0].key_hi >> 56U) & 0xFu);
      out.insert(out.end(), set.ways[0].ids, set.ways[0].ids + count);
      return true;
    }
  }
  return false;
}

void word_cache_insert(ThreadScratch& scratch, std::string_view piece, const std::int32_t* ids,
                       std::size_t count) noexcept {
  std::uint64_t key_lo = 0;
  std::uint64_t key_hi_tag = 0;
  pack_word_key(piece, key_lo, key_hi_tag);
  const std::size_t idx =
      static_cast<std::size_t>(fmix64(key_lo ^ fmix64(key_hi_tag)) & (k_word_cache_sets - 1u));
  WordCacheSet& set = scratch.cache_sets[idx];
  set.ways[1] = set.ways[0];
  WordCacheSlot slot{};
  slot.key_lo = key_lo;
  slot.key_hi = key_hi_tag | (static_cast<std::uint64_t>(count) << 56U);
  for (std::size_t i = 0; i < count; ++i) slot.ids[i] = ids[i];
  set.ways[0] = slot;
}

void merge_multipass(const BpeTables& bpe, std::string_view piece, ThreadScratch& scratch,
                     std::vector<std::int32_t>& ids) {
  const std::size_t n = piece.size();
  auto& syms = scratch.symbols;
  syms.resize(n);
  std::uint32_t prev = checked_byte_sym(bpe, static_cast<unsigned char>(piece[0]));
  syms[0] = prev;
  std::uint64_t target = k_no_merge;
  for (std::size_t i = 1; i < n; ++i) {
    const std::uint32_t cur = checked_byte_sym(bpe, static_cast<unsigned char>(piece[i]));
    syms[i] = cur;
    const std::uint64_t val = bpe_lookup(bpe, prev, cur);
    if (val < target) target = val;
    prev = cur;
  }
  std::size_t len = n;
  while (target != k_no_merge) {
    const bool target_safe = !bpe.any_unsafe || ((target & k_safe_mask) != 0ULL);
    const auto prod = static_cast<std::uint32_t>(target & k_id_mask);
    std::size_t write = 0;
    std::size_t read = 0;
    std::uint64_t next_target = k_no_merge;
    std::uint64_t prev_pair_val = k_no_merge;
    bool prev_was_merge = false;
    bool merged_once = false;
    while (read < len) {
      if (read + 1u < len) {
        if (merged_once && !target_safe) {
          while (read < len) {
            const std::uint32_t sym = syms[read++];
            if (write > 0u) next_target = std::min(next_target, bpe_lookup(bpe, syms[write - 1u], sym));
            syms[write++] = sym;
          }
          break;
        }
        const std::uint64_t val = bpe_lookup(bpe, syms[read], syms[read + 1u]);
        if (val == target) {
          if (write > 0u) next_target = std::min(next_target, bpe_lookup(bpe, syms[write - 1u], prod));
          syms[write++] = prod;
          read += 2u;
          merged_once = true;
          prev_was_merge = true;
          continue;
        }
        if (write > 0u) {
          const std::uint64_t pv = prev_was_merge ? bpe_lookup(bpe, syms[write - 1u], syms[read]) : prev_pair_val;
          if (pv < next_target) next_target = pv;
        }
        syms[write++] = syms[read++];
        prev_pair_val = val;
        prev_was_merge = false;
      } else {
        if (write > 0u) {
          const std::uint64_t pv = prev_was_merge ? bpe_lookup(bpe, syms[write - 1u], syms[read]) : prev_pair_val;
          if (pv < next_target) next_target = pv;
        }
        syms[write++] = syms[read++];
      }
    }
    len = write;
    target = next_target;
  }
  for (std::size_t i = 0; i < len; ++i) ids.push_back(bpe.unmap[syms[i]]);
}

void merge_hot_cold(const BpeTables& bpe, std::string_view piece, ThreadScratch& scratch,
                    std::vector<std::int32_t>& ids) {
  const std::size_t n = piece.size();
  if (n > 0x7FFFFFFFu) throw std::runtime_error("tokenizer: BPE piece length exceeds 31-bit limit");
  auto& entries = scratch.merge_entries;
  auto& cold_keys = scratch.cold_keys;
  auto& hot_heap = scratch.hot_heap;
  entries.resize(n);
  cold_keys.clear();
  hot_heap.clear();
  for (std::size_t i = 0; i < n; ++i) {
    entries[i] = MergeEntry{
        .rank = k_no_rank,
        .left_sym = checked_byte_sym(bpe, static_cast<unsigned char>(piece[i])),
        .merged_sym = 0u,
        .left_idx = static_cast<std::int32_t>(i) - 1,
        .right_idx = (i + 1u < n) ? static_cast<std::int32_t>(i + 1u) : -1,
    };
  }
  for (std::size_t i = 0; i + 1u < n; ++i) {
    const std::uint64_t val = bpe_lookup(bpe, entries[i].left_sym, entries[i + 1u].left_sym);
    if (val != k_no_merge) {
      const auto rank = static_cast<std::uint32_t>(val >> 32U);
      entries[i].rank = rank;
      entries[i].merged_sym = static_cast<std::uint32_t>(val & k_id_mask);
      cold_keys.push_back((static_cast<std::uint64_t>(rank) << 32U) | static_cast<std::uint32_t>(i));
    }
  }
  std::sort(cold_keys.begin(), cold_keys.end());
  std::size_t cold_pos = 0;
  const auto heap_cmp = std::greater<std::uint64_t>{};
  while (cold_pos < cold_keys.size() || !hot_heap.empty()) {
    std::uint64_t key = 0;
    if (cold_pos < cold_keys.size() && (hot_heap.empty() || cold_keys[cold_pos] <= hot_heap.front())) {
      key = cold_keys[cold_pos++];
    } else {
      std::pop_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
      key = hot_heap.back();
      hot_heap.pop_back();
    }
    const auto key_rank = static_cast<std::uint32_t>(key >> 32U);
    const auto idx = static_cast<std::uint32_t>(key);
    MergeEntry& left = entries[idx];
    if (left.rank != key_rank) continue;
    MergeEntry& right = entries[static_cast<std::size_t>(left.right_idx)];
    left.left_sym = left.merged_sym;
    left.rank = k_no_rank;
    right.rank = k_no_rank;
    const std::int32_t next_idx = right.right_idx;
    left.right_idx = next_idx;
    if (next_idx >= 0) entries[static_cast<std::size_t>(next_idx)].left_idx = static_cast<std::int32_t>(idx);
    auto refresh_pair = [&](std::int32_t pos, std::int32_t rhs) {
      MergeEntry& cur = entries[static_cast<std::size_t>(pos)];
      const std::uint64_t val = bpe_lookup(bpe, cur.left_sym, entries[static_cast<std::size_t>(rhs)].left_sym);
      if (val != k_no_merge) {
        const auto rank = static_cast<std::uint32_t>(val >> 32U);
        cur.rank = rank;
        cur.merged_sym = static_cast<std::uint32_t>(val & k_id_mask);
        hot_heap.push_back((static_cast<std::uint64_t>(rank) << 32U) | static_cast<std::uint32_t>(pos));
        std::push_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
      } else {
        cur.rank = k_no_rank;
      }
    };
    if (left.left_idx >= 0) refresh_pair(left.left_idx, static_cast<std::int32_t>(idx));
    if (next_idx >= 0) refresh_pair(static_cast<std::int32_t>(idx), next_idx);
  }
  for (std::int32_t cur = 0; cur >= 0; cur = entries[static_cast<std::size_t>(cur)].right_idx) {
    ids.push_back(bpe.unmap[entries[static_cast<std::size_t>(cur)].left_sym]);
  }
}

void run_merge_bpe(const BpeTables& bpe, std::string_view piece, ThreadScratch& scratch,
                   std::vector<std::int32_t>& ids) {
  if (!bpe.has_merges) {
    for (const char ch : piece) {
      const std::int32_t id = bpe.byte_ids[static_cast<unsigned char>(ch)];
      if (id < 0) throw std::runtime_error("tokenizer: GPT-2 byte token missing from vocab");
      ids.push_back(id);
    }
    return;
  }
  if (piece.size() <= 8u || (piece.size() <= 24u && is_all_ascii(piece))) {
    merge_multipass(bpe, piece, scratch, ids);
  } else {
    merge_hot_cold(bpe, piece, scratch, ids);
  }
}

}  // namespace

void FlatByteTable::reset(std::size_t entry_count) {
  std::size_t cap = 1;
  while (cap < entry_count * 2u) cap <<= 1u;
  slots.assign(cap, Slot{});
  mask = cap - 1u;
}

bool FlatByteTable::insert(std::string_view sv, std::int32_t id, const char* arena_data,
                           const std::uint32_t* offsets) noexcept {
  std::uint64_t hash = 0;
  const std::uint64_t key = pack_key_and_hash(sv, hash);
  const std::size_t len = sv.size();
  std::uint64_t idx = hash & mask;
  while (true) {
    Slot& slot = slots[idx];
    if (slot.key == k_vacant_key) {
      slot.key = key;
      slot.id = id;
      return true;
    }
    if (slot.key == key) {
      if (len <= 7u) return false;
      const std::uint32_t start = offsets[static_cast<std::size_t>(slot.id)];
      const std::uint32_t end = offsets[static_cast<std::size_t>(slot.id) + 1u];
      if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) return false;
    }
    idx = (idx + 1u) & mask;
  }
}

std::int32_t FlatByteTable::find(std::string_view sv, const char* arena_data,
                                 const std::uint32_t* offsets) const noexcept {
  std::uint64_t hash = 0;
  const std::uint64_t key = pack_key_and_hash(sv, hash);
  const std::size_t len = sv.size();
  std::uint64_t idx = hash & mask;
  while (true) {
    const Slot& slot = slots[idx];
    if (slot.key == k_vacant_key) return -1;
    if (slot.key == key) {
      if (len <= 7u) return slot.id;
      const std::uint32_t start = offsets[static_cast<std::size_t>(slot.id)];
      const std::uint32_t end = offsets[static_cast<std::size_t>(slot.id) + 1u];
      if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) return slot.id;
    }
    idx = (idx + 1u) & mask;
  }
}

void build_bpe_tables(const LoadedSpec& spec, std::vector<std::string>& raw_tokens,
                      std::vector<bool>& in_vocab, BpeTables& bpe) {
  bpe.byte_ids.fill(-1);
  bpe.byte_internal.fill(k_no_rank);
  bpe.ignore_merges = spec.ignore_merges;

  const auto b2c = byte_to_codepoint();
  std::unordered_map<std::int32_t, char> decoder;
  decoder.reserve(256u);
  for (int b = 0; b < 256; ++b) decoder.emplace(b2c[static_cast<std::size_t>(b)], static_cast<char>(b));

  std::string decoded_bytes;
  for (const auto& [symbol, id] : spec.vocab) {
    const auto idx = static_cast<std::size_t>(id);
    if (try_byte_level_to_bytes(symbol, decoder, decoded_bytes)) {
      raw_tokens[idx] = std::move(decoded_bytes);
      in_vocab[idx] = true;
      decoded_bytes.clear();
    } else if (raw_tokens[idx].empty()) {
      raw_tokens[idx] = symbol;
    }
  }
  for (int b = 0; b < 256; ++b) {
    const std::string sym = uni::codepoint_to_utf8(b2c[static_cast<std::size_t>(b)]);
    if (const auto it = spec.vocab.find(std::string_view(sym)); it != spec.vocab.end()) {
      bpe.byte_ids[static_cast<std::size_t>(b)] = it->second;
    }
  }

  std::vector<RawMerge> raw_merges;
  raw_merges.reserve(spec.raw_merges.size());
  std::string merged;
  for (const auto& [left, right] : spec.raw_merges) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto lit = spec.vocab.find(std::string_view(left));
    const auto rit = spec.vocab.find(std::string_view(right));
    const auto mit = spec.vocab.find(std::string_view(merged));
    if (lit != spec.vocab.end() && rit != spec.vocab.end() && mit != spec.vocab.end()) {
      raw_merges.push_back(RawMerge{lit->second, rit->second, mit->second});
    }
  }

  const std::size_t vocab_count = raw_tokens.size();
  if (!bpe.ignore_merges) bpe.foldable = std::make_unique<std::atomic<std::uint8_t>[]>(vocab_count);
  bpe.has_merges = !raw_merges.empty();
  bpe.any_unsafe = false;
  if (!bpe.has_merges) return;

  if (raw_merges.size() >= 0xFFFFFFFFu) throw std::runtime_error("tokenizer: BPE merge count exceeds 32-bit limit");
  std::vector<std::uint32_t> ext_to_int(vocab_count, k_no_rank);
  std::vector<std::uint32_t> min_prod_rank(vocab_count, k_no_rank);
  for (std::size_t r = 0; r < raw_merges.size(); ++r) {
    const auto prod = static_cast<std::size_t>(raw_merges[r].result);
    min_prod_rank[prod] = std::min(min_prod_rank[prod], static_cast<std::uint32_t>(r));
  }
  bpe.unmap.reserve(std::min<std::size_t>(vocab_count, raw_merges.size() + 256u));
  auto assign_ext = [&](std::int32_t ext_id) -> std::uint32_t {
    const auto idx = static_cast<std::size_t>(ext_id);
    if (ext_to_int[idx] != k_no_rank) return ext_to_int[idx];
    const auto iid = static_cast<std::uint32_t>(bpe.unmap.size());
    ext_to_int[idx] = iid;
    bpe.unmap.push_back(ext_id);
    return iid;
  };
  for (int b = 0; b < 256; ++b) {
    if (bpe.byte_ids[static_cast<std::size_t>(b)] >= 0) {
      bpe.byte_internal[static_cast<std::size_t>(b)] = assign_ext(bpe.byte_ids[static_cast<std::size_t>(b)]);
    }
  }
  std::vector<std::pair<std::uint32_t, std::int32_t>> products;
  products.reserve(raw_merges.size());
  for (std::size_t ext = 0; ext < vocab_count; ++ext) {
    if (min_prod_rank[ext] != k_no_rank && ext_to_int[ext] == k_no_rank) {
      products.emplace_back(min_prod_rank[ext], static_cast<std::int32_t>(ext));
    }
  }
  std::sort(products.begin(), products.end());
  for (const auto& [rank, ext_id] : products) {
    (void)rank;
    (void)assign_ext(ext_id);
  }
  for (const RawMerge& rm : raw_merges) {
    (void)assign_ext(rm.left);
    (void)assign_ext(rm.right);
    (void)assign_ext(rm.result);
  }
  if (bpe.unmap.size() >= (1u << 30U)) throw std::runtime_error("tokenizer: BPE internal vocab exceeds 30-bit limit");

  const std::size_t num_int = bpe.unmap.size();
  std::vector<std::uint32_t> min_rank_left(num_int, k_no_rank);
  std::vector<std::uint32_t> min_rank_right(num_int, k_no_rank);
  for (std::size_t r = 0; r < raw_merges.size(); ++r) {
    const auto rank32 = static_cast<std::uint32_t>(r);
    const std::uint32_t li = ext_to_int[static_cast<std::size_t>(raw_merges[r].left)];
    const std::uint32_t ri = ext_to_int[static_cast<std::size_t>(raw_merges[r].right)];
    min_rank_left[li] = std::min(min_rank_left[li], rank32);
    min_rank_right[ri] = std::min(min_rank_right[ri], rank32);
  }

  std::size_t grid_used = 0;
  std::size_t cold_count = 0;
  for (const RawMerge& rm : raw_merges) {
    const std::uint32_t li = ext_to_int[static_cast<std::size_t>(rm.left)];
    const std::uint32_t ri = ext_to_int[static_cast<std::size_t>(rm.right)];
    if ((li | ri) < k_grid_dim && grid_used < k_grid_overflow) ++grid_used;
    else ++cold_count;
  }
  bpe.top_index.assign(k_grid_dim * k_grid_dim, k_grid_miss);
  bpe.top_values.reserve(grid_used);
  std::size_t cold_cap = 1;
  while (cold_cap < cold_count * 2u) cold_cap <<= 1u;
  bpe.cold_slots.assign(cold_cap, ColdSlot{});
  bpe.cold_mask = cold_cap - 1u;

  for (std::size_t r = 0; r < raw_merges.size(); ++r) {
    const auto rank32 = static_cast<std::uint32_t>(r);
    const std::uint32_t li = ext_to_int[static_cast<std::size_t>(raw_merges[r].left)];
    const std::uint32_t ri = ext_to_int[static_cast<std::size_t>(raw_merges[r].right)];
    const std::uint32_t pi = ext_to_int[static_cast<std::size_t>(raw_merges[r].result)];
    const bool is_safe = (rank32 < min_rank_left[pi]) && (rank32 < min_rank_right[pi]);
    if (!is_safe) bpe.any_unsafe = true;
    const std::uint64_t val =
        (static_cast<std::uint64_t>(rank32) << 32U) | (is_safe ? k_safe_mask : 0ULL) | static_cast<std::uint64_t>(pi);
    if ((li | ri) < k_grid_dim) {
      const std::size_t cell = (static_cast<std::size_t>(li) << 9U) | static_cast<std::size_t>(ri);
      if (bpe.top_index[cell] < k_grid_overflow) continue;
      if (bpe.top_index[cell] == k_grid_miss && bpe.top_values.size() < k_grid_overflow) {
        bpe.top_index[cell] = static_cast<std::uint16_t>(bpe.top_values.size());
        bpe.top_values.push_back(val);
        continue;
      }
      bpe.top_index[cell] = k_grid_overflow;
    }
    cold_insert(bpe, pack_pair(li, ri), val);
  }
}

void encode_bpe_piece(const BpeTables& bpe, const FlatByteTable& vocab_table, const char* arena,
                      const std::uint32_t* offsets, std::uint64_t epoch, std::string_view piece,
                      ThreadScratch& scratch, std::vector<std::int32_t>& ids) {
  if (scratch.cache_epoch != epoch || scratch.cache_sets.empty()) {
    if (scratch.cache_sets.empty()) scratch.cache_sets.resize(k_word_cache_sets);
    else std::fill(scratch.cache_sets.begin(), scratch.cache_sets.end(), WordCacheSet{});
    scratch.cache_epoch = epoch;
  }
  if (piece.size() == 1u) {
    const std::int32_t id = bpe.byte_ids[static_cast<unsigned char>(piece[0])];
    if (id < 0) throw std::runtime_error("tokenizer: GPT-2 byte token missing from vocab");
    ids.push_back(id);
    return;
  }
  const std::int32_t found = vocab_table.find(piece, arena, offsets);
  if (found >= 0) {
    if (bpe.ignore_merges) {
      ids.push_back(found);
      return;
    }
    const std::uint8_t state = bpe.foldable[static_cast<std::size_t>(found)].load(std::memory_order_relaxed);
    if (state == 1u) {
      ids.push_back(found);
      return;
    }
    if (state == 0u) {
      const std::size_t start_size = ids.size();
      run_merge_bpe(bpe, piece, scratch, ids);
      const std::size_t emitted = ids.size() - start_size;
      const bool is_foldable = (emitted == 1u && ids[start_size] == found);
      bpe.foldable[static_cast<std::size_t>(found)].store(is_foldable ? 1u : 2u, std::memory_order_relaxed);
      if (!is_foldable && piece.size() <= 15u && emitted >= 1u && emitted <= 4u) {
        word_cache_insert(scratch, piece, ids.data() + start_size, emitted);
      }
      return;
    }
  }
  if (piece.size() <= 15u && word_cache_lookup(scratch, piece, ids)) return;
  const std::size_t start_size = ids.size();
  run_merge_bpe(bpe, piece, scratch, ids);
  const std::size_t emitted = ids.size() - start_size;
  if (piece.size() <= 15u && emitted >= 1u && emitted <= 4u) {
    word_cache_insert(scratch, piece, ids.data() + start_size, emitted);
  }
}

namespace {

std::int32_t match_after_lcp(const AddedTokenBuckets& self, std::string_view text, std::size_t pos,
                             const AddedTokenBuckets::Bucket& bucket) noexcept {
  const std::size_t remaining = text.size() - pos;
  if (remaining < bucket.min_token_len) return -1;
  const auto next_byte = static_cast<unsigned char>(text[pos + bucket.prefix_len]);
  const std::uint32_t count = bucket.len_count[next_byte];
  if (count == 0u) return -1;
  const std::uint32_t* lens = bucket.lengths_pool.data() + bucket.len_offset[next_byte];
  for (std::uint32_t k = 0; k < count; ++k) {
    const std::size_t cand_len = lens[k];
    if (cand_len > remaining) continue;
    const std::int32_t idx = self.table.find(text.substr(pos, cand_len), self.arena.data(), self.offsets.data());
    if (idx >= 0) return idx;
  }
  return -1;
}

std::int32_t match_at_bucket(const AddedTokenBuckets& self, std::string_view text, std::size_t pos,
                             std::uint16_t bucket_idx) noexcept {
  const AddedTokenBuckets::Bucket& bucket = self.buckets[bucket_idx];
  const std::size_t remaining = text.size() - pos;
  if (remaining < bucket.min_token_len) return -1;
  if (bucket.prefix_len > 0u) {
    if (remaining >= 8u && bucket.prefix_len <= 8u) {
      std::uint64_t word = 0;
      std::memcpy(&word, text.data() + pos, 8u);
      if (((word ^ bucket.prefix_word) & bucket.prefix_mask) != 0ULL) return -1;
    } else if (std::memcmp(text.data() + pos, bucket.lcp.data(), bucket.prefix_len) != 0) {
      return -1;
    }
  }
  return match_after_lcp(self, text, pos, bucket);
}

}  // namespace

void AddedTokenBuckets::build(const std::vector<AddedToken>& added_tokens) {
  first_byte_to_bucket.fill(k_empty_bucket);
  buckets.clear();
  arena.clear();
  offsets.assign(added_tokens.size() + 1u, 0u);
  if (added_tokens.empty()) { table.reset(0u); return; }
  std::size_t total_bytes = 0;
  for (const AddedToken& token : added_tokens) total_bytes += token.content.size();
  if (total_bytes > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("tokenizer: added token arena exceeds 4 GiB");
  }
  arena.reserve(total_bytes);
  for (std::size_t i = 0; i < added_tokens.size(); ++i) {
    offsets[i] = static_cast<std::uint32_t>(arena.size());
    arena.append(added_tokens[i].content);
  }
  offsets[added_tokens.size()] = static_cast<std::uint32_t>(arena.size());

  table.reset(added_tokens.size());
  std::array<std::vector<std::size_t>, 256> groups;
  for (std::size_t i = 0; i < added_tokens.size(); ++i) {
    const std::string_view content = added_tokens[i].content;
    (void)table.insert(content, static_cast<std::int32_t>(i), arena.data(), offsets.data());
    groups[static_cast<unsigned char>(content.front())].push_back(i);
  }
  for (std::size_t byte_idx = 0; byte_idx < 256u; ++byte_idx) {
    const auto& group = groups[byte_idx];
    if (group.empty()) continue;
    first_byte_to_bucket[byte_idx] = static_cast<std::uint16_t>(buckets.size());
    Bucket bucket;
    bucket.first_byte = static_cast<unsigned char>(byte_idx);
    bucket.min_token_len = added_tokens[group.front()].content.size();
    std::string_view lcp = added_tokens[group.front()].content;
    for (std::size_t idx : group) {
      const std::string_view cur = added_tokens[idx].content;
      bucket.min_token_len = std::min(bucket.min_token_len, cur.size());
      std::size_t common = 0;
      const std::size_t lim = std::min(lcp.size(), cur.size());
      while (common < lim && lcp[common] == cur[common]) ++common;
      lcp = lcp.substr(0, common);
    }
    bucket.prefix_len = std::min(lcp.size(), bucket.min_token_len - 1u);
    bucket.lcp.assign(lcp.substr(0, bucket.prefix_len));
    const std::size_t word_len = std::min<std::size_t>(bucket.prefix_len, 8u);
    if (word_len > 0u) {
      std::memcpy(&bucket.prefix_word, bucket.lcp.data(), word_len);
      bucket.prefix_mask = (word_len == 8u) ? ~0ULL : ((1ULL << (word_len * 8u)) - 1ULL);
    }
    std::array<std::vector<std::uint32_t>, 256> by_next;
    for (std::size_t idx : group) {
      const std::string_view cur = added_tokens[idx].content;
      by_next[static_cast<unsigned char>(cur[bucket.prefix_len])].push_back(static_cast<std::uint32_t>(cur.size()));
    }
    for (std::size_t next_byte = 0; next_byte < 256u; ++next_byte) {
      auto& lens = by_next[next_byte];
      if (lens.empty()) continue;
      std::sort(lens.begin(), lens.end(), std::greater<std::uint32_t>{});
      lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
      bucket.len_offset[next_byte] = static_cast<std::uint32_t>(bucket.lengths_pool.size());
      bucket.len_count[next_byte] = static_cast<std::uint32_t>(lens.size());
      bucket.lengths_pool.insert(bucket.lengths_pool.end(), lens.begin(), lens.end());
    }
    buckets.push_back(std::move(bucket));
  }
}

std::int32_t AddedTokenBuckets::lookup_added_index(std::string_view content) const noexcept {
  return buckets.empty() ? -1 : table.find(content, arena.data(), offsets.data());
}

bool AddedTokenBuckets::find_next(std::string_view text, std::size_t pos, std::size_t& match_pos,
                                  std::int32_t& added_idx) const noexcept {
  if (buckets.empty() || pos >= text.size()) return false;
  if (buckets.size() == 1u) {
    const Bucket& bucket = buckets[0];
    if (bucket.prefix_len >= 2u) {
      while (pos < text.size()) {
        const std::size_t hit = text.find(bucket.lcp, pos);
        if (hit == std::string_view::npos) return false;
        if (const std::int32_t idx = match_after_lcp(*this, text, hit, bucket); idx >= 0) {
          match_pos = hit; added_idx = idx; return true;
        }
        pos = hit + 1u;
      }
      return false;
    }
    while (pos < text.size()) {
      const void* found = std::memchr(text.data() + pos, static_cast<int>(bucket.first_byte), text.size() - pos);
      if (found == nullptr) return false;
      const auto hit = static_cast<std::size_t>(static_cast<const char*>(found) - text.data());
      if (const std::int32_t idx = match_at_bucket(*this, text, hit, 0u); idx >= 0) {
        match_pos = hit; added_idx = idx; return true;
      }
      pos = hit + 1u;
    }
    return false;
  }
  if (buckets.size() == 2u) {
    constexpr std::uint64_t k_ones = 0x0101010101010101ULL;
    constexpr std::uint64_t k_highs = 0x8080808080808080ULL;
    const std::uint64_t splat0 = k_ones * static_cast<std::uint64_t>(buckets[0].first_byte);
    const std::uint64_t splat1 = k_ones * static_cast<std::uint64_t>(buckets[1].first_byte);
    const auto has_zero = [](std::uint64_t v) noexcept { return (v - k_ones) & ~v & k_highs; };
    while (pos + 8u <= text.size()) {
      std::uint64_t word = 0;
      std::memcpy(&word, text.data() + pos, 8u);
      const std::uint64_t mask = has_zero(word ^ splat0) | has_zero(word ^ splat1);
      if (mask == 0ULL) { pos += 8u; continue; }
      const std::size_t hit = pos + static_cast<std::size_t>(std::countr_zero(mask) >> 3U);
      const std::uint16_t bucket_idx = first_byte_to_bucket[static_cast<unsigned char>(text[hit])];
      if (const std::int32_t idx = match_at_bucket(*this, text, hit, bucket_idx); idx >= 0) {
        match_pos = hit; added_idx = idx; return true;
      }
      pos = hit + 1u;
    }
  }
  for (; pos < text.size(); ++pos) {
    const std::uint16_t bucket_idx = first_byte_to_bucket[static_cast<unsigned char>(text[pos])];
    if (bucket_idx == k_empty_bucket) continue;
    if (const std::int32_t idx = match_at_bucket(*this, text, pos, bucket_idx); idx >= 0) {
      match_pos = pos; added_idx = idx; return true;
    }
  }
  return false;
}

}  // namespace tela::text::detail
