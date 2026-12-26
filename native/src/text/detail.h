#pragma once

#include "text/tokenizer.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::text::detail {

inline constexpr std::string_view k_metaspace = "\xE2\x96\x81";
inline constexpr std::int32_t k_max_vocab_id = 16 * 1024 * 1024;
inline constexpr std::uint64_t k_vacant_key = 1ULL;
inline constexpr std::uint64_t k_no_merge = ~0ULL;
inline constexpr std::uint32_t k_no_rank = 0xFFFFFFFFu;
inline constexpr std::size_t k_word_cache_sets = 4096u;

inline std::uint64_t fmix64(std::uint64_t x) noexcept {
  x ^= x >> 33U;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33U;
  x *= 0xC4CEB9FE1A85EC53ULL;
  return x ^ (x >> 33U);
}

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

struct StringViewHash {
  using is_transparent = void;
  std::size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
  std::size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
  std::size_t operator()(const char* s) const noexcept { return std::hash<std::string_view>{}(s); }
};

using StringIdMap = std::unordered_map<std::string, std::int32_t, StringViewHash, std::equal_to<>>;

struct LoadedSpec {
  TokenizerConfig config{};
  SplitRule split_rule = SplitRule::qwen2;
  PrependMetaspace prepend_metaspace = PrependMetaspace::never;
  bool replace_space_with_metaspace = false;
  bool apply_nfc = false;
  bool fuse_unk = false;
  bool ignore_merges = false;
  std::optional<std::int32_t> unk_id;
  StringIdMap vocab;
  std::vector<std::pair<std::string, std::string>> raw_merges;
  std::vector<AddedToken> added_tokens;
  std::int32_t max_id = -1;
};

struct FlatByteTable {
  struct alignas(16) Slot {
    std::uint64_t key = k_vacant_key;
    std::int32_t id = -1;
    std::uint32_t reserved = 0;
  };
  static_assert(sizeof(Slot) == 16);

  std::vector<Slot> slots = std::vector<Slot>(1);
  std::uint64_t mask = 0;

  void reset(std::size_t entry_count);
  bool insert(std::string_view sv, std::int32_t id, const char* arena_data,
              const std::uint32_t* offsets) noexcept;
  std::int32_t find(std::string_view sv, const char* arena_data,
                    const std::uint32_t* offsets) const noexcept;
};

struct AddedTokenBuckets {
  struct Bucket {
    unsigned char first_byte = 0;
    std::size_t min_token_len = 0;
    std::size_t prefix_len = 0;
    std::string lcp;
    std::uint64_t prefix_word = 0;
    std::uint64_t prefix_mask = 0;
    std::array<std::uint32_t, 256> len_offset{};
    std::array<std::uint32_t, 256> len_count{};
    std::vector<std::uint32_t> lengths_pool;
  };

  std::string arena;
  std::vector<std::uint32_t> offsets;
  FlatByteTable table;
  std::array<std::uint16_t, 256> first_byte_to_bucket{};
  std::vector<Bucket> buckets;

  void build(const std::vector<AddedToken>& added_tokens);
  std::int32_t lookup_added_index(std::string_view content) const noexcept;
  bool find_next(std::string_view text, std::size_t pos, std::size_t& match_pos,
                 std::int32_t& added_idx) const noexcept;
};

struct alignas(32) WordCacheSlot {
  std::uint64_t key_lo = 0;
  std::uint64_t key_hi = 0;
  std::int32_t ids[4] = {};
};
static_assert(sizeof(WordCacheSlot) == 32);

struct alignas(64) WordCacheSet {
  WordCacheSlot ways[2];
};
static_assert(sizeof(WordCacheSet) == 64);

struct MergeEntry {
  std::uint32_t rank = k_no_rank;
  std::uint32_t left_sym = 0;
  std::uint32_t merged_sym = 0;
  std::int32_t left_idx = -1;
  std::int32_t right_idx = -1;
};

struct ThreadScratch {
  std::uint64_t cache_epoch = 0;
  std::vector<WordCacheSet> cache_sets;
  std::vector<std::uint32_t> symbols;
  std::vector<MergeEntry> merge_entries;
  std::vector<std::uint64_t> cold_keys;
  std::vector<std::uint64_t> hot_heap;
};

struct RawMerge {
  std::int32_t left = -1;
  std::int32_t right = -1;
  std::int32_t result = -1;
};

struct ColdSlot {
  std::uint64_t key = 0;
  std::uint64_t val = k_no_merge;
};

struct BpeTables {
  bool has_merges = false;
  bool any_unsafe = false;
  std::array<std::int32_t, 256> byte_ids{};
  std::array<std::uint32_t, 256> byte_internal{};
  std::vector<std::int32_t> unmap;
  std::vector<std::uint16_t> top_index;
  std::vector<std::uint64_t> top_values;
  std::vector<ColdSlot> cold_slots = std::vector<ColdSlot>(1);
  std::uint64_t cold_mask = 0;
  bool ignore_merges = false;
  mutable std::unique_ptr<std::atomic<std::uint8_t>[]> foldable;
};

struct SpMergeEntry {
  std::uint64_t key = 0;
  std::int32_t rank = 0;
  std::int32_t result = -1;
};

struct SpTables {
  StringIdMap vocab;
  std::vector<SpMergeEntry> merge_slots;
  std::size_t merge_mask = 0;
  std::array<std::int32_t, 256> byte_ids{};
  std::optional<std::int32_t> unk_id;
  PrependMetaspace prepend_metaspace = PrependMetaspace::never;
  bool replace_space_with_metaspace = false;
  bool byte_fallback = false;
  bool apply_nfc = false;
  bool fuse_unk = false;
  bool ignore_merges = false;
};

bool is_all_ascii(std::string_view text) noexcept;

LoadedSpec load_spec_from_path(const std::filesystem::path& path,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added);

LoadedSpec load_spec_from_json(std::string_view tokenizer_json,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added);

void build_bpe_tables(const LoadedSpec& spec, std::vector<std::string>& raw_tokens,
                      std::vector<bool>& in_vocab, BpeTables& bpe);

void encode_bpe_piece(const BpeTables& bpe, const FlatByteTable& vocab_table, const char* arena,
                      const std::uint32_t* offsets, std::uint64_t epoch, std::string_view piece,
                      ThreadScratch& scratch, std::vector<std::int32_t>& ids);

SpTables build_sp_tables(const LoadedSpec& spec, std::vector<std::string>& decoded_tokens);

void encode_sp_segment(const SpTables& sp, std::string_view segment, bool is_first_segment,
                       std::vector<std::int32_t>& out);

}  // namespace tela::text::detail
