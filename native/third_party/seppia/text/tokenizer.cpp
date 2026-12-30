#include "text/tokenizer.h"

#include "core/check.h"
#ifndef SEPPIA_TEXT_NO_LOADER
#include "weights/io/checkpoint.h"
#endif
#ifndef SEPPIA_TEXT_NO_GGUF
#include "weights/io/gguf.h"
#endif
#include "core/math.h"
#include "core/os.h"
#include "core/json.h"
#include "text/limits.h"
#include "core/string_map.h"
#include "text/pretokenize.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace seppia::text {
namespace {

using Json = nlohmann::json;
using StringIdMap = seppia::StringMap<std::int32_t>;
namespace uni = unicode;

constexpr std::string_view k_o200k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_contraction_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_cjk_num_stage0_pattern = "\\p{N}{1,3}";

constexpr std::int32_t k_gguf_token_control = 3;
constexpr std::int32_t k_gguf_token_user_defined = 4;
constexpr std::int32_t k_gguf_token_unused = 5;
constexpr std::int32_t k_max_vocab_id = limits::k_max_vocab_id;
constexpr std::uint64_t k_vacant_key = 1ULL;
constexpr std::uint16_t k_empty_bucket = 0xFFFFu;
constexpr std::uint64_t k_safe_mask = 1ULL << 30U;
constexpr std::uint64_t k_id_mask = (1ULL << 30U) - 1ULL;
constexpr std::uint64_t k_no_merge = ~0ULL;
constexpr std::uint16_t k_grid_overflow = 0xFFFEu;
constexpr std::uint16_t k_grid_miss = 0xFFFFu;
constexpr std::uint32_t k_no_rank = 0xFFFFFFFFu;
constexpr std::size_t k_word_cache_sets = 4096u;
constexpr std::size_t k_grid_dim = 512u;

std::atomic<std::uint64_t> g_next_tokenizer_epoch{1u};

std::uint64_t fast_hash_bytes(const char* data, std::size_t len) noexcept {
    std::uint64_t h =
        0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    std::size_t off = 0;
    while (off + 8u <= len) {
        std::uint64_t w = 0;
        std::memcpy(&w, data + off, 8u);
        h = std::rotl(h ^ (w * 0x94D049BB133111EBULL), 27) * 0xBF58476D1CE4E5B9ULL;
        off += 8u;
    }
    if (off < len) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, data + off, len - off);
        h ^= tail * 0x94D049BB133111EBULL;
    }
    return math::fmix64(h);
}

std::uint64_t pack_key_and_hash(std::string_view sv, std::uint64_t& hash_out) noexcept {
    const std::size_t len = sv.size();
    if (len <= 7u) {
        std::uint64_t w = 0;
        if (len > 0u) std::memcpy(&w, sv.data(), len);
        const std::uint64_t key = (static_cast<std::uint64_t>(len) << 56U) | w;
        hash_out = math::fmix64(key);
        return key;
    }
    const std::uint64_t h = fast_hash_bytes(sv.data(), len);
    hash_out = h;
    const std::uint64_t tag = std::min<std::uint64_t>(len, 255ULL);
    return (tag << 56U) | (h & 0x00FFFFFFFFFFFFFFULL);
}

struct FlatByteTable {
    struct alignas(16) Slot {
        std::uint64_t key = k_vacant_key;
        std::int32_t id = -1;
        std::uint32_t reserved = 0;
    };
    static_assert(sizeof(Slot) == 16);

    std::vector<Slot> slots = std::vector<Slot>(1);
    std::uint64_t mask = 0;

    void reset(std::size_t entry_count) {
        std::size_t cap = 1;
        while (cap < entry_count * 2u) cap <<= 1u;
        slots.assign(cap, Slot{});
        mask = cap - 1u;
    }

    bool insert(std::string_view sv, std::int32_t id, const char* arena_data,
                const std::uint32_t* offsets) noexcept {
        std::uint64_t h = 0;
        const std::uint64_t key = pack_key_and_hash(sv, h);
        const std::size_t len = sv.size();
        std::uint64_t idx = h & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.key == k_vacant_key) {
                s.key = key;
                s.id = id;
                return true;
            }
            if (s.key == key) {
                if (len <= 7u) return false;
                const std::uint32_t start = offsets[static_cast<std::size_t>(s.id)];
                const std::uint32_t end = offsets[static_cast<std::size_t>(s.id) + 1u];
                if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) {
                    return false;
                }
            }
            idx = (idx + 1u) & mask;
        }
    }

    std::int32_t find(std::string_view sv, const char* arena_data,
                      const std::uint32_t* offsets) const noexcept {
        std::uint64_t h = 0;
        const std::uint64_t key = pack_key_and_hash(sv, h);
        const std::size_t len = sv.size();
        std::uint64_t idx = h & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.key == k_vacant_key) return -1;
            if (s.key == key) {
                if (len <= 7u) return s.id;
                const std::uint32_t start = offsets[static_cast<std::size_t>(s.id)];
                const std::uint32_t end = offsets[static_cast<std::size_t>(s.id) + 1u];
                if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) {
                    return s.id;
                }
            }
            idx = (idx + 1u) & mask;
        }
    }
};

struct AddedTokenBuckets {
    struct Bucket {
        unsigned char first_byte = 0;
        std::size_t min_token_len = 0;
        std::size_t plen = 0;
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

    void build(const std::vector<AddedToken>& added_tokens) {
        first_byte_to_bucket.fill(k_empty_bucket);
        buckets.clear();
        arena.clear();
        offsets.assign(added_tokens.size() + 1u, 0u);
        if (added_tokens.empty()) {
            table.reset(0);
            return;
        }
        std::size_t total_bytes = 0;
        for (const AddedToken& t : added_tokens) total_bytes += t.content.size();
        SEPPIA_CHECK(total_bytes <= std::numeric_limits<std::uint32_t>::max(),
                     "added token arena exceeds 4 GiB");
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

        for (std::size_t b0 = 0; b0 < 256u; ++b0) {
            const auto& grp = groups[b0];
            if (grp.empty()) continue;
            first_byte_to_bucket[b0] = static_cast<std::uint16_t>(buckets.size());
            Bucket bucket;
            bucket.first_byte = static_cast<unsigned char>(b0);
            bucket.min_token_len = added_tokens[grp.front()].content.size();
            std::string_view lcp = added_tokens[grp.front()].content;
            for (std::size_t idx : grp) {
                const std::string_view cur = added_tokens[idx].content;
                bucket.min_token_len = std::min(bucket.min_token_len, cur.size());
                std::size_t common = 0;
                const std::size_t lim = std::min(lcp.size(), cur.size());
                while (common < lim && lcp[common] == cur[common]) ++common;
                lcp = lcp.substr(0, common);
            }
            bucket.plen = std::min(lcp.size(), bucket.min_token_len - 1u);
            bucket.lcp.assign(lcp.substr(0, bucket.plen));
            const std::size_t wlen = std::min<std::size_t>(bucket.plen, 8u);
            if (wlen > 0u) {
                std::memcpy(&bucket.prefix_word, bucket.lcp.data(), wlen);
                bucket.prefix_mask =
                    (wlen == 8u) ? ~0ULL : ((1ULL << (wlen * 8u)) - 1ULL);
            }

            std::array<std::vector<std::uint32_t>, 256> by_next;
            for (std::size_t idx : grp) {
                const std::string_view cur = added_tokens[idx].content;
                const auto nb = static_cast<unsigned char>(cur[bucket.plen]);
                by_next[nb].push_back(static_cast<std::uint32_t>(cur.size()));
            }
            for (std::size_t nb = 0; nb < 256u; ++nb) {
                auto& lens = by_next[nb];
                if (lens.empty()) continue;
                std::sort(lens.begin(), lens.end(), std::greater<std::uint32_t>{});
                lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
                bucket.len_offset[nb] = static_cast<std::uint32_t>(bucket.lengths_pool.size());
                bucket.len_count[nb] = static_cast<std::uint32_t>(lens.size());
                bucket.lengths_pool.insert(bucket.lengths_pool.end(), lens.begin(), lens.end());
            }
            buckets.push_back(std::move(bucket));
        }
    }

    std::int32_t lookup_added_index(std::string_view content) const noexcept {
        if (buckets.empty()) return -1;
        return table.find(content, arena.data(), offsets.data());
    }

    std::int32_t match_after_lcp(std::string_view text, std::size_t pos,
                                 const Bucket& b) const noexcept {
        const std::size_t rem = text.size() - pos;
        if (rem < b.min_token_len) return -1;
        const auto nb = static_cast<unsigned char>(text[pos + b.plen]);
        const std::uint32_t count = b.len_count[nb];
        if (count == 0u) return -1;
        const std::uint32_t* lens = b.lengths_pool.data() + b.len_offset[nb];
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::size_t cand_len = lens[k];
            if (cand_len > rem) continue;
            const std::int32_t idx =
                table.find(text.substr(pos, cand_len), arena.data(), offsets.data());
            if (idx >= 0) return idx;
        }
        return -1;
    }

    std::int32_t match_at(std::string_view text, std::size_t pos,
                          std::uint16_t bidx) const noexcept {
        const Bucket& b = buckets[bidx];
        const std::size_t rem = text.size() - pos;
        if (rem < b.min_token_len) return -1;
        if (b.plen > 0u) {
            if (rem >= 8u && b.plen <= 8u) {
                std::uint64_t chunk = 0;
                std::memcpy(&chunk, text.data() + pos, 8u);
                if (((chunk ^ b.prefix_word) & b.prefix_mask) != 0ULL) return -1;
            } else if (std::memcmp(text.data() + pos, b.lcp.data(), b.plen) != 0) {
                return -1;
            }
        }
        return match_after_lcp(text, pos, b);
    }

    bool find_next(std::string_view text, std::size_t pos, std::size_t& match_pos,
                   std::int32_t& added_idx) const noexcept {
        if (buckets.empty() || pos >= text.size()) return false;
        if (buckets.size() == 1u) {
            const Bucket& b = buckets[0];
            if (b.plen >= 2u) {
                while (pos < text.size()) {
                    const std::size_t hit = text.find(b.lcp, pos);
                    if (hit == std::string_view::npos) return false;
                    const std::int32_t idx = match_after_lcp(text, hit, b);
                    if (idx >= 0) {
                        match_pos = hit;
                        added_idx = idx;
                        return true;
                    }
                    pos = hit + 1u;
                }
                return false;
            }
            while (pos < text.size()) {
                const void* found =
                    std::memchr(text.data() + pos, static_cast<int>(b.first_byte), text.size() - pos);
                if (found == nullptr) return false;
                const auto hit = static_cast<std::size_t>(static_cast<const char*>(found) - text.data());
                const std::int32_t idx = match_at(text, hit, 0u);
                if (idx >= 0) {
                    match_pos = hit;
                    added_idx = idx;
                    return true;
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
            const auto has_zero_byte = [](std::uint64_t v) noexcept {
                return (v - k_ones) & ~v & k_highs;
            };
            while (pos + 8u <= text.size()) {
                std::uint64_t w = 0;
                std::memcpy(&w, text.data() + pos, 8u);
                const std::uint64_t mask = has_zero_byte(w ^ splat0) | has_zero_byte(w ^ splat1);
                if (mask == 0ULL) {
                    pos += 8u;
                    continue;
                }
                const std::size_t hit = pos + static_cast<std::size_t>(std::countr_zero(mask) >> 3U);
                const std::uint16_t bidx = first_byte_to_bucket[static_cast<unsigned char>(text[hit])];
                const std::int32_t idx = match_at(text, hit, bidx);
                if (idx >= 0) {
                    match_pos = hit;
                    added_idx = idx;
                    return true;
                }
                pos = hit + 1u;
            }
        }
        for (; pos < text.size(); ++pos) {
            const std::uint16_t bidx = first_byte_to_bucket[static_cast<unsigned char>(text[pos])];
            if (bidx == k_empty_bucket) continue;
            const std::int32_t idx = match_at(text, pos, bidx);
            if (idx >= 0) {
                match_pos = pos;
                added_idx = idx;
                return true;
            }
        }
        return false;
    }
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

struct WordCache {
    std::uint64_t epoch = 0;
    std::vector<WordCacheSet> sets;

    void ensure_epoch(std::uint64_t target_epoch) {
        if (epoch == target_epoch && !sets.empty()) return;
        if (sets.empty()) {
            sets.resize(k_word_cache_sets);
        } else {
            std::fill(sets.begin(), sets.end(), WordCacheSet{});
        }
        epoch = target_epoch;
    }

    static void pack_piece(std::string_view piece, std::uint64_t& key_lo,
                           std::uint64_t& key_hi_tag) noexcept {
        const std::size_t len = piece.size();
        key_lo = 0;
        key_hi_tag = 0;
        std::memcpy(&key_lo, piece.data(), std::min<std::size_t>(len, 8u));
        if (len > 8u) std::memcpy(&key_hi_tag, piece.data() + 8u, len - 8u);
        key_hi_tag |= static_cast<std::uint64_t>(len) << 60U;
    }

    bool lookup(std::string_view piece, std::vector<std::int32_t>& out) noexcept {
        constexpr std::uint64_t k_key_mask = ~0x0F00000000000000ULL;
        std::uint64_t k_lo = 0;
        std::uint64_t k_hi_tag = 0;
        pack_piece(piece, k_lo, k_hi_tag);
        const std::size_t idx =
            static_cast<std::size_t>(math::fmix64(k_lo ^ math::fmix64(k_hi_tag)) & (k_word_cache_sets - 1u));
        WordCacheSet& set = sets[idx];
        if (set.ways[0].key_lo == k_lo && (set.ways[0].key_hi & k_key_mask) == k_hi_tag) {
            const std::size_t count = static_cast<std::size_t>((set.ways[0].key_hi >> 56U) & 0xFu);
            out.insert(out.end(), set.ways[0].ids, set.ways[0].ids + count);
            return true;
        }
        if (set.ways[1].key_lo == k_lo && (set.ways[1].key_hi & k_key_mask) == k_hi_tag) {
            std::swap(set.ways[0], set.ways[1]);
            const std::size_t count = static_cast<std::size_t>((set.ways[0].key_hi >> 56U) & 0xFu);
            out.insert(out.end(), set.ways[0].ids, set.ways[0].ids + count);
            return true;
        }
        return false;
    }

    void insert(std::string_view piece, const std::int32_t* ids, std::size_t count) noexcept {
        std::uint64_t k_lo = 0;
        std::uint64_t k_hi_tag = 0;
        pack_piece(piece, k_lo, k_hi_tag);
        const std::size_t idx =
            static_cast<std::size_t>(math::fmix64(k_lo ^ math::fmix64(k_hi_tag)) & (k_word_cache_sets - 1u));
        WordCacheSet& set = sets[idx];
        set.ways[1] = set.ways[0];
        WordCacheSlot slot{};
        slot.key_lo = k_lo;
        slot.key_hi = k_hi_tag | (static_cast<std::uint64_t>(count) << 56U);
        for (std::size_t i = 0; i < count; ++i) slot.ids[i] = ids[i];
        set.ways[0] = slot;
    }
};

struct MergeEntry {
    std::uint32_t rank = k_no_rank;
    std::uint32_t left_sym = 0;
    std::uint32_t merged_sym = 0;
    std::int32_t left_idx = -1;
    std::int32_t right_idx = -1;
};

struct RankEntry {
    std::uint32_t start = 0;
    std::uint32_t end = 0;
    std::uint32_t rank = k_no_rank;
    std::int32_t left_idx = -1;
    std::int32_t right_idx = -1;
};

struct ThreadScratch {
    WordCache word_cache;
    std::vector<std::uint32_t> symbols;
    std::vector<MergeEntry> merge_entries;
    std::vector<RankEntry> rank_entries;
    std::vector<std::uint64_t> cold_keys;
    std::vector<std::uint64_t> hot_heap;
    std::string nfc_buf;
};

thread_local ThreadScratch tl_scratch;

struct RawMerge {
    std::int32_t left = -1;
    std::int32_t right = -1;
    std::int32_t result = -1;
};

class ColdMergeTable {
  public:
    struct Slot {
        std::uint64_t key = 0;
        std::uint64_t val = k_no_merge;
    };

    void reset(std::size_t entry_count) {
        std::size_t capacity = 1;
        while (capacity < entry_count * 2u) capacity <<= 1u;
        slots_.assign(capacity, Slot{});
        mask_ = capacity - 1u;
    }

    bool insert(std::uint64_t key, std::uint64_t val) noexcept {
        std::uint64_t index = math::splitmix64(key) & mask_;
        while (slots_[index].val != k_no_merge) {
            if (slots_[index].key == key) return false;
            index = (index + 1u) & mask_;
        }
        slots_[index] = Slot{key, val};
        return true;
    }

    std::uint64_t find(std::uint64_t key) const noexcept {
        std::uint64_t index = math::splitmix64(key) & mask_;
        while (true) {
            const Slot& slot = slots_[index];
            if (slot.val == k_no_merge) return k_no_merge;
            if (slot.key == key) return slot.val;
            index = (index + 1u) & mask_;
        }
    }

  private:
    std::vector<Slot> slots_ = std::vector<Slot>(1);
    std::uint64_t mask_ = 0;
};

struct BpeTables {
    bool has_merges = false;
    bool any_unsafe = false;
    std::array<std::uint32_t, 256> byte_internal{};
    std::vector<std::int32_t> unmap;
    std::vector<std::uint16_t> top_index;
    std::vector<std::uint64_t> top_values;
    ColdMergeTable cold_table;

    static std::uint64_t pack_pair(std::uint32_t left, std::uint32_t right) noexcept {
        return (static_cast<std::uint64_t>(left) << 32U) | static_cast<std::uint64_t>(right);
    }

    void build(const std::vector<RawMerge>& raw_merges,
               const std::array<std::int32_t, 256>& byte_ids_ext, std::size_t vocab_count,
               const char* err_prefix) {
        has_merges = !raw_merges.empty();
        any_unsafe = false;
        unmap.clear();
        top_index.clear();
        top_values.clear();
        cold_table.reset(0);
        if (!has_merges) return;

        SEPPIA_CHECK(raw_merges.size() < 0xFFFFFFFFu, "BPE merge count exceeds 32-bit limit");
        constexpr std::uint32_t k_unmapped = 0xFFFFFFFFu;
        std::vector<std::uint32_t> ext_to_int(vocab_count, k_unmapped);
        std::vector<std::uint32_t> min_prod_rank(vocab_count, k_no_rank);
        for (std::size_t r = 0; r < raw_merges.size(); ++r) {
            const auto prod = static_cast<std::size_t>(raw_merges[r].result);
            min_prod_rank[prod] = std::min(min_prod_rank[prod], static_cast<std::uint32_t>(r));
        }

        unmap.reserve(std::min<std::size_t>(vocab_count, raw_merges.size() + 256u));
        auto assign_ext = [&](std::int32_t ext_id) -> std::uint32_t {
            const auto idx = static_cast<std::size_t>(ext_id);
            if (ext_to_int[idx] != k_unmapped) return ext_to_int[idx];
            const auto iid = static_cast<std::uint32_t>(unmap.size());
            ext_to_int[idx] = iid;
            unmap.push_back(ext_id);
            return iid;
        };
        for (int b = 0; b < 256; ++b) {
            byte_internal[static_cast<std::size_t>(b)] = assign_ext(byte_ids_ext[static_cast<std::size_t>(b)]);
        }

        std::vector<std::pair<std::uint32_t, std::int32_t>> products;
        products.reserve(raw_merges.size());
        for (std::size_t ext = 0; ext < vocab_count; ++ext) {
            if (min_prod_rank[ext] != k_no_rank && ext_to_int[ext] == k_unmapped) {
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
        SEPPIA_CHECK(unmap.size() < (1u << 30U), "BPE internal vocabulary exceeds 30-bit limit");

        const std::size_t num_int = unmap.size();
        std::vector<std::uint32_t> min_rank_left(num_int, k_no_rank);
        std::vector<std::uint32_t> min_rank_right(num_int, k_no_rank);
        for (std::size_t r = 0; r < raw_merges.size(); ++r) {
            const auto r32 = static_cast<std::uint32_t>(r);
            const std::uint32_t ia = ext_to_int[static_cast<std::size_t>(raw_merges[r].left)];
            const std::uint32_t ib = ext_to_int[static_cast<std::size_t>(raw_merges[r].right)];
            min_rank_left[ia] = std::min(min_rank_left[ia], r32);
            min_rank_right[ib] = std::min(min_rank_right[ib], r32);
        }

        std::size_t grid_used = 0;
        std::size_t cold_count = 0;
        for (const RawMerge& rm : raw_merges) {
            const std::uint32_t ia = ext_to_int[static_cast<std::size_t>(rm.left)];
            const std::uint32_t ib = ext_to_int[static_cast<std::size_t>(rm.right)];
            if ((ia | ib) < k_grid_dim && grid_used < k_grid_overflow) {
                ++grid_used;
            } else {
                ++cold_count;
            }
        }

        top_index.assign(k_grid_dim * k_grid_dim, k_grid_miss);
        top_values.reserve(grid_used);
        cold_table.reset(cold_count);

        for (std::size_t r = 0; r < raw_merges.size(); ++r) {
            const auto r32 = static_cast<std::uint32_t>(r);
            const std::uint32_t ia = ext_to_int[static_cast<std::size_t>(raw_merges[r].left)];
            const std::uint32_t ib = ext_to_int[static_cast<std::size_t>(raw_merges[r].right)];
            const std::uint32_t ip = ext_to_int[static_cast<std::size_t>(raw_merges[r].result)];
            const bool is_safe = (r32 < min_rank_left[ip]) && (r32 < min_rank_right[ip]);
            if (!is_safe) any_unsafe = true;
            const std::uint64_t val = (static_cast<std::uint64_t>(r32) << 32U) |
                                      (is_safe ? k_safe_mask : 0ULL) | static_cast<std::uint64_t>(ip);
            if ((ia | ib) < k_grid_dim) {
                const std::size_t cell = (static_cast<std::size_t>(ia) << 9U) | static_cast<std::size_t>(ib);
                if (top_index[cell] < k_grid_overflow) {
                    throw std::invalid_argument(std::string(err_prefix) + "duplicate merge");
                }
                if (top_index[cell] == k_grid_miss && top_values.size() < k_grid_overflow) {
                    top_index[cell] = static_cast<std::uint16_t>(top_values.size());
                    top_values.push_back(val);
                    continue;
                }
                top_index[cell] = k_grid_overflow;
            }
            if (!cold_table.insert(pack_pair(ia, ib), val)) {
                throw std::invalid_argument(std::string(err_prefix) + "duplicate merge");
            }
        }
    }

    inline std::uint64_t get_value(std::uint32_t a, std::uint32_t b) const noexcept {
        if ((a | b) < k_grid_dim) {
            const std::uint16_t idx = top_index[(static_cast<std::size_t>(a) << 9U) | static_cast<std::size_t>(b)];
            if (idx < k_grid_overflow) return top_values[idx];
            if (idx == k_grid_miss) return k_no_merge;
        }
        return cold_table.find(pack_pair(a, b));
    }

    void merge_multipass(std::string_view piece, ThreadScratch& scratch,
                         std::vector<std::int32_t>& ids) const {
        const std::size_t n = piece.size();
        auto& syms = scratch.symbols;
        syms.resize(n);
        std::uint32_t prev = byte_internal[static_cast<unsigned char>(piece[0])];
        syms[0] = prev;
        std::uint64_t target = k_no_merge;
        for (std::size_t i = 1; i < n; ++i) {
            const std::uint32_t cur = byte_internal[static_cast<unsigned char>(piece[i])];
            syms[i] = cur;
            const std::uint64_t v = get_value(prev, cur);
            if (v < target) target = v;
            prev = cur;
        }
        std::size_t len = n;
        while (target != k_no_merge) {
            const bool target_safe = !any_unsafe || ((target & k_safe_mask) != 0ULL);
            const std::uint32_t prod = static_cast<std::uint32_t>(target & k_id_mask);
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
                            const std::uint32_t s = syms[read++];
                            if (write > 0u) {
                                const std::uint64_t pv = get_value(syms[write - 1u], s);
                                if (pv < next_target) next_target = pv;
                            }
                            syms[write++] = s;
                        }
                        break;
                    }
                    const std::uint64_t v = get_value(syms[read], syms[read + 1u]);
                    if (v == target) {
                        if (write > 0u) {
                            const std::uint64_t pv = get_value(syms[write - 1u], prod);
                            if (pv < next_target) next_target = pv;
                        }
                        syms[write++] = prod;
                        read += 2u;
                        merged_once = true;
                        prev_was_merge = true;
                        continue;
                    }
                    if (write > 0u) {
                        const std::uint64_t pv =
                            prev_was_merge ? get_value(syms[write - 1u], syms[read]) : prev_pair_val;
                        if (pv < next_target) next_target = pv;
                    }
                    syms[write++] = syms[read++];
                    prev_pair_val = v;
                    prev_was_merge = false;
                } else {
                    if (write > 0u) {
                        const std::uint64_t pv =
                            prev_was_merge ? get_value(syms[write - 1u], syms[read]) : prev_pair_val;
                        if (pv < next_target) next_target = pv;
                    }
                    syms[write++] = syms[read++];
                }
            }
            len = write;
            target = next_target;
        }
        for (std::size_t i = 0; i < len; ++i) ids.push_back(unmap[syms[i]]);
    }

    void merge_hot_cold(std::string_view piece, ThreadScratch& scratch,
                        std::vector<std::int32_t>& ids) const {
        const std::size_t n = piece.size();
        SEPPIA_CHECK(n <= 0x7FFFFFFFu, "BPE piece length exceeds 31-bit limit");
        auto& entries = scratch.merge_entries;
        auto& cold_keys = scratch.cold_keys;
        auto& hot_heap = scratch.hot_heap;
        entries.resize(n);
        cold_keys.clear();
        hot_heap.clear();
        for (std::size_t i = 0; i < n; ++i) {
            entries[i] = MergeEntry{
                .rank = k_no_rank,
                .left_sym = byte_internal[static_cast<unsigned char>(piece[i])],
                .merged_sym = 0u,
                .left_idx = static_cast<std::int32_t>(i) - 1,
                .right_idx = (i + 1u < n) ? static_cast<std::int32_t>(i + 1u) : -1,
            };
        }
        for (std::size_t i = 0; i + 1u < n; ++i) {
            const std::uint64_t v = get_value(entries[i].left_sym, entries[i + 1u].left_sym);
            if (v != k_no_merge) {
                const auto rank = static_cast<std::uint32_t>(v >> 32U);
                entries[i].rank = rank;
                entries[i].merged_sym = static_cast<std::uint32_t>(v & k_id_mask);
                cold_keys.push_back((static_cast<std::uint64_t>(rank) << 32U) | static_cast<std::uint32_t>(i));
            }
        }
        std::sort(cold_keys.begin(), cold_keys.end());
        std::size_t cold_pos = 0;
        const auto heap_cmp = std::greater<std::uint64_t>{};
        while (true) {
            const bool has_cold = cold_pos < cold_keys.size();
            const bool has_hot = !hot_heap.empty();
            if (!has_cold && !has_hot) break;
            std::uint64_t key = 0;
            if (has_cold && (!has_hot || cold_keys[cold_pos] <= hot_heap.front())) {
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
            const std::int32_t ridx = left.right_idx;
            MergeEntry& right = entries[static_cast<std::size_t>(ridx)];
            left.left_sym = left.merged_sym;
            left.rank = k_no_rank;
            right.rank = k_no_rank;
            const std::int32_t next_idx = right.right_idx;
            left.right_idx = next_idx;
            if (next_idx >= 0) entries[static_cast<std::size_t>(next_idx)].left_idx = static_cast<std::int32_t>(idx);
            if (left.left_idx >= 0) {
                MergeEntry& prev = entries[static_cast<std::size_t>(left.left_idx)];
                const std::uint64_t pv = get_value(prev.left_sym, left.left_sym);
                if (pv != k_no_merge) {
                    const auto pr = static_cast<std::uint32_t>(pv >> 32U);
                    prev.rank = pr;
                    prev.merged_sym = static_cast<std::uint32_t>(pv & k_id_mask);
                    hot_heap.push_back((static_cast<std::uint64_t>(pr) << 32U) |
                                       static_cast<std::uint32_t>(left.left_idx));
                    std::push_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
                } else {
                    prev.rank = k_no_rank;
                }
            }
            if (next_idx >= 0) {
                const std::uint64_t nv =
                    get_value(left.left_sym, entries[static_cast<std::size_t>(next_idx)].left_sym);
                if (nv != k_no_merge) {
                    const auto nr = static_cast<std::uint32_t>(nv >> 32U);
                    left.rank = nr;
                    left.merged_sym = static_cast<std::uint32_t>(nv & k_id_mask);
                    hot_heap.push_back((static_cast<std::uint64_t>(nr) << 32U) | idx);
                    std::push_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
                }
            }
        }
        for (std::int32_t cur = 0; cur >= 0; cur = entries[static_cast<std::size_t>(cur)].right_idx) {
            ids.push_back(unmap[entries[static_cast<std::size_t>(cur)].left_sym]);
        }
    }
};

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("tokenizer.json: unsupported ") + what);
}

bool has_type(const Json& v, const char* name) {
    return v.is_object() && v.contains("type") && v["type"] == name;
}

struct PipelineSpec {
    Tokenizer::SplitRule split_rule = Tokenizer::SplitRule::gpt4_o200k;
    bool nfc_normalize = false;
    bool ignore_merges = true;
};

PipelineSpec validate_pipeline(const Json& root, const Json& model) {
    PipelineSpec spec{};
    if (root.contains("normalizer") && !root["normalizer"].is_null()) {
        require(has_type(root["normalizer"], "NFC"), "normalizer (expected none or NFC)");
        spec.nfc_normalize = true;
    }
    const Json& pre = root.at("pre_tokenizer");
    require(has_type(pre, "Sequence") && pre.contains("pretokenizers") && pre["pretokenizers"].is_array(),
            "pre_tokenizer");
    const auto& pts = pre["pretokenizers"];
    Tokenizer::SplitRule rule = Tokenizer::SplitRule::gpt4_o200k;
    std::size_t bytes_idx = 1;
    if (pts.size() == 2u) {
        const Json& split = pts[0];
        require(has_type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        const std::string regex = split["pattern"].value("Regex", std::string{});
        if (regex == k_contraction_split_pattern) {
            rule = Tokenizer::SplitRule::cl100k_digit1;
        } else {
            require(regex == k_o200k_split_pattern, "pre_tokenizer.Split");
        }
    } else if (pts.size() == 4u) {
        for (std::size_t i = 0; i < 3u; ++i) {
            const Json& split = pts[i];
            require(has_type(split, "Split") && split.contains("pattern") &&
                        split["pattern"].is_object() &&
                        split.value("behavior", std::string{}) == "Isolated" &&
                        split.value("invert", Json(false)) == false &&
                        split["pattern"].contains("Regex") && split["pattern"]["Regex"].is_string(),
                    "pre_tokenizer.Split");
        }
        const std::string regex0 = pts[0]["pattern"].value("Regex", std::string{});
        require(regex0 == k_cjk_num_stage0_pattern, "pre_tokenizer.Split");
        rule = Tokenizer::SplitRule::cjk_numeric_v1;
        bytes_idx = 3;
    } else {
        require(false, "pre_tokenizer");
    }
    const Json& bytes = pts[bytes_idx];
    require(has_type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                bytes.value("use_regex", Json(true)) == false,
            "pre_tokenizer.ByteLevel");
    require(has_type(root.at("decoder"), "ByteLevel"), "decoder");
    require(has_type(model, "BPE"), "model.type");
    if (model.contains("ignore_merges") && !model["ignore_merges"].is_null()) {
        require(model["ignore_merges"].is_boolean(), "model.ignore_merges");
        spec.ignore_merges = model["ignore_merges"].get<bool>();
    } else {
        spec.ignore_merges = false;
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    require(!model.contains("dropout") || model["dropout"].is_null(), "model.dropout");
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    spec.split_rule = rule;
    return spec;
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

std::unordered_map<std::int32_t, char> build_byte_decoder(const std::array<std::int32_t, 256>& b2c) {
    std::unordered_map<std::int32_t, char> decoder;
    decoder.reserve(256);
    for (int b = 0; b < 256; ++b) decoder.emplace(b2c[static_cast<std::size_t>(b)], static_cast<char>(b));
    return decoder;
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

std::string byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder) {
    std::string bytes;
    if (!try_byte_level_to_bytes(token, decoder, bytes)) {
        throw std::invalid_argument("tokenizer vocabulary token outside the byte-level alphabet");
    }
    return bytes;
}

#ifndef SEPPIA_TEXT_NO_GGUF
std::optional<std::int32_t> read_gguf_token_id(const weights::gguf::File& file, std::string_view key, std::size_t vocab_size) {
    if (const auto u = file.kv_u64(key)) {
        if (*u >= vocab_size) throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        return static_cast<std::int32_t>(*u);
    }
    if (const auto i = file.kv_i64(key)) {
        if (*i < 0 || static_cast<std::size_t>(*i) >= vocab_size) {
            throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        }
        return static_cast<std::int32_t>(*i);
    }
    return std::nullopt;
}

std::vector<std::int32_t> read_gguf_token_types(const weights::gguf::File& file, std::size_t expected_count) {
    if (const auto* i32 = file.kv_i32_array("tokenizer.ggml.token_type")) {
        if (i32->size() != expected_count) {
            throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
        }
        return *i32;
    }
    if (const auto* arr = file.kv_array("tokenizer.ggml.token_type")) {
        if (const auto* u32 = std::get_if<std::vector<std::uint32_t>>(&arr->data)) {
            if (u32->size() != expected_count) {
                throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
            }
            std::vector<std::int32_t> out(u32->size());
            for (std::size_t i = 0; i < u32->size(); ++i) out[i] = static_cast<std::int32_t>((*u32)[i]);
            return out;
        }
        throw std::invalid_argument("gguf: tokenizer.ggml.token_type must be an integer array");
    }
    return {};
}
#endif

void append_raw_merge(std::vector<RawMerge>& out, const StringIdMap& by_symbol, std::string_view left,
                      std::string_view right, std::string& merged, const char* prefix) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto l = by_symbol.find(left);
    const auto r = by_symbol.find(right);
    const auto m = by_symbol.find(std::string_view(merged));
    if (l == by_symbol.end() || r == by_symbol.end() || m == by_symbol.end()) {
        throw std::invalid_argument(std::string(prefix) + "merge references a symbol outside the vocabulary");
    }
    out.push_back(RawMerge{l->second, r->second, m->second});
}

void populate_byte_ids(std::array<std::int32_t, 256>& byte_ids, const StringIdMap& by_symbol,
                       const std::array<std::int32_t, 256>& b2c, const char* prefix) {
    for (int b = 0; b < 256; ++b) {
        const std::string sym = uni::codepoint_to_utf8(b2c[static_cast<std::size_t>(b)]);
        const auto it = by_symbol.find(std::string_view(sym));
        if (it == by_symbol.end()) throw std::invalid_argument(std::string(prefix) + "byte token missing");
        byte_ids[static_cast<std::size_t>(b)] = it->second;
    }
}

std::int32_t parse_nonneg_id(std::string_view src, const char* err) {
    if (src.empty()) throw std::invalid_argument(err);
    std::int64_t v = 0;
    for (char ch : src) {
        if (ch < '0' || ch > '9') throw std::invalid_argument(err);
        v = v * 10 + (ch - '0');
        if (v > k_max_vocab_id) throw std::invalid_argument(err);
    }
    return static_cast<std::int32_t>(v);
}

std::string decode_base64_bytes(std::string_view src) {
    if (src.empty() || (src.size() & 3u) == 1u) {
        throw std::invalid_argument("tiktoken.model: invalid base64 token");
    }
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    out.reserve((src.size() * 3u) / 4u);
    std::uint32_t buf = 0;
    int bits = 0;
    int pad_count = 0;
    for (unsigned char ch : src) {
        if (ch == '=') {
            if (++pad_count > 2) throw std::invalid_argument("tiktoken.model: invalid base64 token");
            continue;
        }
        const int v = val(ch);
        if (v < 0 || pad_count > 0) throw std::invalid_argument("tiktoken.model: invalid base64 token");
        buf = (buf << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFFu));
        }
    }
    if (out.empty()) throw std::invalid_argument("tiktoken.model: empty base64 token");
    return out;
}

std::string extract_config_token(const Json& cfg, const char* key) {
    if (!cfg.is_object() || !cfg.contains(key)) return {};
    const Json& v = cfg[key];
    if (v.is_string()) return v.get<std::string>();
    if (v.is_object() && v.contains("content") && v["content"].is_string()) {
        return v["content"].get<std::string>();
    }
    return {};
}

bool is_all_ascii(std::string_view s) noexcept {
    std::size_t off = 0;
    while (off + 8u <= s.size()) {
        std::uint64_t w = 0;
        std::memcpy(&w, s.data() + off, 8u);
        if ((w & 0x8080808080808080ULL) != 0ULL) return false;
        off += 8u;
    }
    for (; off < s.size(); ++off) {
        if (static_cast<unsigned char>(s[off]) >= 0x80u) return false;
    }
    return true;
}

}  // namespace

struct Tokenizer::Impl {
    std::uint64_t epoch = g_next_tokenizer_epoch.fetch_add(1u, std::memory_order_relaxed);
    std::string vocab_arena;
    std::vector<std::uint32_t> token_offsets;
    std::size_t vocab_count = 0;
    std::vector<bool> special;
    std::vector<bool> added;
    FlatByteTable vocab_table;
    BpeTables bpe;
    mutable std::unique_ptr<std::atomic<std::uint8_t>[]> foldable;
    std::array<std::int32_t, 256> byte_ids{};
    std::size_t max_added_bytes = 0;
    std::vector<AddedToken> added_tokens;
    AddedTokenBuckets added_buckets;
    std::optional<std::int32_t> bos_id;
    std::optional<std::int32_t> eos_id;
    std::vector<std::int32_t> eos_ids;
    SplitRule split_rule = SplitRule::gpt4_o200k;
    std::string pre_tokenizer;
    bool rank_bpe = false;
    bool nfc_normalize = false;
    bool ignore_merges = false;

    std::string_view token_view(std::int32_t id) const noexcept {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_count) return {};
        const auto idx = static_cast<std::size_t>(id);
        const std::uint32_t start = token_offsets[idx];
        const std::uint32_t end = token_offsets[idx + 1u];
        return std::string_view(vocab_arena.data() + start, end - start);
    }

    std::int32_t find_vocab(std::string_view sv) const noexcept {
        return vocab_table.find(sv, vocab_arena.data(), token_offsets.data());
    }

    void build_vocab_storage(const std::vector<std::string>& raw_tokens,
                             const std::vector<bool>& in_vocab, bool reject_dup,
                             const char* dup_err) {
        vocab_count = raw_tokens.size();
        std::size_t total_bytes = 0;
        std::size_t vocab_entries = 0;
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            total_bytes += raw_tokens[i].size();
            if (in_vocab[i]) ++vocab_entries;
        }
        SEPPIA_CHECK(total_bytes <= std::numeric_limits<std::uint32_t>::max(),
                     "tokenizer vocab arena exceeds 4 GiB");
        vocab_arena.clear();
        vocab_arena.reserve(total_bytes + 8u);
        token_offsets.resize(raw_tokens.size() + 1u);
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            token_offsets[i] = static_cast<std::uint32_t>(vocab_arena.size());
            vocab_arena.append(raw_tokens[i]);
        }
        token_offsets[raw_tokens.size()] = static_cast<std::uint32_t>(vocab_arena.size());
        vocab_arena.append(8u, '\0');

        vocab_table.reset(vocab_entries);
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            if (!in_vocab[i]) continue;
            const std::uint32_t start = token_offsets[i];
            const std::uint32_t end = token_offsets[i + 1u];
            const std::string_view sv(vocab_arena.data() + start, end - start);
            if (!vocab_table.insert(sv, static_cast<std::int32_t>(i), vocab_arena.data(),
                                    token_offsets.data()) &&
                reject_dup) {
                throw std::invalid_argument(dup_err);
            }
        }
        if (!ignore_merges && !rank_bpe) {
            foldable = std::make_unique<std::atomic<std::uint8_t>[]>(vocab_count);
        }
    }

    void run_merge_bpe(std::string_view piece, ThreadScratch& scratch,
                       std::vector<std::int32_t>& ids) const {
        if (!bpe.has_merges) {
            for (const char ch : piece) ids.push_back(byte_ids[static_cast<unsigned char>(ch)]);
            return;
        }
        const std::size_t n = piece.size();
        const bool use_multipass = (n <= 8u) || (n <= 24u && is_all_ascii(piece));
        if (use_multipass) {
            bpe.merge_multipass(piece, scratch, ids);
        } else {
            bpe.merge_hot_cold(piece, scratch, ids);
        }
    }

    void encode_rank_short(std::string_view piece, std::vector<std::int32_t>& ids) const {
        constexpr std::int32_t k_max_rank = std::numeric_limits<std::int32_t>::max();
        const std::size_t n = piece.size();
        std::uint16_t starts[66];
        std::int32_t ranks[66];
        for (std::size_t i = 0; i <= n; ++i) starts[i] = static_cast<std::uint16_t>(i);
        const char* data = piece.data();
        const auto rank_pair = [&](std::size_t i) noexcept -> std::int32_t {
            const std::int32_t id =
                find_vocab(std::string_view(data + starts[i], static_cast<std::size_t>(starts[i + 2u] - starts[i])));
            return id >= 0 ? id : k_max_rank;
        };
        std::size_t count = n;
        for (std::size_t i = 0; i + 1u < count; ++i) ranks[i] = rank_pair(i);
        ranks[count - 1u] = k_max_rank;
        while (count > 1u) {
            std::int32_t best_rank = k_max_rank;
            std::size_t best_i = 0;
            for (std::size_t i = 0; i + 1u < count; ++i) {
                if (ranks[i] < best_rank) {
                    best_rank = ranks[i];
                    best_i = i;
                }
            }
            if (best_rank == k_max_rank) break;
            for (std::size_t i = best_i + 1u; i < count; ++i) starts[i] = starts[i + 1u];
            for (std::size_t i = best_i + 1u; i + 1u < count; ++i) ranks[i] = ranks[i + 1u];
            --count;
            ranks[best_i] = (best_i + 1u < count) ? rank_pair(best_i) : k_max_rank;
            if (best_i > 0u) ranks[best_i - 1u] = rank_pair(best_i - 1u);
        }
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t seg_len = static_cast<std::size_t>(starts[i + 1u] - starts[i]);
            if (seg_len == 1u) {
                ids.push_back(byte_ids[static_cast<unsigned char>(data[starts[i]])]);
            } else {
                ids.push_back(find_vocab(std::string_view(data + starts[i], seg_len)));
            }
        }
    }

    void encode_rank_long(std::string_view piece, ThreadScratch& scratch,
                          std::vector<std::int32_t>& ids) const {
        const std::size_t n = piece.size();
        SEPPIA_CHECK(n <= 0x7FFFFFFFu, "rank BPE piece length exceeds 31-bit limit");
        auto& entries = scratch.rank_entries;
        auto& cold_keys = scratch.cold_keys;
        auto& hot_heap = scratch.hot_heap;
        entries.resize(n);
        cold_keys.clear();
        hot_heap.clear();
        const char* data = piece.data();
        for (std::size_t i = 0; i < n; ++i) {
            entries[i] = RankEntry{
                .start = static_cast<std::uint32_t>(i),
                .end = static_cast<std::uint32_t>(i + 1u),
                .rank = k_no_rank,
                .left_idx = static_cast<std::int32_t>(i) - 1,
                .right_idx = (i + 1u < n) ? static_cast<std::int32_t>(i + 1u) : -1,
            };
        }
        for (std::size_t i = 0; i + 1u < n; ++i) {
            const std::int32_t id = find_vocab(std::string_view(data + i, 2u));
            if (id >= 0) {
                const auto rank = static_cast<std::uint32_t>(id);
                entries[i].rank = rank;
                cold_keys.push_back((static_cast<std::uint64_t>(rank) << 32U) | static_cast<std::uint32_t>(i));
            }
        }
        std::sort(cold_keys.begin(), cold_keys.end());
        std::size_t cold_pos = 0;
        const auto heap_cmp = std::greater<std::uint64_t>{};
        while (true) {
            const bool has_cold = cold_pos < cold_keys.size();
            const bool has_hot = !hot_heap.empty();
            if (!has_cold && !has_hot) break;
            std::uint64_t key = 0;
            if (has_cold && (!has_hot || cold_keys[cold_pos] <= hot_heap.front())) {
                key = cold_keys[cold_pos++];
            } else {
                std::pop_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
                key = hot_heap.back();
                hot_heap.pop_back();
            }
            const auto key_rank = static_cast<std::uint32_t>(key >> 32U);
            const auto idx = static_cast<std::uint32_t>(key);
            RankEntry& left = entries[idx];
            if (left.rank != key_rank) continue;
            const std::int32_t ridx = left.right_idx;
            RankEntry& right = entries[static_cast<std::size_t>(ridx)];
            left.end = right.end;
            left.rank = k_no_rank;
            right.rank = k_no_rank;
            const std::int32_t next_idx = right.right_idx;
            left.right_idx = next_idx;
            if (next_idx >= 0) entries[static_cast<std::size_t>(next_idx)].left_idx = static_cast<std::int32_t>(idx);
            if (left.left_idx >= 0) {
                RankEntry& prev = entries[static_cast<std::size_t>(left.left_idx)];
                const std::int32_t pid =
                    find_vocab(std::string_view(data + prev.start, static_cast<std::size_t>(left.end - prev.start)));
                if (pid >= 0) {
                    const auto pr = static_cast<std::uint32_t>(pid);
                    prev.rank = pr;
                    hot_heap.push_back((static_cast<std::uint64_t>(pr) << 32U) |
                                       static_cast<std::uint32_t>(left.left_idx));
                    std::push_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
                } else {
                    prev.rank = k_no_rank;
                }
            }
            if (next_idx >= 0) {
                const std::uint32_t next_end = entries[static_cast<std::size_t>(next_idx)].end;
                const std::int32_t nid =
                    find_vocab(std::string_view(data + left.start, static_cast<std::size_t>(next_end - left.start)));
                if (nid >= 0) {
                    const auto nr = static_cast<std::uint32_t>(nid);
                    left.rank = nr;
                    hot_heap.push_back((static_cast<std::uint64_t>(nr) << 32U) | idx);
                    std::push_heap(hot_heap.begin(), hot_heap.end(), heap_cmp);
                }
            }
        }
        for (std::int32_t cur = 0; cur >= 0; cur = entries[static_cast<std::size_t>(cur)].right_idx) {
            const RankEntry& e = entries[static_cast<std::size_t>(cur)];
            const std::size_t seg_len = static_cast<std::size_t>(e.end - e.start);
            if (seg_len == 1u) {
                ids.push_back(byte_ids[static_cast<unsigned char>(data[e.start])]);
            } else {
                ids.push_back(find_vocab(std::string_view(data + e.start, seg_len)));
            }
        }
    }

    void encode_piece(std::string_view piece, ThreadScratch& scratch,
                      std::vector<std::int32_t>& ids) const {
        if (piece.size() == 1u) {
            ids.push_back(byte_ids[static_cast<unsigned char>(piece[0])]);
            return;
        }
        const std::int32_t found = find_vocab(piece);
        if (found >= 0) {
            if (ignore_merges || rank_bpe) {
                ids.push_back(found);
                return;
            }
            const std::uint8_t st = foldable[static_cast<std::size_t>(found)].load(std::memory_order_relaxed);
            if (st == 1u) {
                ids.push_back(found);
                return;
            }
            if (st == 0u) {
                const std::size_t start_size = ids.size();
                run_merge_bpe(piece, scratch, ids);
                const std::size_t emitted = ids.size() - start_size;
                const bool is_foldable = (emitted == 1u && ids[start_size] == found);
                foldable[static_cast<std::size_t>(found)].store(is_foldable ? 1u : 2u,
                                                                std::memory_order_relaxed);
                if (!is_foldable && piece.size() <= 15u && emitted >= 1u && emitted <= 4u) {
                    scratch.word_cache.insert(piece, ids.data() + start_size, emitted);
                }
                return;
            }
        }
        if (piece.size() <= 15u && scratch.word_cache.lookup(piece, ids)) return;
        const std::size_t start_size = ids.size();
        if (rank_bpe) {
            if (piece.size() <= 64u) {
                encode_rank_short(piece, ids);
            } else {
                encode_rank_long(piece, scratch, ids);
            }
        } else {
            run_merge_bpe(piece, scratch, ids);
        }
        const std::size_t emitted = ids.size() - start_size;
        if (piece.size() <= 15u && emitted >= 1u && emitted <= 4u) {
            scratch.word_cache.insert(piece, ids.data() + start_size, emitted);
        }
    }

    void encode_ordinary_with_scratch(std::string_view text, ThreadScratch& scratch,
                                      std::vector<std::int32_t>& ids) const {
        if (text.empty()) return;
        scratch.word_cache.ensure_epoch(epoch);
        const bool ascii = is_all_ascii(text);
        if (split_rule == SplitRule::tekken_v15 && !ascii && !uni::is_valid_utf8(text)) {
            std::size_t off = 0;
            while (off < text.size()) {
                std::size_t valid_end = off;
                while (valid_end < text.size()) {
                    utf8proc_int32_t cp = 0;
                    const utf8proc_ssize_t len = utf8proc_iterate(
                        reinterpret_cast<const utf8proc_uint8_t*>(text.data() + valid_end),
                        static_cast<utf8proc_ssize_t>(text.size() - valid_end), &cp);
                    if (len <= 0) break;
                    valid_end += static_cast<std::size_t>(len);
                }
                if (valid_end > off) {
                    encode_ordinary_with_scratch(text.substr(off, valid_end - off), scratch, ids);
                    off = valid_end;
                } else {
                    ids.push_back(byte_ids[static_cast<unsigned char>(text[off])]);
                    ++off;
                }
            }
            return;
        }
        if (nfc_normalize && !ascii) {
            scratch.nfc_buf = uni::normalize_nfc(text);
            text = scratch.nfc_buf;
        }
        struct EmitCtx {
            const Impl* self;
            ThreadScratch* scratch;
            std::vector<std::int32_t>* out;
        };
        EmitCtx ctx{this, &scratch, &ids};
        scan_pieces(
            text, split_rule,
            [](void* raw, std::span<const std::string_view> pieces) {
                auto* c = static_cast<EmitCtx*>(raw);
                for (const std::string_view piece : pieces) {
                    c->self->encode_piece(piece, *c->scratch, *c->out);
                }
            },
            &ctx);
    }

    void encode_ordinary(std::string_view text, std::vector<std::int32_t>& ids) const {
        encode_ordinary_with_scratch(text, tl_scratch, ids);
    }

    struct SegmentSpan {
        std::size_t ord_begin = 0;
        std::size_t ord_end = 0;
        std::int32_t added_id = -1;
        std::size_t added_end = 0;
        bool has_added = false;
    };

    struct ChunkSpan {
        std::uint32_t worker_slot = 0;
        std::size_t offset = 0;
        std::size_t count = 0;
    };

    struct alignas(64) WorkerSlab {
        std::vector<std::int32_t> ids;
    };

    struct ParallelJob {
        std::shared_ptr<const Impl> impl;
        std::string_view text;
        std::span<const WorkChunk> chunks;
        std::vector<WorkerSlab> worker_bufs;
        std::vector<ChunkSpan> spans;
        alignas(64) std::atomic<std::size_t> next_chunk{0};
        alignas(64) std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::mutex done_mu;
        std::condition_variable done_cv;
        std::size_t active_workers = 0;

        void init(std::shared_ptr<const Impl> owner, std::string_view src,
                  std::span<const WorkChunk> work_chunks, int max_threads) {
            impl = std::move(owner);
            text = src;
            chunks = work_chunks;
            worker_bufs.resize(static_cast<std::size_t>(max_threads));
            spans.resize(work_chunks.size());
        }
    };

    static int default_pool_threads() noexcept {
        if (const auto forced = env::integer("SEPPIA_TOKENIZER_THREADS")) {
            return std::clamp(*forced, 1, 16);
        }
        const os::CpuTopology topo = os::probe_cpu_topology();
        int effective = topo.usable_physical_cores > 0 ? topo.usable_physical_cores : topo.logical_cpus;
        if (topo.cgroup_cpu_quota > 0) effective = std::min(effective, topo.cgroup_cpu_quota);
        return std::clamp(std::max(1, effective / 2), 1, 16);
    }

    static void run_job_chunk(ParallelJob& job, std::size_t chunk_idx, std::uint32_t worker_slot,
                              ThreadScratch& scratch) noexcept {
        try {
            const WorkChunk& c = job.chunks[chunk_idx];
            auto& buf = job.worker_bufs[worker_slot].ids;
            if (buf.empty()) {
                const std::size_t est_chunks =
                    std::max<std::size_t>(1u, job.chunks.size() / job.worker_bufs.size() + 1u);
                buf.reserve(est_chunks * (k_stable_chunk_bytes / 3u) + 64u);
            }
            const std::size_t start = buf.size();
            job.impl->encode_ordinary_with_scratch(
                job.text.substr(c.byte_begin, c.byte_end - c.byte_begin), scratch, buf);
            job.spans[chunk_idx] = ChunkSpan{
                worker_slot,
                start,
                buf.size() - start,
            };
        } catch (...) {
            {
                std::lock_guard lk(job.err_mu);
                if (!job.first_err) job.first_err = std::current_exception();
            }
            job.failed.store(true, std::memory_order_release);
        }
    }

    class EncodePool {
      public:
        EncodePool() noexcept : max_threads_(default_pool_threads()) {}

        ~EncodePool() noexcept {
            {
                std::lock_guard lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            for (std::thread& t : workers_) {
                if (t.joinable()) t.join();
            }
        }

        int max_threads() const noexcept { return max_threads_; }

        void dispatch(ParallelJob& job) {
            {
                std::lock_guard lk(mu_);
                ensure_started_locked();
                queue_.push_back(&job);
            }
            cv_.notify_all();

            while (!job.failed.load(std::memory_order_acquire)) {
                const std::size_t idx = job.next_chunk.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= job.chunks.size()) break;
                run_job_chunk(job, idx, 0u, tl_scratch);
            }

            {
                std::lock_guard lk(mu_);
                const auto it = std::find(queue_.begin(), queue_.end(), &job);
                if (it != queue_.end()) queue_.erase(it);
            }

            {
                std::unique_lock lk(job.done_mu);
                job.done_cv.wait(lk, [&] { return job.active_workers == 0u; });
            }

            if (job.failed.load(std::memory_order_acquire)) {
                std::exception_ptr err;
                {
                    std::lock_guard lk(job.err_mu);
                    err = job.first_err;
                }
                if (err) std::rethrow_exception(err);
            }
        }

      private:
        void ensure_started_locked() {
            if (started_ || max_threads_ <= 1) return;
            started_ = true;
            const std::size_t bg_count = static_cast<std::size_t>(max_threads_ - 1);
            workers_.reserve(bg_count);
            for (std::size_t i = 0; i < bg_count; ++i) {
                const auto slot = static_cast<std::uint32_t>(i + 1u);
                workers_.emplace_back([this, slot] { worker_loop(slot); });
            }
        }

        void worker_loop(std::uint32_t worker_slot) noexcept {
            ThreadScratch scratch;
            while (true) {
                ParallelJob* job = nullptr;
                std::size_t first_idx = 0;
                {
                    std::unique_lock lk(mu_);
                    while (true) {
                        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                        if (stop_ && queue_.empty()) return;
                        ParallelJob* cand = queue_.front();
                        if (cand->failed.load(std::memory_order_acquire)) {
                            queue_.pop_front();
                            continue;
                        }
                        const std::size_t idx =
                            cand->next_chunk.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= cand->chunks.size()) {
                            queue_.pop_front();
                            continue;
                        }
                        if (idx + 1u >= cand->chunks.size()) queue_.pop_front();
                        {
                            std::lock_guard jlk(cand->done_mu);
                            ++cand->active_workers;
                        }
                        job = cand;
                        first_idx = idx;
                        break;
                    }
                }

                run_job_chunk(*job, first_idx, worker_slot, scratch);
                while (!job->failed.load(std::memory_order_acquire)) {
                    const std::size_t idx = job->next_chunk.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= job->chunks.size()) break;
                    run_job_chunk(*job, idx, worker_slot, scratch);
                }

                {
                    std::lock_guard jlk(job->done_mu);
                    if (--job->active_workers == 0u) job->done_cv.notify_one();
                }
            }
        }

        int max_threads_ = 1;
        bool started_ = false;
        bool stop_ = false;
        std::mutex mu_;
        std::condition_variable cv_;
        std::deque<ParallelJob*> queue_;
        std::vector<std::thread> workers_;
    };

    static EncodePool& encode_pool() {
        static EncodePool pool;
        return pool;
    }

    static void append_span(const ParallelJob& job, std::size_t chunk_idx,
                            std::vector<std::int32_t>& ids) {
        const ChunkSpan sp = job.spans[chunk_idx];
        if (sp.count == 0u) return;
        const std::int32_t* src = job.worker_bufs[sp.worker_slot].ids.data() + sp.offset;
        ids.insert(ids.end(), src, src + sp.count);
    }

    static void encode_ordinary_dispatch(const std::shared_ptr<const Impl>& self,
                                         std::string_view text, std::vector<std::int32_t>& ids) {
        if (text.empty()) return;
        EncodePool& pool = encode_pool();
        if (text.size() >= k_parallel_min_bytes && pool.max_threads() > 1) {
            std::vector<WorkChunk> chunks;
            chunks.reserve(text.size() / k_stable_chunk_bytes + 2u);
            split_ordinary_chunks(text, 0u, 0u, self->split_rule, chunks);
            if (chunks.size() > 1u) {
                ParallelJob job;
                job.init(self, text, chunks, pool.max_threads());
                pool.dispatch(job);
                std::size_t total = 0;
                for (const ChunkSpan& sp : job.spans) total += sp.count;
                ids.reserve(ids.size() + total);
                for (std::size_t i = 0; i < chunks.size(); ++i) append_span(job, i, ids);
                return;
            }
        }
        self->encode_ordinary(text, ids);
    }
};

namespace {

void append_unique_eos(std::vector<std::int32_t>& dst, std::int32_t id,
                       std::size_t vocab_count) {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab_count) return;
    if (std::find(dst.begin(), dst.end(), id) == dst.end()) dst.push_back(id);
}

void parse_json_token_id_list(const Json& j, std::string_view key, std::vector<std::int32_t>& dst,
                              std::size_t vocab_count) {
    if (!j.is_object()) return;
    const auto it = j.find(std::string(key));
    if (it == j.end()) return;
    if (it->is_number_integer()) {
        const auto v = it->get<std::int64_t>();
        if (v >= 0 && static_cast<std::uint64_t>(v) < vocab_count) {
            append_unique_eos(dst, static_cast<std::int32_t>(v), vocab_count);
        }
    } else if (it->is_array()) {
        for (const Json& elem : *it) {
            if (!elem.is_number_integer()) continue;
            const auto v = elem.get<std::int64_t>();
            if (v >= 0 && static_cast<std::uint64_t>(v) < vocab_count) {
                append_unique_eos(dst, static_cast<std::int32_t>(v), vocab_count);
            }
        }
    }
}

std::optional<std::int32_t> parse_json_single_id(const Json& j, std::string_view key,
                                                 std::size_t vocab_count) {
    if (!j.is_object()) return std::nullopt;
    const auto it = j.find(std::string(key));
    if (it == j.end() || !it->is_number_integer()) return std::nullopt;
    const auto v = it->get<std::int64_t>();
    if (v < 0 || static_cast<std::uint64_t>(v) >= vocab_count) return std::nullopt;
    return static_cast<std::int32_t>(v);
}

std::optional<std::string> parse_json_token_str(const Json& j, std::string_view key) {
    if (!j.is_object()) return std::nullopt;
    const auto it = j.find(std::string(key));
    if (it == j.end()) return std::nullopt;
    if (it->is_string()) return it->get<std::string>();
    if (it->is_object()) {
        const auto cit = it->find("content");
        if (cit != it->end() && cit->is_string()) return cit->get<std::string>();
    }
    return std::nullopt;
}

std::int32_t parse_checked_json_token_id(const Json& val, std::string_view context) {
    if (!val.is_number_integer()) {
        throw std::invalid_argument(std::string(context) + ": token id must be an integer");
    }
    const auto raw = val.get<std::int64_t>();
    if (raw < 0 || raw >= static_cast<std::int64_t>(k_max_vocab_id)) {
        throw std::invalid_argument(std::string(context) + ": token id out of range [0, " +
                                    std::to_string(k_max_vocab_id - 1) + "]");
    }
    return static_cast<std::int32_t>(raw);
}

}  // namespace

Tokenizer::Tokenizer(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

#ifndef SEPPIA_TEXT_NO_LOADER
Tokenizer Tokenizer::load(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    auto try_load_sidecar = [&]() -> std::optional<Tokenizer> {
        if (const auto tok_json = weights::checkpoint::read_optional_meta_text(resolved, "tokenizer.json")) {
            return from_json(*tok_json);
        }
        if (const auto vocab_json = weights::checkpoint::read_optional_meta_text(resolved, "vocab.json")) {
            if (const auto merges_txt = weights::checkpoint::read_optional_meta_text(resolved, "merges.txt")) {
                const std::string cfg =
                    weights::checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json").value_or("");
                return from_vocab_merges(*vocab_json, *merges_txt, cfg);
            }
        }
        if (const auto tekken = weights::checkpoint::read_optional_meta_text(resolved, "tekken.json")) {
            return from_tekken(*tekken);
        }
        if (const auto tiktoken = weights::checkpoint::read_optional_meta_text(resolved, "tiktoken.model")) {
            const std::string cfg =
                weights::checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json").value_or("");
            return from_tiktoken(*tiktoken, cfg);
        }
        return std::nullopt;
    };

    std::optional<Tokenizer> loaded;
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        if (pg->gguf->kv_string_array("tokenizer.ggml.tokens") != nullptr) {
            return from_gguf(**pg);
        }
        loaded = try_load_sidecar();
        if (!loaded.has_value()) {
            return from_gguf(**pg);
        }
    } else {
        loaded = try_load_sidecar();
    }
    Tokenizer tok = loaded.has_value()
                        ? std::move(*loaded)
                        : from_json(os::read_text((std::filesystem::is_directory(resolved)
                                                       ? resolved
                                                       : resolved.parent_path()) /
                                                  "tokenizer.json"));
    auto* mut = const_cast<Impl*>(tok.impl_.get());
    if (mut == nullptr) return tok;

    auto resolve_token_str_id = [&](std::string_view token_str) -> std::optional<std::int32_t> {
        if (token_str.empty()) return std::nullopt;
        if (const std::int32_t idx = mut->added_buckets.lookup_added_index(token_str); idx >= 0) {
            return mut->added_tokens[static_cast<std::size_t>(idx)].id;
        }
        for (std::size_t id = 0; id < mut->vocab_count; ++id) {
            if (mut->token_view(static_cast<std::int32_t>(id)) == token_str) {
                return static_cast<std::int32_t>(id);
            }
        }
        return std::nullopt;
    };

    auto apply_meta_ids = [&](std::string_view filename) {
        const auto text = weights::checkpoint::read_optional_meta_text(resolved, filename);
        if (!text.has_value()) return;
        try {
            const Json root = parse::json_checked<Json>(*text);
            const Json& text_obj = (root.is_object() && root.contains("text_config") &&
                                    root["text_config"].is_object())
                                       ? root["text_config"]
                                       : root;
            if (!mut->bos_id.has_value()) {
                mut->bos_id = parse_json_single_id(root, "bos_token_id", mut->vocab_count);
                if (!mut->bos_id.has_value()) {
                    mut->bos_id = parse_json_single_id(text_obj, "bos_token_id", mut->vocab_count);
                }
                if (!mut->bos_id.has_value()) {
                    auto bos_s = parse_json_token_str(root, "bos_token");
                    if (!bos_s.has_value()) {
                        bos_s = parse_json_token_str(text_obj, "bos_token");
                    }
                    if (bos_s.has_value()) {
                        mut->bos_id = resolve_token_str_id(*bos_s);
                    }
                }
            }
            parse_json_token_id_list(root, "eos_token_id", mut->eos_ids, mut->vocab_count);
            parse_json_token_id_list(text_obj, "eos_token_id", mut->eos_ids, mut->vocab_count);
            for (const Json* obj : {&root, &text_obj}) {
                if (const auto eos_s = parse_json_token_str(*obj, "eos_token")) {
                    if (const auto id = resolve_token_str_id(*eos_s)) {
                        append_unique_eos(mut->eos_ids, *id, mut->vocab_count);
                    }
                }
            }
        } catch (const std::exception&) {
        }
    };
    apply_meta_ids("generation_config.json");
    apply_meta_ids("config.json");
    apply_meta_ids("tokenizer_config.json");
    if (!mut->eos_id.has_value() && !mut->eos_ids.empty()) {
        mut->eos_id = mut->eos_ids.front();
    } else if (mut->eos_id.has_value()) {
        append_unique_eos(mut->eos_ids, *mut->eos_id, mut->vocab_count);
    }
    return tok;
}
#endif

Tokenizer Tokenizer::from_tekken(std::string_view tekken_json) {
    const Json root = parse::json_checked<Json>(tekken_json);
    if (!root.is_object() || !root.contains("config") || !root["config"].is_object() ||
        !root.contains("vocab") || !root["vocab"].is_array()) {
        throw std::invalid_argument("tekken.json: missing config or vocab");
    }
    const Json& cfg = root["config"];
    const std::int32_t num_special = cfg.value("default_num_special_tokens", 1000);
    if (num_special < 0 || num_special > k_max_vocab_id) {
        throw std::invalid_argument("tekken.json: invalid default_num_special_tokens");
    }
    const Json& vocab = root["vocab"];
    if (vocab.empty()) throw std::invalid_argument("tekken.json: empty vocab");

    std::int32_t max_id = num_special - 1;
    if (cfg.contains("num_vocab_tokens") && cfg["num_vocab_tokens"].is_number_integer()) {
        const auto nvt = cfg["num_vocab_tokens"].get<std::int64_t>();
        if (nvt <= 0 || nvt > k_max_vocab_id) {
            throw std::invalid_argument("tekken.json: invalid num_vocab_tokens");
        }
        max_id = std::max(max_id, static_cast<std::int32_t>(nvt - 1));
    }

    std::vector<std::pair<std::int32_t, std::string>> vocab_entries;
    vocab_entries.reserve(vocab.size());
    for (const Json& item : vocab) {
        if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
            !item.contains("token_bytes") || !item["token_bytes"].is_string()) {
            throw std::invalid_argument("tekken.json: malformed vocab entry");
        }
        const auto rank = item["rank"].get<std::int64_t>();
        if (rank < 0 || rank > k_max_vocab_id - num_special) {
            throw std::invalid_argument("tekken.json: invalid vocab rank");
        }
        const auto id = static_cast<std::int32_t>(rank + num_special);
        std::string bytes = decode_base64_bytes(item["token_bytes"].get_ref<const std::string&>());
        max_id = std::max(max_id, id);
        vocab_entries.emplace_back(id, std::move(bytes));
    }

    std::vector<AddedToken> parsed_specials;
    if (root.contains("special_tokens")) {
        if (!root["special_tokens"].is_array()) {
            throw std::invalid_argument("tekken.json: special_tokens must be an array");
        }
        for (const Json& item : root["special_tokens"]) {
            if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
                !item.contains("token_str") || !item["token_str"].is_string()) {
                throw std::invalid_argument("tekken.json: malformed special_tokens entry");
            }
            const auto rank = item["rank"].get<std::int64_t>();
            if (rank < 0 || rank >= num_special) {
                throw std::invalid_argument("tekken.json: special token rank out of range");
            }
            AddedToken t;
            t.id = static_cast<std::int32_t>(rank);
            t.content = item["token_str"].get<std::string>();
            t.special = item.value("is_control", true);
            if (t.content.empty()) continue;
            parsed_specials.push_back(std::move(t));
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    auto impl = std::make_shared<Impl>();
    impl->rank_bpe = true;
    impl->split_rule = SplitRule::tekken_v15;
    impl->pre_tokenizer = "tekken";
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    for (std::int32_t id = 0; id < num_special && static_cast<std::size_t>(id) < size; ++id) {
        impl->special[static_cast<std::size_t>(id)] = true;
    }

    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    std::array<bool, 256> seen_byte{};

    for (auto& [id, bytes] : vocab_entries) {
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate vocab rank");
        present[idx] = true;
        in_vocab[idx] = true;
        if (bytes.size() == 1u) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            impl->byte_ids[b] = id;
            seen_byte[b] = true;
        }
        raw_tokens[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tekken.json: byte token missing");
        }
    }

    for (AddedToken& t : parsed_specials) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate special token rank");
        present[idx] = true;
        raw_tokens[idx] = t.content;
        impl->special[idx] = t.special;
        impl->added[idx] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, true, "tekken.json: duplicate vocab bytes");
    impl->added_buckets.build(impl->added_tokens);

    if (const std::int32_t idx = impl->added_buckets.lookup_added_index("<s>"); idx >= 0) {
        impl->bos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
    }
    if (const std::int32_t idx = impl->added_buckets.lookup_added_index("</s>"); idx >= 0) {
        impl->eos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
        impl->eos_ids.push_back(*impl->eos_id);
    }
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_tiktoken(std::string_view tiktoken_model,
                                   std::string_view tokenizer_config_json) {
    auto impl = std::make_shared<Impl>();
    impl->rank_bpe = true;
    impl->split_rule = SplitRule::cl100k_digit1;

    std::vector<std::pair<std::int32_t, std::string>> base_entries;
    base_entries.reserve(std::min<std::size_t>(tiktoken_model.size() / 6u + 1u, 262144u));
    std::int32_t max_id = -1;
    for (std::size_t pos = 0; pos < tiktoken_model.size();) {
        std::size_t end = tiktoken_model.find('\n', pos);
        if (end == std::string_view::npos) end = tiktoken_model.size();
        std::string_view line = tiktoken_model.substr(pos, end - pos);
        pos = (end < tiktoken_model.size()) ? end + 1 : end;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const std::size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) {
            throw std::invalid_argument("tiktoken.model: malformed line");
        }
        const std::int32_t rank = parse_nonneg_id(line.substr(sp + 1), "tiktoken.model: invalid rank");
        base_entries.emplace_back(rank, decode_base64_bytes(line.substr(0, sp)));
        max_id = std::max(max_id, rank);
    }
    if (base_entries.empty()) throw std::invalid_argument("tiktoken.model: empty vocabulary");

    Json cfg;
    std::vector<AddedToken> parsed_added;
    if (!tokenizer_config_json.empty()) {
        cfg = parse::json_checked<Json>(tokenizer_config_json);
        if (cfg.is_object()) {
            if (cfg.contains("pretokenize_regex") && cfg["pretokenize_regex"].is_string()) {
                const std::string& regex = cfg["pretokenize_regex"].get_ref<const std::string&>();
                if (regex == k_o200k_split_pattern) {
                    impl->split_rule = SplitRule::gpt4_o200k;
                } else if (regex == k_contraction_split_pattern) {
                    impl->split_rule = SplitRule::cl100k_digit1;
                }
            }
            if (cfg.contains("added_tokens_decoder") && cfg["added_tokens_decoder"].is_object()) {
                for (const auto& item : cfg["added_tokens_decoder"].items()) {
                    const Json& a = item.value();
                    AddedToken t;
                    t.id = parse_nonneg_id(item.key(), "tokenizer_config.json: invalid added token id");
                    t.content = a.at("content").get<std::string>();
                    t.special = a.contains("special") && a["special"].is_boolean() &&
                                a["special"].get<bool>();
                    if (t.content.empty()) continue;
                    max_id = std::max(max_id, t.id);
                    parsed_added.push_back(std::move(t));
                }
            }
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    std::array<bool, 256> seen_byte{};

    for (auto& [rank, bytes] : base_entries) {
        if (bytes.empty()) throw std::invalid_argument("tiktoken.model: empty vocab token");
        const auto idx = static_cast<std::size_t>(rank);
        if (present[idx]) throw std::invalid_argument("tiktoken.model: duplicate rank");
        present[idx] = true;
        in_vocab[idx] = true;
        if (bytes.size() == 1u) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            impl->byte_ids[b] = rank;
            seen_byte[b] = true;
        }
        raw_tokens[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tiktoken.model: byte token missing");
        }
    }

    for (AddedToken& t : parsed_added) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) {
            if (raw_tokens[idx] != t.content) {
                throw std::invalid_argument("tokenizer_config.json: added token overlaps vocabulary");
            }
            in_vocab[idx] = false;
        }
        present[idx] = true;
        raw_tokens[idx] = t.content;
        impl->special[idx] = t.special;
        impl->added[idx] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, true, "tiktoken.model: duplicate token bytes");
    impl->added_buckets.build(impl->added_tokens);

    if (cfg.is_object()) {
        if (const std::string bos = extract_config_token(cfg, "bos_token"); !bos.empty()) {
            const std::int32_t idx = impl->added_buckets.lookup_added_index(bos);
            if (idx >= 0) impl->bos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
        }
        if (const std::string eos = extract_config_token(cfg, "eos_token"); !eos.empty()) {
            const std::int32_t idx = impl->added_buckets.lookup_added_index(eos);
            if (idx >= 0) {
                impl->eos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
                append_unique_eos(impl->eos_ids, *impl->eos_id, size);
            }
        }
    }
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_json(
    std::string_view tokenizer_json,
    std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
    const Json root = parse::json_checked<Json>(tokenizer_json);
    const Json& model = root.at("model");
    const PipelineSpec spec = validate_pipeline(root, model);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    auto impl = std::make_shared<Impl>();
    impl->split_rule = spec.split_rule;
    impl->nfc_normalize = spec.nfc_normalize;
    impl->ignore_merges = spec.ignore_merges;
    const Json& vocab = model.at("vocab");
    if (!vocab.is_object()) {
        throw std::invalid_argument("tokenizer.json: model.vocab must be an object");
    }
    const Json& added_arr = root.at("added_tokens");
    if (!added_arr.is_array()) {
        throw std::invalid_argument("tokenizer.json: added_tokens must be an array");
    }
    StringIdMap by_symbol;
    by_symbol.reserve(vocab.size());
    std::int32_t max_id = -1;
    for (const auto& item : vocab.items()) {
        const std::int32_t id =
            parse_checked_json_token_id(item.value(), "tokenizer.json: vocab");
        if (!by_symbol.emplace(item.key(), id).second) {
            throw std::invalid_argument("tokenizer.json: duplicate token");
        }
        max_id = std::max(max_id, id);
    }
    for (const Json& a : added_arr) {
        const std::int32_t id =
            parse_checked_json_token_id(a.at("id"), "tokenizer.json: added_tokens");
        max_id = std::max(max_id, id);
    }
    for (const auto& [tok, id] : extra_added) {
        if (tok.empty() || id < 0 || id >= k_max_vocab_id) {
            throw std::invalid_argument("tokenizer.json: invalid extra added token");
        }
        max_id = std::max(max_id, id);
    }
    const auto size = static_cast<std::size_t>(max_id + 1);
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    for (const auto& [symbol, id] : by_symbol) {
        if (symbol.empty()) throw std::invalid_argument("tokenizer.json: empty vocabulary token");
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("tokenizer.json: duplicate vocabulary id");
        present[idx] = true;
        in_vocab[idx] = true;
        raw_tokens[idx] = byte_level_to_bytes(symbol, byte_decoder);
    }

    auto register_added = [&](AddedToken t, bool allow_existing_added) {
        const auto index = static_cast<std::size_t>(t.id);
        if (allow_existing_added && impl->added[index]) return;
        if (present[index]) {
            if (raw_tokens[index] != t.content) {
                throw std::invalid_argument("tokenizer.json: added token overlaps the vocabulary");
            }
            in_vocab[index] = false;
        }
        present[index] = true;
        raw_tokens[index] = t.content;
        impl->special[index] = t.special;
        impl->added[index] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    };

    for (const Json& a : added_arr) {
        AddedToken t;
        t.id = parse_checked_json_token_id(a.at("id"), "tokenizer.json: added_tokens");
        t.content = a.at("content").get<std::string>();
        t.special = a.at("special").get<bool>();
        if (t.content.empty() || a.value("single_word", false) || a.value("lstrip", false) ||
            a.value("rstrip", false) || a.value("normalized", false)) {
            throw std::invalid_argument("tokenizer.json: unsupported added token " + t.content);
        }
        register_added(std::move(t), false);
    }
    for (const auto& [tok, id] : extra_added) {
        register_added(AddedToken{id, std::string(tok), true}, true);
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, false, "");
    impl->added_buckets.build(impl->added_tokens);

    const Json& merges = model.at("merges");
    std::vector<RawMerge> raw_merges;
    raw_merges.reserve(merges.size());
    std::string merged;
    for (const Json& item : merges) {
        std::string_view left;
        std::string_view right;
        if (item.is_array() && item.size() == 2u) {
            left = item[0].get_ref<const std::string&>();
            right = item[1].get_ref<const std::string&>();
        } else {
            const std::string_view pair = item.get_ref<const std::string&>();
            const std::size_t space = pair.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("tokenizer.json: malformed merge");
            left = pair.substr(0, space);
            right = pair.substr(space + 1);
        }
        append_raw_merge(raw_merges, by_symbol, left, right, merged, "tokenizer.json: ");
    }
    populate_byte_ids(impl->byte_ids, by_symbol, b2c, "tokenizer.json: ");
    impl->bpe.build(raw_merges, impl->byte_ids, impl->vocab_count, "tokenizer.json: ");
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_vocab_merges(
    std::string_view vocab_json, std::string_view merges_txt,
    std::string_view tokenizer_config_json,
    std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
    const Json vocab = parse::json_checked<Json>(vocab_json);
    if (!vocab.is_object() || vocab.empty()) {
        throw std::invalid_argument("vocab.json: expected non-empty object");
    }
    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    auto impl = std::make_shared<Impl>();
    impl->split_rule = SplitRule::cl100k_digit1;
    impl->nfc_normalize = true;

    StringIdMap by_symbol;
    by_symbol.reserve(vocab.size());
    std::int32_t max_id = -1;
    for (const auto& item : vocab.items()) {
        const std::int32_t id = parse_checked_json_token_id(item.value(), "vocab.json");
        if (!by_symbol.emplace(item.key(), id).second) {
            throw std::invalid_argument("vocab.json: duplicate token");
        }
        max_id = std::max(max_id, id);
    }

    std::vector<AddedToken> parsed_added;
    if (!tokenizer_config_json.empty()) {
        const Json cfg = parse::json_checked<Json>(tokenizer_config_json);
        if (cfg.is_object() && cfg.contains("added_tokens_decoder") && cfg["added_tokens_decoder"].is_object()) {
            for (const auto& [id_str, entry] : cfg["added_tokens_decoder"].items()) {
                if (!entry.is_object() || !entry.contains("content") || !entry["content"].is_string()) continue;
                std::int64_t parsed_id = -1;
                try {
                    std::size_t pos = 0;
                    parsed_id = std::stoll(id_str, &pos);
                    if (pos != id_str.size()) continue;
                } catch (const std::exception&) {
                    continue;
                }
                if (parsed_id < 0 || parsed_id >= k_max_vocab_id) {
                    throw std::invalid_argument("tokenizer_config.json: added_tokens_decoder id out of range");
                }
                const std::string content = entry["content"].get<std::string>();
                if (content.empty()) continue;
                const bool special = entry.value("special", false);
                const auto id = static_cast<std::int32_t>(parsed_id);
                max_id = std::max(max_id, id);
                parsed_added.push_back(AddedToken{id, content, special});
            }
        }
    }
    for (const auto& [tok, id] : extra_added) {
        if (tok.empty() || id < 0 || id >= k_max_vocab_id) {
            throw std::invalid_argument("vocab.json: invalid extra added token");
        }
        max_id = std::max(max_id, id);
        parsed_added.push_back(AddedToken{id, std::string(tok), true});
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    for (const auto& [symbol, id] : by_symbol) {
        if (symbol.empty()) throw std::invalid_argument("vocab.json: empty vocabulary token");
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("vocab.json: duplicate vocabulary id");
        present[idx] = true;
        in_vocab[idx] = true;
        raw_tokens[idx] = byte_level_to_bytes(symbol, byte_decoder);
    }
    for (AddedToken& t : parsed_added) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (impl->added[idx]) continue;
        if (present[idx] && raw_tokens[idx] != t.content) {
            throw std::invalid_argument("vocab.json: added token overlaps vocabulary");
        }
        in_vocab[idx] = false;
        present[idx] = true;
        raw_tokens[idx] = t.content;
        impl->special[idx] = t.special;
        impl->added[idx] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, false, "");
    impl->added_buckets.build(impl->added_tokens);

    std::vector<RawMerge> raw_merges;
    std::string merged;
    std::size_t pos = 0;
    while (pos < merges_txt.size()) {
        std::size_t nl = merges_txt.find('\n', pos);
        if (nl == std::string_view::npos) nl = merges_txt.size();
        std::string_view line = merges_txt.substr(pos, nl - pos);
        pos = nl + (nl < merges_txt.size() ? 1u : 0u);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
        if (line.empty() || line.starts_with('#')) continue;
        const std::size_t space = line.find(' ');
        if (space == std::string_view::npos) {
            throw std::invalid_argument("merges.txt: malformed merge line");
        }
        append_raw_merge(raw_merges, by_symbol, line.substr(0, space), line.substr(space + 1), merged,
                         "merges.txt: ");
    }
    populate_byte_ids(impl->byte_ids, by_symbol, b2c, "vocab.json: ");
    impl->bpe.build(raw_merges, impl->byte_ids, impl->vocab_count, "merges.txt: ");
    return Tokenizer(std::move(impl));
}

#ifndef SEPPIA_TEXT_NO_GGUF
Tokenizer Tokenizer::from_gguf(const weights::gguf::File& file) {
    if (const auto model_kind = file.kv_string("tokenizer.ggml.model")) {
        const std::string low = parse::ascii_lower(*model_kind);
        if (low != "gpt2" && low != "bpe") {
            throw std::invalid_argument(
                "gguf: unsupported tokenizer.ggml.model '" + std::string(*model_kind) +
                "' (SentencePiece/non-BPE GGUF tokenizers are not supported; expected 'gpt2')");
        }
    }
    const auto* tokens = file.kv_string_array("tokenizer.ggml.tokens");
    if (tokens == nullptr || tokens->empty()) {
        throw std::invalid_argument("gguf: missing tokenizer.ggml.tokens");
    }
    const std::size_t vocab_size = tokens->size();
    if (vocab_size > static_cast<std::size_t>(k_max_vocab_id)) {
        throw std::invalid_argument("gguf: tokenizer.ggml.tokens exceeds maximum vocab size");
    }
    const std::vector<std::int32_t> token_types = read_gguf_token_types(file, vocab_size);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    auto impl = std::make_shared<Impl>();
    impl->special.assign(vocab_size, false);
    impl->added.assign(vocab_size, false);
    impl->bos_id = read_gguf_token_id(file, "tokenizer.ggml.bos_token_id", vocab_size);
    impl->eos_id = read_gguf_token_id(file, "tokenizer.ggml.eos_token_id", vocab_size);
    if (impl->eos_id.has_value()) {
        append_unique_eos(impl->eos_ids, *impl->eos_id, vocab_size);
    }
    if (const auto eot = read_gguf_token_id(file, "tokenizer.ggml.eot_token_id", vocab_size)) {
        append_unique_eos(impl->eos_ids, *eot, vocab_size);
        if (!impl->eos_id.has_value()) impl->eos_id = *eot;
    }
    if (const auto pre = file.kv_string("tokenizer.ggml.pre")) {
        impl->pre_tokenizer = std::string(*pre);
        if (pre->starts_with("qwen")) {
            impl->split_rule = SplitRule::cl100k_digit1;
        } else if (*pre == "joyai-llm") {
            impl->split_rule = SplitRule::cjk_numeric_v1;
        } else if (*pre == "tekken" || pre->starts_with("tekken-")) {
            impl->split_rule = SplitRule::tekken_v15;
        }
    }

    StringIdMap by_symbol;
    by_symbol.reserve(vocab_size);
    std::vector<std::string> raw_tokens(vocab_size);
    std::vector<bool> in_vocab(vocab_size, false);

    std::string decoded_bytes;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const std::string& symbol = (*tokens)[i];
        const auto id = static_cast<std::int32_t>(i);
        const std::int32_t ttype = token_types.empty() ? 0 : token_types[i];
        bool is_added_token = false;
        bool is_special_token = false;
        if (ttype == k_gguf_token_control || ttype == k_gguf_token_unused) {
            is_added_token = true;
            is_special_token = true;
        } else if (ttype == k_gguf_token_user_defined) {
            is_added_token = true;
            is_special_token = false;
        } else if (token_types.empty()) {
            const bool looks_special =
                (symbol.size() >= 5u && symbol.starts_with("<|") && symbol.ends_with("|>")) ||
                symbol == "<s>" || symbol == "</s>" || symbol == "[INST]" || symbol == "[/INST]" ||
                (symbol.size() >= 8u && symbol.starts_with("<\xef\xbd\x9c") &&
                 symbol.ends_with("\xef\xbd\x9c>"));
            if (looks_special || !try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                is_added_token = true;
                is_special_token = true;
            }
        }

        if (is_added_token) {
            if (symbol.empty()) throw std::invalid_argument("gguf: empty added token");
            raw_tokens[i] = symbol;
            impl->special[i] = is_special_token;
            impl->added[i] = true;
            impl->max_added_bytes = std::max(impl->max_added_bytes, symbol.size());
            impl->added_tokens.push_back(AddedToken{id, symbol, is_special_token});
        } else {
            if (!try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                throw std::invalid_argument("gguf: vocabulary token outside the byte-level alphabet");
            }
            by_symbol.emplace(symbol, id);
            in_vocab[i] = true;
            raw_tokens[i] = std::move(decoded_bytes);
            decoded_bytes.clear();
        }
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, false, "");
    impl->added_buckets.build(impl->added_tokens);

    std::vector<RawMerge> raw_merges;
    if (const auto* merges = file.kv_string_array("tokenizer.ggml.merges")) {
        raw_merges.reserve(merges->size());
        std::string merged;
        for (const std::string& pair : *merges) {
            const std::string_view sv(pair);
            const std::size_t space = sv.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("gguf: malformed merge");
            const std::string_view left = sv.substr(0, space);
            const std::string_view right = sv.substr(space + 1);
            append_raw_merge(raw_merges, by_symbol, left, right, merged, "gguf: ");
        }
    }

    populate_byte_ids(impl->byte_ids, by_symbol, b2c, "gguf: ");
    impl->bpe.build(raw_merges, impl->byte_ids, impl->vocab_count, "gguf: ");
    return Tokenizer(std::move(impl));
}
#endif

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    if (!impl_ || text.empty()) return ids;
    if (text.size() < k_parallel_min_bytes) ids.reserve(text.size() / 3u + 1u);
    if (!special) {
        Impl::encode_ordinary_dispatch(impl_, text, ids);
        return ids;
    }
    encode_special(text, ids, nullptr, 0);
    return ids;
}

void Tokenizer::encode_special(std::string_view text, std::vector<int32_t>& ids,
                               std::vector<TokenBoundary>* boundaries,
                               std::size_t byte_base) const {
    if (!impl_ || text.empty()) return;
    if (impl_->added_buckets.buckets.empty()) {
        Impl::encode_ordinary_dispatch(impl_, text, ids);
        return;
    }
    Impl::EncodePool& pool = Impl::encode_pool();
    if (text.size() < k_parallel_min_bytes || pool.max_threads() <= 1) {
        std::size_t ordinary_begin = 0;
        std::size_t pos = 0;
        std::size_t match_pos = 0;
        std::int32_t added_idx = -1;
        while (impl_->added_buckets.find_next(text, pos, match_pos, added_idx)) {
            if (match_pos > ordinary_begin) {
                impl_->encode_ordinary(text.substr(ordinary_begin, match_pos - ordinary_begin), ids);
            }
            const AddedToken& token = impl_->added_tokens[static_cast<std::size_t>(added_idx)];
            ids.push_back(token.id);
            pos = match_pos + token.content.size();
            ordinary_begin = pos;
            if (boundaries != nullptr) boundaries->push_back(TokenBoundary{byte_base + pos, ids.size()});
        }
        if (ordinary_begin < text.size()) {
            impl_->encode_ordinary(text.substr(ordinary_begin), ids);
        }
        return;
    }

    std::vector<Impl::SegmentSpan> segments;
    std::size_t total_ordinary_bytes = 0;
    std::size_t ordinary_begin = 0;
    std::size_t pos = 0;
    std::size_t match_pos = 0;
    std::int32_t added_idx = -1;
    while (impl_->added_buckets.find_next(text, pos, match_pos, added_idx)) {
        const AddedToken& token = impl_->added_tokens[static_cast<std::size_t>(added_idx)];
        const std::size_t next_pos = match_pos + token.content.size();
        total_ordinary_bytes += (match_pos - ordinary_begin);
        segments.push_back(Impl::SegmentSpan{ordinary_begin, match_pos, token.id, next_pos, true});
        pos = next_pos;
        ordinary_begin = next_pos;
    }
    if (ordinary_begin < text.size()) {
        total_ordinary_bytes += (text.size() - ordinary_begin);
        segments.push_back(Impl::SegmentSpan{ordinary_begin, text.size(), -1, text.size(), false});
    }

    std::vector<WorkChunk> chunks;
    if (total_ordinary_bytes >= k_parallel_min_bytes) {
        chunks.reserve(total_ordinary_bytes / k_stable_chunk_bytes + segments.size() + 2u);
        for (std::size_t s = 0; s < segments.size(); ++s) {
            const Impl::SegmentSpan& seg = segments[s];
            if (seg.ord_end > seg.ord_begin) {
                split_ordinary_chunks(text.substr(seg.ord_begin, seg.ord_end - seg.ord_begin),
                                      seg.ord_begin, s, impl_->split_rule, chunks);
            }
        }
    }

    if (chunks.size() <= 1u) {
        for (const Impl::SegmentSpan& seg : segments) {
            if (seg.ord_end > seg.ord_begin) {
                impl_->encode_ordinary(text.substr(seg.ord_begin, seg.ord_end - seg.ord_begin), ids);
            }
            if (seg.has_added) {
                ids.push_back(seg.added_id);
                if (boundaries != nullptr) {
                    boundaries->push_back(TokenBoundary{byte_base + seg.added_end, ids.size()});
                }
            }
        }
        return;
    }

    Impl::ParallelJob job;
    job.init(impl_, text, chunks, pool.max_threads());
    pool.dispatch(job);

    std::size_t total_tokens = 0;
    for (const Impl::ChunkSpan& sp : job.spans) total_tokens += sp.count;
    for (const Impl::SegmentSpan& seg : segments) {
        if (seg.has_added) ++total_tokens;
    }
    ids.reserve(ids.size() + total_tokens);
    std::size_t cidx = 0;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        while (cidx < chunks.size() && chunks[cidx].seg_index == s) {
            Impl::append_span(job, cidx++, ids);
        }
        if (segments[s].has_added) {
            ids.push_back(segments[s].added_id);
            if (boundaries != nullptr) {
                boundaries->push_back(TokenBoundary{byte_base + segments[s].added_end, ids.size()});
            }
        }
    }
}

void Tokenizer::encode_parts(std::span<const TextPart> parts, std::vector<int32_t>& ids) const {
    if (!impl_ || parts.empty()) return;
    std::size_t total_bytes = 0;
    for (const TextPart& part : parts) total_bytes += part.text.size();
    if (total_bytes == 0) return;

    std::string ordinary_buf;
    ordinary_buf.reserve(total_bytes);
    const bool has_added = !impl_->added_buckets.buckets.empty();
    for (const TextPart& part : parts) {
        if (part.text.empty()) continue;
        if (part.is_literal || !has_added) {
            ordinary_buf.append(part.text);
            continue;
        }
        std::size_t ordinary_begin = 0;
        std::size_t pos = 0;
        std::size_t match_pos = 0;
        std::int32_t added_idx = -1;
        while (impl_->added_buckets.find_next(part.text, pos, match_pos, added_idx)) {
            if (match_pos > ordinary_begin) {
                ordinary_buf.append(part.text.substr(ordinary_begin, match_pos - ordinary_begin));
            }
            if (!ordinary_buf.empty()) {
                Impl::encode_ordinary_dispatch(impl_, ordinary_buf, ids);
                ordinary_buf.clear();
            }
            const AddedToken& token = impl_->added_tokens[static_cast<std::size_t>(added_idx)];
            ids.push_back(token.id);
            pos = match_pos + token.content.size();
            ordinary_begin = pos;
        }
        if (ordinary_begin < part.text.size()) {
            ordinary_buf.append(part.text.substr(ordinary_begin));
        }
    }
    if (!ordinary_buf.empty()) {
        Impl::encode_ordinary_dispatch(impl_, ordinary_buf, ids);
    }
}

std::size_t Tokenizer::max_added_token_bytes() const noexcept {
    return impl_ ? impl_->max_added_bytes : 0u;
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    if (!impl_ || ids.empty()) return {};
    const std::size_t vocab_count = impl_->vocab_count;
    const std::uint32_t* offsets = impl_->token_offsets.data();
    const char* arena = impl_->vocab_arena.data();
    std::size_t total_bytes = 0;
    for (const std::int32_t id : ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
            const auto idx = static_cast<std::size_t>(id);
            total_bytes += static_cast<std::size_t>(offsets[idx + 1u] - offsets[idx]);
        }
    }
    std::string out(total_bytes + 8u, '\0');
    char* dst = out.data();
    for (const std::int32_t id : ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
            const auto idx = static_cast<std::size_t>(id);
            const std::uint32_t start = offsets[idx];
            const std::size_t len = static_cast<std::size_t>(offsets[idx + 1u] - start);
            if (len <= 8u) {
                std::uint64_t word = 0;
                std::memcpy(&word, arena + start, 8u);
                std::memcpy(dst, &word, 8u);
                dst += len;
            } else {
                std::memcpy(dst, arena + start, len);
                dst += len;
            }
        }
    }
    out.resize(total_bytes);
    return out;
}

std::string Tokenizer::decode_lossy(std::span<const int32_t> ids) const {
    std::string out = decode(ids);
    if (is_all_ascii(out) || uni::is_valid_utf8(out)) return out;
    return uni::utf8_lossy(out);
}

std::string Tokenizer::token_bytes(int32_t id) const { return std::string(token_bytes_view(id)); }

std::string_view Tokenizer::token_bytes_view(int32_t id) const noexcept {
    return impl_ ? impl_->token_view(id) : std::string_view{};
}

std::optional<int32_t> Tokenizer::token_id(std::string_view added_token) const {
    if (!impl_) return std::nullopt;
    const std::int32_t idx = impl_->added_buckets.lookup_added_index(added_token);
    if (idx < 0) return std::nullopt;
    return impl_->added_tokens[static_cast<std::size_t>(idx)].id;
}

std::optional<int32_t> Tokenizer::bos_token_id() const noexcept {
    return impl_ ? impl_->bos_id : std::nullopt;
}

std::optional<int32_t> Tokenizer::eos_token_id() const noexcept {
    return impl_ ? impl_->eos_id : std::nullopt;
}

std::span<const int32_t> Tokenizer::eos_token_ids() const noexcept {
    if (!impl_) return {};
    return impl_->eos_ids;
}

std::string_view Tokenizer::pre_tokenizer() const noexcept {
    return impl_ ? std::string_view(impl_->pre_tokenizer) : std::string_view{};
}

Tokenizer::SplitRule Tokenizer::split_rule() const noexcept {
    return impl_ ? impl_->split_rule : SplitRule::gpt4_o200k;
}

bool Tokenizer::is_special(int32_t id) const noexcept {
    return impl_ && id >= 0 && static_cast<std::size_t>(id) < impl_->special.size() &&
           impl_->special[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_added(int32_t id) const noexcept {
    return impl_ && id >= 0 && static_cast<std::size_t>(id) < impl_->added.size() &&
           impl_->added[static_cast<std::size_t>(id)];
}

const std::vector<AddedToken>& Tokenizer::added_tokens() const noexcept {
    static const std::vector<AddedToken> k_empty;
    return impl_ ? impl_->added_tokens : k_empty;
}

std::size_t Tokenizer::vocab_size() const noexcept { return impl_ ? impl_->vocab_count : 0u; }

}  // namespace seppia::text
