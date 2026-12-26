#include "common/test_support.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using check::require;
using tela::text::EncodeOptions;
using tela::text::EncodePool;
using tela::text::EncodeStats;
using tela::text::SplitRule;
using tela::text::Tokenizer;

namespace {

constexpr std::string_view k_o200k_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_qwen2_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_tekken_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::string build_synthetic_bpe_json(SplitRule rule, bool with_nfc) {
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  int extra = 0;
  std::array<std::string, 256> byte_sym;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const std::uint32_t cp = direct ? std::uint32_t(b) : std::uint32_t(256 + extra++);
    std::string sym;
    if (cp < 0x80u) {
      sym.push_back(static_cast<char>(cp));
    } else {
      sym.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      sym.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    byte_sym[static_cast<std::size_t>(b)] = sym;
    vocab[sym] = next_id++;
  }
  const auto encode_sym = [&](std::string_view raw) {
    std::string out;
    for (unsigned char c : raw) out += byte_sym[c];
    return out;
  };
  const std::vector<std::pair<std::string, std::string>> raw_pairs = {
      {"h", "e"},   {"he", "l"},   {"hel", "l"},  {"hell", "o"}, {" ", "w"},     {" w", "o"},
      {" wo", "r"}, {" wor", "l"}, {" worl", "d"}, {"1", "2"},    {"12", "3"},    {"4", "5"},
      {"45", "6"},  {"d", "o"},    {"do", "n"},   {" ", "d"},    {" d", "o"},    {" do", "n"},
      {"'", "t"},   {" ", "c"},    {" c", "a"},   {" ca", "f"},  {" caf", "e"},  {"\n", "\n"},
      {" ", " "},   {"\r", "\n"},  {"\xC3", "\xA9"},
  };
  nlohmann::json merges = nlohmann::json::array();
  for (const auto& [a, b] : raw_pairs) {
    const std::string sa = encode_sym(a);
    const std::string sb = encode_sym(b);
    const std::string sab = sa + sb;
    if (!vocab.contains(sab)) vocab[sab] = next_id++;
    merges.push_back(nlohmann::json::array({sa, sb}));
  }

  const std::int32_t sp_open = next_id++;
  const std::int32_t sp_close = next_id++;
  nlohmann::json added = nlohmann::json::array({
      {{"id", sp_open}, {"content", "<d>"}, {"special", true}},
      {{"id", sp_close}, {"content", "</d>"}, {"special", true}},
  });

  nlohmann::json pre;
  const nlohmann::json byte_level = {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
  auto make_split = [](std::string_view regex) {
    return nlohmann::json{{"type", "Split"}, {"pattern", {{"Regex", std::string(regex)}}},
                          {"behavior", "Isolated"}, {"invert", false}};
  };
  switch (rule) {
    case SplitRule::gpt4_o200k:
      pre = {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({make_split(k_o200k_pattern), byte_level})}};
      break;
    case SplitRule::qwen2:
      pre = {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({make_split(k_qwen2_pattern), byte_level})}};
      break;
    case SplitRule::tekken_v15:
      pre = {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({make_split(k_tekken_pattern), byte_level})}};
      break;
    case SplitRule::cjk_numeric_v1:
      pre = {{"type", "Sequence"},
             {"pretokenizers",
              nlohmann::json::array({make_split("\\p{N}{1,3}"), make_split("."), make_split("."), byte_level})}};
      break;
  }

  nlohmann::json root = {
      {"version", "1.0"},
      {"added_tokens", added},
      {"normalizer", with_nfc ? nlohmann::json{{"type", "NFC"}} : nlohmann::json(nullptr)},
      {"pre_tokenizer", pre},
      {"decoder", {{"type", "ByteLevel"}}},
      {"model", {{"type", "BPE"}, {"byte_fallback", false}, {"ignore_merges", false}, {"vocab", vocab}, {"merges", merges}}},
  };
  return root.dump();
}

std::string build_boundary_doc(std::string_view ws_run, int offset, bool include_special, bool include_nfc) {
  constexpr std::size_t k_target_bytes = 84u * 1024u;
  constexpr std::array<std::size_t, 4> k_boundaries = {
      16u * 1024u, 32u * 1024u, 48u * 1024u, 64u * 1024u,
  };
  const std::string_view unit = "hello world 123456 don't cafe\n";
  std::string doc;
  doc.reserve(k_target_bytes + 512u);

  std::size_t next_b = 0;
  while (doc.size() < k_target_bytes) {
    if (next_b < k_boundaries.size()) {
      const std::size_t target = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(k_boundaries[next_b]) + offset);
      if (doc.size() + unit.size() >= target) {
        while (doc.size() < target) doc.push_back('a');
        if (include_nfc) doc.append("e\xCC\x81");
        doc.append(ws_run);
        if (include_special && (next_b % 2u == 0u)) doc.append("<d>hello world</d>");
        else doc.append("HelloWorld12345");
        ++next_b;
        continue;
      }
    }
    doc.append(unit);
  }
  return doc;
}

}  // namespace

int main() {
  return check::run("tokenizer_encode_pool_threads_matrix", [] {
    constexpr std::array<int, 4> k_threads = {1, 2, 4, 8};
    constexpr std::array<std::string_view, 7> k_ws_runs = {
        "\n \n",
        "\n\t\n",
        "\r\n\r\n",
        "\n  \n",
        "\n\xE3\x80\x80\n",
        "\n\xC2\xA0\n",
        "\n\n\t",
    };
    constexpr std::array<int, 7> k_offsets = {-8, -3, -1, 0, +1, +3, +8};
    constexpr std::array<SplitRule, 4> k_rules = {
        SplitRule::gpt4_o200k,
        SplitRule::qwen2,
        SplitRule::cjk_numeric_v1,
        SplitRule::tekken_v15,
    };

    std::array<std::shared_ptr<EncodePool>, 4> pools;
    for (std::size_t i = 0; i < k_threads.size(); ++i) {
      pools[i] = std::make_shared<EncodePool>(k_threads[i]);
      require(pools[i]->max_threads() == k_threads[i], "EncodePool max_threads matches requested N");
    }

    std::vector<std::string> docs;
    docs.reserve(k_ws_runs.size() * k_offsets.size());
    for (std::size_t w = 0; w < k_ws_runs.size(); ++w) {
      for (int off : k_offsets) {
        const bool with_special = ((w + static_cast<std::size_t>(off + 8)) % 2u == 0u);
        docs.push_back(build_boundary_doc(k_ws_runs[w], off, with_special, true));
        require(docs.back().size() >= 80u * 1024u, "doc must be >= 80 KiB");
      }
    }

    std::size_t matrix_checks = 0;
    for (std::size_t r_idx = 0; r_idx < k_rules.size(); ++r_idx) {
      const SplitRule rule = k_rules[r_idx];
      const std::string json = build_synthetic_bpe_json(rule, true);
      std::array<Tokenizer, 4> toks = {
          Tokenizer::from_json(json, {}, pools[0]),
          Tokenizer::from_json(json, {}, pools[1]),
          Tokenizer::from_json(json, {}, pools[2]),
          Tokenizer::from_json(json, {}, pools[3]),
      };
      require(toks[0].split_rule() == rule, "parsed SplitRule matches expected rule");

      for (std::size_t doc_idx = 0; doc_idx < docs.size(); ++doc_idx) {
        const std::string& doc = docs[doc_idx];
        const bool full_sweep = (rule == SplitRule::qwen2) || (doc_idx % k_offsets.size() == r_idx);
        if (!full_sweep) continue;
        EncodeStats oracle_stats{};
        const auto oracle = toks[0].encode(doc, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = 1},
                                           &oracle_stats);
        require(oracle_stats.active_threads == 1 && !oracle_stats.used_parallel, "N=1 must run serially");

        for (std::size_t ti = 1; ti < k_threads.size(); ++ti) {
          EncodeStats stats{};
          const auto got = toks[ti].encode(
              doc, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = k_threads[ti]}, &stats);
          require(stats.used_parallel, "N>1 on >=80 KiB doc must dispatch in parallel");
          require(stats.active_threads == k_threads[ti], "active_threads must equal N");
          require(pools[ti]->active_threads() == k_threads[ti], "EncodePool::active_threads must equal N");
          require(stats.chunk_count >= 4u, "chunks.size() must be >= 4 on >=80 KiB doc");
          require(got == oracle, "parallel BPE encode diverged from N=1 oracle");
          ++matrix_checks;
        }
      }
    }

    const std::filesystem::path qwen_dir = check::repo("native/assets/qwen2-tokenizer");
    const std::array<std::pair<std::string_view, std::int32_t>, 2> extra = {{{"<d>", 151669}, {"</d>", 151670}}};
    const Tokenizer qwen_t1(qwen_dir, extra, pools[0]);
    const Tokenizer qwen_t8(qwen_dir, extra, pools[3]);
    const std::string big_qwen = build_boundary_doc("\n\xE3\x80\x80\n", 0, true, true);
    const auto qwen_oracle = qwen_t1.encode(big_qwen, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = 1});
    EncodeStats qwen_stats{};
    const auto qwen_got =
        qwen_t8.encode(big_qwen, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = 8}, &qwen_stats);
    require(qwen_stats.active_threads == 8 && qwen_stats.chunk_count >= 4u, "qwen2 T=8 stats check");
    require(qwen_got == qwen_oracle, "real qwen2-tokenizer T=8 must match T=1 bit-exact");

    for (std::size_t cap : {std::size_t{16}, std::size_t{4096}}) {
      const auto trunc_t1 = qwen_t1.encode(big_qwen, EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = 1});
      const auto trunc_t8 = qwen_t8.encode(big_qwen, EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = 8});
      require(trunc_t1.size() == cap && trunc_t8 == trunc_t1, "max_tokens truncation T=1 vs T=8 bit-exact");
    }

    std::string bad_tail = big_qwen;
    bad_tail[bad_tail.size() - 4u] = static_cast<char>(0xFF);
    bad_tail[bad_tail.size() - 3u] = static_cast<char>(0xFE);
    bool threw_t1 = false;
    bool threw_t8 = false;
    try {
      (void)qwen_t1.encode(bad_tail, EncodeOptions{.allow_special = true, .max_tokens = 16, .max_threads = 1});
    } catch (const std::invalid_argument&) {
      threw_t1 = true;
    }
    try {
      (void)qwen_t8.encode(bad_tail, EncodeOptions{.allow_special = true, .max_tokens = 16, .max_threads = 8});
    } catch (const std::invalid_argument&) {
      threw_t8 = true;
    }
    require(threw_t1 && threw_t8, "max_tokens > 0 with tail invalid UTF-8 must throw identically on T=1 and T=8");

    const std::string roundtrip = qwen_t8.decode(qwen_t8.encode("Hello, world! \xE4\xB8\xAD\xE6\x96\x87"));
    require(roundtrip == "Hello, world! \xE4\xB8\xAD\xE6\x96\x87", "decode roundtrip check");
    std::printf("tokenizer_encode_pool_threads_matrix: %zu matrix checks + qwen2 parity passed\n", matrix_checks);
  });
}
