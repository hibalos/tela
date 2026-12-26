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
using tela::text::PrependMetaspace;
using tela::text::PreTokenizer;
using tela::text::Tokenizer;

namespace {

std::string build_sp_json(PrependMetaspace prepend, bool byte_fallback, bool with_unk, bool fuse_unk, bool with_nfc) {
  nlohmann::json vocab = nlohmann::json::object();
  vocab["<pad>"] = 0;
  vocab["<eos>"] = 1;
  vocab["<bos>"] = 2;
  if (with_unk) vocab["<unk>"] = 3;
  char hex_buf[8];
  for (int b = 0; b < 256; ++b) {
    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
    vocab[std::string(hex_buf)] = 10 + b;
  }
  vocab["\n"] = 300;
  vocab["\n\n"] = 301;
  vocab["\xE2\x96\x81"] = 310;
  vocab["\xE2\x96\x81\xE2\x96\x81"] = 311;
  vocab["\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81"] = 312;
  vocab["h"] = 320;
  vocab["e"] = 321;
  vocab["l"] = 322;
  vocab["o"] = 323;
  vocab["w"] = 324;
  vocab["r"] = 325;
  vocab["d"] = 326;
  vocab["he"] = 340;
  vocab["hel"] = 341;
  vocab["hell"] = 342;
  vocab["hello"] = 343;
  vocab["\xE2\x96\x81w"] = 345;
  vocab["\xE2\x96\x81wo"] = 346;
  vocab["\xE2\x96\x81wor"] = 347;
  vocab["\xE2\x96\x81worl"] = 348;
  vocab["\xE2\x96\x81world"] = 349;
  vocab["wo"] = 350;
  vocab["wor"] = 351;
  vocab["worl"] = 352;
  vocab["world"] = 353;
  vocab["\xC3\xA9"] = 360;

  const nlohmann::json merges = nlohmann::json::array({
      nlohmann::json::array({"\xE2\x96\x81\xE2\x96\x81", "\xE2\x96\x81"}),
      nlohmann::json::array({"\xE2\x96\x81", "\xE2\x96\x81"}),
      nlohmann::json::array({"h", "e"}),
      nlohmann::json::array({"he", "l"}),
      nlohmann::json::array({"hel", "l"}),
      nlohmann::json::array({"hell", "o"}),
      nlohmann::json::array({"\xE2\x96\x81", "w"}),
      nlohmann::json::array({"\xE2\x96\x81w", "o"}),
      nlohmann::json::array({"\xE2\x96\x81wo", "r"}),
      nlohmann::json::array({"\xE2\x96\x81wor", "l"}),
      nlohmann::json::array({"\xE2\x96\x81worl", "d"}),
      nlohmann::json::array({"w", "o"}),
      nlohmann::json::array({"wo", "r"}),
      nlohmann::json::array({"wor", "l"}),
      nlohmann::json::array({"worl", "d"}),
  });

  nlohmann::json added = nlohmann::json::array({
      {{"id", 0}, {"content", "<pad>"}, {"special", true}},
      {{"id", 1}, {"content", "<eos>"}, {"special", true}},
      {{"id", 2}, {"content", "<bos>"}, {"special", true}},
      {{"id", 300}, {"content", "\n"}, {"special", false}},
      {{"id", 301}, {"content", "\n\n"}, {"special", false}},
  });
  if (with_unk) added.push_back({{"id", 3}, {"content", "<unk>"}, {"special", true}});

  const char* scheme = prepend == PrependMetaspace::never ? "never"
                                                          : (prepend == PrependMetaspace::first ? "first" : "always");
  nlohmann::json model = {
      {"type", "BPE"},
      {"fuse_unk", fuse_unk},
      {"byte_fallback", byte_fallback},
      {"ignore_merges", false},
      {"vocab", vocab},
      {"merges", merges},
  };
  if (with_unk) model["unk_token"] = "<unk>";

  return nlohmann::json{
      {"version", "1.0"},
      {"added_tokens", added},
      {"normalizer", with_nfc ? nlohmann::json{{"type", "NFC"}} : nlohmann::json(nullptr)},
      {"pre_tokenizer", {{"type", "Metaspace"}, {"replacement", "\xE2\x96\x81"}, {"prepend_scheme", scheme}}},
      {"post_processor", nullptr},
      {"model", model},
  }
      .dump();
}

std::string build_sp_doc(bool with_added_breaks, bool with_raw_bytes, int nfc_offset) {
  constexpr std::size_t k_target_bytes = 84u * 1024u;
  constexpr std::array<std::size_t, 4> k_boundaries = {16u * 1024u, 32u * 1024u, 48u * 1024u, 64u * 1024u};
  std::string doc;
  doc.reserve(k_target_bytes + 512u);
  int line = 0;
  std::size_t next_b = 0;
  while (doc.size() < k_target_bytes) {
    const std::size_t spaces = static_cast<std::size_t>((line % 6) + 1);
    doc.append("hello");
    doc.append(spaces, ' ');
    doc.append("world");
    if (next_b < k_boundaries.size()) {
      const std::size_t target =
          static_cast<std::size_t>(static_cast<std::ptrdiff_t>(k_boundaries[next_b]) + nfc_offset);
      if (doc.size() >= target) {
        doc.append("e\xCC\x81");
        if (with_raw_bytes) doc.append("\x80\x81\xFE\xFF", 4u);
        else doc.append("???");
        ++next_b;
      }
    }
    if (with_added_breaks) {
      if (line % 32 == 15) doc.append("<eos>");
      else if (line % 16 == 7) doc.append("\n\n");
      else if (line % 8 == 3) doc.append("\n");
      else doc.append(" ");
    } else {
      doc.append(" ");
    }
    ++line;
  }
  return doc;
}

}  // namespace

int main() {
  return check::run("tokenizer_sp_parallel_oracle", [] {
    constexpr std::array<int, 4> k_threads = {1, 2, 4, 8};
    constexpr std::array<PrependMetaspace, 3> k_prepends = {
        PrependMetaspace::never,
        PrependMetaspace::first,
        PrependMetaspace::always,
    };
    constexpr std::array<int, 7> k_offsets = {-8, -3, -1, 0, +1, +3, +8};
    constexpr std::array<std::size_t, 3> k_caps = {0u, 16u, 4096u};

    std::array<std::shared_ptr<EncodePool>, 4> pools;
    for (std::size_t i = 0; i < k_threads.size(); ++i) pools[i] = std::make_shared<EncodePool>(k_threads[i]);

    std::vector<std::string> sp_docs;
    sp_docs.reserve(k_offsets.size() + 1u);
    for (int off : k_offsets) {
      sp_docs.push_back(build_sp_doc(true, true, off));
      require(sp_docs.back().size() >= 80u * 1024u, "SP doc >= 80 KiB");
    }
    sp_docs.push_back(build_sp_doc(true, false, 0));
    require(sp_docs.back().size() >= 80u * 1024u, "SP valid-UTF-8 NFC doc >= 80 KiB");

    std::size_t checks = 0;
    for (PrependMetaspace prepend : k_prepends) {
      for (bool byte_fallback : {true, false}) {
        const std::string json = build_sp_json(prepend, byte_fallback, true, true, true);
        std::array<Tokenizer, 4> toks = {
            Tokenizer::from_json(json, {}, pools[0]),
            Tokenizer::from_json(json, {}, pools[1]),
            Tokenizer::from_json(json, {}, pools[2]),
            Tokenizer::from_json(json, {}, pools[3]),
        };
        require(toks[0].config().pre_tokenizer == PreTokenizer::sentencepiece_bpe, "SP mode check");

        for (std::size_t doc_idx = 0; doc_idx < sp_docs.size(); ++doc_idx) {
          const bool full_offsets = (prepend == PrependMetaspace::first && byte_fallback) ||
                                    (doc_idx == 0u || doc_idx == 3u || doc_idx + 1u == sp_docs.size());
          if (!full_offsets) continue;
          const std::string& doc = sp_docs[doc_idx];
          const std::size_t cap = k_caps[doc_idx % k_caps.size()];
          const auto oracle =
              toks[0].encode(doc, EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = 1});
          if (cap > 0u) require(oracle.size() == cap, "SP oracle cap exact");
          for (std::size_t ti = 1; ti < k_threads.size(); ++ti) {
            EncodeStats stats{};
            const auto got = toks[ti].encode(
                doc, EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = k_threads[ti]}, &stats);
            require(stats.used_parallel && stats.active_threads == k_threads[ti] && stats.chunk_count >= 4u,
                    "SP parallel dispatch must use N threads and >= 4 chunks");
            require(got == oracle, "SP parallel encode diverged from N=1 oracle");
            ++checks;
          }
        }
        for (std::size_t cap : k_caps) {
          const auto oracle =
              toks[0].encode(sp_docs[0], EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = 1});
          const auto got =
              toks[3].encode(sp_docs[0], EncodeOptions{.allow_special = true, .max_tokens = cap, .max_threads = 8});
          require(got == oracle, "SP all caps T=1 vs T=8 parity");
        }

        const std::string single_seg = build_sp_doc(false, byte_fallback, 0);
        const auto single_oracle =
            toks[0].encode(single_seg, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = 1});
        EncodeStats single_stats{};
        const auto single_got =
            toks[3].encode(single_seg, EncodeOptions{.allow_special = true, .max_tokens = 0, .max_threads = 8},
                           &single_stats);
        require(!single_stats.used_parallel && single_stats.chunk_count == 1u,
                "SP doc with no added-token boundaries must stay merge-safe serial");
        require(single_got == single_oracle, "single-segment SP merge-safe parity");
      }
    }

    const Tokenizer bf_tok = Tokenizer::from_json(build_sp_json(PrependMetaspace::never, true, true, true, true));
    const auto raw_ids = bf_tok.encode(std::string_view("\x80\x81\xFE\xFF", 4u));
    require(raw_ids == (std::vector<std::int32_t>{138, 139, 264, 265}), "SP byte_fallback raw bytes -> <0xNN>");
    const std::string lossy = bf_tok.decode_lossy(raw_ids);
    require(lossy == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", "SP decode_lossy replaces invalid bytes");

    const Tokenizer unk_tok = Tokenizer::from_json(build_sp_json(PrependMetaspace::never, false, true, true, true));
    const auto unk_ids = unk_tok.encode(std::string_view("\x80\x81\xFE\xFF", 4u));
    require(unk_ids == (std::vector<std::int32_t>{3}), "SP byte_fallback=false fuse_unk collapses invalid bytes to unk");

    const Tokenizer no_unk_tok = Tokenizer::from_json(build_sp_json(PrependMetaspace::never, false, false, true, true));
    bool threw_invalid = false;
    try {
      (void)no_unk_tok.encode(std::string_view("\x80\x81\xFE\xFF", 4u));
    } catch (const std::invalid_argument&) {
      threw_invalid = true;
    }
    require(threw_invalid, "SP byte_fallback=false without unk_token must throw std::invalid_argument");

    std::printf("tokenizer_sp_parallel_oracle: %zu matrix checks + edge contracts passed\n", checks);
  });
}
