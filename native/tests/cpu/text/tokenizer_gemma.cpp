#include "common/test_support.h"
#include "core/os.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using tela::text::PreTokenizer;
using tela::text::Tokenizer;
namespace fs = std::filesystem;

namespace {

std::string format_ids(const std::vector<std::int32_t>& ids) {
  std::string out = "[";
  for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 16); ++i) {
    if (i) out += ", ";
    out += std::to_string(ids[i]);
  }
  if (ids.size() > 16) out += ", ...";
  return out + "] (len=" + std::to_string(ids.size()) + ")";
}

void expect_ids(const Tokenizer& tok, std::string_view label, std::string_view text,
                const std::vector<std::int32_t>& want) {
  const auto got = tok.encode(text);
  check::require(got == want, std::string(label) + ": got " + format_ids(got) + " != want " + format_ids(want));
}

nlohmann::json build_synthetic_gemma_json(bool array_merges, bool post_bos = false, bool with_nfc = false) {
  nlohmann::json vocab = nlohmann::json::object();
  vocab["<pad>"] = 0;
  vocab["<eos>"] = 1;
  vocab["<bos>"] = 2;
  vocab["<unk>"] = 3;
  char hex_buf[8];
  for (int b = 0; b < 256; ++b) {
    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
    vocab[std::string(hex_buf)] = 10 + b;
  }
  vocab["\n"] = 300;
  vocab["\n\n"] = 301;
  vocab["\xE2\x96\x81"] = 310;
  vocab["\xE2\x96\x81\xE2\x96\x81"] = 311;
  vocab["h"] = 320;
  vocab["e"] = 321;
  vocab["l"] = 322;
  vocab["o"] = 323;
  vocab["w"] = 324;
  vocab["r"] = 325;
  vocab["d"] = 326;
  vocab["a"] = 327;
  vocab["b"] = 328;
  vocab["c"] = 329;
  vocab["f"] = 330;
  vocab["he"] = 340;
  vocab["ll"] = 341;
  vocab["hel"] = 342;
  vocab["hell"] = 343;
  vocab["hello"] = 344;
  vocab["\xE2\x96\x81w"] = 345;
  vocab["\xE2\x96\x81wo"] = 346;
  vocab["\xE2\x96\x81wor"] = 347;
  vocab["\xE2\x96\x81worl"] = 348;
  vocab["\xE2\x96\x81world"] = 349;
  vocab["wo"] = 350;
  vocab["wor"] = 351;
  vocab["worl"] = 352;
  vocab["world"] = 353;
  vocab["ab"] = 354;
  vocab["abc"] = 355;
  vocab["de"] = 356;
  vocab["def"] = 357;
  vocab["\xE4\xBD\xA0"] = 360;
  vocab["\xE5\xA5\xBD"] = 361;
  vocab["\xE4\xB8\x96"] = 362;
  vocab["\xE7\x95\x8C"] = 363;
  vocab["\xE4\xBD\xA0\xE5\xA5\xBD"] = 364;
  vocab["\xE4\xB8\x96\xE7\x95\x8C"] = 365;
  vocab["\xF0\x9F\x8C\x8D"] = 366;
  vocab["\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81"] = 370;
  vocab["\xC3\xA9"] = 371;

  const std::vector<std::pair<std::string, std::string>> pairs = {
      {"\xE2\x96\x81\xE2\x96\x81", "\xE2\x96\x81"},
      {"\xE2\x96\x81", "\xE2\x96\x81"},
      {"h", "e"},
      {"he", "l"},
      {"hel", "l"},
      {"hell", "o"},
      {"\xE2\x96\x81", "w"},
      {"\xE2\x96\x81w", "o"},
      {"\xE2\x96\x81wo", "r"},
      {"\xE2\x96\x81wor", "l"},
      {"\xE2\x96\x81worl", "d"},
      {"w", "o"},
      {"wo", "r"},
      {"wor", "l"},
      {"worl", "d"},
      {"a", "b"},
      {"ab", "c"},
      {"d", "e"},
      {"de", "f"},
      {"\xE4\xBD\xA0", "\xE5\xA5\xBD"},
      {"\xE4\xB8\x96", "\xE7\x95\x8C"},
  };

  nlohmann::json merges = nlohmann::json::array();
  for (const auto& [a, b] : pairs) {
    if (array_merges) merges.push_back(nlohmann::json::array({a, b}));
    else merges.push_back(a + " " + b);
  }

  nlohmann::json added = nlohmann::json::array({
      {{"id", 0}, {"content", "<pad>"}, {"special", true}},
      {{"id", 1}, {"content", "<eos>"}, {"special", true}},
      {{"id", 2}, {"content", "<bos>"}, {"special", true}},
      {{"id", 3}, {"content", "<unk>"}, {"special", true}},
      {{"id", 300}, {"content", "\n"}, {"special", false}},
      {{"id", 301}, {"content", "\n\n"}, {"special", false}},
  });

  nlohmann::json normalizer =
      nlohmann::json{{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "\xE2\x96\x81"}};
  if (with_nfc) {
    normalizer = nlohmann::json{
        {"type", "Sequence"},
        {"normalizers", nlohmann::json::array({{{"type", "NFC"}}, normalizer})},
    };
  }

  nlohmann::json single = nlohmann::json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}});
  nlohmann::json special_tokens = nlohmann::json::object();
  if (post_bos) {
    single = nlohmann::json::array({
        {{"SpecialToken", {{"id", "<bos>"}, {"type_id", 0}}}},
        {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
    });
    special_tokens["<bos>"] = {{"id", "<bos>"}, {"ids", nlohmann::json::array({2})}};
  }

  return nlohmann::json{
      {"version", "1.0"},
      {"added_tokens", added},
      {"normalizer", normalizer},
      {"pre_tokenizer",
       {{"type", "Split"}, {"pattern", {{"String", " "}}}, {"behavior", "MergedWithPrevious"}, {"invert", false}}},
      {"post_processor",
       {{"type", "TemplateProcessing"}, {"single", single}, {"special_tokens", special_tokens}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", "<unk>"},
        {"fuse_unk", true},
        {"byte_fallback", true},
        {"ignore_merges", false},
        {"vocab", vocab},
        {"merges", merges}}},
  };
}

void run_concurrent_encode_check(const Tokenizer& tok, const std::vector<std::string>& prompts) {
  std::vector<std::vector<std::int32_t>> expected;
  expected.reserve(prompts.size());
  for (const std::string& p : prompts) expected.push_back(tok.encode(p, 4096));

  constexpr int k_threads = 8;
  std::atomic<bool> failed{false};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      for (int iter = 0; iter < 2; ++iter) {
        for (std::size_t i = 0; i < prompts.size(); ++i) {
          const std::size_t idx = (i + static_cast<std::size_t>(t) * 13) % prompts.size();
          const auto got = tok.encode(prompts[idx], 4096);
          if (got != expected[idx]) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  check::require(!failed.load(std::memory_order_relaxed), "8-thread concurrent encode() mismatch");
}

std::vector<std::string> build_200_prompts() {
  std::vector<std::string> prompts;
  prompts.reserve(200);
  const std::vector<std::string> seeds = {
      "",
      "hello",
      "hello world",
      " hello world",
      "  hello  world  ",
      "   hello",
      "A cinematic shot of a golden retriever running on a sunlit beach.",
      "line1\nline2\n\nline3\t\tend",
      "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x8C\x8D \xF0\x9D\x84\x9E",
      std::string("\x80\x81\xFE\xFF", 4),
      std::string("abc\x80" "def\xFF", 8),
      "<bos>hello<eos>",
      "<table><tr><td>1234567890</td></tr></table>",
      "Don't stop! Isn't it 100% real? We'll see—maybe...",
      "    leading and trailing spaces    ",
      "\n\n\n\n\nmultiple\n\nnewlines\t\t\ttabs",
      "Camera pans left across a rainy Tokyo street at night, neon reflections on asphalt.",
      "Subject speaks clearly: \"Good morning!\" while smiling softly.",
      "caf\xC3\xA9 na\xC3\xAFve r\xC3\xA9sum\xC3\xA9 \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",
      "mixed CJK \xE6\x9D\xB1\xE4\xBA\xAC\xE3\x82\xBF\xE3\x83\xAF\xE3\x83\xBC emoji \xF0\x9F\x8E\xAC\xF0\x9F\x94\xA5",
  };
  for (const auto& s : seeds) prompts.push_back(s);
  for (int i = 0; prompts.size() < 200; ++i) {
    std::string p = "Prompt #" + std::to_string(i) + ": ";
    p += seeds[static_cast<std::size_t>(i) % seeds.size()];
    if (i % 7 == 0) p += "  " + seeds[static_cast<std::size_t>(i + 3) % seeds.size()];
    if (i % 11 == 0) p.push_back(static_cast<char>(0x80 + (i % 128)));
    prompts.push_back(std::move(p));
  }
  return prompts;
}

fs::path find_t5gemma_dir() {
  std::error_code ec;
  if (const std::string env = tela::os::env_var("T5GEMMA_TOKENIZER_DIR"); !env.empty()) {
    const fs::path p(env);
    if (fs::is_regular_file(p / "tokenizer.json", ec)) return p;
  }
  const fs::path models = check::models_dir();
  if (models.empty()) return {};
  for (const fs::path& cand : {models / "text_encoders" / "t5gemma-9b-9b-prefixlm-it",
                               models / "vidu-s3" / "t5gemma-9b-9b-prefixlm-it"}) {
    if (fs::is_regular_file(cand / "tokenizer.json", ec)) return cand;
  }
  return {};
}

}  // namespace

int main() {
  return check::run("tokenizer_gemma", [] {
    check::ScratchDir root("tokenizer_gemma");

    {
      const fs::path arr_dir = root.dir / "sp_array";
      const fs::path str_dir = root.dir / "sp_string";
      check::write_text(arr_dir / "tokenizer.json", build_synthetic_gemma_json(true, true).dump());
      check::write_text(str_dir / "tokenizer.json", build_synthetic_gemma_json(false, true).dump());

      const Tokenizer tok_arr(arr_dir);
      const Tokenizer tok_str(str_dir);

      check::require(tok_arr.config().pre_tokenizer == PreTokenizer::sentencepiece_bpe,
                     "probed pre_tokenizer must be sentencepiece_bpe");
      check::require(tok_arr.config().byte_fallback, "probed byte_fallback must be true");
      check::require(tok_arr.config().add_bos_token, "post_processor BOS must set add_bos_token=true");
      check::require(tok_arr.config().bos_id == std::optional<std::int32_t>(2), "probed bos_id must be 2");
      check::require(tok_arr.config().eos_id == std::optional<std::int32_t>(1), "probed eos_id must be 1");
      check::require(tok_arr.special_id("<bos>") == 2 && tok_arr.special_id("<eos>") == 1, "special_id check");

      expect_ids(tok_arr, "empty", "", {2});
      expect_ids(tok_arr, "hello world", "hello world", {2, 344, 349});
      expect_ids(tok_arr, "rank inversion 3 spaces", "   hello", {2, 370, 344});
      expect_ids(tok_arr, "double spaces", "  hello  world  ", {2, 311, 344, 311, 353, 311});
      expect_ids(tok_arr, "added newlines", "hello\nworld\n\nhello", {2, 344, 300, 353, 301, 344});
      expect_ids(tok_arr, "cjk emoji unseen 4byte",
                 "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x8C\x8D \xF0\x9D\x84\x9E",
                 {2, 364, 365, 310, 366, 310, 250, 167, 142, 168});
      expect_ids(tok_arr, "invalid utf8", std::string_view("\x80\x81\xFE\xFF", 4), {2, 138, 139, 264, 265});
      expect_ids(tok_arr, "mixed invalid utf8", std::string_view("abc\x80" "def\xFF", 8), {2, 355, 138, 357, 265});

      std::string long_text;
      long_text.reserve(3000 * 12);
      for (int i = 0; i < 3000; ++i) long_text += "hello world ";
      const auto full_long = tok_arr.encode(long_text);
      const auto trunc_long = tok_arr.encode(long_text, 4096);
      check::require(full_long.size() > 4096, "long text must produce >4096 tokens");
      check::require(trunc_long.size() == 4096 && trunc_long[0] == 2, "truncated output must have 4096 tokens with BOS");
      check::require(std::equal(trunc_long.begin(), trunc_long.end(), full_long.begin()),
                     "truncated tokens must match prefix of full tokens");

      const std::vector<std::string> synth_cases = {
          "",
          "hello world",
          "   hello",
          "  hello  world  ",
          "hello\nworld\n\nhello",
          "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x8C\x8D \xF0\x9D\x84\x9E",
          std::string("\x80\x81\xFE\xFF", 4),
          std::string("abc\x80" "def\xFF", 8),
      };
      for (const std::string& c : synth_cases) {
        check::require(tok_arr.encode(c) == tok_str.encode(c),
                       "string merges and 2-element array merges must produce identical ids");
      }

      run_concurrent_encode_check(tok_arr, synth_cases);
    }

    {
      const fs::path nobos_dir = root.dir / "sp_no_bos";
      check::write_text(nobos_dir / "tokenizer.json", build_synthetic_gemma_json(true, false).dump());
      check::write_text(nobos_dir / "tokenizer_config.json", R"({"add_bos_token": false, "bos_token": "<bos>"})");
      const Tokenizer tok_nobos(nobos_dir);
      check::require(!tok_nobos.config().add_bos_token, "add_bos_token=false must suppress BOS even when <bos> exists");
      check::require(tok_nobos.config().bos_id == std::optional<std::int32_t>(2), "bos_id must still resolve");
      expect_ids(tok_nobos, "no-bos empty", "", {});
      expect_ids(tok_nobos, "no-bos hello world", "hello world", {344, 349});
      expect_ids(tok_nobos, "no-bos inline special", "<bos>hello<eos>", {2, 344, 1});

      const fs::path cfg_bos_dir = root.dir / "sp_cfg_bos";
      check::write_text(cfg_bos_dir / "tokenizer.json", build_synthetic_gemma_json(true, false).dump());
      check::write_text(cfg_bos_dir / "tokenizer_config.json", R"({"add_bos_token": true, "bos_token": "<bos>"})");
      const Tokenizer tok_cfg_bos(cfg_bos_dir);
      check::require(tok_cfg_bos.config().add_bos_token, "tokenizer_config add_bos_token=true must enable BOS");
      expect_ids(tok_cfg_bos, "cfg-bos hello", "hello", {2, 344});

      const fs::path nfc_dir = root.dir / "sp_nfc";
      check::write_text(nfc_dir / "tokenizer.json", build_synthetic_gemma_json(true, false, true).dump());
      const Tokenizer tok_nfc(nfc_dir);
      expect_ids(tok_nfc, "sp nfc compose", "e\xCC\x81", {371});

      const fs::path first_dir = root.dir / "sp_prepend_first";
      nlohmann::json first_json = build_synthetic_gemma_json(true, false);
      first_json["normalizer"] = nullptr;
      first_json["pre_tokenizer"] = {
          {"type", "Metaspace"}, {"replacement", "\xE2\x96\x81"}, {"prepend_scheme", "first"}};
      check::write_text(first_dir / "tokenizer.json", first_json.dump());
      check::write_text(
          first_dir / "tokenizer_config.json",
          R"({"add_bos_token":false,"added_tokens_decoder":{"12abc":{"content":"<bad_id>","special":true},"399":{"content":"<ok_id>","special":true}}})");
      const Tokenizer tok_first(first_dir);
      expect_ids(tok_first, "prepend_first chunk0 only", "world<eos>world", {349, 1, 353});
      check::require(!tok_first.find_special_id("<bad_id>").has_value(),
                     "malformed added_tokens_decoder key '12abc' must be rejected cleanly");
      check::require(tok_first.find_special_id("<ok_id>") == std::optional<std::int32_t>(399),
                     "valid added_tokens_decoder key '399' must still parse");
    }

    {
      const fs::path bad_type = root.dir / "bad_unigram";
      check::write_text(bad_type / "tokenizer.json", R"({"model":{"type":"Unigram","vocab":{"a":0}}})");
      check::require(!check::error_of([&] { Tokenizer t(bad_type); }).empty(),
                     "non-BPE model.type must throw");

      const fs::path bad_json = root.dir / "bad_json";
      check::write_text(bad_json / "tokenizer.json", "{not valid json");
      check::require(!check::error_of([&] { Tokenizer t(bad_json); }).empty(),
                     "malformed tokenizer.json must throw");

      const fs::path bad_nested_merge = root.dir / "bad_nested_merge";
      check::write_text(bad_nested_merge / "tokenizer.json",
                        R"({"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a",["b"]]]}})");
      check::require(!check::error_of([&] { Tokenizer t(bad_nested_merge); }).empty(),
                     "nested array inside merge pair must throw");

      const fs::path gpt2_dir = root.dir / "gpt2_json";
      nlohmann::json gpt2_vocab = nlohmann::json::object();
      int next_id = 0;
      int extra = 0;
      for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::uint32_t cp = direct ? std::uint32_t(b) : std::uint32_t(256 + extra++);
        std::string sym;
        if (cp < 0x80) {
          sym.push_back(static_cast<char>(cp));
        } else {
          sym.push_back(static_cast<char>(0xC0 | (cp >> 6)));
          sym.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        gpt2_vocab[sym] = next_id++;
      }
      gpt2_vocab["hi"] = next_id++;
      const nlohmann::json gpt2_json = {
          {"version", "1.0"},
          {"added_tokens", nlohmann::json::array()},
          {"normalizer", nullptr},
          {"pre_tokenizer",
           {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", true}}},
          {"post_processor", nullptr},
          {"model",
           {{"type", "BPE"},
            {"byte_fallback", false},
            {"ignore_merges", false},
            {"vocab", gpt2_vocab},
            {"merges", nlohmann::json::array({"h i"})}}},
      };
      check::write_text(gpt2_dir / "tokenizer.json", gpt2_json.dump());
      const Tokenizer gpt2_tok(gpt2_dir);
      check::require(gpt2_tok.config().pre_tokenizer == PreTokenizer::gpt2_bpe,
                     "gpt2 tokenizer.json must probe gpt2_bpe");
      check::require(!gpt2_tok.config().byte_fallback && !gpt2_tok.config().add_bos_token,
                     "gpt2 tokenizer.json must not enable byte_fallback or add_bos_token");
      expect_ids(gpt2_tok, "gpt2 empty", "", {});
      expect_ids(gpt2_tok, "gpt2 hi", "hi", {256});
    }

    const fs::path t5_dir = find_t5gemma_dir();
    if (!t5_dir.empty()) {
      const Tokenizer tok(t5_dir);
      check::require(tok.config().pre_tokenizer == PreTokenizer::sentencepiece_bpe,
                     "t5gemma pre_tokenizer must be sentencepiece_bpe");
      check::require(tok.config().byte_fallback, "t5gemma byte_fallback must be true");
      check::require(!tok.config().add_bos_token, "t5gemma add_bos_token must be false");
      check::require(tok.config().bos_id == std::optional<std::int32_t>(2), "t5gemma bos_id must be 2");
      check::require(tok.config().eos_id == std::optional<std::int32_t>(1), "t5gemma eos_id must be 1");
      check::require(tok.special_id("<pad>") == 0 && tok.special_id("<eos>") == 1 && tok.special_id("<bos>") == 2 &&
                         tok.special_id("<unk>") == 3 && tok.special_id("<start_of_turn>") == 106 &&
                         tok.special_id("<end_of_turn>") == 107,
                     "t5gemma special token ids mismatch");

      expect_ids(tok, "t5gemma empty", "", {});
      expect_ids(tok, "t5gemma hello comma", "Hello, world!", {4521, 235269, 2134, 235341});
      expect_ids(tok, "t5gemma multiple spaces", "  leading and   multiple   spaces  ",
                 {139, 26650, 578, 140, 38571, 140, 46633, 139});
      expect_ids(tok, "t5gemma crlf tab", "line1\nline2\tTabbed\r\nCRLF",
                 {703, 235274, 108, 703, 235284, 226, 154838, 235316, 108, 4531, 37849});
      expect_ids(tok, "t5gemma tabs spaces", "a\t\tb   c", {235250, 255969, 235268, 140, 235260});
      expect_ids(tok, "t5gemma accents punct",
                 "caf\xC3\xA9 na\xC3\xAFve r\xC3\xA9sum\xC3\xA9 \xE2\x80\x94 \xC2\xAB" "ciao\xC2\xBB 100% $42.50",
                 {81453, 155245, 96537, 2062, 2312, 69551, 235481, 235248, 235274, 235276, 235276, 235358, 697,
                  235310, 235284, 235265, 235308, 235276});
      expect_ids(tok, "t5gemma cjk ko emoji",
                 "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88 "
                 "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4 \xF0\x9F\x8E\xAC\xF0\x9F\x94\xA5",
                 {62938, 73714, 114490, 236770, 235248, 244290, 237638});
      expect_ids(tok, "t5gemma gothic byte fallback", "\xF0\x90\x8D\x88", {457, 361, 358, 353});
      expect_ids(tok, "t5gemma bos hi eos", "<bos>hi<eos>", {2, 544, 1});
      expect_ids(tok, "t5gemma turn added tokens", "  <start_of_turn>user\nhello<end_of_turn>",
                 {139, 106, 1645, 108, 17534, 107});
      expect_ids(tok, "t5gemma invalid utf8", std::string_view("\x80\x81\xFE\xFF", 4), {345, 346, 471, 472});

      std::string long_prompt;
      long_prompt.reserve(25000);
      for (int i = 0; i < 400; ++i) {
        long_prompt += "A cinematic shot of a golden retriever running on a sunlit beach. ";
      }
      const auto full = tok.encode(long_prompt);
      const auto trunc = tok.encode(long_prompt, 4096);
      check::require(full.size() > 4096, "t5gemma long prompt must exceed 4096 tokens");
      check::require(trunc.size() == 4096, "t5gemma truncation must yield 4096 tokens");
      check::require(std::equal(trunc.begin(), trunc.end(), full.begin()),
                     "t5gemma truncated tokens must equal prefix of full tokens");

      run_concurrent_encode_check(tok, build_200_prompts());
      std::printf("tokenizer_gemma: verified real t5gemma tokenizer at %s (200 prompts x 8 threads)\n",
                  t5_dir.string().c_str());
    }
  });
}
