#include "common/test_support.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/tokens.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::string format_ids(const std::vector<std::int32_t>& ids) {
  std::string s = "[";
  for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 12); ++i) {
    if (i) s += ", ";
    s += std::to_string(ids[i]);
  }
  if (ids.size() > 12) s += ", ...";
  return s + "] (len " + std::to_string(ids.size()) + ")";
}

void check_case(const seppia::text::Tokenizer& tok, const std::string& label, const std::string& text,
                const std::vector<std::int32_t>& want) {
  const std::vector<std::int32_t> got = tok.encode(text, true);
  check::require(got == want, label + ": got " + format_ids(got) + " != want " + format_ids(want));
}

std::string read_text_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  check::require(bool(in), "missing " + p.string());
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string build_qwen35_tokenizer_json() {
  auto utf8_cp = [](std::int32_t cp) {
    std::string out;
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::array<std::string, 256> b2s;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2s[static_cast<std::size_t>(b)] = utf8_cp(visible ? b : next_cp++);
  }
  nlohmann::json vocab = nlohmann::json::object();
  for (int b = 0; b < 256; ++b) vocab[b2s[static_cast<std::size_t>(b)]] = b;
  const std::string nl = b2s[static_cast<std::size_t>('\n')];
  vocab["Us"] = 256;
  vocab["er"] = 257;
  vocab["User"] = 258;
  vocab[b2s[' '] + "P"] = 259;
  vocab[nl + "a"] = 260;

  nlohmann::json doc = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 261}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 262}, {"content", "<|im_end|>"}, {"special", true}},
           {{"id", 263}, {"content", "<|vision_start|>"}, {"special", true}},
           {{"id", 264}, {"content", "<|vision_end|>"}, {"special", true}},
       })},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model",
       {{"type", "BPE"},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges",
         nlohmann::json::array({
             nlohmann::json::array({"U", "s"}),
             nlohmann::json::array({"e", "r"}),
             nlohmann::json::array({"Us", "er"}),
             nlohmann::json::array({b2s[' '], "P"}),
             nlohmann::json::array({nl, "a"}),
         })}}},
  };
  return doc.dump();
}

void test_qwen35_from_json_and_encode_parts() {
  const std::string json_str = build_qwen35_tokenizer_json();
  constexpr std::array<std::pair<std::string_view, std::int32_t>, 1> k_extra = {{{"<|custom_tag|>", 265}}};
  const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(json_str, k_extra);
  check::require(tok.split_rule() == seppia::text::Tokenizer::SplitRule::cl100k_digit1,
                 "Qwen3.5 from_json must detect cl100k_digit1 split rule");
  check::require(tela::text_encoder::require_token_id(tok, "<|im_start|>") == 261, "im_start id mismatch");
  check::require(tela::text_encoder::require_token_id(tok, "<|custom_tag|>") == 265, "extra_added id mismatch");

  const std::vector<std::int32_t> tagged = tok.encode("<|im_start|>User Prompt:\na<|im_end|>", true);
  check::require(!tagged.empty() && tagged.front() == 261 && tagged.back() == 262,
                 "from_json encode must delimit special tokens");
  check::require(tok.decode(tagged) == "<|im_start|>User Prompt:\na<|im_end|>", "from_json decode roundtrip mismatch");

  std::vector<std::int32_t> part_ids;
  const std::array<seppia::text::TextPart, 3> parts = {{
      {"User Prompt:\n", false},
      {"<|im_start|>alpha", true},
      {"<|im_end|>", false},
  }};
  tok.encode_parts(parts, part_ids);
  const std::vector<std::int32_t> prefix_ids = tok.encode("User Prompt:\n", true);
  const std::vector<std::int32_t> literal_ids = tok.encode("<|im_start|>alpha", false);
  const std::vector<std::int32_t> suffix_ids = tok.encode("<|im_end|>", true);
  std::vector<std::int32_t> want;
  want.insert(want.end(), prefix_ids.begin(), prefix_ids.end());
  want.insert(want.end(), literal_ids.begin(), literal_ids.end());
  want.insert(want.end(), suffix_ids.begin(), suffix_ids.end());
  check::require(part_ids == want, "encode_parts User Prompt:\\n split + literal isolation mismatch");
  check::require(std::find(part_ids.begin(), part_ids.end(), 261) == part_ids.end(),
                 "is_literal=true part must not tokenize <|im_start|> as special id");
  check::require(part_ids.back() == 262, "non-literal trailing <|im_end|> must tokenize as special id");

  const check::ScratchDir scratch("qwen35_tok_json");
  const std::filesystem::path tok_json_path = scratch.dir / "tokenizer.json";
  {
    std::ofstream out(tok_json_path, std::ios::binary);
    out << json_str;
  }
  const seppia::text::Tokenizer from_dir = tela::text_encoder::load_tokenizer_dir(scratch.dir, k_extra);
  check::require(from_dir.encode("<|im_start|>User Prompt:\na<|im_end|>", true) == tagged,
                 "load_tokenizer_dir(tokenizer.json) must match Tokenizer::from_json");
  const seppia::text::Tokenizer from_file = tela::text_encoder::load_tokenizer_dir(tok_json_path, k_extra);
  check::require(from_file.encode("<|im_start|>User Prompt:\na<|im_end|>", true) == tagged,
                 "load_tokenizer_dir(file) must match Tokenizer::from_json");
}

void test_from_vocab_merges_and_mt(const std::filesystem::path& asset_dir) {
  const std::string vocab = read_text_file(asset_dir / "vocab.json");
  const std::string merges = read_text_file(asset_dir / "merges.txt");
  const std::string cfg = read_text_file(asset_dir / "tokenizer_config.json");
  const auto h3_tokens = tela::model::prompt_format::added_tokens();
  const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_vocab_merges(vocab, merges, cfg, h3_tokens);
  const seppia::text::Tokenizer via_dir = tela::text_encoder::load_tokenizer_dir(asset_dir, h3_tokens);

  const std::string prompt_header = "User Prompt:\n";
  const std::string body = "<d>[English] Twelve threads racing on a shared BPE tokenizer 1234567890!</d> ";
  std::string long_text = prompt_header;
  long_text.reserve(prompt_header.size() + body.size() * 200);
  for (int i = 0; i < 200; ++i) long_text += body;

  const std::vector<std::int32_t> want_short = via_dir.encode(body, true);
  const std::vector<std::int32_t> want_long = via_dir.encode(long_text, true);
  check::require(tok.encode(body, true) == want_short, "from_vocab_merges short encode mismatch");
  check::require(tok.encode(long_text, true) == want_long, "from_vocab_merges long encode mismatch");

  std::vector<std::int32_t> parts_out;
  const std::array<seppia::text::TextPart, 2> split_parts = {{
      {prompt_header, false},
      {body, false},
  }};
  tok.encode_parts(split_parts, parts_out);
  std::vector<std::int32_t> want_parts = tok.encode(prompt_header, true);
  want_parts.insert(want_parts.end(), want_short.begin(), want_short.end());
  check::require(parts_out == want_parts, "qwen2 encode_parts User Prompt:\\n boundary mismatch");

  constexpr int k_threads = 12;
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      for (int iter = 0; iter < 16; ++iter) {
        const auto got_short = tok.encode(body, true);
        if (got_short != want_short) failures.fetch_add(1, std::memory_order_relaxed);
        if ((iter + t) % 4 == 0) {
          const auto got_long = tok.encode(long_text, true);
          if (got_long != want_long) failures.fetch_add(1, std::memory_order_relaxed);
        }
        std::vector<std::int32_t> got_parts;
        tok.encode_parts(split_parts, got_parts);
        if (got_parts != want_parts) failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) w.join();
  check::require(failures.load() == 0, "12-thread concurrent Tokenizer::encode/encode_parts produced mismatch");
}

}

int main() {
  return check::run("text_encoder_tokenizer", [] {
    test_qwen35_from_json_and_encode_parts();

    const std::filesystem::path asset_dir = check::repo("native/assets/qwen2-tokenizer");
    test_from_vocab_merges_and_mt(asset_dir);

    {
      const seppia::text::Tokenizer base_tok = tela::text_encoder::load_tokenizer_dir(asset_dir);
      const auto h3_tokens = tela::model::prompt_format::added_tokens();
      check::require(h3_tokens.size() == 7, "H3 prompt_format::added_tokens must return 7 tokens");
      const seppia::text::Tokenizer h3_tok = tela::text_encoder::load_tokenizer_dir(asset_dir, h3_tokens);

      check::require(tela::text_encoder::require_token_id(base_tok, "<|vision_start|>") == 151652,
                     "special_id <|vision_start|> mismatch");
      check::require(tela::text_encoder::require_token_id(base_tok, "<|vision_end|>") == 151653,
                     "special_id <|vision_end|> mismatch");
      check::require(tela::text_encoder::require_token_id(base_tok, "<|image_pad|>") == 151655,
                     "special_id <|image_pad|> mismatch");
      check::require(tela::text_encoder::require_token_id(base_tok, "<|im_start|>") == 151644,
                     "special_id <|im_start|> mismatch");
      check::require(!base_tok.token_id("<|does_not_exist|>").has_value(),
                     "missing special token must return nullopt");
      check::require(!check::error_of([&] {
                       (void)tela::text_encoder::require_token_id(base_tok, "<|does_not_exist|>");
                     }).empty(),
                     "missing require_token_id must throw");
      check::require(!base_tok.token_id("<d>").has_value(), "base Tokenizer must not define H3 <d>");
      check::require(base_tok.encode("<d>", true) != std::vector<std::int32_t>{151669},
                     "base Tokenizer must not hardcode H3 added tokens");
      for (const auto& [text, id] : h3_tokens) {
        check::require(tela::text_encoder::require_token_id(h3_tok, text) == id,
                       "special_id mismatch for " + std::string(text));
        check::require(h3_tok.encode(text, true) == std::vector<std::int32_t>{id},
                       "added_tokens encode mismatch for " + std::string(text));
      }

      check::require(h3_tok.encode("", true).empty(), "empty string encodes to empty ids");
      const auto hello = h3_tok.encode("Hello, world!", true);
      check::require(hello.size() >= 3 && hello == h3_tok.encode("Hello, world!", true),
                     "BPE encoding must be non-empty and deterministic");
      const auto dialog = h3_tok.encode("<d>[English] Hello world!</d>", true);
      const std::int32_t d_open = tela::text_encoder::require_token_id(h3_tok, "<d>");
      const std::int32_t d_close = tela::text_encoder::require_token_id(h3_tok, "</d>");
      check::require(dialog.size() >= 4 && dialog.front() == d_open && dialog.back() == d_close,
                     "H3 dialog special tokens must delimit BPE content");
      const auto fffd_ids = h3_tok.encode("\xef\xbf\xbd", true);
      check::require(!fffd_ids.empty(), "U+FFFD must encode to non-empty token sequence");
      const std::pair<const char*, std::string> multilingual_dialogs[] = {
          {"english", "(S1) says: <d>[English] Hello world! \"How are you?\"</d>"},
          {"chinese",
           "(S1) \xe7\xac\x91\xe7\x9d\x80\xe8\xaf\xb4\xef\xbc\x9a<d>[Chinese] "
           "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81"
           "\xe2\x80\x9c\xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe7\x9c\x9f\xe5\xa5\xbd\xef\xbc\x8c"
           "\xe6\x88\x91\xe4\xbb\xac\xe5\x8e\xbb\xe6\x95\xa3\xe6\xad\xa5\xe5\x90\xa7\xe3\x80\x82\xe2\x80\x9d</d>"},
          {"japanese",
           "(S1) says: <d>[Japanese] \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe4\xb8\x96\xe7\x95\x8c"
           "\xef\xbc\x81\xe3\x80\x8c\xe5\x85\x83\xe6\xb0\x97\xe3\x81\xa7\xe3\x81\x99\xe3\x81\x8b\xef\xbc\x9f\xe3\x80\x8d</d>"},
          {"korean",
           "(S1) says: <d>[Korean] \xec\x95\x88\xeb\x85\x95\xed\x95\x98\xec\x84\xb8\xec\x9a\x94 \xec\x84\xb8\xea\xb3\x84! "
           "\xe2\x80\x9c\xec\x98\xa4\xeb\x8a\x98 \xeb\x82\xa0\xec\x94\xa8\xea\xb0\x80 \xec\xa2\x8b\xeb\x84\xa4\xec\x9a\x94.\xe2\x80\x9d</d>"},
          {"latin_accents",
           "(S1) says: <d>[Italian] Caff\xc3\xa8, perch\xc3\xa9, pi\xc3\xb9, \xc3\xa0\xc3\xa8\xc3\xa9\xc3\xac\xc3\xb2\xc3\xb9"
           " \xc3\xb1 \xc3\xa7 \xc3\xbc \xe2\x80\x94 cos\xc3\xac!</d>"},
          {"russian",
           "(S1) says: <d>[Russian] \xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82, \xd0\xbc\xd0\xb8\xd1\x80! "
           "\xc2\xab\xd0\x9a\xd0\xb0\xd0\xba \xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x81\xd0\xb5\xd0\xb3\xd0\xbe\xd0\xb4\xd0\xbd\xd1\x8f?\xc2\xbb</d>"},
          {"arabic",
           "(S1) says: <d>[Arabic] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 \xd8\xa8\xd8\xa7\xd9\x84\xd8\xb9\xd8\xa7\xd9\x84\xd9\x85! "
           "\xd9\x83\xd9\x8a\xd9\x81 \xd8\xad\xd8\xa7\xd9\x84\xd9\x83 \xd8\xa7\xd9\x84\xd9\x8a\xd9\x88\xd9\x85\xd8\x9f</d>"},
          {"hindi",
           "(S1) says: <d>[Hindi] \xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87 "
           "\xe0\xa4\xa6\xe0\xa5\x81\xe0\xa4\xa8\xe0\xa4\xbf\xe0\xa4\xaf\xe0\xa4\xbe! "
           "\xe0\xa4\x86\xe0\xa4\x9c \xe0\xa4\xae\xe0\xa5\x8c\xe0\xa4\xb8\xe0\xa4\xae \xe0\xa4\x85\xe0\xa4\x9a\xe0\xa5\x8d\xe0\xa4\x9b\xe0\xa4\xbe \xe0\xa4\xb9\xe0\xa5\x88\xe0\xa5\xa4</d>"},
      };
      for (const auto& [lang, text] : multilingual_dialogs) {
        const auto ids = h3_tok.encode(text, true);
        const auto open_it = std::find(ids.begin(), ids.end(), d_open);
        const auto close_it = std::find(ids.begin(), ids.end(), d_close);
        check::require(open_it != ids.end() && close_it != ids.end() && close_it > open_it + 3 &&
                           ids.back() == d_close && ids == h3_tok.encode(text, true),
                       std::string(lang) + " dialogue must preserve <d>...</d> boundaries");
        check::require(std::search(ids.begin(), ids.end(), fffd_ids.begin(), fffd_ids.end()) == ids.end(),
                       std::string(lang) + " valid UTF-8 dialogue must not produce U+FFFD replacement tokens");
        tela::text_encoder::Clip clip;
        clip.prompt = text;
        const tela::text_encoder::Tokens fmt =
            tela::model::prompt_format::format_clip(h3_tok, clip, tela::text_encoder::Config{}, 0, 0.f);
        check::require(fmt.ids == ids, std::string(lang) + " prompt_format::format_clip must preserve dialogue tokens");
      }
      const auto utf8_ids = h3_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac", true);
      check::require(utf8_ids.size() >= 4 &&
                         utf8_ids == base_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac", true),
                     "UTF-8 multibyte text encodes consistently");
      const std::string err = check::error_of(
          [&] { (void)tela::text_encoder::load_tokenizer_dir(check::repo("native/assets/does-not-exist")); });
      check::require(!err.empty(), "missing tokenizer directory did not throw");
    }

    const std::filesystem::path golden_path = check::repo("results/R3-TE/tokenizer-goldens.json");
    if (std::filesystem::exists(golden_path)) {
      std::ifstream in(golden_path);
      check::require(bool(in), "missing " + golden_path.string());
      const auto goldens = nlohmann::json::parse(in);

      const std::string crush_text = goldens.at("eval_prompts").at("crush-prompt.txt").at("text").get<std::string>();
      const auto crush_want =
          goldens.at("eval_prompts").at("crush-prompt.txt").at("ids").get<std::vector<std::int32_t>>();

      const auto t0 = std::chrono::steady_clock::now();
      const seppia::text::Tokenizer tok =
          tela::text_encoder::load_tokenizer_dir(asset_dir, tela::model::prompt_format::added_tokens());
      const auto t1 = std::chrono::steady_clock::now();
      const std::vector<std::int32_t> crush_got = tok.encode(crush_text, true);
      const auto t2 = std::chrono::steady_clock::now();
      const double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::printf("text_encoder_tokenizer: open=%.2f ms, encode(crush)=%.2f ms, total=%.2f ms\n", open_ms, encode_ms,
                  open_ms + encode_ms);
      check::require(crush_got == crush_want, "crush-prompt.txt: ids differ from reference");

      for (const auto& [name, entry] : goldens.at("eval_prompts").items()) {
        check_case(tok, "eval/" + name, entry.at("text").get<std::string>(),
                   entry.at("ids").get<std::vector<std::int32_t>>());
      }
      for (const auto& entry : goldens.at("h3_labels")) {
        const std::string text = entry.at("text").get<std::string>();
        check_case(tok, "label/" + text, text, entry.at("ids").get<std::vector<std::int32_t>>());
      }
      const auto& stress = goldens.at("stress");
      check::require(stress.size() >= 300, "expected >= 300 stress strings, got " + std::to_string(stress.size()));
      for (std::size_t i = 0; i < stress.size(); ++i) {
        check_case(tok, "stress[" + std::to_string(i) + "]", stress[i].at("text").get<std::string>(),
                   stress[i].at("ids").get<std::vector<std::int32_t>>());
      }
      std::printf("text_encoder_tokenizer: %zu eval, %zu labels, %zu stress all exact\n",
                  goldens.at("eval_prompts").size(), goldens.at("h3_labels").size(), stress.size());
    }
  });
}
