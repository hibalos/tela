#include "common/test_support.h"
#include "models/h3/prompt_format.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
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

void check_case(const tela::text::Tokenizer& tok, const std::string& label, const std::string& text,
                const std::vector<std::int32_t>& want) {
  const std::vector<std::int32_t> got = tok.encode(text);
  check::require(got == want, label + ": got " + format_ids(got) + " != want " + format_ids(want));
}

}

int main() {
  return check::run("text_encoder_tokenizer", [] {
    const std::filesystem::path asset_dir = check::repo("native/assets/qwen2-tokenizer");
    {
      const tela::text::Tokenizer base_tok(asset_dir);
      const auto h3_tokens = tela::model::prompt_format::added_tokens();
      check::require(h3_tokens.size() == 7, "H3 prompt_format::added_tokens must return 7 tokens");
      const tela::text::Tokenizer h3_tok(asset_dir, h3_tokens);

      check::require(base_tok.special_id("<|vision_start|>") == 151652, "special_id <|vision_start|> mismatch");
      check::require(base_tok.special_id("<|vision_end|>") == 151653, "special_id <|vision_end|> mismatch");
      check::require(base_tok.special_id("<|image_pad|>") == 151655, "special_id <|image_pad|> mismatch");
      check::require(base_tok.special_id("<|im_start|>") == 151644, "special_id <|im_start|> mismatch");
      check::require(!base_tok.find_special_id("<|does_not_exist|>").has_value(), "missing special token must return nullopt");
      check::require(!check::error_of([&] { (void)base_tok.special_id("<|does_not_exist|>"); }).empty(),
                     "missing special_id must throw");
      check::require(!base_tok.find_special_id("<d>").has_value(), "base Tokenizer must not define H3 <d>");
      check::require(base_tok.encode("<d>") != std::vector<std::int32_t>{151669},
                     "base Tokenizer must not hardcode H3 added tokens");
      for (const auto& [text, id] : h3_tokens) {
        check::require(h3_tok.special_id(text) == id, "special_id mismatch for " + std::string(text));
        check::require(h3_tok.encode(text) == std::vector<std::int32_t>{id},
                       "added_tokens encode mismatch for " + std::string(text));
      }

      check::require(h3_tok.encode("").empty(), "empty string encodes to empty ids");
      const auto hello = h3_tok.encode("Hello, world!");
      check::require(hello.size() >= 3 && hello == h3_tok.encode("Hello, world!"),
                     "BPE encoding must be non-empty and deterministic");
      const auto dialog = h3_tok.encode("<d>[English] Hello world!</d>");
      check::require(dialog.size() >= 4 && dialog.front() == h3_tok.special_id("<d>") &&
                         dialog.back() == h3_tok.special_id("</d>"),
                     "H3 dialog special tokens must delimit BPE content");
      const std::int32_t d_open = h3_tok.special_id("<d>");
      const std::int32_t d_close = h3_tok.special_id("</d>");
      const auto fffd_ids = h3_tok.encode("\xef\xbf\xbd");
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
        const auto ids = h3_tok.encode(text);
        const auto open_it = std::find(ids.begin(), ids.end(), d_open);
        const auto close_it = std::find(ids.begin(), ids.end(), d_close);
        check::require(open_it != ids.end() && close_it != ids.end() && close_it > open_it + 3 &&
                           ids.back() == d_close && ids == h3_tok.encode(text),
                       std::string(lang) + " dialogue must preserve <d>...</d> boundaries");
        check::require(std::search(ids.begin(), ids.end(), fffd_ids.begin(), fffd_ids.end()) == ids.end(),
                       std::string(lang) + " valid UTF-8 dialogue must not produce U+FFFD replacement tokens");
        tela::text_encoder::Clip clip;
        clip.prompt = text;
        const tela::text_encoder::Tokens fmt =
            tela::model::prompt_format::format_clip(h3_tok, clip, tela::text_encoder::Config{}, 0, 0.f);
        check::require(fmt.ids == ids, std::string(lang) + " prompt_format::format_clip must preserve dialogue tokens");
      }
      const auto utf8_ids = h3_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac");
      check::require(utf8_ids.size() >= 4 && utf8_ids == base_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac"),
                     "UTF-8 multibyte text encodes consistently");
      const std::string err =
          check::error_of([&] { tela::text::Tokenizer bad(check::repo("native/assets/does-not-exist")); });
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
      const tela::text::Tokenizer tok(asset_dir, tela::model::prompt_format::added_tokens());
      const auto t1 = std::chrono::steady_clock::now();
      const std::vector<std::int32_t> crush_got = tok.encode(crush_text);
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
