#include "text/detail.h"

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
namespace tela::text::detail {
namespace {
constexpr std::string_view k_o200k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_contraction_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_cjk_num_stage0_pattern = "\\p{N}{1,3}";

constexpr std::string_view k_tekken_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("tokenizer: cannot open " + parse::utf8_from_path(path));
  const std::streamsize size = in.tellg();
  std::string out(static_cast<std::size_t>(std::max<std::streamsize>(size, 0)), '\0');
  in.seekg(0);
  if (size > 0 && !in.read(out.data(), size)) throw std::runtime_error("tokenizer: failed reading " + parse::utf8_from_path(path));
  return out;
}

template <class IntT>
bool insert_vocab_id(StringIdMap& vocab, std::int32_t& max_id, std::string& key, IntT val) {
  if constexpr (std::is_signed_v<IntT>) { if (val < 0 || val >= k_max_vocab_id) return false; }
  else if (val >= static_cast<IntT>(k_max_vocab_id)) return false;
  const auto id = static_cast<std::int32_t>(val);
  vocab.emplace(std::move(key), id);
  max_id = std::max(max_id, id);
  return true;
}

struct VocabSax : nlohmann::json::json_sax_t {
  StringIdMap& vocab;
  std::int32_t& max_id;
  int depth = 0;
  std::string current_key;

  VocabSax(StringIdMap& v, std::int32_t& m) : vocab(v), max_id(m) {}
  bool null() override { return false; }
  bool boolean(bool) override { return false; }
  bool number_integer(number_integer_t val) override { return depth == 1 && insert_vocab_id(vocab, max_id, current_key, val); }
  bool number_unsigned(number_unsigned_t val) override { return depth == 1 && insert_vocab_id(vocab, max_id, current_key, val); }
  bool number_float(number_float_t, const string_t&) override { return false; }
  bool string(string_t&) override { return false; }
  bool binary(binary_t&) override { return false; }
  bool start_object(std::size_t) override { return ++depth == 1; }
  bool end_object() override { return --depth >= 0; }
  bool start_array(std::size_t) override { return false; }
  bool end_array() override { return false; }
  bool key(string_t& val) override { current_key = std::move(val); return true; }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};
struct DomCapture {
  nlohmann::json root;
  std::vector<nlohmann::json*> stack;
  std::string pending_key;
  bool active = false;

  void begin() { root = nullptr; stack.clear(); pending_key.clear(); active = true; }
  nlohmann::json* slot() {
    if (stack.empty()) return &root;
    nlohmann::json* top = stack.back();
    if (top->is_array()) { top->emplace_back(); return &top->back(); }
    return &(*top)[std::move(pending_key)];
  }
  bool value(nlohmann::json v) { *slot() = std::move(v); if (stack.empty()) active = false; return true; }
  bool open(nlohmann::json container) { nlohmann::json* s = slot(); *s = std::move(container); stack.push_back(s); return true; }
  bool close() { if (stack.empty()) return false; stack.pop_back(); if (stack.empty()) active = false; return true; }
  bool key(std::string& k) { pending_key = std::move(k); return true; }
};
struct UnifiedJsonSax : nlohmann::json::json_sax_t {
  StringIdMap& vocab;
  std::int32_t& max_id;
  std::vector<std::pair<std::string, std::string>> raw_merges;
  DomCapture added_cap, normalizer_cap, pre_cap, post_cap;
  DomCapture* active_cap = nullptr;
  std::string model_type, unk_token, error;
  bool byte_fallback = false, fuse_unk = false, ignore_merges = false;
  int depth = 0;
  bool in_model = false, in_vocab = false, in_merges = false, in_merge_pair = false;
  std::string top_key, model_key, vocab_key;
  std::vector<std::string> pair_elems;

  UnifiedJsonSax(StringIdMap& v, std::int32_t& m) : vocab(v), max_id(m) {}
  bool finish_cap(bool ok) { if (active_cap && !active_cap->active) active_cap = nullptr; return ok; }
  bool fail(const char* msg) { error = msg; return false; }

  bool null() override {
    return active_cap ? finish_cap(active_cap->value(nullptr))
                      : ((depth == 0 || in_vocab || in_merges || in_merge_pair) ? fail("unexpected null") : true);
  }
  bool boolean(bool val) override {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 0 || in_vocab || in_merges || in_merge_pair) return fail("unexpected boolean");
    if (depth == 2 && in_model) {
      if (model_key == "byte_fallback") byte_fallback = val;
      else if (model_key == "fuse_unk") fuse_unk = val;
      else if (model_key == "ignore_merges") ignore_merges = val;
    }
    return true;
  }
  template <class IntT>
  bool handle_int(IntT val) {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 3 && in_vocab) return insert_vocab_id(vocab, max_id, vocab_key, val) ? true : fail("vocab id out of range");
    return (depth == 0 || in_merges || in_merge_pair) ? fail("unexpected integer") : true;
  }
  bool number_integer(number_integer_t val) override { return handle_int(val); }
  bool number_unsigned(number_unsigned_t val) override { return handle_int(val); }
  bool number_float(number_float_t val, const string_t&) override {
    return active_cap ? finish_cap(active_cap->value(val))
                      : ((depth == 0 || in_vocab || in_merges || in_merge_pair) ? fail("unexpected float") : true);
  }
  bool string(string_t& val) override {
    if (active_cap) return finish_cap(active_cap->value(std::move(val)));
    if (depth == 0 || in_vocab) return fail("unexpected string");
    if (depth == 4 && in_merge_pair) {
      if (pair_elems.size() >= 2u) return fail("merge pair array has more than 2 elements");
      pair_elems.push_back(std::move(val));
    } else if (depth == 3 && in_merges) {
      const std::size_t sp = val.find(' ');
      if (sp == std::string::npos || sp == 0 || sp + 1 >= val.size()) return fail("malformed merge string");
      raw_merges.emplace_back(val.substr(0, sp), val.substr(sp + 1));
    } else if (depth == 2 && in_model) {
      if (model_key == "type") model_type = std::move(val);
      else if (model_key == "unk_token") unk_token = std::move(val);
    }
    return true;
  }
  bool binary(binary_t&) override { return false; }
  bool start_object(std::size_t) override {
    if (active_cap) return finish_cap(active_cap->open(nlohmann::json::object()));
    ++depth;
    if (depth == 2 && top_key == "model") in_model = true;
    else if (depth == 3 && in_model && model_key == "vocab") in_vocab = true;
    else if (in_vocab || in_merges || in_merge_pair) return fail("unexpected object");
    return true;
  }
  bool end_object() override {
    if (active_cap) return finish_cap(active_cap->close());
    if (depth == 3 && in_vocab) in_vocab = false;
    else if (depth == 2 && in_model) in_model = false;
    return --depth >= 0;
  }
  bool start_array(std::size_t) override {
    if (active_cap) return finish_cap(active_cap->open(nlohmann::json::array()));
    if (depth == 0 || in_vocab || in_merge_pair) return fail("unexpected array");
    ++depth;
    if (depth == 3 && in_model && model_key == "merges") in_merges = true;
    else if (depth == 4 && in_merges) { in_merge_pair = true; pair_elems.clear(); }
    return true;
  }
  bool end_array() override {
    if (active_cap) return finish_cap(active_cap->close());
    if (depth == 4 && in_merge_pair) {
      if (pair_elems.size() != 2u || pair_elems[0].empty() || pair_elems[1].empty()) return fail("malformed merge pair array");
      raw_merges.emplace_back(std::move(pair_elems[0]), std::move(pair_elems[1]));
      in_merge_pair = false;
    } else if (depth == 3 && in_merges) {
      in_merges = false;
    }
    return --depth >= 0;
  }
  bool key(string_t& val) override {
    if (active_cap) return active_cap->key(val);
    if (depth == 1) {
      top_key = std::move(val);
      if (top_key == "added_tokens") active_cap = &added_cap;
      else if (top_key == "normalizer") active_cap = &normalizer_cap;
      else if (top_key == "pre_tokenizer") active_cap = &pre_cap;
      else if (top_key == "post_processor") active_cap = &post_cap;
      if (active_cap) active_cap->begin();
    } else if (depth == 2 && in_model) model_key = std::move(val);
    else if (depth == 3 && in_vocab) vocab_key = std::move(val);
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};
using AddedMap = std::unordered_map<std::string, AddedToken, StringViewHash, std::equal_to<>>;
std::optional<std::string> read_token_name(const nlohmann::json& j, const char* key) {
  if (!j.is_object() || !j.contains(key) || j[key].is_null()) return std::nullopt;
  const auto& v = j[key];
  if (v.is_string()) return v.get<std::string>();
  if (v.is_object() && v.contains("content") && v["content"].is_string()) return v["content"].get<std::string>();
  return std::nullopt;
}

std::optional<std::int32_t> parse_token_id(std::string_view s) noexcept {
  if (s.empty()) return std::nullopt;
  std::int64_t v = 0;
  const char* end = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(s.data(), end, v);
  if (ec != std::errc{} || ptr != end || v < 0 || v >= k_max_vocab_id) return std::nullopt;
  return static_cast<std::int32_t>(v);
}

void collect_added_decoder(const nlohmann::json& cfg, AddedMap& added_map) {
  if (!cfg.is_object() || !cfg.contains("added_tokens_decoder") || !cfg["added_tokens_decoder"].is_object()) return;
  for (const auto& [id_str, entry] : cfg["added_tokens_decoder"].items()) {
    if (!entry.is_object() || !entry.contains("content") || !entry["content"].is_string()) continue;
    const auto id = parse_token_id(id_str);
    if (!id) continue;
    const std::string content = entry["content"].get<std::string>();
    if (content.empty()) continue;
    const bool special = entry.contains("special") && entry["special"].is_boolean() && entry["special"].get<bool>();
    added_map.try_emplace(content, AddedToken{*id, content, special});
  }
}

void finalize_added(LoadedSpec& spec, AddedMap& added_map,
                    std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  for (const auto& [tok, id] : extra_added) {
    if (!tok.empty() && id >= 0 && id < k_max_vocab_id) added_map.try_emplace(std::string(tok), AddedToken{id, std::string(tok), true});
  }
  spec.added_tokens.clear();
  spec.added_tokens.reserve(added_map.size());
  for (auto& [key, token] : added_map) { spec.max_id = std::max(spec.max_id, token.id); spec.added_tokens.push_back(std::move(token)); }
  std::sort(spec.added_tokens.begin(), spec.added_tokens.end(), [](const AddedToken& a, const AddedToken& b) {
    return a.content.size() != b.content.size() ? a.content.size() > b.content.size() : a.id < b.id;
  });
}

std::optional<std::int32_t> lookup_token_id(const LoadedSpec& spec, std::string_view token) noexcept {
  for (const AddedToken& t : spec.added_tokens) if (t.content == token) return t.id;
  const auto it = spec.vocab.find(token);
  return it != spec.vocab.end() ? std::optional<std::int32_t>(it->second) : std::nullopt;
}

void apply_config_specials(const nlohmann::json& cfg, LoadedSpec& spec, bool overwrite_add_bos) {
  if (!cfg.is_object()) return;
  if (!spec.config.bos_id) if (const auto tok = read_token_name(cfg, "bos_token")) spec.config.bos_id = lookup_token_id(spec, *tok);
  if (!spec.config.eos_id) if (const auto tok = read_token_name(cfg, "eos_token")) spec.config.eos_id = lookup_token_id(spec, *tok);
  if (cfg.contains("add_bos_token") && cfg["add_bos_token"].is_boolean()) {
    const bool val = cfg["add_bos_token"].get<bool>();
    if (overwrite_add_bos || val) spec.config.add_bos_token = val;
  }
}

void inspect_normalizer(const nlohmann::json& norm, LoadedSpec& spec) {
  if (!norm.is_object()) return;
  const std::string type = norm.value("type", std::string{});
  if (type == "Sequence" && norm.contains("normalizers") && norm["normalizers"].is_array()) {
    for (const auto& sub : norm["normalizers"]) inspect_normalizer(sub, spec);
    return;
  }
  if (type == "NFC") { spec.apply_nfc = true; return; }
  if (type == "Replace" && norm.contains("pattern") && norm["pattern"].is_object() &&
      norm["pattern"].value("String", std::string{}) == " " && norm.value("content", std::string{}) == k_metaspace) {
    spec.replace_space_with_metaspace = true;
    spec.config.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  } else if (type == "Prepend" && norm.value("prepend", std::string{}) == k_metaspace) {
    spec.prepend_metaspace = PrependMetaspace::always;
    spec.config.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  }
}

void inspect_pre_rule(const nlohmann::json& pre, LoadedSpec& spec) {
  if (!pre.is_object()) return;
  const std::string type = pre.value("type", std::string{});
  if (type == "Sequence" && pre.contains("pretokenizers") && pre["pretokenizers"].is_array()) {
    const auto& pts = pre["pretokenizers"];
    if (pts.size() == 4u && pts[0].is_object() && pts[0].value("type", std::string{}) == "Split" &&
        pts[0].contains("pattern") && pts[0]["pattern"].is_object() &&
        pts[0]["pattern"].value("Regex", std::string{}) == k_cjk_num_stage0_pattern) {
      spec.split_rule = SplitRule::cjk_numeric_v1;
    }
    for (const auto& sub : pts) inspect_pre_rule(sub, spec);
    return;
  }
  if (type == "Split" && pre.contains("pattern") && pre["pattern"].is_object()) {
    const auto& pat = pre["pattern"];
    if (pat.value("String", std::string{}) == " " &&
        pre.value("behavior", std::string{}) == "MergedWithPrevious" && !pre.value("invert", false)) {
      spec.config.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
      return;
    }
    if (pat.contains("Regex") && pat["Regex"].is_string()) {
      const std::string& regex = pat["Regex"].get_ref<const std::string&>();
      if (regex == k_o200k_split_pattern) spec.split_rule = SplitRule::gpt4_o200k;
      else if (regex == k_contraction_split_pattern) spec.split_rule = SplitRule::qwen2;
      else if (regex == k_tekken_split_pattern) spec.split_rule = SplitRule::tekken_v15;
    }
    return;
  }
  if (type == "Metaspace") {
    spec.replace_space_with_metaspace = true;
    const std::string scheme = pre.value("prepend_scheme", std::string("always"));
    spec.prepend_metaspace = (scheme == "never") ? PrependMetaspace::never
                             : (scheme == "first" ? PrependMetaspace::first : PrependMetaspace::always);
    spec.config.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  }
}

void inspect_post_rule(const nlohmann::json& post, LoadedSpec& spec) {
  if (!post.is_object()) return;
  const std::string type = post.value("type", std::string{});
  if (type == "Sequence" && post.contains("processors") && post["processors"].is_array()) {
    for (const auto& sub : post["processors"]) inspect_post_rule(sub, spec);
    return;
  }
  if (type == "TemplateProcessing" && post.contains("single") && post["single"].is_array() && !post["single"].empty()) {
    const auto& first = post["single"][0];
    if (!first.is_object() || !first.contains("SpecialToken") || !first["SpecialToken"].is_object()) return;
    const std::string key = first["SpecialToken"].value("id", std::string{});
    std::optional<std::int32_t> id;
    if (post.contains("special_tokens") && post["special_tokens"].is_object() && post["special_tokens"].contains(key)) {
      const auto& st = post["special_tokens"][key];
      if (st.is_object() && st.contains("ids") && st["ids"].is_array() && !st["ids"].empty() && st["ids"][0].is_number_integer()) {
        id = st["ids"][0].get<std::int32_t>();
      }
    }
    if (!id && !key.empty()) id = lookup_token_id(spec, key);
    if (id) { spec.config.bos_id = *id; spec.config.add_bos_token = true; }
  }
}

LoadedSpec parse_unified_json(std::string_view json_buf, const std::string& label, const nlohmann::json& sibling_cfg,
                              std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  LoadedSpec spec{};
  spec.vocab.reserve(300000);
  UnifiedJsonSax sax(spec.vocab, spec.max_id);
  if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0) {
    throw std::runtime_error("tokenizer: malformed tokenizer.json in " + label +
                             (sax.error.empty() ? "" : ": " + sax.error));
  }
  if (sax.model_type != "BPE") throw std::runtime_error("tokenizer: unsupported model.type '" + sax.model_type + "' in " + label);
  if (spec.vocab.empty()) throw std::runtime_error("tokenizer: empty vocab in " + label);

  spec.config.byte_fallback = sax.byte_fallback;
  spec.fuse_unk = sax.fuse_unk;
  spec.ignore_merges = sax.ignore_merges;
  if (!sax.unk_token.empty()) if (const auto it = spec.vocab.find(sax.unk_token); it != spec.vocab.end()) spec.unk_id = it->second;
  inspect_normalizer(sax.normalizer_cap.root, spec);
  inspect_pre_rule(sax.pre_cap.root, spec);

  AddedMap added_map;
  if (sax.added_cap.root.is_array()) {
    for (const auto& entry : sax.added_cap.root) {
      if (!entry.is_object() || !entry.contains("content") || !entry.contains("id") ||
          !entry["content"].is_string() || !entry["id"].is_number_integer()) continue;
      const std::int64_t id = entry["id"].get<std::int64_t>();
      if (id < 0 || id >= k_max_vocab_id) continue;
      const std::string content = entry["content"].get<std::string>();
      if (content.empty()) continue;
      const bool special = entry.contains("special") && entry["special"].is_boolean() && entry["special"].get<bool>();
      added_map.emplace(content, AddedToken{static_cast<std::int32_t>(id), content, special});
    }
  }
  collect_added_decoder(sibling_cfg, added_map);
  finalize_added(spec, added_map, extra_added);
  spec.raw_merges = std::move(sax.raw_merges);
  inspect_post_rule(sax.post_cap.root, spec);
  apply_config_specials(sibling_cfg, spec, false);

  if (spec.config.pre_tokenizer == PreTokenizer::sentencepiece_bpe) {
    if (!spec.config.bos_id) spec.config.bos_id = lookup_token_id(spec, "<bos>");
    if (!spec.config.eos_id) spec.config.eos_id = lookup_token_id(spec, "<eos>");
  }
  return spec;
}

LoadedSpec load_legacy_dir(const std::filesystem::path& dir,
                           std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  LoadedSpec spec{};
  spec.config.pre_tokenizer = PreTokenizer::gpt2_bpe;
  spec.split_rule = SplitRule::qwen2;
  spec.apply_nfc = true;
  spec.vocab.reserve(550000);
  const std::string vocab_buf = read_file(dir / "vocab.json");
  VocabSax sax(spec.vocab, spec.max_id);
  if (!nlohmann::json::sax_parse(vocab_buf, &sax) || sax.depth != 0) {
    throw std::runtime_error("tokenizer: malformed vocab.json in " + parse::utf8_from_path(dir));
  }
  spec.raw_merges.reserve(200000);
  const std::string merges_buf = read_file(dir / "merges.txt");
  const std::string_view sv(merges_buf);
  std::size_t pos = 0;
  bool first_non_empty = true;
  while (pos < sv.size()) {
    std::size_t nl = sv.find('\n', pos);
    if (nl == std::string_view::npos) nl = sv.size();
    std::string_view line = sv.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    pos = nl + 1;
    if (line.empty()) continue;
    if (first_non_empty) { first_non_empty = false; if (line.starts_with("#version:")) continue; }
    const std::size_t sp = line.find(' ');
    if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) continue;
    spec.raw_merges.emplace_back(std::string(line.substr(0, sp)), std::string(line.substr(sp + 1)));
  }
  const auto cfg = nlohmann::json::parse(read_file(dir / "tokenizer_config.json"));
  AddedMap added_map;
  collect_added_decoder(cfg, added_map);
  finalize_added(spec, added_map, extra_added);
  apply_config_specials(cfg, spec, true);
  return spec;
}

}  // namespace

LoadedSpec load_spec_from_json(std::string_view tokenizer_json,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  return parse_unified_json(tokenizer_json, "<memory>", nlohmann::json{}, extra_added);
}

LoadedSpec load_spec_from_path(const std::filesystem::path& path,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  std::error_code ec;
  const bool is_file = std::filesystem::is_regular_file(path, ec);
  const std::filesystem::path json_path = is_file ? path : (path / "tokenizer.json");
  const std::filesystem::path cfg_dir = is_file ? path.parent_path() : path;
  if (!is_file && !std::filesystem::is_regular_file(json_path, ec)) return load_legacy_dir(path, extra_added);
  nlohmann::json sibling_cfg;
  const std::filesystem::path cfg_path = cfg_dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(cfg_path, ec)) sibling_cfg = nlohmann::json::parse(read_file(cfg_path));
  return parse_unified_json(read_file(json_path), parse::utf8_from_path(json_path), sibling_cfg, extra_added);
}

}  // namespace tela::text::detail
