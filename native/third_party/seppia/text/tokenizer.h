#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::weights::gguf {
class File;
}

namespace seppia::text {

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
};

struct TokenBoundary {
    std::size_t byte = 0;
    std::size_t tokens = 0;
};

struct TextPart {
    std::string_view text;
    bool is_literal = false;
};

class Tokenizer {
  public:
    enum class SplitRule : uint8_t { gpt4_o200k, cl100k_digit1, cjk_numeric_v1, tekken_v15 };
    static Tokenizer load(const std::filesystem::path& model_path);
    static Tokenizer from_json(
        std::string_view tokenizer_json,
        std::span<const std::pair<std::string_view, int32_t>> extra_added = {});
    static Tokenizer from_vocab_merges(
        std::string_view vocab_json, std::string_view merges_txt,
        std::string_view tokenizer_config_json = {},
        std::span<const std::pair<std::string_view, int32_t>> extra_added = {});
    static Tokenizer from_tekken(std::string_view tekken_json);
    static Tokenizer from_tiktoken(std::string_view tiktoken_model,
                                   std::string_view tokenizer_config_json = {});
    static Tokenizer from_gguf(const weights::gguf::File& file);

    Tokenizer(const Tokenizer&) = default;
    Tokenizer(Tokenizer&&) noexcept = default;
    Tokenizer& operator=(const Tokenizer&) = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;
    ~Tokenizer();

    std::vector<int32_t> encode(std::string_view text, bool special) const;
    void encode_special(std::string_view text, std::vector<int32_t>& ids,
                        std::vector<TokenBoundary>* boundaries, std::size_t byte_base) const;
    void encode_parts(std::span<const TextPart> parts, std::vector<int32_t>& ids) const;
    std::size_t max_added_token_bytes() const noexcept;
    std::string decode(std::span<const int32_t> ids) const;
    std::string decode_lossy(std::span<const int32_t> ids) const;
    std::string token_bytes(int32_t id) const;
    std::string_view token_bytes_view(int32_t id) const noexcept;
    std::optional<int32_t> token_id(std::string_view added_token) const;

    std::optional<int32_t> bos_token_id() const noexcept;
    std::optional<int32_t> eos_token_id() const noexcept;
    std::span<const int32_t> eos_token_ids() const noexcept;
    std::string_view pre_tokenizer() const noexcept;
    SplitRule split_rule() const noexcept;

    bool is_special(int32_t id) const noexcept;
    bool is_added(int32_t id) const noexcept;
    const std::vector<AddedToken>& added_tokens() const noexcept;
    std::size_t vocab_size() const noexcept;

  private:
    struct Impl;
    explicit Tokenizer(std::shared_ptr<const Impl> impl) noexcept;

    std::shared_ptr<const Impl> impl_;
};

}
