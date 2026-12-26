#pragma once

#include "seppia_pretokenize.h"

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

namespace tela::text {

using SplitRule = seppia_bridge::SplitRule;

enum class PreTokenizer : std::uint8_t { gpt2_bpe, sentencepiece_bpe };
enum class PrependMetaspace : std::uint8_t { never, first, always };

struct TokenizerConfig {
  PreTokenizer pre_tokenizer = PreTokenizer::gpt2_bpe;
  bool byte_fallback = false;
  bool add_bos_token = false;
  std::optional<std::int32_t> bos_id;
  std::optional<std::int32_t> eos_id;
};

struct AddedToken {
  std::int32_t id = -1;
  std::string content;
  bool special = false;
};

struct EncodeOptions {
  bool allow_special = true;
  std::size_t max_tokens = 0;
  int max_threads = 0;
};

struct EncodeStats {
  int active_threads = 1;
  std::size_t chunk_count = 1;
  bool used_parallel = false;
};

class EncodePool {
 public:
  static constexpr int k_min_threads = 1;
  static constexpr int k_max_threads = 16;

  explicit EncodePool(int max_threads = 0) noexcept;
  ~EncodePool() noexcept;
  EncodePool(const EncodePool&) = delete;
  EncodePool& operator=(const EncodePool&) = delete;

  static int default_thread_count() noexcept;
  static int resolve_thread_count(int requested, std::string_view env_override, int effective_cores) noexcept;

  int max_threads() const noexcept;
  int active_threads() const noexcept;
  bool fell_back_to_serial() const noexcept;

  struct State;

 private:
  friend class Tokenizer;
  std::unique_ptr<State> state_;
};

class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& path,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {},
                     std::shared_ptr<EncodePool> pool = {});
  static Tokenizer from_json(std::string_view tokenizer_json,
                             std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {},
                             std::shared_ptr<EncodePool> pool = {});

  Tokenizer(const Tokenizer&) = default;
  Tokenizer(Tokenizer&&) noexcept = default;
  Tokenizer& operator=(const Tokenizer&) = default;
  Tokenizer& operator=(Tokenizer&&) noexcept = default;
  ~Tokenizer();

  std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens = 0) const;
  std::vector<std::int32_t> encode(std::string_view text, const EncodeOptions& opts,
                                   EncodeStats* stats = nullptr) const;
  std::string decode(std::span<const std::int32_t> ids) const;
  std::string decode_lossy(std::span<const std::int32_t> ids) const;  // dead-wiring-ok: public text API

  std::optional<std::int32_t> find_special_id(std::string_view token) const;
  std::int32_t special_id(std::string_view token) const;

  const TokenizerConfig& config() const noexcept;
  SplitRule split_rule() const noexcept;

 private:
  struct Impl;
  explicit Tokenizer(std::shared_ptr<const Impl> impl) noexcept;

  std::shared_ptr<const Impl> impl_;
};

namespace detail {

struct ScopedSpawnFailure {
  ScopedSpawnFailure() noexcept;
  ~ScopedSpawnFailure() noexcept;
  ScopedSpawnFailure(const ScopedSpawnFailure&) = delete;
  ScopedSpawnFailure& operator=(const ScopedSpawnFailure&) = delete;
};

}  // namespace detail

}  // namespace tela::text
