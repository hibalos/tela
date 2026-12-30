#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia::text::limits {

inline constexpr int k_max_json_depth = 64;
inline constexpr std::size_t k_max_json_bytes = std::size_t{64} << 20;

inline constexpr int k_max_pyjson_depth = 900;
inline constexpr int k_max_pyjson_dump_depth = 64;
inline constexpr std::size_t k_max_pyjson_dump_bytes = std::size_t{16} << 20;

inline constexpr std::size_t k_max_template_steps = 1000000;
inline constexpr int k_max_template_json_depth = 64;
inline constexpr std::size_t k_render_cache_max_bytes = std::size_t{8} << 20;

inline constexpr int k_max_tool_schema_depth = 16;
inline constexpr std::size_t k_max_value_probe_bytes = 192;

inline constexpr std::size_t k_max_header_tokens = 1024;
inline constexpr std::size_t k_max_recipient_header_bytes = 256;
inline constexpr int k_max_tag_probe_tokens = 16;
inline constexpr std::size_t k_max_tag_probe_bytes = 256;
inline constexpr std::size_t k_max_pending_utf8_bytes = 64;

inline constexpr int k_max_grammar_schema_depth = 64;
inline constexpr int k_max_additional_property_name_chars = 48;
inline constexpr std::int64_t k_grammar_cache_max_bytes = std::int64_t{256} << 20;

inline constexpr int k_min_thinking_loop_ngram_tokens = 8;
inline constexpr int k_max_thinking_loop_ngram_tokens = 128;
inline constexpr int k_default_thinking_loop_ngram_tokens = 32;
inline constexpr int k_thinking_loop_window_tokens = 2048;

inline constexpr std::int32_t k_max_vocab_id = 2 * 1024 * 1024;

}  // namespace seppia::text::limits
