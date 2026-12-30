#include "models/qwen3vl/tokens.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::text_encoder {
namespace {

std::string read_tokenizer_file(const std::filesystem::path& path) {
  constexpr std::size_t k_max_bytes = std::size_t(64) << 20;
  os::FileReader reader(path);
  const std::size_t size = reader.size_bytes();
  if (size > k_max_bytes) {
    throw std::runtime_error("tokenizer: file exceeds 64 MiB limit: " + parse::utf8_from_path(path));
  }
  std::string out(size, '\0');
  std::size_t off = 0;
  while (off < size) {
    const std::size_t n = reader.read_some(
        std::span<std::byte>(reinterpret_cast<std::byte*>(out.data() + off), size - off));
    if (n == 0) break;
    off += n;
  }
  out.resize(off);
  return out;
}

}

seppia::text::Tokenizer load_tokenizer_dir(
    const std::filesystem::path& path,
    std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    return seppia::text::Tokenizer::from_json(read_tokenizer_file(path), extra_added);
  }
  if (!std::filesystem::is_directory(path, ec)) {
    throw std::runtime_error("tokenizer: path does not exist: " + parse::utf8_from_path(path));
  }
  const std::filesystem::path tok_json = path / "tokenizer.json";
  if (std::filesystem::is_regular_file(tok_json, ec)) {
    return seppia::text::Tokenizer::from_json(read_tokenizer_file(tok_json), extra_added);
  }
  const std::filesystem::path vocab_json = path / "vocab.json";
  const std::filesystem::path merges_txt = path / "merges.txt";
  if (std::filesystem::is_regular_file(vocab_json, ec) && std::filesystem::is_regular_file(merges_txt, ec)) {
    const std::string vocab = read_tokenizer_file(vocab_json);
    const std::string merges = read_tokenizer_file(merges_txt);
    const std::filesystem::path cfg_json = path / "tokenizer_config.json";
    const std::string cfg = std::filesystem::is_regular_file(cfg_json, ec) ? read_tokenizer_file(cfg_json) : "";
    return seppia::text::Tokenizer::from_vocab_merges(vocab, merges, cfg, extra_added);
  }
  throw std::runtime_error("tokenizer: missing tokenizer.json or vocab.json+merges.txt in " +
                           parse::utf8_from_path(path));
}

std::int32_t require_token_id(const seppia::text::Tokenizer& tokenizer, std::string_view token) {
  if (const auto id = tokenizer.token_id(token)) return *id;
  throw std::runtime_error("tokenizer: unknown special token: " + std::string(token));
}

std::pair<int, int> smart_resize(int height, int width, int patch, int merge) {
  if (height <= 0 || width <= 0) throw std::runtime_error("tokens: picture dimensions must be positive");
  const int factor = patch * merge;
  if (factor <= 0) throw std::runtime_error("tokens: patch and merge must be positive");
  constexpr double k_min_pixels = 3136.0;
  constexpr double k_max_pixels = 12845056.0;
  int h_bar = int(std::nearbyint(double(height) / factor)) * factor;
  int w_bar = int(std::nearbyint(double(width) / factor)) * factor;
  if (double(h_bar) * w_bar > k_max_pixels) {
    const double beta = std::sqrt((double(height) * width) / k_max_pixels);
    h_bar = std::max(factor, int(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, int(std::floor(width / beta / factor)) * factor);
  } else if (double(h_bar) * w_bar < k_min_pixels) {
    const double beta = std::sqrt(k_min_pixels / (double(height) * width));
    h_bar = int(std::ceil(height * beta / factor)) * factor;
    w_bar = int(std::ceil(width * beta / factor)) * factor;
  }
  return {h_bar, w_bar};
}

void append_text(Tokens& out, const seppia::text::Tokenizer& tokenizer, std::string_view text) {
  if (text.empty()) return;
  const std::vector<std::int32_t> ids = tokenizer.encode(text, true);
  out.ids.insert(out.ids.end(), ids.begin(), ids.end());
  out.tags.insert(out.tags.end(), ids.size(), 1);
}

void append_vision(Tokens& out, const seppia::text::Tokenizer& tokenizer, int height, int width, int patch, int merge,
                   std::vector<std::pair<int, int>>& spans) {
  const auto [hb, wb] = smart_resize(height, width, patch, merge);
  const Grid grid{hb / patch, wb / patch};
  const int mh = grid.h / merge, mw = grid.w / merge;
  const int count = mh * mw;

  out.ids.push_back(require_token_id(tokenizer, "<|vision_start|>"));
  out.tags.push_back(0);
  const int start = int(out.ids.size());
  out.ids.resize(std::size_t(start) + count, 0);
  out.tags.resize(std::size_t(start) + count, 0);
  for (int k = 0; k < count; ++k) out.vision.push_back(start + k);
  out.grids.push_back(grid);
  spans.emplace_back(start, count);
  out.ids.push_back(require_token_id(tokenizer, "<|vision_end|>"));
  out.tags.push_back(0);
}

void fill_positions(Tokens& out, std::span<const std::pair<int, int>> spans, int prefix_rows, float prefix_position,
                    int merge) {
  const int rows = int(out.ids.size());
  out.positions.resize(std::size_t(3) * rows);
  auto at = [&](int axis, int r) -> float& { return out.positions[std::size_t(axis) * rows + r]; };

  if (spans.empty()) {
    for (int r = 0; r < rows; ++r) {
      const float p = prefix_position + float(r);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    out.next = prefix_position + float(rows);
    return;
  }

  for (int r = 0; r < spans[0].first; ++r) {
    const float p = prefix_position + float(r);
    at(0, r) = at(1, r) = at(2, r) = p;
  }

  float offset = prefix_position - float(prefix_rows);
  for (std::size_t s = 0; s < spans.size(); ++s) {
    const int start_local = spans[s].first;
    const int count = spans[s].second;
    const int end_local = start_local + count;
    const Grid g = out.grids[s];
    const int mh = g.h / merge, mw = g.w / merge;
    const int len_max = std::max({1, mh, mw});
    const int start_global = prefix_rows + start_local;
    const float p0 = float(start_global) + offset;

    for (int k = 0; k < count; ++k) at(0, start_local + k) = p0;
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const int idx = start_local + r * mw + c;
        at(1, idx) = p0 + float(r);
        at(2, idx) = p0 + float(c);
      }
    }

    const float start_next = float(len_max + start_global) + offset;
    const int next_end = (s + 1 < spans.size()) ? spans[s + 1].first : rows;
    for (int r = end_local; r < next_end; ++r) {
      const float p = start_next + float(r - end_local);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    if (s + 1 == spans.size()) out.next = start_next + float(rows - end_local);
    offset += float(len_max - count);
  }
}

std::vector<float2> rope(std::span<const float> positions, int rows, const Config& cfg) {
  const int pairs = cfg.head_dim / 2;
  if (rows <= 0) return {};
  if (positions.size() < std::size_t(3) * rows)
    throw std::invalid_argument("rope: positions span shorter than 3 * rows");
  std::vector<float> inv_freq(static_cast<std::size_t>(pairs));
  for (int j = 0; j < pairs; ++j)
    inv_freq[std::size_t(j)] = 1.0f / std::pow(cfg.rope_theta, float(2 * j) / float(cfg.head_dim));

  const int s0 = cfg.mrope_section[0];
  const int s1 = cfg.mrope_section[1];
  const int s2 = cfg.mrope_section[2];
  const int h_lim = s1 * 3;
  const int w_lim = s2 * 3;

  std::vector<float2> out(std::size_t(rows) * pairs);
  for (int r = 0; r < rows; ++r) {
    const float t_pos = positions[std::size_t(r)];
    const float h_pos = positions[std::size_t(rows) + r];
    const float w_pos = positions[std::size_t(2) * rows + r];
    for (int j = 0; j < pairs; ++j) {
      float pos = t_pos;
      if (cfg.mrope_interleaved) {
        pos = (j < h_lim && j % 3 == 1) ? h_pos : (j < w_lim && j % 3 == 2) ? w_pos : t_pos;
      } else {
        pos = (j < s0) ? t_pos : (j < s0 + s1) ? h_pos : w_pos;
      }
      const double angle = double(inv_freq[std::size_t(j)] * pos);
      out[std::size_t(r) * pairs + j] = float2{float(std::cos(angle)), float(std::sin(angle))};
    }
  }
  return out;
}

std::vector<float2> rope(const Tokens& tokens, const Config& cfg) {
  return rope(tokens.positions, int(tokens.ids.size()), cfg);
}

}
