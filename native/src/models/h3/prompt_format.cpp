#include "models/h3/prompt_format.h"

#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace tela::model::prompt_format {
namespace {

std::string unescape_parens(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out.push_back(text[++i]);
    } else {
      out.push_back(text[i]);
    }
  }
  return out;
}

}

std::span<const std::pair<std::string_view, std::int32_t>> added_tokens() {
  static constexpr std::array<std::pair<std::string_view, std::int32_t>, 7> k_tokens = {{
      {"<d>", 151669},
      {"</d>", 151670},
      {"<|cutoff|>", 151671},
      {"<|lyrics_start|>", 151672},
      {"<|lyrics_end|>", 151673},
      {"<|caption_start|>", 151674},
      {"<|caption_end|>", 151675},
  }};
  return k_tokens;
}

text_encoder::Tokens format_sheets(const seppia::text::Tokenizer& tok, std::span<const text_encoder::Picture> sheets,
                                   const text_encoder::Config& cfg, std::string_view picture_label) {
  text_encoder::Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    std::string label(picture_label);
    const int idx = sheets[i].label_index > 0 ? sheets[i].label_index : int(i + 1);
    if (const std::size_t at = label.find("%d"); at != std::string::npos)
      label.replace(at, 2, std::to_string(idx));
    text_encoder::append_text(out, tok, label);
    text_encoder::append_vision(out, tok, sheets[i].h, sheets[i].w, cfg.patch_size, cfg.spatial_merge, spans);
  }
  text_encoder::fill_positions(out, spans, 0, 0.f, cfg.spatial_merge);
  return out;
}

text_encoder::Tokens format_sheets(const seppia::text::Tokenizer& tok, const text_encoder::Picture& sheet,
                                   const text_encoder::Config& cfg, std::string_view picture_label) {
  return format_sheets(tok, std::span(&sheet, 1), cfg, picture_label);
}

text_encoder::Tokens format_clip(const seppia::text::Tokenizer& tok, const text_encoder::Clip& clip,
                                 const text_encoder::Config& cfg, int prefix_rows, float prefix_position) {
  text_encoder::Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (const std::string& segment : clip.prefix_segments) text_encoder::append_text(out, tok, segment);
  int audio_idx = 0;
  for (std::size_t v = 0; v < clip.videos.size(); ++v) {
    const text_encoder::Video& video = clip.videos[v];
    if (video.has_soundtrack) {
      const int a_idx = video.audio_label_index > 0 ? video.audio_label_index : ++audio_idx;
      audio_idx = std::max(audio_idx, a_idx);
      text_encoder::append_text(out, tok, std::format(k_audio_tag, a_idx));
    }
    if (!video.frames.empty()) {
      const int v_idx = video.label_index > 0 ? video.label_index : int(v + 1);
      text_encoder::append_text(out, tok, std::format(k_video_tag, v_idx));
      const int n = int(video.frames.size());
      const int padded = (n % 2 == 1) ? n + 1 : n;
      for (int i = 0; i < padded; i += 2) {
        const double t0 = double(std::min(i, n - 1)) / 2.0;
        const double t1 = double(std::min(i + 1, n - 1)) / 2.0;
        text_encoder::append_text(out, tok, std::format(k_seconds_tag, (t0 + t1) / 2.0));
        const text_encoder::Picture& frame = video.frames[std::size_t(std::min(i, n - 1))];
        text_encoder::append_vision(out, tok, frame.h, frame.w, cfg.patch_size, cfg.spatial_merge, spans);
      }
    }
  }
  for (int a = 0; a < clip.standalone_audio_count; ++a)
    text_encoder::append_text(out, tok, std::format(k_audio_tag, ++audio_idx));

  text_encoder::append_text(out, tok, unescape_parens(clip.prompt));
  text_encoder::fill_positions(out, spans, prefix_rows, prefix_position, cfg.spatial_merge);
  return out;
}

text_encoder::Batch encode(text_encoder::Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  const seppia::text::Tokenizer& tok = text_encoder::tokenizer(encoder);
  const text_encoder::Config& cfg = text_encoder::config(encoder);
  const text_encoder::Tokens head =
      sheets.empty() ? text_encoder::Tokens{} : format_sheets(tok, sheets, cfg, picture_label);
  std::vector<text_encoder::Tokens> clip_tokens;
  clip_tokens.reserve(clips.size());
  for (const text_encoder::Clip& clip : clips) {
    clip_tokens.push_back(format_clip(tok, clip, cfg, int(head.ids.size()), head.next));
  }
  return text_encoder::encode(encoder, head, sheets, clip_tokens, clips, std::move(cached), stream, save_prefix);
}

text_encoder::Batch encode(text_encoder::Encoder& encoder, const text_encoder::Picture& sheet,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(encoder, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

}
