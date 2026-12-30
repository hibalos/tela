#pragma once

#include "models/h3/stages.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

struct Encoders {
  std::function<std::optional<Prompt>(const tela_inputs&, const Geometry&)> try_prompt_cache;
  std::function<void(const tela_inputs&, const Geometry&, bool need_prompt, bool need_sheet, bool need_guide,
                     bool need_sound, bool need_keyframes)>
      prepare;
  std::function<bool()> should_overlap;
  std::function<void(bool)> set_overlap;
  std::function<Prompt(const tela_inputs&, const Geometry&)> prompt;
  std::function<std::vector<Sheet>(const tela_inputs&, const Geometry&)> sheets;
  std::function<std::vector<Guide>(const tela_inputs&, const Geometry&)> guides;
  std::function<Sound(const tela_inputs&, const Geometry&)> sound;
  std::function<std::vector<Keyframe>(const KeyframeInputs&, const Geometry&)> keyframes;
};

struct PromptCacheKey {
  int prompt_frames = 0;
  bool use_gazes = false;
  bool capture_saliency = false;
};

class Cache {
 public:

  explicit Cache(std::string identity = {}, Encoders encoders = {}) : identity_(std::move(identity)), encoders_(std::move(encoders)) {}

  struct Result {
    const Encoded& encoded;
    bool is_hit;
    double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  };

  Result refresh(const tela_inputs& inputs, const Geometry& geometry, bool is_bypass = false,
                 const KeyframeInputs* keyframes = nullptr, PromptCacheKey prompt_key = {},
                 const Encoders* encoders = nullptr);

 private:
  enum Piece { prompt, sheet, guide, sound, keyframes, piece_count };
  using Digest = std::array<std::uint8_t, 32>;
  std::array<Digest, piece_count> compute_piece_digests(const tela_inputs& in, const Geometry& g,
                                                        const std::vector<tela_picture>& pics,
                                                        const std::vector<tela_video>& guides_in,
                                                        const std::vector<tela_audio_ref>& audios_in,
                                                        const KeyframeInputs* kf,
                                                        PromptCacheKey pk) const;
  std::array<double, piece_count> load_or_encode_pieces(const tela_inputs& in, const Geometry& g,
                                                        const KeyframeInputs* kf,
                                                        const std::array<bool, piece_count>& need_piece,
                                                        const std::array<bool, piece_count>& cached,
                                                        const std::array<Digest, piece_count>& wanted,
                                                        bool is_bypass, bool run_overlap,
                                                        const Encoders& enc);
  std::string identity_;
  Encoders encoders_;
  Encoded encoded_;
  std::array<std::optional<Digest>, piece_count> keys_;
};

inline constexpr std::uint32_t k_prompt_blob_version = 1;

struct PromptKeyInputs {
  std::string_view version{};
  std::filesystem::path text_encoder;
  std::filesystem::path tokenizer_dir;
  std::filesystem::path plato_key;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  std::string_view picture_label;
  std::span<const text_encoder::Picture> sheets;
  const text_encoder::Clip* clip = nullptr;
};

std::string prompt_blob_key(const PromptKeyInputs& inputs);
std::vector<std::byte> pack_prompt(const Prompt& prompt);
bool unpack_prompt(std::span<const std::byte> blob, Prompt& out);

}
