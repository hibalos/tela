#include "models/h3/cache.h"

#include "core/log.h"
#include "core/perf.h"
#include "core/sha256.h"
#include "tela/version.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace tela::engine {
namespace {

using Clock = std::chrono::steady_clock;
using Digest = std::array<std::uint8_t, 32>;

void hash_bulk(Sha256& out, const void* data, std::size_t bytes) {
  if (bytes < (std::size_t(4) << 20)) { out.update(data, bytes); return; }
  constexpr int k_threads = 8;
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::array<Digest, k_threads> parts{};
  const std::size_t stride = (bytes + k_threads - 1) / k_threads;
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      const std::size_t off = std::min(bytes, std::size_t(t) * stride);
      const std::size_t len = std::min(stride, bytes - off);
      pool.emplace_back([&, t, off, len] { parts[t] = Sha256::bytes(p + off, len); });
    }
  }
  out.update_val(bytes);
  for (const Digest& d : parts) out.update_val(d);
}

std::size_t picture_bytes(int width, int height) { return std::size_t(width) * height * 3; }

void hash_file_stamp(Sha256& out, const std::filesystem::path& path) {
  out.update_len_str(path.filename().string());
  std::error_code ec;
  const bool exists = !path.empty() && std::filesystem::is_regular_file(path, ec) && !ec;
  out.update_val(std::uint8_t(exists ? 1 : 0));
  if (!exists) return;
  const std::uint64_t bytes = std::filesystem::file_size(path, ec);
  out.update_val(ec ? std::uint64_t(0) : bytes);
  ec.clear();
  const auto mtime = std::filesystem::last_write_time(path, ec);
  const std::int64_t ticks = ec ? std::int64_t(0) : static_cast<std::int64_t>(mtime.time_since_epoch().count());
  out.update_val(ticks);
}

void hash_picture(Sha256& out, const text_encoder::Picture& pic) {
  out.update_val(pic.h).update_val(pic.w).update_val(pic.label_index).update_val(pic.vision_keep.size());
  if (!pic.vision_keep.empty()) out.update(pic.vision_keep.data(), pic.vision_keep.size());
  const std::size_t bytes = (pic.rgb && pic.h > 0 && pic.w > 0) ? picture_bytes(pic.w, pic.h) : 0;
  out.update_val(bytes);
  if (bytes > 0) hash_bulk(out, pic.rgb, bytes);
}

}

std::array<Cache::Digest, Cache::piece_count> Cache::compute_piece_digests(
    const tela_inputs& in, const Geometry& g, const std::vector<tela_picture>& pics,
    const std::vector<tela_video>& guides_in, const std::vector<tela_audio_ref>& audios_in,
    const KeyframeInputs* kf, PromptCacheKey pk) const {
  std::array<Digest, piece_count> wanted{};
  Sha256 sh, shc, gd, gdc, sd, kh;
  shc.update_len_str(identity_).update_val(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    shc.update_val(g.sheets[i].width).update_val(g.sheets[i].height).update_val(g.sheets[i].vision_width)
      .update_val(g.sheets[i].vision_height).update_val(pics[i].width).update_val(pics[i].height);
    hash_bulk(shc, pics[i].rgb, picture_bytes(pics[i].width, pics[i].height));
  }
  const Digest sheet_content = shc.digest();
  sh.update_val(sheet_content);
  for (const SheetGeometry& sg : g.sheets) sh.update_val(sg.is_prompt_only);
  wanted[sheet] = sh.digest();

  const std::uint8_t is_remake = g.is_remake ? 1 : 0;
  gdc.update_len_str(identity_).update_val(is_remake).update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const GuideGeometry& gg = g.guides[i];
    const tela_video& v = guides_in[i];
    gdc.update_val(gg.frames).update_val(gg.feed_width).update_val(gg.feed_height)
      .update_val(gg.width).update_val(gg.height).update_val(v.width).update_val(v.height);
    const std::size_t rgb_bytes =
        (gg.frames > 0 && v.rgb) ? std::size_t(gg.frames) * picture_bytes(v.width, v.height) : 0;
    if (rgb_bytes > 0) hash_bulk(gdc, v.rgb, rgb_bytes);
  }
  const Digest guide_content = gdc.digest();
  gd.update_val(guide_content);
  for (const GuideGeometry& gg : g.guides) gd.update_val(gg.is_prompt_only);
  wanted[guide] = gd.digest();

  auto hash_audio = [&](const AudioGeometry& ag, const float* pcm, int rate, int channels) {
    sd.update_val(ag.cut).update_val(ag.samples).update_val(ag.reference_t).update_val(ag.reference_offset)
      .update_val(rate).update_val(channels);
    const std::size_t bytes = (pcm && ag.cut > 0) ? std::size_t(ag.cut) * std::max(0, channels) * sizeof(float) : 0;
    if (bytes > 0) hash_bulk(sd, pcm, bytes);
  };
  sd.update_len_str(identity_).update_val(is_remake).update_val(g.audio_t).update_val(g.target_audio_samples)
    .update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    sd.update_val(g.guides[i].is_prompt_only);
    hash_audio(g.guides[i].audio, guides_in[i].audio, guides_in[i].audio_rate, guides_in[i].audio_channels);
  }
  sd.update_val(g.standalone_audios.size());
  for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
    hash_audio(g.standalone_audios[i], audios_in[i].pcm, audios_in[i].rate, audios_in[i].channels);
  wanted[sound] = sd.digest();

  const std::uint8_t has_first = g.has_first_frame ? 1 : 0;
  const std::uint8_t has_last = g.has_last_frame ? 1 : 0;
  kh.update_len_str(identity_).update_val(is_remake).update_val(g.width).update_val(g.height).update_val(g.frames)
    .update_val(has_first).update_val(has_last).update_val(g.pins.size());
  for (int pin : g.pins) kh.update_val(pin);
  for (int pinned : g.pinned_sheets) kh.update_val(pinned);
  if (!g.pins.empty()) kh.update_val(sheet_content);
  if (g.has_first_frame && kf && kf->first.rgb) {
    kh.update_val(kf->first.width).update_val(kf->first.height);
    hash_bulk(kh, kf->first.rgb, picture_bytes(kf->first.width, kf->first.height));
  }
  if (g.has_last_frame && kf && kf->last.rgb) {
    kh.update_val(kf->last.width).update_val(kf->last.height);
    hash_bulk(kh, kf->last.rgb, picture_bytes(kf->last.width, kf->last.height));
  }
  wanted[keyframes] = kh.digest();

  Sha256 pr;
  pr.update_len_str(identity_).update_val(is_remake).update_len_str(in.prompt)
    .update_val(g.width).update_val(g.height).update_val(g.frames).update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const std::uint8_t has_st = (!g.is_remake && guides_in[i].audio != nullptr && g.guides[i].audio.cut > 0) ? 1 : 0;
    pr.update_val(has_st);
  }
  int sa_count = 0;
  if (!g.is_remake)
    for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
      if (audios_in[i].pcm != nullptr && g.standalone_audios[i].cut > 0) ++sa_count;
  const std::uint8_t use_gazes = pk.use_gazes ? 1 : 0;
  const std::uint8_t capture_sal = pk.capture_saliency ? 1 : 0;
  pr.update_val(sa_count).update_val(pk.prompt_frames).update_val(use_gazes).update_val(capture_sal);
  if (g.is_remake) pr.update_val(pics.size() + std::size_t(g.visual_refmod_count));
  else pr.update_val(pk.use_gazes ? wanted[sheet] : sheet_content)
         .update_val(pk.use_gazes ? wanted[guide] : guide_content)
         .update_val(wanted[keyframes]);
  wanted[prompt] = pr.digest();
  return wanted;
}

std::array<double, Cache::piece_count> Cache::load_or_encode_pieces(
    const tela_inputs& in, const Geometry& g, const KeyframeInputs* kf, const std::array<bool, piece_count>& need_piece,
    const std::array<bool, piece_count>& cached, const std::array<Digest, piece_count>& wanted,
    bool is_bypass, bool run_overlap, const Encoders& enc) {
  auto commit_piece = [&](int piece) {
    if (is_bypass) keys_[piece].reset();
    else keys_[piece] = wanted[piece];
  };

  std::array<double, piece_count> piece_ms{};
  auto encode_piece = [&](int piece) {
    const auto t0 = Clock::now();
    switch (piece) {
      case prompt:
        if (!enc.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
        encoded_.prompt = enc.prompt(in, g);
        break;
      case sheet:
        if (!need_piece[sheet]) { encoded_.sheets.clear(); encoded_.sheet = {}; }
        else {
          if (!enc.sheets) throw std::runtime_error("cache: sheet encoder is not bound");
          encoded_.sheets = enc.sheets(in, g);
        }
        break;
      case guide:
        if (!need_piece[guide]) { encoded_.guides.clear(); }
        else {
          if (!enc.guides) throw std::runtime_error("cache: guide encoder is not bound");
          encoded_.guides = enc.guides(in, g);
        }
        break;
      case sound:
        if (!need_piece[sound]) { encoded_.sound = {}; }
        else {
          if (!enc.sound) throw std::runtime_error("cache: sound encoder is not bound");
          encoded_.sound = enc.sound(in, g);
        }
        break;
      case keyframes:
        if (!need_piece[keyframes]) { encoded_.keyframes.clear(); }
        else {
          if (!enc.keyframes) throw std::runtime_error("cache: keyframes encoder is not bound");
          const KeyframeInputs empty_kf{};
          encoded_.keyframes = enc.keyframes(kf ? *kf : empty_kf, g);
        }
        break;
    }
    piece_ms[piece] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    commit_piece(piece);
  };

  if (!run_overlap) {
    for (int piece : {prompt, sheet, keyframes, guide, sound})
      if (!cached[piece]) encode_piece(piece);
    return piece_ms;
  }

  perf::state().set_field("overlap_encode", "ON");
  if (!enc.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
  int dev = 0;
  const bool has_dev = (cudaGetDevice(&dev) == cudaSuccess);
  struct OverlapGuard {
    const std::function<void(bool)>& set_overlap;
    explicit OverlapGuard(const std::function<void(bool)>& fn) : set_overlap(fn) {
      if (set_overlap) set_overlap(true);
    }
    ~OverlapGuard() {
      if (set_overlap) set_overlap(false);
    }
  } guard(enc.set_overlap);

  double prompt_dur_ms = 0.0;
  auto prompt_fut = std::async(std::launch::async, [&] {
    if (has_dev) cudaSetDevice(dev);
    const auto t0 = Clock::now();
    Prompt res = enc.prompt(in, g);
    prompt_dur_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  });

  std::exception_ptr vae_err;
  try {
    for (int piece : {sheet, keyframes, guide, sound}) if (!cached[piece]) encode_piece(piece);
  } catch (...) {
    vae_err = std::current_exception();
  }

  try {
    encoded_.prompt = prompt_fut.get();
    piece_ms[prompt] = prompt_dur_ms;
    commit_piece(prompt);
  } catch (...) {
    if (vae_err) std::rethrow_exception(vae_err);
    throw;
  }
  if (vae_err) std::rethrow_exception(vae_err);
  return piece_ms;
}

Cache::Result Cache::refresh(const tela_inputs& in, const Geometry& g, bool is_bypass, const KeyframeInputs* kf,
                             PromptCacheKey pk, const Encoders* encoders) {
  const Encoders& enc = encoders ? *encoders : encoders_;
  const std::vector<tela_picture> pics = input_sheets(in);
  const std::vector<tela_video> guides_in =
      g.guides.empty() ? std::vector<tela_video>{}
                       : input_guides(in, g.audio_mode, g.is_guide0_prompt_only(), g.audio_window);
  const std::vector<tela_audio_ref> audios_in =
      g.standalone_audios.empty() ? std::vector<tela_audio_ref>{}
                                  : standalone_audios(in, g.audio_mode, g.is_guide0_prompt_only(), g.audio_window);
  if (!in.prompt) throw std::runtime_error("cache: the prompt is required");
  if (guides_in.size() != g.guides.size()) throw std::runtime_error("cache: guide count does not match geometry");
  if (audios_in.size() != g.standalone_audios.size())
    throw std::runtime_error("cache: standalone audio count does not match geometry");
  for (std::size_t i = 0; i < guides_in.size(); ++i)
    if (g.guides[i].frames > 0 && !guides_in[i].rgb)
      throw std::runtime_error("cache: guide pixels are NULL with positive guide_frames");
  if (pics.size() != g.sheets.size()) throw std::runtime_error("cache: sheet count does not match geometry");
  for (std::size_t i = 0; i < pics.size(); ++i)
    if (!pics[i].rgb || pics[i].width <= 0 || pics[i].height <= 0)
      throw std::runtime_error("cache: every input sheet needs RGB pixels and positive size");
  if (g.has_first_frame && (!kf || !kf->first.rgb || kf->first.width <= 0 || kf->first.height <= 0))
    throw std::runtime_error("cache: first_frame needs RGB pixels and positive size");
  if (g.has_last_frame && (!kf || !kf->last.rgb || kf->last.width <= 0 || kf->last.height <= 0))
    throw std::runtime_error("cache: last_frame needs RGB pixels and positive size");

  std::array<bool, piece_count> cached{};
  std::array<Digest, piece_count> wanted{};
  if (!is_bypass) {
    wanted = compute_piece_digests(in, g, pics, guides_in, audios_in, kf, pk);
    for (int p = 0; p < piece_count; ++p) cached[p] = keys_[p] && *keys_[p] == wanted[p];
  }

  double prompt_cache_ms = 0.0;
  if (!cached[prompt] && !is_bypass && enc.try_prompt_cache) {
    const auto t0 = Clock::now();
    if (std::optional<Prompt> hit = enc.try_prompt_cache(in, g)) {
      encoded_.prompt = std::move(*hit);
      keys_[prompt] = wanted[prompt];
      cached[prompt] = true;
      prompt_cache_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
  }

  const bool has_sheets = !pics.empty();
  const bool has_guide = !g.guides.empty();
  const bool has_sound = g.is_remake ? (g.audio_t > 0 && g.target_audio_samples > 0) : g.has_any_vae_audio();
  const bool has_keyframes = g.has_keyframes();
  const std::array<bool, piece_count> need_piece = {true, has_sheets, has_guide, has_sound, has_keyframes};
  const bool miss_prompt = !cached[prompt];
  const bool miss_sheet = has_sheets && !cached[sheet];
  const bool miss_guide = has_guide && !cached[guide];
  const bool miss_sound = has_sound && !cached[sound];
  const bool miss_keyframes = has_keyframes && !cached[keyframes];
  if ((miss_prompt || miss_sheet || miss_guide || miss_sound || miss_keyframes) && enc.prepare)
    enc.prepare(in, g, miss_prompt, miss_sheet, miss_guide, miss_sound, miss_keyframes);

  const bool run_overlap = enc.prepare && enc.should_overlap && miss_prompt &&
                           (miss_sheet || miss_guide || miss_sound || miss_keyframes) && enc.should_overlap();
  auto piece_ms = load_or_encode_pieces(in, g, kf, need_piece, cached, wanted, is_bypass, run_overlap, enc);
  piece_ms[prompt] += prompt_cache_ms;

  const std::array<const char*, piece_count> names = {"prompt", "sheet", "guide", "sound", "keyframes"};
  std::string line;
  bool is_hit = true;
  for (int piece = 0; piece < piece_count; ++piece) {
    is_hit = is_hit && cached[piece];
    if (piece == keyframes && !has_keyframes) continue;
    line += std::string(line.empty() ? "" : " ") + names[piece] + "=" + (cached[piece] ? "hit" : "miss");
  }
  if (run_overlap) line += " overlap=on";
  log("cache", line);
  return {encoded_, is_hit, piece_ms[prompt], piece_ms[sheet], piece_ms[guide], piece_ms[sound], piece_ms[keyframes]};
}

std::string prompt_blob_key(const PromptKeyInputs& in) {
  Sha256 h;
  h.update_len_str(in.version.empty() ? std::string_view(TELA_VERSION) : in.version);
  hash_file_stamp(h, in.text_encoder);
  hash_file_stamp(h, in.tokenizer_dir.empty() ? std::filesystem::path{} : in.tokenizer_dir / "vocab.json");
  hash_file_stamp(h, in.tokenizer_dir.empty() ? std::filesystem::path{} : in.tokenizer_dir / "merges.txt");
  h.update_val(static_cast<std::uint8_t>(in.text_precision));
  hash_file_stamp(h, in.plato_key);
  h.update_len_str(in.picture_label);
  h.update_val(in.sheets.size());
  for (const text_encoder::Picture& pic : in.sheets) hash_picture(h, pic);
  if (in.clip) {
    const text_encoder::Clip& clip = *in.clip;
    h.update_len_str(clip.prompt).update_val(clip.standalone_audio_count).update_val(clip.prefix_segments.size());
    for (const std::string& seg : clip.prefix_segments) h.update_len_str(seg);
    h.update_val(clip.videos.size());
    for (const text_encoder::Video& v : clip.videos) {
      h.update_val(std::uint8_t(v.has_soundtrack ? 1 : 0))
       .update_val(v.label_index).update_val(v.audio_label_index).update_val(v.vision_keep.size());
      if (!v.vision_keep.empty()) h.update(v.vision_keep.data(), v.vision_keep.size());
      h.update_val(v.frames.size());
      for (const text_encoder::Picture& frame : v.frames) hash_picture(h, frame);
    }
  }
  return h.hex();
}

std::vector<std::byte> pack_prompt(const Prompt& prompt) {
  const std::uint64_t state_count = prompt.states.size();
  const std::uint64_t tag_bytes = prompt.tags.size();
  const std::uint64_t keep_bytes = prompt.keep.size();
  const std::size_t state_bytes = prompt.states.size() * sizeof(__nv_bfloat16);
  std::vector<std::byte> out(24 + state_bytes + prompt.tags.size() + prompt.keep.size());
  std::memcpy(out.data(), &state_count, 8);
  std::memcpy(out.data() + 8, &tag_bytes, 8);
  std::memcpy(out.data() + 16, &keep_bytes, 8);
  std::size_t off = 24;
  if (state_bytes > 0) {
    std::memcpy(out.data() + off, prompt.states.data(), state_bytes);
    off += state_bytes;
  }
  if (!prompt.tags.empty()) {
    std::memcpy(out.data() + off, prompt.tags.data(), prompt.tags.size());
    off += prompt.tags.size();
  }
  if (!prompt.keep.empty()) std::memcpy(out.data() + off, prompt.keep.data(), prompt.keep.size());
  return out;
}

bool unpack_prompt(std::span<const std::byte> blob, Prompt& out) {
  if (blob.size() < 24) return false;
  std::uint64_t state_count = 0, tag_bytes = 0, keep_bytes = 0;
  std::memcpy(&state_count, blob.data(), 8);
  std::memcpy(&tag_bytes, blob.data() + 8, 8);
  std::memcpy(&keep_bytes, blob.data() + 16, 8);
  constexpr std::uint64_t k_dim = static_cast<std::uint64_t>(model::text_dim);
  if (tag_bytes > std::numeric_limits<std::uint64_t>::max() / k_dim || state_count != tag_bytes * k_dim) return false;
  if (keep_bytes != 0 && keep_bytes < tag_bytes) return false;
  if (state_count > std::numeric_limits<std::uint64_t>::max() / sizeof(__nv_bfloat16)) return false;
  const std::uint64_t state_bytes = state_count * sizeof(__nv_bfloat16);
  if (blob.size() - 24 < state_bytes || blob.size() - 24 - state_bytes < tag_bytes ||
      blob.size() - 24 - state_bytes - tag_bytes != keep_bytes)
    return false;
  Prompt parsed;
  parsed.states.resize(static_cast<std::size_t>(state_count));
  parsed.tags.resize(static_cast<std::size_t>(tag_bytes));
  parsed.keep.resize(static_cast<std::size_t>(keep_bytes));
  std::size_t off = 24;
  if (state_bytes > 0) {
    std::memcpy(parsed.states.data(), blob.data() + off, static_cast<std::size_t>(state_bytes));
    off += static_cast<std::size_t>(state_bytes);
  }
  if (tag_bytes > 0) {
    std::memcpy(parsed.tags.data(), blob.data() + off, static_cast<std::size_t>(tag_bytes));
    off += static_cast<std::size_t>(tag_bytes);
  }
  if (keep_bytes > 0) std::memcpy(parsed.keep.data(), blob.data() + off, static_cast<std::size_t>(keep_bytes));
  out = std::move(parsed);
  return true;
}

}
