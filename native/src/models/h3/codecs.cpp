#include "models/h3/stages.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/common/blob_store.h"
#include "models/common/codec_retain.h"
#include "gpu/memory_plan.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/h3/audio_vae.h"
#include "models/h3/cache.h"
#include "models/h3/image_vae.h"
#include "models/h3/prompt_format.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <future>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_overlap_headroom_bytes = std::size_t(512) << 20;

std::vector<std::string> remake_prefix_segments(int frames, std::span<const int> picture_indices, bool include_video) {
  std::vector<std::string> segs;
  if (include_video) {
    segs.emplace_back("<Video 1>: ");
    const int n = frames > 0 ? ((frames + 11) / 12) : 0;
    const int padded = (n % 2 == 1) ? n + 1 : n;
    for (int i = 0; i < padded; i += 2)
      segs.push_back(std::format("<{}.{} seconds>", i / 2, (i + 1 < n) ? 2 : 0));
  }
  for (int idx : picture_indices) segs.push_back(std::format("<Picture {}>: ", idx));
  return segs;
}

std::vector<std::uint8_t> fit_guide_rgb(const tela_video& v, const GuideGeometry& gg, bool is_remake) {
  if (is_remake) return vae::fit_cover(v.rgb, gg.frames, v.width, v.height, gg.width, gg.height);
  return vae::fit_guide(v.rgb, gg.frames, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
}

bool is_tokenizer_dir(const fs::path& dir) {
  std::error_code ec;
  return !dir.empty() && fs::is_directory(dir, ec) && fs::is_regular_file(dir / "vocab.json", ec);
}

fs::path find_tokenizer(const CodecPaths& paths) {
  if (!paths.tokenizer.empty()) {
    if (!is_tokenizer_dir(paths.tokenizer))
      throw std::runtime_error("tokenizer not found (missing vocab.json): " + paths.tokenizer.string());
    return paths.tokenizer;
  }

  std::vector<fs::path> candidates;
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer",
                            "../../assets/qwen2-tokenizer", "../../../assets/qwen2-tokenizer"})
      candidates.push_back(dir / rel);
  }
  const auto roots = parse::model_search_roots(paths.has_explicit_models ? paths.models : fs::path{});
  for (const parse::ModelRoot& rt : roots)
    candidates.push_back(rt.dir / "text_encoders" / "qwen2-tokenizer");
  if (!paths.has_explicit_models && !paths.models.empty())
    candidates.push_back(paths.models / "text_encoders" / "qwen2-tokenizer");
#ifdef TELA_ASSETS_DIR
  candidates.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  for (const fs::path& candidate : candidates)
    if (is_tokenizer_dir(candidate)) return candidate;
  throw std::runtime_error("tokenizer not found: pass --tokenizer <dir> pointing to qwen2-tokenizer");
}

std::vector<tela_picture> checked_sheets(const tela_inputs& in, const Geometry& g, const char* stage) {
  std::vector<tela_picture> pics = input_sheets(in);
  if (pics.size() != g.sheets.size())
    throw std::runtime_error(std::string(stage) + ": sheet count does not match geometry");
  return pics;
}

std::vector<tela_video> checked_guides(const tela_inputs& in, const Geometry& g, const char* stage) {
  if (g.guides.empty()) return {};
  std::vector<tela_video> guides = input_guides(in, g.audio_mode, g.is_guide0_prompt_only(), g.audio_window);
  if (guides.size() != g.guides.size())
    throw std::runtime_error(std::string(stage) + ": guide count does not match geometry");
  return guides;
}

std::vector<tela_audio_ref> checked_standalone_audios(const tela_inputs& in, const Geometry& g, const char* stage) {
  if (g.standalone_audios.empty()) return {};
  std::vector<tela_audio_ref> audios = standalone_audios(in, g.audio_mode, g.is_guide0_prompt_only(), g.audio_window);
  if (audios.size() != g.standalone_audios.size())
    throw std::runtime_error(std::string(stage) + ": standalone audio count does not match geometry");
  return audios;
}

struct SoundWaves {
  std::vector<audio_vae::Wave> guides;
  std::vector<audio_vae::Wave> standalone;
};

SoundWaves resample_sound_waves(std::span<const tela_video> guides, std::span<const GuideGeometry> g_guides,
                                std::span<const tela_audio_ref> sa_in, std::span<const AudioGeometry> g_sa) {
  SoundWaves waves;
  waves.guides.resize(guides.size());
  for (std::size_t i = 0; i < guides.size(); ++i) {
    if (!g_guides[i].is_prompt_only && guides[i].audio && g_guides[i].audio.cut > 0)
      waves.guides[i] = audio_vae::resample(guides[i].audio, g_guides[i].audio.cut,
                                            guides[i].audio_channels, guides[i].audio_rate);
  }
  waves.standalone.resize(sa_in.size());
  for (std::size_t i = 0; i < sa_in.size(); ++i) {
    if (sa_in[i].pcm && g_sa[i].cut > 0)
      waves.standalone[i] = audio_vae::resample(sa_in[i].pcm, g_sa[i].cut, sa_in[i].channels, sa_in[i].rate);
  }
  return waves;
}

std::size_t estimate_preload_host_bytes(const CodecPaths& paths, std::size_t text_bytes) noexcept {
  auto file_bytes = [](const fs::path& p) noexcept -> std::size_t {
    std::error_code ec;
    const auto sz = p.empty() ? 0u : fs::file_size(p, ec);
    return ec ? 0u : std::size_t(sz);
  };
  std::size_t total = text_bytes;
  if (paths.is_image_model) {
    if (file_bytes(paths.image_vae) > 0) {
      try { return vram::sat_add(total, vae::ImageDecoder::host_bytes(paths.image_vae)); } catch (...) {}
    } else if (file_bytes(paths.video_vae_decode) > 0) {
      return vram::sat_add(total, vae::Decoder::host_bytes(paths.vae_decode_precision));
    }
    return total;
  }
  total = vram::sat_add(total, file_bytes(paths.video_vae));
  if (file_bytes(paths.video_vae_decode) > 0) total = vram::sat_add(total, vae::Decoder::host_bytes(paths.vae_decode_precision));
  if (file_bytes(paths.audio_vae) > 0) total = vram::sat_add(total, audio_vae::decode_weight_bytes());
  return total;
}

bool reversible_preload_fits(const CodecPaths& paths, std::size_t preload_bytes, std::size_t peer_bytes) noexcept {
  try {
    const os::HostBudget b = cuda::probe_host_budget(paths.device);
    if (b.total_bytes == 0) return true;
    const os::HostMemInfo mem{b.total_bytes, b.avail_bytes, b.avail_bytes, 0};
    const gpu::Snapshot snap = gpu::make_host_snapshot(mem, b.budget_cap_bytes);
    const std::array<gpu::PhaseCost, 4> costs{{
        {gpu::Phase::load, 0, {gpu::ResourceKind::ram, 0}, peer_bytes, 0},
        {gpu::Phase::load, 1, {gpu::ResourceKind::commit, 0}, peer_bytes, 0},
        {gpu::Phase::load, 2, {gpu::ResourceKind::ram, 0}, preload_bytes, 0},
        {gpu::Phase::load, 3, {gpu::ResourceKind::commit, 0}, preload_bytes, 0},
    }};
    return static_cast<bool>(gpu::plan_memory(snap, costs));
  } catch (...) {
    return false;
  }
}

void ensure_arena(Arena& arena, std::size_t need) {
  if (arena.capacity() < need) arena.resize(need);
}

template <class T, class Fallback>
T await_or_run(std::optional<std::future<T>>& fut, Fallback&& fallback) {
  if (!fut) return fallback();
  T val = fut->get();
  fut.reset();
  return val;
}

template <class T>
void drain_future(std::optional<std::future<T>>& fut) {
  if (!fut) return;
  if (fut->valid()) fut->wait();
  fut.reset();
}

const char* vae_dec_label(vae::DecodePrecision prec) {
  switch (prec) {
    case vae::DecodePrecision::int8: return "int8";
    case vae::DecodePrecision::int8_bf16: return "int8:bf16";
    case vae::DecodePrecision::int4: return "w4a4";
    case vae::DecodePrecision::fp16: return "fp16";
  }
  return "int8";
}

constexpr int k_audio_chunk_steps = 400;

std::vector<float> encode_audio_chunks(audio_vae::HostModel& aud, const audio_vae::Wave& wave, int first_sample,
                                       int steps, Arena& arena, cudaStream_t stream) {
  ensure_arena(arena, audio_vae::scratch_bytes(aud, std::min(steps, k_audio_chunk_steps)));
  const std::size_t rows = std::size_t(audio_vae::k_channels) * audio_vae::k_streams;
  std::vector<float> out(rows * std::size_t(steps), 0.f);
  for (int pos = 0; pos < steps; pos += k_audio_chunk_steps) {
    const int n = std::min(k_audio_chunk_steps, steps - pos);
    const audio_vae::Crop crop{first_sample + pos * audio_vae::k_step_samples, n};
    const std::vector<float> piece = audio_vae::encode(aud, wave, crop, arena.at(0), stream);
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(piece.data() + r * std::size_t(n), std::size_t(n), out.data() + r * std::size_t(steps) + pos);
  }
  return out;
}

}

struct Codecs::Impl {
  CodecPaths paths;
  fs::path tokenizer_dir;
  BlobStore prompt_store;
  int device = 0;
  std::size_t text_est_bytes = 0;
  bool is_comfy_nvfp4 = false;
  text_encoder::Config probed_text_cfg = text_encoder::Config::qwen3vl_32b();
  std::atomic<std::size_t> vram_budget{0};
  std::atomic<std::size_t> peer_host_need{0};
  std::atomic<bool> is_preload_codecs{false};
  std::atomic<bool> is_oneshot{false};
  std::atomic<int> encode_overlap_count{0};
  mutable std::atomic<std::size_t> overlap_need_bytes{0};
  mutable std::atomic<std::uint64_t> aux_evictions{0};
  mutable std::atomic<const char*> degraded_reason{""};
  mutable std::atomic<bool> logged_degraded{false};

  mutable std::mutex state_mu;
  cudaStream_t prompt_stream = nullptr;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text;
  mutable std::unique_ptr<vae::Encoder> video_enc;
  mutable std::unique_ptr<vae::Decoder> video_dec;
  mutable std::unique_ptr<vae::ImageDecoder> image_dec;
  std::unique_ptr<audio_vae::HostModel> audio;
  mutable std::unique_ptr<audio_vae::DecoderHostModel> audio_dec;

  struct PrefetchResult {
    std::unique_ptr<vae::Decoder> video_dec;
    std::unique_ptr<vae::ImageDecoder> image_dec;
    std::unique_ptr<audio_vae::DecoderHostModel> audio_dec;
  };

  std::optional<std::future<std::vector<std::vector<std::uint8_t>>>> prep_guides_rgb;
  std::optional<std::future<SoundWaves>> prep_sound_waves;
  mutable std::shared_ptr<std::atomic<bool>> prefetch_cancel;
  mutable std::optional<std::future<PrefetchResult>> prefetch_fut;

  struct PrefixSheet {
    int width = 0, height = 0, label_index = 0;
    std::vector<std::uint8_t> rgb;
    bool operator==(const PrefixSheet&) const = default;
  };
  std::vector<PrefixSheet> prefix_sheets;
  std::vector<std::vector<std::uint8_t>> prefix_vkeep;
  std::string prefix_picture_label;
  std::optional<text_encoder::Prefix> prefix;

  explicit Impl(const CodecPaths& p)
      : paths(p),
        tokenizer_dir((!p.text_encoder.empty() || !p.tokenizer.empty()) ? find_tokenizer(p) : fs::path{}),
        prompt_store(p.prompt_dir, k_prompt_blob_version),
        device(p.device),
        vram_budget(p.vram_budget.value_or(parse::default_vram_budget_bytes())),
        peer_host_need(p.peer_host_need_bytes),
        is_preload_codecs(p.is_preload_codecs.value_or(parse::default_preload_codecs())),
        is_oneshot(p.is_oneshot) {
    std::error_code ec;
    if (!paths.text_encoder.empty() && std::filesystem::exists(paths.text_encoder, ec) && !ec) {
      try {
        const Safetensors st(paths.text_encoder);
        if (paths.text_precision != text_encoder::WeightPrecision::w4a8 && text_encoder::is_w4a8_checkpoint(st))
          paths.text_precision = text_encoder::WeightPrecision::w4a8;
        if (text_encoder::is_nvfp4_precision(paths.text_precision))
          is_comfy_nvfp4 = text_encoder::detail::is_comfy_nvfp4_checkpoint(st);
        probed_text_cfg = text_encoder::Config::load(st);
      } catch (const std::exception&) {
      }
    }
    text_est_bytes = paths.text_encoder.empty()
                         ? 0
                         : text_encoder::estimate_host_bytes(paths.text_encoder, paths.text_precision);
    if (can_preload()) preload_all();
  }

  ~Impl() {
    cancel_and_drain();
    drain_future(prep_guides_rgb);
    drain_future(prep_sound_waves);
    gpu::NothrowDeviceGuard dg(device);
    if (prompt_stream) gpu::drain_teardown(prompt_stream);
    text.reset();
    if (prompt_stream) {
      (void)cudaStreamDestroy(prompt_stream);
      prompt_stream = nullptr;
    }
  }

  void cancel_and_drain() const noexcept {
    std::shared_ptr<std::atomic<bool>> cancel;
    std::optional<std::future<PrefetchResult>> fut;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      cancel = std::move(prefetch_cancel);
      fut = std::move(prefetch_fut);
      prefetch_fut.reset();
    }
    if (cancel) cancel->store(true, std::memory_order_release);
    drain_future(fut);
  }

  void consume_prefetch() const {
    std::optional<std::future<PrefetchResult>> fut;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (!prefetch_fut) return;
      fut = std::move(prefetch_fut);
      prefetch_fut.reset();
      prefetch_cancel.reset();
    }
    PrefetchResult res = fut->get();
    std::lock_guard<std::mutex> lock(state_mu);
    if (res.video_dec && !video_dec)
      video_dec = init_video_dec(std::move(res.video_dec), paths.vae_decode_precision,
                                 vram_budget.load(std::memory_order_acquire));
    if (res.image_dec && !image_dec) image_dec = init_image_dec(std::move(res.image_dec));
    if (res.audio_dec && !audio_dec) audio_dec = std::move(res.audio_dec);
  }

  std::unique_ptr<vae::Decoder> init_video_dec(std::unique_ptr<vae::Decoder> dec, vae::DecodePrecision prec,
                                               std::size_t budget) const {
    dec->set_vram_budget(budget);
    log("video_vae", std::format("loaded ViT3DDecoder file={} prec={}",
                                 paths.video_vae_decode.filename().string(), vae_dec_label(prec)));
    return dec;
  }

  std::unique_ptr<vae::ImageDecoder> init_image_dec(std::unique_ptr<vae::ImageDecoder> dec) const {
    dec->set_vram_budget(vram_budget.load(std::memory_order_acquire));
    log("image_vae", std::format("loaded MiniMaxH3ImageVAE file={} layers={} dim={} heads=16",
                                 paths.image_vae.filename().string(), dec->num_layers(), dec->dim()));
    return dec;
  }

  bool has_resident_text() const noexcept {
    std::lock_guard<std::mutex> lock(state_mu);
    return text != nullptr;
  }

  cudaStream_t ensure_prompt_stream() {
    std::lock_guard<std::mutex> lock(state_mu);
    if (!prompt_stream) {
      int least = 0, greatest = 0;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
      CUDA_CHECK(cudaStreamCreateWithPriority(&prompt_stream, cudaStreamNonBlocking, greatest));
    }
    return prompt_stream;
  }

  struct RetentionEval {
    vram::CodecRetain retain = vram::CodecRetain::keep;
    std::size_t extra_ram = 0;
    os::HostBudget budget{};
  };

  RetentionEval probe_retention(bool preload, bool oneshot, std::size_t budget, std::size_t peer) const noexcept {
    if (oneshot) return {.retain = vram::CodecRetain::oneshot};
    bool warm = false;
    std::size_t text_owned_ram = 0;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      warm = (text != nullptr);
      if (text) text_owned_ram = text_encoder::host_allocated_bytes(*text);
    }
    const std::size_t extra_ram = (text_owned_ram > 0) ? peer : vram::sat_add(text_est_bytes, peer);
    os::HostBudget b = cuda::probe_host_budget(device);
    if (warm && b.total_bytes > 0) {
      const std::size_t k_hyst = std::min(std::size_t(256) << 20, os::host_reserve_bytes(b.total_bytes) / 2);
      b.avail_bytes = vram::sat_add(b.avail_bytes, k_hyst);
    }
    const std::size_t usable_vram = preload ? 0 : vram::usable_bytes(device, 0, budget);
    std::size_t codec_vram = 0;
    if (!preload && !paths.text_encoder.empty()) {
      text_encoder::Config te_cfg = text_encoder::Config::qwen3vl_32b();
      {
        std::lock_guard<std::mutex> lock(state_mu);
        if (text) te_cfg = text_encoder::config(*text);
      }
      codec_vram = text_encoder::estimate_vram_bytes(paths.text_precision, 512, 0, 0, budget, false, te_cfg);
    }
    return {vram::eval_codec_retention(extra_ram, b, usable_vram, codec_vram, preload, false), extra_ram, b};
  }

  void commit_retention_status(const RetentionEval& ev, bool preload) const noexcept {
    switch (ev.retain) {
      case vram::CodecRetain::keep:
        degraded_reason.store("", std::memory_order_release);
        logged_degraded.store(false, std::memory_order_release);
        break;
      case vram::CodecRetain::oneshot:
        degraded_reason.store("", std::memory_order_release);
        break;
      case vram::CodecRetain::vram_tight:
        degraded_reason.store("vram_tight", std::memory_order_release);
        break;
      case vram::CodecRetain::host_ram_insufficient:
        degraded_reason.store("host_ram_insufficient", std::memory_order_release);
        if (preload && !logged_degraded.exchange(true, std::memory_order_acq_rel)) {
          log("codecs", format_preload_degraded_log(ev.extra_ram, ev.budget));
        }
        break;
    }
  }

  vram::CodecRetain eval_retention() const noexcept {
    const bool preload = is_preload_codecs.load(std::memory_order_acquire);
    const RetentionEval ev =
        probe_retention(preload, is_oneshot.load(std::memory_order_acquire),
                        vram_budget.load(std::memory_order_acquire), peer_host_need.load(std::memory_order_acquire));
    commit_retention_status(ev, preload);
    return ev.retain;
  }

  bool can_preload() const noexcept {
    if (is_oneshot.load(std::memory_order_acquire)) {
      degraded_reason.store("", std::memory_order_release);
      return false;
    }
    if (!is_preload_codecs.load(std::memory_order_acquire)) {
      degraded_reason.store("preload_disabled", std::memory_order_release);
      return false;
    }
    return can_keep_resident();
  }

  bool can_keep_resident() const noexcept { return eval_retention() == vram::CodecRetain::keep; }

  template <class Ptr, class Loader>
  auto& ensure_slot(Ptr& slot, Loader&& load) const {
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (slot) return *slot;
    }
    auto loaded = load();
    std::lock_guard<std::mutex> lock(state_mu);
    if (!slot) slot = std::move(loaded);
    return *slot;
  }

  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> open_text(std::size_t budget, std::size_t peer,
                                                                        bool allow_pin) const {
    const text_encoder::OpenOptions opts{
        .precision = paths.text_precision,
        .allow_pin = allow_pin,
        .load_vision = true,
        .vram_budget_bytes = budget,
        .added_tokens = model::prompt_format::added_tokens(),
        .saliency_layers = {24, 40},
        .spill_dir = paths.spill_dir,
        .plato_key = paths.plato_key,
        .target_hidden = model::text_dim,
        .peer_host_need_bytes = peer,
    };
    return text_encoder::open(paths.text_encoder, tokenizer_dir, opts);
  }

  std::unique_ptr<vae::Encoder> load_video_enc(std::size_t budget) const {
    check_file(paths.video_vae, "video VAE encoder");
    auto loaded = vae::Encoder::load(
        paths.video_vae, paths.is_vae_encode_int8 ? vae::EncodePrecision::int8_levels01 : vae::EncodePrecision::fp16);
    loaded->set_vram_budget(budget);
    return loaded;
  }

  std::unique_ptr<vae::Decoder> load_video_dec(std::size_t budget) const {
    check_file(paths.video_vae_decode, "video VAE decoder");
    return init_video_dec(vae::Decoder::load(paths.video_vae_decode, paths.vae_decode_precision, 0, nullptr, paths.spill_dir),
                          paths.vae_decode_precision, budget);
  }

  std::unique_ptr<audio_vae::HostModel> load_audio() const {
    check_file(paths.audio_vae, "audio VAE");
    return audio_vae::HostModel::load(paths.audio_vae, audio_vae::Math::tf32);
  }

  text_encoder::Encoder& ensure_text() {
    return ensure_slot(text, [&] {
      return open_text(vram_budget.load(std::memory_order_acquire), peer_host_need.load(std::memory_order_acquire),
                       can_preload());
    });
  }

  vae::Encoder& ensure_video_enc() const {
    return ensure_slot(video_enc, [&] { return load_video_enc(vram_budget.load(std::memory_order_acquire)); });
  }

  bool use_image_vae(int video_t) const {
    return video_t == 1 && !paths.image_vae.empty();
  }

  vae::Decoder& ensure_video_dec() const {
    consume_prefetch();
    return ensure_slot(video_dec, [&] { return load_video_dec(vram_budget.load(std::memory_order_acquire)); });
  }

  vae::ImageDecoder& ensure_image_dec() const {
    consume_prefetch();
    return ensure_slot(image_dec, [&] {
      check_file(paths.image_vae, "image VAE");
      return init_image_dec(vae::ImageDecoder::load(paths.image_vae, 0, nullptr, paths.spill_dir));
    });
  }

  audio_vae::HostModel& ensure_audio() {
    return ensure_slot(audio, [&] { return load_audio(); });
  }

  audio_vae::DecoderHostModel& ensure_audio_dec() const {
    consume_prefetch();
    return ensure_slot(audio_dec, [&] {
      check_file(paths.audio_vae, "audio VAE");
      return audio_vae::DecoderHostModel::load(paths.audio_vae, audio_vae::Math::tf32);
    });
  }

  void release_transient_video_enc() const {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    video_enc.reset();
  }

  void release_transient_audio() {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    audio.reset();
  }

  void release_text_scratch() const {
    if (encode_overlap_count.load(std::memory_order_acquire) > 0) return;
    std::lock_guard<std::mutex> lock(state_mu);
    if (text) text_encoder::release_scratch(*text);
  }

  void release_video_enc_gpu() const noexcept {
    std::lock_guard<std::mutex> lock(state_mu);
    if (video_enc) video_enc->release_gpu();
  }

  struct StagedCodecs {
    std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text;
    std::unique_ptr<vae::Encoder> video_enc;
    std::unique_ptr<vae::Decoder> video_dec;
    std::unique_ptr<vae::ImageDecoder> image_dec;
    std::unique_ptr<audio_vae::HostModel> audio;
  };

  StagedCodecs stage_preload(std::size_t budget, std::size_t peer) const {
    bool has_text = false, has_venc = false, has_vdec = false, has_idec = false, has_audio = false;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      has_text = (text != nullptr);
      has_venc = (video_enc != nullptr);
      has_vdec = (video_dec != nullptr);
      has_idec = (image_dec != nullptr);
      has_audio = (audio != nullptr);
    }
    auto exists = [](const fs::path& p) noexcept {
      std::error_code ec;
      return !p.empty() && fs::exists(p, ec) && !ec;
    };
    StagedCodecs s;
    if (!has_text) s.text = open_text(budget, peer, true);
    if (paths.is_image_model) {
      if (exists(paths.image_vae)) {
        if (!has_idec)
          s.image_dec = init_image_dec(vae::ImageDecoder::load(paths.image_vae, 0, nullptr, paths.spill_dir));
      } else if (!has_vdec && exists(paths.video_vae_decode)) {
        s.video_dec = load_video_dec(budget);
      }
      return s;
    }
    if (!has_venc && exists(paths.video_vae) && Safetensors(paths.video_vae).has("encoder.conv_in.weight"))
      s.video_enc = load_video_enc(budget);
    if (!has_vdec && exists(paths.video_vae_decode)) s.video_dec = load_video_dec(budget);
    if (!has_audio && exists(paths.audio_vae)) s.audio = load_audio();
    return s;
  }

  void commit_staged(StagedCodecs& s) noexcept {
    if (s.text && !text) text = std::move(s.text);
    if (s.video_enc && !video_enc) video_enc = std::move(s.video_enc);
    if (s.video_dec && !video_dec) video_dec = std::move(s.video_dec);
    if (s.image_dec && !image_dec) image_dec = std::move(s.image_dec);
    if (s.audio && !audio) audio = std::move(s.audio);
  }

  void preload_all() {
    const std::size_t peer = peer_host_need.load(std::memory_order_acquire);
    const std::size_t need = estimate_preload_host_bytes(paths, text_est_bytes);
    if (!reversible_preload_fits(paths, need, peer)) {
      degraded_reason.store("host_ram_insufficient", std::memory_order_release);
      return;
    }
    StagedCodecs staged = stage_preload(vram_budget.load(std::memory_order_acquire), peer);
    std::lock_guard<std::mutex> lock(state_mu);
    commit_staged(staged);
  }

  struct PromptInputs {
    std::vector<PrefixSheet> fitted;
    std::vector<std::vector<std::uint8_t>> guide_rgbs;
    std::vector<std::vector<std::uint8_t>> cur_vkeep;
    std::vector<text_encoder::Picture> sheet_pics;
    text_encoder::Clip clip;
    bool is_remake = false;
  };

  void prepare_prompt_inputs(const tela_inputs& in, const Geometry& g, const GazeSet* gazes, bool capture_saliency,
                             const KeyframeInputs* keyframes, int window_index, PromptInputs& out) const {
    const std::vector<tela_picture> pics = checked_sheets(in, g, "encode_prompt");
    const std::vector<tela_video> guides = checked_guides(in, g, "encode_prompt");
    if (g.is_remake) {
      out.is_remake = true;
      out.clip.prompt = in.prompt;
      const bool include_video = !g.guides.empty() && window_scope_includes(g.guides[0].window_mask, window_index);
      std::vector<int> pic_indices;
      pic_indices.reserve(pics.size() + std::size_t(g.visual_refmod_count));
      for (std::size_t si = 0; si < pics.size(); ++si)
        if (window_scope_includes(g.sheets[si].window_mask, window_index)) pic_indices.push_back(int(si) + 1);
      for (int rm = 0; rm < g.visual_refmod_count; ++rm) pic_indices.push_back(int(pics.size()) + rm + 1);
      const int prompt_frames = g.guides.empty() ? g.frames : g.guides[0].frames;
      out.clip.prefix_segments = remake_prefix_segments(prompt_frames, pic_indices, include_video);
      return;
    }

    out.fitted.reserve(pics.size() + (g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0));
    for (std::size_t i = 0; i < pics.size(); ++i) {
      if (!window_scope_includes(g.sheets[i].window_mask, window_index)) continue;
      const int qw = g.sheets[i].vision_width > 0 ? g.sheets[i].vision_width : g.sheets[i].width;
      const int qh = g.sheets[i].vision_height > 0 ? g.sheets[i].vision_height : g.sheets[i].height;
      out.fitted.push_back({qw, qh, int(i) + 1, vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, qw, qh)});
    }
    int next_label = int(pics.size()) + 1;
    if (g.has_first_frame) {
      if (!keyframes || !keyframes->first.rgb) throw std::runtime_error("encode_prompt: first_frame pixels missing");
      out.fitted.push_back({g.width, g.height, next_label++,
                            vae::fit_cover(keyframes->first.rgb, keyframes->first.width, keyframes->first.height, g.width, g.height)});
    }
    if (g.has_last_frame) {
      if (!keyframes || !keyframes->last.rgb) throw std::runtime_error("encode_prompt: last_frame pixels missing");
      out.fitted.push_back({g.width, g.height, next_label++,
                            vae::fit_cover(keyframes->last.rgb, keyframes->last.width, keyframes->last.height, g.width, g.height)});
    }

    const std::vector<tela_audio_ref> sa_in = checked_standalone_audios(in, g, "encode_prompt");
    out.guide_rgbs.resize(guides.size());
    out.clip.prompt = in.prompt;
    for (std::size_t i = 0; i < sa_in.size(); ++i)
      if (sa_in[i].pcm != nullptr && g.standalone_audios[i].cut > 0) ++out.clip.standalone_audio_count;
    out.clip.capture_saliency = capture_saliency;
    out.clip.videos.reserve(guides.size());

    int global_audio_idx = 0;
    for (std::size_t gi = 0; gi < guides.size(); ++gi) {
      const tela_video& v = guides[gi];
      const GuideGeometry& gg = g.guides[gi];
      const bool has_soundtrack = (v.audio != nullptr && gg.audio.cut > 0);
      const int guide_audio_idx = has_soundtrack ? ++global_audio_idx : 0;
      if (!window_scope_includes(gg.window_mask, window_index)) continue;
      int sampled_count = 0;
      if (gg.frames > 0 && v.rgb) {
        const std::size_t raw_frame_bytes = std::size_t(v.height) * v.width * 3;
        std::vector<std::uint8_t> raw_sampled;
        raw_sampled.reserve(std::size_t((gg.frames + 11) / 12) * raw_frame_bytes);
        for (int f = 0; f < gg.frames; f += 12, ++sampled_count) {
          const std::uint8_t* src = v.rgb + std::size_t(f) * raw_frame_bytes;
          raw_sampled.insert(raw_sampled.end(), src, src + raw_frame_bytes);
        }
        out.guide_rgbs[gi] = vae::fit_guide(
            raw_sampled.data(), sampled_count, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
      }
      text_encoder::Video video;
      video.has_soundtrack = has_soundtrack;
      video.label_index = int(gi) + 1;
      video.audio_label_index = guide_audio_idx;
      if (sampled_count > 0) {
        const std::size_t fit_frame_bytes = std::size_t(gg.height) * gg.width * 3;
        video.frames.reserve(sampled_count);
        for (int i = 0; i < sampled_count; ++i)
          video.frames.push_back({out.guide_rgbs[gi].data() + std::size_t(i) * fit_frame_bytes, gg.height, gg.width, {}});
        if (gazes && gi < gazes->guides.size() && !gazes->guides[gi].vlm_keep.empty()) {
          video.vision_keep = guide_vlm_keep(gazes->guides[gi], gg.frames, gg.height / 32, gg.width / 32,
                                             (sampled_count + 1) / 2, 24.0, 2.0);
        }
      }
      out.clip.videos.push_back(std::move(video));
    }

    if (gazes) {
      out.cur_vkeep.reserve(out.fitted.size());
      for (const PrefixSheet& fs : out.fitted) {
        const int src = fs.label_index - 1;
        if (src >= 0 && std::size_t(src) < gazes->sheets.size() && !gazes->sheets[src].vlm_keep.empty())
          out.cur_vkeep.push_back(sheet_vlm_keep(gazes->sheets[src], fs.height / 32, fs.width / 32));
        else
          out.cur_vkeep.emplace_back();
      }
    }

    out.sheet_pics.reserve(out.fitted.size());
    for (std::size_t i = 0; i < out.fitted.size(); ++i)
      out.sheet_pics.push_back({out.fitted[i].rgb.data(), out.fitted[i].height, out.fitted[i].width,
                                gazes ? out.cur_vkeep[i] : std::vector<std::uint8_t>{}, out.fitted[i].label_index});
  }

  std::optional<Prompt> try_prompt_disk_cache(std::string_view picture_label,
                                              std::span<const text_encoder::Picture> sheets,
                                              const text_encoder::Clip& clip, std::string* key_out = nullptr) const {
    if (clip.capture_saliency || !prompt_store.enabled()) return std::nullopt;
    std::string key = prompt_blob_key({
        .text_encoder = paths.text_encoder,
        .tokenizer_dir = tokenizer_dir,
        .plato_key = paths.plato_key,
        .text_precision = paths.text_precision,
        .picture_label = picture_label,
        .sheets = sheets,
        .clip = &clip,
    });
    std::vector<std::byte> blob;
    Prompt hit;
    if (prompt_store.load(key, blob) && unpack_prompt(blob, hit)) {
      log("text_encoder", "prompt_cache=hit");
      return hit;
    }
    if (key_out) *key_out = std::move(key);
    return std::nullopt;
  }

  template <class RunLive>
  Prompt encode_prompt_cached(bool use_cache, std::string_view picture_label,
                              std::span<const text_encoder::Picture> sheets,
                              const text_encoder::Clip& clip, RunLive&& run_live) {
    const bool use_disk = use_cache && !clip.capture_saliency && prompt_store.enabled();
    std::string key;
    if (use_disk) {
      if (std::optional<Prompt> hit = try_prompt_disk_cache(picture_label, sheets, clip, &key)) return *hit;
    }
    Prompt out = run_live();
    if (use_disk && !key.empty()) prompt_store.store(key, pack_prompt(out));
    return out;
  }

  void decode_audio_to(Decoded& out, std::span<const float> audio, int audio_t, float audio_scale, Arena& arena,
                       cudaStream_t stream) const {
    audio_vae::DecoderHostModel& dec = ensure_audio_dec();
    std::vector<float> scaled;
    const float* z_ptr = audio.data();
    if (audio_scale != 1.f && audio_scale != 0.f) {
      scaled.assign(audio.begin(), audio.end());
      const float inv = 1.f / audio_scale;
      for (float& v : scaled) v *= inv;
      z_ptr = scaled.data();
    }
    ensure_arena(arena, audio_vae::decode_scratch_bytes(dec, audio_t));
    out.audio = audio_vae::decode(dec, z_ptr, audio_t, arena.at(0), stream);
    out.audio_rate = audio_vae::k_sample_rate;
    const std::size_t target_samples = std::size_t(std::nearbyint(out.frame_count / 24.0 * audio_vae::k_sample_rate));
    if (out.audio.size() > target_samples * 2) out.audio.resize(target_samples * 2);
  }

  void decode_video_to_sink(std::span<const float> video, int t, int h, int w, Arena& arena, cudaStream_t stream,
                            FrameSink* sink, const std::atomic<bool>* cancel, Decoded& out) const {
    VideoAudioSource audio_src{};
    if (!out.audio.empty() && out.audio_rate > 0) {
      audio_src.kind = AudioSourceKind::pcm_f32;
      audio_src.pcm = {out.audio.data(), int(out.audio.size() / 2), out.audio_rate};
    }
    std::optional<MemoryFrameSink> mem_sink;
    FrameSink* active = sink ? sink : (mem_sink.emplace(), static_cast<FrameSink*>(&*mem_sink));
    if (use_image_vae(t)) {
      vae::ImageDecoder& dec_img = ensure_image_dec();
      out.vae_label = std::format("{} (MiniMaxH3ImageVAE {}L {}d 2D)", paths.image_vae.filename().string(),
                                  dec_img.num_layers(), dec_img.dim());
      log("decode", "image_vae: " + out.vae_label);
      ensure_arena(arena, dec_img.scratch_bytes(h, w));
      active->open(out.width, out.height, out.frame_count, 24.0, audio_src);
      throw_if_cancelled(cancel);
      const std::vector<std::uint8_t> rgb = dec_img.decode(video.data(), h, w, arena.at(0), arena.capacity(), stream);
      active->write_frame(rgb.data());
      active->finish();
    } else {
      vae::Decoder& dec_vid = ensure_video_dec();
      out.vae_label = std::format("{} (ViT3DDecoder {})", paths.video_vae_decode.filename().string(),
                                  vae_dec_label(paths.vae_decode_precision));
      log("decode", "video_vae: " + out.vae_label);
      ensure_arena(arena, dec_vid.scratch_bytes(t, h, w, arena.capacity()));
      active->open(out.width, out.height, out.frame_count, 24.0, audio_src);
      auto write_cb = [](void* raw, const std::uint8_t* rgb, int) { static_cast<FrameSink*>(raw)->write_frame(rgb); };
      dec_vid.decode(video.data(), t, h, w, arena.at(0), arena.capacity(), stream, +write_cb, active, cancel);
      active->finish();
    }
    if (mem_sink) out.frames = std::move(mem_sink->frames());
  }

  void apply_budget(std::size_t budget, bool preload, std::size_t peer_need, bool oneshot) {
    cancel_and_drain();
    const RetentionEval ev = probe_retention(preload, oneshot, budget, peer_need);
    StagedCodecs staged = (preload && ev.retain == vram::CodecRetain::keep) ? stage_preload(budget, peer_need)
                                                                            : StagedCodecs{};
    {
      std::lock_guard<std::mutex> lock(state_mu);
      vram_budget.store(budget, std::memory_order_release);
      is_preload_codecs.store(preload, std::memory_order_release);
      is_oneshot.store(oneshot, std::memory_order_release);
      peer_host_need.store(peer_need, std::memory_order_release);
      logged_degraded.store(false, std::memory_order_release);
      commit_staged(staged);
      if (ev.retain != vram::CodecRetain::keep) {
        text.reset();
        video_enc.reset();
        video_dec.reset();
        image_dec.reset();
        audio.reset();
        audio_dec.reset();
      } else {
        if (text) text_encoder::set_vram_budget(*text, budget);
        if (video_enc) video_enc->set_vram_budget(budget);
        if (video_dec) video_dec->set_vram_budget(budget);
        if (image_dec) image_dec->set_vram_budget(budget);
      }
    }
    commit_retention_status(ev, preload);
  }
};

bool Codecs::should_overlap_encode() const {
  if (gpu::is_paced()) return false;
  if (!impl_->has_resident_text()) return false;
  const std::size_t need = impl_->overlap_need_bytes.load(std::memory_order_acquire);
  if (need == 0) return false;
  try {
    gpu::DeviceGuard dg(impl_->device);
    const std::size_t usable =
        vram::usable_bytes(impl_->device, 0, impl_->vram_budget.load(std::memory_order_acquire));
    return usable >= need;
  } catch (...) {
    return false;
  }
}

void Codecs::set_encode_overlap(bool active) noexcept {
  if (active) impl_->encode_overlap_count.fetch_add(1, std::memory_order_acq_rel);
  else impl_->encode_overlap_count.fetch_sub(1, std::memory_order_acq_rel);
}

Codecs::Codecs(const CodecPaths& paths) {
  if (!paths.text_encoder.empty()) check_file(paths.text_encoder, "text encoder");
  if (!paths.plato_key.empty()) check_file(paths.plato_key, "PlatoKey");
  if (!paths.image_vae.empty()) check_file(paths.image_vae, "image VAE");
  impl_ = std::make_unique<Impl>(paths);
}

Codecs::~Codecs() = default;

void Codecs::configure(std::size_t vram_budget, bool is_preload_codecs, std::size_t peer_host_need_bytes,
                       bool is_oneshot) {
  impl_->apply_budget(vram_budget, is_preload_codecs, peer_host_need_bytes, is_oneshot);
}

void Codecs::set_peer_host_need(std::size_t peer_host_need_bytes) noexcept {
  impl_->peer_host_need.store(peer_host_need_bytes, std::memory_order_release);
}

bool Codecs::host_fits_codecs(const CodecPaths& paths) noexcept {
  const std::size_t text_bytes =
      paths.text_encoder.empty() ? 0 : text_encoder::estimate_host_bytes(paths.text_encoder, paths.text_precision);
  return reversible_preload_fits(paths, estimate_preload_host_bytes(paths, text_bytes), paths.peer_host_need_bytes);
}

bool Codecs::has_resident_text() const noexcept { return impl_->has_resident_text(); }

bool Codecs::can_preload_text() const noexcept {
  if (impl_->is_oneshot.load(std::memory_order_acquire)) return false;
  const bool preload = impl_->is_preload_codecs.load(std::memory_order_acquire);
  if (!preload) return false;
  return impl_->probe_retention(preload, false, impl_->vram_budget.load(std::memory_order_acquire),
                                impl_->peer_host_need.load(std::memory_order_acquire))
             .retain == vram::CodecRetain::keep;
}

bool Codecs::is_comfy_nvfp4_text() const noexcept { return impl_->is_comfy_nvfp4; }

text_encoder::WeightPrecision Codecs::text_precision() const noexcept { return impl_->paths.text_precision; }

text_encoder::Config Codecs::text_config() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->state_mu);
  return impl_->text ? text_encoder::config(*impl_->text) : impl_->probed_text_cfg;
}

std::size_t Codecs::text_estimated_host_bytes() const noexcept { return impl_->text_est_bytes; }

std::size_t Codecs::peer_host_need_bytes() const noexcept {
  return impl_->peer_host_need.load(std::memory_order_acquire);
}

std::string format_preload_degraded_log(std::size_t need_bytes, const os::HostBudget& budget) {
  constexpr double k_gib = double(std::size_t(1) << 30);
  const std::size_t reserve_base =
      budget.budget_cap_bytes > 0 ? std::min(budget.total_bytes, budget.budget_cap_bytes) : budget.total_bytes;
  const std::size_t reserve_bytes = os::host_reserve_bytes(reserve_base);
  return std::format("preload_codecs degraded to disk (reason=host_ram_insufficient need_gib={:.2f} avail_gib={:.2f} "
                     "reserve_gib={:.2f} total_gib={:.2f})",
                     double(need_bytes) / k_gib, double(budget.avail_bytes) / k_gib, double(reserve_bytes) / k_gib,
                     double(budget.total_bytes) / k_gib);
}

ResidencyStatus Codecs::residency_status() const noexcept {
  ResidencyStatus st{};
  st.has_aux_stages = true;
  st.preload_requested = impl_->is_preload_codecs.load(std::memory_order_acquire);
  st.aux_evictions = impl_->aux_evictions.load(std::memory_order_relaxed);
  st.degraded_reason = impl_->degraded_reason.load(std::memory_order_acquire);
  std::lock_guard<std::mutex> lock(impl_->state_mu);
  const bool has_text = (impl_->text != nullptr);
  const bool has_any_vae = (impl_->video_enc != nullptr || impl_->video_dec != nullptr || impl_->image_dec != nullptr ||
                            impl_->audio != nullptr || impl_->audio_dec != nullptr);
  st.aux_resident = has_text || has_any_vae;
  if (has_text) {
    st.aux_tier = text_encoder::host_tier(*impl_->text);
    st.host_resident_bytes += text_encoder::host_allocated_bytes(*impl_->text);
    st.spill_bytes += text_encoder::host_spill_bytes(*impl_->text);
  } else if (has_any_vae) {
    st.aux_tier = os::HostTier::host_pageable;
  } else {
    st.aux_tier = os::HostTier::disk;
  }
  if (impl_->video_dec) st.host_resident_bytes += vae::Decoder::host_bytes(impl_->paths.vae_decode_precision);
  if (impl_->image_dec) st.host_resident_bytes += impl_->image_dec->host_bytes();
  if (impl_->audio_dec) st.host_resident_bytes += audio_vae::decode_weight_bytes();
  if (impl_->audio) st.host_resident_bytes += impl_->audio->weight_bytes;
  return st;
}

void Codecs::check_required(bool need_video_enc, bool need_video_dec, bool need_image_dec, bool need_audio) const {
  if (need_video_enc) check_file(impl_->paths.video_vae, "video VAE encoder");
  if (need_video_dec) check_file(impl_->paths.video_vae_decode, "video VAE decoder");
  if (need_image_dec) check_file(impl_->paths.image_vae, "image VAE");
  if (need_audio) check_file(impl_->paths.audio_vae, "audio VAE");
}

void Codecs::start_prep(const tela_inputs& in, const Geometry& g, bool need_guide, bool need_sound) {
  clear_prep();
  const std::vector<tela_video> guides = checked_guides(in, g, "start_prep");
  const std::vector<tela_audio_ref> sa_in = checked_standalone_audios(in, g, "start_prep");
  if (need_guide && g.has_any_vae_guide()) {
    impl_->prep_guides_rgb = std::async(std::launch::async, [guides, g_guides = g.guides, is_remake = g.is_remake] {
      std::vector<std::vector<std::uint8_t>> out;
      out.reserve(guides.size());
      for (std::size_t i = 0; i < guides.size(); ++i) {
        if (g_guides[i].is_prompt_only) {
          out.emplace_back();
          continue;
        }
        out.push_back(fit_guide_rgb(guides[i], g_guides[i], is_remake));
      }
      return out;
    });
  }
  if (need_sound && g.has_any_vae_audio()) {
    impl_->prep_sound_waves = std::async(
        std::launch::async, [guides, g_guides = g.guides, sa_in, g_sa = g.standalone_audios] {
          return resample_sound_waves(guides, g_guides, sa_in, g_sa);
        });
  }
}

void Codecs::clear_prep() {
  drain_future(impl_->prep_guides_rgb);
  drain_future(impl_->prep_sound_waves);
}

void Codecs::finish_encode() {
  clear_prep();
  impl_->release_text_scratch();
  const vram::CodecRetain retain = impl_->eval_retention();
  if (retain != vram::CodecRetain::keep) {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    const bool had_text = impl_->text != nullptr;
    impl_->text.reset();
    impl_->video_enc.reset();
    impl_->audio.reset();
    if (had_text) {
      if (retain != vram::CodecRetain::oneshot) {
        impl_->aux_evictions.fetch_add(1, std::memory_order_relaxed);
        perf::state().record_text_eviction();
        log("codecs", "evicted text_encoder after encode");
      } else {
        log("codecs", "released text_encoder after encode (oneshot)");
      }
    }
  } else {
    impl_->release_video_enc_gpu();
  }
}

void Codecs::finish_decode() {
  impl_->cancel_and_drain();
  const bool keep = impl_->can_keep_resident();
  const bool tight_host =
      keep && os::plan_host_tier(std::size_t(512) << 20, std::size_t(512) << 20,
                                 cuda::probe_host_budget(impl_->device)) != os::HostTier::host_pinned;
  std::lock_guard<std::mutex> lock(impl_->state_mu);
  if (!keep) {
    impl_->video_dec.reset();
    impl_->image_dec.reset();
    impl_->audio_dec.reset();
  } else if (tight_host) {
    if (impl_->video_dec) impl_->video_dec->release_gpu();
    if (impl_->image_dec) impl_->image_dec->release_gpu();
    if (impl_->audio_dec) impl_->audio_dec->uploader.release_gpu();
  }
}

GazeSet Codecs::gaze(const tela_inputs& in, const Geometry& g, const CodecOpsdSettings& settings) const {
  const std::vector<tela_picture> pics = checked_sheets(in, g, "gaze");
  const std::vector<tela_video> guides = checked_guides(in, g, "gaze");
  std::vector<std::future<Gaze>> guide_futs;
  guide_futs.reserve(guides.size());
  std::vector<std::size_t> gaze_slot(guides.size(), std::size_t(-1));
  for (std::size_t i = 0; i < guides.size(); ++i) {
    if (g.guides[i].is_prompt_only) continue;
    gaze_slot[i] = guide_futs.size();
    const tela_video& v = guides[i];
    const GuideGeometry& gg = g.guides[i];
    guide_futs.push_back(std::async(std::launch::async, [v, gg, settings] {
      const std::vector<std::uint8_t> rgb =
          vae::fit_guide(v.rgb, gg.frames, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
      return codec_gaze(rgb.data(), gg.frames, gg.height, gg.width, settings.video_drop, settings.is_vlm_drop);
    }));
  }
  GazeSet out;
  out.sheets.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    out.sheets.push_back({});
    if (g.sheets[i].is_prompt_only) continue;
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    out.sheets.back() = codec_gaze(rgb.data(), 1, sh, sw, std::nullopt, settings.is_vlm_drop);
  }
  out.guides.resize(guides.size());
  for (std::size_t i = 0; i < guides.size(); ++i)
    if (gaze_slot[i] != std::size_t(-1)) out.guides[i] = guide_futs[gaze_slot[i]].get();
  return out;
}

std::optional<Prompt> Codecs::try_load_cached_prompt(const tela_inputs& in, const Geometry& g, const GazeSet* gazes,
                                                     bool capture_saliency, std::string_view picture_label,
                                                     const KeyframeInputs* keyframes, int window_index) const {
  if (capture_saliency || !impl_->prompt_store.enabled()) return std::nullopt;
  Impl::PromptInputs pi;
  impl_->prepare_prompt_inputs(in, g, gazes, capture_saliency, keyframes, window_index, pi);
  return impl_->try_prompt_disk_cache(picture_label, pi.is_remake ? std::span<const text_encoder::Picture>{} : pi.sheet_pics,
                                      pi.clip);
}

Prompt Codecs::encode_prompt(const tela_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream,
                             bool use_prefix_cache, const GazeSet* gazes, bool capture_saliency,
                             std::string_view picture_label, const KeyframeInputs* keyframes, int window_index) {
  auto acquire_run_stream = [&] {
    const bool overlapped = impl_->encode_overlap_count.load(std::memory_order_acquire) > 0;
    if (!overlapped) {
      arena.release();
      impl_->release_video_enc_gpu();
    }
    return overlapped ? impl_->ensure_prompt_stream() : stream;
  };
  Impl::PromptInputs pi;
  impl_->prepare_prompt_inputs(in, g, gazes, capture_saliency, keyframes, window_index, pi);
  if (pi.is_remake) {
    return impl_->encode_prompt_cached(use_prefix_cache, picture_label, {}, pi.clip, [&] {
      cudaStream_t run_stream = acquire_run_stream();
      log("text_encoder", "mode=remake_text_only");
      text_encoder::Encoder& enc = impl_->ensure_text();
      text_encoder::Batch batch =
          model::prompt_format::encode(enc, std::span<const text_encoder::Picture>{}, std::span(&pi.clip, 1),
                                       std::nullopt, run_stream, false, picture_label);
      return Prompt{std::move(batch.prompts[0].states), std::move(batch.prompts[0].tags)};
    });
  }

  return impl_->encode_prompt_cached(use_prefix_cache, picture_label, pi.sheet_pics, pi.clip, [&] {
    cudaStream_t run_stream = acquire_run_stream();
    const bool is_prefix_hit = use_prefix_cache && impl_->prefix && impl_->prefix_sheets == pi.fitted &&
                               impl_->prefix_vkeep == pi.cur_vkeep && impl_->prefix_picture_label == picture_label;
    std::optional<text_encoder::Prefix> cached;
    if (is_prefix_hit) {
      cached = std::move(*impl_->prefix);
      impl_->prefix.reset();
    }
    log("text_encoder", std::string("prefix=") + (is_prefix_hit ? "hit" : "miss"));

    text_encoder::Encoder& enc = impl_->ensure_text();
    text_encoder::Batch batch = model::prompt_format::encode(enc, pi.sheet_pics, std::span(&pi.clip, 1),
                                                             std::move(cached), run_stream, use_prefix_cache,
                                                             picture_label);
    if (use_prefix_cache && !batch.prefix.kv.empty()) {
      impl_->prefix = std::move(batch.prefix);
      impl_->prefix_sheets = std::move(pi.fitted);
      impl_->prefix_vkeep = std::move(pi.cur_vkeep);
      impl_->prefix_picture_label = std::string(picture_label);
    }

    Prompt out;
    out.states = std::move(batch.prompts[0].states);
    out.tags = std::move(batch.prompts[0].tags);
    out.keep = std::move(batch.prompts[0].keep);
    if (capture_saliency) {
      out.attn_l24 = std::move(batch.prompts[0].attn_l24);
      out.attn_l40 = std::move(batch.prompts[0].attn_l40);
      out.vision_rows = std::move(batch.prompts[0].vision_rows);
      out.sheet_vision_count = batch.prompts[0].sheet_vision_count;
      out.guide_blocks = (pi.clip.videos.size() == 1) ? int((pi.clip.videos[0].frames.size() + 1) / 2) : 0;
    }
    return out;
  });
}

std::vector<Sheet> Codecs::encode_sheets(const tela_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<tela_picture> pics = checked_sheets(in, g, "encode_sheets");
  if (pics.empty()) return {};
  std::vector<Sheet> out;
  out.reserve(pics.size());
  if (!g.has_any_vae_sheet()) {
    for (const SheetGeometry& sg : g.sheets) out.push_back({{}, sg.height / 16, sg.width / 16, {}});
    return out;
  }
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  for (std::size_t i = 0; i < pics.size(); ++i) {
    if (g.sheets[i].is_prompt_only) {
      out.push_back({{}, g.sheets[i].height / 16, g.sheets[i].width / 16, {}});
      continue;
    }
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    ensure_arena(arena, enc.scratch_bytes(1, sh, sw));
    std::vector<float> latent = enc.encode(rgb.data(), 1, sh, sw, arena.at(0), arena.capacity(), stream);
    out.push_back(Sheet{std::move(latent), sh / 16, sw / 16, {}});
  }
  return out;
}

std::vector<Keyframe> Codecs::encode_keyframes(const KeyframeInputs& keyframes, const Geometry& g, Arena& arena,
                                               cudaStream_t stream) {
  if (!g.has_keyframes()) return {};
  if (!g.pins.empty() && keyframes.pinned.size() != g.pins.size())
    throw std::runtime_error("encode_keyframes: pin count does not match reference sheet count");
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(1, g.height, g.width));
  std::vector<Keyframe> out;
  out.reserve(g.pins.size() + (g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0));
  for (std::size_t i = 0; i < g.pins.size(); ++i) {
    const tela_picture& pic = keyframes.pinned[i];
    if (!pic.rgb) throw std::runtime_error("encode_keyframes: pinned sheet pixels missing");
    const bool same_size = pic.width == g.width && pic.height == g.height;
    const std::vector<std::uint8_t> rgb =
        same_size ? std::vector<std::uint8_t>{} : vae::fit_cover(pic.rgb, pic.width, pic.height, g.width, g.height);
    std::vector<float> latent =
        enc.encode(same_size ? pic.rgb : rgb.data(), 1, g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.push_back(Keyframe{g.pins[i], std::move(latent), 1, g.height / 16, g.width / 16});
  }
  std::vector<std::uint8_t> first_rgb;
  std::size_t first_idx = 0;
  if (g.has_first_frame) {
    if (!keyframes.first.rgb) throw std::runtime_error("encode_keyframes: first_frame pixels missing");
    first_rgb = vae::fit_cover(keyframes.first.rgb, keyframes.first.width, keyframes.first.height, g.width, g.height);
    std::vector<float> latent = enc.encode(first_rgb.data(), 1, g.height, g.width, arena.at(0), arena.capacity(), stream);
    first_idx = out.size();
    out.push_back(Keyframe{0, std::move(latent), 1, g.height / 16, g.width / 16});
  }
  if (g.has_last_frame) {
    if (!keyframes.last.rgb) throw std::runtime_error("encode_keyframes: last_frame pixels missing");
    std::vector<std::uint8_t> last_rgb =
        vae::fit_cover(keyframes.last.rgb, keyframes.last.width, keyframes.last.height, g.width, g.height);
    std::vector<float> latent =
        (!first_rgb.empty() && last_rgb == first_rgb)
            ? out[first_idx].latent
            : enc.encode(last_rgb.data(), 1, g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.push_back(Keyframe{g.frames - 1, std::move(latent), 1, g.height / 16, g.width / 16});
  }
  return out;
}

std::vector<Guide> Codecs::encode_guides(const tela_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<tela_video> guides = checked_guides(in, g, "encode_guides");
  if (guides.empty()) {
    impl_->prep_guides_rgb.reset();
    return {};
  }
  std::vector<Guide> out;
  out.reserve(guides.size());
  if (!g.has_any_vae_guide()) {
    impl_->prep_guides_rgb.reset();
    for (const GuideGeometry& gg : g.guides)
      out.push_back({{}, vae::Encoder::latent_frames(gg.frames), gg.height / 16, gg.width / 16, {}, {}});
    return out;
  }
  const std::vector<std::vector<std::uint8_t>> rgbs = await_or_run(impl_->prep_guides_rgb, [&] {
    std::vector<std::vector<std::uint8_t>> out;
    out.reserve(guides.size());
    for (std::size_t i = 0; i < guides.size(); ++i) {
      if (g.guides[i].is_prompt_only) {
        out.emplace_back();
        continue;
      }
      out.push_back(fit_guide_rgb(guides[i], g.guides[i], g.is_remake));
    }
    return out;
  });
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const GuideGeometry& gg = g.guides[i];
    if (gg.is_prompt_only) {
      out.push_back({{}, vae::Encoder::latent_frames(gg.frames), gg.height / 16, gg.width / 16, {}, {}});
      continue;
    }
    ensure_arena(arena, enc.scratch_bytes(gg.frames, gg.height, gg.width));
    std::vector<float> latent = enc.encode(rgbs[i].data(), gg.frames, gg.height, gg.width,
                                                 arena.at(0), arena.capacity(), stream);
    out.push_back(Guide{std::move(latent), vae::Encoder::latent_frames(gg.frames), gg.height / 16, gg.width / 16, {}, {}});
  }
  impl_->release_transient_video_enc();
  return out;
}

std::size_t Codecs::canvas_encode_scratch_bytes(int frames, int height, int width) const {
  vae::Encoder& enc = impl_->ensure_video_enc();
  return enc.weights_bytes(frames) + enc.scratch_bytes(frames, height, width);
}

std::vector<float> Codecs::encode_canvas(const std::uint8_t* rgb, int frames, int height, int width, Arena& arena,
                                         cudaStream_t stream) {
  if (!rgb || frames <= 0 || height <= 0 || width <= 0)
    throw std::invalid_argument("encode_canvas: invalid canvas dimensions");
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(frames, height, width));
  std::vector<float> latent =
      enc.encode(rgb, frames, height, width, arena.at(0), arena.capacity(), stream);
  impl_->release_transient_video_enc();
  return latent;
}

Sound Codecs::encode_sound(const tela_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<tela_video> guides = checked_guides(in, g, "encode_sound");
  const std::vector<tela_audio_ref> sa_in = checked_standalone_audios(in, g, "encode_sound");
  const bool need_remake_sound = g.is_remake && g.audio_t > 0 && g.target_audio_samples > 0;
  if (!g.has_any_vae_audio() && !need_remake_sound) {
    impl_->prep_sound_waves.reset();
    return Sound{};
  }
  SoundWaves waves;
  if (g.has_any_vae_audio()) {
    waves = await_or_run(impl_->prep_sound_waves, [&] {
      return resample_sound_waves(guides, g.guides, sa_in, g.standalone_audios);
    });
  } else {
    impl_->prep_sound_waves.reset();
  }
  impl_->release_text_scratch();
  impl_->release_video_enc_gpu();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  if (g.is_remake) {
    const int total_steps = g.target_audio_samples / audio_vae::k_step_samples;
    ensure_arena(arena, audio_vae::scratch_bytes(aud, total_steps));
    const audio_vae::Wave empty_wave{};
    const audio_vae::Wave& w = (!waves.guides.empty() && waves.guides[0].count > 0) ? waves.guides[0] : empty_wave;
    std::vector<float> full = audio_vae::encode(aud, w, {0, total_steps}, arena.at(0), stream);
    impl_->release_transient_audio();
    if (total_steps != g.audio_t) {
      std::vector<float> sliced(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * g.audio_t, 0.f);
      const int keep_steps = std::min(total_steps, g.audio_t);
      for (int c = 0; c < audio_vae::k_channels * audio_vae::k_streams; ++c)
        std::copy_n(full.data() + std::size_t(c) * total_steps, keep_steps, sliced.data() + std::size_t(c) * g.audio_t);
      full = std::move(sliced);
    }
    return Sound{{}, {}, AudioTrack{std::move(full), g.audio_t}};
  }

  const bool guide_is_target = g.guides.size() == 1 && !g.guides[0].is_prompt_only && g.standalone_audios.empty();
  const bool standalone_is_target = g.standalone_audios.size() == 1;
  int max_steps = 0;
  auto track_max = [&](int rt, bool is_target) {
    if (rt > 0) max_steps = std::max(max_steps, is_target ? std::max(rt, g.audio_t) : rt);
  };
  for (const GuideGeometry& gg : g.guides)
    if (!gg.is_prompt_only) track_max(gg.audio.reference_t, guide_is_target);
  for (const AudioGeometry& ag : g.standalone_audios) track_max(ag.reference_t, standalone_is_target);
  ensure_arena(arena, audio_vae::scratch_bytes(aud, max_steps));
  Sound out;
  auto encode_track = [&](const audio_vae::Wave& w, const AudioGeometry& ag, bool is_target) -> AudioTrack {
    if (ag.reference_t <= 0) return {};
    const audio_vae::Crop ref_crop{ag.reference_offset, ag.reference_t};
    if (!is_target) return {audio_vae::encode(aud, w, ref_crop, arena.at(0), stream), ref_crop.steps};
    std::vector<std::vector<float>> latents =
        audio_vae::encode(aud, w, {ref_crop, audio_vae::Crop{0, g.audio_t}}, arena.at(0), stream);
    out.target = {std::move(latents[1]), g.audio_t};
    return {std::move(latents[0]), ref_crop.steps};
  };
  out.guide_refs.resize(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i)
    if (!g.guides[i].is_prompt_only)
      out.guide_refs[i] = encode_track(waves.guides[i], g.guides[i].audio, guide_is_target);
  out.standalone_refs.resize(g.standalone_audios.size());
  for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
    out.standalone_refs[i] = encode_track(waves.standalone[i], g.standalone_audios[i], standalone_is_target);
  impl_->release_transient_audio();
  return out;
}

std::pair<std::vector<float>, int> Codecs::encode_audio_ref(const float* pcm, int samples, int channels, int rate,
                                                            Arena& arena, cudaStream_t stream) {
  if (!pcm || samples <= 0 || channels < 1 || channels > 2 || rate <= 0)
    throw std::runtime_error("encode_audio_ref: invalid PCM audio");
  const audio_vae::Wave wave = audio_vae::resample(pcm, samples, channels, rate);
  const audio_vae::Crop full = audio_vae::reference_crop(wave.count);
  if (full.steps < 1) throw std::runtime_error("encode_audio_ref: audio is shorter than one 25 ms latent frame");
  impl_->release_text_scratch();
  impl_->release_video_enc_gpu();
  std::vector<float> out = encode_audio_chunks(impl_->ensure_audio(), wave, full.first_sample, full.steps, arena, stream);
  impl_->release_transient_audio();
  return {std::move(out), full.steps};
}

std::vector<float> Codecs::encode_audio_ref_aligned(const float* pcm, int samples, int channels, int rate,
                                                    int want_steps, Arena& arena, cudaStream_t stream) {
  if (!pcm || samples <= 0 || channels < 1 || channels > 2 || rate <= 0 || want_steps <= 0)
    throw std::runtime_error("encode_audio_ref_aligned: invalid PCM audio or step count");
  const audio_vae::Wave wave = audio_vae::resample(pcm, samples, channels, rate);
  impl_->release_text_scratch();
  impl_->release_video_enc_gpu();
  std::vector<float> out = encode_audio_chunks(impl_->ensure_audio(), wave, 0, want_steps, arena, stream);
  impl_->release_transient_audio();
  return out;
}

std::size_t Codecs::encode_scratch_bytes(const Geometry& g, bool need_prompt, bool need_sheet, bool need_guide,
                                         bool need_sound, bool need_keyframes) const {
  std::size_t vae_need = 0;
  if (need_guide && g.has_any_vae_guide()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    for (const GuideGeometry& gg : g.guides)
      if (!gg.is_prompt_only)
        vae_need = std::max(vae_need, enc.weights_bytes(gg.frames) + enc.scratch_bytes(gg.frames, gg.height, gg.width));
  }
  if (need_sheet && g.has_any_vae_sheet()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    for (const SheetGeometry& s : g.sheets)
      if (!s.is_prompt_only)
        vae_need = std::max(vae_need, enc.weights_bytes(1) + enc.scratch_bytes(1, s.height, s.width));
  }
  if (need_keyframes && g.has_keyframes()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    vae_need = std::max(vae_need, enc.weights_bytes(1) + enc.scratch_bytes(1, g.height, g.width));
  }
  const bool need_remake_sound = g.is_remake && g.audio_t > 0 && g.target_audio_samples > 0;
  if (need_sound && g.audio_t > 0 && (g.has_any_vae_audio() || need_remake_sound))
    vae_need = std::max(vae_need, std::size_t(750) << 20);

  std::size_t text_need = 0;
  if (need_prompt) {
    const auto prec = impl_->paths.text_precision;
    text_encoder::Config te_cfg = text_encoder::Config::qwen3vl_32b();
    {
      std::lock_guard<std::mutex> lock(impl_->state_mu);
      if (impl_->text) te_cfg = text_encoder::config(*impl_->text);
    }
    if (g.is_remake) {
      text_need = text_encoder::estimate_vram_bytes(prec, 512, 0, 0,
                                                    impl_->vram_budget.load(std::memory_order_acquire), false, te_cfg);
    } else {
      int sheet_vtokens = 0;
      for (const SheetGeometry& s : g.sheets) {
        const int qw = s.vision_width > 0 ? s.vision_width : s.width;
        const int qh = s.vision_height > 0 ? s.vision_height : s.height;
        sheet_vtokens += (qh / 32) * (qw / 32);
      }
      const int kf_count = (g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0);
      sheet_vtokens += kf_count * (g.height / 32) * (g.width / 32);
      int guide_vtokens = 0;
      for (const GuideGeometry& gg : g.guides) {
        const int sampled = gg.frames > 0 ? (gg.frames + 11) / 12 : 0;
        guide_vtokens += ((sampled + 1) / 2) * (gg.height / 32) * (gg.width / 32);
      }
      const int vision_rows = sheet_vtokens + guide_vtokens;
      const int cached_rows = sheet_vtokens > 0 ? sheet_vtokens + 16 : 0;
      const int extra_text = (g.guides.size() > 1 ? int(g.guides.size()) * 16 : 0) +
                             (g.standalone_audios.size() > 1 ? int(g.standalone_audios.size()) * 8 : 0);
      text_need = text_encoder::estimate_vram_bytes(prec, vision_rows + 160 + extra_text, vision_rows, cached_rows,
                                                    impl_->vram_budget.load(std::memory_order_acquire), true, te_cfg);
    }
  }

  impl_->overlap_need_bytes.store(
      (need_prompt && vae_need > 0) ? (vae_need + text_need + k_overlap_headroom_bytes) : 0,
      std::memory_order_release);
  return std::max(vae_need, text_need);
}

void Codecs::PrefetchGuard::cancel() noexcept {
  if (codecs_ && codecs_->impl_) codecs_->impl_->cancel_and_drain();
  codecs_ = nullptr;
}

Codecs::PrefetchGuard Codecs::prefetch(std::span<const Stage> stages, int threads) const {
  impl_->cancel_and_drain();
  if (stages.empty()) return {};

  std::vector<Stage> todo;
  todo.reserve(stages.size());
  {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    for (Stage st : stages) {
      if (std::find(todo.begin(), todo.end(), st) != todo.end()) continue;
      if (st == Stage::video_dec && !impl_->video_dec && impl_->paths.vae_decode_precision != vae::DecodePrecision::int4)
        todo.push_back(st);
      else if (st == Stage::image_dec && !impl_->image_dec && !impl_->paths.image_vae.empty()) todo.push_back(st);
      else if (st == Stage::audio_dec && !impl_->audio_dec) todo.push_back(st);
    }
  }
  if (todo.empty()) return {};

  std::size_t total_bytes = 0;
  for (Stage st : todo) {
    if (st == Stage::video_dec) total_bytes += vae::Decoder::host_bytes(impl_->paths.vae_decode_precision);
    else if (st == Stage::image_dec) total_bytes += vae::ImageDecoder::host_bytes(impl_->paths.image_vae);
    else if (st == Stage::audio_dec) total_bytes += audio_vae::decode_weight_bytes();
  }
  if (os::plan_host_tier(total_bytes, 0, cuda::probe_host_budget(impl_->device)) == os::HostTier::disk) return {};

  auto cancel = std::make_shared<std::atomic<bool>>(false);
  auto fut = std::async(
      std::launch::async,
      [todo = std::move(todo), paths = impl_->paths, threads, cancel]() -> Impl::PrefetchResult {
        Impl::PrefetchResult res;
        for (Stage st : todo) {
          if (cancel->load(std::memory_order_acquire)) break;
          if (st == Stage::video_dec)
            res.video_dec =
                vae::Decoder::load(paths.video_vae_decode, paths.vae_decode_precision, threads, cancel.get(), paths.spill_dir);
          else if (st == Stage::image_dec)
            res.image_dec = vae::ImageDecoder::load(paths.image_vae, threads, cancel.get(), paths.spill_dir);
          else if (st == Stage::audio_dec)
            res.audio_dec = audio_vae::DecoderHostModel::load(paths.audio_vae, audio_vae::Math::tf32, threads, cancel.get());
        }
        return res;
      });
  std::shared_ptr<std::atomic<bool>> prev_cancel;
  std::optional<std::future<Impl::PrefetchResult>> prev_fut;
  {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    prev_cancel = std::exchange(impl_->prefetch_cancel, std::move(cancel));
    prev_fut = std::exchange(impl_->prefetch_fut, std::move(fut));
  }
  if (prev_cancel) prev_cancel->store(true, std::memory_order_release);
  drain_future(prev_fut);
  return PrefetchGuard(this);
}

void splice_audio_window(std::vector<float>& decoded_stereo, int decoded_rate, const tela_audio_ref& src,
                         int src_cut_samples, AudioWindow window) {
  if (!window.active()) return;
  if (!src.pcm || src.samples <= 0 || src_cut_samples <= 0 || src_cut_samples > src.samples)
    throw std::runtime_error("decode: partial audio lock needs forced audio input");
  if (decoded_rate != audio_vae::k_sample_rate)
    throw std::runtime_error("decode: partial audio lock expected " + std::to_string(audio_vae::k_sample_rate) +
                             " Hz decoded audio, got " + std::to_string(decoded_rate));
  if (src.rate <= 0 || src.channels < 1 || src.channels > 2)
    throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(src.channels));
  const std::size_t out_frames = decoded_stereo.size() / 2;
  const std::size_t first =
      std::size_t(std::max(0.0, std::nearbyint(double(window.start_ms) / 1000.0 * decoded_rate)));
  if (first >= out_frames)
    throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                             " ms) is at or past output duration");
  const std::size_t wanted_last = std::min<std::size_t>(
      out_frames, std::size_t(std::max(0.0, std::nearbyint(double(window.end_ms) / 1000.0 * decoded_rate))));
  if (src.rate == decoded_rate) {
    const std::size_t src_frames = std::size_t(src_cut_samples);
    if (first >= src_frames)
      throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                               " ms) is at or past input audio duration");
    const std::size_t last = std::min(wanted_last, src_frames);
    for (std::size_t i = first; i < last; ++i) {
      if (src.channels == 2) {
        decoded_stereo[2 * i] = src.pcm[2 * i];
        decoded_stereo[2 * i + 1] = src.pcm[2 * i + 1];
      } else {
        decoded_stereo[2 * i] = decoded_stereo[2 * i + 1] = src.pcm[i];
      }
    }
    return;
  }
  const audio_vae::Wave resampled = audio_vae::resample(src.pcm, src_cut_samples, src.channels, src.rate);
  const std::size_t src_frames = std::size_t(resampled.count);
  if (first >= src_frames)
    throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                             " ms) is at or past input audio duration");
  const std::size_t last = std::min(wanted_last, src_frames);
  for (std::size_t i = first; i < last; ++i) {
    decoded_stereo[2 * i] = resampled.samples[i];
    decoded_stereo[2 * i + 1] = resampled.samples[src_frames + i];
  }
}

std::size_t Codecs::decode_scratch_bytes(int t, int h, int w, int audio_t, AudioMode audio_mode,
                                         AudioWindow audio_window, bool lock_video,
                                         std::size_t arena_bytes) const {
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  impl_->release_video_enc_gpu();
  std::size_t need = 0;
  if (!lock_video) {
    if (impl_->use_image_vae(t)) {
      std::size_t cached_need = 0;
      {
        std::lock_guard<std::mutex> lock(impl_->state_mu);
        if (impl_->image_dec) cached_need = impl_->image_dec->scratch_bytes(h, w);
      }
      need = cached_need > 0
                 ? cached_need
                 : vae::ImageDecoder::scratch_bytes(impl_->paths.image_vae, h, w,
                                                    impl_->vram_budget.load(std::memory_order_acquire));
    } else {
      need = vae::Decoder::scratch_bytes(t, h, w, impl_->paths.vae_decode_precision,
                                         impl_->vram_budget.load(std::memory_order_acquire), arena_bytes);
    }
  }
  if (needs_audio_decode(audio_mode, audio_window) && audio_t > 0)
    need = std::max(need, audio_vae::decode_scratch_bytes(audio_t));
  return need;
}

Decoded Codecs::decode_latent(std::span<const float> video, int t, int h, int w,
                              std::span<const float> audio, int audio_t, float audio_scale,
                              Arena& arena, cudaStream_t stream, FrameSink* sink,
                              const std::atomic<bool>* cancel) const {
  if (t <= 0 || h <= 0 || w <= 0)
    throw std::invalid_argument("decode_latent: video latent dimensions must be positive");
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
    if (b != 0 && a > k_max / b) throw std::invalid_argument("decode_latent: latent dimensions overflow size_t");
    return a * b;
  };
  const std::size_t want_video =
      checked_mul(checked_mul(checked_mul(std::size_t(model::latent_channels), std::size_t(t)), std::size_t(h)),
                  std::size_t(w));
  if (video.size() != want_video)
    throw std::invalid_argument("decode_latent: video latent shape does not match buffer size");
  const std::size_t want_audio =
      audio_t > 0 ? checked_mul(std::size_t(audio_vae::k_channels) * audio_vae::k_streams, std::size_t(audio_t)) : 0;
  if (audio_t < 0 || (audio_t > 0 && audio.size() != want_audio))
    throw std::invalid_argument("decode_latent: audio latent shape does not match buffer size");

  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  impl_->release_video_enc_gpu();
  Decoded out;
  out.frame_count = impl_->use_image_vae(t) ? 1 : vae::Decoder::output_frames(t);
  out.width = w * 16;
  out.height = h * 16;
  if (audio_t > 0 && !audio.empty()) {
    impl_->decode_audio_to(out, audio, audio_t, audio_scale, arena, stream);
    gpu::sync_download(stream);
  }
  impl_->decode_video_to_sink(video, t, h, w, arena, stream, sink, cancel, out);
  return out;
}

Decoded Codecs::decode(const model::Result& result, const model::Request& request, const tela_inputs& in,
                       const Geometry& g, Arena& arena, cudaStream_t stream, AudioMode audio_mode,
                       AudioWindow audio_window, bool lock_video, FrameSink* sink,
                       const std::atomic<bool>* cancel) const {
  const bool decode_audio = audio_mode != AudioMode::none && request.audio_t > 0 && needs_audio_decode(audio_mode, audio_window);
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  impl_->release_video_enc_gpu();
  Decoded out;
  if (lock_video) {
    out.frame_count = g.frames, out.width = g.width, out.height = g.height;
    out.vae_label = "video-locked (remux)";
  } else if (!result.dwd_frames.empty()) {
    out.frame_count = result.dwd_frame_count, out.width = result.dwd_width, out.height = result.dwd_height;
    out.vae_label = "SolH3DWDHead";
  } else {
    out.frame_count = impl_->use_image_vae(request.video_t) ? 1 : vae::Decoder::output_frames(request.video_t);
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
  }

  if (audio_mode != AudioMode::none && request.audio_t > 0) {
    if (decode_audio) {
      impl_->decode_audio_to(out, result.audio, request.audio_t, request.audio_scale, arena, stream);
      gpu::sync_download(stream);
      if (is_partial_audio_lock(audio_mode, audio_window))
        splice_audio_window(out.audio, out.audio_rate,
                            forced_audio_source(in, g.audio_mode, g.is_guide0_prompt_only(), audio_window),
                            g.forced_audio().cut, audio_window);
    } else {
      const tela_audio_ref src = forced_audio_source(in, g.audio_mode, g.is_guide0_prompt_only());
      const int cut = g.forced_audio().cut;
      if (src.pcm && cut > 0) {
        out.audio_rate = src.rate;
        out.audio.resize(std::size_t(cut) * 2);
        if (src.channels == 2) std::memcpy(out.audio.data(), src.pcm, out.audio.size() * sizeof(float));
        else if (src.channels == 1)
          for (int i = 0; i < cut; ++i) out.audio[2 * std::size_t(i)] = out.audio[2 * std::size_t(i) + 1] = src.pcm[i];
        else throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(src.channels));
      }
    }
  }
  if (lock_video) {
    log("decode", "video_vae: skipped (video-locked remux)");
    return out;
  }
  if (!result.dwd_frames.empty()) {
    VideoAudioSource audio_src{};
    if (!out.audio.empty() && out.audio_rate > 0) {
      audio_src.kind = AudioSourceKind::pcm_f32;
      audio_src.pcm = {out.audio.data(), int(out.audio.size() / 2), out.audio_rate};
    }
    std::optional<MemoryFrameSink> mem_sink;
    FrameSink* active = sink ? sink : (mem_sink.emplace(), static_cast<FrameSink*>(&*mem_sink));
    log("decode", "dwd_head: SolH3DWDHead");
    active->open(out.width, out.height, out.frame_count, 24.0, audio_src);
    const std::size_t fbytes = os::checked_rgb_bytes(1, out.height, out.width);
    for (int f = 0; f < out.frame_count; ++f) {
      throw_if_cancelled(cancel);
      active->write_frame(result.dwd_frames.data() + std::size_t(f) * fbytes);
    }
    active->finish();
    if (mem_sink) out.frames = std::move(mem_sink->frames());
    return out;
  }
  impl_->decode_video_to_sink(result.video, request.video_t, request.video_h, request.video_w, arena, stream, sink,
                              cancel, out);
  return out;
}

}
