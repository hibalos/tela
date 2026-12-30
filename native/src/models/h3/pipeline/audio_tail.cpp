#include "models/h3/pipeline/internal.h"

#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "engine/media.h"
#include "models/h3/looped.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>

namespace tela::models::h3 {

bool validate_tail(const model::LoopedSettings& settings, const model::StepHead& head, const RenderState& s) {
  const bool requested = settings.tail_mode() != model::TailMode::off;
  const auto key = settings.hybrid() ? "looped-adapter" : "audio-tail";
  if ((settings.hybrid() || requested) && s.wplan.is_windowed())
    throw engine::ValidationError(std::format("Looped and audio tail require a single window (estimated {} bytes)",
                                              s.wplan.est_single_pass_bytes), key);
  const bool generated = s.eff_pack.audio_mode != engine::AudioMode::none && s.request.audio_t > 0 &&
      std::ranges::all_of(s.request.mask_audio, [](float m) { return m == 1.f; });
  if (settings.tail && requested && !generated)
    throw engine::ValidationError("audio tail requires generated audio output", "audio-tail");
  const bool tail = requested && generated;
  if ((settings.hybrid() || tail) && head.is_dynamic())
    throw engine::ValidationError("Looped and audio tail do not support PDD or horizon-basis heads", key);
  return tail;
}

namespace {

using model::TailKv;
using model::looped::Storage;

class ProxySink final : public engine::FrameSink {
 public:
  ProxySink(int h, int w) : h_(h), w_(w) {}

  void open(int width, int height, int frames, double, const engine::VideoAudioSource&, int, int) override {
    src_w_ = width;
    src_h_ = height;
    offset_ = 0;
    cols_ = weights(width, w_);
    rows_ = weights(height, h_);
    pixels.resize(os::checked_rgb_bytes(frames, h_, w_));
    horizontal_.resize(std::size_t(height) * w_ * 3);
    row_.resize(std::size_t(w_) * 3);
  }

  void write_frame(const std::uint8_t* rgb) override {
    const auto stride = std::size_t(w_) * 3;
    if (offset_ + stride * h_ > pixels.size()) throw std::runtime_error("too many proxy frames");
    for (int y = 0; y < src_h_; ++y) {
      const auto* src = rgb + std::size_t(y) * src_w_ * 3;
      auto* dst = horizontal_.data() + std::size_t(y) * stride;
      for (int x = 0; x < w_; ++x) {
        float sum[3]{};
        for (auto [i, weight] : cols_[x])
          for (int c = 0; c < 3; ++c) sum[c] += weight * src[3 * i + c];
        std::copy_n(sum, 3, dst + 3 * x);
      }
    }
    for (const auto& taps : rows_) {
      std::fill(row_.begin(), row_.end(), 0.f);
      for (auto [i, weight] : taps) {
        const auto* src = horizontal_.data() + std::size_t(i) * stride;
        for (std::size_t j = 0; j < stride; ++j) row_[j] += weight * src[j];
      }
      for (float v : row_) pixels[offset_++] = std::uint8_t(std::clamp(std::nearbyint(v), 0.f, 255.f));
    }
  }

  void finish() override {
    if (offset_ != pixels.size()) throw std::runtime_error("incomplete proxy video");
  }

  std::vector<std::uint8_t> pixels;

 private:
  int h_, w_, src_h_ = 0, src_w_ = 0;
  std::size_t offset_ = 0;
  std::vector<float> horizontal_, row_;
  using Filter = std::vector<std::vector<std::pair<int, float>>>;
  Filter rows_, cols_;

  static Filter weights(int src, int dst) {
    Filter out(dst);
    const float scale = float(src) / dst;
    for (int j = 0; j < dst; ++j) {
      const float center = (j + 0.5f) * scale - 0.5f;
      const int lo = std::max(0, int(std::ceil(center - scale))), hi = std::min(src - 1, int(center + scale));
      float sum = 0;
      for (int i = lo; i <= hi; ++i) sum += scale - std::abs(center - i);
      for (int i = lo; i <= hi; ++i) out[j].emplace_back(i, (scale - std::abs(center - i)) / sum);
    }
    return out;
  }
};

void resize_key(const float* data, int frames, int h, int w, int nh, int nw, std::vector<float>& out) {
  const auto index = [](int t, int y, int x, int c, int height, int width) {
    return ((std::size_t(t) * (height / 2) + y / 2) * (width / 2) + x / 2) * model::video_in + 4 * c + 2 * (y % 2) + x % 2;
  };
  const auto base = out.size();
  out.resize(base + std::size_t(frames) * nh * nw * model::latent_channels);
  for (int t = 0; t < frames; ++t)
    for (int y = 0; y < nh; ++y)
      for (int x = 0; x < nw; ++x) {
        const float yy = std::clamp((y + 0.5f) * h / nh - 0.5f, 0.f, float(h - 1));
        const float xx = std::clamp((x + 0.5f) * w / nw - 0.5f, 0.f, float(w - 1));
        const int x1 = std::min(w - 1, int(xx) + 1), y1 = std::min(h - 1, int(yy) + 1);
        for (int c = 0; c < model::latent_channels; ++c) {
          const auto row = [&](int r) {
            return std::lerp(data[index(t, r, int(xx), c, h, w)], data[index(t, r, x1, c, h, w)], xx - int(xx));
          };
          out[base + index(t, y, x, c, nh, nw)] = std::lerp(row(int(yy)), row(y1), yy - int(yy));
        }
      }
}

}

void proxy_layout(model::Request& request, int nh, int nw) {
  const auto& full = request.layout;
  auto segments = full.segments;
  std::vector<double> positions;
  std::vector<float> cond;
  const auto ys = layout::spatial_axis(nh, nh, nw), xs = layout::spatial_axis(nw, nh, nw);
  std::size_t offset = 0;
  for (auto& s : segments) {
    const int n = s.end - s.begin;
    const auto p = full.positions.begin() + std::ptrdiff_t(full.engine_row[s.begin]) * 3;
    const bool key = s.kind == layout::Kind::cond && !s.is_sparse &&
                     s.h * model::patch == request.video_h && s.w * model::patch == request.video_w;
    s.begin = int(positions.size() / 3);
    if (s.kind == layout::Kind::cond || s.kind == layout::Kind::ref_img) {
      const auto count = std::size_t(n) * model::video_in;
      if (offset + count > request.cond_video.size()) throw std::runtime_error("invalid proxy condition");
      const float* src = request.cond_video.data() + offset;
      if (key) resize_key(src, s.t, request.video_h, request.video_w, nh, nw, cond);
      else cond.insert(cond.end(), src, src + count);
      offset += count;
    }
    if (key || s.kind == layout::Kind::video) {
      for (int t = 0; t < s.t; ++t)
        for (double y : ys)
          for (double x : xs) positions.insert(positions.end(), {p[std::size_t(t) * s.h * s.w * 3], y, x});
      s.h = nh / model::patch;
      s.w = nw / model::patch;
    } else {
      positions.insert(positions.end(), p, p + std::ptrdiff_t(n) * 3);
      if (s.kind == layout::Kind::audio || s.kind == layout::Kind::cond_audio ||
          (s.kind == layout::Kind::ref_audio && s.uses_target_grid))
        layout::set_audio_columns(std::span(positions).subspan(std::size_t(s.begin) * 3), xs);
    }
    s.end = int(positions.size() / 3);
  }
  request.layout = layout::regroup(segments, positions, full.tags);
  request.cond_video = std::move(cond);
  request.video_h = nh;
  request.video_w = nw;
  request.video.resize(std::size_t(model::latent_channels) * request.video_t * nh * nw);
}

namespace {

bool proxy(model::Model& net, const model::Options& opts, engine::Codecs& codecs, model::Request& request,
           const plan::Settings& attention, const ProxyAdmission& admit, const std::atomic<bool>* cancel,
           cudaStream_t stream) {
  throw_if_cancelled(cancel);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(opts.video_vae, ec) || !std::filesystem::is_regular_file(opts.video_vae_decode, ec))
    return false;
  const int h = request.video_h, w = request.video_w, t = request.video_t;
  const auto frames = vae::Decoder::output_frames(t);
  if (vae::Encoder::latent_frames(frames) != t) return false;
  const auto budget = effective_budget_bytes(net, opts.device, opts.vram_budget_bytes);
  auto& cache = request.loop->cache;
  const bool automatic = opts.looped.kv == TailKv::automatic;
  int ph = 0, pw = 0;
  model::Request small;
  for (int edge : model::looped::proxy_edges(budget, opts.looped.proxy_edge)) {
    const auto [ch, cw] = model::looped::proxy_size(h * model::latent_pixels, w * model::latent_pixels, edge);
    if (ch >= h * model::latent_pixels && cw >= w * model::latent_pixels) continue;
    model::Request candidate = request;
    proxy_layout(candidate, ch / model::latent_pixels, cw / model::latent_pixels);
    cache.layout_for(candidate.layout);
    cache.shape.storage = Storage::int8;
    if (model::looped::plan_fit(net, candidate, attention).accepts_cache(automatic)) {
      ph = ch;
      pw = cw;
      small = std::move(candidate);
      break;
    }
  }
  if (!ph) return false;
  const Safetensors encoder(opts.video_vae);
  if (!encoder.has("encoder.conv_in.weight")) return false;
  std::size_t encoder_host = 0;
  for (const auto& key : encoder.names())
    if (key.starts_with("encoder.") || key.starts_with("quant_conv."))
      encoder_host = vram::sat_add(encoder_host, encoder.at(key).bytes);

  const auto bytes = os::checked_rgb_bytes(frames, ph, pw);
  const auto chunk = vae::Decoder::chunk_host_bytes(t, h, w);
  const auto horizontal = os::checked_rgb_bytes(int(sizeof(float)), h * model::latent_pixels, pw);
  const auto decode_host = checked::add(checked::add(bytes, horizontal), checked::mul(2, chunk));
  const auto host =
      checked::add(decode_host, vae::Decoder::host_bytes(opts.video_vae_decode, opts.vae_decode_precision));
  const auto decode = codecs.decode_scratch_bytes(t, h, w, 0, engine::AudioMode::forced, {}, false, net.arena.capacity());
  if (!admit(gpu::Phase::decode, decode, host)) return false;
  const auto after_eviction =
      codecs.decode_scratch_bytes(t, h, w, 0, engine::AudioMode::forced, {}, false, net.arena.capacity());
  if (after_eviction > decode && !admit(gpu::Phase::decode, after_eviction, host)) return false;
  ProxySink sink(ph, pw);
  {
    ScopeGuard finish{[&] { codecs.finish_decode(); }};
    codecs.decode_latent(request.video, t, h, w, {}, 0, 1.f, net.arena, stream, &sink, cancel);
    finish.dismiss();
    codecs.finish_decode();
  }
  throw_if_cancelled(cancel);
  {
    ScopeGuard finish{[&] { codecs.finish_encode(); }};
    // Loads host weights.
    gpu::require_host_memory(encoder_host, "proxy encoder");
    const auto encode = codecs.canvas_encode_scratch_bytes(frames, ph, pw);
    if (!admit(gpu::Phase::encode, encode, checked::mul(small.video.size(), sizeof(float)))) return false;
    auto latent = codecs.encode_canvas(sink.pixels.data(), frames, ph, pw, net.arena, stream);
    if (latent.size() != small.video.size()) throw std::runtime_error("unexpected proxy latent shape");
    small.video = std::move(latent);
    finish.dismiss();
    codecs.finish_encode();
  }
  throw_if_cancelled(cancel);
  // Recheck after encode.
  if (!model::looped::plan_fit(net, small, attention).accepts_cache(automatic)) return false;
  perf::state().set_field("audio_proxy", std::format("{}x{}", pw, ph));
  request = std::move(small);
  return true;
}

}

bool tail_sigma_regime_changes(std::span<const lora::Factors> factors, std::span<const float> sigmas) {
  if (!lora::has_sigma_gate(factors) || sigmas.size() < 2) return false;
  const auto first = lora::sigma_regime_hash(factors, sigmas[0]);
  for (std::size_t i = 1; i + 1 < sigmas.size(); ++i)
    if (lora::sigma_regime_hash(factors, sigmas[i]) != first) return true;
  return false;
}

std::string_view choose_cache(const model::LoopedSettings& settings, bool has_fp8, model::Request& request,
                              const CacheFit& fit, const std::function<bool()>& try_proxy,
                              std::span<const lora::Factors> factors) {
  auto& cache = request.loop->cache;
  const auto mode = settings.kv;
  const bool automatic = mode == TailKv::automatic;
  const auto recompute = [&] {
    cache = {};
    fit().require_fit("audio tail recompute");
    return "recompute";
  };
  const bool sigma_change = tail_sigma_regime_changes(factors, request.sigmas);
  if (mode == TailKv::recompute || settings.tail_steps == 1 || sigma_change) {
    if (sigma_change)
      perf::state().note("audio_tail_sigma_lora",
                         "sigma-gated LoRA changes regime during audio tail, recomputing full attention");
    return recompute();
  }
  cache.layout_for(request.layout);
  if ((automatic || mode == TailKv::gpu_bf16) && fit().accepts_cache(automatic)) return "gpu_bf16";
  if (automatic || mode == TailKv::gpu_int8 || mode == TailKv::gpu_fp8) {
    if (mode == TailKv::gpu_fp8 && !has_fp8)
      perf::state().note("audio_tail_fp8", "device lacks FP8, using INT8");
    const bool fp8 = mode == TailKv::gpu_fp8 && has_fp8;
    cache.shape.storage = fp8 ? Storage::fp8 : Storage::int8;
    if (fit().accepts_cache(automatic)) return fp8 ? "gpu_fp8" : "gpu_int8";
  }
  if (automatic || mode == TailKv::proxy_gpu_int8) {
    try {
      if (try_proxy()) return "proxy_gpu_int8";
      perf::state().note("audio_proxy_unavailable", "VAE proxy unavailable within budget or incompatible with this input");
    } catch (const admission::Exhausted& e) {
      perf::state().note("audio_proxy_capacity", e.what());
    } catch (const std::bad_alloc&) {
      perf::state().note("audio_proxy_capacity", "insufficient host memory");
    }
  }
  if (automatic || mode == TailKv::proxy_gpu_int8 || mode == TailKv::cpu_int8) {
    cache.layout_for(request.layout);
    cache.shape.storage = Storage::int8;
    const auto bytes = cache.shape.bytes() * model::block_count;
    cache.offload = true;
    if (model::looped::fits_host(bytes, os::host_capacity(), Pinned::total_pinned_bytes()) &&
        fit().accepts_cache(automatic)) {
      try {
        gpu::require_host_memory(bytes, "audio KV");
        cache.host = try_pin(bytes, os::host_pin_headroom_bytes());
      } catch (const admission::Exhausted& e) {
        perf::state().note("audio_tail_pin", e.what());
      } catch (const std::bad_alloc&) {
        perf::state().note("audio_tail_pin", "insufficient host memory");
      }
      if (cache.host && cache.host->is_pinned()) return "cpu_int8";
    }
  }
  perf::state().note("audio_tail_fallback", "KV cache unavailable within budget, recomputing full attention");
  return recompute();
}

void refine_audio(model::Model& net, const model::Options& opts, engine::Codecs* codecs, RenderState& s,
                  model::Result& result, const ProxyAdmission& admit, cudaStream_t stream) {
  throw_if_cancelled(s.relay.cancel);
  model::looped::Run run;
  gpu::StreamSyncGuard guard{stream};
  model::Request request = s.request;
  model::looped::prepare_tail(request, run, opts.looped, result);
  const auto fit = [&] {
    throw_if_cancelled(s.relay.cancel);
    return model::looped::plan_fit(net, request, s.eff_attn);
  };
  const auto try_proxy = [&] {
    if (!codecs) return false;
    return proxy(net, opts, *codecs, request, s.eff_attn, admit, s.relay.cancel, stream);
  };
  const auto mode =
      choose_cache(opts.looped, net.profile.facts.has_fp8, request, fit, try_proxy, net.weights.branch_factors);
  throw_if_cancelled(s.relay.cancel);
  perf::state().set_field("audio_tail_kv", std::string(mode));
  model::prepare(net, request, s.eff_attn, 0, stream);
  auto tail = model::render(net, request, s.eff_attn, stream);
  result.audio = std::move(tail.audio);
  result.audio_state.clear();
  s.request.audio_scale = 1.f;
  result.refiner_ms += tail.refiner_ms;
  result.step_ms.insert(result.step_ms.end(), tail.step_ms.begin(), tail.step_ms.end());
  guard.dismiss();
}

}
