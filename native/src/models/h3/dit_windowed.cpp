#include "models/h3/dit_sampler_internal.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "kernels/attn/chunked.h"
#include "models/h3/kernels/dit_embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

void copy_video(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int hw) {
  if (count <= 0) return;
  const std::size_t f = std::size_t(hw), bytes = std::size_t(count) * f * sizeof(float);
  for (int c = 0; c < latent_channels; ++c)
    std::memcpy(dst + (std::size_t(c) * dst_t + dst_off) * f, src + (std::size_t(c) * src_t + src_off) * f, bytes);
}

void copy_audio(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count) {
  if (count <= 0) return;
  for (int lane = 0; lane < audio_in * audio_streams; ++lane)
    std::memcpy(dst + std::size_t(lane) * dst_t + dst_off, src + std::size_t(lane) * src_t + src_off,
                std::size_t(count) * sizeof(float));
}

void accum_video(const float* win, int win_t, int hw, int begin_t, std::span<const float> weights, float* acc, int total_t) {
  const std::size_t f = std::size_t(hw);
  for (int c = 0; c < latent_channels; ++c) {
    const float* sc = win + std::size_t(c) * win_t * f;
    float* dc = acc + std::size_t(c) * total_t * f;
    for (int j = 0; j < win_t; ++j) {
      const float wt = weights[j], *sf = sc + std::size_t(j) * f;
      float* df = dc + std::size_t(begin_t + j) * f;
      for (std::size_t i = 0; i < f; ++i) df[i] += wt * sf[i];
    }
  }
}

void accum_audio(const float* win, int win_t, int begin_t, std::span<const float> weights, float* acc, int total_t) {
  if (win_t <= 0) return;
  for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
    const float* s = win + std::size_t(lane) * win_t;
    float* d = acc + std::size_t(lane) * total_t + begin_t;
    for (int j = 0; j < win_t; ++j) d[j] += weights[j] * s[j];
  }
}

double overlap_rel_l1(const float* a, int a_beg, int a_len, const float* b, int b_beg, int b_len, int hw) {
  const int lo = std::max(a_beg, b_beg), hi = std::min(a_beg + a_len, b_beg + b_len);
  if (hi <= lo) return 0.0;
  const std::size_t f = std::size_t(hw), n = std::size_t(hi - lo) * f;
  double diff = 0.0, mag = 0.0;
  for (int c = 0; c < latent_channels; ++c) {
    const float *ac = a + (std::size_t(c) * a_len + (lo - a_beg)) * f, *bc = b + (std::size_t(c) * b_len + (lo - b_beg)) * f;
    for (std::size_t i = 0; i < n; ++i) {
      diff += std::abs(double(ac[i]) - double(bc[i]));
      mag += 0.5 * (std::abs(double(ac[i])) + std::abs(double(bc[i])));
    }
  }
  return mag > 1e-12 ? diff / mag : 0.0;
}

float blend_f32(float a, float p, float b, float q) {
  const volatile float t0 = a * p, t1 = b * q;
  return float(t0) + float(t1);
}

bool same_layout_plan(const layout::Layout& a, const layout::Layout& b) {
  if (a.rows != b.rows || a.reusable_begin != b.reusable_begin || a.segments.size() != b.segments.size()) return false;
  for (std::size_t i = 0; i < a.segments.size(); ++i) {
    const auto &sa = a.segments[i], &sb = b.segments[i];
    if (sa.begin != sb.begin || sa.end != sb.end || sa.kind != sb.kind ||
        sa.t != sb.t || sa.h != sb.h || sa.w != sb.w || sa.is_sparse != sb.is_sparse) return false;
  }
  return true;
}

bool same_pin_span(const ContextWindow& a, const ContextWindow& b) {
  return a.pin_video == b.pin_video && a.pin_audio == b.pin_audio;
}

std::size_t shared_prefix_len(const std::vector<float>& ref, std::span<const ContextWindow> windows,
                              const std::vector<float>& (*pick)(const ContextWindow&)) {
  std::size_t shared = ref.size();
  for (std::size_t wi = 1; wi < windows.size(); ++wi) {
    const auto& cur = pick(windows[wi]);
    const std::size_t limit = std::min(shared, cur.size());
    std::size_t k = 0;
    while (k < limit && cur[k] == ref[k]) ++k;
    shared = k;
  }
  return shared;
}

void fill_window_masks(const Request& base, const ContextWindow& win, bool with_pins, int hw, Request& r) {
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  const std::size_t base_vf = std::size_t(latent_channels) * base.video_t * hw;
  const std::size_t base_af = std::size_t(audio_in) * audio_streams * base.audio_t;
  const bool audio_forced = detail::is_audio_forced(base);
  const PinSpan pa = with_pins ? win.pin_audio : PinSpan{};
  const bool has_a_pin = !pa.empty() && pa.begin >= 0 && pa.end < r.audio_t;
  if (audio_forced) {
    r.mask_audio.assign(af, 0.f);
  } else if (!base.mask_audio.empty() && base.mask_audio.size() >= base_af && base_af > 0 && af > 0) {
    r.mask_audio.assign(af, 1.f);
    copy_audio(base.mask_audio.data(), base.audio_t, win.audio_begin, r.mask_audio.data(), r.audio_t, 0, r.audio_t);
    if (has_a_pin) {
      for (int lane = 0; lane < audio_in * audio_streams; ++lane)
        std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t + pa.begin, pa.len(), 0.f);
    }
  } else if (has_a_pin) {
    r.mask_audio.assign(af, 1.f);
    for (int lane = 0; lane < audio_in * audio_streams; ++lane)
      std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t + pa.begin, pa.len(), 0.f);
  } else if (!base.mask_audio.empty()) {
    r.mask_audio.assign(af, 1.f);
  }

  const PinSpan pv = with_pins ? win.pin_video : PinSpan{};
  const bool has_v_pin = !pv.empty() && pv.begin >= 0 && pv.end < r.video_t;
  if (!base.mask_video.empty() && base.mask_video.size() >= base_vf && base_vf > 0) {
    r.mask_video.assign(vf, 1.f);
    copy_video(base.mask_video.data(), base.video_t, win.video_begin, r.mask_video.data(), r.video_t, 0, r.video_t, hw);
    if (has_v_pin) {
      for (int c = 0; c < latent_channels; ++c)
        std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + pv.begin) * hw, std::size_t(pv.len()) * hw, 0.f);
    }
  } else if (has_v_pin) {
    r.mask_video.assign(vf, 1.f);
    for (int c = 0; c < latent_channels; ++c)
      std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + pv.begin) * hw, std::size_t(pv.len()) * hw, 0.f);
  } else if (!base.mask_video.empty()) {
    r.mask_video.assign(vf, 1.f);
  }
}

Request build_window_request(const Request& base, const ContextWindow& win, bool with_pins, bool full_buffers) {
  Request r;
  r.layout = win.layout;
  r.text = win.text.empty() ? base.text : win.text;
  r.cond_video = win.cond_video;
  r.cond_audio = win.cond_audio;
  r.visual_aug = base.visual_aug;
  r.audio_aug = base.audio_aug;
  r.prefix_noise_aug = base.prefix_noise_aug;
  r.video_t = win.video_len;
  r.video_h = base.video_h;
  r.video_w = base.video_w;
  r.audio_t = win.audio_len;
  r.audio_scale = base.audio_scale;
  r.dial_shift = base.dial_shift;
  const int hw = r.video_h * r.video_w;
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  const std::size_t base_vf = std::size_t(latent_channels) * base.video_t * hw;
  const std::size_t base_af = std::size_t(audio_in) * audio_streams * base.audio_t;
  if (full_buffers) {
    r.video.assign(vf, 0.f);
    r.audio.assign(af, 0.f);
    r.noise_video.assign(vf, 0.f);
    r.noise_audio.assign(af, 0.f);
    r.clean_video.assign(vf, 0.f);
    r.clean_audio.assign(af, 0.f);
  }
  const bool need_clean_v = full_buffers || !base.mask_video.empty();
  if (need_clean_v && base.clean_video.size() >= base_vf && base_vf > 0) {
    if (r.clean_video.size() != vf) r.clean_video.assign(vf, 0.f);
    copy_video(base.clean_video.data(), base.video_t, win.video_begin, r.clean_video.data(), r.video_t, 0, r.video_t, hw);
  }
  const bool need_clean_a = full_buffers || !base.mask_audio.empty();
  if (need_clean_a && base.clean_audio.size() >= base_af && base_af > 0 && af > 0) {
    if (r.clean_audio.size() != af) r.clean_audio.assign(af, 0.f);
    copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, r.clean_audio.data(), r.audio_t, 0, r.audio_t);
  }
  fill_window_masks(base, win, with_pins, hw, r);
  r.sigmas = base.sigmas;
  r.sampler = base.sampler;
  r.shift_video = base.shift_video;
  r.shift_audio = base.shift_audio;
  r.diff_diffusion = base.diff_diffusion;
  return r;
}

struct WindowProgress {
  Model& model;
  Progress* orig = nullptr;
  Progress proxy{};
  int active_unit = 0;
  int total_units = 0;

  WindowProgress(Model& m, int total) : model(m), orig(m.progress), total_units(total) {
    if (!orig) return;
    proxy.ctx = this;
    if (orig->on_block) {
      proxy.on_block = [](void* raw, int, int, int block, int blocks, cudaStream_t st) {
        auto* self = static_cast<WindowProgress*>(raw);
        self->orig->on_block(self->orig->ctx, self->active_unit, self->total_units, block, blocks, st);
      };
    }
    model.progress = &proxy;
  }
  ~WindowProgress() noexcept { model.progress = orig; }
  WindowProgress(const WindowProgress&) = delete;
  WindowProgress& operator=(const WindowProgress&) = delete;

  bool has_step_x0() const noexcept { return orig != nullptr && orig->on_step_x0 != nullptr; }
  void emit_step_x0(int unit, const float* denoised, bool is_device, int vt, int vh, int vw, double ms,
                    cudaStream_t st) const {
    if (orig && orig->on_step_x0)
      orig->on_step_x0(orig->ctx, unit, total_units, denoised, is_device, vt, vh, vw, ms, st);
  }
};

struct RestoreReblock {
  std::unique_ptr<plan::ReblockCache>& slot;
  std::unique_ptr<plan::ReblockCache> saved;
  std::unique_ptr<plan::ReblockCache> phase1;
  std::vector<std::unique_ptr<plan::ReblockCache>> per_win;
  cudaStream_t stream = nullptr;
  ~RestoreReblock() {
    gpu::drain_teardown(stream);
    if (slot) slot->sync();
    if (phase1) phase1->sync();
    for (auto& c : per_win) if (c) c->sync();
    per_win.clear();
    phase1.reset();
    slot = std::move(saved);
  }
};

struct QkvStats {
  bool enabled = false;
  std::size_t slot_floats = 0;
  std::size_t slot_bytes = 0;
  std::vector<std::vector<float>> stats;
  std::vector<decltype(Buffers::qkv_stats_valid)> valid;
};

void copy_qkv_stats_branch0_d2h(const Buffers& b, QkvStats& bank, std::size_t wi, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpy2DAsync(bank.stats[wi].data(), bank.slot_bytes, b.qkv_stats,
                               k_qkv_branches * bank.slot_bytes, bank.slot_bytes, block_count, cudaMemcpyDeviceToHost,
                               stream));
}

void copy_qkv_stats_branch0_h2d(const Buffers& b, const QkvStats& bank, std::size_t wi, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpy2DAsync(b.qkv_stats, k_qkv_branches * bank.slot_bytes, bank.stats[wi].data(), bank.slot_bytes,
                               bank.slot_bytes, block_count, cudaMemcpyHostToDevice, stream));
}

struct SeqStaging {
  std::unique_ptr<Pinned> pinned;
  float *x_v = nullptr, *x_a = nullptr;
  float *mask_v = nullptr, *mask_a = nullptr;
  float *clean_v = nullptr, *clean_a = nullptr;
  float *noise_v = nullptr;
  float *cond_v = nullptr, *cond_a = nullptr;
  std::array<float*, 2> step_nv{};
  std::array<float*, 2> step_na{};
  std::array<gpu::Event, 2> step_ev{gpu::Event::create(), gpu::Event::create()};
  std::array<bool, 2> step_busy{false, false};

  SeqStaging(std::size_t v_f, std::size_t a_f, bool has_mask, bool has_clean_v, bool has_clean_a,
             std::size_t tail_v, std::size_t tail_a, bool need_step_noise) {
    const std::size_t mv = has_mask ? v_f : 0, ma = has_mask ? a_f : 0;
    const std::size_t cv = (has_mask && has_clean_v) ? v_f : 0, ca = (has_mask && has_clean_a) ? a_f : 0;
    const std::size_t nv = has_mask ? v_f : 0;
    const std::size_t snv = need_step_noise ? v_f : 0, sna = need_step_noise ? a_f : 0;
    const std::size_t total = round_up(v_f + a_f + mv + ma + cv + ca + nv + tail_v + tail_a + 2 * (snv + sna), std::size_t(64));
    pinned = try_pin(total * sizeof(float), os::host_pin_headroom_bytes());
    float* p = reinterpret_cast<float*>(pinned->data());
    x_v = p; p += v_f; x_a = p; p += a_f;
    mask_v = p; p += mv; mask_a = p; p += ma;
    clean_v = p; p += cv; clean_a = p; p += ca;
    noise_v = p; p += nv;
    cond_v = p; p += tail_v; cond_a = p; p += tail_a;
    for (int i = 0; i < 2; ++i) { step_nv[i] = p; p += snv; step_na[i] = p; p += sna; }
  }
};

struct WinSlot {
  float *x_v = nullptr, *x_a = nullptr, *clean_a = nullptr, *mask_a = nullptr;
  float *mask_v = nullptr, *clean_v = nullptr, *noise_v = nullptr;
  float *cond_v = nullptr, *cond_a = nullptr, *den_v = nullptr, *den_a = nullptr;
  gpu::Event h2d_ev = gpu::Event::create();
  gpu::Event d2h_ev = gpu::Event::create();
  bool h2d_busy = false;
};

struct WinSlots {
  std::unique_ptr<Pinned> pinned;
  std::array<WinSlot, 2> s{};

  WinSlots(std::size_t v_f, std::size_t a_f, std::size_t clean_a_f, std::size_t mask_a_f, std::size_t mask_v_f,
           std::size_t tail_v, std::size_t tail_a, std::size_t den_a_f) {
    const std::size_t stride =
        round_up(v_f + a_f + clean_a_f + mask_a_f + 3 * mask_v_f + tail_v + tail_a + v_f + den_a_f, std::size_t(64));
    pinned = try_pin(2 * stride * sizeof(float), os::host_pin_headroom_bytes());
    for (int i = 0; i < 2; ++i) {
      float* p = reinterpret_cast<float*>(pinned->data()) + std::size_t(i) * stride;
      s[i].x_v = p; p += v_f; s[i].x_a = p; p += a_f; s[i].clean_a = p; p += clean_a_f; s[i].mask_a = p; p += mask_a_f;
      s[i].mask_v = p; p += mask_v_f; s[i].clean_v = p; p += mask_v_f; s[i].noise_v = p; p += mask_v_f;
      s[i].cond_v = p; p += tail_v; s[i].cond_a = p; p += tail_a; s[i].den_v = p; p += v_f; s[i].den_a = p;
    }
  }
};

struct WindowContext {
  int steps = 0, seq_steps = 0, eval_count = 0, seq_evals = 0, win_t = 0, win_audio_t = 0, hw = 0;
  std::vector<EvalPoint> evals;
  std::size_t win_v_floats = 0, win_a_floats = 0, win_floats = 0;
  std::size_t total_v_floats = 0, total_a_floats = 0;
  std::size_t shared_cond_v = 0, shared_cond_a = 0, tail_cond_v = 0, tail_cond_a = 0;
  bool audio_forced = false, has_audio_mask = false, has_per_win_text = false, has_any_pin = false, has_video_mask = false;
  bool is_shared_rope = true, need_per_win_tables = false, phase2_shared_tables = false, phase2_disable_mask = false;
  int phase1_reblock_sparse = 0;
  plan::Settings win_attn;
  std::vector<Request> win_reqs;
  std::vector<std::vector<float>> win_curve_t;
  std::vector<std::vector<norm::Range>> win_ranges;
  std::vector<std::vector<std::int32_t>> win_row_mod;
  std::vector<std::vector<std::int32_t>> win_video_head_t;
  std::vector<std::vector<std::int32_t>> win_audio_head_t;
  std::vector<std::vector<__nv_bfloat16>> win_refined_text;
  int active_win_idx = 0;
  double refiner_ms = 0.0;
};

struct SeqState {
  std::vector<float> video;
  std::vector<float> audio;
};

void validate_windows(const Model& model, const Request& base, std::span<const ContextWindow> windows,
                      WindowContext& ctx, int seq_steps) {
  if (seq_steps < 0 || seq_steps > ctx.steps)
    throw std::runtime_error("sampler: render_windowed seq_steps out of range [0, steps]");
  const Buffers& b = model.buffers;
  if (b.latents.video_floats != ctx.win_v_floats || b.latents.floats != ctx.win_floats)
    throw std::runtime_error("sampler: arena was not prepared for this window shape");
  const ContextWindow& w0 = windows[0];
  if (w0.pin_video != PinSpan{} || w0.pin_audio != PinSpan{})
    throw std::runtime_error("sampler: windows[0] must not have carry pins");

  auto valid_pin = [](PinSpan p, int len) {
    return len > 0 ? (p.begin >= 0 && p.begin <= p.end && p.end < len) : (p == PinSpan{});
  };
  auto prev_valid_begin = [](int prev_begin, int prev_len, PinSpan prev_pin, int prev_owned) {
    const int commit = std::clamp(prev_owned - prev_begin, 0, prev_len);
    return !prev_pin.empty() ? (prev_begin + prev_pin.begin) : (prev_begin + commit);
  };
  int prev_owned_v = 0, prev_owned_a = 0;
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const ContextWindow& w = windows[wi];
    if (w.video_len != ctx.win_t || w.audio_len != ctx.win_audio_t)
      throw std::runtime_error("sampler: all context windows must have identical video/audio dimensions");
    if (int(w.video_weights.size()) != ctx.win_t || int(w.audio_weights.size()) != ctx.win_audio_t)
      throw std::runtime_error("sampler: context window weight length mismatch");
    if (w.video_begin < 0 || w.video_begin + w.video_len > base.video_t ||
        w.audio_begin < 0 || w.audio_begin + w.audio_len > base.audio_t)
      throw std::runtime_error("sampler: context window span out of bounds");
    if (!valid_pin(w.pin_video, w.video_len))
      throw std::runtime_error("sampler: invalid video carry pin range");
    if (!valid_pin(w.pin_audio, w.audio_len))
      throw std::runtime_error("sampler: invalid audio carry pin range");
    if (seq_steps > 0 && wi > 0) {
      const ContextWindow& prev = windows[wi - 1];
      if (!w.pin_video.empty() &&
          (w.video_begin + w.pin_video.begin < prev_valid_begin(prev.video_begin, prev.video_len, prev.pin_video, prev_owned_v) ||
           w.video_begin + w.pin_video.end > prev.video_begin + prev.video_len))
        throw std::runtime_error("sampler: video carry pin exceeds previous window valid span");
      if (w.audio_len > 0 && !ctx.audio_forced && !w.pin_audio.empty() &&
          (w.audio_begin + w.pin_audio.begin < prev_valid_begin(prev.audio_begin, prev.audio_len, prev.pin_audio, prev_owned_a) ||
           w.audio_begin + w.pin_audio.end > prev.audio_begin + prev.audio_len))
        throw std::runtime_error("sampler: audio carry pin exceeds previous window valid span");
      prev_owned_v = std::max(prev_owned_v, prev.video_begin + prev.video_len);
      prev_owned_a = std::max(prev_owned_a, prev.audio_begin + prev.audio_len);
    }
    if (!w.text.empty()) ctx.has_per_win_text = true;
    if (seq_steps > 0 && (!w.pin_video.empty() || !w.pin_audio.empty())) ctx.has_any_pin = true;
    if (wi > 0 && (!same_layout_plan(w.layout, w0.layout) || w.layout.positions != w0.layout.positions))
      ctx.is_shared_rope = false;
  }
  if ((ctx.audio_forced || ctx.has_audio_mask) && ctx.win_a_floats > 0 && base.clean_audio.size() < ctx.total_a_floats)
    throw std::runtime_error("sampler: render_windowed audio lock requires populated clean_audio");
  if (seq_steps > 0 && base.noise_video.size() < ctx.total_v_floats)
    throw std::runtime_error("sampler: sequential window sampling requires populated noise_video");
  if ((ctx.has_any_pin || ctx.has_audio_mask) && b.latents.mask == nullptr)
    throw std::runtime_error("sampler: arena mask buffer not allocated for windowed masks");
  if (seq_steps < ctx.steps && history_count(base.sampler) > 0)
    throw std::runtime_error("sampler: " + std::string(parse::name_of(sampler_names, base.sampler)) +
                             " is not supported with blended windowing; use --window-blend pin or a 0-history sampler (lcm, euler, piflow, res_2s, euler_ancestral)");
  if (const int needed = noise_count(base.sampler, base.sigmas); needed > 0) {
    if (seq_steps > 0 && b.latents.step_noise == nullptr)
      throw std::runtime_error("sampler: arena step_noise buffer not allocated");
    if (int(base.step_noise_video.size()) < needed)
      throw std::runtime_error("sampler: render_windowed " + std::string(parse::name_of(sampler_names, base.sampler)) +
                               " requires step_noise_video for every step");
    for (int s = 0; s < needed; ++s) {
      if (base.step_noise_video[s].size() < ctx.total_v_floats)
        throw std::runtime_error("sampler: render_windowed step_noise_video undersized");
      if (ctx.win_a_floats > 0 && (std::size_t(s) >= base.step_noise_audio.size() || base.step_noise_audio[s].size() < ctx.total_a_floats))
        throw std::runtime_error("sampler: render_windowed step_noise_audio undersized");
    }
  }
}

void build_window_modulations(const Buffers& b, const Request& base, std::span<const ContextWindow> windows,
                              WindowContext& ctx) {
  if (!ctx.need_per_win_tables) return;
  ctx.win_curve_t.resize(windows.size());
  ctx.win_ranges.resize(windows.size());
  if (b.row_mod) ctx.win_row_mod.resize(windows.size());
  if (b.video_head_t) ctx.win_video_head_t.resize(windows.size());
  if (b.audio_head_t) ctx.win_audio_head_t.resize(windows.size());
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    ctx.win_curve_t[wi].assign(std::size_t(ctx.eval_count) * b.timesteps, 0.f);
    ctx.win_ranges[wi].resize(std::size_t(ctx.eval_count) * b.range_count);
    if (b.row_mod) ctx.win_row_mod[wi].assign(std::size_t(ctx.eval_count) * b.row_mod_stride, 0);
    if (b.video_head_t) ctx.win_video_head_t[wi].assign(std::size_t(ctx.eval_count) * b.video_head_stride, 0);
    if (b.audio_head_t) ctx.win_audio_head_t[wi].assign(std::size_t(ctx.eval_count) * b.audio_head_stride, 0);
    const Request unpinned = (ctx.seq_steps > 0 && ctx.seq_steps < ctx.steps)
                                 ? build_window_request(base, windows[wi], false, false)
                                 : Request{};
    for (int idx = 0; idx < ctx.eval_count; ++idx) {
      const EvalPoint& ev = ctx.evals[std::size_t(idx)];
      const Request& req = (ev.step < ctx.seq_steps || ctx.seq_steps == 0) ? ctx.win_reqs[wi] : unpinned;
      const Modulation mod =
          assign_modulation(req, ev.sigma, diff_threshold_for_step(req.sigmas, ev.step, req.diff_diffusion));
      if (int(mod.timesteps.size()) > b.timesteps || int(mod.ranges.size()) > b.range_count ||
          (mod.use_row_mod && !b.row_mod) || (b.row_mod && int(mod.row_mod.size()) > b.row_mod_stride) ||
          (!mod.video_head_t.empty() && (!b.video_head_t || int(mod.video_head_t.size()) > b.video_head_stride)) ||
          (!mod.audio_head_t.empty() && (!b.audio_head_t || int(mod.audio_head_t.size()) > b.audio_head_stride)))
        throw std::runtime_error("sampler: arena modulation tables are undersized for context window");
      std::copy(mod.timesteps.begin(), mod.timesteps.end(), ctx.win_curve_t[wi].begin() + std::size_t(idx) * b.timesteps);
      std::copy(mod.ranges.begin(), mod.ranges.end(), ctx.win_ranges[wi].begin() + std::size_t(idx) * b.range_count);
      if (b.row_mod)
        std::copy(mod.row_mod.begin(), mod.row_mod.end(), ctx.win_row_mod[wi].begin() + std::size_t(idx) * b.row_mod_stride);
      if (b.video_head_t) {
        auto dst = ctx.win_video_head_t[wi].begin() + std::size_t(idx) * b.video_head_stride;
        if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), dst);
        else std::fill_n(dst, b.video_head_stride, mod.video_t);
      }
      if (b.audio_head_t) {
        auto dst = ctx.win_audio_head_t[wi].begin() + std::size_t(idx) * b.audio_head_stride;
        if (!mod.audio_head_t.empty()) std::copy(mod.audio_head_t.begin(), mod.audio_head_t.end(), dst);
        else std::fill_n(dst, b.audio_head_stride, mod.audio_t);
      }
    }
  }
}

void reset_device_masks(const Buffers& b, const WindowContext& ctx, bool zero_noise, cudaStream_t stream) {
  if (b.latents.mask == nullptr || ctx.win_floats == 0) return;
  std::unique_ptr<Pinned> slab = try_pin(ctx.win_floats * sizeof(float), os::host_pin_headroom_bytes());
  gpu::StreamSyncGuard guard{stream};
  float* buf = reinterpret_cast<float*>(slab->data());
  std::fill_n(buf, ctx.win_v_floats, 1.f);
  if (ctx.win_a_floats > 0) std::fill_n(buf + ctx.win_v_floats, ctx.win_a_floats, ctx.audio_forced ? 0.f : 1.f);
  CUDA_CHECK(cudaMemcpyAsync(b.latents.mask, buf, ctx.win_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(b.latents.clean, 0, ctx.win_floats * sizeof(float), stream));
  if (zero_noise) CUDA_CHECK(cudaMemsetAsync(b.latents.noise, 0, ctx.win_floats * sizeof(float), stream));
  gpu::sync_setup(stream);
  guard.dismiss();
}

void refine_window_prompts(Model& model, const Request& base, std::span<const ContextWindow> windows,
                           WindowContext& ctx, cudaStream_t stream) {
  using detail::upload;
  const Buffers& b = model.buffers;
  const auto t0 = std::chrono::steady_clock::now();
  if (!ctx.has_per_win_text) {
    upload(b.text_states, base.text, stream);
    run_refiner(model, b.text_states, detail::text_rows(base), b.text, stream);
  } else {
    ctx.win_refined_text.resize(windows.size());
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const int t_rows = detail::text_rows(ctx.win_reqs[wi]);
      upload(b.text_states, ctx.win_reqs[wi].text, stream);
      detail::init_text_tables(model, t_rows, stream);
      run_refiner(model, b.text_states, t_rows, b.text, stream);
      ctx.win_refined_text[wi].resize(std::size_t(t_rows) * hidden);
      CUDA_CHECK(cudaMemcpyAsync(ctx.win_refined_text[wi].data(), b.text,
                                 ctx.win_refined_text[wi].size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
    }
    upload(b.positions, windows[0].layout.positions, stream);
    embed::build_rope(b.positions, windows[0].layout.rows, model.weights.inv_freq, b.rope, stream);
    upload(b.text, ctx.win_refined_text[0], stream);
  }
  gpu::sync_download(stream);
  ctx.refiner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void activate_window(Model& model, std::span<const ContextWindow> windows, WindowContext& ctx, std::size_t wi,
                     cudaStream_t stream, bool is_phase1) {
  if (!ctx.need_per_win_tables || int(wi) == ctx.active_win_idx) return;
  const ContextWindow& win = windows[wi];
  const ContextWindow& prev = windows[ctx.active_win_idx];
  if (is_phase1 && ctx.is_shared_rope && !ctx.has_per_win_text && !ctx.has_video_mask && !ctx.has_audio_mask && same_pin_span(win, prev)) {
    ctx.active_win_idx = int(wi);
    return;
  }
  using detail::upload;
  const Buffers& b = model.buffers;
  if (ctx.has_per_win_text) upload(b.text, ctx.win_refined_text[wi], stream);
  if (!ctx.is_shared_rope) {
    upload(b.positions, win.layout.positions, stream);
    embed::build_rope(b.positions, win.layout.rows, model.weights.inv_freq, b.rope, stream);
    if (!same_layout_plan(win.layout, prev.layout))
      plan::begin(ctx.win_attn, win.layout.plan, k_plan_dims, model.plan, b.plan_state, stream, false);
  }
  upload(b.curve_t, ctx.win_curve_t[wi], stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(ctx.win_curve_t[wi].size()), b.curve, stream,
                      model.weights.curve_dim);
  upload(b.ranges, ctx.win_ranges[wi], stream);
  if (b.row_mod) upload(b.row_mod, ctx.win_row_mod[wi], stream);
  if (b.video_head_t) upload(b.video_head_t, ctx.win_video_head_t[wi], stream);
  if (b.audio_head_t) upload(b.audio_head_t, ctx.win_audio_head_t[wi], stream);
  ctx.active_win_idx = int(wi);
}

WindowContext prepare_window_tables(Model& model, const Request& base, std::span<const ContextWindow> windows,
                                    const plan::Settings& attention, RestoreReblock& restore_reblock,
                                    int seq_steps, cudaStream_t stream) {
  WindowContext ctx;
  ctx.steps = int(base.sigmas.size()) - 1;
  ctx.seq_steps = seq_steps;
  ctx.evals = eval_schedule(base.sampler, base.sigmas);
  ctx.eval_count = int(ctx.evals.size());
  for (const EvalPoint& ev : ctx.evals)
    if (ev.step < seq_steps) ++ctx.seq_evals;
  const ContextWindow& w0 = windows[0];
  ctx.win_t = w0.video_len;
  ctx.win_audio_t = w0.audio_len;
  ctx.hw = base.video_h * base.video_w;
  ctx.win_v_floats = std::size_t(latent_channels) * ctx.win_t * ctx.hw;
  ctx.win_a_floats = std::size_t(audio_in) * audio_streams * ctx.win_audio_t;
  ctx.win_floats = ctx.win_v_floats + ctx.win_a_floats;
  ctx.total_v_floats = base.video.size();
  ctx.total_a_floats = base.audio.size();
  ctx.audio_forced = detail::is_audio_forced(base);
  ctx.has_audio_mask = detail::has_partial_audio_mask(base, ctx.total_a_floats);
  ctx.has_video_mask = !base.mask_video.empty() && base.mask_video.size() >= ctx.total_v_floats;

  const Buffers& b = model.buffers;
  model.buffers.qkv_stats_valid.fill(false);
  model.buffers.qkv_cfg_branch = 0;
  validate_windows(model, base, windows, ctx, seq_steps);

  ctx.win_attn = windowed_attention(attention);

  ctx.win_reqs.reserve(windows.size());
  for (const ContextWindow& w : windows)
    ctx.win_reqs.push_back(build_window_request(base, w, seq_steps > 0, false));
  ctx.need_per_win_tables = ctx.has_per_win_text || ctx.has_any_pin || ctx.has_video_mask || ctx.has_audio_mask || !ctx.is_shared_rope;
  build_window_modulations(b, base, windows, ctx);

  reset_device_masks(b, ctx, true, stream);
  detail::init_render_tables(model, ctx.win_reqs[0], ctx.win_attn, stream);
  ctx.phase1_reblock_sparse = plan::spark::sparse_rows(w0.layout.plan);
  restore_reblock.phase1 = std::move(model.plan.reblock_cache);

  std::size_t max_cond_v = 0, max_cond_a = 0;
  for (const ContextWindow& w : windows) {
    max_cond_v = std::max(max_cond_v, w.cond_video.size());
    max_cond_a = std::max(max_cond_a, w.cond_audio.size());
  }
  ctx.shared_cond_v = shared_prefix_len(w0.cond_video, windows,
                                        [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_video; });
  ctx.shared_cond_a = shared_prefix_len(w0.cond_audio, windows,
                                        [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_audio; });
  if (ctx.shared_cond_v > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_video, w0.cond_video.data(), ctx.shared_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (ctx.shared_cond_a > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_audio, w0.cond_audio.data(), ctx.shared_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
  ctx.tail_cond_v = max_cond_v - ctx.shared_cond_v;
  ctx.tail_cond_a = max_cond_a - ctx.shared_cond_a;

  refine_window_prompts(model, base, windows, ctx, stream);
  return ctx;
}

void upload_cond_tail(const Buffers& b, const WindowContext& ctx, const ContextWindow& win,
                      float* buf_v, float* buf_a, cudaStream_t stream) {
  const std::size_t tv = win.cond_video.size() > ctx.shared_cond_v ? win.cond_video.size() - ctx.shared_cond_v : 0;
  if (tv > 0) {
    std::memcpy(buf_v, win.cond_video.data() + ctx.shared_cond_v, tv * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(b.cond_video + ctx.shared_cond_v, buf_v, tv * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  const std::size_t ta = win.cond_audio.size() > ctx.shared_cond_a ? win.cond_audio.size() - ctx.shared_cond_a : 0;
  if (ta > 0) {
    std::memcpy(buf_a, win.cond_audio.data() + ctx.shared_cond_a, ta * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + ctx.shared_cond_a, buf_a, ta * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

void copy_carry_d2d(const Buffers& b, const WindowContext& ctx, const ContextWindow& prev, const ContextWindow& win,
                    cudaStream_t stream) {
  if (!win.pin_video.empty()) {
    const int src_v = (win.video_begin + win.pin_video.begin) - prev.video_begin;
    const std::size_t pitch = std::size_t(ctx.win_t) * ctx.hw * sizeof(float);
    const std::size_t width = std::size_t(win.pin_video.len()) * ctx.hw * sizeof(float);
    CUDA_CHECK(cudaMemcpy2DAsync(b.latents.clean + std::size_t(win.pin_video.begin) * ctx.hw, pitch,
                                 b.denoised + std::size_t(src_v) * ctx.hw, pitch, width, latent_channels,
                                 cudaMemcpyDeviceToDevice, stream));
  }
  if (!ctx.audio_forced && ctx.win_a_floats > 0 && !win.pin_audio.empty()) {
    const int src_a = (win.audio_begin + win.pin_audio.begin) - prev.audio_begin;
    const std::size_t pitch = std::size_t(ctx.win_audio_t) * sizeof(float);
    const std::size_t width = std::size_t(win.pin_audio.len()) * sizeof(float);
    CUDA_CHECK(cudaMemcpy2DAsync(b.latents.clean + ctx.win_v_floats + win.pin_audio.begin, pitch,
                                 b.denoised + ctx.win_v_floats + src_a, pitch, width, audio_in * audio_streams,
                                 cudaMemcpyDeviceToDevice, stream));
  }
}

void upload_phase1_window(const Buffers& b, const Request& base, std::span<const ContextWindow> windows,
                          const WindowContext& ctx, std::size_t wi, SeqStaging& st,
                          std::pair<PinSpan, PinSpan>& prev_mask_sig, cudaStream_t stream) {
  const ContextWindow& win = windows[wi];
  upload_cond_tail(b, ctx, win, st.cond_v, st.cond_a, stream);

  if (b.latents.mask != nullptr) {
    const std::pair<PinSpan, PinSpan> sig{win.pin_video, win.pin_audio};
    if (ctx.has_video_mask || ctx.has_audio_mask || sig != prev_mask_sig) {
      if (!ctx.win_reqs[wi].mask_video.empty())
        std::memcpy(st.mask_v, ctx.win_reqs[wi].mask_video.data(), ctx.win_v_floats * sizeof(float));
      else
        std::fill_n(st.mask_v, ctx.win_v_floats, 1.f);
      CUDA_CHECK(cudaMemcpyAsync(b.latents.mask, st.mask_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (ctx.win_a_floats > 0) {
        if (!ctx.win_reqs[wi].mask_audio.empty())
          std::memcpy(st.mask_a, ctx.win_reqs[wi].mask_audio.data(), ctx.win_a_floats * sizeof(float));
        else
          std::fill_n(st.mask_a, ctx.win_a_floats, ctx.audio_forced ? 0.f : 1.f);
        CUDA_CHECK(cudaMemcpyAsync(b.latents.mask + ctx.win_v_floats, st.mask_a, ctx.win_a_floats * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }
      prev_mask_sig = sig;
    }

    if (ctx.has_video_mask && !ctx.win_reqs[wi].clean_video.empty()) {
      std::memcpy(st.clean_v, ctx.win_reqs[wi].clean_video.data(), ctx.win_v_floats * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(b.latents.clean, st.clean_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemsetAsync(b.latents.clean, 0, ctx.win_v_floats * sizeof(float), stream));
    }
    if (ctx.win_a_floats > 0) {
      if ((ctx.audio_forced || ctx.has_audio_mask) && base.clean_audio.size() >= ctx.total_a_floats) {
        copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, st.clean_a, ctx.win_audio_t, 0, ctx.win_audio_t);
        CUDA_CHECK(cudaMemcpyAsync(b.latents.clean + ctx.win_v_floats, st.clean_a, ctx.win_a_floats * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      } else {
        CUDA_CHECK(cudaMemsetAsync(b.latents.clean + ctx.win_v_floats, 0, ctx.win_a_floats * sizeof(float), stream));
      }
    }
    if (wi > 0) copy_carry_d2d(b, ctx, windows[wi - 1], win, stream);

    if (base.noise_video.size() >= ctx.total_v_floats) {
      if (ctx.has_video_mask) {
        copy_video(base.noise_video.data(), base.video_t, win.video_begin, st.noise_v, ctx.win_t, 0, ctx.win_t, ctx.hw);
        CUDA_CHECK(cudaMemcpyAsync(b.latents.noise, st.noise_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      } else if (wi > 0 && !win.pin_video.empty()) {
        const int carry_v = win.pin_video.len();
        copy_video(base.noise_video.data(), base.video_t, win.video_begin + win.pin_video.begin, st.noise_v, carry_v, 0, carry_v, ctx.hw);
        const std::size_t width = std::size_t(carry_v) * ctx.hw * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(b.latents.noise + std::size_t(win.pin_video.begin) * ctx.hw,
                                     std::size_t(ctx.win_t) * ctx.hw * sizeof(float), st.noise_v, width, width,
                                     latent_channels, cudaMemcpyHostToDevice, stream));
      }
    }
  }

  copy_video(base.video.data(), base.video_t, win.video_begin, st.x_v, ctx.win_t, 0, ctx.win_t, ctx.hw);
  CUDA_CHECK(cudaMemcpyAsync(b.x, st.x_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (ctx.win_a_floats > 0) {
    copy_audio(base.audio.data(), base.audio_t, win.audio_begin, st.x_a, ctx.win_audio_t, 0, ctx.win_audio_t);
    CUDA_CHECK(cudaMemcpyAsync(b.x + ctx.win_v_floats, st.x_a, ctx.win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

void stage_phase1_step_noise(const Buffers& b, const Request& base, const WindowContext& ctx,
                             const ContextWindow& win, int step, SeqStaging& st, cudaStream_t stream) {
  if (b.latents.step_noise == nullptr || std::size_t(step) >= base.step_noise_video.size() ||
      base.step_noise_video[step].size() < ctx.total_v_floats)
    throw std::runtime_error("sampler: missing step_noise_video for phase 1 step " + std::to_string(step));
  const int slot = step & 1;
  if (st.step_busy[slot]) gpu::sync_stage(st.step_ev[slot]);
  copy_video(base.step_noise_video[step].data(), base.video_t, win.video_begin, st.step_nv[slot], ctx.win_t, 0, ctx.win_t, ctx.hw);
  CUDA_CHECK(cudaMemcpyAsync(b.latents.step_noise, st.step_nv[slot], ctx.win_v_floats * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  if (ctx.win_a_floats > 0) {
    if (std::size_t(step) >= base.step_noise_audio.size() || base.step_noise_audio[step].size() < ctx.total_a_floats)
      throw std::runtime_error("sampler: missing step_noise_audio for phase 1 step " + std::to_string(step));
    copy_audio(base.step_noise_audio[step].data(), base.audio_t, win.audio_begin, st.step_na[slot], ctx.win_audio_t, 0,
               ctx.win_audio_t);
    CUDA_CHECK(cudaMemcpyAsync(b.latents.step_noise + ctx.win_v_floats, st.step_na[slot],
                               ctx.win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  st.step_ev[slot].record(stream);
  st.step_busy[slot] = true;
}

void run_phase1_steps(Model& model, const Request& base, const WindowContext& ctx, const ContextWindow& win,
                      std::size_t wi, std::size_t win_count, bool win_can_reblock, SeqStaging& st,
                      WindowProgress& wp, std::vector<gpu::Event>& marks, Result& result, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  detail::StepHistory hist{b.res_prev, b.res_prev2};
  const bool defer = !wp.has_step_x0();
  if (defer) marks[0].record(stream);
  const bool has_sigma = lora::has_sigma_gate(model.weights.branch_factors);
  std::uint64_t prev_regime =
      (has_sigma && !ctx.evals.empty()) ? lora::sigma_regime_hash(model.weights.branch_factors, ctx.evals[0].sigma) : 0;
  auto eval_stage = [&](int eidx, const EvalPoint& ev, const float* x_src) {
    wp.active_unit = int(wi) * ctx.seq_evals + eidx;
    if (has_sigma) {
      const std::uint64_t cur_regime = lora::sigma_regime_hash(model.weights.branch_factors, ev.sigma);
      if (cur_regime != prev_regime) {
        model.buffers.qkv_stats_valid.fill(false);
        if (model.plan.reblock_cache) model.plan.reblock_cache->invalidate(stream);
        prev_regime = cur_regime;
      }
    }
    std::unique_ptr<plan::ReblockCache> detached;
    if (win_can_reblock && eidx == ctx.seq_evals - 1 && model.plan.reblock_cache &&
        !model.plan.reblock_cache->can_reuse(0, eidx, ctx.phase1_reblock_sparse, heads))
      detached = std::move(model.plan.reblock_cache);
    detail::mask_input_at(ctx.win_reqs[wi], b.latents, ev, x_src, b.x_in, stream);
    evaluate_with_capture(model, ctx.win_reqs[wi], eidx, ctx.eval_count, ev, ctx.win_attn, b.x_in, b.denoised, nullptr,
                          stream);
    if (detached) model.plan.reblock_cache = std::move(detached);
    mask_output(ctx.win_reqs[wi], b.latents, ev.step, b.denoised, stream);
  };
  int eval_idx = 0;
  for (int step = 0; step < ctx.seq_steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool sub = has_substep(base.sampler, base.sigmas, step);
    const StepCoeffs coeffs = step_coeffs(base.sampler, base.sigmas, step, base.shift_video);
    if (!defer) marks[0].record(stream);
    eval_stage(eval_idx, ctx.evals[std::size_t(eval_idx)], b.x);
    if (sub) {
      CUDA_CHECK(cudaMemcpyAsync(b.res_prev, b.denoised, ctx.win_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      const StepCoeffs sc = substep_coeffs(base.sampler, base.sigmas, step);
      steps::linear(b.denoised, b.x, nullptr, nullptr, nullptr, ctx.win_floats, {sc.w0, sc.c_x, 0.f, 0.f, 0.f}, stream);
      eval_stage(eval_idx + 1, ctx.evals[std::size_t(eval_idx + 1)], b.denoised);
      steps::linear(b.x, b.denoised, b.res_prev, nullptr, nullptr, ctx.win_floats, coeffs, stream);
    } else {
      if (coeffs.c_eps != 0.f) stage_phase1_step_noise(b, base, ctx, win, step, st, stream);
      steps::linear(b.x, b.denoised, hist.d1(step), hist.d2(step), coeffs.c_eps != 0.f ? b.latents.step_noise : nullptr,
                    ctx.win_floats, coeffs, stream);
      if (step + 1 < ctx.seq_steps && history_count(base.sampler) > 0) hist.push(b.denoised, ctx.win_floats, stream);
    }
    eval_idx += sub ? 2 : 1;
    if (defer) {
      marks[std::size_t(step + 1)].record(stream);
    } else {
      marks[1].record(stream);
      gpu::sync_diagnostic(marks[1]);
      float ms_f = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms_f, marks[0], marks[1]));
      result.step_ms.push_back(double(ms_f));
      wp.emit_step_x0(int(wi) * ctx.seq_evals + eval_idx - 1, b.denoised, true, ctx.win_t, base.video_h, base.video_w,
                      double(ms_f), stream);
      log("window_step", std::format("phase=seq window={}/{} step={}/{} ms={:.1f}", wi + 1, win_count, step + 1, ctx.steps, double(ms_f)));
    }
  }
}

SeqState run_sequential_phase(Model& model, const Request& base, std::span<const ContextWindow> windows,
                              WindowContext& ctx, RestoreReblock& restore_reblock, QkvStats& qkv_bank,
                              WindowProgress& wp, Result& result, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const bool need_step_noise = noise_count(base.sampler, base.sigmas) > 0;
  SeqStaging st(ctx.win_v_floats, ctx.win_a_floats, b.latents.mask != nullptr, ctx.has_video_mask,
                ctx.audio_forced || ctx.has_audio_mask, ctx.tail_cond_v, ctx.tail_cond_a, need_step_noise);
  gpu::StreamSyncGuard stream_guard{stream};

  SeqState out{std::vector<float>(ctx.total_v_floats, 0.f),
               ctx.audio_forced ? base.clean_audio : std::vector<float>(ctx.total_a_floats, 0.f)};
  const bool defer = !wp.has_step_x0();
  std::vector<gpu::Event> marks;
  marks.reserve(std::size_t(defer ? ctx.seq_steps + 1 : 2));
  for (int i = 0; i < (defer ? ctx.seq_steps + 1 : 2); ++i) marks.push_back(gpu::Event::create(0));

  const int spark_warmup = plan::warmup_steps(ctx.win_attn, ctx.eval_count);
  const bool use_p1_reblock = ctx.win_attn.variant == plan::Variant::spark && restore_reblock.phase1 != nullptr &&
                              ctx.seq_evals >= spark_warmup + 2;
  std::pair<PinSpan, PinSpan> prev_mask_sig{};
  int owned_v = 0, owned_a = 0;

  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const ContextWindow& win = windows[wi];
    model.buffers.qkv_stats_valid.fill(false);
    activate_window(model, windows, ctx, wi, stream, true);
    upload_phase1_window(b, base, windows, ctx, wi, st, prev_mask_sig, stream);

    const bool win_can_reblock = use_p1_reblock && plan::spark::sparse_rows(win.layout.plan) == ctx.phase1_reblock_sparse;
    if (win_can_reblock) model.plan.reblock_cache = std::move(restore_reblock.phase1);
    run_phase1_steps(model, base, ctx, win, wi, windows.size(), win_can_reblock, st, wp, marks, result, stream);
    if (win_can_reblock) {
      model.plan.reblock_cache->invalidate(stream);
      restore_reblock.phase1 = std::move(model.plan.reblock_cache);
    }
    if (qkv_bank.enabled) {
      qkv_bank.valid[wi] = model.buffers.qkv_stats_valid;
      copy_qkv_stats_branch0_d2h(b, qkv_bank, wi, stream);
    }

    const int commit_v = std::clamp(owned_v - win.video_begin, 0, ctx.win_t);
    const int own_v = ctx.win_t - commit_v;
    const int commit_a = ctx.win_audio_t > 0 ? std::clamp(owned_a - win.audio_begin, 0, ctx.win_audio_t) : 0;
    const int own_a = ctx.win_audio_t - commit_a;
    if (win.pin_video.end > commit_v || win.pin_audio.end > commit_a)
      throw std::runtime_error("sampler: carry pin exceeds sequential commit frontier");
    if (own_v > 0) {
      const std::size_t dst_p = std::size_t(own_v) * ctx.hw * sizeof(float);
      CUDA_CHECK(cudaMemcpy2DAsync(st.x_v, dst_p, b.x + std::size_t(commit_v) * ctx.hw,
                                   std::size_t(ctx.win_t) * ctx.hw * sizeof(float), dst_p, latent_channels,
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (!ctx.audio_forced && ctx.win_a_floats > 0 && own_a > 0) {
      const std::size_t dst_p = std::size_t(own_a) * sizeof(float);
      CUDA_CHECK(cudaMemcpy2DAsync(st.x_a, dst_p, b.x + ctx.win_v_floats + commit_a,
                                   std::size_t(ctx.win_audio_t) * sizeof(float), dst_p, audio_in * audio_streams,
                                   cudaMemcpyDeviceToHost, stream));
    }
    gpu::sync_download(stream);
    st.step_busy = {false, false};
    if (defer) {
      for (int step = 0; step < ctx.seq_steps; ++step) {
        float ms_f = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_f, marks[std::size_t(step)], marks[std::size_t(step + 1)]));
        result.step_ms.push_back(double(ms_f));
        log("window_step", std::format("phase=seq window={}/{} step={}/{} ms={:.1f}", wi + 1, windows.size(), step + 1, ctx.steps, double(ms_f)));
      }
    }
    if (own_v > 0) copy_video(st.x_v, own_v, 0, out.video.data(), base.video_t, win.video_begin + commit_v, own_v, ctx.hw);
    if (!ctx.audio_forced && ctx.win_a_floats > 0 && own_a > 0)
      copy_audio(st.x_a, own_a, 0, out.audio.data(), base.audio_t, win.audio_begin + commit_a, own_a);
    owned_v = std::max(owned_v, win.video_begin + ctx.win_t);
    owned_a = std::max(owned_a, win.audio_begin + ctx.win_audio_t);
  }
  stream_guard.dismiss();
  return out;
}

void prepare_phase2_state(Model& model, const Request& base, std::span<const ContextWindow> windows,
                          WindowContext& ctx, RestoreReblock& restore_reblock, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  if (ctx.seq_steps > 0) {
    if (!ctx.has_video_mask && !ctx.audio_forced && !ctx.has_audio_mask) {
      for (Request& wr : ctx.win_reqs) { wr.mask_video.clear(); wr.mask_audio.clear(); }
      ctx.phase2_disable_mask = true;
    } else if (!ctx.has_video_mask && ctx.audio_forced) {
      reset_device_masks(b, ctx, false, stream);
      for (Request& wr : ctx.win_reqs) wr.mask_video.clear();
    } else {
      reset_device_masks(b, ctx, false, stream);
      for (std::size_t wi = 0; wi < windows.size(); ++wi) {
        if (ctx.has_video_mask) {
          ctx.win_reqs[wi].mask_video.assign(ctx.win_v_floats, 1.f);
          if (base.mask_video.size() >= ctx.total_v_floats)
            copy_video(base.mask_video.data(), base.video_t, windows[wi].video_begin,
                       ctx.win_reqs[wi].mask_video.data(), ctx.win_t, 0, ctx.win_t, ctx.hw);
        } else {
          ctx.win_reqs[wi].mask_video.clear();
        }
        if (ctx.has_audio_mask) {
          ctx.win_reqs[wi].mask_audio.assign(ctx.win_a_floats, 1.f);
          copy_audio(base.mask_audio.data(), base.audio_t, windows[wi].audio_begin,
                     ctx.win_reqs[wi].mask_audio.data(), ctx.win_audio_t, 0, ctx.win_audio_t);
        } else if (!ctx.audio_forced) {
          ctx.win_reqs[wi].mask_audio.clear();
        }
      }
    }
  }
  ctx.phase2_shared_tables = ctx.is_shared_rope && !ctx.has_per_win_text && !ctx.has_video_mask && !ctx.has_audio_mask;
  if (ctx.phase2_shared_tables && ctx.active_win_idx != 0)
    activate_window(model, windows, ctx, 0, stream, false);

  const int spark_warmup = plan::warmup_steps(ctx.win_attn, ctx.eval_count);
  const int p2_spark_steps = ctx.eval_count - std::max(ctx.seq_evals, spark_warmup);
  if (ctx.win_attn.variant == plan::Variant::spark && ctx.win_attn.reblock_reuse && p2_spark_steps >= 2) {
    std::size_t total_bytes = 0;
    for (const ContextWindow& w : windows) {
      const int sp = plan::spark::sparse_rows(w.layout.plan);
      total_bytes += std::size_t(block_count) * round_up(std::size_t(heads) * sp * sizeof(std::int32_t), std::size_t(256));
    }
    const std::size_t owned = restore_reblock.phase1 ? restore_reblock.phase1->host_bytes() : 0;
    const std::size_t cap = std::min(std::size_t(4) << 30, plan::host_pin_budget_bytes(owned));
    if (total_bytes > 0 && total_bytes <= cap) {
      restore_reblock.per_win.resize(windows.size());
      if (restore_reblock.phase1) {
        restore_reblock.phase1->invalidate(stream);
        restore_reblock.per_win[0] = std::move(restore_reblock.phase1);
      } else {
        restore_reblock.per_win[0] = std::make_unique<plan::ReblockCache>();
        restore_reblock.per_win[0]->prepare(block_count, plan::spark::sparse_rows(windows[0].layout.plan), heads, true);
      }
      for (std::size_t wi = 1; wi < windows.size(); ++wi) {
        restore_reblock.per_win[wi] = std::make_unique<plan::ReblockCache>();
        restore_reblock.per_win[wi]->prepare(block_count, plan::spark::sparse_rows(windows[wi].layout.plan), heads, false);
      }
      return;
    }
    if (total_bytes > cap) perf::state().note("reblock_cache_window_skip", "over_host_pin_budget");
  }
  model.plan.reblock_cache.reset();
  restore_reblock.phase1.reset();
}

void normalize_windowed_output(const Request& base, const WindowContext& ctx, int step,
                               std::vector<float>& acc_video, std::vector<float>& acc_audio,
                               const std::vector<float>& w_video, const std::vector<float>& w_audio) {
  const std::size_t f = std::size_t(ctx.hw);
  for (int c = 0; c < latent_channels; ++c) {
    float* ch = acc_video.data() + std::size_t(c) * base.video_t * f;
    for (int t = 0; t < base.video_t; ++t) {
      const float inv = 1.f / w_video[t];
      float* row = ch + std::size_t(t) * f;
      for (std::size_t i = 0; i < f; ++i) row[i] *= inv;
    }
  }
  if (ctx.audio_forced) {
    acc_audio = base.clean_audio;
  } else if (ctx.total_a_floats > 0) {
    for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
      float* row = acc_audio.data() + std::size_t(lane) * base.audio_t;
      for (int t = 0; t < base.audio_t; ++t) row[t] /= w_audio[t];
    }
  }
  if (ctx.has_video_mask && base.clean_video.size() >= ctx.total_v_floats) {
    const float diff_t = diff_threshold_for_step(base.sigmas, step, base.diff_diffusion, true);
    for (std::size_t i = 0; i < ctx.total_v_floats; ++i) {
      float m = base.mask_video[i];
      if (diff_t >= 0.f) m = (m > 1e-6f && m > diff_t) ? 1.f : 0.f;
      acc_video[i] = blend_f32(acc_video[i], m, base.clean_video[i], 1.f - m);
    }
  }
  if (ctx.has_audio_mask && base.clean_audio.size() >= ctx.total_a_floats) {
    for (std::size_t i = 0; i < ctx.total_a_floats; ++i) {
      const float m = base.mask_audio[i];
      acc_audio[i] = blend_f32(acc_audio[i], m, base.clean_audio[i], 1.f - m);
    }
  }
}

void apply_host_step(const Request& base, const WindowContext& ctx, int step, StepCoeffs c,
                     const std::vector<float>& d0_v, const std::vector<float>& d0_a,
                     const std::vector<float>* d1_v, const std::vector<float>* d1_a,
                     std::vector<float>& x_video, std::vector<float>& x_audio) {
  if (c.c_x == 0.f && c.w0 == 1.f && c.w1 == 0.f && c.c_eps == 0.f) {
    x_video = d0_v;
    x_audio = d0_a;
    return;
  }
  if (c.c_eps != 0.f &&
      (std::size_t(step) >= base.step_noise_video.size() || base.step_noise_video[step].size() < ctx.total_v_floats ||
       (ctx.total_a_floats > 0 && (std::size_t(step) >= base.step_noise_audio.size() || base.step_noise_audio[step].size() < ctx.total_a_floats))))
    throw std::runtime_error("sampler: missing step_noise for windowed step " + std::to_string(step));
  auto apply_linear = [&](std::vector<float>& x, const std::vector<float>& d0, const std::vector<float>* d1,
                          const std::vector<float>* step_eps, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      float acc = c.c_x != 0.f ? c.c_x * x[i] : 0.f;
      acc += c.w0 * d0[i];
      if (c.w1 != 0.f && d1 != nullptr) acc += c.w1 * (*d1)[i];
      if (step_eps != nullptr) acc += c.c_eps * (*step_eps)[i];
      x[i] = acc;
    }
  };
  const std::vector<float>* nv = c.c_eps != 0.f ? &base.step_noise_video[step] : nullptr;
  apply_linear(x_video, d0_v, d1_v, nv, ctx.total_v_floats);
  if (ctx.total_a_floats > 0) {
    const std::vector<float>* na = c.c_eps != 0.f ? &base.step_noise_audio[step] : nullptr;
    apply_linear(x_audio, d0_a, d1_a, na, ctx.total_a_floats);
  }
}

void stage_joint_window(const Buffers& b, const Request& base, const WindowContext& ctx, const ContextWindow& win,
                        std::size_t wi, const std::vector<float>& x_video, const std::vector<float>& x_audio,
                        std::size_t clean_a_slot, std::size_t mask_a_slot, std::size_t mask_v_slot, WinSlot& sl,
                        cudaStream_t stream) {
  if (sl.h2d_busy) gpu::sync_stage(sl.h2d_ev);
  copy_video(x_video.data(), base.video_t, win.video_begin, sl.x_v, ctx.win_t, 0, ctx.win_t, ctx.hw);
  copy_audio(x_audio.data(), base.audio_t, win.audio_begin, sl.x_a, ctx.win_audio_t, 0, ctx.win_audio_t);
  if (clean_a_slot > 0 && base.clean_audio.size() >= ctx.total_a_floats)
    copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, sl.clean_a, ctx.win_audio_t, 0, ctx.win_audio_t);
  if (mask_a_slot > 0)
    std::memcpy(sl.mask_a, ctx.win_reqs[wi].mask_audio.data(), mask_a_slot * sizeof(float));
  if (mask_v_slot > 0) {
    std::memcpy(sl.mask_v, ctx.win_reqs[wi].mask_video.data(), mask_v_slot * sizeof(float));
    std::memcpy(sl.clean_v, ctx.win_reqs[wi].clean_video.data(), mask_v_slot * sizeof(float));
    if (base.noise_video.size() >= ctx.total_v_floats)
      copy_video(base.noise_video.data(), base.video_t, win.video_begin, sl.noise_v, ctx.win_t, 0, ctx.win_t, ctx.hw);
    else
      std::fill_n(sl.noise_v, mask_v_slot, 0.f);
  }
  upload_cond_tail(b, ctx, win, sl.cond_v, sl.cond_a, stream);
  CUDA_CHECK(cudaMemcpyAsync(b.x, sl.x_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (ctx.win_a_floats > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.x + ctx.win_v_floats, sl.x_a, ctx.win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (clean_a_slot > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.latents.clean + ctx.win_v_floats, sl.clean_a, clean_a_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (mask_a_slot > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.latents.mask + ctx.win_v_floats, sl.mask_a, mask_a_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (mask_v_slot > 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.latents.mask, sl.mask_v, mask_v_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.latents.clean, sl.clean_v, mask_v_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.latents.noise, sl.noise_v, mask_v_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  sl.h2d_ev.record(stream);
  sl.h2d_busy = true;
}

void run_joint_phase(Model& model, const Request& base, std::span<const ContextWindow> windows, WindowContext& ctx,
                     RestoreReblock& restore_reblock, QkvStats& qkv_bank, WindowProgress& wp,
                     std::vector<float>& x_video, std::vector<float>& x_audio, Result& result, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  Latents phase2_latents = b.latents;
  if (ctx.phase2_disable_mask) phase2_latents.mask = nullptr;
  std::vector<float> acc_video(ctx.total_v_floats, 0.f), acc_audio(ctx.total_a_floats, 0.f);
  std::vector<float> w_video(base.video_t, 0.f), w_audio(base.audio_t, 0.f), prev_den_v(ctx.win_v_floats);
  const std::size_t clean_a_slot =
      ((ctx.audio_forced || ctx.has_audio_mask) && phase2_latents.mask != nullptr) ? ctx.win_a_floats : 0;
  const std::size_t mask_a_slot = (ctx.has_audio_mask && phase2_latents.mask != nullptr) ? ctx.win_a_floats : 0;
  const std::size_t mask_v_slot = (ctx.has_video_mask && phase2_latents.mask != nullptr) ? ctx.win_v_floats : 0;
  const std::size_t den_a_slot = (!ctx.audio_forced) ? ctx.win_a_floats : 0;
  WinSlots slots(ctx.win_v_floats, ctx.win_a_floats, clean_a_slot, mask_a_slot, mask_v_slot, ctx.tail_cond_v,
                 ctx.tail_cond_a, den_a_slot);
  gpu::StreamSyncGuard stream_guard{stream};

  std::vector<float> d1_video, d1_audio, x_mid_video, x_mid_audio;
  if (stage_count(base.sampler) > 1) {
    d1_video.resize(ctx.total_v_floats);
    d1_audio.resize(ctx.total_a_floats);
    x_mid_video.resize(ctx.total_v_floats);
    x_mid_audio.resize(ctx.total_a_floats);
  }

  const bool has_sigma = lora::has_sigma_gate(model.weights.branch_factors);
  const std::size_t init_eval_idx = (ctx.seq_evals > 0) ? std::size_t(ctx.seq_evals - 1) : std::size_t(0);
  std::uint64_t prev_regime =
      (has_sigma && init_eval_idx < ctx.evals.size())
          ? lora::sigma_regime_hash(model.weights.branch_factors, ctx.evals[init_eval_idx].sigma)
          : 0;
  auto eval_joint_stage = [&](int eidx, const EvalPoint& ev, const std::vector<float>& src_v,
                              const std::vector<float>& src_a, double& seam_sum, double& seam_max, int& seam_pairs) {
    if (has_sigma) {
      const std::uint64_t cur_regime = lora::sigma_regime_hash(model.weights.branch_factors, ev.sigma);
      if (cur_regime != prev_regime) {
        model.buffers.qkv_stats_valid.fill(false);
        for (auto& valid : qkv_bank.valid) valid.fill(false);
        for (auto& cache : restore_reblock.per_win)
          if (cache) cache->invalidate(stream);
        prev_regime = cur_regime;
      }
    }
    std::fill(acc_video.begin(), acc_video.end(), 0.f);
    std::fill(w_video.begin(), w_video.end(), 0.f);
    if (!ctx.audio_forced && ctx.total_a_floats > 0) {
      std::fill(acc_audio.begin(), acc_audio.end(), 0.f);
      std::fill(w_audio.begin(), w_audio.end(), 0.f);
    }
    auto retire = [&](std::size_t r_wi, int r_slot) {
      const ContextWindow& rw = windows[r_wi];
      WinSlot& rsl = slots.s[r_slot];
      gpu::sync_download(rsl.d2h_ev);
      if (r_wi > 0) {
        const double l1 = overlap_rel_l1(prev_den_v.data(), windows[r_wi - 1].video_begin, ctx.win_t, rsl.den_v, rw.video_begin, ctx.win_t, ctx.hw);
        seam_sum += l1; seam_max = std::max(seam_max, l1); ++seam_pairs;
      }
      accum_video(rsl.den_v, ctx.win_t, ctx.hw, rw.video_begin, rw.video_weights, acc_video.data(), base.video_t);
      for (int j = 0; j < ctx.win_t; ++j) w_video[rw.video_begin + j] += rw.video_weights[j];
      if (!ctx.audio_forced && ctx.win_a_floats > 0) {
        accum_audio(rsl.den_a, ctx.win_audio_t, rw.audio_begin, rw.audio_weights, acc_audio.data(), base.audio_t);
        for (int j = 0; j < ctx.win_audio_t; ++j) w_audio[rw.audio_begin + j] += rw.audio_weights[j];
      }
      if (r_wi + 1 < windows.size()) std::memcpy(prev_den_v.data(), rsl.den_v, ctx.win_v_floats * sizeof(float));
    };

    bool has_pending = false;
    std::size_t pending_wi = 0;
    int pending_slot = 0;
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const int slot = int(wi & 1);
      WinSlot& sl = slots.s[slot];
      stage_joint_window(b, base, ctx, windows[wi], wi, src_v, src_a, clean_a_slot, mask_a_slot, mask_v_slot, sl,
                         stream);
      if (qkv_bank.enabled) {
        model.buffers.qkv_stats_valid = qkv_bank.valid[wi];
        if (eidx > 0) copy_qkv_stats_branch0_h2d(b, qkv_bank, wi, stream);
      } else if (windows.size() > 1) {
        model.buffers.qkv_stats_valid.fill(false);
      }
      if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);
      if (!ctx.phase2_shared_tables) activate_window(model, windows, ctx, wi, stream, false);
      wp.active_unit = int(windows.size()) * ctx.seq_evals + (eidx - ctx.seq_evals) * int(windows.size()) + int(wi);
      detail::mask_input_at(ctx.win_reqs[wi], phase2_latents, ev, b.x, b.x_in, stream);
      evaluate_with_capture(model, ctx.win_reqs[wi], eidx, ctx.eval_count, ev, ctx.win_attn, b.x_in, b.denoised,
                            nullptr, stream);
      mask_output(ctx.win_reqs[wi], phase2_latents, ev.step, b.denoised, stream);
      if (qkv_bank.enabled) {
        qkv_bank.valid[wi] = model.buffers.qkv_stats_valid;
        if (eidx + 1 < ctx.eval_count) copy_qkv_stats_branch0_d2h(b, qkv_bank, wi, stream);
      }
      if (!restore_reblock.per_win.empty()) {
        if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
        restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
      }
      CUDA_CHECK(cudaMemcpyAsync(sl.den_v, b.denoised, ctx.win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
      if (den_a_slot > 0)
        CUDA_CHECK(cudaMemcpyAsync(sl.den_a, b.denoised + ctx.win_v_floats, den_a_slot * sizeof(float), cudaMemcpyDeviceToHost, stream));
      sl.d2h_ev.record(stream);
      if (has_pending) retire(pending_wi, pending_slot);
      has_pending = true; pending_wi = wi; pending_slot = slot;
    }
    if (has_pending) retire(pending_wi, pending_slot);
    normalize_windowed_output(base, ctx, ev.step, acc_video, acc_audio, w_video, w_audio);
  };

  int eval_idx = ctx.seq_evals;
  for (int step = ctx.seq_steps; step < ctx.steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const auto step_t0 = std::chrono::steady_clock::now();
    const bool sub = has_substep(base.sampler, base.sigmas, step);
    double seam_sum = 0.0, seam_max = 0.0;
    int seam_pairs = 0;

    eval_joint_stage(eval_idx, ctx.evals[std::size_t(eval_idx)], x_video, x_audio, seam_sum, seam_max, seam_pairs);
    if (sub) {
      d1_video = acc_video;
      d1_audio = acc_audio;
      const StepCoeffs sc = substep_coeffs(base.sampler, base.sigmas, step);
      for (std::size_t i = 0; i < ctx.total_v_floats; ++i) x_mid_video[i] = sc.c_x * x_video[i] + sc.w0 * d1_video[i];
      for (std::size_t i = 0; i < ctx.total_a_floats; ++i) x_mid_audio[i] = sc.c_x * x_audio[i] + sc.w0 * d1_audio[i];
      eval_joint_stage(eval_idx + 1, ctx.evals[std::size_t(eval_idx + 1)], x_mid_video, x_mid_audio, seam_sum, seam_max,
                       seam_pairs);
      apply_host_step(base, ctx, step, step_coeffs(base.sampler, base.sigmas, step, base.shift_video),
                      acc_video, acc_audio, &d1_video, &d1_audio, x_video, x_audio);
    } else {
      apply_host_step(base, ctx, step, step_coeffs(base.sampler, base.sigmas, step, base.shift_video),
                      acc_video, acc_audio, nullptr, nullptr, x_video, x_audio);
    }
    eval_idx += sub ? 2 : 1;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
    result.step_ms.push_back(ms);
    const int done_unit = int(windows.size()) * ctx.seq_evals + (eval_idx - ctx.seq_evals) * int(windows.size()) - 1;
    wp.emit_step_x0(done_unit, acc_video.data(), false, base.video_t, base.video_h, base.video_w, ms, stream);
    log("window_step", std::format("phase=joint step={}/{} windows={} ms={:.1f} seam_l1_mean={:.4f} seam_l1_max={:.4f}",
                                   step + 1, ctx.steps, windows.size(), ms, seam_pairs ? seam_sum / seam_pairs : 0.0, seam_max));
  }
  gpu::sync_download(stream);
  stream_guard.dismiss();
}

}

plan::Settings windowed_attention(plan::Settings attention) noexcept {
  attention.reuse_blocks = 0;
  attention.reuse_adaptive = false;
  attention.ref_cache = plan::RefCache::off;
  attention.ref_cache_mask = 0;
  attention.step_cache = plan::StepCache::off;
  return attention;
}

Request make_window_request(const Request& base, const ContextWindow& win) {
  return build_window_request(base, win, true, true);
}

Request make_window_request(const Request& base, std::span<const ContextWindow> windows, int seq_steps) {
  if (windows.empty()) throw std::runtime_error("sampler: make_window_request requires at least one window");
  std::size_t best = 0, max_cond_v = 0, max_cond_a = 0, max_text = 0;
  bool any_pin_v = false, any_pin_a = false;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (windows[i].layout.rows > windows[best].layout.rows) best = i;
    max_cond_v = std::max(max_cond_v, windows[i].cond_video.size());
    max_cond_a = std::max(max_cond_a, windows[i].cond_audio.size());
    max_text = std::max(max_text, windows[i].text.empty() ? base.text.size() : windows[i].text.size());
    any_pin_v = any_pin_v || !windows[i].pin_video.empty();
    any_pin_a = any_pin_a || !windows[i].pin_audio.empty();
  }
  ContextWindow tmpl = windows[best];
  if (tmpl.cond_video.size() < max_cond_v) tmpl.cond_video.resize(max_cond_v, 0.f);
  if (tmpl.cond_audio.size() < max_cond_a) tmpl.cond_audio.resize(max_cond_a, 0.f);
  if (seq_steps <= 0) {
    tmpl.pin_video = {};
    tmpl.pin_audio = {};
  } else {
    if (any_pin_v && tmpl.pin_video.empty() && tmpl.video_len > 1) tmpl.pin_video = {0, 1};
    if (any_pin_a && tmpl.pin_audio.empty() && tmpl.audio_len > 1) tmpl.pin_audio = {0, 1};
  }
  Request out = build_window_request(base, tmpl, seq_steps > 0, true);
  if (out.text.size() < max_text) out.text.resize(max_text, __nv_bfloat16{});
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (i == best || same_layout_plan(windows[i].layout, out.layout)) continue;
    if (std::none_of(out.extra_layouts.begin(), out.extra_layouts.end(),
                     [&](const layout::Layout& l) { return same_layout_plan(l, windows[i].layout); }))
      out.extra_layouts.push_back(windows[i].layout);
  }
  if (base.sigmas.size() >= 2) {
    const int steps = int(base.sigmas.size()) - 1;
    const int k = std::clamp(seq_steps, 0, steps);
    const std::vector<EvalPoint> evals = eval_schedule(base.sampler, base.sigmas);
    auto scan = [&](const ContextWindow& w, bool with_pins, int s_beg, int s_end) {
      const Request cand = build_window_request(base, w, with_pins, false);
      for (const EvalPoint& ev : evals) {
        if (ev.step < s_beg || ev.step >= s_end) continue;
        const Modulation m =
            assign_modulation(cand, ev.sigma, diff_threshold_for_step(cand.sigmas, ev.step, cand.diff_diffusion));
        out.min_timesteps = std::max(out.min_timesteps, int(m.timesteps.size()));
        out.min_ranges = std::max(out.min_ranges, int(m.ranges.size()));
        out.force_row_mod = out.force_row_mod || m.use_row_mod;
        out.force_video_head_t = out.force_video_head_t || !m.video_head_t.empty();
        out.force_audio_head_t = out.force_audio_head_t || !m.audio_head_t.empty();
      }
    };
    for (const ContextWindow& w : windows) {
      if (k > 0) scan(w, true, 0, k);
      if (k < steps) scan(w, false, k, steps);
    }
  }
  return out;
}

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream, int seq_steps) {
  if (windows.empty()) throw std::runtime_error("sampler: render_windowed requires at least one window");
  if (!base.control_latent.empty())
    throw std::runtime_error("sampler: render_windowed does not support --controlnet yet; use --window-frames 0 or lower --frames/--size");
  if (base.cfg_scale > 1.0f)
    throw std::runtime_error("sampler: render_windowed does not support CFG (--cfg > 1.0); use --cfg 1.0 or pass --window-frames 0");
  if (!base.dwd_adapter.empty())
    throw std::runtime_error("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or pass --window-frames 0");
  if (base.stop_after_step > 0)
    throw std::runtime_error("sampler: render_windowed does not support --stop-after-step; pass --window-frames 0");
  if (!base.guidance.is_default())
    throw std::runtime_error(
        "sampler: render_windowed does not support guidance (--guidance / --slg); "
        "pass --window-frames 0 or drop the guidance flags");
  model.buffers.video_locked = detail::is_video_locked(base);
  const int steps = int(base.sigmas.size()) - 1;
  if (steps < 1) throw std::runtime_error("sampler: render_windowed needs at least 2 sigmas");

  const int eval_count = nfe_count(base.sampler, base.sigmas);
  WindowProgress wp(model, int(windows.size()) * eval_count);
  RestoreReblock restore_reblock{model.plan.reblock_cache, std::move(model.plan.reblock_cache), nullptr, {}, stream};
  WindowContext ctx = prepare_window_tables(model, base, windows, attention, restore_reblock, seq_steps, stream);

  const Buffers& b = model.buffers;
  QkvStats qkv_bank;
  qkv_bank.enabled = seq_steps < ctx.steps && b.qkv_chunk > 0 && b.qkv_stats != nullptr &&
                     windows.size() > 1 && (ctx.seq_evals > 0 || (ctx.eval_count - ctx.seq_evals) > 1);
  if (qkv_bank.enabled) {
    qkv_bank.slot_floats = attn::chunked::stats_floats_per_slot(heads);
    qkv_bank.slot_bytes = qkv_bank.slot_floats * sizeof(float);
    qkv_bank.stats.assign(windows.size(), std::vector<float>(std::size_t(block_count) * qkv_bank.slot_floats, 0.f));
    qkv_bank.valid.resize(windows.size());
    for (auto& v : qkv_bank.valid) v.fill(false);
  }

  Result result;
  result.refiner_ms = ctx.refiner_ms;
  std::vector<float> x_video, x_audio;
  if (seq_steps > 0) {
    SeqState seq = run_sequential_phase(model, base, windows, ctx, restore_reblock, qkv_bank, wp, result, stream);
    x_video = std::move(seq.video);
    x_audio = std::move(seq.audio);
  } else {
    x_video = base.video;
    x_audio = base.audio;
  }
  if (seq_steps < ctx.steps) {
    prepare_phase2_state(model, base, windows, ctx, restore_reblock, stream);
    run_joint_phase(model, base, windows, ctx, restore_reblock, qkv_bank, wp, x_video, x_audio, result, stream);
  }

  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  gpu::sync_download(stream);
  result.video = std::move(x_video);
  result.audio = std::move(x_audio);
  return result;
}

}
