#include "serve_cuda.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/scope_guard.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;

double since_ms(std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

serve::VramInfo query_vram_info(int device) noexcept {
  if (const auto info = cuda::try_device_vram_info(device)) {
    return {info->free_bytes >> 20, info->total_bytes >> 20};
  }
  return {};
}

const engine::Family* find_family_by_name(std::string_view name) noexcept {
  if (name.empty()) return nullptr;
  for (const engine::Family& f : engine::families()) {
    if (f.name && std::string_view(f.name) == name) return &f;
  }
  return nullptr;
}

std::size_t estimate_guide_host_bytes(const fs::path& path, int max_clip, double clip_target_fps,
                                      const engine::ClipScale& scale) noexcept {
  try {
    const engine::ClipProbe p = engine::probe_clip(path);
    return engine::clip_read_bounds(p, max_clip, clip_target_fps, scale).peak_rgb_bytes();
  } catch (...) {
    return 0;
  }
}

std::size_t estimate_refs_host_bytes(const RefBundle& refs, int frames, double clip_target_fps,
                                     RefFitCredits& credits,
                                     std::span<const engine::ClipScale> guide_scales) {
  std::size_t total = 0;
  std::error_code ec;
  const int max_clip = frames > 0 ? frames + 32 : 0;
  credits.sheet_pending_bytes.clear();
  credits.sheet_pending_bytes.reserve(refs.sheets.size());
  for (const SheetRef& s : refs.sheets) {
    const auto sz = fs::file_size(s.path, ec);
    const std::size_t est =
        (!ec && sz > 0) ? std::max<std::size_t>(std::size_t(sz) * 4u, std::size_t(4) << 20)
                        : (std::size_t(4) << 20);
    credits.sheet_pending_bytes.push_back(est);
    total = vram::sat_add(total, est);
  }
  credits.guide_pending_bytes.clear();
  credits.guide_pending_bytes.reserve(refs.guides.size());
  for (std::size_t i = 0; i < refs.guides.size(); ++i) {
    const engine::ClipScale scale =
        i < guide_scales.size() ? guide_scales[i] : engine::ClipScale{};
    const std::size_t est =
        estimate_guide_host_bytes(refs.guides[i].path, max_clip, clip_target_fps, scale);
    credits.guide_pending_bytes.push_back(est);
    total = vram::sat_add(total, est);
  }
  for (const fs::path& a : refs.audios) {
    const auto sz = fs::file_size(a, ec);
    if (!ec && sz > 0) total = vram::sat_add(total, std::size_t(sz) * 2u);
  }
  return total;
}

serve::ResidencyInfo to_serve_residency(const engine::ResidencyStatus& rs) noexcept {
  return serve::ResidencyInfo{
      .has_aux_stages = rs.has_aux_stages,
      .preload_requested = rs.preload_requested,
      .aux_resident = rs.aux_resident,
      .aux_tier = rs.aux_tier,
      .host_resident_bytes = rs.host_resident_bytes,
      .spill_bytes = rs.spill_bytes,
      .aux_evictions = rs.aux_evictions,
      .heap_parks = rs.heap_parks,
      .degraded_reason = rs.degraded_reason,
  };
}

}  // namespace

ServePreviewCapture::SlotBuf::~SlotBuf() noexcept {
  if (device >= 0) {
    gpu::NothrowDeviceGuard dg(device);
    if (dma_pending && dma_done) {
      dma_done.sync_nothrow();
      dma_pending = false;
    }
    dma_done.reset();
    pinned_latent.reset();
  }
}

ServePreviewCapture::ServePreviewCapture(serve::PreviewFn on_preview, int max_edge, int device)
    : on_preview_(std::move(on_preview)), max_edge_(std::max(16, max_edge)), device_(device) {
  for (Slot& s : slots_) s.buf = std::make_shared<SlotBuf>();
  worker_ = std::thread([this] { worker_loop(); });
}

ServePreviewCapture::~ServePreviewCapture() noexcept { finish(); }

void ServePreviewCapture::finish() noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (finished_) return;
    finished_ = true;
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  if (device_ >= 0) {
    gpu::NothrowDeviceGuard dg(device_);
    retired_bufs_.clear();
    for (Slot& s : slots_) s.buf.reset();
  } else {
    retired_bufs_.clear();
    for (Slot& s : slots_) s.buf.reset();
  }
}

void ServePreviewCapture::prepare_sample_buffers(const tela_progress_event& ev) {
  const int channels = ev.latent_channels;
  const std::size_t latent_floats =
      (channels == k_latent_rgb_channels && ev.video_h > 0 && ev.video_w > 0)
          ? (std::size_t(channels) * std::size_t(ev.video_h) * std::size_t(ev.video_w))
          : 0;
  const std::size_t rgb_bytes =
      (ev.width > 0 && ev.height > 0) ? (std::size_t(ev.width) * std::size_t(ev.height) * 3) : 0;
  const bool need_device = ev.cuda_stream != nullptr;
  const bool need_latent_grow = latent_floats > prepared_latent_floats_;
  const bool need_rgb_grow = rgb_bytes > prepared_rgb_bytes_;
  const std::size_t target_latent = std::max(prepared_latent_floats_, latent_floats);
  const std::size_t target_rgb = std::max(prepared_rgb_bytes_, rgb_bytes);
  const bool need_mode_switch = (need_device != prepared_device_) && target_latent > 0;
  const bool need_events = need_device && !prepared_device_;
  if (!need_latent_grow && !need_rgb_grow && !need_mode_switch && !need_events) return;

  const bool alloc_device = need_device;
  if (alloc_device && device_ < 0) {
    if (cudaGetDevice(&device_) != cudaSuccess) {
      (void)cudaGetLastError();
      device_ = -1;
    }
  }

  std::array<std::shared_ptr<SlotBuf>, 2> fresh;
  for (auto& b : fresh) {
    b = std::make_shared<SlotBuf>();
    std::optional<gpu::DeviceGuard> dg;
    if (alloc_device && device_ >= 0) {
      dg.emplace(device_);
      b->device = device_;
      b->dma_done = gpu::Event::create();
    }
    if (target_latent > 0) {
      if (alloc_device) {
        auto pinned = std::make_unique<Pinned>(target_latent * sizeof(float));
        b->pinned_latent = std::move(pinned);
        b->pinned_floats = target_latent;
      } else {
        b->host_latent.resize(target_latent);
      }
    }
    if (target_rgb > 0) b->rgb_buf.reserve(target_rgb);
  }

  bool notify = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    for (int i = 0; i < 2; ++i) {
      Slot& s = slots_[std::size_t(i)];
      if (s.buf) {
        retired_bufs_.push_back(std::move(s.buf));
        notify = true;
      }
      s.buf = std::move(fresh[std::size_t(i)]);
      if (s.state == SlotState::ready) {
        s.state = SlotState::free;
        if (latest_slot_ == i) latest_slot_ = -1;
      }
    }
  }
  if (notify) cv_.notify_one();

  prepared_latent_floats_ = target_latent;
  prepared_rgb_bytes_ = target_rgb;
  prepared_device_ = alloc_device && device_ >= 0;
}

int ServePreviewCapture::try_claim_write_slot_locked() noexcept {
  auto dma_is_idle = [](SlotBuf& b) noexcept -> bool {
    if (!b.dma_pending) return true;
    if (!b.dma_done) {
      b.dma_pending = false;
      return true;
    }
    try {
      if (b.device >= 0) {
        gpu::NothrowDeviceGuard dg(b.device);
        if (b.dma_done.query()) {
          b.dma_pending = false;
          return true;
        }
      } else if (b.dma_done.query()) {
        b.dma_pending = false;
        return true;
      }
    } catch (...) {
      return false;
    }
    return false;
  };

  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::free && s.buf && dma_is_idle(*s.buf)) {
      s.state = SlotState::writing;
      return i;
    }
  }
  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::ready && s.buf && dma_is_idle(*s.buf)) {
      s.state = SlotState::writing;
      if (latest_slot_ == i) latest_slot_ = -1;
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return i;
    }
  }
  dropped_.fetch_add(1, std::memory_order_relaxed);
  return -1;
}

void ServePreviewCapture::handle_frame_event(const tela_progress_event& ev) {
  const bool has_rgb = (ev.decoded_rgb != nullptr && ev.decoded_w > 0 && ev.decoded_h > 0);
  const int channels = ev.latent_channels;
  const bool has_latent = (!has_rgb && ev.denoised != nullptr && ev.video_t > 0 && ev.video_h > 0 &&
                           ev.video_w > 0 && channels == k_latent_rgb_channels);
  if (!has_rgb && !has_latent) return;

  if (!ev.is_device && has_latent) {
    const std::size_t need =
        std::size_t(channels) * std::size_t(ev.video_h) * std::size_t(ev.video_w);
    if (need > prepared_latent_floats_ || prepared_device_) prepare_sample_buffers(ev);
  }

  int wi = -1;
  std::uint64_t seq = 0;
  std::shared_ptr<SlotBuf> buf;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    wi = try_claim_write_slot_locked();
    if (wi < 0) return;
    buf = slots_[std::size_t(wi)].buf;
    seq = ++next_seq_;
  }

  bool committed = false;
  const ScopeGuard revert_slot{[&] {
    if (committed) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[std::size_t(wi)].state = SlotState::free;
  }};

  FrameMeta meta{};
  if (has_rgb) {
    const std::size_t bytes = std::size_t(ev.decoded_w) * std::size_t(ev.decoded_h) * 3;
    if (buf->rgb_buf.capacity() < bytes) buf->rgb_buf.reserve(bytes);
    buf->rgb_buf.resize(bytes);
    std::memcpy(buf->rgb_buf.data(), ev.decoded_rgb, bytes);
    const auto [tw, th] = fit_preview_pixels(ev.decoded_w, ev.decoded_h, max_edge_);
    buf->dma_pending = false;
    meta = FrameMeta{true, false, ev.step, ev.steps, 0, ev.decoded_w, ev.decoded_h, tw, th, seq};
  } else {
    const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w);
    const std::size_t frame_floats = std::size_t(channels) * hw;
    const int mid_t = ev.video_t / 2;
    bool from_pinned = false;
    if (ev.is_device) {
      if (!buf->pinned_latent || buf->pinned_floats < frame_floats || !buf->dma_done ||
          !ev.cuda_stream) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      std::optional<gpu::DeviceGuard> dg;
      if (buf->device >= 0) dg.emplace(buf->device);
      const std::size_t hw_bytes = hw * sizeof(float);
      auto* dst = reinterpret_cast<float*>(buf->pinned_latent->data());
      auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
      CUDA_CHECK(cudaMemcpy2DAsync(dst, hw_bytes, ev.denoised + std::size_t(mid_t) * hw,
                                   std::size_t(ev.video_t) * hw_bytes, hw_bytes,
                                   std::size_t(channels), cudaMemcpyDeviceToHost, stream));
      buf->dma_done.record(stream);
      buf->dma_pending = true;
      from_pinned = true;
    } else {
      if (buf->host_latent.size() < frame_floats) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const std::size_t stride = std::size_t(ev.video_t) * hw;
      for (int c = 0; c < channels; ++c) {
        std::memcpy(buf->host_latent.data() + std::size_t(c) * hw,
                    ev.denoised + std::size_t(c) * stride + std::size_t(mid_t) * hw,
                    hw * sizeof(float));
      }
      buf->dma_pending = false;
    }
    const int ref_w = ev.width > 0 ? ev.width : ev.video_w;
    const int ref_h = ev.height > 0 ? ev.height : ev.video_h;
    const auto [tw, th] = fit_preview_pixels(ref_w, ref_h, max_edge_);
    meta = FrameMeta{false,      from_pinned, ev.step, ev.steps, channels,
                     ev.video_w, ev.video_h,  tw,      th,       seq};
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stop_) {
      slots_[std::size_t(wi)].meta = meta;
      slots_[std::size_t(wi)].state = SlotState::ready;
      latest_slot_ = wi;
      committed = true;
    }
  }
  if (committed) cv_.notify_one();
}

void ServePreviewCapture::on_event(const tela_progress_event& ev) noexcept {
  if (!on_preview_) return;
  try {
    switch (ev.stage) {
      case TELA_STAGE_SAMPLE_START: prepare_sample_buffers(ev); break;
      case TELA_STAGE_STEP_X0:
      case TELA_STAGE_DECODE_DONE: handle_frame_event(ev); break;
      default: break;
    }
  } catch (...) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
  }
}

void ServePreviewCapture::encode_and_publish(const SlotBuf& buf, const FrameMeta& m,
                                             std::vector<std::uint8_t>& scratch_rgb,
                                             std::vector<std::uint8_t>& resized_rgb) {
  if (m.target_w <= 0 || m.target_h <= 0) return;
  const std::uint8_t* src_rgb = nullptr;
  const int enc_w = m.target_w;
  const int enc_h = m.target_h;

  if (m.is_rgb) {
    if (m.src_w == m.target_w && m.src_h == m.target_h) {
      src_rgb = buf.rgb_buf.data();
    } else {
      resized_rgb.resize(std::size_t(m.target_w) * std::size_t(m.target_h) * 3);
      downsample_rgb_box(buf.rgb_buf.data(), m.src_w, m.src_h, resized_rgb.data(), m.target_w,
                         m.target_h);
      src_rgb = resized_rgb.data();
    }
  } else {
    const float* z0 = (m.from_pinned && buf.pinned_latent)
                          ? reinterpret_cast<const float*>(buf.pinned_latent->data())
                          : buf.host_latent.data();
    scratch_rgb.resize(std::size_t(m.src_w) * std::size_t(m.src_h) * 3);
    if (!project_latent_rgb(z0, m.channels, m.src_h, m.src_w, scratch_rgb.data())) return;
    if (m.src_w == m.target_w && m.src_h == m.target_h) {
      src_rgb = scratch_rgb.data();
    } else {
      resized_rgb.resize(std::size_t(m.target_w) * std::size_t(m.target_h) * 3);
      resize_rgb(scratch_rgb.data(), m.src_w, m.src_h, resized_rgb.data(), m.target_w, m.target_h);
      src_rgb = resized_rgb.data();
    }
  }

  const std::vector<std::uint8_t> png_vec = engine::encode_png(src_rgb, enc_w, enc_h);
  auto png =
      std::make_shared<std::string>(reinterpret_cast<const char*>(png_vec.data()), png_vec.size());
  on_preview_(serve::PreviewFrame{std::move(png), m.step, m.steps, enc_w, enc_h, m.seq});
}

void ServePreviewCapture::worker_loop() {
  std::vector<std::uint8_t> scratch_rgb;
  std::vector<std::uint8_t> resized_rgb;
  while (true) {
    int ri = -1;
    std::shared_ptr<SlotBuf> local_buf;
    FrameMeta local_meta{};
    std::vector<std::shared_ptr<SlotBuf>> local_retired;
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto has_pending = [&] {
        return latest_slot_ >= 0 && slots_[std::size_t(latest_slot_)].state == SlotState::ready;
      };
      cv_.wait(lk, [&] { return stop_ || has_pending() || !retired_bufs_.empty(); });
      if (!retired_bufs_.empty()) local_retired.swap(retired_bufs_);
      if (has_pending()) {
        ri = latest_slot_;
        latest_slot_ = -1;
        Slot& s = slots_[std::size_t(ri)];
        s.state = SlotState::reading;
        local_buf = s.buf;
        local_meta = s.meta;
      } else if (stop_) {
        lk.unlock();
        local_retired.clear();
        return;
      }
    }
    if (ri >= 0 && local_buf) {
      if (local_buf->dma_pending) {
        if (local_buf->device >= 0) {
          gpu::NothrowDeviceGuard dg(local_buf->device);
          if (local_buf->dma_done) local_buf->dma_done.sync_nothrow();
        } else if (local_buf->dma_done) {
          local_buf->dma_done.sync_nothrow();
        }
        local_buf->dma_pending = false;
      }
      try {
        encode_and_publish(*local_buf, local_meta, scratch_rgb, resized_rgb);
      } catch (...) {
      }
      local_buf.reset();
      {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[std::size_t(ri)].state = SlotState::free;
      }
    }
    local_retired.clear();
  }
}

int ProgressRelay::map_event(const tela_progress_event& ev,
                             const engine::ProgressBand& band) const noexcept {
  const double lo_norm = std::clamp(band.start, 0.0, 1.0);
  const double hi_norm = std::clamp(band.end, lo_norm, 1.0);
  const double sample_lo = 18.0 + lo_norm * 67.0;
  const double sample_hi = 18.0 + hi_norm * 67.0;
  const bool intermediate = (band.count > 1 && band.index + 1 < band.count);
  switch (ev.stage) {
    case TELA_STAGE_ENCODE_START: return 5;
    case TELA_STAGE_ENCODE_DONE: return 15;
    case TELA_STAGE_SAMPLE_START: return static_cast<int>(std::lround(sample_lo));
    case TELA_STAGE_BLOCK:
      if (ev.steps > 0 && ev.blocks > 0) {
        const double frac = std::clamp(
            (double(ev.step) + double(ev.block) / double(ev.blocks)) / double(ev.steps), 0.0, 1.0);
        return static_cast<int>(std::lround(sample_lo + frac * (sample_hi - sample_lo)));
      }
      return last_pct;
    case TELA_STAGE_STEP_X0:
      if (ev.steps > 0) {
        const double frac = std::clamp(double(ev.step + 1) / double(ev.steps), 0.0, 1.0);
        return static_cast<int>(std::lround(sample_lo + frac * (sample_hi - sample_lo)));
      }
      return last_pct;
    case TELA_STAGE_DECODE_START:
      return intermediate ? static_cast<int>(std::lround(sample_hi)) : 86;
    case TELA_STAGE_DECODE_DONE:
      return intermediate ? static_cast<int>(std::lround(sample_hi)) : 95;
    case TELA_STAGE_DONE: return intermediate ? static_cast<int>(std::lround(sample_hi)) : 99;
    default: return last_pct;
  }
}

void ProgressRelay::on_event(const tela_progress_event* ev) {
  if (!ev) return;
  if (cancel != nullptr && cancel->check_cancelled(run_epoch)) return;
  if (preview_capture != nullptr) {
    try {
      preview_capture->on_event(*ev);
    } catch (...) {
    }
  }
  if (!on_progress || !*on_progress) return;
  engine::ProgressBand band{};
  if (engine != nullptr) {
    (void)tela_get_progress_pass(engine, &band.index, &band.count, &band.start, &band.end);
  }
  const int pct = map_event(*ev, band);
  if (pct > last_pct) {
    last_pct = pct;
    (*on_progress)(pct);
  }
}

void ProgressRelay::callback(void* raw, const tela_progress_event* ev) {
  if (auto* ctx = static_cast<ProgressRelay*>(raw)) ctx->on_event(ev);
}

serve::DecodedRefs<LoadedRefs> load_request_refs(
    const RefBundle& refs, int frames, double clip_target_fps,
    std::span<const engine::ClipScale> guide_scales) {
  const fetch::ScopedOffline no_remote_fetch;
  RefFitCredits credits;
  credits.skip_ledger_refresh = true;
  const std::size_t est_ref_bytes =
      estimate_refs_host_bytes(refs, frames, clip_target_fps, credits, guide_scales);
  serve::DecodedRefs<LoadedRefs> media;
  try {
    media.reserve_and_back(est_ref_bytes, [&] {
      return load_render_refs(refs, frames, clip_target_fps,
                              est_ref_bytes > 0 ? &credits : nullptr, guide_scales);
    });
  } catch (const admission::Exhausted& ex) {
    throw BadRequest(std::string("host RAM budget exceeded while loading request refs: ") +
                         ex.what(),
                     "refs");
  }
  return media;
}

CudaServeRuntime::CudaServeRuntime(const ServeConfig& cfg) : cfg_(cfg) {
  partition_startup_options(cfg_.engine_options, policy_);
  if (!has_option_key(policy_.global_options, "preview")) {
    policy_.global_options.emplace_back("preview=off");
  }
  const std::string explicit_models = find_option_value(policy_.global_options, "models");
  models_dir_ = parse::resolve_models_dir(explicit_models);
  model_roots_ = parse::model_search_roots(explicit_models);

  cudaDeviceProp props{};
  if (os::has_cuda_driver()) {
    if (cudaGetDeviceProperties(&props, cfg_.device) == cudaSuccess) {
      gpu_name_ = parse::clean_gpu_name(props.name);
    } else {
      (void)cudaGetLastError();
    }
  }
  if (cfg_.start_free) probe_start_free_startup();
}

CudaServeRuntime::~CudaServeRuntime() noexcept { close_engine(); }

void CudaServeRuntime::probe_start_free_startup() {
  const fetch::ScopedOffline no_fetch;
  std::vector<std::string_view> views;
  views.reserve(cfg_.engine_options.size());
  for (const std::string& o : cfg_.engine_options) views.emplace_back(o);
  try {
    const engine::Options parsed = engine::parse_with_auto_preset(views);
    fs::path ckpt = parsed.checkpoint;
    bool standalone_up = false;
    if (!ckpt.empty()) {
      ckpt = parse::resolve_model(ckpt, "diffusion_models", model_roots_, "checkpoint", true, false);
    } else if (parsed.upscaler) {
      standalone_up = true;
      ckpt = engine::resolve_upscaler_path(parsed.upscaler->checkpoint, model_roots_, false);
    } else {
      for (const engine::Family& f : engine::families()) {
        if (f.find_default_ckpt) {
          if (const fs::path cand = f.find_default_ckpt(model_roots_, false); !cand.empty()) {
            ckpt = cand;
            break;
          }
        }
      }
    }
    if (!ckpt.empty()) {
      policy_.startup_checkpoint = parse::utf8_from_path(ckpt);
      active_model_ = parse::utf8_from_path(ckpt.filename());
      if (const auto probed = probe_cached(ckpt)) {
        startup_spec_ = probed->spec;
        policy_.startup_family =
            probed->spec.family ? std::string(probed->spec.family)
                                : (probed->family ? std::string(probed->family->name) : std::string{});
        policy_.startup_is_upscaler = standalone_up || probed->spec.is_upscaler;
      }
    }
  } catch (const std::exception& e) {
    warn("serve", std::format("start-free startup probe skipped: {}", e.what()));
  } catch (...) {
    warn("serve", "start-free startup probe skipped");
  }
}

void CudaServeRuntime::cancel_active_engine() noexcept {
  std::lock_guard lk(cancel_mu_);
  if (eng_ != nullptr) tela_cancel(eng_);
}

void CudaServeRuntime::close_engine() noexcept {
  std::lock_guard rlk(render_mu_);
  tela_engine* closing = nullptr;
  {
    std::lock_guard clk(cancel_mu_);
    closing = std::exchange(eng_, nullptr);
  }
  vram_resident_.store(false, std::memory_order_release);
  if (closing != nullptr) tela_close(closing);
}

void CudaServeRuntime::load_startup_weights(serve::Server& server,
                                            std::chrono::steady_clock::time_point start_tp) {
  std::vector<std::string> open_options{"preload-codecs=on"};
  open_options.insert(open_options.end(), cfg_.engine_options.begin(), cfg_.engine_options.end());
  if (!has_option_key(cfg_.engine_options, "preview")) open_options.emplace_back("preview=off");
  std::vector<const char*> ptrs;
  ptrs.reserve(open_options.size());
  for (const std::string& o : open_options) ptrs.push_back(o.c_str());

  tela_engine* eng = tela_open(ptrs.data(), int(ptrs.size()));
  if (!eng) throw std::runtime_error(tela_error(nullptr));

  tela_output_spec init_spec{};
  tela_get_output_spec(eng, &init_spec);
  std::string startup_ckpt;
  std::string startup_family;
  {
    std::lock_guard rlk(render_mu_);
    {
      std::lock_guard clk(cancel_mu_);
      eng_ = eng;
    }
    vram_resident_.store(true, std::memory_order_release);
    policy_.startup_family = init_spec.family ? init_spec.family : "";
    policy_.startup_checkpoint = parse::utf8_from_path(engine::resolved_checkpoint(eng));
    startup_ckpt = policy_.startup_checkpoint;
    startup_family = policy_.startup_family;
    last_options_ = build_effective_options(policy_, startup_ckpt, startup_family, {});
  }

  const std::string loaded_name =
      !startup_ckpt.empty()
          ? parse::utf8_from_path(parse::path_from_utf8(startup_ckpt).filename())
          : engine::render_meta(eng).model;
  engine::ModelSpec sp{};
  if (!startup_ckpt.empty()) {
    if (auto p = probe_cached(parse::path_from_utf8(startup_ckpt))) sp = p->spec;
  } else {
    sp = {init_spec.family ? init_spec.family : "",
          0,
          16,
          init_spec.latent_c,
          init_spec.fps,
          init_spec.fps > 0.f,
          false};
  }
  {
    std::lock_guard rlk(render_mu_);
    policy_.startup_is_upscaler = sp.is_upscaler;
    last_options_ = build_effective_options(policy_, startup_ckpt, startup_family, {});
  }
  {
    std::lock_guard lk(meta_mu_);
    active_model_ = loaded_name;
    startup_spec_ = sp;
  }
  if (!loaded_name.empty()) server.set_default_model(loaded_name);
  server.set_ready(true);

  const std::string preset = engine::resolved_preset_label(eng);
  if (preset.empty()) {
    log("serve", std::format("ready model={} ready_s={:.2f}", loaded_name,
                             since_ms(start_tp) / 1000.0));
  } else {
    log("serve", std::format("ready model={} preset={} ready_s={:.2f}", loaded_name, preset,
                             since_ms(start_tp) / 1000.0));
  }
}

RenderResult CudaServeRuntime::execute_render(const RenderSpec& job,
                                              const serve::RenderContext& ctx) {
  const fetch::ScopedOffline no_remote_fetch;
  const auto t0 = std::chrono::steady_clock::now();
  if (output_needs_ffmpeg(parse::path_from_utf8(job.out))) {
    engine::require_media_tool("ffmpeg", "the served output " + job.out);
  }
  const RefBundle refs = parse_refs(job.refs);
  check_audio_ref_mode(refs.audios.size(), job.options);

  const fs::path out_path = parse::path_from_utf8(job.out);
  const bool is_image_out = is_image_output_ext(out_path);
  const std::string req_model =
      !job.model.empty() ? job.model : find_option_value(job.options, "checkpoint");
  const std::string job_up = find_option_value(job.options, "upscaler");
  const std::string job_up_low = ascii_lower(job_up);
  const bool has_job_upscaler = !job_up.empty() && job_up_low != "off" && job_up_low != "none";
  const bool standalone_http_upscale =
      req_model.empty() &&
      (policy_.startup_is_upscaler ||
       (has_job_upscaler && job.prompt.empty() && !has_prompt_source(job.options)));

  std::string resolved_ckpt = standalone_http_upscale ? std::string{} : policy_.startup_checkpoint;
  std::string target_family = standalone_http_upscale ? std::string{} : policy_.startup_family;
  std::optional<engine::ModelSpec> pre_spec;
  const engine::Family* pre_family = nullptr;
  if (!req_model.empty() && ascii_lower(req_model) != "default" &&
      ascii_lower(req_model) != "tela") {
    const fs::path ckpt_path =
        parse::resolve_model(req_model, "diffusion_models", model_roots_, "checkpoint", true, false);
    resolved_ckpt = parse::utf8_from_path(ckpt_path);
    if (auto p = probe_cached(ckpt_path); p && p->family) {
      target_family = p->spec.family ? std::string(p->spec.family) : std::string(p->family->name);
      pre_spec = p->spec;
      pre_family = p->family;
    }
  } else if (standalone_http_upscale && has_job_upscaler) {
    try {
      const engine::UpscalerSpec us = engine::parse_upscaler_spec("upscaler", job_up);
      const fs::path up_ckpt = engine::resolve_upscaler_path(us.checkpoint, model_roots_, false);
      if (auto p = probe_cached(up_ckpt)) {
        pre_spec = p->spec;
        pre_family = p->family;
      }
    } catch (...) {
    }
  } else if (!policy_.startup_checkpoint.empty()) {
    if (auto p = probe_cached(parse::path_from_utf8(policy_.startup_checkpoint))) {
      pre_spec = p->spec;
      pre_family = p->family;
    }
  }
  if (!pre_family) pre_family = find_family_by_name(target_family);

  std::vector<std::string> eff =
      build_effective_options(policy_, resolved_ckpt, target_family, job.options);
  if (!job.preview.empty()) eff.push_back("preview=" + job.preview);
  else if (is_image_out && ctx.on_preview) eff.push_back("preview=on");
  if (refs.has_prompt_refs()) eff.push_back("prompt-refs=" + prompt_refs_value(refs));

  const std::optional<engine::Options> parsed_eff =
      parse_guide_scale_options(refs, pre_family, eff);

  const bool has_single_video_guide =
      refs.guides.size() == 1 && refs.sheets.empty() && refs.audios.empty();
  const bool pre_stream_source =
      pre_spec && pre_spec->supports_streaming_source && !is_image_out && has_single_video_guide;
  RefBundle eager_refs = refs;
  if (pre_stream_source) eager_refs.guides.clear();
  const double ref_fps = standalone_http_upscale ? 0.0 : 24.0;
  const std::vector<engine::ClipScale> guide_scales = resolve_guide_scales(
      eager_refs, pre_family, parsed_eff ? &*parsed_eff : nullptr, job.width, job.height);
  serve::DecodedRefs<LoadedRefs> media =
      load_request_refs(eager_refs, job.frames, ref_fps, guide_scales);

  const std::string eff_preview_val = find_option_value(eff, "preview");
  const bool preview_enabled =
      static_cast<bool>(ctx.on_preview) && !eff_preview_val.empty() &&
      engine::parse_preview_spec("preview", eff_preview_val).hud != engine::PreviewMode::off;
  engine::VideoEncodeOptions encode = cfg_.video_encode;
  if (job.video_flags.has_crf) encode.crf = job.video_encode.crf;
  if (!job.video_encode.pix_fmt.empty()) encode.pix_fmt = job.video_encode.pix_fmt;
  if (job.video_flags.has_codec) encode.codec = job.video_encode.codec;
  if (job.video_flags.has_preset) encode.preset = job.video_encode.preset;
  try {
    engine::validate_video_encode(encode);
  } catch (const std::exception& e) {
    throw BadRequest(e.what(), "video_preset");
  }

  OwnedOutput owned;
  double fps = double(k_default_video_fps);
  bool streamed_output = false;
  {
    std::lock_guard rlk(render_mu_);
    if (ctx.check_cancelled()) throw std::runtime_error("cancelled");

    if (eng_ == nullptr) {
      std::vector<std::string> open_opts{"preload-codecs=on"};
      open_opts.insert(open_opts.end(), eff.begin(), eff.end());
      std::vector<const char*> ptrs;
      ptrs.reserve(open_opts.size());
      for (const std::string& o : open_opts) ptrs.push_back(o.c_str());
      tela_engine* eng = tela_open(ptrs.data(), int(ptrs.size()));
      if (!eng) throw std::runtime_error(tela_error(nullptr));
      {
        std::lock_guard clk(cancel_mu_);
        eng_ = eng;
      }
      vram_resident_.store(true, std::memory_order_release);
      last_options_ = eff;
    } else if (eff != last_options_) {
      std::vector<std::string> reset_opts{"reset=on"};
      reset_opts.insert(reset_opts.end(), eff.begin(), eff.end());
      std::vector<const char*> ptrs;
      ptrs.reserve(reset_opts.size());
      for (const std::string& o : reset_opts) ptrs.push_back(o.c_str());
      if (tela_set(eng_, ptrs.data(), int(ptrs.size()))) {
        last_options_.clear();
        throw std::runtime_error(tela_error(eng_));
      }
      last_options_ = eff;
    }

    const engine::ModelSpec live_spec = engine::active_model_spec(eng_);
    const std::optional<engine::ModelSpec> live_up_spec = engine::active_upscaler_spec(eng_);
    const bool can_stream_source =
        live_spec.supports_streaming_source && !is_image_out && has_single_video_guide;
    const bool can_stream_sink =
        (live_up_spec ? live_up_spec->supports_streaming_sink : live_spec.supports_streaming_sink) &&
        !is_image_out && dub_source_video(eff).empty();

    const std::atomic<bool>* cancel = engine::cancel_flag(eng_);
    std::unique_ptr<engine::VideoReader> stream_reader;
    if (can_stream_source) {
      stream_reader = std::make_unique<engine::VideoReader>(refs.guides[0].path, cancel);
    } else if (pre_stream_source && !refs.guides.empty()) {
      const engine::ClipScale fallback_scale =
          parsed_eff
              ? engine::guide_decode_scale(pre_family, *parsed_eff, refs.guides[0].mp, job.width,
                                           job.height)
              : engine::ClipScale{};
      const int max_clip = job.frames > 0 ? job.frames + 32 : 0;
      const double guide_fps = standalone_http_upscale ? 0.0 : 24.0;
      const std::size_t guide_est =
          estimate_guide_host_bytes(refs.guides[0].path, max_clip, guide_fps, fallback_scale);
      const gpu::HostFitCredit credit{guide_est, true};
      try {
        media.absorb_decode(guide_est, [&](std::optional<LoadedRefs>& dst) {
          if (!dst.has_value()) dst.emplace();
          dst->clips.push_back(
              engine::read_clip(refs.guides[0].path, max_clip, guide_fps, credit, fallback_scale));
          dst->guide_views = make_guide_views(dst->clips, refs.guides);
        });
      } catch (const admission::Exhausted& ex) {
        throw BadRequest(std::string("host RAM budget exceeded while loading request refs: ") +
                             ex.what(),
                         "refs");
      }
    }

    std::unique_ptr<engine::VideoWriter> stream_writer;
    if (can_stream_sink) {
      engine::VideoWriterOptions wopts;
      wopts.encode = encode;
      wopts.cancel = cancel;
      if (!job.last_frame_out.empty()) {
        wopts.save_last_frame_png = parse::path_from_utf8(job.last_frame_out);
      }
      if (stream_reader && stream_reader->probe().has_audio) {
        wopts.default_audio = {engine::AudioSourceKind::copy_from_file, refs.guides[0].path,
                               stream_reader->probe().audio_codec, {}};
      }
      stream_writer = std::make_unique<engine::VideoWriter>(out_path, std::move(wopts));
    }

    LoadedRefs& loaded = media.value();
    const tela_inputs inputs =
        build_inputs(loaded.guide_views, loaded.sheet_views, loaded.audio_views, job.prompt,
                     job.width, job.height, job.frames, job.seed ? job.seed : random_seed(),
                     job.prompt_neg, job.cfg);
    std::unique_ptr<ServePreviewCapture> preview_capture;
    if (preview_enabled) {
      preview_capture =
          std::make_unique<ServePreviewCapture>(ctx.on_preview, k_serve_preview_max_edge, cfg_.device);
    }
    ProgressRelay rctx{ctx.on_progress ? &ctx.on_progress : nullptr, eng_, 0, preview_capture.get(),
                       ctx.cancel, ctx.run_epoch};
    if (ctx.on_progress || preview_capture || ctx.cancel != nullptr) {
      tela_set_progress(eng_, &ProgressRelay::callback, &rctx);
    }
    const ScopeGuard detach{[&] {
      tela_set_progress(eng_, nullptr, nullptr);
      if (preview_capture) preview_capture->finish();
    }};

    vram_resident_.store(true, std::memory_order_release);
    tela_outputs out{};
    if (stream_reader || stream_writer) {
      streamed_output =
          engine::render_stream(eng_, inputs, {stream_reader.get(), stream_writer.get()}, out);
      if (stream_reader) stream_reader->close();
      if (stream_writer && streamed_output) stream_writer->finish();
    } else {
      if (tela_render(eng_, &inputs, &out)) throw std::runtime_error(tela_error(eng_));
    }
    tela_output_spec ospec{};
    tela_get_output_spec(eng_, &ospec);
    if (ospec.fps > 0.f) fps = double(ospec.fps);
    if (streamed_output) {
      owned.meta = out;
    } else {
      owned = copy_output(out);
    }
  }

  const auto io0 = std::chrono::steady_clock::now();
  if (!streamed_output) {
    write_output_media(owned.view(), out_path, encode, fps, {}, dub_source_video(eff),
                       job.output_compression);
    if (!job.last_frame_out.empty() && !owned.frames.empty() && owned.meta.frame_count > 0 &&
        owned.meta.width > 0 && owned.meta.height > 0) {
      tela_outputs last_view = owned.view();
      const std::size_t fbytes = std::size_t(owned.meta.width) * std::size_t(owned.meta.height) * 3;
      last_view.frames = owned.frames.data() + std::size_t(owned.meta.frame_count - 1) * fbytes;
      last_view.frame_count = 1;
      engine::write_image(last_view, parse::path_from_utf8(job.last_frame_out));
    }
  }
  const tela_outputs& out = owned.meta;
  return RenderResult{job.out,
                      since_ms(t0),
                      out.sample_ms,
                      out.encode_ms,
                      out.pack_ms,
                      out.restore_ms,
                      out.sample_ms,
                      out.decode_ms,
                      streamed_output ? 0.0 : since_ms(io0),
                      out.is_cache_hit != 0,
                      out.frame_count,
                      out.width,
                      out.height,
                      out.audio_samples,
                      out.audio_rate};
}

serve::RenderBackend CudaServeRuntime::make_backend() {
  serve::RenderBackend backend;
  backend.gpu_name = gpu_name_;
  {
    std::lock_guard lk(meta_mu_);
    backend.default_model = active_model_;
  }
  backend.models_dir = models_dir_;
  backend.model_roots = model_roots_;
  backend.log_format = cfg_.log_format;
  backend.preload_codecs = serves_preloaded_codecs(policy_.global_options);
  backend.strict_fastpath = serves_strict_fastpath(policy_.global_options);

  backend.resolve_spec = [this](std::string_view model) -> std::optional<engine::ModelSpec> {
    std::string def_m;
    engine::ModelSpec def_s{};
    {
      std::lock_guard lk(meta_mu_);
      def_m = active_model_;
      def_s = startup_spec_;
    }
    const std::string low = ascii_lower(model);
    if (model.empty() || low == "default" || low == "tela" || model == def_m) {
      return def_s;
    }
    return probe_model_in_roots(model, model_roots_);
  };

  backend.vram_info = [this] { return query_vram_info(cfg_.device); };
  const bool want_preload = backend.preload_codecs;
  backend.residency = [this, want_preload]() -> serve::ResidencyInfo {
    std::lock_guard clk(cancel_mu_);
    if (eng_ != nullptr) return to_serve_residency(engine::residency_status(eng_));
    serve::ResidencyInfo empty{};
    empty.preload_requested = want_preload;
    return empty;
  };
  backend.free_vram = [this]() -> serve::VramInfo {
    std::lock_guard rlk(render_mu_);
    if (eng_ == nullptr) {
      vram_resident_.store(false, std::memory_order_release);
      return query_vram_info(cfg_.device);
    }
    if (tela_free_vram(eng_)) throw std::runtime_error(tela_error(eng_));
    vram_resident_.store(false, std::memory_order_release);
    return query_vram_info(cfg_.device);
  };
  backend.cancel_hook = [this] { cancel_active_engine(); };
  backend.render = [this](const RenderSpec& job, const serve::RenderContext& ctx) {
    return execute_render(job, ctx);
  };
  return backend;
}

}  // namespace tela::cli
