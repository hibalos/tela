#include "engine/engine_internal.h"

#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string open_error;
thread_local std::string error_copy;

template <class Call>
int guarded(std::string& error, Call&& call) {
  try {
    error.clear();
    call();
    return 0;
  } catch (const std::exception& failure) {
    error = failure.what();
  } catch (...) {
    error = "unknown error";
  }
  return 1;
}

template <class Call>
int guarded_locked(tela_engine& engine, Call&& call) {
  std::lock_guard<std::mutex> api_lk(engine.api_mu);
  {
    std::lock_guard<std::mutex> meta_lk(engine.meta_mu);
    engine.error.clear();
  }
  try {
    call();
    return 0;
  } catch (const std::exception& failure) {
    std::lock_guard<std::mutex> meta_lk(engine.meta_mu);
    engine.error = failure.what();
  } catch (...) {
    std::lock_guard<std::mutex> meta_lk(engine.meta_mu);
    engine.error = "unknown error";
  }
  return 1;
}

}

extern "C" {

uint32_t tela_abi_version(void) { return TELA_ABI_VERSION; }
size_t tela_inputs_bytes(void) { return sizeof(tela_inputs); }
size_t tela_outputs_bytes(void) { return sizeof(tela_outputs); }
size_t tela_picture_bytes(void) { return sizeof(tela_picture); }
size_t tela_video_bytes(void) { return sizeof(tela_video); }
size_t tela_output_spec_bytes(void) { return sizeof(tela_output_spec); }
size_t tela_progress_event_bytes(void) { return sizeof(tela_progress_event); }
size_t tela_audio_ref_bytes(void) { return sizeof(tela_audio_ref); }

tela_engine* tela_open_ex(const char* const* options, int count, tela_progress_fn fn, void* ctx) {
  tela_engine* engine = nullptr;
  return guarded(open_error, [&] { engine = tela::engine::detail::open(options, count, fn, ctx); }) ? nullptr : engine;
}

tela_engine* tela_open(const char* const* options, int count) {
  return tela_open_ex(options, count, nullptr, nullptr);
}

int tela_set(tela_engine* engine, const char* const* options, int count) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("tela_set: no engine"); });
  return guarded_locked(*engine, [&] { tela::engine::detail::set(*engine, options, count); });
}

int tela_render(tela_engine* engine, const tela_inputs* inputs, tela_outputs* outputs) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("tela_render: no engine"); });
  return guarded_locked(*engine, [&] {
    if (!inputs || !outputs) throw std::runtime_error("tela_render: inputs and outputs must not be NULL");
    tela::engine::detail::render(*engine, *inputs, *outputs);
  });
}

void tela_close(tela_engine* engine) { delete engine; }

const char* tela_error(const tela_engine* engine) {
  if (!engine) return open_error.c_str();
  {
    std::lock_guard<std::mutex> meta_lk(engine->meta_mu);
    error_copy = engine->error;
  }
  return error_copy.c_str();
}

void tela_set_progress(tela_engine* engine, tela_progress_fn fn, void* ctx) {
  if (!engine) return;
  std::lock_guard<std::mutex> meta_lk(engine->meta_mu);
  engine->progress_fn = fn;
  engine->progress_ctx = ctx;
}

int tela_preview_mode(const tela_engine* engine) {
  if (!engine) return 0;
  std::lock_guard<std::mutex> meta_lk(engine->meta_mu);
  return static_cast<int>(engine->cached_preview);
}

int tela_free_vram(tela_engine* engine) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("tela_free_vram: no engine"); });
  return guarded_locked(*engine, [&] { tela::engine::detail::free_vram(*engine); });
}

int tela_quantize_checkpoint(const char* const* options, int count, const char* out_path,
                           tela_progress_fn fn, void* ctx) {
  return guarded(open_error, [&] { tela::engine::detail::quantize_checkpoint(options, count, out_path, fn, ctx); });
}

int tela_get_output_spec(const tela_engine* engine, tela_output_spec* spec) {
  if (!engine || !spec) {
    return guarded(open_error, [] { throw std::runtime_error("tela_get_output_spec: engine and spec must not be NULL"); });
  }
  std::lock_guard<std::mutex> meta_lk(engine->meta_mu);
  *spec = engine->last_spec;
  return 0;
}

void tela_cancel(tela_engine* engine) {
  if (engine) engine->cancelled.store(true, std::memory_order_release);
}

int tela_get_audio_latent(const tela_engine* engine, const float** data, size_t* floats, int shape[4], int* ndim) {
  if (!engine || !data) {
    return guarded(open_error, [] { throw std::runtime_error("tela_get_audio_latent: engine and data must not be NULL"); });
  }
  std::lock_guard<std::mutex> api_lk(engine->api_mu);
  const auto& r = engine->last_result;
  if (r.audio_latent.empty() || r.audio_latent_ndim <= 0) {
    *data = nullptr;
    if (floats) *floats = 0;
    if (shape) shape[0] = shape[1] = shape[2] = shape[3] = 0;
    if (ndim) *ndim = 0;
    return 0;
  }
  *data = r.audio_latent.data();
  if (floats) *floats = r.audio_latent.size();
  if (shape) {
    for (int i = 0; i < 4; ++i) shape[i] = r.audio_latent_shape[std::size_t(i)];
  }
  if (ndim) *ndim = r.audio_latent_ndim;
  return 0;
}

int tela_get_preview_frames(const tela_engine* engine, const uint8_t** rgb, int* frame_count,
                            int* width, int* height, float* fps) {
  if (!engine || !rgb) {
    return guarded(open_error, [] { throw std::runtime_error("tela_get_preview_frames: engine and rgb must not be NULL"); });
  }
  std::shared_ptr<tela::engine::Pipeline> pipe;
  {
    std::lock_guard<std::mutex> meta_lk(engine->meta_mu);
    pipe = engine->pipeline;
  }
  const tela::engine::PreviewFramesView view = pipe ? pipe->preview_frames() : tela::engine::PreviewFramesView{};
  *rgb = view.rgb;
  if (frame_count) *frame_count = view.frame_count;
  if (width) *width = view.width;
  if (height) *height = view.height;
  if (fps) *fps = view.fps;
  return 0;
}

int tela_get_progress_pass(const tela_engine* engine, int* pass_index, int* pass_count,
                           double* band_start, double* band_end) {
  if (!engine) {
    return guarded(open_error, [] { throw std::runtime_error("tela_get_progress_pass: engine must not be NULL"); });
  }
  const tela::engine::ProgressBand band = engine->progress_bands.current();
  if (pass_index) *pass_index = band.index;
  if (pass_count) *pass_count = band.count;
  if (band_start) *band_start = band.start;
  if (band_end) *band_end = band.end;
  return 0;
}

}
