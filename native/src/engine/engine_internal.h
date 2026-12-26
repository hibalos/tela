#pragma once

#include "core/check.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"

#include <cuda_runtime.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

struct tela_engine {
  tela::engine::Options options;
  const tela::engine::Family* family = nullptr;
  std::shared_ptr<tela::engine::Pipeline> pipeline;
  tela::gpu::Profile profile{};
  cudaStream_t stream = nullptr;
  std::string gpu_name;
  tela_progress_fn progress_fn = nullptr;
  void* progress_ctx = nullptr;
  std::string error;
  tela::engine::RenderResult last_result;
  tela::engine::RenderMeta last_meta;
  tela_output_spec last_spec{};
  tela::engine::PreviewMode cached_preview = tela::engine::PreviewMode::auto_;
  const tela::engine::Family* upscaler_family = nullptr;
  tela::engine::ModelSpec upscaler_spec{};
  tela::engine::Options upscaler_options;
  std::uint64_t upscaler_ckpt_bytes = 0;
  bool is_ready = false;
  bool needs_reconfigure = false;
  bool standalone_upscaler = false;
  std::atomic<bool> cancelled{false};
  tela::engine::ProgressBandTracker progress_bands;
  mutable std::mutex api_mu;
  mutable std::mutex meta_mu;
  mutable std::mutex status_mu;
  tela::engine::ResidencyStatus cached_status{};

  tela_engine() = default;
  tela_engine(const tela_engine&) = delete;
  tela_engine& operator=(const tela_engine&) = delete;
  ~tela_engine() {
    if (!pipeline && !stream) return;
    if (stream) {
      if (cudaSetDevice(options.device) != cudaSuccess) (void)cudaGetLastError();
      if (pipeline) pipeline->release_vram(stream);
      tela::gpu::drain_teardown(stream);
    }
    pipeline.reset();
    if (stream) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

namespace tela::engine::detail {

std::span<const Family> builtin_families();
bool try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path,
                          cudaStream_t stream, tela_progress_fn fn, void* ctx);

tela_engine* open(const char* const* options, int count, tela_progress_fn fn, void* ctx);
void set(tela_engine& e, const char* const* options, int count);
void render(tela_engine& e, const tela_inputs& in, tela_outputs& out);
void render_stream(tela_engine& e, const tela_inputs& in, const RenderIO& io, tela_outputs& out);
void free_vram(tela_engine& e);
void quantize_checkpoint(const char* const* options, int count, const char* out_path, tela_progress_fn fn, void* ctx);

}
