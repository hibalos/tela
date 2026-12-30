#pragma once

#include "core/capacity.h"
#include "engine/pipeline_types.h"
#include "gpu/profile.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::engine {

static_assert(std::is_same_v<StreamHandle, cudaStream_t>);

struct Pipeline {
  virtual ~Pipeline() = default;
  virtual ModelSpec spec() const = 0;
  virtual RenderMeta meta() const = 0;
  virtual void configure(const Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                         tela_progress_fn fn, void* ctx) = 0;
  virtual RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) = 0;
  RenderResult render(const tela_inputs& in, const RenderIO& io, cudaStream_t stream, tela_progress_fn fn, void* ctx) {
    return render_stream(in, io, stream, fn, ctx);
  }
  virtual RenderResult render_stream(const tela_inputs& in, const RenderIO& io, cudaStream_t stream,
                                     tela_progress_fn fn, void* ctx) {
    if (io.source || io.sink) {
      throw std::runtime_error(std::string(spec().family ? spec().family : "pipeline") +
                               ": streaming FrameSource/FrameSink is not supported");
    }
    return render(in, stream, fn, ctx);
  }
  virtual void free_vram(cudaStream_t stream) = 0;
  virtual void release_vram(cudaStream_t stream) noexcept = 0;
  virtual void set_cancel_flag(const std::atomic<bool>* flag) noexcept { (void)flag; }
  virtual void set_progress_tracker(ProgressBands* tracker) noexcept { (void)tracker; }
  virtual std::size_t vram_mapped_bytes() const noexcept { return 0; }
  virtual ResidencyStatus residency_status() const noexcept { return {}; }
  virtual PreviewFramesView preview_frames() const noexcept { return {}; }
};

inline std::size_t current_vram_used_bytes(int device = -1) noexcept {
  return cuda::self_used_bytes(device);
}

}  // namespace tela::engine
