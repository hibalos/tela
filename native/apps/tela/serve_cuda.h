#pragma once

#include "core/cuda_raii.h"
#include "core/ring.h"
#include "engine/media.h"
#include "engine/pipeline.h"
#include "preview.h"
#include "serve.h"
#include "serve/http.h"
#include "serve/router.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace tela::cli {

inline constexpr int k_serve_preview_max_edge = 512;

class ServePreviewCapture {
 public:
  explicit ServePreviewCapture(serve::PreviewFn on_preview, int max_edge = k_serve_preview_max_edge,
                               int device = -1);
  ~ServePreviewCapture() noexcept;
  ServePreviewCapture(const ServePreviewCapture&) = delete;
  ServePreviewCapture& operator=(const ServePreviewCapture&) = delete;

  void on_event(const tela_progress_event& ev) noexcept;
  void finish() noexcept;

  std::uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }

 private:
  enum class SlotState : std::uint8_t { free, writing, ready, reading };

  struct FrameMeta {
    bool is_rgb = false;
    bool from_pinned = false;
    int step = 0;
    int steps = 0;
    int channels = 0;
    int src_w = 0;
    int src_h = 0;
    int target_w = 0;
    int target_h = 0;
    std::uint64_t seq = 0;
  };

  struct SlotBuf {
    std::unique_ptr<Pinned> pinned_latent;
    std::size_t pinned_floats = 0;
    std::vector<float> host_latent;
    std::vector<std::uint8_t> rgb_buf;
    gpu::Event dma_done;
    bool dma_pending = false;
    int device = -1;

    ~SlotBuf() noexcept;
  };

  struct Slot {
    SlotState state = SlotState::free;
    std::shared_ptr<SlotBuf> buf;
    FrameMeta meta{};
  };

  void prepare_sample_buffers(const tela_progress_event& ev);
  void handle_frame_event(const tela_progress_event& ev);
  int try_claim_write_slot_locked() noexcept;
  void worker_loop();
  void encode_and_publish(const SlotBuf& buf, const FrameMeta& meta,
                          std::vector<std::uint8_t>& scratch_rgb,
                          std::vector<std::uint8_t>& resized_rgb);

  serve::PreviewFn on_preview_;
  int max_edge_ = k_serve_preview_max_edge;
  int device_ = -1;
  bool prepared_device_ = false;
  std::size_t prepared_latent_floats_ = 0;
  std::size_t prepared_rgb_bytes_ = 0;

  std::mutex mu_;
  std::condition_variable cv_;
  std::array<Slot, 2> slots_;
  std::vector<std::shared_ptr<SlotBuf>> retired_bufs_;
  int latest_slot_ = -1;
  std::uint64_t next_seq_ = 0;
  bool stop_ = false;
  bool finished_ = false;
  std::thread worker_;

  std::atomic<std::uint64_t> dropped_{0};
};

struct ProgressRelay {
  const serve::ProgressFn* on_progress = nullptr;
  const tela_engine* engine = nullptr;
  int last_pct = 0;
  ServePreviewCapture* preview_capture = nullptr;
  serve::CancelState* cancel = nullptr;
  std::uint64_t run_epoch = 0;

  int map_event(const tela_progress_event& ev, const engine::ProgressBand& band) const noexcept;
  void on_event(const tela_progress_event* ev);
  static void callback(void* raw, const tela_progress_event* ev);
};

serve::DecodedRefs<LoadedRefs> load_request_refs(
    const RefBundle& refs, int frames, double clip_target_fps,
    std::span<const engine::ClipScale> guide_scales = {});

class CudaServeRuntime {
 public:
  explicit CudaServeRuntime(const ServeConfig& cfg);
  ~CudaServeRuntime() noexcept;
  CudaServeRuntime(const CudaServeRuntime&) = delete;
  CudaServeRuntime& operator=(const CudaServeRuntime&) = delete;

  const std::string& gpu_name() const noexcept { return gpu_name_; }
  serve::RenderBackend make_backend();
  void load_startup_weights(serve::Server& server, std::chrono::steady_clock::time_point start_tp);
  void close_engine() noexcept;

 private:
  void probe_start_free_startup();
  RenderResult execute_render(const RenderSpec& job, const serve::RenderContext& ctx);
  void cancel_active_engine() noexcept;

  ServeConfig cfg_;
  ServeOptionConfig policy_;
  std::filesystem::path models_dir_;
  std::vector<parse::ModelRoot> model_roots_;
  std::string gpu_name_ = "CUDA GPU";

  mutable std::mutex meta_mu_;
  std::string active_model_ = "tela";
  engine::ModelSpec startup_spec_{};

  std::mutex render_mu_;
  mutable std::mutex cancel_mu_;
  tela_engine* eng_ = nullptr;
  std::vector<std::string> last_options_;
  std::atomic<bool> vram_resident_{false};
};

}  // namespace tela::cli
