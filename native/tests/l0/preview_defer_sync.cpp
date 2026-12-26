#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "engine/pipeline.h"
#include "preview.h"
#include "common/gpu_support.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

using namespace tela;
using check::require;

void test_preview_defer_sync_gpu_race() {
  constexpr int k_steps = 10;
  constexpr int H = 16, W = 16, T = 4;
  const std::size_t elems = std::size_t(24) * T * H * W;

  gpu::Stream stream = gpu::Stream::create(true);
  Arena dev_buf;
  dev_buf.resize(elems * sizeof(float));
  auto* d_z = reinterpret_cast<float*>(dev_buf.at(0));

  std::vector<std::vector<float>> h_steps(k_steps);
  for (int s = 0; s < k_steps; ++s) h_steps[std::size_t(s)].assign(elems, float(s - 4) * 0.3f);

  cli::PreviewHud hud("defer_sync_gpu.mp4");
  tela_progress_event start{};
  start.stage = TELA_STAGE_SAMPLE_START;
  start.steps = k_steps;
  start.video_t = T;
  start.video_h = H;
  start.video_w = W;
  start.latent_channels = 24;
  cli::PreviewHud::callback(&hud, &start);

  for (int s = 0; s < k_steps; ++s) {
    CUDA_CHECK(cudaMemcpyAsync(d_z, h_steps[std::size_t(s)].data(), elems * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = s;
    ev.steps = k_steps;
    ev.video_t = T;
    ev.video_h = H;
    ev.video_w = W;
    ev.denoised = d_z;
    ev.is_device = 1;
    ev.cuda_stream = stream.get();
    ev.latent_channels = 24;
    ev.stage_ms = 0.0;
    ev.dit_ms = double(s + 1) * 12.0;
    cli::PreviewHud::callback(&hud, &ev);
  }
  hud.finish();
  const cli::HudSnapshot snap = hud.snapshot();
  require(snap.step == k_steps - 1 && snap.steps == k_steps,
          "preview_defer_sync_gpu_race: 10-step defer_sync final step mismatch");
  require(snap.last_step_ms > 0.0, "preview_defer_sync_gpu_race: defer_sync must populate wall-clock last_step_ms");
  std::printf("preview_defer_sync_gpu_race  10-step defer_sync  last_step_ms=%.3f  ok\n", snap.last_step_ms);
}

void test_preview_null_stream_block_no_uaf() {
  gpu::Stream compute = gpu::Stream::create(true);
  constexpr int k_iters = 16;
  for (int iter = 0; iter < k_iters; ++iter) {
    auto hud = std::make_unique<cli::PreviewHud>("seedvr2_null_stream.mp4");
    tela_progress_event start{};
    start.stage = TELA_STAGE_SAMPLE_START;
    start.steps = 1;
    start.blocks = 32;
    cli::PreviewHud::callback(hud.get(), &start);

    for (int blk = 1; blk <= 32; ++blk) {
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_BLOCK;
      ev.step = 0;
      ev.steps = 1;
      ev.block = blk;
      ev.blocks = 32;
      ev.cuda_stream = nullptr;
      cli::PreviewHud::callback(hud.get(), &ev);
    }
    const cli::HudSnapshot snap = hud->snapshot();
    require(snap.block == 32 && snap.blocks == 32,
            "null-stream TELA_STAGE_BLOCK must update synchronously without deferring onto legacy stream 0");
    hud.reset();
  }
  CUDA_CHECK(cudaStreamSynchronize(nullptr));

  void* captured_stream = nullptr;
  auto probe_cb = [](void* raw, const tela_progress_event* ev) {
    *static_cast<void**>(raw) = ev ? ev->cuda_stream : nullptr;
  };
  engine::ProgressMeta pm{};
  engine::emit_progress(+probe_cb, &captured_stream, TELA_STAGE_BLOCK, 0, 1, 1, 32, 64, 64, 1, pm, compute.get());
  require(captured_stream == compute.get(), "emit_progress must forward explicit cuda_stream");
  std::printf("preview_null_stream_block_no_uaf  iters=%d  ok\n", k_iters);
}

}

int main() {
  return test_gpu::run("preview_defer_sync", [] {
    test_preview_defer_sync_gpu_race();
    test_preview_null_stream_block_no_uaf();
  });
}
