#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "models/h3/dit.h"
#include "models/h3/layout.h"
#include "models/h3/lora_policy.h"
#include "plan/plan.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using check::require;

constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t MiB = std::size_t(1) << 20;

std::filesystem::path find_first(std::initializer_list<const char*> rels) {
  const std::filesystem::path root = check::models_dir();
  if (root.empty()) return {};
  for (const char* r : rels) {
    const std::filesystem::path p = root / r;
    if (std::filesystem::is_regular_file(p)) return p;
  }
  return {};
}

Request make_request() {
  constexpr int text_rows = 128, vt = 8, vh = 32, vw = 32, at = 0;
  const int v_rows = vt * (vh / 2) * (vw / 2);
  std::vector<layout::Segment> segs{
      {0, text_rows, layout::Kind::text},
      {text_rows, text_rows + v_rows, layout::Kind::video, vt, vh / 2, vw / 2},
  };
  const int total_rows = text_rows + v_rows;
  std::vector<double> pos(std::size_t(total_rows) * 3, 0.0);
  for (int i = 0; i < total_rows; ++i) {
    pos[std::size_t(i) * 3 + 0] = double(i % 7);
    pos[std::size_t(i) * 3 + 1] = double((i / 7) % 11);
    pos[std::size_t(i) * 3 + 2] = double(i / 77);
  }
  Request req;
  req.layout = layout::regroup(segs, pos, std::vector<std::uint8_t>(text_rows, 1));
  test_gpu::Rng rng(777);
  req.text = test_gpu::rand_bf16(rng, std::size_t(text_rows) * text_dim, 0.2);
  req.video_t = vt;
  req.video_h = vh;
  req.video_w = vw;
  req.audio_t = at;
  req.audio_scale = 1.f;
  req.shift_video = 3.f;
  req.shift_audio = 1.f;
  req.sampler = Sampler::euler;
  req.sigmas = {1.0f, 0.5f};
  const std::size_t vf = std::size_t(latent_channels) * vt * vh * vw;
  req.video = test_gpu::rand_f32(rng, vf, 0.3);
  req.noise_video = req.video;
  req.clean_video.assign(vf, 0.f);
  return req;
}

}

int main() {
  return test_gpu::run("branch_heap_lifecycle", [] {
    const std::filesystem::path ckpt = find_first({
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    });
    const std::filesystem::path lora_path = find_first({
        "loras/pika_h3_flex_ref2va_v1_bf16.safetensors",
        "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "loras/MMH3-RealismSlider-V1.safetensors",
    });
    if (ckpt.empty() || lora_path.empty()) throw check::Skip{"DiT INT8 checkpoint or LoRA not found"};

    test_gpu::VramScope vram;
    auto stream = gpu::Stream::create(false, true);
    {
      Model model;
      gpu::Overrides ov;
      ov.weights = linear::Format::int8;
      model.profile = gpu::pick(gpu::read(0), ov);
      model.vram_budget = 3 * GiB;

      const std::vector<lora::Linear> lins = linears();
      const lora::Stack br_stack =
          lora::open(std::vector<lora::File>{{lora_path, 1.0f, lora::Apply::branch}}, lins, lora_policy());
      W4A4LoadOptions opts;
      opts.vram_budget = 3 * GiB;
      model::load(model, ckpt, br_stack, stream, opts);
      model::attach_branches(model, br_stack, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      require(model.resident_blocks < block_count, "3 GB load must stream non-resident blocks");
      require(model.branch_heap.used() > 0, "branch_heap must contain attached LoRA");
      require(model.branch_heap.mapped() < model.branch_heap.used(),
              "attach_branches under 3 GB must allocate non-resident blocks unmapped");

      const Request req = make_request();
      plan::Settings attn;
      attn.qkv_chunk = 512;
      model.plan = plan::open(attn);

      model.vram_budget = 3 * GiB;
      model::prepare(model, req, attn, 0, stream);
      const int r_3gb = model.resident_blocks;
      const std::size_t br_mapped_3gb = model.branch_heap.mapped();
      require(r_3gb < block_count, "3 GB prepare must stream");
      require(model.buffers.branch_streamed, "3 GB prepare must stream :branch LoRA");
      require(br_mapped_3gb < model.branch_heap.used(),
              "3 GB prepare must keep branch_heap.mapped() strictly bounded");
      const Result r_3 = model::render(model, req, attn, stream);
      std::printf("  [PASS] 3 GB render (resident=%d/50 ring=%d head_groups=%d branch_mapped=%.1f/%.1f MiB)\n",
                  r_3gb, int(model.buffers.ring_mode), model.buffers.head_groups,
                  double(br_mapped_3gb) / double(MiB), double(model.branch_heap.used()) / double(MiB));

      model.vram_budget = 24 * GiB;
      model::prepare(model, req, attn, 0, stream);
      require(model.resident_blocks == block_count, "24 GB hot-swap must converge to 50/50 resident");
      require(model.branch_resident_blocks == block_count, "24 GB hot-swap must restore all branch blocks");
      require(model.branch_heap.mapped() == model.branch_heap.used(), "24 GB hot-swap must map full branch_heap");
      const Result r_24 = model::render(model, req, attn, stream);

      const double diff_3_24 = test_gpu::rel_l2(r_3.video, r_24.video);
      std::printf("  [PASS] 3 GB block-stream vs 24 GB resident rel_l2=%.9f\n", diff_3_24);
      require(diff_3_24 == 0.0, "streamed block + branch_stream must be bit-exact vs 24 GB resident");

      model.vram_budget = 1400 * MiB;
      model::prepare(model, req, attn, 0, stream);
      require(model.buffers.ring_mode == RingMode::linear_2slot,
              "tight 1.4 GiB budget must pick RingMode::linear_2slot");
      require(model.buffers.branch_streamed, "linear_2slot must stream :branch LoRA");
      const Result r_lin = model::render(model, req, attn, stream);
      const double diff_lin_24 = test_gpu::rel_l2(r_lin.video, r_24.video);
      std::printf("  [PASS] linear_2slot + branch_stream (resident=%d/50 head_groups=%d) vs 24 GB rel_l2=%.9f\n",
                  model.resident_blocks, model.buffers.head_groups, diff_lin_24);
      require(diff_lin_24 == 0.0, "linear_2slot + branch_stream must be bit-exact vs 24 GB resident");

      model.vram_budget = 3 * GiB;
      model::prepare(model, req, attn, 0, stream);
      require(model.resident_blocks == r_3gb, "24 GB -> 3 GB hot-swap must converge back to 3 GB residency");
      require(model.branch_heap.mapped() == br_mapped_3gb,
              "24 GB -> 3 GB hot-swap must shrink branch_heap back symmetrically");

      plan::close(model.plan);
    }
    vram.check_clean("branch_heap_lifecycle");
  });
}
