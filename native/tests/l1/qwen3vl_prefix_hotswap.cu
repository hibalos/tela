#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/h3/prompt_format.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

std::filesystem::path find_text_encoder() {
  if (const std::string env = os::env_var("H3_TEXT_ENCODER"); !env.empty() && std::filesystem::is_regular_file(env))
    return env;
  const std::filesystem::path root = check::models_dir();
  if (root.empty()) return {};
  const std::filesystem::path p = root / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
  return std::filesystem::is_regular_file(p) ? p : std::filesystem::path{};
}

void check_pinned_and_pageable(const std::filesystem::path& ckpt, bool allow_pin, cudaStream_t stream) {
  text_encoder::OpenOptions opts;
  opts.precision = text_encoder::WeightPrecision::int8;
  opts.allow_pin = allow_pin;
  opts.load_vision = true;
  opts.vram_budget_bytes = 24 * GiB;
  opts.added_tokens = model::prompt_format::added_tokens();
  auto enc = text_encoder::open(ckpt, check::repo("native/assets/qwen2-tokenizer"), opts);

  std::vector<std::uint8_t> rgb(std::size_t(1024) * 1024 * 3, 128);
  const text_encoder::Picture sheet{.rgb = rgb.data(), .h = 1024, .w = 1024};
  const std::string prompt = "A woman in a tailored black coat walks calmly across a quiet stone courtyard under overcast daylight.";
  const text_encoder::Clip clip{.prompt = prompt};

  const text_encoder::Batch b_24 = model::prompt_format::encode(
      *enc, std::span(&sheet, 1), std::span(&clip, 1), std::nullopt, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(b_24.prompts.size() == 1 && !b_24.prompts[0].states.empty(), "24 GB encode must return prompt states");
  require(!b_24.prefix.kv.empty(), "24 GB encode must populate prefix KV cache");

  text_encoder::set_vram_budget(*enc, 3 * GiB);
  perf::state().reset();
  std::size_t free_before = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
  const text_encoder::Batch b_3 = model::prompt_format::encode(
      *enc, std::span(&sheet, 1), std::span(&clip, 1), b_24.prefix, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  const std::size_t delta_bytes = free_before > free_after ? (free_before - free_after) : 0;

  require(b_3.prefix.kv.empty(), "3 GB encode must force save_prefix=false (empty prefix.kv)");
  require(delta_bytes <= (1536 * MiB), "3 GB Qwen3-VL retained scratch must stay <= 1.5 GiB");
  const double err = test_gpu::rel_l2(b_3.prompts[0].states, b_24.prompts[0].states);
  std::printf("  [PASS] Qwen3-VL allow_pin=%d 24gb->3gb hotswap rel_l2=%.9f delta=%.1f MiB\n",
              int(allow_pin), err, double(delta_bytes) / double(MiB));
  require(err == 0.0, "3 GB Qwen3-VL hotswap must be bit-exact vs 24 GB");
  text_encoder::release_scratch(*enc);
}

void check_codecs_hotswap(const std::filesystem::path& ckpt, cudaStream_t stream) {
  engine::CodecPaths paths;
  paths.text_encoder = ckpt;
  paths.tokenizer = check::repo("native/assets/qwen2-tokenizer");
  paths.text_precision = text_encoder::WeightPrecision::int8;
  paths.vram_budget = 24 * GiB;
  engine::Codecs codecs(paths);
  codecs.configure(24 * GiB, false);

  std::vector<std::uint8_t> rgb(std::size_t(1024) * 1024 * 3, 128);
  tela_inputs in{};
  in.prompt = "A calm studio portrait in cool overcast daylight.";
  in.frames = 1;
  in.width = 512;
  in.height = 512;
  in.sheet = rgb.data();
  in.sheet_width = 1024;
  in.sheet_height = 1024;
  engine::Geometry geom{};
  geom.width = 512;
  geom.height = 512;
  geom.frames = 1;
  geom.video_t = 1;
  geom.sheets.push_back({.width = 1024, .height = 1024, .vision_width = 1024, .vision_height = 1024});

  Arena arena;
  const engine::Prompt p_24 = codecs.encode_prompt(in, geom, arena, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!p_24.states.empty(), "Codecs 24 GB encode_prompt failed");

  codecs.configure(3 * GiB, false);
  const engine::Prompt p_3 = codecs.encode_prompt(in, geom, arena, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const double err = test_gpu::rel_l2(p_3.states, p_24.states);
  std::printf("  [PASS] Codecs 24gb->3gb hotswap rel_l2=%.9f\n", err);
  require(err == 0.0, "Codecs 24gb->3gb hotswap must be bit-exact");

  const engine::Prompt p_3_second = codecs.encode_prompt(in, geom, arena, stream, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(test_gpu::rel_l2(p_3_second.states, p_24.states) == 0.0, "subsequent 3 GB encode must stay bit-exact");
  codecs.finish_encode();
  arena.release();
}

}

int main() {
  return test_gpu::run("qwen3vl_prefix_hotswap", [] {
    const std::filesystem::path ckpt = find_text_encoder();
    if (ckpt.empty()) throw check::Skip{"Qwen3-VL 32B INT8 checkpoint not found"};

    test_gpu::VramScope vram;
    auto stream = gpu::Stream::create(false, true);
    check_pinned_and_pageable(ckpt, true, stream);
    check_pinned_and_pageable(ckpt, false, stream);
    check_codecs_hotswap(ckpt, stream);
    vram.check_clean("qwen3vl_prefix_hotswap");
  });
}
