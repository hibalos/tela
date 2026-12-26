#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "models/h3/video_vae.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

using namespace tela;
using check::require;

std::filesystem::path find_video_vae() {
  if (const std::string env = os::env_var("H3_VAE"); !env.empty() && std::filesystem::is_regular_file(env)) return env;
  const std::filesystem::path root = check::models_dir();
  if (root.empty()) return {};
  const std::vector<std::filesystem::path> cands{
      root / "vae/minimax_h3_video_vae_int8_convrot.safetensors",
      root / "vae/minimax_h3_video_vae_fp16.safetensors",
  };
  for (const auto& p : cands)
    if (std::filesystem::is_regular_file(p)) return p;
  return {};
}

}

int main() {
  return test_gpu::run("vae_blend_per_batch", [] {
    const std::filesystem::path vae_path = find_video_vae();
    if (vae_path.empty()) throw check::Skip{"video VAE checkpoint not found"};

    test_gpu::VramScope vram;
    auto stream = gpu::Stream::create(false, true);
    {
    auto dec = vae::Decoder::load(vae_path, vae::DecodePrecision::int8);

    constexpr int t = 2, h = 68, w = 120;
    test_gpu::Rng rng(99);
    const std::vector<float> h_lat = test_gpu::rand_f32(rng, std::size_t(24) * t * h * w, 0.5);
    dec->set_vram_budget(std::size_t(2500) << 20);
    const std::size_t scratch_full = dec->scratch_bytes(t, h, w);
    Arena arena;
    arena.resize(scratch_full);
    const std::vector<std::uint8_t> rgb_full = dec->decode(h_lat.data(), t, h, w, arena.at(0), scratch_full, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    dec->set_vram_budget(std::size_t(1536) << 20);
    const std::size_t scratch_batched = dec->scratch_bytes(t, h, w);
    std::printf("  VAE 1080p scratch: full=%.1f MiB, blend_per_batch=%.1f MiB\n",
                double(scratch_full) / (1024.0 * 1024.0), double(scratch_batched) / (1024.0 * 1024.0));
    require(scratch_batched < scratch_full, "blend_per_batch must strictly reduce scratch_bytes()");

    arena.release();
    arena.resize(scratch_batched);
    const std::vector<std::uint8_t> rgb_batched = dec->decode(h_lat.data(), t, h, w, arena.at(0), scratch_batched, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    require(rgb_full.size() == rgb_batched.size() && !rgb_full.empty(), "decoded frame size mismatch");
    int max_abs_u8 = 0;
    std::size_t diff_count = 0;
    for (std::size_t i = 0; i < rgb_full.size(); ++i) {
      const int diff = std::abs(int(rgb_full[i]) - int(rgb_batched[i]));
      max_abs_u8 = std::max(max_abs_u8, diff);
      if (diff != 0) ++diff_count;
    }
    const double exact_pct = 100.0 * double(rgb_full.size() - diff_count) / double(rgb_full.size());
    std::printf("  [PASS] VAE blend_per_batch max_abs_u8=%d exact=%.4f%%\n", max_abs_u8, exact_pct);
    require(max_abs_u8 <= 1 && exact_pct >= 99.99,
            "blend_per_batch must preserve >=99.99% exact pixels with max_abs_u8 <= 1");

    arena.release();
    }
    vram.check_clean("vae_blend_per_batch");
  });
}
