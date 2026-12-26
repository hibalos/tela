#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/audio_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tela;
using audio_vae::Stage;

namespace {

template <class A, class B, class Map>
double distance(const A& a, const B& b, Map at) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double other = b[at(i)];
    diff += (double(a[i]) - other) * (double(a[i]) - other);
    norm += other * other;
  }
  return std::sqrt(diff / norm);
}

std::size_t same(std::size_t i) { return i; }

std::size_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++diffs;
  return diffs;
}

}  // namespace

int main() {
  return test_gpu::run("audio_vae_encode", [] {
    const Safetensors oracle(check::data("vae5/audio_oracle.safetensors")), reference(check::data("vae5/audio_reference.safetensors"));
    const std::string env = tela::os::env_var("H3_AUDIO_VAE");
    const std::filesystem::path weights =
        !env.empty() ? std::filesystem::path(env) : check::model("vae/minimax_h3_audio_vae_fp32.safetensors");
    if (!std::filesystem::exists(weights)) throw check::Skip{"no audio VAE at " + weights.string()};

    const auto pcm = check::read<float>(oracle, "pcm");
    const auto geometry = check::read<std::int32_t>(oracle, "geometry");  // resampled samples, reference steps, offset, target steps
    const audio_vae::Wave wave = audio_vae::resample(pcm.data(), int(pcm.size() / 2), 2, check::read<std::int32_t>(oracle, "rate")[0]);
    const audio_vae::Wave given{wave.count, check::read<float>(oracle, "resampled")};
    const audio_vae::Crop crops[2] = {audio_vae::reference_crop(wave.count), {0, geometry[3]}};
    const char* labels[2] = {"ref", "tgt"};
    check::require(wave.count == geometry[0] && crops[0].first_sample == geometry[2] && crops[0].steps == geometry[1], "the crops are not the golden's");

    const char* math_env = std::getenv("H3_AUDIO_MATH");  // "tf32" runs the TF32 products
    const audio_vae::Math math = math_env && std::string(math_env) == "tf32" ? audio_vae::Math::tf32 : audio_vae::Math::fp32;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::size_t free_before = 0, total_vram = 0, free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));
    const auto t_host0 = std::chrono::steady_clock::now();
    const auto host_model = audio_vae::HostModel::load(weights, math);
    const double host_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host0).count();
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    const std::ptrdiff_t vram_delta = std::ptrdiff_t(free_before) - std::ptrdiff_t(free_after);
    std::printf("HostModel load: %.1f ms, weight_bytes=%.1f MiB, persistent_vram_delta=%td bytes\n",
                host_load_ms, double(host_model->weight_bytes) / 1048576.0, vram_delta);
    check::require(vram_delta <= 0, "HostModel allocated persistent VRAM");

    const auto t_dev0 = std::chrono::steady_clock::now();
    const auto model = audio_vae::Model::load(weights, math);
    const double dev_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dev0).count();
    std::printf("Model disk+upload load: %.1f ms\n", dev_load_ms);

    const int max_steps = std::max(crops[0].steps, crops[1].steps);
    void* scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, audio_vae::scratch_bytes(max_steps)));
    void* host_scratch = nullptr;
    const std::size_t host_scratch_bytes = audio_vae::scratch_bytes(*host_model, max_steps);
    CUDA_CHECK(cudaMalloc(&host_scratch, host_scratch_bytes));
    std::printf("HostModel scratch_bytes: %.1f MiB (weights %.1f + act %.1f)\n",
                double(host_scratch_bytes) / 1048576.0, double(host_model->weight_bytes) / 1048576.0,
                double(audio_vae::scratch_bytes(max_steps)) / 1048576.0);

    std::vector<std::string> failures;
    const auto judge = [&](const std::string& name, double ours, double theirs, double from_reference) {
      std::printf("%-14s ours %.3e  reference %.3e (from the oracle)  ours from reference %.3e  %s\n", name.c_str(), ours, theirs, from_reference, ours <= theirs ? "ok" : "FAIL");
      if (!(ours <= theirs)) failures.push_back(name);
    };

    std::vector<float> model_wave_latents[2];
    for (int c = 0; c < 2; ++c) {
      std::vector<Stage> stages;
      const std::vector<float> latent = audio_vae::encode(*model, given, crops[c], scratch, stream, c == 1 ? &stages : nullptr);
      const std::vector<float> host_latent = audio_vae::encode(*host_model, given, crops[c], host_scratch, stream);
      check::require(bit_diffs(latent, host_latent) == 0, std::string("HostModel single-crop mismatch on ") + labels[c]);

      const auto want = check::read<double>(oracle, std::string("latent_") + labels[c]);
      const auto seen = check::read<float>(reference, std::string("latent_") + labels[c]);
      judge(std::string("latent ") + labels[c], distance(latent, want, same), distance(seen, want, same), distance(latent, seen, same));
      model_wave_latents[c] = audio_vae::encode(*model, wave, crops[c], scratch, stream);
      judge(std::string("end to end ") + labels[c], distance(model_wave_latents[c], want, same), distance(seen, want, same), distance(latent, seen, same));
      for (const Stage& stage : stages) {
        const auto o = check::read<double>(oracle, "stage." + stage.name);
        const auto r = check::read<float>(reference, "stage." + stage.name);
        const std::size_t rows = stage.rows, cols = stage.cols;
        const bool is_rows_last = stage.name == "attn";
        const auto at = [&](std::size_t i) { return is_rows_last ? i : (i / (rows * cols)) * rows * cols + (i % cols) * rows + (i / cols) % rows; };
        judge("stage " + stage.name, distance(stage.values, o, at), distance(r, o, same), distance(stage.values, r, at));
      }
    }

    const auto host_pair = audio_vae::encode(*host_model, wave, {crops[0], crops[1]}, host_scratch, stream);
    check::require(host_pair.size() == 2, "HostModel multi-crop wrong output count");
    check::require(bit_diffs(model_wave_latents[0], host_pair[0]) == 0, "HostModel multi-crop ref bit mismatch");
    check::require(bit_diffs(model_wave_latents[1], host_pair[1]) == 0, "HostModel multi-crop tgt bit mismatch");
    std::printf("HostModel bit-identity vs Model: 0 diffs (single-crop & multi-crop)\n");

    auto median_ms = [](auto&& fn) {
      std::vector<double> ms;
      for (int round = 0; round < 6; ++round) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        if (round > 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      }
      std::sort(ms.begin(), ms.end());
      return ms;
    };

    const auto dev_ms = median_ms([&] {
      for (const audio_vae::Crop& crop : crops) audio_vae::encode(*model, wave, crop, scratch, stream);
    });
    const auto host_two_ms = median_ms([&] {
      for (const audio_vae::Crop& crop : crops) audio_vae::encode(*host_model, wave, crop, host_scratch, stream);
    });
    const auto host_batch_ms = median_ms([&] {
      audio_vae::encode(*host_model, wave, {crops[0], crops[1]}, host_scratch, stream);
    });
    std::printf("both encodes (Model, device-resident): median %.1f ms (min %.1f, max %.1f)\n",
                dev_ms[2], dev_ms.front(), dev_ms.back());
    std::printf("both encodes (HostModel, 2x H2D)     : median %.1f ms (min %.1f, max %.1f)\n",
                host_two_ms[2], host_two_ms.front(), host_two_ms.back());
    std::printf("both encodes (HostModel, 1x H2D)     : median %.1f ms (min %.1f, max %.1f)\n",
                host_batch_ms[2], host_batch_ms.front(), host_batch_ms.back());

    const std::size_t sb_10s = audio_vae::scratch_bytes(*host_model, 400);
    const std::size_t sb_30s = audio_vae::scratch_bytes(*host_model, 1200);
    const std::size_t sb_60s = audio_vae::scratch_bytes(*host_model, 2400);
    std::printf("Chunked HostModel scratch: 10s=%.1f MiB  30s=%.1f MiB  60s=%.1f MiB\n",
                double(sb_10s) / 1048576.0, double(sb_30s) / 1048576.0, double(sb_60s) / 1048576.0);
    check::require(sb_10s <= (std::size_t(800) << 20), "10s audio encode scratch exceeded 800 MiB");
    check::require(sb_30s <= (std::size_t(800) << 20), "30s audio encode scratch exceeded 800 MiB");
    check::require(sb_60s <= (std::size_t(800) << 20), "60s audio encode scratch exceeded 800 MiB");

    auto tile_wave = [&](int target_steps) {
      const int target_samples = target_steps * audio_vae::k_step_samples;
      audio_vae::Wave w{target_samples, std::vector<float>(std::size_t(audio_vae::k_streams) * target_samples)};
      for (int s = 0; s < audio_vae::k_streams; ++s) {
        for (int i = 0; i < target_samples; ++i)
          w.samples[std::size_t(s) * target_samples + i] = wave.samples[std::size_t(s) * wave.count + (i % wave.count)];
      }
      return w;
    };

    void* long_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&long_scratch, sb_60s));
    {
      const audio_vae::Wave w10 = tile_wave(400);
      const auto lat_200 = audio_vae::encode(*host_model, w10, {0, 200}, long_scratch, stream);
      const auto lat_224 = audio_vae::encode(*host_model, w10, {0, 224}, long_scratch, stream);
      const auto t10 = std::chrono::steady_clock::now();
      const auto lat_400 = audio_vae::encode(*host_model, w10, {0, 400}, long_scratch, stream);
      const double ms_10s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t10).count();

      double diff = 0, norm = 0, max_abs = 0, seam_ctx_diff = 0, seam_ctx_norm = 0;
      constexpr int cmp_steps = 212;
      for (int c = 0; c < audio_vae::k_channels; ++c) {
        for (int s = 0; s < audio_vae::k_streams; ++s) {
          for (int t = 0; t < cmp_steps; ++t) {
            const double a = lat_400[(std::size_t(c) * audio_vae::k_streams + s) * 400 + t];
            const double b = lat_224[(std::size_t(c) * audio_vae::k_streams + s) * 224 + t];
            diff += (a - b) * (a - b);
            norm += b * b;
            max_abs = std::max(max_abs, std::abs(a - b));
          }
          const double a199 = lat_400[(std::size_t(c) * audio_vae::k_streams + s) * 400 + 199];
          const double b199 = lat_200[(std::size_t(c) * audio_vae::k_streams + s) * 200 + 199];
          seam_ctx_diff += (a199 - b199) * (a199 - b199);
          seam_ctx_norm += b199 * b199;
        }
      }
      const double seam_rel_l2 = std::sqrt(diff / norm);
      const double ctx_rel_l2 = std::sqrt(seam_ctx_diff / seam_ctx_norm);
      std::printf("10s chunked seam [0..211] vs unchunked: rel_l2=%.3e  max_abs=%.3e  step199_halo_delta=%.3e  10s_ms=%.1f\n",
                  seam_rel_l2, max_abs, ctx_rel_l2, ms_10s);
      check::require(seam_rel_l2 < 1e-4, "10s chunked audio encode seam rel_l2 exceeded 1e-4");
      check::require(ctx_rel_l2 > 1e-2, "10s chunked audio encode missing right-side halo context at step 199");
    }
    {
      const audio_vae::Wave w60 = tile_wave(2400);
      const auto t60 = std::chrono::steady_clock::now();
      const auto lat_60 = audio_vae::encode(*host_model, w60, {0, 2400}, long_scratch, stream);
      const double ms_60s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t60).count();
      check::require(lat_60.size() == std::size_t(audio_vae::k_channels) * audio_vae::k_streams * 2400, "60s latent shape");
      for (float v : lat_60) check::require(std::isfinite(v), "60s audio encode produced non-finite value");
      std::printf("60s audio encode (2400 steps, 1.92M samples): %.1f ms inside %.1f MiB scratch (OK)\n",
                  ms_60s, double(sb_60s) / 1048576.0);
    }
    CUDA_CHECK(cudaFree(long_scratch));

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(host_scratch));
    CUDA_CHECK(cudaFree(scratch));
    if (!failures.empty()) {
      std::string list;
      for (const std::string& f : failures) list += " " + f;
      throw std::runtime_error("failed:" + list);
    }
  });
}
