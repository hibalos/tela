#include "common/gpu_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/audio_vae.h"
#include "models/h3/kernels/audio_vae_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

using namespace tela;

namespace {

void verify_alias_free_snake_parity(cudaStream_t stream) {
  constexpr std::pair<int, int> kCases[] = {
      {5, 4}, {9, 12}, {1, 16}, {2, 32}, {7, 64}, {33, 128}, {257, 512}, {17, 24},
  };
  constexpr float kUpFilter[12] = {
      -0.011f, 0.0f, 0.056f, 0.0f, -0.296f, 0.502f, 0.502f, -0.296f, 0.0f, 0.056f, 0.0f, -0.011f,
  };
  constexpr float kDownFilter[12] = {
      -0.008f, 0.014f, 0.041f, -0.092f, -0.145f, 0.440f, 0.440f, -0.145f, -0.092f, 0.041f, 0.014f, -0.008f,
  };
  const test_gpu::DeviceBuf<float> d_upf(std::vector<float>(kUpFilter, kUpFilter + 12));
  const test_gpu::DeviceBuf<float> d_dnf(std::vector<float>(kDownFilter, kDownFilter + 12));

  double worst_rel = 0.0, worst_abs = 0.0;
  for (const auto& [rows, cols] : kCases) {
    const int pad = audio_vae::k_halo;
    const std::size_t n_act = (std::size_t(audio_vae::k_streams) * rows + 3 * std::size_t(pad)) * cols;
    std::vector<float> h_x(n_act, 0.f), h_alpha(cols), h_inv_beta(cols);
    for (int s = 0; s < audio_vae::k_streams; ++s) {
      for (int r = 0; r < rows; ++r) {
        const std::size_t base = (std::size_t(pad) + std::size_t(s) * (rows + pad) + r) * cols;
        for (int c = 0; c < cols; ++c)
          h_x[base + c] = 0.8f * std::sin(0.13f * float(r) + 0.27f * float(c) + 1.1f * float(s));
      }
    }
    for (int c = 0; c < cols; ++c) {
      h_alpha[c] = 0.4f + 0.3f * std::cos(0.19f * float(c));
      h_inv_beta[c] = 0.6f + 0.25f * std::sin(0.23f * float(c));
    }
    test_gpu::DeviceBuf<float> d_x(h_x), d_alpha(h_alpha), d_inv_beta(h_inv_beta);
    test_gpu::DeviceBuf<float> d_y_fused(n_act);
    CUDA_CHECK(cudaMemsetAsync(d_y_fused.ptr, 0, d_y_fused.count * sizeof(float), stream));

    const audio_vae::Act ax{d_x.ptr, rows, cols, pad};
    const audio_vae::Act ay_fused{d_y_fused.ptr, rows, cols, pad};
    audio_vae::launch_alias_free_snake(ax, d_upf.ptr, d_dnf.ptr, d_alpha.ptr, d_inv_beta.ptr, ay_fused, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto got = d_y_fused.download();
    const int up_rows = rows * 2;
    std::vector<double> up(std::size_t(up_rows) * cols, 0.0);
    double diff = 0.0, norm = 0.0, max_abs = 0.0;
    for (int s = 0; s < audio_vae::k_streams; ++s) {
      const auto x_row = [&](int r) {
        return h_x.data() + (std::size_t(pad) + std::size_t(s) * (rows + pad) + std::clamp(r, 0, rows - 1)) * cols;
      };
      for (int u = 0; u < up_rows; ++u) {
        const int q = u >> 1;
        for (int c = 0; c < cols; ++c) {
          double acc = 0.0;
          if ((u & 1) == 0) {
            for (int idx = 0; idx < 6; ++idx) {
              const int f = 2 * idx + 1;
              acc += double(x_row(q + (5 - f) / 2)[c]) * double(kUpFilter[f]);
            }
          } else {
            for (int idx = 0; idx < 6; ++idx)
              acc += double(x_row(q + 3 - idx)[c]) * double(kUpFilter[2 * idx]);
          }
          const double v = acc * 2.0;
          const double sn = std::sin(double(h_alpha[c]) * v);
          up[std::size_t(u) * cols + c] = v + sn * sn * double(h_inv_beta[c]);
        }
      }
      for (int q = 0; q < rows; ++q) {
        const std::size_t base = (std::size_t(pad) + std::size_t(s) * (rows + pad) + q) * cols;
        for (int c = 0; c < cols; ++c) {
          double want = 0.0;
          for (int f = 0; f < 12; ++f)
            want += up[std::size_t(std::clamp(2 * q + f - 5, 0, up_rows - 1)) * cols + c] * double(kDownFilter[f]);
          const double g = double(got[base + c]), d = g - want;
          diff += d * d;
          norm += want * want;
          max_abs = std::max(max_abs, std::abs(d));
        }
      }
    }
    const double rel = std::sqrt(diff / std::max(norm, 1e-30));
    worst_rel = std::max(worst_rel, rel);
    worst_abs = std::max(worst_abs, max_abs);
    check::require(rel < 1e-6 && max_abs < 1e-5,
                   "alias_free_snake mismatch for rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
  }
  std::printf("alias_free_snake parity (8 shapes vs FP64 oracle): worst rel_l2=%.3e  max_abs=%.3e (OK)\n",
              worst_rel, worst_abs);
}

}

int main() {
  return test_gpu::run("audio_vae_decode", [] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    verify_alias_free_snake_parity(stream);

    const char* env = std::getenv("H3_AUDIO_VAE");
    const std::filesystem::path models_dir = check::models_dir();
    const std::filesystem::path weights =
        env && *env ? std::filesystem::path(env) : (models_dir / "vae/minimax_h3_audio_vae_fp32.safetensors");
    const char* oracle_env = std::getenv("H3_AUDIO_DEC_ORACLE");
    const char* data_env = std::getenv("H3_DATA");
    const std::filesystem::path oracle_path =
        oracle_env && *oracle_env ? std::filesystem::path(oracle_env)
                                  : (data_env && *data_env ? std::filesystem::path(data_env) / "tmp/s506-audio-dec-oracle.safetensors"
                                                           : std::filesystem::path{});
    const std::filesystem::path resolved_weights =
        std::filesystem::exists(weights) ? weights : check::model("vae/minimax_h3_audio_vae_fp32.safetensors");

    auto dec = audio_vae::DecoderHostModel::load(resolved_weights, audio_vae::Math::fp32);
    Arena arena;

    if (std::filesystem::exists(oracle_path)) {
      const Safetensors oracle(oracle_path);
      const std::vector<float> z = check::read<float>(oracle, "z");        // [32, 2, steps]
      const std::vector<float> ref = check::read<float>(oracle, "wav");    // [2, steps * 800] planar
      const int steps = int(z.size() / (audio_vae::k_channels * audio_vae::k_streams));
      const int samples = steps * audio_vae::k_step_samples;
      check::require(int(ref.size()) == audio_vae::k_streams * samples, "oracle wav shape mismatch");

      const std::size_t scratch = audio_vae::decode_scratch_bytes(*dec, steps);
      arena.resize(scratch);

      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<float> pcm = audio_vae::decode(*dec, z.data(), steps, arena.at(0), stream);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      check::require(int(pcm.size()) == audio_vae::k_streams * samples, "decoded pcm size mismatch");
      double diff = 0, norm = 0, max_abs = 0;
      for (int s = 0; s < audio_vae::k_streams; ++s) {
        for (int i = 0; i < samples; ++i) {
          const double got = pcm[std::size_t(i) * audio_vae::k_streams + s];
          const double want = ref[std::size_t(s) * samples + i];
          const double d = got - want;
          diff += d * d;
          norm += want * want;
          max_abs = std::max(max_abs, std::abs(d));
        }
      }
      const double rel_l2 = std::sqrt(diff / norm);
      std::printf("audio_vae_decode: steps=%d samples=%d scratch_mib=%.1f ms=%.1f rel_l2=%.3e max_abs=%.3e\n",
                  steps, samples, double(scratch) / (1024.0 * 1024.0), ms, rel_l2, max_abs);
      check::require(rel_l2 < 1e-5, "BigVGAN decoder rel_l2 " + std::to_string(rel_l2) + " exceeds 1e-5 bar");
    } else {
      check::require(!(data_env && *data_env),
                     "H3_DATA is set but BigVGAN decoder oracle is missing at " + oracle_path.string());
      std::printf("audio_vae_decode: H3_DATA unset, running chunk seam + 60s VRAM checks\n");
    }

    const std::size_t sb_10s = audio_vae::decode_scratch_bytes(*dec, 400);
    const std::size_t sb_30s = audio_vae::decode_scratch_bytes(*dec, 1200);
    const std::size_t sb_60s = audio_vae::decode_scratch_bytes(*dec, 2400);
    std::printf("Chunked BigVGAN scratch: 10s=%.1f MiB  30s=%.1f MiB  60s=%.1f MiB\n",
                double(sb_10s) / 1048576.0, double(sb_30s) / 1048576.0, double(sb_60s) / 1048576.0);
    check::require(sb_10s <= (std::size_t(800) << 20), "10s BigVGAN scratch exceeded 800 MiB");
    check::require(sb_60s == sb_10s, "BigVGAN scratch grew past 10s");
    arena.resize(sb_60s);

    auto make_lat = [](int steps) {
      std::vector<float> z(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * steps);
      for (int c = 0; c < audio_vae::k_channels; ++c)
        for (int s = 0; s < audio_vae::k_streams; ++s)
          for (int t = 0; t < steps; ++t)
            z[(std::size_t(c) * audio_vae::k_streams + s) * steps + t] =
                0.5f * std::sin(0.07f * float(t) + 0.31f * float(c) + 0.5f * float(s));
      return z;
    };

    const auto z400 = make_lat(400);
    constexpr int win_lo = 160, win_steps = 192, cmp_lo = 224, cmp_hi = 288;
    std::vector<float> z_win(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * win_steps);
    for (int c = 0; c < audio_vae::k_channels; ++c)
      for (int s = 0; s < audio_vae::k_streams; ++s)
        for (int t = 0; t < win_steps; ++t)
          z_win[(std::size_t(c) * audio_vae::k_streams + s) * win_steps + t] =
              z400[(std::size_t(c) * audio_vae::k_streams + s) * 400 + (win_lo + t)];
    const auto pcm_win = audio_vae::decode(*dec, z_win.data(), win_steps, arena.at(0), stream);
    const auto t10 = std::chrono::steady_clock::now();
    const auto pcm_400 = audio_vae::decode(*dec, z400.data(), 400, arena.at(0), stream);
    const double ms_10s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t10).count();
    const std::size_t stride_f = std::size_t(audio_vae::k_step_samples) * audio_vae::k_streams;
    const std::size_t cmp_floats = std::size_t(cmp_hi - cmp_lo) * stride_f;
    double diff = 0, norm = 0, max_abs = 0;
    for (std::size_t i = 0; i < cmp_floats; ++i) {
      const double a = double(pcm_400[std::size_t(cmp_lo) * stride_f + i]);
      const double b = double(pcm_win[std::size_t(cmp_lo - win_lo) * stride_f + i]);
      diff += (a - b) * (a - b);
      norm += b * b;
      max_abs = std::max(max_abs, std::abs(a - b));
    }
    const double seam_rel_l2 = std::sqrt(diff / norm);
    std::printf("10s BigVGAN seam [224..287] vs unchunked window: rel_l2=%.3e  max_abs=%.3e  10s_ms=%.1f\n",
                seam_rel_l2, max_abs, ms_10s);
    check::require(seam_rel_l2 < 1e-4, "BigVGAN chunked seam rel_l2 exceeded 1e-4");

    const auto z2400 = make_lat(2400);
    const auto t60 = std::chrono::steady_clock::now();
    const auto pcm_60 = audio_vae::decode(*dec, z2400.data(), 2400, arena.at(0), stream);
    const double ms_60s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t60).count();
    check::require(pcm_60.size() == std::size_t(2400) * audio_vae::k_step_samples * audio_vae::k_streams, "60s pcm size");
    for (float v : pcm_60) check::require(std::isfinite(v), "60s BigVGAN produced non-finite sample");
    std::printf("60s BigVGAN decode (2400 steps, 1.92M samples): %.1f ms inside %.1f MiB scratch (OK)\n",
                ms_60s, double(sb_60s) / 1048576.0);

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
