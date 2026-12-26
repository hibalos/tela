#include "common/gpu_support.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/video_vae.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace tela;

struct Err {
  double rel_l2 = 0;
  double max_abs = 0;
};

template <class A, class B>
Err compare(const A* a, const B* b, std::size_t n) {
  double diff = 0, norm = 0, ma = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = double(a[i]), vb = double(b[i]);
    const double d = va - vb;
    diff += d * d;
    norm += vb * vb;
    ma = std::max(ma, std::abs(d));
  }
  return {norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff), ma};
}

Err compare_half(const __half* a, const __half* b, std::size_t n) {
  double diff = 0, norm = 0, ma = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = double(__half2float(a[i])), vb = double(__half2float(b[i]));
    const double d = va - vb;
    diff += d * d;
    norm += vb * vb;
    ma = std::max(ma, std::abs(d));
  }
  return {norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff), ma};
}

Err compare_half_f32(const __half* a, const float* b, std::size_t n) {
  double diff = 0, norm = 0, ma = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = double(__half2float(a[i])), vb = double(b[i]);
    const double d = va - vb;
    diff += d * d;
    norm += vb * vb;
    ma = std::max(ma, std::abs(d));
  }
  return {norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff), ma};
}

std::filesystem::path find_vae_checkpoint() {
  if (const std::string env = tela::os::env_var("H3_VAE"); !env.empty()) {
    if (std::filesystem::exists(env)) return env;
    throw check::Skip{"missing " + env};
  }
  return check::model("vae/minimax_h3_video_vae_fp16.safetensors");
}

std::vector<std::uint8_t> pixels_f32_to_u8(const std::vector<float>& px) {
  std::vector<std::uint8_t> out(px.size());
  for (std::size_t i = 0; i < px.size(); ++i)
    out[i] = static_cast<std::uint8_t>(std::clamp(std::lround(double(px[i]) * 255.0), 0L, 255L));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("vae_encode", [&] {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    {
      const auto gy = vae::split_tiles(640, 64);
      const auto gx = vae::split_tiles(384, 64);
      check::require(gy.start == std::vector<int>({0, 192, 384}) && gy.overlap == std::vector<int>({64, 64}),
                     "guide Y tiling mismatch");
      check::require(gx.start == std::vector<int>({0, 128}) && gx.overlap == std::vector<int>({128}),
                     "guide X tiling mismatch");
      check::require(vae::Encoder::latent_frames(73) == 22 && vae::Encoder::latent_frames(1) == 1,
                     "latent_frames mismatch");
    }

    const std::filesystem::path ckpt = find_vae_checkpoint();
    const Safetensors sheet92(check::data("r3cap/crush-092mp/sheet.safetensors"));
    const Safetensors sheet05(check::data("r3cap/crush-05mp/sheet.safetensors"));
    const Safetensors guide_cap(check::data("r3cap/crush-092mp/guide.safetensors"));
    const std::filesystem::path guide_ref_path = check::data_root() / "R3-VAE/references/encode-guide.safetensors";
    std::unique_ptr<Safetensors> guide_ref = std::filesystem::exists(guide_ref_path) ? std::make_unique<Safetensors>(guide_ref_path) : nullptr;
    const Safetensors oracle_mom(check::data("R3-VAE/references/oracle-encode-moments.safetensors"));

    const auto s92_in = check::read<__half>(sheet92, "Sheet.model_in");
    const auto s92_px = pixels_f32_to_u8(check::read<float>(sheet92, "Sheet.pixels"));
    const auto s92_ref = check::read<float>(sheet92, "Sheet.latent");
    const auto s05_in = check::read<__half>(sheet05, "Sheet.model_in");
    const auto s05_ref = check::read<float>(sheet05, "Sheet.latent");
    const auto g_in = check::read<__half>(guide_cap, "Guide.model_in");
    const auto g_px = pixels_f32_to_u8(check::read<float>(guide_cap, "Guide.pixels"));
    const auto g_ref = check::read<float>(guide_cap, "Guide.latent");
    const auto mom_oracle = check::read<float>(oracle_mom, "moments_free_run");

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const vae::EncodePrecision modes[2] = {vae::EncodePrecision::fp16, vae::EncodePrecision::int8_levels01};
    const char* mode_names[2] = {"fp16", "int8_levels01"};
    double fp16_guide_ms = 0;

    for (int m = 0; m < 2; ++m) {
      auto enc = vae::Encoder::load(ckpt, modes[m]);
      const std::size_t sb = std::max({enc->scratch_bytes(73, 640, 384), enc->scratch_bytes(1, 1088, 864),
                                       enc->scratch_bytes(1, 800, 640)});
      const std::size_t sb_60s = enc->scratch_bytes(1433, 640, 384);
      check::require(sb_60s == enc->scratch_bytes(73, 640, 384),
                     std::string(mode_names[m]) + ": encode scratch_bytes grew with frames");
      void* scratch = nullptr;
      CUDA_CHECK(cudaMalloc(&scratch, sb));

      std::printf("\n=== Encoder [%s] (scratch %.1f MiB) ===\n", mode_names[m], double(sb) / 1048576.0);

      const auto s92_lat = enc->encode(s92_in.data(), 1, 1088, 864, scratch, sb, stream);
      const auto s92_u8_lat = enc->encode(s92_px.data(), 1, 1088, 864, scratch, sb, stream);
      const Err e_s92 = compare(s92_lat.data(), s92_ref.data(), s92_ref.size());
      const Err e_s92_u8 = compare(s92_u8_lat.data(), s92_ref.data(), s92_ref.size());
      std::printf("sheet c092 (model_in): rel_l2=%.3e  max_abs=%.3e\n", e_s92.rel_l2, e_s92.max_abs);
      std::printf("sheet c092 (rgb24)   : rel_l2=%.3e  max_abs=%.3e\n", e_s92_u8.rel_l2, e_s92_u8.max_abs);

      const auto s05_lat = enc->encode(s05_in.data(), 1, 800, 640, scratch, sb, stream);
      const Err e_s05 = compare(s05_lat.data(), s05_ref.data(), s05_ref.size());
      std::printf("sheet c05  (model_in): rel_l2=%.3e  max_abs=%.3e\n", e_s05.rel_l2, e_s05.max_abs);

      std::vector<vae::EncodeTap> taps;
      const auto g_lat = enc->encode(g_in.data(), 73, 640, 384, scratch, sb, stream, &taps);
      const auto g_u8_lat = enc->encode(g_px.data(), 73, 640, 384, scratch, sb, stream);
      const Err e_g = compare(g_lat.data(), g_ref.data(), g_ref.size());
      const Err e_g_u8 = compare(g_u8_lat.data(), g_ref.data(), g_ref.size());
      std::printf("guide      (model_in): rel_l2=%.3e  max_abs=%.3e\n", e_g.rel_l2, e_g.max_abs);
      std::printf("guide      (rgb24)   : rel_l2=%.3e  max_abs=%.3e\n", e_g_u8.rel_l2, e_g_u8.max_abs);

      Err e_mom_oracle{};
      for (const auto& tap : taps) {
        if (guide_ref && (tap.name == "conv_in" || tap.name == "down0.block0" || tap.name == "down0.downsample" ||
            tap.name == "down1.downsample" || tap.name == "down5.block1" || tap.name == "quant_conv")) {
          const auto ref_tap = check::read<__half>(*guide_ref, "tap." + tap.name);
          const Err et = compare_half(tap.values.data(), ref_tap.data(), ref_tap.size());
          std::printf("  tap %-18s vs ref: rel_l2=%.3e  max_abs=%.3e\n", tap.name.c_str(), et.rel_l2, et.max_abs);
        }
        if (tap.name == "quant_conv") {
          e_mom_oracle = compare_half_f32(tap.values.data(), mom_oracle.data(), mom_oracle.size());
          std::printf("  tap quant_conv vs FP64 oracle: rel_l2=%.3e  max_abs=%.3e (ref cuDNN = 5.025e-04)\n",
                      e_mom_oracle.rel_l2, e_mom_oracle.max_abs);
        }
      }

      auto bench_ms = [&](auto&& fn) {
        fn();
        std::vector<double> ms;
        for (int r = 0; r < 3; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          fn();
          ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        return ms[1];
      };
      const double sheet_ms = bench_ms([&] { enc->encode(s92_px.data(), 1, 1088, 864, scratch, sb, stream); });
      const double guide_ms = bench_ms([&] { enc->encode(g_px.data(), 73, 640, 384, scratch, sb, stream); });
      std::printf("timing [%s]: sheet=%.1f ms  guide=%.1f ms  total=%.1f ms\n", mode_names[m], sheet_ms, guide_ms,
                  sheet_ms + guide_ms);

      CUDA_CHECK(cudaFree(scratch));

      enc->set_vram_budget(std::size_t(1500) << 20);
      const std::size_t low_sb = enc->scratch_bytes(73, 640, 384);
      const std::size_t low_sb_60s = enc->scratch_bytes(1433, 640, 384);
      check::require(low_sb <= (std::size_t(1250) << 20),
                     std::string(mode_names[m]) + ": low-VRAM guide scratch exceeded 1250 MiB");
      check::require(low_sb_60s == low_sb,
                     std::string(mode_names[m]) + ": low-VRAM 60s guide scratch grew with frames");
      void* low_scratch = nullptr;
      CUDA_CHECK(cudaMalloc(&low_scratch, low_sb));
      const auto tl0 = std::chrono::steady_clock::now();
      const auto g_low_lat = enc->encode(g_px.data(), 73, 640, 384, low_scratch, low_sb, stream);
      const double low_guide_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
      CUDA_CHECK(cudaFree(low_scratch));
      const Err e_low_vs_def = compare(g_low_lat.data(), g_u8_lat.data(), g_u8_lat.size());
      const Err e_low_vs_ref = compare(g_low_lat.data(), g_ref.data(), g_ref.size());
      std::printf("low-VRAM [%s] (budget=1500MiB -> %.1f MiB, 60s=%.1f MiB): guide=%.1f ms  vs B=2 rel_l2=%.3e max_abs=%.3e  vs ref rel_l2=%.3e\n",
                  mode_names[m], double(low_sb) / 1048576.0, double(low_sb_60s) / 1048576.0,
                  low_guide_ms, e_low_vs_def.rel_l2, e_low_vs_def.max_abs, e_low_vs_ref.rel_l2);
      if (modes[m] == vae::EncodePrecision::fp16) {
        check::require(e_low_vs_def.max_abs == 0.0, "fp16: low-VRAM B=1 guide latent not bit-identical to B=2");
      } else {
        check::require(e_low_vs_ref.rel_l2 <= 0.03, "int8_levels01: low-VRAM B=1 guide latent vs ref regressed");
      }

      if (modes[m] == vae::EncodePrecision::fp16) {
        fp16_guide_ms = guide_ms;
        check::require(e_mom_oracle.rel_l2 <= 5.025e-4, "fp16 quant_conv vs FP64 oracle exceeds reference cuDNN");
        check::require(e_s92.rel_l2 <= 0.002 && e_s92_u8.rel_l2 <= 0.002, "fp16 sheet c092 latent mismatch");
        check::require(e_s05.rel_l2 <= 0.002, "fp16 sheet c05 latent mismatch");
        check::require(e_g.rel_l2 <= 0.002 && e_g_u8.rel_l2 <= 0.002, "fp16 guide latent mismatch");
      } else {
        check::require(e_mom_oracle.rel_l2 <= 0.01, "int8_levels01 quant_conv vs FP64 oracle regressed");
        check::require(e_s92.rel_l2 <= 0.025 && e_s92_u8.rel_l2 <= 0.025, "int8_levels01 sheet c092 latent regressed");
        check::require(e_s05.rel_l2 <= 0.025, "int8_levels01 sheet c05 latent regressed");
        check::require(e_g.rel_l2 <= 0.03 && e_g_u8.rel_l2 <= 0.03, "int8_levels01 guide latent regressed");
        if (bench) check::require(guide_ms < fp16_guide_ms, "int8_levels01 was not faster than fp16");
      }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
