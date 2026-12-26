#include "common/gpu_support.h"
#include "common/vae_seam_metric.h"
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
#include <fstream>
#include <string>
#include <thread>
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

std::vector<std::uint8_t> read_npy_u8(const std::filesystem::path& path, std::size_t expected_bytes) {
  std::ifstream f(path, std::ios::binary);
  check::require(bool(f), "cannot open " + path.string());
  char magic[8];
  f.read(magic, 8);
  check::require(std::memcmp(magic, "\x93NUMPY", 6) == 0, "bad npy magic: " + path.string());
  std::uint32_t hlen = 0;
  if (magic[6] == 1) {
    std::uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hlen = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  f.seekg(hlen, std::ios::cur);
  std::vector<std::uint8_t> out(expected_bytes);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(expected_bytes));
  check::require(std::size_t(f.gcount()) == expected_bytes, "short npy read: " + path.string());
  return out;
}

struct Quality {
  double psnr_mean = 0, psnr_min = 1e9;
  double ssim_mean = 0, ssim_min = 1e9;
  double mae = 0;
  int max_diff = 0;
  double pct_diff = 0;
};

Quality compare_frames(const std::uint8_t* a, const std::uint8_t* b, int F, int H, int W) {
  constexpr int K = 11, R = 5;
  double g[K], gsum = 0;
  for (int i = 0; i < K; ++i) {
    const double d = double(i - R);
    g[i] = std::exp(-0.5 * d * d / (1.5 * 1.5));
    gsum += g[i];
  }
  for (int i = 0; i < K; ++i) g[i] /= gsum;
  const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
  const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
  const std::size_t HW = std::size_t(H) * W;

  std::vector<double> psnrs(F, 0.0), ssims(F, 0.0);
  std::vector<int> maxd(F, 0);
  std::vector<std::size_t> diffc(F, 0);
  std::vector<double> maes(F, 0.0);

  const int threads = std::max(1, std::min(F, int(std::thread::hardware_concurrency())));
  std::vector<std::jthread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      std::vector<double> ch_a(HW), ch_b(HW), tmp(HW), mu_a(HW), mu_b(HW), s_aa(HW), s_bb(HW), s_ab(HW);
      auto blur = [&](const std::vector<double>& src, std::vector<double>& dst) {
        for (int y = 0; y < H; ++y) {
          const double* row = src.data() + std::size_t(y) * W;
          double* out = tmp.data() + std::size_t(y) * W;
          for (int x = 0; x < W; ++x) {
            double s = 0;
            for (int k = -R; k <= R; ++k) {
              int xx = x + k;
              if (xx < 0) xx = -xx;
              if (xx >= W) xx = 2 * W - 2 - xx;
              s += row[xx] * g[k + R];
            }
            out[x] = s;
          }
        }
        for (int y = 0; y < H; ++y) {
          double* out = dst.data() + std::size_t(y) * W;
          for (int x = 0; x < W; ++x) {
            double s = 0;
            for (int k = -R; k <= R; ++k) {
              int yy = y + k;
              if (yy < 0) yy = -yy;
              if (yy >= H) yy = 2 * H - 2 - yy;
              s += tmp[std::size_t(yy) * W + x] * g[k + R];
            }
            out[x] = s;
          }
        }
      };

      for (int f = t; f < F; f += threads) {
        const std::uint8_t* fa = a + std::size_t(f) * HW * 3;
        const std::uint8_t* fb = b + std::size_t(f) * HW * 3;
        double mse = 0, sad = 0;
        int md = 0;
        std::size_t dc = 0;
        for (std::size_t i = 0; i < HW * 3; ++i) {
          const int d = std::abs(int(fa[i]) - int(fb[i]));
          if (d > 0) ++dc;
          md = std::max(md, d);
          sad += double(d);
          mse += double(d * d);
        }
        mse /= double(HW * 3);
        maes[f] = sad / double(HW * 3);
        psnrs[f] = mse == 0.0 ? 100.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
        maxd[f] = md;
        diffc[f] = dc;

        double ssim_f = 0;
        for (int c = 0; c < 3; ++c) {
          for (std::size_t i = 0; i < HW; ++i) {
            ch_a[i] = double(fa[i * 3 + c]);
            ch_b[i] = double(fb[i * 3 + c]);
          }
          blur(ch_a, mu_a);
          blur(ch_b, mu_b);
          for (std::size_t i = 0; i < HW; ++i) {
            s_aa[i] = ch_a[i] * ch_a[i];
            s_bb[i] = ch_b[i] * ch_b[i];
            s_ab[i] = ch_a[i] * ch_b[i];
          }
          blur(s_aa, s_aa);
          blur(s_bb, s_bb);
          blur(s_ab, s_ab);
          double acc = 0;
          std::size_t cnt = 0;
          for (int y = R; y < H - R; ++y) {
            for (int x = R; x < W - R; ++x) {
              const std::size_t i = std::size_t(y) * W + x;
              const double ma = mu_a[i], mb = mu_b[i];
              const double va = std::max(0.0, s_aa[i] - ma * ma);
              const double vb = std::max(0.0, s_bb[i] - mb * mb);
              const double cov = s_ab[i] - ma * mb;
              acc += ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
              ++cnt;
            }
          }
          ssim_f += acc / double(cnt);
        }
        ssims[f] = ssim_f / 3.0;
      }
    });
  }
  pool.clear();

  Quality q;
  std::size_t diff_bytes = 0;
  for (int f = 0; f < F; ++f) {
    q.psnr_mean += psnrs[f];
    q.psnr_min = std::min(q.psnr_min, psnrs[f]);
    q.ssim_mean += ssims[f];
    q.ssim_min = std::min(q.ssim_min, ssims[f]);
    q.mae += maes[f];
    q.max_diff = std::max(q.max_diff, maxd[f]);
    diff_bytes += diffc[f];
  }
  q.psnr_mean /= double(F);
  q.ssim_mean /= double(F);
  q.mae /= double(F);
  q.pct_diff = 100.0 * double(diff_bytes) / double(std::size_t(F) * HW * 3);
  return q;
}


std::filesystem::path find_vae_int8() {
  if (const std::string env = tela::os::env_var("H3_VAE_INT8"); !env.empty()) {
    if (std::filesystem::exists(env)) return env;
    throw check::Skip{"missing " + env};
  }
  return check::model("vae/minimax_h3_video_vae_int8_convrot.safetensors");
}

std::filesystem::path find_vae_fp16() {
  if (const std::string env = tela::os::env_var("H3_VAE_FP16"); !env.empty()) {
    if (std::filesystem::exists(env)) return env;
    return {};
  }
  const std::filesystem::path p = check::model("vae/minimax_h3_video_vae_fp16.safetensors");
  return std::filesystem::exists(p) ? p : std::filesystem::path{};
}

}  // namespace

int main() {
  return test_gpu::run("vae_decode", [] {
    {
      const auto ty = vae::split_tiles(1312, 32);
      const auto tx = vae::split_tiles(736, 32);
      check::require(ty.start == std::vector<int>({0, 208, 416, 624, 832, 1056}) &&
                         ty.overlap == std::vector<int>({48, 48, 48, 48, 32}),
                     "decode c092 Y tiling mismatch");
      check::require(tx.start == std::vector<int>({0, 160, 320, 480}) && tx.overlap == std::vector<int>({96, 96, 96}),
                     "decode c092 X tiling mismatch");
      check::require(vae::Decoder::output_frames(22) == 73 && vae::Decoder::output_frames(1) == 1,
                     "output_frames mismatch");
    }

    const std::filesystem::path ckpt = find_vae_int8();
    const Safetensors tile_ref(check::data("R3-VAE/references/tile-c092-int8.safetensors"));
    const Safetensors tile_oracle(check::data("R3-VAE/references/oracle-c092-int8-free.safetensors"));
    const Safetensors lat92(check::data("r3cap/crush-092mp/final_latent.safetensors"));
    const Safetensors lat05(check::data("r3cap/crush-05mp/final_latent.safetensors"));

    const auto z_h = check::read<__half>(tile_ref, "z");
    std::vector<float> z_f(z_h.size());
    for (std::size_t i = 0; i < z_h.size(); ++i) z_f[i] = __half2float(z_h[i]);
    const auto ob = check::read<float>(tile_oracle, "blocks");
    const auto op = check::read<float>(tile_oracle, "pixels");
    const auto rp_h = check::read<__half>(tile_ref, "pixels");
    std::vector<float> rp_f(rp_h.size());
    for (std::size_t i = 0; i < rp_h.size(); ++i) rp_f[i] = __half2float(rp_h[i]);
    const auto z92 = check::read<float>(lat92, "video");
    const auto z05 = check::read<float>(lat05, "video");
    const auto ref92_fp16 = read_npy_u8(check::data("R3-VAE/references/decode-c092-fp16.frames_u8.npy"), 73ULL * 1312 * 736 * 3);
    const auto ref92_int8 = read_npy_u8(check::data("R3-VAE/references/decode-c092-int8.frames_u8.npy"), 73ULL * 1312 * 736 * 3);
    const auto ref05_fp16 = read_npy_u8(check::data("R3-VAE/references/decode-c05-fp16.frames_u8.npy"), 73ULL * 960 * 544 * 3);
    const auto ref05_int8 = read_npy_u8(check::data("R3-VAE/references/decode-c05-int8.frames_u8.npy"), 73ULL * 960 * 544 * 3);

    auto run_mode = [&](const std::filesystem::path& model_path, vae::DecodePrecision prec, const char* tag,
                        double psnr_bar, double ssim_bar, double tile_rel_bar) {
      std::printf("\n=== Decoder [%s] ===\n", tag);
      auto dec = vae::Decoder::load(model_path, prec);
      const std::size_t sb = std::max(dec->scratch_bytes(22, 82, 46), dec->scratch_bytes(22, 60, 34));
      const std::size_t sb_60s = dec->scratch_bytes(360, 82, 46);
      std::printf("Decoder scratch (0.92 MP, budget=0): 3s=%.1f MiB  60s=%.1f MiB\n",
                  double(sb) / 1048576.0, double(sb_60s) / 1048576.0);
      check::require(sb_60s == dec->scratch_bytes(22, 82, 46),
                     std::string(tag) + ": default decode scratch_bytes grew with t");
      void* scratch = nullptr;
      CUDA_CHECK(cudaMalloc(&scratch, sb));
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));

      {
        const vae::DecodeTap tap = dec->decode_tile(z_f.data(), 7, 16, 16, scratch, sb, stream);
        const std::size_t row_elems = 1797ULL * 2048ULL;
        double worst_rel = 0;
        int worst_blk = -1;
        for (int l = 0; l < 36; ++l) {
          const Err eo = compare(tap.blocks.data() + l * row_elems, ob.data() + l * row_elems, row_elems);
          if (eo.rel_l2 > worst_rel) { worst_rel = eo.rel_l2; worst_blk = l; }
          if (l == 0 || l == 15 || l == 35) {
            const auto rb_h = check::read<__half>(tile_ref, "block" + std::to_string(l));
            std::vector<float> rb_f(rb_h.size());
            for (std::size_t i = 0; i < rb_h.size(); ++i) rb_f[i] = __half2float(rb_h[i]);
            const Err er = compare(tap.blocks.data() + l * row_elems, rb_f.data(), row_elems);
            const Err ref_o = compare(rb_f.data(), ob.data() + l * row_elems, row_elems);
            std::printf("tile block %2d: ours_vs_oracle=%.3e (ref_vs_oracle=%.3e)  ours_vs_ref=%.3e\n",
                        l, eo.rel_l2, ref_o.rel_l2, er.rel_l2);
          }
        }
        const Err ep_o = compare(tap.pixels.data(), op.data(), op.size());
        const Err ep_ref_o = compare(rp_f.data(), op.data(), op.size());
        const Err ep_r = compare(tap.pixels.data(), rp_f.data(), rp_f.size());
        std::printf("tile worst block=%d (rel_l2=%.3e)\n", worst_blk, worst_rel);
        std::printf("tile pixels  : ours_vs_oracle=%.3e (ref_vs_oracle=%.3e)  ours_vs_ref=%.3e  max_abs=%.3e\n",
                    ep_o.rel_l2, ep_ref_o.rel_l2, ep_r.rel_l2, ep_r.max_abs);
        check::require(ep_o.rel_l2 <= tile_rel_bar, std::string(tag) + " tile pixels error exceeds bar");
      }

      auto time_clip = [&](const std::vector<float>& z, int hl, int wl, std::vector<std::uint8_t>& frames,
                           double& med_ms, double& min_ms, double& max_ms) {
        frames = dec->decode(z.data(), 22, hl, wl, scratch, sb, stream);
        std::vector<double> ms;
        for (int r = 0; r < 3; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          frames = dec->decode(z.data(), 22, hl, wl, scratch, sb, stream);
          ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        med_ms = ms[1]; min_ms = ms.front(); max_ms = ms.back();
      };

      std::vector<std::uint8_t> f92, f05;
      double med92 = 0, min92 = 0, max92 = 0, med05 = 0, min05 = 0, max05 = 0;
      time_clip(z92, 82, 46, f92, med92, min92, max92);
      time_clip(z05, 60, 34, f05, med05, min05, max05);

      CUDA_CHECK(cudaStreamDestroy(stream));
      CUDA_CHECK(cudaFree(scratch));

      auto check_clip = [&](const char* label, const std::vector<std::uint8_t>& frames, int H, int W,
                            double med, double mn, double mx, const std::vector<std::uint8_t>& r_fp16,
                            const std::vector<std::uint8_t>& r_int8) {
        const Quality q_fp16 = compare_frames(frames.data(), r_fp16.data(), 73, H, W);
        const Quality q_int8 = compare_frames(frames.data(), r_int8.data(), 73, H, W);
        std::printf("[%s] 73x%dx%d  median=%.1f ms (min=%.1f, max=%.1f)\n", label, H, W, med, mn, mx);
        const double seam_ours = tela::test::seam_grad_ratio(frames.data(), 73, H, W);
        const double seam_ref = tela::test::seam_grad_ratio(r_fp16.data(), 73, H, W);
        std::printf("  vs FP16 ref: PSNR mean=%.2f dB (min=%.2f)  SSIM mean=%.5f (min=%.5f)  MAE=%.3f  max_u8_diff=%d  seam=%.4f (ref=%.4f)\n",
                    q_fp16.psnr_mean, q_fp16.psnr_min, q_fp16.ssim_mean, q_fp16.ssim_min, q_fp16.mae, q_fp16.max_diff,
                    seam_ours, seam_ref);
        std::printf("  vs INT8 ref: PSNR mean=%.2f dB (min=%.2f)  SSIM mean=%.5f (min=%.5f)  MAE=%.3f  max_u8_diff=%d  diff=%.2f%%\n",
                    q_int8.psnr_mean, q_int8.psnr_min, q_int8.ssim_mean, q_int8.ssim_min, q_int8.mae, q_int8.max_diff, q_int8.pct_diff);
        check::require(q_fp16.psnr_mean >= psnr_bar, std::string(tag) + " " + label + ": PSNR vs FP16 below bar");
        check::require(q_fp16.ssim_mean >= ssim_bar, std::string(tag) + " " + label + ": SSIM vs FP16 below bar");
        check::require(seam_ours <= seam_ref + 0.05, std::string(tag) + " " + label + ": tile seam discontinuity detected");
      };
      check_clip("c092", f92, 1312, 736, med92, min92, max92, ref92_fp16, ref92_int8);
      check_clip("c05", f05, 960, 544, med05, min05, max05, ref05_fp16, ref05_int8);

      dec->set_vram_budget(std::size_t(1024) << 20);
      const std::size_t low_sb = dec->scratch_bytes(22, 82, 46);
      const std::size_t low_sb_60s = dec->scratch_bytes(360, 82, 46);
      dec->set_vram_budget(std::size_t(600) << 20);
      const std::size_t tight_sb = dec->scratch_bytes(22, 82, 46);
      dec->set_vram_budget(std::size_t(1024) << 20);
      std::printf("  low-VRAM scratch (0.92 MP): budget=1024MiB -> %.1f MiB (60s=%.1f MiB), budget=600MiB -> %.1f MiB\n",
                  double(low_sb) / 1048576.0, double(low_sb_60s) / 1048576.0, double(tight_sb) / 1048576.0);
      check::require(low_sb <= (std::size_t(800) << 20), std::string(tag) + ": 1 GiB budget scratch exceeded 800 MiB");
      check::require(low_sb_60s == low_sb, std::string(tag) + ": low-VRAM 60s scratch grew with t");
      check::require(tight_sb <= (std::size_t(600) << 20), std::string(tag) + ": 600 MiB budget scratch exceeded 600 MiB");

      void* low_scratch = nullptr;
      CUDA_CHECK(cudaMalloc(&low_scratch, low_sb));
      cudaStream_t low_stream = nullptr;
      CUDA_CHECK(cudaStreamCreate(&low_stream));
      std::vector<std::uint8_t> f92_low = dec->decode(z92.data(), 22, 82, 46, low_scratch, low_sb, low_stream);
      const auto tl0 = std::chrono::steady_clock::now();
      f92_low = dec->decode(z92.data(), 22, 82, 46, low_scratch, low_sb, low_stream);
      const double low_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

      const Quality q_low_fp16 = compare_frames(f92_low.data(), ref92_fp16.data(), 73, 1312, 736);
      const Quality q_low_def = compare_frames(f92_low.data(), f92.data(), 73, 1312, 736);
      std::printf("[c092 low-VRAM %.1f MiB] %.1f ms  vs FP16: PSNR=%.2f dB SSIM=%.5f  vs default: max_u8_diff=%d diff=%.4f%%\n",
                  double(low_sb) / 1048576.0, low_ms, q_low_fp16.psnr_mean, q_low_fp16.ssim_mean,
                  q_low_def.max_diff, q_low_def.pct_diff);
      const Quality q_def_fp16 = compare_frames(f92.data(), ref92_fp16.data(), 73, 1312, 736);
      check::require(q_low_fp16.psnr_mean >= psnr_bar, std::string(tag) + " low-VRAM: PSNR vs FP16 below bar");
      check::require(q_low_fp16.ssim_mean >= ssim_bar, std::string(tag) + " low-VRAM: SSIM vs FP16 below bar");
      check::require(std::abs(q_low_fp16.psnr_mean - q_def_fp16.psnr_mean) < 0.005 &&
                         std::abs(q_low_fp16.ssim_mean - q_def_fp16.ssim_mean) < 1e-5 &&
                         q_low_def.max_diff <= 1 && q_low_def.pct_diff < 0.1,
                     std::string(tag) + " low-VRAM: PSNR/SSIM drifted from default");

      if (prec == vae::DecodePrecision::int4) {
        std::vector<float> z_long(std::size_t(24) * 360 * 16 * 16, 0.f);
        for (std::size_t i = 0; i < z_long.size(); ++i) z_long[i] = z92[i % z92.size()];
        const auto ts0 = std::chrono::steady_clock::now();
        const auto f_long = dec->decode(z_long.data(), 360, 16, 16, low_scratch, low_sb, low_stream);
        const double long_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        const int exp_f = vae::Decoder::output_frames(360);
        check::require(f_long.size() == std::size_t(exp_f) * 256 * 256 * 3, "60s decode output size mismatch");
        std::printf("[60s stress t=360 -> %d frames 256x256] %.1f ms inside %.1f MiB scratch (OK)\n",
                    exp_f, long_ms, double(low_sb) / 1048576.0);
      }

      CUDA_CHECK(cudaStreamDestroy(low_stream));
      CUDA_CHECK(cudaFree(low_scratch));
    };

    run_mode(ckpt, vae::DecodePrecision::int8, "int8", 44.0, 0.9950, 0.02);
    run_mode(ckpt, vae::DecodePrecision::int8_bf16, "int8:bf16", 54.0, 0.9990, 0.01);
    run_mode(ckpt, vae::DecodePrecision::int4, "int4", 38.0, 0.9800, 0.05);
    if (const std::filesystem::path fp16_ckpt = find_vae_fp16(); !fp16_ckpt.empty())
      run_mode(fp16_ckpt, vae::DecodePrecision::fp16, "fp16", 60.0, 0.9995, 0.01);
  });
}
