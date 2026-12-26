#include "common/gpu_support.h"
#include "core/check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/h3/image_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

struct Quality {
  double psnr = 0.0;
  double mae = 0.0;
  int max_diff = 0;
  double pct_diff = 0.0;
};

Quality compare_rgb(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double mse = 0.0, sad = 0.0;
  int md = 0;
  std::size_t dc = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int d = std::abs(int(a[i]) - int(b[i]));
    if (d > 0) ++dc;
    md = std::max(md, d);
    sad += double(d);
    mse += double(d * d);
  }
  mse /= double(n);
  return {
      .psnr = mse > 0.0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 99.0,
      .mae = sad / double(n),
      .max_diff = md,
      .pct_diff = 100.0 * double(dc) / double(n),
  };
}

struct Case {
  const char* name;
  const char* latent_file;
  const char* ref_official_png;
  const char* ref_ostris_png;
};

constexpr Case k_cases[] = {
    {"portrait_03_8mp", "latent_portrait_03_8mp.safetensors", "portrait_03_8mp__C_stock_image.png",
     "portrait_03_8mp__D_ostris_image.png"},
    {"dama_8mp", "latent_dama_8mp.safetensors", "dama_8mp__C_stock_image.png", "dama_8mp__D_ostris_image.png"},
    {"dama_16mp", "latent_dama_16mp.safetensors", "dama_16mp__C_stock_image.png", "dama_16mp__D_ostris_image.png"},
};

}  // namespace

int main() {
  return test_gpu::run("vae_image_decode", [] {

    const fs::path ab_dir = check::data("tmp/r11_degrid/ab_out");
    const fs::path official_vae = check::model("vae/minimax_h3_image_vae_fp16.safetensors");
    const fs::path ostris_vae = check::data("tmp/r11_degrid/ostris_h3_image_vae_fp16.safetensors");

    struct ModelSpec {
      const char* tag;
      fs::path path;
      bool is_ostris;
    };
    const ModelSpec models[] = {
        {"official_minimax", official_vae, false},
        {"ostris_image", ostris_vae, true},
    };

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    for (const ModelSpec& ms : models) {
      require(vae::ImageDecoder::is_image_vae_file(ms.path), ms.path.string() + ": is_image_vae_file failed");
      const auto t_load0 = std::chrono::steady_clock::now();
      auto dec = vae::ImageDecoder::load(ms.path);
      const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
      require(dec->num_layers() == 24 && dec->dim() == 1024, "unexpected ImageDecoder arch");
      std::printf("\n=== %s (%s, 24L x 1024d, loaded in %.1f ms) ===\n", ms.tag,
                  parse::utf8_from_path(ms.path.filename()).c_str(), load_ms);

      for (const Case& c : k_cases) {
        const Safetensors st(ab_dir / c.latent_file);
        const TensorView& tv = st.at("z");
        require(tv.shape.size() == 5 && tv.shape[0] == 1 && tv.shape[1] == 24 && tv.shape[2] == 1,
                std::string(c.name) + ": expected z [1, 24, 1, H_lat, W_lat]");
        const int h_lat = int(tv.shape[3]), w_lat = int(tv.shape[4]);
        const std::vector<float> z = check::read<float>(st, "z");

        const std::size_t sb = dec->scratch_bytes(h_lat, w_lat);
        void* scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&scratch, sb));

        std::vector<std::uint8_t> rgb = dec->decode(z.data(), h_lat, w_lat, scratch, sb, stream);
        const auto t0 = std::chrono::steady_clock::now();
        rgb = dec->decode(z.data(), h_lat, w_lat, scratch, sb, stream);
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CUDA_CHECK(cudaFree(scratch));

        const fs::path ref_png = ab_dir / (ms.is_ostris ? c.ref_ostris_png : c.ref_official_png);
        const engine::Picture ref = engine::read_picture(ref_png);
        require(ref.width == w_lat * 16 && ref.height == h_lat * 16, std::string(c.name) + ": ref size mismatch");
        require(rgb.size() == ref.rgb.size(), std::string(c.name) + ": rgb byte size mismatch");

        const Quality q = compare_rgb(rgb.data(), ref.rgb.data(), rgb.size());
        std::printf("  %-14s (%4dx%-4d) | scratch=%6.1f MiB | decode=%6.1f ms | PSNR=%.2f dB | MAE=%.4f | max_u8=%d | diff=%.2f%%\n",
                    c.name, ref.width, ref.height, double(sb) / 1048576.0, dec_ms, q.psnr, q.mae, q.max_diff, q.pct_diff);
        require(q.psnr >= 45.0, std::string(ms.tag) + " " + c.name + ": PSNR below 45 dB gate");

        if (std::string(c.name) == "dama_8mp" && !ms.is_ostris) {
          dec->set_vram_budget(std::size_t(600) << 20);
          const std::size_t low_sb = dec->scratch_bytes(h_lat, w_lat);
          require(low_sb <= (std::size_t(500) << 20), "low-VRAM scratch exceeded 500 MiB");
          void* low_scratch = nullptr;
          CUDA_CHECK(cudaMalloc(&low_scratch, low_sb));
          const auto t_low0 = std::chrono::steady_clock::now();
          const std::vector<std::uint8_t> rgb_low = dec->decode(z.data(), h_lat, w_lat, low_scratch, low_sb, stream);
          const double low_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_low0).count();
          CUDA_CHECK(cudaFree(low_scratch));
          dec->set_vram_budget(0);
          const Quality q_low = compare_rgb(rgb_low.data(), rgb.data(), rgb.size());
          std::printf("  %-14s [ring %.1f MiB] | decode=%6.1f ms | vs resident: PSNR=%.2f dB max_u8=%d diff=%.4f%%\n",
                      c.name, double(low_sb) / 1048576.0, low_ms, q_low.psnr, q_low.max_diff, q_low.pct_diff);
          require(q_low.psnr >= 60.0 && q_low.pct_diff < 0.1, "low-VRAM ring streaming drifted from resident mode");
        }
      }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
