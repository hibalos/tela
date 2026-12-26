#include "common/test_support.h"
#include "core/bf16.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace te = tela::text_encoder;
namespace fs = std::filesystem;

struct CosineStats {
  double global_cos = 0.0;
  double min_row_cos = 1.0;
  double median_row_cos = 0.0;
  double rel_l2 = 0.0;
  double rms_ratio = 1.0;
};

CosineStats compare_states(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  constexpr int k_hidden = te::Config::qwen3vl_32b().hidden;
  check::require(a.size() == b.size() && (a.size() % k_hidden) == 0, "hidden state shape mismatch");
  const std::size_t rows = a.size() / k_hidden;
  double g_dot = 0.0, g_na = 0.0, g_nb = 0.0, g_err = 0.0;
  std::vector<double> rcos;
  rcos.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < k_hidden; ++c) {
      const double x = bf16::to_f32(a[r * k_hidden + c]);
      const double y = bf16::to_f32(b[r * k_hidden + c]);
      dot += x * y;
      na += x * x;
      nb += y * y;
      g_err += (x - y) * (x - y);
    }
    g_dot += dot;
    g_na += na;
    g_nb += nb;
    rcos.push_back(dot / std::sqrt(std::max(na * nb, 1e-30)));
  }
  std::sort(rcos.begin(), rcos.end());
  return {
      .global_cos = g_dot / std::sqrt(std::max(g_na * g_nb, 1e-30)),
      .min_row_cos = rcos.empty() ? 1.0 : rcos.front(),
      .median_row_cos = rcos.empty() ? 1.0 : rcos[rcos.size() / 2],
      .rel_l2 = std::sqrt(g_err / std::max(g_nb, 1e-30)),
      .rms_ratio = std::sqrt(g_na / std::max(g_nb, 1e-30)),
  };
}

fs::path env_path(const char* name, const fs::path& fallback) {
  if (const char* v = std::getenv(name); v && *v) return fs::path(v);
  return fallback;
}

}

int main() {
  const fs::path models_root = check::models_dir();
  const fs::path int8_path =
      env_path("H3_TE_INT8", models_root / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
  const fs::path nvfp4_path =
      env_path("H3_TE_NVFP4", models_root / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4.safetensors");
  const fs::path tok_dir = env_path("H3_TE_TOKENIZER", check::repo("native/assets/qwen2-tokenizer"));

  if (!fs::is_regular_file(int8_path) || !fs::is_regular_file(nvfp4_path)) {
    std::printf("SKIP: missing INT8 (%s) or NVFP4 (%s) Qwen3-VL checkpoint\n",
                int8_path.string().c_str(), nvfp4_path.string().c_str());
    return 77;
  }

  return test_gpu::run("text_encoder_nvfp4_parity", [&] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const std::vector<te::Clip> clips = {
        {.prompt = "A cinematic wide shot of a misty cyberpunk alleyway at night, neon reflections rippling across wet cobblestone streets as a lone courier walks past glowing ramen stalls, warm steam rising into the rain.",
         .standalone_audio_count = 1},
        {.prompt = "Close-up studio portrait of an elderly clockmaker adjusting tiny brass gears with jeweler tweezers under warm tungsten lamplight, shallow depth of field, crisp mechanical ticking audio.",
         .standalone_audio_count = 1},
        {.prompt = "An aerial drone shot gliding over sunlit alpine glaciers and turquoise glacial lakes at dawn, subtle wind gusts and distant ice creaking.",
         .standalone_audio_count = 0},
    };

    const double int8_gb = double(fs::file_size(int8_path)) / 1e9;
    const double nvfp4_gb = double(fs::file_size(nvfp4_path)) / 1e9;
    std::printf("Checkpoints: INT8=%.2f GB | NVFP4=%.2f GB (%.1f%% reduction)\n",
                int8_gb, nvfp4_gb, 100.0 * (1.0 - nvfp4_gb / int8_gb));
    check::require(nvfp4_gb <= 18.0, "NVFP4 checkpoint exceeds 18 GB target");

    std::vector<te::Prompt> oracle_prompts;
    {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_i8 = te::open(
          int8_path, tok_dir,
          te::OpenOptions{.precision = te::WeightPrecision::int8, .added_tokens = model::prompt_format::added_tokens()});
      const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("INT8 load: %.2f s\n", load_s);
      for (const te::Clip& clip : clips) {
        auto batch = model::prompt_format::encode(*enc_i8, std::span<const te::Picture>{}, std::span(&clip, 1),
                                                  std::nullopt, stream, false);
        oracle_prompts.push_back(std::move(batch.prompts[0]));
      }
    }

    const bool has_fp4 = gpu::read(0).has_fp4;
    if (has_fp4) {
      for (const te::WeightPrecision prec : {te::WeightPrecision::nvfp4, te::WeightPrecision::nvfp4a8}) {
        const char* pname = prec == te::WeightPrecision::nvfp4a8 ? "native_nvfp4a8" : "native_nvfp4";
        const auto t0 = std::chrono::steady_clock::now();
        auto enc_fp4 = te::open(
            nvfp4_path, tok_dir,
            te::OpenOptions{.precision = prec, .added_tokens = model::prompt_format::added_tokens()});
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t i = 0; i < clips.size(); ++i) {
          auto batch = model::prompt_format::encode(*enc_fp4, std::span<const te::Picture>{}, std::span(&clips[i], 1),
                                                    std::nullopt, stream, false);
          const CosineStats st = compare_states(batch.prompts[0].states, oracle_prompts[i].states);
          std::printf("  mode=%-14s prompt=%zu rows=%zu global_cos=%.6f rel_l2=%.4f rms_ratio=%.4f load_s=%.2f\n",
                      pname, i, batch.prompts[0].tags.size(), st.global_cos, st.rel_l2, st.rms_ratio, load_s);
          const double cos_bar = prec == te::WeightPrecision::nvfp4a8 ? 0.998 : 0.990;
          const double rel_bar = prec == te::WeightPrecision::nvfp4a8 ? 0.08 : 0.16;
          check::require(st.global_cos >= cos_bar && st.rel_l2 <= rel_bar &&
                             st.rms_ratio >= 0.95 && st.rms_ratio <= 1.05,
                         std::string(pname) + " prompt " + std::to_string(i) + " failed NVFP4 parity bar");
        }
      }
    }

    struct Mode {
      const char* name;
      linear::Path proj;
      linear::Path down;
      double cos_bar;
      double rel_bar;
    };
    const Mode modes[3] = {
        {"w4a4_all", linear::Path::base, linear::Path::base, 0.990, 0.16},
        {"w4a4_down_w4a8", linear::Path::base, linear::Path::w4a8, 0.994, 0.12},
        {"w4a8_all", linear::Path::w4a8, linear::Path::w4a8, 0.998, 0.08},
    };

    for (const Mode& m : modes) {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_fp4 =
          te::detail::open_nvfp4_emulated(nvfp4_path, tok_dir, m.proj, m.down, model::prompt_format::added_tokens());
      const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double mode_min_cos = 1.0;
      double mode_mean_cos = 0.0;
      double mode_max_rel = 0.0;
      for (std::size_t i = 0; i < clips.size(); ++i) {
        const auto te0 = std::chrono::steady_clock::now();
        auto batch = model::prompt_format::encode(*enc_fp4, std::span<const te::Picture>{}, std::span(&clips[i], 1),
                                                  std::nullopt, stream, false);
        const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        const CosineStats st = compare_states(batch.prompts[0].states, oracle_prompts[i].states);
        mode_min_cos = std::min(mode_min_cos, st.global_cos);
        mode_mean_cos += st.global_cos / double(clips.size());
        mode_max_rel = std::max(mode_max_rel, st.rel_l2);
        std::printf("  mode=%-14s prompt=%zu rows=%zu global_cos=%.6f med_row_cos=%.6f min_row_cos=%.6f rel_l2=%.4f rms_ratio=%.4f load_s=%.2f enc_s=%.2f\n",
                    m.name, i, batch.prompts[0].tags.size(), st.global_cos, st.median_row_cos, st.min_row_cos,
                    st.rel_l2, st.rms_ratio, load_s, enc_s);
        check::require(st.rms_ratio >= 0.95 && st.rms_ratio <= 1.05,
                       std::string(m.name) + ": rms_ratio out of [0.95, 1.05]");
      }
      std::printf("SUMMARY mode=%-14s mean_cos=%.6f min_cos=%.6f max_rel_l2=%.4f load_s=%.2f\n",
                  m.name, mode_mean_cos, mode_min_cos, mode_max_rel, load_s);
      check::require(mode_min_cos >= m.cos_bar && mode_max_rel <= m.rel_bar,
                     std::string(m.name) + ": NVFP4 Qwen3-VL 32B hidden-state parity failed");
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
