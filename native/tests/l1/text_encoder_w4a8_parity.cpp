#include "common/test_kernels.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/common/hessian.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "common/gpu_support.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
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
  std::size_t non_finite = 0;
};

CosineStats compare_states(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  constexpr int k_hidden = te::Config::qwen3vl_32b().hidden;
  check::require(a.size() == b.size() && (a.size() % k_hidden) == 0, "hidden state shape mismatch");
  const std::size_t rows = a.size() / k_hidden;
  double g_dot = 0.0, g_na = 0.0, g_nb = 0.0, g_err = 0.0;
  std::size_t bad = 0;
  std::vector<double> rcos;
  rcos.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < k_hidden; ++c) {
      const float xf = float(a[r * k_hidden + c]);
      const float yf = float(b[r * k_hidden + c]);
      if (!std::isfinite(xf) || !std::isfinite(yf)) {
        ++bad;
        continue;
      }
      const double x = double(xf), y = double(yf);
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
      .non_finite = bad,
  };
}

fs::path env_path(const char* name, const fs::path& fallback) {
  if (const char* v = std::getenv(name); v && *v) return fs::path(v);
  return fallback;
}

std::vector<std::uint8_t> make_synthetic_sheet(int h, int w, std::uint32_t seed) {
  std::vector<std::uint8_t> rgb(std::size_t(h) * w * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const float fy = float(y) / float(std::max(h - 1, 1));
      const float fx = float(x) / float(std::max(w - 1, 1));
      const float wave = 0.5f + 0.5f * std::sin(fx * 12.f + float(seed)) * std::cos(fy * 9.f - float(seed));
      const std::size_t idx = (std::size_t(y) * w + x) * 3;
      rgb[idx + 0] = static_cast<std::uint8_t>(std::clamp(int(255.f * (0.2f + 0.7f * fx * wave)), 0, 255));
      rgb[idx + 1] = static_cast<std::uint8_t>(std::clamp(int(255.f * (0.15f + 0.75f * fy)), 0, 255));
      rgb[idx + 2] = static_cast<std::uint8_t>(std::clamp(int(255.f * (0.8f - 0.6f * wave)), 0, 255));
    }
  }
  return rgb;
}

std::vector<te::Clip> eval_clips() {
  return {
      {.prompt = "A cinematic wide shot of a misty cyberpunk alleyway at night, neon reflections rippling across wet cobblestone streets as a lone courier walks past glowing ramen stalls, warm steam rising into the rain.",
       .standalone_audio_count = 1},
      {.prompt = "Close-up studio portrait of an elderly clockmaker adjusting tiny brass gears with jeweler tweezers under warm tungsten lamplight, shallow depth of field, crisp mechanical ticking audio.",
       .standalone_audio_count = 1},
      {.prompt = "An aerial drone shot gliding over sunlit alpine glaciers and turquoise glacial lakes at dawn, subtle wind gusts and distant ice creaking.",
       .standalone_audio_count = 0},
  };
}

std::vector<te::Clip> calib_clips() {
  return {
      {.prompt = "A sun-drenched Italian piazza in late afternoon, limestone arches casting long amber shadows while a violinist plays beside a stone fountain and pigeons flutter upward.",
       .standalone_audio_count = 1},
      {.prompt = "Macro photograph of morning dew droplets clinging to a vibrant emerald fern leaf in a misty Pacific Northwest rainforest, soft diffused sunlight.",
       .standalone_audio_count = 0},
      {.prompt = "An astronaut floating inside an orbital cupola looking down at swirling white storm bands over the deep sapphire Pacific Ocean, quiet hum of life support fans.",
       .standalone_audio_count = 1},
      {.prompt = "Editorial fashion portrait of a woman wearing an emerald wool trench coat standing on a windy concrete rooftop against overcast skies, 85mm medium format film grain.",
       .standalone_audio_count = 0},
      {.prompt = "Slow tracking shot through a bustling Tokyo fish market at 5 AM, vendors shouting over crushed ice trays, fluorescent reflections on wet tiled floors.",
       .standalone_audio_count = 1},
      {.prompt = "Minimalist Scandinavian living room with pale oak floors, linen sofa, ceramic vase holding dried eucalyptus, crisp winter morning sun streaming through tall windows.",
       .standalone_audio_count = 0},
      {.prompt = "A vintage red steam locomotive thundering across a stone viaduct in the Scottish Highlands, thick white plumes trailing into misty heather hills, rhythmic chugging and whistle.",
       .standalone_audio_count = 1},
      {.prompt = "High-speed sports photography of a surfer carving inside a glassy turquoise barrel wave at sunset, golden spray backlit against a coral sky.",
       .standalone_audio_count = 0},
      {.prompt = "Warm candlelit interior of a medieval library, towering leather-bound shelves, dust motes drifting through stained glass rays, gentle page turns and fireplace crackle.",
       .standalone_audio_count = 1},
      {.prompt = "Clean product studio shot of a brushed titanium chronograph watch resting on dark volcanic basalt with subtle rim lighting and crisp specular reflections.",
       .standalone_audio_count = 0},
      {.prompt = "A lone samurai standing motionless in a bamboo grove as autumn leaves spiral through golden fog, distant wooden flute and rustling stalks.",
       .standalone_audio_count = 1},
      {.prompt = "Architectural photograph of a brutalist concrete museum cantilevered over a calm reflecting pool at blue hour, warm interior gallery lights glowing.",
       .standalone_audio_count = 0},
      {.prompt = "Handheld documentary footage of a potter shaping wet stoneware clay on a spinning wheel in a sunlit Kyoto workshop, water splashing softly.",
       .standalone_audio_count = 1},
      {.prompt = "Dramatic chiaroscuro still life of cut pomegranates, tarnished silver goblets, and dark velvet drapery lit from a single high window.",
       .standalone_audio_count = 0},
      {.prompt = "Underwater tracking shot following a school of shimmering silver mackerel parting around a coral reef wall, sunbeams dancing through turquoise water.",
       .standalone_audio_count = 1},
      {.prompt = "Low-angle wide shot of a dusty 1970s muscle car idling at a neon desert motel sign at twilight, crickets chirping and low V8 rumble.",
       .standalone_audio_count = 1},
      {.prompt = "Aerial top-down view of terraced emerald rice paddies reflecting pink sunrise clouds in Bali, delicate morning mist drifting between ridges.",
       .standalone_audio_count = 0},
      {.prompt = "Intimate jazz club stage bathed in smoky indigo spotlight, a saxophonist leaning into a brass bell while an upright bassist plucks a walking line.",
       .standalone_audio_count = 1},
      {.prompt = "Crisp scientific macro of hexagonal snowflakes resting on dark wool fabric, delicate crystalline branches glowing in cold blue twilight.",
       .standalone_audio_count = 0},
      {.prompt = "Long tracking shot down an empty grand central concourse at midnight, polished marble echoing footsteps under towering arched windows.",
       .standalone_audio_count = 1},
  };
}

bool load_ppm_rgb(const fs::path& path, int& w, int& h, std::vector<std::uint8_t>& rgb) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string magic;
  int maxv = 0;
  if (!(in >> magic >> w >> h >> maxv) || magic != "P6" || maxv != 255 || w <= 0 || h <= 0) return false;
  (void)in.get();
  rgb.resize(std::size_t(w) * h * 3);
  in.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  return static_cast<std::size_t>(in.gcount()) == rgb.size();
}

struct CalibCaptureCtx {
  static constexpr const char* k_projs[4] = {
      "self_attn.qkv_proj",
      "self_attn.o_proj",
      "mlp.gate_up_proj",
      "mlp.down_proj",
  };
  static constexpr te::Config k_cfg = te::Config::qwen3vl_32b();
  static constexpr int k_cols[4] = {k_cfg.hidden, k_cfg.q_dim(), k_cfg.hidden, k_cfg.ffn};

  Arena sum_sq_arena;
  double* d_sum_sq[k_cfg.layers][4] = {};
  std::uint64_t row_counts[k_cfg.layers][4] = {};
  std::unique_ptr<model::hessian::Capture> hess_cap;
  bool capture_hess = false;

  explicit CalibCaptureCtx(const fs::path& hess_dir, bool want_hess) : capture_hess(want_hess) {
    std::size_t total_doubles = 0;
    for (int l = 0; l < k_cfg.layers; ++l)
      for (int p = 0; p < 4; ++p) total_doubles += static_cast<std::size_t>(k_cols[p]);
    sum_sq_arena.resize(total_doubles * sizeof(double));
    CUDA_CHECK(cudaMemset(sum_sq_arena.at(0), 0, total_doubles * sizeof(double)));
    auto* cur = reinterpret_cast<double*>(sum_sq_arena.at(0));
    for (int l = 0; l < k_cfg.layers; ++l) {
      for (int p = 0; p < 4; ++p) {
        d_sum_sq[l][p] = cur;
        cur += k_cols[p];
      }
    }
    if (capture_hess) {
      model::hessian::CaptureConfig cfg;
      cfg.out_dir = hess_dir;
      cfg.group_names = {"all"};
      cfg.reservoir_tokens = 0;
      cfg.save_safetensors = false;
      cfg.layers.reserve(std::size_t(k_cfg.layers) * 3);
      for (int l = 0; l < k_cfg.layers; ++l) {
        const std::string pfx = "model.layers." + std::to_string(l) + ".";
        for (int p = 0; p < 3; ++p) cfg.layers.push_back({pfx + k_projs[p], l, k_cols[p]});
      }
      hess_cap = std::make_unique<model::hessian::Capture>(cfg);
    }
  }

  static void on_observe(void* ctx_ptr, int layer, int proj_idx, const __nv_bfloat16* x, int rows, int cols,
                         cudaStream_t stream) {
    auto* self = static_cast<CalibCaptureCtx*>(ctx_ptr);
    test_kernels::accumulate_col_sq_bf16(x, rows, cols, self->d_sum_sq[layer][proj_idx], stream);
    self->row_counts[layer][proj_idx] += static_cast<std::uint64_t>(rows);
    if (self->hess_cap && proj_idx < 3) {
      const model::hessian::GroupSpan span{0, rows, 0};
      self->hess_cap->record_spans(layer * 3 + proj_idx, x, rows, 0, std::span(&span, 1), stream);
    }
  }

  void save_act_scales(const fs::path& out_path, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::vector<__nv_bfloat16>> bufs;
    std::vector<std::pair<std::string, TensorView>> views;
    bufs.reserve(std::size_t(k_cfg.layers) * 4);
    views.reserve(std::size_t(k_cfg.layers) * 4);
    std::vector<double> host_sq;
    for (int l = 0; l < k_cfg.layers; ++l) {
      const std::string pfx = "model.layers." + std::to_string(l) + ".";
      for (int p = 0; p < 4; ++p) {
        const int cols = k_cols[p];
        host_sq.resize(static_cast<std::size_t>(cols));
        CUDA_CHECK(cudaMemcpy(host_sq.data(), d_sum_sq[l][p], static_cast<std::size_t>(cols) * sizeof(double),
                              cudaMemcpyDeviceToHost));
        const double denom = std::max(double(row_counts[l][p]), 1.0);
        std::vector<__nv_bfloat16> rms(static_cast<std::size_t>(cols));
        for (int c = 0; c < cols; ++c) {
          const float r = static_cast<float>(std::sqrt(std::max(host_sq[static_cast<std::size_t>(c)] / denom, 1e-12)));
          rms[static_cast<std::size_t>(c)] = __float2bfloat16_rn(r);
        }
        bufs.push_back(std::move(rms));
        views.push_back({pfx + k_projs[p],
                         {Dtype::bf16, {cols}, reinterpret_cast<const std::byte*>(bufs.back().data()),
                          bufs.back().size() * sizeof(__nv_bfloat16)}});
      }
    }
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"model", "qwen3vl_32b"},
        {"stat", "rms"},
        {"tokens", std::to_string(row_counts[0][0])},
    };
    write_safetensors(out_path, views, meta);
    if (hess_cap) hess_cap->finalize();
  }
};

void run_capture(const fs::path& int8_path, const fs::path& tok_dir, const fs::path& out_dir, bool want_hess,
                 cudaStream_t stream) {
  fs::create_directories(out_dir);
  const auto t0 = std::chrono::steady_clock::now();
  auto enc = te::open(
      int8_path, tok_dir,
      te::OpenOptions{.precision = te::WeightPrecision::int8, .added_tokens = model::prompt_format::added_tokens()});
  CalibCaptureCtx cap(out_dir / "hessians", want_hess);
  te::detail::set_act_observer(*enc, {&CalibCaptureCtx::on_observe, &cap});

  const auto clips = calib_clips();
  for (std::size_t i = 0; i < clips.size(); ++i) {
    (void)model::prompt_format::encode(*enc, std::span<const te::Picture>{}, std::span(&clips[i], 1), std::nullopt,
                                       stream, false);
  }
  const char* ppm_dir_env = std::getenv("H3_TE_CALIB_PPM_DIR");
  bool used_real_imgs = false;
  if (ppm_dir_env && *ppm_dir_env && fs::is_directory(ppm_dir_env)) {
    std::vector<fs::path> ppms;
    for (const auto& entry : fs::directory_iterator(ppm_dir_env)) {
      if (entry.path().extension() == ".ppm") ppms.push_back(entry.path());
    }
    std::sort(ppms.begin(), ppms.end());
    const std::vector<std::string> mm_prompts = {
        "Keep the exact subject and lighting from <Picture 1> as the camera slowly orbits around in warm dusk light.",
        "A crisp editorial still preserving the color palette and textures of <Picture 1> under overcast studio light.",
        "Wide cinematic tracking shot continuing the environment and atmosphere of <Picture 1> with ambient outdoor sound.",
        "Close-up product film highlighting the surface materials and reflections seen in <Picture 1>.",
    };
    for (std::size_t i = 0; i < ppms.size(); ++i) {
      int w = 0, h = 0;
      std::vector<std::uint8_t> rgb;
      if (!load_ppm_rgb(ppms[i], w, h, rgb)) continue;
      const te::Picture sheet{rgb.data(), h, w, {}};
      const te::Clip mm{.prompt = mm_prompts[i % mm_prompts.size()], .standalone_audio_count = (i % 2 == 0) ? 1 : 0};
      (void)model::prompt_format::encode(*enc, sheet, std::span(&mm, 1), std::nullopt, stream, false);
      used_real_imgs = true;
    }
  }
  if (!used_real_imgs) {
    const std::vector<std::uint8_t> img1 = make_synthetic_sheet(384, 512, 1);
    const std::vector<std::uint8_t> img2 = make_synthetic_sheet(512, 384, 2);
    const te::Picture sheet1{img1.data(), 384, 512, {}};
    const te::Picture sheet2{img2.data(), 512, 384, {}};
    const te::Clip mm1{
        .prompt = "Keep the exact subject and lighting from <Picture 1> as the camera slowly orbits around in warm dusk light.",
        .standalone_audio_count = 1};
    const te::Clip mm2{
        .prompt = "A crisp editorial still preserving the color palette and textures of <Picture 1> under overcast studio light.",
        .standalone_audio_count = 0};
    (void)model::prompt_format::encode(*enc, sheet1, std::span(&mm1, 1), std::nullopt, stream, false);
    (void)model::prompt_format::encode(*enc, sheet2, std::span(&mm2, 1), std::nullopt, stream, false);
  }

  const fs::path scales_path = out_dir / "qwen3vl-act-scales.safetensors";
  cap.save_act_scales(scales_path, stream);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("CAPTURED calib stats: tokens=%llu scales=%s hess=%s elapsed=%.2f s\n",
              static_cast<unsigned long long>(cap.row_counts[0][0]), scales_path.string().c_str(), want_hess ? "on" : "off", sec);
}

struct EvalResult {
  double mean_global_cos = 0.0;
  double min_global_cos = 1.0;
  double mean_med_row_cos = 0.0;
  double min_row_cos = 1.0;
  double mean_rel_l2 = 0.0;
  double vision_global_cos = 0.0;
  double vision_med_row_cos = 0.0;
  double vision_rel_l2 = 0.0;
  std::size_t non_finite = 0;
  double load_s = 0.0;
  double mean_enc_s = 0.0;
};

EvalResult evaluate_checkpoint(const fs::path& ckpt_path, const fs::path& tok_dir,
                               const std::vector<te::Clip>& clips, const std::vector<te::Prompt>& oracle_text,
                               const te::Picture& eval_sheet, const te::Clip& eval_mm_clip,
                               const te::Prompt& oracle_mm, cudaStream_t stream) {
  EvalResult r;
  const auto t0 = std::chrono::steady_clock::now();
  auto enc = te::open(
      ckpt_path, tok_dir,
      te::OpenOptions{.precision = te::WeightPrecision::w4a8, .added_tokens = model::prompt_format::added_tokens()});
  r.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  for (std::size_t i = 0; i < clips.size(); ++i) {
    const auto te0 = std::chrono::steady_clock::now();
    auto batch = model::prompt_format::encode(*enc, std::span<const te::Picture>{}, std::span(&clips[i], 1),
                                              std::nullopt, stream, false);
    const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
    const CosineStats st = compare_states(batch.prompts[0].states, oracle_text[i].states);
    r.mean_global_cos += st.global_cos / double(clips.size());
    r.min_global_cos = std::min(r.min_global_cos, st.global_cos);
    r.mean_med_row_cos += st.median_row_cos / double(clips.size());
    r.min_row_cos = std::min(r.min_row_cos, st.min_row_cos);
    r.mean_rel_l2 += st.rel_l2 / double(clips.size());
    r.non_finite += st.non_finite;
    r.mean_enc_s += enc_s / double(clips.size());
    std::printf("    prompt=%zu rows=%zu global_cos=%.6f med_row_cos=%.6f min_row_cos=%.6f rel_l2=%.4f enc_s=%.2f\n",
                i, batch.prompts[0].tags.size(), st.global_cos, st.median_row_cos, st.min_row_cos, st.rel_l2, enc_s);
  }
  {
    auto batch = model::prompt_format::encode(*enc, eval_sheet, std::span(&eval_mm_clip, 1), std::nullopt, stream, false);
    const CosineStats st = compare_states(batch.prompts[0].states, oracle_mm.states);
    r.vision_global_cos = st.global_cos;
    r.vision_med_row_cos = st.median_row_cos;
    r.vision_rel_l2 = st.rel_l2;
    r.non_finite += st.non_finite;
    std::printf("    vision_eval rows=%zu global_cos=%.6f med_row_cos=%.6f min_row_cos=%.6f rel_l2=%.4f\n",
                batch.prompts[0].tags.size(), st.global_cos, st.median_row_cos, st.min_row_cos, st.rel_l2);
  }
  return r;
}

}

int main() {
  const fs::path models_root = check::models_dir();
  const fs::path int8_path =
      env_path("H3_TE_INT8", models_root / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
  const fs::path int4_path =
      env_path("H3_TE_INT4", models_root / "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors");
  const fs::path tok_dir = env_path("H3_TE_TOKENIZER", check::repo("native/assets/qwen2-tokenizer"));

  const char* capture_dir = std::getenv("H3_TE_CAPTURE_CALIB");
  const char* ablation_dir = std::getenv("H3_TE_ABLATION_DIR");
  if (!fs::is_regular_file(int8_path)) {
    std::printf("SKIP: missing INT8 Qwen3-VL checkpoint (%s)\n", int8_path.string().c_str());
    return 77;
  }
  if (!capture_dir && !ablation_dir && !fs::is_regular_file(int4_path)) {
    std::printf("SKIP: missing W4A8 INT4 Qwen3-VL checkpoint (%s)\n", int4_path.string().c_str());
    return 77;
  }

  return test_gpu::run("text_encoder_w4a8_parity", [&] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    if (capture_dir && *capture_dir) {
      const bool want_hess = std::getenv("H3_TE_CAPTURE_HESS") != nullptr;
      run_capture(int8_path, tok_dir, fs::path(capture_dir), want_hess, stream);
      CUDA_CHECK(cudaStreamDestroy(stream));
      return;
    }

    const auto clips = eval_clips();
    int eval_w = 512, eval_h = 384;
    std::vector<std::uint8_t> eval_img;
    if (const char* eval_ppm = std::getenv("H3_TE_EVAL_PPM"); !eval_ppm || !*eval_ppm || !load_ppm_rgb(eval_ppm, eval_w, eval_h, eval_img)) {
      eval_w = 512;
      eval_h = 384;
      eval_img = make_synthetic_sheet(eval_h, eval_w, 99);
    }
    const te::Picture eval_sheet{eval_img.data(), eval_h, eval_w, {}};
    const te::Clip eval_mm_clip{
        .prompt = "A moody close-up portrait retaining the details of <Picture 1> in soft twilight rain.",
        .standalone_audio_count = 1};

    std::vector<te::Prompt> oracle_text;
    te::Prompt oracle_mm;
    {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_i8 = te::open(
          int8_path, tok_dir,
          te::OpenOptions{.precision = te::WeightPrecision::int8, .added_tokens = model::prompt_format::added_tokens()});
      const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double sum_enc = 0.0;
      for (const te::Clip& clip : clips) {
        const auto te0 = std::chrono::steady_clock::now();
        auto batch = model::prompt_format::encode(*enc_i8, std::span<const te::Picture>{}, std::span(&clip, 1),
                                                  std::nullopt, stream, false);
        sum_enc += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        oracle_text.push_back(std::move(batch.prompts[0]));
      }
      auto mm_batch =
          model::prompt_format::encode(*enc_i8, eval_sheet, std::span(&eval_mm_clip, 1), std::nullopt, stream, false);
      oracle_mm = std::move(mm_batch.prompts[0]);
      std::printf("ORACLE INT8: size=%.2f GB load_s=%.2f mean_enc_s=%.2f\n",
                  double(fs::file_size(int8_path)) / 1e9, load_s, sum_enc / double(clips.size()));
    }

    if (ablation_dir && *ablation_dir) {
      const fs::path dir(ablation_dir);
      fs::create_directories(dir);
      const fs::path scales_path = env_path("H3_TE_ACT_SCALES", dir / "qwen3vl-act-scales.safetensors");
      const fs::path hess_dir = env_path("H3_TE_HESS_DIR", dir / "hessians");
      const bool have_scales = fs::is_regular_file(scales_path);
      const bool have_hess = fs::is_regular_file(hess_dir / "manifest.json");

      struct Cand {
        const char* name;
        te::W4A8ExportOptions opts;
      };
      std::vector<Cand> cands;
      cands.push_back({"datafree_g256_r0", {.group_size = 256, .rank = 0, .iters = 0, .diag_gptq = false, .use_smooth = false}});
      cands.push_back({"datafree_g128_r0", {.group_size = 128, .rank = 0, .iters = 0, .diag_gptq = false, .use_smooth = false}});
      cands.push_back({"datafree_g256_r32", {.group_size = 256, .rank = 32, .iters = 3, .diag_gptq = false, .use_smooth = false}});
      if (have_scales) {
        cands.push_back({"smooth_g256_r0_dgptq",
                         {.group_size = 256, .rank = 0, .smooth_alpha = 0.5f, .iters = 0, .diag_gptq = true,
                          .use_smooth = true, .act_scales = scales_path}});
        cands.push_back({"smooth_g128_r0_clip",
                         {.group_size = 128, .rank = 0, .smooth_alpha = 0.5f, .iters = 0, .diag_gptq = false,
                          .use_smooth = true, .act_scales = scales_path}});
        cands.push_back({"smooth_g256_r32_dgptq",
                         {.group_size = 256, .rank = 32, .smooth_alpha = 0.5f, .iters = 3, .diag_gptq = true,
                          .use_smooth = true, .act_scales = scales_path}});
        cands.push_back({"smooth_g128_r32_clip",
                         {.group_size = 128, .rank = 32, .smooth_alpha = 0.5f, .iters = 3, .diag_gptq = false,
                          .use_smooth = true, .act_scales = scales_path}});
      }
      if (have_scales && have_hess) {
        cands.push_back({"hess_g256_r32",
                         {.group_size = 256, .rank = 32, .smooth_alpha = 0.5f, .iters = 3, .diag_gptq = true,
                          .use_smooth = true, .act_scales = scales_path, .hessians_dir = hess_dir}});
        cands.push_back({"hess_g128_r32",
                         {.group_size = 128, .rank = 32, .smooth_alpha = 0.5f, .iters = 3, .diag_gptq = false,
                          .use_smooth = true, .act_scales = scales_path, .hessians_dir = hess_dir}});
      }

      const fs::path cand_file = dir / "cand_w4a8.safetensors";
      for (const Cand& c : cands) {
        std::printf("\n=== ABLATION %s ===\n", c.name);
        const auto te0 = std::chrono::steady_clock::now();
        te::export_w4a8(int8_path, cand_file, stream, c.opts);
        const double exp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        const double gb = double(fs::file_size(cand_file)) / 1e9;
        const EvalResult res =
            evaluate_checkpoint(cand_file, tok_dir, clips, oracle_text, eval_sheet, eval_mm_clip, oracle_mm, stream);
        std::printf(
            "RESULT %-24s size=%.2fGB exp=%.1fs load=%.2fs enc=%.2fs mean_cos=%.6f min_cos=%.6f med_row=%.6f "
            "min_row=%.6f rel_l2=%.4f vis_cos=%.6f vis_med=%.6f nan=%zu\n",
            c.name, gb, exp_s, res.load_s, res.mean_enc_s, res.mean_global_cos, res.min_global_cos,
            res.mean_med_row_cos, res.min_row_cos, res.mean_rel_l2, res.vision_global_cos, res.vision_med_row_cos,
            res.non_finite);
        std::fflush(stdout);
        std::error_code ec;
        fs::remove(cand_file, ec);
      }
      CUDA_CHECK(cudaStreamDestroy(stream));
      return;
    }

    const double int8_gb = double(fs::file_size(int8_path)) / 1e9;
    const double int4_gb = double(fs::file_size(int4_path)) / 1e9;
    std::printf("Checkpoints: INT8=%.2f GB | W4A8=%.2f GB (%.1f%% reduction)\n", int8_gb, int4_gb,
                100.0 * (1.0 - int4_gb / int8_gb));
    check::require(int4_gb <= 15.0, "W4A8 checkpoint exceeds 15.0 GB ceiling");

    const EvalResult res =
        evaluate_checkpoint(int4_path, tok_dir, clips, oracle_text, eval_sheet, eval_mm_clip, oracle_mm, stream);
    std::printf(
        "SUMMARY W4A8: size=%.2fGB load=%.2fs enc=%.2fs mean_cos=%.6f min_cos=%.6f med_row=%.6f min_row=%.6f "
        "rel_l2=%.4f vis_cos=%.6f nan=%zu\n",
        int4_gb, res.load_s, res.mean_enc_s, res.mean_global_cos, res.min_global_cos, res.mean_med_row_cos,
        res.min_row_cos, res.mean_rel_l2, res.vision_global_cos, res.non_finite);

    CUDA_CHECK(cudaStreamDestroy(stream));
    check::require(res.non_finite == 0, "W4A8 Qwen3-VL produced NaN/Inf");
    check::require(res.mean_global_cos >= 0.998, "W4A8 Qwen3-VL mean global cosine below 0.998 pass bar");
    check::require(res.mean_med_row_cos >= 0.993, "W4A8 Qwen3-VL median row cosine below 0.993 pass bar");
    check::require(res.mean_rel_l2 <= 0.08, "W4A8 Qwen3-VL mean rel_l2 exceeded 0.08 bar");
    check::require(res.vision_global_cos >= 0.995 && res.vision_rel_l2 <= 0.12,
                   "W4A8 Qwen3-VL vision parity failed");
  });
}
