#include "models/ideogram4/options.h"

#include "core/bf16.h"
#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "models/common/fit.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::ideogram4 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;
using parse::toggle;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "checkpoint");
}

text_encoder::WeightPrecision parse_text_precision(std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "int8") return text_encoder::WeightPrecision::int8;
  if (low == "bf16") return text_encoder::WeightPrecision::bf16;
  if (low == "int4" || low == "w4a8") return text_encoder::WeightPrecision::w4a8;
  if (low == "w4a16") return text_encoder::WeightPrecision::int4;
  if (low == "nvfp4") return text_encoder::WeightPrecision::nvfp4;
  if (low == "nvfp4a8") return text_encoder::WeightPrecision::nvfp4a8;
  fail("quant", value, "text must be one of auto int8 int4 w4a8 w4a16 nvfp4 nvfp4a8 bf16");
}

bool is_tokenizer_dir(const fs::path& dir) noexcept {
  std::error_code ec;
  return fs::is_directory(dir, ec) && !ec &&
         (fs::is_regular_file(dir / "tokenizer.json", ec) ||
          (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)));
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpMode;
  using engine::OptionDef;
  using engine::OptionKind;
  using engine::OptionRole;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpMode::deny, .model_subdir = "vae"},
      {.key = "snapback", .kind = OptionKind::flag, .http = HttpMode::allow},
      {.key = "canvas", .kind = OptionKind::media_input, .http = HttpMode::upload_only, .role = OptionRole::edit_canvas},
      {.key = "mask", .kind = OptionKind::media_input, .http = HttpMode::upload_only, .role = OptionRole::edit_mask},
      {.key = "denoise", .kind = OptionKind::number, .http = HttpMode::allow},
      {.key = "diff-diffusion", .kind = OptionKind::text, .http = HttpMode::allow},
      {.key = "facefix", .kind = OptionKind::flag, .http = HttpMode::allow},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  static constexpr std::string_view k_req[] = {"embed_image_indicator.weight", "input_proj.weight"};
  const std::optional<std::string> pfx_opt = quant::detect_safetensors_prefix(st, k_req);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;

  const TensorView& ind_w = quant::require_tensor(st, pfx + "embed_image_indicator.weight", "checkpoint");
  const TensorView& in_w = quant::require_tensor(st, pfx + "input_proj.weight", "checkpoint");
  const TensorView& llm_w = quant::require_tensor(st, pfx + "llm_cond_proj.weight", "checkpoint");
  const TensorView& adaln_w = quant::require_tensor(st, pfx + "adaln_proj.weight", "checkpoint");
  const TensorView& fin_w = quant::require_tensor(st, pfx + "final_layer.linear.weight", "checkpoint");

  if (ind_w.shape.size() != 2 || ind_w.shape[0] != 2 || ind_w.shape[1] <= 0)
    bad_ckpt(st, "embed_image_indicator.weight must have shape [2, emb_dim]");
  cfg.emb_dim = static_cast<int>(ind_w.shape[1]);

  if (in_w.shape.size() != 2 || in_w.shape[0] != cfg.emb_dim || in_w.shape[1] <= 0 ||
      (in_w.shape[1] % (k_patch_size * k_patch_size)) != 0)
    bad_ckpt(st, "input_proj.weight must have shape [emb_dim, in_channels]");
  cfg.in_channels = static_cast<int>(in_w.shape[1]);

  if (fin_w.shape.size() != 2 || fin_w.shape[1] != cfg.emb_dim || fin_w.shape[0] != cfg.in_channels)
    bad_ckpt(st, "final_layer.linear.weight must have shape [in_channels, emb_dim]");
  cfg.out_channels = static_cast<int>(fin_w.shape[0]);

  if (llm_w.shape.size() != 2 || llm_w.shape[0] != cfg.emb_dim || llm_w.shape[1] <= 0)
    bad_ckpt(st, "llm_cond_proj.weight must have shape [emb_dim, llm_features_dim]");
  cfg.llm_features_dim = static_cast<int>(llm_w.shape[1]);

  if (adaln_w.shape.size() != 2 || adaln_w.shape[1] != cfg.emb_dim || adaln_w.shape[0] <= 0)
    bad_ckpt(st, "adaln_proj.weight must have shape [adaln_dim, emb_dim]");
  cfg.adaln_dim = static_cast<int>(adaln_w.shape[0]);

  while (st.has(pfx + "layers." + std::to_string(cfg.num_layers) + ".attention_norm1.weight")) ++cfg.num_layers;
  if (cfg.num_layers <= 0) bad_ckpt(st, "no contiguous layers.<i>.attention_norm1.weight found");

  const std::string l0 = pfx + "layers.0.";
  const bool has_fused = st.has(l0 + "attention.qkv.weight");
  const bool has_split = st.has(l0 + "attention.to_q.weight") && st.has(l0 + "attention.to_k.weight") &&
                         st.has(l0 + "attention.to_v.weight");
  if (!has_fused && !has_split) bad_ckpt(st, "missing layers.0.attention.qkv or to_q/to_k/to_v");
  cfg.split_qkv = !has_fused;

  const TensorView& nq0 = quant::require_tensor(st, l0 + "attention.norm_q.weight", "checkpoint");
  if (nq0.shape.size() != 1 || nq0.shape[0] <= 0) bad_ckpt(st, "invalid attention.norm_q.weight shape");
  cfg.head_dim = static_cast<int>(nq0.shape[0]);
  if (cfg.head_dim != 256 || (cfg.emb_dim % cfg.head_dim) != 0)
    bad_ckpt(st, "Ideogram 4.6 requires head_dim == 256 dividing emb_dim");
  cfg.num_heads = cfg.emb_dim / cfg.head_dim;

  const TensorView& w1 = quant::require_tensor(st, l0 + "feed_forward.w1.weight", "checkpoint");
  if (w1.shape.size() != 2 || w1.shape[1] != cfg.emb_dim || w1.shape[0] <= 0)
    bad_ckpt(st, "invalid layers.0.feed_forward.w1.weight shape");
  cfg.intermediate_size = static_cast<int>(w1.shape[0]);

  const bool has_ref_proj = st.has(pfx + "ref_latent_proj.weight");
  const bool has_ref_ind = st.has(pfx + "reference_latent_indicator.weight");
  cfg.has_ref_cond = has_ref_proj && has_ref_ind;
  if (has_ref_proj) {
    const TensorView& rp = st.at(pfx + "ref_latent_proj.weight");
    if (rp.shape.size() != 2 || rp.shape[0] != cfg.emb_dim || rp.shape[1] <= 0)
      bad_ckpt(st, "invalid ref_latent_proj.weight shape");
    cfg.ref_in_channels = static_cast<int>(rp.shape[1]);
  } else {
    cfg.ref_in_channels = cfg.ae_channels() * k_ref_patch_size * k_ref_patch_size;
  }

  const TensorView& qkv0 = st.at(l0 + (cfg.split_qkv ? "attention.to_q.weight" : "attention.qkv.weight"));
  if (qkv0.dtype == Dtype::i8) {
    if (cfg.split_qkv) bad_ckpt(st, "quantized INT8 checkpoints must use fused attention.qkv layout");
    cfg.ckpt_format = linear::Format::int8;
    try {
      quant::verify_convrot_256(st, l0 + "attention.qkv", cfg.emb_dim);
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "checkpoint");
    }
  } else if (qkv0.dtype == Dtype::bf16 || qkv0.dtype == Dtype::f16 || qkv0.dtype == Dtype::f32) {
    cfg.ckpt_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, "unsupported weight dtype " + std::string(dtype_name(qkv0.dtype)));
  }

  return cfg;
}

engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept {
  engine::ModelSpec ms{};
  ms.family = "ideogram4";
  ms.total_blocks = arch.num_layers;
  ms.spatial_multiple = k_spatial_multiple;
  ms.latent_channels = arch.in_channels > 0 ? arch.ae_channels() : 32;
  ms.default_fps = 0.f;
  ms.supports_video = false;
  ms.supports_audio = false;
  ms.requires_prompt = true;
  ms.is_upscaler = false;
  ms.supports_image = true;
  ms.supports_controlnet = false;
  ms.supports_dials = false;
  ms.min_vram_bytes = k_min_vram_bytes;
  return ms;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  return probe_model_spec(*arch);
}

Options parse(const engine::Options& base) {
  Options opts{};
  if (base.steps > 0) opts.steps = base.steps;
  opts.has_step_preview = base.preview == engine::PreviewMode::on;
  if (base.overrides.weights) opts.dit_quant = *base.overrides.weights;
  if (base.has_explicit_text_quant && !base.text_quant.empty()) {
    opts.text_precision = parse_text_precision(base.text_quant);
    opts.has_explicit_text_precision = (ascii_lower(base.text_quant) != "auto");
  }
  opts.megapixels = base.megapixels;
  opts.has_explicit_megapixels = base.has_explicit_megapixels;
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    const std::string_view key = pair.key;
    const std::string_view value = pair.value;
    if (key == "vae") {
      if (value.empty()) fail("vae", value, "path must not be empty");
      opts.vae = parse::path_from_utf8(value);
    } else if (key == "snapback") {
      opts.snapback = toggle("snapback", value);
    } else if (key == "canvas") {
      parse::set_opt_path(opts.canvas, key, value);
    } else if (key == "mask") {
      opts.mask = engine::inpaint::parse_mask_spec(key, value);
    } else if (key == "denoise") {
      const float d = parse::number<float>(key, value, value);
      if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
      opts.denoise = d;
    } else if (key == "diff-diffusion") {
      opts.diff_diffusion = engine::inpaint::parse_diff_diffusion(key, value);
    } else if (key == "facefix") {
      opts.is_facefix = toggle(key, value);
    } else {
      fail(key, value, "unsupported Ideogram 4.6 option (allowed: vae, snapback, canvas, mask, denoise, diff-diffusion, facefix)");
    }
  }
  return opts;
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  if (!opts.dit_quant) return arch.ckpt_format;
  const linear::Format req = *opts.dit_quant;
  if (req != linear::Format::bf16 && req != linear::Format::int8) {
    throw parse::ValidationError("ideogram4: --quant dit supports only bf16 or int8", "quant");
  }
  if (arch.ckpt_format == linear::Format::int8 && req == linear::Format::bf16) {
    throw parse::ValidationError("ideogram4: checkpoint is pre-quantized INT8; --quant dit=bf16 requires BF16 weights",
                                 "quant");
  }
  if (req == linear::Format::int8 &&
      ((arch.emb_dim % 256) != 0 || (arch.intermediate_size % 256) != 0 || (arch.adaln_dim % 256) != 0)) {
    throw parse::ValidationError(
        "ideogram4: INT8 requires emb_dim, intermediate_size, and adaln_dim divisible by 256", "quant");
  }
  return req;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "flux2-vae.safetensors",
      "flux2_vae.safetensors",
      "diffusion_pytorch_model.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "ideogram4 vae", k_pref, "flux2", "vae", "vae",
                                  emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty())
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  if (opts.has_explicit_text_precision && opts.text_precision == text_encoder::WeightPrecision::bf16) {
    static constexpr std::string_view k_pref_bf16[] = {
        "qwen3vl_8b_bf16.safetensors",
        "qwen_3_vl_8b_bf16.safetensors",
    };
    const fs::path found = quant::find_matching_safetensors(search, k_folders, k_pref_bf16, "qwen3", "8b", "int8", "fp8");
    if (!found.empty()) return found;
  }
  static constexpr std::string_view k_pref_i8[] = {
      "qwen3vl_8b_int8_convrot.safetensors",
      "qwen_3_vl_8b_int8_convrot.safetensors",
      "qwen3vl_8b_bf16.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref_i8, "qwen3", "8b", "fp8", "32b");
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty()) {
    if (is_tokenizer_dir(base.tokenizer)) return base.tokenizer;
    throw parse::ValidationError("ideogram4: tokenizer directory invalid: " + base.tokenizer.string(), "tokenizer");
  }
  std::vector<fs::path> cands;
  if (!base.text_encoder.empty()) {
    const fs::path te_dir = base.text_encoder.parent_path();
    cands.push_back(te_dir / "tokenizer");
    cands.push_back(te_dir / "qwen2-tokenizer");
  }
  if (!base.checkpoint.empty()) {
    const fs::path root = base.checkpoint.parent_path().parent_path();
    cands.push_back(root / "tokenizer");
  }
  if (const fs::path exe_dir = os::executable_dir(); !exe_dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer", "../../assets/qwen2-tokenizer",
                            "../../../assets/qwen2-tokenizer"}) {
      cands.push_back(exe_dir / rel);
    }
  }
  for (const parse::ModelRoot& rt : parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{})) {
    cands.push_back(rt.dir / "text_encoders" / "qwen2-tokenizer");
    cands.push_back(rt.dir / "qwen2-tokenizer");
  }
#ifdef TELA_ASSETS_DIR
  cands.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  cands.push_back("native/assets/qwen2-tokenizer");
  cands.push_back("assets/qwen2-tokenizer");
  for (const fs::path& c : cands) {
    if (is_tokenizer_dir(c)) return c;
  }
  throw parse::ValidationError("ideogram4: Qwen tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
}

void validate(const engine::Options& base) {
  if (base.has_explicit_cfg && base.cfg_scale > 1.0f) {
    throw parse::ValidationError("ideogram4: model is CFG-free (--cfg > 1 is not supported)", "cfg");
  }
  if (!base.prompt_neg.empty()) {
    throw parse::ValidationError("ideogram4: model is CFG-free (--prompt-neg is not supported)", "prompt-neg");
  }
  if (base.has_explicit_sampler && !base.sampler_name.empty() && ascii_lower(base.sampler_name) != "euler") {
    throw parse::ValidationError("ideogram4: only --sampler euler is supported (got '" + base.sampler_name + "')",
                                 "sampler");
  }
  if (base.steps < 0) {
    throw parse::ValidationError("ideogram4: --steps must be >= 1", "steps");
  }
  if (base.overrides.weights && *base.overrides.weights != linear::Format::bf16 &&
      *base.overrides.weights != linear::Format::int8) {
    throw parse::ValidationError("ideogram4: --quant dit supports only bf16 or int8", "quant");
  }
  const Options opts = parse(base);
  if (opts.steps < 1) {
    throw parse::ValidationError("ideogram4: --steps must be >= 1", "steps");
  }
  if (opts.canvas.empty()) {
    if (!opts.mask.empty()) {
      throw parse::ValidationError("ideogram4: --mask requires --canvas <image>", "mask");
    }
    if (opts.is_facefix) {
      throw parse::ValidationError("ideogram4: --facefix requires --canvas <image> and --mask <image>", "facefix");
    }
    if (opts.denoise < 1.f - 1e-6f) {
      throw parse::ValidationError("ideogram4: --denoise < 1.0 requires --canvas <image>", "denoise");
    }
  } else {
    if (!engine::inpaint::is_image_path(opts.canvas)) {
      throw parse::ValidationError("ideogram4: --canvas must be a still image (.png/.jpg/.jpeg/.bmp/.webp)", "canvas");
    }
    if (opts.is_facefix && opts.mask.empty()) {
      throw parse::ValidationError("ideogram4: --facefix requires --mask <image>", "mask");
    }
    if (!opts.mask.empty() && !engine::inpaint::is_image_path(opts.mask.path)) {
      throw parse::ValidationError("ideogram4: --mask must be a still image (.png/.jpg/.jpeg/.bmp/.webp)", "mask");
    }
  }
  if (opts.diff_diffusion == engine::DiffDiffusion::on && opts.mask.empty()) {
    throw parse::ValidationError("ideogram4: --diff-diffusion on requires --mask <image>", "diff-diffusion");
  }
  if (!base.checkpoint.empty()) {
    if (!opts.canvas.empty()) engine::check_file(opts.canvas, "canvas");
    if (!opts.mask.empty()) engine::check_file(opts.mask.path, "mask");
    const fs::path vae_path = resolve_vae_path(base, opts, false);
    if (vae_path.empty()) {
      throw parse::ValidationError("ideogram4: Flux.2 VAE not found (place flux2-vae.safetensors in vae/ or pass --vae <path>)",
                                   "vae");
    }
    std::error_code ec;
    if (!fs::is_regular_file(vae_path, ec) || ec) {
      throw parse::ValidationError("ideogram4: VAE file not found: " + vae_path.string(), "vae");
    }
  }
}

double ndtri(double p) noexcept {
  constexpr double k_a1 = -3.969683028665376e+01;
  constexpr double k_a2 = 2.209460984245205e+02;
  constexpr double k_a3 = -2.759285104469687e+02;
  constexpr double k_a4 = 1.383577518672690e+02;
  constexpr double k_a5 = -3.066479806614716e+01;
  constexpr double k_a6 = 2.506628277459239e+00;

  constexpr double k_b1 = -5.447609879822406e+01;
  constexpr double k_b2 = 1.615858368580409e+02;
  constexpr double k_b3 = -1.556989798598866e+02;
  constexpr double k_b4 = 6.680131188771972e+01;
  constexpr double k_b5 = -1.328068155288572e+01;

  constexpr double k_c1 = -7.784894002430293e-03;
  constexpr double k_c2 = -3.223964580411365e-01;
  constexpr double k_c3 = -2.400758277161838e+00;
  constexpr double k_c4 = -2.549732539343734e+00;
  constexpr double k_c5 = 4.374664141464968e+00;
  constexpr double k_c6 = 2.938163982698783e+00;

  constexpr double k_d1 = 7.784695709041462e-03;
  constexpr double k_d2 = 3.224671290700398e-01;
  constexpr double k_d3 = 2.445134137142996e+00;
  constexpr double k_d4 = 3.754408661907416e+00;

  constexpr double k_p_low = 0.02425;
  constexpr double k_p_high = 1.0 - k_p_low;

  double x = 0.0;
  if (p < k_p_low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((k_c1 * q + k_c2) * q + k_c3) * q + k_c4) * q + k_c5) * q + k_c6) /
        ((((k_d1 * q + k_d2) * q + k_d3) * q + k_d4) * q + 1.0);
  } else if (p <= k_p_high) {
    const double q = p - 0.5;
    const double r = q * q;
    x = (((((k_a1 * r + k_a2) * r + k_a3) * r + k_a4) * r + k_a5) * r + k_a6) * q /
        (((((k_b1 * r + k_b2) * r + k_b3) * r + k_b4) * r + k_b5) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((k_c1 * q + k_c2) * q + k_c3) * q + k_c4) * q + k_c5) * q + k_c6) /
        ((((k_d1 * q + k_d2) * q + k_d3) * q + k_d4) * q + 1.0);
  }

  const double e = 0.5 * std::erfc(-x * (0.5 * std::numbers::sqrt2)) - p;
  const double u = e * std::sqrt(2.0 * std::numbers::pi) * std::exp(0.5 * x * x);
  x -= u / (1.0 + 0.5 * x * u);
  return x;
}

std::vector<float> logit_normal_schedule(int height, int width, int steps, double mu, double std, double alpha) {
  if (steps < 1 || height <= 0 || width <= 0) {
    throw parse::ValidationError("ideogram4: invalid schedule parameters", "steps");
  }
  const double mean = mu + alpha * std::log((double(height) * double(width)) / k_known_pixels);
  const double t_min = 1.0 / (1.0 + std::exp(0.5 * k_logsnr_max));
  const double t_max = 1.0 / (1.0 + std::exp(0.5 * k_logsnr_min));

  std::vector<float> ts(static_cast<std::size_t>(steps + 1));
  for (int i = 0; i <= steps; ++i) {
    const float u_f32 = static_cast<float>(double(i) / double(steps));
    if (u_f32 <= 0.0f) {
      ts[static_cast<std::size_t>(i)] = static_cast<float>(t_max);
    } else if (u_f32 >= 1.0f) {
      ts[static_cast<std::size_t>(i)] = static_cast<float>(t_min);
    } else {
      const double y = mean + std * ndtri(static_cast<double>(u_f32));
      const double t_val = (y > 700.0) ? 0.0 : ((y < -700.0) ? 1.0 : (1.0 / (1.0 + std::exp(y))));
      ts[static_cast<std::size_t>(i)] = static_cast<float>(std::clamp(t_val, t_min, t_max));
    }
  }
  return ts;
}

float bf16_round_f32(float x) noexcept { return bf16::to_f32(bf16::from_f32(x)); }

std::vector<__nv_bfloat16> build_sinusoidal_embeddings(std::span<const float> t_values, int emb_dim) {
  if (emb_dim <= 0 || (emb_dim % 2) != 0) {
    throw std::invalid_argument("ideogram4: emb_dim must be positive and even");
  }
  const int half = emb_dim / 2;
  const float log_scale = std::log(1e4f) / static_cast<float>(half - 1);
  std::vector<float> freqs(static_cast<std::size_t>(half));
  for (int j = 0; j < half; ++j) freqs[static_cast<std::size_t>(j)] = std::exp(-log_scale * static_cast<float>(j));

  std::vector<__nv_bfloat16> out(t_values.size() * static_cast<std::size_t>(emb_dim));
  for (std::size_t s = 0; s < t_values.size(); ++s) {
    const float scaled = 1e4f * bf16_round_f32(t_values[s]);
    __nv_bfloat16* row = out.data() + s * static_cast<std::size_t>(emb_dim);
    for (int j = 0; j < half; ++j) {
      const float arg = scaled * freqs[static_cast<std::size_t>(j)];
      row[j] = __float2bfloat16_rn(std::sin(arg));
      row[half + j] = __float2bfloat16_rn(std::cos(arg));
    }
  }
  return out;
}

CanvasState prepare_canvas(const Options& opts, int req_w, int req_h) {
  CanvasState c;
  if (opts.canvas.empty()) return c;
  engine::ClipScale canvas_scale{};
  if (req_w > 0 && req_h > 0) {
    canvas_scale = {engine::ClipScaleMode::cover, req_w, req_h, 0.0, "lanczos"};
  } else if (opts.has_explicit_megapixels && std::isfinite(opts.megapixels) && opts.megapixels > 0.0) {
    canvas_scale = {engine::ClipScaleMode::max_megapixels, 0, 0, opts.megapixels, "lanczos"};
  }
  const engine::inpaint::CanvasMedia cm = engine::inpaint::load_canvas(opts.canvas, 1, 24.0, canvas_scale);
  if (cm.count < 1 || cm.width <= 0 || cm.height <= 0) {
    throw parse::ValidationError("ideogram4: --canvas image is empty or invalid", "canvas");
  }
  int full_w = req_w;
  int full_h = req_h;
  if (full_w == 0 && full_h == 0) {
    const double scale = opts.has_explicit_megapixels
                             ? std::sqrt(opts.megapixels * 1024.0 * 1024.0 / (double(cm.width) * double(cm.height)))
                             : 1.0;
    const auto round16 = [](double v) {
      return std::max(k_spatial_multiple,
                      static_cast<int>(std::nearbyint(v / double(k_spatial_multiple))) * k_spatial_multiple);
    };
    full_w = round16(double(cm.width) * scale);
    full_h = round16(double(cm.height) * scale);
  } else if (full_w <= 0 || full_h <= 0) {
    throw parse::ValidationError("ideogram4: both width and height must be positive (or both 0 for canvas auto-size)");
  }
  if ((full_w % k_spatial_multiple) != 0 || (full_h % k_spatial_multiple) != 0) {
    throw parse::ValidationError(std::format("ideogram4: canvas width ({}) and height ({}) must be multiples of {}",
                                             full_w, full_h, k_spatial_multiple));
  }
  check_image_size("canvas image", full_w, full_h);
  c.active = true;
  c.width = full_w;
  c.height = full_h;
  c.orig_rgb = vae::fit_cover(cm.frames.data(), 1, cm.width, cm.height, full_w, full_h);
  if (!opts.mask.empty()) {
    c.orig_mask = engine::inpaint::load_mask(opts.mask, 1, full_h, full_w);
  }
  if (opts.is_facefix) {
    const double explicit_mp = opts.has_explicit_megapixels ? opts.megapixels : 0.0;
    c.crop_plan = engine::inpaint::plan_facefix_crop(c.orig_mask, 1, full_h, full_w, explicit_mp, k_spatial_multiple);
    c.render_rgb = engine::inpaint::crop_and_resize_rgb(c.orig_rgb.data(), 1, c.crop_plan);
    c.render_mask = engine::inpaint::crop_and_resize_mask(c.orig_mask, 1, c.crop_plan);
    c.render_w = c.crop_plan.render_w;
    c.render_h = c.crop_plan.render_h;
    log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} denoise={:.2f}", full_w, full_h,
                               c.crop_plan.x, c.crop_plan.y, c.crop_plan.w, c.crop_plan.h, c.render_w, c.render_h,
                               opts.denoise));
  } else {
    c.render_w = full_w;
    c.render_h = full_h;
    log("inpaint", std::format("mode=canvas size={}x{} mask={} denoise={:.2f}", full_w, full_h,
                               c.orig_mask.empty() ? "none" : "yes", opts.denoise));
  }
  return c;
}

std::pair<int, int> snap_reference_size(int width, int height) {
  if (width <= 0 || height <= 0) {
    throw parse::ValidationError("ideogram4: reference image dimensions must be positive");
  }
  const double pixels = double(width) * double(height);
  const double scale = std::min(1.0, std::sqrt(double(k_max_image_pixels) / pixels));
  const int nw = std::max(k_ref_spatial_multiple,
                          (static_cast<int>(double(width) * scale) / k_ref_spatial_multiple) * k_ref_spatial_multiple);
  const int nh = std::max(k_ref_spatial_multiple,
                          (static_cast<int>(double(height) * scale) / k_ref_spatial_multiple) * k_ref_spatial_multiple);
  return {nw, nh};
}

void check_image_size(std::string_view name, int width, int height) {
  const int lo = std::min(width, height);
  const int hi = std::max(width, height);
  const std::int64_t area = static_cast<std::int64_t>(width) * static_cast<std::int64_t>(height);
  if (lo < k_min_image_side || hi > k_max_image_side || area > k_max_image_pixels ||
      double(hi) > k_max_aspect_ratio * double(lo)) {
    throw parse::ValidationError(
        std::format("ideogram4: {} is {}x{}, outside supported bounds (sides {}..{}, max {} px, max {}:1 aspect)", name,
                    width, height, k_min_image_side, k_max_image_side, k_max_image_pixels, k_max_aspect_ratio));
  }
}

std::string format_prompt(std::string_view prompt, bool has_refs) {
  std::string out;
  out.reserve(prompt.size() + 64);
  out.append("<|im_start|>user\n");
  out.append(prompt);
  out.append("<|im_end|>\n");
  if (!has_refs) out.append("<|im_start|>assistant\n");
  return out;
}

std::vector<float> norm_patchify_2x2(std::span<const float> z_chw, int grid_h, int grid_w, int ae_ch) {
  const int token_dim = k_patch_size * k_patch_size * ae_ch;
  const int lh = grid_h * k_patch_size;
  const int lw = grid_w * k_patch_size;
  TELA_CHECK(grid_h > 0 && grid_w > 0 && ae_ch > 0 && token_dim == static_cast<int>(k_latent_shift.size()) &&
                 z_chw.size() == static_cast<std::size_t>(ae_ch) * lh * lw,
             "ideogram4::norm_patchify_2x2: invalid latent shape");
  std::vector<float> out(static_cast<std::size_t>(grid_h) * grid_w * token_dim);
  for (int row = 0; row < grid_h; ++row) {
    for (int col = 0; col < grid_w; ++col) {
      float* dst = out.data() + (static_cast<std::size_t>(row) * grid_w + col) * token_dim;
      for (int pi = 0; pi < k_patch_size; ++pi) {
        for (int pj = 0; pj < k_patch_size; ++pj) {
          const int sub = (pi << 1) + pj;
          const int y = row * k_patch_size + pi;
          const int x = col * k_patch_size + pj;
          for (int c = 0; c < ae_ch; ++c) {
            const int feat = sub * ae_ch + c;
            const float v = z_chw[(static_cast<std::size_t>(c) * lh + y) * lw + x];
            dst[feat] =
                (v - k_latent_shift[static_cast<std::size_t>(feat)]) / k_latent_scale[static_cast<std::size_t>(feat)];
          }
        }
      }
    }
  }
  return out;
}

void denoised_latent_2x2(std::span<const float> z, std::span<const float> v, float remaining, int grid_h, int grid_w,
                         int ae_ch, std::vector<float>& out_chw) {
  const int token_dim = k_patch_size * k_patch_size * ae_ch;
  const int lh = grid_h * k_patch_size;
  const int lw = grid_w * k_patch_size;
  const std::size_t elems = static_cast<std::size_t>(grid_h) * grid_w * token_dim;
  TELA_CHECK(grid_h > 0 && grid_w > 0 && ae_ch > 0 && token_dim == static_cast<int>(k_latent_shift.size()) &&
                 z.size() == elems && v.size() == elems,
             "ideogram4::denoised_latent_2x2: invalid latent shape");
  out_chw.resize(elems);
  for (int row = 0; row < grid_h; ++row) {
    for (int col = 0; col < grid_w; ++col) {
      const std::size_t token = (static_cast<std::size_t>(row) * grid_w + col) * token_dim;
      for (int sub = 0; sub < k_patch_size * k_patch_size; ++sub) {
        const int y = row * k_patch_size + (sub >> 1);
        const int x = col * k_patch_size + (sub & 1);
        for (int c = 0; c < ae_ch; ++c) {
          const std::size_t feat = static_cast<std::size_t>(sub) * ae_ch + c;
          const float x1 = z[token + feat] + remaining * v[token + feat];
          out_chw[(static_cast<std::size_t>(c) * lh + y) * lw + x] = x1 * k_latent_scale[feat] + k_latent_shift[feat];
        }
      }
    }
  }
}

std::vector<float> patchify_mask_2x2(std::span<const float> mask_ae, int grid_h, int grid_w, int ae_ch) {
  const int token_dim = k_patch_size * k_patch_size * ae_ch;
  const int lh = grid_h * k_patch_size;
  const int lw = grid_w * k_patch_size;
  TELA_CHECK(grid_h > 0 && grid_w > 0 && ae_ch > 0 && mask_ae.size() == static_cast<std::size_t>(lh) * lw,
             "ideogram4::patchify_mask_2x2: invalid mask shape");
  std::vector<float> out(static_cast<std::size_t>(grid_h) * grid_w * token_dim);
  for (int row = 0; row < grid_h; ++row) {
    for (int col = 0; col < grid_w; ++col) {
      float* dst = out.data() + (static_cast<std::size_t>(row) * grid_w + col) * token_dim;
      for (int pi = 0; pi < k_patch_size; ++pi) {
        for (int pj = 0; pj < k_patch_size; ++pj) {
          const int sub = (pi << 1) + pj;
          const float m = mask_ae[static_cast<std::size_t>(row * k_patch_size + pi) * lw + (col * k_patch_size + pj)];
          std::fill_n(dst + static_cast<std::size_t>(sub) * ae_ch, ae_ch, m);
        }
      }
    }
  }
  return out;
}

}
