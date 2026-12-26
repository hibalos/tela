#include "models/seedvr2/options.h"

#include "engine/upscaler_lifecycle.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::number;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "upscaler");
}

ColorFixKind parse_color_fix(std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "lab") return ColorFixKind::lab;
  if (low == "wavelet") return ColorFixKind::wavelet;
  if (low == "adain") return ColorFixKind::adain;
  if (low == "off" || low == "none") return ColorFixKind::off;
  fail("upscaler", value, "color-fix must be one of lab, wavelet, adain, off");
}

}

std::span<const engine::OptionDef> option_defs() noexcept { return {}; }

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  static constexpr std::string_view k_req[] = {"vid_in.proj.weight", "positive_conditioning", "negative_conditioning"};
  static constexpr std::string_view k_blk0[] = {
      "blocks.0.attn.proj_qkv.vid.weight", "blocks.0.attn.proj_qkv.all.weight"};
  const std::optional<std::string> pfx_opt = quant::detect_safetensors_prefix(st, k_req, k_blk0);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;

  const TensorView& vid_in_w = quant::require_tensor(st, pfx + "vid_in.proj.weight");
  const TensorView& vid_out_w = quant::require_tensor(st, pfx + "vid_out.proj.weight");
  const TensorView& txt_in_w = quant::require_tensor(st, pfx + "txt_in.weight");
  const TensorView& emb_out_w = quant::require_tensor(st, pfx + "emb_in.proj_out.weight");
  const TensorView& pos_cond = quant::require_tensor(st, pfx + "positive_conditioning");
  const TensorView& neg_cond = quant::require_tensor(st, pfx + "negative_conditioning");

  if (vid_in_w.shape.size() != 2 || vid_in_w.shape[1] != k_vid_in_patch_cols)
    bad_ckpt(st, "vid_in.proj.weight must have shape [D, 132]");
  cfg.dim = static_cast<int>(vid_in_w.shape[0]);
  if (cfg.dim <= 0) bad_ckpt(st, "invalid vid_in dim");

  if (vid_out_w.shape.size() != 2 || vid_out_w.shape[0] != k_vid_out_patch_rows || vid_out_w.shape[1] != cfg.dim)
    bad_ckpt(st, "vid_out.proj.weight must have shape [64, D]");
  if (txt_in_w.shape.size() != 2 || txt_in_w.shape[0] != cfg.dim || txt_in_w.shape[1] != k_txt_in_dim)
    bad_ckpt(st, "txt_in.weight must have shape [D, 5120]");
  if (emb_out_w.shape.size() != 2 || emb_out_w.shape[0] != 6 * cfg.dim || emb_out_w.shape[1] != cfg.dim)
    bad_ckpt(st, "emb_in.proj_out.weight must have shape [6*D, D]");
  if (pos_cond.shape.size() != 2 || pos_cond.shape[1] != k_txt_in_dim || pos_cond.shape[0] <= 0)
    bad_ckpt(st, "positive_conditioning must have shape [L, 5120]");
  if (neg_cond.shape.size() != 2 || neg_cond.shape[1] != k_txt_in_dim || neg_cond.shape[0] <= 0)
    bad_ckpt(st, "negative_conditioning must have shape [L, 5120]");
  cfg.pos_txt_len = static_cast<int>(pos_cond.shape[0]);
  cfg.neg_txt_len = static_cast<int>(neg_cond.shape[0]);

  while (st.has(pfx + "blocks." + std::to_string(cfg.depth) + ".attn.rope.rope.freqs")) ++cfg.depth;
  if (cfg.depth <= 0) bad_ckpt(st, "no contiguous blocks.<i>.attn.rope.rope.freqs found");

  cfg.mm_layers = cfg.depth;
  for (int i = 0; i < cfg.depth; ++i) {
    if (st.has(pfx + "blocks." + std::to_string(i) + ".attn.proj_qkv.all.weight")) {
      cfg.mm_layers = i;
      break;
    }
  }

  const std::string b0_branch = (cfg.mm_layers > 0) ? "vid" : "all";
  const TensorView& nq0 = quant::require_tensor(st, pfx + "blocks.0.attn.norm_q." + b0_branch + ".weight");
  if (nq0.shape.size() != 1 || nq0.shape[0] <= 0) bad_ckpt(st, "invalid norm_q weight shape");
  cfg.head_dim = static_cast<int>(nq0.shape[0]);
  if (cfg.dim % cfg.head_dim != 0) bad_ckpt(st, "dim must be divisible by head_dim");
  cfg.heads = cfg.dim / cfg.head_dim;

  const TensorView& freqs0 = quant::require_tensor(st, pfx + "blocks.0.attn.rope.rope.freqs");
  if (freqs0.shape.size() != 1 || freqs0.shape[0] <= 0) bad_ckpt(st, "invalid rope freqs shape");
  cfg.rope_freqs_per_axis = static_cast<int>(freqs0.shape[0]);
  cfg.rot_dim = 6 * cfg.rope_freqs_per_axis;
  if (cfg.rot_dim > cfg.head_dim) bad_ckpt(st, "rot_dim exceeds head_dim");
  cfg.rope_kind = (cfg.dim == k_dim_7b || cfg.rope_freqs_per_axis == 10) ? RopeKind::pixel_3d : RopeKind::mm_lang_3d;

  const bool has_gate = st.has(pfx + "blocks.0.mlp." + b0_branch + ".proj_in_gate.weight");
  cfg.mlp_kind = has_gate ? MlpKind::swiglu : MlpKind::gelu_tanh;
  const TensorView& mlp_in = quant::require_tensor(st, pfx + "blocks.0.mlp." + b0_branch + ".proj_in.weight");
  if (mlp_in.shape.size() != 2 || mlp_in.shape[1] != cfg.dim || mlp_in.shape[0] <= 0)
    bad_ckpt(st, "invalid blocks.0.mlp proj_in shape");
  cfg.mlp_hidden = static_cast<int>(mlp_in.shape[0]);

  cfg.has_vid_out_norm = st.has(pfx + "vid_out_norm.weight");
  if (cfg.has_vid_out_norm) {
    (void)quant::require_tensor(st, pfx + "vid_out_ada.out_scale");
    (void)quant::require_tensor(st, pfx + "vid_out_ada.out_shift");
  }
  cfg.is_last_layer_vid_only = (cfg.dim != k_dim_7b);

  const TensorView& qkv0 = quant::require_tensor(st, pfx + "blocks.0.attn.proj_qkv." + b0_branch + ".weight");
  if (qkv0.dtype == Dtype::i8) {
    cfg.weight_format = linear::Format::int8;
    try {
      for (int i = 0; i < cfg.depth; ++i) {
        const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
        const bool shared = (i >= cfg.mm_layers);
        const bool last_vid = (i == cfg.depth - 1) && cfg.is_last_layer_vid_only;
        const std::vector<const char*> attn_br = shared ? std::vector<const char*>{"all"}
                                                        : std::vector<const char*>{"vid", "txt"};
        const std::vector<const char*> mlp_br =
            shared ? std::vector<const char*>{"all"}
                   : (last_vid ? std::vector<const char*>{"vid"} : std::vector<const char*>{"vid", "txt"});
        for (const char* b : attn_br) {
          quant::verify_convrot_256(st, bp + "attn.proj_qkv." + b, cfg.dim);
          quant::verify_convrot_256(st, bp + "attn.proj_out." + b, cfg.dim);
        }
        for (const char* b : mlp_br) {
          if (cfg.mlp_kind == MlpKind::swiglu) quant::verify_convrot_256(st, bp + "mlp." + b + ".proj_in_gate", cfg.dim);
          quant::verify_convrot_256(st, bp + "mlp." + b + ".proj_in", cfg.dim);
          quant::verify_convrot_256(st, bp + "mlp." + b + ".proj_out", cfg.mlp_hidden);
        }
      }
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "upscaler");
    }
  } else if (qkv0.dtype == Dtype::f16 || qkv0.dtype == Dtype::bf16 || qkv0.dtype == Dtype::f32) {
    cfg.weight_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, "unsupported weight dtype " + std::string(dtype_name(qkv0.dtype)));
  }
  return cfg;
}

engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept {
  engine::ModelSpec ms;
  ms.family = "seedvr2";
  ms.total_blocks = arch.depth;
  ms.spatial_multiple = 16;
  ms.latent_channels = k_latent_channels;
  ms.default_fps = 0.f;
  ms.supports_video = true;
  ms.supports_audio = false;
  ms.requires_prompt = false;
  ms.is_upscaler = true;
  ms.supports_image = true;
  return ms;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  return probe_model_spec(*arch);
}

Options parse(const engine::Options& base) {
  Options opts;
  if (base.steps > 0) opts.steps = base.steps;
  if (base.cfg_scale > 0.f) opts.cfg = base.cfg_scale;
  const engine::upscaler::CommonOptions common = engine::upscaler::parse_common_options(base);
  opts.quant = common.quant;
  if (!base.upscaler) return opts;
  opts.vae = common.vae;
  if (common.scale) opts.scale = *common.scale;
  const engine::UpscalerSpec& us = *base.upscaler;

  for (const auto& [k, v] : us.params) {
    if (k == "color-fix") {
      opts.color_fix = parse_color_fix(v);
    } else if (k == "batch") {
      const int b = number<int>("upscaler:batch", v, v);
      if (b != 0 && (b < 1 || (b - 1) % 4 != 0))
        fail("upscaler:batch", v, "must be 0 (auto) or 4n+1 (1, 5, 9, 13, 17, 21, ...)");
      opts.batch_frames = b;
    } else if (k == "overlap") {
      const int ov = number<int>("upscaler:overlap", v, v);
      if (ov < 0) fail("upscaler:overlap", v, "must be a non-negative integer latent overlap");
      opts.temporal_overlap = ov;
    } else if (k == "tile") {
      const int ts = number<int>("upscaler:tile", v, v);
      if (ts != 0 && (ts < 64 || (ts % 16) != 0))
        fail("upscaler:tile", v, "must be 0 (auto) or a multiple of 16 >= 64");
      opts.tile_size = ts;
    } else if (k == "tile-overlap") {
      const int tov = number<int>("upscaler:tile-overlap", v, v);
      if (tov < 0 || (tov % 8) != 0) fail("upscaler:tile-overlap", v, "must be a non-negative multiple of 8");
      opts.tile_overlap = tov;
    } else if (k == "noise") {
      const float ns = number<float>("upscaler:noise", v, v);
      if (!std::isfinite(ns) || ns < 0.f || ns > 2.f) fail("upscaler:noise", v, "must be in [0, 2]");
      opts.noise_scale = ns;
    } else if (k == "seed") {
      opts.seed = number<std::uint64_t>("upscaler:seed", v, v);
    } else if (k == "quant") {
      opts.quant = quant::parse_dit_quant(v);
    } else {
      fail("upscaler", k + "=" + v,
           "unsupported SeedVR2 modifier '" + k +
               "' (allowed: x<scale>, vae=, quant=, color-fix=, batch=, overlap=, tile=, tile-overlap=, noise=, seed=)");
    }
  }
  return opts;
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  return quant::resolve_dit_weight_format(arch.weight_format, opts.quant, arch.dim, arch.mlp_hidden, "seedvr2",
                                          "mlp_hidden");
}

fs::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots) {
  const std::string low = ascii_lower(alias);
  static constexpr std::string_view k_folders[] = {"diffusion_models", "upscale_models"};
  if (low == "seedvr2" || low == "seedvr2-3b" || low == "seedvr2_3b") {
    static constexpr std::string_view k_pref[] = {
        "seedvr2_3b_int8_convrot.safetensors",
        "seedvr2_ema_3b_fp16.safetensors",
        "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
    };
    return quant::find_matching_safetensors(roots, k_folders, k_pref, "seedvr2", "3b");
  }
  if (low == "seedvr2-7b" || low == "seedvr2_7b" || low == "seedvr2-7b-sharp") {
    static constexpr std::string_view k_pref[] = {
        "seedvr2_7b_sharp_fp16.safetensors",
        "seedvr2_ema_7b_sharp_fp16.safetensors",
        "seedvr2_ema_7b_fp16.safetensors",
    };
    return quant::find_matching_safetensors(roots, k_folders, k_pref, "seedvr2", "7b");
  }
  return {};
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "seedvr2_ema_vae_fp16.safetensors",
      "ema_vae_fp16.safetensors",
      "seedvr2_ema_vae_bf16.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "seedvr2 vae", k_pref, "seedvr2", "vae", "ema_vae",
                                  emit_log);
}

void validate(const engine::Options& base) {
  engine::upscaler::validate_common_options(base, "seedvr2");

  const Options opts = parse(base);
  if (!base.checkpoint.empty()) {
    const fs::path vae_path = resolve_vae_path(base, opts, false);
    if (vae_path.empty())
      throw parse::ValidationError(
          "seedvr2: EMA VAE not found (place seedvr2_ema_vae_fp16.safetensors in vae/ or pass :vae=<path>)", "upscaler");
    std::error_code ec;
    if (!fs::is_regular_file(vae_path, ec) || ec)
      throw parse::ValidationError("seedvr2: VAE file not found: " + vae_path.string(), "upscaler");
  }
}

}
