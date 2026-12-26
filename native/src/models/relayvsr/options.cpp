#include "models/relayvsr/options.h"

#include "engine/upscaler_lifecycle.h"
#include "models/common/quantize.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace tela::models::relayvsr {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::number;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "upscaler");
}

int isqrt_exact(std::int64_t v) noexcept {
  if (v <= 0) return -1;
  const auto r = static_cast<std::int64_t>(std::llround(std::sqrt(double(v))));
  return (r * r == v) ? static_cast<int>(r) : -1;
}

}

std::span<const engine::OptionDef> option_defs() noexcept { return {}; }

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  static constexpr std::string_view k_req[] = {
      "lq_proj_in.conv1.weight", "positive_conditioning", "patch_embedding.weight", "blocks.0.self_attn.q.weight"};
  const std::optional<std::string> pfx_opt = quant::detect_safetensors_prefix(st, k_req);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;

  const TensorView& conv1_w = quant::require_tensor(st, pfx + "lq_proj_in.conv1.weight");
  const TensorView& conv2_w = quant::require_tensor(st, pfx + "lq_proj_in.conv2.weight");
  const TensorView& lq_lin_w = quant::require_tensor(st, pfx + "lq_proj_in.linear.weight");
  const TensorView& patch_w = quant::require_tensor(st, pfx + "patch_embedding.weight");
  const TensorView& pos_cond = quant::require_tensor(st, pfx + "positive_conditioning");
  const TensorView& txt0_w = quant::require_tensor(st, pfx + "text_embedding.0.weight");
  const TensorView& time0_w = quant::require_tensor(st, pfx + "time_embedding.0.weight");
  const TensorView& head_w = quant::require_tensor(st, pfx + "head.head.weight");

  if (conv1_w.shape.size() != 4 || conv1_w.shape[2] != 1 || conv1_w.shape[3] != 1)
    bad_ckpt(st, "lq_proj_in.conv1.weight must be 1x1 4D conv");
  const std::int64_t c_in = conv1_w.shape[1];
  if (c_in <= 0 || (c_in % 3) != 0) bad_ckpt(st, "lq_proj_in.conv1.weight in_channels must be divisible by 3");
  const int unshuffle = isqrt_exact(c_in / 3);
  if (unshuffle <= 0 || (unshuffle % 4) != 0) bad_ckpt(st, "invalid lq_proj_in.conv1 pixel_unshuffle factor");
  cfg.upscale_factor = unshuffle / 4;
  if (cfg.upscale_factor != 2 && cfg.upscale_factor != 4) {
    bad_ckpt(st, "RelayVSR x" + std::to_string(cfg.upscale_factor) + " is not supported (supported: x2, x4)");
  }
  cfg.latent_stride = 16 / cfg.upscale_factor;
  cfg.lq_hidden1 = static_cast<int>(conv1_w.shape[0]);

  if (patch_w.shape.size() != 5 || patch_w.shape[2] != 1 || patch_w.shape[3] != 2 || patch_w.shape[4] != 2)
    bad_ckpt(st, "patch_embedding.weight must have shape [D, C, 1, 2, 2]");
  cfg.dim = static_cast<int>(patch_w.shape[0]);
  cfg.in_channels = static_cast<int>(patch_w.shape[1]);
  cfg.out_channels = cfg.in_channels;
  if (cfg.dim <= 0 || (cfg.dim % k_dit_head_dim) != 0)
    bad_ckpt(st, "dim must be a positive multiple of 128");
  cfg.head_dim = k_dit_head_dim;
  cfg.heads = cfg.dim / cfg.head_dim;
  if (cfg.in_channels != k_dit_latent_channels)
    bad_ckpt(st, "patch_embedding in_channels must be 48");

  if (conv2_w.shape.size() != 4 || conv2_w.shape[1] != cfg.lq_hidden1 || conv2_w.shape[2] != 3 || conv2_w.shape[3] != 3)
    bad_ckpt(st, "lq_proj_in.conv2.weight shape mismatch");
  cfg.lq_hidden2 = static_cast<int>(conv2_w.shape[0]);
  if (lq_lin_w.shape.size() != 2 || lq_lin_w.shape[0] != cfg.dim || lq_lin_w.shape[1] != cfg.lq_hidden2)
    bad_ckpt(st, "lq_proj_in.linear.weight shape mismatch");

  if (pos_cond.shape.size() != 2 || pos_cond.shape[0] <= 0 || pos_cond.shape[1] <= 0)
    bad_ckpt(st, "positive_conditioning must be 2D");
  cfg.text_len = static_cast<int>(pos_cond.shape[0]);
  cfg.text_dim = static_cast<int>(pos_cond.shape[1]);
  if (txt0_w.shape.size() != 2 || txt0_w.shape[0] != cfg.dim || txt0_w.shape[1] != cfg.text_dim)
    bad_ckpt(st, "text_embedding.0.weight shape mismatch");
  if (time0_w.shape.size() != 2 || time0_w.shape[0] != cfg.dim || time0_w.shape[1] <= 0 || (time0_w.shape[1] % 2) != 0)
    bad_ckpt(st, "time_embedding.0.weight shape mismatch");
  cfg.freq_dim = static_cast<int>(time0_w.shape[1]);
  if (head_w.shape.size() != 2 || head_w.shape[0] != 4 * cfg.out_channels || head_w.shape[1] != cfg.dim)
    bad_ckpt(st, "head.head.weight shape mismatch");

  cfg.depth = 0;
  while (st.has(pfx + "blocks." + std::to_string(cfg.depth) + ".self_attn.q.weight")) ++cfg.depth;
  if (cfg.depth <= 0) bad_ckpt(st, "no contiguous blocks.<i>.self_attn.q.weight found");

  const TensorView& ffn0_w = quant::require_tensor(st, pfx + "blocks.0.ffn.0.weight");
  if (ffn0_w.shape.size() != 2 || ffn0_w.shape[1] != cfg.dim || ffn0_w.shape[0] <= 0)
    bad_ckpt(st, "invalid blocks.0.ffn.0.weight shape");
  cfg.ffn_dim = static_cast<int>(ffn0_w.shape[0]);

  const TensorView& q0 = quant::require_tensor(st, pfx + "blocks.0.self_attn.q.weight");
  if (q0.dtype == Dtype::i8) {
    cfg.weight_format = linear::Format::int8;
    try {
      for (int i = 0; i < cfg.depth; ++i) {
        const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
        for (const char* stem : {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q",
                                 "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0"}) {
          quant::verify_convrot_256(st, bp + stem, cfg.dim);
        }
        quant::verify_convrot_256(st, bp + "ffn.2", cfg.ffn_dim);
      }
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "upscaler");
    }
  } else if (q0.dtype == Dtype::bf16 || q0.dtype == Dtype::f16 || q0.dtype == Dtype::f32) {
    cfg.weight_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, "unsupported weight dtype " + std::string(dtype_name(q0.dtype)));
  }

  return cfg;
}

FlashConfig probe_flash_config(const Safetensors& st, int expected_upscale_factor) {
  const auto& meta = st.metadata();
  const auto cfg_it = meta.find("config");
  if (cfg_it == meta.end() || cfg_it->second.empty()) {
    bad_ckpt(st, "RelayVSR Flash VAE is missing required __metadata__.config JSON (upscale_factor check)");
  }

  FlashConfig cfg{};
  try {
    const nlohmann::json j = nlohmann::json::parse(cfg_it->second);
    if (!j.contains("upscale_factor") || !j["upscale_factor"].is_number_integer()) {
      bad_ckpt(st, "RelayVSR Flash VAE metadata config is missing integer upscale_factor");
    }
    cfg.upscale_factor = j["upscale_factor"].get<int>();
    if (j.contains("spatial_attention") && j["spatial_attention"].is_object()) {
      const auto& sa = j["spatial_attention"];
      if (sa.contains("video_window_size") && sa["video_window_size"].is_array() && sa["video_window_size"].size() == 2) {
        cfg.vid_win_h = sa["video_window_size"][0].get<int>();
        cfg.vid_win_w = sa["video_window_size"][1].get<int>();
      }
      if (sa.contains("condition_self_window_size") && sa["condition_self_window_size"].is_array() &&
          sa["condition_self_window_size"].size() == 2) {
        cfg.cond_win_h = sa["condition_self_window_size"][0].get<int>();
        cfg.cond_win_w = sa["condition_self_window_size"][1].get<int>();
      }
    }
  } catch (const parse::ValidationError&) {
    throw;
  } catch (const std::exception& e) {
    bad_ckpt(st, std::string("failed to parse Flash VAE metadata config JSON: ") + e.what());
  }

  if (cfg.upscale_factor != expected_upscale_factor) {
    bad_ckpt(st, "Flash VAE upscale_factor (x" + std::to_string(cfg.upscale_factor) +
                     ") does not match DiT upscale_factor (x" + std::to_string(expected_upscale_factor) + ")");
  }
  if (cfg.upscale_factor != 2 && cfg.upscale_factor != 4) {
    bad_ckpt(st, "Flash VAE upscale_factor x" + std::to_string(cfg.upscale_factor) + " is not supported");
  }
  cfg.latent_stride = 16 / cfg.upscale_factor;

  const TensorView& c_proj = quant::require_tensor(st, "condition_encoder.projection.weight");
  const TensorView& lr0 = quant::require_tensor(st, "lr_encoder.layers.0.weight");
  const TensorView& lr6 = quant::require_tensor(st, "lr_encoder.layers.6.weight");
  const TensorView& sh0 = quant::require_tensor(st, "spatial_head.0.weight");
  const TensorView& rp = quant::require_tensor(st, "residual_projection.weight");
  const TensorView& kn0 = quant::require_tensor(st, "backbone.blocks.0.attention.key_norm.weight");
  const TensorView& ck0 = quant::require_tensor(st, "backbone.blocks.0.attention.condition_key.weight");
  const TensorView& ff0 = quant::require_tensor(st, "backbone.blocks.0.feed_forward.gate_up_proj.weight");

  if (c_proj.shape.size() != 4 || c_proj.shape[2] != 1 || c_proj.shape[3] != 1)
    bad_ckpt(st, "condition_encoder.projection.weight must be 1x1 conv");
  cfg.dim = static_cast<int>(c_proj.shape[0]);
  cfg.latent_channels = static_cast<int>(c_proj.shape[1]);
  if (lr0.shape.size() != 4 || lr0.shape[1] != 3 || lr0.shape[2] != 3 || lr0.shape[3] != 3)
    bad_ckpt(st, "lr_encoder.layers.0.weight shape mismatch");
  if (lr6.shape.size() != 4 || lr6.shape[0] != cfg.dim)
    bad_ckpt(st, "lr_encoder.layers.6.weight shape mismatch");
  if (kn0.shape.size() != 1 || kn0.shape[0] <= 0 || (cfg.dim % kn0.shape[0]) != 0)
    bad_ckpt(st, "backbone.blocks.0.attention.key_norm.weight shape mismatch");
  cfg.head_dim = static_cast<int>(kn0.shape[0]);
  cfg.num_heads = cfg.dim / cfg.head_dim;
  if (ck0.shape.size() != 2 || ck0.shape[1] != cfg.dim || (ck0.shape[0] % cfg.head_dim) != 0)
    bad_ckpt(st, "backbone.blocks.0.attention.condition_key.weight shape mismatch");
  cfg.kv_groups = static_cast<int>(ck0.shape[0]) / cfg.head_dim;
  if (cfg.kv_groups <= 0 || (cfg.num_heads % cfg.kv_groups) != 0)
    bad_ckpt(st, "invalid Flash VAE GQA head ratio");
  if (ff0.shape.size() != 2 || ff0.shape[1] != cfg.dim || (ff0.shape[0] % 2) != 0)
    bad_ckpt(st, "backbone.blocks.0.feed_forward.gate_up_proj.weight shape mismatch");
  cfg.hidden_dim = static_cast<int>(ff0.shape[0]) / 2;
  if (sh0.shape.size() != 2 || sh0.shape[1] != cfg.dim)
    bad_ckpt(st, "spatial_head.0.weight shape mismatch");
  cfg.spatial_head_dim = static_cast<int>(sh0.shape[0]);
  if (rp.shape.size() != 2 || rp.shape[0] != k_flash_residual_channels || rp.shape[1] != cfg.spatial_head_dim)
    bad_ckpt(st, "residual_projection.weight shape mismatch");

  cfg.depth = 0;
  while (st.has("backbone.blocks." + std::to_string(cfg.depth) + ".attention.query.weight")) ++cfg.depth;
  if (cfg.depth <= 0) bad_ckpt(st, "no contiguous backbone.blocks.<i> found in Flash VAE");

  return cfg;
}

engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept {
  engine::ModelSpec ms;
  ms.family = "relayvsr";
  ms.total_blocks = arch.depth;
  ms.spatial_multiple = 16;
  ms.latent_channels = arch.in_channels;
  ms.default_fps = 0.f;
  ms.supports_video = true;
  ms.supports_audio = false;
  ms.requires_prompt = false;
  ms.is_upscaler = true;
  ms.supports_image = true;
  ms.supports_streaming_source = true;
  ms.supports_streaming_sink = true;
  return ms;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  return probe_model_spec(*arch);
}

Options parse(const engine::Options& base) {
  Options opts;
  const engine::upscaler::CommonOptions common = engine::upscaler::parse_common_options(base);
  opts.quant = common.quant;
  if (!base.upscaler) return opts;
  opts.vae = common.vae;
  opts.scale = common.scale;
  const engine::UpscalerSpec& us = *base.upscaler;

  for (const auto& [k, v] : us.params) {
    if (k == "detail") {
      const float d = number<float>("upscaler:detail", v, v);
      if (!std::isfinite(d) || d < 0.0f || d > 1.0f) fail("upscaler:detail", v, "must be in [0, 1]");
      opts.detail = d;
    } else if (k == "interval") {
      const int iv = number<int>("upscaler:interval", v, v);
      if (iv < 1) fail("upscaler:interval", v, "must be an integer >= 1");
      opts.interval = iv;
    } else if (k == "seed") {
      opts.seed = number<std::uint64_t>("upscaler:seed", v, v);
    } else if (k == "quant") {
      opts.quant = quant::parse_dit_quant(v);
    } else {
      fail("upscaler", k + "=" + v,
           "unsupported RelayVSR modifier '" + k + "' (allowed: x2, x4, detail=, interval=, vae=, quant=, seed=)");
    }
  }
  return opts;
}

void check_scale_match(const Options& opts, int upscale_factor) {
  if (!opts.scale || std::fabs(*opts.scale - float(upscale_factor)) <= 1e-3f) return;
  throw parse::ValidationError("relayvsr: requested scale x" + std::to_string(int(*opts.scale + 0.5f)) +
                                   " does not match checkpoint upscale_factor x" + std::to_string(upscale_factor) +
                                   " (use --upscaler relayvsr-x2 or relayvsr-x4 to pick the matching weights)",
                               "upscaler");
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  return quant::resolve_dit_weight_format(arch.weight_format, opts.quant, arch.dim, arch.ffn_dim, "relayvsr",
                                          "ffn_dim");
}

fs::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots) {
  const std::string low = ascii_lower(alias);
  static constexpr std::string_view k_folders[] = {"diffusion_models", "upscale_models"};
  if (low == "relayvsr" || low == "relayvsr-x2" || low == "relayvsr_x2") {
    static constexpr std::string_view k_pref[] = {
        "relayvsr_x2_lightx2v_int8_convrot.safetensors",
        "relayvsr_x2_lightx2v_bf16.safetensors",
        "relayvsr_x2_lightx2v_fp16.safetensors",
    };
    const fs::path exact =
        quant::find_matching_safetensors(roots, k_folders, k_pref, "relayvsr", "x2", "vae", "flash");
    if (!exact.empty()) return exact;
    return quant::find_matching_safetensors(roots, k_folders, k_pref, "relayvsr", "", "vae", "flash");
  }
  if (low == "relayvsr-x4" || low == "relayvsr_x4") {
    static constexpr std::string_view k_pref[] = {
        "relayvsr_x4_lightx2v_int8_convrot.safetensors",
        "relayvsr_x4_lightx2v_bf16.safetensors",
        "relayvsr_x4_lightx2v_fp16.safetensors",
    };
    return quant::find_matching_safetensors(roots, k_folders, k_pref, "relayvsr", "x4", "vae", "flash");
  }
  return {};
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, int upscale_factor, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!opts.vae.empty()) return parse::resolve_model(opts.vae, "vae", roots, "relayvsr vae", true, emit_log);

  const std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"vae", "."};
  const std::string tag = "x" + std::to_string(upscale_factor);
  const std::string p0 = "relayvsr_flash_vae_" + tag + "_fp32.safetensors";
  const std::string p1 = "relayvsr_flash_vae_" + tag + "_bf16.safetensors";
  const std::string p2 = "relayvsr_flash_vae_" + tag + "_fp16.safetensors";
  const std::string_view k_pref[] = {p0, p1, p2};
  const fs::path found = quant::find_matching_safetensors(search, k_folders, k_pref, "relayvsr", tag, "lightx2v", "");
  if (!found.empty()) return found;
  return quant::find_matching_safetensors(search, k_folders, k_pref, "relayvsr", "flash", "", "");
}

void validate(const engine::Options& base) {
  engine::upscaler::validate_common_options(base, "relayvsr");

  const Options opts = parse(base);
  if (!base.checkpoint.empty()) {
    int upscale_factor = 2;
    std::error_code ec;
    if (fs::is_regular_file(base.checkpoint, ec) && !ec) {
      const Safetensors st(base.checkpoint);
      const auto arch = probe_arch(st);
      if (arch) {
        upscale_factor = arch->upscale_factor;
        (void)resolve_weight_format(*arch, opts);
        check_scale_match(opts, upscale_factor);
      }
    }
    const fs::path vae_path = resolve_vae_path(base, opts, upscale_factor, false);
    if (vae_path.empty()) {
      throw parse::ValidationError(
          "relayvsr: Flash VAE not found (place relayvsr_flash_vae_x" + std::to_string(upscale_factor) +
              "_fp32.safetensors in vae/ or pass :vae=<path>)",
          "upscaler");
    }
    if (!fs::is_regular_file(vae_path, ec) || ec)
      throw parse::ValidationError("relayvsr: Flash VAE file not found: " + vae_path.string(), "upscaler");
  }
}

}
