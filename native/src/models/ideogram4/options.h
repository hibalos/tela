#pragma once

#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/ideogram4/config.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::ideogram4 {

struct Options {
  std::filesystem::path vae;
  bool snapback = true;
  int steps = k_default_steps;
  std::optional<linear::Format> dit_quant;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool has_explicit_text_precision = false;
  std::filesystem::path canvas;
  engine::MaskSpec mask;
  float denoise = 1.f;
  engine::DiffDiffusion diff_diffusion = engine::DiffDiffusion::auto_;
  bool is_facefix = false;
  bool has_step_preview = false;
  double megapixels = 0.0;
  bool has_explicit_megapixels = false;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);
linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);

std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base, const Options& opts,
                                                bool emit_log = true);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

double ndtri(double p) noexcept;
std::vector<float> logit_normal_schedule(int height, int width, int steps = k_default_steps, double mu = k_default_mu,
                                         double std = k_default_std, double alpha = k_default_alpha);
float bf16_round_f32(float x) noexcept;
std::vector<__nv_bfloat16> build_sinusoidal_embeddings(std::span<const float> t_values, int emb_dim);

struct CanvasState {
  bool active = false;
  int width = 0;
  int height = 0;
  int render_w = 0;
  int render_h = 0;
  std::vector<std::uint8_t> orig_rgb;
  std::vector<float> orig_mask;
  engine::inpaint::CropPlan crop_plan{};
  std::vector<std::uint8_t> render_rgb;
  std::vector<float> render_mask;
};

CanvasState prepare_canvas(const Options& opts, int req_w, int req_h);
std::pair<int, int> snap_reference_size(int width, int height);
void check_image_size(std::string_view name, int width, int height);
std::string format_prompt(std::string_view prompt, bool has_refs);
void denoised_latent_2x2(std::span<const float> z, std::span<const float> v, float remaining, int grid_h, int grid_w,
                         int ae_ch, std::vector<float>& out_chw);
std::vector<float> norm_patchify_2x2(std::span<const float> z_chw, int grid_h, int grid_w, int ae_ch);
std::vector<float> patchify_mask_2x2(std::span<const float> mask_ae, int grid_h, int grid_w, int ae_ch);

}
