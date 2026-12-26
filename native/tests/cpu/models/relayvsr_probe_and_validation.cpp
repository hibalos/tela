#include "common/test_support.h"

#include "core/os.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/relayvsr/options.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::models::relayvsr;

using check::TempDir;

void write_synthetic_dit(const fs::path& path, const std::string& pfx, int upscale_factor, bool int8_mode,
                         const std::string& quant_json = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})") {
  constexpr int D = 256;
  constexpr int FFN = 256;
  constexpr int DEPTH = 2;
  const int lq_c_in = 3 * (4 * upscale_factor) * (4 * upscale_factor);

  std::vector<std::vector<std::uint16_t>> bf16s;
  std::vector<std::vector<std::int8_t>> i8s;
  std::vector<std::vector<float>> f32s;
  std::vector<std::vector<std::uint8_t>> u8s;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    bf16s.emplace_back(n, 0);
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::bf16, std::move(shape),
                                    reinterpret_cast<const std::byte*>(bf16s.back().data()), n * 2});
  };
  auto add_lin = [&](const std::string& stem, int rows, int cols, bool quant) {
    if (quant) {
      i8s.emplace_back(std::size_t(rows) * cols, 0);
      entries.emplace_back(stem + ".weight",
                           TensorView{Dtype::i8, {rows, cols},
                                      reinterpret_cast<const std::byte*>(i8s.back().data()), i8s.back().size()});
      f32s.emplace_back(static_cast<std::size_t>(rows), 1.0f);
      entries.emplace_back(stem + ".weight_scale",
                           TensorView{Dtype::f32, {rows, 1},
                                      reinterpret_cast<const std::byte*>(f32s.back().data()),
                                      f32s.back().size() * sizeof(float)});
      u8s.emplace_back(quant_json.begin(), quant_json.end());
      entries.emplace_back(stem + ".comfy_quant",
                           TensorView{Dtype::u8, {static_cast<std::int64_t>(u8s.back().size())},
                                      reinterpret_cast<const std::byte*>(u8s.back().data()), u8s.back().size()});
    } else {
      add_bf16(stem + ".weight", {rows, cols});
    }
    add_bf16(stem + ".bias", {rows});
  };

  add_bf16(pfx + "positive_conditioning", {8, 64});
  add_bf16(pfx + "lq_proj_in.conv1.weight", {32, lq_c_in, 1, 1});
  add_bf16(pfx + "lq_proj_in.conv1.bias", {32});
  add_bf16(pfx + "lq_proj_in.norm1.weight", {32});
  add_bf16(pfx + "lq_proj_in.conv2.weight", {D, 32, 3, 3});
  add_bf16(pfx + "lq_proj_in.conv2.bias", {D});
  add_bf16(pfx + "lq_proj_in.norm2.weight", {D});
  add_lin(pfx + "lq_proj_in.linear", D, D, false);
  add_bf16(pfx + "patch_embedding.weight", {D, 48, 1, 2, 2});
  add_bf16(pfx + "patch_embedding.bias", {D});
  add_lin(pfx + "text_embedding.0", D, 64, false);
  add_lin(pfx + "text_embedding.2", D, D, false);
  add_lin(pfx + "time_embedding.0", D, 64, false);
  add_lin(pfx + "time_embedding.2", D, D, false);
  add_lin(pfx + "time_projection.1", 6 * D, D, false);
  add_bf16(pfx + "head.modulation", {1, 2, D});
  add_lin(pfx + "head.head", 192, D, false);

  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
    add_bf16(bp + "modulation", {1, 6, D});
    add_bf16(bp + "self_attn.norm_q.weight", {D});
    add_bf16(bp + "self_attn.norm_k.weight", {D});
    add_bf16(bp + "cross_attn.norm_q.weight", {D});
    add_bf16(bp + "cross_attn.norm_k.weight", {D});
    add_bf16(bp + "norm3.weight", {D});
    add_bf16(bp + "norm3.bias", {D});
    for (const char* s : {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
                          "cross_attn.v", "cross_attn.o"}) {
      add_lin(bp + s, D, D, int8_mode);
    }
    add_lin(bp + "ffn.0", FFN, D, int8_mode);
    add_lin(bp + "ffn.2", D, FFN, int8_mode);
  }
  write_safetensors(path, entries);
}

void write_synthetic_flash_vae(const fs::path& path, const std::string& meta_cfg_json, bool include_aux_rgb = true) {
  constexpr int D = 512;
  constexpr int KV = 128;
  constexpr int HID = 128;
  std::vector<std::vector<float>> f32s;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    f32s.emplace_back(n, 0.0f);
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape),
                                    reinterpret_cast<const std::byte*>(f32s.back().data()), n * sizeof(float)});
  };
  add_f32("lr_encoder.layers.0.weight", {64, 3, 3, 3});
  add_f32("lr_encoder.layers.0.bias", {64});
  add_f32("lr_encoder.layers.2.weight", {128, 64, 3, 3});
  add_f32("lr_encoder.layers.2.bias", {128});
  add_f32("lr_encoder.layers.4.weight", {128, 128, 3, 3});
  add_f32("lr_encoder.layers.4.bias", {128});
  add_f32("lr_encoder.layers.6.weight", {D, 128, 1, 1});
  add_f32("lr_encoder.layers.6.bias", {D});
  add_f32("lr_encoder.norm.weight", {D});
  add_f32("condition_encoder.projection.weight", {D, 48, 1, 1});
  add_f32("condition_encoder.projection.bias", {D});
  add_f32("condition_encoder.norm.weight", {D});
  add_f32("video_type_embedding", {1, 1, D});
  add_f32("condition_type_embedding", {1, 1, D});
  add_f32("spatial_head.0.weight", {256, D});
  add_f32("spatial_head.0.bias", {256});
  add_f32("residual_projection.weight", {768, 256});
  add_f32("residual_projection.bias", {768});
  if (include_aux_rgb) {
    add_f32("condition_rgb_projection.weight", {768, 256});
    add_f32("condition_rgb_projection.bias", {768});
  }
  const std::string bp = "backbone.blocks.0.";
  add_f32(bp + "attention_norm.weight", {D});
  add_f32(bp + "feed_forward_norm.weight", {D});
  add_f32(bp + "attention.query.weight", {D, D});
  add_f32(bp + "attention.query.bias", {D});
  add_f32(bp + "attention.key.weight", {KV, D});
  add_f32(bp + "attention.key.bias", {KV});
  add_f32(bp + "attention.value.weight", {KV, D});
  add_f32(bp + "attention.value.bias", {KV});
  add_f32(bp + "attention.condition_key.weight", {KV, D});
  add_f32(bp + "attention.condition_key.bias", {KV});
  add_f32(bp + "attention.condition_value.weight", {KV, D});
  add_f32(bp + "attention.condition_value.bias", {KV});
  add_f32(bp + "attention.key_norm.weight", {64});
  add_f32(bp + "attention.value_norm.weight", {64});
  add_f32(bp + "attention.output.weight", {D, D});
  add_f32(bp + "attention.output.bias", {D});
  add_f32(bp + "feed_forward.gate_up_proj.weight", {2 * HID, D});
  add_f32(bp + "feed_forward.down.weight", {D, HID});

  std::vector<std::pair<std::string, std::string>> meta;
  if (!meta_cfg_json.empty()) meta.emplace_back("config", meta_cfg_json);
  write_safetensors(path, entries, meta);
}

void test_non_poisoning_probe() {
  TempDir td("probe");
  std::vector<float> dummy(16, 0.0f);
  std::vector<std::pair<std::string, TensorView>> other_entries = {
      {"blocks.0.attn.qkv.weight",
       TensorView{Dtype::f32, {4, 4}, reinterpret_cast<const std::byte*>(dummy.data()), dummy.size() * 4}},
  };
  const fs::path h3_like = td.dir / "other.safetensors";
  write_safetensors(h3_like, other_entries);
  const Safetensors st_other(h3_like);
  require(!probe_arch(st_other).has_value(), "non-RelayVSR checkpoint must return nullopt");
  require(!probe_model_spec(st_other).has_value(), "non-RelayVSR ModelSpec must return nullopt");

  const fs::path ok_i8 = td.dir / "relayvsr_x2_i8.safetensors";
  write_synthetic_dit(ok_i8, "", 2, true);
  const Safetensors st_i8(ok_i8);
  const auto arch = probe_arch(st_i8);
  require(arch.has_value(), "valid INT8 RelayVSR x2 must probe");
  require(arch->upscale_factor == 2 && arch->latent_stride == 8, "upscale_factor x2");
  require(arch->depth == 2 && arch->dim == 256 && arch->heads == 2, "arch dims");
  require(arch->weight_format == linear::Format::int8, "int8 detected");
  const auto ms = probe_model_spec(st_i8);
  require(ms.has_value() && ms->is_upscaler && ms->supports_video && ms->supports_image && !ms->requires_prompt &&
              ms->supports_streaming_source && ms->supports_streaming_sink,
          "ModelSpec flags including streaming source/sink");

  const fs::path pfx_bf16 = td.dir / "relayvsr_x2_pfx.safetensors";
  write_synthetic_dit(pfx_bf16, "model.diffusion_model.", 2, false);
  const Safetensors st_bf16(pfx_bf16);
  const auto arch_bf = probe_arch(st_bf16);
  require(arch_bf.has_value() && arch_bf->prefix == "model.diffusion_model." &&
              arch_bf->weight_format == linear::Format::bf16,
          "prefixed BF16 RelayVSR probe");

  const fs::path bad_quant = td.dir / "relayvsr_bad_quant.safetensors";
  write_synthetic_dit(bad_quant, "", 2, true, R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256})");
  require(!error_of([&] { (void)probe_arch(Safetensors(bad_quant)); }).empty(), "reject unsupported int8 format");

  const fs::path dit_x4 = td.dir / "relayvsr_x4.safetensors";
  write_synthetic_dit(dit_x4, "", 4, false);
  const auto arch_x4 = probe_arch(Safetensors(dit_x4));
  require(arch_x4.has_value() && arch_x4->upscale_factor == 4 && arch_x4->latent_stride == 4,
          "x4 RelayVSR probe (latent stride 4)");

  const fs::path dit_x8 = td.dir / "relayvsr_x8.safetensors";
  write_synthetic_dit(dit_x8, "", 8, false);
  require(!error_of([&] { (void)probe_arch(Safetensors(dit_x8)); }).empty(), "reject unsupported x8");
}

void test_flash_vae_metadata_and_validation() {
  TempDir td("vae");
  const fs::path vae_ok = td.dir / "flash_x2.safetensors";
  write_synthetic_flash_vae(vae_ok, R"({"upscale_factor":2,"spatial_attention":{"video_window_size":[24,24],"condition_self_window_size":[48,48]}})", true);
  const FlashConfig fc = probe_flash_config(Safetensors(vae_ok), 2);
  require(fc.upscale_factor == 2 && fc.latent_stride == 8 && fc.depth == 1 && fc.num_heads == 8 && fc.kv_groups == 2,
          "valid Flash VAE metadata & shapes (auxiliary condition_rgb_projection ignored)");

  const fs::path vae_x4 = td.dir / "flash_x4.safetensors";
  write_synthetic_flash_vae(vae_x4, R"({"upscale_factor":4})");
  const FlashConfig fc4 = probe_flash_config(Safetensors(vae_x4), 4);
  require(fc4.upscale_factor == 4 && fc4.latent_stride == 4, "valid x4 Flash VAE metadata (latent stride 4)");
  require(!error_of([&] { (void)probe_flash_config(Safetensors(vae_x4), 2); }).empty(),
          "x4 Flash VAE must fail fast against x2 DiT");
  require(!error_of([&] { (void)probe_flash_config(Safetensors(vae_ok), 4); }).empty(),
          "x2 Flash VAE must fail fast against x4 DiT");

  const fs::path vae_x8 = td.dir / "flash_x8.safetensors";
  write_synthetic_flash_vae(vae_x8, R"({"upscale_factor":8})");
  require(!error_of([&] { (void)probe_flash_config(Safetensors(vae_x8), 8); }).empty(),
          "reject unsupported x8 Flash VAE");

  const fs::path vae_nometa = td.dir / "flash_nometa.safetensors";
  write_synthetic_flash_vae(vae_nometa, "");
  require(!error_of([&] { (void)probe_flash_config(Safetensors(vae_nometa), 2); }).empty(),
          "missing Flash VAE metadata must fail fast");
}

void test_options_and_aliases() {
  TempDir td("alias");
  fs::create_directories(td.dir / "diffusion_models");
  fs::create_directories(td.dir / "vae");
  const fs::path dit_p = td.dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors";
  const fs::path vae_p = td.dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors";
  write_synthetic_dit(dit_p, "", 2, true);
  write_synthetic_flash_vae(vae_p, R"({"upscale_factor":2})");

  const fs::path dit_x4_p = td.dir / "diffusion_models" / "relayvsr_x4_lightx2v_int8_convrot.safetensors";
  const fs::path vae_x4_p = td.dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors";
  write_synthetic_dit(dit_x4_p, "", 4, true);
  write_synthetic_flash_vae(vae_x4_p, R"({"upscale_factor":4})");

  const parse::ModelRoot root{td.dir, "test"};
  require(resolve_alias("relayvsr", {&root, 1}) == dit_p, "relayvsr alias");
  require(resolve_alias("relayvsr-x2", {&root, 1}) == dit_p, "relayvsr-x2 alias");
  require(resolve_alias("relayvsr-x4", {&root, 1}) == dit_x4_p, "relayvsr-x4 alias");
  require(resolve_alias("seedvr2", {&root, 1}).empty(), "non-relayvsr alias returns empty");

  engine::Options base;
  base.checkpoint = dit_p;
  base.models = td.dir;
  base.has_explicit_models = true;
  base.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:x2:detail=0.75:interval=10:seed=123:quant=int8");
  const Options opts = tela::models::relayvsr::parse(base);
  require(opts.scale && *opts.scale == 2.0f, "scale x2");
  require(opts.detail == 0.75f && opts.interval == 10 && opts.seed && *opts.seed == 123, "parsed modifiers");
  require(opts.quant && *opts.quant == linear::Format::int8, "quant int8");
  require(resolve_vae_path(base, opts, 2) == vae_p, "auto-discovered Flash VAE");
  require(resolve_vae_path(base, opts, 4) == vae_x4_p, "auto-discovered x4 Flash VAE");
  validate(base);

  engine::Options bad_scale = base;
  bad_scale.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:x4");
  require(!error_of([&] { validate(bad_scale); }).empty(), "reject x4 on x2 checkpoint");

  engine::Options x4 = base;
  x4.checkpoint = dit_x4_p;
  x4.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:x4");
  validate(x4);
  const Options x4_opts = tela::models::relayvsr::parse(x4);
  require(x4_opts.scale && *x4_opts.scale == 4.0f, "scale x4 on x4 checkpoint");
  engine::Options x2_on_x4 = x4;
  x2_on_x4.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:x2");
  require(!error_of([&] { validate(x2_on_x4); }).empty(), "reject x2 on x4 checkpoint");

  engine::Options bad_param = base;
  bad_param.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:bogus=1");
  require(!error_of([&] { (void)tela::models::relayvsr::parse(bad_param); }).empty(), "reject unknown modifier");

  engine::Options bad_detail = base;
  bad_detail.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:detail=1.5");
  require(!error_of([&] { (void)tela::models::relayvsr::parse(bad_detail); }).empty(), "reject detail > 1");

  engine::Options bad_q = base;
  bad_q.upscaler = engine::parse_upscaler_spec("upscaler", "relayvsr:quant=bf16");
  require(!error_of([&] { validate(bad_q); }).empty(), "reject :quant=bf16 on I8 checkpoint");

  ArchConfig bf_arch{};
  bf_arch.dim = 3072;
  bf_arch.ffn_dim = 14336;
  bf_arch.weight_format = linear::Format::bf16;
  Options def_opts{};
  require(resolve_weight_format(bf_arch, def_opts) == linear::Format::int8,
          "BF16 256-aligned RelayVSR defaults to INT8");
  def_opts.quant = linear::Format::bf16;
  require(resolve_weight_format(bf_arch, def_opts) == linear::Format::bf16,
          "BF16 RelayVSR :quant=bf16 opts out to BF16");
}

}

int main() {
  return check::run("relayvsr_probe_and_validation", [] {
    test_non_poisoning_probe();
    test_flash_vae_metadata_and_validation();
    test_options_and_aliases();
  });
}
