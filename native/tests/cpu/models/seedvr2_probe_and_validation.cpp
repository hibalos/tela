#include "common/test_support.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/options.h"
#include "models/seedvr2/pipeline.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::models::seedvr2;

using check::TempDir;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs)
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  write_safetensors(path, views);
}

TensorBuf dummy(std::string name, Dtype dt, std::vector<std::int64_t> shape) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  const std::size_t esz = (dt == Dtype::f32) ? 4 : ((dt == Dtype::f16 || dt == Dtype::bf16) ? 2 : 1);
  return {std::move(name), dt, std::move(shape), std::vector<std::byte>(n * esz, std::byte{0})};
}

TensorBuf u8_str(std::string name, std::string_view s) {
  std::vector<std::byte> b(s.size());
  std::memcpy(b.data(), s.data(), s.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(b)};
}

std::vector<TensorBuf> make_synthetic_seedvr2(const std::string& pfx, int depth, int mm_layers, int dim, int mlp_hidden,
                                              bool swiglu, bool is_i8, bool has_out_norm, int freqs_n,
                                              std::string_view cq_json = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})") {
  std::vector<TensorBuf> t;
  t.push_back(dummy(pfx + "positive_conditioning", Dtype::bf16, {4, 5120}));
  t.push_back(dummy(pfx + "negative_conditioning", Dtype::bf16, {6, 5120}));
  t.push_back(dummy(pfx + "vid_in.proj.weight", Dtype::f16, {dim, 132}));
  t.push_back(dummy(pfx + "vid_out.proj.weight", Dtype::f16, {64, dim}));
  t.push_back(dummy(pfx + "txt_in.weight", Dtype::f16, {dim, 5120}));
  t.push_back(dummy(pfx + "emb_in.proj_out.weight", Dtype::f16, {6 * dim, dim}));
  if (has_out_norm) {
    t.push_back(dummy(pfx + "vid_out_norm.weight", Dtype::f16, {dim}));
    t.push_back(dummy(pfx + "vid_out_ada.out_scale", Dtype::f16, {dim}));
    t.push_back(dummy(pfx + "vid_out_ada.out_shift", Dtype::f16, {dim}));
  }
  auto add_lin = [&](const std::string& stem, int r, int c) {
    if (is_i8) {
      t.push_back(dummy(stem + ".weight", Dtype::i8, {r, c}));
      t.push_back(dummy(stem + ".weight_scale", Dtype::f32, {r, 1}));
      t.push_back(u8_str(stem + ".comfy_quant", cq_json));
    } else {
      t.push_back(dummy(stem + ".weight", Dtype::f16, {r, c}));
    }
  };
  for (int i = 0; i < depth; ++i) {
    const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
    t.push_back(dummy(bp + "attn.rope.rope.freqs", Dtype::f16, {freqs_n}));
    const bool shared = (i >= mm_layers);
    const std::vector<const char*> brs = shared ? std::vector<const char*>{"all"}
                                                : std::vector<const char*>{"vid", "txt"};
    for (const char* b : brs) {
      t.push_back(dummy(bp + "attn.norm_q." + b + ".weight", Dtype::f16, {128}));
      add_lin(bp + "attn.proj_qkv." + b, 3 * dim, dim);
      add_lin(bp + "attn.proj_out." + b, dim, dim);
      if (swiglu) add_lin(bp + "mlp." + b + ".proj_in_gate", mlp_hidden, dim);
      add_lin(bp + "mlp." + b + ".proj_in", mlp_hidden, dim);
      add_lin(bp + "mlp." + b + ".proj_out", dim, mlp_hidden);
    }
  }
  return t;
}

void test_probe_variants() {
  TempDir td("seedvr2_probe");

  // 1. 3B INT8-ConvRot (scaled down to dim=256 so file is tiny, 2 blocks, mm=1)
  {
    const fs::path p = td.dir / "seedvr2_3b_mini.safetensors";
    write_pack(p, make_synthetic_seedvr2("", 2, 1, 256, 512, true, true, true, 21));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "3B INT8 must probe");
    require(arch->depth == 2 && arch->mm_layers == 1 && arch->dim == 256 && arch->heads == 2 &&
                arch->head_dim == 128 && arch->mlp_kind == MlpKind::swiglu &&
                arch->rope_kind == RopeKind::mm_lang_3d && arch->rot_dim == 126 &&
                arch->weight_format == linear::Format::int8 && arch->has_vid_out_norm && arch->is_last_layer_vid_only,
            "3B INT8 ArchConfig fields");
    const auto ms = probe_model_spec(st);
    require(ms && ms->is_upscaler && ms->supports_image && ms->supports_video && !ms->requires_prompt &&
                !ms->supports_audio && !ms->supports_streaming_source && !ms->supports_streaming_sink &&
                ms->spatial_multiple == 16 && ms->latent_channels == 16,
            "3B ModelSpec fields");
  }

  // 2. 7B Sharp FP16 (dim=3072, mm=2, GELU-tanh, pixel_3d, no vid_out_norm, is_last_layer_vid_only=false)
  {
    const fs::path p = td.dir / "seedvr2_7b_mini.safetensors";
    write_pack(p, make_synthetic_seedvr2("model.diffusion_model.", 2, 2, 3072, 256, false, false, false, 10));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "7B Sharp prefixed must probe");
    require(arch->prefix == "model.diffusion_model." && arch->dim == 3072 && arch->heads == 24 &&
                arch->mm_layers == 2 && arch->mlp_kind == MlpKind::gelu_tanh &&
                arch->rope_kind == RopeKind::pixel_3d && arch->rot_dim == 60 &&
                arch->weight_format == linear::Format::bf16 && !arch->has_vid_out_norm && !arch->is_last_layer_vid_only,
            "7B Sharp ArchConfig fields");
  }

  // 3. Alien checkpoint returns nullopt without throwing
  {
    const fs::path p = td.dir / "alien.safetensors";
    write_pack(p, {dummy("double_blocks.0.img_attn.qkv.weight", Dtype::f16, {64, 64})});
    const Safetensors st(p);
    require(!probe_arch(st).has_value(), "alien checkpoint must return nullopt");
    require(!probe_model_spec(st).has_value(), "alien checkpoint ModelSpec must return nullopt");
  }

  // 4. Corrupt SeedVR2 (asym_w4a8_int8) throws ValidationError
  {
    const fs::path p = td.dir / "corrupt_w4a8.safetensors";
    write_pack(p, make_synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21,
                                         R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256})"));
    const Safetensors st(p);
    const std::string err = error_of([&] { (void)probe_arch(st); });
    require(err.find("asym_w4a8_int8") != std::string::npos, "corrupt SeedVR2 must throw ValidationError");
  }
}

void test_family_and_validation() {
  const engine::Family fam = family();
  require(fam.options != nullptr, "family.options must be non-null (engine_serve invariant)");
  require(fam.options().empty(), "seedvr2 must register zero top-level --sr-* CLI options");
  require(fam.find_default_ckpt == nullptr, "upscaler must not hijack default checkpoint");
  require(fam.resolve_alias != nullptr, "seedvr2 must expose resolve_alias");

  TempDir td("seedvr2_val");
  fs::create_directories(td.dir / "diffusion_models");
  fs::create_directories(td.dir / "vae");
  const fs::path ckpt3b = td.dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors";
  const fs::path ckpt7b = td.dir / "diffusion_models" / "seedvr2_7b_sharp_fp16.safetensors";
  const fs::path vae = td.dir / "vae" / "seedvr2_ema_vae_fp16.safetensors";
  write_pack(ckpt3b, make_synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21));
  write_pack(ckpt7b, make_synthetic_seedvr2("", 1, 1, 3072, 256, false, false, false, 10));
  write_pack(vae, {dummy("encoder.conv_in.weight", Dtype::f16, {1, 1})});

  const parse::ModelRoot root{td.dir, "test"};
  require(resolve_alias("seedvr2", std::span(&root, 1)) == ckpt3b, "alias seedvr2 -> 3b");
  require(resolve_alias("seedvr2-3b", std::span(&root, 1)) == ckpt3b, "alias seedvr2-3b -> 3b");
  require(resolve_alias("seedvr2-7b", std::span(&root, 1)) == ckpt7b, "alias seedvr2-7b -> 7b");

  // Valid options pass
  {
    const std::vector<std::string_view> p = {"upscaler=seedvr2:x2:color-fix=lab:batch=21:overlap=2:tile=512:noise=0.5:seed=42"};
    engine::Options opts = engine::parse(p);
    opts.models = td.dir;
    opts.has_explicit_models = true;
    opts.checkpoint = ckpt3b;
    validate(opts);
    const Options s = tela::models::seedvr2::parse(opts);
    require(s.scale == 2.0f && s.color_fix == ColorFixKind::lab && s.batch_frames == 21 && s.temporal_overlap == 2 &&
                s.tile_size == 512 && s.noise_scale == 0.5f && s.seed == 42ull,
            "parsed SeedVR2 options");
  }

  // Invalid batch (not 4n+1), unknown creativity modifier, --quant dit=int4, --lora, missing VAE all fail fast
  {
    const std::vector<std::string_view> bad_batch = {"upscaler=seedvr2:x2:batch=6"};
    engine::Options o = engine::parse(bad_batch);
    require(!error_of([&] { validate(o); }).empty(), "batch=6 must fail");
  }
  {
    const std::vector<std::string_view> bad_mod = {"upscaler=seedvr2:x2:creativity=4"};
    engine::Options o = engine::parse(bad_mod);
    require(!error_of([&] { validate(o); }).empty(), "creativity=4 must fail for seedvr2");
  }
  {
    const std::vector<std::string_view> bad_q = {"upscaler=seedvr2:x2", "quant=dit=w4a4"};
    engine::Options o = engine::parse(bad_q);
    require(!error_of([&] { validate(o); }).empty(), "quant dit=w4a4 must fail");
  }
  {
    const std::vector<std::string_view> q_def = {"upscaler=seedvr2-7b"};
    engine::Options o = engine::parse(q_def);
    const Options s = tela::models::seedvr2::parse(o);
    require(!s.quant.has_value(), "default quant unset (auto -> int8)");
    ArchConfig fp16_arch{};
    fp16_arch.dim = 3072;
    fp16_arch.mlp_hidden = 12288;
    fp16_arch.weight_format = linear::Format::bf16;
    require(resolve_weight_format(fp16_arch, s) == linear::Format::int8,
            "7B FP16 defaults to on-the-fly ConvRot-256 INT8");
    const std::vector<std::string_view> q_bf16 = {"upscaler=seedvr2-7b:quant=bf16"};
    const Options s_bf16 = tela::models::seedvr2::parse(engine::parse(q_bf16));
    require(resolve_weight_format(fp16_arch, s_bf16) == linear::Format::bf16,
            "7B FP16 :quant=bf16 opts out to BF16");
    ArchConfig small_arch{};
    small_arch.dim = 64;
    small_arch.mlp_hidden = 128;
    small_arch.weight_format = linear::Format::bf16;
    require(resolve_weight_format(small_arch, s) == linear::Format::bf16,
            "non-256-aligned FP16 falls back to BF16");
  }
  {
    const std::vector<std::string_view> q_i8 = {"upscaler=seedvr2-7b:x2:quant=int8"};
    engine::Options o = engine::parse(q_i8);
    const Options s = tela::models::seedvr2::parse(o);
    require(s.quant == linear::Format::int8, ":quant=int8 parsed");
    ArchConfig fp16_arch{};
    fp16_arch.dim = 3072;
    fp16_arch.mlp_hidden = 12288;
    fp16_arch.weight_format = linear::Format::bf16;
    require(resolve_weight_format(fp16_arch, s) == linear::Format::int8, "7B FP16 -> on-the-fly INT8");
  }
  {
    const std::vector<std::string_view> q_bf16 = {"upscaler=seedvr2:x2:quant=bf16"};
    engine::Options o = engine::parse(q_bf16);
    const Options s = tela::models::seedvr2::parse(o);
    ArchConfig i8_arch{};
    i8_arch.dim = 2560;
    i8_arch.mlp_hidden = 6912;
    i8_arch.weight_format = linear::Format::int8;
    require(!error_of([&] { (void)resolve_weight_format(i8_arch, s); }).empty(),
            ":quant=bf16 on pre-quantized INT8 must fail");
  }
  {
    const std::vector<std::string_view> bad_lora = {"upscaler=seedvr2:x2", "lora=foo.safetensors"};
    engine::Options o = engine::parse(bad_lora);
    require(!error_of([&] { validate(o); }).empty(), "lora must fail for seedvr2");
  }
  {
    TempDir empty_td("seedvr2_no_vae");
    engine::Options o;
    o.models = empty_td.dir;
    o.has_explicit_models = true;
    o.checkpoint = ckpt3b;
    fs::remove(vae);
    const std::string err = error_of([&] { validate(o); });
    require(err.find("VAE") != std::string::npos, "missing VAE must fail fast");
  }
}

}

int main() {
  return check::run("seedvr2_probe_and_validation", [] {
    test_probe_variants();
    test_family_and_validation();
  });
}
