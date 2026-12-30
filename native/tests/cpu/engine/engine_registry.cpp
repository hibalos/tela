#include "common/test_support.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

void write_tensors(const fs::path& path, std::initializer_list<std::string_view> keys) {
  std::vector<std::uint16_t> w(16, 0x3f80);
  const TensorView tv{Dtype::bf16, {4, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(keys.size());
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
}

void write_sharded_dir(const fs::path& dir, std::initializer_list<std::string_view> keys) {
  fs::create_directories(dir);
  const std::string shard_name = "model-00001-of-00001.safetensors";
  write_tensors(dir / shard_name, keys);
  nlohmann::json weight_map = nlohmann::json::object();
  for (std::string_view k : keys) weight_map[std::string(k)] = shard_name;
  nlohmann::json index = {{"metadata", {{"total_size", 64}}}, {"weight_map", weight_map}};
  std::ofstream out(dir / "model.safetensors.index.json");
  out << index.dump(2);
}

struct DirGuard {
  fs::path dir;
  explicit DirGuard(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~DirGuard() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

}

int main() {
  return check::run("engine_registry", [] {
    DirGuard tmp("tela_test_registry");

    const fs::path h3_vid = tmp.dir / "tela_video.safetensors";
    write_tensors(h3_vid, {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});
    const auto p_vid = engine::probe_model(h3_vid);
    require(p_vid.has_value() && p_vid->family != nullptr, "H3 video checkpoint probed");
    require(std::string_view(p_vid->family->name) == "h3" && std::string_view(p_vid->spec.family) == "h3" &&
                p_vid->spec.supports_video && p_vid->spec.supports_audio &&
                p_vid->spec.latent_channels == 24 && std::fabs(p_vid->spec.default_fps - 24.f) < 1e-6f &&
                p_vid->total_bytes > 0,
            "H3 video ModelSpec fields");

    const fs::path h3_img = tmp.dir / "h3_image.safetensors";
    write_tensors(h3_img, {"blocks.0.attn.qkv_proj.weight"});
    const auto p_img = engine::probe_model(h3_img);
    require(p_img.has_value() && p_img->family != nullptr, "H3 image-only checkpoint probed");
    require(std::string_view(p_img->family->name) == "h3" && !p_img->spec.supports_video &&
                !p_img->spec.supports_audio && p_img->spec.default_fps == 0.f,
            "H3 image-only ModelSpec reports supports_video=false");

    const fs::path alien = tmp.dir / "flux.safetensors";
    write_tensors(alien, {"flux_double_blocks.0.weight"});
    require(!engine::probe_model(alien).has_value(), "unrecognized Flux checkpoint returns nullopt");

    const fs::path sharded = tmp.dir / "h3_sharded";
    write_sharded_dir(sharded, {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});
    const auto p_sharded = engine::probe_model(sharded);
    require(p_sharded.has_value() && std::string_view(p_sharded->family->name) == "h3" &&
                p_sharded->spec.supports_video && p_sharded->spec.supports_audio,
            "sharded index dir probed without error");

    const fs::path hf_pipe = tmp.dir / "h3_hf_pipeline";
    write_sharded_dir(hf_pipe / "transformer", {"blocks.0.attn.qkv_proj.weight"});
    const auto p_hf = engine::probe_model(hf_pipe);
    require(p_hf.has_value() && std::string_view(p_hf->family->name) == "h3" && !p_hf->spec.supports_video,
            "HF pipeline transformer/ subdir probed without error");

    {
      const fs::path h3_int8 = tmp.dir / "h3_int8.safetensors";
      std::vector<std::int8_t> w_i8(16, 1);
      std::vector<float> s_f32(1, 0.5f);
      std::vector<std::uint8_t> cq(2, 0);
      const std::vector<std::pair<std::string, TensorView>> i8_tensors = {
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::i8, {4, 4}, reinterpret_cast<const std::byte*>(w_i8.data()), w_i8.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.comfy_quant",
           {Dtype::u8, {2}, reinterpret_cast<const std::byte*>(cq.data()), cq.size()}},
          {"model.diffusion_model.audio_patch_proj.weight",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}}};
      write_safetensors(h3_int8, i8_tensors);
      const auto p_i8 = engine::probe_model(h3_int8);
      require(p_i8.has_value() && std::string_view(p_i8->family->name) == "h3" && p_i8->spec.supports_video &&
                  p_i8->spec.supports_audio,
              "quantized INT8 H3 checkpoint probed cleanly");

      const fs::path h3_nvfp4 = tmp.dir / "h3_nvfp4.safetensors";
      std::vector<std::uint8_t> w_fp4(16, 0x25u);
      std::vector<std::uint8_t> sf_fp4(4, 0x38u);
      const std::vector<std::pair<std::string, TensorView>> fp4_tensors = {
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::u8, {2, 8}, reinterpret_cast<const std::byte*>(w_fp4.data()), w_fp4.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
           {Dtype::f8_e4m3, {2, 2}, reinterpret_cast<const std::byte*>(sf_fp4.data()), sf_fp4.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale_2",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}}};
      const std::vector<std::pair<std::string, std::string>> fp4_meta = {
          {"format", "nvfp4"}, {"self_contained", "true"}};
      write_safetensors(h3_nvfp4, fp4_tensors, fp4_meta);
      const auto p_fp4 = engine::probe_model(h3_nvfp4);
      require(p_fp4.has_value() && std::string_view(p_fp4->family->name) == "h3" && !p_fp4->spec.supports_video,
              "quantized NVFP4 image H3 checkpoint probed cleanly");

      const fs::path corrupt = tmp.dir / "corrupt.safetensors";
      {
        std::ofstream bad(corrupt, std::ios::binary);
        bad << "not a valid safetensors header";
      }
      require(!engine::probe_model(corrupt).has_value(),
              "corrupt safetensors header returns nullopt cleanly in probe_model");
    }

    require(tela_abi_version() == 5u, "ABI version is 5");
    require(tela_outputs_bytes() == sizeof(tela_outputs), "tela_outputs_bytes matches sizeof(tela_outputs)");
    require(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "tela_audio_ref_bytes matches sizeof(tela_audio_ref)");
    require(tela_output_spec_bytes() == sizeof(tela_output_spec), "tela_output_spec_bytes matches sizeof(tela_output_spec)");
    require(tela_progress_event_bytes() == sizeof(tela_progress_event),
            "tela_progress_event_bytes matches sizeof(tela_progress_event)");
    tela_output_spec spec{};
    require(tela_get_output_spec(nullptr, &spec) == 1, "tela_get_output_spec(NULL, &spec) fails cleanly");

    const auto fams = engine::families();
    require(!fams.empty(), "at least one engine family is registered");
    for (const engine::Family& f : fams) {
      require(f.name && f.name[0] != '\0', "registered family has non-empty name");
      require(f.create != nullptr, std::string("family ") + f.name + " provides create()");
      perf::state().reset();
      std::unique_ptr<engine::Pipeline> pipe = f.create();
      require(pipe != nullptr, std::string("family ") + f.name + " creates pipeline");
      pipe->release_vram(nullptr);
      require(pipe->vram_mapped_bytes() == 0, std::string("family ") + f.name + " release_vram leaves 0 mapped bytes");
      require(perf::state().snapshot().heap_parks == 0,
              std::string("family ") + f.name + " release_vram performs 0 heap parks");
      const engine::Options default_opts;
      const engine::ClipScale s_def = engine::guide_decode_scale(&f, default_opts, 0.0, 0, 0);
      if (std::string_view(f.name) == "h3") {
        require(s_def.mode == engine::ClipScaleMode::max_megapixels && std::abs(s_def.max_megapixels - 0.23) < 1e-6 &&
                    std::string_view(s_def.flags) == "area",
                "h3 Family::guide_decode_scale defaults to 0.23MP area");
        const engine::ClipScale s_ref = engine::guide_decode_scale(&f, default_opts, 0.5, 0, 0);
        require(s_ref.mode == engine::ClipScaleMode::max_megapixels && std::abs(s_ref.max_megapixels - 0.5) < 1e-6,
                "h3 Family::guide_decode_scale honors explicit ref_mp");
        const std::string_view gmp_opt[] = {"guide-megapixels=0.4"};
        const engine::Options gmp_opts = engine::parse(gmp_opt);
        const engine::ClipScale s_gmp = engine::guide_decode_scale(&f, gmp_opts, 0.0, 0, 0);
        require(s_gmp.mode == engine::ClipScaleMode::max_megapixels && std::abs(s_gmp.max_megapixels - 0.4) < 1e-6,
                "h3 Family::guide_decode_scale honors guide-megapixels");
        const std::string_view remake_opt[] = {"remake=on"};
        const engine::Options remake_opts = engine::parse(remake_opt);
        const engine::ClipScale s_remake_mp = engine::guide_decode_scale(&f, remake_opts, 0.0, 0, 0);
        require(s_remake_mp.mode == engine::ClipScaleMode::max_megapixels && s_remake_mp.max_megapixels > 0.9,
                "h3 remake guide_decode_scale keeps full output megapixels when out_w/out_h unset");
        const engine::ClipScale s_remake_wh = engine::guide_decode_scale(&f, remake_opts, 0.0, 1280, 736);
        require(s_remake_wh.mode == engine::ClipScaleMode::cover && s_remake_wh.width == 1280 &&
                    s_remake_wh.height == 736,
                "h3 remake guide_decode_scale uses cover(out_w, out_h) when explicit size is set");

        const fs::path refvsr_ckpt = tmp.dir / "taomate_refvsr.safetensors";
        write_tensors(refvsr_ckpt, {"conv_in.weight", "spatial_residual.depthwise.weight"});
        const std::string refvsr_arg = "latent-upscaler=" + parse::utf8_from_path(refvsr_ckpt);
        const std::string_view refvsr_opt[] = {refvsr_arg};
        const engine::Options refvsr_opts = engine::parse(refvsr_opt);
        require(engine::guide_decode_scale(&f, refvsr_opts, 0.0, 0, 0).mode == engine::ClipScaleMode::none,
                "h3 TaoMate-RefVSR --latent-upscaler --ref guide must stay native resolution (none)");

        const std::string missing_arg = "latent-upscaler=" + parse::utf8_from_path(tmp.dir / "missing_lu.safetensors");
        const std::string_view missing_opt[] = {missing_arg};
        require(engine::guide_decode_scale(&f, engine::parse(missing_opt), 0.0, 0, 0).mode == engine::ClipScaleMode::none,
                "h3 unprobed non-split --latent-upscaler fails safe to native resolution (none)");

        const std::string split_arg = missing_arg + ":2+2";
        const std::string_view split_opt[] = {split_arg};
        const engine::ClipScale s_split = engine::guide_decode_scale(&f, engine::parse(split_opt), 0.0, 0, 0);
        require(s_split.mode == engine::ClipScaleMode::max_megapixels && std::abs(s_split.max_megapixels - 0.23) < 1e-6,
                "h3 split --latent-upscaler still downscales guide to 0.23MP");

        const fs::path plain_lu_ckpt = tmp.dir / "plain_lu.safetensors";
        write_tensors(plain_lu_ckpt, {"conv_in.weight"});
        const std::string plain_arg = "latent-upscaler=" + parse::utf8_from_path(plain_lu_ckpt);
        const std::string_view plain_opt[] = {plain_arg};
        const engine::ClipScale s_plain = engine::guide_decode_scale(&f, engine::parse(plain_opt), 0.0, 0, 0);
        require(s_plain.mode == engine::ClipScaleMode::max_megapixels && std::abs(s_plain.max_megapixels - 0.23) < 1e-6,
                "h3 non-RefVSR --latent-upscaler still downscales guide to 0.23MP");
      } else {
        require(s_def.mode == engine::ClipScaleMode::none,
                std::string("family ") + f.name + " guide_decode_scale defaults to none (native resolution)");
      }
    }
    const engine::Family default_fam{};
    const engine::Options empty_opts;
    require(engine::guide_decode_scale(&default_fam, empty_opts).mode == engine::ClipScaleMode::none &&
                engine::guide_decode_scale(nullptr, empty_opts).mode == engine::ClipScaleMode::none,
            "default/null Family::guide_decode_scale returns none");
  });
}
