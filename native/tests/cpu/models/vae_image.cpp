#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/image_vae.h"
#include "spec/render_spec.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

model::Options parse_opts(std::vector<std::string_view> pairs, model::Options base = {}) {
  return model::parse(pairs, base);
}

int main() {
  return check::run("vae_image", [] {
    {
      const model::Options def{};
      require(def.image_vae == "auto", "default image_vae must be auto");

      const model::Options off1 = parse_opts({"image_vae=off"});
      require(off1.image_vae.empty(), "image_vae=off clears path");
      const model::Options off2 = parse_opts({"image-vae=none"});
      require(off2.image_vae.empty(), "image-vae=none clears path");
      const model::Options auto1 = parse_opts({"image_vae=auto"}, off1);
      require(auto1.image_vae == "auto", "image_vae=auto restores auto");
      const model::Options custom = parse_opts({"image_vae=custom_image_vae.safetensors"});
      require(custom.image_vae == "custom_image_vae.safetensors", "explicit image_vae filename");
    }

    {
      cli::RenderSpec spec;
      cli::parse_spec_json(
          nlohmann::json::parse(R"({"refs":[],"prompt":"a portrait","frames":1,"image_vae":"off","out":"/tmp/out.png"})"),
          spec, cli::SpecMode::local_fs);
      bool found = false;
      for (const std::string& o : spec.options)
        if (o == "image-vae=off") found = true;
      require(found, "local_fs spec JSON must forward image-vae=off");

      const std::string bad = check::error_of([] {
        cli::RenderSpec s2;
        cli::parse_spec_json(nlohmann::json::parse(R"({"refs":[],"prompt":"x","image_vae":123,"out":"/tmp/o.png"})"),
                             s2, cli::SpecMode::local_fs);
      });
      require(bad.find("image_vae") != std::string::npos, "non-string image_vae must error: " + bad);
    }

    const fs::path base = fs::temp_directory_path() / ("h3_test_img_vae_" + std::to_string(os::process_id()));
    struct Guard {
      fs::path p;
      ~Guard() {
        std::error_code ec;
        fs::remove_all(p, ec);
      }
    } guard{base};

    const fs::path vae_dir = base / "vae";
    fs::create_directories(vae_dir);
    require(model::find_default_image_vae(base).empty(), "empty vae/ falls back to empty");

    const fs::path official = vae_dir / model::k_minimax_image_vae_file;
    std::ofstream(official) << "x";
    require(model::find_default_image_vae(base) == official, "auto picks official minimax when ostris absent");

    const fs::path ostris = vae_dir / model::k_ostris_image_vae_file;
    std::ofstream(ostris) << "x";
    require(model::find_default_image_vae(base) == ostris, "auto prefers ostris over official minimax");

    {
      const fs::path synth_img = base / "synth_img_vae.safetensors";
      const fs::path synth_vid = base / "synth_vid_vae.safetensors";
      const std::vector<std::uint16_t> proj_img(std::size_t(768) * 1024, 0);
      const std::vector<std::uint16_t> qkv_img(std::size_t(3072) * 1024, 0);
      const std::vector<std::uint16_t> vec_1024(1024, 0);
      const std::vector<std::pair<std::string, TensorView>> img_tensors = {
          {"post_quant_conv.weight",
           {Dtype::f16, {24, 24, 1, 1}, reinterpret_cast<const std::byte*>(vec_1024.data()), 24 * 24 * 2}},
          {"decoder.x_embedder.weight",
           {Dtype::f16, {1024, 24}, reinterpret_cast<const std::byte*>(proj_img.data()), 1024 * 24 * 2}},
          {"decoder.proj_out.weight",
           {Dtype::f16, {768, 1024}, reinterpret_cast<const std::byte*>(proj_img.data()), proj_img.size() * 2}},
          {"decoder.transformer_blocks.0.norm1.weight",
           {Dtype::f16, {1024}, reinterpret_cast<const std::byte*>(vec_1024.data()), vec_1024.size() * 2}},
          {"decoder.transformer_blocks.0.attn.to_qkv.weight",
           {Dtype::f16, {3072, 1024}, reinterpret_cast<const std::byte*>(qkv_img.data()), qkv_img.size() * 2}}};
      write_safetensors(synth_img, img_tensors);
      require(vae::ImageDecoder::is_image_vae_file(synth_img),
              "synthetic 2D image VAE safetensors must match is_image_vae_file");
      const std::size_t hb1 = vae::ImageDecoder::host_bytes(synth_img);
      const std::size_t hb2 = vae::ImageDecoder::host_bytes(synth_img);
      const std::size_t sb1 = vae::ImageDecoder::scratch_bytes(synth_img, 32, 32);
      const std::size_t sb2 = vae::ImageDecoder::scratch_bytes(synth_img, 32, 32);
      require(hb1 > 0 && hb1 == hb2 && sb1 > 0 && sb1 == sb2,
              "cached ImageDecoder host_bytes/scratch_bytes must be positive and stable");

      const std::vector<std::pair<std::string, TensorView>> vid_tensors = {
          {"decoder.proj_out.weight",
           {Dtype::f16, {3072, 1024}, reinterpret_cast<const std::byte*>(qkv_img.data()), qkv_img.size() * 2}},
          {"decoder.transformer_blocks.0.attn.to_qkv.weight",
           {Dtype::f16, {3072, 1024}, reinterpret_cast<const std::byte*>(qkv_img.data()), qkv_img.size() * 2}}};
      write_safetensors(synth_vid, vid_tensors);
      require(!vae::ImageDecoder::is_image_vae_file(synth_vid),
              "wrong-shape proj_out safetensors must NOT match is_image_vae_file");
    }

    require(!vae::ImageDecoder::is_image_vae_file(official), "non-safetensors stub must return false");
  });
}
