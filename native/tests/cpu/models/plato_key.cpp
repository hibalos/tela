#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "models/common/plato_key.h"
#include "models/h3/options.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::error_of;
using check::require;
namespace fs = std::filesystem;

tela::TensorView view_f32(const std::vector<float>& v, std::vector<std::int64_t> shape) {
  return {tela::Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)};
}

tela::TensorView view_f16(const std::vector<__half>& v, std::vector<std::int64_t> shape) {
  return {tela::Dtype::f16, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(__half)};
}

void test_comfy_schema(const fs::path& dir) {
  const std::vector<__half> w(16 * 8, __float2half_rn(0.5f));
  const std::vector<float> mx(8, 1.0f);
  const std::vector<float> my(16, -2.0f);
  const std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"weight", view_f16(w, {16, 8})},
      {"mu_x", view_f32(mx, {8})},
      {"mu_y", view_f32(my, {16})},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {{"plato.contrast", "1.25"}};
  const fs::path p = dir / "comfy_key.safetensors";
  tela::write_safetensors(p, tensors, meta);

  const tela::PlatoKey key = tela::PlatoKey::load(p, 8, 16);
  require(key.source_hidden() == 8, "comfy source_hidden");
  require(key.target_hidden() == 16, "comfy target_hidden");
  require(std::fabs(key.contrast() - 1.25f) < 1e-6f, "comfy contrast metadata");
  require(!key.has_vision(), "comfy no vision");
  require(!key.has_token0_sink(), "comfy no sink");

  require(!error_of([&] { (void)tela::PlatoKey::load(p, 12, 16); }).empty(), "source mismatch must throw");
  require(!error_of([&] { (void)tela::PlatoKey::load(p, 8, 32); }).empty(), "target mismatch must throw");
}

void test_h3_schema_and_optional_components(const fs::path& dir) {
  const std::vector<float> r(8 * 16, 0.25f);
  const std::vector<float> dmean(8, 0.5f);
  const std::vector<float> tmean(16, 1.5f);
  const std::vector<float> scale = {2.0f};
  const std::vector<float> wv(16 * 8, -0.5f);
  const std::vector<float> mxv(8, 0.1f);
  const std::vector<float> myv(16, 0.2f);
  const std::vector<float> sink(16, 3.0f);

  const fs::path p1 = dir / "h3_std_vision.safetensors";
  const std::vector<std::pair<std::string, tela::TensorView>> t1 = {
      {"R", view_f32(r, {8, 16})},
      {"donor_mean", view_f32(dmean, {8})},
      {"target_mean", view_f32(tmean, {16})},
      {"scale", view_f32(scale, {1})},
      {"weight_vision", view_f32(wv, {16, 8})},
      {"mu_x_vision", view_f32(mxv, {8})},
      {"mu_y_vision", view_f32(myv, {16})},
      {"token0_sink", view_f32(sink, {16})},
  };
  tela::write_safetensors(p1, t1);

  const tela::PlatoKey k1 = tela::PlatoKey::load(p1, 8, 16);
  require(k1.source_hidden() == 8 && k1.target_hidden() == 16, "h3 dims");
  require(k1.has_vision(), "h3 weight_vision loaded");
  require(k1.has_token0_sink(), "h3 token0_sink loaded");

  const fs::path p2 = dir / "h3_vision_r.safetensors";
  const std::vector<std::pair<std::string, tela::TensorView>> t2 = {
      {"R", view_f32(r, {8, 16})},
      {"donor_mean", view_f32(dmean, {8})},
      {"target_mean", view_f32(tmean, {16})},
      {"vision_R", view_f32(r, {8, 16})},
      {"vision_donor_mean", view_f32(mxv, {8})},
      {"vision_target_mean", view_f32(myv, {16})},
      {"token0_sink", view_f32(sink, {1, 16})},
  };
  tela::write_safetensors(p2, t2);
  const tela::PlatoKey k2 = tela::PlatoKey::load(p2, 8, 16);
  require(k2.has_vision() && k2.has_token0_sink(), "h3 vision_R + 2D sink loaded");
}

void test_invalid_schemas(const fs::path& dir) {
  const std::vector<float> dummy(8, 1.0f);
  const fs::path bad_empty = dir / "bad_empty.safetensors";
  tela::write_safetensors(bad_empty, std::vector<std::pair<std::string, tela::TensorView>>{{"foo", view_f32(dummy, {8})}});
  require(!error_of([&] { (void)tela::PlatoKey::load(bad_empty); }).empty(), "missing required keys must throw");

  const std::vector<float> w(16 * 8, 1.0f);
  const std::vector<float> mx(8, 0.0f);
  const std::vector<float> my(16, 0.0f);
  const fs::path bad_vis = dir / "bad_vis.safetensors";
  tela::write_safetensors(bad_vis, std::vector<std::pair<std::string, tela::TensorView>>{
                                     {"weight", view_f32(w, {16, 8})},
                                     {"mu_x", view_f32(mx, {8})},
                                     {"mu_y", view_f32(my, {16})},
                                     {"weight_vision", view_f32(w, {16, 8})},
                                 });
  require(!error_of([&] { (void)tela::PlatoKey::load(bad_vis, 8, 16); }).empty(), "incomplete vision must throw");

  std::vector<float> bad_mx(8, 0.0f);
  bad_mx[3] = std::numeric_limits<float>::quiet_NaN();
  const fs::path nan_file = dir / "nan.safetensors";
  tela::write_safetensors(nan_file, std::vector<std::pair<std::string, tela::TensorView>>{
                                      {"weight", view_f32(w, {16, 8})},
                                      {"mu_x", view_f32(bad_mx, {8})},
                                      {"mu_y", view_f32(my, {16})},
                                  });
  require(!error_of([&] { (void)tela::PlatoKey::load(nan_file, 8, 16); }).empty(), "NaN tensor must throw");
}

void test_cli_option_and_saliency_and_store_bytes(const fs::path& dir) {
  const std::array<std::string_view, 1> args_set = {"plato-key=qwen3vl_4b_to_h3.safetensors"};
  const tela::model::Options parsed = tela::model::parse(args_set);
  require(parsed.plato_key == "qwen3vl_4b_to_h3.safetensors", "plato-key option parsed");

  const std::array<std::string_view, 1> args_clear = {"plato-key=none"};
  const tela::model::Options cleared = tela::model::parse(args_clear, parsed);
  require(cleared.plato_key.empty(), "plato-key=none clears option");

  const auto defs = tela::model::option_defs();
  const auto it = std::find_if(defs.begin(), defs.end(),
                               [](const tela::engine::OptionDef& d) { return d.key == "plato-key"; });
  require(it != defs.end(), "plato-key registered in option_defs");
  require(it->kind == tela::engine::OptionKind::model_asset && it->http == tela::engine::HttpPolicy::deny &&
              it->model_subdir != nullptr && std::string_view(it->model_subdir) == "plato_keys",
          "plato-key OptionDef metadata");

  require(tela::text_encoder::resolve_saliency_layers(50) == std::array<int, 2>{24, 40}, "50L saliency unchanged");
  require(tela::text_encoder::resolve_saliency_layers(36) == std::array<int, 2>{17, 28}, "36L saliency scaled");
  require(tela::text_encoder::resolve_saliency_layers(28) == std::array<int, 2>{13, 22}, "28L saliency scaled");
  require(tela::text_encoder::resolve_saliency_layers(1) == std::array<int, 2>{0, 0}, "1L saliency clamped");
  require(tela::text_encoder::resolve_saliency_layers(36, {5, 11}) == std::array<int, 2>{5, 11},
          "explicit in-bounds saliency preserved");

  const fs::path sharded = dir / "sharded_te";
  fs::create_directories(sharded);
  {
    std::ofstream f1(sharded / "model-00001.safetensors", std::ios::binary);
    f1 << std::string(1024, 'a');
    std::ofstream f2(sharded / "model-00002.safetensors", std::ios::binary);
    f2 << std::string(2048, 'b');
    std::ofstream f3(sharded / "config.json", std::ios::binary);
    f3 << "{}";
  }
  require(tela::text_encoder::checkpoint_store_bytes(sharded) == 3072, "directory safetensors byte sum");
  require(tela::text_encoder::checkpoint_store_bytes(sharded / "model-00001.safetensors") == 1024,
          "single file byte size");
}

}

int main() {
  return check::run("plato_key", [] {
    check::ScratchDir tmp("plato_key_cpu");
    test_comfy_schema(tmp.dir);
    test_h3_schema_and_optional_components(tmp.dir);
    test_invalid_schemas(tmp.dir);
    test_cli_option_and_saliency_and_store_bytes(tmp.dir);
  });
}
