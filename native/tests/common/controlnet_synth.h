#pragma once

#include "common/synth_safetensors.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace test_controlnet {

namespace fs = std::filesystem;

constexpr int k_adaln_rows = 6 * tela::model::modalities * tela::model::hidden;

// A ControlNet-Union file that passes controlnet::probe (keys, shapes, metadata) with 1-element block tensors, so
// controlnet::load fails on it.
struct FakeNet {
  int blocks = 10;
  int proj_cols = 4 * 49;
  int adaln_cols = tela::model::curve_dim;
  std::vector<std::pair<std::string, std::string>> metadata = {
      {"minimax_h3_fun_controlnet", "adaln_basis"},
      {"control_blocks_places", "[0, 5, 10, 15, 20, 25, 30, 35, 40, 45]"},
      {"inpaint_masked_pixel_mode", "post_norm"}};
  std::vector<std::string> drop;
};

inline fs::path write_net(const fs::path& dir, const std::string& name, const FakeNet& net) {
  test_synth::StBuilder st;
  const std::vector<float> one(1, 0.f);
  st.add_zeros("control_proj_in.weight", tela::Dtype::f32, {tela::model::hidden, net.proj_cols});
  st.add_zeros("control_blocks.0.adaln_proj.linear.weight", tela::Dtype::f32, {k_adaln_rows, net.adaln_cols});
  for (const char* key : {"control_blocks.0.before_proj.weight", "control_blocks.0.attn.qkv_proj.weight",
                          "control_blocks.0.attn.q_norm.weight", "control_blocks.0.mlp.fc1.weight"})
    st.add_f32(key, {1}, one);
  for (int n = 0; n < net.blocks; ++n)
    st.add_f32("control_blocks." + std::to_string(n) + ".after_proj.weight", {1}, one);
  test_synth::StBuilder kept;
  for (auto& [key, view] : st.views)
    if (std::find(net.drop.begin(), net.drop.end(), key) == net.drop.end()) kept.views.emplace_back(key, view);
  const fs::path path = dir / name;
  kept.write(path, net.metadata);
  return path;
}

}
