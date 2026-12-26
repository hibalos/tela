#pragma once

#include "common/synth_safetensors.h"
#include "common/gpu_support.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace wan_synth {

namespace fs = std::filesystem;

inline std::string strip_wan_ema_key(std::string_view suffix) {
  std::string full = "ae.student.";
  full.append(suffix);
  std::string out = "model_ema.";
  for (char ch : full) {
    if (ch != '.') out.push_back(ch);
  }
  return out;
}

inline void add_wan_conv(test_synth::StBuilder& st, test_gpu::Rng& rng, const std::string& p, int co, int ci, int kt,
                         int kh, int kw, bool is_3d, const std::function<std::string(std::string_view)>& mk,
                         double gain = 0.08) {
  const double sc = gain / std::sqrt(double(ci * kt * kh * kw));
  if (is_3d) {
    st.add_f32(mk(p + ".weight"), {co, ci, kt, kh, kw}, test_gpu::rand_f32(rng, std::size_t(co) * ci * kt * kh * kw, sc));
  } else {
    st.add_f32(mk(p + ".weight"), {co, ci, kh, kw}, test_gpu::rand_f32(rng, std::size_t(co) * ci * kh * kw, sc));
  }
  st.add_f32(mk(p + ".bias"), {co}, test_gpu::rand_f32(rng, std::size_t(co), 0.01));
}

inline void add_wan_res(test_synth::StBuilder& st, test_gpu::Rng& rng, const std::string& p, int ci, int co,
                        const std::function<std::string(std::string_view)>& mk, double gain = 0.08) {
  st.add_f32(mk(p + ".residual.0.gamma"), {ci, 1, 1, 1}, test_gpu::rand_f32(rng, std::size_t(ci), 0.02, 1.0));
  add_wan_conv(st, rng, p + ".residual.2", co, ci, 3, 3, 3, true, mk, gain);
  st.add_f32(mk(p + ".residual.3.gamma"), {co, 1, 1, 1}, test_gpu::rand_f32(rng, std::size_t(co), 0.02, 1.0));
  add_wan_conv(st, rng, p + ".residual.6", co, co, 3, 3, 3, true, mk, gain);
  if (ci != co) add_wan_conv(st, rng, p + ".shortcut", co, ci, 1, 1, 1, true, mk, gain);
}

inline void add_wan_attn(test_synth::StBuilder& st, test_gpu::Rng& rng, const std::string& p, int c,
                         const std::function<std::string(std::string_view)>& mk, double gain = 0.08) {
  st.add_f32(mk(p + ".norm.gamma"), {c, 1, 1}, test_gpu::rand_f32(rng, std::size_t(c), 0.02, 1.0));
  add_wan_conv(st, rng, p + ".to_qkv", c * 3, c, 1, 1, 1, false, mk, gain);
  add_wan_conv(st, rng, p + ".proj", c, c, 1, 1, 1, false, mk, gain);
}

inline void write_wan_encoder(const fs::path& path, int z_dim, int enc_dim, test_gpu::Rng& rng, double gain = 0.08) {
  test_synth::StBuilder st;
  auto id = [](std::string_view s) { return std::string(s); };
  const std::array<int, 4> mult = {1, 2, 4, 4};
  const std::array<bool, 3> td = {false, true, true};
  add_wan_conv(st, rng, "encoder.conv1", enc_dim, 12, 3, 3, 3, true, id, gain);
  int in_c = enc_dim;
  for (int s = 0; s < 4; ++s) {
    const int out_c = enc_dim * mult[std::size_t(s)];
    const std::string sp = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
    for (int r = 0; r < 2; ++r) add_wan_res(st, rng, sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, id, gain);
    if (s < 3) {
      add_wan_conv(st, rng, sp + "2.resample.1", out_c, out_c, 1, 3, 3, false, id, gain);
      if (td[std::size_t(s)]) add_wan_conv(st, rng, sp + "2.time_conv", out_c, out_c, 3, 1, 1, true, id, gain);
    }
    in_c = out_c;
  }
  const int mid_c = enc_dim * 4;
  add_wan_res(st, rng, "encoder.middle.0", mid_c, mid_c, id, gain);
  add_wan_attn(st, rng, "encoder.middle.1", mid_c, id, gain);
  add_wan_res(st, rng, "encoder.middle.2", mid_c, mid_c, id, gain);
  st.add_f32("encoder.head.0.gamma", {mid_c, 1, 1, 1}, test_gpu::rand_f32(rng, std::size_t(mid_c), 0.02, 1.0));
  add_wan_conv(st, rng, "encoder.head.2", z_dim * 2, mid_c, 3, 3, 3, true, id, gain);
  add_wan_conv(st, rng, "conv1", z_dim * 2, z_dim * 2, 1, 1, 1, true, id, gain);
  st.write(path);
}

inline void write_wan_decoder(const fs::path& path, int z_dim, int dec_dim, bool is_student, bool use_ema,
                              test_gpu::Rng& rng, double gain = 0.08) {
  test_synth::StBuilder st;
  auto mk = [&](std::string_view s) -> std::string {
    if (!is_student) return std::string(s);
    return use_ema ? strip_wan_ema_key(s) : ("ae.student." + std::string(s));
  };
  const std::array<int, 4> mult = {1, 2, 4, 4};
  const std::array<bool, 3> tu = {true, true, false};
  const int mid_c = dec_dim * 4;
  add_wan_conv(st, rng, "conv2", z_dim, z_dim, 1, 1, 1, true, mk, gain);
  add_wan_conv(st, rng, "decoder.conv1", mid_c, z_dim, 3, 3, 3, true, mk, gain);
  add_wan_res(st, rng, "decoder.middle.0", mid_c, mid_c, mk, gain);
  add_wan_attn(st, rng, "decoder.middle.1", mid_c, mk, gain);
  add_wan_res(st, rng, "decoder.middle.2", mid_c, mid_c, mk, gain);
  int in_c = mid_c;
  for (int s = 0; s < 4; ++s) {
    const int out_c = dec_dim * mult[std::size_t(3 - s)];
    const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
    for (int r = 0; r < 3; ++r) add_wan_res(st, rng, sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, mk, gain);
    if (s < 3) {
      add_wan_conv(st, rng, sp + "3.resample.1", out_c, out_c, 1, 3, 3, false, mk, gain);
      if (tu[std::size_t(s)]) add_wan_conv(st, rng, sp + "3.time_conv", out_c * 2, out_c, 3, 1, 1, true, mk, gain);
    }
    in_c = out_c;
  }
  st.add_f32(mk("decoder.head.0.gamma"), {dec_dim, 1, 1, 1}, test_gpu::rand_f32(rng, std::size_t(dec_dim), 0.02, 1.0));
  add_wan_conv(st, rng, "decoder.head.2", 12, dec_dim, 3, 3, 3, true, mk, gain);
  st.write(path);
}

}
