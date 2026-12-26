#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/flash_vae.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/options.h"
#include "models/relayvsr/schedule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
using namespace tela;
using namespace tela::models::relayvsr;

struct TempFile {
  fs::path path;
  explicit TempFile(const char* name) {
    path = fs::temp_directory_path() /
           (std::string("tela_relayvsr_l0_") + name + "_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
  }
  ~TempFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

void build_mini_dit(const fs::path& path, int upscale) {
  constexpr int D = 256;
  constexpr int FFN = 256;
  constexpr int DEPTH = 2;
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-0.06f, 0.06f);

  std::vector<std::vector<__nv_bfloat16>> bufs;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float fixed = 999.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__nv_bfloat16> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(fixed != 999.0f ? fixed : dist(rng));
    bufs.push_back(std::move(v));
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::bf16, std::move(shape),
                                    reinterpret_cast<const std::byte*>(bufs.back().data()), n * 2});
  };
  auto add_lin = [&](const std::string& stem, int r, int c) {
    add_bf16(stem + ".weight", {r, c});
    add_bf16(stem + ".bias", {r}, 0.0f);
  };

  add_bf16("positive_conditioning", {8, 64});
  const int lq_c_in = 3 * (4 * upscale) * (4 * upscale);
  add_bf16("lq_proj_in.conv1.weight", {32, lq_c_in, 1, 1});
  add_bf16("lq_proj_in.conv1.bias", {32}, 0.0f);
  add_bf16("lq_proj_in.norm1.weight", {32}, 1.0f);
  add_bf16("lq_proj_in.conv2.weight", {D, 32, 3, 3});
  add_bf16("lq_proj_in.conv2.bias", {D}, 0.0f);
  add_bf16("lq_proj_in.norm2.weight", {D}, 1.0f);
  add_lin("lq_proj_in.linear", D, D);
  add_bf16("patch_embedding.weight", {D, 48, 1, 2, 2});
  add_bf16("patch_embedding.bias", {D}, 0.0f);
  add_lin("text_embedding.0", D, 64);
  add_lin("text_embedding.2", D, D);
  add_lin("time_embedding.0", D, 64);
  add_lin("time_embedding.2", D, D);
  add_lin("time_projection.1", 6 * D, D);
  add_bf16("head.modulation", {1, 2, D}, 0.0f);
  add_lin("head.head", 192, D);

  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = "blocks." + std::to_string(i) + ".";
    add_bf16(bp + "modulation", {1, 6, D}, 0.0f);
    add_bf16(bp + "self_attn.norm_q.weight", {D}, 1.0f);
    add_bf16(bp + "self_attn.norm_k.weight", {D}, 1.0f);
    add_bf16(bp + "cross_attn.norm_q.weight", {D}, 1.0f);
    add_bf16(bp + "cross_attn.norm_k.weight", {D}, 1.0f);
    add_bf16(bp + "norm3.weight", {D}, 1.0f);
    add_bf16(bp + "norm3.bias", {D}, 0.0f);
    for (const char* s : {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
                          "cross_attn.v", "cross_attn.o"}) {
      add_lin(bp + s, D, D);
    }
    add_lin(bp + "ffn.0", FFN, D);
    add_lin(bp + "ffn.2", D, FFN);
  }
  write_safetensors(path, entries);
}

void build_mini_flash_vae(const fs::path& path, int upscale) {
  constexpr int D = 512;
  constexpr int KV = 128;
  constexpr int HID = 128;
  constexpr int DEPTH = 2;
  std::mt19937 rng(202);
  std::uniform_real_distribution<float> dist(-0.06f, 0.06f);
  std::vector<std::vector<float>> bufs;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float fixed = 999.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = (fixed != 999.0f) ? fixed : dist(rng);
    bufs.push_back(std::move(v));
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape),
                                    reinterpret_cast<const std::byte*>(bufs.back().data()), n * sizeof(float)});
  };
  add_f32("lr_encoder.layers.0.weight", {64, 3, 3, 3});
  add_f32("lr_encoder.layers.0.bias", {64}, 0.0f);
  add_f32("lr_encoder.layers.2.weight", {128, 64, 3, 3});
  add_f32("lr_encoder.layers.2.bias", {128}, 0.0f);
  add_f32("lr_encoder.layers.4.weight", {128, 128, 3, 3});
  add_f32("lr_encoder.layers.4.bias", {128}, 0.0f);
  add_f32("lr_encoder.layers.6.weight", {D, 128, 1, 1});
  add_f32("lr_encoder.layers.6.bias", {D}, 0.0f);
  add_f32("lr_encoder.norm.weight", {D}, 1.0f);
  add_f32("condition_encoder.projection.weight", {D, 48, 1, 1});
  add_f32("condition_encoder.projection.bias", {D}, 0.0f);
  add_f32("condition_encoder.norm.weight", {D}, 1.0f);
  add_f32("video_type_embedding", {1, 1, D}, 0.01f);
  add_f32("condition_type_embedding", {1, 1, D}, -0.01f);
  add_f32("spatial_head.0.weight", {256, D});
  add_f32("spatial_head.0.bias", {256}, 0.0f);
  add_f32("residual_projection.weight", {768, 256});
  add_f32("residual_projection.bias", {768}, 0.0f);
  add_f32("condition_rgb_projection.weight", {768, 256});
  add_f32("condition_rgb_projection.bias", {768}, 0.0f);
  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = "backbone.blocks." + std::to_string(i) + ".";
    add_f32(bp + "attention_norm.weight", {D}, 1.0f);
    add_f32(bp + "feed_forward_norm.weight", {D}, 1.0f);
    add_f32(bp + "attention.query.weight", {D, D});
    add_f32(bp + "attention.query.bias", {D}, 0.0f);
    add_f32(bp + "attention.key.weight", {KV, D});
    add_f32(bp + "attention.key.bias", {KV}, 0.0f);
    add_f32(bp + "attention.value.weight", {KV, D});
    add_f32(bp + "attention.value.bias", {KV}, 0.0f);
    add_f32(bp + "attention.condition_key.weight", {KV, D});
    add_f32(bp + "attention.condition_key.bias", {KV}, 0.0f);
    add_f32(bp + "attention.condition_value.weight", {KV, D});
    add_f32(bp + "attention.condition_value.bias", {KV}, 0.0f);
    add_f32(bp + "attention.key_norm.weight", {64}, 1.0f);
    add_f32(bp + "attention.value_norm.weight", {64}, 1.0f);
    add_f32(bp + "attention.output.weight", {D, D});
    add_f32(bp + "attention.output.bias", {D}, 0.0f);
    add_f32(bp + "feed_forward.gate_up_proj.weight", {2 * HID, D});
    add_f32(bp + "feed_forward.down.weight", {D, HID});
  }
  std::vector<std::pair<std::string, std::string>> meta = {
      {"config", R"({"upscale_factor":)" + std::to_string(upscale) +
                     R"(,"spatial_attention":{"video_window_size":[24,24],"condition_self_window_size":[48,48]}})"}};
  write_safetensors(path, entries, meta);
}

void check_dit(int upscale) {
  TempFile tf("dit");
  build_mini_dit(tf.path, upscale);
  auto st_owner = std::make_shared<const Safetensors>(tf.path);
  const auto arch = probe_arch(*st_owner);
  require(arch.has_value() && arch->upscale_factor == upscale, "probe mini dit");
  const std::string tag = "DiT x" + std::to_string(upscale);

  gpu::Stream st = gpu::Stream::create();
  RelayDit dit;
  dit.load(st_owner, *arch, linear::Format::int8, 0, {}, st.get());

  const int k_frames = 5, h_in = 32, w_in = 48;
  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, arch->latent_stride);
  const std::size_t z_elems = std::size_t(k_frames) * h_lat * w_lat * 48;
  std::vector<std::uint8_t> kf_rgb(std::size_t(k_frames) * h_in * w_in * 3);
  for (std::size_t i = 0; i < kf_rgb.size(); ++i) kf_rgb[i] = static_cast<std::uint8_t>((i * 29 + 7) & 255);

  Arena d_kf, d_x1, d_v_eager, d_v_graph, d_v_chunked, d_z0;
  d_kf.resize(kf_rgb.size());
  d_x1.resize(z_elems * sizeof(float));
  d_v_eager.resize(z_elems * sizeof(float));
  d_v_graph.resize(z_elems * sizeof(float));
  d_v_chunked.resize(z_elems * sizeof(float));
  d_z0.resize(z_elems * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_kf.at(0), kf_rgb.data(), kf_rgb.size(), cudaMemcpyHostToDevice, st.get()));
  ops::fill_normal_f32(reinterpret_cast<float*>(d_x1.at(0)), z_elems, 777, st.get());

  dit.forward(reinterpret_cast<const std::uint8_t*>(d_kf.at(0)), reinterpret_cast<const float*>(d_x1.at(0)),
              reinterpret_cast<__nv_bfloat16*>(d_z0.at(0)), reinterpret_cast<float*>(d_v_eager.at(0)), k_frames, h_in,
              w_in, k_flow_timestep, plan::CudaGraph::off, 0, st.get());

  for (int rep = 0; rep < 3; ++rep) {
    dit.forward(reinterpret_cast<const std::uint8_t*>(d_kf.at(0)), reinterpret_cast<const float*>(d_x1.at(0)),
                reinterpret_cast<__nv_bfloat16*>(d_z0.at(0)), reinterpret_cast<float*>(d_v_graph.at(0)), k_frames, h_in,
                w_in, k_flow_timestep, plan::CudaGraph::on, 0, st.get());
  }

  dit.forward(reinterpret_cast<const std::uint8_t*>(d_kf.at(0)), reinterpret_cast<const float*>(d_x1.at(0)),
              reinterpret_cast<__nv_bfloat16*>(d_z0.at(0)), reinterpret_cast<float*>(d_v_chunked.at(0)), k_frames, h_in,
              w_in, k_flow_timestep, plan::CudaGraph::off, 0, st.get(), nullptr, nullptr, 2);

  std::vector<float> v_e(z_elems), v_g(z_elems), v_c(z_elems);
  CUDA_CHECK(cudaMemcpyAsync(v_e.data(), d_v_eager.at(0), z_elems * sizeof(float), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(v_g.data(), d_v_graph.at(0), z_elems * sizeof(float), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(v_c.data(), d_v_chunked.at(0), z_elems * sizeof(float), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  float max_graph = 0.0f, max_chunk = 0.0f;
  for (std::size_t i = 0; i < z_elems; ++i) {
    require(std::isfinite(v_e[i]) && std::isfinite(v_g[i]) && std::isfinite(v_c[i]), tag + " outputs finite");
    max_graph = std::max(max_graph, std::fabs(v_e[i] - v_g[i]));
    max_chunk = std::max(max_chunk, std::fabs(v_e[i] - v_c[i]));
  }
  require(max_graph == 0.0f, tag + " CUDA Graph bit-exactness");
  require(max_chunk < 0.05f, tag + " chunked INT8 KV cache parity");
  std::printf("  %-7s lq %d ch, latent %dx%d\n", tag.c_str(), 3 * (4 * upscale) * (4 * upscale), h_lat,
              w_lat);
}

void test_dit_graph_and_chunked_kv() {
  check_dit(2);
  check_dit(4);
}

void check_flash_vae(int upscale) {
  TempFile tf("vae");
  build_mini_flash_vae(tf.path, upscale);
  const Safetensors vae_st(tf.path);
  const FlashConfig fc = probe_flash_config(vae_st, upscale);
  gpu::Stream st = gpu::Stream::create();
  RelayFlashVae vae;
  vae.load(vae_st, upscale, st.get());
  const std::string tag = "Flash VAE x" + std::to_string(upscale);

  const int frames = 5, h_in = 32, w_in = 32;
  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, fc.latent_stride);
  const std::vector<int> kfs = {0, 2, 4};
  std::vector<__nv_bfloat16> z0(kfs.size() * h_lat * w_lat * 48);
  for (std::size_t i = 0; i < z0.size(); ++i) z0[i] = __float2bfloat16_rn(0.05f * float(int(i % 19) - 9));
  std::vector<std::uint8_t> lr(std::size_t(frames) * h_in * w_in * 3);
  for (std::size_t i = 0; i < lr.size(); ++i) lr[i] = static_cast<std::uint8_t>((i * 41 + 13) & 255);

  const std::size_t out_bytes = std::size_t(frames) * (h_in * upscale) * (w_in * upscale) * 3;
  std::vector<std::uint8_t> out_eager(out_bytes), out_graph(out_bytes);
  vae.decode(z0.data(), lr.data(), frames, h_in, w_in, kfs, 1.0f, plan::CudaGraph::off, out_eager.data(), st.get());
  vae.decode(z0.data(), lr.data(), frames, h_in, w_in, kfs, 1.0f, plan::CudaGraph::on, out_graph.data(), st.get());
  CUDA_CHECK(cudaStreamSynchronize(st.get()));
  require(out_eager == out_graph, tag + " CUDA Graph bit-exactness across multi-window decode");

  std::vector<std::uint8_t> out_t1(std::size_t(h_in * upscale) * (w_in * upscale) * 3);
  vae.decode(z0.data(), lr.data(), 1, h_in, w_in, {0}, 1.0f, plan::CudaGraph::off, out_t1.data(), st.get());
  CUDA_CHECK(cudaStreamSynchronize(st.get()));
  bool any_nz = false;
  for (std::uint8_t b : out_t1) {
    if (b != 0) any_nz = true;
  }
  require(any_nz, tag + " T=1 single-image output non-zero");
  std::printf("  %-13s lr %dx%d, latent %dx%d -> out %dx%d\n", tag.c_str(), h_in, w_in, h_lat, w_lat,
              h_in * upscale, w_in * upscale);
}

void test_flash_vae_graph_and_windows() {
  check_flash_vae(2);
  check_flash_vae(4);
}

}

int main() {
  return check::run("relayvsr_dit_and_flash_vae", [] {
    test_dit_graph_and_chunked_kv();
    test_flash_vae_graph_and_windows();
  });
}
