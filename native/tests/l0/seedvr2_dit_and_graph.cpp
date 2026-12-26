#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/dit.h"
#include "models/seedvr2/options.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::seedvr2;
namespace fs = std::filesystem;

struct SyntheticDit {
  fs::path path;
  ~SyntheticDit() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

SyntheticDit build_synthetic_dit(const fs::path& path, bool is_7b_style) {
  constexpr int D = 256;
  constexpr int H_MLP = 256;
  constexpr int DEPTH = 2;
  constexpr int MM_LAYERS = 1;
  const int fpa = is_7b_style ? 10 : 21;

  std::mt19937 rng(is_7b_style ? 707 : 303);
  std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
  std::vector<std::vector<__half>> storage_f16;
  std::vector<std::vector<float>> storage_f32;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_f16 = [&](std::string name, std::vector<std::int64_t> shape, float fill = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__half> buf(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = __float2half_rn(fill != 999.0f ? fill : dist(rng));
    storage_f16.push_back(std::move(buf));
    const auto& back = storage_f16.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f16, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(__half)});
  };
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> vals) {
    storage_f32.push_back(std::move(vals));
    const auto& back = storage_f32.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  auto add_lin = [&](const std::string& stem, int rows, int cols, bool with_bias) {
    add_f16(stem + ".weight", {rows, cols});
    if (with_bias) add_f16(stem + ".bias", {rows}, 0.0f);
  };

  add_f16("positive_conditioning", {4, k_txt_in_dim});
  add_f16("negative_conditioning", {3, k_txt_in_dim});
  add_lin("vid_in.proj", D, k_vid_in_patch_cols, true);
  add_lin("txt_in", D, k_txt_in_dim, true);
  add_lin("emb_in.proj_in", D, k_sinusoidal_dim, true);
  add_lin("emb_in.proj_hid", D, D, true);
  add_lin("emb_in.proj_out", 6 * D, D, true);
  add_lin("vid_out.proj", k_vid_out_patch_rows, D, true);
  if (!is_7b_style) {
    add_f16("vid_out_norm.weight", {D}, 1.0f);
    add_f16("vid_out_ada.out_shift", {D}, 0.0f);
    add_f16("vid_out_ada.out_scale", {D}, 1.0f);
  }

  std::vector<float> freqs(static_cast<std::size_t>(fpa));
  for (int k = 0; k < fpa; ++k) {
    freqs[k] = is_7b_style ? static_cast<float>((1.0 + double(k) * (127.0 / 9.0)) * std::numbers::pi)
                           : static_cast<float>(1.0 / std::pow(10000.0, double(2 * k) / 42.0));
  }

  for (int i = 0; i < DEPTH; ++i) {
    const std::string bp = "blocks." + std::to_string(i) + ".";
    add_f32(bp + "attn.rope.rope.freqs", {fpa}, freqs);
    const bool shared = (i >= MM_LAYERS);
    const std::vector<const char*> branches = shared ? std::vector<const char*>{"all"}
                                                     : std::vector<const char*>{"vid", "txt"};
    for (const char* br : branches) {
      const std::string ap = bp + "ada." + br + ".";
      add_f16(ap + "attn_shift", {D}, 0.0f);
      add_f16(ap + "attn_scale", {D}, 1.0f);
      add_f16(ap + "attn_gate", {D}, 0.5f);
      add_f16(ap + "mlp_shift", {D}, 0.0f);
      add_f16(ap + "mlp_scale", {D}, 1.0f);
      add_f16(ap + "mlp_gate", {D}, 0.5f);
      add_f16(bp + "attn.norm_q." + br + ".weight", {128}, 1.0f);
      add_f16(bp + "attn.norm_k." + br + ".weight", {128}, 1.0f);
      add_lin(bp + "attn.proj_qkv." + br, 3 * D, D, false);
      add_lin(bp + "attn.proj_out." + br, D, D, true);
      const bool skip_mlp = (!shared && i == DEPTH - 1 && !is_7b_style && std::string(br) == "txt");
      if (!skip_mlp) {
        const std::string mp = bp + "mlp." + br + ".";
        if (is_7b_style) {
          add_lin(mp + "proj_in", H_MLP, D, true);
          add_lin(mp + "proj_out", D, H_MLP, true);
        } else {
          add_lin(mp + "proj_in_gate", H_MLP, D, false);
          add_lin(mp + "proj_in", H_MLP, D, false);
          add_lin(mp + "proj_out", D, H_MLP, false);
        }
      }
    }
  }

  write_safetensors(path, entries);
  return SyntheticDit{path};
}

void run_dit_suite(bool is_7b_style, cudaStream_t stream) {
  const fs::path path = fs::temp_directory_path() /
                        (is_7b_style ? "tela_test_seedvr2_dit7b.safetensors" : "tela_test_seedvr2_dit3b.safetensors");
  SyntheticDit synth = build_synthetic_dit(path, is_7b_style);
  auto st = std::make_shared<const Safetensors>(synth.path);
  const auto arch_opt = probe_arch(*st);
  require(arch_opt.has_value(), "probe_arch succeeded");
  const ArchConfig arch = *arch_opt;

  constexpr int T = 2, H = 4, W = 4;
  const std::size_t elems = std::size_t(k_latent_channels) * T * H * W;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> h_x(elems), h_cond(elems);
  for (std::size_t i = 0; i < elems; ++i) {
    h_x[i] = dist(rng);
    h_cond[i] = dist(rng);
  }

  Arena dx, dc, dout_a, dout_b;
  dx.resize(elems * sizeof(float));
  dc.resize(elems * sizeof(float));
  dout_a.resize(elems * sizeof(float));
  dout_b.resize(elems * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(dx.at(0), h_x.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dc.at(0), h_cond.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));

  SeedVr2Dit dit_bf16;
  dit_bf16.set_device(0);
  dit_bf16.load(st, arch, linear::Format::bf16, 0, {}, stream);

  auto eval = [&](SeedVr2Dit& d, float t, bool neg, plan::CudaGraph gm, Arena& out_buf) {
    d.forward(reinterpret_cast<const float*>(dx.at(0)), reinterpret_cast<const float*>(dc.at(0)),
              reinterpret_cast<float*>(out_buf.at(0)), T, H, W, t, neg, gm, 0, stream);
    std::vector<float> res(elems);
    CUDA_CHECK(cudaMemcpyAsync(res.data(), out_buf.at(0), elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return res;
  };

  const std::vector<float> eager_t1000 = eval(dit_bf16, 1000.0f, false, plan::CudaGraph::off, dout_a);
  const std::vector<float> eager_t500 = eval(dit_bf16, 500.0f, false, plan::CudaGraph::off, dout_a);
  double t_diff = 0.0;
  for (std::size_t i = 0; i < elems; ++i) {
    require(std::isfinite(eager_t1000[i]) && std::isfinite(eager_t500[i]), "BF16 output finite");
    t_diff = std::max(t_diff, std::abs(double(eager_t1000[i]) - eager_t500[i]));
  }
  require(t_diff > 1e-4, "timestep changes output");

  const std::vector<float> g_warm = eval(dit_bf16, 1000.0f, false, plan::CudaGraph::on, dout_a);
  const std::vector<float> g_cap = eval(dit_bf16, 1000.0f, false, plan::CudaGraph::on, dout_a);
  const std::vector<float> g_rep_t500 = eval(dit_bf16, 500.0f, false, plan::CudaGraph::on, dout_a);
  const std::vector<float> g_out_b = eval(dit_bf16, 500.0f, false, plan::CudaGraph::on, dout_b);

  double d_cap = 0.0, d_t500 = 0.0, d_outb = 0.0;
  for (std::size_t i = 0; i < elems; ++i) {
    d_cap = std::max(d_cap, std::abs(double(g_cap[i]) - eager_t1000[i]));
    d_t500 = std::max(d_t500, std::abs(double(g_rep_t500[i]) - eager_t500[i]));
    d_outb = std::max(d_outb, std::abs(double(g_out_b[i]) - eager_t500[i]));
  }
  require(d_cap == 0.0, "CUDA Graph capture bit-exact vs eager");
  require(d_t500 == 0.0, "CUDA Graph multi-step t=500 bit-exact vs eager (not frozen at t=1000)");
  require(d_outb == 0.0, "CUDA Graph invalidates cleanly on new output pointer");
  require(g_warm == eager_t1000, "CUDA Graph warm pass bit-exact");

  SeedVr2Dit dit_int8;
  dit_int8.set_device(0);
  dit_int8.load(st, arch, linear::Format::int8, 0, {}, stream);
  const std::vector<float> i8_t1000 = eval(dit_int8, 1000.0f, false, plan::CudaGraph::off, dout_a);
  double max_i8_err = 0.0, max_ref = 0.0;
  for (std::size_t i = 0; i < elems; ++i) {
    require(std::isfinite(i8_t1000[i]), "on-the-fly INT8 output finite");
    max_i8_err = std::max(max_i8_err, std::abs(double(i8_t1000[i]) - eager_t1000[i]));
    max_ref = std::max(max_ref, std::abs(double(eager_t1000[i])));
  }
  require(max_i8_err < std::max(0.05, 0.15 * max_ref),
          "on-the-fly ConvRot-256 INT8 matches BF16 (err=" + std::to_string(max_i8_err) + ")");

  dit_bf16.free_vram(stream);
  const std::vector<float> restored = eval(dit_bf16, 1000.0f, false, plan::CudaGraph::off, dout_a);
  require(restored == eager_t1000, "free_vram -> restore bit-exact");

  SeedVr2Dit dit_streamed;
  dit_streamed.set_device(0);
  dit_streamed.load(st, arch, linear::Format::bf16, std::size_t(1) << 20, {}, stream);
  require(dit_streamed.resident_blocks() < arch.depth, "tight budget triggers Ring streaming");
  const std::vector<float> streamed_out = eval(dit_streamed, 1000.0f, false, plan::CudaGraph::off, dout_a);
  require(streamed_out == eager_t1000, "Ring-streamed DiT bit-exact vs all-resident");

  dit_streamed.release_vram();
  dit_bf16.release_vram();
  dit_int8.release_vram();
}

}

int main() {
  return check::run("seedvr2_dit_and_graph", [] {
    gpu::Stream stream = gpu::Stream::create(false);
    run_dit_suite(false, stream);
    run_dit_suite(true, stream);
  });
}
