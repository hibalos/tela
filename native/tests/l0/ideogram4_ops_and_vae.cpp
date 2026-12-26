#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/common/quantize.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/kernels/ops.h"
#include "models/ideogram4/vae.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::ideogram4;
namespace fs = std::filesystem;

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

void test_ops_oracles() {
  gpu::Stream st;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  {
    constexpr int R = 19, C = 4608;
    constexpr float EPS = 1e-5f;
    std::vector<__nv_bfloat16> h(static_cast<std::size_t>(R) * C), y(static_cast<std::size_t>(R) * C);
    std::vector<__nv_bfloat16> nw(C), next_nw(C), mod_bf16(4u * C);
    for (auto& v : h) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : y) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : nw) v = __float2bfloat16_rn(0.8f + 0.2f * dist(rng));
    for (auto& v : next_nw) v = __float2bfloat16_rn(0.8f + 0.2f * dist(rng));
    for (auto& v : mod_bf16) v = __float2bfloat16_rn(dist(rng));

    std::vector<float> ref_h(h.size()), ref_next(h.size());
    for (int r = 0; r < R; ++r) {
      double ss = 0.0;
      for (int c = 0; c < C; ++c) {
        const double yv = __bfloat162float(y[static_cast<std::size_t>(r) * C + c]);
        ss += yv * yv;
      }
      const double inv = 1.0 / std::sqrt(ss / double(C) + double(EPS));
      double ss_h = 0.0;
      for (int c = 0; c < C; ++c) {
        const std::size_t idx = static_cast<std::size_t>(r) * C + c;
        const double normed = double(__bfloat162float(y[idx])) * inv * double(__bfloat162float(nw[c]));
        const double g = std::tanh(double(__bfloat162float(mod_bf16[C + c])));
        const float hv = __bfloat162float(__float2bfloat16_rn(static_cast<float>(double(__bfloat162float(h[idx])) + normed * g)));
        ref_h[idx] = hv;
        ss_h += double(hv) * double(hv);
      }
      const double inv_h = 1.0 / std::sqrt(ss_h / double(C) + double(EPS));
      for (int c = 0; c < C; ++c) {
        const std::size_t idx = static_cast<std::size_t>(r) * C + c;
        const double sc = 1.0 + double(__bfloat162float(mod_bf16[2 * C + c]));
        ref_next[idx] = static_cast<float>(double(ref_h[idx]) * inv_h * double(__bfloat162float(next_nw[c])) * sc);
      }
    }

    Arena dh, dy, dnw, dnw2, dmod_bf16, dmod_f32, dcodes;
    dh.resize(h.size() * sizeof(__nv_bfloat16));
    dy.resize(y.size() * sizeof(__nv_bfloat16));
    dnw.resize(nw.size() * sizeof(__nv_bfloat16));
    dnw2.resize(next_nw.size() * sizeof(__nv_bfloat16));
    dmod_bf16.resize(mod_bf16.size() * sizeof(__nv_bfloat16));
    dmod_f32.resize(mod_bf16.size() * sizeof(float));
    dcodes.resize(linear::int8::coded_bytes(linear::Input::plain, R, C));

    CUDA_CHECK(cudaMemcpyAsync(dh.at(0), h.data(), h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dy.at(0), y.data(), y.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dnw.at(0), nw.data(), nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dnw2.at(0), next_nw.data(), next_nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dmod_bf16.at(0), mod_bf16.data(), mod_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));

    auto* mod_f32 = reinterpret_cast<float*>(dmod_f32.at(0));
    kernels::prepare_adaln_mod(reinterpret_cast<const __nv_bfloat16*>(dmod_bf16.at(0)), mod_f32, C, st.get());
    kernels::rms_norm_gate_add(reinterpret_cast<__nv_bfloat16*>(dh.at(0)),
                               reinterpret_cast<const __nv_bfloat16*>(dy.at(0)),
                               reinterpret_cast<const __nv_bfloat16*>(dnw.at(0)), mod_f32 + C, R, C, EPS, st.get());
    std::vector<__nv_bfloat16> got_bf16(h.size());
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), dh.at(0), h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    std::vector<float> got(got_bf16.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_bf16[i]);
    require(cosine_sim(got, ref_h) > 0.99995, "prepare_adaln_mod + rms_norm_gate_add oracle");

    CUDA_CHECK(cudaMemcpyAsync(dh.at(0), h.data(), h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
    const linear::int8::CodedBuf cb = linear::int8::coded_at(dcodes.at(0), R, C);
    kernels::rms_norm_gate_add_and_rms_ada_quantize_int8(
        reinterpret_cast<__nv_bfloat16*>(dh.at(0)), reinterpret_cast<const __nv_bfloat16*>(dy.at(0)),
        reinterpret_cast<const __nv_bfloat16*>(dnw.at(0)), mod_f32 + C,
        reinterpret_cast<const __nv_bfloat16*>(dnw2.at(0)), mod_f32 + 2 * C, cb.codes, cb.scale, R, C, EPS, st.get());
    std::vector<std::int8_t> codes_h(static_cast<std::size_t>(R) * C);
    std::vector<float> scales_h(R);
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), dh.at(0), h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(codes_h.data(), cb.codes, codes_h.size(), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(scales_h.data(), cb.scale, scales_h.size() * sizeof(float), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_bf16[i]);
    require(cosine_sim(got, ref_h) > 0.99995, "fused residual h oracle");

    std::vector<float> deq(static_cast<std::size_t>(R) * C);
    for (int r = 0; r < R; ++r) {
      float* row = deq.data() + std::size_t(r) * C;
      for (int c = 0; c < C; ++c) row[c] = float(codes_h[std::size_t(r) * C + c]) * scales_h[r];
      quant::convrot_256_inplace(row, C);
    }
    require(cosine_sim(deq, ref_next) > 0.9995, "rms_norm_gate_add_and_rms_ada_quantize_int8 oracle");
  }

  {
    constexpr int LH = 8, LW = 12, C = 32;
    std::vector<float> z_chw(static_cast<std::size_t>(C) * LH * LW);
    for (float& v : z_chw) v = dist(rng);
    Arena dz, dsh, dsc, dout;
    dz.resize(z_chw.size() * sizeof(float));
    dsh.resize(k_latent_shift.size() * sizeof(float));
    dsc.resize(k_latent_scale.size() * sizeof(float));
    dout.resize(static_cast<std::size_t>((LH / 4) * (LW / 4)) * (16 * C) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(dz.at(0), z_chw.data(), z_chw.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dsh.at(0), k_latent_shift.data(), k_latent_shift.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
    CUDA_CHECK(cudaMemcpyAsync(dsc.at(0), k_latent_scale.data(), k_latent_scale.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));
    kernels::ref_latent_norm_patchify(reinterpret_cast<const float*>(dz.at(0)),
                                      reinterpret_cast<const float*>(dsh.at(0)),
                                      reinterpret_cast<const float*>(dsc.at(0)),
                                      reinterpret_cast<__nv_bfloat16*>(dout.at(0)), LH, LW, C, st.get());
    std::vector<__nv_bfloat16> got_bf16(static_cast<std::size_t>((LH / 4) * (LW / 4)) * (16 * C));
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), dout.at(0), got_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    for (int gy = 0; gy < LH / 4; ++gy) {
      for (int gx = 0; gx < LW / 4; ++gx) {
        const int tok = gy * (LW / 4) + gx;
        for (int py = 0; py < 4; ++py) {
          for (int px = 0; px < 4; ++px) {
            const int y = gy * 4 + py, x = gx * 4 + px;
            for (int c = 0; c < C; ++c) {
              const int nidx = (((y & 1) << 1) + (x & 1)) * C + c;
              const float exp_v = (z_chw[(static_cast<std::size_t>(c) * LH + y) * LW + x] - k_latent_shift[nidx]) /
                                  k_latent_scale[nidx];
              const int feat = (py * 4 + px) * C + c;
              const float gv = __bfloat162float(got_bf16[static_cast<std::size_t>(tok) * (16 * C) + feat]);
              require(std::abs(gv - exp_v) < 0.02f * std::max(1.0f, std::abs(exp_v)), "ref_latent_norm_patchify");
            }
          }
        }
      }
    }
  }
}

void test_int8_wide_k_53248() {
  constexpr int M = 8;
  constexpr int K = 53248;
  constexpr int N = 64;
  gpu::Stream st;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

  std::vector<__nv_bfloat16> x_h(static_cast<std::size_t>(M) * K);
  for (auto& v : x_h) v = __float2bfloat16_rn(dist(rng));
  std::vector<float> w_h(static_cast<std::size_t>(N) * K);
  for (float& v : w_h) v = dist(rng);

  std::vector<float> ref(static_cast<std::size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += double(__bfloat162float(x_h[static_cast<std::size_t>(m) * K + k])) *
               double(w_h[static_cast<std::size_t>(n) * K + k]);
      }
      ref[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }

  Arena dx, dw_f32, dw_codes, dw_sc, dcoded, dy;
  dx.resize(x_h.size() * sizeof(__nv_bfloat16));
  dw_f32.resize(w_h.size() * sizeof(float));
  dw_codes.resize(static_cast<std::size_t>(N) * K);
  dw_sc.resize(static_cast<std::size_t>(N) * sizeof(float));
  dcoded.resize(linear::int8::coded_bytes(linear::Input::plain, M, K));
  dy.resize(static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16));

  CUDA_CHECK(cudaMemcpyAsync(dx.at(0), x_h.data(), x_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(dw_f32.at(0), w_h.data(), w_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));

  linear::Weight w{};
  w.codes = dw_codes.at(0);
  w.scale = reinterpret_cast<float*>(dw_sc.at(0));
  w.rows = N;
  w.cols = K;
  linear::int8::quantize_weight(reinterpret_cast<const float*>(dw_f32.at(0)), std::nullopt, w, st.get());
  const linear::Coded cx = linear::int8::quantize(linear::Input::plain, reinterpret_cast<const __nv_bfloat16*>(dx.at(0)),
                                                  M, K, dcoded.at(0), st.get());
  linear::int8::multiply(cx, w, reinterpret_cast<__nv_bfloat16*>(dy.at(0)), st.get());

  std::vector<__nv_bfloat16> got_bf16(static_cast<std::size_t>(M) * N);
  CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), dy.at(0), got_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
  CUDA_CHECK(cudaStreamSynchronize(st.get()));

  std::vector<float> got(got_bf16.size());
  for (std::size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_bf16[i]);
  require(cosine_sim(got, ref) > 0.999, "int8 wide-K cols=53248 cosine > 0.999");
}

void build_synthetic_flux2_vae(const fs::path& path, bool diffusers_keys) {
  constexpr int ch = 32;
  constexpr int mult[4] = {1, 2, 2, 2};
  constexpr int zc = 32;
  std::mt19937 rng(555);
  std::uniform_real_distribution<float> dist(-0.02f, 0.02f);

  std::vector<std::vector<float>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string name, std::vector<std::int64_t> shape, float val = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> buf(n);
    for (float& x : buf) x = (val != 999.0f) ? val : dist(rng);
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  auto add_norm = [&](const std::string& pfx, int c) {
    add(pfx + ".weight", {c}, 1.0f);
    add(pfx + ".bias", {c}, 0.0f);
  };
  auto add_conv = [&](const std::string& pfx, int co, int ci, int k) {
    add(pfx + ".weight", {co, ci, k, k});
    add(pfx + ".bias", {co}, 0.0f);
  };
  auto add_res = [&](const std::string& pfx, int ci, int co) {
    add_norm(pfx + ".norm1", ci);
    add_conv(pfx + ".conv1", co, ci, 3);
    add_norm(pfx + ".norm2", co);
    add_conv(pfx + ".conv2", co, co, 3);
    if (ci != co) {
      add_conv(pfx + (diffusers_keys ? ".conv_shortcut" : ".nin_shortcut"), co, ci, 1);
    }
  };
  auto add_attn = [&](const std::string& pfx, int c) {
    if (diffusers_keys) {
      add_norm(pfx + ".group_norm", c);
      add(pfx + ".to_q.weight", {c, c});
      add(pfx + ".to_q.bias", {c}, 0.0f);
      add(pfx + ".to_k.weight", {c, c});
      add(pfx + ".to_k.bias", {c}, 0.0f);
      add(pfx + ".to_v.weight", {c, c});
      add(pfx + ".to_v.bias", {c}, 0.0f);
      add(pfx + ".to_out.0.weight", {c, c});
      add(pfx + ".to_out.0.bias", {c}, 0.0f);
    } else {
      add_norm(pfx + ".norm", c);
      add_conv(pfx + ".q", c, c, 1);
      add_conv(pfx + ".k", c, c, 1);
      add_conv(pfx + ".v", c, c, 1);
      add_conv(pfx + ".proj_out", c, c, 1);
    }
  };

  add("bn.running_mean", {128}, 0.0f);
  add("bn.running_var", {128}, 1.0f);

  add_conv("encoder.conv_in", ch, 3, 3);
  int bi = ch;
  for (int lv = 0; lv < 4; ++lv) {
    const int bo = ch * mult[lv];
    const std::string lp = diffusers_keys ? ("encoder.down_blocks." + std::to_string(lv))
                                          : ("encoder.down." + std::to_string(lv));
    for (int b = 0; b < 2; ++b) {
      add_res(lp + (diffusers_keys ? ".resnets." : ".block.") + std::to_string(b), bi, bo);
      bi = bo;
    }
    if (lv < 3) {
      add_conv(lp + (diffusers_keys ? ".downsamplers.0.conv" : ".downsample.conv"), bi, bi, 3);
    }
  }
  add_res(diffusers_keys ? "encoder.mid_block.resnets.0" : "encoder.mid.block_1", bi, bi);
  add_attn(diffusers_keys ? "encoder.mid_block.attentions.0" : "encoder.mid.attn_1", bi);
  add_res(diffusers_keys ? "encoder.mid_block.resnets.1" : "encoder.mid.block_2", bi, bi);
  add_norm(diffusers_keys ? "encoder.conv_norm_out" : "encoder.norm_out", bi);
  add_conv("encoder.conv_out", 2 * zc, bi, 3);
  add_conv(diffusers_keys ? "quant_conv" : "encoder.quant_conv", 2 * zc, 2 * zc, 1);

  add_conv(diffusers_keys ? "post_quant_conv" : "decoder.post_quant_conv", zc, zc, 1);
  add_conv("decoder.conv_in", bi, zc, 3);
  add_res(diffusers_keys ? "decoder.mid_block.resnets.0" : "decoder.mid.block_1", bi, bi);
  add_attn(diffusers_keys ? "decoder.mid_block.attentions.0" : "decoder.mid.attn_1", bi);
  add_res(diffusers_keys ? "decoder.mid_block.resnets.1" : "decoder.mid.block_2", bi, bi);
  int dec_bi = bi;
  for (int lv = 3; lv >= 0; --lv) {
    const int bo = ch * mult[lv];
    const std::string lp = diffusers_keys ? ("decoder.up_blocks." + std::to_string(3 - lv))
                                          : ("decoder.up." + std::to_string(lv));
    for (int b = 0; b < 3; ++b) {
      add_res(lp + (diffusers_keys ? ".resnets." : ".block.") + std::to_string(b), dec_bi, bo);
      dec_bi = bo;
    }
    if (lv > 0) {
      add_conv(lp + (diffusers_keys ? ".upsamplers.0.conv" : ".upsample.conv"), dec_bi, dec_bi, 3);
    }
  }
  add_norm(diffusers_keys ? "decoder.conv_norm_out" : "decoder.norm_out", dec_bi);
  add_conv("decoder.conv_out", 3, dec_bi, 3);

  write_safetensors(path, entries);
}

void test_flux2_vae_variants() {
  const fs::path dir = fs::temp_directory_path() /
                       ("tela_test_flux2_vae_" +
                        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(dir);
  ScopeGuard cleanup([&] {
    std::error_code ec;
    fs::remove_all(dir, ec);
  });

  gpu::Stream st;
  for (bool diffusers : {false, true}) {
    const fs::path p = dir / (diffusers ? "diffusers_vae.safetensors" : "comfy_vae.safetensors");
    build_synthetic_flux2_vae(p, diffusers);
    const Safetensors sf(p);
    const flux2_vae::Config cfg = flux2_vae::Config::probe(sf);
    require(cfg.ch == 32 && cfg.z_channels == 32 && cfg.is_diffusers == diffusers, "flux2_vae probe");

    flux2_vae::AutoEncoder ae;
    ae.load_encoder(sf, st.get());
    const std::size_t enc_weights = ae.vram_bytes();
    require(enc_weights > 0 && ae.scratch_bytes() == 0, "vae encoder loads with 0 scratch");
    std::vector<std::uint8_t> rgb(32u * 32u * 3u, 128);
    const std::vector<float> lat_h = ae.encode(rgb.data(), 32, 32, 0, st.get());
    require(lat_h.size() == 32u * 4u * 4u, "vae encode shape");
    require(ae.scratch_bytes() == 0 && ae.vram_bytes() == enc_weights, "vae encode releases scratch on exit");
    for (float v : lat_h) require(std::isfinite(v), "vae encode finite");
    ae.release_encoder();

    ae.load_decoder(sf, st.get());
    const std::size_t dec_weights = ae.vram_bytes();
    require(dec_weights > 0 && ae.scratch_bytes() == 0, "vae decoder loads with 0 scratch");
    const std::vector<std::uint8_t> out_rgb = ae.decode(lat_h.data(), 4, 4, 0, st.get());
    require(out_rgb.size() == 32u * 32u * 3u, "vae decode shape");
    require(ae.scratch_bytes() == 0 && ae.vram_bytes() == dec_weights && ae.has_decoder(),
            "vae decode releases scratch while keeping decoder weights");

    Arena lat_dev;
    lat_dev.resize(lat_h.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(lat_dev.at(0), lat_h.data(), lat_h.size() * sizeof(float), cudaMemcpyHostToDevice,
                               st.get()));
    const std::vector<std::uint8_t> out_dev_rgb =
        ae.decode_device(reinterpret_cast<const float*>(lat_dev.at(0)), 4, 4, 0, st.get());
    require(out_dev_rgb == out_rgb, "vae decode_device matches host decode");
    require(ae.scratch_bytes() == 0 && ae.vram_bytes() == dec_weights,
            "vae decode_device releases scratch on exit");
    ae.release_vram();
    require(ae.vram_bytes() == 0, "vae release_vram 0 bytes");
  }
}

}

int main() {
  test_ops_oracles();
  test_int8_wide_k_53248();
  test_flux2_vae_variants();
  return 0;
}
