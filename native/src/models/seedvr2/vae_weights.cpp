#include "models/seedvr2/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"
#include "core/safetensors_cuda.h"
#include "models/seedvr2/config.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

constexpr int k_enc_ch[4] = {128, 256, 512, 512};
constexpr int k_dec_ch[4] = {512, 512, 256, 128};

struct VaePacker {
  const Safetensors* st = nullptr;
  Bump bump{};
  std::byte* host_base = nullptr;
  std::vector<float> tmp;

  template <class T>
  T* host_ptr(const T* dev) const noexcept {
    if (!host_base || !dev) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev) - bump.base);
    return reinterpret_cast<T*>(host_base + off);
  }

  void norm(const std::string& prefix, int c, VaeNormW& out) {
    out.channels = c;
    out.weight = bump.alloc<float>(static_cast<std::size_t>(c));
    out.bias = bump.alloc<float>(static_cast<std::size_t>(c));
    if (!host_base) return;
    read_into(*st, prefix + ".weight", host_ptr(out.weight), static_cast<std::size_t>(c));
    read_into(*st, prefix + ".bias", host_ptr(out.bias), static_cast<std::size_t>(c));
  }

  void conv(const std::string& prefix, int c_out, int c_in, int kt, int kh, int kw, bool im2col_layout, VaeConvW& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.kt = kt;
    out.kh = kh;
    out.kw = kw;
    out.im2col_layout = im2col_layout;
    const std::size_t w_elems = std::size_t(c_out) * c_in * kt * kh * kw;
    out.w = bump.alloc<__nv_bfloat16>(w_elems);
    out.b = bump.alloc<float>(static_cast<std::size_t>(c_out));
    const bool need_bf16_bias = (kt == 1 && kh == 1 && kw == 1) || im2col_layout;
    out.b_bf16 = need_bf16_bias ? bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(c_out)) : nullptr;
    if (!host_base) return;

    tmp.resize(w_elems);
    read_into(*st, prefix + ".weight", tmp.data(), w_elems);
    __nv_bfloat16* dst = host_ptr(out.w);
    const float* src = tmp.data();
    const int k_threads = (w_elems >= (1u << 18)) ? std::min(8, std::max(1, int(std::thread::hardware_concurrency()))) : 1;
    auto run_range = [&](int co0, int co1) {
      if (kt == 1 && kh == 1 && kw == 1) {
        const std::size_t begin = std::size_t(co0) * c_in;
        const std::size_t end = std::size_t(co1) * c_in;
        for (std::size_t i = begin; i < end; ++i) dst[i] = __float2bfloat16_rn(src[i]);
      } else if (im2col_layout) {
        for (int co = co0; co < co1; ++co)
          for (int ci = 0; ci < c_in; ++ci)
            for (int dt = 0; dt < kt; ++dt)
              for (int dh = 0; dh < kh; ++dh)
                for (int dw = 0; dw < kw; ++dw) {
                  const std::size_t s = (((std::size_t(co) * c_in + ci) * kt + dt) * kh + dh) * kw + dw;
                  const std::size_t d = (((std::size_t(co) * kt + dt) * kh + dh) * kw + dw) * c_in + ci;
                  dst[d] = __float2bfloat16_rn(src[s]);
                }
      } else {
        for (int co = co0; co < co1; ++co)
          for (int ci = 0; ci < c_in; ++ci)
            for (int dt = 0; dt < kt; ++dt)
              for (int dh = 0; dh < kh; ++dh)
                for (int dw = 0; dw < kw; ++dw) {
                  const std::size_t s = (((std::size_t(co) * c_in + ci) * kt + dt) * kh + dh) * kw + dw;
                  const std::size_t d = (((std::size_t(dt) * c_out + co) * kh + dh) * kw + dw) * c_in + ci;
                  dst[d] = __float2bfloat16_rn(src[s]);
                }
      }
    };
    if (k_threads <= 1 || c_out < k_threads) {
      run_range(0, c_out);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<std::size_t>(k_threads));
      const int chunk = (c_out + k_threads - 1) / k_threads;
      for (int t = 0; t < k_threads; ++t) {
        const int c0 = t * chunk;
        const int c1 = std::min(c_out, c0 + chunk);
        if (c0 < c1) workers.emplace_back(run_range, c0, c1);
      }
      for (std::thread& w : workers) w.join();
    }
    float* b_dst = host_ptr(out.b);
    read_into(*st, prefix + ".bias", b_dst, static_cast<std::size_t>(c_out));
    if (need_bf16_bias) {
      __nv_bfloat16* b16 = host_ptr(out.b_bf16);
      for (int i = 0; i < c_out; ++i) b16[i] = __float2bfloat16_rn(b_dst[i]);
    }
  }

  void resnet(const std::string& p, int c_in, int c_out, VaeResnetW& out) {
    norm(p + ".norm1", c_in, out.norm1);
    conv(p + ".conv1", c_out, c_in, 3, 3, 3, false, out.conv1);
    norm(p + ".norm2", c_out, out.norm2);
    conv(p + ".conv2", c_out, c_out, 3, 3, 3, false, out.conv2);
    out.has_shortcut = (c_in != c_out);
    if (out.has_shortcut) conv(p + ".conv_shortcut", c_out, c_in, 1, 1, 1, false, out.shortcut);
  }

  void mid(const std::string& p, int c, VaeMidW& out) {
    resnet(p + ".resnets.0", c, c, out.resnet0);
    norm(p + ".attentions.0.group_norm", c, out.attn.group_norm);
    conv(p + ".attentions.0.to_q", c, c, 1, 1, 1, false, out.attn.to_q);
    conv(p + ".attentions.0.to_k", c, c, 1, 1, 1, false, out.attn.to_k);
    conv(p + ".attentions.0.to_v", c, c, 1, 1, 1, false, out.attn.to_v);
    conv(p + ".attentions.0.to_out.0", c, c, 1, 1, 1, false, out.attn.to_out);
    resnet(p + ".resnets.1", c, c, out.resnet1);
  }

  void pack_encoder(VaeEncoderW& enc) {
    conv("encoder.conv_in", k_enc_ch[0], 3, 3, 3, 3, true, enc.conv_in);
    int c_in = k_enc_ch[0];
    for (int i = 0; i < 4; ++i) {
      const int c_out = k_enc_ch[i];
      const std::string bp = "encoder.down_blocks." + std::to_string(i);
      resnet(bp + ".resnets.0", c_in, c_out, enc.down[i].resnets[0]);
      resnet(bp + ".resnets.1", c_out, c_out, enc.down[i].resnets[1]);
      enc.down[i].has_downsample = (i < 3);
      enc.down[i].temporal_down = (i >= 1 && i < 3);
      if (enc.down[i].has_downsample) {
        const int kt = enc.down[i].temporal_down ? 3 : 1;
        conv(bp + ".downsamplers.0.conv", c_out, c_out, kt, 3, 3, false, enc.down[i].downsample);
      }
      c_in = c_out;
    }
    mid("encoder.mid_block", k_enc_ch[3], enc.mid);
    norm("encoder.conv_norm_out", k_enc_ch[3], enc.norm_out);
    conv("encoder.conv_out", 2 * k_latent_channels, k_enc_ch[3], 3, 3, 3, false, enc.conv_out);
  }

  void pack_decoder(VaeDecoderW& dec) {
    conv("decoder.conv_in", k_dec_ch[0], k_latent_channels, 3, 3, 3, false, dec.conv_in);
    mid("decoder.mid_block", k_dec_ch[0], dec.mid);
    int c_in = k_dec_ch[0];
    for (int i = 0; i < 4; ++i) {
      const int c_out = k_dec_ch[i];
      const std::string bp = "decoder.up_blocks." + std::to_string(i);
      resnet(bp + ".resnets.0", c_in, c_out, dec.up[i].resnets[0]);
      resnet(bp + ".resnets.1", c_out, c_out, dec.up[i].resnets[1]);
      resnet(bp + ".resnets.2", c_out, c_out, dec.up[i].resnets[2]);
      dec.up[i].has_upsample = (i < 3);
      dec.up[i].temporal_up = (i < 2);
      if (dec.up[i].has_upsample) {
        const int tr = dec.up[i].temporal_up ? 2 : 1;
        conv(bp + ".upsamplers.0.upscale_conv", c_out * 4 * tr, c_out, 1, 1, 1, false, dec.up[i].upscale_conv);
        conv(bp + ".upsamplers.0.conv", c_out, c_out, 3, 3, 3, false, dec.up[i].conv);
      }
      c_in = c_out;
    }
    norm("decoder.conv_norm_out", k_dec_ch[3], dec.norm_out);
    conv("decoder.conv_out", 3, k_dec_ch[3], 3, 3, 3, false, dec.conv_out);
  }
};

}

SeedVr2Vae::~SeedVr2Vae() noexcept { release_vram(); }

void SeedVr2Vae::release_encoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  enc_ = {};
  has_enc_ = false;
}

void SeedVr2Vae::release_decoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  dec_arena_.release();
  dec_ = {};
  has_dec_ = false;
}

void SeedVr2Vae::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  dec_arena_.release();
  scratch_.release();
  cache_arena_.release();
  enc_ = {};
  dec_ = {};
  has_enc_ = false;
  has_dec_ = false;
}

void SeedVr2Vae::load_encoder(const Safetensors& st, cudaStream_t stream) {
  if (has_enc_) return;
  gpu::DeviceGuard dg(device_);
  VaePacker measure{&st};
  VaeEncoderW dummy{};
  measure.pack_encoder(dummy);
  const std::size_t bytes = measure.bump.bytes();

  enc_arena_.resize(bytes);
  std::vector<std::byte> host(bytes);
  VaePacker pack{&st, Bump::over(enc_arena_.at(0), bytes), host.data()};
  pack.pack_encoder(enc_);

  {
    PinnedUploader up("seedvr2_vae_enc_unpinned");
    PinnedUploader::DrainGuard drain(up);
    up.upload(enc_arena_.at(0), host.data(), bytes, stream);
  }
  has_enc_ = true;
}

void SeedVr2Vae::load_decoder(const Safetensors& st, cudaStream_t stream) {
  if (has_dec_) return;
  gpu::DeviceGuard dg(device_);
  VaePacker measure{&st};
  VaeDecoderW dummy{};
  measure.pack_decoder(dummy);
  const std::size_t bytes = measure.bump.bytes();

  dec_arena_.resize(bytes);
  std::vector<std::byte> host(bytes);
  VaePacker pack{&st, Bump::over(dec_arena_.at(0), bytes), host.data()};
  pack.pack_decoder(dec_);

  {
    PinnedUploader up("seedvr2_vae_dec_unpinned");
    PinnedUploader::DrainGuard drain(up);
    up.upload(dec_arena_.at(0), host.data(), bytes, stream);
  }
  has_dec_ = true;
}

}
