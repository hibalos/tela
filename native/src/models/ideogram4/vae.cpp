#include "models/ideogram4/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors_cuda.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/common/tile.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/ideogram4/kernels/ops.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::flux2_vae {
namespace {

namespace ideogram_ops = tela::models::ideogram4::kernels;

constexpr std::size_t k_weights_estimate_bytes = std::size_t(256) << 20;
constexpr std::size_t k_scratch_overhead_bytes = std::size_t(256) << 20;
constexpr int k_tile_px = 1024;
constexpr int k_tile_overlap_px = 128;
constexpr std::int64_t k_max_untiled_pixels = 2048LL * 2048LL;

std::size_t encode_scratch_estimate(int height, int width, int ch) noexcept {
  const std::size_t pixels = static_cast<std::size_t>(std::max(height, 0)) * static_cast<std::size_t>(std::max(width, 0));
  return vram::sat_add(pixels * static_cast<std::size_t>(std::max(ch, 1)) * 10u, k_scratch_overhead_bytes);
}

std::size_t decode_scratch_estimate(int height, int width, int ch) noexcept {
  const std::size_t pixels = static_cast<std::size_t>(std::max(height, 0)) * static_cast<std::size_t>(std::max(width, 0));
  return vram::sat_add(pixels * static_cast<std::size_t>(std::max(ch, 1)) * 12u, k_scratch_overhead_bytes);
}

std::string resolve_key(const Safetensors& st, bool is_diffusers, const std::string& native_key) {
  if (!is_diffusers) return native_key;
  if (native_key.starts_with("encoder.quant_conv.")) return native_key.substr(8);
  if (native_key.starts_with("decoder.post_quant_conv.")) return native_key.substr(8);
  if (native_key == "encoder.norm_out.weight") return "encoder.conv_norm_out.weight";
  if (native_key == "encoder.norm_out.bias") return "encoder.conv_norm_out.bias";
  if (native_key == "decoder.norm_out.weight") return "decoder.conv_norm_out.weight";
  if (native_key == "decoder.norm_out.bias") return "decoder.conv_norm_out.bias";

  auto replace_all = [](std::string s, std::string_view from, std::string_view to) {
    std::size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
      s.replace(pos, from.size(), to);
      pos += to.size();
    }
    return s;
  };

  for (std::string_view side : {"encoder.", "decoder."}) {
    if (!native_key.starts_with(side)) continue;
    const std::string rest = native_key.substr(side.size());
    if (rest.starts_with("mid.block_1.")) {
      return std::string(side) + "mid_block.resnets.0." +
             replace_all(rest.substr(12), "nin_shortcut", "conv_shortcut");
    }
    if (rest.starts_with("mid.block_2.")) {
      return std::string(side) + "mid_block.resnets.1." +
             replace_all(rest.substr(12), "nin_shortcut", "conv_shortcut");
    }
    if (rest.starts_with("mid.attn_1.")) {
      std::string tail = rest.substr(11);
      if (tail.starts_with("norm.")) tail.replace(0, 5, "group_norm.");
      else if (tail.starts_with("q.")) tail.replace(0, 2, "to_q.");
      else if (tail.starts_with("k.")) tail.replace(0, 2, "to_k.");
      else if (tail.starts_with("v.")) tail.replace(0, 2, "to_v.");
      else if (tail.starts_with("proj_out.")) tail.replace(0, 9, "to_out.0.");
      return std::string(side) + "mid_block.attentions.0." + tail;
    }
    if (side == "encoder." && rest.starts_with("down.")) {
      const int lvl = rest[5] - '0';
      const std::string after = rest.substr(7);
      if (after.starts_with("block.")) {
        const int idx = after[6] - '0';
        return "encoder.down_blocks." + std::to_string(lvl) + ".resnets." + std::to_string(idx) + "." +
               replace_all(after.substr(8), "nin_shortcut", "conv_shortcut");
      }
      if (after.starts_with("downsample.conv.")) {
        return "encoder.down_blocks." + std::to_string(lvl) + ".downsamplers.0.conv." + after.substr(16);
      }
    }
    if (side == "decoder." && rest.starts_with("up.")) {
      const int lvl = rest[3] - '0';
      const int diff_lvl = 3 - lvl;
      const std::string after = rest.substr(5);
      if (after.starts_with("block.")) {
        const int idx = after[6] - '0';
        return "decoder.up_blocks." + std::to_string(diff_lvl) + ".resnets." + std::to_string(idx) + "." +
               replace_all(after.substr(8), "nin_shortcut", "conv_shortcut");
      }
      if (after.starts_with("upsample.conv.")) {
        return "decoder.up_blocks." + std::to_string(diff_lvl) + ".upsamplers.0.conv." + after.substr(14);
      }
    }
  }
  (void)st;
  return native_key;
}

struct ConvPackJob {
  const TensorView* tv = nullptr;
  __nv_bfloat16* dst_dev = nullptr;
  int c_out = 0;
  int c_in = 0;
  int k = 1;
};

struct SmallCopyJob {
  void* dst_dev = nullptr;
  std::size_t host_off = 0;
  std::size_t bytes = 0;
};

struct Packer {
  const Safetensors* st = nullptr;
  Config cfg{};
  Bump bump{};
  bool record = false;
  std::vector<std::byte> small_host;
  std::vector<SmallCopyJob> small_jobs;
  std::vector<ConvPackJob> conv_jobs;

  void append_small(const void* dst_dev, const void* src_data, std::size_t bytes) {
    const std::size_t off = small_host.size();
    small_host.resize(off + bytes);
    std::memcpy(small_host.data() + off, src_data, bytes);
    small_jobs.push_back({const_cast<void*>(dst_dev), off, bytes});
  }

  void norm(const std::string& native_prefix, int c, NormW& out) {
    out.channels = c;
    out.weight = bump.alloc<float>(static_cast<std::size_t>(c));
    out.bias = bump.alloc<float>(static_cast<std::size_t>(c));
    if (!record) return;
    std::vector<float> buf(static_cast<std::size_t>(c));
    read_into(*st, resolve_key(*st, cfg.is_diffusers, native_prefix + ".weight"), buf.data(), buf.size());
    append_small(out.weight, buf.data(), buf.size() * sizeof(float));
    read_into(*st, resolve_key(*st, cfg.is_diffusers, native_prefix + ".bias"), buf.data(), buf.size());
    append_small(out.bias, buf.data(), buf.size() * sizeof(float));
  }

  void conv(const std::string& native_prefix, int c_out, int c_in, int k, ConvW& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.k = k;
    const std::size_t w_elems = std::size_t(c_out) * c_in * k * k;
    out.w = bump.alloc<__nv_bfloat16>(w_elems);
    out.b = bump.alloc<float>(static_cast<std::size_t>(c_out));
    const bool need_bf16_bias = (k == 1) || (c_in == 3);
    out.b_bf16 = need_bf16_bias ? bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(c_out)) : nullptr;
    if (!record) return;

    const std::string w_key = resolve_key(*st, cfg.is_diffusers, native_prefix + ".weight");
    const std::string b_key = resolve_key(*st, cfg.is_diffusers, native_prefix + ".bias");
    const TensorView& tv = st->at(w_key);
    TELA_CHECK(tv.dtype == Dtype::f32 || tv.dtype == Dtype::f16 || tv.dtype == Dtype::bf16,
               "flux2_vae: unsupported conv weight dtype");
    conv_jobs.push_back({&tv, const_cast<__nv_bfloat16*>(out.w), c_out, c_in, k});

    std::vector<float> b_buf(static_cast<std::size_t>(c_out));
    read_into(*st, b_key, b_buf.data(), b_buf.size());
    append_small(out.b, b_buf.data(), b_buf.size() * sizeof(float));
    if (need_bf16_bias) {
      std::vector<__nv_bfloat16> b16(static_cast<std::size_t>(c_out));
      for (int i = 0; i < c_out; ++i) b16[static_cast<std::size_t>(i)] = __float2bfloat16_rn(b_buf[static_cast<std::size_t>(i)]);
      append_small(out.b_bf16, b16.data(), b16.size() * sizeof(__nv_bfloat16));
    }
  }

  void load_flush(const char* uploader_tag, cudaStream_t stream) const {
    PinnedUploader up(uploader_tag);
    PinnedUploader::DrainGuard drain(up);

    if (!small_jobs.empty()) {
      std::vector<DevCopy> copies;
      copies.reserve(small_jobs.size());
      for (const SmallCopyJob& sj : small_jobs) {
        copies.push_back({sj.dst_dev, ByteSource{small_host.data() + sj.host_off, sj.bytes, nullptr, 0}});
      }
      up.upload_batch(copies, stream);
    }

    constexpr std::size_t k_stage_cap = std::size_t(64) << 20;
    std::size_t max_job = 0;
    std::size_t sum_job = 0;
    for (const ConvPackJob& cj : conv_jobs) {
      const std::size_t b = round_up(cj.tv->bytes, std::size_t(256));
      max_job = std::max(max_job, b);
      sum_job += b;
    }
    if (sum_job == 0) return;

    Arena stage;
    const std::size_t stage_bytes = std::min(sum_job, std::max(max_job, k_stage_cap));
    stage.resize(stage_bytes);

    std::size_t i = 0;
    std::vector<DevCopy> batch_copies;
    std::vector<std::pair<std::size_t, std::size_t>> batch_jobs;
    while (i < conv_jobs.size()) {
      batch_copies.clear();
      batch_jobs.clear();
      std::size_t off = 0;
      while (i < conv_jobs.size()) {
        const std::size_t b = round_up(conv_jobs[i].tv->bytes, std::size_t(256));
        if (!batch_jobs.empty() && off + b > stage_bytes) break;
        batch_copies.push_back({stage.at(off), st->slice(*conv_jobs[i].tv)});
        batch_jobs.push_back({i, off});
        off += b;
        ++i;
      }
      up.upload_batch(batch_copies, stream);
      for (const auto& [jidx, soff] : batch_jobs) {
        const ConvPackJob& cj = conv_jobs[jidx];
        const int dt = (cj.tv->dtype == Dtype::f32) ? 0 : ((cj.tv->dtype == Dtype::f16) ? 1 : 2);
        ideogram_ops::pack_conv_oihw_to_ohwi_bf16(stage.at(soff), dt, cj.dst_dev, cj.c_out, cj.c_in, cj.k, stream);
      }
    }
    gpu::sync_setup(stream);
  }

  void resnet(const std::string& p, int c_in, int c_out, ResnetW& out) {
    norm(p + ".norm1", c_in, out.norm1);
    conv(p + ".conv1", c_out, c_in, 3, out.conv1);
    norm(p + ".norm2", c_out, out.norm2);
    conv(p + ".conv2", c_out, c_out, 3, out.conv2);
    out.has_shortcut = (c_in != c_out);
    if (out.has_shortcut) conv(p + ".nin_shortcut", c_out, c_in, 1, out.shortcut);
  }

  void mid(const std::string& p, int c, MidW& out) {
    resnet(p + ".block_1", c, c, out.block1);
    norm(p + ".attn_1.norm", c, out.attn.norm);
    conv(p + ".attn_1.q", c, c, 1, out.attn.q);
    conv(p + ".attn_1.k", c, c, 1, out.attn.k);
    conv(p + ".attn_1.v", c, c, 1, out.attn.v);
    conv(p + ".attn_1.proj_out", c, c, 1, out.attn.proj_out);
    resnet(p + ".block_2", c, c, out.block2);
  }

  void pack_encoder(EncoderW& enc) {
    conv("encoder.conv_in", cfg.ch, 3, 3, enc.conv_in);
    int c_in = cfg.ch;
    for (int i = 0; i < 4; ++i) {
      const int c_out = cfg.ch * cfg.ch_mult[static_cast<std::size_t>(i)];
      const std::string p = "encoder.down." + std::to_string(i);
      resnet(p + ".block.0", c_in, c_out, enc.down[static_cast<std::size_t>(i)].blocks[0]);
      resnet(p + ".block.1", c_out, c_out, enc.down[static_cast<std::size_t>(i)].blocks[1]);
      enc.down[static_cast<std::size_t>(i)].has_downsample = (i < 3);
      if (i < 3) conv(p + ".downsample.conv", c_out, c_out, 3, enc.down[static_cast<std::size_t>(i)].downsample);
      c_in = c_out;
    }
    mid("encoder.mid", c_in, enc.mid);
    norm("encoder.norm_out", c_in, enc.norm_out);
    conv("encoder.conv_out", 2 * cfg.z_channels, c_in, 3, enc.conv_out);
    conv("encoder.quant_conv", 2 * cfg.z_channels, 2 * cfg.z_channels, 1, enc.quant_conv);
  }

  void pack_decoder(DecoderW& dec) {
    conv("decoder.post_quant_conv", cfg.z_channels, cfg.z_channels, 1, dec.post_quant_conv);
    int c_in = cfg.ch * cfg.ch_mult[3];
    conv("decoder.conv_in", c_in, cfg.z_channels, 3, dec.conv_in);
    mid("decoder.mid", c_in, dec.mid);
    for (int lvl = 3; lvl >= 0; --lvl) {
      const int c_out = cfg.ch * cfg.ch_mult[static_cast<std::size_t>(lvl)];
      const std::string p = "decoder.up." + std::to_string(lvl);
      UpLevelW& up = dec.up[static_cast<std::size_t>(lvl)];
      for (int bi = 0; bi < 3; ++bi) {
        resnet(p + ".block." + std::to_string(bi), c_in, c_out, up.blocks[static_cast<std::size_t>(bi)]);
        c_in = c_out;
      }
      up.has_upsample = (lvl != 0);
      if (up.has_upsample) conv(p + ".upsample.conv", c_out, c_out, 3, up.upsample);
    }
    norm("decoder.norm_out", c_in, dec.norm_out);
    conv("decoder.conv_out", 3, c_in, 3, dec.conv_out);
  }
};

void run_conv3x3(nn::Ctx& c, const ConvW& w, const __nv_bfloat16* x, int h_in, int w_in, int stride, int pad,
                 bool nearest_up_2x, __nv_bfloat16* out, const __nv_bfloat16* residual = nullptr) {
  const int h_out = nearest_up_2x ? (h_in * 2) : ((stride == 2) ? (h_in / 2) : h_in);
  const int w_out = nearest_up_2x ? (w_in * 2) : ((stride == 2) ? (w_in / 2) : w_in);
  if (w.c_in == 3) {
    auto sc = c.scope();
    const int rows = h_out * w_out;
    auto col = c.alloc<__nv_bfloat16>(rows, 9 * w.c_in);
    if (!c.is_measuring()) {
      conv::im2col_2d(x, col.data, h_in, w_in, w.c_in, stride, pad, pad, h_out, w_out, c.stream);
    }
    vae::run_linear_1x1(c, w.w, w.b_bf16, col.data, rows, w.c_out, 9 * w.c_in, out);
    return;
  }
  if (c.is_measuring()) return;
  conv::Conv3dParams cp{};
  cp.x = x;
  cp.weight = w.w;
  cp.bias = w.b;
  cp.residual = residual;
  cp.out = out;
  cp.frames = 1;
  cp.frames_in = 1;
  cp.h_in = h_in;
  cp.w_in = w_in;
  cp.h_out = h_out;
  cp.w_out = w_out;
  cp.c_in = w.c_in;
  cp.c_out = w.c_out;
  cp.kt = 1;
  cp.stride = stride;
  cp.pad_top = pad;
  cp.pad_left = pad;
  cp.nearest_up_2x = nearest_up_2x;
  cp.pad_t = 0;
  conv::conv3d_bf16(cp, c.stream);
}

void run_resnet(nn::Ctx& c, const Config& cfg, const ResnetW& r, __nv_bfloat16* x, __nv_bfloat16* out, int h,
                int w_dim) {
  auto sc = c.scope();
  const int hw = h * w_dim;
  auto h2 = c.alloc<__nv_bfloat16>(hw, r.norm2.channels);
  if (r.has_shortcut) {
    vae::run_linear_1x1(c, r.shortcut.w, r.shortcut.b_bf16, x, hw, r.shortcut.c_out, r.shortcut.c_in, out);
    vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, x, 1, hw, r.norm1.channels, cfg.norm_groups, cfg.eps, true);
    run_conv3x3(c, r.conv1, x, h, w_dim, 1, 1, false, h2.data);
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2.data, h2.data, 1, hw, r.norm2.channels, cfg.norm_groups,
                        cfg.eps, true);
    run_conv3x3(c, r.conv2, h2.data, h, w_dim, 1, 1, false, out, out);
  } else {
    {
      auto sc1 = c.scope();
      auto h1 = c.alloc<__nv_bfloat16>(hw, r.norm1.channels);
      vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, h1.data, 1, hw, r.norm1.channels, cfg.norm_groups,
                          cfg.eps, true);
      run_conv3x3(c, r.conv1, h1.data, h, w_dim, 1, 1, false, h2.data);
    }
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2.data, h2.data, 1, hw, r.norm2.channels, cfg.norm_groups,
                        cfg.eps, true);
    run_conv3x3(c, r.conv2, h2.data, h, w_dim, 1, 1, false, out, x);
  }
}

}

Config Config::probe(const Safetensors& st) {
  Config cfg{};
  const bool native_ok = st.has("encoder.down.0.block.0.conv1.weight") && st.has("decoder.up.0.block.0.conv1.weight");
  const bool diff_ok =
      st.has("encoder.down_blocks.0.resnets.0.conv1.weight") && st.has("decoder.up_blocks.0.resnets.0.conv1.weight");
  if (!native_ok && !diff_ok) {
    throw std::runtime_error(st.path().string() + ": not a Flux.2 2D KL AutoEncoder checkpoint");
  }
  cfg.is_diffusers = !native_ok;

  const TensorView& cin = st.at("encoder.conv_in.weight");
  const TensorView& cout = st.at("encoder.conv_out.weight");
  if (cin.shape.size() != 4 || cin.shape[0] <= 0 || cin.shape[1] != 3 || cout.shape.size() != 4 ||
      cout.shape[0] <= 0 || (cout.shape[0] % 2) != 0) {
    throw std::runtime_error(st.path().string() + ": invalid Flux.2 VAE conv_in/conv_out shape");
  }
  cfg.ch = static_cast<int>(cin.shape[0]);
  cfg.z_channels = static_cast<int>(cout.shape[0] / 2);
  for (int i = 0; i < 4; ++i) {
    const std::string k =
        resolve_key(st, cfg.is_diffusers, "encoder.down." + std::to_string(i) + ".block.0.conv1.weight");
    const TensorView& tv = st.at(k);
    cfg.ch_mult[static_cast<std::size_t>(i)] = static_cast<int>(tv.shape[0] / cfg.ch);
  }
  return cfg;
}

AutoEncoder::~AutoEncoder() noexcept { release_vram(); }

void AutoEncoder::release_encoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  enc_ = {};
  has_enc_ = false;
  if (!has_dec_) scratch_.release();
}

void AutoEncoder::release_decoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  dec_arena_.release();
  dec_ = {};
  has_dec_ = false;
  if (!has_enc_) scratch_.release();
}

void AutoEncoder::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  dec_arena_.release();
  scratch_.release();
  enc_ = {};
  dec_ = {};
  has_enc_ = false;
  has_dec_ = false;
}

void AutoEncoder::load_encoder(const Safetensors& st, cudaStream_t stream) {
  if (has_enc_) return;
  gpu::DeviceGuard dg(device_);
  cfg_ = Config::probe(st);

  Packer measure{&st, cfg_};
  EncoderW dummy{};
  measure.pack_encoder(dummy);
  const std::size_t bytes = measure.bump.bytes();

  enc_arena_.resize(bytes);
  Packer pack{&st, cfg_, Bump::over(enc_arena_.at(0), bytes), true};
  pack.pack_encoder(enc_);
  pack.load_flush("flux2_vae_enc_unpinned", stream);
  has_enc_ = true;
}

void AutoEncoder::load_decoder(const Safetensors& st, cudaStream_t stream) {
  if (has_dec_) return;
  gpu::DeviceGuard dg(device_);
  cfg_ = Config::probe(st);

  Packer measure{&st, cfg_};
  DecoderW dummy{};
  measure.pack_decoder(dummy);
  const std::size_t bytes = measure.bump.bytes();

  dec_arena_.resize(bytes);
  Packer pack{&st, cfg_, Bump::over(dec_arena_.at(0), bytes), true};
  pack.pack_decoder(dec_);
  pack.load_flush("flux2_vae_dec_unpinned", stream);
  has_dec_ = true;
}

void AutoEncoder::ensure_scratch(std::size_t bytes) {
  if (bytes > scratch_.capacity()) scratch_.resize(bytes);
}

std::vector<float> AutoEncoder::encode_tile(const std::uint8_t* rgb_u8, int height, int width, cudaStream_t stream) {
  const int lh = height / 8;
  const int lw = width / 8;

  auto run = [&](nn::Ctx& c, float* z_out_dev) {
    auto sc = c.scope();
    const std::size_t max_act_elems = std::max(
        std::size_t(height) * width * (cfg_.ch * cfg_.ch_mult[0]),
        std::size_t(height / 2) * (width / 2) * (cfg_.ch * cfg_.ch_mult[1]));
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(max_act_elems / cfg_.ch), cfg_.ch);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(max_act_elems / cfg_.ch), cfg_.ch);
    __nv_bfloat16* cur = act_a.data;
    __nv_bfloat16* nxt = act_b.data;

    {
      auto sc_in = c.scope();
      auto u8_dev = c.alloc<std::uint8_t>(height * width, 3);
      auto x_bf16 = c.alloc<__nv_bfloat16>(height * width, 3);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(u8_dev.data, rgb_u8, std::size_t(height) * width * 3, cudaMemcpyHostToDevice,
                                   c.stream));
        ideogram_ops::rgb_u8_to_nhwc_bf16(u8_dev.data, x_bf16.data, height, width, c.stream);
      }
      run_conv3x3(c, enc_.conv_in, x_bf16.data, height, width, 1, 1, false, cur);
    }

    int ch = height, cw = width;
    for (int i = 0; i < 4; ++i) {
      const DownLevelW& dl = enc_.down[static_cast<std::size_t>(i)];
      run_resnet(c, cfg_, dl.blocks[0], cur, nxt, ch, cw);
      std::swap(cur, nxt);
      run_resnet(c, cfg_, dl.blocks[1], cur, nxt, ch, cw);
      std::swap(cur, nxt);
      if (dl.has_downsample) {
        run_conv3x3(c, dl.downsample, cur, ch, cw, 2, 0, false, nxt);
        std::swap(cur, nxt);
        ch /= 2;
        cw /= 2;
      }
    }

    run_resnet(c, cfg_, enc_.mid.block1, cur, nxt, ch, cw);
    std::swap(cur, nxt);
    vae::run_mid_attn(c,
                      {enc_.mid.attn.norm.weight, enc_.mid.attn.norm.bias, enc_.mid.attn.q.w, enc_.mid.attn.q.b_bf16,
                       enc_.mid.attn.k.w, enc_.mid.attn.k.b_bf16, enc_.mid.attn.v.w, enc_.mid.attn.v.b_bf16,
                       enc_.mid.attn.proj_out.w, enc_.mid.attn.proj_out.b_bf16, enc_.mid.attn.norm.channels,
                       cfg_.norm_groups, cfg_.eps},
                      cur, 1, ch * cw);
    run_resnet(c, cfg_, enc_.mid.block2, cur, nxt, ch, cw);
    std::swap(cur, nxt);

    vae::run_group_norm(c, enc_.norm_out.weight, enc_.norm_out.bias, cur, cur, 1, ch * cw, enc_.norm_out.channels,
                        cfg_.norm_groups, cfg_.eps, true);
    run_conv3x3(c, enc_.conv_out, cur, ch, cw, 1, 1, false, nxt);
    vae::run_linear_1x1(c, enc_.quant_conv.w, enc_.quant_conv.b_bf16, nxt, ch * cw, enc_.quant_conv.c_out,
                        enc_.quant_conv.c_in, cur);
    if (!c.is_measuring()) {
      ideogram_ops::nhwc_bf16_to_nchw_f32_slice(cur, z_out_dev, ch, cw, 2 * cfg_.z_channels, cfg_.z_channels,
                                                c.stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  auto z_meas = meas.alloc<float>(cfg_.z_channels * lh, lw);
  run(meas, z_meas.data);
  ensure_scratch(meas.total_bytes());

  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  auto z_dev = ctx.alloc<float>(cfg_.z_channels * lh, lw);
  run(ctx, z_dev.data);

  std::vector<float> out(std::size_t(cfg_.z_channels) * lh * lw);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), z_dev.data, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    sg.dismiss();
  }
  return out;
}

std::vector<std::uint8_t> AutoEncoder::decode_tile(const float* z_chw, bool is_device_ptr, int latent_h, int latent_w,
                                                   cudaStream_t stream) {
  const int height = latent_h * 8;
  const int width = latent_w * 8;

  auto run = [&](nn::Ctx& c, std::uint8_t* rgb_out_dev) {
    auto sc = c.scope();
    const std::size_t max_act_elems = std::max(
        std::size_t(height) * width * (cfg_.ch * cfg_.ch_mult[1]),
        std::size_t(height / 2) * (width / 2) * (cfg_.ch * cfg_.ch_mult[2]));
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(max_act_elems / cfg_.ch), cfg_.ch);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(max_act_elems / cfg_.ch), cfg_.ch);
    __nv_bfloat16* cur = act_a.data;
    __nv_bfloat16* nxt = act_b.data;

    {
      auto sc_in = c.scope();
      auto z_f32 = is_device_ptr ? nn::Tensor<float>{} : c.alloc<float>(cfg_.z_channels * latent_h, latent_w);
      auto z_nhwc = c.alloc<__nv_bfloat16>(latent_h * latent_w, cfg_.z_channels);
      auto z_pq = c.alloc<__nv_bfloat16>(latent_h * latent_w, cfg_.z_channels);
      if (!c.is_measuring()) {
        const float* z_src = z_chw;
        if (!is_device_ptr) {
          gpu::StreamSyncGuard sg(c.stream);
          CUDA_CHECK(cudaMemcpyAsync(z_f32.data, z_chw,
                                     std::size_t(cfg_.z_channels) * latent_h * latent_w * sizeof(float),
                                     cudaMemcpyHostToDevice, c.stream));
          z_src = z_f32.data;
        }
        ideogram_ops::nchw_f32_to_nhwc_bf16(z_src, z_nhwc.data, cfg_.z_channels, latent_h, latent_w, c.stream);
      }
      vae::run_linear_1x1(c, dec_.post_quant_conv.w, dec_.post_quant_conv.b_bf16, z_nhwc.data, latent_h * latent_w,
                          dec_.post_quant_conv.c_out, dec_.post_quant_conv.c_in, z_pq.data);
      run_conv3x3(c, dec_.conv_in, z_pq.data, latent_h, latent_w, 1, 1, false, cur);
    }

    int ch = latent_h, cw = latent_w;
    run_resnet(c, cfg_, dec_.mid.block1, cur, nxt, ch, cw);
    std::swap(cur, nxt);
    vae::run_mid_attn(c,
                      {dec_.mid.attn.norm.weight, dec_.mid.attn.norm.bias, dec_.mid.attn.q.w, dec_.mid.attn.q.b_bf16,
                       dec_.mid.attn.k.w, dec_.mid.attn.k.b_bf16, dec_.mid.attn.v.w, dec_.mid.attn.v.b_bf16,
                       dec_.mid.attn.proj_out.w, dec_.mid.attn.proj_out.b_bf16, dec_.mid.attn.norm.channels,
                       cfg_.norm_groups, cfg_.eps},
                      cur, 1, ch * cw);
    run_resnet(c, cfg_, dec_.mid.block2, cur, nxt, ch, cw);
    std::swap(cur, nxt);

    for (int lvl = 3; lvl >= 0; --lvl) {
      const UpLevelW& ul = dec_.up[static_cast<std::size_t>(lvl)];
      for (int bi = 0; bi < 3; ++bi) {
        run_resnet(c, cfg_, ul.blocks[static_cast<std::size_t>(bi)], cur, nxt, ch, cw);
        std::swap(cur, nxt);
      }
      if (ul.has_upsample) {
        run_conv3x3(c, ul.upsample, cur, ch, cw, 1, 1, true, nxt);
        std::swap(cur, nxt);
        ch *= 2;
        cw *= 2;
      }
    }

    vae::run_group_norm(c, dec_.norm_out.weight, dec_.norm_out.bias, cur, cur, 1, ch * cw, dec_.norm_out.channels,
                        cfg_.norm_groups, cfg_.eps, true);
    run_conv3x3(c, dec_.conv_out, cur, ch, cw, 1, 1, false, nxt);
    if (!c.is_measuring()) {
      ideogram_ops::nhwc_bf16_to_rgb_u8(nxt, rgb_out_dev, height, width, c.stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  auto rgb_meas = meas.alloc<std::uint8_t>(height * width, 3);
  run(meas, rgb_meas.data);
  ensure_scratch(meas.total_bytes());

  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  auto rgb_dev = ctx.alloc<std::uint8_t>(height * width, 3);
  run(ctx, rgb_dev.data);

  std::vector<std::uint8_t> out(std::size_t(height) * width * 3);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), rgb_dev.data, out.size(), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    sg.dismiss();
  }
  return out;
}

std::size_t AutoEncoder::encode_working_bytes(int height, int width, int ch) noexcept {
  const bool forced_tile = std::int64_t(height) * std::int64_t(width) > k_max_untiled_pixels;
  const int th = forced_tile ? std::min(height, k_tile_px) : height;
  const int tw = forced_tile ? std::min(width, k_tile_px) : width;
  return vram::sat_add(encode_scratch_estimate(th, tw, ch), k_weights_estimate_bytes);
}

std::size_t AutoEncoder::decode_working_bytes(int height, int width, int ch) noexcept {
  const bool forced_tile = std::int64_t(height) * std::int64_t(width) > k_max_untiled_pixels;
  const int th = forced_tile ? std::min(height, k_tile_px) : height;
  const int tw = forced_tile ? std::min(width, k_tile_px) : width;
  return vram::sat_add(decode_scratch_estimate(th, tw, ch), k_weights_estimate_bytes);
}

std::vector<float> AutoEncoder::encode(const std::uint8_t* rgb_u8, int height, int width,
                                       std::size_t vram_budget_bytes, cudaStream_t stream) {
  TELA_CHECK(has_enc_, "flux2_vae: encoder weights not loaded");
  TELA_CHECK(rgb_u8 && height > 0 && width > 0 && (height % 8 == 0) && (width % 8 == 0),
             "flux2_vae::encode: height/width must be positive multiples of 8");
  gpu::DeviceGuard dg(device_);
  ScopeGuard release_scratch([&] { scratch_.release(); });
  throw_if_cancelled(cancel_flag_);

  const std::size_t usable =
      vram::usable_bytes(device_, vram_bytes(), vram_budget_bytes, enc_arena_.capacity() + dec_arena_.capacity());
  const std::size_t est_bytes = encode_scratch_estimate(height, width, cfg_.ch);
  const bool need_tile = (std::int64_t(height) * width > k_max_untiled_pixels) || (est_bytes > usable);
  if (!need_tile) return encode_tile(rgb_u8, height, width, stream);

  perf::state().note("flux2_vae_encode_tiled", "spatial tiling enabled");
  const auto y_tiles = vae::split_1d(height, k_tile_px, k_tile_overlap_px, 8);
  const auto x_tiles = vae::split_1d(width, k_tile_px, k_tile_overlap_px, 8);
  const int lh = height / 8, lw = width / 8;
  std::vector<float> accum(std::size_t(cfg_.z_channels) * lh * lw, 0.0f);
  std::vector<float> wacc(std::size_t(lh) * lw, 0.0f);
  std::vector<std::uint8_t> crop;

  for (std::size_t iy = 0; iy < y_tiles.size(); ++iy) {
    const vae::Tile1D& ty = y_tiles[iy];
    const int y_ov_lo = iy > 0 ? (y_tiles[iy - 1].start + y_tiles[iy - 1].len - ty.start) / 8 : 0;
    const int y_ov_hi = iy + 1 < y_tiles.size() ? (ty.start + ty.len - y_tiles[iy + 1].start) / 8 : 0;
    for (std::size_t ix = 0; ix < x_tiles.size(); ++ix) {
      const vae::Tile1D& tx = x_tiles[ix];
      const int x_ov_lo = ix > 0 ? (x_tiles[ix - 1].start + x_tiles[ix - 1].len - tx.start) / 8 : 0;
      const int x_ov_hi = ix + 1 < x_tiles.size() ? (tx.start + tx.len - x_tiles[ix + 1].start) / 8 : 0;
      throw_if_cancelled(cancel_flag_);
      crop.resize(std::size_t(ty.len) * tx.len * 3);
      for (int y = 0; y < ty.len; ++y) {
        std::memcpy(crop.data() + std::size_t(y) * tx.len * 3,
                    rgb_u8 + (std::size_t(ty.start + y) * width + tx.start) * 3, std::size_t(tx.len) * 3);
      }
      const std::vector<float> tlat = encode_tile(crop.data(), ty.len, tx.len, stream);
      const int tlh = ty.len / 8, tlw = tx.len / 8, ly0 = ty.start / 8, lx0 = tx.start / 8;
      const auto wy = vae::ramp_weights(tlh, y_ov_lo, y_ov_hi);
      const auto wx = vae::ramp_weights(tlw, x_ov_lo, x_ov_hi);
      for (int y = 0; y < tlh; ++y) {
        for (int x = 0; x < tlw; ++x) {
          const float w = wy[static_cast<std::size_t>(y)] * wx[static_cast<std::size_t>(x)];
          wacc[std::size_t(ly0 + y) * lw + (lx0 + x)] += w;
          for (int c = 0; c < cfg_.z_channels; ++c) {
            accum[(std::size_t(c) * lh + (ly0 + y)) * lw + (lx0 + x)] +=
                tlat[(std::size_t(c) * tlh + y) * tlw + x] * w;
          }
        }
      }
    }
  }
  for (int c = 0; c < cfg_.z_channels; ++c) {
    for (int i = 0; i < lh * lw; ++i) {
      accum[std::size_t(c) * lh * lw + i] /= std::max(wacc[static_cast<std::size_t>(i)], 1e-6f);
    }
  }
  return accum;
}

std::vector<std::uint8_t> AutoEncoder::decode(const float* z_chw, int latent_h, int latent_w,
                                              std::size_t vram_budget_bytes, cudaStream_t stream) {
  TELA_CHECK(has_dec_, "flux2_vae: decoder weights not loaded");
  TELA_CHECK(z_chw && latent_h > 0 && latent_w > 0, "flux2_vae::decode: invalid latent dimensions");
  gpu::DeviceGuard dg(device_);
  ScopeGuard release_scratch([&] { scratch_.release(); });
  throw_if_cancelled(cancel_flag_);

  const int height = latent_h * 8, width = latent_w * 8;
  const std::size_t usable =
      vram::usable_bytes(device_, vram_bytes(), vram_budget_bytes, enc_arena_.capacity() + dec_arena_.capacity());
  const std::size_t est_bytes = decode_scratch_estimate(height, width, cfg_.ch);
  const bool need_tile = (std::int64_t(height) * width > k_max_untiled_pixels) || (est_bytes > usable);
  if (!need_tile) return decode_tile(z_chw, false, latent_h, latent_w, stream);

  perf::state().note("flux2_vae_decode_tiled", "spatial tiling enabled");
  const int l_tile = k_tile_px / 8;
  const int l_ov = k_tile_overlap_px / 8;
  const auto y_tiles = vae::split_1d(latent_h, l_tile, l_ov, 1);
  const auto x_tiles = vae::split_1d(latent_w, l_tile, l_ov, 1);
  std::vector<float> accum(std::size_t(height) * width * 3, 0.0f);
  std::vector<float> wacc(std::size_t(height) * width, 0.0f);
  std::vector<float> z_crop;

  for (std::size_t iy = 0; iy < y_tiles.size(); ++iy) {
    const vae::Tile1D& ty = y_tiles[iy];
    const int y_ov_lo = iy > 0 ? (y_tiles[iy - 1].start + y_tiles[iy - 1].len - ty.start) * 8 : 0;
    const int y_ov_hi = iy + 1 < y_tiles.size() ? (ty.start + ty.len - y_tiles[iy + 1].start) * 8 : 0;
    for (std::size_t ix = 0; ix < x_tiles.size(); ++ix) {
      const vae::Tile1D& tx = x_tiles[ix];
      const int x_ov_lo = ix > 0 ? (x_tiles[ix - 1].start + x_tiles[ix - 1].len - tx.start) * 8 : 0;
      const int x_ov_hi = ix + 1 < x_tiles.size() ? (tx.start + tx.len - x_tiles[ix + 1].start) * 8 : 0;
      throw_if_cancelled(cancel_flag_);
      z_crop.resize(std::size_t(cfg_.z_channels) * ty.len * tx.len);
      for (int c = 0; c < cfg_.z_channels; ++c) {
        for (int y = 0; y < ty.len; ++y) {
          std::memcpy(z_crop.data() + (std::size_t(c) * ty.len + y) * tx.len,
                      z_chw + (std::size_t(c) * latent_h + (ty.start + y)) * latent_w + tx.start,
                      std::size_t(tx.len) * sizeof(float));
        }
      }
      const std::vector<std::uint8_t> trgb = decode_tile(z_crop.data(), false, ty.len, tx.len, stream);
      const int th = ty.len * 8, tw = tx.len * 8, y0 = ty.start * 8, x0 = tx.start * 8;
      const auto wy = vae::ramp_weights(th, y_ov_lo, y_ov_hi);
      const auto wx = vae::ramp_weights(tw, x_ov_lo, x_ov_hi);
      for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
          const float w = wy[static_cast<std::size_t>(y)] * wx[static_cast<std::size_t>(x)];
          const std::size_t dp = std::size_t(y0 + y) * width + (x0 + x);
          const std::size_t sp = std::size_t(y) * tw + x;
          wacc[dp] += w;
          for (int ch = 0; ch < 3; ++ch) accum[dp * 3 + ch] += float(trgb[sp * 3 + ch]) * w;
        }
      }
    }
  }
  std::vector<std::uint8_t> out(std::size_t(height) * width * 3);
  for (std::size_t i = 0; i < std::size_t(height) * width; ++i) {
    const float inv = 1.0f / std::max(wacc[i], 1e-6f);
    for (int ch = 0; ch < 3; ++ch) {
      out[i * 3 + ch] = static_cast<std::uint8_t>(std::lround(std::clamp(accum[i * 3 + ch] * inv, 0.0f, 255.0f)));
    }
  }
  return out;
}

std::vector<std::uint8_t> AutoEncoder::decode_device(const float* z_chw_dev, int latent_h, int latent_w,
                                                     std::size_t vram_budget_bytes, cudaStream_t stream) {
  TELA_CHECK(has_dec_, "flux2_vae: decoder weights not loaded");
  TELA_CHECK(z_chw_dev && latent_h > 0 && latent_w > 0, "flux2_vae::decode_device: invalid latent dimensions");
  gpu::DeviceGuard dg(device_);
  ScopeGuard release_scratch([&] { scratch_.release(); });
  throw_if_cancelled(cancel_flag_);

  const int height = latent_h * 8, width = latent_w * 8;
  const std::size_t usable =
      vram::usable_bytes(device_, vram_bytes(), vram_budget_bytes, enc_arena_.capacity() + dec_arena_.capacity());
  const std::size_t est_bytes = decode_scratch_estimate(height, width, cfg_.ch);
  const bool need_tile = (std::int64_t(height) * width > k_max_untiled_pixels) || (est_bytes > usable);
  if (!need_tile) return decode_tile(z_chw_dev, true, latent_h, latent_w, stream);

  std::vector<float> z_host(std::size_t(cfg_.z_channels) * latent_h * latent_w);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(z_host.data(), z_chw_dev, z_host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    sg.dismiss();
  }
  return decode(z_host.data(), latent_h, latent_w, vram_budget_bytes, stream);
}

}
