#include "models/h3/latent_upscaler.h"

#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "gpu/memory_plan.h"
#include "models/h3/config.h"
#include "models/h3/kernels/latent_upscaler_kernels.h"
#include "models/h3/video_vae_config.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

constexpr int k_default_slab = 16;
constexpr int k_max_auto_slab = 24;
constexpr int k_ring_slots = 2;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

void check_cancelled(const std::atomic<bool>* cancel) {
  if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
}

float silu_f32(float v) noexcept { return v / (1.0f + std::exp(-v)); }

std::string block_prefix(const char* stage, int idx) {
  return std::string(stage) + "." + std::to_string(idx) + ".";
}

void validate_stage_blocks(const Safetensors& st, const char* stage, int channels, int emb_channels,
                           int& temporal_kernel, std::vector<UpscalerBlockKind>& kinds,
                           std::size_t& max_raw_conv_bytes) {
  for (int idx = 0;; ++idx) {
    const std::string pfx = block_prefix(stage, idx);
    const bool is_res = st.has(pfx + "in_layers.0.weight");
    const bool is_tc = st.has(pfx + "dwconv.weight");
    if (!is_res && !is_tc) break;
    if (is_res && is_tc) throw std::runtime_error("latent_upscaler: ambiguous block " + pfx);
    if (is_res) {
      expect_float(st, pfx + "in_layers.0.weight", {channels});
      expect_float(st, pfx + "in_layers.0.bias", {channels});
      const TensorView& w1 = expect_float(st, pfx + "in_layers.2.weight", {channels, channels, 3, 3, 3});
      expect_float(st, pfx + "in_layers.2.bias", {channels});
      expect_float(st, pfx + "emb_layers.1.weight", {channels * 2, emb_channels});
      expect_float(st, pfx + "emb_layers.1.bias", {channels * 2});
      expect_float(st, pfx + "out_norm.weight", {channels});
      expect_float(st, pfx + "out_norm.bias", {channels});
      const TensorView& w2 = expect_float(st, pfx + "out_layers.2.weight", {channels, channels, 3, 3, 3});
      expect_float(st, pfx + "out_layers.2.bias", {channels});
      max_raw_conv_bytes = std::max(max_raw_conv_bytes, std::max(w1.bytes, w2.bytes));
      kinds.push_back(UpscalerBlockKind::res_block);
    } else {
      expect_float(st, pfx + "norm.weight", {channels});
      expect_float(st, pfx + "norm.bias", {channels});
      const TensorView& dw = st.at(pfx + "dwconv.weight");
      if (!is_float_dtype(dw.dtype) || dw.shape.size() != 5 || dw.shape[0] != channels || dw.shape[1] != 1 ||
          dw.shape[3] != 1 || dw.shape[4] != 1 || dw.shape[2] < 1 || (dw.shape[2] & 1) == 0) {
        throw std::runtime_error("latent_upscaler: invalid dwconv.weight shape " + format_shape(dw.shape));
      }
      const int k = int(dw.shape[2]);
      if (temporal_kernel == 0) temporal_kernel = k;
      else if (temporal_kernel != k)
        throw std::runtime_error("latent_upscaler: inconsistent temporal_kernel across blocks");
      expect_float(st, pfx + "dwconv.bias", {channels});
      expect_float(st, pfx + "pwconv.weight", {channels, channels, 1, 1, 1});
      expect_float(st, pfx + "pwconv.bias", {channels});
      kinds.push_back(UpscalerBlockKind::temporal_conv);
    }
  }
  if (kinds.empty()) throw std::runtime_error(std::string("latent_upscaler: no blocks found under ") + stage);
}

struct ResBlockStatic {
  float* in_norm_w = nullptr;
  float* in_norm_b = nullptr;
  float* in_conv_b = nullptr;
  float* out_norm_w = nullptr;
  float* out_norm_b = nullptr;
  float* out_conv_b = nullptr;
};

struct TemporalConvStatic {
  float* norm_w = nullptr;
  float* norm_b = nullptr;
  float* dw_w = nullptr;
  float* dw_b = nullptr;
  __nv_bfloat16* pw_w = nullptr;
  __nv_bfloat16* pw_b = nullptr;
};

struct StaticDeviceWeights {
  float* latents_mean = nullptr;
  float* latents_std = nullptr;
  __nv_bfloat16* conv_in_w = nullptr;
  float* conv_in_b = nullptr;
  float* norm_out_w = nullptr;
  float* norm_out_b = nullptr;
  __nv_bfloat16* conv_out_w = nullptr;
  float* conv_out_b = nullptr;
  float* sr_dw_w = nullptr;
  float* sr_dw_b = nullptr;
  __nv_bfloat16* sr_pw_w = nullptr;
  __nv_bfloat16* sr_pw_b = nullptr;
  std::vector<ResBlockStatic> res_blocks;
  std::vector<TemporalConvStatic> temp_blocks;
  std::vector<__nv_bfloat16*> res_conv_w;
  std::byte* stream_ring = nullptr;
  __nv_bfloat16* stream_conv_w = nullptr;
};

StaticDeviceWeights carve_weights(Bump& b, const LatentUpscalerConfig& cfg, bool resident) {
  StaticDeviceWeights w{};
  const int c = cfg.channels;
  const int c_in_pad = int(round_up(std::size_t(cfg.in_channels), 32));
  w.latents_mean = b.alloc<float>(cfg.in_channels, 256);
  w.latents_std = b.alloc<float>(cfg.in_channels, 256);
  w.conv_in_w = b.alloc<__nv_bfloat16>(std::size_t(3) * c * 9 * c_in_pad, 256);
  w.conv_in_b = b.alloc<float>(c, 256);
  w.norm_out_w = b.alloc<float>(c, 256);
  w.norm_out_b = b.alloc<float>(c, 256);
  w.conv_out_w = b.alloc<__nv_bfloat16>(std::size_t(3) * cfg.in_channels * 9 * c, 256);
  w.conv_out_b = b.alloc<float>(cfg.in_channels, 256);
  if (cfg.has_spatial_residual) {
    w.sr_dw_w = b.alloc<float>(std::size_t(c) * 9, 256);
    w.sr_dw_b = b.alloc<float>(c, 256);
    w.sr_pw_w = b.alloc<__nv_bfloat16>(std::size_t(c) * c, 256);
    w.sr_pw_b = b.alloc<__nv_bfloat16>(c, 256);
  }

  const int n_res = cfg.total_res_blocks();
  w.res_blocks.resize(std::size_t(n_res));
  for (int i = 0; i < n_res; ++i) {
    auto& rb = w.res_blocks[std::size_t(i)];
    rb.in_norm_w = b.alloc<float>(c, 256);
    rb.in_norm_b = b.alloc<float>(c, 256);
    rb.in_conv_b = b.alloc<float>(c, 256);
    rb.out_norm_w = b.alloc<float>(c, 256);
    rb.out_norm_b = b.alloc<float>(c, 256);
    rb.out_conv_b = b.alloc<float>(c, 256);
  }

  int n_tc = 0;
  for (UpscalerBlockKind k : cfg.in_blocks) n_tc += (k == UpscalerBlockKind::temporal_conv) ? 1 : 0;
  for (UpscalerBlockKind k : cfg.out_blocks) n_tc += (k == UpscalerBlockKind::temporal_conv) ? 1 : 0;
  w.temp_blocks.resize(std::size_t(n_tc));
  for (int i = 0; i < n_tc; ++i) {
    auto& tc = w.temp_blocks[std::size_t(i)];
    tc.norm_w = b.alloc<float>(c, 256);
    tc.norm_b = b.alloc<float>(c, 256);
    tc.dw_w = b.alloc<float>(std::size_t(c) * cfg.temporal_kernel, 256);
    tc.dw_b = b.alloc<float>(c, 256);
    tc.pw_w = b.alloc<__nv_bfloat16>(std::size_t(c) * c, 256);
    tc.pw_b = b.alloc<__nv_bfloat16>(c, 256);
  }

  if (resident) {
    const std::size_t conv_elems = std::size_t(3) * c * 9 * c;
    w.res_conv_w.resize(std::size_t(n_res) * 2);
    for (std::size_t i = 0; i < w.res_conv_w.size(); ++i) w.res_conv_w[i] = b.alloc<__nv_bfloat16>(conv_elems, 256);
  } else {
    const std::size_t slot_bytes = round_up(cfg.max_raw_conv_bytes, 256);
    w.stream_ring = b.alloc<std::byte>(std::size_t(k_ring_slots) * slot_bytes, 256);
    w.stream_conv_w = b.alloc<__nv_bfloat16>(std::size_t(3) * c * 9 * c, 256);
  }
  return w;
}

struct ActivationBufs {
  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* h = nullptr;
  __nv_bfloat16* norm_buf = nullptr;
  __nv_bfloat16* dw_buf = nullptr;
  float2* stats = nullptr;
  void* gn_ws = nullptr;
  void* blas_ws = nullptr;
};

ActivationBufs carve_activations(nn::Ctx& c, const LatentUpscalerConfig& cfg, int t, int h1, int w1, int h2, int w2,
                                 int slab) {
  const std::size_t hw1 = std::size_t(h1) * w1;
  const std::size_t hw2 = std::size_t(h2) * w2;
  const std::size_t max_hw = std::max(hw1, hw2);
  const int radius = std::max(1, cfg.temporal_kernel / 2);
  const int eff_slab = std::min(t, std::max(1, slab));
  const int halo_frames = std::min(t, eff_slab + 2 * radius);

  ActivationBufs a{};
  const std::size_t full_elems = std::size_t(t) * max_hw * cfg.channels;
  a.x = static_cast<__nv_bfloat16*>(c.alloc_ws(full_elems * sizeof(__nv_bfloat16)).data);
  a.h = static_cast<__nv_bfloat16*>(c.alloc_ws(full_elems * sizeof(__nv_bfloat16)).data);
  a.norm_buf = static_cast<__nv_bfloat16*>(
      c.alloc_ws(std::size_t(halo_frames) * max_hw * cfg.channels * sizeof(__nv_bfloat16)).data);
  a.dw_buf = static_cast<__nv_bfloat16*>(
      c.alloc_ws(std::size_t(eff_slab) * max_hw * cfg.channels * sizeof(__nv_bfloat16)).data);
  a.stats = static_cast<float2*>(c.alloc_ws(std::size_t(cfg.groups) * sizeof(float2)).data);
  const std::size_t gn_bytes = norm::group_norm_stats_workspace_bytes(1, int(std::size_t(t) * max_hw), cfg.groups);
  a.gn_ws = c.alloc_ws(gn_bytes).data;
  a.blas_ws = c.alloc_ws(vae::k_blas_ws_bytes).data;
  return a;
}

std::vector<float> compute_scale_embedding(const Safetensors& st, const LatentUpscalerConfig& cfg, float scale) {
  const int e_dim = cfg.emb_channels;
  const std::vector<float> w0 = read_as<float>(st, "embed.0.weight");
  const std::vector<float> b0 = read_as<float>(st, "embed.0.bias");
  const std::vector<float> w2 = read_as<float>(st, "embed.2.weight");
  const std::vector<float> b2 = read_as<float>(st, "embed.2.bias");
  const float x0 = scale - 1.0f;
  std::vector<float> h0(static_cast<std::size_t>(e_dim), 0.0f);
  for (int i = 0; i < e_dim; ++i) h0[std::size_t(i)] = silu_f32(w0[std::size_t(i)] * x0 + b0[std::size_t(i)]);
  std::vector<float> e_tilde(static_cast<std::size_t>(e_dim), 0.0f);
  for (int i = 0; i < e_dim; ++i) {
    float acc = b2[std::size_t(i)];
    for (int j = 0; j < e_dim; ++j) acc += w2[std::size_t(i) * e_dim + j] * h0[std::size_t(j)];
    e_tilde[std::size_t(i)] = silu_f32(acc);
  }
  return e_tilde;
}

void fold_adagn_host(const Safetensors& st, const std::string& pfx, std::span<const float> e_tilde, int channels,
                     std::vector<float>& w_out, std::vector<float>& b_out) {
  const int e_dim = int(e_tilde.size());
  const std::vector<float> emb_w = read_as<float>(st, pfx + "emb_layers.1.weight");
  const std::vector<float> emb_b = read_as<float>(st, pfx + "emb_layers.1.bias");
  const std::vector<float> nw = read_as<float>(st, pfx + "out_norm.weight");
  const std::vector<float> nb = read_as<float>(st, pfx + "out_norm.bias");
  w_out.resize(std::size_t(channels));
  b_out.resize(std::size_t(channels));
  for (int i = 0; i < channels; ++i) {
    float gamma = emb_b[std::size_t(i)];
    float beta = emb_b[std::size_t(channels + i)];
    const std::size_t r_g = std::size_t(i) * e_dim;
    const std::size_t r_b = std::size_t(channels + i) * e_dim;
    for (int j = 0; j < e_dim; ++j) {
      gamma += emb_w[r_g + j] * e_tilde[std::size_t(j)];
      beta += emb_w[r_b + j] * e_tilde[std::size_t(j)];
    }
    const float one_plus_g = 1.0f + gamma;
    w_out[std::size_t(i)] = nw[std::size_t(i)] * one_plus_g;
    b_out[std::size_t(i)] = nb[std::size_t(i)] * one_plus_g + beta;
  }
}

void upload_conv3d_raw_and_transpose(const Safetensors& st, std::string_view key, int c_out, int c_in, int c_in_pad,
                                     __nv_bfloat16* dst, void* stage_dev, PinnedUploader& uploader,
                                     cudaStream_t stream) {
  const TensorView& tv = st.at(key);
  uploader.upload(stage_dev, st.slice(tv), stream);
  latent_upscaler::transpose_conv3d_weight_to_bf16(stage_dev, tv.dtype, dst, c_out, c_in, c_in_pad, 3, stream);
}

struct StreamSchedule {
  Pieces pieces;
  std::vector<Dtype> dtypes;
};

void load_latent_stats(const Safetensors& st, const std::filesystem::path& vae_checkpoint, int c_in,
                       std::vector<float>& mean_out, std::vector<float>& std_out) {
  auto try_from = [&](const Safetensors& src) -> bool {
    if (!src.has("latents_mean") || !src.has("latents_std")) return false;
    const TensorView& m = src.at("latents_mean");
    const TensorView& s = src.at("latents_std");
    if (!is_float_dtype(m.dtype) || !is_float_dtype(s.dtype) || m.shape.size() != 1 || s.shape.size() != 1 ||
        m.shape[0] != c_in || s.shape[0] != c_in)
      return false;
    mean_out = read_as<float>(src, "latents_mean");
    std_out = read_as<float>(src, "latents_std");
    return true;
  };
  if (try_from(st)) return;
  if (!vae_checkpoint.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(vae_checkpoint, ec) && !ec) {
      const Safetensors vae_st(vae_checkpoint);
      if (try_from(vae_st)) return;
    }
  }
  mean_out.assign(vae::k_default_latents_mean.begin(), vae::k_default_latents_mean.begin() + c_in);
  std_out.assign(vae::k_default_latents_std.begin(), vae::k_default_latents_std.begin() + c_in);
}

void upload_static_and_prepare(const Safetensors& st, const std::filesystem::path& vae_checkpoint,
                               const LatentUpscalerConfig& cfg, float scale, bool resident, StaticDeviceWeights& w,
                               StreamSchedule& sched, PinnedUploader& uploader, void* raw_stage_dev,
                               cudaStream_t stream) {
  const int c = cfg.channels;
  const int c_in = cfg.in_channels;
  const int c_in_pad = int(round_up(std::size_t(c_in), 32));
  const std::vector<float> e_tilde = compute_scale_embedding(st, cfg, scale);

  std::vector<float> lat_mean, lat_std;
  load_latent_stats(st, vae_checkpoint, c_in, lat_mean, lat_std);
  uploader.upload(w.latents_mean, lat_mean.data(), std::size_t(c_in) * sizeof(float), stream);
  uploader.upload(w.latents_std, lat_std.data(), std::size_t(c_in) * sizeof(float), stream);

  upload_conv3d_raw_and_transpose(st, "conv_in.weight", c, c_in, c_in_pad, w.conv_in_w, raw_stage_dev, uploader,
                                  stream);
  upload_conv3d_raw_and_transpose(st, "conv_out.weight", c_in, c, c, w.conv_out_w, raw_stage_dev, uploader, stream);

  auto upload_f32 = [&](std::string_view key, float* dst) {
    const std::vector<float> tmp = read_as<float>(st, key);
    uploader.upload(dst, tmp.data(), tmp.size() * sizeof(float), stream);
  };
  auto upload_bf16 = [&](std::string_view key, __nv_bfloat16* dst) {
    const std::vector<__nv_bfloat16> tmp = read_as<__nv_bfloat16>(st, key);
    uploader.upload(dst, tmp.data(), tmp.size() * sizeof(__nv_bfloat16), stream);
  };
  upload_f32("conv_in.bias", w.conv_in_b);
  upload_f32("norm_out.weight", w.norm_out_w);
  upload_f32("norm_out.bias", w.norm_out_b);
  upload_f32("conv_out.bias", w.conv_out_b);
  if (cfg.has_spatial_residual) {
    upload_f32("spatial_residual.depthwise.weight", w.sr_dw_w);
    upload_f32("spatial_residual.depthwise.bias", w.sr_dw_b);
    upload_bf16("spatial_residual.pointwise.weight", w.sr_pw_w);
    upload_bf16("spatial_residual.pointwise.bias", w.sr_pw_b);
  }

  if (!resident) sched.pieces.slot_bytes = round_up(cfg.max_raw_conv_bytes, 256);

  int res_idx = 0, tc_idx = 0;
  std::vector<float> folded_w, folded_b;
  auto process_stage = [&](const char* stage, const std::vector<UpscalerBlockKind>& kinds) {
    for (int idx = 0; idx < int(kinds.size()); ++idx) {
      const std::string pfx = block_prefix(stage, idx);
      if (kinds[std::size_t(idx)] == UpscalerBlockKind::res_block) {
        auto& rb = w.res_blocks[std::size_t(res_idx)];
        upload_f32(pfx + "in_layers.0.weight", rb.in_norm_w);
        upload_f32(pfx + "in_layers.0.bias", rb.in_norm_b);
        upload_f32(pfx + "in_layers.2.bias", rb.in_conv_b);
        fold_adagn_host(st, pfx, e_tilde, c, folded_w, folded_b);
        uploader.upload(rb.out_norm_w, folded_w.data(), folded_w.size() * sizeof(float), stream);
        uploader.upload(rb.out_norm_b, folded_b.data(), folded_b.size() * sizeof(float), stream);
        upload_f32(pfx + "out_layers.2.bias", rb.out_conv_b);
        const std::string k1 = pfx + "in_layers.2.weight";
        const std::string k2 = pfx + "out_layers.2.weight";
        if (resident) {
          upload_conv3d_raw_and_transpose(st, k1, c, c, c, w.res_conv_w[std::size_t(res_idx) * 2], raw_stage_dev,
                                          uploader, stream);
          upload_conv3d_raw_and_transpose(st, k2, c, c, c, w.res_conv_w[std::size_t(res_idx) * 2 + 1], raw_stage_dev,
                                          uploader, stream);
        } else {
          const TensorView& tv1 = st.at(k1);
          const TensorView& tv2 = st.at(k2);
          sched.pieces.copies.push_back({Copy{tv1.data, 0, tv1.bytes, &st.shard(tv1.shard)}});
          sched.dtypes.push_back(tv1.dtype);
          sched.pieces.copies.push_back({Copy{tv2.data, 0, tv2.bytes, &st.shard(tv2.shard)}});
          sched.dtypes.push_back(tv2.dtype);
        }
        ++res_idx;
      } else {
        auto& tc = w.temp_blocks[std::size_t(tc_idx)];
        upload_f32(pfx + "norm.weight", tc.norm_w);
        upload_f32(pfx + "norm.bias", tc.norm_b);
        upload_f32(pfx + "dwconv.weight", tc.dw_w);
        upload_f32(pfx + "dwconv.bias", tc.dw_b);
        upload_bf16(pfx + "pwconv.weight", tc.pw_w);
        upload_bf16(pfx + "pwconv.bias", tc.pw_b);
        ++tc_idx;
      }
    }
  };
  process_stage("in_blocks", cfg.in_blocks);
  process_stage("out_blocks", cfg.out_blocks);
}

void run_conv3d_slabbed_gn(const __nv_bfloat16* x_in, const float2* stats, const float* gn_w, const float* gn_b,
                           const __nv_bfloat16* conv_w, const float* conv_b, const __nv_bfloat16* residual_base,
                           __nv_bfloat16* y_out, __nv_bfloat16* norm_buf, int t, int h, int w, int c_in, int c_out,
                           int groups, int slab, cudaStream_t stream) {
  const std::size_t frame_in = std::size_t(h) * w * c_in;
  const std::size_t frame_out = std::size_t(h) * w * c_out;
  const int hw = h * w;
  for (int t0 = 0; t0 < t; t0 += slab) {
    const SlabBounds sb = upscaler_slab_bounds(t0, slab, t, 1);
    const int n_in = sb.b - sb.a;
    const int n_out = sb.t1 - sb.t0;
    norm::group_norm_apply_bf16(x_in + std::size_t(sb.a) * frame_in, stats, gn_w, gn_b, norm_buf, 1, n_in * hw, c_in,
                                groups, true, stream);
    conv::Conv3dParams cp{};
    cp.x = norm_buf;
    cp.weight = conv_w;
    cp.bias = conv_b;
    cp.residual = residual_base ? (residual_base + std::size_t(sb.t0) * frame_out) : nullptr;
    cp.out = y_out + std::size_t(sb.t0) * frame_out;
    cp.frames = n_out;
    cp.frames_in = n_in;
    cp.h_in = h;
    cp.w_in = w;
    cp.h_out = h;
    cp.w_out = w;
    cp.c_in = c_in;
    cp.c_out = c_out;
    cp.kt = 3;
    cp.stride = 1;
    cp.pad_top = 1;
    cp.pad_left = 1;
    cp.pad_t = sb.pad_t;
    cp.pad_t_back = sb.pad_t_back;
    conv::conv3d_bf16(cp, stream);
  }
}

void run_stage_blocks(const LatentUpscalerConfig& cfg, const std::vector<UpscalerBlockKind>& kinds,
                      const StaticDeviceWeights& wt, const StreamSchedule& sched, Ring* ring, int& res_idx,
                      int& tc_idx, ActivationBufs& a, int t, int h, int w, int slab,
                      const std::atomic<bool>* cancel_flag, cudaStream_t stream) {
  const int c = cfg.channels;
  const int hw = h * w;
  const int thw = t * hw;
  const std::size_t frame_elems = std::size_t(hw) * c;
  const int tc_radius = cfg.temporal_kernel / 2;

  auto fetch_conv_w = [&](int piece_idx) -> const __nv_bfloat16* {
    if (!ring) return wt.res_conv_w[std::size_t(piece_idx)];
    Ring::Guard guard = ring->lease(piece_idx);
    latent_upscaler::transpose_conv3d_weight_to_bf16(guard.ptr, sched.dtypes[std::size_t(piece_idx)], wt.stream_conv_w,
                                                     c, c, c, 3, stream);
    guard.release();
    return wt.stream_conv_w;
  };

  for (UpscalerBlockKind kind : kinds) {
    check_cancelled(cancel_flag);
    if (kind == UpscalerBlockKind::res_block) {
      const ResBlockStatic& rb = wt.res_blocks[std::size_t(res_idx)];
      norm::group_norm_stats_bf16(a.x, a.stats, a.gn_ws, 1, thw, c, cfg.groups, cfg.gn_eps, stream);
      const __nv_bfloat16* w1 = fetch_conv_w(res_idx * 2);
      run_conv3d_slabbed_gn(a.x, a.stats, rb.in_norm_w, rb.in_norm_b, w1, rb.in_conv_b, nullptr, a.h, a.norm_buf, t,
                            h, w, c, c, cfg.groups, slab, stream);
      norm::group_norm_stats_bf16(a.h, a.stats, a.gn_ws, 1, thw, c, cfg.groups, cfg.gn_eps, stream);
      const __nv_bfloat16* w2 = fetch_conv_w(res_idx * 2 + 1);
      run_conv3d_slabbed_gn(a.h, a.stats, rb.out_norm_w, rb.out_norm_b, w2, rb.out_conv_b, a.x, a.x, a.norm_buf, t,
                            h, w, c, c, cfg.groups, slab, stream);
      ++res_idx;
    } else {
      const TemporalConvStatic& tc = wt.temp_blocks[std::size_t(tc_idx)];
      norm::group_norm_stats_bf16(a.x, a.stats, a.gn_ws, 1, thw, c, cfg.groups, cfg.gn_eps, stream);
      const bool single_slab = (slab >= t);
      for (int t0 = 0; t0 < t; t0 += slab) {
        const SlabBounds sb = upscaler_slab_bounds(t0, slab, t, tc_radius);
        const int n_in = sb.b - sb.a;
        const int n_out = sb.t1 - sb.t0;
        norm::group_norm_apply_bf16(a.x + std::size_t(sb.a) * frame_elems, a.stats, tc.norm_w, tc.norm_b, a.norm_buf,
                                    1, n_in * hw, c, cfg.groups, true, stream);
        latent_upscaler::temporal_dwconv_ndhwc_bf16(a.norm_buf, tc.dw_w, tc.dw_b, a.dw_buf, n_in, n_out, sb.t_offset,
                                                    hw, c, cfg.temporal_kernel, stream);
        __nv_bfloat16* y_slab = (single_slab ? a.x : a.h) + std::size_t(sb.t0) * frame_elems;
        if (!single_slab) {
          CUDA_CHECK(cudaMemcpyAsync(y_slab, a.x + std::size_t(sb.t0) * frame_elems,
                                     std::size_t(n_out) * frame_elems * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream));
        }
        linear::dense_gemm({.w = tc.pw_w,
                            .x = a.dw_buf,
                            .y = y_slab,
                            .bias = tc.pw_b,
                            .m = n_out * hw,
                            .n = c,
                            .k = c,
                            .ab_type = CUDA_R_16BF,
                            .cd_type = CUDA_R_16BF,
                            .compute = CUBLAS_COMPUTE_32F,
                            .beta = 1.0f,
                            .workspace = a.blas_ws,
                            .workspace_bytes = vae::k_blas_ws_bytes},
                           stream);
      }
      if (!single_slab) std::swap(a.x, a.h);
      ++tc_idx;
    }
  }
}

void run_spatial_residual(const LatentUpscalerConfig& cfg, const StaticDeviceWeights& wt, ActivationBufs& a, int t,
                          int h, int w, int slab, cudaStream_t stream) {
  const int c = cfg.channels;
  const int hw = h * w;
  const std::size_t frame_elems = std::size_t(hw) * c;
  for (int t0 = 0; t0 < t; t0 += slab) {
    const int n_out = std::min(slab, t - t0);
    __nv_bfloat16* x_slab = a.x + std::size_t(t0) * frame_elems;
    latent_upscaler::spatial_dwconv3x3_silu_ndhwc_bf16(x_slab, wt.sr_dw_w, wt.sr_dw_b, a.dw_buf, n_out, h, w, c, stream);
    linear::dense_gemm({.w = wt.sr_pw_w,
                        .x = a.dw_buf,
                        .y = x_slab,
                        .bias = wt.sr_pw_b,
                        .m = n_out * hw,
                        .n = c,
                        .k = c,
                        .ab_type = CUDA_R_16BF,
                        .cd_type = CUDA_R_16BF,
                        .compute = CUBLAS_COMPUTE_32F,
                        .beta = 1.0f,
                        .workspace = a.blas_ws,
                        .workspace_bytes = vae::k_blas_ws_bytes},
                       stream);
  }
}

}

SlabBounds upscaler_slab_bounds(int t0, int slab, int total_t, int radius) noexcept {
  const int t1 = std::min(total_t, t0 + std::max(1, slab));
  const int a = std::max(0, t0 - radius);
  const int b = std::min(total_t, t1 + radius);
  return {.t0 = t0,
          .t1 = t1,
          .a = a,
          .b = b,
          .pad_t = (t0 == 0) ? radius : 0,
          .pad_t_back = (t1 == total_t) ? radius : 0,
          .t_offset = t0 - a};
}

std::size_t upscaler_activation_bytes(const LatentUpscalerConfig& cfg, int t, int h1, int w1, int h2, int w2,
                                      int slab) {
  nn::Ctx m = nn::Ctx::measure();
  (void)carve_activations(m, cfg, t, h1, w1, h2, w2, slab);
  const int c_in_pad = int(round_up(std::size_t(cfg.in_channels), 32));
  {
    auto sc = m.scope();
    (void)m.alloc_ws(std::size_t(cfg.in_channels) * t * h1 * w1 * sizeof(float));
    (void)m.alloc_ws(std::size_t(t) * h1 * w1 * c_in_pad * sizeof(__nv_bfloat16));
  }
  {
    auto sc = m.scope();
    (void)m.alloc_ws(std::size_t(t) * h2 * w2 * cfg.in_channels * sizeof(__nv_bfloat16));
    (void)m.alloc_ws(std::size_t(cfg.in_channels) * t * h2 * w2 * sizeof(float));
  }
  {
    auto sc = m.scope();
    (void)m.alloc_ws(std::max(cfg.max_raw_conv_bytes, std::size_t(1)));
  }
  return m.total_bytes();
}

UpscalerMemPlan plan_upscaler_memory(const LatentUpscalerConfig& cfg, int t, int h1, int w1, int h2, int w2,
                                     std::size_t avail_no_evict_bytes, std::size_t avail_after_park_bytes) {
  const int full_slab = std::min(t, k_max_auto_slab);
  auto try_tier = [&](UpscalerMemPlan::Tier tier, bool resident, bool needs_park, std::size_t weight_bytes,
                      std::size_t budget, std::initializer_list<int> candidates) -> std::optional<UpscalerMemPlan> {
    int prev = -1;
    for (int cand : candidates) {
      const int slab = std::min(t, std::max(1, cand));
      if (slab == prev) continue;
      prev = slab;
      const std::size_t act = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, slab);
      if (vram::sat_add(weight_bytes, act) <= budget) {
        return UpscalerMemPlan{.tier = tier,
                               .resident = resident,
                               .needs_park = needs_park,
                               .slab = slab,
                               .activation_bytes = act,
                               .weight_bytes = weight_bytes,
                               .total_vram_bytes = weight_bytes + act};
      }
    }
    return std::nullopt;
  };
  if (auto p = try_tier(UpscalerMemPlan::Tier::resident_no_evict, true, false, cfg.resident_weight_bytes,
                        avail_no_evict_bytes, {full_slab, k_default_slab}))
    return *p;
  if (auto p = try_tier(UpscalerMemPlan::Tier::stream_no_evict, false, false, cfg.stream_weight_bytes,
                        avail_no_evict_bytes, {full_slab, k_default_slab}))
    return *p;
  if (auto p = try_tier(UpscalerMemPlan::Tier::stream_after_park, false, true, cfg.stream_weight_bytes,
                        avail_after_park_bytes, {full_slab, k_default_slab, 8, 4, 2, 1}))
    return *p;
  const std::size_t act1 = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, 1);
  return {.tier = UpscalerMemPlan::Tier::tight_slab1_fallback,
          .resident = false,
          .needs_park = true,
          .slab = 1,
          .activation_bytes = act1,
          .weight_bytes = cfg.stream_weight_bytes,
          .total_vram_bytes = cfg.stream_weight_bytes + act1};
}

bool LatentUpscaler::has_spatial_residual(const Safetensors& st) noexcept {
  return st.has("spatial_residual.depthwise.weight") || st.has("spatial_residual.depthwise.bias") ||
         st.has("spatial_residual.pointwise.weight") || st.has("spatial_residual.pointwise.bias");
}

LatentUpscalerConfig LatentUpscaler::probe(const Safetensors& st) {
  static constexpr const char* k_req[] = {"conv_in.weight",           "conv_in.bias",
                                          "in_blocks.0.emb_layers.1.weight", "in_blocks.1.dwconv.weight",
                                          "conv_out.weight",          "conv_out.bias",
                                          "embed.0.weight",           "embed.0.bias",
                                          "embed.2.weight",           "embed.2.bias",
                                          "norm_out.weight",          "norm_out.bias"};
  for (const char* k : k_req) {
    if (!st.has(k)) throw std::runtime_error(std::string("latent_upscaler: missing required tensor '") + k + "'");
  }
  const TensorView& ci_w = st.at("conv_in.weight");
  if (!is_float_dtype(ci_w.dtype) || ci_w.shape.size() != 5 || ci_w.shape[2] != 3 || ci_w.shape[3] != 3 ||
      ci_w.shape[4] != 3) {
    throw std::runtime_error("latent_upscaler: invalid conv_in.weight shape " + format_shape(ci_w.shape));
  }
  const int channels = int(ci_w.shape[0]);
  const int in_channels = int(ci_w.shape[1]);
  if (in_channels != model::latent_channels) {
    throw std::runtime_error(std::format("latent_upscaler: expected {} input channels, got {}",
                                         model::latent_channels, in_channels));
  }
  if (channels <= 0 || (channels % 32) != 0) {
    throw std::runtime_error("latent_upscaler: channels must be a positive multiple of 32");
  }
  expect_float(st, "conv_in.bias", {channels});
  const TensorView& co_w = expect_float(st, "conv_out.weight", {in_channels, channels, 3, 3, 3});
  expect_float(st, "conv_out.bias", {in_channels});
  expect_float(st, "norm_out.weight", {channels});
  expect_float(st, "norm_out.bias", {channels});

  const TensorView& e2_w = st.at("embed.2.weight");
  if (!is_float_dtype(e2_w.dtype) || e2_w.shape.size() != 2 || e2_w.shape[0] <= 0 || e2_w.shape[0] != e2_w.shape[1]) {
    throw std::runtime_error("latent_upscaler: invalid embed.2.weight shape " + format_shape(e2_w.shape));
  }
  const int emb_channels = int(e2_w.shape[0]);
  expect_float(st, "embed.0.weight", {emb_channels, 1});
  expect_float(st, "embed.0.bias", {emb_channels});
  expect_float(st, "embed.2.bias", {emb_channels});

  LatentUpscalerConfig cfg{};
  cfg.in_channels = in_channels;
  cfg.channels = channels;
  cfg.emb_channels = emb_channels;
  cfg.checkpoint_bytes = st.total_bytes();
  cfg.max_raw_conv_bytes = std::max(ci_w.bytes, co_w.bytes);
  validate_stage_blocks(st, "in_blocks", channels, emb_channels, cfg.temporal_kernel, cfg.in_blocks,
                        cfg.max_raw_conv_bytes);
  validate_stage_blocks(st, "out_blocks", channels, emb_channels, cfg.temporal_kernel, cfg.out_blocks,
                        cfg.max_raw_conv_bytes);
  if (cfg.temporal_kernel <= 0) throw std::runtime_error("latent_upscaler: missing TemporalConv block");

  if (has_spatial_residual(st)) {
    expect_float(st, "spatial_residual.depthwise.weight", {channels, 1, 1, 3, 3});
    expect_float(st, "spatial_residual.depthwise.bias", {channels});
    expect_float(st, "spatial_residual.pointwise.weight", {channels, channels, 1, 1, 1});
    expect_float(st, "spatial_residual.pointwise.bias", {channels});
    cfg.has_spatial_residual = true;
  }

  Bump b_res = Bump::measure();
  (void)carve_weights(b_res, cfg, true);
  cfg.resident_weight_bytes = b_res.bytes();

  Bump b_str = Bump::measure();
  (void)carve_weights(b_str, cfg, false);
  cfg.stream_weight_bytes = b_str.bytes();
  return cfg;
}

LatentUpscalerConfig LatentUpscaler::probe(const std::filesystem::path& path) {
  const Safetensors st(path);
  return probe(st);
}

std::vector<float> LatentUpscaler::upscale(const std::filesystem::path& checkpoint, std::span<const float> video_latent,
                                           int t, int h1, int w1, int h2, int w2, const UpscaleExecOpts& opts,
                                           cudaStream_t stream) {
  TELA_CHECK(t > 0 && h1 > 0 && w1 > 0 && h2 > 0 && w2 > 0, "latent_upscaler::upscale: invalid latent shape");
  const std::size_t in_floats = std::size_t(model::latent_channels) * t * h1 * w1;
  TELA_CHECK(video_latent.size() == in_floats, "latent_upscaler::upscale: video_latent size mismatch");
  if (h2 == h1 && w2 == w1) return {video_latent.begin(), video_latent.end()};

  check_cancelled(opts.cancel_flag);
  gpu::DeviceGuard dev_guard(opts.device);

  // Reverse teardown stops RingFeeder before draining uploader/Arena/Safetensors (zero race).
  Safetensors st(checkpoint);
  const LatentUpscalerConfig cfg = probe(st);

  const std::size_t avail_no_evict =
      opts.avail_no_evict_bytes.value_or(vram::usable_bytes(opts.device, 0, opts.vram_budget_bytes));
  const std::size_t avail_after_park = opts.avail_after_park_bytes.value_or(avail_no_evict);

  UpscalerMemPlan plan = plan_upscaler_memory(cfg, t, h1, w1, h2, w2, avail_no_evict, avail_after_park);
  if (opts.force_resident.has_value()) {
    plan.resident = *opts.force_resident;
    plan.weight_bytes = plan.resident ? cfg.resident_weight_bytes : cfg.stream_weight_bytes;
    plan.needs_park = false;
  }
  if (opts.force_slab > 0) {
    plan.slab = opts.force_slab;
    plan.activation_bytes = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, plan.slab);
  }
  plan.total_vram_bytes = plan.weight_bytes + plan.activation_bytes;

  if (plan.tier == UpscalerMemPlan::Tier::tight_slab1_fallback) {
    log("[tela:perf]", "event=latent_upscaler_tight_vram reason=exceeds_budget impact=slab1_best_effort");
    perf::state().note("latent_upscaler_tight_vram", "latent upscaler exceeds VRAM budget; attempting SLAB=1");
  } else if (plan.slab < std::min(t, k_default_slab)) {
    log("[tela:perf]", std::format("event=latent_upscaler_slab reason=vram_budget impact=slab_{}", plan.slab));
    perf::state().note("latent_upscaler_slab", "latent upscaler reduced temporal slab to fit VRAM budget");
  }

  const os::HostTier host_tier =
      opts.force_host_tier.value_or(os::plan_host_tier(cfg.checkpoint_bytes, k_upload_slot_bytes * 2,
                                                       cuda::probe_host_budget(opts.device)));
  if (host_tier == os::HostTier::disk) {
    log("[tela:perf]", "event=latent_upscaler_disk_tier reason=host_ram_budget impact=disk_streaming");
    perf::state().note("latent_upscaler_disk_tier", "latent upscaler streaming weights from disk");
  }
  ScopeGuard drop_disk_pages{[&] {
    if (host_tier == os::HostTier::disk) st.drop_pages(std::size_t(64) << 20);
  }};
  if (host_tier != os::HostTier::host_pinned && opts.on_release_peer_pins) opts.on_release_peer_pins();
  if (plan.needs_park && opts.on_need_park) opts.on_need_park(plan.total_vram_bytes);

  PinnedUploader uploader("latent_upscaler_upload", k_upload_slot_bytes);
  Arena local_arena;
  Arena& arena = opts.arena ? *opts.arena : local_arena;
  arena.resize(round_up(plan.weight_bytes, 256) + plan.activation_bytes);
  PinnedUploader::DrainGuard drain_uploader(uploader);

  nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity(), stream);
  void* weight_base = ctx.alloc_ws(plan.weight_bytes).data;
  Bump weight_bump = Bump::over(weight_base, plan.weight_bytes);
  StaticDeviceWeights wt = carve_weights(weight_bump, cfg, plan.resident);
  ActivationBufs act = carve_activations(ctx, cfg, t, h1, w1, h2, w2, plan.slab);

  StreamSchedule sched;
  const float scale = cfg.has_spatial_residual
                          ? float(std::sqrt((double(h2) * double(w2)) / (double(h1) * double(w1))))
                          : 0.5f * (float(w2) / float(w1) + float(h2) / float(h1));
  {
    auto stage_sc = ctx.scope();
    void* raw_stage = ctx.alloc_ws(std::max(cfg.max_raw_conv_bytes, std::size_t(1))).data;
    upload_static_and_prepare(st, opts.vae_checkpoint, cfg, scale, plan.resident, wt, sched, uploader, raw_stage,
                              stream);
  }

  const int c_in = cfg.in_channels;
  const int c_in_pad = int(round_up(std::size_t(c_in), 32));
  {
    auto in_sc = ctx.scope();
    auto* dev_in_f32 = static_cast<float*>(ctx.alloc_ws(in_floats * sizeof(float)).data);
    auto* dev_in_bf16 =
        static_cast<__nv_bfloat16*>(ctx.alloc_ws(std::size_t(t) * h1 * w1 * c_in_pad * sizeof(__nv_bfloat16)).data);
    uploader.upload(dev_in_f32, video_latent.data(), in_floats * sizeof(float), stream);
    latent_upscaler::renorm_video_to_ndhwc_bf16(dev_in_f32, wt.latents_mean, wt.latents_std, dev_in_bf16, t, h1, w1,
                                                c_in, c_in_pad, stream);
    const std::size_t in_frame = std::size_t(h1) * w1 * c_in_pad;
    const std::size_t out_frame = std::size_t(h1) * w1 * cfg.channels;
    for (int t0 = 0; t0 < t; t0 += plan.slab) {
      const SlabBounds sb = upscaler_slab_bounds(t0, plan.slab, t, 1);
      conv::Conv3dParams cp{};
      cp.x = dev_in_bf16 + std::size_t(sb.a) * in_frame;
      cp.weight = wt.conv_in_w;
      cp.bias = wt.conv_in_b;
      cp.out = act.x + std::size_t(sb.t0) * out_frame;
      cp.frames = sb.t1 - sb.t0;
      cp.frames_in = sb.b - sb.a;
      cp.h_in = h1;
      cp.w_in = w1;
      cp.h_out = h1;
      cp.w_out = w1;
      cp.c_in = c_in_pad;
      cp.c_out = cfg.channels;
      cp.kt = 3;
      cp.stride = 1;
      cp.pad_top = 1;
      cp.pad_left = 1;
      cp.pad_t = sb.pad_t;
      cp.pad_t_back = sb.pad_t_back;
      conv::conv3d_bf16(cp, stream);
    }
  }

  {
    std::optional<Ring> ring;
    if (!plan.resident) {
      ring.emplace(sched.pieces, k_ring_slots, wt.stream_ring, stream, &uploader);
      ring->prefetch();
    }
    int res_idx = 0, tc_idx = 0;
    Ring* ring_ptr = ring ? &*ring : nullptr;
    run_stage_blocks(cfg, cfg.in_blocks, wt, sched, ring_ptr, res_idx, tc_idx, act, t, h1, w1, plan.slab,
                     opts.cancel_flag, stream);

    latent_upscaler::resize_bilinear_ndhwc_bf16(act.x, act.h, t, h1, w1, h2, w2, cfg.channels, stream);
    std::swap(act.x, act.h);
    if (cfg.has_spatial_residual) run_spatial_residual(cfg, wt, act, t, h2, w2, plan.slab, stream);

    run_stage_blocks(cfg, cfg.out_blocks, wt, sched, ring_ptr, res_idx, tc_idx, act, t, h2, w2, plan.slab,
                     opts.cancel_flag, stream);
  }

  const std::size_t out_floats = std::size_t(c_in) * t * h2 * w2;
  std::vector<float> out_host(out_floats);
  {
    auto out_sc = ctx.scope();
    auto* dev_out_bf16 =
        static_cast<__nv_bfloat16*>(ctx.alloc_ws(std::size_t(t) * h2 * w2 * c_in * sizeof(__nv_bfloat16)).data);
    auto* dev_out_f32 = static_cast<float*>(ctx.alloc_ws(out_floats * sizeof(float)).data);
    norm::group_norm_stats_bf16(act.x, act.stats, act.gn_ws, 1, t * h2 * w2, cfg.channels, cfg.groups, cfg.gn_eps,
                                stream);
    run_conv3d_slabbed_gn(act.x, act.stats, wt.norm_out_w, wt.norm_out_b, wt.conv_out_w, wt.conv_out_b, nullptr,
                          dev_out_bf16, act.norm_buf, t, h2, w2, cfg.channels, c_in, cfg.groups, plan.slab, stream);
    latent_upscaler::unrenorm_ndhwc_bf16_to_video(dev_out_bf16, wt.latents_mean, wt.latents_std, dev_out_f32, t, h2,
                                                  w2, c_in, stream);
    uploader.download(out_host.data(), dev_out_f32, out_floats * sizeof(float), stream);
  }
  gpu::sync_download(stream);
  return out_host;
}

}
