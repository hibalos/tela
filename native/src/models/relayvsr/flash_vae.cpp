#include "models/relayvsr/flash_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "kernels/attn/window2d.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/norm/norm.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/options.h"
#include "models/relayvsr/schedule.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tela::models::relayvsr {

RelayFlashVae::~RelayFlashVae() noexcept { release_vram(); }

void RelayFlashVae::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  clear_graph_cache();
  scratch_.release();
  state_arena_.release();
  weights_arena_.release();
  w_ = {};
  freqs_curr_dev_ = nullptr;
  freqs_past_dev_ = nullptr;
  z0_kf_dev_ = nullptr;
  u8_in_dev_ = nullptr;
  lr_padded_dev_ = nullptr;
  u8_out_dev_[0] = u8_out_dev_[1] = nullptr;
  f32_out_dev_ = nullptr;
  cond_slots_[0] = cond_slots_[1] = {};
  hist_slots_[0] = hist_slots_[1] = {};
  state_h_lat_ = state_w_lat_ = state_h_in_ = state_w_in_ = state_out_h_ = state_out_w_ = 0;
  state_f32_out_ = false;
  loaded_ = false;
}

void RelayFlashVae::load(const Safetensors& st, int expected_upscale_factor, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  release_vram();
  cfg_ = probe_flash_config(st, expected_upscale_factor);

  const int d = cfg_.dim;
  const int kv_dim = cfg_.kv_groups * cfg_.head_dim;

  auto layout = [&](Bump& b) {
    auto alloc_bf16 = [&](std::size_t elems) -> __nv_bfloat16* { return b.alloc<__nv_bfloat16>(elems); };
    auto alloc_f32 = [&](std::size_t elems) -> float* { return b.alloc<float>(elems); };
    auto make_lin = [&](int rows, int cols, bool with_bias) -> nn::Linear {
      nn::Linear l{};
      l.format = linear::Format::bf16;
      l.w.codes = alloc_bf16(std::size_t(rows) * cols);
      if (with_bias) l.w.bias = alloc_bf16(static_cast<std::size_t>(rows));
      l.w.rows = rows;
      l.w.cols = cols;
      l.chunk_rows = 8192;
      return l;
    };

    w_.lr_conv0_w = alloc_bf16(std::size_t(64) * 3 * 9);
    w_.lr_conv0_b = alloc_f32(64);
    w_.lr_conv2_w = alloc_bf16(std::size_t(128) * 64 * 9);
    w_.lr_conv2_b = alloc_f32(128);
    w_.lr_conv4_w = alloc_bf16(std::size_t(128) * 128 * 9);
    w_.lr_conv4_b = alloc_f32(128);
    w_.lr_conv6 = make_lin(d, 128, true);
    w_.lr_norm = alloc_bf16(static_cast<std::size_t>(d));

    w_.cond_proj = make_lin(d, cfg_.latent_channels, true);
    w_.cond_norm = alloc_bf16(static_cast<std::size_t>(d));
    w_.video_type_embed = alloc_bf16(static_cast<std::size_t>(d));
    w_.cond_type_embed = alloc_bf16(static_cast<std::size_t>(d));

    w_.spatial_head = make_lin(cfg_.spatial_head_dim, d, true);
    w_.residual_proj = make_lin(k_flash_residual_channels, cfg_.spatial_head_dim, true);

    const int qkv_rows = d + 2 * kv_dim;
    w_.blocks.resize(static_cast<std::size_t>(cfg_.depth));
    for (int i = 0; i < cfg_.depth; ++i) {
      FlashBlockWeights& blk = w_.blocks[static_cast<std::size_t>(i)];
      blk.attn_norm = alloc_bf16(static_cast<std::size_t>(d));
      blk.ffn_norm = alloc_bf16(static_cast<std::size_t>(d));
      blk.qkv = make_lin(qkv_rows, d, true);
      blk.cond_qkv = make_lin(qkv_rows, d, true);
      blk.key_norm = alloc_bf16(static_cast<std::size_t>(cfg_.head_dim));
      blk.value_norm = alloc_bf16(static_cast<std::size_t>(cfg_.head_dim));
      blk.output = make_lin(d, d, true);
      blk.gate_up = make_lin(2 * cfg_.hidden_dim, d, false);
      blk.down = make_lin(d, cfg_.hidden_dim, false);
    }
  };

  Bump m{};
  layout(m);
  const std::size_t bytes = m.bytes();
  weights_arena_.resize(bytes);
  std::vector<std::byte> host(bytes);
  Bump real = Bump::over(weights_arena_.at(0), bytes);
  layout(real);
  auto hptr = [&](const void* dev) -> std::byte* {
    return host.data() + static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev) -
                                                  reinterpret_cast<const std::byte*>(weights_arena_.at(0)));
  };
  auto fill_bf16 = [&](const std::string& key, const __nv_bfloat16* dev, std::size_t elems) {
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(hptr(dev)), elems);
  };
  auto fill_f32 = [&](const std::string& key, const float* dev, std::size_t elems) {
    read_into(st, key, reinterpret_cast<float*>(hptr(dev)), elems);
  };
  auto fill_conv3x3 = [&](const std::string& key, const __nv_bfloat16* dev, int c_out, int c_in) {
    const std::size_t elems = std::size_t(c_out) * c_in * 9;
    std::vector<__nv_bfloat16> oihw(elems);
    read_into(st, key, oihw.data(), elems);
    transpose_conv2d_oihw_to_ohwi(oihw.data(), reinterpret_cast<__nv_bfloat16*>(hptr(dev)), c_out, c_in, 3, 3);
  };
  auto fill_lin = [&](const std::string& stem, const nn::Linear& l, bool with_bias) {
    read_into(st, stem + ".weight", reinterpret_cast<__nv_bfloat16*>(hptr(l.w.codes)),
              std::size_t(l.w.rows) * l.w.cols);
    if (with_bias) {
      read_into(st, stem + ".bias", reinterpret_cast<__nv_bfloat16*>(hptr(l.w.bias)),
                static_cast<std::size_t>(l.w.rows));
    }
  };
  auto fill_qkv = [&](const std::string& q_stem, const std::string& k_stem, const std::string& v_stem,
                      const nn::Linear& l) {
    auto* wh = reinterpret_cast<__nv_bfloat16*>(hptr(l.w.codes));
    auto* bh = reinterpret_cast<__nv_bfloat16*>(hptr(l.w.bias));
    read_into(st, q_stem + ".weight", wh, std::size_t(d) * d);
    read_into(st, k_stem + ".weight", wh + std::size_t(d) * d, std::size_t(kv_dim) * d);
    read_into(st, v_stem + ".weight", wh + std::size_t(d + kv_dim) * d, std::size_t(kv_dim) * d);
    read_into(st, q_stem + ".bias", bh, static_cast<std::size_t>(d));
    read_into(st, k_stem + ".bias", bh + d, static_cast<std::size_t>(kv_dim));
    read_into(st, v_stem + ".bias", bh + d + kv_dim, static_cast<std::size_t>(kv_dim));
  };

  fill_conv3x3("lr_encoder.layers.0.weight", w_.lr_conv0_w, 64, 3);
  fill_f32("lr_encoder.layers.0.bias", w_.lr_conv0_b, 64);
  fill_conv3x3("lr_encoder.layers.2.weight", w_.lr_conv2_w, 128, 64);
  fill_f32("lr_encoder.layers.2.bias", w_.lr_conv2_b, 128);
  fill_conv3x3("lr_encoder.layers.4.weight", w_.lr_conv4_w, 128, 128);
  fill_f32("lr_encoder.layers.4.bias", w_.lr_conv4_b, 128);
  fill_lin("lr_encoder.layers.6", w_.lr_conv6, true);
  fill_bf16("lr_encoder.norm.weight", w_.lr_norm, static_cast<std::size_t>(d));
  fill_lin("condition_encoder.projection", w_.cond_proj, true);
  fill_bf16("condition_encoder.norm.weight", w_.cond_norm, static_cast<std::size_t>(d));
  fill_bf16("video_type_embedding", w_.video_type_embed, static_cast<std::size_t>(d));
  fill_bf16("condition_type_embedding", w_.cond_type_embed, static_cast<std::size_t>(d));
  fill_lin("spatial_head.0", w_.spatial_head, true);
  fill_lin("residual_projection", w_.residual_proj, true);

  const int n_threads = std::min(cfg_.depth, std::min(8, std::max(1, int(std::thread::hardware_concurrency()))));
  std::exception_ptr first_err;
  std::atomic<bool> failed{false};
  auto load_range = [&](int begin, int end) {
    try {
      for (int i = begin; i < end; ++i) {
        const std::string bp = "backbone.blocks." + std::to_string(i) + ".";
        const FlashBlockWeights& blk = w_.blocks[static_cast<std::size_t>(i)];
        fill_bf16(bp + "attention_norm.weight", blk.attn_norm, static_cast<std::size_t>(d));
        fill_bf16(bp + "feed_forward_norm.weight", blk.ffn_norm, static_cast<std::size_t>(d));
        fill_qkv(bp + "attention.query", bp + "attention.key", bp + "attention.value", blk.qkv);
        fill_qkv(bp + "attention.query", bp + "attention.condition_key", bp + "attention.condition_value", blk.cond_qkv);
        fill_bf16(bp + "attention.key_norm.weight", blk.key_norm, static_cast<std::size_t>(cfg_.head_dim));
        fill_bf16(bp + "attention.value_norm.weight", blk.value_norm, static_cast<std::size_t>(cfg_.head_dim));
        fill_lin(bp + "attention.output", blk.output, true);
        fill_lin(bp + "feed_forward.gate_up_proj", blk.gate_up, false);
        fill_lin(bp + "feed_forward.down", blk.down, false);
      }
    } catch (...) {
      if (!failed.exchange(true)) first_err = std::current_exception();
    }
  };
  if (n_threads <= 1) {
    load_range(0, cfg_.depth);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));
    const int chunk = (cfg_.depth + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
      const int begin = t * chunk;
      const int end = std::min(cfg_.depth, begin + chunk);
      if (begin < end) workers.emplace_back(load_range, begin, end);
    }
    for (std::thread& w : workers) w.join();
  }
  if (first_err) std::rethrow_exception(first_err);
  {
    PinnedUploader uploader("relayvsr_flash_vae_upload");
    PinnedUploader::DrainGuard drain(uploader);
    uploader.upload(weights_arena_.at(0), host.data(), host.size(), stream);
  }
  loaded_ = true;
}

void RelayFlashVae::ensure_state(int h_lat, int w_lat, int h_in, int w_in, int out_h, int out_w, bool need_f32_out,
                                 cudaStream_t stream) {
  if (state_h_lat_ == h_lat && state_w_lat_ == w_lat && state_h_in_ == h_in && state_w_in_ == w_in &&
      state_out_h_ == out_h && state_out_w_ == out_w && state_f32_out_ == need_f32_out && state_arena_.capacity() > 0) {
    return;
  }
  clear_graph_cache();
  state_h_lat_ = state_w_lat_ = state_h_in_ = state_w_in_ = state_out_h_ = state_out_w_ = 0;
  state_f32_out_ = false;

  const std::size_t s_tok = std::size_t(h_lat) * w_lat;
  const std::size_t rope_elems = s_tok * static_cast<std::size_t>(cfg_.head_dim / 2);
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.kv_groups * cfg_.head_dim);
  const std::size_t kv_plane = s_tok * kv_dim;
  const int h_lq = h_lat * cfg_.latent_stride;
  const int w_lq = w_lat * cfg_.latent_stride;

  Bump m{};
  (void)m.alloc<float2>(rope_elems);
  (void)m.alloc<float2>(rope_elems);
  (void)m.alloc<__nv_bfloat16>(s_tok * static_cast<std::size_t>(cfg_.latent_channels));
  (void)m.alloc<std::uint8_t>(std::size_t(h_in) * w_in * 3);
  (void)m.alloc<__nv_bfloat16>(std::size_t(h_lq) * w_lq * 3);
  (void)m.alloc<std::uint8_t>(std::size_t(out_h) * out_w * 3);
  (void)m.alloc<std::uint8_t>(std::size_t(out_h) * out_w * 3);
  if (need_f32_out) (void)m.alloc<float>(std::size_t(out_h) * out_w * 3);
  for (int s = 0; s < 2; ++s) {
    for (int l = 0; l < cfg_.depth; ++l) {
      (void)m.alloc<__nv_bfloat16>(kv_plane);
      (void)m.alloc<__nv_bfloat16>(kv_plane);
      (void)m.alloc<__nv_bfloat16>(kv_plane);
      (void)m.alloc<__nv_bfloat16>(kv_plane);
    }
  }
  state_arena_.resize(m.bytes());

  Bump b = Bump::over(state_arena_.at(0), state_arena_.capacity());
  auto* f_curr = b.alloc<float2>(rope_elems);
  auto* f_past = b.alloc<float2>(rope_elems);
  z0_kf_dev_ = b.alloc<__nv_bfloat16>(s_tok * static_cast<std::size_t>(cfg_.latent_channels));
  u8_in_dev_ = b.alloc<std::uint8_t>(std::size_t(h_in) * w_in * 3);
  lr_padded_dev_ = b.alloc<__nv_bfloat16>(std::size_t(h_lq) * w_lq * 3);
  u8_out_dev_[0] = b.alloc<std::uint8_t>(std::size_t(out_h) * out_w * 3);
  u8_out_dev_[1] = b.alloc<std::uint8_t>(std::size_t(out_h) * out_w * 3);
  f32_out_dev_ = need_f32_out ? b.alloc<float>(std::size_t(out_h) * out_w * 3) : nullptr;
  for (int s = 0; s < 2; ++s) {
    cond_slots_[s].k.resize(static_cast<std::size_t>(cfg_.depth));
    cond_slots_[s].v.resize(static_cast<std::size_t>(cfg_.depth));
    hist_slots_[s].k.resize(static_cast<std::size_t>(cfg_.depth));
    hist_slots_[s].v.resize(static_cast<std::size_t>(cfg_.depth));
    for (int l = 0; l < cfg_.depth; ++l) {
      cond_slots_[s].k[static_cast<std::size_t>(l)] = b.alloc<__nv_bfloat16>(kv_plane);
      cond_slots_[s].v[static_cast<std::size_t>(l)] = b.alloc<__nv_bfloat16>(kv_plane);
      hist_slots_[s].k[static_cast<std::size_t>(l)] = b.alloc<__nv_bfloat16>(kv_plane);
      hist_slots_[s].v[static_cast<std::size_t>(l)] = b.alloc<__nv_bfloat16>(kv_plane);
    }
  }

  const std::vector<float2> host_curr = build_flash_rope_3d(0, h_lat, w_lat);
  const std::vector<float2> host_past = build_flash_rope_3d(-1, h_lat, w_lat);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(f_curr, host_curr.data(), rope_elems * sizeof(float2), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(f_past, host_past.data(), rope_elems * sizeof(float2), cudaMemcpyHostToDevice, stream));
  }
  freqs_curr_dev_ = f_curr;
  freqs_past_dev_ = f_past;

  const int rows = h_lat * w_lat;
  nn::Ctx ms = nn::Ctx::measure();
  {
    auto x = ms.alloc<__nv_bfloat16>(rows, cfg_.dim);
    {
      auto enc_sc = ms.scope();
      (void)ms.alloc<__nv_bfloat16>((h_lq / 2) * (w_lq / 2), 64);
      (void)ms.alloc<__nv_bfloat16>((h_lq / 4) * (w_lq / 4), 128);
      auto c4 = ms.alloc<__nv_bfloat16>(rows, 128);
      w_.lr_conv6.forward(ms, c4, x);
    }
    {
      auto c_sc = ms.scope();
      w_.cond_proj.forward(ms, nn::Tensor<const __nv_bfloat16>{z0_kf_dev_, rows, cfg_.latent_channels}, x);
    }
    run_cond_block(ms, 0, x, 0, h_lat, w_lat);
    run_video_block(ms, 0, x, 0, 1, 0, 1, true, h_lat, w_lat);
    {
      auto hd_sc = ms.scope();
      auto h = ms.alloc<__nv_bfloat16>(rows, cfg_.spatial_head_dim);
      auto r = ms.alloc<__nv_bfloat16>(rows, k_flash_residual_channels);
      w_.spatial_head.forward(ms, x, h);
      w_.residual_proj.forward(ms, h, r);
    }
  }
  scratch_.resize(ms.total_bytes());

  state_h_lat_ = h_lat;
  state_w_lat_ = w_lat;
  state_h_in_ = h_in;
  state_w_in_ = w_in;
  state_out_h_ = out_h;
  state_out_w_ = out_w;
  state_f32_out_ = need_f32_out;
}

void RelayFlashVae::run_cond_block(nn::Ctx& ctx, int blk_idx, nn::Tensor<__nv_bfloat16> x, int cond_slot, int h_lat,
                                   int w_lat) {
  auto sc = ctx.scope();
  const FlashBlockWeights& blk = w_.blocks[static_cast<std::size_t>(blk_idx)];
  const int rows = x.rows;
  const int d = cfg_.dim;
  const int kv_dim = cfg_.kv_groups * cfg_.head_dim;

  {
    auto att_sc = ctx.scope();
    auto u = ctx.alloc<__nv_bfloat16>(rows, d);
    nn::RmsNorm<__nv_bfloat16>{blk.attn_norm, cfg_.eps}.forward(ctx, x, u);

    auto qkv = ctx.alloc<__nv_bfloat16>(rows, d + 2 * kv_dim);
    blk.cond_qkv.forward(ctx, u, qkv);
    auto q = ctx.alloc<__nv_bfloat16>(rows, d);

    __nv_bfloat16* k_dst = cond_slots_[cond_slot].k[static_cast<std::size_t>(blk_idx)];
    __nv_bfloat16* v_dst = cond_slots_[cond_slot].v[static_cast<std::size_t>(blk_idx)];
    if (!ctx.is_measuring()) {
      ops::qkv_rope_norm_hd64(qkv.data, blk.key_norm, blk.value_norm, freqs_curr_dev_, q.data, nullptr, k_dst, v_dst,
                              rows, cfg_.num_heads, cfg_.kv_groups, cfg_.eps, ctx.stream);
    }

    auto y = ctx.alloc<__nv_bfloat16>(rows, d);
    if (!ctx.is_measuring()) {
      attn::window2d::Args wa{};
      wa.q = q.data;
      wa.out = y.data;
      wa.t_q = 1;
      wa.height = h_lat;
      wa.width = w_lat;
      wa.q_heads = cfg_.num_heads;
      wa.kv_heads = cfg_.kv_groups;
      wa.head_dim = cfg_.head_dim;
      wa.clamp = false;
      wa.num_planes = 1;
      wa.planes[0] = {k_dst, v_dst, cfg_.cond_win_h, cfg_.cond_win_w};
      attn::window2d::attend(wa, ctx.stream);
      linear::bf16::multiply_add({y.data, nullptr, rows, d}, blk.output.w, x.data, ctx.stream);
    }
  }

  const nn::Mlp mlp{blk.gate_up, blk.down, nn::Activation::swiglu, 8192, 0, false};
  mlp.add_to(ctx, nn::RmsNorm<__nv_bfloat16>{blk.ffn_norm, cfg_.eps}, x);
}

void RelayFlashVae::run_video_block(nn::Ctx& ctx, int blk_idx, nn::Tensor<__nv_bfloat16> x, int cond_start_slot,
                                    int cond_end_slot, int hist_in_slot, int hist_out_slot, bool has_past, int h_lat,
                                    int w_lat) {
  auto sc = ctx.scope();
  const FlashBlockWeights& blk = w_.blocks[static_cast<std::size_t>(blk_idx)];
  const int rows = x.rows;
  const int d = cfg_.dim;
  const int kv_dim = cfg_.kv_groups * cfg_.head_dim;
  const auto li = static_cast<std::size_t>(blk_idx);

  {
    auto att_sc = ctx.scope();
    auto u = ctx.alloc<__nv_bfloat16>(rows, d);
    nn::RmsNorm<__nv_bfloat16>{blk.attn_norm, cfg_.eps}.forward(ctx, x, u);

    auto qkv = ctx.alloc<__nv_bfloat16>(rows, d + 2 * kv_dim);
    blk.qkv.forward(ctx, u, qkv);
    auto q = ctx.alloc<__nv_bfloat16>(rows, d);
    auto k_curr_rot = ctx.alloc<__nv_bfloat16>(rows, kv_dim);
    nn::Tensor<__nv_bfloat16> k_past_rot{};
    if (has_past) k_past_rot = ctx.alloc<__nv_bfloat16>(rows, kv_dim);

    __nv_bfloat16* k_raw_dst = hist_slots_[hist_out_slot].k[li];
    __nv_bfloat16* v_dst = hist_slots_[hist_out_slot].v[li];
    if (!ctx.is_measuring()) {
      ops::qkv_rope_norm_hd64(qkv.data, blk.key_norm, blk.value_norm, freqs_curr_dev_, q.data, k_raw_dst,
                              k_curr_rot.data, v_dst, rows, cfg_.num_heads, cfg_.kv_groups, cfg_.eps, ctx.stream);
      if (has_past) {
        ops::apply_rope_hd64(hist_slots_[hist_in_slot].k[li], freqs_past_dev_, k_past_rot.data, rows, cfg_.kv_groups,
                             ctx.stream);
      }
    }

    auto y = ctx.alloc<__nv_bfloat16>(rows, d);
    if (!ctx.is_measuring()) {
      attn::window2d::Args wa{};
      wa.q = q.data;
      wa.out = y.data;
      wa.t_q = 1;
      wa.height = h_lat;
      wa.width = w_lat;
      wa.q_heads = cfg_.num_heads;
      wa.kv_heads = cfg_.kv_groups;
      wa.head_dim = cfg_.head_dim;
      wa.clamp = false;
      int np = 0;
      wa.planes[np++] = {cond_slots_[cond_start_slot].k[li], cond_slots_[cond_start_slot].v[li], cfg_.cond_win_h,
                         cfg_.cond_win_w};
      wa.planes[np++] = {cond_slots_[cond_end_slot].k[li], cond_slots_[cond_end_slot].v[li], cfg_.cond_win_h,
                         cfg_.cond_win_w};
      if (has_past) {
        wa.planes[np++] = {k_past_rot.data, hist_slots_[hist_in_slot].v[li], cfg_.vid_win_h, cfg_.vid_win_w};
      }
      wa.planes[np++] = {k_curr_rot.data, v_dst, cfg_.vid_win_h, cfg_.vid_win_w};
      wa.num_planes = np;
      attn::window2d::attend(wa, ctx.stream);
      linear::bf16::multiply_add({y.data, nullptr, rows, d}, blk.output.w, x.data, ctx.stream);
    }
  }

  const nn::Mlp mlp{blk.gate_up, blk.down, nn::Activation::swiglu, 8192, 0, false};
  mlp.add_to(ctx, nn::RmsNorm<__nv_bfloat16>{blk.ffn_norm, cfg_.eps}, x);
}

void RelayFlashVae::run_prepare_condition(const __nv_bfloat16* z0_hwc_dev, int cond_slot, int h_lat, int w_lat,
                                          cudaStream_t stream) {
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  const int rows = h_lat * w_lat;
  auto x = ctx.alloc<__nv_bfloat16>(rows, cfg_.dim);
  w_.cond_proj.forward(ctx, nn::Tensor<const __nv_bfloat16>{z0_hwc_dev, rows, cfg_.latent_channels}, x);
  ops::rms_norm_add_embed(x.data, w_.cond_norm, w_.cond_type_embed, x.data, rows, cfg_.dim, cfg_.eps, stream);
  for (int i = 0; i < cfg_.depth; ++i) {
    run_cond_block(ctx, i, x, cond_slot, h_lat, w_lat);
  }
}

void RelayFlashVae::run_decode_frame(const __nv_bfloat16* lr_padded_dev, int cond_start_slot, int cond_end_slot,
                                     int hist_in_slot, bool has_past, bool emit_output, std::uint8_t* out_u8_dev,
                                     float* out_f32_dev, int h_lat, int w_lat, int out_h, int out_w, float detail,
                                     cudaStream_t stream) {
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  const int rows = h_lat * w_lat;
  const int h_lq = h_lat * cfg_.latent_stride;
  const int w_lq = w_lat * cfg_.latent_stride;
  const int hist_out_slot = hist_in_slot ^ 1;

  auto x = ctx.alloc<__nv_bfloat16>(rows, cfg_.dim);
  {
    auto enc_sc = ctx.scope();
    const int stride4 = cfg_.latent_stride / 4;
    const int h1 = h_lq / 2, w1 = w_lq / 2;
    const int h2 = h1 / 2, w2 = w1 / 2;
    auto c0 = ctx.alloc<__nv_bfloat16>(h1 * w1, 64);
    auto c2 = ctx.alloc<__nv_bfloat16>(h2 * w2, 128);
    auto c4 = ctx.alloc<__nv_bfloat16>(rows, 128);

    ops::conv2d_3ch_s2_silu(lr_padded_dev, w_.lr_conv0_w, w_.lr_conv0_b, c0.data, h_lq, w_lq, 64, stream);

    conv::Conv3dParams p2{};
    p2.x = c0.data;
    p2.weight = w_.lr_conv2_w;
    p2.bias = w_.lr_conv2_b;
    p2.out = c2.data;
    p2.frames = 1;
    p2.frames_in = 1;
    p2.h_in = h1;
    p2.w_in = w1;
    p2.h_out = h2;
    p2.w_out = w2;
    p2.c_in = 64;
    p2.c_out = 128;
    p2.kt = 1;
    p2.stride = 2;
    p2.pad_top = 1;
    p2.pad_left = 1;
    p2.pad_t = 0;
    conv::conv3d_bf16(p2, stream);
    norm::silu(c2.data, std::size_t(h2) * w2 * 128, stream);

    conv::Conv3dParams p4{};
    p4.x = c2.data;
    p4.weight = w_.lr_conv4_w;
    p4.bias = w_.lr_conv4_b;
    p4.out = c4.data;
    p4.frames = 1;
    p4.frames_in = 1;
    p4.h_in = h2;
    p4.w_in = w2;
    p4.h_out = h_lat;
    p4.w_out = w_lat;
    p4.c_in = 128;
    p4.c_out = 128;
    p4.kt = 1;
    p4.stride = stride4;
    p4.pad_top = 1;
    p4.pad_left = 1;
    p4.pad_t = 0;
    conv::conv3d_bf16(p4, stream);
    norm::silu(c4.data, std::size_t(rows) * 128, stream);

    w_.lr_conv6.forward(ctx, c4, x);
    ops::rms_norm_add_embed(x.data, w_.lr_norm, w_.video_type_embed, x.data, rows, cfg_.dim, cfg_.eps, stream);
  }

  for (int i = 0; i < cfg_.depth; ++i) {
    run_video_block(ctx, i, x, cond_start_slot, cond_end_slot, hist_in_slot, hist_out_slot, has_past, h_lat, w_lat);
  }

  if (emit_output) {
    auto hd_sc = ctx.scope();
    auto h = ctx.alloc<__nv_bfloat16>(rows, cfg_.spatial_head_dim);
    auto r = ctx.alloc<__nv_bfloat16>(rows, k_flash_residual_channels);
    w_.spatial_head.forward(ctx, x, h);
    norm::silu(h.data, std::size_t(rows) * cfg_.spatial_head_dim, stream);
    w_.residual_proj.forward(ctx, h, r);
    if (out_u8_dev != nullptr) {
      ops::fused_residual_bicubic_u8(r.data, lr_padded_dev, out_u8_dev, h_lat, w_lat, out_h, out_w, detail,
                                     cfg_.upscale_factor, stream);
    }
    if (out_f32_dev != nullptr) {
      ops::fused_residual_bicubic_f32(r.data, lr_padded_dev, out_f32_dev, h_lat, w_lat, out_h, out_w, detail,
                                      cfg_.upscale_factor, stream);
    }
  }
}

void RelayFlashVae::decode(const __nv_bfloat16* z0_fhwc_host, ReadFrameFn read_frame, void* read_ctx, int frames,
                           int h_in, int w_in, const std::vector<int>& keyframes, float detail,
                           plan::CudaGraph graph_mode, WriteFrameFn write_frame, void* write_ctx, cudaStream_t stream,
                           void (*on_frame)(void* ctx, int frame, int total), void* on_frame_ctx,
                           float* out_f32_chw_host) {
  TELA_CHECK(loaded_, "relayvsr flash_vae: weights not loaded");
  const bool want_u8 = (write_frame != nullptr);
  const bool need_f32 = (out_f32_chw_host != nullptr);
  TELA_CHECK(z0_fhwc_host && read_frame && (want_u8 || need_f32) && frames > 0 && h_in > 0 && w_in > 0 &&
                 !keyframes.empty(),
             "relayvsr flash_vae::decode: invalid args");
  gpu::DeviceGuard dg(device_);

  const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, cfg_.latent_stride);
  const int h_lq = h_lat * cfg_.latent_stride;
  const int w_lq = w_lat * cfg_.latent_stride;
  const int out_h = h_in * cfg_.upscale_factor;
  const int out_w = w_in * cfg_.upscale_factor;
  ensure_state(h_lat, w_lat, h_in, w_in, out_h, out_w, need_f32, stream);

  const std::size_t kf_elems = std::size_t(h_lat) * w_lat * cfg_.latent_channels;
  const std::size_t in_frame_bytes = os::checked_rgb_bytes(1, h_in, w_in);
  const std::size_t out_frame_bytes = os::checked_rgb_bytes(1, out_h, out_w);

  auto upload_and_prep_cond = [&](int kf_idx, int slot) {
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(z0_kf_dev_, z0_fhwc_host + std::size_t(kf_idx) * kf_elems,
                                 kf_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    run_prepare_condition(z0_kf_dev_, slot, h_lat, w_lat, stream);
  };

  int start_slot = 0;
  upload_and_prep_cond(0, start_slot);

  const int num_kf = int(keyframes.size());
  const int num_windows = (num_kf > 1) ? (num_kf - 1) : 1;
  const bool want_graph = (stream != nullptr) && (graph_mode != plan::CudaGraph::off) && !need_f32 && (frames > 1);
  const std::uint32_t detail_bits = std::bit_cast<std::uint32_t>(detail);

  bool async_u8 = (want_u8 && !need_f32 && frames > 1);
  const std::size_t in_stride = round_up(in_frame_bytes, std::size_t(256));
  const std::size_t out_stride = round_up(out_frame_bytes, std::size_t(256));
  const std::size_t stage_bytes = async_u8 ? (2 * (in_stride + out_stride)) : 0u;
  std::unique_ptr<Pinned> host_stage;
  gpu::Stream copy_stream;
  gpu::Event in_consumed[2];
  gpu::Event out_ready[2];
  gpu::Event d2h_done[2];
  bool in_busy[2] = {false, false};
  bool d2h_busy[2] = {false, false};
  std::uint8_t* in_pin[2] = {nullptr, nullptr};
  std::uint8_t* out_pin[2] = {nullptr, nullptr};
  if (async_u8) {
    host_stage = try_pin(stage_bytes, os::host_pin_headroom_bytes());
    if (host_stage && host_stage->data()) {
      auto* base = reinterpret_cast<std::uint8_t*>(host_stage->data());
      in_pin[0] = base;
      in_pin[1] = base + in_stride;
      out_pin[0] = base + 2 * in_stride;
      out_pin[1] = base + 2 * in_stride + out_stride;
      copy_stream = gpu::Stream::create(cudaStreamNonBlocking);
      for (int s = 0; s < 2; ++s) {
        in_consumed[s] = gpu::Event::create(cudaEventDisableTiming);
        out_ready[s] = gpu::Event::create(cudaEventDisableTiming);
        d2h_done[s] = gpu::Event::create(cudaEventDisableTiming);
      }
    } else {
      async_u8 = false;
    }
  }
  struct AsyncDrainGuard {
    int dev = 0;
    gpu::Stream* cs = nullptr;
    cudaStream_t compute = nullptr;
    ~AsyncDrainGuard() noexcept {
      gpu::NothrowDeviceGuard ndg(dev);
      if (cs && *cs) gpu::drain_teardown(*cs);
      if (compute) gpu::drain_teardown(compute);
    }
  } async_guard{device_, &copy_stream, stream};

  std::vector<std::uint8_t> boundary_lr(num_windows > 1 ? in_frame_bytes : 0u);
  std::vector<std::uint8_t> sync_in_lr(async_u8 ? 0u : in_frame_bytes);
  std::vector<std::uint8_t> sync_out_u8((!async_u8 && want_u8) ? out_frame_bytes : 0u);

  int pulled_frames = 0;
  int done_frames = 0;
  int out_buf_idx = 0;
  int in_buf_idx = 0;

  auto pull_lr_into = [&](std::uint8_t* dst, int win, int f, int first, int last) {
    if (win > 0 && f == first) {
      std::memcpy(dst, boundary_lr.data(), in_frame_bytes);
      return;
    }
    if (!read_frame(read_ctx, dst)) {
      throw std::runtime_error("relayvsr flash_vae::decode: input source ended early at frame " +
                               std::to_string(pulled_frames) + " of " + std::to_string(frames));
    }
    ++pulled_frames;
    if (num_windows > 1 && win + 1 < num_windows && f == last) {
      std::memcpy(boundary_lr.data(), dst, in_frame_bytes);
    }
  };

  auto retire_d2h_slot = [&](int slot) {
    if (!d2h_busy[slot]) return;
    gpu::sync_download(d2h_done[slot]);
    d2h_busy[slot] = false;
    write_frame(write_ctx, out_pin[slot]);
    ++done_frames;
    if (on_frame) on_frame(on_frame_ctx, done_frames, frames);
  };

  for (int win = 0; win < num_windows; ++win) {
    throw_if_cancelled(cancel_flag_);
    const int first = keyframes[static_cast<std::size_t>(win)];
    const int last = (num_kf > 1) ? keyframes[static_cast<std::size_t>(win + 1)] : keyframes[0];
    int end_slot = start_slot;
    if (num_kf > 1) {
      end_slot = start_slot ^ 1;
      upload_and_prep_cond(win + 1, end_slot);
    }

    int hist_in_slot = 0;
    bool has_past = false;

    for (int f = first; f <= last; ++f) {
      throw_if_cancelled(cancel_flag_);
      const bool emit = (win == 0) || (f > first);
      if (async_u8) {
        const int islot = in_buf_idx;
        if (in_busy[islot]) {
          gpu::sync_stage(in_consumed[islot]);
          in_busy[islot] = false;
        }
        pull_lr_into(in_pin[islot], win, f, first, last);
        CUDA_CHECK(cudaMemcpyAsync(u8_in_dev_, in_pin[islot], in_frame_bytes, cudaMemcpyHostToDevice, stream));
        ops::u8_to_lr_padded(u8_in_dev_, lr_padded_dev_, 1, h_in, w_in, h_lq, w_lq, stream);
        in_consumed[islot].record(stream);
        in_busy[islot] = true;
        in_buf_idx ^= 1;
      } else {
        pull_lr_into(sync_in_lr.data(), win, f, first, last);
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(u8_in_dev_, sync_in_lr.data(), in_frame_bytes, cudaMemcpyHostToDevice, stream));
        }
        ops::u8_to_lr_padded(u8_in_dev_, lr_padded_dev_, 1, h_in, w_in, h_lq, w_lq, stream);
      }

      if (async_u8 && emit && d2h_busy[out_buf_idx]) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, d2h_done[out_buf_idx], 0));
      }
      std::uint8_t* dst_u8_dev = (emit && want_u8) ? u8_out_dev_[out_buf_idx] : nullptr;
      float* dst_f32_dev = (emit && need_f32) ? f32_out_dev_ : nullptr;

      auto exec_frame = [&] {
        run_decode_frame(lr_padded_dev_, start_slot, end_slot, hist_in_slot, has_past, emit, dst_u8_dev, dst_f32_dev,
                         h_lat, w_lat, out_h, out_w, detail, stream);
      };

      if (want_graph) {
        const FlashWarmKey wkey{device_, h_lat, w_lat, out_h, out_w, has_past, emit};
        if (!graph_cache_.is_warmed(wkey)) {
          exec_frame();
          graph_cache_.mark_warmed(wkey);
        } else {
          const FlashGraphKey gkey{
              wkey,
              reinterpret_cast<std::uintptr_t>(weights_arena_.at(0)),
              reinterpret_cast<std::uintptr_t>(lr_padded_dev_),
              reinterpret_cast<std::uintptr_t>(dst_u8_dev),
              reinterpret_cast<std::uintptr_t>(scratch_.at(0)),
              scratch_.capacity(),
              start_slot,
              end_slot,
              hist_in_slot,
              detail_bits,
              stream,
          };
          const model::GraphCaptureResult cap = model::capture_or_replay(graph_cache_, gkey, stream, exec_frame, false);
          if (cap.status == model::GraphReplay::fallback) {
            const std::string reason = std::string("OFF(") + (cap.error ? cap.error : "capture_failed") + ")";
            perf::state().note("flash_vae_graph", reason.c_str());
            exec_frame();
          }
        }
      } else {
        exec_frame();
      }

      if (emit) {
        if (async_u8) {
          const int prev_slot = out_buf_idx ^ 1;
          retire_d2h_slot(prev_slot);
          out_ready[out_buf_idx].record(stream);
          CUDA_CHECK(cudaStreamWaitEvent(copy_stream, out_ready[out_buf_idx], 0));
          CUDA_CHECK(cudaMemcpyAsync(out_pin[out_buf_idx], dst_u8_dev, out_frame_bytes, cudaMemcpyDeviceToHost,
                                     copy_stream));
          d2h_done[out_buf_idx].record(copy_stream);
          d2h_busy[out_buf_idx] = true;
          out_buf_idx ^= 1;
        } else {
          if (want_u8) {
            {
              gpu::StreamSyncGuard sg(stream);
              CUDA_CHECK(cudaMemcpyAsync(sync_out_u8.data(), dst_u8_dev, out_frame_bytes, cudaMemcpyDeviceToHost,
                                         stream));
            }
            write_frame(write_ctx, sync_out_u8.data());
            out_buf_idx ^= 1;
          }
          if (need_f32) {
            gpu::StreamSyncGuard sg(stream);
            CUDA_CHECK(cudaMemcpyAsync(out_f32_chw_host + std::size_t(f) * out_frame_bytes, dst_f32_dev,
                                       out_frame_bytes * sizeof(float), cudaMemcpyDeviceToHost, stream));
          }
          ++done_frames;
          if (on_frame) on_frame(on_frame_ctx, done_frames, frames);
        }
      }

      hist_in_slot ^= 1;
      has_past = true;
    }
    start_slot = end_slot;
  }
  if (async_u8) {
    retire_d2h_slot(out_buf_idx ^ 1);
    retire_d2h_slot(out_buf_idx);
  }
  TELA_CHECK(pulled_frames == frames, "relayvsr flash_vae::decode: input pull count mismatch");
}

void RelayFlashVae::decode(const __nv_bfloat16* z0_fhwc_host, const std::uint8_t* lr_rgb_u8_host, int frames, int h_in,
                           int w_in, const std::vector<int>& keyframes, float detail, plan::CudaGraph graph_mode,
                           std::uint8_t* out_rgb_u8_host, cudaStream_t stream,
                           void (*on_frame)(void* ctx, int frame, int total), void* on_frame_ctx,
                           float* out_f32_chw_host) {
  TELA_CHECK(lr_rgb_u8_host != nullptr && h_in > 0 && w_in > 0 && frames > 0,
             "relayvsr flash_vae::decode: invalid args");
  struct PtrRead {
    const std::uint8_t* base;
    std::size_t frame_bytes;
    int cursor;
    int total;
  } rctx{lr_rgb_u8_host, os::checked_rgb_bytes(1, h_in, w_in), 0, frames};
  struct PtrWrite {
    std::uint8_t* base;
    std::size_t frame_bytes;
    int cursor;
  } wctx{out_rgb_u8_host,
         out_rgb_u8_host ? os::checked_rgb_bytes(1, h_in * cfg_.upscale_factor, w_in * cfg_.upscale_factor) : 0u, 0};
  auto read_cb = [](void* raw, std::uint8_t* dst) -> bool {
    auto* r = static_cast<PtrRead*>(raw);
    if (r->cursor >= r->total) return false;
    std::memcpy(dst, r->base + std::size_t(r->cursor++) * r->frame_bytes, r->frame_bytes);
    return true;
  };
  auto write_cb = [](void* raw, const std::uint8_t* src) {
    auto* w = static_cast<PtrWrite*>(raw);
    std::memcpy(w->base + std::size_t(w->cursor++) * w->frame_bytes, src, w->frame_bytes);
  };
  decode(z0_fhwc_host, +read_cb, &rctx, frames, h_in, w_in, keyframes, detail, graph_mode,
         out_rgb_u8_host ? +write_cb : nullptr, &wctx, stream, on_frame, on_frame_ctx, out_f32_chw_host);
}

}
