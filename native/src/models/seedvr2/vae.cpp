#include "models/seedvr2/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/common/tile.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/window.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

constexpr int k_enc_ch[4] = {128, 256, 512, 512};
constexpr int k_dec_ch[4] = {512, 512, 256, 128};
constexpr int k_enc_cache_slots = 32;
constexpr int k_dec_cache_slots = 48;

template <class Fn>
void parallel_for_int(int count, Fn&& fn) {
  if (count <= 0) return;
  const int n_threads = std::min(count, std::min(8, std::max(1, int(std::thread::hardware_concurrency()))));
  if (n_threads <= 1) {
    fn(0, count);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_threads));
  const int chunk = (count + n_threads - 1) / n_threads;
  for (int t = 0; t < n_threads; ++t) {
    const int begin = t * chunk;
    const int end = std::min(count, begin + chunk);
    if (begin < end) workers.emplace_back(fn, begin, end);
  }
  for (std::thread& w : workers) w.join();
}

enum class MemState : std::uint8_t { disabled, initializing, active };

struct CacheSlot {
  __nv_bfloat16* dev = nullptr;
  std::size_t elems = 0;
};

struct CausalCache {
  std::vector<CacheSlot> slots;
  int cursor = 0;
  Bump bump{};
  bool measuring = false;
  bool save = true;

  void reset(int num_slots) {
    slots.assign(static_cast<std::size_t>(num_slots), {});
    cursor = 0;
    bump = {};
    measuring = false;
    save = true;
  }
  void begin_slice() noexcept { cursor = 0; }
  CacheSlot& next() { return slots[static_cast<std::size_t>(cursor++)]; }
  void ensure_arena(Arena& arena) {
    if (bump.bytes() == 0) return;
    if (arena.capacity() < bump.bytes()) arena.resize(bump.bytes());
    Bump cb = Bump::over(arena.at(0), arena.capacity());
    for (CacheSlot& s : slots) {
      if (s.elems > 0) s.dev = cb.alloc<__nv_bfloat16>(s.elems);
    }
  }
};

void update_gpu_cache_slot(__nv_bfloat16* dst, const __nv_bfloat16* x, int frames_in, int cache_sz,
                           std::size_t frame_elems, bool has_prev, cudaStream_t stream) {
  const std::size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
  const int from_x = std::min(frames_in, cache_sz);
  const int keep_prev = cache_sz - from_x;
  if (keep_prev > 0) {
    if (has_prev) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dst + std::size_t(cache_sz - keep_prev) * frame_elems,
                                 std::size_t(keep_prev) * frame_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
      for (int k = 0; k < keep_prev; ++k) {
        CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(k) * frame_elems, x, frame_bytes, cudaMemcpyDeviceToDevice,
                                   stream));
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(keep_prev) * frame_elems,
                             x + std::size_t(frames_in - from_x) * frame_elems, std::size_t(from_x) * frame_bytes,
                             cudaMemcpyDeviceToDevice, stream));
}

int run_causal_conv(nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int frames_in, int h_in, int w_in,
                    int stride_t, int stride_s, int pad_s, __nv_bfloat16* out, const __nv_bfloat16* residual,
                    MemState state, CausalCache& cache) {
  auto sc = c.scope();
  const int cache_sz = w.kt - stride_t;
  const bool use_cache = (cache_sz > 0 && state != MemState::disabled);
  const std::size_t frame_elems = std::size_t(h_in) * w_in * w.c_in;
  CacheSlot* slot = (use_cache && (cache.measuring || !c.is_measuring())) ? &cache.next() : nullptr;
  if (cache.measuring && slot != nullptr) {
    slot->elems = std::size_t(cache_sz) * frame_elems;
    (void)cache.bump.alloc<__nv_bfloat16>(slot->elems);
  }
  const bool has_prev = (state == MemState::active && cache_sz > 0);
  const int pad_t = (w.kt == 1) ? 0 : (has_prev ? cache_sz : 2);
  const int frames_out = (w.kt == 1) ? frames_in : ((frames_in + pad_t - w.kt) / stride_t + 1);
  const int h_out = (stride_s == 1) ? h_in : (h_in / stride_s);
  const int w_out = (stride_s == 1) ? w_in : (w_in / stride_s);

  const bool t1_collapse =
      (frames_in == 1 && state == MemState::disabled && w.kt == 3 && stride_t == 1 && !w.im2col_layout);
  nn::Tensor<__nv_bfloat16> w_t1{};
  if (t1_collapse) w_t1 = c.alloc<__nv_bfloat16>(w.c_out * 9, w.c_in);

  if (w.im2col_layout) {
    const int rows_out = frames_out * h_out * w_out;
    const int k_cols = w.kt * 9 * w.c_in;
    auto col = c.alloc<__nv_bfloat16>(rows_out, k_cols);
    if (!c.is_measuring()) {
      conv::im2col_3d(x, has_prev ? slot->dev : nullptr, col.data, frames_out, frames_in, has_prev ? cache_sz : 0, h_in,
                      w_in, w.c_in, w.kt, stride_t, pad_t, !has_prev && w.kt == 3, stride_s, pad_s, pad_s, h_out, w_out,
                      c.stream);
    }
    vae::run_linear_1x1(c, w.w, w.b_bf16, col.data, rows_out, w.c_out, k_cols, out, residual);
    if (c.is_measuring()) return frames_out;
  } else {
    if (c.is_measuring()) return frames_out;
    const __nv_bfloat16* w_ptr = w.w;
    int eff_kt = w.kt;
    int eff_pad_t = pad_t;
    bool eff_rep = (!has_prev && w.kt == 3);
    if (t1_collapse) {
      vae_ops::collapse_temporal_weights_t1(w.w, w_t1.data, std::size_t(w.c_out) * 9 * w.c_in, c.stream);
      w_ptr = w_t1.data;
      eff_kt = 1;
      eff_pad_t = 0;
      eff_rep = false;
    }
    conv::Conv3dParams cp{};
    cp.x = x;
    cp.cache = has_prev ? slot->dev : nullptr;
    cp.weight = w_ptr;
    cp.bias = w.b;
    cp.residual = residual;
    cp.out = out;
    cp.frames = frames_out;
    cp.c_len = has_prev ? cache_sz : 0;
    cp.h_in = h_in;
    cp.w_in = w_in;
    cp.h_out = h_out;
    cp.w_out = w_out;
    cp.c_in = w.c_in;
    cp.c_out = w.c_out;
    cp.kt = eff_kt;
    cp.stride = stride_s;
    cp.pad_top = pad_s;
    cp.pad_left = pad_s;
    cp.stride_t = stride_t;
    cp.frames_in = frames_in;
    cp.replicate_first_frame = eff_rep;
    cp.pad_t = eff_pad_t;
    conv::conv3d_bf16(cp, c.stream);
  }

  if (use_cache && cache.save && slot != nullptr && slot->dev != nullptr) {
    update_gpu_cache_slot(slot->dev, x, frames_in, cache_sz, frame_elems, has_prev, c.stream);
  }
  return frames_out;
}

void run_resnet(nn::Ctx& c, const VaeResnetW& r, __nv_bfloat16* x, __nv_bfloat16* out, int f, int h, int w_dim,
                MemState st, std::size_t act_elems, CausalCache& cache) {
  auto sc = c.scope();
  const std::size_t out_elems = round_up(std::size_t(f) * h * w_dim * r.norm2.channels, std::size_t(128));
  const bool reuse_h2 = (act_elems > 0) && (out_elems * 2 <= act_elems);
  __nv_bfloat16* h2_ptr =
      reuse_h2 ? (out + out_elems) : c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels).data;
  const int hw = h * w_dim;
  if (r.has_shortcut) {
    vae::run_linear_1x1(c, r.shortcut.w, r.shortcut.b_bf16, x, f * hw, r.shortcut.c_out, r.shortcut.c_in, out);
    vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, x, f, hw, r.norm1.channels, k_vae_groups, k_vae_norm_eps,
                        true);
    run_causal_conv(c, r.conv1, x, f, h, w_dim, 1, 1, 1, h2_ptr, nullptr, st, cache);
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2_ptr, h2_ptr, f, hw, r.norm2.channels, k_vae_groups,
                        k_vae_norm_eps, true);
    run_causal_conv(c, r.conv2, h2_ptr, f, h, w_dim, 1, 1, 1, out, out, st, cache);
  } else {
    const std::size_t x_elems = round_up(std::size_t(f) * h * w_dim * r.norm1.channels, std::size_t(128));
    const bool reuse_h1 = (act_elems > 0) && (x_elems * 2 <= act_elems);
    {
      auto sc1 = c.scope();
      __nv_bfloat16* h1_ptr =
          reuse_h1 ? (x + x_elems) : c.alloc<__nv_bfloat16>(f * hw, r.norm1.channels).data;
      vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, h1_ptr, f, hw, r.norm1.channels, k_vae_groups,
                          k_vae_norm_eps, true);
      run_causal_conv(c, r.conv1, h1_ptr, f, h, w_dim, 1, 1, 1, h2_ptr, nullptr, st, cache);
    }
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2_ptr, h2_ptr, f, hw, r.norm2.channels, k_vae_groups,
                        k_vae_norm_eps, true);
    run_causal_conv(c, r.conv2, h2_ptr, f, h, w_dim, 1, 1, 1, out, x, st, cache);
  }
}

}

void SeedVr2Vae::ensure_scratch(std::size_t bytes) {
  if (bytes > scratch_.capacity()) scratch_.resize(bytes);
}

std::vector<float> SeedVr2Vae::encode_tile(const std::uint8_t* rgb_u8, int src_h, int src_w, int y0, int x0, int t_in,
                                           int tile_h, int tile_w, int t_pad, int slice_latents, cudaStream_t stream) {
  const int t_lat_total = (t_pad - 1) / 4 + 1;
  const int h_lat = tile_h / 8;
  const int w_lat = tile_w / 8;
  std::vector<float> lat_out(std::size_t(k_latent_channels) * t_lat_total * h_lat * w_lat, 0.0f);

  const int split_pix = std::max(4, slice_latents * 4);
  struct SliceSpec {
    int f_start = 0;
    int f_count = 0;
    MemState state = MemState::disabled;
    int lat_start = 0;
    int lat_count = 0;
  };
  std::vector<SliceSpec> slices;
  if (t_pad == 1 || (t_pad - 1) <= split_pix) {
    slices.push_back({0, t_pad, MemState::disabled, 0, t_lat_total});
  } else {
    int pos = 1;
    int lat_pos = 0;
    while (pos < t_pad) {
      const int rem = t_pad - pos;
      const int take = (rem <= split_pix + 3) ? rem : split_pix;
      if (lat_pos == 0) {
        const int f_cnt = take + 1;
        const int l_cnt = (f_cnt - 1) / 4 + 1;
        slices.push_back({0, f_cnt, MemState::initializing, 0, l_cnt});
        lat_pos += l_cnt;
      } else {
        const int l_cnt = take / 4;
        slices.push_back({pos, take, MemState::active, lat_pos, l_cnt});
        lat_pos += l_cnt;
      }
      pos += take;
    }
  }

  CausalCache cache;
  cache.reset(k_enc_cache_slots);

  auto run_encode_slice = [&](nn::Ctx& c, const std::uint8_t* slice_u8, int f_in, int f_pad_slice, MemState st,
                              float* lat_slice_dev) {
    auto sc = c.scope();
    const std::size_t act_elems = std::size_t(f_pad_slice) * tile_h * tile_w * k_enc_ch[0];
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = f_pad_slice, cur_h = tile_h, cur_w = tile_w;
    {
      auto sc_in = c.scope();
      auto u8_dev = c.alloc<std::uint8_t>(f_in * tile_h * tile_w, 3);
      auto x_rgb = c.alloc<__nv_bfloat16>(f_pad_slice * tile_h * tile_w, 3);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(u8_dev.data, slice_u8, std::size_t(f_in) * tile_h * tile_w * 3,
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::rgb_u8_to_bf16_pad(u8_dev.data, x_rgb.data, f_in, tile_h, tile_w, f_pad_slice, tile_h, tile_w,
                                    c.stream);
      }
      run_causal_conv(c, enc_.conv_in, x_rgb.data, cur_f, cur_h, cur_w, 1, 1, 1, cur_ptr, nullptr, st, cache);
    }

    for (int bi = 0; bi < 4; ++bi) {
      const VaeDownBlockW& blk = enc_.down[bi];
      run_resnet(c, blk.resnets[0], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
      std::swap(cur_ptr, nxt_ptr);
      run_resnet(c, blk.resnets[1], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
      std::swap(cur_ptr, nxt_ptr);
      if (blk.has_downsample) {
        const int st_t = blk.temporal_down ? 2 : 1;
        const int pad_t = blk.temporal_down ? ((st == MemState::active) ? 1 : 2) : 0;
        const int next_f = blk.temporal_down ? ((cur_f + pad_t - 3) / 2 + 1) : cur_f;
        const int next_h = cur_h / 2;
        const int next_w = cur_w / 2;
        run_causal_conv(c, blk.downsample, cur_ptr, cur_f, cur_h, cur_w, st_t, 2, 0, nxt_ptr, nullptr, st, cache);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    run_resnet(c, enc_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_mid_attn(c,
                      {enc_.mid.attn.group_norm.weight, enc_.mid.attn.group_norm.bias, enc_.mid.attn.to_q.w,
                       enc_.mid.attn.to_q.b_bf16, enc_.mid.attn.to_k.w, enc_.mid.attn.to_k.b_bf16, enc_.mid.attn.to_v.w,
                       enc_.mid.attn.to_v.b_bf16, enc_.mid.attn.to_out.w, enc_.mid.attn.to_out.b_bf16,
                       enc_.mid.attn.group_norm.channels, k_vae_groups, k_vae_norm_eps},
                      cur_ptr, cur_f, cur_h * cur_w);
    run_resnet(c, enc_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_group_norm(c, enc_.norm_out.weight, enc_.norm_out.bias, cur_ptr, cur_ptr, cur_f, cur_h * cur_w,
                        enc_.norm_out.channels, k_vae_groups, k_vae_norm_eps, true);

    run_causal_conv(c, enc_.conv_out, cur_ptr, cur_f, cur_h, cur_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
    if (!c.is_measuring()) {
      vae_ops::split_latent_mean_scale(nxt_ptr, lat_slice_dev, cur_f, cur_h, cur_w, k_vae_scale, c.stream);
    }
  };

  std::size_t max_scratch = 0;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    nn::Ctx m = nn::Ctx::measure();
    cache.measuring = (si == 0 && sl.state != MemState::disabled);
    if (cache.measuring) cache.begin_slice();
    const int f_real = std::max(1, std::min(t_in - sl.f_start, sl.f_count));
    auto lat_dev = m.alloc<float>(k_latent_channels * sl.lat_count * h_lat, w_lat);
    run_encode_slice(m, nullptr, f_real, sl.f_count, sl.state, lat_dev.data);
    cache.measuring = false;
    max_scratch = std::max(max_scratch, m.total_bytes());
  }
  ensure_scratch(max_scratch);
  cache.ensure_arena(cache_arena_);

  std::vector<std::uint8_t> tile_u8;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    throw_if_cancelled(cancel_flag_);
    cache.begin_slice();
    cache.save = (si + 1 < slices.size());
    const int f_real = std::max(1, std::min(t_in - sl.f_start, sl.f_count));
    tile_u8.assign(std::size_t(f_real) * tile_h * tile_w * 3, 0);
    parallel_for_int(f_real, [&](int f0, int f1) {
      for (int fi = f0; fi < f1; ++fi) {
        const int src_f = std::min(sl.f_start + fi, t_in - 1);
        for (int y = 0; y < tile_h; ++y) {
          const int gy = y0 + y;
          if (gy >= src_h) break;
          const int copy_w = std::min(tile_w, src_w - x0);
          if (copy_w <= 0) continue;
          const std::uint8_t* src_row = rgb_u8 + ((std::size_t(src_f) * src_h + gy) * src_w + x0) * 3;
          std::uint8_t* dst_row = tile_u8.data() + ((std::size_t(fi) * tile_h + y) * tile_w) * 3;
          std::memcpy(dst_row, src_row, std::size_t(copy_w) * 3);
        }
      }
    });

    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto lat_dev = ctx.alloc<float>(k_latent_channels * sl.lat_count * h_lat, w_lat);
    run_encode_slice(ctx, tile_u8.data(), f_real, sl.f_count, sl.state, lat_dev.data);

    std::vector<float> slice_lat(std::size_t(k_latent_channels) * sl.lat_count * h_lat * w_lat);
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(slice_lat.data(), lat_dev.data, slice_lat.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
    }
    const std::size_t hw_l = std::size_t(h_lat) * w_lat;
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      const float* s = slice_lat.data() + std::size_t(ch) * sl.lat_count * hw_l;
      float* d = lat_out.data() + (std::size_t(ch) * t_lat_total + sl.lat_start) * hw_l;
      std::memcpy(d, s, std::size_t(sl.lat_count) * hw_l * sizeof(float));
    }
  }
  return lat_out;
}

std::vector<float> SeedVr2Vae::encode(const std::uint8_t* rgb_u8, int t_in, int h_in, int w_in, int tile_px,
                                      int tile_overlap_px, std::size_t vram_budget_bytes, cudaStream_t stream,
                                      bool* used_tiling) {
  TELA_CHECK(has_enc_, "seedvr2 vae: encoder weights not loaded");
  TELA_CHECK(rgb_u8 && t_in > 0 && h_in > 0 && w_in > 0, "seedvr2 vae::encode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const auto [h_pad, w_pad] = pad_spatial_dims(h_in, w_in, 16);
  const int t_pad = pad_temporal_frames(t_in);
  const int t_lat = (t_pad - 1) / 4 + 1;
  const int h_lat = h_pad / 8;
  const int w_lat = w_pad / 8;

  const std::size_t usable =
      vram::usable_bytes(device_, scratch_.capacity() + cache_arena_.capacity(), vram_budget_bytes);
  const std::size_t tile_budget = (usable * 88) / 100;
  auto exact_enc_bytes = [&](int th, int tw, int s_lat) noexcept -> std::size_t {
    const int fp = (t_pad == 1) ? 1 : std::min(t_pad, s_lat * 4 + 1);
    const std::size_t hw = std::size_t(th) * std::size_t(tw);
    const std::size_t cache_b = (t_pad > fp) ? (hw * 972u * 4u) : 0u;
    const std::size_t scratch_b = std::size_t(fp) * hw * 512u * 2u + (std::size_t(128) << 20);
    return scratch_b + cache_b;
  };

  int slice_lat = (usable < (std::size_t(4) << 30)) ? 1 : 2;
  std::vector<TileRange> tiles;
  int ov = std::max(0, (tile_overlap_px / 8) * 8);
  if (tile_px > 0) {
    const int ti = std::max(64, (tile_px / 16) * 16);
    ov = std::min(ov, ti - 16);
    if (h_pad > ti || w_pad > ti) tiles = build_tile_ranges(h_pad, w_pad, ti, ti, ov, ov);
    else tiles = {{0, h_pad, 0, w_pad}};
  } else {
    if (t_pad > 1 && exact_enc_bytes(h_pad, w_pad, 2) > tile_budget) slice_lat = 1;
    tiles = pick_auto_tile_grid(h_pad, w_pad, ov, 16, tile_budget,
                                [&](int th, int tw) { return exact_enc_bytes(th, tw, slice_lat); });
  }
  const bool do_tile = (tiles.size() > 1);
  if (used_tiling) *used_tiling = do_tile;
  if (!do_tile) {
    return encode_tile(rgb_u8, h_in, w_in, 0, 0, t_in, h_pad, w_pad, t_pad, slice_lat, stream);
  }

  perf::state().note("seedvr2_vae_tiled", "SeedVR2 VAE encoder running with spatial tiling");

  std::vector<float> accum(std::size_t(k_latent_channels) * t_lat * h_lat * w_lat, 0.0f);
  std::vector<float> weight_acc(std::size_t(h_lat) * w_lat, 0.0f);
  const int blend_ov = ov / 8;

  for (const TileRange& tr : tiles) {
    throw_if_cancelled(cancel_flag_);
    const int th = tr.y1 - tr.y0;
    const int tw = tr.x1 - tr.x0;
    const std::vector<float> t_lat_buf = encode_tile(rgb_u8, h_in, w_in, tr.y0, tr.x0, t_in, th, tw, t_pad, slice_lat,
                                                     stream);
    const int th_l = th / 8;
    const int tw_l = tw / 8;
    const int ys = tr.y0 / 8;
    const int xs = tr.x0 / 8;
    std::vector<float> wh, ww;
    accumulate_tile_weights(th_l, tw_l, ys, xs, tr.y0 > 0, tr.y1 < h_pad, tr.x0 > 0, tr.x1 < w_pad, w_lat, blend_ov, wh,
                            ww, weight_acc);
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      for (int f = 0; f < t_lat; ++f) {
        for (int y = 0; y < th_l; ++y) {
          const float wy = wh[static_cast<std::size_t>(y)];
          const float* s_row = t_lat_buf.data() + ((std::size_t(ch) * t_lat + f) * th_l + y) * tw_l;
          float* d_row = accum.data() + ((std::size_t(ch) * t_lat + f) * h_lat + (ys + y)) * w_lat + xs;
          for (int x = 0; x < tw_l; ++x) d_row[x] += s_row[x] * (wy * ww[static_cast<std::size_t>(x)]);
        }
      }
    }
  }
  for (int ch = 0; ch < k_latent_channels; ++ch) {
    for (int f = 0; f < t_lat; ++f) {
      for (int y = 0; y < h_lat; ++y) {
        const float* w_row = weight_acc.data() + std::size_t(y) * w_lat;
        float* d_row = accum.data() + ((std::size_t(ch) * t_lat + f) * h_lat + y) * w_lat;
        for (int x = 0; x < w_lat; ++x) d_row[x] /= std::max(w_row[x], 1e-6f);
      }
    }
  }
  return accum;
}

void SeedVr2Vae::decode_tile_slices(const float* lat_cthw, int full_h_lat, int full_w_lat, int ly0, int lx0, int t_lat,
                                    int th_lat, int tw_lat, int slice_latents, cudaStream_t stream,
                                    void (*on_slice)(void* ctx, int f_start, int f_count, const float* slice_host),
                                    void* on_slice_ctx) {
  const int t_pix_total = std::max(1, (t_lat - 1) * 4 + 1);
  const int th_pix = th_lat * 8;
  const int tw_pix = tw_lat * 8;

  struct SliceSpec {
    int l_start = 0;
    int l_count = 0;
    MemState state = MemState::disabled;
    int f_start = 0;
    int f_count = 0;
  };
  std::vector<SliceSpec> slices;
  const int split_l = std::max(1, slice_latents);
  if (t_lat == 1 || (t_lat - 1) <= split_l) {
    slices.push_back({0, t_lat, MemState::disabled, 0, t_pix_total});
  } else {
    int pos = 1;
    int f_pos = 0;
    while (pos < t_lat) {
      const int take = std::min(split_l, t_lat - pos);
      if (f_pos == 0) {
        const int l_cnt = take + 1;
        const int f_cnt = (l_cnt - 1) * 4 + 1;
        slices.push_back({0, l_cnt, MemState::initializing, 0, f_cnt});
        f_pos += f_cnt;
      } else {
        const int f_cnt = take * 4;
        slices.push_back({pos, take, MemState::active, f_pos, f_cnt});
        f_pos += f_cnt;
      }
      pos += take;
    }
  }

  CausalCache cache;
  cache.reset(k_dec_cache_slots);

  auto run_decode_slice = [&](nn::Ctx& c, const float* lat_slice_host, int l_cnt, int f_out, MemState st,
                              float* pix_slice_dev) {
    auto sc = c.scope();
    const std::size_t full_256 = std::size_t(f_out) * th_pix * tw_pix * 256u;
    const std::size_t lat_512 = std::size_t(l_cnt) * th_lat * tw_lat * 512u;
    const std::size_t act_elems = round_up(std::max(full_256, lat_512), std::size_t(256));
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / 256u), 256);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / 256u), 256);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = l_cnt, cur_h = th_lat, cur_w = tw_lat;
    {
      auto sc_in = c.scope();
      auto lat_f32 = c.alloc<float>(k_latent_channels * l_cnt * th_lat, tw_lat);
      auto z_bf16 = c.alloc<__nv_bfloat16>(l_cnt * th_lat * tw_lat, k_latent_channels);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(lat_f32.data, lat_slice_host,
                                   std::size_t(k_latent_channels) * l_cnt * th_lat * tw_lat * sizeof(float),
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::unscale_latent_to_ndhwc(lat_f32.data, z_bf16.data, l_cnt, th_lat, tw_lat, 1.0f / k_vae_scale,
                                         c.stream);
      }
      run_causal_conv(c, dec_.conv_in, z_bf16.data, cur_f, cur_h, cur_w, 1, 1, 1, cur_ptr, nullptr, st, cache);
    }

    run_resnet(c, dec_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_mid_attn(c,
                      {dec_.mid.attn.group_norm.weight, dec_.mid.attn.group_norm.bias, dec_.mid.attn.to_q.w,
                       dec_.mid.attn.to_q.b_bf16, dec_.mid.attn.to_k.w, dec_.mid.attn.to_k.b_bf16, dec_.mid.attn.to_v.w,
                       dec_.mid.attn.to_v.b_bf16, dec_.mid.attn.to_out.w, dec_.mid.attn.to_out.b_bf16,
                       dec_.mid.attn.group_norm.channels, k_vae_groups, k_vae_norm_eps},
                      cur_ptr, cur_f, cur_h * cur_w);
    run_resnet(c, dec_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
    std::swap(cur_ptr, nxt_ptr);

    for (int bi = 0; bi < 4; ++bi) {
      const VaeUpBlockW& blk = dec_.up[bi];
      const int c_out = k_dec_ch[bi];
      for (int ri = 0; ri < 3; ++ri) {
        run_resnet(c, blk.resnets[ri], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
        std::swap(cur_ptr, nxt_ptr);
      }
      if (blk.has_upsample) {
        const int tr = blk.temporal_up ? 2 : 1;
        const bool drop_head = blk.temporal_up && (st != MemState::active);
        const int next_f = cur_f * tr - (drop_head ? 1 : 0);
        const int next_h = cur_h * 2;
        const int next_w = cur_w * 2;
        const std::size_t exp_elems = std::size_t(cur_f) * cur_h * cur_w * c_out * 4 * tr;
        if (exp_elems <= act_elems) {
          vae::run_linear_1x1(c, blk.upscale_conv.w, blk.upscale_conv.b_bf16, cur_ptr, cur_f * cur_h * cur_w,
                              blk.upscale_conv.c_out, blk.upscale_conv.c_in, nxt_ptr);
          if (!c.is_measuring()) {
            vae_ops::pixel_shuffle_3d(nxt_ptr, cur_ptr, cur_f, cur_h, cur_w, c_out, tr, drop_head, c.stream);
          }
        } else {
          auto sc_up = c.scope();
          auto expanded = c.alloc<__nv_bfloat16>(cur_f * cur_h * cur_w, c_out * 4 * tr);
          vae::run_linear_1x1(c, blk.upscale_conv.w, blk.upscale_conv.b_bf16, cur_ptr, cur_f * cur_h * cur_w,
                              blk.upscale_conv.c_out, blk.upscale_conv.c_in, expanded.data);
          if (!c.is_measuring()) {
            vae_ops::pixel_shuffle_3d(expanded.data, nxt_ptr, cur_f, cur_h, cur_w, c_out, tr, drop_head, c.stream);
          }
          std::swap(cur_ptr, nxt_ptr);
        }
        run_causal_conv(c, blk.conv, cur_ptr, next_f, next_h, next_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    vae::run_group_norm(c, dec_.norm_out.weight, dec_.norm_out.bias, cur_ptr, cur_ptr, cur_f, cur_h * cur_w,
                        dec_.norm_out.channels, k_vae_groups, k_vae_norm_eps, true);
    run_causal_conv(c, dec_.conv_out, cur_ptr, cur_f, cur_h, cur_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
    if (!c.is_measuring()) {
      vae_ops::bf16_to_f32_crop(nxt_ptr, pix_slice_dev, f_out, cur_h, cur_w, cur_h, cur_w, c.stream);
    }
  };

  std::size_t max_scratch = 0;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    nn::Ctx m = nn::Ctx::measure();
    cache.measuring = (si == 0 && sl.state != MemState::disabled);
    if (cache.measuring) cache.begin_slice();
    auto pix_dev = m.alloc<float>(sl.f_count * th_pix * tw_pix, 3);
    run_decode_slice(m, nullptr, sl.l_count, sl.f_count, sl.state, pix_dev.data);
    cache.measuring = false;
    max_scratch = std::max(max_scratch, m.total_bytes());
  }
  ensure_scratch(max_scratch);
  cache.ensure_arena(cache_arena_);

  int max_f_count = 0;
  for (const SliceSpec& sl : slices) max_f_count = std::max(max_f_count, sl.f_count);
  const std::size_t max_slice_bytes = std::size_t(max_f_count) * th_pix * tw_pix * 3 * sizeof(float);
  std::unique_ptr<Pinned> host_stage = try_pin(max_slice_bytes, os::host_pin_headroom_bytes());
  std::vector<float> lat_slice;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    throw_if_cancelled(cancel_flag_);
    cache.begin_slice();
    cache.save = (si + 1 < slices.size());
    lat_slice.resize(std::size_t(k_latent_channels) * sl.l_count * th_lat * tw_lat);
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      for (int fi = 0; fi < sl.l_count; ++fi) {
        for (int y = 0; y < th_lat; ++y) {
          const float* s = lat_cthw + ((std::size_t(ch) * t_lat + (sl.l_start + fi)) * full_h_lat + (ly0 + y)) *
                                          full_w_lat +
                           lx0;
          float* d = lat_slice.data() + ((std::size_t(ch) * sl.l_count + fi) * th_lat + y) * tw_lat;
          std::memcpy(d, s, std::size_t(tw_lat) * sizeof(float));
        }
      }
    }

    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto pix_dev = ctx.alloc<float>(sl.f_count * th_pix * tw_pix, 3);
    run_decode_slice(ctx, lat_slice.data(), sl.l_count, sl.f_count, sl.state, pix_dev.data);

    const std::size_t slice_elems = std::size_t(sl.f_count) * th_pix * tw_pix * 3;
    auto* slice_host = reinterpret_cast<float*>(host_stage->data());
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(slice_host, pix_dev.data, slice_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    on_slice(on_slice_ctx, sl.f_start, sl.f_count, slice_host);
  }
}

std::vector<float> SeedVr2Vae::decode(const float* lat_cthw, int t_lat, int h_lat, int w_lat, int t_out, int h_out,
                                      int w_out, int tile_px, int tile_overlap_px, std::size_t vram_budget_bytes,
                                      cudaStream_t stream, bool* used_tiling) {
  TELA_CHECK(has_dec_, "seedvr2 vae: decoder weights not loaded");
  TELA_CHECK(lat_cthw && t_lat > 0 && h_lat > 0 && w_lat > 0 && t_out > 0 && h_out > 0 && w_out > 0,
           "seedvr2 vae::decode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const int h_pad = h_lat * 8;
  const int w_pad = w_lat * 8;
  const int t_pix_pad = std::max(1, (t_lat - 1) * 4 + 1);
  TELA_CHECK(t_out <= t_pix_pad && h_out <= h_pad && w_out <= w_pad, "seedvr2 vae::decode: crop exceeds decoded size");

  const std::size_t usable =
      vram::usable_bytes(device_, scratch_.capacity() + cache_arena_.capacity(), vram_budget_bytes);
  const std::size_t tile_budget = (usable * 88) / 100;
  const int slice_lat = 1;
  const int f_peak = (t_lat == 1) ? 1 : std::min(t_pix_pad, slice_lat * 4 + 1);
  auto exact_dec_bytes = [&](int th_l, int tw_l) noexcept -> std::size_t {
    const std::size_t hw = std::size_t(th_l * 8) * std::size_t(tw_l * 8);
    const std::size_t cache_b = (t_lat > slice_lat) ? (hw * 2161u * 4u) : 0u;
    const std::size_t scratch_b = std::size_t(f_peak) * hw * 512u * 2u + (std::size_t(256) << 20);
    return scratch_b + cache_b;
  };

  std::vector<TileRange> tiles;
  int ov_l = std::max(0, tile_overlap_px / 8);
  if (tile_px > 0) {
    const int ti_l = std::max(8, tile_px / 8);
    ov_l = std::min(ov_l, ti_l - 2);
    if (h_lat > ti_l || w_lat > ti_l) tiles = build_tile_ranges(h_lat, w_lat, ti_l, ti_l, ov_l, ov_l);
    else tiles = {{0, h_lat, 0, w_lat}};
  } else {
    tiles = pick_auto_tile_grid(h_lat, w_lat, ov_l, 2, tile_budget, exact_dec_bytes);
  }
  const bool do_tile = (tiles.size() > 1);
  if (used_tiling) *used_tiling = do_tile;
  std::vector<float> full_pad(std::size_t(t_pix_pad) * h_pad * w_pad * 3);
  if (!do_tile) {
    struct CopyCtx {
      float* dst;
      std::size_t frame_elems;
    } cctx{full_pad.data(), std::size_t(h_pad) * w_pad * 3};
    auto copy_slice = [](void* raw, int f_start, int f_count, const float* slice_host) {
      auto* cc = static_cast<CopyCtx*>(raw);
      std::memcpy(cc->dst + std::size_t(f_start) * cc->frame_elems, slice_host,
                  std::size_t(f_count) * cc->frame_elems * sizeof(float));
    };
    decode_tile_slices(lat_cthw, h_lat, w_lat, 0, 0, t_lat, h_lat, w_lat, slice_lat, stream, +copy_slice, &cctx);
  } else {
    perf::state().note("seedvr2_vae_tiled", "SeedVR2 VAE decoder running with spatial tiling");
    parallel_for_int(t_pix_pad, [&](int f0, int f1) {
      const std::size_t frame_elems = std::size_t(h_pad) * w_pad * 3;
      std::fill(full_pad.data() + std::size_t(f0) * frame_elems, full_pad.data() + std::size_t(f1) * frame_elems, 0.0f);
    });
    std::vector<float> weight_acc(std::size_t(h_pad) * w_pad, 0.0f);
    const int blend_ov = ov_l * 8;

    for (const TileRange& tr : tiles) {
      throw_if_cancelled(cancel_flag_);
      const int th_l = tr.y1 - tr.y0;
      const int tw_l = tr.x1 - tr.x0;
      const int th = th_l * 8;
      const int tw = tw_l * 8;
      const int ys = tr.y0 * 8;
      const int xs = tr.x0 * 8;
      std::vector<float> wh, ww;
      accumulate_tile_weights(th, tw, ys, xs, tr.y0 > 0, tr.y1 < h_lat, tr.x0 > 0, tr.x1 < w_lat, w_pad, blend_ov, wh,
                              ww, weight_acc);

      struct BlendCtx {
        float* full_pad;
        const float* wh;
        const float* ww;
        int h_pad, w_pad, th, tw, ys, xs;
      } bctx{full_pad.data(), wh.data(), ww.data(), h_pad, w_pad, th, tw, ys, xs};
      auto blend_slice = [](void* raw, int f_start, int f_count, const float* slice_host) {
        auto* bc = static_cast<BlendCtx*>(raw);
        parallel_for_int(f_count, [&](int f0, int f1) {
          for (int fi = f0; fi < f1; ++fi) {
            const int f = f_start + fi;
            for (int y = 0; y < bc->th; ++y) {
              const float wy = bc->wh[y];
              const float* s_row = slice_host + (std::size_t(fi) * bc->th + y) * bc->tw * 3;
              float* d_row = bc->full_pad + ((std::size_t(f) * bc->h_pad + (bc->ys + y)) * bc->w_pad + bc->xs) * 3;
              for (int x = 0; x < bc->tw; ++x) {
                const float w_val = wy * bc->ww[x];
                d_row[x * 3 + 0] += s_row[x * 3 + 0] * w_val;
                d_row[x * 3 + 1] += s_row[x * 3 + 1] * w_val;
                d_row[x * 3 + 2] += s_row[x * 3 + 2] * w_val;
              }
            }
          }
        });
      };
      decode_tile_slices(lat_cthw, h_lat, w_lat, tr.y0, tr.x0, t_lat, th_l, tw_l, slice_lat, stream, +blend_slice,
                         &bctx);
    }
    parallel_for_int(t_pix_pad, [&](int f0, int f1) {
      for (int f = f0; f < f1; ++f) {
        for (int y = 0; y < h_pad; ++y) {
          const float* w_row = weight_acc.data() + std::size_t(y) * w_pad;
          float* d_row = full_pad.data() + (std::size_t(f) * h_pad + y) * w_pad * 3;
          for (int x = 0; x < w_pad; ++x) {
            const float inv = 1.0f / std::max(w_row[x], 1e-6f);
            d_row[x * 3 + 0] *= inv;
            d_row[x * 3 + 1] *= inv;
            d_row[x * 3 + 2] *= inv;
          }
        }
      }
    });
  }

  if (t_out == t_pix_pad && h_out == h_pad && w_out == w_pad) return full_pad;
  std::vector<float> cropped(std::size_t(t_out) * h_out * w_out * 3);
  parallel_for_int(t_out, [&](int f0, int f1) {
    for (int f = f0; f < f1; ++f) {
      for (int y = 0; y < h_out; ++y) {
        const float* s = full_pad.data() + ((std::size_t(f) * h_pad + y) * w_pad) * 3;
        float* d = cropped.data() + ((std::size_t(f) * h_out + y) * w_out) * 3;
        std::memcpy(d, s, std::size_t(w_out) * 3 * sizeof(float));
      }
    }
  });
  return cropped;
}

}
