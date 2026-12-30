#include "models/h3/video_vae_config.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "kernels/conv/conv.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::vae {
namespace {

constexpr int k_levels = 6;
constexpr int k_blocks = 2;
constexpr int k_groups = 32;
constexpr int k_tile_overlap = 64;
constexpr int k_sheet_batch = 16;
constexpr float k_gn_eps = 1e-6f;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;
constexpr int k_ch_in[k_levels] = {128, 128, 256, 256, 512, 512};
constexpr int k_ch_out[k_levels] = {128, 256, 256, 512, 512, 1024};
constexpr int k_space_down[k_levels] = {2, 2, 2, 2, 1, 1};
constexpr int k_time_down[k_levels] = {1, 2, 2, 1, 1, 1};

struct ConvSpec {
  std::string name;
  int k = 0, c = 0, t = 0, r = 0, s = 0, level = -1;
  bool is_1x1 = false;
  std::size_t weight_off_bytes = 0, bias_off_bytes = 0;
};

struct NormSpec {
  std::string name;
  int c = 0;
  std::size_t gamma_off_bytes = 0, beta_off_bytes = 0;
};

struct DevConv {
  conv::Weight w{};
  conv::Format format = conv::Format::fp16;
};

struct DevNorm {
  const __half* gamma = nullptr;
  const __half* beta = nullptr;
};

struct EncodePlan {
  int count = 0, height = 0, width = 0, d_chunk = 0;
  bool single = false;
  Tiles ty, tx;
  int ny = 0, nx = 0, th = 0, tw = 0, batch_max = 0;
};

struct EncodeAct {
  nn::Tensor<__half> a{};
  nn::Tensor<__half> b{};
  __half* short_buf = nullptr;
  void* prep = nullptr;
  float* stats = nullptr;
  nn::Tensor<__half> tile_in{};
  std::byte* chunk_in = nullptr;
  TileCoord* coords = nullptr;
  nn::Tensor<__half> chunk_out{};
};

template <class T>
void load_float(const Safetensors& st, std::string_view name, std::initializer_list<std::int64_t> shape,
                T* dst, std::size_t count) {
  expect_float(st, name, shape);
  read_into(st, name, dst, count);
}

EncodePlan make_encode_plan(int count, int height, int width, int batch_limit = 0) {
  if (count <= 0 || height <= 0 || width <= 0 || height % k_vae_ratio != 0 || width % k_vae_ratio != 0)
    throw std::invalid_argument("vae encoder: invalid frame count or dimensions (must be multiples of 16)");
  EncodePlan p;
  p.count = count;
  p.height = height;
  p.width = width;
  p.single = (count == 1);
  p.d_chunk = p.single ? 1 : k_clip_length;
  p.ty = split_tiles(height, k_tile_overlap, k_tile_size, k_vae_ratio);
  p.tx = split_tiles(width, k_tile_overlap, k_tile_size, k_vae_ratio);
  p.ny = int(p.ty.start.size());
  p.nx = int(p.tx.start.size());
  p.th = p.ty.length[0];
  p.tw = p.tx.length[0];
  const int default_b = p.single ? std::min(k_sheet_batch, p.ny * p.nx) : std::min(2, p.ny * p.nx);
  p.batch_max = batch_limit > 0 ? std::min(batch_limit, default_b) : default_b;
  return p;
}

EncodeAct carve_act(nn::Ctx& c, const EncodePlan& p, conv::Format f0) {
  EncodeAct s;
  const int ab_rows = p.batch_max * p.d_chunk * p.th * p.tw;
  s.a = c.alloc<__half>(ab_rows, 128);
  s.b = c.alloc<__half>(ab_rows, 128);

  const conv::Shape s0{p.batch_max, p.d_chunk, p.th, p.tw, 128};
  const conv::Pad p0{p.single ? 0 : 2, 1, 1, 1, 1};
  const std::size_t prep_lvl0_bytes = std::max({
      conv::prepared_bytes(f0, s0, p0, 128),
      conv::prepared_bytes(conv::Format::int8_rot, s0, p0, 128),
      conv::prepared_bytes(conv::Format::fp16, {p.batch_max, p.d_chunk, p.th, p.tw, k_rgb_channels}, p0, 8)});
  const conv::Shape s1{p.batch_max, p.d_chunk, p.th / 2, p.tw / 2, 256};
  const conv::Shape s3{p.batch_max, p.single ? 1 : 5, std::max(1, p.th / 8), std::max(1, p.tw / 8), 512};
  const conv::Shape s5{p.batch_max, p.single ? 1 : 5, std::max(1, p.th / 16), std::max(1, p.tw / 16), 1024};
  const std::size_t prep_hi_bytes = std::max({
      conv::prepared_bytes(conv::Format::fp16, s1, p0, 256),
      conv::prepared_bytes(conv::Format::int8_rot, s1, p0, 256),
      conv::prepared_bytes(conv::Format::fp16, s3, p0, 512),
      conv::prepared_bytes(conv::Format::fp16, s5, p0, 1024)});
  const std::size_t short_off_bytes = round_up(prep_hi_bytes, std::size_t(256));
  const std::size_t short_bytes =
      std::size_t(p.batch_max) * p.d_chunk * (p.th / 2) * (p.tw / 2) * 256 * sizeof(__half);
  const std::size_t prep_bytes = std::max(prep_lvl0_bytes, short_off_bytes + short_bytes);
  auto prep_ws = c.alloc_ws(prep_bytes);
  s.prep = prep_ws.data;
  s.short_buf = prep_ws.data
                    ? reinterpret_cast<__half*>(static_cast<std::byte*>(prep_ws.data) + short_off_bytes)
                    : nullptr;

  s.stats = static_cast<float*>(c.alloc_ws(conv::stats_bytes(s0, k_groups)).data);
  s.tile_in = c.alloc<__half>(ab_rows, k_rgb_channels);
  s.chunk_in = static_cast<std::byte*>(
      c.alloc_ws(std::size_t(p.d_chunk) * p.height * p.width * k_rgb_channels * sizeof(__half)).data);
  s.coords = static_cast<TileCoord*>(c.alloc_ws(std::size_t(p.ny) * p.nx * sizeof(TileCoord)).data);
  const int d_lat_c = p.single ? 1 : 5;
  const int per_tile_rows = d_lat_c * (p.th / k_vae_ratio) * (p.tw / k_vae_ratio);
  s.chunk_out = c.alloc<__half>(p.ny * p.nx * per_tile_rows, 48);
  return s;
}

std::vector<__half> ndhwc_to_cdhw(const __half* src, int d, int h, int w, int c) {
  const std::size_t dhw = std::size_t(d) * h * w;
  std::vector<__half> out(std::size_t(c) * dhw);
  for (std::size_t p = 0; p < dhw; ++p)
    for (int ch = 0; ch < c; ++ch) out[std::size_t(ch) * dhw + p] = src[p * c + ch];
  return out;
}

EncodeTap capture_tap(const std::string& name, const __half* dev, conv::Shape s, cudaStream_t stream) {
  const std::size_t elems = std::size_t(s.d) * s.h * s.w * s.c;
  std::vector<__half> tmp(elems);
  CUDA_CHECK(cudaMemcpyAsync(tmp.data(), dev, elems * sizeof(__half), cudaMemcpyDeviceToHost, stream));
  gpu::sync_diagnostic(stream);
  return {.name = name, .c = s.c, .t = s.d, .h = s.h, .w = s.w,
          .values = ndhwc_to_cdhw(tmp.data(), s.d, s.h, s.w, s.c)};
}

void blend_tile_y(const std::vector<__half>& prev, std::vector<__half>& cur, int C, int T, int H_prev, int H_cur,
                  int W, int overlap) {
  const int ext = std::min({H_prev, H_cur, overlap});
  if (ext <= 0) return;
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t) {
      const std::size_t bp = (std::size_t(c) * T + t) * H_prev * W;
      const std::size_t bc = (std::size_t(c) * T + t) * H_cur * W;
      for (int y = 0; y < ext; ++y) {
        const float wb = float(y) / float(ext), wa = 1.f - wb;
        const __half* a = prev.data() + bp + std::size_t(H_prev - ext + y) * W;
        __half* b = cur.data() + bc + std::size_t(y) * W;
        for (int x = 0; x < W; ++x) b[x] = __float2half_rn(__half2float(a[x]) * wa + __half2float(b[x]) * wb);
      }
    }
}

void blend_tile_x(const std::vector<__half>& prev, std::vector<__half>& cur, int C, int T, int H, int W_prev,
                  int W_cur, int overlap) {
  const int ext = std::min({W_prev, W_cur, overlap});
  if (ext <= 0) return;
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t)
      for (int y = 0; y < H; ++y) {
        const __half* a = prev.data() + ((std::size_t(c) * T + t) * H + y) * W_prev + (W_prev - ext);
        __half* b = cur.data() + ((std::size_t(c) * T + t) * H + y) * W_cur;
        for (int x = 0; x < ext; ++x) {
          const float wb = float(x) / float(ext), wa = 1.f - wb;
          b[x] = __float2half_rn(__half2float(a[x]) * wa + __half2float(b[x]) * wb);
        }
      }
}

void run_conv(const DevConv& dc, const __half* x, conv::Shape shape, const DevNorm* norm, conv::Pad pad, int stride_t,
              int stride_hw, const __half* residual, __half* y, const EncodeAct& act, cudaStream_t stream,
              bool use_fast_conv_path = false) {
  const bool is_int8 = dc.format == conv::Format::int8_rot;
  const bool needs_prep = norm != nullptr || is_int8 || pad.front > 0 || pad.top > 0 || pad.bottom > 0 ||
                          pad.left > 0 || pad.right > 0 || dc.w.c != shape.c;
  conv::Input in{.codes = x, .scale = nullptr, .shape = shape};
  if (needs_prep) {
    if (norm != nullptr) conv::stats(conv::Path::base, x, shape, k_groups, k_gn_eps, act.stats, stream);
    in = conv::prepare(is_int8 ? conv::Path::fast : conv::Path::base, dc.format, x, shape,
                       norm ? act.stats : nullptr, norm ? norm->gamma : nullptr, norm ? norm->beta : nullptr,
                       k_groups, pad, dc.w.c, act.prep, stream);
  }
  conv::convolve(use_fast_conv_path ? conv::Path::fast : conv::Path::base, dc.format, in, dc.w, stride_t, stride_hw,
                 residual, y, stream);
}

void stitch_chunk(const std::vector<std::vector<__half>>& raw_tiles, const EncodePlan& p, int ch, int d_lat_chunk,
                  int total_lat_t, const std::array<float, k_latent_channels>& mean,
                  const std::array<float, k_latent_channels>& stdv, std::vector<float>& latent) {
  const int H_lat = p.height / k_vae_ratio, W_lat = p.width / k_vae_ratio;
  const int th_lat = p.th / k_vae_ratio, tw_lat = p.tw / k_vae_ratio;
  const int t_dst_base = ch * d_lat_chunk, t_copy = std::min(d_lat_chunk, total_lat_t - t_dst_base);
  int out_y = 0;
  for (int i = 0; i < p.ny; ++i) {
    const int keep_h = (i < p.ny - 1) ? (th_lat - p.ty.overlap[i] / k_vae_ratio) : th_lat;
    int out_x = 0;
    for (int j = 0; j < p.nx; ++j) {
      std::vector<__half> tile = raw_tiles[std::size_t(i) * p.nx + j];
      if (i > 0)
        blend_tile_y(raw_tiles[std::size_t(i - 1) * p.nx + j], tile, 48, d_lat_chunk, th_lat, th_lat, tw_lat,
                     p.ty.overlap[i - 1] / k_vae_ratio);
      if (j > 0)
        blend_tile_x(raw_tiles[std::size_t(i) * p.nx + (j - 1)], tile, 48, d_lat_chunk, th_lat, tw_lat, tw_lat,
                     p.tx.overlap[j - 1] / k_vae_ratio);
      const int keep_w = (j < p.nx - 1) ? (tw_lat - p.tx.overlap[j] / k_vae_ratio) : tw_lat;
      for (int c = 0; c < k_latent_channels; ++c) {
        const float m = mean[c], inv_s = 1.f / stdv[c];
        for (int t = 0; t < t_copy; ++t)
          for (int y = 0; y < keep_h; ++y) {
            const __half* sp = tile.data() + ((std::size_t(c) * d_lat_chunk + t) * th_lat + y) * tw_lat;
            float* dp = latent.data() +
                        (((std::size_t(c) * total_lat_t + (t_dst_base + t)) * H_lat + (out_y + y)) * W_lat + out_x);
            for (int x = 0; x < keep_w; ++x) dp[x] = (__half2float(sp[x]) - m) * inv_s;
          }
      }
      out_x += keep_w;
    }
    out_y += keep_h;
  }
}

}

struct Encoder::Impl {
  EncodePrecision precision = EncodePrecision::fp16;
  std::size_t vram_budget_bytes = 0;
  std::vector<ConvSpec> convs;
  std::vector<NormSpec> norms;
  int conv_in_idx = -1, conv_out_idx = -1, quant_conv_idx = -1, norm_out_idx = -1;
  int block_conv1[k_levels][k_blocks]{}, block_conv2[k_levels][k_blocks]{};
  int block_norm1[k_levels][k_blocks]{}, block_norm2[k_levels][k_blocks]{}, block_short[k_levels][k_blocks]{};
  int down_conv[k_levels]{};
  std::array<float, k_latent_channels> latents_mean{}, latents_std{};
  std::unique_ptr<Pinned> pinned;
  mutable PinnedUploader uploader{"vae_enc_uploader", k_upload_slot_bytes};
  mutable std::unique_ptr<Pinned> pinned_out;
  mutable std::size_t pinned_out_bytes = 0;
  mutable Arena dev_weights;
  mutable bool dev_weights_valid = false;
  mutable bool dev_weights_single = false;
  mutable int dev_weights_device = -1;
  mutable std::vector<DevConv> cached_convs;
  mutable std::vector<DevNorm> cached_norms;
  std::size_t max_raw_conv_bytes = 0, norms_bytes = 0;

  __half* ensure_pinned_out(std::size_t bytes) const {
    if (!pinned_out || pinned_out_bytes < bytes) {
      pinned_out.reset();
      pinned_out_bytes = 0;
      pinned_out = try_pin(bytes, os::host_pin_headroom_bytes());
      pinned_out_bytes = bytes;
    }
    return reinterpret_cast<__half*>(pinned_out->data());
  }

  conv::Format format_of(const ConvSpec& s) const {
    if (precision == EncodePrecision::int8_levels01 && s.level >= 0 && s.level <= 5 && !s.is_1x1) {
      if (s.name == "encoder.down.0.block.0.conv1") return conv::Format::fp16;
      return conv::Format::int8_rot;
    }
    return conv::Format::fp16;
  }

  int padded_c(const ConvSpec& s) const {
    return round_up(s.c, format_of(s) == conv::Format::fp16 ? 8 : 16);
  }

  std::size_t prepared_weights_bytes(bool single_frame) const {
    std::size_t total = norms_bytes;
    for (const ConvSpec& s : convs)
      total += round_up(conv::weight_bytes(format_of(s), s.k, (single_frame && s.t > 1) ? 1 : s.t, s.r, s.s, padded_c(s)),
                        std::size_t(256));
    return total;
  }

  std::size_t measure_scratch(const EncodePlan& p) const {
    nn::Ctx c = nn::Ctx::measure();
    {
      auto stage = c.scope();
      c.alloc_ws(max_raw_conv_bytes);
    }
    {
      auto act = c.scope();
      carve_act(c, p, format_of(convs[block_conv1[0][0]]));
    }
    return c.total_bytes();
  }

  std::size_t measure_plan(const EncodePlan& p) const {
    return prepared_weights_bytes(p.single) + measure_scratch(p);
  }

  EncodePlan select_plan(int count, int height, int width, std::size_t limit_bytes) const {
    const EncodePlan full = make_encode_plan(count, height, width);
    if (limit_bytes == 0 || measure_plan(full) <= limit_bytes) return full;
    const int cands_sheet[] = {full.batch_max, 8, 4, 2, 1};
    const int cands_guide[] = {full.batch_max, 1};
    const int* begin = full.single ? cands_sheet : cands_guide;
    const int* end = full.single ? (cands_sheet + 5) : (cands_guide + 2);
    for (const int* it = begin; it != end; ++it) {
      if (*it > full.batch_max) continue;
      const EncodePlan p = make_encode_plan(count, height, width, *it);
      if (measure_plan(p) <= limit_bytes) return p;
    }
    return make_encode_plan(count, height, width, 1);
  }

  void prepare_device_weights(bool single_frame, std::byte* weight_dst, std::byte* staging,
                              std::vector<DevConv>& dev_convs, std::vector<DevNorm>& dev_norms,
                              cudaStream_t stream) const {
    CUDA_CHECK(cudaMemcpyAsync(weight_dst, pinned->data(), norms_bytes, cudaMemcpyHostToDevice, stream));
    dev_norms.resize(norms.size());
    for (std::size_t i = 0; i < norms.size(); ++i)
      dev_norms[i] = {reinterpret_cast<const __half*>(weight_dst + norms[i].gamma_off_bytes),
                      reinterpret_cast<const __half*>(weight_dst + norms[i].beta_off_bytes)};

    std::size_t off_bytes = norms_bytes;
    dev_convs.resize(convs.size());
    for (std::size_t i = 0; i < convs.size(); ++i) {
      const ConvSpec& s = convs[i];
      const conv::Format fmt = format_of(s);
      const int c_pad = padded_c(s), t_begin = (single_frame && s.t > 1) ? (s.t - 1) : 0, t_out = s.t - t_begin;
      const std::size_t w_bytes = std::size_t(s.k) * s.c * s.t * s.r * s.s * sizeof(__half);
      const std::size_t b_bytes = std::size_t(s.k) * sizeof(__half);
      const std::size_t b_off_bytes = round_up(w_bytes, std::size_t(256));

      CUDA_CHECK(cudaMemcpyAsync(staging, pinned->data() + s.weight_off_bytes, w_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(staging + b_off_bytes, pinned->data() + s.bias_off_bytes, b_bytes,
                                 cudaMemcpyHostToDevice, stream));
      const conv::Weight w = conv::weight_at(fmt, weight_dst + off_bytes, s.k, t_out, s.r, s.s, c_pad);
      conv::prepare_weight(fmt, reinterpret_cast<const __half*>(staging),
                           reinterpret_cast<const __half*>(staging + b_off_bytes),
                           s.k, s.c, s.t, s.r, s.s, t_begin, w, stream);
      dev_convs[i] = {w, fmt};
      off_bytes += round_up(conv::weight_bytes(fmt, s.k, t_out, s.r, s.s, c_pad), std::size_t(256));
    }
  }

  void ensure_prepared_weights(bool single_frame, nn::Ctx& c, cudaStream_t stream) const {
    int cur_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    const std::size_t need_bytes = prepared_weights_bytes(single_frame);
    if (dev_weights_valid && dev_weights_single == single_frame && dev_weights_device == cur_dev &&
        dev_weights.capacity() >= need_bytes) {
      return;
    }
    dev_weights_valid = false;
    if (dev_weights_device != cur_dev) dev_weights.release();
    if (dev_weights.capacity() < need_bytes) dev_weights.resize(need_bytes);
    dev_weights_device = cur_dev;
    auto stage = c.scope();
    auto staging = c.alloc_ws(max_raw_conv_bytes);
    prepare_device_weights(single_frame, dev_weights.at(0), static_cast<std::byte*>(staging.data),
                           cached_convs, cached_norms, stream);
    dev_weights_valid = true;
    dev_weights_single = single_frame;
  }

  void release_gpu() const noexcept {
    dev_weights.release();
    dev_weights_valid = false;
    dev_weights_device = -1;
    cached_convs.clear();
    cached_norms.clear();
    pinned_out.reset();
    pinned_out_bytes = 0;
    uploader.release_gpu();
  }

  conv::Shape forward_batch(const std::vector<DevConv>& dc, const std::vector<DevNorm>& dn, const __half* x_in,
                            conv::Shape cur, const EncodeAct& act, cudaStream_t stream,
                            std::vector<EncodeTap>* taps) const {
    const int front = cur.d == 1 ? 0 : 2;
    const conv::Pad pad_same{front, 1, 1, 1, 1}, pad_down{front, 0, 1, 0, 1}, pad_zero{};
    const bool use_int8_path = (precision == EncodePrecision::int8_levels01);

    run_conv(dc[conv_in_idx], x_in, cur, nullptr, pad_same, 1, 1, nullptr, act.a.data, act, stream, use_int8_path);
    cur.c = 128;
    if (taps) taps->push_back(capture_tap("conv_in", act.a.data, cur, stream));

    __half *x = act.a.data, *h = act.b.data;
    for (int lvl = 0; lvl < k_levels; ++lvl) {
      for (int blk = 0; blk < k_blocks; ++blk) {
        const int c1 = block_conv1[lvl][blk], c2 = block_conv2[lvl][blk], sc = block_short[lvl][blk];
        run_conv(dc[c1], x, cur, &dn[block_norm1[lvl][blk]], pad_same, 1, 1, nullptr, h, act, stream, use_int8_path);
        conv::Shape mid = cur;
        mid.c = dc[c1].w.k;
        const __half* residual = x;
        if (sc >= 0) {
          run_conv(dc[sc], x, cur, nullptr, pad_zero, 1, 1, nullptr, act.short_buf, act, stream, use_int8_path);
          residual = act.short_buf;
        }
        run_conv(dc[c2], h, mid, &dn[block_norm2[lvl][blk]], pad_same, 1, 1, residual, x, act, stream, use_int8_path);
        cur = mid;
        if (taps)
          taps->push_back(capture_tap("down" + std::to_string(lvl) + ".block" + std::to_string(blk), x, cur, stream));
      }
      if (down_conv[lvl] >= 0) {
        const int ds = down_conv[lvl], st = k_time_down[lvl], shw = k_space_down[lvl];
        run_conv(dc[ds], x, cur, nullptr, shw == 2 ? pad_down : conv::Pad{front, 0, 0, 0, 0}, st, shw, nullptr, h,
                 act, stream, use_int8_path);
        cur.d = (cur.d + front - dc[ds].w.t) / st + 1;
        cur.h = (cur.h + (shw == 2 ? 1 : 0) - dc[ds].w.r) / shw + 1;
        cur.w = (cur.w + (shw == 2 ? 1 : 0) - dc[ds].w.s) / shw + 1;
        std::swap(x, h);
        if (taps) taps->push_back(capture_tap("down" + std::to_string(lvl) + ".downsample", x, cur, stream));
      }
    }

    run_conv(dc[conv_out_idx], x, cur, &dn[norm_out_idx], pad_same, 1, 1, nullptr, h, act, stream);
    cur.c = 48;
    if (taps) taps->push_back(capture_tap("conv_out", h, cur, stream));
    run_conv(dc[quant_conv_idx], h, cur, nullptr, pad_zero, 1, 1, nullptr, act.a.data, act, stream);
    if (taps) taps->push_back(capture_tap("quant_conv", act.a.data, cur, stream));
    return cur;
  }

  template <bool IsModelIn>
  std::vector<float> encode_impl(const void* src, int count, int height, int width, void* scratch,
                                 std::size_t scratch_bytes, cudaStream_t stream,
                                 std::vector<EncodeTap>* taps) const {
    const std::size_t w_bytes = prepared_weights_bytes(count == 1);
    const std::size_t limit_bytes =
        vram_budget_bytes > 0 ? std::min(vram_budget_bytes, scratch_bytes + w_bytes) : (scratch_bytes + w_bytes);
    const EncodePlan p = select_plan(count, height, width, limit_bytes);
    bool encode_ok = false;
    ScopeGuard release_on_fail{[&] {
      if (!encode_ok) release_gpu();
    }};
    gpu::StreamSyncGuard stream_guard{stream};
    PinnedUploader::DrainGuard drain_guard(uploader);
    nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);

    ensure_prepared_weights(p.single, c, stream);
    const std::vector<DevConv>& dev_convs = cached_convs;
    const std::vector<DevNorm>& dev_norms = cached_norms;

    auto act_scope = c.scope();
    const EncodeAct act = carve_act(c, p, format_of(convs[block_conv1[0][0]]));

    const int num_chunks = p.single ? 1 : div_up(count, k_clip_length), d_lat_chunk = p.single ? 1 : 5;
    const int total_lat_t = p.single ? 1 : (num_chunks * d_lat_chunk - k_token_drop);
    const int H_lat = height / k_vae_ratio, W_lat = width / k_vae_ratio;
    std::vector<float> latent(std::size_t(k_latent_channels) * total_lat_t * H_lat * W_lat, 0.f);

    std::vector<TileCoord> all_coords;
    all_coords.reserve(std::size_t(p.ny) * p.nx);
    for (int i = 0; i < p.ny; ++i)
      for (int j = 0; j < p.nx; ++j) all_coords.push_back({p.ty.start[i], p.tx.start[j]});

    const int total_tiles = p.ny * p.nx;
    const int per_tile_rows = d_lat_chunk * (p.th / k_vae_ratio) * (p.tw / k_vae_ratio);
    const std::size_t per_tile_lat = std::size_t(per_tile_rows) * 48;
    const std::size_t chunk_lat_elems = std::size_t(total_tiles) * per_tile_lat;
    __half* host_chunk_out = ensure_pinned_out(chunk_lat_elems * sizeof(__half));
    uploader.upload(act.coords, all_coords.data(), all_coords.size() * sizeof(TileCoord), stream);
    std::vector<std::vector<__half>> raw_tiles(static_cast<std::size_t>(total_tiles));

    for (int ch = 0; ch < num_chunks; ++ch) {
      const int f0_idx = ch * k_clip_length, valid_t = std::min(p.d_chunk, count - f0_idx);
      if constexpr (!IsModelIn) {
        const auto* rgb = static_cast<const std::uint8_t*>(src);
        const std::size_t chunk_bytes = std::size_t(valid_t) * height * width * k_rgb_channels;
        uploader.upload(act.chunk_in, rgb + std::size_t(f0_idx) * height * width * k_rgb_channels, chunk_bytes,
                        stream);
      } else {
        const auto* m_in = static_cast<const __half*>(src);
        const std::size_t plane_src = std::size_t(count) * height * width;
        const std::size_t plane_dst = std::size_t(valid_t) * height * width;
        const std::size_t plane_bytes = plane_dst * sizeof(__half);
        for (int ch_c = 0; ch_c < k_rgb_channels; ++ch_c) {
          uploader.upload(act.chunk_in + std::size_t(ch_c) * plane_bytes,
                          m_in + std::size_t(ch_c) * plane_src + std::size_t(f0_idx) * height * width, plane_bytes,
                          stream);
        }
      }

      conv::Shape out_s{};
      for (int t0 = 0; t0 < total_tiles; t0 += p.batch_max) {
        const int n = std::min(p.batch_max, total_tiles - t0);
        launch_extract_tiles(act.chunk_in, IsModelIn, valid_t, height, width, act.coords + t0, n, p.d_chunk, p.th,
                             p.tw, act.tile_in.data, stream);
        out_s = forward_batch(dev_convs, dev_norms, act.tile_in.data, {n, p.d_chunk, p.th, p.tw, k_rgb_channels}, act,
                              stream, (taps && ch == 0 && t0 == 0) ? taps : nullptr);
        CUDA_CHECK(cudaMemcpyAsync(act.chunk_out.row(t0 * per_tile_rows), act.a.data,
                                   std::size_t(n) * per_tile_lat * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(host_chunk_out, act.chunk_out.data, chunk_lat_elems * sizeof(__half),
                                 cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      for (int ti = 0; ti < total_tiles; ++ti)
        raw_tiles[std::size_t(ti)] =
            ndhwc_to_cdhw(host_chunk_out + std::size_t(ti) * per_tile_lat, out_s.d, out_s.h, out_s.w, 48);
      stitch_chunk(raw_tiles, p, ch, d_lat_chunk, total_lat_t, latents_mean, latents_std, latent);
    }
    uploader.drain();
    stream_guard.dismiss();
    encode_ok = true;
    return latent;
  }
};

Encoder::Encoder(const std::filesystem::path& checkpoint, EncodePrecision precision) : impl_(std::make_unique<Impl>()) {
  impl_->precision = precision;
  const Safetensors st(checkpoint);
  load_float(st, "latents_mean", {k_latent_channels}, impl_->latents_mean.data(), k_latent_channels);
  load_float(st, "latents_std", {k_latent_channels}, impl_->latents_std.data(), k_latent_channels);

  auto add_norm = [&](std::string name, int c) {
    impl_->norms.push_back({std::move(name), c, 0, 0});
    return int(impl_->norms.size()) - 1;
  };
  auto add_conv = [&](std::string name, int k, int c, int t, int r, int s, int level, bool is_1x1) {
    impl_->convs.push_back({std::move(name), k, c, t, r, s, level, is_1x1, 0, 0});
    return int(impl_->convs.size()) - 1;
  };

  impl_->conv_in_idx = add_conv("encoder.conv_in", 128, k_rgb_channels, 3, 3, 3, -1, false);
  for (int lvl = 0; lvl < k_levels; ++lvl) {
    impl_->down_conv[lvl] = -1;
    for (int blk = 0; blk < k_blocks; ++blk) {
      const std::string p = "encoder.down." + std::to_string(lvl) + ".block." + std::to_string(blk);
      const int cin = blk == 0 ? k_ch_in[lvl] : k_ch_out[lvl], cout = k_ch_out[lvl];
      impl_->block_norm1[lvl][blk] = add_norm(p + ".norm1", cin);
      impl_->block_conv1[lvl][blk] = add_conv(p + ".conv1", cout, cin, 3, 3, 3, lvl, false);
      impl_->block_norm2[lvl][blk] = add_norm(p + ".norm2", cout);
      impl_->block_conv2[lvl][blk] = add_conv(p + ".conv2", cout, cout, 3, 3, 3, lvl, false);
      impl_->block_short[lvl][blk] =
          (cin != cout) ? add_conv(p + ".nin_shortcut", cout, cin, 1, 1, 1, lvl, true) : -1;
    }
    if (k_space_down[lvl] * k_time_down[lvl] > 1)
      impl_->down_conv[lvl] =
          add_conv("encoder.down." + std::to_string(lvl) + ".downsample.conv", k_ch_out[lvl], k_ch_out[lvl], 3, 3, 3,
                   lvl, false);
  }
  impl_->norm_out_idx = add_norm("encoder.norm_out", 1024);
  impl_->conv_out_idx = add_conv("encoder.conv_out", 48, 1024, 3, 3, 3, 6, false);
  impl_->quant_conv_idx = add_conv("quant_conv", 48, 48, 1, 1, 1, 6, true);

  Bump hb = Bump::measure();
  for (NormSpec& n : impl_->norms) {
    n.gamma_off_bytes = hb.bytes(16);
    hb.alloc<__half>(n.c, 16);
    n.beta_off_bytes = hb.bytes(16);
    hb.alloc<__half>(n.c, 16);
  }
  impl_->norms_bytes = hb.bytes(256);
  for (ConvSpec& s : impl_->convs) {
    const std::size_t w_elems = std::size_t(s.k) * s.c * s.t * s.r * s.s;
    impl_->max_raw_conv_bytes = std::max(
        impl_->max_raw_conv_bytes, round_up(w_elems * sizeof(__half), std::size_t(256)) + std::size_t(s.k) * sizeof(__half));
    s.weight_off_bytes = hb.bytes(256);
    hb.alloc<__half>(w_elems, 256);
    s.bias_off_bytes = hb.bytes(256);
    hb.alloc<__half>(s.k, 256);
  }

  impl_->pinned = try_pin(hb.bytes(256), os::host_pin_headroom_bytes());
  std::byte* host = impl_->pinned->data();
  for (const NormSpec& n : impl_->norms) {
    load_float(st, n.name + ".weight", {n.c}, reinterpret_cast<__half*>(host + n.gamma_off_bytes), n.c);
    load_float(st, n.name + ".bias", {n.c}, reinterpret_cast<__half*>(host + n.beta_off_bytes), n.c);
  }
  for (const ConvSpec& s : impl_->convs) {
    const std::size_t w_elems = std::size_t(s.k) * s.c * s.t * s.r * s.s;
    load_float(st, s.name + ".weight", {s.k, s.c, s.t, s.r, s.s},
               reinterpret_cast<__half*>(host + s.weight_off_bytes), w_elems);
    load_float(st, s.name + ".bias", {s.k}, reinterpret_cast<__half*>(host + s.bias_off_bytes), s.k);
  }
}

std::unique_ptr<Encoder> Encoder::load(const std::filesystem::path& checkpoint, EncodePrecision precision) {
  return std::unique_ptr<Encoder>(new Encoder(checkpoint, precision));
}

Encoder::~Encoder() = default;

void Encoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void Encoder::release_gpu() const noexcept { impl_->release_gpu(); }

int Encoder::latent_frames(int frames) {
  if (frames <= 0) throw std::invalid_argument("vae encoder: frame count must be positive");
  return frames == 1 ? 1 : (div_up(frames, k_clip_length) * 5 - k_token_drop);
}

std::size_t Encoder::weights_bytes(int frames) const {
  return impl_->prepared_weights_bytes(frames == 1);
}

std::size_t Encoder::scratch_bytes(int frames, int height, int width) const {
  return impl_->measure_scratch(impl_->select_plan(frames, height, width, impl_->vram_budget_bytes));
}

std::vector<float> Encoder::encode(const std::uint8_t* frames, int count, int height, int width, void* scratch,
                                   std::size_t scratch_bytes, cudaStream_t stream, std::vector<EncodeTap>* taps) const {
  return impl_->encode_impl<false>(frames, count, height, width, scratch, scratch_bytes, stream, taps);
}

std::vector<float> Encoder::encode(const __half* model_in, int count, int height, int width, void* scratch,
                                   std::size_t scratch_bytes, cudaStream_t stream, std::vector<EncodeTap>* taps) const {
  return impl_->encode_impl<true>(model_in, count, height, width, scratch, scratch_bytes, stream, taps);
}

}
