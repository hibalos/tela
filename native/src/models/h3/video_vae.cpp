#include "models/h3/video_vae_config.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae.h"
#include "gpu/memory_plan.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "core/spill_file_cuda.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::vae {
namespace {

constexpr int k_tile_overlap = 32;
constexpr int k_frame_pre_padding = 3;
constexpr int k_tokens_chunk_size = 5;
constexpr int k_token_overlap = 2;
constexpr int k_frame_overlap = 5;
constexpr int k_chunk_dec = k_tokens_chunk_size * k_vae_ratio_t;
constexpr int k_max_tile_batch = 24, k_ff_tile_slice = 24, k_fp16_ff_tile_slice = 4;
constexpr int k_w4_group = 128, k_w4_out_group = 64;
constexpr std::size_t k_pinned_io_bytes = std::size_t(128) << 20;
constexpr std::size_t k_max_pinned_io_bytes = std::size_t(256) << 20;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

int attn_micro_batch(int b_max) {
  return linear::device_l2_bytes() >= (std::size_t(32) << 20) ? std::min(4, b_max) : b_max;
}

const TensorView& expect_scale_float(const Safetensors& st, std::string_view name, int rows) {
  return st.at(name).shape.size() == 2 ? expect_float(st, name, {rows, 1}) : expect_float(st, name, {rows});
}

nn::Linear carve_linear(Bump& b, int rows, int cols, bool is_int4, int group) {
  linear::Weight w{};
  w.rows = rows;
  w.cols = cols;
  if (!is_int4) {
    w.codes = b.alloc<std::int8_t>(std::size_t(rows) * cols);
    w.scale = b.alloc<float>(std::size_t(rows));
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows));
  } else {
    w.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 128);
    w.w_scale = b.alloc<__half>(std::size_t(cols / group) * rows, 128);
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
    w.group_size = group;
  }
  return {.w = w, .format = is_int4 ? linear::Format::int4 : linear::Format::int8,
          .path = linear::Path::base, .branch = {}, .chunk_rows = 0};
}

struct Layer {
  nn::Linear qkv{}, out{}, w1{}, w2{};

  static Layer carve(Bump& b, bool is_int4) {
    return {.qkv = carve_linear(b, k_dec_qkv_dim, k_dec_dim, is_int4, k_w4_group),
            .out = carve_linear(b, k_dec_dim, k_dec_dim, is_int4, k_w4_out_group),
            .w1 = carve_linear(b, k_dec_ff_w1_dim, k_dec_dim, is_int4, k_w4_group),
            .w2 = carve_linear(b, k_dec_dim, k_dec_ff_dim, is_int4, k_w4_group)};
  }
};

constexpr bool uses_flash_attn(DecodePrecision prec) noexcept {
  return prec == DecodePrecision::int8_bf16 || prec == DecodePrecision::fp16;
}

StaticWeights carve_video_static(Bump& b) {
  StaticWeights sw{};
  carve_vit_static(b, sw, {k_dec_layers, k_dec_dim, k_dec_reg_tokens, k_dec_proj_out_dim});
  return sw;
}

std::size_t static_weights_bytes() { Bump b = Bump::measure(); carve_video_static(b); return b.bytes(); }
std::size_t layer_slot_bytes(DecodePrecision prec) {
  Bump b = Bump::measure();
  if (prec == DecodePrecision::fp16) (void)VitFp16Layer::carve(b, k_dec_dim, k_dec_ff_dim);
  else (void)Layer::carve(b, prec == DecodePrecision::int4);
  return b.bytes();
}

std::size_t coded_bytes(bool is_int4, int rows, int cols, int group = k_w4_group) {
  return is_int4 ? linear::int4::coded_bytes(linear::Input::plain, rows, cols, 0, group)
                 : linear::int8::coded_bytes(linear::Input::plain, rows, cols);
}

nn::CodedTensor coded_view(bool is_int4, void* mem, int rows, int cols, int group = k_w4_group) {
  return nn::CodedTensor::at(is_int4 ? linear::Format::int4 : linear::Format::int8,
                             linear::Path::base, mem, rows, cols, group);
}

struct W4WeightConverter {
  std::vector<float> host_s8;
  Arena arena;
  gpu::Stream stream = gpu::Stream::create(true, true);
  std::int8_t* dev_i8 = nullptr;
  float *dev_s8 = nullptr, *dev_f32 = nullptr;
  std::uint8_t* dev_q4 = nullptr;
  __half* dev_s4 = nullptr;

  void carve(nn::Ctx& c) {
    dev_i8 = c.alloc<std::int8_t>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_s8 = c.alloc<float>(k_dec_ff_w1_dim, 1).data;
    dev_f32 = c.alloc<float>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_q4 = c.alloc<std::uint8_t>(k_dec_ff_w1_dim, k_dec_dim / 2).data;
    dev_s4 = c.alloc<__half>(k_dec_dim / k_w4_out_group, k_dec_ff_w1_dim).data;
  }

  W4WeightConverter() : host_s8(k_dec_ff_w1_dim) {
    nn::Ctx m = nn::Ctx::measure();
    carve(m);
    arena.resize(m.total_bytes());
    nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity(), stream);
    carve(c);
  }

  void load(const Safetensors& st, const std::string& key_prefix, const linear::Weight& w,
            PinnedUploader& uploader) {
    const std::size_t elems = std::size_t(w.rows) * w.cols;
    const TensorView& wv = expect_tensor(st, key_prefix + ".weight", Dtype::i8, {w.rows, w.cols});
    expect_scale_float(st, key_prefix + ".weight_scale", w.rows);
    read_into(st, key_prefix + ".weight_scale", host_s8.data(), w.rows);
    uploader.upload(dev_i8, st.slice(wv), stream);
    CUDA_CHECK(cudaMemcpyAsync(dev_s8, host_s8.data(), std::size_t(w.rows) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    linear::int8::dequantize_weight({.codes = dev_i8, .scale = dev_s8, .rows = w.rows, .cols = w.cols},
                                    dev_f32, stream);
    launch_quantize_weight_w4a4(dev_f32, w.rows, w.cols, w.group_size, dev_q4, dev_s4, stream);
    CUDA_CHECK(cudaMemcpyAsync(w.codes, dev_q4, elems / 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__half*>(w.w_scale), dev_s4,
                               std::size_t(w.cols / w.group_size) * w.rows * sizeof(__half),
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_setup(stream);
    uploader.drain();
  }
};

std::pair<int, int> decode_temporal_chunks(int z_len) {
  int pseudo = z_len + k_token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) { pad += k_tokens_chunk_size; ++num_chunks; }
  return {pad, num_chunks};
}

int decode_temporal_pad_frames(int z_len_padded, int pad_tokens) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = k_clip_length % k_vae_ratio_t, z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k)
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : k_vae_ratio_t;
  return total;
}

struct ChunkFrames { int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0; };

ChunkFrames chunk_frames(int ch, int z_t) {
  const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size + k_token_overlap, z_t);
  const int cf = std::max(0, t1 - t0) * k_vae_ratio_t;
  auto part = [&](int j) {
    const int f0 = j * k_chunk_dec, f1 = std::min(f0 + k_chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

struct DecodePlan {
  bool single_tile = false, still = false, blend_per_batch = false;
  int t = 0, h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles ty, tx;
  int ny = 1, nx = 1, total_tiles = 1, th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int B_max = 1, ff_slice = 1, tile_groups = 1, pad_tokens = 0, num_chunks = 1, z_t = 0, T_chunk = 0, kept_max = 0;
  int rows_per_tile = 0, total_rows = 0, ff_rows = 0, max_oy = 1, max_ox = 1, attn_batch = 1;
};

DecodePlan make_decode_plan(int t, int h_lat, int w_lat, bool single_tile = false,
                            int tile_batch_max = k_max_tile_batch, int ff_slice_max = k_ff_tile_slice,
                            bool blend_per_batch = false) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  DecodePlan p;
  p.single_tile = single_tile;
  p.blend_per_batch = !single_tile && blend_per_batch;
  p.t = t;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  if (single_tile) {
    p.th = p.H;
    p.tw = p.W;
    p.th_lat = h_lat;
    p.tw_lat = w_lat;
    p.z_t = t;
    p.T_chunk = t;
  } else {
    p.ty = split_tiles(p.H, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.tx = split_tiles(p.W, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.ny = int(p.ty.start.size());
    p.nx = int(p.tx.start.size());
    p.total_tiles = p.ny * p.nx;
    p.th = p.ty.length[0];
    p.tw = p.tx.length[0];
    p.th_lat = p.th / k_vae_ratio;
    p.tw_lat = p.tw / k_vae_ratio;
    p.B_max = std::min({std::max(1, tile_batch_max), k_max_tile_batch, p.total_tiles});
    p.tile_groups = div_up(p.total_tiles, p.B_max);
    p.still = (t == 1);
    if (p.still) {
      p.z_t = p.T_chunk = k_tokens_chunk_size;
      p.kept_max = 1;
    } else {
      const auto [pad, chunks] = decode_temporal_chunks(t);
      p.pad_tokens = pad;
      p.num_chunks = chunks;
      p.z_t = t + pad;
      p.T_chunk = std::min(p.z_t, k_tokens_chunk_size + k_token_overlap);
      p.kept_max = k_clip_length + k_frame_overlap;
    }
    p.max_oy = p.ty.overlap.empty() ? 1 : *std::max_element(p.ty.overlap.begin(), p.ty.overlap.end());
    p.max_ox = p.tx.overlap.empty() ? 1 : *std::max_element(p.tx.overlap.begin(), p.tx.overlap.end());
  }
  p.rows_per_tile = p.T_chunk * p.th_lat * p.tw_lat + k_dec_suffix_tokens;
  p.total_rows = p.B_max * p.rows_per_tile;
  p.ff_slice = std::min(std::max(1, ff_slice_max), p.B_max);
  p.ff_rows = p.ff_slice * p.rows_per_tile;
  p.attn_batch = attn_micro_batch(p.B_max);
  return p;
}

struct PersistentDecode {
  std::byte *dev_static = nullptr, *dev_ring = nullptr, *dev_layers = nullptr;
  void* dev_blas_ws = nullptr;
  __half *dev_prev_overlap = nullptr, *dev_tiles_px = nullptr;
  float2* buf_rope = nullptr;
  std::int32_t* buf_segs = nullptr;
  int *dev_kept = nullptr, *dev_tile_yx = nullptr;
  float *dev_z = nullptr, *dev_latent = nullptr, *dev_mean = nullptr, *dev_std = nullptr;
};

struct BlendBuffers {
  nn::Tensor<__half> canvas{}, strip_a{}, strip_b{}, left{};
};

PersistentDecode carve_persistent(nn::Ctx& c, const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes,
                                  bool resident_layers, bool is_bf16_attn) {
  PersistentDecode s;
  s.dev_static = static_cast<std::byte*>(c.alloc_ws(static_bytes).data);
  if (resident_layers) s.dev_layers = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_dec_layers) * slot_bytes).data);
  else s.dev_ring = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_ring_slots) * slot_bytes).data);
  s.dev_blas_ws = c.alloc_ws(k_blas_ws_bytes).data;
  if (!p.single_tile) s.dev_prev_overlap = c.alloc<__half>(k_frame_overlap * k_rgb_channels * p.H, p.W).data;
  s.buf_rope = c.alloc<float2>(is_bf16_attn ? p.total_rows : p.rows_per_tile, k_dec_rope_pairs).data;
  if (is_bf16_attn) s.buf_segs = c.alloc<std::int32_t>(p.B_max + 1, 1).data;
  if (!p.single_tile) {
    s.dev_kept = c.alloc<int>(32, 1).data;
    s.dev_tile_yx = c.alloc<int>(p.total_tiles, 2).data;
    s.dev_mean = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_std = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_latent = c.alloc<float>(k_latent_channels * p.T_chunk, p.h_lat * p.w_lat).data;
    const int px_tiles = p.blend_per_batch ? p.B_max : p.total_tiles;
    s.dev_tiles_px = static_cast<__half*>(
        c.alloc_ws(std::size_t(px_tiles) * p.kept_max * k_rgb_channels * p.th * p.tw * sizeof(__half)).data);
  }
  s.dev_z = c.alloc<float>(p.B_max * k_latent_channels * p.T_chunk, p.th_lat * p.tw_lat).data;
  return s;
}

BlendBuffers carve_blend_buffers(nn::Ctx& c, const DecodePlan& p) {
  return {.canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H, p.W),
          .strip_a = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .strip_b = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .left = c.alloc<__half>(p.kept_max * k_rgb_channels * p.th, p.max_ox)};
}

void proj_out(nn::Ctx& c, nn::Tensor<const __half> x, const __half* w, nn::Tensor<float> y, void* blas_ws) {
  nn::dense_gemm(c, {.w = w, .x = x.data, .y = y.data, .m = x.rows, .n = k_dec_proj_out_dim, .k = k_dec_dim,
                     .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
                     .workspace = blas_ws, .workspace_bytes = k_blas_ws_bytes});
}

void gemm_f16(nn::Ctx& c, const __half* w, const __half* x, __half* y, const __half* bias, int m, int n, int k,
              void* blas_ws) {
  nn::dense_gemm(c, {.w = w, .x = x, .y = y, .bias = bias, .m = m, .n = n, .k = k,
                     .ab_type = CUDA_R_16F, .cd_type = CUDA_R_16F, .compute = CUBLAS_COMPUTE_32F,
                     .workspace = blas_ws, .workspace_bytes = k_blas_ws_bytes});
}

void run_layer_fp16(nn::Ctx& c, int l, const StaticWeights& sw, const VitFp16Layer& lw, const PersistentDecode& pers,
                    nn::Tensor<__half> x, int B, int ff_cap) {
  const int rows = x.rows;
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  {
    auto attn_scope = c.scope();
    auto norm = nn::RmsNorm<__half, float>{sw.norm1 ? (sw.norm1 + vec_off) : nullptr, k_dec_eps}(c, x);
    auto attn_out = c.alloc<__half>(rows, k_dec_dim);
    {
      auto qkv_scope = c.scope();
      auto qkv = c.alloc<__half>(rows, k_dec_qkv_dim);
      gemm_f16(c, lw.qkv_w, norm.data, qkv.data, lw.qkv_b, rows, k_dec_qkv_dim, k_dec_dim, pers.dev_blas_ws);
      nn::attend(c, nn::interleaved_qkv(qkv, attn_out, k_dec_heads, k_dec_head_dim, pers.buf_rope, k_dec_rope_pairs)
                        .qk_rms(k_dec_eps)
                        .with_segments(pers.buf_segs, B));
    }
    gemm_f16(c, lw.out_w, attn_out.data, norm.data, lw.out_b, rows, k_dec_dim, k_dec_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) launch_add_scaled_f16(x.data, norm.data, sw.scale1 + vec_off, rows, k_dec_dim, c.stream);
  }
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto norm = nn::RmsNorm<__half, float>{sw.norm2 ? (sw.norm2 + vec_off) : nullptr, k_dec_eps}(c, x.slice(r0, sr));
    auto mid = c.alloc<__half>(sr, k_dec_ff_dim);
    {
      auto w1_scope = c.scope();
      auto w1 = c.alloc<__half>(sr, k_dec_ff_w1_dim);
      gemm_f16(c, lw.w1_w, norm.data, w1.data, lw.w1_b, sr, k_dec_ff_w1_dim, k_dec_dim, pers.dev_blas_ws);
      if (!c.is_measuring()) launch_swiglu_f16(w1.data, sr, k_dec_ff_dim, mid.data, c.stream);
    }
    gemm_f16(c, lw.w2_w, mid.data, norm.data, lw.w2_b, sr, k_dec_dim, k_dec_ff_dim, pers.dev_blas_ws);
    if (!c.is_measuring()) launch_add_scaled_f16(x.row(r0), norm.data, sw.scale2 + vec_off, sr, k_dec_dim, c.stream);
  }
}

void run_layer_int4_tail(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                         const nn::CodedTensor& cur4, const nn::CodedTensor& out4, const nn::CodedTensor& alt4,
                         int rows, int raw_ff, const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  if (!c.is_measuring()) {
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(out4.codes), out4.group_scale, out4.scale_stride,
                        static_cast<const std::uint8_t*>(lw.out.w.codes), lw.out.w.w_scale, lw.out.w.bias,
                        sw.scale1 + vec_off, rows, k_dec_dim, k_dec_dim, k_w4_out_group, x_buf.data, c.stream);
    launch_rms_norm_quant_int4(rows, x_buf.data, sw.norm2 + vec_off,
                               static_cast<std::uint8_t*>(cur4.codes), cur4.group_scale, cur4.scale_stride, c.stream);
  }
  const int ff_cap = (raw_ff >= rows) ? rows : std::max(8, (raw_ff / 8) * 8);
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(true, sr, k_dec_ff_dim, k_w4_group));
    if (c.is_measuring()) continue;
    const auto w2_in = coded_view(true, w2_ws.data, sr, k_dec_ff_dim, k_w4_group);
    const auto x1 = cur4.slice(r0, sr);
    launch_dec_w4a4_swiglu_quant(static_cast<const std::uint8_t*>(x1.codes), x1.group_scale, x1.scale_stride,
                                 static_cast<const std::uint8_t*>(lw.w1.w.codes), lw.w1.w.w_scale, lw.w1.w.bias,
                                 sr, k_dec_ff_dim, k_dec_dim,
                                 static_cast<std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                                 c.stream);
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                        static_cast<const std::uint8_t*>(lw.w2.w.codes), lw.w2.w.w_scale, lw.w2.w.bias,
                        sw.scale2 + vec_off, sr, k_dec_dim, k_dec_ff_dim, k_w4_group, x_buf.row(r0), c.stream);
    if (next_n1) {
      const auto dst4 = alt4.slice(r0, sr);
      launch_rms_norm_quant_int4(sr, x_buf.row(r0), next_n1,
                                 static_cast<std::uint8_t*>(dst4.codes), dst4.group_scale, dst4.scale_stride,
                                 c.stream);
    }
  }
}

void run_layer_int8_mlp(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                        const nn::CodedTensor& cur8, const nn::CodedTensor& alt8, int rows, int ff_cap,
                        const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(false, sr, k_dec_ff_dim));
    const auto w2_in = coded_view(false, w2_ws.data, sr, k_dec_ff_dim);
    {
      auto h_scope = c.scope();
      auto h_ff = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
      if (!c.is_measuring()) {
        linear::int8::multiply_swiglu(cur8.slice(r0, sr).view(), lw.w1.w, h_ff.data, c.stream);
        linear::int8::quantize(linear::Input::plain, h_ff.data, sr, k_dec_ff_dim, w2_ws.data, c.stream);
      }
    }
    auto w2_y = c.alloc<__nv_bfloat16>(sr, k_dec_dim);
    lw.w2.forward_coded(c, w2_in, w2_y);
    if (!c.is_measuring()) {
      const auto dst8 = next_n1 ? alt8.slice(r0, sr) : nn::CodedTensor{};
      launch_add_scaled_norm_quant(sr, x_buf.row(r0), w2_y.data, sw.scale2 + vec_off, next_n1,
                                   next_n1 ? static_cast<std::int8_t*>(dst8.codes) : nullptr,
                                   next_n1 ? dst8.scale : nullptr, c.stream);
    }
  }
}

template <bool IsInt4, class LaunchAttn>
void run_transformer_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                           void* buf_cur, void* buf_alt, int rows, int ff_cap, const float* next_n1,
                           std::size_t attn_ws_bytes, LaunchAttn&& launch_attn) {
  const auto cur = coded_view(IsInt4, buf_cur, rows, k_dec_dim, k_w4_group);
  const auto alt = coded_view(IsInt4, buf_alt, rows, k_dec_dim, k_w4_group);
  if constexpr (IsInt4) {
    const auto out4 = coded_view(true, buf_cur, rows, k_dec_dim, k_w4_out_group);
    {
      auto attn_scope = c.scope();
      auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
      auto attn_ws = c.alloc_ws(attn_ws_bytes);
      lw.qkv.forward_coded(c, cur, qkv);
      launch_attn(qkv, attn_ws, out4, nn::Tensor<__nv_bfloat16>{});
    }
    run_layer_int4_tail(c, l, sw, lw, x_buf, cur, out4, alt, rows, ff_cap, next_n1);
  } else {
    {
      auto attn_scope = c.scope();
      auto attn_out = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
      {
        auto qkv_scope = c.scope();
        auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
        auto attn_ws = c.alloc_ws(attn_ws_bytes);
        lw.qkv.forward_coded(c, cur, qkv);
        launch_attn(qkv, attn_ws, nn::CodedTensor{}, attn_out);
      }
      auto out_y = lw.out(c, attn_out);
      if (!c.is_measuring()) {
        const std::size_t vec_off = std::size_t(l) * k_dec_dim;
        launch_add_scaled_norm_quant(rows, x_buf.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                     static_cast<std::int8_t*>(cur.codes), cur.scale, c.stream);
      }
    }
    run_layer_int8_mlp(c, l, sw, lw, x_buf, cur, alt, rows, ff_cap, next_n1);
  }
}

template <bool IsInt4>
void run_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, const PersistentDecode& pers,
               nn::Tensor<__half> x_buf, void* buf_cur, void* buf_alt, int B, int ff_slice, int rows_per_tile,
               int total_rows, int attn_batch, bool is_bf16_attn) {
  const float* next_n1 = (l + 1 < k_dec_layers && sw.norm1) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const int ab = (attn_batch > 0) ? std::min(attn_batch, B) : B;
  run_transformer_layer<IsInt4>(
      c, l, sw, lw, x_buf, buf_cur, buf_alt, total_rows, std::min(ff_slice, B) * rows_per_tile, next_n1,
      is_bf16_attn ? 0 : dec_attn_workspace_bytes(ab, rows_per_tile),
      [&](nn::Tensor<__nv_bfloat16> qkv, nn::Workspace attn_ws, const nn::CodedTensor& out4,
          nn::Tensor<__nv_bfloat16> attn_out) {
        if (c.is_measuring()) return;
        if constexpr (IsInt4) {
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_quant(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                    static_cast<std::uint8_t*>(out4.codes) + std::size_t(r0) * (k_dec_dim / 2),
                                    out4.group_scale + r0, out4.scale_stride, c.stream);
          }
        } else if (is_bf16_attn) {
          flash::Args a = nn::interleaved_qkv(qkv, attn_out, k_dec_heads, k_dec_head_dim,
                                              pers.buf_rope, k_dec_rope_pairs);
          a.norm = flash::Norm::rms;
          a.eps = k_dec_eps;
          a.segments = pers.buf_segs;
          a.segment_count = B;
          nn::attend(c, a);
        } else {
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_bf16(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                   attn_out.row(r0), c.stream);
          }
        }
      });
}

void embed_norm0_quant(bool is_int4, const float* dev_z, int B, int T, int H_lat, int W_lat,
                       bool apply_post_quant, const StaticWeights& sw, int total_rows, __half* x_out, void* coded_buf,
                       cudaStream_t stream) {
  const auto c0 = coded_view(is_int4, coded_buf, total_rows, k_dec_dim, k_w4_group);
  if (is_int4) {
    launch_embed_norm0_quant_int4(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x_out,
                                  static_cast<std::uint8_t*>(c0.codes), c0.group_scale, c0.scale_stride, stream);
  } else {
    launch_embed_norm0_quant(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x_out,
                             static_cast<std::int8_t*>(c0.codes), c0.scale, stream);
  }
}

struct AcquiredSlot {
  Ring::Guard lease;
  std::byte* ptr = nullptr;
};

AcquiredSlot acquire_layer_slot(Ring* ring, const gpu::Event* layer_ready, std::byte* dev_layers,
                                std::size_t slot_bytes, int l, int piece, bool wait_ready, cudaStream_t stream) {
  if (wait_ready && layer_ready) layer_ready[l].wait_on(stream);
  Ring::Guard lease = ring ? ring->lease(piece) : Ring::Guard{};
  std::byte* ptr = dev_layers ? (dev_layers + std::size_t(l) * slot_bytes) : const_cast<std::byte*>(lease.ptr);
  return {std::move(lease), ptr};
}

void run_vit_batch(nn::Ctx& c, Ring* ring, const gpu::Event* layer_ready, DecodePrecision precision, int pass_idx,
                   const PersistentDecode& pers, std::size_t static_bytes, std::size_t slot_bytes, int B, int ff_slice,
                   int attn_batch, int T, int H_lat, int W_lat, bool apply_post_quant, int kept_count,
                   __half* out_tiles_fp16, DecodeTap* tap) {
  const bool is_fp16 = (precision == DecodePrecision::fp16);
  const bool is_int4 = (precision == DecodePrecision::int4);
  const bool is_flash = uses_flash_attn(precision);
  const int num_patches = T * H_lat * W_lat, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int total_rows = B * rows_per_tile;
  const int ff_cap = std::min(ff_slice, B) * rows_per_tile;
  StaticWeights sw{};
  if (!c.is_measuring()) {
    launch_build_rope(is_flash ? B : 1, T, H_lat, W_lat, pers.buf_rope, pers.buf_segs, c.stream);
    Bump sb = Bump::over(pers.dev_static, static_bytes);
    sw = carve_video_static(sb);
  }

  auto batch_scope = c.scope();
  auto x = c.alloc<__half>(total_rows, k_dec_dim);

  {
    auto layers_scope = c.scope();
    const std::size_t coded_b = is_fp16 ? 0 : coded_bytes(is_int4, total_rows, k_dec_dim, k_w4_out_group);
    auto coded_a = coded_b > 0 ? c.alloc_ws(coded_b) : nn::Workspace{};
    auto coded_b_ws = is_int4 ? c.alloc_ws(coded_b) : coded_a;
    void *buf_cur = coded_a.data, *buf_alt = coded_b_ws.data;

    auto run_one = [&](int l, Bump& lb, void* cur, void* alt) {
      if (is_fp16)
        run_layer_fp16(c, l, sw, VitFp16Layer::carve(lb, k_dec_dim, k_dec_ff_dim), pers, x, B, ff_cap);
      else if (is_int4)
        run_layer<true>(c, l, sw, Layer::carve(lb, true), pers, x, cur, alt, B, ff_slice, rows_per_tile, total_rows,
                        attn_batch, false);
      else
        run_layer<false>(c, l, sw, Layer::carve(lb, false), pers, x, cur, alt, B, ff_slice, rows_per_tile, total_rows,
                         attn_batch, is_flash);
    };

    if (c.is_measuring()) {
      Bump lb = Bump::measure();
      run_one(0, lb, nullptr, nullptr);
    } else {
      if (is_fp16)
        launch_embed_fp16(pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x.data, c.stream);
      else
        embed_norm0_quant(is_int4, pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, total_rows, x.data, buf_cur,
                          c.stream);

      std::vector<__half> tap_row_h;
      if (tap) {
        tap->blocks.resize(std::size_t(k_dec_layers) * rows_per_tile * k_dec_dim);
        tap_row_h.resize(std::size_t(rows_per_tile) * k_dec_dim);
      }

      gpu::PaceWindow pace_window;
      for (int l = 0; l < k_dec_layers; ++l) {
        {
          auto acq = acquire_layer_slot(ring, layer_ready, pers.dev_layers, slot_bytes, l,
                                        pass_idx * k_dec_layers + l, pass_idx == 0, c.stream);
          Bump lb = Bump::over(acq.ptr, slot_bytes);
          run_one(l, lb, buf_cur, buf_alt);
        }
        gpu::pace(c.stream);

        std::swap(buf_cur, buf_alt);

        if (tap) {
          CUDA_CHECK(cudaMemcpyAsync(tap_row_h.data(), x.data, tap_row_h.size() * sizeof(__half),
                                     cudaMemcpyDeviceToHost, c.stream));
          gpu::sync_diagnostic(c.stream);
          float* dst = tap->blocks.data() + std::size_t(l) * rows_per_tile * k_dec_dim;
          for (std::size_t i = 0; i < tap_row_h.size(); ++i) dst[i] = __half2float(tap_row_h[i]);
        }
      }
    }
  }

  const nn::LayerNorm<__half, float> norm_out{sw.norm_out_w, sw.norm_out_b, k_dec_eps};
  if (tap) {
    auto buf_proj = c.alloc<float>(num_patches, k_dec_proj_out_dim);
    {
      auto ln_scope = c.scope();
      auto buf_ln = norm_out(c, x.slice(0, num_patches));
      proj_out(c, buf_ln, sw.proj_out_w, buf_proj, pers.dev_blas_ws);
    }
    auto dev_px = c.alloc<float>(k_rgb_channels * (T * k_vae_ratio_t) * (H_lat * k_vae_ratio), W_lat * k_vae_ratio);
    if (!c.is_measuring()) {
      launch_unpatchify_tile_f32(buf_proj.data, sw.proj_out_b, T, H_lat, W_lat, dev_px.data, c.stream);
      tap->pixels.resize(dev_px.numel());
      CUDA_CHECK(cudaMemcpyAsync(tap->pixels.data(), dev_px.data, dev_px.bytes(), cudaMemcpyDeviceToHost, c.stream));
      gpu::sync_diagnostic(c.stream);
    }
    return;
  }

  auto buf_ln = c.alloc<__half>(B * num_patches, k_dec_dim);
  for (int bi = 0; bi < B; ++bi)
    norm_out.forward(c, x.slice(bi * rows_per_tile, num_patches), buf_ln.slice(bi * num_patches, num_patches));
  const int slice_tiles = std::min(ff_slice, B);
  auto buf_proj = c.alloc<float>(slice_tiles * num_patches, k_dec_proj_out_dim);
  const std::size_t tile_px_elems =
      std::size_t(kept_count) * k_rgb_channels * (H_lat * k_vae_ratio) * (W_lat * k_vae_ratio);
  for (int t0 = 0; t0 < B; t0 += slice_tiles) {
    const int nt = std::min(slice_tiles, B - t0);
    proj_out(c, buf_ln.slice(t0 * num_patches, nt * num_patches), sw.proj_out_w,
             buf_proj.slice(0, nt * num_patches), pers.dev_blas_ws);
    if (!c.is_measuring()) {
      launch_unpatchify_kept(buf_proj.data, sw.proj_out_b, pers.dev_kept, kept_count, nt, T, H_lat, W_lat,
                             out_tiles_fp16 + std::size_t(t0) * tile_px_elems, c.stream);
    }
  }
}

std::size_t measure_decode(const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes, bool resident,
                           DecodePrecision precision, bool need_f32) {
  nn::Ctx c = nn::Ctx::measure();
  const PersistentDecode pers =
      carve_persistent(c, p, static_bytes, slot_bytes, resident, uses_flash_attn(precision));
  DecodeTap dummy_tap;
  auto measure_emit = [&] {
    auto emit_scope = c.scope();
    c.alloc<std::uint8_t>(k_clip_length * p.H, p.W * k_rgb_channels);
    if (need_f32) c.alloc<float>(k_clip_length * p.H, p.W * k_rgb_channels);
  };
  auto run_vit = [&] {
    run_vit_batch(c, nullptr, nullptr, precision, 0, pers, static_bytes, slot_bytes, p.B_max, p.ff_slice, p.attn_batch,
                  p.T_chunk, p.th_lat, p.tw_lat, !p.single_tile, p.kept_max, nullptr,
                  p.single_tile ? &dummy_tap : nullptr);
  };
  if (!p.single_tile && p.blend_per_batch) {
    auto blend_scope = c.scope();
    carve_blend_buffers(c, p);
    run_vit();
    measure_emit();
  } else {
    run_vit();
    if (!p.single_tile) { auto blend_scope = c.scope(); carve_blend_buffers(c, p); measure_emit(); }
  }
  return c.total_bytes();
}

struct DecodeChoice {
  DecodePlan plan;
  bool resident = true;
  std::size_t bytes = 0;
};

std::size_t usable_decode_budget(std::size_t vram_budget, std::size_t owned_bytes = 0) {
  std::optional<std::size_t> live_usable;
  if (cuda::try_device_vram_info()) live_usable = vram::usable_bytes(-1, owned_bytes, vram_budget);
  return resolve_decode_budget(vram_budget, live_usable);
}

DecodeChoice select_decode_choice(int t, int h_lat, int w_lat, std::size_t static_bytes, std::size_t slot_bytes,
                                  DecodePrecision precision, std::size_t limit_bytes, bool need_f32) {
  const bool is_int4 = (precision == DecodePrecision::int4);
  const bool is_fp16 = (precision == DecodePrecision::fp16);
  const int def_ff = is_fp16 ? k_fp16_ff_tile_slice : k_ff_tile_slice;
  const DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, def_ff);
  const std::size_t full_bytes = measure_decode(full, static_bytes, slot_bytes, true, precision, need_f32);
  if (full_bytes <= limit_bytes) return {full, true, full_bytes};

  std::vector<DecodeChoice> choices;
  std::vector<vram::Option> opts;
  auto add_cfg = [&](bool resident, int b_lim, int ff_lim, bool blend_per_batch) {
    const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, blend_per_batch);
    const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, precision, need_f32);
    opts.push_back({.workspace_bytes = bytes, .extra_ms = double(opts.size())});
    choices.push_back({p, resident, bytes});
  };
  for (int b_cand : {full.B_max, 8, 4}) {
    if (b_cand > full.B_max) continue;
    add_cfg(true, b_cand, def_ff, false);
  }
  for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
    if (b_cand > full.B_max) continue;
    const int ff_lim = (!is_int4 && b_cand > 4) ? 4 : def_ff;
    add_cfg(false, b_cand, ff_lim, false);
    if (ff_lim > 4) add_cfg(false, b_cand, 4, false);
    if (is_fp16 && b_cand > 1 && b_cand <= 4 && ff_lim > 1) add_cfg(false, b_cand, 1, false);
  }
  if (full.total_tiles > 1) {
    for (int b_cand : {2, 1}) {
      if (b_cand > full.B_max) continue;
      add_cfg(false, b_cand, 1, true);
    }
  } else {
    add_cfg(false, 1, 1, false);
  }
  const vram::Pick picked = vram::pick(limit_bytes, {}, opts, 22.0, 1.0);
  return choices[picked.index >= 0 ? std::size_t(picked.index) : (choices.size() - 1)];
}

class D2hStager {
 public:
  D2hStager(std::byte* pinned_base, std::size_t total_bytes, bool is_pinned)
      : base_(is_pinned ? pinned_base : nullptr), half_bytes_(is_pinned ? (total_bytes / 2) : 0) {
    if (base_)
      for (auto& slot : slots_) slot.ev = gpu::Event::create();
  }
  D2hStager(const D2hStager&) = delete;
  D2hStager& operator=(const D2hStager&) = delete;

  void copy_async(std::uint8_t* dst, const std::uint8_t* dev_src, std::size_t bytes, cudaStream_t stream) {
    if (!base_ || half_bytes_ == 0) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
      return;
    }
    for (std::size_t off = 0; off < bytes; off += half_bytes_) {
      const std::size_t chunk = std::min(half_bytes_, bytes - off);
      flush(slot_);
      std::byte* stage = base_ + std::size_t(slot_) * half_bytes_;
      CUDA_CHECK(cudaMemcpyAsync(stage, dev_src + off, chunk, cudaMemcpyDeviceToHost, stream));
      slots_[slot_].ev.record(stream);
      slots_[slot_].dst = dst + off;
      slots_[slot_].src = stage;
      slots_[slot_].bytes = chunk;
      slots_[slot_].active = true;
      slot_ ^= 1;
    }
  }

  void flush_all() { flush(0); flush(1); }
  bool is_pinned() const noexcept { return base_ != nullptr && half_bytes_ > 0; }

 private:
  struct Pending {
    gpu::Event ev{};
    std::uint8_t* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    bool active = false;
  };
  void flush(int idx) {
    if (!slots_[idx].active) return;
    gpu::sync_download(slots_[idx].ev);
    std::memcpy(slots_[idx].dst, slots_[idx].src, slots_[idx].bytes);
    slots_[idx].active = false;
  }
  std::byte* base_ = nullptr;
  std::size_t half_bytes_ = 0;
  Pending slots_[2];
  int slot_ = 0;
};

struct DecodeChunkState {
  const DecodePlan& p;
  const PersistentDecode& pers;
  Ring* ring = nullptr;
  const gpu::Event* layer_ready = nullptr;
  D2hStager& stager;
  std::vector<std::uint8_t>& out_u8;
  std::vector<std::uint8_t>& chunk_u8;
  std::vector<float>* frames_f32 = nullptr;
  Decoder::FrameCallback on_frame = nullptr;
  void* on_frame_ctx = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  int out_f = 0;
  std::vector<float> lat_stage{};
  bool has_prev_overlap = false;
  int pass_idx = 0, write_pos = 0, prev_overlap_frames = 0;

  void ensure_out_u8() {
    if (on_frame != nullptr || !out_u8.empty()) return;
    const std::size_t n = std::size_t(out_f) * p.H * p.W * k_rgb_channels;
    out_u8.resize(n);
    if (frames_f32) frames_f32->resize(n);
  }
};

void emit_decode_frames(nn::Ctx& c, DecodeChunkState& st, const __half* dev_frames, int n_frames) {
  const int copy_f = std::min(n_frames, std::max(0, st.out_f - st.write_pos));
  if (copy_f <= 0) return;
  auto emit_scope = c.scope();
  auto dev_out_u8 = c.alloc<std::uint8_t>(copy_f * st.p.H, st.p.W * k_rgb_channels);
  auto dev_out_f32 = st.frames_f32 ? c.alloc<float>(copy_f * st.p.H, st.p.W * k_rgb_channels) : nn::Tensor<float>{};
  launch_finalize_frames(dev_frames, copy_f, st.p.H, st.p.W, dev_out_u8.data, dev_out_f32.data, c.stream);
  if (st.on_frame != nullptr) {
    const std::size_t frame_bytes = std::size_t(st.p.H) * st.p.W * k_rgb_channels;
    if (st.chunk_u8.size() < dev_out_u8.bytes()) st.chunk_u8.resize(dev_out_u8.bytes());
    st.stager.copy_async(st.chunk_u8.data(), dev_out_u8.data, dev_out_u8.bytes(), c.stream);
    st.stager.flush_all();
    if (!st.stager.is_pinned()) gpu::sync_download(c.stream);
    for (int fi = 0; fi < copy_f; ++fi) {
      throw_if_cancelled(st.cancel);
      st.on_frame(st.on_frame_ctx, st.chunk_u8.data() + std::size_t(fi) * frame_bytes, st.write_pos + fi);
    }
    st.write_pos += copy_f;
    return;
  }
  st.ensure_out_u8();
  const std::size_t byte_off = std::size_t(st.write_pos) * st.p.H * st.p.W * k_rgb_channels;
  st.stager.copy_async(st.out_u8.data() + byte_off, dev_out_u8.data, dev_out_u8.bytes(), c.stream);
  if (st.frames_f32 && !st.frames_f32->empty()) {
    CUDA_CHECK(cudaMemcpyAsync(st.frames_f32->data() + byte_off, dev_out_f32.data, dev_out_f32.bytes(),
                               cudaMemcpyDeviceToHost, c.stream));
  }
  st.write_pos += copy_f;
}

}

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream) {
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const std::size_t tile_elems = std::size_t(fc) * th * tw;
  for (int bi = 0; bi < batch_tiles; ++bi) {
    const int t_idx = first_tile + bi, i = t_idx / nx, j = t_idx % nx;
    if (j == 0) out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0, oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0, ox_next = j < nx - 1 ? tx.overlap[j] : 0;
    const int keep_h = th - oy_next, keep_w = tw - ox_next;
    __half* tile = tiles_px + std::size_t(bi) * tile_elems;
    if (i > 0) launch_blend_strip_y(strip, tile, fc, th, tw, oy_prev, W, tx.start[j], stream);
    if (j > 0) launch_blend_left_x(left, tile, fc, th, tw, ox_prev, stream);
    if (j < nx - 1) launch_copy_rect(tile, th, tw, 0, keep_w, left, th, ox_next, 0, 0, fc, th, ox_next, stream);
    if (i < ny - 1)
      launch_copy_rect(tile, th, tw, keep_h, 0, new_strip, oy_next, W, 0, out_x, fc, oy_next, keep_w, stream);
    launch_copy_rect(tile, th, tw, 0, 0, canvas, H, W, out_y, out_x, fc, keep_h, keep_w, stream);
    out_x += keep_w;
    if (j == nx - 1) { std::swap(strip, new_strip); out_y += keep_h; }
  }
}

struct Decoder::Impl {
  DecodePrecision precision = DecodePrecision::int8;
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = static_weights_bytes(), slot_bytes = 0;
  std::array<float, k_latent_channels> latents_mean{}, latents_std{};
  std::unique_ptr<Pinned> static_buf;
  LayerTable layers;
  mutable std::unique_ptr<Pinned> pinned_io;
  mutable PinnedUploader uploader;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("vae_dec_uploader", k_upload_slot_bytes, threads) {}

  void ensure_gpu_ready(bool resident, std::size_t min_io_bytes = k_pinned_io_bytes) {
    const std::size_t headroom = os::host_pin_headroom_bytes();
    const std::size_t want_io =
        std::clamp(round_up(min_io_bytes, std::size_t(8192)), k_pinned_io_bytes, k_max_pinned_io_bytes);
    if (!pinned_io || pinned_io->size() < want_io) {
      pinned_io.reset();
      pinned_io = try_pin(want_io, headroom);
      if (want_io > k_pinned_io_bytes && (!pinned_io || !pinned_io->is_pinned()))
        pinned_io = try_pin(k_pinned_io_bytes, headroom);
      if (pinned_io && !pinned_io->is_pinned()) pinned_io.reset();
    }
    if (!resident) (void)layers.pin(headroom, "vae_dec_pin");
  }

  void upload_decode_inputs(const DecodePlan& p, const PersistentDecode& pers, bool resident, gpu::Stream& copy_stream,
                            gpu::Event& start_ev, std::array<gpu::Event, k_dec_layers>& layer_ready,
                            cudaStream_t stream) const {
    uploader.upload(pers.dev_static, static_buf->data(), static_bytes, stream);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_mean, latents_mean.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_std, latents_std.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    std::vector<int> tile_yx_host(std::size_t(p.total_tiles) * 2);
    for (int ti = 0; ti < p.ny; ++ti)
      for (int tj = 0; tj < p.nx; ++tj) {
        tile_yx_host[(ti * p.nx + tj) * 2] = p.ty.start[ti] / k_vae_ratio;
        tile_yx_host[(ti * p.nx + tj) * 2 + 1] = p.tx.start[tj] / k_vae_ratio;
      }
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_tile_yx, tile_yx_host.data(), tile_yx_host.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    if (!resident) return;
    copy_stream = gpu::Stream::create(true, true);
    start_ev = gpu::Event::create();
    start_ev.record(stream);
    start_ev.wait_on(copy_stream);
    for (int l = 0; l < k_dec_layers; ++l) {
      layer_ready[l] = gpu::Event::create();
      uploader.upload(pers.dev_layers + std::size_t(l) * slot_bytes, layers.source(l), copy_stream);
      layer_ready[l].record(copy_stream);
    }
  }

  void emit_chunk_temporal(nn::Ctx& c, DecodeChunkState& st, int ch, const __half* canvas, int part0_len,
                           int part1_len) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    const std::size_t frame_elems = std::size_t(k_rgb_channels) * p.H * p.W;
    if (p.still) { emit_decode_frames(c, st, canvas, 1); return; }
    if (part0_len > 0) {
      if (st.has_prev_overlap) {
        launch_blend_temporal(pers.dev_prev_overlap, const_cast<__half*>(canvas),
                              std::min({st.prev_overlap_frames, part0_len, k_frame_overlap}), int(frame_elems),
                              c.stream);
        st.has_prev_overlap = false;
      }
      emit_decode_frames(c, st, canvas, part0_len);
    }
    if (part1_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(pers.dev_prev_overlap, canvas + std::size_t(part0_len) * frame_elems,
                                 std::size_t(part1_len) * frame_elems * sizeof(__half), cudaMemcpyDeviceToDevice,
                                 c.stream));
      st.has_prev_overlap = true;
      st.prev_overlap_frames = part1_len;
    }
    if (ch == p.num_chunks - 1 && st.has_prev_overlap) {
      emit_decode_frames(c, st, pers.dev_prev_overlap, st.prev_overlap_frames);
      st.has_prev_overlap = false;
    }
  }

  void run_decode_chunk(nn::Ctx& c, DecodeChunkState& st, int ch, const float* latent, int t, int h_lat,
                        int w_lat) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    int kept_host[32], kept_count = 0, t0_lat = 0, ct = p.T_chunk, part0_len = 1, part1_len = 0;
    if (p.still) {
      kept_host[kept_count++] = k_frame_pre_padding;
    } else {
      const ChunkFrames cf = chunk_frames(ch, p.z_t);
      t0_lat = cf.t0_lat;
      ct = cf.t1_lat - cf.t0_lat;
      part0_len = cf.part0;
      part1_len = cf.part1;
      for (int k = 0; k < cf.part0; ++k) kept_host[kept_count++] = k_frame_pre_padding + k;
      for (int k = 0; k < cf.part1; ++k) kept_host[kept_count++] = k_chunk_dec + k_frame_pre_padding + k;
    }

    const std::size_t lat_hw = std::size_t(h_lat) * w_lat;
    const int t_start = std::min(t0_lat, t - 1), t_slice = std::min(ct, t - t_start);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_kept, kept_host, std::size_t(kept_count) * sizeof(int),
                               cudaMemcpyHostToDevice, c.stream));
    const std::size_t slice_elems = std::size_t(t_slice) * lat_hw;
    st.lat_stage.resize(std::size_t(k_latent_channels) * slice_elems);
    for (int ch_c = 0; ch_c < k_latent_channels; ++ch_c) {
      std::memcpy(st.lat_stage.data() + std::size_t(ch_c) * slice_elems,
                  latent + (std::size_t(ch_c) * t + t_start) * lat_hw, slice_elems * sizeof(float));
    }
    uploader.upload(pers.dev_latent, st.lat_stage.data(), st.lat_stage.size() * sizeof(float), c.stream);

    const std::size_t tile_px_elems = std::size_t(kept_count) * k_rgb_channels * p.th * p.tw;
    auto blend_scope = c.scope();
    BlendBuffers bb = p.blend_per_batch ? carve_blend_buffers(c, p) : BlendBuffers{};
    __half *strip = bb.strip_a.data, *new_strip = bb.strip_b.data;
    int out_y = 0, out_x = 0;
    for (int tg = 0; tg < p.total_tiles; tg += p.B_max, ++st.pass_idx) {
      const int B = std::min(p.B_max, p.total_tiles - tg);
      launch_denorm_pack_tiles(pers.dev_latent, pers.dev_mean, pers.dev_std, pers.dev_tile_yx + tg * 2, B, t_slice, 0,
                               ct, h_lat, w_lat, p.th_lat, p.tw_lat, pers.dev_z, c.stream);
      __half* tile_out = pers.dev_tiles_px + (p.blend_per_batch ? 0 : std::size_t(tg) * tile_px_elems);
      run_vit_batch(c, st.ring, st.layer_ready, precision, st.pass_idx, pers, static_bytes, slot_bytes, B, p.ff_slice,
                    p.attn_batch, ct, p.th_lat, p.tw_lat, true, kept_count, tile_out, nullptr);
      if (p.blend_per_batch)
        blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels, bb.canvas.data, bb.left.data,
                       strip, new_strip, out_y, out_x, tile_out, tg, B, c.stream);
    }
    if (ch == 0) st.ensure_out_u8();
    if (!p.blend_per_batch) {
      bb = carve_blend_buffers(c, p);
      strip = bb.strip_a.data;
      new_strip = bb.strip_b.data;
      blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels, bb.canvas.data, bb.left.data,
                     strip, new_strip, out_y, out_x, pers.dev_tiles_px, 0, p.total_tiles, c.stream);
    }
    emit_chunk_temporal(c, st, ch, bb.canvas.data, part0_len, part1_len);
  }

  bool populate_host(const std::filesystem::path& checkpoint, DecodePrecision prec,
                     const std::atomic<bool>* cancel, const std::filesystem::path& spill_dir) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;
    precision = prec;
    const bool is_fp16 = (precision == DecodePrecision::fp16);
    const bool is_int4 = (precision == DecodePrecision::int4);
    const Safetensors st(checkpoint);
    const TensorView& probe_w = st.at("decoder.transformer_blocks.0.attn.to_qkv.weight");
    const bool ckpt_is_float = Decoder::is_float_checkpoint(st);
    if (is_fp16 && !ckpt_is_float) {
      if (probe_w.dtype == Dtype::i8)
        throw std::runtime_error(checkpoint.string() +
                                 ": quantized video VAE checkpoint cannot run with --quant vae-video-dec=fp16; "
                                 "pass minimax_h3_video_vae_fp16.safetensors or --quant vae-video-dec=int8");
      throw std::runtime_error(checkpoint.string() +
                               ": unsupported video VAE checkpoint weight dtype for --quant vae-video-dec=fp16 "
                               "(expected F16, BF16, or F32)");
    }
    if (!is_fp16 && probe_w.dtype != Dtype::i8) {
      if (ckpt_is_float)
        throw std::runtime_error(checkpoint.string() +
                                 ": floating-point video VAE checkpoint requires --quant vae-video-dec=fp16 "
                                 "(or pass minimax_h3_video_vae_int8_convrot.safetensors for int8)");
      throw std::runtime_error(checkpoint.string() +
                               ": unsupported video VAE checkpoint weight dtype (expected I8 for quantized decode)");
    }

    slot_bytes = layer_slot_bytes(precision);
    static_buf = Pinned::unpinned(static_bytes);
    layers = LayerTable::open(slot_bytes, k_dec_layers, spill_dir);

    std::vector<HostCopy> batch;
    batch.reserve(96);
    queue_or_convert(st, "latents_mean", {k_latent_channels}, latents_mean.data(), batch);
    queue_or_convert(st, "latents_std", {k_latent_channels}, latents_std.data(), batch);

    Bump sb = Bump::over(static_buf->data(), static_bytes);
    const StaticWeights sw = carve_video_static(sb);
    queue_or_convert(st, "post_quant_conv.weight", {k_latent_channels, k_latent_channels, 1, 1, 1}, sw.post_q_w, batch);
    queue_or_convert(st, "post_quant_conv.bias", {k_latent_channels}, sw.post_q_b, batch);
    std::vector<float> tmp_emb(std::size_t(k_dec_dim) * k_latent_channels);
    queue_or_convert(st, "decoder.x_embedder.weight", {k_dec_dim, k_latent_channels}, tmp_emb.data(), batch);
    queue_or_convert(st, "decoder.x_embedder.bias", {k_dec_dim}, sw.x_emb_b, batch);
    queue_or_convert(st, "decoder.register_tokens", {1, k_dec_reg_tokens, k_dec_dim}, sw.reg_tokens, batch);
    queue_or_convert(st, "decoder.norm_out.weight", {k_dec_dim}, sw.norm_out_w, batch);
    queue_or_convert(st, "decoder.norm_out.bias", {k_dec_dim}, sw.norm_out_b, batch);
    queue_or_convert(st, "decoder.proj_out.weight", {k_dec_proj_out_dim, k_dec_dim}, sw.proj_out_w, batch);
    queue_or_convert(st, "decoder.proj_out.bias", {k_dec_proj_out_dim}, sw.proj_out_b, batch);
    if (!batch.empty()) {
      uploader.read_host_batch(batch);
      batch.clear();
    }
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];

    std::unique_ptr<W4WeightConverter> w4_conv;
    if (is_int4) w4_conv = std::make_unique<W4WeightConverter>();

    for (int l = 0; l < k_dec_layers; ++l) {
      if (cancelled()) return false;
      const std::string p = "decoder.transformer_blocks." + std::to_string(l);
      queue_or_convert(st, p + ".norm1.weight", {k_dec_dim}, sw.norm1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".norm2.weight", {k_dec_dim}, sw.norm2 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale1", {k_dec_dim}, sw.scale1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale2", {k_dec_dim}, sw.scale2 + std::size_t(l) * k_dec_dim, batch);

      Bump lb = Bump::over(layers.stage(l), slot_bytes);
      if (is_fp16) {
        const VitFp16Layer lw = VitFp16Layer::carve(lb, k_dec_dim, k_dec_ff_dim);
        queue_or_convert(st, p + ".attn.to_qkv.weight", {k_dec_qkv_dim, k_dec_dim}, lw.qkv_w, batch);
        queue_or_convert(st, p + ".attn.to_qkv.bias", {k_dec_qkv_dim}, lw.qkv_b, batch);
        queue_or_convert(st, p + ".attn.to_out.weight", {k_dec_dim, k_dec_dim}, lw.out_w, batch);
        queue_or_convert(st, p + ".attn.to_out.bias", {k_dec_dim}, lw.out_b, batch);
        queue_or_convert(st, p + ".ff.w1.weight", {k_dec_ff_w1_dim, k_dec_dim}, lw.w1_w, batch);
        queue_or_convert(st, p + ".ff.w1.bias", {k_dec_ff_w1_dim}, lw.w1_b, batch);
        queue_or_convert(st, p + ".ff.w2.weight", {k_dec_dim, k_dec_ff_dim}, lw.w2_w, batch);
        queue_or_convert(st, p + ".ff.w2.bias", {k_dec_dim}, lw.w2_b, batch);
      } else {
        const Layer lw = Layer::carve(lb, is_int4);
        auto load_lin = [&](const char* sub, const nn::Linear& lin) {
          const linear::Weight& w = lin.w;
          const std::string key = p + sub;
          queue_or_convert(st, key + ".bias", {w.rows}, const_cast<__nv_bfloat16*>(w.bias), batch);
          if (w4_conv) {
            w4_conv->load(st, key, w, uploader);
          } else {
            const TensorView& wv = expect_tensor(st, key + ".weight", Dtype::i8, {w.rows, w.cols});
            const TensorView& sv = expect_scale_float(st, key + ".weight_scale", w.rows);
            batch.push_back({w.codes, st.slice(wv)});
            if (sv.dtype == Dtype::f32) batch.push_back({w.scale, st.slice(sv)});
            else read_into(st, key + ".weight_scale", w.scale, static_cast<std::size_t>(w.rows));
          }
        };
        load_lin(".attn.to_qkv", lw.qkv);
        load_lin(".attn.to_out", lw.out);
        load_lin(".ff.w1", lw.w1);
        load_lin(".ff.w2", lw.w2);
      }
      if (!batch.empty() && (layers.spilled() || (l + 1) % 4 == 0 || l + 1 == k_dec_layers)) {
        uploader.read_host_batch(batch);
        batch.clear();
      }
      layers.commit(l);
    }
    st.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
    return !cancelled();
  }
  void decode_impl(const float* latent, int t, int h_lat, int w_lat, void* scratch, std::size_t scratch_bytes,
                   cudaStream_t stream, std::vector<std::uint8_t>& out_u8, std::vector<float>* frames_f32,
                   Decoder::FrameCallback on_frame, void* on_frame_ctx, const std::atomic<bool>* cancel) const {
    const bool need_f32 = (frames_f32 != nullptr);
    const std::size_t limit_bytes =
        std::min(scratch_bytes, usable_decode_budget(vram_budget_bytes, scratch_bytes));
    DecodeChoice choice =
        select_decode_choice(t, h_lat, w_lat, static_bytes, slot_bytes, precision, limit_bytes, need_f32);
    const DecodePlan& p = choice.plan;
    const bool resident = choice.resident;
    const std::size_t chunk_u8_bytes = std::size_t(p.still ? 1 : k_chunk_dec) * p.H * p.W * k_rgb_channels;
    const_cast<Impl*>(this)->ensure_gpu_ready(resident, chunk_u8_bytes * 2);
    Pinned::UnpinGuard unpin_guard(!resident ? layers.ram() : nullptr);

    nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
    const PersistentDecode pers =
        carve_persistent(c, p, static_bytes, slot_bytes, resident, uses_flash_attn(precision));

    gpu::Event start_ev;
    std::array<gpu::Event, k_dec_layers> layer_ready;
    gpu::Stream copy_stream;
    std::vector<std::uint8_t> chunk_u8;
    Pieces ring_pieces;
    std::unique_ptr<Ring> ring;
    D2hStager stager(pinned_io ? pinned_io->data() : nullptr, pinned_io ? pinned_io->size() : 0,
                     pinned_io && pinned_io->is_pinned());
    PinnedUploader::DrainGuard drain_guard(uploader, &copy_stream);
    gpu::StreamSyncGuard stream_guard{stream};

    upload_decode_inputs(p, pers, resident, copy_stream, start_ev, layer_ready, stream);
    if (!resident) {
      ring_pieces = layers.pieces(p.num_chunks * p.tile_groups);
      ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &uploader);
    }
    DecodeChunkState state{.p = p, .pers = pers, .ring = ring.get(),
                           .layer_ready = resident ? layer_ready.data() : nullptr,
                           .stager = stager, .out_u8 = out_u8, .chunk_u8 = chunk_u8,
                           .frames_f32 = frames_f32, .on_frame = on_frame, .on_frame_ctx = on_frame_ctx,
                           .cancel = cancel, .out_f = Decoder::output_frames(t)};
    for (int ch = 0; ch < p.num_chunks; ++ch) {
      throw_if_cancelled(cancel);
      run_decode_chunk(c, state, ch, latent, t, h_lat, w_lat);
    }

    stager.flush_all();
    gpu::sync_download(stream);
    if (copy_stream) gpu::sync_download(copy_stream);
    uploader.drain();
    stream_guard.dismiss();
  }
};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

std::unique_ptr<Decoder> Decoder::load(const std::filesystem::path& checkpoint, DecodePrecision precision, int threads,
                                       const std::atomic<bool>* cancel, const std::filesystem::path& spill_dir) {
  if (cancel && precision == DecodePrecision::int4)
    throw std::invalid_argument("vae::Decoder::load: int4 conversion requires GPU");
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  if (!impl->populate_host(checkpoint, precision, cancel, spill_dir)) return nullptr;
  return std::unique_ptr<Decoder>(new Decoder(std::move(impl)));
}

Decoder::~Decoder() = default;

void Decoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void Decoder::release_gpu() const noexcept {
  impl_->uploader.release_gpu();
  impl_->pinned_io.reset();
}

bool Decoder::is_float_checkpoint(const Safetensors& st) noexcept {
  constexpr std::string_view k_probe_key = "decoder.transformer_blocks.0.attn.to_qkv.weight";
  if (!st.has(k_probe_key)) return false;
  const Dtype dt = st.at(k_probe_key).dtype;
  return dt == Dtype::f16 || dt == Dtype::bf16 || dt == Dtype::f32;
}

int Decoder::output_frames(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("vae decoder: latent_t must be positive");
  if (latent_t == 1) return 1;
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = chunk_frames(ch, z_len);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad);
}

std::size_t Decoder::chunk_host_bytes(int latent_t, int h_lat, int w_lat) noexcept {
  if (latent_t <= 0 || h_lat <= 0 || w_lat <= 0) return 0;
  const int chunk_f = latent_t == 1 ? 1 : std::min(output_frames(latent_t), k_chunk_dec);
  return std::size_t(chunk_f) * std::size_t(h_lat * k_vae_ratio) * std::size_t(w_lat * k_vae_ratio) * k_rgb_channels;
}

std::size_t Decoder::host_bytes(DecodePrecision precision) noexcept {
  return static_weights_bytes() + LayerTable::ram_bytes(layer_slot_bytes(precision), k_dec_layers);
}

std::size_t resolve_decode_budget(std::size_t vram_budget,
                                  std::optional<std::size_t> live_usable_bytes) noexcept {
  if (live_usable_bytes) return *live_usable_bytes;
  return vram_budget == 0 ? std::numeric_limits<std::size_t>::max() : vram::budget_from_raw(vram_budget);
}

std::size_t Decoder::scratch_bytes_for_limit(int t, int h, int w, DecodePrecision precision, std::size_t limit_bytes) {
  return select_decode_choice(t, h, w, static_weights_bytes(), layer_slot_bytes(precision), precision, limit_bytes,
                              false)
      .bytes;
}

std::size_t Decoder::scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget,
                                   std::size_t owned_bytes) {
  return scratch_bytes_for_limit(t, h, w, precision, usable_decode_budget(vram_budget, owned_bytes));
}

std::size_t Decoder::scratch_bytes(int t, int h, int w, std::size_t owned_bytes) const {
  return Decoder::scratch_bytes(t, h, w, impl_->precision, impl_->vram_budget_bytes, owned_bytes);
}

DecodeTap Decoder::decode_tile(const float* post_quant_z, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream) const {
  const DecodePlan p = make_decode_plan(t, h, w, true);
  const std::size_t limit_bytes = std::min(scratch_bytes, usable_decode_budget(impl_->vram_budget_bytes, scratch_bytes));
  const bool resident =
      limit_bytes >= measure_decode(p, impl_->static_bytes, impl_->slot_bytes, true, impl_->precision, false);
  impl_->ensure_gpu_ready(resident);
  Pinned::UnpinGuard unpin_guard(!resident ? impl_->layers.ram() : nullptr);
  gpu::StreamSyncGuard stream_guard{stream};
  PinnedUploader::DrainGuard drain_guard(impl_->uploader);
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const PersistentDecode pers = carve_persistent(c, p, impl_->static_bytes, impl_->slot_bytes, resident,
                                                 uses_flash_attn(impl_->precision));

  impl_->uploader.upload(pers.dev_static, impl_->static_buf->data(), impl_->static_bytes, stream);
  if (resident) {
    for (int l = 0; l < k_dec_layers; ++l)
      impl_->uploader.upload(pers.dev_layers + std::size_t(l) * impl_->slot_bytes, impl_->layers.source(l), stream);
  }
  const std::size_t z_bytes = std::size_t(k_latent_channels) * t * h * w * sizeof(float);
  impl_->uploader.upload(pers.dev_z, post_quant_z, z_bytes, stream);

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!resident) {
    ring_pieces = impl_->layers.pieces(1);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &impl_->uploader);
  }
  DecodeTap tap;
  run_vit_batch(c, ring.get(), nullptr, impl_->precision, 0, pers, impl_->static_bytes, impl_->slot_bytes, 1, 1, 1, t, h,
                w, false, 0, nullptr, &tap);
  impl_->uploader.drain();
  stream_guard.dismiss();
  return tap;
}

std::vector<std::uint8_t> Decoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                          std::size_t scratch_bytes, cudaStream_t stream,
                                          std::vector<float>* frames_f32) const {
  std::vector<std::uint8_t> out_u8;
  impl_->decode_impl(latent, t, h_lat, w_lat, scratch, scratch_bytes, stream, out_u8, frames_f32, nullptr, nullptr,
                     nullptr);
  return out_u8;
}

void Decoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch, std::size_t scratch_bytes,
                     cudaStream_t stream, FrameCallback on_frame, void* ctx, const std::atomic<bool>* cancel) const {
  if (!on_frame) throw std::invalid_argument("vae::Decoder::decode: null frame callback");
  std::vector<std::uint8_t> unused_out;
  impl_->decode_impl(latent, t, h_lat, w_lat, scratch, scratch_bytes, stream, unused_out, nullptr, on_frame, ctx,
                     cancel);
}

}
