#include "models/h3/image_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors_cuda.h"
#include "core/spill_file_cuda.h"
#include "models/h3/video_vae_config.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/kernels/image_vae_kernels.h"
#include "models/h3/video_vae.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tela::vae {

namespace {

constexpr int k_img_tile_overlap = 64;
constexpr int k_max_tile_batch = 32;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

struct ImageStatic {
  float *latents_mean = nullptr, *latents_std = nullptr;
  float *post_q_w = nullptr, *post_q_b = nullptr;
  float *x_emb_w = nullptr, *x_emb_b = nullptr, *reg_tokens = nullptr;
  float *norm1 = nullptr, *scale1 = nullptr, *norm2 = nullptr, *scale2 = nullptr;
  float *norm_out_w = nullptr, *norm_out_b = nullptr;
  __half *proj_out_w = nullptr, *proj_out_b = nullptr;

  static ImageStatic carve(Bump& b, int layers) {
    ImageStatic s{};
    s.latents_mean = b.alloc<float>(k_latent_channels, 64);
    s.latents_std = b.alloc<float>(k_latent_channels, 64);
    carve_vit_static(b, s, {layers, k_img_dim, k_img_reg_tokens, k_img_proj_dim, 64, 128});
    return s;
  }
};

struct ImagePlan {
  int h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles y_tiles, x_tiles;
  int th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int ny = 0, nx = 0, total_tiles = 0, num_patches = 0, seq_len = 0, batch_max = 1;
  bool resident = true;
  std::size_t scratch_bytes = 0;
};

void gemm_f16(nn::Ctx& c, const __half* w, const __half* x, __half* y, const __half* bias, int m, int n, int k,
              const nn::Workspace& ws) {
  nn::dense_gemm(c, {.w = w, .x = x, .y = y, .bias = bias, .m = m, .n = n, .k = k,
                     .ab_type = CUDA_R_16F, .cd_type = CUDA_R_16F, .compute = CUBLAS_COMPUTE_16F,
                     .workspace = ws.data, .workspace_bytes = ws.bytes});
}

void run_image_layer(nn::Ctx& c, int layer, const VitFp16Layer& lw, const ImageStatic& sw, nn::Tensor<__half> x,
                     const float2* rope, const std::int32_t* segs, const nn::Workspace& blas_ws, int batch_tiles) {
  const int rows = x.rows;
  const std::size_t v_off = std::size_t(layer) * k_img_dim;
  auto vec = [&](const float* p) { return p ? p + v_off : nullptr; };

  {
    auto s = c.scope();
    auto norm = nn::RmsNorm<__half, float>{vec(sw.norm1), k_img_eps}(c, x);
    auto qkv = c.alloc<__half>(rows, k_img_qkv_dim);
    gemm_f16(c, lw.qkv_w, norm.data, qkv.data, lw.qkv_b, rows, k_img_qkv_dim, k_img_dim, blas_ws);

    auto attn = c.alloc<__half>(rows, k_img_dim);
    nn::attend(c, nn::interleaved_qkv(qkv, attn, k_img_heads, k_img_head_dim, rope, k_img_rope_pairs)
                      .qk_rms(k_img_eps)
                      .with_segments(segs, batch_tiles));

    gemm_f16(c, lw.out_w, attn.data, norm.data, lw.out_b, rows, k_img_dim, k_img_dim, blas_ws);
    if (!c.is_measuring()) launch_add_scaled_f16(x.data, norm.data, vec(sw.scale1), rows, k_img_dim, c.stream);
  }

  {
    auto s = c.scope();
    auto norm = nn::RmsNorm<__half, float>{vec(sw.norm2), k_img_eps}(c, x);
    auto w1 = c.alloc<__half>(rows, k_img_ff_w1_dim);
    gemm_f16(c, lw.w1_w, norm.data, w1.data, lw.w1_b, rows, k_img_ff_w1_dim, k_img_dim, blas_ws);
    auto mid = c.alloc<__half>(rows, k_img_ff_dim);
    if (!c.is_measuring()) launch_swiglu_f16(w1.data, rows, k_img_ff_dim, mid.data, c.stream);
    gemm_f16(c, lw.w2_w, mid.data, norm.data, lw.w2_b, rows, k_img_dim, k_img_ff_dim, blas_ws);
    if (!c.is_measuring()) launch_add_scaled_f16(x.data, norm.data, vec(sw.scale2), rows, k_img_dim, c.stream);
  }
}

void run_decode(nn::Ctx& c, const ImagePlan& p, std::size_t static_bytes, std::size_t layer_bytes, int layers,
                const std::byte* host_static, const LayerTable* table, PinnedUploader* uploader,
                const float* latent, std::vector<int>* tile_yx_host, std::vector<std::uint8_t>* out_host,
                std::byte* pinned_d2h = nullptr) {
  const std::size_t weights_bytes = static_bytes + std::size_t(p.resident ? layers : k_ring_slots) * layer_bytes;
  const int max_oy = p.y_tiles.overlap.empty() ? 0 : *std::max_element(p.y_tiles.overlap.begin(), p.y_tiles.overlap.end());
  const int max_ox = p.x_tiles.overlap.empty() ? 0 : *std::max_element(p.x_tiles.overlap.begin(), p.x_tiles.overlap.end());

  const nn::Workspace weights = c.alloc_ws(weights_bytes);
  auto dev_latent = c.alloc<float>(k_latent_channels * p.h_lat, p.w_lat);
  auto dev_tile_yx = c.alloc<int>(p.total_tiles, 2);
  auto dev_rope = c.alloc<float2>(p.batch_max * p.seq_len, k_img_rope_pairs);
  auto dev_segs = c.alloc<std::int32_t>(p.batch_max + 1, 1);
  auto dev_canvas = c.alloc<__half>(k_rgb_channels * p.H, p.W);
  auto dev_strip = max_oy > 0 ? c.alloc<__half>(k_rgb_channels * max_oy, p.W) : nn::Tensor<__half>{};
  auto dev_new_strip = max_oy > 0 ? c.alloc<__half>(k_rgb_channels * max_oy, p.W) : nn::Tensor<__half>{};
  auto dev_left_tail = max_ox > 0 ? c.alloc<__half>(k_rgb_channels * p.th, max_ox) : nn::Tensor<__half>{};
  const nn::Workspace blas_ws = c.alloc_ws(k_blas_ws_bytes);

  auto* weights_base = static_cast<std::byte*>(weights.data);
  ImageStatic sw{};
  if (!c.is_measuring()) {
    Bump sb = Bump::over(weights_base, static_bytes);
    sw = ImageStatic::carve(sb, layers);
    uploader->upload(weights_base, host_static, static_bytes, c.stream);
    uploader->upload(dev_latent.data, latent, dev_latent.bytes(), c.stream);
    for (int i = 0; i < p.ny; ++i) {
      for (int j = 0; j < p.nx; ++j) {
        const std::size_t idx = std::size_t(i * p.nx + j) * 2;
        (*tile_yx_host)[idx] = p.y_tiles.start[std::size_t(i)] / k_vae_ratio;
        (*tile_yx_host)[idx + 1] = p.x_tiles.start[std::size_t(j)] / k_vae_ratio;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_tile_yx.data, tile_yx_host->data(), dev_tile_yx.bytes(), cudaMemcpyHostToDevice,
                               c.stream));
    launch_build_rope_2d(p.batch_max, p.th_lat, p.tw_lat, dev_rope.data, dev_segs.data, c.stream);
    if (p.resident) {
      for (int l = 0; l < layers; ++l)
        uploader->upload(weights_base + static_bytes + std::size_t(l) * layer_bytes, table->source(l), c.stream);
    }
  }

  int out_y = 0, out_x = 0;
  __half *strip = dev_strip.data, *new_strip = dev_new_strip.data;
  const int tile_end = c.is_measuring() ? std::min(p.batch_max, p.total_tiles) : p.total_tiles;

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!c.is_measuring() && !p.resident) {
    const int tile_groups = (p.total_tiles + p.batch_max - 1) / p.batch_max;
    ring_pieces = table->pieces(tile_groups);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, weights_base + static_bytes, c.stream, uploader);
    ring->prefetch();
  }

  for (int tg = 0, pass = 0; tg < tile_end; tg += p.batch_max, ++pass) {
    auto batch_scope = c.scope();
    const int batch_tiles = std::min(p.batch_max, p.total_tiles - tg);
    auto x = c.alloc<__half>(batch_tiles * p.seq_len, k_img_dim);

    {
      auto s = c.scope();
      auto dev_z = c.alloc<float>(batch_tiles * k_latent_channels, p.num_patches);
      if (!c.is_measuring()) {
        launch_denorm_pack_tiles(dev_latent.data, sw.latents_mean, sw.latents_std, dev_tile_yx.data + tg * 2,
                                 batch_tiles, 1, 0, 1, p.h_lat, p.w_lat, p.th_lat, p.tw_lat, dev_z.data, c.stream);
        launch_embed_image_tiles(dev_z.data, batch_tiles, p.th_lat, p.tw_lat, sw.post_q_w, sw.post_q_b, sw.x_emb_w,
                                 sw.x_emb_b, sw.reg_tokens, x.data, c.stream);
      }
    }

    for (int l = 0; l < (c.is_measuring() ? 1 : layers); ++l) {
      Ring::Guard lease;
      VitFp16Layer lw{};
      if (!c.is_measuring()) {
        const std::byte* l_ptr = p.resident ? (weights_base + static_bytes + std::size_t(l) * layer_bytes)
                                            : (lease = ring->lease(pass * layers + l)).ptr;
        Bump lb = Bump::over(const_cast<std::byte*>(l_ptr), layer_bytes);
        lw = VitFp16Layer::carve(lb, k_img_dim, k_img_ff_dim);
      }
      run_image_layer(c, l, lw, sw, x, dev_rope.data, dev_segs.data, blas_ws, batch_tiles);
    }

    {
      auto s = c.scope();
      const int total_patches = batch_tiles * p.num_patches;
      auto norm = c.alloc<__half>(total_patches, k_img_dim);
      const nn::LayerNorm<__half, float> ln_out{sw.norm_out_w, sw.norm_out_b, k_img_eps};
      for (int b = 0; b < batch_tiles; ++b)
        ln_out.forward(c, x.slice(b * p.seq_len, p.num_patches), norm.slice(b * p.num_patches, p.num_patches));
      auto proj = c.alloc<__half>(total_patches, k_img_proj_dim);
      gemm_f16(c, sw.proj_out_w, norm.data, proj.data, sw.proj_out_b, total_patches, k_img_proj_dim, k_img_dim,
               blas_ws);
      auto tiles_px = c.alloc<__half>(batch_tiles * k_rgb_channels * p.th, p.tw);
      if (!c.is_measuring()) {
        launch_unpatchify_image_tiles(proj.data, batch_tiles, p.th_lat, p.tw_lat, tiles_px.data, c.stream);
        blend_tiles_2d(p.y_tiles, p.x_tiles, p.th, p.tw, p.H, p.W, k_rgb_channels, dev_canvas.data, dev_left_tail.data,
                       strip, new_strip, out_y, out_x, tiles_px.data, tg, batch_tiles, c.stream);
      }
    }
  }

  auto s = c.scope();
  auto dev_out_u8 = c.alloc<std::uint8_t>(p.H, p.W * k_rgb_channels);
  if (!c.is_measuring()) {
    launch_finalize_frames(dev_canvas.data, 1, p.H, p.W, dev_out_u8.data, nullptr, c.stream);
    void* dst_host = pinned_d2h ? static_cast<void*>(pinned_d2h) : static_cast<void*>(out_host->data());
    CUDA_CHECK(cudaMemcpyAsync(dst_host, dev_out_u8.data, out_host->size(), cudaMemcpyDeviceToHost, c.stream));
  }
}

ImagePlan make_plan(int h_lat, int w_lat, std::size_t static_bytes, std::size_t layer_bytes, int layers,
                    std::size_t vram_budget_bytes, std::size_t capacity_bytes = 0) {
  ImagePlan p;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  p.y_tiles = split_tiles(p.H, k_img_tile_overlap, k_tile_size, k_vae_ratio);
  p.x_tiles = split_tiles(p.W, k_img_tile_overlap, k_tile_size, k_vae_ratio);
  p.th = p.y_tiles.length.front();
  p.tw = p.x_tiles.length.front();
  p.th_lat = p.th / k_vae_ratio;
  p.tw_lat = p.tw / k_vae_ratio;
  p.ny = int(p.y_tiles.start.size());
  p.nx = int(p.x_tiles.start.size());
  p.total_tiles = p.ny * p.nx;
  p.num_patches = p.th_lat * p.tw_lat;
  p.seq_len = p.num_patches + k_img_suffix_tokens;

  std::size_t limit_bytes = capacity_bytes;
  if (vram_budget_bytes > 0) {
    const std::size_t budget_cap_bytes = std::max<std::size_t>((vram_budget_bytes * 3) / 4, std::size_t(256) << 20);
    limit_bytes = limit_bytes > 0 ? std::min(limit_bytes, budget_cap_bytes) : budget_cap_bytes;
  }

  auto need_for = [&](int batch_max, bool resident) {
    ImagePlan cand = p;
    cand.batch_max = batch_max;
    cand.resident = resident;
    nn::Ctx m = nn::Ctx::measure();
    run_decode(m, cand, static_bytes, layer_bytes, layers, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return m.total_bytes();
  };

  const int max_b = std::min(k_max_tile_batch, p.total_tiles);
  if (limit_bytes == 0) {
    p.batch_max = max_b;
    p.resident = true;
    p.scratch_bytes = need_for(p.batch_max, p.resident);
    return p;
  }

  for (bool res : {true, false}) {
    for (int b_cand : {32, 16, 8, 4, 2, 1}) {
      const int b = std::min(b_cand, max_b);
      if (const std::size_t need = need_for(b, res); need <= limit_bytes) {
        p.batch_max = b;
        p.resident = res;
        p.scratch_bytes = need;
        return p;
      }
      if (b == 1) break;
    }
  }
  p.batch_max = 1;
  p.resident = false;
  p.scratch_bytes = need_for(1, false);
  return p;
}

struct ImageHeaderInfo {
  int layers = 0;
  std::size_t static_bytes = 0;
  std::size_t layer_bytes = 0;
};

ImageHeaderInfo inspect_image_header(const Safetensors& st, const std::filesystem::path& path) {
  if (!st.has("decoder.proj_out.weight") || !st.has("decoder.x_embedder.weight") || !st.has("post_quant_conv.weight"))
    throw std::runtime_error(path.string() + ": not a MiniMaxH3ImageVAE checkpoint");
  (void)expect_float(st, "decoder.proj_out.weight", {k_img_proj_dim, k_img_dim});
  ImageHeaderInfo info;
  while (st.has("decoder.transformer_blocks." + std::to_string(info.layers) + ".norm1.weight")) ++info.layers;
  if (info.layers <= 0) throw std::runtime_error(path.string() + ": no decoder.transformer_blocks found");
  Bump ms = Bump::measure();
  (void)ImageStatic::carve(ms, info.layers);
  info.static_bytes = ms.bytes(256);
  Bump ml = Bump::measure();
  (void)VitFp16Layer::carve(ml, k_img_dim, k_img_ff_dim);
  info.layer_bytes = ml.bytes(256);
  return info;
}

struct HeaderCacheEntry {
  std::uintmax_t size = 0;
  std::filesystem::file_time_type mtime{};
  ImageHeaderInfo info{};
};

ImageHeaderInfo cached_image_header(const std::filesystem::path& path) {
  std::error_code sz_ec, mt_ec;
  const std::uintmax_t sz = std::filesystem::file_size(path, sz_ec);
  const auto mt = std::filesystem::last_write_time(path, mt_ec);
  const bool stamp_ok = !sz_ec && !mt_ec;
  const std::string key = parse::utf8_from_path(path);
  static std::mutex mu;
  static std::unordered_map<std::string, HeaderCacheEntry> cache;
  if (stamp_ok) {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end() && it->second.size == sz && it->second.mtime == mt)
      return it->second.info;
  }
  const Safetensors st(path);
  const ImageHeaderInfo info = inspect_image_header(st, path);
  if (stamp_ok) {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = {sz, mt, info};
  }
  return info;
}

}

struct ImageDecoder::Impl {
  int layers = 0;
  std::size_t static_bytes = 0, layer_bytes = 0, vram_budget_bytes = 0;
  std::unique_ptr<Pinned> static_buf;
  LayerTable table;
  mutable std::unique_ptr<Pinned> pinned_out;
  mutable PinnedUploader uploader;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("image_vae_upload", k_upload_slot_bytes, threads) {}

  bool populate_host(const std::filesystem::path& path, const std::atomic<bool>* cancel,
                     const std::filesystem::path& spill_dir) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;
    const Safetensors st(path);
    const ImageHeaderInfo info = inspect_image_header(st, path);
    layers = info.layers;
    static_bytes = info.static_bytes;
    layer_bytes = info.layer_bytes;
    static_buf = Pinned::unpinned(static_bytes);
    table = LayerTable::open(layer_bytes, layers, spill_dir);

    std::vector<HostCopy> batch;
    batch.reserve(64);
    Bump sb = Bump::over(static_buf->data(), static_bytes);
    ImageStatic sw = ImageStatic::carve(sb, layers);
    if (st.has("latents_mean")) queue_or_convert(st, "latents_mean", {k_latent_channels}, sw.latents_mean, batch);
    else std::memcpy(sw.latents_mean, k_default_latents_mean.data(), sizeof(k_default_latents_mean));
    if (st.has("latents_std")) queue_or_convert(st, "latents_std", {k_latent_channels}, sw.latents_std, batch);
    else std::memcpy(sw.latents_std, k_default_latents_std.data(), sizeof(k_default_latents_std));

    queue_or_convert(st, "post_quant_conv.weight", {k_latent_channels, k_latent_channels, 1, 1}, sw.post_q_w, batch);
    queue_or_convert(st, "post_quant_conv.bias", {k_latent_channels}, sw.post_q_b, batch);
    queue_or_convert(st, "decoder.x_embedder.weight", {k_img_dim, k_latent_channels}, sw.x_emb_w, batch);
    queue_or_convert(st, "decoder.x_embedder.bias", {k_img_dim}, sw.x_emb_b, batch);
    queue_or_convert(st, "decoder.register_tokens", {1, k_img_reg_tokens, k_img_dim}, sw.reg_tokens, batch);
    queue_or_convert(st, "decoder.norm_out.weight", {k_img_dim}, sw.norm_out_w, batch);
    queue_or_convert(st, "decoder.norm_out.bias", {k_img_dim}, sw.norm_out_b, batch);
    queue_or_convert(st, "decoder.proj_out.weight", {k_img_proj_dim, k_img_dim}, sw.proj_out_w, batch);
    queue_or_convert(st, "decoder.proj_out.bias", {k_img_proj_dim}, sw.proj_out_b, batch);

    for (int l = 0; l < layers; ++l) {
      if (cancelled()) return false;
      const std::string p = "decoder.transformer_blocks." + std::to_string(l) + ".";
      const std::size_t off = std::size_t(l) * k_img_dim;
      queue_or_convert(st, p + "norm1.weight", {k_img_dim}, sw.norm1 + off, batch);
      queue_or_convert(st, p + "scale1", {k_img_dim}, sw.scale1 + off, batch);
      queue_or_convert(st, p + "norm2.weight", {k_img_dim}, sw.norm2 + off, batch);
      queue_or_convert(st, p + "scale2", {k_img_dim}, sw.scale2 + off, batch);

      Bump lb = Bump::over(table.stage(l), layer_bytes);
      VitFp16Layer lw = VitFp16Layer::carve(lb, k_img_dim, k_img_ff_dim);
      queue_or_convert(st, p + "attn.to_qkv.weight", {k_img_qkv_dim, k_img_dim}, lw.qkv_w, batch);
      queue_or_convert(st, p + "attn.to_qkv.bias", {k_img_qkv_dim}, lw.qkv_b, batch);
      queue_or_convert(st, p + "attn.to_out.weight", {k_img_dim, k_img_dim}, lw.out_w, batch);
      queue_or_convert(st, p + "attn.to_out.bias", {k_img_dim}, lw.out_b, batch);
      queue_or_convert(st, p + "ff.w1.weight", {k_img_ff_w1_dim, k_img_dim}, lw.w1_w, batch);
      queue_or_convert(st, p + "ff.w1.bias", {k_img_ff_w1_dim}, lw.w1_b, batch);
      queue_or_convert(st, p + "ff.w2.weight", {k_img_dim, k_img_ff_dim}, lw.w2_w, batch);
      queue_or_convert(st, p + "ff.w2.bias", {k_img_dim}, lw.w2_b, batch);

      if (!batch.empty() && (table.spilled() || (l + 1) % 4 == 0 || l + 1 == layers)) {
        uploader.read_host_batch(batch);
        batch.clear();
      }
      table.commit(l);
    }
    st.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
    return !cancelled();
  }
};

bool ImageDecoder::is_image_vae_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return false;
  try {
    const Safetensors st(path);
    if (!st.has("decoder.proj_out.weight") || !st.has("decoder.transformer_blocks.0.attn.to_qkv.weight")) return false;
    (void)expect_float(st, "decoder.proj_out.weight", {k_img_proj_dim, k_img_dim});
    (void)expect_float(st, "decoder.transformer_blocks.0.attn.to_qkv.weight", {k_img_qkv_dim, k_img_dim});
    return true;
  } catch (...) {
    return false;
  }
}

std::size_t ImageDecoder::host_bytes(const std::filesystem::path& checkpoint) {
  const ImageHeaderInfo info = cached_image_header(checkpoint);
  return info.static_bytes + LayerTable::ram_bytes(info.layer_bytes, info.layers);
}

std::size_t ImageDecoder::scratch_bytes(const std::filesystem::path& checkpoint, int h_lat, int w_lat,
                                        std::size_t vram_budget) {
  if (h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("ImageDecoder::scratch_bytes: non-positive dimensions");
  const ImageHeaderInfo info = cached_image_header(checkpoint);
  return make_plan(h_lat, w_lat, info.static_bytes, info.layer_bytes, info.layers, vram_budget).scratch_bytes;
}

std::unique_ptr<ImageDecoder> ImageDecoder::load(const std::filesystem::path& checkpoint, int threads,
                                                 const std::atomic<bool>* cancel,
                                                 const std::filesystem::path& spill_dir) {
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  if (!impl->populate_host(checkpoint, cancel, spill_dir)) return nullptr;
  return std::unique_ptr<ImageDecoder>(new ImageDecoder(std::move(impl)));
}

ImageDecoder::ImageDecoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ImageDecoder::~ImageDecoder() = default;
int ImageDecoder::num_layers() const { return impl_->layers; }
int ImageDecoder::dim() const { return k_img_dim; }
std::size_t ImageDecoder::host_bytes() const noexcept {
  return impl_->static_bytes + LayerTable::ram_bytes(impl_->layer_bytes, impl_->layers);
}
void ImageDecoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void ImageDecoder::release_gpu() const noexcept {
  impl_->uploader.release_gpu();
  impl_->pinned_out.reset();
}

std::size_t ImageDecoder::scratch_bytes(int h_lat, int w_lat) const {
  if (h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("ImageDecoder::scratch_bytes: non-positive dimensions");
  return make_plan(h_lat, w_lat, impl_->static_bytes, impl_->layer_bytes, impl_->layers, impl_->vram_budget_bytes)
      .scratch_bytes;
}

std::vector<std::uint8_t> ImageDecoder::decode(const float* latent, int h_lat, int w_lat, void* scratch,
                                               std::size_t scratch_bytes, cudaStream_t stream) const {
  if (!latent || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("ImageDecoder::decode: invalid input");
  if (!scratch || scratch_bytes == 0) throw std::invalid_argument("ImageDecoder::decode: missing scratch");

  const ImagePlan p = make_plan(h_lat, w_lat, impl_->static_bytes, impl_->layer_bytes, impl_->layers,
                                impl_->vram_budget_bytes, scratch_bytes);
  if (p.scratch_bytes > scratch_bytes) {
    throw std::runtime_error("ImageDecoder::decode: scratch " + std::to_string(scratch_bytes) + " < required " +
                             std::to_string(p.scratch_bytes));
  }

  if (!p.resident) (void)impl_->table.pin(0, "image_vae_pin");
  Pinned::UnpinGuard unpin_guard(!p.resident ? impl_->table.ram() : nullptr);

  const std::size_t out_bytes = std::size_t(p.H) * p.W * k_rgb_channels;
  if (!impl_->pinned_out || impl_->pinned_out->size() < out_bytes) {
    impl_->pinned_out.reset();
    impl_->pinned_out = try_pin(out_bytes, os::host_pin_headroom_bytes());
    if (impl_->pinned_out && !impl_->pinned_out->is_pinned()) impl_->pinned_out.reset();
  }
  std::byte* pinned_d2h = (impl_->pinned_out && impl_->pinned_out->is_pinned()) ? impl_->pinned_out->data() : nullptr;

  std::vector<std::uint8_t> out_u8(out_bytes);
  std::vector<int> tile_yx(std::size_t(p.total_tiles) * 2);
  gpu::StreamSyncGuard sync_guard(stream);
  PinnedUploader::DrainGuard drain_guard(impl_->uploader);
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  run_decode(c, p, impl_->static_bytes, impl_->layer_bytes, impl_->layers, impl_->static_buf->data(),
             &impl_->table, &impl_->uploader, latent, &tile_yx, &out_u8, pinned_d2h);
  gpu::sync_download(stream);
  if (pinned_d2h) std::memcpy(out_u8.data(), pinned_d2h, out_bytes);
  impl_->uploader.drain();
  sync_guard.dismiss();
  return out_u8;
}

}
