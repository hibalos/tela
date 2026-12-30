#include "models/wan_vae/wan_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors_cuda.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

namespace tela::wan_vae {
namespace {

constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;
constexpr int k_attn_q_tile = 512;

std::string resolve_dec_key(std::string_view suffix, bool is_student, bool use_ema) {
  if (!is_student) return std::string(suffix);
  std::string full = "ae.student.";
  full.append(suffix);
  if (!use_ema) return full;
  std::string out = "model_ema.";
  out.reserve(out.size() + full.size());
  for (char ch : full) {
    if (ch != '.') out.push_back(ch);
  }
  return out;
}

struct SlotSpec {
  int h = 0;
  int w = 0;
  int c = 0;
  int max_frames = k_cache_t;
};

std::vector<SlotSpec> build_slot_specs(const Config& cfg, bool is_decoder, int tile_h, int tile_w) {
  std::vector<SlotSpec> specs;
  int h = tile_h;
  int w = tile_w;
  if (!is_decoder) {
    specs.push_back({h, w, k_patch_channels, k_cache_t});
    int in_c = cfg.enc_dim;
    for (int s = 0; s < 4; ++s) {
      const int out_c = cfg.enc_dim * cfg.dim_mult[std::size_t(s)];
      for (int r = 0; r < cfg.enc_res_blocks; ++r) {
        specs.push_back({h, w, r == 0 ? in_c : out_c, k_cache_t});
        specs.push_back({h, w, out_c, k_cache_t});
      }
      in_c = out_c;
      if (s < 3) {
        h /= 2;
        w /= 2;
        if (cfg.temporal_downsample[std::size_t(s)]) specs.push_back({h, w, out_c, 1});
      }
    }
    const int mid_c = cfg.enc_dim * cfg.dim_mult[3];
    for (int i = 0; i < 4; ++i) specs.push_back({h, w, mid_c, k_cache_t});
    specs.push_back({h, w, mid_c, k_cache_t});
  } else {
    const int mid_c = cfg.dec_dim * cfg.dim_mult[3];
    specs.push_back({h, w, cfg.z_dim, k_cache_t});
    for (int i = 0; i < 4; ++i) specs.push_back({h, w, mid_c, k_cache_t});
    int in_c = mid_c;
    for (int s = 0; s < 4; ++s) {
      const int out_c = cfg.dec_dim * cfg.dim_mult[std::size_t(3 - s)];
      for (int r = 0; r < cfg.dec_res_blocks; ++r) {
        specs.push_back({h, w, r == 0 ? in_c : out_c, k_cache_t});
        specs.push_back({h, w, out_c, k_cache_t});
      }
      in_c = out_c;
      if (s < 3) {
        if (cfg.temporal_upsample[std::size_t(s)]) specs.push_back({h, w, out_c, k_cache_t});
        h *= 2;
        w *= 2;
      }
    }
    specs.push_back({h, w, cfg.dec_dim * cfg.dim_mult[0], k_cache_t});
  }
  return specs;
}

std::vector<CacheSlot> layout_slots(Bump& b, const std::vector<SlotSpec>& specs, int num_tiles) {
  std::vector<CacheSlot> out;
  out.reserve(std::size_t(num_tiles) * specs.size());
  for (int t = 0; t < num_tiles; ++t) {
    for (const SlotSpec& sp : specs) {
      const std::size_t elems = std::size_t(sp.max_frames) * sp.h * sp.w * sp.c;
      out.push_back(CacheSlot{.data = b.alloc<__nv_bfloat16>(elems),
                              .h = sp.h,
                              .w = sp.w,
                              .c = sp.c,
                              .max_frames = sp.max_frames});
    }
  }
  return out;
}

struct WeightPacker {
  const Safetensors* st = nullptr;
  Bump bump{};
  std::byte* host_base = nullptr;
  bool is_student = false;
  bool use_ema = false;
  std::vector<float> tmp{};

  std::string key(std::string_view suffix) const { return resolve_dec_key(suffix, is_student, use_ema); }

  template <class T>
  T* host_ptr(const T* dev_ptr) const noexcept {
    if (!host_base || !dev_ptr) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev_ptr) - bump.base);
    return reinterpret_cast<T*>(host_base + off);
  }

  void norm(std::string_view suffix, int c, bool is_3d, detail::NormWeights& out) {
    out.c = c;
    const float* dev = bump.alloc<float>(std::size_t(c));
    out.gamma = dev;
    if (!host_base) return;
    const std::string name = key(suffix);
    if (is_3d) {
      expect_float(*st, name, {c, 1, 1, 1});
    } else {
      expect_float(*st, name, {c, 1, 1});
    }
    read_into(*st, name, host_ptr(dev), std::size_t(c));
  }

  void conv(std::string_view prefix, int c_out, int c_in, int kt, int kh, int kw, bool is_3d,
            detail::ConvWeights& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.kt = kt;
    out.kh = kh;
    out.kw = kw;
    const std::size_t w_elems = std::size_t(c_out) * c_in * kt * kh * kw;
    const __nv_bfloat16* dev_w = bump.alloc<__nv_bfloat16>(w_elems);
    const float* dev_b = bump.alloc<float>(std::size_t(c_out));
    out.w = dev_w;
    out.b = dev_b;
    if (!host_base) return;

    const std::string w_name = key(std::string(prefix) + ".weight");
    const std::string b_name = key(std::string(prefix) + ".bias");
    if (is_3d) {
      expect_float(*st, w_name, {c_out, c_in, kt, kh, kw});
    } else {
      expect_float(*st, w_name, {c_out, c_in, kh, kw});
    }
    expect_float(*st, b_name, {c_out});

    tmp.resize(w_elems);
    read_into(*st, w_name, tmp.data(), w_elems);
    __nv_bfloat16* dst = host_ptr(dev_w);
    if (kt == 1 && kh == 1 && kw == 1) {
      for (std::size_t i = 0; i < w_elems; ++i) dst[i] = __float2bfloat16_rn(tmp[i]);
    } else {
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          for (int dt = 0; dt < kt; ++dt) {
            for (int dh = 0; dh < kh; ++dh) {
              for (int dw = 0; dw < kw; ++dw) {
                const std::size_t src_i = (((std::size_t(co) * c_in + ci) * kt + dt) * kh + dh) * kw + dw;
                const std::size_t dst_i = (((std::size_t(dt) * c_out + co) * kh + dh) * kw + dw) * c_in + ci;
                dst[dst_i] = __float2bfloat16_rn(tmp[src_i]);
              }
            }
          }
        }
      }
    }
    read_into(*st, b_name, host_ptr(dev_b), std::size_t(c_out));
  }

  void res_block(std::string_view prefix, int in_c, int out_c, detail::ResBlockWeights& out) {
    const std::string p(prefix);
    norm(p + ".residual.0.gamma", in_c, true, out.norm1);
    conv(p + ".residual.2", out_c, in_c, 3, 3, 3, true, out.conv1);
    norm(p + ".residual.3.gamma", out_c, true, out.norm2);
    conv(p + ".residual.6", out_c, out_c, 3, 3, 3, true, out.conv2);
    if (in_c != out_c) conv(p + ".shortcut", out_c, in_c, 1, 1, 1, true, out.shortcut);
  }

  void attn_block(std::string_view prefix, int c, detail::AttnWeights& out) {
    const std::string p(prefix);
    norm(p + ".norm.gamma", c, false, out.norm);
    conv(p + ".to_qkv", c * 3, c, 1, 1, 1, false, out.to_qkv);
    conv(p + ".proj", c, c, 1, 1, 1, false, out.proj);
  }

  void latent_stats(int z_dim, const float*& mean_out, const float*& std_out) {
    const float* dev_m = bump.alloc<float>(std::size_t(z_dim));
    const float* dev_s = bump.alloc<float>(std::size_t(z_dim));
    mean_out = dev_m;
    std_out = dev_s;
    if (!host_base) return;
    float* hm = host_ptr(dev_m);
    float* hs = host_ptr(dev_s);
    for (int i = 0; i < z_dim; ++i) {
      hm[i] = (z_dim == k_default_z_dim) ? k_latent_mean[std::size_t(i)] : 0.0f;
      hs[i] = (z_dim == k_default_z_dim) ? k_latent_std[std::size_t(i)] : 1.0f;
    }
  }
};

void walk_encoder(WeightPacker& p, const Config& cfg, detail::EncoderWeights& w) {
  p.conv("encoder.conv1", cfg.enc_dim, k_patch_channels, 3, 3, 3, true, w.conv_in);
  int in_c = cfg.enc_dim;
  for (int s = 0; s < 4; ++s) {
    const int out_c = cfg.enc_dim * cfg.dim_mult[std::size_t(s)];
    detail::StageWeights& stg = w.stages[std::size_t(s)];
    stg.in_c = in_c;
    stg.out_c = out_c;
    stg.has_resample = (s < 3);
    stg.temporal = (s < 3) ? cfg.temporal_downsample[std::size_t(s)] : false;
    stg.blocks.resize(std::size_t(cfg.enc_res_blocks));
    const std::string sp = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
    for (int r = 0; r < cfg.enc_res_blocks; ++r) {
      p.res_block(sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, stg.blocks[std::size_t(r)]);
    }
    if (stg.has_resample) {
      const std::string rp = sp + std::to_string(cfg.enc_res_blocks);
      p.conv(rp + ".resample.1", out_c, out_c, 1, 3, 3, false, stg.resample.spatial);
      stg.resample.has_time = stg.temporal;
      if (stg.temporal) p.conv(rp + ".time_conv", out_c, out_c, 3, 1, 1, true, stg.resample.time_conv);
    }
    in_c = out_c;
  }
  const int mid_c = cfg.enc_dim * cfg.dim_mult[3];
  p.res_block("encoder.middle.0", mid_c, mid_c, w.mid0);
  p.attn_block("encoder.middle.1", mid_c, w.mid_attn);
  p.res_block("encoder.middle.2", mid_c, mid_c, w.mid2);
  p.norm("encoder.head.0.gamma", mid_c, true, w.head_norm);
  p.conv("encoder.head.2", cfg.z_dim * 2, mid_c, 3, 3, 3, true, w.conv_head);
  p.conv("conv1", cfg.z_dim * 2, cfg.z_dim * 2, 1, 1, 1, true, w.conv1);
  p.latent_stats(cfg.z_dim, w.mean, w.std_dev);
}

void walk_decoder(WeightPacker& p, const Config& cfg, detail::DecoderWeights& w) {
  const int mid_c = cfg.dec_dim * cfg.dim_mult[3];
  p.conv("conv2", cfg.z_dim, cfg.z_dim, 1, 1, 1, true, w.conv2);
  p.conv("decoder.conv1", mid_c, cfg.z_dim, 3, 3, 3, true, w.conv_in);
  p.res_block("decoder.middle.0", mid_c, mid_c, w.mid0);
  p.attn_block("decoder.middle.1", mid_c, w.mid_attn);
  p.res_block("decoder.middle.2", mid_c, mid_c, w.mid2);
  int in_c = mid_c;
  for (int s = 0; s < 4; ++s) {
    const int out_c = cfg.dec_dim * cfg.dim_mult[std::size_t(3 - s)];
    detail::StageWeights& stg = w.stages[std::size_t(s)];
    stg.in_c = in_c;
    stg.out_c = out_c;
    stg.has_resample = (s < 3);
    stg.temporal = (s < 3) ? cfg.temporal_upsample[std::size_t(s)] : false;
    stg.blocks.resize(std::size_t(cfg.dec_res_blocks));
    const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
    for (int r = 0; r < cfg.dec_res_blocks; ++r) {
      p.res_block(sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, stg.blocks[std::size_t(r)]);
    }
    if (stg.has_resample) {
      const std::string rp = sp + std::to_string(cfg.dec_res_blocks);
      p.conv(rp + ".resample.1", out_c, out_c, 1, 3, 3, false, stg.resample.spatial);
      stg.resample.has_time = stg.temporal;
      if (stg.temporal) p.conv(rp + ".time_conv", out_c * 2, out_c, 3, 1, 1, true, stg.resample.time_conv);
    }
    in_c = out_c;
  }
  const int head_c = cfg.dec_dim * cfg.dim_mult[0];
  p.norm("decoder.head.0.gamma", head_c, true, w.head_norm);
  p.conv("decoder.head.2", k_patch_channels, head_c, 3, 3, 3, true, w.conv_head);
  p.latent_stats(cfg.z_dim, w.mean, w.std_dev);
}

void clear_slot_metadata(std::span<CacheSlot> slots) noexcept {
  for (CacheSlot& slot : slots) {
    slot.frames = 0;
    slot.kind = CacheKind::empty;
  }
}

linear::DenseGemm make_bf16_gemm_f32(int m, int n, int k, nn::Workspace ws) noexcept {
  return {
      .m = m,
      .n = n,
      .k = k,
      .ab_type = CUDA_R_16BF,
      .cd_type = CUDA_R_32F,
      .compute = CUBLAS_COMPUTE_32F,
      .workspace = ws.data,
      .workspace_bytes = ws.bytes,
  };
}

template <class WalkFn>
void pack_and_upload_weights(const Safetensors& st, Arena& arena, bool is_student, bool use_ema, cudaStream_t stream,
                             WalkFn&& walk) {
  WeightPacker meas{.st = &st, .bump = Bump::measure(), .is_student = is_student, .use_ema = use_ema};
  walk(meas);
  const std::size_t total_bytes = meas.bump.bytes();
  arena.resize(total_bytes);
  std::vector<std::byte> staging(total_bytes, std::byte{0});
  WeightPacker pack{.st = &st,
                    .bump = Bump::over(arena.at(0), total_bytes),
                    .host_base = staging.data(),
                    .is_student = is_student,
                    .use_ema = use_ema};
  walk(pack);
  CUDA_CHECK(cudaMemcpyAsync(arena.at(0), staging.data(), total_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  st.advise_dontneed();
  os::trim_working_set();
}

}

Config Config::load(const Safetensors& st) {
  Config cfg{};
  cfg.has_encoder = st.has("encoder.conv1.weight");
  if (st.has("model_ema.aestudentdecoderconv1weight")) {
    cfg.has_decoder = true;
    cfg.is_student = true;
    cfg.use_ema = true;
  } else if (st.has("ae.student.decoder.conv1.weight")) {
    cfg.has_decoder = true;
    cfg.is_student = true;
    cfg.use_ema = false;
  } else if (st.has("decoder.conv1.weight")) {
    cfg.has_decoder = true;
    cfg.is_student = false;
    cfg.use_ema = false;
  }
  TELA_CHECK(cfg.has_encoder || cfg.has_decoder, "wan_vae::Config::load: checkpoint has neither encoder nor decoder");

  if (cfg.has_encoder) {
    const TensorView& c1 = st.at("encoder.conv1.weight");
    const TensorView& q1 = st.at("conv1.weight");
    TELA_CHECK(c1.shape.size() == 5 && q1.shape.size() == 5 && c1.shape[0] > 0 && q1.shape[0] > 0 &&
                   (q1.shape[0] % 2 == 0),
               "wan_vae::Config::load: invalid encoder tensor shapes");
    cfg.enc_dim = int(c1.shape[0]);
    cfg.z_dim = int(q1.shape[0] / 2);
    int r = 0;
    while (st.has("encoder.downsamples.0.downsamples." + std::to_string(r) + ".residual.0.gamma")) ++r;
    TELA_CHECK(r > 0, "wan_vae::Config::load: zero encoder residual blocks");
    cfg.enc_res_blocks = r;
    for (int s = 0; s < 4; ++s) {
      const TensorView& wv =
          st.at("encoder.downsamples." + std::to_string(s) + ".downsamples.0.residual.2.weight");
      TELA_CHECK(wv.shape.size() == 5 && wv.shape[0] % cfg.enc_dim == 0,
                 "wan_vae::Config::load: invalid encoder stage multiplier");
      cfg.dim_mult[std::size_t(s)] = int(wv.shape[0] / cfg.enc_dim);
    }
    for (int s = 0; s < 3; ++s) {
      cfg.temporal_downsample[std::size_t(s)] = st.has(
          "encoder.downsamples." + std::to_string(s) + ".downsamples." + std::to_string(r) + ".time_conv.weight");
    }
  }

  if (cfg.has_decoder) {
    const auto dk = [&](std::string_view suffix) { return resolve_dec_key(suffix, cfg.is_student, cfg.use_ema); };
    const TensorView& c2 = st.at(dk("conv2.weight"));
    const TensorView& hg = st.at(dk("decoder.head.0.gamma"));
    TELA_CHECK(c2.shape.size() == 5 && !hg.shape.empty() && c2.shape[0] > 0 && hg.shape[0] > 0,
               "wan_vae::Config::load: invalid decoder tensor shapes");
    const int dec_z = int(c2.shape[0]);
    if (cfg.has_encoder) TELA_CHECK(dec_z == cfg.z_dim, "wan_vae::Config::load: encoder/decoder z_dim mismatch");
    cfg.z_dim = dec_z;
    cfg.dec_dim = int(hg.shape[0]);
    int r = 0;
    while (st.has(dk("decoder.upsamples.0.upsamples." + std::to_string(r) + ".residual.0.gamma"))) ++r;
    TELA_CHECK(r > 0, "wan_vae::Config::load: zero decoder residual blocks");
    cfg.dec_res_blocks = r;
    for (int s = 0; s < 4; ++s) {
      const TensorView& wv =
          st.at(dk("decoder.upsamples." + std::to_string(s) + ".upsamples.0.residual.2.weight"));
      TELA_CHECK(wv.shape.size() == 5 && wv.shape[0] % cfg.dec_dim == 0,
                 "wan_vae::Config::load: invalid decoder stage multiplier");
      const int mult = int(wv.shape[0] / cfg.dec_dim);
      if (cfg.has_encoder) {
        TELA_CHECK(mult == cfg.dim_mult[std::size_t(3 - s)], "wan_vae::Config::load: dim_mult mismatch");
      } else {
        cfg.dim_mult[std::size_t(3 - s)] = mult;
      }
    }
    for (int s = 0; s < 3; ++s) {
      cfg.temporal_upsample[std::size_t(s)] = st.has(
          dk("decoder.upsamples." + std::to_string(s) + ".upsamples." + std::to_string(r) + ".time_conv.weight"));
    }
  }
  return cfg;
}

StreamState::~StreamState() noexcept { release(nullptr); }

StreamState::StreamState(StreamState&& other) noexcept { *this = std::move(other); }

StreamState& StreamState::operator=(StreamState&& other) noexcept {
  if (this == &other) return *this;
  release(nullptr);
  arena_ = std::move(other.arena_);
  slots_ = std::move(other.slots_);
  key_ = std::exchange(other.key_, Key{});
  slots_per_tile_ = std::exchange(other.slots_per_tile_, 0);
  configured_ = std::exchange(other.configured_, false);
  started_ = std::exchange(other.started_, false);
  return *this;
}

void StreamState::reset(cudaStream_t stream) {
  if (arena_.capacity() > 0) {
    gpu::DeviceGuard dg(key_.device);
    gpu::sync_setup(stream);
  }
  clear_slot_metadata(slots_);
  started_ = false;
}

void StreamState::release(cudaStream_t stream) noexcept {
  {
    gpu::NothrowDeviceGuard dg(key_.device);
    if (stream) gpu::drain_teardown(stream);
    arena_.release();
  }
  slots_.clear();
  key_ = {};
  slots_per_tile_ = 0;
  configured_ = false;
  started_ = false;
}

void StreamState::ensure_configured(const Config& cfg, bool is_decoder, int num_tiles, int tile_h, int tile_w,
                                    int device, cudaStream_t stream) {
  const Key want{
      .device = device,
      .num_tiles = num_tiles,
      .tile_h = tile_h,
      .tile_w = tile_w,
      .z_dim = cfg.z_dim,
      .base_dim = is_decoder ? cfg.dec_dim : cfg.enc_dim,
      .res_blocks = is_decoder ? cfg.dec_res_blocks : cfg.enc_res_blocks,
      .dim_mult = cfg.dim_mult,
      .temporal = is_decoder ? cfg.temporal_upsample : cfg.temporal_downsample,
      .is_decoder = is_decoder,
  };
  if (configured_) {
    if (started_) {
      TELA_CHECK(key_ == want, "StreamState: geometry or model changed during active stream; call reset() first");
      return;
    }
    if (key_ == want) return;
  }
  if (arena_.capacity() > 0) {
    gpu::DeviceGuard prev_dg(key_.device >= 0 ? key_.device : device);
    gpu::sync_setup(stream);
    if (key_.device >= 0 && key_.device != device) arena_.release();
  }
  configured_ = false;
  started_ = false;
  slots_.clear();
  slots_per_tile_ = 0;
  gpu::DeviceGuard dg(device);
  const auto specs = build_slot_specs(cfg, is_decoder, tile_h, tile_w);
  Bump m = Bump::measure();
  (void)layout_slots(m, specs, num_tiles);
  arena_.resize(m.bytes());
  Bump b = Bump::over(arena_.at(0), arena_.capacity());
  slots_ = layout_slots(b, specs, num_tiles);
  key_ = want;
  slots_per_tile_ = int(specs.size());
  configured_ = true;
  started_ = false;
}

std::span<CacheSlot> StreamState::tile_slots(int tile_idx) {
  TELA_CHECK(configured_ && tile_idx >= 0 && tile_idx < key_.num_tiles, "StreamState::tile_slots: out of range");
  return {slots_.data() + std::size_t(tile_idx) * slots_per_tile_, std::size_t(slots_per_tile_)};
}

namespace detail {

void load_encoder_weights(const Safetensors& st, const Config& cfg, Arena& arena, EncoderWeights& out,
                          cudaStream_t stream) {
  TELA_CHECK(cfg.has_encoder, "wan_vae: checkpoint does not contain encoder weights");
  pack_and_upload_weights(st, arena, false, false, stream, [&](WeightPacker& p) { walk_encoder(p, cfg, out); });
}

void load_decoder_weights(const Safetensors& st, const Config& cfg, Arena& arena, DecoderWeights& out,
                          cudaStream_t stream) {
  TELA_CHECK(cfg.has_decoder, "wan_vae: checkpoint does not contain decoder weights");
  pack_and_upload_weights(st, arena, cfg.is_student, cfg.use_ema, stream,
                          [&](WeightPacker& p) { walk_decoder(p, cfg, out); });
}

TileGrid build_tile_grid(int height, int width, int tile_px, int overlap_px) {
  TELA_CHECK(tile_px >= k_spatial_ratio, "build_tile_grid: tile_px must be >= 16");
  if (height <= tile_px && width <= tile_px) {
    return {
        .ty = {.start = {0}, .length = {height}, .overlap = {}},
        .tx = {.start = {0}, .length = {width}, .overlap = {}},
        .ny = 1,
        .nx = 1,
        .tile_h = height,
        .tile_w = width,
        .tiled = false,
    };
  }
  const int eff_ov = std::max(0, std::min(overlap_px, tile_px - k_spatial_ratio));
  TileGrid g{};
  g.ty = vae::split_tiles(height, eff_ov, tile_px, k_spatial_ratio);
  g.tx = vae::split_tiles(width, eff_ov, tile_px, k_spatial_ratio);
  g.ny = int(g.ty.start.size());
  g.nx = int(g.tx.start.size());
  g.tile_h = g.ty.length[0];
  g.tile_w = g.tx.length[0];
  g.tiled = (g.ny * g.nx > 1);
  return g;
}

ops::FeatherSpec feather_for_tile(const TileGrid& grid, int iy, int ix, int scale_div) {
  return {
      .y0 = grid.ty.start[std::size_t(iy)] / scale_div,
      .x0 = grid.tx.start[std::size_t(ix)] / scale_div,
      .ov_top = iy > 0 ? grid.ty.overlap[std::size_t(iy - 1)] / scale_div : 0,
      .ov_bottom = iy + 1 < grid.ny ? grid.ty.overlap[std::size_t(iy)] / scale_div : 0,
      .ov_left = ix > 0 ? grid.tx.overlap[std::size_t(ix - 1)] / scale_div : 0,
      .ov_right = ix + 1 < grid.nx ? grid.tx.overlap[std::size_t(ix)] / scale_div : 0,
  };
}

std::vector<CacheSlot> carve_temp_slots(nn::Ctx& c, const Config& cfg, bool is_decoder, int tile_h, int tile_w) {
  const auto specs = build_slot_specs(cfg, is_decoder, tile_h, tile_w);
  std::vector<CacheSlot> out;
  out.reserve(specs.size());
  for (const SlotSpec& sp : specs) {
    auto buf = c.alloc<__nv_bfloat16>(sp.max_frames * sp.h * sp.w, sp.c);
    out.push_back(CacheSlot{.data = buf.data, .h = sp.h, .w = sp.w, .c = sp.c, .max_frames = sp.max_frames});
  }
  return out;
}

CacheSlot* prepare_tile_slots(const nn::Ctx& c, StreamState* state, std::vector<CacheSlot>& temp_slots, int tile_idx) {
  if (state != nullptr) return !c.is_measuring() ? state->tile_slots(tile_idx).data() : nullptr;
  clear_slot_metadata(temp_slots);
  return temp_slots.data();
}

void update_causal_cache(CacheSlot& slot, const __nv_bfloat16* x, int frames, int h, int w, cudaStream_t stream) {
  TELA_CHECK(frames > 0, "update_causal_cache: frames must be positive");
  TELA_CHECK(slot.h == h && slot.w == w, "update_causal_cache: spatial mismatch");
  const std::size_t frame_elems = std::size_t(h) * w * slot.c;
  const std::size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
  if (slot.max_frames == 1) {
    CUDA_CHECK(cudaMemcpyAsync(slot.data, x + std::size_t(frames - 1) * frame_elems, frame_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    slot.frames = 1;
    slot.kind = CacheKind::frames;
    return;
  }
  if (frames >= 2) {
    CUDA_CHECK(cudaMemcpyAsync(slot.data, x + std::size_t(frames - 2) * frame_elems, 2 * frame_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    slot.frames = 2;
    slot.kind = CacheKind::frames;
  } else if (slot.kind == CacheKind::frames && slot.frames >= 1) {
    if (slot.frames == 2) {
      CUDA_CHECK(cudaMemcpyAsync(slot.data, slot.data + frame_elems, frame_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(slot.data + frame_elems, x, frame_bytes, cudaMemcpyDeviceToDevice, stream));
    slot.frames = 2;
  } else if (slot.kind == CacheKind::rep) {
    CUDA_CHECK(cudaMemsetAsync(slot.data, 0, frame_bytes, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot.data + frame_elems, x, frame_bytes, cudaMemcpyDeviceToDevice, stream));
    slot.frames = 2;
    slot.kind = CacheKind::frames;
  } else {
    CUDA_CHECK(cudaMemcpyAsync(slot.data, x, frame_bytes, cudaMemcpyDeviceToDevice, stream));
    slot.frames = 1;
    slot.kind = CacheKind::frames;
  }
}

void run_bf16_gemm_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int m, int n, int k, float beta,
                       nn::Workspace ws, cudaStream_t stream) {
  linear::DenseGemm g = make_bf16_gemm_f32(m, n, k, ws);
  g.w = w;
  g.x = x;
  g.y = y;
  g.beta = beta;
  linear::dense_gemm(g, stream);
}

void run_conv1x1_f32(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int rows, int c_out_limit,
                     float* out_f32, cudaStream_t stream) {
  auto sc = c.scope();
  const int n = c_out_limit > 0 ? c_out_limit : w.c_out;
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;
  run_bf16_gemm_f32(w.w, x, out_f32, rows, n, w.c_in, 0.0f, ws, stream);
}

void run_conv1x1(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int rows, __nv_bfloat16* out,
                 const __nv_bfloat16* residual, cudaStream_t stream) {
  auto sc = c.scope();
  auto y_f32 = c.alloc<float>(rows, w.c_out);
  run_conv1x1_f32(c, w, x, rows, w.c_out, y_f32.data, stream);
  if (!c.is_measuring()) ops::f32_bias_to_bf16(y_f32.data, w.b, residual, out, rows, w.c_out, stream);
}

void run_conv2d(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int frames, int h_in, int w_in, int stride,
                int pad_top, int pad_left, __nv_bfloat16* out, cudaStream_t stream, bool nearest_up_2x) {
  auto sc = c.scope();
  const int h_out = nearest_up_2x ? (h_in * 2) : (stride == 1 ? h_in : (h_in / stride));
  const int w_out = nearest_up_2x ? (w_in * 2) : (stride == 1 ? w_in : (w_in / stride));
  const bool up2_ok = !nearest_up_2x || (w.c_in != k_patch_channels && stride == 1 && pad_top == 1 && pad_left == 1);
  if (up2_ok && conv::supports_bf16_3d(w.c_in, w.c_out)) {
    if (c.is_measuring()) return;
    conv::conv3d_bf16(
        {.x = x,
         .weight = w.w,
         .bias = w.b,
         .out = out,
         .frames = frames,
         .h_in = h_in,
         .w_in = w_in,
         .h_out = h_out,
         .w_out = w_out,
         .c_in = w.c_in,
         .c_out = w.c_out,
         .kt = 1,
         .stride = stride,
         .pad_top = pad_top,
         .pad_left = pad_left,
         .nearest_up_2x = nearest_up_2x},
        stream);
    return;
  }

  const __nv_bfloat16* src_x = x;
  int eff_h_in = h_in;
  int eff_w_in = w_in;
  nn::Tensor<__nv_bfloat16> sp_up{};
  if (nearest_up_2x) {
    eff_h_in = h_in * 2;
    eff_w_in = w_in * 2;
    sp_up = c.alloc<__nv_bfloat16>(frames * eff_h_in * eff_w_in, w.c_in);
    if (!c.is_measuring()) ops::nearest_up_2d(x, sp_up.data, frames, h_in, w_in, w.c_in, stream);
    src_x = sp_up.data;
  }
  const int m = h_out * w_out;
  const int k = 9 * w.c_in;
  auto col = c.alloc<__nv_bfloat16>(m, k);
  auto y_f32 = c.alloc<float>(m, w.c_out);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;

  const std::size_t in_frame = std::size_t(eff_h_in) * eff_w_in * w.c_in;
  const std::size_t out_frame = std::size_t(m) * w.c_out;
  for (int ti = 0; ti < frames; ++ti) {
    conv::im2col_2d(src_x + std::size_t(ti) * in_frame, col.data, eff_h_in, eff_w_in, w.c_in, stride, pad_top, pad_left,
                    h_out, w_out, stream);
    run_bf16_gemm_f32(w.w, col.data, y_f32.data, m, w.c_out, k, 0.0f, ws, stream);
    ops::f32_bias_to_bf16(y_f32.data, w.b, nullptr, out + std::size_t(ti) * out_frame, m, w.c_out, stream);
  }
}

void run_causal_conv3d(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int frames, int h, int w_dim,
                       __nv_bfloat16* out, CacheSlot* slot, bool update_cache, bool interleave_t2,
                       cudaStream_t stream, const __nv_bfloat16* residual) {
  auto sc = c.scope();
  const int hw = h * w_dim;
  const bool spatial3 = (w.kh == 3 && w.kw == 3);
  if (spatial3 && !interleave_t2 && conv::supports_bf16_3d(w.c_in, w.c_out)) {
    if (c.is_measuring()) return;
    const int c_len = (slot != nullptr && slot->kind == CacheKind::frames) ? slot->frames : 0;
    conv::conv3d_bf16(
        {.x = x,
         .cache = (c_len > 0) ? slot->data : nullptr,
         .weight = w.w,
         .bias = w.b,
         .residual = residual,
         .out = out,
         .frames = frames,
         .c_len = c_len,
         .h_in = h,
         .w_in = w_dim,
         .h_out = h,
         .w_out = w_dim,
         .c_in = w.c_in,
         .c_out = w.c_out,
         .kt = 3,
         .stride = 1,
         .pad_top = 1,
         .pad_left = 1},
        stream);
    if (update_cache && slot != nullptr) update_causal_cache(*slot, x, frames, h, w_dim, stream);
    return;
  }

  const int k = (spatial3 ? 9 : 1) * w.c_in;
  auto col = spatial3 ? c.alloc<__nv_bfloat16>(hw, k) : nn::Tensor<__nv_bfloat16>{};
  auto y_f32 = c.alloc<float>(frames * hw, w.c_out);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;

  const int c_len = (slot != nullptr && slot->kind == CacheKind::frames) ? slot->frames : 0;
  const std::size_t in_frame = std::size_t(hw) * w.c_in;
  const std::size_t out_frame = std::size_t(hw) * w.c_out;
  const std::size_t tap_stride = std::size_t(w.c_out) * k;

  for (int src_t = -c_len; src_t < frames; ++src_t) {
    if (src_t + 2 < 0 || src_t >= frames) continue;
    const __nv_bfloat16* src_frame =
        (src_t < 0) ? (slot->data + std::size_t(src_t + c_len) * in_frame) : (x + std::size_t(src_t) * in_frame);
    const __nv_bfloat16* gemm_x = src_frame;
    if (spatial3) {
      conv::im2col_2d(src_frame, col.data, h, w_dim, w.c_in, 1, 1, 1, h, w_dim, stream);
      gemm_x = col.data;
    }
    for (int dt = 0; dt < 3; ++dt) {
      const int to = src_t + 2 - dt;
      if (to < 0 || to >= frames) continue;
      const float beta = (src_t == std::max(-c_len, to - 2)) ? 0.0f : 1.0f;
      run_bf16_gemm_f32(w.w + std::size_t(dt) * tap_stride, gemm_x, y_f32.data + std::size_t(to) * out_frame, hw,
                        w.c_out, k, beta, ws, stream);
    }
  }

  if (interleave_t2) {
    ops::f32_bias_interleave_t2(y_f32.data, w.b, out, frames, hw, w.c_out / 2, stream);
  } else {
    ops::f32_bias_to_bf16(y_f32.data, w.b, residual, out, frames * hw, w.c_out, stream);
  }
  if (update_cache && slot != nullptr) update_causal_cache(*slot, x, frames, h, w_dim, stream);
}

void run_res_block(nn::Ctx& c, const ResBlockWeights& b, const __nv_bfloat16* x, int frames, int h, int w,
                   __nv_bfloat16* out, CacheSlot* slots, int& slot_idx, bool update_cache, cudaStream_t stream) {
  auto sc = c.scope();
  const int rows = frames * h * w;
  const int in_c = b.norm1.c;
  const int out_c = b.norm2.c;
  auto norm_in = c.alloc<__nv_bfloat16>(rows, in_c);
  auto mid = c.alloc<__nv_bfloat16>(rows, out_c);
  if (!c.is_measuring()) ops::rms_norm_3d(x, b.norm1.gamma, norm_in.data, rows, in_c, true, stream);
  CacheSlot* s0 = slots != nullptr ? &slots[slot_idx++] : nullptr;
  run_causal_conv3d(c, b.conv1, norm_in.data, frames, h, w, mid.data, s0, update_cache, false, stream);

  auto norm_mid = c.alloc<__nv_bfloat16>(rows, out_c);
  if (!c.is_measuring()) ops::rms_norm_3d(mid.data, b.norm2.gamma, norm_mid.data, rows, out_c, true, stream);
  CacheSlot* s1 = slots != nullptr ? &slots[slot_idx++] : nullptr;
  const __nv_bfloat16* fused_res = (in_c == out_c) ? x : nullptr;
  run_causal_conv3d(c, b.conv2, norm_mid.data, frames, h, w, out, s1, update_cache, false, stream, fused_res);

  if (in_c != out_c) {
    run_conv1x1(c, b.shortcut, x, rows, out, out, stream);
  }
}

const __nv_bfloat16* run_stage_blocks(nn::Ctx& c, const StageWeights& stage, const __nv_bfloat16* x_in, int t_in,
                                      int h_in, int w_in, __nv_bfloat16* out, CacheSlot* slots, int& slot_idx,
                                      bool update_cache, cudaStream_t stream) {
  const int n_blocks = int(stage.blocks.size());
  const int rows = t_in * h_in * w_in;
  const int scratch_count = stage.has_resample ? n_blocks : (n_blocks - 1);
  auto buf_a = (scratch_count >= 1) ? c.alloc<__nv_bfloat16>(rows, stage.out_c) : nn::Tensor<__nv_bfloat16>{};
  auto buf_b = (scratch_count >= 2) ? c.alloc<__nv_bfloat16>(rows, stage.out_c) : nn::Tensor<__nv_bfloat16>{};

  const __nv_bfloat16* cur = x_in;
  for (int r = 0; r < n_blocks; ++r) {
    __nv_bfloat16* dst =
        (!stage.has_resample && r + 1 == n_blocks) ? out : ((r & 1) == 0 ? buf_a.data : buf_b.data);
    run_res_block(c, stage.blocks[std::size_t(r)], cur, t_in, h_in, w_in, dst, slots, slot_idx, update_cache, stream);
    cur = dst;
  }
  return cur;
}

void run_attn_block(nn::Ctx& c, const AttnWeights& a, const __nv_bfloat16* x, int frames, int h, int w,
                    __nv_bfloat16* out, cudaStream_t stream) {
  auto sc = c.scope();
  const int seq = h * w;
  const int seq_pad = round_up(seq, 8);
  const int dim = a.norm.c;
  const int q_tile = std::min(seq, k_attn_q_tile);

  auto x_norm = c.alloc<__nv_bfloat16>(frames * seq, dim);
  auto qkv = c.alloc<__nv_bfloat16>(frames * seq_pad, dim * 3);
  auto attn_out = c.alloc<__nv_bfloat16>(frames * seq, dim);
  auto scores = c.alloc<float>(q_tile, seq_pad);
  auto probs = c.alloc<__nv_bfloat16>(q_tile, seq_pad);
  auto ws = c.alloc_ws(k_blas_ws_bytes);

  if (!c.is_measuring()) ops::rms_norm_3d(x, a.norm.gamma, x_norm.data, frames * seq, dim, false, stream);
  for (int ti = 0; ti < frames; ++ti) {
    __nv_bfloat16* qkv_t = qkv.data + std::size_t(ti) * seq_pad * (dim * 3);
    run_conv1x1(c, a.to_qkv, x_norm.data + std::size_t(ti) * seq * dim, seq, qkv_t, nullptr, stream);
    if (!c.is_measuring() && seq_pad > seq) {
      CUDA_CHECK(cudaMemsetAsync(qkv_t + std::size_t(seq) * (dim * 3), 0,
                                 std::size_t(seq_pad - seq) * (dim * 3) * sizeof(__nv_bfloat16), stream));
    }
  }

  if (!c.is_measuring()) {
    const float scale = 1.0f / std::sqrt(float(dim));
    const std::int64_t qkv_ld = std::int64_t(dim) * 3;
    linear::DenseGemm g_qk = make_bf16_gemm_f32(0, seq_pad, dim, ws);
    g_qk.ldx = qkv_ld;
    g_qk.ldy = seq_pad;
    g_qk.ldw = qkv_ld;
    g_qk.alpha = scale;

    linear::DenseGemm g_pv{
        .n = dim,
        .k = seq_pad,
        .ab_type = CUDA_R_16BF,
        .cd_type = CUDA_R_16BF,
        .compute = CUBLAS_COMPUTE_32F,
        .ldx = seq_pad,
        .ldy = dim,
        .workspace = ws.data,
        .workspace_bytes = ws.bytes,
        .ldw = qkv_ld,
        .trans_w = false,
    };

    for (int ti = 0; ti < frames; ++ti) {
      const __nv_bfloat16* q_base = qkv.data + std::size_t(ti) * seq_pad * (dim * 3);
      g_qk.w = q_base + dim;
      g_pv.w = q_base + dim * 2;
      for (int q0 = 0; q0 < seq; q0 += q_tile) {
        const int qb = std::min(q_tile, seq - q0);
        g_qk.m = qb;
        g_qk.x = q_base + std::size_t(q0) * qkv_ld;
        g_qk.y = scores.data;
        linear::dense_gemm(g_qk, stream);
        ops::softmax_rows_to_bf16(scores.data, probs.data, qb, seq, seq_pad, stream);
        g_pv.m = qb;
        g_pv.x = probs.data;
        g_pv.y = attn_out.data + (std::size_t(ti) * seq + q0) * dim;
        linear::dense_gemm(g_pv, stream);
      }
    }
  }
  run_conv1x1(c, a.proj, attn_out.data, frames * seq, out, x, stream);
}

}

}
