#include "common/gpu_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "common/wan_vae_fixtures.h"
#include "models/wan_vae/kernels/ops.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
using namespace tela::wan_vae;

namespace {

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  check::require(a.size() == b.size(), "max_abs_diff: size mismatch");
  float mx = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    check::require(std::isfinite(a[i]) && std::isfinite(b[i]), "max_abs_diff: non-finite value");
    mx = std::max(mx, std::abs(a[i] - b[i]));
  }
  return mx;
}

std::vector<float> make_wave(std::size_t n, float scale, int seed_off) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = scale * std::sin(0.173f * float(i + std::size_t(seed_off)) + 0.031f * float((i * 7 + seed_off) % 97));
  }
  return v;
}

void test_patchify_unpatchify(cudaStream_t stream) {
  constexpr int t = 2, h = 8, w = 10;
  std::vector<float> rgb(std::size_t(t) * 3 * h * w);
  for (int f = 0; f < t; ++f) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const std::size_t idx = ((std::size_t(f) * 3 + c) * h + y) * w + x;
          rgb[idx] = float(((f * 3 + c) * 17 + y * 3 + x) % 101 - 50) / 64.0f;
        }
      }
    }
  }
  test_gpu::DeviceBuf<float> d_in(rgb.size()), d_out(rgb.size());
  test_gpu::DeviceBuf<__nv_bfloat16> d_patch(std::size_t(t) * (h / 2) * (w / 2) * 12);
  test_gpu::upload_vec(d_in.ptr, rgb, stream);
  ops::patchify2(d_in.ptr, d_patch.ptr, t, h, w, 0, 0, h, w, stream);

  const auto patch_h = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_patch.ptr, d_patch.count, stream));
  for (int f = 0; f < t; ++f) {
    for (int py = 0; py < h / 2; ++py) {
      for (int px = 0; px < w / 2; ++px) {
        for (int c = 0; c < 3; ++c) {
          for (int r = 0; r < 2; ++r) {
            for (int q = 0; q < 2; ++q) {
              const int out_c = c * 4 + r * 2 + q;
              const std::size_t p_idx = ((std::size_t(f) * (h / 2) + py) * (w / 2) + px) * 12 + out_c;
              const std::size_t r_idx = ((std::size_t(f) * 3 + c) * h + (py * 2 + q)) * w + (px * 2 + r);
              const float want = __bfloat162float(__float2bfloat16_rn(rgb[r_idx]));
              check::require(patch_h[p_idx] == want, "patchify2 (c r q) order mismatch");
            }
          }
        }
      }
    }
  }

  ops::FeatherSpec feather{};
  ops::unpatchify2(d_patch.ptr, d_out.ptr, nullptr, t, h, w, h, w, feather, false, false, stream);
  const auto roundtrip = test_gpu::download_vec<float>(d_out.ptr, rgb.size(), stream);
  const auto want_rt = test_gpu::to_f32(test_gpu::to_bf16(rgb));
  check::require(max_abs_diff(roundtrip, want_rt) == 0.0f, "unpatchify2 exact inverse failed");
}

void test_rms_norm(cudaStream_t stream) {
  constexpr int rows = 37, cols = 160;
  auto x_f32 = make_wave(std::size_t(rows) * cols, 250.0f, 11);
  for (int c = 0; c < cols; ++c) x_f32[std::size_t(c)] = 0.0f;
  for (int c = 0; c < cols; ++c) x_f32[std::size_t(cols) + c] *= 1e-6f;
  const auto x_bf = test_gpu::to_bf16(x_f32);
  const auto x_q = test_gpu::to_f32(x_bf);
  const auto gamma = make_wave(cols, 0.5f, 3);

  test_gpu::DeviceBuf<__nv_bfloat16> d_x(x_bf.size()), d_y(x_bf.size());
  test_gpu::DeviceBuf<float> d_g(gamma.size());
  test_gpu::upload_vec(d_x.ptr, x_bf, stream);
  test_gpu::upload_vec(d_g.ptr, gamma, stream);

  for (bool silu : {false, true}) {
    ops::rms_norm_3d(d_x.ptr, d_g.ptr, d_y.ptr, rows, cols, silu, stream);
    const auto got = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y.ptr, d_y.count, stream));
    std::vector<float> ref(got.size());
    const double scale = std::sqrt(double(cols));
    for (int r = 0; r < rows; ++r) {
      double sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double v = double(x_q[std::size_t(r) * cols + c]);
        sq += v * v;
      }
      const double denom = std::max(std::sqrt(sq), 1e-12);
      for (int c = 0; c < cols; ++c) {
        double v = double(x_q[std::size_t(r) * cols + c]) * (scale / denom) * double(gamma[std::size_t(c)]);
        if (silu) v = v / (1.0 + std::exp(-v));
        ref[std::size_t(r) * cols + c] = float(v);
      }
    }
    const float err = max_abs_diff(got, ref);
    check::require(err < 2e-2f, "rms_norm_3d parity failed: max_abs=" + std::to_string(err));
    for (int c = 0; c < cols; ++c) check::require(got[std::size_t(c)] == 0.0f, "rms_norm_3d zero row must be zero");
  }
}

void test_avg_down_and_dup_up(cudaStream_t stream) {
  for (int t_in : {1, 4}) {
    constexpr int h = 4, w = 4, ci = 8, co = 16, ft = 2, fs = 2;
    const auto x_bf = test_gpu::to_bf16(make_wave(std::size_t(t_in) * h * w * ci, 1.5f, 5 + t_in));
    const auto x_q = test_gpu::to_f32(x_bf);
    const int pad_t = (ft - (t_in % ft)) % ft;
    const int t_out = (t_in + pad_t) / ft;
    const int grp = (ci * ft * fs * fs) / co;

    test_gpu::DeviceBuf<__nv_bfloat16> d_x(x_bf.size()), d_y(std::size_t(t_out) * (h / fs) * (w / fs) * co);
    test_gpu::upload_vec(d_x.ptr, x_bf, stream);
    ops::avg_down_3d(d_x.ptr, d_y.ptr, t_in, h, w, ci, co, ft, fs, false, stream);
    const auto got = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y.ptr, d_y.count, stream));

    std::vector<float> ref(got.size(), 0.0f);
    for (int to = 0; to < t_out; ++to) {
      for (int ho = 0; ho < h / fs; ++ho) {
        for (int wo = 0; wo < w / fs; ++wo) {
          for (int c = 0; c < co; ++c) {
            double acc = 0.0;
            for (int g = 0; g < grp; ++g) {
              int flat = c * grp + g;
              const int dw = flat % fs;
              flat /= fs;
              const int dh = flat % fs;
              flat /= fs;
              const int dt = flat % ft;
              const int ic = flat / ft;
              const int ti = to * ft + dt - pad_t;
              if (ti >= 0) acc += x_q[((std::size_t(ti) * h + (ho * fs + dh)) * w + (wo * fs + dw)) * ci + ic];
            }
            ref[((std::size_t(to) * (h / fs) + ho) * (w / fs) + wo) * co + c] = float(acc / grp);
          }
        }
      }
    }
    check::require(max_abs_diff(got, ref) < 1e-2f, "avg_down_3d mismatch");
  }

  for (bool first_chunk : {true, false}) {
    constexpr int t_in = 1, h = 3, w = 4, ci = 16, co = 8, ft = 1, fs = 2;
    const auto x_bf = test_gpu::to_bf16(make_wave(std::size_t(t_in) * h * w * ci, 1.5f, 23));
    const auto x_q = test_gpu::to_f32(x_bf);
    const int repeats = (co * ft * fs * fs) / ci;
    const int t_start = first_chunk ? (ft - 1) : 0;
    const int t_out = t_in * ft - t_start;
    test_gpu::DeviceBuf<__nv_bfloat16> d_x(x_bf.size()), d_y(std::size_t(t_out) * (h * fs) * (w * fs) * co);
    test_gpu::upload_vec(d_x.ptr, x_bf, stream);
    ops::dup_up_3d(d_x.ptr, d_y.ptr, t_in, h, w, ci, co, ft, fs, first_chunk, false, stream);
    const auto got = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y.ptr, d_y.count, stream));

    std::vector<float> ref(got.size());
    for (int to = 0; to < t_out; ++to) {
      for (int ho = 0; ho < h * fs; ++ho) {
        for (int wo = 0; wo < w * fs; ++wo) {
          for (int c = 0; c < co; ++c) {
            const int tf = to + t_start;
            const int flat = ((c * ft + (tf % ft)) * fs + (ho % fs)) * fs + (wo % fs);
            const int ic = flat / repeats;
            ref[((std::size_t(to) * (h * fs) + ho) * (w * fs) + wo) * co + c] =
                x_q[((std::size_t(tf / ft) * h + (ho / fs)) * w + (wo / fs)) * ci + ic];
          }
        }
      }
    }
    check::require(max_abs_diff(got, ref) == 0.0f, "dup_up_3d mismatch");
  }
}

void test_causal_conv3d_streaming(cudaStream_t stream) {
  constexpr int t_tot = 5, h = 4, w = 4, ci = 16, co = 16;
  const auto x_bf = test_gpu::to_bf16(make_wave(std::size_t(t_tot) * h * w * ci, 0.8f, 91));
  const auto wt_bf = test_gpu::to_bf16(make_wave(std::size_t(3) * co * 9 * ci, 0.12f, 103));
  const auto bias = make_wave(co, 0.05f, 107);

  test_gpu::DeviceBuf<__nv_bfloat16> d_x(x_bf.size()), d_w(wt_bf.size()), d_y_whole(x_bf.size()),
      d_y_chunk(x_bf.size()), d_cache(std::size_t(2) * h * w * ci);
  test_gpu::DeviceBuf<float> d_b(bias.size());
  test_gpu::upload_vec(d_x.ptr, x_bf, stream);
  test_gpu::upload_vec(d_w.ptr, wt_bf, stream);
  test_gpu::upload_vec(d_b.ptr, bias, stream);

  detail::ConvWeights cw{.w = d_w.ptr, .b = d_b.ptr, .c_out = co, .c_in = ci, .kt = 3, .kh = 3, .kw = 3};
  nn::Ctx m = nn::Ctx::measure();
  detail::run_causal_conv3d(m, cw, nullptr, t_tot, h, w, nullptr, nullptr, false, false, nullptr);
  Arena scratch;
  scratch.resize(std::max<std::size_t>(m.total_bytes(), 256));

  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    detail::run_causal_conv3d(c, cw, d_x.ptr, t_tot, h, w, d_y_whole.ptr, nullptr, false, false, stream);
  }
  {
    CacheSlot slot{.data = d_cache.ptr, .h = h, .w = w, .c = ci, .max_frames = 2, .frames = 0, .kind = CacheKind::empty};
    const std::size_t f_elems = std::size_t(h) * w * ci;
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    detail::run_causal_conv3d(c, cw, d_x.ptr, 1, h, w, d_y_chunk.ptr, &slot, true, false, stream);
    detail::run_causal_conv3d(c, cw, d_x.ptr + f_elems, 4, h, w, d_y_chunk.ptr + f_elems, &slot, true, false, stream);
  }

  const auto y_whole = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y_whole.ptr, d_y_whole.count, stream));
  const auto y_chunk = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y_chunk.ptr, d_y_chunk.count, stream));
  check::require(max_abs_diff(y_whole, y_chunk) < 1e-4f, "CausalConv3d streaming (1+4) vs whole mismatch");

  {
    CacheSlot rep_slot{.data = d_cache.ptr, .h = h, .w = w, .c = ci, .max_frames = 2, .frames = 0, .kind = CacheKind::rep};
    test_gpu::DeviceBuf<__nv_bfloat16> d_y1(std::size_t(h) * w * co), d_y2(std::size_t(h) * w * co);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    detail::run_causal_conv3d(c, cw, d_x.ptr, 1, h, w, d_y1.ptr, &rep_slot, true, false, stream);
    check::require(rep_slot.kind == CacheKind::frames && rep_slot.frames == 2, "Rep sentinel did not promote to 2 frames");
    detail::run_causal_conv3d(c, cw, d_x.ptr + std::size_t(h) * w * ci, 1, h, w, d_y2.ptr, &rep_slot, true, false, stream);
    const auto got2 = test_gpu::to_f32(test_gpu::download_vec<__nv_bfloat16>(d_y2.ptr, d_y2.count, stream));
    const std::vector<float> ref2(y_whole.begin() + std::ptrdiff_t(h * w * co),
                                  y_whole.begin() + std::ptrdiff_t(2 * h * w * co));
    check::require(max_abs_diff(got2, ref2) < 1e-4f, "Rep sentinel causal frame 1 mismatch");
  }
}

void test_synthetic_end_to_end(cudaStream_t stream) {
  check::ScratchDir tmp("wan_vae_synth");
  const auto enc_path = tmp.dir / "synth_enc.safetensors";
  const auto dec_ema_path = tmp.dir / "synth_lightvae.safetensors";
  const auto dec_full_path = tmp.dir / "synth_teacher_dec.safetensors";
  test_gpu::Rng rng(0x3A20u);
  wan_synth::write_wan_encoder(enc_path, 48, 16, rng, 0.25);
  wan_synth::write_wan_decoder(dec_ema_path, 48, 16, true, true, rng, 0.25);
  wan_synth::write_wan_decoder(dec_full_path, 48, 16, false, false, rng, 0.25);

  {
    const Safetensors st_e(enc_path);
    const Config ce = Config::load(st_e);
    check::require(ce.has_encoder && !ce.has_decoder && ce.z_dim == 48 && ce.enc_dim == 16 && ce.enc_res_blocks == 2,
                   "Config::load encoder mismatch");
    const Safetensors st_d(dec_ema_path);
    const Config cd = Config::load(st_d);
    check::require(cd.has_decoder && cd.use_ema && cd.is_student && cd.z_dim == 48 && cd.dec_dim == 16 &&
                       cd.dec_res_blocks == 3,
                   "Config::load LightVAE EMA mismatch");
    const Safetensors st_f(dec_full_path);
    const Config cf = Config::load(st_f);
    check::require(cf.has_decoder && !cf.use_ema && !cf.is_student && cf.dec_dim == 16,
                   "Config::load teacher decoder mismatch");
  }

  auto enc = Encoder::load(enc_path, stream);
  auto dec = Decoder::load(dec_ema_path, stream);
  auto dec_teacher = Decoder::load(dec_full_path, stream);

  constexpr int h = 64, w = 64, lat_h = h / 16, lat_w = w / 16;
  const auto rgb9 = make_wave(std::size_t(9) * 3 * h * w, 0.9f, 5);
  test_gpu::DeviceBuf<float> d_rgb9(rgb9.size());
  test_gpu::upload_vec(d_rgb9.ptr, rgb9, stream);

  Arena scratch;
  const std::size_t sb = std::max({enc->scratch_bytes(9, h, w), enc->frame_scratch_bytes(h, w),
                                   dec->scratch_bytes(3, lat_h, lat_w), dec->scratch_bytes(1, lat_h, lat_w, true)});
  scratch.resize(sb);

  test_gpu::DeviceBuf<float> d_lat1_a(std::size_t(48) * lat_h * lat_w);
  test_gpu::DeviceBuf<float> d_lat1_b(std::size_t(48) * lat_h * lat_w);
  {
    nn::Ctx c1 = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    enc->encode_frame(c1, d_rgb9.ptr, h, w, d_lat1_a.ptr, stream);
    nn::Ctx c2 = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    enc->encode(c2, d_rgb9.ptr, 1, h, w, d_lat1_b.ptr, nullptr, stream);
  }
  const auto lat1_a = test_gpu::download_vec<float>(d_lat1_a.ptr, d_lat1_a.count, stream);
  const auto lat1_b = test_gpu::download_vec<float>(d_lat1_b.ptr, d_lat1_b.count, stream);
  check::require(max_abs_diff(lat1_a, lat1_b) == 0.0f, "encode_frame vs encode(t=1) must be bit-exact");

  test_gpu::DeviceBuf<float> d_lat3_whole(std::size_t(48) * 3 * lat_h * lat_w);
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    enc->encode(c, d_rgb9.ptr, 9, h, w, d_lat3_whole.ptr, nullptr, stream);
  }
  const auto lat3_whole = test_gpu::download_vec<float>(d_lat3_whole.ptr, d_lat3_whole.count, stream);

  StreamState enc_state;
  std::vector<float> lat3_stream(lat3_whole.size(), 0.0f);
  const std::size_t rgb_f = std::size_t(3) * h * w;
  const int chunk_f[3] = {1, 4, 4};
  const int chunk_off[3] = {0, 1, 5};
  test_gpu::DeviceBuf<float> d_lat_ch(std::size_t(48) * lat_h * lat_w);
  for (int i = 0; i < 3; ++i) {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    enc->encode(c, d_rgb9.ptr + std::size_t(chunk_off[i]) * rgb_f, chunk_f[i], h, w, d_lat_ch.ptr, &enc_state, stream);
    const auto got = test_gpu::download_vec<float>(d_lat_ch.ptr, d_lat_ch.count, stream);
    for (int ch = 0; ch < 48; ++ch) {
      for (int p = 0; p < lat_h * lat_w; ++p) {
        lat3_stream[(std::size_t(ch) * 3 + i) * (lat_h * lat_w) + p] = got[std::size_t(ch) * (lat_h * lat_w) + p];
      }
    }
  }
  check::require(max_abs_diff(lat3_whole, lat3_stream) < 1e-4f, "Encoder streaming vs whole 9f mismatch");

  test_gpu::DeviceBuf<float> d_dec_whole(std::size_t(9) * rgb_f);
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dec->decode(c, d_lat3_whole.ptr, 3, lat_h, lat_w, d_dec_whole.ptr, nullptr, stream);
  }
  const auto dec_whole = test_gpu::download_vec<float>(d_dec_whole.ptr, d_dec_whole.count, stream);

  StreamState dec_state;
  std::vector<float> dec_stream;
  dec_stream.reserve(dec_whole.size());
  for (int i = 0; i < 3; ++i) {
    std::vector<float> z_i(std::size_t(48) * lat_h * lat_w);
    for (int ch = 0; ch < 48; ++ch) {
      for (int p = 0; p < lat_h * lat_w; ++p) {
        z_i[std::size_t(ch) * (lat_h * lat_w) + p] = lat3_whole[(std::size_t(ch) * 3 + i) * (lat_h * lat_w) + p];
      }
    }
    test_gpu::upload_vec(d_lat_ch.ptr, z_i, stream);
    const int out_f = Decoder::output_frames(1, &dec_state);
    test_gpu::DeviceBuf<float> d_out_i(std::size_t(out_f) * rgb_f);
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xFF, scratch.capacity(), stream));
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dec->decode(c, d_lat_ch.ptr, 1, lat_h, lat_w, d_out_i.ptr, &dec_state, stream);
    check::require(!overlaps(reinterpret_cast<const void*>(dec_state.arena_address()), dec_state.arena_bytes(),
                             scratch.at(0), scratch.capacity()),
                   "StreamState arena overlapped nn::Ctx scratch arena");
    const auto got_i = test_gpu::download_vec<float>(d_out_i.ptr, d_out_i.count, stream);
    dec_stream.insert(dec_stream.end(), got_i.begin(), got_i.end());
  }
  check::require(max_abs_diff(dec_whole, dec_stream) < 1e-4f,
                 "Decoder streaming (1+1+1) with poisoned scratch vs whole mismatch");

  test_gpu::DeviceBuf<float> d_dec_tiled(std::size_t(1) * rgb_f);
  const std::size_t tile_sb = dec_teacher->scratch_bytes(1, lat_h, lat_w, false, 32);
  if (tile_sb > scratch.capacity()) scratch.resize(tile_sb);
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dec_teacher->decode(c, d_lat1_a.ptr, 1, lat_h, lat_w, d_dec_tiled.ptr, nullptr, stream, 32);
  }
  const auto dec_tiled = test_gpu::download_vec<float>(d_dec_tiled.ptr, d_dec_tiled.count, stream);
  for (float v : dec_tiled) check::require(std::isfinite(v) && v >= -1.0f && v <= 1.0f, "tiled decode bounds failed");

  check::require(!check::error_of([&] {
                   nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
                   enc->encode(c, d_rgb9.ptr, 2, h, w, d_lat1_a.ptr, nullptr, stream);
                 }).empty(),
                 "expected throw on invalid frame count 2");
  check::require(!check::error_of([&] {
                   nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
                   dec->decode(c, d_lat1_a.ptr, 1, lat_h + 1, lat_w, d_dec_tiled.ptr, &dec_state, stream);
                 }).empty(),
                 "expected throw on active StreamState geometry mismatch");

  dec_state.reset(stream);
  check::require(!dec_state.started(), "StreamState::reset did not clear started flag");
  enc->free_vram(stream);
  dec->free_vram(stream);
  dec_teacher->free_vram(stream);
  check::require(!enc->is_loaded() && !dec->is_loaded(), "free_vram did not mark unloaded");
}

void test_stream_state_config_validation(cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));

  for (bool is_decoder : {false, true}) {
    Config base{};
    base.z_dim = 48;
    base.enc_dim = 16;
    base.dec_dim = 16;
    base.enc_res_blocks = 2;
    base.dec_res_blocks = 3;

    StreamState state;
    const int th = is_decoder ? 4 : 32;
    const int tw = is_decoder ? 4 : 32;
    state.ensure_configured(base, is_decoder, 1, th, tw, dev, stream);
    state.mark_started();
    const std::uintptr_t addr0 = state.arena_address();

    state.ensure_configured(base, is_decoder, 1, th, tw, dev, stream);
    check::require(state.arena_address() == addr0, "StreamState reallocated on identical config");

    Config diff_mult = base;
    diff_mult.dim_mult = {1, 2, 2, 4};
    check::require(!check::error_of([&] {
                     state.ensure_configured(diff_mult, is_decoder, 1, th, tw, dev, stream);
                   }).empty(),
                   "active StreamState did not reject dim_mult mismatch");

    Config diff_temp = base;
    if (is_decoder) diff_temp.temporal_upsample = {true, false, false};
    else diff_temp.temporal_downsample = {true, true, true};
    check::require(!check::error_of([&] {
                     state.ensure_configured(diff_temp, is_decoder, 1, th, tw, dev, stream);
                   }).empty(),
                   "active StreamState did not reject temporal schedule mismatch");

    state.reset(stream);
    state.ensure_configured(diff_mult, is_decoder, 1, th, tw, dev, stream);
    state.ensure_configured(diff_temp, is_decoder, 1, th, tw, dev, stream);
    state.release(stream);
  }
}

void test_real_checkpoints_if_set(cudaStream_t stream) {
  const std::string wan_env = os::env_var("WAN_VAE_PATH");
  const std::string light_env = os::env_var("LIGHTVAE_PATH");
  if (wan_env.empty() || light_env.empty()) {
    std::printf("wan_vae_parity: real-checkpoint test skipped (set WAN_VAE_PATH & LIGHTVAE_PATH)\n");
    return;
  }
  check::require(std::filesystem::exists(wan_env) && std::filesystem::exists(light_env),
                 "WAN_VAE_PATH or LIGHTVAE_PATH does not exist");

  auto enc = Encoder::load(wan_env, stream);
  auto dec = Decoder::load(light_env, stream);
  check::require(enc->config().z_dim == 48 && enc->config().enc_dim == 160, "real Wan2.2 encoder config mismatch");
  check::require(dec->config().z_dim == 48 && dec->config().dec_dim == 64 && dec->config().use_ema,
                 "real LightVAE decoder config mismatch");

  const std::size_t sb_1080p = dec->scratch_bytes(1, 68, 120, true);
  std::printf("wan_vae_parity: LightVAE 1080p tiled scratch=%.1f MiB\n", double(sb_1080p) / (1024.0 * 1024.0));
  check::require(sb_1080p < (std::size_t(1536) << 20), "LightVAE 1080p tiled scratch exceeded 1.5 GiB");

  constexpr int h = 256, w = 256, lat_h = h / 16, lat_w = w / 16;
  std::vector<float> rgb5(std::size_t(5) * 3 * h * w);
  for (int t = 0; t < 5; ++t) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const float fy = float(y) / float(h);
          const float fx = float(x) / float(w);
          const float ft = float(t) * 0.25f;
          const float val = 0.5f * std::sin(6.283185f * (fy * (1.0f + 0.5f * c) + ft * 0.2f)) *
                                std::cos(6.283185f * (fx * (1.5f + 0.25f * c) - ft * 0.15f)) +
                            0.25f * std::sin(6.283185f * (fx + fy + 0.3f * c));
          rgb5[((std::size_t(t) * 3 + c) * h + y) * w + x] = val;
        }
      }
    }
  }
  test_gpu::DeviceBuf<float> d_rgb5(rgb5.size()), d_lat2(std::size_t(48) * 2 * lat_h * lat_w), d_recon(rgb5.size());
  test_gpu::upload_vec(d_rgb5.ptr, rgb5, stream);

  Arena scratch;
  scratch.resize(std::max(enc->scratch_bytes(5, h, w), dec->scratch_bytes(2, lat_h, lat_w)));
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    enc->encode(c, d_rgb5.ptr, 5, h, w, d_lat2.ptr, nullptr, stream);
  }
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dec->decode(c, d_lat2.ptr, 2, lat_h, lat_w, d_recon.ptr, nullptr, stream);
  }
  const auto recon = test_gpu::download_vec<float>(d_recon.ptr, d_recon.count, stream);
  double mse = 0.0;
  for (std::size_t i = 0; i < rgb5.size(); ++i) {
    check::require(std::isfinite(recon[i]) && recon[i] >= -1.0f && recon[i] <= 1.0f, "real decode out of bounds");
    const double d = double(recon[i]) - double(rgb5[i]);
    mse += d * d;
  }
  mse /= double(rgb5.size());
  const double psnr = mse > 0.0 ? 10.0 * std::log10(4.0 / mse) : 99.0;
  std::printf("wan_vae_parity: real 5f 256x256 roundtrip PSNR=%.2f dB\n", psnr);
  check::require(psnr > 18.0, "real roundtrip PSNR unexpectedly low");
}

}

int main() {
  return test_gpu::run("wan_vae_parity", [] {
    {
      gpu::Stream stream = gpu::Stream::create(true, true);
      test_patchify_unpatchify(stream);
      test_rms_norm(stream);
      test_avg_down_and_dup_up(stream);
      test_causal_conv3d_streaming(stream);
      test_stream_state_config_validation(stream);
      test_synthetic_end_to_end(stream);
      gpu::sync_download(stream);
    }
    test_gpu::VramScope vram;
    {
      gpu::Stream stream = gpu::Stream::create(true, true);
      test_synthetic_end_to_end(stream);
      test_real_checkpoints_if_set(stream);
      gpu::sync_download(stream);
    }
    vram.check_clean("wan_vae_parity");
  });
}
