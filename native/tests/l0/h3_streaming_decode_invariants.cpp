#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/spill_file.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "models/h3/audio_vae.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae.h"

#include <nlohmann/json.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

void write_synthetic_int8_video_vae(const fs::path& dst) {
  constexpr std::size_t k_max_w = std::size_t(vae::k_dec_ff_w1_dim) * vae::k_dec_dim;
  std::vector<std::byte> slab(k_max_w);
  for (std::size_t i = 0; i < slab.size(); ++i)
    slab[i] = static_cast<std::byte>(static_cast<std::int8_t>((int((i * 131u + 17u) % 9u) - 4)));

  std::vector<std::byte> tail;
  auto append_raw = [&](const void* src, std::size_t bytes) -> std::pair<std::size_t, std::size_t> {
    const std::size_t off = slab.size() + tail.size();
    const auto* p = static_cast<const std::byte*>(src);
    tail.insert(tail.end(), p, p + bytes);
    return {off, off + bytes};
  };
  auto append_f32 = [&](std::size_t n, float val) {
    std::vector<float> v(n, val);
    return append_raw(v.data(), v.size() * sizeof(float));
  };
  auto append_bf16 = [&](std::size_t n, float val) {
    std::vector<__nv_bfloat16> v(n, __float2bfloat16(val));
    return append_raw(v.data(), v.size() * sizeof(__nv_bfloat16));
  };
  auto append_f16 = [&](std::size_t n, float val) {
    std::vector<__half> v(n, __float2half(val));
    return append_raw(v.data(), v.size() * sizeof(__half));
  };

  nlohmann::json hdr = nlohmann::json::object();
  auto add = [&](const std::string& name, const char* dtype, std::vector<std::int64_t> shape,
                 std::pair<std::size_t, std::size_t> range) {
    hdr[name] = {{"dtype", dtype}, {"shape", std::move(shape)}, {"data_offsets", {range.first, range.second}}};
  };

  const auto zero_24 = append_f32(vae::k_latent_channels, 0.f);
  const auto one_24 = append_f32(vae::k_latent_channels, 1.f);
  std::vector<float> eye24(std::size_t(vae::k_latent_channels) * vae::k_latent_channels, 0.f);
  for (int i = 0; i < vae::k_latent_channels; ++i) eye24[std::size_t(i) * vae::k_latent_channels + i] = 1.f;
  const auto post_q_w = append_raw(eye24.data(), eye24.size() * sizeof(float));
  const auto x_emb_w = append_f32(std::size_t(vae::k_dec_dim) * vae::k_latent_channels, 0.02f);
  const auto dim_zero_f32 = append_f32(vae::k_dec_dim, 0.f);
  const auto dim_one_f32 = append_f32(vae::k_dec_dim, 1.f);
  const auto reg_tok = append_f32(std::size_t(vae::k_dec_reg_tokens) * vae::k_dec_dim, 0.01f);
  const auto proj_w = append_f16(std::size_t(vae::k_dec_proj_out_dim) * vae::k_dec_dim, 0.005f);
  const auto proj_b = append_f32(vae::k_dec_proj_out_dim, 0.f);

  const auto scale_qkv = append_f32(vae::k_dec_qkv_dim, 0.002f);
  const auto scale_dim = append_f32(vae::k_dec_dim, 0.002f);
  const auto scale_w1 = append_f32(vae::k_dec_ff_w1_dim, 0.002f);
  const auto bias_qkv = append_bf16(vae::k_dec_qkv_dim, 0.f);
  const auto bias_dim = append_bf16(vae::k_dec_dim, 0.f);
  const auto bias_w1 = append_bf16(vae::k_dec_ff_w1_dim, 0.f);

  add("latents_mean", "F32", {vae::k_latent_channels}, zero_24);
  add("latents_std", "F32", {vae::k_latent_channels}, one_24);
  add("post_quant_conv.weight", "F32", {vae::k_latent_channels, vae::k_latent_channels, 1, 1, 1}, post_q_w);
  add("post_quant_conv.bias", "F32", {vae::k_latent_channels}, zero_24);
  add("decoder.x_embedder.weight", "F32", {vae::k_dec_dim, vae::k_latent_channels}, x_emb_w);
  add("decoder.x_embedder.bias", "F32", {vae::k_dec_dim}, dim_zero_f32);
  add("decoder.register_tokens", "F32", {1, vae::k_dec_reg_tokens, vae::k_dec_dim}, reg_tok);
  add("decoder.norm_out.weight", "F32", {vae::k_dec_dim}, dim_one_f32);
  add("decoder.norm_out.bias", "F32", {vae::k_dec_dim}, dim_zero_f32);
  add("decoder.proj_out.weight", "F16", {vae::k_dec_proj_out_dim, vae::k_dec_dim}, proj_w);
  add("decoder.proj_out.bias", "F32", {vae::k_dec_proj_out_dim}, proj_b);

  for (int l = 0; l < vae::k_dec_layers; ++l) {
    const std::string p = "decoder.transformer_blocks." + std::to_string(l);
    add(p + ".norm1.weight", "F32", {vae::k_dec_dim}, dim_one_f32);
    add(p + ".norm2.weight", "F32", {vae::k_dec_dim}, dim_one_f32);
    add(p + ".scale1", "F32", {vae::k_dec_dim}, dim_one_f32);
    add(p + ".scale2", "F32", {vae::k_dec_dim}, dim_one_f32);
    add(p + ".attn.to_qkv.weight", "I8", {vae::k_dec_qkv_dim, vae::k_dec_dim},
        {0, std::size_t(vae::k_dec_qkv_dim) * vae::k_dec_dim});
    add(p + ".attn.to_qkv.weight_scale", "F32", {vae::k_dec_qkv_dim}, scale_qkv);
    add(p + ".attn.to_qkv.bias", "BF16", {vae::k_dec_qkv_dim}, bias_qkv);
    add(p + ".attn.to_out.weight", "I8", {vae::k_dec_dim, vae::k_dec_dim},
        {0, std::size_t(vae::k_dec_dim) * vae::k_dec_dim});
    add(p + ".attn.to_out.weight_scale", "F32", {vae::k_dec_dim}, scale_dim);
    add(p + ".attn.to_out.bias", "BF16", {vae::k_dec_dim}, bias_dim);
    add(p + ".ff.w1.weight", "I8", {vae::k_dec_ff_w1_dim, vae::k_dec_dim},
        {0, std::size_t(vae::k_dec_ff_w1_dim) * vae::k_dec_dim});
    add(p + ".ff.w1.weight_scale", "F32", {vae::k_dec_ff_w1_dim}, scale_w1);
    add(p + ".ff.w1.bias", "BF16", {vae::k_dec_ff_w1_dim}, bias_w1);
    add(p + ".ff.w2.weight", "I8", {vae::k_dec_dim, vae::k_dec_ff_dim},
        {0, std::size_t(vae::k_dec_dim) * vae::k_dec_ff_dim});
    add(p + ".ff.w2.weight_scale", "F32", {vae::k_dec_dim}, scale_dim);
    add(p + ".ff.w2.bias", "BF16", {vae::k_dec_dim}, bias_dim);
  }

  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
  std::ofstream f(dst, std::ios::binary);
  require(bool(f), "failed to create synthetic video VAE file");
  f.write(reinterpret_cast<const char*>(&hdr_len), 8);
  f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  f.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
  f.write(reinterpret_cast<const char*>(tail.data()), static_cast<std::streamsize>(tail.size()));
  require(bool(f), "failed to write synthetic video VAE file");
}

void test_streaming_rgb_audio_parity_and_cancel_unwind(const fs::path& vae_path, const fs::path& scratch_dir,
                                                       cudaStream_t stream) {
  auto dec = vae::Decoder::load(vae_path, vae::DecodePrecision::int8);
  require(dec != nullptr, "synthetic vae::Decoder loaded");

  constexpr int k_t = 7, k_h = 2, k_w = 2;
  const int out_f = vae::Decoder::output_frames(k_t);
  require(out_f == 22, "t=7 must decode 22 frames across 2 temporal chunks");
  const int out_h = k_h * 16, out_w = k_w * 16;

  std::vector<float> lat(std::size_t(vae::k_latent_channels) * k_t * k_h * k_w);
  for (std::size_t i = 0; i < lat.size(); ++i)
    lat[i] = 0.25f * std::sin(float(i) * 0.13f) + 0.15f * std::cos(float(i) * 0.07f);

  Arena arena;
  arena.resize(dec->scratch_bytes(k_t, k_h, k_w));

  const std::vector<std::uint8_t> mat_rgb =
      dec->decode(lat.data(), k_t, k_h, k_w, arena.at(0), arena.capacity(), stream);
  require(mat_rgb.size() == os::checked_rgb_bytes(out_f, out_h, out_w), "materialized RGB byte count");

  const int audio_samples = int(std::llround(double(out_f) / 24.0 * audio_vae::k_sample_rate));
  std::vector<float> gen_audio(std::size_t(audio_samples) * 2u);
  std::vector<float> forced_audio(std::size_t(audio_samples) * 2u);
  for (int i = 0; i < audio_samples; ++i) {
    gen_audio[2 * std::size_t(i)] = 0.2f * std::sin(float(i) * 0.05f);
    gen_audio[2 * std::size_t(i) + 1] = 0.2f * std::cos(float(i) * 0.05f);
    forced_audio[2 * std::size_t(i)] = -0.35f * std::sin(float(i) * 0.09f);
    forced_audio[2 * std::size_t(i) + 1] = 0.35f * std::cos(float(i) * 0.09f);
  }
  std::vector<float> spliced_audio = gen_audio;
  const tela_audio_ref forced_ref{forced_audio.data(), audio_samples, audio_vae::k_sample_rate, 2};
  engine::splice_audio_window(spliced_audio, audio_vae::k_sample_rate, forced_ref, audio_samples,
                              engine::AudioWindow{100, 400});

  for (const auto* audio_vec : {&gen_audio, &forced_audio, &spliced_audio}) {
    engine::MemoryFrameSink mem_sink;
    bool opened_before_frame0 = false;
    int seen_frames = 0;
    struct OrderProbeSink final : public engine::FrameSink {
      engine::FrameSink& inner;
      bool& opened_first;
      int& seen;
      OrderProbeSink(engine::FrameSink& i, bool& ob, int& s) : inner(i), opened_first(ob), seen(s) {}
      void open(int w, int h, int f, double fps, const engine::VideoAudioSource& a, int fn = 0, int fd = 0) override {
        require(seen == 0, "sink->open must run BEFORE chunk 0");
        require(a.kind == engine::AudioSourceKind::pcm_f32 && a.pcm.samples > 0, "audio must be decoded before open");
        opened_first = true;
        inner.open(w, h, f, fps, a, fn, fd);
      }
      void write_frame(const std::uint8_t* rgb) override {
        ++seen;
        inner.write_frame(rgb);
      }
      void finish() override { inner.finish(); }
    } probe(mem_sink, opened_before_frame0, seen_frames);

    engine::VideoAudioSource asrc{engine::AudioSourceKind::pcm_f32, {}, {},
                                  {audio_vec->data(), int(audio_vec->size() / 2), audio_vae::k_sample_rate}};
    probe.open(out_w, out_h, out_f, 24.0, asrc);
    std::atomic<bool> cancel{false};
    auto on_frame = [](void* raw, const std::uint8_t* rgb, int) {
      static_cast<engine::FrameSink*>(raw)->write_frame(rgb);
    };
    dec->decode(lat.data(), k_t, k_h, k_w, arena.at(0), arena.capacity(), stream, +on_frame, &probe, &cancel);
    probe.finish();
    require(opened_before_frame0 && seen_frames == out_f, "all streamed frames emitted after audio-first open");
    require(mem_sink.frames() == mat_rgb, "bit-exact RGB parity between materialized and streaming decode");
    require(mem_sink.audio() == *audio_vec && mem_sink.audio_rate() == audio_vae::k_sample_rate,
            "bit-exact audio parity across generate/forced/partial window");
  }

  dec->release_gpu();
  arena.release();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t used_before = cuda::self_used_bytes();
  const std::size_t free_before = cuda::device_vram_info().free_bytes;

  const fs::path cancel_dir = scratch_dir / "cancel_case";
  fs::create_directories(cancel_dir);
  const fs::path out_mp4 = cancel_dir / "cancelled.mp4";
  const bool has_ffmpeg = engine::find_media_tool("ffmpeg").has_value();
  std::atomic<bool> cancel_mid{false};
  int cancel_frames = 0;

  std::string err = check::error_of([&] {
    Arena cancel_arena;
    cancel_arena.resize(dec->scratch_bytes(k_t, k_h, k_w));
    std::optional<engine::VideoWriter> vw;
    engine::MemoryFrameSink fallback_sink;
    engine::FrameSink* target = &fallback_sink;
    if (has_ffmpeg) {
      vw.emplace(out_mp4, engine::VideoWriterOptions{.encode = {16, "yuv420p", "libx264", "ultrafast"},
                                                     .cancel = &cancel_mid});
      target = &*vw;
    }
    target->open(out_w, out_h, out_f, 24.0, {});
    struct CancelCtx {
      engine::FrameSink* sink;
      std::atomic<bool>* flag;
      int* count;
    } cctx{target, &cancel_mid, &cancel_frames};
    auto cb = [](void* raw, const std::uint8_t* rgb, int idx) {
      auto* c = static_cast<CancelCtx*>(raw);
      c->sink->write_frame(rgb);
      ++(*c->count);
      if (idx >= 16) c->flag->store(true, std::memory_order_release);
    };
    dec->decode(lat.data(), k_t, k_h, k_w, cancel_arena.at(0), cancel_arena.capacity(), stream, +cb, &cctx,
                &cancel_mid);
    target->finish();
  });
  require(!err.empty() && err.find("cancel") != std::string::npos,
          "mid-decode chunk-1 cancel must throw cancellation error: " + err);
  require(cancel_frames >= 17 && cancel_frames < out_f, "cancel must fire at chunk-1 boundary");

  for (const auto& entry : fs::directory_iterator(cancel_dir)) {
    const std::string name = parse::utf8_from_path(entry.path().filename());
    require(name.find(".tela.tmp") == std::string::npos && entry.path() != out_mp4,
            "VideoWriter unwind must leave 0 temp files and 0 partial mp4, found: " + name);
  }

  dec->release_gpu();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t used_after = cuda::self_used_bytes();
  require(used_after <= used_before, "mid-decode cancel unwind must leak 0 process VRAM bytes");
  if (!cuda::is_wddm_device()) {
    const std::size_t free_after = cuda::device_vram_info().free_bytes;
    const std::size_t delta_free = free_before > free_after ? (free_before - free_after) : (free_after - free_before);
    require(delta_free == 0, "mid-decode cancel unwind must leak 0 bytes VRAM (delta_free == 0)");
  }
}

void test_canvas_composite_sink_and_spill_parity(const fs::path& scratch_dir) {
  constexpr int k_f = 5, k_h = 64, k_w = 64;
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  std::vector<std::uint8_t> orig(std::size_t(k_f) * frame_bytes);
  std::vector<std::uint8_t> gen(std::size_t(k_f) * frame_bytes);
  std::vector<float> mask(std::size_t(k_f) * k_h * k_w, 0.f);
  for (std::size_t i = 0; i < orig.size(); ++i) {
    orig[i] = static_cast<std::uint8_t>((i * 29 + 11) & 0xFF);
    gen[i] = static_cast<std::uint8_t>((i * 53 + 7) & 0xFF);
  }
  for (int f = 0; f < k_f; ++f)
    for (int y = 16; y < 48; ++y)
      for (int x = 16; x < 48; ++x)
        mask[(std::size_t(f) * k_h + y) * k_w + x] = 1.f;

  {
    models::h3::CanvasState cv;
    cv.active = true, cv.frames = k_f, cv.width = k_w, cv.height = k_h;
    cv.orig_rgb = orig, cv.orig_mask = mask;
    engine::MaskSpec mspec{.feather_px = 4};
    engine::Decoded mat{.frames = gen, .frame_count = k_f, .width = k_w, .height = k_h};
    models::h3::composite_canvas(cv, mspec, mat);

    engine::MemoryFrameSink sink;
    std::vector<std::uint8_t> mid_rgb;
    models::h3::CanvasCompositeSink comp(sink, cv, mspec, &mid_rgb);
    comp.open(k_w, k_h, k_f, 24.0, {});
    for (int f = 0; f < k_f; ++f) comp.write_frame(gen.data() + std::size_t(f) * frame_bytes);
    comp.finish();
    require(sink.frames() == mat.frames, "full inpaint streaming parity must be bit-exact");
    const std::size_t mid_off = std::size_t(k_f / 2) * frame_bytes;
    require(mid_rgb.size() == frame_bytes &&
                std::memcmp(mid_rgb.data(), mat.frames.data() + mid_off, frame_bytes) == 0,
            "middle frame capture must match frame_count / 2 bit-exact");
  }

  {
    models::h3::CanvasState cv;
    cv.active = true, cv.frames = k_f, cv.width = k_w, cv.height = k_h;
    cv.orig_rgb = orig, cv.orig_mask = mask;
    cv.crop_plan = engine::inpaint::plan_facefix_crop(mask, k_f, k_h, k_w, 0.0, 32);
    const std::size_t crop_fb = os::checked_rgb_bytes(1, cv.crop_plan.render_h, cv.crop_plan.render_w);
    std::vector<std::uint8_t> crop_gen(std::size_t(k_f) * crop_fb);
    for (std::size_t i = 0; i < crop_gen.size(); ++i) crop_gen[i] = static_cast<std::uint8_t>((i * 41 + 3) & 0xFF);
    engine::MaskSpec mspec{.feather_px = 3};

    engine::Decoded mat{.frames = crop_gen, .frame_count = k_f, .width = cv.crop_plan.render_w, .height = cv.crop_plan.render_h};
    models::h3::composite_canvas(cv, mspec, mat);

    engine::MemoryFrameSink sink;
    std::vector<std::uint8_t> mid_rgb;
    models::h3::CanvasCompositeSink comp(sink, cv, mspec, &mid_rgb);
    comp.open(cv.crop_plan.render_w, cv.crop_plan.render_h, k_f, 24.0, {});
    for (int f = 0; f < k_f; ++f) comp.write_frame(crop_gen.data() + std::size_t(f) * crop_fb);
    comp.finish();
    require(sink.frames() == mat.frames && comp.out_width() == k_w && comp.out_height() == k_h,
            "facefix streaming paste-back parity must be bit-exact");
    const std::size_t mid_off = std::size_t(k_f / 2) * frame_bytes;
    require(mid_rgb.size() == frame_bytes &&
                std::memcmp(mid_rgb.data(), mat.frames.data() + mid_off, frame_bytes) == 0,
            "facefix middle frame capture must match frame_count / 2 bit-exact");
  }

  {
    auto session = SpillSession::open(scratch_dir / "spill_frames", std::size_t(16) << 20);
    std::vector<SpillRange> ranges;
    for (int f = 0; f < k_f; ++f)
      ranges.push_back(session->write_host(reinterpret_cast<const std::byte*>(orig.data() + std::size_t(f) * frame_bytes),
                                           frame_bytes));
    std::vector<std::uint8_t> back(frame_bytes);
    for (int f = 0; f < k_f; ++f) {
      ranges[static_cast<std::size_t>(f)].file->read_cached(ranges[static_cast<std::size_t>(f)].file_offset,
                                                            back.data(), frame_bytes);
      require(std::memcmp(back.data(), orig.data() + std::size_t(f) * frame_bytes, frame_bytes) == 0,
              "per-frame SpillSession roundtrip must be bit-exact");
    }
  }
}

void test_auto_decode_budget_live_vram(const fs::path& vae_path) {
  auto dec = vae::Decoder::load(vae_path, vae::DecodePrecision::int8);
  require(dec != nullptr, "synthetic vae::Decoder loaded for live VRAM auto budget test");
  dec->set_vram_budget(0);

  constexpr int k_t = 22, k_h = 82, k_w = 46;
  const std::size_t full_bytes =
      vae::Decoder::scratch_bytes_for_limit(k_t, k_h, k_w, vae::DecodePrecision::int8, std::numeric_limits<std::size_t>::max());
  const std::size_t min_bytes = vae::Decoder::scratch_bytes_for_limit(k_t, k_h, k_w, vae::DecodePrecision::int8, 0);
  require(full_bytes > min_bytes && min_bytes > 0, "auto decode budget test requires distinct full and minimal plans");

  const std::size_t target_usable = min_bytes + (full_bytes - min_bytes) / 2;
  const std::size_t live_initial = vram::usable_bytes(-1, 0, 0);
  Arena balloon;
  if (live_initial >= full_bytes && live_initial > target_usable) {
    balloon.resize(live_initial - target_usable);
  }

  const std::size_t live_tight = vram::usable_bytes(-1, 0, 0);
  const std::size_t expected_tight =
      vae::Decoder::scratch_bytes_for_limit(k_t, k_h, k_w, vae::DecodePrecision::int8, live_tight);
  const std::size_t got_static = vae::Decoder::scratch_bytes(k_t, k_h, k_w, vae::DecodePrecision::int8, 0, 0);
  const std::size_t got_inst = dec->scratch_bytes(k_t, k_h, k_w, 0);
  require(got_static < full_bytes, "vram_budget=0 auto decode scratch must shrink below live GPU free VRAM");
  require(got_static == expected_tight && got_inst == expected_tight,
          "static and instance scratch_bytes(vram_budget=0, owned_bytes=0) must match live usable_bytes");

  if (balloon.capacity() > 0) {
    const std::size_t owned = balloon.capacity();
    const std::size_t live_with_owned = vram::usable_bytes(-1, owned, 0);
    const std::size_t expected_owned =
        vae::Decoder::scratch_bytes_for_limit(k_t, k_h, k_w, vae::DecodePrecision::int8, live_with_owned);
    const std::size_t got_static_owned =
        vae::Decoder::scratch_bytes(k_t, k_h, k_w, vae::DecodePrecision::int8, 0, owned);
    const std::size_t got_inst_owned = dec->scratch_bytes(k_t, k_h, k_w, owned);
    require(got_static_owned == expected_owned && got_inst_owned == expected_owned && got_inst_owned > got_inst,
            "owned_bytes=arena.capacity() must credit reusable arena VRAM under vram_budget=0");
  }
  balloon.release();
}

}  // namespace

int main() {
  return test_gpu::run("h3_streaming_decode_invariants", [] {
    check::ScratchDir scratch("h3_streaming_decode_invariants");
    test_canvas_composite_sink_and_spill_parity(scratch.dir);
    const fs::path vae_path = scratch.dir / "synth_video_vae_i8.safetensors";
    write_synthetic_int8_video_vae(vae_path);
    test_auto_decode_budget_live_vram(vae_path);
    gpu::Stream stream = gpu::Stream::create(false);
    test_streaming_rgb_audio_parity_and_cancel_unwind(vae_path, scratch.dir, stream);
  });
}
