#include "common/bf16_support.h"
#include "core/safetensors_cuda.h"
#include "engine/engine_internal.h"
#include "engine/inpaint.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

using namespace tela;
using namespace tela::engine;

namespace {

namespace pipeline = tela::models::h3;

template <class T>
void write_canvas_fixture(const std::filesystem::path& path, Dtype dtype, const std::vector<std::int64_t>& shape,
                          const std::vector<T>& values, const std::string& key = "video") {
  const auto bytes = std::as_bytes(std::span(values));
  const std::pair<std::string, TensorView> tensor{key, {dtype, shape, bytes.data(), bytes.size()}};
  write_safetensors(path, std::span(&tensor, 1));
}

void test_latent_canvas() {
  const check::ScratchDir tmp("latent_canvas");
  model::Options opts;
  opts.pack.audio_mode = AudioMode::none;
  opts.pack.knots = {1.f, 0.f};
  pipeline::CanvasState canvas;
  inpaint::CanvasMedia cm;
  cm.frames = {255};
  Encoded enc;
  enc.prompt.tags = {1};
  enc.prompt.states.resize(model::text_dim);
  struct Case { Dtype dtype; int t, frames, requested; bool explicit_size; };
  for (const Case c : {Case{Dtype::f32, 7, 22, 0, false}, Case{Dtype::f16, 7, 22, 6, true},
                       Case{Dtype::bf16, 2, 5, 0, false}, Case{Dtype::f32, 1, 1, 0, false},
                       Case{Dtype::bf16, 1, 1, 1, true}}) {
    opts.canvas = tmp.dir / (std::to_string(c.t) + dtype_name(c.dtype) + ".SAFETENSORS");
    const std::vector<std::int64_t> shape{model::latent_channels, c.t, 2, 4};
    std::vector<float> expected(std::size_t(model::latent_channels) * c.t * 2 * 4);
    for (std::size_t i = 0; i < expected.size(); ++i)
      expected[i] = std::ldexp(float(128 + i % 128), int(i / 128) - 9) * (c.explicit_size ? -1.f : 1.f);
    if (c.dtype == Dtype::f32) write_canvas_fixture(opts.canvas, c.dtype, shape, expected);
    else if (c.dtype == Dtype::f16)
      write_canvas_fixture(opts.canvas, c.dtype, shape, std::vector<__half>(expected.begin(), expected.end()));
    else
      write_canvas_fixture(opts.canvas, c.dtype, shape, std::vector<__nv_bfloat16>(expected.begin(), expected.end()));

    tela_inputs eff{};
    eff.width = c.explicit_size ? 64 : 0, eff.height = c.explicit_size ? 32 : 0, eff.frames = c.requested;
    pipeline::check_canvas_options(opts);
    pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm);
    check::require(canvas.active && canvas.frames == c.frames && canvas.width == 64 && canvas.height == 32 &&
                       eff.frames == c.frames && eff.width == 64 && eff.height == 32, "latent canvas geometry");
    check::require(cm.frames.empty() && cm.audio.empty() && canvas.orig_rgb.empty(), "latent canvas has no pixel media");
    enc.canvas = canvas.encoded;
    const auto req = pack(enc, eff, opts.pack);
    check::require(req.clean_video == expected && req.mask_video.empty(), "packed canvas preserves CTHW values");
  }
}

void test_unaligned_canvas() {
  const check::ScratchDir tmp("unaligned_canvas");
  model::Options opts;
  opts.canvas = tmp.dir / "odd.safetensors";
  std::vector<float> expected(model::latent_channels * 2 * 2);
  std::iota(expected.begin(), expected.end(), -48.f);
  const std::vector<__half> half(expected.begin(), expected.end());
  const auto check_video = [&](Dtype dtype, const auto& values) {
    const auto bytes = std::as_bytes(std::span(values));
    const TensorSpec specs[] = {{"pad", "U8", {1}, 1},
                                {"video", dtype_name(dtype), {model::latent_channels, 1, 2, 2}, bytes.size()}};
    SafetensorsStreamWriter writer(opts.canvas, specs);
    const std::byte pad{};
    writer.write_host(&pad, sizeof(pad));
    writer.write_host(bytes.data(), bytes.size());
    writer.finish();

    const Safetensors st(opts.canvas);
    check::require(st.slice(st.at("video")).offset_bytes % 2 == 1, "video payload starts at an odd file offset");
    check::require(read_as<float>(st, "video") == expected, "unaligned video reads exactly as F32");
    check::require(read_as<__half>(st, "video") == half, "unaligned video reads exactly as F16");
    tela_inputs eff{};
    pipeline::CanvasState canvas;
    inpaint::CanvasMedia cm;
    pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm);
    check::require(canvas.encoded.latent == expected, "unaligned canvas preserves every latent");
  };
  check_video(Dtype::f16, half);
  check_video(Dtype::bf16, std::vector<__nv_bfloat16>(expected.begin(), expected.end()));
  check_video(Dtype::f32, expected);
}

void test_long_window_audio() {
  const Geometry g{.width = 16384, .height = 16384, .frames = 68005, .video_t = 20002, .audio_t = 113342};
  const auto est = estimate_window_tokens(g, {}, g.video_t);
  check::require(est.audio_t == 113342, "full window retains all 113342 audio ticks");
  check::require(est.media_tokens == 5'243'630'972ULL && !window_tokens_fit_int(est, 1024),
                 "full window retains its media token count and exceeds the int row limit");
  const WindowFitFn fit = [&](int win_t) -> WindowFit {
    return {window_tokens_fit_int(estimate_window_tokens(g, {}, win_t), 1024), 0};
  };
  const WindowPlan plan = plan_windows(g.video_t, g.audio_t, 0, 0, 0, fit);
  check::require(plan.auto_windowed && plan.is_windowed() && plan.window_t < g.video_t && fit(plan.window_t).fits,
                 "auto-windowing shrinks an oversized window to a representable one");
  constexpr std::size_t k_max = std::size_t(std::numeric_limits<int>::max());
  static_assert(!window_tokens_fit_int({.media_tokens = k_max - 1023}, 1024));
  static_assert(window_tokens_fit_int({.media_tokens = k_max - 1024}, 1024));

  tela_inputs in{};
  in.width = 32, in.height = 32, in.frames = 1'288'490'185;
  check::require(geometry(in, {}).audio_t == 2'147'483'642, "last representable audio duration");
  ++in.frames;
  check::require(check::error_of([&] { geometry(in, {}); }).find("audio tick count") != std::string::npos,
                 "next frame grid exceeds the audio tick limit");
}

void test_remake_audio_sample_limit() {
  tela_inputs in{};
  in.frames = in.guide_frames = 1'615'005;
  in.width = in.height = in.guide_width = in.guide_height = 32;
  in.guide_fps = 24;
  const PackSettings settings{.audio_mode = AudioMode::forced, .is_remake = true, .visual_refmod_count = 1};
  check::require(check::error_of([&] { geometry(in, settings); }).find("audio sample count") != std::string::npos,
                 "forced-audio remake rejects an unrepresentable sample count");
}

void test_latent_canvas_rejections() {
  const check::ScratchDir tmp("invalid_latent_canvas");
  model::Options opts;
  opts.canvas = tmp.dir / "bad.safetensors";
  tela_inputs eff{};
  pipeline::CanvasState canvas;
  inpaint::CanvasMedia cm;
  const auto prepare = [&] { pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm); };
  const auto rejects = [&](std::string_view reason) {
    const std::string error = check::error_of(prepare);
    check::require(error.find(reason) != std::string::npos, "expected " + std::string(reason) + ", got: " + error);
  };
  constexpr int channels = model::latent_channels;
  const std::vector<std::int64_t> valid{channels, 2, 2, 2};
  std::vector<float> values(channels * 8, 0.25f);
  write_canvas_fixture(opts.canvas, Dtype::f32, valid, values, "audio");
  rejects("missing 'video'");
  write_canvas_fixture(opts.canvas, Dtype::i32, valid, std::vector<std::int32_t>(values.size()));
  rejects("F32, F16 or BF16");
  struct InvalidGrid { std::vector<std::int64_t> shape; const char* reason; };
  for (const auto& [shape, reason] : std::initializer_list<InvalidGrid>{
           {{channels, 2, 2}, "shape"}, {{1, channels, 2, 2, 2}, "shape"}, {{4, 2, 2, 2}, "shape"},
           {{channels, 0, 2, 2}, "time"}, {{channels, 3, 2, 2}, "time"}, {{channels, 4, 2, 2}, "time"},
           {{channels, 1, 3, 2}, "spatial"}, {{channels, 1, 0, 2}, "spatial"}, {{channels, 1, 2, 3}, "spatial"},
           {{channels, (std::int64_t{1} << 32) + 1, 0, 2}, "time"}}) {
    const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
    write_canvas_fixture(opts.canvas, Dtype::f32, shape, std::vector<float>(count));
    rejects(reason);
  }
  for (float v : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    values.back() = v;
    write_canvas_fixture(opts.canvas, Dtype::f32, valid, values);
    rejects("non-finite");
  }
  values.back() = -0.5f;
  write_canvas_fixture(opts.canvas, Dtype::f32, valid, values);
  prepare();
  opts.has_explicit_megapixels = true;
  rejects("32x32");
  opts.has_explicit_megapixels = false;
  eff.width = 64;
  rejects("requested 64x32, latent --canvas is 32x32");
  eff.width = 32;
  for (int frames : {1, 22}) {
    eff.frames = frames;
    rejects("requested " + std::to_string(frames) + " frames, latent --canvas has 5");
  }
  eff.frames = 5;
  for (const std::string param : {"mask", "facefix"}) {
    if (param == "mask") opts.mask.path = tmp.dir / "mask.png";
    else opts.mask = {}, opts.pack.is_facefix = true;
    check::require(check::error_of([&] { pipeline::check_canvas_options(opts); }).find("cannot be combined") !=
                       std::string::npos, "latent canvas preflight rejects " + param);
    rejects("cannot be combined");
    rejects("still or video --canvas");
  }
  opts.pack.is_facefix = false;
  std::filesystem::resize_file(opts.canvas, std::filesystem::file_size(opts.canvas) - 1);
  rejects("data_offsets run past the file");
  check::require(canvas.active && canvas.encoded.latent == values && canvas.frames == 5 &&
                     canvas.width == 32 && canvas.height == 32, "failed preparation preserves the previous canvas");
}

std::vector<std::uint8_t> make_rgb(int frames, int h, int w, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  std::vector<std::uint8_t> out(std::size_t(frames) * h * w * 3);
  for (std::size_t i = 0; i < std::size_t(frames) * h * w; ++i) {
    out[3 * i] = r, out[3 * i + 1] = g, out[3 * i + 2] = b;
  }
  return out;
}

void test_mask_spec_and_options() {
  const MaskSpec m1 = inpaint::parse_mask_spec("mask", "dir/sub/m.png:invert:grow=12:feather=8");
  check::require(m1.path == "dir/sub/m.png" && m1.invert && m1.grow_px == 12 && m1.feather_px == 8,
                 "parse_mask_spec parses path and all modifiers");
  const MaskSpec m2 = inpaint::parse_mask_spec("mask", "C:\\tmp\\mask.png:grow=4");
  check::require(m2.path == "C:\\tmp\\mask.png" && !m2.invert && m2.grow_px == 4 && m2.feather_px == 0,
                 "parse_mask_spec preserves Windows drive colon");
  check::require(inpaint::parse_mask_spec("mask", "off").empty(), "mask=off clears spec");
  check::require(!check::error_of([&] { inpaint::parse_mask_spec("mask", "m.png:bogus"); }).empty(),
                 "unknown mask modifier throws");
  check::require(!check::error_of([&] { inpaint::parse_mask_spec("mask", "m.png:grow=-1"); }).empty(),
                 "negative grow throws");

  const std::vector<std::string_view> pairs = {
      "canvas=src.png", "mask=mask.png:invert:grow=6:feather=10", "denoise=0.5", "diff-diffusion=on", "facefix=on"};
  const model::Options opts = model::parse(pairs);
  check::require(opts.canvas == "src.png", "options parses canvas");
  check::require(opts.mask.path == "mask.png" && opts.mask.invert && opts.mask.grow_px == 6 && opts.mask.feather_px == 10,
                 "options parses mask modifiers");
  check::require(std::abs(opts.pack.denoise - 0.5f) < 1e-6f, "options parses denoise");
  check::require(opts.pack.diff_diffusion == DiffDiffusion::on, "options parses diff-diffusion");
  check::require(opts.pack.is_facefix, "options parses facefix");
  check::require(!check::error_of([&] {
                   const std::vector<std::string_view> bad = {"denoise=0"};
                   (void)model::parse(bad);
                 }).empty(),
                 "denoise=0 throws");
  check::require(!check::error_of([&] {
                   const std::vector<std::string_view> bad = {"denoise=1.2"};
                   (void)model::parse(bad);
                 }).empty(),
                 "denoise>1 throws");

  {
    check::require(!check::error_of([&] {
                     const std::vector<std::string_view> old_lv = {"lock-video=on"};
                     (void)model::parse(old_lv);
                   }).empty(),
                   "lock-video is removed and rejected as unknown");

    const check::ScratchDir td("dub_options");
    const std::filesystem::path vid = td.dir / "clip.mp4";
    const std::filesystem::path vid2 = td.dir / "clip2.mp4";
    const std::filesystem::path img = td.dir / "frame.png";
    const std::filesystem::path lat = td.dir / "lat.safetensors";
    const std::filesystem::path msk = td.dir / "mask.png";
    std::ofstream(vid) << "stub";
    std::ofstream(vid2) << "stub";
    std::ofstream(img) << "stub";
    std::ofstream(lat) << "stub";
    std::ofstream(msk) << "stub";

    const std::string dub_arg = "dub=" + vid.string();
    const std::string dub2_arg = "dub=" + vid2.string();
    const std::vector<std::string_view> dub_on = {dub_arg};
    const model::Options ok_dub = model::parse(dub_on);
    check::require(ok_dub.dub == vid && ok_dub.canvas.empty() && ok_dub.pack.is_lock_video,
                   "options parses dub=<video> without setting canvas");
    pipeline::check_canvas_options(ok_dub);

    const std::vector<std::string_view> dub_override = {dub_arg, dub2_arg};
    const model::Options over = model::parse(dub_override);
    check::require(over.dub == vid2 && over.pack.is_lock_video, "second dub=<video> overrides first");

    const std::vector<std::string_view> dub_off = {dub_arg, "dub=off"};
    const model::Options cleared = model::parse(dub_off);
    check::require(cleared.dub.empty() && !cleared.pack.is_lock_video, "dub=off clears dub and is_lock_video");
    pipeline::check_canvas_options(cleared);

    const std::vector<std::string_view> dub_none = {dub_arg, "dub=none"};
    const model::Options cleared_none = model::parse(dub_none);
    check::require(cleared_none.dub.empty() && !cleared_none.pack.is_lock_video, "dub=none clears dub");

    model::Options partial_dub = ok_dub;
    partial_dub.has_explicit_audio_mode = true;
    partial_dub.pack.audio_mode = AudioMode::forced;
    partial_dub.pack.audio_window = {500, 1500};
    pipeline::check_canvas_options(partial_dub);

    auto expect_dub_err = [](const model::Options& o, const char* msg) {
      const std::string err = check::error_of([&] { pipeline::check_canvas_options(o); });
      check::require(err.find("--dub") != std::string::npos, std::string(msg) + ": " + err);
    };

    model::Options bad_canvas = ok_dub;
    bad_canvas.canvas = vid2;
    expect_dub_err(bad_canvas, "dub rejects --canvas");

    model::Options bad_img = ok_dub;
    bad_img.dub = img;
    expect_dub_err(bad_img, "dub rejects image input");

    model::Options bad_lat = ok_dub;
    bad_lat.dub = lat;
    expect_dub_err(bad_lat, "dub rejects latent safetensors");

    model::Options bad_none = ok_dub;
    bad_none.pack.audio_mode = AudioMode::none;
    expect_dub_err(bad_none, "dub rejects audio=none");

    model::Options bad_forced = ok_dub;
    bad_forced.has_explicit_audio_mode = true;
    bad_forced.pack.audio_mode = AudioMode::forced;
    bad_forced.pack.audio_window = {};
    expect_dub_err(bad_forced, "dub rejects full audio=forced");

    model::Options bad_mask = ok_dub;
    bad_mask.mask.path = msk;
    expect_dub_err(bad_mask, "dub rejects --mask");

    model::Options bad_ff = ok_dub;
    bad_ff.pack.is_facefix = true;
    expect_dub_err(bad_ff, "dub rejects --facefix");

    model::Options bad_den = ok_dub;
    bad_den.pack.denoise = 0.7f;
    expect_dub_err(bad_den, "dub rejects --denoise < 1.0");

    model::Options bad_dwd = ok_dub;
    bad_dwd.dwd_adapter = lat;
    expect_dub_err(bad_dwd, "dub rejects --dwd-adapter");

    model::Options bad_lu = ok_dub;
    bad_lu.latent_upscaler.checkpoint = lat;
    expect_dub_err(bad_lu, "dub rejects --latent-upscaler");

    model::Options bad_up = ok_dub;
    bad_up.upscaler = engine::UpscalerSpec{.checkpoint = lat};
    expect_dub_err(bad_up, "dub rejects --upscaler");
  }
}

void test_mask_ops_and_latent_reduction() {
  constexpr int w = 64, h = 64;
  std::vector<std::uint8_t> rgb = make_rgb(1, h, w, 0, 0, 0);
  rgb[(std::size_t(32) * w + 32) * 3] = 255;
  rgb[(std::size_t(32) * w + 32) * 3 + 1] = 255;
  rgb[(std::size_t(32) * w + 32) * 3 + 2] = 255;

  const MaskSpec grow_spec{"", false, 3, 0};
  const std::vector<float> grown = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, grow_spec);
  check::require(grown[35 * w + 35] == 1.f && grown[29 * w + 29] == 1.f, "grow=3 dilates +/-3 px");
  check::require(grown[36 * w + 32] == 0.f && grown[28 * w + 32] == 0.f, "grow=3 stays 0 outside radius");

  const MaskSpec inv_spec{"", true, 0, 0};
  const std::vector<float> inv = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, inv_spec);
  check::require(inv[32 * w + 32] == 0.f && inv[0] == 1.f, "invert flips 0 and 1");

  const MaskSpec feat_spec{"", false, 6, 6};
  const std::vector<float> feat = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, feat_spec);
  check::require(inpaint::has_soft_mask(feat), "feathered mask has soft values in (0, 1)");
  check::require(feat[0] == 0.f, "feathered mask stays strictly 0 outside feather halo");

  constexpr int frames = 22;
  std::vector<float> vid_mask(std::size_t(frames) * h * w, 0.f);
  vid_mask[(std::size_t(3) * h + 17) * w + 33] = 0.75f;
  std::vector<int> starts;
  const std::vector<float> lat_mask =
      inpaint::reduce_mask_to_latent(vid_mask, frames, h, w, h3_mask_grid(frames, starts));
  const int t_lat = latent_frames(frames), h_lat = h / 16, w_lat = w / 16;
  check::require(t_lat == 7 && lat_mask.size() == std::size_t(model::latent_channels) * t_lat * h_lat * w_lat,
                 "22f reduces to 7 latent frames across 24 channels");
  const std::size_t plane = std::size_t(t_lat) * h_lat * w_lat;
  const std::size_t hit = (std::size_t(1) * h_lat + 1) * w_lat + 2;
  for (int c = 0; c < model::latent_channels; ++c) {
    check::require(std::abs(lat_mask[std::size_t(c) * plane + hit] - 0.75f) < 1e-6f,
                   "3-stage amax hits exact (tau=1, ly=1, lx=2) cell across all 24 channels");
    check::require(lat_mask[std::size_t(c) * plane + 0] == 0.f, "untouched latent cell remains 0");
  }
}

void test_mean_reduction_keeps_a_feathered_edge() {
  constexpr int h = 32, w = 32, stride = 8;
  std::vector<float> pixels(std::size_t(h) * w, 0.f);
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) pixels[std::size_t(y) * w + x] = 1.f;
  for (int y = 0; y < stride; ++y)
    for (int x = stride; x < 2 * stride; ++x) pixels[std::size_t(y) * w + x] = 1.f;

  const inpaint::MaskGrid peak{.latent_channels = 1, .spatial_stride = stride, .spatial_multiple = stride};
  inpaint::MaskGrid mean = peak;
  mean.reduce = inpaint::Reduce::mean;
  const std::vector<float> by_peak = inpaint::reduce_mask_to_latent(pixels, 1, h, w, peak);
  const std::vector<float> by_mean = inpaint::reduce_mask_to_latent(pixels, 1, h, w, mean);

  check::require(by_peak.size() == by_mean.size() && by_peak.size() == std::size_t(h / stride) * (w / stride),
                 "both reductions land on the same latent grid");
  check::require(std::abs(by_peak[0] - 1.f) < 1e-6f, "peak reads a quarter-covered cell as fully repainted");
  check::require(std::abs(by_mean[0] - 0.25f) < 1e-6f, "mean reads it as a quarter");
  check::require(std::abs(by_peak[1] - 1.f) < 1e-6f && std::abs(by_mean[1] - 1.f) < 1e-6f,
                 "a fully covered cell reads the same either way");
  check::require(by_peak[2] == 0.f && by_mean[2] == 0.f, "an untouched cell stays untouched either way");

  const std::vector<float> by_default =
      inpaint::reduce_mask_to_latent(pixels, 1, h, w, inpaint::MaskGrid{.latent_channels = 1,
                                                                       .spatial_stride = stride,
                                                                       .spatial_multiple = stride});
  check::require(by_default == by_peak, "peak is still what a caller gets without asking");
}

void test_denoise_sigmas() {
  const auto eq_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (std::fabs(a[i] - b[i]) > 1e-6f) return false;
    return true;
  };

  const std::vector<float> pika = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  check::require(inpaint::denoise_sigmas(pika, 1.f) == pika, "denoise=1.0 preserves knots verbatim");
  check::require(eq_vec(inpaint::denoise_sigmas(pika, 0.8f), {0.8f, 0.571429f, 0.333333f, 0.0f}),
                 "Pika denoise=0.8 slices directly on Pika knots without shift_video resynthesis");
  check::require(eq_vec(inpaint::denoise_sigmas(pika, 0.5f), {0.5f, 0.333333f, 0.0f}),
                 "Pika denoise=0.5 slices remaining knots (<0.5) instead of synthesizing 4 shift_video=12 steps");

  const std::vector<float> pdd6 = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.75f), {0.75f, 0.5327739f, 0.2320089f, 0.0f}),
                 "H3-Image PDD denoise=0.75 snaps to exact knot 3");
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.80f), {0.80f, 0.75f, 0.5327739f, 0.2320089f, 0.0f}),
                 "H3-Image PDD denoise=0.80 prepends 0.80 and preserves remaining PDD knots");
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.95f), {0.95f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f}),
                 "H3-Image PDD denoise=0.95 prepends 0.95 and preserves remaining PDD knots");
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.20f), {0.20f, 0.0f}),
                 "H3-Image PDD denoise=0.20 produces single step to 0.0");

  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.75005f), {0.75f, 0.5327739f, 0.2320089f, 0.0f}),
                 "denoise within +1e-4 of knot snaps to knot without micro-step");
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 0.74995f), {0.75f, 0.5327739f, 0.2320089f, 0.0f}),
                 "denoise within -1e-4 of knot snaps to knot without micro-step");
  check::require(inpaint::denoise_sigmas(pdd6, 0.99995f) == pdd6,
                 "denoise within 1e-4 of top knot snaps to full schedule");
  check::require(eq_vec(inpaint::denoise_sigmas(pdd6, 5e-5f), {5e-5f, 0.0f}),
                 "tiny denoise near 0.0 never snaps to terminal 0.0");

  const std::vector<float> shifted = model::shifted_schedule(20, 5.0f);
  const std::vector<float> sliced = inpaint::denoise_sigmas(shifted, 0.6f);
  check::require(sliced.size() >= 2 && std::fabs(sliced.front() - 0.6f) <= 1e-4f && sliced.back() == 0.f,
                 "standard shifted schedule slices cleanly at denoise=0.6");
  for (std::size_t i = 1; i < sliced.size(); ++i)
    check::require(sliced[i] < sliced[i - 1], "sliced shifted schedule strictly decreases");
  std::vector<float> tail_expected;
  for (float s : shifted)
    if (s < sliced.front() - 1e-4f) tail_expected.push_back(s);
  check::require(std::vector<float>(sliced.begin() + 1, sliced.end()) == tail_expected,
                 "sliced shifted schedule preserves every remaining shifted knot verbatim");

  check::require(!check::error_of([] { (void)inpaint::denoise_sigmas(std::vector<float>{1.f}, 0.5f); }).empty(),
                 "base_knots with <2 sigmas throws");
  check::require(!check::error_of([&] { (void)inpaint::denoise_sigmas(pdd6, 0.f); }).empty(),
                 "denoise=0 throws");
  check::require(!check::error_of([&] { (void)inpaint::denoise_sigmas(pdd6, 1.1f); }).empty(),
                 "denoise>1 throws");
  check::require(
      !check::error_of([&] { (void)inpaint::denoise_sigmas(pdd6, std::numeric_limits<float>::quiet_NaN()); }).empty(),
      "NaN denoise throws");
}

void test_facefix_crop_and_compositing() {
  constexpr int w = 768, h = 768;
  std::vector<float> mask(std::size_t(h) * w, 0.f);
  for (int y = 200; y < 320; ++y)
    for (int x = 300; x < 420; ++x) mask[std::size_t(y) * w + x] = 1.f;

  const inpaint::CropPlan plan = inpaint::plan_facefix_crop(mask, 1, h, w, 0.0);
  check::require(plan.active, "facefix plan active");
  check::require(plan.w % 32 == 0 && plan.h % 32 == 0 && plan.render_w % 32 == 0 && plan.render_h % 32 == 0,
                 "crop and render sizes snap to multiples of 32");
  check::require(plan.x <= 240 && plan.x + plan.w >= 480 && plan.y <= 140 && plan.y + plan.h >= 380,
                 "crop encloses mask with 0.5x padding");
  check::require(plan.render_w * plan.render_h >= 250000, "small face crop upscales to >= 0.26 MP");

  const std::vector<std::uint8_t> orig = make_rgb(1, h, w, 40, 80, 120);
  const std::vector<std::uint8_t> gen_full = make_rgb(1, h, w, 220, 180, 60);
  const std::vector<std::uint8_t> comp = inpaint::composite_full(orig.data(), gen_full.data(), mask, 1, h, w, 0);
  int outside_diff = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (mask[std::size_t(y) * w + x] == 0.f) {
        const std::size_t p = (std::size_t(y) * w + x) * 3;
        for (int c = 0; c < 3; ++c) outside_diff = std::max(outside_diff, std::abs(int(comp[p + c]) - int(orig[p + c])));
      }
    }
  }
  check::require(outside_diff == 0, "composite_full is bit-exact outside mask");
  const std::size_t center = (std::size_t(260) * w + 360) * 3;
  check::require(comp[center] == 220 && comp[center + 1] == 180 && comp[center + 2] == 60,
                 "composite_full uses generated pixels inside mask");

  const std::vector<std::uint8_t> gen_crop = make_rgb(1, plan.render_h, plan.render_w, 210, 170, 50);
  const std::vector<std::uint8_t> pasted = inpaint::paste_back_crop(orig.data(), gen_crop.data(), mask, 1, plan, 0);
  int paste_outside_diff = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (mask[std::size_t(y) * w + x] == 0.f) {
        const std::size_t p = (std::size_t(y) * w + x) * 3;
        for (int c = 0; c < 3; ++c)
          paste_outside_diff = std::max(paste_outside_diff, std::abs(int(pasted[p + c]) - int(orig[p + c])));
      }
    }
  }
  check::require(paste_outside_diff == 0, "paste_back_crop is bit-exact outside mask");
  check::require(std::abs(int(pasted[center]) - 210) <= 1, "paste_back_crop transfers generated pixels at center");
}

void test_pack_and_modulation_invariants() {
  Encoded enc;
  enc.prompt.tags = {1, 1, 1, 1};
  enc.prompt.states.assign(4 * model::text_dim, __nv_bfloat16{});
  const int t = 7, lh = 8, lw = 8;
  const std::size_t vf = std::size_t(model::latent_channels) * t * lh * lw;
  enc.canvas.t = t, enc.canvas.h = lh, enc.canvas.w = lw;
  enc.canvas.latent.assign(vf, 0.25f);
  enc.canvas.mask.assign(vf, 0.f);
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int f = 0; f < t; ++f) {
      for (int y = 2; y < 6; ++y) {
        for (int x = 2; x < 6; ++x) {
          const float val = (y == 2 || y == 5 || x == 2 || x == 5) ? 0.01f : 1.f;
          enc.canvas.mask[((std::size_t(c) * t + f) * lh + y) * lw + x] = val;
        }
      }
    }
  }

  tela_inputs in{};
  in.prompt = "test";
  in.width = lw * 16, in.height = lh * 16, in.frames = 22, in.seed = 42;
  PackSettings settings;
  settings.knots = {1.0f, 0.92f, 0.75f, 0.45f, 0.0f};
  settings.audio_mode = AudioMode::none;
  settings.denoise = 0.5f;
  settings.diff_diffusion = DiffDiffusion::off;

  const model::Request req = pack(enc, in, settings);
  check::require(!req.diff_diffusion, "diff_diffusion=off disables diff diffusion");
  check::require(std::abs(req.sigmas.front() - 0.5f) < 1e-6f, "pack applies denoise schedule");
  check::require(req.clean_video == enc.canvas.latent && req.mask_video == enc.canvas.mask,
                 "pack populates clean_video and mask_video from canvas");

  const model::Modulation mod = model::assign_modulation(req, req.sigmas[0]);
  const float pin = std::max(1.f - req.sigmas[0], 0.999f);
  for (std::size_t i = 0; i < mod.video_head_t.size(); ++i) {
    const float ti = mod.timesteps[std::size_t(mod.video_head_t[i])];
    const int py = int((i % 16) / 4), px = int(i % 4);
    if (py >= 1 && py <= 2 && px >= 1 && px <= 2) {
      check::require(ti < pin, "partially masked patch (m=0.01) rounds UP and never pins to 0.999");
    } else {
      check::require(ti == pin, "unmasked patch pins to 0.999");
    }
  }

  settings.diff_diffusion = DiffDiffusion::auto_;
  const model::Request dd_req = pack(enc, in, settings);
  check::require(dd_req.diff_diffusion, "diff_diffusion=auto activates on soft mask");
  const float tau0 = model::diff_threshold_for_step(dd_req.sigmas, 0, dd_req.diff_diffusion, false);
  const float tau_last =
      model::diff_threshold_for_step(dd_req.sigmas, int(dd_req.sigmas.size()) - 2, dd_req.diff_diffusion, true);
  check::require(tau0 > 0.f && tau0 < 1.f && tau_last < 0.f,
                 "diff threshold active on early steps and soft-blend on final output step");
  const model::Modulation dd_mod = model::assign_modulation(dd_req, dd_req.sigmas[0], tau0);
  check::require(dd_mod.timesteps.size() <= 4, "diff diffusion bounds timesteps to binary active/pin");

  model::ContextWindow win;
  win.layout = req.layout;
  win.video_begin = 2;
  win.video_len = 5;
  const model::Request wreq = model::make_window_request(req, win);
  check::require(wreq.clean_video.size() == std::size_t(model::latent_channels) * 5 * lh * lw &&
                     wreq.mask_video.size() == wreq.clean_video.size(),
                 "make_window_request preserves per-window clean_video and mask_video slices");
  check::require(std::abs(wreq.clean_video[0] - 0.25f) < 1e-6f, "window slice preserves clean_video data");

  model::Request split = req;
  std::fill(split.mask_video.begin(), split.mask_video.end(), 1.f);
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int py = 0; py < 4; ++py) {
      for (int px = 0; px < 4; ++px) {
        const float w0_val = float(py * 2 + (px / 2) + 1) * 0.1f;
        const float w1_val = ((py + px) & 1) ? 0.f : 1.f;
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const int y = py * 2 + dy, x = px * 2 + dx;
            split.mask_video[((std::size_t(c) * t + 0) * lh + y) * lw + x] = w0_val;
            for (int f = 4; f < 7; ++f)
              split.mask_video[((std::size_t(c) * t + f) * lh + y) * lw + x] = w1_val;
          }
      }
    }
  }
  model::ContextWindow w0{}, w1{};
  w0.layout = req.layout; w0.video_begin = 0; w0.video_len = 3;
  w1.layout = req.layout; w1.video_begin = 4; w1.video_len = 3;
  const std::vector<model::ContextWindow> pair = {w0, w1};
  const model::Modulation m0 = model::assign_modulation(model::make_window_request(split, w0), split.sigmas[0]);
  const model::Modulation m1 = model::assign_modulation(model::make_window_request(split, w1), split.sigmas[0]);
  const model::Request agg = model::make_window_request(split, pair, 0);
  check::require(m0.timesteps.size() > m1.timesteps.size() && !m0.use_row_mod && m1.use_row_mod &&
                     m1.ranges.size() > m0.ranges.size(),
                 "split windows separate timestep maximum from range/row_mod maximum");
  check::require(agg.min_timesteps >= int(m0.timesteps.size()) && agg.min_ranges >= int(m1.ranges.size()) &&
                     agg.force_row_mod && agg.force_video_head_t,
                 "make_window_request captures independent modulation maxima across all windows");

  model::Request unmasked = req;
  unmasked.mask_video.clear();
  unmasked.mask_audio.clear();
  unmasked.audio_t = 20;
  unmasked.audio.assign(std::size_t(model::audio_in) * model::audio_streams * 20, 0.f);
  unmasked.clean_audio.assign(unmasked.audio.size(), 0.f);
  unmasked.noise_audio.assign(unmasked.audio.size(), 0.f);
  model::ContextWindow p0{}, p1{};
  p0.layout = req.layout;
  p0.video_begin = 0; p0.video_len = 7; p0.audio_begin = 0; p0.audio_len = 20;
  p1.layout = req.layout;
  p1.video_begin = 0; p1.video_len = 7; p1.audio_begin = 0; p1.audio_len = 20;
  p1.pin_video = {2, 4};
  p1.pin_audio = {3, 8};
  const std::vector<model::ContextWindow> warmup_pair = {p0, p1};
  const model::Request avg_req = model::make_window_request(unmasked, warmup_pair, 0);
  check::require(avg_req.mask_video.empty() && avg_req.mask_audio.empty(),
                 "make_window_request(seq_steps=0) keeps mask_video and mask_audio empty");
  const model::Request wu_req = model::make_window_request(unmasked, warmup_pair, 2);
  const model::Request p1_req = model::make_window_request(unmasked, p1);
  check::require(p1_req.mask_audio[0] == 1.f && p1_req.mask_audio[2] == 1.f && p1_req.mask_audio[3] == 0.f &&
                     p1_req.mask_audio[7] == 0.f && p1_req.mask_audio[8] == 1.f && p1_req.mask_audio[19] == 1.f,
                 "make_window_request pins interior audio span [pin_audio.begin, pin_audio.end) only");
  const model::Modulation p1_mod = model::assign_modulation(p1_req, unmasked.sigmas[0]);
  check::require(!wu_req.mask_video.empty() && !wu_req.mask_audio.empty(),
                 "make_window_request(seq_steps>0) allocates masks even when windows[0] is best without pins");
  check::require(wu_req.min_ranges >= int(p1_mod.ranges.size()) && wu_req.min_timesteps >= int(p1_mod.timesteps.size()) &&
                     wu_req.force_video_head_t,
                 "make_window_request(seq_steps>0) captures 3-range Phase 1 video + audio carry modulation maxima");

  {
    auto mk_win = [](int text_n, int cond_n, bool use_base) {
      model::ContextWindow w{};
      std::vector<layout::Segment> segs;
      segs.reserve(3);
      segs.push_back({0, text_n, layout::Kind::text, 0, 0, 0});
      int row = text_n;
      if (cond_n > 0) { segs.push_back({row, row + cond_n, layout::Kind::cond, 1, 4, 4}); row += cond_n; }
      segs.push_back({row, row + 7 * 16, layout::Kind::video, 7, 4, 4});
      row += 7 * 16;
      w.layout = layout::regroup(segs, std::vector<double>(std::size_t(row) * 3, 0.0),
                                 std::vector<std::uint8_t>(std::size_t(text_n), 1));
      w.video_len = 7;
      if (!use_base) w.text.assign(std::size_t(text_n) * model::text_dim, __nv_bfloat16{});
      w.cond_video.assign(std::size_t(cond_n) * model::video_in, 0.f);
      return w;
    };
    struct Case { int t0, c0; bool base0; int t1, c1; bool base1; int seq_steps; };
    for (const Case& c : std::initializer_list<Case>{
             {4, 16, false, 12, 0, false, 0}, {4, 16, true, 12, 0, false, 2}, {12, 0, false, 4, 16, false, 0},
             {6, 16, false, 18, 16, false, 1}, {4, 0, true, 9, 0, false, 0}}) {
      const std::vector<model::ContextWindow> pair_w = {mk_win(c.t0, c.c0, c.base0), mk_win(c.t1, c.c1, c.base1)};
      const std::size_t want_text = std::max(pair_w[0].text.empty() ? req.text.size() : pair_w[0].text.size(),
                                             pair_w[1].text.empty() ? req.text.size() : pair_w[1].text.size());
      const model::Request agg_w = model::make_window_request(req, pair_w, c.seq_steps);
      check::require(agg_w.text.size() >= want_text &&
                         agg_w.cond_video.size() >= std::max(pair_w[0].cond_video.size(), pair_w[1].cond_video.size()) &&
                         agg_w.layout.rows >= std::max(pair_w[0].layout.rows, pair_w[1].layout.rows),
                     "make_window_request sizes text, cond_video, and layout rows to max across all windows");
    }
  }
  {
    const std::vector<std::string_view> default_dub = {"dub=clip.mp4"};
    model::Options o = model::parse(default_dub);
    check::require(o.pack.is_lock_video && !o.has_explicit_audio_mode,
                   "default --dub <video> leaves has_explicit_audio_mode false");
    engine::inpaint::CanvasMedia cm;
    cm.audio_samples = 32000;
    cm.audio_rate = 32000;
    cm.audio.assign(std::size_t(cm.audio_samples) * 2, 0.1f);
    std::vector<float> buf;
    tela_inputs eff{};
    eff.frames = 22;
    engine::resolve_render_audio(eff, o.pack, o.has_explicit_audio_mode, buf, cm, 22);
    check::require(o.pack.audio_mode == engine::AudioMode::generate,
                   "resolve_render_audio defaults --dub to AudioMode::generate even when source video has audio");
  }
}

void test_common_diff_threshold_and_parse() {
  const std::vector<float> h3_sigmas = {1.0f, 0.8f, 0.4f, 0.0f};
  check::require(model::diff_threshold_for_step(h3_sigmas, 0, false, false) < 0.f,
                 "diff_threshold_for_step returns -1 when disabled");
  check::require(model::diff_threshold_for_step(std::vector<float>{1.f}, 0, true, false) < 0.f,
                 "diff_threshold_for_step returns -1 for <2 sigmas");
  check::require(model::diff_threshold_for_step(h3_sigmas, -1, true, false) < 0.f &&
                     model::diff_threshold_for_step(h3_sigmas, 3, true, false) < 0.f,
                 "diff_threshold_for_step returns -1 out of range");
  check::require(std::abs(model::diff_threshold_for_step(h3_sigmas, 0, true, false) - 0.8f) < 1e-6f &&
                     std::abs(model::diff_threshold_for_step(h3_sigmas, 1, true, true) - 0.4f) < 1e-6f &&
                     std::abs(model::diff_threshold_for_step(h3_sigmas, 2, true, false) - 0.0f) < 1e-6f &&
                     model::diff_threshold_for_step(h3_sigmas, 2, true, true) < 0.f,
                 "diff_threshold_for_step matches exact H3 ratio and final-output -1");

  const std::vector<float> id4_sigmas = {0.90f, 0.55f, 0.20f, 0.000553f};
  check::require(std::abs(model::diff_threshold_for_step(id4_sigmas, 0, true, false) - (0.55f / 0.90f)) < 1e-6f &&
                     std::abs(model::diff_threshold_for_step(id4_sigmas, 2, true, false) - (0.000553f / 0.90f)) < 1e-6f &&
                     model::diff_threshold_for_step(id4_sigmas, 2, true, true) < 0.f,
                 "diff_threshold_for_step handles non-zero terminal sigma cleanly");

  check::require(inpaint::parse_diff_diffusion("diff-diffusion", "auto") == DiffDiffusion::auto_ &&
                     inpaint::parse_diff_diffusion("diff-diffusion", "on") == DiffDiffusion::on &&
                     inpaint::parse_diff_diffusion("diff-diffusion", "off") == DiffDiffusion::off &&
                     !check::error_of([] { (void)inpaint::parse_diff_diffusion("diff-diffusion", "bogus"); }).empty(),
                 "parse_diff_diffusion parses auto/on/off and rejects invalid values");

  constexpr int h = 32, w = 48, ch = 128;
  std::vector<float> px(std::size_t(h) * w, 0.f);
  for (int y = 0; y < 16; ++y)
    for (int x = 16; x < 32; ++x) px[std::size_t(y) * w + x] = 0.5f;
  for (int y = 16; y < 32; ++y)
    for (int x = 32; x < 48; ++x) px[std::size_t(y) * w + x] = 1.0f;

  const inpaint::MaskGrid grid{
      .latent_channels = ch, .spatial_stride = 16, .spatial_multiple = 16, .temporal_stride = 1,
      .reduce = inpaint::Reduce::mean};
  const std::vector<float> out = inpaint::reduce_mask_to_latent(px, 1, h, w, grid);
  constexpr int lh = h / 16, lw = w / 16, plane = lh * lw;
  check::require(out.size() == std::size_t(ch) * plane, "128ch stride-16 latent mask size");
  for (int p = 0; p < plane; ++p) {
    const float expected = (p == 1) ? 0.5f : ((p == 5) ? 1.0f : 0.0f);
    for (int c = 0; c < ch; ++c) {
      check::require(std::abs(out[std::size_t(c) * plane + p] - expected) < 1e-6f, "128ch stride-16 indexing exact");
    }
  }
}

void test_audio_state_stop_resume_roundtrip() {
  const check::ScratchDir tmp("audio_state_roundtrip");
  constexpr int k_w = 128, k_h = 128, k_frames = 22, k_text = 4;
  tela_inputs in{};
  in.width = k_w, in.height = k_h, in.frames = k_frames, in.seed = 77, in.prompt = "resume audio state";

  PackSettings s1_pack{};
  s1_pack.knots = {1.0f, 0.9f, 0.75f, 0.55f, 0.3f, 0.0f};
  s1_pack.sampler = model::Sampler::lcm;
  s1_pack.audio_mode = AudioMode::generate;

  const Geometry g = geometry(in, s1_pack);
  const int lh = g.height / 16, lw = g.width / 16;
  const std::size_t vf = std::size_t(model::latent_channels) * g.video_t * lh * lw;
  const std::size_t af = std::size_t(model::audio_in) * model::audio_streams * g.audio_t;

  Encoded enc1{};
  enc1.prompt.tags.assign(k_text, 1);
  enc1.prompt.states.resize(std::size_t(k_text) * model::text_dim);
  const model::Request s1_req = pack(enc1, in, s1_pack);
  check::require(s1_req.step_noise_audio.size() == 4, "5-step LCM pass1 has 4 step_noise_audio buffers");

  std::vector<float> video_x0(vf, 0.125f);
  std::vector<float> audio_x0(af), audio_st(af);
  for (std::size_t i = 0; i < af; ++i) {
    audio_x0[i] = float(int(i % 19) - 9) * 0.05f;
    audio_st[i] = float(int(i % 29) - 14) * 0.125f;
  }

  const std::filesystem::path state_path = tmp.dir / "pass1_step3.safetensors";
  const std::pair<std::string, TensorView> tensors[] = {
      {"video", {Dtype::f32, {model::latent_channels, g.video_t, lh, lw},
                 reinterpret_cast<const std::byte*>(video_x0.data()), vf * sizeof(float)}},
      {"audio", {Dtype::f32, {model::audio_in, model::audio_streams, g.audio_t},
                 reinterpret_cast<const std::byte*>(audio_x0.data()), af * sizeof(float)}},
      {"audio_state", {Dtype::f32, {model::audio_in, model::audio_streams, g.audio_t},
                       reinterpret_cast<const std::byte*>(audio_st.data()), af * sizeof(float)}},
  };
  write_safetensors(state_path, tensors);

  model::Options opts;
  opts.canvas = state_path;
  opts.pack = s1_pack;
  opts.pack.resume_step = 3;
  tela_inputs eff = in;
  pipeline::CanvasState canvas;
  inpaint::CanvasMedia cm;
  pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm);
  check::require(canvas.active && canvas.encoded.audio_latent == audio_x0 && canvas.encoded.audio_state == audio_st &&
                     canvas.encoded.audio_t == g.audio_t,
                 "read_latent_canvas round-trips audio and audio_state verbatim");

  Encoded enc2 = enc1;
  enc2.canvas = canvas.encoded;
  const model::Request resumed = pack(enc2, eff, opts.pack);
  check::require(resumed.sigmas == std::vector<float>({0.55f, 0.3f, 0.0f}), "resume_step=3 slices exact sigma tail");
  check::require(resumed.audio == audio_st, "resume_step=3 carries exact audio_state without re-noising");
  check::require(resumed.step_noise_audio.size() == 1 && resumed.step_noise_audio[0] == s1_req.step_noise_audio[3],
                 "resume_step=3 aligns step_noise_audio with pass1[3] for exact same-seed continuity");

  PackSettings locked_pack = opts.pack;
  locked_pack.audio_mode = AudioMode::locked_latent;
  const model::Request locked_req = pack(enc2, eff, locked_pack);
  check::require(locked_req.audio != audio_st && locked_req.mask_audio.size() == af,
                 "locked_latent ignores audio_state and pins clean audio_latent");

  PackSettings refine_pack = s1_pack;
  refine_pack.resume_step = 0;
  refine_pack.denoise = 0.5f;
  const model::Request refine_req = pack(enc2, eff, refine_pack);
  check::require(refine_req.audio != audio_st, "denoise refine without resume_step re-noises clean audio");

  Encoded legacy_enc = enc2;
  legacy_enc.canvas.audio_state.clear();
  const model::Request legacy_req = pack(legacy_enc, eff, opts.pack);
  check::require(legacy_req.audio != audio_st && legacy_req.audio.size() == af,
                 "legacy latent canvas without audio_state still resumes cleanly");

  const std::filesystem::path bad_len = tmp.dir / "bad_audio_state_len.safetensors";
  std::vector<float> wrong_st(std::size_t(model::audio_in) * model::audio_streams * (g.audio_t + 1), 0.f);
  const std::pair<std::string, TensorView> bad_tensors[] = {
      tensors[0], tensors[1],
      {"audio_state", {Dtype::f32, {model::audio_in, model::audio_streams, g.audio_t + 1},
                       reinterpret_cast<const std::byte*>(wrong_st.data()), wrong_st.size() * sizeof(float)}},
  };
  write_safetensors(bad_len, bad_tensors);
  opts.canvas = bad_len;
  check::require(check::error_of([&] { pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm); })
                         .find("audio_state") != std::string::npos,
                 "mismatched audio_state time dimension rejected");

  const std::filesystem::path bad_nan = tmp.dir / "bad_audio_state_nan.safetensors";
  std::vector<float> nan_st = audio_st;
  nan_st.back() = std::numeric_limits<float>::quiet_NaN();
  const std::pair<std::string, TensorView> nan_tensors[] = {
      tensors[0], tensors[1],
      {"audio_state", {Dtype::f32, {model::audio_in, model::audio_streams, g.audio_t},
                       reinterpret_cast<const std::byte*>(nan_st.data()), nan_st.size() * sizeof(float)}},
  };
  write_safetensors(bad_nan, nan_tensors);
  opts.canvas = bad_nan;
  check::require(check::error_of([&] { pipeline::prepare_canvas(opts, opts.pack, eff, canvas, cm); })
                         .find("non-finite") != std::string::npos,
                 "non-finite audio_state rejected");

  check::require(engine::last_audio_state(nullptr).data.empty(), "last_audio_state(nullptr) is empty");
  tela_engine eng;
  check::require(engine::last_audio_state(&eng).data.empty(), "last_audio_state(empty) is empty");
  eng.last_result.audio_state = audio_st;
  eng.last_result.audio_latent_shape = {model::audio_in, model::audio_streams, g.audio_t, 0};
  eng.last_result.audio_latent_ndim = 3;
  const engine::AudioStateView view = engine::last_audio_state(&eng);
  check::require(view.data.size() == af && view.ndim == 3 && view.shape[2] == g.audio_t &&
                     view.data.data() == eng.last_result.audio_state.data(),
                 "last_audio_state exposes populated stepped audio state");
  eng.last_result.audio_latent_ndim = 5;
  check::require(engine::last_audio_state(&eng).data.empty(),
                 "last_audio_state rejects out-of-bounds ndim > shape.size()");
}

}

int main() {
  return check::run("engine_inpaint", [] {
    test_latent_canvas();
    test_unaligned_canvas();
    test_long_window_audio();
    test_remake_audio_sample_limit();
    test_latent_canvas_rejections();
    test_mask_spec_and_options();
    test_mask_ops_and_latent_reduction();
    test_mean_reduction_keeps_a_feathered_edge();
    test_denoise_sigmas();
    test_facefix_crop_and_compositing();
    test_pack_and_modulation_invariants();
    test_common_diff_threshold_and_parse();
    test_audio_state_stop_resume_roundtrip();
  });
}
