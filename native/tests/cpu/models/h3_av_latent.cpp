#include "common/bf16_support.h"
#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/av_latent.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae.h"
#include "spec/render_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <string>
#include <vector>

using namespace tela;
namespace av = tela::models::h3::av_latent;
namespace fs = std::filesystem;

namespace {

av::Data make_synthetic_latent(int t, int h, int w, bool with_audio, float base, float step = 0.01f,
                               bool with_audio_state = false) {
  av::Data d;
  d.info.t = t;
  d.info.h = h;
  d.info.w = w;
  d.info.frames = vae::Decoder::output_frames(t);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  d.video.resize(std::size_t(model::latent_channels) * std::size_t(t) * hw);
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int f = 0; f < t; ++f) {
      for (std::size_t p = 0; p < hw; ++p) {
        d.video[(std::size_t(c) * std::size_t(t) + std::size_t(f)) * hw + p] =
            base + step * float(f) + 0.001f * float(c) + 0.0001f * float(p);
      }
    }
  }
  if (with_audio && d.info.frames > 1) {
    d.info.audio_t = engine::audio_ticks_for_frames(d.info.frames);
    constexpr int rows = model::audio_in * model::audio_streams;
    d.audio.resize(std::size_t(rows) * std::size_t(d.info.audio_t));
    for (int r = 0; r < rows; ++r) {
      for (int a = 0; a < d.info.audio_t; ++a) {
        d.audio[std::size_t(r) * std::size_t(d.info.audio_t) + std::size_t(a)] =
            base * 0.5f + step * float(a) + 0.002f * float(r);
      }
    }
    if (with_audio_state) {
      d.info.has_audio_state = true;
      d.audio_state = d.audio;
      for (float& v : d.audio_state) v += 0.25f;
    }
  }
  return d;
}

av::Data make_chained_segment(const av::Data& prev, int total_t, int ov_t, float new_base, float video_noise = 0.f,
                              float audio_noise = 0.f) {
  av::Data next = make_synthetic_latent(total_t, prev.info.h, prev.info.w, !prev.audio.empty(), new_base, 0.017f);
  const std::size_t hw = std::size_t(prev.info.h) * std::size_t(prev.info.w);
  const int prev_start = prev.info.t - ov_t;
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int f = 0; f < ov_t; ++f) {
      for (std::size_t p = 0; p < hw; ++p) {
        const float v = prev.video[(std::size_t(c) * std::size_t(prev.info.t) + std::size_t(prev_start + f)) * hw + p];
        next.video[(std::size_t(c) * std::size_t(total_t) + std::size_t(f)) * hw + p] = v + video_noise;
      }
    }
  }
  if (!prev.audio.empty()) {
    const int ov_frames = vae::Decoder::output_frames(ov_t);
    const int ov_ticks = engine::audio_ticks_for_frames(ov_frames);
    constexpr int rows = model::audio_in * model::audio_streams;
    for (int r = 0; r < rows; ++r) {
      for (int a = 0; a < ov_ticks; ++a) {
        const float av_val = prev.audio[std::size_t(r) * std::size_t(prev.info.audio_t) +
                                        std::size_t(prev.info.audio_t - ov_ticks + a)];
        next.audio[std::size_t(r) * std::size_t(next.info.audio_t) + std::size_t(a)] = av_val + audio_noise;
      }
    }
  }
  return next;
}

template <class T>
void write_raw_tensor(const fs::path& path, const std::string& key, Dtype dtype,
                      const std::vector<std::int64_t>& shape, const std::vector<T>& vals,
                      const std::vector<std::pair<std::string, std::string>>& meta = {}) {
  const auto bytes = std::as_bytes(std::span(vals));
  const std::pair<std::string, TensorView> tv{key, {dtype, shape, bytes.data(), bytes.size()}};
  write_safetensors(path, std::span(&tv, 1), meta);
}

void test_is_path_and_dtypes(const fs::path& dir) {
  check::require(av::is_path("clip.safetensors"), "lowercase .safetensors detected");
  check::require(av::is_path("C:\\dir\\seg_01.SAFETENSORS"), "uppercase Windows .SAFETENSORS detected");
  check::require(av::is_path(parse::path_from_utf8("caf\xc3\xa9/seg.SafeTensors")), "UTF-8 mixed-case path detected");
  check::require(!av::is_path("clip.mp4") && !av::is_path("clip.safetensors.bak") && !av::is_path("safetensors"),
                 "non-safetensors paths rejected");

  const av::Data src = make_synthetic_latent(7, 2, 4, true, 0.25f, 0.01f, true);
  const fs::path f32_path = dir / "roundtrip_f32.safetensors";
  av::write(f32_path, src, "h3", R"({"seed":42})");
  const Safetensors st(f32_path);
  check::require(st.metadata().at("format") == "tela_av_latent_v1", "write sets format=tela_av_latent_v1");
  check::require(st.metadata().at("family") == "h3", "write sets family=h3");
  check::require(st.metadata().at("tela") == R"({"seed":42})", "write preserves metadata JSON");
  const av::Info probed = av::probe(f32_path, "test");
  check::require(probed.t == 7 && probed.h == 2 && probed.w == 4 && probed.frames == 22 && probed.width() == 64 &&
                     probed.height() == 32 && probed.audio_t == 37 && probed.has_audio_state,
                 "probe reads header dimensions and has_audio_state");
  const av::Data loaded = av::read(f32_path, "test");
  check::require(loaded.video == src.video && loaded.audio == src.audio && loaded.audio_state == src.audio_state,
                 "F32 round-trip preserves video, audio, and audio_state verbatim");

  for (Dtype dt : {Dtype::f16, Dtype::bf16}) {
    const fs::path p = dir / (std::string("dt_") + dtype_name(dt) + ".safetensors");
    std::vector<float> vals(std::size_t(model::latent_channels) * 2 * 2 * 2, 0.5f);
    std::vector<float> avals(std::size_t(model::audio_in) * model::audio_streams * 8, -0.25f);
    if (dt == Dtype::f16) {
      std::vector<__half> hv(vals.begin(), vals.end());
      std::vector<__half> ha(avals.begin(), avals.end());
      const std::pair<std::string, TensorView> ts[] = {
          {"video", {Dtype::f16, {model::latent_channels, 2, 2, 2}, reinterpret_cast<const std::byte*>(hv.data()),
                     hv.size() * sizeof(__half)}},
          {"audio", {Dtype::f16, {model::audio_in, model::audio_streams, 8},
                     reinterpret_cast<const std::byte*>(ha.data()), ha.size() * sizeof(__half)}},
      };
      write_safetensors(p, ts);
    } else {
      std::vector<__nv_bfloat16> bv(vals.begin(), vals.end());
      std::vector<__nv_bfloat16> ba(avals.begin(), avals.end());
      const std::pair<std::string, TensorView> ts[] = {
          {"video", {Dtype::bf16, {model::latent_channels, 2, 2, 2}, reinterpret_cast<const std::byte*>(bv.data()),
                     bv.size() * sizeof(__nv_bfloat16)}},
          {"audio", {Dtype::bf16, {model::audio_in, model::audio_streams, 8},
                     reinterpret_cast<const std::byte*>(ba.data()), ba.size() * sizeof(__nv_bfloat16)}},
      };
      write_safetensors(p, ts);
    }
    const av::Data rd = av::read(p, "test");
    check::require(rd.video == vals && rd.audio == avals && rd.info.frames == 5 && rd.info.audio_t == 8,
                   std::string(dtype_name(dt)) + " video+audio read exact");
  }
}

void test_corrupt_and_invalid_inputs(const fs::path& dir) {
  const fs::path p = dir / "bad.safetensors";
  const auto expect_err = [&](std::string_view sub) {
    const std::string err = check::error_of([&] { (void)av::read(p, "bad"); });
    check::require(err.find(sub) != std::string::npos, "expected '" + std::string(sub) + "', got: " + err);
  };

  {
    std::ofstream f(p, std::ios::binary);
    f << "short";
  }
  expect_err("safetensors");

  write_raw_tensor(p, "not_video", Dtype::f32, {model::latent_channels, 2, 2, 2},
                   std::vector<float>(model::latent_channels * 8, 0.f));
  expect_err("missing 'video'");

  write_raw_tensor(p, "video", Dtype::i32, {model::latent_channels, 2, 2, 2},
                   std::vector<std::int32_t>(model::latent_channels * 8, 0));
  expect_err("F32, F16 or BF16");

  write_raw_tensor(p, "video", Dtype::f32, {model::latent_channels, 3, 2, 2},
                   std::vector<float>(model::latent_channels * 12, 0.f));
  expect_err("time");

  write_raw_tensor(p, "video", Dtype::f32, {model::latent_channels, 2, 3, 2},
                   std::vector<float>(model::latent_channels * 12, 0.f));
  expect_err("spatial");

  std::vector<float> nan_vid(model::latent_channels * 8, 0.f);
  nan_vid[7] = std::numeric_limits<float>::quiet_NaN();
  write_raw_tensor(p, "video", Dtype::f32, {model::latent_channels, 2, 2, 2}, nan_vid);
  expect_err("non-finite");

  std::vector<float> ok_vid(model::latent_channels * 8, 0.f);
  std::vector<float> a1(model::audio_in * model::audio_streams * 8, 0.f);
  std::vector<float> a2(model::audio_in * model::audio_streams * 9, 0.f);
  const std::pair<std::string, TensorView> mismatch_ts[] = {
      {"video", {Dtype::f32, {model::latent_channels, 2, 2, 2}, reinterpret_cast<const std::byte*>(ok_vid.data()),
                 ok_vid.size() * sizeof(float)}},
      {"audio", {Dtype::f32, {model::audio_in, model::audio_streams, 8},
                 reinterpret_cast<const std::byte*>(a1.data()), a1.size() * sizeof(float)}},
      {"audio_state", {Dtype::f32, {model::audio_in, model::audio_streams, 9},
                       reinterpret_cast<const std::byte*>(a2.data()), a2.size() * sizeof(float)}},
  };
  write_safetensors(p, mismatch_ts);
  expect_err("does not match 'audio' time");

  std::vector<float> inf_a(model::audio_in * model::audio_streams * 8, 0.f);
  inf_a[3] = std::numeric_limits<float>::infinity();
  const std::pair<std::string, TensorView> inf_ts[] = {
      {"video", {Dtype::f32, {model::latent_channels, 2, 2, 2}, reinterpret_cast<const std::byte*>(ok_vid.data()),
                 ok_vid.size() * sizeof(float)}},
      {"audio", {Dtype::f32, {model::audio_in, model::audio_streams, 8},
                 reinterpret_cast<const std::byte*>(inf_a.data()), inf_a.size() * sizeof(float)}},
  };
  write_safetensors(p, inf_ts);
  expect_err("non-finite");
}

void test_slice_semantics() {
  const av::Data seg = make_synthetic_latent(27, 2, 2, true, 1.0f, 0.1f);
  check::require(seg.info.frames == 90 && seg.info.audio_t == 150, "90f latent has t=27, audio_t=150");

  const av::Data tail39 = av::slice(seg, 39, true, true, "slice");
  check::require(tail39.info.t == 12 && tail39.info.frames == 39 && tail39.info.audio_t == 65,
                 "tail slice 39f produces t=12 and audio_t=65");
  const std::size_t hw = 4;
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int f = 0; f < 12; ++f) {
      for (std::size_t p = 0; p < hw; ++p) {
        const float got = tail39.video[(std::size_t(c) * 12 + std::size_t(f)) * hw + p];
        const float want = seg.video[(std::size_t(c) * 27 + std::size_t(15 + f)) * hw + p];
        check::require(got == want, "tail video slice matches [15..27) bit-exact");
      }
    }
  }
  constexpr int rows = model::audio_in * model::audio_streams;
  for (int r = 0; r < rows; ++r) {
    for (int a = 0; a < 65; ++a) {
      check::require(tail39.audio[std::size_t(r) * 65 + std::size_t(a)] ==
                         seg.audio[std::size_t(r) * 150 + std::size_t(85 + a)],
                     "tail audio slice matches [85..150) bit-exact");
    }
  }

  const av::Data head39 = av::slice(seg, 39, false, true, "slice");
  check::require(head39.info.t == 12 && head39.info.audio_t == 65 && head39.video[0] == seg.video[0] &&
                     head39.audio[0] == seg.audio[0],
                 "head slice 39f matches [0..12) and audio [0..65)");

  const av::Data no_aud = av::slice(seg, 39, true, false, "slice");
  check::require(no_aud.audio.empty() && no_aud.info.audio_t == 0, "include_audio=false strips audio");

  const av::Data head1 = av::slice(seg, 1, false, true, "slice");
  check::require(head1.info.t == 1 && head1.info.frames == 1 && head1.audio.empty(),
                 "head slice 1f succeeds and drops audio");

  check::require(check::error_of([&] { (void)av::slice(seg, 1, true, false, "slice"); }).find("phase-0") !=
                     std::string::npos,
                 "tail slice 1f from multi-frame video fails closed on phase-0");

  const av::Data still = make_synthetic_latent(1, 2, 2, false, 2.0f);
  const av::Data still_tail = av::slice(still, 1, true, false, "slice");
  check::require(still_tail.info.t == 1 && still_tail.video == still.video, "1-frame still tail slice succeeds");

  const av::Data with_state = make_synthetic_latent(12, 2, 2, true, 0.5f, 0.05f, true);
  check::require(check::error_of([&] { (void)av::slice(with_state, 5, true, true, "slice"); }).find("audio_state") !=
                     std::string::npos,
                 "slice rejects latent with audio_state");
}

void test_stitch_exact_auto_and_crossfade() {
  const av::Data s0 = make_synthetic_latent(27, 2, 2, true, 1.0f, 0.03f);
  const av::Data s1 = make_chained_segment(s0, 27, 12, 2.0f);
  const av::Data s2 = make_chained_segment(s1, 27, 12, 3.0f);
  const av::Data s3 = make_chained_segment(s2, 27, 12, 4.0f);
  const std::vector<av::Data> chain = {s0, s1, s2, s3};

  const av::StitchResult auto_res = av::stitch(chain);
  check::require(auto_res.overlap_frames == std::vector<int>({39, 39, 39}),
                 "4x90f chain auto-detects [39, 39, 39] overlaps");
  check::require(auto_res.data.info.frames == 243 && auto_res.data.info.t == 72 && auto_res.data.info.audio_t == 405,
                 "4x90f chain stitches to exact 243f / t=72 / audio_t=405");

  const std::vector<int> explicit_ov = {39, 39, 39};
  const av::StitchResult exp_res = av::stitch(chain, explicit_ov);
  check::require(exp_res.data.video == auto_res.data.video && exp_res.data.audio == auto_res.data.audio,
                 "explicit and auto-detected stitch produce bit-exact results");

  {
    const av::Data d0 = make_synthetic_latent(22, 2, 2, true, 0.1f, 0.02f);
    const av::Data d1 = make_chained_segment(d0, 22, 12, 1.1f);
    const av::Data d2 = make_chained_segment(d1, 22, 12, 2.1f);
    const av::StitchResult r73 = av::stitch(std::vector<av::Data>{d0, d1, d2});
    check::require(r73.overlap_frames == std::vector<int>({39, 39}) && r73.data.info.frames == 141 &&
                       r73.data.info.t == 42 && r73.data.info.audio_t == 235,
                   "3x73f chain with 39f overlap stitches cleanly to 141f / 235 audio ticks");
    constexpr int rows = model::audio_in * model::audio_streams;
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < 4; ++k) {
        check::require(r73.data.audio[std::size_t(r) * 235 + std::size_t(118 + k)] ==
                           d0.audio[std::size_t(r) * 122 + std::size_t(118 + k)],
                       "73f+73f join 0->1 keeps seam ticks bit-exact without 1-tick-shifted comb filter");
        check::require(r73.data.audio[std::size_t(r) * 235 + std::size_t(174 + k)] ==
                           d1.audio[std::size_t(r) * 122 + std::size_t(118 + k)],
                       "73f+73f+73f join 1->2 keeps seam ticks bit-exact without 1-tick-shifted comb filter");
      }
    }
  }

  {
    const av::Data m0 = make_synthetic_latent(17, 2, 2, true, 0.4f, 0.03f);
    const av::Data m1 = make_chained_segment(m0, 17, 12, 1.4f);
    const av::StitchResult r56 = av::stitch(std::vector<av::Data>{m0, m1});
    check::require(r56.overlap_frames == std::vector<int>({39}) && r56.data.info.frames == 73 &&
                       r56.data.info.audio_t == 122,
                   "2x56f chain with 39f overlap stitches to 73f / 122 audio ticks");
    constexpr int rows = model::audio_in * model::audio_streams;
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < 4; ++k) {
        check::require(r56.data.audio[std::size_t(r) * 122 + std::size_t(89 + k)] ==
                           m0.audio[std::size_t(r) * 93 + std::size_t(89 + k)],
                       "56f+56f join keeps seam ticks bit-exact without 1-tick-shifted comb filter");
      }
    }
  }

  {
    const av::Data c0 = make_synthetic_latent(7, 2, 2, true, 0.2f, 0.02f);
    const av::Data c1 = make_chained_segment(c0, 7, 2, 1.2f);
    const av::Data c2 = make_chained_segment(c1, 7, 2, 2.2f);
    const av::Data c3 = make_chained_segment(c2, 7, 2, 3.2f);
    const av::StitchResult r22 = av::stitch(std::vector<av::Data>{c0, c1, c2, c3}, std::vector<int>{5, 5, 5});
    check::require(r22.data.info.frames == 73 && r22.data.info.audio_t == engine::audio_ticks_for_frames(73) &&
                       r22.data.info.audio_t == 122,
                   "4x22f chain with 5f overlap keeps cumulative audio ticks exact at 122 (zero drift)");
  }

  {
    av::Data flat0 = make_synthetic_latent(17, 2, 2, false, 0.5f, 0.0f);
    av::Data flat1 = flat0;
    const av::StitchResult flat_res = av::stitch(std::vector<av::Data>{flat0, flat1});
    check::require(flat_res.overlap_frames == std::vector<int>({39}),
                   "auto-overlap prefers largest exact k when multiple overlaps have L1 <= 1e-4");
  }

  {
    const av::Data n0 = make_synthetic_latent(27, 2, 2, true, 1.0f, 0.05f);
    const av::Data n1 = make_chained_segment(n0, 27, 12, 5.0f, 0.02f, 0.5f);
    const av::StitchResult nr = av::stitch(std::vector<av::Data>{n0, n1});
    check::require(nr.overlap_frames == std::vector<int>({39}),
                   "auto-overlap picks unique noisy match with L1=0.02 <= 0.05");
    constexpr int rows = model::audio_in * model::audio_streams;
    const int total_a = nr.data.info.audio_t;
    for (int r = 0; r < rows; ++r) {
      check::require(nr.data.audio[std::size_t(r) * total_a + 145] == n0.audio[std::size_t(r) * 150 + 145],
                     "audio tick before 4-tick fade window stays untouched");
      for (int k = 0; k < 4; ++k) {
        const float w_prev = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * (float(k) + 0.5f) / 4.0f));
        const float a_prev = n0.audio[std::size_t(r) * 150 + std::size_t(146 + k)];
        const float a_curr = n1.audio[std::size_t(r) * 150 + std::size_t(61 + k)];
        const float want = w_prev * a_prev + (1.f - w_prev) * a_curr;
        const float got = nr.data.audio[std::size_t(r) * total_a + std::size_t(146 + k)];
        check::require(std::fabs(got - want) < 1e-5f, "4-tick symmetric half-cosine audio crossfade exact");
      }
      check::require(nr.data.audio[std::size_t(r) * total_a + 150] == n1.audio[std::size_t(r) * 150 + 65],
                     "first post-seam audio tick matches seg1 verbatim");
    }
  }

  {
    const av::Data base0 = make_synthetic_latent(17, 2, 2, false, 0.5f, 0.0f);
    av::Data tie1 = base0;
    for (float& v : tie1.video) v += 0.02f;
    check::require(check::error_of([&] { (void)av::stitch(std::vector<av::Data>{base0, tie1}); }).find("ambiguous") !=
                       std::string::npos,
                   "auto-overlap fails closed on ambiguity within 1e-3");
  }

  {
    const av::Data hi0 = make_synthetic_latent(17, 2, 2, false, 0.0f, 0.0f);
    const av::Data hi1 = make_synthetic_latent(17, 2, 2, false, 1.0f, 0.0f);
    check::require(check::error_of([&] { (void)av::stitch(std::vector<av::Data>{hi0, hi1}); }).find("0.05") !=
                       std::string::npos,
                   "auto-overlap fails closed when best L1 > 0.05");
  }

  {
    const av::Data a = make_synthetic_latent(12, 2, 2, true, 0.f);
    const av::Data b = make_synthetic_latent(12, 2, 2, true, 0.f);
    const av::Data silent = make_synthetic_latent(12, 2, 2, false, 0.f);
    const av::Data big_hw = make_synthetic_latent(12, 4, 2, true, 0.f);
    const av::Data with_st = make_synthetic_latent(12, 2, 2, true, 0.f, 0.01f, true);
    const av::Data still = make_synthetic_latent(1, 2, 2, false, 0.f);

    check::require(!check::error_of([&] { (void)av::stitch({}); }).empty(), "0 segments rejected");
    std::vector<av::Data> too_many(av::k_max_stitch_segments + 1, a);
    check::require(!check::error_of([&] { (void)av::stitch(too_many); }).empty(), "65 segments rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, b}, std::vector<int>{5, 5}); }).empty(),
                   "wrong join_overlaps size rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, b}, std::vector<int>{0}); }).empty(),
                   "overlap 0 rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, b}, std::vector<int>{10}); }).empty(),
                   "non-5+17k overlap rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, with_st}, std::vector<int>{5}); }).empty(),
                   "audio_state segment rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, silent}, std::vector<int>{5}); }).empty(),
                   "mixed audio/silent rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, big_hw}, std::vector<int>{5}); }).empty(),
                   "spatial mismatch rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{still, still}, std::vector<int>{5}); }).empty(),
                   "1-frame still multi-segment stitch rejected");
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, b}, std::vector<int>{39}); }).empty(),
                   "ov_t >= curr.t rejected");
    const av::Data longer = make_synthetic_latent(17, 2, 2, true, 0.f);
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, longer}, std::vector<int>{56}); }).empty(),
                   "ov_t > prev.t rejected");

    av::Data short_aud = make_synthetic_latent(12, 2, 2, true, 0.f);
    short_aud.info.audio_t = 4;
    short_aud.audio.assign(std::size_t(model::audio_in) * model::audio_streams * 4, 0.f);
    check::require(!check::error_of([&] { (void)av::stitch(std::vector<av::Data>{a, short_aud}, std::vector<int>{22}); }).empty(),
                   "cumulative audio overlap exhaustion rejected");

    const av::StitchResult single_still = av::stitch(std::vector<av::Data>{still});
    check::require(single_still.data.info.frames == 1 && single_still.overlap_frames.empty(),
                   "single 1-frame still stitch passes through");
  }
}

void test_extend_options_and_upload_policy(const fs::path& dir) {
  const std::vector<std::string_view> pairs = {
      "extend=C:\\clips\\seg1.safetensors:39:tail:at=0",
      "extend=/tmp/seg2.mp4:22:head:at=-22:no-audio:soft",
  };
  const model::Options parsed = model::parse(pairs);
  check::require(parsed.guide_clips.size() == 2, "two --extend specs parsed");
  check::require(parsed.guide_clips[0].path == "C:\\clips\\seg1.safetensors" &&
                     parsed.guide_clips[0].max_frames == 39 &&
                     parsed.guide_clips[0].anchor == engine::ClipAnchor::tail &&
                     parsed.guide_clips[0].frame_index == 0,
                 "Windows --extend :39:tail parsed");
  check::require(parsed.guide_clips[1].path == "/tmp/seg2.mp4" &&
                     parsed.guide_clips[1].max_frames == 22 &&
                     parsed.guide_clips[1].anchor == engine::ClipAnchor::head &&
                     parsed.guide_clips[1].frame_index == -22 && !parsed.guide_clips[1].include_audio &&
                     parsed.guide_clips[1].mode == engine::AnchorMode::cond,
                 "--extend :head:at=-22:no-audio:soft parsed");

  for (const char* bad : {"extend=a.mp4:head:tail", "extend=a.mp4:tail:tail", "extend=a.mp4:head:head"}) {
    const std::vector<std::string_view> one = {bad};
    check::require(!check::error_of([&] { (void)model::parse(one); }).empty(),
                   std::string("duplicate anchor rejected: ") + bad);
  }

  const auto [base_p, sfx] = cli::split_media_option_modifiers("C:\\clips\\seg.safetensors:39:tail:no-audio", "extend");
  check::require(base_p == "C:\\clips\\seg.safetensors" && sfx == ":39:tail:no-audio",
                 "split_media_option_modifiers recognizes :tail and preserves Windows drive letter");

  const engine::OptionDef* ext_def = cli::find_known_option("extend");
  const engine::OptionDef* cvs_def = cli::find_known_option("canvas");
  const engine::OptionDef* msk_def = cli::find_known_option("mask");
  check::require(ext_def && ext_def->allow_latent_upload && cvs_def && cvs_def->allow_latent_upload &&
                     msk_def && !msk_def->allow_latent_upload,
                 "OptionDef::allow_latent_upload is true on canvas & extend and false on mask");

  cli::ScopedTempFiles temps;
  const cli::MediaResolver resolver{cli::SpecMode::http_upload, dir, &temps};
  const std::string data_uri = "data:application/x-safetensors;base64,YQ==";
  check::require(fs::path(resolver.materialize_upload("extend", "a", "seg.safetensors", "application/octet-stream"))
                         .extension() == ".safetensors",
                 "HTTP upload accepts .safetensors for extend");
  check::require(fs::path(resolver.resolve_media("extend", data_uri)).extension() == ".safetensors",
                 "HTTP data URI accepts application/x-safetensors for extend");
  cli::RenderSpec spec;
  cli::apply_spec_field(spec, "extend", data_uri + ":39:tail", cli::SpecMode::http_upload, nullptr, &resolver);
  check::require(spec.options.size() == 1 && spec.options[0].find(".safetensors:39:tail") != std::string::npos,
                 "apply_spec_field materializes data-URI latent extend with :39:tail intact");
}

void test_decode_cli_and_cpu_roundtrip(const fs::path& dir) {
  {
    const bool offline_before = fetch::is_offline();
    const cli::decode::ParsedArgs parsed = cli::decode::parse_args({
        "C:\\latents\\seg1.safetensors",
        "C:\\latents\\seg2.safetensors:overlap=39",
        "seg3.safetensors",
        "--overlap", "22",
        "--crf", "14",
        "--pix-fmt", "yuv444p",
        "--video-codec", "libx264",
        "--video-preset", "fast",
        "--models", "/models",
        "--device", "1",
        "--vram-budget", "12gb",
        "--quant", "vae-video-dec=fp16",
        "--offline",
        "-o", "out.mp4",
    });
    const engine::DecodeBuild& b = parsed.build;
    check::require(parsed.offline.has_value() && *parsed.offline && fetch::is_offline() == offline_before,
                   "decode parse_args records --offline without mutating global offline state");
    check::require(b.inputs.size() == 3 &&
                       b.inputs[0].path == "C:\\latents\\seg1.safetensors" && b.inputs[0].overlap_frames == -1 &&
                       b.inputs[1].path == "C:\\latents\\seg2.safetensors" && b.inputs[1].overlap_frames == 39 &&
                       b.inputs[2].path == "seg3.safetensors" && b.inputs[2].overlap_frames == 22,
                   "decode parse_args handles Windows paths, per-segment :overlap, and global --overlap fallback");
    check::require(b.video_encode.crf == 14 && b.video_encode.pix_fmt == "yuv444p" &&
                       b.video_encode.codec == "libx264" && b.video_encode.preset == "fast",
                   "decode parse_args parses video encode flags");
    check::require(b.output == "out.mp4" && b.options.size() == 4, "decode parse_args forwards model/VAE/VRAM flags");

    const cli::decode::ParsedArgs off_word =
        cli::decode::parse_args({"--offline", "off", "seg1.safetensors", "-o", "out.safetensors"});
    check::require(off_word.offline.has_value() && !*off_word.offline && off_word.build.inputs.size() == 1 &&
                       off_word.build.inputs[0].path == "seg1.safetensors",
                   "decode parse_args handles '--offline off' before positional path");
    const cli::decode::ParsedArgs off_eq =
        cli::decode::parse_args({"--offline=0", "seg1.safetensors", "-o", "out.safetensors"});
    check::require(off_eq.offline.has_value() && !*off_eq.offline && fetch::is_offline() == offline_before,
                   "decode parse_args handles '--offline=0' purely");
    const cli::decode::ParsedArgs bare_before_pos =
        cli::decode::parse_args({"--offline", "seg1.safetensors", "-o", "out.safetensors"});
    check::require(bare_before_pos.offline.has_value() && *bare_before_pos.offline &&
                       bare_before_pos.build.inputs.size() == 1 &&
                       bare_before_pos.build.inputs[0].path == "seg1.safetensors",
                   "decode parse_args treats bare --offline before filename as true without consuming filename");

    const cli::decode::ParsedArgs vae_opt =
        cli::decode::parse_args({"seg1.safetensors", "--vae", "/v/flux_vae.safetensors", "-o", "out.png"});
    check::require(vae_opt.build.options == std::vector<std::string>{"vae=/v/flux_vae.safetensors"},
                   "decode parse_args accepts any family OptionDef with model_subdir=vae without H3 hardcoding");
  }

  for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
           {"seg1.safetensors:overlap=39", "-o", "out.mp4"},
           {"seg1.safetensors", "seg2.safetensors:overlap=0", "-o", "out.mp4"},
           {"seg1.safetensors", "seg2.safetensors:bogus=1", "-o", "out.mp4"},
           {"seg1.safetensors", "--overlap", "0", "-o", "out.mp4"},
           {"seg1.safetensors"},
           {"-o", "out.mp4"},
           {"seg1.safetensors", "--bogus-flag", "1", "-o", "out.mp4"},
       }) {
    check::require(!check::error_of([&] { (void)cli::decode::parse_args(bad); }).empty(),
                   "invalid tela decode args rejected");
  }

  const av::Data s0 = make_synthetic_latent(27, 2, 2, true, 0.5f, 0.02f);
  const av::Data s1 = make_chained_segment(s0, 27, 12, 1.5f);
  const fs::path p0 = dir / "seg0.safetensors";
  const fs::path p1 = dir / "seg1.safetensors";
  const fs::path stitched_out = dir / "stitched" / "out.safetensors";
  av::write(p0, s0, "h3");
  av::write(p1, s1, "");

  engine::DecodeBuild req;
  req.inputs = {{p0, -1}, {p1, -1}};
  req.output = stitched_out;
  req.options = {"ram-budget=16gb"};
  {
    const std::size_t outer_budget = std::size_t(24) << 30;
    const os::ScopedRamBudget outer_guard(outer_budget, true);
    const engine::DecodeSummary sum = engine::decode_latents(req);
    check::require(os::explicit_host_ram_budget_bytes() == std::optional<std::size_t>(outer_budget),
                   "decode_latents restores prior process RAM budget on scope exit");
    check::require(sum.latent_only && sum.family == "h3" && sum.frames == 141 && sum.width == 32 && sum.height == 32 &&
                       sum.segments == 2 && sum.overlap_frames == std::vector<int>({39}) && sum.has_audio,
                   "CPU-only decode_latents -o out.safetensors succeeds with default family fallback");
  }
  const av::Data reloaded = av::read(stitched_out, "check");
  const av::StitchResult expected = av::stitch(std::vector<av::Data>{s0, s1});
  check::require(reloaded.video == expected.data.video && reloaded.audio == expected.data.audio,
                 "CPU-only decode_latents output matches av_latent::stitch bit-exact");

  const fs::path foreign = dir / "foreign.safetensors";
  av::write(foreign, s0, "seedvr2");
  check::require(check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{p0, -1}, {foreign, -1}};
                   bad_req.output = dir / "mixed.safetensors";
                   (void)engine::decode_latents(bad_req);
                 }).find("mix") != std::string::npos,
                 "decode_latents rejects mixed latent families");
  check::require(check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{foreign, -1}};
                   bad_req.output = dir / "unsup.safetensors";
                   (void)engine::decode_latents(bad_req);
                 }).find("does not support") != std::string::npos,
                 "decode_latents rejects unsupported family");

  const fs::path unknown_fam = dir / "unknown_fam.safetensors";
  av::write(unknown_fam, s0, "flux");
  check::require(check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{unknown_fam, -1}};
                   bad_req.output = dir / "unk.safetensors";
                   (void)engine::decode_latents(bad_req);
                 }).find("unsupported") != std::string::npos,
                 "decode_latents rejects unknown family");

  const fs::path non_latent = dir / "non_latent.safetensors";
  {
    const std::vector<float> dummy(4, 1.f);
    const TensorSpec spec{"weight", "F32", {4}, dummy.size() * sizeof(float)};
    SafetensorsStreamWriter w(non_latent, std::span<const TensorSpec>(&spec, 1));
    w.write_host(dummy.data(), spec.bytes);
    w.finish();
  }
  check::require(check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{non_latent, -1}};
                   bad_req.output = dir / "non_latent_out.safetensors";
                   (void)engine::decode_latents(bad_req);
                 }).find("missing 'family' metadata") != std::string::npos,
                 "decode_latents rejects non-latent safetensors missing family and format metadata");

  const fs::path state_path = dir / "early_stop.safetensors";
  av::write(state_path, make_synthetic_latent(12, 2, 2, true, 0.f, 0.01f, true), "h3");
  check::require(check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{state_path, -1}};
                   bad_req.output = dir / "early.safetensors";
                   (void)engine::decode_latents(bad_req);
                 }).find("audio_state") != std::string::npos,
                 "decode_latents rejects audio_state upfront");

  const fs::path still_path = dir / "still.safetensors";
  av::write(still_path, make_synthetic_latent(1, 2, 2, false, 0.f), "h3");
  check::require(!check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{still_path, -1}};
                   bad_req.output = dir / "still.mp4";
                   (void)engine::decode_latents(bad_req);
                 }).empty(),
                 "1-frame still to .mp4 rejected upfront");
  check::require(!check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{p0, -1}};
                   bad_req.output = dir / "vid.png";
                   (void)engine::decode_latents(bad_req);
                 }).empty(),
                 "multi-frame video to .png rejected upfront");
  check::require(!check::error_of([&] {
                   engine::DecodeBuild bad_req;
                   bad_req.inputs = {{p0, -1}};
                   bad_req.output = dir / "vid.txt";
                   (void)engine::decode_latents(bad_req);
                 }).empty(),
                 "unsupported output extension rejected upfront");

  const fs::path exe_dir = os::executable_dir();
  const fs::path cli_bin = exe_dir / (os::k_is_windows ? "tela.exe" : "tela");
  if (fs::is_regular_file(cli_bin)) {
    const fs::path sub_out = dir / "cli_subproc_out.safetensors";
    const int rc = os::run_subprocess_stdin(
        {parse::utf8_from_path(cli_bin), "decode", parse::utf8_from_path(p0), parse::utf8_from_path(p1), "-o",
         parse::utf8_from_path(sub_out)},
        nullptr, 0);
    check::require(rc == 0 && fs::is_regular_file(sub_out), "tela decode subprocess stitches on CPU");
    check::require(av::read(sub_out, "subproc").video == expected.data.video,
                   "tela decode subprocess output matches bit-exact");
  }
}

void test_latent_extend_pipeline_cpu(const fs::path& dir) {
  const av::Data seg0 = make_synthetic_latent(27, 4, 4, true, 0.3f, 0.02f);
  const fs::path seg0_path = dir / "seg0_ext.safetensors";
  av::write(seg0_path, seg0, "h3");

  model::Model model;
  model.weights.has_audio = true;

  auto run_resolve = [&](model::Options opts, int width, int height, int frames) {
    if (opts.pack.knots.empty()) opts.pack.knots = {1.f, 0.5f, 0.f};
    if (opts.window_frames == 0) opts.window_frames = frames;
    models::h3::RenderState st;
    st.eff.prompt = "continuation";
    st.eff.width = width;
    st.eff.height = height;
    st.eff.frames = frames;
    st.eff_pack = opts.pack;
    models::h3::resolve_inputs(opts, model, st);
    return st;
  };

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":39";
    const std::vector<std::string_view> pairs = {ext_arg, "decode=off"};
    const model::Options opts = model::parse(pairs);
    models::h3::RenderState st = run_resolve(opts, 0, 0, 90);
    check::require(st.geometry.width == 64 && st.geometry.height == 64 && st.geometry.extend_canvas_inherited,
                   "latent --extend inherits 64x64 canvas geometry from safetensors header");

    engine::Codecs codecs(engine::CodecPaths{.is_preload_codecs = false, .is_oneshot = true});
    engine::RenderResult res;
    models::h3::encode_guide_clips(opts, model, codecs, st, nullptr, res);
    check::require(st.guide_clip_keyframes.size() == 1, "latent --extend produced 1 keyframe without loading VAEs");
    const engine::Keyframe& kf = st.guide_clip_keyframes[0];
    const av::Data want = av::slice(seg0, 39, true, true, "want");
    check::require(kf.frame_index == 0 && kf.t == 12 && kf.h == 4 && kf.w == 4 && kf.audio_t == 65 &&
                       kf.is_mask_bridge && kf.latent == want.video && kf.audio_latent == want.audio,
                   "latent --extend default auto anchor slices trailing 39f video + 65-tick audio bit-exact");
  }

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":39:at=-39";
    const std::vector<std::string_view> pairs = {ext_arg};
    const model::Options opts = model::parse(pairs);
    models::h3::RenderState st = run_resolve(opts, 64, 64, 90);
    engine::Codecs codecs(engine::CodecPaths{.is_preload_codecs = false, .is_oneshot = true});
    engine::RenderResult res;
    models::h3::encode_guide_clips(opts, model, codecs, st, nullptr, res);
    const av::Data want_head = av::slice(seg0, 39, false, true, "want_head");
    check::require(st.guide_clip_keyframes[0].frame_index == 51 &&
                       st.guide_clip_keyframes[0].latent == want_head.video &&
                       st.guide_clip_keyframes[0].audio_latent == want_head.audio,
                   "latent --extend :at=-39 default auto anchor slices head 39f");
  }

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":39";
    const std::vector<std::string_view> pairs = {ext_arg};
    const model::Options opts = model::parse(pairs);
    check::require(check::error_of([&] { (void)run_resolve(opts, 96, 64, 90); }).find("cannot rescale") !=
                       std::string::npos,
                   "resolve_inputs fails fast on latent --extend geometry mismatch");
  }

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":1:tail:soft";
    const std::vector<std::string_view> pairs = {ext_arg};
    const model::Options opts = model::parse(pairs);
    check::require(check::error_of([&] { (void)run_resolve(opts, 64, 64, 90); }).find("tail-slice 1 frame") !=
                       std::string::npos,
                   "resolve_inputs fails fast on latent --extend :1:tail phase error");
  }

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":22";
    const std::vector<std::string_view> pairs = {ext_arg};
    const model::Options opts = model::parse(pairs);
    check::require(check::error_of([&] { (void)run_resolve(opts, 64, 64, 90); }).find("39 + 51k") !=
                       std::string::npos,
                   "resolve_inputs fails fast on mask-bridge audio span rule");
  }

  {
    const fs::path st_path = dir / "seg_state.safetensors";
    av::write(st_path, make_synthetic_latent(27, 4, 4, true, 0.f, 0.01f, true), "h3");
    const std::string ext_arg = "extend=" + parse::utf8_from_path(st_path) + ":39";
    const std::vector<std::string_view> pairs = {ext_arg};
    const model::Options opts = model::parse(pairs);
    check::require(check::error_of([&] { (void)run_resolve(opts, 64, 64, 90); }).find("audio_state") !=
                       std::string::npos,
                   "resolve_inputs fails fast on latent --extend with audio_state");
  }

  {
    const std::string ext_arg = "extend=" + parse::utf8_from_path(seg0_path) + ":39:soft";
    const std::vector<std::string_view> geom_up = {ext_arg, "latent-upscaler=up.safetensors:denoise=0.4:x2"};
    const model::Options opts_up = model::parse(geom_up);
    check::require(check::error_of([&] { (void)run_resolve(opts_up, 64, 64, 90); }).find("geometry-changing") !=
                       std::string::npos,
                   "check_two_stage_upfront rejects latent --extend :soft with geometry-changing two-stage upscaler");

    const std::vector<std::string_view> same_up = {ext_arg, "latent-upscaler=none:denoise=0.4"};
    const model::Options opts_same = model::parse(same_up);
    const models::h3::RenderState ok_same = run_resolve(opts_same, 64, 64, 90);
    check::require(ok_same.two_stage.active && ok_same.two_stage.target_width == 64 &&
                       ok_same.two_stage.target_height == 64,
                   "check_two_stage_upfront allows latent --extend :soft with same-size refine");
  }

  {
    model::Options v_opts = model::parse(engine::Options{});
    check::require(v_opts.image_vae == "auto", "default image_vae starts as auto");
    model::resolve_vae_paths(v_opts, {}, false, false, false);
    check::require(v_opts.image_vae.empty(), "resolve_vae_paths(include_image_vae=false) clears default auto image_vae");
    engine::Codecs codecs(model::make_codec_paths(v_opts, model::CodecPathScope::decode));
    Arena arena;
    const std::vector<float> dummy(16, 0.f);
    check::require(check::error_of([&] {
                     (void)codecs.decode_latent(dummy, 1 << 20, 1 << 20, 1 << 20, {}, 0, 1.0f, arena, nullptr);
                   }).find("overflow") != std::string::npos,
                   "Codecs::decode_latent rejects overflowing dimensions before size_t multiplication");
  }
}

void test_video_tail_read_clip(const fs::path& dir) {
  if (!engine::find_media_tool("ffmpeg") || !engine::find_media_tool("ffprobe")) return;
  constexpr int w = 64, h = 64, frames = 22, rate = 32000;
  std::vector<std::uint8_t> rgb(std::size_t(frames) * h * w * 3, 0);
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t v = static_cast<std::uint8_t>(f < 17 ? 20 : 230);
    std::fill_n(rgb.data() + std::size_t(f) * h * w * 3, std::size_t(h) * w * 3, v);
  }
  const int total_samples = int(std::llround(double(frames) * rate / 24.0));
  std::vector<float> pcm(std::size_t(total_samples) * 2, 0.f);
  const int tail_start = int(std::llround(17.0 * rate / 24.0));
  for (int i = tail_start; i < total_samples; ++i) {
    const float s = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * float(i) / float(rate));
    pcm[std::size_t(i) * 2] = pcm[std::size_t(i) * 2 + 1] = s;
  }

  const fs::path mp4 = dir / "tail_test.mp4";
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = w;
  out.height = h;
  out.audio = pcm.data();
  out.audio_samples = total_samples;
  out.audio_rate = rate;
  engine::write_clip(out, mp4, {.crf = 0, .pix_fmt = "yuv420p", .codec = "libx264", .preset = "ultrafast"}, 24.0);

  const engine::Clip full = engine::read_clip(mp4, 0, 24.0);
  check::require(full.count == frames && full.audio_samples > 0 && full.audio_rate > 0,
                 "read_clip(max_frames=0) reads full clip for :tail slicing");
  const std::size_t fbytes = std::size_t(full.height) * full.width * 3;
  const int head_mean = full.frames[0];
  const int tail_mean = full.frames[std::size_t(full.count - 5) * fbytes];
  check::require(head_mean < 60 && tail_mean > 180,
                 "trailing 5 RGB frames differ cleanly from head frames");

  const int span_samples = std::max(1, int(std::llround(5.0 * double(full.audio_rate) / 24.0)));
  const int use_samples = std::min(full.audio_samples, span_samples);
  const int start_sample = full.audio_samples - use_samples;
  double head_energy = 0.0, tail_energy = 0.0;
  for (int i = 0; i < use_samples; ++i) {
    head_energy += std::fabs(double(full.audio[std::size_t(i) * 2]));
    tail_energy += std::fabs(double(full.audio[std::size_t(start_sample + i) * 2]));
  }
  check::require(tail_energy > head_energy * 5.0 + 10.0,
                 "trailing stereo PCM slice carries the tail audio signal");
}

}

int main() {
  return check::run("h3_av_latent", [] {
    const check::ScratchDir tmp("h3_av_latent");
    test_is_path_and_dtypes(tmp.dir);
    test_corrupt_and_invalid_inputs(tmp.dir);
    test_slice_semantics();
    test_stitch_exact_auto_and_crossfade();
    test_extend_options_and_upload_policy(tmp.dir);
    test_decode_cli_and_cpu_roundtrip(tmp.dir);
    test_latent_extend_pipeline_cpu(tmp.dir);
    test_video_tail_read_clip(tmp.dir);
  });
}
