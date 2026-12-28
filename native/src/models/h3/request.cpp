#include "models/h3/request.h"

#include "core/parse.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::engine {

namespace {

using layout::Kind;
using model::Request;
using Shape = std::vector<std::int64_t>;

constexpr std::int64_t k_any = -1;
using model::audio_in;
using model::audio_streams;
using model::latent_channels;

Shape video_shape(const Request& r) { return {latent_channels, r.video_t, r.video_h, r.video_w}; }
Shape audio_shape(const Request& r) { return {audio_in, audio_streams, r.audio_t}; }

std::size_t floats_of(const Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t(1), [](std::size_t n, std::int64_t d) { return n * std::size_t(d); });
}

std::string show(const Shape& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) out += (i ? ", " : "") + (shape[i] == k_any ? std::string("n") : std::to_string(shape[i]));
  return out + "]";
}

int rows_of(const layout::Layout& lay, Kind a, Kind b) {
  int rows = 0;
  for (const auto& s : lay.segments)
    if (s.kind == a || s.kind == b) rows += s.end - s.begin;
  return rows;
}

void validate(const Request& r) {
  const auto fail = [](const std::string& what) { throw std::runtime_error("request: " + what); };
  const auto check_layout = [&](const layout::Layout& lay, const char* label) {
    if (lay.engine_row.size() != std::size_t(lay.rows) || lay.positions.size() != std::size_t(lay.rows) * 3)
      fail(std::string(label) + ": engine_row and positions must have one entry per row (" + std::to_string(lay.rows) + ")");
    for (const auto& s : lay.segments) {
      if (s.kind == Kind::video && (s.t != r.video_t || s.h * 2 != r.video_h || s.w * 2 != r.video_w))
        fail(std::string(label) + ": video is " + std::to_string(r.video_t) + "x" + std::to_string(r.video_h) + "x" +
             std::to_string(r.video_w) + " but its segment grid is " + std::to_string(s.t) + "x" + std::to_string(s.h) +
             "x" + std::to_string(s.w) + " patches");
      if (s.kind == Kind::audio && s.end - s.begin != audio_streams * r.audio_t)
        fail(std::string(label) + ": audio_t " + std::to_string(r.audio_t) + " does not match its segment's " +
             std::to_string(s.end - s.begin) + " rows");
    }
  };
  check_layout(r.layout, "layout");
  if (r.cond_video_no_kf_rows < 0) fail("cond_video_no_kf_rows must be non-negative");
  if (r.cond_audio_no_kf_rows < 0) fail("cond_audio_no_kf_rows must be non-negative");
  if (r.layout_no_kf.rows > 0) {
    check_layout(r.layout_no_kf, "layout_no_kf");
    if (r.layout_no_kf.rows > r.layout.rows) fail("layout_no_kf has more rows than layout");
    if (!(r.keyframe_until >= 0.f && r.keyframe_until <= 1.f)) fail("keyframe_until must be in [0, 1]");
    const int total_cond = int(r.cond_video.size() / model::video_in);
    const int no_kf_cond = rows_of(r.layout_no_kf, Kind::cond, Kind::ref_img);
    if (r.cond_video_no_kf_rows > total_cond || r.cond_video_no_kf_rows + no_kf_cond != total_cond)
      fail("cond_video_no_kf_rows " + std::to_string(r.cond_video_no_kf_rows) + " out of bounds for cond_video (" +
           std::to_string(total_cond) + " rows, layout_no_kf needs " + std::to_string(no_kf_cond) + ")");
    const int total_cond_a = int(r.cond_audio.size() / model::audio_in);
    const int no_kf_cond_a = rows_of(r.layout_no_kf, Kind::cond_audio, Kind::ref_audio);
    if (r.cond_audio_no_kf_rows > total_cond_a || r.cond_audio_no_kf_rows + no_kf_cond_a != total_cond_a)
      fail("cond_audio_no_kf_rows " + std::to_string(r.cond_audio_no_kf_rows) + " out of bounds for cond_audio (" +
           std::to_string(total_cond_a) + " rows, layout_no_kf needs " + std::to_string(no_kf_cond_a) + ")");
  }
  if (r.layout_uncond_no_kf.rows > 0) {
    check_layout(r.layout_uncond_no_kf, "layout_uncond_no_kf");
    if (r.layout_uncond.rows > 0 && r.layout_uncond_no_kf.rows > r.layout_uncond.rows)
      fail("layout_uncond_no_kf has more rows than layout_uncond");
  }
  if (r.sigmas.size() < 2) fail("sigmas has " + std::to_string(r.sigmas.size()) + " values, a render needs at least 2");
  if (!(std::isfinite(r.prefix_noise_aug) && r.prefix_noise_aug >= 0.f && r.prefix_noise_aug <= 0.5f))
    fail("prefix_noise_aug must be finite in [0, 0.5]");
  if (r.guidance.slg_block_mask >> model::block_count)
    fail("guidance.slg_block_mask sets a block past " + std::to_string(model::block_count - 1));
  const int steps = int(r.sigmas.size()) - 1;
  const int count = model::noise_count(r.sampler, r.sigmas);
  const auto check_noise = [&](const char* name, const std::vector<std::vector<float>>& noises, const Shape& latent) {
    if (noises.size() != std::size_t(count))
      fail(std::string(name) + " has " + std::to_string(noises.size()) + " noises, sampler " + std::string(parse::name_of(model::sampler_names, r.sampler)) + " with " + std::to_string(steps) +
           " steps needs " + std::to_string(count));
    for (const auto& noise : noises)
      if (noise.size() != floats_of(latent)) fail(std::string(name) + " has a noise of " + std::to_string(noise.size()) + " values, the latent has " + std::to_string(floats_of(latent)));
  };
  if (!r.control_latent.empty() && r.control_latent.size() != floats_of(video_shape(r)))
    fail("control_latent has " + std::to_string(r.control_latent.size()) + " values, the video latent has " +
         std::to_string(floats_of(video_shape(r))));
  check_noise("step_noise_video", r.step_noise_video, video_shape(r));
  check_noise("step_noise_audio", r.step_noise_audio, audio_shape(r));
}

class Reader {
 public:
  explicit Reader(const std::filesystem::path& file) : file_(file), tensors_(file) {}

  template <class T>
  std::vector<T> take(const char* name, Dtype dtype, const Shape& expected, bool is_empty_ok = false) const {
    const TensorView& view = tensors_.at(name);
    if (view.dtype != dtype) fail(name, "has another dtype than the request format's");
    if (is_empty_ok && view.shape == Shape{0}) return {};
    const bool is_shape_ok = view.shape.size() == expected.size() &&
                             std::equal(view.shape.begin(), view.shape.end(), expected.begin(), [](std::int64_t got, std::int64_t want) { return want == k_any || got == want; });
    if (!is_shape_ok) fail(name, "has shape " + show(view.shape) + ", expected " + show(expected));
    std::vector<T> out(view.bytes / sizeof(T));
    if (view.bytes > 0) std::memcpy(out.data(), view.data, view.bytes);
    return out;
  }

  template <class T>
  T scalar(const char* name, Dtype dtype) const { return take<T>(name, dtype, {})[0]; }

  bool has(std::string_view name) const { return tensors_.has(name); }

  std::int64_t shape0(const char* name) const {
    const TensorView& view = tensors_.at(name);
    return view.shape.empty() ? 0 : view.shape[0];
  }

  [[noreturn]] void fail(const char* name, const std::string& what) const {
    throw std::runtime_error(file_.string() + ": " + name + " " + what);
  }

 private:
  std::filesystem::path file_;
  Safetensors tensors_;
};

std::vector<layout::Segment> read_segments(const Reader& in, const char* name = "segments") {
  const auto table = in.take<std::int32_t>(name, Dtype::i32, {k_any, 6});
  if (table.empty()) in.fail(name, "is empty");
  std::vector<layout::Segment> segments;
  for (std::size_t i = 0; i < table.size(); i += 6) {
    if (table[i + 2] < 0 || table[i + 2] > int(Kind::video)) in.fail(name, "has the unknown kind " + std::to_string(table[i + 2]));
    segments.push_back({table[i], table[i + 1], Kind(table[i + 2]), table[i + 3], table[i + 4], table[i + 5]});
  }
  return segments;
}

std::vector<std::vector<float>> read_step_noise(const Reader& in, const char* name, const Shape& latent) {
  Shape expected = latent;
  expected.insert(expected.begin(), k_any);
  const auto stacked = in.take<float>(name, Dtype::f32, expected);
  const std::size_t each = floats_of(latent);
  if (each == 0) return std::vector<std::vector<float>>(std::size_t(in.shape0(name)));
  std::vector<std::vector<float>> noises;
  for (std::size_t at = 0; at < stacked.size(); at += each) noises.emplace_back(stacked.begin() + at, stacked.begin() + at + each);
  return noises;
}

template <class T>
TensorView view(Dtype dtype, Shape shape, std::span<const T> values) {
  return {dtype, std::move(shape), reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(T)};
}

template <class T>
TensorView scalar_view(Dtype dtype, const T& value) { return view<T>(dtype, {}, std::span<const T>(&value, 1)); }

std::vector<float> stack(const std::vector<std::vector<float>>& noises) {
  std::vector<float> out;
  for (const auto& noise : noises) out.insert(out.end(), noise.begin(), noise.end());
  return out;
}

}

namespace request {

inline constexpr std::size_t k_guidance_fields = 12;

std::array<float, k_guidance_fields> guidance_fields(const model::GuidanceConfig& g) {
  return {float(int(g.mode)),
          g.zero_star_init_zero ? 1.f : 0.f,
          g.apg_eta,
          g.apg_norm_threshold,
          g.apg_momentum,
          g.tcfg ? 1.f : 0.f,
          g.cfg_norm_strength,
          g.cfg_norm_pre ? 1.f : 0.f,
          g.slg_scale,
          g.slg_start,
          g.slg_end,
          g.slg_rescale};
}

model::GuidanceConfig guidance_from_fields(std::span<const float> f, std::uint64_t slg_block_mask) {
  const auto fail = [](const std::string& what) { throw std::runtime_error("request: 'guidance' " + what); };
  if (f.size() < k_guidance_fields)
    fail("must hold " + std::to_string(k_guidance_fields) + " floats");
  for (const float v : f)
    if (!std::isfinite(v)) fail("carries a non-finite field");
  model::GuidanceConfig g;
  if (!(f[0] >= float(int(model::CfgMode::linear)) && f[0] <= float(int(model::CfgMode::apg))) ||
      std::trunc(f[0]) != f[0])
    fail("carries an unknown CfgMode");
  g.mode = model::CfgMode(int(f[0]));
  g.zero_star_init_zero = f[1] != 0.f;
  g.apg_eta = f[2];
  g.apg_norm_threshold = f[3];
  g.apg_momentum = f[4];
  g.tcfg = f[5] != 0.f;
  g.cfg_norm_strength = f[6];
  g.cfg_norm_pre = f[7] != 0.f;
  g.slg_scale = f[8];
  g.slg_start = f[9];
  g.slg_end = f[10];
  g.slg_rescale = f[11];
  if (!(g.apg_norm_threshold >= 0.f)) fail("apg_norm_threshold must be >= 0");
  if (!(g.cfg_norm_strength >= 0.f)) fail("cfg_norm_strength must be >= 0");
  if (!(g.slg_scale >= 0.f)) fail("slg_scale must be >= 0");
  if (!(g.slg_start >= 0.f && g.slg_end <= 1.f && g.slg_start <= g.slg_end))
    fail("slg range must satisfy 0 <= start <= end <= 1");
  if (!(g.slg_rescale >= 0.f && g.slg_rescale <= 1.f)) fail("slg_rescale must be in [0, 1]");
  if (slg_block_mask >> model::block_count)
    fail("guidance_slg_mask sets a block past " + std::to_string(model::block_count - 1));
  g.slg_block_mask = slg_block_mask;
  return g;
}

model::Request read(const std::filesystem::path& file) {
  const Reader in(file);
  Request r;

  auto segments = read_segments(in);
  if (in.has("target_grid_audio")) {
    const auto flags = in.take<std::uint8_t>("target_grid_audio", Dtype::u8, {std::int64_t(segments.size())});
    for (std::size_t i = 0; i < flags.size(); ++i) segments[i].uses_target_grid = flags[i] != 0;
  }
  const auto positions = in.take<double>("positions", Dtype::f64, {k_any, 3});
  const auto tags = in.take<std::uint8_t>("tags", Dtype::u8, {k_any});
  r.layout = layout::regroup(segments, positions, tags);

  r.text = in.take<__nv_bfloat16>("text", Dtype::bf16, {segments.front().end, model::text_dim});
  r.cond_video = in.take<float>("cond_video", Dtype::f32, {rows_of(r.layout, Kind::cond, Kind::ref_img), model::video_in});
  r.cond_audio = in.take<float>("cond_audio", Dtype::f32, {rows_of(r.layout, Kind::cond_audio, Kind::ref_audio), model::audio_in});
  r.visual_aug = in.scalar<float>("visual_aug", Dtype::f32);
  r.audio_aug = in.scalar<float>("audio_aug", Dtype::f32);
  if (in.has("prefix_noise_aug")) r.prefix_noise_aug = in.scalar<float>("prefix_noise_aug", Dtype::f32);

  r.video_t = in.scalar<std::int32_t>("video_t", Dtype::i32);
  r.video_h = in.scalar<std::int32_t>("video_h", Dtype::i32);
  r.video_w = in.scalar<std::int32_t>("video_w", Dtype::i32);
  r.audio_t = in.scalar<std::int32_t>("audio_t", Dtype::i32);
  if (std::min({r.video_t, r.video_h, r.video_w}) <= 0 || r.audio_t < 0) in.fail("video_t", "and video_h, video_w must be positive and audio_t non-negative");
  r.audio_scale = in.scalar<float>("audio_scale", Dtype::f32);
  const Shape video = video_shape(r), audio = audio_shape(r);
  r.video = in.take<float>("video", Dtype::f32, video);
  r.audio = in.take<float>("audio", Dtype::f32, audio);
  r.noise_video = in.take<float>("noise_video", Dtype::f32, video);
  r.noise_audio = in.take<float>("noise_audio", Dtype::f32, audio);
  r.clean_video = in.take<float>("clean_video", Dtype::f32, video);
  r.clean_audio = in.take<float>("clean_audio", Dtype::f32, audio);
  r.mask_video = in.take<float>("mask_video", Dtype::f32, video, true);
  r.mask_audio = in.take<float>("mask_audio", Dtype::f32, audio, true);
  r.step_noise_video = read_step_noise(in, "step_noise_video", video);
  r.step_noise_audio = read_step_noise(in, "step_noise_audio", audio);

  r.sigmas = in.take<float>("sigmas", Dtype::f32, {k_any});
  const auto sampler = in.take<char>("sampler", Dtype::u8, {k_any});
  r.sampler = parse::named("sampler", std::string_view(sampler.data(), sampler.size()), model::sampler_names);
  r.shift_video = in.scalar<float>("shift_video", Dtype::f32);
  r.shift_audio = in.scalar<float>("shift_audio", Dtype::f32);
  if (in.has("keyframe_until") && in.has("segments_no_kf") && in.has("positions_no_kf")) {
    r.keyframe_until = in.scalar<float>("keyframe_until", Dtype::f32);
    r.cond_video_no_kf_rows = in.scalar<std::int32_t>("cond_video_no_kf_rows", Dtype::i32);
    if (in.has("cond_audio_no_kf_rows"))
      r.cond_audio_no_kf_rows = in.scalar<std::int32_t>("cond_audio_no_kf_rows", Dtype::i32);
    r.layout_no_kf = layout::regroup(read_segments(in, "segments_no_kf"),
                                     in.take<double>("positions_no_kf", Dtype::f64, {k_any, 3}), tags);
  }
  if (in.has("guidance")) {
    const auto fields = in.take<float>("guidance", Dtype::f32, {std::int64_t(k_guidance_fields)});
    const auto mask = in.has("guidance_slg_mask")
                          ? std::uint64_t(in.scalar<std::int64_t>("guidance_slg_mask", Dtype::i64))
                          : std::uint64_t(0);
    r.guidance = guidance_from_fields(fields, mask);
  }
  if (in.has("control_latent")) {
    r.control_latent = in.take<float>("control_latent", Dtype::f32, video);
    const auto schedule = in.take<float>("control_schedule", Dtype::f32, {3});
    r.control = {.strength = schedule[0], .start = schedule[1], .end = schedule[2]};
  }
  if (in.has("segments_uncond_no_kf") && in.has("positions_uncond_no_kf") && in.has("tags_uncond_no_kf")) {
    r.layout_uncond_no_kf = layout::regroup(read_segments(in, "segments_uncond_no_kf"),
                                            in.take<double>("positions_uncond_no_kf", Dtype::f64, {k_any, 3}),
                                            in.take<std::uint8_t>("tags_uncond_no_kf", Dtype::u8, {k_any}));
  }
  validate(r);
  return r;
}

void write(const model::Request& r, const std::filesystem::path& file) {
  validate(r);
  const std::string_view sampler = parse::name_of(model::sampler_names, r.sampler);
  struct PackedLayout {
    std::vector<std::int32_t> segs;
    std::vector<double> pos;
  } main_lay, no_kf_lay, uncond_no_kf_lay;
  const auto step_video = stack(r.step_noise_video), step_audio = stack(r.step_noise_audio);
  const Shape video = video_shape(r), audio = audio_shape(r);
  const std::int64_t count = std::int64_t(r.step_noise_video.size());
  const auto stacked = [&](Shape latent) { latent.insert(latent.begin(), count); return latent; };
  const auto mask = [](const std::vector<float>& values, const Shape& latent) { return view<float>(Dtype::f32, values.empty() ? Shape{0} : latent, values); };

  std::vector<std::pair<std::string, TensorView>> tensors;
  auto emit_layout = [&](const layout::Layout& lay, const char* suffix, bool with_tags, PackedLayout& buf) {
    for (const auto& s : lay.segments) buf.segs.insert(buf.segs.end(), {s.begin, s.end, int(s.kind), s.t, s.h, s.w});
    buf.pos.resize(lay.positions.size());
    for (int row = 0; row < lay.rows; ++row)
      std::copy_n(lay.positions.begin() + std::size_t(lay.engine_row[row]) * 3, 3, buf.pos.begin() + std::size_t(row) * 3);
    tensors.emplace_back(std::string("segments") + suffix, view<std::int32_t>(Dtype::i32, {std::int64_t(lay.segments.size()), 6}, buf.segs));
    tensors.emplace_back(std::string("positions") + suffix, view<double>(Dtype::f64, {lay.rows, 3}, buf.pos));
    if (with_tags)
      tensors.emplace_back(std::string("tags") + suffix, view<std::uint8_t>(Dtype::u8, {std::int64_t(lay.tags.size())}, lay.tags));
  };
  emit_layout(r.layout, "", true, main_lay);
  std::vector<std::uint8_t> target_grid;
  if (std::ranges::any_of(r.layout.segments, [](const auto& s) { return s.kind == Kind::ref_audio && s.uses_target_grid; })) {
    for (const auto& s : r.layout.segments) target_grid.push_back(s.uses_target_grid);
    tensors.emplace_back("target_grid_audio", view<std::uint8_t>(Dtype::u8, {std::int64_t(target_grid.size())}, target_grid));
  }
  tensors.insert(tensors.end(), {
      {"text", view<__nv_bfloat16>(Dtype::bf16, {std::int64_t(r.layout.segments.front().end), model::text_dim}, r.text)},
      {"cond_video", view<float>(Dtype::f32, {rows_of(r.layout, Kind::cond, Kind::ref_img), model::video_in}, r.cond_video)},
      {"cond_audio", view<float>(Dtype::f32, {rows_of(r.layout, Kind::cond_audio, Kind::ref_audio), model::audio_in}, r.cond_audio)},
      {"visual_aug", scalar_view(Dtype::f32, r.visual_aug)},
      {"audio_aug", scalar_view(Dtype::f32, r.audio_aug)},
      {"video", view<float>(Dtype::f32, video, r.video)},
      {"video_t", scalar_view(Dtype::i32, r.video_t)},
      {"video_h", scalar_view(Dtype::i32, r.video_h)},
      {"video_w", scalar_view(Dtype::i32, r.video_w)},
      {"audio", view<float>(Dtype::f32, audio, r.audio)},
      {"audio_t", scalar_view(Dtype::i32, r.audio_t)},
      {"audio_scale", scalar_view(Dtype::f32, r.audio_scale)},
      {"noise_video", view<float>(Dtype::f32, video, r.noise_video)},
      {"noise_audio", view<float>(Dtype::f32, audio, r.noise_audio)},
      {"clean_video", view<float>(Dtype::f32, video, r.clean_video)},
      {"clean_audio", view<float>(Dtype::f32, audio, r.clean_audio)},
      {"mask_video", mask(r.mask_video, video)},
      {"mask_audio", mask(r.mask_audio, audio)},
      {"step_noise_video", view<float>(Dtype::f32, stacked(video), step_video)},
      {"step_noise_audio", view<float>(Dtype::f32, stacked(audio), step_audio)},
      {"sigmas", view<float>(Dtype::f32, {std::int64_t(r.sigmas.size())}, r.sigmas)},
      {"sampler", view<char>(Dtype::u8, {std::int64_t(sampler.size())}, sampler)},
      {"shift_video", scalar_view(Dtype::f32, r.shift_video)},
      {"shift_audio", scalar_view(Dtype::f32, r.shift_audio)},
  });
  if (r.prefix_noise_aug > 0.f)
    tensors.emplace_back("prefix_noise_aug", scalar_view(Dtype::f32, r.prefix_noise_aug));
  if (r.layout_no_kf.rows > 0) {
    tensors.emplace_back("keyframe_until", scalar_view(Dtype::f32, r.keyframe_until));
    tensors.emplace_back("cond_video_no_kf_rows", scalar_view(Dtype::i32, r.cond_video_no_kf_rows));
    tensors.emplace_back("cond_audio_no_kf_rows", scalar_view(Dtype::i32, r.cond_audio_no_kf_rows));
    emit_layout(r.layout_no_kf, "_no_kf", false, no_kf_lay);
  }
  if (r.layout_uncond_no_kf.rows > 0) emit_layout(r.layout_uncond_no_kf, "_uncond_no_kf", true, uncond_no_kf_lay);
  const std::array<float, k_guidance_fields> guidance = guidance_fields(r.guidance);
  tensors.emplace_back("guidance", view<float>(Dtype::f32, {std::int64_t(guidance.size())}, guidance));
  const std::int64_t slg_mask = std::int64_t(r.guidance.slg_block_mask);
  tensors.emplace_back("guidance_slg_mask", scalar_view(Dtype::i64, slg_mask));
  const float schedule[3] = {r.control.strength, r.control.start, r.control.end};
  if (!r.control_latent.empty()) {
    tensors.emplace_back("control_latent", view<float>(Dtype::f32, video, r.control_latent));
    tensors.emplace_back("control_schedule", view<float>(Dtype::f32, {3}, std::span<const float>(schedule)));
  }
  write_safetensors(file, tensors);
}

}

}
