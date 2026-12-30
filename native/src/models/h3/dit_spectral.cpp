#include "models/h3/dit_spectral.h"

#include "core/check.h"
#include "core/log.h"
#include "core/parse.h"
#include "models/common/sampler.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/common/spectral_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tela::model::coarse {

using spectral::Config;
using spectral::GrowthDecision;
using spectral::Mode;
using spectral::RingStats;
using spectral::Stage;
using spectral::align_timestep;
using spectral::choose_next_size;
using spectral::effective_ratio;
using spectral::kappa;
using spectral::parse_schedule;
using spectral::ring_capacity;
using spectral::size_for_side;
namespace kernels = spectral::kernels;

namespace {

constexpr float k_max_observed_sigma = 0.90f;
constexpr float k_auto_min_scale = 0.65f;

[[noreturn]] void reject(const std::string& what) { throw parse::ValidationError("spectral: " + what, "spectral"); }

bool is_target_grid_cond(const layout::Segment& s, int full_h, int full_w) noexcept {
  return s.kind == layout::Kind::cond && !s.is_sparse && s.h > 0 && s.w > 0 &&
         std::int64_t(s.h) * patch == full_h && std::int64_t(s.w) * patch == full_w;
}

std::pair<int, int> stage_segment_grid(const layout::Segment& s, int full_h, int full_w, int new_h_lat,
                                       int new_w_lat, double ref_scale) noexcept {
  if (s.kind == layout::Kind::video || is_target_grid_cond(s, full_h, full_w)) return {new_h_lat, new_w_lat};
  const int src_h_lat = s.h * patch, src_w_lat = s.w * patch;
  if (s.kind == layout::Kind::ref_img && !s.is_sparse && ref_scale < 1.0)
    return ref_stage_size(src_h_lat, src_w_lat, ref_scale);
  return {src_h_lat, src_w_lat};
}

bool stage_shrinks_cond(const layout::Layout& full, int new_h_lat, int new_w_lat, double ref_scale) noexcept {
  if (full.segments.empty() || full.segments.back().kind != layout::Kind::video) return false;
  const layout::Segment& video = full.segments.back();
  const int full_h = video.h * patch, full_w = video.w * patch;
  for (const layout::Segment& s : full.segments) {
    if (s.kind != layout::Kind::cond && s.kind != layout::Kind::ref_img) continue;
    const auto [out_h, out_w] = stage_segment_grid(s, full_h, full_w, new_h_lat, new_w_lat, ref_scale);
    if (out_h != s.h * patch || out_w != s.w * patch) return true;
  }
  return false;
}

std::pair<int, int> validate_stage_inputs(const layout::Layout& full, int new_h_lat, int new_w_lat, double ref_scale) {
  if (!std::isfinite(ref_scale) || ref_scale <= 0.0 || ref_scale > 1.0)
    throw std::runtime_error("spectral: ref_scale must be finite and in (0, 1]");
  const auto video = std::find_if(full.segments.begin(), full.segments.end(),
                                  [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  if (video == full.segments.end()) throw std::runtime_error("spectral: resize_layout needs a video segment");
  if (std::next(video) != full.segments.end())
    throw std::runtime_error("spectral: resize_layout expects video to be the trailing layout segment");
  for (const layout::Segment& s : full.segments) {
    if (s.end < s.begin) throw std::runtime_error("spectral: invalid segment span");
    const bool dense_grid = !s.is_sparse && (s.kind == layout::Kind::video || s.kind == layout::Kind::cond ||
                                             s.kind == layout::Kind::ref_img);
    if (dense_grid &&
        (s.t <= 0 || s.h <= 0 || s.w <= 0 || std::int64_t(s.end - s.begin) != std::int64_t(s.t) * s.h * s.w))
      throw std::runtime_error("spectral: dense segment row count disagrees with grid");
  }
  const int full_h = video->h * patch, full_w = video->w * patch;
  if (new_h_lat <= 0 || new_w_lat <= 0 || new_h_lat % patch != 0 || new_w_lat % patch != 0)
    throw std::runtime_error("spectral: a resized video latent of " + std::to_string(new_h_lat) + "x" +
                             std::to_string(new_w_lat) + " does not split into 2x2 patches");
  if (new_h_lat > full_h || new_w_lat > full_w)
    throw std::runtime_error("spectral: resized video latent " + std::to_string(new_h_lat) + "x" +
                             std::to_string(new_w_lat) + " exceeds full size " + std::to_string(full_h) + "x" +
                             std::to_string(full_w));
  return {full_h, full_w};
}

int compute_forced_full_step(const spectral::Config& config, Sampler sampler, std::span<const float> sigmas) noexcept {
  const int steps = int(sigmas.size()) - 1;
  if (steps <= 1) return 0;
  if (config.mode != Mode::online) return steps - 1;
  const spectral::TailConfig policy = spectral_tail_policy(sampler);
  int first_low_sigma = steps;
  for (int s = 0; s < steps; ++s) {
    if (double(sigmas[std::size_t(s)]) <= policy.min_full_sigma) {
      first_low_sigma = s;
      break;
    }
  }
  return std::clamp(std::min(steps - policy.min_full_steps, first_low_sigma), 0, steps - 1);
}

std::size_t cond_ref_row_count(const layout::Layout& lay) noexcept {
  std::size_t rows = 0;
  for (const layout::Segment& s : lay.segments)
    if (s.kind == layout::Kind::cond || s.kind == layout::Kind::ref_img) rows += std::size_t(s.end - s.begin);
  return rows;
}

std::pair<int, int> online_start(const RunPlan& plan) {
  const float scale = plan.config.min_scale > 0.f ? plan.config.min_scale : k_auto_min_scale;
  const int full_side = std::min(plan.full_h, plan.full_w);
  return size_for_side(int(std::lround(scale * full_side)), plan.full_h, plan.full_w);
}

std::pair<int, int> fixed_size_at(const RunPlan& plan, int step) {
  std::pair<int, int> size{plan.stages.front().h, plan.stages.front().w};
  for (const Stage& stage : plan.stages)
    if (stage.step <= step) size = {stage.h, stage.w};
  return size;
}

void shrink_planes_with_matrices(const float* src, float* dst, int slices, int in_h, int in_w, int out_h, int out_w,
                                 const float* ph, const float* pw, std::vector<float>& tmp) {
  const std::size_t in_plane = std::size_t(in_h) * in_w;
  const std::size_t out_plane = std::size_t(out_h) * out_w;
  tmp.resize(std::size_t(in_h) * out_w);
  for (int s = 0; s < slices; ++s) {
    const float* x = src + std::size_t(s) * in_plane;
    float* y = dst + std::size_t(s) * out_plane;
    for (int iy = 0; iy < in_h; ++iy) {
      const float* x_row = x + std::size_t(iy) * in_w;
      float* t_row = tmp.data() + std::size_t(iy) * out_w;
      for (int jx = 0; jx < out_w; ++jx) {
        const float* w_row = pw + std::size_t(jx) * in_w;
        float acc = 0.f;
        for (int ix = 0; ix < in_w; ++ix) acc += x_row[ix] * w_row[ix];
        t_row[jx] = acc;
      }
    }
    for (int jy = 0; jy < out_h; ++jy) {
      const float* h_row = ph + std::size_t(jy) * in_h;
      float* y_row = y + std::size_t(jy) * out_w;
      std::fill_n(y_row, out_w, 0.f);
      for (int iy = 0; iy < in_h; ++iy) {
        const float weight = h_row[iy];
        const float* t_row = tmp.data() + std::size_t(iy) * out_w;
        for (int jx = 0; jx < out_w; ++jx) y_row[jx] += weight * t_row[jx];
      }
    }
  }
}

void unpatchify_frame(const float* rows, int rows_h, int rows_w, float* planes) {
  const int h = rows_h * patch, w = rows_w * patch;
  const std::size_t plane_size = std::size_t(h) * w;
  for (int py = 0; py < rows_h; ++py) {
    for (int px = 0; px < rows_w; ++px) {
      const float* row = rows + (std::size_t(py) * rows_w + px) * video_in;
      for (int c = 0; c < latent_channels; ++c) {
        float* dst = planes + std::size_t(c) * plane_size;
        const std::size_t base = std::size_t(py * patch) * w + px * patch;
        dst[base] = row[c * 4 + 0];
        dst[base + 1] = row[c * 4 + 1];
        dst[base + w] = row[c * 4 + 2];
        dst[base + w + 1] = row[c * 4 + 3];
      }
    }
  }
}

void repatchify_frame(const float* planes, int rows_h, int rows_w, float* rows) {
  const int h = rows_h * patch, w = rows_w * patch;
  const std::size_t plane_size = std::size_t(h) * w;
  for (int py = 0; py < rows_h; ++py) {
    for (int px = 0; px < rows_w; ++px) {
      float* row = rows + (std::size_t(py) * rows_w + px) * video_in;
      for (int c = 0; c < latent_channels; ++c) {
        const float* src = planes + std::size_t(c) * plane_size;
        const std::size_t base = std::size_t(py * patch) * w + px * patch;
        row[c * 4 + 0] = src[base];
        row[c * 4 + 1] = src[base + 1];
        row[c * 4 + 2] = src[base + w];
        row[c * 4 + 3] = src[base + w + 1];
      }
    }
  }
}

void shrink_segment(const float* src, int t, int in_h_lat, int in_w_lat, int out_h_lat, int out_w_lat,
                    std::vector<float>& dst) {
  const int in_rows_h = in_h_lat / patch, in_rows_w = in_w_lat / patch;
  const int out_rows_h = out_h_lat / patch, out_rows_w = out_w_lat / patch;
  const std::size_t in_frame_floats = std::size_t(in_rows_h) * in_rows_w * video_in;
  const std::size_t out_frame_floats = std::size_t(out_rows_h) * out_rows_w * video_in;
  const std::vector<float> ph = dct_shrink_matrix(out_h_lat, in_h_lat);
  const std::vector<float> pw = dct_shrink_matrix(out_w_lat, in_w_lat);
  std::vector<float> in_planes(std::size_t(latent_channels) * in_h_lat * in_w_lat);
  std::vector<float> out_planes(std::size_t(latent_channels) * out_h_lat * out_w_lat);
  std::vector<float> tmp;
  const std::size_t base = dst.size();
  dst.resize(base + std::size_t(t) * out_frame_floats);
  for (int f = 0; f < t; ++f) {
    unpatchify_frame(src + std::size_t(f) * in_frame_floats, in_rows_h, in_rows_w, in_planes.data());
    shrink_planes_with_matrices(in_planes.data(), out_planes.data(), latent_channels, in_h_lat, in_w_lat, out_h_lat,
                                out_w_lat, ph.data(), pw.data(), tmp);
    repatchify_frame(out_planes.data(), out_rows_h, out_rows_w, dst.data() + base + std::size_t(f) * out_frame_floats);
  }
}

}

void check_shape(const spectral::Config& config, int video_t, int video_h, int video_w, int steps) {
  spectral::validate_config(config);
  const int max_dim = kernels::k_max_spectral_dim;
  if (video_t <= 0 || video_h < patch || video_w < patch || video_h % patch || video_w % patch || video_h > max_dim || video_w > max_dim)
    reject("the video latent " + std::to_string(video_h) + "x" + std::to_string(video_w) + " must be even and at most " +
           std::to_string(max_dim));
  if (ring_capacity(video_h, video_w) > kernels::k_max_spectral_rings) reject("the video latent has too many frequency rings");
  if (config.mode == Mode::fixed) parse_schedule(config.schedule_spec, video_h, video_w, steps);
}

void check_request(const Request& request) {
  if (!request.spectral.active()) return;
  if (!request.mask_video.empty()) reject("is incompatible with a video mask (inpainting)");
  if (request.diff_diffusion) reject("is incompatible with diff-diffusion");
  if (!request.extra_layouts.empty()) reject("is incompatible with windowed mode");
  if (request.layout_no_kf.rows > 0 || request.layout_uncond_no_kf.rows > 0 || request.keyframe_until > 0.f ||
      request.cond_video_no_kf_rows > 0 || request.cond_audio_no_kf_rows > 0)
    reject("is incompatible with keyframe-until");
  if (!request.control_latent.empty()) reject("is incompatible with --controlnet");
  spectral::validate_sigmas(request.sigmas);
  if (request.stop_after_step > 0) reject("is incompatible with an early stop (--stop-after-step)");
  if (!request.guidance.is_default()) reject("is incompatible with --guidance / --slg");
  if (!supports_spectral_trace(request.sampler))
    reject("needs a supported single-stage sampler (lcm, euler, piflow, res_multistep or dpmpp_2m)");
  check_shape(request.spectral, request.video_t, request.video_h, request.video_w, int(request.sigmas.size()) - 1);
  const std::size_t expected_cond_floats = cond_ref_row_count(request.layout) * video_in;
  if (request.cond_video.size() != expected_cond_floats)
    reject("cond_video size does not match layout cond/ref_img rows");
  if (request.has_cfg()) {
    const auto cond_ref_sig = [](const layout::Layout& lay) {
      std::vector<std::tuple<layout::Kind, int, int, int, bool, int>> out;
      for (const layout::Segment& s : lay.segments)
        if (s.kind == layout::Kind::cond || s.kind == layout::Kind::ref_img)
          out.emplace_back(s.kind, s.t, s.h, s.w, s.is_sparse, s.end - s.begin);
      return out;
    };
    const auto video_sig = [](const layout::Layout& lay) {
      std::vector<std::tuple<int, int, int>> out;
      for (const layout::Segment& s : lay.segments)
        if (s.kind == layout::Kind::video) out.emplace_back(s.t, s.h, s.w);
      return out;
    };
    if (cond_ref_sig(request.layout) != cond_ref_sig(request.layout_uncond))
      reject("layout_uncond cond/ref_img segments do not match layout");
    if (video_sig(request.layout) != video_sig(request.layout_uncond))
      reject("layout_uncond video grid does not match layout");
  }
}

RunPlan make_run_plan(const Request& request) {
  check_request(request);
  RunPlan plan;
  plan.config = request.spectral;
  plan.sigmas = request.sigmas;
  plan.full_h = request.video_h, plan.full_w = request.video_w;
  plan.steps = int(request.sigmas.size()) - 1;
  plan.channels = latent_channels, plan.frames = request.video_t;
  plan.forced_full_step = compute_forced_full_step(plan.config, request.sampler, plan.sigmas);
  if (plan.config.mode == Mode::fixed) plan.stages = parse_schedule(plan.config.schedule_spec, plan.full_h, plan.full_w, plan.steps);
  return plan;
}

std::pair<int, int> initial_size(const RunPlan& plan) {
  if (plan.steps <= 1) return {plan.full_h, plan.full_w};
  if (plan.config.mode == Mode::online) {
    if (plan.forced_full_step <= 0) return {plan.full_h, plan.full_w};
    return online_start(plan);
  }
  return fixed_size_at(plan, 0);
}

std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const RingStats* stats) {
  if (step < 0 || plan.steps <= 0 || std::size_t(plan.steps) + 1 != plan.sigmas.size())
    throw std::runtime_error("spectral: invalid RunPlan or step index in next_size");
  const int next = step + 1;
  const std::pair<int, int> full{plan.full_h, plan.full_w};
  if (next >= plan.forced_full_step || next >= plan.steps - 1) return full;
  if (plan.config.mode == Mode::fixed) {
    const auto [h, w] = fixed_size_at(plan, next);
    return {std::max(h, cur_h), std::max(w, cur_w)};
  }
  const GrowthDecision d = choose_next_size(stats, double(t_cur), double(plan.sigmas[std::size_t(next) + 1]),
                                            double(plan.config.delta), cur_h, cur_w, plan.full_h, plan.full_w,
                                            plan.channels, plan.frames);
  return {d.next_h, d.next_w};
}

Footprint footprint(const Request& request) {
  if (!request.spectral.active()) return {};
  check_request(request);
  return {latent_channels * request.video_t, request.video_h, request.video_w};
}

plan::Settings stage_attention(const Request& request, const plan::Settings& planned) {
  plan::Settings out = planned;
  if (!request.spectral.active() || out.variant != plan::Variant::spark) return out;
  const bool is_dense_only = plan::scratch_bytes(out, request.layout.plan, heads) == 0 ||
                             (request.has_cfg() && plan::scratch_bytes(out, request.layout_uncond.plan, heads) == 0);
  if (is_dense_only) out.variant = plan::Variant::dense;
  return out;
}

bool should_shrink_refs(const layout::Layout& full) noexcept {
  int dense_ref_rows = 0;
  for (const layout::Segment& s : full.segments) {
    if (s.kind == layout::Kind::ref_img && !s.is_sparse) dense_ref_rows += s.end - s.begin;
  }
  return dense_ref_rows > 0 && std::int64_t(dense_ref_rows) * 10 >= std::int64_t(full.rows);
}

double ref_scale_for_stage(int cur_h, int cur_w, int full_h, int full_w) noexcept {
  if (cur_h >= full_h && cur_w >= full_w) return 1.0;
  const int cur_short = std::min(cur_h, cur_w), full_short = std::min(full_h, full_w);
  if (cur_short < full_short) return double(cur_short) / double(full_short);
  return 1.0 / effective_ratio(cur_h, cur_w, full_h, full_w);
}

std::pair<int, int> ref_stage_size(int full_h, int full_w, double scale) noexcept {
  if (scale >= 1.0) return {full_h, full_w};
  return size_for_side(int(std::lround(scale * std::min(full_h, full_w))), full_h, full_w, patch);
}

std::vector<float> dct_shrink_matrix(int out_dim, int in_dim) {
  if (out_dim <= 0 || in_dim <= 0 || out_dim > in_dim)
    throw std::runtime_error("spectral: invalid DCT shrink dimensions " + std::to_string(out_dim) + " from " +
                             std::to_string(in_dim));
  std::vector<float> p(std::size_t(out_dim) * in_dim, 0.f);
  if (out_dim == in_dim) {
    for (int i = 0; i < in_dim; ++i) p[std::size_t(i) * in_dim + i] = 1.f;
    return p;
  }
  std::vector<double> cm(std::size_t(out_dim) * out_dim);
  std::vector<double> cn(std::size_t(out_dim) * in_dim);
  for (int k = 0; k < out_dim; ++k) {
    const double alpha_m = std::sqrt((k == 0 ? 1.0 : 2.0) / double(out_dim));
    const double alpha_n = std::sqrt((k == 0 ? 1.0 : 2.0) / double(in_dim));
    for (int j = 0; j < out_dim; ++j)
      cm[std::size_t(k) * out_dim + j] = alpha_m * std::cos(std::numbers::pi * (double(j) + 0.5) * k / double(out_dim));
    for (int i = 0; i < in_dim; ++i)
      cn[std::size_t(k) * in_dim + i] = alpha_n * std::cos(std::numbers::pi * (double(i) + 0.5) * k / double(in_dim));
  }
  const double scale = std::sqrt(double(out_dim) / double(in_dim));
  for (int j = 0; j < out_dim; ++j) {
    for (int i = 0; i < in_dim; ++i) {
      double sum = 0.0;
      for (int k = 0; k < out_dim; ++k) sum += cm[std::size_t(k) * out_dim + j] * cn[std::size_t(k) * in_dim + i];
      p[std::size_t(j) * in_dim + i] = float(scale * sum);
    }
  }
  return p;
}

void shrink_planes_dct(const float* src, float* dst, int slices, int in_h, int in_w, int out_h, int out_w) {
  if (!src || !dst || slices <= 0 || out_h <= 0 || out_w <= 0 || out_h > in_h || out_w > in_w)
    throw std::runtime_error("spectral: invalid plane arguments for DCT shrink");
  const std::vector<float> ph = dct_shrink_matrix(out_h, in_h);
  const std::vector<float> pw = dct_shrink_matrix(out_w, in_w);
  std::vector<float> tmp;
  shrink_planes_with_matrices(src, dst, slices, in_h, in_w, out_h, out_w, ph.data(), pw.data(), tmp);
}

layout::Layout resize_layout(const layout::Layout& full, int new_h_lat, int new_w_lat, double ref_scale) {
  const auto [full_h, full_w] = validate_stage_inputs(full, new_h_lat, new_w_lat, ref_scale);
  const auto position_of = [&](int row) { return full.positions.begin() + std::size_t(full.engine_row[row]) * 3; };
  std::vector<layout::Segment> segments;
  segments.reserve(full.segments.size());
  std::vector<double> positions;
  positions.reserve(full.positions.size());
  int cursor = 0;

  auto append_grid = [&](const layout::Segment& s, int out_h_lat, int out_w_lat) {
    const int rows_h = out_h_lat / patch, rows_w = out_w_lat / patch;
    const int src_h_lat = s.h * patch, src_w_lat = s.w * patch;
    const int frame_rows = s.h * s.w;
    const std::vector<double> row_at = layout::aligned_spatial_axis(src_h_lat, src_h_lat, src_w_lat, out_h_lat);
    const std::vector<double> col_at = layout::aligned_spatial_axis(src_w_lat, src_h_lat, src_w_lat, out_w_lat);
    for (int k = 0; k < s.t; ++k) {
      const double t_coord = *position_of(s.begin + k * frame_rows);
      for (int i = 0; i < rows_h; ++i)
        for (int j = 0; j < rows_w; ++j) positions.insert(positions.end(), {t_coord, row_at[i], col_at[j]});
    }
    const int n = s.t * rows_h * rows_w;
    segments.push_back({cursor, cursor + n, s.kind, s.t, rows_h, rows_w, false});
    cursor += n;
  };

  for (const layout::Segment& s : full.segments) {
    const bool resizable = !s.is_sparse && (s.kind == layout::Kind::video || s.kind == layout::Kind::cond ||
                                            s.kind == layout::Kind::ref_img);
    if (resizable) {
      const int src_h_lat = s.h * patch, src_w_lat = s.w * patch;
      const auto [out_h_lat, out_w_lat] = stage_segment_grid(s, full_h, full_w, new_h_lat, new_w_lat, ref_scale);
      if (out_h_lat != src_h_lat || out_w_lat != src_w_lat) {
        append_grid(s, out_h_lat, out_w_lat);
        continue;
      }
    }
    const int n = s.end - s.begin;
    for (int row = s.begin; row < s.end; ++row) positions.insert(positions.end(), position_of(row), position_of(row) + 3);
    segments.push_back({cursor, cursor + n, s.kind, s.t, s.h, s.w, s.is_sparse});
    cursor += n;
  }
  return layout::regroup(segments, positions, full.tags);
}

std::vector<float> shrink_cond_video(const layout::Layout& full, std::span<const float> cond_video, int new_h_lat,
                                     int new_w_lat, double ref_scale) {
  const auto [full_h, full_w] = validate_stage_inputs(full, new_h_lat, new_w_lat, ref_scale);
  const std::size_t expected_rows = cond_ref_row_count(full);
  if (cond_video.size() != expected_rows * video_in)
    throw std::runtime_error("spectral: cond_video row count mismatch (" + std::to_string(cond_video.size()) +
                             " floats, expected " + std::to_string(expected_rows * video_in) + ")");
  if (!stage_shrinks_cond(full, new_h_lat, new_w_lat, ref_scale))
    return std::vector<float>(cond_video.begin(), cond_video.end());

  std::vector<float> out;
  out.reserve(cond_video.size());
  std::size_t src_row = 0;
  for (const layout::Segment& s : full.segments) {
    if (s.kind != layout::Kind::cond && s.kind != layout::Kind::ref_img) continue;
    const std::size_t n = std::size_t(s.end - s.begin);
    const float* seg_src = cond_video.data() + src_row * video_in;
    src_row += n;
    if (!s.is_sparse) {
      const int src_h_lat = s.h * patch, src_w_lat = s.w * patch;
      const auto [dst_h_lat, dst_w_lat] = stage_segment_grid(s, full_h, full_w, new_h_lat, new_w_lat, ref_scale);
      if (dst_h_lat != src_h_lat || dst_w_lat != src_w_lat) {
        shrink_segment(seg_src, s.t, src_h_lat, src_w_lat, dst_h_lat, dst_w_lat, out);
        continue;
      }
    }
    out.insert(out.end(), seg_src, seg_src + n * video_in);
  }
  return out;
}

Trace::Trace(Model& model, const Request& request, const plan::Settings& attention, std::span<const Branch> branches,
             cudaStream_t stream)
    : model_(&model), request_(&request), attention_(attention) {
  if (!request.spectral.active()) return;
  Run run;
  run.schedule = make_run_plan(request);
  run.slices = run.schedule.channels * run.schedule.frames;
  run.video_sigma = request.sigmas.front();
  run.video_sigmas = request.sigmas;
  run.shrink_refs = request.spectral.shrink_refs && should_shrink_refs(request.layout);
  std::tie(run.h, run.w) = initial_size(run.schedule);
  if (run.h == run.schedule.full_h && run.w == run.schedule.full_w) {
    if (run.schedule.config.mode == Mode::online && run.schedule.forced_full_step <= 0)
      log("spectral", std::format("bypassing coarse tracing (steps={}, forced_full_step={})", run.schedule.steps,
                                  run.schedule.forced_full_step));
    return;
  }

  const Buffers& b = model.buffers;
  kernels::init_coarse(b.latents.noise, b.spectral_eps, b.x, b.spectral_scratch, run.slices, run.schedule.full_h,
                       run.schedule.full_w, run.h, run.w, stream);
  for (const Branch& branch : branches) lanes_.push_back({branch, {}, {}});
  run_ = std::move(run);
  bind_size(stream);
}

void Trace::bind_size(cudaStream_t stream) {
  const bool at_full = run_->h == run_->schedule.full_h && run_->w == run_->schedule.full_w;
  const double ref_scale =
      (run_->shrink_refs && !at_full)
          ? ref_scale_for_stage(run_->h, run_->w, run_->schedule.full_h, run_->schedule.full_w)
          : 1.0;

  std::vector<layout::Layout> next_layouts;
  next_layouts.reserve(lanes_.size());
  for (const Lane& lane : lanes_)
    next_layouts.push_back(resize_layout(*lane.branch.full, run_->h, run_->w, ref_scale));

  const bool need_shrink = !at_full && stage_shrinks_cond(request_->layout, run_->h, run_->w, ref_scale);
  std::vector<float> shrunk;
  if (need_shrink)
    shrunk = shrink_cond_video(request_->layout, request_->cond_video, run_->h, run_->w, ref_scale);

  const std::size_t full_cond_rows = request_->cond_video.size() / video_in;
  const std::size_t expected_rows = need_shrink ? shrunk.size() / video_in : full_cond_rows;
  if (expected_rows > full_cond_rows)
    throw std::runtime_error("spectral: resized cond_video rows exceed full cond_video buffer");
  for (const layout::Layout& lay : next_layouts)
    if (cond_ref_row_count(lay) != expected_rows)
      throw std::runtime_error("spectral: resized lane cond/ref_img row count disagrees with staged cond_video");

  for (std::size_t i = 0; i < lanes_.size(); ++i)
    detail::rebind_layout(*model_, attention_, next_layouts[i], lanes_[i].branch.rope, *lanes_[i].branch.resources,
                          lanes_[i].branch.plan_state, stream);
  if (need_shrink) {
    detail::upload(model_->buffers.cond_video, shrunk, stream);
    log("spectral", std::format("stage {}x{} ref_scale={:.3f} cond_rows={}->{}", run_->h, run_->w, ref_scale,
                                full_cond_rows, expected_rows));
  } else if (run_->cond_shrunk) {
    detail::upload(model_->buffers.cond_video, request_->cond_video, stream);
  }
  for (std::size_t i = 0; i < lanes_.size(); ++i) lanes_[i].layout = std::move(next_layouts[i]);
  run_->cond_shrunk = need_shrink;
  model_->buffers.qkv_stats_valid.fill(false);
  if (model_->graph_cache) model_->graph_cache->clear();
}

void Trace::upload_modulation(const Lane& lane, int step, bool is_main, cudaStream_t stream) const {
  using detail::upload;
  const Buffers& b = model_->buffers;
  const Branch& slot = lane.branch;
  const Modulation mod = assign_modulation(
      *slot.request, lane.view, diff_threshold_for_step(slot.request->sigmas, step, slot.request->diff_diffusion));
  if (int(mod.ranges.size()) > slot.range_count || int(mod.timesteps.size()) > b.timesteps)
    throw std::runtime_error("spectral: a resized layout needs more modulation slots than were planned");
  std::vector<norm::Range> ranges(std::size_t(slot.range_count));
  std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin());
  upload(slot.ranges + std::size_t(step) * slot.range_count, ranges, stream);
  if (slot.row_mod) {
    std::vector<std::int32_t> row_mod(std::size_t(slot.row_mod_stride), 0);
    std::copy(mod.row_mod.begin(), mod.row_mod.begin() + std::min(mod.row_mod.size(), row_mod.size()), row_mod.begin());
    upload(slot.row_mod + std::size_t(step) * slot.row_mod_stride, row_mod, stream);
  }
  if (!is_main) return;
  std::vector<float> t(std::size_t(b.timesteps), 0.f);
  std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin());
  float* t_dev = b.curve_t + std::size_t(step) * b.timesteps;
  upload(t_dev, t, stream);
  const int adaln_rank = model_->weights.curve_dim;
  embed::sample_curve(model_->weights.curve_table, t_dev, b.timesteps,
                      b.curve + std::size_t(step) * b.timesteps * adaln_rank, stream, adaln_rank);
  if (b.video_head_t) {
    std::vector<std::int32_t> head_t(std::size_t(b.video_head_stride), mod.video_t);
    if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), head_t.begin());
    upload(b.video_head_t + std::size_t(step) * b.video_head_stride, head_t, stream);
  }
  if (b.audio_head_t) {
    std::vector<std::int32_t> head_t(std::size_t(b.audio_head_stride), mod.audio_t);
    if (!mod.audio_head_t.empty()) std::copy(mod.audio_head_t.begin(), mod.audio_head_t.end(), head_t.begin());
    upload(b.audio_head_t + std::size_t(step) * b.audio_head_stride, head_t, stream);
  }
}

void Trace::refresh(int step, cudaStream_t stream) {
  if (!run_) return;
  const float next = request_->sigmas[std::size_t(step) + 1];
  for (std::size_t i = 0; i < lanes_.size(); ++i) {
    Lane& lane = lanes_[i];
    lane.view = {&lane.layout, run_->h, run_->w, {run_->video_sigma, request_->sigmas[std::size_t(step)], next, next}};
    upload_modulation(lane, step, i == 0, stream);
  }
}

void Trace::combine_cfg(const float* uncond, float cfg_scale, cudaStream_t stream) const {
  const Latents& latents = model_->buffers.latents;
  float* cond = model_->buffers.denoised;
  if (!run_) {
    steps::cfg_combine(cond, uncond, cfg_scale, latents.floats, stream);
    return;
  }
  steps::cfg_combine(cond, uncond, cfg_scale, floats_at(run_->h, run_->w), stream);
  steps::cfg_combine(cond + latents.video_floats, uncond + latents.video_floats, cfg_scale,
                     latents.floats - latents.video_floats, stream);
}

RingStats Trace::observe_rings(cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const int rings = std::min(b.ring_capacity, kernels::k_max_spectral_rings);
  kernels::ring_stats(b.x, b.denoised, b.ring_cross, b.ring_power, b.ring_counts, rings, b.spectral_scratch,
                      run_->slices, run_->h, run_->w, stream);
  std::vector<double> cross(std::size_t(rings), 0.0);
  std::vector<double> power(std::size_t(rings), 0.0);
  std::vector<int> counts(std::size_t(rings), 0);
  CUDA_CHECK(cudaMemcpyAsync(cross.data(), b.ring_cross, cross.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(power.data(), b.ring_power, power.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(counts.data(), b.ring_counts, counts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (std::size_t ring = 0; ring < counts.size(); ++ring) {
    const double samples = double(counts[ring]) * run_->slices;
    cross[ring] = samples > 0.0 ? cross[ring] / samples : 0.0;
    power[ring] = samples > 0.0 ? power[ring] / samples : 0.0;
  }
  return {std::move(cross), std::move(power), std::move(counts)};
}

void Trace::step_video(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const Request& request = *request_;
  const Run& run = *run_;
  std::vector<float> sub(run.video_sigmas.begin() + run.hist_reset, run.video_sigmas.end());
  const int rel = step - run.hist_reset;
  sub[std::size_t(rel)] = run.video_sigma;
  const StepCoeffs video_c = step_coeffs(request.sampler, sub, rel, request.shift_video);
  const float* video_eps = nullptr;
  if (video_c.c_eps != 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    video_eps = fit_noise(step_noise, run.h, run.w, b.x_in, stream);
  }
  steps::linear(b.x, b.denoised, hist.d1(rel), hist.d2(rel), video_eps, floats_at(run.h, run.w), video_c, stream);
}

void Trace::step_audio(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const Request& request = *request_;
  const std::size_t audio_floats = b.latents.floats - b.latents.video_floats;
  if (audio_floats == 0) return;
  const auto at_audio = [&](const float* p) { return p ? p + b.latents.video_floats : nullptr; };
  const StepCoeffs audio_c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* audio_eps = audio_c.c_eps != 0.f ? at_audio(step_noise) : nullptr;
  steps::linear(b.x + b.latents.video_floats, b.denoised + b.latents.video_floats, at_audio(hist.d1(step)),
                at_audio(hist.d2(step)), audio_eps, audio_floats, audio_c, stream);
}

const float* Trace::fit_noise(const float* full_noise, int h, int w, float* coarse_out, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const RunPlan& schedule = run_->schedule;
  if (h == schedule.full_h && w == schedule.full_w) return full_noise;
  kernels::init_coarse(full_noise, nullptr, coarse_out, b.spectral_scratch, run_->slices, schedule.full_h,
                       schedule.full_w, h, w, stream);
  return coarse_out;
}

void Trace::grow(int step, std::pair<int, int> next, cudaStream_t stream) {
  const Buffers& b = model_->buffers;
  Run& run = *run_;
  const float t_next = request_->sigmas[std::size_t(step) + 1];
  const double ratio = effective_ratio(run.h, run.w, next.first, next.second);
  const float scale = float(kappa(t_next, ratio));
  const float t_aligned = float(align_timestep(t_next, ratio));
  kernels::expand_and_align(b.x, b.spectral_eps, b.x_in, b.spectral_scratch, run.slices, run.schedule.full_h,
                            run.schedule.full_w, run.h, run.w, next.first, next.second, t_next, scale, stream);
  CUDA_CHECK(cudaMemcpyAsync(b.x, b.x_in, floats_at(next.first, next.second) * sizeof(float), cudaMemcpyDeviceToDevice,
                             stream));
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} tv={:.4f}->{:.4f} ta={:.4f}", step, run.h, run.w, next.first,
                              next.second, ratio, run.video_sigma, t_aligned, t_next));
  run.h = next.first, run.w = next.second;
  run.video_sigma = t_aligned;
  run.video_sigmas[std::size_t(step) + 1] = t_aligned;
  run.hist_reset = step + 1;
}

void Trace::grow_lcm(int step, std::pair<int, int> next, const float* step_noise, cudaStream_t stream) {
  const Buffers& b = model_->buffers;
  Run& run = *run_;
  const float t_next = request_->sigmas[std::size_t(step) + 1];
  const double ratio = effective_ratio(run.h, run.w, next.first, next.second);
  kernels::expand_and_align(b.denoised, b.spectral_eps, b.x, b.spectral_scratch, run.slices, run.schedule.full_h,
                            run.schedule.full_w, run.h, run.w, next.first, next.second, 0.f, float(ratio), stream);
  if (t_next > 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    const float* eps = fit_noise(step_noise, next.first, next.second, b.x_in, stream);
    steps::linear(b.x, nullptr, nullptr, nullptr, eps, floats_at(next.first, next.second),
                  {1.f - t_next, 0.f, 0.f, 0.f, t_next}, stream);
  }
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} lcm tv={:.4f}->{:.4f} ta={:.4f}", step, run.h, run.w, next.first,
                              next.second, ratio, run.video_sigma, t_next, t_next));
  run.h = next.first, run.w = next.second;
  run.video_sigma = t_next;
  run.video_sigmas[std::size_t(step) + 1] = t_next;
  run.hist_reset = step + 1;
}

void Trace::advance(int step, detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) {
  Run& run = *run_;
  const int steps = int(request_->sigmas.size()) - 1;
  std::pair<int, int> next{run.h, run.w};
  const bool at_full = run.h == run.schedule.full_h && run.w == run.schedule.full_w;
  if (!at_full && step + 1 < steps) {
    const bool online = run.schedule.config.mode == Mode::online && step + 1 < run.schedule.forced_full_step;
    const bool observed = online && is_posterior_mean_sampler(request_->sampler) && run.video_sigma <= k_max_observed_sigma;
    const RingStats stats = observed ? observe_rings(stream) : RingStats{};
    next = next_size(run.schedule, step, run.video_sigma, run.h, run.w, observed ? &stats : nullptr);
  }
  const bool grows = next.first != run.h || next.second != run.w;
  step_audio(step, hist, step_noise, stream);
  if (grows && request_->sampler == model::Sampler::lcm) {
    grow_lcm(step, next, step_noise, stream);
    bind_size(stream);
    return;
  }
  step_video(step, hist, step_noise, stream);
  if (step + 1 < steps && history_count(request_->sampler) > 0)
    hist.push(model_->buffers.denoised, model_->buffers.latents.floats, stream);
  if (grows) {
    grow(step, next, stream);
    bind_size(stream);
  } else if (step + 1 < steps) {
    run.video_sigma = request_->sigmas[std::size_t(step) + 1];
  }
}

}
