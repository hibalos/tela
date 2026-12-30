#include "engine/inpaint.h"

#include "core/parse.h"
#include "engine/media.h"
#include "models/common/fit.h"
#include "models/common/sampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>

namespace tela::engine::inpaint {
namespace {

constexpr int k_border_ramp_px = 8;
constexpr int k_inward_feather_px = 4;
constexpr float k_bbox_thresh = 0.02f;
constexpr double k_facefix_min_mp = 0.26;

int round_to(double value, int multiple) {
  return int(std::nearbyint(value / double(multiple))) * multiple;
}

std::pair<int, int> fit_mp_multiple(int w, int h, double mp, int multiple) {
  const double scale = std::sqrt(mp * 1024.0 * 1024.0 / (double(w) * double(h)));
  return {std::max(multiple, round_to(double(w) * scale, multiple)),
          std::max(multiple, round_to(double(h) * scale, multiple))};
}

void resize_plane_bilinear(const float* src, int sh, int sw, float* dst, int dh, int dw) {
  if (sh == dh && sw == dw) {
    std::memcpy(dst, src, std::size_t(dh) * dw * sizeof(float));
    return;
  }
  const float sy = float(sh) / float(dh), sx = float(sw) / float(dw);
  for (int y = 0; y < dh; ++y) {
    const float fy = std::clamp((float(y) + 0.5f) * sy - 0.5f, 0.f, float(sh - 1));
    const int y0 = int(std::floor(fy)), y1 = std::min(sh - 1, y0 + 1);
    const float wy = fy - float(y0);
    for (int x = 0; x < dw; ++x) {
      const float fx = std::clamp((float(x) + 0.5f) * sx - 0.5f, 0.f, float(sw - 1));
      const int x0 = int(std::floor(fx)), x1 = std::min(sw - 1, x0 + 1);
      const float wx = fx - float(x0);
      const float v00 = src[std::size_t(y0) * sw + x0], v01 = src[std::size_t(y0) * sw + x1];
      const float v10 = src[std::size_t(y1) * sw + x0], v11 = src[std::size_t(y1) * sw + x1];
      const float top = v00 + wx * (v01 - v00), bot = v10 + wx * (v11 - v10);
      dst[std::size_t(y) * dw + x] = top + wy * (bot - top);
    }
  }
}

void dilate_1d(const float* in, int n, int radius, float* out) {
  std::deque<int> dq;
  int r_idx = 0;
  for (int i = 0; i < n; ++i) {
    const int hi = std::min(n - 1, i + radius);
    while (r_idx <= hi) {
      while (!dq.empty() && in[dq.back()] <= in[r_idx]) dq.pop_back();
      dq.push_back(r_idx++);
    }
    const int lo = i - radius;
    while (!dq.empty() && dq.front() < lo) dq.pop_front();
    out[i] = in[dq.front()];
  }
}

void dilate_plane(float* plane, int h, int w, int radius) {
  if (radius <= 0) return;
  std::vector<float> tmp(std::size_t(h) * w);
  for (int y = 0; y < h; ++y) dilate_1d(plane + std::size_t(y) * w, w, radius, tmp.data() + std::size_t(y) * w);
  std::vector<float> col_in(static_cast<std::size_t>(h)), col_out(static_cast<std::size_t>(h));
  for (int x = 0; x < w; ++x) {
    for (int y = 0; y < h; ++y) col_in[y] = tmp[std::size_t(y) * w + x];
    dilate_1d(col_in.data(), h, radius, col_out.data());
    for (int y = 0; y < h; ++y) plane[std::size_t(y) * w + x] = col_out[y];
  }
}

std::vector<float> gaussian_kernel(int radius) {
  const double sigma = std::max(0.5, 0.5 * double(radius));
  std::vector<float> k(std::size_t(2 * radius + 1));
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    const double w = std::exp(-0.5 * double(i * i) / (sigma * sigma));
    k[std::size_t(i + radius)] = float(w);
    sum += w;
  }
  for (float& v : k) v = float(double(v) / sum);
  return k;
}

void blur_plane(float* plane, int h, int w, int radius) {
  if (radius <= 0) return;
  const std::vector<float> k = gaussian_kernel(radius);
  std::vector<float> tmp(std::size_t(h) * w, 0.f);
  for (int y = 0; y < h; ++y) {
    const float* src = plane + std::size_t(y) * w;
    float* dst = tmp.data() + std::size_t(y) * w;
    for (int x = 0; x < w; ++x) {
      float acc = 0.f;
      for (int d = -radius; d <= radius; ++d)
        acc += k[std::size_t(d + radius)] * src[std::clamp(x + d, 0, w - 1)];
      dst[x] = acc;
    }
  }
  for (int y = 0; y < h; ++y) {
    float* dst = plane + std::size_t(y) * w;
    for (int x = 0; x < w; ++x) {
      float acc = 0.f;
      for (int d = -radius; d <= radius; ++d)
        acc += k[std::size_t(d + radius)] * tmp[std::size_t(std::clamp(y + d, 0, h - 1)) * w + x];
      dst[x] = acc < 1e-4f ? 0.f : (acc > 1.f - 1e-4f ? 1.f : acc);
    }
  }
}

std::vector<float> composite_alpha_plane(const float* mask, int h, int w, int feather_px) {
  const std::size_t n = std::size_t(h) * w;
  std::vector<float> alpha(mask, mask + n);
  if (feather_px > 0) return alpha;
  std::vector<float> blurred = alpha;
  blur_plane(blurred.data(), h, w, k_inward_feather_px);
  for (std::size_t i = 0; i < n; ++i) {
    if (alpha[i] <= 1e-4f) alpha[i] = 0.f;
    else alpha[i] = std::clamp((blurred[i] - 0.5f) * 2.f, 0.f, 1.f);
  }
  return alpha;
}

std::uint8_t blend_u8(std::uint8_t orig, std::uint8_t gen, float alpha) {
  const float v = alpha * float(gen) + (1.f - alpha) * float(orig);
  return static_cast<std::uint8_t>(std::clamp(int(std::lround(v)), 0, 255));
}

float border_ramp(int x, int y, const CropPlan& plan) {
  float r = 1.f;
  if (plan.x > 0) r = std::min(r, float(x + 1) / float(k_border_ramp_px));
  if (plan.x + plan.w < plan.full_w) r = std::min(r, float(plan.w - x) / float(k_border_ramp_px));
  if (plan.y > 0) r = std::min(r, float(y + 1) / float(k_border_ramp_px));
  if (plan.y + plan.h < plan.full_h) r = std::min(r, float(plan.h - y) / float(k_border_ramp_px));
  return std::clamp(r, 0.f, 1.f);
}

}

bool is_image_path(const std::filesystem::path& path) {
  const std::string ext = parse::ascii_lower(path.extension().string());
  constexpr std::array<std::string_view, 5> k_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"};
  return std::find(k_exts.begin(), k_exts.end(), ext) != k_exts.end();
}

MaskSpec parse_mask_spec(std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(value);
  if (low.empty() || low == "off" || low == "none") return {};
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::string_view tail = value.substr(base_start);

  std::vector<std::string_view> parts;
  for (std::size_t from = 0;;) {
    const std::size_t at = tail.find(':', from);
    parts.push_back(tail.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) break;
    from = at + 1;
  }
  if (parts[0].empty()) parse::fail(key, value, "wanted path[:invert|:grow=<px>|:feather=<px>]");
  MaskSpec spec;
  spec.path = parse::path_from_utf8(value.substr(0, base_start + parts[0].size()));
  for (std::size_t i = 1; i < parts.size(); ++i) {
    const std::string_view mod = parts[i];
    if (mod.empty()) continue;
    const std::string mlow = parse::ascii_lower(mod);
    if (mlow == "invert" || mlow == "inv") {
      spec.invert = true;
    } else if (mlow.starts_with("grow=")) {
      const int px = parse::number<int>(key, value, mod.substr(5));
      if (px < 0) parse::fail(key, value, "grow must be 0 or more");
      spec.grow_px = px;
    } else if (mlow.starts_with("feather=")) {
      const int px = parse::number<int>(key, value, mod.substr(8));
      if (px < 0) parse::fail(key, value, "feather must be 0 or more");
      spec.feather_px = px;
    } else {
      parse::fail(key, value, "unknown mask modifier '" + std::string(mod) + "' (wanted invert, grow=<px>, feather=<px>)");
    }
  }
  return spec;
}

DiffDiffusion parse_diff_diffusion(std::string_view key, std::string_view value) {
  static constexpr std::pair<std::string_view, DiffDiffusion> k_diff[] = {
      {"auto", DiffDiffusion::auto_}, {"on", DiffDiffusion::on},   {"1", DiffDiffusion::on},
      {"true", DiffDiffusion::on},    {"off", DiffDiffusion::off}, {"0", DiffDiffusion::off},
      {"false", DiffDiffusion::off},
  };
  return parse::named(key, value, k_diff, parse::ascii_lower(value));
}

CanvasMedia load_canvas(const std::filesystem::path& path, int max_frames, double target_fps, const ClipScale& scale) {
  check_file(path, "canvas");
  if (is_image_path(path)) {
    Picture pic = read_picture(path, {}, scale);
    return {std::move(pic.rgb), 1, pic.width, pic.height, {}, 0, 0};
  }
  Clip clip = read_clip(path, max_frames, target_fps, {}, scale);
  return {std::move(clip.frames), clip.count, clip.width, clip.height,
          std::move(clip.audio), clip.audio_samples, clip.audio_rate};
}

std::vector<float> mask_from_rgb(const std::uint8_t* rgb, int src_frames, int src_h, int src_w,
                                 int dst_frames, int dst_h, int dst_w, const MaskSpec& spec) {
  if (!rgb || src_frames <= 0 || src_h <= 0 || src_w <= 0 || dst_frames <= 0 || dst_h <= 0 || dst_w <= 0)
    throw std::invalid_argument("inpaint: invalid mask dimensions");
  const std::size_t src_plane = std::size_t(src_h) * src_w;
  const std::size_t dst_plane = std::size_t(dst_h) * dst_w;
  std::vector<float> gray(src_plane);
  std::vector<float> out(std::size_t(dst_frames) * dst_plane, 0.f);
  for (int f = 0; f < dst_frames; ++f) {
    const int sf = (src_frames == 1) ? 0 : std::min(f, src_frames - 1);
    const std::uint8_t* s = rgb + std::size_t(sf) * src_plane * 3;
    for (std::size_t i = 0; i < src_plane; ++i) {
      const float luma = (0.299f * float(s[3 * i]) + 0.587f * float(s[3 * i + 1]) + 0.114f * float(s[3 * i + 2])) / 255.f;
      gray[i] = std::clamp(luma, 0.f, 1.f);
    }
    float* dst = out.data() + std::size_t(f) * dst_plane;
    resize_plane_bilinear(gray.data(), src_h, src_w, dst, dst_h, dst_w);
    if (spec.invert) {
      for (std::size_t i = 0; i < dst_plane; ++i) dst[i] = 1.f - dst[i];
    }
    if (spec.grow_px > 0) dilate_plane(dst, dst_h, dst_w, spec.grow_px);
    if (spec.feather_px > 0) blur_plane(dst, dst_h, dst_w, spec.feather_px);
  }
  return out;
}

std::vector<float> load_mask(const MaskSpec& spec, int dst_frames, int dst_h, int dst_w, double target_fps) {
  check_file(spec.path, "mask");
  const ClipScale scale{ClipScaleMode::exact, dst_w, dst_h, 0.0, "bilinear"};
  if (is_image_path(spec.path)) {
    const Picture pic = read_picture(spec.path, {}, scale);
    return mask_from_rgb(pic.rgb.data(), 1, pic.height, pic.width, dst_frames, dst_h, dst_w, spec);
  }
  const Clip clip = read_clip(spec.path, dst_frames, target_fps, {}, scale);
  return mask_from_rgb(clip.frames.data(), clip.count, clip.height, clip.width, dst_frames, dst_h, dst_w, spec);
}

bool has_soft_mask(std::span<const float> mask) {
  for (float m : mask)
    if (m > 1e-3f && m < 1.f - 1e-3f) return true;
  return false;
}

std::vector<float> reduce_mask_to_latent(std::span<const float> pixel_mask, int frames, int h, int w,
                                         const MaskGrid& grid) {
  if (grid.latent_channels <= 0 || grid.spatial_stride <= 0 || grid.spatial_multiple <= 0 || grid.temporal_stride <= 0)
    throw std::invalid_argument("inpaint: MaskGrid parameters must be positive");
  if (frames <= 0 || h <= 0 || w <= 0 || (h % grid.spatial_multiple) != 0 || (w % grid.spatial_multiple) != 0 ||
      (h % grid.spatial_stride) != 0 || (w % grid.spatial_stride) != 0)
    throw std::invalid_argument("inpaint: mask pixel dimensions must be positive multiples of spatial_multiple and spatial_stride");
  if (pixel_mask.size() != std::size_t(frames) * h * w)
    throw std::invalid_argument("inpaint: pixel mask size mismatch");

  std::vector<int> uniform_starts;
  std::span<const int> starts = grid.frame_starts;
  if (!starts.empty()) {
    if (starts[0] != 0 || starts.back() >= frames)
      throw std::invalid_argument("inpaint: MaskGrid::frame_starts out of range");
    for (std::size_t i = 1; i < starts.size(); ++i) {
      if (starts[i] <= starts[i - 1])
        throw std::invalid_argument("inpaint: MaskGrid::frame_starts must be strictly increasing");
    }
  } else {
    if (frames == 1) {
      uniform_starts = {0};
    } else {
      for (int f = 0; f < frames; f += grid.temporal_stride) uniform_starts.push_back(f);
    }
    starts = uniform_starts;
  }

  const int t_lat = int(starts.size()), h_lat = h / grid.spatial_stride, w_lat = w / grid.spatial_stride;
  const std::size_t plane_lat = std::size_t(t_lat) * h_lat * w_lat;
  std::vector<float> reduced(plane_lat, 0.f);
  for (int tau = 0; tau < t_lat; ++tau) {
    const int f0 = starts[std::size_t(tau)];
    const int f1 = (tau + 1 < t_lat) ? starts[std::size_t(tau + 1)] : frames;
    for (int ly = 0; ly < h_lat; ++ly) {
      for (int lx = 0; lx < w_lat; ++lx) {
        float peak = 0.f, total = 0.f;
        std::size_t seen = 0;
        for (int f = f0; f < f1; ++f) {
          const float* frame = pixel_mask.data() + std::size_t(f) * h * w;
          for (int dy = 0; dy < grid.spatial_stride; ++dy) {
            const float* row = frame + std::size_t(ly * grid.spatial_stride + dy) * w + lx * grid.spatial_stride;
            for (int dx = 0; dx < grid.spatial_stride; ++dx) {
              peak = std::max(peak, row[dx]);
              total += row[dx];
              ++seen;
            }
          }
        }
        if (grid.reduce == Reduce::mean) peak = seen > 0 ? total / float(seen) : 0.f;
        reduced[(std::size_t(tau) * h_lat + ly) * w_lat + lx] = std::clamp(peak, 0.f, 1.f);
      }
    }
  }

  std::vector<float> out(std::size_t(grid.latent_channels) * plane_lat);
  for (int c = 0; c < grid.latent_channels; ++c)
    std::memcpy(out.data() + std::size_t(c) * plane_lat, reduced.data(), plane_lat * sizeof(float));
  return out;
}

std::vector<float> denoise_sigmas(std::span<const float> base_knots, float denoise, float shift_video,
                                  int steps_override) {
  if (base_knots.size() < 2) throw std::invalid_argument("inpaint: base knots need at least 2 sigmas");
  if (!(std::isfinite(denoise) && denoise > 0.f && denoise <= 1.f))
    throw std::invalid_argument("inpaint: denoise must be in (0, 1]");
  if (!(std::isfinite(shift_video) && shift_video > 0.f))
    throw std::invalid_argument("inpaint: shift_video must be finite and positive");
  if (steps_override < 0) throw std::invalid_argument("inpaint: steps_override must be >= 0");
  if (steps_override == 0 && denoise >= 1.f - 1e-6f) return {base_knots.begin(), base_knots.end()};

  if (steps_override > 0) {
    const float max_raw_t = std::clamp(model::shift_sigma(denoise, shift_video, 1.f), 0.f, 1.f);
    std::vector<float> out = model::shifted_schedule(steps_override, shift_video, max_raw_t, 1.f);
    out.front() = denoise;
    if (!(out[1] < out[0])) throw std::invalid_argument("inpaint: denoise schedule is not strictly decreasing");
    return out;
  }

  constexpr float k_snap_eps = 1e-4f;
  const std::size_t last = base_knots.size() - 1;
  std::size_t nearest = 0;
  float best_dist = std::fabs(base_knots[0] - denoise);
  for (std::size_t i = 1; i < last; ++i) {
    const float d = std::fabs(base_knots[i] - denoise);
    if (d < best_dist) {
      best_dist = d;
      nearest = i;
    }
  }
  if (best_dist <= k_snap_eps) return {base_knots.begin() + std::ptrdiff_t(nearest), base_knots.end()};

  std::vector<float> out;
  out.reserve(base_knots.size());
  out.push_back(denoise);
  for (float s : base_knots) {
    if (s < denoise) out.push_back(s);
  }
  if (out.size() < 2) out.push_back(0.f);
  return out;
}

CropPlan plan_facefix_crop(std::span<const float> pixel_mask, int frames, int h, int w, double explicit_mp,
                           int spatial_multiple) {
  if (spatial_multiple <= 0)
    throw std::invalid_argument("inpaint: facefix spatial_multiple must be positive");
  if (frames <= 0 || h <= 0 || w <= 0 || (h % spatial_multiple) != 0 || (w % spatial_multiple) != 0)
    throw std::invalid_argument("inpaint: facefix canvas dimensions must be positive multiples of " +
                                std::to_string(spatial_multiple));
  if (pixel_mask.size() != std::size_t(frames) * h * w)
    throw std::invalid_argument("inpaint: facefix mask size mismatch");

  int min_x = w, min_y = h, max_x = -1, max_y = -1;
  for (int f = 0; f < frames; ++f) {
    const float* frame = pixel_mask.data() + std::size_t(f) * h * w;
    for (int y = 0; y < h; ++y) {
      const float* row = frame + std::size_t(y) * w;
      for (int x = 0; x < w; ++x) {
        if (row[x] > k_bbox_thresh) {
          min_x = std::min(min_x, x), max_x = std::max(max_x, x);
          min_y = std::min(min_y, y), max_y = std::max(max_y, y);
        }
      }
    }
  }
  if (max_x < min_x || max_y < min_y)
    throw std::runtime_error("inpaint: mask has no active pixels (> 0.02) for --facefix");

  const int bw = max_x - min_x + 1, bh = max_y - min_y + 1;
  const int cx = (min_x + max_x + 1) / 2, cy = (min_y + max_y + 1) / 2;
  int cw = std::min(w, bw + 2 * int(std::ceil(0.5 * double(bw))));
  int ch = std::min(h, bh + 2 * int(std::ceil(0.5 * double(bh))));
  if (cw * 4 < ch) cw = std::min(w, (ch + 3) / 4);
  if (ch * 4 < cw) ch = std::min(h, (cw + 3) / 4);

  const int min_side = std::min(std::max(64, spatial_multiple), std::min(w, h));
  cw = std::clamp(((cw + spatial_multiple - 1) / spatial_multiple) * spatial_multiple, std::min(min_side, w), w);
  ch = std::clamp(((ch + spatial_multiple - 1) / spatial_multiple) * spatial_multiple, std::min(min_side, h), h);
  const int x0 = std::clamp(cx - cw / 2, 0, w - cw);
  const int y0 = std::clamp(cy - ch / 2, 0, h - ch);

  int rw = cw, rh = ch;
  const double crop_mp = double(cw) * double(ch) / (1024.0 * 1024.0);
  if (explicit_mp > 0.0) {
    std::tie(rw, rh) = fit_mp_multiple(cw, ch, explicit_mp, spatial_multiple);
  } else if (crop_mp < k_facefix_min_mp) {
    std::tie(rw, rh) = fit_mp_multiple(cw, ch, k_facefix_min_mp, spatial_multiple);
  }
  return {x0, y0, cw, ch, rw, rh, w, h, true};
}

std::vector<std::uint8_t> crop_and_resize_rgb(const std::uint8_t* rgb, int frames, const CropPlan& plan) {
  const std::size_t src_frame = std::size_t(plan.full_h) * plan.full_w * 3;
  const std::size_t crop_frame = std::size_t(plan.h) * plan.w * 3;
  const std::size_t out_frame = std::size_t(plan.render_h) * plan.render_w * 3;
  std::vector<std::uint8_t> out(std::size_t(frames) * out_frame);
  std::vector<std::uint8_t> crop_buf(crop_frame);
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* src = rgb + std::size_t(f) * src_frame;
    for (int y = 0; y < plan.h; ++y) {
      std::memcpy(crop_buf.data() + std::size_t(y) * plan.w * 3,
                  src + (std::size_t(plan.y + y) * plan.full_w + plan.x) * 3, std::size_t(plan.w) * 3);
    }
    if (plan.render_w == plan.w && plan.render_h == plan.h) {
      std::memcpy(out.data() + std::size_t(f) * out_frame, crop_buf.data(), crop_frame);
    } else {
      const std::vector<std::uint8_t> scaled = vae::fit_sheet(crop_buf.data(), plan.w, plan.h, plan.render_w, plan.render_h);
      std::memcpy(out.data() + std::size_t(f) * out_frame, scaled.data(), out_frame);
    }
  }
  return out;
}

std::vector<float> crop_and_resize_mask(std::span<const float> mask, int frames, const CropPlan& plan) {
  const std::size_t src_frame = std::size_t(plan.full_h) * plan.full_w;
  const std::size_t crop_frame = std::size_t(plan.h) * plan.w;
  const std::size_t out_frame = std::size_t(plan.render_h) * plan.render_w;
  std::vector<float> out(std::size_t(frames) * out_frame);
  std::vector<float> crop_buf(crop_frame);
  for (int f = 0; f < frames; ++f) {
    const float* src = mask.data() + std::size_t(f) * src_frame;
    for (int y = 0; y < plan.h; ++y) {
      std::memcpy(crop_buf.data() + std::size_t(y) * plan.w,
                  src + std::size_t(plan.y + y) * plan.full_w + plan.x, std::size_t(plan.w) * sizeof(float));
    }
    resize_plane_bilinear(crop_buf.data(), plan.h, plan.w, out.data() + std::size_t(f) * out_frame,
                          plan.render_h, plan.render_w);
  }
  return out;
}

void composite_full_frame(const std::uint8_t* orig_frame, const std::uint8_t* gen_frame, const float* mask_frame,
                          int h, int w, int feather_px, std::uint8_t* dst_frame) {
  const std::size_t pixels = std::size_t(h) * w;
  std::memcpy(dst_frame, orig_frame, pixels * 3);
  const std::vector<float> alpha = composite_alpha_plane(mask_frame, h, w, feather_px);
  for (std::size_t i = 0; i < pixels; ++i) {
    const float a = alpha[i];
    if (a <= 0.f) continue;
    if (a >= 1.f) {
      dst_frame[3 * i] = gen_frame[3 * i];
      dst_frame[3 * i + 1] = gen_frame[3 * i + 1];
      dst_frame[3 * i + 2] = gen_frame[3 * i + 2];
      continue;
    }
    for (int c = 0; c < 3; ++c) dst_frame[3 * i + c] = blend_u8(orig_frame[3 * i + c], gen_frame[3 * i + c], a);
  }
}

void paste_back_crop_frame(const std::uint8_t* orig_frame, const std::uint8_t* gen_crop_frame,
                           const float* full_mask_frame, const CropPlan& plan, int feather_px, std::uint8_t* dst_frame) {
  const std::size_t full_pixels = std::size_t(plan.full_h) * plan.full_w;
  std::memcpy(dst_frame, orig_frame, full_pixels * 3);
  const std::vector<float> alpha = composite_alpha_plane(full_mask_frame, plan.full_h, plan.full_w, feather_px);
  const std::uint8_t* gen_src = gen_crop_frame;
  std::vector<std::uint8_t> scaled;
  if (plan.render_w != plan.w || plan.render_h != plan.h) {
    scaled = vae::fit_sheet(gen_src, plan.render_w, plan.render_h, plan.w, plan.h);
    gen_src = scaled.data();
  }
  for (int y = 0; y < plan.h; ++y) {
    for (int x = 0; x < plan.w; ++x) {
      const std::size_t gi = std::size_t(y) * plan.w + x;
      const std::size_t fi = std::size_t(plan.y + y) * plan.full_w + (plan.x + x);
      const float a = border_ramp(x, y, plan) * alpha[fi];
      if (a <= 0.f) continue;
      if (a >= 1.f) {
        dst_frame[3 * fi] = gen_src[3 * gi];
        dst_frame[3 * fi + 1] = gen_src[3 * gi + 1];
        dst_frame[3 * fi + 2] = gen_src[3 * gi + 2];
        continue;
      }
      for (int c = 0; c < 3; ++c) dst_frame[3 * fi + c] = blend_u8(orig_frame[3 * fi + c], gen_src[3 * gi + c], a);
    }
  }
}

std::vector<std::uint8_t> composite_full(const std::uint8_t* orig_rgb, const std::uint8_t* gen_rgb,
                                         std::span<const float> pixel_mask, int frames, int h, int w, int feather_px) {
  const std::size_t pixels = std::size_t(h) * w;
  std::vector<std::uint8_t> out(std::size_t(frames) * pixels * 3);
  for (int f = 0; f < frames; ++f) {
    composite_full_frame(orig_rgb + std::size_t(f) * pixels * 3, gen_rgb + std::size_t(f) * pixels * 3,
                         pixel_mask.data() + std::size_t(f) * pixels, h, w, feather_px,
                         out.data() + std::size_t(f) * pixels * 3);
  }
  return out;
}

std::vector<std::uint8_t> paste_back_crop(const std::uint8_t* orig_rgb, const std::uint8_t* gen_crop_rgb,
                                          std::span<const float> full_mask, int frames, const CropPlan& plan,
                                          int feather_px) {
  const std::size_t full_pixels = std::size_t(plan.full_h) * plan.full_w;
  const std::size_t render_bytes = std::size_t(plan.render_h) * plan.render_w * 3;
  std::vector<std::uint8_t> out(std::size_t(frames) * full_pixels * 3);
  for (int f = 0; f < frames; ++f) {
    paste_back_crop_frame(orig_rgb + std::size_t(f) * full_pixels * 3, gen_crop_rgb + std::size_t(f) * render_bytes,
                          full_mask.data() + std::size_t(f) * full_pixels, plan, feather_px,
                          out.data() + std::size_t(f) * full_pixels * 3);
  }
  return out;
}

}
