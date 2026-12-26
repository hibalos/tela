#include "models/h3/codecopsd.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef TELA_HAVE_CODEC_GAZER
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/log.h>
#include <libavutil/motion_vector.h>
}
#endif

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

constexpr int k_token_px = 32;
constexpr int k_mb_px = 16;
constexpr int k_encode_fps = 16;
constexpr double k_vlm_picture_scale = 0.25;

struct KindConfig {
  const char* preset;
  int crf, gop;
  double motion_px, residual, residual_short_side;
};

constexpr KindConfig k_video_cfg{"ultrafast", 33, 250, 5.0, 1.0, 0.0};
constexpr KindConfig k_image_cfg{"superfast", 35, 1, 4.0, 1.5, 1024.0};

std::pair<int, int> cell_range(int o, int in_len, int out_len) {
  const int lo = (o * in_len) / out_len;
  const int hi = std::min(in_len, std::max(((o + 1) * in_len + out_len - 1) / out_len, lo + 1));
  return {lo, hi};
}

std::string find_codec_ffmpeg(const fs::path& override_path) {
  auto usable = [](const fs::path& p) { return os::is_executable(p); };
  if (!override_path.empty()) {
    if (!usable(override_path))
      throw std::runtime_error("codecopsd: ffmpeg override not executable: " + parse::utf8_from_path(override_path));
    return parse::utf8_from_path(override_path);
  }
  if (const std::string env = os::env_var("H3_CODEC_FFMPEG"); !env.empty()) {
    if (!usable(parse::path_from_utf8(env)))
      throw std::runtime_error("codecopsd: H3_CODEC_FFMPEG not executable: " + env);
    return env;
  }
  if (const std::string data = os::env_var("H3_DATA"); !data.empty()) {
    const fs::path cand = parse::path_from_utf8(data) / "tools/ffmpeg-7.0.2";
    if (usable(cand)) return parse::utf8_from_path(cand);
  }
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"tools/ffmpeg-7.0.2", "../tools/ffmpeg-7.0.2", "../../tools/ffmpeg-7.0.2"}) {
      if (usable(dir / rel)) return parse::utf8_from_path(dir / rel);
    }
  }
  return "ffmpeg";
}

struct TempFile {
  fs::path path;
  explicit TempFile(fs::path p) : path(std::move(p)) {}
  ~TempFile() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove(path, ec);
    }
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
};

fs::path make_temp_mp4() {
  static std::atomic<std::uint64_t> counter{0};
  std::error_code ec;
  const std::string tmp = os::env_var("TMPDIR");
  const fs::path dir = !tmp.empty() ? parse::path_from_utf8(tmp) : fs::temp_directory_path(ec);
  fs::create_directories(dir, ec);
  return dir / ("h3_codecopsd_" + std::to_string(os::process_id()) + "_" + std::to_string(++counter) + ".mp4");
}

std::vector<std::uint8_t> reflect_pad_rgb(const std::uint8_t* rgb, int t, int h, int w, int hp, int wp) {
  auto reflect_idx = [](int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * (n - 1) - i;
    return i;
  };
  std::vector<int> y_idx(hp), x_idx(wp);
  for (int y = 0; y < hp; ++y) y_idx[y] = reflect_idx(y, h);
  for (int x = 0; x < wp; ++x) x_idx[x] = reflect_idx(x, w);
  std::vector<std::uint8_t> out(std::size_t(t) * hp * wp * 3);
  for (int f = 0; f < t; ++f) {
    const std::uint8_t* src_f = rgb + std::size_t(f) * h * w * 3;
    std::uint8_t* dst_f = out.data() + std::size_t(f) * hp * wp * 3;
    for (int y = 0; y < hp; ++y) {
      const std::uint8_t* src_r = src_f + std::size_t(y_idx[y]) * w * 3;
      std::uint8_t* dst_r = dst_f + std::size_t(y) * wp * 3;
      for (int x = 0; x < wp; ++x) std::memcpy(dst_r + std::size_t(x) * 3, src_r + std::size_t(x_idx[x]) * 3, 3);
    }
  }
  return out;
}

void encode_h264(const std::uint8_t* rgb, int t, int h, int w, const KindConfig& cfg, const fs::path& mp4_path,
                 const fs::path& ffmpeg_override) {
  const std::string ffmpeg = find_codec_ffmpeg(ffmpeg_override);

  const std::string size_arg = std::to_string(w) + "x" + std::to_string(h);
  const std::string fps_arg = std::to_string(k_encode_fps), crf_arg = std::to_string(cfg.crf), gop_arg = std::to_string(cfg.gop);
  const std::string threads_arg = std::to_string(std::max(1, ((h + 15) / 16) / 2));
  const std::string x264_params = "keyint=" + gop_arg + ":min-keyint=" + gop_arg + ":scenecut=0:bframes=0:ref=1:aq-mode=0";

  const std::vector<std::string> args = {
      ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size_arg,
      "-r", fps_arg, "-i", "-", "-an", "-c:v", "libx264", "-preset", cfg.preset, "-crf", crf_arg,
      "-g", gop_arg, "-threads", threads_arg, "-pix_fmt", "yuv444p",
      "-x264-params", x264_params, parse::utf8_from_path(mp4_path)};

  const int rc = os::run_subprocess_stdin(args, rgb, std::size_t(t) * h * w * 3);
  if (rc != 0)
    throw std::runtime_error("codecopsd: ffmpeg x264 encode failed with exit status " + std::to_string(rc));
}

struct Signals {
  std::vector<std::int32_t> motion;
  std::vector<std::int32_t> res;
  std::vector<std::uint8_t> skip;
};

#ifdef TELA_HAVE_CODEC_GAZER
struct AvSession {
  AVFormatContext* fmt = nullptr;
  AVCodecContext* ctx = nullptr;
  AVPacket* pkt = nullptr;
  AVFrame* frame = nullptr;
  AVDictionary* opts = nullptr;
  ~AvSession() {
    if (opts) av_dict_free(&opts);
    if (frame) av_frame_free(&frame);
    if (pkt) av_packet_free(&pkt);
    if (ctx) avcodec_free_context(&ctx);
    if (fmt) avformat_close_input(&fmt);
  }
};

void check_av(int err, const char* what) {
  if (err >= 0) return;
  char buf[128] = {};
  av_strerror(err, buf, sizeof(buf));
  throw std::runtime_error(std::string("codecopsd: ") + what + ": " + buf);
}

int open_h264_decoder(const fs::path& mp4_path, AvSession& av) {
  static std::once_flag av_log_once;
  std::call_once(av_log_once, [] { av_log_set_level(AV_LOG_QUIET); });
  const std::string mp4_utf8 = parse::utf8_from_path(mp4_path);
  check_av(avformat_open_input(&av.fmt, mp4_utf8.c_str(), nullptr, nullptr), "avformat_open_input");
  check_av(avformat_find_stream_info(av.fmt, nullptr), "avformat_find_stream_info");
  const AVCodec* decoder = nullptr;
  const int stream_idx = av_find_best_stream(av.fmt, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
  check_av(stream_idx, "av_find_best_stream");
  if (!decoder) throw std::runtime_error("codecopsd: H.264 decoder not found in codec_gazer");

  av.ctx = avcodec_alloc_context3(decoder);
  if (!av.ctx) throw std::runtime_error("codecopsd: avcodec_alloc_context3 failed");
  check_av(avcodec_parameters_to_context(av.ctx, av.fmt->streams[stream_idx]->codecpar), "avcodec_parameters_to_context");
  const unsigned hw = std::thread::hardware_concurrency();
  av.ctx->thread_count = std::min(8, std::max(1, int(hw ? hw : 1)));
  av.ctx->thread_type = FF_THREAD_FRAME;
  av_dict_set(&av.opts, "flags2", "+export_mvs", 0);
  av_dict_set(&av.opts, "skip_loop_filter", "all", 0);
  check_av(avcodec_open2(av.ctx, decoder, &av.opts), "avcodec_open2");

  av.pkt = av_packet_alloc();
  av.frame = av_frame_alloc();
  if (!av.pkt || !av.frame) throw std::runtime_error("codecopsd: av_packet_alloc/av_frame_alloc failed");
  return stream_idx;
}

void extract_luma_residuals(const AVFrame* frame, int mb_h, int mb_w, std::int32_t* res_dst) {
  const std::uint8_t* y_plane = frame->data[0];
  const int stride = frame->linesize[0];
  for (int my = 0; my < mb_h; ++my) {
    for (int mx = 0; mx < mb_w; ++mx) {
      int sum = 0;
      for (int dy = 0; dy < k_mb_px; ++dy) {
        const std::uint8_t* row = y_plane + std::size_t(my * k_mb_px + dy) * stride + mx * k_mb_px;
        for (int dx = 0; dx < k_mb_px; ++dx) sum += std::abs(int(row[dx]) - 128);
      }
      res_dst[std::size_t(my) * mb_w + mx] = sum;
    }
  }
}

void extract_motion_vectors(const AVFrame* frame, int mb_h, int mb_w, int grid_h, int grid_w,
                            std::vector<std::int16_t>& mv_grid, std::int32_t* motion_dst, std::uint8_t* skip_dst) {
  std::fill(mv_grid.begin(), mv_grid.end(), std::int16_t(0));
  if (const AVFrameSideData* sd = av_frame_get_side_data(frame, AV_FRAME_DATA_MOTION_VECTORS)) {
    const int mv_count = int(sd->size / sizeof(AVMotionVector));
    const auto* mvs = reinterpret_cast<const AVMotionVector*>(sd->data);
    for (int i = 0; i < mv_count; ++i) {
      const AVMotionVector& mv = mvs[i];
      if (mv.flags & 1) {
        const int mx = int(mv.dst_x) / k_mb_px, my = int(mv.dst_y) / k_mb_px;
        if (mx >= 0 && mx < mb_w && my >= 0 && my < mb_h) skip_dst[std::size_t(my) * mb_w + mx] = 1;
      }
      if (mv.source > 0) continue;
      const int hw4 = int(mv.w) / 8, hh4 = int(mv.h) / 8, cx = int(mv.dst_x) / 4, cy = int(mv.dst_y) / 4;
      const auto dx = static_cast<std::int16_t>(mv.src_x - mv.dst_x);
      const auto dy = static_cast<std::int16_t>(mv.src_y - mv.dst_y);
      for (int ox = -hw4; ox < hw4; ++ox) {
        const int gx = cx + ox;
        if (gx < 0 || gx >= grid_w) continue;
        for (int oy = -hh4; oy < hh4; ++oy) {
          const int gy = cy + oy;
          if (gy < 0 || gy >= grid_h) continue;
          const std::size_t cell = (std::size_t(gy) * grid_w + gx) * 2;
          mv_grid[cell] = dx, mv_grid[cell + 1] = dy;
        }
      }
    }
  }
  for (int gy = 0; gy < grid_h; ++gy) {
    for (int gx = 0; gx < grid_w; ++gx) {
      const std::size_t cell = (std::size_t(gy) * grid_w + gx) * 2;
      const int dx = mv_grid[cell], dy = mv_grid[cell + 1];
      std::int32_t& dst = motion_dst[std::size_t(gy / 4) * mb_w + (gx / 4)];
      dst = std::max(dst, dx * dx + dy * dy);
    }
  }
}
#endif

Signals decode_signals(const fs::path& mp4_path, int t, int h, int w) {
#ifndef TELA_HAVE_CODEC_GAZER
  (void)mp4_path; (void)t; (void)h; (void)w;
  throw std::runtime_error("codecopsd: built without patched FFmpeg 5.1 codec_gazer static libraries");
#else
  AvSession av;
  const int stream_idx = open_h264_decoder(mp4_path, av);

  const int mb_h = h / k_mb_px, mb_w = w / k_mb_px, grid_h = h / 4, grid_w = w / 4;
  const std::size_t total_mb = std::size_t(t) * mb_h * mb_w;
  Signals out{std::vector<std::int32_t>(total_mb, 0), std::vector<std::int32_t>(total_mb, 0),
              std::vector<std::uint8_t>(total_mb, 0)};
  std::vector<std::int16_t> mv_grid(std::size_t(grid_h) * grid_w * 2, 0);

  int frame_idx = 0;
  auto drain = [&] {
    while (true) {
      const int ret = avcodec_receive_frame(av.ctx, av.frame);
      if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
      check_av(ret, "avcodec_receive_frame");
      if (frame_idx < t) {
        const std::size_t f_off = std::size_t(frame_idx) * mb_h * mb_w;
        extract_luma_residuals(av.frame, mb_h, mb_w, out.res.data() + f_off);
        extract_motion_vectors(av.frame, mb_h, mb_w, grid_h, grid_w, mv_grid,
                               out.motion.data() + f_off, out.skip.data() + f_off);
      }
      ++frame_idx;
      av_frame_unref(av.frame);
    }
  };

  while (av_read_frame(av.fmt, av.pkt) >= 0) {
    if (av.pkt->stream_index == stream_idx) {
      check_av(avcodec_send_packet(av.ctx, av.pkt), "avcodec_send_packet");
      drain();
    }
    av_packet_unref(av.pkt);
  }
  check_av(avcodec_send_packet(av.ctx, nullptr), "avcodec_send_packet(flush)");
  drain();

  if (frame_idx < t)
    throw std::runtime_error("codecopsd: decoded only " + std::to_string(frame_idx) + " frames, expected " + std::to_string(t));
  return out;
#endif
}

std::vector<std::uint8_t> threshold_mask(const std::vector<float>& motion, const std::vector<float>& res,
                                         const KindConfig& cfg, int h, int w, double scale) {
  const float tau_m = static_cast<float>(cfg.motion_px * scale * std::sqrt(double(h) * w / (480.0 * 640.0)));
  double r_thresh = cfg.residual * scale;
  if (cfg.residual_short_side > 0.0)
    r_thresh *= std::sqrt(cfg.residual_short_side / std::max(cfg.residual_short_side, double(std::min(h, w))));
  const float tau_r = static_cast<float>(r_thresh);

  std::vector<std::uint8_t> keep(motion.size(), 0);
  for (std::size_t i = 0; i < motion.size(); ++i) keep[i] = (motion[i] >= tau_m || res[i] > tau_r) ? 1 : 0;
  return keep;
}

std::vector<float> percentile_rank(const std::vector<float>& values) {
  const std::size_t n = values.size();
  std::vector<float> out(n, 0.f);
  if (n <= 1) return out;
  auto [lo_it, hi_it] = std::minmax_element(values.begin(), values.end());
  if (*lo_it == *hi_it) return out;

  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] < values[b]; });

  const float denom = float(n - 1);
  for (std::size_t lo = 0; lo < n;) {
    std::size_t hi = lo + 1;
    while (hi < n && values[order[hi]] == values[order[lo]]) ++hi;
    const float mean_rank = (float(lo) + float(hi - lo - 1) * 0.5f) / denom;
    for (std::size_t k = lo; k < hi; ++k) out[order[k]] = mean_rank;
    lo = hi;
  }
  return out;
}

void pool_signals(const Signals& sig, const std::vector<int>& starts, int t, int h_tok, int w_tok,
                  std::vector<float>& motion_tok, std::vector<float>& res_tok) {
  const int t_tok = int(starts.size()), mb_h = h_tok * 2, mb_w = w_tok * 2;
  const std::size_t n_tok = std::size_t(t_tok) * h_tok * w_tok;
  motion_tok.assign(n_tok, 0.f);
  res_tok.assign(n_tok, 0.f);
  for (int g = 0; g < t_tok; ++g) {
    const int f0 = starts[g], f1 = g + 1 < t_tok ? starts[g + 1] : t;
    for (int ty = 0; ty < h_tok; ++ty) {
      for (int tx = 0; tx < w_tok; ++tx) {
        int max_m2 = 0, max_r = 0;
        for (int f = f0; f < f1; ++f) {
          int fm2 = 0, fr = 0;
          for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
              const std::size_t idx = (std::size_t(f) * mb_h + 2 * ty + dy) * mb_w + (2 * tx + dx);
              if (sig.skip[idx] == 0) {
                fm2 = std::max(fm2, sig.motion[idx]);
                fr += sig.res[idx];
              }
            }
          }
          max_m2 = std::max(max_m2, fm2);
          max_r = std::max(max_r, fr);
        }
        const std::size_t o = (std::size_t(g) * h_tok + ty) * w_tok + tx;
        motion_tok[o] = std::sqrt(float(max_m2));
        res_tok[o] = float(max_r) / float(k_token_px * k_token_px);
      }
    }
  }
}

void minmax_normalize(std::vector<float>& v) {
  const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
  const float lo = *mn, span = *mx - lo;
  if (span > 1e-12f)
    for (float& x : v) x = (x - lo) / span;
  else
    std::fill(v.begin(), v.end(), 0.f);
}

}

int Gaze::kept_count() const {
  return int(std::count_if(keep.begin(), keep.end(), [](std::uint8_t k) { return k != 0; }));
}

std::vector<int> frame_groups(int num_frames) {
  constexpr int step = 4, clip = 17;
  std::vector<int> starts;
  for (int s = 0; s < num_frames; s += clip) {
    starts.push_back(s);
    const int lim = std::min(s + clip, num_frames);
    for (int f = s + 1; f < lim; f += step) starts.push_back(f);
  }
  return starts;
}

std::vector<int> sampled_frames(int num_frames, double fps, double sample_fps) {
  if (num_frames < 0 || fps <= 0.0 || sample_fps <= 0.0)
    throw std::invalid_argument("codecopsd: sampled_frames requires num_frames >= 0, fps > 0, sample_fps > 0");
  const double step = fps / sample_fps;
  std::vector<int> out;
  for (double at = 0.0;; at += step) {
    const int idx = int(std::nearbyint(at));
    if (idx >= num_frames) break;
    if (out.empty() || idx > out.back()) out.push_back(idx);
  }
  return out;
}

bool has_codec_gazer() {
#ifdef TELA_HAVE_CODEC_GAZER
  return true;
#else
  return false;
#endif
}

Gaze codec_gaze(const std::uint8_t* rgb, int t, int h, int w, std::optional<float> video_drop, bool want_vlm,
                const fs::path& ffmpeg_path) {
  if (!rgb || t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("codecopsd: invalid input dimensions");
  if (video_drop && !(*video_drop > 0.f && *video_drop < 1.f))
    throw std::invalid_argument("codecopsd: video_drop must be in (0, 1)");

  if (!has_codec_gazer())
    throw std::runtime_error("codecopsd: built without patched FFmpeg 5.1 codec_gazer static libraries "
                             "(scripts/build_codec_gazer.sh, CONTRIBUTING.md)");
  const int hp = (h + k_token_px - 1) / k_token_px * k_token_px;
  const int wp = (w + k_token_px - 1) / k_token_px * k_token_px;
  std::vector<std::uint8_t> padded;
  const std::uint8_t* src = rgb;
  if (hp != h || wp != w) {
    padded = reflect_pad_rgb(rgb, t, h, w, hp, wp);
    src = padded.data();
  }

  const bool is_video = t > 1;
  const KindConfig& cfg = is_video ? k_video_cfg : k_image_cfg;
  TempFile tmp(make_temp_mp4());
  encode_h264(src, t, hp, wp, cfg, tmp.path, ffmpeg_path);
  const Signals sig = decode_signals(tmp.path, t, hp, wp);

  const std::vector<int> starts = frame_groups(t);
  const int t_tok = int(starts.size()), h_tok = hp / k_token_px, w_tok = wp / k_token_px;
  const std::size_t n_tok = std::size_t(t_tok) * h_tok * w_tok;
  std::vector<float> motion_tok, res_tok;
  pool_signals(sig, starts, t, h_tok, w_tok, motion_tok, res_tok);

  std::vector<std::uint8_t> keep = threshold_mask(motion_tok, res_tok, cfg, hp, wp, 1.0);
  if (is_video && video_drop) {
    const std::size_t kept_floor = std::count_if(keep.begin(), keep.end(), [](std::uint8_t v) { return v != 0; });
    const double floor_drop = 1.0 - double(kept_floor) / double(n_tok);

    if (floor_drop < double(*video_drop)) {
      const std::vector<float> r_rank = percentile_rank(res_tok), m_rank = percentile_rank(motion_tok);
      std::vector<float> score(n_tok);
      for (std::size_t i = 0; i < n_tok; ++i) score[i] = r_rank[i] * (1.0f + m_rank[i]);
      const std::size_t k = std::max<std::size_t>(1, std::size_t(std::nearbyint((1.0 - double(*video_drop)) * double(n_tok))));
      std::vector<std::size_t> order(n_tok);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return score[a] > score[b]; });
      keep.assign(n_tok, 0);
      for (std::size_t i = 0; i < k && i < n_tok; ++i) keep[order[i]] = 1;
    }
  }
  if (!keep.empty() && std::none_of(keep.begin(), keep.end(), [](std::uint8_t v) { return v != 0; })) keep[0] = 1;

  Gaze result{std::move(keep), {}, t_tok, h_tok, w_tok};
  if (want_vlm) {
    if (is_video) {
      result.vlm_keep = result.keep;
    } else {
      result.vlm_keep = threshold_mask(motion_tok, res_tok, cfg, hp, wp, k_vlm_picture_scale);
      for (std::size_t i = 0; i < n_tok; ++i) result.vlm_keep[i] = (result.vlm_keep[i] || result.keep[i]) ? 1 : 0;
    }
  }
  return result;
}

std::vector<std::uint8_t> or_resize(std::span<const std::uint8_t> keep, int h_in, int w_in, int h_out, int w_out) {
  if (keep.size() != std::size_t(h_in) * w_in || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0)
    throw std::invalid_argument("codecopsd: or_resize invalid shape");
  std::vector<std::uint8_t> out(std::size_t(h_out) * w_out, 0);
  for (int oy = 0; oy < h_out; ++oy) {
    const auto [y0, y1] = cell_range(oy, h_in, h_out);
    for (int ox = 0; ox < w_out; ++ox) {
      const auto [x0, x1] = cell_range(ox, w_in, w_out);
      std::uint8_t any = 0;
      for (int y = y0; y < y1 && !any; ++y)
        for (int x = x0; x < x1 && !any; ++x)
          if (keep[std::size_t(y) * w_in + x]) any = 1;
      out[std::size_t(oy) * w_out + ox] = any;
    }
  }
  return out;
}

std::vector<std::uint8_t> sheet_vlm_keep(const Gaze& sheet_gaze, int mh, int mw) {
  if (sheet_gaze.t_tok != 1 || sheet_gaze.vlm_keep.empty())
    throw std::invalid_argument("codecopsd: sheet_vlm_keep requires a single-frame gaze with vlm_keep");
  return or_resize(sheet_gaze.vlm_keep, sheet_gaze.h_tok, sheet_gaze.w_tok, mh, mw);
}

std::vector<std::uint8_t> guide_vlm_keep(const Gaze& guide_gaze, int guide_frames, int mh, int mw, int blocks,
                                         double fps, double sample_fps) {
  if (guide_gaze.vlm_keep.empty() || guide_frames <= 0 || blocks <= 0)
    throw std::invalid_argument("codecopsd: guide_vlm_keep invalid arguments");
  const std::vector<int> starts = frame_groups(guide_frames);
  if (int(starts.size()) != guide_gaze.t_tok)
    throw std::invalid_argument("codecopsd: guide_vlm_keep token frames mismatch");
  std::vector<int> token_frame(guide_frames, 0);
  for (int f = 0, g = 0; f < guide_frames; ++f) {
    while (g + 1 < int(starts.size()) && starts[g + 1] <= f) ++g;
    token_frame[f] = g;
  }
  const std::vector<int> picked = sampled_frames(guide_frames, fps, sample_fps);
  constexpr int pairs = 2;
  const int expected_blocks = (int(picked.size()) + pairs - 1) / pairs;
  if (blocks != expected_blocks)
    throw std::invalid_argument("codecopsd: guide_vlm_keep block count " + std::to_string(blocks) +
                                " != expected " + std::to_string(expected_blocks));

  const std::size_t plane = std::size_t(guide_gaze.h_tok) * guide_gaze.w_tok;
  std::vector<std::uint8_t> out;
  out.reserve(std::size_t(blocks) * mh * mw);
  std::vector<std::uint8_t> merged(plane);
  for (int b = 0; b < blocks; ++b) {
    const int first = b == 0 ? 0 : picked[b * pairs - 1] + 1;
    const int last = picked[std::min((b + 1) * pairs, int(picked.size())) - 1];
    std::fill(merged.begin(), merged.end(), 0);
    for (int f = first; f <= last; ++f) {
      const std::uint8_t* src = guide_gaze.vlm_keep.data() + std::size_t(token_frame[f]) * plane;
      for (std::size_t i = 0; i < plane; ++i) merged[i] |= src[i];
    }
    const std::vector<std::uint8_t> resized = or_resize(merged, guide_gaze.h_tok, guide_gaze.w_tok, mh, mw);
    out.insert(out.end(), resized.begin(), resized.end());
  }
  return out;
}

std::vector<float> pcrg_redundancy_scores(std::span<const float> latent, int t, int lh, int lw) {
  constexpr int C = 24;
  if (t <= 0 || lh <= 0 || lw <= 0 || (lh % 2) != 0 || (lw % 2) != 0)
    throw std::invalid_argument("pcrg: invalid latent shape");
  if (latent.size() != std::size_t(C) * t * lh * lw)
    throw std::invalid_argument("pcrg: latent size mismatch");

  const int ph = lh / 2, pw = lw / 2;
  const std::size_t cells = std::size_t(ph) * pw;
  std::vector<float> zbar(std::size_t(C) * t * cells, 0.f);
  for (int c = 0; c < C; ++c)
    for (int tau = 0; tau < t; ++tau)
      for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
          const std::size_t b0 = ((std::size_t(c) * t + tau) * lh + 2 * y) * lw + 2 * x;
          const std::size_t b1 = b0 + lw;
          zbar[((std::size_t(c) * t + tau) * ph + y) * pw + x] =
              0.25f * (latent[b0] + latent[b0 + 1] + latent[b1] + latent[b1 + 1]);
        }

  std::vector<float> var_map(cells, 0.f), edge_map(cells, 0.f), zt(std::size_t(C) * cells, 0.f);
  for (int c = 0; c < C; ++c) {
    for (std::size_t idx = 0; idx < cells; ++idx) {
      double sum = 0.0;
      for (int tau = 0; tau < t; ++tau) sum += zbar[(std::size_t(c) * t + tau) * cells + idx];
      const double mean = sum / double(t);
      zt[std::size_t(c) * cells + idx] = float(mean);
      if (t > 1) {
        double v = 0.0;
        for (int tau = 0; tau < t; ++tau) {
          const double d = zbar[(std::size_t(c) * t + tau) * cells + idx] - mean;
          v += d * d;
        }
        var_map[idx] += float(v / double(t) / double(C));
      }
    }
  }

  for (int y = 0; y < ph; ++y) {
    const int ym = std::max(0, y - 1), yp = std::min(ph - 1, y + 1);
    for (int x = 0; x < pw; ++x) {
      const int xm = std::max(0, x - 1), xp = std::min(pw - 1, x + 1);
      double esum = 0.0;
      for (int c = 0; c < C; ++c) {
        const float* plane = zt.data() + std::size_t(c) * cells;
        esum += std::abs(plane[yp * pw + x] - plane[ym * pw + x]) +
                std::abs(plane[y * pw + xp] - plane[y * pw + xm]);
      }
      edge_map[std::size_t(y) * pw + x] = float(esum / double(C));
    }
  }

  minmax_normalize(var_map);
  minmax_normalize(edge_map);

  std::vector<float> r(cells);
  for (std::size_t i = 0; i < cells; ++i)
    r[i] = (t > 1) ? (1.0f - 0.5f * (var_map[i] + edge_map[i])) : (1.0f - edge_map[i]);
  return r;
}

std::vector<std::uint8_t> pcrg_block_rank(std::span<const float> r_map, int ph, int pw, float rho) {
  if (ph <= 0 || pw <= 0 || r_map.size() != std::size_t(ph) * pw)
    throw std::invalid_argument("pcrg: invalid redundancy map shape");
  std::vector<std::uint8_t> redundant(std::size_t(ph) * pw, 0);
  if (!(rho > 0.f)) return redundant;
  std::vector<std::pair<float, int>> cells;
  cells.reserve(9);
  for (int by = 0; by < ph; by += 3) {
    for (int bx = 0; bx < pw; bx += 3) {
      cells.clear();
      for (int dy = 0; dy < 3 && by + dy < ph; ++dy)
        for (int dx = 0; dx < 3 && bx + dx < pw; ++dx) {
          const int idx = (by + dy) * pw + (bx + dx);
          cells.emplace_back(r_map[idx], idx);
        }
      std::sort(cells.begin(), cells.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      const int k_drop = std::min(int(cells.size()) - 1, int(std::floor(rho * float(cells.size()) + 1e-6f)));
      for (int k = 0; k < k_drop; ++k) redundant[cells[k].second] = 1;
    }
  }
  return redundant;
}

PcrgAssignment pcrg_assign(std::span<const float> r_map, std::span<const float> g_map, int ph, int pw,
                           float rho, float sigma) {
  if (ph <= 0 || pw <= 0 || r_map.size() != std::size_t(ph) * pw || g_map.size() != std::size_t(ph) * pw)
    throw std::invalid_argument("pcrg: r_map and g_map must match [ph * pw]");
  const std::vector<std::uint8_t> red = pcrg_block_rank(r_map, ph, pw, rho);
  const std::size_t n = std::size_t(ph) * pw;

  std::vector<float> r_sorted(r_map.begin(), r_map.end());
  std::sort(r_sorted.begin(), r_sorted.end());
  const float active_thresh = r_sorted[std::min(n - 1, (n * 30) / 100)];
  std::vector<std::uint8_t> active(n, 0);
  for (std::size_t i = 0; i < n; ++i) active[i] = (!red[i] && r_map[i] <= active_thresh) ? 1 : 0;

  PcrgAssignment out{{}, std::vector<std::uint8_t>(n, 0), std::vector<std::uint8_t>(n, 0)};
  out.tiers.resize(n);
  for (int y = 0; y < ph; ++y) {
    for (int x = 0; x < pw; ++x) {
      const std::size_t idx = std::size_t(y) * pw + x;
      if (!red[idx]) {
        out.tiers[idx] = PcrgTier::keep, out.keep_mask[idx] = 1, ++out.keep_count;
        continue;
      }
      int active_nbrs = 0;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
          if ((dy || dx) && y + dy >= 0 && y + dy < ph && x + dx >= 0 && x + dx < pw)
            active_nbrs += active[std::size_t(y + dy) * pw + (x + dx)];
      if (g_map[idx] > sigma || active_nbrs >= 2) {
        out.tiers[idx] = PcrgTier::cache, out.keep_mask[idx] = 1, out.cache_mask[idx] = 1, ++out.cache_count;
      } else {
        out.tiers[idx] = PcrgTier::prune, ++out.prune_count;
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> ref_mask_from_rgb(const std::uint8_t* rgb, int t, int h, int w, int target_t, int target_h,
                                            int target_w, int guide_frames) {
  if (!rgb || t <= 0 || h <= 0 || w <= 0 || target_t <= 0 || target_h <= 0 || target_w <= 0)
    throw std::invalid_argument("ref_mask: invalid mask or target grid dimensions");
  std::vector<std::uint8_t> out(std::size_t(target_t) * target_h * target_w, 0);
  std::vector<int> starts;
  if (t > 1 && guide_frames > 0) starts = frame_groups(guide_frames);

  for (int tf = 0; tf < target_t; ++tf) {
    int f0 = 0, f1 = 1;
    if (t > 1) {
      if (int(starts.size()) == target_t) {
        f0 = std::min(t - 1, starts[tf]);
        f1 = std::max(f0 + 1, std::min(t, (tf + 1 < target_t) ? starts[tf + 1] : guide_frames));
      } else {
        const auto [a, b] = cell_range(tf, t, target_t); f0 = a, f1 = b;
      }
    }
    for (int ty = 0; ty < target_h; ++ty) {
      const auto [y0, y1] = cell_range(ty, h, target_h);
      for (int tx = 0; tx < target_w; ++tx) {
        const auto [x0, x1] = cell_range(tx, w, target_w);
        std::uint8_t hit = 0;
        for (int f = f0; f < f1 && !hit; ++f) {
          const std::uint8_t* frame = rgb + std::size_t(f) * h * w * 3;
          for (int y = y0; y < y1 && !hit; ++y) {
            const std::uint8_t* row = frame + std::size_t(y) * w * 3;
            for (int x = x0; x < x1; ++x) {
              const std::uint8_t* px = row + std::size_t(x) * 3;
              if (px[0] > 127 || px[1] > 127 || px[2] > 127) { hit = 1; break; }
            }
          }
        }
        out[(std::size_t(tf) * target_h + ty) * target_w + tx] = hit;
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> load_ref_mask(const fs::path& path, int target_t, int target_h, int target_w,
                                        int guide_frames) {
  if (path.empty()) return {};
  if (!fs::exists(path)) throw std::runtime_error("ref_mask not found: " + parse::utf8_from_path(path));
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(path.extension()));
  constexpr std::array<std::string_view, 5> img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"};
  if (std::find(img_exts.begin(), img_exts.end(), ext) != img_exts.end()) {
    const Picture pic = read_picture(path);
    return ref_mask_from_rgb(pic.rgb.data(), 1, pic.height, pic.width, target_t, target_h, target_w, guide_frames);
  }
  const Clip clip = read_clip(path);
  return ref_mask_from_rgb(clip.frames.data(), clip.count, clip.height, clip.width, target_t, target_h, target_w, guide_frames);
}

}
