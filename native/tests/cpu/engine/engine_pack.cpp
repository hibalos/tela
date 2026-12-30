#include "common/bf16_support.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/request.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

using namespace tela;
using layout::Kind;

namespace {

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

double correlation(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) ab += double(a[i]) * b[i], aa += double(a[i]) * a[i], bb += double(b[i]) * b[i];
  return ab / std::sqrt(aa * bb);
}

struct Moments {
  double mean, stddev, excess_kurtosis;
};

Moments moments(const std::vector<float>& x) {
  double mean = 0;
  for (float v : x) mean += v;
  mean /= x.size();
  double m2 = 0, m4 = 0;
  for (float v : x) m2 += (v - mean) * (v - mean), m4 += std::pow(v - mean, 4);
  m2 /= x.size(), m4 /= x.size();
  return {mean, std::sqrt(m2), m4 / (m2 * m2) - 3.0};
}

std::vector<float> unpatchify(const float* rows, int t, int h, int w) {
  std::vector<float> latent(std::size_t(24) * t * h * w);
  for (int c = 0; c < 24; ++c)
    for (int k = 0; k < t; ++k)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          latent[((std::size_t(c) * t + k) * h + y) * w + x] = rows[((std::size_t(k) * (h / 2) + y / 2) * (w / 2) + x / 2) * 96 + c * 4 + y % 2 * 2 + x % 2];
  return latent;
}

std::string bytes_of(const model::Request& request) {
  const std::filesystem::path file = check::scratch("pack.safetensors");
  engine::request::write(request, file);
  std::ifstream in(file, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), {});
  in.close();
  std::filesystem::remove(file);
  return bytes;
}

void expect_stats(const char* name, const std::vector<float>& noise, double mean_bar, double std_bar, double kurtosis_bar) {
  const Moments m = moments(noise);
  std::printf("%-22s n %8zu  mean %+.4f  std %.4f  excess kurtosis %+.4f\n", name, noise.size(), m.mean, m.stddev, m.excess_kurtosis);
  check::require(std::abs(m.mean) <= mean_bar, std::string(name) + ": mean " + std::to_string(m.mean));
  check::require(std::abs(m.stddev - 1) <= std_bar, std::string(name) + ": std " + std::to_string(m.stddev));
  check::require(std::abs(m.excess_kurtosis) <= kurtosis_bar, std::string(name) + ": excess kurtosis " + std::to_string(m.excess_kurtosis));
}

}  // namespace

int main() {
  return check::run("engine_pack", [] {
    {
      auto pos_of = [](const layout::Layout& lay, int row) -> std::array<double, 3> {
        const double* p = lay.positions.data() + std::size_t(lay.engine_row[row]) * 3;
        return {p[0], p[1], p[2]};
      };
      auto check_pos = [&](const std::array<double, 3>& got, const std::array<double, 3>& want, const char* what) {
        check::require(got[0] == want[0] && got[1] == want[1] && got[2] == want[2],
                       std::string(what) + ": got [" + std::to_string(got[0]) + "," + std::to_string(got[1]) + "," +
                           std::to_string(got[2]) + "]");
      };

      constexpr int k_text = 40, k_w = 768, k_h = 1024, k_lh = 64, k_lw = 48, k_f = 73;
      constexpr std::size_t k_kf_floats = std::size_t(24) * 1 * k_lh * k_lw;
      std::vector<float> z_first(k_kf_floats), z_last(k_kf_floats);
      for (std::size_t i = 0; i < k_kf_floats; ++i) {
        z_first[i] = float(int(i % 29) - 14) * 0.05f;
        z_last[i] = float(int(i % 37) - 18) * 0.04f;
      }

      engine::PackSettings fl_s;
      fl_s.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};
      fl_s.audio_mode = engine::AudioMode::generate;

      tela_inputs fl_in{};
      fl_in.width = k_w, fl_in.height = k_h, fl_in.frames = k_f, fl_in.seed = 42;
      fl_in.prompt = "fl2va oracle";

      engine::Encoded fl_base;
      fl_base.prompt.tags.assign(k_text, 1);
      fl_base.prompt.states.resize(std::size_t(k_text) * model::text_dim);

      constexpr std::array<double, 3> p_c0_first = {40.0, -2.475208614068027, 2.1435935394489807};
      constexpr std::array<double, 3> p_c0_second = {40.0, -2.475208614068027, 3.298294077828232};
      constexpr std::array<double, 3> p_c0_last = {40.0, 33.32050807568878, 28.70170592217177};
      constexpr std::array<double, 3> p_c72_first = {160.0, -2.475208614068027, 2.1435935394489807};
      constexpr std::array<double, 3> p_c72_last = {160.0, 33.32050807568878, 28.70170592217177};
      constexpr std::array<double, 3> p_aud_first = {40.0, 0.0, 2.1435935394489807};
      constexpr std::array<double, 3> p_aud_last = {161.0, 0.0, 28.70170592217177};
      constexpr std::array<double, 3> p_vid_last = {155.00000000000006, 33.32050807568878, 28.70170592217177};

      engine::Encoded e_first = fl_base;
      e_first.keyframes = {{0, z_first, 1, k_lh, k_lw}};
      const model::Request r_first = engine::pack(e_first, fl_in, fl_s);
      check::require(r_first.layout.rows == 17948 && r_first.layout.segments.size() == 4, "first_only rows and segments");
      check::require(r_first.layout.segments[1].kind == Kind::cond && r_first.layout.segments[1].begin == 40 &&
                         r_first.layout.segments[1].end == 808 && r_first.layout.segments[2].kind == Kind::audio &&
                         r_first.layout.segments[3].kind == Kind::video,
                     "first_only segment layout");
      check_pos(pos_of(r_first.layout, 40), p_c0_first, "first_only cond[0]");
      check_pos(pos_of(r_first.layout, 41), p_c0_second, "first_only cond[1]");
      check_pos(pos_of(r_first.layout, 807), p_c0_last, "first_only cond[-1]");
      check_pos(pos_of(r_first.layout, 808), p_aud_first, "first_only audio[0]");
      check_pos(pos_of(r_first.layout, 1051), p_aud_last, "first_only audio[-1]");
      check_pos(pos_of(r_first.layout, 1052), p_c0_first, "first_only video[0]");
      check_pos(pos_of(r_first.layout, 17947), p_vid_last, "first_only video[-1]");

      engine::Encoded e_last = fl_base;
      e_last.keyframes = {{72, z_last, 1, k_lh, k_lw}};
      const model::Request r_last = engine::pack(e_last, fl_in, fl_s);
      check::require(r_last.layout.rows == 17948 && r_last.layout.segments[1].kind == Kind::cond, "last_only rows");
      check_pos(pos_of(r_last.layout, 40), p_c72_first, "last_only cond[0]");
      check_pos(pos_of(r_last.layout, 807), p_c72_last, "last_only cond[-1]");
      check_pos(pos_of(r_last.layout, 1052), p_c0_first, "last_only video[0]");
      check_pos(pos_of(r_last.layout, 17947), p_vid_last, "last_only video[-1]");

      engine::Encoded e_both = fl_base;
      e_both.keyframes = {{0, z_first, 1, k_lh, k_lw}, {72, z_last, 1, k_lh, k_lw}};
      const model::Request r_both = engine::pack(e_both, fl_in, fl_s);
      check::require(r_both.layout.rows == 18716 && r_both.layout.segments.size() == 5, "first_and_last rows");
      check::require(r_both.layout.segments[1].kind == Kind::cond && r_both.layout.segments[1].begin == 40 &&
                         r_both.layout.segments[1].end == 808 && r_both.layout.segments[2].kind == Kind::cond &&
                         r_both.layout.segments[2].begin == 808 && r_both.layout.segments[2].end == 1576 &&
                         r_both.layout.segments[3].kind == Kind::audio && r_both.layout.segments[4].kind == Kind::video,
                     "first_and_last segment spans");
      check_pos(pos_of(r_both.layout, 40), p_c0_first, "first_and_last cond0[0]");
      check_pos(pos_of(r_both.layout, 807), p_c0_last, "first_and_last cond0[-1]");
      check_pos(pos_of(r_both.layout, 808), p_c72_first, "first_and_last cond1[0]");
      check_pos(pos_of(r_both.layout, 1575), p_c72_last, "first_and_last cond1[-1]");
      check_pos(pos_of(r_both.layout, 1576), p_aud_first, "first_and_last audio[0]");
      check_pos(pos_of(r_both.layout, 1819), p_aud_last, "first_and_last audio[-1]");
      check_pos(pos_of(r_both.layout, 1820), p_c0_first, "first_and_last video[0]");
      check_pos(pos_of(r_both.layout, 18715), p_vid_last, "first_and_last video[-1]");
      check::require(r_both.cond_video.size() == std::size_t(1536) * 96, "first_and_last cond_video rows");
      check::require(std::memcmp(r_both.cond_video.data(), r_first.cond_video.data(), std::size_t(768) * 96 * sizeof(float)) == 0 &&
                         std::memcmp(r_both.cond_video.data() + std::size_t(768) * 96, r_last.cond_video.data(),
                                     std::size_t(768) * 96 * sizeof(float)) == 0,
                     "first_and_last cond_video matches independent RNG restart per keyframe");

      engine::Prompt neg_p;
      neg_p.tags.assign(25, 1);
      neg_p.states.resize(std::size_t(25) * model::text_dim);
      const layout::Layout uncond = engine::build_uncond_layout(r_both.layout, neg_p);
      check::require(uncond.rows == 18716 - 40 + 25 && uncond.segments.size() == 5 &&
                         uncond.segments[1].kind == Kind::cond && uncond.segments[2].kind == Kind::cond,
                     "pack_uncond_layout preserves both cond segments");
      check_pos(pos_of(uncond, 25), {25.0, p_c0_first[1], p_c0_first[2]}, "uncond cond0 shifted by delta_t");
      check_pos(pos_of(uncond, 25 + 768), {145.0, p_c72_first[1], p_c72_first[2]}, "uncond cond1 shifted by delta_t");

      tela_inputs fl_long = fl_in;
      fl_long.frames = 175;
      engine::Encoded e_long = fl_base;
      e_long.keyframes = {{0, z_first, 1, k_lh, k_lw}, {174, z_last, 1, k_lh, k_lw}};
      const engine::Geometry gl = engine::geometry(fl_long, fl_s);
      const engine::WindowPlan wp2 = engine::plan_windows(gl.video_t, gl.audio_t, 0, 124, 73);
      check::require(wp2.windows.size() == 2 && wp2.window_t == 37, "175f W=37 -> 2 windows");
      const engine::WindowPackContext wc2 = engine::pack_windows(e_long, fl_long, fl_s, wp2, false);
      check::require(wc2.windows[0].layout.rows == 29638 && wc2.windows[1].layout.rows == 29638, "2-win rows match oracle");
      check::require(pos_of(wc2.windows[0].layout, 40)[0] == 40.0 && pos_of(wc2.windows[1].layout, 40)[0] == 245.0,
                     "2-win cond_t matches ComfyUI oracle (40.0 and 245.0)");

      const engine::WindowPlan wp3 = engine::plan_windows(gl.video_t, gl.audio_t, 0, 73, 22);
      check::require(wp3.windows.size() == 3 && wp3.window_t == 22, "175f W=22 -> 3 windows");
      const engine::WindowPackContext wc3_local = engine::pack_windows(e_long, fl_long, fl_s, wp3, false);
      check::require(wc3_local.windows[0].layout.rows == 17948 && wc3_local.windows[1].layout.rows == 17180 &&
                         wc3_local.windows[2].layout.rows == 17948,
                     "3-win FL2VA variable rows match ComfyUI oracle (17948, 17180, 17948)");
      check::require(wc3_local.windows[0].cond_video.size() == std::size_t(768) * 96 &&
                         wc3_local.windows[1].cond_video.empty() &&
                         wc3_local.windows[2].cond_video.size() == std::size_t(768) * 96,
                     "3-win FL2VA per-window cond_video sizes");
      check::require(pos_of(wc3_local.windows[0].layout, 40)[0] == 40.0 &&
                         pos_of(wc3_local.windows[2].layout, 40)[0] == 160.0,
                     "3-win local RoPE cond_t matches ComfyUI oracle");
      const engine::WindowPackContext wc3_global = engine::pack_windows(e_long, fl_long, fl_s, wp3, true);
      check::require(std::abs((pos_of(wc3_global.windows[2].layout, 40)[0] -
                               pos_of(wc3_global.windows[2].layout, 40 + 768 + 244)[0]) -
                              120.0) < 1e-12,
                     "3-win global RoPE preserves cond_t - target_cursor invariant");
      std::printf("fl2va oracle: first_only, last_only, first_and_last, CFG uncond, 2-win & 3-win exact 0.0 diff ok\n");

      {
        const std::uint8_t dummy_px[12]{};
        tela_picture rm_pics[2] = {{dummy_px, 736, 480, 0.0}, {dummy_px, 480, 736, 0.0}};
        tela_inputs rm_in{};
        rm_in.guide = dummy_px, rm_in.guide_frames = 90, rm_in.guide_width = 832, rm_in.guide_height = 480, rm_in.guide_fps = 24.f;
        rm_in.sheets = rm_pics, rm_in.sheet_count = 2;
        rm_in.frames = 90, rm_in.seed = 104, rm_in.prompt = "remake pack";

        engine::PackSettings rm_s;
        rm_s.is_remake = true;
        rm_s.megapixels = 0.38;
        rm_s.sampler = model::Sampler::euler;
        rm_s.knots = {1.0f, 0.990476f, 0.965243f, 0.923077f, 0.8f, 0.631579f, 0.0f};
        const engine::Geometry rg = engine::geometry(rm_in, rm_s);

        engine::Encoded rm_e;
        rm_e.prompt.tags.assign(30, 1);
        rm_e.prompt.states.assign(std::size_t(30) * model::text_dim, __nv_bfloat16(0.f));
        rm_e.guides = {{std::vector<float>(std::size_t(24) * rg.video_t * 30 * 52, 0.1f), rg.video_t, 30, 52, {}, {}}};
        rm_e.sheets = {
            {std::vector<float>(std::size_t(24) * 30 * 46, 0.2f), 30, 46, {}},
            {std::vector<float>(std::size_t(24) * 46 * 30, 0.3f), 46, 30, {}},
        };
        rm_e.sound.target = {std::vector<float>(std::size_t(64) * rg.audio_t, 0.05f), rg.audio_t};

        const model::Request r_sheet = engine::pack(rm_e, rm_in, rm_s);
        check::require(r_sheet.layout_no_kf.rows == 0 && r_sheet.cond_audio.empty(), "remake sheet mode has no ref_audio or kf drop");
        check::require(r_sheet.mask_audio.size() == std::size_t(64) * rg.audio_t &&
                           std::all_of(r_sheet.mask_audio.begin(), r_sheet.mask_audio.end(), [](float m) { return m == 0.f; }),
                       "remake silent input still holds target audio clean (mask_audio == 0)");
        check::require(r_sheet.layout.segments.size() == 6 &&
                           r_sheet.layout.segments[1].kind == Kind::ref_img && r_sheet.layout.segments[1].t == 27 &&
                           r_sheet.layout.segments[2].kind == Kind::ref_img && r_sheet.layout.segments[2].t == 1 &&
                           r_sheet.layout.segments[3].kind == Kind::ref_img && r_sheet.layout.segments[3].t == 1 &&
                           r_sheet.layout.segments[4].kind == Kind::audio && r_sheet.layout.segments[5].kind == Kind::video,
                       "remake packs [text, guide, sheet1, sheet2, audio, video]");
        const double got_guide_t = pos_of(r_sheet.layout, r_sheet.layout.segments[1].begin)[0];
        const double got_sh1_t = pos_of(r_sheet.layout, r_sheet.layout.segments[2].begin)[0];
        const double got_sh2_t = pos_of(r_sheet.layout, r_sheet.layout.segments[3].begin)[0];
        const double got_tgt_t = pos_of(r_sheet.layout, r_sheet.layout.segments[5].begin)[0];
        check::require(got_guide_t == 30.0 && std::abs(got_sh1_t - (30.0 + 90.0 * 5.0 / 3.0)) < 1e-9 &&
                           std::abs(got_sh2_t - (got_sh1_t + 1.0)) < 1e-9 &&
                           std::abs(got_tgt_t - (got_sh1_t + 2.0)) < 1e-9,
                       "remake RoPE temporal cursors match Viggle Remake");

        rm_s.pins = {0, 45};
        rm_s.keyframe_until = 0.9f;
        rm_e.keyframes = {
            {0, std::vector<float>(std::size_t(24) * 30 * 52, 0.4f), 1, 30, 52},
            {45, std::vector<float>(std::size_t(24) * 30 * 52, 0.5f), 1, 30, 52},
        };
        rm_e.prompt_neg.tags.assign(10, 1);
        rm_e.prompt_neg.states.assign(std::size_t(10) * model::text_dim, __nv_bfloat16(0.f));
        tela_inputs rm_cfg = rm_in;
        rm_cfg.cfg_scale = 2.0f;
        const model::Request r_pin = engine::pack(rm_e, rm_cfg, rm_s);
        const int kf_rows = 2 * 15 * 26;
        check::require(r_pin.layout.rows == r_sheet.layout.rows + kf_rows &&
                           r_pin.layout_no_kf.rows == r_sheet.layout.rows &&
                           r_pin.layout_uncond_no_kf.rows == r_sheet.layout.rows - 20 &&
                           same(r_pin.layout_no_kf.positions, r_sheet.layout.positions) &&
                           r_pin.cond_video_no_kf_rows == kf_rows,
                       "layout_no_kf & layout_uncond_no_kf match unpinned layout and record cond_video_no_kf_rows");
        check::require(!r_pin.use_no_kf_layout(0.923077f) && r_pin.use_no_kf_layout(0.8f),
                       "keyframe_until=0.9 keeps keyframes on steps 0..3 and drops on steps 4..5");
        check::require(std::memcmp(r_pin.cond_video.data() + std::size_t(kf_rows) * 96,
                                   r_sheet.cond_video.data(),
                                   r_sheet.cond_video.size() * sizeof(float)) == 0,
                       "cond_video tail after keyframes matches unpinned cond_video bit-for-bit");
        const model::Modulation m_hi = model::assign_modulation(r_pin, 0.923077f);
        const model::Modulation m_lo = model::assign_modulation(r_pin, 0.8f);
        check::require(m_hi.ranges.back().end == r_pin.layout.rows && m_lo.ranges.back().end == r_pin.layout_no_kf.rows,
                       "assign_modulation switches across keyframe_until");

        const engine::WindowPlan wp2 = engine::plan_windows(rg.video_t, rg.audio_t, 0, 56, 17);
        check::require(wp2.is_windowed(), "test plan is windowed");
        check::require(check::error_of([&] { (void)engine::pack_windows(rm_e, rm_in, rm_s, wp2, false); })
                               .find("keyframe-until") != std::string::npos,
                       "pack_windows fails fast when windowed + keyframe_until > 0 with keyframes");

        engine::PackSettings rm_only_s = rm_s;
        rm_only_s.pins.clear();
        rm_only_s.keyframe_until = 0.f;
        tela_inputs rm_only_in = rm_in;
        rm_only_in.sheets = nullptr, rm_only_in.sheet_count = 0;
        engine::Encoded rm_only_e;
        rm_only_e.prompt = rm_e.prompt;
        rm_only_e.guides = rm_e.guides;
        rm_only_e.sound = rm_e.sound;
        rm_only_e.refmods.push_back({refmod::Kind::image, 1, 30, 44, std::vector<float>(std::size_t(24) * 30 * 44, 0.25f)});
        const model::Request r_rm_only = engine::pack(rm_only_e, rm_only_in, rm_only_s);
        check::require(r_rm_only.layout.segments.size() == 5 &&
                           r_rm_only.layout.segments[0].kind == Kind::text &&
                           r_rm_only.layout.segments[1].kind == Kind::ref_img && r_rm_only.layout.segments[1].t == rg.video_t &&
                           r_rm_only.layout.segments[2].kind == Kind::ref_img && r_rm_only.layout.segments[2].t == 1 &&
                           r_rm_only.layout.segments[3].kind == Kind::audio &&
                           r_rm_only.layout.segments[4].kind == Kind::video,
                       "remake refmod-only segment order is [text, guide, refmod, audio, video]");
        const int rm_g_row = r_rm_only.layout.engine_row[r_rm_only.layout.segments[1].begin];
        const int rm_img_row = r_rm_only.layout.engine_row[r_rm_only.layout.segments[2].begin];
        const int rm_tgt_row = r_rm_only.layout.engine_row[r_rm_only.layout.segments[4].begin];
        const double rm_g_t = r_rm_only.layout.positions[std::size_t(rm_g_row) * 3];
        const double rm_img_t = r_rm_only.layout.positions[std::size_t(rm_img_row) * 3];
        const double rm_tgt_t = r_rm_only.layout.positions[std::size_t(rm_tgt_row) * 3];
        check::require(std::abs(rm_g_t - 30.0) < 1e-9 &&
                           std::abs(rm_img_t - got_sh1_t) < 1e-9 &&
                           std::abs(rm_tgt_t - (rm_img_t + 1.0)) < 1e-9,
                       "remake refmod-only RoPE cursors place visual refmod at guide_end and target at +1");

        engine::Encoded rm_audio_only = rm_only_e;
        rm_audio_only.refmods = {{refmod::Kind::audio, 16, 0, 0, std::vector<float>(std::size_t(64) * 16, 0.1f)}};
        check::require(check::error_of([&] { (void)engine::pack(rm_audio_only, rm_only_in, rm_only_s); })
                           .find("--refmod") != std::string::npos,
                       "remake refuses audio-only refmod when 0 raw PNG sheets are passed");
        std::printf("remake pack: guide->sheets order, refmod-only, silent audio, pins, CFG uncond no_kf, windowed guard ok\n");
      }
    }

    {
      using engine::WindowBlend;
      using engine::WindowBlendMode;
      using engine::WindowSchedule;
      check::require(engine::snap_carry_tokens(1) == 2 && engine::snap_carry_tokens(5) == 2 &&
                         engine::snap_carry_tokens(22) == 7 && engine::snap_carry_tokens(39) == 12,
                     "snap_carry_tokens snaps 5f->2, 22f->7, 39f->12");

      const auto eq = [](WindowSchedule a, WindowSchedule b) {
        return a.seq_steps == b.seq_steps && a.carry_tokens == b.carry_tokens;
      };
      check::require(eq(engine::resolve_window_schedule({WindowBlendMode::average, -1, 0}, 6, false), {0, 0}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::auto_, -1, 0}, 6, false), {6, 0}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::auto_, -1, 0}, 6, true), {0, 0}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::pin, -1, 0}, 6, false), {6, 0}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::pin, -1, 22}, 6, false), {6, 7}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::warmup, -1, 0}, 1, false), {1, 2}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::warmup, -1, 0}, 4, false), {3, 2}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::warmup, -1, 0}, 6, false), {4, 2}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::warmup, -1, 0}, 20, false), {14, 2}) &&
                         eq(engine::resolve_window_schedule({WindowBlendMode::warmup, 10, 22}, 6, false), {6, 7}),
                     "resolve_window_schedule covers all modes, guide flags, and step counts");

      for (const auto& [total_t, total_a, win_f, ov_f, carry_tok] : std::vector<std::tuple<int, int, int, int, int>>{
               {92, 0, 124, 39, 2},
               {92, 518, 124, 39, 2},
               {92, 518, 124, 39, 7},
               {92, 518, 124, 39, 0},
               {77, 433, 124, 90, 2},
               {77, 433, 124, 90, 12},
               {72, 405, 192, 39, 2},
               {387, 2190, 209, 39, 2},
               {387, 2190, 209, 39, 0}}) {
        const engine::WindowPlan wp = engine::plan_windows(total_t, total_a, 0, win_f, ov_f);
        check::require(wp.is_windowed(), "schedule test plan is windowed");
        const auto pins = engine::plan_window_pins(wp, {4, carry_tok});
        check::require(pins.size() == wp.windows.size() && pins[0].video == model::PinSpan{} && pins[0].audio == model::PinSpan{},
                       "windows[0] has empty carry pins");
        int owned_v = 0, owned_a = 0, prev_owned_v = 0, prev_owned_a = 0;
        for (std::size_t wi = 0; wi < wp.windows.size(); ++wi) {
          const auto& w = wp.windows[wi];
          const auto& pv = pins[wi].video;
          const auto& pa = pins[wi].audio;
          if (wi > 0) {
            const int held_v = std::clamp(owned_v - w.video_begin, 0, w.video_len - 1);
            const auto& prev = wp.windows[wi - 1];
            const int prev_commit_v = std::clamp(prev_owned_v - prev.video_begin, 0, prev.video_len);
            const int prev_valid_v = !pins[wi - 1].video.empty() ? (prev.video_begin + pins[wi - 1].video.begin)
                                                                 : (prev.video_begin + prev_commit_v);
            check::require(pv.begin % 5 == 0 && pv.begin >= 0 && pv.end == held_v && pv.end < w.video_len,
                           "pin_video aligns mod 5 and terminates at held_v across regular and clamped windows");
            check::require(w.video_begin + pv.begin >= prev_valid_v && w.video_begin + pv.end <= prev.video_begin + prev.video_len,
                           "video D2D carry pin stays strictly inside previous window valid span");
            if (w.audio_len == 0) {
              check::require(pa == model::PinSpan{}, "audio_len==0 yields empty pin_audio");
            } else {
              const int held_a = std::clamp(owned_a - w.audio_begin, 0, w.audio_len - 1);
              const int want_a_len = carry_tok > 0 ? std::min(held_a, engine::window_audio_ticks(pv.len())) : held_a;
              const int prev_commit_a = std::clamp(prev_owned_a - prev.audio_begin, 0, prev.audio_len);
              const int prev_valid_a = !pins[wi - 1].audio.empty() ? (prev.audio_begin + pins[wi - 1].audio.begin)
                                                                   : (prev.audio_begin + prev_commit_a);
              check::require(pa.begin == held_a - want_a_len && pa.end == held_a && pa.end < w.audio_len,
                             "pin_audio matches video carry cap symmetrically on regular and clamped windows");
              check::require(w.audio_begin + pa.begin >= prev_valid_a && w.audio_begin + pa.end <= prev.audio_begin + prev.audio_len,
                             "audio D2D carry pin stays strictly inside previous window valid span");
            }
            prev_owned_v = std::max(prev_owned_v, prev.video_begin + prev.video_len);
            prev_owned_a = std::max(prev_owned_a, prev.audio_begin + prev.audio_len);
          }
          owned_v = std::max(owned_v, w.video_begin + w.video_len);
          owned_a = std::max(owned_a, w.audio_begin + w.audio_len);
        }
        const auto avg_pins = engine::plan_window_pins(wp, {0, carry_tok});
        for (const auto& p : avg_pins)
          check::require(p.video == model::PinSpan{} && p.audio == model::PinSpan{}, "seq_steps==0 yields empty pins");
      }
      {
        const engine::WindowPlan wp241 = engine::plan_windows(72, 405, 0, 192, 39);
        const auto p241 = engine::plan_window_pins(wp241, {4, 2});
        check::require(wp241.windows.size() == 2 && p241[1].video.len() == 2 && p241[1].audio.len() == 8 &&
                           p241[1].audio.begin > 200,
                       "241f clamped 2-window warmup:4:5 trims audio carry to 8 ticks instead of pinning >200 ticks");
        const engine::WindowPlan wp1314 = engine::plan_windows(387, 2190, 0, 209, 39);
        const auto p1314 = engine::plan_window_pins(wp1314, {4, 2});
        check::require(wp1314.windows.size() == 8 && p1314.back().video.len() == 2 && p1314.back().audio.len() == 8 &&
                           p1314.back().audio.begin > 150,
                       "1314f clamped 8-window warmup:4:5 trims last-window audio carry to 8 ticks");
      }
      std::printf("window warmup schedule: snap_carry_tokens, resolve_window_schedule, symmetric video+audio carry ok\n");
    }

    {
      float aud_a = 0.f, aud_b = 0.f;
      engine::PackSettings ws;
      ws.knots = {1.0f, 0.5f, 0.0f}, ws.audio_mode = engine::AudioMode::generate;
      tela_video mv[2] = {
          {nullptr, 73, 720, 1280, 24.f, 0.0, &aud_a, 146000, 48000, 2, 0},
          {nullptr, 39, 1280, 720, 24.f, 0.5, &aud_b, 78000, 48000, 2, 0},
      };
      tela_inputs in_sg{};
      in_sg.guides = mv, in_sg.guide_count = 1, in_sg.sheet_width = 768, in_sg.sheet_height = 1024;
      in_sg.frames = 124, in_sg.seed = 77;
      const engine::Geometry g_sg = engine::geometry(in_sg, ws);
      const engine::WindowPlan wp2 = engine::plan_windows(g_sg.video_t, g_sg.audio_t, g_sg.total_ref_audio_t(), 73, 22);
      check::require(wp2.is_windowed() && wp2.windows.size() == 2, "124f w/ W=73 -> 2 windows");

      auto make_lat = [](int t, int h, int w, float v) { return std::vector<float>(std::size_t(24) * t * h * w, v); };
      auto make_aud = [](int t, float v) { return engine::AudioTrack{std::vector<float>(std::size_t(64) * t, v), t}; };
      auto cond_f = [](int t, int h, int w) { return std::size_t(t) * (h / 2) * (w / 2) * 96; };
      const int sh0_h = g_sg.sheets[0].height / 16, sh0_w = g_sg.sheets[0].width / 16;
      const int g0_h = g_sg.guides[0].height / 16, g0_w = g_sg.guides[0].width / 16;
      const std::size_t sh0_f = cond_f(1, sh0_h, sh0_w), g0_f = cond_f(22, g0_h, g0_w);
      engine::Encoded enc;
      enc.prompt.tags.assign(24, 1), enc.prompt.states.assign(std::size_t(24) * model::text_dim, __nv_bfloat16{});
      enc.sheets = {{make_lat(1, sh0_h, sh0_w, 0.1f), sh0_h, sh0_w}};
      enc.guides = {{make_lat(22, g0_h, g0_w, 0.2f), 22, g0_h, g0_w}};
      enc.sound.guide_refs = {make_aud(g_sg.guides[0].audio.reference_t, 0.15f)};

      const auto wc_glob = engine::pack_windows(enc, in_sg, ws, wp2, false);
      check::require(wc_glob.windows[0].cond_video.size() == wc_glob.windows[1].cond_video.size() &&
                         !wc_glob.windows[1].cond_audio.empty(),
                     "default window_mask=0 stays global across windows");

      mv[0].window_mask = 0x1ULL;
      const auto wc_w0 = engine::pack_windows(enc, in_sg, ws, wp2, false);
      check::require(wc_w0.windows[0].cond_video.size() == sh0_f + g0_f && wc_w0.windows[1].cond_video.size() == sh0_f &&
                         !wc_w0.windows[0].cond_audio.empty() && wc_w0.windows[1].cond_audio.empty(),
                     ":w0 attaches short guide video+audio only to Window 0");

      tela_inputs in_mv = in_sg;
      in_mv.guide_count = 2;
      mv[1].window_mask = 0x2ULL;
      const engine::Geometry g_mv = engine::geometry(in_mv, ws);
      const int g1_t = engine::latent_frames(g_mv.guides[1].frames);
      const int g1_h = g_mv.guides[1].height / 16, g1_w = g_mv.guides[1].width / 16;
      const std::size_t g1_f = cond_f(g1_t, g1_h, g1_w);
      engine::Encoded enc_mv = enc;
      enc_mv.guides.push_back({make_lat(g1_t, g1_h, g1_w, 0.25f), g1_t, g1_h, g1_w});
      enc_mv.sound.guide_refs.push_back(make_aud(g_mv.guides[1].audio.reference_t, 0.35f));

      engine::Prompt p_long;
      p_long.tags.assign(36, 1), p_long.states.assign(std::size_t(36) * model::text_dim, __nv_bfloat16{});
      const std::array<engine::Prompt, 2> wps = {enc_mv.prompt, p_long};
      const auto wc_mvs = engine::pack_windows(enc_mv, in_mv, ws, wp2, false, wps);
      check::require(wc_mvs.windows[0].cond_video.size() == sh0_f + g0_f &&
                         wc_mvs.windows[1].cond_video.size() == sh0_f + g1_f &&
                         wc_mvs.windows[0].cond_audio.size() == std::size_t(64) * g_mv.guides[0].audio.reference_t &&
                         wc_mvs.windows[1].cond_audio.size() == std::size_t(64) * g_mv.guides[1].audio.reference_t,
                     ":w0 + :w1 scopes guide 1 to W0 and guide 2 to W1 with independent sizes & audio");
      std::vector<model::ContextWindow> cws;
      for (std::size_t wi = 0; wi < 2; ++wi) {
        const auto& w = wp2.windows[wi];
        cws.push_back({wc_mvs.windows[wi].layout, wc_mvs.windows[wi].cond_video, wc_mvs.windows[wi].cond_audio,
                       w.video_begin, w.video_len, w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                       wc_mvs.windows[wi].text, {}, {}});
      }
      const model::Request agg = model::make_window_request(wc_mvs.base_request, cws, 0);
      check::require(agg.cond_video.size() == std::max(cws[0].cond_video.size(), cws[1].cond_video.size()) &&
                         agg.cond_audio.size() == std::max(cws[0].cond_audio.size(), cws[1].cond_audio.size()) &&
                         agg.text.size() == std::max(cws[0].text.size(), cws[1].text.size()) && !agg.extra_layouts.empty(),
                     "make_window_request sizes cond_video, cond_audio, text, and extra_layouts to max across windows");

      mv[0].window_mask = mv[1].window_mask = 0;
      const auto wc_mvu = engine::pack_windows(enc_mv, in_mv, ws, wp2, false);
      check::require(wc_mvu.windows[0].cond_video.size() == sh0_f + g0_f + g1_f &&
                         wc_mvu.windows[1].cond_video.size() == sh0_f + g0_f + g1_f,
                     "unscoped multi-guide stays active across all windows");
      const auto wp1 = engine::plan_windows(g_mv.video_t, g_mv.audio_t, g_mv.total_ref_audio_t(), 0, 0);
      const model::Request r_single = engine::pack(enc_mv, in_mv, ws);
      const auto wc1 = engine::pack_windows(enc_mv, in_mv, ws, wp1, false);
      check::require(wc1.windows.size() == 1 && wc1.windows[0].layout.rows == r_single.layout.rows &&
                         wc1.windows[0].cond_video == r_single.cond_video && wc1.windows[0].cond_audio == r_single.cond_audio,
                     "pack_windows single-window K=2 matches pack() bit-for-bit");

      mv[0].window_mask = 0x1ULL;
      tela_picture sc_pics[2] = {{nullptr, 768, 1024, 0.0, 0x1ULL}, {nullptr, 512, 512, 0.0, 0x2ULL}};
      tela_inputs in_sc = in_sg;
      in_sc.sheet_width = in_sc.sheet_height = 0, in_sc.sheets = sc_pics, in_sc.sheet_count = 2;
      const engine::Geometry g_sc = engine::geometry(in_sc, ws);
      const int s1_h = g_sc.sheets[1].height / 16, s1_w = g_sc.sheets[1].width / 16;
      engine::Encoded enc_sc = enc;
      enc_sc.sheets.push_back({make_lat(1, s1_h, s1_w, 0.1f), s1_h, s1_w});
      const auto wc_sc = engine::pack_windows(enc_sc, in_sc, ws, wp2, false);
      check::require(wc_sc.windows[0].cond_video.size() == sh0_f + g0_f &&
                         wc_sc.windows[1].cond_video.size() == cond_f(1, s1_h, s1_w),
                     "scoped sheets attach sheet 1 to W0 and sheet 2 to W1");
      std::printf("windowed ref scoping: :w0, :w0/:w1 multi-video, scoped sheets, and heterogeneous sizing ok\n");
    }

    {
      using layout::Kind;
      const float pcm = 0.f;
      const tela_audio_ref arefs[3] = {{&pcm, 48000, 48000, 2}, {&pcm, 64000, 32000, 1}, {&pcm, 96000, 48000, 2}};
      engine::PackSettings ma_s;
      ma_s.knots = {1.f, 0.75f, 0.5f, 0.25f, 0.f}, ma_s.audio_mode = engine::AudioMode::generate;

      tela_inputs in_leg{};
      in_leg.sheet_width = in_leg.sheet_height = in_leg.width = in_leg.height = 128, in_leg.frames = 73, in_leg.seed = 1001;
      in_leg.audio = &pcm, in_leg.audio_samples = 48000, in_leg.audio_rate = 48000, in_leg.audio_channels = 2;
      tela_inputs in_a = in_leg;
      in_a.audio = nullptr, in_a.audio_samples = in_a.audio_rate = in_a.audio_channels = 0;
      in_a.audio_refs = arefs, in_a.audio_ref_count = 1;

      const engine::Geometry g1 = engine::geometry(in_a, ma_s);
      engine::Encoded enc;
      enc.prompt.tags.assign(16, 1), enc.prompt.states.assign(16 * model::text_dim, __nv_bfloat16(0.f));
      enc.sheets = {{std::vector<float>(24 * 8 * 8, 0.1f), 8, 8}};
      enc.sound.standalone_refs = {{std::vector<float>(64 * g1.standalone_audios[0].reference_t, 0.11f), g1.standalone_audios[0].reference_t}};
      const model::Request r1 = engine::pack(enc, in_a, ma_s);
      check::require(bytes_of(r1) == bytes_of(engine::pack(enc, in_leg, ma_s)), "N=1 audio_refs matches legacy in.audio");

      in_a.audio_ref_count = 3;
      const engine::Geometry g3 = engine::geometry(in_a, ma_s);
      const std::array<int, 3> rts = {g3.standalone_audios[0].reference_t, g3.standalone_audios[1].reference_t, g3.standalone_audios[2].reference_t};
      enc.sound.standalone_refs = {enc.sound.standalone_refs[0], {std::vector<float>(64 * rts[1], 0.22f), rts[1]}, {std::vector<float>(64 * rts[2], 0.33f), rts[2]}};
      const model::Request r3 = engine::pack(enc, in_a, ma_s);
      const auto& segs = r3.layout.segments;
      auto t_of = [](const layout::Layout& lay, int cr) { return lay.positions[std::size_t(lay.engine_row[cr]) * 3]; };
      double cur = 17.0;
      check::require(segs.size() == 7 && segs[5].kind == Kind::audio && segs[6].kind == Kind::video, "N=3 segment count & tail kinds");
      for (int i = 0; i < 3; ++i) {
        check::require(segs[2 + i].kind == Kind::ref_audio && std::abs(t_of(r3.layout, segs[2 + i].begin) - cur) < 1e-9,
                       "N=3 discrete ref_audio segment & cursor");
        cur += rts[i];
      }
      check::require(std::abs(t_of(r3.layout, segs[5].begin) - cur) < 1e-9 &&
                         r3.cond_audio.size() == std::size_t(2 * (rts[0] + rts[1] + rts[2])) * 32 &&
                         std::memcmp(r3.cond_audio.data(), r1.cond_audio.data(), std::size_t(2 * rts[0]) * 32 * sizeof(float)) == 0 &&
                         r3.cond_audio[std::size_t(2 * rts[0]) * 32] == 0.22f && r3.cond_audio[std::size_t(2 * (rts[0] + rts[1])) * 32] == 0.33f,
                     "N=3 target cursor, CLI order & N=1 prefix parity");

      engine::PackSettings ma_forced = ma_s;
      ma_forced.audio_mode = engine::AudioMode::forced;
      check::require(check::error_of([&] { (void)engine::pack(enc, in_a, ma_forced); }).find("forced audio") != std::string::npos,
                     "pack rejects forced audio for N >= 2");

      tela_inputs in_w = in_a;
      in_w.frames = 379;
      engine::PackSettings ma_auto = ma_s;
      ma_auto.audio_mode = engine::AudioMode::forced;
      engine::inpaint::CanvasMedia no_canvas;
      std::vector<float> no_buf;
      engine::resolve_render_audio(in_w, ma_auto, false, no_buf, no_canvas, 0);
      check::require(ma_auto.audio_mode == engine::AudioMode::generate, "N=3 auto-switches audio_mode to generate");
      const engine::Geometry gw = engine::geometry(in_w, ma_auto);
      const engine::WindowPlan wp = engine::plan_windows(gw.video_t, gw.audio_t, gw.total_ref_audio_t(), 73, 22);
      const engine::WindowSchedule wsched =
          engine::resolve_window_schedule({engine::WindowBlendMode::warmup, 4, 5}, int(ma_auto.knots.size()) - 1, false);
      const std::vector<engine::WindowPins> wpins = engine::plan_window_pins(wp, wsched);
      const engine::WindowPackContext wctx = engine::pack_windows(enc, in_w, ma_auto, wp, false);
      check::require(wp.windows.size() == 7 && wctx.windows.size() == 7 && wctx.base_request.mask_audio.empty() &&
                         wsched.seq_steps == 4 && wsched.carry_tokens == 2,
                     "N=3 379f windowed warmup:4:5 plan & generate target audio");
      std::vector<model::ContextWindow> ma_cws;
      for (std::size_t wi = 0; wi < wctx.windows.size(); ++wi) {
        const auto& pw = wctx.windows[wi];
        const auto& w = wp.windows[wi];
        const auto& ws = pw.layout.segments;
        check::require(ws.size() == 7 && pw.cond_audio == r3.cond_audio && ws[5].kind == Kind::audio && ws[6].kind == Kind::video,
                       "window attaches all 3 ref_audio cond rows and target audio/video");
        double wc = 17.0;
        for (int i = 0; i < 3; ++i) {
          check::require(ws[2 + i].kind == Kind::ref_audio && (ws[2 + i].end - ws[2 + i].begin) == 2 * rts[i] &&
                             std::abs(t_of(pw.layout, ws[2 + i].begin) - wc) < 1e-9,
                         "window ref_audio contiguous cursor & span");
          wc += rts[i];
        }
        check::require(std::abs(t_of(pw.layout, ws[5].begin) - wc) < 1e-9, "window target audio cursor follows 3 refs");
        ma_cws.push_back({pw.layout, pw.cond_video, pw.cond_audio, w.video_begin, w.video_len, w.audio_begin, w.audio_len,
                          w.video_weights, w.audio_weights, {}, wpins[wi].video, wpins[wi].audio});
        const model::Request wr = model::make_window_request(wctx.base_request, ma_cws.back());
        if (wi == 0) {
          check::require(wr.mask_audio.empty(), "warmup:4:5 W0 target audio unmasked");
        } else {
          const int a_len = w.audio_len;
          const auto& pa = wpins[wi].audio;
          check::require(!pa.empty() && pa.len() == 8 && wr.mask_audio.size() == std::size_t(64) * a_len &&
                             wr.mask_audio[std::size_t(pa.begin)] == 0.f && wr.mask_audio[std::size_t(pa.end)] == 1.f,
                         "warmup:4:5 W>0 holds 8-tick audio carry & denoises remaining target audio");
        }
      }
      check::require(check::error_of([&] { (void)engine::pack_windows(enc, in_w, ma_forced, wp, false); }).find("forced audio") != std::string::npos,
                     "pack_windows rejects forced audio for N >= 2");
      std::printf("multi-audio pack: N=1/2/3 discrete ref_audio, 379f warmup:4:5 pack_windows, and forced-audio guard ok\n");
    }

    float sound_sample = 0;
    tela_inputs inputs{};
    inputs.guide_frames = 73, inputs.guide_width = 720, inputs.guide_height = 1280, inputs.guide_fps = 24.f;
    inputs.sheet_width = 2836, inputs.sheet_height = 3544;
    inputs.audio = &sound_sample, inputs.audio_samples = 146000, inputs.audio_rate = 48000, inputs.audio_channels = 2;
    inputs.seed = 1001;
    engine::PackSettings settings;
    settings.megapixels = 0.5;
    settings.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};

    const engine::Geometry base_g = engine::geometry(inputs, settings);
    engine::Encoded encoded;
    encoded.prompt.tags.assign(40, 1);
    encoded.prompt.states.resize(std::size_t(40) * model::text_dim, __nv_bfloat16(0.125f));
    const int base_sh = base_g.sheet_height / 16, base_sw = base_g.sheet_width / 16;
    encoded.sheet = {std::vector<float>(std::size_t(24) * base_sh * base_sw, 0.25f), base_sh, base_sw};
    const int base_gt = engine::latent_frames(base_g.guides[0].frames);
    const int base_gh = base_g.guides[0].height / 16, base_gw = base_g.guides[0].width / 16;
    encoded.guides = {{std::vector<float>(std::size_t(24) * base_gt * base_gh * base_gw, -0.25f),
                       base_gt, base_gh, base_gw}};
    encoded.sound.target = {std::vector<float>(std::size_t(64) * base_g.audio_t, 0.1f), base_g.audio_t};
    encoded.sound.guide_refs = {{std::vector<float>(std::size_t(64) * base_g.guides[0].audio.reference_t, 0.2f),
                                 base_g.guides[0].audio.reference_t}};

    const model::Request r = engine::pack(encoded, inputs, settings);
    check::require(same(r.video, r.noise_video) && same(r.audio, r.noise_audio), "x0 is not the noise at sigma 1");
    expect_stats("noise_video", r.noise_video, 0.005, 0.004, 0.03);
    expect_stats("noise_audio", r.noise_audio, 0.06, 0.04, 0.2);
    expect_stats("step_noise_video[4]", r.step_noise_video.back(), 0.005, 0.004, 0.03);
    const double bar = 5 / std::sqrt(double(r.noise_video.size()));
    double worst = std::abs(correlation(r.noise_video, r.step_noise_video[0]));
    for (std::size_t i = 0; i < r.step_noise_video.size(); ++i) {
      worst = std::max(worst, std::abs(correlation(r.noise_video, r.step_noise_video[i])));
      for (std::size_t j = i + 1; j < r.step_noise_video.size(); ++j)
        worst = std::max(worst, std::abs(correlation(r.step_noise_video[i], r.step_noise_video[j])));
    }
    std::printf("video streams: worst pairwise correlation %.4f (bar %.4f)\n", worst, bar);
    check::require(worst < bar, "two noise streams are correlated");

    const std::string first = bytes_of(r);
    check::require(first == bytes_of(engine::pack(encoded, inputs, settings)), "the same inputs gave two different requests");
    tela_inputs other = inputs;
    other.seed = 1002;
    const model::Request r2 = engine::pack(encoded, other, settings);
    check::require(same(r2.layout.positions, r.layout.positions) && same(r2.text, r.text) && same(r2.cond_audio, r.cond_audio), "a new seed changed more than the noise");
    check::require(std::abs(check::rel_l2(r2.noise_video, r.noise_video) - std::sqrt(2.0)) < 0.01, "a new seed did not give a new noise");
    const auto written = check::scratch("pack-roundtrip.safetensors");
    engine::request::write(r, written);
    const model::Request back = engine::request::read(written);
    std::filesystem::remove(written);
    check::require(same(back.noise_video, r.noise_video) && same(back.cond_video, r.cond_video) && back.layout.rows == r.layout.rows, "write_request then read_request changed the request");

    const auto error_with = [&](engine::Encoded e, const engine::PackSettings& s, tela_inputs in) { return check::error_of([&] { engine::pack(e, in, s); }); };
    engine::Encoded bad = encoded;
    bad.sheet.h -= 2, bad.sheet.latent.resize(std::size_t(24) * bad.sheet.h * bad.sheet.w);
    check::require(error_with(bad, settings, inputs).find("the sheet") != std::string::npos, "a sheet of the wrong grid is not refused naming the sheet");
    bad = encoded, bad.sound.target.steps -= 1, bad.sound.target.latent.resize(std::size_t(64) * bad.sound.target.steps);
    check::require(error_with(bad, settings, inputs).find("target has") != std::string::npos, "a target sound of the wrong length is not refused");
    bad = encoded, bad.sound.guide_refs[0].steps += 1, bad.sound.guide_refs[0].latent.resize(std::size_t(64) * bad.sound.guide_refs[0].steps);
    check::require(error_with(bad, settings, inputs).find("reference has") != std::string::npos, "a reference sound of the wrong length is not refused");
    engine::PackSettings flat = settings;
    flat.knots = {1.f, 1.f, 0.f};
    check::require(error_with(encoded, flat, inputs).find("decrease") != std::string::npos, "knots that do not decrease are not refused");
    tela_inputs silent = inputs;
    silent.audio = nullptr;
    check::require(error_with(encoded, settings, silent).find("sound") != std::string::npos, "a render without the clip's sound is not refused");

    {
      engine::Encoded enc_vec = encoded;
      enc_vec.sheets = {encoded.sheet};
      enc_vec.sheet = {};
      tela_picture pic{nullptr, inputs.sheet_width, inputs.sheet_height, 0.0};
      tela_inputs in_vec = inputs;
      in_vec.sheet = nullptr, in_vec.sheet_width = 0, in_vec.sheet_height = 0;
      in_vec.sheets = &pic, in_vec.sheet_count = 1;
      check::require(bytes_of(engine::pack(enc_vec, in_vec, settings)) == bytes_of(r),
                     "1-sheet via sheets[] must be bit-identical to legacy 1-sheet");
    }

    {
      const int s2_h = 32, s2_w = 32;
      engine::Sheet sheet2;
      sheet2.h = s2_h, sheet2.w = s2_w;
      sheet2.latent.resize(std::size_t(24) * s2_h * s2_w);
      for (std::size_t i = 0; i < sheet2.latent.size(); ++i) sheet2.latent[i] = float(int(i % 97) - 48) * 0.05f;

      engine::Encoded enc2 = encoded;
      enc2.sheets = {encoded.sheet, sheet2};
      enc2.sheet = {};
      tela_picture pics[2] = {
          {nullptr, inputs.sheet_width, inputs.sheet_height, 0.0},
          {nullptr, 512, 512, 0.0},
      };
      tela_inputs in2 = inputs;
      in2.sheets = pics, in2.sheet_count = 2;

      const model::Request r_multi = engine::pack(enc2, in2, settings);
      const int text_rows = int(encoded.prompt.tags.size());
      const int s1_rows = (encoded.sheet.h / 2) * (encoded.sheet.w / 2);
      const int s2_rows = (s2_h / 2) * (s2_w / 2);
      const int guide_rows_n = encoded.guides[0].t * (encoded.guides[0].h / 2) * (encoded.guides[0].w / 2);

      check::require(r_multi.layout.segments.size() == r.layout.segments.size() + 1, "2-sheet adds one ref_img segment");
      check::require(r_multi.layout.rows == r.layout.rows + s2_rows, "2-sheet total rows mismatch");
      check::require(r_multi.layout.segments[1].kind == Kind::ref_img && r_multi.layout.segments[1].t == 1 &&
                         r_multi.layout.segments[1].end - r_multi.layout.segments[1].begin == s1_rows,
                     "segment 1 must be sheet 1");
      check::require(r_multi.layout.segments[2].kind == Kind::ref_img && r_multi.layout.segments[2].t == 1 &&
                         r_multi.layout.segments[2].end - r_multi.layout.segments[2].begin == s2_rows,
                     "segment 2 must be sheet 2");
      check::require(r_multi.layout.segments[3].kind == Kind::ref_audio && r_multi.layout.segments[4].kind == Kind::ref_img &&
                         r_multi.layout.segments[4].t == encoded.guides[0].t,
                     "segments 3-4 must be ref_audio and guide");

      auto pos_of = [&](const model::Request& req, int comfy_row) {
        const int er = req.layout.engine_row[comfy_row];
        return std::array<double, 3>{req.layout.positions[std::size_t(er) * 3],
                                     req.layout.positions[std::size_t(er) * 3 + 1],
                                     req.layout.positions[std::size_t(er) * 3 + 2]};
      };
      for (int k = 0; k < s1_rows; ++k)
        check::require(pos_of(r_multi, r_multi.layout.segments[1].begin + k)[0] == double(text_rows), "sheet 1 t coord");
      for (int k = 0; k < s2_rows; ++k) {
        const auto p = pos_of(r_multi, r_multi.layout.segments[2].begin + k);
        check::require(p[0] == double(text_rows) + 1.0, "sheet 2 t coord must be text_rows + 1");
        const int py = k / (s2_w / 2), px = k % (s2_w / 2);
        const double want_h = (double(py) * (1.0 / (s2_h / 2))) * 32.0;
        const double want_w = (double(px) * (1.0 / (s2_w / 2))) * 32.0;
        check::require(std::abs(p[1] - want_h) < 1e-12 && std::abs(p[2] - want_w) < 1e-12, "sheet 2 spatial coords");
      }
      check::require(pos_of(r_multi, r_multi.layout.segments[3].begin)[0] == double(text_rows) + 2.0,
                     "ref_audio must start at text_rows + 2.0");
      check::require(pos_of(r_multi, r_multi.layout.segments[4].begin)[0] == double(text_rows) + 2.0,
                     "guide must start at text_rows + 2.0");
      check::require(pos_of(r_multi, r_multi.layout.segments[6].begin)[0] == pos_of(r, r.layout.segments[5].begin)[0] + 1.0,
                     "target video t must shift by +1.0 for 2 sheets");

      check::require(r_multi.cond_video.size() == std::size_t(s1_rows + s2_rows + guide_rows_n) * 96, "cond_video size");
      check::require(std::memcmp(r_multi.cond_video.data(), r.cond_video.data(), std::size_t(s1_rows) * 96 * sizeof(float)) == 0,
                     "sheet 1 cond_video rows must match 1-sheet bit-for-bit");
      check::require(std::memcmp(r_multi.cond_video.data() + std::size_t(s1_rows + s2_rows) * 96,
                                 r.cond_video.data() + std::size_t(s1_rows) * 96,
                                 std::size_t(guide_rows_n) * 96 * sizeof(float)) == 0,
                     "guide cond_video rows must match 1-sheet bit-for-bit (independent RNG restart)");
      engine::PackSettings no_aug = settings;
      no_aug.visual_aug = 1.f;
      const model::Request r2_clean = engine::pack(enc2, in2, no_aug);
      const std::vector<float> s2_back =
          unpatchify(r2_clean.cond_video.data() + std::size_t(s1_rows) * 96, 1, s2_h, s2_w);
      check::require(same(s2_back, sheet2.latent), "sheet 2 unpatchify round-trip at visual_aug=1");

      engine::Encoded enc_short = enc2;
      enc_short.sheets.pop_back();
      check::require(error_with(enc_short, settings, in2).find("encoded sheets") != std::string::npos,
                     "mismatched encoded sheet count refused");
      std::printf("multi-sheet pack: 2 sheets (%d + %d rows), cursor=+1/+2, independent aug ok\n", s1_rows, s2_rows);
    }

    {
      tela_video v1{nullptr, 73, 720, 1280, 24.f, 0.0, &sound_sample, 146000, 48000, 2};
      tela_inputs in_v1 = inputs;
      in_v1.guide = nullptr, in_v1.guide_frames = 0, in_v1.guide_width = 0, in_v1.guide_height = 0;
      in_v1.audio = nullptr, in_v1.audio_samples = 0, in_v1.audio_rate = 0, in_v1.audio_channels = 0;
      in_v1.guides = &v1, in_v1.guide_count = 1;
      check::require(bytes_of(engine::pack(encoded, in_v1, settings)) == bytes_of(r),
                     "K=1 via guides[0] must be bit-identical to legacy in.guide + in.audio");

      float aud2_s = 0.f, aud_sa_s = 0.f;
      tela_video vids[3] = {
          v1,
          {nullptr, 39, 1280, 720, 24.f, 0.5, &aud2_s, 78000, 48000, 2},
          {nullptr, 22, 640, 640, 24.f, 0.23, nullptr, 0, 0, 0},
      };
      tela_inputs in_mv{};
      in_mv.guides = vids, in_mv.guide_count = 3;
      in_mv.sheet_width = inputs.sheet_width, in_mv.sheet_height = inputs.sheet_height;
      in_mv.audio = &aud_sa_s, in_mv.audio_samples = 96000, in_mv.audio_rate = 48000, in_mv.audio_channels = 2;
      in_mv.seed = 1001;
      engine::PackSettings mv_s = settings;
      mv_s.audio_mode = engine::AudioMode::generate;
      const engine::Geometry g3 = engine::geometry(in_mv, mv_s);

      engine::Encoded e3;
      e3.prompt = encoded.prompt;
      e3.sheets = {encoded.sheet};
      e3.guides.push_back(encoded.guides[0]);
      const int g2_t = engine::latent_frames(g3.guides[1].frames);
      const int g2_h = g3.guides[1].height / 16, g2_w = g3.guides[1].width / 16;
      std::vector<float> g2_lat(std::size_t(24) * g2_t * g2_h * g2_w);
      for (std::size_t i = 0; i < g2_lat.size(); ++i) g2_lat[i] = float(int(i % 53) - 26) * 0.03f;
      e3.guides.push_back({g2_lat, g2_t, g2_h, g2_w});
      const int g3_t = engine::latent_frames(g3.guides[2].frames);
      const int g3_h = g3.guides[2].height / 16, g3_w = g3.guides[2].width / 16;
      std::vector<float> g3_lat(std::size_t(24) * g3_t * g3_h * g3_w);
      for (std::size_t i = 0; i < g3_lat.size(); ++i) g3_lat[i] = float(int(i % 41) - 20) * 0.02f;
      e3.guides.push_back({g3_lat, g3_t, g3_h, g3_w});
      e3.sound.guide_refs.resize(3);
      e3.sound.guide_refs[0] = encoded.sound.guide_refs[0];
      e3.sound.guide_refs[1] = {std::vector<float>(std::size_t(64) * g3.guides[1].audio.reference_t, 0.25f),
                                g3.guides[1].audio.reference_t};
      e3.sound.standalone_refs = {
          {std::vector<float>(std::size_t(64) * g3.standalone_audios[0].reference_t, 0.5f),
           g3.standalone_audios[0].reference_t}};

      const model::Request r3 = engine::pack(e3, in_mv, mv_s);
      const auto& segs = r3.layout.segments;
      check::require(segs.size() == 10 &&
                         segs[0].kind == Kind::text &&
                         segs[1].kind == Kind::ref_img && segs[1].t == 1 &&
                         segs[2].kind == Kind::ref_audio &&
                         segs[3].kind == Kind::ref_img && segs[3].t == e3.guides[0].t &&
                         segs[4].kind == Kind::ref_audio &&
                         segs[5].kind == Kind::ref_img && segs[5].t == g2_t &&
                         segs[6].kind == Kind::ref_img && segs[6].t == g3_t &&
                         segs[7].kind == Kind::ref_audio &&
                         segs[8].kind == Kind::audio &&
                         segs[9].kind == Kind::video,
                     "3-video segment order: [text, sheet, aud1, vid1, aud2, vid2, vid3, sa_aud, audio, video]");

      check::require(!segs[2].uses_target_grid && !segs[4].uses_target_grid && segs[7].uses_target_grid,
                     "guide and standalone audio need different proxy coordinates");
      engine::request::write(r3, written);
      const auto saved = engine::request::read(written).layout.segments;
      std::filesystem::remove(written);
      check::require(saved.size() == segs.size() && !saved[2].uses_target_grid && !saved[4].uses_target_grid &&
                         saved[7].uses_target_grid, "lost reference grid in saved request");

      auto pos_of = [&](int comfy_row) -> std::array<double, 3> {
        const int er = r3.layout.engine_row[comfy_row];
        return {r3.layout.positions[std::size_t(er) * 3], r3.layout.positions[std::size_t(er) * 3 + 1],
                r3.layout.positions[std::size_t(er) * 3 + 2]};
      };
      const auto span_of = [](int vt) {
        double s = 0.0;
        constexpr std::array<int, 5> fpt = {1, 4, 4, 4, 4};
        for (int k = 0; k < vt; ++k) s += (5.0 / 3.0) * fpt[k % 5];
        return s;
      };
      const double c0 = double(e3.prompt.tags.size()) + 1.0;
      const double c1 = c0 + std::max(double(g3.guides[0].audio.reference_t), span_of(e3.guides[0].t));
      const double c2 = c1 + std::max(double(g3.guides[1].audio.reference_t), span_of(g2_t));
      const double c_sa = c2 + span_of(g3_t);
      const double c_tgt = c_sa + double(g3.standalone_audios[0].reference_t);
      check::require(std::abs(pos_of(segs[2].begin)[0] - c0) < 1e-9 &&
                         std::abs(pos_of(segs[3].begin)[0] - c0) < 1e-9 &&
                         std::abs(pos_of(segs[4].begin)[0] - c1) < 1e-9 &&
                         std::abs(pos_of(segs[5].begin)[0] - c1) < 1e-9 &&
                         std::abs(pos_of(segs[6].begin)[0] - c2) < 1e-9 &&
                         std::abs(pos_of(segs[7].begin)[0] - c_sa) < 1e-9 &&
                         std::abs(pos_of(segs[8].begin)[0] - c_tgt) < 1e-9 &&
                         std::abs(pos_of(segs[9].begin)[0] - c_tgt) < 1e-9,
                     "3-video monotonic RoPE cursor progression mismatch");
      check::require(std::abs(pos_of(segs[4].begin)[2] - pos_of(segs[5].begin)[2]) < 1e-12 &&
                         std::abs(pos_of(segs[4].end - 1)[2] - pos_of(segs[5].end - 1)[2]) < 1e-12 &&
                         std::abs(pos_of(segs[4].begin)[2] - pos_of(segs[9].begin)[2]) > 1.0,
                     "Video 2 ref_audio uses Video 2's own w_grid, not target canvas");
      check::require(std::abs(pos_of(segs[7].begin)[2] - pos_of(segs[9].begin)[2]) < 1e-12 &&
                         std::abs(pos_of(segs[7].end - 1)[2] - pos_of(segs[9].end - 1)[2]) < 1e-12,
                     "standalone ref_audio uses target canvas w_grid");

      const int s1_rows = (encoded.sheet.h / 2) * (encoded.sheet.w / 2);
      const int v1_rows = e3.guides[0].t * (e3.guides[0].h / 2) * (e3.guides[0].w / 2);
      const int v2_rows = g2_t * (g2_h / 2) * (g2_w / 2);
      const int v3_rows = g3_t * (g3_h / 2) * (g3_w / 2);
      check::require(r3.cond_video.size() == std::size_t(s1_rows + v1_rows + v2_rows + v3_rows) * 96,
                     "3-video cond_video total rows");
      check::require(std::memcmp(r3.cond_video.data(), r.cond_video.data(), std::size_t(s1_rows + v1_rows) * 96 * sizeof(float)) == 0,
                     "3-video sheet + Video 1 cond_video matches 1-video bit-for-bit");
      const int ra1 = g3.guides[0].audio.reference_t, ra2 = g3.guides[1].audio.reference_t,
                rsa = g3.standalone_audios[0].reference_t;
      check::require(r3.cond_audio.size() == std::size_t(2 * (ra1 + ra2 + rsa)) * 32, "3-video cond_audio total rows");
      check::require(std::memcmp(r3.cond_audio.data(), r.cond_audio.data(), std::size_t(2 * ra1) * 32 * sizeof(float)) == 0,
                     "3-video Audio 1 cond_audio matches 1-video bit-for-bit");
      check::require(r3.cond_audio[std::size_t(2 * ra1) * 32] == 0.25f &&
                         r3.cond_audio[std::size_t(2 * (ra1 + ra2)) * 32] == 0.5f,
                     "3-video cond_audio preserves [aud1, aud2, standalone] emission order");

      engine::PackSettings mv_no_aug = mv_s;
      mv_no_aug.visual_aug = 1.f;
      const model::Request r3_clean = engine::pack(e3, in_mv, mv_no_aug);
      const std::vector<float> v2_back = unpatchify(r3_clean.cond_video.data() + std::size_t(s1_rows + v1_rows) * 96, g2_t, g2_h, g2_w);
      const std::vector<float> v3_back = unpatchify(r3_clean.cond_video.data() + std::size_t(s1_rows + v1_rows + v2_rows) * 96, g3_t, g3_h, g3_w);
      check::require(same(v2_back, g2_lat) && same(v3_back, g3_lat), "Video 2 & 3 cond_video unpatchify round-trip");

      engine::PackSettings mv_forced = mv_s;
      mv_forced.audio_mode = engine::AudioMode::forced;
      tela_inputs in_mv_no_sa = in_mv;
      in_mv_no_sa.audio = nullptr, in_mv_no_sa.audio_samples = 0;
      check::require(check::error_of([&] { (void)engine::pack(e3, in_mv_no_sa, mv_forced); }).find("standalone audio") != std::string::npos,
                     "forced audio with K >= 2 and no standalone audio fails fast");
      e3.sound.target = {std::vector<float>(std::size_t(64) * g3.audio_t, 0.3f), g3.audio_t};
      const model::Request r3_forced = engine::pack(e3, in_mv, mv_forced);
      check::require(r3_forced.mask_audio.size() == std::size_t(64) * g3.audio_t, "forced audio with standalone audio succeeds for K >= 2");

      const engine::WindowPlan wp_single = engine::plan_windows(g3.video_t, g3.audio_t, g3.total_ref_audio_t(), 0, 0);
      const engine::WindowPackContext wc3_single = engine::pack_windows(e3, in_mv, mv_s, wp_single, false);
      check::require(wc3_single.windows.size() == 1 &&
                         wc3_single.windows[0].layout.rows == r3.layout.rows &&
                         wc3_single.windows[0].cond_video == r3.cond_video &&
                         wc3_single.windows[0].cond_audio == r3.cond_audio,
                     "pack_windows single-window K=3 matches pack() bit-for-bit");

      auto fit_up_to = [](int max_t, std::size_t per_t_bytes) -> engine::WindowFitFn {
        return [=](int win_t) -> engine::WindowFit {
          return {win_t <= max_t, std::size_t(win_t) * per_t_bytes};
        };
      };
      const engine::WindowPlan est_silent_guide =
          engine::plan_windows(72, 405, 0, 0, 0, fit_up_to(27, std::size_t(256) << 20));
      check::require(est_silent_guide.is_windowed() && est_silent_guide.auto_windowed &&
                         est_silent_guide.est_single_pass_bytes == std::size_t(72) * (std::size_t(256) << 20),
                     "plan_windows uses WindowFitFn and reports est_single_pass_bytes");
      std::printf("multi-video pack: 3 mixed-res guides + standalone audio, exact RoPE/cond order, windowed parity ok\n");
    }

    {
      check::require(engine::snap_window_tokens(39) == 12, "39f -> 12 tok");
      check::require(engine::snap_window_tokens(73) == 22, "73f -> 22 tok");
      check::require(engine::snap_window_tokens(90) == 27, "90f -> 27 tok");
      check::require(engine::snap_window_tokens(124) == 37, "124f -> 37 tok");
      check::require(engine::snap_window_tokens(141) == 42, "141f -> 42 tok");
      check::require(engine::window_pixel_frames(42) == 141 && engine::window_audio_ticks(42) == 235, "W=42 AV-exact");
      check::require(engine::window_pixel_frames(27) == 90 && engine::window_audio_ticks(27) == 150, "W=27 AV-exact");

      auto fit_max = [](int max_t) -> engine::WindowFitFn {
        return [max_t](int win_t) -> engine::WindowFit {
          return {win_t <= max_t, std::size_t(win_t) * (std::size_t(128) << 20)};
        };
      };
      check::require(!engine::plan_windows(22, 122, 121, 0, 0, fit_max(120)).is_windowed(), "3s 24GB bypass");
      check::require(!engine::plan_windows(72, 405, 404, 0, 0, fit_max(120)).is_windowed(), "10.1s 24GB bypass");
      check::require(!engine::plan_windows(107, 604, 603, 0, 0, fit_max(120)).is_windowed(), "15.1s 24GB bypass");
      check::require(!engine::plan_windows(22, 122, 121, 0, 0, fit_max(22)).is_windowed(), "3s 8GB bypass");

      const engine::WindowPlan p12 = engine::plan_windows(72, 405, 404, 0, 0, fit_max(27));
      check::require(p12.is_windowed() && p12.auto_windowed && p12.window_t == 27 && p12.stride_t == 15 && p12.overlap_t == 12,
                     "10.1s 12GB -> W=27 S=15 O=12");
      const engine::WindowPlan p8 = engine::plan_windows(72, 405, 404, 0, 0, fit_max(22));
      check::require(p8.is_windowed() && p8.auto_windowed && p8.window_t == 22 && p8.stride_t == 15 && p8.overlap_t == 7,
                     "10.1s 8GB -> W=22 S=15 O=7");

      for (const auto& [tot_t, tot_a, tot_ra, want_wins] : std::array<std::array<int, 4>, 2>{
               {{202, 1142, 1141, 7}, {422, 2388, 2387, 14}}}) {
        const engine::WindowPlan pl = engine::plan_windows(tot_t, tot_a, tot_ra, 0, 0, fit_max(42));
        check::require(pl.is_windowed() && pl.auto_windowed && pl.window_t == 42 && pl.stride_t == 30 && pl.overlap_t == 12,
                       "long video 24GB -> W=42 S=30 O=12");
        check::require(int(pl.windows.size()) == want_wins, "expected window count");
        std::vector<float> cov_v(tot_t, 0.f), cov_a(tot_a, 0.f);
        for (std::size_t wi = 0; wi < pl.windows.size(); ++wi) {
          const engine::Window& w = pl.windows[wi];
          check::require(w.video_begin % 5 == 0 && w.video_len % 5 == 2, "5-token phase alignment invariant");
          check::require(w.audio_len == 235 && w.ref_audio_len == 235, "constant AV-exact audio length");
          if (wi + 1 < pl.windows.size())
            check::require(w.audio_begin == int(wi) * 170, "exact 170-tick audio stride for S=30");
          for (int j = 0; j < w.video_len; ++j) cov_v[w.video_begin + j] += w.video_weights[j];
          for (int j = 0; j < w.audio_len; ++j) cov_a[w.audio_begin + j] += w.audio_weights[j];
        }
        check::require(pl.windows.front().video_weights.front() == 1.f, "first window clamped at t=0");
        check::require(pl.windows.back().video_weights.back() == 1.f, "last window clamped at t=T-1");
        for (int t = 0; t < tot_t; ++t) check::require(cov_v[t] > 0.f, "every video token covered");
        for (int a = 0; a < tot_a; ++a) check::require(cov_a[a] > 0.f, "every audio tick covered");
      }

      const engine::WindowPlan p2 = engine::plan_windows(42, 235, 0, 90, 0);
      const engine::WindowPlan p3 = engine::plan_windows(57, 320, 0, 90, 0);
      check::require(p2.windows.size() == 2 && p3.windows.size() == 3, "2-window and 3-window plans");
      const auto plain_split = engine::split_prompt_for_windows("Plain unsplit prompt without delimiters", p2);
      check::require(plain_split.texts.empty() && plain_split.beat_count == 0 && !plain_split.had_separator,
                     "plain prompt returns empty (shared prompt fast path)");
      const auto pipe_split = engine::split_prompt_for_windows("Window one action | Window two action", p2);
      check::require(pipe_split.had_separator && pipe_split.beat_count == 2 && pipe_split.texts.size() == 2 &&
                         pipe_split.texts[0] == "Window one action" && pipe_split.texts[1] == "Window two action",
                     "single-line pipe-delimited prompt splits 1:1 across windows");
      check::require(!engine::split_prompt_for_windows("Window one action | Window two action", p2, false).had_separator,
                     "single-line pipe is disabled when allow_single_pipe=false");
      const auto dbl_split = engine::split_prompt_for_windows("Line1\nWin one || Line2\nWin two", p2, false);
      check::require(dbl_split.had_separator && dbl_split.beat_count == 2 && dbl_split.texts.size() == 2 &&
                         dbl_split.texts[0] == "Line1\nWin one" && dbl_split.texts[1] == "Line2\nWin two",
                     "space-padded double-pipe splits multiline prompts cleanly");
      const auto nl_split = engine::split_prompt_for_windows("Line1\nWin one\n\n||\n\nLine2\nWin two", p2, false);
      check::require(nl_split.had_separator && nl_split.beat_count == 2 && nl_split.texts.size() == 2 &&
                         nl_split.texts[0] == "Line1\nWin one" && nl_split.texts[1] == "Line2\nWin two",
                     "newline-surrounded || splits multiline prompts cleanly");
      const auto crlf_split = engine::split_prompt_for_windows("Win one\r\n||\r\nWin two", p2, false);
      check::require(crlf_split.had_separator && crlf_split.beat_count == 2 && crlf_split.texts.size() == 2 &&
                         crlf_split.texts[0] == "Win one" && crlf_split.texts[1] == "Win two",
                     "CRLF-surrounded || splits cleanly");
      const auto bracket_split =
          engine::split_prompt_for_windows("[ref | beat 1]\nLine 1\n\n||\n\n[ref | beat 3]\nLine 2", p2);
      check::require(bracket_split.had_separator && bracket_split.beat_count == 2 && bracket_split.texts.size() == 2 &&
                         bracket_split.texts[0] == "[ref | beat 1]\nLine 1" &&
                         bracket_split.texts[1] == "[ref | beat 3]\nLine 2",
                     "multiline prompt with [ref | beat 3] splits on || only, never single |");
      const auto too_many = engine::split_prompt_for_windows("Beat A\n\n||\n\nBeat B\n\n||\n\nBeat C", p2);
      check::require(too_many.had_separator && too_many.beat_count == 3 && too_many.texts.size() == 2 &&
                         too_many.texts[0] == "Beat A" && too_many.texts[1] == "Beat B",
                     "excess beats report beat_count > windows and drop trailing beat");
      const auto too_few = engine::split_prompt_for_windows("Beat A\n\n||\n\nBeat B", p3);
      check::require(too_few.had_separator && too_few.beat_count == 2 && too_few.texts.size() == 3 &&
                         too_few.texts[0] == "Beat A" && too_few.texts[1] == "Beat B" && too_few.texts[2] == "Beat B",
                     "fewer beats report beat_count < windows and repeat last beat");
      const auto bare_dbl = engine::split_prompt_for_windows("Beat A||Beat B", p2);
      check::require(!bare_dbl.had_separator && bare_dbl.texts.empty(),
                     "bare || without whitespace does not split");
      const auto one_beat = engine::split_prompt_for_windows("Beat A\n||\n   ", p2);
      check::require(one_beat.had_separator && one_beat.beat_count == 1 && one_beat.texts.empty(),
                     "separator with only 1 non-empty beat reports had_separator and empty texts");
      check::require(engine::split_prompt_for_windows("Line1\n(at 0.5 s) A | B\n(at 4.0 s) C", p2).texts.empty(),
                     "multiline prompt without || is never silently rewritten");

      const int long_f = 175, long_t = 52;
      tela_inputs lin = inputs;
      lin.guide_frames = long_f;
      lin.frames = long_f;
      lin.audio_samples = int(std::nearbyint(double(long_f) / 24.0 * lin.audio_rate));
      const engine::Geometry lg = engine::geometry(lin, settings);
      check::require(lg.video_t == long_t, "175f -> 52 latent tokens");

      engine::Encoded lenc = encoded;
      lenc.guides[0].t = long_t;
      lenc.guides[0].latent.resize(std::size_t(24) * long_t * lenc.guides[0].h * lenc.guides[0].w);
      for (std::size_t i = 0; i < lenc.guides[0].latent.size(); ++i) lenc.guides[0].latent[i] = float(int(i % 73) - 36) * 0.03f;
      lenc.sound.guide_refs[0] = {std::vector<float>(std::size_t(32) * 2 * lg.guides[0].audio.reference_t, 0.1f),
                                  lg.guides[0].audio.reference_t};
      lenc.sound.target = {std::vector<float>(std::size_t(32) * 2 * lg.audio_t, 0.2f), lg.audio_t};

      const engine::WindowPlan lplan = engine::plan_windows(lg.video_t, lg.audio_t, lg.guides[0].audio.reference_t, 90, 39);
      check::require(lplan.is_windowed() && lplan.window_t == 27 && lplan.windows.size() == 3, "52 tok w/ W=27 -> 3 windows");

      const engine::WindowPackContext local_ctx = engine::pack_windows(lenc, lin, settings, lplan, false);
      const engine::WindowPackContext global_ctx = engine::pack_windows(lenc, lin, settings, lplan, true);
      check::require(local_ctx.windows.size() == 3 && global_ctx.windows.size() == 3, "3 packed windows");

      for (std::size_t wi = 1; wi < 3; ++wi) {
        check::require(local_ctx.windows[wi].layout.rows == local_ctx.windows[0].layout.rows, "constant rows (local)");
        check::require(local_ctx.windows[wi].layout.positions == local_ctx.windows[0].layout.positions,
                       "local RoPE positions identical across all windows");
        check::require(global_ctx.windows[wi].layout.rows == global_ctx.windows[0].layout.rows, "constant rows (global)");
      }

      auto seg_t0 = [](const layout::Layout& lay, Kind k, int local_t, int spatial_cells) {
        for (const layout::Segment& seg : lay.segments) {
          if (seg.kind == k && (k != Kind::ref_img || seg.t > 1)) {
            const int cr = seg.begin + local_t * spatial_cells;
            return lay.positions[std::size_t(lay.engine_row[cr]) * 3];
          }
        }
        return -1.0;
      };
      const int tgt_cells = (lg.height / 32) * (lg.width / 32);
      const int gde_cells = (lenc.guides[0].h / 2) * (lenc.guides[0].w / 2);
      const double w0_t15 = seg_t0(global_ctx.windows[0].layout, Kind::video, 15, tgt_cells);
      const double w1_t0 = seg_t0(global_ctx.windows[1].layout, Kind::video, 0, tgt_cells);
      check::require(std::abs(w0_t15 - w1_t0) < 1e-9, "global RoPE overlap temporal coordinate must match");
      const double dt0 = seg_t0(global_ctx.windows[0].layout, Kind::video, 0, tgt_cells) -
                         seg_t0(global_ctx.windows[0].layout, Kind::ref_img, 0, gde_cells);
      const double dt1 = seg_t0(global_ctx.windows[1].layout, Kind::video, 0, tgt_cells) -
                         seg_t0(global_ctx.windows[1].layout, Kind::ref_img, 0, gde_cells);
      check::require(std::abs(dt0 - dt1) < 1e-9, "global RoPE delta-t(target, guide) must stay invariant");

      const std::size_t sheet_floats = std::size_t((lenc.sheet.h / 2) * (lenc.sheet.w / 2)) * 96;
      const std::size_t frame_floats = std::size_t(gde_cells) * 96;
      check::require(std::memcmp(local_ctx.windows[0].cond_video.data() + sheet_floats + 15 * frame_floats,
                                 local_ctx.windows[1].cond_video.data() + sheet_floats,
                                 12 * frame_floats * sizeof(float)) == 0,
                     "overlap augmented guide rows must be bit-identical");
      {
        tela_inputs cfg_in = lin;
        cfg_in.cfg_scale = 2.0f;
        check::require(check::error_of([&] { (void)engine::pack_windows(lenc, cfg_in, settings, lplan, false); })
                           .find("cfg") != std::string::npos,
                       "pack_windows rejects cfg_scale > 1");
        engine::Encoded sparse_enc = lenc;
        sparse_enc.guides[0].keep.assign(std::size_t(long_t) * gde_cells, 1);
        sparse_enc.guides[0].keep[0] = 0;
        check::require(check::error_of([&] { (void)engine::pack_windows(sparse_enc, lin, settings, lplan, false); })
                           .find("guide") != std::string::npos,
                       "pack_windows rejects non-uniform sparse guide dropping");
      }
      std::printf("context windows: grid snapping, 8/12/24GB presets, pyramid weights, local & global RoPE ok\n");
    }

    {
      engine::PackSettings aw_settings = settings;
      aw_settings.audio_mode = engine::AudioMode::forced;
      aw_settings.audio_window = {300, 800};
      const model::Request aw_req = engine::pack(encoded, inputs, aw_settings);
      const int lanes = model::audio_in * model::audio_streams;
      check::require(aw_req.audio_t == 122 && aw_req.mask_audio.size() == std::size_t(lanes) * 122,
                     "audio-window pack mask_audio shape");
      const bool all_zero =
          std::all_of(aw_req.mask_audio.begin(), aw_req.mask_audio.end(), [](float v) { return v == 0.f; });
      check::require(!all_zero, "audio-window leaves audio_forced false so audio head runs");
      for (int c = 0; c < lanes; ++c) {
        for (int t = 0; t < aw_req.audio_t; ++t) {
          const float want = (t >= 12 && t < 32) ? 0.f : 1.f;
          check::require(aw_req.mask_audio[std::size_t(c) * aw_req.audio_t + t] == want,
                         "audio-window lane-major mask_audio layout");
        }
      }
      engine::PackSettings gen_aw = aw_settings;
      gen_aw.audio_mode = engine::AudioMode::generate;
      check::require(check::error_of([&] { (void)engine::pack(encoded, inputs, gen_aw); }).find("forced audio") !=
                         std::string::npos,
                     "pack rejects audio-window without forced audio");
      engine::PackSettings past_aw = aw_settings;
      past_aw.audio_window = {3100, 3500};
      check::require(check::error_of([&] { (void)engine::pack(encoded, inputs, past_aw); }).find("output duration") !=
                         std::string::npos,
                     "pack rejects audio-window starting past output duration");

      model::Request base_win;
      base_win.video_t = 32;
      base_win.video_h = 4;
      base_win.video_w = 4;
      base_win.audio_t = 200;
      base_win.sigmas = {1.f, 0.5f, 0.f};
      base_win.shift_video = 12.f;
      base_win.shift_audio = 3.f;
      base_win.audio_scale = 4.f;
      const std::size_t base_af = std::size_t(lanes) * base_win.audio_t;
      base_win.clean_audio.resize(base_af);
      base_win.mask_audio.assign(base_af, 1.f);
      for (int c = 0; c < lanes; ++c) {
        for (int t = 0; t < base_win.audio_t; ++t) {
          base_win.clean_audio[std::size_t(c) * base_win.audio_t + t] = float(c * 1000 + t);
          if (t >= 50 && t < 110) base_win.mask_audio[std::size_t(c) * base_win.audio_t + t] = 0.f;
        }
      }
      auto make_win = [&](int a_beg, int a_len, model::PinSpan pin_a = {}) {
        model::ContextWindow w;
        w.video_begin = 0;
        w.video_len = 12;
        w.audio_begin = a_beg;
        w.audio_len = a_len;
        w.pin_audio = pin_a;
        w.layout = aw_req.layout;
        return w;
      };
      auto check_win_slice = [&](const model::ContextWindow& w, const char* label) {
        const model::Request wr = model::make_window_request(base_win, w);
        check::require(wr.mask_audio.size() == std::size_t(lanes) * w.audio_len &&
                           wr.clean_audio.size() == std::size_t(lanes) * w.audio_len,
                       std::string(label) + ": sliced audio buffer size");
        for (int c = 0; c < lanes; ++c) {
          for (int t = 0; t < w.audio_len; ++t) {
            const int global_t = w.audio_begin + t;
            const bool in_lock = global_t >= 50 && global_t < 110;
            const bool in_pin = !w.pin_audio.empty() && t >= w.pin_audio.begin && t < w.pin_audio.end;
            const float want_m = (in_lock || in_pin) ? 0.f : 1.f;
            const float got_m = wr.mask_audio[std::size_t(c) * w.audio_len + t];
            check::require(got_m == want_m, std::string(label) + ": mask_audio mismatch");
            const float got_c = wr.clean_audio[std::size_t(c) * w.audio_len + t];
            check::require(got_c == float(c * 1000 + global_t), std::string(label) + ": clean_audio mismatch");
          }
        }
      };
      const std::vector<model::ContextWindow> probe_wins = {
          make_win(0, 40),
          make_win(30, 50),
          make_win(55, 40),
          make_win(90, 50),
          make_win(140, 60),
          make_win(30, 50, {0, 10}),
          make_win(90, 50, {0, 15}),
      };
      check_win_slice(probe_wins[0], "window before lock");
      check_win_slice(probe_wins[1], "window overlapping lock start");
      check_win_slice(probe_wins[2], "window inside lock");
      check_win_slice(probe_wins[3], "window overlapping lock end");
      check_win_slice(probe_wins[4], "window after lock");
      check_win_slice(probe_wins[5], "window overlapping lock start + carry pin");
      check_win_slice(probe_wins[6], "window overlapping lock end + carry pin");

      const std::vector<model::ContextWindow> uniform_wins = {
          make_win(0, 50), make_win(30, 50, {0, 10}), make_win(60, 50, {0, 10}), make_win(150, 50, {0, 10}),
      };
      const model::Request tmpl = model::make_window_request(base_win, uniform_wins, 1);
      check::require(!tmpl.mask_audio.empty() && tmpl.min_timesteps >= 3,
                     "make_window_request keeps mask_audio allocated and sizes modulation for partial audio windows");

      constexpr int k_rate = 32000;
      constexpr int k_out_frames = 32000;
      std::vector<float> base_gen(std::size_t(k_out_frames) * 2);
      for (int i = 0; i < k_out_frames; ++i) {
        base_gen[2 * std::size_t(i)] = 0.25f * std::sin(2.0f * 3.14159265f * 130.0f * float(i) / float(k_rate));
        base_gen[2 * std::size_t(i) + 1] = -0.25f * std::cos(2.0f * 3.14159265f * 190.0f * float(i) / float(k_rate));
      }
      auto check_untouched = [&](const std::vector<float>& out, int first_f, int last_f, const char* label) {
        for (int i = 0; i < k_out_frames; ++i) {
          if (i >= first_f && i < last_f) continue;
          check::require(out[2 * std::size_t(i)] == base_gen[2 * std::size_t(i)] &&
                             out[2 * std::size_t(i) + 1] == base_gen[2 * std::size_t(i) + 1],
                         std::string(label) + ": samples outside window were modified");
        }
      };

      std::vector<float> src_32k_st(std::size_t(k_out_frames) * 2);
      std::vector<float> src_32k_mono(k_out_frames);
      for (int i = 0; i < k_out_frames; ++i) {
        const float l = 0.8f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_rate));
        const float r = 0.6f * std::sin(2.0f * 3.14159265f * 660.0f * float(i) / float(k_rate));
        src_32k_st[2 * std::size_t(i)] = l;
        src_32k_st[2 * std::size_t(i) + 1] = r;
        src_32k_mono[i] = l;
      }
      {
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_32k_st.data(), k_out_frames, k_rate, 2};
        engine::splice_audio_window(out, k_rate, ref, k_out_frames, {300, 800});
        const int f0 = 9600, f1 = 25600;
        check_untouched(out, f0, f1, "32k stereo");
        for (int i = f0; i < f1; ++i) {
          check::require(out[2 * std::size_t(i)] == src_32k_st[2 * std::size_t(i)] &&
                             out[2 * std::size_t(i) + 1] == src_32k_st[2 * std::size_t(i) + 1],
                         "32k stereo splice must be bit-exact");
        }
      }
      {
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_32k_mono.data(), k_out_frames, k_rate, 1};
        engine::splice_audio_window(out, k_rate, ref, k_out_frames, {300, 800});
        const int f0 = 9600, f1 = 25600;
        check_untouched(out, f0, f1, "32k mono");
        for (int i = f0; i < f1; ++i) {
          check::require(out[2 * std::size_t(i)] == src_32k_mono[i] &&
                             out[2 * std::size_t(i) + 1] == src_32k_mono[i],
                         "32k mono splice must duplicate bit-exact to L/R");
        }
      }
      {
        constexpr int k_rate48 = 48000;
        std::vector<float> src_48k_mono(k_rate48);
        for (int i = 0; i < k_rate48; ++i)
          src_48k_mono[i] = 0.8f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_rate48));
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_48k_mono.data(), k_rate48, k_rate48, 1};
        engine::splice_audio_window(out, k_rate, ref, k_rate48, {300, 800});
        const int f0 = 9600, f1 = 25600;
        check_untouched(out, f0, f1, "48k mono");
        std::vector<float> got_l, got_r, want;
        for (int i = f0; i < f1; ++i) {
          got_l.push_back(out[2 * std::size_t(i)]);
          got_r.push_back(out[2 * std::size_t(i) + 1]);
          want.push_back(0.8f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_rate)));
        }
        check::require(same(got_l, got_r), "48k mono resample must match L and R");
        check::require(correlation(got_l, want) > 0.9999, "48k mono resampled splice correlation > 0.9999");
      }
      {
        constexpr int k_rate44 = 44100;
        std::vector<float> src_44k_st(std::size_t(k_rate44) * 2);
        for (int i = 0; i < k_rate44; ++i) {
          src_44k_st[2 * std::size_t(i)] = 0.8f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_rate44));
          src_44k_st[2 * std::size_t(i) + 1] =
              0.6f * std::sin(2.0f * 3.14159265f * 660.0f * float(i) / float(k_rate44));
        }
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_44k_st.data(), k_rate44, k_rate44, 2};
        engine::splice_audio_window(out, k_rate, ref, k_rate44, {250, 750});
        const int f0 = 8000, f1 = 24000;
        check_untouched(out, f0, f1, "44.1k stereo");
        std::vector<float> got_l, got_r, want_l, want_r;
        for (int i = f0; i < f1; ++i) {
          got_l.push_back(out[2 * std::size_t(i)]);
          got_r.push_back(out[2 * std::size_t(i) + 1]);
          want_l.push_back(0.8f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_rate)));
          want_r.push_back(0.6f * std::sin(2.0f * 3.14159265f * 660.0f * float(i) / float(k_rate)));
        }
        check::require(correlation(got_l, want_l) > 0.9999 && correlation(got_r, want_r) > 0.9999,
                       "44.1k stereo resampled splice correlation > 0.9999 on both channels");
      }
      {
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_32k_st.data(), k_out_frames, k_rate, 2};
        engine::splice_audio_window(out, k_rate, ref, k_out_frames, {800, 5000});
        check_untouched(out, 25600, k_out_frames, "clamped end_ms");
        for (int i = 25600; i < k_out_frames; ++i) {
          check::require(out[2 * std::size_t(i)] == src_32k_st[2 * std::size_t(i)] &&
                             out[2 * std::size_t(i) + 1] == src_32k_st[2 * std::size_t(i) + 1],
                         "clamped end_ms overwrites to end of track");
        }
      }
      {
        std::vector<float> out = base_gen;
        const tela_audio_ref ref{src_32k_st.data(), k_out_frames, k_rate, 2};
        check::require(check::error_of([&] { engine::splice_audio_window(out, k_rate, ref, k_out_frames, {1000, 1500}); })
                               .find("output duration") != std::string::npos,
                       "splice_audio_window rejects start_ms >= output duration");
        check::require(check::error_of([&] { engine::splice_audio_window(out, k_rate, ref, 16000, {600, 900}); })
                               .find("input audio duration") != std::string::npos,
                       "splice_audio_window rejects start_ms >= input audio duration");
        const tela_audio_ref bad_ch{src_32k_st.data(), k_out_frames, k_rate, 3};
        check::require(check::error_of([&] { engine::splice_audio_window(out, k_rate, bad_ch, k_out_frames, {300, 800}); })
                               .find("channel") != std::string::npos,
                       "splice_audio_window rejects unsupported channel count");
      }
      std::printf("audio-window: pack mask, windowed slicing, and PCM resample splice ok\n");
    }

    {
      engine::PackSettings ts;
      ts.megapixels = 0.5, ts.audio_mode = engine::AudioMode::none, ts.knots = {1.f, 0.8f, 0.f}, ts.dial_shift = {0.5f, -1.25f, 2.f};
      const std::vector<std::uint8_t> dummy(128 * 128 * 3, 0);
      const tela_picture sheet{dummy.data(), 128, 128, 0.0, 0};
      tela_inputs in{};
      in.sheets = &sheet, in.sheet_count = 1, in.width = 256, in.height = 256, in.frames = 1, in.seed = 42;
      const engine::Geometry g = engine::geometry(in, ts);
      engine::Encoded e;
      e.prompt.tags.assign(8, 1), e.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.125f));
      const int sh = g.sheets[0].height / 16, sw = g.sheets[0].width / 16;
      e.sheets = {{std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw}};
      const model::Request r = engine::pack(e, in, ts);
      const model::ContextWindow win{.layout = r.layout, .video_len = r.video_t, .audio_len = r.audio_t};
      check::require(r.dial_shift == ts.dial_shift && model::make_window_request(r, win).dial_shift == ts.dial_shift,
                     "pack and make_window_request propagate dial_shift");
      ts.dial_shift.clear();
      check::require(engine::pack(e, in, ts).dial_shift.empty(), "empty dial_shift stays empty");
    }

    {
      engine::PackSettings lv;
      lv.megapixels = 0.5, lv.audio_mode = engine::AudioMode::generate, lv.is_lock_video = true;
      lv.knots = {1.f, 0.5f, 0.f};
      tela_inputs in{};
      in.width = 256, in.height = 256, in.frames = 22, in.seed = 7;
      const engine::Geometry g = engine::geometry(in, lv);
      engine::Encoded e;
      e.prompt.tags.assign(8, 1), e.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f));
      const int vt = g.video_t, vh = g.height / 16, vw = g.width / 16;
      e.canvas.t = vt, e.canvas.h = vh, e.canvas.w = vw;
      e.canvas.latent.assign(std::size_t(24) * vt * vh * vw, 0.35f);
      const model::Request r_lv = engine::pack(e, in, lv);
      check::require(r_lv.mask_video.size() == e.canvas.latent.size() &&
                         std::all_of(r_lv.mask_video.begin(), r_lv.mask_video.end(), [](float m) { return m == 0.f; }),
                     "lock_video packs all-zero mask_video");
      check::require(!r_lv.diff_diffusion, "lock_video forces diff_diffusion off");
      check::require(r_lv.clean_video == e.canvas.latent, "lock_video preserves clean_video from canvas");
      check::require(r_lv.mask_audio.empty(), "lock_video with audio=generate leaves mask_audio open");

      lv.audio_mode = engine::AudioMode::forced;
      lv.audio_window = {100, 400};
      float dummy_pcm[2] = {};
      in.audio = dummy_pcm, in.audio_samples = 32000, in.audio_rate = 32000, in.audio_channels = 2;
      const engine::Geometry g_win = engine::geometry(in, lv);
      e.sound.target = {std::vector<float>(std::size_t(64) * g_win.audio_t, 0.2f), g_win.audio_t};
      const int rt = g_win.forced_audio().reference_t;
      e.sound.standalone_refs = {{std::vector<float>(std::size_t(64) * rt, 0.2f), rt}};
      const model::Request r_win = engine::pack(e, in, lv);
      check::require(r_win.mask_video.size() == e.canvas.latent.size() &&
                         std::all_of(r_win.mask_video.begin(), r_win.mask_video.end(), [](float m) { return m == 0.f; }),
                     "lock_video + audio_window keeps mask_video all-zero");
      const bool has_zero_a = std::any_of(r_win.mask_audio.begin(), r_win.mask_audio.end(), [](float m) { return m == 0.f; });
      const bool has_one_a = std::any_of(r_win.mask_audio.begin(), r_win.mask_audio.end(), [](float m) { return m == 1.f; });
      check::require(has_zero_a && has_one_a, "lock_video + audio_window preserves partial mask_audio");
    }

    {
      check::require(engine::snap_guide_frames(1) == 1 && engine::snap_guide_frames(4) == 1 &&
                         engine::snap_guide_frames(5) == 5 && engine::snap_guide_frames(21) == 5 &&
                         engine::snap_guide_frames(22) == 22 && engine::snap_guide_frames(39) == 39 &&
                         engine::snap_guide_frames(45) == 39,
                     "snap_guide_frames enforces 1 or 5 + 17k");
      check::require(engine::resolve_guide_frame_index(0, 192, 39) == 0 &&
                         engine::resolve_guide_frame_index(-39, 192, 39) == 153,
                     "resolve_guide_frame_index handles positive and negative offsets");
      check::require(!check::error_of([] { (void)engine::resolve_guide_frame_index(170, 192, 39); }).empty(),
                     "out-of-bounds guide frame index throws");
      engine::validate_mask_bridge_span(0, 39, 192, true);
      engine::validate_mask_bridge_span(153, 39, 192, true);
      check::require(!check::error_of([] { engine::validate_mask_bridge_span(0, 22, 192, true); }).empty(),
                     "mask bridge with audio rejects non-(39+51k) length");
      check::require(check::error_of([] { engine::validate_mask_bridge_span(7, 30, 192, false); })
                             .find("1 or 5+17k") != std::string::npos,
                     "the locked-length hint names the 1 or 5+17k grid instead of 'arbitrary lengths'");
      check::require(!check::error_of([] { engine::validate_mask_bridge_span(7, 22, 192, false); }).empty(),
                     "mask bridge rejects phase-shifted video offset");

      engine::PackSettings s;
      s.megapixels = 0.25, s.audio_mode = engine::AudioMode::generate, s.knots = {1.f, 0.5f, 0.f};
      s.keyframe_until = 0.7f;
      tela_inputs in{};
      in.width = 128, in.height = 128, in.frames = 192, in.seed = 11;
      const engine::Geometry g = engine::geometry(in, s);
      engine::Encoded e;
      e.prompt.tags.assign(8, 1), e.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f));
      const int vh = g.height / 16, vw = g.width / 16;
      const int cond_t = engine::latent_frames(22);
      const int cond_at = 36;
      engine::Keyframe cond_kf{};
      cond_kf.frame_index = -22, cond_kf.t = cond_t, cond_kf.h = vh, cond_kf.w = vw;
      cond_kf.latent.assign(std::size_t(24) * cond_t * vh * vw, 0.2f);
      cond_kf.audio_t = cond_at;
      cond_kf.audio_latent.assign(std::size_t(64) * cond_at, 0.1f);
      e.keyframes = {cond_kf};
      const model::Request rc = engine::pack(e, in, s);
      const bool has_cond_a = std::any_of(rc.layout.segments.begin(), rc.layout.segments.end(),
                                          [](const layout::Segment& seg) { return seg.kind == layout::Kind::cond_audio; });
      check::require(has_cond_a && rc.cond_audio_no_kf_rows == 2 * cond_at,
                     "cond guide clip emits Kind::cond_audio and tracks cond_audio_no_kf_rows");

      s.keyframe_until = 0.f;
      const int br_t = engine::latent_frames(39);
      const int br_at = 65;
      engine::Keyframe start_kf{}, end_kf{};
      start_kf.frame_index = 0, start_kf.t = br_t, start_kf.h = vh, start_kf.w = vw, start_kf.is_mask_bridge = true;
      start_kf.latent.assign(std::size_t(24) * br_t * vh * vw, 0.4f);
      start_kf.audio_t = br_at, start_kf.audio_latent.assign(std::size_t(64) * br_at, 0.3f);
      end_kf = start_kf;
      end_kf.frame_index = -39;
      e.keyframes = {start_kf, end_kf};
      const model::Request rm = engine::pack(e, in, s);
      const bool has_v0 = std::any_of(rm.mask_video.begin(), rm.mask_video.end(), [](float m) { return m == 0.f; });
      const bool has_v1 = std::any_of(rm.mask_video.begin(), rm.mask_video.end(), [](float m) { return m == 1.f; });
      const bool has_a0 = std::any_of(rm.mask_audio.begin(), rm.mask_audio.end(), [](float m) { return m == 0.f; });
      const bool has_a1 = std::any_of(rm.mask_audio.begin(), rm.mask_audio.end(), [](float m) { return m == 1.f; });
      check::require(has_v0 && has_v1 && has_a0 && has_a1,
                     "two-ended 39f+39f mask bridge locks start/end video+audio spans and leaves middle open");

      check::require(check::error_of([&] { engine::validate_mask_bridge_span(17, 39, 141, true); }).find("51") !=
                         std::string::npos,
                     "locked --extend with audio rejects start offset not divisible by 51");
      {
        engine::Encoded bad_t = e;
        bad_t.keyframes = {start_kf};
        bad_t.keyframes[0].t = 6;
        bad_t.keyframes[0].latent.assign(std::size_t(24) * 6 * vh * vw, 0.1f);
        check::require(check::error_of([&] { (void)engine::pack(bad_t, in, s); }).find("5k + 2") != std::string::npos,
                       "check_pieces rejects invalid keyframe latent length 6");

        engine::Encoded bad_a = e;
        bad_a.keyframes = {start_kf};
        bad_a.keyframes[0].audio_latent.pop_back();
        check::require(check::error_of([&] { (void)engine::pack(bad_a, in, s); }).find("audio latent shape") !=
                           std::string::npos,
                       "check_pieces rejects mismatched keyframe audio_latent size");

        engine::Encoded ov = e;
        engine::Keyframe ov2 = start_kf;
        ov2.frame_index = 17;
        ov2.audio_t = 0;
        ov2.audio_latent.clear();
        ov.keyframes = {start_kf, ov2};
        check::require(check::error_of([&] { (void)engine::pack(ov, in, s); }).find("overlaps") != std::string::npos,
                       "check_pieces rejects overlapping locked --extend spans");
      }

      {
        engine::PackSettings none_ps = s;
        none_ps.audio_mode = engine::AudioMode::none;
        none_ps.denoise = 0.6f;
        engine::Encoded none_e = e;
        none_e.keyframes = {start_kf};
        const model::Request rn = engine::pack(none_e, in, none_ps);
        const bool has_v0 = std::any_of(rn.mask_video.begin(), rn.mask_video.end(), [](float m) { return m == 0.f; });
        check::require(has_v0 && rn.mask_audio.empty() && rn.sigmas.front() < none_ps.knots.front(),
                       "--audio none with locked --extend skips AudioVAE and denoise < 1 still stamps the bridge");

        tela_inputs win_in = in;
        win_in.frames = 192;
        const engine::Geometry wg = engine::geometry(win_in, s);
        const engine::WindowPlan wplan = engine::plan_windows(wg.video_t, wg.audio_t, 0, 90, 39);
        check::require(wplan.is_windowed() && wplan.windows.size() >= 2, "windowed plan for --extend tests");
        const engine::WindowPackContext wm = engine::pack_windows(e, win_in, s, wplan, false);
        check::require(!wm.base_request.mask_video.empty() && !wm.base_request.mask_audio.empty() &&
                           std::any_of(wm.base_request.mask_video.begin(), wm.base_request.mask_video.end(),
                                       [](float m) { return m == 0.f; }),
                       "pack_windows stamps locked --extend clips into base_request");

        engine::PackSettings mask_until = s;
        mask_until.keyframe_until = 0.7f;
        const engine::WindowPackContext wm2 = engine::pack_windows(e, win_in, mask_until, wplan, false);
        check::require(!wm2.base_request.mask_video.empty(),
                       "pack_windows accepts locked --extend with --keyframe-until > 0");

        engine::GuideClipSpec cond_gc{};
        cond_gc.mode = engine::AnchorMode::cond;
        const engine::RenderCompat kf_compat{.keyframe_until = 0.7f,
                                             .guide_clips = std::span<const engine::GuideClipSpec>(&cond_gc, 1)};
        check::require(!check::error_of([&] { engine::check_render_compat(wg, wplan, kf_compat); }).empty(),
                       "check_render_compat rejects --keyframe-until > 0 with --extend ...:soft");

        engine::Encoded ce = e;
        engine::Keyframe cross_kf{};
        cross_kf.frame_index = 34;
        cross_kf.t = engine::latent_frames(39);
        cross_kf.h = vh, cross_kf.w = vw;
        cross_kf.latent.assign(std::size_t(24) * cross_kf.t * vh * vw, 0.2f);
        cross_kf.audio_t = 65;
        cross_kf.audio_latent.assign(std::size_t(64) * 65, 0.1f);
        ce.keyframes = {cross_kf};
        const engine::WindowPackContext wc = engine::pack_windows(ce, win_in, s, wplan, false);
        const layout::Layout& lay1 = wc.windows[1].layout;
        const auto ca_it = std::find_if(lay1.segments.begin(), lay1.segments.end(),
                                        [](const layout::Segment& seg) { return seg.kind == Kind::cond_audio; });
        const auto a_it = std::find_if(lay1.segments.begin(), lay1.segments.end(),
                                       [](const layout::Segment& seg) { return seg.kind == Kind::audio; });
        const auto cv_it = std::find_if(lay1.segments.begin(), lay1.segments.end(),
                                        [](const layout::Segment& seg) { return seg.kind == Kind::cond; });
        check::require(cv_it != lay1.segments.end() && ca_it != lay1.segments.end() && a_it != lay1.segments.end(),
                       "pack_windows slices cond guide clip starting before window 1");
        const double t_a0 = lay1.positions[std::size_t(lay1.engine_row[a_it->begin]) * 3];
        const double t_ca0 = lay1.positions[std::size_t(lay1.engine_row[ca_it->begin]) * 3];
        const double cond_a0 = (5.0 / 3.0) * 34.0;
        const int j0 = std::max(0, int(std::ceil(double(wplan.windows[1].audio_begin) - cond_a0)));
        const double want_t_ca0 = t_a0 + (cond_a0 + double(j0) - double(wplan.windows[1].audio_begin));
        check::require(j0 > 0 && std::abs(t_ca0 - want_t_ca0) < 1e-6,
                       "pack_windows places sliced j0 > 0 cond_audio at exact RoPE tick");
      }
    }

    {
      engine::PackSettings ts;
      ts.megapixels = 0.5;
      ts.audio_mode = engine::AudioMode::none;
      ts.knots = {1.f, 0.8f, 0.f};
      ts.prompt_refs.sheets = {1};
      const std::vector<std::uint8_t> dummy(128 * 128 * 3, 0);
      const tela_picture sheet{dummy.data(), 128, 128, 0.0, 0};
      const tela_picture sheets[3] = {sheet, sheet, sheet};
      tela_inputs in{};
      in.sheets = sheets, in.sheet_count = 3;
      in.width = 256, in.height = 256, in.frames = 1, in.seed = 42;
      const engine::Geometry g = engine::geometry(in, ts);
      check::require(g.sheets.size() == 3 && !g.sheets[0].is_prompt_only && g.sheets[1].is_prompt_only &&
                         !g.sheets[2].is_prompt_only && g.has_any_vae_sheet(),
                     "geometry keeps per-sheet prompt-only flags in ref order");
      engine::PackSettings oob = ts;
      oob.prompt_refs.sheets = {5};
      check::require(check::error_of([&] { (void)engine::geometry(in, oob); }).find("out of range") != std::string::npos,
                     "geometry rejects out-of-range prompt-refs sheet index");
      engine::PackSettings unpinned = ts;
      unpinned.pins = {0, -1, 2};
      tela_inputs pinned_video = in;
      pinned_video.frames = 73;
      const engine::Geometry g_unpinned = engine::geometry(pinned_video, unpinned);
      check::require(g_unpinned.sheets.size() == 3 && g_unpinned.sheets[1].is_prompt_only,
                     "an unpinned :prompt sheet is allowed when --pins leaves that slot at none");
      engine::Encoded e;
      e.prompt.tags.assign(8, 1);
      e.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.125f));
      const int sh = g.sheets[0].height / 16, sw = g.sheets[0].width / 16;
      const std::vector<float> latent(std::size_t(24) * sh * sw, 0.25f);
      e.sheets = {{latent, sh, sw}, {{}, sh, sw}, {latent, sh, sw}};
      const model::Request r = engine::pack(e, in, ts);
      std::vector<const layout::Segment*> refs;
      for (const auto& seg : r.layout.segments)
        if (seg.kind == Kind::ref_img) refs.push_back(&seg);
      check::require(refs.size() == 2, "mixed refs emit exactly two ref_img segments, not three");
      check::require(refs[0]->begin == 8 && refs[0]->end == 8 + sh * sw / 4 &&
                         refs[1]->begin == refs[0]->end && refs[1]->end == refs[1]->begin + sh * sw / 4,
                     "prompt-only sheet consumes no DiT rows or cursor between the two VAE sheets");
      check::require(r.cond_video.size() == std::size_t(2) * (sh / 2) * (sw / 2) * 96,
                     "cond_video holds exactly the two VAE-encoded sheets");

      engine::PackSettings all_ts = ts;
      all_ts.prompt_refs.sheets = {0, 1, 2};
      const engine::Geometry g_all = engine::geometry(in, all_ts);
      check::require(g_all.sheets.size() == 3 && !g_all.has_any_vae_sheet() && g_all.sheets[0].is_prompt_only &&
                         g_all.sheets[2].is_prompt_only,
                     "all prompt-only sheets clear has_any_vae_sheet");
      engine::Encoded e_all;
      e_all.prompt = e.prompt;
      e_all.sheets = {{}, {}, {}};
      const model::Request r_all = engine::pack(e_all, in, all_ts);
      const bool any_ref = std::any_of(r_all.layout.segments.begin(), r_all.layout.segments.end(),
                                       [](const auto& seg) { return seg.kind == Kind::ref_img; });
      check::require(!any_ref && r_all.cond_video.empty(), "all prompt-only sheets emit no reference rows at all");
      tela_inputs pinned_in = in;
      pinned_in.frames = 73;
      engine::PackSettings pins = ts;
      pins.pins = {0, 1, 2};
      check::require(check::error_of([&] { (void)engine::pack(e, pinned_in, pins); }).find(":prompt") != std::string::npos,
                     "--pins rejects a prompt-only sheet");
    }

    {
      std::vector<std::uint8_t> gd(std::size_t(22) * 64 * 64 * 3, 41);
      std::vector<float> pcm(48000 * 2, 0.2f);
      const tela_video plain_guide{gd.data(), 22, 64, 64, 24.f, 0.0, pcm.data(), 48000, 48000, 2, 0};
      tela_inputs in{};
      in.prompt = "prompt-only guide";
      in.guides = &plain_guide, in.guide_count = 1;
      in.width = 128, in.height = 128, in.frames = 22;
      engine::PackSettings forced;
      forced.knots = {1.f, 0.8f, 0.f};
      forced.prompt_refs.guides = {0};
      check::require(forced.audio_mode == engine::AudioMode::forced, "forced audio is the default");
      engine::inpaint::CanvasMedia no_canvas;
      std::vector<float> no_buf;
      tela_inputs eff = in;
      engine::PackSettings auto_audio = forced;
      engine::resolve_render_audio(eff, auto_audio, false, no_buf, no_canvas, 0);
      check::require(auto_audio.audio_mode == engine::AudioMode::generate,
                     "a :prompt guide auto-switches the default forced audio to generate");
      tela_inputs explicit_in = eff;
      engine::PackSettings explicit_forced = forced;
      check::require(check::error_of([&] { engine::resolve_render_audio(explicit_in, explicit_forced, true, no_buf, no_canvas, 0); })
                             .find(":prompt") != std::string::npos,
                     "an explicit --audio forced with a :prompt guide fails fast");

      const engine::Geometry g = engine::geometry(eff, auto_audio);
      check::require(g.guides.size() == 1 && g.guides[0].is_prompt_only && !g.has_any_vae_guide() &&
                         g.guides[0].audio.cut > 0 && g.total_ref_audio_t() == 0 && g.has_any_audio() &&
                         !g.has_any_vae_audio(),
                     "a :prompt guide keeps its prompt soundtrack metadata but contributes no VAE audio rows");
      engine::Encoded e;
      e.prompt.tags.assign(8, 1);
      e.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.125f));
      e.guides = {engine::Guide{}};
      const model::Request r = engine::pack(e, eff, auto_audio);
      const bool any_ref = std::any_of(r.layout.segments.begin(), r.layout.segments.end(),
                                       [](const auto& seg) { return seg.kind == Kind::ref_img || seg.kind == Kind::ref_audio; });
      check::require(!any_ref && r.cond_video.empty() && r.cond_audio.empty(),
                     "a :prompt guide with empty Guide{} emits no ref_img or ref_audio rows");

      engine::PackSettings plain_ps = auto_audio;
      plain_ps.prompt_refs = {};
      const engine::Geometry g_plain = engine::geometry(in, plain_ps);
      const engine::WindowTokenEstimate with_ref = engine::estimate_window_tokens(g_plain, {}, 22);
      const engine::WindowTokenEstimate without = engine::estimate_window_tokens(g, {}, 22);
      check::require(with_ref.ref_video_tokens > without.ref_video_tokens && with_ref.media_tokens > without.media_tokens,
                     "estimate_window_tokens drops the :prompt guide's reference tokens");

      engine::GuideClipSpec gc{};
      gc.max_frames = 39;
      gc.mode = engine::AnchorMode::cond;
      gc.include_audio = true;
      const engine::WindowTokenEstimate with_gc =
          engine::estimate_window_tokens(g_plain, {}, 22, std::span<const engine::GuideClipSpec>(&gc, 1));
      check::require(with_gc.ref_video_tokens > with_ref.ref_video_tokens &&
                         with_gc.media_tokens > with_ref.media_tokens,
                     "estimate_window_tokens counts --extend ...:soft video and audio rows");

      tela_inputs cfg_blank = eff;
      cfg_blank.cfg_scale = 2.0f;
      check::require(check::error_of([&] { (void)engine::pack(e, cfg_blank, auto_audio); }).find("--prompt-neg") !=
                         std::string::npos,
                     "pack internal invariant rejects cfg_scale > 1.0 when encoded prompt_neg is empty");
      cfg_blank.cfg_scale = 1.0f;
      check::require(!engine::pack(e, cfg_blank, auto_audio).has_cfg(),
                     "pack allows empty prompt_neg when cfg_scale == 1.0");
      cfg_blank.cfg_scale = 0.5f;
      check::require(!engine::pack(e, cfg_blank, auto_audio).has_cfg(),
                     "pack allows empty prompt_neg when cfg_scale < 1.0");
    }

    {
      constexpr std::size_t k_gib = std::size_t(1) << 30;
      const auto cost_for = [](int win_t, bool has_cache) -> std::size_t {
        return std::size_t(win_t) * (std::size_t(512) << 20) + (has_cache ? (4u * k_gib) : 0u);
      };

      {
        constexpr std::size_t k_budget = 30u * k_gib;
        int full_calls = 0, bare_calls = 0;
        const engine::WindowPlan wp = engine::plan_windows(
            47, 250, 0, 0, 0,
            [&](int win_t) -> engine::WindowFit {
              ++full_calls;
              const std::size_t b = cost_for(win_t, true);
              return {b <= k_budget, b};
            },
            [&](int win_t) -> engine::WindowFit {
              ++bare_calls;
              const std::size_t b = cost_for(win_t, false);
              return {b <= k_budget, b};
            });
        check::require(!wp.is_windowed() && !wp.auto_windowed && !wp.dropped_step_cache,
                       "single-pass fitting with cache must keep cache and stay single-pass");
        check::require(full_calls == 1 && bare_calls == 0,
                       "single-pass fitting with cache must make exactly 1 fit call and 0 bare calls");
      }

      {
        constexpr std::size_t k_budget = 25u * k_gib;
        int full_calls = 0, bare_calls = 0;
        const engine::WindowPlan wp = engine::plan_windows(
            47, 250, 0, 0, 0,
            [&](int win_t) -> engine::WindowFit {
              ++full_calls;
              const std::size_t b = cost_for(win_t, true);
              return {b <= k_budget, b};
            },
            [&](int win_t) -> engine::WindowFit {
              ++bare_calls;
              const std::size_t b = cost_for(win_t, false);
              return {b <= k_budget, b};
            });
        check::require(!wp.is_windowed() && !wp.auto_windowed && wp.dropped_step_cache,
                       "single-pass fitting only bare must stay single-pass and set dropped_step_cache");
        check::require(full_calls == 1 && bare_calls == 1,
                       "single-pass bare drop must probe full once and bare once");
      }

      {
        constexpr std::size_t k_budget = 19u * k_gib;
        std::vector<int> full_probes, bare_probes;
        const engine::WindowPlan wp_bare = engine::plan_windows(
            47, 250, 0, 0, 0,
            [&](int win_t) -> engine::WindowFit {
              full_probes.push_back(win_t);
              const std::size_t b = cost_for(win_t, true);
              return {b <= k_budget, b};
            },
            [&](int win_t) -> engine::WindowFit {
              bare_probes.push_back(win_t);
              const std::size_t b = cost_for(win_t, false);
              return {b <= k_budget, b};
            });
        const engine::WindowPlan wp_charged = engine::plan_windows(
            47, 250, 0, 0, 0,
            [&](int win_t) -> engine::WindowFit {
              const std::size_t b = cost_for(win_t, true);
              return {b <= k_budget, b};
            });
        check::require(wp_bare.is_windowed() && wp_bare.auto_windowed && !wp_bare.dropped_step_cache,
                       "still-windowed plan must set auto_windowed and keep dropped_step_cache false");
        check::require(wp_bare.window_t == 37 && wp_charged.window_t == 27 && wp_bare.window_t > wp_charged.window_t,
                       "windowed candidate loop must use bare_fit_fn and select larger window_t than cache-charged");
        check::require(full_probes.size() == 1 && full_probes[0] == 47 && !bare_probes.empty() && bare_probes[0] == 47,
                       "fit_fn is probed only at total_video_t while candidate scan uses bare_fit_fn");
      }

      {
        int full_calls = 0, bare_calls = 0;
        const engine::WindowPlan wp_exp = engine::plan_windows(
            47, 250, 0, 73, 22,
            [&](int) -> engine::WindowFit {
              ++full_calls;
              return {false, 0};
            },
            [&](int) -> engine::WindowFit {
              ++bare_calls;
              return {true, 0};
            });
        check::require(wp_exp.is_windowed() && !wp_exp.auto_windowed && !wp_exp.dropped_step_cache &&
                           wp_exp.window_t == 22 && full_calls == 0 && bare_calls == 0,
                       "explicit --window-frames must bypass fit_fn and bare_fit_fn");
      }

      {
        const model::StepCacheCheck clean{.steps = 20, .sampler = model::Sampler::euler};
        check::require(model::liteca_disable_reason(clean) == nullptr, "clean 20-step euler check allows liteca");
        auto check_reason = [&](model::StepCacheCheck c, std::string_view want, const char* what) {
          const char* got = model::liteca_disable_reason(c);
          check::require(got != nullptr && std::string_view(got) == want, what);
        };
        {
          auto c = clean;
          c.steps = 9;
          check_reason(c, "too_few_steps", "steps < 10 disables liteca");
        }
        {
          auto c = clean;
          c.has_spectral = true;
          check_reason(c, "spectral_trace", "spectral disables liteca");
        }
        {
          auto c = clean;
          c.has_keyframe_until = true;
          check_reason(c, "keyframe_until", "keyframe_until disables liteca");
        }
        {
          auto c = clean;
          c.sampler = model::Sampler::res_2s;
          check_reason(c, "multi_stage_sampler", "multi-stage sampler disables liteca");
        }
        {
          auto c = clean;
          c.sampler = model::Sampler::lcm;
          check_reason(c, "stochastic_sampler", "stochastic lcm sampler disables liteca");
          c.sampler = model::Sampler::euler_ancestral;
          check_reason(c, "stochastic_sampler", "stochastic euler_ancestral sampler disables liteca");
        }
        {
          auto c = clean;
          c.has_slg = true;
          check_reason(c, "slg", "slg disables liteca");
        }
        {
          auto c = clean;
          c.has_dwd = true;
          check_reason(c, "dwd_or_early_stop", "dwd disables liteca");
          c.has_dwd = false;
          c.has_early_stop = true;
          check_reason(c, "dwd_or_early_stop", "early stop disables liteca");
        }
        {
          auto c = clean;
          c.has_control = true;
          check_reason(c, "controlnet", "controlnet disables liteca");
        }
        {
          auto c = clean;
          c.has_heterogeneous_mask = true;
          check_reason(c, "heterogeneous_mask", "heterogeneous mask disables liteca");
        }
      }

      {
        perf::RunScope perf_scope;
        model::Options opts;
        opts.attention.variant = plan::Variant::spark;
        opts.attention.topk = 0.25f;
        opts.attention.step_cache = plan::StepCache::reuse;
        opts.attention.reuse_blocks = 24;
        opts.attention.reuse_adaptive = true;
        opts.attention.ref_cache = plan::RefCache::on;
        opts.attention.ref_cache_mask = 0x3ULL;
        opts.latent_upscaler.same_size = true;
        opts.latent_upscaler.mode = model::LatentUpscaleMode::split;

        const model::StepCacheCheck clean_check{.steps = 20, .sampler = model::Sampler::euler};
        constexpr std::size_t k_budget = 25u * k_gib;
        auto probe_fn = [&](int win_t, const plan::Settings& a) -> engine::WindowFit {
          const bool has_any_cache = a.step_cache != plan::StepCache::off || a.reuse_blocks > 0 ||
                                     a.reuse_adaptive || a.ref_cache != plan::RefCache::off;
          const std::size_t b = cost_for(win_t, has_any_cache);
          return {b <= k_budget, b};
        };

        const models::h3::WindowPlanChoice upfront_choice = models::h3::plan_windows_for_attention(
            47, 250, 0, 0, 0, clean_check, models::h3::stage2_attention(opts), probe_fn);
        check::require(upfront_choice.dropped_cache && !upfront_choice.plan.is_windowed(),
                       "pure plan_windows_for_attention detects bare single-pass fit");
        check::require(perf::state().snapshot().note_count("step_cache_drop") == 0,
                       "pure upfront window planning must remain silent");

        models::h3::RenderState st;
        st.eff_attn = models::h3::effective_attention(opts);
        models::h3::WindowPlanChoice stage1_choice =
            models::h3::plan_windows_for_attention(47, 250, 0, 0, 0, clean_check, st.eff_attn, probe_fn);
        models::h3::commit_window_plan(st, std::move(stage1_choice));
        check::require(st.eff_attn.step_cache == plan::StepCache::off && st.eff_attn.reuse_blocks == 0 &&
                           !st.eff_attn.reuse_adaptive && st.eff_attn.ref_cache == plan::RefCache::off &&
                           st.eff_attn.ref_cache_mask == 0 && st.eff_attn.variant == plan::Variant::spark &&
                           st.eff_attn.topk == 0.25f,
                       "commit_window_plan atomically clears all cache/reuse fields via windowed_attention");
        check::require(perf::state().snapshot().note_count("step_cache_drop") == 1,
                       "commit_window_plan emits step_cache_drop exactly once");

        const plan::Settings stage2_attn = models::h3::stage2_attention(opts);
        check::require(stage2_attn.step_cache == plan::StepCache::reuse && stage2_attn.reuse_blocks == 24 &&
                           stage2_attn.reuse_adaptive && stage2_attn.ref_cache == plan::RefCache::on &&
                           stage2_attn.warmup == 0.f,
                       "stage2_attention derives from immutable effective_attention(opts) without stage-1 drop leak");

        plan::Settings liteca_attn;
        liteca_attn.step_cache = plan::StepCache::liteca;
        const model::StepCacheCheck inelig_check{.steps = 6, .sampler = model::Sampler::euler};
        int seen_liteca = 0, probe_count = 0;
        const models::h3::WindowPlanChoice inelig_choice = models::h3::plan_windows_for_attention(
            47, 250, 0, 0, 0, inelig_check, liteca_attn, [&](int win_t, const plan::Settings& a) -> engine::WindowFit {
              ++probe_count;
              if (a.step_cache == plan::StepCache::liteca) ++seen_liteca;
              const std::size_t b = cost_for(win_t, a.step_cache != plan::StepCache::off);
              return {b <= k_budget, b};
            });
        check::require(seen_liteca == 0 && probe_count == 1 && !inelig_choice.dropped_cache &&
                           !inelig_choice.plan.is_windowed(),
                       "ineligible liteca must not be charged to fit_fn or trigger dropped_cache");
      }
      std::printf("window step-cache planner: bare_fit_fn, 9 StepCacheCheck guards, atomic drop, stage2 isolation ok\n");
    }
  });
}
