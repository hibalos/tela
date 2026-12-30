#include "common/bf16_support.h"
#include "engine/media.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

using namespace tela;
namespace fs = std::filesystem;

namespace {

std::string pair(int a, int b) { return std::to_string(a) + "x" + std::to_string(b); }

engine::Encoded pieces_for(const engine::Geometry& g, int text_rows) {
  engine::Encoded e;
  e.prompt.states.assign(std::size_t(text_rows) * model::text_dim, __nv_bfloat16(0.f));
  e.prompt.tags.assign(text_rows, 1);
  e.sheet = {std::vector<float>(std::size_t(24) * (g.sheet_height / 16) * (g.sheet_width / 16)), g.sheet_height / 16, g.sheet_width / 16};
  e.guides.reserve(g.guides.size());
  e.sound.guide_refs.resize(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const auto& gg = g.guides[i];
    const int gt = engine::latent_frames(gg.frames);
    e.guides.push_back({std::vector<float>(std::size_t(24) * gt * (gg.height / 16) * (gg.width / 16)), gt, gg.height / 16, gg.width / 16});
    if (gg.audio.reference_t > 0)
      e.sound.guide_refs[i] = {std::vector<float>(std::size_t(64) * gg.audio.reference_t), gg.audio.reference_t};
  }
  e.sound.standalone_refs.resize(g.standalone_audios.size());
  for (std::size_t i = 0; i < g.standalone_audios.size(); ++i) {
    if (g.standalone_audios[i].reference_t > 0)
      e.sound.standalone_refs[i] = {std::vector<float>(std::size_t(64) * g.standalone_audios[i].reference_t),
                                    g.standalone_audios[i].reference_t};
  }
  if (g.audio_t > 0)
    e.sound.target = {std::vector<float>(std::size_t(64) * g.audio_t), g.audio_t};
  return e;
}

}  // namespace

int main() {
  return check::run("engine_geometry", [] {
    {
      const std::uint8_t dummy[12]{};
      engine::PackSettings s;
      s.megapixels = 0.92;
      tela_inputs kf_in{};
      kf_in.frames = 74;
      engine::KeyframeInputs kf_first{.first = {dummy, 736, 1312, 0.0}};
      const engine::Geometry g_f = engine::geometry(kf_in, s, &kf_first);
      check::require(g_f.width == 736 && g_f.height == 1312 && g_f.frames == 90 && g_f.video_t == 27 &&
                         g_f.audio_t == 150 && g_f.has_first_frame && !g_f.has_last_frame,
                     "first_frame infers canvas and snaps 74 -> 90 frames");

      engine::KeyframeInputs kf_last{.last = {dummy, 1920, 1080, 0.0}};
      kf_in.frames = 0;
      const engine::Geometry g_l = engine::geometry(kf_in, s, &kf_last);
      check::require(g_l.width == 1312 && g_l.height == 736 && g_l.frames == 73 &&
                         !g_l.has_first_frame && g_l.has_last_frame,
                     "last_frame-only infers 16:9 canvas at 0.92mp and 73 frames");

      tela_inputs kf_explicit = kf_in;
      kf_explicit.width = 768, kf_explicit.height = 1024;
      engine::KeyframeInputs kf_both{.first = {dummy, 1280, 1721, 0.0}, .last = {dummy, 1440, 1653, 0.0}};
      const engine::Geometry g_b = engine::geometry(kf_explicit, s, &kf_both);
      check::require(g_b.width == 768 && g_b.height == 1024 && g_b.has_first_frame && g_b.has_last_frame,
                     "explicit WxH overrides keyframe canvas inference");

      tela_inputs img_mode = kf_in;
      img_mode.frames = 1;
      check::require(check::error_of([&] { (void)engine::geometry(img_mode, s, &kf_first); }).find("--frames >= 5") != std::string::npos,
                     "keyframes reject --frames 1");

      tela_inputs mixed = kf_in;
      mixed.sheet = dummy, mixed.sheet_width = 512, mixed.sheet_height = 512;
      const engine::Geometry g_mix = engine::geometry(mixed, s, &kf_first);
      check::require(g_mix.has_first_frame && g_mix.sheets.size() == 1,
                     "keyframes combine cleanly with ref sheet");
      std::printf("fl2va geometry: canvas inference, alignment, and mixing guards ok\n");

      engine::PackSettings rs;
      rs.is_remake = true;
      rs.megapixels = 0.38;
      tela_picture r_pics[2] = {{dummy, 1536, 1024, 0.0}, {dummy, 800, 1200, 0.0}};
      tela_inputs r_in{};
      r_in.guide = dummy, r_in.guide_frames = 96, r_in.guide_width = 1920, r_in.guide_height = 1080, r_in.guide_fps = 24.f;
      r_in.sheets = r_pics, r_in.sheet_count = 2;
      const engine::Geometry rg = engine::geometry(r_in, rs);
      check::require(rg.is_remake && rg.frames == 90 && rg.guides.size() == 1 && rg.guides[0].frames == 90 &&
                         rg.width == 832 && rg.height == 480 && rg.guides[0].width == 832 && rg.guides[0].height == 480 &&
                         rg.video_t == 27 && rg.audio_t == 150 && rg.guides[0].audio.reference_t == 0 &&
                         rg.target_audio_samples == 121600,
                     "remake 0.38mp 16:9 canvas (832x480) and 800-aligned silent target audio");
      check::require(rg.sheets.size() == 2 && rg.sheets[0].width == 704 && rg.sheets[0].height == 480 &&
                         rg.sheets[0].vision_width == 0 && rg.sheets[1].width == 480 && rg.sheets[1].height == 704,
                     "remake sheet short-edge scaling with zero vision dims");

      tela_inputs r_736 = r_in;
      r_736.width = 1280, r_736.height = 736;
      const engine::Geometry rg736 = engine::geometry(r_736, rs);
      check::require(rg736.width == 1280 && rg736.height == 736 && rg736.sheets[0].height == 736,
                     "remake explicit 1280x736 canvas scales sheets to 736 short edge");

      tela_inputs r_port = r_in;
      r_port.guide_width = 1080, r_port.guide_height = 1920;
      const engine::Geometry rg_p = engine::geometry(r_port, rs);
      check::require(rg_p.width == 480 && rg_p.height == 832 && rg_p.guides[0].width == 480 && rg_p.guides[0].height == 832,
                     "remake portrait 9:16 canvas (480x832) defaults to 1:1 guide");

      engine::PackSettings rs_g = rs;
      rs_g.megapixels = 0.57;
      const engine::Geometry rg_11 = engine::geometry(r_in, rs_g);
      check::require(rg_11.width == 1024 && rg_11.height == 576 && rg_11.guides[0].width == 1024 && rg_11.guides[0].height == 576,
                     "remake 0.57mp defaults to 1:1 guide (1024x576)");
      rs_g.guide_megapixels = 0.28;
      rs_g.has_explicit_guide_megapixels = true;
      const engine::Geometry rg_028 = engine::geometry(r_in, rs_g);
      check::require(rg_028.width == 1024 && rg_028.height == 576 && rg_028.guides[0].width == 736 && rg_028.guides[0].height == 416 &&
                         rg_028.guides[0].feed_width == 736 && rg_028.guides[0].feed_height == 416,
                     "remake explicit guide_megapixels=0.28 scales guide to 736x416");
      const engine::Geometry rg_028_p = engine::geometry(r_port, rs_g);
      check::require(rg_028_p.width == 576 && rg_028_p.height == 1024 && rg_028_p.guides[0].width == 416 && rg_028_p.guides[0].height == 736,
                     "remake portrait explicit guide_megapixels=0.28 scales guide to 416x736");
      rs_g.guide_megapixels = 0.0;
      check::require(check::error_of([&] { (void)engine::geometry(r_in, rs_g); }).find("guide_megapixels") != std::string::npos,
                     "remake rejects non-positive explicit guide_megapixels");

      rs.pins = {0, 45};
      const engine::Geometry rg_pins = engine::geometry(r_in, rs);
      check::require(rg_pins.pins == std::vector<int>{0, 45} &&
                         rg_pins.pinned_sheets == std::vector<int>{0, 1},
                     "valid pins accepted");

      rs.pins = {-1, 45};
      const engine::Geometry rg_tail = engine::geometry(r_in, rs);
      rs.pins = {45, -1};
      const engine::Geometry rg_head = engine::geometry(r_in, rs);
      check::require(rg_tail.pins == std::vector<int>{45} && rg_tail.pinned_sheets == std::vector<int>{1} &&
                         rg_head.pins == std::vector<int>{45} && rg_head.pinned_sheets == std::vector<int>{0},
                     "a -1 pin drops that sheet while pinned_sheets keeps which sheet the pin belongs to");
      rs.pins = {-1, -1};
      check::require(check::error_of([&] { (void)engine::geometry(r_in, rs); }).find("unpinned") != std::string::npos,
                     "rejects --pins that pins nothing");
      rs.pins = {-2, 45};
      check::require(check::error_of([&] { (void)engine::geometry(r_in, rs); }).find("pin -2") != std::string::npos,
                     "rejects pins below -1");

      rs.pins = {0};
      check::require(check::error_of([&] { (void)engine::geometry(r_in, rs); }).find("--pins") != std::string::npos,
                     "rejects pin count != sheet count");
      rs.pins = {0, 90};
      check::require(check::error_of([&] { (void)engine::geometry(r_in, rs); }).find("pin 90") != std::string::npos,
                     "rejects pin >= frames");
      rs.pins.clear();
      tela_inputs r_short = r_in;
      r_short.frames = 124;
      check::require(check::error_of([&] { (void)engine::geometry(r_short, rs); }).find("124 needed") != std::string::npos,
                     "remake rejects guide shorter than requested frames");
      const engine::Geometry rg_ff = engine::geometry(r_in, rs, &kf_first);
      check::require(rg_ff.is_remake && rg_ff.has_first_frame && rg_ff.guides.size() == 1,
                     "remake combines cleanly with --first-frame");

      tela_inputs r_no_pic = r_in;
      r_no_pic.sheets = nullptr, r_no_pic.sheet_count = 0;
      check::require(check::error_of([&] { (void)engine::geometry(r_no_pic, rs); }).find("--refmod") != std::string::npos,
                     "remake with 0 sheets and 0 visual refmods refuses mentioning --refmod");
      engine::PackSettings rs_rm = rs;
      rs_rm.visual_refmod_count = 1;
      const engine::Geometry rg_rm = engine::geometry(r_no_pic, rs_rm);
      check::require(rg_rm.is_remake && rg_rm.sheets.empty() && rg_rm.visual_refmod_count == 1 &&
                         rg_rm.width == 832 && rg_rm.height == 480 && rg_rm.guides[0].frames == 90,
                     "remake accepts guide + visual refmod with 0 raw PNG sheets");
      std::printf("remake geometry: 0.38mp canvas, sheet scaling, silent audio, refmod, and pin guards ok\n");
    }

    {
      // Image refs: no suffix = canvas area (ComfyUI match), :max = 2048 short-edge cap (ComfyUI max).
      const std::uint8_t dummy[12]{};
      engine::PackSettings s;
      const auto sheet = [&](int w, int h, double mp) {
        const tela_picture pic[1] = {{dummy, w, h, mp, 0ull}};
        tela_inputs in{};
        in.width = 1344, in.height = 768, in.sheets = pic, in.sheet_count = 1;
        const engine::Geometry g = engine::geometry(in, s);
        return pair(g.sheets[0].width, g.sheets[0].height);
      };
      const auto want_sheet = [&](int w, int h, double mp, const char* want, const char* what) {
        const std::string got = sheet(w, h, mp);
        check::require(got == want, std::string(what) + ": got " + got + ", want " + want);
      };
      want_sheet(2048, 1152, 0.0, "1344x768", "a ref sheet without a size suffix fits the 1344x768 canvas");
      want_sheet(4096, 2304, 4.0, "2720x1536", "a ref area suffix sets the sheet pixel area");

      const auto cap = [](int w, int h, int short_edge) { return engine::ref_short_edge_megapixels(w, h, short_edge); };
      check::require(cap(2048, 1152, 2048) == 2.25, "ref_short_edge_megapixels leaves a ref at the cap untouched");
      check::require(cap(1024, 1024, 2048) == 1.0, "ref_short_edge_megapixels never upscales past the source area");
      check::require(cap(2048, 1152, 0) == 0.0, "ref_short_edge_megapixels treats a zero cap as unset");
      check::require(std::abs(cap(4096, 2304, 2048) - 4096.0 * 2048.0 / 2304.0 * 2048.0 / (1024.0 * 1024.0)) < 1e-9,
                     "ref_short_edge_megapixels maps a larger ref onto the capped short edge");

      want_sheet(2048, 1152, cap(2048, 1152, 2048), "2048x1152", "ref :max keeps a 2048 short edge");
      want_sheet(4096, 2304, cap(4096, 2304, 2048), "3648x2048", "ref :max caps a larger short edge at 2048");
      want_sheet(1024, 1024, cap(1024, 1024, 2048), "1024x1024", "ref :max never upscales");
      std::printf("ref sizing: canvas-area default, :max short-edge cap, and no-upscale guards ok\n");
    }

    {
      const std::uint8_t dummy[12]{};
      const float pcm = 0.1f;
      const tela_audio_ref refs3[3] = {{&pcm, 96000, 48000, 2}, {&pcm, 64000, 32000, 1}, {&pcm, 48000, 16000, 2}};
      engine::PackSettings s;
      s.audio_mode = engine::AudioMode::generate;

      tela_inputs leg1{}, arr{};
      leg1.sheet = arr.sheet = dummy, leg1.sheet_width = arr.sheet_width = 512, leg1.sheet_height = arr.sheet_height = 512;
      leg1.audio = &pcm, leg1.audio_samples = 96000, leg1.audio_rate = 48000, leg1.audio_channels = 2;
      arr.audio_refs = refs3, arr.audio_ref_count = 1;
      const engine::Geometry gl1 = engine::geometry(leg1, s), ga1 = engine::geometry(arr, s);
      check::require(gl1.standalone_audios.size() == 1 && ga1.standalone_audios.size() == 1 &&
                         gl1.standalone_audios[0].cut == ga1.standalone_audios[0].cut &&
                         gl1.standalone_audios[0].reference_t == ga1.standalone_audios[0].reference_t &&
                         ga1.forced_audio().reference_t == 80 && engine::forced_audio_source(arr).pcm == &pcm,
                     "N=1 audio_refs[0] matches legacy in.audio");

      for (const auto& [n, want_tot] : std::array<std::pair<int, int>, 2>{{{2, 160}, {3, 280}}}) {
        arr.audio_ref_count = n;
        const engine::Geometry gn = engine::geometry(arr, s);
        check::require(int(gn.standalone_audios.size()) == n && gn.total_ref_audio_t() == want_tot &&
                           gn.has_any_audio() && gn.forced_audio().reference_t == 0 && !engine::forced_audio_source(arr).pcm,
                       "N=" + std::to_string(n) + " standalone audio geometry");
      }

      const tela_video g1{dummy, 73, 720, 1280, 24.f, 0.0, &pcm, 146000, 48000, 2};
      arr.guides = &g1, arr.guide_count = 1, arr.audio_ref_count = 2;
      const engine::Geometry gg1 = engine::geometry(arr, s);
      check::require(gg1.guides[0].audio.reference_t == 121 && gg1.standalone_audios.size() == 2 &&
                         gg1.total_ref_audio_t() == 281 && gg1.forced_audio().reference_t == 0,
                     "1 guide + 2 standalone audio refs");

      arr.guides = nullptr, arr.guide_count = 0;
      auto must_fail = [&](const char* needle, const char* msg) {
        const std::string err = check::error_of([&] { (void)engine::geometry(arr, s); });
        check::require(!err.empty() && err.find(needle) != std::string::npos, msg);
      };
      for (int bad_n : {-1, engine::k_max_audio_refs + 1}) { arr.audio_ref_count = bad_n; must_fail("", "bad audio_ref_count"); }
      arr.audio_ref_count = 2, arr.audio_refs = nullptr;
      must_fail("", "null audio_refs");
      for (const tela_audio_ref& bad2 : {tela_audio_ref{nullptr, 1000, 48000, 2}, tela_audio_ref{&pcm, 1000, 48000, 3}}) {
        const tela_audio_ref pair2[2] = {refs3[0], bad2};
        arr.audio_refs = pair2;
        must_fail("audio ref 2", "invalid audio ref 2");
      }
      std::printf("multi-audio geometry: N=1/2/3, 1-guide+2-audio, and guardrails ok\n");
    }

    {
      constexpr int k_int_max = std::numeric_limits<int>::max();
      check::require(engine::round_up_frames(0) == 5 && engine::round_up_frames(5) == 5 &&
                         engine::round_up_frames(6) == 22 && engine::round_up_frames(22) == 22,
                     "round_up_frames closed form matches 17k+5");
      check::require(!check::error_of([] { (void)engine::round_up_frames(-1); }).empty(),
                     "round_up_frames rejects negative frames");
      check::require(!check::error_of([&] { (void)engine::round_up_frames(k_int_max - 2); }).empty(),
                     "round_up_frames rejects signed overflow near INT_MAX");

      engine::PackSettings ps;
      tela_inputs overflow_frames{};
      overflow_frames.frames = k_int_max - 2;
      check::require(!check::error_of([&] { (void)engine::geometry(overflow_frames, ps); }).empty(),
                     "geometry rejects INT_MAX - 2 frames without UB");

      const std::uint8_t dummy_px[3]{};
      tela_inputs extreme_aspect{};
      extreme_aspect.frames = 1;
      extreme_aspect.sheet = dummy_px;
      extreme_aspect.sheet_width = 1;
      extreme_aspect.sheet_height = 10000;
      const engine::Geometry g_ext = engine::geometry(extreme_aspect, ps);
      check::require(g_ext.width >= 32 && g_ext.height >= 32,
                     "fit_mp clamps extreme-aspect dimensions to >= multiple");

      tela_inputs huge_sheet{};
      huge_sheet.frames = 1;
      huge_sheet.sheet = dummy_px;
      huge_sheet.sheet_width = 72400;
      huge_sheet.sheet_height = 72400;
      const engine::Geometry g_huge = engine::geometry(huge_sheet, ps);
      check::require(g_huge.sheets.size() == 1 && g_huge.sheets[0].width > 0 && g_huge.sheets[0].height > 0,
                     "reference_canvas handles >INT_MAX pixel products without signed overflow");
    }

    {
      const std::uint8_t dummy_px[12]{};
      const float dummy_pcm[2]{};
      constexpr int k_crush_frames = 74;
      constexpr int k_crush_w = 720;
      constexpr int k_crush_h = 1280;
      constexpr int k_crush_audio_samples = 148480;
      constexpr int k_crush_audio_rate = 48000;
      constexpr int k_sheet_w = 2836;
      constexpr int k_sheet_h = 3544;

      {
        tela_inputs h3_node{};
        h3_node.guide = dummy_px, h3_node.guide_frames = k_crush_frames, h3_node.guide_width = k_crush_w,
        h3_node.guide_height = k_crush_h, h3_node.guide_fps = 24.f;
        h3_node.sheet = dummy_px, h3_node.sheet_width = k_sheet_w, h3_node.sheet_height = k_sheet_h;
        h3_node.audio = dummy_pcm, h3_node.audio_samples = 150000, h3_node.audio_rate = 48000, h3_node.audio_channels = 2;
        const engine::Geometry g = engine::geometry(h3_node, engine::PackSettings{});
        const auto& ag = g.guides[0].audio;
        std::printf("48 kHz sound: cut %d, at 32 kHz %d, reference %d steps from sample %d, target %d steps\n",
                    ag.cut, ag.samples, ag.reference_t, ag.reference_offset, g.audio_t);
        check::require(ag.cut == 146000 && ag.samples == 97334 && ag.reference_t == 121 && ag.reference_offset == 267 &&
                           g.audio_t == 122,
                       "the 48 kHz sound's cut, resample and crop are not the H3 node's (146000, 97334, 121 steps from 267, 122)");
      }

      {
        tela_inputs ref_in{};
        ref_in.guide = dummy_px, ref_in.guide_frames = k_crush_frames, ref_in.guide_width = k_crush_w,
        ref_in.guide_height = k_crush_h, ref_in.guide_fps = 24.f;
        ref_in.sheet = dummy_px, ref_in.sheet_width = k_sheet_w, ref_in.sheet_height = k_sheet_h;
        ref_in.audio = dummy_pcm, ref_in.audio_samples = k_crush_audio_samples, ref_in.audio_rate = k_crush_audio_rate,
        ref_in.audio_channels = 2;

        engine::PackSettings base_s;
        base_s.megapixels = 0.92;
        const engine::Geometry g_def = engine::geometry(ref_in, base_s);
        check::require(g_def.width == 736 && g_def.height == 1312 && g_def.sheet_width == 864 &&
                           g_def.sheet_height == 1088,
                       "default sheet_megapixels scales sheet to output pixel area");

        engine::PackSettings cap_s = base_s;
        cap_s.sheet_megapixels = 0.5;
        const engine::Geometry g_cap = engine::geometry(ref_in, cap_s);
        check::require(g_cap.width == 736 && g_cap.height == 1312 && g_cap.sheet_width == 640 &&
                           g_cap.sheet_height == 800,
                       "sheet_megapixels=0.5 caps sheet independently of 0.92 MP output");

        cap_s.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};
        const model::Request packed = engine::pack(pieces_for(g_cap, 16), ref_in, cap_s);
        const auto ref_img = std::find_if(packed.layout.segments.begin(), packed.layout.segments.end(),
                                          [](const auto& seg) { return seg.kind == layout::Kind::ref_img && seg.t == 1; });
        check::require(ref_img != packed.layout.segments.end() &&
                           (ref_img->end - ref_img->begin) == (640 / 32) * (800 / 32),
                       "pack uses sheet_megapixels grid for ref_img rows");

        ref_in.sheet_width = 512, ref_in.sheet_height = 512;
        cap_s.sheet_megapixels = 2.0;
        const engine::Geometry g_noup = engine::geometry(ref_in, cap_s);
        check::require(g_noup.sheet_width == 512 && g_noup.sheet_height == 512,
                       "sheet_megapixels never scales a sheet up");

        ref_in.sheet_width = 1472, ref_in.sheet_height = 2624;
        cap_s.sheet_megapixels = double(736) * 1312 / (1024.0 * 1024.0);
        const engine::Geometry g_wh = engine::geometry(ref_in, cap_s);
        check::require(g_wh.sheet_width == 736 && g_wh.sheet_height == 1312,
                       "736x1312 converted to sheet_megapixels hits 736x1312");

        engine::PackSettings guide_s = base_s;
        guide_s.guide_megapixels = 0.5;
        const engine::Geometry g_guide = engine::geometry(ref_in, guide_s);
        check::require(g_guide.guides[0].feed_width == 544 && g_guide.guides[0].feed_height == 960 &&
                           g_guide.guides[0].width == 544 && g_guide.guides[0].height == 960,
                       "guide_megapixels=0.5 changes guide feed and reference canvas");
      }

      {
        tela_inputs inputs{};
        inputs.guide = dummy_px, inputs.guide_frames = k_crush_frames, inputs.guide_width = k_crush_w,
        inputs.guide_height = k_crush_h, inputs.guide_fps = 30.f;
        inputs.sheet = dummy_px, inputs.sheet_width = k_sheet_w, inputs.sheet_height = k_sheet_h;
        const engine::PackSettings settings;
        check::require(check::error_of([&] { engine::geometry(inputs, settings); }).find("24") != std::string::npos,
                       "a 30 fps guide is refused naming 24");
        inputs.guide_fps = 24.f, inputs.width = 500, inputs.height = 960;
        check::require(check::error_of([&] { engine::geometry(inputs, settings); }).find("multiple of 32") != std::string::npos,
                       "a size off the 32 grid is refused");
        inputs.width = inputs.height = 0, inputs.guide_frames = 4;
        check::require(check::error_of([&] { engine::geometry(inputs, settings); }).find("5 frames") != std::string::npos,
                       "a 4-frame guide is refused");
        inputs.guide_frames = k_crush_frames;
        engine::PackSettings bad_sheet = settings;
        bad_sheet.sheet_megapixels = 0.0;
        check::require(check::error_of([&] { engine::geometry(inputs, bad_sheet); }).find("sheet_megapixels") != std::string::npos,
                       "non-positive sheet_megapixels is refused");
      }

      {
        tela_picture pics[3] = {
            {dummy_px, k_sheet_w, k_sheet_h, 0.0},
            {dummy_px, k_sheet_w, k_sheet_h, 0.25},
            {dummy_px, 512, 512, 2.0},
        };
        tela_inputs multi{};
        multi.guide = dummy_px, multi.guide_frames = k_crush_frames;
        multi.guide_width = k_crush_w, multi.guide_height = k_crush_h, multi.guide_fps = 24.f;
        multi.audio = dummy_pcm, multi.audio_samples = k_crush_audio_samples;
        multi.audio_rate = k_crush_audio_rate, multi.audio_channels = 2;
        multi.sheets = pics, multi.sheet_count = 3;

        engine::PackSettings s;
        s.megapixels = 0.92;
        const engine::Geometry gm = engine::geometry(multi, s);
        check::require(gm.sheets.size() == 3, "expected 3 sheet geometries");
        check::require(gm.sheet_width == gm.sheets[0].width && gm.sheet_height == gm.sheets[0].height,
                       "sheet_width/height must mirror sheets[0]");
        check::require(gm.sheets[0].width == 864 && gm.sheets[0].height == 1088, "sheet 1 default size mismatch");
        check::require(gm.sheets[1].width == 448 && gm.sheets[1].height == 576, "sheet 2 0.25mp size mismatch");
        check::require(gm.sheets[2].width == 512 && gm.sheets[2].height == 512, "sheet 3 must not upscale");

        tela_inputs one_new = multi;
        one_new.sheet_count = 1;
        tela_inputs one_old = multi;
        one_old.sheets = nullptr, one_old.sheet_count = 0;
        one_old.sheet = dummy_px, one_old.sheet_width = k_sheet_w, one_old.sheet_height = k_sheet_h;
        const engine::Geometry g1 = engine::geometry(one_new, s), g0 = engine::geometry(one_old, s);
        check::require(g1.sheets.size() == 1 && g0.sheets.size() == 1 &&
                           g1.sheets[0].width == g0.sheets[0].width && g1.sheets[0].height == g0.sheets[0].height,
                       "1-sheet via sheets[] must match legacy sheet field");

        tela_inputs bad = multi;
        bad.sheet_count = -1;
        check::require(!check::error_of([&] { engine::geometry(bad, s); }).empty(), "negative sheet_count refused");
        bad.sheet_count = 2, bad.sheets = nullptr;
        check::require(!check::error_of([&] { engine::geometry(bad, s); }).empty(), "null sheets with count > 0 refused");
        tela_picture bad_pics[2] = {pics[0], {dummy_px, 0, 512, 0.0}};
        bad.sheets = bad_pics, bad.sheet_count = 2;
        check::require(check::error_of([&] { engine::geometry(bad, s); }).find("sheet 2") != std::string::npos,
                       "empty sheet 2 refused naming sheet 2");
        bad_pics[1] = {dummy_px, 512, 512, -0.5};
        check::require(check::error_of([&] { engine::geometry(bad, s); }).find("sheet 2") != std::string::npos,
                       "negative sheet 2 megapixels refused naming sheet 2");
      }

      {
        tela_video vids[3] = {
            {dummy_px, k_crush_frames, k_crush_w, k_crush_h, 24.f, 0.0,
             dummy_pcm, k_crush_audio_samples, k_crush_audio_rate, 2},
            {dummy_px, 50, 1280, 720, 24.f, 0.5, dummy_pcm, 80000, 48000, 2},
            {dummy_px, 25, 640, 640, 24.f, 0.23, nullptr, 0, 0, 0},
        };
        tela_inputs mv{};
        mv.guides = vids, mv.guide_count = 3;
        mv.sheet = dummy_px, mv.sheet_width = k_sheet_w, mv.sheet_height = k_sheet_h;
        mv.audio = dummy_pcm, mv.audio_samples = 100000, mv.audio_rate = 48000, mv.audio_channels = 2;

        engine::PackSettings s;
        s.megapixels = 0.92;
        const engine::Geometry g3 = engine::geometry(mv, s);
        check::require(g3.guides.size() == 3, "expected 3 guide geometries");
        check::require(g3.width == 736 && g3.height == 1312 && g3.frames == 73,
                       "multi-video infers output canvas & frames from Video 1");
        check::require(g3.guides[0].frames == 73 && g3.guides[0].width == 384 && g3.guides[0].height == 640 &&
                           g3.guides[0].audio.reference_t == 121,
                       "Video 1 keeps default 0.23mp portrait geometry & paired audio");
        check::require(g3.guides[1].frames == 39 && g3.guides[1].width == 960 && g3.guides[1].height == 544 &&
                           g3.guides[1].audio.reference_t > 0,
                       "Video 2 keeps its own landscape 0.5mp geometry & shorter clipped frames");
        check::require(g3.guides[2].frames == 22 && g3.guides[2].width == g3.guides[2].height &&
                           g3.guides[2].audio.reference_t == 0,
                       "Video 3 keeps square geometry and zero audio");
        check::require(g3.standalone_audios.size() == 1 && g3.standalone_audios[0].reference_t > 0 &&
                           g3.forced_audio().reference_t == g3.standalone_audios[0].reference_t,
                       "K>=2 tracks standalone audio separately from per-video soundtracks");

        tela_inputs one_new{};
        one_new.guides = vids, one_new.guide_count = 1;
        one_new.sheet = dummy_px, one_new.sheet_width = k_sheet_w, one_new.sheet_height = k_sheet_h;
        tela_inputs one_old{};
        one_old.guide = dummy_px, one_old.guide_frames = k_crush_frames;
        one_old.guide_width = k_crush_w, one_old.guide_height = k_crush_h, one_old.guide_fps = 24.f;
        one_old.sheet = dummy_px, one_old.sheet_width = k_sheet_w, one_old.sheet_height = k_sheet_h;
        one_old.audio = dummy_pcm, one_old.audio_samples = k_crush_audio_samples;
        one_old.audio_rate = k_crush_audio_rate, one_old.audio_channels = 2;
        const engine::Geometry g1_new = engine::geometry(one_new, s), g1_old = engine::geometry(one_old, s);
        check::require(g1_new.guides.size() == 1 && g1_old.guides.size() == 1 &&
                           g1_new.guides[0].width == g1_old.guides[0].width &&
                           g1_new.guides[0].height == g1_old.guides[0].height &&
                           g1_new.guides[0].audio.reference_t == g1_old.guides[0].audio.reference_t &&
                           g1_new.standalone_audios.empty(),
                       "K=1 via guides[0] matches legacy in.guide + in.audio exactly");

        tela_inputs bad_g = mv;
        bad_g.guide_count = -1;
        check::require(!check::error_of([&] { (void)engine::geometry(bad_g, s); }).empty(),
                       "negative guide_count refused");
        bad_g.guide_count = engine::k_max_guides + 1;
        check::require(check::error_of([&] { (void)engine::geometry(bad_g, s); }).find("maximum") != std::string::npos,
                       "guide_count > k_max_guides refused");
        bad_g.guide_count = 2, bad_g.guides = nullptr;
        check::require(!check::error_of([&] { (void)engine::geometry(bad_g, s); }).empty(),
                       "null guides with count > 0 refused");
        engine::PackSettings rm_s = s;
        rm_s.is_remake = true;
        check::require(check::error_of([&] { (void)engine::geometry(mv, rm_s); }).find("at most one") != std::string::npos,
                       "remake rejects K > 1 guides");
        engine::KeyframeInputs kf{.first = {dummy_px, 64, 64, 0.0}};
        const engine::Geometry g_mv_kf = engine::geometry(mv, s, &kf);
        check::require(g_mv_kf.has_first_frame && g_mv_kf.guides.size() == 3,
                       "first_frame combines cleanly with K > 1 guides");
        std::printf("multi-video geometry: 3 mixed-res guides, K=1 parity, and guardrails ok\n");
      }

      {
        // --extend with an omitted --size/--megapixels adopts the clip canvas instead of rescaling it into 0.92mp.
        engine::PackSettings s;
        s.megapixels = 0.92;
        s.extend_width = 960, s.extend_height = 544;
        tela_inputs in{};
        in.frames = 90;
        check::require(engine::extend_geometry_is_inherited(s), "extend geometry is inherited without an explicit canvas");
        const engine::Geometry g = engine::geometry(in, s);
        check::require(g.width == 960 && g.height == 544 && g.frames == 90,
                       "extend inherits a 32-aligned clip canvas (960x544) instead of 0.92mp");
        check::require(g.guides.empty() && g.video_t == 27, "inherited canvas keeps the extend path single-canvas");

        engine::PackSettings odd = s;
        odd.extend_width = 1300, odd.extend_height = 730;
        const engine::Geometry g_odd = engine::geometry(in, odd);
        check::require(g_odd.width == 1312 && g_odd.height == 736,
                       "inherited clip geometry snaps to the 32-px canvas grid (1300x730 -> 1312x736)");

        engine::PackSettings explicit_mp = s;
        explicit_mp.has_explicit_megapixels = true;
        check::require(!engine::extend_geometry_is_inherited(explicit_mp), "explicit --megapixels disables inheritance");
        const engine::Geometry g_mp = engine::geometry(in, explicit_mp);
        check::require(g_mp.width == 1312 && g_mp.height == 736 && g_mp.width != 960,
                       "explicit --megapixels keeps the default 0.92mp 16:9 canvas");

        tela_inputs sized = in;
        sized.width = 768, sized.height = 1024;
        const engine::Geometry g_size = engine::geometry(sized, s);
        check::require(g_size.width == 768 && g_size.height == 1024,
                       "explicit --size still wins over the inherited clip geometry");

        tela_inputs single = in;
        single.frames = 1;
        const engine::Geometry g_single = engine::geometry(single, s);
        check::require(g_single.width == g_single.height && g_single.width != 960,
                       "single-frame output ignores the extend clip geometry and keeps the default square canvas");

        engine::PackSettings no_clip;
        check::require(!engine::extend_geometry_is_inherited(no_clip), "no extend clip leaves the default 0.92mp canvas");

        const std::uint8_t sheet_px[12]{};
        tela_inputs ref2va = in;
        ref2va.sheet = sheet_px;
        ref2va.sheet_width = 768, ref2va.sheet_height = 1024;
        const engine::Geometry g_ref2va = engine::geometry(ref2va, s);
        check::require(g_ref2va.width == 960 && g_ref2va.height == 544,
                       "Ref2VA continuation (--extend + --ref sheet) keeps the clip canvas, not the sheet aspect");
        check::require(g_ref2va.extend_canvas_inherited, "the inherited branch is recorded so the log stays truthful");
        std::printf("extend geometry inheritance: clip canvas adopted, 32-px snapped, explicit size/mp still win\n");
      }

      {
        const std::uint8_t dummy_px[12]{};
        engine::PackSettings ps;
        const engine::ClipScale mp023{engine::ClipScaleMode::max_megapixels, 0, 0, ps.guide_megapixels, "area"};
        for (const auto& [sw, sh] : std::array<std::pair<int, int>, 2>{{{2880, 2160}, {3840, 2160}}}) {
          const auto [dw, dh] = engine::resolve_decode_size(sw, sh, mp023);
          tela_inputs full_in{};
          full_in.guide = dummy_px, full_in.guide_frames = 73, full_in.guide_width = sw, full_in.guide_height = sh,
          full_in.guide_fps = 24.f;
          tela_inputs scaled_in = full_in;
          scaled_in.guide_width = dw, scaled_in.guide_height = dh;
          const engine::Geometry g_full = engine::geometry(full_in, ps);
          const engine::Geometry g_scaled = engine::geometry(scaled_in, ps);
          check::require(g_full.width == g_scaled.width && g_full.height == g_scaled.height &&
                             g_full.guides.size() == 1 && g_scaled.guides.size() == 1 &&
                             g_full.guides[0].width == g_scaled.guides[0].width &&
                             g_full.guides[0].height == g_scaled.guides[0].height &&
                             g_full.guides[0].feed_width == g_scaled.guides[0].feed_width &&
                             g_full.guides[0].feed_height == g_scaled.guides[0].feed_height,
                         "resolve_decode_size 0.23MP preserves exact geometry() parity for " + pair(sw, sh) + " -> " +
                             pair(dw, dh));
        }
      }
    }
  });
}
