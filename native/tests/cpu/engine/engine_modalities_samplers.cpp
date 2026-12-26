#include "common/bf16_support.h"
#include "engine/media.h"
#include "models/h3/cache.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/h3/dwd_head.h"
#include "models/h3/dit_sampler.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

engine::Prompt make_prompt(int rows) {
  engine::Prompt p;
  p.states.assign(std::size_t(rows) * model::text_dim, __nv_bfloat16(0.f));
  p.tags.assign(rows, 1);
  return p;
}

engine::Sheet make_sheet(int h_px, int w_px) {
  const int lh = h_px / 16, lw = w_px / 16;
  return {std::vector<float>(std::size_t(24) * lh * lw, 0.25f), lh, lw, {}};
}

engine::Guide make_guide(int frames, int h_px, int w_px) {
  const int lt = engine::latent_frames(frames), lh = h_px / 16, lw = w_px / 16;
  return {std::vector<float>(std::size_t(24) * lt * lh * lw, 0.1f), lt, lh, lw, {}, {}};
}

}  // namespace

int main() {
  return check::run("engine_modalities_samplers", [] {
    {
      tela_inputs in{};
      in.prompt = "cinematic monochrome portrait";
      in.frames = 1;
      engine::PackSettings s;
      s.knots = {1.0f, 0.5f, 0.0f};
      s.audio_mode = engine::AudioMode::forced;
      const engine::Geometry g = engine::geometry(in, s);
      check::require(g.frames == 1 && g.video_t == 1 && g.audio_t == 0, "T2I geometry frame/latent/audio counts");
      check::require(g.guides.empty() && g.sheets.empty() && g.sheet_width == 0 && g.sheet_height == 0,
                     "T2I geometry must have 0 sheets and 0 guide");
      check::require(g.width == g.height && g.width == 992, "T2I 0.92 MP default aspect must be 1:1 (992x992)");

      engine::Encoded e;
      e.prompt = make_prompt(24);
      const model::Request r = engine::pack(e, in, s);
      check::require(r.video_t == 1 && r.audio_t == 0 && r.audio.empty() && r.cond_video.empty() && r.cond_audio.empty(),
                     "T2I packed request must have 0 audio and 0 cond rows");
      check::require(r.layout.segments.size() == 2 &&
                         r.layout.segments[0].kind == layout::Kind::text &&
                         r.layout.segments[1].kind == layout::Kind::video,
                     "T2I layout must have exactly [text, video]");
      std::printf("T2I pure: %dx%d frames=%d video_t=%d audio_t=%d rows=%d ok\n",
                  g.width, g.height, g.frames, r.video_t, r.audio_t, r.layout.rows);
    }

    {
      std::vector<std::uint8_t> rgb1(64 * 96 * 3, 128), rgb2(96 * 96 * 3, 64);
      tela_picture pics[2] = {{rgb1.data(), 64, 96, 0.0}, {rgb2.data(), 96, 96, 0.0}};
      tela_inputs in{};
      in.prompt = "Edit <Picture 1> with glasses from <Picture 2>";
      in.sheets = pics;
      in.sheet_count = 2;
      in.frames = 1;
      in.width = 512;
      in.height = 512;
      engine::PackSettings s;
      s.knots = {1.0f, 0.0f};
      const engine::Geometry g = engine::geometry(in, s);
      check::require(g.frames == 1 && g.video_t == 1 && g.audio_t == 0 && g.sheets.size() == 2 && g.guides.empty(),
                     "T2I multi-ref geometry mismatch");

      engine::Encoded e;
      e.prompt = make_prompt(32);
      e.sheets = {make_sheet(g.sheets[0].height, g.sheets[0].width), make_sheet(g.sheets[1].height, g.sheets[1].width)};
      const model::Request r = engine::pack(e, in, s);
      check::require(r.layout.segments.size() == 4 && r.audio_t == 0 && !r.cond_video.empty(),
                     "T2I multi-ref packed segments mismatch");
    }

    {
      tela_inputs in{};
      in.prompt = "ocean waves crashing at twilight";
      engine::PackSettings s;
      s.knots = {1.0f, 0.5f, 0.0f};
      s.audio_mode = engine::AudioMode::generate;
      const engine::Geometry g = engine::geometry(in, s);
      check::require(g.frames == 73 && g.video_t == 22 && g.audio_t == 122 && g.guides.empty() && g.sheets.empty(),
                     "T2V default geometry mismatch");
      check::require(g.width == 1312 && g.height == 736, "T2V 0.92 MP default 16:9 size must be 1312x736");

      engine::Encoded e;
      e.prompt = make_prompt(18);
      const model::Request r = engine::pack(e, in, s);
      check::require(r.video_t == 22 && r.audio_t == 122 && r.cond_video.empty() && r.cond_audio.empty(),
                     "T2V request mismatch");
      check::require(r.layout.segments.size() == 3 &&
                         r.layout.segments[0].kind == layout::Kind::text &&
                         r.layout.segments[1].kind == layout::Kind::audio &&
                         r.layout.segments[2].kind == layout::Kind::video,
                     "T2V layout must be [text, audio, video]");

      in.frames = 124;
      const engine::Geometry g124 = engine::geometry(in, s);
      const engine::WindowPlan wp = engine::plan_windows(g124.video_t, g124.audio_t, 0, 73, 0);
      check::require(wp.is_windowed(), "T2V 124f with 73f window must be windowed");
      const engine::WindowPackContext wctx = engine::pack_windows(e, in, s, wp, false);
      check::require(wctx.windows.size() == wp.windows.size() && wctx.windows[0].cond_video.empty(),
                     "T2V windowed pack mismatch");
      std::printf("T2V pure: %dx%d frames=%d audio_t=%d windowed_124f=%zu ok\n",
                  g.width, g.height, g.frames, g.audio_t, wctx.windows.size());
    }

    {
      std::vector<std::uint8_t> sheet_rgb(128 * 192 * 3, 200);
      tela_inputs in{};
      in.prompt = "The subject slowly smiles";
      in.sheet = sheet_rgb.data();
      in.sheet_width = 128;
      in.sheet_height = 192;
      in.frames = 22;
      engine::PackSettings s;
      s.knots = {1.0f, 0.0f};
      s.audio_mode = engine::AudioMode::none;
      const engine::Geometry g = engine::geometry(in, s);
      check::require(g.frames == 22 && g.video_t == 7 && g.sheets.size() == 1 && g.guides.empty(),
                     "I2V geometry mismatch");
      check::require(g.height > g.width, "I2V auto aspect must follow portrait sheet");

      int prompt_calls = 0, sheet_calls = 0;
      engine::Encoders enc{};
      enc.prompt = [&](const tela_inputs&, const engine::Geometry&) { ++prompt_calls; return make_prompt(16); };
      enc.sheets = [&](const tela_inputs&, const engine::Geometry& gg) {
        ++sheet_calls;
        return std::vector<engine::Sheet>{make_sheet(gg.sheets[0].height, gg.sheets[0].width)};
      };
      engine::Cache cache("test", std::move(enc));
      const auto r1 = cache.refresh(in, g, false);
      const auto r2 = cache.refresh(in, g, false);
      check::require(prompt_calls == 1 && sheet_calls == 1 && !r1.is_hit && r2.is_hit,
                     "I2V cache hit/miss and null absent encoders check");

      const model::Request req = engine::pack(r1.encoded, in, s);
      check::require(req.layout.segments.size() == 4 && !req.cond_video.empty() && req.cond_audio.empty(),
                     "I2V packed request mismatch");
    }

    {
      std::vector<std::uint8_t> r1(64 * 64 * 3, 10), r2(64 * 64 * 3, 20), r3(64 * 64 * 3, 30);
      std::vector<std::uint8_t> guide_rgb(22 * 64 * 64 * 3, 40);
      tela_picture pics[3] = {{r1.data(), 64, 64, 0.0}, {r2.data(), 64, 64, 0.0}, {r3.data(), 64, 64, 0.0}};
      tela_inputs in{};
      in.prompt = "<Picture 1> wearing <Picture 2> and <Picture 3> moving like <Video 1>";
      in.sheets = pics;
      in.sheet_count = 3;
      in.guide = guide_rgb.data();
      in.guide_frames = 22;
      in.guide_width = 64;
      in.guide_height = 64;
      in.guide_fps = 24.f;
      in.width = 128;
      in.height = 128;
      engine::PackSettings s;
      s.knots = {1.0f, 0.0f};
      s.audio_mode = engine::AudioMode::none;
      const engine::Geometry g = engine::geometry(in, s);
      check::require(g.sheets.size() == 3 && g.guides.size() == 1 && g.guides[0].frames == 22, "Multi-Ref Ref2VA geometry mismatch");
      engine::Encoded e;
      e.prompt = make_prompt(40);
      for (const auto& sg : g.sheets) e.sheets.push_back(make_sheet(sg.height, sg.width));
      e.guides = {make_guide(g.guides[0].frames, g.guides[0].height, g.guides[0].width)};
      const model::Request req = engine::pack(e, in, s);
      check::require(req.layout.segments.size() == 7, "Multi-Ref Ref2VA expects text + 3 sheets + guide + audio + video");
    }

    {
      tela_inputs in{};
      in.prompt = "a detailed cinematic shot";
      in.frames = 1;
      in.width = 256;
      in.height = 256;
      engine::PackSettings s;
      s.knots = {1.0f, 0.0f};
      engine::Encoded e;
      e.prompt = make_prompt(30);
      const model::Request r = engine::pack(e, in, s);
      const engine::Prompt neg = make_prompt(12);
      const layout::Layout ul = engine::build_uncond_layout(r.layout, neg);
      check::require(ul.rows == r.layout.rows - 30 + 12, "CFG uncond layout row count mismatch");
      check::require(ul.segments[0].end == 12 && ul.segments[1].kind == layout::Kind::video,
                     "CFG uncond layout segments mismatch");
      const int v_cond_er = r.layout.engine_row[r.layout.segments[1].begin];
      const int v_uncond_er = ul.engine_row[ul.segments[1].begin];
      check::require(std::abs((ul.positions[std::size_t(v_uncond_er) * 3] - r.layout.positions[std::size_t(v_cond_er) * 3]) -
                              (-18.0)) < 1e-12,
                     "CFG uncond layout temporal cursor shift must equal neg_rows - cond_rows");
      check::require(ul.positions[std::size_t(v_uncond_er) * 3 + 1] == r.layout.positions[std::size_t(v_cond_er) * 3 + 1] &&
                         ul.positions[std::size_t(v_uncond_er) * 3 + 2] == r.layout.positions[std::size_t(v_cond_er) * 3 + 2],
                     "CFG uncond layout spatial positions must stay identical");
    }

    {
      const auto s2 = model::shifted_schedule(2, 12.f);
      check::require(s2.size() == 3, "2-step pi-Flow needs 3 sigmas");
      check::require(s2[0] == 1.f, "2-step pi-H3 1.5 sigma[0] must be 1.0");
      check::require(std::abs(s2[1] - float(6.0 / 7.0)) < 1e-6f, "2-step pi-H3 1.5 sigma[1] mismatch");
      check::require(s2[2] == 0.f, "2-step sigma[2] must be 0");

      const auto s4 = model::shifted_schedule(4, 12.f);
      check::require(s4.size() == 5 && s4[4] == 0.f, "4-step pi-Flow needs 5 sigmas ending in 0");
      for (std::size_t i = 1; i < s4.size(); ++i)
        check::require(s4[i] < s4[i - 1], "4-step pi-Flow sigmas must strictly decrease");
      check::require(s4[0] == 1.f, "4-step pi-H3 1.5 sigma[0] must be 1.0");
      check::require(std::abs(s4[1] - float(30.0 / 31.0)) < 1e-6f, "4-step pi-H3 1.5 sigma[1] mismatch");
      check::require(std::abs(s4[2] - 0.9f) < 1e-6f, "4-step pi-H3 1.5 sigma[2] mismatch");
      check::require(std::abs(s4[3] - float(2.0 / 3.0)) < 1e-6f, "4-step pi-H3 1.5 sigma[3] mismatch");

      const auto s4_custom = model::shifted_schedule(4, 12.f, 0.96f, 0.6f);
      check::require(s4_custom.size() == 5 && s4_custom[4] == 0.f, "custom pi-Flow needs 5 sigmas");
      check::require(std::abs(s4_custom[0] - (12.f * 0.96f / (1.f + 11.f * 0.96f))) < 1e-6f,
                     "custom pi-Flow max_raw_t override mismatch");

      const std::vector<float> s6_zero{1.f, 0.8f, 0.6f, 0.4f, 0.2f, 0.1f, 0.f};
      const std::vector<float> s1_nonzero{1.f, 0.5f};
      check::require(model::noise_count(model::Sampler::lcm, s6_zero) == 5, "LCM noise count");
      check::require(model::noise_count(model::Sampler::euler, s6_zero) == 0, "Euler noise count must be 0");
      check::require(model::noise_count(model::Sampler::piflow, s4) == 0, "piFlow noise count must be 0");
      check::require(model::noise_count(model::Sampler::lcm, s1_nonzero) == 1, "1-step nonzero terminal LCM noise count");
      check::require(model::noise_count(model::Sampler::euler, s1_nonzero) == 0, "1-step nonzero terminal Euler noise count");

      {
        tela_inputs pin{};
        pin.prompt = "minimal test";
        pin.frames = 1;
        pin.width = 256;
        pin.height = 256;
        engine::Encoded pe;
        pe.prompt = make_prompt(8);
        for (const auto& [name, smp] : model::sampler_names) {
          engine::PackSettings ps;
          ps.knots = s1_nonzero;
          ps.sampler = smp;
          const model::Request pr = engine::pack(pe, pin, ps);
          const std::size_t want = model::needs_step_noise(smp) ? 1 : 0;
          check::require(pr.step_noise_video.size() == want && pr.step_noise_audio.size() == want,
                         std::string("pack 1-step nonzero terminal noise count mismatch for ") + std::string(name));
        }
      }

      check::require(model::SolH3DWDHead::output_frames(1) == 1 &&
                         model::SolH3DWDHead::output_frames(2) == 5 &&
                         model::SolH3DWDHead::output_frames(7) == 22 &&
                         model::SolH3DWDHead::output_frames(22) == 73 &&
                         model::SolH3DWDHead::output_frames(37) == 124,
                     "SolH3DWDHead::output_frames mismatch");
      std::printf("pi-Flow 2-step sigmas=[%.6f, %.6f, %.1f] 4-step=[%.6f..%.6f, 0.0] ok\n",
                  s2[0], s2[1], s2[2], s4[0], s4[3]);
    }

    {
      check::ScratchDir scratch("modalities_write_image");
      const int w = 64, h = 48;
      std::vector<std::uint8_t> rgb(std::size_t(w) * h * 3);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const std::size_t i = (std::size_t(y) * w + x) * 3;
          rgb[i + 0] = std::uint8_t((x * 4) & 255);
          rgb[i + 1] = std::uint8_t((y * 5) & 255);
          rgb[i + 2] = std::uint8_t(((x + y) * 3) & 255);
        }
      }
      tela_outputs out{};
      out.frames = rgb.data();
      out.frame_count = 1;
      out.width = w;
      out.height = h;

      const fs::path png = scratch.dir / "s10_01_test_image.png";
      const fs::path jpg = scratch.dir / "s10_01_test_image.jpg";
      engine::write_image(out, png);
      const engine::Picture back_png = engine::read_picture(png);
      check::require(back_png.width == w && back_png.height == h && back_png.rgb == rgb,
                     "write_image PNG round-trip must be bit-exact lossless");
      engine::write_image(out, jpg);
      const engine::Picture back_jpg = engine::read_picture(jpg);
      check::require(back_jpg.width == w && back_jpg.height == h, "write_image JPG dimensions mismatch");
      std::printf("media::write_image PNG (bit-exact lossless) + JPG ok\n");
    }
  });
}
