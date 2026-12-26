#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

using namespace tela;

int main() {
  return check::run("model_modulation", [] {
    {
      float audio_dummy = 0.f;
      tela_inputs syn_in{};
      syn_in.guide_frames = 22, syn_in.guide_width = 64, syn_in.guide_height = 64, syn_in.guide_fps = 24.f;
      syn_in.sheet_width = 64, syn_in.sheet_height = 64;
      syn_in.width = 512, syn_in.height = 512, syn_in.frames = 22;
      syn_in.audio = &audio_dummy, syn_in.audio_samples = 48000, syn_in.audio_rate = 48000, syn_in.audio_channels = 2;
      syn_in.seed = 42;
      engine::PackSettings syn_s;
      syn_s.knots = {1.f, 0.8f, 0.5f, 0.f};
      const engine::Geometry syn_g = engine::geometry(syn_in, syn_s);
      engine::Encoded syn_enc;
      syn_enc.prompt.tags.assign(8, 1);
      syn_enc.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f));
      const int sh = syn_g.sheet_height / 16, sw = syn_g.sheet_width / 16;
      const int gt = engine::latent_frames(syn_g.guides[0].frames);
      const int gh = syn_g.guides[0].height / 16, gw = syn_g.guides[0].width / 16;
      syn_enc.sheet = {std::vector<float>(std::size_t(24) * sh * sw, 0.2f), sh, sw};
      syn_enc.guides = {{std::vector<float>(std::size_t(24) * gt * gh * gw, -0.2f), gt, gh, gw}};
      syn_enc.sound.target = {std::vector<float>(std::size_t(64) * syn_g.audio_t, 0.1f), syn_g.audio_t};
      syn_enc.sound.guide_refs = {{std::vector<float>(std::size_t(64) * syn_g.guides[0].audio.reference_t, 0.2f),
                                   syn_g.guides[0].audio.reference_t}};

      model::Request r = engine::pack(syn_enc, syn_in, syn_s);
      const std::vector<layout::Segment>& segments = r.layout.segments;
      const auto video = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
      const auto audio = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });
      check::require(video != segments.end() && audio != segments.end(), "synthetic request has video and audio");

      r.mask_audio.assign(r.mask_audio.size(), 1.f);
      const model::Modulation free_audio = model::assign_modulation(r, r.sigmas[1]);
      const auto audio_range = std::find_if(
          free_audio.ranges.begin(), free_audio.ranges.end(),
          [&](const norm::Range& range) { return range.end - range.begin == audio->end - audio->begin; });
      check::require(audio_range != free_audio.ranges.end() && free_audio.audio_t == 1 && audio_range->mod == 1 * 3 + 2,
                     "an unmasked audio stream is on its own timestep");

      const int pin_t = 2;
      const std::size_t spatial = std::size_t(r.video_h) * std::size_t(r.video_w);
      r.mask_video.assign(std::size_t(model::latent_channels) * r.video_t * spatial, 1.f);
      for (int c = 0; c < model::latent_channels; ++c)
        for (int t = 0; t < pin_t; ++t)
          std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + t) * spatial, spatial, 0.f);
      const model::Modulation prefix_mod = model::assign_modulation(r, r.sigmas[1]);
      const int patches = (r.video_h / 2) * (r.video_w / 2);
      const int v_first = r.layout.engine_row[video->begin];
      const auto r_pin = std::find_if(prefix_mod.ranges.begin(), prefix_mod.ranges.end(),
                                      [&](const norm::Range& rng) { return rng.begin == v_first; });
      const auto r_act = std::find_if(prefix_mod.ranges.begin(), prefix_mod.ranges.end(),
                                      [&](const norm::Range& rng) { return rng.begin == v_first + pin_t * patches; });
      check::require(r_pin != prefix_mod.ranges.end() && r_pin->end == v_first + pin_t * patches,
                     "pinned prefix video range covers [0, pin_t)");
      check::require(r_act != prefix_mod.ranges.end() && r_act->end == v_first + r.video_t * patches,
                     "active suffix video range covers [pin_t, T)");
      check::require(r_pin->mod != r_act->mod && r_act->mod == prefix_mod.video_t * 3 + 0,
                     "pinned prefix and active suffix use distinct video modulation rows");

      {
        model::Request a_req = r;
        a_req.mask_video.clear();
        const int pin_a = 10;
        const std::size_t a_lanes = std::size_t(model::audio_in) * model::audio_streams;
        a_req.mask_audio.assign(a_lanes * a_req.audio_t, 1.f);
        for (std::size_t l = 0; l < a_lanes; ++l)
          std::fill_n(a_req.mask_audio.data() + l * a_req.audio_t, pin_a, 0.f);
        const model::Modulation am = model::assign_modulation(a_req, r.sigmas[1]);
        const int a_first = r.layout.engine_row[audio->begin], a_end = a_first + (audio->end - audio->begin);
        std::vector<norm::Range> ar;
        for (const norm::Range& rng : am.ranges)
          if (rng.begin >= a_first && rng.end <= a_end) ar.push_back(rng);
        check::require(ar.size() == 4, "prefix-pinned stereo audio emits 4 ranges (2 per stream)");
        check::require(ar[0].begin == a_first && ar[0].end == a_first + pin_a &&
                           ar[1].begin == a_first + pin_a && ar[1].end == a_first + a_req.audio_t &&
                           ar[2].begin == a_first + a_req.audio_t && ar[2].end == a_first + a_req.audio_t + pin_a &&
                           ar[3].begin == a_first + a_req.audio_t + pin_a && ar[3].end == a_end,
                       "stereo audio ranges match channel-first layout [L_clean, L_active, R_clean, R_active]");
        check::require(ar[0].mod == ar[2].mod && ar[1].mod == ar[3].mod && ar[0].mod != ar[1].mod,
                       "both stereo streams share clean/active audio modulation rows");
      }

      r.mask_video.assign(r.mask_video.size(), 1.f);
      r.mask_video[0] = 0.f;
      const model::Modulation sp_mod = model::assign_modulation(r, r.sigmas[1]);
      check::require(sp_mod.row_mod.size() == std::size_t(r.layout.rows), "spatial mask builds row_mod[rows]");
      for (const norm::Range& rng : sp_mod.ranges)
        for (int row = rng.begin; row < rng.end; ++row)
          check::require(sp_mod.row_mod[std::size_t(row)] == rng.mod, "row_mod matches ranges at every row");

      const std::size_t vf = std::size_t(model::latent_channels) * r.video_t * spatial;
      r.mask_video.assign(vf, 0.f);
      for (int c = 0; c < model::latent_channels; ++c)
        for (int y = 0; y < r.video_h; ++y)
          for (int x = 0; x < r.video_w; ++x)
            if (x < r.video_w / 2)
              r.mask_video[((std::size_t(c) * r.video_t + 0) * r.video_h + y) * r.video_w + x] = 1.f;
      const model::Modulation half_mod = model::assign_modulation(r, r.sigmas[1]);
      check::require(half_mod.use_row_mod, "2D spatial mask enables O(1) row_mod lookup");
      check::require(half_mod.video_head_t.size() == std::size_t(r.video_t) * patches,
                     "2D spatial mask populates per-row video_head_t");
      check::require(half_mod.video_head_t[0] != half_mod.video_head_t[r.video_w / 2 - 1],
                     "active and preserved columns get distinct video_head_t indices");
    }
  });
}
