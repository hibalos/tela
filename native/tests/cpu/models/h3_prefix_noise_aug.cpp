#include "common/bf16_support.h"

#include "core/safetensors.h"
#include "engine/options.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

using check::TempDir;

struct SyntheticFixture {
  float audio_dummy = 0.f;
  tela_inputs in{};
  engine::PackSettings settings;
  engine::Encoded enc;
};

SyntheticFixture make_fixture(int frames = 22, bool with_guide = true, bool with_cfg = false, bool with_extend = false) {
  SyntheticFixture fx;
  fx.in.width = 256;
  fx.in.height = 256;
  fx.in.frames = frames;
  fx.in.sheet_width = 64;
  fx.in.sheet_height = 64;
  fx.in.seed = 42;
  if (with_guide) {
    fx.in.guide_frames = frames;
    fx.in.guide_width = 64;
    fx.in.guide_height = 64;
    fx.in.guide_fps = 24.f;
    fx.in.audio = &fx.audio_dummy;
    fx.in.audio_samples = 48000;
    fx.in.audio_rate = 48000;
    fx.in.audio_channels = 2;
  } else {
    fx.settings.audio_mode = engine::AudioMode::generate;
  }
  if (with_cfg) fx.in.cfg_scale = 4.5f;
  fx.settings.knots = {1.0f, 0.8f, 0.05f, 0.02f, 5e-4f, 0.0f};
  if (with_extend) fx.settings.audio_mode = engine::AudioMode::generate;

  const engine::Geometry g = engine::geometry(fx.in, fx.settings);
  fx.enc.prompt.tags.assign(8, 1);
  fx.enc.prompt.states.resize(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f));
  if (with_cfg) {
    fx.enc.prompt_neg.tags.assign(6, 1);
    fx.enc.prompt_neg.states.resize(std::size_t(6) * model::text_dim, __nv_bfloat16(0.f));
  }
  const int sh = g.sheet_height / 16, sw = g.sheet_width / 16;
  fx.enc.sheet = {std::vector<float>(std::size_t(model::latent_channels) * sh * sw, 0.25f), sh, sw};
  if (with_guide) {
    const int gt = engine::latent_frames(g.guides[0].frames);
    const int gh = g.guides[0].height / 16, gw = g.guides[0].width / 16;
    fx.enc.guides = {{std::vector<float>(std::size_t(model::latent_channels) * gt * gh * gw, -0.2f), gt, gh, gw}};
    fx.enc.sound.target = {std::vector<float>(std::size_t(64) * g.audio_t, 0.1f), g.audio_t};
    fx.enc.sound.guide_refs = {{std::vector<float>(std::size_t(64) * g.guides[0].audio.reference_t, 0.2f),
                                g.guides[0].audio.reference_t}};
  }
  if (with_extend) {
    engine::Keyframe kf;
    kf.frame_index = 0;
    kf.t = 2;
    kf.h = g.height / 16;
    kf.w = g.width / 16;
    kf.latent.assign(std::size_t(model::latent_channels) * kf.t * kf.h * kf.w, 0.35f);
    kf.is_mask_bridge = true;
    fx.enc.keyframes.push_back(std::move(kf));
  }
  return fx;
}

float range_timestep_for(const model::Modulation& mod, int row) {
  for (const norm::Range& rng : mod.ranges) {
    if (row >= rng.begin && row < rng.end) {
      const int idx = rng.mod / model::modalities;
      require(idx >= 0 && idx < int(mod.timesteps.size()), "range mod timestep index in bounds");
      return mod.timesteps[std::size_t(idx)];
    }
  }
  require(false, "row not covered by any modulation range");
  return 0.f;
}

const layout::Segment& find_segment(const layout::Layout& lay, layout::Kind kind) {
  const auto it = std::find_if(lay.segments.begin(), lay.segments.end(),
                               [&](const layout::Segment& s) { return s.kind == kind; });
  require(it != lay.segments.end(), "expected segment kind in layout");
  return *it;
}

void test_pinned_video_timestep_math() {
  using model::k_visual_pin;
  using model::pinned_video_timestep;

  require(k_visual_pin == 0.999f, "k_visual_pin is 0.999f");
  require(pinned_video_timestep(0.f, 0.8f) == 0.999f, "aug=0 legacy returns 0.999f when sigma > 1e-3");
  require(pinned_video_timestep(0.f, 5e-4f) == 1.f - 5e-4f, "aug=0 returns t_v when sigma < 1e-3");
  require(pinned_video_timestep(0.f, 0.f) == 1.f - 1e-6f, "aug=0 clamps sigma=0 to 1e-6");
  require(pinned_video_timestep(0.f, 0.8f, 1.0f) == 1.0f, "aug=0 respects default_pin=1.0f");

  require(pinned_video_timestep(0.05f, 0.8f) == 0.95f, "sigma_v > aug returns 1 - aug");
  require(pinned_video_timestep(0.05f, 0.05f) == 0.95f, "sigma_v == aug returns 1 - aug == t_v");
  require(pinned_video_timestep(0.05f, 0.02f) == 0.98f, "sigma_v < aug clamps to t_v");
  require(pinned_video_timestep(0.05f, 5e-4f) == 1.f - 5e-4f, "sigma_v < 1e-3 returns t_v");
  require(pinned_video_timestep(0.05f, 0.8f, 1.0f) == 0.95f, "aug=0.05 with default_pin=1.0f returns 0.95f");
  require(pinned_video_timestep(5e-4f, 0.8f, k_visual_pin) == k_visual_pin,
          "aug < 1 - default_pin caps at default_pin");
  require(pinned_video_timestep(-0.1f, 0.8f) == k_visual_pin, "negative aug falls back to legacy");
  require(pinned_video_timestep(std::numeric_limits<float>::quiet_NaN(), 0.8f) == k_visual_pin,
          "NaN aug falls back to legacy");
}

void test_assign_modulation_oracle() {
  SyntheticFixture fx = make_fixture(22, true, false, false);
  {
    const engine::Geometry g = engine::geometry(fx.in, fx.settings);
    engine::Keyframe kf;
    kf.frame_index = 0;
    kf.t = 1;
    kf.h = g.height / 16;
    kf.w = g.width / 16;
    kf.latent.assign(std::size_t(model::latent_channels) * kf.h * kf.w, 0.4f);
    kf.is_mask_bridge = false;
    fx.enc.keyframes.push_back(std::move(kf));
  }
  fx.settings.prefix_noise_aug = 0.05f;
  model::Request r = engine::pack(fx.enc, fx.in, fx.settings);
  require(r.prefix_noise_aug == 0.05f, "pack propagates prefix_noise_aug");

  const int pin_t = 2;
  const std::size_t hw = std::size_t(r.video_h) * std::size_t(r.video_w);
  const int patches = (r.video_h / 2) * (r.video_w / 2);
  r.mask_video.assign(std::size_t(model::latent_channels) * r.video_t * hw, 1.f);
  for (int c = 0; c < model::latent_channels; ++c)
    for (int t = 0; t < pin_t; ++t)
      std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + t) * hw, hw, 0.f);

  const layout::Segment& video = find_segment(r.layout, layout::Kind::video);
  const layout::Segment& ref_img = find_segment(r.layout, layout::Kind::ref_img);
  const layout::Segment& cond = find_segment(r.layout, layout::Kind::cond);
  const int v_first = r.layout.engine_row[video.begin];
  const int ref_row = r.layout.engine_row[ref_img.begin];
  const int cond_row = r.layout.engine_row[cond.begin];

  {
    const model::Modulation m = model::assign_modulation(r, 0.8f);
    require(range_timestep_for(m, v_first) == 0.95f, "sigma > aug: mask_video==0 gets t_pin=0.95");
    require(range_timestep_for(m, v_first + pin_t * patches) == 1.f - 0.8f, "sigma > aug: mask_video==1 gets t_v");
    require(range_timestep_for(m, ref_row) == model::k_visual_pin, "sigma > aug: ref_img stays at 0.999");
    require(range_timestep_for(m, cond_row) == model::k_visual_pin, "sigma > aug: cond stays at 0.999");
    require(m.video_head_t.size() == std::size_t(r.video_t) * patches, "video_head_t populated for mixed mask");
    require(m.timesteps[std::size_t(m.video_head_t[0])] == 0.95f, "video_head_t pinned entry is t_pin");
    require(m.timesteps[std::size_t(m.video_head_t[std::size_t(pin_t) * patches])] == 1.f - 0.8f,
            "video_head_t active entry is t_v");
  }
  {
    const model::Modulation m = model::assign_modulation(r, 0.05f);
    require(range_timestep_for(m, v_first) == 1.f - 0.05f, "sigma == aug: pinned matches t_v=0.95");
    require(range_timestep_for(m, v_first + pin_t * patches) == 1.f - 0.05f, "sigma == aug: active matches t_v=0.95");
    require(range_timestep_for(m, ref_row) == model::k_visual_pin, "sigma == aug: ref_img stays at 0.999");
  }
  {
    const model::Modulation m = model::assign_modulation(r, 0.02f);
    require(range_timestep_for(m, v_first) == 1.f - 0.02f, "sigma < aug: pinned clamps to t_v=0.98");
    require(range_timestep_for(m, v_first + pin_t * patches) == 1.f - 0.02f, "sigma < aug: active is t_v=0.98");
    require(range_timestep_for(m, ref_row) == model::k_visual_pin, "sigma < aug: ref_img stays at 0.999");
  }
  {
    const model::Modulation m = model::assign_modulation(r, 5e-4f);
    const float tv = 1.f - 5e-4f;
    require(range_timestep_for(m, v_first) == tv, "sigma < 1e-3: pinned is t_v");
    require(range_timestep_for(m, ref_row) == tv, "sigma < 1e-3: ref_img rises to t_v");
  }
  {
    model::Request r_vis1 = r;
    r_vis1.visual_aug = 1.0f;
    const model::Modulation m = model::assign_modulation(r_vis1, 0.8f);
    require(range_timestep_for(m, v_first) == 0.95f, "visual_aug=1.0: pinned video still uses t_pin=0.95");
    require(range_timestep_for(m, ref_row) == 1.0f, "visual_aug=1.0: ref_img stays at visual_aug=1.0");
  }
  {
    model::Request r_legacy = r;
    r_legacy.prefix_noise_aug = 0.f;
    const model::Modulation m = model::assign_modulation(r_legacy, 0.8f);
    require(range_timestep_for(m, v_first) == model::k_visual_pin, "aug=0 legacy: pinned video is 0.999");
    require(range_timestep_for(m, ref_row) == model::k_visual_pin, "aug=0 legacy: ref_img is 0.999");
  }
}

void test_cfg_extend_modulation() {
  SyntheticFixture fx = make_fixture(22, false, true, true);
  fx.settings.prefix_noise_aug = 0.07f;
  const model::Request r = engine::pack(fx.enc, fx.in, fx.settings);
  require(r.has_cfg(), "CFG enabled on extend fixture");
  require(r.prefix_noise_aug == 0.07f, "pack propagates prefix_noise_aug on CFG+extend");
  require(!r.mask_video.empty() && r.mask_video.front() == 0.f && r.mask_video.back() == 1.f,
          "extend mask bridge pins prefix and opens suffix");

  model::Request u_req = r;
  u_req.layout = r.layout_uncond;
  u_req.layout_no_kf = r.layout_uncond_no_kf;
  const model::Modulation cond_m = model::assign_modulation(r, 0.8f);
  const model::Modulation uncond_m = model::assign_modulation(u_req, 0.8f);
  require(cond_m.timesteps == uncond_m.timesteps, "CFG cond and uncond share identical modulation timesteps");

  const float want_pin = model::pinned_video_timestep(0.07f, 0.8f);
  const int v_cond = r.layout.engine_row[find_segment(r.layout, layout::Kind::video).begin];
  const int v_uncond = u_req.layout.engine_row[find_segment(u_req.layout, layout::Kind::video).begin];
  const int ref_cond = r.layout.engine_row[find_segment(r.layout, layout::Kind::ref_img).begin];
  const int ref_uncond = u_req.layout.engine_row[find_segment(u_req.layout, layout::Kind::ref_img).begin];
  require(range_timestep_for(cond_m, v_cond) == want_pin && range_timestep_for(uncond_m, v_uncond) == want_pin,
          "CFG+extend pinned video gets t_pin in both branches");
  require(range_timestep_for(cond_m, ref_cond) == model::k_visual_pin &&
              range_timestep_for(uncond_m, ref_uncond) == model::k_visual_pin,
          "CFG+extend ref_img stays at 0.999 in both branches");
}

void test_pack_and_windowed_propagation() {
  SyntheticFixture fx = make_fixture(56, false, false, false);
  const engine::Geometry g = engine::geometry(fx.in, fx.settings);
  const engine::WindowPlan wp = engine::plan_windows(g.video_t, g.audio_t, 0, 22, 5);
  require(wp.is_windowed() && wp.windows.size() >= 2, "window plan splits 56-frame clip into >=2 windows");

  fx.settings.prefix_noise_aug = 0.f;
  const engine::WindowPackContext w0 = engine::pack_windows(fx.enc, fx.in, fx.settings, wp, false);
  fx.settings.prefix_noise_aug = 0.05f;
  const engine::WindowPackContext w1 = engine::pack_windows(fx.enc, fx.in, fx.settings, wp, false);
  require(w0.base_request.prefix_noise_aug == 0.f && w1.base_request.prefix_noise_aug == 0.05f,
          "pack_windows propagates prefix_noise_aug into base_request");

  const int steps = int(w1.base_request.sigmas.size()) - 1;
  const engine::WindowSchedule ws =
      engine::resolve_window_schedule({engine::WindowBlendMode::pin, -1, 0}, steps, false);
  const std::vector<engine::WindowPins> pins = engine::plan_window_pins(wp, ws);
  auto to_ctx_windows = [&](const engine::WindowPackContext& ctx) {
    std::vector<model::ContextWindow> wins(ctx.windows.size());
    for (std::size_t i = 0; i < ctx.windows.size(); ++i) {
      wins[i].layout = ctx.windows[i].layout;
      wins[i].cond_video = ctx.windows[i].cond_video;
      wins[i].cond_audio = ctx.windows[i].cond_audio;
      wins[i].text = ctx.windows[i].text;
      wins[i].video_begin = wp.windows[i].video_begin;
      wins[i].video_len = wp.windows[i].video_len;
      wins[i].audio_begin = wp.windows[i].audio_begin;
      wins[i].audio_len = wp.windows[i].audio_len;
      wins[i].video_weights = wp.windows[i].video_weights;
      wins[i].audio_weights = wp.windows[i].audio_weights;
      wins[i].pin_video = pins[i].video;
      wins[i].pin_audio = pins[i].audio;
    }
    return wins;
  };
  const std::vector<model::ContextWindow> wins0 = to_ctx_windows(w0);
  const std::vector<model::ContextWindow> wins1 = to_ctx_windows(w1);

  const model::Request single = model::make_window_request(w1.base_request, wins1[1]);
  require(single.prefix_noise_aug == 0.05f, "single-window make_window_request propagates prefix_noise_aug");

  const model::Request req0 = model::make_window_request(w0.base_request, wins0, ws.seq_steps);
  const model::Request req1 = model::make_window_request(w1.base_request, wins1, ws.seq_steps);
  require(req1.prefix_noise_aug == 0.05f, "multi-window make_window_request propagates prefix_noise_aug");
  require(req1.min_timesteps == req0.min_timesteps + 1,
          "make_window_request min_timesteps grows by 1 for distinct t_pin when ref_img is present");
}

void test_options_and_canvas_guards() {
  const auto defs = model::option_defs();
  const auto it = std::find_if(defs.begin(), defs.end(),
                               [](const engine::OptionDef& d) { return d.key == "prefix-noise-aug"; });
  require(it != defs.end() && it->kind == engine::OptionKind::number && it->http == engine::HttpPolicy::allow,
          "prefix-noise-aug registered in H3 option_defs as number + HttpPolicy::allow");

  const auto parse_h3 = [](std::initializer_list<std::string_view> pairs) {
    std::vector<std::string_view> v(pairs);
    return model::parse(v);
  };
  require(parse_h3({}).pack.prefix_noise_aug == 0.f, "default prefix_noise_aug is 0");
  require(parse_h3({"prefix-noise-aug=0"}).pack.prefix_noise_aug == 0.f, "parses 0");
  require(parse_h3({"prefix-noise-aug=0.05"}).pack.prefix_noise_aug == 0.05f, "parses 0.05");
  require(parse_h3({"prefix-noise-aug=0.5"}).pack.prefix_noise_aug == 0.5f, "parses 0.5 upper bound");
  require(parse_h3({"prefix-noise-aug=0.1", "reset=on"}).pack.prefix_noise_aug == 0.f, "reset=on clears prefix_noise_aug");

  for (const char* bad : {"prefix-noise-aug=-0.01", "prefix-noise-aug=-1e-6", "prefix-noise-aug=0.5001",
                          "prefix-noise-aug=1.0", "prefix-noise-aug=NaN", "prefix-noise-aug=nan",
                          "prefix-noise-aug=Inf", "prefix-noise-aug=-Inf", "prefix-noise-aug=bogus",
                          "prefix-noise-aug="}) {
    const std::string err = error_of([&] { (void)parse_h3({bad}); });
    require(!err.empty(), std::string("rejected invalid option: ") + bad);
  }

  for (const auto& pair : std::array<std::pair<const char*, std::vector<std::string_view>>, 5>{{
           {"dub", {"dub=clip.mp4", "prefix-noise-aug=0.05"}},
           {"canvas", {"canvas=frame.png", "prefix-noise-aug=0.05"}},
           {"mask_only", {"mask=mask.png", "prefix-noise-aug=0.05"}},
           {"canvas_mask", {"canvas=frame.png", "mask=mask.png", "prefix-noise-aug=0.05"}},
           {"facefix", {"canvas=frame.png", "mask=mask.png", "facefix=on", "prefix-noise-aug=0.05"}},
       }}) {
    const model::Options o = model::parse(pair.second);
    const std::string err = error_of([&] { models::h3::check_canvas_options(o); });
    require(err.find("prefix-noise-aug") != std::string::npos,
            std::string("check_canvas_options rejects prefix-noise-aug with ") + pair.first + " (got: " + err + ")");
  }
}

void test_upscale_two_stage_reset() {
  engine::Geometry g1;
  g1.width = 512;
  g1.height = 512;
  g1.frames = 22;
  g1.video_t = 7;
  g1.audio_t = 37;

  models::h3::TwoStagePlan plan;
  plan.active = true;
  plan.stage2_knots = {0.5f, 0.f};

  for (const model::LatentUpscaleMode mode :
       {model::LatentUpscaleMode::split, model::LatentUpscaleMode::refine, model::LatentUpscaleMode::refvsr}) {
    model::Options opts;
    opts.latent_upscaler.checkpoint = "up.safetensors";
    opts.latent_upscaler.mode = mode;
    opts.latent_upscaler.denoise = 0.5f;
    engine::PackSettings base;
    base.prefix_noise_aug = 0.08f;
    base.denoise = 0.7f;
    base.resume_step = 2;
    const engine::PackSettings s2 = models::h3::stage2_pack_settings(opts, plan, g1, base, true);
    require(s2.prefix_noise_aug == 0.f, "stage2_pack_settings resets prefix_noise_aug to 0 across all two-stage modes");
  }

  model::Model model;
  model.weights.head.kind = model::HeadKind::plain;
  for (const char* lu_spec : {"up.safetensors:2+1:x2", "up.safetensors:denoise=0.5:x2"}) {
    std::vector<std::string_view> args = {"knots=1.0,0.8,0.4,0.0", "prefix-noise-aug=0.08", "audio=generate"};
    const std::string lu_arg = std::string("latent-upscaler=") + lu_spec;
    args.push_back(lu_arg);
    const model::Options opts = model::parse(args);
    models::h3::RenderState st;
    st.eff.width = 512;
    st.eff.height = 512;
    st.eff.frames = 22;
    st.eff.cfg_scale = 1.0f;
    st.eff_pack = opts.pack;
    st.geometry = engine::geometry(st.eff, st.eff_pack);
    models::h3::check_two_stage_upfront(opts, model, st);
    require(st.two_stage.active && st.eff_pack.prefix_noise_aug == 0.08f,
            std::string("check_two_stage_upfront succeeds and preserves stage-1 aug for ") + lu_spec);
  }
}

void test_request_roundtrip_and_legacy() {
  TempDir tmp("req");
  SyntheticFixture fx = make_fixture(22, true, false, false);

  fx.settings.prefix_noise_aug = 0.f;
  const model::Request r_zero = engine::pack(fx.enc, fx.in, fx.settings);
  const fs::path legacy_path = tmp.dir / "legacy.safetensors";
  engine::request::write(r_zero, legacy_path);
  {
    const Safetensors st(legacy_path);
    require(!st.has("prefix_noise_aug"), "prefix_noise_aug == 0 is omitted from serialized request");
  }
  const model::Request r_legacy_read = engine::request::read(legacy_path);
  require(r_legacy_read.prefix_noise_aug == 0.f, "legacy request without prefix_noise_aug defaults to 0");

  fx.settings.prefix_noise_aug = 0.08f;
  const model::Request r_aug = engine::pack(fx.enc, fx.in, fx.settings);
  const fs::path aug_path = tmp.dir / "aug.safetensors";
  engine::request::write(r_aug, aug_path);
  {
    const Safetensors st(aug_path);
    require(st.has("prefix_noise_aug"), "prefix_noise_aug > 0 is serialized in request");
  }
  const model::Request r_aug_read = engine::request::read(aug_path);
  require(r_aug_read.prefix_noise_aug == 0.08f, "prefix_noise_aug round-trips bit-exact");

  for (const float bad : {-0.01f, 0.5001f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
    model::Request r_bad = r_zero;
    r_bad.prefix_noise_aug = bad;
    require(!error_of([&] { engine::request::write(r_bad, tmp.dir / "bad.safetensors"); }).empty(),
            "request::write rejects out-of-range or non-finite prefix_noise_aug");
  }

  {
    const Safetensors base_st(legacy_path);
    for (const float bad : {-0.05f, 0.6f, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
      std::vector<std::pair<std::string, TensorView>> tensors;
      for (const std::string& name : base_st.names()) tensors.emplace_back(name, base_st.at(name));
      tensors.emplace_back(
          "prefix_noise_aug",
          TensorView{Dtype::f32, {}, reinterpret_cast<const std::byte*>(&bad), sizeof(float)});
      const fs::path corrupt_path = tmp.dir / "corrupt.safetensors";
      write_safetensors(corrupt_path, tensors);
      require(!error_of([&] { (void)engine::request::read(corrupt_path); }).empty(),
              "request::read rejects corrupt prefix_noise_aug scalar");
    }
  }
}

}

int main() {
  return check::run("h3_prefix_noise_aug", [] {
    test_pinned_video_timestep_math();
    test_assign_modulation_oracle();
    test_cfg_extend_modulation();
    test_pack_and_windowed_propagation();
    test_options_and_canvas_guards();
    test_upscale_two_stage_reset();
    test_request_roundtrip_and_legacy();
  });
}
