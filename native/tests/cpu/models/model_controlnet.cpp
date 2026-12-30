#include "common/test_support.h"
#include "common/controlnet_synth.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/common/sampler.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/controlnet.h"
#include "models/h3/options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using test_controlnet::FakeNet;
using test_controlnet::write_net;

namespace {

void expect_error(auto&& call, std::string_view part, const std::string& what) {
  const std::string message = check::error_of(call);
  require(message.find(part) != std::string::npos, what + ": expected an error with \"" + std::string(part) +
                                                        "\", got \"" + message + "\"");
}

void test_parse_spec() {
  using engine::ControlSchedule;
  using engine::ControlSpec;
  using engine::parse_control_spec;

  const ControlSpec bare = parse_control_spec("controlnet", "union.safetensors");
  require(bare.path == "union.safetensors" && bare.schedule == ControlSchedule{}, "bare file keeps the defaults");
  const ControlSpec full = parse_control_spec("controlnet", "union.safetensors:1.5:0.1:0.75");
  require(full.schedule == ControlSchedule{1.5f, 0.1f, 0.75f}, "strength, start and end parse in order");
  const ControlSpec gap = parse_control_spec("controlnet", "union.safetensors:1.5::0.6");
  require(gap.schedule == ControlSchedule{1.5f, 0.f, 0.6f}, "an empty field keeps its default");
  const ControlSpec win = parse_control_spec("controlnet", "C:\\models\\model_patches\\union.safetensors:2");
  require(win.path == "C:\\models\\model_patches\\union.safetensors" && win.schedule.strength == 2.f,
          "a Windows drive colon is part of the path");
  const ControlSpec drive_rel = parse_control_spec("controlnet", "C:union.safetensors:1.25:0.2:0.8");
  require(drive_rel.path == "C:union.safetensors" && drive_rel.schedule == ControlSchedule{1.25f, 0.2f, 0.8f},
          "drive-relative path preserves Windows drive colon");

  expect_error([] { parse_control_spec("controlnet", "union.safetensors:strong"); }, "not a number", "non-numeric strength");
  expect_error([] { parse_control_spec("controlnet", "union.safetensors:-1"); }, "0 or more", "negative strength");
  expect_error([] { parse_control_spec("controlnet", "union.safetensors:1:0:1.5"); }, "0 <= start <= end <= 1", "end above 1");
  expect_error([] { parse_control_spec("controlnet", "union.safetensors:1:0.8:0.2"); }, "start <= end", "start after end");
  expect_error([] { parse_control_spec("controlnet", "union.safetensors:1:0:1:9"); }, "file[:strength", "five fields");
  expect_error([] { parse_control_spec("controlnet", ":1.5"); }, "file[:strength", "empty file");
  expect_error([] { engine::validate_control_schedule({1.f, 0.8f, 0.2f}); }, "start <= end", "validate start > end");
  expect_error([] { engine::validate_control_schedule({std::numeric_limits<float>::quiet_NaN(), 0.f, 1.f}); },
               "finite", "validate NaN strength");
}

void test_engine_options_and_capability_gate() {
  const std::string_view pairs[] = {"controlnet=union.safetensors:1.5:0:0.75", "control=depth.mp4"};
  const engine::Options opts = engine::parse(pairs);
  require(opts.controlnet.path == "union.safetensors" && opts.control == "depth.mp4",
          "model-agnostic engine::parse handles controlnet and control");
  require(opts.controlnet.schedule == engine::ControlSchedule{1.5f, 0.f, 0.75f}, "schedule parses into engine::Options");

  const model::Options h3_opts = model::parse(opts);
  require(h3_opts.controlnet == opts.controlnet && h3_opts.control == opts.control,
          "tela::model::parse preserves engine controlnet and control");

  const std::string_view off[] = {"controlnet=union.safetensors:2", "control=depth.mp4", "controlnet=off", "control=none"};
  const engine::Options cleared = engine::parse(off);
  require(cleared.controlnet.empty() && cleared.control.empty(), "off/none clears controlnet and control");

  const engine::OptionDef* cn_def = engine::find_option("controlnet");
  const engine::OptionDef* ctrl_def = engine::find_option("control");
  require(cn_def != nullptr && cn_def->kind == engine::OptionKind::model_asset &&
              cn_def->http == engine::HttpMode::bare_model_id && cn_def->allow_colon_suffix &&
              cn_def->model_subdir != nullptr && std::string_view(cn_def->model_subdir) == "model_patches",
          "controlnet is registered in engine::option_defs with bare_model_id + allow_colon_suffix + model_patches");
  require(ctrl_def != nullptr && ctrl_def->kind == engine::OptionKind::media_input &&
              ctrl_def->http == engine::HttpMode::upload_only,
          "control is registered in engine::option_defs as upload_only media_input");

  for (const std::string_view removed : {"control-video", "control-strength", "control-start", "control-end"}) {
    require(engine::find_option(removed) == nullptr,
            "removed duplicate flag must not exist in engine::option_defs: " + std::string(removed));
    for (const engine::OptionDef& def : model::option_defs())
      require(def.key != removed, "removed duplicate flag must not exist in h3 option_defs: " + std::string(removed));
  }

  const engine::ModelSpec unsupported{.family = "seedvr2", .supports_controlnet = false};
  const engine::ModelSpec h3_image{.family = "h3", .supports_video = false, .supports_controlnet = false};
  const engine::ModelSpec tela_video{.family = "h3", .supports_video = true, .supports_controlnet = true};

  expect_error([&] { engine::validate_control(opts, unsupported, true); }, "does not support",
               "non-ControlNet model rejects --controlnet + --control");
  expect_error([&] { engine::validate_control(opts, h3_image, true); }, "does not support",
               "image-only H3 rejects --controlnet + --control");
  const std::string_view only_ctrl[] = {"control=depth.mp4"};
  expect_error([&] { engine::validate_control(engine::parse(only_ctrl), unsupported, true); },
               "does not support", "non-ControlNet model rejects bare --control");
  expect_error([&] { engine::validate_control(engine::parse(only_ctrl), tela_video, true); },
               "--controlnet", "bare --control on supported model needs --controlnet");
  const std::string_view only_net[] = {"controlnet=union.safetensors"};
  expect_error([&] { engine::validate_control(engine::parse(only_net), tela_video, true); },
               "--control", "bare --controlnet on supported model needs --control");
  require(check::error_of([&] { engine::validate_control(opts, tela_video, true); }).empty(),
          "valid controlnet + control passes on ControlNet-capable model");
  require(check::error_of([&] { engine::validate_control(engine::Options{}, unsupported, true); }).empty(),
          "unset controlnet passes on non-ControlNet model");
}

void test_fit_control_frames() {
  std::vector<std::uint8_t> two_frames(2 * 4 * 8 * 3, 0);
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 8; ++x) {
      const std::size_t p0 = (std::size_t(y) * 8 + x) * 3;
      const std::size_t p1 = (std::size_t(4 * 8) + std::size_t(y) * 8 + x) * 3;
      two_frames[p0 + 0] = 10;
      two_frames[p0 + 1] = 20;
      two_frames[p0 + 2] = 30;
      two_frames[p1 + 0] = 200;
      two_frames[p1 + 1] = 150;
      two_frames[p1 + 2] = 100;
    }

  const engine::ControlFrames held = engine::fit_control_frames(two_frames.data(), 2, 8, 4, 5, 4, 4);
  require(held.frames == 5 && held.width == 4 && held.height == 4 && held.held_last == 3 &&
              held.src_frames == 2 && held.src_width == 8 && held.src_height == 4,
          "short guide holds last frame to target frame count");
  require(held.rgb.size() == 5 * 4 * 4 * 3, "fitted buffer size matches target dims");
  const std::size_t fb = 4 * 4 * 3;
  require(held.rgb[0] == 10 && held.rgb[1] == 20 && held.rgb[2] == 30, "frame 0 keeps frame 0 pixels");
  for (int f = 1; f < 5; ++f) {
    require(held.rgb[std::size_t(f) * fb + 0] == 200 && held.rgb[std::size_t(f) * fb + 1] == 150 &&
                held.rgb[std::size_t(f) * fb + 2] == 100,
            "frames >= src_frames hold the last source frame");
  }

  const engine::ControlFrames truncated = engine::fit_control_frames(two_frames.data(), 2, 8, 4, 1, 4, 4);
  require(truncated.frames == 1 && truncated.held_last == 0 && truncated.rgb.size() == fb && truncated.rgb[0] == 10,
          "longer guide truncates to target frame count");

  expect_error([&] { (void)engine::fit_control_frames(nullptr, 1, 4, 4, 1, 4, 4); }, "invalid", "null rgb rejected");
}

model::ControlHeader probe(const fs::path& path) { return model::controlnet::probe(Safetensors(path), path); }

void test_probe(const fs::path& dir) {
  const model::ControlHeader v2 = probe(write_net(dir, "v2.safetensors", {}));
  require(v2.blocks == 10 && v2.in_channels == 49 && v2.curve_dim == model::curve_dim && v2.inpaint_post_norm,
          "v2: 10 blocks, 49 channels, curve_dim=8, post_norm");
  require(v2.injection_layers == std::vector<int>{0, 5, 10, 15, 20, 25, 30, 35, 40, 45}, "v2: layers from metadata");

  FakeNet v1;
  v1.blocks = 5, v1.metadata = {{"minimax_h3_fun_controlnet", "adaln_basis"}};
  const model::ControlHeader h1 = probe(write_net(dir, "v1.safetensors", v1));
  require(h1.blocks == 5 && !h1.inpaint_post_norm && h1.injection_layers == std::vector<int>{0, 10, 20, 30, 40},
          "v1: 5 blocks spread every 10 layers without places metadata, no post_norm");

  FakeNet custom;
  custom.blocks = 3, custom.metadata = {{"control_blocks_places", "[0, 2, 7]"}};
  require(probe(write_net(dir, "custom.safetensors", custom)).injection_layers == std::vector<int>{0, 2, 7},
          "custom places are honoured");

  const std::pair<std::string, std::string> bad_places[] = {
      {"[0, 5, 10]", "injection layers"},
      {"[1, 5, 10, 15, 20, 25, 30, 35, 40, 45]", "start at 0"},
      {"[0, 5, 5, 15, 20, 25, 30, 35, 40, 45]", "strictly increase"},
      {"[0, 5, 10, 15, 20, 25, 30, 35, 40, 50]", "outside [0, 50)"},
      {"[0, 5, 10, 15, 20, 25, 30, 35, 40, 5000000000]", "outside [0, 50)"},
      {"[-1, 5, 10, 15, 20, 25, 30, 35, 40, 45]", "outside [0, 50)"},
      {"{\"a\": 1}", "JSON array"}};
  for (const auto& [places, part] : bad_places) {
    FakeNet net;
    net.metadata = {{"control_blocks_places", places}};
    const fs::path path = write_net(dir, "bad_places.safetensors", net);
    expect_error([&] { probe(path); }, part, "places " + places);
  }

  FakeNet rank12;
  rank12.adaln_cols = 12;
  const model::ControlHeader h12 = probe(write_net(dir, "rank12_adaln.safetensors", rank12));
  require(h12.curve_dim == 12, "pruned rank-12 adaln_basis probes curve_dim=12");

  FakeNet wide;
  wide.adaln_cols = model::k_time_out_dim;
  const fs::path wide_path = write_net(dir, "wide_adaln.safetensors", wide);
  expect_error([&] { probe(wide_path); }, "adaln_basis", "unpruned time_embedder AdaLN width rejected");
  FakeNet other_form;
  other_form.metadata = {{"minimax_h3_fun_controlnet", "time_embedder"}};
  const fs::path other_path = write_net(dir, "other_form.safetensors", other_form);
  expect_error([&] { probe(other_path); }, "adaln_basis", "a non-basis AdaLN metadata form");

  FakeNet narrow;
  narrow.proj_cols = 4 * 16;
  const fs::path narrow_path = write_net(dir, "narrow.safetensors", narrow);
  expect_error([&] { probe(narrow_path); }, "control_proj_in", "fewer input channels than the latent");

  FakeNet many;
  many.blocks = 11, many.metadata = {};
  const fs::path many_path = write_net(dir, "many.safetensors", many);
  expect_error([&] { probe(many_path); }, "at most", "more control blocks than supported");

  for (const std::string key : {"control_proj_in.weight", "control_blocks.0.mlp.fc1.weight",
                                "control_blocks.0.attn.q_norm.weight"}) {
    FakeNet missing;
    missing.drop = {key};
    const fs::path path = write_net(dir, "missing.safetensors", missing);
    expect_error([&] { probe(path); }, "missing " + key, "missing " + key);
  }
}

model::Request scheduled(engine::ControlSchedule schedule, int steps, float shift) {
  model::Request r;
  r.control_latent.assign(1, 0.f);
  r.control = schedule;
  r.shift_video = shift;
  for (int i = 0; i < steps; ++i) {
    const float t = 1.f - float(i) / float(steps);
    r.sigmas.push_back(shift * t / (1.f + (shift - 1.f) * t));
  }
  r.sigmas.push_back(0.f);
  return r;
}

std::vector<int> active_steps(const model::Request& r) {
  std::vector<int> out;
  for (int s = 0; s + 1 < int(r.sigmas.size()); ++s)
    if (model::controlnet::is_on(r, r.sigmas[std::size_t(s)])) out.push_back(s);
  return out;
}

std::vector<int> range(int begin, int end) {
  std::vector<int> out;
  for (int i = begin; i < end; ++i) out.push_back(i);
  return out;
}

void test_schedule() {
  require(active_steps(scheduled({1.5f, 0.f, 1.f}, 20, 12.f)) == range(0, 20), "start 0 end 1: every step");
  require(active_steps(scheduled({1.5f, 0.f, 0.75f}, 20, 12.f)) == range(0, 16),
          "end 0.75 on 20 Euler steps (shift 12): the first 16 steps, the boundary step included");
  require(active_steps(scheduled({1.5f, 0.25f, 1.f}, 20, 12.f)) == range(5, 20), "start 0.25: from step 5");
  require(active_steps(scheduled({1.5f, 0.3f, 0.3f}, 10, 12.f)) == std::vector<int>{3},
          "start == end picks the single step whose sigma sits on that percent");
  require(active_steps(scheduled({0.f, 0.f, 1.f}, 20, 12.f)).empty(), "strength 0 never runs the control branch");
  model::Request none = scheduled({1.f, 0.f, 1.f}, 20, 12.f);
  none.control_latent.clear();
  require(active_steps(none).empty(), "no control latent, no control branch");
  for (int steps : {4, 6, 8, 20, 30}) {
    for (const float end : {0.1f, 0.5f, 0.6f, 0.9f}) {
      const model::Request r = scheduled({1.f, 0.f, end}, steps, 12.f);
      const std::vector<int> got = active_steps(r);
      const float lo = model::shift_sigma(1.f - end, 1.f, 12.f);
      require(!got.empty() && got == range(0, int(got.size())) && r.sigmas[got.size() - 1] >= lo - 1e-5f &&
                  r.sigmas[got.size()] < lo,
              "end " + std::to_string(end) + " on " + std::to_string(steps) +
                  " steps runs exactly the prefix of steps whose sigma is at or above shift(1 - end)");
    }
  }
}

void test_skip_rows() {
  using model::controlnet::receives_skip;
  using layout::Kind;
  for (const Kind kind : {Kind::audio, Kind::cond_audio, Kind::ref_audio})
    require(!receives_skip(kind), "audio rows never receive the control skip");
  for (const Kind kind : {Kind::text, Kind::cond, Kind::ref_img, Kind::video})
    require(receives_skip(kind), "text, reference and video rows receive the control skip");
}

}  // namespace

int main() {
  return check::run("model_controlnet", [] {
    check::ScratchDir scratch("model_controlnet");
    test_parse_spec();
    test_engine_options_and_capability_gate();
    test_fit_control_frames();
    test_probe(scratch.dir);
    test_schedule();
    test_skip_rows();
  });
}
