#include "common/bf16_support.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"
#include "models/common/sampler.h"
#include "gpu/memory_plan.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "output_name.h"
#include "render_spec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

using check::TempDir;

void write_synthetic_upscaler(const fs::path& path, Dtype dt, int c = 64, int emb = 16, int kt = 5,
                              bool corrupt_missing = false, bool with_spatial_residual = false,
                              bool corrupt_sr_missing_bias = false) {
  std::vector<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t esz = (dt == Dtype::f32) ? 4u : 2u;
    backing.emplace_back(elems * esz, std::byte{0});
    tensors.emplace_back(std::move(name), TensorView{dt, std::move(shape), backing.back().data(), backing.back().size()});
  };
  constexpr int k_ci = model::latent_channels;
  add("conv_in.weight", {c, k_ci, 3, 3, 3});
  add("conv_in.bias", {c});
  add("embed.0.weight", {emb, 1});
  add("embed.0.bias", {emb});
  add("embed.2.weight", {emb, emb});
  add("embed.2.bias", {emb});
  if (!corrupt_missing) {
    add("norm_out.weight", {c});
    add("norm_out.bias", {c});
  }
  add("conv_out.weight", {k_ci, c, 3, 3, 3});
  add("conv_out.bias", {k_ci});
  for (const char* stage : {"in_blocks", "out_blocks"}) {
    const std::string p0 = std::string(stage) + ".0.";
    add(p0 + "in_layers.0.weight", {c});
    add(p0 + "in_layers.0.bias", {c});
    add(p0 + "in_layers.2.weight", {c, c, 3, 3, 3});
    add(p0 + "in_layers.2.bias", {c});
    add(p0 + "emb_layers.1.weight", {c * 2, emb});
    add(p0 + "emb_layers.1.bias", {c * 2});
    add(p0 + "out_norm.weight", {c});
    add(p0 + "out_norm.bias", {c});
    add(p0 + "out_layers.2.weight", {c, c, 3, 3, 3});
    add(p0 + "out_layers.2.bias", {c});
    const std::string p1 = std::string(stage) + ".1.";
    add(p1 + "norm.weight", {c});
    add(p1 + "norm.bias", {c});
    add(p1 + "dwconv.weight", {c, 1, kt, 1, 1});
    add(p1 + "dwconv.bias", {c});
    add(p1 + "pwconv.weight", {c, c, 1, 1, 1});
    add(p1 + "pwconv.bias", {c});
  }
  if (with_spatial_residual) {
    add("spatial_residual.depthwise.weight", {c, 1, 1, 3, 3});
    if (!corrupt_sr_missing_bias) add("spatial_residual.depthwise.bias", {c});
    add("spatial_residual.pointwise.weight", {c, c, 1, 1, 1});
    add("spatial_residual.pointwise.bias", {c});
  }
  write_safetensors(path, tensors);
}

void test_option_grammar_and_colon_splitter() {
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:2+1:split=0.72");
    require(s.checkpoint == fs::path("up.safetensors"), "ckpt");
    require(s.mode == model::LatentUpscaleMode::split, "mode split");
    require(s.stage1_steps == 2 && s.stage2_steps == 1, "2+1");
    require(std::abs(s.split_sigma - 0.72f) < 1e-6f, "split 0.72");
    require(std::abs(s.scale - 2.0f) < 1e-6f && s.width == 0 && s.height == 0, "default x2");
  }
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:3+1:x1.5");
    require(s.mode == model::LatentUpscaleMode::split && s.stage1_steps == 3 && s.stage2_steps == 1, "3+1");
    require(std::abs(s.scale - 1.5f) < 1e-6f, "x1.5");
  }
  {
    const auto s =
        model::parse_latent_upscaler_spec("latent-upscaler", R"(C:\models\up.safetensors:size=2560x1440:denoise=0.45)");
    require(s.checkpoint.string() == R"(C:\models\up.safetensors)", "win drive letter preserved");
    require(s.mode == model::LatentUpscaleMode::refine, "mode refine");
    require(s.width == 2560 && s.height == 1440, "explicit size");
    require(std::abs(s.denoise - 0.45f) < 1e-6f, "denoise");
  }
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:x2");
    require(s.mode == model::LatentUpscaleMode::upscale_only, "upscale_only");
    require(std::abs(s.scale - 2.0f) < 1e-6f, "x2");
  }
  const auto toks = parse::split_colon_modifiers(R"(C:\dir\a.safetensors:vae=D:\dir\b.safetensors:x2)");
  require(toks.size() == 3 && toks[0] == R"(C:\dir\a.safetensors)" && toks[1] == R"(vae=D:\dir\b.safetensors)" &&
              toks[2] == "x2",
          "split_colon_modifiers drive letters");

  for (std::string_view bad : {
           "up.safetensors:2+1:denoise=0.5",
           "up.safetensors:split=0.72",
           "up.safetensors:2+1:split=1.0",
           "up.safetensors:2+1:split=0.0",
           "up.safetensors:denoise=0.0",
           "up.safetensors:denoise=1.5",
           "up.safetensors:size=1000x500",
           "up.safetensors:x0",
           "up.safetensors:x2:size=1024x1024",
           "up.safetensors:0+2",
       }) {
    require(!error_of([&] { (void)model::parse_latent_upscaler_spec("latent-upscaler", bad); }).empty(),
            std::string("rejected bad spec: ") + std::string(bad));
  }

  cli::output_name::Spec ospec{};
  ospec.output = "pass1_%seed%.safetensors";
  cli::output_name::Fields f{};
  f.seed = 42;
  f.frames = 73;
  const fs::path p = cli::output_name::preview(ospec, f);
  require(p.filename().string() == "pass1_42.safetensors", "output_name preserves .safetensors");
}

void test_validation_guards_and_http_policy() {
  const auto* stop_def = engine::find_option("stop-after-step", &models::h3::family());
  require(stop_def != nullptr && stop_def->http == engine::HttpPolicy::deny &&
              stop_def->role == engine::OptionRole::latent_only,
          "stop-after-step policy and role");
  const auto* dec_def = engine::find_option("decode");
  require(dec_def != nullptr && dec_def->http == engine::HttpPolicy::deny, "decode HttpPolicy::deny");
  const auto* lu_def = engine::find_option("latent-upscaler", &models::h3::family());
  require(lu_def != nullptr && lu_def->http == engine::HttpPolicy::bare_model_id && lu_def->allow_colon_suffix,
          "latent-upscaler bare_model_id + colon suffix");
  const auto* res_def = engine::find_option("resume-step", &models::h3::family());
  require(res_def != nullptr && res_def->http == engine::HttpPolicy::allow, "resume-step HttpPolicy::allow");

  auto check_err = [](std::initializer_list<std::string_view> pairs, const char* label) {
    const std::vector<std::string_view> v(pairs);
    const engine::Options common = engine::parse(v);
    require(!error_of([&] { models::h3::family().validate(common); }).empty(), label);
  };
  check_err({"latent-upscaler=up.safetensors:2+1", "upscaler=relayvsr:x2"}, "lu + upscaler");
  check_err({"stop-after-step=2", "upscaler=relayvsr:x2"}, "stop + upscaler");
  check_err({"latent-upscaler=up.safetensors:x2", "dwd-adapter=dwd.safetensors"}, "upscale_only + dwd");
  check_err({"latent-upscaler=up.safetensors:2+1", "stop-after-step=1"}, "lu + stop");
  check_err({"latent-upscaler=up.safetensors:2+1", "resume-step=1", "canvas=x.safetensors"}, "lu + resume");
  check_err({"latent-upscaler=up.safetensors:2+1", "remake=on"}, "lu split + remake");
  check_err({"latent-upscaler=up.safetensors:denoise=0.45", "remake=on"}, "lu refine + remake");
  check_err({"latent-upscaler=up.safetensors:x2", "remake=on"}, "lu upscale_only + remake");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=6"}, "lu steps mismatch");
  check_err({"latent-upscaler=up.safetensors:2+1", "denoise=0.7"}, "lu split + denoise < 1");
  check_err({"resume-step=2"}, "resume without canvas");
  check_err({"resume-step=2", "canvas=foo.mp4"}, "resume with non-latent canvas");
  check_err({"resume-step=2", "canvas=foo.safetensors", "denoise=0.5"}, "resume with denoise < 1");
  check_err({"steps=4", "stop-after-step=4"}, "stop == steps");
  check_err({"steps=4", "resume-step=4", "canvas=foo.safetensors"}, "resume == steps");

  auto check_ok = [](std::initializer_list<std::string_view> pairs, const char* label) {
    const std::vector<std::string_view> v(pairs);
    const engine::Options common = engine::parse(v);
    require(error_of([&] { models::h3::family().validate(common); }).empty(), label);
  };
  check_ok({"latent-upscaler=up.safetensors:2+1", "steps=3", "audio=forced:0.5s-2.0s"},
           "lu split + audio window allowed");
  check_ok({"latent-upscaler=up.safetensors:denoise=0.45", "audio=forced:0.5s-2.0s"},
           "lu refine + audio window allowed");
  check_ok({"latent-upscaler=up.safetensors:x2", "audio=forced:0.5s-2.0s"},
           "lu upscale_only + audio window allowed");
  check_ok({"latent-upscaler=up.safetensors:2+1", "steps=3"}, "lu 2+1 with matching --steps 3");
  check_ok({"latent-upscaler=up.safetensors:2+1:split=0.72", "steps=3"},
           "lu 2+1:split=0.72 with matching --steps 3 (empty pack.knots)");
  check_ok({"latent-upscaler=up.safetensors:6+2", "steps=8"}, "lu 6+2 with matching --steps 8");
  TempDir lock_dir("lu_canvas_lock");
  std::ofstream(lock_dir.dir / "c.mp4") << "x";
  std::ofstream(lock_dir.dir / "m.mp4") << "x";
  const std::string lock_canvas = "canvas=" + (lock_dir.dir / "c.mp4").string();
  const std::string lock_mask = "mask=" + (lock_dir.dir / "m.mp4").string();
  check_ok({"latent-upscaler=up.safetensors:2+1", "steps=3", lock_canvas, lock_mask},
           "lu split accepts media --canvas with --mask");
  check_ok({"latent-upscaler=up.safetensors:denoise=0.45", "steps=4", lock_canvas, lock_mask},
           "lu refine accepts media --canvas with --mask");
  check_err({"latent-upscaler=up.safetensors:x2", lock_canvas, lock_mask}, "lu upscale_only + canvas/mask");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=3", lock_canvas}, "lu split + canvas without mask");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=3", lock_mask}, "lu split + mask without canvas");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=3", "canvas=c.safetensors", lock_mask},
            "lu split + latent canvas + mask");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=3", lock_canvas, lock_mask, "facefix=on"},
            "lu split + facefix");
  check_err({"latent-upscaler=up.safetensors:denoise=0.45", "steps=4", lock_canvas, lock_mask, "facefix=on"},
            "lu refine + facefix");
  {
    const std::vector<std::string_view> v = {"latent-upscaler=up.safetensors:6+2", "steps=8"};
    const engine::Options common = engine::parse(v);
    const model::Options mo = model::parse(common);
    const model::StepHead head{};
    const auto plan62 = models::h3::plan_two_stage_schedule(mo, head);
    require(plan62.active && plan62.stage1_stop_after_step == 6 && plan62.stage1_knots.size() == 9 &&
                plan62.stage2_knots.size() == 3,
            "6+2 with --steps 8 plans 6+2 schedule cleanly");
  }
  {
    const std::vector<std::string_view> v = {"latent-upscaler=up.safetensors:2+1:split=0.72", "steps=3"};
    const engine::Options common = engine::parse(v);
    const model::Options mo = model::parse(common);
    const model::StepHead head{};
    const auto plan21s = models::h3::plan_two_stage_schedule(mo, head);
    require(plan21s.active && plan21s.stage1_stop_after_step == 2 && std::abs(plan21s.split_sigma - 0.72f) < 1e-6f &&
                plan21s.stage2_knots.size() == 2,
            "2+1:split=0.72 with --steps 3 plans cleanly");
  }
}

void test_probe_slab_schedule_and_audio_math() {
  TempDir td("probe");
  for (Dtype dt : {Dtype::bf16, Dtype::f16, Dtype::f32}) {
    const fs::path p = td.dir / (std::string("ok_") + dtype_name(dt) + ".safetensors");
    write_synthetic_upscaler(p, dt, 64, 16, 5, false);
    const model::LatentUpscalerConfig cfg = model::LatentUpscaler::probe(p);
    require(cfg.in_channels == model::latent_channels && cfg.channels == 64 && cfg.emb_channels == 16 &&
                cfg.temporal_kernel == 5,
            "probed dims");
    require(cfg.in_blocks.size() == 2 && cfg.out_blocks.size() == 2 && cfg.total_res_blocks() == 2, "probed blocks");
    require(cfg.resident_weight_bytes > cfg.stream_weight_bytes || cfg.channels <= 64, "weight accounting");
  }
  const fs::path bad = td.dir / "corrupt.safetensors";
  write_synthetic_upscaler(bad, Dtype::bf16, 64, 16, 5, true);
  require(!error_of([&] { (void)model::LatentUpscaler::probe(bad); }).empty(), "corrupt checkpoint rejected");

  for (int total_t : {1, 2, 3, 5, 16, 17, 22, 32, 33, 37, 67}) {
    for (int slab : {1, 2, 4, 8, 16}) {
      for (int radius : {1, 2}) {
        int covered = 0;
        for (int t0 = 0; t0 < total_t; t0 += slab) {
          const model::SlabBounds sb = model::upscaler_slab_bounds(t0, slab, total_t, radius);
          require(sb.t0 == t0 && sb.t1 > sb.t0 && sb.t1 <= total_t, "slab t range");
          require(sb.a >= 0 && sb.a <= sb.t0 && sb.b >= sb.t1 && sb.b <= total_t, "halo range");
          require(sb.t_offset == sb.t0 - sb.a && sb.t_offset + (sb.t1 - sb.t0) <= sb.b - sb.a, "t_offset");
          if (radius == 1) {
            const int n_out = sb.t1 - sb.t0;
            const int n_in = sb.b - sb.a;
            require((n_out - 1) - sb.pad_t + 2 < n_in + sb.pad_t_back, "conv3d temporal bound");
          }
          covered += (sb.t1 - sb.t0);
        }
        require(covered == total_t, "full slab coverage");
      }
    }
  }

  model::StepHead plain_head{};
  {
    const std::string_view p21[] = {"latent-upscaler=up.safetensors:2+1"};
    const model::Options o = model::parse(p21);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(plan.stage1_knots.size() == 4 && plan.stage1_stop_after_step == 2, "2+1 knots");
    require(std::abs(plan.split_sigma - 0.75f) < 1e-4f, "2+1 default split 0.75");
    require(plan.stage2_knots.size() == 2 && std::abs(plan.stage2_knots[0] - 0.75f) < 1e-4f &&
                plan.stage2_knots[1] == 0.f,
            "2+1 stage2");
  }
  {
    const std::string_view p31[] = {"latent-upscaler=up.safetensors:3+1"};
    const model::Options o = model::parse(p31);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(plan.stage1_knots.size() == 5 && plan.stage1_stop_after_step == 3, "3+1 knots");
    require(std::abs(plan.split_sigma - 0.6666667f) < 1e-4f, "3+1 default split 0.6667");
  }
  {
    const std::string_view p21s[] = {"latent-upscaler=up.safetensors:2+1:split=0.72"};
    const model::Options o = model::parse(p21s);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(std::abs(plan.split_sigma - 0.72f) < 1e-6f && plan.stage2_knots.size() == 2 &&
                std::abs(plan.stage2_knots[0] - 0.72f) < 1e-6f,
            "custom split=0.72");
  }
  {
    const float alpha = model::shift_video / model::shift_audio;
    for (float sv : {0.9f, 0.75f, 0.72f, 0.6667f, 0.5f, 0.25f}) {
      const float sa = model::shift_sigma(sv, model::shift_video, model::shift_audio);
      const float lhs = (sa / sv) * (1.f - sv) * alpha;
      const float rhs = 1.f - sa;
      require(std::abs(lhs - rhs) < 1e-6f, "audio carry algebraic identity");
    }
  }
  require(engine::needs_audio_decode(engine::AudioMode::locked_latent, {}), "locked_latent decodes audio");
}

void test_stage2_geometry_sheet_mp_and_audio_resolve() {
  std::vector<std::uint8_t> dummy_sheet(std::size_t(2048) * 2048 * 3, 128);
  tela_inputs in1{};
  in1.width = 736;
  in1.height = 1312;
  in1.frames = 73;
  in1.sheet = dummy_sheet.data();
  in1.sheet_width = 2048;
  in1.sheet_height = 2048;
  engine::PackSettings p1{};
  const engine::Geometry g1 = engine::geometry(in1, p1);

  tela_inputs in2 = in1;
  in2.width = 1472;
  in2.height = 2624;
  engine::PackSettings p2 = p1;
  p2.sheet_megapixels = double(g1.width) * double(g1.height) / (1024.0 * 1024.0);
  const engine::Geometry g2 = engine::geometry(in2, p2);
  require(g2.sheet_width == g1.sheet_width && g2.sheet_height == g1.sheet_height,
          "stage2 preserves stage1 sheet dimensions");

  tela_inputs ea{};
  engine::PackSettings pa{};
  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 3;
  std::vector<float> abuf;
  engine::inpaint::CanvasMedia cm{};
  engine::resolve_render_audio(ea, pa, false, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::generate,
          "resume_step>0 + audio latent defaults to generate");

  pa.audio_mode = engine::AudioMode::generate;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::generate, "explicit generate + resume_step>0 stays generate");

  pa.audio_mode = engine::AudioMode::none;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::none, "explicit none + resume_step>0 stays none");

  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 0;
  engine::resolve_render_audio(ea, pa, false, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::locked_latent, "resume_step==0 + audio latent defaults to locked_latent");

  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::locked_latent, "explicit forced + audio latent locks audio");

  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::refine, engine::AudioMode::generate, true) ==
              engine::AudioMode::locked_latent,
          "refine stage2 locks finished stage1 generated audio");
  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::split, engine::AudioMode::generate, true) ==
              engine::AudioMode::generate,
          "split stage2 continues generated audio along stage1 trajectory");
  for (model::LatentUpscaleMode mode : {model::LatentUpscaleMode::split, model::LatentUpscaleMode::refine}) {
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::generate, false) == engine::AudioMode::generate,
            "stage2 keeps generate when stage1 produced no audio latent");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::forced, true) == engine::AudioMode::forced,
            "stage2 preserves forced audio");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::none, true) == engine::AudioMode::none,
            "stage2 preserves none audio");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::locked_latent, true) ==
                engine::AudioMode::locked_latent,
            "stage2 preserves locked_latent audio");
  }
  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::upscale_only, engine::AudioMode::generate, true) ==
              engine::AudioMode::generate,
          "upscale_only leaves audio mode unchanged");

  {
    const std::vector<std::string_view> v62 = {"latent-upscaler=up.safetensors:6+2", "steps=8"};
    const auto mo62 = model::parse(engine::parse(v62));
    const model::StepHead head{};
    const auto plan62 = models::h3::plan_two_stage_schedule(mo62, head);
    require(plan62.stage1_stop_after_step == 6 && plan62.stage2_knots.size() == 3, "6+2 stage2 has 2 steps");

    constexpr int k_w = 128, k_h = 128, k_frames = 73, k_text = 8;
    tela_inputs s1_in{};
    s1_in.width = k_w;
    s1_in.height = k_h;
    s1_in.frames = k_frames;
    s1_in.seed = 42;
    s1_in.prompt = "split stage2 audio carry";

    engine::PackSettings s1_pack{};
    s1_pack.knots = plan62.stage1_knots;
    s1_pack.sampler = model::Sampler::lcm;
    s1_pack.audio_mode = engine::AudioMode::generate;

    const engine::Geometry g_s1 = engine::geometry(s1_in, s1_pack);
    const std::size_t v_floats =
        std::size_t(model::latent_channels) * g_s1.video_t * (g_s1.height / 16) * (g_s1.width / 16);
    const std::size_t a_floats = std::size_t(model::audio_in) * model::audio_streams * g_s1.audio_t;

    engine::Encoded enc_s1{};
    enc_s1.prompt.tags.assign(k_text, 1);
    enc_s1.prompt.states.resize(std::size_t(k_text) * model::text_dim);
    const model::Request s1_req = engine::pack(enc_s1, s1_in, s1_pack);
    require(s1_req.step_noise_audio.size() == 7, "8-step lcm stage1 has 7 step_noise_audio buffers");

    std::vector<float> s1_audio_state(a_floats);
    for (std::size_t i = 0; i < a_floats; ++i) s1_audio_state[i] = float(int(i % 23) - 11) * 0.125f;

    tela_inputs s2_in = s1_in;
    s2_in.seed = s1_in.seed + 1;
    engine::PackSettings s2_pack{};
    s2_pack.knots = plan62.stage2_knots;
    s2_pack.sampler = model::Sampler::lcm;
    s2_pack.denoise = 1.0f;
    s2_pack.resume_step = 0;
    s2_pack.audio_mode = models::h3::stage2_audio_mode(mo62.latent_upscaler.mode, engine::AudioMode::generate, true);
    require(s2_pack.audio_mode == engine::AudioMode::generate, "6+2 stage2 keeps generate audio mode");

    engine::Encoded enc_s2 = enc_s1;
    enc_s2.canvas.t = g_s1.video_t;
    enc_s2.canvas.h = g_s1.height / 16;
    enc_s2.canvas.w = g_s1.width / 16;
    enc_s2.canvas.latent.assign(v_floats, 0.25f);

    model::Request req = engine::pack(enc_s2, s2_in, s2_pack);
    require(req.mask_audio.empty(), "split stage2 leaves mask_audio empty for continuous denoising");
    require(req.audio != s1_audio_state, "packed stage2 audio starts from fresh seed+1 before carry");
    require(req.step_noise_audio.size() == 1 && req.step_noise_audio[0] != s1_req.step_noise_audio[6],
            "packed stage2 step_noise_audio starts from seed+1 before carry");

    std::vector<float> state_copy = s1_audio_state;
    std::vector<std::vector<float>> noise_copy = s1_req.step_noise_audio;
    models::h3::apply_split_audio_carry(mo62.latent_upscaler.mode, s2_pack.audio_mode, plan62.stage1_stop_after_step,
                                        state_copy, noise_copy, req);
    require(req.audio == s1_audio_state, "split stage2 carries exact stage1 audio_state without re-noising");
    require(req.step_noise_audio[0] == s1_req.step_noise_audio[6],
            "split stage2 slices exact stage1 step_noise_audio[s1_stop..]");
    const model::Modulation mod = model::assign_modulation(req, req.sigmas.front());
    require(mod.timesteps[std::size_t(mod.audio_t)] < 0.99f,
            "split stage2 keeps active audio modulation timestep t_a < 1.0");

    const engine::WindowPlan wplan = engine::plan_windows(g_s1.video_t, g_s1.audio_t, 0, 39, 17);
    require(wplan.is_windowed(), "multi-window plan active for stage2 audio carry check");
    engine::WindowPackContext wp = engine::pack_windows(enc_s2, s2_in, s2_pack, wplan, true);
    state_copy = s1_audio_state;
    noise_copy = s1_req.step_noise_audio;
    models::h3::apply_split_audio_carry(mo62.latent_upscaler.mode, s2_pack.audio_mode, plan62.stage1_stop_after_step,
                                        state_copy, noise_copy, wp.base_request);
    require(wp.base_request.audio == s1_audio_state, "windowed split stage2 carries exact stage1 audio_state");
    require(wp.base_request.step_noise_audio[0] == s1_req.step_noise_audio[6],
            "windowed split stage2 carries exact stage1 step_noise_audio");

    model::Request short_noise_req = engine::pack(enc_s2, s2_in, s2_pack);
    const std::vector<float> orig_step_noise = short_noise_req.step_noise_audio[0];
    state_copy = s1_audio_state;
    std::vector<std::vector<float>> short_noise(2, std::vector<float>(a_floats, 0.5f));
    models::h3::apply_split_audio_carry(model::LatentUpscaleMode::split, engine::AudioMode::generate, 6, state_copy,
                                        short_noise, short_noise_req);
    require(short_noise_req.audio == s1_audio_state && short_noise_req.step_noise_audio[0] == orig_step_noise,
            "short stage1 step_noise_audio still carries audio_state without out-of-bounds");

    for (const auto& [m, am] : std::initializer_list<std::pair<model::LatentUpscaleMode, engine::AudioMode>>{
             {model::LatentUpscaleMode::refine, engine::AudioMode::generate},
             {model::LatentUpscaleMode::upscale_only, engine::AudioMode::generate},
             {model::LatentUpscaleMode::split, engine::AudioMode::forced},
             {model::LatentUpscaleMode::split, engine::AudioMode::none},
             {model::LatentUpscaleMode::split, engine::AudioMode::locked_latent},
         }) {
      model::Request untouched = engine::pack(enc_s2, s2_in, s2_pack);
      const std::vector<float> before_a = untouched.audio;
      state_copy = s1_audio_state;
      noise_copy = s1_req.step_noise_audio;
      models::h3::apply_split_audio_carry(m, am, 6, state_copy, noise_copy, untouched);
      require(untouched.audio == before_a, "non-split/non-generate modes do not overwrite stage2 audio");
    }

    engine::Encoded enc_ref = enc_s2;
    enc_ref.canvas.audio_t = g_s1.audio_t;
    enc_ref.canvas.audio_latent.assign(a_floats, 0.3f);
    engine::PackSettings ref_pack = s2_pack;
    ref_pack.audio_mode =
        models::h3::stage2_audio_mode(model::LatentUpscaleMode::refine, engine::AudioMode::generate, true);
    require(ref_pack.audio_mode == engine::AudioMode::locked_latent, "refine stage2 locks finished audio");
    const model::Request ref_req = engine::pack(enc_ref, s2_in, ref_pack);
    require(ref_req.mask_audio.size() == a_floats &&
                std::all_of(ref_req.mask_audio.begin(), ref_req.mask_audio.end(), [](float m) { return m == 0.f; }),
            "refine stage2 pins all audio floats with mask_audio == 0");
    const model::Modulation ref_mod = model::assign_modulation(ref_req, ref_req.sigmas.front());
    require(std::abs(ref_mod.timesteps[std::size_t(ref_mod.audio_t)] - 1.0f) < 1e-6f,
            "refine stage2 pins audio modulation timestep to t_a == 1.0");

    std::vector<float> forced_pcm(std::size_t(48000) * 4 * 2, 0.05f);
    tela_inputs forced_in = s2_in;
    forced_in.audio = forced_pcm.data();
    forced_in.audio_samples = 48000 * 4;
    forced_in.audio_rate = 48000;
    forced_in.audio_channels = 2;
    engine::PackSettings forced_pack = s2_pack;
    forced_pack.audio_mode = models::h3::stage2_audio_mode(mo62.latent_upscaler.mode, engine::AudioMode::forced, true);
    require(forced_pack.audio_mode == engine::AudioMode::forced, "6+2 stage2 preserves forced audio");
    const engine::Geometry g_forced = engine::geometry(forced_in, forced_pack);
    engine::Encoded enc_forced = enc_s2;
    enc_forced.sound.standalone_refs.push_back(
        {std::vector<float>(std::size_t(model::audio_in) * model::audio_streams *
                                g_forced.standalone_audios[0].reference_t,
                            0.2f),
         g_forced.standalone_audios[0].reference_t});
    enc_forced.sound.target = {std::vector<float>(a_floats, 0.75f), g_forced.audio_t};
    const model::Request forced_req = engine::pack(enc_forced, forced_in, forced_pack);
    require(forced_req.mask_audio.size() == a_floats &&
                std::all_of(forced_req.mask_audio.begin(), forced_req.mask_audio.end(), [](float m) { return m == 0.f; }),
            "forced split stage2 pins all audio floats with mask_audio == 0");
    require(std::abs(forced_req.clean_audio.front() - 0.75f * forced_req.audio_scale) < 1e-5f,
            "forced split stage2 uses soundtrack target latent");
  }
}

void test_stage2_canvas_lock_binary_and_soft_mask() {
  {
    constexpr std::size_t n = 8;
    std::vector<float> lifted(n), canvas_vals(n);
    engine::Canvas cv{};
    cv.mask.assign(n, 0.f);
    for (std::size_t i = 0; i < n; ++i) {
      lifted[i] = 10.f + float(i);
      canvas_vals[i] = -10.f - float(i);
    }
    cv.latent = canvas_vals;
    cv.mask[0] = 1.f;
    cv.mask[1] = 0.5f;
    cv.mask[2] = -0.25f;
    cv.mask[3] = 1.5f;
    models::h3::apply_stage2_canvas_lock(lifted, cv);
    require(cv.latent == canvas_vals, "apply_stage2_canvas_lock never contaminates canvas.latent");
    require(cv.init_latent.size() == n, "init_latent keeps latent shape");
    require(cv.init_latent[0] == lifted[0] && cv.init_latent[3] == lifted[3], "mask >= 1 keeps exact lifted latent");
    require(cv.init_latent[2] == canvas_vals[2] && cv.init_latent[5] == canvas_vals[5],
            "mask <= 0 keeps exact canvas latent");
    require(std::abs(cv.init_latent[1] - (0.5f * lifted[1] + 0.5f * canvas_vals[1])) < 1e-6f,
            "soft mask blends 0.5 lifted + 0.5 canvas in init_latent");

    bool caught_validation = false;
    bool caught_runtime = false;
    try {
      engine::Canvas bad_cv{};
      bad_cv.latent.assign(3, 0.f);
      bad_cv.mask.assign(3, 0.f);
      models::h3::apply_stage2_canvas_lock(std::vector<float>(2, 0.f), bad_cv);
    } catch (const engine::ValidationError&) {
      caught_validation = true;
    } catch (const std::runtime_error&) {
      caught_runtime = true;
    }
    require(!caught_validation && caught_runtime,
            "apply_stage2_canvas_lock throws std::runtime_error (not ValidationError) on internal shape mismatch");
  }

  constexpr int k_w = 128, k_h = 128, k_frames = 22, k_text = 8;
  tela_inputs in{};
  in.width = k_w;
  in.height = k_h;
  in.frames = k_frames;
  in.seed = 123;
  in.prompt = "stage2 canvas lock binary and soft mask";

  engine::PackSettings pack_cfg{};
  pack_cfg.knots = {0.75f, 0.4f, 0.f};
  pack_cfg.sampler = model::Sampler::euler;
  pack_cfg.audio_mode = engine::AudioMode::none;
  pack_cfg.denoise = 1.f;
  const engine::Geometry g = engine::geometry(in, pack_cfg);
  const int lh = g.height / 16, lw = g.width / 16;
  const std::size_t vf = std::size_t(model::latent_channels) * g.video_t * lh * lw;

  std::vector<float> canvas_lat(vf), lifted_lat(vf);
  for (std::size_t i = 0; i < vf; ++i) {
    canvas_lat[i] = -2.f - float(i % 13) * 0.25f;
    lifted_lat[i] = 3.f + float(i % 17) * 0.5f;
  }

  auto make_encoded = [&](const std::vector<float>& mask) {
    engine::Encoded enc{};
    enc.prompt.tags.assign(k_text, 1);
    enc.prompt.states.resize(std::size_t(k_text) * model::text_dim);
    enc.canvas.t = g.video_t;
    enc.canvas.h = lh;
    enc.canvas.w = lw;
    enc.canvas.latent = canvas_lat;
    enc.canvas.mask = mask;
    models::h3::apply_stage2_canvas_lock(lifted_lat, enc.canvas);
    return enc;
  };

  {
    std::vector<float> bin_mask(vf, 1.f);
    const std::size_t hw = std::size_t(lh) * lw;
    for (int c = 0; c < model::latent_channels; ++c)
      for (int t = 0; t < 2; ++t)
        std::fill_n(bin_mask.data() + (std::size_t(c) * g.video_t + t) * hw, hw, 0.f);

    const engine::Encoded enc = make_encoded(bin_mask);
    const model::Request req = engine::pack(enc, in, pack_cfg);
    require(!req.diff_diffusion, "binary mask keeps diff_diffusion off under auto");
    require(req.clean_video == canvas_lat, "binary mask stage2 clean_video stays pure full-res canvas");
    require(req.mask_video == bin_mask, "binary mask stage2 preserves mask_video");
    const float sigma0 = req.sigmas.front();
    for (std::size_t i = 0; i < vf; ++i) {
      const float expected_seed = (bin_mask[i] == 0.f) ? canvas_lat[i] : lifted_lat[i];
      const float expected_x0 = sigma0 * req.noise_video[i] + (1.f - sigma0) * expected_seed;
      require(std::abs(req.video[i] - expected_x0) < 1e-5f,
              "binary mask stage2 seeds keep region from pure canvas and edit region from lifted");
    }
  }

  {
    std::vector<float> soft_mask(vf, 1.f);
    const std::size_t hw = std::size_t(lh) * lw;
    for (int c = 0; c < model::latent_channels; ++c) {
      std::fill_n(soft_mask.data() + (std::size_t(c) * g.video_t + 0) * hw, hw, 0.f);
      std::fill_n(soft_mask.data() + (std::size_t(c) * g.video_t + 1) * hw, hw, 0.5f);
    }

    const engine::Encoded enc = make_encoded(soft_mask);
    const model::Request req_auto = engine::pack(enc, in, pack_cfg);
    require(req_auto.diff_diffusion, "soft mask enables diff_diffusion under auto");
    require(req_auto.clean_video == canvas_lat,
            "soft mask stage2 keeps clean_video == pure canvas (zero m(1-m) lifted contamination)");

    engine::PackSettings pack_off = pack_cfg;
    pack_off.diff_diffusion = engine::DiffDiffusion::off;
    const model::Request req_off = engine::pack(enc, in, pack_off);
    require(!req_off.diff_diffusion && req_off.clean_video == canvas_lat,
            "soft mask stage2 with diff_diffusion=off keeps clean_video == pure canvas");

    const float sigma0 = req_auto.sigmas.front();
    const std::size_t soft_idx = hw;
    require(soft_mask[soft_idx] == 0.5f, "probe cell has m == 0.5");
    const float expected_init = 0.5f * lifted_lat[soft_idx] + 0.5f * canvas_lat[soft_idx];
    const float expected_x = sigma0 * req_auto.noise_video[soft_idx] + (1.f - sigma0) * expected_init;
    require(std::abs(req_auto.video[soft_idx] - expected_x) < 1e-5f,
            "soft mask stage2 seeds initial r.video from 0.5*lifted + 0.5*canvas");
    require(req_auto.clean_video[soft_idx] == canvas_lat[soft_idx] &&
                std::abs(req_auto.clean_video[soft_idx] - expected_init) > 1.f,
            "soft mask stage2 keep anchor is uncontaminated pure canvas, distinct from blended seed");

    const float step0_thresh = model::diff_threshold_for_step(req_auto.sigmas, 0, req_auto.diff_diffusion, false);
    require(step0_thresh > 0.5f, "diff_diffusion step 0 clamps m=0.5 cell to clean_video");
    const float fake_denoised = 7.f;
    const float final_blend = fake_denoised * soft_mask[soft_idx] + req_auto.clean_video[soft_idx] * (1.f - soft_mask[soft_idx]);
    const float exact_target = 0.5f * fake_denoised + 0.5f * canvas_lat[soft_idx];
    const float bandaid_contaminated = 0.5f * fake_denoised + 0.25f * lifted_lat[soft_idx] + 0.25f * canvas_lat[soft_idx];
    require(std::abs(final_blend - exact_target) < 1e-5f && std::abs(final_blend - bandaid_contaminated) > 0.5f,
            "soft mask output blend uses pure canvas with zero m(1-m) lifted contamination");

    const engine::WindowPlan wplan = engine::plan_windows(g.video_t, 0, 0, 0, 0);
    const engine::WindowPackContext wp = engine::pack_windows(enc, in, pack_cfg, wplan, true);
    require(wp.base_request.clean_video == canvas_lat && wp.base_request.video == req_auto.video,
            "pack_windows preserves separate pure clean_video and blended init_latent");
  }

  {
    engine::Encoded bad = make_encoded(std::vector<float>(vf, 0.f));
    bad.canvas.init_latent.pop_back();
    require(!error_of([&] { (void)engine::pack(bad, in, pack_cfg); }).empty(),
            "pack rejects canvas init_latent size mismatch");
    engine::Encoded orphan{};
    orphan.prompt = bad.prompt;
    orphan.canvas.init_latent.assign(vf, 1.f);
    require(!error_of([&] { (void)engine::pack(orphan, in, pack_cfg); }).empty(),
            "pack rejects orphan canvas init_latent without canvas latent");
  }
}

void test_vram_planner_and_c_api_null_guards() {
  model::LatentUpscalerConfig cfg{};
  cfg.in_channels = 24;
  cfg.channels = 512;
  cfg.emb_channels = 64;
  cfg.temporal_kernel = 5;
  cfg.groups = 32;
  cfg.in_blocks.assign(18, model::UpscalerBlockKind::res_block);
  cfg.out_blocks.assign(18, model::UpscalerBlockKind::res_block);
  cfg.max_raw_conv_bytes = std::size_t(3) * 512 * 9 * 512 * 2;
  cfg.resident_weight_bytes = std::size_t(657) << 20;
  cfg.stream_weight_bytes = std::size_t(48) << 20;

  constexpr std::size_t k_gib = std::size_t(1) << 30;
  const std::size_t cap_13_5 = std::size_t(13.5 * double(k_gib));
  const std::size_t floor_13_5 = vram::startup_floor_bytes(false, 28 * k_gib, 32 * k_gib);
  const std::size_t avail_no_evict_13_5 =
      vram::usable_with_floor(28 * k_gib, floor_13_5, cap_13_5, 12 * k_gib, floor_13_5);
  const std::size_t avail_after_park_13_5 = vram::usable_with_floor(28 * k_gib, floor_13_5, cap_13_5, 0, floor_13_5);
  const auto plan_13_5 = model::plan_upscaler_memory(cfg, 37, 45, 80, 90, 160, avail_no_evict_13_5, avail_after_park_13_5);
  require(plan_13_5.tier == model::UpscalerMemPlan::Tier::stream_after_park && plan_13_5.needs_park,
          "13.5 GiB cap + 12 GiB mapped picks Tier 3");

  const auto plan_zero_no_evict = model::plan_upscaler_memory(cfg, 22, 46, 82, 92, 164, 0, 12 * k_gib);
  require(plan_zero_no_evict.tier == model::UpscalerMemPlan::Tier::stream_after_park && plan_zero_no_evict.needs_park,
          "avail_no_evict_bytes == 0 must select needs_park == true");
  model::UpscaleExecOpts zero_opts{};
  zero_opts.avail_no_evict_bytes = std::size_t{0};
  require(zero_opts.avail_no_evict_bytes.has_value() && *zero_opts.avail_no_evict_bytes == 0,
          "UpscaleExecOpts preserves explicit 0 availability");

  constexpr std::size_t k_ctx_used = std::size_t(512) << 20;
  const std::size_t floor_3gb = vram::startup_floor_bytes(false, 3 * k_gib - k_ctx_used, 3 * k_gib);
  const std::size_t avail_3gb = vram::usable_with_floor(3 * k_gib - k_ctx_used, floor_3gb, 3 * k_gib, 0, k_ctx_used);
  const auto plan_4k_3gb = model::plan_upscaler_memory(cfg, 37, 68, 120, 135, 240, avail_3gb, avail_3gb);
  require(plan_4k_3gb.tier == model::UpscalerMemPlan::Tier::tight_slab1_fallback && plan_4k_3gb.slab == 1,
          "3 GiB + 4K 5s triggers tight_slab1_fallback");

  const float* data = nullptr;
  std::size_t floats = 99;
  int shape[4] = {1, 2, 3, 4};
  int ndim = 9;
  require(tela_get_audio_latent(nullptr, &data, &floats, shape, &ndim) == 1, "null engine returns 1");
  require(std::string_view(tela_error(nullptr)).find("tela_get_audio_latent") != std::string_view::npos,
          "tela_error populated on null engine");

  tela_engine eng;
  eng.family = &models::h3::family();
  eng.pipeline = eng.family->create();
  require(tela_get_audio_latent(&eng, nullptr, &floats, shape, &ndim) == 1, "valid engine + null data returns 1");
  require(std::string_view(tela_error(nullptr)).find("tela_get_audio_latent") != std::string_view::npos,
          "tela_error(NULL) populated on null data");
  require(tela_get_audio_latent(&eng, &data, &floats, shape, &ndim) == 0 && data == nullptr && floats == 0 && ndim == 0,
          "valid engine empty audio returns 0 with null/zero");

  eng.last_result.audio_latent.assign(64, 0.5f);
  eng.last_result.audio_latent_shape = {32, 2, 1, 0};
  eng.last_result.audio_latent_ndim = 3;
  require(tela_get_audio_latent(&eng, &data, &floats, shape, &ndim) == 0 && data == eng.last_result.audio_latent.data() &&
              floats == 64 && ndim == 3 && shape[0] == 32 && shape[1] == 2 && shape[2] == 1,
          "valid engine populated audio returns pointer and shape");

  TempDir td("corrupt_set");
  const fs::path bad_up = td.dir / "corrupt_up.safetensors";
  {
    std::ofstream ofs(bad_up, std::ios::binary);
    ofs << "not a safetensors file";
  }
  const std::string opt_up = "latent-upscaler=" + bad_up.string() + ":2+1";
  const char* raw_opts[] = {opt_up.c_str()};
  eng.options.steps = 6;
  require(tela_set(&eng, raw_opts, 1) == 1, "tela_set with corrupt upscaler returns error");
  require(!std::string_view(tela_error(&eng)).empty(), "tela_set populates tela_error");
  require(eng.options.steps == 6 && eng.options.extra.empty(), "tela_set leaves prior engine options intact on failure");
}

void test_refvsr_probe_autodetect_and_schedule() {
  TempDir td("refvsr");
  const fs::path base_p = td.dir / "lbh_base.safetensors";
  const fs::path sr_p = td.dir / "taomate_sr.safetensors";
  const fs::path bad_sr_p = td.dir / "taomate_sr_bad.safetensors";
  write_synthetic_upscaler(base_p, Dtype::f32, 64, 16, 5, false, false, false);
  write_synthetic_upscaler(sr_p, Dtype::f32, 64, 16, 5, false, true, false);
  write_synthetic_upscaler(bad_sr_p, Dtype::f32, 64, 16, 5, false, true, true);

  {
    const model::LatentUpscalerConfig base_cfg = model::LatentUpscaler::probe(base_p);
    const model::LatentUpscalerConfig sr_cfg = model::LatentUpscaler::probe(sr_p);
    require(!base_cfg.has_spatial_residual, "LBH base checkpoint has no spatial_residual");
    require(sr_cfg.has_spatial_residual, "TaoMate checkpoint detects spatial_residual");
    require(sr_cfg.resident_weight_bytes > base_cfg.resident_weight_bytes, "spatial_residual adds resident bytes");
    require(sr_cfg.stream_weight_bytes > base_cfg.stream_weight_bytes, "spatial_residual adds stream bytes");
    require(!error_of([&] { (void)model::LatentUpscaler::probe(bad_sr_p); }).empty(),
            "partial spatial_residual missing bias rejected");
  }

  {
    model::LatentUpscalerSpec s = model::parse_latent_upscaler_spec("latent-upscaler", "upsampler.safetensors:x2");
    require(s.mode == model::LatentUpscaleMode::upscale_only && s.denoise == 0.f && s.refvsr_steps() == 2 &&
                s.refine_steps == 0 && std::abs(s.scale - 2.0f) < 1e-6f,
            "plain :x2 defaults before checkpoint probe");
    models::h3::resolve_latent_upscaler_mode(s, true);
    require(s.mode == model::LatentUpscaleMode::refvsr && std::abs(s.denoise - 0.5f) < 1e-6f && s.refvsr_steps() == 2,
            "spatial_residual checkpoint auto-promotes :x2 to refvsr with denoise=0.5 steps=2");

    model::LatentUpscalerSpec s1 = model::parse_latent_upscaler_spec(
        "latent-upscaler", "upsampler.safetensors:denoise=0.4:steps=1:size=1440x2560");
    models::h3::resolve_latent_upscaler_mode(s1, true);
    require(s1.mode == model::LatentUpscaleMode::refvsr && std::abs(s1.denoise - 0.4f) < 1e-6f &&
                s1.refvsr_steps() == 1 && s1.width == 1440 && s1.height == 2560,
            "refvsr respects explicit :denoise/:steps/:size");

    model::LatentUpscalerSpec s_refvsr_bad_steps = model::parse_latent_upscaler_spec(
        "latent-upscaler", "upsampler.safetensors:denoise=0.4:steps=4");
    require(!error_of([&] { models::h3::resolve_latent_upscaler_mode(s_refvsr_bad_steps, true); }).empty(),
            "spatial_residual upsampler rejects :steps > 2 instead of silently running 2 steps");

    model::LatentUpscalerSpec s_split =
        model::parse_latent_upscaler_spec("latent-upscaler", "upsampler.safetensors:2+1");
    require(!error_of([&] { models::h3::resolve_latent_upscaler_mode(s_split, true); }).empty(),
            "spatial_residual upsampler rejects :<S1>+<S2> split mode");

    model::LatentUpscalerSpec s_steps =
        model::parse_latent_upscaler_spec("latent-upscaler", "lbh.safetensors:x2:steps=1");
    require(!error_of([&] { models::h3::resolve_latent_upscaler_mode(s_steps, false); }).empty(),
            "non-TaoMate upsampler rejects :steps=<1|2>");

    for (std::string_view bad : {
             "up.safetensors:refvsr:x2",
             "up.safetensors:sigma=0.5",
             "up.safetensors:2+1:steps=2",
             "up.safetensors:steps=3",
             "up.safetensors:denoise=0.0",
             "up.safetensors:denoise=1.5",
         }) {
      require(!error_of([&] { (void)model::parse_latent_upscaler_spec("latent-upscaler", bad); }).empty(),
              std::string("rejected bad latent-upscaler spec: ") + std::string(bad));
    }
    require(engine::find_option("hd-reference", &models::h3::family()) == nullptr,
            "hd-reference option is not exposed");

    auto check_err = [](std::initializer_list<std::string_view> pairs, const char* label) {
      const std::vector<std::string_view> v(pairs);
      require(!error_of([&] { models::h3::family().validate(engine::parse(v)); }).empty(), label);
    };
    auto check_ok = [](std::initializer_list<std::string_view> pairs, const char* label) {
      const std::vector<std::string_view> v(pairs);
      require(error_of([&] { models::h3::family().validate(engine::parse(v)); }).empty(), label);
    };
    const fs::path dummy_in = td.dir / "in.mp4";
    std::ofstream(dummy_in, std::ios::binary) << "stub";
    const std::string opt_canvas = "canvas=" + dummy_in.string();
    const std::string opt_sr = "latent-upscaler=" + sr_p.string() + ":x2";
    const std::string opt_sr_split = "latent-upscaler=" + sr_p.string() + ":2+1";
    const std::string opt_base = "latent-upscaler=" + base_p.string() + ":x2";
    const std::string opt_base_steps = "latent-upscaler=" + base_p.string() + ":x2:steps=1";
    check_ok({opt_sr, opt_canvas}, "auto-detected TaoMate upsampler allows standalone --canvas");
    check_ok({opt_sr, "audio=forced:0.5s-2.0s"}, "auto-detected TaoMate refvsr allows --audio START-END window");
    check_err({opt_sr, "remake=on"}, "auto-detected TaoMate refvsr rejects --remake");
    check_err({opt_sr, opt_canvas, "mask=m.png"}, "auto-detected TaoMate upsampler rejects --mask");
    check_err({opt_sr_split, "steps=3"}, "auto-detected TaoMate upsampler rejects :2+1 split");
    check_err({opt_base, opt_canvas}, "non-TaoMate :x2 rejects standalone --canvas without --mask");
    check_err({opt_base_steps}, "non-TaoMate upsampler rejects :steps=1");

    const std::vector<float> sig2 = model::refvsr_sigma_schedule(0.5f, 2, 12.0f);
    require(sig2.size() == 3 && std::abs(sig2[0] - 0.5f) < 1e-6f && std::abs(sig2[1] - (12.f / 37.f)) < 1e-6f &&
                sig2[2] == 0.f,
            "refvsr 2-step shift-12 schedule matches [0.5, 12/37, 0.0]");
    const std::vector<float> sig1 = model::refvsr_sigma_schedule(0.5f, 1, 12.0f);
    require(sig1.size() == 2 && std::abs(sig1[0] - 0.5f) < 1e-6f && sig1[1] == 0.f, "refvsr 1-step schedule");

    require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::refvsr, engine::AudioMode::generate, true) ==
                engine::AudioMode::locked_latent,
            "refvsr stage2 locks audio");
  }

  {
    const std::string_view def_args[] = {"latent-upscaler=up.safetensors:x2", "spark=on"};
    model::Options o_def = model::parse(def_args);
    models::h3::resolve_latent_upscaler_mode(o_def.latent_upscaler, true);
    const plan::Settings a2_def = models::h3::stage2_attention(o_def, o_def.attention);
    require(a2_def.warmup == 0.f && plan::warmup_steps(a2_def, 2) == 0,
            "refvsr denoise<=0.5 defaults stage2 spark-warmup to 0");
    require(plan::spark::reuse_permutation(a2_def, {.step = 1, .steps = 2}, 0, true),
            "refvsr warmup=0 unlocks Spark reblock_reuse on step 1");

    const std::string_view exp_args[] = {"latent-upscaler=up.safetensors:x2", "spark=on", "spark-warmup=0.5"};
    model::Options o_exp = model::parse(exp_args);
    models::h3::resolve_latent_upscaler_mode(o_exp.latent_upscaler, true);
    const plan::Settings a2_exp = models::h3::stage2_attention(o_exp, o_exp.attention);
    require(o_exp.attention.warmup_explicit && std::abs(a2_exp.warmup - 0.5f) < 1e-6f,
            "explicit --spark-warmup overrides refvsr default");
  }

  {
    model::LatentUpscalerConfig cfg{};
    cfg.in_channels = 24;
    cfg.channels = 512;
    cfg.emb_channels = 64;
    cfg.temporal_kernel = 5;
    cfg.groups = 32;
    cfg.in_blocks.assign(18, model::UpscalerBlockKind::res_block);
    cfg.out_blocks.assign(18, model::UpscalerBlockKind::res_block);
    cfg.max_raw_conv_bytes = std::size_t(3) * 512 * 9 * 512 * 2;
    cfg.resident_weight_bytes = std::size_t(660) << 20;
    cfg.stream_weight_bytes = std::size_t(50) << 20;
    constexpr std::size_t k_gib = std::size_t(1) << 30;
    const auto p22 = model::plan_upscaler_memory(cfg, 22, 64, 40, 128, 80, 12 * k_gib, 20 * k_gib);
    require(p22.tier == model::UpscalerMemPlan::Tier::resident_no_evict && p22.slab == 22,
            "T=22 picks single-pass slab=22 when VRAM allows");
  }
}

void test_refvsr_framing_and_ref_sizing() {
  {
    std::vector<std::uint8_t> r_small(std::size_t(512) * 512 * 3, 10);
    std::vector<std::uint8_t> r_port(std::size_t(1536) * 2048 * 3, 20);
    std::vector<std::uint8_t> r_land(std::size_t(1920) * 1080 * 3, 30);
    tela_picture pics[3] = {
        {r_small.data(), 512, 512, 0.0, 0},
        {r_port.data(), 1536, 2048, 0.0, 0},
        {r_land.data(), 1920, 1080, 0.0, 0},
    };
    tela_inputs in{};
    in.width = 1280;
    in.height = 2048;
    in.frames = 22;
    in.prompt = "multi-ref 768 test";
    in.sheets = pics;
    in.sheet_count = 3;
    engine::PackSettings ps{};
    ps.sheet_short_edge = model::k_refvsr_ref_short_edge;
    const engine::Geometry g = engine::geometry(in, ps);
    require(g.sheets.size() == 3, "3 sheets planned");
    require(g.sheets[0].width == 768 && g.sheets[0].height == 768, "<768px square ref upscaled to 768x768");
    require(g.sheets[1].width == 768 && g.sheets[1].height == 1024, "portrait ref sized to 768x1024");
    require(g.sheets[2].width == 1376 && g.sheets[2].height == 768, "landscape ref sized to 1376x768");
  }

  {
    model::LatentUpscalerSpec spec2x = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:x2");
    models::h3::resolve_latent_upscaler_mode(spec2x, true);
    const auto f73 = models::h3::plan_refvsr_framing(73, 576, 1024, 0, spec2x);
    require(f73.active && f73.src_frames == 73 && f73.native_frames == 73 && f73.pad_width == 640 &&
                f73.pad_height == 1024 && f73.pad_left == 32 && f73.pad_top == 0 && f73.stage2_width == 1280 &&
                f73.stage2_height == 2048 && f73.crop_x == 64 && f73.crop_y == 0 && f73.out_width == 1152 &&
                f73.out_height == 2048,
            "576x1024 73f mult-128 edge-pad framing");

    const auto f60 = models::h3::plan_refvsr_framing(60, 540, 960, 0, spec2x);
    require(f60.src_frames == 60 && f60.native_frames == 73 && f60.pad_width == 640 && f60.pad_height == 1024 &&
                f60.pad_left == 50 && f60.pad_top == 32 && f60.stage2_width == 1280 && f60.stage2_height == 2048 &&
                f60.crop_x == 100 && f60.crop_y == 64 && f60.out_width == 1080 && f60.out_height == 1920,
            "540x960 60f pads up to 73 frames and mult-128 without tail truncation");

    const auto f_clamped = models::h3::plan_refvsr_framing(60, 540, 960, 120, spec2x);
    require(f_clamped.src_frames == 60 && f_clamped.native_frames == 73,
            "requested_frames > src_frames clamps to src_frames without fabricating tail frames");
    const auto f_short = models::h3::plan_refvsr_framing(60, 540, 960, 30, spec2x);
    require(f_short.src_frames == 30 && f_short.native_frames == 39,
            "requested_frames < src_frames trims framing to requested count");

    const auto f_tiny = models::h3::plan_refvsr_framing(6, 10, 8, 0, spec2x);
    require(f_tiny.src_frames == 6 && f_tiny.native_frames == 22 && f_tiny.pad_width == 128 &&
                f_tiny.pad_height == 128 && f_tiny.stage2_width == 256 && f_tiny.stage2_height == 256 &&
                f_tiny.out_width == 20 && f_tiny.out_height == 16,
            "tiny 6f 10x8 clip framing");
    std::vector<std::uint8_t> src_rgb(std::size_t(6) * 8 * 10 * 3, 0);
    for (int fi = 0; fi < 6; ++fi) {
      for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 10; ++x) {
          const std::size_t idx = ((std::size_t(fi) * 8 + y) * 10 + x) * 3;
          src_rgb[idx] = std::uint8_t(fi * 30 + 10);
          src_rgb[idx + 1] = std::uint8_t(x * 20);
          src_rgb[idx + 2] = std::uint8_t(y * 25);
        }
      }
    }
    const std::vector<std::uint8_t> padded = models::h3::edge_pad_video_rgb(src_rgb.data(), 6, 10, 8, f_tiny);
    const std::size_t p_fbytes = std::size_t(f_tiny.pad_height) * f_tiny.pad_width * 3;
    require(padded.size() == std::size_t(22) * p_fbytes, "edge_pad_video_rgb output size");
    require(padded[0] == 10 && padded[1] == 0 && padded[2] == 0, "edge pad repeats border pixel");
    require(std::equal(padded.begin() + 5 * p_fbytes, padded.begin() + 6 * p_fbytes, padded.begin() + 21 * p_fbytes),
            "tail frames repeat last source frame");

    engine::Decoded dec{};
    dec.frame_count = f_tiny.native_frames;
    dec.width = f_tiny.stage2_width;
    dec.height = f_tiny.stage2_height;
    dec.frames.assign(std::size_t(dec.frame_count) * dec.height * dec.width * 3, 77);
    const std::size_t mark_px = ((std::size_t(f_tiny.crop_y) * dec.width) + f_tiny.crop_x) * 3;
    dec.frames[mark_px] = 123;
    dec.audio.assign(std::size_t(32000) * 2, 0.25f);
    dec.audio_rate = 32000;
    std::vector<float> orig_pcm(std::size_t(48000) * 2, 0.5f);
    models::h3::CanvasState cv;
    cv.active = true;
    cv.refvsr_framing = f_tiny;
    cv.audio = orig_pcm;
    cv.audio_samples = 48000;
    cv.audio_rate = 48000;
    cv.encode_audio_locked = true;
    models::h3::composite_canvas(cv, {}, dec);
    require(dec.frame_count == 6 && dec.width == 20 && dec.height == 16 && dec.frames[0] == 123,
            "composite_canvas crops spatial + trims frames for RefVSR");
    require(dec.audio_rate == 48000 && dec.audio.size() == std::size_t(12000) * 2 && dec.audio[0] == 0.5f,
            "composite_canvas restores original PCM trimmed to orig_frames");
  }
}

void test_partial_audio_lock_matrix() {
  using LM = model::LatentUpscaleMode;
  using AM = engine::AudioMode;
  using AW = engine::AudioWindow;
  const AW k_win{500, 1500};
  const AW k_none{};

  require(!engine::is_partial_audio_lock(AM::generate, k_win) && !engine::is_partial_audio_lock(AM::none, k_win) &&
              !engine::is_partial_audio_lock(AM::forced, k_none) &&
              !engine::is_partial_audio_lock(AM::locked_latent, k_none),
          "is_partial_audio_lock false for non-partial modes");
  require(engine::is_partial_audio_lock(AM::forced, k_win) && engine::is_partial_audio_lock(AM::locked_latent, k_win),
          "is_partial_audio_lock true for both forced and locked_latent with active window");
  require(engine::needs_audio_decode(AM::forced, k_win) && engine::needs_audio_decode(AM::locked_latent, k_win) &&
              !engine::needs_audio_decode(AM::forced, k_none) && !engine::needs_audio_decode(AM::none, k_none),
          "needs_audio_decode covers partial audio lock across stage1 and stage2");

  const std::array<LM, 4> all_modes = {LM::split, LM::refine, LM::refvsr, LM::upscale_only};
  struct AudioCase {
    AM mode;
    AW win;
  };
  const std::array<AudioCase, 4> all_audio = {
      AudioCase{AM::generate, k_none},
      AudioCase{AM::forced, k_none},
      AudioCase{AM::forced, k_win},
      AudioCase{AM::none, k_none},
  };

  for (LM lm : all_modes) {
    for (const AudioCase& ac : all_audio) {
      for (bool has_lat : {false, true}) {
        const AM got = models::h3::stage2_audio_mode(lm, ac.mode, has_lat, ac.win);
        const bool lock_in_s2 = (lm == LM::refine || lm == LM::refvsr) && has_lat &&
                                (ac.mode == AM::generate || engine::is_partial_audio_lock(ac.mode, ac.win));
        const AM want = lock_in_s2 ? AM::locked_latent : ac.mode;
        require(got == want, "stage2_audio_mode mismatch across 4x4x2 matrix");
      }
    }
  }

  constexpr int k_w = 128, k_h = 128, k_frames = 73, k_text = 8;
  constexpr int k_sr = 32000;
  std::vector<float> forced_pcm(std::size_t(k_sr) * 4 * 2);
  for (std::size_t i = 0; i < forced_pcm.size(); ++i) forced_pcm[i] = 0.75f;
  std::vector<float> guide_pcm(std::size_t(k_sr) * 4 * 2, -0.5f);
  std::vector<std::uint8_t> guide_rgb(std::size_t(k_frames) * 64 * 64 * 3, 42);

  tela_inputs in_sa{};
  in_sa.width = k_w, in_sa.height = k_h, in_sa.frames = k_frames, in_sa.seed = 42;
  in_sa.prompt = "partial audio lock matrix";
  in_sa.audio = forced_pcm.data(), in_sa.audio_samples = k_sr * 4, in_sa.audio_rate = k_sr, in_sa.audio_channels = 2;

  engine::PackSettings base_pack{};
  base_pack.knots = {0.75f, 0.35f, 0.f};
  base_pack.sampler = model::Sampler::lcm;
  base_pack.audio_mode = AM::forced;
  base_pack.audio_window = k_win;

  const engine::Geometry g_sa = engine::geometry(in_sa, base_pack);
  const std::size_t v_floats =
      std::size_t(model::latent_channels) * g_sa.video_t * (g_sa.height / 16) * (g_sa.width / 16);
  const std::size_t a_floats = std::size_t(model::audio_in) * model::audio_streams * g_sa.audio_t;

  engine::Encoded enc_sa{};
  enc_sa.prompt.tags.assign(k_text, 1);
  enc_sa.prompt.states.resize(std::size_t(k_text) * model::text_dim);
  enc_sa.canvas.t = g_sa.video_t, enc_sa.canvas.h = g_sa.height / 16, enc_sa.canvas.w = g_sa.width / 16;
  enc_sa.canvas.latent.assign(v_floats, 0.1f);
  enc_sa.sound.standalone_refs.push_back(
      {std::vector<float>(std::size_t(model::audio_in) * model::audio_streams * g_sa.standalone_audios[0].reference_t,
                          0.2f),
       g_sa.standalone_audios[0].reference_t});
  enc_sa.sound.target = {std::vector<float>(a_floats, 0.4f), g_sa.audio_t};

  std::vector<float> s1_audio_state(a_floats);
  for (std::size_t i = 0; i < a_floats; ++i) s1_audio_state[i] = float(int(i % 19) - 9) * 0.1f;
  std::vector<std::vector<float>> s1_step_noise(7, std::vector<float>(a_floats, 0.33f));
  s1_step_noise[6].assign(a_floats, -0.77f);

  for (LM lm : all_modes) {
    for (const AudioCase& ac : all_audio) {
      model::Request req = engine::pack(enc_sa, in_sa, base_pack);
      const std::vector<float> before_audio = req.audio;
      const std::vector<float> before_sn = req.step_noise_audio[0];
      std::vector<float> st_copy = s1_audio_state;
      std::vector<std::vector<float>> sn_copy = s1_step_noise;
      models::h3::apply_split_audio_carry(lm, ac.mode, 6, st_copy, sn_copy, req, ac.win);
      const bool should_carry =
          lm == LM::split && (ac.mode == AM::generate || engine::is_partial_audio_lock(ac.mode, ac.win));
      if (should_carry) {
        require(req.audio == s1_audio_state && req.step_noise_audio[0] == s1_step_noise[6],
                "apply_split_audio_carry carries audio_state and step_noise for split generate and partial lock");
      } else {
        require(req.audio == before_audio && req.step_noise_audio[0] == before_sn,
                "apply_split_audio_carry leaves audio untouched for non-split or non-carried modes");
      }
    }
  }

  {
    const model::Request split_req = engine::pack(enc_sa, in_sa, base_pack);
    const int s0 = 20, s1 = 60;
    require(split_req.mask_audio.size() == a_floats, "split partial-lock mask_audio populated");
    require(split_req.mask_audio[0] == 1.f && split_req.mask_audio[std::size_t(s0)] == 0.f &&
                split_req.mask_audio[std::size_t(s1 - 1)] == 0.f && split_req.mask_audio[std::size_t(s1)] == 1.f,
            "split partial-lock pins [500ms,1500ms) and leaves outside generated regions open");
    const engine::WindowPlan single = engine::plan_windows(g_sa.video_t, g_sa.audio_t, 0, 0, 0);
    require(error_of([&] {
              engine::check_render_compat(g_sa, single, {.audio_mode = AM::forced, .audio_window = k_win});
            }).empty(),
            "check_render_compat accepts split partial audio lock");
  }

  for (LM lm : {LM::refine, LM::refvsr}) {
    engine::PackSettings s2_pack = base_pack;
    s2_pack.audio_mode = models::h3::stage2_audio_mode(lm, AM::forced, true, k_win);
    require(s2_pack.audio_mode == AM::locked_latent, "refine/refvsr partial lock transitions stage2 to locked_latent");

    const engine::Geometry g2 = engine::geometry(in_sa, s2_pack);
    require(g2.audio_mode == AM::locked_latent && g2.audio_window == k_win && g2.forced_audio().cut > 0,
            "stage2 geometry preserves audio_window and forced audio cut");
    const engine::WindowPlan single = engine::plan_windows(g2.video_t, g2.audio_t, 0, 0, 0);
    require(error_of([&] {
              engine::check_render_compat(g2, single, {.audio_mode = s2_pack.audio_mode, .audio_window = k_win});
            }).empty(),
            "check_render_compat accepts stage2 locked_latent + audio_window with forced source");

    engine::Geometry g_no_src = g2;
    g_no_src.standalone_audios.clear();
    require(!error_of([&] {
               engine::check_render_compat(g_no_src, single, {.audio_mode = AM::locked_latent, .audio_window = k_win});
             }).empty(),
            "check_render_compat rejects locked_latent + audio_window without forced audio source");

    engine::Encoded enc_s2 = enc_sa;
    enc_s2.canvas.audio_t = g2.audio_t;
    enc_s2.canvas.audio_latent.assign(a_floats, 0.25f);
    const model::Request s2_req = engine::pack(enc_s2, in_sa, s2_pack);
    require(s2_req.mask_audio.size() == a_floats &&
                std::all_of(s2_req.mask_audio.begin(), s2_req.mask_audio.end(), [](float m) { return m == 0.f; }),
            "refine/refvsr stage2 pins full stage1 denoised audio latent");
    require(std::abs(s2_req.clean_audio.front() - 0.25f * s2_req.audio_scale) < 1e-5f,
            "refine/refvsr stage2 seeds clean_audio from stage1 denoised latent");

    const tela_audio_ref src = engine::forced_audio_source(in_sa, g2.audio_mode, g2.is_guide0_prompt_only(), k_win);
    require(src.pcm == forced_pcm.data() && src.samples == k_sr * 4,
            "forced_audio_source retains original forced PCM under stage2 locked_latent");
    std::vector<float> dec_stereo(std::size_t(k_sr) * 3 * 2, -0.25f);
    engine::splice_audio_window(dec_stereo, k_sr, src, g2.forced_audio().cut, k_win);
    const std::size_t w0 = std::size_t(k_sr / 2);
    const std::size_t w1 = std::size_t((k_sr * 3) / 2);
    require(dec_stereo[2 * (w0 - 1)] == -0.25f && dec_stereo[2 * w0] == 0.75f &&
                dec_stereo[2 * (w1 - 1)] == 0.75f && dec_stereo[2 * w1] == -0.25f,
            "decode splices sample-exact [500ms,1500ms) while preserving generated regions outside window");
  }

  {
    tela_video g_vid{guide_rgb.data(), k_frames, 64, 64, 24.f, 0.0, guide_pcm.data(), k_sr * 4, k_sr, 2, 0};
    tela_inputs in_vg{};
    in_vg.width = k_w, in_vg.height = k_h, in_vg.frames = k_frames, in_vg.seed = 42;
    in_vg.prompt = "guide with audio + external partial audio lock";
    in_vg.guides = &g_vid, in_vg.guide_count = 1;
    in_vg.audio = forced_pcm.data(), in_vg.audio_samples = k_sr * 4, in_vg.audio_rate = k_sr, in_vg.audio_channels = 2;

    const engine::Geometry g_s1 = engine::geometry(in_vg, base_pack);
    require(g_s1.guides.size() == 1 && g_s1.standalone_audios.empty(),
            "stage1 single guide + external partial-lock audio attaches external audio to guide");

    engine::PackSettings s2_pack = base_pack;
    s2_pack.audio_mode = models::h3::stage2_audio_mode(LM::refine, AM::forced, true, k_win);
    const engine::Geometry g_s2 = engine::geometry(in_vg, s2_pack);
    require(g_s2.guides.size() == 1 && g_s2.standalone_audios.empty() &&
                g_s2.guides[0].audio.reference_t == g_s1.guides[0].audio.reference_t,
            "stage2 locked_latent + audio_window keeps identical guide/standalone audio layout as stage1");

    const tela_audio_ref src = engine::forced_audio_source(in_vg, g_s2.audio_mode, g_s2.is_guide0_prompt_only(), k_win);
    require(src.pcm == forced_pcm.data(),
            "forced_audio_source returns external --audio PCM (not guide audio) in stage2 locked_latent");

    engine::Encoded enc_vg{};
    enc_vg.prompt = enc_sa.prompt;
    enc_vg.canvas = enc_sa.canvas;
    enc_vg.canvas.audio_t = g_s2.audio_t;
    enc_vg.canvas.audio_latent.assign(a_floats, 0.2f);
    const int gt = engine::latent_frames(g_s2.guides[0].frames);
    const int gh = g_s2.guides[0].height / 16, gw = g_s2.guides[0].width / 16;
    enc_vg.guides.push_back(
        {std::vector<float>(std::size_t(model::latent_channels) * gt * gh * gw, 0.1f), gt, gh, gw, {}, {}});
    enc_vg.sound.guide_refs.push_back(
        {std::vector<float>(std::size_t(model::audio_in) * model::audio_streams * g_s2.guides[0].audio.reference_t, 0.2f),
         g_s2.guides[0].audio.reference_t});
    const model::Request vg_s2_req = engine::pack(enc_vg, in_vg, s2_pack);
    require(vg_s2_req.mask_audio.size() == a_floats && vg_s2_req.mask_audio[0] == 0.f,
            "stage2 pack succeeds with guide+audio and external partial-lock audio");
  }

  {
    model::LatentUpscalerSpec spec2x = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:x2");
    models::h3::resolve_latent_upscaler_mode(spec2x, true);
    const auto f_tiny = models::h3::plan_refvsr_framing(6, 10, 8, 0, spec2x);
    models::h3::CanvasState cv{};
    cv.active = true;
    cv.refvsr_framing = f_tiny;
    cv.audio.assign(std::size_t(k_sr) * 2 * 2, 0.9f);
    cv.audio_samples = k_sr * 2;
    cv.audio_rate = k_sr;
    cv.encode_audio_locked = false;

    engine::Decoded dec{};
    dec.frame_count = f_tiny.native_frames;
    dec.width = f_tiny.stage2_width;
    dec.height = f_tiny.stage2_height;
    dec.frames.assign(std::size_t(dec.frame_count) * dec.height * dec.width * 3, 55);
    dec.audio.assign(std::size_t(k_sr) * 2, -0.25f);
    dec.audio_rate = k_sr;
    models::h3::composite_canvas(cv, {}, dec);
    require(dec.audio_rate == k_sr && dec.audio.size() == std::size_t(k_sr / 4) * 2 && dec.audio[0] == -0.25f,
            "composite_canvas with encode_audio_locked=false trims decoded audio without overwriting from canvas.audio");
  }

  {
    require(!models::h3::carry_standalone_canvas_audio(true, true, AM::forced, k_win),
            "standalone RefVSR + latent canvas with audio + partial audio window must NOT carry stale canvas audio");
    require(!models::h3::carry_standalone_canvas_audio(true, true, AM::locked_latent, k_win),
            "standalone RefVSR + locked_latent partial audio window must NOT carry stale canvas audio");
    require(models::h3::carry_standalone_canvas_audio(true, true, AM::locked_latent, k_none) &&
                models::h3::carry_standalone_canvas_audio(true, true, AM::generate, k_none) &&
                models::h3::carry_standalone_canvas_audio(true, true, AM::forced, k_none),
            "standalone RefVSR without partial audio window carries canvas audio latent");
    require(!models::h3::carry_standalone_canvas_audio(true, false, AM::generate, k_none) &&
                !models::h3::carry_standalone_canvas_audio(false, true, AM::generate, k_none),
            "carry_standalone_canvas_audio requires both skip_stage1_dit and has_canvas_audio");

    const bool carried = models::h3::carry_standalone_canvas_audio(true, true, AM::forced, k_win);
    const AM s2_mode = models::h3::stage2_audio_mode(LM::refvsr, AM::forced, carried, k_win);
    require(s2_mode == AM::forced,
            "standalone RefVSR + latent canvas audio + partial window stays AudioMode::forced for stage2");
    engine::PackSettings refvsr_pack = base_pack;
    refvsr_pack.audio_mode = s2_mode;
    const model::Request refvsr_req = engine::pack(enc_sa, in_sa, refvsr_pack);
    require(refvsr_req.mask_audio.size() == a_floats && refvsr_req.mask_audio[0] == 1.f &&
                refvsr_req.mask_audio[20] == 0.f && refvsr_req.mask_audio[60] == 1.f,
            "standalone RefVSR partial audio window packs open/locked mask on forced soundtrack instead of pinning stale canvas audio");
  }
}

void test_unified_refine_modifiers_same_size_and_sampler() {
  {
    const auto s =
        model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:denoise=0.4:steps=6:sampler=euler");
    require(s.has_checkpoint() && s.active() && !s.same_size, "checkpoint refine flags");
    require(s.mode == model::LatentUpscaleMode::refine && std::abs(s.denoise - 0.4f) < 1e-6f && s.refine_steps == 6 &&
                s.stage2_sampler == model::Sampler::euler,
            "denoise=0.4:steps=6:sampler=euler");
  }
  {
    const auto reordered = model::parse_latent_upscaler_spec(
        "latent-upscaler", R"(C:\models\up.safetensors:sampler=EULER:steps=4:size=1920x1088:denoise=0.5)");
    require(reordered.checkpoint.string() == R"(C:\models\up.safetensors)", "Windows drive letter preserved");
    require(reordered.mode == model::LatentUpscaleMode::refine && std::abs(reordered.denoise - 0.5f) < 1e-6f &&
                reordered.refine_steps == 4 && reordered.width == 1920 && reordered.height == 1088 &&
                reordered.stage2_sampler == model::Sampler::euler,
            "reordered modifiers + Windows drive letter + uppercase sampler");
  }
  for (const auto& [name, val] : model::sampler_names) {
    const std::string spec_str = std::string("none:denoise=0.35:steps=3:sampler=") + std::string(name);
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", spec_str);
    require(s.same_size && !s.has_checkpoint() && s.active() && s.mode == model::LatentUpscaleMode::refine &&
                s.refine_steps == 3 && s.stage2_sampler == val,
            std::string("same-size accepts canonical sampler ") + std::string(name));
  }
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "none:denoise=0.3");
    require(s.same_size && !s.has_checkpoint() && s.active() && s.mode == model::LatentUpscaleMode::refine &&
                s.refine_steps == 0 && !s.stage2_sampler,
            "none:denoise=0.3 defaults");
    const auto [w, h] = models::h3::resolve_upscale_target_size(s, 1024, 576);
    require(w == 1024 && h == 576, "same-size refine preserves source dimensions");
    model::LatentUpscalerSpec copy = s;
    models::h3::resolve_latent_upscaler_mode(copy, true);
    require(copy == s, "resolve_latent_upscaler_mode is a no-op when !has_checkpoint()");

    const auto off = model::parse_latent_upscaler_spec("latent-upscaler", "off:sampler=res_2s:denoise=0.5:steps=2");
    require(off.same_size && !off.has_checkpoint() && off.active() && off.refine_steps == 2 &&
                off.stage2_sampler == model::Sampler::res_2s,
            "off: head with reordered modifiers");

    const std::string_view clear_none[] = {"latent-upscaler=none:denoise=0.3", "latent-upscaler=none"};
    const auto cleared_none = model::parse(clear_none);
    require(!cleared_none.latent_upscaler.active() && !cleared_none.latent_upscaler.same_size,
            "bare latent-upscaler=none clears previous spec");
    const std::string_view clear_off[] = {"latent-upscaler=none:denoise=0.3", "latent-upscaler=off"};
    require(!model::parse(clear_off).latent_upscaler.active(), "bare latent-upscaler=off clears previous spec");
  }
  {
    const std::vector<std::string_view> v = {"latent-upscaler=none:denoise=0.3:steps=4:sampler=euler", "steps=8"};
    const engine::Options common = engine::parse(v);
    require(error_of([&] { models::h3::family().validate(common); }).empty(),
            "family().validate accepts same-size refine without any checkpoint file on disk");
    model::Options mo = model::parse(common);
    mo.pack.knots = {1.0f, 0.875f, 0.75f, 0.625f, 0.5f, 0.375f, 0.25f, 0.125f, 0.0f};
    mo.pack.shift_video = 12.f;
    const model::StepHead head{};
    const auto plan = models::h3::plan_two_stage_schedule(mo, head);
    require(plan.active && plan.stage1_knots == mo.pack.knots && plan.stage2_knots.size() == 5 &&
                std::abs(plan.stage2_knots.front() - 0.3f) < 1e-6f && plan.stage2_knots.back() == 0.f,
            "same-size refine plans 4 explicit shifted steps");
    require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::refine, engine::AudioMode::generate, true) ==
                engine::AudioMode::locked_latent,
            "same-size refine locks generated audio");
  }
  {
    const model::StepHead head{};
    const std::string_view base_spec[] = {"latent-upscaler=up.safetensors:2+1"};
    const std::string_view euler_spec[] = {"latent-upscaler=up.safetensors:2+1:sampler=euler"};
    const auto plan_base = models::h3::plan_two_stage_schedule(model::parse(base_spec), head);
    const auto plan_euler = models::h3::plan_two_stage_schedule(model::parse(euler_spec), head);
    require(plan_base.stage1_knots == plan_euler.stage1_knots &&
                plan_base.stage2_knots == plan_euler.stage2_knots && plan_base.split_sigma == plan_euler.split_sigma,
            ":sampler=euler leaves split sigma schedule untouched");
  }
  {
    cli::RenderSpec http_spec;
    const nlohmann::json ok_body = {{"prompt", "hi"},
                                    {"latent-upscaler", "none:denoise=0.3:steps=4:sampler=euler"}};
    require(error_of([&] {
              cli::parse_spec_json(ok_body, http_spec, cli::SpecPolicy::http_upload, &models::h3::family());
            }).empty(),
            "HTTP bare_model_id accepts none:denoise=0.3:steps=4:sampler=euler");
    cli::RenderSpec bad_http;
    const nlohmann::json deny_body = {{"prompt", "hi"}, {"stop-preview", "on"}};
    require(!error_of([&] {
              cli::parse_spec_json(deny_body, bad_http, cli::SpecPolicy::http_upload, &models::h3::family());
            }).empty(),
            "HTTP policy denies stop-preview");
  }

  for (std::string_view bad : {
           "",
           ":denoise=0.3",
           "  :denoise=0.3",
           "none",
           "off",
           "none:",
           "none:steps=4",
           "none:sampler=euler",
           "none:x2:denoise=0.3",
           "none:size=1024x1024:denoise=0.3",
           "none:2+1:denoise=0.3",
           "none:split=0.5:denoise=0.3",
           "up.safetensors::denoise=0.3",
           "up.safetensors:denoise=",
           "up.safetensors:=0.3",
           "up.safetensors:unknown=1",
           "up.safetensors:denoise=0",
           "up.safetensors:denoise=-0.2",
           "up.safetensors:denoise=1.5",
           "up.safetensors:denoise=nan",
           "up.safetensors:denoise=inf",
           "up.safetensors:denoise=0.3:denoise=0.4",
           "up.safetensors:steps=0",
           "up.safetensors:steps=-1",
           "up.safetensors:steps=abc",
           "up.safetensors:steps=4",
           "up.safetensors:denoise=0.3:steps=0",
           "up.safetensors:denoise=0.3:steps=-1",
           "up.safetensors:denoise=0.3:steps=abc",
           "up.safetensors:denoise=0.3:steps=1001",
           "up.safetensors:denoise=0.3:steps=4:steps=5",
           "up.safetensors:2+1:steps=3",
           "up.safetensors:1001+1",
           "up.safetensors:sampler=euler",
           "up.safetensors:x2:sampler=euler",
           "up.safetensors:2+1:sampler=bogus",
           "up.safetensors:2+1:sampler=euler:sampler=lcm",
           "up.safetensors:denoise=0.3:sampler=",
           R"(C:\models\up.safetensors:denoise=0.3:steps=0)",
       }) {
    require(!error_of([&] { (void)model::parse_latent_upscaler_spec("latent-upscaler", bad); }).empty(),
            std::string("rejected bad latent-upscaler spec: ") + std::string(bad));
  }

  const std::vector<float> base8{1.0f, 0.875f, 0.75f, 0.625f, 0.5f, 0.375f, 0.25f, 0.125f, 0.0f};
  auto check_sched = [&](float denoise, float shift, int override_steps, std::size_t want_knots) {
    const std::vector<float> knots = engine::inpaint::denoise_sigmas(base8, denoise, shift, override_steps);
    require(knots.size() == want_knots, std::format("override {} -> {} knots", override_steps, want_knots));
    require(std::abs(knots.front() - denoise) < 1e-6f, "schedule starts at denoise sigma");
    require(std::abs(knots.back()) < 1e-6f, "schedule ends at zero");
    for (std::size_t i = 1; i < knots.size(); ++i)
      require(knots[i] < knots[i - 1], "schedule is strictly decreasing");
    return knots;
  };
  const std::vector<float> reused = check_sched(0.3f, 1.0f, 0, 4);
  require(reused[1] == 0.25f && reused[2] == 0.125f, "default refine reuses stage-1 knots below denoise");
  for (int st : {1, 2, 4, 5, 12}) {
    check_sched(0.3f, 1.0f, st, std::size_t(st) + 1);
    check_sched(0.3f, 12.0f, st, std::size_t(st) + 1);
  }
  const std::vector<float> s_refvsr = model::refvsr_sigma_schedule(0.5f, 2, 12.0f);
  const std::vector<float> s_den = check_sched(0.5f, 12.0f, 2, 3);
  for (std::size_t i = 0; i < 3; ++i)
    require(std::abs(s_den[i] - s_refvsr[i]) < 1e-6f, "denoise_sigmas matches refvsr_sigma_schedule");
  require(!error_of([&] { (void)engine::inpaint::denoise_sigmas(base8, 0.3f, 1.0f, -1); }).empty(),
          "negative steps_override rejected");
  require(!error_of([&] { (void)engine::inpaint::denoise_sigmas(base8, 0.3f, 0.0f, 4); }).empty(),
          "non-positive shift_video rejected");
}

void test_weighted_multistage_progress_bands_and_scope_guard() {
  int idx = -1, cnt = -1;
  double lo = -1.0, hi = -1.0;
  require(tela_get_progress_pass(nullptr, &idx, &cnt, &lo, &hi) != 0, "tela_get_progress_pass(nullptr) fails");
  require(std::string_view(tela_error(nullptr)).find("tela_get_progress_pass") != std::string_view::npos,
          "tela_get_progress_pass(nullptr) populates tela_error");

  tela_engine stub{};
  require(tela_get_progress_pass(&stub, &idx, &cnt, &lo, &hi) == 0, "tela_get_progress_pass default ok");
  require(idx == 0 && cnt == 1 && lo == 0.0 && hi == 1.0, "default pass band is [0, 1]");
  require(tela_get_progress_pass(&stub, nullptr, nullptr, nullptr, nullptr) == 0, "optional out pointers may be NULL");

  const auto eq_bands = engine::compute_progress_bands(std::array<double, 2>{4.0, 4.0});
  require(eq_bands.size() == 2 && std::abs(eq_bands[0].end - 0.5) < 1e-9 && std::abs(eq_bands[1].start - 0.5) < 1e-9 &&
              eq_bands[1].end == 1.0,
          "symmetric 4+4 split -> 50/50 bands");

  const auto asym_bands = engine::compute_progress_bands(std::array<double, 2>{17.0, 8.0});
  require(asym_bands.size() == 2 && std::abs(asym_bands[0].end - (17.0 / 25.0)) < 1e-9 &&
              std::abs(asym_bands[1].start - (17.0 / 25.0)) < 1e-9 && asym_bands[1].end == 1.0,
          "asymmetric 17+8 split -> 68/32 weighted bands");

  bool caught = false;
  try {
    engine::ScopedProgressBand outer(&stub.progress_bands, asym_bands[0]);
    require(tela_get_progress_pass(&stub, &idx, &cnt, &lo, &hi) == 0, "read pass inside scope");
    require(idx == 0 && cnt == 2 && std::abs(hi - 0.68) < 1e-9, "active pass matches band 0");
    {
      engine::ScopedProgressBand nested(&stub.progress_bands, engine::ProgressBand{1, 2, 0.5, 1.0});
      require(tela_get_progress_pass(&stub, &idx, &cnt, &lo, &hi) == 0, "read nested pass");
      require(std::abs(lo - 0.34) < 1e-9 && std::abs(hi - 0.68) < 1e-9, "nested subband composes linearly");
      throw std::runtime_error("simulated cancellation");
    }
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "simulated throw propagated");
  require(tela_get_progress_pass(&stub, &idx, &cnt, &lo, &hi) == 0, "read pass after throw");
  require(idx == 0 && cnt == 1 && lo == 0.0 && hi == 1.0, "RAII ScopedProgressBand resets pass state after throw");

  model::StepHead plain_head{};
  {
    model::Options o;
    o.pack.sampler = model::Sampler::euler;
    o.steps = 25;
    o.latent_upscaler = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:17+8");
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    const auto bands = models::h3::planned_two_stage_bands(plan, 1);
    require(plan.stage1_steps == 17 && plan.stage2_steps == 8, "split 17+8 step counts");
    require(bands.size() == 2 && std::abs(bands[0].end - (17.0 / 25.0)) < 1e-9 &&
                std::abs(bands[1].start - (17.0 / 25.0)) < 1e-9 && bands[1].end == 1.0,
            "planned_two_stage_bands(:17+8) weights 17:8");
  }
  {
    model::Options o;
    o.pack.sampler = model::Sampler::euler;
    o.pack.knots = model::shifted_schedule(25, 6.0f);
    o.latent_upscaler = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:denoise=0.2");
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    const auto bands = models::h3::planned_two_stage_bands(plan, 1);
    require(plan.stage1_steps == 25 && plan.stage2_steps > 0 && plan.stage2_steps < 25, "refine denoise=0.2 steps");
    const double expected_split = double(plan.stage1_steps) / double(plan.stage1_steps + plan.stage2_steps);
    require(bands.size() == 2 && std::abs(bands[0].end - expected_split) < 1e-9 &&
                std::abs(bands[1].start - expected_split) < 1e-9,
            "planned_two_stage_bands(:denoise=0.2) weights by actual step counts");
  }
  {
    model::Options o;
    o.pack.sampler = model::Sampler::euler;
    o.pack.knots = model::shifted_schedule(6, 12.0f);
    o.latent_upscaler = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:x2");
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    const auto bands = models::h3::planned_two_stage_bands(plan, 1);
    require(bands.size() == 1 && bands[0].start == 0.0 && bands[0].end == 1.0, "upscale_only keeps single [0,1] band");
  }
  {
    model::Options o;
    o.pack.sampler = model::Sampler::euler;
    o.pack.knots = model::shifted_schedule(6, 12.0f);
    o.latent_upscaler = model::parse_latent_upscaler_spec("latent-upscaler", "refvsr.safetensors:steps=2");
    models::h3::resolve_latent_upscaler_mode(o.latent_upscaler, true, false);
    auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    const auto two_pass = models::h3::planned_two_stage_bands(plan, 1);
    require(two_pass.size() == 2 && std::abs(two_pass[0].end - 0.75) < 1e-9, "refvsr 6+2 -> 75/25 bands");
    plan.skip_stage1_dit = true;
    const auto one_pass = models::h3::planned_two_stage_bands(plan, 1);
    require(one_pass.size() == 1 && one_pass[0].start == 0.0 && one_pass[0].end == 1.0,
            "refvsr + skip_stage1_dit keeps single [0,1] band");
  }
}

void test_stage2_spark_warmup_cartesian_matrix() {
  for (std::string_view bad : {
           "up.safetensors:4+2:spark-warmup=-0.1",
           "up.safetensors:4+2:spark-warmup=1.01",
           "up.safetensors:4+2:spark-warmup=nan",
           "up.safetensors:4+2:spark-warmup=inf",
           "up.safetensors:4+2:spark-warmup=0:spark-warmup=0.5",
           "up.safetensors:x2:spark-warmup=0",
           "up.safetensors:x2:spark-warmup=0.2",
           "up.safetensors:denoise=0.5:spark-warmup=2",
       }) {
    require(!error_of([&] { (void)model::parse_latent_upscaler_spec("latent-upscaler", bad); }).empty(),
            std::string("rejected bad :spark-warmup spec: ") + std::string(bad));
  }
  require(!error_of([] {
            const std::vector<std::string_view> v = {"spark-warmup-stage2=0"};
            (void)model::parse(engine::parse(v));
          }).empty(),
          "top-level --spark-warmup-stage2 must NOT exist");

  enum class ModeCase : std::uint8_t { none_same, split, refine, refvsr, upscale_only };
  enum class WarmupCase : std::uint8_t { def, stage1_04, stage2_0, stage2_05, both_s1_04_s2_0 };

  for (ModeCase mode : {ModeCase::none_same, ModeCase::split, ModeCase::refine, ModeCase::refvsr, ModeCase::upscale_only}) {
    for (float denoise : {0.35f, 0.50f, 0.75f}) {
      for (WarmupCase wc : {WarmupCase::def, WarmupCase::stage1_04, WarmupCase::stage2_0, WarmupCase::stage2_05,
                            WarmupCase::both_s1_04_s2_0}) {
        const bool has_s2_mod =
            (wc == WarmupCase::stage2_0 || wc == WarmupCase::stage2_05 || wc == WarmupCase::both_s1_04_s2_0);
        if (mode == ModeCase::upscale_only && has_s2_mod) continue;

        std::string spec_str;
        if (mode == ModeCase::none_same) spec_str = std::format("none:denoise={:.2f}", denoise);
        else if (mode == ModeCase::split) spec_str = "up.safetensors:4+2";
        else if (mode == ModeCase::refine) spec_str = std::format("up.safetensors:denoise={:.2f}", denoise);
        else if (mode == ModeCase::refvsr) spec_str = std::format("refvsr.safetensors:denoise={:.2f}:steps=2", denoise);
        else spec_str = "up.safetensors:x2";

        if (wc == WarmupCase::stage2_0 || wc == WarmupCase::both_s1_04_s2_0) spec_str += ":spark-warmup=0";
        else if (wc == WarmupCase::stage2_05) spec_str += ":spark-warmup=0.5";

        std::vector<std::string> owned = {"spark=on", "latent-upscaler=" + spec_str};
        if (mode == ModeCase::split) owned.push_back("steps=6");
        if (wc == WarmupCase::stage1_04 || wc == WarmupCase::both_s1_04_s2_0) owned.push_back("spark-warmup=0.4");
        std::vector<std::string_view> views(owned.begin(), owned.end());
        model::Options opts = model::parse(engine::parse(views));
        if (mode == ModeCase::refvsr) models::h3::resolve_latent_upscaler_mode(opts.latent_upscaler, true, false);

        const float expect_s1 = (wc == WarmupCase::stage1_04 || wc == WarmupCase::both_s1_04_s2_0) ? 0.4f : 0.2f;
        require(std::abs(opts.attention.warmup - expect_s1) < 1e-6f,
                "stage-1 warmup invariance for " + spec_str);

        const plan::Settings s2 = models::h3::stage2_attention(opts, opts.attention);
        float expect_s2 = expect_s1;
        if (wc == WarmupCase::stage2_0 || wc == WarmupCase::both_s1_04_s2_0) expect_s2 = 0.0f;
        else if (wc == WarmupCase::stage2_05) expect_s2 = 0.5f;
        else if (wc == WarmupCase::def &&
                 (mode == ModeCase::split || (mode == ModeCase::refvsr && denoise <= 0.5f)))
          expect_s2 = 0.0f;
        require(std::abs(s2.warmup - expect_s2) < 1e-6f,
                "stage-2 warmup mismatch for " + spec_str + " (got " + std::to_string(s2.warmup) + ", expected " +
                    std::to_string(expect_s2) + ")");
      }
    }
  }
}

void test_video_only_lora_audio_warning() {
  auto make_opts = [](const char* lora_name, float strength, engine::AudioMode amode, float cfg) {
    model::Options o;
    o.pack.audio_mode = amode;
    o.cfg_scale = cfg;
    if (lora_name) {
      lora::File f;
      f.path = lora_name;
      f.strength = strength;
      o.loras.push_back(std::move(f));
    }
    return o;
  };
  const std::string w_fl2v = model::video_only_lora_audio_warning(
      make_opts("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 1.0f, engine::AudioMode::generate,
                1.0f),
      true);
  require(!w_fl2v.empty() && w_fl2v.find("fl2v") != std::string::npos,
          "video-only fl2v LoRA + fl2va audio at cfg=1.0 must warn");
  require(model::video_only_lora_audio_warning(
              make_opts("pika_h3_flex_fl2va_v1_bf16.safetensors", 1.0f, engine::AudioMode::generate, 1.0f), true)
              .empty(),
          "fl2va audio-trained LoRA must not warn");
  require(model::video_only_lora_audio_warning(
              make_opts("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 1.0f,
                        engine::AudioMode::generate, 3.0f),
              true)
              .empty(),
          "cfg > 1.0 must not trigger cfg=1.0 video-only warning");
  require(model::video_only_lora_audio_warning(
              make_opts("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 1.0f, engine::AudioMode::none,
                        1.0f),
              true)
              .empty(),
          "audio=none must not warn");
  require(model::video_only_lora_audio_warning(
              make_opts("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 1.0f,
                        engine::AudioMode::generate, 1.0f),
              false)
              .empty(),
          "image-only checkpoint (has_audio=false) must not warn");
  require(model::video_only_lora_audio_warning(
              make_opts("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 0.0f,
                        engine::AudioMode::generate, 1.0f),
              true)
              .empty(),
          "zero-strength LoRA must not warn");
  require(model::video_only_lora_audio_warning(
              make_opts("multi2v_audio.safetensors", 1.0f, engine::AudioMode::generate, 1.0f), true)
              .empty(),
          "non-word-boundary substring like multi2v must not false-positive");
}

void test_issue_549_image_model_ref_two_stage_geometry() {
  std::vector<std::uint8_t> dummy_ref(std::size_t(1056) * 1920 * 3, 128u);
  tela_inputs in1{};
  in1.width = 544;
  in1.height = 960;
  in1.frames = 1;
  in1.sheet = dummy_ref.data();
  in1.sheet_width = 1056;
  in1.sheet_height = 1920;

  auto check_case = [&](std::string_view spec_str, int w2, int h2) {
    model::Options opts{};
    opts.latent_upscaler = model::parse_latent_upscaler_spec("latent-upscaler", spec_str);
    opts.pack.is_image_model = true;
    opts.pack.audio_mode = engine::AudioMode::none;
    opts.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    const model::StepHead head{};
    const models::h3::TwoStagePlan plan = models::h3::plan_two_stage_schedule(opts, head);

    const engine::Geometry g1 = engine::geometry(in1, opts.pack);
    require(g1.sheets.size() == 1, "stage1 must have 1 sheet");
    require(g1.sheets[0].width == 1056 && g1.sheets[0].height == 1920,
            "stage1 image-model sheet sizing must keep 1056x1920");

    const engine::PackSettings pack2 =
        models::h3::stage2_pack_settings(opts, plan, g1, opts.pack, false);
    require(!pack2.sheet_megapixels.has_value(),
            "stage2_pack_settings must not overwrite sheet_megapixels for image models");

    tela_inputs in2 = in1;
    in2.width = w2;
    in2.height = h2;
    const engine::Geometry g2 = engine::geometry(in2, pack2);
    require(g2.sheets.size() == 1, "stage2 must have 1 sheet");
    require(g2.sheets[0].width == g1.sheets[0].width && g2.sheets[0].height == g1.sheets[0].height &&
                g2.sheets[0].vision_width == g1.sheets[0].vision_width &&
                g2.sheets[0].vision_height == g1.sheets[0].vision_height,
            "stage2 image-model sheet geometry must match stage1 bit-for-bit (" + std::string(spec_str) + ")");

    engine::Encoded enc{};
    enc.prompt.tags = {1, 1};
    enc.prompt.states.assign(std::size_t(2) * model::text_dim, __float2bfloat16_rn(0.f));
    const int sh = g1.sheets[0].height / model::latent_pixels;
    const int sw = g1.sheets[0].width / model::latent_pixels;
    enc.sheets.push_back({std::vector<float>(std::size_t(model::latent_channels) * sh * sw, 0.f), sh, sw, {}});
    const int ch = g2.height / model::latent_pixels;
    const int cw = g2.width / model::latent_pixels;
    enc.canvas.t = g2.video_t;
    enc.canvas.h = ch;
    enc.canvas.w = cw;
    enc.canvas.latent.assign(std::size_t(model::latent_channels) * g2.video_t * ch * cw, 0.f);
    in2.seed = 42;
    const model::Request req2 = engine::pack(enc, in2, pack2);
    require(req2.video_h == ch && req2.video_w == cw, "stage2 pack succeeded through check_pieces()");
  };

  check_case("none:denoise=0.3", 544, 960);
  check_case("up.safetensors:4+2:size=1056x1920", 1056, 1920);
}

}

int main() {
  test_option_grammar_and_colon_splitter();
  test_validation_guards_and_http_policy();
  test_probe_slab_schedule_and_audio_math();
  test_stage2_geometry_sheet_mp_and_audio_resolve();
  test_stage2_canvas_lock_binary_and_soft_mask();
  test_vram_planner_and_c_api_null_guards();
  test_refvsr_probe_autodetect_and_schedule();
  test_refvsr_framing_and_ref_sizing();
  test_partial_audio_lock_matrix();
  test_unified_refine_modifiers_same_size_and_sampler();
  test_weighted_multistage_progress_bands_and_scope_guard();
  test_stage2_spark_warmup_cartesian_matrix();
  test_video_only_lora_audio_warning();
  test_issue_549_image_model_ref_two_stage_geometry();
  return 0;
}
