#include "common/test_support.h"
#include "common/controlnet_synth.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/layout.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "plan/plan.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

using check::TempDir;

std::string touch(const fs::path& p) {
  std::ofstream(p) << "x";
  return p.string();
}

std::string write_st(const fs::path& path, std::initializer_list<std::string_view> keys) {
  std::vector<float> vals(16, 1.f);
  const TensorView tv{Dtype::f32, {4, 4}, reinterpret_cast<const std::byte*>(vals.data()), vals.size() * sizeof(float)};
  std::vector<std::pair<std::string, TensorView>> tensors;
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
  return path.string();
}

void expect(const char* name, const std::string& err, const char* needle) {
  if (!*needle) require(err.empty(), std::string(name) + " must pass, got: " + err);
  else require(err.find(needle) != std::string::npos, std::string(name) + " must name '" + needle + "', got: " + err);
}

void test_validate_matrix(const engine::Family& fam, const TempDir& tmp) {
  const std::string ckpt = "checkpoint=" + touch(tmp.dir / "h3.safetensors");
  const std::string models = "models=" + tmp.dir.string();
  const std::string canvas = "canvas=" + touch(tmp.dir / "canvas.png");
  const std::string mask = "mask=" + touch(tmp.dir / "mask.png");
  const std::string ff = "first-frame=" + touch(tmp.dir / "first.png");
  const std::string lf = "last-frame=" + touch(tmp.dir / "last.png");
  const std::string ref_mask = "ref-mask=" + touch(tmp.dir / "rm.png");
  const std::string refmod = "refmod=" + touch(tmp.dir / "style.safetensors");
  const std::string bad_dwd = "dwd-adapter=" + write_st(tmp.dir / "plain.safetensors", {"blocks.0.attn.out_proj.lora_A.weight"});
  const std::string noblk_dwd =
      "dwd-adapter=" + write_st(tmp.dir / "noblk.safetensors", {"dwd_norm_out.linear.weight", "dwd_pixel_refiner.register_tokens"});
  const std::string good_dwd =
      "dwd-adapter=" + write_st(tmp.dir / "good.safetensors", {"dwd_norm_out.linear.weight", "dwd_pixel_refiner.register_tokens",
                                                               "dwd_pixel_refiner.blocks.0.norm1.weight"});
  const std::string miss_png = (tmp.dir / "missing.png").string();
  const std::string miss_st = (tmp.dir / "missing.safetensors").string();
  const std::string cn = "controlnet=" +
                         test_controlnet::write_net(
                             tmp.dir, "union.safetensors",
                             test_controlnet::FakeNet{.blocks = 1,
                                                      .metadata = {{"minimax_h3_fun_controlnet", "adaln_basis"},
                                                                   {"control_blocks_places", "[0]"}}})
                             .string();
  const std::string cn_media = "control=" + touch(tmp.dir / "depth.mp4");
  const std::string bad_cn = "controlnet=" + write_st(tmp.dir / "not_cn.safetensors", {"blocks.0.attn.out_proj.weight"});
  const std::string lu_path = write_st(tmp.dir / "lu.safetensors", {"conv_in.weight", "conv_out.weight"});
  const std::string lu_up = "latent-upscaler=" + lu_path + ":x2";
  const std::string lu_split = "latent-upscaler=" + lu_path + ":2+1";
  const std::string lu_refine = "latent-upscaler=" + lu_path + ":x2:denoise=0.5";
  const std::string lat_canvas = "canvas=" + touch(tmp.dir / "latent_canvas.safetensors");

  struct Case {
    const char* name;
    std::vector<std::string> extra;
    const char* needle;
  };
  const Case cases[] = {
      {"missing ref-mask", {"ref-mask=" + miss_png}, "ref_mask"},
      {"missing canvas", {"canvas=" + miss_png}, "canvas"},
      {"missing mask", {canvas, "mask=" + miss_png}, "mask"},
      {"missing first-frame", {"first-frame=" + miss_png}, "first_frame"},
      {"missing last-frame", {"last-frame=" + miss_png}, "last_frame"},
      {"missing refmod", {"refmod=" + miss_st}, "RefMod"},
      {"mask without canvas", {mask}, "--canvas"},
      {"facefix without canvas", {"facefix=on"}, "--canvas"},
      {"denoise<1 without canvas", {"denoise=0.5"}, "--canvas"},
      {"denoise<1 without canvas hint", {"denoise=0.5"}, "latent-upscaler"},
      {"canvas+facefix without mask", {canvas, "facefix=on"}, "--mask"},
      {"facefix + first-frame", {canvas, mask, "facefix=on", ff}, "--facefix"},
      {"facefix + last-frame", {canvas, mask, "facefix=on", lf}, "--facefix"},
      {"facefix + pins", {canvas, mask, "facefix=on", "pins=0"}, "--facefix"},
      {"dwd missing tensors", {bad_dwd}, "dwd"},
      {"dwd 0 blocks", {noblk_dwd}, "dwd"},
      {"missing controlnet", {"controlnet=" + miss_st, cn_media}, "ControlNet"},
      {"controlnet not a ControlNet", {bad_cn, cn_media}, "missing control_proj_in.weight"},
      {"controlnet without control", {cn}, "--control"},
      {"control without controlnet", {cn_media}, "--controlnet"},
      {"missing control", {cn, "control=" + miss_png}, "control"},
      {"controlnet start after end", {cn + ":1.0:0.8:0.2", cn_media}, "start <= end"},
      {"controlnet + step-cache", {cn, cn_media, "step-cache=tea"}, "--step-cache"},
      {"controlnet + window-frames", {cn, cn_media, "window-frames=49"}, "--window-frames"},
      {"controlnet + ref-cache", {cn, cn_media, "ref-cache=on"}, "--ref-cache"},
      {"controlnet + reuse", {cn, cn_media, "reuse-blocks=10"}, "--reuse"},
      {"controlnet + canvas", {cn, cn_media, canvas}, "--canvas"},
      {"latent-upscaler upscale_only + canvas+mask", {lu_up, canvas, mask}, "latent-upscaler"},
      {"latent-upscaler upscale_only + facefix", {lu_up, canvas, mask, "facefix=on"}, "latent-upscaler"},
      {"latent-upscaler split + canvas", {lu_split, canvas}, "latent-upscaler"},
      {"latent-upscaler split + latent canvas + mask", {lu_split, lat_canvas, mask}, "latent-upscaler"},
      {"latent-upscaler refine + facefix", {lu_refine, canvas, mask, "facefix=on"}, "latent-upscaler"},
      {"latent-upscaler split + controlnet", {lu_split, cn, cn_media}, "controlnet"},
      {"latent-upscaler refine + controlnet", {lu_refine, cn, cn_media}, "controlnet"},
      {"stop-after-step + dwd-adapter", {"stop-after-step=2", good_dwd}, "dwd-adapter"},
      {"stop-after-step + remake", {"stop-after-step=2", "remake=on"}, "remake"},
      {"stop-after-step + dub", {"stop-after-step=2", "dub=" + touch(tmp.dir / "dub_stop.mp4")}, "dub"},
      {"valid controlnet", {cn + ":1.5:0:0.75", cn_media}, ""},
      {"valid full inpaint+dwd", {canvas, mask, "denoise=0.6", ref_mask, refmod, good_dwd}, ""},
      {"valid facefix", {canvas, mask, "facefix=on", "denoise=0.5"}, ""},
  };
  for (const Case& c : cases) {
    std::vector<std::string_view> args{ckpt, models};
    for (const std::string& s : c.extra) args.push_back(s);
    expect(c.name, check::error_of([&] { fam.validate(engine::parse(args)); }), c.needle);
  }
}

void test_windowed_attention_and_vram_invariants() {
  const std::vector<layout::Segment> segs = {
      {0, 16, layout::Kind::text, 0, 0, 0, false},
      {16, 48, layout::Kind::ref_img, 1, 8, 4, false},
      {48, 176, layout::Kind::video, 2, 8, 8, false},
  };
  const layout::Layout lay = layout::regroup(segs, std::vector<double>(std::size_t(176) * 3, 0.0), std::vector<std::uint8_t>(16, 1));
  const plan::ModelDims dims{model::block_count, model::heads, model::head_dim, model::hidden};

  plan::Settings base_dense, leaky, ref_spark;
  leaky.ref_cache = plan::RefCache::on;
  ref_spark.variant = plan::Variant::spark;
  require(plan::state_bytes(leaky, lay.plan, dims) > plan::state_bytes(base_dense, lay.plan, dims),
          "unsanitized RefCache::on leaks ReuseCache bytes");
  const std::size_t spark_bytes = plan::state_bytes(ref_spark, lay.plan, dims);

  for (plan::StepCache sc : {plan::StepCache::off, plan::StepCache::reuse, plan::StepCache::tea, plan::StepCache::taylor,
                             plan::StepCache::liteca}) {
    for (plan::RefCache rc : {plan::RefCache::off, plan::RefCache::on, plan::RefCache::auto_, plan::RefCache::steps}) {
      plan::Settings s;
      s.variant = plan::Variant::spark;
      s.step_cache = sc;
      s.reuse_blocks = 30;
      s.reuse_adaptive = true;
      s.ref_cache = rc;
      s.ref_cache_mask = 0x15ULL;
      const plan::Settings clean = model::windowed_attention(s);
      require(clean.variant == plan::Variant::spark && clean.reuse_blocks == 0 && !clean.reuse_adaptive &&
                  clean.ref_cache == plan::RefCache::off && clean.ref_cache_mask == 0 &&
                  clean.step_cache == plan::StepCache::off,
              "windowed_attention strips reuse, ref_cache, and all step_cache variants while keeping spark");
      require(plan::state_bytes(clean, lay.plan, dims) == spark_bytes,
              "sanitized windowed_attention allocates 0 extra ReuseCache bytes");
    }
  }
}

void test_geometry_and_cli_guards(const TempDir& tmp) {
  const std::uint8_t dummy[16]{};

  tela_inputs gv{};
  gv.guide = dummy, gv.guide_frames = 22, gv.guide_width = 128, gv.guide_height = 128, gv.guide_fps = 24.f, gv.frames = 1;
  expect("guide + frames=1", check::error_of([&] { (void)engine::geometry(gv, {}); }), "--frames >= 5");

  const std::string guide_mp4 = touch(tmp.dir / "guide.mp4");
  const fs::path dir = os::executable_dir();
  const fs::path bin = fs::exists(dir / "tela.exe") ? (dir / "tela.exe") : (dir / "tela");
  require(fs::exists(bin), "missing tela binary at " + bin.string());
  const std::string out_png = (tmp.dir / "out.png").string();
  const auto [c1, o1] = check::run_cli_subprocess(bin, {"render", "--ref", guide_mp4, "--frames", "1", "--prompt", "hi", "-o", out_png});
  require(c1 == 1 && o1.find("--frames >= 5") != std::string::npos, "CLI rejects --ref <video> --frames 1: " + o1);
  const auto [c2, o2] = check::run_cli_subprocess(bin, {"render", "--ref", guide_mp4, "--prompt", "hi", "-o", out_png});
  require(c2 == 1 && o2.find("--frames >= 5") != std::string::npos, "CLI rejects --ref <video> -o out.png: " + o2);
  const std::string out_mp4 = (tmp.dir / "cfg_guard.mp4").string();
  const auto [c3, o3] = check::run_cli_subprocess(bin, {"render", "--cfg", "4.5", "--one-shot=off", "--prompt", "hi", "-o", out_mp4});
  require(c3 == 1 && o3.find("--prompt-neg") != std::string::npos,
          "CLI --one-shot=off rejects --cfg > 1 without --prompt-neg upfront: " + o3);
  const auto [c4, o4] =
      check::run_cli_subprocess(bin, {"render", "--cfg", "4.5", "--prompt-neg", "   ", "--prompt", "hi", "-o", out_mp4});
  require(c4 == 1 && o4.find("--prompt-neg") != std::string::npos,
          "CLI rejects --cfg > 1 with whitespace-only --prompt-neg upfront: " + o4);

  engine::PackSettings ff_s;
  ff_s.is_facefix = true;
  tela_inputs ff_in{};
  ff_in.frames = 22, ff_in.width = 512, ff_in.height = 512;
  const engine::KeyframeInputs kf_f{.first = {dummy, 512, 512, 0.0}};
  const engine::KeyframeInputs kf_l{.last = {dummy, 512, 512, 0.0}};
  expect("facefix + first", check::error_of([&] { (void)engine::geometry(ff_in, ff_s, &kf_f); }), "--facefix");
  expect("facefix + last", check::error_of([&] { (void)engine::geometry(ff_in, ff_s, &kf_l); }), "--facefix");
  ff_s.pins = {0};
  ff_in.sheet = dummy, ff_in.sheet_width = 512, ff_in.sheet_height = 512;
  expect("facefix + pins", check::error_of([&] { (void)engine::geometry(ff_in, ff_s); }), "--facefix");

  model::Options non_pdd_img;
  (void)model::apply_head_defaults(non_pdd_img, model::StepHead{}, false);
  require(non_pdd_img.pack.is_image_model && non_pdd_img.pack.audio_mode == engine::AudioMode::none,
          "non-PDD !has_audio checkpoint marked image-only");
  tela_inputs img_in{};
  img_in.frames = 22;
  expect("image-only frames>1", check::error_of([&] { (void)engine::geometry(img_in, non_pdd_img.pack); }), "--frames 1");
  img_in.frames = 0;
  require(engine::geometry(img_in, non_pdd_img.pack).frames == 1, "image-only frames=0 defaults to 1");

  model::Options pdd_omni;
  model::StepHead omni32{};
  omni32.kind = model::HeadKind::pdd;
  omni32.pdd_steps = 32;
  omni32.pdd_audio_steps = 32;
  (void)model::apply_head_defaults(pdd_omni, omni32, true);
  require(!pdd_omni.pack.is_image_model && engine::geometry(img_in, pdd_omni.pack).frames == 73,
          "PDD audio+video checkpoint stays video-capable");
}

void test_render_compat_matrix() {
  const engine::WindowPlan single = engine::plan_windows(22, 122, 0, 0, 0);
  const engine::WindowPlan win = engine::plan_windows(57, 320, 0, 73, 17);
  require(!single.is_windowed() && win.is_windowed(), "window plan fixtures");

  engine::Geometry g_t2v{};
  g_t2v.frames = 73, g_t2v.video_t = 22, g_t2v.audio_t = 122;
  engine::Geometry g_guide = g_t2v;
  g_guide.guides.push_back({73, 384, 640, 384, 640, {}});
  engine::Geometry g_guide_aud = g_guide;
  g_guide_aud.guides[0].audio.cut = 97333;
  g_guide_aud.guides[0].audio.samples = 97333;
  g_guide_aud.guides[0].audio.reference_t = 121;
  engine::Geometry g_guide_short_aud = g_guide;
  g_guide_short_aud.guides[0].audio.cut = 32000;
  g_guide_short_aud.guides[0].audio.samples = 32000;
  g_guide_short_aud.guides[0].audio.reference_t = 40;
  engine::Geometry g_still{};
  g_still.frames = 1, g_still.video_t = 1, g_still.audio_t = 0;
  engine::Geometry g_kf = g_t2v;
  g_kf.has_first_frame = true;
  engine::Geometry g_mv = g_guide;
  g_mv.guides.push_back({73, 384, 640, 384, 640, {}});
  engine::Geometry g_remake = g_guide;
  g_remake.is_remake = true;
  engine::Geometry g_ma3 = g_t2v;
  g_ma3.standalone_audios = {{48000, 48000, 40, 0}, {48000, 48000, 40, 0}, {48000, 48000, 40, 0}};
  engine::Geometry g_prompt_only = g_guide;
  g_prompt_only.guides[0].is_prompt_only = true;
  engine::Geometry g_i2v = g_t2v;
  g_i2v.sheets.push_back({512, 512, 512, 512, 0, false});
  engine::Geometry g_ref2va = g_guide_aud;
  g_ref2va.sheets.push_back({512, 512, 512, 512, 0, false});

  using AM = engine::AudioMode;
  using AW = engine::AudioWindow;
  using RT = engine::RefTokensMode;
  using S = model::Sampler;
  using WBM = engine::WindowBlendMode;
  struct Case {
    const char* name;
    const engine::Geometry* g;
    const engine::WindowPlan* wp;
    engine::RenderCompat c;
    const char* needle;
  };
  const Case cases[] = {
      {"windowed + dwd", &g_t2v, &win, {.has_dwd_adapter = true, .audio_mode = AM::generate}, "--dwd-adapter"},
      {"windowed + cfg>1", &g_t2v, &win, {.cfg_scale = 2.f, .prompt_neg = "blurry", .audio_mode = AM::generate}, "MultiDiffusion"},
      {"T2V cfg>1 missing prompt-neg", &g_t2v, &single, {.cfg_scale = 4.5f, .audio_mode = AM::generate}, "--prompt-neg"},
      {"T2V cfg>1 whitespace prompt-neg", &g_t2v, &single, {.cfg_scale = 4.5f, .prompt_neg = "  \t\r\n ", .audio_mode = AM::generate}, "--prompt-neg"},
      {"T2V cfg>1 valid prompt-neg ok", &g_t2v, &single, {.cfg_scale = 4.5f, .prompt_neg = "blurry", .audio_mode = AM::generate}, ""},
      {"I2V cfg>1 missing prompt-neg", &g_i2v, &single, {.cfg_scale = 4.5f, .audio_mode = AM::generate}, "--prompt-neg"},
      {"I2V cfg>1 whitespace prompt-neg", &g_i2v, &single, {.cfg_scale = 4.5f, .prompt_neg = "\n\t  ", .audio_mode = AM::generate}, "--prompt-neg"},
      {"I2V cfg>1 valid prompt-neg ok", &g_i2v, &single, {.cfg_scale = 4.5f, .prompt_neg = "deformed", .audio_mode = AM::generate}, ""},
      {"Ref2VA cfg>1 missing prompt-neg", &g_ref2va, &single, {.cfg_scale = 4.5f, .audio_mode = AM::forced}, "--prompt-neg"},
      {"Ref2VA cfg>1 whitespace prompt-neg", &g_ref2va, &single, {.cfg_scale = 4.5f, .prompt_neg = "   ", .audio_mode = AM::forced}, "--prompt-neg"},
      {"Ref2VA cfg>1 valid prompt-neg ok", &g_ref2va, &single, {.cfg_scale = 4.5f, .prompt_neg = "artifacts", .audio_mode = AM::forced}, ""},
      {"cfg==1.0 empty prompt-neg ok", &g_t2v, &single, {.cfg_scale = 1.0f, .audio_mode = AM::generate}, ""},
      {"cfg<1.0 empty prompt-neg ok", &g_t2v, &single, {.cfg_scale = 0.5f, .audio_mode = AM::generate}, ""},
      {"cfg==0.0 empty prompt-neg ok", &g_t2v, &single, {.cfg_scale = 0.0f, .audio_mode = AM::generate}, ""},
      {"SLG standalone cfg==1.0 empty prompt-neg ok", &g_t2v, &single, {.cfg_scale = 1.0f, .audio_mode = AM::generate, .has_guidance = true}, ""},
      {"SLG + cfg>1 empty prompt-neg rejected", &g_t2v, &single, {.cfg_scale = 3.0f, .audio_mode = AM::generate, .has_guidance = true}, "--prompt-neg"},
      {"SLG + cfg>1 whitespace prompt-neg rejected", &g_t2v, &single, {.cfg_scale = 3.0f, .prompt_neg = " \t ", .audio_mode = AM::generate, .has_guidance = true}, "--prompt-neg"},
      {"SLG + cfg>1 valid prompt-neg ok", &g_t2v, &single, {.cfg_scale = 3.0f, .prompt_neg = "blurry", .audio_mode = AM::generate, .has_guidance = true}, ""},
      {"windowed + stop-after-step", &g_t2v, &win, {.audio_mode = AM::generate, .stop_after_step = 6}, "pass --window-frames 0"},
      {"stop-after-step single-pass ok", &g_t2v, &single, {.audio_mode = AM::generate, .stop_after_step = 6}, ""},
      {"windowed + kf-until + kf", &g_kf, &win, {.keyframe_until = 0.8f, .audio_mode = AM::generate}, "--keyframe-until"},
      {"windowed + kf-until no kf", &g_t2v, &win, {.keyframe_until = 0.8f, .audio_mode = AM::generate}, ""},
      {"windowed + guide + codec", &g_guide_aud, &win, {.ref_tokens_mode = RT::codec, .audio_mode = AM::forced}, "--ref-tokens"},
      {"windowed + guide + pcrg", &g_guide_aud, &win, {.ref_tokens_mode = RT::pcrg, .audio_mode = AM::forced}, "--ref-tokens"},
      {"windowed + guide + ref-mask", &g_guide_aud, &win, {.has_ref_mask = true, .audio_mode = AM::forced}, "--ref-mask"},
      {"windowed + T2V + codec ok", &g_t2v, &win, {.ref_tokens_mode = RT::codec, .audio_mode = AM::generate}, ""},
      {"forced silent 0-guide", &g_t2v, &single, {.audio_mode = AM::forced}, "forced audio"},
      {"forced silent 1-guide", &g_guide, &single, {.audio_mode = AM::forced}, "forced audio"},
      {"forced silent 2-guide", &g_mv, &single, {.audio_mode = AM::forced}, "standalone audio"},
      {"forced 1-guide audio ok", &g_guide_aud, &single, {.audio_mode = AM::forced}, ""},
      {"forced remake silent ok", &g_remake, &single, {.audio_mode = AM::forced}, ""},
      {"multi-video + window ok", &g_mv, &win, {.audio_mode = AM::generate}, ""},
      {"multi-video + pcrg", &g_mv, &single, {.ref_tokens_mode = RT::pcrg, .audio_mode = AM::generate}, "pcrg"},
      {"prompt-only guide + pcrg", &g_prompt_only, &single, {.ref_tokens_mode = RT::pcrg, .audio_mode = AM::generate}, "pcrg"},
      {"windowed + prompt-only guide + codec ok", &g_prompt_only, &win, {.ref_tokens_mode = RT::codec, .audio_mode = AM::generate}, ""},
      {"windowed + prompt-only guide + auto er_sde ok", &g_prompt_only, &win, {.audio_mode = AM::generate, .sampler = S::er_sde, .window_blend = {WBM::auto_}, .steps = 10}, ""},
      {"multi-video + ref-mask", &g_mv, &single, {.has_ref_mask = true, .audio_mode = AM::generate}, "--ref-mask"},
      {"windowed avg + er_sde", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::er_sde, .window_blend = {WBM::average}, .steps = 10}, "blended windowing"},
      {"windowed avg + dpmpp_2m", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::dpmpp_2m, .window_blend = {WBM::average}, .steps = 10}, "blended windowing"},
      {"windowed avg + dpmpp_2m_sde", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::dpmpp_2m_sde, .window_blend = {WBM::average}, .steps = 10}, "blended windowing"},
      {"windowed avg + dpmpp_3m_sde", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::dpmpp_3m_sde, .window_blend = {WBM::average}, .steps = 10}, "blended windowing"},
      {"windowed avg + res_multistep", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::res_multistep, .window_blend = {WBM::average}, .steps = 10}, "blended windowing"},
      {"windowed warmup + er_sde", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::er_sde, .window_blend = {WBM::warmup, 4, 0}, .steps = 10}, "blended windowing"},
      {"windowed pin + er_sde ok", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::er_sde, .window_blend = {WBM::pin}, .steps = 10}, ""},
      {"windowed avg + euler_ancestral ok", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::euler_ancestral, .window_blend = {WBM::average}, .steps = 10}, ""},
      {"windowed avg + res_2s ok", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::res_2s, .window_blend = {WBM::average}, .steps = 10}, ""},
      {"windowed warmup + res_2s ok", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::res_2s, .window_blend = {WBM::warmup, 4, 0}, .steps = 10}, ""},
      {"windowed pin + res_2s ok", &g_t2v, &win, {.audio_mode = AM::generate, .sampler = S::res_2s, .window_blend = {WBM::pin}, .steps = 10}, ""},
      {"multi-audio N=3 forced rejected", &g_ma3, &single, {.audio_mode = AM::forced}, "3 audio refs"},
      {"multi-audio N=3 windowed generate ok", &g_ma3, &win, {.audio_mode = AM::generate}, ""},
      {"audio-window + generate rejected", &g_guide_aud, &single, {.audio_mode = AM::generate, .audio_window = AW{300, 800}}, "forced audio"},
      {"audio-window + none rejected", &g_guide_aud, &single, {.audio_mode = AM::none, .audio_window = AW{300, 800}}, "forced audio"},
      {"audio-window + frames 1 rejected", &g_still, &single, {.audio_mode = AM::forced, .audio_window = AW{300, 800}}, "--frames >= 5"},
      {"audio-window + silent guide rejected", &g_guide, &single, {.audio_mode = AM::forced, .audio_window = AW{300, 800}}, "forced audio"},
      {"audio-window + silent remake rejected", &g_remake, &single, {.audio_mode = AM::forced, .audio_window = AW{300, 800}}, "--remake"},
      {"audio-window start past output duration rejected", &g_guide_aud, &single, {.audio_mode = AM::forced, .audio_window = AW{3042, 3500}}, "output duration"},
      {"audio-window start past input duration rejected", &g_guide_short_aud, &single, {.audio_mode = AM::forced, .audio_window = AW{1500, 2000}}, "input audio duration"},
      {"audio-window forced 1-guide ok", &g_guide_aud, &single, {.audio_mode = AM::forced, .audio_window = AW{300, 800}}, ""},
      {"audio-window end past duration ok (clamped)", &g_guide_aud, &single, {.audio_mode = AM::forced, .audio_window = AW{1000, 5000}}, ""},
      {"audio-window windowed forced ok", &g_guide_aud, &win, {.audio_mode = AM::forced, .audio_window = AW{300, 800}}, ""},
  };
  for (const Case& tc : cases)
    expect(tc.name, check::error_of([&] { engine::check_render_compat(*tc.g, *tc.wp, tc.c); }), tc.needle);

  bool caught_val = false;
  try {
    engine::check_render_compat(g_ref2va, single, {.cfg_scale = 4.5f, .prompt_neg = "   ", .audio_mode = AM::forced});
  } catch (const engine::ValidationError& err) {
    caught_val = (err.param == "prompt-neg");
  }
  require(caught_val, "blank --prompt-neg with --cfg > 1 throws ValidationError(param='prompt-neg')");
}

void test_canvas_audio_matrix() {
  const std::vector<float> full_pcm(std::size_t(48000) * 2, 0.25f);
  const std::vector<float> tiny_pcm(std::size_t(100) * 2, 0.25f);
  const std::vector<float> explicit_pcm(std::size_t(48000) * 2, 0.5f);
  const std::uint8_t dummy_rgb[16]{};

  using AM = engine::AudioMode;
  struct Case {
    const char* name;
    AM init_mode;
    bool explicit_mode, has_audio, has_guide;
    int canvas_frames;
    const std::vector<float>* pcm;
    int samples;
    AM want_mode;
    bool want_attached;
  };
  const Case cases[] = {
      {"video canvas default", AM::forced, false, false, false, 73, &full_pcm, 48000, AM::forced, true},
      {"video canvas explicit forced", AM::forced, true, false, false, 73, &full_pcm, 48000, AM::forced, true},
      {"video canvas explicit generate", AM::generate, true, false, false, 73, &full_pcm, 48000, AM::generate, false},
      {"video canvas none", AM::none, true, false, false, 73, &full_pcm, 48000, AM::none, false},
      {"video canvas + explicit audio", AM::forced, false, true, false, 73, &full_pcm, 48000, AM::forced, false},
      {"video canvas + guide", AM::forced, false, false, true, 73, &full_pcm, 48000, AM::generate, false},
      {"image canvas", AM::forced, false, false, false, 1, &full_pcm, 48000, AM::generate, false},
      {"silent video canvas default", AM::forced, false, false, false, 73, nullptr, 0, AM::generate, false},
      {"<25ms canvas audio default", AM::forced, false, false, false, 73, &tiny_pcm, 100, AM::generate, false},
      {"silent video canvas explicit forced", AM::forced, true, false, false, 73, nullptr, 0, AM::forced, false},
  };
  for (const Case& tc : cases) {
    tela_inputs eff{};
    if (tc.has_audio) eff.audio = explicit_pcm.data(), eff.audio_samples = 48000, eff.audio_rate = 48000, eff.audio_channels = 2;
    if (tc.has_guide) eff.guide = dummy_rgb, eff.guide_frames = 22, eff.guide_width = 64, eff.guide_height = 64, eff.guide_fps = 24.f;
    engine::PackSettings pack;
    pack.audio_mode = tc.init_mode;
    engine::inpaint::CanvasMedia cm;
    if (tc.pcm) cm.audio = *tc.pcm;
    cm.audio_samples = tc.samples, cm.audio_rate = tc.samples > 0 ? 48000 : 0;
    std::vector<float> buf;
    engine::resolve_render_audio(eff, pack, tc.explicit_mode, buf, cm, tc.canvas_frames);
    require(pack.audio_mode == tc.want_mode, std::string(tc.name) + ": audio_mode mismatch");
    require((!buf.empty() && eff.audio == buf.data() && eff.audio_channels == 2) == tc.want_attached,
            std::string(tc.name) + ": canvas audio attachment mismatch");
  }
  const tela_audio_ref ma3[3] = {
      {explicit_pcm.data(), 48000, 48000, 2}, {explicit_pcm.data(), 48000, 48000, 2}, {explicit_pcm.data(), 48000, 48000, 2}};
  tela_inputs ma_eff{};
  ma_eff.audio_refs = ma3, ma_eff.audio_ref_count = 3;
  engine::PackSettings ma_pack;
  ma_pack.audio_mode = AM::forced;
  engine::inpaint::CanvasMedia ma_cm;
  ma_cm.audio = full_pcm, ma_cm.audio_samples = 48000, ma_cm.audio_rate = 48000;
  std::vector<float> ma_buf;
  engine::resolve_render_audio(ma_eff, ma_pack, false, ma_buf, ma_cm, 73);
  require(ma_pack.audio_mode == AM::generate && ma_buf.empty() && ma_eff.audio == nullptr,
          "N=3 audio_refs auto-switches to generate and does not attach canvas audio");

  for (bool explicit_mode : {false, true}) {
    tela_inputs cv{};
    engine::PackSettings cp;
    cp.audio_mode = AM::forced;
    cp.prompt_refs.sheets = {0};
    engine::inpaint::CanvasMedia cm;
    cm.audio = full_pcm, cm.audio_samples = 48000, cm.audio_rate = 48000;
    std::vector<float> buf;
    engine::resolve_render_audio(cv, cp, explicit_mode, buf, cm, 73);
    require(cp.audio_mode == AM::forced && !buf.empty() && cv.audio == buf.data(),
            ":prompt sheet with zero guides keeps the canvas audio");
  }
}

void test_resident_codec_vram_guard() {
  constexpr std::size_t GiB = std::size_t(1) << 30;
  const std::size_t wddm_16gb_budget =
      vram::usable_with_floor(14 * GiB, vram::startup_floor_bytes(true, 14 * GiB, 16 * GiB), 0);
  require(wddm_16gb_budget < 14 * GiB, "WDDM NVML cap constrains GPU VRAM independently of host RAM");

  const os::HostBudget host_64g_linux{64 * GiB, 54 * GiB, 48 * GiB, true};
  const os::HostBudget host_64g_wddm{64 * GiB, 54 * GiB, 16 * GiB, true};
  const os::HostBudget host_24g_cap{24 * GiB, 20 * GiB, 18 * GiB, true};
  const std::size_t text_32b_i8 = (std::size_t(253) << 30) / 10;
  const std::size_t dit_tail_6g = 6 * GiB;
  require(os::plan_host_tier(text_32b_i8 + dit_tail_6g, text_32b_i8, host_64g_linux) == os::HostTier::host_pinned,
          "16 GiB GPU on 64 GiB Linux host allows pinned 32B INT8 codec residency");
  require(os::plan_host_tier(text_32b_i8 + dit_tail_6g, text_32b_i8, host_64g_wddm) == os::HostTier::host_pageable,
          "16 GiB GPU on 64 GiB WDDM host allows pageable 32B INT8 codec residency");
  require(os::plan_host_tier(text_32b_i8, text_32b_i8, host_24g_cap) == os::HostTier::disk,
          "24 GiB host RAM cap degrades 32B INT8 to disk");

  const os::HostMemInfo host32{32 * GiB, 24 * GiB, 24 * GiB, 0};
  const std::size_t huge_4k_clip = os::checked_rgb_bytes(3898, 2160, 3840);
  for (const char* label : {"relayvsr materialized clip", "seedvr2 materialized clip", "h3 decoded video frames"}) {
    const std::string err = check::error_of([&] { gpu::verify_host_fit(huge_4k_clip, label, host32); });
    require(err.find(label) != std::string::npos && err.find("headroom") != std::string::npos &&
                err.find("raise --ram-budget") == std::string::npos,
            std::string("physical host RAM shortfall fails fast without misleading --ram-budget advice for ") + label +
                ": " + err);
  }
  {
    const os::ScopedRamBudget cap_guard(std::size_t(1) << 20, true);
    const std::string cap_err = check::error_of([&] { gpu::require_host_memory(std::size_t(64) << 20, "budgeted clip"); });
    require(cap_err.find("budgeted clip") != std::string::npos && cap_err.find("--ram-budget") != std::string::npos,
            "ownership shortfall under --ram-budget advises raising --ram-budget: " + cap_err);
  }
}

void test_ffmpeg_cli_preflight(const TempDir& tmp) {
  const fs::path dir = os::executable_dir();
  const fs::path bin = fs::exists(dir / "tela.exe") ? (dir / "tela.exe") : (dir / "tela");
  require(fs::exists(bin), "missing tela binary at " + bin.string());
  const fs::path empty_models = tmp.dir / "empty_models";
  fs::create_directories(empty_models);
  const fs::path shots_json = tmp.dir / "shots.json";
  check::write_text(shots_json, R"([{"prompt":"shot one"}])");

  std::string stripped_path;
  if constexpr (os::k_is_windows) {
    const std::string cur = os::env_var("PATH");
    for (std::size_t pos = 0; pos <= cur.size();) {
      const std::size_t cut = cur.find(';', pos);
      const std::string_view ent = std::string_view(cur).substr(pos, cut == std::string::npos ? std::string::npos : cut - pos);
      std::string_view clean = ent;
      if (clean.size() >= 2 && clean.front() == '"' && clean.back() == '"') clean = clean.substr(1, clean.size() - 2);
      const fs::path d = parse::path_from_utf8(clean);
      if (!clean.empty() && !os::is_executable(d / "ffmpeg.exe") && !os::is_executable(d / "ffmpeg")) {
        if (!stripped_path.empty()) stripped_path.push_back(';');
        stripped_path.append(ent);
      }
      if (cut == std::string::npos) break;
      pos = cut + 1;
    }
  }

  check::EnvGuard g_ff("TELA_FFMPEG");
  check::EnvGuard g_fp("TELA_FFPROBE");
  check::EnvGuard g_path("PATH", stripped_path);
  check::EnvGuard g_home("HOME");
  check::EnvGuard g_up("USERPROFILE");

  const std::string out_mp4 = (tmp.dir / "out.mp4").string();
  const std::string out_png = (tmp.dir / "out.png").string();
  const std::string out_jpg = (tmp.dir / "out.jpg").string();
  const std::string out_st = (tmp.dir / "out.safetensors").string();

  const auto [c_mp4, o_mp4] = check::run_cli_subprocess(bin, {"render", "--frames", "22", "--prompt", "hi", "-o", out_mp4});
  require(c_mp4 == 1 && o_mp4.find("ffmpeg") != std::string::npos && o_mp4.find("TELA_FFMPEG") != std::string::npos,
          "CLI fails fast on .mp4 without ffmpeg: " + o_mp4);

  const auto [c_def, o_def] = check::run_cli_subprocess(bin, {"render", "--frames", "22", "--prompt", "hi"});
  require(c_def == 1 && o_def.find("ffmpeg") != std::string::npos, "CLI fails fast on default video output without ffmpeg: " + o_def);

  const auto [c_jpg, o_jpg] = check::run_cli_subprocess(bin, {"render", "--frames", "1", "--prompt", "hi", "-o", out_jpg});
  require(c_jpg == 1 && o_jpg.find("ffmpeg") != std::string::npos, "CLI fails fast on .jpg without ffmpeg: " + o_jpg);

  const auto [c_shots, o_shots] = check::run_cli_subprocess(bin, {"render", "--shots", "@" + shots_json.string(), "-o", out_mp4});
  require(c_shots == 1 && o_shots.find("ffmpeg") != std::string::npos, "CLI fails fast on --shots without ffmpeg: " + o_shots);

  const auto [c_dec, o_dec] = check::run_cli_subprocess(bin, {"render", "--decode=off", "--prompt", "hi", "-o", out_mp4});
  require(c_dec == 1 && o_dec.find("--decode=off") != std::string::npos && o_dec.find("ffmpeg") == std::string::npos,
          "--decode=off error must precede ffmpeg preflight: " + o_dec);

  const auto [c_f22_png, o_f22_png] = check::run_cli_subprocess(bin, {"render", "--frames", "22", "--prompt", "hi", "-o", out_png});
  require(c_f22_png == 1 && o_f22_png.find("--frames 1") != std::string::npos && o_f22_png.find("ffmpeg") == std::string::npos,
          "--frames 1 image guard must precede ffmpeg preflight: " + o_f22_png);

  const auto [c_png, o_png] = check::run_cli_subprocess(bin, {"render", "--frames", "1", "--prompt", "hi", "-o", out_png, "--models", empty_models.string()});
  require(c_png == 1 && o_png.find("ffmpeg") == std::string::npos, ".png output must not require ffmpeg: " + o_png);

  const auto [c_def1, o_def1] = check::run_cli_subprocess(bin, {"render", "--frames", "1", "--prompt", "hi", "--models", empty_models.string()});
  require(c_def1 == 1 && o_def1.find("ffmpeg") == std::string::npos, "default --frames 1 (.png) must not require ffmpeg: " + o_def1);

  const auto [c_st, o_st] = check::run_cli_subprocess(bin, {"render", "--decode=off", "--prompt", "hi", "-o", out_st, "--models", empty_models.string()});
  require(c_st == 1 && o_st.find("ffmpeg") == std::string::npos, ".safetensors output must not require ffmpeg: " + o_st);

  const std::string req_st = (tmp.dir / "req.safetensors").string();
  const auto [c_sr_req, o_sr_req] =
      check::run_cli_subprocess(bin, {"render", "--request", req_st, "--save-request", req_st, "-o", out_st});
  require(c_sr_req == 1 && o_sr_req.find("--save-request cannot be combined with --request") != std::string::npos,
          "--save-request + --request must fail fast: " + o_sr_req);

  const auto [c_sr_shots, o_sr_shots] =
      check::run_cli_subprocess(bin, {"render", "--shots", "@" + shots_json.string(), "--save-request", req_st, "-o", out_mp4});
  require(c_sr_shots == 1 && o_sr_shots.find("--save-request cannot be combined with --shots") != std::string::npos,
          "--save-request + --shots must fail fast: " + o_sr_shots);

  const std::string prev_mp4 = (tmp.dir / "preview.mp4").string();
  const auto [c_sp_ext, o_sp_ext] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", out_png, "--prompt", "hi", "-o", out_st});
  require(c_sp_ext == 1 && o_sp_ext.find(".mp4") != std::string::npos,
          "--stop-preview must require .mp4 extension: " + o_sp_ext);

  const auto [c_sp_out, o_sp_out] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--prompt", "hi", "-o", out_mp4});
  require(c_sp_out == 1 && o_sp_out.find(".safetensors") != std::string::npos &&
              o_sp_out.find("ffmpeg") == std::string::npos,
          "--stop-preview requires -o <path.safetensors> before ffmpeg preflight: " + o_sp_out);

  const auto [c_sp_nostop, o_sp_nostop] =
      check::run_cli_subprocess(bin, {"render", "--stop-preview", prev_mp4, "--prompt", "hi", "-o", out_st});
  require(c_sp_nostop == 1 && o_sp_nostop.find("--stop-after-step") != std::string::npos &&
              o_sp_nostop.find("ffmpeg") == std::string::npos,
          "--stop-preview without --stop-after-step must fail fast: " + o_sp_nostop);

  const auto [c_sp_stop0, o_sp_stop0] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "0", "--stop-preview", prev_mp4, "--prompt", "hi", "-o", out_st});
  require(c_sp_stop0 == 1 && o_sp_stop0.find("--stop-after-step") != std::string::npos,
          "--stop-preview with --stop-after-step 0 must fail fast: " + o_sp_stop0);

  const auto [c_sp_dec, o_sp_dec] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--decode=off", "--prompt", "hi",
                    "-o", out_st});
  require(c_sp_dec == 1 && o_sp_dec.find("--decode=off") != std::string::npos &&
              o_sp_dec.find("ffmpeg") == std::string::npos,
          "--stop-preview with --decode=off must fail fast: " + o_sp_dec);

  const std::string dub_mp4 = touch(tmp.dir / "dub_preview.mp4");
  const auto [c_sp_dub, o_sp_dub] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--dub", dub_mp4, "--prompt", "hi",
                    "-o", out_st});
  require(c_sp_dub == 1 && o_sp_dub.find("--dub") != std::string::npos && o_sp_dub.find("ffmpeg") == std::string::npos,
          "--stop-preview with --dub must fail fast: " + o_sp_dub);

  const auto [c_sp_f1, o_sp_f1] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--frames", "1", "--prompt", "hi",
                    "-o", out_st});
  require(c_sp_f1 == 1 && o_sp_f1.find("--frames >= 5") != std::string::npos &&
              o_sp_f1.find("ffmpeg") == std::string::npos,
          "--stop-preview with --frames 1 must fail fast: " + o_sp_f1);

  const auto [c_sp_shots, o_sp_shots] =
      check::run_cli_subprocess(bin, {"render", "--shots", "@" + shots_json.string(), "--stop-after-step", "2", "--stop-preview",
                    prev_mp4, "-o", out_st});
  require(c_sp_shots == 1 && o_sp_shots.find("--stop-preview cannot be combined with --shots") != std::string::npos,
          "--stop-preview + --shots must fail fast: " + o_sp_shots);

  const auto [c_sp_req, o_sp_req] =
      check::run_cli_subprocess(bin, {"render", "--request", req_st, "--stop-after-step", "2", "--stop-preview", prev_mp4, "-o", out_st});
  require(c_sp_req == 1 && o_sp_req.find("--stop-preview cannot be combined with --request") != std::string::npos,
          "--stop-preview + --request must fail fast: " + o_sp_req);

  const auto [c_sp_ff, o_sp_ff] =
      check::run_cli_subprocess(bin, {"render", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--prompt", "hi", "-o", out_st,
                    "--models", empty_models.string()});
  require(c_sp_ff == 1 && o_sp_ff.find("ffmpeg") != std::string::npos,
          "valid --stop-preview must require ffmpeg upfront: " + o_sp_ff);

  const auto [c_sp_dry, o_sp_dry] =
      check::run_cli_subprocess(bin, {"render", "--dry-run", "--stop-after-step", "2", "--stop-preview", prev_mp4, "--prompt", "hi",
                    "-o", out_st, "--models", empty_models.string()});
  require(c_sp_dry == 0 && o_sp_dry.find("\"stop_preview\"") != std::string::npos,
          "--dry-run accepts valid --stop-preview and records it: " + o_sp_dry);

  os::set_env("TELA_FFMPEG", (tmp.dir / "missing_override").string().c_str());
  const auto [c_doc, o_doc] = check::run_cli_subprocess(bin, {"doctor", "--json", "--models", empty_models.string()});
  require(o_doc.find("\"ffmpeg\": false") != std::string::npos && o_doc.find("TELA_FFMPEG") != std::string::npos,
          "doctor --json must not crash on invalid TELA_FFMPEG (rc=" + std::to_string(c_doc) + "): " + o_doc);
}

}

int main() {
  return check::run("engine_failfast_guards", [] {
    const engine::Family* fam = nullptr;
    for (const engine::Family& f : engine::families())
      if (std::string_view(f.name) == "h3") fam = &f;
    require(fam != nullptr && fam->validate != nullptr, "h3 family available");
    TempDir tmp("tela_failfast_guards");
    test_validate_matrix(*fam, tmp);
    test_windowed_attention_and_vram_invariants();
    test_geometry_and_cli_guards(tmp);
    test_render_compat_matrix();
    test_canvas_audio_matrix();
    test_resident_codec_vram_guard();
    test_ffmpeg_cli_preflight(tmp);
  });
}
