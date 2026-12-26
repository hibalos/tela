#include "common/bf16_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/refmod.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;

namespace {

refmod::Item make_visual(refmod::Kind kind, int t, int h, int w, std::string name, float offset) {
  refmod::Item item;
  item.kind = kind;
  item.t = t, item.h = h, item.w = w;
  item.name = std::move(name);
  item.mode = "encode";
  item.source = kind == refmod::Kind::image ? "image" : "video";
  item.concept_type = "identity";
  item.description = "test visual";
  item.tags = {"r25", "unit"};
  const std::size_t n = std::size_t(model::latent_channels) * t * h * w;
  item.latent.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    item.latent[i] = offset + std::sin(float(i) * 0.13f) * 1.5f;
  return item;
}

refmod::Item make_audio(int t, std::string name, float offset) {
  refmod::Item item;
  item.kind = refmod::Kind::audio;
  item.t = t, item.h = 0, item.w = 0;
  item.name = std::move(name);
  item.mode = "encode";
  item.source = "audio";
  item.concept_type = "voice";
  item.sample_rate = 32000;
  const std::size_t n = std::size_t(model::audio_in) * model::audio_streams * t;
  item.latent.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    item.latent[i] = offset + std::cos(float(i) * 0.07f);
  return item;
}

void write_text_file(const fs::path& path, const std::string& content) { check::write_text(path, content); }

void test_v4_roundtrip(const fs::path& dir) {
  refmod::Item img = make_visual(refmod::Kind::image, 1, 16, 16, "hero_face", 0.25f);
  img.retention = 0.7f;
  img.frame_curve = {refmod::CurveDirection::concept_at_end, refmod::CurveShape::ease, 0.9f, true};
  img.step_curve = {refmod::CurveDirection::concept_at_start, refmod::CurveShape::sigmoid, 0.8f, true};

  const fs::path p32 = dir / "hero_f32.safetensors";
  refmod::save(p32, std::span(&img, 1), {}, Dtype::f32);
  {
    const Safetensors st(p32);
    require(st.has("latent") && !st.has("ref_0"), "v4 must write 'latent' tensor");
    const auto& hdr = st.metadata();
    require(hdr.count("refmod_meta") == 1, "v4 must include refmod_meta");
    const auto meta = nlohmann::json::parse(hdr.at("refmod_meta"));
    require(meta["_format_version"] == 4 && meta["kind"] == "image" && meta["name"] == "hero_face",
            "v4 metadata fields");
  }
  const auto loaded = refmod::load(p32);
  require(loaded.size() == 1, "v4 loads 1 item");
  require(loaded[0].kind == refmod::Kind::image && loaded[0].t == 1 && loaded[0].h == 16 && loaded[0].w == 16,
          "v4 shape exact");
  require(loaded[0].latent == img.latent, "v4 F32 latent bit-exact");
  require(std::abs(loaded[0].retention - 0.7f) < 1e-6f, "v4 retention exact");
  require(loaded[0].frame_curve.active && loaded[0].frame_curve.direction == refmod::CurveDirection::concept_at_end &&
              loaded[0].frame_curve.shape == refmod::CurveShape::ease,
          "v4 frame_curve exact");
  require(loaded[0].step_curve.active && loaded[0].step_curve.direction == refmod::CurveDirection::concept_at_start &&
              loaded[0].step_curve.shape == refmod::CurveShape::sigmoid,
          "v4 step_curve exact");
  require(loaded[0].token_count() == 64, "16x16 image token_count == 64");

  const fs::path p16 = dir / "hero_f16.safetensors";
  refmod::save(p16, std::span(&img, 1), {}, Dtype::f16);
  const auto loaded16 = refmod::load(p16);
  require(loaded16.size() == 1 && check::rel_l2(loaded16[0].latent, img.latent) < 1e-3, "v4 F16 roundtrip");

  const fs::path pbf = dir / "hero_bf16.safetensors";
  refmod::save(pbf, std::span(&img, 1), {}, Dtype::bf16);
  const auto loaded_bf = refmod::load(pbf);
  require(loaded_bf.size() == 1 && check::rel_l2(loaded_bf[0].latent, img.latent) < 5e-3, "v4 BF16 roundtrip");
}

void test_v5_bundle(const fs::path& dir) {
  std::vector<refmod::Item> items = {
      make_visual(refmod::Kind::image, 1, 16, 16, "face", 0.1f),
      make_visual(refmod::Kind::video, 3, 16, 16, "motion", -0.2f),
      make_audio(16, "voice", 0.3f),
  };
  const fs::path pb = dir / "bundle.safetensors";
  refmod::save(pb, items, "hero_pack", Dtype::f32);
  {
    const Safetensors st(pb);
    require(st.has("ref_0") && st.has("ref_1") && st.has("ref_2") && !st.has("latent"), "v5 writes ref_0..2");
    const auto meta = nlohmann::json::parse(st.metadata().at("refmod_meta"));
    require(meta["_format_version"] == 5 && meta["kind"] == "bundle" && meta["name"] == "hero_pack" &&
                meta["members"].size() == 3,
            "v5 bundle header");
  }
  const auto all = refmod::load(pb, refmod::ComponentFilter::all);
  require(all.size() == 3, "v5 loads all 3 items");
  require(all[0].latent == items[0].latent && all[1].latent == items[1].latent && all[2].latent == items[2].latent,
          "v5 latents exact");
  require(all[0].token_count() == 64 && all[1].token_count() == 192 && all[2].token_count() == 32,
          "v5 token counts");

  const auto vis = refmod::load(pb, refmod::ComponentFilter::visual);
  require(vis.size() == 2 && vis[0].kind == refmod::Kind::image && vis[1].kind == refmod::Kind::video,
          "v5 visual filter");
  const auto aud = refmod::load(pb, refmod::ComponentFilter::audio);
  require(aud.size() == 1 && aud[0].kind == refmod::Kind::audio, "v5 audio filter");
}

void test_legacy_v2_and_sidecar(const fs::path& dir) {
  const refmod::Item vid = make_visual(refmod::Kind::video, 2, 16, 16, "vanellope_like", 0.5f);
  std::vector<__half> f16(vid.latent.size());
  for (std::size_t i = 0; i < f16.size(); ++i) f16[i] = __float2half_rn(vid.latent[i]);
  const std::vector<std::int64_t> shape = {1, model::latent_channels, 2, 16, 16};
  const TensorView tv{Dtype::f16, shape, reinterpret_cast<const std::byte*>(f16.data()), f16.size() * sizeof(__half)};

  const fs::path p_v2 = dir / "legacy_v2.safetensors";
  const std::string v2_meta =
      R"({"name":"vanellope_like","kind":"video","latent_h":16,"latent_w":16,"latent_t":2,"mode":"pooled","_format_version":2})";
  write_safetensors(p_v2, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}},
                    std::vector<std::pair<std::string, std::string>>{{"refmod_meta", v2_meta}});
  const auto l_v2 = refmod::load(p_v2);
  require(l_v2.size() == 1 && l_v2[0].mode == "training" && l_v2[0].t == 2 &&
              check::rel_l2(l_v2[0].latent, vid.latent) < 1e-3,
          "legacy v2 pooled mode normalization and F16 load");

  const fs::path p_sc = dir / "legacy_sidecar.safetensors";
  write_safetensors(p_sc, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}});
  write_text_file(dir / "legacy_sidecar.json",
                  R"({"name":"sidecar_mod","kind":"video","latent_h":16,"latent_w":16,"latent_t":2,"mode":"full"})");
  const auto l_sc = refmod::load(p_sc);
  require(l_sc.size() == 1 && l_sc[0].name == "sidecar_mod" && l_sc[0].mode == "encode",
          "legacy sidecar .json load");

  const refmod::Item aud = make_audio(8, "voice_legacy", 0.2f);
  const std::vector<std::int64_t> ashape = {1, model::audio_in, model::audio_streams, 8};
  const TensorView atv{Dtype::f32, ashape, reinterpret_cast<const std::byte*>(aud.latent.data()),
                       aud.latent.size() * sizeof(float)};
  const fs::path p_am = dir / "legacy_audio.safetensors";
  write_safetensors(p_am, std::vector<std::pair<std::string, TensorView>>{{"latent", atv}},
                    std::vector<std::pair<std::string, std::string>>{
                        {"audio_refmod_meta", R"({"name":"voice_legacy","kind":"audio","latent_t":8})"}});
  const auto l_am = refmod::load(p_am);
  require(l_am.size() == 1 && l_am[0].kind == refmod::Kind::audio && l_am[0].latent == aud.latent,
          "audio_refmod_meta fallback");
}

void test_blur_curves_and_mask() {
  refmod::Item constant_img;
  constant_img.kind = refmod::Kind::image;
  constant_img.t = 1, constant_img.h = 16, constant_img.w = 16;
  constant_img.latent.assign(std::size_t(model::latent_channels) * 16 * 16, 2.5f);
  const auto weak_const = refmod::weaken(constant_img, 0.5f);
  require(weak_const.has_value(), "strength 0.5 produces latent");
  for (float v : *weak_const) require(std::abs(v - 2.5f) < 1e-5f, "on-manifold blur preserves constant latent (not zero-scaled)");
  require(!refmod::weaken(constant_img, 0.0f).has_value(), "strength 0 drops block");

  const refmod::Item detailed = make_visual(refmod::Kind::image, 1, 16, 16, "detail", 0.0f);
  const auto blurred = refmod::blur_visual(detailed.latent, 1, 16, 16, 8);
  const auto half = refmod::weaken(detailed, 0.5f);
  require(half.has_value(), "half weakened latent");
  for (std::size_t i = 0; i < detailed.latent.size(); ++i)
    require(std::abs((*half)[i] - (0.5f * detailed.latent[i] + 0.5f * blurred[i])) < 1e-5f,
            "weaken matches s*z + (1-s)*blur(z)");

  const refmod::Item aud = make_audio(16, "aud", 0.0f);
  const auto aud_blur = refmod::blur_audio(aud.latent, 16, 8);
  const auto aud_half = refmod::weaken(aud, 0.4f);
  require(aud_half.has_value(), "audio weakened latent");
  for (std::size_t i = 0; i < aud.latent.size(); ++i)
    require(std::abs((*aud_half)[i] - (0.4f * aud.latent[i] + 0.6f * aud_blur[i])) < 1e-5f,
            "audio weaken matches s*z + (1-s)*blur_audio(z)");

  require(refmod::parse_retention_preset("fully_preserved") == 1.0f &&
              refmod::parse_retention_preset("partially_preserved") == 0.7f &&
              refmod::parse_retention_preset("attribute_transfer") == 0.4f &&
              refmod::parse_retention_preset("weak_reference") == 0.15f,
          "retention presets");

  const std::array<refmod::CurveShape, 8> monotonic_shapes = {
      refmod::CurveShape::linear, refmod::CurveShape::ease, refmod::CurveShape::sigmoid, refmod::CurveShape::tanh,
      refmod::CurveShape::quadratic, refmod::CurveShape::cubic, refmod::CurveShape::exponential,
      refmod::CurveShape::stair};
  for (refmod::CurveShape sh : monotonic_shapes) {
    const double y0 = refmod::ease(sh, 0.0);
    const double y1 = refmod::ease(sh, 1.0);
    const bool is_asymptotic = (sh == refmod::CurveShape::sigmoid || sh == refmod::CurveShape::tanh);
    require(is_asymptotic ? (y0 >= 0.0 && y0 < 0.01 && y1 > 0.99 && y1 <= 1.0)
                          : (std::abs(y0) < 1e-12 && std::abs(y1 - 1.0) < 1e-12),
            "monotonic curve endpoints out of range");
    double prev = -1.0;
    for (int i = 0; i <= 20; ++i) {
      const double y = refmod::ease(sh, double(i) / 20.0);
      require(std::isfinite(y) && y >= -1e-12 && y <= 1.0 + 1e-12, "monotonic curve value out of [0,1]");
      require(y + 1e-12 >= prev, "monotonic curve decreased");
      prev = y;
    }
  }
  {
    require(std::abs(refmod::ease(refmod::CurveShape::elastic, 0.0)) < 1e-12 &&
                std::abs(refmod::ease(refmod::CurveShape::elastic, 1.0) - 1.0) < 1e-12,
            "elastic endpoints must be 0 and 1");
    for (int i = 0; i <= 20; ++i) {
      const double y = refmod::ease(refmod::CurveShape::elastic, double(i) / 20.0);
      require(std::isfinite(y) && y >= -0.5 && y <= 1.5, "elastic curve bounded and finite");
    }
  }
  {
    require(std::abs(refmod::ease(refmod::CurveShape::bump, 0.0)) < 1e-12 &&
                std::abs(refmod::ease(refmod::CurveShape::bump, 0.5) - 1.0) < 1e-12 &&
                std::abs(refmod::ease(refmod::CurveShape::bump, 1.0)) < 1e-12,
            "bump endpoints and peak");
    require(std::abs(refmod::ease(refmod::CurveShape::dip, 0.0) - 1.0) < 1e-12 &&
                std::abs(refmod::ease(refmod::CurveShape::dip, 0.5)) < 1e-12 &&
                std::abs(refmod::ease(refmod::CurveShape::dip, 1.0) - 1.0) < 1e-12,
            "dip endpoints and trough");
    for (int i = 0; i < 10; ++i) {
      const double a = double(i) / 20.0, b = double(i + 1) / 20.0;
      require(refmod::ease(refmod::CurveShape::bump, b) >= refmod::ease(refmod::CurveShape::bump, a) - 1e-12,
              "bump rises on [0, 0.5]");
      require(refmod::ease(refmod::CurveShape::dip, b) <= refmod::ease(refmod::CurveShape::dip, a) + 1e-12,
              "dip falls on [0, 0.5]");
      const double c = 0.5 + a, d = 0.5 + b;
      require(refmod::ease(refmod::CurveShape::bump, d) <= refmod::ease(refmod::CurveShape::bump, c) + 1e-12,
              "bump falls on [0.5, 1]");
      require(refmod::ease(refmod::CurveShape::dip, d) >= refmod::ease(refmod::CurveShape::dip, c) - 1e-12,
              "dip rises on [0.5, 1]");
    }
  }
  const refmod::CurveSpec start_c{refmod::CurveDirection::concept_at_start, refmod::CurveShape::linear, 1.0f, true};
  const auto s_vals = refmod::curve_strengths(start_c, 5);
  require(s_vals.size() == 5 && std::abs(s_vals[0] - 1.0f) < 1e-6f && std::abs(s_vals[4]) < 1e-6f,
          "concept_at_start decays 1 -> 0");
  const refmod::CurveSpec mid_c{refmod::CurveDirection::concept_at_middle, refmod::CurveShape::linear, 0.8f, true};
  const auto m_vals = refmod::curve_strengths(mid_c, 5);
  require(m_vals.size() == 5 && std::abs(m_vals[0]) < 1e-6f && std::abs(m_vals[2] - 0.8f) < 1e-6f &&
              std::abs(m_vals[4]) < 1e-6f,
          "concept_at_middle peaks in middle");
  require(std::abs(refmod::curve_value_at(mid_c, 0.5) - 0.8f) < 1e-6f, "curve_value_at continuous");

  refmod::Item masked = detailed;
  std::vector<std::uint8_t> rgb_mask(16 * 16 * 3, 0);
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 16; ++x)
      for (int c = 0; c < 3; ++c) rgb_mask[(y * 16 + x) * 3 + c] = 255;
  refmod::apply_mask(masked, rgb_mask, 16, 16, 0.0f);
  require(std::abs(masked.latent[0] - detailed.latent[0]) < 1e-5f, "mask=1 preserves foreground");
  require(std::abs(masked.latent[12 * 16] - blurred[12 * 16]) < 1e-5f, "mask=0 blurs background");
}

void test_resolve_options_and_pack(const fs::path& dir) {
  const fs::path models = dir / "models";
  fs::create_directories(models / "refmods");
  const refmod::Item img = make_visual(refmod::Kind::image, 1, 16, 16, "r25_hero", 0.2f);
  const fs::path saved = refmod::resolve_save_path("r25_hero", models);
  require(saved == models / "refmods" / "r25_hero.safetensors", "bare save path resolves into $TELA_MODELS/refmods/");
  refmod::save(saved, std::span(&img, 1));
  require(refmod::resolve_path("r25_hero", models) == saved, "bare load path resolves into $TELA_MODELS/refmods/");

  {
    const fs::path rm_home = dir / "rm_home";
    const fs::path rm_tela = rm_home / ".tela" / "models";
    const fs::path rm_comfy = rm_home / "ComfyUI" / "models";
    const fs::path rm_cwd = dir / "rm_cwd";
    fs::create_directories(rm_comfy / "refmods");
    fs::create_directories(rm_cwd);
    check::EnvGuard g_home("HOME", rm_home.string()), g_up("USERPROFILE", rm_home.string()),
                           g_tm("TELA_MODELS"), g_cm("COMFYUI_MODELS"),
                           g_hf("HF_HOME"), g_hfc("HF_HUB_CACHE"), g_xdg("XDG_CACHE_HOME");

    const fs::path comfy_rm = rm_comfy / "refmods" / "comfy_hero.safetensors";
    refmod::save(comfy_rm, std::span(&img, 1));

    require(refmod::resolve_save_path("new_hero") == rm_tela / "refmods" / "new_hero.safetensors",
            "bare save path writes to ~/.tela/models/refmods/, NEVER ComfyUI");
    for (const char* bad_out : {".", "..", "C:hero", "C:"}) {
      require(!check::error_of([&] { (void)refmod::resolve_save_path(bad_out); }).empty(),
              std::string("resolve_save_path rejects invalid output: ") + bad_out);
    }

    const fs::path orig_cwd = fs::current_path();
    struct CwdGuard { fs::path p; ~CwdGuard() { std::error_code ec; fs::current_path(p, ec); } } cg{orig_cwd};
    fs::current_path(rm_cwd);
    refmod::save(rm_cwd / "comfy_hero.safetensors", std::span(&img, 1));
    refmod::save(rm_cwd / "cwd_only.safetensors", std::span(&img, 1));

    const auto roots = parse::model_search_roots();
    require(refmod::resolve_path("comfy_hero", roots) == comfy_rm,
            "bare refmod resolves from ComfyUI root and is never hijacked by CWD");
    require(!check::error_of([&] { (void)refmod::resolve_path("cwd_only", roots); }).empty(),
            "bare refmod missing from roots throws even when present in CWD");
    require(refmod::resolve_path("./cwd_only.safetensors", roots) == fs::path("./cwd_only.safetensors"),
            "explicit ./path refmod bypasses roots");
  }

  const auto sp = refmod::parse_spec("r25_hero:0.6:3");
  require(sp.path == "r25_hero" && std::abs(sp.strength - 0.6f) < 1e-6f && sp.copies == 3, "parse_spec");
  const auto sp_url = refmod::parse_spec("https://civitai.com/models/2890588/:0.7:2");
  require(tela::parse::utf8_from_path(sp_url.path) == "https://civitai.com/models/2890588/" &&
              std::abs(sp_url.strength - 0.7f) < 1e-6f && sp_url.copies == 2,
          "parse_spec trailing-slash URL");
  require(!check::error_of([] { (void)refmod::parse_spec("hero:1.5"); }).empty(), "strength > 1 rejected");
  require(!check::error_of([] { (void)refmod::parse_spec("hero:0.5:11"); }).empty(), "copies > 10 rejected");

  const std::array<std::string_view, 2> refmod_pairs = {"refmod=hero:0.8:2", "refmod=style:0.5"};
  const model::Options opts = model::parse(refmod_pairs);
  require(opts.refmods.size() == 2 && opts.refmods[0].copies == 2 && std::abs(opts.refmods[1].strength - 0.5f) < 1e-6f,
          "model::parse repeatable refmod");
  const std::array<std::string_view, 1> clear_pairs = {"refmod=none"};
  const model::Options cleared = model::parse(clear_pairs, opts);
  require(cleared.refmods.empty(), "refmod=none clears");

  engine::PackSettings ps;
  ps.knots = {1.f, 0.5f, 0.f};
  ps.audio_mode = engine::AudioMode::generate;
  tela_inputs in{};
  in.width = 256, in.height = 256, in.frames = 5, in.seed = 7, in.prompt = "refmod parity";
  std::vector<std::uint8_t> dummy_rgb(256 * 256 * 3, 128);
  tela_inputs in_sheet = in;
  in_sheet.sheet = dummy_rgb.data(), in_sheet.sheet_width = 256, in_sheet.sheet_height = 256;

  engine::Encoded e_sheet;
  e_sheet.prompt.tags.assign(16, 1);
  e_sheet.prompt.states.resize(16ull * model::text_dim);
  e_sheet.sheets = {{img.latent, 16, 16, {}}};

  engine::Encoded e_rm;
  e_rm.prompt = e_sheet.prompt;
  e_rm.refmods = {{refmod::Kind::image, 1, 16, 16, img.latent}};

  const model::Request r_sheet = engine::pack(e_sheet, in_sheet, ps);
  const model::Request r_rm = engine::pack(e_rm, in, ps);
  require(r_rm.layout.rows == r_sheet.layout.rows && r_rm.layout.positions == r_sheet.layout.positions &&
              r_rm.cond_video == r_sheet.cond_video,
          "single image RefMod packs bit-identically to raw --ref sheet");

  engine::Encoded e_multi = e_rm;
  const refmod::Item vid = make_visual(refmod::Kind::video, 2, 16, 16, "mv", 0.1f);
  const refmod::Item aud = make_audio(8, "av", 0.1f);
  e_multi.refmods.push_back({refmod::Kind::video, 2, 16, 16, vid.latent});
  e_multi.refmods.push_back({refmod::Kind::audio, 8, 0, 0, aud.latent});
  const model::Request r_multi = engine::pack(e_multi, in, ps);
  const auto vid_seg = std::find_if(r_multi.layout.segments.begin(), r_multi.layout.segments.end(),
                                    [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  require(vid_seg != r_multi.layout.segments.end(), "target video segment present");
  const double target_t = r_multi.layout.positions[std::size_t(r_multi.layout.engine_row[vid_seg->begin]) * 3];
  const double want_t = 16.0 + 1.0 + (5.0 / 3.0) * (1 + 4) + 8.0;
  require(std::abs(target_t - want_t) < 1e-6, "multi-RefMod RoPE cursor advances cleanly without overlap");
  require(r_multi.cond_audio.size() == std::size_t(model::audio_streams) * 8 * model::audio_in,
          "audio RefMod packed into cond_audio");
}

void test_unicode_path_matrix(const fs::path& dir) {
  const std::array<std::pair<const char*, const char*>, 5> k_stems = {{
      {"ascii", "cat_ascii"},
      {"cjk_bmp", "\xE7\x99\xBD\xE7\x8C\xAB"},
      {"accented", "caf\xC3\xA9_na\xC3\xAFve"},
      {"non_bmp_surrogate", "\xE7\xBB\x84\xE5\x90\x88\xF0\xA0\xAE\xB7"},
      {"spaces", "my ref 01"},
  }};

  const fs::path models_root = dir / parse::path_from_utf8("models_\xE7\x99\xBD\xE7\x8C\xAB");
  fs::create_directories(models_root / "refmods");

  for (const auto& [label, stem_u8] : k_stems) {
    const fs::path sub = dir / parse::path_from_utf8(std::string("dir_") + stem_u8);
    fs::create_directories(sub);

    const fs::path v4_path = sub / parse::path_from_utf8(std::string(stem_u8) + ".safetensors");
    const refmod::Item single = make_visual(refmod::Kind::image, 1, 16, 16, "", 0.35f);
    refmod::save(v4_path, std::span(&single, 1));
    const auto loaded_v4 = refmod::load(v4_path);
    require(loaded_v4.size() == 1 && loaded_v4[0].name == stem_u8 && loaded_v4[0].latent == single.latent,
            std::string(label) + ": v4 Unicode save/load stem preservation");

    const fs::path v5_path = sub / parse::path_from_utf8(std::string(stem_u8) + "_bundle.safetensors");
    const std::array<refmod::Item, 2> items = {
        make_visual(refmod::Kind::image, 1, 16, 16, "", 0.2f),
        make_audio(6, "", 0.15f),
    };
    refmod::save(v5_path, items);
    const auto loaded_v5 = refmod::load(v5_path);
    require(loaded_v5.size() == 2 && loaded_v5[0].latent == items[0].latent && loaded_v5[1].latent == items[1].latent,
            std::string(label) + ": v5 bundle Unicode save/load");

    const fs::path legacy_path = sub / parse::path_from_utf8(std::string(stem_u8) + "_legacy.safetensors");
    const fs::path sidecar_path = sub / parse::path_from_utf8(std::string(stem_u8) + "_legacy.json");
    {
      const TensorView tv{Dtype::f32, {1, model::latent_channels, 1, 16, 16},
                          reinterpret_cast<const std::byte*>(single.latent.data()),
                          single.latent.size() * sizeof(float)};
      const std::array<std::pair<std::string, TensorView>, 1> tensors = {{{"latent", tv}}};
      write_safetensors(legacy_path, tensors);
      check::write_text(sidecar_path,
                        std::string("{\"name\":\"") + stem_u8 +
                            "\",\"mode\":\"encode\",\"source\":\"image\",\"_format_version\":2}");
    }
    const auto loaded_legacy = refmod::load(legacy_path);
    require(loaded_legacy.size() == 1 && loaded_legacy[0].name == stem_u8 &&
                loaded_legacy[0].latent == single.latent,
            std::string(label) + ": legacy .json sidecar Unicode load");

    const std::string spec_str = parse::utf8_from_path(v5_path) + ":0.75:2";
    const auto parsed = refmod::parse_spec(spec_str);
    require(parse::utf8_from_path(parsed.path) == parse::utf8_from_path(v5_path) &&
                std::abs(parsed.strength - 0.75f) < 1e-6f && parsed.copies == 2,
            std::string(label) + ": parse_spec Unicode path with :strength:copies");

    const fs::path bare_saved = refmod::resolve_save_path(stem_u8, models_root);
    require(parse::utf8_from_path(bare_saved.stem()) == stem_u8,
            std::string(label) + ": resolve_save_path bare Unicode stem");
    refmod::save(bare_saved, std::span(&single, 1));
    require(refmod::resolve_path(stem_u8, models_root) == bare_saved,
            std::string(label) + ": resolve_path bare Unicode name");
  }
}

}

int main() {
  return check::run("model_refmod", [] {
    check::ScratchDir scratch("model_refmod");
    test_v4_roundtrip(scratch.dir);
    test_v5_bundle(scratch.dir);
    test_legacy_v2_and_sidecar(scratch.dir);
    test_blur_curves_and_mask();
    test_resolve_options_and_pack(scratch.dir);
    test_unicode_path_matrix(scratch.dir);
  });
}
