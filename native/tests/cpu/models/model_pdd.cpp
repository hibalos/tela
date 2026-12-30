#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "text/tokenizer.h"
#include "models/h3/prompt_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

constexpr const char* k_h3_image_cfg =
    R"({"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]}})";

model::StepHead make_pdd_head(int steps, std::vector<float> sigmas = {}) {
  model::StepHead h{};
  if (steps > 1) {
    h.kind = model::HeadKind::pdd;
    h.pdd_steps = steps;
    h.pdd_audio_steps = steps;
    h.pdd_sigmas = std::move(sigmas);
  }
  return h;
}

}  // namespace

int main() {
  return check::run("model_pdd", [] {
    using check::require;

    {
      const model::PddConfig cfg = model::parse_pdd_config(k_h3_image_cfg, 6 * model::video_in);
      require(cfg.steps == 6, "expected 6 PDD steps");
      require(cfg.sigmas.size() == 7, "expected 7 PDD sigmas");
      require(std::fabs(cfg.sigmas.front() - 1.0f) < 1e-6f && cfg.sigmas.back() == 0.0f, "sigma endpoints");
      require(std::fabs(cfg.sigmas[3] - 0.75f) < 1e-6f, "sigma[3] == 0.75");

      const model::PddConfig flat = model::parse_pdd_config(R"({"pdd_steps": 4, "pdd_sigmas": [1.0, 0.8, 0.5, 0.2, 0.0]})", 4 * model::video_in);
      require(flat.steps == 4 && flat.sigmas.size() == 5, "flat JSON PDD config");

      const model::PddConfig inferred = model::parse_pdd_config("", 6 * model::video_in);
      require(inferred.steps == 6 && inferred.sigmas.empty(), "fallback inference from video_out rows");

      const model::PddConfig plain = model::parse_pdd_config("", model::video_in);
      require(plain.steps == 1 && plain.sigmas.empty(), "standard single-head model");

      require(!check::error_of([] { (void)model::parse_pdd_config(k_h3_image_cfg, model::video_in); }).empty(),
              "metadata steps vs row count mismatch must throw");
      require(!check::error_of([] {
        (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5]})", 0);
      }).empty(), "wrong sigma count must throw");
      require(!check::error_of([] {
        (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5, 0.6]})", 0);
      }).empty(), "non-decreasing sigmas must throw");
    }

    {
      const std::vector<float> grid = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const model::PddSpan sp = model::pdd_span(grid, 6, grid[k], grid[k + 1]);
        const model::PddBlend bl = model::plan_pdd_blend(grid, 6, grid[k], grid[k + 1]);
        require(sp.start == k && sp.stop == k + 1 && bl.start == k && bl.count == 1 &&
                    std::fabs(bl.weights[0] - 1.f) < 1e-6f,
                "exact grid interval maps 1:1 to head k");
      }
      const model::PddSpan s0 = model::pdd_span(grid, 6, grid[0], grid[2]);
      const model::PddSpan s1 = model::pdd_span(grid, 6, grid[2], grid[4]);
      const model::PddSpan s2 = model::pdd_span(grid, 6, grid[4], grid[6]);
      require(s0.start == 0 && s0.stop == 2, "multi-step span [0,2)");
      require(s1.start == 2 && s1.stop == 4, "multi-step span [2,4)");
      require(s2.start == 4 && s2.stop == 6, "multi-step span [4,6)");

      const model::PddBlend b02 = model::plan_pdd_blend(grid, 6, grid[0], grid[2]);
      require(b02.start == 0 && b02.count == 2 &&
                  std::fabs(b02.weights[0] - (grid[0] - grid[1]) / (grid[0] - grid[2])) < 1e-5f &&
                  std::fabs(b02.weights[1] - (grid[1] - grid[2]) / (grid[0] - grid[2])) < 1e-5f,
              "multi-bin grid span uses exact proportional weights");

      const model::PddSpan sp80 = model::pdd_span(grid, 6, 0.80f, 0.75f);
      const model::PddBlend bl80 = model::plan_pdd_blend(grid, 6, 0.80f, 0.75f);
      require(sp80.start == 2 && sp80.stop == 3 && bl80.start == 2 && bl80.count == 1 &&
                  std::fabs(bl80.weights[0] - 1.f) < 1e-6f,
              "off-grid sub-interval [0.80, 0.75] selects 100% Head 2, not Head 3");

      const model::PddSpan sp95 = model::pdd_span(grid, 6, 0.95f, grid[2]);
      const model::PddBlend bl95 = model::plan_pdd_blend(grid, 6, 0.95f, grid[2]);
      require(sp95.start == 1 && sp95.stop == 2 && bl95.start == 1 && bl95.count == 1 &&
                  std::fabs(bl95.weights[0] - 1.f) < 1e-6f,
              "off-grid sub-interval [0.95, 0.8875] selects 100% Head 1");

      const model::PddBlend bl90 = model::plan_pdd_blend(grid, 6, 0.90f, grid[2]);
      require(bl90.start == 1 && bl90.count == 1 && std::fabs(bl90.weights[0] - 1.f) < 1e-6f,
              "off-grid [0.90, 0.8875] closer to grid[2] still selects 100% Head 1 by overlap");

      const model::PddBlend cross = model::plan_pdd_blend(grid, 6, 0.80f, 0.60f);
      require(cross.start == 2 && cross.count == 2 && std::fabs(cross.weights[0] - 0.25f) < 1e-5f &&
                  std::fabs(cross.weights[1] - 0.75f) < 1e-5f,
              "cross-bin off-grid [0.80, 0.60] blends Head 2 (25%) and Head 3 (75%) by overlap");

      const model::PddBlend wide = model::plan_pdd_blend(grid, 6, 0.95f, 0.50f);
      require(wide.start == 1 && wide.count == 4 &&
                  std::fabs(wide.weights[0] - (0.95f - grid[2]) / 0.45f) < 1e-5f &&
                  std::fabs(wide.weights[1] - (grid[2] - grid[3]) / 0.45f) < 1e-5f &&
                  std::fabs(wide.weights[2] - (grid[3] - grid[4]) / 0.45f) < 1e-5f &&
                  std::fabs(wide.weights[3] - (grid[4] - 0.50f) / 0.45f) < 1e-5f,
              "4-bin off-grid span [0.95, 0.50] assigns exact overlap weights");

      const model::PddBlend deg = model::plan_pdd_blend(grid, 6, 0.80f, 0.80f);
      const model::PddBlend hi_oob = model::plan_pdd_blend(grid, 6, 1.2f, 1.1f);
      const model::PddBlend lo_oob = model::plan_pdd_blend(grid, 6, -0.1f, -0.2f);
      require(deg.start == 2 && deg.count == 1 && hi_oob.start == 0 && hi_oob.count == 1 &&
                  lo_oob.start == 5 && lo_oob.count == 1,
              "degenerate and out-of-range intervals fall back to containing/clamped bin");

      struct DenoiseExpect { float denoise; std::vector<int> heads; };
      for (const DenoiseExpect& tc : std::initializer_list<DenoiseExpect>{
               {0.75f, {3, 4, 5}},
               {0.80f, {2, 3, 4, 5}},
               {0.95f, {1, 2, 3, 4, 5}},
           }) {
        const std::vector<float> sigs = engine::inpaint::denoise_sigmas(grid, tc.denoise);
        require(sigs.size() == tc.heads.size() + 1, "denoise_sigmas step count matches expected PDD heads");
        for (std::size_t s = 0; s < tc.heads.size(); ++s) {
          const model::PddBlend bl = model::plan_pdd_blend(grid, 6, sigs[s], sigs[s + 1]);
          require(bl.start == tc.heads[s] && bl.count == 1 && std::fabs(bl.weights[0] - 1.f) < 1e-6f,
                  "every H3-Image inpaint step hits its single exact PDD head at 100% weight");
        }
      }
    }

    {
      const std::vector<float> pdd_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      const model::StepHead pdd6 = make_pdd_head(6, pdd_sigmas);
      model::Options img_opts;
      require(std::string_view(model::apply_head_defaults(img_opts, pdd6, false)) == "pdd", "PDD source provenance");
      require(img_opts.pack.knots == pdd_sigmas, "PDD default knots");
      require(img_opts.pack.sampler == model::Sampler::euler && img_opts.sampler_name == "euler", "PDD default euler");
      require(img_opts.cfg_scale == 1.0f, "PDD default cfg=1.0");
      require(img_opts.pack.audio_mode == engine::AudioMode::none, "PDD default audio=none");
      require(img_opts.pack.is_image_model && img_opts.pack.megapixels == 16.0, "H3-Image default 16 MP");

      tela_inputs t2i{};
      t2i.prompt = "portrait";
      t2i.frames = 1;
      const engine::Geometry g_t2i = engine::geometry(t2i, img_opts.pack);
      require(g_t2i.width == 4096 && g_t2i.height == 4096, "16 MP pure T2I must be 4096x4096");

      const std::vector<std::uint8_t> dummy_rgb(3 * 300 * 400, 0);
      tela_picture ref34{dummy_rgb.data(), 300, 400, 0.0};
      tela_inputs edit34{};
      edit34.prompt = "edit";
      edit34.frames = 1;
      edit34.sheets = &ref34;
      edit34.sheet_count = 1;
      const engine::Geometry g_edit = engine::geometry(edit34, img_opts.pack);
      require(g_edit.width == 3552 && g_edit.height == 4736, "16 MP 3:4 ref must default to 3552x4736");
      require(g_edit.sheets.size() == 1 && g_edit.sheets[0].vision_width == 1024 && g_edit.sheets[0].vision_height == 1376,
              "H3-Image vision ref short edge == 1024");
      require(g_edit.sheets[0].width == 1024 && g_edit.sheets[0].height == 1376,
              "H3-Image VAE ref short edge clamped to [1024, 2048]");

      const std::vector<std::string_view> custom_pairs = {
          "knots=1.0,0.5,0.0", "sampler=lcm", "cfg=3.5", "megapixels=1.0", "audio=generate", "image_vae=off"};
      model::Options custom = model::parse(custom_pairs);
      require(model::apply_head_defaults(custom, pdd6, false) == nullptr, "explicit knots keeps null source");
      require(custom.pack.knots.size() == 3, "explicit knots preserved");
      require(custom.pack.sampler == model::Sampler::lcm, "explicit sampler preserved");
      require(custom.cfg_scale == 3.5f, "explicit cfg preserved");
      require(custom.pack.megapixels == 1.0, "explicit megapixels preserved");
      require(custom.pack.audio_mode == engine::AudioMode::generate, "explicit audio mode preserved");
      require(custom.image_vae.empty(), "explicit image_vae=off preserved");

      model::Options vid_opts;
      require(model::apply_head_defaults(vid_opts, make_pdd_head(1), true) == nullptr, "plain head returns null");
      require(!vid_opts.pack.is_image_model && vid_opts.pack.megapixels == 0.92, "video checkpoint keeps 0.92 MP");
    }

    {
      const auto [w1, h1] = engine::size_short_edge(3000, 4000, 1024, 1024);
      require(w1 == 1024 && h1 == 1376, "3000x4000 vision -> 1024x1376");
      const auto [w2, h2] = engine::size_short_edge(3000, 4000, 1024, 2048);
      require(w2 == 2048 && h2 == 2720, "3000x4000 VAE -> 2048x2720");
      const auto [w3, h3] = engine::size_short_edge(1500, 2000, 1024, 2048);
      require(w3 == 1504 && h3 == 1984, "1500x2000 VAE stays inside [1024, 2048] rounded to 32");
      const auto [w4, h4] = engine::size_short_edge(640, 480, 1024, 2048);
      require(w4 == 1376 && h4 == 1024, "640x480 upscaled to short edge 1024");

      engine::PackSettings ps;
      ps.is_image_model = true;
      ps.megapixels = 16.0;
      const std::vector<std::uint8_t> dummy_rgb(3 * 640 * 768, 0);
      tela_picture explicit_ref{dummy_rgb.data(), 640, 768, double(640 * 768) / (1024.0 * 1024.0)};
      tela_inputs in{};
      in.prompt = "edit";
      in.frames = 1;
      in.width = 1024;
      in.height = 1024;
      in.sheets = &explicit_ref;
      in.sheet_count = 1;
      const engine::Geometry g = engine::geometry(in, ps);
      require(g.sheets.size() == 1 && g.sheets[0].width == 640 && g.sheets[0].height == 768 &&
                  g.sheets[0].vision_width == 640 && g.sheets[0].vision_height == 768,
              "explicit --ref size override must be honored");
    }

    {
      const auto cfg = text_encoder::Config::qwen3vl_32b();
      const seppia::text::Tokenizer tok =
          text_encoder::load_tokenizer_dir(check::repo("native/assets/qwen2-tokenizer"),
                                           model::prompt_format::added_tokens());
      const text_encoder::Picture pic{nullptr, 512, 512, {}};
      const text_encoder::Tokens t_video = model::prompt_format::format_sheets(tok, pic, cfg);
      const text_encoder::Tokens t_image = model::prompt_format::format_sheets(tok, pic, cfg, "Picture %d: ");
      const std::vector<std::int32_t> want_video = tok.encode("<Picture 1>: ", true);
      const std::vector<std::int32_t> want_image = tok.encode("Picture 1: ", true);
      require(want_video != want_image, "video and image picture prefixes must tokenize differently");
      require(std::equal(want_video.begin(), want_video.end(), t_video.ids.begin()), "default prefix is <Picture 1>: ");
      require(std::equal(want_image.begin(), want_image.end(), t_image.ids.begin()), "H3-Image prefix is Picture 1: ");
    }

    {
      const check::ScratchDir tmp("img_vae_pref");
      fs::create_directories(tmp.dir / "vae");
      const auto touch = [](const fs::path& p) { check::write_text(p, ""); };
      touch(tmp.dir / "vae" / model::k_minimax_image_vae_file);
      require(model::find_default_image_vae(tmp.dir).filename() == model::k_minimax_image_vae_file,
              "falls back to official minimax_h3_image_vae_fp16 when ostris is absent");
      touch(tmp.dir / "vae" / model::k_ostris_image_vae_file);
      require(model::find_default_image_vae(tmp.dir).filename() == model::k_ostris_image_vae_file,
              "prefers ostris_h3_image_vae_fp16 over official minimax_h3_image_vae_fp16");
      model::Options o;
      o.models = tmp.dir;
      o.image_vae = "auto";
      (void)model::apply_head_defaults(o, make_pdd_head(6), false);
      require(o.image_vae.filename() == model::k_ostris_image_vae_file,
              "apply_head_defaults picks ostris_h3_image_vae_fp16 by default");
    }

    {
      const check::ScratchDir tmp("pdd_meta");
      const fs::path p = tmp.dir / "pdd_w4a4.safetensors";
      const std::vector<float> dummy = {1.f, 2.f, 3.f, 4.f};
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, dummy.size() * sizeof(float)},
      };
      const std::vector<std::pair<std::string, std::string>> meta = {
          {"format", "tela_w4a4_v1"}, {"self_contained", "true"}, {"config", k_h3_image_cfg},
      };
      SafetensorsStreamWriter writer(p, specs, meta);
      writer.write_host(dummy.data(), dummy.size() * sizeof(float));
      writer.finish();

      const Safetensors st(p);
      const auto it = st.metadata().find("config");
      require(it != st.metadata().end(), "exported W4A4 file must preserve __metadata__[\"config\"]");
      const model::PddConfig parsed = model::parse_pdd_config(it->second, 6 * model::video_in);
      require(parsed.steps == 6 && parsed.sigmas.size() == 7, "round-tripped config metadata parses identically");
    }

    {
      constexpr const char* k_omni_cfg = R"({"transformer": {"pdd_steps": 32}})";
      struct ParseCase { const char* cfg; std::int64_t v_rows; std::int64_t a_rows; int steps; int audio_steps; };
      for (const ParseCase& c : std::initializer_list<ParseCase>{
               {k_omni_cfg, 32 * model::video_in, 32 * model::audio_in, 32, 32},
               {"", 32 * model::video_in, 32 * model::audio_in, 32, 32},
               {k_omni_cfg, 32 * model::video_in, model::audio_in, 32, 1},
               {"", model::video_in, model::audio_in, 1, 1},
           }) {
        const model::PddConfig got = model::parse_pdd_config(c.cfg, c.v_rows, c.a_rows);
        require(got.steps == c.steps && got.audio_steps == c.audio_steps && got.sigmas.empty(), "Omni PDD config");
      }
      for (const auto& [cfg, v_rows, a_rows] : std::initializer_list<std::tuple<const char*, std::int64_t, std::int64_t>>{
               {k_omni_cfg, 32 * model::video_in, model::audio_in + 7},
               {k_omni_cfg, 32 * model::video_in, 6 * model::audio_in},
               {"", model::video_in, 32 * model::audio_in},
           }) {
        require(!check::error_of([&] { (void)model::parse_pdd_config(cfg, v_rows, a_rows); }).empty(),
                "invalid audio_out rows must throw");
      }

      const check::ScratchDir tmp("pdd_omni_st");
      const fs::path p = tmp.dir / "omni_32bin.safetensors";
      const std::size_t adaln_elems = std::size_t(model::curve_rows) * model::curve_dim;
      const std::vector<float> zeros(std::max(std::size_t(32) * model::video_in, adaln_elems), 0.f);
      const std::vector<TensorSpec> specs = {
          {"adaln_t_table", "F32", {model::curve_rows, model::curve_dim}, adaln_elems * sizeof(float)},
          {"audio_patch_proj.weight", "F32", {1}, sizeof(float)},
          {"final_layer.video_out.weight", "F32", {32 * model::video_in, 1}, std::size_t(32) * model::video_in * sizeof(float)},
          {"final_layer.audio_out.weight", "F32", {32 * model::audio_in, 1}, std::size_t(32) * model::audio_in * sizeof(float)},
      };
      const std::pair<std::string, std::string> meta[] = {{"config", k_omni_cfg}};
      SafetensorsStreamWriter writer(p, specs, meta);
      for (const TensorSpec& s : specs) writer.write_host(zeros.data(), s.bytes);
      writer.finish();
      const Safetensors st(p);
      lora::Stack empty_stack;
      Heap unused_heap;
      std::optional<Safetensors> no_overlay;
      const model::detail::Load l = model::detail::make_load(p, st, empty_stack, unused_heap, nullptr, {}, no_overlay);
      const model::PddConfig det = model::detail::detect_pdd_config(st, l);
      require(det.steps == 32 && det.audio_steps == 32 && det.sigmas.empty() && !model::detail::is_image_checkpoint(st, l),
              "detect_pdd_config reads 32-bin Omni video+audio heads and keeps video classification");
    }

    {
      const std::vector<float> gv32 = model::pdd_grid(32, model::shift_video);
      const std::vector<float> ga32 = model::pdd_grid(32, model::shift_audio);
      const std::vector<float> s8 = model::pdd_grid(8, model::shift_video);
      require(gv32.size() == 33 && ga32.size() == 33 && std::fabs(ga32.front() - 1.f) < 1e-6f && ga32.back() == 0.f,
              "32-bin PDD grid endpoints");
      for (std::size_t i = 1; i < ga32.size(); ++i) require(ga32[i] < ga32[i - 1], "audio grid strictly decreases");
      for (int step = 0; step < 8; ++step) {
        const model::PddBlend vb = model::plan_pdd_blend(gv32, 32, s8[step], s8[step + 1]);
        const model::PddBlend ab = model::plan_pdd_blend({}, 32, s8[step], s8[step + 1], model::shift_video, model::shift_audio);
        require(vb.start == step * 4 && vb.count == 4 && ab.start == step * 4 && ab.count == 4, "8-step covers 4 bins");
        const float dt_tot = ga32[ab.start] - ga32[ab.start + ab.count];
        float wsum = 0.f;
        for (int k = 0; k < ab.count; ++k) {
          require(std::fabs(ab.weights[k] - (ga32[ab.start + k] - ga32[ab.start + k + 1]) / dt_tot) < 1e-5f,
                  "audio blend weights follow shift_audio dt");
          wsum += ab.weights[k];
        }
        require(std::fabs(wsum - 1.f) < 1e-5f && std::fabs(ab.weights[0] - vb.weights[0]) > 1e-3f,
                "audio blend weights sum to 1 and diverge from shift_video");
      }
      for (int k = 0; k < 32; ++k) {
        const model::PddBlend ab = model::plan_pdd_blend({}, 32, gv32[k], gv32[k + 1], model::shift_video, model::shift_audio);
        require(ab.start == k && ab.count == 1 && std::fabs(ab.weights[0] - 1.f) < 1e-6f, "32-step selects audio bin 1:1");
      }
      const model::PddBlend unshifted = model::plan_pdd_blend({}, 32, s8[0], s8[1], model::shift_video, 0.f);
      const model::PddBlend video0 = model::plan_pdd_blend(gv32, 32, s8[0], s8[1]);
      const model::PddBlend explicit_shifted = model::plan_pdd_blend(gv32, 32, s8[0], s8[1], model::shift_video, model::shift_audio);
      const model::PddBlend audio0 = model::plan_pdd_blend({}, 32, s8[0], s8[1], model::shift_video, model::shift_audio);
      require(unshifted.start == video0.start && unshifted.count == video0.count &&
                  std::fabs(unshifted.weights[0] - video0.weights[0]) < 1e-6f &&
                  explicit_shifted.start == audio0.start && explicit_shifted.count == audio0.count &&
                  std::fabs(explicit_shifted.weights[0] - audio0.weights[0]) < 1e-5f,
              "unshifted and explicit-sigma shifted audio blends match");
    }

    {
      model::Options omni_opts;
      const model::StepHead omni32 = make_pdd_head(32);
      (void)model::apply_head_defaults(omni_opts, omni32, true);
      require(!omni_opts.pack.is_image_model && omni_opts.pack.audio_mode != engine::AudioMode::none &&
                  omni_opts.pack.sampler == model::Sampler::euler && omni_opts.sampler_name == "euler" &&
                  omni_opts.cfg_scale == 1.0f && omni_opts.pack.megapixels == 0.92,
              "Omni PDD defaults keep video/audio mode, 0.92 MP, euler, cfg=1");
      tela_inputs default_frames_in{};
      default_frames_in.prompt = "clip";
      require(engine::geometry(default_frames_in, omni_opts.pack).frames == 73,
              "Omni PDD with frames=0 keeps 73-frame video default");
      const std::vector<float> img_sigmas = {1.f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.f};
      model::Options img_opts;
      (void)model::apply_head_defaults(img_opts, make_pdd_head(6, img_sigmas), false);
      require(engine::geometry(default_frames_in, img_opts.pack).frames == 1,
              "image-only PDD with frames=0 still defaults to 1 frame");
      const std::vector<std::string_view> custom_omni_pairs = {"sampler=lcm", "cfg=2.5", "audio=none"};
      model::Options custom_omni = model::parse(custom_omni_pairs);
      (void)model::apply_head_defaults(custom_omni, omni32, true);
      require(custom_omni.pack.sampler == model::Sampler::lcm && custom_omni.cfg_scale == 2.5f &&
                  custom_omni.pack.audio_mode == engine::AudioMode::none,
              "explicit sampler/cfg/audio preserved on Omni");

      model::StepHead pdd_null_test = make_pdd_head(6, img_sigmas);
      const __nv_bfloat16 dummy_w{};
      const float dummy_b = 0.f;
      pdd_null_test.video_w = &dummy_w;
      pdd_null_test.video_b = &dummy_b;
      const model::StepInterval multi_bin{img_sigmas[0], img_sigmas[2], model::shift_video, model::shift_video};
      require(!check::error_of([&] {
        (void)model::select_head(pdd_null_test, false, multi_bin, model::HeadScratch{}, nullptr);
      }).empty(), "select_head must throw when dyn_w/dyn_b scratch is null on multi-bin PDD blend");
    }
  });
}
