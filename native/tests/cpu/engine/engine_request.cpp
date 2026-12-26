#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "models/h3/pipeline.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool same(const model::Request& a, const model::Request& b) {
  const auto& x = a.layout;
  const auto& y = b.layout;
  bool is_same = x.rows == y.rows && x.reusable_begin == y.reusable_begin && x.segments.size() == y.segments.size();
  for (std::size_t i = 0; is_same && i < x.segments.size(); ++i)
    is_same = x.segments[i].begin == y.segments[i].begin && x.segments[i].end == y.segments[i].end && x.segments[i].kind == y.segments[i].kind &&
              x.segments[i].t == y.segments[i].t && x.segments[i].h == y.segments[i].h && x.segments[i].w == y.segments[i].w;
  const auto steps_same = [](const auto& p, const auto& q) {
    bool is_equal = p.size() == q.size();
    for (std::size_t i = 0; is_equal && i < p.size(); ++i) is_equal = same(p[i], q[i]);
    return is_equal;
  };
  return is_same && same(x.positions, y.positions) && same(x.tags, y.tags) && same(x.engine_row, y.engine_row) && same(a.text, b.text) &&
         same(a.cond_video, b.cond_video) && same(a.cond_audio, b.cond_audio) && a.visual_aug == b.visual_aug && a.audio_aug == b.audio_aug &&
         same(a.video, b.video) && a.video_t == b.video_t && a.video_h == b.video_h && a.video_w == b.video_w && same(a.audio, b.audio) &&
         a.audio_t == b.audio_t && a.audio_scale == b.audio_scale && same(a.noise_video, b.noise_video) && same(a.noise_audio, b.noise_audio) &&
         same(a.clean_video, b.clean_video) && same(a.clean_audio, b.clean_audio) && same(a.mask_video, b.mask_video) &&
         same(a.mask_audio, b.mask_audio) && steps_same(a.step_noise_video, b.step_noise_video) && steps_same(a.step_noise_audio, b.step_noise_audio) &&
         same(a.sigmas, b.sigmas) && a.sampler == b.sampler && a.shift_video == b.shift_video && a.shift_audio == b.shift_audio;
}

bool is_tensor_same(const TensorView& a, const TensorView& b) {
  return a.dtype == b.dtype && a.shape == b.shape && a.bytes == b.bytes && (a.bytes == 0 || std::memcmp(a.data, b.data, a.bytes) == 0);
}

void write_variant(const Safetensors& original, const fs::path& out, const std::string& name, const std::optional<TensorView>& replacement = {}) {
  std::vector<std::pair<std::string, TensorView>> tensors;
  for (const std::string& n : original.names()) {
    if (n != name) tensors.emplace_back(n, original.at(n));
    else if (replacement) tensors.emplace_back(n, *replacement);
  }
  write_safetensors(out, tensors);
}

std::string error_after_path(const fs::path& file) {
  const std::string message = check::error_of([&] { engine::request::read(file); });
  check::require(!message.empty(), "read_request accepted " + file.string());
  return message;
}

void expect_read_error(const fs::path& file, const std::string& what, const std::vector<std::string>& parts) {
  const std::string message = error_after_path(file);
  for (const std::string& part : parts)
    check::require(message.find(part) != std::string::npos, what + ": expected the error to say \"" + part + "\", got \"" + message + "\"");
}

void check_round_trip(const fs::path& original_file, const fs::path& written_file, const model::Request& request) {
  engine::request::write(request, written_file);
  const Safetensors original(original_file), written(written_file);
  check::require(original.names().size() == written.names().size(), original_file.string() + ": the written file has another set of tensors");
  for (const std::string& name : original.names())
    check::require(is_tensor_same(original.at(name), written.at(name)), original_file.string() + ": tensor " + name + " differs after write");
  check::require(same(engine::request::read(written_file), request), original_file.string() + ": the fields differ after write → read");
}

}  // namespace

int main() {
  return check::run("engine_request", [] {
    check::ScratchDir scratch("engine_request");
    const fs::path written_file = scratch.dir / "request.safetensors";
    {
      const engine::OptionDef* def = engine::find_option("save-request", &models::h3::family());
      check::require(def != nullptr && def->kind == engine::OptionKind::host_path &&
                         def->http == engine::HttpPolicy::deny,
                     "save-request must be registered as host_path with HttpPolicy::deny");
      const std::string_view p_ok[] = {"save-request=/tmp/golden_req.safetensors"};
      const model::Options parsed = model::parse(engine::parse(p_ok));
      check::require(parsed.save_request == fs::path("/tmp/golden_req.safetensors"),
                     "save-request forwards through engine::parse -> model::parse");
      const std::string_view p_clear[] = {"save-request=/tmp/a.safetensors", "save-request=off"};
      check::require(model::parse(engine::parse(p_clear)).save_request.empty(),
                     "save-request=off clears save_request");
      const std::string_view p_none[] = {"save-request=/tmp/a.safetensors", "save-request=none"};
      check::require(model::parse(engine::parse(p_none)).save_request.empty(),
                     "save-request=none clears save_request");
      const std::string_view p_bad_ext[] = {"save-request=/tmp/not_st.bin"};
      check::require(check::error_of([&] { (void)model::parse(engine::parse(p_bad_ext)); }).find(".safetensors") !=
                         std::string::npos,
                     "save-request rejects non-.safetensors paths");
    }
    {
      constexpr int k_text = 12, k_w = 128, k_h = 128, k_lh = 8, k_lw = 8, k_f = 5;
      engine::PackSettings fl_s;
      fl_s.knots = {1.f, 0.5f, 0.f};
      fl_s.audio_mode = engine::AudioMode::generate;
      tela_inputs fl_in{};
      fl_in.width = k_w, fl_in.height = k_h, fl_in.frames = k_f, fl_in.seed = 7, fl_in.prompt = "fl2va req";
      engine::Encoded enc;
      enc.prompt.tags.assign(k_text, 1);
      enc.prompt.states.resize(std::size_t(k_text) * model::text_dim);
      for (std::size_t i = 0; i < enc.prompt.states.size(); ++i)
        enc.prompt.states[i] = __float2bfloat16_rn(float(int(i % 251) - 125) * 0.015625f);
      std::vector<float> z0(std::size_t(24) * k_lh * k_lw, 0.25f), z1(std::size_t(24) * k_lh * k_lw, -0.5f);
      for (const std::vector<engine::Keyframe>& kfs :
           {std::vector<engine::Keyframe>{{0, z0, 1, k_lh, k_lw}},
            std::vector<engine::Keyframe>{{4, z1, 1, k_lh, k_lw}},
            std::vector<engine::Keyframe>{{0, z0, 1, k_lh, k_lw}, {4, z1, 1, k_lh, k_lw}}}) {
        enc.keyframes = kfs;
        const model::Request fl_req = engine::pack(enc, fl_in, fl_s);
        engine::request::write(fl_req, written_file);
        const Safetensors dumped(written_file);
        check::require(dumped.at("text").dtype == Dtype::bf16 &&
                           dumped.at("text").shape == std::vector<std::int64_t>{k_text, model::text_dim},
                       "request::write preserves BF16 text tensor shape and dtype");
        check::require(same(engine::request::read(written_file), fl_req),
                       "FL2VA request with Kind::cond and non-zero BF16 text round-trips bit-for-bit");
      }
      fl_s.keyframe_until = 0.9f;
      enc.keyframes = {{0, z0, 1, k_lh, k_lw}};
      enc.prompt_neg.tags.assign(6, 1);
      enc.prompt_neg.states.resize(std::size_t(6) * model::text_dim);
      tela_inputs fl_cfg = fl_in;
      fl_cfg.cfg_scale = 2.0f;
      const model::Request kf_req = engine::pack(enc, fl_cfg, fl_s);
      engine::request::write(kf_req, written_file);
      const model::Request kf_back = engine::request::read(written_file);
      check::require(kf_back.keyframe_until == 0.9f && kf_back.cond_video_no_kf_rows == kf_req.cond_video_no_kf_rows &&
                         same(kf_back.layout_no_kf.positions, kf_req.layout_no_kf.positions) &&
                         same(kf_back.layout_uncond_no_kf.positions, kf_req.layout_uncond_no_kf.positions),
                     "layout_no_kf and layout_uncond_no_kf round-trip bit-for-bit");
      model::Request bad_neg = kf_req;
      bad_neg.cond_video_no_kf_rows = -1;
      check::require(check::error_of([&] { engine::request::write(bad_neg, written_file); }).find("cond_video_no_kf_rows") !=
                         std::string::npos,
                     "negative cond_video_no_kf_rows rejected");
      model::Request bad_oob = kf_req;
      bad_oob.cond_video_no_kf_rows = int(bad_oob.cond_video.size() / model::video_in) + 1;
      check::require(check::error_of([&] { engine::request::write(bad_oob, written_file); }).find("cond_video_no_kf_rows") !=
                         std::string::npos,
                     "out-of-bounds cond_video_no_kf_rows rejected");
      std::printf("fl2va & keyframe_until request: round-trip and cond_video_no_kf_rows bounds ok\n");
    }

    {
      float audio_dummy = 0.f;
      tela_inputs syn_in{};
      syn_in.guide_frames = 22, syn_in.guide_width = 64, syn_in.guide_height = 64, syn_in.guide_fps = 24.f;
      syn_in.sheet_width = 64, syn_in.sheet_height = 64;
      syn_in.width = 64, syn_in.height = 64, syn_in.frames = 22;
      syn_in.audio = &audio_dummy, syn_in.audio_samples = 48000, syn_in.audio_rate = 48000, syn_in.audio_channels = 2;
      syn_in.seed = 42;
      engine::PackSettings syn_s;
      syn_s.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};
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

      const model::Request syn_req = engine::pack(syn_enc, syn_in, syn_s);
      const fs::path base_file = scratch.dir / "synth_base.safetensors";
      engine::request::write(syn_req, base_file);
      check_round_trip(base_file, written_file, engine::request::read(base_file));

      model::Request unmasked = syn_req;
      unmasked.mask_video.clear();
      engine::request::write(unmasked, written_file);
      check::require(same(engine::request::read(written_file), unmasked), "empty mask_video round-trips as empty");

      model::Request controlled = syn_req;
      controlled.control_latent.assign(controlled.video.size(), 0.25f);
      controlled.control = {.strength = 1.5f, .start = 0.1f, .end = 0.75f};
      engine::request::write(controlled, written_file);
      const model::Request controlled_back = engine::request::read(written_file);
      check::require(same(controlled_back, controlled) && controlled_back.control_latent == controlled.control_latent &&
                         controlled_back.control == controlled.control,
                     "control_latent and its schedule round-trip");
      model::Request guided = syn_req;
      guided.guidance.mode = model::CfgMode::apg;
      guided.guidance.apg_eta = 0.5f;
      guided.guidance.apg_norm_threshold = 3.f;
      guided.guidance.apg_momentum = -0.25f;
      guided.guidance.tcfg = true;
      guided.guidance.cfg_norm_strength = 0.8f;
      guided.guidance.cfg_norm_pre = true;
      guided.guidance.slg_block_mask = (1ULL << 0) | (1ULL << 25) | (1ULL << 31) | (1ULL << 49);
      guided.guidance.slg_scale = 2.5f;
      guided.guidance.slg_start = 0.05f;
      guided.guidance.slg_end = 0.25f;
      guided.guidance.slg_rescale = 0.6f;
      engine::request::write(guided, written_file);
      const model::GuidanceConfig guided_back = engine::request::read(written_file).guidance;
      check::require(guided_back == guided.guidance,
                     "the composable guidance stack round-trips through the packed request");
      check::require(guided_back.slg_block_mask == guided.guidance.slg_block_mask,
                     "every SLG block bit survives the packed request (0, 25, 31, 49)");

      model::Request short_control = controlled;
      short_control.control_latent.pop_back();
      check::require(check::error_of([&] { engine::request::write(short_control, written_file); }).find("control_latent") !=
                         std::string::npos,
                     "a control_latent that does not match the video latent is rejected");

      {
        engine::Encoded kf_enc = syn_enc;
        engine::PackSettings kf_s = syn_s;
        kf_s.keyframe_until = 0.5f;
        engine::Keyframe kf{};
        kf.frame_index = 0;
        kf.t = engine::latent_frames(5);
        kf.h = syn_g.height / 16;
        kf.w = syn_g.width / 16;
        kf.latent.assign(std::size_t(24) * kf.t * kf.h * kf.w, 0.2f);
        kf.audio_t = 8;
        kf.audio_latent.assign(std::size_t(64) * 8, 0.15f);
        kf_enc.keyframes = {kf};
        const model::Request kf_req = engine::pack(kf_enc, syn_in, kf_s);
        check::require(kf_req.cond_audio_no_kf_rows == 16, "packed cond_audio_no_kf_rows == 2 * audio_t");
        const fs::path kf_file = scratch.dir / "kf_audio_roundtrip.safetensors";
        engine::request::write(kf_req, kf_file);
        const model::Request kf_back = engine::request::read(kf_file);
        check::require(kf_back.cond_audio_no_kf_rows == kf_req.cond_audio_no_kf_rows && same(kf_back, kf_req),
                       "cond_audio_no_kf_rows round-trips cleanly");
        model::Request bad_kf_a = kf_req;
        bad_kf_a.cond_audio_no_kf_rows += 2;
        check::require(check::error_of([&] { engine::request::write(bad_kf_a, kf_file); }).find("cond_audio_no_kf_rows") !=
                           std::string::npos,
                       "mismatched cond_audio_no_kf_rows is rejected");
      }

      const Safetensors original(base_file);
      for (const std::string& name : original.names()) {
        if (name == "mask_video" || name == "mask_audio" || name == "guidance" || name == "guidance_slg_mask") continue;
        write_variant(original, written_file, name);
        const std::string message = error_after_path(written_file).substr(written_file.string().size());
        check::require(message.find(name) != std::string::npos,
                       "missing " + name + ": the error should name it, got \"" + message + "\"");
      }

      for (const char* name : {"step_noise_video", "step_noise_audio"}) {
        const TensorView& stack = original.at(name);
        std::vector<float> four(stack.bytes / sizeof(float) / 5 * 4);
        std::memcpy(four.data(), stack.data, four.size() * sizeof(float));
        std::vector<std::int64_t> shape = stack.shape;
        shape[0] = 4;
        write_variant(original, written_file, name,
                      TensorView{Dtype::f32, shape, reinterpret_cast<const std::byte*>(four.data()),
                                 four.size() * sizeof(float)});
        expect_read_error(written_file, std::string("4 noises in ") + name, {name, "has 4 noises", "needs 5"});
      }

      std::vector<float> short_guidance(11, 0.f);
      write_variant(original, written_file, "guidance",
                    TensorView{Dtype::f32, {11}, reinterpret_cast<const std::byte*>(short_guidance.data()),
                               11 * sizeof(float)});
      expect_read_error(written_file, "an 11-float guidance block", {"guidance", "expected [12]"});

      std::vector<float> nan_guidance(12, 0.f);
      nan_guidance[2] = std::numeric_limits<float>::quiet_NaN();
      write_variant(original, written_file, "guidance",
                    TensorView{Dtype::f32, {12}, reinterpret_cast<const std::byte*>(nan_guidance.data()),
                               12 * sizeof(float)});
      expect_read_error(written_file, "a NaN guidance field", {"guidance", "non-finite"});

      for (const float bad_mode : {1e20f, 1.5f}) {
        std::vector<float> bad_guidance(12, 0.f);
        bad_guidance[0] = bad_mode;
        write_variant(original, written_file, "guidance",
                      TensorView{Dtype::f32, {12}, reinterpret_cast<const std::byte*>(bad_guidance.data()),
                                 12 * sizeof(float)});
        expect_read_error(written_file, "an invalid CfgMode guidance field", {"guidance", "CfgMode"});
      }

      const std::int64_t past_last_block = std::int64_t(1) << model::block_count;
      write_variant(original, written_file, "guidance_slg_mask",
                    TensorView{Dtype::i64, {}, reinterpret_cast<const std::byte*>(&past_last_block), sizeof(std::int64_t)});
      expect_read_error(written_file, "an SLG mask past the last block", {"guidance_slg_mask", "past"});

      model::Request bad_mask = syn_req;
      bad_mask.guidance.slg_block_mask = std::uint64_t(1) << model::block_count;
      check::require(check::error_of([&] { engine::request::write(bad_mask, written_file); }).find("slg_block_mask") !=
                         std::string::npos,
                     "writing an SLG mask past the last block is rejected");
      std::vector<float> sigmas = syn_req.sigmas;
      sigmas.push_back(0.f);
      write_variant(original, written_file, "sigmas",
                    TensorView{Dtype::f32, {8}, reinterpret_cast<const std::byte*>(sigmas.data()),
                               sigmas.size() * sizeof(float)});
      expect_read_error(written_file, "7 steps", {"step_noise_video", "needs 6"});
      const std::string ddim = "ddim";
      write_variant(original, written_file, "sampler",
                    TensorView{Dtype::u8, {4}, reinterpret_cast<const std::byte*>(ddim.data()), 4});
      expect_read_error(written_file, "unknown sampler", {"sampler=ddim"});

      const int short_at = syn_req.audio_t - 1;
      std::vector<float> short_audio(syn_req.noise_audio.begin(), syn_req.noise_audio.end() - 64);
      write_variant(original, written_file, "noise_audio",
                    TensorView{Dtype::f32, {32, 2, short_at},
                               reinterpret_cast<const std::byte*>(short_audio.data()),
                               short_audio.size() * sizeof(float)});
      expect_read_error(written_file, "short noise_audio",
                        {"noise_audio", "shape [32, 2, " + std::to_string(short_at) + "]"});

      model::Request broken = syn_req;
      broken.step_noise_audio.pop_back();
      check::require(check::error_of([&] { engine::request::write(broken, written_file); }).find("step_noise_audio") !=
                         std::string::npos,
                     "write names step_noise_audio when its count is wrong");
      broken = syn_req;
      broken.noise_video.pop_back();
      check::require(check::error_of([&] { engine::request::write(broken, written_file); }).find("noise_video") !=
                         std::string::npos,
                     "write names noise_video when its size is wrong");
      broken = syn_req;
      broken.layout.engine_row.pop_back();
      check::require(!check::error_of([&] { engine::request::write(broken, written_file); }).empty(),
                     "write refuses a layout without its engine rows");
    }
  });
}
