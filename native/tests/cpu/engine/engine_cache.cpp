#include "common/bf16_support.h"
#include "engine/media.h"
#include "models/h3/cache.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"


#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>

using namespace tela;
namespace fs = std::filesystem;

namespace {

std::uint64_t hash_of(const void* data, std::size_t bytes, std::uint64_t h = 1469598103934665603ull) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

std::vector<float> values(std::size_t count, std::uint64_t seed) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint64_t z = seed + 0x9E3779B97F4A7C15ull * (i + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull, z = (z ^ (z >> 27)) * 0x94D049BB133111EBull, z ^= z >> 31;
    out[i] = float(z >> 40) * 0x1p-24f - 0.5f;
  }
  return out;
}

struct Counts {
  int prompt = 0, sheet = 0, guide = 0, sound = 0;
  bool is_guide_broken = false;
};

std::size_t picture_bytes(int w, int h) { return std::size_t(w) * h * 3; }

engine::Encoders stand_ins(Counts& counts) {
  engine::Encoders e;
  e.sheets = [&](const tela_inputs& in, const engine::Geometry& g) {
    ++counts.sheet;
    const std::vector<tela_picture> pics = engine::input_sheets(in);
    std::vector<engine::Sheet> out;
    out.reserve(pics.size());
    for (std::size_t i = 0; i < pics.size(); ++i) {
      const int h = g.sheets[i].height / 16, w = g.sheets[i].width / 16;
      out.push_back(engine::Sheet{values(std::size_t(24) * h * w, hash_of(pics[i].rgb, picture_bytes(pics[i].width, pics[i].height))), h, w});
    }
    return out;
  };
  e.guides = [&](const tela_inputs& in, const engine::Geometry& g) {
    ++counts.guide;
    if (counts.is_guide_broken) throw std::runtime_error("the guide encoder failed");
    const std::vector<tela_video> vids = engine::input_guides(in, g.audio_mode, g.is_guide0_prompt_only());
    std::vector<engine::Guide> out;
    out.reserve(g.guides.size());
    for (std::size_t i = 0; i < g.guides.size(); ++i) {
      const auto& gg = g.guides[i];
      const int t = engine::latent_frames(gg.frames), h = gg.height / 16, w = gg.width / 16;
      out.push_back(engine::Guide{values(std::size_t(24) * t * h * w,
                                         hash_of(vids[i].rgb, std::size_t(gg.frames) * picture_bytes(vids[i].width, vids[i].height))),
                                  t, h, w});
    }
    return out;
  };
  e.sound = [&](const tela_inputs& in, const engine::Geometry& g) {
    ++counts.sound;
    const std::vector<tela_video> vids = engine::input_guides(in, g.audio_mode, g.is_guide0_prompt_only());
    const std::vector<tela_audio_ref> sa_in = engine::standalone_audios(in, g.audio_mode, g.is_guide0_prompt_only());
    engine::Sound out;
    out.guide_refs.resize(g.guides.size());
    for (std::size_t i = 0; i < g.guides.size(); ++i) {
      if (g.guides[i].audio.reference_t > 0) {
        const std::uint64_t h =
            hash_of(vids[i].audio, std::size_t(g.guides[i].audio.cut) * std::max(1, vids[i].audio_channels) * sizeof(float));
        out.guide_refs[i] = {values(std::size_t(64) * g.guides[i].audio.reference_t, h), g.guides[i].audio.reference_t};
        if (g.guides.size() == 1 && g.standalone_audios.empty())
          out.target = {values(std::size_t(64) * g.audio_t, h + 1), g.audio_t};
      }
    }
    out.standalone_refs.resize(g.standalone_audios.size());
    for (std::size_t i = 0; i < g.standalone_audios.size(); ++i) {
      if (g.standalone_audios[i].reference_t > 0) {
        const std::uint64_t h = hash_of(
            sa_in[i].pcm, std::size_t(g.standalone_audios[i].cut) * std::max(1, sa_in[i].channels) * sizeof(float));
        out.standalone_refs[i] = {values(std::size_t(64) * g.standalone_audios[i].reference_t, h),
                                  g.standalone_audios[i].reference_t};
        if (g.standalone_audios.size() == 1) out.target = {values(std::size_t(64) * g.audio_t, h + 1), g.audio_t};
      }
    }
    return out;
  };
  e.prompt = [&](const tela_inputs& in, const engine::Geometry& g) {
    ++counts.prompt;
    std::uint64_t h = hash_of(in.prompt, std::strlen(in.prompt));
    for (const tela_picture& pic : engine::input_sheets(in)) h = hash_of(pic.rgb, picture_bytes(pic.width, pic.height), h);
    const std::vector<tela_video> vids = engine::input_guides(in, g.audio_mode, g.is_guide0_prompt_only());
    for (std::size_t i = 0; i < g.guides.size(); ++i)
      h = hash_of(vids[i].rgb, std::size_t(g.guides[i].frames) * picture_bytes(vids[i].width, vids[i].height), h);
    engine::Prompt p;
    const std::vector<float> v = values(std::size_t(40) * model::text_dim, h);
    for (float x : v) p.states.push_back(__nv_bfloat16(x));
    p.tags.assign(40, 1);
    return p;
  };
  return e;
}

std::string logged(const std::function<void()>& call) {
  return check::capture_stderr(check::scratch("cache.log"), call);
}

std::string bytes_of(const model::Request& request) {
  const fs::path file = check::scratch("cache.safetensors");
  engine::request::write(request, file);
  std::string bytes;
  {
    std::ifstream in(file, std::ios::binary);
    bytes.assign((std::istreambuf_iterator<char>(in)), {});
  }
  fs::remove(file);
  return bytes;
}

void expect_counts(const char* when, const Counts& got, int prompt, int sheet, int guide, int sound) {
  std::printf("%-34s encodes: prompt %d  sheet %d  guide %d  sound %d\n", when, got.prompt, got.sheet, got.guide, got.sound);
  check::require(got.prompt == prompt && got.sheet == sheet && got.guide == guide && got.sound == sound,
                 std::string(when) + ": expected encodes " + std::to_string(prompt) + "/" + std::to_string(sheet) + "/" + std::to_string(guide) + "/" + std::to_string(sound) + " (prompt/sheet/guide/sound)");
}

void expect_log(const std::string& log, const std::string& line) {
  std::printf("  log: %s", log.c_str());
  check::require(log == "cache " + line + "\n", "the log reads \"" + log + "\", expected \"cache " + line + "\"");
}

}  // namespace

int main() {
  return check::run("engine_cache", [] {
    {
      std::vector<std::uint8_t> kf_a(std::size_t(64) * 64 * 3, 10), kf_b(std::size_t(64) * 64 * 3, 200);
      tela_inputs kf_in{};
      kf_in.prompt = "fl2va cache";
      kf_in.width = 64, kf_in.height = 64, kf_in.frames = 5;
      engine::PackSettings kf_s;
      kf_s.audio_mode = engine::AudioMode::generate;
      engine::KeyframeInputs kfi{.first = {kf_a.data(), 64, 64, 0.0}, .last = {kf_b.data(), 64, 64, 0.0}};
      const engine::Geometry gk = engine::geometry(kf_in, kf_s, &kfi);

      int prompt_calls = 0, kf_calls = 0;
      engine::Encoders enc{};
      enc.prompt = [&](const tela_inputs&, const engine::Geometry&) {
        ++prompt_calls;
        engine::Prompt p;
        p.tags.assign(4, 1);
        p.states.resize(std::size_t(4) * model::text_dim);
        return p;
      };
      enc.keyframes = [&](const engine::KeyframeInputs&, const engine::Geometry& g) {
        ++kf_calls;
        const std::size_t n = std::size_t(24) * (g.height / 16) * (g.width / 16);
        return std::vector<engine::Keyframe>{{0, std::vector<float>(n, 1.f), 1, g.height / 16, g.width / 16},
                                             {g.frames - 1, std::vector<float>(n, 2.f), 1, g.height / 16, g.width / 16}};
      };
      engine::Cache kcache("fl2va-v1", std::move(enc));
      bool is_hit = false;
      std::string log = logged([&] { is_hit = kcache.refresh(kf_in, gk, false, &kfi).is_hit; });
      check::require(!is_hit && prompt_calls == 1 && kf_calls == 1, "FL2VA cold cache encodes prompt and keyframes");
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss keyframes=miss");

      log = logged([&] { is_hit = kcache.refresh(kf_in, gk, false, &kfi).is_hit; });
      check::require(is_hit && prompt_calls == 1 && kf_calls == 1, "FL2VA warm cache hits prompt and keyframes");
      expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit keyframes=hit");

      kf_b[100] ^= 1;
      log = logged([&] { is_hit = kcache.refresh(kf_in, gk, false, &kfi).is_hit; });
      check::require(!is_hit && prompt_calls == 2 && kf_calls == 2, "1-byte last_frame change busts prompt and keyframes");
      expect_log(log, "prompt=miss sheet=hit guide=hit sound=hit keyframes=miss");

      std::vector<std::uint8_t> rm_guide(std::size_t(5) * 64 * 64 * 3, 42), rm_sh(std::size_t(64) * 64 * 3, 99);
      tela_picture rm_pic{rm_sh.data(), 64, 64, 0.0};
      tela_inputs rm_in{};
      rm_in.prompt = "remake cache";
      rm_in.guide = rm_guide.data(), rm_in.guide_frames = 5, rm_in.guide_width = 64, rm_in.guide_height = 64, rm_in.guide_fps = 24.f;
      rm_in.sheets = &rm_pic, rm_in.sheet_count = 1;
      rm_in.width = 64, rm_in.height = 64, rm_in.frames = 5;
      engine::PackSettings rm_s;
      rm_s.is_remake = true, rm_s.pins = {0};
      const engine::Geometry g_rm = engine::geometry(rm_in, rm_s);
      int rm_p = 0, rm_sh_c = 0, rm_gd = 0, rm_sd = 0, rm_kf = 0;
      engine::Encoders rm_enc{};
      rm_enc.prompt = [&](const tela_inputs&, const engine::Geometry&) {
        ++rm_p;
        return engine::Prompt{std::vector<__nv_bfloat16>(std::size_t(4) * model::text_dim), std::vector<std::uint8_t>(4, 1)};
      };
      rm_enc.sheets = [&](const tela_inputs&, const engine::Geometry&) {
        ++rm_sh_c;
        return std::vector<engine::Sheet>{{std::vector<float>(24 * 16, 1.f), 4, 4}};
      };
      rm_enc.guides = [&](const tela_inputs&, const engine::Geometry&) {
        ++rm_gd;
        return std::vector<engine::Guide>{{std::vector<float>(24 * 2 * 16, 1.f), 2, 4, 4}};
      };
      rm_enc.sound = [&](const tela_inputs&, const engine::Geometry& g) {
        ++rm_sd;
        return engine::Sound{{}, {}, {std::vector<float>(std::size_t(64) * g.audio_t, 0.f), g.audio_t}};
      };
      rm_enc.keyframes = [&](const engine::KeyframeInputs&, const engine::Geometry&) {
        ++rm_kf;
        return std::vector<engine::Keyframe>{{0, std::vector<float>(24 * 16, 1.f), 1, 4, 4}};
      };
      engine::Cache rm_cache("remake-v1", std::move(rm_enc));
      log = logged([&] { is_hit = rm_cache.refresh(rm_in, g_rm, false, nullptr).is_hit; });
      check::require(!is_hit && rm_p == 1 && rm_sh_c == 1 && rm_gd == 1 && rm_sd == 1 && rm_kf == 1,
                     "remake cold cache encodes silent sound and pinned keyframes");
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss keyframes=miss");
      rm_sh[0] ^= 1;
      log = logged([&] { is_hit = rm_cache.refresh(rm_in, g_rm, false, nullptr).is_hit; });
      check::require(!is_hit && rm_p == 1 && rm_sh_c == 2 && rm_gd == 1 && rm_sd == 1 && rm_kf == 2,
                     "remake sheet edit busts sheet+keyframes while keeping text-only prompt cached");
      expect_log(log, "prompt=hit sheet=miss guide=hit sound=hit keyframes=miss");
      engine::Geometry g_non_rm = g_rm;
      g_non_rm.is_remake = false;
      log = logged([&] { is_hit = rm_cache.refresh(rm_in, g_non_rm, false, nullptr).is_hit; });
      check::require(!is_hit && rm_gd == 2, "toggling is_remake busts guide cache digest");

      std::vector<std::uint8_t> sh_a(std::size_t(64) * 64 * 3, 11), sh_b(std::size_t(64) * 64 * 3, 22);
      tela_picture two_pics[2] = {{sh_a.data(), 64, 64, 0.0}, {sh_b.data(), 64, 64, 0.0}};
      tela_inputs two_in = rm_in;
      two_in.sheets = two_pics, two_in.sheet_count = 2;
      engine::PackSettings two_s = rm_s;
      two_s.pins = {-1, 0};
      const engine::Geometry g_tail = engine::geometry(two_in, two_s);
      two_s.pins = {0, -1};
      const engine::Geometry g_head = engine::geometry(two_in, two_s);
      int two_kf = 0;
      engine::Encoders two_enc{};
      two_enc.prompt = [&](const tela_inputs&, const engine::Geometry&) {
        return engine::Prompt{std::vector<__nv_bfloat16>(std::size_t(4) * model::text_dim), std::vector<std::uint8_t>(4, 1)};
      };
      two_enc.sheets = [&](const tela_inputs&, const engine::Geometry&) {
        return std::vector<engine::Sheet>{{std::vector<float>(24 * 16, 1.f), 4, 4},
                                          {std::vector<float>(24 * 16, 2.f), 4, 4}};
      };
      two_enc.guides = [&](const tela_inputs&, const engine::Geometry&) {
        return std::vector<engine::Guide>{{std::vector<float>(24 * 2 * 16, 1.f), 2, 4, 4}};
      };
      two_enc.sound = [&](const tela_inputs&, const engine::Geometry& g) {
        return engine::Sound{{}, {}, {std::vector<float>(std::size_t(64) * g.audio_t, 0.f), g.audio_t}};
      };
      two_enc.keyframes = [&](const engine::KeyframeInputs&, const engine::Geometry&) {
        ++two_kf;
        return std::vector<engine::Keyframe>{{0, std::vector<float>(24 * 16, 1.f), 1, 4, 4}};
      };
      engine::Cache two_cache("partial-pins-v1", std::move(two_enc));
      log = logged([&] { is_hit = two_cache.refresh(two_in, g_tail, false, nullptr).is_hit; });
      check::require(!is_hit && two_kf == 1, "partial --pins cold cache encodes the one pinned sheet");
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss keyframes=miss");
      log = logged([&] { is_hit = two_cache.refresh(two_in, g_tail, false, nullptr).is_hit; });
      check::require(is_hit && two_kf == 1, "partial --pins warm cache hits");
      expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit keyframes=hit");
      log = logged([&] { is_hit = two_cache.refresh(two_in, g_head, false, nullptr).is_hit; });
      check::require(!is_hit && two_kf == 2,
                     "moving the pin to the other --ref busts keyframes even though both compact to pins={0}");
      expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit keyframes=miss");

      std::vector<std::uint8_t> ma_sh(std::size_t(64) * 64 * 3, 77);
      std::vector<float> a1(48000 * 2, 0.1f), a2(48000 * 2, 0.2f), a3(32000 * 2, 0.3f);
      const tela_audio_ref refs3[3] = {{a1.data(), 48000, 48000, 2}, {a2.data(), 48000, 48000, 2}, {a3.data(), 32000, 32000, 2}};
      const tela_audio_ref refs2_swap[2] = {refs3[1], refs3[0]};
      tela_inputs ma{};
      ma.sheet = ma_sh.data(), ma.sheet_width = 64, ma.sheet_height = 64, ma.prompt = "<Audio 1> <Audio 2>";
      ma.width = 128, ma.height = 128, ma.frames = 22, ma.audio_refs = refs3, ma.audio_ref_count = 2;
      engine::PackSettings ma_s;
      ma_s.audio_mode = engine::AudioMode::generate;
      const engine::Geometry gma2 = engine::geometry(ma, ma_s);

      Counts ac;
      engine::Cache acache("encoders-v1", stand_ins(ac));
      auto step = [&](const char* label, const tela_inputs& in, const engine::Geometry& g, int p, int s, int sd, const char* want_log) {
        log = logged([&] { is_hit = acache.refresh(in, g).is_hit; });
        expect_counts(label, ac, p, s, 0, sd);
        expect_log(log, want_log);
      };
      step("2-audio cold", ma, gma2, 1, 1, 1, "prompt=miss sheet=miss guide=miss sound=miss");
      step("2-audio warm", ma, gma2, 1, 1, 1, "prompt=hit sheet=hit guide=hit sound=hit");
      tela_inputs ma_swap = ma;
      ma_swap.audio_refs = refs2_swap;
      step("2-audio swapped", ma_swap, gma2, 1, 1, 2, "prompt=hit sheet=hit guide=hit sound=miss");
      a2[50] += 0.05f;
      step("2-audio ref2 edited", ma, gma2, 1, 1, 3, "prompt=hit sheet=hit guide=hit sound=miss");
      tela_inputs ma3 = ma;
      ma3.audio_ref_count = 3;
      step("2-audio -> 3-audio", ma3, engine::geometry(ma3, ma_s), 2, 1, 4, "prompt=miss sheet=hit guide=hit sound=miss");
    }

    {
      std::vector<std::uint8_t> aw_sh(std::size_t(64) * 64 * 3, 90), aw_gd(std::size_t(22) * 64 * 64 * 3, 40);
      tela_inputs aw_in{};
      aw_in.prompt = "auto-window test";
      aw_in.sheet = aw_sh.data(), aw_in.sheet_width = 64, aw_in.sheet_height = 64;
      aw_in.guide = aw_gd.data(), aw_in.guide_frames = 22, aw_in.guide_width = 64, aw_in.guide_height = 64, aw_in.guide_fps = 24.f;
      aw_in.width = 64, aw_in.height = 64, aw_in.frames = 22;
      engine::PackSettings aw_s;
      aw_s.audio_mode = engine::AudioMode::none;
      const engine::Geometry g_aw = engine::geometry(aw_in, aw_s);

      engine::PromptCacheKey cur{};
      Counts aw_counts;
      engine::Encoders aw_enc = stand_ins(aw_counts);
      auto base_prompt = std::move(aw_enc.prompt);
      aw_enc.prompt = [&](const tela_inputs& in, const engine::Geometry& gm) {
        engine::Prompt p = base_prompt(in, gm);
        p.guide_blocks = cur.prompt_frames;
        if (cur.capture_saliency) p.attn_l24 = {1.0f};
        if (cur.use_gazes) p.tags.push_back(0);
        return p;
      };
      engine::Cache aw_cache("encoders-v1", std::move(aw_enc));
      const engine::PromptCacheKey states[] = {
          {13, false, false}, {0, false, false}, {0, true, false}, {0, false, true},
          {0, true, true},    {21, false, false}, {13, true, false}, {13, false, true},
      };
      int want_prompts = 0;
      for (const engine::PromptCacheKey& st : states) {
        cur = st;
        const auto r1 = aw_cache.refresh(aw_in, g_aw, false, nullptr, st);
        ++want_prompts;
        check::require(!r1.is_hit && aw_counts.prompt == want_prompts && aw_counts.sheet == 1 && aw_counts.guide == 1 &&
                           r1.encoded.prompt.guide_blocks == st.prompt_frames &&
                           (!r1.encoded.prompt.attn_l24.empty()) == st.capture_saliency,
                       "changing prompt cache key must bust only prompt while keeping sheet/guide cached");
        const auto r2 = aw_cache.refresh(aw_in, g_aw, false, nullptr, st);
        check::require(r2.is_hit && aw_counts.prompt == want_prompts, "repeating identical prompt cache key must hit");
      }
    }

    const auto run_clip_suite = [](const engine::Clip& clip, const engine::Picture& sheet,
                                   const engine::PackSettings& settings) {
      const std::string prompt = "<Subject 1> is the woman of <Picture 1>.";

      tela_inputs a{};
      a.guide = clip.frames.data(), a.guide_frames = 73, a.guide_width = clip.width, a.guide_height = clip.height,
      a.guide_fps = 24.f;
      a.sheet = sheet.rgb.data(), a.sheet_width = sheet.width, a.sheet_height = sheet.height;
      a.prompt = prompt.c_str();
      a.audio = clip.audio.data(), a.audio_samples = clip.audio_samples, a.audio_rate = clip.audio_rate,
      a.audio_channels = 2;
      a.seed = 1001;
      tela_inputs b = a;
      b.guide = clip.frames.data() + picture_bytes(clip.width, clip.height);

      const engine::Geometry g = engine::geometry(a, settings);

      Counts batch;
      engine::Cache cache("encoders-v1", stand_ins(batch));
      const auto refresh = [&](const tela_inputs& in) { return cache.refresh(in, g); };
      bool is_hit = true;

      std::string log = logged([&] { is_hit = refresh(a).is_hit; });
      expect_counts("clip A, cold", batch, 1, 1, 1, 1);
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
      check::require(!is_hit, "a cold render reported a cache hit");

      log = logged([&] { is_hit = refresh(b).is_hit; });
      expect_counts("clip B, same sheet and sound", batch, 2, 1, 2, 1);
      expect_log(log, "prompt=miss sheet=hit guide=miss sound=hit");
      check::require(!is_hit, "a render with a new guide reported a full cache hit");
      const std::string batch_request = bytes_of(engine::pack(refresh(b).encoded, b, settings));
      expect_counts("clip B again (all cached)", batch, 2, 1, 2, 1);

      Counts alone;
      engine::Cache fresh("encoders-v1", stand_ins(alone));
      const std::string alone_request = bytes_of(engine::pack(fresh.refresh(b, g).encoded, b, settings));
      expect_counts("clip B alone, fresh engine", alone, 1, 1, 1, 1);
      check::require(batch_request == alone_request,
                     "the batch's request for clip B is not the one rendered alone, bit for bit");
      std::printf("clip B: the batch's request equals the one from a fresh engine (%zu bytes)\n", batch_request.size());

      log = logged([&] { is_hit = refresh(b).is_hit; });
      expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit");
      check::require(is_hit, "the same inputs again were not a full hit");

      tela_inputs seed = b;
      seed.seed = 1002;
      log = logged([&] { is_hit = refresh(seed).is_hit; });
      check::require(is_hit && batch.prompt == 2 && batch.guide == 2, "a new seed re-encoded something");
      tela_inputs text = b;
      const std::string other_prompt = prompt + " She waves.";
      text.prompt = other_prompt.c_str();
      log = logged([&] { refresh(text); });
      expect_counts("another prompt text", batch, 3, 1, 2, 1);
      expect_log(log, "prompt=miss sheet=hit guide=hit sound=hit");
      refresh(b);
      expect_counts("back to the first prompt", batch, 4, 1, 2, 1);
      log = logged([&] { refresh(a); });
      expect_counts("clip A after B (one slot per piece)", batch, 5, 1, 3, 1);
      expect_log(log, "prompt=miss sheet=hit guide=miss sound=hit");

      engine::Picture touched = sheet;
      touched.rgb[picture_bytes(sheet.width, sheet.height) / 2] ^= 1;
      tela_inputs one_byte = a;
      one_byte.sheet = touched.rgb.data();
      log = logged([&] { refresh(one_byte); });
      expect_counts("one sheet byte changed", batch, 6, 2, 3, 1);
      expect_log(log, "prompt=miss sheet=miss guide=hit sound=hit");

      engine::Cache other_encoders("encoders-v2", stand_ins(batch));
      log = logged([&] { is_hit = other_encoders.refresh(a, g).is_hit; });
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
      check::require(!is_hit, "encoders with another identity hit the cache");

      Counts flaky;
      engine::Cache survivor("encoders-v1", stand_ins(flaky));
      flaky.is_guide_broken = true;
      check::require(check::error_of([&] { survivor.refresh(a, g); }).find("guide encoder failed") != std::string::npos,
                     "the encoder's error was not passed on");
      flaky.is_guide_broken = false;
      survivor.refresh(a, g);
      expect_counts("after a failed guide encode", flaky, 1, 1, 2, 1);

      {
        engine::Picture sheet2 = sheet;
        sheet2.rgb[0] ^= 0x5A;
        tela_picture pics[2] = {
            {sheet.rgb.data(), sheet.width, sheet.height, 0.0},
            {sheet2.rgb.data(), sheet2.width, sheet2.height, 0.25},
        };
        tela_inputs m = a;
        m.sheets = pics, m.sheet_count = 2;
        const engine::Geometry gm = engine::geometry(m, settings);

        Counts mc;
        engine::Cache mcache("encoders-v1", stand_ins(mc));
        log = logged([&] { is_hit = mcache.refresh(m, gm).is_hit; });
        expect_counts("2-sheet cold", mc, 1, 1, 1, 1);
        expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
        check::require(!is_hit, "2-sheet cold must miss");

        log = logged([&] { is_hit = mcache.refresh(m, gm).is_hit; });
        expect_counts("2-sheet warm", mc, 1, 1, 1, 1);
        expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit");
        check::require(is_hit, "2-sheet repeat must hit");

        engine::Picture sheet2_mod = sheet2;
        sheet2_mod.rgb[picture_bytes(sheet2.width, sheet2.height) / 3] ^= 1;
        tela_picture pics_mod[2] = {pics[0], {sheet2_mod.rgb.data(), sheet2_mod.width, sheet2_mod.height, 0.25}};
        tela_inputs m_mod = m;
        m_mod.sheets = pics_mod;
        log = logged([&] { is_hit = mcache.refresh(m_mod, gm).is_hit; });
        expect_counts("2-sheet, sheet 2 byte changed", mc, 2, 2, 1, 1);
        expect_log(log, "prompt=miss sheet=miss guide=hit sound=hit");
        check::require(!is_hit, "sheet 2 change must bust cache");

        log = logged([&] { is_hit = mcache.refresh(m_mod, gm, true).is_hit; });
        expect_counts("2-sheet bypass (--encode-cache off)", mc, 3, 3, 2, 2);
        expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
        check::require(!is_hit, "bypass must report miss");
      }

      {
        std::vector<std::uint8_t> v1_rgb(std::size_t(22) * 64 * 64 * 3, 20), v2_rgb(std::size_t(22) * 64 * 64 * 3, 80);
        std::vector<float> v1_aud(std::size_t(44000) * 2, 0.1f), v2_aud(std::size_t(44000) * 2, 0.2f);
        tela_video vids[2] = {
            {v1_rgb.data(), 22, 64, 64, 24.f, 0.0, v1_aud.data(), 44000, 48000, 2},
            {v2_rgb.data(), 22, 64, 64, 24.f, 0.23, v2_aud.data(), 44000, 48000, 2},
        };
        tela_inputs mv{};
        mv.guides = vids, mv.guide_count = 2;
        mv.sheet = sheet.rgb.data(), mv.sheet_width = sheet.width, mv.sheet_height = sheet.height;
        mv.prompt = prompt.c_str();
        mv.width = 128, mv.height = 128, mv.frames = 22;
        engine::PackSettings mv_s = settings;
        mv_s.audio_mode = engine::AudioMode::generate;
        const engine::Geometry gmv = engine::geometry(mv, mv_s);

        Counts vc;
        engine::Cache vcache("encoders-v1", stand_ins(vc));
        log = logged([&] { is_hit = vcache.refresh(mv, gmv).is_hit; });
        expect_counts("2-video cold", vc, 1, 1, 1, 1);
        expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");

        log = logged([&] { is_hit = vcache.refresh(mv, gmv).is_hit; });
        expect_counts("2-video warm", vc, 1, 1, 1, 1);
        expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit");
        check::require(is_hit, "2-video repeat must hit");

        v2_rgb[v2_rgb.size() / 2] ^= 1;
        log = logged([&] { is_hit = vcache.refresh(mv, gmv).is_hit; });
        expect_counts("2-video, Video 2 pixel changed", vc, 2, 1, 2, 1);
        expect_log(log, "prompt=miss sheet=hit guide=miss sound=hit");
        check::require(!is_hit, "Video 2 pixel change must bust guide + prompt");

        v2_aud[100] += 0.05f;
        log = logged([&] { is_hit = vcache.refresh(mv, gmv).is_hit; });
        expect_counts("2-video, Video 2 audio changed", vc, 2, 1, 2, 2);
        expect_log(log, "prompt=hit sheet=hit guide=hit sound=miss");
        check::require(!is_hit, "Video 2 audio change must bust sound");
      }
    };

    {
      engine::Clip synth_clip;
      synth_clip.width = 64;
      synth_clip.height = 64;
      synth_clip.count = 74;
      synth_clip.fps = 24.f;
      const std::size_t frame_bytes = picture_bytes(synth_clip.width, synth_clip.height);
      synth_clip.frames.resize(std::size_t(synth_clip.count) * frame_bytes);
      for (int f = 0; f < synth_clip.count; ++f) {
        std::uint8_t* dst = synth_clip.frames.data() + std::size_t(f) * frame_bytes;
        for (std::size_t i = 0; i < frame_bytes; ++i)
          dst[i] = static_cast<std::uint8_t>((i * 29 + std::size_t(f) * 37 + 13) & 0xff);
      }
      synth_clip.audio_rate = 48000;
      synth_clip.audio_samples = 148480;
      synth_clip.audio.assign(std::size_t(synth_clip.audio_samples) * 2, 0.15f);

      engine::Picture synth_sheet;
      synth_sheet.width = 96;
      synth_sheet.height = 128;
      synth_sheet.rgb.resize(picture_bytes(synth_sheet.width, synth_sheet.height));
      for (std::size_t i = 0; i < synth_sheet.rgb.size(); ++i)
        synth_sheet.rgb[i] = static_cast<std::uint8_t>((i * 31 + 17) & 0xff);

      engine::PackSettings synth_settings;
      synth_settings.megapixels = 0.05;
      synth_settings.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};
      run_clip_suite(synth_clip, synth_sheet, synth_settings);
    }

    {
      std::vector<std::uint8_t> gd(std::size_t(22) * 64 * 64 * 3, 33);
      std::vector<float> pcm(48000 * 2, 0.2f);
      const tela_video plain_guide{gd.data(), 22, 64, 64, 24.f, 0.0, pcm.data(), 48000, 48000, 2, 0};
      tela_inputs in{};
      in.prompt = "prompt-only cache";
      in.guides = &plain_guide, in.guide_count = 1;
      in.width = 128, in.height = 128, in.frames = 22;
      engine::PackSettings settings;
      settings.audio_mode = engine::AudioMode::generate;
      const engine::Geometry g_plain = engine::geometry(in, settings);
      Counts counts;
      engine::Cache cache("prompt-only-v1", stand_ins(counts));
      bool is_hit = false;
      std::string log = logged([&] { is_hit = cache.refresh(in, g_plain).is_hit; });
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
      log = logged([&] { is_hit = cache.refresh(in, g_plain).is_hit; });
      expect_log(log, "prompt=hit sheet=hit guide=hit sound=hit");
      engine::PackSettings flipped_ps = settings;
      flipped_ps.prompt_refs.guides = {0};
      const engine::Geometry g_prompt = engine::geometry(in, flipped_ps);
      log = logged([&] { is_hit = cache.refresh(in, g_prompt).is_hit; });
      expect_log(log, "prompt=hit sheet=hit guide=miss sound=miss");
      expect_counts("prompt-only toggle", counts, 1, 0, 2, 1);

      Counts gaze_counts;
      engine::Cache gaze_cache("prompt-only-gaze-v1", stand_ins(gaze_counts));
      const engine::PromptCacheKey gaze_pk{0, true, false};
      log = logged([&] { (void)gaze_cache.refresh(in, g_plain, false, nullptr, gaze_pk); });
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss");
      log = logged([&] { (void)gaze_cache.refresh(in, g_prompt, false, nullptr, gaze_pk); });
      expect_log(log, "prompt=miss sheet=hit guide=miss sound=miss");
      expect_counts("gaze prompt-only toggle busts prompt", gaze_counts, 2, 0, 2, 1);

      std::vector<std::uint8_t> sh0(64 * 64 * 3, 12);
      std::vector<std::uint8_t> sh1(64 * 64 * 3, 77);
      const tela_picture pics[2] = {{sh0.data(), 64, 64, 0.0, 0}, {sh1.data(), 64, 64, 0.0, 0}};
      tela_inputs pin_in{};
      pin_in.prompt = "pinned unpinned toggle";
      pin_in.sheets = pics, pin_in.sheet_count = 2;
      pin_in.width = 128, pin_in.height = 128, pin_in.frames = 22;
      engine::PackSettings pin_ps;
      pin_ps.audio_mode = engine::AudioMode::generate;
      pin_ps.pins = {0, -1};
      engine::KeyframeInputs kf{};
      kf.pinned = {pics[0]};
      const engine::Geometry g_pin_plain = engine::geometry(pin_in, pin_ps, &kf);
      engine::PackSettings pin_prompt_ps = pin_ps;
      pin_prompt_ps.prompt_refs.sheets = {1};
      const engine::Geometry g_pin_prompt = engine::geometry(pin_in, pin_prompt_ps, &kf);
      Counts pin_counts;
      int kf_calls = 0;
      engine::Encoders pin_enc = stand_ins(pin_counts);
      pin_enc.keyframes = [&](const engine::KeyframeInputs&, const engine::Geometry& g) {
        ++kf_calls;
        const int h = g.height / 16, w = g.width / 16;
        return std::vector<engine::Keyframe>{{0, std::vector<float>(std::size_t(24) * h * w, 0.5f), 1, h, w}};
      };
      engine::Cache pin_cache("prompt-only-pin-v1", std::move(pin_enc));
      log = logged([&] { (void)pin_cache.refresh(pin_in, g_pin_plain, false, &kf); });
      expect_log(log, "prompt=miss sheet=miss guide=miss sound=miss keyframes=miss");
      log = logged([&] { (void)pin_cache.refresh(pin_in, g_pin_prompt, false, &kf); });
      expect_log(log, "prompt=hit sheet=miss guide=hit sound=hit keyframes=hit");
      expect_counts("unpinned sheet :prompt toggle", pin_counts, 1, 2, 0, 0);
      check::require(kf_calls == 1, "unpinned sheet :prompt toggle keeps keyframes cached");
    }

    {
      tela_inputs in{};
      in.prompt = "disk-hit avoids prepare eviction";
      in.width = 128, in.height = 128, in.frames = 1;
      engine::PackSettings ps;
      ps.audio_mode = engine::AudioMode::none;
      const engine::Geometry g = engine::geometry(in, ps);

      int probe_calls = 0, prepare_calls = 0, prompt_calls = 0;
      bool saw_need_prompt = false;
      engine::Encoders enc;
      enc.try_prompt_cache = [&](const tela_inputs&, const engine::Geometry&) -> std::optional<engine::Prompt> {
        ++probe_calls;
        engine::Prompt p;
        p.states.assign(std::size_t(4) * model::text_dim, __nv_bfloat16(0.5f));
        p.tags.assign(4, 1);
        return p;
      };
      enc.prepare = [&](const tela_inputs&, const engine::Geometry&, bool np, bool, bool, bool, bool) {
        ++prepare_calls;
        saw_need_prompt = saw_need_prompt || np;
      };
      enc.prompt = [&](const tela_inputs&, const engine::Geometry&) -> engine::Prompt {
        ++prompt_calls;
        throw std::runtime_error("prompt encoder must not run on disk cache hit");
      };
      engine::Cache disk_cache("disk-probe-v1", std::move(enc));
      const engine::Cache::Result r1 = disk_cache.refresh(in, g);
      check::require(r1.encoded.prompt.tags.size() == 4 && probe_calls == 1 && prepare_calls == 0 &&
                         !saw_need_prompt && prompt_calls == 0,
                     "prompt disk cache hit must bypass prepare/eviction and live encode");
      const engine::Cache::Result r2 = disk_cache.refresh(in, g);
      check::require(r2.is_hit && probe_calls == 1 && prepare_calls == 0 && prompt_calls == 0,
                     "second call must hit in-memory cache without re-probing disk");
    }

    {
      std::vector<std::uint8_t> sh(64 * 64 * 3, 21);
      std::vector<std::uint8_t> gd(std::size_t(5) * 64 * 64 * 3, 44);
      const tela_picture pic{sh.data(), 64, 64, 0.0, 0};
      const tela_video vid{gd.data(), 5, 64, 64, 24.f, 0.0, nullptr, 0, 0, 0, 0};
      tela_inputs in{};
      in.prompt = "order check";
      in.sheets = &pic, in.sheet_count = 1;
      in.guides = &vid, in.guide_count = 1;
      in.width = 128, in.height = 128, in.frames = 5;
      engine::PackSettings ps;
      ps.audio_mode = engine::AudioMode::none;
      engine::KeyframeInputs kf{};
      kf.first = pic;
      const engine::Geometry g = engine::geometry(in, ps, &kf);

      std::vector<std::string> order;
      Counts c;
      engine::Encoders enc = stand_ins(c);
      auto orig_sheets = enc.sheets;
      auto orig_guides = enc.guides;
      enc.sheets = [&, orig_sheets](const tela_inputs& i, const engine::Geometry& gm) {
        order.push_back("sheet");
        return orig_sheets(i, gm);
      };
      enc.keyframes = [&](const engine::KeyframeInputs&, const engine::Geometry& gm) {
        order.push_back("keyframes");
        return std::vector<engine::Keyframe>{{0, std::vector<float>(std::size_t(24) * (gm.height / 16) * (gm.width / 16), 0.f), 1, gm.height / 16, gm.width / 16}};
      };
      enc.guides = [&, orig_guides](const tela_inputs& i, const engine::Geometry& gm) {
        order.push_back("guide");
        return orig_guides(i, gm);
      };
      engine::Cache order_cache("order-v1", std::move(enc));
      (void)order_cache.refresh(in, g, false, &kf);
      check::require(order == std::vector<std::string>{"sheet", "keyframes", "guide"},
                     "single-frame keyframes must run right after sheet before multi-frame guide");
    }
  });
}
