#include "common/gpu_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

fs::path repo_root() { return fs::path(__FILE__).parent_path() / "../../.."; }

fs::path find_models() {
  const fs::path p = check::models_dir();
  if (!p.empty() && fs::is_directory(p)) return p;
  throw check::Skip{"no ComfyUI models directory (set H3_MODELS)"};
}

fs::path find_input_video(const char* name) {
  const fs::path root = check::data("r3cap/crush-092mp").parent_path().parent_path();
  for (const char* sub : {"S1-01/input", "S2-04/input"}) {
    const fs::path p = root / sub / name;
    if (fs::exists(p)) return p;
  }
  throw check::Skip{std::string("missing input video ") + name};
}

std::string read_prompt(const fs::path& file) {
  std::ifstream in(file);
  check::require(bool(in), "missing " + file.string());
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

}  // namespace

int main() {
  return test_gpu::run("engine_render", [] {
    const fs::path models = find_models();
    const fs::path sheet_path = check::data("S1-01/input/sheet.png");
    const fs::path crush_video = find_input_video("crush-guide-3s.mp4");
    const fs::path aqm_video = find_input_video("aqm-guide-3s.mp4");
    const std::string crush_prompt = read_prompt(repo_root() / "eval/clips/crush-prompt.txt");
    const std::string aqm_prompt = read_prompt(repo_root() / "eval/clips/aqm-prompt.txt");

    const engine::Picture sheet_pic = engine::read_picture(sheet_path);
    const engine::Clip crush_clip = engine::read_clip(crush_video);
    const engine::Clip aqm_clip = engine::read_clip(aqm_video);

    tela_inputs in{};
    in.guide = crush_clip.frames.data(), in.guide_frames = crush_clip.count;
    in.guide_width = crush_clip.width, in.guide_height = crush_clip.height, in.guide_fps = 24.f;
    in.sheet = sheet_pic.rgb.data(), in.sheet_width = sheet_pic.width, in.sheet_height = sheet_pic.height;
    in.prompt = crush_prompt.c_str();
    in.audio = crush_clip.audio.data(), in.audio_samples = crush_clip.audio_samples;
    in.audio_rate = crush_clip.audio_rate, in.audio_channels = 2;
    in.seed = 1001;

    model::Options defaults;
    defaults.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    const engine::Geometry g = engine::geometry(in, defaults.pack);
    check::require(g.width == 736 && g.height == 1312 && g.frames == 73, "unexpected 0.92 MP crush geometry");

    const engine::CodecPaths paths{
        .text_encoder = models / "text_encoders" / defaults.text_encoder,
        .video_vae = models / "vae" / defaults.video_vae,
        .video_vae_decode = models / "vae" / defaults.video_vae_decode,
        .audio_vae = models / "vae" / defaults.audio_vae,
        .tokenizer = {},
        .models = models,
    };
    engine::Codecs codecs(paths);
    Arena arena;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    engine::Encoded enc;
    enc.prompt = codecs.encode_prompt(in, g, arena, stream, true);
    enc.sheet = codecs.encode_sheets(in, g, arena, stream).at(0);
    enc.guides = codecs.encode_guides(in, g, arena, stream);
    enc.sound = codecs.encode_sound(in, g, arena, stream);

    const Safetensors ref_sheet(check::data("r3cap/crush-092mp/sheet.safetensors"));
    const auto want_sheet = check::read<float>(ref_sheet, "Sheet.latent");
    check::require(enc.sheet.latent.size() == want_sheet.size(), "sheet latent size mismatch");
    const double sheet_err = check::rel_l2(enc.sheet.latent, want_sheet);
    std::printf("sheet rel_l2=%.4e (bar 5.0e-3)\n", sheet_err);
    check::require(sheet_err <= 5e-3, "sheet latent rel_l2 exceeded bar");

    const Safetensors ref_guide(check::data("r3cap/crush-092mp/guide.safetensors"));
    const auto want_guide = check::read<float>(ref_guide, "Guide.latent");
    check::require(enc.guides[0].latent.size() == want_guide.size(), "guide latent size mismatch");
    const double guide_err = check::rel_l2(enc.guides[0].latent, want_guide);
    std::printf("guide rel_l2=%.4e (bar 5.0e-3)\n", guide_err);
    check::require(guide_err <= 5e-3, "guide latent rel_l2 exceeded bar");

    const Safetensors aud_oracle(check::data("vae5/audio_oracle.safetensors"));
    const Safetensors aud_ref(check::data("vae5/audio_reference.safetensors"));
    const auto o_ref = check::read<double>(aud_oracle, "latent_ref");
    const auto o_tgt = check::read<double>(aud_oracle, "latent_tgt");
    const auto r_ref = check::read<float>(aud_ref, "latent_ref");
    const auto r_tgt = check::read<float>(aud_ref, "latent_tgt");
    const double err_aref = check::rel_l2(enc.sound.guide_refs[0].latent, o_ref);
    const double bar_aref = check::rel_l2(r_ref, o_ref);
    const double err_atgt = check::rel_l2(enc.sound.target.latent, o_tgt);
    const double bar_atgt = check::rel_l2(r_tgt, o_tgt);
    std::printf("sound ref=%.3e (bar %.3e) tgt=%.3e (bar %.3e)\n", err_aref, bar_aref, err_atgt, bar_atgt);
    check::require(err_aref <= bar_aref && err_atgt <= bar_atgt, "audio VAE latent exceeded reference error");

    check::require(enc.prompt.tags.size() == 2880 &&
                       enc.prompt.states.size() == 2880ull * text_encoder::Config::qwen3vl_32b().hidden,
                   "unexpected crush-092mp prompt shape: tags=" + std::to_string(enc.prompt.tags.size()));
    for (const __nv_bfloat16 v : enc.prompt.states) check::require(std::isfinite(float(v)), "non-finite prompt state");
    const fs::path data_root = check::data("r3cap/crush-092mp").parent_path().parent_path();
    const fs::path text_cap = data_root / "r3cap/crush-092mp/text.safetensors";
    const fs::path text_oracle = data_root / "R3-TE/oracle/crush-092mp.safetensors";
    if (fs::exists(text_cap) && fs::exists(text_oracle)) {
      const Safetensors td(text_cap), to(text_oracle);
      check::require(enc.prompt.tags == check::read<std::uint8_t>(td, "Prompt.tags"), "prompt tags mismatch vs R3-CAP");
      const auto want_states = check::read<float>(to, "final.oracle");
      const double te_err = check::rel_l2(enc.prompt.states, want_states);
      std::printf("prompt rel_l2=%.4e (bar 0.1456)\n", te_err);
      check::require(te_err <= 0.1456, "prompt states rel_l2 exceeded FP32 oracle bar");
    }

    tela_inputs in_aqm = in;
    in_aqm.guide = aqm_clip.frames.data(), in_aqm.guide_frames = aqm_clip.count;
    in_aqm.guide_width = aqm_clip.width, in_aqm.guide_height = aqm_clip.height;
    in_aqm.prompt = aqm_prompt.c_str();
    in_aqm.audio = aqm_clip.audio.data(), in_aqm.audio_samples = aqm_clip.audio_samples, in_aqm.audio_rate = aqm_clip.audio_rate;
    const engine::Geometry g_aqm = engine::geometry(in_aqm, defaults.pack);
    const engine::Prompt aqm_cached = codecs.encode_prompt(in_aqm, g_aqm, arena, stream, true);   // prefix=hit
    const engine::Prompt aqm_fresh = codecs.encode_prompt(in_aqm, g_aqm, arena, stream, false);   // prefix=miss
    check::require(aqm_cached.tags == aqm_fresh.tags && aqm_cached.states.size() == aqm_fresh.states.size() &&
                       std::memcmp(aqm_cached.states.data(), aqm_fresh.states.data(), aqm_cached.states.size() * 2) == 0,
                   "TE cached prefix produced different bits than fresh prefix");
    std::printf("prefix cache bit-identity: ok (%zu rows)\n", aqm_cached.tags.size());

    const model::Request req = engine::pack(enc, in, defaults.pack);
    check::require(req.video_t == 22 && req.video_h == 82 && req.video_w == 46, "packed request shape mismatch");

    const Safetensors ref_fin(check::data("r3cap/crush-092mp/final_latent.safetensors"));
    model::Result res;
    res.video = check::read<float>(ref_fin, "video");
    const std::size_t dec_bytes = codecs.decode_scratch_bytes(req.video_t, req.video_h, req.video_w);
    arena.resize(dec_bytes);
    const engine::Decoded dec = codecs.decode(res, req, in, g, arena, stream);
    check::require(dec.frame_count == 73 && dec.width == 736 && dec.height == 1312 &&
                       dec.frames.size() == 73ull * 1312 * 736 * 3,
                   "decoded video dimensions mismatch");
    std::uint64_t sum = 0;
    for (std::uint8_t px : dec.frames) sum += px;
    const double mean_px = double(sum) / double(dec.frames.size());
    std::printf("decoded 73x1312x736 mean_rgb=%.2f audio_samples=%zu rate=%d\n", mean_px, dec.audio.size() / 2,
                dec.audio_rate);
    check::require(mean_px > 5.0 && mean_px < 250.0, "decoded frames look blank/corrupted");
    check::require(dec.audio_rate == in.audio_rate && dec.audio.size() == std::size_t(g.guides[0].audio.cut) * 2 &&
                       std::memcmp(dec.audio.data(), in.audio, dec.audio.size() * sizeof(float)) == 0,
                   "audio passthrough did not match trimmed input audio bit-for-bit");

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
