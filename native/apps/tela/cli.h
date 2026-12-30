#pragma once

#include "engine/media.h"
#include "tela/engine.h"
#include "spec/render_spec.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {

inline std::string usage_text() {
  return
      "usage: tela render [-i|--input <path>] [--ref <path>[:<size>|:match|:max][:w<range>][:prompt] ...] [--refmod <name|path>[:strength[:copies]] ...] [--shots <@storyboard.json>]\n"
      "                   [--first-frame <path>] [--last-frame <path>] [--extend <path>[:<frames>][:at=<idx>][:head|:tail][:no-audio][:soft] ...] --prompt <text|@file> [--prompt-neg <text|@file>]\n"
      "                   [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n>] [--seed <n|-1>]\n"
      "                   [--sampler <lcm|euler|piflow|res_multistep|res_2s|er_sde|euler_ancestral|dpmpp_2m|dpmpp_2m_sde|dpmpp_3m_sde>] [--steps <n>] [--knots <csv>] [--cfg <float>] [--shift <vid/aud>]\n"
      "                   [--guidance off|linear|zero-star[:zero-init]|apg[:eta[:norm_thresh[:momentum]]]|tcfg|norm=<f>[:pre|:post],...] [--slg off|<blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]]\n"
      "                   [--spectral [off|on[:<delta>[:<min_scale>]|:<schedule>]|speed[:<delta>[:<min_scale>]|:<schedule>]]]\n"
      "                   [--audio forced|generate|none|<path>[:<start>-<end>]]\n"
      "                   [--lora none|file[:s[:fold|branch|ref]][:sigma=<lo>..<hi>][:blocks=<spec>]] [--dial none|<name|path>[:strength[:hold]] ...]\n"
      "                   [--quant <part>=<type> ...] [--text-encoder <file>] [--plato-key <path>] [--dwd-adapter <path>] [--image-vae auto|off|<path>]\n"
      "                   [--looped-adapter <path>] [--looped-pih3 <path>] [--looped-loops 0..4] [--looped-xsa on|off]\n"
      "                   [--looped-lora-scale <n>] [--looped-alpha-mult <n>] [--grain-stabilize 0..1]\n"
      "                   [--audio-tail off|carry_step1|v2a_fresh] [--audio-tail-steps <n>] [--audio-tail-solver euler|ab2]\n"
      "                   [--audio-tail-kv auto|gpu_bf16|gpu_int8|gpu_fp8|proxy_gpu_int8|cpu_int8|recompute] [--audio-tail-proxy-edge <px>]\n"
      "                   [--preset <name|path>] [--remake [on|off]] [--pins <\"\"|f0,none,...>] [--keyframe-until <0..1>]\n"
      "                   [--canvas <image|video|latent.safetensors>] [--mask <path>[:invert|:grow=<px>|:feather=<px>]] [--denoise <0..1>] [--diff-diffusion auto|on|off] [--facefix] [--dub <video>]\n"
      "                   [--controlnet <file>[:strength[:start[:end]]]] [--control <image|video>]\n"
      "                   [--cuda-graph off|on|auto] [--strict-fastpath [on|off]] [--swiglu-quant on|off] [--spark-reblock-reuse on|off] [--capture-hessians <dir>] [--save-request <path.safetensors>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>]\n"
      "                   [--upscaler <name|path|off>[:x<scale>][:vae=<path>][:quant=int8|bf16][:detail=<0..1>][:interval=<n>][:color-fix=lab|wavelet|adain|off][:batch=<4k+1>][:overlap=<n>][:tile=<px>][:tile-overlap=<px>][:noise=<f>][:seed=<n>]]\n"
      "                   [--latent-upscaler <name|path|none>[:<S1>+<S2>|:denoise=<d>][:split=<sigma>][:steps=<n>][:sampler=<name>][:size=<WxH>|:x<scale>][:spark-warmup=<0..1>]]\n"
      "                   [-o out.mp4|out.png|folder/] [--name <template>] [--metadata embed|sidecar|none] [--from <file.png|json|mp4|safetensors>] [--offline]\n"
      "       tela render --request request.safetensors -o latent.safetensors [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N|auto>] ...] -o <out.mp4|out.png|out.safetensors> [--overlap <auto|N>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>] [--models <dir>] [--device <n>] [--vram-budget <spec>] [--ram-budget <spec>] [--spill-dir <dir>] [--quant vae-video-dec=<type>]\n"
      "       tela refmod --ref <path>[:<size>|:match|:max] ... -o <name|path> [--name <label>] [--mask <path>] [--concept <type>] [--description <text>] [--retention <0..1|preset>] [--dtype f32|f16|bf16] [--models <dir>] [--device <n>]\n"
      "       tela serve [--models <dir>] [--checkpoint <file> | --preset <file>] [--port 8765 | --listen 127.0.0.1:8765] [--api-key <key> | --api-key-file <path>] [--start-free] [--idle-unload-seconds <n>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>] [--key value ...]\n"
      "       tela doctor [--json] [--device <n>] [--models <dir>]\n"
      "       tela quantize --in <checkpoint> -o <out.safetensors> [--format int4|nvfp4] [--act-scales <file>] [--hessians <dir>] [--hadamard none|16] [--av-lambda <f>] [--keep-int8-blocks <csv>] [--lora ...] [--models <dir>] [--device <n>]\n"
      "       tela pull <recipe> [--models <dir>] [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>] [--yes] [--offline]\n"
      "       tela pull --list\n"
      "       tela --version\n"
      "quant: repeatable --quant <part>=<type>:\n"
      "       dit=bf16|int8|w4a4|w4a8|nvfp4|nvfp4a8  (default: int8; w4a8 for INT4 ckpts; nvfp4 for NVFP4 ckpts)\n"
      "       attn=fp4|fp8|int8  attn-dense=f16|fp4|fp8|int8  attn-sparse=fp4|fp8|int8\n"
      "       vae-video-enc=int8|fp16  vae-video-dec=int8|int8:bf16|int4|fp16  text=auto|int8|int4|w4a8|w4a16|nvfp4|nvfp4a8|bf16  (default: auto)\n"
      "dial:  repeatable --dial <name|path>[:strength[:hold]] applies steering vectors (bare names search dials/ then loras/dials/;\n"
      "       :hold orthogonalizes other dials; --dial none clears; JSON accepts \"dial\" or \"dials\" array)\n"
      "ref:   --ref <path>[:<size>|:match|:max][:w<range>] (:match, the default for image refs, fits the generated\n"
      "       pixel area; :max caps an image ref's short edge at 2048 without upscaling; both are image-only)\n"
      "       :w<n>, :w<a>-<b>, or :w<a>,<b> scopes an image/video ref to 0-based windows\n"
      "       :prompt keeps a ref in the prompt encoder only, skipping VAE latents\n"
      "       --ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]] [--ref-mask <path|off>] [--ref-vlm-drop on|off] [--ref-cache off|auto|dna|dna:<steps>]\n"
      "       --refmod <name|path>[:strength[:copies]] (bare names search model roots; writes go to $TELA_MODELS/refmods/)\n"
      "vram:  --vram-budget <auto|3gb|4gb|6gb|8gb|12gb|16gb|24gb|<MiB>mb|<GiB>gb> [--ram-budget <auto|<GiB>gb|<MiB>mb>] [--spill-dir <dir>] [--gpu-limit <10..100[%]|off|auto>] [--qkv-chunk <auto|off|N>] [--preload-codecs on|off]\n"
      "       [--refiner-residency auto|host] (H3 only, host uses about 1.5 GiB of system RAM)\n"
      "       [--window-frames <0|n>] [--window-overlap <0|n>] [--window-rope local|global] [--window-blend auto|average|pin[:carry]|warmup[:steps[:carry]]] [--prefix-noise-aug <0..0.5>]\n"
      "output: omit -o (or pass a folder) to auto-name inside $TELA_OUTPUT_DIR (default: ~/tela-output/) using --name / $TELA_OUTPUT_NAME; never overwrites unless TELA_OVERWRITE=1\n"
      "speed: --spark [on|off] enables sparse attention; --spectral [off|on|speed] runs coarse-to-fine DCT diffusion (default off; on keeps refs full-res, speed also shrinks dense refs on coarse steps)\n"
      "       --step-cache <off|reuse|tea|taylor|reuse+tea|reuse+taylor|liteca> caches multi-step DiT work, default off; liteca accelerates >=10-step deterministic ODE schedules (e.g. --sampler euler) with zero extra knobs\n"
      "hud:   --preview <auto|on|off|linear|vae|path>[:fps=<N>] (default auto: live HUD on TTY; auto-downloads 9.9 MB taeh3_decoder_int8.safetensors or uses taeh3.safetensors / linear fallback)\n"
      "       --preview-scale <0.5..4> (default 1: scale live preview and final Kitty image)\n"
      "stop:  --stop-after-step <k> with -o <path.safetensors> saves step-k video/audio x0 + stepped audio_state; --stop-preview <path.mp4> also decodes that x0 into a confirm-pass preview\n"
      "env:   TELA_MODELS (primary/write root, default ~/.tela/models), COMFYUI_MODELS (read-only fallback, default ~/ComfyUI/models, set off to disable), HF_HUB_CACHE / HF_HOME (read-only HF cache fallback after ComfyUI, default ~/.cache/huggingface/hub, set off to disable), TELA_CACHE (default ~/.cache/tela), TELA_SPILL_DIR (default $TELA_CACHE/spill), TELA_OUTPUT_DIR (default ~/tela-output), TELA_OUTPUT_NAME, TELA_OVERWRITE, TELA_CRF (default 16), TELA_VIDEO_CODEC (default libx264), TELA_VIDEO_PRESET, TELA_FFMPEG, TELA_FFPROBE, TELA_VRAM_BUDGET, TELA_RAM_BUDGET, TELA_GPU_LIMIT, TELA_PRELOAD_CODECS, TELA_STRICT_FASTPATH, TELA_PREVIEW_PROTO, TELA_API_KEY, TELA_OFFLINE, HF_TOKEN, CIVITAI_TOKEN";
}

[[noreturn]] inline void usage(const std::string& problem) {
  throw std::runtime_error(problem + "\n" + usage_text());
}

template <class T>
T parse_flag_int(std::string_view flag, std::string_view value) {
  T out = 0;
  if (!read_integer(value, out))
    usage("--" + std::string(flag) + " must be a valid integer, got '" + std::string(value) + "'");
  return out;
}

inline float parse_flag_float(std::string_view flag, std::string_view value) {
  float out = 0.f;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    usage("--" + std::string(flag) + " must be a finite number, got '" + std::string(value) + "'");
  return out;
}

struct FlagCursor {
  const std::vector<std::string>& args;
  std::size_t i = 0;
  bool short_o = true;

  bool done() const { return i >= args.size(); }
  bool peek() const {
    return i < args.size() && !args[i].starts_with("--") && (!short_o || (args[i] != "-o" && args[i] != "-i"));
  }
  std::pair<std::string, std::optional<std::string>> next() {
    std::string raw = args[i++];
    if (short_o && raw == "-o") return {"output", std::nullopt};
    if (short_o && raw == "-i") return {"input", std::nullopt};
    if (!raw.starts_with("--") || raw.size() == 2) usage("unexpected " + raw);
    raw.erase(0, 2);
    if (const std::size_t eq = raw.find('='); eq != std::string::npos) return {raw.substr(0, eq), raw.substr(eq + 1)};
    return {std::move(raw), std::nullopt};
  }
  std::string need(std::string_view k, const std::optional<std::string>& eq) {
    if (eq) return *eq;
    if (!peek()) usage("missing value for --" + std::string(k));
    return args[i++];
  }
  std::string opt(const std::optional<std::string>& eq) { return eq ? *eq : (peek() ? args[i++] : std::string("on")); }
};

inline int requested_preview_mode(const std::vector<std::string>& options) {
  int mode = TELA_PREVIEW_AUTO;
  for (const std::string& o : options) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (k == "reset" && (!has_eq || v.empty() || ascii_lower(v) == "on" || v == "1" || ascii_lower(v) == "true")) {
      mode = TELA_PREVIEW_AUTO;
      continue;
    }
    if (k != "preview") continue;
    mode = static_cast<int>(engine::parse_preview_spec("preview", v).hud);
  }
  return mode;
}

inline void push_engine_opt(std::vector<std::string>& opts, std::string key, const std::string& value) {
  std::replace(key.begin(), key.end(), '_', '-');
  opts.push_back(key + "=" + value);
}

inline bool parse_video_encode_flag(std::string_view key, const std::optional<std::string>& eq, FlagCursor& cur,
                                    engine::VideoEncodeOptions& opt, VideoEncodeFlags& flags) {
  if (key == "crf") { opt.crf = parse_flag_int<int>(key, cur.need(key, eq)); flags.has_crf = true; return true; }
  if (key == "pix-fmt") { opt.pix_fmt = ascii_lower(cur.need(key, eq)); return true; }
  if (key == "video-codec") { opt.codec = ascii_lower(cur.need(key, eq)); flags.has_codec = true; return true; }
  if (key == "video-preset") { opt.preset = ascii_lower(cur.need(key, eq)); flags.has_preset = true; return true; }
  return false;
}

inline void resolve_video_encode(engine::VideoEncodeOptions& opt, const VideoEncodeFlags& flags) {
  try {
    if (!flags.has_crf) opt.crf = engine::default_video_crf();
    if (!flags.has_codec) opt.codec = engine::default_video_codec();
    if (!flags.has_preset) opt.preset = engine::default_video_preset();
    engine::validate_video_encode(opt);
  } catch (const std::exception& e) { usage(e.what()); }
}

namespace render { int run(const std::vector<std::string>& args); }
namespace decode {
struct ParsedArgs {
  engine::DecodeBuild build;
  std::optional<bool> offline;
};
ParsedArgs parse_args(const std::vector<std::string>& args);
int run(const std::vector<std::string>& args);
}
namespace quantize { int run(const std::vector<std::string>& args); }
namespace refmod { int run(const std::vector<std::string>& args); }
namespace http { int run(const std::vector<std::string>& args); }
namespace pull { int run(const std::vector<std::string>& args); }

}
