#include "common/test_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;

engine::Options parse_opts(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

void test_engine_option_keys() {
  for (const char* k : {"reset", "preset", "checkpoint", "models", "text-encoder", "tokenizer", "act-scales",
                        "hessians", "capture-hessians", "lora", "format", "hadamard", "device", "encode-cache",
                        "preload-codecs", "vram-budget", "gpu-limit", "preview", "residency", "cfg", "prompt-neg",
                        "quant", "sampler", "steps", "megapixels", "cuda-graph"}) {
    require(engine::is_engine_option_key(k), std::string("expected engine key: ") + k);
  }
  for (const char* k : {"video-vae", "video-vae-decode", "image-vae", "audio-vae", "knots", "shift", "refmod",
                        "spark", "step-cache", "ref-cache", "dwd-adapter", "first-frame", "last-frame", "av-lambda",
                        "keep-int8-blocks", "foo"}) {
    require(!engine::is_engine_option_key(k), std::string("expected non-engine key: ") + k);
  }
}

void test_engine_parse_core_and_extra() {
  const engine::Options o = parse_opts({
      "checkpoint=model.safetensors",
      "device=2",
      "cfg=7.5",
      "prompt_neg=ugly",
      "sampler=Euler",
      "steps=12",
      "megapixels=1.5",
      "quant=dit=w4a8",
      "quant=attn=fp8",
      "quant=text=bf16",
      "quant=vae-video-enc=fp16",
      "lora=style.safetensors:0.7:branch",
      "lora=opsd.safetensors:0.5:ref",
      "video_vae=custom_vae.safetensors",
      "spark",
      "custom_flag=42",
  });
  require(o.checkpoint == "model.safetensors" && o.device == 2, "checkpoint and device");
  require(std::fabs(o.cfg_scale - 7.5f) < 1e-6f && o.has_explicit_cfg, "unclamped cfg=7.5");
  require(o.prompt_neg == "ugly" && o.sampler_name == "euler" && o.has_explicit_sampler, "prompt_neg and sampler");
  require(o.steps == 12 && std::fabs(o.megapixels - 1.5) < 1e-6 && o.has_explicit_megapixels, "steps and megapixels");
  require(o.overrides.weights == linear::Format::int4 && o.overrides.linear == linear::Path::w4a8, "quant=dit=w4a8");
  require(o.overrides.dense == attn::Path::mma_fp8 && o.overrides.sparse == attn::Path::mma_fp8, "quant=attn=fp8");
  require(o.text_quant == "bf16" && o.has_explicit_text_quant, "quant=text=bf16 string");
  require(o.loras.size() == 1 && o.loras[0].path == "style.safetensors" &&
              std::fabs(o.loras[0].strength - 0.7f) < 1e-6f && o.loras[0].apply == lora::Apply::branch,
          "branch lora parsed");

  const std::vector<std::string> expected_extra = {
      "quant=vae-video-enc=fp16",
      "lora=opsd.safetensors:0.5:ref",
      "video-vae=custom_vae.safetensors",
      "spark",
      "custom-flag=42",
  };
  require(o.extra == expected_extra, "non-engine options forwarded in order to opts.extra");

  const engine::Options cleared = parse_opts({"lora=none"}, o);
  const std::vector<std::string> expected_cleared_extra = {
      "quant=vae-video-enc=fp16",
      "video-vae=custom_vae.safetensors",
      "spark",
      "custom-flag=42",
  };
  require(cleared.loras.empty() && cleared.extra == expected_cleared_extra,
          "lora=none clears loras and strips prior lora=* entries in-place");
  require(parse_opts({"lora=none"}).extra.empty(), "standalone lora=none leaves opts.extra empty");

  const engine::Options reset = parse_opts({"reset=on", "cfg=1.0"}, o);
  require(reset.has_reset && reset.checkpoint.empty() && reset.extra.empty() && reset.loras.empty() &&
              reset.text_quant.empty() && !reset.has_explicit_text_quant &&
              std::fabs(reset.cfg_scale - 1.0f) < 1e-6f,
          "reset=on clears all prior state including extra");

  const engine::Options text_auto = parse_opts({"quant=text=auto"}, o);
  require(text_auto.text_quant == "auto" && !text_auto.has_explicit_text_quant, "quant=text=auto clears explicit flag");

  const fs::path preset_path = check::scratch("engine_switch_cpu_preset.txt");
  {
    std::ofstream f(preset_path);
    f << "# comment\ncheckpoint=from_preset.safetensors\ncfg=5.5\nknots=1,0.5,0\n";
  }
  const std::string preset_arg = "preset=" + preset_path.string();
  const engine::Options from_preset = parse_opts({preset_arg, "steps=8"});
  fs::remove(preset_path);
  require(from_preset.checkpoint == "from_preset.safetensors" && std::fabs(from_preset.cfg_scale - 5.5f) < 1e-6f &&
              from_preset.steps == 8 && from_preset.extra.size() == 1 && from_preset.extra[0] == "knots=1,0.5,0",
          "preset expands engine keys and forwards model keys to extra");

  require(!check::error_of([] { (void)parse_opts({"cfg=-0.1"}); }).empty(), "negative cfg rejected");
  require(!check::error_of([] { (void)parse_opts({"steps=0"}); }).empty(), "steps=0 rejected");
  require(!check::error_of([] { (void)parse_opts({"device=-1"}); }).empty(), "device=-1 rejected");
  require(!check::error_of([] { (void)parse_opts({"quant=dit=bogus"}); }).empty(), "bad quant=dit rejected");
}

}

int main() {
  return check::run("engine_switch_cpu", [] {
    test_engine_option_keys();
    test_engine_parse_core_and_extra();
  });
}
