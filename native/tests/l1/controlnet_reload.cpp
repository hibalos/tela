#include "common/gpu_support.h"
#include "common/controlnet_synth.h"
#include "core/check.h"
#include "tela/engine.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* k_controlnet = "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors";

int set_opts(tela_engine* engine, std::initializer_list<std::string> kvs) {
  std::vector<const char*> ptrs;
  for (const std::string& kv : kvs) ptrs.push_back(kv.c_str());
  return tela_set(engine, ptrs.data(), int(ptrs.size()));
}

std::size_t vram_used_bytes() {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return total_b - free_b;
}

std::string render_error(tela_engine* engine, const fs::path& missing_request) {
  const std::string request = missing_request.string();
  tela_inputs in{};
  in.request = request.c_str();
  tela_outputs out{};
  return tela_render(engine, &in, &out) ? std::string(tela_error(engine)) : std::string();
}

}  // namespace

int main() {
  return test_gpu::run("controlnet_reload", [] {
    const fs::path ckpt = check::checkpoint();
    const fs::path net = check::model(k_controlnet);
    check::ScratchDir scratch("controlnet_reload");
    const fs::path broken = test_controlnet::write_net(scratch.dir, "probe_ok_load_fails.safetensors", {});
    const fs::path missing = scratch.dir / "missing_request.safetensors";
    const fs::path control = scratch.dir / "control.png";
    std::ofstream(control) << "never decoded: no render runs";

    const std::string opt_ckpt = "checkpoint=" + ckpt.string();
    const std::string opt_net = "controlnet=" + net.string();
    const std::string opt_control = "control=" + control.string();

    const char* base_opts[] = {opt_ckpt.c_str(), "quant=dit=int8"};
    tela_engine* engine = tela_open(base_opts, 2);
    if (!engine) throw std::runtime_error(tela_error(nullptr));
    struct Guard {
      tela_engine* e;
      ~Guard() { tela_close(e); }
    } guard{engine};

    const std::size_t base_vram = vram_used_bytes();
    check::require(set_opts(engine, {opt_net, opt_control}) == 0,
                   std::string("loading ControlNet: ") + tela_error(engine));
    const std::size_t loaded_vram = vram_used_bytes();
    const double added_mib = double(loaded_vram > base_vram ? loaded_vram - base_vram : 0) / (1024.0 * 1024.0);
    std::printf("ControlNet loaded: +%.1f MiB VRAM\n", added_mib);
    check::require(added_mib > 2000.0, "loading INT8 ControlNet v2 must allocate > 2 GiB VRAM");
    check::require(render_error(engine, missing).find("no weights loaded") == std::string::npos,
                   "a configured engine with a ControlNet must be ready");

    check::require(set_opts(engine, {"controlnet=off", "control=off"}) == 0,
                   std::string("unloading ControlNet: ") + tela_error(engine));
    const std::size_t unloaded_vram = vram_used_bytes();
    const double leak_mib =
        double(unloaded_vram > base_vram ? unloaded_vram - base_vram : 0) / (1024.0 * 1024.0);
    std::printf("ControlNet unloaded: delta_vs_base=%.2f MiB VRAM\n", leak_mib);
    check::require(leak_mib <= 16.0, "unloading ControlNet via controlnet=off must free its VRAM heap cleanly");

    check::require(set_opts(engine, {opt_net, opt_control}) == 0,
                   std::string("re-attaching ControlNet: ") + tela_error(engine));
    check::require(set_opts(engine, {"controlnet=" + broken.string()}) == 1,
                   "a ControlNet that passes probe but fails to load must fail tela_set");
    const std::string after_fail = render_error(engine, missing);
    check::require(after_fail.find("no weights loaded") != std::string::npos,
                   "after a failed ControlNet reload the engine must not render (got \"" + after_fail + "\")");

    check::require(set_opts(engine, {opt_net}) == 0, std::string("reloading the good ControlNet: ") + tela_error(engine));
    check::require(render_error(engine, missing).find("no weights loaded") == std::string::npos,
                   "a successful ControlNet reload must make the engine ready again");
    std::printf("load/unload frees VRAM cleanly, failed reload clears readiness, good reload restores it\n");
  });
}
