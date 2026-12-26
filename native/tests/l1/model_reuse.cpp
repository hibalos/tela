#include "common/gpu_support.h"
#include "core/safetensors.h"
#include "models/h3/request.h"
#include "tela/engine.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

struct RenderOut {
  std::vector<float> latent;
  double sample_ms = 0;
};

RenderOut render_request(tela_engine* engine, const fs::path& req) {
  tela_inputs in{};
  const std::string p = req.string();
  in.request = p.c_str();
  tela_outputs out{};
  if (tela_render(engine, &in, &out)) throw std::runtime_error(tela_error(engine));
  return {{out.latent, out.latent + out.latent_floats}, out.sample_ms};
}

void set_opts(tela_engine* engine, std::initializer_list<const char*> kvs) {
  std::vector<const char*> ptrs(kvs.begin(), kvs.end());
  if (tela_set(engine, ptrs.data(), int(ptrs.size()))) throw std::runtime_error(tela_error(engine));
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("model_reuse", [&] {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    const fs::path ckpt = check::checkpoint();
    const fs::path models = ckpt.parent_path().parent_path();
    const fs::path req_path = check::data("p01/crush-05mp/request.safetensors");
    const fs::path preset = fs::path(__FILE__).parent_path().parent_path().parent_path() / "presets/default.txt";
    check::require(fs::exists(preset), "missing preset " + preset.string());

    const std::string opt_models = "models=" + models.string();
    const std::string opt_preset = "preset=" + preset.string();
    const char* opts[] = {opt_models.c_str(), opt_preset.c_str(), "quant=dit=int8", "step-cache=off"};
    tela_engine* engine = tela_open(opts, 4);
    if (!engine) throw std::runtime_error(tela_error(nullptr));
    struct Guard {
      tela_engine* e;
      ~Guard() { tela_close(e); }
    } guard{engine};

    model::Request anchor_req = engine::request::read(req_path);
    anchor_req.sigmas = {anchor_req.sigmas[0], 0.f};
    anchor_req.step_noise_video.clear();
    anchor_req.step_noise_audio.clear();
    const fs::path anchor_path = check::scratch("reuse-anchor-step0.safetensors");
    struct Remove {
      fs::path p;
      ~Remove() { std::error_code ig; fs::remove(p, ig); }
    } rm{anchor_path};
    engine::request::write(anchor_req, anchor_path);

    const RenderOut anchor_off = render_request(engine, anchor_path);
    const RenderOut full_off = render_request(engine, req_path);

    set_opts(engine, {"reuse=on"});
    const RenderOut anchor_on = render_request(engine, anchor_path);
    check::require(anchor_off.latent.size() == anchor_on.latent.size() &&
                       std::memcmp(anchor_off.latent.data(), anchor_on.latent.data(), anchor_off.latent.size() * sizeof(float)) == 0,
                   "anchor step 0 with reuse=on is not bit-identical to reuse=off");

    const RenderOut full_on = render_request(engine, req_path);
    const double eng_vs_base = check::rel_l2(full_on.latent, full_off.latent);
    std::printf("model_reuse: anchor step 0 bit-identical=true, rel_l2(reuse_flat30, base)=%.4f (%.0f vs %.0f ms)\n",
                eng_vs_base, full_on.sample_ms, full_off.sample_ms);
    check::require(eng_vs_base >= 0.18 && eng_vs_base <= 0.32,
                   "rel_l2(engine_reuse, engine_base)=" + std::to_string(eng_vs_base) + " outside [0.18, 0.32]");

    const fs::path data_root = check::data_root();
    const fs::path lab_reuse_path = data_root / "S1-04/server/out/s104/h3-crush-s1001-reuse0-b029_00001_.latent";
    const fs::path lab_base_path = data_root / "S1-04/server/out/s104/h3-crush-s1001-base_00001_.latent";
    if (!data_root.empty() && fs::exists(lab_reuse_path) && fs::exists(lab_base_path)) {
      const std::vector<float> lab_reuse = check::read<float>(Safetensors(lab_reuse_path), "latent_tensor");
      const std::vector<float> lab_base = check::read<float>(Safetensors(lab_base_path), "latent_tensor");
      const double eng_vs_lab = check::rel_l2(full_on.latent, lab_reuse);
      const double eng_vs_lab_base = check::rel_l2(full_on.latent, lab_base);
      const double base_vs_lab_base = check::rel_l2(full_off.latent, lab_base);
      const double lab_vs_base = check::rel_l2(lab_reuse, lab_base);
      std::printf("model_reuse: rel_l2(engine_reuse, lab_reuse)=%.4f, rel_l2(engine_base, lab_base)=%.4f, "
                  "rel_l2(engine_reuse, lab_base)=%.4f, rel_l2(lab_reuse, lab_base)=%.4f\n",
                  eng_vs_lab, base_vs_lab_base, eng_vs_lab_base, lab_vs_base);
      check::require(eng_vs_lab <= 0.19 && eng_vs_lab < lab_vs_base && eng_vs_lab < eng_vs_lab_base,
                     "rel_l2(engine_reuse, lab_reuse)=" + std::to_string(eng_vs_lab) +
                         " failed closeness bar (<=0.19 and < lab_vs_base " + std::to_string(lab_vs_base) + ")");
    }

    set_opts(engine, {"step-cache=off", "step-cache=reuse"});
    const RenderOut anchor_adapt = render_request(engine, anchor_path);
    check::require(anchor_off.latent.size() == anchor_adapt.latent.size() &&
                       std::memcmp(anchor_off.latent.data(), anchor_adapt.latent.data(), anchor_off.latent.size() * sizeof(float)) == 0,
                   "anchor step 0 with step-cache=reuse (adaptive) is not bit-identical to off");
    const RenderOut full_adapt = render_request(engine, req_path);
    const double adapt_vs_base = check::rel_l2(full_adapt.latent, full_off.latent);
    std::printf("model_reuse: step-cache=reuse(adaptive) rel_l2=%.4f (%.0f ms)\n", adapt_vs_base, full_adapt.sample_ms);
    check::require(adapt_vs_base >= 0.15 && adapt_vs_base <= 0.32,
                   "rel_l2(adaptive_reuse, base)=" + std::to_string(adapt_vs_base) + " outside [0.15, 0.32]");

    set_opts(engine, {"step-cache=off", "step-cache=tea"});
    const RenderOut full_tea = render_request(engine, req_path);
    const double tea_vs_base = check::rel_l2(full_tea.latent, full_off.latent);

    set_opts(engine, {"step-cache=off", "step-cache=taylor", "step-cache-alpha=0"});
    const RenderOut full_taylor0 = render_request(engine, req_path);
    check::require(full_tea.latent.size() == full_taylor0.latent.size() &&
                       std::memcmp(full_tea.latent.data(), full_taylor0.latent.data(), full_tea.latent.size() * sizeof(float)) == 0,
                   "step-cache=taylor(alpha=0) must be bit-identical to step-cache=tea when both skip step 4");

    set_opts(engine, {"step-cache=off", "step-cache=taylor", "step-cache-alpha=-0.15"});
    const RenderOut full_taylor = render_request(engine, req_path);
    const double taylor_vs_base = check::rel_l2(full_taylor.latent, full_off.latent);
    const double taylor_vs_tea = check::rel_l2(full_taylor.latent, full_tea.latent);

    set_opts(engine, {"step-cache=off", "step-cache=taylor", "step-cache-alpha=1.0"});
    const RenderOut full_taylor_pos = render_request(engine, req_path);
    const double taylor_pos_vs_base = check::rel_l2(full_taylor_pos.latent, full_off.latent);

    std::printf("model_reuse: tea=%.4f (%.0f ms), taylor(-0.15)=%.4f (%.0f ms, vs_tea=%.4f), taylor(+1.0)=%.4f (%.0f ms)\n",
                tea_vs_base, full_tea.sample_ms, taylor_vs_base, full_taylor.sample_ms, taylor_vs_tea,
                taylor_pos_vs_base, full_taylor_pos.sample_ms);
    check::require(tea_vs_base > 0.02 && tea_vs_base < 0.35, "tea rel_l2 vs base out of expected range");
    check::require(taylor_vs_base > 0.02 && taylor_vs_base < 0.35, "taylor(-0.15) rel_l2 vs base out of expected range");
    check::require(taylor_vs_tea > 0.005, "taylor(-0.15) must differ from tea (alpha=0)");
    check::require(taylor_vs_base < taylor_pos_vs_base,
                   "damped taylor(alpha=-0.15) must beat naive taylor(alpha=+1.0) on stochastic LCM");
    if (bench)
      check::require(full_tea.sample_ms < full_off.sample_ms * 0.92 && full_taylor.sample_ms < full_off.sample_ms * 0.92,
                     "tea and taylor must be measurably faster than 6-step baseline (step 4 skipped)");

    set_opts(engine, {"step-cache=off"});
    const RenderOut full_off2 = render_request(engine, req_path);
    check::require(full_off.latent.size() == full_off2.latent.size() &&
                       std::memcmp(full_off.latent.data(), full_off2.latent.data(), full_off.latent.size() * sizeof(float)) == 0,
                   "returning to step-cache=off is not bit-identical to initial baseline");
  });
}
