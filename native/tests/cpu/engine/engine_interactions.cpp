#include "common/test_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "serve.h"
#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;

engine::Options parse_eng(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

engine::Options parse_strs(const std::vector<std::string>& opts) {
  std::vector<std::string_view> v(opts.begin(), opts.end());
  return engine::parse(v);
}

model::Options parse_h3(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  return model::parse(parse_eng(pairs, std::move(base)));
}

void write_stub_h3(const fs::path& path) {
  std::vector<std::uint16_t> w(8, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 8}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  write_safetensors(path, std::vector<std::pair<std::string, TensorView>>{
                              {"blocks.0.attn.qkv_proj.weight", tv},
                              {"audio_patch_proj.weight", tv},
                          });
}

struct FormField {
  std::string_view name, value, filename = {}, mime = {};
};

std::pair<std::string, std::string> build_multipart(std::initializer_list<FormField> fields) {
  static constexpr std::string_view k_b = "----IntBoundary";
  std::string body;
  for (const FormField& f : fields) {
    body += "--" + std::string(k_b) + "\r\nContent-Disposition: form-data; name=\"" + std::string(f.name) + "\"";
    if (!f.filename.empty()) body += "; filename=\"" + std::string(f.filename) + "\"";
    body += "\r\n";
    if (!f.mime.empty()) body += "Content-Type: " + std::string(f.mime) + "\r\n";
    body += "\r\n" + std::string(f.value) + "\r\n";
  }
  body += "--" + std::string(k_b) + "--\r\n";
  return {std::move(body), "multipart/form-data; boundary=" + std::string(k_b)};
}

void write_bytes_file(const fs::path& p, std::string_view data) {
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed");
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  require(ok && std::fclose(fp) == 0, "write failed");
}

bool has_opt(const std::vector<std::string>& v, std::string_view x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

void test_pdd_non_reload_and_checkpoint_switch_matrix() {
  const std::vector<float> pdd_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
  model::StepHead pdd6{};
  pdd6.kind = model::HeadKind::pdd;
  pdd6.pdd_steps = 6;
  pdd6.pdd_audio_steps = 6;
  pdd6.pdd_sigmas = pdd_sigmas;
  const std::vector<float> k3 = {1.0f, 0.8f, 0.4f, 0.0f};
  const std::vector<float> k2 = {1.0f, 0.5f, 0.0f};

  struct PddCase {
    std::vector<std::string_view> set_pairs;
    bool use_reset;
    bool expect_pdd_knots;
    model::Sampler expect_sampler;
    float expect_cfg;
    double expect_mp;
  };
  const PddCase pdd_cases[] = {
      {{"cfg=1.2"}, false, true, model::Sampler::euler, 1.2f, 16.0},
      {{"spark=on"}, false, true, model::Sampler::euler, 1.0f, 16.0},
      {{"checkpoint=pdd.safetensors", "cfg=1.5"}, true, true, model::Sampler::euler, 1.5f, 16.0},
      {{"checkpoint=pdd.safetensors", "steps=4"}, true, false, model::Sampler::euler, 1.0f, 16.0},
      {{"checkpoint=pdd.safetensors", "knots=1.0,0.5,0.0", "sampler=lcm", "megapixels=4.0"}, true, false, model::Sampler::lcm, 1.0f, 4.0},
  };
  const engine::Options pdd_open = parse_eng({"checkpoint=pdd.safetensors"});
  for (const PddCase& tc : pdd_cases) {
    std::vector<std::string_view> call;
    if (tc.use_reset) call.push_back("reset=on");
    call.insert(call.end(), tc.set_pairs.begin(), tc.set_pairs.end());
    model::Options m = model::parse(engine::parse(call, pdd_open));
    (void)model::apply_head_defaults(m, pdd6, false);
    if (tc.expect_pdd_knots) require(m.pack.knots == pdd_sigmas, "non-reload tela_set preserves PDD sigmas");
    else require(m.pack.knots != pdd_sigmas, "explicit steps/knots overrides PDD sigmas");
    require(m.pack.sampler == tc.expect_sampler && std::fabs(m.cfg_scale - tc.expect_cfg) < 1e-6f &&
                m.pack.is_image_model && std::fabs(m.pack.megapixels - tc.expect_mp) < 1e-6 &&
                m.pack.audio_mode == engine::AudioMode::none,
            "PDD non-reload tela_set preserves sampler/cfg/mp/audio invariants");
  }

  const engine::Options open_a = parse_eng({"checkpoint=a.safetensors", "knots=1.0,0.8,0.4,0.0"});
  struct SwitchCase {
    std::vector<std::string_view> pairs;
    std::vector<float> expect_knots;
    bool expect_explicit;
  };
  const SwitchCase switch_cases[] = {
      {{"reset=on", "checkpoint=b.safetensors", "knots=1.0,0.8,0.4,0.0"}, k3, true},
      {{"checkpoint=b.safetensors", "knots=1.0,0.8,0.4,0.0"}, k3, true},
      {{"knots=1.0,0.8,0.4,0.0", "checkpoint=b.safetensors"}, k3, true},
      {{"checkpoint=b.safetensors", "knots=1.0,0.5,0.0"}, k2, true},
      {{"checkpoint=b.safetensors"}, {}, false},
      {{"checkpoint=a.safetensors", "cfg=1.5"}, k3, true},
  };
  for (const SwitchCase& sc : switch_cases) {
    const engine::Options next_eng = engine::parse(sc.pairs, open_a);
    model::Options m = model::parse(next_eng);
    require(m.pack.knots == sc.expect_knots && m.has_explicit_knots == sc.expect_explicit,
            "checkpoint switch preserves explicit knots and clears inherited stale knots");
    if (!sc.expect_explicit) {
      (void)model::apply_head_defaults(m, pdd6, false);
      require(m.pack.knots == pdd_sigmas, "cleared stale knots allow target PDD defaults");
      model::Options follow = model::parse(parse_eng({"cfg=1.5"}, next_eng));
      require(follow.pack.knots.empty() && !follow.has_explicit_knots,
              "follow-up tela_set after checkpoint switch does not resurrect stale knots");
    }
  }
}

void test_steps_knots_sampler_matrix() {
  const std::vector<float> k3 = {1.0f, 0.8f, 0.4f, 0.0f};
  const std::vector<float> k2 = {1.0f, 0.5f, 0.0f};

  struct Case {
    std::vector<std::string_view> call1, call2, call3;
    int expect_steps;
    std::vector<float> expect_knots;
    model::Sampler expect_sampler;
  };
  const Case cases[] = {
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {}, {}, 0, k3, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0", "steps=4"}, {}, {}, 4, {}, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0"}, {"steps=4"}, {}, 4, {}, model::Sampler::lcm},
      {{"steps=4"}, {"knots=1.0,0.8,0.4,0.0"}, {}, 0, k3, model::Sampler::lcm},
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {"cfg=1.5"}, {}, 0, k3, model::Sampler::lcm},
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {"steps=8"}, {}, 8, {}, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0"}, {"steps=4", "knots=1.0,0.5,0.0"}, {}, 0, k2, model::Sampler::lcm},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {}, {}, 0, k3, model::Sampler::euler},
      {{"knots=1.0,0.8,0.4,0.0", "sampler=euler"}, {}, {}, 0, k3, model::Sampler::euler},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=euler"}, {}, 0, k3, model::Sampler::euler},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=lcm"}, {}, 0, {}, model::Sampler::lcm},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=lcm", "knots=1.0,0.5,0.0"}, {"sampler=lcm"}, 0, k2, model::Sampler::lcm},
      {{"sampler=res_multistep", "knots=1.0,0.8,0.4,0.0"}, {"sampler=euler"}, {}, 0, {}, model::Sampler::euler},
  };
  for (const Case& c : cases) {
    engine::Options eng = engine::parse(c.call1);
    if (!c.call2.empty()) eng = engine::parse(c.call2, std::move(eng));
    if (!c.call3.empty()) eng = engine::parse(c.call3, std::move(eng));
    const model::Options m = model::parse(eng);
    require(m.steps == c.expect_steps && m.pack.knots == c.expect_knots && m.pack.sampler == c.expect_sampler,
            "steps/knots/sampler last-write-wins invariant");
  }
}

void test_refmod_and_vae_decode_matrix() {
  engine::Options cur = parse_eng({"refmod=a.safetensors"});
  cur = parse_eng({"first-frame=off", "last-frame=off", "refmod=a.safetensors"}, cur);
  model::Options m = model::parse(cur);
  require(m.refmods.size() == 1 && m.refmods[0].path == "a.safetensors", "shot 0 refmod not duplicated");

  cur = parse_eng({"first-frame=off", "refmod=b.safetensors"}, cur);
  m = model::parse(cur);
  require(m.refmods.size() == 1 && m.refmods[0].path == "b.safetensors", "shot 1 refmod replaces prior");

  cur = parse_eng({"refmod=b.safetensors", "refmod=c.safetensors"}, cur);
  m = model::parse(cur);
  require(m.refmods.size() == 2 && m.refmods[0].path == "b.safetensors" && m.refmods[1].path == "c.safetensors",
          "single tela_set stacks multiple refmods");

  cur = parse_eng({"cfg=1.2"}, cur);
  require(model::parse(cur).refmods.size() == 2, "unrelated tela_set retains active refmods");

  cur = parse_eng({"refmod=none"}, cur);
  require(model::parse(cur).refmods.empty(), "refmod=none clears active refmods");

  for (const char* q : {"int8", "int8:bf16", "int4"}) {
    const std::string qopt = std::string("quant=vae-video-dec=") + q;
    const model::Options d1 = model::parse(std::vector<std::string_view>{"video-vae-decode=/custom/dec.safetensors", qopt});
    const model::Options d2 = parse_h3({"video-vae-decode=/custom/dec.safetensors", qopt});
    require(d1.video_vae_decode == "/custom/dec.safetensors" && d2.video_vae_decode == "/custom/dec.safetensors",
            "explicit video-vae-decode survives quant=vae-video-dec=" + std::string(q));
  }
  const model::Options d_def = parse_h3({"quant=vae-video-dec=int8:bf16"});
  require(d_def.video_vae_decode == model::k_vae_int8_file &&
              d_def.vae_decode_precision == vae::DecodePrecision::int8_bf16,
          "default video-vae-decode still picks int8 file when not explicitly set");
}

void test_serve_preset_model_mask_and_multipart_matrix() {
  const check::ScratchDir tmp("serve_interactions");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_h3(diff_dir / "startup.safetensors");
  write_stub_h3(diff_dir / "explicit_model.safetensors");

  const fs::path startup_preset = tmp.dir / "startup.txt";
  std::ofstream(startup_preset) << "checkpoint=startup.safetensors\nquant=dit=w4a8\nlora=style.safetensors:0.8:branch\n"
                                   "steps=4\nsampler=euler\nvram-budget=12gb\npreload-codecs=off\nspark=on\n";
  {
    cli::ServeOptionPolicy policy;
    cli::partition_startup_options(std::vector<std::string>{"preset=" + startup_preset.string(), "vram-budget=16gb"}, policy);
    policy.startup_checkpoint = (diff_dir / "startup.safetensors").string();
    policy.startup_family = "h3";
    require(!cli::serves_preloaded_codecs(policy.global_options), "preset preload-codecs=off respected");

    const engine::Options parsed = parse_strs(
        cli::build_effective_options(policy, policy.startup_checkpoint, "h3", std::vector<std::string>{"cfg=1.5"}));
    require(parsed.overrides.weights == linear::Format::int4 && parsed.overrides.linear == linear::Path::w4a8 &&
                parsed.loras.size() == 1 && parsed.loras[0].path == "style.safetensors" && parsed.steps == 4 &&
                parsed.sampler_name == "euler" && parsed.vram_budget_bytes == (std::size_t(16) << 30) &&
                !parsed.is_preload_codecs && has_opt(parsed.extra, "spark=on"),
            "serve startup preset engine options preserved and CLI overrides win");

    cli::ServeOptionPolicy reset_policy;
    cli::partition_startup_options(
        std::vector<std::string>{"preset=" + startup_preset.string(), "reset=on", "vram-budget=8gb"}, reset_policy);
    const engine::Options rp = parse_strs(reset_policy.global_options);
    require(rp.steps == 0 && rp.loras.empty() && rp.vram_budget_bytes == (std::size_t(8) << 30),
            "reset=on in startup options clears earlier preset options");
  }

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d" "IHDR", 16);
  std::mutex last_job_mu;
  std::condition_variable render_done_cv;
  int render_done_count = 0;
  cli::RenderSpec last_job;
  auto snapshot_last_job = [&] {
    std::lock_guard<std::mutex> lk(last_job_mu);
    return last_job;
  };
  cli::RenderBackend backend;
  backend.default_model = "startup.safetensors";
  backend.models_dir = tmp.dir / "models";
  backend.work_dir = tmp.dir / "work";
  backend.render = [&](const cli::RenderSpec& job, const cli::ProgressFn&) -> cli::RenderResult {
    write_bytes_file(job.out, fake_png);
    {
      std::lock_guard<std::mutex> lk(last_job_mu);
      last_job = job;
      ++render_done_count;
    }
    render_done_cv.notify_all();
    return {.out = job.out, .frames = 1, .width = 512, .height = 512};
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto wait_video_done = [&](const std::string& id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto g = http.Get("/v1/videos/" + id);
      if (g && g->status == 200) {
        const std::string st = nlohmann::json::parse(g->body).value("status", "");
        if (st == "completed" || st == "failed") return st;
      }
      std::unique_lock<std::mutex> lk(last_job_mu);
      const int seen = render_done_count;
      render_done_cv.wait_for(lk, std::chrono::milliseconds(5), [&] { return render_done_count != seen; });
    }
    return std::string("timeout");
  };

  const auto r_preset = http.Post("/v1/images/generations",
                                  nlohmann::json{{"prompt", "hi"}, {"preset", "/etc/passwd"}}.dump(), "application/json");
  require(r_preset && r_preset->status == 400 && nlohmann::json::parse(r_preset->body)["error"]["param"] == "preset",
          "preset over HTTP rejected fail-closed with 400");

  for (const auto& [req_model, want_id] : std::vector<std::pair<std::string, std::string>>{
           {"explicit_model", "explicit_model.safetensors"},
           {"startup.safetensors", "startup.safetensors"},
       }) {
    const std::string body =
        nlohmann::json{{"prompt", "hi"}, {"prompt_neg", "blurry"}, {"cfg", 2.5}, {"model", req_model}}.dump();
    const auto r = http.Post("/v1/images/generations", body, "application/json");
    const cli::RenderSpec snap = snapshot_last_job();
    require(r && r->status == 200 && snap.model == want_id && std::fabs(snap.cfg - 2.5f) < 1e-6f &&
                snap.prompt_neg == "blurry",
            "images/generations explicit model+cfg+prompt_neg returns 200");
  }

  for (const char* endpoint : {"/v1/images/generations", "/v1/videos"}) {
    for (const nlohmann::json& bad_body : std::vector<nlohmann::json>{
             {{"prompt", "hi"}, {"cfg", 2.5}},
             {{"prompt", "hi"}, {"cfg", 2.5}, {"prompt_neg", ""}},
             {{"prompt", "hi"}, {"cfg", 2.5}, {"prompt_neg", "   \t\n  "}},
             {{"prompt", "hi"}, {"options", nlohmann::json::array({"cfg=3.0"})}},
         }) {
      const auto r = http.Post(endpoint, bad_body.dump(), "application/json");
      require(r && r->status == 400 && nlohmann::json::parse(r->body)["error"]["param"] == "prompt_neg",
              std::string(endpoint) + " rejects H3 cfg>1 without prompt_neg with HTTP 400: " +
                  (r ? r->body : "null"));
    }
    const auto r_cfg1 = http.Post(endpoint, nlohmann::json{{"prompt", "hi"}, {"cfg", 1.0}}.dump(), "application/json");
    require(r_cfg1 && (r_cfg1->status == 200 || r_cfg1->status == 202),
            std::string(endpoint) + " allows cfg==1.0 without prompt_neg");
    if (r_cfg1->status == 202) {
      require(wait_video_done(nlohmann::json::parse(r_cfg1->body).at("id").get<std::string>()) == "completed",
              "/v1/videos cfg==1.0 async job completes");
    }
  }

  {
    const auto r_vid_ok = http.Post(
        "/v1/videos", nlohmann::json{{"prompt", "hi"}, {"cfg", 3.0}, {"prompt_neg", "artifacts"}}.dump(),
        "application/json");
    require(r_vid_ok && r_vid_ok->status == 202, "/v1/videos accepts H3 cfg>1 with non-empty prompt_neg");
    require(wait_video_done(nlohmann::json::parse(r_vid_ok->body).at("id").get<std::string>()) == "completed",
            "/v1/videos cfg>1 async job completes");
  }

  const std::string data_uri = "data:image/png;base64," + cli::base64::encode(fake_png);
  {
    const auto [mp_body, mp_ct] = build_multipart({
        {"prompt", "inpaint"},
        {"image", fake_png, "base.png", "image/png"},
        {"ref", fake_png, "id.png", "image/png"},
        {"mask", fake_png, "m.png", "image/png"},
    });
    const auto r_mp = http.Post("/v1/images/edits", mp_body, mp_ct);
    const cli::RenderSpec snap_mp = snapshot_last_job();
    require(r_mp && r_mp->status == 200 && snap_mp.refs.size() == 1,
            "multipart edit with mask moves primary image to canvas and keeps extra ref");
    const model::Options o_mp = model::parse(parse_strs(snap_mp.options));
    require(!o_mp.canvas.empty() && !o_mp.mask.empty() && o_mp.codec_opsd.ref_mask.empty(),
            "multipart images/edits mask wires inpaint canvas+mask");

    const std::string json_edit = nlohmann::json{{"prompt", "inpaint"}, {"image", data_uri}, {"mask", data_uri}}.dump();
    const auto r_je = http.Post("/v1/images/edits", json_edit, "application/json");
    const cli::RenderSpec snap_je = snapshot_last_job();
    require(r_je && r_je->status == 200 && snap_je.refs.empty(), "JSON images/edits with mask wires canvas+mask");
    const model::Options o_json = model::parse(parse_strs(snap_je.options));
    require(!o_json.canvas.empty() && !o_json.mask.empty() && o_json.codec_opsd.ref_mask.empty(),
            "JSON images/edits mask populates inpaint canvas+mask");
  }

  {
    const auto [b1, ct1] = build_multipart({
        {"prompt", "edit"}, {"options", "spark=on"}, {"options[]", "step_cache=off"},
        {"image", fake_png, "a.png", "image/png"},
    });
    const auto r1 = http.Post("/v1/images/edits", b1, ct1);
    const cli::RenderSpec snap1 = snapshot_last_job();
    require(r1 && r1->status == 200 && has_opt(snap1.options, "spark=on") && has_opt(snap1.options, "step-cache=off"),
            "multipart repeated options and options[] parse as array");

    const auto [b2, ct2] = build_multipart({
        {"prompt", "edit"}, {"options", R"(["spark=on","step_cache=off"])"},
        {"image", fake_png, "a.png", "image/png"},
    });
    const auto r2 = http.Post("/v1/images/edits", b2, ct2);
    const cli::RenderSpec snap2 = snapshot_last_job();
    require(r2 && r2->status == 200 && has_opt(snap2.options, "spark=on") && has_opt(snap2.options, "step-cache=off"),
            "multipart JSON array options parses cleanly");

    const auto [b3, ct3] = build_multipart({
        {"prompt", "edit"}, {"options", "reset=on"},
        {"image", fake_png, "a.png", "image/png"},
    });
    const auto r3 = http.Post("/v1/images/edits", b3, ct3);
    require(r3 && r3->status == 400 && nlohmann::json::parse(r3->body)["error"]["param"] == "options",
            "multipart forbidden option still rejected with HTTP 400");
  }

  for (const char* missing : {"/no/such/missing.png", "/no/such/missing.mp4", "/no/such/missing.wav"}) {
    const std::string body = nlohmann::json{{"prompt", "hi"}, {"refs", nlohmann::json::array({missing})}}.dump();
    const auto r = http.Post("/v1/images/generations", body, "application/json");
    require(r && r->status == 400 && nlohmann::json::parse(r->body)["error"]["param"] == "refs",
            std::string("local path ref rejected with HTTP 400 param=refs for ") + missing);
  }
  server.stop();

  {
    const engine::Family* seedvr2_fam = nullptr;
    const engine::Family* ideogram4_fam = nullptr;
    for (const engine::Family& f : engine::families()) {
      if (std::string_view(f.name) == "seedvr2") seedvr2_fam = &f;
      if (std::string_view(f.name) == "ideogram4") ideogram4_fam = &f;
    }
    require(seedvr2_fam != nullptr && ideogram4_fam != nullptr, "seedvr2 and ideogram4 families registered");
    cli::RenderBackend mm_backend;
    mm_backend.default_model = "seedvr2.safetensors";
    mm_backend.models_dir = tmp.dir / "models";
    mm_backend.work_dir = tmp.dir / "work_mm";
    mm_backend.list_models = [] {
      return nlohmann::json{
          {"object", "list"},
          {"data",
           nlohmann::json::array({{{"id", "seedvr2.safetensors"}, {"object", "model"}},
                                  {{"id", "ideogram4.safetensors"}, {"object", "model"}}})}};
    };
    mm_backend.resolve_family = [seedvr2_fam, ideogram4_fam](std::string_view model) -> const engine::Family* {
      return model.find("ideogram4") != std::string_view::npos ? ideogram4_fam : seedvr2_fam;
    };
    mm_backend.render = [&](const cli::RenderSpec& job, const cli::ProgressFn&) -> cli::RenderResult {
      write_bytes_file(job.out, fake_png);
      return {.out = job.out, .frames = 1, .width = 512, .height = 512};
    };
    cli::HttpServer mm_server(std::move(mm_backend), "127.0.0.1", 0, 4);
    mm_server.start();
    httplib::Client mm_http("127.0.0.1", mm_server.port());

    const auto r_s2_img = mm_http.Post(
        "/v1/images/generations",
        nlohmann::json{{"prompt", "upscale"}, {"model", "seedvr2.safetensors"}, {"cfg", 2.0}}.dump(),
        "application/json");
    require(r_s2_img && r_s2_img->status == 200, "SeedVR2 cfg>1 without prompt_neg is NOT rejected on /v1/images");
    const auto r_s2_vid = mm_http.Post(
        "/v1/videos",
        nlohmann::json{{"prompt", "upscale"}, {"model", "seedvr2.safetensors"}, {"cfg", 2.0}}.dump(),
        "application/json");
    require(r_s2_vid && r_s2_vid->status == 202, "SeedVR2 cfg>1 without prompt_neg is NOT rejected on /v1/videos");

    const auto r_ig4 = mm_http.Post(
        "/v1/images/generations",
        nlohmann::json{{"prompt", "hi"}, {"model", "ideogram4.safetensors"}, {"cfg", 2.5}, {"prompt_neg", "blurry"}}
            .dump(),
        "application/json");
    require(r_ig4 && r_ig4->status == 400, "Ideogram4 rejects cfg>1 with HTTP 400 via forwarded cfg option");
    mm_server.stop();
  }
}

}

int main() {
  return check::run("engine_interactions", [] {
    test_pdd_non_reload_and_checkpoint_switch_matrix();
    test_steps_knots_sampler_matrix();
    test_refmod_and_vae_decode_matrix();
    test_serve_preset_model_mask_and_multipart_matrix();
  });
}
