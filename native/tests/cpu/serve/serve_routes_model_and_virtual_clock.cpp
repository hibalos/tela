#include "common/test_support.h"
#include "core/parse.h"
#include "engine/media.h"
#include "serve.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::TempDir;
using check::require;
using namespace tela;
using namespace tela::cli;

std::atomic<std::int64_t> g_steady_ms{0};
std::atomic<std::int64_t> g_unix_s{1'700'000'000};

std::chrono::steady_clock::time_point vclock_steady() noexcept {
  return std::chrono::steady_clock::time_point(std::chrono::milliseconds(g_steady_ms.load(std::memory_order_acquire)));
}

std::int64_t vclock_unix() noexcept { return g_unix_s.load(std::memory_order_acquire); }

std::string make_tiny_png() {
  const std::vector<std::uint8_t> rgb(4u * 4u * 3u, 180u);
  const std::vector<std::uint8_t> bytes = engine::encode_png(rgb.data(), 4, 4);
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void write_stub_file(const std::string& path_str, const std::string& bytes) {
  const fs::path p = parse::path_from_utf8(path_str);
  std::ofstream out(p, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string find_option_with_prefix(const std::vector<std::string>& opts, std::string_view prefix) {
  for (const std::string& o : opts) {
    if (o.starts_with(prefix)) return o;
  }
  return {};
}

void test_reject_model_inside_options() {
  TempDir tmp("tela_serve_model_opt");
  RenderBackend backend;
  backend.work_dir = tmp.path();
  backend.default_model = "base.safetensors";
  backend.list_models = [] {
    return nlohmann::json{{"object", "list"}, {"data", {{{"id", "base.safetensors"}, {"object", "model"}}}}};
  };
  backend.resolve_spec = [](std::string_view) {
    engine::ModelSpec sp{};
    sp.family = "h3";
    sp.supports_video = true;
    sp.supports_image = true;
    return std::optional<engine::ModelSpec>(sp);
  };
  backend.render = [](const RenderSpec& spec, const ProgressFn&) {
    write_stub_file(spec.out, "stub");
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 1, 64, 64, 0, 0};
  };

  HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  auto assert_rejected = [](const httplib::Result& res, const char* label) {
    require(res && res->status == 400, std::string(label) + ": expected HTTP 400");
    const auto j = nlohmann::json::parse(res->body);
    require(j["error"]["code"] == "invalid_value", std::string(label) + ": expected code=invalid_value");
    require(j["error"]["param"] == "options", std::string(label) + ": expected param=options");
  };

  assert_rejected(
      cli.Post("/v1/images/generations",
               nlohmann::json{{"prompt", "a cat"}, {"options", {"model=other.safetensors"}}}.dump(),
               "application/json"),
      "image JSON options[model=...]");

  assert_rejected(
      cli.Post("/v1/videos",
               nlohmann::json{{"prompt", "a cat"}, {"options", {"model=other.safetensors"}}}.dump(),
               "application/json"),
      "video JSON options[model=...]");

  const std::string png = make_tiny_png();
  assert_rejected(
      cli.Post("/v1/images/edits",
               httplib::UploadFormDataItems{
                   {"prompt", "edit cat", "", ""},
                   {"image", png, "img.png", "image/png"},
                   {"options", R"(["model=other.safetensors"])", "", ""},
               }),
      "image multipart options[model=...]");

  assert_rejected(
      cli.Post("/v1/videos",
               httplib::UploadFormDataItems{
                   {"prompt", "video cat", "", ""},
                   {"options", "model=other.safetensors", "", ""},
               }),
      "video multipart options=model=...");

  server.stop();
}

void test_multipart_mask_and_preview_parity() {
  TempDir tmp("tela_serve_mp_parity");
  std::mutex cap_mu;
  std::condition_variable cap_cv;
  std::vector<RenderSpec> captured;

  RenderBackend backend;
  backend.work_dir = tmp.path();
  backend.default_model = "base.safetensors";
  backend.resolve_spec = [](std::string_view) {
    engine::ModelSpec sp{};
    sp.family = "h3";
    sp.supports_video = true;
    sp.supports_image = true;
    return std::optional<engine::ModelSpec>(sp);
  };
  backend.render = [&](const RenderSpec& spec, const ProgressFn&) {
    write_stub_file(spec.out, "stub");
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      captured.push_back(spec);
    }
    cap_cv.notify_all();
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 5, 64, 64, 0, 0};
  };

  HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  const std::string png = make_tiny_png();
  const std::string data_uri = "data:image/png;base64," + base64::encode(png);

  auto wait_captured = [&](std::size_t want) {
    std::unique_lock<std::mutex> lk(cap_mu);
    require(cap_cv.wait_for(lk, std::chrono::seconds(5), [&] { return captured.size() >= want; }),
            "timed out waiting for captured render");
    return captured[want - 1];
  };

  const auto r_json = cli.Post(
      "/v1/videos",
      nlohmann::json{{"prompt", "cat"},
                     {"canvas", data_uri},
                     {"mask", data_uri},
                     {"mask_invert", true},
                     {"mask_grow", 12},
                     {"mask_feather", 8},
                     {"preview", true}}
          .dump(),
      "application/json");
  require(r_json && r_json->status == 202,
          "video JSON with mask mods + preview failed: " + (r_json ? r_json->body : "null"));
  const RenderSpec spec_json = wait_captured(1);

  const auto r_mp = cli.Post(
      "/v1/videos",
      httplib::UploadFormDataItems{
          {"prompt", "cat", "", ""},
          {"canvas", png, "canvas.png", "image/png"},
          {"mask", png, "mask.png", "image/png"},
          {"mask_invert", "true", "", ""},
          {"mask_grow", "12", "", ""},
          {"mask_feather", "8", "", ""},
          {"preview", "true", "", ""},
      });
  require(r_mp && r_mp->status == 202,
          "video multipart with mask mods + preview=true failed: " + (r_mp ? r_mp->body : "null"));
  const RenderSpec spec_mp = wait_captured(2);

  require(spec_json.preview == "on" && spec_mp.preview == "on",
          "preview=true in multipart must match JSON ('on')");
  const std::string json_mask = find_option_with_prefix(spec_json.options, "mask=");
  const std::string mp_mask = find_option_with_prefix(spec_mp.options, "mask=");
  const std::string suffix = ":invert:grow=12:feather=8";
  require(json_mask.ends_with(suffix) && mp_mask.ends_with(suffix),
          "multipart mask_invert/grow/feather must match JSON bit-for-bit");

  const auto r_edit = cli.Post(
      "/v1/images/edits",
      httplib::UploadFormDataItems{
          {"prompt", "edit"},
          {"image", png, "img.png", "image/png"},
          {"mask", png, "mask.png", "image/png"},
          {"mask_invert", "true", "", ""},
          {"mask_grow", "6", "", ""},
          {"mask_feather", "4", "", ""},
      });
  require(r_edit && r_edit->status == 200, "image edit multipart with mask mods failed");
  const RenderSpec spec_edit = wait_captured(3);
  const std::string edit_mask = find_option_with_prefix(spec_edit.options, "mask=");
  require(edit_mask.ends_with(":invert:grow=6:feather=4"),
          "image edit multipart mask suffix mismatch: " + edit_mask);

  const auto r_orphan = cli.Post(
      "/v1/videos",
      httplib::UploadFormDataItems{
          {"prompt", "cat", "", ""},
          {"mask_invert", "true", "", ""},
      });
  require(r_orphan && r_orphan->status == 400, "orphan mask_invert without mask must return HTTP 400");

  server.stop();
}

void test_virtual_clock_idle_unload_and_job_ttl() {
  TempDir tmp("tela_serve_vclock");
  g_steady_ms.store(10'000, std::memory_order_release);
  g_unix_s.store(1'700'000'000, std::memory_order_release);

  std::mutex state_mu;
  std::condition_variable state_cv;
  int render_done = 0;
  int free_calls = 0;

  RenderBackend backend;
  backend.work_dir = tmp.path();
  backend.default_model = "base.safetensors";
  backend.idle_unload_ms = 60'000;
  backend.job_ttl_s = 300;
  backend.clock = {&vclock_steady, &vclock_unix, true};
  backend.resolve_spec = [](std::string_view) {
    engine::ModelSpec sp{};
    sp.family = "h3";
    sp.supports_video = true;
    sp.supports_image = true;
    return std::optional<engine::ModelSpec>(sp);
  };
  backend.render = [&](const RenderSpec& spec, const ProgressFn&) {
    write_stub_file(spec.out, "mp4");
    {
      std::lock_guard<std::mutex> lk(state_mu);
      ++render_done;
    }
    state_cv.notify_all();
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 5, 64, 64, 0, 0};
  };
  backend.free_vram = [&]() -> std::pair<std::uint64_t, std::uint64_t> {
    {
      std::lock_guard<std::mutex> lk(state_mu);
      ++free_calls;
    }
    state_cv.notify_all();
    return {24000, 24576};
  };

  const auto wall_t0 = std::chrono::steady_clock::now();
  HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  const auto create_res = cli.Post("/v1/videos", nlohmann::json{{"prompt", "clock test"}}.dump(), "application/json");
  require(create_res && create_res->status == 202, "POST /v1/videos failed");
  const std::string job_id = nlohmann::json::parse(create_res->body)["id"].get<std::string>();

  {
    std::unique_lock<std::mutex> lk(state_mu);
    require(state_cv.wait_for(lk, std::chrono::seconds(5), [&] { return render_done == 1; }),
            "video job did not run");
  }

  for (int tries = 0; tries < 200; ++tries) {
    const auto g = cli.Get(("/v1/videos/" + job_id).c_str());
    if (g && g->status == 200 && nlohmann::json::parse(g->body)["status"] == "completed") break;
    std::this_thread::yield();
  }
  const auto status_before = cli.Get(("/v1/videos/" + job_id).c_str());
  require(status_before && status_before->status == 200 &&
              nlohmann::json::parse(status_before->body)["status"] == "completed",
          "job must be completed before clock advance");

  g_steady_ms.fetch_add(61'000, std::memory_order_acq_rel);
  server.advance_clock_for_test();
  {
    std::unique_lock<std::mutex> lk(state_mu);
    require(state_cv.wait_for(lk, std::chrono::seconds(5), [&] { return free_calls == 1; }),
            "virtual clock advance must trigger idle_unload_ms deterministically");
  }
  const auto health = cli.Get("/health");
  require(health && health->status == 200 && nlohmann::json::parse(health->body)["vram_loaded"] == false,
          "vram_loaded must be false after idle unload");

  g_unix_s.fetch_add(301, std::memory_order_acq_rel);
  server.advance_clock_for_test();
  const auto expired = cli.Get(("/v1/videos/" + job_id).c_str());
  require(expired && expired->status == 404, "virtual clock advance past job_ttl_s must expire job");

  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
  require(wall_ms < 2000.0, "virtual clock test must finish rapidly without real-time waits");
  server.stop();
}

}  // namespace

int main() {
  return check::run("serve_routes_model_and_virtual_clock", [] {
    test_reject_model_inside_options();
    test_multipart_mask_and_preview_parity();
    test_virtual_clock_idle_unload_and_job_ttl();
  });
}
