#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/parse.h"
#include "engine/media.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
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
namespace serve = tela::serve;
using tela::serve_test::ClientResponse;
using tela::serve_test::MultipartPart;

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
  serve::RenderBackend backend;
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
  backend.render = [](const RenderSpec& spec, const serve::RenderContext&) {
    write_stub_file(spec.out, "stub");
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 1, 64, 64, 0, 0};
  };

  serve::ServerOptions opts;
  opts.work_dir = tmp.path();
  serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const int port = server.port();

  auto assert_rejected = [](const ClientResponse& res, const char* label) {
    require(res.status == 400, std::string(label) + ": expected HTTP 400");
    const auto j = nlohmann::json::parse(res.body);
    require(j["error"]["code"] == "invalid_value", std::string(label) + ": expected code=invalid_value");
    require(j["error"]["param"] == "options", std::string(label) + ": expected param=options");
  };

  assert_rejected(
      tela::serve_test::post(port, "/v1/images/generations",
                             nlohmann::json{{"prompt", "a cat"}, {"options", {"model=other.safetensors"}}}.dump()),
      "image JSON options[model=...]");

  assert_rejected(
      tela::serve_test::post(port, "/v1/videos",
                             nlohmann::json{{"prompt", "a cat"}, {"options", {"model=other.safetensors"}}}.dump()),
      "video JSON options[model=...]");

  const std::string png = make_tiny_png();
  const std::array<MultipartPart, 3> img_parts = {{
      {"prompt", "", "", "edit cat"},
      {"image", "img.png", "image/png", png},
      {"options", "", "", R"(["model=other.safetensors"])"},
  }};
  assert_rejected(tela::serve_test::post_multipart(port, "/v1/images/edits", img_parts),
                  "image multipart options[model=...]");

  const std::array<MultipartPart, 2> vid_parts = {{
      {"prompt", "", "", "video cat"},
      {"options", "", "", "model=other.safetensors"},
  }};
  assert_rejected(tela::serve_test::post_multipart(port, "/v1/videos", vid_parts),
                  "video multipart options=model=...");

  server.stop();
}

void test_multipart_mask_and_preview_parity() {
  TempDir tmp("tela_serve_mp_parity");
  std::mutex cap_mu;
  std::condition_variable cap_cv;
  std::vector<RenderSpec> captured;

  serve::RenderBackend backend;
  backend.default_model = "base.safetensors";
  backend.resolve_spec = [](std::string_view) {
    engine::ModelSpec sp{};
    sp.family = "h3";
    sp.supports_video = true;
    sp.supports_image = true;
    return std::optional<engine::ModelSpec>(sp);
  };
  backend.render = [&](const RenderSpec& spec, const serve::RenderContext&) {
    write_stub_file(spec.out, "stub");
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      captured.push_back(spec);
    }
    cap_cv.notify_all();
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 5, 64, 64, 0, 0};
  };

  serve::ServerOptions opts;
  opts.work_dir = tmp.path();
  serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const int port = server.port();

  const std::string png = make_tiny_png();
  const std::string data_uri = "data:image/png;base64," + base64::encode(png);

  auto wait_captured = [&](std::size_t want) {
    std::unique_lock<std::mutex> lk(cap_mu);
    require(cap_cv.wait_for(lk, std::chrono::seconds(5), [&] { return captured.size() >= want; }),
            "timed out waiting for captured render");
    return captured[want - 1];
  };

  const auto r_json = tela::serve_test::post(
      port, "/v1/videos",
      nlohmann::json{{"prompt", "cat"},
                     {"canvas", data_uri},
                     {"mask", data_uri},
                     {"mask_invert", true},
                     {"mask_grow", 12},
                     {"mask_feather", 8},
                     {"preview", true}}
          .dump());
  require(r_json.status == 202, "video JSON with mask mods + preview failed: " + r_json.body);
  const RenderSpec spec_json = wait_captured(1);

  const std::array<MultipartPart, 7> mp_vid_parts = {{
      {"prompt", "", "", "cat"},
      {"canvas", "canvas.png", "image/png", png},
      {"mask", "mask.png", "image/png", png},
      {"mask_invert", "", "", "true"},
      {"mask_grow", "", "", "12"},
      {"mask_feather", "", "", "8"},
      {"preview", "", "", "true"},
  }};
  const auto r_mp = tela::serve_test::post_multipart(port, "/v1/videos", mp_vid_parts);
  require(r_mp.status == 202, "video multipart with mask mods + preview=true failed: " + r_mp.body);
  const RenderSpec spec_mp = wait_captured(2);

  require(spec_json.preview == "on" && spec_mp.preview == "on",
          "preview=true in multipart must match JSON ('on')");
  const std::string json_mask = find_option_with_prefix(spec_json.options, "mask=");
  const std::string mp_mask = find_option_with_prefix(spec_mp.options, "mask=");
  const std::string suffix = ":invert:grow=12:feather=8";
  require(json_mask.ends_with(suffix) && mp_mask.ends_with(suffix),
          "multipart mask_invert/grow/feather must match JSON bit-for-bit");

  const std::array<MultipartPart, 6> mp_edit_parts = {{
      {"prompt", "", "", "edit"},
      {"image", "img.png", "image/png", png},
      {"mask", "mask.png", "image/png", png},
      {"mask_invert", "", "", "true"},
      {"mask_grow", "", "", "6"},
      {"mask_feather", "", "", "4"},
  }};
  const auto r_edit = tela::serve_test::post_multipart(port, "/v1/images/edits", mp_edit_parts);
  require(r_edit.status == 200, "image edit multipart with mask mods failed: " + r_edit.body);
  const RenderSpec spec_edit = wait_captured(3);
  const std::string edit_mask = find_option_with_prefix(spec_edit.options, "mask=");
  require(edit_mask.ends_with(":invert:grow=6:feather=4"),
          "image edit multipart mask suffix mismatch: " + edit_mask);

  const std::array<MultipartPart, 2> mp_orphan_parts = {{
      {"prompt", "", "", "cat"},
      {"mask_invert", "", "", "true"},
  }};
  const auto r_orphan = tela::serve_test::post_multipart(port, "/v1/videos", mp_orphan_parts);
  require(r_orphan.status == 400, "orphan mask_invert without mask must return HTTP 400");

  server.stop();
}

void test_virtual_clock_idle_unload_and_job_ttl() {
  TempDir tmp("tela_serve_vclock");
  serve::Clock vclock(1'700'000'000);

  std::mutex state_mu;
  std::condition_variable state_cv;
  int render_done = 0;
  int free_calls = 0;

  serve::RenderBackend backend;
  backend.default_model = "base.safetensors";
  backend.resolve_spec = [](std::string_view) {
    engine::ModelSpec sp{};
    sp.family = "h3";
    sp.supports_video = true;
    sp.supports_image = true;
    return std::optional<engine::ModelSpec>(sp);
  };
  backend.render = [&](const RenderSpec& spec, const serve::RenderContext&) {
    write_stub_file(spec.out, "mp4");
    {
      std::lock_guard<std::mutex> lk(state_mu);
      ++render_done;
    }
    state_cv.notify_all();
    return RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.5, 0.1, 0.1, false, 5, 64, 64, 0, 0};
  };
  backend.free_vram = [&]() -> serve::VramInfo {
    {
      std::lock_guard<std::mutex> lk(state_mu);
      ++free_calls;
    }
    state_cv.notify_all();
    return {24000, 24576};
  };

  serve::ServerOptions opts;
  opts.work_dir = tmp.path();
  opts.idle_unload_s = 60;
  opts.job_ttl_s = 300;
  opts.virtual_clock = true;

  const auto wall_t0 = std::chrono::steady_clock::now();
  serve::Server server(std::move(backend), std::move(opts), &vclock);
  server.start();
  const int port = server.port();

  const auto create_res =
      tela::serve_test::post(port, "/v1/videos", nlohmann::json{{"prompt", "clock test"}}.dump());
  require(create_res.status == 202, "POST /v1/videos failed");
  const std::string job_id = nlohmann::json::parse(create_res.body)["id"].get<std::string>();

  {
    std::unique_lock<std::mutex> lk(state_mu);
    require(state_cv.wait_for(lk, std::chrono::seconds(5), [&] { return render_done == 1; }),
            "video job did not run");
  }

  for (int tries = 0; tries < 200; ++tries) {
    const auto g = tela::serve_test::get(port, "/v1/videos/" + job_id);
    if (g.status == 200 && nlohmann::json::parse(g.body)["status"] == "completed") break;
    std::this_thread::yield();
  }
  const auto status_before = tela::serve_test::get(port, "/v1/videos/" + job_id);
  require(status_before.status == 200 &&
              nlohmann::json::parse(status_before.body)["status"] == "completed",
          "job must be completed before clock advance");

  vclock.advance_clock_for_test(std::chrono::seconds(61));
  server.notify_clock_advanced();
  {
    std::unique_lock<std::mutex> lk(state_mu);
    require(state_cv.wait_for(lk, std::chrono::seconds(5), [&] { return free_calls == 1; }),
            "virtual clock advance must trigger idle_unload deterministically");
  }
  const auto health = tela::serve_test::get(port, "/health");
  require(health.status == 200 && nlohmann::json::parse(health.body)["vram_loaded"] == false,
          "vram_loaded must be false after idle unload");

  vclock.advance_clock_for_test(std::chrono::seconds(301));
  server.notify_clock_advanced();
  const auto expired = tela::serve_test::get(port, "/v1/videos/" + job_id);
  require(expired.status == 404, "virtual clock advance past job_ttl_s must expire job");

  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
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
