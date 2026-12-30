#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace cli = tela::cli;
namespace engine = tela::engine;
namespace os = tela::os;
namespace serve = tela::serve;
using check::require;

serve::ResidencyInfo to_info(const engine::ResidencyStatus& rs) noexcept {
  return serve::ResidencyInfo{
      .has_aux_stages = rs.has_aux_stages,
      .preload_requested = rs.preload_requested,
      .aux_resident = rs.aux_resident,
      .aux_tier = rs.aux_tier,
      .host_resident_bytes = rs.host_resident_bytes,
      .spill_bytes = rs.spill_bytes,
      .aux_evictions = rs.aux_evictions,
      .heap_parks = rs.heap_parks,
      .degraded_reason = rs.degraded_reason,
  };
}

nlohmann::json get_health(int port) {
  const auto res = tela::serve_test::get(port, "/health", {}, 10000);
  require(res.status == 200, "GET /health returned 200");
  return nlohmann::json::parse(res.body);
}

void test_health_lifecycle_and_families() {
  const check::ScratchDir tmp("health_residency_lifecycle");

  std::mutex st_mu;
  engine::ResidencyStatus live{};
  live.preload_requested = true;

  serve::RenderBackend backend;
  backend.preload_codecs = true;
  backend.models_dir = tmp.dir / "models";
  backend.vram_info = []() -> serve::VramInfo { return {12000, 16384}; };
  backend.residency = [&]() -> serve::ResidencyInfo {
    std::lock_guard<std::mutex> lk(st_mu);
    return to_info(live);
  };
  backend.render = [](const cli::RenderSpec&, const serve::RenderContext&) -> cli::RenderResult {
    throw std::runtime_error("render failure");
  };

  serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  opts.initially_ready = false;
  serve::Server server(std::move(backend), std::move(opts));
  server.start();

  {
    const auto h = get_health(server.port());
    require(h.at("status").get<std::string>() == "loading", "loading state status");
    require(!h.at("ready").get<bool>(), "loading state ready=false");
    require(!h.at("preload_codecs").get<bool>(), "loading state effective preload_codecs=false");
    const auto& r = h.at("residency");
    require(r.at("preload_requested").get<bool>() && !r.at("aux_resident").get<bool>(),
            "loading state shows preload_requested=true, aux_resident=false");
  }

  {
    std::lock_guard<std::mutex> lk(st_mu);
    live = {
        .has_aux_stages = true,
        .preload_requested = true,
        .aux_resident = true,
        .aux_tier = os::HostTier::host_pinned,
        .host_resident_bytes = std::size_t(25) << 30,
        .spill_bytes = 0,
        .aux_evictions = 0,
        .heap_parks = 0,
        .degraded_reason = "",
    };
  }
  server.set_ready(true);
  {
    const auto h = get_health(server.port());
    require(h.at("ready").get<bool>() && h.at("preload_codecs").get<bool>(),
            "ready H3 resident reports preload_codecs=true");
    const auto& r = h.at("residency");
    require(r.at("aux_resident").get<bool>() && r.at("aux_tier").get<std::string>() == "host_pinned",
            "ready H3 reports host_pinned");
    require(r.at("degraded_reason").get<std::string>().empty(), "healthy H3 has empty degraded_reason");
  }

  tela::perf::state().record_text_eviction();
  tela::perf::state().reset();
  require(tela::perf::state().snapshot().text_evictions == 0,
          "perf::state().reset() clears global per-render counter");
  {
    std::lock_guard<std::mutex> lk(st_mu);
    live.aux_resident = false;
    live.aux_tier = os::HostTier::disk;
    live.aux_evictions = 2;
    live.heap_parks = 1;
    live.degraded_reason = "host_ram_insufficient";
  }
  {
    const auto h = get_health(server.port());
    require(!h.at("preload_codecs").get<bool>(), "degraded H3 honestly reports root preload_codecs=false");
    const auto& r = h.at("residency");
    require(r.at("aux_evictions").get<std::uint64_t>() == 2 && r.at("heap_parks").get<std::uint64_t>() == 1,
            "monotonic aux_evictions and heap_parks survive perf::state().reset()");
    require(r.at("degraded_reason").get<std::string>() == "host_ram_insufficient",
            "degraded H3 reports host_ram_insufficient");
  }

  {
    std::lock_guard<std::mutex> lk(st_mu);
    live = {
        .has_aux_stages = false,
        .preload_requested = true,
        .aux_resident = false,
        .aux_tier = os::HostTier::none,
        .host_resident_bytes = std::size_t(4) << 30,
        .spill_bytes = std::size_t(2) << 30,
        .aux_evictions = 0,
        .heap_parks = 0,
        .degraded_reason = "",
    };
  }
  {
    const auto h = get_health(server.port());
    require(!h.at("preload_codecs").get<bool>(), "pure upscaler reports preload_codecs=false");
    const auto& r = h.at("residency");
    require(!r.at("has_aux_stages").get<bool>() && r.at("aux_tier").get<std::string>() == "none",
            "pure upscaler reports has_aux_stages=false, aux_tier=none");
    require(r.at("spill_bytes").get<std::size_t>() == (std::size_t(2) << 30), "upscaler spill_bytes reported");
  }

  {
    std::lock_guard<std::mutex> lk(st_mu);
    live = {};
  }
  {
    const auto h = get_health(server.port());
    require(!h.at("preload_codecs").get<bool>() && !h.at("residency").at("aux_resident").get<bool>(),
            "unwound/unready state reports zeroed ResidencyStatus");
  }

  server.stop();
}

void test_health_null_residency_fallback() {
  const check::ScratchDir tmp("health_residency_null_cb");
  serve::RenderBackend backend;
  backend.preload_codecs = true;
  backend.models_dir = tmp.dir / "models";
  serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const auto h = get_health(server.port());
  require(h.at("preload_codecs").get<bool>(),
          "null residency_status callback falls back to backend.preload_codecs");
  require(h.contains("residency"), "residency object present even on null callback");
  server.stop();
}

void test_concurrent_health_and_status_updates_tsan() {
  const check::ScratchDir tmp("health_residency_tsan");
  std::mutex st_mu;
  engine::ResidencyStatus live{
      .has_aux_stages = true,
      .preload_requested = true,
      .aux_resident = true,
      .aux_tier = os::HostTier::host_pinned,
      .host_resident_bytes = std::size_t(12) << 30,
  };

  serve::RenderBackend backend;
  backend.preload_codecs = true;
  backend.models_dir = tmp.dir / "models";
  backend.residency = [&]() -> serve::ResidencyInfo {
    std::lock_guard<std::mutex> lk(st_mu);
    return to_info(live);
  };
  serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  serve::Server server(std::move(backend), std::move(opts));
  server.start();

  std::atomic<bool> stop{false};
  std::atomic<int> ok_reads{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&] {
      tela::serve_test::KeepAliveClient client(server.port(), 5000);
      for (int i = 0; i < 25; ++i) {
        const auto res = client.send_request("GET", "/health");
        if (res.status == 200) {
          const auto doc = nlohmann::json::parse(res.body);
          if (doc.contains("residency")) ok_reads.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  std::thread writer([&] {
    for (int i = 0; i < 200 && !stop.load(std::memory_order_acquire); ++i) {
      std::lock_guard<std::mutex> lk(st_mu);
      live.aux_resident = (i % 2) == 0;
      live.aux_tier = live.aux_resident ? os::HostTier::host_pinned : os::HostTier::disk;
      live.aux_evictions = static_cast<std::uint64_t>(i / 2);
      live.degraded_reason = live.aux_resident ? "" : "host_ram_insufficient";
    }
  });
  for (auto& th : readers) th.join();
  stop.store(true, std::memory_order_release);
  writer.join();
  server.stop();
  require(ok_reads.load() == 100, "all 100 concurrent /health reads succeeded with valid residency JSON");
  require(engine::residency_status(nullptr).aux_tier == os::HostTier::none,
          "null engine returns empty status");
}

}  // namespace

int main() {
  return check::run("health_residency", [] {
    test_health_lifecycle_and_families();
    test_health_null_residency_fallback();
    test_concurrent_health_and_status_updates_tsan();
  });
}
