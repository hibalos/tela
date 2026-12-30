#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/log.h"
#include "core/perf.h"
#include "engine/options.h"
#include "serve.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace cli = tela::cli;
namespace engine = tela::engine;
namespace perf = tela::perf;
using check::require;

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

struct ScopedPerfReset {
  bool prev_strict = perf::strict_fastpath();
  tela::ScopedLogSink quiet{[](tela::LogLevel, std::string_view, std::string_view) {}};

  explicit ScopedPerfReset(bool strict = false) noexcept {
    perf::set_strict_fastpath(strict);
    perf::state().reset();
    perf::state().clear_last_emitted();
  }
  ~ScopedPerfReset() noexcept {
    perf::set_strict_fastpath(prev_strict);
    perf::state().reset();
    perf::state().clear_last_emitted();
  }
  ScopedPerfReset(const ScopedPerfReset&) = delete;
  ScopedPerfReset& operator=(const ScopedPerfReset&) = delete;
};

constexpr std::array<const char*, 5> k_fusions = {
    "qkv_chunk", "quant_norm", "attn_gate", "swiglu_quant", "mlp_gate",
};

void test_all_fusions_graph_and_non_warn_passes_strict() {
  ScopedPerfReset guard(true);

  perf::State st;
  st.record_fusion("qkv_chunk", false, perf::OffReason{"rows<=32k", false});
  st.record_fusion("quant_norm", true);
  st.record_fusion("attn_gate", true);
  st.record_fusion("swiglu_quant", true);
  st.record_fusion("mlp_gate", true);
  st.record_graph_capture(412);
  st.record_graph_replay(412);
  st.set_field("ref_cache", "ON(steps=1..5,ref=33%)");
  st.pdl.record_launch(64);

  const std::string err = check::error_of([&] {
    st.emit({.streamed_blocks = 0, .total_blocks = 50, .cc = 120, .enc_ms = 100.0, .dit_ms = 200.0, .vae_ms = 50.0,
             .total_ms = 350.0});
  });
  require(err.empty(), "expected non-warn off (rows<=32k) to pass strict_fastpath, got: " + err);
  const auto lp = st.last_emitted();
  require(lp.has_value(), "last_emitted must be populated after emit()");
  require(contains(lp->summary, "qkv_chunk=OFF(rows<=32k)"), "summary missing qkv_chunk");
  require(contains(lp->summary, "quant_norm=ON"), "summary missing quant_norm");
  require(contains(lp->summary, "attn_gate=ON"), "summary missing attn_gate");
  require(contains(lp->summary, "swiglu_quant=ON"), "summary missing swiglu_quant");
  require(contains(lp->summary, "mlp_gate=ON"), "summary missing mlp_gate");
  require(contains(lp->summary, "ref_cache=ON(steps=1..5,ref=33%)"), "summary missing ref_cache");
  require(lp->cuda_graph == "ON(nodes=412,replays=2)", "unexpected cuda_graph: " + lp->cuda_graph);
  require(lp->warnings.empty(), "expected zero warnings, got: " + lp->warnings);

  for (perf::OffReason ok_off :
       {perf::k_off_user, perf::k_off_not_applicable, perf::k_off_single_step, perf::k_off_short_run,
        perf::k_off_gpu_limit, perf::OffReason{"progress_cb", false}}) {
    st.reset();
    st.record_graph_off(ok_off);
    const std::string g_err = check::error_of([&] { st.emit({.cc = 89}); });
    require(g_err.empty(), std::string("non-warn graph off (") + ok_off.label + ") threw: " + g_err);
  }
}

void test_strict_fastpath_throws_on_every_warn_trigger() {
  ScopedPerfReset guard(true);

  for (const char* name : k_fusions) {
    perf::State st;
    st.record_fusion(name, false, perf::k_off_fallback);
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    const std::string want = std::string(name) + "=OFF(fallback)";
    require(contains(err, "[tela:perf:strict]") && contains(err, want),
            "expected strict throw for " + want + ", got: '" + err + "'");
  }

  for (perf::OffReason warn_off :
       {perf::k_off_capture_failed, perf::k_off_low_vram, perf::k_off_streamed_blocks, perf::k_off_dynamic_layout,
        perf::k_off_default_stream, perf::k_off_no_staging}) {
    perf::State st;
    st.record_graph_off(warn_off);
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    const std::string want = std::string("cuda_graph=OFF(") + warn_off.label + ")";
    require(contains(err, "[tela:perf:strict]") && contains(err, want),
            "expected strict throw for " + want + ", got: '" + err + "'");
  }

  {
    perf::State st;
    st.record_graph_replay(256);
    st.record_graph_off(perf::k_off_capture_failed);
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    require(contains(err, "[tela:perf:strict]") && contains(err, "cuda_graph=ON(partial=capture_failed)"),
            "expected strict throw on partial capture_failed, got: '" + err + "'");
  }

  {
    perf::State st;
    st.record_text_eviction();
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    require(contains(err, "[tela:perf:strict]") && contains(err, "text_evictions=1"),
            "expected strict throw on text_evictions > 0, got: '" + err + "'");
  }

  {
    perf::State st;
    st.record_heap_park("vram_cap");
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    require(contains(err, "[tela:perf:strict]") && contains(err, "heap_parks=1 (vram_cap)"),
            "expected strict throw on heap_parks > 0, got: '" + err + "'");
  }

  {
    perf::State st;
    st.note("pageable_h2d", "fallback staging");
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    require(contains(err, "[tela:perf:strict]") && contains(err, "pageable_h2d(x1: fallback staging)"),
            "expected strict throw on fallback note(), got: '" + err + "'");
  }

  {
    perf::set_strict_fastpath(false);
    perf::State st;
    st.note("pageable_h2d", "non-strict warning only");
    const std::string err = check::error_of([&] { st.emit({.cc = 89}); });
    require(err.empty(), "non-strict emit must not throw, got: '" + err + "'");
  }

  {
    perf::set_strict_fastpath(false);
    {
      perf::StrictFastpathScope sc(true);
      require(perf::strict_fastpath(), "StrictFastpathScope(true) must enable strict_fastpath");
    }
    require(!perf::strict_fastpath(), "StrictFastpathScope exit must restore strict_fastpath");
  }
}

void test_env_and_cli_flag_parsing() {
  {
    check::EnvGuard env("TELA_STRICT_FASTPATH", "1");
    engine::Options opts{};
    engine::apply_env_defaults(opts);
    require(opts.is_strict_fastpath, "TELA_STRICT_FASTPATH=1 must default is_strict_fastpath=true");

    const std::array<std::string_view, 1> off_pair = {"strict-fastpath=off"};
    engine::Options overridden = engine::parse(off_pair);
    engine::apply_env_defaults(overridden);
    require(!overridden.is_strict_fastpath, "explicit strict-fastpath=off must override TELA_STRICT_FASTPATH=1");
  }
  {
    check::EnvGuard env("TELA_STRICT_FASTPATH", "");
    engine::Options opts{};
    engine::apply_env_defaults(opts);
    require(!opts.is_strict_fastpath, "unset TELA_STRICT_FASTPATH must default is_strict_fastpath=false");

    const std::array<std::string_view, 1> on_pair = {"strict-fastpath=on"};
    engine::Options enabled = engine::parse(on_pair);
    engine::apply_env_defaults(enabled);
    require(enabled.is_strict_fastpath, "strict-fastpath=on must enable is_strict_fastpath");
  }

  const cli::ServeConfig cfg_on = cli::parse_serve_args({"--strict-fastpath"});
  require(cli::find_option_value(cfg_on.engine_options, "strict-fastpath") == "on",
          "serve --strict-fastpath must set strict-fastpath=on");
  require(cli::serves_strict_fastpath(cfg_on.engine_options),
          "serves_strict_fastpath must resolve true for --strict-fastpath");

  const cli::ServeConfig cfg_off = cli::parse_serve_args({"--strict-fastpath", "--strict-fastpath", "off"});
  require(cli::find_option_value(cfg_off.engine_options, "strict-fastpath") == "off",
          "serve --strict-fastpath off must override to strict-fastpath=off");
  require(!cli::serves_strict_fastpath(cfg_off.engine_options),
          "serves_strict_fastpath must resolve false for --strict-fastpath off");
}

void test_serve_health_perf_exposure_survives_run_scope() {
  ScopedPerfReset guard(false);
  const check::ScratchDir tmp("fastpath_contracts_health");

  const cli::ServeConfig strict_cfg = cli::parse_serve_args({"--strict-fastpath"});
  tela::serve::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.strict_fastpath = cli::serves_strict_fastpath(strict_cfg.engine_options);
  tela::serve::ServerOptions opts;
  opts.work_dir = tmp.dir / "work";
  tela::serve::Server server(std::move(backend), std::move(opts));
  server.start();
  const int port = server.port();

  {
    const auto res = tela::serve_test::get(port, "/health", {}, 10000);
    require(res.status == 200, "initial GET /health failed");
    const auto h = nlohmann::json::parse(res.body);
    require(h.contains("perf") && !h.at("perf").at("has_render").get<bool>(),
            "initial /health perf.has_render must be false");
    require(h.at("perf").at("strict_fastpath").get<bool>(),
            "backend.strict_fastpath=true must be reported in /health even when global flag is false");
  }

  {
    perf::RunScope scope;
    for (const char* name : k_fusions) perf::state().record_fusion(name, true);
    perf::state().record_graph_capture(320);
    perf::state().record_graph_replay(320);
    perf::state().pdl.record_launch(128);
    perf::state().note("demo_note", "synthetic");
    perf::state().emit({.cc = 120, .dit_ms = 50.0, .total_ms = 100.0});
  }

  {
    const auto res = tela::serve_test::get(port, "/health", {}, 10000);
    require(res.status == 200, "post-render GET /health failed");
    const auto h = nlohmann::json::parse(res.body);
    const auto& p = h.at("perf");
    require(p.at("has_render").get<bool>(), "post-render perf.has_render must be true after RunScope exit");
    require(p.at("strict_fastpath").get<bool>(), "strict_fastpath=true must remain reported in /health");
    require(p.at("cuda_graph").get<std::string>() == "ON(nodes=320,replays=2)",
            "health cuda_graph mismatch: " + p.at("cuda_graph").get<std::string>());
    require(p.at("pdl").get<std::string>() == "ON(launches=128)", "health pdl mismatch");
    require(p.at("fusions").at("swiglu_quant").get<std::string>() == "ON", "health fusion mismatch");
    require(p.at("notes").size() == 1 && p.at("notes")[0].at("tag").get<std::string>() == "demo_note",
            "health notes mismatch");
    require(contains(p.at("warnings").get<std::string>(), "demo_note"), "health warnings mismatch");
  }

  server.stop();
}

void test_state_multithreaded_tsan() {
  ScopedPerfReset guard(false);
  perf::State st;

  constexpr int k_threads = 8;
  constexpr int k_iters = 64;
  std::barrier sync_point(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);

  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      try {
        sync_point.arrive_and_wait();
        const bool want_strict = (t & 1) == 0;
        perf::StrictFastpathScope tls_guard(want_strict);
        for (int i = 0; i < k_iters; ++i) {
          if (perf::strict_fastpath() != want_strict) failures.fetch_add(1, std::memory_order_relaxed);
          const char* fname = k_fusions[static_cast<std::size_t>((t + i) % int(k_fusions.size()))];
          st.record_fusion(fname, (i & 1) == 0, perf::OffReason{"rows<=32k", false});
          if ((t & 1) == 0) st.record_graph_replay(400);
          else st.record_graph_off(perf::k_off_single_step);
          st.pdl.record_launch(1);
          st.set_field("ref_cache", "ON");
          if (i % 8 == 0) {
            perf::StrictFastpathScope quiet_emit(false);
            if (i % 16 == 0) st.note("mt_note", "stress");
            st.emit({.cc = 120, .dit_ms = 12.0, .total_ms = 20.0});
          }
          if (perf::strict_fastpath() != want_strict) failures.fetch_add(1, std::memory_order_relaxed);
          const std::string line = st.format_summary({.cc = 120});
          const std::string warns = st.format_warnings();
          const auto lp = st.last_emitted();
          if (!contains(line, "[tela:perf]") || (lp.has_value() && !contains(lp->summary, "[tela:perf]"))) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
          (void)warns;
        }
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& th : threads) th.join();

  require(failures.load(std::memory_order_relaxed) == 0, "multithreaded perf::State stress had failures");
  const perf::Snapshot snap = st.snapshot();
  require(snap.graph.replays > 0, "expected graph replays recorded");
  require(snap.pdl_launches == std::size_t(k_threads * k_iters), "pdl_launches atomic sum mismatch");
  require(st.last_emitted().has_value(), "expected last_emitted populated");
}

}

int main() {
  return check::run("fastpath_contracts", [] {
    test_all_fusions_graph_and_non_warn_passes_strict();
    test_strict_fastpath_throws_on_every_warn_trigger();
    test_env_and_cli_flag_parsing();
    test_serve_health_perf_exposure_survives_run_scope();
    test_state_multithreaded_tsan();
  });
}
