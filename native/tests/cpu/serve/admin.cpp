#include "common/test_support.h"
#include "core/os.h"
#include "core/perf.h"
#include "serve/admin.h"
#include "serve/auth.h"
#include "serve/protocol.h"
#include "serve/routes.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
namespace auth = tela::serve::auth;
using check::require;

void test_server_gate_and_request_pin_tsan() {
    serve::ServerGate gate(false);
    require(gate.phase() == serve::ServerPhase::loading, "initial phase loading");
    require(serve::name_of(gate.phase()) == "loading", "name_of loading");
    require(!gate.try_admit(), "cannot admit while loading");

    gate.set_ready(true);
    require(gate.phase() == serve::ServerPhase::ready, "phase ready");
    {
        serve::RequestPin p1 = gate.try_admit();
        require(bool(p1) && gate.in_flight() == 1, "admit pin 1");
        serve::RequestPin p2 = std::move(p1);
        require(!bool(p1) && bool(p2) && gate.in_flight() == 1, "move pin keeps count 1");
        p2.release();
        require(!bool(p2) && gate.in_flight() == 0, "explicit release drops count to 0");
    }

    constexpr int k_workers = 8;
    constexpr int k_iters = 400;
    std::barrier start_gate(k_workers + 1);
    std::atomic<int> admitted_total{0};
    std::atomic<bool> stop_workers{false};
    std::vector<std::thread> workers;

    for (int w = 0; w < k_workers; ++w) {
        workers.emplace_back([&] {
            start_gate.arrive_and_wait();
            for (int i = 0; i < k_iters && !stop_workers.load(std::memory_order_acquire); ++i) {
                serve::RequestPin pin = gate.try_admit();
                if (pin) {
                    require(gate.in_flight() >= 1, "in_flight must be >= 1 while pin held");
                    admitted_total.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::yield();
                    pin.release();
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }

    start_gate.arrive_and_wait();
    for (int cycle = 0; cycle < 16; ++cycle) {
        require(gate.start_drain(), "start_drain failed");
        require(gate.phase() == serve::ServerPhase::draining, "phase must be draining");
        require(gate.wait_drain(std::chrono::milliseconds(5000)), "wait_drain timed out");
        require(gate.in_flight() == 0, "in_flight must be 0 after drain");
        require(gate.resume(), "resume failed");
        require(gate.phase() == serve::ServerPhase::ready, "phase must return to ready");
    }

    stop_workers.store(true, std::memory_order_release);
    for (auto& t : workers) t.join();
    require(gate.in_flight() == 0, "in_flight must be 0 after workers exit");
    require(admitted_total.load(std::memory_order_relaxed) >= 0, "admitted count valid");

    gate.start_stop();
    require(!gate.resume(), "resume must fail once start_stop began");
    require(!gate.try_admit(), "cannot admit after start_stop");

    std::thread stopper([&] { gate.set_stopped(); });
    require(gate.wait_stopped(std::chrono::milliseconds(5000)), "wait_stopped timed out");
    stopper.join();
    require(gate.phase() == serve::ServerPhase::stopped && serve::name_of(gate.phase()) == "stopped",
            "final phase must be stopped");
    require(!gate.start_drain(), "cannot drain once stopped");
}

void test_histogram_and_metrics_prometheus() {
    serve::Histogram hist(std::array<double, 4>{0.1, 0.5, 1.0, 5.0});
    require(hist.count() == 0 && hist.sum_s() == 0.0 && hist.quantile(0.5) == 0.0,
            "empty histogram invariants");
    require(hist.bounds().size() == 4, "bounds size mismatch");

    hist.observe(std::numeric_limits<double>::quiet_NaN());
    require(hist.count() == 0, "NaN must be ignored");
    hist.observe(-1.0);
    require(hist.count() == 1 && hist.bucket_at(0) == 1 && hist.sum_s() == 0.0,
            "negative value must clamp to 0");
    hist.observe(0.25);
    hist.observe(0.75);
    hist.observe(2.5);
    hist.observe(10.0);
    require(hist.count() == 5, "count mismatch");
    require(hist.bucket_at(0) == 1 && hist.bucket_at(1) == 1 && hist.bucket_at(2) == 1 &&
                hist.bucket_at(3) == 1 && hist.bucket_at(4) == 1,
            "per-bucket counts mismatch");
    require(std::abs(hist.sum_s() - 13.5) < 1e-9, "sum_s mismatch");
    const double p50 = hist.quantile(0.5);
    require(p50 >= 0.5 && p50 <= 1.0, "p50 out of expected bucket");

    serve::Metrics metrics;
    constexpr int k_threads = 8;
    constexpr int k_obs = 250;
    std::barrier gate(k_threads);
    std::vector<std::thread> threads;
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < k_obs; ++i) {
                metrics.observe_queue_wait(0.02);
                metrics.observe_e2e(1.5);
                metrics.record_request(serve::RouteId::videos_create, 202);
                if (i == 0 && t == 0) {
                    metrics.record_rejection(serve::RejectReason::queue_full);
                    metrics.record_cancellation();
                    metrics.record_render();
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    require(metrics.e2e().count() == static_cast<std::uint64_t>(k_threads * k_obs),
            "concurrent e2e count mismatch");
    require(metrics.queue_wait().count() == static_cast<std::uint64_t>(k_threads * k_obs),
            "concurrent queue_wait count mismatch");
    require(metrics.requests_total() == static_cast<std::uint64_t>(k_threads * k_obs),
            "concurrent requests_total mismatch");
    require(metrics.rejection_count(serve::RejectReason::queue_full) == 1, "rejection count mismatch");
    require(metrics.cancellations_total() == 1 && metrics.renders_total() == 1,
            "cancellation/render count mismatch");

    metrics.set_draining(true);
    require(metrics.is_draining(), "is_draining true");
    metrics.set_draining(false);
    require(!metrics.is_draining(), "is_draining false");

    require(serve::Metrics::escape_label("a\"b\\c\nd\re") == "a\\\"b\\\\c\\nd\\re",
            "escape_label must escape quotes, backslashes, LF, CR");

    const serve::MetricsSnapshot snap{
        .ready = true,
        .jobs_queued = 3,
        .jobs_active = 1,
        .active_connections = 12,
        .active_sse_streams = 4,
        .vram_free_bytes = std::uint64_t{8} << 30,
        .vram_total_bytes = std::uint64_t{24} << 30,
        .work_dir_bytes = std::uint64_t{512} << 20,
    };
    const serve::HttpResponse prom = serve::format_metrics_response(metrics, snap);
    require(prom.status == 200 && prom.content_type.starts_with("text/plain; version=0.0.4"),
            "metrics response content type");
    for (const char* needle : {
             "tela_jobs_queued 3",
             "tela_jobs_active 1",
             "tela_requests_total{route=\"videos_create\",status=\"202\"} 2000",
             "tela_rejections_total{reason=\"queue_full\"} 1",
             "tela_job_duration_seconds_bucket{le=\"+Inf\"} 2000",
             "tela_job_duration_seconds_count 2000",
             "tela_active_connections 12",
             "tela_active_sse_streams 4",
             "tela_vram_free_bytes 8589934592",
             "tela_vram_total_bytes 25769803776",
             "tela_work_dir_bytes 536870912",
         }) {
        require(prom.body.find(needle) != std::string::npos,
                std::string("missing prometheus line: ") + needle);
    }
}

void test_livez_readyz_and_health_formatters() {
    const serve::HttpResponse livez = serve::format_livez_response();
    require(livez.status == 200, "livez status 200");
    const auto lj = serve::parse_json_object(livez.body);
    require(lj.at("status") == "ok" && lj.at("alive") == true, "livez JSON mismatch");

    const serve::HttpResponse r_loading =
        serve::format_readyz_response({serve::ServerPhase::loading, false, false});
    require(r_loading.status == 503, "loading readyz must be 503");

    const serve::HttpResponse r_start_free =
        serve::format_readyz_response({serve::ServerPhase::loading, true, true});
    require(r_start_free.status == 200, "start_free parked readyz must be 200");
    require(serve::parse_json_object(r_start_free.body).at("ready") == true, "start_free ready=true");

    const serve::HttpResponse r_draining =
        serve::format_readyz_response({serve::ServerPhase::draining, true, true});
    require(r_draining.status == 503, "draining readyz must be 503 even under start_free");
    require(serve::parse_json_object(r_draining.body).at("status") == "draining",
            "draining status mismatch");

    serve::HealthSnapshot hs;
    hs.phase = serve::ServerPhase::ready;
    hs.gpu_name = "RTX Test";
    hs.vram_free_mb = 12000;
    hs.vram_total_mb = 24000;
    hs.vram_loaded = true;
    hs.idle_unload_s = 300;
    hs.preload_codecs = true;
    hs.has_live_residency = true;
    hs.residency = {
        .has_aux_stages = true,
        .preload_requested = true,
        .aux_resident = false,
        .aux_tier = tela::os::HostTier::disk,
        .host_resident_bytes = std::size_t{2} << 30,
        .spill_bytes = std::size_t{4} << 30,
        .aux_evictions = 3,
        .heap_parks = 2,
        .degraded_reason = "host_ram_insufficient",
    };
    hs.renders_total = 7;
    hs.jobs_queued = 2;
    hs.jobs_active = 1;

    const serve::HttpResponse health = serve::format_health_response(hs);
    require(health.status == 200, "health status 200");
    const auto hj = serve::parse_json_object(health.body);
    require(hj.at("ok") == true && hj.at("ready") == true && hj.at("vram_loaded") == true,
            "health core fields mismatch");
    require(hj.at("vram_free_mb") == 12000 && hj.at("vram_total_mb") == 24000,
            "health vram fields mismatch");
    require(hj.at("preload_codecs") == false,
            "degraded aux_resident=false must report root preload_codecs=false");
    const auto& r = hj.at("residency");
    require(r.at("has_aux_stages") == true && r.at("preload_requested") == true &&
                r.at("aux_resident") == false && r.at("aux_tier") == "disk" &&
                r.at("aux_evictions") == 3 && r.at("heap_parks") == 2 &&
                r.at("degraded_reason") == "host_ram_insufficient",
            "health residency block mismatch");
}

void test_auth_and_error_envelope() {
    require(auth::keys_match("secret-1", "secret-1"), "exact match");
    require(!auth::keys_match("secret-1", "secret-2"), "mismatch");
    require(!auth::keys_match("secret", "secret-1"), "prefix mismatch");

    require(auth::presented_key("from-x", "Bearer from-auth") == "from-x",
            "x-api-key takes precedence over Authorization");
    require(auth::presented_key("", "BeArEr tok_123") == "tok_123",
            "case-insensitive Bearer scheme");
    require(auth::presented_key("", "Bearer\ttok_tab") == "tok_tab", "tab separator after Bearer");
    require(auth::presented_key("", "Basic abc").empty(), "Basic rejected");

    require(auth::is_authorized("k1", "/v1/videos", "k1", ""), "authorized via x-api-key");
    require(auth::is_authorized("k1", "/v1/videos", "", "bEaReR k1"), "authorized via Bearer");
    require(!auth::is_authorized("k1", "/v1/videos", "wrong", "Bearer k1"),
            "wrong x-api-key must not fall back to valid Bearer");
    require(auth::is_authorized("k1", "/health", "", ""), "/health does not require key");
    require(auth::is_authorized("k1", "/livez", "", ""), "/livez does not require key");
    require(auth::is_authorized("k1", "/metrics", "", ""), "/metrics does not require key");
    require(!auth::is_authorized("k1", "/free", "", ""), "/free requires key");
    require(!auth::is_authorized("k1", "/render", "", ""), "/render requires key");

    const serve::HttpResponse unauth =
        serve::openai_error_response(401, "missing or invalid API key", std::nullopt,
                                     auth::k_invalid_api_key_code);
    require(unauth.status == 401, "401 status");
    bool has_www_auth = false;
    for (const auto& [k, v] : unauth.headers) {
        if (k == "WWW-Authenticate" && v == "Bearer") has_www_auth = true;
    }
    require(has_www_auth, "401 response must set WWW-Authenticate: Bearer");
    const auto ej = serve::parse_json_object(unauth.body).at("error");
    require(ej.at("type") == "authentication_error" && ej.at("code") == "invalid_api_key",
            "401 error envelope mismatch");

    require(auth::is_loopback_host("127.0.0.1") && auth::is_loopback_host("LOCALHOST") &&
                auth::is_loopback_host("::1") && auth::is_loopback_host("[::1]"),
            "loopback hosts");
    require(!auth::is_loopback_host("0.0.0.0") && !auth::is_loopback_host("192.168.1.5") &&
                !auth::is_loopback_host("127.0.0.256"),
            "non-loopback hosts");

    const check::ScratchDir tmp("serve_admin_auth");
    const fs::path key_file = tmp.dir / "api.key";
    check::write_text(key_file, "  file-tok-99 \r\n");
    require(auth::resolve_key(false, "", true, key_file.string(), "") == "file-tok-99",
            "api-key-file trimmed");
    require(!check::error_of([&] { (void)auth::resolve_key(true, "a", true, key_file.string(), ""); })
                 .empty(),
            "inline + file conflict");
    require(!check::error_of([&] { (void)auth::resolve_key(false, "", true, tmp.dir.string(), ""); })
                 .empty(),
            "directory key file rejected");
}

void test_routes_matrix() {
    constexpr std::size_t k_upload_cap = std::size_t{256} << 20;
    struct Row {
        std::string_view method;
        std::string_view path;
        serve::RouteId id;
        std::string_view param;
        bool fast;
        bool need_auth;
        std::size_t max_body;
    };
    const Row rows[] = {
        {"OPTIONS", "/v1/videos", serve::RouteId::options_any, "", true, false, serve::k_control_max_body_bytes},
        {"GET", "/livez", serve::RouteId::livez, "", true, false, serve::k_control_max_body_bytes},
        {"GET", "/readyz", serve::RouteId::readyz, "", true, false, serve::k_control_max_body_bytes},
        {"GET", "/health", serve::RouteId::health, "", true, false, serve::k_control_max_body_bytes},
        {"GET", "/metrics", serve::RouteId::metrics, "", true, false, serve::k_control_max_body_bytes},
        {"GET", "/v1/models", serve::RouteId::models_list, "", true, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/models/h3-int8", serve::RouteId::models_get, "h3-int8", true, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/refmods", serve::RouteId::refmods_list, "", true, true, serve::k_control_max_body_bytes},
        {"POST", "/free", serve::RouteId::free_vram, "", false, true, serve::k_control_max_body_bytes},
        {"POST", "/v1/images/generations", serve::RouteId::images_generations, "", false, true, k_upload_cap},
        {"POST", "/v1/images/edits", serve::RouteId::images_edits, "", false, true, k_upload_cap},
        {"GET", "/v1/images/img_1/content", serve::RouteId::images_content, "img_1", false, true, serve::k_control_max_body_bytes},
        {"POST", "/v1/videos", serve::RouteId::videos_create, "", false, true, k_upload_cap},
        {"POST", "/v1/videos/vid_9/remix", serve::RouteId::videos_remix, "vid_9", false, true, k_upload_cap},
        {"GET", "/v1/videos", serve::RouteId::videos_list, "", true, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/videos/vid_9", serve::RouteId::videos_get, "vid_9", true, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/videos/vid_9/content", serve::RouteId::videos_content, "vid_9", false, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/videos/vid_9/preview", serve::RouteId::videos_preview, "vid_9", true, true, serve::k_control_max_body_bytes},
        {"GET", "/v1/videos/vid_9/events", serve::RouteId::videos_events, "vid_9", false, true, serve::k_control_max_body_bytes},
        {"DELETE", "/v1/videos/vid_9", serve::RouteId::videos_delete, "vid_9", false, true, serve::k_control_max_body_bytes},
        {"POST", "/render", serve::RouteId::legacy_render, "", false, true, k_upload_cap},
    };
    for (const Row& r : rows) {
        const serve::RouteMatch m = serve::match_route(r.method, r.path);
        require(m.id == r.id && m.param == r.param,
                "route match mismatch for " + std::string(r.method) + " " + std::string(r.path));
        require(serve::is_fast_route(m.id) == r.fast,
                "is_fast_route mismatch for " + std::string(r.path));
        require(serve::requires_auth(m.id) == r.need_auth,
                "requires_auth mismatch for " + std::string(r.path));
        require(serve::route_max_body_bytes(m.id, k_upload_cap) == r.max_body,
                "route_max_body_bytes mismatch for " + std::string(r.path));
    }

    require(serve::match_route("GET", "/v1/videos/a/b").id == serve::RouteId::unknown,
            "multi-segment id must not match");
    require(serve::match_route("PUT", "/v1/videos").id == serve::RouteId::unknown,
            "unsupported method must be unknown");

    require(serve::allowed_methods_for_path("/v1/videos") == "GET, POST", "405 allow /v1/videos");
    require(serve::allowed_methods_for_path("/v1/videos/v1") == "GET, DELETE",
            "405 allow /v1/videos/{id}");
    require(serve::allowed_methods_for_path("/free") == "POST", "405 allow /free");
    require(serve::allowed_methods_for_path("/render", true) == "POST",
            "405 allow /render enabled");
    require(serve::allowed_methods_for_path("/render", false).empty(),
            "404 /render when legacy disabled");
    require(serve::allowed_methods_for_path("/does/not/exist").empty(), "404 unknown path");
}

}  // namespace

int main() {
    return check::run("serve_admin", [] {
        test_server_gate_and_request_pin_tsan();
        test_histogram_and_metrics_prometheus();
        test_livez_readyz_and_health_formatters();
        test_auth_and_error_envelope();
        test_routes_matrix();
    });
}
