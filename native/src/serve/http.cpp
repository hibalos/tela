#include "serve/http.h"

#include "core/base64.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <utility>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_cors_allow_methods = "GET, POST, DELETE, OPTIONS";
constexpr std::string_view k_cors_allow_headers =
    "Authorization, Content-Type, X-API-Key, X-Request-Id, OpenAI-Organization, OpenAI-Project, "
    "x-stainless-arch, x-stainless-lang, x-stainless-os, x-stainless-package-version, "
    "x-stainless-retry-count, x-stainless-runtime, x-stainless-runtime-version, x-stainless-timeout";

std::uint64_t next_random_tag() noexcept {
    static std::atomic<std::uint64_t> mix{0x9e3779b97f4a7c15ULL};
    std::uint64_t x = mix.fetch_add(0x9e3779b97f4a7c15ULL, std::memory_order_relaxed);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

AsyncServerOptions make_server_options(const ServerOptions& cfg) {
    const ResolvedThreadCounts tc = resolve_thread_counts(cfg);
    AsyncServerOptions opts;
    opts.max_connections = std::max(1, cfg.max_connections);
    opts.max_body_bytes = std::max<std::size_t>(1, cfg.max_body_mb) << 20;
    opts.reactor_shards = tc.reactor_shards;
    opts.parse_threads = tc.parse_threads;
    return opts;
}

JobStoreConfig make_job_store_config(const ServerOptions& cfg, const RenderBackend& backend) {
    JobStoreConfig jc;
    jc.max_jobs = std::max<std::size_t>(1, cfg.max_video_jobs);
    jc.max_image_artifacts = std::max<std::size_t>(1, cfg.max_image_artifacts);
    jc.max_work_mb = cfg.max_work_mb;
    jc.job_ttl_s = cfg.job_ttl_s;
    jc.allow_cancel_in_progress =
        cfg.allow_cancel_in_progress && static_cast<bool>(backend.cancel_hook);
    return jc;
}

RenderRouterConfig make_router_config(const ServerOptions& cfg) {
    RenderRouterConfig rc;
    rc.start_free = cfg.start_free;
    rc.initially_ready = cfg.initially_ready;
    rc.idle_unload_s = cfg.idle_unload_s;
    rc.idle_unload_ms = cfg.idle_unload_ms;
    rc.drain_timeout_s = cfg.drain_timeout_s;
    rc.virtual_clock = cfg.virtual_clock;
    return rc;
}

RenderBackend configure_backend(RenderBackend backend, const ServerOptions& cfg) {
    if (backend.log_format == "text" && cfg.log_format == "json") {
        backend.log_format = cfg.log_format;
    }
    if (!backend.log_sink && cfg.log_sink) {
        backend.log_sink = cfg.log_sink;
    }
    return backend;
}

bool has_forbidden_modifier_char(std::string_view text) noexcept {
    for (unsigned char ch : text) {
        if (ch < 0x20 || ch == 0x7F || ch == ':' || ch == '/' || ch == '\\') return true;
    }
    return false;
}

std::string take_json_geometry_dim(nlohmann::json& j, const char* key) {
    const auto& v = j[key];
    std::string out;
    if (v.is_string()) {
        out = v.get<std::string>();
    } else if (v.is_number_integer() && !v.is_boolean()) {
        if (v.is_number_unsigned()) {
            const std::uint64_t u = v.get<std::uint64_t>();
            if (u == 0 || u > 16384u) {
                throw cli::BadRequest("'" + std::string(key) + "' must be in 1..16384", key);
            }
            out = std::to_string(u);
        } else {
            const std::int64_t iv = v.get<std::int64_t>();
            if (iv <= 0 || iv > 16384) {
                throw cli::BadRequest("'" + std::string(key) + "' must be in 1..16384", key);
            }
            out = std::to_string(iv);
        }
    } else {
        throw cli::BadRequest("'" + std::string(key) + "' must be a positive integer", key);
    }
    j.erase(key);
    return out;
}

std::optional<nlohmann::json> find_model_entry(const nlohmann::json& list,
                                               std::string_view model_id,
                                               std::string_view default_model) {
    if (auto found = cli::find_model_entry(list, model_id)) return found;
    const std::string low = parse::ascii_lower(model_id);
    if ((low == "default" || low == "tela") && !default_model.empty()) {
        return cli::find_model_entry(list, default_model);
    }
    return std::nullopt;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string percent_decode(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '+') {
            out.push_back(' ');
        } else if (raw[i] == '%' && i + 2 < raw.size()) {
            const int hi = hex_nibble(raw[i + 1]);
            const int lo = hex_nibble(raw[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            } else {
                out.push_back(raw[i]);
            }
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

}  // namespace

ResolvedThreadCounts resolve_thread_counts(const ServerOptions& cfg) noexcept {
    const unsigned hw = std::thread::hardware_concurrency();
    const auto resolve = [hw](int configured, unsigned divisor) noexcept {
        return configured > 0 ? configured : static_cast<int>(std::max<unsigned>(1u, hw / divisor));
    };
    return ResolvedThreadCounts{
        resolve(cfg.reactor_shards, 8u),
        resolve(cfg.parse_threads, 2u),
        resolve(cfg.io_threads, 4u),
    };
}

Server::Server(RenderBackend backend_in, ServerOptions options_in, Clock* external_clock)
    : config_(std::move(options_in)),
      clock_(external_clock != nullptr ? *external_clock : owned_clock_),
      gate_(config_.initially_ready || config_.start_free),
      io_pool_(resolve_thread_counts(config_).io_threads, "serve_io"),
      jobs_(clock_, make_job_store_config(config_, backend_in), &io_pool_),
      router_(clock_, jobs_, metrics_, configure_backend(std::move(backend_in), config_),
              make_router_config(config_)),
      http_(make_server_options(config_), *this) {
    if (auth::has_crlf(config_.cors_origin)) {
        throw ServeError(400, "cors_origin must not contain CR or LF characters", "cors_origin");
    }
    if (auth::has_crlf(config_.api_key)) {
        throw ServeError(400, "api_key must not contain CR or LF characters", "api_key");
    }
    if (config_.work_dir.empty()) {
        const std::string leaf =
            "tela_serve_" + std::to_string(os::process_id()) + "_" +
            std::to_string(static_cast<unsigned long long>(next_random_tag()));
        work_dir_ = fs::temp_directory_path() / parse::path_from_utf8(leaf);
        owns_work_dir_ = true;
    } else {
        work_dir_ = config_.work_dir;
    }
    fs::create_directories(work_dir_);
}

Server::~Server() noexcept { stop(); }

bool Server::bind() { return bind(config_.host, config_.port); }

bool Server::bind(std::string_view host, int port) {
    std::lock_guard lk(stop_mu_);
    if (stopped_ || stopping_) return false;
    if (bound_) return true;
    config_.host = std::string(host);
    config_.port = port;
    bound_ = http_.bind(host, port);
    return bound_;
}

void Server::start() {
    std::unique_lock lk(stop_mu_);
    if (stopped_ || stopping_ || started_) return;
    if (!bound_) {
        if (!http_.bind(config_.host, config_.port)) {
            throw std::runtime_error("serve: failed to bind " + config_.host + ":" +
                                     std::to_string(config_.port));
        }
        bound_ = true;
    }
    started_ = true;
    try {
        router_.start();
        http_.start();
    } catch (...) {
        started_ = false;
        lk.unlock();
        router_.stop();
        throw;
    }
}

void Server::run(const std::atomic<bool>* external_stop) {
    start();
    if (external_stop == nullptr) {
        std::unique_lock lk(stop_mu_);
        stop_cv_.wait(lk, [&] { return stopped_; });
        return;
    }
    while (!external_stop->load(std::memory_order_acquire)) {
        std::unique_lock lk(stop_mu_);
        if (stop_cv_.wait_for(lk, std::chrono::milliseconds(25), [&] { return stopped_; })) {
            return;
        }
        if (!http_.is_running()) break;
    }
    stop();
}

void Server::set_ready(bool ready) noexcept {
    gate_.set_ready(ready);
    router_.set_ready(ready);
}

void Server::set_default_model(std::string model) { router_.set_default_model(std::move(model)); }

bool Server::start_drain() noexcept {
    const bool ok = gate_.start_drain();
    metrics_.set_draining(true);
    (void)router_.start_drain();
    return ok;
}

bool Server::wait_drain(std::chrono::milliseconds timeout_ms) noexcept {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::max(std::chrono::milliseconds(0), timeout_ms);
    if (!gate_.wait_drain(timeout_ms)) return false;
    const auto now = std::chrono::steady_clock::now();
    const auto remaining =
        now < deadline
            ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            : std::chrono::milliseconds(0);
    return router_.wait_drain(remaining);
}

bool Server::resume() noexcept {
    const bool ok = gate_.resume();
    if (ok) {
        metrics_.set_draining(false);
        (void)router_.resume();
    }
    return ok;
}

void Server::stop() noexcept {
    {
        std::unique_lock lk(stop_mu_);
        if (stopped_) return;
        if (stopping_) {
            stop_cv_.wait(lk, [&] { return stopped_; });
            return;
        }
        stopping_ = true;
    }

    gate_.start_stop();
    metrics_.set_draining(true);
    http_.stop_accept();

    router_.cancel_active();

    jobs_.stop();

    http_.stop();

    router_.stop();

    io_pool_.stop();
    gate_.set_stopped();
    if (owns_work_dir_) {
        std::error_code ec;
        fs::remove_all(work_dir_, ec);
    }

    {
        std::lock_guard lk(stop_mu_);
        stopped_ = true;
    }
    stop_cv_.notify_all();
}

bool Server::is_fast(const HttpRequest& req) const noexcept {
    return is_fast_route(match_route(req.method, req.path).id);
}

std::size_t Server::max_body_bytes(const HttpRequest& head) const noexcept {
    const std::size_t upload_cap = std::max<std::size_t>(1, config_.max_body_mb) << 20;
    return route_max_body_bytes(match_route(head.method, head.path).id, upload_cap);
}

std::string Server::format_error_body(std::string_view, int status,
                                      std::string_view message) const {
    return openai_error_json(status, message)
        .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void Server::on_reject(int status) noexcept {
    if (status == 413) {
        metrics_.record_rejection(RejectReason::payload_too_large);
    } else if (status == 503) {
        metrics_.record_rejection(RejectReason::overloaded);
    } else if (status == 400 || status == 411) {
        metrics_.record_rejection(RejectReason::bad_request);
    }
}

HttpResponse Server::on_fast(const HttpRequest& req) {
    const fetch::ScopedOffline no_remote_fetch;
    const auto t0 = clock_.steady_now();
    const RouteMatch route = match_route(req.method, req.path);

    bool req_id_ok = true;
    const std::string req_id = resolve_request_id(req, req_id_ok);
    HttpResponse res;
    if (!req_id_ok) {
        metrics_.record_rejection(RejectReason::bad_request);
        res = fail(400, "invalid X-Request-Id header", {}, std::nullopt, "X-Request-Id");
    } else if (route.id == RouteId::options_any) {
        res.status = 204;
        res.content_type.clear();
    } else if (!check_auth(req, route.id)) {
        metrics_.record_rejection(RejectReason::unauthorized);
        res = fail(401, "missing or invalid API key", {}, auth::k_invalid_api_key_code);
    } else {
        try {
            switch (route.id) {
                case RouteId::livez: res = format_livez_response(); break;
                case RouteId::readyz: res = format_readyz_response(ready_snapshot()); break;
                case RouteId::health: res = format_health_response(health_snapshot()); break;
                case RouteId::metrics:
                    res = format_metrics_response(metrics_, metrics_snapshot());
                    break;
                case RouteId::models_list: res = on_models({}); break;
                case RouteId::models_get: res = on_models(route.param); break;
                case RouteId::refmods_list: res = on_refmods(); break;
                case RouteId::videos_list: res = on_videos_list(req); break;
                case RouteId::videos_get: res = on_videos_get(route.param); break;
                case RouteId::videos_preview: res = on_videos_preview(route.param); break;
                default: res = make_not_found_or_405(req.method, req.path); break;
            }
        } catch (const ServeError& e) {
            res = fail(e.status, e.what(), e.headers,
                       e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                       e.param ? std::optional<std::string_view>(*e.param) : std::nullopt);
        } catch (const cli::BadRequest& e) {
            res = fail(e.status, e.what(), {},
                       e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                       e.param ? std::optional<std::string_view>(*e.param) : std::nullopt);
        } catch (const parse::ValidationError& e) {
            res = fail(400, e.what(), {}, std::nullopt,
                       e.param.empty() ? std::nullopt : std::optional<std::string_view>(e.param));
        } catch (const std::exception& e) {
            res = fail(500, e.what());
        }
    }

    apply_base_headers(res, req_id);
    metrics_.record_request(route.id, res.status);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, res.status, wall_ms);
    return res;
}

void Server::on_async(HttpRequest req, AsyncResponseHandle handle) {
    const fetch::ScopedOffline no_remote_fetch;
    const auto t0 = clock_.steady_now();
    const RouteMatch route = match_route(req.method, req.path);

    bool req_id_ok = true;
    const std::string req_id = resolve_request_id(req, req_id_ok);
    if (!req_id_ok) {
        metrics_.record_rejection(RejectReason::bad_request);
        finish_async(req, handle, route.id,
                     fail(400, "invalid X-Request-Id header", {}, std::nullopt, "X-Request-Id"),
                     req_id, t0);
        return;
    }
    if (!check_auth(req, route.id)) {
        metrics_.record_rejection(RejectReason::unauthorized);
        finish_async(req, handle, route.id,
                     fail(401, "missing or invalid API key", {}, auth::k_invalid_api_key_code),
                     req_id, t0);
        return;
    }

    try {
        switch (route.id) {
            case RouteId::free_vram:
                finish_async(req, handle, route.id, on_free(), req_id, t0);
                return;
            case RouteId::images_generations:
                on_images_generations(req, handle, req_id, t0);
                return;
            case RouteId::images_edits:
                on_images_edits(req, handle, req_id, t0);
                return;
            case RouteId::images_content:
                on_images_content(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_create:
                on_videos_create(req, {}, handle, req_id, route.id, t0);
                return;
            case RouteId::videos_remix:
                on_videos_create(req, route.param, handle, req_id, route.id, t0);
                return;
            case RouteId::videos_content:
                on_videos_content(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_events:
                on_videos_events(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_delete:
                finish_async(req, handle, route.id, on_videos_delete(route.param), req_id, t0);
                return;
            case RouteId::legacy_render:
                on_legacy_render(req, handle, req_id, t0);
                return;
            default:
                finish_async(req, handle, route.id, make_not_found_or_405(req.method, req.path),
                             req_id, t0);
                return;
        }
    } catch (const ServeError& e) {
        if (e.status == 499 && handle.is_closed()) return;
        finish_async(req, handle, route.id,
                     fail(e.status, e.what(), e.headers,
                          e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                          e.param ? std::optional<std::string_view>(*e.param) : std::nullopt),
                     req_id, t0);
    } catch (const cli::BadRequest& e) {
        finish_async(req, handle, route.id,
                     fail(e.status, e.what(), {},
                          e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                          e.param ? std::optional<std::string_view>(*e.param) : std::nullopt),
                     req_id, t0);
    } catch (const parse::ValidationError& e) {
        finish_async(
            req, handle, route.id,
            fail(400, e.what(), {}, std::nullopt,
                 e.param.empty() ? std::nullopt : std::optional<std::string_view>(e.param)),
            req_id, t0);
    } catch (const std::exception& e) {
        finish_async(req, handle, route.id, fail(500, e.what()), req_id, t0);
    }
}

ReadySnapshot Server::ready_snapshot() const noexcept {
    return ReadySnapshot{gate_.phase(), config_.start_free, router_.is_parked()};
}

HealthSnapshot Server::health_snapshot() const {
    const VramInfo vram = router_.vram_info();
    const JobStats js = jobs_.stats();
    HealthSnapshot snap;
    snap.phase = gate_.phase();
    snap.start_free = config_.start_free;
    snap.weights_parked = router_.is_parked();
    snap.gpu_name = router_.backend().gpu_name;
    snap.vram_free_mb = vram.free_mb;
    snap.vram_total_mb = vram.total_mb;
    snap.vram_loaded = router_.is_vram_loaded();
    snap.idle_unload_s =
        config_.idle_unload_s > 0 ? config_.idle_unload_s : (config_.idle_unload_ms / 1000);
    snap.preload_codecs = router_.backend().preload_codecs;
    snap.has_live_residency = router_.has_live_residency();
    snap.residency = router_.residency();
    snap.strict_fastpath = router_.backend().strict_fastpath;
    snap.renders_total = metrics_.renders_total();
    snap.jobs_queued = js.queued;
    snap.jobs_active = js.in_progress;
    return snap;
}

MetricsSnapshot Server::metrics_snapshot() const {
    const VramInfo vram = router_.vram_info();
    const JobStats js = jobs_.stats();
    const ServerStats st = http_.stats();
    MetricsSnapshot snap;
    snap.ready = is_ready_for_traffic(ready_snapshot());
    snap.jobs_queued = js.queued;
    snap.jobs_active = js.in_progress;
    snap.active_connections = st.active_connections;
    snap.active_sse_streams = active_sse_streams_.load(std::memory_order_acquire);
    snap.vram_free_bytes = vram.free_mb << 20;
    snap.vram_total_bytes = vram.total_mb << 20;
    snap.work_dir_bytes = js.total_work_bytes();
    return snap;
}

HttpResponse Server::on_models(std::string_view model_id) const {
    const nlohmann::json catalog = router_.list_models();
    if (model_id.empty()) return json_response(200, catalog);
    if (const auto hit = find_model_entry(catalog, model_id, router_.default_model())) {
        return json_response(200, *hit);
    }
    return fail(404, "model not found: " + std::string(model_id), {}, "model_not_found", "model");
}

HttpResponse Server::on_refmods() const { return json_response(200, router_.list_refmods()); }

HttpResponse Server::on_free() {
    const VramInfo vram = router_.free_vram_now();
    return json_response(200, {{"ok", true},
                               {"status", "ok"},
                               {"vram_free_mb", vram.free_mb},
                               {"vram_total_mb", vram.total_mb}});
}

HttpResponse Server::fail(int status, std::string_view message,
                          std::vector<std::pair<std::string, std::string>> headers,
                          std::optional<std::string_view> code,
                          std::optional<std::string_view> param) const {
    return openai_error_response(status, message, param, code, std::move(headers));
}

std::string Server::next_id(std::string_view prefix) {
    const unsigned long long n =
        static_cast<unsigned long long>(seq_.fetch_add(1, std::memory_order_relaxed) + 1);
    const unsigned int tag = static_cast<unsigned int>(next_random_tag() & 0xFFFFFFFFULL);
    return std::format("{}_{:08}_{:08x}", prefix, n, tag);
}

std::string Server::resolve_request_id(const HttpRequest& req, bool& valid_out) {
    const std::string_view incoming = req.header("X-Request-Id");
    if (!incoming.empty() && auth::has_crlf(incoming)) {
        valid_out = false;
        return {};
    }
    valid_out = true;
    return incoming.empty() ? next_id("req") : std::string(incoming);
}

std::vector<std::pair<std::string, std::string>> Server::base_headers(
    std::string_view req_id) const {
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(6);
    if (!config_.cors_origin.empty()) {
        out.emplace_back("Access-Control-Allow-Origin", config_.cors_origin);
        out.emplace_back("Access-Control-Allow-Methods", std::string(k_cors_allow_methods));
        out.emplace_back("Access-Control-Allow-Headers", std::string(k_cors_allow_headers));
        out.emplace_back("Access-Control-Max-Age", "86400");
    }
    if (!req_id.empty()) {
        out.emplace_back("X-Request-Id", std::string(req_id));
    }
    return out;
}

void Server::apply_base_headers(HttpResponse& res, std::string_view req_id) const {
    for (auto& [k, v] : base_headers(req_id)) {
        res.set_header(std::move(k), std::move(v));
    }
}

bool Server::check_auth(const HttpRequest& req, RouteId route_id) const noexcept {
    if (config_.api_key.empty()) return true;
    if (route_id == RouteId::options_any) return true;
    if (!requires_auth(route_id) && !auth::route_needs_key(req.path)) return true;
    return auth::is_authorized(config_.api_key, req.path, req.header("x-api-key"),
                               req.header("Authorization"));
}

HttpResponse Server::make_not_found_or_405(std::string_view method, std::string_view path) const {
    const std::string_view allow = allowed_methods_for_path(path, config_.allow_legacy_render);
    if (!allow.empty()) {
        return fail(405,
                    "method " + std::string(method) + " not allowed for " + std::string(path),
                    {{"Allow", std::string(allow)}});
    }
    return fail(404, "no route for " + std::string(method) + " " + std::string(path));
}

void Server::finish_async(const HttpRequest& req, AsyncResponseHandle handle, RouteId route_id,
                          HttpResponse res, std::string_view req_id, Clock::SteadyPoint t0) {
    apply_base_headers(res, req_id);
    metrics_.record_request(route_id, res.status);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, res.status, wall_ms);
    handle.send(std::move(res));
}

void Server::log_request(std::string_view req_id, std::string_view method, std::string_view path,
                         int status, double wall_ms) const {
    const bool json_mode = config_.log_format == "json";
    if (!json_mode && !config_.log_requests && !config_.log_sink) return;
    const double rounded_ms = std::round(wall_ms * 100.0) / 100.0;
    const std::string line =
        json_mode ? (nlohmann::json{{"ts", clock_.unix_now()},
                                    {"req_id", req_id},
                                    {"method", method},
                                    {"path", path},
                                    {"status", status},
                                    {"wall_ms", rounded_ms}}
                         .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                     "\n")
                  : std::format("ts={} req_id={} method={} path={} status={} wall_ms={:.2f}\n",
                                clock_.unix_now(), req_id, method, path, status, rounded_ms);
    if (config_.log_sink) {
        config_.log_sink(line);
    } else {
        write_stderr_locked(line);
    }
}

cli::MediaResolver Server::make_media_resolver(cli::ScopedTempFiles& temps,
                                               bool force_local) noexcept {
    return cli::MediaResolver{force_local ? cli::SpecMode::local_fs : cli::SpecMode::http_upload,
                              work_dir_, &temps, &seq_,
                              force_local || config_.allow_local_paths};
}

const engine::Family* Server::resolve_family_for(std::string_view model) const {
    if (router_.backend().resolve_family) {
        if (const engine::Family* f = router_.backend().resolve_family(model)) return f;
    }
    const auto roots = router_.active_roots();
    if (const engine::Family* f = cli::probe_family_in_roots(model, roots)) return f;
    const auto fams = engine::families();
    return fams.empty() ? nullptr : &fams[0];
}

std::string Server::resolve_verified_model(std::string_view requested,
                                           const engine::Family** out_family,
                                           std::optional<engine::ModelSpec>* out_spec) const {
    const auto roots = router_.active_roots();
    const std::string def_model = router_.default_model();
    if (requested.empty()) {
        if (out_family) *out_family = resolve_family_for(def_model);
        if (out_spec && router_.backend().resolve_spec) {
            *out_spec = router_.backend().resolve_spec({});
        }
        return {};
    }
    cli::validate_model_id(requested);
    const std::string low = parse::ascii_lower(requested);
    if (low == "default" || low == "tela" || requested == def_model ||
        (std::string(requested) + ".safetensors") == def_model) {
        if (out_family) *out_family = resolve_family_for(def_model);
        if (out_spec && router_.backend().resolve_spec) {
            *out_spec = router_.backend().resolve_spec(def_model);
        }
        return def_model;
    }
    const nlohmann::json catalog = router_.list_models();
    const auto hit = cli::find_model_entry(catalog, requested);
    if (!hit) {
        throw cli::BadRequest("model not found: " + std::string(requested), "model", 404,
                              "model_not_found");
    }
    const std::string id = (*hit)["id"].get<std::string>();
    const std::optional<engine::ModelSpec> sp =
        router_.backend().resolve_spec ? router_.backend().resolve_spec(id)
                                       : cli::probe_model_in_roots(id, roots);
    if (sp && sp->is_upscaler) {
        throw cli::BadRequest(
            "'" + id + "' is an upscaler — pass it via 'upscaler' instead of 'model'", "model",
            400, "invalid_value");
    }
    if (out_family) *out_family = resolve_family_for(id);
    if (out_spec) *out_spec = sp;
    return id;
}

void Server::resolve_model_or_default(std::optional<std::string_view> requested,
                                      std::string_view fallback_model, std::string& dst_model,
                                      const engine::Family*& family,
                                      std::optional<engine::ModelSpec>& mspec) const {
    if (requested && !requested->empty()) {
        dst_model = resolve_verified_model(*requested, &family, &mspec);
        return;
    }
    if (!fallback_model.empty()) {
        dst_model = resolve_verified_model(fallback_model, &family, &mspec);
        return;
    }
    family = resolve_family_for(router_.default_model());
    if (router_.backend().resolve_spec) mspec = router_.backend().resolve_spec({});
}

void Server::resolve_json_model(nlohmann::json& j, std::string_view fallback_model,
                                std::string& dst_model, const engine::Family*& family,
                                std::optional<engine::ModelSpec>& mspec) const {
    std::optional<std::string> req_model;
    if (j.contains("model") && !j["model"].is_null()) {
        if (!j["model"].is_string()) throw cli::BadRequest("'model' must be a string", "model");
        req_model = j["model"].get<std::string>();
        j.erase("model");
    }
    resolve_model_or_default(req_model ? std::optional<std::string_view>(*req_model) : std::nullopt,
                             fallback_model, dst_model, family, mspec);
}

std::optional<engine::ModelSpec> Server::probe_upscaler_opt_spec(
    std::span<const std::string> opts) const {
    const std::string raw = cli::find_option_value(opts, "upscaler");
    const std::string low = parse::ascii_lower(raw);
    if (raw.empty() || low == "off" || low == "none") return std::nullopt;
    try {
        const engine::UpscalerSpec us = engine::parse_upscaler_spec("upscaler", raw);
        const fs::path ckpt =
            engine::resolve_upscaler_path(us.checkpoint, router_.active_roots(), false);
        if (const auto p = cli::probe_cached(ckpt)) return p->spec;
    } catch (...) {
    }
    return std::nullopt;
}

bool Server::validate_http_upscaler_and_prompt(const cli::RenderSpec& spec,
                                               const std::optional<engine::ModelSpec>& mspec,
                                               const engine::Family* family, bool has_prompt,
                                               bool is_video, bool is_json) const {
    const auto up_spec = probe_upscaler_opt_spec(spec.options);
    const bool standalone_up = spec.model.empty() && up_spec.has_value();
    const bool require_prompt =
        standalone_up ? up_spec->requires_prompt : (mspec ? mspec->requires_prompt : true);
    if (require_prompt && !has_prompt && !cli::has_prompt_source(spec.options, family)) {
        throw cli::BadRequest(is_json ? "missing required string field 'prompt'"
                                      : "missing required field 'prompt'",
                              "prompt");
    }
    if (up_spec) {
        if (is_video && !up_spec->supports_video) {
            throw cli::BadRequest("upscaler does not support multi-frame video output", "upscaler");
        }
        if (!is_video && !up_spec->supports_image) {
            throw cli::BadRequest("upscaler does not support single-frame image output",
                                  "upscaler");
        }
    }
    return standalone_up;
}

void Server::wire_mask(cli::RenderSpec& spec, std::string mask_path, cli::ScopedTempFiles& temps,
                       const engine::Family* family, std::string_view mask_suffix,
                       bool promote_first_ref) {
    if (mask_path.empty()) return;
    const fs::path converted =
        work_dir_ /
        parse::path_from_utf8("mask_alpha_" +
                              std::to_string(seq_.fetch_add(1, std::memory_order_relaxed) + 1) +
                              "_" + std::to_string(cli::random_seed()) + ".png");
    if (engine::convert_openai_rgba_mask(parse::path_from_utf8(mask_path), converted)) {
        temps.paths.push_back(converted);
        mask_path = parse::utf8_from_path(converted);
    }
    const engine::OptionDef* canvas_def =
        cli::find_known_role(engine::OptionRole::edit_canvas, family);
    const engine::OptionDef* mask_def = cli::find_known_role(engine::OptionRole::edit_mask, family);
    if (!mask_def || (promote_first_ref && !canvas_def)) {
        if (family != nullptr) {
            throw cli::BadRequest("edit mask unsupported by active model family", "mask");
        }
        return;
    }
    if (promote_first_ref && !cli::has_option_key(spec.options, canvas_def->key) &&
        !spec.refs.empty()) {
        spec.options.push_back(std::string(canvas_def->key) + "=" +
                               parse::utf8_from_path(cli::parse_ref_entry(spec.refs.front()).path));
        spec.refs.erase(spec.refs.begin());
    }
    spec.options.push_back(std::string(mask_def->key) + "=" + mask_path + std::string(mask_suffix));
}

void Server::preflight_validate_spec(const cli::RenderSpec& spec, const engine::Family* family,
                                     const std::optional<engine::ModelSpec>& mspec) {
    const engine::ModelSpec* sp = mspec ? &*mspec : nullptr;
    std::vector<std::string> check_opts = spec.options;
    if (spec.cfg > 0.0f) check_opts.push_back("cfg=" + std::format("{:g}", spec.cfg));
    if (!spec.prompt_neg.empty()) check_opts.push_back("prompt-neg=" + spec.prompt_neg);
    if (const cli::RefBundle parsed_refs = cli::parse_refs(spec.refs);
        parsed_refs.has_prompt_refs()) {
        check_opts.push_back("prompt-refs=" + cli::prompt_refs_value(parsed_refs));
    }
    cli::preflight_validate_options(check_opts, family, sp);

    if (family && std::string_view(family->name) == "h3" && !(sp && sp->is_upscaler)) {
        std::vector<std::string_view> views(check_opts.begin(), check_opts.end());
        const engine::Options parsed = engine::parse(views);
        const float eff_cfg = spec.cfg > 0.0f ? spec.cfg : parsed.cfg_scale;
        const std::string_view eff_prompt_neg = !spec.prompt_neg.empty()
                                                    ? std::string_view(spec.prompt_neg)
                                                    : std::string_view(parsed.prompt_neg);
        if (eff_cfg > 1.0f && parse::trim(eff_prompt_neg).empty()) {
            throw cli::BadRequest(
                "cfg: --cfg > 1.0 requires a non-empty --prompt-neg (negative prompt)",
                "prompt_neg", 400, "invalid_value");
        }
    }
}

void Server::apply_http_geometry(cli::RenderSpec& spec,
                                 const std::optional<std::string>& size_val,
                                 const std::optional<std::string>& width_val,
                                 const std::optional<std::string>& height_val,
                                 const engine::Family* family,
                                 const cli::MediaResolver& resolver) {
    if (size_val) {
        cli::apply_spec_field(spec, "size", *size_val, cli::SpecMode::http_upload, family,
                              &resolver);
    }
    if (width_val.has_value() != height_val.has_value()) {
        const char* param = width_val ? "width" : "height";
        const char* missing = width_val ? "height" : "width";
        throw cli::BadRequest("'" + std::string(param) + "' requires '" + missing + "'", param);
    }
    if (width_val && height_val) {
        cli::apply_spec_field(spec, "width", *width_val, cli::SpecMode::http_upload, family,
                              &resolver);
        cli::apply_spec_field(spec, "height", *height_val, cli::SpecMode::http_upload, family,
                              &resolver);
        spec.size = std::to_string(spec.width) + "x" + std::to_string(spec.height);
        spec.options.erase(std::remove_if(spec.options.begin(), spec.options.end(),
                                          [](const std::string& o) {
                                              return parse::split_pair(o, true).key == "megapixels";
                                          }),
                           spec.options.end());
    }
}

void Server::extract_json_geometry(nlohmann::json& j, std::optional<std::string>& size_val,
                                   std::optional<std::string>& width_val,
                                   std::optional<std::string>& height_val) {
    if (j.contains("size") && !j["size"].is_null()) {
        if (!j["size"].is_string()) throw cli::BadRequest("'size' must be a string", "size");
        size_val = j["size"].get<std::string>();
        j.erase("size");
    }
    if (j.contains("width") && !j["width"].is_null()) {
        width_val = take_json_geometry_dim(j, "width");
    }
    if (j.contains("height") && !j["height"].is_null()) {
        height_val = take_json_geometry_dim(j, "height");
    }
}

void Server::apply_multipart_options(cli::RenderSpec& spec, std::string_view raw,
                                     const engine::Family* family,
                                     const cli::MediaResolver& resolver) {
    const std::string_view trimmed = parse::trim(raw);
    auto push_pair = [&](std::string_view pair) {
        const auto [k, v, has_eq] = parse::split_pair(pair, true);
        if (k.empty() || !has_eq) {
            throw cli::BadRequest("option entry must have key=value form", "options");
        }
        cli::apply_spec_field(spec, k, v, cli::SpecMode::http_upload, family, &resolver, false,
                              "options");
    };
    if (trimmed.starts_with("[")) {
        nlohmann::json arr;
        try {
            arr = parse::json_checked(trimmed);
        } catch (const std::exception& e) {
            throw cli::BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options");
        }
        if (!arr.is_array()) {
            throw cli::BadRequest("'options' must be an array of strings", "options");
        }
        for (const auto& item : arr) {
            if (!item.is_string()) {
                throw cli::BadRequest("'options' entries must be strings", "options");
            }
            push_pair(item.get<std::string>());
        }
        return;
    }
    push_pair(trimmed);
}

void Server::apply_multipart_upload_option(cli::RenderSpec& spec,
                                           const cli::MediaResolver& resolver,
                                           std::string_view raw_key, std::string_view bytes,
                                           std::string_view filename,
                                           std::string_view content_type,
                                           const engine::Family* family) {
    const std::string key = normalize_option_key(raw_key);
    const engine::OptionDef* def = cli::find_known_option(key, family);
    if (!def) {
        throw cli::BadRequest("unknown option '" + key + "'", std::string(raw_key), 400,
                              "unknown_parameter");
    }
    if (def->http != engine::HttpMode::upload_only) {
        throw cli::BadRequest("option '" + key + "' does not accept file uploads",
                              std::string(raw_key), 400, "invalid_value");
    }
    const std::string saved =
        resolver.materialize_upload(raw_key, bytes, filename, content_type, ".png");
    cli::apply_spec_field(spec, raw_key, saved, cli::SpecMode::http_upload, family, &resolver,
                          true);
}

std::string Server::resolve_ref_json_item(const nlohmann::json& item, const char* field,
                                          const cli::MediaResolver& resolver,
                                          const char* default_ext) {
    if (item.is_string()) {
        return resolver.resolve_media(field, item.get<std::string>(), default_ext);
    }
    if (!item.is_object()) {
        throw cli::BadRequest("'" + std::string(field) + "' entries must be strings or objects",
                              field);
    }
    if (!item.contains("data") || !item["data"].is_string()) {
        throw cli::BadRequest("'" + std::string(field) + "' object requires string 'data'", field);
    }
    std::string out = resolver.resolve_media(field, item["data"].get<std::string>(), default_ext);
    if (item.contains("size") && !item["size"].is_null()) {
        if (!item["size"].is_string()) {
            throw cli::BadRequest("'size' in ref object must be a string", field);
        }
        const std::string sz = std::string(parse::trim(item["size"].get<std::string>()));
        if (!sz.empty()) {
            if (has_forbidden_modifier_char(sz)) {
                throw cli::BadRequest("invalid 'size' modifier in ref object", field);
            }
            const std::string low = parse::ascii_lower(sz);
            if (low != "match" && low != "max" && !cli::parse_size(sz)) {
                throw cli::BadRequest("invalid 'size' modifier '" + sz + "' in ref object", field);
            }
            out += ":" + sz;
        }
    }
    if (item.contains("window") && !item["window"].is_null()) {
        if (!item["window"].is_string()) {
            throw cli::BadRequest("'window' in ref object must be a string", field);
        }
        std::string w = std::string(parse::trim(item["window"].get<std::string>()));
        if (!w.empty()) {
            if (has_forbidden_modifier_char(w)) {
                throw cli::BadRequest("invalid 'window' modifier in ref object", field);
            }
            if (w.front() == 'w' || w.front() == 'W') w.erase(0, 1);
            for (std::size_t pos = 0; (pos = w.find("..", pos)) != std::string::npos;) {
                w.replace(pos, 2, "-");
            }
            if (w.empty() || w.find_first_not_of("0123456789,-") != std::string::npos) {
                throw cli::BadRequest("invalid 'window' modifier in ref object", field);
            }
            out += ":w" + w;
        }
    }
    if (item.contains("prompt_only") && !item["prompt_only"].is_null()) {
        if (!item["prompt_only"].is_boolean()) {
            throw cli::BadRequest("'prompt_only' in ref object must be boolean", field);
        }
        if (item["prompt_only"].get<bool>()) out += ":prompt";
    }
    return out;
}

void Server::extract_typed_refs_and_inpaint_mask(nlohmann::json& j, cli::RenderSpec& spec,
                                                 const cli::MediaResolver& resolver,
                                                 std::string& mask_path_out,
                                                 std::string& mask_suffix_out) {
    constexpr std::array<std::pair<const char*, const char*>, 4> k_ref_fields = {{
        {"refs", ".png"},
        {"images", ".png"},
        {"videos", ".mp4"},
        {"audios", ".wav"},
    }};
    for (const auto& [field, ext] : k_ref_fields) {
        if (!j.contains(field) || j[field].is_null()) continue;
        const auto& v = j[field];
        if (v.is_array()) {
            for (const auto& item : v) {
                spec.refs.push_back(resolve_ref_json_item(item, field, resolver, ext));
            }
        } else if (v.is_string() || v.is_object()) {
            spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ext));
        } else {
            throw cli::BadRequest("'" + std::string(field) + "' must be a string, object, or array",
                                  field);
        }
        j.erase(field);
    }
    if (j.contains("mask") && !j["mask"].is_null()) {
        if (!j["mask"].is_string()) throw cli::BadRequest("'mask' must be a string", "mask");
        mask_path_out = resolver.resolve_media("mask", j["mask"].get<std::string>(), ".png");
        j.erase("mask");
    }
    MaskModifiers mods;
    if (j.contains("mask_invert") && !j["mask_invert"].is_null()) {
        if (!j["mask_invert"].is_boolean()) {
            throw cli::BadRequest("'mask_invert' must be boolean", "mask_invert");
        }
        mods.invert = j["mask_invert"].get<bool>();
        j.erase("mask_invert");
    }
    if (j.contains("mask_grow") && !j["mask_grow"].is_null()) {
        mods.grow = parse_json_int_range(j["mask_grow"], "mask_grow", 0, 256);
        j.erase("mask_grow");
    }
    if (j.contains("mask_feather") && !j["mask_feather"].is_null()) {
        mods.feather = parse_json_int_range(j["mask_feather"], "mask_feather", 0, 256);
        j.erase("mask_feather");
    }

    const bool has_inpaint_mask = j.contains("inpaint_mask") && !j["inpaint_mask"].is_null();
    const bool has_existing_mask = !mask_path_out.empty();
    if (has_inpaint_mask && has_existing_mask) {
        throw cli::BadRequest("cannot pass both 'mask' and 'inpaint_mask'", "inpaint_mask");
    }
    std::string suffix = build_mask_suffix(mods, has_inpaint_mask || has_existing_mask);
    if (has_inpaint_mask) {
        if (!j["inpaint_mask"].is_string()) {
            throw cli::BadRequest("'inpaint_mask' must be a string", "inpaint_mask");
        }
        mask_path_out =
            resolver.resolve_media("inpaint_mask", j["inpaint_mask"].get<std::string>(), ".png");
        j.erase("inpaint_mask");
    }
    if (!suffix.empty()) mask_suffix_out = std::move(suffix);
}

RequestPin Server::admit_or_reject_503(const HttpRequest& req, AsyncResponseHandle handle,
                                       RouteId route_id, std::string_view req_id,
                                       Clock::SteadyPoint t0) {
    RequestPin pin = gate_.try_admit();
    if (!pin) {
        const ServerPhase ph = gate_.phase();
        metrics_.record_rejection(ph == ServerPhase::draining
                                      ? RejectReason::draining
                                      : (ph == ServerPhase::stopped ? RejectReason::stopped
                                                                    : RejectReason::loading));
        const std::string_view msg = ph == ServerPhase::loading ? "server is still loading weights"
                                                                : "server is shutting down";
        finish_async(req, handle, route_id,
                     fail(503, msg, {{"Retry-After", "2"}}, "service_unavailable"), req_id, t0);
    }
    return pin;
}

std::shared_ptr<SyncCancelToken> Server::attach_sync_disconnect(AsyncResponseHandle handle) {
    const std::shared_ptr<SyncCancelToken> token = router_.make_sync_cancel_token();
    OnDisconnect disc;
    disc.notify = [](const std::shared_ptr<void>& ctx) noexcept {
        if (auto* tok = static_cast<SyncCancelToken*>(ctx.get())) {
            tok->trigger_disconnect();
        }
    };
    disc.notify_ctx = std::static_pointer_cast<void>(token);
    handle.set_disconnect(std::move(disc));
    if (handle.is_closed()) token->trigger_disconnect();
    return token;
}

void Server::stream_pinned_file(const HttpRequest& req, AsyncResponseHandle handle,
                                ArtifactPin pin, std::string content_type,
                                std::string disposition_name, std::string_view req_id,
                                RouteId route_id, Clock::SteadyPoint t0) {
    os::FileReader file;
    try {
        file = os::FileReader(pin.local_path());
    } catch (const std::exception&) {
        finish_async(req, handle, route_id, fail(404, "artifact file missing"), req_id, t0);
        return;
    }

    const std::uint64_t total_bytes = file.size_bytes();
    auto headers = base_headers(req_id);
    if (!disposition_name.empty() && !auth::has_crlf(disposition_name) &&
        disposition_name.find('"') == std::string::npos &&
        disposition_name.find('\\') == std::string::npos) {
        headers.emplace_back("Content-Disposition", "inline; filename=\"" + disposition_name + "\"");
    }

    auto stream =
        std::make_shared<FileBodyStream>(io_pool_, std::move(file), handle, std::move(pin));
    metrics_.record_request(route_id, 200);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, 200, wall_ms);
    handle.start_stream(200, std::move(content_type), total_bytes, std::move(stream),
                        std::move(headers));
}

std::optional<std::string> Server::query_param(std::string_view query, std::string_view key) {
    std::size_t pos = 0;
    while (pos < query.size()) {
        std::size_t amp = query.find('&', pos);
        if (amp == std::string_view::npos) amp = query.size();
        const std::string_view part = query.substr(pos, amp - pos);
        const std::size_t eq = part.find('=');
        const std::string_view k = eq == std::string_view::npos ? part : part.substr(0, eq);
        if (k == key) {
            return eq == std::string_view::npos ? std::string{}
                                                : percent_decode(part.substr(eq + 1));
        }
        pos = amp + 1;
    }
    return std::nullopt;
}

bool Server::is_multipart_request(const HttpRequest& req) noexcept {
    const std::string_view ct = parse::trim(req.header("Content-Type"));
    return ascii_istarts_with(ct, "multipart/form-data");
}

std::string Server::safe_url_base(const HttpRequest& req) {
    std::string proto = parse::ascii_lower(parse::trim(req.header("X-Forwarded-Proto")));
    if (const std::size_t comma = proto.find(','); comma != std::string::npos) proto.erase(comma);
    if (auth::has_crlf(proto)) {
        throw ServeError(400, "invalid X-Forwarded-Proto header", "X-Forwarded-Proto");
    }
    if (proto != "http" && proto != "https") proto = "http";
    const std::string host(parse::trim(req.header("Host")));
    if (auth::has_crlf(host)) {
        throw ServeError(400, "invalid Host header", "Host");
    }
    return proto + "://" + (host.empty() ? std::string("127.0.0.1") : host);
}

std::string Server::read_file_bytes(const fs::path& path) {
    os::FileReader reader(path);
    const std::uint64_t expected = reader.size_bytes();
    std::string out;
    out.reserve(static_cast<std::size_t>(expected));
    std::array<std::byte, 16384> buf{};
    for (;;) {
        const std::size_t got = reader.read_some(buf);
        if (got == 0) break;
        out.append(reinterpret_cast<const char*>(buf.data()), got);
    }
    return out;
}

int Server::parse_int_range(std::string_view raw, std::string_view param, int lo, int hi) {
    int value = 0;
    try {
        value = parse::number<int>(param, raw, parse::trim(raw));
    } catch (const std::exception&) {
        throw ServeError(400, "'" + std::string(param) + "' must be an integer in " +
                                  std::to_string(lo) + ".." + std::to_string(hi),
                         std::string(param));
    }
    if (value < lo || value > hi) {
        throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                  ".." + std::to_string(hi),
                         std::string(param));
    }
    return value;
}

int Server::parse_json_int_range(const nlohmann::json& v, const char* param, int lo, int hi) {
    if (!v.is_number_integer() || v.is_boolean()) {
        throw ServeError(400, "'" + std::string(param) + "' must be an integer in " +
                                  std::to_string(lo) + ".." + std::to_string(hi),
                         param);
    }
    if (v.is_number_unsigned()) {
        const std::uint64_t u = v.get<std::uint64_t>();
        if ((lo >= 0 && u < static_cast<std::uint64_t>(lo)) || hi < 0 ||
            u > static_cast<std::uint64_t>(hi)) {
            throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                      ".." + std::to_string(hi),
                             param);
        }
        return static_cast<int>(u);
    }
    const std::int64_t iv = v.get<std::int64_t>();
    if (iv < lo || iv > hi) {
        throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                  ".." + std::to_string(hi),
                         param);
    }
    return static_cast<int>(iv);
}

}  // namespace tela::serve
