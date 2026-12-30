#include "serve/admin.h"

#include "core/perf.h"
#include "tela/engine.h"
#include "tela/version.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <utility>

namespace tela::serve {
namespace {

constexpr std::array<int, 13> k_tracked_statuses = {
    200, 202, 204, 400, 401, 404, 405, 409, 411, 413, 429, 500, 503,
};

constexpr std::size_t status_slot(int status) noexcept {
    for (std::size_t i = 0; i < k_tracked_statuses.size(); ++i) {
        if (k_tracked_statuses[i] == status) return i;
    }
    return k_tracked_statuses.size();
}

std::string_view status_label(std::size_t slot) noexcept {
    switch (slot) {
        case 0: return "200";
        case 1: return "202";
        case 2: return "204";
        case 3: return "400";
        case 4: return "401";
        case 5: return "404";
        case 6: return "405";
        case 7: return "409";
        case 8: return "411";
        case 9: return "413";
        case 10: return "429";
        case 11: return "500";
        case 12: return "503";
        default: return "other";
    }
}

void append_histogram(std::string& out, std::string_view name, const Histogram& hist) {
    out += "# TYPE ";
    out += name;
    out += " histogram\n";
    const auto bnds = hist.bounds();
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < bnds.size(); ++i) {
        cumulative += hist.bucket_at(i);
        out += std::format("{}_bucket{{le=\"{:g}\"}} {}\n", name, bnds[i], cumulative);
    }
    cumulative += hist.bucket_at(bnds.size());
    out += std::format("{}_bucket{{le=\"+Inf\"}} {}\n", name, cumulative);
    out += std::format("{}_sum {:.6f}\n", name, hist.sum_s());
    out += std::format("{}_count {}\n", name, hist.count());
}

}  // namespace

void RequestPin::release() noexcept {
    if (ServerGate* gate = std::exchange(gate_, nullptr); gate != nullptr) {
        gate->release_in_flight();
    }
}

RequestPin ServerGate::try_admit() noexcept {
    std::lock_guard lk(mu_);
    if (phase_.load(std::memory_order_relaxed) != ServerPhase::ready) {
        return RequestPin{};
    }
    in_flight_.fetch_add(1, std::memory_order_acq_rel);
    return RequestPin(this);
}

void ServerGate::release_in_flight() noexcept {
    bool notify = false;
    {
        std::lock_guard lk(mu_);
        const int prev = in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        notify = (prev <= 1);
    }
    if (notify) cv_.notify_all();
}

void ServerGate::set_ready(bool ready) noexcept {
    {
        std::lock_guard lk(mu_);
        const ServerPhase cur = phase_.load(std::memory_order_relaxed);
        if (cur == ServerPhase::stopped || stopping_) return;
        const ServerPhase target = ready ? ServerPhase::ready : ServerPhase::loading;
        if (cur == ServerPhase::draining) {
            pre_drain_phase_ = target;
            return;
        }
        pre_drain_phase_ = target;
        phase_.store(target, std::memory_order_release);
    }
    cv_.notify_all();
}

bool ServerGate::start_drain() noexcept {
    bool ok = false;
    {
        std::lock_guard lk(mu_);
        const ServerPhase cur = phase_.load(std::memory_order_relaxed);
        if (cur != ServerPhase::stopped) {
            if (cur != ServerPhase::draining) pre_drain_phase_ = cur;
            phase_.store(ServerPhase::draining, std::memory_order_release);
            ok = true;
        }
    }
    if (ok) cv_.notify_all();
    return ok;
}

bool ServerGate::resume() noexcept {
    bool ok = false;
    {
        std::lock_guard lk(mu_);
        if (!stopping_ && phase_.load(std::memory_order_relaxed) == ServerPhase::draining) {
            phase_.store(pre_drain_phase_, std::memory_order_release);
            ok = true;
        }
    }
    if (ok) cv_.notify_all();
    return ok;
}

void ServerGate::start_stop() noexcept {
    {
        std::lock_guard lk(mu_);
        stopping_ = true;
        if (phase_.load(std::memory_order_relaxed) != ServerPhase::stopped) {
            phase_.store(ServerPhase::draining, std::memory_order_release);
        }
    }
    cv_.notify_all();
}

void ServerGate::set_stopped() noexcept {
    {
        std::lock_guard lk(mu_);
        stopping_ = true;
        phase_.store(ServerPhase::stopped, std::memory_order_release);
    }
    cv_.notify_all();
}

bool ServerGate::wait_drain(std::chrono::milliseconds timeout_ms) noexcept {
    std::unique_lock lk(mu_);
    auto done = [&] {
        return in_flight_.load(std::memory_order_acquire) == 0 ||
               phase_.load(std::memory_order_acquire) == ServerPhase::stopped;
    };
    if (timeout_ms.count() <= 0) return in_flight_.load(std::memory_order_acquire) == 0;
    cv_.wait_for(lk, timeout_ms, done);
    return in_flight_.load(std::memory_order_acquire) == 0;
}

bool ServerGate::wait_stopped(std::chrono::milliseconds timeout_ms) noexcept {
    std::unique_lock lk(mu_);
    auto done = [&] { return phase_.load(std::memory_order_acquire) == ServerPhase::stopped; };
    if (timeout_ms.count() <= 0) return done();
    return cv_.wait_for(lk, timeout_ms, done);
}

Histogram::Histogram(std::span<const double> bounds_in) noexcept {
    double prev = 0.0;
    for (double b : bounds_in) {
        if (bound_count_ >= k_max_buckets) break;
        if (!std::isfinite(b) || b <= prev) continue;
        bounds_[bound_count_++] = b;
        prev = b;
    }
}

void Histogram::observe(double value_s) noexcept {
    if (!std::isfinite(value_s)) return;
    const double clamped = value_s < 0.0 ? 0.0 : value_s;
    std::size_t idx = bound_count_;
    for (std::size_t i = 0; i < bound_count_; ++i) {
        if (clamped <= bounds_[i]) {
            idx = i;
            break;
        }
    }
    buckets_[idx].fetch_add(1, std::memory_order_relaxed);
    count_.fetch_add(1, std::memory_order_release);

    std::uint64_t expected = sum_bits_.load(std::memory_order_relaxed);
    for (;;) {
        const double next = std::bit_cast<double>(expected) + clamped;
        const std::uint64_t desired = std::bit_cast<std::uint64_t>(next);
        if (sum_bits_.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
            break;
        }
    }
}

double Histogram::quantile(double q) const noexcept {
    const double clamped_q = std::clamp(q, 0.0, 1.0);
    std::array<std::uint64_t, k_max_buckets + 1> snap{};
    std::uint64_t total = 0;
    for (std::size_t i = 0; i <= bound_count_; ++i) {
        snap[i] = buckets_[i].load(std::memory_order_relaxed);
        total += snap[i];
    }
    if (total == 0) return 0.0;
    if (bound_count_ == 0) return sum_s() / static_cast<double>(total);

    const double rank = clamped_q * static_cast<double>(total);
    std::uint64_t prev_cum = 0;
    double prev_bound = 0.0;
    for (std::size_t i = 0; i < bound_count_; ++i) {
        const std::uint64_t cur_cum = prev_cum + snap[i];
        if (static_cast<double>(cur_cum) >= rank) {
            if (snap[i] == 0) return prev_bound;
            const double frac = (rank - static_cast<double>(prev_cum)) / static_cast<double>(snap[i]);
            return prev_bound + (bounds_[i] - prev_bound) * std::clamp(frac, 0.0, 1.0);
        }
        prev_cum = cur_cum;
        prev_bound = bounds_[i];
    }
    return bounds_[bound_count_ - 1];
}

double Histogram::sum_s() const noexcept {
    return std::bit_cast<double>(sum_bits_.load(std::memory_order_acquire));
}

std::uint64_t Histogram::bucket_at(std::size_t idx) const noexcept {
    if (idx > bound_count_) return 0;
    return buckets_[idx].load(std::memory_order_relaxed);
}

Metrics::Metrics() noexcept
    : queue_wait_hist_(k_default_queue_wait_bounds_s),
      e2e_hist_(k_default_duration_bounds_s) {}

void Metrics::record_rejection(RejectReason reason) noexcept {
    const auto idx = static_cast<std::size_t>(reason);
    if (idx < k_reject_reason_count) {
        rejections_[idx].fetch_add(1, std::memory_order_relaxed);
    }
}

void Metrics::record_request(RouteId route, int status) noexcept {
    const auto r_idx = static_cast<std::size_t>(route);
    if (r_idx < k_route_id_count) {
        const std::size_t s_idx = status_slot(status);
        route_requests_[r_idx * k_status_slot_count + s_idx].fetch_add(1, std::memory_order_relaxed);
    }
    requests_total_.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t Metrics::rejection_count(RejectReason reason) const noexcept {
    const auto idx = static_cast<std::size_t>(reason);
    return idx < k_reject_reason_count ? rejections_[idx].load(std::memory_order_relaxed) : 0;
}

std::string Metrics::escape_label(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '"') {
            out += "\\\"";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string Metrics::format_prometheus(const MetricsSnapshot& snap) const {
    std::string out;
    out.reserve(4096);
    out += std::format("# TYPE tela_ready gauge\ntela_ready {}\n", snap.ready ? 1 : 0);
    out += std::format("# TYPE tela_draining gauge\ntela_draining {}\n", is_draining() ? 1 : 0);
    out += std::format("# TYPE tela_jobs_queued gauge\ntela_jobs_queued {}\n", snap.jobs_queued);
    out += std::format("# TYPE tela_jobs_active gauge\ntela_jobs_active {}\n", snap.jobs_active);
    out += "# TYPE tela_requests_total counter\n";
    bool wrote_route_request = false;
    for (std::size_t r = 0; r < k_route_id_count; ++r) {
        const std::string route_lbl = escape_label(name_of(static_cast<RouteId>(r)));
        for (std::size_t s = 0; s < k_status_slot_count; ++s) {
            const std::uint64_t n =
                route_requests_[r * k_status_slot_count + s].load(std::memory_order_relaxed);
            if (n == 0) continue;
            out += std::format("tela_requests_total{{route=\"{}\",status=\"{}\"}} {}\n", route_lbl,
                               status_label(s), n);
            wrote_route_request = true;
        }
    }
    if (!wrote_route_request) {
        out += "tela_requests_total{route=\"metrics\",status=\"200\"} 0\n";
    }
    out += "# TYPE tela_rejections_total counter\n";
    for (std::size_t i = 0; i < k_reject_reason_count; ++i) {
        const std::uint64_t n = rejections_[i].load(std::memory_order_relaxed);
        if (n == 0) continue;
        out += std::format("tela_rejections_total{{reason=\"{}\"}} {}\n",
                           escape_label(name_of(static_cast<RejectReason>(i))), n);
    }
    out += std::format("# TYPE tela_cancellations_total counter\ntela_cancellations_total {}\n",
                       cancellations_total());
    out += std::format("# TYPE tela_renders_total counter\ntela_renders_total {}\n", renders_total());
    append_histogram(out, "tela_job_duration_seconds", e2e_hist_);
    append_histogram(out, "tela_queue_wait_seconds", queue_wait_hist_);
    out += std::format("# TYPE tela_active_connections gauge\ntela_active_connections {}\n",
                       snap.active_connections);
    out += std::format("# TYPE tela_active_sse_streams gauge\ntela_active_sse_streams {}\n",
                       snap.active_sse_streams);
    out += std::format("# TYPE tela_vram_free_bytes gauge\ntela_vram_free_bytes {}\n",
                       snap.vram_free_bytes);
    out += std::format("# TYPE tela_vram_total_bytes gauge\ntela_vram_total_bytes {}\n",
                       snap.vram_total_bytes);
    out += std::format("# TYPE tela_work_dir_bytes gauge\ntela_work_dir_bytes {}\n",
                       snap.work_dir_bytes);
    return out;
}

bool is_ready_for_traffic(const ReadySnapshot& snap) noexcept {
    if (snap.phase == ServerPhase::ready) return true;
    return snap.start_free && snap.weights_parked && snap.phase == ServerPhase::loading;
}

HttpResponse format_livez_response() {
    return json_response(200, {{"status", "ok"}, {"alive", true}});
}

HttpResponse format_readyz_response(const ReadySnapshot& snap) {
    const bool ok = is_ready_for_traffic(snap);
    std::vector<std::pair<std::string, std::string>> headers;
    if (!ok) headers.emplace_back("Retry-After", "2");
    const std::string_view status_str = ok ? std::string_view("ok") : name_of(snap.phase);
    return json_response(ok ? 200 : 503, {{"status", std::string(status_str)}, {"ready", ok}},
                         std::move(headers));
}

HttpResponse format_health_response(const HealthSnapshot& snap) {
    const bool ready = is_ready_for_traffic({snap.phase, snap.start_free, snap.weights_parked});
    const std::string_view status_str = ready ? std::string_view("ok") : name_of(snap.phase);
    const bool eff_preload = snap.has_live_residency
                                 ? (snap.residency.has_aux_stages ? snap.residency.aux_resident : false)
                                 : snap.preload_codecs;

    nlohmann::json perf_json = {
        {"strict_fastpath", snap.strict_fastpath || perf::strict_fastpath()},
        {"has_render", false},
    };
    if (const auto lp = perf::state().last_emitted()) {
        nlohmann::json fusions_json = nlohmann::json::object();
        for (const auto& [name, f] : lp->snapshot.fusions) {
            if (!f.seen) continue;
            fusions_json[name] = f.off.reason ? std::format("OFF({})", f.off.reason) : std::string("ON");
        }
        nlohmann::json notes_json = nlohmann::json::array();
        for (const auto& [tag, info] : lp->snapshot.notes) {
            notes_json.push_back({{"tag", tag}, {"count", info.first}, {"reason", info.second}});
        }
        perf_json["has_render"] = true;
        perf_json["cuda_graph"] = lp->cuda_graph;
        perf_json["pdl"] = lp->pdl;
        perf_json["fusions"] = std::move(fusions_json);
        perf_json["text_evictions"] = lp->snapshot.text_evictions;
        perf_json["heap_parks"] = lp->snapshot.heap_parks;
        perf_json["warnings"] = lp->warnings;
        perf_json["notes"] = std::move(notes_json);
    }

    const nlohmann::json body = {
        {"status", std::string(status_str)},
        {"ok", true},
        {"ready", ready},
        {"version", TELA_VERSION},
        {"abi_version", TELA_ABI_VERSION},
        {"gpu", snap.gpu_name},
        {"vram_free_mb", snap.vram_free_mb},
        {"vram_total_mb", snap.vram_total_mb},
        {"vram_loaded", snap.vram_loaded},
        {"idle_unload_seconds", snap.idle_unload_s > 0 ? snap.idle_unload_s : 0},
        {"preload_codecs", eff_preload},
        {"renders", snap.renders_total},
        {"jobs_queued", snap.jobs_queued},
        {"jobs_in_progress", snap.jobs_active},
        {"perf", std::move(perf_json)},
        {"residency",
         {{"has_aux_stages", snap.residency.has_aux_stages},
          {"preload_requested",
           snap.has_live_residency ? snap.residency.preload_requested : snap.preload_codecs},
          {"aux_resident", snap.residency.aux_resident},
          {"aux_tier", os::tier_name(snap.residency.aux_tier)},
          {"host_resident_bytes", snap.residency.host_resident_bytes},
          {"spill_bytes", snap.residency.spill_bytes},
          {"aux_evictions", snap.residency.aux_evictions},
          {"heap_parks", snap.residency.heap_parks},
          {"degraded_reason",
           snap.residency.degraded_reason != nullptr ? snap.residency.degraded_reason : ""}}},
    };
    return json_response(200, body);
}

HttpResponse format_metrics_response(const Metrics& metrics, const MetricsSnapshot& snap) {
    HttpResponse res;
    res.status = 200;
    res.content_type = "text/plain; version=0.0.4; charset=utf-8";
    res.body = metrics.format_prometheus(snap);
    return res;
}

}  // namespace tela::serve
