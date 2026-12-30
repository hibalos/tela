#pragma once

#include "core/os.h"
#include "serve/protocol.h"
#include "serve/routes.h"
#include "serve/transport.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

namespace tela::serve {

inline constexpr std::size_t k_max_buckets = 32;

inline constexpr std::array<double, 11> k_default_queue_wait_bounds_s = {
    0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 15.0, 60.0, 300.0,
};

inline constexpr std::array<double, 13> k_default_duration_bounds_s = {
    0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
};

enum class ServerPhase : std::uint8_t {
    loading = 0,
    ready = 1,
    draining = 2,
    stopped = 3,
};

constexpr std::string_view name_of(ServerPhase phase) noexcept {
    switch (phase) {
        case ServerPhase::loading: return "loading";
        case ServerPhase::ready: return "ready";
        case ServerPhase::draining: return "draining";
        case ServerPhase::stopped: return "stopped";
    }
    return "unknown";
}

enum class RejectReason : std::uint8_t {
    loading = 0,
    draining,
    stopped,
    overloaded,
    queue_full,
    payload_too_large,
    unauthorized,
    bad_request,
    rate_limited,
};

inline constexpr std::size_t k_reject_reason_count =
    static_cast<std::size_t>(RejectReason::rate_limited) + 1;

constexpr std::string_view name_of(RejectReason reason) noexcept {
    switch (reason) {
        case RejectReason::loading: return "loading";
        case RejectReason::draining: return "draining";
        case RejectReason::stopped: return "stopped";
        case RejectReason::overloaded: return "overloaded";
        case RejectReason::queue_full: return "queue_full";
        case RejectReason::payload_too_large: return "payload_too_large";
        case RejectReason::unauthorized: return "unauthorized";
        case RejectReason::bad_request: return "bad_request";
        case RejectReason::rate_limited: return "rate_limited";
    }
    return "unknown";
}

class ServerGate;

class RequestPin {
  public:
    RequestPin() noexcept = default;
    explicit RequestPin(ServerGate* gate_in) noexcept : gate_(gate_in) {}
    ~RequestPin() noexcept { release(); }

    RequestPin(const RequestPin&) = delete;
    RequestPin& operator=(const RequestPin&) = delete;
    RequestPin(RequestPin&& other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
    RequestPin& operator=(RequestPin&& other) noexcept {
        if (this != &other) {
            release();
            gate_ = std::exchange(other.gate_, nullptr);
        }
        return *this;
    }

    explicit operator bool() const noexcept { return gate_ != nullptr; }
    void release() noexcept;

  private:
    ServerGate* gate_ = nullptr;
};

class ServerGate {
  public:
    explicit ServerGate(bool initially_ready = false) noexcept
        : phase_(initially_ready ? ServerPhase::ready : ServerPhase::loading),
          pre_drain_phase_(initially_ready ? ServerPhase::ready : ServerPhase::loading) {}

    ServerGate(const ServerGate&) = delete;
    ServerGate& operator=(const ServerGate&) = delete;

    RequestPin try_admit() noexcept;
    void release_in_flight() noexcept;

    void set_ready(bool ready) noexcept;
    bool start_drain() noexcept;
    bool resume() noexcept;
    void start_stop() noexcept;
    void set_stopped() noexcept;

    bool wait_drain(std::chrono::milliseconds timeout_ms) noexcept;
    bool wait_stopped(std::chrono::milliseconds timeout_ms) noexcept;

    ServerPhase phase() const noexcept { return phase_.load(std::memory_order_acquire); }
    int in_flight() const noexcept { return in_flight_.load(std::memory_order_acquire); }

  private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<ServerPhase> phase_{ServerPhase::loading};
    ServerPhase pre_drain_phase_ = ServerPhase::loading;
    bool stopping_ = false;
    std::atomic<int> in_flight_{0};
};

class Histogram {
  public:
    explicit Histogram(std::span<const double> bounds_in) noexcept;

    Histogram(const Histogram&) = delete;
    Histogram& operator=(const Histogram&) = delete;

    void observe(double value_s) noexcept;
    double quantile(double q) const noexcept;
    std::uint64_t count() const noexcept { return count_.load(std::memory_order_acquire); }
    double sum_s() const noexcept;
    std::span<const double> bounds() const noexcept { return {bounds_.data(), bound_count_}; }
    std::uint64_t bucket_at(std::size_t idx) const noexcept;

  private:
    std::array<double, k_max_buckets> bounds_{};
    std::size_t bound_count_ = 0;
    std::array<std::atomic<std::uint64_t>, k_max_buckets + 1> buckets_{};
    std::atomic<std::uint64_t> count_{0};
    std::atomic<std::uint64_t> sum_bits_{0};
};

struct MetricsSnapshot {
    bool ready = false;
    std::size_t jobs_queued = 0;
    std::size_t jobs_active = 0;
    int active_connections = 0;
    int active_sse_streams = 0;
    std::uint64_t vram_free_bytes = 0;
    std::uint64_t vram_total_bytes = 0;
    std::uint64_t work_dir_bytes = 0;
};

class Metrics {
  public:
    Metrics() noexcept;

    Metrics(const Metrics&) = delete;
    Metrics& operator=(const Metrics&) = delete;

    void observe_queue_wait(double wait_s) noexcept { queue_wait_hist_.observe(wait_s); }
    void observe_e2e(double duration_s) noexcept { e2e_hist_.observe(duration_s); }
    void record_rejection(RejectReason reason) noexcept;
    void record_request(RouteId route, int status) noexcept;
    void record_cancellation() noexcept {
        cancellations_total_.fetch_add(1, std::memory_order_relaxed);
    }
    void record_render() noexcept { renders_total_.fetch_add(1, std::memory_order_relaxed); }

    void set_draining(bool draining) noexcept {
        draining_.store(draining, std::memory_order_release);
    }
    bool is_draining() const noexcept { return draining_.load(std::memory_order_acquire); }

    const Histogram& queue_wait() const noexcept { return queue_wait_hist_; }
    const Histogram& e2e() const noexcept { return e2e_hist_; }
    std::uint64_t rejection_count(RejectReason reason) const noexcept;
    std::uint64_t requests_total() const noexcept {
        return requests_total_.load(std::memory_order_relaxed);
    }
    std::uint64_t cancellations_total() const noexcept {
        return cancellations_total_.load(std::memory_order_relaxed);
    }
    std::uint64_t renders_total() const noexcept {
        return renders_total_.load(std::memory_order_relaxed);
    }

    std::string format_prometheus(const MetricsSnapshot& snap) const;
    static std::string escape_label(std::string_view raw);

  private:
    static constexpr std::size_t k_status_slot_count = 14;

    Histogram queue_wait_hist_;
    Histogram e2e_hist_;
    std::array<std::atomic<std::uint64_t>, k_reject_reason_count> rejections_{};
    std::array<std::atomic<std::uint64_t>, k_route_id_count * k_status_slot_count> route_requests_{};
    std::atomic<std::uint64_t> requests_total_{0};
    std::atomic<std::uint64_t> cancellations_total_{0};
    std::atomic<std::uint64_t> renders_total_{0};
    std::atomic<bool> draining_{false};
};

struct ResidencyInfo {
    bool has_aux_stages = false;
    bool preload_requested = false;
    bool aux_resident = false;
    os::HostTier aux_tier = os::HostTier::none;
    std::size_t host_resident_bytes = 0;
    std::size_t spill_bytes = 0;
    std::uint64_t aux_evictions = 0;
    std::uint64_t heap_parks = 0;
    const char* degraded_reason = "";
};

struct ReadySnapshot {
    ServerPhase phase = ServerPhase::loading;
    bool start_free = false;
    bool weights_parked = false;
};

struct HealthSnapshot {
    ServerPhase phase = ServerPhase::loading;
    bool start_free = false;
    bool weights_parked = false;
    std::string gpu_name;
    std::uint64_t vram_free_mb = 0;
    std::uint64_t vram_total_mb = 0;
    bool vram_loaded = false;
    std::int64_t idle_unload_s = 0;
    bool preload_codecs = false;
    bool has_live_residency = false;
    ResidencyInfo residency{};
    bool strict_fastpath = false;
    std::uint64_t renders_total = 0;
    std::size_t jobs_queued = 0;
    std::size_t jobs_active = 0;
};

bool is_ready_for_traffic(const ReadySnapshot& snap) noexcept;
HttpResponse format_livez_response();
HttpResponse format_readyz_response(const ReadySnapshot& snap);
HttpResponse format_health_response(const HealthSnapshot& snap);
HttpResponse format_metrics_response(const Metrics& metrics, const MetricsSnapshot& snap);

}  // namespace tela::serve
