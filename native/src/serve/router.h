#pragma once

#include "core/admission.h"
#include "core/capacity_host.h"
#include "serve/admin.h"
#include "serve/jobs.h"
#include "serve/transport.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::serve {

struct ServeError : std::runtime_error {
    int status = 400;
    std::optional<std::string> param;
    std::optional<std::string> code;
    std::vector<std::pair<std::string, std::string>> headers;

    ServeError(int status_in, std::string message, std::optional<std::string> param_in = std::nullopt,
               std::optional<std::string> code_in = std::nullopt,
               std::vector<std::pair<std::string, std::string>> headers_in = {})
        : std::runtime_error(std::move(message)),
          status(status_in),
          param(std::move(param_in)),
          code(std::move(code_in)),
          headers(std::move(headers_in)) {}
};

enum class ModelPhase : std::uint8_t {
    unloaded = 0,
    loading = 1,
    ready = 2,
    draining = 3,
    parked = 4,
};

constexpr std::string_view name_of(ModelPhase phase) noexcept {
    switch (phase) {
        case ModelPhase::unloaded: return "unloaded";
        case ModelPhase::loading: return "loading";
        case ModelPhase::ready: return "ready";
        case ModelPhase::draining: return "draining";
        case ModelPhase::parked: return "parked";
    }
    return "unknown";
}

class CancelState {
  public:
    CancelState() noexcept = default;
    CancelState(const CancelState&) = delete;
    CancelState& operator=(const CancelState&) = delete;

    std::uint64_t begin_run(std::function<void()> cancel_hook = {}) {
        std::lock_guard lk(cancel_mu_);
        const std::uint64_t epoch = ++next_epoch_;
        run_epoch_ = epoch;
        active_ = true;
        cancel_hook_ = std::move(cancel_hook);
        cancelled_.store(false, std::memory_order_release);
        return epoch;
    }

    bool request_cancel(std::uint64_t epoch) noexcept {
        if (epoch == 0) return false;
        std::lock_guard lk(cancel_mu_);
        if (!active_ || run_epoch_ != epoch) return false;
        cancelled_.store(true, std::memory_order_release);
        invoke_hook_locked();
        return true;
    }

    void end_run(std::uint64_t epoch) noexcept {
        if (epoch == 0) return;
        std::lock_guard lk(cancel_mu_);
        if (active_ && run_epoch_ == epoch) {
            active_ = false;
            cancel_hook_ = nullptr;
        }
    }

    bool check_cancelled(std::uint64_t epoch = 0) noexcept {
        if (!cancelled_.load(std::memory_order_acquire)) return false;
        std::lock_guard lk(cancel_mu_);
        if (!cancelled_.load(std::memory_order_acquire)) return false;
        if (epoch != 0 && (!active_ || run_epoch_ != epoch)) return false;
        if (active_) invoke_hook_locked();
        return true;
    }

    bool is_cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }

  private:
    void invoke_hook_locked() noexcept {
        if (!cancel_hook_) return;
        try {
            cancel_hook_();
        } catch (...) {
        }
    }

    mutable std::mutex cancel_mu_;
    std::atomic<bool> cancelled_{false};
    std::uint64_t next_epoch_ = 0;
    std::uint64_t run_epoch_ = 0;
    bool active_ = false;
    std::function<void()> cancel_hook_;
};

template <class T>
class DecodedRefs {
  public:
    DecodedRefs() noexcept = default;
    DecodedRefs(std::optional<T> payload_in, admission::Ledger::Grant grant_in) noexcept
        : payload_(std::move(payload_in)), grant_(std::move(grant_in)) {}
    DecodedRefs(T payload_in, admission::Ledger::Grant grant_in) noexcept(
        std::is_nothrow_move_constructible_v<T>)
        : payload_(std::move(payload_in)), grant_(std::move(grant_in)) {}
    ~DecodedRefs() noexcept { reset(); }

    DecodedRefs(const DecodedRefs&) = delete;
    DecodedRefs& operator=(const DecodedRefs&) = delete;

    DecodedRefs(DecodedRefs&& other) noexcept
        : payload_(std::move(other.payload_)), grant_(std::move(other.grant_)) {
        other.payload_.reset();
    }

    DecodedRefs& operator=(DecodedRefs&& other) noexcept {
        if (this != &other) {
            reset();
            payload_ = std::move(other.payload_);
            other.payload_.reset();
            grant_ = std::move(other.grant_);
        }
        return *this;
    }

    void reset() noexcept {
        grant_.teardown([this]() noexcept { payload_.reset(); });
    }

    void absorb(admission::Ledger::Grant&& extra_grant) { grant_.absorb(std::move(extra_grant)); }

    template <class AcquireFn>
    void reserve_and_back(std::size_t bytes, AcquireFn&& acquire) {
        reset();
        if (bytes == 0) {
            payload_ = acquire();
            return;
        }
        admission::Ledger::Grant grant = cuda::reserve_host_ram(bytes);
        grant.back([&] { payload_ = acquire(); }, [&]() noexcept { payload_.reset(); });
        grant_ = std::move(grant);
    }

    template <class AcquireFn>
    void absorb_decode(std::size_t bytes, AcquireFn&& acquire) {
        if (bytes == 0) {
            acquire(payload_);
            return;
        }
        admission::Ledger::Grant extra = cuda::reserve_host_ram(bytes);
        extra.back([&] { acquire(payload_); });
        try {
            grant_.absorb(std::move(extra));
        } catch (...) {
            extra.teardown([this]() noexcept { payload_.reset(); });
            throw;
        }
    }

    bool has_value() const noexcept { return payload_.has_value(); }
    explicit operator bool() const noexcept { return has_value(); }
    bool is_backed() const noexcept { return grant_.is_backed(); }

    T& value() { return *payload_; }
    const T& value() const { return *payload_; }
    std::optional<T>& payload() noexcept { return payload_; }
    const std::optional<T>& payload() const noexcept { return payload_; }
    admission::Ledger::Grant& grant() noexcept { return grant_; }
    const admission::Ledger::Grant& grant() const noexcept { return grant_; }

  private:
    std::optional<T> payload_;
    admission::Ledger::Grant grant_;
};

using DecodedGrant = DecodedRefs<std::vector<std::byte>>;

struct SyncCancelToken {
    std::shared_ptr<CancelState> state = std::make_shared<CancelState>();
    std::atomic<bool> disconnected{false};
    std::atomic<std::uint64_t> epoch{0};
    std::function<void()> on_wake;

    void trigger_disconnect() noexcept {
        disconnected.store(true, std::memory_order_release);
        const std::uint64_t ep = epoch.load(std::memory_order_acquire);
        if (ep != 0 && state) state->request_cancel(ep);
        if (on_wake) {
            try {
                on_wake();
            } catch (...) {
            }
        }
    }

    bool is_cancelled() const noexcept {
        return disconnected.load(std::memory_order_acquire) || (state && state->is_cancelled());
    }
};

struct VramInfo {
    std::uint64_t free_mb = 0;
    std::uint64_t total_mb = 0;
};

struct ImageRenderRequest {
    std::string model;
    std::string prompt;
    std::string size;
    int width = 0;
    int height = 0;
    std::uint64_t seed = 0;
    std::string response_format = "b64_json";
    std::string output_format = "png";
    int output_compression = -1;
    bool is_edit = false;
    std::vector<std::string> refs;
    std::string mask_path;
    std::string mask_suffix;
    std::filesystem::path output_path;
    cli::RenderSpec spec;
};

struct ImageRenderResult {
    int width = 0;
    int height = 0;
    std::filesystem::path output_path;
    double wall_ms = 0.0;
};

struct VideoRenderRequest {
    std::string job_id;
    std::string model;
    std::string prompt;
    std::string size;
    int width = 0;
    int height = 0;
    int frames = 0;
    double fps = 24.0;
    double seconds = 0.0;
    std::optional<std::string> remixed_from_video_id;
    std::filesystem::path output_path;
    nlohmann::json payload_json = nlohmann::json::object();
    cli::RenderSpec spec;
    std::vector<cli::ShotEntry> shots;
    const engine::Family* family = nullptr;
    bool has_render_spec = false;
};

struct VideoRenderResult {
    int frames = 0;
    int width = 0;
    int height = 0;
    double wall_ms = 0.0;
    double dit_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;
    double io_ms = 0.0;
    bool cache_hit = false;
    nlohmann::json meta_json = nlohmann::json::object();
};

struct LegacyRenderRequest {
    nlohmann::json body_json = nlohmann::json::object();
    std::string out;
    cli::RenderSpec spec;
};

struct LegacyRenderResult {
    std::string out;
    int frames = 0;
    int width = 0;
    int height = 0;
    double wall_ms = 0.0;
    double dit_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;
    double io_ms = 0.0;
    bool cache_hit = false;
};

using ProgressFn = std::function<void(int progress_pct)>;
using PreviewFn = std::function<void(PreviewFrame frame)>;

struct RenderContext {
    CancelState* cancel = nullptr;
    std::uint64_t run_epoch = 0;
    ProgressFn on_progress;
    PreviewFn on_preview;

    bool check_cancelled() const noexcept {
        return cancel != nullptr && cancel->check_cancelled(run_epoch);
    }
};

struct RenderBackend {
    std::string gpu_name = "CPU";
    std::string default_model = "tela";
    std::filesystem::path models_dir;
    std::vector<parse::ModelRoot> model_roots;
    std::string log_format = "text";
    std::function<void(std::string_view)> log_sink;
    bool preload_codecs = false;
    bool strict_fastpath = false;

    std::function<nlohmann::json()> list_models;
    std::function<nlohmann::json()> list_refmods;
    std::function<std::optional<engine::ModelSpec>(std::string_view)> resolve_spec;
    std::function<const engine::Family*(std::string_view)> resolve_family;
    std::function<void(std::span<const std::filesystem::path>, const std::filesystem::path&,
                       std::string_view)>
        concat_clips;
    std::function<ResidencyInfo()> residency;
    std::function<VramInfo()> vram_info;
    std::function<VramInfo()> free_vram;
    std::function<void()> cancel_hook;
    std::function<cli::RenderResult(const cli::RenderSpec&, const RenderContext&)> render;
    std::function<ImageRenderResult(const ImageRenderRequest&, const RenderContext&)> render_image;
    std::function<VideoRenderResult(const VideoRenderRequest&, const RenderContext&)> render_video;
    std::function<LegacyRenderResult(const LegacyRenderRequest&, const RenderContext&)> render_legacy;
};

struct RenderRouterConfig {
    bool start_free = false;
    bool initially_ready = true;
    std::int64_t idle_unload_s = 0;
    std::int64_t idle_unload_ms = 0;
    std::int64_t claim_lease_ttl_s = 3600;
    std::int64_t drain_timeout_s = 30;
    bool virtual_clock = false;
};

class RenderRouter {
  public:
    RenderRouter(Clock& clock_in, JobStore& jobs_in, Metrics& metrics_in,
                 RenderBackend backend_in, RenderRouterConfig config_in = {});
    ~RenderRouter() noexcept;

    RenderRouter(const RenderRouter&) = delete;
    RenderRouter& operator=(const RenderRouter&) = delete;

    void start();
    void stop() noexcept;

    void set_ready(bool ready) noexcept;
    void set_default_model(std::string model);
    std::string default_model() const;

    bool start_drain() noexcept;
    bool resume() noexcept;
    bool wait_drain(std::chrono::milliseconds timeout_ms) noexcept;

    ModelPhase phase() const noexcept;
    bool is_vram_loaded() const noexcept;
    bool is_parked() const noexcept;

    const RenderBackend& backend() const noexcept { return backend_; }
    const RenderRouterConfig& config() const noexcept { return config_; }
    std::vector<parse::ModelRoot> active_roots() const;
    std::chrono::milliseconds idle_unload_duration() const noexcept {
        if (config_.idle_unload_ms > 0) return std::chrono::milliseconds(config_.idle_unload_ms);
        if (config_.idle_unload_s > 0) return std::chrono::seconds(config_.idle_unload_s);
        return std::chrono::milliseconds{0};
    }

    nlohmann::json list_models() const;
    nlohmann::json list_refmods() const;
    VramInfo vram_info() const;
    bool has_live_residency() const noexcept { return static_cast<bool>(backend_.residency); }
    ResidencyInfo residency() const;

    VramInfo free_vram_now();
    bool check_idle_unload();  // dead-wiring-ok: test-hook
    void notify_clock_advanced() noexcept;

    std::optional<JobSnapshot> enqueue_video(JobSpec spec);
    bool cancel_video_job(std::string_view job_id) noexcept;
    void cancel_active() noexcept;

    std::shared_ptr<SyncCancelToken> make_sync_cancel_token();
    ImageRenderResult run_sync_image(const ImageRenderRequest& request,
                                     const std::shared_ptr<SyncCancelToken>& token,
                                     const PreviewFn& on_preview = {});
    LegacyRenderResult run_sync_legacy(const LegacyRenderRequest& request,
                                       const std::shared_ptr<SyncCancelToken>& token);

  private:
    template <class Fn>
    auto run_sync_render(const std::shared_ptr<SyncCancelToken>& token, Fn&& render_fn);
    bool is_idle_unload_due_locked() const noexcept;
    void worker_loop();
    void run_claimed_video(ClaimedJob claimed);
    bool execute_idle_unload();

    Clock& clock_;
    JobStore& jobs_;
    Metrics& metrics_;
    RenderBackend backend_;
    RenderRouterConfig config_;

    mutable std::mutex router_mu_;
    std::condition_variable router_cv_;
    ModelPhase phase_ = ModelPhase::loading;
    ModelPhase pre_drain_phase_ = ModelPhase::loading;
    bool gpu_busy_ = false;
    bool free_in_progress_ = false;
    bool draining_ = false;
    bool stop_requested_ = false;
    bool worker_started_ = false;
    std::uint64_t render_epoch_ = 0;
    std::uint64_t clock_tick_ = 0;
    Clock::SteadyPoint last_idle_tp_{};
    std::string default_model_;

    CancelState video_cancel_;
    std::string active_video_id_;
    std::uint64_t active_video_run_epoch_ = 0;
    std::shared_ptr<CancelState> active_sync_cancel_;
    std::uint64_t active_sync_run_epoch_ = 0;

    std::thread worker_;
};

}  // namespace tela::serve
