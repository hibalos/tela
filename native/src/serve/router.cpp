#include "serve/router.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/scope_guard.h"
#include "serve/protocol.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

void remove_file_quiet(const fs::path& path) noexcept {
    if (path.empty()) return;
    std::error_code ec;
    fs::remove(path, ec);
}

}  // namespace

RenderRouter::RenderRouter(Clock& clock_in, JobStore& jobs_in, Metrics& metrics_in,
                           RenderBackend backend_in, RenderRouterConfig config_in)
    : clock_(clock_in),
      jobs_(jobs_in),
      metrics_(metrics_in),
      backend_(std::move(backend_in)),
      config_(config_in),
      phase_(config_.start_free ? ModelPhase::unloaded
                                : (config_.initially_ready ? ModelPhase::ready
                                                           : ModelPhase::loading)),
      pre_drain_phase_(phase_),
      last_idle_tp_(clock_.steady_now()),
      default_model_(backend_.default_model.empty() ? std::string("tela") : backend_.default_model) {}

RenderRouter::~RenderRouter() noexcept { stop(); }

void RenderRouter::start() {
    std::lock_guard lk(router_mu_);
    if (worker_started_ || stop_requested_) return;
    worker_started_ = true;
    worker_ = std::thread([this] { worker_loop(); });
}

void RenderRouter::stop() noexcept {
    std::thread to_join;
    {
        std::lock_guard lk(router_mu_);
        stop_requested_ = true;
        draining_ = true;
        if (active_video_run_epoch_ != 0) {
            video_cancel_.request_cancel(active_video_run_epoch_);
        }
        if (active_sync_cancel_ && active_sync_run_epoch_ != 0) {
            active_sync_cancel_->request_cancel(active_sync_run_epoch_);
        }
        to_join = std::move(worker_);
        worker_started_ = false;
    }
    router_cv_.notify_all();
    if (to_join.joinable() && to_join.get_id() != std::this_thread::get_id()) {
        to_join.join();
    }
}

void RenderRouter::set_ready(bool ready) noexcept {
    {
        std::lock_guard lk(router_mu_);
        if (stop_requested_) return;
        const ModelPhase target =
            ready ? (config_.start_free && phase_ == ModelPhase::unloaded ? ModelPhase::unloaded
                                                                          : ModelPhase::ready)
                  : ModelPhase::loading;
        if (draining_) {
            pre_drain_phase_ = target;
            return;
        }
        phase_ = target;
        pre_drain_phase_ = target;
        if (!gpu_busy_ && !free_in_progress_ && jobs_.stats().queued == 0) {
            last_idle_tp_ = clock_.steady_now();
        }
    }
    router_cv_.notify_all();
}

void RenderRouter::set_default_model(std::string model) {
    std::lock_guard lk(router_mu_);
    default_model_ = model.empty() ? std::string("tela") : std::move(model);
}

std::string RenderRouter::default_model() const {
    std::lock_guard lk(router_mu_);
    return default_model_;
}

bool RenderRouter::start_drain() noexcept {
    bool changed = false;
    {
        std::lock_guard lk(router_mu_);
        if (!draining_) {
            pre_drain_phase_ = phase_;
            draining_ = true;
            if (phase_ == ModelPhase::ready) phase_ = ModelPhase::draining;
            changed = true;
        }
    }
    router_cv_.notify_all();
    return changed;
}

bool RenderRouter::resume() noexcept {
    bool changed = false;
    {
        std::lock_guard lk(router_mu_);
        if (!stop_requested_ && draining_) {
            draining_ = false;
            if (phase_ == ModelPhase::draining) phase_ = pre_drain_phase_;
            last_idle_tp_ = clock_.steady_now();
            changed = true;
        }
    }
    router_cv_.notify_all();
    return changed;
}

bool RenderRouter::wait_drain(std::chrono::milliseconds timeout_ms) noexcept {
    std::unique_lock lk(router_mu_);
    auto is_drained = [&] { return !gpu_busy_ && !free_in_progress_; };
    if (timeout_ms.count() <= 0) return is_drained();
    return router_cv_.wait_for(lk, timeout_ms, is_drained);
}

ModelPhase RenderRouter::phase() const noexcept {
    std::lock_guard lk(router_mu_);
    return phase_;
}

bool RenderRouter::is_vram_loaded() const noexcept {
    std::lock_guard lk(router_mu_);
    return phase_ == ModelPhase::ready;
}

bool RenderRouter::is_parked() const noexcept {
    std::lock_guard lk(router_mu_);
    return phase_ == ModelPhase::unloaded || phase_ == ModelPhase::parked;
}

std::vector<parse::ModelRoot> RenderRouter::active_roots() const {
    if (!backend_.model_roots.empty()) return backend_.model_roots;
    if (backend_.models_dir.empty()) return {};
    return {parse::ModelRoot{backend_.models_dir, "explicit"}};
}

nlohmann::json RenderRouter::list_models() const {
    const fetch::ScopedOffline no_remote_fetch;
    if (backend_.list_models) return backend_.list_models();
    const std::string def = default_model();
    const auto roots = active_roots();
    if (!roots.empty()) return cli::scan_diffusion_models(roots, def);
    return {
        {"object", "list"},
        {"data", nlohmann::json::array({{{"id", def}, {"object", "model"}, {"owned_by", "tela"}}})},
    };
}

nlohmann::json RenderRouter::list_refmods() const {
    const fetch::ScopedOffline no_remote_fetch;
    if (backend_.list_refmods) return backend_.list_refmods();
    struct RefmodEntry {
        std::string id;
        std::uint64_t bytes = 0;
    };
    std::vector<RefmodEntry> entries;
    std::set<std::string> seen;
    for (const parse::ModelRoot& root : active_roots()) {
        if (root.dir.empty()) continue;
        const fs::path dir = root.dir / "refmods";
        std::error_code dir_ec;
        if (!fs::is_directory(dir, dir_ec) || dir_ec) continue;
        for (const auto& entry : fs::directory_iterator(dir, dir_ec)) {
            if (dir_ec) break;
            std::error_code f_ec;
            if (entry.is_symlink(f_ec) || f_ec) continue;
            if (!entry.is_regular_file(f_ec) || f_ec) continue;
            if (parse::ascii_lower(parse::utf8_from_path(entry.path().extension())) != ".safetensors") {
                continue;
            }
            const std::string id = parse::utf8_from_path(entry.path().stem());
            if (id.empty() || id.find_first_of("/\\:") != std::string::npos || id == "." || id == "..") {
                continue;
            }
            if (!seen.insert(id).second) continue;
            std::error_code sz_ec;
            const std::uint64_t bytes = entry.file_size(sz_ec);
            entries.push_back({id, sz_ec ? 0 : bytes});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const RefmodEntry& a, const RefmodEntry& b) { return a.id < b.id; });
    nlohmann::json data = nlohmann::json::array();
    for (const RefmodEntry& e : entries) {
        data.push_back({{"id", e.id}, {"object", "refmod"}, {"bytes", e.bytes}});
    }
    return {{"object", "list"}, {"data", std::move(data)}};
}

VramInfo RenderRouter::vram_info() const {
    if (backend_.vram_info) return backend_.vram_info();
    return {};
}

ResidencyInfo RenderRouter::residency() const {
    if (backend_.residency) return backend_.residency();
    ResidencyInfo info{};
    info.preload_requested = backend_.preload_codecs;
    return info;
}

VramInfo RenderRouter::free_vram_now() {
    const fetch::ScopedOffline no_remote_fetch;
    if (!backend_.free_vram) {
        throw ServeError(500, "free_vram unavailable");
    }

    std::uint64_t seen_epoch = 0;
    ModelPhase prev_phase = ModelPhase::unloaded;
    {
        std::unique_lock lk(router_mu_);
        router_cv_.wait(lk, [&] { return stop_requested_ || (!gpu_busy_ && !free_in_progress_); });
        if (stop_requested_) {
            throw ServeError(503, "server is shutting down", std::nullopt, "service_unavailable");
        }
        gpu_busy_ = true;
        free_in_progress_ = true;
        prev_phase = phase_;
        if (phase_ == ModelPhase::ready) phase_ = ModelPhase::draining;
        seen_epoch = render_epoch_;
    }

    bool freed = false;
    const ScopeGuard release_free([&] {
        {
            std::lock_guard lk(router_mu_);
            gpu_busy_ = false;
            free_in_progress_ = false;
            if (freed && render_epoch_ == seen_epoch) {
                phase_ = ModelPhase::parked;
                last_idle_tp_ = clock_.steady_now();
            } else if (!freed && phase_ == ModelPhase::draining) {
                phase_ = prev_phase;
            }
        }
        router_cv_.notify_all();
    });

    const VramInfo info = backend_.free_vram();
    freed = true;
    return info;
}

bool RenderRouter::is_idle_unload_due_locked() const noexcept {
    const auto idle_dur = idle_unload_duration();
    if (idle_dur.count() <= 0 || !backend_.free_vram) return false;
    if (phase_ != ModelPhase::ready || gpu_busy_ || free_in_progress_ || draining_ ||
        stop_requested_) {
        return false;
    }
    const JobStats js = jobs_.stats();
    if (js.queued > 0 || js.in_progress > 0) return false;
    return clock_.steady_now() >= last_idle_tp_ + idle_dur;
}

bool RenderRouter::execute_idle_unload() {
    const fetch::ScopedOffline no_remote_fetch;
    std::uint64_t seen_epoch = 0;
    {
        std::lock_guard lk(router_mu_);
        if (!is_idle_unload_due_locked()) return false;
        gpu_busy_ = true;
        free_in_progress_ = true;
        phase_ = ModelPhase::draining;
        seen_epoch = render_epoch_;
    }

    bool freed = false;
    const ScopeGuard release_unload([&] {
        {
            std::lock_guard lk(router_mu_);
            gpu_busy_ = false;
            free_in_progress_ = false;
            if (freed && render_epoch_ == seen_epoch) {
                phase_ = ModelPhase::parked;
            } else if (phase_ == ModelPhase::draining) {
                phase_ = ModelPhase::ready;
                last_idle_tp_ = clock_.steady_now();
            }
        }
        router_cv_.notify_all();
    });

    try {
        (void)backend_.free_vram();
        freed = true;
    } catch (...) {
        freed = false;
    }
    return freed;
}

bool RenderRouter::check_idle_unload() { return execute_idle_unload(); }  // dead-wiring-ok: test-hook

void RenderRouter::notify_clock_advanced() noexcept {
    {
        std::lock_guard lk(router_mu_);
        ++clock_tick_;
    }
    router_cv_.notify_all();
}

std::optional<JobSnapshot> RenderRouter::enqueue_video(JobSpec spec) {
    std::optional<JobSnapshot> snap = jobs_.enqueue(std::move(spec));
    if (snap.has_value()) router_cv_.notify_all();
    return snap;
}

bool RenderRouter::cancel_video_job(std::string_view job_id) noexcept {
    std::lock_guard lk(router_mu_);
    if (active_video_run_epoch_ == 0 || active_video_id_ != job_id) return false;
    return video_cancel_.request_cancel(active_video_run_epoch_);
}

void RenderRouter::cancel_active() noexcept {
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
        if (active_video_run_epoch_ != 0) {
            video_cancel_.request_cancel(active_video_run_epoch_);
        }
        if (active_sync_cancel_ && active_sync_run_epoch_ != 0) {
            active_sync_cancel_->request_cancel(active_sync_run_epoch_);
        }
    }
    router_cv_.notify_all();
}

std::shared_ptr<SyncCancelToken> RenderRouter::make_sync_cancel_token() {
    auto token = std::make_shared<SyncCancelToken>();
    token->on_wake = [this]() noexcept {
        { std::lock_guard lk(router_mu_); }
        router_cv_.notify_all();
    };
    return token;
}

template <class Fn>
auto RenderRouter::run_sync_render(const std::shared_ptr<SyncCancelToken>& token, Fn&& render_fn) {
    const fetch::ScopedOffline no_remote_fetch;
    const std::shared_ptr<CancelState> cancel =
        (token && token->state) ? token->state : std::make_shared<CancelState>();
    const auto t0 = clock_.steady_now();

    std::uint64_t run_epoch = 0;
    ModelPhase prev_phase = ModelPhase::unloaded;
    {
        std::unique_lock lk(router_mu_);
        router_cv_.wait(lk, [&] {
            return stop_requested_ || draining_ || (token && token->is_cancelled()) ||
                   (!gpu_busy_ && !free_in_progress_);
        });
        if (stop_requested_ || draining_) {
            throw ServeError(503, "server is shutting down", std::nullopt, "service_unavailable");
        }
        if (token && token->is_cancelled()) {
            metrics_.record_cancellation();
            throw ServeError(499, "request cancelled", std::nullopt, "cancelled");
        }
        gpu_busy_ = true;
        ++render_epoch_;
        prev_phase = phase_;
        if (phase_ == ModelPhase::unloaded || phase_ == ModelPhase::parked) {
            phase_ = ModelPhase::loading;
        }
        run_epoch = cancel->begin_run(backend_.cancel_hook);
        active_sync_cancel_ = cancel;
        active_sync_run_epoch_ = run_epoch;
        if (token) {
            token->epoch.store(run_epoch, std::memory_order_release);
            if (token->disconnected.load(std::memory_order_acquire)) {
                cancel->request_cancel(run_epoch);
            }
        }
    }

    bool succeeded = false;
    const ScopeGuard release_sync([&] {
        cancel->end_run(run_epoch);
        if (token) token->epoch.store(0, std::memory_order_release);
        {
            std::lock_guard lk(router_mu_);
            active_sync_cancel_.reset();
            active_sync_run_epoch_ = 0;
            gpu_busy_ = false;
            if (succeeded) {
                phase_ = ModelPhase::ready;
            } else if (phase_ == ModelPhase::loading) {
                phase_ = prev_phase;
            }
            if (jobs_.stats().queued == 0) last_idle_tp_ = clock_.steady_now();
        }
        router_cv_.notify_all();
    });

    if (cancel->is_cancelled()) {
        metrics_.record_cancellation();
        throw ServeError(499, "request cancelled", std::nullopt, "cancelled");
    }

    RenderContext ctx;
    ctx.cancel = cancel.get();
    ctx.run_epoch = run_epoch;
    ctx.on_progress = [cancel, run_epoch](int) { (void)cancel->check_cancelled(run_epoch); };

    auto result = render_fn(ctx);
    if (cancel->is_cancelled()) {
        metrics_.record_cancellation();
        throw ServeError(499, "request cancelled", std::nullopt, "cancelled");
    }
    succeeded = true;
    metrics_.record_render();
    metrics_.observe_e2e(std::chrono::duration<double>(clock_.steady_now() - t0).count());
    return result;
}

ImageRenderResult RenderRouter::run_sync_image(const ImageRenderRequest& request,
                                               const std::shared_ptr<SyncCancelToken>& token,
                                               const PreviewFn& on_preview) {
    if (backend_.render_image) {
        return run_sync_render(token, [&](RenderContext& ctx) {
            ctx.on_preview = on_preview;
            return backend_.render_image(request, ctx);
        });
    }
    if (!backend_.render) throw ServeError(500, "render backend not configured");
    return run_sync_render(token, [&](RenderContext& ctx) {
        ctx.on_preview = on_preview;
        const cli::RenderResult rr = backend_.render(request.spec, ctx);
        return ImageRenderResult{
            rr.width, rr.height,
            rr.out.empty() ? request.output_path : parse::path_from_utf8(rr.out), rr.wall_ms};
    });
}

LegacyRenderResult RenderRouter::run_sync_legacy(const LegacyRenderRequest& request,
                                                 const std::shared_ptr<SyncCancelToken>& token) {
    if (backend_.render_legacy) {
        return run_sync_render(token, [&](const RenderContext& ctx) {
            return backend_.render_legacy(request, ctx);
        });
    }
    if (!backend_.render) throw ServeError(500, "render backend not configured");
    return run_sync_render(token, [&](const RenderContext& ctx) {
        const cli::RenderResult rr = backend_.render(request.spec, ctx);
        return LegacyRenderResult{rr.out, rr.frames, rr.width, rr.height, rr.wall_ms, rr.dit_ms,
                                  rr.encode_ms, rr.decode_ms, rr.io_ms, rr.cache_hit};
    });
}

void RenderRouter::worker_loop() {
    while (true) {
        bool try_claim_next = false;
        bool try_idle_unload = false;
        {
            std::unique_lock lk(router_mu_);
            const std::uint64_t seen_tick = clock_tick_;
            const auto has_work = [&] {
                if (stop_requested_) return true;
                if (gpu_busy_ || free_in_progress_) return false;
                if (!draining_ && jobs_.stats().queued > 0) return true;
                if (is_idle_unload_due_locked()) return true;
                return false;
            };
            const auto idle_dur = idle_unload_duration();
            const auto can_arm_idle = [&] {
                return !config_.virtual_clock && idle_dur.count() > 0 &&
                       static_cast<bool>(backend_.free_vram) && phase_ == ModelPhase::ready &&
                       !draining_ && !gpu_busy_ && !free_in_progress_;
            };
            const bool armed_idle = can_arm_idle();
            const auto wake_pred = [&] {
                return clock_tick_ != seen_tick || has_work() || (!armed_idle && can_arm_idle());
            };

            if (!has_work()) {
                if (armed_idle) {
                    const auto deadline = last_idle_tp_ + idle_dur;
                    const auto now = clock_.steady_now();
                    if (now < deadline) {
                        router_cv_.wait_until(lk, deadline, wake_pred);
                    }
                } else {
                    router_cv_.wait(lk, wake_pred);
                }
            }
            if (stop_requested_) return;
            if (gpu_busy_ || free_in_progress_) continue;

            if (!draining_ && jobs_.stats().queued > 0) {
                gpu_busy_ = true;
                try_claim_next = true;
            } else if (is_idle_unload_due_locked()) {
                try_idle_unload = true;
            }
        }

        if (try_idle_unload) {
            (void)execute_idle_unload();
            continue;
        }
        if (!try_claim_next) continue;

        std::optional<ClaimedJob> claimed =
            jobs_.try_claim("gpu-worker-0", config_.claim_lease_ttl_s,
                            std::chrono::milliseconds{0});
        if (!claimed.has_value()) {
            {
                std::lock_guard lk(router_mu_);
                gpu_busy_ = false;
                if (jobs_.stats().queued == 0) last_idle_tp_ = clock_.steady_now();
            }
            router_cv_.notify_all();
            continue;
        }
        run_claimed_video(std::move(*claimed));
    }
}

void RenderRouter::run_claimed_video(ClaimedJob claimed) {
    const fetch::ScopedOffline no_remote_fetch;
    const auto t0 = clock_.steady_now();
    const double queue_wait_s =
        std::max(0.0, static_cast<double>(clock_.unix_now() - claimed.snapshot.created_at_s));
    metrics_.observe_queue_wait(queue_wait_s);

    std::uint64_t run_epoch = 0;
    ModelPhase prev_phase = ModelPhase::unloaded;
    {
        std::lock_guard lk(router_mu_);
        ++render_epoch_;
        prev_phase = phase_;
        if (phase_ == ModelPhase::unloaded || phase_ == ModelPhase::parked) {
            phase_ = ModelPhase::loading;
        }
        run_epoch = video_cancel_.begin_run(backend_.cancel_hook);
        active_video_id_ = claimed.id;
        active_video_run_epoch_ = run_epoch;
        if (stop_requested_) {
            video_cancel_.request_cancel(run_epoch);
        }
    }

    bool succeeded = false;
    const ScopeGuard release_gpu([&] {
        video_cancel_.end_run(run_epoch);
        {
            std::lock_guard lk(router_mu_);
            active_video_id_.clear();
            active_video_run_epoch_ = 0;
            gpu_busy_ = false;
            if (succeeded) {
                phase_ = ModelPhase::ready;
            } else if (phase_ == ModelPhase::loading) {
                phase_ = prev_phase;
            }
            if (jobs_.stats().queued == 0) last_idle_tp_ = clock_.steady_now();
        }
        router_cv_.notify_all();
    });

    if (!jobs_.renew_claim(claimed.id, claimed.claim_epoch, config_.claim_lease_ttl_s)) {
        video_cancel_.request_cancel(run_epoch);
    }

    if (video_cancel_.is_cancelled()) {
        metrics_.record_cancellation();
        (void)jobs_.fail(claimed.id, claimed.claim_epoch, "server_error", "cancelled");
        remove_file_quiet(claimed.snapshot.output_path);
        return;
    }

    VideoRenderRequest req;
    req.job_id = claimed.id;
    req.model = claimed.snapshot.model;
    req.prompt = claimed.snapshot.prompt;
    req.size = claimed.snapshot.size_label;
    (void)parse_size_dims(req.size, req.width, req.height);
    req.frames = claimed.snapshot.frames;
    req.fps = claimed.snapshot.fps;
    req.seconds = claimed.snapshot.seconds;
    req.remixed_from_video_id = claimed.snapshot.remixed_from_video_id;
    req.output_path = claimed.snapshot.output_path;
    req.payload_json = claimed.snapshot.payload_json;
    req.spec = claimed.snapshot.render_spec;
    req.shots = claimed.snapshot.shots;
    req.family = claimed.snapshot.family;
    req.has_render_spec = claimed.snapshot.has_render_spec;

    RenderContext ctx;
    ctx.cancel = &video_cancel_;
    ctx.run_epoch = run_epoch;
    ctx.on_progress = [this, id = claimed.id, epoch = claimed.claim_epoch, run_epoch](int pct) {
        if (video_cancel_.check_cancelled(run_epoch)) return;
        (void)jobs_.record_progress(id, epoch, pct);
    };
    ctx.on_preview = [this, id = claimed.id, epoch = claimed.claim_epoch,
                      run_epoch](PreviewFrame frame) {
        if (video_cancel_.check_cancelled(run_epoch)) return;
        (void)jobs_.record_preview(id, epoch, std::move(frame));
    };

    auto log_video_failure = [&](std::string_view err_msg) noexcept {
        try {
            const std::string line =
                backend_.log_format == "json"
                    ? (nlohmann::json{{"ts", clock_.unix_now()},
                                      {"event", "video_job_failed"},
                                      {"job_id", claimed.id},
                                      {"error", err_msg}}
                           .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                       "\n")
                    : ("tela serve: video job " + claimed.id + " failed: " + std::string(err_msg) +
                       "\n");
            if (backend_.log_sink) {
                backend_.log_sink(line);
            } else {
                write_stderr_locked(line);
            }
        } catch (...) {
        }
    };

    try {
        VideoRenderResult res;
        if (req.has_render_spec && !req.shots.empty() && backend_.render) {
            const cli::RefBundle base_refs = cli::parse_refs(req.spec.refs);
            const cli::ShotConcatFn concat_cb =
                backend_.concat_clips
                    ? cli::ShotConcatFn(
                          [this, dst = req.output_path](std::span<const fs::path> clips,
                                                        const cli::ShotRunStats&) {
                              backend_.concat_clips(clips, dst, {});
                          })
                    : cli::ShotConcatFn{};
            const fs::path work_root = req.output_path.parent_path();
            const cli::ShotRunStats st = cli::execute_shots(
                req.spec, base_refs, req.shots, req.fps, req.output_path, {}, req.family,
                ctx.on_progress,
                [&](const cli::ShotRenderContext& sctx) -> cli::ShotRenderOutput {
                    if (video_cancel_.check_cancelled(run_epoch)) {
                        throw std::runtime_error("cancelled");
                    }
                    RenderContext shot_ctx = ctx;
                    shot_ctx.on_progress = sctx.on_progress;
                    const cli::RenderResult sr = backend_.render(sctx.spec, shot_ctx);
                    cli::ShotRenderOutput out{};
                    out.frames = sr.frames;
                    out.width = sr.width;
                    out.height = sr.height;
                    out.encode_ms = sr.encode_ms;
                    out.pack_ms = sr.pack_ms;
                    out.restore_ms = sr.restore_ms;
                    out.sample_ms = sr.sample_ms;
                    out.decode_ms = sr.decode_ms;
                    out.io_ms = sr.io_ms;
                    out.cache_hit = sr.cache_hit;
                    out.audio_samples = sr.audio_samples;
                    out.audio_rate = sr.audio_rate;
                    std::error_code lf_ec;
                    out.wrote_last_frame =
                        !sctx.last_frame_png.empty() && fs::exists(sctx.last_frame_png, lf_ec);
                    return out;
                },
                work_root, concat_cb);
            const double wall_ms =
                std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
            res = VideoRenderResult{st.frames,   st.width,     st.height,  wall_ms, st.sample_ms,
                                    st.encode_ms, st.decode_ms, st.io_ms,  st.cache_hit, {}};
        } else if (backend_.render_video) {
            res = backend_.render_video(req, ctx);
        } else if (backend_.render) {
            const cli::RenderResult rr = backend_.render(req.spec, ctx);
            res = VideoRenderResult{rr.frames, rr.width, rr.height, rr.wall_ms, rr.dit_ms,
                                    rr.encode_ms, rr.decode_ms, rr.io_ms, rr.cache_hit, {}};
        } else {
            throw std::runtime_error("render backend not configured");
        }
        if (video_cancel_.is_cancelled()) {
            metrics_.record_cancellation();
            (void)jobs_.fail(claimed.id, claimed.claim_epoch, "server_error", "cancelled");
            remove_file_quiet(claimed.snapshot.output_path);
            return;
        }
        succeeded = true;
        metrics_.record_render();
        metrics_.observe_e2e(std::chrono::duration<double>(clock_.steady_now() - t0).count());

        std::error_code sz_ec;
        const std::uint64_t bytes = fs::file_size(claimed.snapshot.output_path, sz_ec);
        nlohmann::json meta = res.meta_json.is_object() ? res.meta_json : nlohmann::json::object();
        if (res.width > 0) meta["width"] = res.width;
        if (res.height > 0) meta["height"] = res.height;
        if (!meta.contains("tela")) {
            meta["tela"] = {
                {"wall_ms", res.wall_ms},
                {"dit_ms", res.dit_ms},
                {"encode_ms", res.encode_ms},
                {"decode_ms", res.decode_ms},
                {"io_ms", res.io_ms},
                {"cache_hit", res.cache_hit},
            };
        }
        (void)jobs_.complete(claimed.id, claimed.claim_epoch, claimed.snapshot.output_path,
                             sz_ec ? 0ULL : bytes, std::move(meta));
    } catch (const std::exception& e) {
        if (video_cancel_.is_cancelled()) {
            metrics_.record_cancellation();
            (void)jobs_.fail(claimed.id, claimed.claim_epoch, "server_error", "cancelled");
        } else {
            log_video_failure(e.what());
            (void)jobs_.fail(claimed.id, claimed.claim_epoch, "server_error", e.what());
        }
        remove_file_quiet(claimed.snapshot.output_path);
    } catch (...) {
        log_video_failure("unknown render error");
        (void)jobs_.fail(claimed.id, claimed.claim_epoch, "server_error", "unknown render error");
        remove_file_quiet(claimed.snapshot.output_path);
    }
}

}  // namespace tela::serve
