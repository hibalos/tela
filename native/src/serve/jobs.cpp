#include "serve/jobs.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace tela::serve {

namespace {

namespace fs = std::filesystem;

void remove_file_quiet(const fs::path& path) noexcept {
    if (path.empty()) return;
    std::error_code ec;
    fs::remove(path, ec);
}

void schedule_unlink(TaskPool* io_pool, fs::path path) noexcept {
    if (path.empty()) return;
    bool submitted = false;
    if (io_pool != nullptr) {
        try {
            submitted = io_pool->submit([p = path]() noexcept { remove_file_quiet(p); });
        } catch (...) {
            submitted = false;
        }
    }
    if (!submitted) remove_file_quiet(path);
}

struct JobRecord {
    std::uint64_t seq = 0;
    std::string id;
    std::string model;
    std::string prompt;
    std::string size_label;
    double fps = 24.0;
    int frames = 0;
    double seconds = 0.0;
    JobStatus status = JobStatus::queued;
    int progress = 0;
    std::uint64_t version = 1;
    std::uint64_t claim_epoch = 0;
    std::int64_t lease_until_s = 0;
    std::string worker_id;
    std::int64_t created_at_s = 0;
    std::optional<std::int64_t> completed_at_s;
    std::optional<std::int64_t> expires_at_s;
    std::optional<std::string> remixed_from_video_id;
    std::optional<std::string> error_code;
    std::optional<std::string> error_message;
    Clock::SteadyPoint started_tp{};
    Clock::SteadyPoint ended_tp{};
    bool has_started = false;
    bool has_ended = false;
    fs::path output_path;
    std::shared_ptr<ArtifactFile> artifact;
    PreviewFrame preview;
    std::uint64_t preview_seq = 0;
    nlohmann::json meta_json = nlohmann::json::object();
    nlohmann::json payload_json = nlohmann::json::object();
    cli::RenderSpec render_spec;
    std::vector<cli::ShotEntry> shots;
    const engine::Family* family = nullptr;
    bool has_render_spec = false;
    TempFiles temp_files;
    std::vector<ArtifactPin> ref_pins;
};

struct WatchEntry {
    std::uint64_t id = 0;
    std::string job_id;
    WatchFn on_update;
    std::optional<JobSnapshot> terminal_snapshot;
};

struct DeferredWork {
    std::vector<WatchFn> watches;
    std::vector<fs::path> unlinks;
    std::vector<TempFiles> temp_files;
    std::vector<std::vector<ArtifactPin>> ref_pins;
    TaskPool* io_pool = nullptr;

    void run() noexcept {
        ref_pins.clear();
        temp_files.clear();
        for (fs::path& p : unlinks) schedule_unlink(io_pool, std::move(p));
        unlinks.clear();
        for (const WatchFn& fn : watches) {
            if (!fn) continue;
            try {
                fn();
            } catch (...) {
            }
        }
        watches.clear();
    }
};

}  // namespace

struct JobStoreCore {
    Clock* clock = nullptr;
    JobStoreConfig config{};
    mutable std::mutex jobs_mu;
    std::condition_variable claim_cv;
    TaskPool* io_pool = nullptr;
    bool stopped = false;
    std::uint64_t next_seq = 0;
    std::uint64_t next_claim_epoch = 0;
    std::uint64_t next_watch_id = 0;
    std::uint64_t live_bytes = 0;
    std::uint64_t pinned_orphan_bytes = 0;

    std::unordered_map<std::string, JobRecord> jobs;
    std::deque<std::string> order;
    std::deque<std::string> queue;
    std::map<std::uint64_t, WatchEntry> watches;

    struct ImageRecord {
        std::shared_ptr<ArtifactFile> artifact;
        std::string content_type;
    };
    std::unordered_map<std::string, ImageRecord> images;
    std::deque<std::string> image_order;

    JobSnapshot make_snapshot_locked(const JobRecord& rec, Clock::SteadyPoint now_tp) const {
        JobSnapshot snap;
        snap.schema_version = k_job_schema_version;
        snap.id = rec.id;
        snap.model = rec.model;
        snap.prompt = rec.prompt;
        snap.size_label = rec.size_label;
        snap.fps = rec.fps;
        snap.frames = rec.frames;
        snap.seconds = rec.seconds;
        snap.status = rec.status;
        snap.progress = rec.progress;
        snap.version = rec.version;
        snap.claim_epoch = rec.claim_epoch;
        snap.lease_until_s = rec.lease_until_s;
        snap.created_at_s = rec.created_at_s;
        snap.completed_at_s = rec.completed_at_s;
        snap.expires_at_s = rec.expires_at_s;
        snap.remixed_from_video_id = rec.remixed_from_video_id;
        snap.error_code = rec.error_code;
        snap.error_message = rec.error_message;
        if (rec.has_started) {
            const auto end_tp = rec.has_ended ? rec.ended_tp : now_tp;
            const double sec = std::chrono::duration<double>(end_tp - rec.started_tp).count();
            snap.elapsed_s = sec > 0.0 ? std::round(sec * 1000.0) / 1000.0 : 0.0;
        }
        snap.output_path = rec.output_path;
        if (rec.artifact && !rec.artifact->pending_unlink) {
            snap.has_artifact = true;
            snap.artifact_bytes = rec.artifact->bytes;
        }
        snap.preview = rec.preview;
        snap.meta_json = rec.meta_json;
        snap.payload_json = rec.payload_json;
        snap.render_spec = rec.render_spec;
        snap.shots = rec.shots;
        snap.family = rec.family;
        snap.has_render_spec = rec.has_render_spec;
        return snap;
    }

    void collect_watches_locked(std::string_view job_id, const JobSnapshot* terminal_snap,
                                std::vector<WatchFn>& out) {
        for (auto& [_, entry] : watches) {
            if (entry.job_id != job_id) continue;
            if (terminal_snap != nullptr) entry.terminal_snapshot = *terminal_snap;
            if (entry.on_update) out.push_back(entry.on_update);
        }
    }

    void release_artifact_locked(const std::shared_ptr<ArtifactFile>& art, DeferredWork& deferred) {
        if (!art) return;
        if (art->tracked_live) {
            art->tracked_live = false;
            if (live_bytes >= art->bytes) {
                live_bytes -= art->bytes;
            } else {
                live_bytes = 0;
            }
            art->pending_unlink = true;
            if (art->pin_count > 0) {
                pinned_orphan_bytes += art->bytes;
            } else if (!art->unlinked) {
                art->unlinked = true;
                deferred.unlinks.push_back(art->local_path);
            }
        }
    }

    void detach_record_resources_locked(JobRecord& rec, DeferredWork& deferred) {
        if (!rec.temp_files.paths.empty()) {
            deferred.temp_files.push_back(std::move(rec.temp_files));
        }
        if (!rec.ref_pins.empty()) {
            deferred.ref_pins.push_back(std::move(rec.ref_pins));
        }
    }

    bool evict_one_terminal_locked(std::string_view skip_id, DeferredWork& deferred) {
        for (auto it = order.begin(); it != order.end(); ++it) {
            if (*it == skip_id) continue;
            const auto jt = jobs.find(*it);
            if (jt == jobs.end() || !is_terminal(jt->second.status)) continue;
            JobRecord& rec = jt->second;
            const JobSnapshot snap = make_snapshot_locked(rec, clock->steady_now());
            collect_watches_locked(rec.id, &snap, deferred.watches);
            release_artifact_locked(rec.artifact, deferred);
            detach_record_resources_locked(rec, deferred);
            jobs.erase(jt);
            order.erase(it);
            return true;
        }
        return false;
    }

    bool evict_one_image_locked(std::string_view skip_id, DeferredWork& deferred) {
        for (auto it = image_order.begin(); it != image_order.end(); ++it) {
            if (*it == skip_id) continue;
            const auto im = images.find(*it);
            if (im != images.end()) {
                release_artifact_locked(im->second.artifact, deferred);
                images.erase(im);
            }
            image_order.erase(it);
            return true;
        }
        return false;
    }

    std::size_t sweep_expired_locked(std::int64_t now_s, DeferredWork& deferred) {
        std::size_t swept = 0;
        const auto now_tp = clock->steady_now();
        for (auto it = order.begin(); it != order.end();) {
            const auto jt = jobs.find(*it);
            if (jt == jobs.end()) {
                it = order.erase(it);
                continue;
            }
            JobRecord& rec = jt->second;
            if (is_terminal(rec.status) && rec.expires_at_s.has_value() &&
                *rec.expires_at_s <= now_s) {
                const JobSnapshot snap = make_snapshot_locked(rec, now_tp);
                collect_watches_locked(rec.id, &snap, deferred.watches);
                release_artifact_locked(rec.artifact, deferred);
                detach_record_resources_locked(rec, deferred);
                jobs.erase(jt);
                it = order.erase(it);
                ++swept;
            } else {
                ++it;
            }
        }
        enforce_work_cap_locked({}, deferred);
        return swept;
    }

    void enforce_work_cap_locked(std::string_view skip_id, DeferredWork& deferred,
                                 bool strict_below = false) {
        if (config.max_work_mb == 0) return;
        const std::uint64_t cap_bytes = static_cast<std::uint64_t>(config.max_work_mb) << 20;
        const auto over_cap = [&] {
            const std::uint64_t used = live_bytes + pinned_orphan_bytes;
            return strict_below ? (used >= cap_bytes) : (used > cap_bytes);
        };
        while (over_cap() && (evict_one_terminal_locked(skip_id, deferred) ||
                              evict_one_image_locked(skip_id, deferred))) {
        }
    }

    std::string allocate_id_locked() {
        char buf[32];
        const unsigned long long n = static_cast<unsigned long long>(next_seq);
        std::snprintf(buf, sizeof(buf), "vid_%08llu", n);
        return std::string(buf);
    }
};

void TempFiles::clear() noexcept {
    for (const fs::path& p : paths) remove_file_quiet(p);
    paths.clear();
}

ArtifactPin::ArtifactPin(std::shared_ptr<JobStoreCore> core_in,
                         std::shared_ptr<ArtifactFile> file_in) noexcept
    : core_(std::move(core_in)), file_(std::move(file_in)) {}

ArtifactPin::ArtifactPin(ArtifactPin&& other) noexcept
    : core_(std::move(other.core_)), file_(std::move(other.file_)) {}

ArtifactPin& ArtifactPin::operator=(ArtifactPin&& other) noexcept {
    if (this != &other) {
        release();
        core_ = std::move(other.core_);
        file_ = std::move(other.file_);
    }
    return *this;
}

void ArtifactPin::release() noexcept {
    std::shared_ptr<JobStoreCore> core = std::move(core_);
    std::shared_ptr<ArtifactFile> file = std::move(file_);
    if (!file) return;
    if (!core) {
        if (file->pending_unlink && !file->unlinked) {
            file->unlinked = true;
            remove_file_quiet(file->local_path);
        }
        return;
    }
    fs::path unlink_path;
    TaskPool* pool = nullptr;
    {
        std::lock_guard lk(core->jobs_mu);
        if (file->pin_count > 0) --file->pin_count;
        if (file->pin_count == 0 && file->pending_unlink && !file->unlinked) {
            file->unlinked = true;
            if (core->pinned_orphan_bytes >= file->bytes) {
                core->pinned_orphan_bytes -= file->bytes;
            } else {
                core->pinned_orphan_bytes = 0;
            }
            unlink_path = file->local_path;
            pool = core->io_pool;
        }
    }
    if (!unlink_path.empty()) schedule_unlink(pool, std::move(unlink_path));
}

ArtifactPin ArtifactPin::clone() const noexcept {
    if (!core_ || !file_) return ArtifactPin{};
    {
        std::lock_guard lk(core_->jobs_mu);
        ++file_->pin_count;
    }
    return ArtifactPin(core_, file_);
}

const fs::path& ArtifactPin::local_path() const noexcept {
    static const fs::path k_empty;
    return file_ ? file_->local_path : k_empty;
}

JobStore::JobStore(Clock& clock_in, JobStoreConfig config_in, TaskPool* io_pool_in)
    : core_(std::make_shared<JobStoreCore>()) {
    core_->clock = &clock_in;
    core_->config = config_in;
    if (core_->config.max_jobs == 0) core_->config.max_jobs = 1;
    core_->io_pool = io_pool_in;
}

JobStore::~JobStore() noexcept {
    stop();
    DeferredWork deferred;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = nullptr;
        core_->io_pool = nullptr;
        for (auto& [_, rec] : core_->jobs) {
            core_->release_artifact_locked(rec.artifact, deferred);
            core_->detach_record_resources_locked(rec, deferred);
        }
        for (auto& [_, img] : core_->images) {
            core_->release_artifact_locked(img.artifact, deferred);
        }
        core_->jobs.clear();
        core_->order.clear();
        core_->queue.clear();
        core_->watches.clear();
        core_->images.clear();
        core_->image_order.clear();
    }
    deferred.run();
}

std::optional<JobSnapshot> JobStore::enqueue(JobSpec spec) {
    DeferredWork deferred;
    std::optional<JobSnapshot> out;
    bool notify_claim = false;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const std::int64_t now_s = core_->clock->unix_now();
        core_->sweep_expired_locked(now_s, deferred);
        bool can_admit = !core_->stopped;
        while (can_admit && core_->jobs.size() >= core_->config.max_jobs) {
            if (!core_->evict_one_terminal_locked({}, deferred)) can_admit = false;
        }
        if (can_admit && core_->config.max_work_mb > 0) {
            const std::uint64_t cap_bytes =
                static_cast<std::uint64_t>(core_->config.max_work_mb) << 20;
            core_->enforce_work_cap_locked({}, deferred, true);
            if (core_->live_bytes + core_->pinned_orphan_bytes >= cap_bytes) can_admit = false;
        }
        if (can_admit) {
            std::string id;
            std::uint64_t seq = 0;
            if (spec.id.empty()) {
                do {
                    seq = ++core_->next_seq;
                    id = core_->allocate_id_locked();
                } while (core_->jobs.contains(id));
            } else {
                seq = ++core_->next_seq;
                id = std::move(spec.id);
            }
            if (!core_->jobs.contains(id)) {
                JobRecord rec;
                rec.seq = seq;
                rec.id = id;
                rec.model = std::move(spec.model);
                rec.prompt = std::move(spec.prompt);
                rec.size_label = std::move(spec.size_label);
                rec.fps = spec.fps;
                rec.frames = spec.frames;
                rec.seconds = spec.seconds;
                rec.status = JobStatus::queued;
                rec.progress = 0;
                rec.version = 1;
                rec.created_at_s = now_s;
                rec.remixed_from_video_id = std::move(spec.remixed_from_video_id);
                rec.output_path = std::move(spec.output_path);
                rec.payload_json = std::move(spec.payload_json);
                rec.render_spec = std::move(spec.render_spec);
                rec.shots = std::move(spec.shots);
                rec.family = spec.family;
                rec.has_render_spec = spec.has_render_spec;
                rec.temp_files = std::move(spec.temp_files);
                rec.ref_pins = std::move(spec.ref_pins);

                out = core_->make_snapshot_locked(rec, core_->clock->steady_now());
                core_->jobs.emplace(id, std::move(rec));
                core_->order.push_back(id);
                core_->queue.push_back(std::move(id));
                notify_claim = true;
            }
        }
    }
    deferred.run();
    if (notify_claim) core_->claim_cv.notify_one();
    return out;
}

std::optional<ClaimedJob> JobStore::try_claim(std::string_view worker_id, std::int64_t lease_ttl_s,
                                              std::chrono::milliseconds wait_timeout_ms) {
    DeferredWork deferred;
    std::optional<ClaimedJob> claimed;
    {
        std::unique_lock lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        if (wait_timeout_ms.count() > 0 && !core_->stopped && core_->queue.empty()) {
            core_->claim_cv.wait_for(lk, wait_timeout_ms,
                                     [&] { return core_->stopped || !core_->queue.empty(); });
        }
        while (!core_->stopped && !core_->queue.empty()) {
            std::string id = std::move(core_->queue.front());
            core_->queue.pop_front();
            const auto it = core_->jobs.find(id);
            if (it == core_->jobs.end() || it->second.status != JobStatus::queued) continue;

            JobRecord& rec = it->second;
            const std::int64_t now_s = core_->clock->unix_now();
            const auto now_tp = core_->clock->steady_now();
            rec.status = JobStatus::in_progress;
            rec.progress = 1;
            ++rec.version;
            rec.claim_epoch = ++core_->next_claim_epoch;
            rec.worker_id.assign(worker_id);
            rec.lease_until_s = now_s + std::max<std::int64_t>(1, lease_ttl_s);
            rec.started_tp = now_tp;
            rec.has_started = true;

            ClaimedJob cj;
            cj.id = rec.id;
            cj.claim_epoch = rec.claim_epoch;
            cj.lease_until_s = rec.lease_until_s;
            cj.worker_id = rec.worker_id;
            cj.snapshot = core_->make_snapshot_locked(rec, now_tp);
            core_->collect_watches_locked(rec.id, nullptr, deferred.watches);
            claimed = std::move(cj);
            break;
        }
    }
    deferred.run();
    return claimed;
}

bool JobStore::renew_claim(std::string_view id, std::uint64_t claim_epoch,
                           std::int64_t lease_ttl_s) {
    if (claim_epoch == 0) return false;
    std::lock_guard lk(core_->jobs_mu);
    const auto it = core_->jobs.find(std::string(id));
    if (it == core_->jobs.end()) return false;
    JobRecord& rec = it->second;
    if (rec.status != JobStatus::in_progress || rec.claim_epoch != claim_epoch) return false;
    rec.lease_until_s = core_->clock->unix_now() + std::max<std::int64_t>(1, lease_ttl_s);
    return true;
}

bool JobStore::record_progress(std::string_view id, std::uint64_t claim_epoch, int progress_pct) {
    if (claim_epoch == 0) return false;
    DeferredWork deferred;
    bool updated = false;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end() && it->second.status == JobStatus::in_progress &&
            it->second.claim_epoch == claim_epoch) {
            it->second.progress = std::clamp(progress_pct, 1, 99);
            ++it->second.version;
            core_->collect_watches_locked(it->second.id, nullptr, deferred.watches);
            updated = true;
        }
    }
    deferred.run();
    return updated;
}

bool JobStore::record_preview(std::string_view id, std::uint64_t claim_epoch,
                              PreviewFrame preview) {
    if (claim_epoch == 0 || !preview.png || preview.png->empty()) return false;
    DeferredWork deferred;
    bool updated = false;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end() && it->second.status == JobStatus::in_progress &&
            it->second.claim_epoch == claim_epoch) {
            preview.seq = ++it->second.preview_seq;
            it->second.preview = std::move(preview);
            ++it->second.version;
            core_->collect_watches_locked(it->second.id, nullptr, deferred.watches);
            updated = true;
        }
    }
    deferred.run();
    return updated;
}

bool JobStore::complete(std::string_view id, std::uint64_t claim_epoch,
                        const fs::path& artifact_path, std::uint64_t artifact_bytes,
                        nlohmann::json meta_json) {
    DeferredWork deferred;
    bool ok = false;
    TaskPool* stale_pool = nullptr;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        stale_pool = core_->io_pool;
        const auto it = core_->jobs.find(std::string(id));
        if (claim_epoch != 0 && it != core_->jobs.end() &&
            it->second.status == JobStatus::in_progress &&
            it->second.claim_epoch == claim_epoch) {
            JobRecord& rec = it->second;
            const std::int64_t now_s = core_->clock->unix_now();
            const auto now_tp = core_->clock->steady_now();
            if (!artifact_path.empty()) {
                auto art = std::make_shared<ArtifactFile>();
                art->local_path = artifact_path;
                art->bytes = artifact_bytes;
                art->tracked_live = true;
                rec.artifact = std::move(art);
                rec.output_path = artifact_path;
                core_->live_bytes += artifact_bytes;
            }
            rec.status = JobStatus::completed;
            rec.progress = 100;
            rec.completed_at_s = now_s;
            if (core_->config.job_ttl_s > 0) rec.expires_at_s = now_s + core_->config.job_ttl_s;
            rec.ended_tp = now_tp;
            rec.has_ended = true;
            rec.preview = {};
            rec.meta_json = std::move(meta_json);
            ++rec.version;

            core_->detach_record_resources_locked(rec, deferred);
            core_->enforce_work_cap_locked(rec.id, deferred);
            const JobSnapshot snap = core_->make_snapshot_locked(rec, now_tp);
            core_->collect_watches_locked(rec.id, &snap, deferred.watches);
            ok = true;
        }
    }
    if (!ok && !artifact_path.empty()) {
        schedule_unlink(stale_pool, artifact_path);
    }
    deferred.run();
    return ok;
}

bool JobStore::fail(std::string_view id, std::uint64_t claim_epoch, std::string_view code,
                    std::string_view message) {
    if (claim_epoch == 0) return false;
    DeferredWork deferred;
    bool ok = false;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end() && it->second.status == JobStatus::in_progress &&
            it->second.claim_epoch == claim_epoch) {
            JobRecord& rec = it->second;
            const std::int64_t now_s = core_->clock->unix_now();
            const auto now_tp = core_->clock->steady_now();
            rec.status = JobStatus::failed;
            rec.error_code = code.empty() ? std::string("server_error") : std::string(code);
            rec.error_message = std::string(message);
            rec.preview = {};
            rec.ended_tp = now_tp;
            rec.has_ended = true;
            if (core_->config.job_ttl_s > 0) rec.expires_at_s = now_s + core_->config.job_ttl_s;
            ++rec.version;

            core_->detach_record_resources_locked(rec, deferred);
            const JobSnapshot snap = core_->make_snapshot_locked(rec, now_tp);
            core_->collect_watches_locked(rec.id, &snap, deferred.watches);
            ok = true;
        }
    }
    deferred.run();
    return ok;
}

bool JobStore::nack(std::string_view id, std::uint64_t claim_epoch, bool requeue) {
    if (claim_epoch == 0) return false;
    DeferredWork deferred;
    bool ok = false;
    bool notify_claim = false;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end() && it->second.status == JobStatus::in_progress &&
            it->second.claim_epoch == claim_epoch) {
            JobRecord& rec = it->second;
            const std::int64_t now_s = core_->clock->unix_now();
            const auto now_tp = core_->clock->steady_now();
            rec.preview = {};
            if (requeue) {
                rec.status = JobStatus::queued;
                rec.progress = 0;
                rec.worker_id.clear();
                rec.lease_until_s = 0;
                rec.claim_epoch = ++core_->next_claim_epoch;
                ++rec.version;
                core_->queue.push_back(rec.id);
                core_->collect_watches_locked(rec.id, nullptr, deferred.watches);
                notify_claim = true;
            } else {
                rec.status = JobStatus::failed;
                rec.error_code = "server_error";
                rec.error_message = "worker nack";
                rec.ended_tp = now_tp;
                rec.has_ended = true;
                if (core_->config.job_ttl_s > 0) rec.expires_at_s = now_s + core_->config.job_ttl_s;
                ++rec.version;
                core_->detach_record_resources_locked(rec, deferred);
                const JobSnapshot snap = core_->make_snapshot_locked(rec, now_tp);
                core_->collect_watches_locked(rec.id, &snap, deferred.watches);
            }
            ok = true;
        }
    }
    deferred.run();
    if (notify_claim) core_->claim_cv.notify_one();
    return ok;
}

std::size_t JobStore::reclaim_expired(std::int64_t now_s) {
    DeferredWork deferred;
    std::size_t reclaimed = 0;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        for (const std::string& id : core_->order) {
            const auto it = core_->jobs.find(id);
            if (it == core_->jobs.end()) continue;
            JobRecord& rec = it->second;
            if (rec.status != JobStatus::in_progress) continue;
            if (rec.lease_until_s <= 0 || rec.lease_until_s > now_s) continue;
            rec.status = JobStatus::queued;
            rec.progress = 0;
            rec.preview = {};
            rec.worker_id.clear();
            rec.lease_until_s = 0;
            rec.claim_epoch = ++core_->next_claim_epoch;
            ++rec.version;
            core_->queue.push_back(rec.id);
            core_->collect_watches_locked(rec.id, nullptr, deferred.watches);
            ++reclaimed;
        }
    }
    deferred.run();
    if (reclaimed > 0) core_->claim_cv.notify_all();
    return reclaimed;
}

std::size_t JobStore::sweep_expired(std::int64_t now_s) {
    DeferredWork deferred;
    std::size_t swept = 0;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        swept = core_->sweep_expired_locked(now_s, deferred);
    }
    deferred.run();
    return swept;
}

DeleteResult JobStore::cancel(std::string_view id, JobSnapshot* out) {
    DeferredWork deferred;
    DeleteResult result = DeleteResult::not_found;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const std::int64_t now_s = core_->clock->unix_now();
        core_->sweep_expired_locked(now_s, deferred);
        const auto it = core_->jobs.find(std::string(id));
        if (it == core_->jobs.end()) {
            result = DeleteResult::not_found;
        } else if (is_terminal(it->second.status)) {
            result = DeleteResult::conflict;
        } else if (it->second.status == JobStatus::in_progress &&
                   !core_->config.allow_cancel_in_progress) {
            result = DeleteResult::conflict;
        } else {
            JobRecord& rec = it->second;
            const auto now_tp = core_->clock->steady_now();
            rec.status = JobStatus::cancelled;
            rec.error_code = "server_error";
            rec.error_message = "cancelled";
            rec.preview = {};
            rec.ended_tp = now_tp;
            rec.has_ended = true;
            if (core_->config.job_ttl_s > 0) rec.expires_at_s = now_s + core_->config.job_ttl_s;
            rec.claim_epoch = ++core_->next_claim_epoch;
            ++rec.version;
            core_->queue.erase(std::remove(core_->queue.begin(), core_->queue.end(), rec.id),
                               core_->queue.end());
            core_->detach_record_resources_locked(rec, deferred);
            const JobSnapshot snap = core_->make_snapshot_locked(rec, now_tp);
            if (out != nullptr) *out = snap;
            core_->collect_watches_locked(rec.id, &snap, deferred.watches);
            result = DeleteResult::ok;
        }
    }
    deferred.run();
    return result;
}

DeleteResult JobStore::erase(std::string_view id, JobSnapshot* out) {
    DeferredWork deferred;
    DeleteResult result = DeleteResult::not_found;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        const std::int64_t now_s = core_->clock->unix_now();
        core_->sweep_expired_locked(now_s, deferred);
        const auto it = core_->jobs.find(std::string(id));
        if (it == core_->jobs.end()) {
            result = DeleteResult::not_found;
        } else if (it->second.status == JobStatus::in_progress &&
                   !core_->config.allow_cancel_in_progress) {
            result = DeleteResult::conflict;
        } else {
            JobRecord& rec = it->second;
            const auto now_tp = core_->clock->steady_now();
            if (!is_terminal(rec.status)) {
                rec.status = JobStatus::cancelled;
                rec.error_code = "server_error";
                rec.error_message = "cancelled";
                rec.preview = {};
                rec.ended_tp = now_tp;
                rec.has_ended = true;
                rec.claim_epoch = ++core_->next_claim_epoch;
                ++rec.version;
            }
            const JobSnapshot final_snap = core_->make_snapshot_locked(rec, now_tp);
            if (out != nullptr) *out = final_snap;
            core_->collect_watches_locked(rec.id, &final_snap, deferred.watches);
            core_->release_artifact_locked(rec.artifact, deferred);
            core_->detach_record_resources_locked(rec, deferred);

            const std::string erased_id = rec.id;
            core_->jobs.erase(it);
            core_->queue.erase(std::remove(core_->queue.begin(), core_->queue.end(), erased_id),
                               core_->queue.end());
            core_->order.erase(std::remove(core_->order.begin(), core_->order.end(), erased_id),
                               core_->order.end());
            result = DeleteResult::ok;
        }
    }
    deferred.run();
    return result;
}

std::optional<JobSnapshot> JobStore::get(std::string_view id) {
    DeferredWork deferred;
    std::optional<JobSnapshot> snap;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        core_->sweep_expired_locked(core_->clock->unix_now(), deferred);
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end()) {
            snap = core_->make_snapshot_locked(it->second, core_->clock->steady_now());
        }
    }
    deferred.run();
    return snap;
}

ArtifactPin JobStore::pin_artifact(std::string_view id) {
    DeferredWork deferred;
    ArtifactPin pin;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        core_->sweep_expired_locked(core_->clock->unix_now(), deferred);
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end() && it->second.status == JobStatus::completed &&
            it->second.artifact && !it->second.artifact->pending_unlink) {
            ++it->second.artifact->pin_count;
            pin = ArtifactPin(core_, it->second.artifact);
        }
    }
    deferred.run();
    return pin;
}

void JobStore::store_image(std::string id, const fs::path& local_path, std::uint64_t bytes,
                           std::string content_type) {
    DeferredWork deferred;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        if (core_->stopped) {
            if (!local_path.empty()) deferred.unlinks.push_back(local_path);
        } else {
            if (const auto prev = core_->images.find(id); prev != core_->images.end()) {
                core_->release_artifact_locked(prev->second.artifact, deferred);
                core_->images.erase(prev);
                core_->image_order.erase(
                    std::remove(core_->image_order.begin(), core_->image_order.end(), id),
                    core_->image_order.end());
            }
            auto art = std::make_shared<ArtifactFile>();
            art->local_path = local_path;
            art->bytes = bytes;
            art->tracked_live = true;
            core_->live_bytes += bytes;
            const std::string stored_id = id;
            core_->images.emplace(stored_id,
                                  JobStoreCore::ImageRecord{std::move(art), std::move(content_type)});
            core_->image_order.push_back(stored_id);
            const std::size_t cap = std::max<std::size_t>(1, core_->config.max_image_artifacts);
            while (core_->image_order.size() > cap) {
                (void)core_->evict_one_image_locked(stored_id, deferred);
            }
            core_->enforce_work_cap_locked(stored_id, deferred);
        }
    }
    deferred.run();
}

ImagePin JobStore::pin_image(std::string_view id) {
    ImagePin out;
    std::lock_guard lk(core_->jobs_mu);
    const auto it = core_->images.find(std::string(id));
    if (it != core_->images.end() && it->second.artifact &&
        !it->second.artifact->pending_unlink) {
        ++it->second.artifact->pin_count;
        out.pin = ArtifactPin(core_, it->second.artifact);
        out.content_type = it->second.content_type;
    }
    return out;
}

JobListPage JobStore::list(std::size_t limit, std::string_view after_id, bool ascending) {
    DeferredWork deferred;
    JobListPage page;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        core_->sweep_expired_locked(core_->clock->unix_now(), deferred);
        const auto now_tp = core_->clock->steady_now();

        std::vector<const JobRecord*> ordered;
        ordered.reserve(core_->order.size());
        if (ascending) {
            for (const std::string& id : core_->order) {
                if (const auto it = core_->jobs.find(id); it != core_->jobs.end()) {
                    ordered.push_back(&it->second);
                }
            }
        } else {
            for (auto it = core_->order.rbegin(); it != core_->order.rend(); ++it) {
                if (const auto jt = core_->jobs.find(*it); jt != core_->jobs.end()) {
                    ordered.push_back(&jt->second);
                }
            }
        }

        std::size_t start = after_id.empty() ? 0 : ordered.size();
        if (!after_id.empty()) {
            for (std::size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i]->id == after_id) {
                    start = i + 1;
                    break;
                }
            }
        }

        const std::size_t avail = start < ordered.size() ? (ordered.size() - start) : 0;
        const std::size_t take = std::min(avail, std::max<std::size_t>(1, limit));
        const std::size_t end = start + take;
        if (limit > 0 && start < ordered.size()) {
            page.items.reserve(end - start);
            for (std::size_t i = start; i < end; ++i) {
                page.items.push_back(core_->make_snapshot_locked(*ordered[i], now_tp));
            }
            if (!page.items.empty()) {
                page.first_id = page.items.front().id;
                page.last_id = page.items.back().id;
            }
            page.has_more = end < ordered.size();
        }
    }
    deferred.run();
    return page;
}

SubscribeResult JobStore::subscribe(std::string_view id, std::uint64_t after_version,
                                    WatchFn on_update) {
    (void)after_version;
    DeferredWork deferred;
    SubscribeResult res;
    {
        std::lock_guard lk(core_->jobs_mu);
        deferred.io_pool = core_->io_pool;
        core_->sweep_expired_locked(core_->clock->unix_now(), deferred);
        const auto it = core_->jobs.find(std::string(id));
        if (it != core_->jobs.end()) {
            const JobRecord& rec = it->second;
            res.snapshot = core_->make_snapshot_locked(rec, core_->clock->steady_now());
            if (!is_terminal(rec.status) && !core_->stopped) {
                const std::uint64_t wid = ++core_->next_watch_id;
                WatchEntry entry;
                entry.id = wid;
                entry.job_id = rec.id;
                entry.on_update = std::move(on_update);
                core_->watches.emplace(wid, std::move(entry));
                res.watch_id = wid;
            }
        }
    }
    deferred.run();
    return res;
}

std::optional<JobSnapshot> JobStore::poll_watch(std::uint64_t watch_id) const {
    if (watch_id == 0) return std::nullopt;
    std::lock_guard lk(core_->jobs_mu);
    const auto wit = core_->watches.find(watch_id);
    if (wit == core_->watches.end()) return std::nullopt;
    if (wit->second.terminal_snapshot.has_value()) return wit->second.terminal_snapshot;
    const auto jit = core_->jobs.find(wit->second.job_id);
    if (jit == core_->jobs.end()) return std::nullopt;
    return core_->make_snapshot_locked(jit->second, core_->clock->steady_now());
}

void JobStore::unsubscribe(std::uint64_t watch_id) noexcept {
    if (watch_id == 0) return;
    std::lock_guard lk(core_->jobs_mu);
    core_->watches.erase(watch_id);
}

JobStats JobStore::stats() const noexcept {
    JobStats s;
    std::lock_guard lk(core_->jobs_mu);
    s.total = core_->jobs.size();
    for (const auto& [_, rec] : core_->jobs) {
        switch (rec.status) {
            case JobStatus::queued: ++s.queued; break;
            case JobStatus::in_progress: ++s.in_progress; break;
            case JobStatus::completed: ++s.completed; break;
            case JobStatus::failed: ++s.failed; break;
            case JobStatus::cancelled: ++s.cancelled; break;
        }
    }
    s.active_watches = core_->watches.size();
    s.live_bytes = core_->live_bytes;
    s.pinned_orphan_bytes = core_->pinned_orphan_bytes;
    return s;
}

void JobStore::stop() noexcept {
    DeferredWork deferred;
    {
        std::lock_guard lk(core_->jobs_mu);
        if (core_->stopped) return;
        core_->stopped = true;
        deferred.io_pool = core_->io_pool;
        for (const auto& [_, entry] : core_->watches) {
            if (entry.on_update) deferred.watches.push_back(entry.on_update);
        }
    }
    core_->claim_cv.notify_all();
    deferred.run();
}

bool JobStore::is_stopped() const noexcept {
    std::lock_guard lk(core_->jobs_mu);
    return core_->stopped;
}

}  // namespace tela::serve
