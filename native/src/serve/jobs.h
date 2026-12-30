#pragma once

#include "serve/transport.h"
#include "spec/render_spec.h"
#include "spec/shots.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::serve {

inline constexpr std::uint32_t k_job_schema_version = 1;

enum class JobStatus : std::uint8_t {
    queued = 0,
    in_progress = 1,
    completed = 2,
    failed = 3,
    cancelled = 4,
};

constexpr std::string_view name_of(JobStatus status) noexcept {
    switch (status) {
        case JobStatus::queued: return "queued";
        case JobStatus::in_progress: return "in_progress";
        case JobStatus::completed: return "completed";
        case JobStatus::failed: return "failed";
        case JobStatus::cancelled: return "cancelled";
    }
    return "unknown";
}

constexpr std::string_view wire_status_of(JobStatus status) noexcept {
    return status == JobStatus::cancelled ? std::string_view("failed") : name_of(status);
}

constexpr bool is_terminal(JobStatus status) noexcept {
    return status == JobStatus::completed || status == JobStatus::failed ||
           status == JobStatus::cancelled;
}

enum class DeleteResult : std::uint8_t {
    ok = 0,
    not_found = 1,
    conflict = 2,
};

constexpr std::string_view name_of(DeleteResult result) noexcept {
    switch (result) {
        case DeleteResult::ok: return "ok";
        case DeleteResult::not_found: return "not_found";
        case DeleteResult::conflict: return "conflict";
    }
    return "unknown";
}

struct PreviewFrame {
    std::shared_ptr<const std::string> png;
    int step = 0;
    int steps = 0;
    int width = 0;
    int height = 0;
    std::uint64_t seq = 0;
};

struct TempFiles {
    std::vector<std::filesystem::path> paths;

    TempFiles() = default;
    ~TempFiles() noexcept { clear(); }
    TempFiles(const TempFiles&) = delete;
    TempFiles& operator=(const TempFiles&) = delete;
    TempFiles(TempFiles&& other) noexcept : paths(std::move(other.paths)) { other.paths.clear(); }
    TempFiles& operator=(TempFiles&& other) noexcept {
        if (this != &other) {
            clear();
            paths = std::move(other.paths);
            other.paths.clear();
        }
        return *this;
    }

    void push(std::filesystem::path path) { paths.push_back(std::move(path)); }
    void release_without_delete() noexcept { paths.clear(); }
    void clear() noexcept;
};

struct ArtifactFile {
    std::filesystem::path local_path;
    std::uint64_t bytes = 0;
    std::size_t pin_count = 0;
    bool pending_unlink = false;
    bool unlinked = false;
    bool tracked_live = false;
};

struct JobStoreCore;

class ArtifactPin {
  public:
    ArtifactPin() noexcept = default;
    ArtifactPin(std::shared_ptr<JobStoreCore> core_in, std::shared_ptr<ArtifactFile> file_in) noexcept;
    ~ArtifactPin() noexcept { release(); }

    ArtifactPin(const ArtifactPin&) = delete;
    ArtifactPin& operator=(const ArtifactPin&) = delete;
    ArtifactPin(ArtifactPin&& other) noexcept;
    ArtifactPin& operator=(ArtifactPin&& other) noexcept;

    explicit operator bool() const noexcept { return file_ != nullptr; }
    void release() noexcept;
    ArtifactPin clone() const noexcept;

    const std::filesystem::path& local_path() const noexcept;
    std::uint64_t bytes() const noexcept { return file_ ? file_->bytes : 0; }

  private:
    std::shared_ptr<JobStoreCore> core_;
    std::shared_ptr<ArtifactFile> file_;
};

struct JobStoreConfig {
    std::size_t max_jobs = 64;
    std::size_t max_image_artifacts = 64;
    std::size_t max_work_mb = 0;
    std::int64_t job_ttl_s = 3600;
    bool allow_cancel_in_progress = true;
};

struct ImagePin {
    ArtifactPin pin;
    std::string content_type;

    explicit operator bool() const noexcept { return static_cast<bool>(pin); }
};

struct JobSpec {
    std::string id;
    std::string model;
    std::string prompt;
    std::string size_label;
    double fps = 24.0;
    int frames = 0;
    double seconds = 0.0;
    std::optional<std::string> remixed_from_video_id;
    std::filesystem::path output_path;
    nlohmann::json payload_json = nlohmann::json::object();
    cli::RenderSpec render_spec;
    std::vector<cli::ShotEntry> shots;
    const engine::Family* family = nullptr;
    bool has_render_spec = false;
    TempFiles temp_files;
    std::vector<ArtifactPin> ref_pins;
};

struct JobSnapshot {
    std::uint32_t schema_version = k_job_schema_version;
    std::string id;
    std::string model;
    std::string prompt;
    std::string size_label;
    double fps = 24.0;
    int frames = 0;
    double seconds = 0.0;
    JobStatus status = JobStatus::queued;
    int progress = 0;
    std::uint64_t version = 0;
    std::uint64_t claim_epoch = 0;
    std::int64_t lease_until_s = 0;
    std::int64_t created_at_s = 0;
    std::optional<std::int64_t> completed_at_s;
    std::optional<std::int64_t> expires_at_s;
    std::optional<std::string> remixed_from_video_id;
    std::optional<std::string> error_code;
    std::optional<std::string> error_message;
    double elapsed_s = 0.0;
    std::filesystem::path output_path;
    std::uint64_t artifact_bytes = 0;
    bool has_artifact = false;
    PreviewFrame preview;
    nlohmann::json meta_json;
    nlohmann::json payload_json;
    cli::RenderSpec render_spec;
    std::vector<cli::ShotEntry> shots;
    const engine::Family* family = nullptr;
    bool has_render_spec = false;
};

struct ClaimedJob {
    std::string id;
    std::uint64_t claim_epoch = 0;
    std::int64_t lease_until_s = 0;
    std::string worker_id;
    JobSnapshot snapshot;
};

struct JobListPage {
    std::vector<JobSnapshot> items;
    std::optional<std::string> first_id;
    std::optional<std::string> last_id;
    bool has_more = false;
};

struct JobStats {
    std::size_t total = 0;
    std::size_t queued = 0;
    std::size_t in_progress = 0;
    std::size_t completed = 0;
    std::size_t failed = 0;
    std::size_t cancelled = 0;
    std::size_t active_watches = 0;
    std::uint64_t live_bytes = 0;
    std::uint64_t pinned_orphan_bytes = 0;

    std::uint64_t total_work_bytes() const noexcept { return live_bytes + pinned_orphan_bytes; }
};

using WatchFn = std::function<void()>;

struct SubscribeResult {
    std::optional<JobSnapshot> snapshot;
    std::uint64_t watch_id = 0;
};

class JobStore {
  public:
    explicit JobStore(Clock& clock_in, JobStoreConfig config_in = {},
                      TaskPool* io_pool_in = nullptr);
    ~JobStore() noexcept;

    JobStore(const JobStore&) = delete;
    JobStore& operator=(const JobStore&) = delete;

    std::optional<JobSnapshot> enqueue(JobSpec spec);
    std::optional<ClaimedJob> try_claim(std::string_view worker_id, std::int64_t lease_ttl_s,
                                        std::chrono::milliseconds wait_timeout_ms =
                                            std::chrono::milliseconds{0});
    bool renew_claim(std::string_view id, std::uint64_t claim_epoch, std::int64_t lease_ttl_s);
    bool record_progress(std::string_view id, std::uint64_t claim_epoch, int progress_pct);
    bool record_preview(std::string_view id, std::uint64_t claim_epoch, PreviewFrame preview);
    bool complete(std::string_view id, std::uint64_t claim_epoch,
                  const std::filesystem::path& artifact_path, std::uint64_t artifact_bytes,
                  nlohmann::json meta_json = nlohmann::json::object());
    bool fail(std::string_view id, std::uint64_t claim_epoch, std::string_view code,
              std::string_view message);
    bool nack(std::string_view id, std::uint64_t claim_epoch, bool requeue);
    std::size_t reclaim_expired(std::int64_t now_s);
    std::size_t sweep_expired(std::int64_t now_s);

    DeleteResult cancel(std::string_view id, JobSnapshot* out = nullptr);
    DeleteResult erase(std::string_view id, JobSnapshot* out = nullptr);

    std::optional<JobSnapshot> get(std::string_view id);
    ArtifactPin pin_artifact(std::string_view id);
    void store_image(std::string id, const std::filesystem::path& local_path,
                     std::uint64_t bytes, std::string content_type);
    ImagePin pin_image(std::string_view id);
    JobListPage list(std::size_t limit, std::string_view after_id = {}, bool ascending = false);

    SubscribeResult subscribe(std::string_view id, std::uint64_t after_version, WatchFn on_update);
    std::optional<JobSnapshot> poll_watch(std::uint64_t watch_id) const;
    void unsubscribe(std::uint64_t watch_id) noexcept;

    JobStats stats() const noexcept;
    void stop() noexcept;
    bool is_stopped() const noexcept;

  private:
    std::shared_ptr<JobStoreCore> core_;
};

}  // namespace tela::serve
