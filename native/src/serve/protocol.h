#pragma once

#include "core/json.h"
#include "core/os.h"
#include "serve/jobs.h"
#include "serve/multipart.h"
#include "serve/transport.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {

inline constexpr std::size_t k_stream_chunk_bytes = std::size_t{64} << 10;

nlohmann::json parse_json_object(std::string_view raw,
                                 std::size_t max_bytes = parse::k_default_max_json_bytes,
                                 int max_depth = parse::k_default_max_json_depth);

bool parse_size_dims(std::string_view raw, int& width_out, int& height_out) noexcept;

nlohmann::json openai_error_json(int status, std::string_view message,
                                 std::optional<std::string_view> param = std::nullopt,
                                 std::optional<std::string_view> code = std::nullopt);

HttpResponse json_response(int status, const nlohmann::json& body,
                           std::vector<std::pair<std::string, std::string>> headers = {});

HttpResponse openai_error_response(int status, std::string_view message,
                                   std::optional<std::string_view> param = std::nullopt,
                                   std::optional<std::string_view> code = std::nullopt,
                                   std::vector<std::pair<std::string, std::string>> headers = {});

struct MaskModifiers {
    bool invert = false;
    int grow = 0;
    int feather = 0;
};

std::string normalize_option_key(std::string_view key);
bool try_parse_multipart_mask_mod(std::string_view norm, std::string_view value,
                                  MaskModifiers& mods);
std::string build_mask_suffix(const MaskModifiers& mods, bool has_mask);
void assign_mask_once(std::string& dst, std::string value, std::string_view param);
std::optional<std::string_view> find_multipart_value_ci(const MultipartForm& form,
                                                        std::string_view key_lower) noexcept;
std::string materialize_or_resolve_part(const cli::MediaResolver& resolver,
                                        const MultipartPart& part, std::string_view fallback_ext);

nlohmann::json format_video_job_json(const JobSnapshot& snap);
std::string format_video_sse_event(const JobSnapshot& snap);

using VideoSseFormatFn = std::function<std::string(const JobSnapshot&)>;

class VideoSse final : public SseStream {
  public:
    static bool attach(JobStore& store, std::string_view job_id, AsyncResponseHandle handle,
                       std::vector<std::pair<std::string, std::string>> headers = {},
                       VideoSseFormatFn format_fn = {});

    VideoSse(JobStore& store_in, std::string job_id_in, std::uint64_t watch_id_in,
             JobSnapshot initial_snapshot_in, std::shared_ptr<AsyncResponseHandle> wake_handle_in,
             VideoSseFormatFn format_fn_in);
    ~VideoSse() noexcept override;

    PumpStatus pump(std::string& out) override;
    void on_disconnect() override;

  private:
    std::string format_event(const JobSnapshot& snap) const;
    void detach_watch() noexcept;

    JobStore& store_;
    std::string job_id_;
    std::atomic<std::uint64_t> watch_id_{0};
    JobSnapshot initial_snapshot_;
    bool emitted_initial_ = false;
    std::uint64_t last_version_ = 0;
    std::shared_ptr<AsyncResponseHandle> wake_handle_;
    VideoSseFormatFn format_fn_;
};

struct FileReadOps {
    std::function<std::size_t(os::FileReader&, std::span<std::byte>)> read_some;
    std::function<void()> on_file_closed;
    std::function<void()> on_release;
};

class FileReleaseGuard {
  public:
    FileReleaseGuard() noexcept = default;
    explicit FileReleaseGuard(std::function<void()> fn_in) noexcept : fn_(std::move(fn_in)) {}
    ~FileReleaseGuard() noexcept { run(); }

    FileReleaseGuard(const FileReleaseGuard&) = delete;
    FileReleaseGuard& operator=(const FileReleaseGuard&) = delete;
    FileReleaseGuard(FileReleaseGuard&& other) noexcept : fn_(std::move(other.fn_)) {
        other.fn_ = nullptr;
    }
    FileReleaseGuard& operator=(FileReleaseGuard&& other) noexcept {
        if (this != &other) {
            run();
            fn_ = std::move(other.fn_);
            other.fn_ = nullptr;
        }
        return *this;
    }

  private:
    void run() noexcept {
        if (fn_) {
            try {
                fn_();
            } catch (...) {
            }
            fn_ = nullptr;
        }
    }

    std::function<void()> fn_;
};

struct FileReadState {
    FileReleaseGuard release;
    ArtifactPin pin;
    os::FileReader file;
    TaskPool* io_pool = nullptr;
    std::function<std::size_t(os::FileReader&, std::span<std::byte>)> read_some;
    std::function<void()> on_file_closed;
    std::mutex mu;
    std::array<std::string, 2> bufs;
    std::array<std::size_t, 2> offsets{0, 0};
    int active_slot = 0;
    int ready_count = 0;
    bool cancelled = false;
    bool eof = false;
    bool io_error = false;
    bool read_in_flight = false;
    AsyncResponseHandle handle;

    FileReadState(TaskPool& io_pool_in, os::FileReader file_in, AsyncResponseHandle handle_in,
                  ArtifactPin pin_in, FileReadOps ops_in = {});
    ~FileReadState() noexcept;

    FileReadState(const FileReadState&) = delete;
    FileReadState& operator=(const FileReadState&) = delete;
};

class FileBodyStream final : public ResponseStream {
  public:
    FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in, AsyncResponseHandle handle_in,
                   FileReadOps ops_in = {});
    FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in, AsyncResponseHandle handle_in,
                   ArtifactPin pin_in, FileReadOps ops_in = {});
    ~FileBodyStream() noexcept override;

    PumpStatus pump(std::string& out, std::size_t max_bytes) override;
    void on_close() noexcept override;

  private:
    static void kick_read_locked(const std::shared_ptr<FileReadState>& state) noexcept;

    std::shared_ptr<FileReadState> state_;
};

}  // namespace tela::serve
