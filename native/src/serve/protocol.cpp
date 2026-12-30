#include "serve/protocol.h"

#include "serve/auth.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>

namespace tela::serve {
namespace {

std::string format_seconds_str(double sec) {
    if (!(sec > 0.0)) return "0";
    const double rounded = std::round(sec);
    return std::abs(sec - rounded) < 0.05 ? std::to_string(static_cast<long long>(rounded))
                                          : std::format("{:.2f}", sec);
}

bool has_header_ci(const std::vector<std::pair<std::string, std::string>>& headers,
                   std::string_view name) noexcept {
    for (const auto& [k, _] : headers) {
        if (ascii_ieq(k, name)) return true;
    }
    return false;
}

}  // namespace

nlohmann::json parse_json_object(std::string_view raw, std::size_t max_bytes, int max_depth) {
    nlohmann::json j = parse::json_checked(raw, max_bytes, max_depth);
    if (!j.is_object()) {
        throw parse::ValidationError("JSON body must be an object", "json");
    }
    return j;
}

bool parse_size_dims(std::string_view raw, int& width_out, int& height_out) noexcept {
    const std::string_view trimmed = parse::trim(raw);
    const std::size_t sep = trimmed.find_first_of("xX");
    if (sep == std::string_view::npos || sep == 0 || sep + 1 >= trimmed.size()) return false;
    try {
        const int w = parse::number<int>("width", trimmed, trimmed.substr(0, sep));
        const int h = parse::number<int>("height", trimmed, trimmed.substr(sep + 1));
        if (w <= 0 || h <= 0) return false;
        width_out = w;
        height_out = h;
        return true;
    } catch (...) {
        return false;
    }
}

nlohmann::json openai_error_json(int status, std::string_view message,
                                 std::optional<std::string_view> param,
                                 std::optional<std::string_view> code) {
    const char* type = status == 401   ? "authentication_error"
                       : status == 429 ? "rate_limit_error"
                       : status == 503 ? "service_unavailable_error"
                       : status >= 500 ? "server_error"
                                       : "invalid_request_error";
    const char* def_code = status == 401   ? "invalid_api_key"
                           : status == 404 ? "not_found"
                           : status == 405 ? "method_not_allowed"
                           : status == 409 ? "conflict"
                           : status == 413 ? "payload_too_large"
                           : status == 429 ? "rate_limit_exceeded"
                           : status == 503 ? "service_unavailable"
                           : status >= 500 ? "server_error"
                                           : "invalid_request";
    return {
        {"error",
         {{"message", std::string(message)},
          {"type", type},
          {"param", param ? nlohmann::json(std::string(*param)) : nlohmann::json(nullptr)},
          {"code", code ? nlohmann::json(std::string(*code)) : nlohmann::json(def_code)}}},
    };
}

HttpResponse json_response(int status, const nlohmann::json& body,
                           std::vector<std::pair<std::string, std::string>> headers) {
    HttpResponse res;
    res.status = status;
    res.content_type = "application/json";
    res.headers = std::move(headers);
    res.body = body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return res;
}

HttpResponse openai_error_response(int status, std::string_view message,
                                   std::optional<std::string_view> param,
                                   std::optional<std::string_view> code,
                                   std::vector<std::pair<std::string, std::string>> headers) {
    if (status == 401 && !has_header_ci(headers, "WWW-Authenticate")) {
        headers.emplace_back("WWW-Authenticate", std::string(auth::k_www_authenticate));
    }
    return json_response(status, openai_error_json(status, message, param, code),
                         std::move(headers));
}

std::string normalize_option_key(std::string_view key) {
    std::string out = parse::ascii_lower(key);
    std::replace(out.begin(), out.end(), '_', '-');
    return out;
}

bool try_parse_multipart_mask_mod(std::string_view norm, std::string_view value,
                                  MaskModifiers& mods) {
    constexpr int k_max_mask_px = 256;
    if (norm == "mask_invert") {
        try {
            mods.invert = parse::toggle("mask_invert", parse::ascii_lower(parse::trim(value)));
        } catch (const std::exception&) {
            throw cli::BadRequest("'mask_invert' must be boolean", "mask_invert");
        }
        return true;
    }
    if (norm == "mask_grow" || norm == "mask_feather") {
        int px = 0;
        if (!cli::read_integer(parse::trim(value), px) || px < 0 || px > k_max_mask_px) {
            throw cli::BadRequest("'" + std::string(norm) + "' must be an integer in 0.." +
                                      std::to_string(k_max_mask_px),
                                  std::string(norm));
        }
        if (norm == "mask_grow") {
            mods.grow = px;
        } else {
            mods.feather = px;
        }
        return true;
    }
    return false;
}

std::string build_mask_suffix(const MaskModifiers& mods, bool has_mask) {
    std::string suffix;
    if (mods.invert) suffix += ":invert";
    if (mods.grow > 0) suffix += ":grow=" + std::to_string(mods.grow);
    if (mods.feather > 0) suffix += ":feather=" + std::to_string(mods.feather);
    if (!suffix.empty() && !has_mask) {
        throw cli::BadRequest(
            "mask_invert/mask_grow/mask_feather require 'mask' or 'inpaint_mask'", "inpaint_mask");
    }
    return suffix;
}

void assign_mask_once(std::string& dst, std::string value, std::string_view param) {
    if (!dst.empty()) {
        throw cli::BadRequest("cannot pass both 'mask' and 'inpaint_mask'", std::string(param));
    }
    dst = std::move(value);
}

std::optional<std::string_view> find_multipart_value_ci(const MultipartForm& form,
                                                        std::string_view key_lower) noexcept {
    std::optional<std::string_view> found;
    for (const MultipartPart& part : form.parts()) {
        if (parse::ascii_lower(part.name) == key_lower) found = part.bytes();
    }
    return found;
}

std::string materialize_or_resolve_part(const cli::MediaResolver& resolver,
                                        const MultipartPart& part, std::string_view fallback_ext) {
    if (part.is_binary()) {
        return resolver.materialize_upload(part.name, part.bytes(), part.filename,
                                           part.content_type, fallback_ext);
    }
    return resolver.resolve_media(part.name, part.bytes(), fallback_ext);
}

nlohmann::json format_video_job_json(const JobSnapshot& snap) {
    nlohmann::json err_json = nullptr;
    if (snap.error_message.has_value() || snap.status == JobStatus::cancelled) {
        const std::string err_code =
            snap.error_code.has_value() ? *snap.error_code : std::string("server_error");
        const std::string err_msg =
            snap.error_message.has_value() ? *snap.error_message : std::string("cancelled");
        err_json = nlohmann::json{{"code", err_code}, {"message", err_msg}};
    }
    const double fps = snap.fps > 0.0 ? snap.fps : 24.0;
    const double sec_val =
        snap.seconds > 0.0 ? snap.seconds : (snap.frames > 0 ? double(snap.frames) / fps : 4.0);
    const std::string size_str = snap.size_label.empty() ? std::string("720x1280") : snap.size_label;
    nlohmann::json j = {
        {"id", snap.id},
        {"object", "video"},
        {"model", snap.model},
        {"prompt", snap.prompt},
        {"status", std::string(wire_status_of(snap.status))},
        {"progress", snap.progress},
        {"created_at", snap.created_at_s},
        {"completed_at",
         snap.completed_at_s ? nlohmann::json(*snap.completed_at_s) : nlohmann::json(nullptr)},
        {"expires_at",
         snap.expires_at_s ? nlohmann::json(*snap.expires_at_s) : nlohmann::json(nullptr)},
        {"remixed_from_video_id",
         snap.remixed_from_video_id ? nlohmann::json(*snap.remixed_from_video_id)
                                    : nlohmann::json(nullptr)},
        {"elapsed_s", snap.elapsed_s},
        {"size", size_str},
        {"frames", snap.frames},
        {"seconds", format_seconds_str(sec_val)},
        {"error", std::move(err_json)},
        {"preview_available", snap.preview.png != nullptr},
    };
    if (!snap.shots.empty()) j["shots_count"] = snap.shots.size();
    if (snap.preview.png) j["preview_seq"] = snap.preview.seq;
    if (snap.meta_json.is_object()) {
        for (const auto& [k, v] : snap.meta_json.items()) j[k] = v;
    }
    return j;
}

std::string format_video_sse_event(const JobSnapshot& snap) {
    const std::string_view ev = snap.status == JobStatus::completed
                                    ? std::string_view("completed")
                                    : (snap.status == JobStatus::failed ||
                                       snap.status == JobStatus::cancelled)
                                          ? std::string_view("failed")
                                          : std::string_view("progress");
    std::string out;
    out.reserve(256);
    out += "event: ";
    out += ev;
    out += "\ndata: ";
    out += format_video_job_json(snap).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    out += "\n\n";
    return out;
}

bool VideoSse::attach(JobStore& store, std::string_view job_id, AsyncResponseHandle handle,
                      std::vector<std::pair<std::string, std::string>> headers,
                      VideoSseFormatFn format_fn) {
    auto wake_handle = std::make_shared<AsyncResponseHandle>(handle);
    std::weak_ptr<AsyncResponseHandle> weak_handle = wake_handle;
    SubscribeResult sub = store.subscribe(job_id, 0, [weak_handle]() noexcept {
        if (auto h = weak_handle.lock()) h->wake_sse();
    });
    if (!sub.snapshot.has_value()) return false;

    auto stream = std::make_shared<VideoSse>(store, std::string(job_id), sub.watch_id,
                                             std::move(*sub.snapshot), std::move(wake_handle),
                                             std::move(format_fn));
    handle.start_sse(std::move(stream), std::move(headers));
    return true;
}

VideoSse::VideoSse(JobStore& store_in, std::string job_id_in, std::uint64_t watch_id_in,
                   JobSnapshot initial_snapshot_in,
                   std::shared_ptr<AsyncResponseHandle> wake_handle_in,
                   VideoSseFormatFn format_fn_in)
    : store_(store_in),
      job_id_(std::move(job_id_in)),
      watch_id_(watch_id_in),
      initial_snapshot_(std::move(initial_snapshot_in)),
      wake_handle_(std::move(wake_handle_in)),
      format_fn_(std::move(format_fn_in)) {}

VideoSse::~VideoSse() noexcept { detach_watch(); }

std::string VideoSse::format_event(const JobSnapshot& snap) const {
    return format_fn_ ? format_fn_(snap) : format_video_sse_event(snap);
}

void VideoSse::detach_watch() noexcept {
    const std::uint64_t wid = watch_id_.exchange(0, std::memory_order_acq_rel);
    if (wid != 0) store_.unsubscribe(wid);
    wake_handle_.reset();
}

PumpStatus VideoSse::pump(std::string& out) {
    if (store_.is_stopped()) {
        detach_watch();
        return PumpStatus::eof_clean;
    }
    if (!emitted_initial_) {
        emitted_initial_ = true;
        last_version_ = initial_snapshot_.version;
        out += format_event(initial_snapshot_);
        if (is_terminal(initial_snapshot_.status)) {
            detach_watch();
            return PumpStatus::eof_clean;
        }
        return PumpStatus::more;
    }
    const std::uint64_t wid = watch_id_.load(std::memory_order_acquire);
    const std::optional<JobSnapshot> cur = wid != 0 ? store_.poll_watch(wid) : store_.get(job_id_);
    if (!cur.has_value()) {
        detach_watch();
        return PumpStatus::eof_clean;
    }
    if (cur->version != last_version_ || is_terminal(cur->status)) {
        last_version_ = cur->version;
        out += format_event(*cur);
        if (is_terminal(cur->status)) {
            detach_watch();
            return PumpStatus::eof_clean;
        }
        return PumpStatus::more;
    }
    return PumpStatus::wait;
}

void VideoSse::on_disconnect() { detach_watch(); }

FileReadState::FileReadState(TaskPool& io_pool_in, os::FileReader file_in,
                             AsyncResponseHandle handle_in, ArtifactPin pin_in, FileReadOps ops_in)
    : release(std::move(ops_in.on_release)),
      pin(std::move(pin_in)),
      file(std::move(file_in)),
      io_pool(&io_pool_in),
      read_some(std::move(ops_in.read_some)),
      on_file_closed(std::move(ops_in.on_file_closed)),
      handle(std::move(handle_in)) {}

FileReadState::~FileReadState() noexcept {
    // Win32 HANDLE/POSIX fd closes before ArtifactPin and FileReleaseGuard unlink.
    file.close();
    if (on_file_closed) {
        try {
            on_file_closed();
        } catch (...) {
        }
    }
}

FileBodyStream::FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in,
                               AsyncResponseHandle handle_in, FileReadOps ops_in)
    : FileBodyStream(io_pool_in, std::move(file_in), std::move(handle_in), ArtifactPin{},
                     std::move(ops_in)) {}

FileBodyStream::FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in,
                               AsyncResponseHandle handle_in, ArtifactPin pin_in,
                               FileReadOps ops_in)
    : state_(std::make_shared<FileReadState>(io_pool_in, std::move(file_in), std::move(handle_in),
                                             std::move(pin_in), std::move(ops_in))) {}

FileBodyStream::~FileBodyStream() noexcept { on_close(); }

void FileBodyStream::kick_read_locked(const std::shared_ptr<FileReadState>& state) noexcept {
    if (!state || state->cancelled || state->eof || state->io_error || state->read_in_flight ||
        state->ready_count >= 2 || state->io_pool == nullptr) {
        return;
    }
    const int fill_slot = (state->active_slot + state->ready_count) & 1;
    state->read_in_flight = true;
    bool submitted = false;
    try {
        submitted = state->io_pool->submit([state, fill_slot]() mutable {
            std::string& slot = state->bufs[static_cast<std::size_t>(fill_slot)];
            slot.resize(k_stream_chunk_bytes);
            std::size_t got = 0;
            bool failed = false;
            try {
                const std::span<std::byte> dst(reinterpret_cast<std::byte*>(slot.data()),
                                               slot.size());
                got = state->read_some ? state->read_some(state->file, dst)
                                       : state->file.read_some(dst);
            } catch (...) {
                failed = true;
            }
            bool should_wake = false;
            {
                std::lock_guard lk(state->mu);
                state->read_in_flight = false;
                if (failed) {
                    slot.clear();
                    state->io_error = true;
                } else if (got == 0) {
                    slot.clear();
                    state->eof = true;
                } else {
                    slot.resize(got);
                    state->offsets[static_cast<std::size_t>(fill_slot)] = 0;
                    state->ready_count += 1;
                    if (!state->cancelled && state->ready_count < 2) {
                        kick_read_locked(state);
                    }
                }
                should_wake = !state->cancelled;
            }
            if (should_wake) state->handle.wake_stream();
        });
    } catch (...) {
        submitted = false;
    }
    if (!submitted) {
        state->read_in_flight = false;
        state->io_error = true;
    }
}

PumpStatus FileBodyStream::pump(std::string& out, std::size_t max_bytes) {
    if (!state_) return PumpStatus::abort_close;
    std::lock_guard lk(state_->mu);
    if (state_->cancelled || state_->io_error) return PumpStatus::abort_close;
    if (state_->ready_count > 0) {
        const auto slot_idx = static_cast<std::size_t>(state_->active_slot);
        std::string& slot = state_->bufs[slot_idx];
        std::size_t& off = state_->offsets[slot_idx];
        const std::size_t avail = slot.size() - off;
        const std::size_t take = std::min(avail, max_bytes);
        if (take > 0) {
            out.append(slot.data() + off, take);
            off += take;
        }
        if (off >= slot.size()) {
            slot.clear();
            off = 0;
            state_->active_slot ^= 1;
            state_->ready_count -= 1;
            kick_read_locked(state_);
        }
        if (state_->ready_count > 0) return PumpStatus::more;
        if (state_->io_error) return PumpStatus::abort_close;
        if (state_->eof && !state_->read_in_flight) return PumpStatus::eof_clean;
        return PumpStatus::wait;
    }
    if (state_->eof && !state_->read_in_flight) return PumpStatus::eof_clean;
    kick_read_locked(state_);
    return state_->io_error ? PumpStatus::abort_close : PumpStatus::wait;
}

void FileBodyStream::on_close() noexcept {
    std::shared_ptr<FileReadState> local = std::move(state_);
    if (!local) return;
    {
        std::lock_guard lk(local->mu);
        local->cancelled = true;
    }
}

}  // namespace tela::serve
