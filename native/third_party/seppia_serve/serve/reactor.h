#pragma once

#include "core/os_net.h"
#include "serve/task_pool.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {

struct AsyncServerOptions {
    int max_connections = 1024;
    std::size_t max_header_bytes = 65536;
    std::size_t max_body_bytes = std::size_t{32} << 20;
    int read_timeout_ms = 30000;
    int write_stall_timeout_ms = 30000;
    int keep_alive_timeout_ms = 15000;
    int heartbeat_interval_ms = 5000;
    std::size_t write_ring_bytes = 12288;
    int parse_threads = 0;
    int reactor_shards = 1;
    TaskPool::ErrorLogFn on_error = nullptr;
};

struct ServerStats {
    int active_connections = 0;
    int worker_thread_count = 0;
    std::size_t conn_bytes_allocated = 0;
};

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool keep_alive = true;
    bool has_content_length = false;
    bool has_transfer_encoding = false;

    std::string_view header(std::string_view name) const noexcept;
    bool has_header(std::string_view name) const noexcept;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool close_connection = false;

    void set_header(std::string name, std::string value);
};

struct SseStream {
    virtual ~SseStream() = default;
    virtual PumpStatus pump(std::string& out) = 0;
    virtual bool check_stall() { return false; }
    virtual void on_disconnect() {}
};

struct ResponseStream {
    virtual ~ResponseStream() = default;
    virtual PumpStatus pump(std::string& out, std::size_t max_bytes) = 0;
    virtual void on_close() noexcept {}
};

struct OnDisconnect {
    using NotifyFn = void (*)(const std::shared_ptr<void>&) noexcept;

    std::shared_ptr<std::atomic<uint8_t>> cancel_reason;
    std::shared_ptr<SseStream> stream;
    NotifyFn notify = nullptr;
    std::weak_ptr<void> notify_ctx;
    uint8_t disconnect_reason = 2;

    void invoke() noexcept {
        if (cancel_reason && disconnect_reason != 0) {
            uint8_t expected = 0;
            (void)cancel_reason->compare_exchange_strong(
                expected, disconnect_reason, std::memory_order_acq_rel,
                std::memory_order_acquire);
        }
        std::shared_ptr<SseStream> s = std::move(stream);
        NotifyFn fn = std::exchange(notify, nullptr);
        std::weak_ptr<void> ctx = std::move(notify_ctx);
        cancel_reason.reset();
        if (s) {
            try {
                s->on_disconnect();
            } catch (...) {
            }
        }
        if (fn != nullptr) {
            if (auto strong = ctx.lock()) fn(strong);
        }
    }
};

struct Conn {
    enum class Phase : uint8_t {
        reading_headers,
        reading_body,
        waiting_dispatch,
        writing_response,
        streaming_sse,
        lingering_close,
    };

    uint64_t id = 0;
    os::SocketHandle fd = os::k_invalid_socket;
    Phase phase = Phase::reading_headers;
    bool keep_alive = true;
    bool close_after_write = false;
    bool chunked_body = false;
    bool sse_finished = false;
    bool sse_end_framed = false;
    bool stream_has_content_length = false;
    bool want_write = false;
    bool peer_read_eof = false;
    bool in_reactor = false;
    std::size_t expected_body_bytes = 0;
    std::size_t route_max_body_bytes = 0;
    std::size_t chunk_wire_bytes = 0;
    std::size_t linger_drained_bytes = 0;
    uint64_t stream_content_length = 0;
    uint64_t stream_bytes_sent = 0;
    std::chrono::steady_clock::time_point phase_started_at{};
    std::chrono::steady_clock::time_point last_write_at{};
    std::string read_buf;
    std::string decoded_body;
    WriteBuf write_buf;
    HttpRequest pending_request;
    std::shared_ptr<SseStream> sse;
    std::shared_ptr<ResponseStream> response_stream;
    OnDisconnect disconnect;
    std::shared_ptr<std::atomic<bool>> closed_flag;
};

static_assert(sizeof(Conn) <= 4096);

struct HttpHeadParse {
    enum class Status : uint8_t {
        incomplete,
        ok,
        error,
    };

    Status status = Status::incomplete;
    int http_error = 400;
    std::string error_message;
    std::size_t body_offset = 0;
    bool chunked = false;
    uint64_t content_length = 0;
    HttpRequest request;
};

HttpHeadParse parse_http_request_head(std::string_view raw, std::size_t max_header_bytes,
                                      std::size_t max_body_bytes);

class AsyncResponseHandle {
  public:
    struct Inbox;

    AsyncResponseHandle() = default;
    AsyncResponseHandle(std::weak_ptr<Inbox> inbox, uint64_t conn_id,
                        std::shared_ptr<std::atomic<bool>> closed) noexcept;

    void send(HttpResponse response) const;
    void start_sse(std::shared_ptr<SseStream> stream,
                   std::vector<std::pair<std::string, std::string>> headers = {}) const;
    void wake_sse() const noexcept;
    void start_stream(int status, std::string content_type,
                      std::optional<std::uint64_t> content_length,
                      std::shared_ptr<ResponseStream> stream,
                      std::vector<std::pair<std::string, std::string>> headers = {}) const;
    void wake_stream() const noexcept;
    bool is_closed() const noexcept;
    void set_disconnect(OnDisconnect action) const;

  private:
    std::weak_ptr<Inbox> inbox_;
    uint64_t conn_id_ = 0;
    std::shared_ptr<std::atomic<bool>> closed_;
};

struct HttpRoutes {
    virtual ~HttpRoutes() = default;
    virtual bool is_fast(const HttpRequest& request) const noexcept = 0;
    virtual HttpResponse on_fast(const HttpRequest& request) = 0;
    virtual void on_async(HttpRequest request, AsyncResponseHandle handle) = 0;
    virtual std::size_t max_body_bytes(const HttpRequest& head) const noexcept {
        (void)head;
        return 0;
    }
    virtual std::string format_error_body(std::string_view path, int status,
                                          std::string_view message) const;
    virtual void on_reject(int status) noexcept { (void)status; }
};

class AsyncServer {
  public:
    AsyncServer(AsyncServerOptions options, HttpRoutes& routes);
    ~AsyncServer() noexcept;

    AsyncServer(const AsyncServer&) = delete;
    AsyncServer& operator=(const AsyncServer&) = delete;

    bool bind(std::string_view host, int port);
    int port() const noexcept;
    bool is_running() const noexcept;
    void start();
    void run();
    void stop_accept() noexcept;
    void stop_parse_pool() noexcept;
    void stop_reactors() noexcept;
    void stop() noexcept;

    void set_max_connections(int max_connections) noexcept;
    int max_connections() const noexcept;
    ServerStats stats() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::string random_request_id();

}  // namespace seppia::serve
