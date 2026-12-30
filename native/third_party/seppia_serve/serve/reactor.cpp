#include "serve/reactor.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace seppia::serve {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";
constexpr std::string_view k_eof_probe_comment = ":\n\n";

const char* http_reason_phrase(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default: return "OK";
    }
}

bool valid_header_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        if (c <= 0x20 || c >= 0x7F || c == ':') return false;
    }
    return true;
}

bool has_ctl_in_header_value(std::string_view val) noexcept {
    for (unsigned char c : val) {
        if (c == '\r' || c == '\n' || c == '\0') return true;
    }
    return false;
}

unsigned char ascii_lower_byte(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

bool ascii_eq_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower_byte(static_cast<unsigned char>(a[i])) !=
            ascii_lower_byte(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string_view trim_ows(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
                          s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
                          s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        if (ascii_eq_ci(haystack.substr(i, needle.size()), needle)) return true;
    }
    return false;
}

void trim_process_heap() noexcept {
#if defined(__linux__) && defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

std::string json_quote_string(std::string_view s) {
    std::string out("\"");
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(c));
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string format_http_response(const HttpResponse& response, bool keep_alive) {
    const bool close_conn = response.close_connection || !keep_alive;
    std::string out;
    out.reserve(256 + response.body.size());
    out += "HTTP/1.1 ";
    out += std::to_string(response.status);
    out += ' ';
    out += http_reason_phrase(response.status);
    out += "\r\n";

    bool has_ct = false;
    bool has_cl = false;
    bool has_conn = false;
    for (const auto& [k, v] : response.headers) {
        if (ascii_eq_ci(k, "Content-Type")) has_ct = true;
        if (ascii_eq_ci(k, "Content-Length")) has_cl = true;
        if (ascii_eq_ci(k, "Connection")) has_conn = true;
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    if (!has_ct && response.status != 204 && !response.content_type.empty()) {
        out += "Content-Type: ";
        out += response.content_type;
        out += "\r\n";
    }
    if (!has_cl && response.status != 204) {
        out += "Content-Length: ";
        out += std::to_string(response.body.size());
        out += "\r\n";
    }
    if (!has_conn) {
        out += close_conn ? "Connection: close\r\n" : "Connection: keep-alive\r\n";
    }
    out += "\r\n";
    if (response.status != 204) out += response.body;
    return out;
}

std::string format_sse_head(const std::vector<std::pair<std::string, std::string>>& headers,
                            bool keep_alive) {
    std::string out;
    out.reserve(320);
    out += "HTTP/1.1 200 OK\r\n";
    out += "Content-Type: text/event-stream\r\n";
    out += "Cache-Control: no-cache\r\n";
    out += "Transfer-Encoding: chunked\r\n";
    out += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    for (const auto& [k, v] : headers) {
        if (ascii_eq_ci(k, "Content-Type") ||
            ascii_eq_ci(k, "Transfer-Encoding") ||
            ascii_eq_ci(k, "Content-Length") ||
            ascii_eq_ci(k, "Cache-Control") ||
            ascii_eq_ci(k, "Connection")) {
            continue;
        }
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    out += "\r\n";
    return out;
}

std::string format_stream_head(int status, std::string_view content_type,
                               std::optional<uint64_t> content_length,
                               const std::vector<std::pair<std::string, std::string>>& headers,
                               bool keep_alive) {
    std::string out;
    out.reserve(320);
    out += "HTTP/1.1 ";
    out += std::to_string(status);
    out += ' ';
    out += http_reason_phrase(status);
    out += "\r\n";
    if (!content_type.empty()) {
        out += "Content-Type: ";
        out += content_type;
        out += "\r\n";
    }
    if (content_length.has_value()) {
        out += "Content-Length: ";
        out += std::to_string(*content_length);
        out += "\r\n";
    } else {
        out += "Transfer-Encoding: chunked\r\n";
    }
    out += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    for (const auto& [k, v] : headers) {
        if ((!content_type.empty() && ascii_eq_ci(k, "Content-Type")) ||
            ascii_eq_ci(k, "Transfer-Encoding") ||
            ascii_eq_ci(k, "Content-Length") ||
            ascii_eq_ci(k, "Connection")) {
            continue;
        }
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    out += "\r\n";
    return out;
}

enum class ChunkDecodeStatus : uint8_t {
    need_more,
    done,
    bad_request,
    too_large,
};

constexpr std::size_t k_chunk_wire_overhead = 4096;

ChunkDecodeStatus decode_chunked_incremental(Conn& c, std::size_t max_body_bytes) {
    const std::size_t max_wire_bytes =
        max_body_bytes > (std::numeric_limits<std::size_t>::max() - k_chunk_wire_overhead)
            ? std::numeric_limits<std::size_t>::max()
            : (max_body_bytes + k_chunk_wire_overhead);
    for (;;) {
        const std::string& buf = c.read_buf;
        const std::size_t line_end = buf.find("\r\n");
        if (line_end == std::string::npos) {
            if (buf.size() > 1024) return ChunkDecodeStatus::bad_request;
            if (buf.size() > max_wire_bytes - c.chunk_wire_bytes) return ChunkDecodeStatus::too_large;
            return ChunkDecodeStatus::need_more;
        }
        std::string_view size_line(buf.data(), line_end);
        if (const std::size_t semi = size_line.find(';'); semi != std::string_view::npos) {
            size_line = size_line.substr(0, semi);
        }
        size_line = trim_ows(size_line);
        if (size_line.empty()) return ChunkDecodeStatus::bad_request;
        uint64_t chunk_len = 0;
        const auto [ptr, ec] =
            std::from_chars(size_line.data(), size_line.data() + size_line.size(), chunk_len, 16);
        if (ec != std::errc{} || ptr != size_line.data() + size_line.size()) {
            return ChunkDecodeStatus::bad_request;
        }
        const std::size_t data_start = line_end + 2;
        if (chunk_len == 0) {
            if (buf.size() < data_start + 2) return ChunkDecodeStatus::need_more;
            std::size_t fin_end = (buf[data_start] == '\r' && buf[data_start + 1] == '\n') ? (data_start + 2) : 0;
            if (fin_end == 0) {
                const std::size_t trailer_end = buf.find("\r\n\r\n", data_start);
                if (trailer_end == std::string::npos) {
                    return buf.size() - data_start > 8192 ? ChunkDecodeStatus::bad_request
                                                          : ChunkDecodeStatus::need_more;
                }
                fin_end = trailer_end + 4;
            }
            if (fin_end > max_wire_bytes - c.chunk_wire_bytes) return ChunkDecodeStatus::too_large;
            c.chunk_wire_bytes += fin_end;
            c.read_buf.erase(0, fin_end);
            return ChunkDecodeStatus::done;
        }
        if (chunk_len > max_body_bytes || c.decoded_body.size() > max_body_bytes - chunk_len) {
            return ChunkDecodeStatus::too_large;
        }
        const std::size_t need_end = data_start + static_cast<std::size_t>(chunk_len) + 2;
        if (need_end > max_wire_bytes - c.chunk_wire_bytes) return ChunkDecodeStatus::too_large;
        if (buf.size() < need_end) return ChunkDecodeStatus::need_more;
        if (buf[data_start + static_cast<std::size_t>(chunk_len)] != '\r' ||
            buf[data_start + static_cast<std::size_t>(chunk_len) + 1] != '\n') {
            return ChunkDecodeStatus::bad_request;
        }
        c.decoded_body.append(buf.data() + data_start, static_cast<std::size_t>(chunk_len));
        c.chunk_wire_bytes += need_end;
        c.read_buf.erase(0, need_end);
    }
}

std::size_t conn_memory_bytes(const Conn& c) noexcept {
    return sizeof(Conn) + c.read_buf.capacity() + c.decoded_body.capacity() +
           c.write_buf.capacity();
}

}  // namespace

std::string_view HttpRequest::header(std::string_view name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (ascii_eq_ci(k, name)) return v;
    }
    return {};
}

bool HttpRequest::has_header(std::string_view name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (ascii_eq_ci(k, name)) return true;
    }
    return false;
}

void HttpResponse::set_header(std::string name, std::string value) {
    for (auto& [k, v] : headers) {
        if (ascii_eq_ci(k, name)) {
            v = std::move(value);
            return;
        }
    }
    headers.emplace_back(std::move(name), std::move(value));
}

std::string HttpRoutes::format_error_body(std::string_view, int status,
                                          std::string_view message) const {
    const char* kind = status == 503   ? "server_busy"
                       : status >= 500 ? "server_error"
                                       : "invalid_request_error";
    return "{\"error\":{\"message\":" + json_quote_string(message) + ",\"type\":\"" +
           std::string(kind) + "\",\"param\":null,\"code\":" + std::to_string(status) + "}}";
}

HttpHeadParse parse_http_request_head(std::string_view raw, std::size_t max_header_bytes,
                                      std::size_t max_body_bytes) {
    HttpHeadParse parsed{};
    auto fail_head = [&](int code, std::string message) -> HttpHeadParse {
        parsed.status = HttpHeadParse::Status::error;
        parsed.http_error = code;
        parsed.error_message = std::move(message);
        return parsed;
    };
    const std::size_t head_end = raw.find("\r\n\r\n");
    if (head_end == std::string_view::npos) {
        if (raw.size() > max_header_bytes) {
            return fail_head(431, "request headers exceed maximum size");
        }
        return parsed;
    }
    if (head_end + 4 > max_header_bytes) {
        return fail_head(431, "request headers exceed maximum size");
    }
    parsed.body_offset = head_end + 4;

    const std::string_view head = raw.substr(0, head_end);
    const std::size_t first_crlf = head.find("\r\n");
    const std::string_view request_line =
        first_crlf == std::string_view::npos ? head : head.substr(0, first_crlf);
    const std::size_t sp1 = request_line.find(' ');
    const std::size_t sp2 = sp1 == std::string_view::npos ? sp1 : request_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 ||
        sp2 == sp1 + 1) {
        return fail_head(400, "malformed HTTP request line");
    }
    parsed.request.method = std::string(request_line.substr(0, sp1));
    parsed.request.target = std::string(request_line.substr(sp1 + 1, sp2 - sp1 - 1));
    parsed.request.version = std::string(request_line.substr(sp2 + 1));
    if (parsed.request.version != "HTTP/1.1" && parsed.request.version != "HTTP/1.0") {
        return fail_head(400, "unsupported HTTP version");
    }
    if (parsed.request.target.empty() || parsed.request.target[0] != '/') {
        return fail_head(400, "invalid request target");
    }
    const std::size_t qpos = parsed.request.target.find('?');
    parsed.request.path = qpos == std::string::npos ? parsed.request.target
                                                    : parsed.request.target.substr(0, qpos);
    if (qpos != std::string::npos) parsed.request.query = parsed.request.target.substr(qpos + 1);
    while (parsed.request.path.size() > 1 && parsed.request.path.back() == '/') {
        parsed.request.path.pop_back();
    }

    parsed.request.keep_alive = (parsed.request.version == "HTTP/1.1");
    std::optional<uint64_t> parsed_cl;
    bool has_te = false;
    bool has_host = false;

    if (first_crlf != std::string_view::npos) {
        std::size_t pos = first_crlf + 2;
        while (pos < head.size()) {
            const std::size_t next = head.find("\r\n", pos);
            const std::string_view line =
                next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos) {
                return fail_head(400, "malformed HTTP header line");
            }
            const std::string_view key = line.substr(0, colon);
            const std::string_view val = trim_ows(line.substr(colon + 1));
            if (!valid_header_name(key) || has_ctl_in_header_value(val)) {
                return fail_head(400, "invalid HTTP header");
            }
            if (ascii_eq_ci(key, "Host")) {
                if (has_host) return fail_head(400, "duplicate Host header");
                has_host = true;
            } else if (ascii_eq_ci(key, "Content-Length")) {
                if (val.empty() || val[0] < '0' || val[0] > '9') {
                    return fail_head(400, "invalid Content-Length header");
                }
                uint64_t cl = 0;
                const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), cl, 10);
                if (ec == std::errc::result_out_of_range) {
                    return fail_head(413, "Content-Length exceeds maximum payload size");
                }
                if (ec != std::errc{} || ptr != val.data() + val.size()) {
                    return fail_head(400, "invalid Content-Length header");
                }
                if (parsed_cl.has_value() && *parsed_cl != cl) {
                    return fail_head(400, "conflicting duplicate Content-Length headers");
                }
                parsed_cl = cl;
                parsed.request.has_content_length = true;
            } else if (ascii_eq_ci(key, "Transfer-Encoding")) {
                has_te = true;
                parsed.request.has_transfer_encoding = true;
                if (!ascii_eq_ci(val, "chunked")) {
                    return fail_head(400, "unsupported Transfer-Encoding");
                }
                parsed.chunked = true;
            } else if (ascii_eq_ci(key, "Connection")) {
                if (contains_ci(val, "close")) parsed.request.keep_alive = false;
                else if (contains_ci(val, "keep-alive")) {
                    parsed.request.keep_alive = true;
                }
            }
            parsed.request.headers.emplace_back(std::string(key), std::string(val));
            if (next == std::string_view::npos) break;
            pos = next + 2;
        }
    }

    if (has_te && parsed_cl.has_value()) {
        return fail_head(400, "Transfer-Encoding and Content-Length must not both be present");
    }
    if (parsed_cl.has_value()) {
        if (*parsed_cl > max_body_bytes) {
            return fail_head(413, "request payload exceeds maximum body size");
        }
        parsed.content_length = *parsed_cl;
    } else if (!has_te && (parsed.request.method == "POST" || parsed.request.method == "PUT" ||
                           parsed.request.method == "PATCH")) {
        return fail_head(411, "Content-Length required");
    }

    parsed.status = HttpHeadParse::Status::ok;
    return parsed;
}

struct AsyncResponseHandle::Inbox {
    enum class Kind : uint8_t {
        response,
        start_sse,
        start_stream,
        wake_sse,
        set_disconnect,
        adopt_conn,
        fallback_error,
        stop_accept,
    };

    struct FallbackError {
        int status = 500;
        std::string message;
        std::string request_path;
    };

    struct StartSse {
        std::shared_ptr<SseStream> stream;
        std::vector<std::pair<std::string, std::string>> headers;
    };

    struct StartStream {
        int status = 200;
        std::string content_type;
        std::optional<uint64_t> content_length;
        std::shared_ptr<ResponseStream> stream;
        std::vector<std::pair<std::string, std::string>> headers;
    };

    struct Item {
        Kind kind = Kind::wake_sse;
        uint64_t conn_id = 0;
        std::variant<std::monostate, HttpResponse, StartSse, StartStream, OnDisconnect,
                     os::SocketHandle, FallbackError>
            payload;
    };

    os::NetReactor reactor;
    std::mutex mu;
    std::deque<Item> queue;

    static void cleanup_item(Item& item) noexcept {
        if (item.kind == Kind::adopt_conn) {
            if (auto* fd = std::get_if<os::SocketHandle>(&item.payload);
                fd != nullptr && *fd != os::k_invalid_socket) {
                os::close_socket(*fd);
                *fd = os::k_invalid_socket;
            }
        } else if (item.kind == Kind::start_sse) {
            if (auto* start = std::get_if<StartSse>(&item.payload);
                start != nullptr && start->stream) {
                std::shared_ptr<SseStream> stream = std::move(start->stream);
                try {
                    stream->on_disconnect();
                } catch (...) {
                }
            }
        } else if (item.kind == Kind::start_stream) {
            if (auto* start = std::get_if<StartStream>(&item.payload);
                start != nullptr && start->stream) {
                std::shared_ptr<ResponseStream> stream = std::move(start->stream);
                stream->on_close();
            }
        } else if (item.kind == Kind::set_disconnect) {
            if (auto* action = std::get_if<OnDisconnect>(&item.payload); action != nullptr) {
                action->invoke();
            }
        }
    }

    ~Inbox() noexcept {
        std::deque<Item> pending;
        {
            std::lock_guard lk(mu);
            pending.swap(queue);
        }
        for (auto& item : pending) cleanup_item(item);
    }

    void push(Item item) {
        {
            std::lock_guard lk(mu);
            queue.push_back(std::move(item));
        }
        reactor.wake();
    }

    void wake_conn(uint64_t conn_id) noexcept {
        try {
            Item item;
            item.kind = Kind::wake_sse;
            item.conn_id = conn_id;
            push(std::move(item));
        } catch (...) {
            reactor.wake();
        }
    }
};

AsyncResponseHandle::AsyncResponseHandle(std::weak_ptr<Inbox> inbox, uint64_t conn_id,
                                         std::shared_ptr<std::atomic<bool>> closed) noexcept
    : inbox_(std::move(inbox)), conn_id_(conn_id), closed_(std::move(closed)) {}

void AsyncResponseHandle::send(HttpResponse response) const {
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::response;
        item.conn_id = conn_id_;
        item.payload.emplace<HttpResponse>(std::move(response));
        in->push(std::move(item));
    }
}

void AsyncResponseHandle::start_sse(
    std::shared_ptr<SseStream> stream,
    std::vector<std::pair<std::string, std::string>> headers) const {
    auto invoke_disc = [](std::shared_ptr<SseStream>& s) noexcept {
        if (s) {
            try {
                s->on_disconnect();
            } catch (...) {
            }
            s.reset();
        }
    };
    if (!stream) return;
    if (is_closed()) {
        invoke_disc(stream);
        return;
    }
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::start_sse;
        item.conn_id = conn_id_;
        item.payload.emplace<Inbox::StartSse>(
            Inbox::StartSse{std::move(stream), std::move(headers)});
        in->push(std::move(item));
    } else {
        invoke_disc(stream);
    }
}

void AsyncResponseHandle::wake_sse() const noexcept { wake_stream(); }

void AsyncResponseHandle::start_stream(
    int status, std::string content_type, std::optional<std::uint64_t> content_length,
    std::shared_ptr<ResponseStream> stream,
    std::vector<std::pair<std::string, std::string>> headers) const {
    if (!stream) return;
    if (is_closed()) {
        stream->on_close();
        return;
    }
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::start_stream;
        item.conn_id = conn_id_;
        item.payload.emplace<Inbox::StartStream>(Inbox::StartStream{
            status,
            std::move(content_type),
            content_length,
            std::move(stream),
            std::move(headers),
        });
        in->push(std::move(item));
    } else {
        stream->on_close();
    }
}

void AsyncResponseHandle::wake_stream() const noexcept {
    if (auto in = inbox_.lock()) in->wake_conn(conn_id_);
}

bool AsyncResponseHandle::is_closed() const noexcept {
    return closed_ == nullptr || closed_->load(std::memory_order_acquire);
}

void AsyncResponseHandle::set_disconnect(OnDisconnect action) const {
    if (is_closed()) {
        action.invoke();
        return;
    }
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::set_disconnect;
        item.conn_id = conn_id_;
        item.payload.emplace<OnDisconnect>(std::move(action));
        in->push(std::move(item));
    } else {
        action.invoke();
    }
}

struct AsyncServer::Impl {
    static constexpr uint64_t k_listen_tag = 0;
    static constexpr int k_max_reactor_shards = 4;
    static constexpr std::size_t k_max_linger_drain_bytes = std::size_t{256} << 10;

    struct Shard {
        std::shared_ptr<AsyncResponseHandle::Inbox> inbox =
            std::make_shared<AsyncResponseHandle::Inbox>();
        std::unordered_map<uint64_t, std::unique_ptr<Conn>> conns;
        std::thread thread;
        std::atomic<int> active_conns{0};
        std::atomic<std::size_t> conn_bytes{0};
    };

    AsyncServerOptions opts;
    HttpRoutes& routes;

    os::SocketHandle listen_fd = os::k_invalid_socket;
    std::atomic<int> bound_port{0};
    std::atomic<bool> running{false};
    std::atomic<bool> accept_stop_requested{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<uint64_t> next_conn_id{1};
    std::atomic<int> total_conns{0};
    std::atomic<int> max_connections_limit{1024};
    mutable std::mutex life_mu;
    std::condition_variable stop_cv;
    std::mutex accept_mu;
    std::condition_variable accept_cv;
    bool accept_closed = true;
    bool stopping = false;
    std::vector<std::unique_ptr<Shard>> shards;
    std::shared_ptr<TaskPool> parse_pool;

    Impl(AsyncServerOptions options, HttpRoutes& routes_in)
        : opts(options), routes(routes_in) {
        if (opts.max_connections < 1) opts.max_connections = 1;
        max_connections_limit.store(opts.max_connections, std::memory_order_release);
        if (opts.parse_threads <= 0) {
            const int cores =
                static_cast<int>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
            opts.parse_threads = std::min(8, cores);
        }
        opts.reactor_shards = std::clamp(opts.reactor_shards, 1, k_max_reactor_shards);
    }

    ~Impl() noexcept { stop(); }

    void log_error(std::string_view message) const noexcept {
        if (opts.on_error != nullptr) opts.on_error(message);
    }

    bool bind(std::string_view host, int port) {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !stopping; });
        if (listen_fd != os::k_invalid_socket) {
            os::close_socket(listen_fd);
            listen_fd = os::k_invalid_socket;
        }
        bound_port.store(0, std::memory_order_release);
        int bp = 0;
        listen_fd = os::listen_tcp(host, port, std::max(128, opts.max_connections), bp);
        bound_port.store(bp, std::memory_order_release);
        {
            std::lock_guard alk(accept_mu);
            accept_closed = (listen_fd == os::k_invalid_socket);
        }
        accept_stop_requested.store(false, std::memory_order_release);
        return listen_fd != os::k_invalid_socket;
    }

    void close_listen_fd_on_shard0(Shard& shard0) noexcept {
        if (listen_fd != os::k_invalid_socket) {
            shard0.inbox->reactor.remove(listen_fd);
            os::close_socket(listen_fd);
            listen_fd = os::k_invalid_socket;
        }
        {
            std::lock_guard alk(accept_mu);
            accept_closed = true;
        }
        accept_cv.notify_all();
    }

    void update_conn_interest(Shard& shard, Conn& c, bool want_write) {
        if (c.peer_read_eof) {
            c.want_write = want_write;
            return;
        }
        if (c.want_write == want_write && c.in_reactor) return;
        c.want_write = want_write;
        const os::NetEventMask mask = want_write
                                          ? (os::NetEventMask::readable | os::NetEventMask::writable)
                                          : os::NetEventMask::readable;
        if (c.in_reactor) {
            (void)shard.inbox->reactor.modify(c.fd, c.id, mask);
        } else if (shard.inbox->reactor.add(c.fd, c.id, mask)) {
            c.in_reactor = true;
        }
    }

    static void close_response_stream(Conn& c) noexcept {
        if (std::shared_ptr<ResponseStream> stream = std::move(c.response_stream)) {
            stream->on_close();
        }
    }

    void set_peer_read_eof(Shard& shard, Conn& c) {
        if (c.peer_read_eof) return;
        c.peer_read_eof = true;
        c.keep_alive = false;
        c.close_after_write = true;
        if (c.in_reactor) {
            shard.inbox->reactor.remove(c.fd);
            c.in_reactor = false;
        }
        if (c.phase == Conn::Phase::streaming_sse && c.sse && !c.sse_finished &&
            c.write_buf.empty()) {
            c.write_buf.append_chunked(k_eof_probe_comment);
            c.last_write_at = SteadyClock::now();
            (void)flush_writes(shard, c);
        }
    }

    void close_conn(Shard& shard, uint64_t conn_id) {
        const auto it = shard.conns.find(conn_id);
        if (it == shard.conns.end()) return;
        std::unique_ptr<Conn> c = std::move(it->second);
        shard.conns.erase(it);
        if (c->in_reactor) {
            shard.inbox->reactor.remove(c->fd);
            c->in_reactor = false;
        }
        if (c->closed_flag) c->closed_flag->store(true, std::memory_order_release);
        total_conns.fetch_sub(1, std::memory_order_relaxed);
        shard.active_conns.store(static_cast<int>(shard.conns.size()), std::memory_order_relaxed);

        std::shared_ptr<SseStream> stream = std::move(c->sse);
        OnDisconnect extra_disc = std::move(c->disconnect);
        if (stream) {
            try {
                stream->on_disconnect();
            } catch (...) {
            }
        }
        close_response_stream(*c);
        extra_disc.invoke();
        os::close_socket(c->fd);
        c->fd = os::k_invalid_socket;
    }

    int linger_timeout_ms() const noexcept {
        int limit = 2000;
        if (opts.keep_alive_timeout_ms > 0) limit = std::min(limit, opts.keep_alive_timeout_ms);
        if (opts.read_timeout_ms > 0) limit = std::min(limit, opts.read_timeout_ms);
        return std::max(limit, 50);
    }

    void drain_lingering_read(Shard& shard, Conn& c) {
        const uint64_t conn_id = c.id;
        std::array<std::byte, 4096> discard{};
        for (;;) {
            bool would_block = false;
            const int64_t n = os::recv_nonblock(c.fd, discard, would_block);
            if (n > 0) {
                c.linger_drained_bytes += static_cast<std::size_t>(n);
                if (c.linger_drained_bytes >= k_max_linger_drain_bytes) {
                    close_conn(shard, conn_id);
                    return;
                }
                continue;
            }
            if (n == 0 || !would_block) {
                close_conn(shard, conn_id);
                return;
            }
            return;
        }
    }

    void start_lingering_close(Shard& shard, Conn& c) {
        os::shutdown_socket_write(c.fd);
        c.phase = Conn::Phase::lingering_close;
        c.phase_started_at = SteadyClock::now();
        c.keep_alive = false;
        c.linger_drained_bytes = 0;
        c.read_buf.clear();
        c.read_buf.shrink_to_fit();
        c.decoded_body.clear();
        c.decoded_body.shrink_to_fit();
        c.pending_request = HttpRequest{};
        c.disconnect = {};
        c.sse.reset();
        close_response_stream(c);
        if (c.closed_flag) c.closed_flag->store(true, std::memory_order_release);
        update_conn_interest(shard, c, false);
        drain_lingering_read(shard, c);
    }

    bool reclaim_lingering_conn(Shard& shard) {
        uint64_t oldest_conn_id = 0;
        SteadyClock::time_point oldest_at{};
        bool found_oldest = false;
        std::vector<uint64_t> lingering;
        for (const auto& [conn_id, ptr] : shard.conns) {
            if (ptr->phase == Conn::Phase::lingering_close) {
                lingering.push_back(conn_id);
                if (!found_oldest || ptr->phase_started_at < oldest_at) {
                    found_oldest = true;
                    oldest_at = ptr->phase_started_at;
                    oldest_conn_id = conn_id;
                }
            }
        }
        bool reclaimed = false;
        for (uint64_t conn_id : lingering) {
            const auto it = shard.conns.find(conn_id);
            if (it == shard.conns.end()) continue;
            drain_lingering_read(shard, *it->second);
            if (!shard.conns.contains(conn_id)) reclaimed = true;
        }
        if (reclaimed) return true;
        if (found_oldest && shard.conns.contains(oldest_conn_id)) {
            close_conn(shard, oldest_conn_id);
            return true;
        }
        return false;
    }

    void start_write_response(Shard& shard, Conn& c, const HttpResponse& response) {
        c.close_after_write = response.close_connection || !c.keep_alive;
        if (c.close_after_write) c.keep_alive = false;
        c.write_buf.append_owned(format_http_response(response, c.keep_alive));
        c.phase = Conn::Phase::writing_response;
        const auto now = SteadyClock::now();
        c.phase_started_at = now;
        c.last_write_at = now;
        flush_writes(shard, c);
    }

    void send_error_and_close(Shard& shard, Conn& c, int status, std::string_view message,
                              std::string_view request_path = {}) {
        routes.on_reject(status);
        HttpResponse response;
        response.status = status;
        response.close_connection = true;
        response.set_header("X-Request-Id", random_request_id());
        if (status == 503) response.set_header("Retry-After", "1");
        response.body = routes.format_error_body(request_path, status, message);
        start_write_response(shard, c, response);
    }

    bool flush_writes(Shard& shard, Conn& c) {
        const uint64_t conn_id = c.id;
        while (!c.write_buf.empty()) {
            bool would_block = false;
            const int64_t n = os::send_nonblock(c.fd, c.write_buf.readable(), would_block);
            if (n > 0) {
                c.write_buf.advance(static_cast<std::size_t>(n));
                c.last_write_at = SteadyClock::now();
                continue;
            }
            if (would_block) {
                c.write_buf.compact();
                update_conn_interest(shard, c, true);
                return true;
            }
            close_conn(shard, conn_id);
            return false;
        }
        c.write_buf.clear_and_trim(std::max<std::size_t>(opts.write_ring_bytes * 2, 32768));
        update_conn_interest(shard, c, false);

        const bool done_response = (c.phase == Conn::Phase::writing_response);
        const bool done_sse = (c.phase == Conn::Phase::streaming_sse && c.sse_end_framed);
        if (done_response || done_sse) {
            if (done_sse) {
                c.sse.reset();
                close_response_stream(c);
                c.stream_has_content_length = false;
                c.stream_content_length = 0;
                c.stream_bytes_sent = 0;
                c.sse_finished = false;
                c.sse_end_framed = false;
            }
            if (c.close_after_write || (done_sse && !c.keep_alive)) {
                if (done_response && !c.peer_read_eof &&
                    !stop_requested.load(std::memory_order_acquire)) {
                    start_lingering_close(shard, c);
                    return shard.conns.contains(conn_id);
                }
                close_conn(shard, conn_id);
                return false;
            }
            c.phase = Conn::Phase::reading_headers;
            c.phase_started_at = SteadyClock::now();
            if (!c.read_buf.empty()) {
                parse_read_buffer(shard, c);
                return shard.conns.contains(conn_id);
            }
        }
        return true;
    }

    void pump_sse(Shard& shard, Conn& c) {
        if (c.phase != Conn::Phase::streaming_sse) return;
        const uint64_t conn_id = c.id;
        const std::size_t ring_bytes = std::max<std::size_t>(opts.write_ring_bytes, 1u);
        if (!c.sse_finished && c.write_buf.pending() >= ring_bytes && c.sse) {
            bool abort_now = false;
            try {
                abort_now = c.sse->check_stall();
            } catch (...) {
                abort_now = true;
            }
            if (abort_now) {
                close_conn(shard, conn_id);
                return;
            }
        }
        const std::size_t tick_cap = std::max<std::size_t>(ring_bytes, 1024u) * 4u;
        std::size_t tick_bytes = 0;
        for (;;) {
            bool hit_ring_cap = false;
            bool stream_waiting = false;
            if (!c.sse_finished && c.response_stream && c.stream_has_content_length &&
                c.stream_bytes_sent >= c.stream_content_length) {
                c.sse_finished = true;
                c.sse_end_framed = true;
            }
            if (!c.sse_finished && (c.sse || c.response_stream)) {
                while (!c.sse_finished && c.write_buf.pending() < ring_bytes) {
                    const std::size_t ring_space = ring_bytes - c.write_buf.pending();
                    std::string chunk;
                    PumpStatus status = PumpStatus::eof_clean;
                    try {
                        if (c.response_stream) {
                            const std::size_t max_bytes =
                                c.stream_has_content_length
                                    ? static_cast<std::size_t>(std::min<uint64_t>(
                                          ring_space,
                                          c.stream_content_length - c.stream_bytes_sent))
                                    : ring_space;
                            status = c.response_stream->pump(chunk, max_bytes);
                        } else {
                            status = c.sse->pump(chunk);
                        }
                    } catch (const std::exception& e) {
                        log_error(std::string("stream pump error: ") + e.what());
                        close_conn(shard, conn_id);
                        return;
                    } catch (...) {
                        log_error("stream pump error: unknown exception");
                        close_conn(shard, conn_id);
                        return;
                    }
                    if (!chunk.empty()) {
                        if (c.stream_has_content_length) {
                            const uint64_t remaining =
                                c.stream_content_length - c.stream_bytes_sent;
                            if (chunk.size() > remaining) {
                                close_conn(shard, conn_id);
                                return;
                            }
                            c.stream_bytes_sent += chunk.size();
                            tick_bytes += chunk.size();
                            c.write_buf.append(chunk);
                        } else {
                            tick_bytes += chunk.size();
                            c.write_buf.append_chunked(chunk);
                        }
                    }
                    bool stop_pumping = false;
                    switch (status) {
                        case PumpStatus::more:
                            if (c.stream_has_content_length &&
                                c.stream_bytes_sent == c.stream_content_length) {
                                c.sse_finished = true;
                                c.sse_end_framed = true;
                                stop_pumping = true;
                            } else if (chunk.empty()) {
                                stop_pumping = true;
                            }
                            break;
                        case PumpStatus::wait:
                            stream_waiting = true;
                            if (c.stream_has_content_length &&
                                c.stream_bytes_sent == c.stream_content_length) {
                                c.sse_finished = true;
                                c.sse_end_framed = true;
                            }
                            stop_pumping = true;
                            break;
                        case PumpStatus::eof_clean:
                            if (c.stream_has_content_length) {
                                if (c.stream_bytes_sent != c.stream_content_length) {
                                    if (c.write_buf.empty()) {
                                        close_conn(shard, conn_id);
                                        return;
                                    }
                                    c.sse_finished = true;
                                    c.sse_end_framed = true;
                                    c.keep_alive = false;
                                    c.close_after_write = true;
                                } else {
                                    c.sse_finished = true;
                                    c.sse_end_framed = true;
                                }
                            } else {
                                c.sse_finished = true;
                            }
                            stop_pumping = true;
                            break;
                        case PumpStatus::abort_close:
                            if (c.write_buf.empty()) {
                                close_conn(shard, conn_id);
                                return;
                            }
                            c.sse_finished = true;
                            c.sse_end_framed = true;
                            c.keep_alive = false;
                            c.close_after_write = true;
                            stop_pumping = true;
                            break;
                    }
                    if (stop_pumping) break;
                }
                if (!c.sse_finished && !stream_waiting && c.write_buf.pending() >= ring_bytes) {
                    hit_ring_cap = true;
                }
            }
            if (c.sse_finished && !c.sse_end_framed) {
                c.write_buf.append("0\r\n\r\n");
                c.sse_end_framed = true;
            }
            if (!flush_writes(shard, c)) return;
            if (c.phase != Conn::Phase::streaming_sse || c.sse_finished) return;
            if (!c.write_buf.empty()) return;
            if (!hit_ring_cap) return;
            if (tick_bytes >= tick_cap) {
                shard.inbox->wake_conn(conn_id);
                return;
            }
        }
    }

    void route_request(Shard& shard, Conn& c, HttpRequest request) {
        c.keep_alive = request.keep_alive && !c.peer_read_eof;
        if (c.read_buf.empty() && c.read_buf.capacity() > 8192) c.read_buf.shrink_to_fit();
        c.decoded_body.clear();
        c.decoded_body.shrink_to_fit();

        if (routes.is_fast(request)) {
            HttpResponse response;
            try {
                response = routes.on_fast(request);
            } catch (const std::exception& e) {
                response.status = 500;
                response.body = routes.format_error_body(request.path, 500, e.what());
            } catch (...) {
                response.status = 500;
                response.body = routes.format_error_body(request.path, 500, "internal error");
            }
            start_write_response(shard, c, response);
            return;
        }

        c.phase = Conn::Phase::waiting_dispatch;
        c.phase_started_at = SteadyClock::now();
        const uint64_t conn_id = c.id;
        std::string request_path = request.path;
        std::weak_ptr<AsyncResponseHandle::Inbox> weak_inbox = shard.inbox;
        AsyncResponseHandle handle(shard.inbox, conn_id, c.closed_flag);
        const std::size_t request_body_bytes = request.body.size();
        const bool submitted =
            parse_pool &&
            parse_pool->submit([this, request = std::move(request), handle = std::move(handle),
                                weak_inbox = std::move(weak_inbox), conn_id,
                                request_path = std::move(request_path),
                                request_body_bytes]() mutable {
                struct TrimScope {
                    bool should_trim = false;
                    ~TrimScope() noexcept {
                        if (should_trim) trim_process_heap();
                    }
                } trim_scope{request_body_bytes >= (std::size_t{64} << 10)};
                if (handle.is_closed()) return;
                auto send_fallback = [&](std::string message) noexcept {
                    if (handle.is_closed()) return;
                    if (auto in = weak_inbox.lock()) {
                        try {
                            AsyncResponseHandle::Inbox::Item item;
                            item.kind = AsyncResponseHandle::Inbox::Kind::fallback_error;
                            item.conn_id = conn_id;
                            item.payload.emplace<AsyncResponseHandle::Inbox::FallbackError>(
                                AsyncResponseHandle::Inbox::FallbackError{500, std::move(message),
                                                                          request_path});
                            in->push(std::move(item));
                        } catch (...) {
                        }
                    }
                };
                try {
                    HttpRequest local_request = std::move(request);
                    routes.on_async(std::move(local_request), handle);
                } catch (const std::exception& e) {
                    log_error(std::string("reactor handler error: ") + e.what());
                    send_fallback(std::string(e.what()));
                } catch (...) {
                    log_error("reactor handler error: unknown exception");
                    send_fallback("internal error");
                }
            });
        if (!submitted) {
            send_error_and_close(shard, c, 503, "server is shutting down", request_path);
        }
    }

    void parse_read_buffer(Shard& shard, Conn& c) {
        const uint64_t conn_id = c.id;
        for (;;) {
            if (!shard.conns.contains(conn_id)) return;
            if (c.phase == Conn::Phase::reading_headers) {
                HttpHeadParse parsed = parse_http_request_head(
                    c.read_buf, opts.max_header_bytes, std::numeric_limits<std::size_t>::max());
                if (parsed.status == HttpHeadParse::Status::incomplete) return;
                if (parsed.status == HttpHeadParse::Status::error) {
                    send_error_and_close(shard, c, parsed.http_error, parsed.error_message,
                                         parsed.request.path);
                    return;
                }
                const std::size_t route_cap = routes.max_body_bytes(parsed.request);
                const std::size_t effective_max_body =
                    route_cap > 0 ? route_cap : opts.max_body_bytes;
                if (!parsed.chunked && parsed.content_length > effective_max_body) {
                    send_error_and_close(shard, c, 413,
                                         "request payload exceeds maximum body size",
                                         parsed.request.path);
                    return;
                }
                c.read_buf.erase(0, parsed.body_offset);
                c.pending_request = std::move(parsed.request);
                c.chunked_body = parsed.chunked;
                c.expected_body_bytes = static_cast<std::size_t>(parsed.content_length);
                c.route_max_body_bytes = effective_max_body;
                c.chunk_wire_bytes = 0;
                c.decoded_body.clear();
                c.phase = Conn::Phase::reading_body;
                c.phase_started_at = SteadyClock::now();
                if (c.pending_request.version == "HTTP/1.1" &&
                    ascii_eq_ci(c.pending_request.header("Expect"), "100-continue") &&
                    (c.chunked_body || c.read_buf.size() < c.expected_body_bytes)) {
                    c.write_buf.append("HTTP/1.1 100 Continue\r\n\r\n");
                    if (!flush_writes(shard, c)) return;
                }
            }
            if (c.phase == Conn::Phase::reading_body) {
                if (c.chunked_body) {
                    const ChunkDecodeStatus status =
                        decode_chunked_incremental(c, c.route_max_body_bytes);
                    if (status == ChunkDecodeStatus::need_more) return;
                    if (status == ChunkDecodeStatus::bad_request) {
                        send_error_and_close(shard, c, 400, "malformed chunked request body",
                                             c.pending_request.path);
                        return;
                    }
                    if (status == ChunkDecodeStatus::too_large) {
                        send_error_and_close(shard, c, 413,
                                             "request payload exceeds maximum body size",
                                             c.pending_request.path);
                        return;
                    }
                    HttpRequest request = std::move(c.pending_request);
                    request.body = std::move(c.decoded_body);
                    c.decoded_body.clear();
                    route_request(shard, c, std::move(request));
                    return;
                }
                if (c.read_buf.size() < c.expected_body_bytes) return;
                HttpRequest request = std::move(c.pending_request);
                if (c.expected_body_bytes > 0) {
                    if (c.read_buf.size() == c.expected_body_bytes) {
                        request.body = std::move(c.read_buf);
                        c.read_buf.clear();
                    } else {
                        request.body.assign(c.read_buf.data(), c.expected_body_bytes);
                        c.read_buf.erase(0, c.expected_body_bytes);
                    }
                }
                route_request(shard, c, std::move(request));
                return;
            }
            return;
        }
    }

    void on_readable(Shard& shard, Conn& c) {
        if (c.phase == Conn::Phase::lingering_close) {
            drain_lingering_read(shard, c);
            return;
        }
        const uint64_t conn_id = c.id;
        std::array<std::byte, 8192> buf{};
        int discarded_reads = 0;
        for (;;) {
            bool would_block = false;
            const int64_t n = os::recv_nonblock(c.fd, buf, would_block);
            if (n > 0) {
                if (c.phase == Conn::Phase::reading_headers ||
                    c.phase == Conn::Phase::reading_body) {
                    c.read_buf.append(reinterpret_cast<const char*>(buf.data()),
                                      static_cast<std::size_t>(n));
                    parse_read_buffer(shard, c);
                    if (!shard.conns.contains(conn_id)) return;
                    if (c.phase != Conn::Phase::reading_headers &&
                        c.phase != Conn::Phase::reading_body) {
                        return;
                    }
                } else if (c.keep_alive) {
                    const std::size_t cap =
                        opts.max_header_bytes +
                        std::min<std::size_t>(opts.max_body_bytes, std::size_t{1} << 20);
                    if (c.read_buf.size() + static_cast<std::size_t>(n) > cap) {
                        close_conn(shard, conn_id);
                        return;
                    }
                    c.read_buf.append(reinterpret_cast<const char*>(buf.data()),
                                      static_cast<std::size_t>(n));
                } else if (++discarded_reads >= 4) {
                    return;
                }
                continue;
            }
            if (n == 0) {
                if (c.phase == Conn::Phase::reading_headers ||
                    c.phase == Conn::Phase::reading_body) {
                    close_conn(shard, conn_id);
                } else {
                    set_peer_read_eof(shard, c);
                }
                return;
            }
            if (would_block) return;
            close_conn(shard, conn_id);
            return;
        }
    }

    void adopt_connection(Shard& shard, os::SocketHandle fd) noexcept {
        bool registered = false;
        try {
            const uint64_t conn_id = next_conn_id.fetch_add(1, std::memory_order_relaxed);
            auto c = std::make_unique<Conn>();
            c->id = conn_id;
            c->fd = fd;
            c->phase = Conn::Phase::reading_headers;
            const auto now = SteadyClock::now();
            c->phase_started_at = now;
            c->last_write_at = now;
            c->closed_flag = std::make_shared<std::atomic<bool>>(false);
            if (!shard.inbox->reactor.add(fd, conn_id, os::NetEventMask::readable)) {
                os::close_socket(fd);
                total_conns.fetch_sub(1, std::memory_order_relaxed);
                return;
            }
            registered = true;
            c->in_reactor = true;
            shard.conns.emplace(conn_id, std::move(c));
            shard.active_conns.store(static_cast<int>(shard.conns.size()),
                                     std::memory_order_relaxed);
        } catch (...) {
            if (registered) shard.inbox->reactor.remove(fd);
            os::close_socket(fd);
            total_conns.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void accept_pending(Shard& shard0) {
        if (accept_stop_requested.load(std::memory_order_acquire)) {
            close_listen_fd_on_shard0(shard0);
            return;
        }
        if (listen_fd == os::k_invalid_socket) return;
        for (;;) {
            const os::SocketHandle fd = os::accept_nonblock(listen_fd);
            if (fd == os::k_invalid_socket) break;
            const int limit = max_connections_limit.load(std::memory_order_acquire);
            int cur = total_conns.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cur > limit && reclaim_lingering_conn(shard0)) {
                cur = total_conns.load(std::memory_order_acquire);
            }
            if (cur > limit) {
                total_conns.fetch_sub(1, std::memory_order_acq_rel);
                routes.on_reject(503);
                const std::string wire =
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                    "Retry-After: 1\r\nX-Request-Id: " +
                    random_request_id() +
                    "\r\nConnection: close\r\nContent-Length: 82\r\n\r\n"
                    "{\"error\":{\"message\":\"max connections reached\",\"type\":\"server_busy\",\"code\":503}}";
                bool wb = false;
                (void)os::send_nonblock(
                    fd,
                    std::span<const std::byte>(reinterpret_cast<const std::byte*>(wire.data()),
                                               wire.size()),
                    wb);
                os::shutdown_socket_write(fd);
                os::close_socket(fd);
                continue;
            }
            os::set_tcp_options(fd);
            if (shards.size() == 1) {
                adopt_connection(shard0, fd);
            } else {
                const std::size_t idx =
                    static_cast<std::size_t>(cur) % shards.size();
                if (idx == 0) {
                    adopt_connection(shard0, fd);
                } else {
                    try {
                        AsyncResponseHandle::Inbox::Item item;
                        item.kind = AsyncResponseHandle::Inbox::Kind::adopt_conn;
                        item.payload.emplace<os::SocketHandle>(fd);
                        shards[idx]->inbox->push(std::move(item));
                    } catch (...) {
                        os::close_socket(fd);
                        total_conns.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    void drain_inbox(Shard& shard) {
        std::deque<AsyncResponseHandle::Inbox::Item> items;
        {
            std::lock_guard lk(shard.inbox->mu);
            items.swap(shard.inbox->queue);
        }
        for (auto& item : items) {
            if (item.kind == AsyncResponseHandle::Inbox::Kind::stop_accept) {
                close_listen_fd_on_shard0(shard);
                continue;
            }
            if (item.kind == AsyncResponseHandle::Inbox::Kind::adopt_conn) {
                const auto fd = std::get<os::SocketHandle>(item.payload);
                item.payload.emplace<std::monostate>();
                adopt_connection(shard, fd);
                continue;
            }
            const auto it = shard.conns.find(item.conn_id);
            if (it == shard.conns.end()) {
                AsyncResponseHandle::Inbox::cleanup_item(item);
                continue;
            }
            Conn& c = *it->second;
            if (c.phase == Conn::Phase::lingering_close) {
                AsyncResponseHandle::Inbox::cleanup_item(item);
                continue;
            }
            if (item.kind == AsyncResponseHandle::Inbox::Kind::response) {
                if (c.phase == Conn::Phase::waiting_dispatch) {
                    c.disconnect = {};
                    start_write_response(shard, c, std::get<HttpResponse>(item.payload));
                }
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::fallback_error) {
                if (c.phase == Conn::Phase::waiting_dispatch) {
                    c.disconnect = {};
                    const auto& fallback =
                        std::get<AsyncResponseHandle::Inbox::FallbackError>(item.payload);
                    send_error_and_close(shard, c, fallback.status, fallback.message,
                                         fallback.request_path);
                }
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::start_sse) {
                if (c.phase == Conn::Phase::waiting_dispatch) {
                    c.disconnect = {};
                    c.decoded_body.clear();
                    c.decoded_body.shrink_to_fit();
                    c.pending_request = HttpRequest{};
                    auto& start = std::get<AsyncResponseHandle::Inbox::StartSse>(item.payload);
                    close_response_stream(c);
                    c.stream_has_content_length = false;
                    c.stream_content_length = 0;
                    c.stream_bytes_sent = 0;
                    c.sse = std::move(start.stream);
                    c.sse_finished = false;
                    c.sse_end_framed = false;
                    c.phase = Conn::Phase::streaming_sse;
                    const auto now = SteadyClock::now();
                    c.phase_started_at = now;
                    c.last_write_at = now;
                    c.write_buf.append_owned(format_sse_head(start.headers, c.keep_alive));
                    pump_sse(shard, c);
                } else {
                    AsyncResponseHandle::Inbox::cleanup_item(item);
                }
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::start_stream) {
                if (c.phase == Conn::Phase::waiting_dispatch) {
                    c.disconnect = {};
                    c.decoded_body.clear();
                    c.decoded_body.shrink_to_fit();
                    c.pending_request = HttpRequest{};
                    auto& start = std::get<AsyncResponseHandle::Inbox::StartStream>(item.payload);
                    c.sse.reset();
                    close_response_stream(c);
                    c.response_stream = std::move(start.stream);
                    c.stream_has_content_length = start.content_length.has_value();
                    c.stream_content_length = start.content_length.value_or(0);
                    c.stream_bytes_sent = 0;
                    c.sse_finished = false;
                    c.sse_end_framed = false;
                    c.phase = Conn::Phase::streaming_sse;
                    const auto now = SteadyClock::now();
                    c.phase_started_at = now;
                    c.last_write_at = now;
                    c.write_buf.append_owned(format_stream_head(start.status, start.content_type,
                                                                start.content_length, start.headers,
                                                                c.keep_alive));
                    pump_sse(shard, c);
                } else {
                    AsyncResponseHandle::Inbox::cleanup_item(item);
                }
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::wake_sse) {
                pump_sse(shard, c);
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::set_disconnect) {
                c.disconnect = std::move(std::get<OnDisconnect>(item.payload));
            }
        }
    }

    void sweep_timers(Shard& shard) {
        const auto now = SteadyClock::now();
        std::vector<uint64_t> to_close;
        std::vector<uint64_t> to_timeout_408;
        std::vector<uint64_t> to_heartbeat;
        std::vector<uint64_t> to_flush_eof;
        std::vector<uint64_t> to_probe_eof;
        std::size_t mem_total = 0;
        for (auto& [conn_id, ptr] : shard.conns) {
            Conn& c = *ptr;
            mem_total += conn_memory_bytes(c);
            const auto phase_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - c.phase_started_at)
                    .count();
            const auto write_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - c.last_write_at)
                    .count();
            if (c.phase == Conn::Phase::reading_headers) {
                const int limit = c.read_buf.empty() ? opts.keep_alive_timeout_ms : opts.read_timeout_ms;
                if (limit > 0 && phase_ms >= limit) {
                    if (!c.read_buf.empty()) to_timeout_408.push_back(conn_id);
                    else to_close.push_back(conn_id);
                }
            } else if (c.phase == Conn::Phase::reading_body) {
                if (opts.read_timeout_ms > 0 && phase_ms >= opts.read_timeout_ms) {
                    to_timeout_408.push_back(conn_id);
                }
            } else if (c.phase == Conn::Phase::waiting_dispatch) {
                if (c.peer_read_eof) to_probe_eof.push_back(conn_id);
            } else if (c.phase == Conn::Phase::writing_response) {
                if (opts.write_stall_timeout_ms > 0 && write_ms >= opts.write_stall_timeout_ms) {
                    to_close.push_back(conn_id);
                } else if (c.peer_read_eof && !c.write_buf.empty()) {
                    to_flush_eof.push_back(conn_id);
                }
            } else if (c.phase == Conn::Phase::streaming_sse) {
                if (!c.write_buf.empty()) {
                    if (opts.write_stall_timeout_ms > 0 && write_ms >= opts.write_stall_timeout_ms) {
                        to_close.push_back(conn_id);
                    } else if (c.peer_read_eof) {
                        to_flush_eof.push_back(conn_id);
                    }
                } else {
                    if (c.peer_read_eof) to_probe_eof.push_back(conn_id);
                    if (c.sse && !c.sse_finished && opts.heartbeat_interval_ms > 0 &&
                        write_ms >= opts.heartbeat_interval_ms) {
                        to_heartbeat.push_back(conn_id);
                    }
                }
            } else if (c.phase == Conn::Phase::lingering_close) {
                if (phase_ms >= linger_timeout_ms()) {
                    to_close.push_back(conn_id);
                }
            }
        }
        for (uint64_t conn_id : to_flush_eof) {
            const auto it = shard.conns.find(conn_id);
            if (it == shard.conns.end()) continue;
            Conn& c = *it->second;
            if (!flush_writes(shard, c)) continue;
            if (c.phase == Conn::Phase::streaming_sse && !c.sse_finished) {
                pump_sse(shard, c);
            }
        }
        for (uint64_t conn_id : to_probe_eof) {
            const auto it = shard.conns.find(conn_id);
            if (it == shard.conns.end()) continue;
            Conn& c = *it->second;
            if (os::socket_peer_reset(c.fd)) {
                close_conn(shard, conn_id);
                continue;
            }
            std::array<std::byte, 1> probe{};
            bool would_block = false;
            const int64_t n = os::recv_nonblock(c.fd, probe, would_block);
            if (n < 0 && !would_block) close_conn(shard, conn_id);
        }
        for (uint64_t conn_id : to_heartbeat) {
            const auto it = shard.conns.find(conn_id);
            if (it == shard.conns.end()) continue;
            Conn& c = *it->second;
            c.write_buf.append_chunked(k_heartbeat_comment);
            c.last_write_at = now;
            (void)flush_writes(shard, c);
        }
        for (uint64_t conn_id : to_timeout_408) {
            const auto it = shard.conns.find(conn_id);
            if (it == shard.conns.end()) continue;
            send_error_and_close(shard, *it->second, 408, "request timeout",
                                 it->second->pending_request.path);
        }
        for (uint64_t conn_id : to_close) close_conn(shard, conn_id);
        mem_total = 0;
        for (const auto& [_, ptr] : shard.conns) mem_total += conn_memory_bytes(*ptr);
        shard.active_conns.store(static_cast<int>(shard.conns.size()), std::memory_order_relaxed);
        shard.conn_bytes.store(mem_total, std::memory_order_relaxed);
    }

    void drain_inbox_on_stop(Shard& shard, bool flush_responses = false) noexcept {
        std::deque<AsyncResponseHandle::Inbox::Item> items;
        {
            std::lock_guard lock(shard.inbox->mu);
            items.swap(shard.inbox->queue);
        }
        for (auto& item : items) {
            if (item.kind == AsyncResponseHandle::Inbox::Kind::stop_accept) {
                close_listen_fd_on_shard0(shard);
                continue;
            }
            if (item.kind == AsyncResponseHandle::Inbox::Kind::adopt_conn) {
                if (auto* fd = std::get_if<os::SocketHandle>(&item.payload);
                    fd != nullptr && *fd != os::k_invalid_socket) {
                    os::close_socket(*fd);
                    *fd = os::k_invalid_socket;
                    total_conns.fetch_sub(1, std::memory_order_relaxed);
                }
            } else if (flush_responses &&
                       item.kind == AsyncResponseHandle::Inbox::Kind::response) {
                if (const auto it = shard.conns.find(item.conn_id); it != shard.conns.end()) {
                    Conn& c = *it->second;
                    if (c.phase == Conn::Phase::waiting_dispatch) {
                        c.disconnect = {};
                        c.keep_alive = false;
                        try {
                            start_write_response(shard, c, std::get<HttpResponse>(item.payload));
                        } catch (...) {
                        }
                    }
                }
            } else {
                AsyncResponseHandle::Inbox::cleanup_item(item);
            }
        }
    }

    void shard_loop(std::size_t shard_idx) {
        Shard& shard = *shards[shard_idx];
        std::array<os::NetEvent, 128> events{};
        auto last_sweep = SteadyClock::now();
        try {
            while (!stop_requested.load(std::memory_order_acquire)) {
                const int n = shard.inbox->reactor.wait(events, 25);
                if (stop_requested.load(std::memory_order_acquire)) break;
                bool accept_ready = false;
                for (int i = 0; i < n; ++i) {
                    const os::NetEvent& ev = events[static_cast<std::size_t>(i)];
                    if (shard_idx == 0 && ev.tag == k_listen_tag) {
                        accept_ready = true;
                        continue;
                    }
                    const auto it = shard.conns.find(ev.tag);
                    if (it == shard.conns.end()) continue;
                    Conn& c = *it->second;
                    if (os::has_mask(ev.mask, os::NetEventMask::error)) {
                        close_conn(shard, ev.tag);
                        continue;
                    }
                    if (c.phase == Conn::Phase::lingering_close) {
                        drain_lingering_read(shard, c);
                        if (shard.conns.contains(ev.tag) &&
                            os::has_mask(ev.mask, os::NetEventMask::hangup)) {
                            close_conn(shard, ev.tag);
                        }
                        continue;
                    }
                    if (os::has_mask(ev.mask, os::NetEventMask::hangup)) {
                        if (os::has_mask(ev.mask, os::NetEventMask::readable) &&
                            (c.phase == Conn::Phase::reading_headers ||
                             c.phase == Conn::Phase::reading_body)) {
                            on_readable(shard, c);
                            if (!shard.conns.contains(ev.tag)) continue;
                        }
                        if (c.phase == Conn::Phase::reading_headers ||
                            c.phase == Conn::Phase::reading_body) {
                            close_conn(shard, ev.tag);
                            continue;
                        }
                        set_peer_read_eof(shard, c);
                        if (!shard.conns.contains(ev.tag)) continue;
                    }
                    if (!c.peer_read_eof && os::has_mask(ev.mask, os::NetEventMask::readable)) {
                        on_readable(shard, c);
                        if (!shard.conns.contains(ev.tag)) continue;
                    }
                    if (os::has_mask(ev.mask, os::NetEventMask::writable)) {
                        if (!flush_writes(shard, c)) continue;
                        if (c.phase == Conn::Phase::streaming_sse && !c.sse_finished) {
                            pump_sse(shard, c);
                        }
                    }
                }
                if (accept_ready) accept_pending(shard);
                drain_inbox(shard);
                const auto now = SteadyClock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sweep).count() >=
                    25) {
                    last_sweep = now;
                    sweep_timers(shard);
                }
            }
        } catch (const std::exception& e) {
            log_error(std::string("reactor loop error: ") + e.what());
        } catch (...) {
            log_error("reactor loop error: unknown exception");
        }

        if (shard_idx == 0 && listen_fd != os::k_invalid_socket) {
            close_listen_fd_on_shard0(shard);
        }
        drain_inbox_on_stop(shard, true);
        std::vector<uint64_t> remaining;
        remaining.reserve(shard.conns.size());
        for (const auto& [conn_id, _] : shard.conns) remaining.push_back(conn_id);
        for (uint64_t conn_id : remaining) close_conn(shard, conn_id);
        drain_inbox_on_stop(shard, false);
        shard.active_conns.store(0, std::memory_order_relaxed);
        shard.conn_bytes.store(0, std::memory_order_relaxed);
    }

    void start() {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !stopping; });
        if (running.load(std::memory_order_acquire)) return;
        if (listen_fd == os::k_invalid_socket) {
            throw std::logic_error("AsyncServer::start: bind() must succeed before start()");
        }
        accept_stop_requested.store(false, std::memory_order_release);
        stop_requested.store(false, std::memory_order_release);
        parse_pool = std::make_shared<TaskPool>(
            opts.parse_threads, "parse", std::numeric_limits<std::size_t>::max(), opts.on_error);
        shards.clear();
        shards.reserve(static_cast<std::size_t>(opts.reactor_shards));
        for (int i = 0; i < opts.reactor_shards; ++i) {
            shards.push_back(std::make_unique<Shard>());
        }
        if (!shards[0]->inbox->reactor.add(listen_fd, k_listen_tag, os::NetEventMask::readable)) {
            parse_pool->stop();
            parse_pool.reset();
            shards.clear();
            throw std::runtime_error("AsyncServer::start: failed to register listen socket");
        }
        {
            std::lock_guard alk(accept_mu);
            accept_closed = false;
        }
        running.store(true, std::memory_order_release);
        try {
            for (std::size_t i = 0; i < shards.size(); ++i) {
                shards[i]->thread = std::thread([this, i] { shard_loop(i); });
            }
        } catch (...) {
            stop_requested.store(true, std::memory_order_release);
            running.store(false, std::memory_order_release);
            for (auto& s : shards) {
                if (s && s->inbox) s->inbox->reactor.wake();
            }
            for (auto& s : shards) {
                if (s && s->thread.joinable()) s->thread.join();
            }
            if (parse_pool) parse_pool->stop();
            for (auto& s : shards) {
                if (s) drain_inbox_on_stop(*s);
            }
            parse_pool.reset();
            shards.clear();
            {
                std::lock_guard alk(accept_mu);
                accept_closed = true;
            }
            accept_cv.notify_all();
            throw;
        }
    }

    void stop_accept() noexcept {
        accept_stop_requested.store(true, std::memory_order_release);
        std::shared_ptr<AsyncResponseHandle::Inbox> shard0_inbox;
        {
            std::unique_lock lk(life_mu);
            stop_cv.wait(lk, [&] { return !stopping; });
            if (!running.load(std::memory_order_acquire) || shards.empty()) {
                if (listen_fd != os::k_invalid_socket) {
                    os::close_socket(listen_fd);
                    listen_fd = os::k_invalid_socket;
                }
                {
                    std::lock_guard alk(accept_mu);
                    accept_closed = true;
                }
                accept_cv.notify_all();
                return;
            }
            shard0_inbox = shards[0]->inbox;
        }
        if (shard0_inbox) {
            try {
                AsyncResponseHandle::Inbox::Item item;
                item.kind = AsyncResponseHandle::Inbox::Kind::stop_accept;
                shard0_inbox->push(std::move(item));
            } catch (...) {
                shard0_inbox->reactor.wake();
            }
        }
        std::unique_lock alk(accept_mu);
        accept_cv.wait(alk, [&] { return accept_closed; });
    }

    void stop_parse_pool() noexcept {
        std::shared_ptr<TaskPool> pool;
        {
            std::lock_guard lk(life_mu);
            pool = parse_pool;
        }
        if (pool) pool->stop();
    }

    void stop_reactors() noexcept {
        std::shared_ptr<TaskPool> pool;
        std::vector<std::unique_ptr<Shard>> local_shards;
        std::array<std::thread, k_max_reactor_shards> join_threads{};
        std::size_t join_count = 0;
        os::SocketHandle lfd = os::k_invalid_socket;
        {
            std::unique_lock lk(life_mu);
            if (stopping) {
                stop_cv.wait(lk, [&] { return !stopping; });
                return;
            }
            stopping = true;
            accept_stop_requested.store(true, std::memory_order_release);
            stop_requested.store(true, std::memory_order_release);
            running.store(false, std::memory_order_release);
            for (auto& s : shards) {
                if (s && s->inbox) s->inbox->reactor.wake();
                if (s && s->thread.joinable() && join_count < join_threads.size()) {
                    join_threads[join_count++] = std::move(s->thread);
                }
            }
        }
        accept_cv.notify_all();
        for (std::size_t i = 0; i < join_count; ++i) join_threads[i].join();
        {
            std::lock_guard lk(life_mu);
            local_shards = std::move(shards);
            pool = std::move(parse_pool);
            lfd = std::exchange(listen_fd, os::k_invalid_socket);
        }
        if (pool) pool->stop();
        for (auto& s : local_shards) {
            if (s) drain_inbox_on_stop(*s);
        }
        if (lfd != os::k_invalid_socket) os::close_socket(lfd);
        {
            std::lock_guard alk(accept_mu);
            accept_closed = true;
        }
        accept_cv.notify_all();
        total_conns.store(0, std::memory_order_relaxed);
        pool.reset();
        local_shards.clear();
        {
            std::lock_guard lk(life_mu);
            stopping = false;
            stop_cv.notify_all();
        }
    }

    void stop() noexcept {
        stop_accept();
        stop_parse_pool();
        stop_reactors();
    }

    ServerStats stats() const noexcept {
        std::lock_guard lk(life_mu);
        ServerStats st{};
        st.active_connections = total_conns.load(std::memory_order_relaxed);
        int workers = 0;
        std::size_t bytes = 0;
        for (const auto& s : shards) {
            if (!s) continue;
            ++workers;
            bytes += s->conn_bytes.load(std::memory_order_relaxed);
        }
        if (parse_pool) workers += parse_pool->thread_count();
        st.worker_thread_count = workers;
        st.conn_bytes_allocated = bytes;
        return st;
    }

    void wait_until_stopped() {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !running.load(std::memory_order_acquire) && !stopping; });
    }
};

AsyncServer::AsyncServer(AsyncServerOptions options, HttpRoutes& routes)
    : impl_(std::make_unique<Impl>(options, routes)) {}

AsyncServer::~AsyncServer() noexcept = default;

bool AsyncServer::bind(std::string_view host, int port) { return impl_->bind(host, port); }

int AsyncServer::port() const noexcept { return impl_->bound_port.load(std::memory_order_acquire); }

bool AsyncServer::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

void AsyncServer::start() { impl_->start(); }

void AsyncServer::run() {
    start();
    impl_->wait_until_stopped();
}

void AsyncServer::stop_accept() noexcept { impl_->stop_accept(); }

void AsyncServer::stop_parse_pool() noexcept { impl_->stop_parse_pool(); }

void AsyncServer::stop_reactors() noexcept { impl_->stop_reactors(); }

void AsyncServer::stop() noexcept { impl_->stop(); }

void AsyncServer::set_max_connections(int max_connections) noexcept {
    impl_->max_connections_limit.store(std::max(1, max_connections), std::memory_order_release);
}

int AsyncServer::max_connections() const noexcept {
    return impl_->max_connections_limit.load(std::memory_order_acquire);
}

ServerStats AsyncServer::stats() const noexcept { return impl_->stats(); }

std::string random_request_id() {
    uint64_t val = 0;
    try {
        std::random_device rd;
        val = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        static std::atomic<uint64_t> seq{1};
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        val = seq.fetch_add(1, std::memory_order_relaxed) ^ now;
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "req_%016llx", static_cast<unsigned long long>(val));
    return std::string(buf, 20);
}

}  // namespace seppia::serve
