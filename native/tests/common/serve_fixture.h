#pragma once

#include "common/test_support.h"
#include "serve/transport.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve_test {

inline unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline bool ascii_ieq(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) !=
            ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline std::string_view trim_ws(std::string_view s) noexcept {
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

inline void set_socket_rcvbuf(serve::SocketHandle fd, int bytes) noexcept {
    if (fd == serve::k_invalid_socket) return;
#ifdef _WIN32
    (void)::setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_RCVBUF,
                       reinterpret_cast<const char*>(&bytes), sizeof(bytes));
#else
    (void)::setsockopt(static_cast<int>(fd), SOL_SOCKET, SO_RCVBUF, &bytes, sizeof(bytes));
#endif
}

inline void close_socket_rst(serve::SocketHandle fd) noexcept {
    if (fd == serve::k_invalid_socket) return;
    linger lg{};
    lg.l_onoff = 1;
    lg.l_linger = 0;
#ifdef _WIN32
    (void)::setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_LINGER,
                       reinterpret_cast<const char*>(&lg), sizeof(lg));
#else
    (void)::setsockopt(static_cast<int>(fd), SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
#endif
    serve::close_socket(fd);
}

class OwnedSocket {
  public:
    OwnedSocket() noexcept = default;
    explicit OwnedSocket(serve::SocketHandle fd_in) noexcept : fd_(fd_in) {}
    ~OwnedSocket() noexcept { close(); }

    OwnedSocket(const OwnedSocket&) = delete;
    OwnedSocket& operator=(const OwnedSocket&) = delete;
    OwnedSocket(OwnedSocket&& other) noexcept
        : fd_(std::exchange(other.fd_, serve::k_invalid_socket)) {}
    OwnedSocket& operator=(OwnedSocket&& other) noexcept {
        if (this != &other) {
            close();
            fd_ = std::exchange(other.fd_, serve::k_invalid_socket);
        }
        return *this;
    }

    static OwnedSocket connect(int port, int timeout_ms = 5000) {
        const serve::SocketHandle fd =
            serve::connect_tcp_ip("127.0.0.1", static_cast<std::uint16_t>(port), timeout_ms);
        check::require(fd != serve::k_invalid_socket,
                       "connect_tcp_ip failed for port " + std::to_string(port));
        return OwnedSocket(fd);
    }

    serve::SocketHandle get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ != serve::k_invalid_socket; }

    void set_rcvbuf(int bytes) const noexcept { set_socket_rcvbuf(fd_, bytes); }

    void shutdown_write() const noexcept {
        if (fd_ != serve::k_invalid_socket) serve::shutdown_socket_write(fd_);
    }

    void close() noexcept {
        if (fd_ != serve::k_invalid_socket) {
            serve::close_socket(fd_);
            fd_ = serve::k_invalid_socket;
        }
    }

    void close_rst() noexcept {
        if (fd_ != serve::k_invalid_socket) {
            close_socket_rst(fd_);
            fd_ = serve::k_invalid_socket;
        }
    }

  private:
    serve::SocketHandle fd_ = serve::k_invalid_socket;
};

inline int remaining_ms(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return static_cast<int>(std::max<std::int64_t>(1, diff));
}

inline bool send_all(serve::SocketHandle fd, std::string_view data, int timeout_ms = 5000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::size_t off = 0;
    while (off < data.size()) {
        bool would_block = false;
        const std::span<const std::byte> slice(
            reinterpret_cast<const std::byte*>(data.data() + off), data.size() - off);
        const std::int64_t n = serve::send_nonblock(fd, slice, would_block);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
            continue;
        }
        if (!would_block) return false;
        const int rem = remaining_ms(deadline);
        if (rem <= 0 || !serve::wait_socket(fd, false, true, rem)) return false;
    }
    return true;
}

inline bool recv_more(serve::SocketHandle fd, std::string& dst, int timeout_ms, bool& eof_out) {
    eof_out = false;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::array<std::byte, 8192> buf{};
    for (;;) {
        bool would_block = false;
        const std::int64_t n = serve::recv_nonblock(fd, buf, would_block);
        if (n > 0) {
            dst.append(reinterpret_cast<const char*>(buf.data()), static_cast<std::size_t>(n));
            return true;
        }
        if (n == 0) {
            eof_out = true;
            return false;
        }
        if (!would_block) {
            eof_out = true;
            return false;
        }
        const int rem = remaining_ms(deadline);
        if (rem <= 0 || !serve::wait_socket(fd, true, false, rem)) return false;
    }
}

inline std::string recv_until(serve::SocketHandle fd, std::string_view needle, int timeout_ms = 5000,
                              std::string* carry = nullptr) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::string buf;
    if (carry != nullptr && !carry->empty()) buf.swap(*carry);
    for (;;) {
        const std::size_t pos = buf.find(needle);
        if (pos != std::string::npos) {
            const std::size_t cut = pos + needle.size();
            std::string head = buf.substr(0, cut);
            if (carry != nullptr) *carry = buf.substr(cut);
            return head;
        }
        const int rem = remaining_ms(deadline);
        if (rem <= 0) break;
        bool eof = false;
        if (!recv_more(fd, buf, rem, eof)) break;
    }
    return buf;
}

inline std::string recv_all(serve::SocketHandle fd, int timeout_ms = 5000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::string out;
    for (;;) {
        const int rem = remaining_ms(deadline);
        if (rem <= 0) break;
        bool eof = false;
        if (!recv_more(fd, out, rem, eof)) break;
    }
    return out;
}

struct Header {
    std::string name;
    std::string value;
};

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::string data;
};

inline std::pair<std::string, std::string> build_multipart(
    std::span<const MultipartPart> parts, std::string_view boundary = "----TelaTestBoundary7e3a") {
    std::string body;
    for (const MultipartPart& p : parts) {
        body += "--";
        body += boundary;
        body += "\r\nContent-Disposition: form-data; name=\"";
        body += p.name;
        body += "\"";
        if (!p.filename.empty()) {
            body += "; filename=\"";
            body += p.filename;
            body += "\"";
        }
        body += "\r\n";
        if (!p.content_type.empty()) {
            body += "Content-Type: ";
            body += p.content_type;
            body += "\r\n";
        }
        body += "\r\n";
        body += p.data;
        body += "\r\n";
    }
    body += "--";
    body += boundary;
    body += "--\r\n";
    return {"multipart/form-data; boundary=" + std::string(boundary), std::move(body)};
}

inline std::string format_request(std::string_view method, std::string_view target,
                                  std::span<const Header> headers = {}, std::string_view body = {},
                                  bool keep_alive = false) {
    std::string out;
    out.reserve(128 + body.size());
    out += method;
    out += ' ';
    out += target;
    out += " HTTP/1.1\r\n";
    bool has_host = false;
    bool has_cl = false;
    bool has_conn = false;
    for (const Header& h : headers) {
        if (ascii_ieq(h.name, "Host")) has_host = true;
        if (ascii_ieq(h.name, "Content-Length")) has_cl = true;
        if (ascii_ieq(h.name, "Connection")) has_conn = true;
        out += h.name;
        out += ": ";
        out += h.value;
        out += "\r\n";
    }
    if (!has_host) out += "Host: 127.0.0.1\r\n";
    if (!has_cl && (!body.empty() || method == "POST" || method == "PUT" || method == "PATCH")) {
        out += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    if (!has_conn) {
        out += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    }
    out += "\r\n";
    out += body;
    return out;
}

inline std::string format_chunked_request(std::string_view method, std::string_view target,
                                          std::span<const std::string_view> chunks,
                                          std::span<const Header> headers = {},
                                          bool keep_alive = false) {
    std::string out;
    out += method;
    out += ' ';
    out += target;
    out += " HTTP/1.1\r\n";
    bool has_host = false;
    bool has_conn = false;
    bool has_te = false;
    for (const Header& h : headers) {
        if (ascii_ieq(h.name, "Host")) has_host = true;
        if (ascii_ieq(h.name, "Connection")) has_conn = true;
        if (ascii_ieq(h.name, "Transfer-Encoding")) has_te = true;
        out += h.name;
        out += ": ";
        out += h.value;
        out += "\r\n";
    }
    if (!has_host) out += "Host: 127.0.0.1\r\n";
    if (!has_te) out += "Transfer-Encoding: chunked\r\n";
    if (!has_conn) out += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    out += "\r\n";
    for (std::string_view chunk : chunks) {
        if (chunk.empty()) continue;
        char hdr[32];
        const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", chunk.size());
        check::require(n > 0 && static_cast<std::size_t>(n) < sizeof(hdr),
                       "snprintf chunk header failed");
        out.append(hdr, static_cast<std::size_t>(n));
        out += chunk;
        out += "\r\n";
    }
    out += "0\r\n\r\n";
    return out;
}

struct ClientResponse {
    int status = 0;
    std::vector<Header> headers;
    std::string body;
    std::string raw_head;

    std::string_view header(std::string_view name) const noexcept {
        for (const Header& h : headers) {
            if (ascii_ieq(h.name, name)) return h.value;
        }
        return {};
    }

    bool has_header(std::string_view name) const noexcept {
        for (const Header& h : headers) {
            if (ascii_ieq(h.name, name)) return true;
        }
        return false;
    }
};

inline ClientResponse parse_response_head(std::string_view head) {
    ClientResponse resp;
    resp.raw_head = std::string(head);
    const std::size_t first_crlf = head.find("\r\n");
    const std::string_view status_line =
        first_crlf == std::string_view::npos ? head : head.substr(0, first_crlf);
    const std::size_t sp1 = status_line.find(' ');
    check::require(sp1 != std::string_view::npos, "malformed HTTP status line: " + std::string(status_line));
    const std::string_view after_sp1 = trim_ws(status_line.substr(sp1 + 1));
    const std::size_t sp2 = after_sp1.find(' ');
    const std::string_view code_sv = sp2 == std::string_view::npos ? after_sp1 : after_sp1.substr(0, sp2);
    int code = 0;
    const auto [ptr, ec] = std::from_chars(code_sv.data(), code_sv.data() + code_sv.size(), code, 10);
    check::require(ec == std::errc{} && ptr == code_sv.data() + code_sv.size(),
                   "invalid HTTP status code: " + std::string(code_sv));
    resp.status = code;

    if (first_crlf == std::string_view::npos) return resp;
    std::size_t pos = first_crlf + 2;
    while (pos < head.size()) {
        const std::size_t next = head.find("\r\n", pos);
        const std::string_view line =
            next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
        if (line.empty()) break;
        const std::size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            resp.headers.push_back(Header{
                std::string(trim_ws(line.substr(0, colon))),
                std::string(trim_ws(line.substr(colon + 1))),
            });
        }
        if (next == std::string_view::npos) break;
        pos = next + 2;
    }
    return resp;
}

inline ClientResponse read_response(serve::SocketHandle fd, std::string& carry,
                                    int timeout_ms = 5000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const std::string head = recv_until(fd, "\r\n\r\n", remaining_ms(deadline), &carry);
    check::require(head.ends_with("\r\n\r\n"), "incomplete HTTP response headers");
    ClientResponse resp = parse_response_head(head);
    if (resp.status == 204 || resp.status == 304) return resp;

    const std::string_view te = resp.header("Transfer-Encoding");
    if (ascii_ieq(te, "chunked")) {
        for (;;) {
            const std::size_t line_end = carry.find("\r\n");
            if (line_end == std::string::npos) {
                bool eof = false;
                check::require(recv_more(fd, carry, remaining_ms(deadline), eof),
                               "truncated chunked size line");
                continue;
            }
            std::string_view size_sv(carry.data(), line_end);
            if (const std::size_t semi = size_sv.find(';'); semi != std::string_view::npos) {
                size_sv = size_sv.substr(0, semi);
            }
            size_sv = trim_ws(size_sv);
            std::uint64_t chunk_len = 0;
            const auto [ptr, ec] =
                std::from_chars(size_sv.data(), size_sv.data() + size_sv.size(), chunk_len, 16);
            check::require(ec == std::errc{} && ptr == size_sv.data() + size_sv.size(),
                           "invalid response chunk hex");
            const std::size_t data_start = line_end + 2;
            if (chunk_len == 0) {
                while (carry.size() < data_start + 2) {
                    bool eof = false;
                    check::require(recv_more(fd, carry, remaining_ms(deadline), eof),
                                   "truncated chunked terminator");
                }
                carry.erase(0, data_start + 2);
                return resp;
            }
            const std::size_t need = data_start + static_cast<std::size_t>(chunk_len) + 2;
            while (carry.size() < need) {
                bool eof = false;
                check::require(recv_more(fd, carry, remaining_ms(deadline), eof),
                               "truncated chunked payload");
            }
            resp.body.append(carry.data() + data_start, static_cast<std::size_t>(chunk_len));
            carry.erase(0, need);
        }
    }

    const std::string_view cl_sv = resp.header("Content-Length");
    if (!cl_sv.empty()) {
        std::uint64_t cl = 0;
        const auto [ptr, ec] = std::from_chars(cl_sv.data(), cl_sv.data() + cl_sv.size(), cl, 10);
        check::require(ec == std::errc{} && ptr == cl_sv.data() + cl_sv.size(),
                       "invalid response Content-Length");
        while (carry.size() < cl) {
            bool eof = false;
            if (!recv_more(fd, carry, remaining_ms(deadline), eof)) break;
        }
        const std::size_t take = std::min<std::size_t>(carry.size(), static_cast<std::size_t>(cl));
        resp.body.assign(carry.data(), take);
        carry.erase(0, take);
        return resp;
    }

    for (;;) {
        bool eof = false;
        if (!recv_more(fd, carry, remaining_ms(deadline), eof)) break;
    }
    resp.body.swap(carry);
    return resp;
}

inline ClientResponse request(int port, std::string_view method, std::string_view target,
                              std::span<const Header> headers = {}, std::string_view body = {},
                              int timeout_ms = 5000) {
    OwnedSocket sock = OwnedSocket::connect(port, timeout_ms);
    const std::string wire = format_request(method, target, headers, body, false);
    check::require(send_all(sock.get(), wire, timeout_ms), "send_all failed");
    std::string carry;
    return read_response(sock.get(), carry, timeout_ms);
}

inline ClientResponse get(int port, std::string_view target, std::span<const Header> headers = {},
                          int timeout_ms = 5000) {
    return request(port, "GET", target, headers, {}, timeout_ms);
}

inline ClientResponse del(int port, std::string_view target, std::span<const Header> headers = {},
                          int timeout_ms = 5000) {
    return request(port, "DELETE", target, headers, {}, timeout_ms);
}

inline ClientResponse options(int port, std::string_view target,
                              std::span<const Header> headers = {}, int timeout_ms = 5000) {
    return request(port, "OPTIONS", target, headers, {}, timeout_ms);
}

inline ClientResponse post(int port, std::string_view target, std::string_view body,
                           std::string_view content_type = "application/json",
                           std::span<const Header> extra_headers = {}, int timeout_ms = 5000) {
    std::vector<Header> hdrs(extra_headers.begin(), extra_headers.end());
    if (!content_type.empty()) {
        hdrs.push_back(Header{"Content-Type", std::string(content_type)});
    }
    return request(port, "POST", target, hdrs, body, timeout_ms);
}

inline ClientResponse post_multipart(int port, std::string_view target,
                                     std::span<const MultipartPart> parts,
                                     std::span<const Header> extra_headers = {},
                                     int timeout_ms = 5000) {
    const auto [ct, body] = build_multipart(parts);
    return post(port, target, body, ct, extra_headers, timeout_ms);
}

inline std::string raw_exchange(int port, std::string_view wire_bytes,
                                bool shutdown_write_after_send = false, int timeout_ms = 3000) {
    OwnedSocket sock = OwnedSocket::connect(port, timeout_ms);
    (void)send_all(sock.get(), wire_bytes, timeout_ms);
    if (shutdown_write_after_send) sock.shutdown_write();
    return recv_all(sock.get(), timeout_ms);
}

class KeepAliveClient {
  public:
    explicit KeepAliveClient(int port, int timeout_ms = 5000)
        : sock_(OwnedSocket::connect(port, timeout_ms)) {}

    ClientResponse send_request(std::string_view method, std::string_view target,
                                std::span<const Header> headers = {}, std::string_view body = {},
                                int timeout_ms = 5000) {
        const std::string wire = format_request(method, target, headers, body, true);
        check::require(send_all(sock_.get(), wire, timeout_ms), "keep-alive send_all failed");
        return read_response(sock_.get(), carry_, timeout_ms);
    }

    void close() noexcept { sock_.close(); }
    void close_rst() noexcept { sock_.close_rst(); }

  private:
    OwnedSocket sock_;
    std::string carry_;
};

struct SseFrame {
    std::string event;
    std::string data;
    std::string comment;
};

class SseClient {
  public:
    static SseClient open(int port, std::string_view target, std::span<const Header> headers = {},
                          int timeout_ms = 5000) {
        SseClient client;
        client.sock_ = OwnedSocket::connect(port, timeout_ms);
        const std::string wire = format_request("GET", target, headers, {}, true);
        check::require(send_all(client.sock_.get(), wire, timeout_ms), "SSE send_all failed");
        const std::string head = recv_until(client.sock_.get(), "\r\n\r\n", timeout_ms, &client.wire_);
        check::require(head.ends_with("\r\n\r\n"), "incomplete SSE response head");
        client.head_ = parse_response_head(head);
        client.chunked_ = ascii_ieq(client.head_.header("Transfer-Encoding"), "chunked");
        return client;
    }

    const ClientResponse& response_head() const noexcept { return head_; }

    std::optional<SseFrame> next_frame(int timeout_ms = 5000) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            if (const std::size_t sep = decoded_.find("\n\n"); sep != std::string::npos) {
                const std::string block = decoded_.substr(0, sep);
                decoded_.erase(0, sep + 2);
                SseFrame frame;
                std::size_t pos = 0;
                while (pos < block.size()) {
                    const std::size_t nl = block.find('\n', pos);
                    std::string_view line =
                        nl == std::string::npos ? std::string_view(block).substr(pos)
                                                : std::string_view(block).substr(pos, nl - pos);
                    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
                    if (line.starts_with("event:")) {
                        frame.event = std::string(trim_ws(line.substr(6)));
                    } else if (line.starts_with("data:")) {
                        if (!frame.data.empty()) frame.data.push_back('\n');
                        frame.data += std::string(trim_ws(line.substr(5)));
                    } else if (line.starts_with(":")) {
                        frame.comment = std::string(trim_ws(line.substr(1)));
                    }
                    if (nl == std::string::npos) break;
                    pos = nl + 1;
                }
                return frame;
            }
            if (eof_) return std::nullopt;
            if (pump_decoded(remaining_ms(deadline))) continue;
            if (eof_) return std::nullopt;
            if (remaining_ms(deadline) <= 0) return std::nullopt;
        }
    }

    void close_rst() noexcept { sock_.close_rst(); }
    void shutdown_write() const noexcept { sock_.shutdown_write(); }
    void close() noexcept { sock_.close(); }

  private:
    bool pump_decoded(int timeout_ms) {
        if (!chunked_) {
            if (!wire_.empty()) {
                decoded_.append(wire_);
                wire_.clear();
                return true;
            }
            bool eof = false;
            const bool ok = recv_more(sock_.get(), decoded_, timeout_ms, eof);
            if (eof) eof_ = true;
            return ok;
        }
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const std::size_t line_end = wire_.find("\r\n");
            if (line_end != std::string::npos) {
                std::string_view size_sv(wire_.data(), line_end);
                if (const std::size_t semi = size_sv.find(';'); semi != std::string_view::npos) {
                    size_sv = size_sv.substr(0, semi);
                }
                size_sv = trim_ws(size_sv);
                std::uint64_t chunk_len = 0;
                const auto [ptr, ec] =
                    std::from_chars(size_sv.data(), size_sv.data() + size_sv.size(), chunk_len, 16);
                if (ec != std::errc{} || ptr != size_sv.data() + size_sv.size()) {
                    eof_ = true;
                    return false;
                }
                const std::size_t data_start = line_end + 2;
                if (chunk_len == 0) {
                    if (wire_.size() >= data_start + 2) {
                        wire_.erase(0, data_start + 2);
                        eof_ = true;
                        return false;
                    }
                } else {
                    const std::size_t need = data_start + static_cast<std::size_t>(chunk_len) + 2;
                    if (wire_.size() >= need) {
                        decoded_.append(wire_.data() + data_start, static_cast<std::size_t>(chunk_len));
                        wire_.erase(0, need);
                        return true;
                    }
                }
            }
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return false;
            bool eof = false;
            if (!recv_more(sock_.get(), wire_, rem, eof)) {
                if (eof) eof_ = true;
                return false;
            }
        }
    }

    OwnedSocket sock_;
    ClientResponse head_;
    std::string wire_;
    std::string decoded_;
    bool chunked_ = false;
    bool eof_ = false;
};

}  // namespace tela::serve_test
