#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::os {

using SocketHandle = std::intptr_t;
inline constexpr SocketHandle k_invalid_socket = -1;

enum class NetEventMask : uint8_t {
    none = 0,
    readable = 1,
    writable = 2,
    hangup = 4,
    error = 8,
};

constexpr NetEventMask operator|(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr NetEventMask operator&(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr bool has_mask(NetEventMask value, NetEventMask bit) noexcept {
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(bit)) != 0;
}

struct NetEvent {
    SocketHandle fd = k_invalid_socket;
    uint64_t tag = 0;
    NetEventMask mask = NetEventMask::none;
};

struct ResolvedAddr {
    bool is_ipv6 = false;
    std::array<uint8_t, 16> bytes{};
    std::string literal;
};

SocketHandle listen_tcp(std::string_view host, int port, int backlog, int& bound_port_out);
SocketHandle accept_nonblock(SocketHandle listen_fd);
int64_t recv_nonblock(SocketHandle fd, std::span<std::byte> dst, bool& would_block);
int64_t send_nonblock(SocketHandle fd, std::span<const std::byte> src, bool& would_block);
void shutdown_socket_write(SocketHandle fd) noexcept;
void close_socket(SocketHandle fd) noexcept;
void set_tcp_options(SocketHandle fd, int keepalive_idle_s = 10, int keepalive_interval_s = 3,
                     int keepalive_probes = 3, int user_timeout_ms = 15000) noexcept;
std::optional<ResolvedAddr> parse_ip_literal(std::string_view text) noexcept;
std::vector<ResolvedAddr> resolve_host(std::string_view host, uint16_t port);
bool wait_socket(SocketHandle fd, bool want_read, bool want_write, int timeout_ms) noexcept;
bool socket_peer_reset(SocketHandle fd) noexcept;
SocketHandle connect_tcp_ip(std::string_view ip_literal, uint16_t port, int timeout_ms);
int recommended_reactor_shards() noexcept;  // dead-wiring-ok: public-api
std::string format_http_host_port(std::string_view host, int port);

namespace detail {

bool verify_loopback_peer_match(SocketHandle reader, SocketHandle writer) noexcept;

}  // namespace detail

class NetReactor {
  public:
    NetReactor();
    ~NetReactor() noexcept;

    NetReactor(const NetReactor&) = delete;
    NetReactor& operator=(const NetReactor&) = delete;
    NetReactor(NetReactor&& other) noexcept;
    NetReactor& operator=(NetReactor&& other) noexcept;

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask);
    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask);
    void remove(SocketHandle fd) noexcept;
    int wait(std::span<NetEvent> out, int timeout_ms);
    void wake() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class SignalWaiter {
  public:
    SignalWaiter();
    ~SignalWaiter() noexcept;

    SignalWaiter(const SignalWaiter&) = delete;
    SignalWaiter& operator=(const SignalWaiter&) = delete;
    SignalWaiter(SignalWaiter&& other) noexcept;
    SignalWaiter& operator=(SignalWaiter&& other) noexcept;

    bool wait(int timeout_ms) noexcept;
    bool is_signaled() const noexcept;
    void trigger() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::os
