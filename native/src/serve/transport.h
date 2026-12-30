#pragma once

#include "core/os_net.h"
#include "serve/reactor.h"
#include "serve/task_pool.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace tela::serve {

using seppia::os::NetEvent;
using seppia::os::NetEventMask;
using seppia::os::NetReactor;
using seppia::os::SignalWaiter;
using seppia::os::SocketHandle;
using seppia::os::accept_nonblock;
using seppia::os::close_socket;
using seppia::os::connect_tcp_ip;
using seppia::os::has_mask;
using seppia::os::k_invalid_socket;
using seppia::os::listen_tcp;
using seppia::os::recv_nonblock;
using seppia::os::send_nonblock;
using seppia::os::set_tcp_options;
using seppia::os::shutdown_socket_write;
using seppia::os::socket_peer_reset;
using seppia::os::wait_socket;

using seppia::serve::AsyncResponseHandle;
using seppia::serve::AsyncServer;
using seppia::serve::AsyncServerOptions;
using seppia::serve::HttpHeadParse;
using seppia::serve::HttpRequest;
using seppia::serve::HttpResponse;
using seppia::serve::HttpRoutes;
using seppia::serve::MoveOnlyTask;
using seppia::serve::OnDisconnect;
using seppia::serve::PumpStatus;
using seppia::serve::ResponseStream;
using seppia::serve::ServerStats;
using seppia::serve::SseStream;
using seppia::serve::TaskPool;
using seppia::serve::WriteBuf;
using seppia::serve::parse_http_request_head;
using seppia::serve::random_request_id;

constexpr unsigned char ascii_lower_byte(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

constexpr bool ascii_ieq(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower_byte(static_cast<unsigned char>(a[i])) !=
            ascii_lower_byte(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

constexpr bool ascii_istarts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && ascii_ieq(s.substr(0, prefix.size()), prefix);
}

class Clock {
  public:
    using SteadyPoint = std::chrono::steady_clock::time_point;

    Clock() noexcept = default;
    explicit Clock(std::int64_t initial_unix_s) noexcept
        : virtual_mode_(true),
          steady_offset_ns_(0),
          unix_epoch_s_(initial_unix_s) {}

    SteadyPoint steady_now() const noexcept {
        const std::int64_t offset_ns = steady_offset_ns_.load(std::memory_order_acquire);
        if (virtual_mode_) {
            return SteadyPoint{std::chrono::nanoseconds{offset_ns}};
        }
        return std::chrono::steady_clock::now() + std::chrono::nanoseconds{offset_ns};
    }

    std::int64_t unix_now() const noexcept {
        const std::int64_t offset_s =
            steady_offset_ns_.load(std::memory_order_acquire) / 1000000000LL;
        if (virtual_mode_) {
            return unix_epoch_s_ + offset_s;
        }
        const std::int64_t now_s = std::chrono::duration_cast<std::chrono::seconds>(
                                       std::chrono::system_clock::now().time_since_epoch())
                                       .count();
        return now_s + offset_s;
    }

    void advance_clock_for_test(std::chrono::nanoseconds delta) noexcept {  // dead-wiring-ok: test-hook
        steady_offset_ns_.fetch_add(delta.count(), std::memory_order_acq_rel);
    }

  private:
    bool virtual_mode_ = false;
    std::atomic<std::int64_t> steady_offset_ns_{0};
    const std::int64_t unix_epoch_s_ = 0;
};

}  // namespace tela::serve
