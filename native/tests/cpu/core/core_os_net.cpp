#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "serve/transport.h"

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace os = seppia::os;
using check::require;
using tela::serve_test::OwnedSocket;
using tela::serve_test::close_socket_rst;

void test_invalid_socket_and_empty_reactor_poll() {
    os::shutdown_socket_write(os::k_invalid_socket);
    os::close_socket(os::k_invalid_socket);
    os::set_tcp_options(os::k_invalid_socket);
    std::array<std::byte, 8> buf{};
    bool would_block = false;
    require(os::recv_nonblock(os::k_invalid_socket, buf, would_block) == -1,
            "recv_nonblock(invalid) must return -1");
    require(os::send_nonblock(os::k_invalid_socket, buf, would_block) == -1,
            "send_nonblock(invalid) must return -1");

    os::NetReactor reactor;
    require(!reactor.add(os::k_invalid_socket, 1, os::NetEventMask::readable),
            "reactor.add(invalid) must return false");
    require(!reactor.modify(os::k_invalid_socket, 1, os::NetEventMask::readable),
            "reactor.modify(invalid) must return false");
    reactor.remove(os::k_invalid_socket);

    std::array<os::NetEvent, 4> evs{};
    require(reactor.wait(evs, 0) == 0, "empty reactor wait(0) must return 0");
    require(reactor.wait(evs, 10) == 0, "empty reactor wait(10ms) must return 0");

    reactor.wake();
    const auto t0 = std::chrono::steady_clock::now();
    require(reactor.wait(evs, 5000) == 0, "wakeup-only reactor wait must return 0");
    const auto dt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    require(dt_ms < 1000, "pre-waked reactor wait must return promptly");
}

void test_wake_storm_8_threads_x_1000() {
    os::NetReactor reactor;
    constexpr int k_wakers = 8;
    constexpr int k_wakes_per_thread = 1000;
    std::barrier gate(k_wakers + 1);
    std::atomic<int> wakers_done{0};
    std::atomic<int> wait_errors{0};
    std::atomic<int> wake_returns{0};

    std::thread poller([&] {
        std::array<os::NetEvent, 8> evs{};
        gate.arrive_and_wait();
        for (;;) {
            const int n = reactor.wait(evs, 5000);
            if (n < 0) {
                wait_errors.fetch_add(1, std::memory_order_acq_rel);
                break;
            }
            wake_returns.fetch_add(1, std::memory_order_relaxed);
            if (wakers_done.load(std::memory_order_acquire) == k_wakers) {
                const int drained = reactor.wait(evs, 0);
                if (drained < 0) wait_errors.fetch_add(1, std::memory_order_acq_rel);
                break;
            }
        }
    });

    std::vector<std::thread> wakers;
    wakers.reserve(k_wakers);
    for (int t = 0; t < k_wakers; ++t) {
        wakers.emplace_back([&] {
            gate.arrive_and_wait();
            for (int i = 0; i < k_wakes_per_thread; ++i) reactor.wake();
            if (wakers_done.fetch_add(1, std::memory_order_acq_rel) + 1 == k_wakers) {
                reactor.wake();
            }
        });
    }
    for (auto& w : wakers) w.join();
    poller.join();

    require(wait_errors.load(std::memory_order_acquire) == 0, "wake storm wait errors");
    require(wake_returns.load(std::memory_order_acquire) >= 1, "poller must wake at least once");

    std::array<os::NetEvent, 4> evs{};
    require(reactor.wait(evs, 10) == 0, "drained reactor after wake storm must stay quiet");
}

void test_concurrent_wake_vs_poll_no_lost_wakeup() {
    os::NetReactor reactor;
    constexpr int k_rounds = 100;
    std::atomic<int> round_ready{0};
    std::atomic<int> round_done{0};
    std::atomic<bool> lost{false};

    std::thread poller([&] {
        std::array<os::NetEvent, 4> evs{};
        for (int r = 1; r <= k_rounds; ++r) {
            round_ready.store(r, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            const int n = reactor.wait(evs, 3000);
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
            if (n < 0 || dt_ms >= 2500) {
                lost.store(true, std::memory_order_release);
                round_done.store(r, std::memory_order_release);
                break;
            }
            round_done.store(r, std::memory_order_release);
        }
    });

    std::thread waker([&] {
        for (int r = 1; r <= k_rounds; ++r) {
            while (round_ready.load(std::memory_order_acquire) < r) std::this_thread::yield();
            reactor.wake();
            if ((r & 1) == 0) reactor.wake();
            while (round_done.load(std::memory_order_acquire) < r) {
                if (lost.load(std::memory_order_acquire)) return;
                std::this_thread::yield();
            }
        }
    });

    poller.join();
    waker.join();
    require(!lost.load(std::memory_order_acquire), "concurrent wake vs poll lost a wakeup");
}

void test_add_modify_remove_and_close() {
    int port = 0;
    OwnedSocket listener(os::listen_tcp("127.0.0.1", 0, 64, port));
    require(static_cast<bool>(listener) && port > 0, "listen_tcp failed");
    os::set_tcp_options(listener.get());

    int dup_port = 0;
    const os::SocketHandle dup = os::listen_tcp("127.0.0.1", port, 64, dup_port);
    require(dup == os::k_invalid_socket, "duplicate bind on busy port must fail");

    os::NetReactor reactor;
    require(reactor.add(listener.get(), 100, os::NetEventMask::readable),
            "reactor.add(listener) failed");

    OwnedSocket client = OwnedSocket::connect(port, 3000);
    std::array<os::NetEvent, 8> evs{};
    const int accept_n = reactor.wait(evs, 3000);
    require(accept_n == 1 && evs[0].tag == 100 &&
                os::has_mask(evs[0].mask, os::NetEventMask::readable),
            "listener did not signal readable on incoming connect");

    OwnedSocket server(os::accept_nonblock(listener.get()));
    require(static_cast<bool>(server), "accept_nonblock failed");
    os::set_tcp_options(server.get());

    require(reactor.add(server.get(), 200, os::NetEventMask::readable),
            "reactor.add(server) failed");
    require(reactor.modify(server.get(), 200,
                           os::NetEventMask::readable | os::NetEventMask::writable),
            "reactor.modify(server, rw) failed");

    bool saw_writable = false;
    const int wn = reactor.wait(evs, 3000);
    for (int i = 0; i < wn; ++i) {
        if (evs[static_cast<std::size_t>(i)].tag == 200 &&
            os::has_mask(evs[static_cast<std::size_t>(i)].mask, os::NetEventMask::writable)) {
            saw_writable = true;
        }
    }
    require(saw_writable, "modified server socket did not signal writable");

    require(reactor.modify(server.get(), 200, os::NetEventMask::readable),
            "reactor.modify(server, r) failed");
    require(reactor.wait(evs, 10) == 0, "idle readable-only server socket should not fire");

    reactor.remove(server.get());
    reactor.remove(listener.get());
    server.close();
    client.close();
    listener.close();
    require(reactor.wait(evs, 10) == 0, "reactor after remove+close must stay quiet");
}

void test_half_close_fin_and_rst_write_after_rst() {
    int port = 0;
    OwnedSocket listener(os::listen_tcp("127.0.0.1", 0, 16, port));
    require(static_cast<bool>(listener) && port > 0, "listen_tcp failed");

    {
        OwnedSocket client = OwnedSocket::connect(port, 3000);
        require(os::wait_socket(listener.get(), true, false, 3000), "listener accept wait failed");
        OwnedSocket server(os::accept_nonblock(listener.get()));
        require(static_cast<bool>(server), "accept_nonblock failed");

        os::NetReactor reactor;
        require(reactor.add(server.get(), 77, os::NetEventMask::readable), "add server failed");

        client.shutdown_write();
        std::array<os::NetEvent, 4> evs{};
        const int n = reactor.wait(evs, 3000);
        require(n >= 1 && evs[0].tag == 77, "FIN must wake reactor");
        require(os::has_mask(evs[0].mask, os::NetEventMask::readable) ||
                    os::has_mask(evs[0].mask, os::NetEventMask::hangup),
                "FIN must report readable or hangup");

        std::array<std::byte, 16> tmp{};
        bool wb = false;
        require(os::recv_nonblock(server.get(), tmp, wb) == 0 && !wb,
                "half-close FIN recv must return 0");

        const std::string reply = "after-fin-reply";
        require(tela::serve_test::send_all(server.get(), reply, 3000),
                "server send after peer FIN must succeed");
        server.shutdown_write();
        require(tela::serve_test::recv_all(client.get(), 3000) == reply,
                "client must receive full reply after half-close FIN");

        reactor.remove(server.get());
    }

    {
        OwnedSocket client = OwnedSocket::connect(port, 3000);
        require(os::wait_socket(listener.get(), true, false, 3000), "listener accept wait failed");
        OwnedSocket server(os::accept_nonblock(listener.get()));
        require(static_cast<bool>(server), "accept_nonblock failed");

        os::NetReactor reactor;
        require(reactor.add(server.get(), 88, os::NetEventMask::readable), "add server failed");

        client.close_rst();

        std::array<os::NetEvent, 4> evs{};
        const int n = reactor.wait(evs, 3000);
        require(n >= 1 && evs[0].tag == 88, "peer RST must wake reactor");

        std::array<std::byte, 64> payload{};
        payload.fill(std::byte{0x41});
        bool saw_write_err = false;
        for (int attempt = 0; attempt < 64; ++attempt) {
            bool wb = false;
            const std::int64_t sent = os::send_nonblock(server.get(), payload, wb);
            if (sent < 0 && !wb) {
                saw_write_err = true;
                break;
            }
            if (os::socket_peer_reset(server.get())) {
                saw_write_err = true;
                break;
            }
            (void)os::wait_socket(server.get(), true, false, 5);
        }
        require(saw_write_err, "write-after-RST must fail cleanly without SIGPIPE");

        reactor.remove(server.get());
        server.close();
        require(reactor.wait(evs, 10) == 0,
                "removed+closed socket must not cause POLLNVAL spin");
    }

    close_socket_rst(os::k_invalid_socket);
}

void test_signal_waiter_barrier_trigger() {
    os::SignalWaiter sw;
    require(!sw.is_signaled(), "fresh SignalWaiter must not be signaled");
    require(!sw.wait(5), "unsignaled SignalWaiter wait(5ms) must return false");

    std::barrier gate(2);
    std::thread trig([&] {
        gate.arrive_and_wait();
        sw.trigger();
    });
    gate.arrive_and_wait();
    require(sw.wait(5000), "SignalWaiter must wake on trigger");
    require(sw.is_signaled(), "SignalWaiter must report signaled");
    trig.join();
}

}  // namespace

int main() {
    return check::run("core_os_net", [] {
        test_invalid_socket_and_empty_reactor_poll();
        test_wake_storm_8_threads_x_1000();
        test_concurrent_wake_vs_poll_no_lost_wakeup();
        test_add_modify_remove_and_close();
        test_half_close_fin_and_rst_write_after_rst();
        test_signal_waiter_barrier_trigger();
    });
}
