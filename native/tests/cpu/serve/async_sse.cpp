#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/sha256.h"
#include "serve/protocol.h"
#include "serve/transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::KeepAliveClient;
using tela::serve_test::OwnedSocket;
using tela::serve_test::SseClient;

#ifdef __linux__
std::size_t count_open_fds() {
    std::size_t count = 0;
    for (const auto& entry : fs::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}
#endif

std::array<std::uint8_t, 32> write_prng_file(const fs::path& path, std::size_t total_bytes) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    tela::Sha256 sha;
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    std::vector<std::uint8_t> chunk(std::size_t{64} << 10);
    std::size_t written = 0;
    while (written < total_bytes) {
        const std::size_t n = std::min(chunk.size(), total_bytes - written);
        for (std::size_t i = 0; i < n; ++i) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            chunk[i] = static_cast<std::uint8_t>((state * 0x2545F4914F6CDD1DULL) >> 56);
        }
        require(std::fwrite(chunk.data(), 1, n, fp) == n, "fwrite failed");
        sha.update(chunk.data(), n);
        written += n;
    }
    require(std::fclose(fp) == 0, "fclose failed");
    return sha.digest();
}

std::string read_seed_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "failed to open corpus seed: " + path.string());
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

void test_clock_real_and_virtual() {
    serve::Clock real_clock;
    const auto s0 = real_clock.steady_now();
    const std::int64_t u0 = real_clock.unix_now();
    real_clock.advance_clock_for_test(std::chrono::seconds(120));
    const auto s1 = real_clock.steady_now();
    const std::int64_t u1 = real_clock.unix_now();
    require(s1 - s0 >= std::chrono::seconds(120), "real clock steady advance failed");
    require(u1 >= u0 + 120, "real clock unix advance failed");

    serve::Clock vclock(1700000000LL);
    const auto vs0 = vclock.steady_now();
    require(vclock.unix_now() == 1700000000LL, "virtual clock initial unix mismatch");
    vclock.advance_clock_for_test(std::chrono::seconds(45));
    require(vclock.steady_now() - vs0 == std::chrono::seconds(45),
            "virtual clock steady delta mismatch");
    require(vclock.unix_now() == 1700000045LL, "virtual clock unix delta mismatch");
}

void test_http_fuzz_corpus_and_smuggling() {
    std::atomic<int> backend_calls{0};
    struct SmuggleRoutes final : serve::HttpRoutes {
        std::atomic<int>& calls;
        explicit SmuggleRoutes(std::atomic<int>& calls_in) : calls(calls_in) {}

        bool is_fast(const serve::HttpRequest& req) const noexcept override {
            return req.path == "/livez";
        }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override {
            serve::HttpResponse r;
            r.status = 200;
            r.body = R"({"alive":true})";
            return r;
        }
        void on_async(serve::HttpRequest, serve::AsyncResponseHandle handle) override {
            calls.fetch_add(1, std::memory_order_acq_rel);
            serve::HttpResponse r;
            r.status = 200;
            r.body = R"({"ok":true})";
            handle.send(std::move(r));
        }
    } routes{backend_calls};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.max_header_bytes = 512;
    opts.max_body_bytes = 1024;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    const fs::path http_dir = fs::path(TELA_FUZZ_CORPUS_DIR) / "http";
    require(fs::is_directory(http_dir), "missing http fuzz corpus dir");
    std::vector<fs::path> seeds;
    for (const auto& entry : fs::directory_iterator(http_dir)) {
        if (entry.is_regular_file()) seeds.push_back(entry.path());
    }
    std::sort(seeds.begin(), seeds.end());
    require(seeds.size() >= 8, "expected vendored seppia + tela http corpus seeds");

    for (const fs::path& seed : seeds) {
        if (seed.extension() == ".json") continue;
        const std::string raw = read_seed_bytes(seed);
        const serve::HttpHeadParse parsed =
            serve::parse_http_request_head(raw, opts.max_header_bytes, opts.max_body_bytes);
        if (seed.filename() != "malformed_multipart_unclosed.bin" &&
            seed.filename() != "malformed_chunked_bad_hex.bin") {
            require(parsed.status != serve::HttpHeadParse::Status::ok,
                    "malformed seed must not parse ok: " + seed.filename().string());
        }
        const int before = backend_calls.load(std::memory_order_acquire);
        const std::string resp = tela::serve_test::raw_exchange(port, raw, true, 2000);
        if (seed.filename() != "malformed_multipart_unclosed.bin") {
            require(backend_calls.load(std::memory_order_acquire) == before,
                    "malformed/smuggling seed must never reach backend: " +
                        seed.filename().string());
            if (!resp.empty()) {
                require(resp.starts_with("HTTP/1.1 400 ") || resp.starts_with("HTTP/1.1 411 "),
                        "unexpected status for seed " + seed.filename().string() + ": " +
                            resp.substr(0, 32));
            }
        }
    }

    const int before_explicit = backend_calls.load(std::memory_order_acquire);
    const std::array<std::pair<std::string_view, std::string_view>, 7> explicit_cases = {{
        {"POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n"
         "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n{}",
         "HTTP/1.1 400 "},
        {"POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n"
         "Content-Length: 4\r\nConnection: close\r\n\r\n{}",
         "HTTP/1.1 400 "},
        {"GET /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Fold: a\r\n b\r\n"
         "Connection: close\r\n\r\n",
         "HTTP/1.1 400 "},
        {"POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n{}",
         "HTTP/1.1 411 "},
        {"POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n"
         "Connection: close\r\n\r\nZZZZ\r\n{}\r\n0\r\n\r\n",
         "HTTP/1.1 400 "},
        {"POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nBadHeaderNoColon\r\n"
         "Content-Length: 2\r\nConnection: close\r\n\r\n{}",
         "HTTP/1.1 400 "},
        {"GET /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\r\n"
         "Host: evil.local\r\nConnection: close\r\n\r\n",
         "HTTP/1.1 400 "},
    }};
    for (const auto& [wire, expected_prefix] : explicit_cases) {
        const std::string resp = tela::serve_test::raw_exchange(port, wire, true, 3000);
        require(resp.starts_with(expected_prefix),
                "expected " + std::string(expected_prefix) + ", got: " + resp.substr(0, 48));
    }
    require(backend_calls.load(std::memory_order_acquire) == before_explicit,
            "smuggling requests must have backend_calls == 0");

    const ClientResponse livez = tela::serve_test::request(port, "GET", "/livez");
    require(livez.status == 200, "server must remain healthy after smuggling replay");
    srv.stop();
}

void test_file_body_stream_slow_consumers_and_nonblocking_livez() {
    check::TempDir tmp("tela_async_sse_16m");
    constexpr std::size_t k_file_bytes = std::size_t{16} << 20;
    const fs::path big_path = tmp.child("big_16m.bin");
    const std::array<std::uint8_t, 32> expected_sha = write_prng_file(big_path, k_file_bytes);

    const fs::path small_path = tmp.child("stalled.bin");
    const std::string small_payload(131072, 'S');
    check::write_text(small_path, small_payload);

    serve::TaskPool io_pool(4, "test_file_io");
    std::mutex pin_mu;
    std::condition_variable pin_cv;
    std::atomic<int> open_pins{0};

    std::mutex latch_mu;
    std::condition_variable latch_cv;
    bool io_entered = false;
    bool io_release = false;

    struct FileRoutes final : serve::HttpRoutes {
        const fs::path& big_path;
        const fs::path& small_path;
        serve::TaskPool& io_pool;
        std::mutex& pin_mu;
        std::condition_variable& pin_cv;
        std::atomic<int>& open_pins;
        std::mutex& latch_mu;
        std::condition_variable& latch_cv;
        bool& io_entered;
        bool& io_release;

        FileRoutes(const fs::path& bp, const fs::path& sp, serve::TaskPool& pool, std::mutex& pmu,
                   std::condition_variable& pcv, std::atomic<int>& pins, std::mutex& lmu,
                   std::condition_variable& lcv, bool& entered, bool& release)
            : big_path(bp),
              small_path(sp),
              io_pool(pool),
              pin_mu(pmu),
              pin_cv(pcv),
              open_pins(pins),
              latch_mu(lmu),
              latch_cv(lcv),
              io_entered(entered),
              io_release(release) {}

        bool is_fast(const serve::HttpRequest& req) const noexcept override {
            return req.path == "/livez";
        }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override {
            serve::HttpResponse r;
            r.status = 200;
            r.body = R"({"status":"ok","alive":true})";
            return r;
        }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            if (req.path == "/file") {
                tela::os::FileReader reader(big_path);
                const std::uint64_t sz = reader.size_bytes();
                open_pins.fetch_add(1, std::memory_order_acq_rel);
                serve::FileReadOps ops;
                ops.on_release = [this] {
                    {
                        std::lock_guard lk(pin_mu);
                        open_pins.fetch_sub(1, std::memory_order_acq_rel);
                    }
                    pin_cv.notify_all();
                };
                auto stream = std::make_shared<serve::FileBodyStream>(io_pool, std::move(reader),
                                                                      handle, std::move(ops));
                handle.start_stream(200, "application/octet-stream", sz, std::move(stream));
                return;
            }
            if (req.path == "/file-stalled") {
                tela::os::FileReader reader(small_path);
                const std::uint64_t sz = reader.size_bytes();
                open_pins.fetch_add(1, std::memory_order_acq_rel);
                serve::FileReadOps ops;
                ops.read_some = [this](tela::os::FileReader& f, std::span<std::byte> dst) {
                    {
                        std::unique_lock lk(latch_mu);
                        io_entered = true;
                        latch_cv.notify_all();
                        latch_cv.wait(lk, [&] { return io_release; });
                    }
                    return f.read_some(dst);
                };
                ops.on_release = [this] {
                    {
                        std::lock_guard lk(pin_mu);
                        open_pins.fetch_sub(1, std::memory_order_acq_rel);
                    }
                    pin_cv.notify_all();
                };
                auto stream = std::make_shared<serve::FileBodyStream>(io_pool, std::move(reader),
                                                                      handle, std::move(ops));
                handle.start_stream(200, "application/octet-stream", sz, std::move(stream));
                return;
            }
            serve::HttpResponse r;
            r.status = 404;
            r.body = "{}";
            handle.send(std::move(r));
        }
    } routes{big_path, small_path, io_pool,  pin_mu,     pin_cv,
             open_pins, latch_mu,  latch_cv, io_entered, io_release};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.write_ring_bytes = 65536;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    {
        constexpr int k_consumers = 4;
        const std::size_t max_allowed_bytes =
            opts.write_ring_bytes * k_consumers + (std::size_t{256} << 10);

        {
            std::vector<OwnedSocket> stalled_socks;
            stalled_socks.reserve(k_consumers);
            for (int i = 0; i < k_consumers; ++i) {
                OwnedSocket s = OwnedSocket::connect(port, 5000);
                s.set_rcvbuf(8192);
                const std::string req =
                    tela::serve_test::format_request("GET", "/file", {}, {}, false);
                require(tela::serve_test::send_all(s.get(), req, 5000),
                        "send stalled GET /file failed");
                stalled_socks.push_back(std::move(s));
            }
            for (int i = 0; i < k_consumers; ++i) {
                std::string carry;
                const std::string head = tela::serve_test::recv_until(
                    stalled_socks[static_cast<std::size_t>(i)].get(), "\r\n\r\n", 5000, &carry);
                const ClientResponse parsed = tela::serve_test::parse_response_head(head);
                require(parsed.status == 200, "stalled GET /file expected 200");
                require(parsed.header("Content-Length") == std::to_string(k_file_bytes),
                        "stalled GET /file exact Content-Length mismatch");
                require(!parsed.has_header("Transfer-Encoding"),
                        "fixed-length file stream must not set Transfer-Encoding");
            }

            const auto stall_deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(3);
            std::size_t stalled_conn_bytes = 0;
            while (std::chrono::steady_clock::now() < stall_deadline) {
                const serve::ServerStats st = srv.stats();
                if (st.active_connections >= k_consumers && st.conn_bytes_allocated > 0) {
                    stalled_conn_bytes = st.conn_bytes_allocated;
                    break;
                }
                const ClientResponse probe = tela::serve_test::request(port, "GET", "/livez");
                require(probe.status == 200, "GET /livez failed while 4 consumers stalled");
            }
            require(stalled_conn_bytes > 0 && stalled_conn_bytes <= max_allowed_bytes,
                    "stalled 4x16MiB conn_bytes_allocated out of bounds: " +
                        std::to_string(stalled_conn_bytes) + " (max " +
                        std::to_string(max_allowed_bytes) + ")");

            for (auto& s : stalled_socks) s.close_rst();
            stalled_socks.clear();
            std::unique_lock lk(pin_mu);
            require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                        return open_pins.load(std::memory_order_acquire) == 0;
                    }),
                    "open_pins did not return to 0 after closing 4 stalled consumers");
        }

        std::vector<OwnedSocket> socks;
        std::vector<std::string> carries(k_consumers);
        std::vector<tela::Sha256> hashes(k_consumers);
        std::vector<std::size_t> got_bytes(k_consumers, 0);
        socks.reserve(k_consumers);

        for (int i = 0; i < k_consumers; ++i) {
            OwnedSocket s = OwnedSocket::connect(port, 5000);
            const std::string req = tela::serve_test::format_request("GET", "/file", {}, {}, false);
            require(tela::serve_test::send_all(s.get(), req, 5000), "send GET /file failed");
            socks.push_back(std::move(s));
        }

        for (int i = 0; i < k_consumers; ++i) {
            const std::string head =
                tela::serve_test::recv_until(socks[static_cast<std::size_t>(i)].get(), "\r\n\r\n",
                                             5000, &carries[static_cast<std::size_t>(i)]);
            const ClientResponse parsed = tela::serve_test::parse_response_head(head);
            require(parsed.status == 200, "GET /file expected 200");
            require(parsed.header("Content-Length") == std::to_string(k_file_bytes),
                    "GET /file exact Content-Length mismatch");
            require(!parsed.has_header("Transfer-Encoding"),
                    "fixed-length file stream must not set Transfer-Encoding");
            if (!carries[static_cast<std::size_t>(i)].empty()) {
                const auto& c = carries[static_cast<std::size_t>(i)];
                hashes[static_cast<std::size_t>(i)].update(c.data(), c.size());
                got_bytes[static_cast<std::size_t>(i)] += c.size();
                carries[static_cast<std::size_t>(i)].clear();
            }
        }

        serve::NetReactor client_reactor;
        for (int i = 0; i < k_consumers; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            require(client_reactor.add(socks[idx].get(), static_cast<std::uint64_t>(i),
                                       serve::NetEventMask::readable),
                    "client_reactor.add failed");
        }

        std::size_t peak_conn_bytes = 0;
        std::array<std::byte, 16384> buf{};
        std::array<serve::NetEvent, 8> evs{};
        int remaining = k_consumers;
        std::vector<bool> done(k_consumers, false);
        int rounds = 0;
        while (remaining > 0) {
            bool any_progress = false;
            for (int i = 0; i < k_consumers; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                if (done[idx]) continue;
                bool wb = false;
                const std::int64_t n = serve::recv_nonblock(socks[idx].get(), buf, wb);
                if (n > 0) {
                    hashes[idx].update(buf.data(), static_cast<std::size_t>(n));
                    got_bytes[idx] += static_cast<std::size_t>(n);
                    any_progress = true;
                } else if (n == 0 || !wb) {
                    client_reactor.remove(socks[idx].get());
                    done[idx] = true;
                    --remaining;
                    any_progress = true;
                }
            }
            if ((++rounds & 63) == 0) {
                const std::size_t cur = srv.stats().conn_bytes_allocated;
                peak_conn_bytes = std::max(peak_conn_bytes, cur);
                require(cur <= max_allowed_bytes,
                        "conn_bytes_allocated exceeded ring bound: " + std::to_string(cur) +
                            " > " + std::to_string(max_allowed_bytes));
            }
            if (remaining > 0 && !any_progress) {
                const int n_ev = client_reactor.wait(evs, 5000);
                require(n_ev > 0, "slow consumer stalled waiting for file data");
            }
        }
        require(peak_conn_bytes <= max_allowed_bytes, "peak conn_bytes_allocated exceeded bound");
        for (int i = 0; i < k_consumers; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            require(got_bytes[idx] == k_file_bytes,
                    "consumer byte count mismatch: " + std::to_string(got_bytes[idx]));
            require(hashes[idx].digest() == expected_sha, "consumer SHA-256 mismatch");
        }
        std::unique_lock lk(pin_mu);
        require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return open_pins.load(std::memory_order_acquire) == 0;
                }),
                "open_pins did not return to 0 after 16 MiB transfers");
    }

    {
        OwnedSocket stalled = OwnedSocket::connect(port, 5000);
        const std::string req =
            tela::serve_test::format_request("GET", "/file-stalled", {}, {}, false);
        require(tela::serve_test::send_all(stalled.get(), req, 5000), "send stalled failed");

        {
            std::unique_lock lk(latch_mu);
            require(latch_cv.wait_for(lk, std::chrono::seconds(5), [&] { return io_entered; }),
                    "stalled I/O read never entered");
        }

        KeepAliveClient ka(port, 5000);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; ++i) {
            const ClientResponse r = ka.send_request("GET", "/livez");
            require(r.status == 200, "GET /livez failed while I/O stalled");
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                  t0)
                .count();
        require(elapsed_ms < 20,
                "50x GET /livez while I/O stalled took " + std::to_string(elapsed_ms) + " ms");
        ka.close();

        {
            std::lock_guard lk(latch_mu);
            io_release = true;
        }
        latch_cv.notify_all();

        std::string carry;
        const ClientResponse got = tela::serve_test::read_response(stalled.get(), carry, 5000);
        require(got.status == 200 && got.body == small_payload, "stalled file download mismatch");
        std::unique_lock lk(pin_mu);
        require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return open_pins.load(std::memory_order_acquire) == 0;
                }),
                "open_pins did not drain after stalled download");
    }

    srv.stop();
    io_pool.stop();
}

void test_file_stream_rst_while_io_stalled() {
    check::TempDir tmp("tela_rst_stalled");
    const fs::path file_path = tmp.child("ephemeral_video.bin");
    check::write_text(file_path, std::string(131072, 'R'));

    serve::TaskPool io_pool(2, "test_rst_io");
    std::mutex latch_mu;
    std::condition_variable latch_cv;
    bool io_entered = false;
    bool io_release = false;

    std::mutex rel_mu;
    std::condition_variable rel_cv;
    std::atomic<int> open_pins{0};
    std::atomic<int> seq{0};
    std::atomic<int> file_closed_seq{0};
    std::atomic<int> release_seq{0};
    std::atomic<bool> unlink_ok{false};

    struct RstRoutes final : serve::HttpRoutes {
        const fs::path& path;
        serve::TaskPool& io_pool;
        std::mutex& latch_mu;
        std::condition_variable& latch_cv;
        bool& io_entered;
        bool& io_release;
        std::mutex& rel_mu;
        std::condition_variable& rel_cv;
        std::atomic<int>& open_pins;
        std::atomic<int>& seq;
        std::atomic<int>& file_closed_seq;
        std::atomic<int>& release_seq;
        std::atomic<bool>& unlink_ok;

        RstRoutes(const fs::path& p, serve::TaskPool& pool, std::mutex& lmu,
                  std::condition_variable& lcv, bool& ent, bool& rel, std::mutex& rmu,
                  std::condition_variable& rcv, std::atomic<int>& pins, std::atomic<int>& s,
                  std::atomic<int>& fcs, std::atomic<int>& rs, std::atomic<bool>& uok)
            : path(p),
              io_pool(pool),
              latch_mu(lmu),
              latch_cv(lcv),
              io_entered(ent),
              io_release(rel),
              rel_mu(rmu),
              rel_cv(rcv),
              open_pins(pins),
              seq(s),
              file_closed_seq(fcs),
              release_seq(rs),
              unlink_ok(uok) {}

        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        void on_async(serve::HttpRequest, serve::AsyncResponseHandle handle) override {
            tela::os::FileReader reader(path);
            const std::uint64_t sz = reader.size_bytes();
            open_pins.fetch_add(1, std::memory_order_acq_rel);
            serve::FileReadOps ops;
            ops.read_some = [this](tela::os::FileReader& f, std::span<std::byte> dst) {
                {
                    std::unique_lock lk(latch_mu);
                    io_entered = true;
                    latch_cv.notify_all();
                    latch_cv.wait(lk, [&] { return io_release; });
                }
                return f.read_some(dst);
            };
            ops.on_file_closed = [this] {
                file_closed_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                      std::memory_order_release);
            };
            ops.on_release = [this] {
                release_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                  std::memory_order_release);
                std::error_code ec;
                const bool removed = fs::remove(path, ec);
                unlink_ok.store(removed && !ec, std::memory_order_release);
                {
                    std::lock_guard lk(rel_mu);
                    open_pins.fetch_sub(1, std::memory_order_acq_rel);
                }
                rel_cv.notify_all();
            };
            auto stream = std::make_shared<serve::FileBodyStream>(io_pool, std::move(reader),
                                                                  handle, std::move(ops));
            handle.start_stream(200, "application/octet-stream", sz, std::move(stream));
        }
    } routes{file_path, io_pool,  latch_mu,  latch_cv,        io_entered, io_release, rel_mu,
             rel_cv,    open_pins, seq,      file_closed_seq, release_seq, unlink_ok};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    OwnedSocket sock = OwnedSocket::connect(port, 5000);
    require(tela::serve_test::send_all(
                sock.get(), tela::serve_test::format_request("GET", "/video", {}, {}, false), 5000),
            "send GET /video failed");
    const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
    require(head.starts_with("HTTP/1.1 200 OK\r\n"), "expected 200 response head");
    {
        std::unique_lock lk(latch_mu);
        require(latch_cv.wait_for(lk, std::chrono::seconds(5), [&] { return io_entered; }),
                "I/O read latch not reached");
    }

    const auto t_rst = std::chrono::steady_clock::now();
    sock.close_rst();
    while (srv.stats().active_connections > 0) {
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t_rst)
                               .count();
        require(dt_ms < 5000, "reactor did not close connection on RST");
        std::this_thread::yield();
    }
    const auto close_us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - t_rst)
                              .count();
    require(close_us < 5000,
            "reactor close on RST while I/O stalled took " + std::to_string(close_us) + " us");

    require(open_pins.load(std::memory_order_acquire) == 1,
            "FileReadState must remain pinned while in-flight I/O holds shared_ptr");
    {
        std::lock_guard lk(latch_mu);
        io_release = true;
    }
    latch_cv.notify_all();

    {
        std::unique_lock lk(rel_mu);
        require(rel_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return open_pins.load(std::memory_order_acquire) == 0;
                }),
                "on_release did not fire after latch release");
    }

    const int closed_ord = file_closed_seq.load(std::memory_order_acquire);
    const int rel_ord = release_seq.load(std::memory_order_acquire);
    require(closed_ord > 0 && rel_ord > closed_ord,
            "FileReadState must close file_ before invoking on_release");
    require(unlink_ok.load(std::memory_order_acquire) && !fs::exists(file_path),
            "deferred unlink inside on_release must leave 0 leaked files");

    srv.stop();
    io_pool.stop();
}

void test_file_stream_mid_download_rst_fin_truncation_and_boundaries() {
    check::TempDir tmp("tela_mid_rst_fin");
    constexpr std::size_t k_ring = 16384;
    const fs::path big_path = tmp.child("mid_1m.bin");
    (void)write_prng_file(big_path, std::size_t{1} << 20);

    const fs::path trunc_path = tmp.child("trunc_1k.bin");
    check::write_text(trunc_path, std::string(1024, 'T'));

    const std::array<std::size_t, 4> boundary_sizes = {0u, k_ring - 1u, k_ring, k_ring + 1u};
    std::array<fs::path, 4> boundary_paths;
    std::array<std::string, 4> boundary_data;
    for (std::size_t i = 0; i < boundary_sizes.size(); ++i) {
        boundary_paths[i] = tmp.child("bound_" + std::to_string(i) + ".bin");
        boundary_data[i].resize(boundary_sizes[i]);
        for (std::size_t k = 0; k < boundary_sizes[i]; ++k) {
            boundary_data[i][k] = static_cast<char>((k * 73u + i * 19u) & 0x7Fu);
        }
        check::write_text(boundary_paths[i], boundary_data[i]);
    }

    serve::TaskPool io_pool(2, "test_cycle_io");
    std::mutex pin_mu;
    std::condition_variable pin_cv;
    std::atomic<int> open_pins{0};
    std::atomic<int> total_releases{0};

    struct CycleRoutes final : serve::HttpRoutes {
        const fs::path& big_path;
        const fs::path& trunc_path;
        const std::array<fs::path, 4>& boundary_paths;
        serve::TaskPool& io_pool;
        std::mutex& pin_mu;
        std::condition_variable& pin_cv;
        std::atomic<int>& open_pins;
        std::atomic<int>& total_releases;

        CycleRoutes(const fs::path& bp, const fs::path& tp, const std::array<fs::path, 4>& bounds,
                    serve::TaskPool& pool, std::mutex& pmu, std::condition_variable& pcv,
                    std::atomic<int>& pins, std::atomic<int>& rels)
            : big_path(bp),
              trunc_path(tp),
              boundary_paths(bounds),
              io_pool(pool),
              pin_mu(pmu),
              pin_cv(pcv),
              open_pins(pins),
              total_releases(rels) {}

        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            auto launch_file = [&](const fs::path& p, std::uint64_t advertised_len) {
                tela::os::FileReader reader(p);
                open_pins.fetch_add(1, std::memory_order_acq_rel);
                serve::FileReadOps ops;
                ops.on_release = [this] {
                    {
                        std::lock_guard lk(pin_mu);
                        open_pins.fetch_sub(1, std::memory_order_acq_rel);
                        total_releases.fetch_add(1, std::memory_order_acq_rel);
                    }
                    pin_cv.notify_all();
                };
                auto stream = std::make_shared<serve::FileBodyStream>(io_pool, std::move(reader),
                                                                      handle, std::move(ops));
                handle.start_stream(200, "application/octet-stream", advertised_len,
                                    std::move(stream));
            };
            if (req.path == "/big") {
                launch_file(big_path, std::uint64_t{1} << 20);
                return;
            }
            if (req.path == "/trunc") {
                launch_file(trunc_path, 4096u);
                return;
            }
            for (std::size_t i = 0; i < boundary_paths.size(); ++i) {
                if (req.path == "/bound/" + std::to_string(i)) {
                    tela::os::FileReader r(boundary_paths[i]);
                    const std::uint64_t sz = r.size_bytes();
                    r.close();
                    launch_file(boundary_paths[i], sz);
                    return;
                }
            }
            serve::HttpResponse r;
            r.status = 404;
            r.body = "{}";
            handle.send(std::move(r));
        }
    } routes{big_path, trunc_path, boundary_paths, io_pool,
             pin_mu,   pin_cv,     open_pins,      total_releases};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.write_ring_bytes = k_ring;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

#ifdef __linux__
    const std::size_t fd_before = count_open_fds();
#endif
    constexpr int k_cycles = 50;
    for (int i = 0; i < k_cycles; ++i) {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        sock.set_rcvbuf(4096);
        require(tela::serve_test::send_all(
                    sock.get(), tela::serve_test::format_request("GET", "/big", {}, {}, false), 5000),
                "send /big failed");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 200 OK\r\n"), "mid-download expected 200");
        if ((i & 1) == 0) {
            sock.close_rst();
        } else {
            sock.shutdown_write();
            sock.close();
        }
        std::unique_lock lk(pin_mu);
        require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return total_releases.load(std::memory_order_acquire) >= i + 1;
                }),
                "mid-download cycle release missed at i=" + std::to_string(i));
    }
    require(total_releases.load(std::memory_order_acquire) == k_cycles, "expected 50/50 releases");
    require(open_pins.load(std::memory_order_acquire) == 0, "expected 0 open_pins after 50 cycles");
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (srv.stats().active_connections > 0) {
        require(std::chrono::steady_clock::now() < drain_deadline,
                "active_connections did not drain to 0 after 50 RST/FIN cycles");
        std::this_thread::yield();
    }
#ifdef __linux__
    const std::size_t fd_after = count_open_fds();
    require(fd_after <= fd_before + 1u,
            "FD leak across 50 RST/FIN cycles: before=" + std::to_string(fd_before) +
                " after=" + std::to_string(fd_after));
#endif

    {
        const std::string raw = tela::serve_test::raw_exchange(
            port, tela::serve_test::format_request("GET", "/trunc", {}, {}, true), false, 5000);
        const std::size_t sep = raw.find("\r\n\r\n");
        require(sep != std::string::npos, "truncated response missing headers");
        require(raw.find("Content-Length: 4096\r\n") != std::string::npos,
                "truncated response expected Content-Length: 4096");
        require(raw.substr(sep + 4).size() == 1024u, "truncated response body length mismatch");
        std::unique_lock lk(pin_mu);
        require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return open_pins.load(std::memory_order_acquire) == 0;
                }),
                "open_pins non-zero after truncated close");
    }

    {
        KeepAliveClient ka(port, 5000);
        for (std::size_t i = 0; i < boundary_sizes.size(); ++i) {
            const ClientResponse resp = ka.send_request("GET", "/bound/" + std::to_string(i));
            require(resp.status == 200, "boundary size status mismatch");
            require(resp.header("Content-Length") == std::to_string(boundary_sizes[i]),
                    "boundary Content-Length mismatch");
            require(resp.body == boundary_data[i], "boundary payload mismatch");
        }
        ka.close();
        std::unique_lock lk(pin_mu);
        require(pin_cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return open_pins.load(std::memory_order_acquire) == 0;
                }),
                "open_pins non-zero after boundary transfers");
    }

    srv.stop();
    io_pool.stop();
}

void test_per_route_max_body_bytes_cl_and_chunked() {
    constexpr std::size_t k_control_cap = std::size_t{64} << 10;
    constexpr std::size_t k_upload_cap = std::size_t{256} << 10;

    std::atomic<int> backend_calls{0};
    std::atomic<int> reject_413{0};

    struct CapRoutes final : serve::HttpRoutes {
        std::atomic<int>& calls;
        std::atomic<int>& rej_413;
        CapRoutes(std::atomic<int>& c, std::atomic<int>& r) : calls(c), rej_413(r) {}

        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        std::size_t max_body_bytes(const serve::HttpRequest& head) const noexcept override {
            if (head.path == "/control") return k_control_cap;
            return 0;
        }
        void on_reject(int status) noexcept override {
            if (status == 413) rej_413.fetch_add(1, std::memory_order_acq_rel);
        }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            calls.fetch_add(1, std::memory_order_acq_rel);
            serve::HttpResponse r;
            r.status = 200;
            r.body = std::to_string(req.body.size());
            handle.send(std::move(r));
        }
    } routes{backend_calls, reject_413};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.max_body_bytes = k_upload_cap;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    {
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/control", {}, std::string(k_control_cap, 'a'));
        require(r.status == 200 && r.body == std::to_string(k_control_cap),
                "control exact 64 KiB CL must succeed");
        require(backend_calls.load(std::memory_order_acquire) == 1, "expected 1 call");
    }

    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        const std::string wire =
            "POST /control HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nContent-Length: " +
            std::to_string(k_control_cap + 1u) + "\r\nConnection: close\r\n\r\n";
        require(tela::serve_test::send_all(sock.get(), wire, 5000), "send oversized control CL");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized control CL must early-413");
        require(head.find("100 Continue") == std::string::npos, "must not send 100 Continue");
        require(backend_calls.load(std::memory_order_acquire) == 1, "413 must not call backend");
    }

    {
        const std::string piece(4096, 'c');
        std::vector<std::string_view> chunks(16, piece);
        const std::string wire =
            tela::serve_test::format_chunked_request("POST", "/control", chunks);
        const std::string raw = tela::serve_test::raw_exchange(port, wire, false, 5000);
        require(raw.starts_with("HTTP/1.1 200 OK\r\n"), "control exact 64 KiB chunked must succeed");
        require(backend_calls.load(std::memory_order_acquire) == 2, "expected 2 calls");
    }

    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        require(tela::serve_test::send_all(
                    sock.get(),
                    "POST /control HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                    5000),
                "send chunked head");
        const std::string piece(4096, 'd');
        for (int i = 0; i < 16; ++i) {
            require(tela::serve_test::send_all(sock.get(), "1000\r\n" + piece + "\r\n", 5000),
                    "send chunk");
        }
        require(tela::serve_test::send_all(sock.get(), "1\r\n", 5000), "send overflow chunk len");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized control chunked must early-413");
        require(backend_calls.load(std::memory_order_acquire) == 2, "413 must not call backend");
    }

    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        const std::string wire =
            "POST /upload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(k_upload_cap + 1u) + "\r\nConnection: close\r\n\r\n";
        require(tela::serve_test::send_all(sock.get(), wire, 5000), "send oversized upload CL");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized upload CL must early-413");
    }

    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        require(tela::serve_test::send_all(
                    sock.get(),
                    "POST /upload HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                    5000),
                "send upload chunked head");
        require(tela::serve_test::send_all(sock.get(), "40001\r\n", 5000),
                "send oversized upload chunk len");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized upload chunked must early-413");
        require(backend_calls.load(std::memory_order_acquire) == 2, "413 must not call backend");
        require(reject_413.load(std::memory_order_acquire) == 4, "expected 4 early-413 rejections");
    }

    srv.stop();
}

void test_128_concurrent_sse_listeners_rst_and_fast_stop() {
    struct EventHub {
        struct Stream final : serve::ResponseStream {
            EventHub& hub;
            serve::AsyncResponseHandle handle;
            std::mutex mu;
            std::deque<std::string> pending;
            bool closed = false;

            Stream(EventHub& h, serve::AsyncResponseHandle handle_in)
                : hub(h), handle(std::move(handle_in)) {
                pending.push_back("event: open\ndata: hello\n\n");
            }

            void push(std::string frame) {
                bool should_wake = false;
                {
                    std::lock_guard lk(mu);
                    if (!closed) {
                        pending.push_back(std::move(frame));
                        should_wake = true;
                    }
                }
                if (should_wake) handle.wake_stream();
            }

            serve::PumpStatus pump(std::string& out, std::size_t) override {
                std::lock_guard lk(mu);
                if (closed) return serve::PumpStatus::abort_close;
                if (pending.empty()) return serve::PumpStatus::wait;
                out += pending.front();
                pending.pop_front();
                return pending.empty() ? serve::PumpStatus::wait : serve::PumpStatus::more;
            }

            void on_close() noexcept override {
                {
                    std::lock_guard lk(mu);
                    if (closed) return;
                    closed = true;
                    pending.clear();
                }
                hub.mark_closed(this);
            }
        };

        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::weak_ptr<Stream>> streams;
        int active = 0;
        int disconnects = 0;

        void attach(const std::shared_ptr<Stream>& s) {
            {
                std::lock_guard lk(mu);
                streams.push_back(s);
                ++active;
            }
            cv.notify_all();
        }

        void mark_closed(Stream*) noexcept {
            {
                std::lock_guard lk(mu);
                --active;
                ++disconnects;
            }
            cv.notify_all();
        }

        void broadcast(std::string_view frame) {
            std::vector<std::shared_ptr<Stream>> live;
            {
                std::lock_guard lk(mu);
                for (const auto& w : streams) {
                    if (auto s = w.lock()) live.push_back(std::move(s));
                }
            }
            for (const auto& s : live) s->push(std::string(frame));
        }
    } hub;

    struct SseRoutes final : serve::HttpRoutes {
        EventHub& hub;
        explicit SseRoutes(EventHub& h) : hub(h) {}

        bool is_fast(const serve::HttpRequest& req) const noexcept override {
            return req.path == "/livez";
        }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override {
            serve::HttpResponse r;
            r.status = 200;
            r.body = R"({"alive":true})";
            return r;
        }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            if (req.path == "/events") {
                auto stream = std::make_shared<EventHub::Stream>(hub, handle);
                hub.attach(stream);
                handle.start_stream(200, "text/event-stream", std::nullopt, std::move(stream),
                                    {{"Cache-Control", "no-cache"}});
                return;
            }
            serve::HttpResponse r;
            r.status = 404;
            r.body = "{}";
            handle.send(std::move(r));
        }
    } routes{hub};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.max_connections = 256;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    constexpr int k_total = 128;
    constexpr int k_rst = 40;
    std::vector<SseClient> clients;
    clients.reserve(k_total);
    for (int i = 0; i < k_total; ++i) {
        SseClient c = SseClient::open(port, "/events", {}, 5000);
        require(c.response_head().status == 200, "SSE open expected 200");
        const auto frame = c.next_frame(5000);
        require(frame.has_value() && frame->event == "open" && frame->data == "hello",
                "SSE initial frame mismatch");
        clients.push_back(std::move(c));
    }

    {
        std::unique_lock lk(hub.mu);
        require(hub.cv.wait_for(lk, std::chrono::seconds(5), [&] { return hub.active == k_total; }),
                "expected 128 active SSE streams");
    }

    for (int i = 0; i < k_rst; ++i) clients[static_cast<std::size_t>(i)].close_rst();

    {
        std::unique_lock lk(hub.mu);
        require(hub.cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return hub.disconnects == k_rst && hub.active == k_total - k_rst;
                }),
                "expected 40 RST disconnects and 88 active streams");
    }

    hub.broadcast("event: tick\ndata: 42\n\n");
    for (int i = k_rst; i < k_total; ++i) {
        const auto frame = clients[static_cast<std::size_t>(i)].next_frame(5000);
        require(frame.has_value() && frame->event == "tick" && frame->data == "42",
                "remaining SSE listener missed broadcast frame");
    }

    const ClientResponse livez = tela::serve_test::request(port, "GET", "/livez");
    require(livez.status == 200, "GET /livez must remain responsive under 88 SSE streams");

    const auto t_stop = std::chrono::steady_clock::now();
    srv.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t_stop)
                             .count();
    require(stop_ms < 5000, "server.stop() took " + std::to_string(stop_ms) + " ms");

    {
        std::unique_lock lk(hub.mu);
        require(hub.active == 0 && hub.disconnects == k_total,
                "expected 0 leaked SSE streams after stop");
    }
    clients.clear();
}

}  // namespace

int main() {
    return check::run("serve_async_sse", [] {
        test_clock_real_and_virtual();
        test_http_fuzz_corpus_and_smuggling();
        test_file_body_stream_slow_consumers_and_nonblocking_livez();
        test_file_stream_rst_while_io_stalled();
        test_file_stream_mid_download_rst_fin_truncation_and_boundaries();
        test_per_route_max_body_bytes_cl_and_chunked();
        test_128_concurrent_sse_listeners_rst_and_fast_stop();
    });
}
