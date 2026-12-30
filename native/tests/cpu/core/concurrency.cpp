#include "common/test_support.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file_cuda.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/av_latent.h"
#include "models/h3/stages.h"
#include "tela/engine.h"
#include "preview.h"
#include "serve.h"
#include "serve/http.h"
#include "serve_cuda.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <algorithm>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

#ifdef _WIN32
using TestSocket = SOCKET;
constexpr TestSocket k_invalid_sock = INVALID_SOCKET;
void close_sock(TestSocket s) noexcept { if (s != k_invalid_sock) ::closesocket(s); }
void set_sock_timeout_s(TestSocket s, int opt, int sec) {
  const DWORD ms = static_cast<DWORD>(sec) * 1000u;
  ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&ms), sizeof(ms));
}
bool sock_eintr() noexcept { return ::WSAGetLastError() == WSAEINTR; }
std::ptrdiff_t sock_send(TestSocket s, const char* p, std::size_t n) {
  return ::send(s, p, int(std::min<std::size_t>(n, 1u << 20)), 0);
}
std::ptrdiff_t sock_recv(TestSocket s, char* p, std::size_t n) { return ::recv(s, p, int(n), 0); }
#else
using TestSocket = int;
constexpr TestSocket k_invalid_sock = -1;
void close_sock(TestSocket s) noexcept { if (s >= 0) ::close(s); }
void set_sock_timeout_s(TestSocket s, int opt, int sec) {
  timeval tv{.tv_sec = sec, .tv_usec = 0};
  ::setsockopt(s, SOL_SOCKET, opt, &tv, sizeof(tv));
}
bool sock_eintr() noexcept { return errno == EINTR; }
std::ptrdiff_t sock_send(TestSocket s, const char* p, std::size_t n) { return ::send(s, p, n, MSG_NOSIGNAL); }
std::ptrdiff_t sock_recv(TestSocket s, char* p, std::size_t n) { return ::recv(s, p, n, 0); }
#endif

struct RawHttpReply {
  int status = 0;
  std::string head;
  std::string body;
};

bool send_all(TestSocket fd, const char* p, std::size_t left) noexcept {
  while (left > 0) {
    const std::ptrdiff_t n = sock_send(fd, p, left);
    if (n < 0 && sock_eintr()) continue;
    if (n <= 0) return false;
    p += n;
    left -= static_cast<std::size_t>(n);
  }
  return true;
}

TestSocket connect_tcp(const std::string& host, int port) {
  const TestSocket fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd == k_invalid_sock) throw std::runtime_error("connect_tcp: socket() failed");
  set_sock_timeout_s(fd, SO_RCVTIMEO, 10);
  set_sock_timeout_s(fd, SO_SNDTIMEO, 10);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    close_sock(fd);
    throw std::runtime_error("connect_tcp: invalid IPv4 address '" + host + "'");
  }
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    close_sock(fd);
    throw std::runtime_error("connect_tcp: connect() failed");
  }
  return fd;
}

class RawTcpConn {
 public:
  RawTcpConn(const std::string& host, int port) : fd_(connect_tcp(host, port)) {}
  ~RawTcpConn() noexcept { close(); }
  RawTcpConn(const RawTcpConn&) = delete;
  RawTcpConn& operator=(const RawTcpConn&) = delete;

  bool write_all(std::string_view data) noexcept {
    return fd_ != k_invalid_sock && send_all(fd_, data.data(), data.size());
  }

  void close() noexcept {
    if (fd_ != k_invalid_sock) {
      close_sock(fd_);
      fd_ = k_invalid_sock;
    }
  }

  TestSocket fd() const noexcept { return fd_; }

 private:
  TestSocket fd_ = k_invalid_sock;
};

RawHttpReply http_raw_exchange(const std::string& host, int port, std::string_view raw_request,
                               bool close_after_write = false) {
  RawTcpConn conn(host, port);
  if (!raw_request.empty()) (void)conn.write_all(raw_request);
  if (close_after_write) return {};
  std::string raw;
  char chunk[4096];
  for (;;) {
    const std::ptrdiff_t n = sock_recv(conn.fd(), chunk, sizeof chunk);
    if (n < 0 && sock_eintr()) continue;
    if (n <= 0) break;
    raw.append(chunk, static_cast<std::size_t>(n));
  }
  RawHttpReply out;
  const std::size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    out.head = std::move(raw);
    return out;
  }
  out.head = raw.substr(0, sep);
  out.body = raw.substr(sep + 4);
  const std::size_t sp1 = out.head.find(' ');
  if (sp1 != std::string::npos) {
    const std::size_t sp2 = out.head.find(' ', sp1 + 1);
    const std::string_view code =
        std::string_view(out.head).substr(sp1 + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp1 - 1);
    int st = 0;
    if (cli::read_integer(code, st)) out.status = st;
  }
  return out;
}

using check::TempDir;

void write_bytes_file(const fs::path& path, const std::vector<std::byte>& data) {
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed: " + path.string());
  const std::size_t wrote = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), fp);
  const bool closed = std::fclose(fp) == 0;
  require(wrote == data.size() && closed, "write_bytes_file failed: " + path.string());
}

void write_stub_h3_safetensors(const fs::path& path) {
  std::vector<std::uint16_t> w(4, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"blocks.0.attn.qkv_proj.weight", tv},
      {"audio_patch_proj.weight", tv},
  };
  write_safetensors(path, tensors);
}

template <class Fn>
void run_parallel(int count, Fn&& fn) {
  std::barrier gate(count);
  std::mutex err_mu;
  std::exception_ptr first_err;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(count));
  for (int t = 0; t < count; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      try {
        fn(t);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  for (auto& th : threads) th.join();
  if (first_err) std::rethrow_exception(first_err);
}

std::string build_http_req(std::string_view method, std::string_view path, std::string_view body = {},
                           std::string_view content_type = "application/json") {
  std::string req;
  req.reserve(256 + body.size());
  req += method;
  req += " ";
  req += path;
  req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST") {
    req += "Content-Type: ";
    req += content_type;
    req += "\r\nContent-Length: ";
    req += std::to_string(body.size());
    req += "\r\n";
  }
  req += "\r\n";
  req += body;
  return req;
}

void test_perf_and_log_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 64;

  perf::state().reset();
  run_parallel(k_threads, [&](int t) {
    for (int i = 0; i < k_iters; ++i) {
      auto& st = perf::state();
      st.record_fusion("qkv_chunk", (i & 1) == 0, perf::OffReason{"rows<=32k", false});
      st.record_fusion("quant_norm", true);
      st.record_fusion("attn_gate", (t & 1) == 0, perf::OffReason{"gate_off", (i & 3) == 0});
      st.record_fusion("swiglu_quant", false, perf::k_off_fallback);
      st.record_fusion("mlp_gate", true);
      st.record_graph_capture(128);
      st.record_graph_replay(128);
      if ((i & 7) == 0) st.record_graph_off(perf::OffReason{"partial_reason", false});
      st.pdl.record_launch();
      if ((i & 7) == 0) st.finalize_pdl(89);
      st.record_heap_park("vram_cap");
      st.record_text_eviction();
      st.set_field("overlap_encode", (t & 1) == 0 ? "ON" : "OFF");
      st.set_field("ref_cache", "ON(steps=1..4,ref=" + std::to_string(25 + (t % 50)) + "%)");
      const std::string dyn_tag = "tag_" + std::to_string(t % 4);
      st.note(dyn_tag.c_str(), "tsan_stress");
      (void)st.cuda_graph_summary();
      (void)st.pdl_summary();
    }
  });

  const perf::Snapshot snap = perf::state().snapshot();
  require(snap.heap_parks == k_threads * k_iters, "perf heap_parks exact total");
  require(snap.text_evictions == k_threads * k_iters, "perf text_evictions exact total");
  require(snap.graph.captures == k_threads * k_iters, "perf cuda_graph captures exact total");
  require(snap.graph.replays == k_threads * k_iters, "perf cuda_graph replays exact total");
  require(snap.graph.nodes == 128, "perf cuda_graph nodes preserved");
  require(snap.pdl_launches == std::size_t(k_threads * k_iters), "perf pdl launches exact total");
  require(snap.heap_park_reason != nullptr && std::string_view(snap.heap_park_reason) == "vram_cap",
          "perf heap_park_reason preserved");
  {
    std::size_t sum = 0;
    for (int g = 0; g < 4; ++g) {
      const std::size_t c = snap.note_count("tag_" + std::to_string(g));
      require(c == std::size_t(4 * k_iters), "perf notes bucket count");
      sum += c;
    }
    require(sum == std::size_t(k_threads * k_iters), "perf notes total count");
  }

  run_parallel(k_threads, [&](int t) {
    for (int i = 0; i < 32; ++i) {
      if (t == 0 && (i & 3) == 0) {
        perf::state().reset();
      } else if (t == 1 && (i & 3) == 0) {
        (void)perf::state().cuda_graph_summary();
        (void)perf::state().pdl_summary();
        (void)perf::state().format_summary({.total_blocks = 50, .cc = 89});
        (void)perf::state().format_warnings();
      } else {
        auto& st = perf::state();
        st.record_fusion("qkv_chunk", (i & 1) == 0, perf::OffReason{"mixed", true});
        if ((i & 1) == 0) {
          st.record_graph_capture(64);
          st.record_graph_replay(64);
          st.pdl.record_launch();
        } else {
          st.record_graph_off((t & 1) == 0 ? perf::k_off_user : perf::k_off_capture_failed);
          st.finalize_pdl((t & 1) == 0 ? 89 : 120);
        }
        st.record_heap_park("mixed_park");
        st.set_field("ref_cache", (i & 1) == 0 ? "ON(steps=0..2,ref=40%)" : "OFF");
        st.note("mixed_note", "reason");
        if ((i & 7) == 0) log("tsan_log", "t=" + std::to_string(t) + " i=" + std::to_string(i));
      }
    }
  });
  perf::state().reset();
}

void test_scoped_log_sink_stress() {
  const TempDir tmp("tela_log_sink_tsan");
  std::atomic<std::uint64_t> total_hits{0};
  (void)check::capture_stderr(tmp.dir / "stderr.log", [&] {
    run_parallel(16, [&](int t) {
      if (t < 8) {
        for (int i = 0; i < 64; ++i) {
          int canary_a = 0x1000 + t * 100 + i;
          int canary_b = 0x2000 + t * 100 + i;
          auto sa = std::make_unique<ScopedLogSink>([&, expected = canary_a](LogLevel, std::string_view, std::string_view) {
            require(canary_a == expected, "ScopedLogSink drained before stack frame invalidated");
            if ((total_hits.fetch_add(1, std::memory_order_relaxed) & 31u) == 0u) log("reenter", "nested");
          });
          auto sb = std::make_unique<ScopedLogSink>([&, expected = canary_b](LogLevel, std::string_view, std::string_view) {
            require(canary_b == expected, "ScopedLogSink non-LIFO canary intact");
            total_hits.fetch_add(1, std::memory_order_relaxed);
          });
          notice("churn notice");
          if ((i & 1) == 0) {
            sa.reset();
            canary_a = -1;
            warn("churn", "after non-lifo pop");
            sb.reset();
            canary_b = -1;
          } else {
            sb.reset();
            canary_b = -1;
            sa.reset();
            canary_a = -1;
          }
        }
      } else {
        for (int i = 0; i < 256; ++i) {
          if ((i % 3) == 0) log("writer", "msg");
          else if ((i % 3) == 1) notice("[tela:perf] iter");
          else warn("writer", "careful");
        }
      }
    });
  });
  require(total_hits.load(std::memory_order_relaxed) > 0, "ScopedLogSink stress exercised active callbacks");
}

void test_c_api_tls_and_registry_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 64;
  TempDir tmp("tela_tsan_reg");
  const fs::path ckpt = tmp.dir / "stub_h3.safetensors";
  const fs::path bad = tmp.dir / "missing.safetensors";
  write_stub_h3_safetensors(ckpt);

  run_parallel(k_threads, [&](int t) {
    for (int i = 0; i < k_iters; ++i) {
      switch ((t + i) % 4) {
        case 0:
          require(tela_set(nullptr, nullptr, 0) == 1, "tela_set(nullptr) must fail");
          require(std::string_view(tela_error(nullptr)).find("tela_set") != std::string_view::npos,
                  "TLS open_error isolated for tela_set");
          break;
        case 1:
          require(tela_render(nullptr, nullptr, nullptr) == 1, "tela_render(nullptr) must fail");
          require(std::string_view(tela_error(nullptr)).find("tela_render") != std::string_view::npos,
                  "TLS open_error isolated for tela_render");
          break;
        case 2:
          require(tela_free_vram(nullptr) == 1, "tela_free_vram(nullptr) must fail");
          require(std::string_view(tela_error(nullptr)).find("tela_free_vram") != std::string_view::npos,
                  "TLS open_error isolated for tela_free_vram");
          break;
        default:
          require(tela_get_output_spec(nullptr, nullptr) == 1, "tela_get_output_spec(nullptr) must fail");
          require(std::string_view(tela_error(nullptr)).find("tela_get_output_spec") != std::string_view::npos,
                  "TLS open_error isolated for tela_get_output_spec");
          break;
      }
      require(!engine::families().empty(), "builtin families non-empty");
      const auto probed = cli::probe_cached(ckpt);
      require(probed.has_value() && probed->family != nullptr, "probe_cached matched stub H3 checkpoint");
      require(!cli::probe_cached(bad).has_value(), "probe_cached returns nullopt for missing file");
    }
  });
}

void test_pin_budget_and_ring_window_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 128;
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  constexpr std::size_t k_limit_bytes = 64 * k_mib;
  constexpr admission::Resource k_pin{admission::ResourceKind::pin, 0};

  admission::Ledger pin_ledger({{k_pin, admission::Account{.free_bytes = k_limit_bytes, .cap_bytes = k_limit_bytes}}});
  std::atomic<std::size_t> peak_observed{0};
  std::atomic<std::size_t> ok_count{0};

  run_parallel(k_threads, [&](int t) {
    for (int i = 0; i < k_iters; ++i) {
      const std::size_t span = (std::size_t(((t + i) % 4) + 1) * 4) * k_mib;
      try {
        auto grant = pin_ledger.reserve(std::array{admission::Amount{k_pin, span}});
        grant.back([] {});
        const std::size_t cur = pin_ledger.inspect(k_pin)->account.owned_bytes;
        require(cur <= k_limit_bytes, "ledger pin grant exceeded pin_limit_bytes");
        std::size_t prev = peak_observed.load(std::memory_order_relaxed);
        while (cur > prev && !peak_observed.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
        ok_count.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::yield();
        grant.release([] {});
      } catch (const admission::Exhausted& e) {
        require(e.resource == k_pin, "expected pin exhaustion");
      }

      if ((i & 31) == 0) {
        (void)os::host_mem_info();
        (void)os::host_capacity();
        (void)os::host_pin_headroom_bytes();
        auto buf = Pinned::reserved(2 * k_mib);
        buf->commit(0, k_mib);
        std::memset(buf->data(), static_cast<int>(t & 0xFF), k_mib);
        (void)os::host_range_residency(buf->data(), k_mib);
        buf->decommit(0, k_mib);
      }

      RingWindow rw{12, 3, 0, 0};
      for (int p = 0; p < 12; ++p) {
        while (rw.can_issue()) rw.next_issue();
        rw.check_acquire_range(p);
        rw.check_acquired(p);
        require(rw.slot_of(p) == p % 3, "RingWindow slot wrap");
        if (p + 3 < 12) {
          bool threw = false;
          try { rw.check_acquired(p + 3); } catch (const std::logic_error&) { threw = true; }
          require(threw, "RingWindow blocks acquire before prior slot release");
        }
        if (p + 1 < 12) {
          bool threw = false;
          try { rw.check_release(p + 1); } catch (const std::logic_error&) { threw = true; }
          require(threw, "RingWindow rejects out-of-order release");
        }
        rw.check_release(p);
        ++rw.released;
      }
      require(rw.issued == 12 && rw.released == 12, "RingWindow drained all pieces");
    }
  });

  const auto final_pin = pin_ledger.inspect(k_pin)->account;
  require(final_pin.owned_bytes == 0 && final_pin.pending_bytes == 0, "pin ledger leaked bytes after full release");
  require(ok_count.load() > 0, "pin ledger had zero successes");
  require(peak_observed.load() <= k_limit_bytes, "peak pinned exceeded limit");
}

void test_async_prefaulter_and_mapped_file_stress() {
  constexpr int k_threads = 12;
  constexpr std::size_t k_bytes = std::size_t(6) << 20;
  TempDir tmp("tela_tsan_mmap");
  const fs::path file_path = tmp.dir / "weights.bin";
  std::vector<std::byte> golden(k_bytes);
  for (std::size_t i = 0; i < k_bytes; ++i)
    golden[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
  write_bytes_file(file_path, golden);

  const os::MappedFile mf(file_path);
  run_parallel(k_threads, [&](int t) {
    const std::size_t slice = std::size_t(256) << 10;
    const std::size_t off = (static_cast<std::size_t>(t) * slice) % (k_bytes - slice);
    std::vector<std::byte> out(slice);
    for (int iter = 0; iter < 8; ++iter) {
      if ((iter & 1) == 0) mf.read_cached(off, out.data(), slice);
      else mf.read_direct(off, out.data(), slice);
      require(std::memcmp(out.data(), golden.data() + off, slice) == 0, "MappedFile concurrent read mismatch");
      (void)mf.is_cached(off, slice);
      (void)mf.prefers_cached_read_cold();
      if (t == 0 && iter == 3) mf.advise_dontneed(off, slice);
    }

    os::AsyncPrefaulter pf;
    pf.start({{mf.data(), k_bytes}});
    if ((t & 1) == 0) {
      (void)pf.active();
      (void)pf.prefaulted_bytes();
      pf.stop();
      require(!pf.active(), "AsyncPrefaulter inactive after stop");
    } else {
      while (!pf.finished()) std::this_thread::yield();
      require(pf.prefaulted_bytes() >= k_bytes, "AsyncPrefaulter prefaulted full range");
      pf.stop();
    }
  });
}

void test_pinned_uploader_stress() {
  constexpr int k_threads = 12;
  constexpr std::size_t k_file_bytes = std::size_t(8) << 20;
  TempDir tmp("tela_tsan_up");
  const fs::path file_path = tmp.dir / "blob.bin";
  std::vector<std::byte> golden(k_file_bytes);
  for (std::size_t i = 0; i < k_file_bytes; ++i)
    golden[i] = static_cast<std::byte>((i * 251u + 7u) & 0xFFu);
  write_bytes_file(file_path, golden);

  const os::MappedFile mf(file_path);
  PinnedUploader uploader("tsan_uploader", std::size_t(4) << 20, 4);

  run_parallel(k_threads, [&](int t) {
    if (t % 3 == 0) {
      const std::size_t big = PinnedUploader::k_parallel_min_bytes + 4096;
      std::vector<std::byte> dst(big);
      uploader.read_host(dst.data(), ByteSource{golden.data(), big, nullptr, 0});
      require(std::memcmp(dst.data(), golden.data(), big) == 0, "PinnedUploader parallel warm copy parity");
    } else if (t % 3 == 1) {
      const std::size_t off0 = std::size_t(t) * 4096;
      const std::size_t len0 = 65536;
      const std::size_t off1 = off0 + len0 + 1024;
      const std::size_t len1 = 131072;
      std::vector<std::byte> d0(len0), d1(len1);
      const HostCopy batch[2] = {
          {d0.data(), ByteSource{mf.data() + off0, len0, &mf, off0}},
          {d1.data(), ByteSource{mf.data() + off1, len1, &mf, off1}},
      };
      uploader.read_host_batch(batch);
      require(std::memcmp(d0.data(), golden.data() + off0, len0) == 0, "PinnedUploader batch[0] parity");
      require(std::memcmp(d1.data(), golden.data() + off1, len1) == 0, "PinnedUploader batch[1] parity");
    } else {
      uploader.drain();
      uploader.release_staging();
      std::vector<std::byte> small(4096);
      bool threw = false;
      try {
        uploader.read_host(small.data(), ByteSource{mf.data(), 4096, &mf, k_file_bytes + 4096});
      } catch (const std::exception&) {
        threw = true;
      }
      require(threw, "PinnedUploader propagates out-of-range error cleanly");
      uploader.read_host(small.data(), ByteSource{mf.data(), 4096, &mf, 0});
      require(std::memcmp(small.data(), golden.data(), 4096) == 0, "PinnedUploader recovers after worker error");
    }
  });
}

void test_preview_hud_worker_stress() {
  constexpr int k_readers = 8;
  cli::PreviewHud hud("tsan_preview.mp4");
  std::atomic<bool> done{false};
  std::barrier gate(k_readers + 1);
  std::vector<std::thread> readers;
  readers.reserve(k_readers);
  for (int r = 0; r < k_readers; ++r) {
    readers.emplace_back([&, r] {
      gate.arrive_and_wait();
      while (!done.load(std::memory_order_acquire)) {
        const cli::HudSnapshot snap = hud.snapshot();
        (void)snap.step;
        (void)hud.has_decoded_preview();
        if ((r & 1) == 0) hud.set_output_name("out_" + std::to_string(r) + ".mp4");
        std::this_thread::yield();
      }
    });
  }

  constexpr int H = 4, W = 4, T = 2;
  std::vector<float> z24(std::size_t(24) * T * H * W, 0.25f);
  std::vector<std::uint8_t> rgb(std::size_t(32) * 32 * 3, 128);

  gate.arrive_and_wait();
  for (int round = 0; round < 6; ++round) {
    tela_progress_event cal{};
    cal.stage = TELA_STAGE_CALIBRATE;
    cal.block = round;
    cal.blocks = 6;
    cal.label = "cal";
    cli::PreviewHud::callback(&hud, &cal);

    for (tela_stage st : {TELA_STAGE_ENCODE_START, TELA_STAGE_SAMPLE_START}) {
      tela_progress_event ev{};
      ev.stage = st;
      ev.width = 64;
      ev.height = 64;
      ev.video_w = W;
      ev.video_h = H;
      ev.steps = 4;
      ev.blocks = 8;
      cli::PreviewHud::callback(&hud, &ev);
    }

    for (int step = 0; step < 4; ++step) {
      tela_progress_event x0{};
      x0.stage = TELA_STAGE_STEP_X0;
      x0.step = step;
      x0.steps = 4;
      x0.video_t = T;
      x0.video_h = H;
      x0.video_w = W;
      x0.denoised = z24.data();
      x0.latent_channels = 24;
      x0.stage_ms = 50.0;
      x0.dit_ms = 200.0;
      x0.step_tflops = 120.0;
      cli::PreviewHud::callback(&hud, &x0);
    }

    tela_progress_event dec{};
    dec.stage = TELA_STAGE_DECODE_DONE;
    dec.decoded_rgb = rgb.data();
    dec.decoded_w = 32;
    dec.decoded_h = 32;
    dec.decode_ms = 12.0;
    cli::PreviewHud::callback(&hud, &dec);
  }

  done.store(true, std::memory_order_release);
  for (auto& th : readers) th.join();
  hud.finish();
  require(hud.has_decoded_preview(), "PreviewHud retained decoded preview");
}

struct StubBackendState {
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool hold_video = false;
  bool video_started = false;
  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};
};

serve::RenderBackend make_stub_backend(const fs::path& root_dir, StubBackendState& st) {
  serve::RenderBackend backend;
  backend.gpu_name = "TSan-CPU";
  backend.default_model = "default_h3.safetensors";
  backend.models_dir = root_dir;
  backend.model_roots = {{root_dir, "test"}};
  backend.vram_info = [] { return serve::VramInfo{8192, 16384}; };
  backend.free_vram = [&] {
    st.free_calls.fetch_add(1, std::memory_order_relaxed);
    return serve::VramInfo{12288, 16384};
  };
  backend.render = [&](const cli::RenderSpec& job, const serve::RenderContext& ctx) -> cli::RenderResult {
    const int id = st.render_calls.fetch_add(1, std::memory_order_relaxed);
    if (job.frames > 1) {
      if (ctx.on_progress) ctx.on_progress(25);
      if (job.prompt == "hold me") {
        std::unique_lock<std::mutex> lk(st.gate_mu);
        st.video_started = true;
        st.gate_cv.notify_all();
        st.gate_cv.wait(lk, [&] { return !st.hold_video; });
      }
      if (ctx.on_progress) ctx.on_progress(80);
    }
    const std::string payload = "TELA_TSAN_MEDIA_" + std::to_string(id);
    std::vector<std::byte> bytes(payload.size());
    std::memcpy(bytes.data(), payload.data(), payload.size());
    write_bytes_file(job.out, bytes);
    return cli::RenderResult{
        job.out, 2.0, 1.0, 0.2, 0.1, 0.0, 0.5, 0.2, 0.1, false,
        job.frames > 0 ? job.frames : 1, job.width > 0 ? job.width : 64, job.height > 0 ? job.height : 64, 0, 0,
    };
  };
  return backend;
}

void hammer_http_clients(int port) {
  run_parallel(16, [&](int c) {
    for (int i = 0; i < 6; ++i) {
      switch ((c + i) % 7) {
        case 0: {
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/health"));
          require(r.status == 200 && r.body.find("\"ok\":true") != std::string::npos, "GET /health 200");
          break;
        }
        case 1: {
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/models"));
          require(r.status == 200 && r.body.find("default_h3.safetensors") != std::string::npos, "GET /v1/models 200");
          break;
        }
        case 2: {
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/free"));
          require(r.status == 200 && r.body.find("\"ok\":true") != std::string::npos, "POST /free 200");
          break;
        }
        case 3: {
          const std::string body = R"({"prompt":"tsan image","response_format":"url","width":64,"height":64})";
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/images/generations", body));
          require(r.status == 200, "POST /v1/images/generations 200");
          const std::string url = nlohmann::json::parse(r.body)["data"][0]["url"].get<std::string>();
          const std::size_t slash = url.find("/v1/images/");
          require(slash != std::string::npos, "image url path present");
          const auto img = http_raw_exchange("127.0.0.1", port, build_http_req("GET", url.substr(slash)));
          require(img.status == 200 && img.body.find("TELA_TSAN_MEDIA_") == 0, "GET image content 200");
          break;
        }
        case 4: {
          const std::string body = R"({"prompt":"tsan video","frames":4,"width":64,"height":64})";
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", body));
          require(r.status == 202 || r.status == 503, "POST /v1/videos 202 or 503");
          if (r.status == 202) {
            const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
            require(http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos")).status == 200,
                    "GET /v1/videos 200");
            const auto g = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid));
            require(g.status == 200 || g.status == 404, "GET /v1/videos/:id 200/404");
          }
          break;
        }
        case 5:
          (void)http_raw_exchange("127.0.0.1", port, "POST /v1/videos HTTP/1.1\r\nContent-Length: 999\r\n\r\n{", true);
          break;
        default:
          require(http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/does/not/exist")).status == 404,
                  "missing route 404");
          break;
      }
    }
  });
}



void test_http_serve_tcp_stress() {
  TempDir tmp("tela_tsan_srv");
  const fs::path diff_dir = tmp.dir / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_h3_safetensors(diff_dir / "default_h3.safetensors");

  StubBackendState st;
  serve::ServerOptions srv_opts;
  srv_opts.work_dir = tmp.dir / "work";
  srv_opts.max_video_jobs = cli::k_max_video_jobs;
  serve::Server server(make_stub_backend(tmp.dir, st), std::move(srv_opts));
  server.start();
  const int port = server.port();
  require(port > 0, "Server bound ephemeral port");

  std::thread server_thread([&] { server.run(); });
  struct ServerGuard {
    serve::Server& srv;
    std::thread& th;
    StubBackendState& st;
    ~ServerGuard() noexcept {
      {
        std::lock_guard<std::mutex> lk(st.gate_mu);
        st.hold_video = false;
      }
      st.gate_cv.notify_all();
      srv.stop();
      if (th.joinable()) th.join();
    }
  } server_guard{server, server_thread, st};

  hammer_http_clients(port);
  require(st.free_calls.load() > 0 && st.render_calls.load() > 0, "TCP stress executed real backend handlers");

  {
    std::lock_guard<std::mutex> lk(st.gate_mu);
    st.hold_video = true;
    st.video_started = false;
  }
  const std::string vbody = R"({"prompt":"hold me","frames":4,"width":64,"height":64})";
  const auto first = http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", vbody));
  require(first.status == 202, "first gated video accepted");
  const std::string running_id = nlohmann::json::parse(first.body)["id"].get<std::string>();
  {
    std::unique_lock<std::mutex> lk(st.gate_mu);
    st.gate_cv.wait(lk, [&] { return st.video_started; });
  }

  require(http_raw_exchange("127.0.0.1", port, build_http_req("DELETE", "/v1/videos/" + running_id)).status == 409,
          "DELETE in_progress video returns 409");

  int saw_503 = 0;
  for (std::size_t i = 0; i < cli::k_max_video_jobs + 4; ++i) {
    if (http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", vbody)).status == 503) ++saw_503;
  }
  require(saw_503 >= 4, "video queue saturation returns 503");


  RawTcpConn stalled("127.0.0.1", port);
  require(stalled.write_all("GET /health HTTP/1.1\r\n"), "opened stalled client");

  {
    std::lock_guard<std::mutex> lk(st.gate_mu);
    st.hold_video = false;
  }
  st.gate_cv.notify_all();

  std::thread s1([&] { server.stop(); });
  std::thread s2([&] { server.stop(); });
  stalled.close();
  s1.join();
  s2.join();
  if (server_thread.joinable()) server_thread.join();
}

void test_concurrent_shared_mapped_file_read_direct() {
  struct ResetGuard {
    ~ResetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } guard;

  const fs::path root = check::disk_scratch("tsan_spill_direct");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr int k_threads = 12;
  constexpr std::size_t k_span_bytes = std::size_t(512) << 10;
  std::vector<std::byte> payload(k_span_bytes);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::byte>((i * 73u + (i >> 7) + 19u) & 0xffu);
  }
  os::set_host_ram_budget_bytes(os::process_private_rss_bytes());

  {
    SpillSession session(root);
    const SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "shared direct spill created");

    std::barrier sync_start(k_threads);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([&, t] {
        PinnedUploader loader("tsan_direct", std::size_t(256) << 10, 2);
        std::vector<std::byte> out(k_span_bytes);
        sync_start.arrive_and_wait();
        for (int iter = 0; iter < 6; ++iter) {
          const std::size_t off = (static_cast<std::size_t>(t + iter) * 4096u) % (k_span_bytes / 2);
          const std::size_t len = k_span_bytes - off;
          loader.read_host(out.data(), {r.file->data() + r.file_offset + off, len, r.file.get(), r.file_offset + off});
          if (std::memcmp(out.data(), payload.data() + off, len) != 0) ok.store(false, std::memory_order_relaxed);
        }
      });
    }
    for (auto& th : threads) th.join();
    require(ok.load(std::memory_order_relaxed), "all 12 direct reader threads matched payload");
    if (r.file->direct_align_bytes() > 0) {
      require(!r.file->is_cached(r.file_offset, r.bytes), "concurrent O_DIRECT reads leave page cache cold");
    }
  }
  fs::remove_all(root, ec);
}

void test_concurrent_ram_budget_and_mem_info() {
  struct ResetGuard {
    ~ResetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } guard;

  constexpr int k_threads = 12;
  std::barrier sync_start(k_threads);
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      sync_start.arrive_and_wait();
      for (int i = 0; i < 60; ++i) {
        if ((t & 1) == 0) {
          if ((i % 3) == 0) os::set_host_ram_budget_bytes(std::size_t(16) << 30);
          else if ((i % 3) == 1) os::set_host_ram_budget_bytes(0);
          else os::clear_host_ram_budget_bytes();
        } else {
          const os::HostMemInfo info = os::host_mem_info();
          (void)os::prefers_nvme_spill(std::size_t(8) << 30);
          if (info.total_bytes > 0 && info.available_bytes > info.total_bytes) {
            ok.store(false, std::memory_order_relaxed);
          }
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  require(ok.load(std::memory_order_relaxed), "concurrent ram-budget toggles and host_mem_info valid");
}

void test_concurrent_session_dirs_unique() {
  const fs::path root = check::scratch("tsan_spill_unique");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr int k_threads = 16;
  std::barrier sync_start(k_threads);
  std::mutex mu;
  std::set<std::string> seen_dirs;
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      std::vector<std::byte> pat(8192, static_cast<std::byte>(t + 1));
      sync_start.arrive_and_wait();
      SpillSession session(root);
      const SpillRange r = session.write_host(pat.data(), pat.size());
      require(r.file != nullptr && r.bytes == pat.size(), "unique session write succeeded");
      {
        std::lock_guard<std::mutex> lk(mu);
        seen_dirs.insert(session.dir().string());
      }
    });
  }
  for (auto& th : threads) th.join();
  require(seen_dirs.size() == static_cast<std::size_t>(k_threads), "16 concurrent SpillSessions got 16 unique dirs");
  std::size_t leftovers = 0;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    (void)entry;
    ++leftovers;
  }
  require(leftovers == 0, "0 leftover session dirs after 16-thread teardown");
  fs::remove_all(root, ec);
}

void test_concurrent_unlink_with_active_readers() {
  const fs::path root = check::scratch("tsan_spill_unlink");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr int k_threads = 12;
  std::vector<std::byte> pat(32768, std::byte{0x3c});
  fs::path session_dir;
  {
    auto session = std::make_shared<SpillSession>(root);
    session_dir = session->dir();
    const SpillRange initial = session->write_host(pat.data(), pat.size());

    std::barrier sync_start(k_threads);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([&, t] {
        sync_start.arrive_and_wait();
        if (t == 0) {
          session->unlink_all();
        } else if (t < 6) {
          for (int i = 0; i < 8; ++i) {
            try {
              const SpillRange r = session->write_host(pat.data(), pat.size());
              if (r.bytes != pat.size()) ok.store(false, std::memory_order_relaxed);
            } catch (const std::runtime_error&) {
            }
          }
        } else {
          for (int i = 0; i < 16; ++i) {
            if (std::memcmp(initial.file->data() + initial.file_offset, pat.data(), pat.size()) != 0) {
              ok.store(false, std::memory_order_relaxed);
            }
            (void)session->written_bytes();
          }
        }
      });
    }
    for (auto& th : threads) th.join();
    require(ok.load(std::memory_order_relaxed), "concurrent readers/writers survived unlink_all cleanly");
  }
  require(!fs::exists(session_dir), "0 leftover spill files after concurrent unlink");
  fs::remove_all(root, ec);
}

void test_layer_table_and_safetensors_concurrent_stress() {
  check::ScratchDir scratch("tsan_layer_table_safetensors");
  const fs::path& root = scratch.dir;

  constexpr int k_layers = 8;
  constexpr std::size_t k_layer_bytes = 64u << 10;
  constexpr int k_threads = 8;

  {
    LayerTable table = LayerTable::open(k_layer_bytes, k_layers, root / "spill");
    for (int l = 0; l < k_layers; ++l) {
      std::byte* dst = table.stage(l);
      std::memset(dst, 0x10 + l, k_layer_bytes);
      table.commit(l);
    }

    std::barrier sync_start(k_threads);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([&, t] {
        sync_start.arrive_and_wait();
        for (int iter = 0; iter < 32; ++iter) {
          const int l = (t + iter) % k_layers;
          const ByteSource src = table.source(l);
          const std::byte* ptr = src.ptr();
          const auto want = std::byte{static_cast<unsigned char>(0x10 + l)};
          if (!ptr || src.bytes != k_layer_bytes || ptr[0] != want || ptr[k_layer_bytes - 1] != want) {
            ok.store(false, std::memory_order_relaxed);
          }
          const Pieces ps = table.pieces(1);
          if (ps.copies.size() != static_cast<std::size_t>(k_layers)) ok.store(false, std::memory_order_relaxed);
        }
      });
    }
    for (auto& th : threads) th.join();
    require(ok.load(std::memory_order_relaxed), "8-thread concurrent LayerTable source/pieces reads intact");
  }

  {
    const fs::path st_path = root / "concurrent.safetensors";
    std::vector<std::vector<float>> bufs(k_layers, std::vector<float>(1024));
    std::vector<std::pair<std::string, TensorView>> views;
    views.reserve(k_layers);
    for (int l = 0; l < k_layers; ++l) {
      std::fill(bufs[l].begin(), bufs[l].end(), float(l + 1) * 1.25f);
      views.push_back({"layer." + std::to_string(l),
                       {Dtype::f32, {1024}, reinterpret_cast<const std::byte*>(bufs[l].data()),
                        bufs[l].size() * sizeof(float)}});
    }
    write_safetensors(st_path, views);
    const Safetensors st(st_path);

    std::barrier sync_start(k_threads);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([&, t] {
        sync_start.arrive_and_wait();
        for (int iter = 0; iter < 64; ++iter) {
          const int l = (t + iter) % k_layers;
          const TensorView& tv = st.at("layer." + std::to_string(l));
          const ByteSource bs = st.slice(tv);
          const ByteSource bs_ptr = st.slice(tv.data, tv.bytes);
          float first = 0.f;
          std::memcpy(&first, tv.data, sizeof(float));
          const float want = float(l + 1) * 1.25f;
          if (bs.file != bs_ptr.file || bs.offset_bytes != bs_ptr.offset_bytes || bs.bytes != tv.bytes ||
              first != want) {
            ok.store(false, std::memory_order_relaxed);
          }
          if ((iter & 7) == 0) st.advise_dontneed(tv.data, tv.bytes);
        }
      });
    }
    for (auto& th : threads) th.join();
    require(ok.load(std::memory_order_relaxed), "8-thread concurrent Safetensors at/slice/advise_dontneed intact");
  }
}

void test_ring_feeder_stress() {
  constexpr int k_threads = 8;
  std::barrier sync_start(k_threads);
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      sync_start.arrive_and_wait();
      constexpr int k_pieces = 32;
      constexpr int k_slots = 2;
      std::array<std::atomic<int>, k_pieces> seen{};
      for (auto& s : seen) s.store(0, std::memory_order_relaxed);
      std::atomic<int> in_flight{0};
      RingFeeder feeder(k_pieces, k_slots, [&](int piece) {
        const int cur = in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (cur > k_slots) ok.store(false, std::memory_order_relaxed);
        seen[static_cast<std::size_t>(piece)].store(piece + 1 + t, std::memory_order_release);
      });
      feeder.prefetch();
      for (int p = 0; p < k_pieces; ++p) {
        feeder.wait_issued(p);
        if (seen[static_cast<std::size_t>(p)].load(std::memory_order_acquire) != p + 1 + t) {
          ok.store(false, std::memory_order_relaxed);
        }
        in_flight.fetch_sub(1, std::memory_order_acq_rel);
        feeder.notify_released(p + 1, true);
      }
      if (!feeder.had_activity()) ok.store(false, std::memory_order_relaxed);
    });
  }
  for (auto& th : threads) th.join();
  require(ok.load(std::memory_order_relaxed), "8 concurrent RingFeeders maintained strict slot window and ordering");

  std::atomic<bool> cleanup_ran{false};
  {
    RingFeeder err_feeder(
        16, 2,
        [](int piece) {
          if (piece == 5) throw std::runtime_error("injected_feeder_error");
        },
        [&] { cleanup_ran.store(true, std::memory_order_release); });
    err_feeder.prefetch();
    bool caught = false;
    try {
      for (int p = 0; p < 16; ++p) {
        err_feeder.wait_issued(p);
        err_feeder.notify_released(p + 1, true);
      }
    } catch (const std::runtime_error& ex) {
      caught = std::string(ex.what()).find("injected_feeder_error") != std::string::npos;
    }
    require(caught, "RingFeeder propagated injected upload error to consumer");
    require(cleanup_ran.load(std::memory_order_acquire), "RingFeeder invoked on_error cleanup");
  }

  {
    RingFeeder early(64, 2, [](int) {});
    early.prefetch();
    early.wait_issued(0);
    early.notify_released(1, false);
    require(early.had_activity(), "early-stopped RingFeeder reports activity");
  }
}

void test_serve_idle_unload_tsan_stress() {
  TempDir tmp("tela_tsan_idle_srv");
  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};
  std::atomic<int> active_frees{0};
  std::atomic<bool> overlapped_free{false};
  std::mutex free_mu;
  std::condition_variable free_cv;

  serve::RenderBackend backend;
  backend.gpu_name = "TSan-Idle";
  backend.default_model = "default_h3.safetensors";
  backend.vram_info = [] { return serve::VramInfo{12288, 16384}; };
  backend.free_vram = [&] {
    if (active_frees.fetch_add(1, std::memory_order_acq_rel) != 0)
      overlapped_free.store(true, std::memory_order_release);
    std::this_thread::yield();
    free_calls.fetch_add(1, std::memory_order_acq_rel);
    active_frees.fetch_sub(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> lk(free_mu);
    }
    free_cv.notify_all();
    return serve::VramInfo{16384, 16384};
  };
  backend.render = [&](const cli::RenderSpec& job, const serve::RenderContext& ctx) -> cli::RenderResult {
    const int n = render_calls.fetch_add(1, std::memory_order_acq_rel);
    if (ctx.on_progress) ctx.on_progress(50);
    const std::string payload = "IDLE_TSAN_" + std::to_string(n);
    std::vector<std::byte> bytes(payload.size());
    std::memcpy(bytes.data(), payload.data(), payload.size());
    write_bytes_file(job.out, bytes);
    return cli::RenderResult{job.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false,
                             job.frames > 0 ? job.frames : 1, 64, 64, 0, 0};
  };

  serve::ServerOptions idle_opts;
  idle_opts.work_dir = tmp.dir / "work";
  idle_opts.start_free = true;
  idle_opts.idle_unload_ms = 20;
  serve::Server server(std::move(backend), std::move(idle_opts));
  server.start();
  const int port = server.port();

  run_parallel(8, [&](int t) {
    for (int i = 0; i < 6; ++i) {
      switch ((t + i) % 4) {
        case 0: {
          const auto r = http_raw_exchange("127.0.0.1", port,
                                           build_http_req("POST", "/v1/images/generations",
                                                          R"({"prompt":"idle img","width":64,"height":64})"));
          require(r.status == 200, "idle stress image 200");
          break;
        }
        case 1: {
          const auto r = http_raw_exchange("127.0.0.1", port,
                                           build_http_req("POST", "/v1/videos",
                                                          R"({"prompt":"idle vid","frames":4,"width":64,"height":64})"));
          require(r.status == 202 || r.status == 503, "idle stress video 202/503");
          break;
        }
        case 2: {
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/free"));
          require(r.status == 200, "idle stress /free 200");
          break;
        }
        default: {
          const auto r = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/health"));
          require(r.status == 200, "idle stress /health 200");
          break;
        }
      }
    }
  });

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto h = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/health"));
    if (h.status == 200) {
      const auto j = nlohmann::json::parse(h.body);
      if (j["jobs_queued"].get<int>() == 0 && j["jobs_in_progress"].get<int>() == 0 && !j["vram_loaded"].get<bool>())
        break;
    }
    std::unique_lock<std::mutex> lk(free_mu);
    free_cv.wait_for(lk, std::chrono::milliseconds(15));
  }
  const auto h_final = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/health"));
  require(h_final.status == 200 && !nlohmann::json::parse(h_final.body)["vram_loaded"].get<bool>(),
          "idle unload settled vram_loaded=false after concurrent stress");
  require(render_calls.load(std::memory_order_acquire) > 0 && free_calls.load(std::memory_order_acquire) > 0,
          "idle stress exercised renders and unloads");
  require(!overlapped_free.load(std::memory_order_acquire),
          "POST /free and idle unload never overlapped under concurrent TSan stress");
  server.stop();
}

void test_serve_live_preview_tsan_stress() {
  TempDir tmp("tela_tsan_preview_srv");
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool render_started = false;
  bool readers_done = false;
  std::atomic<int> preview_hits{0};

  serve::RenderBackend backend;
  backend.gpu_name = "TSan-Preview";
  backend.default_model = "default_h3.safetensors";
  backend.render = [&](const cli::RenderSpec& job, const serve::RenderContext& ctx) -> cli::RenderResult {
    cli::ServePreviewCapture cap(ctx.on_preview, 128);
    constexpr int H = 4, W = 4, T = 2;
    std::vector<float> z(std::size_t(cli::k_latent_rgb_channels) * T * H * W, 0.25f);
    std::vector<std::uint8_t> rgb(32 * 32 * 3, 140);
    tela_progress_event start_ev{};
    start_ev.stage = TELA_STAGE_SAMPLE_START;
    start_ev.video_t = T, start_ev.video_h = H, start_ev.video_w = W;
    start_ev.width = 64, start_ev.height = 64;
    start_ev.latent_channels = cli::k_latent_rgb_channels;
    cap.on_event(start_ev);
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      render_started = true;
    }
    gate_cv.notify_all();

    for (int step = 0; step < 24; ++step) {
      if (ctx.on_progress) ctx.on_progress(18 + step * 2);
      tela_progress_event ev = start_ev;
      ev.stage = TELA_STAGE_STEP_X0;
      ev.step = step, ev.steps = 24;
      if ((step & 1) == 0) {
        ev.decoded_rgb = rgb.data(), ev.decoded_w = 32, ev.decoded_h = 32;
      } else {
        ev.denoised = z.data();
      }
      cap.on_event(ev);
    }
    {
      std::unique_lock<std::mutex> lk(gate_mu);
      gate_cv.wait(lk, [&] { return readers_done; });
    }
    cap.finish();
    const std::string payload = "PREVIEW_TSAN_MP4";
    std::vector<std::byte> bytes(payload.size());
    std::memcpy(bytes.data(), payload.data(), payload.size());
    write_bytes_file(job.out, bytes);
    return cli::RenderResult{job.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 16, 64, 64, 0, 0};
  };

  serve::ServerOptions prev_opts;
  prev_opts.work_dir = tmp.dir / "work";
  serve::Server server(std::move(backend), std::move(prev_opts));
  server.start();
  const int port = server.port();

  const auto created = http_raw_exchange(
      "127.0.0.1", port,
      build_http_req("POST", "/v1/videos", R"({"prompt":"tsan preview","frames":16,"preview":"linear"})"));
  require(created.status == 202, "tsan preview video accepted");
  const std::string vid_id = nlohmann::json::parse(created.body)["id"].get<std::string>();

  {
    std::unique_lock<std::mutex> lk(gate_mu);
    require(gate_cv.wait_for(lk, std::chrono::seconds(3), [&] { return render_started; }), "tsan preview render started");
  }

  run_parallel(8, [&](int) {
    for (int i = 0; i < 8; ++i) {
      const auto p = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid_id + "/preview"));
      require(p.status == 200 || p.status == 404, "concurrent GET /preview returns 200 or 404");
      if (p.status == 200) {
        require(p.body.starts_with("\x89PNG\r\n\x1A\n"), "concurrent GET /preview returns valid PNG");
        preview_hits.fetch_add(1, std::memory_order_relaxed);
      }
      const auto st = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid_id));
      require(st.status == 200, "concurrent GET /v1/videos/:id 200");
    }
  });

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    readers_done = true;
  }
  gate_cv.notify_all();

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto st = http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid_id));
    if (st.status == 200 && nlohmann::json::parse(st.body)["status"] == "completed") break;
    std::this_thread::yield();
  }
  require(http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid_id + "/preview")).status == 404,
          "GET /preview returns 404 after completion");
  server.stop();
}

void test_streaming_video_io_and_ram_budget_stress() {
  struct ResetGuard {
    ~ResetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } budget_guard;

  TempDir tmp("tela_tsan_stream_io");
  const bool has_ffmpeg =
      engine::find_media_tool("ffmpeg").has_value() && engine::find_media_tool("ffprobe").has_value();
  constexpr int w = 64, h = 48, frames = 16;
  const fs::path src_mp4 = tmp.dir / "src.mp4";
  if (has_ffmpeg) {
    std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xFF);
    tela_outputs out{};
    out.frames = rgb.data();
    out.frame_count = frames;
    out.width = w;
    out.height = h;
    engine::write_clip(out, src_mp4, {16, "yuv420p", "libx264", "ultrafast"}, 24.0);
  }

  constexpr int k_threads = 8;
  std::barrier sync_start(k_threads);
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      sync_start.arrive_and_wait();
      if (t < 2) {
        for (int i = 0; i < 40; ++i) {
          if ((i % 3) == 0) os::set_host_ram_budget_bytes(std::size_t(4) << 30);
          else if ((i % 3) == 1) os::set_host_ram_budget_bytes(std::size_t(16) << 30);
          else os::clear_host_ram_budget_bytes();
          const os::HostMemInfo mi = os::host_mem_info();
          (void)os::host_alloc_headroom_bytes(mi);
        }
      } else if (has_ffmpeg && t < 6) {
        const fs::path out_mp4 = tmp.dir / ("out_" + std::to_string(t) + ".mp4");
        engine::VideoReader reader(src_mp4);
        engine::VideoWriter writer(out_mp4, {{16, "yuv420p", "libx264", "ultrafast"}});
        writer.open(w, h, frames, reader.fps(), {}, reader.fps_num(), reader.fps_den());
        std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
        int count = 0;
        while (reader.read_frame(frame.data())) {
          writer.write_frame(frame.data());
          ++count;
        }
        reader.close();
        writer.finish();
        if (count != frames || !fs::exists(out_mp4) || fs::file_size(out_mp4) == 0) {
          ok.store(false, std::memory_order_relaxed);
        }
      } else if (has_ffmpeg) {
        std::atomic<bool> cancel{false};
        const fs::path cancel_mp4 = tmp.dir / ("cancel_" + std::to_string(t) + ".mp4");
        engine::VideoReader reader(src_mp4, &cancel);
        engine::VideoWriterOptions wopts;
        wopts.encode = {16, "yuv420p", "libx264", "ultrafast"};
        wopts.cancel = &cancel;
        engine::VideoWriter writer(cancel_mp4, std::move(wopts));
        writer.open(w, h, frames, reader.fps(), {}, reader.fps_num(), reader.fps_den());
        std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
        int count = 0;
        bool canceled = false;
        try {
          while (reader.read_frame(frame.data())) {
            writer.write_frame(frame.data());
            if (++count == 3) cancel.store(true, std::memory_order_release);
          }
        } catch (const std::exception&) {
          canceled = true;
        }
        reader.close();
        writer.abort();
        if (!canceled || fs::exists(cancel_mp4)) ok.store(false, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : threads) th.join();
  require(ok.load(std::memory_order_relaxed),
          "8-thread concurrent VideoReader/VideoWriter + cancel + ram-budget stress passed");
}

void test_av_latent_and_decode_cpu_stress() {
  constexpr int k_threads = 8;
  TempDir tmp("tela_tsan_avlat");
  namespace av = models::h3::av_latent;

  auto make_seg = [](int t, float base) {
    av::Data d;
    d.info.t = t;
    d.info.h = 2;
    d.info.w = 2;
    d.info.frames = (t - 2) / 5 * 17 + 5;
    d.info.audio_t = engine::audio_ticks_for_frames(d.info.frames);
    d.video.assign(std::size_t(model::latent_channels) * std::size_t(t) * 4, base);
    d.audio.assign(std::size_t(model::audio_in) * model::audio_streams * std::size_t(d.info.audio_t), base * 0.5f);
    return d;
  };

  av::Data s0 = make_seg(17, 0.25f);
  for (int f = 0; f < 17; ++f) {
    for (int c = 0; c < model::latent_channels; ++c)
      for (int p = 0; p < 4; ++p) s0.video[(std::size_t(c) * 17 + std::size_t(f)) * 4 + std::size_t(p)] = float(f) * 0.1f;
  }
  av::Data s1 = make_seg(17, 1.5f);
  for (int f = 0; f < 12; ++f) {
    for (int c = 0; c < model::latent_channels; ++c)
      for (int p = 0; p < 4; ++p)
        s1.video[(std::size_t(c) * 17 + std::size_t(f)) * 4 + std::size_t(p)] =
            s0.video[(std::size_t(c) * 17 + std::size_t(5 + f)) * 4 + std::size_t(p)];
  }
  const fs::path p0 = tmp.dir / "seg0.safetensors";
  const fs::path p1 = tmp.dir / "seg1.safetensors";
  av::write(p0, s0, "h3");
  av::write(p1, s1, "h3");

  run_parallel(k_threads, [&](int t) {
    for (int i = 0; i < 4; ++i) {
      const av::Data r0 = av::read(p0, "tsan");
      const av::Data sl = av::slice(r0, 39, true, true, "tsan");
      require(sl.info.frames == 39 && sl.info.audio_t == 65, "concurrent av_latent slice exact");
      const fs::path out = tmp.dir / ("stitched_" + std::to_string(t) + "_" + std::to_string(i) + ".safetensors");
      engine::DecodeBuild req;
      req.inputs = {{p0, -1}, {p1, -1}};
      req.output = out;
      const engine::DecodeSummary sum = engine::decode_latents(req);
      require(sum.latent_only && sum.frames == 73 && sum.overlap_frames == std::vector<int>({39}),
              "concurrent CPU-only decode_latents exact");
    }
  });
}

void test_serve_loader_signal_race_tsan() {
  TempDir tmp("serve_loader_signal_race");
  constexpr int k_iters = 24;

  for (int i = 0; i < k_iters; ++i) {
    serve::RenderBackend backend;
    backend.default_model = "tsan-race";
    serve::ServerOptions opts;
    opts.work_dir = tmp.dir / ("throw_" + std::to_string(i));
    opts.reactor_shards = 1;
    opts.parse_threads = 1;
    opts.io_threads = 1;
    opts.initially_ready = false;

    serve::Server server(std::move(backend), std::move(opts));
    server.start();
    seppia::os::SignalWaiter signals;
    std::barrier gate(2);

    std::thread sig_thr([&] {
      gate.arrive_and_wait();
      signals.trigger();
    });
    const std::string err = check::error_of([&] {
      cli::run_with_loader(
          server, signals,
          [&] {
            gate.arrive_and_wait();
            throw std::runtime_error("simulated startup loader failure");
          },
          5);
    });
    sig_thr.join();
    require(err.find("simulated startup loader failure") != std::string::npos,
            "run_with_loader propagates throwing loader error without race under SIGINT");
  }

  for (int i = 0; i < k_iters; ++i) {
    serve::RenderBackend backend;
    backend.default_model = "tsan-race";
    serve::ServerOptions opts;
    opts.work_dir = tmp.dir / ("ok_" + std::to_string(i));
    opts.reactor_shards = 1;
    opts.parse_threads = 1;
    opts.io_threads = 1;
    opts.initially_ready = false;

    serve::Server server(std::move(backend), std::move(opts));
    server.start();
    seppia::os::SignalWaiter signals;
    std::barrier gate(2);
    std::atomic<bool> loaded{false};

    std::thread sig_thr([&] {
      gate.arrive_and_wait();
      signals.trigger();
    });
    cli::run_with_loader(
        server, signals,
        [&] {
          gate.arrive_and_wait();
          server.set_ready(true);
          loaded.store(true, std::memory_order_release);
        },
        5);
    sig_thr.join();
    require(loaded.load(std::memory_order_acquire),
            "run_with_loader joins succeeding loader cleanly under concurrent SIGINT");
  }
}

}

int main() {
  return check::run("concurrency", [] {
    test_perf_and_log_stress();
    test_scoped_log_sink_stress();
    test_c_api_tls_and_registry_stress();
    test_pin_budget_and_ring_window_stress();
    test_async_prefaulter_and_mapped_file_stress();
    test_pinned_uploader_stress();
    test_preview_hud_worker_stress();
    test_http_serve_tcp_stress();
    test_serve_idle_unload_tsan_stress();
    test_serve_live_preview_tsan_stress();
    test_serve_loader_signal_race_tsan();
    test_concurrent_shared_mapped_file_read_direct();
    test_concurrent_ram_budget_and_mem_info();
    test_concurrent_session_dirs_unique();
    test_concurrent_unlink_with_active_readers();
    test_layer_table_and_safetensors_concurrent_stress();
    test_ring_feeder_stress();
    test_streaming_video_io_and_ram_budget_stress();
    test_av_latent_and_decode_cpu_stress();
  });
}
