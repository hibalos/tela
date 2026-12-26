#include "common/test_support.h"
#include "core/log.h"
#include "core/os.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;

namespace {

void test_default_formatting(const fs::path& scratch) {
  const std::string out = check::capture_stderr(scratch / "stderr_capture.log", [] {
    log("word", "a=1 b=2");
    log("bare", {});
    notice("hello notice");
    notice("already_nl\n");
    warn("dit", "oom fallback");
    warn({}, "plain warning");
  });
  const std::string want =
      "word a=1 b=2\n"
      "bare\n"
      "hello notice\n"
      "already_nl\n"
      "tela: warning: dit: oom fallback\n"
      "tela: warning: plain warning\n";
  require(out == want, "default log formatting mismatch:\ngot:\n" + out + "\nwant:\n" + want);
}

void test_lifo_non_lifo_and_reentrancy(const fs::path& scratch) {
  struct Rec {
    LogLevel level;
    std::string tag, msg;
  };
  std::vector<Rec> a_logs, b_logs;
  const std::string direct = check::capture_stderr(scratch / "stderr_capture.log", [&] {
    log("before", "x=0");
    auto a = std::make_unique<ScopedLogSink>([&](LogLevel lvl, std::string_view tag, std::string_view msg) {
      a_logs.push_back({lvl, std::string(tag), std::string(msg)});
    });
    warn("t1", "to_a");
    auto b = std::make_unique<ScopedLogSink>([&](LogLevel lvl, std::string_view tag, std::string_view msg) {
      b_logs.push_back({lvl, std::string(tag), std::string(msg)});
      notice("reentrant_to_stderr");
    });
    notice("to_b_1");
    a.reset();
    log("to_b_2", "after_non_lifo_a_destroy");
    b.reset();
    notice("after_all");
  });

  require(a_logs.size() == 1 && a_logs[0].level == LogLevel::warn && a_logs[0].tag == "t1" &&
              a_logs[0].msg == "to_a",
          "sink A received only pre-B log");
  require(b_logs.size() == 2 && b_logs[0].level == LogLevel::notice && b_logs[0].msg == "to_b_1" &&
              b_logs[1].level == LogLevel::info && b_logs[1].tag == "to_b_2",
          "sink B survived non-LIFO destruction of sink A");
  require(direct == "before x=0\nreentrant_to_stderr\nreentrant_to_stderr\nafter_all\n",
          "re-entrant log bypasses sinks to stderr cleanly, got:\n" + direct);
}

void test_destructor_drains_in_flight() {
  std::mutex mu;
  std::condition_variable cv;
  bool entered = false;
  bool allow_exit = false;
  std::atomic<bool> callback_finished{false};

  auto sink = std::make_unique<ScopedLogSink>([&](LogLevel, std::string_view, std::string_view) {
    {
      std::lock_guard<std::mutex> lk(mu);
      entered = true;
    }
    cv.notify_all();
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return allow_exit; });
    callback_finished.store(true, std::memory_order_release);
  });

  std::thread logger([&] { warn("drain", "hold"); });
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return entered; });
  }
  std::atomic<bool> dtor_done{false};
  std::thread destroyer([&] {
    sink.reset();
    dtor_done.store(true, std::memory_order_release);
  });
  for (int i = 0; i < 100; ++i) std::this_thread::yield();
  require(!dtor_done.load(std::memory_order_acquire), "~ScopedLogSink must wait for in-flight callback");
  {
    std::lock_guard<std::mutex> lk(mu);
    allow_exit = true;
  }
  cv.notify_all();
  destroyer.join();
  logger.join();
  require(callback_finished.load(std::memory_order_acquire) && dtor_done.load(std::memory_order_acquire),
          "~ScopedLogSink returns only after in-flight callback completes");
}

void test_json_injection_preservation() {
  const std::string raw_tag = "tag\"quote\n";
  const std::string raw_msg = "line1\nline2\r\t\x01\"escaped\"\\slash";
  std::string captured_json;
  ScopedLogSink sink([&](LogLevel level, std::string_view tag, std::string_view msg) {
    const char* lvl = level == LogLevel::warn ? "warn" : (level == LogLevel::notice ? "notice" : "info");
    captured_json = nlohmann::json{{"level", lvl}, {"tag", tag}, {"msg", msg}}.dump();
  });
  warn(raw_tag, raw_msg);
  require(captured_json.find('\n') == std::string::npos && captured_json.find('\r') == std::string::npos,
          "serialized JSON stays single-line: " + captured_json);
  const nlohmann::json parsed = nlohmann::json::parse(captured_json);
  require(parsed["level"] == "warn" && parsed["tag"] == raw_tag && parsed["msg"] == raw_msg,
          "JSON round-trip preserves control/quote chars verbatim");
}

void test_locked_stderr_writes(const fs::path& scratch) {
  const std::string out = check::capture_stderr(scratch / "stderr_capture.log", [] {
    constexpr int k_threads = 8;
    constexpr int k_iters = 50;
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([t] {
        for (int i = 0; i < k_iters; ++i) {
          write_stderr_locked("thread_" + std::to_string(t) + "_iter_" + std::to_string(i) + "_end\n");
        }
      });
    }
    for (auto& th : threads) th.join();
  });
  int lines = 0;
  for (std::size_t pos = 0; pos < out.size();) {
    const std::size_t nl = out.find('\n', pos);
    require(nl != std::string::npos, "stderr line terminated");
    const std::string_view line(out.data() + pos, nl - pos);
    require(line.starts_with("thread_") && line.ends_with("_end"), "uncorrupted line: " + std::string(line));
    ++lines;
    pos = nl + 1;
  }
  require(lines == 8 * 50, "all locked stderr lines written");
}

}

int main() {
  return check::run("core_log", [] {
    const fs::path scratch = fs::temp_directory_path() / ("tela_core_log_" + std::to_string(os::process_id()));
    fs::create_directories(scratch);
    try {
      test_default_formatting(scratch);
      test_lifo_non_lifo_and_reentrancy(scratch);
      test_destructor_drains_in_flight();
      test_json_injection_preservation();
      test_locked_stderr_writes(scratch);
      std::error_code ec;
      fs::remove_all(scratch, ec);
    } catch (...) {
      std::error_code ec;
      fs::remove_all(scratch, ec);
      throw;
    }
  });
}
