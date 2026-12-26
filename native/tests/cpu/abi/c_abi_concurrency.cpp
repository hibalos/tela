#include "common/test_support.h"
#include "tela/engine.h"
#include "tela/w4a4_c.h"

#include <atomic>
#include <barrier>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using check::require;

void test_c_abi_thread_isolation_and_driverless() {
  constexpr int k_threads = 8;
  constexpr int k_iters = 32;
  std::barrier sync_point(k_threads);
  std::atomic<int> failures{0};
  std::mutex err_mu;
  std::string first_failure;

  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_failure.empty()) first_failure = msg;
  };

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      const std::string opt = "abi-mt-unknown-t" + std::to_string(tid) + "=1";
      const char* opts[1] = {opt.c_str()};
      const std::string marker = "abi-mt-unknown-t" + std::to_string(tid);
      const int bad_n = 8 * tid + 1;
      const std::string bad_n_str = "n (" + std::to_string(bad_n) + ")";
      int dummy = 0;

      for (int it = 0; it < k_iters; ++it) {
        sync_point.arrive_and_wait();

        tela_engine* eng = tela_open(opts, 1);
        const char* err_open = tela_error(nullptr);
        if (eng != nullptr || !err_open || std::string(err_open).find(marker) == std::string::npos) {
          record_fail("tela_open thread_local error leaked/mismatched on tid=" + std::to_string(tid) + ": " +
                      (err_open ? err_open : "<null>"));
        }

        sync_point.arrive_and_wait();

        const int set_rc = tela_set(nullptr, opts, 1);
        const char* err_set = tela_error(nullptr);
        if (set_rc == 0 || !err_set || std::string(err_set).find("tela_set") == std::string::npos) {
          record_fail("tela_set(NULL) unexpected error on tid=" + std::to_string(tid));
        }

        sync_point.arrive_and_wait();

        const int rc_w4 = (tid % 2 == 0)
                              ? tela_w4a4_linear(&dummy, nullptr, nullptr, &dummy, &dummy, nullptr, nullptr, &dummy,
                                                 &dummy, 16, 16, bad_n, 256, 0, 256, nullptr)
                              : tela_w4a8_linear(&dummy, nullptr, nullptr, &dummy, &dummy, nullptr, nullptr, &dummy,
                                                 &dummy, 16, 16, bad_n, 256, 0, 256, nullptr);
        const char* err_w4 = tela_w4a4_last_error();
        if (rc_w4 == 0 || !err_w4 || std::string(err_w4).find(bad_n_str) == std::string::npos) {
          record_fail("tela_w4a4_last_error leaked/mismatched on tid=" + std::to_string(tid) + ": " +
                      (err_w4 ? err_w4 : "<null>"));
        }

        sync_point.arrive_and_wait();

        if (tid % 2 == 0) {
          const int ok_rc =
              tela_w4a4_linear(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                               0, 64, 256, 0, 256, nullptr);
          if (ok_rc != 0 || std::strlen(tela_w4a4_last_error()) != 0) {
            record_fail("tela_w4a4_linear(m=0) did not clear thread-local error on tid=" + std::to_string(tid));
          }
        } else {
          const char* still = tela_w4a4_last_error();
          if (!still || std::string(still).find(bad_n_str) == std::string::npos) {
            record_fail("peer thread cleared our tela_w4a4_last_error on tid=" + std::to_string(tid));
          }
        }
      }
    });
  }
  for (std::thread& th : threads) th.join();
  require(failures.load() == 0, "c_abi_concurrency failed: " + first_failure);
}

}  // namespace

int main() {
  return check::run("c_abi_concurrency", [] {
    test_c_abi_thread_isolation_and_driverless();
  });
}
