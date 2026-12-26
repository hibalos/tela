#include "common/test_support.h"
#include "core/duty.h"
#include "core/perf.h"

#include <atomic>
#include <cmath>
#include <string>
#include <vector>

namespace {

using check::require;
using tela::gpu::DutyPacer;
using tela::gpu::DutyScope;
using tela::gpu::PaceWindow;

void test_quantized_convergence() {
  constexpr double k_win_tick_ms = 15.625;
  for (int duty : {10, 25, 50, 75, 80, 90, 95}) {
    for (double busy_ms : {5.0, 15.0, 20.0, 40.0}) {
      DutyPacer pacer(duty);
      double total_busy = 0.0;
      double total_slept = 0.0;
      double max_req = 0.0;
      for (int block = 0; block < 400; ++block) {
        total_busy += busy_ms;
        pacer.pace_elapsed(busy_ms, [&](double req_ms) {
          max_req = std::max(max_req, req_ms);
          require(req_ms >= DutyPacer::k_min_sleep_ms - 1e-9, "sleep request below k_min_sleep_ms");
          require(req_ms <= DutyPacer::k_sleep_chunk_ms + 1e-9, "sleep request exceeds k_sleep_chunk_ms");
          const double actual = std::ceil(req_ms / k_win_tick_ms) * k_win_tick_ms;
          total_slept += actual;
          return actual;
        });
      }
      const double actual_pct = 100.0 * total_busy / (total_busy + total_slept);
      require(std::abs(actual_pct - double(duty)) <= 1.5,
              "duty=" + std::to_string(duty) + " busy=" + std::to_string(busy_ms) +
                  " converged to " + std::to_string(actual_pct) + "%");
      require(max_req <= DutyPacer::k_sleep_chunk_ms + 1e-9, "chunk limit respected");
    }
  }
}

void test_debt_cap_credit_and_bounds() {
  {
    DutyPacer low(1);
    require(low.duty() == DutyPacer::k_min_duty, "duty below 10 clamps to 10");
    DutyPacer high(150);
    require(high.duty() == DutyPacer::k_max_duty - 1, "duty above 99 clamps to 99");
  }
  {
    DutyPacer pacer(10);
    double total_slept = 0.0;
    int chunks = 0;
    pacer.pace_elapsed(500.0, [&](double req_ms) {
      ++chunks;
      require(req_ms <= DutyPacer::k_sleep_chunk_ms + 1e-9, "capped debt still sleeps in <= 25ms chunks");
      total_slept += req_ms;
      return req_ms;
    });
    require(total_slept <= DutyPacer::k_max_debt_ms + 1e-9 && total_slept >= DutyPacer::k_max_debt_ms - DutyPacer::k_min_sleep_ms,
            "debt capped at k_max_debt_ms (2000ms), got " + std::to_string(total_slept));
    require(chunks >= 79 && chunks <= 80, "expected ~80 chunks for 2000ms cap, got " + std::to_string(chunks));
  }
  {
    DutyPacer pacer(50);
    pacer.pace_elapsed(16.0, [](double) { return 200.0; });
    require(std::abs(pacer.debt_ms() - (-DutyPacer::k_max_credit_ms)) < 1e-9,
            "oversleep credit clamps to -k_max_credit_ms (-64ms)");
    int sleeps = 0;
    pacer.pace_elapsed(60.0, [&](double req_ms) { ++sleeps; return req_ms; });
    require(sleeps == 0 && pacer.debt_ms() < 0.0, "credit absorbs subsequent busy blocks without sleeping");
  }
}

void test_stop_cancellation() {
  std::atomic<bool> stop{false};
  DutyPacer pacer(10, &stop);
  int chunks = 0;
  pacer.pace_elapsed(100.0, [&](double req_ms) {
    ++chunks;
    if (chunks == 3) stop.store(true, std::memory_order_release);
    return req_ms;
  });
  require(chunks == 3, "stop flag cancels sleep loop after current chunk, got " + std::to_string(chunks));
  require(pacer.debt_ms() > 800.0, "remaining debt stays accounted after early stop");
}

void test_scopes_and_perf_reset() {
  require(!tela::gpu::is_paced() && tela::gpu::active_pacer() == nullptr, "unpaced by default");
  {
    DutyScope noop(100);
    require(!tela::gpu::is_paced() && tela::gpu::active_pacer() == nullptr, "DutyScope(100) is zero-op");
    PaceWindow pw;
    require(!tela::gpu::is_paced(), "PaceWindow when unpaced is zero-op");
  }
  {
    DutyScope outer(60);
    require(tela::gpu::is_paced() && tela::gpu::active_pacer()->duty() == 60, "outer DutyScope(60) installs pacer");
    require(!tela::gpu::active_pacer()->is_armed(), "pacer starts disarmed");
    {
      PaceWindow w1;
      require(tela::gpu::active_pacer()->is_armed(), "PaceWindow arms pacer");
      {
        PaceWindow w2;
        require(tela::gpu::active_pacer()->is_armed(), "nested PaceWindow keeps pacer armed");
      }
      require(tela::gpu::active_pacer()->is_armed(), "exiting inner PaceWindow preserves outer arm");
    }
    require(!tela::gpu::active_pacer()->is_armed(), "exiting outer PaceWindow disarms pacer");
    {
      DutyScope inner(30);
      require(tela::gpu::active_pacer()->duty() == 30, "nested DutyScope overrides slot");
    }
    require(tela::gpu::active_pacer()->duty() == 60, "exiting nested DutyScope restores outer pacer");
  }
  require(!tela::gpu::is_paced() && tela::gpu::active_pacer() == nullptr, "exiting outer DutyScope clears slot");

  {
    DutyScope scope(50);
    const std::string s = tela::perf::state().format_summary({});
    require(s.find("gpu_limit=50%") != std::string::npos, "DutyScope(50) surfaces gpu_limit=50% in perf summary");
  }
  require(tela::perf::state().format_summary({}).find("gpu_limit=") == std::string::npos,
          "exiting DutyScope omits gpu_limit from perf summary");
}

}

int main() {
  return check::run("core_duty", [] {
    test_quantized_convergence();
    test_debt_cap_credit_and_bounds();
    test_stop_cancellation();
    test_scopes_and_perf_reset();
  });
}
