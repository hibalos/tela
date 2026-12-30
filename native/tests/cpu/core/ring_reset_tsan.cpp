#include "common/test_support.h"
#include "core/admission.h"
#include "core/ring_feeder.h"
#include "core/tier_plan.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using check::require;
using namespace tela;

void test_ring_feeder_reset_mt() {
  constexpr int k_workers = 8;
  constexpr int k_passes = 6;
  constexpr int k_pieces = 8;
  constexpr int k_slots = 2;

  std::barrier sync_start(k_workers);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_workers);

  for (int w = 0; w < k_workers; ++w) {
    threads.emplace_back([&, w] {
      try {
        sync_start.arrive_and_wait();
        std::atomic<int> seen{0};
        RingFeeder feeder(k_pieces, k_slots, [&](int piece) {
          seen.fetch_add(piece + 1, std::memory_order_relaxed);
        });
        for (int pass = 0; pass < k_passes; ++pass) {
          feeder.prefetch();
          for (int p = 0; p < k_pieces; ++p) {
            feeder.wait_issued(p);
            if (p == 0 && (pass & 1) == 1 && (w & 1) == 0) {
              bool rejected = false;
              try {
                feeder.reset();
              } catch (const std::logic_error&) {
                rejected = true;
              }
              if (!rejected) failures.fetch_add(1, std::memory_order_relaxed);
            }
            feeder.notify_released(p + 1, true);
          }
          feeder.reset();
        }
        feeder.stop();
        const int want = k_passes * (k_pieces * (k_pieces + 1) / 2);
        if (seen.load(std::memory_order_relaxed) != want) failures.fetch_add(1, std::memory_order_relaxed);
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : threads) t.join();
  require(failures.load() == 0, "RingFeeder::reset multi-thread passes must succeed with 0 races");
}

void test_ring_feeder_error_surfaces_on_reset() {
  std::atomic<bool> fail_pass{true};
  std::atomic<int> pass2_count{0};
  RingFeeder feeder(4, 2, [&](int piece) {
    if (fail_pass.load(std::memory_order_acquire) && piece == 2) {
      throw std::runtime_error("injected_feeder_io_error");
    }
    if (!fail_pass.load(std::memory_order_acquire)) {
      pass2_count.fetch_add(1, std::memory_order_relaxed);
    }
  });
  feeder.prefetch();
  feeder.wait_issued(0);
  feeder.notify_released(1, false);
  bool caught_wait = false;
  try {
    feeder.wait_issued(2);
  } catch (const std::runtime_error& e) {
    caught_wait = std::string(e.what()).find("injected_feeder_io_error") != std::string::npos;
  }
  require(caught_wait, "wait_issued surfaced injected feeder error");
  require(feeder.has_error(), "has_error() reports pending feeder error");

  bool caught_reset = false;
  try {
    feeder.reset();
  } catch (const std::runtime_error& e) {
    caught_reset = std::string(e.what()).find("injected_feeder_io_error") != std::string::npos;
  }
  require(caught_reset, "RingFeeder::reset surfaced real upload error instead of logic_error");
  require(!feeder.has_error(), "has_error() cleared after reset()");

  fail_pass.store(false, std::memory_order_release);
  feeder.prefetch();
  for (int p = 0; p < 4; ++p) {
    feeder.wait_issued(p);
    feeder.notify_released(p + 1, true);
  }
  feeder.reset();
  feeder.stop();
  require(pass2_count.load() == 4, "RingFeeder recovered cleanly for pass 2 after error reset");
}

void test_tier_plan_ledger_mt() {
  constexpr std::size_t MiB = std::size_t(1) << 20;
  constexpr std::size_t GiB = std::size_t(1) << 30;
  constexpr int k_threads = 12;

  admission::Limit ram_lim{.resource = {admission::ResourceKind::ram, 0},
                           .account = {.free_bytes = 64 * GiB, .floor_bytes = 0, .cap_bytes = 64 * GiB}};
  admission::Limit pin_lim{.resource = {admission::ResourceKind::pin, 0},
                           .account = {.free_bytes = 12 * GiB, .floor_bytes = 0, .cap_bytes = 12 * GiB}};
  admission::Ledger ledger({ram_lim, pin_lim});

  std::vector<core::PieceSpec> pieces(16, core::PieceSpec{480 * MiB, 0});
  std::barrier start_gate(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);

  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&] {
      try {
        start_gate.arrive_and_wait();
        for (int iter = 0; iter < 8; ++iter) {
          core::TierPlan plan = core::plan_tiers(
              pieces, core::TierPlanInput{.vram_budget_bytes = 0, .host_pin_budget_bytes = 16 * GiB});
          std::vector<admission::Ledger::Grant> grants;
          constexpr admission::Resource k_ram{admission::ResourceKind::ram, 0};
          constexpr admission::Resource k_pin{admission::ResourceKind::pin, 0};
          for (std::size_t si = 0; si < plan.slabs.size(); ++si) {
            const admission::Amount reqs[2] = {{k_ram, plan.slabs[si].bytes, 0}, {k_pin, plan.slabs[si].bytes, 0}};
            try {
              grants.push_back(ledger.reserve(reqs));
            } catch (const admission::Exhausted&) {
              (void)core::spill_tier1_from_slab(plan, si);
              break;
            }
          }
          grants.clear();
        }
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : threads) t.join();
  require(failures.load() == 0, "concurrent tier_plan + admission::Ledger reserve/teardown succeeded");
  ledger.verify();
  const auto snap = ledger.snapshot();
  require(snap.healthy, "ledger healthy after MT stress");
  for (const auto& lim : snap.limits) {
    require(lim.account.owned_bytes == 0 && lim.account.pending_bytes == 0, "zero leaked grants after MT stress");
  }
}

}  // namespace

int main() {
  return check::run("ring_reset_tsan", [] {
    test_ring_feeder_reset_mt();
    test_ring_feeder_error_surfaces_on_reset();
    test_tier_plan_ledger_mt();
  });
}
