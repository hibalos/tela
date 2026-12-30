#include "common/test_support.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/ring.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace {

using check::require;
namespace os = tela::os;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();

void test_host_budget_matrix_8_to_128_gib() {
  constexpr std::size_t tiers_gb[] = {8, 16, 24, 32, 48, 64, 96, 128};
  for (std::size_t gb : tiers_gb) {
    const std::size_t total = gb * GiB;
    const std::size_t avail = (total * 3) / 4;
    const os::HostMemInfo mem{total, avail, avail, 0};

    const std::size_t reserve = os::host_reserve_bytes(total);
    require(reserve >= 512 * MiB && reserve <= 4 * GiB, "host_reserve_bytes within [512 MiB, 4 GiB]");
    require(os::host_alloc_headroom_bytes(mem) == avail - reserve, "uncapped headroom = avail - reserve");

    const std::size_t linux_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, false, false);
    const std::size_t wsl_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, false, true);
    const std::size_t win_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, true, false);
    const std::size_t wddm_reserve = std::clamp(total / 16, std::size_t(1) * GiB, std::size_t(2) * GiB);
    require(linux_pin == (total / 4) * 3, "Linux pin limit = 75% total");
    require(wsl_pin == total / 2 - wddm_reserve, "WSL2 pin limit = 50% total - OS pool reserve");
    require(win_pin <= wsl_pin && win_pin > 0, "Windows pin limit <= WSL2 pool-reserved limit with commit guard");
  }
  std::size_t prev_wddm = 0;
  for (std::size_t mb = 512; mb <= 16384; mb += 256) {
    const std::size_t lim = os::host_pin_limit_for_total(mb * MiB, true);
    require(lim >= prev_wddm, "WDDM host_pin_limit_for_total is monotonic non-decreasing across 512 MiB..16 GiB");
    prev_wddm = lim;
  }
}

void test_ram_budget_never_mutates_total_or_inflates_reserve() {
  check::EnvGuard env_guard("TELA_RAM_BUDGET");
  os::unset_env("TELA_RAM_BUDGET");
  os::clear_host_ram_budget_bytes();
  struct Reset {
    ~Reset() noexcept { os::clear_host_ram_budget_bytes(); }
  } reset;

  const os::HostCapacity base = os::host_capacity();
  const os::HostMemInfo base_info = os::host_mem_info();
  const std::size_t base_reserve = os::host_reserve_bytes(base_info.total_bytes);
  const std::size_t base_headroom = os::host_pin_headroom_bytes();
  require(base.memory.total_bytes > 0 && base_info.total_bytes == base.memory.total_bytes,
          "baseline total_bytes populated");

  const std::size_t huge_budget = std::max<std::size_t>(base_info.total_bytes * 4, 256 * GiB);
  os::set_host_ram_budget_bytes(huge_budget);
  const os::HostCapacity after_huge = os::host_capacity();
  const os::HostMemInfo info_huge = os::host_mem_info();
  require(after_huge.memory.total_bytes == base.memory.total_bytes,
          "--ram-budget larger than RAM must NEVER mutate host_capacity().memory.total_bytes");
  require(info_huge.total_bytes == base_info.total_bytes,
          "--ram-budget larger than RAM must NEVER mutate host_mem_info().total_bytes");
  require(after_huge.budget_cap_bytes == huge_budget, "budget_cap_bytes stores explicit --ram-budget");
  require(os::host_pin_headroom_bytes() == base_headroom &&
              os::host_reserve_bytes(info_huge.total_bytes) == base_reserve,
          "--ram-budget larger than RAM must NEVER inflate host_reserve_bytes");

  const std::size_t small_budget = 2 * GiB;
  os::set_host_ram_budget_bytes(small_budget);
  const os::HostCapacity after_small = os::host_capacity();
  const os::HostMemInfo info_small = os::host_mem_info();
  require(after_small.memory.total_bytes == base.memory.total_bytes,
          "--ram-budget smaller than RAM must NEVER mutate host_capacity().memory.total_bytes");
  require(info_small.total_bytes == base_info.total_bytes,
          "--ram-budget smaller than RAM must NEVER mutate host_mem_info().total_bytes");
  require(after_small.budget_cap_bytes == small_budget, "budget_cap_bytes stores tight --ram-budget");
  require(info_small.available_bytes <= small_budget && info_small.commit_available_bytes <= small_budget,
          "tight --ram-budget still caps available/commit between Wave D and Wave E");
  require(os::host_pin_headroom_bytes() <= base_headroom, "tight --ram-budget never inflates pin headroom");
}

void test_lifted_budget_parse_over_1_tib() {
  require(tela::parse::budget_bytes("ram-budget", "2048gb") == 2048 * GiB, "2048gb (2 TiB) accepted");
  require(tela::parse::budget_bytes("vram-budget", "4096gib") == 4096 * GiB, "4096gib (4 TiB) accepted");
  require(tela::parse::budget_bytes("ram-budget", "1.5gb") == (3 * GiB) / 2, "1.5gb exact");
  require(tela::parse::budget_bytes("ram-budget", "auto") == 0, "auto returns 0");
  require(!check::error_of([] { (void)tela::parse::budget_bytes("ram-budget", "1e30gb"); }).empty(),
          "overflow past size_t throws");
}

void test_vmm_grow_step_wddm_settle_and_pin_slices() {
  constexpr std::size_t k_2m = 2 * MiB, k_4m = 4 * MiB, k_16m = 16 * MiB, k_64m = 64 * MiB;
  require(tela::choose_vmm_grow_step_bytes(0, k_16m, k_2m, false) == 0, "0 remain -> 0");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, 0, true) == 0, "0 gran -> 0");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, false) == k_2m, "Linux chunk=0 -> gran");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, false) == k_16m, "Linux keeps 16 MiB chunk");
  require(tela::choose_vmm_grow_step_bytes(k_16m, k_64m, k_2m, false) == k_16m, "Linux caps chunk to remain");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 3 * MiB, k_2m, false) == k_4m, "Linux rounds up to gran");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, true) == k_2m, "WDDM elastic caps step to 2 MiB");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, true, false) == 32 * MiB,
          "WDDM static caps step to 32 MiB");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_64m, 3 * MiB, true, false) == 30 * MiB,
          "WDDM static aligns cap down to multiple of granularity");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_4m, true) == k_4m, "WDDM honors gran > 2 MiB");
  const std::size_t huge = k_max - (k_2m - 1);
  require(tela::choose_vmm_grow_step_bytes(huge, huge, k_2m, true) == k_2m, "WDDM SIZE_MAX safe");
  require(tela::choose_vmm_grow_step_bytes(huge, huge, k_2m, false) == huge, "Linux SIZE_MAX safe");

  require(!tela::needs_wddm_regrow_settle(false, true, 10 * MiB, 100 * MiB), "non-WDDM never settles");
  require(!tela::needs_wddm_regrow_settle(true, false, 10 * MiB, 100 * MiB), "no prior unmap -> no settle");
  require(tela::needs_wddm_regrow_settle(true, true, 163 * MiB, 100 * MiB), "63 MiB cushion triggers WDDM settle");
  require(!tela::needs_wddm_regrow_settle(true, true, 164 * MiB, 100 * MiB), "64 MiB cushion passes without settle");

  const auto s5g = tela::cuda::plan_pin_slices(5 * GiB, 4096);
  require(s5g.size() == 3 && s5g[0].offset_bytes == 0 && s5g[0].bytes == 2 * GiB &&
              s5g[1].offset_bytes == 2 * GiB && s5g[1].bytes == 2 * GiB &&
              s5g[2].offset_bytes == 4 * GiB && s5g[2].bytes == 1 * GiB,
          "5 GiB splits into 2+2+1 GiB slices");
  require(tela::cuda::plan_pin_slices(32 * GiB, 4096).size() == 16, "32 GiB splits into 16 slices");
  require(tela::cuda::plan_pin_slices(512 * GiB, 4096).size() == 256, "512 GiB hits 256-slice cap cleanly");
  require(tela::cuda::plan_pin_slices(514 * GiB, 4096).empty(), ">256 slices rejected");
  require(tela::cuda::plan_pin_slices(0, 4096).empty(), "0 bytes produces empty slice plan");
}

void test_exhausted_avail_and_pin_ceiling_budget_cap() {
  os::HostMemInfo exhausted_ram{16 * GiB, 0, 8 * GiB, 0};
  os::detail::apply_ram_budget_cap(exhausted_ram, 4 * GiB);
  require(exhausted_ram.available_bytes == 0 && exhausted_ram.commit_available_bytes == 4 * GiB,
          "BUG #1: exhausted available_bytes == 0 with total_bytes > 0 must stay 0 under --ram-budget");

  os::HostMemInfo exhausted_commit{16 * GiB, 8 * GiB, 0, 512 * MiB};
  os::detail::apply_ram_budget_cap(exhausted_commit, 4 * GiB);
  require(exhausted_commit.available_bytes == 4 * GiB && exhausted_commit.commit_available_bytes == 0 &&
              exhausted_commit.reclaimable_ws_bytes == 512 * MiB,
          "BUG #1: exhausted commit_available_bytes == 0 with total_bytes > 0 must stay 0 under --ram-budget");

  os::HostMemInfo unknown_host{0, 0, 0, 0};
  os::detail::apply_ram_budget_cap(unknown_host, 4 * GiB);
  require(unknown_host.available_bytes == 4 * GiB && unknown_host.commit_available_bytes == 4 * GiB,
          "total_bytes == 0 fallback uses cap_avail");

  check::EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
  check::EnvGuard ram_guard("TELA_RAM_BUDGET");
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_RAM_BUDGET");
  const bool wddm_host = os::is_wddm_host();
  const std::size_t uncapped = os::host_capacity().pin_limit_bytes;
  {
    os::ScopedRamBudget cap_1g(1 * GiB);
    const std::size_t capped_1g = os::host_capacity().pin_limit_bytes;
    const std::size_t expect_1g = wddm_host ? (512 * MiB) : (768 * MiB);
    require(capped_1g <= expect_1g && (os::host_mem_info().total_bytes <= 1 * GiB || capped_1g < uncapped),
            "BUG #2: host_capacity().pin_limit_bytes clamps total_bytes to budget_cap_bytes");
    require(os::probe_host_budget(true).pin_free_bytes <= capped_1g,
            "BUG #2: probe_host_budget().pin_free_bytes respects budget_cap_bytes");
  }
  {
    os::ScopedRamBudget cap_huge(std::size_t(1) << 44);
    require(os::host_capacity().pin_limit_bytes == uncapped,
            "host_capacity().pin_limit_bytes never inflates beyond physical total_bytes");
  }
}

}  // namespace

int main() {
  return check::run("host_budget_matrix", [] {
    test_host_budget_matrix_8_to_128_gib();
    test_ram_budget_never_mutates_total_or_inflates_reserve();
    test_lifted_budget_parse_over_1_tib();
    test_vmm_grow_step_wddm_settle_and_pin_slices();
    test_exhausted_avail_and_pin_ceiling_budget_cap();
  });
}
