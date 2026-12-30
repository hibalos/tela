#include "common/test_support.h"
#include "core/os.h"
#include "gpu/memory_plan.h"
#include "gpu/profile_types.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;
namespace gpu = tela::gpu;
namespace vram = tela::vram;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();

void test_wsl_osrelease_and_concurrent_is_wsl() {
  using os::detail::is_wsl_osrelease;
  require(is_wsl_osrelease("5.15.153.1-microsoft-standard-WSL2\n"), "standard WSL2 osrelease");
  require(is_wsl_osrelease("6.6.36-MICROSOFT-standard\r\n"), "uppercase MICROSOFT with CRLF");
  require(is_wsl_osrelease("6.6.0-custom-WsL-kernel"), "mixed-case WSL substring");
  require(is_wsl_osrelease("Linux version 5.15.153.1-microsoft-standard-WSL2 (root@build) #1 SMP"),
          "/proc/version WSL2 string detected");
  constexpr char k_embedded_nul[] = "6.6.0\0microsoft-wsl2";
  require(is_wsl_osrelease(std::string_view(k_embedded_nul, sizeof(k_embedded_nul) - 1)),
          "embedded NUL before microsoft still detected");
  require(!is_wsl_osrelease("6.8.0-49-generic\n"), "native Linux kernel is not WSL");
  require(!is_wsl_osrelease(""), "empty osrelease is not WSL");

  const bool expected = os::is_wsl();
  require(os::is_wddm_host() == (os::k_is_windows || expected), "is_wddm_host matches k_is_windows || is_wsl");

  constexpr int k_threads = 16;
  std::barrier start(k_threads);
  std::array<bool, k_threads> ok{};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      start.arrive_and_wait();
      bool all_match = true;
      for (int i = 0; i < 256; ++i) {
        all_match = all_match && (os::is_wsl() == expected) &&
                    (os::is_wddm_host() == (os::k_is_windows || expected));
      }
      ok[static_cast<std::size_t>(t)] = all_match;
    });
  }
  for (std::thread& w : workers) w.join();
  for (bool v : ok) require(v, "16-thread os::is_wsl() / is_wddm_host() returns consistent cached result");

  require(os::detail::supports_vmm_ram_parking(true, false), "native Linux supports VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(true, true), "WSL2 disables VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(false, false), "non-Linux disables Linux VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(false, true), "non-Linux WSL flag disables VMM RAM parking");
}

void test_resolve_is_wddm_truth_table() {
  require(gpu::resolve_is_wddm(true, false, false, 0), "Windows discrete WDDM");
  require(!gpu::resolve_is_wddm(true, false, false, 1), "Windows discrete TCC is not WDDM");
  require(!gpu::resolve_is_wddm(true, false, true, 0), "Windows integrated UMA is not WDDM");
  require(gpu::resolve_is_wddm(false, true, false, 0), "WSL2 discrete is WDDM");
  require(!gpu::resolve_is_wddm(false, true, true, 0), "WSL2 integrated UMA is not WDDM");
  require(!gpu::resolve_is_wddm(false, false, false, 0), "native Linux discrete is not WDDM");
}

void test_vram_floors_4gb_to_96gb() {
  struct Tier {
    std::size_t vram_gb;
    std::size_t expect_wddm_mib;
  };
  constexpr Tier tiers[] = {
      {4, 448}, {6, 640}, {8, 640}, {10, 960}, {12, 960}, {15, 1280}, {16, 1280}, {24, 1280}, {32, 1280}, {96, 1280},
  };
  for (const Tier& t : tiers) {
    const std::size_t total = t.vram_gb * GiB;
    const std::size_t wddm_steady = vram::steady_floor_bytes(true, total);
    require(wddm_steady == t.expect_wddm_mib * MiB, "WDDM steady floor matches tier");
    for (std::size_t free_b : {2 * GiB, total / 2, total}) {
      const std::size_t wddm_startup = vram::startup_floor_bytes(true, free_b, total);
      require(wddm_startup >= wddm_steady, "WDDM startup floor >= steady floor (no inversion)");
      const std::size_t linux_startup = vram::startup_floor_bytes(false, free_b, total);
      require(linux_startup == vram::safety_bytes(free_b), "native Linux startup floor matches safety_bytes");
      require(linux_startup >= vram::steady_floor_bytes(false, total), "native Linux startup >= steady");
    }
    require(vram::steady_floor_bytes(false, total) == 128 * MiB, "native Linux steady floor is 128 MiB");
    require(vram::steady_floor_bytes(true, total, 700 * MiB) == 700 * MiB, "explicit reserve overrides steady floor");
    require(vram::startup_floor_bytes(true, total, total, 700 * MiB) == 700 * MiB,
            "explicit reserve overrides startup floor");
  }
}

void test_cma_total_clamps_bogus_cma_free_and_pin_base() {
  using os::detail::apply_linux_cma_free_adjustment;
  using os::detail::CmaMemInfo;
  using os::detail::effective_linux_cma_free_bytes;
  using os::detail::parse_proc_meminfo_cma_bytes;
  using os::detail::pin_limit_base_bytes;

  // Live Linux bug: CmaTotal: 0 kB with bogus CmaFree: 943572 kB (~921 MiB).
  constexpr std::string_view k_bogus =
      "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\nCmaTotal: 0 kB\nCmaFree: 943572 kB\n";
  const CmaMemInfo bogus = parse_proc_meminfo_cma_bytes(k_bogus);
  require(bogus.has_total && bogus.total_bytes == 0 && bogus.free_bytes == 943572u * 1024u,
          "parses both CmaTotal=0 and CmaFree=943572 kB");
  require(effective_linux_cma_free_bytes(bogus) == 0, "CmaTotal=0 clamps bogus CmaFree to 0");
  require(apply_linux_cma_free_adjustment(16 * GiB, bogus) == 16 * GiB,
          "CmaTotal=0 with bogus CmaFree=921 MiB must NOT subtract 921 MiB from available");

  // Real CMA reservation: CmaTotal: 8 GiB, CmaFree: 2 GiB.
  constexpr std::string_view k_real =
      "MemTotal: 33554432 kB\nCmaTotal: 8388608 kB\nCmaFree: 2097152 kB\n";
  const CmaMemInfo real = parse_proc_meminfo_cma_bytes(k_real);
  require(real.has_total && real.total_bytes == 8 * GiB && real.free_bytes == 2 * GiB,
          "parses real CmaTotal=8 GiB and CmaFree=2 GiB");
  require(effective_linux_cma_free_bytes(real) == 2 * GiB, "CmaTotal=8 GiB preserves CmaFree=2 GiB");
  require(apply_linux_cma_free_adjustment(20 * GiB, real) == 18 * GiB,
          "real CmaFree=2 GiB subtracted from available");
  require(pin_limit_base_bytes(32 * GiB, real.total_bytes) == 24 * GiB,
          "pin_limit_base_bytes deducts CmaTotal=8 GiB from 32 GiB total");
  require(pin_limit_base_bytes(8 * GiB, 10 * GiB) == 0, "pin_limit_base_bytes saturates at 0");

  // Missing CmaTotal falls back to CmaFree with 256 MiB threshold.
  constexpr std::string_view k_no_total = "MemAvailable: 16777216 kB\r\nCmaFree:   524288 kB\r\n";
  const CmaMemInfo no_total = parse_proc_meminfo_cma_bytes(k_no_total);
  require(!no_total.has_total && no_total.free_bytes == 512 * MiB, "CRLF CmaFree parsed without CmaTotal");
  require(apply_linux_cma_free_adjustment(10 * GiB, no_total) == 10 * GiB - 512 * MiB,
          "missing CmaTotal still subtracts CmaFree >= 256 MiB");
  require(apply_linux_cma_free_adjustment(10 * GiB, 256 * MiB - 1024) == 10 * GiB,
          "CmaFree < 256 MiB threshold subtracts nothing");
  require(apply_linux_cma_free_adjustment(128 * MiB, 512 * MiB) == 0,
          "CmaFree > MemAvailable saturates at 0");
}

void test_wsl2_wddm_host_capacity_cartesian_matrix() {
  const os::HostMemInfo mem64{64 * GiB, 52 * GiB, 52 * GiB, 0};
  require(os::host_pin_free_bytes(mem64, 0, std::nullopt, false, false) == 48 * GiB,
          "native Linux 64 GiB grants 75% host pin cap");
  require(os::host_pin_free_bytes(mem64, 0, std::nullopt, false, true) == 30 * GiB,
          "WSL2 64 GiB enforces 50% minus 2 GiB OS pool reserve = 30 GiB");

  const os::HostMemInfo win32{32 * GiB, 28 * GiB, 28 * GiB, 0};
  require(os::host_pin_free_bytes(win32, 0, std::nullopt, true, false, std::nullopt) == 14 * GiB,
          "Windows 32 GiB without DXGI uses 50% minus 2 GiB OS pool reserve = 14 GiB");
  require(os::host_pin_free_bytes(win32, 0, std::nullopt, true, false, 11 * GiB) == 11 * GiB,
          "Windows 32 GiB caps pin budget to DXGI non-local budget");
  require(os::host_pin_free_bytes(win32, 0, std::nullopt, true, false, 20 * GiB) == 14 * GiB,
          "DXGI non-local budget larger than static ceiling clamps to 14 GiB");
  require(os::host_pin_free_bytes(win32, 0, 20 * GiB, true, false, 11 * GiB) == 20 * GiB,
          "explicit pin limit overrides DXGI non-local budget");

  // Full Cartesian matrix across RAM tiers x WDDM/Linux x cgroup x CMA x --ram-budget x live/plan x pin overrides.
  constexpr std::size_t k_ram_tiers[] = {4 * GiB, 8 * GiB, 16 * GiB, 32 * GiB, 64 * GiB, 128 * GiB};
  constexpr std::size_t k_cma_totals[] = {0, 8 * GiB};
  constexpr std::size_t k_cg_limits[] = {k_max, 12 * GiB, 48 * GiB};
  constexpr std::size_t k_ram_budgets[] = {0, 10 * GiB, 256 * GiB};
  const std::array<std::optional<std::size_t>, 3> k_pin_overrides{{std::nullopt, std::size_t{0}, 6 * GiB}};

  int cells = 0;
  for (std::size_t ram_total : k_ram_tiers) {
    for (bool wddm_host : {false, true}) {
      for (std::size_t cma_total : k_cma_totals) {
        for (std::size_t cg_lim : k_cg_limits) {
          const os::detail::CgroupMemCap cg{cg_lim, cg_lim == k_max ? k_max : (cg_lim * 3) / 4};
          for (std::size_t budget_cap : k_ram_budgets) {
            for (const auto& pin_override : k_pin_overrides) {
              const os::HostMemInfo raw{ram_total, (ram_total * 3) / 4, (ram_total * 3) / 4, 0};
              const os::HostCapacity plan_cap = os::detail::finalize_host_capacity(
                  raw, cg, cma_total, budget_cap, 256 * MiB, pin_override, false, wddm_host);
              const os::HostCapacity live_cap = os::detail::finalize_host_capacity(
                  raw, cg, cma_total, budget_cap, 256 * MiB, pin_override, true, wddm_host);
              ++cells;

              require(plan_cap.pin_limit_bytes == live_cap.pin_limit_bytes,
                      "live and plan finalize_host_capacity agree on pin_limit_bytes");
              require(plan_cap.pin_headroom_bytes == live_cap.pin_headroom_bytes,
                      "live and plan finalize_host_capacity agree on pin_headroom_bytes");
              require(plan_cap.budget_cap_bytes == budget_cap && live_cap.budget_cap_bytes == budget_cap,
                      "budget_cap_bytes preserved identically");
              if (cg_lim < k_max) {
                require(live_cap.cgroup_available_bytes == std::optional<std::size_t>(cg.available),
                        "cgroup_available_bytes populated when cgroup is active");
                require(plan_cap.memory.total_bytes == std::min(ram_total, cg_lim),
                        "plan total_bytes clamped by cgroup limit, never mutated by --ram-budget");
              } else {
                require(!live_cap.cgroup_available_bytes.has_value(), "uncapped host has no cgroup_available_bytes");
                require(plan_cap.memory.total_bytes == ram_total,
                        "uncapped host total_bytes never mutated by --ram-budget");
              }
              if (pin_override.has_value()) {
                require(live_cap.pin_limit_bytes == *pin_override, "explicit pin override respected");
              } else if (cma_total >= ram_total) {
                require(live_cap.pin_limit_bytes == 0, "CmaTotal >= total_ram yields 0 pin limit, never SIZE_MAX");
              } else {
                const std::size_t non_cma = ram_total - cma_total;
                const std::size_t cg_tot = std::min(ram_total, cg_lim);
                const std::size_t eff_tot = budget_cap > 0 ? std::min(cg_tot, budget_cap) : cg_tot;
                const std::size_t expect = os::host_pin_limit_for_total(std::min(non_cma, eff_tot), wddm_host);
                require(live_cap.pin_limit_bytes == expect, "pin_limit matches min(non_cma, cgroup, budget)");
              }
            }
          }
        }
      }
    }
  }
  require(cells == 6 * 2 * 2 * 3 * 3 * 3, "verified all 648 Cartesian host capacity cells");
}

void test_iommu_and_pagefile_helpers() {
  require(os::detail::is_translating_iommu_type("DMA"), "DMA is translating");
  require(os::detail::is_translating_iommu_type("  DMA-FQ\n"), "DMA-FQ is translating");
  require(!os::detail::is_translating_iommu_type("identity"), "identity is not translating");

  const fs::path root = check::scratch("iommu_synth");
  std::error_code ec;
  fs::remove_all(root, ec);
  const fs::path dev = root / "pci_0000_01_00_0";
  fs::create_directories(dev / "iommu_group");
  {
    std::ofstream(dev / "vendor") << "0x10de\n";
    std::ofstream(dev / "class") << "0x030000\n";
    std::ofstream(dev / "iommu_group" / "type") << "identity\n";
  }
  require(!os::detail::sysfs_gpu_iommu_is_translating(root), "identity IOMMU returns false");
  { std::ofstream(dev / "iommu_group" / "type") << "DMA-FQ\n"; }
  require(os::detail::sysfs_gpu_iommu_is_translating(root), "DMA-FQ IOMMU returns true");
  fs::remove_all(root, ec);

  require(os::detail::pagefile_drive(L"\\??\\c:\\pagefile.sys") == std::optional<wchar_t>(L'C'),
          "pagefile_drive parses lowercase NT drive");
  require(!os::detail::pagefile_drive(L"\\Device\\HarddiskVolume1\\pagefile.sys").has_value(),
          "pagefile_drive ignores driveless NT path");
  const os::detail::Pagefile pf[] = {
      {4 * GiB, 16 * GiB, 10 * GiB, L'C'},
      {2 * GiB, 6 * GiB, 10 * GiB, L'C'},
      {1 * GiB, 5 * GiB, 20 * GiB, L'D'},
  };
  require(os::detail::pagefile_growth_bytes(pf) == (6 * GiB) + (4 * GiB),
          "pagefile_growth_bytes aggregates per drive and leaves 4 GiB drive reserve");
}

}  // namespace

int main() {
  return check::run("wsl2_wddm_matrix", [] {
    test_wsl_osrelease_and_concurrent_is_wsl();
    test_resolve_is_wddm_truth_table();
    test_vram_floors_4gb_to_96gb();
    test_cma_total_clamps_bogus_cma_free_and_pin_base();
    test_wsl2_wddm_host_capacity_cartesian_matrix();
    test_iommu_and_pagefile_helpers();
  });
}
