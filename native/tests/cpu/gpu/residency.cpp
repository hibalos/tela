#include "common/test_support.h"
#include "core/os.h"
#include "models/common/codec_retain.h"
#include "gpu/memory_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace os = tela::os;
namespace vram = tela::vram;
using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t gib_tenths(std::size_t tenths) noexcept { return (tenths * GiB) / 10; }

struct RamBudgetGuard {
  std::string prev_tela;
  std::string prev_pin;
  RamBudgetGuard()
      : prev_tela(os::env_var("TELA_RAM_BUDGET")),
        prev_pin(os::env_var("TELA_HOST_PIN_LIMIT_MB")) {}
  ~RamBudgetGuard() noexcept {
    os::clear_host_ram_budget_bytes();
    auto restore = [](const char* k, const std::string& v) {
      if (v.empty()) os::unset_env(k);
      else os::set_env(k, v.c_str());
    };
    restore("TELA_RAM_BUDGET", prev_tela);
    restore("TELA_HOST_PIN_LIMIT_MB", prev_pin);
  }
};

enum class PlatformMode : std::uint8_t { linux_discrete, win_wddm, uma_igpu, pin_limit_zero };

os::HostBudget make_budget(std::size_t total, std::size_t avail, PlatformMode mode, std::size_t already_pinned = 0) {
  const std::size_t reserve = os::host_reserve_bytes(total);
  std::size_t pin_lim = 0;
  bool allow_pin = true;
  switch (mode) {
    case PlatformMode::linux_discrete:
      pin_lim = std::min((total / 4) * 3, total - reserve);
      break;
    case PlatformMode::win_wddm:
      pin_lim = std::min(total / 2, total - reserve);
      break;
    case PlatformMode::uma_igpu:
      pin_lim = std::min((total / 4) * 3, total - reserve);
      allow_pin = false;
      break;
    case PlatformMode::pin_limit_zero:
      pin_lim = 0;
      allow_pin = false;
      break;
  }
  return {
      .total_bytes = total,
      .avail_bytes = avail,
      .pin_free_bytes = pin_lim > already_pinned ? (pin_lim - already_pinned) : 0,
      .allow_pin = allow_pin && (pin_lim > 0),
  };
}

void test_cartesian_residency_matrix() {
  struct Workload {
    const char* name;
    std::size_t dit_bytes;
    std::size_t aux_bytes;
    bool aux_commits_ram;
  };
  constexpr Workload workloads[] = {
      {"h3_32b_i8", gib_tenths(195), gib_tenths(253), true},
      {"h3_8b_pk", gib_tenths(195), gib_tenths(85), true},
      {"h3_4b_pk", gib_tenths(195), gib_tenths(45), true},
      {"h3_2b_pk", gib_tenths(195), gib_tenths(22) + gib_tenths(12), true},
      {"h3_32b_mmap", gib_tenths(195), gib_tenths(253), false},
      {"h3_image_vae_210", gib_tenths(195), gib_tenths(8), true},
      {"seedvr2_3b", gib_tenths(65), 0, false},
      {"seedvr2_7b", gib_tenths(140), 0, false},
      {"relayvsr", gib_tenths(195), gib_tenths(2), true},
      {"magi2_moe", gib_tenths(660), gib_tenths(270), true},
  };
  constexpr std::size_t vram_caps[] = {
      3 * GiB, 6 * GiB, 8 * GiB, 12 * GiB, gib_tenths(135), 16 * GiB, 24 * GiB, 48 * GiB, 80 * GiB,
  };
  constexpr std::size_t ram_caps[] = {
      4 * GiB, 8 * GiB, 16 * GiB, 24 * GiB, 32 * GiB, 64 * GiB, 128 * GiB, 256 * GiB,
  };
  constexpr PlatformMode modes[] = {
      PlatformMode::linux_discrete, PlatformMode::win_wddm, PlatformMode::uma_igpu, PlatformMode::pin_limit_zero,
  };

  for (const Workload& w : workloads) {
    for (std::size_t vram_cap : vram_caps) {
      const std::size_t usable_vram =
          vram::usable_with_floor(vram_cap, vram::startup_floor_bytes(false, vram_cap, vram_cap), vram_cap);
      const std::size_t dit_tail = vram::sat_sub(w.dit_bytes, usable_vram);
      for (std::size_t ram_cap : ram_caps) {
        const std::size_t reserve = os::host_reserve_bytes(ram_cap);
        const std::size_t free_ram = (ram_cap * 85) / 100;
        for (PlatformMode mode : modes) {
          const os::HostBudget b = make_budget(ram_cap, free_ram, mode);
          const std::size_t cold_need = vram::sat_add(w.aux_bytes, dit_tail);
          const os::HostTier cold = os::plan_host_tier(cold_need, w.aux_bytes, b);

          const bool fits_ram = free_ram > reserve && cold_need <= (free_ram - reserve);
          require((cold != os::HostTier::disk) == fits_ram,
                  std::string(w.name) + ": dry-run fit matches free_ram - reserve invariant");
          if (mode == PlatformMode::uma_igpu || mode == PlatformMode::pin_limit_zero) {
            require(cold != os::HostTier::host_pinned,
                    std::string(w.name) + ": UMA / pin_limit=0 must never plan host_pinned");
          }
          if (cold == os::HostTier::host_pinned) {
            require(w.aux_bytes <= b.pin_free_bytes, std::string(w.name) + ": pinned plan must fit pin_free_bytes");
          }

          if (fits_ram && w.aux_commits_ram && w.aux_bytes > 0) {
            const os::HostBudget b_after = make_budget(
                ram_cap, vram::sat_sub(free_ram, w.aux_bytes), mode,
                cold == os::HostTier::host_pinned ? w.aux_bytes : 0);
            const os::HostTier warm = os::plan_host_tier(dit_tail, 0, b_after);
            require(warm != os::HostTier::disk,
                    std::string(w.name) + ": warm keep must not double-count already-allocated aux RAM");
          }
        }
      }
    }
  }

  const std::size_t text_32b = gib_tenths(253);
  const std::size_t dit_tail_13_5 = 6 * GiB;
  const os::HostBudget j_linux = make_budget(64 * GiB, 54 * GiB, PlatformMode::linux_discrete);
  const os::HostBudget j_wddm = make_budget(64 * GiB, 54 * GiB, PlatformMode::win_wddm);
  require(os::plan_host_tier(text_32b + dit_tail_13_5, text_32b, j_linux) == os::HostTier::host_pinned,
          "#239 exact (13.5 GiB VRAM + 64 GiB Linux): 32B INT8 plans host_pinned");
  require(os::plan_host_tier(text_32b + dit_tail_13_5, text_32b, j_wddm) == os::HostTier::host_pinned,
          "#239 exact (13.5 GiB VRAM + 64 GiB WDDM, 32 GiB pin limit): 32B INT8 plans host_pinned");
  const os::HostBudget wddm_32g_tight_commit{64 * GiB, 54 * GiB, 16 * GiB, true};
  require(os::plan_host_tier(text_32b + dit_tail_13_5, text_32b, wddm_32g_tight_commit) == os::HostTier::host_pageable,
          "WDDM 16 GiB pin free degrades 32B INT8 to warm host_pageable, never disk");

  const os::HostBudget cap_24g = make_budget(24 * GiB, 20 * GiB, PlatformMode::linux_discrete);
  require(os::plan_host_tier(text_32b, text_32b, cap_24g) == os::HostTier::disk,
          "hard 24 GiB cap degrades 32B INT8 to disk (0 OOM)");
  const std::size_t small_2b_vaes = gib_tenths(22) + gib_tenths(12);
  require(os::plan_host_tier(small_2b_vaes + dit_tail_13_5, small_2b_vaes, cap_24g) == os::HostTier::host_pinned,
          "hard 24 GiB cap keeps 2B+PK + VAEs + 6 GiB DiT tail host_pinned");
  require(os::plan_host_tier(gib_tenths(8), gib_tenths(8), cap_24g) == os::HostTier::host_pinned,
          "#210 Image VAE (0.8 GiB) stays host_pinned under 24 GiB cap");

  const os::HostBudget spark_uma = make_budget(128 * GiB, 110 * GiB, PlatformMode::uma_igpu);
  require(os::plan_host_tier(text_32b, text_32b, spark_uma) == os::HostTier::host_pageable,
          "DGX Spark UMA returns host_pageable");
  require(os::plan_host_tier(0, 0, spark_uma) == os::HostTier::host_pageable,
          "0 <= 0 UMA guard must return host_pageable, never host_pinned");

  const os::HostBudget try_pin_b{32 * GiB, 6 * GiB, 10 * GiB, true};
  require(os::plan_host_tier(0, 8 * GiB, try_pin_b) == os::HostTier::host_pinned,
          "try_pin_table(0, 8 GiB) promotes already-allocated RAM without double-counting");
}

void test_small_host_monotonicity_and_zero_cliffs() {
  RamBudgetGuard guard;
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_RAM_BUDGET");
  const std::size_t real_total = os::host_mem_info().total_bytes;

  constexpr std::size_t samples[] = {
      1 * MiB, 10 * MiB, 128 * MiB, 512 * MiB, 513 * MiB, 1 * GiB, 2 * GiB, 2 * GiB + 1 * MiB,
      3 * GiB, 4 * GiB,  8 * GiB,   16 * GiB,  24 * GiB,  32 * GiB, 64 * GiB, 128 * GiB, 256 * GiB,
  };
  std::size_t prev_reserve = 0;
  std::size_t prev_pin_limit = 0;
  for (std::size_t total : samples) {
    const std::size_t r = os::host_reserve_bytes(total);
    require(r <= total / 4, "host_reserve_bytes(t) <= t / 4");
    require(r >= prev_reserve, "host_reserve_bytes monotonic non-decreasing");
    prev_reserve = r;

    os::set_host_ram_budget_bytes(total);
    const std::size_t lim = os::host_capacity().pin_limit_bytes;
    require(lim >= prev_pin_limit, "host_capacity().pin_limit_bytes monotonic non-decreasing");
    const std::size_t expected_headroom =
        os::host_reserve_bytes(real_total > 0 ? std::min(real_total, total) : total);
    require(os::host_pin_headroom_bytes() == expected_headroom,
            "host_pin_headroom_bytes matches host_reserve_bytes(min(physical_total, budget))");
    prev_pin_limit = lim;
  }

  os::set_host_ram_budget_bytes(64 * GiB);
  os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
  const os::HostBudget b0 = os::probe_host_budget(true);
  require(!b0.allow_pin && b0.pin_free_bytes == 0, "TELA_HOST_PIN_LIMIT_MB=0 sets allow_pin=false");
  require(os::plan_host_tier(0, 0, b0) == os::HostTier::host_pageable,
          "TELA_HOST_PIN_LIMIT_MB=0 returns host_pageable even when extra_pin=0");
}

void test_warm_hysteresis_symmetry() {
  const std::size_t total = 64 * GiB;
  const std::size_t reserve = os::host_reserve_bytes(total);
  const std::size_t k_hyst = std::min(std::size_t(256) << 20, reserve / 2);

  for (std::size_t extra_ram : {std::size_t(0), 10 * GiB}) {
    os::HostBudget b_keep{total, extra_ram + reserve - (128 * MiB), 16 * GiB, true};
    b_keep.avail_bytes = vram::sat_add(b_keep.avail_bytes, k_hyst);
    require(os::plan_host_tier(extra_ram, 0, b_keep) != os::HostTier::disk,
            "warm hysteresis tolerates reserve - 128 MiB without oscillating");

    os::HostBudget b_evict{total, extra_ram + reserve - (300 * MiB), 16 * GiB, true};
    b_evict.avail_bytes = vram::sat_add(b_evict.avail_bytes, k_hyst);
    require(os::plan_host_tier(extra_ram, 0, b_evict) == os::HostTier::disk,
            "warm hysteresis evicts cleanly at reserve - 300 MiB");
  }

  const std::size_t sat_max = vram::sat_add(std::numeric_limits<std::size_t>::max() - 100, k_hyst);
  require(sat_max == std::numeric_limits<std::size_t>::max(), "sat_add prevents wraparound on hysteresis");
}

void test_clean_mmap_non_double_count_under_ram_budget() {
  RamBudgetGuard guard;
  os::unset_env("TELA_RAM_BUDGET");

  const os::HostMemInfo real_mem = os::host_mem_info();
  const std::size_t priv0 = os::process_private_rss_bytes();
  const std::size_t budget = std::min(real_mem.effective_available_bytes(), priv0 + (std::size_t(512) << 20));
  if (budget <= priv0 + (std::size_t(128) << 20)) return;
  os::set_host_ram_budget_bytes(budget);

  const fs::path scratch_dir = check::disk_scratch("residency_mmap_rss");
  std::error_code ec;
  fs::remove_all(scratch_dir, ec);
  fs::create_directories(scratch_dir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() noexcept {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{scratch_dir};
  const fs::path file_path = scratch_dir / "clean_32m.bin";
  constexpr std::size_t k_span = std::size_t(32) << 20;
  {
    std::vector<std::uint8_t> chunk(1 * MiB, 0xAB);
    std::FILE* fp = os::open_file_write(file_path);
    require(fp != nullptr, "open_file_write clean_32m.bin");
    for (std::size_t i = 0; i < k_span / MiB; ++i)
      require(std::fwrite(chunk.data(), 1, chunk.size(), fp) == chunk.size(), "fwrite chunk");
    os::sync_file(fp, file_path);
    std::fclose(fp);
  }

  const std::size_t avail_before_mmap = os::host_mem_info().effective_available_bytes();
  {
    os::MappedFile mf(file_path);
    volatile std::uint64_t sink = 0;
    for (std::size_t off = 0; off < mf.size(); off += 4096) sink += static_cast<std::uint8_t>(mf.data()[off]);
    (void)sink;
#if !defined(__SANITIZE_THREAD__)
    const std::size_t avail_after_mmap = os::host_mem_info().effective_available_bytes();
    require(avail_after_mmap + (std::size_t(12) << 20) >= avail_before_mmap,
            "clean mmap must NOT drop effective_available_bytes by mapped file size under --ram-budget");
#else
    (void)avail_before_mmap;
#endif
  }

  const std::size_t avail_before_anon = os::host_mem_info().effective_available_bytes();
  void* anon = os::alloc_host(k_span);
  std::memset(anon, 0x55, k_span);
  const std::size_t avail_after_anon = os::host_mem_info().effective_available_bytes();
  os::free_host(anon, k_span);
  require(avail_before_anon > avail_after_anon && (avail_before_anon - avail_after_anon) >= (k_span / 2),
          "committed anonymous RAM must reduce effective_available_bytes under --ram-budget");
}

void test_codec_retention_policy() {
  const os::HostBudget roomy = make_budget(128 * GiB, 90 * GiB, PlatformMode::linux_discrete);
  constexpr std::size_t k_codec_vram = 1 * GiB;
  require(vram::eval_codec_retention(0, roomy, 95 * GiB, k_codec_vram, false) == vram::CodecRetain::keep,
          "ample VRAM + host RAM keeps resident text encoder even without --preload-codecs");
  require(vram::eval_codec_retention(0, roomy, 24 * GiB, k_codec_vram, false) == vram::CodecRetain::keep,
          "24 GiB VRAM + ample host RAM keeps resident text encoder without --preload-codecs");
  require(vram::eval_codec_retention(0, roomy, k_codec_vram, k_codec_vram, false) == vram::CodecRetain::keep,
          "exact codec VRAM footprint keeps resident text encoder");
  require(vram::eval_codec_retention(0, roomy, 8 * GiB, k_codec_vram, true) == vram::CodecRetain::keep,
          "explicit preload_requested keeps resident text encoder");

  const os::HostBudget tight_ram = make_budget(16 * GiB, 1 * GiB, PlatformMode::linux_discrete);
  require(vram::eval_codec_retention(4 * GiB, tight_ram, 95 * GiB, k_codec_vram, false) ==
              vram::CodecRetain::host_ram_insufficient,
          "insufficient host RAM evicts text encoder");

  require(vram::eval_codec_retention(0, roomy, 512 * MiB, k_codec_vram, false) == vram::CodecRetain::vram_tight,
          "tight VRAM below codec footprint without preload evicts text encoder");
  require(vram::eval_codec_retention(0, roomy, 512 * MiB, 256 * MiB, false) == vram::CodecRetain::keep,
          "small codec footprint fits in 512 MiB usable VRAM (no magic 1 GiB cliff)");

  require(vram::eval_codec_retention(0, roomy, 95 * GiB, k_codec_vram, false, true) == vram::CodecRetain::oneshot,
          "oneshot evicts resident text encoder even with ample VRAM and host RAM");
  require(vram::eval_codec_retention(0, roomy, 95 * GiB, k_codec_vram, true, true) == vram::CodecRetain::oneshot,
          "oneshot overrides preload_requested and does not retain codecs");
  require(vram::eval_codec_retention(4 * GiB, tight_ram, 95 * GiB, k_codec_vram, false, true) ==
              vram::CodecRetain::oneshot,
          "oneshot takes precedence over host_ram_insufficient");
  require(vram::eval_codec_retention(0, roomy, 512 * MiB, k_codec_vram, false, true) == vram::CodecRetain::oneshot,
          "oneshot takes precedence over vram_tight");
}

}

int main() {
  return check::run("residency", [] {
    test_cartesian_residency_matrix();
    test_small_host_monotonicity_and_zero_cliffs();
    test_warm_hysteresis_symmetry();
    test_clean_mmap_non_double_count_under_ram_budget();
    test_codec_retention_policy();
  });
}
