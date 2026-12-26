#pragma once

#include "core/os.h"
#include "gpu/memory_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace tela::vram {

enum class CodecRetain : std::uint8_t { keep, host_ram_insufficient, vram_tight, oneshot };

inline CodecRetain eval_codec_retention(std::size_t extra_ram_bytes, const os::HostBudget& host_budget,
                                        std::size_t usable_vram_bytes, std::size_t codec_vram_bytes,
                                        bool preload_requested, bool is_oneshot = false) noexcept {
  if (is_oneshot) return CodecRetain::oneshot;
  try {
    if (host_budget.total_bytes > 0) {
      const os::HostMemInfo mem{host_budget.total_bytes, host_budget.avail_bytes, host_budget.avail_bytes, 0};
      const gpu::Snapshot host_snap = gpu::make_host_snapshot(mem, host_budget.budget_cap_bytes);
      const std::array<gpu::PhaseCost, 2> host_costs{{
          {.phase = gpu::Phase::load, .step = 0, .resource = {gpu::ResourceKind::ram, 0}, .acquire_bytes = extra_ram_bytes},
          {.phase = gpu::Phase::load, .step = 1, .resource = {gpu::ResourceKind::commit, 0}, .acquire_bytes = extra_ram_bytes},
      }};
      if (!gpu::plan_memory(host_snap, host_costs)) return CodecRetain::host_ram_insufficient;
    }
    if (preload_requested) return CodecRetain::keep;
    if (codec_vram_bytes > 0) {
      const gpu::Snapshot vram_snap{
          .limits = {{{gpu::ResourceKind::device, 0}, {.free_bytes = usable_vram_bytes}, true, false}},
      };
      const std::array<gpu::PhaseCost, 1> vram_costs{{
          {.phase = gpu::Phase::load, .step = 0, .resource = {gpu::ResourceKind::device, 0}, .acquire_bytes = codec_vram_bytes},
      }};
      if (!gpu::plan_memory(vram_snap, vram_costs)) return CodecRetain::vram_tight;
    }
    return CodecRetain::keep;
  } catch (...) {
    return CodecRetain::host_ram_insufficient;
  }
}

}  // namespace tela::vram
