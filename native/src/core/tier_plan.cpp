#include "core/tier_plan.h"

#include "core/checked.h"
#include "core/math.h"

#include <limits>
#include <stdexcept>

namespace tela::core {
namespace {

std::size_t aligned_piece_bytes(std::size_t raw_bytes, std::size_t align_bytes) {  // dead-wiring-ok: Wave M0 shared primitive
  return raw_bytes == 0 ? 0 : checked::align_up(raw_bytes, align_bytes);
}

}  // namespace

TierPlan plan_tiers(std::span<const PieceSpec> pieces, const TierPlanInput& input) {  // dead-wiring-ok: Wave M0 shared primitive
  if (!is_pow2(input.piece_align_bytes)) {
    throw std::invalid_argument("plan_tiers: piece_align_bytes must be a power of two");
  }
  (void)checked::narrow<int>(pieces.size());

  TierPlan plan;
  plan.pieces.resize(pieces.size());

  std::size_t index = 0;
  while (index < pieces.size()) {
    const std::size_t aligned = aligned_piece_bytes(pieces[index].bytes, input.piece_align_bytes);
    if (aligned > 0 && (input.vram_budget_bytes == 0 || aligned > input.vram_budget_bytes - plan.vram_bytes)) break;
    plan.pieces[index] = PiecePlacement{ResidencyTier::vram, -1, 0, pieces[index].device};
    plan.vram_bytes = checked::add(plan.vram_bytes, aligned);
    ++plan.vram_count;
    ++index;
  }

  const bool allow_tier1 = input.host_pin_budget_bytes > 0 && input.slab_max_bytes > 0 && input.max_slabs > 0;
  bool has_open_slab = false;

  for (; index < pieces.size(); ++index) {
    const std::size_t aligned = aligned_piece_bytes(pieces[index].bytes, input.piece_align_bytes);
    if (aligned == 0) {
      has_open_slab = false;
      plan.pieces[index] = PiecePlacement{ResidencyTier::vram, -1, 0, pieces[index].device};
      ++plan.vram_count;
      continue;
    }
    const bool fits_tier1_budget = allow_tier1 && aligned <= input.slab_max_bytes &&
                                   aligned <= input.host_pin_budget_bytes - plan.host_pinned_bytes;
    if (fits_tier1_budget) {
      if (has_open_slab && aligned <= input.slab_max_bytes - plan.slabs.back().bytes) {
        const std::size_t offset = plan.slabs.back().bytes;
        plan.slabs.back().bytes = checked::add(offset, aligned);
        ++plan.slabs.back().piece_count;
        plan.pieces[index] = PiecePlacement{
            ResidencyTier::host_pinned,
            static_cast<int>(plan.slabs.size() - 1),
            offset,
            pieces[index].device,
        };
        plan.host_pinned_bytes = checked::add(plan.host_pinned_bytes, aligned);
        ++plan.host_pinned_count;
        continue;
      }
      if (plan.slabs.size() < input.max_slabs &&
          plan.slabs.size() < static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        const int slab_idx = static_cast<int>(plan.slabs.size());
        plan.slabs.push_back(SlabSpec{aligned, static_cast<int>(index), 1});
        has_open_slab = true;
        plan.pieces[index] = PiecePlacement{ResidencyTier::host_pinned, slab_idx, 0, pieces[index].device};
        plan.host_pinned_bytes = checked::add(plan.host_pinned_bytes, aligned);
        ++plan.host_pinned_count;
        continue;
      }
    }

    has_open_slab = false;
    plan.pieces[index] = PiecePlacement{ResidencyTier::disk, -1, 0, pieces[index].device};
    plan.disk_bytes = checked::add(plan.disk_bytes, aligned);
    ++plan.disk_count;
  }

  return plan;
}

bool spill_tier1_from_slab(TierPlan& plan, std::size_t failed_slab_index) {  // dead-wiring-ok: Wave M0 shared primitive
  if (failed_slab_index >= plan.slabs.size()) return false;

  std::size_t spilled_bytes = 0;
  for (std::size_t s = failed_slab_index; s < plan.slabs.size(); ++s) {
    spilled_bytes = checked::add(spilled_bytes, plan.slabs[s].bytes);
  }
  plan.slabs.resize(failed_slab_index);

  int spilled_pieces = 0;
  const int cutoff = checked::narrow<int>(failed_slab_index);
  for (PiecePlacement& placement : plan.pieces) {
    if (placement.tier != ResidencyTier::host_pinned || placement.slab_index < cutoff) continue;
    placement.tier = ResidencyTier::disk;
    placement.slab_index = -1;
    placement.slab_offset_bytes = 0;
    ++spilled_pieces;
  }

  plan.host_pinned_bytes = plan.host_pinned_bytes >= spilled_bytes ? (plan.host_pinned_bytes - spilled_bytes) : 0;
  plan.disk_bytes = checked::add(plan.disk_bytes, spilled_bytes);
  plan.host_pinned_count -= spilled_pieces;
  plan.disk_count += spilled_pieces;
  return spilled_pieces > 0;
}

}  // namespace tela::core
