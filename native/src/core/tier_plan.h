#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::core {

enum class ResidencyTier : std::uint8_t { vram, host_pinned, disk };

struct PieceSpec {
  std::size_t bytes = 0;
  int device = 0;
};

struct SlabSpec {
  std::size_t bytes = 0;
  int first_piece = 0;  // dead-wiring-ok: Wave M0 shared primitive
  int piece_count = 0;
};

struct PiecePlacement {
  ResidencyTier tier = ResidencyTier::disk;
  int slab_index = -1;               // dead-wiring-ok: Wave M0 shared primitive
  std::size_t slab_offset_bytes = 0; // dead-wiring-ok: Wave M0 shared primitive
  int device = 0;
};

struct TierPlanInput {
  std::size_t vram_budget_bytes = 0;
  std::size_t host_pin_budget_bytes = 0;
  std::size_t slab_max_bytes = std::size_t(2) << 30;  // dead-wiring-ok: Wave M0 shared primitive
  std::size_t max_slabs = 256;                        // dead-wiring-ok: Wave M0 shared primitive
  std::size_t piece_align_bytes = 256;                // dead-wiring-ok: Wave M0 shared primitive
};

struct TierPlan {
  std::vector<PiecePlacement> pieces;
  std::vector<SlabSpec> slabs;       // dead-wiring-ok: Wave M0 shared primitive
  std::size_t vram_bytes = 0;
  std::size_t host_pinned_bytes = 0;
  std::size_t disk_bytes = 0;        // dead-wiring-ok: Wave M0 shared primitive
  int vram_count = 0;                // dead-wiring-ok: Wave M0 shared primitive
  int host_pinned_count = 0;         // dead-wiring-ok: Wave M0 shared primitive
  int disk_count = 0;                // dead-wiring-ok: Wave M0 shared primitive
};

TierPlan plan_tiers(std::span<const PieceSpec> pieces, const TierPlanInput& input);

bool spill_tier1_from_slab(TierPlan& plan, std::size_t failed_slab_index);

}  // namespace tela::core
