#pragma once

#include "core/admission.h"
#include "core/checked.h"
#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace tela::vram {

int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes = {}) noexcept;

struct RingPlan { int resident_layers = 0, ring_slots = 0; };

struct Option {
  std::size_t fixed_bytes = 0, workspace_bytes = 0, ring_bytes = 0;
  std::span<const std::size_t> extra_block_bytes{};
  double extra_ms = 0, non_overlap_ms = 0;
  bool allow_graph = true;
};

struct Pick { int index = -1, resident_blocks = 0; std::size_t peak_bytes = 0; };

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept;
RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept;

}  // namespace tela::vram

namespace tela::gpu {

using admission::Limit;
using admission::Resource;
using admission::ResourceKind;

enum class Phase : std::uint8_t { load, encode, sample, decode, upscale, release };
inline constexpr std::size_t k_phase_count = static_cast<std::size_t>(Phase::release) + 1;
static_assert(k_phase_count == 6 && static_cast<std::size_t>(Phase::load) == 0);

struct Snapshot {
  std::vector<Limit> limits;
  std::uint64_t id = 0;
};

struct PhaseCost {
  Phase phase = Phase::load;
  std::uint64_t step = 0;
  Resource resource{};
  std::size_t acquire_bytes = 0;
  std::size_t return_bytes = 0;
};

enum class FitStatus : std::uint8_t { fits, exhausted, unresolved, invalid, overflow };
inline constexpr std::size_t k_fit_status_count = static_cast<std::size_t>(FitStatus::overflow) + 1;
static_assert(k_fit_status_count == 5 && static_cast<std::size_t>(FitStatus::fits) == 0);

struct Fit {
  FitStatus status = FitStatus::unresolved;
  Phase phase = Phase::load;
  std::uint64_t step = 0;
  Resource resource{};
  std::size_t shortfall_bytes = 0;
  bool is_ownership = false;
  Snapshot projection{};
  explicit operator bool() const noexcept { return status == FitStatus::fits; }
};

enum class StageRole : std::uint8_t {
  scratch, transient_codec, aux_encoder, control_adapter, backbone_shadow, backbone_resident,
};
inline constexpr std::size_t k_stage_role_count = static_cast<std::size_t>(StageRole::backbone_resident) + 1;
static_assert(k_stage_role_count == 6 && static_cast<std::size_t>(StageRole::scratch) == 0);

struct EvictableStage {
  std::uint32_t stage_id = 0;
  StageRole role = StageRole::scratch;
  std::size_t vram_bytes = 0, host_bytes = 0;
  double reload_cost_ms = 0.0;
  bool pinned_required = false;
};

struct EvictionPlan {
  bool fits = false;
  std::vector<std::uint32_t> stage_ids;
  std::size_t reclaimed_vram_bytes = 0, reclaimed_host_bytes = 0;
  Fit fit{};
};

struct HostFitCredit {
  std::size_t pending_bytes = 0;
  bool skip_ledger_refresh = false;
};

[[nodiscard]] Fit plan_memory(const Snapshot& snapshot, std::span<const PhaseCost> costs);
[[nodiscard]] EvictionPlan pick_evictions(const Snapshot& snapshot, std::span<const EvictableStage> stages,
                                          std::span<const PhaseCost> incoming_phase, int device_id = 0);
[[nodiscard]] Snapshot snapshot_from_balance(const admission::Balance& balance);
[[nodiscard]] Snapshot make_host_snapshot(const os::HostMemInfo& mem, std::size_t budget_cap_bytes = 0,
                                          std::optional<std::size_t> cgroup_avail_bytes = std::nullopt,
                                          std::size_t process_rss_bytes = 0);
void verify_host_fit(std::size_t need_bytes, std::string_view label, const os::HostMemInfo& mem,
                     std::size_t budget_cap_bytes = 0, const Snapshot* live_snapshot = nullptr,
                     std::optional<std::size_t> cgroup_avail_bytes = std::nullopt,
                     std::size_t process_rss_bytes = 0, HostFitCredit credit = {});
void require_host_memory(std::size_t need_bytes, std::string_view label, HostFitCredit credit = {});

}  // namespace tela::gpu
