#pragma once

#include "core/admission.h"
#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace tela::cuda {

struct DeviceObservationInput {
  std::size_t reported_free_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t owned_bytes = 0;
  std::optional<std::size_t> nvml_process_usage_bytes{};
  std::size_t graph_pool_reserved_bytes = 0;
  std::size_t default_mempool_reserved_bytes = 0;
  bool is_unified_memory = false;
  std::size_t host_total_ram_bytes = 0;
};

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept;

constexpr admission::Reading observe_process_reading(std::size_t free_bytes,
                                                     std::optional<std::size_t> nvml_usage_bytes) noexcept {
  return {.free_bytes = free_bytes, .used_bytes = nvml_usage_bytes.value_or(0)};
}

constexpr bool nvml_available_status(int nvml_status) noexcept { return nvml_status == 0; }

enum class VmmErrorKind : std::uint8_t {
  ok = 0,
  exhausted = 1,
  unsupported = 2,
  error = 3,
};
inline constexpr std::size_t k_vmm_error_kind_count = static_cast<std::size_t>(VmmErrorKind::error) + 1;
static_assert(k_vmm_error_kind_count == 4 && static_cast<std::size_t>(VmmErrorKind::ok) == 0);

constexpr VmmErrorKind classify_vmm_error(int cu_result_code) noexcept {
  switch (cu_result_code) {
    case 0:
      return VmmErrorKind::ok;
    case 2:
    case 304:
      return VmmErrorKind::exhausted;
    case 801:
      return VmmErrorKind::unsupported;
    default:
      return VmmErrorKind::error;
  }
}

constexpr bool is_fatal_cuda_error_code(int cuda_error_code) noexcept {
  switch (cuda_error_code) {
    case 46:
    case 100:
    case 201:
    case 214:
    case 700:
    case 702:
    case 709:
    case 710:
    case 714:
    case 715:
    case 716:
    case 717:
    case 718:
    case 719:
    case 802:
    case 999:
      return true;
    default:
      return false;
  }
}

using DeviceDiscoverFn = std::vector<admission::Limit> (*)(admission::Resource);
void register_device_discover(DeviceDiscoverFn fn) noexcept;

admission::Ledger& memory_ledger();
std::optional<admission::Reading> observe_host_memory(const admission::Limit& limit);
std::size_t refresh_host_memory();
void sync_ram_budget_state() noexcept;

admission::Ledger::Grant reserve_host_ram(std::size_t bytes);
admission::Ledger::Grant reserve_host_pin(std::size_t span_bytes, std::size_t headroom_bytes);
admission::Ledger::Grant reserve_disk(const std::filesystem::path& dir, std::size_t bytes);

}  // namespace tela::cuda

namespace tela::admission {

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes = 0) noexcept;

}  // namespace tela::admission
