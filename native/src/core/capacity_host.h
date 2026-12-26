#pragma once

#include "core/admission.h"
#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <optional>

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

constexpr bool nvml_available_status(int nvml_status) noexcept { return nvml_status == 0; }

enum class VmmErrorKind : std::uint8_t {
  ok = 0,
  exhausted = 1,
  unsupported = 2,
  error = 3,
};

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

}  // namespace tela::cuda

namespace tela::admission {

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes = 0) noexcept;

}  // namespace tela::admission
