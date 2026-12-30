#pragma once

#include "core/capacity_host.h"

#include <cstddef>
#include <optional>

namespace tela::cuda {

struct DeviceVramInfo {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
};

DeviceVramInfo device_vram_info(int device = -1);
std::optional<DeviceVramInfo> try_device_vram_info(int device = -1) noexcept;
std::optional<std::size_t> process_usage_bytes(int device);
std::size_t self_used_bytes(int device = -1) noexcept;
bool is_unified_memory(int device = -1) noexcept;
bool is_wddm_device(int device = -1) noexcept;
os::HostBudget probe_host_budget(int device = -1) noexcept;

std::optional<admission::Reading> observe_memory(const admission::Limit& limit);
admission::Ledger::Grant reserve_device_vram(int device, std::size_t bytes);

}  // namespace tela::cuda

namespace tela::vram {

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes = 0);

}  // namespace tela::vram
