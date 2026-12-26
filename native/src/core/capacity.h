#pragma once

#include "core/admission.h"
#include "core/os.h"

#include <cstddef>
#include <filesystem>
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

constexpr admission::Reading observe_process_reading(std::size_t free_bytes,
                                                     std::optional<std::size_t> nvml_usage_bytes) noexcept {
  return {.free_bytes = free_bytes, .used_bytes = nvml_usage_bytes.value_or(0)};
}

admission::Ledger& memory_ledger();
std::optional<admission::Reading> observe_memory(const admission::Limit& limit);
std::size_t refresh_host_memory();

admission::Ledger::Grant reserve_device_vram(int device, std::size_t bytes);
admission::Ledger::Grant reserve_host_ram(std::size_t bytes);
admission::Ledger::Grant reserve_host_pin(std::size_t span_bytes, std::size_t headroom_bytes);
admission::Ledger::Grant reserve_disk(const std::filesystem::path& dir, std::size_t bytes);

}  // namespace tela::cuda

namespace tela::vram {

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes = 0);

}  // namespace tela::vram
