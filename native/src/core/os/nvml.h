#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace tela::os {

using NvmlDevice = void*;
using NvmlReturn = int;

inline constexpr NvmlReturn k_nvml_success = 0, k_nvml_err_uninitialized = 1, k_nvml_err_invalid_argument = 2,
                            k_nvml_err_not_supported = 3, k_nvml_err_no_permission = 4, k_nvml_err_not_found = 6,
                            k_nvml_err_insufficient_size = 7, k_nvml_err_driver_not_loaded = 9,
                            k_nvml_err_gpu_is_lost = 15, k_nvml_err_reset_required = 16, k_nvml_err_unknown = 999;
constexpr bool is_nvml_tdr_fault(NvmlReturn s) noexcept { return s == k_nvml_err_gpu_is_lost || s == k_nvml_err_reset_required; }

struct NvmlMemory {
  unsigned long long total = 0, free = 0;
  unsigned long long used = 0;  // dead-wiring-ok: nvml-abi-layout
};
static_assert(sizeof(NvmlMemory) == 24);

struct NvmlProcessInfo {
  unsigned int pid = 0;
  unsigned long long used_gpu_memory = 0;
  [[maybe_unused]] unsigned int gpu_instance_id = 0;      // dead-wiring-ok: nvml-abi-layout
  [[maybe_unused]] unsigned int compute_instance_id = 0;  // dead-wiring-ok: nvml-abi-layout
};
static_assert(sizeof(NvmlProcessInfo) == 24);

struct NvmlOps {
  NvmlReturn (*init)() = nullptr;
  NvmlReturn (*device_by_index)(unsigned int, NvmlDevice*) = nullptr;
  NvmlReturn (*device_by_uuid)(const char*, NvmlDevice*) = nullptr;
  NvmlReturn (*device_by_pci)(const char*, NvmlDevice*) = nullptr;
  NvmlReturn (*memory_info)(NvmlDevice, NvmlMemory*) = nullptr;
  NvmlReturn (*compute_running_processes)(NvmlDevice, unsigned int*, NvmlProcessInfo*) = nullptr;
  NvmlReturn (*graphics_running_processes)(NvmlDevice, unsigned int*, NvmlProcessInfo*) = nullptr;
};
static_assert(std::is_trivially_copyable_v<NvmlOps>);

class NvmlClient {
 public:
  explicit NvmlClient(NvmlOps ops, bool notify_telemetry = false) noexcept;
  NvmlClient(const NvmlClient&) = delete;
  NvmlClient& operator=(const NvmlClient&) = delete;
  NvmlClient(NvmlClient&&) = delete;
  NvmlClient& operator=(NvmlClient&&) = delete;
  static NvmlOps load_system_ops() noexcept;
  static const NvmlClient& instance() noexcept;
  bool is_ready() const noexcept { return init_ok_ && !is_faulted(); }
  bool is_faulted() const noexcept { return faulted_.load(std::memory_order_acquire); }
  NvmlReturn last_fault_status() const noexcept { return fault_status_.load(std::memory_order_acquire); }  // dead-wiring-ok: test-hook
  bool has_device_by_index() const noexcept { return is_ready() && ops_.device_by_index != nullptr; }
  bool has_device_by_uuid() const noexcept { return is_ready() && ops_.device_by_uuid != nullptr; }
  bool has_device_by_pci() const noexcept { return is_ready() && ops_.device_by_pci != nullptr; }
  bool has_memory_info() const noexcept { return is_ready() && ops_.memory_info != nullptr; }
  bool has_compute_running_processes() const noexcept { return is_ready() && ops_.compute_running_processes != nullptr; }
  bool has_graphics_running_processes() const noexcept { return is_ready() && ops_.graphics_running_processes != nullptr; }
  NvmlReturn device_by_index(unsigned int index, NvmlDevice* out) const noexcept;
  NvmlReturn device_by_uuid(const char* uuid, NvmlDevice* out) const noexcept;
  NvmlReturn device_by_pci(const char* pci_bus_id, NvmlDevice* out) const noexcept;
  NvmlDevice lookup_device(const char* pci_bus_id, const char* uuid, unsigned int index) const noexcept;
  NvmlReturn memory_info(NvmlDevice dev, NvmlMemory* out) const noexcept;
  NvmlReturn compute_running_processes(NvmlDevice dev, unsigned int* count, NvmlProcessInfo* out) const noexcept;
  NvmlReturn graphics_running_processes(NvmlDevice dev, unsigned int* count, NvmlProcessInfo* out) const noexcept;
  std::optional<std::size_t> process_usage_bytes(NvmlDevice dev, std::uint64_t pid) const;
  void note_unavailable(NvmlReturn status) const noexcept;

 private:
  template <class Fn, class... Args>
  NvmlReturn guard_call(Fn fn, Args... args) const noexcept;
  void trip_fault_latch(NvmlReturn status, bool seh_fault) const noexcept;
  NvmlOps ops_{};
  bool init_ok_ = false, notify_telemetry_ = false;
  mutable std::atomic<bool> faulted_{false};
  mutable std::atomic<NvmlReturn> fault_status_{k_nvml_success};
  mutable std::atomic<bool> unavailable_noted_{false};
};

}  // namespace tela::os
