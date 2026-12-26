#pragma once

#include "core/capacity_host.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela {

template <class Fn>
class ScopeGuard {
 public:
  explicit ScopeGuard(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>) : fn_(std::move(fn)) {}
  ~ScopeGuard() noexcept {
    if (!active_) return;
    try {
      fn_();
    } catch (...) {}
  }
  ScopeGuard(const ScopeGuard&) = delete;
  ScopeGuard& operator=(const ScopeGuard&) = delete;
  void dismiss() noexcept { active_ = false; }

 private:
  Fn fn_;
  bool active_ = true;
};
template <class Fn>
ScopeGuard(Fn) -> ScopeGuard<Fn>;

struct GpuProcess {
  std::uint64_t pid = 0;
  std::uint64_t used_mib = 0;
  std::string name;
};

struct GpuVramSnapshot {
  int device = 0;
  std::string name;
  std::uint64_t used_mib = 0;
  std::uint64_t free_mib = 0;
  std::uint64_t total_mib = 0;
  std::vector<GpuProcess> processes;
};

std::string short_process_name(std::string_view raw) noexcept;
std::string format_oom(const GpuVramSnapshot& snap, std::string_view detail = {}, std::uint64_t self_pid = 0);
std::string oom_message(int device, std::string_view detail = {});
bool is_preflight_oom(const GpuVramSnapshot& snap, std::uint64_t min_free_mib, std::uint64_t self_pid = 0) noexcept;
void require_free_vram(int device, std::uint64_t min_free_mib = 4096);
static_assert(static_cast<int>(cudaSuccess) == 0);
static_assert(static_cast<int>(cudaErrorMemoryAllocation) == 2);
static_assert(static_cast<int>(cudaErrorDevicesUnavailable) == 46);
static_assert(static_cast<int>(cudaErrorNoDevice) == 100);
static_assert(static_cast<int>(cudaErrorDeviceUninitialized) == 201);
static_assert(static_cast<int>(cudaErrorECCUncorrectable) == 214);
static_assert(static_cast<int>(cudaErrorOperatingSystem) == 304);
static_assert(static_cast<int>(cudaErrorIllegalAddress) == 700);
static_assert(static_cast<int>(cudaErrorLaunchTimeout) == 702);
static_assert(static_cast<int>(cudaErrorContextIsDestroyed) == 709);
static_assert(static_cast<int>(cudaErrorAssert) == 710);
static_assert(static_cast<int>(cudaErrorHardwareStackError) == 714);
static_assert(static_cast<int>(cudaErrorIllegalInstruction) == 715);
static_assert(static_cast<int>(cudaErrorMisalignedAddress) == 716);
static_assert(static_cast<int>(cudaErrorInvalidAddressSpace) == 717);
static_assert(static_cast<int>(cudaErrorInvalidPc) == 718);
static_assert(static_cast<int>(cudaErrorLaunchFailure) == 719);
static_assert(static_cast<int>(cudaErrorNotSupported) == 801);
static_assert(static_cast<int>(cudaErrorSystemNotReady) == 802);
static_assert(static_cast<int>(cudaErrorUnknown) == 999);

constexpr bool is_fatal_error(cudaError_t error) noexcept {
  return cuda::is_fatal_cuda_error_code(static_cast<int>(error));
}

void check(cudaError_t error, const char* expr, const char* file, int line);
void verify_device_select(cudaError_t error, int device, const char* expr, const char* file, int line);

inline void throw_if_cancelled(const std::atomic<bool>* flag) {
  if (flag && flag->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
}

}

#define CUDA_CHECK(expr) ::tela::check((expr), #expr, __FILE__, __LINE__)
#define TELA_CHECK(cond, msg)            \
  do {                                 \
    if (!(cond)) throw std::runtime_error(msg); \
  } while (0)

namespace tela::gpu {

namespace detail {
GpuVramSnapshot query_vram(int device, std::string_view cuda_bus, std::string_view smi = "nvidia-smi",
                           bool include_processes = true) noexcept;
}

inline void sync_download(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void sync_setup(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void sync_diagnostic(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void drain_stream(cudaStream_t stream) noexcept { (void)cudaStreamSynchronize(stream); }
inline void drain_teardown(cudaStream_t stream) noexcept {
  if (stream) cudaStreamSynchronize(stream);
}

}
