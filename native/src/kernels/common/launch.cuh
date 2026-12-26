#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#ifndef TELA_GRID_CONSTANT
#if defined(__CUDACC__) && !defined(__clang__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define TELA_GRID_CONSTANT const __grid_constant__
#else
#define TELA_GRID_CONSTANT const
#endif
#endif

namespace tela::kernels {

#if defined(__CUDACC__)
__host__ __device__ __forceinline__ bool is_aligned8(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

struct FastDiv {
  std::uint32_t d = 1;
  std::uint32_t mul = 0;
  std::uint32_t shift = 0;

  static FastDiv make(std::uint32_t divisor) noexcept {
    FastDiv fd{};
    fd.d = divisor;
    if (divisor <= 1u) return fd;
    std::uint32_t l = 0;
    std::uint32_t v = divisor - 1u;
    while (v > 0u) {
      v >>= 1;
      ++l;
    }
    fd.shift = l;
    const std::uint64_t pow2 = std::uint64_t{1} << (32 + l);
    fd.mul = static_cast<std::uint32_t>((pow2 + divisor - 1u) / divisor - (std::uint64_t{1} << 32));
    return fd;
  }

  __device__ __forceinline__ std::uint32_t div(std::uint32_t n) const {
    if (d == 1u) return n;
    const std::uint32_t t = __umulhi(mul, n);
    return (t + ((n - t) >> 1)) >> (shift - 1u);
  }

  __device__ __forceinline__ void divmod(std::uint32_t n, std::uint32_t& q, std::uint32_t& r) const {
    q = div(n);
    r = n - q * d;
  }
};
#endif

namespace detail {

template <class Fn, bool... Bs>
inline void invoke_bool_dispatch(Fn&& fn) {
  if constexpr (requires { std::forward<Fn>(fn).template operator()<Bs...>(); }) {
    std::forward<Fn>(fn).template operator()<Bs...>();
  } else {
    std::forward<Fn>(fn)(std::bool_constant<Bs>{}...);
  }
}

template <bool... Bs, class Fn>
inline void dispatch_bool_rec(Fn&& fn) {
  invoke_bool_dispatch<Fn, Bs...>(std::forward<Fn>(fn));
}

template <bool... Bs, class... Rest>
  requires(sizeof...(Rest) >= 1)
inline void dispatch_bool_rec(bool first, Rest&&... rest) {
  if (first) dispatch_bool_rec<Bs..., true>(std::forward<Rest>(rest)...);
  else dispatch_bool_rec<Bs..., false>(std::forward<Rest>(rest)...);
}

}  // namespace detail

template <class... Args>
  requires(sizeof...(Args) >= 1)
inline void dispatch_bool(bool first, Args&&... rest) {
  detail::dispatch_bool_rec<>(first, std::forward<Args>(rest)...);
}

template <auto Kernel, bool MaxCarveout = false>
inline int configure_smem(int dyn_bytes) {
  static std::array<std::atomic<int>, 64> configured_bytes{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int target = dyn_bytes > 0 ? dyn_bytes : 1;
  if (dev < 0 || dev >= 64 || configured_bytes[dev].load(std::memory_order_acquire) < target) {
    if constexpr (MaxCarveout) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
    }
    if (dyn_bytes > 0) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes));
    }
    if (dev >= 0 && dev < 64) {
      int prev = configured_bytes[dev].load(std::memory_order_relaxed);
      while (prev < target && !configured_bytes[dev].compare_exchange_weak(prev, target, std::memory_order_release)) {}
    }
  }
  return dev;
}

template <cudaDeviceAttr Attr>
inline int device_attr(int dev = -1) {
  static std::array<std::atomic<int>, 64> cache{};
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  if (dev >= 0 && dev < 64) {
    if (const int hit = cache[dev].load(std::memory_order_acquire)) return hit - 1;
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, Attr, dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  if (dev >= 0 && dev < 64) cache[dev].store(val + 1, std::memory_order_release);
  return val;
}

inline int device_sm_count(int dev = -1) { return device_attr<cudaDevAttrMultiProcessorCount>(dev); }

inline int device_smem_per_sm(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerMultiprocessor>(dev); }

inline int device_smem_per_block_optin(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev); }

inline std::size_t device_l2_bytes(int dev = -1) {
  const int bytes = device_attr<cudaDevAttrL2CacheSize>(dev);
  return bytes > 0 ? std::size_t(bytes) : 0;
}

inline int device_cc(int dev = -1) {
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  const int major = device_attr<cudaDevAttrComputeCapabilityMajor>(dev);
  if (major <= 0) return 0;
  return major * 10 + device_attr<cudaDevAttrComputeCapabilityMinor>(dev);
}

inline bool device_has_fp8(int dev = -1) { return device_cc(dev) >= 89; }

inline bool device_has_fp4(int dev = -1) {
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  const int major = device_attr<cudaDevAttrComputeCapabilityMajor>(dev);
  const int minor = device_attr<cudaDevAttrComputeCapabilityMinor>(dev);
  return major == 12 && (minor == 0 || minor == 1);
}

inline bool device_supports_pdl(int dev = -1) { return device_attr<cudaDevAttrComputeCapabilityMajor>(dev) >= 9; }

}
