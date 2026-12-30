#pragma once

#include "core/os.h"
#include "kernels/common/l2.cuh"

#include <cuda.h>

#include <cstdint>
#include <cstring>

namespace tela::kernels::tma {

// CUDA 13.4 adds alignas(128) to CUtensorMap, which MSVC x64 rejects on by-value
// __global__ parameters (C2719). Passing the 128-byte payload as leading __grid_constant__
// parameters preserves 128-byte CBANK alignment and identical sm_120f SASS.
struct TensorMap {
  std::uint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS];
};
static_assert(sizeof(TensorMap) == sizeof(CUtensorMap));
static_assert(alignof(TensorMap) == alignof(std::uint64_t));

using TensorMapEncodeTiledFn = CUresult(CUDAAPI*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                                  const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                                  const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TensorMapEncodeTiledFn encode_tiled_fn() noexcept {
  static TensorMapEncodeTiledFn fn = []() -> TensorMapEncodeTiledFn {
    void* lib = os::load_library(os::cuda_driver_library_name());
    if (!lib) return nullptr;
    return reinterpret_cast<TensorMapEncodeTiledFn>(os::load_symbol(lib, "cuTensorMapEncodeTiled"));
  }();
  return fn;
}

inline bool make_desc_2d(TensorMap& desc, const void* ptr, std::uint64_t rows, int row_bytes, int box_cols,
                         int box_rows, CUtensorMapSwizzle swizzle) noexcept {
  const auto encode = encode_tiled_fn();
  if (!encode || !ptr || rows == 0u || row_bytes < box_cols || (row_bytes & 15) != 0 ||
      (reinterpret_cast<std::uintptr_t>(ptr) & 15u) != 0u) {
    return false;
  }
  const cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(row_bytes), static_cast<cuuint64_t>(rows)};
  const cuuint64_t global_stride[1] = {static_cast<cuuint64_t>(row_bytes)};
  const cuuint32_t box_dim[2] = {static_cast<cuuint32_t>(box_cols), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t elem_stride[2] = {1u, 1u};
  alignas(128) CUtensorMap raw{};
  if (encode(&raw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr), global_dim, global_stride, box_dim,
             elem_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }
  std::memcpy(desc.opaque, &raw, sizeof(desc.opaque));
  return true;
}

__device__ __forceinline__ void mbarrier_init(std::uint64_t* mbar, int arrive_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(arrive_count) : "memory");
#else
  (void)mbar;
  (void)arrive_count;
  __trap();
#endif
}

__device__ __forceinline__ void mbarrier_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#else
  __trap();
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* mbar, std::uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes) : "memory");
#else
  (void)mbar;
  (void)tx_bytes;
  __trap();
#endif
}

__device__ __forceinline__ void mbarrier_arrive(std::uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
#else
  (void)mbar;
  __trap();
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(std::uint64_t* mbar, std::uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "$L_mbar_wait_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x400;\n"
      "@!p bra $L_mbar_wait_%=;\n"
      "}\n" ::"r"(addr),
      "r"(phase)
      : "memory");
#else
  (void)mbar;
  (void)phase;
  __trap();
#endif
}

__device__ __forceinline__ void load_2d(void* smem_dst, const TensorMap* desc, std::uint64_t* mbar, int coord0,
                                        int coord1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
  const std::uint32_t bar = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n" ::"r"(dst),
      "l"(desc), "r"(bar), "r"(coord0), "r"(coord1)
      : "memory");
#else
  (void)smem_dst;
  (void)desc;
  (void)mbar;
  (void)coord0;
  (void)coord1;
  __trap();
#endif
}

__device__ __forceinline__ void load_2d_hint(void* smem_dst, const TensorMap* desc, std::uint64_t* mbar, int coord0,
                                             int coord1, std::uint64_t cache_hint) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (l2::k_hinted<l2::Evict::last>) {
    const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    const std::uint32_t bar = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%3, %4}], [%2], %5;\n" ::"r"(dst),
        "l"(desc), "r"(bar), "r"(coord0), "r"(coord1), "l"(cache_hint)
        : "memory");
  } else {
    load_2d(smem_dst, desc, mbar, coord0, coord1);
  }
#else
  (void)smem_dst;
  (void)desc;
  (void)mbar;
  (void)coord0;
  (void)coord1;
  (void)cache_hint;
  __trap();
#endif
}

__device__ __forceinline__ void load_1d(void* smem_dst, const void* gmem_src, std::uint32_t bytes,
                                        std::uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
  const std::uint32_t bar = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];\n" ::"r"(dst),
      "l"(gmem_src), "r"(bytes), "r"(bar)
      : "memory");
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)bytes;
  (void)mbar;
  __trap();
#endif
}

}  // namespace tela::kernels::tma
