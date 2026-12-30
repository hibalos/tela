#pragma once

#include "core/pinned_uploader.h"
#include "core/safetensors_cuda.h"
#include "kernels/linear/linear.h"
#include "lora/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tela::lora {

struct Factors {
  AdapterKind kind = AdapterKind::lora;
  int out_rows = 0;
  int row_offset = 0;
  float scale = 0.f;
  float alpha_scale = 1.f;
  float strength = 1.f;
  SigmaGate sigma{};
  const float* dora_scale = nullptr;
  bool dora_input_axis = false;

  struct Lora {
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    int rank;
  };
  struct Kron {
    const __nv_bfloat16* w1;
    const __nv_bfloat16* w2;
    int r1, c1, r2, c2;
    bool swap_halves;
  };
  struct Loha {
    const __nv_bfloat16 *w1_a, *w1_b, *w2_a, *w2_b;
    int r1, r2;
  };
  struct Diff {
    const __nv_bfloat16* delta;
  };
  union {
    Lora lora;
    Kron kron;
    Loha loha;
    Diff diff;
  };

  constexpr Factors() noexcept : lora{} {}

  static Factors make_lora(const __nv_bfloat16* a, const __nv_bfloat16* b, int rank, int out_rows, float scale,
                           float alpha_scale, float strength, int row_offset = 0, const float* dora_scale = nullptr,
                           bool dora_input_axis = false, SigmaGate sigma = {}) noexcept {
    Factors f{};
    f.kind = AdapterKind::lora;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.sigma = sigma;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.lora = {a, b, rank};
    return f;
  }

  static Factors make_kron(const __nv_bfloat16* w1, const __nv_bfloat16* w2, int r1, int c1, int r2, int c2,
                           bool swap_halves, float scale, float alpha_scale, float strength, int row_offset = 0,
                           const float* dora_scale = nullptr, bool dora_input_axis = false,
                           SigmaGate sigma = {}) noexcept {
    Factors f{};
    f.kind = AdapterKind::kron;
    f.out_rows = r1 * r2;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.sigma = sigma;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.kron = {w1, w2, r1, c1, r2, c2, swap_halves};
    return f;
  }

  static Factors make_loha(const __nv_bfloat16* w1_a, const __nv_bfloat16* w1_b, const __nv_bfloat16* w2_a,
                           const __nv_bfloat16* w2_b, int r1, int r2, int out_rows, float scale, float alpha_scale,
                           float strength, int row_offset = 0, const float* dora_scale = nullptr,
                           bool dora_input_axis = false, SigmaGate sigma = {}) noexcept {
    Factors f{};
    f.kind = AdapterKind::loha;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.sigma = sigma;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.loha = {w1_a, w1_b, w2_a, w2_b, r1, r2};
    return f;
  }

  static Factors make_diff(const __nv_bfloat16* delta, int out_rows, float scale, float strength, int row_offset = 0,
                           const float* dora_scale = nullptr, bool dora_input_axis = false,
                           SigmaGate sigma = {}) noexcept {
    Factors f{};
    f.kind = AdapterKind::diff;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = 1.f;
    f.strength = strength;
    f.sigma = sigma;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.diff = {delta};
    return f;
  }
};
static_assert(std::is_default_constructible_v<Factors>);
static_assert(std::is_trivially_copyable_v<Factors>);

struct HostFactors {
  std::vector<std::byte> storage;
  std::vector<Factors> items;
  HostFactors() = default;
  HostFactors(const HostFactors&) = delete;
  HostFactors& operator=(const HostFactors&) = delete;
  HostFactors(HostFactors&&) noexcept = default;
  HostFactors& operator=(HostFactors&&) noexcept = default;
};

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader = nullptr);
std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key, std::byte* host_dst,
                                       std::uintptr_t va_base, PinnedUploader* uploader = nullptr);
HostFactors read_host(const Stack& stack, Apply apply, std::string_view key);

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept;
std::uint64_t hash(const Factors& f) noexcept;
bool has_sigma_gate(std::span<const Factors> factors) noexcept;
std::uint64_t sigma_regime_hash(std::span<const Factors> factors, float sigma) noexcept;
bool try_slice_factors(std::span<const Factors> src, int row_begin, int count, std::vector<Factors>& dst);

void set_sigma(float* dst, float val, cudaStream_t stream);

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream,
          void* scratch = nullptr, std::size_t scratch_bytes = 0);
std::uint32_t seed_of(std::string_view key);

inline bool can_branch_down(std::span<const Factors> factors, int full_out_rows = 0) noexcept {
  for (const Factors& f : factors) {
    if (f.scale == 0.f) continue;
    if (f.kind != AdapterKind::lora || f.dora_scale != nullptr) return false;
    if (f.lora.rank <= 0) continue;
    if (f.row_offset != 0) return false;
    if (full_out_rows > 0 && f.out_rows != full_out_rows) return false;
  }
  return true;
}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols,
                                 linear::Input input = linear::Input::plain, bool gated = true, int out_cols = 0);
std::size_t down_scratch_bytes(std::span<const Factors> factors, int rows);
int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols, void* scratch,
                linear::SwiGLUBranch* out, int max_out, cudaStream_t stream, const float* sigma_dev = nullptr);
void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream, int out_cols = 0, const float* sigma_dev = nullptr);
struct BranchSlice {
  int first;
  __nv_bfloat16* y;
};
bool can_share_down(std::span<const Factors> factors, int cols, int out_cols) noexcept;
std::size_t down_packed_bytes(std::span<const Factors> factors, int rows);
void branch_down_packed(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                        __nv_bfloat16* mid, cudaStream_t stream, const float* sigma_dev = nullptr);
void branch_up_slices(std::span<const Factors> factors, const __nv_bfloat16* mid, int row_begin, int rows, int width,
                      std::span<const BranchSlice> slices, cudaStream_t stream, const float* sigma_dev = nullptr);
void branch_slices(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols, int width,
                   std::span<const BranchSlice> slices, void* scratch, cudaStream_t stream,
                   const float* sigma_dev = nullptr);
bool try_branch_swiglu(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                       __nv_bfloat16* fc1, __nv_bfloat16* out, void* scratch, cudaStream_t stream, int out_cols,
                       const float* sigma_dev = nullptr);
void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream, int out_cols = 0,
                 const float* sigma_dev = nullptr);

}  // namespace tela::lora
