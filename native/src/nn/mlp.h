#pragma once

#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::nn {

enum class Activation : std::uint8_t { swiglu, gelu_tanh, gelu_exact, silu };

struct DeviceCaps {
  int cc = 0;
  std::size_t smem_optin_bytes = 0;
  bool has_fp4 = false;
};

enum class EpilogueKind : std::uint8_t { plain, swiglu, gelu_tanh, adaln, branch_lora };

enum class DispatchPath : std::uint8_t {
  unsupported,
  bf16_split,
  int8_split,
  int8_swiglu_quant,
  int4_split,
  int4_swiglu_quant,
  w4a8_split,
  w4a8_swiglu_quant,
  nvfp4_split,
  nvfp4_swiglu,
  nvfp4a8_split,
  nvfp4a8_swiglu,
};
inline constexpr std::size_t k_dispatch_path_count = static_cast<std::size_t>(DispatchPath::nvfp4a8_swiglu) + 1;
static_assert(k_dispatch_path_count == 12 && static_cast<std::size_t>(DispatchPath::unsupported) == 0);

DispatchPath pick_dispatch_path(const DeviceCaps& caps, linear::Format format, linear::Path path,
                                EpilogueKind epilogue, int rows, int hidden_dim, int ffn_dim,
                                int group_size = 256, int rank = 32) noexcept;

struct MlpHooks {
  int tap_fc1_slot = 0;
  PostChunkFn post_fc1_pre_act = nullptr;
  PostChunkFn post_fc2 = nullptr;
  void* post_ctx = nullptr;
  int post_begin = 0;
  int post_end = 0;
  bool post_fc1_needs_input = false;
};

struct Mlp {
  Linear fc1{};
  Linear fc2{};
  Activation act = Activation::swiglu;
  int chunk_rows = 4096;
  int fused_chunk_rows = 0;
  bool swiglu_quant = true;

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                   const MlpHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, fc2.out_features());
    forward(c, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h,
              const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const AdaNorm& norm, const Gate& gate,
              const MlpHooks& hooks = {}) const;
};

static_assert(std::is_trivially_copyable_v<Mlp>);

}
