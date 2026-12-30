#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/common/graph.h"
#include "models/common/quantize.h"
#include "gpu/memory_plan.h"
#include "models/ideogram4/config.h"
#include "nn/linear.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace tela::models::ideogram4 {

struct LinearSlot {
  std::size_t codes_off = 0;
  std::size_t scale_off = 0;
  std::size_t bias_off = 0;
  int rows = 0;
  int cols = 0;
  linear::Format format = linear::Format::bf16;
  bool has_bias = false;
  std::span<const lora::Factors> branch{};
};

struct BlockLayout {
  std::size_t heap_offset = 0;
  std::size_t bytes = 0;
  std::vector<quant::F16Range> f16_ranges;

  std::size_t attention_norm1 = 0;
  std::size_t attention_norm2 = 0;
  std::size_t ffn_norm1 = 0;
  std::size_t ffn_norm2 = 0;
  std::size_t norm_q = 0;
  std::size_t norm_k = 0;

  LinearSlot adaln_modulation{};
  LinearSlot qkv{};
  LinearSlot o{};
  LinearSlot w13{};
  LinearSlot w2{};
};

struct FixedWeights {
  const __nv_bfloat16* embed_image_indicator = nullptr;
  const __nv_bfloat16* ref_latent_indicator = nullptr;
  const __nv_bfloat16* llm_cond_norm = nullptr;
  const float* zero_shift = nullptr;
  const float* latent_shift = nullptr;
  const float* latent_scale = nullptr;

  nn::Linear input_proj{};
  nn::Linear ref_latent_proj{};
  nn::Linear llm_cond_proj{};
  nn::Linear t_mlp_in{};
  nn::Linear t_mlp_out{};
  nn::Linear adaln_proj{};
  nn::Linear final_adaln{};
  nn::Linear final_linear{};
  bool has_ref_proj = false;
};

struct WarmShapeKey {
  int device = 0;
  int l_text = 0;
  int l_ref = 0;
  int l_img = 0;
  int num_layers = 0;
  int emb_dim = 0;
  int num_heads = 0;
  int intermediate_size = 0;
  int linear_chunk_rows = 0;
  linear::Format format = linear::Format::bf16;
  bool use_fp8_attn = false;

  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uint64_t lora_generation = 0;
  std::uintptr_t z_ptr = 0;
  std::uintptr_t v_ptr = 0;
  std::uintptr_t cond_h_ptr = 0;
  std::uintptr_t rope_cos_ptr = 0;
  std::uintptr_t rope_sin_ptr = 0;
  std::uintptr_t adaln_slot_ptr = 0;
  std::uintptr_t final_silu_slot_ptr = 0;
  std::uintptr_t sigma_slot_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const GraphKey&) const = default;
};

struct CondSpec {
  const __nv_bfloat16* llm_features_host = nullptr;
  int l_text = 0;
  const __nv_bfloat16* ref_tokens_dev = nullptr;
  int l_ref = 0;
  std::span<const std::pair<int, int>> ref_grids{};
  int grid_h = 0;
  int grid_w = 0;
};

class Ideogram4Dit {
 public:
  Ideogram4Dit() noexcept = default;
  ~Ideogram4Dit() noexcept;
  Ideogram4Dit(const Ideogram4Dit&) = delete;
  Ideogram4Dit& operator=(const Ideogram4Dit&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
            std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
            const std::filesystem::path& spill_dir, cudaStream_t stream, std::size_t peer_vram_bytes = 0);
  void set_resident(int resident_blocks, cudaStream_t stream, int ring_slots = 2);
  void set_vram_budget(std::size_t vram_budget_bytes) noexcept { vram_budget_bytes_ = vram_budget_bytes; }
  void rebudget(std::size_t vram_budget_bytes, cudaStream_t stream, std::size_t peer_vram_bytes = 0, int l_total = 0);
  void release_scratch() noexcept;
  bool free_vram(cudaStream_t stream);
  void release_vram() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  bool is_parked() const noexcept { return loaded_ && parked_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  linear::Format format() const noexcept { return format_; }
  int resident_blocks() const noexcept { return resident_blocks_; }
  int ring_slots() const noexcept { return ring_slots_; }
  std::uint64_t lora_generation() const noexcept { return lora_generation_; }
  const float* latent_shift_dev() const noexcept { return fixed_.latent_shift; }
  const float* latent_scale_dev() const noexcept { return fixed_.latent_scale; }
  std::size_t fixed_weight_bytes() const noexcept { return fixed_arena_.capacity() + branch_arena_.capacity(); }
  std::size_t block_bytes(int idx) const noexcept { return blocks_[static_cast<std::size_t>(idx)].bytes; }
  std::size_t scratch_bytes() const noexcept {
    return cond_arena_.capacity() + step_arena_.capacity() + scratch_.capacity();
  }
  std::size_t vram_mapped_bytes() const noexcept {
    return fixed_arena_.capacity() + branch_arena_.capacity() + heap_.mapped() + ring_arena_.capacity() +
           cond_arena_.capacity() + step_arena_.capacity() + scratch_.capacity();
  }
  std::size_t full_vram_bytes(int l_total = 0) const noexcept;
  static std::size_t estimate_vram_bytes(const ArchConfig& arch, linear::Format format, int l_total = 0) noexcept;
  std::size_t host_shadow_bytes() const noexcept { return heap_.host_shadow_bytes(); }
  std::size_t spill_bytes() const noexcept { return heap_.spill_bytes(); }

  void prepare_conditioning(const CondSpec& spec, cudaStream_t stream);
  void prepare_timesteps(std::span<const float> t_values, cudaStream_t stream);
  void evaluate_step(int step_idx, const float* z_f32_dev, __nv_bfloat16* v_bf16_dev, plan::CudaGraph graph_mode,
                     cudaStream_t stream, void (*on_block)(void* ctx, int block, int total) = nullptr,
                     void* on_block_ctx = nullptr);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }
  std::size_t graph_cache_size() const noexcept { return graph_cache_.entries.size(); }

 private:
  vram::RingPlan plan_ring(std::size_t vram_budget_bytes, std::size_t peer_vram_bytes, int l_total) const;
  void ensure_restored(cudaStream_t stream);
  void ensure_scratch(std::size_t bytes);
  void refresh_weights_hash() noexcept;
  void run_body_impl(nn::Ctx& c, const float* z_f32_dev, __nv_bfloat16* v_bf16_dev, bool all_resident,
                     void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);
  void run_body(const float* z_f32_dev, __nv_bfloat16* v_bf16_dev, bool all_resident, cudaStream_t stream,
                void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  ArchConfig arch_{};
  linear::Format format_ = linear::Format::bf16;
  std::size_t vram_budget_bytes_ = 0;
  bool loaded_ = false;
  bool parked_ = false;
  std::uint64_t weights_hash_ = 0;
  std::uint64_t lora_generation_ = 0;

  Arena fixed_arena_;
  Arena branch_arena_;
  std::vector<std::vector<lora::Factors>> branch_tables_;
  FixedWeights fixed_{};

  Heap heap_;
  std::vector<BlockLayout> blocks_;
  int resident_blocks_ = 0;
  int ring_slots_ = 0;
  Arena ring_arena_;
  Pieces ring_pieces_;

  Arena cond_arena_;
  __nv_bfloat16* cond_h_dev_ = nullptr;
  float* rope_cos_dev_ = nullptr;
  float* rope_sin_dev_ = nullptr;
  int cond_l_text_ = 0;
  int cond_l_ref_ = 0;
  int cond_l_img_ = 0;

  Arena step_arena_;
  __nv_bfloat16* adaln_all_dev_ = nullptr;
  __nv_bfloat16* final_silu_all_dev_ = nullptr;
  __nv_bfloat16* adaln_slot_dev_ = nullptr;
  __nv_bfloat16* final_silu_slot_dev_ = nullptr;
  float* sigma_slot_dev_ = nullptr;
  std::vector<float> step_sigmas_;
  int prepared_steps_ = 0;

  Arena scratch_;
  model::GraphCache<GraphKey, std::monostate, 4, WarmShapeKey, 16> graph_cache_;
};

}
