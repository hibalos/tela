#pragma once

#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/h3/dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace tela::model {

struct ControlHeader {
  int blocks = 0;
  std::vector<int> injection_layers;
  int in_channels = 0;
  int curve_dim = model::curve_dim;
  bool inpaint_post_norm = false;
};

struct ControlBlock {
  Block base;
  linear::Weight after_proj;
  const float* after_bias = nullptr;
  int inject_layer = 0;
};

struct ControlRingPlan {
  int resident_blocks = 0;
  int ring_slots = 0;
  std::size_t keep_bytes = 0;
  std::size_t slot_bytes = 0;
  std::size_t ring_bytes = 0;
};

struct JointControlPlan {
  ControlRingPlan control;
  std::size_t dit_budget_bytes = 0;
};

struct ControlNet {
  Heap heap;
  std::filesystem::path path;
  linear::Format format = linear::Format::bf16;
  ControlHeader header;
  std::vector<ControlBlock> blocks;
  std::array<int, block_count> block_at_layer{};
  linear::Weight before_proj;
  const float* before_bias = nullptr;
  const __nv_bfloat16* proj_in = nullptr;
  const float* proj_in_bias = nullptr;
  std::size_t non_block_bytes = 0;
  std::vector<std::size_t> block_offset;
  std::vector<std::size_t> block_bytes;
  int resident_blocks = 0;
  int ring_slots = 0;
  Pieces stream_pieces;
};

namespace controlnet {

ControlHeader probe(const Safetensors& file, const std::filesystem::path& path);
std::size_t estimate_bytes(const std::filesystem::path& path, linear::Format format);
bool needs_conversion(const std::filesystem::path& path, linear::Format format);
std::unique_ptr<ControlNet> load(const std::filesystem::path& path, linear::Format format, cudaStream_t stream,
                                 const std::filesystem::path& spill_dir = {});

bool is_on(const Request& request, float sigma) noexcept;
bool receives_skip(layout::Kind kind) noexcept;
std::size_t scratch_bytes(const Model& model, int rows);
std::size_t mapped_bytes(const Model& model) noexcept;
std::size_t used_bytes(const Model& model) noexcept;
std::size_t buffer_bytes(int rows, std::size_t video_floats) noexcept;

ControlRingPlan plan_ring(std::size_t avail_bytes, std::size_t non_block_bytes,
                          std::span<const std::size_t> block_vmm_bytes,
                          std::span<const std::size_t> block_payload_bytes,
                          double pcie_gbps, double block_compute_ms) noexcept;
JointControlPlan plan_joint_budget(std::size_t total_budget_bytes, std::size_t dit_full_need_bytes,
                                   std::size_t dit_min_bytes, std::size_t dit_blocks_total_bytes,
                                   std::size_t control_non_block_bytes,
                                   std::span<const std::size_t> control_block_vmm_bytes,
                                   std::span<const std::size_t> control_block_payload_bytes,
                                   double pcie_gbps, double block_compute_ms) noexcept;
std::vector<std::size_t> block_vmm_spans(const ControlNet& net);
bool apply_plan(ControlNet& net, const ControlRingPlan& plan, cudaStream_t stream);
ControlBlock rebase_block(const ControlBlock& src, std::uintptr_t old_base, std::uintptr_t new_base) noexcept;

void prepare(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);
void begin(Model& model, const Request& request, const layout::Layout& layout, cudaStream_t stream);
void inject(Model& model, const Request& request, int block, const plan::Position& at, const Modulation& mod,
            const layout::Layout& layout, cudaStream_t stream, Ring* control_ring = nullptr);

}

}
