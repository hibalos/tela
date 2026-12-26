#pragma once

#include "core/arena.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "gpu/memory_plan.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::quant {

enum class Format : std::uint8_t { w4a4, nvfp4 };

struct LinearSpec {
  std::string key;
  std::string full_key;
  int rows = 0;
  int cols = 0;
  int block_idx = 0;
  int rank = 0;
};

struct LayerBounds {
  int max_rows = 0;
  int max_cols = 0;
  int max_rank = 0;
};

LayerBounds layer_bounds(std::span<const LinearSpec> specs);

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots);

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots);

struct ActScalesSpec {
  std::string_view primary_filename;
  std::string_view fallback_filename;
  std::string_view model_label;
};

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, const ActScalesSpec& spec,
                                         bool* used_fallback = nullptr,
                                         std::span<const parse::ModelRoot> model_roots = {});

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override = {},
                            const linear::int4::CalibrateOptions* opts_override = nullptr);

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration);

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration);

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots);

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag = "nvfp4") noexcept;

struct ComfyQuantSpec {
  std::string format;
  std::optional<bool> convrot;
  std::string source;
};

bool has_comfy_quant(const Safetensors& st, std::string_view prefix);
std::optional<ComfyQuantSpec> read_comfy_quant_spec(const Safetensors& st, std::string_view prefix);
int read_int8_convrot_groupsize(const Safetensors& st, std::string_view prefix, int cols);
void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols);
void convrot_inplace(float* x, int cols, int group_size);
void convrot_256_inplace(float* x, int cols);
const TensorView& check_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows);
void read_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows, float* dst);
std::span<const std::byte> read_int8_row_scale_bytes(const Safetensors& st, std::string_view prefix, int rows,
                                                     std::vector<float>& expanded);

struct F16Range {
  std::size_t offset = 0;
  std::size_t elems = 0;
};

void cast_f16_ranges(std::span<const F16Range> ranges, std::byte* dev_base, cudaStream_t stream);
void read_tensor_bytes(const Safetensors& st, const std::string& key, void* dst, std::size_t expected_bytes,
                       std::string_view tag);

inline std::size_t advance_offset(std::size_t& cur, std::size_t bytes, std::size_t align = 256) noexcept {
  cur = round_up(cur, align);
  const std::size_t off = cur;
  cur += bytes;
  return off;
}

inline std::uint64_t hash_weights_fnv1a(std::initializer_list<std::uint64_t> values) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  for (std::uint64_t v : values) {
    h ^= v;
    h *= 1099511628211ull;
  }
  return h;
}

template <class BlockT>
void build_block_ring_pieces(const Heap& heap, std::span<const BlockT> blocks, int resident_blocks,
                             Pieces& out_pieces) {
  out_pieces.copies.clear();
  out_pieces.slot_bytes = 0;
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    out_pieces.slot_bytes = std::max(out_pieces.slot_bytes, blocks[static_cast<std::size_t>(i)].bytes);
  }
  if (out_pieces.slot_bytes == 0) return;
  out_pieces.copies.reserve(static_cast<std::size_t>(blocks.size() - resident_blocks));
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    const BlockT& blk = blocks[static_cast<std::size_t>(i)];
    out_pieces.copies.push_back(heap.host_copies(blk.heap_offset, blk.bytes));
  }
}

template <class BlockT>
void restore_block_heap(Heap& heap, Arena& ring_arena, std::span<const BlockT> blocks, int resident_blocks,
                        int ring_slots, Pieces& ring_pieces, cudaStream_t stream, int restore_from = 0) {
  if (blocks.empty()) return;
  const int depth = static_cast<int>(blocks.size());
  const bool all_res = (resident_blocks >= depth);
  const std::size_t keep_bytes =
      all_res ? heap.used() : blocks[static_cast<std::size_t>(resident_blocks)].heap_offset;
  heap.set_resident(keep_bytes, stream, all_res ? HostPin::unpinned : HostPin::tail);
  if (!all_res && resident_blocks == 0) heap.pin_host_tail(0);
  for (int i = restore_from; i < resident_blocks; ++i) {
    const BlockT& blk = blocks[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap.base()) + blk.heap_offset, stream);
    }
  }
  if (!all_res) {
    build_block_ring_pieces(heap, blocks, resident_blocks, ring_pieces);
    ring_arena.resize(ring_pieces.slot_bytes * static_cast<std::size_t>(ring_slots));
  } else {
    ring_pieces = {};
  }
}

template <class BlockT>
bool rebudget_block_heap(int device, Heap& heap, Arena& ring_arena, std::size_t scratch_bytes,
                         std::span<const BlockT> blocks, int& resident_blocks, int& ring_slots, bool& parked,
                         Pieces& ring_pieces, std::size_t vram_budget_bytes, std::size_t est_work_bytes,
                         cudaStream_t stream) {
  if (blocks.empty()) return false;
  const int depth = static_cast<int>(blocks.size());
  std::vector<std::size_t> blk_sizes(blocks.size());
  std::size_t max_blk = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    blk_sizes[i] = blocks[i].bytes;
    max_blk = std::max(max_blk, blocks[i].bytes);
  }
  const std::size_t owned = heap.mapped_bytes() + ring_arena.capacity() + scratch_bytes;
  const std::size_t avail = vram::usable_bytes(device, owned, vram_budget_bytes, est_work_bytes);
  const vram::RingPlan rp = vram::pick_ring_plan(avail, blk_sizes, max_blk, 24.0, 4.0);
  const int target_res = std::clamp(rp.resident_layers, 0, depth);
  const int target_slots = (target_res < depth) ? std::max(1, rp.ring_slots) : 0;
  const bool was_parked = parked || (resident_blocks > 0 && heap.is_parked());
  if (target_res == resident_blocks && target_slots == ring_slots && !was_parked) return false;

  const int restore_from = was_parked ? 0 : resident_blocks;
  ring_arena.release();
  parked = true;
  restore_block_heap(heap, ring_arena, blocks, target_res, target_slots, ring_pieces, stream, restore_from);
  resident_blocks = target_res;
  ring_slots = target_slots;
  parked = false;
  return true;
}

template <class BlockT>
bool finalize_block_ring(Heap& heap, Arena& ring_arena, std::span<const BlockT> blocks, int resident_blocks,
                         int ring_slots, Pieces& ring_pieces) {
  if (resident_blocks < static_cast<int>(blocks.size())) {
    heap.pin_host_tail(blocks[static_cast<std::size_t>(resident_blocks)].heap_offset);
    const bool pin_degraded = (!heap.host_is_pinned() && heap.borrowed_bytes() == 0);
    build_block_ring_pieces(heap, blocks, resident_blocks, ring_pieces);
    ring_arena.resize(ring_pieces.slot_bytes * static_cast<std::size_t>(ring_slots));
    return pin_degraded;
  }
  ring_pieces = {};
  ring_arena.release();
  return false;
}

struct StagedSmall {
  std::vector<std::byte> buf;
  struct Patch {
    std::size_t host_off;
    std::byte* dst_dev;
    std::size_t bytes;
  };
  std::vector<Patch> patches;

  std::byte* alloc_patch(std::byte* dst_dev, std::size_t bytes) {
    const std::size_t off = round_up(buf.size(), std::size_t(16));
    buf.resize(off + bytes);
    patches.push_back({off, dst_dev, bytes});
    return buf.data() + off;
  }

  void append_copies(std::vector<DevCopy>& out) const {
    for (const Patch& p : patches) {
      out.push_back({p.dst_dev, ByteSource{buf.data() + p.host_off, p.bytes, nullptr, 0}});
    }
  }
};

template <class BlockT>
void flush_resident_blocks(const char* uploader_tag, Heap& heap, std::span<BlockT> blocks, int resident_blocks,
                           const StagedSmall& small, std::vector<DevCopy>& copies, cudaStream_t stream) {
  small.append_copies(copies);
  if (!copies.empty()) {
    PinnedUploader uploader(uploader_tag);
    PinnedUploader::DrainGuard drain(uploader);
    uploader.upload_batch(copies, stream);
  }
  for (int i = 0; i < resident_blocks; ++i) {
    BlockT& blk = blocks[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap.base()) + blk.heap_offset, stream);
      blk.f16_ranges.clear();
    }
  }
}

class OnTheFlyInt8Stage {
 public:
  explicit OnTheFlyInt8Stage(const char* note_tag = "int8_otf_upload");
  ~OnTheFlyInt8Stage() noexcept;
  OnTheFlyInt8Stage(const OnTheFlyInt8Stage&) = delete;
  OnTheFlyInt8Stage& operator=(const OnTheFlyInt8Stage&) = delete;

  void init(std::size_t max_raw_bytes, std::size_t blk_bytes);
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream);
  void quantize_matrix(const Safetensors& st, const std::string& w_key, int rows, int cols, std::byte* dst_codes,
                       float* dst_scale, cudaStream_t compute_stream);
  void finish(cudaStream_t compute_stream);

  std::byte* blk_dev() const noexcept { return blk_dev_; }

 private:
  Arena arena_;
  std::byte* raw_dev_[2] = {nullptr, nullptr};
  std::byte* blk_dev_ = nullptr;
  gpu::Stream copy_stream_;
  gpu::Event h2d_done_[2];
  gpu::Event compute_done_[2];
  bool slot_busy_[2] = {false, false};
  int next_slot_ = 0;
  PinnedUploader uploader_;
};

void queue_matrix_resident(const Safetensors& st, const std::string& stem, int rows, int cols, linear::Format fmt,
                           std::byte* dst_dev, std::size_t w_off, std::size_t sc_off, StagedSmall& small,
                           std::vector<DevCopy>& copies, std::vector<F16Range>& f16_ranges, std::string_view tag);

void populate_matrix_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const std::string& stem, int rows,
                              int cols, linear::Format fmt, Heap& heap, std::size_t blk_heap_off, std::size_t w_off,
                              std::size_t sc_off, std::vector<F16Range>& f16_ranges, std::string_view tag);

std::optional<std::string> detect_safetensors_prefix(const Safetensors& st,
                                                     std::span<const std::string_view> required_keys,
                                                     std::span<const std::string_view> any_of_keys = {});

const TensorView& require_tensor(const Safetensors& st, const std::string& name, std::string_view param = "upscaler");
std::optional<linear::Format> parse_dit_quant(std::string_view value);
linear::Format resolve_dit_weight_format(linear::Format ckpt_format, std::optional<linear::Format> requested, int dim,
                                         int hidden_dim, std::string_view tag, std::string_view hidden_label);
std::filesystem::path find_matching_safetensors(std::span<const parse::ModelRoot> roots,
                                                std::span<const std::string_view> folders,
                                                std::span<const std::string_view> preferred, std::string_view substr_a,
                                                std::string_view substr_b, std::string_view exclude_a = {},
                                                std::string_view exclude_b = {});
std::vector<parse::ModelRoot> vae_search_roots(std::span<const parse::ModelRoot> roots,
                                               const std::filesystem::path& checkpoint);
std::filesystem::path resolve_vae_asset(const std::filesystem::path& explicit_vae,
                                        const std::filesystem::path& checkpoint,
                                        std::span<const parse::ModelRoot> roots, std::string_view log_tag,
                                        std::span<const std::string_view> preferred, std::string_view primary_a,
                                        std::string_view primary_b, std::string_view fallback_a, bool emit_log);

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept;
int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path);
std::string hash_hessian_manifests(const std::filesystem::path& dir);

}

}
