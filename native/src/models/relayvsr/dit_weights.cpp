#include "models/relayvsr/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "models/common/quantize.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/relayvsr/schedule.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::relayvsr {
namespace {

constexpr std::size_t k_align = 256;

void layout_linear(int rows, int cols, bool is_i8, std::size_t& cur, LinearOffsets& out) {
  const std::size_t w_elem = is_i8 ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.w = quant::advance_offset(cur, std::size_t(rows) * cols * w_elem, k_align);
  if (is_i8) out.scale = quant::advance_offset(cur, std::size_t(rows) * sizeof(float), k_align);
  out.bias = quant::advance_offset(cur, std::size_t(rows) * sizeof(__nv_bfloat16), k_align);
}

void layout_block(const ArchConfig& arch, BlockLayout& blk) {
  const bool is_i8 = (arch.weight_format == linear::Format::int8);
  const std::size_t d_bf16 = std::size_t(arch.dim) * sizeof(__nv_bfloat16);
  std::size_t cur = 0;

  blk.modulation = quant::advance_offset(cur, std::size_t(6) * d_bf16, k_align);
  blk.sa_norm_q = quant::advance_offset(cur, d_bf16, k_align);
  blk.sa_norm_k = quant::advance_offset(cur, d_bf16, k_align);
  blk.ca_norm_q = quant::advance_offset(cur, d_bf16, k_align);
  blk.ca_norm_k = quant::advance_offset(cur, d_bf16, k_align);
  blk.norm3_w = quant::advance_offset(cur, d_bf16, k_align);
  blk.norm3_b = quant::advance_offset(cur, d_bf16, k_align);

  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_q);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_k);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_v);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_o);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_q);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_k);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_v);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_o);
  layout_linear(arch.ffn_dim, arch.dim, is_i8, cur, blk.ffn0);
  layout_linear(arch.dim, arch.ffn_dim, is_i8, cur, blk.ffn2);

  blk.bytes = round_up(cur, k_align);
}

struct BlockLinearRef {
  const char* stem;
  int rows;
  int cols;
  LinearOffsets off;
};

std::array<BlockLinearRef, 10> block_linears(const ArchConfig& arch, const BlockLayout& blk) noexcept {
  const int d = arch.dim;
  const int f = arch.ffn_dim;
  return {{
      {"self_attn.q", d, d, blk.sa_q},
      {"self_attn.k", d, d, blk.sa_k},
      {"self_attn.v", d, d, blk.sa_v},
      {"self_attn.o", d, d, blk.sa_o},
      {"cross_attn.q", d, d, blk.ca_q},
      {"cross_attn.k", d, d, blk.ca_k},
      {"cross_attn.v", d, d, blk.ca_v},
      {"cross_attn.o", d, d, blk.ca_o},
      {"ffn.0", f, d, blk.ffn0},
      {"ffn.2", d, f, blk.ffn2},
  }};
}

void pack_block_small_bf16(const ArchConfig& arch, const std::string& bp, const BlockLayout& blk, auto&& write_bf16) {
  const std::size_t d = static_cast<std::size_t>(arch.dim);
  write_bf16(bp + "modulation", blk.modulation, 6 * d);
  write_bf16(bp + "self_attn.norm_q.weight", blk.sa_norm_q, d);
  write_bf16(bp + "self_attn.norm_k.weight", blk.sa_norm_k, d);
  write_bf16(bp + "cross_attn.norm_q.weight", blk.ca_norm_q, d);
  write_bf16(bp + "cross_attn.norm_k.weight", blk.ca_norm_k, d);
  write_bf16(bp + "norm3.weight", blk.norm3_w, d);
  write_bf16(bp + "norm3.bias", blk.norm3_b, d);
  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    write_bf16(bp + lr.stem + ".bias", lr.off.bias, static_cast<std::size_t>(lr.rows));
  }
}

void queue_block_resident(const Safetensors& st, const ArchConfig& arch, const std::string& bp, BlockLayout& blk,
                          std::byte* dst_dev, quant::StagedSmall& small, std::vector<DevCopy>& copies) {
  auto stage_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, bytes)), elems);
  };
  pack_block_small_bf16(arch, bp, blk, stage_bf16);

  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    quant::queue_matrix_resident(st, bp + lr.stem, lr.rows, lr.cols, arch.weight_format, dst_dev, lr.off.w,
                                 lr.off.scale, small, copies, blk.f16_ranges, "relayvsr dit");
  }
}

void populate_block_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const ArchConfig& arch,
                             const std::string& bp, BlockLayout& blk, Heap& heap) {
  const Safetensors& st = *st_owner;
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk.heap_offset + rel_off, bytes)), elems);
  };
  pack_block_small_bf16(arch, bp, blk, write_bf16);

  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    quant::populate_matrix_unmapped(st_owner, bp + lr.stem, lr.rows, lr.cols, arch.weight_format, heap,
                                    blk.heap_offset, lr.off.w, lr.off.scale, blk.f16_ranges, "relayvsr dit");
  }
}

std::uint64_t hash_relay_weights(const ArchConfig& arch, std::uintptr_t fixed_base, std::uintptr_t heap_base,
                                 int resident_blocks) noexcept {
  return quant::hash_weights_fnv1a({static_cast<std::uint64_t>(arch.depth), static_cast<std::uint64_t>(arch.dim),
                                    static_cast<std::uint64_t>(arch.ffn_dim),
                                    static_cast<std::uint64_t>(arch.weight_format), fixed_base, heap_base,
                                    static_cast<std::uint64_t>(resident_blocks)});
}

}

void RelayDit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& raw_arch,
                    linear::Format target_format, std::size_t vram_budget_bytes,
                    const std::filesystem::path& spill_dir, cudaStream_t stream) {
  TELA_CHECK(st_owner != nullptr, "relayvsr dit::load: null safetensors owner");
  gpu::DeviceGuard dg(device_);
  release_vram();

  const Safetensors& st = *st_owner;
  arch_ = raw_arch;
  arch_.weight_format = target_format;
  const bool on_the_fly_int8 = (target_format == linear::Format::int8 && raw_arch.weight_format != linear::Format::int8);
  const std::string& pfx = arch_.prefix;
  const int lq_c_in = 3 * (4 * arch_.upscale_factor) * (4 * arch_.upscale_factor);

  auto pack_fixed = [&](Bump& b, std::byte* host_base) {
    auto hptr = [&](auto* dev) {
      return host_base ? reinterpret_cast<decltype(dev)>(
                             host_base + static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev) - b.base))
                       : nullptr;
    };
    auto alloc_bf16 = [&](const std::string& key, std::size_t elems) -> __nv_bfloat16* {
      auto* dev = b.alloc<__nv_bfloat16>(elems);
      if (host_base) read_into(st, key, hptr(dev), elems);
      return dev;
    };
    auto alloc_f32 = [&](const std::string& key, std::size_t elems) -> float* {
      auto* dev = b.alloc<float>(elems);
      if (host_base) read_into(st, key, hptr(dev), elems);
      return dev;
    };
    auto make_lin = [&](const std::string& stem, int rows, int cols) -> nn::Linear {
      nn::Linear l{};
      l.format = linear::Format::bf16;
      l.w.codes = alloc_bf16(stem + ".weight", std::size_t(rows) * cols);
      l.w.bias = alloc_bf16(stem + ".bias", std::size_t(rows));
      l.w.rows = rows;
      l.w.cols = cols;
      l.chunk_rows = 8192;
      return l;
    };

    fixed_.pos_cond = alloc_bf16(pfx + "positive_conditioning", std::size_t(arch_.text_len) * arch_.text_dim);
    fixed_.lq_conv1 = make_lin(pfx + "lq_proj_in.conv1", arch_.lq_hidden1, lq_c_in);
    fixed_.lq_norm1 = alloc_bf16(pfx + "lq_proj_in.norm1.weight", static_cast<std::size_t>(arch_.lq_hidden1));

    const std::size_t conv2_elems = std::size_t(arch_.lq_hidden2) * arch_.lq_hidden1 * 9;
    auto* conv2_dev = b.alloc<__nv_bfloat16>(conv2_elems);
    if (host_base) {
      std::vector<__nv_bfloat16> oihw(conv2_elems);
      read_into(st, pfx + "lq_proj_in.conv2.weight", oihw.data(), conv2_elems);
      transpose_conv2d_oihw_to_ohwi(oihw.data(), hptr(conv2_dev), arch_.lq_hidden2, arch_.lq_hidden1, 3, 3);
    }
    fixed_.lq_conv2_w = conv2_dev;
    fixed_.lq_conv2_bias = alloc_f32(pfx + "lq_proj_in.conv2.bias", static_cast<std::size_t>(arch_.lq_hidden2));
    fixed_.lq_norm2 = alloc_bf16(pfx + "lq_proj_in.norm2.weight", static_cast<std::size_t>(arch_.lq_hidden2));
    fixed_.lq_linear = make_lin(pfx + "lq_proj_in.linear", arch_.dim, arch_.lq_hidden2);

    fixed_.patch_embed_w_f32 =
        alloc_f32(pfx + "patch_embedding.weight", std::size_t(arch_.dim) * arch_.in_channels * 4);
    fixed_.patch_embed_bias_f32 = alloc_f32(pfx + "patch_embedding.bias", static_cast<std::size_t>(arch_.dim));

    fixed_.text_emb0 = make_lin(pfx + "text_embedding.0", arch_.dim, arch_.text_dim);
    fixed_.text_emb2 = make_lin(pfx + "text_embedding.2", arch_.dim, arch_.dim);
    fixed_.time_emb0 = make_lin(pfx + "time_embedding.0", arch_.dim, arch_.freq_dim);
    fixed_.time_emb2 = make_lin(pfx + "time_embedding.2", arch_.dim, arch_.dim);
    fixed_.time_proj = make_lin(pfx + "time_projection.1", 6 * arch_.dim, arch_.dim);

    fixed_.head_mod = alloc_bf16(pfx + "head.modulation", std::size_t(2) * arch_.dim);
    fixed_.head_proj = make_lin(pfx + "head.head", 4 * arch_.out_channels, arch_.dim);

    auto* ones_dev = b.alloc<float>(static_cast<std::size_t>(arch_.dim));
    if (host_base) std::fill_n(hptr(ones_dev), arch_.dim, 1.0f);
    fixed_.ones_f32 = ones_dev;
  };

  Bump measure_fixed{};
  pack_fixed(measure_fixed, nullptr);
  const std::size_t fixed_bytes = measure_fixed.bytes();
  fixed_arena_.resize(fixed_bytes);
  std::vector<std::byte> fixed_host(fixed_bytes);
  Bump real_fixed = Bump::over(fixed_arena_.at(0), fixed_bytes);
  pack_fixed(real_fixed, fixed_host.data());
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(fixed_arena_.at(0), fixed_host.data(), fixed_host.size(), cudaMemcpyHostToDevice, stream));
  }

  {
    Bump sb{};
    (void)sb.alloc<__nv_bfloat16>(arch_.freq_dim);
    (void)sb.alloc<__nv_bfloat16>(arch_.dim);
    (void)sb.alloc<__nv_bfloat16>(6 * arch_.dim);
    (void)sb.alloc<__nv_bfloat16>(std::size_t(arch_.text_len) * arch_.dim);
    (void)sb.alloc<float>(std::size_t(arch_.depth) * 6 * arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<norm::Range>(1);
    const std::size_t step_bytes = sb.bytes();
    step_arena_.resize(step_bytes);
    Bump rb = Bump::over(step_arena_.at(0), step_bytes);
    t_sin_dev_ = rb.alloc<__nv_bfloat16>(arch_.freq_dim);
    e_dev_ = rb.alloc<__nv_bfloat16>(arch_.dim);
    e0_dev_ = rb.alloc<__nv_bfloat16>(6 * arch_.dim);
    context_dev_ = rb.alloc<__nv_bfloat16>(std::size_t(arch_.text_len) * arch_.dim);
    mod_staging_dev_ = rb.alloc<float>(std::size_t(arch_.depth) * 6 * arch_.dim);
    head_shift_dev_ = rb.alloc<float>(arch_.dim);
    head_scale_dev_ = rb.alloc<float>(arch_.dim);
    range_dev_ = rb.alloc<norm::Range>(1);
    context_ready_ = false;
  }

  blocks_.clear();
  blocks_.resize(static_cast<std::size_t>(arch_.depth));
  std::size_t total_heap_bytes = 0;
  std::vector<std::size_t> blk_sizes(static_cast<std::size_t>(arch_.depth));
  for (int i = 0; i < arch_.depth; ++i) {
    layout_block(arch_, blocks_[static_cast<std::size_t>(i)]);
    blk_sizes[static_cast<std::size_t>(i)] = blocks_[static_cast<std::size_t>(i)].bytes;
    total_heap_bytes += blk_sizes[static_cast<std::size_t>(i)];
  }

  const std::size_t gran = heap_.ensure_granularity();
  const std::size_t reserve_bytes = round_up(total_heap_bytes + std::size_t(arch_.depth) * gran, gran);
  if (!spill_dir.empty()) heap_.set_spill_dir(spill_dir);
  heap_.reserve(reserve_bytes);

  const std::size_t max_blk_bytes = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t quant_stage_overhead =
      on_the_fly_int8 ? (std::size_t(arch_.ffn_dim) * arch_.dim * 8u + max_blk_bytes) : 0u;
  const std::size_t base_work =
      (vram_budget_bytes > 0 && vram_budget_bytes <= (std::size_t(4) << 30)) ? (std::size_t(850) << 20)
                                                                             : (std::size_t(750) << 20);
  const std::size_t est_work_bytes = std::max(base_work, quant_stage_overhead + (std::size_t(256) << 20));
  const std::size_t avail = vram::usable_bytes(
      device_, 0, vram_budget_bytes, fixed_arena_.capacity() + step_arena_.capacity() + est_work_bytes);
  const vram::RingPlan rp = vram::pick_ring_plan(avail, blk_sizes, max_blk_bytes, 24.0, 4.0);
  resident_blocks_ = std::clamp(rp.resident_layers, 0, arch_.depth);
  ring_slots_ = (resident_blocks_ < arch_.depth) ? std::max(1, rp.ring_slots) : 0;
  single_ring_slot_ = (resident_blocks_ < arch_.depth && ring_slots_ < 2);
  host_pin_degraded_ = false;
  if (resident_blocks_ < arch_.depth) {
    heap_.reserve_host(reserve_bytes);
  }

  if (on_the_fly_int8) {
    log("relayvsr", std::format("quantizing {} blocks on-the-fly to ConvRot-256 INT8 (resident={}/{})", arch_.depth,
                                resident_blocks_, arch_.depth));
    const std::size_t max_mat_elems = std::max(std::size_t(arch_.dim) * arch_.dim, std::size_t(arch_.ffn_dim) * arch_.dim);
    const std::string probe_key = pfx + "blocks.0.self_attn.q.weight";
    const std::size_t elem_b = (st.has(probe_key) && st.at(probe_key).dtype == Dtype::f32) ? sizeof(float) : 2u;
    quant::OnTheFlyInt8Stage qs("relayvsr_otf_upload");
    qs.init(max_mat_elems * elem_b, resident_blocks_ < arch_.depth ? max_blk_bytes : 0);

    std::size_t unmapped_total = 0;
    for (int i = resident_blocks_; i < arch_.depth; ++i) unmapped_total += blk_sizes[static_cast<std::size_t>(i)];
    const bool spill_tail = (unmapped_total > 0) && os::prefers_nvme_spill(unmapped_total);

    for (int i = 0; i < arch_.depth; ++i) {
      throw_if_cancelled(cancel_flag_);
      BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (i == resident_blocks_) heap_.align_granularity();
      const bool res = (i < resident_blocks_);
      void* ptr = res ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
      blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(ptr) - heap_.base_address());

      std::byte* dst_dev = res ? (reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset) : qs.blk_dev();
      const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
      quant::StagedSmall small;
      auto stage_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
        const std::size_t bytes = elems * sizeof(__nv_bfloat16);
        read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, bytes)), elems);
      };
      pack_block_small_bf16(arch_, bp, blk, stage_bf16);
      std::vector<DevCopy> small_copies;
      small.append_copies(small_copies);
      if (!small_copies.empty()) qs.upload_batch(small_copies, stream);
      for (const BlockLinearRef& lr : block_linears(arch_, blk)) {
        qs.quantize_matrix(st, bp + lr.stem + ".weight", lr.rows, lr.cols, dst_dev + lr.off.w,
                           reinterpret_cast<float*>(dst_dev + lr.off.scale), stream);
      }
      if (!res) {
        if (spill_tail) {
          heap_.spill_device_range(blk.heap_offset, blk.bytes, dst_dev, stream);
        } else {
          std::byte* host_dst = heap_.host_mut_at(blk.heap_offset, blk.bytes);
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(host_dst, dst_dev, blk.bytes, cudaMemcpyDeviceToHost, stream));
        }
      }
    }
    qs.finish(stream);
  } else {
    quant::StagedSmall small;
    std::vector<DevCopy> copies;
    for (int i = 0; i < arch_.depth; ++i) {
      throw_if_cancelled(cancel_flag_);
      BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (i == resident_blocks_) heap_.align_granularity();
      const bool res = (i < resident_blocks_);
      void* ptr = res ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
      blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(ptr) - heap_.base_address());

      const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
      if (res) {
        std::byte* dst_dev = reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset;
        queue_block_resident(st, arch_, bp, blk, dst_dev, small, copies);
      } else {
        populate_block_unmapped(st_owner, arch_, bp, blk, heap_);
      }
    }
    quant::flush_resident_blocks("relayvsr_dit_upload", heap_, std::span<BlockLayout>(blocks_), resident_blocks_, small,
                                 copies, stream);
  }

  host_pin_degraded_ = quant::finalize_block_ring(heap_, ring_arena_, std::span<const BlockLayout>(blocks_),
                                                  resident_blocks_, ring_slots_, ring_pieces_);

  weights_hash_ = hash_relay_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                     heap_.base_address(), resident_blocks_);
  loaded_ = true;
  parked_ = false;
}

void RelayDit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  if (!quant::rebudget_block_heap(device_, heap_, ring_arena_, scratch_.capacity(),
                                  std::span<const BlockLayout>(blocks_), resident_blocks_, ring_slots_, parked_,
                                  ring_pieces_, vram_budget_bytes, std::size_t(800) << 20, stream))
    return;
  weights_hash_ = hash_relay_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                     heap_.base_address(), resident_blocks_);
}

}
