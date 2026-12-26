#include "models/seedvr2/dit.h"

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
#include "models/seedvr2/kernels/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

constexpr std::size_t k_align = 256;

void layout_branch(const ArchConfig& arch, bool skip_mlp, std::size_t& cur, BranchOffsets& out) {
  const std::size_t d_bf16 = std::size_t(arch.dim) * sizeof(__nv_bfloat16);
  const std::size_t hd_bf16 = std::size_t(arch.head_dim) * sizeof(__nv_bfloat16);
  out.attn_shift = quant::advance_offset(cur, d_bf16, k_align);
  out.attn_scale = quant::advance_offset(cur, d_bf16, k_align);
  out.attn_gate = quant::advance_offset(cur, d_bf16, k_align);
  out.mlp_shift = quant::advance_offset(cur, d_bf16, k_align);
  out.mlp_scale = quant::advance_offset(cur, d_bf16, k_align);
  out.mlp_gate = quant::advance_offset(cur, d_bf16, k_align);
  out.norm_q = quant::advance_offset(cur, hd_bf16, k_align);
  out.norm_k = quant::advance_offset(cur, hd_bf16, k_align);

  const bool is_i8 = (arch.weight_format == linear::Format::int8);
  const std::size_t w_elem = is_i8 ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.qkv_w = quant::advance_offset(cur, std::size_t(3) * arch.dim * arch.dim * w_elem, k_align);
  if (is_i8) out.qkv_scale = quant::advance_offset(cur, std::size_t(3) * arch.dim * sizeof(float), k_align);

  out.out_w = quant::advance_offset(cur, std::size_t(arch.dim) * arch.dim * w_elem, k_align);
  if (is_i8) out.out_scale = quant::advance_offset(cur, std::size_t(arch.dim) * sizeof(float), k_align);
  out.out_bias = quant::advance_offset(cur, d_bf16, k_align);

  if (skip_mlp) return;

  const int fc1_rows = (arch.mlp_kind == MlpKind::swiglu) ? (2 * arch.mlp_hidden) : arch.mlp_hidden;
  out.fc1_w = quant::advance_offset(cur, std::size_t(fc1_rows) * arch.dim * w_elem, k_align);
  if (is_i8) out.fc1_scale = quant::advance_offset(cur, std::size_t(fc1_rows) * sizeof(float), k_align);
  out.has_mlp_bias = (arch.mlp_kind == MlpKind::gelu_tanh);
  if (out.has_mlp_bias) out.fc1_bias = quant::advance_offset(cur, std::size_t(fc1_rows) * sizeof(__nv_bfloat16), k_align);

  out.fc2_w = quant::advance_offset(cur, std::size_t(arch.dim) * arch.mlp_hidden * w_elem, k_align);
  if (is_i8) out.fc2_scale = quant::advance_offset(cur, std::size_t(arch.dim) * sizeof(float), k_align);
  if (out.has_mlp_bias) out.fc2_bias = quant::advance_offset(cur, d_bf16, k_align);
}

void pack_branch_small_bf16(const ArchConfig& arch, const std::string& bp, const char* branch,
                            bool skip_mlp, const BranchOffsets& off, auto&& write_bf16) {
  const std::string ada_p = bp + "ada." + branch + ".";
  write_bf16(ada_p + "attn_shift", off.attn_shift, std::size_t(arch.dim));
  write_bf16(ada_p + "attn_scale", off.attn_scale, std::size_t(arch.dim));
  write_bf16(ada_p + "attn_gate", off.attn_gate, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_shift", off.mlp_shift, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_scale", off.mlp_scale, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_gate", off.mlp_gate, std::size_t(arch.dim));
  write_bf16(bp + "attn.norm_q." + branch + ".weight", off.norm_q, std::size_t(arch.head_dim));
  write_bf16(bp + "attn.norm_k." + branch + ".weight", off.norm_k, std::size_t(arch.head_dim));
  write_bf16(bp + "attn.proj_out." + branch + ".bias", off.out_bias, std::size_t(arch.dim));
  if (!skip_mlp && off.has_mlp_bias) {
    const std::string mp = bp + "mlp." + branch + ".";
    write_bf16(mp + "proj_in.bias", off.fc1_bias, std::size_t(arch.mlp_hidden));
    write_bf16(mp + "proj_out.bias", off.fc2_bias, std::size_t(arch.dim));
  }
}

void queue_branch_resident(const Safetensors& st, const ArchConfig& arch, const std::string& bp, const char* branch,
                           bool skip_mlp, const BranchOffsets& off, std::byte* dst_dev, BlockLayout& blk,
                           quant::StagedSmall& small, std::vector<DevCopy>& copies) {
  auto stage_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, bytes)), elems);
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, stage_bf16);

  auto queue_mat = [&](const std::string& stem, std::size_t w_off, std::size_t sc_off, int rows, int cols) {
    quant::queue_matrix_resident(st, stem, rows, cols, arch.weight_format, dst_dev, w_off, sc_off, small, copies,
                                 blk.f16_ranges, "seedvr2 dit");
  };

  queue_mat(bp + "attn.proj_qkv." + branch, off.qkv_w, off.qkv_scale, 3 * arch.dim, arch.dim);
  queue_mat(bp + "attn.proj_out." + branch, off.out_w, off.out_scale, arch.dim, arch.dim);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_elems = std::size_t(h) * arch.dim;
    const std::size_t w_elem = (arch.weight_format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
    queue_mat(mp + "proj_in_gate", off.fc1_w, off.fc1_scale, h, arch.dim);
    queue_mat(mp + "proj_in", off.fc1_w + half_elems * w_elem, off.fc1_scale + std::size_t(h) * sizeof(float), h,
              arch.dim);
  } else {
    queue_mat(mp + "proj_in", off.fc1_w, off.fc1_scale, arch.mlp_hidden, arch.dim);
  }
  queue_mat(mp + "proj_out", off.fc2_w, off.fc2_scale, arch.dim, arch.mlp_hidden);
}

void populate_branch_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const ArchConfig& arch,
                              const std::string& bp, const char* branch, bool skip_mlp, std::size_t blk_heap_off,
                              const BranchOffsets& off, Heap& heap, BlockLayout& blk) {
  const Safetensors& st = *st_owner;
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk_heap_off + rel_off, bytes)), elems);
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, write_bf16);

  auto load_mat = [&](const std::string& stem, std::size_t w_off, std::size_t sc_off, int rows, int cols) {
    quant::populate_matrix_unmapped(st_owner, stem, rows, cols, arch.weight_format, heap, blk_heap_off, w_off, sc_off,
                                    blk.f16_ranges, "seedvr2 dit");
  };

  load_mat(bp + "attn.proj_qkv." + branch, off.qkv_w, off.qkv_scale, 3 * arch.dim, arch.dim);
  load_mat(bp + "attn.proj_out." + branch, off.out_w, off.out_scale, arch.dim, arch.dim);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_elems = std::size_t(h) * arch.dim;
    const std::size_t w_elem = (arch.weight_format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
    load_mat(mp + "proj_in_gate", off.fc1_w, off.fc1_scale, h, arch.dim);
    load_mat(mp + "proj_in", off.fc1_w + half_elems * w_elem, off.fc1_scale + std::size_t(h) * sizeof(float), h,
             arch.dim);
  } else {
    load_mat(mp + "proj_in", off.fc1_w, off.fc1_scale, arch.mlp_hidden, arch.dim);
  }
  load_mat(mp + "proj_out", off.fc2_w, off.fc2_scale, arch.dim, arch.mlp_hidden);
}

void quantize_branch_on_gpu(const Safetensors& st, const ArchConfig& arch, const std::string& bp, const char* branch,
                            bool skip_mlp, const BranchOffsets& off, std::byte* blk_dev, quant::OnTheFlyInt8Stage& qs,
                            cudaStream_t stream) {
  quant::StagedSmall small;
  auto stage_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(blk_dev + rel_off, bytes)), elems);
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, stage_bf16);
  std::vector<DevCopy> small_copies;
  small.append_copies(small_copies);
  if (!small_copies.empty()) qs.upload_batch(small_copies, stream);

  qs.quantize_matrix(st, bp + "attn.proj_qkv." + branch + ".weight", 3 * arch.dim, arch.dim, blk_dev + off.qkv_w,
                     reinterpret_cast<float*>(blk_dev + off.qkv_scale), stream);
  qs.quantize_matrix(st, bp + "attn.proj_out." + branch + ".weight", arch.dim, arch.dim, blk_dev + off.out_w,
                     reinterpret_cast<float*>(blk_dev + off.out_scale), stream);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_bytes = std::size_t(h) * arch.dim;
    auto* sc = reinterpret_cast<float*>(blk_dev + off.fc1_scale);
    qs.quantize_matrix(st, mp + "proj_in_gate.weight", h, arch.dim, blk_dev + off.fc1_w, sc, stream);
    qs.quantize_matrix(st, mp + "proj_in.weight", h, arch.dim, blk_dev + off.fc1_w + half_bytes, sc + h, stream);
  } else {
    qs.quantize_matrix(st, mp + "proj_in.weight", arch.mlp_hidden, arch.dim, blk_dev + off.fc1_w,
                       reinterpret_cast<float*>(blk_dev + off.fc1_scale), stream);
  }
  qs.quantize_matrix(st, mp + "proj_out.weight", arch.dim, arch.mlp_hidden, blk_dev + off.fc2_w,
                     reinterpret_cast<float*>(blk_dev + off.fc2_scale), stream);
}

std::uint64_t hash_seedvr2_weights(const ArchConfig& arch, std::uintptr_t fixed_base, std::uintptr_t heap_base,
                                   int resident_blocks) noexcept {
  return quant::hash_weights_fnv1a({static_cast<std::uint64_t>(arch.depth), static_cast<std::uint64_t>(arch.dim),
                                    static_cast<std::uint64_t>(arch.mm_layers),
                                    static_cast<std::uint64_t>(arch.weight_format), fixed_base, heap_base,
                                    static_cast<std::uint64_t>(resident_blocks)});
}

}

void SeedVr2Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& raw_arch,
                      linear::Format target_format, std::size_t vram_budget_bytes,
                      const std::filesystem::path& spill_dir, cudaStream_t stream) {
  TELA_CHECK(st_owner != nullptr, "seedvr2 dit::load: null safetensors owner");
  gpu::DeviceGuard dg(device_);
  release_vram();
  const Safetensors& st = *st_owner;
  arch_ = raw_arch;
  arch_.weight_format = target_format;
  const bool on_the_fly_int8 = (target_format == linear::Format::int8 && raw_arch.weight_format != linear::Format::int8);
  const std::string& pfx = arch_.prefix;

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
    fixed_.pos_cond = alloc_bf16(pfx + "positive_conditioning", std::size_t(arch_.pos_txt_len) * k_txt_in_dim);
    fixed_.neg_cond = alloc_bf16(pfx + "negative_conditioning", std::size_t(arch_.neg_txt_len) * k_txt_in_dim);
    fixed_.vid_in = make_lin(pfx + "vid_in.proj", arch_.dim, k_vid_in_patch_cols);
    fixed_.txt_in = make_lin(pfx + "txt_in", arch_.dim, k_txt_in_dim);
    fixed_.emb_in = make_lin(pfx + "emb_in.proj_in", arch_.dim, k_sinusoidal_dim);
    fixed_.emb_hid = make_lin(pfx + "emb_in.proj_hid", arch_.dim, arch_.dim);
    fixed_.emb_out = make_lin(pfx + "emb_in.proj_out", 6 * arch_.dim, arch_.dim);
    fixed_.vid_out = make_lin(pfx + "vid_out.proj", k_vid_out_patch_rows, arch_.dim);
    if (arch_.has_vid_out_norm) {
      fixed_.vid_out_norm = alloc_bf16(pfx + "vid_out_norm.weight", std::size_t(arch_.dim));
      fixed_.vid_out_shift = alloc_bf16(pfx + "vid_out_ada.out_shift", std::size_t(arch_.dim));
      fixed_.vid_out_scale = alloc_bf16(pfx + "vid_out_ada.out_scale", std::size_t(arch_.dim));
    }
    auto* ones_dev = b.alloc<__nv_bfloat16>(std::size_t(arch_.dim));
    if (host_base) {
      std::fill_n(hptr(ones_dev), arch_.dim, __float2bfloat16_rn(1.0f));
    }
    fixed_.ones = ones_dev;

    auto* freqs_dev = b.alloc<float>(std::size_t(arch_.rope_freqs_per_axis));
    if (host_base) {
      auto* h_freqs = hptr(freqs_dev);
      if (arch_.rope_kind == RopeKind::pixel_3d) {
        const int n = arch_.rope_freqs_per_axis;
        for (int k = 0; k < n; ++k) {
          const double v = (n <= 1) ? 1.0 : (1.0 + double(k) * (127.0 / double(n - 1)));
          h_freqs[k] = static_cast<float>(v * std::numbers::pi);
        }
      } else {
        read_into(st, pfx + "blocks.0.attn.rope.rope.freqs", h_freqs, std::size_t(arch_.rope_freqs_per_axis));
      }
    }
    fixed_.rope_freqs = freqs_dev;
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
    (void)sb.alloc<__nv_bfloat16>(k_sinusoidal_dim);
    (void)sb.alloc<__nv_bfloat16>(6 * arch_.dim);
    (void)sb.alloc<float>(std::size_t(arch_.depth) * 2 * 6 * arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<norm::Range>(1);
    (void)sb.alloc<norm::Range>(1);
    const std::size_t step_bytes = sb.bytes();
    step_arena_.resize(step_bytes);
    Bump rb = Bump::over(step_arena_.at(0), step_bytes);
    t_sin_dev_ = rb.alloc<__nv_bfloat16>(k_sinusoidal_dim);
    emb_6d_dev_ = rb.alloc<__nv_bfloat16>(6 * arch_.dim);
    mod_staging_dev_ = rb.alloc<float>(std::size_t(arch_.depth) * 2 * 6 * arch_.dim);
    vid_out_shift_dev_ = rb.alloc<float>(arch_.dim);
    vid_out_scale_dev_ = rb.alloc<float>(arch_.dim);
    vid_range_dev_ = rb.alloc<norm::Range>(1);
    txt_range_dev_ = rb.alloc<norm::Range>(1);
  }

  blocks_.clear();
  blocks_.resize(static_cast<std::size_t>(arch_.depth));
  std::size_t total_heap_bytes = 0;
  std::vector<std::size_t> blk_sizes(static_cast<std::size_t>(arch_.depth));
  for (int i = 0; i < arch_.depth; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    blk.shared = (i >= arch_.mm_layers);
    blk.last_vid_only = (i == arch_.depth - 1) && arch_.is_last_layer_vid_only;
    std::size_t cur = 0;
    layout_branch(arch_, false, cur, blk.vid);
    if (!blk.shared) layout_branch(arch_, blk.last_vid_only, cur, blk.txt);
    blk.bytes = round_up(cur, k_align);
    blk_sizes[static_cast<std::size_t>(i)] = blk.bytes;
    total_heap_bytes += blk.bytes;
  }

  const std::size_t gran = heap_.ensure_granularity();
  const std::size_t reserve_bytes = round_up(total_heap_bytes + std::size_t(arch_.depth) * gran, gran);
  if (!spill_dir.empty()) heap_.set_spill_dir(spill_dir);
  heap_.reserve(reserve_bytes);

  const std::size_t max_blk_bytes = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t quant_stage_overhead =
      on_the_fly_int8 ? (std::size_t(arch_.mlp_hidden) * arch_.dim * 8u + max_blk_bytes) : 0u;
  const std::size_t base_work =
      (vram_budget_bytes > 0 && vram_budget_bytes <= (std::size_t(4) << 30)) ? (std::size_t(1200) << 20)
                                                                             : (std::size_t(900) << 20);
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
    log("seedvr2", std::format("quantizing {} blocks on-the-fly to ConvRot-256 INT8 (resident={}/{})", arch_.depth,
                               resident_blocks_, arch_.depth));
    const std::size_t max_mat_elems =
        std::max(std::size_t(3) * arch_.dim * arch_.dim, std::size_t(arch_.mlp_hidden) * arch_.dim);
    const std::string probe_key = pfx + "blocks.0.attn.proj_qkv." + (arch_.mm_layers > 0 ? "vid" : "all") + ".weight";
    const std::size_t elem_b = (st.has(probe_key) && st.at(probe_key).dtype == Dtype::f32) ? sizeof(float) : 2u;
    quant::OnTheFlyInt8Stage qs("seedvr2_otf_upload");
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
      if (blk.shared) {
        quantize_branch_on_gpu(st, arch_, bp, "all", false, blk.vid, dst_dev, qs, stream);
      } else {
        quantize_branch_on_gpu(st, arch_, bp, "vid", false, blk.vid, dst_dev, qs, stream);
        quantize_branch_on_gpu(st, arch_, bp, "txt", blk.last_vid_only, blk.txt, dst_dev, qs, stream);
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
        if (blk.shared) {
          queue_branch_resident(st, arch_, bp, "all", false, blk.vid, dst_dev, blk, small, copies);
        } else {
          queue_branch_resident(st, arch_, bp, "vid", false, blk.vid, dst_dev, blk, small, copies);
          queue_branch_resident(st, arch_, bp, "txt", blk.last_vid_only, blk.txt, dst_dev, blk, small, copies);
        }
      } else {
        if (blk.shared) {
          populate_branch_unmapped(st_owner, arch_, bp, "all", false, blk.heap_offset, blk.vid, heap_, blk);
        } else {
          populate_branch_unmapped(st_owner, arch_, bp, "vid", false, blk.heap_offset, blk.vid, heap_, blk);
          populate_branch_unmapped(st_owner, arch_, bp, "txt", blk.last_vid_only, blk.heap_offset, blk.txt, heap_, blk);
        }
      }
    }
    quant::flush_resident_blocks("seedvr2_dit_upload", heap_, std::span<BlockLayout>(blocks_), resident_blocks_, small,
                                 copies, stream);
  }

  host_pin_degraded_ = quant::finalize_block_ring(heap_, ring_arena_, std::span<const BlockLayout>(blocks_),
                                                  resident_blocks_, ring_slots_, ring_pieces_);

  weights_hash_ = hash_seedvr2_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                       heap_.base_address(), resident_blocks_);
  loaded_ = true;
  parked_ = false;
}

void SeedVr2Dit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  if (!quant::rebudget_block_heap(device_, heap_, ring_arena_, scratch_.capacity(),
                                  std::span<const BlockLayout>(blocks_), resident_blocks_, ring_slots_, parked_,
                                  ring_pieces_, vram_budget_bytes, std::size_t(900) << 20, stream))
    return;
  weights_hash_ = hash_seedvr2_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                       heap_.base_address(), resident_blocks_);
}

}
