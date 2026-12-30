#include "models/ideogram4/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/quantize.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/ideogram4/lora_policy.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::ideogram4 {
namespace {

constexpr std::size_t k_align = 256;

bool is_i8_tensor(const Safetensors& st, const std::string& weight_key) {
  return st.has(weight_key) && st.at(weight_key).dtype == Dtype::i8;
}

linear::Format slot_format_for(const Safetensors& st, const std::string& first_w_key, linear::Format target_format,
                               bool allow_otf_int8) {
  if (is_i8_tensor(st, first_w_key)) return linear::Format::int8;
  if (allow_otf_int8 && target_format == linear::Format::int8) return linear::Format::int8;
  return linear::Format::bf16;
}

void layout_linear_slot(std::size_t& cur, int rows, int cols, linear::Format fmt, bool has_bias, LinearSlot& out) {
  out.rows = rows;
  out.cols = cols;
  out.format = fmt;
  out.has_bias = has_bias;
  const std::size_t w_elem = (fmt == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.codes_off = quant::advance_offset(cur, std::size_t(rows) * std::size_t(cols) * w_elem, k_align);
  out.scale_off = (fmt == linear::Format::int8) ? quant::advance_offset(cur, std::size_t(rows) * sizeof(float), k_align) : 0;
  out.bias_off = has_bias ? quant::advance_offset(cur, std::size_t(rows) * sizeof(__nv_bfloat16), k_align) : 0;
}

std::string layer_prefix(const ArchConfig& arch, int idx) {
  return arch.prefix + "layers." + std::to_string(idx) + ".";
}

std::vector<lora::Linear> build_lora_linears(const ArchConfig& arch) {
  std::vector<lora::Linear> out;
  out.reserve(static_cast<std::size_t>(arch.num_layers) * 5u + 8u);
  auto add = [&](std::string key, int rows, int cols, bool has_bias, bool step_invariant = false) {
    out.push_back(lora::Linear{std::move(key), rows, cols, rows, lora::BranchKind::kernel, has_bias, 0, step_invariant});
  };
  add("input_proj", arch.emb_dim, arch.in_channels, true);
  if (arch.has_ref_cond) add("ref_latent_proj", arch.emb_dim, arch.ref_in_channels, true, true);
  add("llm_cond_proj", arch.emb_dim, arch.llm_features_dim, true, true);
  add("t_embedding.mlp_in", arch.emb_dim, arch.emb_dim, true, true);
  add("t_embedding.mlp_out", arch.emb_dim, arch.emb_dim, true, true);
  add("adaln_proj", arch.adaln_dim, arch.emb_dim, true, true);
  add("final_layer.adaln_modulation", arch.emb_dim, arch.adaln_dim, true);
  add("final_layer.linear", arch.in_channels, arch.emb_dim, true);
  for (int i = 0; i < arch.num_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    add(p + "adaln_modulation", 4 * arch.emb_dim, arch.adaln_dim, true);
    add(p + "attention.qkv", 3 * arch.emb_dim, arch.emb_dim, false);
    add(p + "attention.o", arch.emb_dim, arch.emb_dim, false);
    add(p + "feed_forward.w13", 2 * arch.intermediate_size, arch.emb_dim, false);
    add(p + "feed_forward.w2", arch.emb_dim, arch.intermediate_size, false);
  }
  return out;
}

struct FoldScratch {
  Arena dev;
  float* w_f32 = nullptr;
  std::byte* raw = nullptr;
  std::byte* fold_ws = nullptr;
  std::size_t fold_ws_bytes = 0;
  std::size_t max_elems = 0;

  void ensure(std::size_t elems, std::size_t factor_bytes) {
    const std::size_t ws = std::max<std::size_t>(factor_bytes + (std::size_t(32) << 20), std::size_t(64) << 20);
    if (elems <= max_elems && ws <= fold_ws_bytes && dev.capacity() > 0) return;
    max_elems = std::max(max_elems, elems);
    fold_ws_bytes = std::max(fold_ws_bytes, ws);
    Bump m{};
    (void)m.alloc<float>(max_elems);
    (void)m.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    (void)m.alloc<std::byte>(fold_ws_bytes);
    dev.resize(m.bytes());
    Bump b = Bump::over(dev.at(0), dev.capacity());
    w_f32 = b.alloc<float>(max_elems);
    raw = b.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    fold_ws = b.alloc<std::byte>(fold_ws_bytes);
  }
};

void load_tensor_to_f32_dev(const Safetensors& st, const std::string& stem, int rows, int cols, float* dst_f32,
                            std::byte* raw_tmp, cudaStream_t stream) {
  const std::string w_key = stem + ".weight";
  const TensorView& tv = quant::require_tensor(st, w_key, "ideogram4");
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  if (tv.dtype == Dtype::i8) {
    quant::verify_convrot_256(st, stem, cols);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, stem, rows, scales.data());
    auto* codes_dev = reinterpret_cast<std::int8_t*>(raw_tmp);
    auto* scales_dev = reinterpret_cast<float*>(raw_tmp + round_up(elems, k_align));
    std::vector<std::int8_t> codes_host(elems);
    quant::read_tensor_bytes(st, w_key, codes_host.data(), elems, "ideogram4 dit");
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(codes_dev, codes_host.data(), elems, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scales_dev, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    linear::Weight w{};
    w.codes = codes_dev;
    w.scale = scales_dev;
    w.rows = rows;
    w.cols = cols;
    linear::int8::dequantize_weight(w, dst_f32, stream);
  } else {
    std::vector<float> host_f32(elems);
    read_into(st, w_key, host_f32.data(), elems);
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(dst_f32, host_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

void write_folded_matrix_dev(const Safetensors& st, std::span<const std::string> part_stems,
                             std::span<const int> part_rows, int total_rows, int cols, linear::Format dst_fmt,
                             const lora::Stack* stack, const std::string& lora_key, std::byte* dst_codes_dev,
                             float* dst_scale_dev, FoldScratch& fs, cudaStream_t stream) {
  const std::size_t total_elems = std::size_t(total_rows) * std::size_t(cols);
  const bool has_fold = stack && lora::has_entries(*stack, lora::Apply::fold, lora_key);
  const std::size_t fbytes = has_fold ? lora::factor_bytes(*stack, lora::Apply::fold, lora_key) : 0;
  fs.ensure(total_elems, fbytes);

  std::size_t row_off = 0;
  for (std::size_t p = 0; p < part_stems.size(); ++p) {
    load_tensor_to_f32_dev(st, part_stems[p], part_rows[p], cols, fs.w_f32 + row_off * std::size_t(cols), fs.raw, stream);
    row_off += static_cast<std::size_t>(part_rows[p]);
  }
  if (has_fold) {
    Arena fac_arena;
    fac_arena.resize(fbytes);
    const std::vector<lora::Factors> factors = lora::read_factors(*stack, lora::Apply::fold, lora_key, fac_arena.at(0), stream);
    gpu::StreamSyncGuard sg(stream);
    lora::fold(fs.w_f32, total_rows, cols, factors, stream, fs.fold_ws, fs.fold_ws_bytes);
  }

  if (dst_fmt == linear::Format::int8) {
    linear::Weight w{};
    w.codes = dst_codes_dev;
    w.scale = dst_scale_dev;
    w.rows = total_rows;
    w.cols = cols;
    linear::int8::quantize_weight(fs.w_f32, std::nullopt, w, stream);
  } else {
    norm::f32_to_bf16(fs.w_f32, reinterpret_cast<__nv_bfloat16*>(dst_codes_dev), total_elems, stream);
  }
}

void read_bias_bf16(const Safetensors& st, const std::string& bias_key, int rows, const lora::Stack* stack,
                    const std::string& lora_key, __nv_bfloat16* dst_host) {
  if (stack && lora::has_bias_entries(*stack, lora::Apply::fold, lora_key)) {
    std::vector<float> tmp(static_cast<std::size_t>(rows));
    read_into(st, bias_key, tmp.data(), tmp.size());
    lora::fold_bias(*stack, lora::Apply::fold, lora_key, tmp);
    for (int i = 0; i < rows; ++i) dst_host[i] = __float2bfloat16_rn(tmp[static_cast<std::size_t>(i)]);
  } else {
    read_into(st, bias_key, dst_host, static_cast<std::size_t>(rows));
  }
}

std::string attn_o_stem(const ArchConfig& arch, const std::string& bp) {
  return arch.split_qkv ? (bp + "attention.to_out.0") : (bp + "attention.o");
}

void block_matrix_parts(const ArchConfig& arch, const std::string& bp, int which, std::vector<std::string>& stems,
                        std::vector<int>& rows, std::string& lora_key) {
  stems.clear();
  rows.clear();
  const int p_off = static_cast<int>(arch.prefix.size());
  const std::string base_lora = bp.substr(static_cast<std::size_t>(p_off));
  switch (which) {
    case 0:
      stems = {bp + "adaln_modulation"};
      rows = {4 * arch.emb_dim};
      lora_key = base_lora + "adaln_modulation";
      break;
    case 1:
      if (arch.split_qkv) {
        stems = {bp + "attention.to_q", bp + "attention.to_k", bp + "attention.to_v"};
        rows = {arch.emb_dim, arch.emb_dim, arch.emb_dim};
      } else {
        stems = {bp + "attention.qkv"};
        rows = {3 * arch.emb_dim};
      }
      lora_key = base_lora + "attention.qkv";
      break;
    case 2:
      stems = {attn_o_stem(arch, bp)};
      rows = {arch.emb_dim};
      lora_key = base_lora + "attention.o";
      break;
    case 3:
      stems = {bp + "feed_forward.w1", bp + "feed_forward.w3"};
      rows = {arch.intermediate_size, arch.intermediate_size};
      lora_key = base_lora + "feed_forward.w13";
      break;
    case 4:
      stems = {bp + "feed_forward.w2"};
      rows = {arch.emb_dim};
      lora_key = base_lora + "feed_forward.w2";
      break;
    default: break;
  }
}

const LinearSlot& block_slot_by_idx(const BlockLayout& blk, int which) noexcept {
  switch (which) {
    case 0: return blk.adaln_modulation;
    case 1: return blk.qkv;
    case 2: return blk.o;
    case 3: return blk.w13;
    default: return blk.w2;
  }
}

void layout_block(const Safetensors& st, const ArchConfig& arch, int blk_idx, linear::Format target_format,
                  BlockLayout& out) {
  const std::string bp = layer_prefix(arch, blk_idx);
  const std::size_t d_bf16 = std::size_t(arch.emb_dim) * sizeof(__nv_bfloat16);
  const std::size_t hd_bf16 = std::size_t(arch.head_dim) * sizeof(__nv_bfloat16);

  std::size_t cur = 0;
  out.attention_norm1 = quant::advance_offset(cur, d_bf16, k_align);
  out.attention_norm2 = quant::advance_offset(cur, d_bf16, k_align);
  out.ffn_norm1 = quant::advance_offset(cur, d_bf16, k_align);
  out.ffn_norm2 = quant::advance_offset(cur, d_bf16, k_align);
  out.norm_q = quant::advance_offset(cur, hd_bf16, k_align);
  out.norm_k = quant::advance_offset(cur, hd_bf16, k_align);

  const linear::Format adaln_fmt = slot_format_for(st, bp + "adaln_modulation.weight", target_format, true);
  const std::string qkv_probe = arch.split_qkv ? (bp + "attention.to_q.weight") : (bp + "attention.qkv.weight");
  const linear::Format qkv_fmt = slot_format_for(st, qkv_probe, target_format, true);
  const linear::Format o_fmt = slot_format_for(st, attn_o_stem(arch, bp) + ".weight", target_format, true);
  const linear::Format w13_fmt = slot_format_for(st, bp + "feed_forward.w1.weight", target_format, true);
  const linear::Format w2_fmt = slot_format_for(st, bp + "feed_forward.w2.weight", target_format, true);

  layout_linear_slot(cur, 4 * arch.emb_dim, arch.adaln_dim, adaln_fmt, true, out.adaln_modulation);
  layout_linear_slot(cur, 3 * arch.emb_dim, arch.emb_dim, qkv_fmt, false, out.qkv);
  layout_linear_slot(cur, arch.emb_dim, arch.emb_dim, o_fmt, false, out.o);
  layout_linear_slot(cur, 2 * arch.intermediate_size, arch.emb_dim, w13_fmt, false, out.w13);
  layout_linear_slot(cur, arch.emb_dim, arch.intermediate_size, w2_fmt, false, out.w2);

  out.bytes = round_up(cur, k_align);
}

void write_block_small_bf16(const ArchConfig& arch, const std::string& bp,
                            const BlockLayout& blk, const lora::Stack* stack, auto&& write_norm, auto&& write_bias) {
  write_norm(bp + "attention_norm1.weight", blk.attention_norm1, std::size_t(arch.emb_dim));
  write_norm(bp + "attention_norm2.weight", blk.attention_norm2, std::size_t(arch.emb_dim));
  write_norm(bp + "ffn_norm1.weight", blk.ffn_norm1, std::size_t(arch.emb_dim));
  write_norm(bp + "ffn_norm2.weight", blk.ffn_norm2, std::size_t(arch.emb_dim));
  write_norm(bp + "attention.norm_q.weight", blk.norm_q, std::size_t(arch.head_dim));
  write_norm(bp + "attention.norm_k.weight", blk.norm_k, std::size_t(arch.head_dim));
  const std::string base_lora = bp.substr(arch.prefix.size());
  write_bias(bp + "adaln_modulation.bias", base_lora + "adaln_modulation", blk.adaln_modulation.bias_off,
             4 * arch.emb_dim, stack);
}

bool block_needs_gpu_build(const Safetensors& st, const ArchConfig& arch, int blk_idx, const BlockLayout& blk,
                           const lora::Stack* stack) {
  const std::string bp = layer_prefix(arch, blk_idx);
  std::vector<std::string> stems;
  std::vector<int> rows;
  std::string lkey;
  for (int m = 0; m < 5; ++m) {
    block_matrix_parts(arch, bp, m, stems, rows, lkey);
    const LinearSlot& s = block_slot_by_idx(blk, m);
    if (stack && lora::has_entries(*stack, lora::Apply::fold, lkey)) return true;
    for (const std::string& stem : stems) {
      const bool raw_i8 = is_i8_tensor(st, stem + ".weight");
      if (s.format == linear::Format::int8 && !raw_i8) return true;
      if (s.format == linear::Format::bf16 && raw_i8) return true;
    }
  }
  return false;
}

std::size_t estimate_workspace_bytes(const ArchConfig& arch, int l_total = 0) noexcept {
  const std::size_t l_est = (l_total > 0) ? std::max<std::size_t>(static_cast<std::size_t>(l_total), 4608) : 4608;
  const std::size_t d = static_cast<std::size_t>(std::max(arch.emb_dim, 0));
  const std::size_t mlp = static_cast<std::size_t>(std::max(arch.intermediate_size, 0));
  const std::size_t h_buf = l_est * d * sizeof(__nv_bfloat16);
  const std::size_t qkv_buf = l_est * 3u * d * sizeof(__nv_bfloat16);
  const std::size_t mlp_rows = std::min<std::size_t>(l_est, 4096);
  const std::size_t mlp_buf = mlp_rows * 2u * mlp * sizeof(__nv_bfloat16);
  return vram::sat_add(vram::sat_add(h_buf * 3u, qkv_buf), vram::sat_add(mlp_buf, std::size_t(128) << 20));
}

std::size_t estimate_fixed_weight_bytes(const ArchConfig& arch) noexcept {
  const std::size_t d = static_cast<std::size_t>(std::max(arch.emb_dim, 0));
  const std::size_t adaln = static_cast<std::size_t>(std::max(arch.adaln_dim, 0));
  const std::size_t in_ch = static_cast<std::size_t>(std::max(arch.in_channels, 0));
  const std::size_t ref_ch = arch.has_ref_cond ? static_cast<std::size_t>(std::max(arch.ref_in_channels, 0)) : 0;
  const std::size_t llm = static_cast<std::size_t>(std::max(arch.llm_features_dim, 0));
  const std::size_t elems = d * in_ch + d * ref_ch + d * llm + 2u * d * d + 2u * adaln * d + in_ch * d;
  return vram::sat_add(elems * sizeof(__nv_bfloat16), std::size_t(4) << 20);
}

std::size_t estimate_block_weight_bytes(const ArchConfig& arch, linear::Format format) noexcept {
  const std::size_t d = static_cast<std::size_t>(std::max(arch.emb_dim, 0));
  const std::size_t adaln = static_cast<std::size_t>(std::max(arch.adaln_dim, 0));
  const std::size_t mlp = static_cast<std::size_t>(std::max(arch.intermediate_size, 0));
  const std::size_t w_elem = (format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  const std::size_t mat_elems = 4u * d * adaln + 4u * d * d + 3u * mlp * d;
  const std::size_t scale_overhead =
      (format == linear::Format::int8) ? (8u * d + 2u * mlp) * sizeof(float) : std::size_t(0);
  const std::size_t norm_overhead = (8u * d + 2u * static_cast<std::size_t>(std::max(arch.head_dim, 0))) * sizeof(__nv_bfloat16);
  return round_up(vram::sat_add(mat_elems * w_elem, vram::sat_add(scale_overhead, norm_overhead)), k_align);
}

}

std::size_t Ideogram4Dit::full_vram_bytes(int l_total) const noexcept {
  if (!loaded_) return estimate_vram_bytes(arch_, format_, l_total);
  return vram::sat_add(vram::sat_add(fixed_weight_bytes(), heap_.used()), estimate_workspace_bytes(arch_, l_total));
}

std::size_t Ideogram4Dit::estimate_vram_bytes(const ArchConfig& arch, linear::Format format, int l_total) noexcept {
  const std::size_t layers = static_cast<std::size_t>(std::max(arch.num_layers, 0));
  const std::size_t blocks_bytes = layers * estimate_block_weight_bytes(arch, format);
  return vram::sat_add(vram::sat_add(estimate_fixed_weight_bytes(arch), blocks_bytes),
                       estimate_workspace_bytes(arch, l_total));
}

vram::RingPlan Ideogram4Dit::plan_ring(std::size_t vram_budget_bytes, std::size_t peer_vram_bytes, int l_total) const {
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.num_layers));
  std::size_t max_blk = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    blk_bytes_list[static_cast<std::size_t>(i)] = blocks_[static_cast<std::size_t>(i)].bytes;
    max_blk = std::max(max_blk, blk_bytes_list[static_cast<std::size_t>(i)]);
  }
  const std::size_t owned = vram::sat_add(vram_mapped_bytes(), peer_vram_bytes);
  const std::size_t fixed =
      vram::sat_add(peer_vram_bytes, vram::sat_add(fixed_weight_bytes(), estimate_workspace_bytes(arch_, l_total)));
  const std::size_t usable = vram::usable_bytes(device_, owned, vram_budget_bytes, fixed);
  return vram::pick_ring_plan(usable, blk_bytes_list, max_blk, 24.0, 2.5);
}

void Ideogram4Dit::refresh_weights_hash() noexcept {
  weights_hash_ = quant::hash_weights_fnv1a({
      static_cast<std::uint64_t>(arch_.num_layers),
      static_cast<std::uint64_t>(arch_.emb_dim),
      static_cast<std::uint64_t>(arch_.num_heads),
      static_cast<std::uint64_t>(arch_.intermediate_size),
      static_cast<std::uint64_t>(format_),
      reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
      reinterpret_cast<std::uintptr_t>(branch_arena_.at(0)),
      heap_.base_address(),
      static_cast<std::uint64_t>(resident_blocks_),
      lora_generation_,
  });
}

void Ideogram4Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& raw_arch,
                        linear::Format target_format, std::span<const lora::File> lora_files,
                        std::size_t vram_budget_bytes, const std::filesystem::path& spill_dir, cudaStream_t stream,
                        std::size_t peer_vram_bytes) {
  TELA_CHECK(st_owner != nullptr, "ideogram4 dit::load: null safetensors owner");
  gpu::DeviceGuard dg(device_);
  release_vram();
  bool committed = false;
  ScopeGuard rollback([&] {
    if (!committed) release_vram();
  });

  const Safetensors& st = *st_owner;
  arch_ = raw_arch;
  format_ = target_format;
  vram_budget_bytes_ = vram_budget_bytes;
  const std::string& pfx = arch_.prefix;

  std::optional<lora::Stack> lora_stack;
  if (!lora_files.empty()) {
    const std::vector<lora::Linear> linears = build_lora_linears(arch_);
    lora_stack = lora::open(lora_files, linears, lora_policy(arch_));
    ++lora_generation_;
  }
  const lora::Stack* stack_ptr = lora_stack ? &(*lora_stack) : nullptr;

  std::vector<std::string> branch_keys;
  if (stack_ptr) {
    const std::vector<lora::Linear> linears = build_lora_linears(arch_);
    std::size_t total_branch_bytes = 0;
    for (const lora::Linear& lin : linears) {
      if (lora::has_entries(*stack_ptr, lora::Apply::branch, lin.key)) {
        total_branch_bytes = round_up(total_branch_bytes, k_align);
        total_branch_bytes += lora::factor_bytes(*stack_ptr, lora::Apply::branch, lin.key);
        branch_keys.push_back(lin.key);
      }
    }
    if (total_branch_bytes > 0) {
      branch_arena_.resize(round_up(total_branch_bytes, k_align));
      branch_tables_.reserve(branch_keys.size());
      std::size_t off = 0;
      for (const std::string& key : branch_keys) {
        off = round_up(off, k_align);
        const std::size_t bytes = lora::factor_bytes(*stack_ptr, lora::Apply::branch, key);
        branch_tables_.push_back(lora::read_factors(*stack_ptr, lora::Apply::branch, key, branch_arena_.at(off), stream));
        off += bytes;
      }
    }
  }
  auto find_branch = [&](std::string_view key) -> std::span<const lora::Factors> {
    for (std::size_t i = 0; i < branch_keys.size(); ++i) {
      if (branch_keys[i] == key) return branch_tables_[i];
    }
    return {};
  };

  struct FixedLinearSpec {
    std::string stem;
    std::string lora_key;
    int rows;
    int cols;
    linear::Format fmt;
    LinearSlot slot;
    nn::Linear* target;
  };
  std::vector<FixedLinearSpec> fixed_specs;
  auto add_fixed = [&](std::string stem, std::string lkey, int rows, int cols, nn::Linear* target) {
    const linear::Format fmt = slot_format_for(st, stem + ".weight", linear::Format::bf16, false);
    fixed_specs.push_back(FixedLinearSpec{std::move(stem), std::move(lkey), rows, cols, fmt, {}, target});
  };
  add_fixed(pfx + "input_proj", "input_proj", arch_.emb_dim, arch_.in_channels, &fixed_.input_proj);
  fixed_.has_ref_proj = arch_.has_ref_cond;
  if (arch_.has_ref_cond) {
    add_fixed(pfx + "ref_latent_proj", "ref_latent_proj", arch_.emb_dim, arch_.ref_in_channels, &fixed_.ref_latent_proj);
  }
  add_fixed(pfx + "llm_cond_proj", "llm_cond_proj", arch_.emb_dim, arch_.llm_features_dim, &fixed_.llm_cond_proj);
  add_fixed(pfx + "t_embedding.mlp_in", "t_embedding.mlp_in", arch_.emb_dim, arch_.emb_dim, &fixed_.t_mlp_in);
  add_fixed(pfx + "t_embedding.mlp_out", "t_embedding.mlp_out", arch_.emb_dim, arch_.emb_dim, &fixed_.t_mlp_out);
  add_fixed(pfx + "adaln_proj", "adaln_proj", arch_.adaln_dim, arch_.emb_dim, &fixed_.adaln_proj);
  add_fixed(pfx + "final_layer.adaln_modulation", "final_layer.adaln_modulation", arch_.emb_dim, arch_.adaln_dim,
            &fixed_.final_adaln);
  add_fixed(pfx + "final_layer.linear", "final_layer.linear", arch_.in_channels, arch_.emb_dim, &fixed_.final_linear);

  std::size_t fixed_cur = 0;
  const std::size_t off_img_ind = quant::advance_offset(fixed_cur, std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16), k_align);
  const std::size_t off_ref_ind = quant::advance_offset(fixed_cur, std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16), k_align);
  const std::size_t off_llm_norm = quant::advance_offset(fixed_cur, std::size_t(arch_.llm_features_dim) * sizeof(__nv_bfloat16), k_align);
  const std::size_t off_zero_shift = quant::advance_offset(fixed_cur, std::size_t(arch_.emb_dim) * sizeof(float), k_align);
  const std::size_t off_lat_shift = quant::advance_offset(fixed_cur, k_latent_shift.size() * sizeof(float), k_align);
  const std::size_t off_lat_scale = quant::advance_offset(fixed_cur, k_latent_scale.size() * sizeof(float), k_align);
  for (FixedLinearSpec& fl : fixed_specs) {
    layout_linear_slot(fixed_cur, fl.rows, fl.cols, fl.fmt, true, fl.slot);
  }
  fixed_arena_.resize(round_up(fixed_cur, k_align));
  std::byte* const fbase = reinterpret_cast<std::byte*>(fixed_arena_.at(0));

  fixed_.embed_image_indicator = reinterpret_cast<const __nv_bfloat16*>(fbase + off_img_ind);
  fixed_.ref_latent_indicator = reinterpret_cast<const __nv_bfloat16*>(fbase + off_ref_ind);
  fixed_.llm_cond_norm = reinterpret_cast<const __nv_bfloat16*>(fbase + off_llm_norm);
  fixed_.zero_shift = reinterpret_cast<const float*>(fbase + off_zero_shift);
  fixed_.latent_shift = reinterpret_cast<const float*>(fbase + off_lat_shift);
  fixed_.latent_scale = reinterpret_cast<const float*>(fbase + off_lat_scale);

  quant::StagedSmall fixed_small;
  std::vector<DevCopy> fixed_copies;
  std::vector<quant::F16Range> fixed_f16;
  FoldScratch fold_scratch;

  read_into(st, pfx + "embed_image_indicator.weight",
            reinterpret_cast<__nv_bfloat16*>(fixed_small.alloc_patch(fbase + off_img_ind, std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16))),
            std::size_t(2) * arch_.emb_dim);
  if (st.has(pfx + "reference_latent_indicator.weight")) {
    read_into(st, pfx + "reference_latent_indicator.weight",
              reinterpret_cast<__nv_bfloat16*>(
                  fixed_small.alloc_patch(fbase + off_ref_ind, std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16))),
              std::size_t(2) * arch_.emb_dim);
  } else {
    std::memset(fixed_small.alloc_patch(fbase + off_ref_ind, std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16)), 0,
                std::size_t(2) * arch_.emb_dim * sizeof(__nv_bfloat16));
  }
  read_into(st, pfx + "llm_cond_norm.weight",
            reinterpret_cast<__nv_bfloat16*>(fixed_small.alloc_patch(fbase + off_llm_norm, std::size_t(arch_.llm_features_dim) * sizeof(__nv_bfloat16))),
            std::size_t(arch_.llm_features_dim));
  std::memset(fixed_small.alloc_patch(fbase + off_zero_shift, std::size_t(arch_.emb_dim) * sizeof(float)), 0,
              std::size_t(arch_.emb_dim) * sizeof(float));
  std::memcpy(fixed_small.alloc_patch(fbase + off_lat_shift, k_latent_shift.size() * sizeof(float)),
              k_latent_shift.data(), k_latent_shift.size() * sizeof(float));
  std::memcpy(fixed_small.alloc_patch(fbase + off_lat_scale, k_latent_scale.size() * sizeof(float)),
              k_latent_scale.data(), k_latent_scale.size() * sizeof(float));

  std::vector<const FixedLinearSpec*> folded_fixed;
  for (FixedLinearSpec& fl : fixed_specs) {
    nn::Linear& dst = *fl.target;
    dst = {};
    dst.format = fl.slot.format;
    dst.w.codes = fbase + fl.slot.codes_off;
    dst.w.scale = (fl.slot.format == linear::Format::int8) ? reinterpret_cast<float*>(fbase + fl.slot.scale_off) : nullptr;
    dst.w.bias = reinterpret_cast<const __nv_bfloat16*>(fbase + fl.slot.bias_off);
    dst.w.rows = fl.rows;
    dst.w.cols = fl.cols;
    dst.chunk_rows = 4096;
    dst.branch = find_branch(fl.lora_key);

    read_bias_bf16(st, fl.stem + ".bias", fl.rows, stack_ptr, fl.lora_key,
                   reinterpret_cast<__nv_bfloat16*>(fixed_small.alloc_patch(fbase + fl.slot.bias_off, std::size_t(fl.rows) * sizeof(__nv_bfloat16))));
    if (stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, fl.lora_key)) {
      folded_fixed.push_back(&fl);
    } else {
      quant::queue_matrix_resident(st, fl.stem, fl.rows, fl.cols, fl.slot.format, fbase, fl.slot.codes_off,
                                   fl.slot.scale_off, fixed_small, fixed_copies, fixed_f16, "ideogram4 dit");
    }
  }
  fixed_small.append_copies(fixed_copies);
  {
    gpu::StreamSyncGuard sg(stream);
    PinnedUploader uploader("ideogram4_fixed_upload");
    uploader.upload_batch(fixed_copies, stream);
    if (!fixed_f16.empty()) quant::cast_f16_ranges(fixed_f16, fbase, stream);
  }
  if (!folded_fixed.empty()) {
    gpu::StreamSyncGuard sg(stream);
    for (const FixedLinearSpec* fl : folded_fixed) {
      const std::string stems[1] = {fl->stem};
      const int rows[1] = {fl->rows};
      write_folded_matrix_dev(st, stems, rows, fl->rows, fl->cols, fl->slot.format, stack_ptr, fl->lora_key,
                              fbase + fl->slot.codes_off,
                              (fl->slot.format == linear::Format::int8) ? reinterpret_cast<float*>(fbase + fl->slot.scale_off) : nullptr,
                              fold_scratch, stream);
    }
  }

  blocks_.resize(static_cast<std::size_t>(arch_.num_layers));
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.num_layers));
  std::size_t max_blk_bytes = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    layout_block(st, arch_, i, target_format, blk);
    const std::string base_lora = "layers." + std::to_string(i) + ".";
    blk.adaln_modulation.branch = find_branch(base_lora + "adaln_modulation");
    blk.qkv.branch = find_branch(base_lora + "attention.qkv");
    blk.o.branch = find_branch(base_lora + "attention.o");
    blk.w13.branch = find_branch(base_lora + "feed_forward.w13");
    blk.w2.branch = find_branch(base_lora + "feed_forward.w2");
    blk_bytes_list[static_cast<std::size_t>(i)] = blk.bytes;
    max_blk_bytes = std::max(max_blk_bytes, blk.bytes);
  }

  const vram::RingPlan rplan = plan_ring(vram_budget_bytes, peer_vram_bytes, 0);
  resident_blocks_ = std::clamp(rplan.resident_layers, 0, arch_.num_layers);
  ring_slots_ = (resident_blocks_ < arch_.num_layers) ? std::max(1, rplan.ring_slots) : 0;

  heap_.set_spill_dir(spill_dir);
  const std::size_t gran = heap_.ensure_granularity();
  std::size_t total_heap = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    total_heap += round_up(blocks_[static_cast<std::size_t>(i)].bytes, gran);
  }
  heap_.reserve(total_heap);
  if (resident_blocks_ < arch_.num_layers) heap_.reserve_host(total_heap);

  bool any_otf_no_fold = false;
  std::size_t max_raw_bytes = 0;
  std::vector<std::string> stems;
  std::vector<int> part_rows;
  std::string lkey;
  for (int i = 0; i < arch_.num_layers; ++i) {
    if (block_needs_gpu_build(st, arch_, i, blocks_[static_cast<std::size_t>(i)], stack_ptr)) {
      any_otf_no_fold = true;
      const std::string bp = layer_prefix(arch_, i);
      for (int m = 0; m < 5; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        for (const std::string& s : stems) {
          const std::string wk = s + ".weight";
          if (st.has(wk)) max_raw_bytes = std::max(max_raw_bytes, st.at(wk).bytes);
        }
      }
    }
  }

  quant::OnTheFlyInt8Stage otf_stage("ideogram4_otf_int8");
  if (any_otf_no_fold) {
    otf_stage.init(max_raw_bytes, resident_blocks_ < arch_.num_layers ? max_blk_bytes : 0);
  }

  std::size_t unmapped_total = 0;
  for (int i = resident_blocks_; i < arch_.num_layers; ++i) unmapped_total += blk_bytes_list[static_cast<std::size_t>(i)];
  const bool spill_tail = (unmapped_total > 0) && os::prefers_nvme_spill(unmapped_total);

  PinnedUploader resident_uploader("ideogram4_resident_upload");

  for (int i = 0; i < arch_.num_layers; ++i) {
    throw_if_cancelled(cancel_flag_);
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    const bool is_resident = (i < resident_blocks_);
    const std::string bp = layer_prefix(arch_, i);
    const bool gpu_build = block_needs_gpu_build(st, arch_, i, blk, stack_ptr);

    if (is_resident) {
      const std::size_t chunk = round_up(blk.bytes, gran);
      heap_.grow(heap_.used() + chunk, chunk);
    }
    void* ptr = is_resident ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
    blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::byte*>(ptr) - reinterpret_cast<std::byte*>(heap_.base()));
    heap_.align_granularity();

    if (gpu_build) {
      std::byte* const dst_dev = is_resident ? reinterpret_cast<std::byte*>(ptr) : otf_stage.blk_dev();
      quant::StagedSmall small;
      write_block_small_bf16(
          arch_, bp, blk, stack_ptr,
          [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
            read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, elems * sizeof(__nv_bfloat16))), elems);
          },
          [&](const std::string& bkey, const std::string& lk, std::size_t rel_off, int rows, const lora::Stack* s) {
            read_bias_bf16(st, bkey, rows, s, lk,
                           reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, std::size_t(rows) * sizeof(__nv_bfloat16))));
          });
      std::vector<DevCopy> sc;
      small.append_copies(sc);
      if (!sc.empty()) otf_stage.upload_batch(sc, stream);

      for (int m = 0; m < 5; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const bool has_fold = stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, lkey);
        if (has_fold) {
          write_folded_matrix_dev(st, stems, part_rows, slot.rows, slot.cols, slot.format, stack_ptr, lkey,
                                  dst_dev + slot.codes_off,
                                  (slot.format == linear::Format::int8) ? reinterpret_cast<float*>(dst_dev + slot.scale_off) : nullptr,
                                  fold_scratch, stream);
        } else if (slot.format == linear::Format::int8) {
          std::size_t r_off = 0;
          for (std::size_t p = 0; p < stems.size(); ++p) {
            const int pr = part_rows[p];
            if (is_i8_tensor(st, stems[p] + ".weight")) {
              quant::StagedSmall ms;
              std::vector<DevCopy> mc;
              quant::queue_matrix_resident(st, stems[p], pr, slot.cols, linear::Format::int8, dst_dev,
                                           slot.codes_off + r_off * std::size_t(slot.cols),
                                           slot.scale_off + r_off * sizeof(float), ms, mc, blk.f16_ranges, "ideogram4 dit");
              ms.append_copies(mc);
              otf_stage.upload_batch(mc, stream);
            } else {
              otf_stage.quantize_matrix(st, stems[p] + ".weight", pr, slot.cols,
                                        dst_dev + slot.codes_off + r_off * std::size_t(slot.cols),
                                        reinterpret_cast<float*>(dst_dev + slot.scale_off) + r_off, stream);
            }
            r_off += static_cast<std::size_t>(pr);
          }
        } else {
          quant::StagedSmall ms;
          std::vector<DevCopy> mc;
          std::size_t r_off = 0;
          for (std::size_t p = 0; p < stems.size(); ++p) {
            quant::queue_matrix_resident(st, stems[p], part_rows[p], slot.cols, linear::Format::bf16, dst_dev,
                                         slot.codes_off + r_off * std::size_t(slot.cols) * sizeof(__nv_bfloat16), 0, ms, mc,
                                         blk.f16_ranges, "ideogram4 dit");
            r_off += static_cast<std::size_t>(part_rows[p]);
          }
          ms.append_copies(mc);
          otf_stage.upload_batch(mc, stream);
          if (!blk.f16_ranges.empty()) {
            quant::cast_f16_ranges(blk.f16_ranges, dst_dev, stream);
            blk.f16_ranges.clear();
          }
        }
      }
      if (!is_resident) {
        if (spill_tail) {
          heap_.spill_device_range(blk.heap_offset, blk.bytes, dst_dev, stream);
        } else {
          std::byte* host_dst = heap_.host_mut_at(blk.heap_offset, blk.bytes);
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(host_dst, dst_dev, blk.bytes, cudaMemcpyDeviceToHost, stream));
        }
      }
    } else if (is_resident) {
      std::byte* const dst_dev = reinterpret_cast<std::byte*>(ptr);
      quant::StagedSmall small;
      std::vector<DevCopy> copies;
      write_block_small_bf16(
          arch_, bp, blk, stack_ptr,
          [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
            read_into(st, key, reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, elems * sizeof(__nv_bfloat16))), elems);
          },
          [&](const std::string& bkey, const std::string& lk, std::size_t rel_off, int rows, const lora::Stack* s) {
            read_bias_bf16(st, bkey, rows, s, lk,
                           reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + rel_off, std::size_t(rows) * sizeof(__nv_bfloat16))));
          });
      for (int m = 0; m < 5; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::queue_matrix_resident(st, stems[p], part_rows[p], slot.cols, slot.format, dst_dev,
                                       slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                       slot.scale_off + r_off * sizeof(float), small, copies, blk.f16_ranges, "ideogram4 dit");
          r_off += static_cast<std::size_t>(part_rows[p]);
        }
      }
      small.append_copies(copies);
      resident_uploader.upload_batch(copies, stream);
      if (!blk.f16_ranges.empty()) {
        quant::cast_f16_ranges(blk.f16_ranges, dst_dev, stream);
        blk.f16_ranges.clear();
      }
    } else {
      write_block_small_bf16(
          arch_, bp, blk, stack_ptr,
          [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
            const std::size_t bytes = elems * sizeof(__nv_bfloat16);
            read_into(st, key, reinterpret_cast<__nv_bfloat16*>(heap_.host_mut_at(blk.heap_offset + rel_off, bytes)), elems);
          },
          [&](const std::string& bkey, const std::string& lk, std::size_t rel_off, int rows, const lora::Stack* s) {
            const std::size_t bytes = std::size_t(rows) * sizeof(__nv_bfloat16);
            read_bias_bf16(st, bkey, rows, s, lk,
                           reinterpret_cast<__nv_bfloat16*>(heap_.host_mut_at(blk.heap_offset + rel_off, bytes)));
          });
      for (int m = 0; m < 5; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::populate_matrix_unmapped(st_owner, stems[p], part_rows[p], slot.cols, slot.format, heap_, blk.heap_offset,
                                          slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                          slot.scale_off + r_off * sizeof(float), blk.f16_ranges, "ideogram4 dit");
          r_off += static_cast<std::size_t>(part_rows[p]);
        }
      }
    }
  }

  {
    gpu::StreamSyncGuard sg(stream);
    if (any_otf_no_fold) otf_stage.finish(stream);
  }

  (void)quant::finalize_block_ring(heap_, ring_arena_, std::span<const BlockLayout>(blocks_), resident_blocks_,
                                   ring_slots_, ring_pieces_);

  loaded_ = true;
  refresh_weights_hash();
  committed = true;
}

void Ideogram4Dit::set_resident(int new_resident, cudaStream_t stream, int ring_slots) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  ring_arena_.release();
  ring_pieces_ = {};
  parked_ = true;
  const int target = std::clamp(new_resident, 0, arch_.num_layers);
  const std::size_t keep_bytes =
      (target >= arch_.num_layers) ? heap_.used() : blocks_[static_cast<std::size_t>(target)].heap_offset;
  heap_.set_resident(keep_bytes, stream, target < arch_.num_layers ? HostPin::tail : HostPin::unpinned);
  for (int i = 0; i < target; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      quant::cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset, stream);
      blk.f16_ranges.clear();
    }
  }
  resident_blocks_ = target;
  if (resident_blocks_ < arch_.num_layers) {
    ring_slots_ = std::max(1, ring_slots);
    heap_.pin_host_tail(blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset);
    quant::build_block_ring_pieces(heap_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  } else {
    ring_slots_ = 0;
  }
  parked_ = false;
  refresh_weights_hash();
}

void Ideogram4Dit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream, std::size_t peer_vram_bytes,
                            int l_total) {
  vram_budget_bytes_ = vram_budget_bytes;
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  const vram::RingPlan rplan = plan_ring(vram_budget_bytes, peer_vram_bytes, l_total);
  const int target_resident = std::clamp(rplan.resident_layers, 0, arch_.num_layers);
  const int target_slots = (target_resident < arch_.num_layers) ? std::max(1, rplan.ring_slots) : 0;
  if (!parked_ && target_resident == resident_blocks_ && target_slots == ring_slots_) return;
  set_resident(target_resident, stream, target_slots);
}

}
