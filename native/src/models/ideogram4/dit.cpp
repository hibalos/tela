#include "models/ideogram4/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/ideogram4/kernels/attn_d256.h"
#include "models/ideogram4/kernels/ops.h"
#include "models/ideogram4/options.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tela::models::ideogram4 {
namespace {

constexpr int k_llm_chunk_tokens = 256;
constexpr int k_int8_chunk_rows = 32768;
constexpr int k_bf16_chunk_rows = 8192;

int linear_chunk_rows(linear::Format fmt) noexcept {
  return (fmt == linear::Format::int8) ? k_int8_chunk_rows : k_bf16_chunk_rows;
}

nn::Linear bind_slot(const std::byte* base, const LinearSlot& slot, int chunk_rows) noexcept {
  nn::Linear l{};
  l.format = slot.format;
  l.w.codes = const_cast<std::byte*>(base + slot.codes_off);
  l.w.scale = (slot.format == linear::Format::int8)
                  ? const_cast<float*>(reinterpret_cast<const float*>(base + slot.scale_off))
                  : nullptr;
  l.w.bias = slot.has_bias ? reinterpret_cast<const __nv_bfloat16*>(base + slot.bias_off) : nullptr;
  l.w.rows = slot.rows;
  l.w.cols = slot.cols;
  l.branch = slot.branch;
  l.chunk_rows = chunk_rows;
  return l;
}

void build_mrope_tables(const ArchConfig& arch, int l_text, int l_ref,
                        std::span<const std::pair<int, int>> ref_grids, int grid_h, int grid_w,
                        std::vector<float>& cos_out, std::vector<float>& sin_out) {
  const int head_dim = arch.head_dim;
  const int half = head_dim / 2;
  const int l_img = grid_h * grid_w;
  const int l_total = l_text + l_ref + l_img;

  std::vector<float> inv_freq(static_cast<std::size_t>(half));
  for (int k = 0; k < half; ++k) {
    const double exponent = double(2 * k) / double(head_dim);
    inv_freq[static_cast<std::size_t>(k)] = static_cast<float>(1.0 / std::pow(k_rope_theta, exponent));
  }

  std::vector<std::array<int, 3>> pos(static_cast<std::size_t>(l_total));
  int cursor = 0;
  for (int i = 0; i < l_text; ++i) {
    pos[static_cast<std::size_t>(cursor++)] = {i, i, i};
  }

  if (l_ref > 0) {
    std::vector<std::array<int, 3>> ref_raw;
    ref_raw.reserve(static_cast<std::size_t>(l_ref));
    int next_start = 0;
    int min_pos = std::numeric_limits<int>::max();
    for (const auto& [gh, gw] : ref_grids) {
      const int offset = next_start + 1;
      for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
          const int pt = offset;
          const int ph = offset + r;
          const int pw = offset + c;
          min_pos = std::min(min_pos, std::min(pt, std::min(ph, pw)));
          ref_raw.push_back({pt, ph, pw});
        }
      }
      next_start = offset + std::max(gh, gw);
    }
    TELA_CHECK(static_cast<int>(ref_raw.size()) == l_ref, "ideogram4: ref_grids token count mismatch");
    const int shift = l_text - min_pos;
    for (const auto& p : ref_raw) {
      pos[static_cast<std::size_t>(cursor++)] = {p[0] + shift, p[1] + shift, p[2] + shift};
    }
  }

  for (int r = 0; r < grid_h; ++r) {
    for (int c = 0; c < grid_w; ++c) {
      pos[static_cast<std::size_t>(cursor++)] = {k_image_position_offset, k_image_position_offset + r,
                                                  k_image_position_offset + c};
    }
  }

  const int h_end = std::min(half, k_mrope_section[1] * 3);
  const int w_end = std::min(half, k_mrope_section[2] * 3);

  cos_out.resize(static_cast<std::size_t>(l_total) * static_cast<std::size_t>(half));
  sin_out.resize(static_cast<std::size_t>(l_total) * static_cast<std::size_t>(half));

  for (int tok = 0; tok < l_total; ++tok) {
    const auto [pt, ph, pw] = pos[static_cast<std::size_t>(tok)];
    const float ft = static_cast<float>(pt);
    const float fh = static_cast<float>(ph);
    const float fw = static_cast<float>(pw);
    float* c_row = cos_out.data() + static_cast<std::size_t>(tok) * static_cast<std::size_t>(half);
    float* s_row = sin_out.data() + static_cast<std::size_t>(tok) * static_cast<std::size_t>(half);
    for (int k = 0; k < half; ++k) {
      float p_axis = ft;
      if (k < h_end && (k % 3) == 1) p_axis = fh;
      else if (k < w_end && (k % 3) == 2) p_axis = fw;
      const float ang = p_axis * inv_freq[static_cast<std::size_t>(k)];
      c_row[k] = std::cos(ang);
      s_row[k] = std::sin(ang);
    }
  }
}

}

Ideogram4Dit::~Ideogram4Dit() noexcept { release_vram(); }

void Ideogram4Dit::release_scratch() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  clear_graph_cache();
  scratch_.release();
  cond_arena_.release();
  step_arena_.release();
  cond_h_dev_ = nullptr;
  rope_cos_dev_ = nullptr;
  rope_sin_dev_ = nullptr;
  cond_l_text_ = cond_l_ref_ = cond_l_img_ = 0;
  adaln_all_dev_ = final_silu_all_dev_ = adaln_slot_dev_ = final_silu_slot_dev_ = nullptr;
  sigma_slot_dev_ = nullptr;
  step_sigmas_.clear();
  prepared_steps_ = 0;
}

bool Ideogram4Dit::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  release_scratch();
  ring_arena_.release();
  bool parked = false;
  if (loaded_ && !parked_) {
    parked = (heap_.mapped() > 0);
    if (heap_.used() > 0) heap_.park(stream, HostPin::unpinned);
    parked_ = true;
  }
  return parked;
}

void Ideogram4Dit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  release_scratch();
  ring_arena_.release();
  fixed_arena_.release();
  branch_arena_.release();
  branch_tables_.clear();
  heap_.reset_nothrow();
  blocks_.clear();
  ring_pieces_ = {};
  fixed_ = {};
  resident_blocks_ = 0;
  ring_slots_ = 0;
  vram_budget_bytes_ = 0;
  loaded_ = false;
  parked_ = false;
}

void Ideogram4Dit::ensure_restored(cudaStream_t stream) {
  TELA_CHECK(loaded_, "ideogram4 dit: weights are not loaded");
  if (!parked_) return;
  rebudget(vram_budget_bytes_, stream, 0, 0);
}

void Ideogram4Dit::ensure_scratch(std::size_t bytes) {
  if (bytes <= scratch_.capacity()) return;
  scratch_.resize(bytes);
  clear_graph_cache();
}

void Ideogram4Dit::prepare_conditioning(const CondSpec& spec, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  TELA_CHECK(spec.l_text > 0 && spec.llm_features_host != nullptr, "ideogram4: invalid text conditioning");
  TELA_CHECK(spec.l_ref >= 0 && spec.grid_h > 0 && spec.grid_w > 0, "ideogram4: invalid conditioning shape");
  if (spec.l_ref > 0) {
    TELA_CHECK(fixed_.has_ref_proj && spec.ref_tokens_dev != nullptr,
               "ideogram4: reference conditioning requested without ref_latent_proj");
  }

  const int l_cond = spec.l_text + spec.l_ref;
  const int l_img = spec.grid_h * spec.grid_w;
  const int l_total = l_cond + l_img;
  const int half = arch_.head_dim / 2;

  Bump m{};
  (void)m.alloc<__nv_bfloat16>(std::size_t(l_cond) * std::size_t(arch_.emb_dim));
  (void)m.alloc<float>(std::size_t(l_total) * std::size_t(half));
  (void)m.alloc<float>(std::size_t(l_total) * std::size_t(half));
  const std::uintptr_t old_cond_base = reinterpret_cast<std::uintptr_t>(cond_arena_.at(0));
  cond_arena_.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(cond_arena_.at(0)) != old_cond_base) clear_graph_cache();

  Bump b = Bump::over(cond_arena_.at(0), cond_arena_.capacity());
  cond_h_dev_ = b.alloc<__nv_bfloat16>(std::size_t(l_cond) * std::size_t(arch_.emb_dim));
  rope_cos_dev_ = b.alloc<float>(std::size_t(l_total) * std::size_t(half));
  rope_sin_dev_ = b.alloc<float>(std::size_t(l_total) * std::size_t(half));
  cond_l_text_ = spec.l_text;
  cond_l_ref_ = spec.l_ref;
  cond_l_img_ = l_img;

  const int chunk_max = std::min(spec.l_text, k_llm_chunk_tokens);
  auto run_llm_chunk = [&](nn::Ctx& c, int n, const __nv_bfloat16* host_src, __nv_bfloat16* dst_dev) {
    auto sc = c.scope();
    auto raw = c.alloc<__nv_bfloat16>(n, arch_.llm_features_dim);
    auto normed = c.alloc<__nv_bfloat16>(n, arch_.llm_features_dim);
    if (!c.is_measuring()) {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(raw.data, host_src,
                                 std::size_t(n) * std::size_t(arch_.llm_features_dim) * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
      norm::rms_norm(raw.data, fixed_.llm_cond_norm, n, arch_.llm_features_dim, k_cond_final_eps, normed.data, stream);
    }
    nn::Tensor<__nv_bfloat16> out{dst_dev, n, arch_.emb_dim};
    fixed_.llm_cond_proj.forward(c, normed, out);
    if (!c.is_measuring()) {
      kernels::add_indicator_pair(dst_dev, fixed_.embed_image_indicator, fixed_.ref_latent_indicator, n, arch_.emb_dim,
                                  stream);
    }
  };

  auto run_ref = [&](nn::Ctx& c) {
    if (spec.l_ref <= 0) return;
    auto sc = c.scope();
    nn::Tensor<const __nv_bfloat16> in{spec.ref_tokens_dev, spec.l_ref, arch_.ref_in_channels};
    nn::Tensor<__nv_bfloat16> out{cond_h_dev_ + std::size_t(spec.l_text) * std::size_t(arch_.emb_dim), spec.l_ref,
                                  arch_.emb_dim};
    fixed_.ref_latent_proj.forward(c, in, out);
    if (!c.is_measuring()) {
      kernels::add_indicator_pair(out.data, fixed_.embed_image_indicator,
                                  fixed_.ref_latent_indicator + arch_.emb_dim, spec.l_ref, arch_.emb_dim, stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_llm_chunk(meas, chunk_max, nullptr, nullptr);
  run_ref(meas);
  const bool all_resident = (resident_blocks_ == arch_.num_layers);
  nn::Ctx body_meas = nn::Ctx::measure();
  run_body_impl(body_meas, nullptr, nullptr, all_resident, nullptr, nullptr);
  ensure_scratch(std::max(meas.total_bytes(), body_meas.total_bytes()));

  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  for (int row = 0; row < spec.l_text; row += k_llm_chunk_tokens) {
    const int n = std::min(k_llm_chunk_tokens, spec.l_text - row);
    run_llm_chunk(ctx, n, spec.llm_features_host + std::size_t(row) * std::size_t(arch_.llm_features_dim),
                  cond_h_dev_ + std::size_t(row) * std::size_t(arch_.emb_dim));
  }
  run_ref(ctx);

  std::vector<float> cos_host;
  std::vector<float> sin_host;
  build_mrope_tables(arch_, spec.l_text, spec.l_ref, spec.ref_grids, spec.grid_h, spec.grid_w, cos_host, sin_host);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(rope_cos_dev_, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(rope_sin_dev_, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
  }
}

void Ideogram4Dit::prepare_timesteps(std::span<const float> t_values, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  TELA_CHECK(!t_values.empty(), "ideogram4: t_values must not be empty");
  const int steps = static_cast<int>(t_values.size());

  Bump m{};
  (void)m.alloc<__nv_bfloat16>(std::size_t(steps) * std::size_t(arch_.adaln_dim));
  (void)m.alloc<__nv_bfloat16>(std::size_t(steps) * std::size_t(arch_.adaln_dim));
  (void)m.alloc<__nv_bfloat16>(std::size_t(arch_.adaln_dim));
  (void)m.alloc<__nv_bfloat16>(std::size_t(arch_.adaln_dim));
  (void)m.alloc<float>(1);
  const std::uintptr_t old_step_base = reinterpret_cast<std::uintptr_t>(step_arena_.at(0));
  step_arena_.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(step_arena_.at(0)) != old_step_base) clear_graph_cache();

  Bump b = Bump::over(step_arena_.at(0), step_arena_.capacity());
  adaln_all_dev_ = b.alloc<__nv_bfloat16>(std::size_t(steps) * std::size_t(arch_.adaln_dim));
  final_silu_all_dev_ = b.alloc<__nv_bfloat16>(std::size_t(steps) * std::size_t(arch_.adaln_dim));
  adaln_slot_dev_ = b.alloc<__nv_bfloat16>(std::size_t(arch_.adaln_dim));
  final_silu_slot_dev_ = b.alloc<__nv_bfloat16>(std::size_t(arch_.adaln_dim));
  sigma_slot_dev_ = b.alloc<float>(1);
  step_sigmas_.resize(static_cast<std::size_t>(steps));
  for (int i = 0; i < steps; ++i) {
    const float sigma = 1.f - t_values[static_cast<std::size_t>(i)];
    step_sigmas_[static_cast<std::size_t>(i)] = (sigma == 0.f) ? 0.f : sigma;
  }
  prepared_steps_ = steps;

  const std::vector<__nv_bfloat16> sin_host = build_sinusoidal_embeddings(t_values, arch_.emb_dim);

  auto run_ts = [&](nn::Ctx& c) {
    auto sc = c.scope();
    auto t_sin = c.alloc<__nv_bfloat16>(steps, arch_.emb_dim);
    auto t_h1 = c.alloc<__nv_bfloat16>(steps, arch_.emb_dim);
    auto t_cond = c.alloc<__nv_bfloat16>(steps, arch_.emb_dim);
    if (!c.is_measuring()) {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(t_sin.data, sin_host.data(), sin_host.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
    }
    fixed_.t_mlp_in.forward(c, t_sin, t_h1);
    if (!c.is_measuring()) norm::silu(t_h1.data, std::size_t(steps) * std::size_t(arch_.emb_dim), stream);
    fixed_.t_mlp_out.forward(c, t_h1, t_cond);
    nn::Tensor<__nv_bfloat16> adaln_out{adaln_all_dev_, steps, arch_.adaln_dim};
    fixed_.adaln_proj.forward(c, t_cond, adaln_out);
    if (!c.is_measuring()) {
      const std::size_t elems = std::size_t(steps) * std::size_t(arch_.adaln_dim);
      norm::silu(adaln_all_dev_, elems, stream);
      CUDA_CHECK(cudaMemcpyAsync(final_silu_all_dev_, adaln_all_dev_, elems * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      norm::silu(final_silu_all_dev_, elems, stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_ts(meas);
  ensure_scratch(meas.total_bytes());

  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_ts(ctx);
}

void Ideogram4Dit::run_body_impl(nn::Ctx& c, const float* z_f32_dev, __nv_bfloat16* v_bf16_dev, bool all_resident,
                                 void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  const int l_cond = cond_l_text_ + cond_l_ref_;
  const int l_total = l_cond + cond_l_img_;
  const int d = arch_.emb_dim;
  const int chunk_rows = linear_chunk_rows(format_);
  const bool int8_fast_hw =
      (format_ == linear::Format::int8) && (d % 256 == 0) && (d <= 8192) && (arch_.head_dim == 256) &&
      (arch_.intermediate_size % 256 == 0) && (l_total <= chunk_rows) &&
      linear::swiglu_quant_supported(linear::Format::int8, linear::Path::base);
  const bool bf16_fuse_ok = (d % 8 == 0) && (d <= 8192);
  const bool use_fp8_attn = kernels::fp8_attn_supported() && (l_total >= 256);

  auto h = c.alloc<__nv_bfloat16>(l_total, d);
  if (!c.is_measuring() && l_cond > 0) {
    CUDA_CHECK(cudaMemcpyAsync(h.data, cond_h_dev_, std::size_t(l_cond) * std::size_t(d) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, c.stream));
  }

  {
    auto in_sc = c.scope();
    auto z_bf16 = c.alloc<__nv_bfloat16>(cond_l_img_, arch_.in_channels);
    if (!c.is_measuring()) {
      norm::f32_to_bf16(z_f32_dev, z_bf16.data, std::size_t(cond_l_img_) * std::size_t(arch_.in_channels), c.stream);
    }
    nn::Tensor<__nv_bfloat16> h_img{h.data + std::size_t(l_cond) * std::size_t(d), cond_l_img_, d};
    fixed_.input_proj.forward(c, z_bf16, h_img);
    if (!c.is_measuring()) {
      kernels::add_indicator_pair(h_img.data, fixed_.embed_image_indicator + d, fixed_.ref_latent_indicator,
                                  cond_l_img_, d, c.stream);
    }
  }

  nn::Tensor<const __nv_bfloat16> adaln_slot{adaln_slot_dev_, 1, arch_.adaln_dim};

  auto block_can_fuse_int8 = [&](int idx) noexcept {
    if (!int8_fast_hw) return false;
    const BlockLayout& b = blocks_[static_cast<std::size_t>(idx)];
    return b.qkv.format == linear::Format::int8 && b.o.format == linear::Format::int8 &&
           b.w13.format == linear::Format::int8 && b.w2.format == linear::Format::int8 && b.qkv.branch.empty() &&
           b.w13.branch.empty() && b.w2.branch.empty();
  };

  auto compute_adaln = [&](nn::Ctx& ctx, const std::byte* base, const BlockLayout& blk, nn::Tensor<float> mod_f32) {
    auto sc = ctx.scope();
    auto mod_bf16 = ctx.alloc<__nv_bfloat16>(1, 4 * d);
    const nn::Linear adaln_lin = bind_slot(base, blk.adaln_modulation, chunk_rows);
    adaln_lin.forward(ctx, adaln_slot, mod_bf16);
    if (!ctx.is_measuring()) kernels::prepare_adaln_mod(mod_bf16.data, mod_f32.data, d, ctx.stream);
  };

  auto mod_a = c.alloc<float>(1, 4 * d);
  auto mod_b = c.alloc<float>(1, 4 * d);
  bool need_pre_qkv_ws = false;
  for (int i = 0; int8_fast_hw && i < arch_.num_layers; ++i) {
    if (block_can_fuse_int8(i)) { need_pre_qkv_ws = true; break; }
  }
  auto pre_qkv_ws = need_pre_qkv_ws ? c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, l_total, d))
                                    : nn::Workspace{};
  bool has_pre_qkv = false;
  nn::Tensor<float> cur_mod = mod_a;
  nn::Tensor<float> nxt_mod = mod_b;

  auto run_one_block = [&](int blk_idx, const std::byte* blk_base, const std::byte* next_blk_base) {
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
    const bool fused_i8 = block_can_fuse_int8(blk_idx);
    if (c.is_measuring()) {
      if (fused_i8) {
        perf::state().record_fusion("quant_norm", true);
        perf::state().record_fusion("attn_gate", true);
        perf::state().record_fusion("swiglu_quant", true);
        perf::state().record_fusion("mlp_gate", true);
      } else {
        const perf::OffReason i8_off =
            (format_ != linear::Format::int8)                                                ? nn::k_off_bf16
            : !int8_fast_hw                                                                  ? nn::k_off_shape_unsupported
            : (!blk.qkv.branch.empty() || !blk.w13.branch.empty() || !blk.w2.branch.empty()) ? nn::k_off_branch_lora
                                                                                             : nn::k_off_mixed_format;
        perf::state().record_fusion("quant_norm", false, i8_off);
        perf::state().record_fusion("attn_gate", bf16_fuse_ok, nn::k_off_shape_unsupported);
        perf::state().record_fusion("swiglu_quant", false, i8_off);
        perf::state().record_fusion("mlp_gate", false, i8_off);
      }
    }
    const bool chain_next =
        fused_i8 && (next_blk_base != nullptr) && (blk_idx + 1 < arch_.num_layers) && block_can_fuse_int8(blk_idx + 1);

    if (!has_pre_qkv) {
      compute_adaln(c, blk_base, blk, cur_mod);
    }

    const float* const scale_msa_p1 = cur_mod.data;
    const float* const tgate_msa = cur_mod.data + d;
    const float* const scale_mlp_p1 = cur_mod.data + 2 * d;
    const float* const tgate_mlp = cur_mod.data + 3 * d;

    const auto* attn_norm1 = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.attention_norm1);
    const auto* attn_norm2 = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.attention_norm2);
    const auto* ffn_norm1 = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.ffn_norm1);
    const auto* ffn_norm2 = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.ffn_norm2);
    const auto* norm_q = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_q);
    const auto* norm_k = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_k);

    const nn::Linear qkv_lin = bind_slot(blk_base, blk.qkv, chunk_rows);
    const nn::Linear o_lin = bind_slot(blk_base, blk.o, chunk_rows);

    if (fused_i8) {
      auto blk_sc = c.scope();
      auto mlp_in_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, l_total, d));
      {
        auto attn_sc = c.scope();
        const linear::int8::CodedBuf qkv_in = linear::int8::coded_at(pre_qkv_ws.data, l_total, d);
        if (!has_pre_qkv && !c.is_measuring()) {
          kernels::rms_ada_quantize_int8(h.data, attn_norm1, scale_msa_p1, qkv_in.codes, qkv_in.scale, l_total, d,
                                         k_block_rms_eps, c.stream);
        }
        auto attn_out = c.alloc<__nv_bfloat16>(l_total, d);
        {
          auto qkv_sc = c.scope();
          auto qkv_f16 = c.alloc<__half>(l_total, 3 * d);
          auto attn_ws = use_fp8_attn ? c.alloc_ws(kernels::fp8_attn_workspace_bytes(l_total, arch_.num_heads))
                                      : nn::Workspace{};
          if (!c.is_measuring()) {
            const linear::int8::QkvRopeD256 rope{
                norm_q, norm_k, rope_cos_dev_, rope_sin_dev_, arch_.num_heads, k_block_rms_eps,
                kernels::k_attn_d256_scale_log2,
            };
            linear::int8::multiply_qkv_rope_d256_f16(qkv_in.view(), qkv_lin.w, rope, qkv_f16.data, c.stream);
            if (use_fp8_attn) {
              kernels::attn_d256_fp8(qkv_f16.data, attn_out.data, attn_ws.data, attn_ws.bytes, l_total, arch_.num_heads,
                                     c.stream);
            } else {
              kernels::attn_d256(qkv_f16.data, attn_out.data, l_total, arch_.num_heads, c.stream);
            }
          }
        }
        auto proj_out = c.alloc<__nv_bfloat16>(l_total, d);
        o_lin.forward(c, attn_out, proj_out);
        if (!c.is_measuring()) {
          const linear::int8::CodedBuf mlp_in = linear::int8::coded_at(mlp_in_ws.data, l_total, d);
          kernels::rms_norm_gate_add_and_rms_ada_quantize_int8(
              h.data, proj_out.data, attn_norm2, tgate_msa, ffn_norm1, scale_mlp_p1, mlp_in.codes, mlp_in.scale,
              l_total, d, k_block_rms_eps, c.stream);
        }
      }

      {
        auto mlp_sc = c.scope();
        const nn::Linear w13_lin = bind_slot(blk_base, blk.w13, chunk_rows);
        const nn::Linear w2_lin = bind_slot(blk_base, blk.w2, chunk_rows);
        auto mlp_out = c.alloc<__nv_bfloat16>(l_total, d);
        {
          auto fc_sc = c.scope();
          auto fc2_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, l_total, arch_.intermediate_size));
          auto sq_ws = c.alloc_ws(linear::int8::swiglu_quant_scratch_bytes(l_total, arch_.intermediate_size));
          if (!c.is_measuring()) {
            const linear::Coded mlp_in = linear::int8::coded_at(mlp_in_ws.data, l_total, d).view();
            const linear::Coded fc2_in =
                linear::int8::multiply_swiglu_quantize(mlp_in, w13_lin.w, fc2_ws.data, sq_ws.data, c.stream);
            linear::int8::multiply(fc2_in, w2_lin.w, mlp_out.data, c.stream);
          }
        }
        if (chain_next) {
          const BlockLayout& nblk = blocks_[static_cast<std::size_t>(blk_idx + 1)];
          compute_adaln(c, next_blk_base, nblk, nxt_mod);
          if (!c.is_measuring()) {
            const auto* next_attn_norm1 = reinterpret_cast<const __nv_bfloat16*>(next_blk_base + nblk.attention_norm1);
            const linear::int8::CodedBuf next_qkv_in = linear::int8::coded_at(pre_qkv_ws.data, l_total, d);
            kernels::rms_norm_gate_add_and_rms_ada_quantize_int8(
                h.data, mlp_out.data, ffn_norm2, tgate_mlp, next_attn_norm1, nxt_mod.data, next_qkv_in.codes,
                next_qkv_in.scale, l_total, d, k_block_rms_eps, c.stream);
          }
          std::swap(cur_mod, nxt_mod);
          has_pre_qkv = true;
        } else {
          if (!c.is_measuring()) {
            kernels::rms_norm_gate_add(h.data, mlp_out.data, ffn_norm2, tgate_mlp, l_total, d, k_block_rms_eps,
                                       c.stream);
          }
          has_pre_qkv = false;
        }
      }
      return;
    }

    has_pre_qkv = false;
    auto blk_sc = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(l_total, d);
    {
      auto attn_sc = c.scope();
      if (!c.is_measuring()) {
        norm::rms_ada_broadcast(h.data, attn_norm1, k_block_rms_eps, fixed_.zero_shift, scale_msa_p1, l_total, d,
                                x_norm.data, c.stream);
      }
      auto attn_out = c.alloc<__nv_bfloat16>(l_total, d);
      {
        auto qkv_sc = c.scope();
        auto qkv_buf = c.alloc<__nv_bfloat16>(l_total, 3 * d);
        auto attn_ws = use_fp8_attn ? c.alloc_ws(kernels::fp8_attn_workspace_bytes(l_total, arch_.num_heads))
                                    : nn::Workspace{};
        qkv_lin.forward(c, x_norm, qkv_buf);
        if (!c.is_measuring()) {
          auto* qkv_f16 = reinterpret_cast<__half*>(qkv_buf.data);
          kernels::qk_norm_rope_d256_to_f16(qkv_buf.data, qkv_f16, norm_q, norm_k, rope_cos_dev_, rope_sin_dev_,
                                            l_total, arch_.num_heads, k_block_rms_eps, c.stream);
          if (use_fp8_attn) {
            kernels::attn_d256_fp8(qkv_f16, attn_out.data, attn_ws.data, attn_ws.bytes, l_total, arch_.num_heads,
                                   c.stream);
          } else {
            kernels::attn_d256(qkv_f16, attn_out.data, l_total, arch_.num_heads, c.stream);
          }
        }
      }
      auto proj_out = c.alloc<__nv_bfloat16>(l_total, d);
      o_lin.forward(c, attn_out, proj_out);
      if (!c.is_measuring()) {
        if (bf16_fuse_ok) {
          kernels::rms_norm_gate_add_and_rms_ada_bf16(h.data, proj_out.data, attn_norm2, tgate_msa, ffn_norm1,
                                                      scale_mlp_p1, x_norm.data, l_total, d, k_block_rms_eps, c.stream);
        } else {
          kernels::rms_norm_gate_add(h.data, proj_out.data, attn_norm2, tgate_msa, l_total, d, k_block_rms_eps,
                                     c.stream);
          norm::rms_ada_broadcast(h.data, ffn_norm1, k_block_rms_eps, fixed_.zero_shift, scale_mlp_p1, l_total, d,
                                  x_norm.data, c.stream);
        }
      }
    }

    {
      auto mlp_sc = c.scope();
      nn::Mlp mlp{};
      mlp.fc1 = bind_slot(blk_base, blk.w13, chunk_rows);
      mlp.fc2 = bind_slot(blk_base, blk.w2, chunk_rows);
      mlp.act = nn::Activation::swiglu;
      mlp.chunk_rows = chunk_rows;
      mlp.swiglu_quant = true;
      auto mlp_out = c.alloc<__nv_bfloat16>(l_total, d);
      mlp.forward(c, x_norm, mlp_out);
      if (!c.is_measuring()) {
        kernels::rms_norm_gate_add(h.data, mlp_out.data, ffn_norm2, tgate_mlp, l_total, d, k_block_rms_eps, c.stream);
      }
    }
  };

  if (c.is_measuring()) {
    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    for (int i = 0; i < arch_.num_layers; ++i) {
      const std::byte* nb =
          (i + 1 < resident_blocks_) ? (hbase + blocks_[static_cast<std::size_t>(i + 1)].heap_offset) : nullptr;
      run_one_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, nb);
    }
  } else if (all_resident) {
    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    for (int i = 0; i < arch_.num_layers; ++i) {
      if (on_block) {
        throw_if_cancelled(cancel_flag_);
        on_block(on_block_ctx, i, arch_.num_layers);
      }
      const std::byte* nb = (i + 1 < arch_.num_layers) ? (hbase + blocks_[static_cast<std::size_t>(i + 1)].heap_offset)
                                                       : nullptr;
      run_one_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, nb);
    }
  } else {
    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    for (int i = 0; i < resident_blocks_; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      const std::byte* nb =
          (i + 1 < resident_blocks_) ? (hbase + blocks_[static_cast<std::size_t>(i + 1)].heap_offset) : nullptr;
      run_one_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, nb);
    }
    Ring ring(ring_pieces_, ring_slots_, reinterpret_cast<std::byte*>(ring_arena_.at(0)), c.stream,
              heap_.stream_uploader());
    ring.prefetch();
    for (int i = resident_blocks_; i < arch_.num_layers; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      const int piece = i - resident_blocks_;
      auto guard = ring.lease(piece);
      auto* blk_dev = const_cast<std::byte*>(guard.ptr);
      const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (!blk.f16_ranges.empty()) quant::cast_f16_ranges(blk.f16_ranges, blk_dev, c.stream);
      run_one_block(i, blk_dev, nullptr);
    }
  }

  {
    auto fin_sc = c.scope();
    nn::Tensor<const __nv_bfloat16> final_silu{final_silu_slot_dev_, 1, arch_.adaln_dim};
    auto final_scale_bf16 = c.alloc<__nv_bfloat16>(1, d);
    auto final_scale_f32 = c.alloc<float>(1, d);
    auto x_final = c.alloc<__nv_bfloat16>(cond_l_img_, d);
    fixed_.final_adaln.forward(c, final_silu, final_scale_bf16);
    if (!c.is_measuring()) {
      norm::bf16_to_f32(final_scale_bf16.data, final_scale_f32.data, static_cast<std::size_t>(d), c.stream);
      const __nv_bfloat16* h_img_ptr = h.data + std::size_t(l_cond) * std::size_t(d);
      norm::layer_ada_broadcast(h_img_ptr, nullptr, k_cond_final_eps, nullptr, final_scale_f32.data, cond_l_img_, d,
                                x_final.data, c.stream);
    }
    nn::Tensor<__nv_bfloat16> v_out{v_bf16_dev, cond_l_img_, arch_.in_channels};
    fixed_.final_linear.forward(c, x_final, v_out);
  }
}

void Ideogram4Dit::run_body(const float* z_f32_dev, __nv_bfloat16* v_bf16_dev, bool all_resident, cudaStream_t stream,
                            void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  ctx.sigma_dev = sigma_slot_dev_;
  run_body_impl(ctx, z_f32_dev, v_bf16_dev, all_resident, on_block, on_block_ctx);
}

void Ideogram4Dit::evaluate_step(int step_idx, const float* z_f32_dev, __nv_bfloat16* v_bf16_dev,
                                 plan::CudaGraph graph_mode, cudaStream_t stream,
                                 void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  TELA_CHECK(step_idx >= 0 && step_idx < prepared_steps_, "ideogram4: step_idx out of range");
  TELA_CHECK(cond_l_text_ > 0 && cond_l_img_ > 0, "ideogram4: conditioning not prepared");
  TELA_CHECK(z_f32_dev != nullptr && v_bf16_dev != nullptr, "ideogram4: null step buffers");

  const std::size_t adaln_bytes = static_cast<std::size_t>(arch_.adaln_dim) * sizeof(__nv_bfloat16);
  CUDA_CHECK(cudaMemcpyAsync(adaln_slot_dev_, adaln_all_dev_ + std::size_t(step_idx) * std::size_t(arch_.adaln_dim),
                             adaln_bytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(final_silu_slot_dev_,
                             final_silu_all_dev_ + std::size_t(step_idx) * std::size_t(arch_.adaln_dim), adaln_bytes,
                             cudaMemcpyDeviceToDevice, stream));
  lora::set_sigma(sigma_slot_dev_, step_sigmas_[static_cast<std::size_t>(step_idx)], stream);

  const bool all_resident = (resident_blocks_ == arch_.num_layers);
  nn::Ctx meas = nn::Ctx::measure();
  run_body_impl(meas, z_f32_dev, v_bf16_dev, all_resident, nullptr, nullptr);
  ensure_scratch(meas.total_bytes());

  const bool allow_graph = all_resident && graph_mode != plan::CudaGraph::off && stream != nullptr && on_block == nullptr;
  if (!allow_graph) {
    if (graph_mode == plan::CudaGraph::off) perf::state().record_graph_off(perf::k_off_user);
    else if (stream == nullptr) perf::state().record_graph_off(perf::k_off_default_stream);
    else if (!all_resident) perf::state().record_graph_off(perf::k_off_streamed_blocks);
    else if (on_block != nullptr) perf::state().record_graph_off(perf::OffReason{"progress_cb", false});
    run_body(z_f32_dev, v_bf16_dev, all_resident, stream, on_block, on_block_ctx);
    return;
  }

  const int l_total = cond_l_text_ + cond_l_ref_ + cond_l_img_;
  const WarmShapeKey warm{
      device_, cond_l_text_, cond_l_ref_, cond_l_img_, arch_.num_layers, arch_.emb_dim, arch_.num_heads,
      arch_.intermediate_size, linear_chunk_rows(format_), format_,
      kernels::fp8_attn_supported() && (l_total >= 256),
  };
  if (!graph_cache_.is_warmed(warm)) {
    run_body(z_f32_dev, v_bf16_dev, true, stream, nullptr, nullptr);
    graph_cache_.mark_warmed(warm);
    if (prepared_steps_ < 2) perf::state().record_graph_off(perf::k_off_single_step);
    return;
  }

  const GraphKey key{
      .shape = warm,
      .weights_hash = weights_hash_,
      .lora_generation = lora_generation_,
      .z_ptr = reinterpret_cast<std::uintptr_t>(z_f32_dev),
      .v_ptr = reinterpret_cast<std::uintptr_t>(v_bf16_dev),
      .cond_h_ptr = reinterpret_cast<std::uintptr_t>(cond_h_dev_),
      .rope_cos_ptr = reinterpret_cast<std::uintptr_t>(rope_cos_dev_),
      .rope_sin_ptr = reinterpret_cast<std::uintptr_t>(rope_sin_dev_),
      .adaln_slot_ptr = reinterpret_cast<std::uintptr_t>(adaln_slot_dev_),
      .final_silu_slot_ptr = reinterpret_cast<std::uintptr_t>(final_silu_slot_dev_),
      .sigma_slot_ptr = reinterpret_cast<std::uintptr_t>(sigma_slot_dev_),
      .scratch_ptr = reinterpret_cast<std::uintptr_t>(scratch_.at(0)),
      .scratch_bytes = scratch_.capacity(),
      .stream = stream,
  };
  const model::GraphCaptureResult res = model::capture_or_replay(
      graph_cache_, key, stream, [&] { run_body(z_f32_dev, v_bf16_dev, true, stream, nullptr, nullptr); });
  if (res.status == model::GraphReplay::fallback) {
    if (res.error) perf::state().note("cuda_graph_error", res.error);
    run_body(z_f32_dev, v_bf16_dev, true, stream, nullptr, nullptr);
  }
}

}
