#include "models/common/tile.h"

#include "core/check.h"
#include "kernels/attn/online_softmax.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/fit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace tela::vae {
namespace {

constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

void run_mid_attn_core(nn::Ctx& c, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       __nv_bfloat16* ctx_out, int hw, int ch, int max_q_chunk = 2048, int max_k_chunk = 4096) {
  auto sc = c.scope();
  const int q_chunk = std::min(hw, max_q_chunk);
  const int k_chunk = std::min(hw, max_k_chunk);
  const bool multi_k = (hw > k_chunk);
  auto scores = c.alloc<float>(q_chunk, k_chunk);
  auto probs = c.alloc<__nv_bfloat16>(q_chunk, k_chunk);
  nn::Tensor<float> acc_f32{}, pv_f32{}, row_max{}, row_sum{}, row_alpha{};
  if (multi_k) {
    acc_f32 = c.alloc<float>(q_chunk, ch);
    pv_f32 = c.alloc<float>(q_chunk, ch);
    row_max = c.alloc<float>(q_chunk, 1);
    row_sum = c.alloc<float>(q_chunk, 1);
    row_alpha = c.alloc<float>(q_chunk, 1);
  }
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;

  const float scale = 1.0f / std::sqrt(float(ch));
  for (int q0 = 0; q0 < hw; q0 += q_chunk) {
    const int qn = std::min(q_chunk, hw - q0);
    for (int k0 = 0; k0 < hw; k0 += k_chunk) {
      const int kn = std::min(k_chunk, hw - k0);
      const bool first_k = (k0 == 0);
      linear::DenseGemm qk{};
      qk.w = k + std::size_t(k0) * ch;
      qk.x = q + std::size_t(q0) * ch;
      qk.y = scores.data;
      qk.m = qn;
      qk.n = kn;
      qk.k = ch;
      qk.ab_type = CUDA_R_16BF;
      qk.cd_type = CUDA_R_32F;
      qk.compute = CUBLAS_COMPUTE_32F;
      qk.trans_w = true;
      qk.trans_x = false;
      qk.workspace = ws.data;
      qk.workspace_bytes = ws.bytes;
      linear::dense_gemm(qk, c.stream);

      attn::online_softmax_block_f32_to_bf16(
          scores.data, probs.data, multi_k ? row_max.data : nullptr, multi_k ? row_sum.data : nullptr,
          multi_k ? row_alpha.data : nullptr, qn, kn, scale, first_k, !multi_k, c.stream);

      linear::DenseGemm pv{};
      pv.w = v + std::size_t(k0) * ch;
      pv.x = probs.data;
      pv.y = multi_k ? static_cast<void*>(pv_f32.data) : static_cast<void*>(ctx_out + std::size_t(q0) * ch);
      pv.m = qn;
      pv.n = ch;
      pv.k = kn;
      pv.ab_type = CUDA_R_16BF;
      pv.cd_type = multi_k ? CUDA_R_32F : CUDA_R_16BF;
      pv.compute = CUBLAS_COMPUTE_32F;
      pv.trans_w = false;
      pv.trans_x = false;
      pv.workspace = ws.data;
      pv.workspace_bytes = ws.bytes;
      linear::dense_gemm(pv, c.stream);

      if (multi_k) {
        attn::online_attn_accum_f32(acc_f32.data, pv_f32.data, row_alpha.data, qn, ch, first_k, c.stream);
      }
    }
    if (multi_k) {
      attn::online_attn_finalize_bf16(acc_f32.data, row_sum.data, ctx_out + std::size_t(q0) * ch, qn, ch, c.stream);
    }
  }
}

}

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px, int spatial_ratio) {
  if (spatial_ratio <= 0 || tile_px <= 0 || tile_overlap_min < 0 || tile_overlap_min >= tile_px ||
      tile_px % spatial_ratio != 0 || tile_overlap_min % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: invalid tile_px=" + std::to_string(tile_px) +
                                " overlap=" + std::to_string(tile_overlap_min) +
                                " spatial_ratio=" + std::to_string(spatial_ratio));
  if (input_len <= 0 || input_len % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: input_len " + std::to_string(input_len) +
                                " must be positive and a multiple of " + std::to_string(spatial_ratio));
  if (tile_px >= input_len) return {.start = {0}, .length = {input_len}, .overlap = {}};

  int n = (input_len + tile_px - 1) / tile_px;
  std::vector<int> overlaps;
  int remaining = 0;
  for (;;) {
    overlaps.assign(std::size_t(n - 1), tile_overlap_min);
    remaining = tile_px * n - (n - 1) * tile_overlap_min - input_len;
    if (remaining < 0)
      ++n;
    else
      break;
  }
  const int remaining_units = remaining / spatial_ratio;
  for (int i = 0; i < remaining_units; ++i) overlaps[std::size_t(i % (n - 1))] += spatial_ratio;

  std::vector<int> starts(std::size_t(n), 0);
  for (int i = 0; i < n - 1; ++i)
    starts[std::size_t(i + 1)] = starts[std::size_t(i)] + tile_px - overlaps[std::size_t(i)];
  return {.start = std::move(starts),
          .length = std::vector<int>(std::size_t(n), tile_px),
          .overlap = std::move(overlaps)};
}

std::vector<Tile1D> split_1d(int total, int tile, int overlap, int align) {
  if (total <= 0 || tile <= 0 || align <= 0 || overlap < 0 || overlap >= tile)
    throw std::invalid_argument("split_1d: invalid total=" + std::to_string(total) + " tile=" + std::to_string(tile) +
                                " overlap=" + std::to_string(overlap) + " align=" + std::to_string(align));
  if (total <= tile) return {{0, total}};
  if (tile < align)
    throw std::invalid_argument("split_1d: tile " + std::to_string(tile) + " must be >= align " +
                                std::to_string(align));
  const auto ceil_align = [align](int v) { return ((v + align - 1) / align) * align; };
  const int min_step = ceil_align((tile + 1) / 2);
  int step = std::max(align, ((tile - overlap) / align) * align);
  if (overlap <= tile / 2) step = std::max(step, min_step);

  std::vector<Tile1D> out;
  for (int pos = 0; pos < total;) {
    const int end = std::min(total, pos + tile);
    if (end == total) {
      int start = ceil_align(total - tile);
      if (out.size() >= 2) {
        const Tile1D& prev2 = out[out.size() - 2];
        start = std::max(start, std::min(pos, ceil_align(prev2.start + prev2.len)));
      }
      out.push_back({start, end - start});
      break;
    }
    out.push_back({pos, end - pos});
    pos += step;
  }
  return out;
}

std::vector<float> ramp_weights(int len, int overlap_lo, int overlap_hi) {
  if (len <= 0 || overlap_lo < 0 || overlap_hi < 0)
    throw std::invalid_argument("ramp_weights: invalid len=" + std::to_string(len) +
                                " overlap_lo=" + std::to_string(overlap_lo) +
                                " overlap_hi=" + std::to_string(overlap_hi));
  std::vector<float> w(static_cast<std::size_t>(len), 1.0f);
  const int lo = std::min(overlap_lo, len);
  const int hi = std::min(overlap_hi, len);
  for (int i = 0; i < lo; ++i)
    w[static_cast<std::size_t>(i)] *= float(i + 1) / float(lo + 1);
  for (int i = 0; i < hi; ++i)
    w[static_cast<std::size_t>(len - 1 - i)] *= float(i + 1) / float(hi + 1);
  return w;
}

void run_linear_1x1(nn::Ctx& c, const __nv_bfloat16* weight, const __nv_bfloat16* bias_bf16, const __nv_bfloat16* x,
                    int rows, int c_out, int c_in, __nv_bfloat16* out, const __nv_bfloat16* residual) {
  auto sc = c.scope();
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;
  if (residual != nullptr && residual != out) {
    CUDA_CHECK(cudaMemcpyAsync(out, residual, std::size_t(rows) * c_out * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, c.stream));
  }
  linear::DenseGemm g{};
  g.w = weight;
  g.x = x;
  g.y = out;
  g.bias = bias_bf16;
  g.m = rows;
  g.n = c_out;
  g.k = c_in;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.beta = (residual != nullptr) ? 1.0f : 0.0f;
  g.trans_w = true;
  g.trans_x = false;
  g.workspace = ws.data;
  g.workspace_bytes = ws.bytes;
  linear::dense_gemm(g, c.stream);
}

void run_group_norm(nn::Ctx& c, const float* weight, const float* bias, const __nv_bfloat16* x, __nv_bfloat16* out,
                    int frames, int hw, int channels, int groups, float eps, bool silu) {
  auto sc = c.scope();
  auto ws = c.alloc_ws(norm::group_norm_workspace_bytes(frames, hw, groups));
  if (c.is_measuring()) return;
  norm::group_norm_bf16(x, weight, bias, out, ws.data, frames, hw, channels, groups, eps, silu, c.stream);
}

void run_mid_attn(nn::Ctx& c, const MidAttnWeights& attn, __nv_bfloat16* x, int frames, int hw) {
  auto sc = c.scope();
  const int ch = attn.channels;
  auto normed = c.alloc<__nv_bfloat16>(frames * hw, ch);
  run_group_norm(c, attn.norm_w, attn.norm_b, x, normed.data, frames, hw, ch, attn.groups, attn.eps, false);

  auto q_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto k_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto v_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto ctx_buf = c.alloc<__nv_bfloat16>(hw, ch);
  if (c.is_measuring()) {
    run_linear_1x1(c, attn.q_w, attn.q_b, nullptr, hw, ch, ch, nullptr);
    run_mid_attn_core(c, nullptr, nullptr, nullptr, nullptr, hw, ch);
    run_linear_1x1(c, attn.out_w, attn.out_b, nullptr, hw, ch, ch, nullptr, nullptr);
    return;
  }

  const std::size_t frame_elems = std::size_t(hw) * ch;
  for (int f = 0; f < frames; ++f) {
    const __nv_bfloat16* nf = normed.data + std::size_t(f) * frame_elems;
    __nv_bfloat16* xf = x + std::size_t(f) * frame_elems;
    run_linear_1x1(c, attn.q_w, attn.q_b, nf, hw, ch, ch, q_buf.data);
    run_linear_1x1(c, attn.k_w, attn.k_b, nf, hw, ch, ch, k_buf.data);
    run_linear_1x1(c, attn.v_w, attn.v_b, nf, hw, ch, ch, v_buf.data);
    run_mid_attn_core(c, q_buf.data, k_buf.data, v_buf.data, ctx_buf.data, hw, ch);
    run_linear_1x1(c, attn.out_w, attn.out_b, ctx_buf.data, hw, ch, ch, xf, xf);
  }
}

}
