#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::vae {

void launch_fast_build_rope(int T, int H, int W, int block, int window, int s, int st, int S,
                            const int* blk_starts, int nb, float2* rope, cudaStream_t stream);

void launch_fast_embed_block(const float* z_cthw, int T_total, int t0, int n_t, int H, int W,
                             const float* lat_mean, const float* lat_std, const float* post_q_w,
                             const float* post_q_b, const float* x_emb_w, const float* x_emb_b,
                             const __nv_bfloat16* reg_tokens, int S, __nv_bfloat16* x_out,
                             cudaStream_t stream);

void launch_fast_gather_rows(const __nv_bfloat16* src, const int* row_idx, int count, int cols,
                             __nv_bfloat16* dst, cudaStream_t stream);

void launch_fast_scatter_rows(const __nv_bfloat16* src, const int* row_idx, int count, int cols,
                              __nv_bfloat16* dst, cudaStream_t stream);

void launch_fast_pack_prefix_kv(const __nv_bfloat16* ring_qkv, const int* gslot_idx, int prefix_rows,
                                int heads, int head_dim, __nv_bfloat16* prefix_kv, cudaStream_t stream);

void launch_fast_rms_norm_quant_int8(int rows, const __nv_bfloat16* x, const float* norm_w,
                                     std::int8_t* q_codes, float* q_scale, cudaStream_t stream);

void launch_fast_add_scaled_norm_quant_int8(int rows, __nv_bfloat16* x, const __nv_bfloat16* y,
                                            const float* scale, const float* next_norm,
                                            std::int8_t* q_codes, float* q_scale, cudaStream_t stream);

std::size_t fast_global_attn_workspace_bytes(int max_S, int heads) noexcept;

void launch_fast_global_attn_bf16(const __nv_bfloat16* ring_qkv, int s0, int nrows, int S, int heads,
                                  void* workspace, __nv_bfloat16* ring_attn_out, cudaStream_t stream);

void launch_anchor_logits(const __nv_bfloat16* kk, const float* query, int t_chunk, int hw,
                          int heads, int head_dim, float* logits_out, cudaStream_t stream);

void launch_anchor_softmax_t(float* logits, int T, int hw, int heads, cudaStream_t stream);

void launch_anchor_accum(const __nv_bfloat16* e, const float* w, int t_chunk, int hw, int dim,
                         int heads, bool first_chunk, float* s1, float* s2, float* pool,
                         cudaStream_t stream);

void launch_anchor_finalize_feat(const float* s1, const float* s2, const float* pool, int T, int hw,
                                 int dim, __nv_bfloat16* feat_out, cudaStream_t stream);

void launch_tap_cat_bf16(const __nv_bfloat16* h, const __nv_bfloat16* anchor_hw, int n_t, int hw,
                         int dim, int ch, __nv_bfloat16* cat_out, cudaStream_t stream);

void launch_tap_gate_mul_inplace_bf16(__nv_bfloat16* gate_io, const __nv_bfloat16* anchor_hw,
                                      int n_t, int hw, int ch, cudaStream_t stream);

void launch_im2col_nhwc_bf16(const __nv_bfloat16* x, int N, int H, int W, int C, int dil,
                             __nv_bfloat16* col, cudaStream_t stream);

void launch_conv1x1_direct_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_oi,
                                     const __nv_bfloat16* bias, int rows, int C_in, int C_out,
                                     __nv_bfloat16* y, cudaStream_t stream);

void launch_conv2d_3x3_direct_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_oihw,
                                        const __nv_bfloat16* bias, int N, int H, int W, int C_in,
                                        int C_out, __nv_bfloat16* y, cudaStream_t stream);

void launch_dw_conv2d_3x3_nhwc_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_c133,
                                    const __nv_bfloat16* bias, int N, int H, int W, int C,
                                    __nv_bfloat16* y, cudaStream_t stream);

void launch_temporal_concat_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x, int F,
                                      int hw, int C, __nv_bfloat16* out3, __nv_bfloat16* next_prev2,
                                      cudaStream_t stream);

void launch_dw_temporal_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x,
                                  const float* w_3c, int F, int hw, int C, __nv_bfloat16* out,
                                  __nv_bfloat16* next_prev2, cudaStream_t stream);

void launch_dw_temporal_mlp_add_c16_nhwc_bf16(const __nv_bfloat16* prev2, const __nv_bfloat16* x_dw,
                                              const float* tdw_w, const __nv_bfloat16* pw1_w,
                                              const __nv_bfloat16* pw1_b, const __nv_bfloat16* pw2_w,
                                              const __nv_bfloat16* pw2_b, int F, int hw,
                                              __nv_bfloat16* xf_inout, __nv_bfloat16* next_prev2,
                                              cudaStream_t stream);

std::size_t fast_gn3_workspace_bytes(int F, int hw, int groups) noexcept;

void launch_fast_group_norm_silu_add_c3_nhwc_bf16(const __nv_bfloat16* x_in, const float* weight,
                                                  const float* bias, __nv_bfloat16* x_inout,
                                                  void* workspace, int F, int hw, int C, int groups,
                                                  float eps, cudaStream_t stream);

void launch_avg_pool2d_nhwc_bf16(const __nv_bfloat16* x, int F, int H, int W, int C, int k,
                                 __nv_bfloat16* out, cudaStream_t stream);

void launch_pixel_shuffle2_add_nhwc_bf16(const __nv_bfloat16* x4, const __nv_bfloat16* skip,
                                         int F, int H, int W, int C_out, __nv_bfloat16* out,
                                         cudaStream_t stream);

void launch_pixel_shuffle2_add_rgb_nhwc_bf16(const __nv_bfloat16* x4, const __nv_bfloat16* rgb,
                                             const __nv_bfloat16* rgb_w, const __nv_bfloat16* rgb_b,
                                             int F, int H, int W, int C_out, __nv_bfloat16* out,
                                             cudaStream_t stream);

void launch_fast_unpatchify_nhwc_bf16(const __nv_bfloat16* patches, int n_t, int H, int W, int C,
                                      int pt, int p, int trim, bool only_first,
                                      __nv_bfloat16* out_nhwc, cudaStream_t stream);

void launch_fast_finalize_nhwc_bf16(const __nv_bfloat16* base, const __nv_bfloat16* delta, int F,
                                    int H, int W, std::uint8_t* out_u8, float* out_f32,
                                    cudaStream_t stream);

}
