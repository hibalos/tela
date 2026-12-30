#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace tela::model::dwd {

inline constexpr int k_dit_hidden = 5376;
inline constexpr int k_t_dim = 8;
inline constexpr int k_dim = 2048;
inline constexpr int k_heads = 32;
inline constexpr int k_head_dim = 64;
inline constexpr int k_qkv_dim = k_dim * 3;
inline constexpr int k_ff_dim = k_dim * 4;
inline constexpr int k_ff_w1 = k_ff_dim * 2;
inline constexpr int k_expand_dim = 4 * k_dim;
inline constexpr int k_patch = 16;
inline constexpr int k_patch_t = 4;
inline constexpr int k_first_t = 1;
inline constexpr int k_first_proj_dim = 3 * k_first_t * k_patch * k_patch;
inline constexpr int k_proj_dim = 3 * k_patch_t * k_patch * k_patch;
inline constexpr int k_reg_tokens = 4;
inline constexpr int k_global = k_reg_tokens + 1;
inline constexpr int k_block_t = 5;
inline constexpr int k_window = 16;
inline constexpr int k_time_shift = 2;
inline constexpr int k_ring = 2;
inline constexpr int k_rope_pairs = 24;
inline constexpr float k_rope_theta = 100.f;
inline constexpr float k_dit_norm_eps = 1e-5f;
inline constexpr float k_dec_eps = 1e-5f;

struct WindowSpec {
  int q_off;
  int q_len;
  int k_off;
  int k_len;
};

void project_norm_params(const float* t_emb, const float* weight, const float* bias, float* out,
                         cudaStream_t stream);

void expand_permute(const __nv_bfloat16* src, int n_b, int ph, int pw, __nv_bfloat16* dst,
                    cudaStream_t stream);

void build_block_rope(int t0, int n_b, int h, int w, int shift_s, int shift_t, float2* rope,
                      cudaStream_t stream);

void split_rms_rope_qkv(const __nv_bfloat16* qkv, const float2* rope, int rows,
                        __nv_bfloat16* q_dst, __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                        cudaStream_t stream);

void indexed_attend(const __nv_bfloat16* q_ring, const __nv_bfloat16* k_ring,
                    const __nv_bfloat16* v_ring, const int* q_idx, const int* k_idx,
                    const WindowSpec* descs, const int* tile_win, const int* tile_q0,
                    int total_tiles, __nv_bfloat16* out_ring, cudaStream_t stream);

void unpatchify_rgb(const __nv_bfloat16* patches, int n_lat, int h, int w, int pt,
                    std::uint8_t* rgb_out, cudaStream_t stream);

}
