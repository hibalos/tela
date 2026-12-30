#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::wan_vae::ops {

enum class NormAct : std::uint8_t { none, silu, relu };

struct FeatherSpec {
  int y0 = 0;
  int x0 = 0;
  int ov_top = 0;
  int ov_bottom = 0;
  int ov_left = 0;
  int ov_right = 0;
};

void patchify2(const float* rgb_tchw, __nv_bfloat16* out_thwc, int frames, int full_h, int full_w, int y0, int x0,
               int tile_h, int tile_w, cudaStream_t stream);

void unpatchify2(const __nv_bfloat16* in_thwc, float* rgb_tchw, float* weight_acc, int frames, int full_h, int full_w,
                 int tile_h, int tile_w, const FeatherSpec& feather, bool accumulate, bool clamp_output,
                 cudaStream_t stream);

void normalize_feathered(float* data, const float* weight_acc, int dim0, int dim1, int height, int width,
                         cudaStream_t stream);

void rms_norm_3d(const __nv_bfloat16* x, const float* gamma, __nv_bfloat16* out, int rows, int cols, bool apply_silu,
                 cudaStream_t stream);

void rms_norm_no_affine_3d(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols, float eps, NormAct act,  // dead-wiring-ok: Wave M0 shared VAE primitive
                           cudaStream_t stream);

void f32_bias_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst, int rows,
                      int cols, cudaStream_t stream);

void f32_bias_interleave_t2(const float* src, const float* bias, __nv_bfloat16* dst, int t_in, int hw, int channels,
                            cudaStream_t stream);

void avg_down_3d(const __nv_bfloat16* x, __nv_bfloat16* y, int t_in, int h_in, int w_in, int in_c, int out_c,
                 int factor_t, int factor_s, bool accumulate, cudaStream_t stream);

void dup_up_3d(const __nv_bfloat16* x, __nv_bfloat16* y, int t_in, int h_in, int w_in, int in_c, int out_c,
               int factor_t, int factor_s, bool first_chunk, bool accumulate, cudaStream_t stream);

void nearest_up_2d(const __nv_bfloat16* x, __nv_bfloat16* y, int frames, int h_in, int w_in, int channels,
                   cudaStream_t stream);

void softmax_rows_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, int cols_pad,
                          cudaStream_t stream);

void normalize_latent(const float* mu_hwc, const float* bias, const float* mean, const float* std_dev,
                      float* latent_cthw, float* weight_acc, int t_idx, int lat_t, int full_h, int full_w, int tile_h,
                      int tile_w, int z_dim, const FeatherSpec& feather, bool accumulate, cudaStream_t stream);

void denormalize_latent(const float* latent_cthw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc,
                        int t_idx, int lat_t, int full_h, int full_w, int y0, int x0, int tile_h, int tile_w, int z_dim,
                        cudaStream_t stream);

}
