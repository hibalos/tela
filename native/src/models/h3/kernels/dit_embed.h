#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::embed {

void patchify(const float* latent, int t, int h, int w, float* rows, cudaStream_t stream);

void pack_audio(const float* latent, int a, float scale, float* rows, cudaStream_t stream);

void project(const float* rows, int n, int k, const __nv_bfloat16* w, const float* b, __nv_bfloat16* y,
             cudaStream_t stream);

void broadcast(const float* bias, int rows, __nv_bfloat16* out, cudaStream_t stream);

void add_control_skip(const __nv_bfloat16* skip, const float* bias, float scale, const __nv_bfloat16* base, int rows,
                      __nv_bfloat16* out, cudaStream_t stream);

void build_rope(const double* positions, int rows, const float* inv_freq, __nv_bfloat16* out, cudaStream_t stream);

void sample_curve(const float* table, const float* t, int n, float* out, cudaStream_t stream, int curve_dim = 8);

void run_head(const __nv_bfloat16* x, int n, const __nv_bfloat16* norm_weight, float eps, const float* shift,
              const float* scale, const __nv_bfloat16* w, const float* b, int outputs, float* y, cudaStream_t stream,
              const std::int32_t* row_t = nullptr);

void denoise(const float* rows, int t, int h, int w, const float* x, float sigma, float* out,
             cudaStream_t stream, const float* mask = nullptr);

void denoise_audio(const float* rows, int audio_t, const float* x_audio, float sigma_v, float sigma_a,
                   float audio_scale, float* out, cudaStream_t stream, const float* vel_mask = nullptr);

void blend_pdd_head_gpu(const __nv_bfloat16* head_bank, const float* bias_bank, std::size_t one_w, std::size_t one_b,
                        int start, int count, const float* host_weights, __nv_bfloat16* out_w, float* out_b,
                        cudaStream_t stream);

}
