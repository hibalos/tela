#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tela::conv {

struct Conv3dParams {
  const __nv_bfloat16* x = nullptr;
  const __nv_bfloat16* cache = nullptr;
  const __nv_bfloat16* weight = nullptr;
  const float* bias = nullptr;
  const __nv_bfloat16* residual = nullptr;
  __nv_bfloat16* out = nullptr;
  int frames = 0;
  int c_len = 0;
  int h_in = 0;
  int w_in = 0;
  int h_out = 0;
  int w_out = 0;
  int c_in = 0;
  int c_out = 0;
  int kt = 3;
  int stride = 1;
  int pad_top = 1;
  int pad_left = 1;
  bool nearest_up_2x = false;
  int stride_t = 1;
  int frames_in = 0;
  bool replicate_first_frame = false;
  int pad_t = -1;
  int pad_t_back = 0;
  bool replicate_last_frame = false;
};

bool supports_bf16_3d(int c_in, int c_out) noexcept;
void conv3d_bf16(const Conv3dParams& p, cudaStream_t stream);

void im2col_2d(const __nv_bfloat16* src, __nv_bfloat16* col, int h_in, int w_in, int channels, int stride, int pad_top,
               int pad_left, int h_out, int w_out, cudaStream_t stream);

void im2col_3d(const __nv_bfloat16* x, const __nv_bfloat16* cache, __nv_bfloat16* col, int frames_out, int frames_in,
               int c_len, int h_in, int w_in, int channels, int kt, int stride_t, int pad_t,
               bool replicate_first_frame, int stride, int pad_top, int pad_left, int h_out, int w_out,
               cudaStream_t stream);

}
