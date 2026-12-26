#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace test_kernels {

void transpose_f64(const double* src, double* dst, int rows, int cols, cudaStream_t stream);
void symmetrize_f64(double* a, int k, cudaStream_t stream);
double frob_diff_eye_rel_f64(const double* a, int k, cudaStream_t stream);

void quantize_residual_weight(const float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                              __half* w_scale_nk, cudaStream_t stream, int group = 256);

void accumulate_col_sq_bf16(const __nv_bfloat16* x, int rows, int cols, double* sum_sq, cudaStream_t stream);

}  // namespace test_kernels
