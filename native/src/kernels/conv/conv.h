#pragma once

#include "kernels/conv/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::conv {

struct Input {
  const void* codes = nullptr;
  const float* scale = nullptr;
  Shape shape;
};

struct Weight {
  void* codes = nullptr;
  float* scale = nullptr;
  float* bias = nullptr;
  int k = 0, t = 0, r = 0, s = 0, c = 0;
};

std::size_t stats_bytes(Shape x, int groups);
void stats(Path path, const __half* x, Shape shape, int groups, float eps, float* out, cudaStream_t stream);

std::size_t prepared_bytes(Format format, Shape x, Pad pad, int channels);
Input prepare(Path path, Format format, const __half* x, Shape shape, const float* stats, const __half* gamma,
              const __half* beta, int groups, Pad pad, int channels, void* memory, cudaStream_t stream);

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream);

std::size_t weight_bytes(Format format, int k, int t, int r, int s, int c);
Weight weight_at(Format format, void* memory, int k, int t, int r, int s, int c);
void prepare_weight(Format format, const __half* w, const __half* bias, int k, int c, int t, int r, int s, int t_begin,
                    const Weight& out, cudaStream_t stream);

}
