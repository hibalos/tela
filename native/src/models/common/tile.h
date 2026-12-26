#pragma once

#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <vector>

namespace tela::vae {

struct Tile1D {
  int start = 0;
  int len = 0;
};

std::vector<Tile1D> split_1d(int total, int tile, int overlap, int align);

std::vector<float> ramp_weights(int len, int overlap_lo, int overlap_hi);

struct MidAttnWeights {
  const float* norm_w = nullptr;
  const float* norm_b = nullptr;
  const __nv_bfloat16* q_w = nullptr;
  const __nv_bfloat16* q_b = nullptr;
  const __nv_bfloat16* k_w = nullptr;
  const __nv_bfloat16* k_b = nullptr;
  const __nv_bfloat16* v_w = nullptr;
  const __nv_bfloat16* v_b = nullptr;
  const __nv_bfloat16* out_w = nullptr;
  const __nv_bfloat16* out_b = nullptr;
  int channels = 0;
  int groups = 32;
  float eps = 1e-6f;
};

void run_linear_1x1(nn::Ctx& c, const __nv_bfloat16* weight, const __nv_bfloat16* bias_bf16, const __nv_bfloat16* x,
                    int rows, int c_out, int c_in, __nv_bfloat16* out, const __nv_bfloat16* residual = nullptr);

void run_group_norm(nn::Ctx& c, const float* weight, const float* bias, const __nv_bfloat16* x, __nv_bfloat16* out,
                    int frames, int hw, int channels, int groups, float eps, bool silu);

void run_mid_attn(nn::Ctx& c, const MidAttnWeights& attn, __nv_bfloat16* x, int frames, int hw);

}
