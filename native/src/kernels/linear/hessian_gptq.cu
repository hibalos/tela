#include "kernels/linear/hessian_gptq.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/calib_common.cuh"
#include "kernels/linear/nvfp4_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tela::linear::hessian_gptq {
namespace {

constexpr int k_chol_block = 128;
constexpr int k_ozaki_slices = 6;
constexpr int k_ozaki_chol_slices = 5;
constexpr int k_ozaki_tile = 4096;
constexpr int k_ozaki_k_chunk = 128;
constexpr int k_threads = 256;
constexpr std::size_t k_blas_ws_bytes = 32ull << 20;
constexpr double k_ozaki_inv_pow[k_ozaki_slices] = {
    1.0,
    1.0 / 256.0,
    1.0 / 65536.0,
    1.0 / 16777216.0,
    1.0 / 4294967296.0,
    1.0 / 1099511627776.0,
};

__global__ void diag_mean_f64_kernel(const double* __restrict__ a, int k, double* __restrict__ out) {
  double acc = 0.0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const double d = a[std::size_t(i) * k + i];
    acc += (d > 0.0) ? d : 0.0;
  }
  const double total = calib::block_sum_256_f64(acc);
  if (threadIdx.x == 0) {
    const double m = total / double(k);
    *out = (m > 1e-12) ? m : 1.0;
  }
}

__global__ void copy_add_diag_f64_kernel(const double* __restrict__ src, double* __restrict__ dst, int k,
                                         double damp_scale, const double* __restrict__ diag_mean) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(k) * k;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  double v = src[idx];
  if (r == c) v += damp_scale * (*diag_mean);
  dst[idx] = v;
}

__global__ void zero_upper_strict_f64_kernel(double* __restrict__ a, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(k) * k;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  if (c > r) a[idx] = 0.0;
}

template <class T>
__global__ void reverse_sym_kernel(const T* __restrict__ src, T* __restrict__ dst, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(k) * k) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  dst[idx] = src[std::size_t(k - 1 - r) * k + (k - 1 - c)];
}

template <class T>
__global__ void lower_to_rev_upper_kernel(const T* __restrict__ l_rev, T* __restrict__ u_out, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(k) * k) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  u_out[idx] = (c >= r) ? l_rev[std::size_t(k - 1 - r) * k + (k - 1 - c)] : T(0);
}

template <class T>
__global__ void chol_panel_kernel(T* __restrict__ a, int k, int jb, int bs, int* __restrict__ failed) {
  __shared__ double sh_col[k_chol_block];
  __shared__ double sh_inv;
  const int tid = threadIdx.x;
  for (int j = 0; j < bs; ++j) {
    if (tid == 0) {
      const double d = static_cast<double>(a[std::size_t(jb + j) * k + (jb + j)]);
      if (!(d > 0.0) || !isfinite(d)) {
        *failed = 1;
        sh_inv = 0.0;
      } else {
        const double s = sqrt(d);
        a[std::size_t(jb + j) * k + (jb + j)] = static_cast<T>(s);
        sh_inv = 1.0 / s;
      }
    }
    __syncthreads();
    if (sh_inv == 0.0) return;

    const int rem = bs - j - 1;
    for (int off = tid; off < rem; off += blockDim.x) {
      const int i = j + 1 + off;
      const double v = static_cast<double>(a[std::size_t(jb + i) * k + (jb + j)]) * sh_inv;
      a[std::size_t(jb + i) * k + (jb + j)] = static_cast<T>(v);
      sh_col[i] = v;
    }
    __syncthreads();

    const int pairs = rem * (rem + 1) / 2;
    for (int p = tid; p < pairs; p += blockDim.x) {
      int ri = static_cast<int>((sqrt(double(8 * p + 1)) - 1.0) * 0.5);
      while ((ri + 1) * (ri + 2) / 2 <= p) ++ri;
      while (ri * (ri + 1) / 2 > p) --ri;
      const int ci = p - ri * (ri + 1) / 2;
      const int i = j + 1 + ri;
      const int c = j + 1 + ci;
      const double cur = static_cast<double>(a[std::size_t(jb + i) * k + (jb + c)]);
      a[std::size_t(jb + i) * k + (jb + c)] = static_cast<T>(cur - sh_col[i] * sh_col[c]);
    }
    __syncthreads();
  }
}

template <class T>
__global__ void copy_panel_transpose_kernel(const T* __restrict__ a, T* __restrict__ p_t, int k, int je, int jb, int m,
                                            int bs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * bs) return;
  const int r = static_cast<int>(idx / std::size_t(bs));
  const int c = static_cast<int>(idx % std::size_t(bs));
  p_t[std::size_t(c) * m + r] = a[std::size_t(je + r) * k + (jb + c)];
}

template <class T>
__global__ void trsm_panel_kernel(const T* __restrict__ a, T* __restrict__ p_t, int k, int jb, int m, int bs,
                                  const int* __restrict__ failed) {
  __shared__ T sh_lrow[k_chol_block];
  if (*failed) return;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  for (int j = 0; j < bs; ++j) {
    if (threadIdx.x <= j) sh_lrow[threadIdx.x] = a[std::size_t(jb + j) * k + (jb + threadIdx.x)];
    __syncthreads();
    if (r < m) {
      T sum = p_t[std::size_t(j) * m + r];
      for (int p = 0; p < j; ++p) sum -= p_t[std::size_t(p) * m + r] * sh_lrow[p];
      p_t[std::size_t(j) * m + r] = sum / sh_lrow[j];
    }
    __syncthreads();
  }
}

template <int Slices, bool WriteFwd, bool WriteRev>
__device__ __forceinline__ void ozaki_split_line(const double* src, std::size_t src_stride, int len, int pad,
                                                 double amax, double& scale_out, __half* dst_fwd, __half* dst_rev) {
  double sc0 = 1.0, inv_sc0 = 0.0;
  if (amax > 1e-300) {
    const double exp_v = ceil(log2(amax));
    sc0 = exp2(exp_v - 7.0);
    inv_sc0 = exp2(7.0 - exp_v);
  }
  scale_out = sc0;
  for (int i = 0; i < len; ++i) {
    double rem = src[std::size_t(i) * src_stride] * inv_sc0;
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
      const double q = fmin(fmax(rint(rem), -128.0), 128.0);
      const __half hq = __float2half_rn(static_cast<float>(q));
      if constexpr (WriteFwd) dst_fwd[std::size_t(s) * pad + i] = hq;
      if constexpr (WriteRev) dst_rev[std::size_t(Slices - 1 - s) * pad + i] = hq;
      rem = (rem - q) * 256.0;
    }
  }
  const __half hz = __float2half_rn(0.0f);
  for (int i = len; i < pad; ++i) {
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
      if constexpr (WriteFwd) dst_fwd[std::size_t(s) * pad + i] = hz;
      if constexpr (WriteRev) dst_rev[std::size_t(Slices - 1 - s) * pad + i] = hz;
    }
  }
}

__global__ void write_panel_and_ozaki_split_kernel(const double* __restrict__ p_t, double* __restrict__ a,
                                                   __half* __restrict__ slices_fwd, __half* __restrict__ slices_rev,
                                                   double* __restrict__ scale0, int k, int je, int jb, int m, int bs,
                                                   int bs_pad) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m) return;
  double amax = 0.0;
  for (int c = 0; c < bs; ++c) {
    const double v = p_t[std::size_t(c) * m + r];
    a[std::size_t(je + r) * k + (jb + c)] = v;
    amax = fmax(amax, fabs(v));
  }
  const std::size_t row_off = std::size_t(r) * (k_ozaki_chol_slices * bs_pad);
  ozaki_split_line<k_ozaki_chol_slices, true, true>(p_t + r, std::size_t(m), bs, bs_pad, amax, scale0[r],
                                                    slices_fwd + row_off, slices_rev + row_off);
}

__global__ void accum_tile_f64_kernel(double* __restrict__ acc, const float* __restrict__ tile, std::size_t count,
                                      double weight, bool overwrite) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const double v = weight * static_cast<double>(tile[idx]);
  acc[idx] = overwrite ? v : (acc[idx] + v);
}

template <bool LowerTri>
__global__ void sub_tile_f64_kernel(double* __restrict__ a, const double* __restrict__ acc,
                                    const float* __restrict__ tile, const double* __restrict__ scale0, int ld_a,
                                    int je, int r0, int c0, int rm, int cm) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rm) * cm) return;
  const int r = static_cast<int>(idx / std::size_t(cm));
  const int c = static_cast<int>(idx % std::size_t(cm));
  if constexpr (LowerTri) {
    if (r < c) return;
  }
  const double sc = scale0[r0 + r] * scale0[c0 + c];
  a[std::size_t(je + r0 + r) * ld_a + (je + c0 + c)] -= sc * (acc[idx] + static_cast<double>(tile[idx]));
}

template <bool Reverse>
__global__ void ozaki_split_rect_kernel(const double* __restrict__ mat, std::size_t line_stride,
                                        std::size_t elem_stride, __half* __restrict__ slices,
                                        double* __restrict__ scale0, int lines, int k_len, int k_pad) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= lines) return;
  const double* line = mat + std::size_t(i) * line_stride;
  double amax = 0.0;
  for (int t = 0; t < k_len; ++t) amax = fmax(amax, fabs(line[std::size_t(t) * elem_stride]));
  const std::size_t row_off = std::size_t(i) * (k_ozaki_slices * k_pad);
  ozaki_split_line<k_ozaki_slices, !Reverse, Reverse>(line, elem_stride, k_len, k_pad, amax, scale0[i],
                                                      slices + row_off, slices + row_off);
}

__global__ void scale_c_f64_kernel(double* __restrict__ c, int ldc, int m, int n, double beta) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * n) return;
  const int r = static_cast<int>(idx / std::size_t(n));
  const int col = static_cast<int>(idx % std::size_t(n));
  c[std::size_t(r) * ldc + col] = (beta == 0.0) ? 0.0 : (c[std::size_t(r) * ldc + col] * beta);
}

__global__ void add_gemm_tile_f64_kernel(double* __restrict__ c, int ldc, const double* __restrict__ acc,
                                         const float* __restrict__ tile, const double* __restrict__ scale_a,
                                         const double* __restrict__ scale_b, int r0, int c0, int rm, int cm,
                                         double alpha) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rm) * cm) return;
  const int r = static_cast<int>(idx / std::size_t(cm));
  const int col = static_cast<int>(idx % std::size_t(cm));
  c[std::size_t(r0 + r) * ldc + (c0 + col)] +=
      scale_a[r] * scale_b[col] * alpha * (acc[idx] + static_cast<double>(tile[idx]));
}

template <class T>
__global__ void trtri_diag_blocks_upper_kernel(T* __restrict__ u, int k) {
  __shared__ double sh_col[k_chol_block];
  __shared__ double sh_inv;
  const int b0 = blockIdx.x * k_chol_block;
  const int bs = min(k_chol_block, k - b0);
  const int tid = threadIdx.x;
  for (int j = 0; j < bs; ++j) {
    if (tid == 0) {
      const double inv_d = 1.0 / static_cast<double>(u[std::size_t(b0 + j) * k + (b0 + j)]);
      u[std::size_t(b0 + j) * k + (b0 + j)] = static_cast<T>(inv_d);
      sh_inv = inv_d;
    }
    __syncthreads();
    if (tid < j) sh_col[tid] = -static_cast<double>(u[std::size_t(b0 + tid) * k + (b0 + j)]) * sh_inv;
    __syncthreads();
    double acc = 0.0;
    if (tid < j) {
      for (int p = tid; p < j; ++p) acc += static_cast<double>(u[std::size_t(b0 + tid) * k + (b0 + p)]) * sh_col[p];
    }
    __syncthreads();
    if (tid < j) u[std::size_t(b0 + tid) * k + (b0 + j)] = static_cast<T>(acc);
    __syncthreads();
  }
}

template <class T>
__global__ void transpose_kernel(const T* __restrict__ src, T* __restrict__ dst, int rows, int cols) {
  __shared__ T sh[16][17];
  const int c = blockIdx.x * 16 + threadIdx.x;
  const int r = blockIdx.y * 16 + threadIdx.y;
  if (r < rows && c < cols) sh[threadIdx.y][threadIdx.x] = src[std::size_t(r) * cols + c];
  __syncthreads();
  const int tc = blockIdx.y * 16 + threadIdx.x;
  const int tr = blockIdx.x * 16 + threadIdx.y;
  if (tr < cols && tc < rows) dst[std::size_t(tr) * rows + tc] = sh[threadIdx.x][threadIdx.y];
}

template <class Src, class Dst>
__global__ void cast_kernel(const Src* __restrict__ src, Dst* __restrict__ dst, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = static_cast<Dst>(src[idx]);
}

__global__ void write_panel_f32_kernel(const float* __restrict__ p_t, float* __restrict__ a, int k, int je, int jb,
                                       int m, int bs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * bs) return;
  const int r = static_cast<int>(idx / std::size_t(bs));
  const int c = static_cast<int>(idx % std::size_t(bs));
  a[std::size_t(je + r) * k + (jb + c)] = p_t[std::size_t(c) * m + r];
}

template <class T>
__global__ void frob_norm_sq_kernel(const T* __restrict__ a, std::size_t count, double* __restrict__ out) {
  double acc = 0.0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const double v = static_cast<double>(a[i]);
    acc += v * v;
  }
  const double total = calib::block_sum_256_f64(acc);
  if (threadIdx.x == 0) atomicAdd(out, total);
}

template <class T>
__global__ void frob_diff_sq_kernel(const T* __restrict__ a, const T* __restrict__ b, std::size_t count,
                                    double* __restrict__ out) {
  double acc = 0.0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    acc += d * d;
  }
  const double total = calib::block_sum_256_f64(acc);
  if (threadIdx.x == 0) atomicAdd(out, total);
}

__global__ void geom_mean_xw_kernel(const __nv_bfloat16* __restrict__ x_rms, const float* __restrict__ w_rms, int k,
                                    double* __restrict__ out_pair) {
  double acc_x = 0.0;
  double acc_w = 0.0;
  for (int col = threadIdx.x; col < k; col += blockDim.x) {
    acc_x += ::log(fmax(static_cast<double>(__bfloat162float(x_rms[col])), 1e-5));
    acc_w += ::log(fmax(static_cast<double>(w_rms[col]), 1e-5));
  }
  const double sum_x = calib::block_sum_256_f64(acc_x);
  const double sum_w = calib::block_sum_256_f64(acc_w);
  if (threadIdx.x == 0) {
    out_pair[0] = exp(sum_x / double(k));
    out_pair[1] = exp(sum_w / double(k));
  }
}

__global__ void build_smooth_alpha_kernel(const __nv_bfloat16* __restrict__ x_rms, const float* __restrict__ w_rms,
                                          const double* __restrict__ geom_pair,
                                          __nv_bfloat16* __restrict__ smooth_bf16, int k, float alpha,
                                          float smooth_min, float smooth_max, bool use_smooth) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  if (!use_smooth) {
    smooth_bf16[col] = __float2bfloat16_rn(1.0f);
    return;
  }
  const float inv_gx = 1.0f / fmaxf(static_cast<float>(geom_pair[0]), 1e-5f);
  const float inv_gw = 1.0f / fmaxf(static_cast<float>(geom_pair[1]), 1e-5f);
  const float xr = fmaxf(__bfloat162float(x_rms[col]), 1e-5f) * inv_gx;
  const float wr = fmaxf(w_rms[col], 1e-5f) * inv_gw;
  const float sm = (fabsf(alpha - 0.5f) < 1e-6f) ? (sqrtf(xr) / sqrtf(wr)) : (powf(xr, alpha) / powf(wr, 1.0f - alpha));
  smooth_bf16[col] = __float2bfloat16_rn(fminf(fmaxf(sm, smooth_min), smooth_max));
}

__global__ void diag_mean_smooth_f64_kernel(const double* __restrict__ h, const __nv_bfloat16* __restrict__ smooth_bf16,
                                            int k, double* __restrict__ out) {
  double acc = 0.0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const double s = static_cast<double>(__bfloat162float(smooth_bf16[i]));
    const double d = h[std::size_t(i) * k + i] / (s * s);
    acc += (d > 0.0) ? d : 0.0;
  }
  const double total = calib::block_sum_256_f64(acc);
  if (threadIdx.x == 0) {
    const double m = total / double(k);
    *out = (m > 1e-12) ? m : 1.0;
  }
}

template <class T, bool NormalizeByDiagMean>
__global__ void smooth_damp_hessian_f64_kernel(const double* __restrict__ h,
                                               const __nv_bfloat16* __restrict__ smooth_bf16, T* __restrict__ dst,
                                               int k, double damp_scale, const double* __restrict__ diag_mean) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(k) * k) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  const double sr = static_cast<double>(__bfloat162float(smooth_bf16[r]));
  const double sc = static_cast<double>(__bfloat162float(smooth_bf16[c]));
  double v = h[idx] / (sr * sc);
  if constexpr (NormalizeByDiagMean) {
    v /= *diag_mean;
    if (r == c) v += damp_scale;
  } else {
    if (r == c) v += damp_scale * (*diag_mean);
  }
  dst[idx] = static_cast<T>(v);
}

template <class Src, class Dst>
__global__ void extract_diag_kernel(const Src* __restrict__ a, Dst* __restrict__ diag, int k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k) {
    const double d = static_cast<double>(a[std::size_t(i) * k + i]);
    diag[i] = static_cast<Dst>(d > 1e-12 ? d : 1e-12);
  }
}

template <class T>
__global__ void permute_sym_groups_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                          const int* __restrict__ group_perm, int k, int group_size) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(k) * k) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  const int sr = group_perm[r / group_size] * group_size + (r % group_size);
  const int sc = group_perm[c / group_size] * group_size + (c % group_size);
  dst[idx] = src[std::size_t(sr) * k + sc];
}

template <class T, int GroupSize>
__global__ void hadamard_rows_kernel(T* __restrict__ mat, int rows, int cols) {
  __shared__ T sh[GroupSize];
  const int ng = cols / GroupSize;
  const int block_id = blockIdx.x;
  const int r = block_id / ng;
  const int g = block_id % ng;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  T* row_ptr = mat + std::size_t(r) * cols + g * GroupSize;
  sh[tid] = row_ptr[tid];
  __syncthreads();
#pragma unroll
  for (int s = 1; s < GroupSize; s <<= 1) {
    const T a = sh[tid];
    const T b = sh[tid ^ s];
    const T v = (tid & s) ? (b - a) : (a + b);
    __syncthreads();
    sh[tid] = v;
    __syncthreads();
  }
  const T norm = static_cast<T>(1.0 / sqrt(double(GroupSize)));
  row_ptr[tid] = sh[tid] * norm;
}

template <class T>
void launch_hadamard_rows(T* mat, int rows, int cols, int group_size, cudaStream_t stream) {
  const int total_grps = rows * (cols / group_size);
  if (group_size == 16)
    hadamard_rows_kernel<T, 16><<<total_grps, 16, 0, stream>>>(mat, rows, cols);
  else if (group_size == 64)
    hadamard_rows_kernel<T, 64><<<total_grps, 64, 0, stream>>>(mat, rows, cols);
  else if (group_size == 128)
    hadamard_rows_kernel<T, 128><<<total_grps, 128, 0, stream>>>(mat, rows, cols);
  else if (group_size == 256)
    hadamard_rows_kernel<T, 256><<<total_grps, 256, 0, stream>>>(mat, rows, cols);
  else
    TELA_CHECK(false, "hessian_gptq: unsupported hadamard group_size");
  CUDA_CHECK(cudaGetLastError());
}

__global__ void smooth_copy_w_f32_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ smooth_bf16,
                                         float* __restrict__ dst, int n, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(n) * k) return;
  const int col = static_cast<int>(idx % std::size_t(k));
  dst[idx] = w[idx] * __bfloat162float(smooth_bf16[col]);
}

template <class T>
__global__ void permute_col_groups_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                          const int* __restrict__ group_perm, int rows, int cols, int group_cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int r = static_cast<int>(idx / std::size_t(cols));
  const int c = static_cast<int>(idx % std::size_t(cols));
  const int sc = group_perm[c / group_cols] * group_cols + (c % group_cols);
  dst[idx] = src[std::size_t(r) * cols + sc];
}

template <class T>
__global__ void permute_scales_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                      const int* __restrict__ group_perm, int rows, int ng) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * ng) return;
  const int r = static_cast<int>(idx / std::size_t(ng));
  const int g = static_cast<int>(idx % std::size_t(ng));
  dst[idx] = src[std::size_t(r) * ng + group_perm[g]];
}

__global__ void sub_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
                               std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = a[idx] - b[idx];
}

template <int GroupSize>
__global__ void __launch_bounds__(GroupSize)
    gptq_group_int4_kernel(const float* __restrict__ w_rot, const float* __restrict__ h_diag_blk,
                           const float* __restrict__ hinv, const float* __restrict__ clip_ratios, int n_clips, int n,
                           int k, int c0, int g_idx, std::uint8_t* __restrict__ q_rp, __half* __restrict__ scales_rp,
                           float* __restrict__ dq_rp, float* __restrict__ err_blk) {
  constexpr int k_bm = 8;
  constexpr int k_warps = GroupSize / 32;
  const int row0 = blockIdx.x * k_bm;
  const int c = threadIdx.x;
  const int lane = c & 31;
  const int warp = c >> 5;
  const int ng = k / GroupSize;

  __shared__ float sh_red[k_bm][k_warps];
  __shared__ float sh_base_s[k_bm];
  __shared__ float sh_best_err[k_bm];
  __shared__ float sh_best_s[k_bm];
  __shared__ float sh_inv_s[k_bm];
  __shared__ __half sh_best_h[k_bm];
  __shared__ float sh_err[k_bm];

  float w[k_bm];
  const float hd = h_diag_blk[c];
#pragma unroll
  for (int r = 0; r < k_bm; ++r) {
    const int gr = row0 + r;
    w[r] = (gr < n) ? w_rot[std::size_t(gr) * k + c0 + c] : 0.0f;
  }

  auto reduce_max = [&](float v, int r) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) sh_red[r][warp] = v;
  };
  auto reduce_sum = [&](float v, int r) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sh_red[r][warp] = v;
  };

#pragma unroll
  for (int r = 0; r < k_bm; ++r) reduce_max(fmaxf(w[r], 0.0f), r);
  __syncthreads();
  float pmax_r = 0.0f;
  if (c < k_bm) {
    float mx = 0.0f;
#pragma unroll
    for (int wp = 0; wp < k_warps; ++wp) mx = fmaxf(mx, sh_red[c][wp]);
    pmax_r = mx;
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < k_bm; ++r) reduce_max(fmaxf(-w[r], 0.0f), r);
  __syncthreads();
  if (c < k_bm) {
    float mn = 0.0f;
#pragma unroll
    for (int wp = 0; wp < k_warps; ++wp) mn = fmaxf(mn, sh_red[c][wp]);
    sh_base_s[c] = fmaxf(pmax_r / 7.0f, mn / 8.0f);
    sh_best_err[c] = 3.4e38f;
    sh_best_h[c] = __float2half_rn(1e-7f);
    sh_best_s[c] = __half2float(sh_best_h[c]);
  }
  __syncthreads();

  for (int ci = 0; ci < n_clips; ++ci) {
    const float cr = clip_ratios[ci];
#pragma unroll
    for (int r = 0; r < k_bm; ++r) {
      const __half sh_val = __float2half_rn(fminf(fmaxf(sh_base_s[r] * cr, 1e-7f), 65504.0f));
      const float sf = __half2float(sh_val);
      const float inv_sf = 1.0f / sf;
      const float q = fminf(fmaxf(rintf(w[r] * inv_sf), -8.0f), 7.0f);
      const float diff = w[r] - q * sf;
      reduce_sum(diff * diff * hd, r);
    }
    __syncthreads();
    if (c < k_bm) {
      float err = 0.0f;
#pragma unroll
      for (int wp = 0; wp < k_warps; ++wp) err += sh_red[c][wp];
      if (err < sh_best_err[c]) {
        const __half sh_val = __float2half_rn(fminf(fmaxf(sh_base_s[c] * cr, 1e-7f), 65504.0f));
        sh_best_err[c] = err;
        sh_best_h[c] = sh_val;
        sh_best_s[c] = __half2float(sh_val);
      }
    }
    __syncthreads();
  }

  if (c < k_bm) {
    sh_inv_s[c] = 1.0f / sh_best_s[c];
    const int gr = row0 + c;
    if (gr < n) scales_rp[std::size_t(gr) * ng + g_idx] = sh_best_h[c];
  }
  __syncthreads();

  std::uint32_t q_packed = 0u;
  float my_dq[k_bm];
  float my_err[k_bm];
  for (int j = 0; j < GroupSize; ++j) {
    const float h_jc = (c >= j) ? hinv[std::size_t(c0 + j) * k + (c0 + c)] : 0.0f;
    if (c == j) {
      const float inv_hjj = 1.0f / h_jc;
#pragma unroll
      for (int r = 0; r < k_bm; ++r) {
        const float qf = fminf(fmaxf(rintf(w[r] * sh_inv_s[r]), -8.0f), 7.0f);
        const float dqf = qf * sh_best_s[r];
        const float ej = (w[r] - dqf) * inv_hjj;
        sh_err[r] = ej;
        my_dq[r] = dqf;
        my_err[r] = ej;
        q_packed |= ((static_cast<std::uint32_t>(static_cast<int>(qf)) & 0xFu) << (4 * r));
      }
    }
    __syncthreads();
    if (c > j) {
#pragma unroll
      for (int r = 0; r < k_bm; ++r) w[r] -= sh_err[r] * h_jc;
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < k_bm; ++r) {
    const int gr = row0 + r;
    if (gr < n) {
      dq_rp[std::size_t(gr) * k + c0 + c] = my_dq[r];
      err_blk[std::size_t(gr) * GroupSize + c] = my_err[r];
    }
    const std::uint32_t nib = (q_packed >> (4 * r)) & 0xFu;
    const std::uint32_t hi = __shfl_xor_sync(0xffffffffu, nib, 1);
    if ((c & 1) == 0 && gr < n) {
      q_rp[std::size_t(gr) * (k / 2) + (c0 + c) / 2] = static_cast<std::uint8_t>(nib | (hi << 4));
    }
  }
}

template <int GroupSize>
void launch_gptq_group_int4(const float* w_rot, const float* h_diag_blk, const float* hinv, const float* clip_ratios,
                            int n_clips, int n, int k, int c0, int g_idx, std::uint8_t* q_rp, __half* scales_rp,
                            float* dq_rp, float* err_blk, cudaStream_t stream) {
  const int blocks = div_up(n, 8);
  gptq_group_int4_kernel<GroupSize><<<blocks, GroupSize, 0, stream>>>(
      w_rot, h_diag_blk, hinv, clip_ratios, n_clips, n, k, c0, g_idx, q_rp, scales_rp, dq_rp, err_blk);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void rtn_int4_baseline_kernel(const float* __restrict__ res_rp, float* __restrict__ dq_rp, int n, int k,
                                         int group_size, float clip_w) {
  const int row = blockIdx.x;
  const int ng = k / group_size;
  for (int g = threadIdx.x; g < ng; g += blockDim.x) {
    const int c0 = g * group_size;
    float pmax = 0.0f, nmax = 0.0f;
    for (int j = 0; j < group_size; ++j) {
      const float v = res_rp[std::size_t(row) * k + c0 + j];
      pmax = fmaxf(pmax, v);
      nmax = fmaxf(nmax, -v);
    }
    const __half sh = __float2half_rn(fminf(fmaxf(fmaxf(pmax / 7.0f, nmax / 8.0f) * clip_w, 1e-7f), 65504.0f));
    const float sf = __half2float(sh);
    const float inv_s = 1.0f / sf;
    for (int j = 0; j < group_size; ++j) {
      const float v = res_rp[std::size_t(row) * k + c0 + j];
      dq_rp[std::size_t(row) * k + c0 + j] = fminf(fmaxf(rintf(v * inv_s), -8.0f), 7.0f) * sf;
    }
  }
}

__global__ void amax_f32_kernel(const float* __restrict__ x, std::size_t count, float* __restrict__ out) {
  __shared__ float sh[k_threads];
  float mx = 0.0f;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    mx = fmaxf(mx, fabsf(x[i]));
  }
  sh[threadIdx.x] = mx;
  __syncthreads();
  for (int s = k_threads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    auto* addr = reinterpret_cast<unsigned int*>(out);
    unsigned int old = *addr, assumed;
    do {
      assumed = old;
      if (__uint_as_float(assumed) >= sh[0]) break;
      old = atomicCAS(addr, assumed, __float_as_uint(sh[0]));
    } while (assumed != old);
  }
}

__global__ void __launch_bounds__(128)
    gptq_block16_nvfp4_schur_kernel(const float* __restrict__ w_mat, const float* __restrict__ hinv, int n, int k,
                                    int c0, int err_stride, int err_col, float s2, std::uint8_t* __restrict__ q_rp,
                                    std::uint8_t* __restrict__ sf_rp, float* __restrict__ dq_rp,
                                    float* __restrict__ err_mb, int* __restrict__ saturated) {
  // SMEM row buffers prevent dynamic-index local memory spills across the 16-col Schur replay loop (0 spills).
  __shared__ float sh_hinv[16][17];
  __shared__ float sh_inv_d[16];
  __shared__ float sh_w[128][17];
  __shared__ float sh_tmp[128][17];

  const int tid = threadIdx.x;
  if (tid < 16) {
    for (int j = 0; j < 16; ++j) sh_hinv[tid][j] = hinv[std::size_t(c0 + tid) * k + (c0 + j)];
    sh_inv_d[tid] = 1.0f / sh_hinv[tid][tid];
  }
  __syncthreads();

  const int row = blockIdx.x * 128 + tid;
  if (row >= n) return;

  float blk_max = 0.0f;
  for (int j = 0; j < 16; ++j) {
    const float v = w_mat[std::size_t(row) * k + c0 + j];
    sh_w[tid][j] = v;
    blk_max = fmaxf(blk_max, fabsf(v));
  }

  std::uint8_t best_sf = 0u;
  if (blk_max > 0.0f) {
    const std::uint8_t sf6 = nvfp4::encode_ue4m3(blk_max / (6.0f * s2));
    const std::uint8_t sf4 = nvfp4::encode_ue4m3(blk_max / (4.0f * s2));
    const int lo = max(1, int(sf6) - 18);
    const int hi = min(0x7E, int(sf6) + 2);
    const int n_range = hi - lo + 1;
    const int n_cands = n_range + (int(sf4) > hi ? 1 : 0);
    float best_err = 3.4e38f;
    best_sf = sf6;
    for (int ci = 0; ci < n_cands; ++ci) {
      const std::uint8_t sf = static_cast<std::uint8_t>(ci < n_range ? (lo + ci) : int(sf4));
      const float eff = nvfp4::decode_ue4m3(sf) * s2;
      const float inv_eff = eff > 0.0f ? (1.0f / eff) : 0.0f;
      for (int j = 0; j < 16; ++j) sh_tmp[tid][j] = sh_w[tid][j];
      float schur_err = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float wj = sh_tmp[tid][j];
        const float qj = nvfp4::decode_e2m1(nvfp4::encode_e2m1(wj * inv_eff)) * eff;
        const float ej = (wj - qj) * sh_inv_d[j];
        schur_err += ej * ej;
        for (int p = j + 1; p < 16; ++p) sh_tmp[tid][p] -= ej * sh_hinv[j][p];
      }
      if (schur_err < best_err) {
        best_err = schur_err;
        best_sf = sf;
      }
    }
    if (best_sf == 0x7Eu && blk_max > 6.0f * nvfp4::k_ue4m3_max * s2 * 1.01f) atomicOr(saturated, 1);
  }

  const float eff = nvfp4::decode_ue4m3(best_sf) * s2;
  const float inv_eff = eff > 0.0f ? (1.0f / eff) : 0.0f;
  for (int j = 0; j < 16; ++j) sh_tmp[tid][j] = sh_w[tid][j];
  std::uint32_t pk0 = 0u, pk1 = 0u;
  for (int j = 0; j < 16; ++j) {
    const float wj = sh_tmp[tid][j];
    const std::uint8_t code = nvfp4::encode_e2m1(wj * inv_eff);
    const float qj = nvfp4::decode_e2m1(code) * eff;
    const float ej = (wj - qj) * sh_inv_d[j];
    dq_rp[std::size_t(row) * k + c0 + j] = qj;
    err_mb[std::size_t(row) * err_stride + err_col + j] = ej;
    for (int p = j + 1; p < 16; ++p) sh_tmp[tid][p] -= ej * sh_hinv[j][p];
    if (j < 8) pk0 |= (std::uint32_t(code) << (4 * j));
    else pk1 |= (std::uint32_t(code) << (4 * (j - 8)));
  }
  *reinterpret_cast<uint2*>(q_rp + std::size_t(row) * (k / 2) + c0 / 2) = make_uint2(pk0, pk1);
  sf_rp[std::size_t(row) * (k / 16) + c0 / 16] = best_sf;
}

__global__ void rtn_nvfp4_4over6_kernel(const float* __restrict__ w_mat, float* __restrict__ dq_out, int n, int k,
                                        float s2) {
  const int blk_global = blockIdx.x * blockDim.x + threadIdx.x;
  const int nb = k / 16;
  if (blk_global >= n * nb) return;
  const int row = blk_global / nb;
  const int b = blk_global % nb;
  const int c0 = b * 16;
  float v[16];
  float blk_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    v[j] = w_mat[std::size_t(row) * k + c0 + j];
    blk_max = fmaxf(blk_max, fabsf(v[j]));
  }
  const std::uint8_t sf = nvfp4::choose_sf_4over6(v, blk_max, s2);
  const float eff = nvfp4::decode_ue4m3(sf) * s2;
  const float inv_eff = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    dq_out[std::size_t(row) * k + c0 + j] = nvfp4::decode_e2m1(nvfp4::encode_e2m1(v[j] * inv_eff)) * eff;
  }
}

__global__ void bf16_to_f32_div_smooth_kernel(const __nv_bfloat16* __restrict__ x_bf16,
                                              const __nv_bfloat16* __restrict__ smooth_bf16, float* __restrict__ dst,
                                              int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int c = static_cast<int>(idx % std::size_t(cols));
  dst[idx] = __bfloat162float(x_bf16[idx]) / __bfloat162float(smooth_bf16[c]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = __bfloat162float(src[idx]);
}

__global__ void quant_dequant_act_int_kernel(float* __restrict__ x_rot, int rows, int cols, int group_size,
                                             bool is_s8) {
  const int row = blockIdx.x;
  const int ng = cols / group_size;
  for (int g = threadIdx.x; g < ng; g += blockDim.x) {
    const int c0 = g * group_size;
    float amax = 0.0f, pmax = 0.0f, nmax = 0.0f;
    for (int j = 0; j < group_size; ++j) {
      const float v = x_rot[std::size_t(row) * cols + c0 + j];
      amax = fmaxf(amax, fabsf(v));
      pmax = fmaxf(pmax, v);
      nmax = fmaxf(nmax, -v);
    }
    const float q_lo = is_s8 ? -127.0f : -8.0f;
    const float q_hi = is_s8 ? 127.0f : 7.0f;
    const float s_raw = is_s8 ? (amax / 127.0f) : fmaxf(pmax / 7.0f, nmax / 8.0f);
    const __half sh = __float2half_rn(fminf(fmaxf(s_raw, 1e-7f), 65504.0f));
    const float sf = __half2float(sh);
    const float inv_s = 1.0f / sf;
    for (int j = 0; j < group_size; ++j) {
      const float v = x_rot[std::size_t(row) * cols + c0 + j];
      x_rot[std::size_t(row) * cols + c0 + j] = fminf(fmaxf(rintf(v * inv_s), q_lo), q_hi) * sf;
    }
  }
}

__global__ void quant_dequant_act_nvfp4_kernel(float* __restrict__ x, int rows, int cols) {
  const int row = blockIdx.x;
  __shared__ float sh_max[k_threads];
  float rmax = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) rmax = fmaxf(rmax, fabsf(x[std::size_t(row) * cols + c]));
  sh_max[threadIdx.x] = rmax;
  __syncthreads();
  for (int s = k_threads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh_max[threadIdx.x] = fmaxf(sh_max[threadIdx.x], sh_max[threadIdx.x + s]);
    __syncthreads();
  }
  const float s2 = nvfp4::global_scale_from_amax(sh_max[0]);
  const int nb = cols / 16;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = x[std::size_t(row) * cols + b * 16 + j];
      bmax = fmaxf(bmax, fabsf(v[j]));
    }
    const std::uint8_t sf = nvfp4::choose_sf_4over6(v, bmax, s2);
    const float eff = nvfp4::decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      x[std::size_t(row) * cols + b * 16 + j] = nvfp4::decode_e2m1(nvfp4::encode_e2m1(v[j] * inv)) * eff;
    }
  }
}

__global__ void quant_dequant_act_mxfp8_kernel(float* __restrict__ x, int rows, int cols) {
  const int row = blockIdx.x;
  const int nb = cols / 32;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    float bmax = 0.0f;
    for (int j = 0; j < 32; ++j) bmax = fmaxf(bmax, fabsf(x[std::size_t(row) * cols + b * 32 + j]));
    if (!(bmax > 0.0f)) continue;
    const std::uint8_t sf = nvfp4::encode_ue8m0_ceil(fmaxf(bmax * (1.0f / nvfp4::k_ue4m3_max), 1.17549435e-38f));
    const float scale = nvfp4::decode_ue8m0(sf);
    const float inv = 1.0f / scale;
    for (int j = 0; j < 32; ++j) {
      const float v = x[std::size_t(row) * cols + b * 32 + j];
      x[std::size_t(row) * cols + b * 32 + j] = nvfp4::decode_e4m3(nvfp4::encode_e4m3(v * inv)) * scale;
    }
  }
}

void f16_gemm_f32_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const __half* a, int lda,
                     const __half* b, int ldb, float beta, float* c, int ldc, void* ws, std::size_t ws_bytes,
                     cudaStream_t stream) {
  dense_gemm(DenseGemm{.w = b,
                       .x = a,
                       .y = c,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = CUDA_R_16F,
                       .cd_type = CUDA_R_32F,
                       .compute = CUBLAS_COMPUTE_32F,
                       .ldx = lda,
                       .ldy = ldc,
                       .alpha = alpha,
                       .beta = beta,
                       .workspace = ws,
                       .workspace_bytes = ws_bytes,
                       .ldw = ldb,
                       .trans_w = trans_b,
                       .trans_x = trans_a},
             stream);
}

template <class T, bool NormalizeByDiagMean>
const T* build_hessian_matrix(const double* h_dev, const __nv_bfloat16* d_smooth_bf16, const double* d_diag_mean, T* h0,
                              T* h1, T* d_diag_tmp, float* d_h_diag, int* d_perm, int* d_inv_perm, int k, int grp,
                              double damping, bool hadamard, bool group_actorder, cudaStream_t stream) {
  smooth_damp_hessian_f64_kernel<T, NormalizeByDiagMean><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0,
                                                           stream>>>(h_dev, d_smooth_bf16, h0, k, damping, d_diag_mean);
  if (hadamard) {
    launch_hadamard_rows<T>(h0, k, k, grp, stream);
    const dim3 tblk(16, 16), tgrd(div_up(k, 16), div_up(k, 16));
    transpose_kernel<T><<<tgrd, tblk, 0, stream>>>(h0, h1, k, k);
    launch_hadamard_rows<T>(h1, k, k, grp, stream);
    transpose_kernel<T><<<tgrd, tblk, 0, stream>>>(h1, h0, k, k);
  }
  const T* h_use = h0;
  if (group_actorder) {
    extract_diag_kernel<T, T><<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(h0, d_diag_tmp, k);
    CUDA_CHECK(cudaGetLastError());
    const int ng = k / grp;
    std::vector<int> h_perm(static_cast<std::size_t>(ng)), h_inv_perm(static_cast<std::size_t>(ng));
    std::iota(h_perm.begin(), h_perm.end(), 0);
    std::vector<T> h_diag(static_cast<std::size_t>(k));
    CUDA_CHECK(cudaMemcpyAsync(h_diag.data(), d_diag_tmp, h_diag.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::vector<double> grp_e(std::size_t(ng), 0.0);
    for (int g = 0; g < ng; ++g)
      for (int j = 0; j < grp; ++j) grp_e[g] += static_cast<double>(h_diag[std::size_t(g) * grp + j]);
    std::stable_sort(h_perm.begin(), h_perm.end(), [&](int a, int b) { return grp_e[a] > grp_e[b]; });
    for (int g = 0; g < ng; ++g) h_inv_perm[h_perm[g]] = g;
    CUDA_CHECK(cudaMemcpyAsync(d_perm, h_perm.data(), h_perm.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv_perm, h_inv_perm.data(), h_inv_perm.size() * sizeof(int), cudaMemcpyHostToDevice,
                               stream));
    permute_sym_groups_kernel<T><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
        h0, h1, d_perm, k, grp);
    h_use = h1;
  }
  extract_diag_kernel<T, float><<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(h_use, d_h_diag, k);
  CUDA_CHECK(cudaGetLastError());
  return h_use;
}

}

Engine::Engine(int max_n, int max_k, int max_rank)
    : max_n_(max_n),
      max_k_(max_k),
      max_rank_(max_rank),
      max_q_(std::min(max_rank + 32, std::min(max_n, max_k))),
      blas_ws_bytes_(k_blas_ws_bytes) {
  TELA_CHECK(max_n_ > 0 && max_k_ > 0 && max_rank_ > 0, "hessian_gptq::Engine: dimensions must be positive");

  const int max_nk = std::max(max_n_, max_k_);
  const std::size_t max_w_elems = std::size_t(max_n_) * max_k_;

  auto layout = [&](Bump& b) {
    d_u_f32_ = b.alloc<float>(std::size_t(max_k_) * max_k_);
    d_hinv_f32_ = b.alloc<float>(std::size_t(max_k_) * max_k_);
    d_h_diag_ = b.alloc<float>(std::size_t(max_k_));
    d_w_rms_ = b.alloc<float>(std::size_t(max_k_));
    d_clip_ratios_ = b.alloc<float>(std::size_t(k_max_clip_ratios));
    d_perm_ = b.alloc<int>(std::size_t(max_k_ / 16 + 1));
    d_inv_perm_ = b.alloc<int>(std::size_t(max_k_ / 16 + 1));
    d_smooth_bf16_ = b.alloc<__nv_bfloat16>(std::size_t(max_k_));
    d_failed_ = b.alloc<int>(4);
    d_scalar_f64_ = b.alloc<double>(4);
    d_blas_ws_ = b.alloc<std::byte>(blas_ws_bytes_);

    Bump phase1 = b.fork();
    d_mat0_f64_ = phase1.alloc<double>(std::size_t(max_k_) * max_k_);
    d_mat1_f64_ = phase1.alloc<double>(std::size_t(max_k_) * max_k_);
    d_panel_f64_ = phase1.alloc<double>(std::size_t(k_chol_block) * max_k_);
    d_scale_a_ = phase1.alloc<double>(std::size_t(max_k_));
    d_scale_b_ = phase1.alloc<double>(std::size_t(max_k_));
    d_slices_a_ = phase1.alloc<__half>(std::size_t(k_ozaki_slices) * max_k_ * k_ozaki_k_chunk);
    d_slices_b_ = phase1.alloc<__half>(std::size_t(k_ozaki_slices) * max_k_ * k_ozaki_k_chunk);
    d_tile_f32_ = phase1.alloc<float>(std::size_t(k_ozaki_tile) * k_ozaki_tile);
    d_tile_f64_ = phase1.alloc<double>(std::size_t(k_ozaki_tile) * k_ozaki_tile);

    Bump phase2 = b.fork();
    d_w_rp_ = phase2.alloc<float>(max_w_elems);
    d_res_rp_ = phase2.alloc<float>(max_w_elems);
    d_dq_rp_ = phase2.alloc<float>(max_w_elems);
    d_err_blk_ = phase2.alloc<float>(std::size_t(max_n_) * 256);
    d_svd_r_ = phase2.alloc<float>(std::size_t(max_nk) * max_q_);
    d_svd_y_ = phase2.alloc<float>(std::size_t(max_n_) * max_q_);
    d_svd_q_ = phase2.alloc<float>(std::size_t(max_n_) * max_q_);
    d_svd_z_ = phase2.alloc<float>(std::size_t(max_k_) * max_q_);
    d_svd_b_ = phase2.alloc<float>(std::size_t(max_q_) * max_k_);
    d_svd_tmp_ = phase2.alloc<float>(std::size_t(max_nk) * max_q_);
    d_svd_small_ = phase2.alloc<float>(std::size_t(max_q_ * max_q_ + 2 * max_q_ * max_rank_));
    d_up_f32_ = phase2.alloc<float>(std::size_t(max_n_) * max_rank_);
    d_dn_f32_ = phase2.alloc<float>(std::size_t(max_rank_) * max_k_);
    d_dn_rp_f32_ = phase2.alloc<float>(std::size_t(max_rank_) * max_k_);
    d_rnorm_ = phase2.alloc<float>(std::size_t(max_rank_));
    d_up_bf16_ = phase2.alloc<__nv_bfloat16>(std::size_t(max_n_) * max_rank_);
    d_dn_bf16_ = phase2.alloc<__nv_bfloat16>(std::size_t(max_rank_) * max_k_);
    d_q_rp_ = phase2.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 2));
    d_q_out_ = phase2.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 2));
    d_ws_rp_ = phase2.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64 + 1));
    d_ws_out_ = phase2.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64 + 1));
    d_sf_rp_ = phase2.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 16 + 1));
    d_sf_out_ = phase2.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 16 + 1));

    b.take_max(phase1);
    b.take_max(phase2);
  };

  Bump measure = Bump::measure();
  layout(measure);
  arena_.resize(measure.bytes());
  Bump bump = Bump::over(arena_.at(0), arena_.capacity());
  layout(bump);
}

void Engine::ozaki_syrk_sub_lower_f64(int m, int bs, double* a22_base, int ld_a, cudaStream_t stream) {
  const int bs_pad = round_up(bs, 8);
  const int row_stride = k_ozaki_chol_slices * bs_pad;
  const int je = ld_a - m;
  const int num_tiles = div_up(m, k_ozaki_tile);

  for (int ti = 0; ti < num_tiles; ++ti) {
    const int r0 = ti * k_ozaki_tile;
    const int rm = std::min(k_ozaki_tile, m - r0);
    for (int tj = 0; tj <= ti; ++tj) {
      const int c0 = tj * k_ozaki_tile;
      const int cm = std::min(k_ozaki_tile, m - c0);
      const std::size_t cnt = std::size_t(rm) * cm;
      for (int d = k_ozaki_chol_slices - 1; d >= 0; --d) {
        const int k_cat = (d + 1) * bs_pad;
        const __half* sp = d_slices_a_ + std::size_t(r0) * row_stride;
        const __half* sq =
            d_slices_b_ + std::size_t(c0) * row_stride + std::size_t(k_ozaki_chol_slices - 1 - d) * bs_pad;
        f16_gemm_f32_rm(false, true, rm, cm, k_cat, 1.0f, sp, row_stride, sq, row_stride, 0.0f, d_tile_f32_, cm,
                        d_blas_ws_, blas_ws_bytes_, stream);
        if (d > 0) {
          accum_tile_f64_kernel<<<blocks_for(cnt, k_threads), k_threads, 0, stream>>>(
              d_tile_f64_, d_tile_f32_, cnt, k_ozaki_inv_pow[d], d == k_ozaki_chol_slices - 1);
        } else if (ti > tj) {
          sub_tile_f64_kernel<false><<<blocks_for(cnt, k_threads), k_threads, 0, stream>>>(
              a22_base, d_tile_f64_, d_tile_f32_, d_scale_a_, ld_a, je, r0, c0, rm, cm);
        } else {
          sub_tile_f64_kernel<true><<<blocks_for(cnt, k_threads), k_threads, 0, stream>>>(
              a22_base, d_tile_f64_, d_tile_f32_, d_scale_a_, ld_a, je, r0, r0, rm, rm);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
}

void Engine::ozaki_gemm_f64(const double* a, int lda, const double* b, int ldb, double* c, int ldc, int m, int n, int k,
                            double alpha, double beta, bool a_upper_tri, bool b_upper_tri, cudaStream_t stream) {
  if (m == 0 || n == 0 || k == 0) return;
  if (beta != 1.0) {
    scale_c_f64_kernel<<<blocks_for(std::size_t(m) * n, k_threads), k_threads, 0, stream>>>(c, ldc, m, n, beta);
    CUDA_CHECK(cudaGetLastError());
  }

  for (int kb = 0; kb < k; kb += k_ozaki_k_chunk) {
    const int k_len = std::min(k_ozaki_k_chunk, k - kb);
    const int k_pad = round_up(k_len, 8);
    const int m_eff = a_upper_tri ? std::min(m, kb + k_len) : m;
    const int c_begin = b_upper_tri ? kb : 0;
    const int n_eff = n - c_begin;
    if (m_eff <= 0 || n_eff <= 0) continue;

    ozaki_split_rect_kernel<false><<<blocks_for(std::size_t(m_eff), k_threads), k_threads, 0, stream>>>(
        a + kb, std::size_t(lda), 1, d_slices_a_, d_scale_a_, m_eff, k_len, k_pad);
    ozaki_split_rect_kernel<true><<<blocks_for(std::size_t(n_eff), k_threads), k_threads, 0, stream>>>(
        b + std::size_t(kb) * ldb + c_begin, 1, std::size_t(ldb), d_slices_b_, d_scale_b_, n_eff, k_len, k_pad);
    CUDA_CHECK(cudaGetLastError());

    const int row_stride = k_ozaki_slices * k_pad;
    for (int r0 = 0; r0 < m_eff; r0 += k_ozaki_tile) {
      const int rm = std::min(k_ozaki_tile, m_eff - r0);
      for (int c_off = 0; c_off < n_eff; c_off += k_ozaki_tile) {
        const int cm = std::min(k_ozaki_tile, n_eff - c_off);
        const std::size_t cnt = std::size_t(rm) * cm;
        for (int d = k_ozaki_slices - 1; d >= 0; --d) {
          const int k_cat = (d + 1) * k_pad;
          const __half* sp = d_slices_a_ + std::size_t(r0) * row_stride;
          const __half* sq =
              d_slices_b_ + std::size_t(c_off) * row_stride + std::size_t(k_ozaki_slices - 1 - d) * k_pad;
          f16_gemm_f32_rm(false, true, rm, cm, k_cat, 1.0f, sp, row_stride, sq, row_stride, 0.0f, d_tile_f32_, cm,
                          d_blas_ws_, blas_ws_bytes_, stream);
          if (d > 0) {
            accum_tile_f64_kernel<<<blocks_for(cnt, k_threads), k_threads, 0, stream>>>(
                d_tile_f64_, d_tile_f32_, cnt, k_ozaki_inv_pow[d], d == k_ozaki_slices - 1);
          } else {
            add_gemm_tile_f64_kernel<<<blocks_for(cnt, k_threads), k_threads, 0, stream>>>(
                c, ldc, d_tile_f64_, d_tile_f32_, d_scale_a_ + r0, d_scale_b_ + c_off, r0, c_begin + c_off, rm, cm,
                alpha);
          }
          CUDA_CHECK(cudaGetLastError());
        }
      }
    }
  }
}

CholeskyResult Engine::cholesky_lower_f64(const double* h_dev, double* l_dev, int k, double base_damping,
                                          cudaStream_t stream) {
  TELA_CHECK(h_dev && l_dev && k > 0 && k <= max_k_, "hessian_gptq::cholesky_lower_f64: invalid arguments");

  diag_mean_f64_kernel<<<1, k_threads, 0, stream>>>(h_dev, k, d_scalar_f64_);
  CUDA_CHECK(cudaGetLastError());

  static constexpr double k_retry_mult[8] = {1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0};
  static constexpr double k_zero_retry_damp[8] = {0.0, 1e-4, 1e-3, 1e-2, 5e-2, 2.5e-1, 1.0, 3.0};
  const double start_damp = (base_damping >= 0.0) ? base_damping : 0.01;

  for (int attempt = 0; attempt < 8; ++attempt) {
    const double damp = (start_damp == 0.0) ? k_zero_retry_damp[attempt] : (start_damp * k_retry_mult[attempt]);
    copy_add_diag_f64_kernel<<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
        h_dev, l_dev, k, damp, d_scalar_f64_);
    CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(int), stream));
    CUDA_CHECK(cudaGetLastError());

    for (int jb = 0; jb < k; jb += k_chol_block) {
      const int bs = std::min(k_chol_block, k - jb);
      const int je = jb + bs;
      chol_panel_kernel<double><<<1, k_threads, 0, stream>>>(l_dev, k, jb, bs, d_failed_);
      CUDA_CHECK(cudaGetLastError());

      if (je < k) {
        const int m = k - je;
        const int bs_pad = round_up(bs, 8);
        copy_panel_transpose_kernel<double><<<blocks_for(std::size_t(m) * bs, k_threads), k_threads, 0, stream>>>(
            l_dev, d_panel_f64_, k, je, jb, m, bs);
        trsm_panel_kernel<double><<<blocks_for(std::size_t(m), k_threads), k_threads, 0, stream>>>(
            l_dev, d_panel_f64_, k, jb, m, bs, d_failed_);
        write_panel_and_ozaki_split_kernel<<<blocks_for(std::size_t(m), k_threads), k_threads, 0, stream>>>(
            d_panel_f64_, l_dev, d_slices_a_, d_slices_b_, d_scale_a_, k, je, jb, m, bs, bs_pad);
        CUDA_CHECK(cudaGetLastError());
        ozaki_syrk_sub_lower_f64(m, bs, l_dev, k, stream);
      }
    }

    int h_failed = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_failed, d_failed_, sizeof(int), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    if (h_failed == 0) {
      zero_upper_strict_f64_kernel<<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(l_dev, k);
      CUDA_CHECK(cudaGetLastError());
      return CholeskyResult{.damping_used = damp};
    }
  }
  throw std::runtime_error("hessian_gptq::cholesky_lower_f64: matrix not SPD after damping retries");
}

CholeskyResult Engine::cholesky_upper_ul_f64(const double* h_dev, double* u_dev, int k, double base_damping,
                                             cudaStream_t stream) {
  TELA_CHECK(h_dev && u_dev && k > 0 && k <= max_k_, "hessian_gptq::cholesky_upper_ul_f64: invalid arguments");
  double* rev_h = (h_dev == d_mat0_f64_) ? d_mat1_f64_ : d_mat0_f64_;
  double* l_rev = (rev_h == d_mat1_f64_) ? d_mat0_f64_ : d_mat1_f64_;
  reverse_sym_kernel<double><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(h_dev, rev_h, k);
  CUDA_CHECK(cudaGetLastError());
  const CholeskyResult res = cholesky_lower_f64(rev_h, l_rev, k, base_damping, stream);
  if (u_dev == l_rev) {
    lower_to_rev_upper_kernel<double><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
        l_rev, rev_h, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(u_dev, rev_h, std::size_t(k) * k * sizeof(double), cudaMemcpyDeviceToDevice, stream));
  } else {
    lower_to_rev_upper_kernel<double><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
        l_rev, u_dev, k);
    CUDA_CHECK(cudaGetLastError());
  }
  return res;
}

void Engine::trtri_upper_f64(double* u_inout, int k, cudaStream_t stream) {
  TELA_CHECK(u_inout && k > 0 && k <= max_k_, "hessian_gptq::trtri_upper_f64: invalid arguments");
  const int diag_blocks = div_up(k, k_chol_block);
  trtri_diag_blocks_upper_kernel<double><<<diag_blocks, k_chol_block, 0, stream>>>(u_inout, k);
  CUDA_CHECK(cudaGetLastError());

  double* scratch_t = (u_inout == d_mat0_f64_) ? d_mat1_f64_ : d_mat0_f64_;
  for (int s = k_chol_block; s < k; s *= 2) {
    for (int b0 = 0; b0 + s < k; b0 += 2 * s) {
      const int m = s;
      const int n = std::min(s, k - (b0 + s));
      const double* u00 = u_inout + std::size_t(b0) * k + b0;
      double* u01 = u_inout + std::size_t(b0) * k + (b0 + s);
      const double* u11 = u_inout + std::size_t(b0 + s) * k + (b0 + s);
      ozaki_gemm_f64(u00, k, u01, k, scratch_t, n, m, n, m, 1.0, 0.0, true, false, stream);
      ozaki_gemm_f64(scratch_t, n, u11, k, u01, k, m, n, n, -1.0, 0.0, false, true, stream);
    }
  }
}

bool Engine::factor_ul_inv_f32(const float* h_damped_f32, float* u_out_f32, float* uinv_out_f32, int k,
                               cudaStream_t stream) {
  const std::size_t kk = std::size_t(k) * k;
  reverse_sym_kernel<float><<<blocks_for(kk, k_threads), k_threads, 0, stream>>>(h_damped_f32, uinv_out_f32, k);
  CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(int), stream));
  CUDA_CHECK(cudaGetLastError());

  auto* p_t = reinterpret_cast<float*>(d_panel_f64_);
  for (int jb = 0; jb < k; jb += k_chol_block) {
    const int bs = std::min(k_chol_block, k - jb);
    const int je = jb + bs;
    chol_panel_kernel<float><<<1, k_threads, 0, stream>>>(uinv_out_f32, k, jb, bs, d_failed_);
    CUDA_CHECK(cudaGetLastError());
    if (je < k) {
      const int m = k - je;
      copy_panel_transpose_kernel<float><<<blocks_for(std::size_t(m) * bs, k_threads), k_threads, 0, stream>>>(
          uinv_out_f32, p_t, k, je, jb, m, bs);
      trsm_panel_kernel<float><<<blocks_for(std::size_t(m), k_threads), k_threads, 0, stream>>>(
          uinv_out_f32, p_t, k, jb, m, bs, d_failed_);
      write_panel_f32_kernel<<<blocks_for(std::size_t(m) * bs, k_threads), k_threads, 0, stream>>>(
          p_t, uinv_out_f32, k, je, jb, m, bs);
      CUDA_CHECK(cudaGetLastError());
      const float* l21 = uinv_out_f32 + std::size_t(je) * k + jb;
      float* a22 = uinv_out_f32 + std::size_t(je) * k + je;
      sgemm_rm(false, true, m, m, bs, -1.0f, l21, k, l21, k, 1.0f, a22, k, false, d_blas_ws_, blas_ws_bytes_, stream);
    }
  }

  int h_failed = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h_failed, d_failed_, sizeof(int), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  if (h_failed != 0) return false;

  lower_to_rev_upper_kernel<float><<<blocks_for(kk, k_threads), k_threads, 0, stream>>>(uinv_out_f32, u_out_f32, k);
  CUDA_CHECK(cudaMemcpyAsync(uinv_out_f32, u_out_f32, kk * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  trtri_diag_blocks_upper_kernel<float><<<div_up(k, k_chol_block), k_chol_block, 0, stream>>>(uinv_out_f32, k);
  CUDA_CHECK(cudaGetLastError());

  auto* scratch = reinterpret_cast<float*>(d_mat1_f64_);
  for (int s = k_chol_block; s < k; s *= 2) {
    for (int b0 = 0; b0 + s < k; b0 += 2 * s) {
      const int m = s;
      const int n = std::min(s, k - (b0 + s));
      const float* u00 = uinv_out_f32 + std::size_t(b0) * k + b0;
      float* u01 = uinv_out_f32 + std::size_t(b0) * k + (b0 + s);
      const float* u11 = uinv_out_f32 + std::size_t(b0 + s) * k + (b0 + s);
      sgemm_rm(false, false, m, n, m, 1.0f, u00, k, u01, k, 0.0f, scratch, n, false, d_blas_ws_, blas_ws_bytes_, stream);
      sgemm_rm(false, false, m, n, n, -1.0f, scratch, n, u11, k, 0.0f, u01, k, false, d_blas_ws_, blas_ws_bytes_, stream);
    }
  }
  return true;
}

double Engine::residual_cholesky_lower_f64(const double* h_damped_dev, const double* l_dev, int k,
                                           cudaStream_t stream) {
  TELA_CHECK(l_dev != d_mat0_f64_ && l_dev != d_mat1_f64_,
           "hessian_gptq::residual_cholesky_lower_f64: l_dev must not alias internal scratch");
  const dim3 blk(16, 16);
  const dim3 grd(div_up(k, 16), div_up(k, 16));
  transpose_kernel<double><<<grd, blk, 0, stream>>>(l_dev, d_mat0_f64_, k, k);
  CUDA_CHECK(cudaGetLastError());
  ozaki_gemm_f64(l_dev, k, d_mat0_f64_, k, d_mat1_f64_, k, k, k, k, 1.0, 0.0, false, true, stream);
  const int red_blocks = std::min(1024, static_cast<int>(blocks_for(std::size_t(k) * k, k_threads)));
  CUDA_CHECK(cudaMemsetAsync(d_scalar_f64_, 0, 2 * sizeof(double), stream));
  frob_diff_sq_kernel<double><<<red_blocks, k_threads, 0, stream>>>(d_mat1_f64_, h_damped_dev, std::size_t(k) * k,
                                                                    d_scalar_f64_);
  frob_norm_sq_kernel<double><<<red_blocks, k_threads, 0, stream>>>(h_damped_dev, std::size_t(k) * k, d_scalar_f64_ + 1);
  CUDA_CHECK(cudaGetLastError());
  double h_vals[2] = {0.0, 0.0};
  CUDA_CHECK(cudaMemcpyAsync(h_vals, d_scalar_f64_, sizeof(h_vals), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return std::sqrt(h_vals[0]) / std::max(std::sqrt(h_vals[1]), 1e-30);
}

void Engine::run_hsvd_rp(const float* target_rp, const float* u_r_f32, const float* hinv_f32, int n, int k, int rank,
                         int group_size, const int* group_inv_perm_dev, bool use_hadamard, __nv_bfloat16* up_bf16,
                         __nv_bfloat16* dn_bf16, float* up_f32, float* dn_rp_f32, int niter, int oversample,
                         std::uint64_t seed, cudaStream_t stream) {
  const int q = std::min(rank + oversample, std::min(n, k));

  const std::size_t omega_cnt = std::size_t(k) * q;
  calib::fill_gaussian_f32_kernel<<<blocks_for((omega_cnt + 1) / 2, k_threads), k_threads, 0, stream>>>(
      d_svd_r_, omega_cnt, 0x9e3779b97f4a7c15ull * (seed + 1));
  CUDA_CHECK(cudaGetLastError());

  calib::SvdBuffers svd{.d_r = d_svd_r_,
                        .d_y = d_svd_y_,
                        .d_q = d_svd_q_,
                        .d_z = d_svd_z_,
                        .d_b = d_svd_b_,
                        .d_gram = d_svd_small_,
                        .d_u_sc = d_svd_small_ + std::size_t(q) * q,
                        .d_v_sc = d_svd_small_ + std::size_t(q) * q + std::size_t(q) * rank,
                        .d_blas_ws = d_blas_ws_,
                        .blas_ws_bytes = blas_ws_bytes_};
  constexpr calib::SvdOptions k_opt{.try_cholesky = true,
                                    .chol_rel_cutoff = 1e-11,
                                    .jacobi_sweeps = 25,
                                    .extra_reorth = false,
                                    .factor_tf32 = true};
  calib::randomized_svd_op_f32(
      n, k, rank, q, niter, svd, k_opt, up_f32, d_svd_tmp_,
      [&](const float* x, float* y) {
        sgemm_rm(false, false, k, q, k, 1.0f, u_r_f32, k, x, q, 0.0f, d_svd_tmp_, q, true, d_blas_ws_, blas_ws_bytes_,
                 stream);
        sgemm_rm(false, false, n, q, k, 1.0f, target_rp, k, d_svd_tmp_, q, 0.0f, y, q, true, d_blas_ws_, blas_ws_bytes_,
                 stream);
      },
      [&](const float* q_mat, float* z) {
        sgemm_rm(true, false, k, q, n, 1.0f, target_rp, k, q_mat, q, 0.0f, d_svd_tmp_, q, true, d_blas_ws_,
                 blas_ws_bytes_, stream);
        sgemm_rm(true, false, k, q, k, 1.0f, u_r_f32, k, d_svd_tmp_, q, 0.0f, z, q, true, d_blas_ws_, blas_ws_bytes_,
                 stream);
      },
      [&](const float* q_mat, float* b_out) {
        sgemm_rm(true, false, q, k, n, 1.0f, q_mat, q, target_rp, k, 0.0f, d_svd_tmp_, k, true, d_blas_ws_,
                 blas_ws_bytes_, stream);
        sgemm_rm(false, false, q, k, k, 1.0f, d_svd_tmp_, k, u_r_f32, k, 0.0f, b_out, k, true, d_blas_ws_,
                 blas_ws_bytes_, stream);
      },
      stream);

  sgemm_rm(false, false, rank, k, k, 1.0f, d_svd_tmp_, k, hinv_f32, k, 0.0f, dn_rp_f32, k, true, d_blas_ws_,
           blas_ws_bytes_, stream);

  if (group_inv_perm_dev) {
    permute_col_groups_kernel<float><<<blocks_for(std::size_t(rank) * k, k_threads), k_threads, 0, stream>>>(
        dn_rp_f32, d_dn_f32_, group_inv_perm_dev, rank, k, group_size);
    CUDA_CHECK(cudaGetLastError());
  } else {
    CUDA_CHECK(cudaMemcpyAsync(d_dn_f32_, dn_rp_f32, std::size_t(rank) * k * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
  }
  if (use_hadamard) launch_hadamard_rows<float>(d_dn_f32_, rank, k, group_size, stream);

  calib::balance_bf16_factors<true>(up_f32, d_dn_f32_, d_rnorm_, up_bf16, dn_bf16, n, k, rank, true, stream);

  if (use_hadamard) launch_hadamard_rows<float>(d_dn_f32_, rank, k, group_size, stream);
  if (group_inv_perm_dev) {
    permute_col_groups_kernel<float><<<blocks_for(std::size_t(rank) * k, k_threads), k_threads, 0, stream>>>(
        d_dn_f32_, dn_rp_f32, d_perm_, rank, k, group_size);
    CUDA_CHECK(cudaGetLastError());
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dn_rp_f32, d_dn_f32_, std::size_t(rank) * k * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
  }
}

double Engine::eval_hessian_rel_err_rp(const float* diff_rp, const float* u_r_f32, int n, int k, double ref_norm,
                                       cudaStream_t stream) {
  sgemm_rm(false, false, n, k, k, 1.0f, diff_rp, k, u_r_f32, k, 0.0f, d_res_rp_, k, true, d_blas_ws_, blas_ws_bytes_,
           stream);
  const int red_blocks = std::min(1024, static_cast<int>(blocks_for(std::size_t(n) * k, k_threads)));
  CUDA_CHECK(cudaMemsetAsync(d_scalar_f64_, 0, sizeof(double), stream));
  frob_norm_sq_kernel<float><<<red_blocks, k_threads, 0, stream>>>(d_res_rp_, std::size_t(n) * k, d_scalar_f64_);
  CUDA_CHECK(cudaGetLastError());
  double sq = 0.0;
  CUDA_CHECK(cudaMemcpyAsync(&sq, d_scalar_f64_, sizeof(double), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return std::sqrt(sq) / std::max(ref_norm, 1e-12);
}

bool Engine::prepare_hessian_and_w(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev, int n,
                                   int k, int grp, double damping, float smooth_alpha, float smooth_min,
                                   float smooth_max, bool use_smooth, bool hadamard, bool group_actorder,
                                   cudaStream_t stream) {
  auto* h0_f32 = reinterpret_cast<float*>(d_mat0_f64_);
  auto* h1_f32 = reinterpret_cast<float*>(d_mat1_f64_);
  if (use_smooth) {
    calib::col_rms_f32_kernel<<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(w_dev, d_w_rms_, n, k);
    geom_mean_xw_kernel<<<1, k_threads, 0, stream>>>(x_rms_dev, d_w_rms_, k, d_scalar_f64_ + 2);
  }
  build_smooth_alpha_kernel<<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(
      x_rms_dev ? x_rms_dev : d_smooth_bf16_, d_w_rms_, d_scalar_f64_ + 2, d_smooth_bf16_, k, smooth_alpha, smooth_min,
      smooth_max, use_smooth);
  diag_mean_smooth_f64_kernel<<<1, k_threads, 0, stream>>>(h_dev, d_smooth_bf16_, k, d_scalar_f64_);
  const float* h_use_f32 = build_hessian_matrix<float, false>(
      h_dev, d_smooth_bf16_, d_scalar_f64_, h0_f32, h1_f32, d_h_diag_, d_h_diag_, d_perm_, d_inv_perm_, k, grp,
      damping, hadamard, group_actorder, stream);

  bool used_fp64_fallback = false;
  if (!factor_ul_inv_f32(h_use_f32, d_u_f32_, d_hinv_f32_, k, stream)) {
    factor_from_h_f64(h_dev, k, grp, damping, hadamard, group_actorder, stream);
    used_fp64_fallback = true;
    perf::state().note("hessian_gptq_fp64_fallback", "fp32 Cholesky failed; rebuilt Hessian in fp64");
    static std::once_flag fp64_fallback_logged;
    std::call_once(fp64_fallback_logged, [] {
      log("[tela:perf]", "event=hessian_gptq_fp64_fallback reason=fp32_cholesky_failed impact=fp64_rebuild");
    });
  }

  smooth_copy_w_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
      w_dev, d_smooth_bf16_, d_res_rp_, n, k);
  if (hadamard) launch_hadamard_rows<float>(d_res_rp_, n, k, grp, stream);
  if (group_actorder) {
    permute_col_groups_kernel<float><<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
        d_res_rp_, d_w_rp_, d_perm_, n, k, grp);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(d_w_rp_, d_res_rp_, std::size_t(n) * k * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  CUDA_CHECK(cudaGetLastError());
  return used_fp64_fallback;
}

void Engine::factor_from_h_f64(const double* h_dev, int k, int grp, double damping, bool hadamard, bool group_actorder,
                               cudaStream_t stream) {
  const double* h_use = build_hessian_matrix<double, true>(
      h_dev, d_smooth_bf16_, d_scalar_f64_, d_mat0_f64_, d_mat1_f64_, d_scale_a_, d_h_diag_, d_perm_, d_inv_perm_, k,
      grp, damping, hadamard, group_actorder, stream);
  double* u_f64 = (h_use == d_mat0_f64_) ? d_mat1_f64_ : d_mat0_f64_;
  cholesky_upper_ul_f64(h_use, u_f64, k, 0.0, stream);
  cast_kernel<double, float><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
      u_f64, d_u_f32_, std::size_t(k) * k);
  trtri_upper_f64(u_f64, k, stream);
  cast_kernel<double, float><<<blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(
      u_f64, d_hinv_f32_, std::size_t(k) * k);
  CUDA_CHECK(cudaGetLastError());
}

double Engine::compute_ref_norm_rp(int n, int k, float* w_amax_out, cudaStream_t stream) {
  sgemm_rm(false, false, n, k, k, 1.0f, d_w_rp_, k, d_u_f32_, k, 0.0f, d_res_rp_, k, true, d_blas_ws_, blas_ws_bytes_,
           stream);
  const int red_blocks = std::min(1024, static_cast<int>(blocks_for(std::size_t(n) * k, k_threads)));
  CUDA_CHECK(cudaMemsetAsync(d_scalar_f64_, 0, sizeof(double), stream));
  frob_norm_sq_kernel<float><<<red_blocks, k_threads, 0, stream>>>(d_res_rp_, std::size_t(n) * k, d_scalar_f64_);
  if (w_amax_out) {
    CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(float), stream));
    amax_f32_kernel<<<red_blocks, k_threads, 0, stream>>>(d_w_rp_, std::size_t(n) * k,
                                                          reinterpret_cast<float*>(d_failed_));
  }
  CUDA_CHECK(cudaGetLastError());
  double ref_sq = 0.0;
  CUDA_CHECK(cudaMemcpyAsync(&ref_sq, d_scalar_f64_, sizeof(double), cudaMemcpyDeviceToHost, stream));
  if (w_amax_out) CUDA_CHECK(cudaMemcpyAsync(w_amax_out, d_failed_, sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return std::max(std::sqrt(ref_sq), 1e-12);
}

std::vector<__nv_bfloat16> Engine::download_smooth_scale(int k, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(k));
  CUDA_CHECK(cudaMemcpyAsync(out.data(), d_smooth_bf16_, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);
  return out;
}

Int4LayerOut Engine::calibrate_int4_layer(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev, int n,
                                          int k, const Int4Config& cfg, cudaStream_t stream) {
  TELA_CHECK(w_dev && x_rms_dev && h_dev && n > 0 && k > 0 && n <= max_n_ && k <= max_k_,
           "hessian_gptq::calibrate_int4_layer: invalid args");
  const int grp = cfg.group_size;
  TELA_CHECK(grp == 64 || grp == 128 || grp == 256, "hessian_gptq::calibrate_int4_layer: unsupported group_size");
  TELA_CHECK(k % grp == 0, "hessian_gptq::calibrate_int4_layer: k not divisible by group_size");
  TELA_CHECK(cfg.rank >= 0 && cfg.rank <= max_rank_, "hessian_gptq::calibrate_int4_layer: rank out of bounds");
  TELA_CHECK(!cfg.clip_ratios.empty() && static_cast<int>(cfg.clip_ratios.size()) <= k_max_clip_ratios,
           "hessian_gptq::calibrate_int4_layer: invalid clip_ratios");

  const int ng = k / grp;
  CUDA_CHECK(cudaMemcpyAsync(d_clip_ratios_, cfg.clip_ratios.data(), cfg.clip_ratios.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));

  const bool used_fp64_fallback =
      prepare_hessian_and_w(w_dev, x_rms_dev, h_dev, n, k, grp, cfg.damping, cfg.smooth_alpha, cfg.smooth_min,
                            cfg.smooth_max, true, true, cfg.group_actorder, stream);
  const double ref_norm = compute_ref_norm_rp(n, k, nullptr, stream);

  Int4LayerOut out;
  out.used_fp64_fallback = used_fp64_fallback;
  out.baseline_rtn_rel_err = -1.0;

  if (cfg.compute_baseline) {
    rtn_int4_baseline_kernel<<<n, std::min(ng, k_threads), 0, stream>>>(d_w_rp_, d_dq_rp_, n, k, grp, 0.90f);
    sub_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
        d_w_rp_, d_dq_rp_, d_dq_rp_, std::size_t(n) * k);
    CUDA_CHECK(cudaGetLastError());
    out.baseline_rtn_rel_err = eval_hessian_rel_err_rp(d_dq_rp_, d_u_f32_, n, k, ref_norm, stream);
  }

  const int* inv_perm_ptr = cfg.group_actorder ? d_inv_perm_ : nullptr;

  if (cfg.rank > 0) {
    run_hsvd_rp(d_w_rp_, d_u_f32_, d_hinv_f32_, n, k, cfg.rank, grp, inv_perm_ptr, true, d_up_bf16_, d_dn_bf16_,
                d_up_f32_, d_dn_rp_f32_, 3, 12, 0, stream);
  }

  double best_err = std::numeric_limits<double>::infinity();
  std::vector<std::uint8_t> best_q(std::size_t(n) * (k / 2));
  std::vector<__half> best_ws(std::size_t(n) * ng);
  std::vector<__nv_bfloat16> best_up(std::size_t(n) * cfg.rank);
  std::vector<__nv_bfloat16> best_dn(std::size_t(cfg.rank) * k);

  for (int it = 0; it < cfg.outer_iters; ++it) {
    CUDA_CHECK(cudaMemcpyAsync(d_res_rp_, d_w_rp_, std::size_t(n) * k * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (cfg.rank > 0) {
      sgemm_rm(false, false, n, k, cfg.rank, -1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_res_rp_, k, true,
               d_blas_ws_, blas_ws_bytes_, stream);
    }

    for (int g = 0; g < ng; ++g) {
      const int c0 = g * grp;
      const int c1 = c0 + grp;
      if (grp == 256)
        launch_gptq_group_int4<256>(d_res_rp_, d_h_diag_ + c0, d_hinv_f32_, d_clip_ratios_,
                                    static_cast<int>(cfg.clip_ratios.size()), n, k, c0, g, d_q_rp_, d_ws_rp_, d_dq_rp_,
                                    d_err_blk_, stream);
      else if (grp == 128)
        launch_gptq_group_int4<128>(d_res_rp_, d_h_diag_ + c0, d_hinv_f32_, d_clip_ratios_,
                                    static_cast<int>(cfg.clip_ratios.size()), n, k, c0, g, d_q_rp_, d_ws_rp_, d_dq_rp_,
                                    d_err_blk_, stream);
      else
        launch_gptq_group_int4<64>(d_res_rp_, d_h_diag_ + c0, d_hinv_f32_, d_clip_ratios_,
                                   static_cast<int>(cfg.clip_ratios.size()), n, k, c0, g, d_q_rp_, d_ws_rp_, d_dq_rp_,
                                   d_err_blk_, stream);
      if (c1 < k) {
        sgemm_rm(false, false, n, k - c1, grp, -1.0f, d_err_blk_, grp, d_hinv_f32_ + std::size_t(c0) * k + c1, k, 1.0f,
                 d_res_rp_ + c1, k, true, d_blas_ws_, blas_ws_bytes_, stream);
      }
    }

    sub_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
        d_w_rp_, d_dq_rp_, d_dq_rp_, std::size_t(n) * k);
    CUDA_CHECK(cudaGetLastError());

    if (cfg.rank > 0) {
      run_hsvd_rp(d_dq_rp_, d_u_f32_, d_hinv_f32_, n, k, cfg.rank, grp, inv_perm_ptr, true, d_up_bf16_, d_dn_bf16_,
                  d_up_f32_, d_dn_rp_f32_, 3, 12, std::uint64_t(it + 1), stream);
      sgemm_rm(false, false, n, k, cfg.rank, -1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_dq_rp_, k, true,
               d_blas_ws_, blas_ws_bytes_, stream);
    }

    const double err = eval_hessian_rel_err_rp(d_dq_rp_, d_u_f32_, n, k, ref_norm, stream);
    out.iter_rel_errs.push_back(err);

    if (err < best_err) {
      best_err = err;
      if (cfg.group_actorder) {
        permute_col_groups_kernel<std::uint8_t><<<blocks_for(std::size_t(n) * (k / 2), k_threads), k_threads, 0, stream>>>(
            d_q_rp_, d_q_out_, d_inv_perm_, n, k / 2, grp / 2);
        permute_scales_kernel<__half><<<blocks_for(std::size_t(n) * ng, k_threads), k_threads, 0, stream>>>(
            d_ws_rp_, d_ws_out_, d_inv_perm_, n, ng);
        CUDA_CHECK(cudaGetLastError());
      }
      const std::uint8_t* q_src = cfg.group_actorder ? d_q_out_ : d_q_rp_;
      const __half* ws_src = cfg.group_actorder ? d_ws_out_ : d_ws_rp_;
      CUDA_CHECK(cudaMemcpyAsync(best_q.data(), q_src, best_q.size(), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(best_ws.data(), ws_src, best_ws.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
      if (cfg.rank > 0) {
        CUDA_CHECK(cudaMemcpyAsync(best_up.data(), d_up_bf16_, best_up.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(best_dn.data(), d_dn_bf16_, best_dn.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
      }
      gpu::sync_download(stream);
    }
  }

  out.q_weight = std::move(best_q);
  out.w_scale = std::move(best_ws);
  out.lora_up = std::move(best_up);
  out.lora_down = std::move(best_dn);
  out.smooth_scale = download_smooth_scale(k, stream);
  out.final_rel_err = best_err;
  return out;
}

bool Engine::run_nvfp4_gptq_pass(int n, int k, int rank, float s2, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(d_res_rp_, d_w_rp_, std::size_t(n) * k * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  if (rank > 0) {
    sgemm_rm(false, false, n, k, rank, -1.0f, d_up_f32_, rank, d_dn_rp_f32_, k, 1.0f, d_res_rp_, k, true, d_blas_ws_,
             blas_ws_bytes_, stream);
  }
  CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(int), stream));

  constexpr int k_mb = 256;
  for (int mb = 0; mb < k; mb += k_mb) {
    const int mb_end = std::min(mb + k_mb, k);
    const int mb_len = mb_end - mb;
    for (int c0 = mb; c0 < mb_end; c0 += 16) {
      const int c1 = c0 + 16;
      gptq_block16_nvfp4_schur_kernel<<<div_up(n, 128), 128, 0, stream>>>(
          d_res_rp_, d_hinv_f32_, n, k, c0, mb_len, c0 - mb, s2, d_q_rp_, d_sf_rp_, d_dq_rp_, d_err_blk_, d_failed_);
      CUDA_CHECK(cudaGetLastError());
      if (c1 < mb_end) {
        sgemm_rm(false, false, n, mb_end - c1, 16, -1.0f, d_err_blk_ + (c0 - mb), mb_len,
                 d_hinv_f32_ + std::size_t(c0) * k + c1, k, 1.0f, d_res_rp_ + c1, k, true, d_blas_ws_, blas_ws_bytes_,
                 stream);
      }
    }
    if (mb_end < k) {
      sgemm_rm(false, false, n, k - mb_end, mb_len, -1.0f, d_err_blk_, mb_len,
               d_hinv_f32_ + std::size_t(mb) * k + mb_end, k, 1.0f, d_res_rp_ + mb_end, k, true, d_blas_ws_,
               blas_ws_bytes_, stream);
    }
  }

  int sat = 0;
  CUDA_CHECK(cudaMemcpyAsync(&sat, d_failed_, sizeof(int), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return sat != 0;
}

Nvfp4LayerOut Engine::calibrate_nvfp4_layer(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev,
                                            int n, int k, const Nvfp4Config& cfg, cudaStream_t stream) {
  TELA_CHECK(w_dev && h_dev && n > 0 && k > 0 && n <= max_n_ && k <= max_k_,
           "hessian_gptq::calibrate_nvfp4_layer: invalid args");
  TELA_CHECK(k % 16 == 0, "hessian_gptq::calibrate_nvfp4_layer: k not divisible by 16");
  TELA_CHECK(!cfg.use_smooth || x_rms_dev, "hessian_gptq::calibrate_nvfp4_layer: use_smooth requires x_rms_dev");

  const int nb = k / 16;
  const bool used_fp64_fallback =
      prepare_hessian_and_w(w_dev, x_rms_dev, h_dev, n, k, 16, cfg.damping, cfg.smooth_alpha, cfg.smooth_min,
                            cfg.smooth_max, cfg.use_smooth, cfg.hadamard16, cfg.group_actorder, stream);
  float w_amax = 0.0f;
  const double ref_norm = compute_ref_norm_rp(n, k, &w_amax, stream);

  Nvfp4LayerOut out;
  out.used_fp64_fallback = used_fp64_fallback;

  const float s2_rtn = nvfp4::global_scale_from_amax(w_amax);
  if (cfg.compute_baseline) {
    rtn_nvfp4_4over6_kernel<<<blocks_for(std::size_t(n) * nb, k_threads), k_threads, 0, stream>>>(
        d_w_rp_, d_dq_rp_, n, k, s2_rtn);
    sub_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
        d_w_rp_, d_dq_rp_, d_dq_rp_, std::size_t(n) * k);
    CUDA_CHECK(cudaGetLastError());
    out.baseline_rtn_rel_err = eval_hessian_rel_err_rp(d_dq_rp_, d_u_f32_, n, k, ref_norm, stream);
    out.baseline_sqnr_db = -20.0 * std::log10(std::max(out.baseline_rtn_rel_err, 1e-12));
  }

  const int* inv_perm_ptr = cfg.group_actorder ? d_inv_perm_ : nullptr;
  if (cfg.rank > 0) {
    run_hsvd_rp(d_w_rp_, d_u_f32_, d_hinv_f32_, n, k, cfg.rank, 16, inv_perm_ptr, cfg.hadamard16, d_up_bf16_,
                d_dn_bf16_, d_up_f32_, d_dn_rp_f32_, 4, 16, 0, stream);
  }

  double best_err = std::numeric_limits<double>::infinity();
  std::vector<std::uint8_t> best_q(std::size_t(n) * (k / 2));
  std::vector<std::uint8_t> best_sf(std::size_t(n) * nb);
  std::vector<__nv_bfloat16> best_up(std::size_t(n) * cfg.rank);
  std::vector<__nv_bfloat16> best_dn(std::size_t(cfg.rank) * k);
  float best_s2 = nvfp4::global_scale_from_amax(w_amax * cfg.global_scale_headroom);

  const int red_blocks = std::min(1024, static_cast<int>(blocks_for(std::size_t(n) * k, k_threads)));
  const int iters = std::max(cfg.outer_iters, 1);
  static constexpr std::array<float, 3> k_s2_mults = {0.92f, 1.05f, 1.00f};

  for (int it = 0; it < iters; ++it) {
    CUDA_CHECK(cudaMemcpyAsync(d_res_rp_, d_w_rp_, std::size_t(n) * k * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (cfg.rank > 0) {
      sgemm_rm(false, false, n, k, cfg.rank, -1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_res_rp_, k, true,
               d_blas_ws_, blas_ws_bytes_, stream);
    }
    CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(float), stream));
    amax_f32_kernel<<<red_blocks, k_threads, 0, stream>>>(d_res_rp_, std::size_t(n) * k,
                                                          reinterpret_cast<float*>(d_failed_));
    CUDA_CHECK(cudaGetLastError());
    float res_amax = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&res_amax, d_failed_, sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    const int n_mults = (res_amax > 0.0f) ? static_cast<int>(k_s2_mults.size()) : 1;
    float s2_best_it = nvfp4::global_scale_from_amax(res_amax);
    double best_cand_err = std::numeric_limits<double>::infinity();
    int best_ci = 0;
    for (int ci = 0; ci < n_mults; ++ci) {
      const float mult = (res_amax > 0.0f) ? k_s2_mults[std::size_t(ci)] : 1.0f;
      float s2_cand = nvfp4::global_scale_from_amax(res_amax * mult);
      const bool sat = run_nvfp4_gptq_pass(n, k, cfg.rank, s2_cand, stream);
      if (sat && mult >= 1.05f) {
        s2_cand *= 1.15f;
        (void)run_nvfp4_gptq_pass(n, k, cfg.rank, s2_cand, stream);
      }
      sub_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
          d_w_rp_, d_dq_rp_, d_dq_rp_, std::size_t(n) * k);
      CUDA_CHECK(cudaGetLastError());
      if (cfg.rank > 0) {
        sgemm_rm(false, false, n, k, cfg.rank, -1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_dq_rp_, k, true,
                 d_blas_ws_, blas_ws_bytes_, stream);
      }
      const double cand_err = eval_hessian_rel_err_rp(d_dq_rp_, d_u_f32_, n, k, ref_norm, stream);
      if (cand_err < best_cand_err) {
        best_cand_err = cand_err;
        s2_best_it = s2_cand;
        best_ci = ci;
      }
    }

    if (best_ci != n_mults - 1) {
      (void)run_nvfp4_gptq_pass(n, k, cfg.rank, s2_best_it, stream);
      if (cfg.rank > 0) {
        sub_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
            d_w_rp_, d_dq_rp_, d_dq_rp_, std::size_t(n) * k);
        CUDA_CHECK(cudaGetLastError());
      }
    } else if (cfg.rank > 0) {
      sgemm_rm(false, false, n, k, cfg.rank, 1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_dq_rp_, k, true,
               d_blas_ws_, blas_ws_bytes_, stream);
    }

    double err = best_cand_err;
    if (cfg.rank > 0) {
      run_hsvd_rp(d_dq_rp_, d_u_f32_, d_hinv_f32_, n, k, cfg.rank, 16, inv_perm_ptr, cfg.hadamard16, d_up_bf16_,
                  d_dn_bf16_, d_up_f32_, d_dn_rp_f32_, 4, 16, std::uint64_t(it + 1), stream);
      sgemm_rm(false, false, n, k, cfg.rank, -1.0f, d_up_f32_, cfg.rank, d_dn_rp_f32_, k, 1.0f, d_dq_rp_, k, true,
               d_blas_ws_, blas_ws_bytes_, stream);
      err = eval_hessian_rel_err_rp(d_dq_rp_, d_u_f32_, n, k, ref_norm, stream);
    }

    if (err < best_err) {
      best_err = err;
      best_s2 = s2_best_it;
      if (cfg.group_actorder) {
        permute_col_groups_kernel<std::uint8_t><<<blocks_for(std::size_t(n) * (k / 2), k_threads), k_threads, 0, stream>>>(
            d_q_rp_, d_q_out_, d_inv_perm_, n, k / 2, 8);
        permute_scales_kernel<std::uint8_t><<<blocks_for(std::size_t(n) * nb, k_threads), k_threads, 0, stream>>>(
            d_sf_rp_, d_sf_out_, d_inv_perm_, n, nb);
        CUDA_CHECK(cudaGetLastError());
      }
      const std::uint8_t* q_src = cfg.group_actorder ? d_q_out_ : d_q_rp_;
      const std::uint8_t* sf_src = cfg.group_actorder ? d_sf_out_ : d_sf_rp_;
      CUDA_CHECK(cudaMemcpyAsync(best_q.data(), q_src, best_q.size(), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(best_sf.data(), sf_src, best_sf.size(), cudaMemcpyDeviceToHost, stream));
      if (cfg.rank > 0) {
        CUDA_CHECK(cudaMemcpyAsync(best_up.data(), d_up_bf16_, best_up.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(best_dn.data(), d_dn_bf16_, best_dn.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
      }
      gpu::sync_download(stream);
    }
  }

  out.q_weight = std::move(best_q);
  out.block_scale = std::move(best_sf);
  out.lora_up = std::move(best_up);
  out.lora_down = std::move(best_dn);
  out.smooth_scale = download_smooth_scale(k, stream);
  out.global_scale = best_s2;
  out.final_rel_err = best_err;
  out.final_sqnr_db = -20.0 * std::log10(std::max(best_err, 1e-12));
  return out;
}

AlphaSearchResult Engine::search_smooth_alpha(const float* w_dev, const __nv_bfloat16* x_rms_dev,
                                              const __nv_bfloat16* x_cal_dev, int m_vid, int m_aud, float av_lambda,
                                              int n, int k, ActQuant act_quant, std::span<const float> alphas,
                                              float smooth_min, float smooth_max, cudaStream_t stream,
                                              bool hadamard16) {
  const int m_cal = m_vid + m_aud;
  TELA_CHECK(w_dev && x_rms_dev && x_cal_dev && m_vid > 0 && m_aud >= 0 && av_lambda >= 0.0f && n > 0 && k > 0 &&
                 !alphas.empty() && smooth_min > 0.0f && smooth_min <= smooth_max,
             "hessian_gptq::search_smooth_alpha: invalid args");
  TELA_CHECK(std::size_t(m_cal) * n <= std::size_t(max_n_) * max_k_ &&
                 std::size_t(m_cal) * k <= std::size_t(max_k_) * max_k_,
             "hessian_gptq::search_smooth_alpha: m_cal exceeds engine scratch");

  float* x_buf = d_u_f32_;
  float* y_ref = d_w_rp_;
  float* y_cur = d_res_rp_;
  float* w_q = d_dq_rp_;

  bf16_to_f32_kernel<<<blocks_for(std::size_t(m_cal) * k, k_threads), k_threads, 0, stream>>>(
      x_cal_dev, x_buf, std::size_t(m_cal) * k);
  sgemm_rm(false, true, m_cal, n, k, 1.0f, x_buf, k, w_dev, k, 0.0f, y_ref, n, false, d_blas_ws_, blas_ws_bytes_,
           stream);

  const std::size_t vid_elems = std::size_t(m_vid) * n;
  const std::size_t aud_elems = std::size_t(m_aud) * n;
  const int red_vid = std::min(1024, static_cast<int>(blocks_for(vid_elems, k_threads)));
  const int red_aud = aud_elems > 0 ? std::min(1024, static_cast<int>(blocks_for(aud_elems, k_threads))) : 0;

  CUDA_CHECK(cudaMemsetAsync(d_scalar_f64_, 0, 2 * sizeof(double), stream));
  frob_norm_sq_kernel<float><<<red_vid, k_threads, 0, stream>>>(y_ref, vid_elems, d_scalar_f64_);
  if (aud_elems > 0)
    frob_norm_sq_kernel<float><<<red_aud, k_threads, 0, stream>>>(y_ref + vid_elems, aud_elems, d_scalar_f64_ + 1);
  calib::col_rms_f32_kernel<<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(w_dev, d_w_rms_, n, k);
  geom_mean_xw_kernel<<<1, k_threads, 0, stream>>>(x_rms_dev, d_w_rms_, k, d_scalar_f64_ + 2);
  CUDA_CHECK(cudaGetLastError());

  double ref_sq[2] = {0.0, 0.0};
  CUDA_CHECK(cudaMemcpyAsync(ref_sq, d_scalar_f64_, sizeof(ref_sq), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  ref_sq[0] = std::max(ref_sq[0], 1e-12);

  AlphaSearchResult res;
  res.best_rel_mse = std::numeric_limits<double>::infinity();
  res.best_alpha = alphas[0];

  const bool is_int_mode = (act_quant == ActQuant::int8_h256 || act_quant == ActQuant::int4_h256);
  const int ng = k / 256;

  for (float alpha : alphas) {
    build_smooth_alpha_kernel<<<blocks_for(std::size_t(k), k_threads), k_threads, 0, stream>>>(
        x_rms_dev, d_w_rms_, d_scalar_f64_ + 2, d_smooth_bf16_, k, alpha, smooth_min, smooth_max, true);
    bf16_to_f32_div_smooth_kernel<<<blocks_for(std::size_t(m_cal) * k, k_threads), k_threads, 0, stream>>>(
        x_cal_dev, d_smooth_bf16_, x_buf, m_cal, k);
    smooth_copy_w_f32_kernel<<<blocks_for(std::size_t(n) * k, k_threads), k_threads, 0, stream>>>(
        w_dev, d_smooth_bf16_, w_q, n, k);
    CUDA_CHECK(cudaGetLastError());

    if (is_int_mode) {
      launch_hadamard_rows<float>(x_buf, m_cal, k, 256, stream);
      quant_dequant_act_int_kernel<<<m_cal, std::min(ng, k_threads), 0, stream>>>(
          x_buf, m_cal, k, 256, act_quant == ActQuant::int8_h256);
      launch_hadamard_rows<float>(w_q, n, k, 256, stream);
      rtn_int4_baseline_kernel<<<n, std::min(ng, k_threads), 0, stream>>>(w_q, w_q, n, k, 256, 0.90f);
    } else {
      if (hadamard16) {
        launch_hadamard_rows<float>(x_buf, m_cal, k, 16, stream);
        launch_hadamard_rows<float>(w_q, n, k, 16, stream);
      }
      if (act_quant == ActQuant::nvfp4)
        quant_dequant_act_nvfp4_kernel<<<m_cal, k_threads, 0, stream>>>(x_buf, m_cal, k);
      else
        quant_dequant_act_mxfp8_kernel<<<m_cal, k_threads, 0, stream>>>(x_buf, m_cal, k);
      CUDA_CHECK(cudaMemsetAsync(d_failed_, 0, sizeof(float), stream));
      amax_f32_kernel<<<std::min(1024, static_cast<int>(blocks_for(std::size_t(n) * k, k_threads))), k_threads, 0,
                        stream>>>(w_q, std::size_t(n) * k, reinterpret_cast<float*>(d_failed_));
      float w_max = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(&w_max, d_failed_, sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      rtn_nvfp4_4over6_kernel<<<blocks_for(std::size_t(n) * (k / 16), k_threads), k_threads, 0, stream>>>(
          w_q, w_q, n, k, nvfp4::global_scale_from_amax(w_max));
    }
    CUDA_CHECK(cudaGetLastError());

    sgemm_rm(false, true, m_cal, n, k, 1.0f, x_buf, k, w_q, k, 0.0f, y_cur, n, false, d_blas_ws_, blas_ws_bytes_,
             stream);
    CUDA_CHECK(cudaMemsetAsync(d_scalar_f64_, 0, 2 * sizeof(double), stream));
    frob_diff_sq_kernel<float><<<red_vid, k_threads, 0, stream>>>(y_ref, y_cur, vid_elems, d_scalar_f64_);
    if (aud_elems > 0) {
      frob_diff_sq_kernel<float><<<red_aud, k_threads, 0, stream>>>(y_ref + vid_elems, y_cur + vid_elems, aud_elems,
                                                                    d_scalar_f64_ + 1);
    }
    CUDA_CHECK(cudaGetLastError());
    double diff_sq[2] = {0.0, 0.0};
    CUDA_CHECK(cudaMemcpyAsync(diff_sq, d_scalar_f64_, sizeof(diff_sq), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    const double mse_v = diff_sq[0] / ref_sq[0];
    const double rel_mse =
        (aud_elems > 0 && ref_sq[1] > 1e-12) ? (mse_v + static_cast<double>(av_lambda) * (diff_sq[1] / ref_sq[1]))
                                             : mse_v;
    res.alphas.push_back(alpha);
    res.rel_mses.push_back(rel_mse);
    if (rel_mse < res.best_rel_mse) {
      res.best_rel_mse = rel_mse;
      res.best_alpha = alpha;
    }
  }
  return res;
}

}
