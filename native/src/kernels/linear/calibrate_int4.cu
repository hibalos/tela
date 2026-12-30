#include "kernels/linear/calibrate_int4.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/calib_common.cuh"
#include "kernels/linear/int4_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::linear::int4 {
namespace {

constexpr int k_svd_oversample = 32;
constexpr int k_svd_niter = 6;
constexpr int k_gptq_rows_per_cta = 16;

void hash_file_head_tail(Sha256& sha, const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("calibrate_int4: cannot open " + path.string());
  f.seekg(0, std::ios::end);
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) throw std::runtime_error("calibrate_int4: cannot stat " + path.string());
  const std::uint64_t sz = static_cast<std::uint64_t>(end_pos);
  sha.update_str(path.filename().string());
  sha.update(&sz, sizeof(sz));
  constexpr std::size_t k_chunk_bytes = 65536;
  std::vector<char> buf(std::min<std::size_t>(sz, k_chunk_bytes));
  if (!buf.empty()) {
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size())))
      throw std::runtime_error("calibrate_int4: read failed on " + path.string());
    sha.update(buf.data(), buf.size());
  }
  if (sz > k_chunk_bytes) {
    f.seekg(static_cast<std::streamoff>(sz - buf.size()), std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size())))
      throw std::runtime_error("calibrate_int4: tail read failed on " + path.string());
    sha.update(buf.data(), buf.size());
  }
}

void hash_file_full(Sha256& sha, const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("calibrate_int4: cannot open " + path.string());
  std::vector<char> buf(1 << 20);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto n = f.gcount();
    if (n > 0) sha.update(buf.data(), static_cast<std::size_t>(n));
  }
  if (f.bad()) throw std::runtime_error("calibrate_int4: read error on " + path.string());
}

__global__ void build_smooth_kernel(const __nv_bfloat16* __restrict__ x_rms_bf16, const float* __restrict__ w_rms,
                                    __nv_bfloat16* __restrict__ smooth_bf16, int k, float alpha) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  const float xr = fmaxf(__bfloat162float(x_rms_bf16[col]), 1e-5f);
  const float wr = fmaxf(w_rms[col], 1e-5f);
  const float raw = (fabsf(alpha - 0.5f) < 1e-6f) ? (sqrtf(xr) / sqrtf(wr)) : (powf(xr, alpha) / powf(wr, 1.f - alpha));
  const float sm = fminf(fmaxf(raw, 1e-3f), 1e3f);
  smooth_bf16[col] = __float2bfloat16_rn(sm);
}

__global__ void apply_smooth_weight_kernel(float* __restrict__ w, const __nv_bfloat16* __restrict__ smooth_bf16, int n,
                                           int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(n) * k;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % std::size_t(k));
  w[idx] *= __bfloat162float(smooth_bf16[col]);
}

__global__ void build_hessian_weight_kernel(const __nv_bfloat16* __restrict__ x_rms_bf16,
                                            const __nv_bfloat16* __restrict__ smooth_bf16,
                                            float* __restrict__ hweight, int k, float gamma, float damping) {
  const int tid = threadIdx.x;
  const bool is_unit_gamma = fabsf(gamma - 1.f) < 1e-6f;
  double local_sum = 0.0;
  if (gamma > 0.f) {
    for (int col = tid; col < k; col += 256) {
      const double xr = fmax(double(__bfloat162float(x_rms_bf16[col])), 1e-5);
      const double sm = fmax(double(__bfloat162float(smooth_bf16[col])), 1e-5);
      const double ratio = xr / sm;
      local_sum += is_unit_gamma ? (ratio * ratio) : pow(ratio, 2.0 * double(gamma));
    }
  }
  const double mean_h = fmax(calib::block_sum_256_f64(local_sum) / double(k), 1e-30);
  const double inv_mean = 1.0 / mean_h;
  const double lam = fmax(double(damping), 1e-6);
  for (int col = tid; col < k; col += 256) {
    if (gamma <= 0.f) {
      hweight[col] = 1.f;
    } else {
      const double xr = fmax(double(__bfloat162float(x_rms_bf16[col])), 1e-5);
      const double sm = fmax(double(__bfloat162float(smooth_bf16[col])), 1e-5);
      const double ratio = xr / sm;
      const double h = is_unit_gamma ? (ratio * ratio) : pow(ratio, 2.0 * double(gamma));
      const float d_damp = static_cast<float>(sqrt(h * inv_mean + lam));
      hweight[col] = fminf(fmaxf(d_damp, 1e-2f), 1e3f);
    }
  }
}

__global__ void weighted_mse_kernel(const float* __restrict__ res, const float* __restrict__ hweight, int n, int k,
                                    double* __restrict__ err_out) {
  const std::size_t total = std::size_t(n) * k;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const double w = hweight ? double(hweight[idx % std::size_t(k)]) : 1.0;
    const double v = double(res[idx]) * w;
    acc += v * v;
  }
  const double block_total = calib::block_sum_256_f64(acc);
  if (threadIdx.x == 0) atomicAdd(err_out, block_total);
}

template <int GroupSize>
__device__ __forceinline__ __half pick_group_scale(const float (&orig)[8], const float (&v)[8], const float (&hw)[8],
                                                   float clip_ratio, int lane_in_grp) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned grp_mask = detail::subgroup_mask<GroupSize>();
  constexpr int k_max_mask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= k_max_mask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  const float base_s = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f));
  if (clip_ratio > 0.f) return __float2half_rn(fminf(fmaxf(base_s * clip_ratio, 1e-7f), 65504.f));

  constexpr float k_clips[10] = {0.75f, 0.78f, 0.81f, 0.84f, 0.87f, 0.90f, 0.93f, 0.96f, 0.98f, 1.00f};
  float best_err = 3.402823466e+38f;
  __half best_s = __float2half_rn(fminf(fmaxf(base_s * 0.90f, 1e-7f), 65504.f));
#pragma unroll 1
  for (int ci = 0; ci < 10; ++ci) {
    const __half s_h = __float2half_rn(fminf(fmaxf(base_s * k_clips[ci], 1e-7f), 65504.f));
    const float s_f = __half2float(s_h);
    const float inv_s = 1.f / s_f;
    float dq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = fminf(fmaxf(rintf(v[j] * inv_s), -8.f), 7.f);
      dq[j] = q * s_f;
    }
    detail::walsh_hadamard<GroupSize>(dq, lane_in_grp);
    float err = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float diff = orig[j] - dq[j];
      err = fmaf(hw[j], diff * diff, err);
    }
#pragma unroll
    for (int mask = 1; mask <= k_max_mask; mask <<= 1) err += __shfl_xor_sync(grp_mask, err, mask);
    if (err < best_err) {
      best_err = err;
      best_s = s_h;
    }
  }
  return best_s;
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
    quantize_weighted_clip_kernel(float* __restrict__ residual, const float* __restrict__ hweight, int rows, int cols,
                                  float clip_ratio, bool update_residual, std::uint8_t* __restrict__ q_weight,
                                  __half* __restrict__ w_scale_nk) {
  constexpr int k_lanes_per_grp = GroupSize / 8;
  constexpr int k_grps_per_block = 256 / k_lanes_per_grp;
  const int groups = cols / GroupSize;
  const int grp_global = blockIdx.x * k_grps_per_block + (threadIdx.x / k_lanes_per_grp);
  if (grp_global >= rows * groups) return;
  const int row = grp_global / groups;
  const int g = grp_global % groups;
  const int tg = threadIdx.x & (k_lanes_per_grp - 1);
  const int col = g * GroupSize + tg * 8;

  float orig[8], v[8], hw[8];
  load_floats8(residual + std::size_t(row) * cols + col, orig);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = orig[j];
    const float h = hweight ? hweight[col + j] : 1.f;
    hw[j] = h * h;
  }
  detail::walsh_hadamard<GroupSize>(v, tg);
  const __half s_h = pick_group_scale<GroupSize>(orig, v, hw, clip_ratio, tg);
  const float s_f = __half2float(s_h);
  const float inv_s = 1.f / s_f;

  std::uint32_t packed = 0;
  float dq[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float qf = fminf(fmaxf(rintf(v[j] * inv_s), -8.f), 7.f);
    const int qi = __float2int_rn(qf);
    packed |= (static_cast<std::uint32_t>(qi) & 0xFu) << (4 * j);
    dq[j] = qf * s_f;
  }
  *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (tg == 0) w_scale_nk[std::size_t(row) * groups + g] = s_h;

  if (update_residual) {
    detail::walsh_hadamard<GroupSize>(dq, tg);
    float* dst = residual + std::size_t(row) * cols + col;
    reinterpret_cast<float4*>(dst)[0] = make_float4(orig[0] - dq[0], orig[1] - dq[1], orig[2] - dq[2], orig[3] - dq[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(orig[4] - dq[4], orig[5] - dq[5], orig[6] - dq[6], orig[7] - dq[7]);
  }
}

__global__ void __launch_bounds__(256)
    build_hinv_diag256_kernel(const float* __restrict__ hweight, double* __restrict__ work_f64,
                              float* __restrict__ hinv_f32, int groups) {
  const int g = blockIdx.x;
  if (g >= groups) return;
  const int tid = threadIdx.x;

  __shared__ double s_u[256];
  __shared__ double s_row[256];

  const double d = hweight ? double(hweight[g * 256 + tid]) : 1.0;
  s_u[tid] = 1.0 / fmax(d * d, 1e-12);
  __syncthreads();

  for (int shift = 0; shift < 8; ++shift) {
    const int stride = 1 << shift;
    if ((tid & stride) == 0) {
      const double a = s_u[tid];
      const double b = s_u[tid | stride];
      s_u[tid] = a + b;
      s_u[tid | stride] = a - b;
    }
    __syncthreads();
  }
  s_u[tid] *= (1.0 / 256.0);
  __syncthreads();

  double* m = work_f64 + std::size_t(g) * 65536;
  const double ridge = 1e-9 * fmax(s_u[0], 1e-12);
  for (int r = 0; r < 256; ++r) {
    double val = (tid >= r) ? s_u[r ^ tid] : 0.0;
    if (tid == r) val += ridge;
    m[r * 256 + tid] = val;
  }
  __syncthreads();

  for (int i = 0; i < 256; ++i) {
    if (tid == 0) {
      const double diag = m[i * 256 + i];
      s_row[i] = (diag > 1e-30) ? sqrt(diag) : 1e-15;
    }
    __syncthreads();
    const double piv = s_row[i];
    const double inv_piv = 1.0 / piv;
    if (tid > i) {
      const double val = m[i * 256 + tid] * inv_piv;
      s_row[tid] = val;
      m[i * 256 + tid] = val;
    } else if (tid == i) {
      m[i * 256 + i] = piv;
    }
    __syncthreads();
    if (tid > i) {
      const double uj = s_row[tid];
      for (int r = i + 1; r <= tid; ++r) m[r * 256 + tid] -= s_row[r] * uj;
    }
    __syncthreads();
  }

  float* out = hinv_f32 + std::size_t(g) * 65536;
  for (int r = 0; r < 256; ++r) out[r * 256 + tid] = static_cast<float>(m[r * 256 + tid]);
}

__global__ void __launch_bounds__(256, 2)
    gptq_group256_kernel(float* __restrict__ residual, const float* __restrict__ hweight,
                         const float* __restrict__ hinv_f32, int rows, int cols, float clip_ratio,
                         bool update_residual, std::uint8_t* __restrict__ q_weight, __half* __restrict__ w_scale_nk) {
  const int row0 = blockIdx.x * k_gptq_rows_per_cta;
  const int g = blockIdx.y;
  const int groups = cols / 256;
  if (row0 >= rows || g >= groups) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_w[k_gptq_rows_per_cta][257];
  __shared__ std::int8_t sm_q[k_gptq_rows_per_cta][256];
  __shared__ float sm_s[k_gptq_rows_per_cta];
  __shared__ float sm_inv_s[k_gptq_rows_per_cta];
  __shared__ float sm_err[k_gptq_rows_per_cta];
  __shared__ float sm_hw[256];

  const float h_val = hweight ? hweight[g * 256 + tid] : 1.f;
  sm_hw[tid] = h_val * h_val;
  __syncthreads();

  float hw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) hw[j] = sm_hw[lane * 8 + j];

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    const int r_local = wid * 2 + ri;
    const int row = row0 + r_local;
    if (row < rows) {
      float orig[8], v[8];
      load_floats8(residual + std::size_t(row) * cols + g * 256 + lane * 8, orig);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = orig[j];
      detail::walsh_hadamard<256>(v, lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) sm_w[r_local][lane * 8 + j] = v[j];
      const __half s_h = pick_group_scale<256>(orig, v, hw, clip_ratio, lane);
      if (lane == 0) {
        w_scale_nk[std::size_t(row) * groups + g] = s_h;
        const float s_f = __half2float(s_h);
        sm_s[r_local] = s_f;
        sm_inv_s[r_local] = 1.f / s_f;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) sm_w[r_local][lane * 8 + j] = 0.f;
      if (lane == 0) {
        sm_s[r_local] = 1.f;
        sm_inv_s[r_local] = 1.f;
      }
    }
  }
  __syncthreads();

  float w[k_gptq_rows_per_cta];
#pragma unroll
  for (int r = 0; r < k_gptq_rows_per_cta; ++r) w[r] = sm_w[r][tid];

  const float* u_g = hinv_f32 + std::size_t(g) * 65536;
  const float inv_u_diag = 1.f / fmaxf(u_g[tid * 256 + tid], 1e-12f);

#pragma unroll 1
  for (int step = 0; step < 256; ++step) {
    if (tid == step) {
#pragma unroll
      for (int r = 0; r < k_gptq_rows_per_cta; ++r) {
        const float qf = fminf(fmaxf(rintf(w[r] * sm_inv_s[r]), -8.f), 7.f);
        const float dq = qf * sm_s[r];
        sm_q[r][step] = static_cast<std::int8_t>(__float2int_rn(qf));
        sm_err[r] = (w[r] - dq) * inv_u_diag;
      }
    }
    __syncthreads();
    if (tid > step) {
      const float u_val = u_g[step * 256 + tid];
#pragma unroll
      for (int r = 0; r < k_gptq_rows_per_cta; ++r) w[r] = fmaf(-sm_err[r], u_val, w[r]);
    }
    __syncthreads();
  }

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    const int r_local = wid * 2 + ri;
    const int row = row0 + r_local;
    if (row >= rows) continue;
    const float s_f = sm_s[r_local];
    std::uint32_t packed = 0;
    float dq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int qi = static_cast<int>(sm_q[r_local][lane * 8 + j]);
      packed |= (static_cast<std::uint32_t>(qi) & 0xFu) << (4 * j);
      dq[j] = float(qi) * s_f;
    }
    *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + (g * 256 + lane * 8) / 2) = packed;
    if (update_residual) {
      detail::walsh_hadamard<256>(dq, lane);
      float* dst = residual + std::size_t(row) * cols + g * 256 + lane * 8;
      float orig[8];
      load_floats8(dst, orig);
      reinterpret_cast<float4*>(dst)[0] = make_float4(orig[0] - dq[0], orig[1] - dq[1], orig[2] - dq[2], orig[3] - dq[3]);
      reinterpret_cast<float4*>(dst)[1] = make_float4(orig[4] - dq[4], orig[5] - dq[5], orig[6] - dq[6], orig[7] - dq[7]);
    }
  }
}

void launch_weighted_clip_quant(float* residual, const float* hweight, int rows, int cols, int group_size,
                                float clip_ratio, bool update_residual, std::uint8_t* q_weight, __half* w_scale_nk,
                                cudaStream_t stream) {
  const int groups = cols / group_size;
  const int grps_per_block = 256 / (group_size / 8);
  const int grid = blocks_for(rows * groups, grps_per_block);
  if (group_size == 256)
    quantize_weighted_clip_kernel<256><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                 update_residual, q_weight, w_scale_nk);
  else if (group_size == 128)
    quantize_weighted_clip_kernel<128><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                 update_residual, q_weight, w_scale_nk);
  else if (group_size == 64)
    quantize_weighted_clip_kernel<64><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                update_residual, q_weight, w_scale_nk);
  else
    throw std::runtime_error("calibrate_int4: unsupported group_size " + std::to_string(group_size));
  CUDA_CHECK(cudaGetLastError());
}

}

CalibrateOptions default_calibrate_options() { return CalibrateOptions{}; }

int calibration_rank_for_block(int block_idx, int total_blocks) {
  const CalibrateOptions cfg = default_calibrate_options();
  if (cfg.boundary_rank != cfg.rank &&
      (block_idx < cfg.boundary_blocks || block_idx >= total_blocks - cfg.boundary_blocks))
    return cfg.boundary_rank;
  return cfg.rank;
}

std::string compute_cache_key(const CacheKeyInputs& in, std::string_view tag_override,
                              const CalibrateOptions* opts_override) {
  Sha256 sha;
  if (!tag_override.empty()) {
    sha.update_str(tag_override);
  } else {
    const CalibrateOptions cfg = opts_override ? *opts_override : default_calibrate_options();
    sha.update_str(std::format(
        "h3_hsvdquant_w4a4_v4|rmid={}|rbnd={}|bblk={}|gamma={:.3f}|damp={:.4f}|iters={}|clip={:.3f}|dgptq={}|"
        "group={}|hadamard=walsh|alpha={:.3f}|stat=rms|",
        cfg.rank, cfg.boundary_rank, cfg.boundary_blocks, cfg.gamma, cfg.damping, cfg.iters, cfg.clip_w,
        cfg.diag_gptq ? 1 : 0, cfg.group_size, cfg.alpha));
    if (!cfg.hessians_dir.empty()) {
      sha.update_str("|hessians=");
      const std::filesystem::path m_flat = cfg.hessians_dir / "manifest.json";
      const std::filesystem::path m_vid = cfg.hessians_dir / "video" / "manifest.json";
      const std::filesystem::path m_aud = cfg.hessians_dir / "audio" / "manifest.json";
      bool hashed = false;
      if (std::filesystem::exists(m_flat)) { hash_file_full(sha, m_flat); hashed = true; }
      if (std::filesystem::exists(m_vid)) { sha.update_str("|v="); hash_file_full(sha, m_vid); hashed = true; }
      if (std::filesystem::exists(m_aud)) { sha.update_str("|a="); hash_file_full(sha, m_aud); hashed = true; }
      std::error_code ec;
      std::vector<std::pair<std::string, std::filesystem::path>> extra;
      if (std::filesystem::is_directory(cfg.hessians_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cfg.hessians_dir, ec)) {
          std::error_code entry_ec;
          if (!entry.is_directory(entry_ec) || entry_ec) continue;
          const std::string sub = entry.path().filename().string();
          if (sub == "video" || sub == "audio") continue;
          const std::filesystem::path m = entry.path() / "manifest.json";
          if (std::filesystem::exists(m, entry_ec) && !entry_ec) extra.emplace_back(sub, m);
        }
      }
      std::sort(extra.begin(), extra.end());
      for (const auto& [sub, m] : extra) {
        sha.update_str("|" + sub + "=");
        hash_file_full(sha, m);
        hashed = true;
      }
      if (!hashed) sha.update_str(cfg.hessians_dir.string());
    }
  }
  hash_file_head_tail(sha, in.checkpoint);

  for (const auto& entry : in.fold_loras) {
    sha.update_str("|lora=");
    if (!entry.path.empty() && std::filesystem::exists(entry.path)) {
      hash_file_head_tail(sha, entry.path);
      sha.update_str(std::format(":{:.6f}", entry.strength));
    } else {
      sha.update_str(std::format("{}:{:.6f}:{}", entry.name, entry.strength, entry.size));
    }
    if (!entry.blocks_spec.empty()) {
      sha.update_str("|blocks=");
      sha.update_str(entry.blocks_spec);
    }
  }
  if (!in.adapter_overlay.empty()) {
    sha.update_str("|overlay=");
    hash_file_head_tail(sha, in.adapter_overlay);
  }
  sha.update_str("|act_scales=");
  hash_file_full(sha, in.act_scales);
  return sha.hex16();
}

std::filesystem::path default_cache_path(std::string_view key, std::string_view subdir) {
  std::filesystem::path root = parse::default_cache_dir();
  if (root.empty()) root = std::filesystem::temp_directory_path() / "tela";
  return root / subdir / (std::string(key) + ".safetensors");
}

Calibrator::Calibrator(int max_n, int max_k, int rank, CalibrateOptions opts)
    : opts_(std::move(opts)),
      max_n_(max_n),
      max_k_(max_k),
      rank_(rank),
      q_(rank > 0 ? std::min(rank + k_svd_oversample, std::min(max_n, max_k)) : 0) {
  const int max_nk = std::max(max_n_, max_k_);
  const int max_groups_256 = std::max(1, max_k_ / 256);
  const std::size_t hinv_f64_bytes = std::size_t(max_groups_256) * 256 * 256 * sizeof(double);
  blas_ws_bytes_ = std::max<std::size_t>(32ull << 20, hinv_f64_bytes);
  const bool need_svd = rank_ > 0;
  const bool need_best = need_svd && opts_.iters > 1;
  auto layout = [&](Bump& b) {
    if (need_svd) {
      d_r_ = b.alloc<float>(std::size_t(max_nk) * q_);
      d_y_ = b.alloc<float>(std::size_t(max_n_) * q_);
      d_q_ = b.alloc<float>(std::size_t(max_n_) * q_);
      d_z_ = b.alloc<float>(std::size_t(max_k_) * q_);
      d_b_ = b.alloc<float>(std::size_t(q_) * max_k_);
      d_small_ = b.alloc<float>(std::size_t(q_ * q_ + q_ * rank_ + rank_ * q_));
      d_up_f32_ = b.alloc<float>(std::size_t(max_n_) * rank_);
      d_dn_f32_ = b.alloc<float>(std::size_t(rank_) * max_k_);
      d_rnorm_ = b.alloc<float>(std::size_t(rank_));
      d_dn_raw_ = b.alloc<__nv_bfloat16>(std::size_t(rank_) * max_k_);
    }
    d_wrms_ = b.alloc<float>(std::size_t(max_k_));
    d_hweight_ = b.alloc<float>(std::size_t(max_k_));
    d_hinv_f32_ = b.alloc<float>(std::size_t(max_groups_256) * 256 * 256);
    d_err_ = b.alloc<double>(1);
    d_wscale_nk_ = b.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64));
    if (need_best) {
      d_best_qw_ = b.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 2));
      d_best_ws_ = b.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64));
      d_best_up_ = b.alloc<__nv_bfloat16>(std::size_t(max_n_) * rank_);
      d_best_dn_ = b.alloc<__nv_bfloat16>(std::size_t(rank_) * max_k_);
    }
    d_blas_ws_ = b.alloc<std::byte>(blas_ws_bytes_);
  };
  Bump measure = Bump::measure();
  layout(measure);
  scratch_.resize(measure.bytes());
  Bump bump = Bump::over(scratch_.at(0), scratch_.capacity());
  layout(bump);
}

void Calibrator::run_randomized_svd(float* w_fp32, __nv_bfloat16* up_dev, int n, int k, int rank, int q,
                                    bool use_hessian, int layer_idx, int niter, std::uint64_t seed_salt,
                                    calib::SvdBuffers& s, cudaStream_t stream) {
  if (use_hessian) {
    calib::scale_cols_f32_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, d_hweight_, n, k,
                                                                                           false);
    CUDA_CHECK(cudaGetLastError());
  }
  const std::size_t count = std::size_t(k) * q;
  calib::fill_gaussian_f32_kernel<<<blocks_for((count + 1) / 2, 256), 256, 0, stream>>>(
      s.d_r, count, 0x9e3779b97f4a7c15ull * std::uint64_t(layer_idx + 1) + seed_salt);
  CUDA_CHECK(cudaGetLastError());

  constexpr calib::SvdOptions k_opt{.try_cholesky = true,
                                    .chol_rel_cutoff = 1e-12,
                                    .jacobi_sweeps = 20,
                                    .sv_rel_cutoff = 1e-6};
  calib::randomized_svd_f32(w_fp32, n, k, rank, q, niter, s, k_opt, d_up_f32_, d_dn_f32_, stream);

  if (use_hessian) {
    calib::scale_cols_f32_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, d_hweight_, n, k,
                                                                                           true);
    calib::scale_cols_f32_kernel<<<blocks_for(std::size_t(rank) * k, 256), 256, 0, stream>>>(d_dn_f32_, d_hweight_,
                                                                                              rank, k, true);
  }
  calib::balance_bf16_factors<true>(d_up_f32_, d_dn_f32_, d_rnorm_, up_dev, d_dn_raw_, n, k, rank, use_hessian, stream);
}

double Calibrator::compute_weighted_mse(const float* res_fp32, const float* hweight, int n, int k,
                                        cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_err_, 0, sizeof(double), stream));
  const int grid = std::min<int>(blocks_for(std::size_t(n) * k, 256), 1024);
  weighted_mse_kernel<<<grid, 256, 0, stream>>>(res_fp32, hweight, n, k, d_err_);
  CUDA_CHECK(cudaGetLastError());
  double h_err = 0.0;
  CUDA_CHECK(cudaMemcpyAsync(&h_err, d_err_, sizeof(double), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return h_err;
}

Calibrator::RawDeviceOut Calibrator::calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k,
                                                     int layer_idx, const Weight& heap_out, cudaStream_t stream) {
  const int rank = heap_out.rank >= 0 ? heap_out.rank : rank_;
  if (rank > rank_) throw std::runtime_error("calibrate_int4: layer rank exceeds calibrator max rank");
  if (n > max_n_ || k > max_k_) throw std::runtime_error("calibrate_int4: layer shape exceeds calibrator max dims");
  const int grp = heap_out.group_size > 0 ? heap_out.group_size : opts_.group_size;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error("calibrate_int4: unsupported group_size " + std::to_string(grp));
  if (k % grp != 0) throw std::runtime_error("calibrate_int4: k not divisible by group_size");
  const int q = rank > 0 ? std::min(rank + k_svd_oversample, std::min(n, k)) : 0;

  auto* smooth_dev = const_cast<__nv_bfloat16*>(heap_out.smooth_scale);
  const bool use_smooth = (x_rms_bf16 != nullptr && smooth_dev != nullptr);
  if (use_smooth) {
    calib::col_rms_f32_kernel<<<blocks_for(k, 256), 256, 0, stream>>>(w_fp32, d_wrms_, n, k);
    build_smooth_kernel<<<blocks_for(k, 256), 256, 0, stream>>>(x_rms_bf16, d_wrms_, smooth_dev, k, opts_.alpha);
    apply_smooth_weight_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, smooth_dev, n, k);
  } else {
    smooth_dev = nullptr;
  }
  const bool use_hessian = use_smooth && (opts_.gamma > 0.f);
  const float* hweight_ptr = nullptr;
  if (use_hessian) {
    build_hessian_weight_kernel<<<1, 256, 0, stream>>>(x_rms_bf16, smooth_dev, d_hweight_, k, opts_.gamma,
                                                       opts_.damping);
    hweight_ptr = d_hweight_;
  }
  CUDA_CHECK(cudaGetLastError());

  const bool use_diag_gptq = opts_.diag_gptq && use_hessian && grp == 256;
  if (use_diag_gptq) {
    const int groups = k / 256;
    build_hinv_diag256_kernel<<<groups, 256, 0, stream>>>(d_hweight_, static_cast<double*>(d_blas_ws_), d_hinv_f32_,
                                                          groups);
    CUDA_CHECK(cudaGetLastError());
  }

  auto* up_dev = rank > 0 ? const_cast<__nv_bfloat16*>(heap_out.lora_up) : nullptr;
  auto* qw_dev = static_cast<std::uint8_t*>(heap_out.codes);

  auto quantize_step = [&](bool update_residual) {
    if (use_diag_gptq) {
      const dim3 grid(blocks_for(n, k_gptq_rows_per_cta), k / 256);
      gptq_group256_kernel<<<grid, 256, 0, stream>>>(w_fp32, hweight_ptr, d_hinv_f32_, n, k, opts_.clip_w,
                                                     update_residual, qw_dev, d_wscale_nk_);
      CUDA_CHECK(cudaGetLastError());
    } else {
      launch_weighted_clip_quant(w_fp32, hweight_ptr, n, k, grp, opts_.clip_w, update_residual, qw_dev, d_wscale_nk_,
                                 stream);
    }
  };

  last_iter_errors_.clear();
  last_best_error_ = 0.0;

  if (rank == 0) {
    quantize_step(false);
    prepare_weight(d_wscale_nk_, nullptr, smooth_dev, heap_out, stream);
    return RawDeviceOut{.q_weight = qw_dev,
                        .w_scale_nk = d_wscale_nk_,
                        .lora_up = nullptr,
                        .lora_down_raw = nullptr,
                        .smooth_scale = smooth_dev};
  }

  calib::SvdBuffers s{.d_r = d_r_,
                      .d_y = d_y_,
                      .d_q = d_q_,
                      .d_z = d_z_,
                      .d_b = d_b_,
                      .d_gram = d_small_,
                      .d_u_sc = d_small_ + std::size_t(q) * q,
                      .d_v_sc = d_small_ + std::size_t(q) * q + std::size_t(q) * rank,
                      .d_blas_ws = d_blas_ws_,
                      .blas_ws_bytes = blas_ws_bytes_};

  run_randomized_svd(w_fp32, up_dev, n, k, rank, q, use_hessian, layer_idx, k_svd_niter, 0, s, stream);
  sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
           blas_ws_bytes_, stream);

  if (opts_.iters <= 0) {
    quantize_step(false);
  } else {
    const std::size_t qw_bytes = std::size_t(n) * (k / 2);
    const std::size_t ws_bytes = std::size_t(n) * (k / grp) * sizeof(__half);
    const std::size_t up_bytes = std::size_t(n) * rank * sizeof(__nv_bfloat16);
    const std::size_t dn_bytes = std::size_t(rank) * k * sizeof(__nv_bfloat16);
    double best_err = std::numeric_limits<double>::infinity();
    int best_iter = -1;

    for (int t = 0; t < opts_.iters; ++t) {
      quantize_step(true);
      sgemm_rm(false, false, n, k, rank, 1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
               blas_ws_bytes_, stream);
      run_randomized_svd(w_fp32, up_dev, n, k, rank, q, use_hessian, layer_idx, k_svd_niter,
                         std::uint64_t(t + 1) * 0x517cc1b727220a95ull, s, stream);
      sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
               blas_ws_bytes_, stream);

      const double iter_err = compute_weighted_mse(w_fp32, hweight_ptr, n, k, stream);
      last_iter_errors_.push_back(iter_err);
      if (iter_err < best_err) {
        best_err = iter_err;
        best_iter = t;
        if (opts_.iters > 1) {
          CUDA_CHECK(cudaMemcpyAsync(d_best_qw_, qw_dev, qw_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_ws_, d_wscale_nk_, ws_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_up_, up_dev, up_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_dn_, d_dn_raw_, dn_bytes, cudaMemcpyDeviceToDevice, stream));
        }
      }
      if (t + 1 < opts_.iters) add_dequant_residual_weight(w_fp32, n, k, qw_dev, d_wscale_nk_, stream, grp);
    }

    last_best_error_ = best_err;
    if (opts_.iters > 1 && best_iter >= 0 && best_iter != opts_.iters - 1) {
      CUDA_CHECK(cudaMemcpyAsync(qw_dev, d_best_qw_, qw_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_wscale_nk_, d_best_ws_, ws_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(up_dev, d_best_up_, up_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_dn_raw_, d_best_dn_, dn_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }

  prepare_weight(d_wscale_nk_, d_dn_raw_, smooth_dev, heap_out, stream);
  return RawDeviceOut{.q_weight = qw_dev,
                      .w_scale_nk = d_wscale_nk_,
                      .lora_up = up_dev,
                      .lora_down_raw = d_dn_raw_,
                      .smooth_scale = smooth_dev};
}

}
