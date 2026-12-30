#pragma once

#include "core/arena.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::linear::calib {
struct SvdBuffers;
}

namespace tela::linear::int4 {

struct CalibrateOptions {
  int rank = default_rank;
  int boundary_rank = default_rank;
  int boundary_blocks = 4;
  int group_size = default_group_size;
  float gamma = 1.0f;
  int iters = 3;
  float damping = 0.01f;
  float clip_w = 0.0f;
  bool diag_gptq = true;
  float alpha = 0.5f;
  std::filesystem::path hessians_dir = {};
};

struct CacheLoraEntry {
  std::string name;
  float strength = 0.f;
  std::uint64_t size = 0;
  std::filesystem::path path = {};
  std::string blocks_spec = {};
};

struct CacheKeyInputs {
  std::filesystem::path checkpoint;
  std::vector<CacheLoraEntry> fold_loras;
  std::filesystem::path act_scales;
  std::filesystem::path adapter_overlay;
};

CalibrateOptions default_calibrate_options();
int calibration_rank_for_block(int block_idx, int total_blocks);

std::string compute_cache_key(const CacheKeyInputs& in, std::string_view tag_override = {},
                              const CalibrateOptions* opts_override = nullptr);

std::filesystem::path default_cache_path(std::string_view key, std::string_view subdir = "w4a4");

class Calibrator {
 public:
  Calibrator(int max_n, int max_k, int rank = default_rank, CalibrateOptions opts = default_calibrate_options());
  ~Calibrator() = default;
  Calibrator(const Calibrator&) = delete;
  Calibrator& operator=(const Calibrator&) = delete;

  struct RawDeviceOut {
    std::uint8_t* q_weight = nullptr;
    __half* w_scale_nk = nullptr;
    __nv_bfloat16* lora_up = nullptr;
    __nv_bfloat16* lora_down_raw = nullptr;
    __nv_bfloat16* smooth_scale = nullptr;
  };
  RawDeviceOut calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k, int layer_idx,
                               const Weight& heap_out, cudaStream_t stream);

  const CalibrateOptions& options() const { return opts_; }
  const std::vector<double>& last_iter_errors() const { return last_iter_errors_; }
  double last_best_error() const { return last_best_error_; }

 private:
  void run_randomized_svd(float* w_fp32, __nv_bfloat16* up_dev, int n, int k, int rank, int q, bool use_hessian,
                          int layer_idx, int niter, std::uint64_t seed_salt, calib::SvdBuffers& s,
                          cudaStream_t stream);
  double compute_weighted_mse(const float* res_fp32, const float* hweight, int n, int k, cudaStream_t stream);

  Arena scratch_;
  CalibrateOptions opts_{};
  int max_n_ = 0, max_k_ = 0, rank_ = default_rank, q_ = 64;
  float *d_r_ = nullptr, *d_y_ = nullptr, *d_q_ = nullptr, *d_z_ = nullptr, *d_b_ = nullptr, *d_small_ = nullptr;
  float *d_up_f32_ = nullptr, *d_dn_f32_ = nullptr, *d_wrms_ = nullptr, *d_hweight_ = nullptr, *d_rnorm_ = nullptr;
  float* d_hinv_f32_ = nullptr;
  double* d_err_ = nullptr;
  __half* d_wscale_nk_ = nullptr;
  __nv_bfloat16* d_dn_raw_ = nullptr;
  std::uint8_t* d_best_qw_ = nullptr;
  __half* d_best_ws_ = nullptr;
  __nv_bfloat16* d_best_up_ = nullptr;
  __nv_bfloat16* d_best_dn_ = nullptr;
  void* d_blas_ws_ = nullptr;
  std::size_t blas_ws_bytes_ = 0;
  std::vector<double> last_iter_errors_;
  double last_best_error_ = 0.0;
};

}
