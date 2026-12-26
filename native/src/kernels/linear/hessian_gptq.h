#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::linear::hessian_gptq {

inline constexpr int k_default_rank = 32;
inline constexpr int k_default_group_size = 256;
inline constexpr int k_default_outer_iters = 3;
inline constexpr int k_max_clip_ratios = 16;

enum class ActQuant : std::uint8_t { int8_h256, int4_h256, nvfp4, mxfp8 };

struct CholeskyResult {
  double damping_used = 0.0;
};

struct Int4Config {
  int rank = k_default_rank;
  int group_size = k_default_group_size;
  int outer_iters = k_default_outer_iters;
  double damping = 0.01;
  float smooth_alpha = 0.5f;
  float smooth_min = 0.125f;
  float smooth_max = 16.0f;
  bool group_actorder = true;
  bool compute_baseline = true;
  std::vector<float> clip_ratios = {0.76f, 0.80f, 0.84f, 0.87f, 0.90f, 0.92f, 0.94f, 0.96f, 0.98f, 1.00f};
};

struct Int4LayerOut {
  std::vector<std::uint8_t> q_weight;
  std::vector<__half> w_scale;
  std::vector<__nv_bfloat16> lora_up;
  std::vector<__nv_bfloat16> lora_down;
  std::vector<__nv_bfloat16> smooth_scale;
  double baseline_rtn_rel_err = 0.0;
  double final_rel_err = 0.0;
  std::vector<double> iter_rel_errs;
  bool used_fp64_fallback = false;
};

struct Nvfp4Config {
  int rank = 0;
  int outer_iters = 1;
  double damping = 0.01;
  float smooth_alpha = 0.0f;
  float smooth_min = 0.25f;
  float smooth_max = 4.0f;
  bool use_smooth = false;
  bool hadamard16 = false;
  bool group_actorder = true;
  float global_scale_headroom = 1.05f;
  bool compute_baseline = true;
};

struct Nvfp4LayerOut {
  std::vector<std::uint8_t> q_weight;
  std::vector<std::uint8_t> block_scale;
  std::vector<__nv_bfloat16> lora_up;
  std::vector<__nv_bfloat16> lora_down;
  std::vector<__nv_bfloat16> smooth_scale;
  float global_scale = 1.0f;
  double baseline_rtn_rel_err = 0.0;
  double final_rel_err = 0.0;
  double baseline_sqnr_db = 0.0;
  double final_sqnr_db = 0.0;
  bool used_fp64_fallback = false;
};

struct AlphaSearchResult {
  float best_alpha = 0.5f;
  double best_rel_mse = 0.0;
  std::vector<float> alphas;
  std::vector<double> rel_mses;
};

class Engine {
 public:
  Engine(int max_n, int max_k, int max_rank = 64);
  ~Engine() = default;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  std::size_t vram_bytes() const { return arena_.capacity(); }

  CholeskyResult cholesky_lower_f64(const double* h_dev, double* l_dev, int k, double base_damping,
                                    cudaStream_t stream);
  CholeskyResult cholesky_upper_ul_f64(const double* h_dev, double* u_dev, int k, double base_damping,
                                       cudaStream_t stream);
  void trtri_upper_f64(double* u_inout, int k, cudaStream_t stream);
  void ozaki_gemm_f64(const double* a, int lda, const double* b, int ldb, double* c, int ldc, int m, int n, int k,
                      double alpha, double beta, bool a_upper_tri, bool b_upper_tri, cudaStream_t stream);

  double residual_cholesky_lower_f64(const double* h_damped_dev, const double* l_dev, int k, cudaStream_t stream);

  Int4LayerOut calibrate_int4_layer(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev, int n,
                                    int k, const Int4Config& cfg, cudaStream_t stream);

  Nvfp4LayerOut calibrate_nvfp4_layer(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev, int n,
                                      int k, const Nvfp4Config& cfg, cudaStream_t stream);

  AlphaSearchResult search_smooth_alpha(const float* w_dev, const __nv_bfloat16* x_rms_dev,
                                        const __nv_bfloat16* x_cal_dev, int m_vid, int m_aud, float av_lambda, int n,
                                        int k, ActQuant act_quant, std::span<const float> alphas, float smooth_min,
                                        float smooth_max, cudaStream_t stream, bool hadamard16 = false);

 private:
  void ozaki_syrk_sub_lower_f64(int m, int bs, double* a22_base, int ld_a, cudaStream_t stream);
  bool factor_ul_inv_f32(const float* h_damped_f32, float* u_out_f32, float* uinv_out_f32, int k, cudaStream_t stream);
  bool prepare_hessian_and_w(const float* w_dev, const __nv_bfloat16* x_rms_dev, const double* h_dev, int n, int k,
                             int grp, double damping, float smooth_alpha, float smooth_min, float smooth_max,
                             bool use_smooth, bool hadamard, bool group_actorder, cudaStream_t stream);
  void factor_from_h_f64(const double* h_dev, int k, int grp, double damping, bool hadamard, bool group_actorder,
                         cudaStream_t stream);
  bool run_nvfp4_gptq_pass(int n, int k, int rank, float s2, cudaStream_t stream);
  double compute_ref_norm_rp(int n, int k, float* w_amax_out, cudaStream_t stream);
  std::vector<__nv_bfloat16> download_smooth_scale(int k, cudaStream_t stream);
  void run_hsvd_rp(const float* target_rp, const float* u_r_f32, const float* hinv_f32, int n, int k, int rank,
                   int group_size, const int* group_inv_perm_dev, bool use_hadamard, __nv_bfloat16* up_bf16,
                   __nv_bfloat16* dn_bf16, float* up_f32, float* dn_rp_f32, int niter, int oversample,
                   std::uint64_t seed, cudaStream_t stream);
  double eval_hessian_rel_err_rp(const float* diff_rp, const float* u_r_f32, int n, int k, double ref_norm,
                                 cudaStream_t stream);

  int max_n_ = 0;
  int max_k_ = 0;
  int max_rank_ = 0;
  int max_q_ = 0;
  std::size_t blas_ws_bytes_ = 0;

  Arena arena_;
  double* d_mat0_f64_ = nullptr;
  double* d_mat1_f64_ = nullptr;
  double* d_panel_f64_ = nullptr;
  double* d_scale_a_ = nullptr;
  double* d_scale_b_ = nullptr;
  __half* d_slices_a_ = nullptr;
  __half* d_slices_b_ = nullptr;
  float* d_tile_f32_ = nullptr;
  double* d_tile_f64_ = nullptr;
  int* d_failed_ = nullptr;
  double* d_scalar_f64_ = nullptr;

  float* d_u_f32_ = nullptr;
  float* d_hinv_f32_ = nullptr;
  float* d_w_rp_ = nullptr;
  float* d_res_rp_ = nullptr;
  float* d_dq_rp_ = nullptr;
  float* d_err_blk_ = nullptr;
  float* d_h_diag_ = nullptr;
  float* d_w_rms_ = nullptr;
  float* d_clip_ratios_ = nullptr;
  int* d_perm_ = nullptr;
  int* d_inv_perm_ = nullptr;

  float* d_svd_r_ = nullptr;
  float* d_svd_y_ = nullptr;
  float* d_svd_q_ = nullptr;
  float* d_svd_z_ = nullptr;
  float* d_svd_b_ = nullptr;
  float* d_svd_tmp_ = nullptr;
  float* d_svd_small_ = nullptr;
  float* d_up_f32_ = nullptr;
  float* d_dn_f32_ = nullptr;
  float* d_dn_rp_f32_ = nullptr;
  float* d_rnorm_ = nullptr;

  __nv_bfloat16* d_smooth_bf16_ = nullptr;
  __nv_bfloat16* d_up_bf16_ = nullptr;
  __nv_bfloat16* d_dn_bf16_ = nullptr;
  std::uint8_t* d_q_rp_ = nullptr;
  std::uint8_t* d_q_out_ = nullptr;
  __half* d_ws_rp_ = nullptr;
  __half* d_ws_out_ = nullptr;
  std::uint8_t* d_sf_rp_ = nullptr;
  std::uint8_t* d_sf_out_ = nullptr;
  std::byte* d_blas_ws_ = nullptr;
};

}
