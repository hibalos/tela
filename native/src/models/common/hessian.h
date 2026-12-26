#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tela::model::hessian {

inline constexpr int k_default_reservoir_tokens = 256;

struct LayerSpec {
  std::string name;
  int block = 0;
  int dim = 0;
};

struct GroupSpan {
  int begin = 0;
  int end = 0;
  int group = 0;
};

struct CaptureConfig {
  std::filesystem::path out_dir;
  std::vector<LayerSpec> layers;
  int reservoir_tokens = k_default_reservoir_tokens;
  bool save_safetensors = false;
  int clips = 1;
  std::vector<std::string> group_names;
  int max_dim = 0;
  std::string scales_filename = "act-scales.safetensors";
  float root_scales_lambda = 0.35f;
};

struct LayerStats {
  std::uint64_t tokens = 0;
  double diag_rms_rel_err = 0.0;
};

struct LoadedEntry {
  std::string name;
  std::string file;
  std::uint64_t offset_bytes = 0;
  int dim = 0;
  std::uint64_t tokens = 0;
  double diag_rms_rel_err = 0.0;
};

std::size_t upper_tri_elems(int dim);

std::vector<LoadedEntry> read_manifest(const std::filesystem::path& dir);
std::vector<float> load_upper_tri(const std::filesystem::path& dir, const LoadedEntry& entry);
void unpack_upper_tri_f64_dev(const float* tri_dev, double* full_dev, int dim, cudaStream_t stream);

void blend_audio_video_hessian(std::span<const float> h_v, std::span<const float> h_a, int dim, float lambda,
                               std::vector<float>& out, bool packed_upper = false);
void blend_audio_video_hessian_f64(std::span<const double> h_v, std::span<const double> h_a, int dim, double lambda,
                                   std::vector<double>& out, bool packed_upper = false);
enum class AvScaleMode : std::uint8_t { rms_blend, capped_max };

std::vector<__nv_bfloat16> build_av_act_scales(std::span<const double> diag_v, std::span<const double> diag_a,
                                               float lambda, float ratio_cap = 6.0f,
                                               AvScaleMode mode = AvScaleMode::rms_blend);

class Capture {
 public:
  explicit Capture(const CaptureConfig& cfg);
  ~Capture() = default;
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

  std::size_t vram_bytes() const noexcept { return arena_.capacity(); }
  int layer_count() const noexcept { return static_cast<int>(cfg_.layers.size()); }
  int group_count() const noexcept { return static_cast<int>(cfg_.group_names.size()); }
  int max_dim() const noexcept { return max_dim_; }

  void record_spans(int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                    std::span<const GroupSpan> spans, cudaStream_t stream);
  void flush_pending(cudaStream_t stream = nullptr);
  void finalize(cudaStream_t stream = nullptr);

  LayerStats stats(int layer_idx, int group_idx) const;
  const std::vector<__nv_bfloat16>& reservoir(int layer_idx, int group_idx = 0) const;
  int reservoir_filled(int layer_idx) const;
  int reservoir_filled(int layer_idx, int group_idx) const;
  std::uint64_t flush_count() const noexcept { return flush_count_; }

 private:
  struct GroupAccum {
    std::uint64_t tokens = 0;
    std::uint64_t prior_tokens = 0;
    double diag_rms_rel_err = 0.0;
    std::vector<double> sum_sq;
    bool file_initialized = false;
    std::uint64_t reservoir_seen = 0;
    int reservoir_count = 0;
    std::vector<__nv_bfloat16> reservoir;
  };

  struct LayerState {
    std::uint64_t block_offset_bytes = 0;
    std::vector<GroupAccum> groups;
  };

  void init();
  int group_reservoir_cap(int group_idx) const noexcept;
  int slot_for_dim(int dim) const noexcept;
  std::filesystem::path block_bin_path(int group_idx, int block) const;
  void ensure_block_file(int group_idx, int block);
  void flush_gram_to_disk(int layer_idx, int group_idx, const float* d_gram, cudaStream_t stream);
  void flush_slot(int slot_idx, cudaStream_t stream);
  void sample_reservoir(int layer_idx, int group_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                        std::span<const GroupSpan> spans, cudaStream_t stream);
  void finalize_group(int group_idx);
  void write_root_act_scales();

  struct GramSlot {
    float* d_gram = nullptr;
    int active_layer = -1;
    int active_group = -1;
    bool pending = false;
  };

  CaptureConfig cfg_;
  int max_dim_ = 0;
  int small_dim_ = 0;
  int slot_count_ = 1;
  int max_res_rows_ = 1;
  std::size_t blas_ws_bytes_ = 0;
  std::size_t stage_floats_ = 0;

  Arena arena_;
  std::array<GramSlot, 2> slots_{};
  float* d_stage_ = nullptr;
  double* d_sum_sq_ = nullptr;
  std::byte* d_blas_ws_ = nullptr;
  int* d_row_idx_ = nullptr;

  std::vector<LayerState> states_;
  std::vector<std::uint64_t> block_total_bytes_;
  std::vector<float> h_stage_;
  std::vector<float> h_disk_buf_;
  std::vector<double> h_sum_sq_;
  std::vector<int> prior_clips_;
  std::uint64_t flush_count_ = 0;
  bool finalized_ = false;
};

}
