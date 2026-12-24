#pragma once

#include "models/h3/video_vae.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::vae {

struct FastConfig {
  int num_layers = 24;
  int tap_at = 20;
  int window = 16;
  int block = 5;
  int time_shift = 2;
  int frames_to_trim = 3;
  int num_registers = 4;
  int f_depth = 1;
  std::vector<int> q_dil = {1, 1, 2, 4};
  bool use_anchor = false;
  bool use_detail = false;
  bool is_int8 = false;
  std::string prefix;
};

struct FastWindowSpan {
  int qi_off = 0, qi_count = 0;
  int segs_off = 0, segs_count = 0;
  int gk_off = 0, gk_count = 0;
};

struct FastShiftPlan {
  int s = 0;
  int st = 0;
  std::vector<std::vector<FastWindowSpan>> windows_at;
  std::vector<std::vector<int>> blocks_at;
};

struct FastGeometry {
  int T = 0, H = 0, W = 0, nb = 0, S = 5, N = 0, slot_rows = 0;
  int max_win_rows = 1;
  std::vector<int> starts;
  std::vector<std::pair<int, int>> rows;
  std::vector<int> flat_qi;
  std::vector<int> flat_segs;
  std::vector<int> flat_gk;
  FastShiftPlan shifts[2];

  static FastGeometry build(int T, int H, int W, int window = 16, int block = 5, int time_shift = 2,
                            int S = 5, int ring = 2, int max_windows = 32);
};

FastConfig parse_fast_config(const std::vector<std::string>& keys,
                             const std::unordered_map<std::string, std::string>& metadata,
                             bool probe_is_int8);

std::size_t measure_fast_scratch(const FastConfig& cfg, int t, int h, int w, bool resident,
                                 bool need_f32 = false);

class FastDecoder {
 public:
  static bool is_fast_checkpoint(const Safetensors& st) noexcept;
  static bool is_float_checkpoint(const Safetensors& st) noexcept;
  static bool is_fast_checkpoint(const std::filesystem::path& checkpoint) noexcept;

  static std::size_t host_bytes(const std::filesystem::path& checkpoint);
  static std::size_t scratch_bytes(const std::filesystem::path& checkpoint, int t, int h, int w,
                                   std::size_t vram_budget = 0);

  static std::unique_ptr<FastDecoder> load(const Safetensors& st, DecodePrecision precision, int threads = 0,
                                           const std::atomic<bool>* cancel = nullptr,
                                           const std::filesystem::path& spill_dir = {});

  ~FastDecoder();
  FastDecoder(const FastDecoder&) = delete;
  FastDecoder& operator=(const FastDecoder&) = delete;

  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t host_bytes() const noexcept;
  std::size_t scratch_bytes(int t, int h, int w) const;
  std::string label() const;
  const FastConfig& config() const noexcept;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w, void* scratch,
                                   std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

 private:
  struct Impl;
  explicit FastDecoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

class D2hStager {
 public:
  D2hStager(std::byte* pinned_base, std::size_t total_bytes, bool is_pinned)
      : base_(is_pinned ? pinned_base : nullptr), half_bytes_(is_pinned ? (total_bytes / 2) : 0) {
    if (base_)
      for (auto& slot : slots_) slot.ev = gpu::Event::create();
  }
  D2hStager(const D2hStager&) = delete;
  D2hStager& operator=(const D2hStager&) = delete;

  void copy_async(void* dst, const void* dev_src, std::size_t bytes, cudaStream_t stream) {
    if (!base_ || half_bytes_ == 0) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
      return;
    }
    auto* dst_b = static_cast<std::byte*>(dst);
    const auto* src_b = static_cast<const std::byte*>(dev_src);
    for (std::size_t off = 0; off < bytes; off += half_bytes_) {
      const std::size_t chunk = std::min(half_bytes_, bytes - off);
      flush(slot_);
      std::byte* stage = base_ + std::size_t(slot_) * half_bytes_;
      CUDA_CHECK(cudaMemcpyAsync(stage, src_b + off, chunk, cudaMemcpyDeviceToHost, stream));
      slots_[slot_].ev.record(stream);
      slots_[slot_].dst = dst_b + off;
      slots_[slot_].src = stage;
      slots_[slot_].bytes = chunk;
      slots_[slot_].active = true;
      slot_ ^= 1;
    }
  }

  void flush_all() {
    flush(0);
    flush(1);
  }

 private:
  struct Pending {
    gpu::Event ev{};
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    bool active = false;
  };
  void flush(int idx) {
    if (!slots_[idx].active) return;
    gpu::sync_download(slots_[idx].ev);
    std::memcpy(slots_[idx].dst, slots_[idx].src, slots_[idx].bytes);
    slots_[idx].active = false;
  }
  std::byte* base_ = nullptr;
  std::size_t half_bytes_ = 0;
  Pending slots_[2];
  int slot_ = 0;
};

}
