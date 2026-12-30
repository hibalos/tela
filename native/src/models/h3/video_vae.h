#pragma once

#include "models/common/fit.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::vae {

enum class EncodePrecision : std::uint8_t {
  fp16,
  int8_levels01,
};

struct EncodeTap {
  std::string name;
  int c = 0, t = 0, h = 0, w = 0;
  std::vector<__half> values;
};

class Encoder {
 public:
  static std::unique_ptr<Encoder> load(const std::filesystem::path& checkpoint,
                                       EncodePrecision precision = EncodePrecision::fp16);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  static int latent_frames(int frames);
  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t weights_bytes(int frames) const;
  std::size_t scratch_bytes(int frames, int height, int width) const;

  std::vector<float> encode(const std::uint8_t* frames, int count, int height, int width,
                            void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                            std::vector<EncodeTap>* taps = nullptr) const;

  std::vector<float> encode(const __half* model_in, int count, int height, int width,
                            void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                            std::vector<EncodeTap>* taps = nullptr) const;

 private:
  struct Impl;
  explicit Encoder(const std::filesystem::path& checkpoint, EncodePrecision precision);
  std::unique_ptr<Impl> impl_;
};

struct DecodeTap {
  std::vector<float> blocks;
  std::vector<float> pixels;
};

enum class DecodePrecision : std::uint8_t {
  int8,
  int8_bf16,
  int4,
  fp16,
};

std::size_t resolve_decode_budget(std::size_t vram_budget,
                                  std::optional<std::size_t> live_usable_bytes) noexcept;

class Decoder {
 public:
  using FrameCallback = void (*)(void* ctx, const std::uint8_t* rgb, int frame_index);

  static std::unique_ptr<Decoder> load(const std::filesystem::path& checkpoint,
                                       DecodePrecision precision = DecodePrecision::int8, int threads = 0,
                                       const std::atomic<bool>* cancel = nullptr,
                                       const std::filesystem::path& spill_dir = {});
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static int output_frames(int latent_t);
  static std::size_t chunk_host_bytes(int latent_t, int h_lat, int w_lat) noexcept;
  static bool is_float_checkpoint(const Safetensors& st) noexcept;
  static bool is_fast_checkpoint(const Safetensors& st) noexcept;
  static std::size_t host_bytes(DecodePrecision precision) noexcept;
  static std::size_t host_bytes(const std::filesystem::path& checkpoint, DecodePrecision precision);
  static std::size_t scratch_bytes_for_limit(int t, int h, int w, DecodePrecision precision, std::size_t limit_bytes);
  static std::size_t scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget = 0,
                                   std::size_t owned_bytes = 0);
  static std::size_t scratch_bytes(const std::filesystem::path& checkpoint, int t, int h, int w,
                                   DecodePrecision precision, std::size_t vram_budget = 0,
                                   std::size_t owned_bytes = 0);

  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t host_bytes() const noexcept;
  std::size_t scratch_bytes(int t, int h, int w, std::size_t owned_bytes = 0) const;
  std::string arch_label() const;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;
  void decode(const float* latent, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
              cudaStream_t stream, FrameCallback on_frame, void* ctx,
              const std::atomic<bool>* cancel = nullptr) const;

  DecodeTap decode_tile(const float* post_quant_z, int t, int h, int w,
                        void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit Decoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
