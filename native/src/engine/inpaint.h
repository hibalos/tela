#pragma once

#include "engine/media.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace tela::engine {

enum class DiffDiffusion : std::uint8_t { auto_, on, off };

struct MaskSpec {
  std::filesystem::path path;
  bool invert = false;
  int grow_px = 0;
  int feather_px = 0;
  bool empty() const noexcept { return path.empty(); }
  bool operator==(const MaskSpec&) const = default;
};

namespace inpaint {

struct CanvasMedia {
  std::vector<std::uint8_t> frames;
  int count = 0;
  int width = 0;
  int height = 0;
  std::vector<float> audio;
  int audio_samples = 0;
  int audio_rate = 0;
};

struct CropPlan {
  int x = 0;
  int y = 0;
  int w = 0;
  int h = 0;
  int render_w = 0;
  int render_h = 0;
  int full_w = 0;
  int full_h = 0;
  bool active = false;
};

enum class Reduce { peak, mean };

struct MaskGrid {
  int latent_channels = 16;
  int spatial_stride = 16;
  int spatial_multiple = 16;
  int temporal_stride = 1;
  std::span<const int> frame_starts;
  Reduce reduce = Reduce::peak;
};

bool is_image_path(const std::filesystem::path& path);
MaskSpec parse_mask_spec(std::string_view key, std::string_view value);
DiffDiffusion parse_diff_diffusion(std::string_view key, std::string_view value);
CanvasMedia load_canvas(const std::filesystem::path& path, int max_frames = 0, double target_fps = 24.0,
                        const ClipScale& scale = {});
std::vector<float> mask_from_rgb(const std::uint8_t* rgb, int src_frames, int src_h, int src_w,
                                 int dst_frames, int dst_h, int dst_w, const MaskSpec& spec);
std::vector<float> load_mask(const MaskSpec& spec, int dst_frames, int dst_h, int dst_w, double target_fps = 24.0);
bool has_soft_mask(std::span<const float> mask);
std::vector<float> reduce_mask_to_latent(std::span<const float> pixel_mask, int frames, int h, int w,
                                         const MaskGrid& grid);
std::vector<float> denoise_sigmas(std::span<const float> base_knots, float denoise, float shift_video = 1.f,
                                  int steps_override = 0);
CropPlan plan_facefix_crop(std::span<const float> pixel_mask, int frames, int h, int w, double explicit_mp = 0.0,
                           int spatial_multiple = 32);
std::vector<std::uint8_t> crop_and_resize_rgb(const std::uint8_t* rgb, int frames, const CropPlan& plan);
std::vector<float> crop_and_resize_mask(std::span<const float> mask, int frames, const CropPlan& plan);
void composite_full_frame(const std::uint8_t* orig_frame, const std::uint8_t* gen_frame, const float* mask_frame,
                          int h, int w, int feather_px, std::uint8_t* dst_frame);
void paste_back_crop_frame(const std::uint8_t* orig_frame, const std::uint8_t* gen_crop_frame,
                           const float* full_mask_frame, const CropPlan& plan, int feather_px, std::uint8_t* dst_frame);
std::vector<std::uint8_t> composite_full(const std::uint8_t* orig_rgb, const std::uint8_t* gen_rgb,
                                         std::span<const float> pixel_mask, int frames, int h, int w, int feather_px);
std::vector<std::uint8_t> paste_back_crop(const std::uint8_t* orig_rgb, const std::uint8_t* gen_crop_rgb,
                                          std::span<const float> full_mask, int frames, const CropPlan& plan,
                                          int feather_px);

}
}
