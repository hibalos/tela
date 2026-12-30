#pragma once

#include <cstdint>
#include <vector>

namespace tela::vae {

inline constexpr int k_rgb_channels = 3;

std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h);

std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_pad_white(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_frames(const std::uint8_t* frames, int count, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_cover(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_cover(const std::uint8_t* frames, int count, int width, int height, int w, int h);

struct Tiles {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> overlap;
};

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px = 256, int spatial_ratio = 16);

}
