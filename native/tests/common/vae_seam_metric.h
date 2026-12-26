#pragma once

#include "models/common/fit.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace tela::test {

inline double seam_grad_ratio(const std::uint8_t* frames, int F, int H, int W, int frame_step = 4) {
  const auto ty = vae::split_tiles(H, 32);
  const auto tx = vae::split_tiles(W, 32);
  std::vector<bool> is_tile_x(static_cast<std::size_t>(W), false);
  std::vector<bool> is_tile_y(static_cast<std::size_t>(H), false);
  auto mark = [](std::vector<bool>& v, int pos) {
    if (pos >= 16 && pos + 16 <= int(v.size())) v[static_cast<std::size_t>(pos)] = true;
  };
  for (std::size_t j = 0; j < tx.overlap.size(); ++j) {
    mark(is_tile_x, tx.start[j + 1] + (tx.overlap[j] / 32) * 16);
    mark(is_tile_x, tx.start[j + 1] + ((tx.overlap[j] / 16 + 1) / 2) * 16);
    mark(is_tile_x, tx.start[j + 1]);
    mark(is_tile_x, tx.start[j] + tx.length[j]);
  }
  for (std::size_t i = 0; i < ty.overlap.size(); ++i) {
    mark(is_tile_y, ty.start[i + 1] + (ty.overlap[i] / 32) * 16);
    mark(is_tile_y, ty.start[i + 1] + ((ty.overlap[i] / 16 + 1) / 2) * 16);
    mark(is_tile_y, ty.start[i + 1]);
    mark(is_tile_y, ty.start[i] + ty.length[i]);
  }
  double tile_sum = 0.0, other_sum = 0.0;
  std::size_t tile_n = 0, other_n = 0;
  for (int f = 0; f < F; f += frame_step) {
    const std::uint8_t* fr = frames + std::size_t(f) * H * W * 3;
    for (int x = 16; x <= W - 16; x += 16) {
      double g = 0.0;
      for (int y = 0; y < H; ++y) {
        const std::uint8_t* row = fr + std::size_t(y) * W * 3;
        for (int c = 0; c < 3; ++c) g += std::abs(int(row[x * 3 + c]) - int(row[(x - 1) * 3 + c]));
      }
      if (is_tile_x[static_cast<std::size_t>(x)]) { tile_sum += g; tile_n += std::size_t(H) * 3; }
      else { other_sum += g; other_n += std::size_t(H) * 3; }
    }
    for (int y = 16; y <= H - 16; y += 16) {
      const std::uint8_t* rm1 = fr + std::size_t(y - 1) * W * 3;
      const std::uint8_t* r0 = fr + std::size_t(y) * W * 3;
      double g = 0.0;
      for (int i = 0; i < W * 3; ++i) g += std::abs(int(r0[i]) - int(rm1[i]));
      if (is_tile_y[static_cast<std::size_t>(y)]) { tile_sum += g; tile_n += std::size_t(W) * 3; }
      else { other_sum += g; other_n += std::size_t(W) * 3; }
    }
  }
  if (tile_n == 0 || other_n == 0 || other_sum == 0.0) return 1.0;
  return (tile_sum / double(tile_n)) / (other_sum / double(other_n));
}

}
