#include "models/ideogram4/preview.h"

#include "core/scope_guard.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace tela::models::ideogram4 {

void project_preview_rgb(std::span<const float> latent_chw, int height, int width,
                         std::vector<std::uint8_t>& out_rgb) {
  TELA_CHECK(height > 0 && width > 0, "ideogram4::project_preview_rgb: invalid spatial dims");
  const std::size_t hw = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  const std::size_t expected = static_cast<std::size_t>(k_preview_latent_channels) * hw;
  TELA_CHECK(latent_chw.size() == expected, "ideogram4::project_preview_rgb: invalid latent size");
  out_rgb.resize(hw * 3u);

  std::array<std::size_t, 9> offsets{};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      for (int tap = 0; tap < 9; ++tap) {
        const int ny = std::clamp(y + tap / 3 - 1, 0, height - 1);
        const int nx = std::clamp(x + tap % 3 - 1, 0, width - 1);
        offsets[static_cast<std::size_t>(tap)] =
            static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) + static_cast<std::size_t>(nx);
      }
      const std::size_t pixel_base =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3u;
      for (int rgb = 0; rgb < 3; ++rgb) {
        const float* weight = k_preview_rgb_weights[static_cast<std::size_t>(rgb)].data();
        float acc = k_preview_rgb_bias[static_cast<std::size_t>(rgb)];
        for (int ch = 0; ch < k_preview_latent_channels; ++ch) {
          const float* plane = latent_chw.data() + static_cast<std::size_t>(ch) * hw;
          for (int tap = 0; tap < 9; ++tap) acc += *weight++ * plane[offsets[static_cast<std::size_t>(tap)]];
        }
        out_rgb[pixel_base + static_cast<std::size_t>(rgb)] =
            static_cast<std::uint8_t>(std::clamp(acc, 0.0f, 255.0f) + 0.5f);
      }
    }
  }
}

}
