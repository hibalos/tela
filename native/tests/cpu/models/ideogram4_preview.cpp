#include "common/test_support.h"
#include "models/ideogram4/preview.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ideogram4 = tela::models::ideogram4;
using check::require;

void test_zero_latent_matches_bias() {
  constexpr int height = 3;
  constexpr int width = 4;
  constexpr int hw = height * width;
  const std::vector<float> zero_latent(
      static_cast<std::size_t>(ideogram4::k_preview_latent_channels) * hw, 0.0f);
  std::vector<std::uint8_t> rgb;
  ideogram4::project_preview_rgb(zero_latent, height, width, rgb);
  require(rgb.size() == static_cast<std::size_t>(hw) * 3u, "output RGB byte count");
  for (int idx = 0; idx < hw; ++idx) {
    for (int ch = 0; ch < 3; ++ch) {
      const int want = static_cast<int>(
          std::clamp(ideogram4::k_preview_rgb_bias[static_cast<std::size_t>(ch)], 0.0f, 255.0f) + 0.5f);
      require(static_cast<int>(rgb[static_cast<std::size_t>(idx) * 3u + static_cast<std::size_t>(ch)]) == want,
              "zero latent must match rounded preview bias");
    }
  }
}

void test_3x3_projection_matches_fp64_reference() {
  for (const auto& [height, width] : std::initializer_list<std::pair<int, int>>{{1, 1}, {3, 4}}) {
    const int hw = height * width;
    constexpr int channels = ideogram4::k_preview_latent_channels;
    std::vector<float> latent(static_cast<std::size_t>(channels) * static_cast<std::size_t>(hw));
    for (std::size_t i = 0; i < latent.size(); ++i) {
      latent[i] = std::sin(static_cast<float>(i) * 0.7f) * 1.5f;
    }
    std::vector<std::uint8_t> rgb;
    ideogram4::project_preview_rgb(latent, height, width, rgb);
    require(rgb.size() == static_cast<std::size_t>(hw) * 3u, "projected RGB size");

    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        for (int ch = 0; ch < 3; ++ch) {
          double acc = static_cast<double>(ideogram4::k_preview_rgb_bias[static_cast<std::size_t>(ch)]);
          for (int c = 0; c < channels; ++c) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                const int ny = std::clamp(y + dy, 0, height - 1);
                const int nx = std::clamp(x + dx, 0, width - 1);
                const std::size_t weight_idx =
                    static_cast<std::size_t>(c) * 9u + static_cast<std::size_t>(dy + 1) * 3u +
                    static_cast<std::size_t>(dx + 1);
                const std::size_t elem_idx =
                    static_cast<std::size_t>(c) * static_cast<std::size_t>(hw) +
                    static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(nx);
                acc += static_cast<double>(ideogram4::k_preview_rgb_weights[static_cast<std::size_t>(ch)][weight_idx]) *
                       static_cast<double>(latent[elem_idx]);
              }
            }
          }
          const int want = static_cast<int>(std::clamp(acc, 0.0, 255.0) + 0.5);
          const int got = static_cast<int>(
              rgb[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3u +
                  static_cast<std::size_t>(ch)]);
          require(std::abs(got - want) <= 1,
                  "3x3 preview projection mismatch at " + std::to_string(y) + "," + std::to_string(x));
        }
      }
    }
  }
}

void test_invalid_shapes_throw() {
  std::vector<std::uint8_t> rgb;
  const std::vector<float> wrong_size(16u * 3u * 4u, 0.0f);
  bool threw_size = false;
  try {
    ideogram4::project_preview_rgb(wrong_size, 3, 4, rgb);
  } catch (const std::runtime_error&) {
    threw_size = true;
  }
  require(threw_size, "wrong channel count must throw");

  bool threw_dims = false;
  try {
    ideogram4::project_preview_rgb({}, 0, 4, rgb);
  } catch (const std::runtime_error&) {
    threw_dims = true;
  }
  require(threw_dims, "non-positive dims must throw");
}

}  // namespace

int main() {
  return check::run("ideogram4_preview", [] {
    test_zero_latent_matches_bias();
    test_3x3_projection_matches_fp64_reference();
    test_invalid_shapes_throw();
  });
}
