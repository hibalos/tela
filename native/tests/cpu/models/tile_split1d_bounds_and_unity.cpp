#include "common/test_support.h"
#include "models/common/tile.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using check::require;
using tela::vae::Tile1D;
using tela::vae::ramp_weights;
using tela::vae::split_1d;

void require_invalid_split(int total, int tile, int overlap, int align, const char* label) {
  bool threw = false;
  try {
    (void)split_1d(total, tile, overlap, align);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, std::string("split_1d must throw std::invalid_argument for ") + label);
}

void require_invalid_ramp(int len, int ov_lo, int ov_hi, const char* label) {
  bool threw = false;
  try {
    (void)ramp_weights(len, ov_lo, ov_hi);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, std::string("ramp_weights must throw std::invalid_argument for ") + label);
}

void verify_tiling_case(int total, int tile, int overlap, int align) {
  const std::vector<Tile1D> tiles = split_1d(total, tile, overlap, align);
  require(!tiles.empty(), "split_1d returned empty tile list");
  require(tiles.front().start == 0, "first tile must start at 0");
  require(tiles.back().start + tiles.back().len == total, "last tile must reach total");

  std::vector<double> wacc(static_cast<std::size_t>(total), 0.0);
  for (std::size_t i = 0; i < tiles.size(); ++i) {
    const Tile1D& cur = tiles[i];
    require(cur.len > 0 && cur.len <= tile,
            "tile len out of bounds: total=" + std::to_string(total) + " tile=" + std::to_string(tile) +
                " overlap=" + std::to_string(overlap) + " align=" + std::to_string(align) +
                " len=" + std::to_string(cur.len));
    require(cur.start >= 0 && cur.start + cur.len <= total, "tile range outside [0, total)");
    require(cur.start % align == 0, "tile start not aligned");

    const int ov_lo = i > 0 ? (tiles[i - 1].start + tiles[i - 1].len - cur.start) : 0;
    const int ov_hi = i + 1 < tiles.size() ? (cur.start + cur.len - tiles[i + 1].start) : 0;
    require(ov_lo >= 0 && ov_hi >= 0, "gap between adjacent tiles");
    require(ov_lo + ov_hi <= cur.len, "triple overlap breaks partition of unity");

    const std::vector<float> w = ramp_weights(cur.len, ov_lo, ov_hi);
    require(static_cast<int>(w.size()) == cur.len, "ramp_weights length mismatch");
    for (int k = 0; k < cur.len; ++k) {
      wacc[static_cast<std::size_t>(cur.start + k)] += static_cast<double>(w[static_cast<std::size_t>(k)]);
    }
  }

  for (int x = 0; x < total; ++x) {
    require(std::abs(wacc[static_cast<std::size_t>(x)] - 1.0) < 1e-6,
            "partition of unity violated at x=" + std::to_string(x) + " total=" + std::to_string(total) +
                " tile=" + std::to_string(tile) + " overlap=" + std::to_string(overlap) +
                " align=" + std::to_string(align) + " sum=" + std::to_string(wacc[static_cast<std::size_t>(x)]));
  }
}

void test_invalid_arguments() {
  require_invalid_split(0, 64, 16, 8, "total==0");
  require_invalid_split(-5, 64, 16, 8, "total<0");
  require_invalid_split(100, 0, 0, 8, "tile==0");
  require_invalid_split(100, -8, 0, 8, "tile<0");
  require_invalid_split(100, 64, 16, 0, "align==0");
  require_invalid_split(100, 64, 16, -4, "align<0");
  require_invalid_split(100, 64, -1, 8, "overlap<0");
  require_invalid_split(100, 64, 64, 8, "overlap==tile");
  require_invalid_split(100, 64, 80, 8, "overlap>tile");
  require_invalid_split(100, 4, 0, 8, "total>tile and tile<align");

  require_invalid_ramp(0, 0, 0, "len==0");
  require_invalid_ramp(-1, 0, 0, "len<0");
  require_invalid_ramp(16, -1, 0, "ov_lo<0");
  require_invalid_ramp(16, 0, -1, "ov_hi<0");
}

void test_oob_repro_and_sweep() {
  verify_tiling_case(100, 64, 16, 8);
  verify_tiling_case(100, 64, 32, 8);

  const int aligns[] = {1, 2, 4, 8};
  for (int align : aligns) {
    for (int tile = 16; tile <= 128; tile += 7) {
      const int overlaps[] = {0, 1, align, tile / 4, tile / 2};
      for (int overlap : overlaps) {
        if (overlap >= tile) continue;
        for (int total = 1; total <= 513; total += 9) {
          verify_tiling_case(total, tile, overlap, align);
        }
        verify_tiling_case(513, tile, overlap, align);
      }
    }
  }
}

}  // namespace

int main() {
  return check::run("tile_split1d_bounds_and_unity", [] {
    test_invalid_arguments();
    test_oob_repro_and_sweep();
  });
}
