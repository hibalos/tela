#include "common/test_support.h"

#include "models/seedvr2/window.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using check::require;
using namespace tela::models::seedvr2;

void test_round_half_to_even() {
  const int saved = std::fegetround();
  std::fesetround(FE_UPWARD);
  require(round_half_to_even(0.5) == 0, "0.5 -> 0 even under FE_UPWARD");
  require(round_half_to_even(1.5) == 2, "1.5 -> 2");
  require(round_half_to_even(2.5) == 2, "2.5 -> 2");
  require(round_half_to_even(3.5) == 4, "3.5 -> 4");
  require(round_half_to_even(4.5) == 4, "4.5 -> 4");
  std::fesetround(saved);
}

void test_padding_and_chunks() {
  require(pad_spatial_dims(720, 1280) == std::pair<int, int>(720, 1280), "720x1280 exact");
  require(pad_spatial_dims(721, 1281) == std::pair<int, int>(736, 1296), "721x1281 padded to 16");
  require(pad_temporal_frames(1) == 1, "T=1 stays 1");
  require(pad_temporal_frames(2) == 5, "T=2 -> 5");
  require(pad_temporal_frames(4) == 5, "T=4 -> 5");
  require(pad_temporal_frames(5) == 5, "T=5 -> 5");
  require(pad_temporal_frames(6) == 9, "T=6 -> 9");
  require(pad_temporal_frames(73) == 73, "T=73 -> 73");

  int eff_ov = -1;
  const auto single = make_temporal_chunks(6, 21, 2, eff_ov);
  require(single.size() == 1 && single[0] == TemporalChunk{0, 6} && eff_ov == 0, "fits in 1 chunk");

  const auto multi = make_temporal_chunks(19, 21, 2, eff_ov);
  require(eff_ov == 2 && multi.size() == 5, "19 latents with batch=21 (chunk=6), ov=2 -> step=4 -> 5 chunks");
  require(multi[0] == TemporalChunk{0, 6}, "chunk 0");
  require(multi[1] == TemporalChunk{4, 6}, "chunk 1");
  require(multi[2] == TemporalChunk{8, 6}, "chunk 2");
  require(multi[3] == TemporalChunk{12, 6}, "chunk 3");
  require(multi[4] == TemporalChunk{16, 3}, "runt final chunk 4");

  const auto w1 = hann_crossfade_weights(1);
  require(w1.size() == 1 && std::abs(w1[0] - 1.0f) < 1e-6f, "fade=1 -> [1.0]");
  const auto w4 = hann_crossfade_weights(4);
  require(w4.size() == 4 && std::abs(w4[0] - 1.0f) < 1e-6f && std::abs(w4[1] - 1.0f) < 1e-6f &&
              std::abs(w4[2] - 0.0f) < 1e-6f && std::abs(w4[3] - 0.0f) < 1e-6f,
          "fade=4 middle-third shoulders");
  const auto w7 = hann_crossfade_weights(7);
  require(std::abs(w7[0] - 1.0f) < 1e-6f && std::abs(w7[3] - 0.5f) < 1e-5f && std::abs(w7[6] - 0.0f) < 1e-6f,
          "fade=7 symmetric midpoint");
}

void test_windows_and_extreme_aspect() {
  // Exact 720p latent grid: (19, 45, 80) -> scale=1.0, wh=15, ww=27, wt=5 -> 4*3*3 = 36 even windows.
  {
    const auto even = make_windows(19, 45, 80, false);
    require(even.size() == 36, "720p even window count == 36");
    const auto plan = build_window_plan(19, 45, 80, 58, false);
    require(plan.num_windows == 36, "plan num_windows");
    require(plan.total_rows == 19 * 45 * 80 + 36 * 58, "plan total_rows");
    require(plan.cu_seqlens.front() == 0 && plan.cu_seqlens.back() == plan.total_rows, "cu_seqlens bounds");
    for (int v : plan.vid_scatter_src) require(v >= 0 && v < plan.total_rows, "bijective vid scatter");
  }
  // Shifted 720p window partition
  {
    const auto odd = make_windows(19, 45, 80, true);
    const auto plan = build_window_plan(19, 45, 80, 58, true);
    int sum_tok = 0;
    for (const auto& ws : odd) sum_tok += ws.tokens();
    require(sum_tok == 19 * 45 * 80, "shifted windows partition all video tokens");
    for (int v : plan.vid_scatter_src) require(v >= 0 && v < plan.total_rows, "shifted bijective scatter");
  }
  // Extreme aspect ratios (regression guard: wh/ww never 0!)
  for (auto [t, h, w] : std::vector<std::tuple<int, int, int>>{{1, 1, 1}, {1, 1, 200}, {1, 200, 1}, {5, 2, 180}}) {
    for (bool shifted : {false, true}) {
      const auto wins = make_windows(t, h, w, shifted);
      require(!wins.empty(), "extreme aspect windows non-empty");
      int covered = 0;
      for (const auto& ws : wins) {
        require(ws.ft() > 0 && ws.fh() > 0 && ws.fw() > 0, "positive window dims");
        covered += ws.tokens();
      }
      require(covered == t * h * w, "extreme aspect exact partition");
    }
  }
}

}

int main() {
  return check::run("seedvr2_window_and_chunk", [] {
    test_round_half_to_even();
    test_padding_and_chunks();
    test_windows_and_extreme_aspect();
  });
}
