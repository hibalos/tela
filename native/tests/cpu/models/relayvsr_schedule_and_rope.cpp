#include "common/test_support.h"

#include "models/relayvsr/schedule.h"

#include <cmath>
#include <vector>

namespace {

using check::require;
using namespace tela::models::relayvsr;

void test_keyframes_and_sizes() {
  require((relay_keyframes(1) == std::vector<int>{0}), "T=1");
  require((relay_keyframes(2) == std::vector<int>{0, 1}), "T=2");
  require((relay_keyframes(15) == std::vector<int>{0, 14}), "T=15");
  require((relay_keyframes(16) == std::vector<int>{0, 15}), "T=16");
  require((relay_keyframes(17) == std::vector<int>{0, 15, 16}), "T=17");
  require((relay_keyframes(73) == std::vector<int>{0, 15, 30, 45, 60, 72}), "T=73");
  require((relay_keyframes(10, 4) == std::vector<int>{0, 4, 8, 9}), "custom interval=4");

  require((relay_latent_size(736, 1312, 8) == std::pair<int, int>{92, 164}), "736x1312");
  require((relay_latent_size(480, 832, 8) == std::pair<int, int>{60, 104}), "480x832");
  require((relay_latent_size(100, 101, 8) == std::pair<int, int>{14, 14}), "odd 100x101");
  require((relay_latent_size(1122, 1402, 8) == std::pair<int, int>{142, 176}), "1122x1402");

  require(relay_chunk_size(6, 46, 82) == 6, "73f single chunk");
  require(relay_chunk_size(15, 46, 82) == 15, "15 KFs <= 8+7 single chunk");
  require(relay_chunk_size(16, 46, 82) == 8, "16 KFs > 8+7 chunks at 8");
}

void test_sinusoidal_and_rope() {
  const auto s = sinusoidal_embedding_1d_f32(256, 1000.0f);
  require(s.size() == 256, "sinusoidal len");
  require(std::fabs(s[0] - std::cos(1000.0f)) < 1e-5f, "[cos, sin] order: cos(t*1) first");
  require(std::fabs(s[128] - std::sin(1000.0f)) < 1e-5f, "[cos, sin] order: sin(t*1) at half");

  const auto dit_r = build_dit_rope_3d(2, 3, 4);
  require(dit_r.size() == std::size_t(2 * 3 * 4 * 64), "DiT RoPE size");
  for (const float2& cs : dit_r) {
    const float n2 = cs.x * cs.x + cs.y * cs.y;
    require(std::fabs(n2 - 1.0f) < 1e-5f, "DiT RoPE unit norm");
  }
  const float2 t1_f0 = dit_r[(1 * 3 * 4 + 0) * 64 + 0];
  require(std::fabs(t1_f0.x - std::cos(1.0f)) < 1e-6f && std::fabs(t1_f0.y - std::sin(1.0f)) < 1e-6f, "DiT t=1 omega=1");
  const float2 h2_f0 = dit_r[(0 * 3 * 4 + 2 * 4 + 0) * 64 + 22];
  require(std::fabs(h2_f0.x - std::cos(2.0f)) < 1e-6f && std::fabs(h2_f0.y - std::sin(2.0f)) < 1e-6f, "DiT h=2 omega=1");
  const float2 w3_f0 = dit_r[(0 * 3 * 4 + 0 * 4 + 3) * 64 + 43];
  require(std::fabs(w3_f0.x - std::cos(3.0f)) < 1e-6f && std::fabs(w3_f0.y - std::sin(3.0f)) < 1e-6f, "DiT w=3 omega=1");

  const auto fl0 = build_flash_rope_3d(0, 4, 5);
  const auto flm = build_flash_rope_3d(-1, 4, 5);
  require(fl0.size() == std::size_t(4 * 5 * 32) && flm.size() == fl0.size(), "Flash RoPE size");
  require(std::fabs(fl0[0].x - 1.0f) < 1e-6f && std::fabs(fl0[0].y) < 1e-6f, "Flash t=0 identity");
  require(std::fabs(flm[0].x - std::cos(-1.0f)) < 1e-6f && std::fabs(flm[0].y - std::sin(-1.0f)) < 1e-6f,
          "Flash t=-1 rotation");
  const float2 fh3 = flm[(3 * 5 + 0) * 32 + 8];
  require(std::fabs(fh3.x - std::cos(3.0f)) < 1e-6f && std::fabs(fh3.y - std::sin(3.0f)) < 1e-6f, "Flash h=3");
}

}

int main() {
  return check::run("relayvsr_schedule_and_rope", [] {
    test_keyframes_and_sizes();
    test_sinusoidal_and_rope();
  });
}
