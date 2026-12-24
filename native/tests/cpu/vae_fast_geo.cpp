#include "check.h"
#include "models/h3/video_vae_fast.h"

#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace tela::vae;

void test_parse_config() {
  // Plain Sol-H3-VAE (24 layers, no anchor, no detail, no metadata)
  std::vector<std::string> sol_keys = {"x_embedder.weight", "proj_out.weight"};
  for (int i = 0; i < 24; ++i) sol_keys.push_back("blocks." + std::to_string(i) + ".attn.to_qkv.weight");
  const FastConfig sol = parse_fast_config(sol_keys, {}, false);
  check::require(sol.num_layers == 24, "sol num_layers");
  check::require(!sol.use_anchor && !sol.use_detail && !sol.is_int8, "sol flags");
  check::require(sol.prefix.empty(), "sol prefix");

  // CrispVAE INT8 ConvRot with tela.* metadata
  std::vector<std::string> crisp_keys = sol_keys;
  crisp_keys.push_back("anchor.query");
  crisp_keys.push_back("detail.out_conv.weight");
  std::unordered_map<std::string, std::string> meta = {
      {"tela.arch", "h3_perceiver_fast_vae"},
      {"tela.num_layers", "24"},
      {"tela.tap_at", "20"},
      {"tela.q_dil", "1,1,2,4"},
      {"tela.f_depth", "1"},
      {"tela.use_anchor", "1"},
      {"tela.use_detail", "1"},
  };
  const FastConfig crisp = parse_fast_config(crisp_keys, meta, true);
  check::require(crisp.num_layers == 24 && crisp.tap_at == 20, "crisp layers/tap");
  check::require(crisp.use_anchor && crisp.use_detail && crisp.is_int8, "crisp flags");
  check::require(crisp.f_depth == 1 && crisp.q_dil == std::vector<int>({1, 1, 2, 4}), "crisp detail config");
}

void test_geometry_invariants(int T, int H, int W) {
  const FastGeometry geo = FastGeometry::build(T, H, W);
  const int hw = H * W;
  const int nb = (T + 4) / 5;
  check::require(geo.nb == nb, "nb mismatch");
  check::require(geo.N == T * hw + nb * 5, "total N mismatch");
  check::require(geo.slot_rows == 5 * hw + 5, "slot_rows mismatch");

  for (int p = 0; p < 2; ++p) {
    const FastShiftPlan& sp = geo.shifts[p];
    // Every block must be completed exactly once, and never before its ring slot is reused.
    std::vector<int> done_count(std::size_t(nb), 0);
    std::vector<int> live_block(2, -1);
    int total_win_tokens = 0;
    for (int b = 0; b < nb; ++b) {
      const int slot = b % 2;
      check::require(live_block[slot] == -1, "ring slot overwritten while previous block still live");
      live_block[slot] = b;
      for (const FastWindowBatch& wb : sp.windows_at[std::size_t(b)]) {
        check::require(wb.gk.size() == 5 || wb.gk.size() == 10, "gk size must be 5 or 10");
        check::require(wb.segs.size() >= 2 && wb.segs.front() == 0 && wb.segs.back() == int(wb.qi.size()),
                       "segments bounds");
        total_win_tokens += int(wb.qi.size());
      }
      for (int c : sp.blocks_at[std::size_t(b)]) {
        check::require(c >= 0 && c < nb, "blocks_at range");
        check::require(live_block[c % 2] == c, "completing block not live in ring");
        live_block[c % 2] = -1;
        ++done_count[std::size_t(c)];
      }
    }
    check::require(total_win_tokens == T * hw, "windows must cover every spatial token exactly once");
    for (int c = 0; c < nb; ++c) check::require(done_count[std::size_t(c)] == 1, "each block finished once");
  }
}

}  // namespace

int main() {
  test_parse_config();
  for (int T : {5, 6, 10, 15, 31, 36}) {
    test_geometry_invariants(T, 16, 16);
    test_geometry_invariants(T, 30, 54);
    test_geometry_invariants(T, 46, 80);
  }
  std::printf("vae_fast_geo: ok\n");
  return 0;
}
