#include "common/test_support.h"
#include "models/h3/video_vae_fast.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace tela::vae;

template <class Fn>
void require_throws(Fn&& fn, const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  check::require(threw, what);
}

void test_parse_config() {
  std::vector<std::string> sol_keys = {"x_embedder.weight", "proj_out.weight"};
  for (int i = 0; i < 24; ++i) sol_keys.push_back("blocks." + std::to_string(i) + ".attn.to_qkv.weight");
  const FastConfig sol = parse_fast_config(sol_keys, {}, false);
  check::require(sol.num_layers == 24, "sol num_layers");
  check::require(!sol.use_anchor && !sol.use_detail && !sol.is_int8, "sol flags");
  check::require(sol.prefix.empty(), "sol prefix");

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

  std::vector<std::string> pref_keys;
  for (const std::string& k : crisp_keys) pref_keys.push_back("decoder." + k);
  const FastConfig pref = parse_fast_config(pref_keys, meta, true);
  check::require(pref.prefix == "decoder.", "decoder prefix");
  check::require(pref.num_layers == 24 && pref.use_anchor && pref.use_detail, "pref flags");

  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.num_layers", "abc"}}, false); }, "bad num_layers");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.num_layers", " 24"}}, false); }, "leading ws");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.num_layers", "0"}}, false); }, "zero num_layers");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.q_dil", "1,0"}}, false); }, "zero dilation");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.q_dil", "1,1,2,4,"}}, false); }, "trailing comma");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.use_anchor", "maybe"}}, false); }, "bad bool");
  require_throws([&] { (void)parse_fast_config(sol_keys, {{"tela.tap_at", "24"}}, false); }, "tap_at oob");

  std::vector<std::string> gap_keys = {"blocks.0.attn.to_qkv.weight", "blocks.2.attn.to_qkv.weight"};
  require_throws([&] { (void)parse_fast_config(gap_keys, {{"tela.num_layers", "3"}}, false); }, "non-contiguous blocks");
}

void test_geometry_invariants(int T, int H, int W) {
  const FastGeometry geo = FastGeometry::build(T, H, W);
  const int hw = H * W;
  const int nb = (T + 4) / 5;
  check::require(geo.nb == nb, "nb mismatch");
  check::require(geo.N == T * hw + nb * 5, "total N mismatch");
  check::require(geo.slot_rows == 5 * hw + 5, "slot_rows mismatch");
  check::require(geo.max_win_rows > 0, "max_win_rows positive");

  for (int p = 0; p < 2; ++p) {
    const FastShiftPlan& sp = geo.shifts[p];
    std::vector<int> done_count(std::size_t(nb), 0);
    std::vector<int> live_block(2, -1);
    std::vector<int> tok_seen(std::size_t(T) * hw, 0);

    for (int b = 0; b < nb; ++b) {
      const int slot = b % 2;
      check::require(live_block[slot] == -1, "ring slot overwritten while previous block still live");
      live_block[slot] = b;

      for (const FastWindowSpan& wb : sp.windows_at[std::size_t(b)]) {
        check::require(wb.gk_count == 5 || wb.gk_count == 10, "gk_count must be 5 or 10");
        check::require(wb.qi_off >= 0 && wb.qi_off + wb.qi_count <= int(geo.flat_qi.size()), "qi bounds");
        check::require(wb.segs_off >= 0 && wb.segs_off + wb.segs_count <= int(geo.flat_segs.size()), "segs bounds");
        check::require(wb.gk_off >= 0 && wb.gk_off + wb.gk_count <= int(geo.flat_gk.size()), "gk bounds");
        check::require(wb.segs_count >= 2 && geo.flat_segs[std::size_t(wb.segs_off)] == 0 &&
                           geo.flat_segs[std::size_t(wb.segs_off + wb.segs_count - 1)] == wb.qi_count,
                       "segments bounds");
        check::require(wb.qi_count <= geo.max_win_rows, "qi_count <= max_win_rows");

        for (int i = 0; i < wb.qi_count; ++i) {
          const int ring_idx = geo.flat_qi[std::size_t(wb.qi_off + i)];
          const int r_slot = ring_idx / geo.slot_rows;
          const int r_off = ring_idx % geo.slot_rows;
          check::require(r_slot == 0 || r_slot == 1, "ring slot in range");
          const int blk = live_block[std::size_t(r_slot)];
          check::require(blk >= 0, "referencing non-live ring slot");
          const int lt = r_off / hw;
          const int sp_idx = r_off % hw;
          const int t = blk * 5 + lt;
          check::require(t < T, "token t in range");
          ++tok_seen[std::size_t(t) * hw + sp_idx];
        }
        for (int g = 0; g < wb.gk_count; ++g) {
          const int g_idx = geo.flat_gk[std::size_t(wb.gk_off + g)];
          const int r_slot = g_idx / geo.slot_rows;
          check::require((r_slot == 0 || r_slot == 1) && live_block[std::size_t(r_slot)] >= 0, "gk live slot");
        }
      }
      for (int c : sp.blocks_at[std::size_t(b)]) {
        check::require(c >= 0 && c < nb, "blocks_at range");
        check::require(live_block[std::size_t(c % 2)] == c, "completing block not live in ring");
        live_block[std::size_t(c % 2)] = -1;
        ++done_count[std::size_t(c)];
      }
    }
    for (int c = 0; c < nb; ++c) check::require(done_count[std::size_t(c)] == 1, "each block finished once");
    for (int seen : tok_seen) check::require(seen == 1, "every spatial token covered exactly once");
  }
}

void test_measure_scratch() {
  FastConfig sol{};
  FastConfig crisp_bf16{};
  crisp_bf16.use_anchor = true;
  crisp_bf16.use_detail = true;
  FastConfig crisp_int8 = crisp_bf16;
  crisp_int8.is_int8 = true;

  for (const FastConfig* cfg : {&sol, &crisp_bf16, &crisp_int8}) {
    const std::size_t res_still = measure_fast_scratch(*cfg, 1, 16, 16, true, false);
    const std::size_t str_still = measure_fast_scratch(*cfg, 1, 16, 16, false, false);
    const std::size_t res_vid = measure_fast_scratch(*cfg, 12, 30, 54, true, false);
    const std::size_t str_vid = measure_fast_scratch(*cfg, 12, 30, 54, false, false);
    const std::size_t res_f32 = measure_fast_scratch(*cfg, 12, 30, 54, true, true);
    const std::size_t res_736 = measure_fast_scratch(*cfg, 37, 46, 80, true, false);
    const std::size_t res_736_f32 = measure_fast_scratch(*cfg, 37, 46, 80, true, true);
    check::require(res_still > str_still && str_still > 0, "still scratch ordering");
    check::require(res_vid > str_vid && str_vid > 0, "video scratch ordering");
    check::require(res_f32 == res_vid, "480p f32 fits inside u8 scratch");
    check::require(res_736_f32 == res_736, "736p f32 fits inside u8 scratch");
  }
}

}

int main() {
  return check::run("vae_fast_geo", [] {
    test_parse_config();
    for (int T : {1, 2, 3, 4, 5, 6, 7, 12, 17, 37, 72}) {
      test_geometry_invariants(T, 16, 16);
      test_geometry_invariants(T, 30, 54);
      test_geometry_invariants(T, 46, 80);
    }
    test_measure_scratch();
  });
}
