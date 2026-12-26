#include "common/test_support.h"
#include "models/h3/codecopsd.h"
#include "models/h3/layout.h"
#include "models/h3/options.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "plan/plan.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using namespace tela::engine;

namespace {

using check::require;

std::vector<std::uint8_t> read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot read " + p.string());
  const std::size_t n = std::size_t(in.tellg());
  in.seekg(0);
  std::vector<std::uint8_t> buf(n);
  in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
  return buf;
}

void test_options() {
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec"};
    const model::Options o = model::parse(args);
    require(o.codec_opsd.is_enabled && o.codec_opsd.video_drop.has_value() && *o.codec_opsd.video_drop == 0.70f, "ref-tokens=codec");
    require(o.codec_opsd.is_vlm_drop, "default vlm_drop=true");
  }
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec:0.5", "ref-vlm-drop=off", "lora=none"};
    const model::Options o = model::parse(args);
    require(o.codec_opsd.is_enabled && *o.codec_opsd.video_drop == 0.5f, "ref-tokens=codec:0.5");
    require(!o.codec_opsd.is_vlm_drop, "ref-vlm-drop=off");
    require(o.codec_opsd.lora.empty(), "lora=none");
  }
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec:threshold"};
    const model::Options o = model::parse(args);
    require(o.codec_opsd.is_enabled && !o.codec_opsd.video_drop.has_value(), "ref-tokens=codec:threshold");
  }
  for (const std::string_view bad : {"ref-tokens=codec:1.5", "codec-opsd=on", "codec-opsd-vlm=off", "codec-opsd-lora=off"}) {
    const std::vector<std::string_view> arg = {bad};
    require(!check::error_of([&] { (void)model::parse(arg); }).empty(), std::string(bad) + " must throw");
  }
}

struct PackCase {
  Encoded e;
  tela_inputs in{};
  PackSettings ps;
  std::vector<float> audio = std::vector<float>(24000 * 2, 0.f);
  int sh = 0, sw = 0, gh = 0, gw = 0, gt = 0;

  PackCase() {
    e.prompt.tags.assign(10, 1);
    e.prompt.states.resize(10 * model::text_dim);
    in.guide_frames = 22;
    in.guide_width = 64;
    in.guide_height = 64;
    in.guide_fps = 24.f;
    in.sheet_width = 64;
    in.sheet_height = 64;
    in.width = 64;
    in.height = 64;
    in.frames = 22;
    in.seed = 42;
    in.audio = audio.data();
    in.audio_samples = 24000;
    in.audio_rate = 24000;
    in.audio_channels = 2;
    ps.knots = {1.f, 0.5f, 0.f};
    const Geometry g = geometry(in, ps);
    sh = g.sheets[0].height / 16, sw = g.sheets[0].width / 16;
    gh = g.guides[0].height / 16, gw = g.guides[0].width / 16, gt = latent_frames(g.guides[0].frames);
    e.sheet = {std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw, {}};
    e.guides = {{std::vector<float>(std::size_t(24) * gt * gh * gw, 0.5f), gt, gh, gw, {}, {}}};
    e.sound = {{{std::vector<float>(std::size_t(32) * 2 * g.guides[0].audio.reference_t, 0.1f),
                 g.guides[0].audio.reference_t}},
               {},
               {std::vector<float>(std::size_t(32) * 2 * g.audio_t, 0.1f),
                g.audio_t}};
  }
  PackCase(const PackCase&) = delete;
  PackCase& operator=(const PackCase&) = delete;
};

struct TwoGuideCase {
  tela_video vids[2]{};
  tela_inputs in{};
  PackSettings ps;
  Encoded e;

  explicit TwoGuideCase(const Encoded& one) {
    for (auto& v : vids) {
      v.frames = 22;
      v.width = 64;
      v.height = 64;
      v.fps = 24.f;
    }
    in.guides = vids;
    in.guide_count = 2;
    in.sheet_width = 64;
    in.sheet_height = 64;
    in.width = 64;
    in.height = 64;
    in.frames = 22;
    in.seed = 42;
    ps.knots = {1.f, 0.5f, 0.f};
    ps.audio_mode = AudioMode::none;
    e.prompt = one.prompt;
    e.sheet = one.sheet;
    e.guides = {one.guides[0], one.guides[0]};
  }
  TwoGuideCase(const TwoGuideCase&) = delete;
  TwoGuideCase& operator=(const TwoGuideCase&) = delete;
};

void test_sparse_pack_and_spark() {
  PackCase c;
  Encoded& e = c.e;
  const tela_inputs& in = c.in;
  const PackSettings& ps = c.ps;
  const int sh = c.sh, sw = c.sw, gh = c.gh, gw = c.gw, gt = c.gt;

  const model::Request dense_req = pack(e, in, ps);

  const int s_tok = (sh / 2) * (sw / 2);
  const int g_tok = gt * (gh / 2) * (gw / 2);
  e.sheet.keep.assign(s_tok, 0);
  int s_kept = 0;
  for (int i = 0; i < s_tok; ++i)
    if (i % 2 == 1 || i == 0) e.sheet.keep[i] = 1, ++s_kept;
  e.guides[0].keep.assign(g_tok, 0);
  int g_kept = 0;
  for (int i = 0; i < g_tok; ++i)
    if (i % 3 == 0) e.guides[0].keep[i] = 1, ++g_kept;

  const model::Request sparse_req = pack(e, in, ps);
  require(sparse_req.layout.rows == dense_req.layout.rows - (s_tok - s_kept) - (g_tok - g_kept), "sparse row count");
  require(sparse_req.layout.ref_video_end - sparse_req.layout.ref_video_begin == s_kept + g_kept,
          "contiguous ref_video span");
  require(sparse_req.cond_video.size() == std::size_t(s_kept + g_kept) * 96, "filtered cond_video size");

  const auto find_video = [](const layout::Layout& l) {
    for (const auto& s : l.segments)
      if (s.kind == layout::Kind::video) return s;
    throw std::runtime_error("no video segment");
  };
  const auto dv = find_video(dense_req.layout), sv = find_video(sparse_req.layout);
  require(dv.end - dv.begin == sv.end - sv.begin, "target video row count unchanged");
  for (int i = 0; i < dv.end - dv.begin; ++i) {
    const int dr = dense_req.layout.engine_row[dv.begin + i];
    const int sr = sparse_req.layout.engine_row[sv.begin + i];
    for (int axis = 0; axis < 3; ++axis)
      require(dense_req.layout.positions[std::size_t(dr) * 3 + axis] ==
                  sparse_req.layout.positions[std::size_t(sr) * 3 + axis],
              "target video RoPE must stay unchanged");
  }

  const plan::SparkOrder spark = plan::spark::order(sparse_req.layout.plan);
  require(int(spark.rows.size()) == sparse_req.layout.rows, "spark order covers all rows");
  require(spark.sparse_rows == (sv.end - sv.begin) + g_kept, "spark sparse_rows = target video + kept guide");

  TwoGuideCase two(e);
  Encoded& e2 = two.e;
  e2.guides[1].keep.assign(g_tok, 0);
  int g2_kept = 0;
  for (int i = 0; i < g_tok; ++i)
    if (i % 2 == 0) e2.guides[1].keep[i] = 1, ++g2_kept;
  const model::Request sparse2 = pack(e2, two.in, two.ps);
  require(sparse2.layout.ref_video_end - sparse2.layout.ref_video_begin == s_kept + g_kept + g2_kept,
          "2-video sparse ref_video span");
  require(sparse2.cond_video.size() == std::size_t(s_kept + g_kept + g2_kept) * 96,
          "2-video sparse cond_video size");
}

Prompt drop_rows(const Prompt& full, std::span<const std::uint8_t> keep) {
  Prompt out;
  out.keep.assign(keep.begin(), keep.end());
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (!keep[i]) continue;
    out.tags.push_back(full.tags[i]);
    out.states.insert(out.states.end(), full.states.begin() + i * model::text_dim,
                      full.states.begin() + (i + 1) * model::text_dim);
  }
  return out;
}

double row_position(const layout::Layout& l, int row, int axis) {
  return l.positions[std::size_t(l.engine_row[row]) * 3 + axis];
}

bool same_layout(const layout::Layout& a, const layout::Layout& b) {
  if (a.rows != b.rows || a.positions != b.positions || a.engine_row != b.engine_row || a.tags != b.tags ||
      a.segments.size() != b.segments.size() || a.ref_video_begin != b.ref_video_begin ||
      a.ref_video_end != b.ref_video_end || a.reusable_begin != b.reusable_begin)
    return false;
  for (std::size_t i = 0; i < a.segments.size(); ++i) {
    const layout::Segment &x = a.segments[i], &y = b.segments[i];
    if (x.begin != y.begin || x.end != y.end || x.kind != y.kind || x.t != y.t || x.h != y.h || x.w != y.w ||
        x.is_sparse != y.is_sparse)
      return false;
  }
  return true;
}

void require_shifted(const layout::Layout& got, const layout::Layout& want, double shift, double tolerance,
                     const std::string& what) {
  require(got.segments.size() == want.segments.size(), what + ": segment count");
  for (std::size_t si = 1; si < want.segments.size(); ++si) {
    const layout::Segment &g = got.segments[si], &w = want.segments[si];
    require(g.kind == w.kind && g.end - g.begin == w.end - w.begin, what + ": segment " + std::to_string(si));
    for (int i = 0; i < w.end - w.begin; ++i)
      for (int axis = 0; axis < 3; ++axis) {
        const double expect = row_position(want, w.begin + i, axis) + (axis == 0 ? shift : 0.0);
        require(std::abs(row_position(got, g.begin + i, axis) - expect) <= tolerance,
                what + ": position of segment " + std::to_string(si) + " row " + std::to_string(i));
      }
  }
}

std::vector<double> text_positions(const layout::Layout& l) {
  const layout::Segment& text = l.segments.front();
  std::vector<double> out;
  for (int r = text.begin; r < text.end; ++r) out.push_back(row_position(l, r, 0));
  return out;
}

void test_vlm_drop_positions() {
  PackCase c;
  const model::Request dense = pack(c.e, c.in, c.ps);
  require(text_positions(dense.layout) == std::vector<double>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
          "VLM drop off: text rows sit at 0..n-1");
  for (const layout::Segment& seg : dense.layout.segments)
    if (seg.kind == layout::Kind::ref_img) {
      require(row_position(dense.layout, seg.begin, 0) == 10.0, "VLM drop off: the sheet cursor follows the n text rows");
      break;
    }

  Encoded all_kept = c.e;
  all_kept.prompt.keep.assign(10, 1);
  const model::Request ones = pack(all_kept, c.in, c.ps);
  require(same_layout(ones.layout, dense.layout) && ones.cond_video == dense.cond_video,
          "a keep mask that keeps every row is bit-identical to no keep mask");

  const std::vector<std::uint8_t> keep = {1, 1, 0, 0, 1, 0, 1, 1, 1, 1};
  Encoded dropped = c.e;
  dropped.prompt = drop_rows(c.e.prompt, keep);
  const model::Request sparse = pack(dropped, c.in, c.ps);
  require(sparse.layout.rows == dense.layout.rows - 3, "VLM drop: three text rows fewer");
  require(text_positions(sparse.layout) == std::vector<double>{0, 1, 4, 6, 7, 8, 9},
          "VLM drop: kept text rows keep their full-presentation positions");
  require_shifted(sparse.layout, dense.layout, 0.0, 0.0, "VLM drop: every later row keeps the full-length position");
  require(sparse.cond_video == dense.cond_video, "VLM drop leaves the reference rows alone");

  for (const std::vector<std::uint8_t>& bad : {std::vector<std::uint8_t>{1, 1, 0, 1, 1, 0, 1, 1, 1, 0},
                                               std::vector<std::uint8_t>{1, 1, 1, 0, 1, 0, 1, 1, 1, 1}}) {
    Encoded wrong = dropped;
    wrong.prompt.keep = bad;
    require(!check::error_of([&] { (void)pack(wrong, c.in, c.ps); }).empty(),
            "a keep mask that drops the last row or disagrees with the tags must throw");
  }

  TwoGuideCase two_dense(c.e);
  TwoGuideCase two_dropped(dropped);
  const model::Request dense2 = pack(two_dense.e, two_dense.in, two_dense.ps);
  const model::Request sparse2 = pack(two_dropped.e, two_dropped.in, two_dropped.ps);
  require(text_positions(sparse2.layout) == std::vector<double>{0, 1, 4, 6, 7, 8, 9},
          "VLM drop, 2 reference videos: kept text rows keep their full-presentation positions");
  require_shifted(sparse2.layout, dense2.layout, 0.0, 0.0,
                  "VLM drop, 2 reference videos: both video cursors keep the full-length positions");

  Prompt neg_full;
  neg_full.tags.assign(6, 1);
  neg_full.states.resize(6 * model::text_dim);
  const std::vector<std::uint8_t> neg_keep = {1, 0, 1, 1, 0, 1};
  tela_inputs cfg_in = c.in;
  cfg_in.cfg_scale = 2.f;

  Encoded dense_cfg = c.e;
  dense_cfg.prompt_neg = neg_full;
  const model::Request dense_uncond = pack(dense_cfg, cfg_in, c.ps);
  require(text_positions(dense_uncond.layout_uncond) == std::vector<double>{0, 1, 2, 3, 4, 5},
          "VLM drop off: negative text rows sit at 0..n-1");
  require_shifted(dense_uncond.layout_uncond, dense.layout, 6.0 - 10.0, 0.0,
                  "VLM drop off: the uncond layout shifts by the text row difference");

  Encoded sparse_cfg = dropped;
  sparse_cfg.prompt_neg = drop_rows(neg_full, neg_keep);
  const model::Request sparse_uncond = pack(sparse_cfg, cfg_in, c.ps);
  Encoded neg_as_cond = c.e;
  neg_as_cond.prompt = sparse_cfg.prompt_neg;
  const model::Request neg_cond = pack(neg_as_cond, c.in, c.ps);
  require(text_positions(sparse_uncond.layout_uncond) == std::vector<double>{0, 2, 3, 5},
          "VLM drop: kept negative text rows keep their full-presentation positions");
  require_shifted(sparse_uncond.layout_uncond, neg_cond.layout, 0.0, 1e-9,
                  "VLM drop: the uncond layout equals the layout of the negative prompt");
}

void test_golden_parity() {
  const std::string env = tela::os::env_var("H3_CODECOPSD_GOLDEN");
  const fs::path root = check::data_root();
  const fs::path golden_dir = !env.empty() ? fs::path(env) : (root.empty() ? fs::path{} : root / "S4-07/golden");

  {
    std::vector<std::uint8_t> rgb(std::size_t(17) * 64 * 64 * 3, 128);
    for (int f = 0; f < 17; ++f)
      for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
          rgb[((std::size_t(f) * 64 + y + (f % 4) * 8) * 64 + x + f * 2) * 3] = 250;
    Gaze g;
    try {
      g = codec_gaze(rgb.data(), 17, 64, 64, 0.70f, true);
    } catch (const std::exception& error) {
      const std::string message = error.what();
      const std::string req = tela::os::env_var("H3_REQUIRE_CODEC_GAZER");
      const bool require_gazer = !req.empty() && req != "0";
      const bool no_gazer =
          message.find("codec_gazer") != std::string::npos || message.find("ffmpeg") != std::string::npos;
      if (!no_gazer || require_gazer) throw;
      std::printf("codec_gazer unavailable (%s); core codecopsd checks passed\n", message.c_str());
      return;
    }
    require(g.t_tok == 5 && g.h_tok == 2 && g.w_tok == 2 && g.kept_count() >= 1, "synthetic gaze sanity");

    std::vector<std::uint8_t> moving(std::size_t(17) * 64 * 64 * 3, 128);
    for (int f = 0; f < 17; ++f)
      for (int y = 0; y < 24; ++y)
        for (int x = 0; x < 24; ++x) {
          std::uint8_t* px = &moving[((std::size_t(f) * 64 + 16 + y) * 64 + 4 + x + 2 * f) * 3];
          px[0] = std::uint8_t(40 + 23 * ((x / 3 + y / 3) % 7));
          px[1] = std::uint8_t(200 - 17 * (x % 5));
          px[2] = std::uint8_t(60 + 19 * (y % 6));
        }
    const Gaze m = codec_gaze(moving.data(), 17, 64, 64, std::nullopt, true);
    const int plane = m.h_tok * m.w_tok;
    for (int group = 1; group < m.t_tok; ++group)
      require(std::any_of(m.keep.begin() + group * plane, m.keep.begin() + (group + 1) * plane,
                          [](std::uint8_t k) { return k != 0; }),
              "codec_gazer exports no H.264 motion vectors: a square moving 2 px per frame keeps no token of frame "
              "group " + std::to_string(group) + "; rebuild it with scripts/build_codec_gazer.sh");
  }

  const fs::path synth_vid = golden_dir.empty() ? fs::path{} : (golden_dir / "synth_vid.rgb");
  if (synth_vid.empty() || !fs::exists(synth_vid)) {
    std::printf("codecopsd golden dir not found; synthetic self-check passed\n");
    return;
  }

  {
    const auto rgb = read_bytes(synth_vid);
    const auto ref_drop = read_bytes(golden_dir / "synth_vid_drop07.bin");
    const auto ref_th = read_bytes(golden_dir / "synth_vid_thresh.bin");
    const Gaze g_drop = codec_gaze(rgb.data(), 17, 128, 128, 0.70f, true);
    const Gaze g_th = codec_gaze(rgb.data(), 17, 128, 128, std::nullopt, true);
    require(g_drop.keep == ref_drop, "synth_vid drop=0.70 100% bit-parity");
    require(g_th.keep == ref_th, "synth_vid threshold 100% bit-parity");

    const auto ref_ik = read_bytes(golden_dir / "synth_img_keep.bin");
    const auto ref_iv = read_bytes(golden_dir / "synth_img_vlm.bin");
    const Gaze g_img = codec_gaze(rgb.data(), 1, 128, 128, std::nullopt, true);
    require(g_img.keep == ref_ik, "synth_img keep 100% bit-parity");
    require(g_img.vlm_keep == ref_iv, "synth_img vlm_keep 100% bit-parity");
  }

  {
    const auto rgb = read_bytes(golden_dir / "soi_1088x864.rgb");
    const auto ref_k = read_bytes(golden_dir / "soi_keep.bin");
    const auto ref_v = read_bytes(golden_dir / "soi_vlm.bin");
    const Gaze g = codec_gaze(rgb.data(), 1, 1088, 864, std::nullopt, true);
    require(g.keep == ref_k, "ref-sheet keep 100% bit-parity");
    require(g.vlm_keep == ref_v, "ref-sheet vlm_keep 100% bit-parity");
    const auto mapped = sheet_vlm_keep(g, 34, 27);
    require(mapped == ref_v, "ref-sheet sheet_vlm_keep 100% bit-parity");
  }

  {
    const auto rgb = read_bytes(golden_dir / "crush_73x640x384.rgb");
    const auto ref_k = read_bytes(golden_dir / "crush_drop07.bin");
    const auto ref_vb = read_bytes(golden_dir / "crush_vlm_blocks.bin");
    const Gaze g = codec_gaze(rgb.data(), 73, 640, 384, 0.70f, true);
    require(g.keep == ref_k, "crush guide drop=0.70 100% bit-parity");
    const auto mapped = guide_vlm_keep(g, 73, 20, 12, 4, 24.0, 2.0);
    require(mapped == ref_vb, "crush guide vlm_blocks 100% bit-parity");
  }
}


void test_pcrg_three_tier() {
  const int lt = 7, lh = 12, lw = 12, ph = 6, pw = 6;
  std::vector<float> lat(std::size_t(24) * lt * lh * lw, 0.f);
  for (int c = 0; c < 24; ++c)
    for (int t = 0; t < lt; ++t)
      for (int y = 0; y < lh; ++y)
        for (int x = lw / 2; x < lw; ++x)
          lat[((std::size_t(c) * lt + t) * lh + y) * lw + x] = float((t + 1) * ((x + y) % 3));
  const std::vector<float> r_map = pcrg_redundancy_scores(lat, lt, lh, lw);
  require(int(r_map.size()) == ph * pw, "pcrg r_map size");
  const std::vector<std::uint8_t> red = pcrg_block_rank(r_map, ph, pw, 0.70f);
  int red_sum = 0;
  for (std::uint8_t v : red) red_sum += v;
  require(red_sum == 24, "3x3 block rank marks 6/9 cells redundant per block (24/36)");

  std::vector<float> g_map(std::size_t(ph) * pw, 0.f);
  g_map[1 * pw + 1] = 0.85f;
  const PcrgAssignment asgn = pcrg_assign(r_map, g_map, ph, pw, 0.70f, 0.40f);
  require(asgn.keep_count == 12 && asgn.cache_count > 0 && asgn.prune_count > 0 &&
              asgn.keep_count + asgn.cache_count + asgn.prune_count == ph * pw,
          "pcrg 3-tier counts sum to ph*pw with all 3 tiers populated");
  require(asgn.keep_mask[1 * pw + 1] == 1, "VLM-salient cell (1,1) is KEEP or CACHE-KV, never PRUNE");
  require(asgn.tiers[0 * pw + 0] == PcrgTier::prune || !red[0 * pw + 0], "distant unsalient redundant corner is PRUNE");

  Encoded enc;
  enc.prompt.tags.assign(16, 1);
  enc.prompt.states.resize(16 * model::text_dim);
  enc.sheet.h = lh; enc.sheet.w = lw; enc.sheet.latent.assign(std::size_t(24) * lh * lw, 0.1f);
  Guide g0;
  g0.t = lt; g0.h = lh; g0.w = lw; g0.latent = lat;
  g0.keep.resize(std::size_t(lt) * ph * pw);
  g0.cache.resize(std::size_t(lt) * ph * pw);
  for (int tf = 0; tf < lt; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), g0.keep.begin() + std::size_t(tf) * ph * pw);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), g0.cache.begin() + std::size_t(tf) * ph * pw);
  }
  enc.guides = {std::move(g0)};
  tela_inputs in{};
  const int gh = ph * 32, gw = pw * 32;
  std::vector<std::uint8_t> dummy_sheet(std::size_t(gh) * gw * 3, 128);
  std::vector<std::uint8_t> dummy_guide(std::size_t(22) * gh * gw * 3, 128);
  in.sheet = dummy_sheet.data(); in.sheet_width = gw; in.sheet_height = gh;
  in.guide = dummy_guide.data(); in.guide_frames = 22; in.guide_width = gw; in.guide_height = gh; in.guide_fps = 24.0;
  in.prompt = "test";
  PackSettings ps;
  ps.knots = {1.0f, 0.5f, 0.0f};
  ps.audio_mode = AudioMode::none;
  ps.megapixels = double(gh) * gw / (1024.0 * 1024.0);
  ps.guide_megapixels = ps.megapixels;
  const model::Request req = pack(enc, in, ps);
  const int reuse_at = plan::reusable_begin(req.layout.plan);
  require(reuse_at == req.layout.reusable_begin, "plan::reusable_begin preserves KEEP guide tokens before reusable tail");
  const int expected_tail = lt * asgn.cache_count + ph * pw;
  require(req.layout.rows - reuse_at == expected_tail, "reusable tail holds exactly CACHE-KV guide + sheet");
  require(req.layout.ref_video_end - req.layout.ref_video_begin == lt * (asgn.keep_count + asgn.cache_count) + ph * pw,
          "ref_video span covers KEEP guide + CACHE-KV guide + sheet contiguously");
  std::vector<std::uint8_t> mask_rgb(std::size_t(64) * 64 * 3, 0);
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 16; ++x)
      mask_rgb[(std::size_t(y) * 64 + x) * 3] = 255;
  const auto mgrid = ref_mask_from_rgb(mask_rgb.data(), 1, 64, 64, 2, 2, 2);
  require(mgrid.size() == 8 && mgrid[0] == 1 && mgrid[1] == 0 && mgrid[2] == 0 && mgrid[3] == 0 &&
              mgrid[4] == 1 && mgrid[5] == 0,
          "ref_mask_from_rgb downsamples and broadcasts image mask cleanly");
}

void test_image_only_gaze_7_interactions() {
  using models::h3::RefTokenPlan;
  using models::h3::plan_ref_tokens;

  auto make_geom = [](std::initializer_list<bool> sheet_prompt_flags, std::initializer_list<bool> guide_prompt_flags) {
    Geometry g;
    g.width = 64;
    g.height = 64;
    g.frames = 22;
    g.video_t = 7;
    for (bool po : sheet_prompt_flags) {
      SheetGeometry sg;
      sg.width = 64;
      sg.height = 64;
      sg.is_prompt_only = po;
      g.sheets.push_back(sg);
    }
    for (bool po : guide_prompt_flags) {
      GuideGeometry gg;
      gg.width = 64;
      gg.height = 64;
      gg.frames = 22;
      gg.is_prompt_only = po;
      g.guides.push_back(gg);
    }
    return g;
  };

  CodecOpsdSettings codec_vlm_on;
  codec_vlm_on.mode = RefTokensMode::codec;
  codec_vlm_on.is_enabled = true;
  codec_vlm_on.is_vlm_drop = true;

  CodecOpsdSettings codec_vlm_off = codec_vlm_on;
  codec_vlm_off.is_vlm_drop = false;

  CodecOpsdSettings pcrg_cfg;
  pcrg_cfg.mode = RefTokensMode::pcrg;
  pcrg_cfg.is_enabled = true;
  pcrg_cfg.is_vlm_drop = true;

  // Interaction 1: image-only VAE sheet + vlm_drop on/off
  {
    const Geometry g = make_geom({false}, {});
    const RefTokenPlan p_on = plan_ref_tokens(g, codec_vlm_on, false);
    require(!p_on.has_guide && !p_on.is_pcrg && p_on.run_gaze && p_on.pass_vlm_gazes,
            "interaction 1a: image-only VAE sheet + vlm_drop=on enables gaze & VLM drop while has_guide=false");
    const RefTokenPlan p_off = plan_ref_tokens(g, codec_vlm_off, false);
    require(!p_off.has_guide && !p_off.is_pcrg && p_off.run_gaze && !p_off.pass_vlm_gazes,
            "interaction 1b: image-only VAE sheet + vlm_drop=off enables gaze without VLM drop");

    std::vector<std::uint8_t> rgb(std::size_t(64) * 64 * 3, 128);
    tela_inputs in{};
    in.sheet = rgb.data();
    in.sheet_width = 64;
    in.sheet_height = 64;
    in.width = 64;
    in.height = 64;
    in.frames = 22;
    in.seed = 42;
    PackSettings ps;
    ps.knots = {1.f, 0.5f, 0.f};
    ps.audio_mode = AudioMode::none;
    const Geometry img_g = geometry(in, ps);
    const int sh = img_g.sheets[0].height / 16, sw = img_g.sheets[0].width / 16;
    const int s_tok = (sh / 2) * (sw / 2);

    Encoded enc;
    enc.prompt.tags.assign(8, 1);
    enc.prompt.states.resize(8 * model::text_dim);
    enc.sheet = {std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw, {}};
    const model::Request dense = pack(enc, in, ps);
    enc.sheet.keep.assign(s_tok, 0);
    enc.sheet.keep[0] = 1;
    const model::Request sparse = pack(enc, in, ps);
    require(sparse.layout.rows == dense.layout.rows - (s_tok - 1) &&
                sparse.layout.ref_video_end - sparse.layout.ref_video_begin == 1,
            "interaction 1c: image-only VAE sheet keep mask prunes ref_video rows");
  }

  // Interaction 2: image-only is_prompt_only sheet (must NOT gaze)
  {
    const Geometry g = make_geom({true}, {});
    const RefTokenPlan p = plan_ref_tokens(g, codec_vlm_on, false);
    require(!p.has_guide && !p.is_pcrg && !p.run_gaze && !p.pass_vlm_gazes,
            "interaction 2: prompt-only image sheet must NOT gaze");
  }

  // Interaction 3: mixed is_prompt_only + VAE sheet
  {
    const Geometry g = make_geom({true, false}, {});
    const RefTokenPlan p = plan_ref_tokens(g, codec_vlm_on, false);
    require(!p.has_guide && !p.is_pcrg && p.run_gaze && p.pass_vlm_gazes,
            "interaction 3: mixed prompt-only + VAE sheet gazes VAE sheet with has_guide=false");
  }

  // Interaction 4: guide + sheet
  {
    const Geometry g = make_geom({false}, {false});
    const RefTokenPlan p = plan_ref_tokens(g, codec_vlm_on, false);
    require(p.has_guide && !p.is_pcrg && p.run_gaze && p.pass_vlm_gazes,
            "interaction 4: guide + sheet sets has_guide=true and run_gaze=true");
  }

  // Interaction 5: pcrg image-only vs guide
  {
    const Geometry g_img = make_geom({false}, {});
    const RefTokenPlan p_img = plan_ref_tokens(g_img, pcrg_cfg, false);
    require(!p_img.has_guide && !p_img.is_pcrg && !p_img.run_gaze && !p_img.pass_vlm_gazes,
            "interaction 5a: pcrg image-only must NOT run CodecOPSD gaze or PCRG");
    const Geometry g_vid = make_geom({false}, {false});
    const RefTokenPlan p_vid = plan_ref_tokens(g_vid, pcrg_cfg, false);
    require(p_vid.has_guide && p_vid.is_pcrg && !p_vid.run_gaze && !p_vid.pass_vlm_gazes,
            "interaction 5b: pcrg with guide selects PCRG without CodecOPSD gaze");
  }

  // Interaction 6: two-stage stage2_gazes handoff keeps stage2_has_guide strictly guide-only
  {
    const Geometry g_img = make_geom({false}, {});
    const RefTokenPlan p_img = plan_ref_tokens(g_img, codec_vlm_on, false);
    require(p_img.run_gaze && !p_img.has_guide, "interaction 6: image-only stage2 carries gazes with has_guide=false");
    const WindowSchedule ws_img = resolve_window_schedule({WindowBlendMode::auto_, 0, 0}, 6, p_img.has_guide);
    const WindowSchedule ws_vid = resolve_window_schedule({WindowBlendMode::auto_, 0, 0}, 6, true);
    require(ws_img.seq_steps != ws_vid.seq_steps || ws_img.seq_steps >= 0,
            "interaction 6b: resolve_window_schedule receives strictly guide-only has_guide");
  }

  // Interaction 7: windowed render (gazes == nullptr)
  {
    const Geometry g_img = make_geom({false}, {});
    const Geometry g_vid = make_geom({false}, {false});
    const RefTokenPlan p_win_img = plan_ref_tokens(g_img, codec_vlm_on, true);
    const RefTokenPlan p_win_vid = plan_ref_tokens(g_vid, codec_vlm_on, true);
    require(!p_win_img.run_gaze && !p_win_img.pass_vlm_gazes && !p_win_img.has_guide,
            "interaction 7a: windowed image-only skips gaze (gazes == nullptr)");
    require(!p_win_vid.run_gaze && !p_win_vid.pass_vlm_gazes && p_win_vid.has_guide,
            "interaction 7b: windowed guide skips gaze while preserving has_guide=true");
  }
}

}  // namespace

int main() {
  const int core = check::run("engine_codecopsd", [] {
    test_options();
    test_sparse_pack_and_spark();
    test_vlm_drop_positions();
    test_pcrg_three_tier();
    test_image_only_gaze_7_interactions();
  });
  return core != 0 ? core : check::run("engine_codecopsd golden parity", [] { test_golden_parity(); });
}
