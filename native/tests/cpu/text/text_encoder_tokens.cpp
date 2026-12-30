#include "common/test_support.h"
#include "core/safetensors.h"
#include "text/tokenizer.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::text_encoder;
namespace pf = tela::model::prompt_format;
namespace fs = std::filesystem;

std::string read_text(const fs::path& path) {
  std::ifstream in(path);
  check::require(bool(in), "missing " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::uint32_t ulp_distance(float a, float b) {
  if (a == b) return 0;
  std::int32_t ia = 0, ib = 0;
  std::memcpy(&ia, &a, sizeof(ia));
  std::memcpy(&ib, &b, sizeof(ib));
  if (ia < 0) ia = std::int32_t(0x80000000u) - ia;
  if (ib < 0) ib = std::int32_t(0x80000000u) - ib;
  const std::int64_t d = std::int64_t(ia) - std::int64_t(ib);
  return std::uint32_t(d < 0 ? -d : d);
}

void write_synthetic_qwen(const fs::path& file, const std::string& lm_prefix, const std::string& vis_prefix,
                          int layers_n, int vocab_n, int hidden_n, int q_heads_n, int kv_heads_n, int head_dim_n,
                          int ffn_n, bool qk_norm, bool qkv_bias, bool final_norm, Dtype w_dtype, int vis_blocks_n,
                          int vis_hidden_n, int vis_ffn_n, bool vis_linear_fc1) {
  const std::size_t max_bytes =
      std::max<std::size_t>({std::size_t(vocab_n) * hidden_n * 2, std::size_t(ffn_n) * hidden_n * 2,
                             std::size_t(q_heads_n) * head_dim_n * hidden_n * 2,
                             std::size_t(vis_hidden_n) * 3 * 2 * 16 * 16 * 2,
                             std::size_t(vis_hidden_n) * 4 * vis_hidden_n * 4 * 2, std::size_t(2304) * vis_hidden_n * 2,
                             64});
  std::vector<std::byte> zeros(max_bytes, std::byte{0});
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add = [&](const std::string& name, Dtype dt, std::vector<std::int64_t> shape) {
    std::size_t elem_b = (dt == Dtype::bf16 || dt == Dtype::f16) ? 2 : (dt == Dtype::f32 ? 4 : 1);
    std::size_t bytes = elem_b;
    for (std::int64_t d : shape) bytes *= std::size_t(d);
    tensors.push_back({name, {dt, std::move(shape), zeros.data(), bytes}});
  };

  add(lm_prefix + "embed_tokens.weight", Dtype::bf16, {vocab_n, hidden_n});
  if (final_norm) add(lm_prefix + "norm.weight", Dtype::bf16, {hidden_n});
  const int q_dim = q_heads_n * head_dim_n;
  const int kv_dim = kv_heads_n * head_dim_n;
  for (int l = 0; l < layers_n; ++l) {
    const std::string p = lm_prefix + "layers." + std::to_string(l) + ".";
    add(p + "input_layernorm.weight", Dtype::bf16, {hidden_n});
    add(p + "post_attention_layernorm.weight", Dtype::bf16, {hidden_n});
    if (l == 0) {
      add(p + "self_attn.q_proj.weight", w_dtype, {q_dim, hidden_n});
      add(p + "self_attn.k_proj.weight", w_dtype, {kv_dim, hidden_n});
      add(p + "self_attn.v_proj.weight", w_dtype, {kv_dim, hidden_n});
      add(p + "self_attn.o_proj.weight", w_dtype, {hidden_n, q_dim});
      add(p + "mlp.gate_proj.weight", w_dtype, {ffn_n, hidden_n});
      if (qk_norm) {
        add(p + "self_attn.q_norm.weight", Dtype::bf16, {head_dim_n});
        add(p + "self_attn.k_norm.weight", Dtype::bf16, {head_dim_n});
      }
      if (qkv_bias) {
        add(p + "self_attn.q_proj.bias", Dtype::bf16, {q_dim});
        add(p + "self_attn.k_proj.bias", Dtype::bf16, {kv_dim});
        add(p + "self_attn.v_proj.bias", Dtype::bf16, {kv_dim});
      }
    }
  }
  if (vis_blocks_n > 0) {
    add(vis_prefix + "patch_embed.proj.weight", Dtype::bf16, {vis_hidden_n, 3, 2, 16, 16});
    add(vis_prefix + "pos_embed.weight", Dtype::bf16, {2304, vis_hidden_n});
    for (int b = 0; b < vis_blocks_n; ++b) {
      const std::string bp = vis_prefix + "blocks." + std::to_string(b) + ".";
      add(bp + "attn.qkv.weight", Dtype::bf16, {3 * vis_hidden_n, vis_hidden_n});
      if (b == 0) {
        if (vis_linear_fc1) add(bp + "mlp.linear_fc1.weight", Dtype::bf16, {vis_ffn_n, vis_hidden_n});
        else add(bp + "mlp.gate_proj.weight", Dtype::bf16, {vis_ffn_n, vis_hidden_n});
      }
    }
    if (vis_linear_fc1) {
      const int mcols = vis_hidden_n * 4;
      add(vis_prefix + "merger.linear_fc1.weight", Dtype::bf16, {mcols, mcols});
      for (int k = 0; k < 3; ++k) {
        add(vis_prefix + "deepstack_merger_list." + std::to_string(k) + ".linear_fc1.weight", Dtype::bf16,
            {mcols, mcols});
      }
    }
  }
  write_safetensors(file, tensors);
}

void check_config_load_and_mrope() {
  const check::ScratchDir tmp("te_config_load");

  {
    const fs::path p = tmp.dir / "qwen3vl_4b.safetensors";
    write_synthetic_qwen(p, "model.language_model.", "model.visual.", 36, 4, 2560, 32, 8, 128, 9728, true, false, true,
                         Dtype::i8, 24, 1024, 4096, true);
    const Safetensors st(p);
    check::require(is_qwen3vl_checkpoint(st) && !is_bf16_checkpoint(st), "4B int8 checkpoint detection");
    const Config cfg = Config::load(st);
    check::require(cfg.key_prefix == KeyPrefix::model_language_model && cfg.layers == 36 && cfg.hidden == 2560 &&
                       cfg.q_heads == 32 && cfg.kv_heads == 8 && cfg.head_dim == 128 && cfg.ffn == 9728 &&
                       cfg.has_qk_norm && !cfg.has_qkv_bias && cfg.has_final_norm && cfg.mrope_interleaved &&
                       cfg.rope_theta == 5e6f && cfg.vision_blocks == 24 && cfg.vision_hidden == 1024 &&
                       cfg.vision_heads == 16 && cfg.vision_head_dim == 64 && cfg.vision_ffn == 4096 &&
                       cfg.deepstack_count == 3 && cfg.deepstack_blocks[0] == 5 && cfg.deepstack_blocks[1] == 11 &&
                       cfg.deepstack_blocks[2] == 17,
                   "Qwen3-VL-4B Config::load mismatch");
  }

  {
    const fs::path p = tmp.dir / "qwen3vl_8b.safetensors";
    write_synthetic_qwen(p, "model.", "model.visual.", 36, 4, 4096, 32, 8, 128, 12288, true, false, true, Dtype::bf16,
                         27, 1152, 4304, true);
    const Safetensors st(p);
    check::require(is_qwen3vl_checkpoint(st) && is_bf16_checkpoint(st), "8B bf16 checkpoint detection");
    const Config cfg = Config::load(st);
    check::require(cfg.key_prefix == KeyPrefix::model && cfg.visual_root() == "model.visual." && cfg.hidden == 4096 &&
                       cfg.ffn == 12288 && cfg.vision_blocks == 27 && cfg.vision_hidden == 1152 &&
                       cfg.vision_head_dim == 72 && cfg.deepstack_blocks[0] == 8 && cfg.deepstack_blocks[1] == 16 &&
                       cfg.deepstack_blocks[2] == 24,
                   "Qwen3-VL-8B Config::load mismatch");
  }

  {
    const fs::path sub = tmp.dir / "qwen25vl_7b";
    fs::create_directories(sub);
    const fs::path p = sub / "model.safetensors";
    write_synthetic_qwen(p, "model.", "visual.", 28, 4, 3584, 28, 4, 128, 18944, false, true, true, Dtype::bf16, 32,
                         1280, 3420, false);
    {
      const Safetensors st(p);
      const Config cfg = Config::load(st);
      check::require(cfg.hidden == 3584 && cfg.layers == 28 && cfg.q_heads == 28 && cfg.kv_heads == 4 &&
                         cfg.ffn == 18944 && !cfg.has_qk_norm && cfg.has_qkv_bias && cfg.has_final_norm &&
                         !cfg.mrope_interleaved && cfg.rope_theta == 1e6f &&
                         cfg.mrope_section == std::array<int, 3>{16, 24, 24} && !cfg.has_vision(),
                     "Qwen2.5-VL-7B header-only Config::load mismatch");
    }
    {
      std::ofstream out(sub / "config.json");
      out << R"({"hidden_size":3584,"num_attention_heads":28,"num_key_value_heads":4,"rms_norm_eps":2e-6,"rope_theta":2000000.0,"rope_scaling":{"type":"mrope","mrope_section":[16,24,24]}})";
    }
    {
      const Safetensors st(p);
      const Config cfg = Config::load(st);
      check::require(std::abs(cfg.rms_eps - 2e-6f) < 1e-10f && cfg.rope_theta == 2e6f && !cfg.mrope_interleaved,
                     "config.json override mismatch");
    }
    {
      std::ofstream out(sub / "config.json");
      out << R"({"hidden_size":3584,"num_attention_heads":32,"num_key_value_heads":4})";
    }
    check::require(!check::error_of([&] { (void)Config::load(Safetensors(p)); }).empty(),
                   "config.json head count mismatch must fail fast");
  }

  {
    const fs::path bad_hd = tmp.dir / "bad_head_dim.safetensors";
    write_synthetic_qwen(bad_hd, "model.", "visual.", 2, 4, 512, 8, 2, 64, 1024, true, false, false, Dtype::bf16, 0, 0,
                         0, false);
    check::require(!check::error_of([&] { (void)Config::load(Safetensors(bad_hd)); }).empty(),
                   "head_dim=64 must fail fast");

    const fs::path bad_gqa = tmp.dir / "bad_gqa.safetensors";
    write_synthetic_qwen(bad_gqa, "model.", "visual.", 2, 4, 512, 7, 3, 128, 1024, true, false, false, Dtype::bf16, 0, 0,
                         0, false);
    check::require(!check::error_of([&] { (void)Config::load(Safetensors(bad_gqa)); }).empty(),
                   "non-divisible GQA 7/3 must fail fast");

    const fs::path bad_hid = tmp.dir / "bad_hidden.safetensors";
    write_synthetic_qwen(bad_hid, "model.", "visual.", 2, 4, 384, 4, 2, 128, 1024, true, false, false, Dtype::bf16, 0, 0,
                         0, false);
    check::require(!check::error_of([&] { (void)Config::load(Safetensors(bad_hid)); }).empty(),
                   "hidden%256!=0 must fail fast");

    auto write_i8_embed = [&](const fs::path& dst, std::string_view cq_json) {
      std::vector<std::byte> w(std::size_t(4) * 256, std::byte{0});
      std::vector<float> s(4, 1.0f);
      std::vector<std::pair<std::string, TensorView>> ts = {
          {"model.embed_tokens.weight", {Dtype::i8, {4, 256}, w.data(), w.size()}},
          {"model.embed_tokens.weight_scale", {Dtype::f32, {4, 1}, reinterpret_cast<const std::byte*>(s.data()), s.size() * 4}},
          {"model.embed_tokens.comfy_quant",
           {Dtype::u8, {std::int64_t(cq_json.size())}, reinterpret_cast<const std::byte*>(cq_json.data()), cq_json.size()}},
      };
      write_safetensors(dst, ts);
    };
    const fs::path bad_convrot_emb = tmp.dir / "bad_convrot_embed.safetensors";
    write_i8_embed(bad_convrot_emb, R"({"format":"int8","convrot":true})");
    const std::string cr_err = check::error_of([&] { (void)detail::read_embed_meta(Safetensors(bad_convrot_emb)); });
    check::require(!cr_err.empty(), "invalid convrot embed_tokens metadata must fail fast");
    const fs::path convrot_emb = tmp.dir / "convrot_embed.safetensors";
    write_i8_embed(convrot_emb, R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})");
    const detail::EmbedMeta cr_meta = detail::read_embed_meta(Safetensors(convrot_emb));
    check::require(cr_meta.dtype == Dtype::i8 && cr_meta.convrot_256,
                   "valid convrot-256 int8 embed_tokens must load with convrot_256=true");
    const fs::path plain_emb = tmp.dir / "plain_i8_embed.safetensors";
    write_i8_embed(plain_emb, R"({"format":"int8","convrot":false})");
    const detail::EmbedMeta pl_meta = detail::read_embed_meta(Safetensors(plain_emb));
    check::require(pl_meta.dtype == Dtype::i8 && !pl_meta.convrot_256,
                   "non-convrot int8 embed_tokens must load with convrot_256=false");
  }

  {
    Config q25{};
    q25.hidden = 3584;
    q25.head_dim = 128;
    q25.rope_theta = 1e6f;
    q25.mrope_section = {16, 24, 24};
    q25.mrope_interleaved = false;

    const std::vector<float> pos3d = {
        2.f, 5.f, 9.f,
        3.f, 7.f, 11.f,
        4.f, 8.f, 13.f,
    };
    const std::vector<float2> got = rope(pos3d, 3, q25);
    check::require(got.size() == 3 * 64, "contiguous MRoPE output size mismatch");
    for (int r = 0; r < 3; ++r) {
      for (int j = 0; j < 64; ++j) {
        const float inv = 1.0f / std::pow(1e6f, float(2 * j) / 128.0f);
        const float p = (j < 16) ? pos3d[r] : (j < 40) ? pos3d[3 + r] : pos3d[6 + r];
        const double ang = double(inv * p);
        const float wc = float(std::cos(ang)), ws = float(std::sin(ang));
        check::require(ulp_distance(got[std::size_t(r) * 64 + j].x, wc) <= 1 &&
                           ulp_distance(got[std::size_t(r) * 64 + j].y, ws) <= 1,
                       "Qwen2.5-VL contiguous MRoPE mismatch");
      }
    }

    Config q3 = Config::qwen3vl_32b();
    q3.rope_theta = 1e6f;
    const std::vector<float> pos1d = {0.f, 1.f, 2.f, 0.f, 1.f, 2.f, 0.f, 1.f, 2.f};
    const auto r_contig = rope(pos1d, 3, q25);
    const auto r_inter = rope(pos1d, 3, q3);
    for (std::size_t i = 0; i < r_contig.size(); ++i) {
      check::require(r_contig[i].x == r_inter[i].x && r_contig[i].y == r_inter[i].y,
                     "1D RoPE must be identical in contiguous and interleaved modes");
    }
    std::printf("text_encoder_tokens: Config::load (4B/8B/Qwen2.5-VL-7B/config.json/fail-fast) + contiguous MRoPE ok\n");
  }
}

void check_crush_case(const seppia::text::Tokenizer& tok, const Config& cfg, const std::string& name, const nlohmann::json& ref,
                      const std::string& prompt) {
  const auto sheet_hw = ref.at("sheet_hw").get<std::vector<int>>();
  const auto guide_hw = ref.at("guide_hw").get<std::vector<int>>();
  const int guide_frames = ref.at("guide_frames").get<int>();

  const Picture sheet{nullptr, sheet_hw[0], sheet_hw[1]};
  Clip clip{.prompt = prompt, .videos = {{.frames = {}, .has_soundtrack = true}}};
  for (int i = 0; i < guide_frames; ++i) clip.videos[0].frames.push_back(Picture{nullptr, guide_hw[0], guide_hw[1]});

  const Tokens prefix = pf::format_sheets(tok, sheet, cfg);
  const Tokens tail = pf::format_clip(tok, clip, cfg, int(prefix.ids.size()), prefix.next);

  const int ref_prefix_rows = ref.at("prefix_rows").get<int>();
  const int ref_seq_len = ref.at("seq_len").get<int>();
  check::require(int(prefix.ids.size()) == ref_prefix_rows, name + ": prefix rows mismatch");
  check::require(int(prefix.ids.size() + tail.ids.size()) == ref_seq_len, name + ": total rows mismatch");

  const auto ref_ids = ref.at("ids").get<std::vector<std::int32_t>>();
  const auto ref_tags = ref.at("tags").get<std::vector<std::uint8_t>>();
  const auto ref_pos = ref.at("positions").get<std::vector<std::vector<int>>>();
  const auto ref_grids = ref.at("grids").get<std::vector<std::vector<int>>>();

  std::vector<std::int32_t> got_ids = prefix.ids;
  got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());

  std::vector<std::uint8_t> got_tags = prefix.tags;
  got_tags.insert(got_tags.end(), tail.tags.begin(), tail.tags.end());

  std::vector<std::int32_t> got_vision = prefix.vision;
  for (std::int32_t r : tail.vision) got_vision.push_back(r + int(prefix.ids.size()));

  std::vector<std::int32_t> ref_vision;
  for (int r = 0; r < ref_seq_len; ++r) {
    const std::int32_t want_id = ref_ids[r] == -1 ? 0 : ref_ids[r];
    check::require(got_ids[r] == want_id, name + ": id mismatch at row " + std::to_string(r));
    check::require(got_tags[r] == ref_tags[r], name + ": tag mismatch at row " + std::to_string(r));
    if (ref_ids[r] == -1) ref_vision.push_back(r);
  }
  check::require(got_vision == ref_vision, name + ": vision row indices mismatch");

  std::vector<Grid> got_grids = prefix.grids;
  got_grids.insert(got_grids.end(), tail.grids.begin(), tail.grids.end());
  check::require(got_grids.size() == ref_grids.size(), name + ": grid count mismatch");
  for (std::size_t g = 0; g < got_grids.size(); ++g) {
    check::require(got_grids[g].h == ref_grids[g][0] && got_grids[g].w == ref_grids[g][1],
                   name + ": grid[" + std::to_string(g) + "] mismatch");
  }

  const int p_rows = int(prefix.ids.size()), t_rows = int(tail.ids.size());
  for (int axis = 0; axis < 3; ++axis) {
    for (int r = 0; r < p_rows; ++r) {
      check::require(prefix.positions[std::size_t(axis) * p_rows + r] == float(ref_pos[axis][r]),
                     name + ": prefix pos mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
    }
    for (int r = 0; r < t_rows; ++r) {
      check::require(tail.positions[std::size_t(axis) * t_rows + r] == float(ref_pos[axis][p_rows + r]),
                     name + ": clip pos mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
    }
  }

  const std::vector<float2> p_rope = rope(prefix, cfg);
  const std::vector<float2> t_rope = rope(tail, cfg);
  const int pairs = cfg.head_dim / 2;
  check::require(p_rope.size() == std::size_t(p_rows) * pairs && t_rope.size() == std::size_t(t_rows) * pairs,
                 name + ": rope size mismatch");

  std::uint32_t max_ulp = 0;
  float max_abs_19 = 0.f;
  for (const auto& sample : ref.at("rope_samples")) {
    const int r = sample.at("row").get<int>();
    const auto want = sample.at("cos_sin").get<std::vector<float>>();
    const float2* got_row = r < p_rows ? &p_rope[std::size_t(r) * pairs] : &t_rope[std::size_t(r - p_rows) * pairs];
    for (int j = 0; j < pairs; ++j) {
      if (j == 19) {
        const float dc = std::abs(got_row[j].x - want[2 * j]);
        const float ds = std::abs(got_row[j].y - want[2 * j + 1]);
        max_abs_19 = std::max({max_abs_19, dc, ds});
        check::require(dc <= 2e-6f && ds <= 2e-6f, name + ": rope pair 19 abs diff > 2e-6 at row=" + std::to_string(r));
      } else {
        const std::uint32_t uc = ulp_distance(got_row[j].x, want[2 * j]);
        const std::uint32_t us = ulp_distance(got_row[j].y, want[2 * j + 1]);
        max_ulp = std::max({max_ulp, uc, us});
        check::require(uc <= 1 && us <= 1,
                       name + ": rope ULP > 1 at row=" + std::to_string(r) + " pair=" + std::to_string(j));
      }
    }
  }
  std::printf("%s: %d rows (%d prefix + %d clip), %zu vision rows, max rope ULP(j!=19)=%u, max_abs(j=19)=%.2e\n",
              name.c_str(), ref_seq_len, p_rows, t_rows, got_vision.size(), max_ulp, max_abs_19);
}

struct RefTokenBuilder {
  const seppia::text::Tokenizer& tok;
  const Config& cfg;
  std::int32_t vis_start, vis_end;
  struct SpanRef { int start, count, gh, gw; };
  std::vector<std::int32_t> ids, vision;
  std::vector<std::uint8_t> tags;
  std::vector<SpanRef> spans;

  void push_text(std::string_view s) {
    const auto enc = tok.encode(s, true);
    ids.insert(ids.end(), enc.begin(), enc.end());
    tags.insert(tags.end(), enc.size(), 1);
  }

  void push_vis(int h, int w) {
    const int gh = h / cfg.patch_size, gw = w / cfg.patch_size;
    const int cnt = (gh / cfg.spatial_merge) * (gw / cfg.spatial_merge);
    ids.push_back(vis_start), tags.push_back(0);
    const int start = int(ids.size());
    ids.resize(std::size_t(start) + cnt, 0), tags.resize(std::size_t(start) + cnt, 0);
    for (int k = 0; k < cnt; ++k) vision.push_back(start + k);
    spans.push_back({start, cnt, gh, gw});
    ids.push_back(vis_end), tags.push_back(0);
  }

  std::array<std::vector<float>, 3> build_positions() const {
    const int total = int(ids.size());
    std::array<std::vector<float>, 3> pos;
    for (auto& axis : pos) axis.assign(total, 0.f);
    for (int r = 0; r < spans[0].start; ++r) pos[0][r] = pos[1][r] = pos[2][r] = float(r);
    int offset = 0;
    for (const SpanRef& sp : spans) {
      const int end = sp.start + sp.count, len_max = std::max({1, sp.gh, sp.gw}) / 2, start_next = len_max + sp.start;
      for (int r = end; r < total; ++r) pos[0][r] = pos[1][r] = pos[2][r] = float(start_next + (r - end) + offset);
      const int mh = sp.gh / cfg.spatial_merge, mw = sp.gw / cfg.spatial_merge;
      for (int r = 0; r < mh; ++r)
        for (int c = 0; c < mw; ++c) {
          const int idx = sp.start + r * mw + c;
          pos[0][idx] = float(sp.start + offset), pos[1][idx] = float(sp.start + r + offset),
          pos[2][idx] = float(sp.start + c + offset);
        }
      offset += len_max - sp.count;
    }
    return pos;
  }
};

}

int main() {
  return check::run("text_encoder_tokens", [] {
    check_config_load_and_mrope();

    const Config cfg = Config::qwen3vl_32b();
    const seppia::text::Tokenizer tok = load_tokenizer_dir(check::repo("native/assets/qwen2-tokenizer"), pf::added_tokens());
    const std::int32_t vis_start = require_token_id(tok, "<|vision_start|>");
    const std::int32_t vis_end = require_token_id(tok, "<|vision_end|>");
    check::require(vis_start == 151652 && vis_end == 151653, "vision special_id roundtrip mismatch");

    {
      const Clip rc{
          .prompt = "Replace subject in <Video 1> with <Picture 1> and <Picture 2>.",
          .prefix_segments = {"<Video 1>: ", "<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>",
                              "<Picture 1>: ", "<Picture 2>: "},
      };
      const Tokens got = pf::format_clip(tok, rc, cfg, 0, 0.f);
      std::vector<std::int32_t> want_ids;
      auto push = [&](std::string_view s) {
        const auto ids = tok.encode(s, true);
        want_ids.insert(want_ids.end(), ids.begin(), ids.end());
      };
      for (const std::string& seg : rc.prefix_segments) push(seg);
      push(rc.prompt);
      check::require(got.ids == want_ids, "prefix_segments token ids mismatch");
      check::require(got.vision.empty() && got.grids.empty(), "prefix_segments emits zero vision spans");
      check::require(got.tags.size() == want_ids.size() &&
                         std::all_of(got.tags.begin(), got.tags.end(), [](std::uint8_t v) { return v == 1; }),
                     "prefix_segments tags must all be 1");
      const int rows = int(want_ids.size());
      for (int axis = 0; axis < 3; ++axis)
        for (int r = 0; r < rows; ++r)
          check::require(got.positions[std::size_t(axis) * rows + r] == float(r), "prefix_segments 1D MRoPE mismatch");
      check::require(got.next == float(rows), "prefix_segments next position mismatch");
      std::printf("text_encoder_tokens: prefix_segments 1D MRoPE ok\n");
    }
    const Tokens no_audio = pf::format_clip(tok, Clip{.prompt = R"(a \(test\) prompt)"}, cfg, 10, 5.0f);
    const std::vector<std::int32_t> want_no_audio = tok.encode("a (test) prompt", true);
    check::require(no_audio.ids == want_no_audio, "has_soundtrack=false or escaped parens mismatch");
    check::require(no_audio.grids.empty() && no_audio.vision.empty(), "empty guide should have no vision spans");
    check::require(no_audio.next == 5.0f + float(no_audio.ids.size()), "empty guide next position mismatch");
    for (int r = 0; r < int(no_audio.ids.size()); ++r) {
      check::require(no_audio.tags[r] == 1, "text-only clip tag must be 1");
      check::require(no_audio.positions[r] == 5.0f + float(r), "text-only clip position mismatch");
    }

    {
      const Picture p1{nullptr, 128, 96}, p2{nullptr, 64, 160}, p3{nullptr, 96, 96};
      const Picture one_arr[] = {p1};
      const Tokens t_single_ref = pf::format_sheets(tok, p1, cfg);
      const Tokens t_single_span = pf::format_sheets(tok, std::span(one_arr), cfg);
      check::require(t_single_ref.ids == t_single_span.ids && t_single_ref.tags == t_single_span.tags &&
                         t_single_ref.vision == t_single_span.vision &&
                         t_single_ref.positions == t_single_span.positions && t_single_ref.next == t_single_span.next,
                     "1-picture span overload must match single-picture overload bit-for-bit");

      const Picture sheets[] = {p1, p2, p3};
      const Tokens pre = pf::format_sheets(tok, std::span(sheets), cfg);
      Clip clip{.prompt = "Blend <Picture 1>, <Picture 2>, and <Picture 3>.",
                .videos = {{.frames = {Picture{nullptr, 64, 64}, Picture{nullptr, 64, 64}}, .has_soundtrack = true}}};
      const Tokens tail = pf::format_clip(tok, clip, cfg, int(pre.ids.size()), pre.next);

      RefTokenBuilder ref{tok, cfg, vis_start, vis_end};
      ref.push_text("<Picture 1>: "), ref.push_vis(p1.h, p1.w);
      ref.push_text("<Picture 2>: "), ref.push_vis(p2.h, p2.w);
      ref.push_text("<Picture 3>: "), ref.push_vis(p3.h, p3.w);
      const int want_pre_rows = int(ref.ids.size());
      check::require(int(pre.ids.size()) == want_pre_rows && pre.ids == ref.ids && pre.tags == ref.tags &&
                         pre.vision == ref.vision,
                     "3-picture prefix token/tag/vision mismatch");
      check::require(pre.grids.size() == 3 && pre.grids[0].h == 8 && pre.grids[0].w == 6 && pre.grids[1].h == 4 &&
                         pre.grids[1].w == 10 && pre.grids[2].h == 6 && pre.grids[2].w == 6,
                     "3-picture prefix grids mismatch");

      ref.push_text("<Audio 1>: "), ref.push_text("<Video 1>: "), ref.push_text("<0.2 seconds>"), ref.push_vis(64, 64);
      ref.push_text(clip.prompt);
      std::vector<std::int32_t> got_ids = pre.ids;
      got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());
      check::require(got_ids == ref.ids, "3-picture + clip ids mismatch");

      const auto ref_pos = ref.build_positions();
      const int t_rows = int(tail.ids.size());
      for (int axis = 0; axis < 3; ++axis) {
        for (int r = 0; r < want_pre_rows; ++r)
          check::require(pre.positions[std::size_t(axis) * want_pre_rows + r] == ref_pos[axis][r],
                         "3-picture prefix MRoPE mismatch");
        for (int r = 0; r < t_rows; ++r)
          check::require(tail.positions[std::size_t(axis) * t_rows + r] == ref_pos[axis][want_pre_rows + r],
                         "3-picture clip MRoPE mismatch");
      }
      std::printf("multi-picture tokens: 3 sheets (%d prefix + %d clip = %zu rows), exact ids/tags/MRoPE ok\n",
                  want_pre_rows, t_rows, ref.ids.size());
    }

    {
      const Picture sheet{nullptr, 128, 96};
      const Tokens pre = pf::format_sheets(tok, sheet, cfg);
      Clip mv{
          .prompt = "Combine <Picture 1>, <Video 1>, <Video 2>, and <Video 3>.",
          .videos =
              {
                  {.frames = std::vector<Picture>(5, Picture{nullptr, 96, 64}), .has_soundtrack = true},
                  {.frames = std::vector<Picture>(3, Picture{nullptr, 64, 128}), .has_soundtrack = false},
                  {.frames = std::vector<Picture>(2, Picture{nullptr, 64, 64}), .has_soundtrack = true},
              },
          .standalone_audio_count = 1,
      };
      const Tokens tail = pf::format_clip(tok, mv, cfg, int(pre.ids.size()), pre.next);

      RefTokenBuilder ref{tok, cfg, vis_start, vis_end};
      ref.push_text("<Picture 1>: "), ref.push_vis(128, 96);
      ref.push_text("<Audio 1>: "), ref.push_text("<Video 1>: ");
      for (const char* t : {"<0.2 seconds>", "<1.2 seconds>", "<2.0 seconds>"}) ref.push_text(t), ref.push_vis(96, 64);
      ref.push_text("<Video 2>: ");
      for (const char* t : {"<0.2 seconds>", "<1.0 seconds>"}) ref.push_text(t), ref.push_vis(64, 128);
      ref.push_text("<Audio 2>: "), ref.push_text("<Video 3>: "), ref.push_text("<0.2 seconds>"), ref.push_vis(64, 64);
      ref.push_text("<Audio 3>: "), ref.push_text(mv.prompt);

      std::vector<std::int32_t> got_ids = pre.ids;
      got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());
      std::vector<std::uint8_t> got_tags = pre.tags;
      got_tags.insert(got_tags.end(), tail.tags.begin(), tail.tags.end());
      check::require(got_ids == ref.ids && got_tags == ref.tags, "3-video mixed-res ids/tags mismatch");
      check::require(tail.grids.size() == 6 && tail.grids[0].h == 6 && tail.grids[0].w == 4 && tail.grids[2].h == 6 &&
                         tail.grids[2].w == 4 && tail.grids[3].h == 4 && tail.grids[3].w == 8 && tail.grids[4].h == 4 &&
                         tail.grids[4].w == 8 && tail.grids[5].h == 4 && tail.grids[5].w == 4,
                     "3-video mixed-res independent odd-frame grids mismatch");

      const auto ref_pos = ref.build_positions();
      const int pre_rows = int(pre.ids.size()), t_rows = int(tail.ids.size());
      for (int axis = 0; axis < 3; ++axis)
        for (int r = 0; r < t_rows; ++r)
          check::require(tail.positions[std::size_t(axis) * t_rows + r] == ref_pos[axis][pre_rows + r],
                         "3-video MRoPE mismatch");
      std::printf(
          "multi-video tokens: 3 mixed-res odd-frame videos + standalone audio (%zu rows), exact ids/grids/MRoPE ok\n",
          ref.ids.size());
    }

    {
      const Picture scoped_sheet{nullptr, 128, 96, {}, 2};
      const Tokens pre = pf::format_sheets(tok, scoped_sheet, cfg);
      Clip w1{
          .prompt = "Beat 2 using <Picture 2>, <Audio 2>, and <Video 2>.",
          .videos = {{.frames = std::vector<Picture>(2, Picture{nullptr, 64, 64}),
                      .has_soundtrack = true,
                      .label_index = 2,
                      .audio_label_index = 2}},
      };
      const Tokens tail = pf::format_clip(tok, w1, cfg, int(pre.ids.size()), pre.next);

      RefTokenBuilder ref{tok, cfg, vis_start, vis_end};
      ref.push_text("<Picture 2>: "), ref.push_vis(128, 96);
      ref.push_text("<Audio 2>: "), ref.push_text("<Video 2>: "), ref.push_text("<0.2 seconds>"), ref.push_vis(64, 64);
      ref.push_text(w1.prompt);

      std::vector<std::int32_t> got_ids = pre.ids;
      got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());
      check::require(got_ids == ref.ids, "explicit label_index preserves <Picture 2>, <Audio 2>, and <Video 2>");
      std::printf("scoped ref labels: explicit <Picture K>, <Audio K>, <Video K> label_index ok\n");
    }

    {
      const Tokens pre = pf::format_sheets(tok, Picture{nullptr, 128, 96}, cfg);
      auto check_clip = [&](const Clip& c, auto&& build_tail, const std::string& label) {
        const Tokens tail = pf::format_clip(tok, c, cfg, int(pre.ids.size()), pre.next);
        RefTokenBuilder ref{tok, cfg, vis_start, vis_end};
        ref.push_text("<Picture 1>: "), ref.push_vis(128, 96);
        build_tail(ref);
        ref.push_text(c.prompt);
        std::vector<std::int32_t> got = pre.ids;
        got.insert(got.end(), tail.ids.begin(), tail.ids.end());
        check::require(got == ref.ids, label);
      };
      for (int n_aud : {1, 2, 3}) {
        check_clip({.prompt = "Speak with <Audio 1> <Audio 2> <Audio 3>.", .standalone_audio_count = n_aud},
                   [&](RefTokenBuilder& r) { for (int a = 1; a <= n_aud; ++a) r.push_text("<Audio " + std::to_string(a) + ">: "); },
                   "N=" + std::to_string(n_aud) + " standalone audio ids mismatch");
      }
      check_clip({.prompt = "<Video 1> <Audio 1..3>",
                  .videos = {{.frames = std::vector<Picture>(2, Picture{nullptr, 64, 64}), .has_soundtrack = true}},
                  .standalone_audio_count = 2},
                 [](RefTokenBuilder& r) {
                   r.push_text("<Audio 1>: "), r.push_text("<Video 1>: "), r.push_text("<0.2 seconds>"), r.push_vis(64, 64);
                   r.push_text("<Audio 2>: "), r.push_text("<Audio 3>: ");
                 },
                 "guide soundtrack + 2 standalone audios emit <Audio 1..3>");
      std::printf("multi-audio tokens: N=1/2/3 standalone + guide+2-audio ok\n");
    }

    const auto prompt_path = check::repo("eval/clips/crush-prompt.txt");
    const auto goldens_path = check::repo("results/R3-TE/tokens-goldens.json");
    if (fs::exists(prompt_path) && fs::exists(goldens_path)) {
      const std::string crush_prompt = read_text(prompt_path);
      const auto goldens = nlohmann::json::parse(read_text(goldens_path));
      for (const char* name : {"crush-05mp", "crush-092mp"}) {
        check_crush_case(tok, cfg, name, goldens.at(name), crush_prompt);
      }
    }
  });
}
