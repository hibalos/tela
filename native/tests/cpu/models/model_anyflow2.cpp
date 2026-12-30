#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/horizon_basis.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"
#include "models/h3/step_head.h"

#include <cuda_bf16.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;
struct TensorRec { std::string name; std::vector<std::int64_t> shape; float val = 0.01f; };
using MetaVec = std::vector<std::pair<std::string, std::string>>;

bool approx_eq(float a, float b) { return std::fabs(a - b) < 1e-6f; }
template <class Fn> bool fails(Fn&& fn, std::string_view needle = "") {
  const std::string err = check::error_of(fn);
  return !err.empty() && (needle.empty() || err.find(needle) != std::string::npos);
}

fs::path write_mock_st(const fs::path& path, const std::vector<TensorRec>& tensors, const MetaVec& meta = {},
                       const std::vector<std::pair<std::string, float>>& scalars = {}) {
  std::vector<std::vector<__nv_bfloat16>> storage;
  std::vector<float> sbuf;
  storage.reserve(tensors.size());
  sbuf.reserve(scalars.size());
  std::vector<std::pair<std::string, TensorView>> views;
  for (const auto& t : tensors) {
    std::size_t n = 1;
    for (std::int64_t d : t.shape) n *= std::size_t(d);
    auto& buf = storage.emplace_back(n, __float2bfloat16_rn(t.val));
    views.push_back({t.name, {Dtype::bf16, t.shape, reinterpret_cast<const std::byte*>(buf.data()), n * 2, 0}});
  }
  for (const auto& [name, val] : scalars) {
    sbuf.push_back(val);
    views.push_back({name, {Dtype::f32, {}, reinterpret_cast<const std::byte*>(&sbuf.back()), sizeof(float), 0}});
  }
  write_safetensors(path, views, meta);
  return path;
}

void push_pair(std::vector<TensorRec>& t, const std::string& stem, std::string_view d, std::string_view u, std::int64_t r) {
  t.push_back({stem + std::string(d), {8, model::hidden}});
  t.push_back({stem + std::string(u), {r, 8}});
}

fs::path write_stub_ckpt(const fs::path& path, bool audio, int pdd = 1, bool with_basis = false) {
  std::vector<TensorRec> t = {{"adaln_t_table", {model::curve_rows, model::curve_dim}, 0.f},
                              {"final_layer.video_out.weight", {std::int64_t(pdd) * model::video_in, model::hidden}}};
  if (audio) {
    t.push_back({"audio_patch_proj.weight", {model::hidden, model::audio_in}});
    t.push_back({"final_layer.audio_out.weight", {std::int64_t(pdd) * model::audio_in, model::hidden}});
  }
  MetaVec meta;
  if (pdd > 1) meta.push_back({"config", R"({"transformer":{"pdd_steps":6}})"});
  if (with_basis) {
    push_pair(t, "model.diffusion_model.proj_out.basis_proj", ".lora_A.weight", ".lora_B.weight", 4 * model::video_in);
    if (audio) push_pair(t, "model.diffusion_model.audio_proj_out.basis_proj", ".lora_A.weight", ".lora_B.weight", 4 * model::audio_in);
    meta.insert(meta.end(), {{"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"}, {"horizon_steps", "4"}});
  }
  return write_mock_st(path, t, meta);
}

fs::path write_anyflow_lora(const fs::path& path, std::string_view pfx, bool audio, bool kohya = false,
                            const MetaVec& meta = {}, const std::vector<std::pair<std::string, float>>& alphas = {}) {
  const std::string_view d = kohya ? ".lora_down.weight" : ".lora_A.weight", u = kohya ? ".lora_up.weight" : ".lora_B.weight";
  const std::string p(pfx);
  const std::int64_t inner = model::heads * model::head_dim;
  std::vector<TensorRec> t;
  for (auto [sub, r] : std::array<std::pair<std::string_view, std::int64_t>, 5>{
           {{"transformer_blocks.0.attn.to_q", inner}, {"transformer_blocks.0.attn.to_k", inner},
            {"transformer_blocks.0.attn.to_v", inner}, {"transformer_blocks.0.ff.net.0.proj", 2 * model::ffn},
            {"proj_out.basis_proj", 4 * model::video_in}}})
    push_pair(t, p + std::string(sub), d, u, r);
  if (audio) push_pair(t, p + "audio_proj_out.basis_proj", d, u, 4 * model::audio_in);
  return write_mock_st(path, t, meta, alphas);
}

void test_basis_math_oracle() {
  struct Peak { int step, idx; float v, a; };
  struct Case { float scale; std::array<float, 5> want; std::array<Peak, 4> peaks; const char* tag; };
  const std::array<Case, 2> cases = {{
      {0.6f, {1.f, 0.9689441f, 0.90566038f, 0.70588235f, 0.f},
       {{{0, 34, 0.03710778f, 0.03422377f}, {1, 69, 0.04115428f, 0.03575156f},
         {2, 105, 0.05522918f, 0.03882272f}, {3, 126, 0.11373073f, 0.06106136f}}}, "Ref2VA"},
      {0.5f, {1.f, 0.96774194f, 0.9f, 0.66666667f, 0.f},
       {{{0, 35, 0.03641828f, 0.03348360f}, {1, 71, 0.04075654f, 0.03509840f},
         {2, 108, 0.05725759f, 0.03858084f}, {3, 126, 0.12042077f, 0.06869403f}}}, "T2VA"},
  }};
  std::vector<float> cv(128), ca(128);
  for (const auto& sc : cases) {
    const auto sig = model::shifted_schedule(4, 12.f, 1.f, sc.scale);
    require(sig.size() == 5, sc.tag);
    for (std::size_t i = 0; i < 5; ++i) require(approx_eq(sig[i], sc.want[i]), sc.tag);
    for (const Peak& pk : sc.peaks)
      require(approx_eq(basis::coeffs(basis::Kind::triangular, sig[pk.step], sig[pk.step + 1], 12.f, cv, 12.f), 1.f) &&
                  approx_eq(basis::coeffs(basis::Kind::triangular, sig[pk.step], sig[pk.step + 1], 12.f, ca, 3.f), 1.f) &&
                  approx_eq(cv[pk.idx], pk.v) && approx_eq(ca[pk.idx], pk.a), sc.tag);
  }
  for (int k : {1, 16, 128, 300}) {
    std::vector<float> c(static_cast<std::size_t>(k), 0.f);
    require(approx_eq(basis::coeffs(basis::Kind::triangular, 0.8f, 0.2f, 1.f, c), 1.f) &&
                approx_eq(basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f, 12.f, c), 1.f) &&
                approx_eq(basis::coeffs(basis::Kind::triangular, 1.f, 1.f, 12.f, c), 1.f) && approx_eq(c[0], 1.f) &&
                approx_eq(basis::coeffs(basis::Kind::triangular, 0.f, 0.f, 12.f, c), 1.f) && approx_eq(c.back(), 1.f), "edge unity");
  }
  std::vector<float> pt(16), cl(16), empty_c;
  require(approx_eq(basis::coeffs(basis::Kind::triangular, 0.5f, 0.4999f, 1.0005f, pt), 1.f) &&
              approx_eq(basis::coeffs(basis::Kind::triangular, 0.5f, 0.48f, 1.05f, cl), 1.f), "Taylor boundary");
  (void)basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f, 12.f, pt);
  require(approx_eq(basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f + 5e-6f, 12.f, cl), 1.f), "clamped unity");
  for (std::size_t i = 0; i < pt.size(); ++i) require(approx_eq(pt[i], cl[i]), "clamped == exact");

  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (auto [s0, s1, sh, tag] : std::array<std::tuple<float, float, float, const char*>, 6>{{
           {0.5f, 0.501f, 12.f, "asc"}, {-0.1f, -0.2f, 12.f, "neg"}, {1.1f, 0.5f, 12.f, ">1"},
           {nan, 0.5f, 12.f, "NaN"}, {inf, 0.5f, 12.f, "Inf"}, {0.8f, 0.2f, 0.f, "sh<=0"}}})
    require(fails([&] { (void)basis::coeffs(basis::Kind::triangular, s0, s1, sh, pt); }), tag);
  require(fails([&] { (void)basis::coeffs(basis::Kind::triangular, 0.8f, 0.2f, 12.f, empty_c); }), "empty out");
}

void test_policy_prefixes_and_guards() {
  const check::ScratchDir tmp("anyflow2_policy");
  const auto linears = model::linears();
  const lora::KeyOps pol = model::lora_policy();
  const int inner = model::heads * model::head_dim;

  for (auto [raw, dst, off, swap] : std::array<std::tuple<std::string_view, std::string_view, int, bool>, 4>{{
           {"transformer_blocks.3.attn.to_q", "blocks.3.attn.qkv_proj", 0, false},
           {"transformer_blocks.3.attn.to_k", "blocks.3.attn.qkv_proj", inner, false},
           {"transformer_blocks.3.attn.to_v", "blocks.3.attn.qkv_proj", 2 * inner, false},
           {"transformer_blocks.3.ff.net.0.proj", "blocks.3.mlp.fc1", 0, true}}}) {
    const auto a = model::h3_lora_alias(raw);
    require(a && a->target_key == dst && a->row_offset == off && a->swap_up_halves == swap, std::string(raw));
  }
  for (auto [name, want] : std::array<std::pair<std::string_view, bool>, 4>{{
           {"proj_out.basis_proj.lora_A.weight", true}, {"base_model.model.audio_proj_out.basis_proj.lora_up.weight", true},
           {"proj_out.basis_proj.junk.lora_A.weight", false}, {"proj_out.basis_proj.lora_A.real.weight", true}}})
    require(model::is_h3_basis_tensor(name) == want, std::string(name));

  for (auto [tag, pfx, kohya] : std::array<std::tuple<std::string, std::string, bool>, 5>{{
           {"bare", "", false}, {"base_model", "base_model.model.", false},
           {"dm", "model.diffusion_model.", false}, {"transformer", "transformer.", false}, {"kohya", "", true}}}) {
    const fs::path lp = write_anyflow_lora(tmp.dir / ("af2_" + tag + "_ref2va.safetensors"), pfx, true, kohya, {},
                                           {{pfx + "proj_out.basis_proj.alpha", 4.f}});
    require(!model::has_dit_overlay_tensors(lp) && model::has_h3_basis_head(lp), tag);
    const lora::Stack st = lora::open(std::array{lora::File{lp, 1.f}}, linears, pol);
    const auto src = model::find_basis_source(st, lora::Apply::fold, true);
    require(src.has_value(), tag);
    basis::validate_streams(*src->file, src->path, model::basis_streams(true), 1.f);
    const basis::Meta m = basis::parse_meta(*src->file, src->path);
    require(approx_eq(m.final_step_scale, 0.6f) && m.default_steps == 4, tag);
  }

  for (const auto& [file, tensors, needle] : std::vector<std::tuple<const char*, std::vector<TensorRec>, const char*>>{
           {"peft_blk.safetensors", {{"transformer_blocks.0.attn.to_q.lora_A.real.weight", {8, model::hidden}}}, "incomplete LoRA pair"},
           {"bogus.safetensors", {{"proj_out.basis_proj.junk.lora_A.weight", {8, model::hidden}},
                                  {"proj_out.basis_proj.junk.lora_B.weight", {model::video_in, 8}}}, "0 adapter tensors matched"}}) {
    const fs::path p = write_mock_st(tmp.dir / file, tensors);
    require(fails([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, linears, pol); }, needle), file);
  }
  {
    const fs::path p = write_mock_st(tmp.dir / "peft_basis.safetensors", {{"proj_out.basis_proj.lora_A.real.weight", {8, model::hidden}}});
    require(fails([&] { basis::validate_streams(Safetensors(p), p, model::basis_streams(false), 1.f); }, "no matching up weight"), "peft_basis");
  }
  const fs::path orphan = write_mock_st(tmp.dir / "orphan.safetensors", {{"proj_out.basis_proj.lora_B.weight", {4 * model::video_in, 8}}});
  require(fails([&] { basis::validate_streams(Safetensors(orphan), orphan, model::basis_streams(false), 1.f); }, "orphaned"), "orphan");
  const fs::path bad_m = write_anyflow_lora(tmp.dir / "bad_m.safetensors", "", true, false, {{"horizon_basis", "fourier"}});
  require(fails([&] { (void)basis::parse_meta(Safetensors(bad_m), bad_m); }, "fourier"), "bad meta");

  const fs::path ckpt_va = write_stub_ckpt(tmp.dir / "va.safetensors", true), ckpt_img = write_stub_ckpt(tmp.dir / "img.safetensors", false),
                 ckpt_pdd = write_stub_ckpt(tmp.dir / "pdd.safetensors", true, 6), ckpt_self = write_stub_ckpt(tmp.dir / "self.safetensors", true, 1, true),
                 ckpt_both = write_stub_ckpt(tmp.dir / "both.safetensors", true, 6, true), af_va = write_anyflow_lora(tmp.dir / "af.safetensors", "", true),
                 af_va2 = write_anyflow_lora(tmp.dir / "af2.safetensors", "", true), af_no_aud = write_anyflow_lora(tmp.dir / "af_na.safetensors", "", false);
  model::validate_head_compat(ckpt_va, std::array{lora::File{af_va, 1.f}}, {}, {});
  model::validate_head_compat(ckpt_img, std::array{lora::File{af_va, 1.f}}, {}, {});
  model::validate_head_compat(ckpt_pdd, std::array{lora::File{af_va, 0.f}}, {}, {});
  for (const auto& [ckpt, loras, dwd, needle] : std::vector<std::tuple<fs::path, std::vector<lora::File>, fs::path, const char*>>{
           {ckpt_pdd, {{af_va, 1.f}}, {}, "PDD multi-head"}, {ckpt_va, {{af_va, 1.f}}, af_va2, "--dwd-adapter"},
           {ckpt_va, {{af_va, 1.f}, {af_va2, 1.f}}, {}, "conflicting AnyFlow 2.0"}, {ckpt_self, {{af_va, 1.f}}, {}, "already embeds"},
           {ckpt_both, {}, {}, "both PDD"}, {ckpt_va, {{af_no_aud, 1.f}}, {}, "audio_proj_out.basis_proj"},
           {ckpt_va, {{af_va, std::numeric_limits<float>::quiet_NaN()}}, {}, "non-finite"}})
    require(fails([&] { model::validate_head_compat(ckpt, loras, dwd, {}); }, needle), needle);
  {
    lora::File sigma_basis{.path = af_va, .strength = 1.f, .apply = lora::Apply::branch, .sigma = {0.5f, 1.f}};
    lora::BlockMask basis_blocks;
    basis_blocks.set(0);
    lora::File blocked_basis{.path = af_va, .strength = 1.f, .apply = lora::Apply::fold, .blocks = basis_blocks};
    require(fails([&] { model::validate_head_compat(ckpt_va, std::array{sigma_basis}, {}, {}); }, ":sigma="),
            "validate_head_compat rejects sigma-gated basis-head LoRA");
    require(fails([&] { model::validate_head_compat(ckpt_va, std::array{blocked_basis}, {}, {}); }, ":blocks="),
            "validate_head_compat rejects block-gated basis-head LoRA");
    const lora::Stack sigma_stack = lora::open(std::array{sigma_basis}, linears, pol);
    require(fails([&] { (void)model::find_basis_source(sigma_stack, lora::Apply::branch, true); }, ":sigma="),
            "find_basis_source rejects sigma-gated basis-head LoRA");
    const lora::Stack blocked_stack = lora::open(std::array{blocked_basis}, linears, pol);
    require(fails([&] { (void)model::find_basis_source(blocked_stack, lora::Apply::fold, true); }, ":blocks="),
            "find_basis_source rejects block-gated basis-head LoRA");
  }
  require(!model::find_basis_source(lora::open(std::array{lora::File{af_va, 0.f}}, linears, pol), lora::Apply::fold, true).has_value(), "strength==0");
}

void test_defaults_and_auto_preset() {
  const check::ScratchDir tmp("anyflow2_defaults");
  const fs::path def_preset = tmp.dir / "default.txt";
  std::ofstream(def_preset) << "checkpoint=base.safetensors\nlora=pika.safetensors:1\n"
                               "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0\nspark=on\n";
  model::StepHead af{.kind = model::HeadKind::horizon_basis, .default_final_step_scale = 0.6f, .default_steps = 4};
  auto is_af = [](const char* s) { return s && std::string_view(s) == "anyflow2"; };

  model::Options o0, o1 = model::parse(std::vector<std::string_view>{"steps=8", "shift=8/2"}),
                     o2 = model::parse(std::vector<std::string_view>{"knots=1.0,0.5,0.0", "sampler=lcm", "cfg=3.0"});
  require(is_af(model::apply_head_defaults(o0, af, true)) && o0.pack.sampler == model::Sampler::euler &&
              o0.cfg_scale == 1.f && o0.pack.knots.size() == 5, "default 4-step euler cfg=1");
  require(is_af(model::apply_head_defaults(o1, af, true)) && o1.pack.knots.size() == 9 &&
              approx_eq(o1.pack.knots[1], model::shifted_schedule(8, 8.f, 1.f, 0.6f)[1]), "steps=8 shift=8/2");
  require(!model::apply_head_defaults(o2, af, true) && o2.pack.knots.size() == 3 &&
              o2.pack.sampler == model::Sampler::lcm && o2.cfg_scale == 3.f, "explicit preserved");

  const std::string preset_arg = "preset=" + def_preset.string();
  auto parse_auto = [&](std::vector<std::string_view> pairs) {
    return model::parse(engine::parse_with_auto_preset(pairs, {}, true, def_preset));
  };
  model::Options m1 = parse_auto({"lora=style.safetensors:0.5", "lora=anyflow2.safetensors:1.0"});
  require(m1.auto_preset_lora_count == 1 && m1.loras.size() == 3 && !m1.has_explicit_knots && m1.is_auto_preset &&
              engine::preset_label(m1) == "default.txt (auto)" &&
              m1.loras[0].path == "pika.safetensors" && m1.loras[1].path == "style.safetensors" &&
              m1.loras[2].path == "anyflow2.safetensors" && is_af(model::apply_head_defaults(m1, af, true)) &&
              m1.pack.knots.size() == 5, "auto default.txt + style + anyflow2");
  model::Options m2 = parse_auto({"lora=none", "lora=anyflow2.safetensors:1.0"});
  require(m2.auto_preset_lora_count == 0 && m2.loras.size() == 1 && m2.loras[0].path == "anyflow2.safetensors", "lora=none");
  model::Options m3 = parse_auto({"lora=old.safetensors", "reset=on", "lora=anyflow2.safetensors:1.0"});
  require(m3.auto_preset_lora_count == 1 && m3.loras.size() == 2 && m3.loras[1].path == "anyflow2.safetensors", "reset=on");
  const model::Options ep = model::parse(engine::parse(std::vector<std::string_view>{preset_arg, "lora=anyflow2.safetensors:1.0"}));
  require(ep.auto_preset_lora_count == 0 && ep.has_explicit_knots && !ep.is_auto_preset &&
              engine::preset_label(ep) == "default.txt" && ep.pack.knots.size() == 7, "explicit preset");
}

void test_export_round_trip() {
  const check::ScratchDir tmp("anyflow2_export");
  const fs::path src = write_anyflow_lora(tmp.dir / "af2_ref2va.safetensors", "", true, false,
                                          {{"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"}, {"horizon_steps", "4"}});
  const fs::path dst = tmp.dir / "exported.safetensors";
  const Safetensors src_st(src);
  const auto streams = model::basis_streams(true);
  const basis::ExportData exp = basis::prepare_export(src_st, src, streams, 0.75f, "model.diffusion_model.");
  require(exp.specs.size() == 6 && exp.payloads.size() == 6, "6 specs/payloads");
  SafetensorsStreamWriter writer(dst, exp.specs, exp.metadata);
  for (const auto& p : exp.payloads) writer.write_host(p.data(), p.size());
  writer.finish();
  const Safetensors rt(dst);
  const basis::Meta m = basis::parse_meta(rt, dst);
  basis::validate_streams(rt, dst, streams, 1.f);
  require(m.kind == basis::Kind::triangular && approx_eq(m.final_step_scale, 0.6f) && m.default_steps == 4 &&
              approx_eq(lora::resolve_scale(rt, dst, "model.diffusion_model.proj_out.basis_proj", "", 8, 1.f), 0.75f) &&
              approx_eq(lora::resolve_scale(rt, dst, "model.diffusion_model.audio_proj_out.basis_proj", "", 8, 1.f), 0.75f) &&
              basis::prepare_export(src_st, src, std::span(streams).subspan(0, 1), 1.f, "model.diffusion_model.").specs.size() == 2,
          "export round-trip");
}

}

int main() {
  return check::run("model_anyflow2", [] {
    test_basis_math_oracle();
    test_policy_prefixes_and_guards();
    test_defaults_and_auto_preset();
    test_export_round_trip();
  });
}
