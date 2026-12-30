#include "common/bf16_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/dial.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"
#include "spec/render_spec.h"

#include <array>
#include <cmath>
#include <filesystem>

using namespace tela;
namespace fs = std::filesystem;
using check::require;

namespace {

constexpr std::array<std::string_view, 1> k_fake_shift = {"proj.shift"}, k_fake_bias = {"proj.bias"};
constexpr dial::Schema k_fake_schema{64, "fake_model", k_fake_shift, k_fake_bias};

void write_st(const fs::path& p, std::string_view name, const std::vector<float>& v, std::string fam = "MiniMax H3",
              Dtype dt = Dtype::bf16, std::vector<std::int64_t> shape = {}) {
  fs::create_directories(p.parent_path());
  std::vector<__nv_bfloat16> bf(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) bf[i] = __float2bfloat16_rn(v[i]);
  if (shape.empty()) shape = {std::int64_t(v.size())};
  const TensorView tv{dt, shape,
                      dt == Dtype::bf16 ? reinterpret_cast<const std::byte*>(bf.data()) : reinterpret_cast<const std::byte*>(v.data()),
                      dt == Dtype::bf16 ? bf.size() * sizeof(__nv_bfloat16) : v.size() * sizeof(float)};
  const std::pair<std::string, TensorView> ts[] = {{std::string(name), tv}};
  const std::pair<std::string, std::string> meta[] = {{"model_family", std::move(fam)}};
  write_safetensors(p, ts, meta);
}

std::vector<float> ramp(int n, float start, float step) {
  std::vector<float> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = start + step * float(i);
  return v;
}

float bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

void test_parse_http_and_gates(const fs::path& dir) {
  const dial::Spec win = dial::parse_spec("C:\\models\\dials\\motion.safetensors:1.25:hold"), neg = dial::parse_spec("motion:-2");
  require(win.path == fs::path("C:\\models\\dials\\motion.safetensors") && win.strength == 1.25 && win.hold &&
              neg.path == fs::path("motion") && neg.strength == -2.0 && !neg.hold && dial::parse_spec("none").clear &&
              dial::parse_spec("off").clear && !check::error_of([] { (void)dial::parse_spec("motion:1:maybe"); }).empty() &&
              !check::error_of([] { (void)dial::parse_spec("motion:nan"); }).empty(), "parse_spec");
  const std::string_view pairs[] = {"dial=motion:1.5:hold", "dial=other:-0.5"}, clear_p[] = {"dial=motion:1.0", "dial=none"};
  const engine::Options opts = engine::parse(pairs);
  const engine::ModelSpec unsup{.family = "seedvr2", .supports_dials = false}, sup{.family = "h3", .supports_dials = true};
  const std::vector<std::string> raw = {"dial=motion:1.0"};
  require(opts.dials.size() == 2 && opts.dials[0].hold && opts.dials[1].strength == -0.5 && engine::parse(clear_p).dials.empty() &&
              check::error_of([&] { engine::validate_dials(opts, unsup); }).find("does not support") != std::string::npos &&
              check::error_of([&] { cli::preflight_validate_options(raw, nullptr, &unsup); }).find("does not support") != std::string::npos &&
              check::error_of([&] { engine::validate_dials(opts, sup); }).empty() &&
              check::error_of([&] { engine::validate_dials(engine::Options{}, unsup); }).empty(), "engine parse & gate");
  cli::RenderSpec spec, evil;
  cli::parse_spec_json({{"prompt", "hi"}, {"dials", {"motion:1.5:hold", "other:-0.5"}}}, spec, cli::SpecMode::http_upload, nullptr, nullptr, true);
  require(spec.options == std::vector<std::string>{"dial=motion:1.5:hold", "dial=other:-0.5"} &&
              !check::error_of([&] {
                 cli::parse_spec_json({{"prompt", "hi"}, {"dials", {"../evil:1.0"}}}, evil, cli::SpecMode::http_upload, nullptr, nullptr, true);
               }).empty(), "JSON dials array & HTTP traversal guard");
  const fs::path h3_dial = dir / "h3_dial.safetensors";
  write_st(h3_dial, model::k_dial_shift_names[0], ramp(model::hidden, 0.f, 0.001f));
  require(check::error_of([&] { (void)lora::open(std::array{lora::File{h3_dial, 1.f}}, model::linears(), model::lora_policy()); })
              .find("--dial") != std::string::npos, "lora::open dial hint");
}

void test_schema(const fs::path& dir, const dial::Schema& schema, const std::string& fam) {
  const int H = schema.hidden;
  const std::string_view sk = schema.shift_names[0], bk = schema.bias_names[0];
  const parse::ModelRoot root{dir, "test"};
  const fs::path p1 = dir / "dials" / "primary.safetensors", p2 = dir / "loras" / "dials" / "fallback.safetensors";
  const std::vector<float> a = ramp(H, 0.f, 0.001f), b = ramp(H, 0.25f, 0.002f);
  write_st(p1, sk, a, fam);
  write_st(p2, sk, b, fam, Dtype::bf16, {1, std::int64_t(H)});
  const dial::Spec st[] = {{p1, 1.5}, {p2, -0.5}};
  const dial::Result acc = dial::build(st, std::span(&root, 1), schema, false);
  const auto idx = static_cast<std::size_t>(H - 1);
  require(dial::resolve_path("primary", std::span(&root, 1), false) == p1 &&
              dial::resolve_path("fallback", std::span(&root, 1), false) == p2 &&
              acc.shift.size() == static_cast<std::size_t>(H) && acc.condition_bias.empty() && acc.bias_key.empty() &&
              std::abs(acc.shift[idx] - (1.5f * bf16(a[idx]) - 0.5f * bf16(b[idx]))) < 1e-4f, "resolve & shift-only");
  std::vector<float> ha(static_cast<std::size_t>(H), 0.f), hb(static_cast<std::size_t>(H), 0.f);
  ha[0] = 1.f, hb[0] = 0.6f, hb[1] = 0.8f;
  const fs::path pha = dir / "ha.safetensors", phb = dir / "hb.safetensors";
  write_st(pha, sk, ha, fam);
  write_st(phb, sk, hb, fam);
  const dial::Spec hs[] = {{pha, 1.0, false}, {phb, 1.0, true}}, dep[] = {{phb, 1.0, true}, {phb, 1.0, true}};
  const dial::Result held = dial::build(hs, std::span(&root, 1), schema, false);
  const double b0 = bf16(0.6f), b1 = bf16(0.8f), n2 = b0 * b0 + b1 * b1;
  require(std::abs(double(held.shift[0]) - (1.0 - b0 * b0 / n2 + b0)) < 1e-5 &&
              std::abs(double(held.shift[1]) - (-b0 * b1 / n2 + b1)) < 1e-5 &&
              check::error_of([&] { (void)dial::build(dep, std::span(&root, 1), schema, false); }).find("dependent") != std::string::npos,
          ":hold Gram-Schmidt");
  const fs::path pb = dir / "bias.safetensors", wf = dir / "wf.safetensors", f32 = dir / "f32.safetensors", fg = dir / "fg.safetensors";
  write_st(pb, bk, b, fam);
  write_st(wf, sk, a, "other_family");
  write_st(f32, sk, a, fam, Dtype::f32);
  write_st(fg, "blocks.0.diff_b", a, fam);
  const dial::Spec zs[] = {{pb, 0.0}}, b1s[] = {{pb, -2.0}}, b2s[] = {{pb, -2.0000001}}, huge[] = {{pha, 1e39}};
  const dial::Result zr = dial::build(zs, std::span(&root, 1), schema, false),
                     r1 = dial::build(b1s, std::span(&root, 1), schema, false),
                     r2 = dial::build(b2s, std::span(&root, 1), schema, false);
  require(zr.condition_bias.empty() && zr.bias_key.empty() && r1.condition_bias.size() == static_cast<std::size_t>(H) &&
              !r1.bias_key.empty() && r1.bias_key != r2.bias_key && std::abs(r1.condition_bias[3] + 2.f * bf16(b[3])) < 1e-4f &&
              check::error_of([&] { (void)dial::build(huge, std::span(&root, 1), schema, false); }).find("non-finite") != std::string::npos &&
              check::error_of([&] { (void)dial::load(wf, schema); }).find("model_family") != std::string::npos &&
              check::error_of([&] { (void)dial::load(f32, schema); }).find("BF16") != std::string::npos &&
              !check::error_of([&] { (void)dial::load(fg, schema); }).empty(), "bias, overflow & guards");
}

}

int main() {
  return check::run("model_dial", [] {
    check::ScratchDir scratch("model_dial");
    test_parse_http_and_gates(scratch.dir / "http");
    test_schema(scratch.dir / "h3", model::k_h3_dial_schema, "MiniMax H3");
    test_schema(scratch.dir / "fake", k_fake_schema, "fake_model");
  });
}
