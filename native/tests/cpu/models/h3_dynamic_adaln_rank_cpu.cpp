#include "common/controlnet_synth.h"
#include "common/synth_safetensors.h"
#include "common/test_support.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "lora/lora.h"
#include "models/h3/config.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/kernels/dwd_kernels.h"
#include "models/h3/lora_policy.h"
#include "models/h3/pipeline.h"
#include "models/h3/step_head.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::error_of;
using check::require;
using test_controlnet::FakeNet;
using test_controlnet::write_net;

void expect_err(auto&& fn, std::string_view needle, const std::string& what) {
  const std::string err = error_of(fn);
  require(!err.empty(), what + ": expected error, succeeded");
  require(needle.empty() || err.find(needle) != std::string::npos,
          what + ": expected '" + std::string(needle) + "', got '" + err + "'");
}

fs::path write_adaln_table_st(const fs::path& path, const std::string& key, Dtype dtype,
                              std::vector<std::int64_t> shape) {
  test_synth::StBuilder st;
  st.add_zeros(key, dtype, std::move(shape));
  st.write(path);
  return path;
}

fs::path write_stub_dit(const fs::path& path, int rank, bool with_prefix = true) {
  const std::string pfx = with_prefix ? std::string("model.diffusion_model.") : std::string();
  test_synth::StBuilder st;
  st.add_zeros(pfx + "adaln_t_table", Dtype::f32, {model::curve_rows, rank});
  st.add_zeros(pfx + "audio_patch_proj.weight", Dtype::bf16, {model::hidden, model::audio_in});
  st.add_zeros(pfx + "final_layer.video_out.weight", Dtype::bf16, {model::video_in, model::hidden});
  st.add_zeros(pfx + "final_layer.audio_out.weight", Dtype::bf16, {model::audio_in, model::hidden});
  st.write(path);
  return path;
}

fs::path write_stub_dwd(const fs::path& path) {
  test_synth::StBuilder st;
  st.add_zeros("dwd_norm_out.linear.weight", Dtype::f32, {16, model::dwd::k_t_dim});
  st.add_zeros("dwd_pixel_refiner.register_tokens", Dtype::bf16, {4, 16});
  st.add_zeros("dwd_pixel_refiner.blocks.0.norm1.weight", Dtype::f32, {16});
  st.write(path);
  return path;
}

fs::path write_adaln_lora(const fs::path& path, int cols, int lora_rank = 4) {
  constexpr int k_adaln_rows = 6 * model::modalities * model::hidden;
  test_synth::StBuilder st;
  st.add_zeros("blocks.0.adaln_proj.linear.lora_A.weight", Dtype::bf16, {lora_rank, cols});
  st.add_zeros("blocks.0.adaln_proj.linear.lora_B.weight", Dtype::bf16, {k_adaln_rows, lora_rank});
  st.add_zeros("final_layer.adaln_proj.linear.lora_A.weight", Dtype::bf16, {lora_rank, cols});
  st.add_zeros("final_layer.adaln_proj.linear.lora_B.weight", Dtype::bf16, {2 * model::hidden, lora_rank});
  st.write(path);
  return path;
}

void test_probe_adaln_curve_dim(const fs::path& dir) {
  for (Dtype dt : {Dtype::f32, Dtype::bf16, Dtype::f16}) {
    for (int rank : {1, 8, 12, 16}) {
      const fs::path p = write_adaln_table_st(
          dir / ("valid_" + std::to_string(int(dt)) + "_" + std::to_string(rank) + ".safetensors"),
          "model.diffusion_model.adaln_t_table", dt, {model::curve_rows, rank});
      const Safetensors st(p);
      require(model::probe_adaln_curve_dim(st, p, "model.diffusion_model.adaln_t_table") == rank,
              "probe_adaln_curve_dim valid rank=" + std::to_string(rank));
      require(model::probe_checkpoint_curve_dim(st, p) == rank,
              "probe_checkpoint_curve_dim valid rank=" + std::to_string(rank));
    }
  }

  {
    const fs::path p = write_adaln_table_st(dir / "max_rank.safetensors", "adaln_t_table", Dtype::bf16,
                                            {model::curve_rows, model::hidden});
    const Safetensors st(p);
    require(model::probe_adaln_curve_dim(st, p, "adaln_t_table") == model::hidden,
            "probe_adaln_curve_dim accepts rank == hidden (5376)");
  }

  {
    const fs::path p = write_adaln_table_st(dir / "transposed.safetensors", "model.diffusion_model.adaln_t_table",
                                            Dtype::f32, {8, 1025});
    const Safetensors st(p);
    const std::string err = error_of([&] {
      (void)model::probe_adaln_curve_dim(st, p, "model.diffusion_model.adaln_t_table");
    });
    require(err.find("adaln_t_table") != std::string::npos && err.find("[8, 1025]") != std::string::npos,
            "transposed [8, 1025] error must name adaln_t_table and [8, 1025], got: " + err);
  }

  struct BadCase {
    const char* name;
    Dtype dtype;
    std::vector<std::int64_t> shape;
    const char* needle;
  };
  const std::array<BadCase, 6> bad_cases = {{
      {"zero_rank", Dtype::f32, {1025, 0}, "[1025, 0]"},
      {"too_wide", Dtype::bf16, {1025, 5377}, "[1025, 5377]"},
      {"rank_1d", Dtype::f32, {1025}, "[1025]"},
      {"rank_3d", Dtype::f32, {1025, 12, 1}, "[1025, 12, 1]"},
      {"dtype_i32", Dtype::i32, {1025, 12}, "non-float"},
      {"dtype_u8", Dtype::u8, {1025, 12}, "non-float"},
  }};
  for (const BadCase& bc : bad_cases) {
    const fs::path p = write_adaln_table_st(dir / (std::string(bc.name) + ".safetensors"), "adaln_t_table",
                                            bc.dtype, bc.shape);
    const Safetensors st(p);
    expect_err([&] { (void)model::probe_adaln_curve_dim(st, p, "adaln_t_table"); }, bc.needle, bc.name);
  }
}

void test_linears_header_and_overlay(const fs::path& dir) {
  const fs::path ckpt12 = write_stub_dit(dir / "dit_r12.safetensors", 12, true);
  const Safetensors st12(ckpt12);

  const model::H3Linears lin12 = model::linears_for(st12);
  require(lin12.block_adalns().size() == std::size_t(model::block_count), "50 block adaln linears");
  for (const lora::Linear& l : lin12.block_adalns()) {
    require(l.cols == 12, "block adaln_proj.linear cols must be 12");
  }
  bool saw_head_adaln = false;
  for (const lora::Linear& l : lin12.head_io()) {
    if (l.key == "diffusion_model.final_layer.adaln_proj.linear") {
      saw_head_adaln = true;
      require(l.cols == 12, "final_layer.adaln_proj.linear cols must be 12");
    }
  }
  require(saw_head_adaln, "final_layer.adaln_proj.linear must be present in head_io");

  const model::H3Linears q_lin12 = model::linears_for(true, 1, 1, 12);
  require(q_lin12.block_adalns()[0].cols == 12, "explicit adaln_rank=12 matches dit_quantize path");
  expect_err([] { (void)model::linears_for(true, 1, 1, 0); }, "adaln_rank", "linears_for rejects rank 0");
  expect_err([] { (void)model::linears_for(true, 1, 1, model::hidden + 1); }, "adaln_rank",
             "linears_for rejects rank > hidden");

  const std::size_t hdr8 = model::detail::block_header_bytes(8);
  const std::size_t hdr12 = model::detail::block_header_bytes(12);
  require(hdr12 > hdr8, "block_header_bytes(12) must exceed block_header_bytes(8)");
  constexpr std::size_t k_adaln_rows = std::size_t(6) * model::modalities * model::hidden;
  const std::size_t want_delta =
      round_up(k_adaln_rows * 12 * sizeof(__nv_bfloat16), std::size_t(256)) -
      round_up(k_adaln_rows * 8 * sizeof(__nv_bfloat16), std::size_t(256));
  require(hdr12 - hdr8 == want_delta, "block_header_bytes delta must match 4 extra BF16 columns");

  const fs::path ckpt8 = write_stub_dit(dir / "dit_r8.safetensors", 8, true);
  const fs::path ov12 = write_adaln_table_st(dir / "overlay_r12.safetensors", "adaln_t_table", Dtype::f32,
                                             {model::curve_rows, 12});
  const Safetensors st8(ckpt8);
  lora::Stack empty_stack;
  Heap dummy_heap;
  std::optional<Safetensors> ov_owner;
  const model::detail::Load l_ov = model::detail::make_load(ckpt8, st8, empty_stack, dummy_heap, nullptr, ov12, ov_owner);
  require(l_ov.curve_dim == 12, "make_load must probe overlay-provided adaln_t_table rank 12");
  require(l_ov.overlay_hits == 0, "make_load rank probe must not increment overlay_hits");

  FakeNet cn8_spec;
  cn8_spec.adaln_cols = 8;
  const fs::path cn8_path = write_net(dir, "cn_r8.safetensors", cn8_spec);
  FakeNet cn12_spec;
  cn12_spec.adaln_cols = 12;
  const fs::path cn12_path = write_net(dir, "cn_r12.safetensors", cn12_spec);
  const std::size_t est8 = model::controlnet::estimate_bytes(cn8_path, linear::Format::int8);
  const std::size_t est12 = model::controlnet::estimate_bytes(cn12_path, linear::Format::int8);
  require(est12 > est8, "controlnet::estimate_bytes must scale with header.curve_dim");
}

void test_upfront_mismatch_guards(const fs::path& dir) {
  const fs::path ckpt12 = write_stub_dit(dir / "guard_dit_r12.safetensors", 12, true);
  const fs::path ckpt8 = write_stub_dit(dir / "guard_dit_r8.safetensors", 8, true);
  FakeNet cn8_spec;
  cn8_spec.adaln_cols = 8;
  const fs::path cn8 = write_net(dir, "guard_cn_r8.safetensors", cn8_spec);
  FakeNet cn12_spec;
  cn12_spec.adaln_cols = 12;
  const fs::path cn12 = write_net(dir, "guard_cn_r12.safetensors", cn12_spec);
  const fs::path dwd8 = write_stub_dwd(dir / "guard_dwd.safetensors");
  const fs::path lora8 = write_adaln_lora(dir / "guard_lora_r8.safetensors", 8);
  const fs::path lora12 = write_adaln_lora(dir / "guard_lora_r12.safetensors", 12);
  const fs::path ctrl_mp4 = dir / "ctrl.mp4";
  {
    std::ofstream f(ctrl_mp4, std::ios::binary);
    f << "00000000";
  }

  const Safetensors st12(ckpt12);
  const Safetensors st8(ckpt8);

  expect_err([&] { model::validate_head_compat(st12, ckpt12, {}, dwd8, {}); }, "rank",
             "rank-12 DiT + DWD must fail upfront in validate_head_compat");
  require(error_of([&] { model::validate_head_compat(st8, ckpt8, {}, dwd8, {}); }).empty(),
          "rank-8 DiT + DWD must pass validate_head_compat");

  const std::string ckpt12_arg = "checkpoint=" + ckpt12.string();
  const std::string cn8_arg = "controlnet=" + cn8.string();
  const std::string cn12_arg = "controlnet=" + cn12.string();
  const std::string ctrl_arg = "control=" + ctrl_mp4.string();
  const std::string dwd_arg = "dwd-adapter=" + dwd8.string();

  const std::array<std::string_view, 5> bad_cn_args = {
      ckpt12_arg, cn8_arg, ctrl_arg, "step-cache=off", "reuse=off"};
  expect_err([&] { models::h3::family().validate(engine::parse(bad_cn_args)); }, "rank 8",
             "rank-12 DiT + rank-8 ControlNet must fail upfront in Family::validate");

  const std::array<std::string_view, 5> good_cn_args = {
      ckpt12_arg, cn12_arg, ctrl_arg, "step-cache=off", "reuse=off"};
  require(error_of([&] { models::h3::family().validate(engine::parse(good_cn_args)); }).empty(),
          "rank-12 DiT + rank-12 ControlNet must pass Family::validate");

  const std::array<std::string_view, 2> bad_dwd_args = {ckpt12_arg, dwd_arg};
  expect_err([&] { models::h3::family().validate(engine::parse(bad_dwd_args)); }, "rank 8",
             "rank-12 DiT + DWD must fail upfront in Family::validate");

  const std::array<lora::File, 1> f_lora8 = {{{.path = lora8, .strength = 1.f, .apply = lora::Apply::fold}}};
  expect_err([&] { (void)lora::open(f_lora8, model::linears_for(st12).all, model::lora_policy()); },
             "expected [rank, 12]", "rank-12 DiT + rank-8 AdaLN LoRA must fail upfront in lora::open");

  const std::array<lora::File, 1> f_lora12 = {{{.path = lora12, .strength = 1.f, .apply = lora::Apply::fold}}};
  const lora::Stack ok_stack = lora::open(f_lora12, model::linears_for(st12).all, model::lora_policy());
  require(lora::factor_bytes(ok_stack, lora::Apply::fold, "diffusion_model.blocks.0.adaln_proj.linear") > 0,
          "rank-12 AdaLN LoRA must bind to rank-12 checkpoint linears");

  model::Model m;
  m.weights.has_audio = true;
  m.weights.curve_dim = 12;
  m.controlnet = std::make_unique<model::ControlNet>();
  m.controlnet->path = cn8;
  m.controlnet->header.curve_dim = 8;
  model::Request req;
  req.control_latent = {0.f};
  req.video = {0.f};
  expect_err([&] { model::controlnet::prepare(m, req, plan::Settings{}, nullptr); }, "rank 8",
             "controlnet::prepare defensive guard must reject rank mismatch");
}

}  // namespace

int main() {
  return check::run("h3_dynamic_adaln_rank_cpu", [] {
    const check::ScratchDir scratch("h3_dynamic_adaln_rank_cpu");
    test_probe_adaln_curve_dim(scratch.dir);
    test_linears_header_and_overlay(scratch.dir);
    test_upfront_mismatch_guards(scratch.dir);
    std::printf("h3_dynamic_adaln_rank_cpu: PASS\n");
  });
}
