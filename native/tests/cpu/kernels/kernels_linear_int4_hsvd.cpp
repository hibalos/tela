#include "common/test_support.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

std::filesystem::path write_tmp(const std::filesystem::path& dir, const std::string& name, const std::string& content) {
  const auto p = dir / name;
  std::ofstream f(p, std::ios::binary);
  f.write(content.data(), static_cast<std::streamsize>(content.size()));
  return p;
}

}

int main() {
  return check::run("kernels_linear_int4_hsvd", [] {
    using namespace tela::linear;
    check::require(tela::linear::int4::default_group_size == 256, "default_group_size must be 256");
    check::require(tela::linear::int4::default_rank == 32, "default_rank must be 32");
    check::require(tela::linear::int4::max_rank == 64, "max_rank must be 64");

    const tela::linear::int4::CalibrateOptions def_opts{};
    check::require(def_opts.rank == 32, "default rank must be 32");
    check::require(def_opts.boundary_rank == 32, "default boundary_rank must stay uniform 32");
    check::require(def_opts.group_size == 256, "default group_size must be 256");
    check::require(std::fabs(def_opts.gamma - 1.0f) < 1e-6f, "default gamma must be 1.0");
    check::require(def_opts.iters == 3, "default iters must be 3");
    check::require(std::fabs(def_opts.damping - 0.01f) < 1e-6f, "default damping must be 0.01");
    check::require(def_opts.clip_w == 0.0f, "default clip_w must be 0.0 (auto-search)");
    check::require(def_opts.diag_gptq, "default diag_gptq must be true");
    check::require(std::fabs(def_opts.alpha - 0.5f) < 1e-6f, "default alpha must be 0.5");

    const std::size_t wb_g128_r64 = tela::linear::int4::weight_bytes(21504, 5376, 64, 128);
    const std::size_t wb_g256_r32 = tela::linear::int4::weight_bytes(21504, 5376, 32, 256);
    check::require(wb_g256_r32 < wb_g128_r64, "g=256 r=32 weight_bytes must be smaller than g=128 r=64");
    check::require(weight_bytes(Format::int4, 21504, 5376) == wb_g256_r32,
                   "weight_bytes(int4) must use default g=256 r=32");

    const std::size_t cb_default = coded_bytes(Format::int4, Input::plain, 30310, 5376);
    check::require(cb_default >= tela::linear::int4::coded_bytes(Input::plain, 30310, 5376, 64, 64), "coded_bytes upper bound covers r=64 g=64");
    check::require(cb_default >= tela::linear::int4::coded_bytes(Input::plain, 30310, 5376, 32, 256), "coded_bytes upper bound covers r=32 g=256");

    check::ScratchDir tmp("hsvd");
    std::filesystem::create_directories(tmp.dir / "d1");
    std::filesystem::create_directories(tmp.dir / "d2");
    const auto ckpt = write_tmp(tmp.dir, "base.safetensors", "dummy-checkpoint-payload-0123456789");
    const auto scales = write_tmp(tmp.dir, "scales.safetensors", "dummy-act-scales-payload-9876543210");
    const auto l1 = write_tmp(tmp.dir / "d1", "same.safetensors", "lora-payload-alpha-0123456789");
    const auto l2 = write_tmp(tmp.dir / "d2", "same.safetensors", "lora-payload-bravo-0123456789");
    tela::linear::int4::CacheKeyInputs a{.checkpoint = ckpt,
                           .fold_loras = {{"b.safetensors", 1.5f, 100}, {"a.safetensors", 1.0f, 50}},
                           .act_scales = scales};
    tela::linear::int4::CacheKeyInputs b{.checkpoint = ckpt,
                           .fold_loras = {{"a.safetensors", 1.0f, 50}, {"b.safetensors", 1.5f, 100}},
                           .act_scales = scales};
    tela::linear::int4::CacheKeyInputs c = b;
    c.fold_loras[0].strength = 0.5f;
    tela::linear::int4::CacheKeyInputs d1{.checkpoint = ckpt,
                            .fold_loras = {{"same.safetensors", 1.0f, 29, l1}},
                            .act_scales = scales};
    tela::linear::int4::CacheKeyInputs d2{.checkpoint = ckpt,
                            .fold_loras = {{"same.safetensors", 1.0f, 29, l2}},
                            .act_scales = scales};

    const std::string ka = tela::linear::int4::compute_cache_key(a);
    const std::string kb = tela::linear::int4::compute_cache_key(b);
    const std::string kc = tela::linear::int4::compute_cache_key(c);
    check::require(ka.size() == 16, "cache key must be 16 hex chars");
    check::require(ka != kb, "cache key must preserve non-commutative LoRA fold order");
    check::require(ka != kc, "cache key must change when LoRA strength changes");
    check::require(tela::linear::int4::compute_cache_key(d1) != tela::linear::int4::compute_cache_key(d2),
            "cache key must hash fold LoRA content when filename and size match");
    check::require(ka != "e38f4820c0320894", "cache key must not collide with legacy v2_g128");

    tela::linear::int4::CalibrateOptions no_gptq = def_opts;
    no_gptq.diag_gptq = false;
    check::require(tela::linear::int4::compute_cache_key(a, {}, &def_opts) != tela::linear::int4::compute_cache_key(a, {}, &no_gptq),
            "cache key must change when diag_gptq changes");
    tela::linear::int4::CalibrateOptions fixed_clip = def_opts;
    fixed_clip.clip_w = 0.90f;
    check::require(tela::linear::int4::compute_cache_key(a, {}, &def_opts) != tela::linear::int4::compute_cache_key(a, {}, &fixed_clip),
            "cache key must change when clip_w changes");

    const auto hess_dir = tmp.dir / "hessians";
    std::filesystem::create_directories(hess_dir);
    write_tmp(hess_dir, "manifest.json", R"({"layers":[{"name":"blocks.0.attn.qkv_proj","dim":5376}]})");
    tela::linear::int4::CalibrateOptions with_hess = def_opts;
    with_hess.hessians_dir = hess_dir;
    const std::string kh1 = tela::linear::int4::compute_cache_key(a, {}, &with_hess);
    check::require(kh1 != tela::linear::int4::compute_cache_key(a, {}, &def_opts),
                   "hessians_dir must invalidate cache key");
    write_tmp(hess_dir, "manifest.json", R"({"layers":[{"name":"blocks.0.attn.qkv_proj","dim":5376,"tokens":99}]})");
    check::require(tela::linear::int4::compute_cache_key(a, {}, &with_hess) != kh1, "manifest.json edit must invalidate cache key");
    const auto hess_av = tmp.dir / "hessians_av";
    std::filesystem::create_directories(hess_av / "video");
    std::filesystem::create_directories(hess_av / "audio");
    write_tmp(hess_av / "video", "manifest.json", R"({"stream":"video"})");
    write_tmp(hess_av / "audio", "manifest.json", R"({"stream":"audio"})");
    tela::linear::int4::CalibrateOptions with_av = def_opts;
    with_av.hessians_dir = hess_av;
    const std::string kh_av = tela::linear::int4::compute_cache_key(a, {}, &with_av);
    check::require(kh_av != kh1, "video/audio hessian subdirs must affect cache key");
    std::filesystem::create_directories(hess_av / "extra");
    write_tmp(hess_av / "extra", "manifest.json", R"({"stream":"extra"})");
    check::require(tela::linear::int4::compute_cache_key(a, {}, &with_av) != kh_av,
            "extra hessian subdir manifest.json must invalidate cache key");

    const std::string kn0 = tela::linear::int4::compute_cache_key(a, "h3_nvfp4_sq_awq_4over6_v2|hadamard=none|");
    const std::string kn16 = tela::linear::int4::compute_cache_key(a, "h3_nvfp4_sq_awq_4over6_v2|hadamard=16|");
    check::require(kn0.size() == 16 && kn16.size() == 16, "nvfp4 cache key must be 16 hex chars");
    check::require(kn0 != ka && kn0 != kn16, "nvfp4 cache keys must be distinct from w4a4 and across hadamard modes");
    check::require(tela::linear::int4::default_cache_path(kn0, "nvfp4").parent_path().filename() == "nvfp4",
            "nvfp4 cache path must use nvfp4 subdirectory");
  });
}
