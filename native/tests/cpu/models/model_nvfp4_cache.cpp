#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/common/quantize.h"
#include "models/h3/dit.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

void write_bytes(const fs::path& p, const std::vector<std::uint8_t>& data) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  require(bool(f), "cannot write " + p.string());
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  require(bool(f), "write failed on " + p.string());
}

void write_nvfp4_probe_file(const fs::path& p, const std::string& prefix, bool include_non_block,
                            const std::vector<std::pair<std::string, std::string>>& meta = {},
                            bool valid_dtypes = true) {
  std::vector<std::uint8_t> w(16, 0x21u);
  std::vector<std::uint8_t> ws(2, 0x38u);
  float ws2 = 1.0f;
  std::vector<std::uint16_t> sm(32, 0x3F80u);
  std::vector<float> dummy(4, 1.0f);

  std::vector<std::pair<std::string, TensorView>> entries;
  if (include_non_block) {
    for (const char* name : {"model.diffusion_model.adaln_t_table",
                             "model.diffusion_model.token_refiner.final_norm.weight",
                             "model.diffusion_model.condition_proj.weight"}) {
      entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                          .data = reinterpret_cast<const std::byte*>(dummy.data()), .bytes = 16}});
    }
  }
  const std::string base = prefix + "blocks.0.attn.qkv_proj";
  entries.push_back({base + ".weight",
                     TensorView{.dtype = valid_dtypes ? Dtype::u8 : Dtype::f32,
                                .shape = valid_dtypes ? std::vector<std::int64_t>{1, 16} : std::vector<std::int64_t>{4},
                                .data = reinterpret_cast<const std::byte*>(w.data()),
                                .bytes = w.size()}});
  entries.push_back({base + ".weight_scale",
                     TensorView{.dtype = valid_dtypes ? Dtype::f8_e4m3 : Dtype::u8,
                                .shape = {1, 2},
                                .data = reinterpret_cast<const std::byte*>(ws.data()),
                                .bytes = ws.size()}});
  entries.push_back({base + ".weight_scale_2",
                     TensorView{.dtype = Dtype::f32,
                                .shape = {1},
                                .data = reinterpret_cast<const std::byte*>(&ws2),
                                .bytes = sizeof(ws2)}});
  entries.push_back({base + ".smooth_scale",
                     TensorView{.dtype = Dtype::bf16,
                                .shape = {32},
                                .data = reinterpret_cast<const std::byte*>(sm.data()),
                                .bytes = sm.size() * sizeof(std::uint16_t)}});
  write_safetensors(p, entries, meta);
}

void test_checkpoint_detection(const fs::path& dir) {
  {
    const fs::path p = dir / "base.safetensors";
    std::vector<float> buf(4, 1.f);
    std::vector<std::pair<std::string, TensorView>> entries;
    for (const char* name : {"model.diffusion_model.adaln_t_table",
                             "model.diffusion_model.token_refiner.final_norm.weight",
                             "model.diffusion_model.condition_proj.weight"}) {
      entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                          .data = reinterpret_cast<const std::byte*>(buf.data()), .bytes = 16}});
    }
    write_safetensors(p, entries);
    const Safetensors st(p);
    require(!model::has_nvfp4_blocks(st), "base checkpoint must not report has_nvfp4_blocks");
    require(!model::is_self_contained_nvfp4(st), "base checkpoint must not report is_self_contained_nvfp4");
  }
  {
    const fs::path p = dir / "nvfp4_sidecar.safetensors";
    write_nvfp4_probe_file(p, "", false);
    const Safetensors st(p);
    require(model::has_nvfp4_blocks(st), "nvfp4 sidecar must report has_nvfp4_blocks");
    require(!model::is_self_contained_nvfp4(st), "nvfp4 sidecar must not report is_self_contained_nvfp4");
  }
  {
    const fs::path p = dir / "nvfp4_self.safetensors";
    write_nvfp4_probe_file(p, "model.diffusion_model.", true);
    const Safetensors st(p);
    require(model::has_nvfp4_blocks(st), "self-contained nvfp4 must report has_nvfp4_blocks");
    require(model::is_self_contained_nvfp4(st), "self-contained nvfp4 must report is_self_contained_nvfp4");
  }
  {
    const fs::path p = dir / "nvfp4_bad_dtype.safetensors";
    write_nvfp4_probe_file(p, "", false, {}, false);
    const Safetensors st(p);
    require(!model::has_nvfp4_blocks(st), "wrong-dtype tensors must not pass has_nvfp4_blocks");
  }
}

void test_act_scales_resolution(const fs::path& dir) {
  const fs::path ckpt_dir = dir / "ckpt_with_img";
  const fs::path ckpt_no_img_dir = dir / "ckpt_no_img";
  const fs::path empty_models = dir / "empty_models";
  fs::create_directories(ckpt_dir);
  fs::create_directories(ckpt_no_img_dir);
  fs::create_directories(empty_models);
  const fs::path ckpt_with_img = ckpt_dir / "h3_image.safetensors";
  const fs::path ckpt_no_img = ckpt_no_img_dir / "h3_image.safetensors";
  const fs::path img_scales = ckpt_dir / "h3-image-act-scales.safetensors";
  const fs::path explicit_scales = dir / "custom_scales.safetensors";
  write_bytes(ckpt_with_img, {1, 2, 3, 4});
  write_bytes(ckpt_no_img, {1, 2, 3, 4});
  write_bytes(img_scales, {5, 6, 7, 8});
  write_bytes(explicit_scales, {9, 10, 11, 12});

  const quant::ActScalesSpec img_spec{.primary_filename = "h3-image-act-scales.safetensors",
                                      .fallback_filename = "h3-act-scales.safetensors",
                                      .model_label = "H3-Image"};
  const quant::ActScalesSpec vid_spec{.primary_filename = "h3-act-scales.safetensors",
                                      .fallback_filename = {},
                                      .model_label = "H3"};

  const std::string miss_err = error_of([&] {
    quant::resolve_act_scales(dir / "does_not_exist.safetensors", ckpt_with_img, vid_spec);
  });
  require(miss_err.find("--act-scales") != std::string::npos,
          "missing explicit --act-scales must throw actionable error, got: " + miss_err);

  bool fallback = true;
  const fs::path got_explicit = quant::resolve_act_scales(explicit_scales, ckpt_no_img, img_spec, &fallback);
  require(got_explicit == explicit_scales && !fallback, "explicit --act-scales must resolve directly without fallback");

  fallback = true;
  const fs::path got_img = quant::resolve_act_scales({}, ckpt_with_img, img_spec, &fallback);
  require(got_img == img_scales && !fallback, "H3-Image must pick adjacent h3-image-act-scales.safetensors");

  {
    check::EnvGuard g1("TELA_MODELS", empty_models.string());
    fallback = true;
    const fs::path got_img_bundled = quant::resolve_act_scales({}, ckpt_no_img, img_spec, &fallback);
    require(got_img_bundled.filename() == "h3-image-act-scales.safetensors" && !fallback,
            "H3-Image missing adjacent scales must auto-resolve bundled h3-image-act-scales.safetensors");

    fallback = true;
    const fs::path got_vid = quant::resolve_act_scales({}, ckpt_with_img, vid_spec, &fallback);
    require(got_vid.filename() == "h3-act-scales.safetensors" && !fallback,
            "Ref2VA video model must use h3-act-scales.safetensors without image probe");
  }
}

void test_cache_key_sensitivity(const fs::path& dir) {
  const fs::path ckpt = dir / "ckpt_192k.safetensors";
  const fs::path scales_a = dir / "scales_a.safetensors";
  const fs::path scales_b = dir / "scales_b.safetensors";
  const fs::path lora_a = dir / "lora_a.safetensors";
  const fs::path lora_b = dir / "lora_b.safetensors";
  const fs::path lora_branch = dir / "lora_branch.safetensors";

  std::vector<std::uint8_t> ckpt_bytes(196608, 0x42u);
  write_bytes(ckpt, ckpt_bytes);
  write_bytes(scales_a, {1, 2, 3, 4, 5, 6, 7, 8});
  write_bytes(scales_b, {1, 2, 3, 4, 5, 6, 7, 9});
  write_bytes(lora_a, {10, 20, 30, 40});
  write_bytes(lora_b, {50, 60, 70, 80});
  write_bytes(lora_branch, {90, 91, 92, 93});

  lora::Stack empty_stack;
  const std::string k_base =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string k_same =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  require(k_base.size() == 16 && k_base == k_same, "nvfp4 cache key must be deterministic 16-hex");

  ckpt_bytes[98304] ^= 0xFFu;
  write_bytes(ckpt, ckpt_bytes);
  const std::string k_interior =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  require(k_interior != k_base, "in-place interior checkpoint edit must invalidate nvfp4 cache key");
  ckpt_bytes[98304] ^= 0xFFu;
  write_bytes(ckpt, ckpt_bytes);

  const std::string k_scales =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_b, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string k_had =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 16, 0, 3, "smoothquant_awq_4over6");
  const std::string k_rank =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 0, 32, 3, "smoothquant_awq_4over6");
  const std::string k_ver =
      quant::build_nvfp4_cache_key(ckpt, empty_stack, scales_a, {}, 0, 0, 4, "smoothquant_awq_4over6");
  require(k_scales != k_base, "act_scales content change must change nvfp4 cache key");
  require(k_had != k_base, "hadamard change must change nvfp4 cache key");
  require(k_rank != k_base, "svd_rank change must change nvfp4 cache key");
  require(k_ver != k_base, "schema_version change must change nvfp4 cache key");

  lora::Stack stack_ab, stack_ba, stack_half, stack_branch;
  stack_ab.files = {{lora_a, 1.0f, lora::Apply::fold}, {lora_b, 0.8f, lora::Apply::fold}};
  stack_ba.files = {{lora_b, 0.8f, lora::Apply::fold}, {lora_a, 1.0f, lora::Apply::fold}};
  stack_half.files = {{lora_a, 0.5f, lora::Apply::fold}, {lora_b, 0.8f, lora::Apply::fold}};
  stack_branch.files = {{lora_branch, 1.0f, lora::Apply::branch}};

  const std::string k_ab =
      quant::build_nvfp4_cache_key(ckpt, stack_ab, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string k_ba =
      quant::build_nvfp4_cache_key(ckpt, stack_ba, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string k_half =
      quant::build_nvfp4_cache_key(ckpt, stack_half, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string k_br =
      quant::build_nvfp4_cache_key(ckpt, stack_branch, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  require(k_ab != k_base, ":fold LoRA must change nvfp4 cache key");
  require(k_ab != k_ba, ":fold LoRA order must change nvfp4 cache key");
  require(k_ab != k_half, ":fold LoRA strength must change nvfp4 cache key");
  require(k_br == k_base, ":branch LoRA must NOT change nvfp4 cache key");

  lora::BlockMask blocks_first, blocks_second;
  blocks_first.set(0);
  blocks_first.set(1);
  blocks_second.set(0);
  lora::Stack stack_blocks_first, stack_blocks_second;
  stack_blocks_first.files = {{lora_a, 1.0f, lora::Apply::fold, {}, blocks_first},
                              {lora_b, 0.8f, lora::Apply::fold}};
  stack_blocks_second.files = {{lora_a, 1.0f, lora::Apply::fold, {}, blocks_second},
                               {lora_b, 0.8f, lora::Apply::fold}};
  const std::string key_blocks_first =
      quant::build_nvfp4_cache_key(ckpt, stack_blocks_first, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  const std::string key_blocks_second =
      quant::build_nvfp4_cache_key(ckpt, stack_blocks_second, scales_a, {}, 0, 0, 3, "smoothquant_awq_4over6");
  require(key_blocks_first != k_ab && key_blocks_first != key_blocks_second,
          ":fold LoRA :blocks= filter must produce distinct nvfp4 cache keys");
}

void test_corrupt_cache_auto_heal(const fs::path& dir) {
  constexpr std::string_view k_probe = "blocks.0.attn.qkv_proj";
  constexpr std::array<std::string_view, 2> k_roots = {"model.diffusion_model.", ""};
  const std::string good_tag = quant::nvfp4_cache_tag(0, 0, 3, "smoothquant_awq_4over6");
  const fs::path p = dir / "cache_entry.safetensors";

  write_nvfp4_probe_file(p, "model.diffusion_model.", false,
                         {{"format", "nvfp4"}, {"hadamard", "none"}, {"cache_tag", good_tag}});
  {
    auto ok = quant::try_open_nvfp4_cache(p, 0, good_tag, 4, k_probe, k_roots);
    require(ok.has_value(), "valid cache entry must open cleanly");
    require(fs::exists(p), "valid cache entry must remain on disk");
  }

  write_bytes(p, {0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, '{', 'b', 'a', 'd'});
  require(!quant::try_open_nvfp4_cache(p, 0, good_tag, 4, k_probe, k_roots).has_value(),
          "corrupt/truncated cache must return nullopt");
  require(!fs::exists(p), "corrupt/truncated cache must be unlinked automatically");

  write_nvfp4_probe_file(p, "model.diffusion_model.", false,
                         {{"format", "w4a4"}, {"hadamard", "none"}, {"cache_tag", good_tag}});
  require(!quant::try_open_nvfp4_cache(p, 0, good_tag, 4, k_probe, k_roots).has_value(),
          "wrong format must fail validation");
  require(!fs::exists(p), "wrong format cache must be unlinked");

  write_nvfp4_probe_file(p, "model.diffusion_model.", false,
                         {{"format", "nvfp4"}, {"hadamard", "none"}, {"cache_tag", "h3_nvfp4_v2|stale|"}});
  require(!quant::try_open_nvfp4_cache(p, 0, good_tag, 4, k_probe, k_roots).has_value(),
          "stale cache_tag must fail validation");
  require(!fs::exists(p), "stale cache_tag file must be unlinked");

  write_nvfp4_probe_file(p, "model.diffusion_model.", false,
                         {{"format", "nvfp4"}, {"hadamard", "16"}, {"cache_tag", good_tag}});
  require(!quant::try_open_nvfp4_cache(p, 0, good_tag, 4, k_probe, k_roots).has_value(),
          "mismatched hadamard must fail validation");
  require(!fs::exists(p), "mismatched hadamard cache must be unlinked");

  write_nvfp4_probe_file(p, "model.diffusion_model.", false,
                         {{"format", "nvfp4"}, {"hadamard", "none"}, {"cache_tag", good_tag}});
  require(!quant::try_open_nvfp4_cache(p, 0, good_tag, 8, k_probe, k_roots).has_value(),
          "wrong tensor count must fail validation");
  require(!fs::exists(p), "incomplete tensor count cache must be unlinked");
}

void test_dead_pid_tmp_sweep(const fs::path& dir) {
  const fs::path cache_dir = dir / "nvfp4_sweep";
  fs::create_directories(cache_dir);
  const fs::path dead_seq = cache_dir / "a.safetensors.tmp.99999991.1";
  const fs::path dead_legacy = cache_dir / "b.safetensors.tmp.99999992";
  const fs::path alive_tmp = cache_dir / ("c.safetensors.tmp." + std::to_string(os::process_id()) + ".7");
  const fs::path good_file = cache_dir / "keep.safetensors";
  const fs::path non_pid = cache_dir / "odd.safetensors.tmp.notapid";

  write_bytes(dead_seq, {1});
  write_bytes(dead_legacy, {2});
  write_bytes(alive_tmp, {3});
  write_bytes(good_file, {4});
  write_bytes(non_pid, {5});

  const std::size_t swept = os::sweep_stale_temps(cache_dir);
  require(swept == 2, "must sweep exactly 2 dead-PID .tmp files, got " + std::to_string(swept));
  require(!fs::exists(dead_seq) && !fs::exists(dead_legacy), "dead-PID .tmp orphans must be deleted");
  require(fs::exists(alive_tmp), "alive-PID .tmp file must NOT be deleted");
  require(fs::exists(good_file), "normal cache file must NOT be deleted");
  require(fs::exists(non_pid), "non-PID .tmp file must NOT be deleted");
}

void test_concurrent_stream_writer(const fs::path& dir) {
  const fs::path out_dir = dir / "concurrent_writer";
  fs::create_directories(out_dir);
  const fs::path target = out_dir / "shared.safetensors";
  const std::vector<float> payload = {1.25f, -2.5f, 3.75f, 4.0f, 5.5f, -6.25f, 7.0f, 8.5f};
  const std::vector<TensorSpec> specs = {{"tensor_a", "F32", {8}, payload.size() * sizeof(float)}};
  const std::vector<std::pair<std::string, std::string>> meta = {{"format", "nvfp4"}};

  constexpr int k_threads = 8;
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&] {
      try {
        SafetensorsStreamWriter writer(target, specs, meta);
        writer.write_host(payload.data(), payload.size() * sizeof(float));
        writer.finish();
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : threads) th.join();
  require(failures.load() == 0, "concurrent SafetensorsStreamWriter must have 0 failures");

  std::size_t leftover_tmp = 0;
  for (const auto& entry : fs::directory_iterator(out_dir)) {
    if (entry.path().filename().string().find(".tmp.") != std::string::npos) ++leftover_tmp;
  }
  require(leftover_tmp == 0, "zero .tmp files may remain after concurrent SafetensorsStreamWriter");

  const Safetensors st(target);
  const TensorView& v = st.at("tensor_a");
  require(v.bytes == payload.size() * sizeof(float) && std::memcmp(v.data, payload.data(), v.bytes) == 0,
          "published safetensors payload mismatch");
  require(st.metadata().at("format") == "nvfp4", "published safetensors metadata mismatch");
}

void test_reload_and_guards() {
  using model::Options;
  using model::needs_weight_reload;
  using model::quant_label;

  Options cur;
  cur.checkpoint = "base.safetensors";
  cur.act_scales = "scales_a.safetensors";
  cur.is_nvfp4_hadamard = false;
  Options next = cur;

  const gpu::Precision nv4{.weights = linear::Format::nvfp4, .linear = linear::Path::base};
  const gpu::Precision nv4a8{.weights = linear::Format::nvfp4, .linear = linear::Path::w4a8};
  const gpu::Precision w4a4{.weights = linear::Format::int4, .linear = linear::Path::base};
  const gpu::Precision w4a8{.weights = linear::Format::int4, .linear = linear::Path::w4a8};
  const gpu::Precision w8a8{.weights = linear::Format::int8, .linear = linear::Path::base};
  const gpu::Precision bf16{.weights = linear::Format::bf16, .linear = linear::Path::base};
  const std::vector<lora::File> no_loras;

  require(!needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "identical options must not trigger reload");
  require(!needs_weight_reload(true, cur, next, nv4, nv4a8, no_loras, no_loras),
          "switching nvfp4 <-> nvfp4a8 must reuse loaded weights without reload");

  next = cur;
  next.act_scales = "scales_b.safetensors";
  require(needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "changing act_scales must trigger reload");

  next = cur;
  next.is_nvfp4_hadamard = true;
  require(needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "changing is_nvfp4_hadamard must trigger reload");

  next = cur;
  next.hessians = "calib_hessians";
  require(needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "changing hessians dir must trigger reload");

  next = cur;
  next.av_lambda = 0.5f;
  require(needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "changing av_lambda must trigger reload");

  next = cur;
  next.keep_int8_blocks_mask = (std::uint64_t(1) << 1) | (std::uint64_t(0x7Fu) << 31);
  require(needs_weight_reload(true, cur, next, nv4, nv4, no_loras, no_loras),
          "changing keep_int8_blocks_mask must trigger reload");

  const std::array<std::string_view, 2> pairs = {"av-lambda=0.35", "keep-int8-blocks=1,31-37"};
  const model::Options parsed = model::parse(pairs);
  require(parsed.av_lambda.has_value() && *parsed.av_lambda == 0.35f, "av-lambda option parse mismatch");
  require(parsed.keep_int8_blocks_mask == ((std::uint64_t(1) << 1) | (std::uint64_t(0x7Fu) << 31)),
          "keep-int8-blocks option parse mismatch");
  const std::array<std::string_view, 1> bad_lam = {"av-lambda=-0.1"};
  require(!error_of([&] { (void)model::parse(bad_lam); }).empty(), "negative av-lambda must throw");

  const std::vector<lora::File> fold_a = {{"a.safetensors", 1.0f, lora::Apply::fold}};
  const std::vector<lora::File> branch_a = {{"a.safetensors", 1.0f, lora::Apply::branch}};
  require(needs_weight_reload(true, cur, cur, nv4, nv4, no_loras, fold_a), "adding :fold LoRA must trigger reload");
  require(!needs_weight_reload(true, cur, cur, nv4, nv4, no_loras, branch_a),
          "adding :branch LoRA must not trigger weight reload");

  require(std::string_view(quant_label(nv4)) == "NVFP4", "quant_label(nvfp4) must be NVFP4");
  require(std::string_view(quant_label(nv4a8)) == "NVFP4A8", "quant_label(nvfp4a8) must be NVFP4A8");
  require(std::string_view(quant_label(w4a4)) == "W4A4", "quant_label(w4a4) must be W4A4");
  require(std::string_view(quant_label(w4a8)) == "W4A8", "quant_label(w4a8) must be W4A8");
  require(std::string_view(quant_label(w8a8)) == "W8A8", "quant_label(w8a8) must be W8A8");
  require(std::string_view(quant_label(bf16)) == "BF16", "quant_label(bf16) must be BF16");

  const std::string qerr = error_of([&] {
    linear::quantize_weight(linear::Format::nvfp4, nullptr, std::nullopt, {}, nullptr);
  });
  require(qerr.find("nvfp4::calibrate_weight") != std::string::npos,
          "linear::quantize_weight(Format::nvfp4) must throw pointing to nvfp4::calibrate_weight, got: " + qerr);
}

}

int main() {
  return check::run("model_nvfp4_cache", [] {
    check::ScratchDir tmp("nvfp4_cache");
    test_checkpoint_detection(tmp.dir);
    test_act_scales_resolution(tmp.dir);
    test_cache_key_sensitivity(tmp.dir);
    test_corrupt_cache_auto_heal(tmp.dir);
    test_dead_pid_tmp_sweep(tmp.dir);
    test_concurrent_stream_writer(tmp.dir);
    test_reload_and_guards();
  });
}
