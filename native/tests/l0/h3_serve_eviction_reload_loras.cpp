#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/common/graph.h"
#include "models/h3/cache.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/layout.h"
#include "models/h3/lora_policy.h"
#include "models/h3/pipeline/internal.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

constexpr int k_inner = model::heads * model::head_dim;
constexpr int k_adaln_rows = model::modalities * 6 * model::hidden;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void add_bf16(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c, float val) {
  std::vector<__nv_bfloat16> vals(std::size_t(r) * std::size_t(c), __float2bfloat16(val));
  std::vector<std::byte> raw(vals.size() * sizeof(__nv_bfloat16));
  std::memcpy(raw.data(), vals.data(), raw.size());
  out.push_back({name, Dtype::bf16, {r, c}, std::move(raw)});
}

void add_f32_scalar(std::vector<TensorBuf>& out, const std::string& name, float value) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, Dtype::f32, {}, std::move(b)});
}

void write_test_lora(const fs::path& path, const std::vector<lora::Linear>& linears, float val) {
  constexpr std::int64_t k_rank = 4;
  std::vector<TensorBuf> bufs;
  auto add_target = [&](std::size_t idx, const std::string& prefix) {
    const lora::Linear& lin = linears[idx];
    add_bf16(bufs, prefix + ".lora_down.weight", k_rank, lin.cols, val);
    add_bf16(bufs, prefix + ".lora_up.weight", lin.rows, k_rank, val);
    add_f32_scalar(bufs, prefix + ".alpha", float(k_rank));
  };
  add_target(0u, "lora_unet_blocks_0_attn_qkv_proj");
  add_target(1u, "lora_unet_blocks_0_attn_out_proj");
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs) views.push_back({b.name, {b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  write_safetensors(path, views);
}

void write_test_overlay(const fs::path& path) {
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "video_patch_proj.weight", model::hidden, model::video_in, 0.015f);
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs) views.push_back({b.name, {b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  write_safetensors(path, views);
}

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
T* alloc_fill(Heap& heap, std::size_t n, std::uint32_t& seed, float scale, cudaStream_t stream) {
  auto* p = static_cast<T*>(heap.alloc(n * sizeof(T), 256));
  std::vector<T> host(n);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    for (auto& v : host) v = __float2bfloat16_rn(det_val(seed, scale));
  } else if constexpr (std::is_same_v<T, float>) {
    for (auto& v : host) v = det_val(seed, scale);
  } else {
    for (auto& v : host) v = static_cast<T>((int(seed = seed * 1664525u + 1013904223u) >> 25) & 7);
  }
  CUDA_CHECK(cudaMemcpyAsync(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return p;
}

linear::Weight make_bf16_linear(Heap& heap, int rows, int cols, std::uint32_t& seed, cudaStream_t stream) {
  linear::Weight w{};
  w.rows = rows, w.cols = cols;
  w.codes = alloc_fill<__nv_bfloat16>(heap, std::size_t(rows) * cols, seed, 0.02f, stream);
  return w;
}

linear::Weight make_i8_linear(Heap& heap, int rows, int cols, std::uint32_t& seed, cudaStream_t stream) {
  linear::Weight w{};
  w.rows = rows, w.cols = cols;
  w.codes = alloc_fill<std::int8_t>(heap, std::size_t(rows) * cols, seed, 1.f, stream);
  std::vector<float> sc(std::size_t(rows), 0.002f);
  auto* d_sc = static_cast<float*>(heap.alloc(sc.size() * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(d_sc, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  w.scale = d_sc;
  return w;
}

void build_synthetic_h3_model(model::Model& m, const models::h3::DitReloadSpec& spec, const lora::Stack& stack,
                              cudaStream_t stream) {
  const gpu::Facts facts = gpu::read(0);
  m.profile = gpu::pick(facts, {.weights = linear::Format::int8, .linear = linear::Path::base});
  m.plan = plan::open({.variant = plan::Variant::dense, .cuda_graph = plan::CudaGraph::on});
  m.weights.reset();
  m.weights.has_audio = spec.has_audio;
  m.weights.head = spec.head;

  std::uint32_t s = 0xCAFE1234u;
  auto& w = m.weights;
  auto* norm_ones = static_cast<__nv_bfloat16*>(m.heap.alloc(std::size_t(model::hidden) * sizeof(__nv_bfloat16), 256));
  auto* qk_ones = static_cast<__nv_bfloat16*>(m.heap.alloc(std::size_t(model::head_dim) * sizeof(__nv_bfloat16), 256));
  {
    std::vector<__nv_bfloat16> h1(model::hidden, __float2bfloat16(1.f));
    std::vector<__nv_bfloat16> h2(model::head_dim, __float2bfloat16(1.f));
    CUDA_CHECK(cudaMemcpyAsync(norm_ones, h1.data(), h1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(qk_ones, h2.data(), h2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  }
  w.refiner_norm = norm_ones;
  w.head_norm = norm_ones;
  w.curve_table = alloc_fill<float>(m.heap, std::size_t(model::curve_rows) * model::curve_dim, s, 0.05f, stream);
  w.inv_freq = alloc_fill<float>(m.heap, std::size_t(model::rope_freqs), s, 0.02f, stream);
  w.condition = make_bf16_linear(m.heap, model::hidden, model::text_dim, s, stream);
  w.condition.bias = alloc_fill<__nv_bfloat16>(m.heap, model::hidden, s, 0.01f, stream);

  std::vector<__nv_bfloat16> vp_host(std::size_t(model::hidden) * model::video_in, __float2bfloat16(0.01f));
  if (!spec.overlay.empty()) {
    const Safetensors ov(spec.overlay);
    const TensorView& tv = ov.at("video_patch_proj.weight");
    std::memcpy(vp_host.data(), tv.data, tv.bytes);
  }
  auto* vp_dev = static_cast<__nv_bfloat16*>(m.heap.alloc(vp_host.size() * sizeof(__nv_bfloat16), 256));
  CUDA_CHECK(cudaMemcpyAsync(vp_dev, vp_host.data(), vp_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  w.io.video_patch = vp_dev;
  w.io.video_patch_bias = alloc_fill<float>(m.heap, model::hidden, s, 0.01f, stream);
  w.io.audio_patch = alloc_fill<__nv_bfloat16>(m.heap, std::size_t(model::hidden) * model::audio_in * model::audio_streams, s, 0.01f, stream);
  w.io.audio_patch_bias = alloc_fill<float>(m.heap, model::hidden, s, 0.01f, stream);
  w.io.head_adaln = alloc_fill<__nv_bfloat16>(m.heap, std::size_t(2 * model::hidden) * model::curve_dim, s, 0.01f, stream);
  w.io.head_adaln_bias = alloc_fill<float>(m.heap, 2 * model::hidden, s, 0.01f, stream);
  w.base_io = w.io;

  w.head.video_w = alloc_fill<__nv_bfloat16>(m.heap, std::size_t(model::video_in) * model::hidden, s, 0.01f, stream);
  w.head.video_b = alloc_fill<float>(m.heap, model::video_in, s, 0.01f, stream);
  w.head.audio_w = alloc_fill<__nv_bfloat16>(m.heap, std::size_t(model::audio_in * model::audio_streams) * model::hidden, s, 0.01f, stream);
  w.head.audio_b = alloc_fill<float>(m.heap, model::audio_in * model::audio_streams, s, 0.01f, stream);
  w.head.base_video_w = w.head.video_w, w.head.base_video_b = w.head.video_b;
  w.head.base_audio_w = w.head.audio_w, w.head.base_audio_b = w.head.audio_b;

  const linear::Weight ref_qkv = make_bf16_linear(m.heap, 3 * k_inner, model::hidden, s, stream);
  const linear::Weight ref_out = make_bf16_linear(m.heap, model::hidden, k_inner, s, stream);
  const linear::Weight ref_fc1 = make_bf16_linear(m.heap, 2 * model::ffn, model::hidden, s, stream);
  const linear::Weight ref_fc2 = make_bf16_linear(m.heap, model::hidden, model::ffn, s, stream);
  for (int i = 0; i < model::refiner_block_count; ++i) {
    w.refiner[static_cast<std::size_t>(i)] = {.qkv = ref_qkv, .out = ref_out, .fc1 = ref_fc1, .fc2 = ref_fc2,
                                              .norm1 = norm_ones, .norm2 = norm_ones, .q_norm = qk_ones, .k_norm = qk_ones};
  }

  const linear::Weight blk_qkv = make_i8_linear(m.heap, 3 * k_inner, model::hidden, s, stream);
  const linear::Weight blk_out = make_i8_linear(m.heap, model::hidden, k_inner, s, stream);
  const linear::Weight blk_fc1 = make_i8_linear(m.heap, 2 * model::ffn, model::hidden, s, stream);
  const linear::Weight blk_fc2 = make_i8_linear(m.heap, model::hidden, model::ffn, s, stream);
  const __nv_bfloat16* adaln_w = alloc_fill<__nv_bfloat16>(m.heap, std::size_t(k_adaln_rows) * model::curve_dim, s, 0.01f, stream);
  const float* adaln_b = alloc_fill<float>(m.heap, k_adaln_rows, s, 0.01f, stream);

  const float fold_delta = lora::has_entries(stack, lora::Apply::fold, "transformer_blocks.0.attn.to_q") ? 0.0005f : 0.f;
  linear::Weight blk0_qkv = blk_qkv;
  if (fold_delta > 0.f) {
    std::vector<float> folded_sc(std::size_t(3 * k_inner), 0.002f + fold_delta);
    auto* d_sc = static_cast<float*>(m.heap.alloc(folded_sc.size() * sizeof(float), 256));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, folded_sc.data(), folded_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    blk0_qkv.scale = d_sc;
  }

  m.heap.align_granularity();
  w.non_block_bytes = m.heap.used();
  for (int b = 0; b < model::block_count; ++b) {
    w.blocks[static_cast<std::size_t>(b)] = {
        .qkv = (b == 0) ? blk0_qkv : blk_qkv,
        .out = blk_out,
        .fc1 = blk_fc1,
        .fc2 = blk_fc2,
        .format = linear::Format::int8,
        .norm1 = norm_ones,
        .norm2 = norm_ones,
        .q_norm = qk_ones,
        .k_norm = qk_ones,
        .adaln = adaln_w,
        .base_adaln = adaln_w,
        .adaln_bias = adaln_b,
        .base_adaln_bias = adaln_b,
    };
  }
  m.resident_blocks = model::block_count;
  model::attach_branches(m, stack, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

layout::Layout make_layout(int text_rows, int video_t, int video_h, int video_w, int audio_t) {
  const int v_rows = video_t * (video_h / 2) * (video_w / 2);
  const int a_rows = audio_t * model::audio_streams;
  std::vector<layout::Segment> segs;
  int row = 0;
  segs.push_back({row, row + text_rows, layout::Kind::text});
  row += text_rows;
  if (a_rows > 0) {
    segs.push_back({row, row + a_rows, layout::Kind::audio});
    row += a_rows;
  }
  segs.push_back({row, row + v_rows, layout::Kind::video, video_t, video_h / 2, video_w / 2});
  row += v_rows;
  std::vector<double> pos(std::size_t(row) * 3, 0.0);
  for (int i = 0; i < row; ++i) {
    pos[std::size_t(i) * 3 + 0] = double(i % 7);
    pos[std::size_t(i) * 3 + 1] = double((i / 7) % 11);
    pos[std::size_t(i) * 3 + 2] = double(i / 77);
  }
  std::vector<std::uint8_t> tags(std::size_t(text_rows), 1);
  return layout::regroup(segs, pos, tags);
}

model::Request make_request() {
  model::Request req;
  req.video_t = 1, req.video_h = 4, req.video_w = 4, req.audio_t = 4, req.audio_scale = 1.f;
  constexpr int k_text = 8;
  req.layout = make_layout(k_text, req.video_t, req.video_h, req.video_w, req.audio_t);
  req.text.resize(std::size_t(k_text) * model::text_dim, __float2bfloat16(0.05f));
  req.sigmas = {1.0f, 0.7f, 0.35f, 0.0f};
  req.sampler = model::Sampler::euler;
  req.shift_video = 1.f, req.shift_audio = 1.f;
  std::uint32_t s = 0x12345u;
  const std::size_t vf = std::size_t(model::latent_channels) * req.video_t * req.video_h * req.video_w;
  const std::size_t af = std::size_t(model::audio_in) * model::audio_streams * req.audio_t;
  req.video.resize(vf);
  req.noise_video.resize(vf);
  req.clean_video.resize(vf, 0.f);
  for (std::size_t i = 0; i < vf; ++i) req.video[i] = req.noise_video[i] = det_val(s, 0.5f);
  req.audio.resize(af);
  req.noise_audio.resize(af);
  req.clean_audio.resize(af, 0.f);
  for (std::size_t i = 0; i < af; ++i) req.audio[i] = req.noise_audio[i] = det_val(s, 0.5f);
  return req;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size() && !a.empty(), "result size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

}  // namespace

int main() {
  return test_gpu::run("h3_serve_eviction_reload_loras", [] {
    check::ScratchDir scratch("h3_serve_eviction_reload_loras");
    gpu::Stream stream = gpu::Stream::create(false);

    {
      model::GraphCache<int> empty_cache;
      empty_cache.clear(stream, true);
    }
    require(cuda::memory_ledger().snapshot().healthy, "empty GraphCache teardown + explicit clear must keep ledger healthy");

    const auto linears = model::linears_for(true, 1, 1).all;
    const fs::path fold_path = scratch.dir / "fold_lora.safetensors";
    const fs::path branch_path = scratch.dir / "branch_lora.safetensors";
    const fs::path overlay_path = scratch.dir / "overlay.safetensors";
    write_test_lora(fold_path, linears, 0.02f);
    write_test_lora(branch_path, linears, 0.03f);
    write_test_overlay(overlay_path);

    const models::h3::DitReloadSpec reload_spec{
        .overlay = overlay_path,
        .eff_loras = {{.path = fold_path, .strength = 1.f, .apply = lora::Apply::fold},
                      {.path = branch_path, .strength = 0.8f, .apply = lora::Apply::branch}},
        .cn_bytes = 0,
        .has_audio = true,
        .head = {.kind = model::HeadKind::plain},
    };
    const plan::Settings attn{.variant = plan::Variant::dense, .cuda_graph = plan::CudaGraph::on};
    const model::Request req = make_request();

    model::Model m;
    {
      const lora::Stack stack1 = lora::open(reload_spec.eff_loras, linears, model::lora_policy());
      build_synthetic_h3_model(m, reload_spec, stack1, stream);
    }
    model::prepare(m, req, attn, 0, stream);
    const model::Result r1 = model::render(m, req, attn, stream);
    require(m.graph_cache != nullptr && !m.graph_cache->entries.empty(),
            "Request #1 with cuda_graph=on must populate graph_cache");

    {
      const perf::RunScope perf_scope;
      const os::ScopedRamBudget tight_ram(std::size_t(1) << 30);
      const std::size_t mapped_before = m.heap.mapped();
      int evict_calls = 0;
      const std::function<void()> on_prompt_miss = [&] {
        ++evict_calls;
        models::h3::evict_model_for_reload(m, reload_spec, stream, "encode_evict");
      };
      engine::Prompt cached_prompt;
      cached_prompt.states.assign(std::size_t(8) * model::text_dim, __nv_bfloat16{});
      cached_prompt.tags.assign(8, 1);

      tela_inputs cached_in{};
      cached_in.prompt = "cached tight ram render";
      cached_in.width = 64;
      cached_in.height = 64;
      cached_in.frames = 1;
      engine::PackSettings cached_pack{};
      cached_pack.is_image_model = true;
      const engine::Geometry cached_geom = engine::geometry(cached_in, cached_pack);

      engine::Encoders cached_enc{
          .try_prompt_cache = [&](const tela_inputs&, const engine::Geometry&) -> std::optional<engine::Prompt> {
            return cached_prompt;
          },
          .prepare = [&](const tela_inputs&, const engine::Geometry&, bool np, bool, bool, bool, bool) {
            models::h3::invoke_on_prompt_miss(np, &on_prompt_miss);
          },
          .prompt = [&](const tela_inputs&, const engine::Geometry&) { return cached_prompt; },
      };
      engine::Cache prompt_cache("tight_ram_cached", cached_enc);
      (void)prompt_cache.refresh(cached_in, cached_geom, false);
      (void)models::h3::resolve_window_prompt(
          true, [&] { return std::optional<engine::Prompt>(cached_prompt); }, &on_prompt_miss,
          [&] { return cached_prompt; });

      require(evict_calls == 0, "cached-prompt render on tight host RAM must not trigger encode_evict");
      require(m.heap.mapped() == mapped_before && mapped_before > 0 && m.graph_cache != nullptr,
              "cached-prompt render on tight host RAM preserves resident DiT and graph_cache");
      const model::Result r_cached = model::render(m, req, attn, stream);
      require(max_abs_diff(r1.video, r_cached.video) == 0.0 && max_abs_diff(r1.audio, r_cached.audio) == 0.0,
              "cached-prompt render matches Request #1 bit-exact");
      const perf::Snapshot perf_snap = perf::state().snapshot();
      require(perf_snap.heap_parks == 0, "cached-prompt render on tight host RAM must record 0 heap_parks");
      const bool has_dit_reload = std::ranges::any_of(
          perf_snap.fields, [](const auto& kv) { return kv.first == "dit_reload_ms"; });
      require(!has_dit_reload, "cached-prompt render on tight host RAM must have dit_reload_ms == 0 (unset)");
    }

    models::h3::evict_model_for_reload(m, reload_spec, stream, "tight_ram_evict");
    require(m.graph_cache == nullptr, "graph_cache must be empty after eviction");
    require(m.heap.mapped() == 0 && m.branch_heap.mapped() == 0 && m.arena.capacity() == 0,
            "evict_model_for_reload must release DiT heaps and arena");
    require(m.weights.has_audio == reload_spec.has_audio && m.weights.head.kind == reload_spec.head.kind,
            "evict_model_for_reload must preserve has_audio and head metadata");

    models::h3::reset_graph_cache(m, stream, true);
    require(m.graph_cache == nullptr, "POST /free graph reset on already-evicted model stays empty and safe");
    require(reload_spec.eff_loras.size() == 2 && reload_spec.overlay == overlay_path,
            "immutable DitReloadSpec preserves :fold + :branch LoRAs and overlay across eviction + POST /free");

    {
      const lora::Stack stack2 = lora::open(reload_spec.eff_loras, linears, model::lora_policy());
      build_synthetic_h3_model(m, reload_spec, stack2, stream);
    }
    model::prepare(m, req, attn, 0, stream);
    const model::Result r2 = model::render(m, req, attn, stream);
    require(m.graph_cache != nullptr && !m.graph_cache->entries.empty(),
            "Request #2 must recapture CUDA graph after reload");
    require(max_abs_diff(r1.video, r2.video) == 0.0,
            "Request #2 video must match Request #1 bit-exact (max_abs_diff == 0.0)");
    require(max_abs_diff(r1.audio, r2.audio) == 0.0,
            "Request #2 audio must match Request #1 bit-exact (max_abs_diff == 0.0)");

    models::h3::ensure_vram(m, 0, std::size_t(1) << 20, stream, std::size_t(512) << 20, std::size_t(128) << 20,
                            "tight_ensure_vram");
    require(m.graph_cache == nullptr, "ensure_vram eviction path must reset graph_cache and trim pool");
    require(cuda::memory_ledger().snapshot().healthy, "memory_ledger remains healthy after full serve eviction cycle");
  });
}
