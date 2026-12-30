#include "common/gpu_support.h"
#include "common/synth_safetensors.h"
#include "common/test_support.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/h3/config.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_liteca.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/layout.h"
#include "models/h3/lora_policy.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
namespace fs = std::filesystem;
using check::error_of;
using check::require;
using bf16 = __nv_bfloat16;

constexpr int k_rank = 12;
constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = 6 * modalities * hidden;

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
T* alloc_fill(Heap& heap, std::size_t count, std::uint32_t& s, float scale, cudaStream_t stream) {
  std::vector<T> h(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float v = det_val(s, scale);
    if constexpr (std::is_same_v<T, bf16>) h[i] = __float2bfloat16_rn(v);
    else h[i] = static_cast<T>(v);
  }
  auto* d = static_cast<T*>(heap.alloc(count * sizeof(T), 256));
  CUDA_CHECK(cudaMemcpyAsync(d, h.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
  return d;
}

linear::Weight make_bf16_linear(Heap& heap, int rows, int cols, std::uint32_t& s, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * cols;
  std::vector<bf16> h(n);
  for (bf16& v : h) v = __float2bfloat16_rn(det_val(s, 0.004f));
  void* d = heap.alloc(n * sizeof(bf16), 256);
  CUDA_CHECK(cudaMemcpyAsync(d, h.data(), n * sizeof(bf16), cudaMemcpyHostToDevice, stream));
  return {.codes = d, .scale = nullptr, .rows = rows, .cols = cols};
}

linear::Weight make_i8_linear(Heap& heap, int rows, int cols, std::uint32_t& s, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * cols;
  const std::size_t scales = linear::weight_bytes(linear::Format::int8, rows, 0);
  const std::size_t total = linear::weight_bytes(linear::Format::int8, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = static_cast<std::byte*>(heap.alloc(total, 256));
  std::vector<std::int8_t> q(n);
  for (std::int8_t& v : q) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<std::int8_t>(int((s >> 24) % 7u) - 3);
  }
  std::vector<float> sc(std::size_t(rows), 0.0015f);
  CUDA_CHECK(cudaMemcpyAsync(mem, q.data(), code_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(mem + code_bytes, sc.data(), scales, cudaMemcpyHostToDevice, stream));
  return {.codes = mem, .scale = reinterpret_cast<float*>(mem + code_bytes), .rows = rows, .cols = cols};
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size() && !a.empty(), "result size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

fs::path write_rank12_header_ckpt(const fs::path& path, std::uint32_t& s) {
  const std::string pfx = "model.diffusion_model.";
  test_synth::StBuilder st;

  std::vector<float> table(std::size_t(curve_rows) * k_rank);
  for (int r = 0; r < curve_rows; ++r) {
    const float t = float(r) / float(curve_rows - 1);
    for (int c = 0; c < k_rank; ++c) table[std::size_t(r) * k_rank + c] = std::sin(float(c + 1) * 3.14159f * t);
  }
  st.add_f32(pfx + "adaln_t_table", {curve_rows, k_rank}, table);

  auto rand_vec = [&](std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = det_val(s, scale);
    return v;
  };
  st.add_bf16(pfx + "final_layer.adaln_proj.linear.weight", {2 * hidden, k_rank},
              rand_vec(std::size_t(2 * hidden) * k_rank, 0.02f));
  st.add_f32(pfx + "final_layer.adaln_proj.linear.bias", {2 * hidden}, rand_vec(2 * hidden, 0.02f));
  st.add_bf16(pfx + "audio_patch_proj.weight", {hidden, audio_in}, rand_vec(std::size_t(hidden) * audio_in, 0.01f));
  st.add_bf16(pfx + "final_layer.video_out.weight", {video_in, hidden}, rand_vec(std::size_t(video_in) * hidden, 0.01f));
  st.add_bf16(pfx + "final_layer.audio_out.weight", {audio_in, hidden}, rand_vec(std::size_t(audio_in) * hidden, 0.01f));

  const std::string b0 = pfx + "blocks.0.";
  st.add_bf16(b0 + "norm1.weight", {hidden}, std::vector<float>(hidden, 1.f));
  st.add_bf16(b0 + "norm2.weight", {hidden}, std::vector<float>(hidden, 1.f));
  st.add_bf16(b0 + "attn.q_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.f));
  st.add_bf16(b0 + "attn.k_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.f));
  st.add_bf16(b0 + "adaln_proj.linear.weight", {k_adaln_rows, k_rank},
              rand_vec(std::size_t(k_adaln_rows) * k_rank, 0.02f));
  st.add_f32(b0 + "adaln_proj.linear.bias", {k_adaln_rows}, rand_vec(k_adaln_rows, 0.02f));

  st.write(path);
  return path;
}

fs::path write_rank12_adaln_lora(const fs::path& path, std::uint32_t& s, float scale) {
  constexpr int lr = 4;
  auto rand_vec = [&](std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = det_val(s, scale);
    return v;
  };
  test_synth::StBuilder st;
  st.add_bf16("blocks.0.adaln_proj.linear.lora_A.weight", {lr, k_rank}, rand_vec(std::size_t(lr) * k_rank));
  st.add_bf16("blocks.0.adaln_proj.linear.lora_B.weight", {k_adaln_rows, lr}, rand_vec(std::size_t(k_adaln_rows) * lr));
  st.add_bf16("final_layer.adaln_proj.linear.lora_A.weight", {lr, k_rank}, rand_vec(std::size_t(lr) * k_rank));
  st.add_bf16("final_layer.adaln_proj.linear.lora_B.weight", {2 * hidden, lr}, rand_vec(std::size_t(2 * hidden) * lr));
  st.write(path);
  return path;
}

void test_safetensors_rank12_load_and_fold(const fs::path& ckpt_path, const fs::path& lora_path, cudaStream_t stream) {
  const Safetensors st(ckpt_path);
  const H3Linears h3_lin = linears_for(st);
  require(h3_lin.block_adalns()[0].cols == k_rank, "linears_for(ckpt) must pick cols=12");

  const std::size_t adaln_elems = std::size_t(k_adaln_rows) * k_rank;
  const std::size_t head_elems = std::size_t(2 * hidden) * k_rank;
  std::vector<bf16> plain_blk(adaln_elems), plain_head(head_elems);
  std::vector<bf16> fold_blk(adaln_elems), fold_head(head_elems);

  auto load_once = [&](const lora::Stack& stack, std::vector<bf16>& out_blk, std::vector<bf16>& out_head) {
    Heap heap, scratch;
    std::optional<Safetensors> ov;
    detail::Load l = detail::make_load(ckpt_path, st, stack, heap, stream, {}, ov);
    require(l.curve_dim == k_rank, "make_load must detect curve_dim=12");
    if (!stack.files.empty()) {
      l.values = static_cast<float*>(scratch.alloc(adaln_elems * sizeof(float)));
      l.stage = scratch.alloc(adaln_elems * sizeof(bf16));
      const std::size_t fb =
          std::max(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.adaln_proj.linear"),
                   lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.final_layer.adaln_proj.linear"));
      l.factors = scratch.alloc(fb);
      l.fold_scratch_bytes = std::size_t(16) << 20;
      l.fold_scratch = scratch.alloc(l.fold_scratch_bytes);
    }
    const float* d_tbl = detail::upload<float>(l, "adaln_t_table", {curve_rows, l.curve_dim});
    require(d_tbl != nullptr, "adaln_t_table uploaded");
    const bf16* d_head_w = nullptr;
    const float* d_head_b = nullptr;
    detail::load_adaln_linear(l, "final_layer.adaln_proj.linear", 2 * hidden, d_head_w, d_head_b);
    Block blk0{};
    detail::load_block_header(l, 0, blk0);
    CUDA_CHECK(cudaMemcpyAsync(out_blk.data(), blk0.adaln, out_blk.size() * sizeof(bf16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out_head.data(), d_head_w, out_head.size() * sizeof(bf16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  const lora::Stack empty_stack;
  load_once(empty_stack, plain_blk, plain_head);

  const std::array<lora::File, 1> fold_files = {{{.path = lora_path, .strength = 1.f, .apply = lora::Apply::fold}}};
  const lora::Stack fold_stack = lora::open(fold_files, h3_lin.all, lora_policy());
  load_once(fold_stack, fold_blk, fold_head);

  require(std::memcmp(plain_blk.data(), fold_blk.data(), plain_blk.size() * sizeof(bf16)) != 0,
          "rank-12 :fold LoRA must update blocks.0.adaln_proj.linear");
  require(std::memcmp(plain_head.data(), fold_head.data(), plain_head.size() * sizeof(bf16)) != 0,
          "rank-12 :fold LoRA must update final_layer.adaln_proj.linear");
}

void build_synthetic_rank12_model(Model& m, const fs::path& ckpt_path, const gpu::Facts& facts, cudaStream_t stream) {
  const Safetensors st(ckpt_path);
  m.profile = gpu::pick(facts, {.weights = linear::Format::int8, .linear = linear::Path::base});
  m.plan = plan::open({.variant = plan::Variant::dense, .cuda_graph = plan::CudaGraph::on});
  m.weights.reset();
  m.heap.reset();
  m.branch_heap.reset();
  m.stream_pieces = {};
  m.vram_budget = 0;

  std::uint32_t s = 0x5A120001u;
  Weights& w = m.weights;
  const lora::Stack empty_stack;
  std::optional<Safetensors> ov;
  detail::Load l = detail::make_load(ckpt_path, st, empty_stack, m.heap, stream, {}, ov);
  require(l.curve_dim == k_rank, "build_synthetic_rank12_model: expected curve_dim=12");

  w.curve_dim = l.curve_dim;
  w.has_audio = true;
  w.curve_table = detail::upload<float>(l, "adaln_t_table", {curve_rows, l.curve_dim});
  w.inv_freq = alloc_fill<float>(m.heap, std::size_t(rope_freqs), s, 0.02f, stream);

  auto* norm_ones = static_cast<bf16*>(m.heap.alloc(std::size_t(hidden) * sizeof(bf16), 256));
  auto* qk_ones = static_cast<bf16*>(m.heap.alloc(std::size_t(head_dim) * sizeof(bf16), 256));
  {
    const std::vector<bf16> h1(hidden, __float2bfloat16_rn(1.f));
    const std::vector<bf16> h2(head_dim, __float2bfloat16_rn(1.f));
    CUDA_CHECK(cudaMemcpyAsync(norm_ones, h1.data(), h1.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(qk_ones, h2.data(), h2.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
  }
  w.refiner_norm = norm_ones;
  w.head_norm = norm_ones;

  w.condition = make_bf16_linear(m.heap, hidden, text_dim, s, stream);
  w.condition.bias = alloc_fill<bf16>(m.heap, hidden, s, 0.01f, stream);

  w.io.video_patch = alloc_fill<bf16>(m.heap, std::size_t(hidden) * video_in, s, 0.01f, stream);
  w.io.video_patch_bias = alloc_fill<float>(m.heap, hidden, s, 0.01f, stream);
  w.io.audio_patch = alloc_fill<bf16>(m.heap, std::size_t(hidden) * audio_in, s, 0.01f, stream);
  w.io.audio_patch_bias = alloc_fill<float>(m.heap, hidden, s, 0.01f, stream);
  detail::load_adaln_linear(l, "final_layer.adaln_proj.linear", 2 * hidden, w.io.head_adaln, w.io.head_adaln_bias);
  w.base_io = w.io;

  w.head.video_w = alloc_fill<bf16>(m.heap, std::size_t(video_in) * hidden, s, 0.01f, stream);
  w.head.video_b = alloc_fill<float>(m.heap, video_in, s, 0.01f, stream);
  w.head.audio_w = alloc_fill<bf16>(m.heap, std::size_t(audio_in) * hidden, s, 0.01f, stream);
  w.head.audio_b = alloc_fill<float>(m.heap, audio_in, s, 0.01f, stream);
  w.head.base_video_w = w.head.video_w;
  w.head.base_video_b = w.head.video_b;
  w.head.base_audio_w = w.head.audio_w;
  w.head.base_audio_b = w.head.audio_b;

  const linear::Weight ref_qkv = make_bf16_linear(m.heap, 3 * k_inner, hidden, s, stream);
  const linear::Weight ref_out = make_bf16_linear(m.heap, hidden, k_inner, s, stream);
  const linear::Weight ref_fc1 = make_bf16_linear(m.heap, 2 * ffn, hidden, s, stream);
  const linear::Weight ref_fc2 = make_bf16_linear(m.heap, hidden, ffn, s, stream);
  for (int i = 0; i < refiner_block_count; ++i) {
    w.refiner[std::size_t(i)] = {.qkv = ref_qkv, .out = ref_out, .fc1 = ref_fc1, .fc2 = ref_fc2,
                                 .norm1 = norm_ones, .norm2 = norm_ones, .q_norm = qk_ones, .k_norm = qk_ones};
  }

  Block shared{};
  detail::load_block_header(l, 0, shared);
  shared.base_adaln = shared.adaln;
  shared.base_adaln_bias = shared.adaln_bias;
  shared.qkv = make_i8_linear(m.heap, 3 * k_inner, hidden, s, stream);
  shared.out = make_i8_linear(m.heap, hidden, k_inner, s, stream);
  shared.fc1 = make_i8_linear(m.heap, 2 * ffn, hidden, s, stream);
  shared.fc2 = make_i8_linear(m.heap, hidden, ffn, s, stream);
  shared.format = linear::Format::int8;

  m.heap.align_granularity();
  w.non_block_bytes = m.heap.used();

  constexpr int k_tail_first = block_count - 2;
  for (int i = 0; i < k_tail_first; ++i) {
    w.blocks[std::size_t(i)] = shared;
    w.block_offset[std::size_t(i)] = w.non_block_bytes;
    w.block_bytes[std::size_t(i)] = 0;
  }

  auto build_tail_block = [&](int idx) {
    m.heap.align_granularity();
    const std::size_t blk_off = m.heap.used();
    w.block_offset[std::size_t(idx)] = blk_off;
    Block& blk = w.blocks[std::size_t(idx)];
    blk = {};
    detail::load_block_header(l, 0, blk);
    blk.base_adaln = blk.adaln;
    blk.base_adaln_bias = blk.adaln_bias;
    blk.format = linear::Format::int8;
    const std::size_t hdr_used = m.heap.used() - blk_off;
    require(hdr_used == detail::block_header_bytes(k_rank),
            "tail block header bytes must match block_header_bytes(12)");
    w.block_span[std::size_t(idx)].header_bytes = hdr_used;

    const std::array<std::pair<int, int>, 4> shapes = {{
        {3 * k_inner, hidden},
        {hidden, k_inner},
        {2 * ffn, hidden},
        {hidden, ffn},
    }};
    linear::Weight* slots[4] = {&blk.qkv, &blk.out, &blk.fc1, &blk.fc2};
    for (int j = 0; j < 4; ++j) {
      const std::size_t loff = round_up(m.heap.used(), std::size_t(256));
      *slots[j] = make_i8_linear(m.heap, shapes[std::size_t(j)].first, shapes[std::size_t(j)].second, s, stream);
      w.block_span[std::size_t(idx)].linear_offset[std::size_t(j)] = loff - blk_off;
      w.block_span[std::size_t(idx)].linear_bytes[std::size_t(j)] = m.heap.used() - loff;
    }
    w.block_bytes[std::size_t(idx)] = m.heap.used() - blk_off;
  };
  for (int i = k_tail_first; i < block_count; ++i) build_tail_block(i);
  m.heap.align_granularity();
  m.resident_blocks = block_count;
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

Request make_request(int steps, int audio_t) {
  constexpr int text_rows = 8;
  constexpr int vt = 1, vh = 4, vw = 4;
  const int v_rows = vt * (vh / 2) * (vw / 2);
  const int a_rows = audio_t * audio_streams;
  std::vector<layout::Segment> segs;
  int row = 0;
  segs.push_back({row, row + text_rows, layout::Kind::text});
  row += text_rows;
  segs.push_back({row, row + a_rows, layout::Kind::audio});
  row += a_rows;
  segs.push_back({row, row + v_rows, layout::Kind::video, vt, vh / 2, vw / 2});
  row += v_rows;
  std::vector<double> pos(std::size_t(row) * 3, 0.0);
  for (int i = 0; i < row; ++i) {
    pos[std::size_t(i) * 3 + 0] = double(i % 5);
    pos[std::size_t(i) * 3 + 1] = double((i / 5) % 7);
    pos[std::size_t(i) * 3 + 2] = double(i / 35);
  }
  Request req;
  req.layout = layout::regroup(segs, pos, std::vector<std::uint8_t>(std::size_t(text_rows), 1));
  std::uint32_t s = 0x12AB34CDu;
  req.text.resize(std::size_t(text_rows) * text_dim);
  for (bf16& v : req.text) v = __float2bfloat16_rn(det_val(s, 0.2f));
  req.video_t = vt;
  req.video_h = vh;
  req.video_w = vw;
  req.audio_t = audio_t;
  req.audio_scale = 1.f;
  req.shift_video = shift_video;
  req.shift_audio = shift_audio;
  req.sampler = Sampler::euler;
  req.sigmas.resize(std::size_t(steps) + 1);
  for (int i = 0; i <= steps; ++i) req.sigmas[std::size_t(i)] = float(steps - i) / float(steps);
  const std::size_t vf = std::size_t(latent_channels) * vt * vh * vw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * audio_t;
  req.video.resize(vf);
  req.noise_video.resize(vf);
  req.clean_video.assign(vf, 0.f);
  for (std::size_t i = 0; i < vf; ++i) req.video[i] = req.noise_video[i] = det_val(s, 0.5f);
  req.audio.resize(af);
  req.noise_audio.resize(af);
  req.clean_audio.assign(af, 0.f);
  for (std::size_t i = 0; i < af; ++i) req.audio[i] = req.noise_audio[i] = det_val(s, 0.5f);
  return req;
}

}  // namespace

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("h3_dynamic_adaln_rank", [fast] {
    const check::ScratchDir scratch("h3_dynamic_adaln_rank");
    const gpu::Facts facts = gpu::read(0);
    auto stream = gpu::Stream::create(false, true);

    std::uint32_t seed = 0x20261212u;
    const fs::path ckpt_path = write_rank12_header_ckpt(scratch.dir / "rank12_ckpt.safetensors", seed);
    const fs::path lora_path = write_rank12_adaln_lora(scratch.dir / "rank12_lora.safetensors", seed, 0.04f);

    test_safetensors_rank12_load_and_fold(ckpt_path, lora_path, stream);

    Model m;
    build_synthetic_rank12_model(m, ckpt_path, facts, stream);
    require(m.weights.curve_dim == k_rank, "model.weights.curve_dim must be 12");

    const Request req = make_request(3, fast ? 2 : 4);
    plan::Settings attn_eager{};
    attn_eager.variant = plan::Variant::dense;
    attn_eager.cuda_graph = plan::CudaGraph::off;
    attn_eager.qkv_chunk = 0;
    plan::Settings attn_graph = attn_eager;
    attn_graph.cuda_graph = plan::CudaGraph::on;

    model::prepare(m, req, attn_graph, 0, stream);
    require(m.buffers.curve_dim == k_rank, "buffers.curve_dim must be synced to 12");
    require(m.resident_blocks == block_count, "resident prepare must keep all 50 blocks");

    const Result res_eager = model::render(m, req, attn_eager, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    Result res_graph;
    {
      perf::RunScope scope;
      res_graph = model::render(m, req, attn_graph, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const perf::Snapshot snap = perf::state().snapshot();
      require(snap.graph.captures == 1 && snap.graph.replays >= 1,
              "rank-12 CUDA graph must capture once and replay");
    }
    require(max_abs_diff(res_eager.video, res_graph.video) == 0.0, "rank-12 resident eager vs graph video bit-exact");
    require(max_abs_diff(res_eager.audio, res_graph.audio) == 0.0, "rank-12 resident eager vs graph audio bit-exact");

    {
      const std::array<lora::File, 1> br_files = {
          {{.path = lora_path, .strength = 1.f, .apply = lora::Apply::branch}}};
      const lora::Stack br_stack = lora::open(br_files, linears_for(m.weights).all, lora_policy());
      model::attach_branches(m, br_stack, stream);
      require(m.weights.blocks[0].adaln != m.weights.blocks[0].base_adaln,
              ":branch LoRA must shadow-fold rank-12 block adaln");
      require(m.weights.io.head_adaln != m.weights.base_io.head_adaln,
              ":branch LoRA must shadow-fold rank-12 head_adaln");
      const Result br_eager = model::render(m, req, attn_eager, stream);
      Result br_graph;
      {
        perf::RunScope scope;
        br_graph = model::render(m, req, attn_graph, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(perf::state().snapshot().graph.captures == 1, "branch LoRA must recapture graph");
      }
      require(max_abs_diff(br_eager.video, br_graph.video) == 0.0, "rank-12 :branch eager vs graph bit-exact");
      require(max_abs_diff(br_eager.video, res_eager.video) > 1e-6, "rank-12 :branch must change output");

      model::clear_branches(m, false);
      const Result cleared = model::render(m, req, attn_eager, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require(max_abs_diff(cleared.video, res_eager.video) == 0.0, "clear_branches must restore baseline bit-exact");
    }

    if (!m.heap.is_fallback()) {
      const std::size_t owned = m.heap.mapped() + m.branch_heap.mapped() + m.arena.capacity();
      const std::size_t target_usable = m.weights.non_block_bytes + (420ull << 20);
      const std::size_t probe_cap = target_usable + (std::size_t(4) << 30);
      const std::size_t probe_usable = vram::usable_bytes(0, owned, probe_cap, 0);
      if (probe_usable >= target_usable && probe_usable < probe_cap) {
        m.vram_budget = target_usable + (probe_cap - probe_usable);
        model::prepare(m, req, attn_eager, 0, stream);
        require(m.resident_blocks < block_count,
                "tight vram_budget must stream rank-12 tail blocks (got resident=" +
                    std::to_string(m.resident_blocks) + ")");
        const Result streamed = model::render(m, req, attn_eager, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(max_abs_diff(streamed.video, res_eager.video) == 0.0,
                "rank-12 streamed render must match resident bit-exact");
        require(max_abs_diff(streamed.audio, res_eager.audio) == 0.0,
                "rank-12 streamed audio must match resident bit-exact");
        m.vram_budget = 0;
        model::prepare(m, req, attn_eager, 0, stream);
        require(m.resident_blocks == block_count, "restoring vram_budget=0 must restore resident blocks");
      }
    }

    {
      const Request req_lc = make_request(12, fast ? 2 : 4);
      const liteca::Basis basis = model::build_h3_basis(m, req_lc, 3, true, stream);
      require(basis.live_rank >= 1 && basis.weights_bf16.size() == std::size_t(100) * 3 * 2 * hidden,
              "build_h3_basis must succeed for rank-12 model");
      for (const bf16& v : basis.weights_bf16) require(std::isfinite(__bfloat162float(v)), "basis weight finite");

      plan::Settings attn_lc{};
      attn_lc.variant = plan::Variant::dense;
      attn_lc.cuda_graph = plan::CudaGraph::off;
      attn_lc.step_cache = plan::StepCache::liteca;
      model::prepare(m, req_lc, attn_lc, 0, stream);
      const Result res_lc = model::render(m, req_lc, attn_lc, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require(!res_lc.video.empty() && !res_lc.audio.empty(), "rank-12 LiteCA render produced outputs");
      for (float v : res_lc.video) require(std::isfinite(v), "rank-12 LiteCA video finite");
      for (float v : res_lc.audio) require(std::isfinite(v), "rank-12 LiteCA audio finite");
    }

    {
      m.controlnet = std::make_unique<ControlNet>();
      m.controlnet->path = scratch.dir / "rank8_cn.safetensors";
      m.controlnet->header.curve_dim = 8;
      Request cn_req = req;
      cn_req.control_latent.assign(req.video.size(), 0.f);
      const std::string cn_err = error_of([&] { controlnet::prepare(m, cn_req, attn_eager, stream); });
      require(cn_err.find("rank 8") != std::string::npos, "controlnet::prepare rank mismatch guard: " + cn_err);
      m.controlnet.reset();

      Request dwd_req = req;
      dwd_req.dwd_adapter = scratch.dir / "rank8_dwd.safetensors";
      model::prepare(m, dwd_req, attn_eager, 0, stream);
      const std::string dwd_err = error_of([&] { (void)model::render(m, dwd_req, attn_eager, stream); });
      require(dwd_err.find("rank 8") != std::string::npos, "run_denoise_loop DWD rank mismatch guard: " + dwd_err);
    }

    if (m.graph_cache) m.graph_cache->clear(stream, true);
    std::printf("h3_dynamic_adaln_rank: PASS\n");
  });
}
