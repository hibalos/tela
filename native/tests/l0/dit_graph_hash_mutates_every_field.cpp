#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/layout.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::model;

constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = modalities * 6 * hidden;

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
void upload_vec(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

linear::Weight make_linear_weight(Bump& bump, linear::Format fmt, int rows, int cols, std::uint32_t seed,
                                  cudaStream_t stream, float scale_mul = 1.0f) {
  std::uint32_t s = seed;
  if (fmt == linear::Format::int4) {
    constexpr int rank = linear::int4::default_rank;
    constexpr int grp = linear::int4::default_group_size;
    const std::size_t bytes = linear::int4::weight_bytes(rows, cols, rank, grp);
    void* mem = bump.alloc<std::byte>(bytes, 256);
    linear::Weight w = linear::int4::place_weight(mem, rows, cols, rank, grp);
    std::vector<std::uint8_t> codes(std::size_t(rows) * (cols / 2));
    for (std::uint8_t& c : codes) {
      s = s * 1664525u + 1013904223u;
      const std::uint8_t lo = static_cast<std::uint8_t>(6u + ((s >> 20) & 3u));
      const std::uint8_t hi = static_cast<std::uint8_t>(6u + ((s >> 24) & 3u));
      c = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    upload_vec(static_cast<std::uint8_t*>(w.codes), codes, stream);

    std::vector<__nv_bfloat16> lu(std::size_t(rows) * rank);
    for (auto& v : lu) v = __float2bfloat16_rn(det_val(s, 0.004f * scale_mul));
    upload_vec(const_cast<__nv_bfloat16*>(w.lora_up), lu, stream);

    Arena tmp;
    const std::size_t ws_n = std::size_t(rows) * (cols / grp);
    const std::size_t ld_n = std::size_t(rank) * cols;
    const std::size_t sm_n = std::size_t(cols);
    Bump tm = Bump::measure();
    tm.alloc<__half>(ws_n, 256);
    tm.alloc<__nv_bfloat16>(ld_n, 256);
    tm.alloc<__nv_bfloat16>(sm_n, 256);
    tmp.resize(tm.bytes());
    Bump tb = Bump::over(tmp.at(0), tmp.capacity());
    auto* d_ws = tb.alloc<__half>(ws_n, 256);
    auto* d_ld = tb.alloc<__nv_bfloat16>(ld_n, 256);
    auto* d_sm = tb.alloc<__nv_bfloat16>(sm_n, 256);

    std::vector<__half> ws(ws_n, __float2half(0.003f * scale_mul));
    std::vector<__nv_bfloat16> ld(ld_n);
    for (auto& v : ld) v = __float2bfloat16_rn(det_val(s, 0.004f * scale_mul));
    std::vector<__nv_bfloat16> sm(sm_n, __float2bfloat16_rn(1.0f));
    upload_vec(d_ws, ws, stream);
    upload_vec(d_ld, ld, stream);
    upload_vec(d_sm, sm, stream);
    linear::int4::prepare_weight(d_ws, d_ld, d_sm, w, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return w;
  }

  const std::size_t scales = linear::weight_bytes(fmt, rows, 0);
  const std::size_t total = linear::weight_bytes(fmt, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = bump.alloc<std::byte>(total, 256);
  linear::Weight w{.codes = mem,
                   .scale = scales ? reinterpret_cast<float*>(mem + code_bytes) : nullptr,
                   .rows = rows,
                   .cols = cols};
  if (fmt == linear::Format::int8) {
    std::vector<std::int8_t> q(std::size_t(rows) * cols);
    for (std::int8_t& v : q) {
      s = s * 1664525u + 1013904223u;
      v = static_cast<std::int8_t>(int((s >> 24) % 7u) - 3);
    }
    std::vector<float> sc(std::size_t(rows), 0.0015f * scale_mul);
    upload_vec(static_cast<std::int8_t*>(w.codes), q, stream);
    upload_vec(w.scale, sc, stream);
  } else {
    std::vector<__nv_bfloat16> bf(std::size_t(rows) * cols);
    for (auto& v : bf) v = __float2bfloat16_rn(det_val(s, 0.003f * scale_mul));
    upload_vec(static_cast<__nv_bfloat16*>(w.codes), bf, stream);
  }
  return w;
}

struct SyntheticDit {
  Model model;
  Arena weight_arena;

  void build(const gpu::Facts& facts, linear::Format fmt, cudaStream_t stream) {
    gpu::Overrides ov;
    ov.weights = fmt;
    ov.linear = linear::Path::base;
    model.profile = gpu::pick(facts, ov);
    model.resident_blocks = block_count;

    auto measure_weight = [](Bump& b, linear::Format f, int rows, int cols) {
      const std::size_t bytes = (f == linear::Format::int4)
                                    ? linear::int4::weight_bytes(rows, cols, linear::int4::default_rank,
                                                                 linear::int4::default_group_size)
                                    : linear::weight_bytes(f, rows, cols);
      b.alloc<std::byte>(bytes, 256);
    };

    Bump m = Bump::measure();
    measure_weight(m, fmt, 3 * k_inner, hidden);
    measure_weight(m, fmt, hidden, k_inner);
    measure_weight(m, fmt, 2 * ffn, hidden);
    measure_weight(m, fmt, hidden, ffn);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(std::size_t(k_adaln_rows) * curve_dim, 256);
    m.alloc<float>(k_adaln_rows, 256);

    measure_weight(m, linear::Format::bf16, 3 * k_inner, hidden);
    measure_weight(m, linear::Format::bf16, hidden, k_inner);
    measure_weight(m, linear::Format::bf16, 2 * ffn, hidden);
    measure_weight(m, linear::Format::bf16, hidden, ffn);
    measure_weight(m, linear::Format::bf16, hidden, text_dim);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);

    m.alloc<float>(std::size_t(curve_rows) * curve_dim, 256);
    m.alloc<float>(rope_freqs, 256);
    m.alloc<__nv_bfloat16>(std::size_t(hidden) * video_in, 256);
    m.alloc<float>(hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(hidden) * audio_in, 256);
    m.alloc<float>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(2 * hidden) * curve_dim, 256);
    m.alloc<float>(2 * hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(video_in) * hidden, 256);
    m.alloc<float>(video_in, 256);
    m.alloc<__nv_bfloat16>(std::size_t(audio_in) * hidden, 256);
    m.alloc<float>(audio_in, 256);

    weight_arena.resize(m.bytes());
    Bump b = Bump::over(weight_arena.at(0), weight_arena.capacity());
    std::uint32_t s = 54321u;

    auto alloc_bf16 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const __nv_bfloat16* {
      auto* p = b.alloc<__nv_bfloat16>(n, 256);
      std::vector<__nv_bfloat16> h(n);
      for (auto& v : h) v = __float2bfloat16_rn(bias_val + det_val(s, val_scale));
      upload_vec(p, h, stream);
      return p;
    };
    auto alloc_f32 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const float* {
      auto* p = b.alloc<float>(n, 256);
      std::vector<float> h(n);
      for (float& v : h) v = bias_val + det_val(s, val_scale);
      upload_vec(p, h, stream);
      return p;
    };

    Block shared{};
    shared.format = fmt;
    shared.qkv = make_linear_weight(b, fmt, 3 * k_inner, hidden, 101u, stream);
    shared.out = make_linear_weight(b, fmt, hidden, k_inner, 202u, stream);
    shared.fc1 = make_linear_weight(b, fmt, 2 * ffn, hidden, 303u, stream);
    shared.fc2 = make_linear_weight(b, fmt, hidden, ffn, 404u, stream);
    shared.norm1 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.norm2 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.q_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.k_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.adaln = alloc_bf16(std::size_t(k_adaln_rows) * curve_dim, 0.01f);
    shared.adaln_bias = alloc_f32(k_adaln_rows, 0.01f);
    shared.base_adaln = shared.adaln;
    shared.base_adaln_bias = shared.adaln_bias;
    for (int i = 0; i < block_count; ++i) model.weights.blocks[i] = shared;

    RefinerBlock rblk{};
    rblk.qkv = make_linear_weight(b, linear::Format::bf16, 3 * k_inner, hidden, 505u, stream);
    rblk.out = make_linear_weight(b, linear::Format::bf16, hidden, k_inner, 606u, stream);
    rblk.fc1 = make_linear_weight(b, linear::Format::bf16, 2 * ffn, hidden, 707u, stream);
    rblk.fc2 = make_linear_weight(b, linear::Format::bf16, hidden, ffn, 808u, stream);
    rblk.norm1 = shared.norm1;
    rblk.norm2 = shared.norm2;
    rblk.q_norm = shared.q_norm;
    rblk.k_norm = shared.k_norm;
    for (int i = 0; i < refiner_block_count; ++i) model.weights.refiner[i] = rblk;

    Weights& w = model.weights;
    w.condition = make_linear_weight(b, linear::Format::bf16, hidden, text_dim, 909u, stream);
    w.condition.bias = alloc_bf16(hidden, 0.01f);
    w.refiner_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.curve_table = alloc_f32(std::size_t(curve_rows) * curve_dim, 0.25f);
    {
      auto* p = b.alloc<float>(rope_freqs, 256);
      std::vector<float> inv(rope_freqs);
      for (int i = 0; i < rope_freqs; ++i) inv[i] = 1.0f / std::pow(10000.0f, float(i) / float(rope_freqs));
      upload_vec(p, inv, stream);
      w.inv_freq = p;
    }
    w.has_audio = true;
    w.head.kind = HeadKind::plain;
    w.head.pdd_steps = 1;
    w.io.video_patch = alloc_bf16(std::size_t(hidden) * video_in, 0.01f);
    w.io.video_patch_bias = alloc_f32(hidden, 0.01f);
    w.io.audio_patch = alloc_bf16(std::size_t(hidden) * audio_in, 0.01f);
    w.io.audio_patch_bias = alloc_f32(hidden, 0.01f);
    w.head_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.io.head_adaln = alloc_bf16(std::size_t(2 * hidden) * curve_dim, 0.01f);
    w.io.head_adaln_bias = alloc_f32(2 * hidden, 0.01f);
    w.base_io = w.io;
    w.head.video_w = alloc_bf16(std::size_t(video_in) * hidden, 0.01f);
    w.head.video_b = alloc_f32(video_in, 0.01f);
    w.head.audio_w = alloc_bf16(std::size_t(audio_in) * hidden, 0.01f);
    w.head.audio_b = alloc_f32(audio_in, 0.01f);
    w.head.base_video_w = w.head.video_w;
    w.head.base_video_b = w.head.video_b;
    w.head.base_audio_w = w.head.audio_w;
    w.head.base_audio_b = w.head.audio_b;
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
};

Request make_small_request() {
  constexpr int text_rows = 16;
  constexpr int vt = 1, vh = 4, vw = 4, at = 4;
  const int v_rows = vt * (vh / 2) * (vw / 2);
  const int a_rows = at * audio_streams;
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
  req.layout = layout::regroup(segs, pos, std::vector<std::uint8_t>(text_rows, 1));
  std::uint32_t s = 99991u;
  req.text.resize(std::size_t(text_rows) * text_dim);
  for (auto& v : req.text) v = __float2bfloat16_rn(det_val(s, 0.25f));
  req.video_t = vt, req.video_h = vh, req.video_w = vw, req.audio_t = at;
  req.audio_scale = 1.f, req.shift_video = 3.f, req.shift_audio = 1.f;
  req.sampler = Sampler::euler;
  req.sigmas = {1.0f, 0.5f, 0.0f};
  const std::size_t vf = std::size_t(latent_channels) * vt * vh * vw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * at;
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

void run_mutation_check(Model& model, const Request& req, const plan::Settings& attn_on,
                        const plan::Settings& attn_off, const Result& baseline, cudaStream_t stream,
                        const char* field_name, bool expect_output_change = true) {
  Result graph_res;
  int captures = 0;
  {
    perf::RunScope scope;
    graph_res = model::render(model, req, attn_on, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    captures = perf::state().snapshot().graph.captures;
  }
  require(captures == 1, std::string("mutating ") + field_name + " must trigger graph cache miss (captures==1), got " +
                             std::to_string(captures));

  const Result eager_res = model::render(model, req, attn_off, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const double diff_vs_eager = max_abs_diff(graph_res.video, eager_res.video);
  require(diff_vs_eager == 0.0,
          std::string("mutating ") + field_name + ": graph vs eager max_abs=" + std::to_string(diff_vs_eager));
  if (expect_output_change) {
    const double diff_vs_base = max_abs_diff(graph_res.video, baseline.video);
    require(diff_vs_base > 1e-6,
            std::string("mutating ") + field_name + " did not change output (test not sensitive enough)");
  }
}

void test_int8_and_step_head_mutations(const gpu::Facts& facts, cudaStream_t stream) {
  SyntheticDit dit;
  dit.build(facts, linear::Format::int8, stream);
  const Request req = make_small_request();

  plan::Settings attn_on{};
  attn_on.variant = plan::Variant::dense;
  attn_on.cuda_graph = plan::CudaGraph::on;
  plan::Settings attn_off = attn_on;
  attn_off.cuda_graph = plan::CudaGraph::off;

  model::prepare(dit.model, req, attn_on, 0, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  Result baseline;
  {
    perf::RunScope scope;
    baseline = model::render(dit.model, req, attn_on, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(perf::state().snapshot().graph.captures == 1, "initial int8 capture must miss once");
  }
  {
    perf::RunScope scope;
    const Result replay = model::render(dit.model, req, attn_on, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(perf::state().snapshot().graph.captures == 0 && perf::state().snapshot().graph.replays >= 2,
            "unchanged int8 model must hit graph cache");
    require(max_abs_diff(replay.video, baseline.video) == 0.0, "replay bit-exact with baseline");
  }

  Arena aux;
  Bump am = Bump::measure();
  am.alloc<float>(hidden, 256);
  am.alloc<__nv_bfloat16>(std::size_t(4) * hidden, 256);
  am.alloc<__nv_bfloat16>(std::size_t(2) * video_in * 4, 256);
  am.alloc<__nv_bfloat16>(std::size_t(4) * hidden, 256);
  am.alloc<__nv_bfloat16>(std::size_t(2) * audio_in * 4, 256);
  aux.resize(am.bytes());
  Bump ab = Bump::over(aux.at(0), aux.capacity());

  auto* alt_out_scale = ab.alloc<float>(hidden, 256);
  upload_vec(alt_out_scale, std::vector<float>(hidden, 0.015f), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  dit.model.weights.blocks[0].out.scale = alt_out_scale;
  run_mutation_check(dit.model, req, attn_on, attn_off, baseline, stream, "blocks[0].out.scale", true);

  auto* vb_a = ab.alloc<__nv_bfloat16>(std::size_t(4) * hidden, 256);
  auto* vb_b = ab.alloc<__nv_bfloat16>(std::size_t(2) * video_in * 4, 256);
  auto* ab_a = ab.alloc<__nv_bfloat16>(std::size_t(4) * hidden, 256);
  auto* ab_b = ab.alloc<__nv_bfloat16>(std::size_t(2) * audio_in * 4, 256);
  upload_vec(vb_a, std::vector<__nv_bfloat16>(std::size_t(4) * hidden, __float2bfloat16_rn(0.05f)), stream);
  upload_vec(vb_b, std::vector<__nv_bfloat16>(std::size_t(2) * video_in * 4, __float2bfloat16_rn(0.05f)), stream);
  upload_vec(ab_a, std::vector<__nv_bfloat16>(std::size_t(4) * hidden, __float2bfloat16_rn(0.05f)), stream);
  upload_vec(ab_b, std::vector<__nv_bfloat16>(std::size_t(2) * audio_in * 4, __float2bfloat16_rn(0.05f)), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  dit.model.weights.head.kind = HeadKind::horizon_basis;
  dit.model.weights.head.video_basis = {vb_a, vb_b, 2, video_in, hidden, 4, 1.0f};
  dit.model.weights.head.audio_basis = {ab_a, ab_b, 2, audio_in, hidden, 4, 1.0f};
  dit.model.weights.head.base_video_w = dit.model.weights.head.video_w;
  dit.model.weights.head.base_audio_w = dit.model.weights.head.audio_w;
  model::prepare(dit.model, req, attn_on, 0, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  {
    perf::RunScope scope;
    const Result basis_r1 = model::render(dit.model, req, attn_on, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(perf::state().snapshot().graph.captures == 1, "horizon_basis initial capture");
    dit.model.weights.head.video_basis.scale = 2.0f;
    run_mutation_check(dit.model, req, attn_on, attn_off, basis_r1, stream, "StepHead::video_basis.scale", true);
  }
  if (dit.model.graph_cache) dit.model.graph_cache->clear(stream, true);
}

void test_int4_field_mutations(const gpu::Facts& facts, cudaStream_t stream) {
  SyntheticDit dit;
  dit.build(facts, linear::Format::int4, stream);
  const Request req = make_small_request();

  plan::Settings attn_on{};
  attn_on.variant = plan::Variant::dense;
  attn_on.cuda_graph = plan::CudaGraph::on;
  plan::Settings attn_off = attn_on;
  attn_off.cuda_graph = plan::CudaGraph::off;

  model::prepare(dit.model, req, attn_on, 0, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  Result baseline;
  {
    perf::RunScope scope;
    baseline = model::render(dit.model, req, attn_on, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(perf::state().snapshot().graph.captures == 1, "initial int4 capture must miss once");
  }

  Arena aux;
  Bump am = Bump::measure();
  am.alloc<std::byte>(linear::int4::weight_bytes(2 * ffn, hidden, linear::int4::default_rank,
                                                 linear::int4::default_group_size),
                      256);
  am.alloc<std::byte>(linear::int4::weight_bytes(hidden, ffn, linear::int4::default_rank,
                                                 linear::int4::default_group_size),
                      256);
  am.alloc<std::byte>(linear::int4::weight_bytes(hidden, k_inner, linear::int4::default_rank,
                                                 linear::int4::default_group_size),
                      256);
  aux.resize(am.bytes());
  Bump ab = Bump::over(aux.at(0), aux.capacity());

  const linear::Weight alt_fc1 = make_linear_weight(ab, linear::Format::int4, 2 * ffn, hidden, 7771u, stream, 3.0f);
  const linear::Weight alt_fc2 = make_linear_weight(ab, linear::Format::int4, hidden, ffn, 7772u, stream, 3.0f);
  const linear::Weight alt_out = make_linear_weight(ab, linear::Format::int4, hidden, k_inner, 7773u, stream, 3.0f);

  dit.model.weights.blocks[0].fc1.lora_down = alt_fc1.lora_down;
  run_mutation_check(dit.model, req, attn_on, attn_off, baseline, stream, "blocks[0].fc1.lora_down", true);

  dit.model.weights.blocks[0].fc2.lora_up = alt_fc2.lora_up;
  run_mutation_check(dit.model, req, attn_on, attn_off, baseline, stream, "blocks[0].fc2.lora_up", true);

  dit.model.weights.blocks[0].out.w_scale = alt_out.w_scale;
  run_mutation_check(dit.model, req, attn_on, attn_off, baseline, stream, "blocks[0].out.w_scale", true);

  int dummy = 0;
  auto noop_eager = [](void*, bool) {};
  auto check_hash_miss = [&](const char* label, auto&& mutate) {
    mutate();
    perf::RunScope scope;
    dispatch_dit_blocks(dit.model, req, 0, 2, 1.0f, attn_on, stream, +noop_eager, &dummy);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(perf::state().snapshot().graph.captures == 1,
            std::string("hash_weights missed mutation on ") + label);
  };

  {
    perf::RunScope scope;
    dispatch_dit_blocks(dit.model, req, 0, 2, 1.0f, attn_on, stream, +noop_eager, &dummy);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto base_ptr = reinterpret_cast<std::uintptr_t>(dit.model.weights.blocks[0].qkv.codes);
  check_hash_miss("blocks[0].qkv.bias", [&] {
    dit.model.weights.blocks[0].qkv.bias = reinterpret_cast<const __nv_bfloat16*>(base_ptr + 64);
  });
  check_hash_miss("blocks[0].qkv.smooth_scale", [&] {
    dit.model.weights.blocks[0].qkv.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(base_ptr + 128);
  });
  check_hash_miss("blocks[0].qkv.block_scale", [&] {
    dit.model.weights.blocks[0].qkv.block_scale = reinterpret_cast<const std::uint8_t*>(base_ptr + 192);
  });
  check_hash_miss("blocks[0].qkv.hadamard", [&] { dit.model.weights.blocks[0].qkv.hadamard = 16; });
  check_hash_miss("blocks[0].qkv.scale_stride", [&] { dit.model.weights.blocks[0].qkv.scale_stride = 128; });
  check_hash_miss("blocks[0].base_adaln", [&] {
    dit.model.weights.blocks[0].base_adaln = reinterpret_cast<const __nv_bfloat16*>(base_ptr + 256);
  });
  check_hash_miss("blocks[0].base_adaln_bias", [&] {
    dit.model.weights.blocks[0].base_adaln_bias = reinterpret_cast<const float*>(base_ptr + 320);
  });
  check_hash_miss("weights.adaln_unpruned", [&] { dit.model.weights.adaln_unpruned = true; });
  check_hash_miss("weights.curve_dim", [&] { dit.model.weights.curve_dim = 12; });
  check_hash_miss("weights.head_norm", [&] {
    dit.model.weights.head_norm = reinterpret_cast<const __nv_bfloat16*>(base_ptr + 384);
  });
  check_hash_miss("weights.curve_table", [&] {
    dit.model.weights.curve_table = reinterpret_cast<const float*>(base_ptr + 448);
  });
  check_hash_miss("weights.inv_freq", [&] {
    dit.model.weights.inv_freq = reinterpret_cast<const float*>(base_ptr + 512);
  });
  check_hash_miss("weights.has_audio", [&] { dit.model.weights.has_audio = false; });
  check_hash_miss("buffers.row_mod_stride", [&] { dit.model.buffers.row_mod_stride = 7; });
  if (dit.model.graph_cache) dit.model.graph_cache->clear(stream, true);
}

}  // namespace

int main() {
  return test_gpu::run("dit_graph_hash_mutates_every_field", [] {
    const gpu::Facts facts = gpu::read(0);
    auto stream = gpu::Stream::create(false, true);
    test_int8_and_step_head_mutations(facts, stream);
    test_int4_field_mutations(facts, stream);
  });
}
