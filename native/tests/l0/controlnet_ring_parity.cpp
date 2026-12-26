#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/os.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/h3/config.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/layout.h"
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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using check::require;

constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = modalities * 6 * hidden;
constexpr int k_cn_blocks = 4;
constexpr std::array<int, k_cn_blocks> k_cn_layers{0, 12, 25, 37};

float det_val(std::uint32_t& s, float scale) noexcept {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
void upload_vec(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

linear::Weight alloc_linear_heap(Heap& heap, linear::Format fmt, int rows, int cols, std::uint32_t seed,
                                 cudaStream_t stream) {
  std::uint32_t s = seed;
  const std::size_t scales = linear::weight_bytes(fmt, rows, 0);
  const std::size_t total = linear::weight_bytes(fmt, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = static_cast<std::byte*>(heap.alloc(total, 256));
  linear::Weight w{
      .codes = mem,
      .scale = scales ? reinterpret_cast<float*>(mem + code_bytes) : nullptr,
      .rows = rows,
      .cols = cols,
  };
  if (fmt == linear::Format::int8) {
    std::vector<std::int8_t> q(std::size_t(rows) * cols);
    for (std::int8_t& v : q) {
      s = s * 1664525u + 1013904223u;
      v = static_cast<std::int8_t>(int((s >> 24) % 7u) - 3);
    }
    std::vector<float> sc(std::size_t(rows), 0.0015f);
    upload_vec(static_cast<std::int8_t*>(w.codes), q, stream);
    upload_vec(w.scale, sc, stream);
  } else {
    std::vector<__nv_bfloat16> bf(std::size_t(rows) * cols);
    for (auto& v : bf) v = __float2bfloat16_rn(det_val(s, 0.003f));
    upload_vec(static_cast<__nv_bfloat16*>(w.codes), bf, stream);
  }
  return w;
}

template <class T>
const T* alloc_heap_vals(Heap& heap, std::size_t n, std::uint32_t& s, float scale, float bias, cudaStream_t stream) {
  auto* p = static_cast<T*>(heap.alloc(n * sizeof(T), 256));
  std::vector<T> h(n);
  for (T& v : h) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) v = __float2bfloat16_rn(bias + det_val(s, scale));
    else v = bias + det_val(s, scale);
  }
  upload_vec(p, h, stream);
  return p;
}

Block alloc_block_heap(Heap& heap, linear::Format fmt, std::uint32_t seed, cudaStream_t stream) {
  std::uint32_t s = seed;
  Block blk{};
  blk.format = fmt;
  blk.norm1 = alloc_heap_vals<__nv_bfloat16>(heap, hidden, s, 0.04f, 1.0f, stream);
  blk.norm2 = alloc_heap_vals<__nv_bfloat16>(heap, hidden, s, 0.04f, 1.0f, stream);
  blk.q_norm = alloc_heap_vals<__nv_bfloat16>(heap, head_dim, s, 0.04f, 1.0f, stream);
  blk.k_norm = alloc_heap_vals<__nv_bfloat16>(heap, head_dim, s, 0.04f, 1.0f, stream);
  blk.adaln = alloc_heap_vals<__nv_bfloat16>(heap, std::size_t(k_adaln_rows) * curve_dim, s, 0.01f, 0.0f, stream);
  blk.adaln_bias = alloc_heap_vals<float>(heap, k_adaln_rows, s, 0.01f, 0.0f, stream);
  blk.qkv = alloc_linear_heap(heap, fmt, 3 * k_inner, hidden, seed + 11u, stream);
  blk.out = alloc_linear_heap(heap, fmt, hidden, k_inner, seed + 22u, stream);
  blk.fc1 = alloc_linear_heap(heap, fmt, 2 * ffn, hidden, seed + 33u, stream);
  blk.fc2 = alloc_linear_heap(heap, fmt, hidden, ffn, seed + 44u, stream);
  return blk;
}

std::unique_ptr<ControlNet> make_synthetic_controlnet(linear::Format fmt, cudaStream_t stream) {
  auto net = std::make_unique<ControlNet>();
  net->format = fmt;
  net->header.blocks = k_cn_blocks;
  net->header.in_channels = latent_channels;
  net->header.injection_layers.assign(k_cn_layers.begin(), k_cn_layers.end());
  net->block_at_layer.fill(-1);

  std::uint32_t s = 91011u;
  net->before_proj = alloc_linear_heap(net->heap, linear::Format::bf16, hidden, hidden, 701u, stream);
  net->before_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
  net->proj_in = alloc_heap_vals<__nv_bfloat16>(net->heap, std::size_t(hidden) * video_in, s, 0.005f, 0.0f, stream);
  net->proj_in_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
  net->heap.align_granularity();
  net->non_block_bytes = net->heap.used();

  net->blocks.reserve(k_cn_blocks);
  net->block_offset.reserve(k_cn_blocks);
  net->block_bytes.reserve(k_cn_blocks);
  for (int i = 0; i < k_cn_blocks; ++i) {
    net->heap.align_granularity();
    const std::size_t start = net->heap.used();
    ControlBlock cb{};
    cb.inject_layer = k_cn_layers[std::size_t(i)];
    cb.base = alloc_block_heap(net->heap, fmt, 2000u + std::uint32_t(i) * 97u, stream);
    cb.after_proj = alloc_linear_heap(net->heap, linear::Format::bf16, hidden, hidden, 3000u + std::uint32_t(i) * 53u, stream);
    cb.after_bias = alloc_heap_vals<float>(net->heap, hidden, s, 0.01f, 0.0f, stream);
    net->blocks.push_back(cb);
    net->block_offset.push_back(start);
    net->block_bytes.push_back(net->heap.used() - start);
    net->block_at_layer[std::size_t(cb.inject_layer)] = i;
  }
  net->heap.align_granularity();
  net->resident_blocks = k_cn_blocks;
  net->ring_slots = 0;
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return net;
}

struct SyntheticDit {
  Model model;
  check::TempDir tmp_dir{"tela_cn_ring_parity_"};
  std::shared_ptr<const os::MappedFile> blk_file;

  void build(const gpu::Facts& facts, linear::Format fmt, bool vmm_blocks, cudaStream_t stream) {
    gpu::Overrides ov;
    ov.weights = fmt;
    ov.linear = linear::Path::base;
    model.profile = gpu::pick(facts, ov);
    model.resident_blocks = block_count;

    std::uint32_t s = 12345u;
    Weights& w = model.weights;
    w.condition = alloc_linear_heap(model.heap, linear::Format::bf16, hidden, text_dim, 555u, stream);
    w.refiner_norm = alloc_heap_vals<__nv_bfloat16>(model.heap, hidden, s, 0.03f, 1.0f, stream);
    RefinerBlock rblk{};
    rblk.qkv = alloc_linear_heap(model.heap, linear::Format::bf16, 3 * k_inner, hidden, 505u, stream);
    rblk.out = alloc_linear_heap(model.heap, linear::Format::bf16, hidden, k_inner, 606u, stream);
    rblk.fc1 = alloc_linear_heap(model.heap, linear::Format::bf16, 2 * ffn, hidden, 707u, stream);
    rblk.fc2 = alloc_linear_heap(model.heap, linear::Format::bf16, hidden, ffn, 808u, stream);
    rblk.norm1 = alloc_heap_vals<__nv_bfloat16>(model.heap, hidden, s, 0.03f, 1.0f, stream);
    rblk.norm2 = alloc_heap_vals<__nv_bfloat16>(model.heap, hidden, s, 0.03f, 1.0f, stream);
    rblk.q_norm = alloc_heap_vals<__nv_bfloat16>(model.heap, head_dim, s, 0.03f, 1.0f, stream);
    rblk.k_norm = alloc_heap_vals<__nv_bfloat16>(model.heap, head_dim, s, 0.03f, 1.0f, stream);
    for (int i = 0; i < refiner_block_count; ++i) w.refiner[std::size_t(i)] = rblk;

    w.curve_table = alloc_heap_vals<float>(model.heap, std::size_t(curve_rows) * curve_dim, s, 0.1f, 0.0f, stream);
    std::vector<float> freqs(rope_freqs);
    for (int i = 0; i < rope_freqs; ++i) freqs[std::size_t(i)] = std::pow(10000.f, -float(i) / float(rope_freqs));
    auto* d_freq = static_cast<float*>(model.heap.alloc(freqs.size() * sizeof(float), 256));
    upload_vec(d_freq, freqs, stream);
    w.inv_freq = d_freq;
    w.io.video_patch = alloc_heap_vals<__nv_bfloat16>(model.heap, std::size_t(hidden) * video_in, s, 0.01f, 0.0f, stream);
    w.io.video_patch_bias = alloc_heap_vals<float>(model.heap, hidden, s, 0.01f, 0.0f, stream);
    w.io.audio_patch = alloc_heap_vals<__nv_bfloat16>(model.heap, std::size_t(hidden) * audio_in, s, 0.01f, 0.0f, stream);
    w.io.audio_patch_bias = alloc_heap_vals<float>(model.heap, hidden, s, 0.01f, 0.0f, stream);
    w.head_norm = alloc_heap_vals<__nv_bfloat16>(model.heap, hidden, s, 0.03f, 1.0f, stream);
    w.io.head_adaln = alloc_heap_vals<__nv_bfloat16>(model.heap, std::size_t(2 * hidden) * curve_dim, s, 0.01f, 0.0f, stream);
    w.io.head_adaln_bias = alloc_heap_vals<float>(model.heap, 2 * hidden, s, 0.01f, 0.0f, stream);
    w.head.video_w = alloc_heap_vals<__nv_bfloat16>(model.heap, std::size_t(video_in) * hidden, s, 0.01f, 0.0f, stream);
    w.head.video_b = alloc_heap_vals<float>(model.heap, video_in, s, 0.01f, 0.0f, stream);
    w.head.audio_w = alloc_heap_vals<__nv_bfloat16>(model.heap, std::size_t(audio_in) * hidden, s, 0.01f, 0.0f, stream);
    w.head.audio_b = alloc_heap_vals<float>(model.heap, audio_in, s, 0.01f, 0.0f, stream);
    w.base_io = w.io;
    w.has_audio = true;
    w.adaln_unpruned = false;

    if (!vmm_blocks) {
      Block shared = alloc_block_heap(model.heap, fmt, 1001u, stream);
      shared.base_adaln = shared.adaln;
      shared.base_adaln_bias = shared.adaln_bias;
      for (int i = 0; i < block_count; ++i) w.blocks[std::size_t(i)] = shared;
      model.heap.align_granularity();
      w.non_block_bytes = model.heap.used();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return;
    }

    model.heap.align_granularity();
    w.non_block_bytes = model.heap.used();
    const std::size_t blk0_start = model.heap.used();
    Block tpl = alloc_block_heap(model.heap, fmt, 1001u, stream);
    tpl.base_adaln = tpl.adaln;
    tpl.base_adaln_bias = tpl.adaln_bias;
    const std::size_t blk_bytes = model.heap.used() - blk0_start;
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::byte> blk_host(blk_bytes);
    CUDA_CHECK(cudaMemcpy(blk_host.data(),
                          reinterpret_cast<const void*>(model.heap.base_address() + blk0_start),
                          blk_bytes, cudaMemcpyDeviceToHost));
    const std::filesystem::path blk_path = tmp_dir.path() / "dit_block.bin";
    {
      std::FILE* fp = os::open_file_write(blk_path);
      require(fp != nullptr, "open_file_write failed for synthetic dit block");
      require(std::fwrite(blk_host.data(), 1, blk_host.size(), fp) == blk_host.size(), "fwrite failed");
      require(std::fclose(fp) == 0, "fclose failed");
    }
    blk_file = std::make_shared<os::MappedFile>(blk_path);
    model.heap.borrow_range(blk0_start, blk_bytes, blk_file, 0);

    auto record_span = [&](int i, std::size_t off, const Block& blk) {
      w.block_offset[std::size_t(i)] = off;
      w.block_bytes[std::size_t(i)] = blk_bytes;
      BlockSpan& sp = w.block_span[std::size_t(i)];
      const std::uintptr_t base = model.heap.base_address() + off;
      const linear::Weight* lws[4] = {&blk.qkv, &blk.out, &blk.fc1, &blk.fc2};
      sp.header_bytes = reinterpret_cast<std::uintptr_t>(blk.qkv.codes) - base;
      for (int j = 0; j < 4; ++j) {
        sp.linear_offset[std::size_t(j)] = reinterpret_cast<std::uintptr_t>(lws[j]->codes) - base;
        sp.linear_bytes[std::size_t(j)] = linear::weight_bytes(fmt, lws[j]->rows, lws[j]->cols);
      }
    };

    w.blocks[0] = tpl;
    record_span(0, blk0_start, tpl);
    model.heap.align_granularity();
    const std::size_t granule_span = model.heap.used() - blk0_start;
    const std::size_t total_reserve = w.non_block_bytes + std::size_t(block_count) * granule_span;
    model.heap.reserve(total_reserve);

    for (int i = 1; i < block_count; ++i) {
      model.heap.align_granularity();
      const std::size_t off = model.heap.used();
      (void)model.heap.alloc_unmapped(blk_bytes, 256, blk_file, 0, true);
      Block bi = rebase_block(tpl, model.heap.base_address() + blk0_start, model.heap.base_address() + off);
      bi.base_adaln = bi.adaln;
      bi.base_adaln_bias = bi.adaln_bias;
      w.blocks[std::size_t(i)] = bi;
      record_span(i, off, bi);
    }
    model.heap.align_granularity();
    model.resident_blocks = 1;
  }
};

Request make_request(const std::vector<float>& sigmas, engine::ControlSchedule sched) {
  constexpr int text_rows = 8;
  constexpr int vt = 2, vh = 4, vw = 4;
  constexpr int v_rows = vt * (vh / 2) * (vw / 2);
  constexpr int audio_t = 2;
  constexpr int a_rows = audio_streams * audio_t;

  const std::vector<layout::Segment> segs = {
      {0, text_rows, layout::Kind::text, 0, 0, 0, false},
      {text_rows, text_rows + a_rows, layout::Kind::audio, 0, 0, 0, false},
      {text_rows + a_rows, text_rows + a_rows + v_rows, layout::Kind::video, vt, vh / 2, vw / 2, false},
  };
  const int total_rows = text_rows + a_rows + v_rows;
  std::vector<double> pos(std::size_t(total_rows) * 3, 0.0);
  for (int i = 0; i < v_rows; ++i) {
    const int r = text_rows + a_rows + i;
    pos[std::size_t(r) * 3 + 0] = double(i / 4);
    pos[std::size_t(r) * 3 + 1] = double((i / 2) % 2);
    pos[std::size_t(r) * 3 + 2] = double(i % 2);
  }
  const std::vector<std::uint8_t> tags(text_rows, 0);

  Request req;
  req.layout = layout::regroup(segs, pos, tags);
  req.video_t = vt;
  req.video_h = vh;
  req.video_w = vw;
  req.audio_t = audio_t;
  req.sigmas = sigmas;
  req.sampler = Sampler::euler;
  req.shift_video = shift_video;
  req.shift_audio = shift_audio;
  req.control = sched;

  std::uint32_t s = 424242u;
  req.text.resize(std::size_t(text_rows) * text_dim);
  for (__nv_bfloat16& v : req.text) v = __float2bfloat16_rn(det_val(s, 0.4f));
  const std::size_t vf = std::size_t(latent_channels) * vt * vh * vw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * audio_t;
  req.video.resize(vf);
  req.audio.resize(af);
  req.control_latent.resize(vf);
  for (float& v : req.video) v = det_val(s, 0.5f);
  for (float& v : req.audio) v = det_val(s, 0.5f);
  for (float& v : req.control_latent) v = det_val(s, 0.5f);
  req.noise_video = req.clean_video = req.video;
  req.noise_audio = req.clean_audio = req.audio;
  return req;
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

void force_control_residency(Model& model, const Request& req, const plan::Settings& attn, int target_resident,
                             cudaStream_t stream) {
  ControlNet& net = *model.controlnet;
  const std::vector<std::size_t> spans = controlnet::block_vmm_spans(net);
  std::size_t max_payload = 0;
  for (std::size_t b : net.block_bytes) max_payload = std::max(max_payload, b);
  const std::size_t slot_bytes = round_up(max_payload, std::size_t(256));
  const int streamed = net.header.blocks - target_resident;
  const int ring_slots = streamed > 0 ? std::min(2, streamed) : 0;
  const std::size_t ring_bytes = std::size_t(ring_slots) * slot_bytes;
  std::size_t keep_bytes = net.non_block_bytes;
  for (int i = 0; i < target_resident; ++i) keep_bytes += spans[std::size_t(i)];

  model::prepare(model, req, attn, 0, stream);
  const ControlRingPlan plan{target_resident, ring_slots, keep_bytes, slot_bytes, ring_bytes};
  if (ring_bytes > 0) {
    const std::size_t floor_pad = vram::steady_floor_bytes(model.profile.facts.is_wddm, model.profile.facts.vram);
    const std::size_t base_vram = model.heap.used() + model.branch_heap.used() + model.arena.capacity();
    std::size_t cn_vmm_minus_one = net.non_block_bytes;
    for (int i = 0; i + 1 < net.header.blocks; ++i) cn_vmm_minus_one += spans[std::size_t(i)];
    model.vram_budget = base_vram + cn_vmm_minus_one + floor_pad;
    model::prepare(model, req, attn, 0, stream);
    require(model.buffers.control_stream_ring != nullptr && net.ring_slots == 2,
            "tight budget prepare must carve a 2-slot control_stream_ring");
    if (model.graph_cache) model.graph_cache->clear();
    (void)controlnet::apply_plan(net, plan, stream);
  } else {
    if (model.graph_cache) model.graph_cache->clear();
    (void)controlnet::apply_plan(net, plan, stream);
  }
  require(net.resident_blocks == target_resident, "forced ControlNet resident_blocks mismatch");
  require(net.ring_slots == ring_slots, "forced ControlNet ring_slots mismatch");
}

void verify_disjoint(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes, const char* msg) {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return;
  const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(a), a1 = a0 + a_bytes;
  const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(b), b1 = b0 + b_bytes;
  require(a1 <= b0 || b1 <= a0, msg);
}

struct CancelSentinel : std::runtime_error {
  CancelSentinel() : std::runtime_error("cancel_unwind_sentinel") {}
};

void on_block_cancel(void*, int, int, int block, int, cudaStream_t) {
  if (block >= 15) throw CancelSentinel();
}

}  // namespace

int main() {
  return test_gpu::run("controlnet_ring_parity", [] {
    const gpu::Facts facts = gpu::read(0);
    gpu::Stream stream = gpu::Stream::create(false);

    auto dit = std::make_unique<SyntheticDit>();
    dit->build(facts, linear::Format::int8, false, stream);
    dit->model.plan = plan::open(plan::Settings{});
    dit->model.controlnet = make_synthetic_controlnet(linear::Format::int8, stream);
    if (dit->model.controlnet->heap.is_fallback())
      throw check::Skip{"ControlNet Ring parity requires CUDA VMM support"};

    const Request full_req = make_request({1.0f, 0.5f, 0.0f}, {.strength = 1.25f, .start = 0.0f, .end = 1.0f});
    const plan::Settings eager_attn{.cuda_graph = plan::CudaGraph::off};
    const plan::Settings graph_attn{.cuda_graph = plan::CudaGraph::on};

    dit->model.vram_budget = 0;
    model::prepare(dit->model, full_req, eager_attn, 0, stream);
    require(dit->model.controlnet->resident_blocks == k_cn_blocks && dit->model.buffers.control_stream_ring == nullptr,
            "full budget must keep all synthetic ControlNet blocks resident");
    const Result baseline_full = model::render(dit->model, full_req, eager_attn, stream);

    for (const int res : {0, 1, k_cn_blocks / 2, k_cn_blocks}) {
      for (const bool use_graph : {false, true}) {
        const plan::Settings& attn = use_graph ? graph_attn : eager_attn;
        dit->model.vram_budget = 0;
        force_control_residency(dit->model, full_req, attn, res, stream);
        if (res < k_cn_blocks) {
          const std::size_t cn_ring_bytes =
              std::size_t(dit->model.controlnet->ring_slots) * dit->model.controlnet->stream_pieces.slot_bytes;
          verify_disjoint(dit->model.buffers.control_stream_ring, cn_ring_bytes, dit->model.buffers.video_rows,
                          full_req.video.size() * sizeof(float),
                          "control_stream_ring must not alias video_rows");
        }
        const Result got = model::render(dit->model, full_req, attn, stream);
        const double diff = max_abs_diff(baseline_full.video, got.video);
        std::printf("  full_window res=%d/%d graph=%s max_abs_diff=%g\n", res, k_cn_blocks,
                    use_graph ? "on" : "off", diff);
        require(diff == 0.0, "ControlNet Ring residency/graph mode must match baseline bit-exact");
      }
    }

    const Request partial_req =
        make_request({1.0f, 0.7f, 0.4f, 0.1f, 0.0f}, {.strength = 1.25f, .start = 0.25f, .end = 0.75f});
    dit->model.vram_budget = 0;
    model::prepare(dit->model, partial_req, eager_attn, 0, stream);
    const Result baseline_partial = model::render(dit->model, partial_req, eager_attn, stream);
    for (const int res : {0, k_cn_blocks / 2, k_cn_blocks}) {
      for (const bool use_graph : {false, true}) {
        const plan::Settings& attn = use_graph ? graph_attn : eager_attn;
        dit->model.vram_budget = 0;
        force_control_residency(dit->model, partial_req, attn, res, stream);
        const Result got = model::render(dit->model, partial_req, attn, stream);
        const double diff = max_abs_diff(baseline_partial.video, got.video);
        std::printf("  partial_window res=%d/%d graph=%s max_abs_diff=%g\n", res, k_cn_blocks,
                    use_graph ? "on" : "off", diff);
        require(diff == 0.0, "partial control.start/end with Eager/CUDA Graph must match baseline bit-exact");
      }
    }

    plan::close(dit->model.plan);
    dit.reset();

    auto streamed_dit = std::make_unique<SyntheticDit>();
    streamed_dit->build(facts, linear::Format::int8, true, stream);
    streamed_dit->model.plan = plan::open(plan::Settings{});
    streamed_dit->model.controlnet = make_synthetic_controlnet(linear::Format::int8, stream);

    const std::size_t floor_bytes = vram::steady_floor_bytes(facts.is_wddm, facts.vram);
    const std::size_t tight_budget =
        streamed_dit->model.weights.non_block_bytes + streamed_dit->model.controlnet->non_block_bytes +
        (std::size_t(1400) << 20) + floor_bytes;
    plan::Settings conc_attn{};
    conc_attn.cuda_graph = plan::CudaGraph::off;
    conc_attn.qkv_chunk = 0;
    streamed_dit->model.vram_budget = tight_budget;
    model::prepare(streamed_dit->model, full_req, conc_attn, 0, stream);
    require(streamed_dit->model.resident_blocks < block_count && streamed_dit->model.buffers.stream_ring != nullptr,
            "tight budget must stream DiT blocks concurrently");
    require(streamed_dit->model.controlnet->resident_blocks < k_cn_blocks &&
                streamed_dit->model.buffers.control_stream_ring != nullptr,
            "tight budget must stream ControlNet blocks concurrently");
    const std::size_t dit_ring_bytes = 2 * streamed_dit->model.stream_pieces.slot_bytes;
    const std::size_t cn_ring_bytes =
        std::size_t(streamed_dit->model.controlnet->ring_slots) *
        streamed_dit->model.controlnet->stream_pieces.slot_bytes;
    verify_disjoint(streamed_dit->model.buffers.stream_ring, dit_ring_bytes,
                    streamed_dit->model.buffers.control_stream_ring, cn_ring_bytes,
                    "control_stream_ring must be strictly disjoint from DiT stream_ring");
    verify_disjoint(streamed_dit->model.buffers.control_stream_ring, cn_ring_bytes,
                    streamed_dit->model.buffers.video_rows, full_req.video.size() * sizeof(float),
                    "control_stream_ring must be strictly disjoint from video_rows");

    const Result conc_res = model::render(streamed_dit->model, full_req, conc_attn, stream);
    const double conc_diff = max_abs_diff(baseline_full.video, conc_res.video);
    std::printf("  concurrent dit_res=%d/%d cn_res=%d/%d max_abs_diff=%g\n", streamed_dit->model.resident_blocks,
                block_count, streamed_dit->model.controlnet->resident_blocks, k_cn_blocks, conc_diff);
    require(conc_diff == 0.0, "concurrent DiT + ControlNet streaming must match baseline bit-exact");

    streamed_dit->model.heap.park(stream, HostPin::unpinned);
    streamed_dit->model.controlnet->heap.park(stream, HostPin::unpinned);
    require(streamed_dit->model.heap.is_parked() && streamed_dit->model.controlnet->heap.is_parked(),
            "serve park must unmap both DiT and ControlNet heaps");
    plan::Settings conc_graph_attn{};
    conc_graph_attn.cuda_graph = plan::CudaGraph::on;
    conc_graph_attn.qkv_chunk = 0;
    streamed_dit->model.vram_budget = tight_budget - (std::size_t(128) << 20);
    model::prepare(streamed_dit->model, full_req, conc_graph_attn, 0, stream);
    require(!streamed_dit->model.controlnet->heap.is_parked(),
            "serve Request #2 prepare must rebudget ControlNet via set_resident");
    require(streamed_dit->model.controlnet->heap.mapped() < streamed_dit->model.controlnet->heap.used(),
            "tight serve Request #2 must keep ControlNet streamed instead of blind full restore");
    const Result req2_res = model::render(streamed_dit->model, full_req, conc_graph_attn, stream);
    require(max_abs_diff(baseline_full.video, req2_res.video) == 0.0,
            "serve Request #2 after park/rebudget must match baseline bit-exact");

    Progress cancel_prog{};
    cancel_prog.on_block = &on_block_cancel;
    streamed_dit->model.progress = &cancel_prog;
    bool caught_cancel = false;
    try {
      (void)model::render(streamed_dit->model, full_req, conc_attn, stream);
    } catch (const CancelSentinel&) {
      caught_cancel = true;
    }
    streamed_dit->model.progress = nullptr;
    require(caught_cancel, "cancel callback must trigger unwind mid-step");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());

    const Result post_cancel = model::render(streamed_dit->model, full_req, conc_attn, stream);
    require(max_abs_diff(baseline_full.video, post_cancel.video) == 0.0,
            "render after cancel unwind must recover cleanly and match baseline bit-exact");

    plan::close(streamed_dit->model.plan);
    streamed_dit.reset();
    std::printf("controlnet_ring_parity: PASS\n");
  });
}
