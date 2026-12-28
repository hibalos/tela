#pragma once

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

namespace test_h3 {

using namespace tela;
using namespace tela::model;
using check::require;

constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = modalities * 6 * hidden;

inline float det_val(std::uint32_t& s, float scale) noexcept {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
void upload_vec(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

inline linear::Weight alloc_linear_heap(Heap& heap, linear::Format fmt, int rows, int cols, std::uint32_t seed,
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

inline Block alloc_block_heap(Heap& heap, linear::Format fmt, std::uint32_t seed, cudaStream_t stream) {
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

struct SyntheticDit {
  Model model;
  check::TempDir tmp_dir{"tela_synthetic_dit_"};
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

inline Request make_request(const std::vector<float>& sigmas, engine::ControlSchedule sched) {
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

}  // namespace test_h3
