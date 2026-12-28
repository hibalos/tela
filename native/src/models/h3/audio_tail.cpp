#include "models/h3/looped.h"

#include "core/check.h"
#include "kernels/flash/flash.h"
#include "models/h3/options.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace tela::model::looped {

std::vector<float> tail_sigmas(bool fresh, int steps) {
  if (steps < 1 || steps > 1024) throw std::invalid_argument("invalid audio tail step count");
  std::vector<float> sigmas(steps + 1);
  for (int i = 0; i <= steps; ++i) {
    const float u = float((fresh ? 1.0 : 3.0 / 7.0) * (steps - i) / steps);
    sigmas[i] = shift_sigma(u, 1.f, shift_audio);
  }
  return sigmas;
}

bool PlanFit::accepts_cache(bool automatic) const noexcept {
  constexpr std::size_t k_min_resident_bytes = 3ull << 30;
  return fits && (!automatic || all_resident || resident_bytes >= k_min_resident_bytes);
}

void PlanFit::require_fit(std::string_view stage) const {
  if (!fits)
    throw std::runtime_error(std::format("{} needs at least {} bytes of VRAM with 0 resident blocks, budget {} bytes",
                                         stage, peak_bytes, budget_bytes));
}

int proxy_edge(std::size_t budget_bytes) noexcept {
  constexpr std::size_t k_large_budget = 18ull << 30, k_medium_budget = 10ull << 30;
  constexpr int k_large_edge = 384, k_medium_edge = 256, k_small_edge = 192;
  return budget_bytes >= k_large_budget ? k_large_edge : budget_bytes >= k_medium_budget ? k_medium_edge : k_small_edge;
}

std::vector<int> proxy_edges(std::size_t budget_bytes, int requested) {
  if (requested > 0) return {requested};
  constexpr int k_large_edge = 384, k_medium_edge = 256, k_small_edge = 192;
  const int top = proxy_edge(budget_bytes);
  std::vector<int> edges;
  for (int edge : {k_large_edge, k_medium_edge, k_small_edge})
    if (edge <= top) edges.push_back(edge);
  return edges;
}

std::pair<int, int> proxy_size(int h, int w, int edge) {
  if (std::min({h, w, edge}) < 1) throw std::invalid_argument("invalid audio proxy dimensions");
  const double scale = std::min(1.0, double(edge) / std::min(h, w));
  constexpr int pixels = latent_pixels * patch;
  auto dim = [scale](int d) { return std::max(1, int(std::nearbyint(d * scale / pixels))) * pixels; };
  return {dim(h), dim(w)};
}

bool fits_host(std::size_t bytes, const os::HostCapacity& cap, std::size_t pinned) {
  const auto free = cap.memory.effective_available_bytes();
  const auto avail = std::min(free, cap.cgroup_available_bytes.value_or(free));
  return bytes <= avail && cap.pin_headroom_bytes <= avail - bytes &&
         bytes <= cap.pin_limit_bytes && pinned <= cap.pin_limit_bytes - bytes;
}

void Cache::layout_for(const layout::Layout& layout) {
  *this = {};
  indices.assign(layout.rows, -1);
  shape.group_heads = heads;
  for (const auto& s : layout.segments) {
    const int begin = layout.engine_row[s.begin], count = s.end - s.begin;
    if (s.kind == layout::Kind::audio || s.kind == layout::Kind::cond_audio || s.kind == layout::Kind::ref_audio) {
      audio.segments.push_back({audio.rows, audio.rows + count, s.kind});
      audio.rows += count;
      const auto first = layout.positions.begin() + std::ptrdiff_t(begin) * 3;
      audio.positions.insert(audio.positions.end(), first, first + std::ptrdiff_t(count) * 3);
    } else if (s.kind == layout::Kind::video) {
      shape.video = count;
    } else {
      std::iota(indices.begin() + begin, indices.begin() + begin + count, shape.keep);
      shape.keep += count;
    }
  }
  if (layout.rows != shape.keep + shape.video + audio.rows || !shape.video || !audio.rows)
    throw std::invalid_argument("audio tail requires video and audio tokens");
  for (const auto& s : layout.segments) {
    if (s.kind != layout::Kind::video) continue;
    auto first = indices.begin() + layout.engine_row[s.begin];
    std::iota(first, first + shape.video, shape.keep);
  }
  audio.plan.rows = audio.reusable_begin = audio.plan.reusable_begin = audio.rows;
  audio.engine_row.resize(audio.rows);
  std::iota(audio.engine_row.begin(), audio.engine_row.end(), 0);
  audio.plan.engine_row = audio.engine_row;
}

void Cache::allocate(Bump& mem, int groups) {
  auto part = shape;
  part.group_heads = heads / groups;
  const std::size_t n = std::size_t(audio.rows) * part.group_heads * head_dim;
  const auto bind = [&]<class T>(T*& dst, std::size_t count) {
    if (auto* p = mem.alloc<T>(count)) dst = p;
  };
  if (mem.base) shape = part;
  bind(data, part.bytes() * (offload ? 1 : std::size_t(block_count) * groups));
  bind(prefix, part.elements());
  bind(qkv, 3 * n);
  bind(out, n);
  bind(rope, std::size_t(audio.rows) * 3 * rope_freqs * 4);
  bind(index, indices.size());
}

void Pass::consume(const attn::chunked::QkvChunkView& src, int row, int count, int group_heads,
                   const Block& block, const Bf* rope, cudaStream_t stream) const {
  const auto width = std::size_t(group_heads) * head_dim;
  const auto copy = [&](Bf* dst, std::size_t stride, const Bf* from) {
    CUDA_CHECK(cudaMemcpy2DAsync(dst + std::size_t(row) * stride, stride * sizeof(Bf), from, src.row_stride * sizeof(Bf),
                                 width * sizeof(Bf), count, cudaMemcpyDeviceToDevice, stream));
  };
  if (gate != 0.f) copy(run->values, width, src.v);
  const auto& cache = run->cache;
  if (!cache.enabled()) return;
  if (replay) {
    copy(cache.qkv, 3 * width, src.q);
    copy(cache.qkv + width, 3 * width, src.k);
    copy(cache.qkv + 2 * width, 3 * width, src.v);
  } else {
    collect_kv(cache.prefix, src.k, src.v, block.k_norm, rope, cache.index, row, count, int(src.row_stride),
               cache.shape, stream);
  }
}

void Cache::finish(int block, int group, bool replay, const Block& weights, Bf* attn, cudaStream_t stream) const {
  const int g = shape.group_heads, width = g * head_dim;
  const auto bytes = shape.bytes(), offset = (std::size_t(block) * (heads / g) + group) * bytes;
  std::byte* slot = host ? data : data + offset;
  if (!replay) {
    store_kv(slot, prefix, shape, stream);
    if (host) CUDA_CHECK(cudaMemcpyAsync(host->data() + offset, slot, bytes, cudaMemcpyDeviceToHost, stream));
    return;
  }
  if (host) CUDA_CHECK(cudaMemcpyAsync(slot, host->data() + offset, bytes, cudaMemcpyHostToDevice, stream));
  restore_kv(prefix, slot, shape, stream);
  prepare_audio(qkv, audio.rows, g, weights.q_norm, weights.k_norm, rope, stream);
  flash::Args args{.q = qkv, .k = qkv + width, .v = qkv + 2 * width, .row_stride = 3 * width, .head_stride = head_dim,
                   .rows = audio.rows, .q_heads = g, .kv_heads = g, .head_dim = head_dim, .mask = flash::Mask::full,
                   .prefix = prefix, .prefix_rows = shape.keep + shape.video, .out = out};
  flash::attend(args, stream);
  CUDA_CHECK(cudaMemcpy2DAsync(attn, heads * head_dim * sizeof(Bf), out, width * sizeof(Bf), width * sizeof(Bf),
                               audio.rows, cudaMemcpyDeviceToDevice, stream));
}

void prepare_tail(Request& request, Run& run, const LoopedSettings& settings, const Result& result) {
  run.tail = true;
  run.ab2 = settings.ab2;
  request.loop = &run;
  const bool fresh = settings.tail_mode() == TailMode::v2a_fresh;
  request.sampler = Sampler::euler;
  request.sigmas = tail_sigmas(fresh, settings.tail_steps);
  request.audio = fresh ? request.noise_audio : result.audio_state;
  if (request.audio.empty() || request.audio.size() != result.audio.size())
    throw std::runtime_error("missing audio tail starting latent");
  request.video = result.video;
  request.audio_scale = 1.f;
  request.shift_video = request.shift_audio = shift_audio;
  request.visual_aug = request.audio_aug = 1.f;
  request.mask_video.clear();
  request.mask_audio.clear();
  request.noise_video.clear();
  request.clean_video.clear();
  request.clean_audio.clear();
  request.step_noise_video.clear();
  request.step_noise_audio.clear();
  request.diff_diffusion = false;
  request.cfg_scale = 0.f;
  request.guidance = {};
  request.layout_no_kf = {};
  request.control_latent.clear();
}

}
