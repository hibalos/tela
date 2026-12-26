#pragma once

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace tela::model {

inline constexpr std::size_t k_max_graph_entries = 4;
inline constexpr std::size_t k_max_warm_shapes = 16;

enum class GraphReplay : std::uint8_t { hit, captured, fallback };

struct GraphCaptureResult {
  GraphReplay status = GraphReplay::fallback;
  const char* error = nullptr;
};

namespace detail {

bool is_capture_exception(const std::exception& e) noexcept;
cudaError_t instantiate_graph(cudaGraphExec_t* out_exec, cudaGraph_t graph, cudaStream_t stream) noexcept;
void trim_graph_mem_pool(cudaStream_t stream = nullptr) noexcept;

struct CaptureGuard {
  cudaStream_t stream = nullptr;
  bool active = false;

  explicit CaptureGuard(cudaStream_t s) noexcept : stream(s), active(true) {}
  ~CaptureGuard() noexcept {
    if (!active) return;
    cudaGraph_t discarded = nullptr;
    (void)cudaStreamEndCapture(stream, &discarded);
    if (discarded) cudaGraphDestroy(discarded);
    (void)cudaGetLastError();
  }
  CaptureGuard(const CaptureGuard&) = delete;
  CaptureGuard& operator=(const CaptureGuard&) = delete;
  void disarm() noexcept { active = false; }
};

struct GraphHandle {
  cudaGraph_t graph = nullptr;
  GraphHandle() = default;
  ~GraphHandle() noexcept {
    if (graph) cudaGraphDestroy(graph);
  }
  GraphHandle(const GraphHandle&) = delete;
  GraphHandle& operator=(const GraphHandle&) = delete;
};

struct GraphExecHandle {
  cudaGraphExec_t exec = nullptr;
  GraphExecHandle() = default;
  ~GraphExecHandle() noexcept {
    if (exec) cudaGraphExecDestroy(exec);
  }
  GraphExecHandle(const GraphExecHandle&) = delete;
  GraphExecHandle& operator=(const GraphExecHandle&) = delete;
  cudaGraphExec_t release() noexcept { return std::exchange(exec, nullptr); }
};

}

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
  Key key{};
  cudaGraphExec_t exec = nullptr;
  Payload payload{};
  int node_count = 0;
  std::size_t pdl_launches = 0;
  std::uint64_t last_use = 0;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries,
          class WarmKey = std::monostate, std::size_t MaxWarmShapes = k_max_warm_shapes>
struct GraphCache {
  std::vector<GraphCacheEntry<Key, Payload>> entries;
  std::vector<WarmKey> warmed_shapes;
  std::uint64_t clock = 0;

  GraphCache() = default;
  ~GraphCache() noexcept {
    if (!entries.empty()) clear(nullptr, false);
  }
  GraphCache(const GraphCache&) = delete;
  GraphCache& operator=(const GraphCache&) = delete;

  bool contains(const Key& key) const {
    return std::any_of(entries.begin(), entries.end(), [&](const auto& e) { return e.key == key; });
  }

  GraphCacheEntry<Key, Payload>* find(const Key& key) {
    for (auto& entry : entries) {
      if (entry.key == key) {
        entry.last_use = ++clock;
        return &entry;
      }
    }
    return nullptr;
  }

  GraphCacheEntry<Key, Payload>& insert(const Key& key, cudaGraphExec_t exec, Payload payload = {},
                                        int node_count = 0, std::size_t pdl_launches = 0) {
    if (entries.size() >= MaxEntries) {
      auto victim = std::min_element(entries.begin(), entries.end(),
                                     [](const auto& a, const auto& b) { return a.last_use < b.last_use; });
      if (victim->exec) cudaGraphExecDestroy(victim->exec);
      entries.erase(victim);
    }
    entries.push_back(GraphCacheEntry<Key, Payload>{key, exec, std::move(payload), node_count, pdl_launches, ++clock});
    return entries.back();
  }

  bool is_warmed(const WarmKey& shape) const {
    return std::find(warmed_shapes.begin(), warmed_shapes.end(), shape) != warmed_shapes.end();
  }

  void mark_warmed(const WarmKey& shape) {
    if (is_warmed(shape)) return;
    if (warmed_shapes.size() >= MaxWarmShapes) warmed_shapes.erase(warmed_shapes.begin());
    warmed_shapes.push_back(shape);
  }

  template <class Pred>
  void evict_if(Pred&& pred) noexcept {
    for (auto it = entries.begin(); it != entries.end();) {
      if (pred(*it)) {
        if (it->exec) cudaGraphExecDestroy(it->exec);
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
  }

  void clear(cudaStream_t stream = nullptr, bool trim = true) noexcept {
    for (auto& entry : entries) {
      if (entry.exec) {
        cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
    }
    entries.clear();
    warmed_shapes.clear();
    clock = 0;
    if (trim) detail::trim_graph_mem_pool(stream);
  }
};

template <class Key, class Payload, std::size_t MaxEntries, class WarmKey, std::size_t MaxWarmShapes,
          class RunFn, class MakePayloadFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries, WarmKey, MaxWarmShapes>& cache,
                                     const Key& key, cudaStream_t stream, RunFn&& run_capture,
                                     MakePayloadFn&& make_payload,
                                     GraphCacheEntry<Key, Payload>** out_entry = nullptr,
                                     bool record_cuda_graph = true) {
  if (auto* hit = cache.find(key)) {
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
    if (hit->pdl_launches > 0) perf::state().pdl.record_launch(hit->pdl_launches);
    if (record_cuda_graph) perf::state().record_graph_replay(hit->node_count);
    if (out_entry) *out_entry = hit;
    return {GraphReplay::hit, nullptr};
  }
  const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (begin_err != cudaSuccess) {
    (void)cudaGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, cudaGetErrorName(begin_err)};
  }

  const std::size_t pdl_before = perf::state().pdl.launches.load(std::memory_order_acquire);
  ScopeGuard pdl_rollback([pdl_before] { perf::state().pdl.launches.store(pdl_before, std::memory_order_release); });

  detail::GraphHandle captured;
  cudaError_t end_err = cudaSuccess;
  {
    detail::CaptureGuard cap_guard(stream);
    try {
      run_capture();
    } catch (const std::exception& e) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
      if (cap_status != cudaStreamCaptureStatusInvalidated && !detail::is_capture_exception(e)) throw;
      cap_guard.disarm();
      cudaGraph_t discarded = nullptr;
      end_err = cudaStreamEndCapture(stream, &discarded);
      if (discarded) cudaGraphDestroy(discarded);
      (void)cudaGetLastError();
      if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
      return {GraphReplay::fallback, end_err != cudaSuccess ? cudaGetErrorName(end_err) : "capture_error"};
    }
    cap_guard.disarm();
    end_err = cudaStreamEndCapture(stream, &captured.graph);
  }
  if (end_err != cudaSuccess || captured.graph == nullptr) {
    (void)cudaGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, cudaGetErrorName(end_err)};
  }

  std::size_t raw_nodes = 0;
  if (cudaGraphGetNodes(captured.graph, nullptr, &raw_nodes) != cudaSuccess) {
    (void)cudaGetLastError();
    raw_nodes = 0;
  }

  detail::GraphExecHandle exec_guard;
  const cudaError_t inst_err = detail::instantiate_graph(&exec_guard.exec, captured.graph, stream);
  if (inst_err != cudaSuccess || exec_guard.exec == nullptr) {
    (void)cudaGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, cudaGetErrorName(inst_err)};
  }

  const std::size_t pdl_after = perf::state().pdl.launches.load(std::memory_order_acquire);
  const std::size_t pdl_delta = pdl_after >= pdl_before ? (pdl_after - pdl_before) : 0;
  auto& inserted = cache.insert(key, exec_guard.exec, make_payload(), static_cast<int>(raw_nodes), pdl_delta);
  const cudaGraphExec_t exec = exec_guard.release();
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  pdl_rollback.dismiss();
  if (record_cuda_graph) perf::state().record_graph_capture(inserted.node_count);
  if (out_entry) *out_entry = &inserted;
  return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class WarmKey, std::size_t MaxWarmShapes, class RunFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries, WarmKey, MaxWarmShapes>& cache,
                                     const Key& key, cudaStream_t stream, RunFn&& run_capture,
                                     bool record_cuda_graph = true) {
  return capture_or_replay(cache, key, stream, std::forward<RunFn>(run_capture), [] { return Payload{}; },
                           static_cast<GraphCacheEntry<Key, Payload>**>(nullptr), record_cuda_graph);
}

class PinnedStepStage {
 public:
  static constexpr int k_slots = 16;
  static constexpr std::size_t k_slot_bytes = 2048;

  PinnedStepStage() = default;
  ~PinnedStepStage() noexcept { reset(); }
  PinnedStepStage(const PinnedStepStage&) = delete;
  PinnedStepStage& operator=(const PinnedStepStage&) = delete;
  PinnedStepStage(PinnedStepStage&&) = delete;
  PinnedStepStage& operator=(PinnedStepStage&&) = delete;

  void reset() noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    for (gpu::Event& ev : events_)
      if (ev) gpu::drain_teardown(ev);
    for (gpu::Event& ev : events_) ev.reset();
    pin_.reset();
    cursor_ = 0;
    tried_ = false;
    device_ = -1;
  }

  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream,
              const char* fallback_reason) {
    if (bytes == 0) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
      throw std::logic_error("PinnedStepStage::upload: cannot stage host H2D while stream is capturing a CUDA graph");
    }
    if (device_ < 0) CUDA_CHECK(cudaGetDevice(&device_));
    if (!tried_) {
      tried_ = true;
      try {
        pin_ = try_pin(std::size_t(k_slots) * k_slot_bytes, os::host_pin_headroom_bytes());
        if (pin_ && !pin_->is_pinned()) pin_.reset();
      } catch (const std::exception&) {
        pin_.reset();
      }
    }
    if (pin_ && pin_->is_pinned() && bytes <= k_slot_bytes) {
      const int slot = cursor_;
      cursor_ = (cursor_ + 1) % k_slots;
      gpu::Event& ev = events_[static_cast<std::size_t>(slot)];
      if (!ev) ev = gpu::Event::create();
      else if (!ev.query()) gpu::sync_stage(ev);
      std::byte* stage = pin_->data() + std::size_t(slot) * k_slot_bytes;
      std::memcpy(stage, src_host, bytes);
      CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage, bytes, cudaMemcpyHostToDevice, stream));
      ev.record(stream);
      return;
    }
    perf::state().note("pageable_h2d", fallback_reason);
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream));
  }

 private:
  int device_ = -1;
  std::unique_ptr<Pinned> pin_;
  std::array<gpu::Event, k_slots> events_{};
  int cursor_ = 0;
  bool tried_ = false;
};

}
