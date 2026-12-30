#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define TELA_HAS_NVTX 1
#define NVTX_AS_SYSTEM_HEADER
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace tela::perf {

struct OffReason {
  const char* label = nullptr;
  bool warn = false;
};

inline constexpr OffReason k_off_none{}, k_off_user{"user", false}, k_off_not_applicable{"not_applicable", false},
    k_off_single_step{"single_step", false}, k_off_short_run{"short_run", false}, k_off_gpu_limit{"gpu_limit", false},
    k_off_sm_lt_90{"sm<90", false};
inline constexpr OffReason k_off_capture_failed{"capture_failed", true}, k_off_low_vram{"low_vram", true},
    k_off_streamed_blocks{"streamed_blocks", true}, k_off_dynamic_layout{"dynamic_layout", true},
    k_off_default_stream{"default_stream", true}, k_off_no_staging{"no_staging", true}, k_off_fallback{"fallback", true};

struct OffLatch {
  const char* reason = nullptr;
  bool warn = false;
  void latch(OffReason r) noexcept {
    const char* lbl = r.label ? r.label : "unknown";
    if (!reason || (r.warn && !warn)) { reason = lbl; warn = warn || r.warn; }
  }
};

struct Fusion {
  bool seen = false;
  OffLatch off{};
  void hit(bool active, OffReason r = k_off_none) noexcept { seen = true; if (!active) off.latch(r); }
  void merge(const Fusion& src) noexcept {
    if (!src.seen) return;
    seen = true;
    if (src.off.reason) off.latch({src.off.reason, src.off.warn});
  }
};

struct CudaGraphStats {
  bool seen = false;
  int captures = 0, replays = 0, nodes = 0;
  OffLatch off{};
};

struct PdlCounters {
  std::atomic<std::size_t> launches{0};
  std::atomic<bool> force_off{false};
  void reset() noexcept { launches.store(0, std::memory_order_release); }
  void record_launch(std::size_t n = 1) noexcept { if (n > 0) launches.fetch_add(n, std::memory_order_release); }
};

struct EmitArgs {
  int streamed_blocks = 0, total_blocks = 0, cc = 0;
  double enc_ms = 0.0, dit_ms = 0.0, vae_ms = 0.0, total_ms = 0.0, load_ms = 0.0;
  std::size_t peak_vram_bytes = 0;
};

using FusionList = std::vector<std::pair<std::string, Fusion>>;

struct Snapshot {
  FusionList fusions;
  CudaGraphStats graph{};
  OffLatch pdl_off{};
  bool pdl_seen = false;
  std::size_t pdl_launches = 0;
  int text_evictions = 0, heap_parks = 0;
  const char* heap_park_reason = nullptr;
  std::vector<std::pair<std::string, std::string>> fields;
  std::vector<std::pair<std::string, std::pair<std::size_t, std::string>>> notes;

  Fusion fusion(std::string_view name) const;
  std::size_t note_count(std::string_view tag) const;
  std::string note_reason(std::string_view tag) const;
};

struct LastPerf {
  Snapshot snapshot;
  std::string cuda_graph;
  std::string pdl;
  std::string summary;
  std::string warnings;
};

bool strict_fastpath() noexcept;
void set_strict_fastpath(bool on) noexcept;

struct StrictFastpathScope {
  bool active = false;
  std::optional<bool> prev;
  explicit StrictFastpathScope(bool on, bool apply = true) noexcept;
  ~StrictFastpathScope() noexcept;
  StrictFastpathScope(const StrictFastpathScope&) = delete;
  StrictFastpathScope& operator=(const StrictFastpathScope&) = delete;
};

struct State {
  PdlCounters pdl{};

  void reset() noexcept;
  Snapshot snapshot() const;
  std::optional<LastPerf> last_emitted() const;
  void clear_last_emitted() noexcept;
  void record_fusion(const char* name, bool active, OffReason off = k_off_none);
  void set_fusions(const FusionList& snap);
  void merge_fusions(const FusionList& snap);
  void record_graph_capture(int nodes = 0);
  void record_graph_replay(int nodes = 0);
  void record_graph_off(OffReason reason);
  void finalize_pdl(int cc);
  void record_text_eviction();
  void record_heap_park(const char* reason);
  void set_field(std::string_view key, std::string value);
  void note(const char* tag, const char* reason);
  void note_once(std::atomic<std::uint64_t>& seen_epoch, const char* tag, const char* reason);
  std::string cuda_graph_summary() const;
  std::string pdl_summary() const;
  std::string format_summary(const EmitArgs& a) const;
  std::string format_warnings() const;
  void emit(const EmitArgs& a);

 private:
  void record_graph_exec(int nodes, bool captured);

  mutable std::mutex mu_;
  Snapshot data_{};
  std::optional<LastPerf> last_emitted_;
  std::atomic<std::uint64_t> epoch_{1};
};

State& state();

struct RunScope {
  RunScope() noexcept { state().reset(); }
  ~RunScope() noexcept { state().reset(); }
  RunScope(const RunScope&) = delete;
  RunScope& operator=(const RunScope&) = delete;
};

struct Range {
#ifdef TELA_HAS_NVTX
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
#else
  explicit Range(const char*) {}
#endif
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}
