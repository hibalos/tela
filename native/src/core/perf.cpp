#include "core/perf.h"

#include "core/duty_state.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <format>
#include <stdexcept>

namespace tela::perf {
namespace {

template <class Vec, class Key>
auto find_key(Vec& vec, Key key) {
  for (auto it = vec.begin(); it != vec.end(); ++it)
    if (it->first == key) return it;
  return vec.end();
}

std::string format_graph(const CudaGraphStats& g) {
  if (!g.seen) return "N/A";
  const int execs = g.captures + g.replays;
  if (execs > 0) {
    return g.off.reason ? std::format("ON(nodes={},replays={},partial={})", g.nodes, execs, g.off.reason)
                        : std::format("ON(nodes={},replays={})", g.nodes, execs);
  }
  return std::format("OFF({})", g.off.reason ? g.off.reason : "disabled");
}

std::string format_pdl(const Snapshot& s) {
  if (s.pdl_launches > 0) return std::format("ON(launches={})", s.pdl_launches);
  if (!s.pdl_seen) return "N/A";
  return std::format("OFF({})", s.pdl_off.reason ? s.pdl_off.reason : "not_enabled");
}

std::atomic<bool>& strict_fastpath_global() noexcept {
  static std::atomic<bool> flag{parse::default_strict_fastpath()};
  return flag;
}

std::optional<bool>& strict_fastpath_tls() noexcept {
  thread_local std::optional<bool> override_val;
  return override_val;
}

std::string format_summary_from(const Snapshot& s, const EmitArgs& a) {
  std::string out = "[tela:perf]";
  for (const auto& [name, f] : s.fusions) {
    if (!f.seen) continue;
    out += f.off.reason ? std::format(" {}=OFF({})", name, f.off.reason) : std::format(" {}=ON", name);
  }
  if (s.graph.seen) out += " cuda_graph=" + format_graph(s.graph);
  if (s.pdl_seen || s.pdl_launches > 0) out += " pdl=" + format_pdl(s);
  if (s.text_evictions > 0) out += std::format(" text_evictions={}", s.text_evictions);
  if (s.heap_parks > 0) out += std::format(" heap_parks={}", s.heap_parks);
  if (a.total_blocks > 0) out += std::format(" streamed_blocks={}/{}", a.streamed_blocks, a.total_blocks);
  if (const int duty = gpu::active_pacer_duty(); duty > 0) out += std::format(" gpu_limit={}%", duty);
  if (a.load_ms >= 5.0) out += std::format(" load={:.2f}s", a.load_ms / 1000.0);
  out += std::format(" enc={:.2f}s dit={:.2f}s vae={:.2f}s total={:.2f}s", a.enc_ms / 1000.0, a.dit_ms / 1000.0,
                     a.vae_ms / 1000.0, a.total_ms / 1000.0);
  if (a.peak_vram_bytes > 0)
    out += std::format(" peak_vram={:.2f}GiB", double(a.peak_vram_bytes) / double(std::size_t(1) << 30));
  for (const auto& [k, v] : s.fields) out += std::format(" {}={}", k, v);
  return out;
}

std::string format_warnings_from(const Snapshot& s) {
  std::string warns;
  auto add = [&](std::string_view item) { if (!warns.empty()) warns += "; "; warns += item; };
  for (const auto& [name, f] : s.fusions)
    if (f.off.warn) add(std::format("{}=OFF({})", name, f.off.reason ? f.off.reason : "unknown"));
  if (s.graph.off.warn) {
    const char* r = s.graph.off.reason ? s.graph.off.reason : "unknown";
    add(s.graph.captures + s.graph.replays > 0 ? std::format("cuda_graph=ON(partial={})", r)
                                               : std::format("cuda_graph=OFF({})", r));
  }
  if (s.pdl_off.warn && s.pdl_launches == 0)
    add(std::format("pdl=OFF({})", s.pdl_off.reason ? s.pdl_off.reason : "unknown"));
  if (s.text_evictions > 0)
    add(std::format("text_evictions={} (text_encoder evicted after encode_prompt)", s.text_evictions));
  if (s.heap_parks > 0)
    add(std::format("heap_parks={} ({})", s.heap_parks, s.heap_park_reason ? s.heap_park_reason : "vram"));
  for (const auto& [tag, info] : s.notes)
    add(std::format("{}(x{}: {})", tag, info.first,
                    info.second.empty() ? std::string_view("fallback") : std::string_view(info.second)));
  return warns;
}

}

bool strict_fastpath() noexcept {
  if (const auto tls = strict_fastpath_tls()) return *tls;
  return strict_fastpath_global().load(std::memory_order_acquire);
}

void set_strict_fastpath(bool on) noexcept { strict_fastpath_global().store(on, std::memory_order_release); }

StrictFastpathScope::StrictFastpathScope(bool on, bool apply) noexcept : active(apply) {
  if (active) {
    prev = strict_fastpath_tls();
    strict_fastpath_tls() = on;
  }
}

StrictFastpathScope::~StrictFastpathScope() noexcept {
  if (active) strict_fastpath_tls() = prev;
}

Fusion Snapshot::fusion(std::string_view name) const {
  const auto it = find_key(fusions, name);
  return it != fusions.end() ? it->second : Fusion{};
}

std::size_t Snapshot::note_count(std::string_view tag) const {
  const auto it = find_key(notes, tag);
  return it != notes.end() ? it->second.first : 0;
}

std::string Snapshot::note_reason(std::string_view tag) const {
  const auto it = find_key(notes, tag);
  return it != notes.end() ? it->second.second : std::string{};
}

State& state() { static State s; return s; }

namespace {
struct PerfNoteSinkRegistrar {
  PerfNoteSinkRegistrar() noexcept {
    os::set_perf_note_sink([](const char* tag, const char* reason) { state().note(tag, reason); });
  }
} const g_perf_note_sink_registrar;
}

void State::reset() noexcept {
  pdl.reset();
  std::lock_guard<std::mutex> lk(mu_);
  data_ = {};
  epoch_.fetch_add(1, std::memory_order_release);
}

Snapshot State::snapshot() const {
  std::lock_guard<std::mutex> lk(mu_);
  Snapshot s = data_;
  s.pdl_launches = pdl.launches.load(std::memory_order_acquire);
  return s;
}

std::optional<LastPerf> State::last_emitted() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_emitted_;
}

void State::clear_last_emitted() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  last_emitted_.reset();
}

void State::record_fusion(const char* name, bool active, OffReason off) {
  if (!name || !*name) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = find_key(data_.fusions, std::string_view(name));
  if (it == data_.fusions.end()) it = data_.fusions.emplace(data_.fusions.end(), name, Fusion{});
  it->second.hit(active, off);
}

void State::set_fusions(const FusionList& snap) { std::lock_guard<std::mutex> lk(mu_); data_.fusions = snap; }

void State::merge_fusions(const FusionList& snap) {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& [name, f] : snap) {
    if (!f.seen) continue;
    auto it = find_key(data_.fusions, std::string_view(name));
    if (it == data_.fusions.end()) data_.fusions.emplace_back(name, f);
    else it->second.merge(f);
  }
}

void State::record_graph_exec(int nodes, bool captured) {
  std::lock_guard<std::mutex> lk(mu_);
  if (nodes > 0) data_.graph.nodes = nodes;
  ++(captured ? data_.graph.captures : data_.graph.replays);
  data_.graph.seen = true;
}

void State::record_graph_capture(int nodes) { record_graph_exec(nodes, true); }
void State::record_graph_replay(int nodes) { record_graph_exec(nodes, false); }

void State::record_graph_off(OffReason reason) {
  std::lock_guard<std::mutex> lk(mu_);
  data_.graph.off.latch(reason);
  data_.graph.seen = true;
}

void State::finalize_pdl(int cc) {
  std::lock_guard<std::mutex> lk(mu_);
  if (pdl.launches.load(std::memory_order_acquire) > 0 || data_.pdl_seen) return;
  if (pdl.force_off.load(std::memory_order_acquire)) { data_.pdl_off.latch(k_off_user); data_.pdl_seen = true; }
  else if (cc > 0 && cc < 90) { data_.pdl_off.latch(k_off_sm_lt_90); data_.pdl_seen = true; }
  else if (cc >= 90) { data_.pdl_off.latch(k_off_not_applicable); data_.pdl_seen = true; }
}

void State::record_text_eviction() { std::lock_guard<std::mutex> lk(mu_); ++data_.text_evictions; }

void State::record_heap_park(const char* reason) {
  std::lock_guard<std::mutex> lk(mu_);
  ++data_.heap_parks;
  if (reason && !data_.heap_park_reason) data_.heap_park_reason = reason;
}

void State::set_field(std::string_view key, std::string value) {
  if (key.empty()) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = find_key(data_.fields, key);
  if (it != data_.fields.end()) it->second = std::move(value);
  else data_.fields.emplace_back(std::string(key), std::move(value));
}

void State::note(const char* tag, const char* reason) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string_view key = (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
  auto it = find_key(data_.notes, key);
  if (it == data_.notes.end()) it = data_.notes.emplace(data_.notes.end(), std::string(key), std::pair<std::size_t, std::string>{0, {}});
  ++it->second.first;
  if (it->second.second.empty() && reason && *reason) it->second.second = reason;
}

void State::note_once(std::atomic<std::uint64_t>& seen_epoch, const char* tag, const char* reason) {
  const std::uint64_t current = epoch_.load(std::memory_order_acquire);
  if (seen_epoch.load(std::memory_order_acquire) == current) return;
  std::uint64_t expected = seen_epoch.load(std::memory_order_relaxed);
  while (expected != current) {
    if (seen_epoch.compare_exchange_weak(expected, current, std::memory_order_acq_rel, std::memory_order_acquire)) {
      note(tag, reason);
      return;
    }
  }
}

std::string State::cuda_graph_summary() const { return format_graph(snapshot().graph); }
std::string State::pdl_summary() const { return format_pdl(snapshot()); }

std::string State::format_summary(const EmitArgs& a) const { return format_summary_from(snapshot(), a); }

std::string State::format_warnings() const { return format_warnings_from(snapshot()); }

void State::emit(const EmitArgs& a) {
  finalize_pdl(a.cc);
  const Snapshot snap = snapshot();
  const std::string summary = format_summary_from(snap, a);
  const std::string warns = format_warnings_from(snap);
  {
    std::lock_guard<std::mutex> lk(mu_);
    last_emitted_ = LastPerf{snap, format_graph(snap.graph), format_pdl(snap), summary, warns};
  }
  notice(summary);
  if (!warns.empty()) {
    notice("[tela:perf:warn] " + warns);
    if (strict_fastpath()) throw std::runtime_error("[tela:perf:strict] " + warns);
  }
}

}
