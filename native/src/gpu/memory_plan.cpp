#include "gpu/memory_plan.h"

#include "core/capacity_host.h"
#include "core/checked.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::vram {
namespace {

std::pair<int, std::size_t> fit_prefix(std::size_t avail, std::span<const std::size_t> blocks,
                                       std::span<const std::size_t> extra) noexcept {
  assert(extra.empty() || extra.size() == blocks.size());
  std::size_t acc = 0;
  int count = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const std::size_t next = sat_add(acc, sat_add(blocks[i], extra.empty() ? 0 : extra[i]));
    if (next > avail) break;
    acc = next, count = static_cast<int>(i) + 1;
  }
  return {count, acc};
}

}  // namespace

int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes) noexcept {
  return fit_prefix(avail_bytes, block_bytes, extra_block_bytes).first;
}

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept {
  if (options.empty()) return {};
  const int n_blocks = static_cast<int>(block_bytes.size());
  std::size_t total_blocks = 0, max_block = 0;
  for (std::size_t b : block_bytes) { total_blocks = sat_add(total_blocks, b); max_block = std::max(max_block, b); }
  const double dma_ms = double(max_block) / (std::max(pcie_gbps, 0.1) * 1e6);
  const double stall_ms = std::max(dma_ms - block_compute_ms, 0.15 * dma_ms);
  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();
  bool has_infeasible = false;
  for (int i = 0; i < static_cast<int>(options.size()); ++i) {
    const Option& o = options[static_cast<std::size_t>(i)];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      std::size_t extra_sum = 0;
      for (std::size_t e : o.extra_block_bytes) extra_sum = sat_add(extra_sum, e);
      const std::size_t full_peak = sat_add(sat_add(o.fixed_bytes, total_blocks), sat_add(extra_sum, o.workspace_bytes));
      if (fits(budget_bytes, o.fixed_bytes, total_blocks, extra_sum, o.workspace_bytes)) {
        if (i == 0) return {0, n_blocks, full_peak};
        const double score = o.extra_ms - (o.allow_graph ? 2.0 : 0.0);
        if (score < best_score) best_score = score, best = {i, n_blocks, full_peak};
        continue;
      }
    }
    const std::size_t base = sat_add(sat_add(o.fixed_bytes, o.workspace_bytes), o.ring_bytes);
    min_infeasible = std::min(min_infeasible, base);
    has_infeasible = true;
    if (base > budget_bytes) continue;
    const auto [r, prefix] = n_blocks > 0 ? fit_prefix(budget_bytes - base, block_bytes, o.extra_block_bytes)
                                          : std::pair<int, std::size_t>{0, 0};
    const double score = o.extra_ms + double(n_blocks - r) * (stall_ms + o.non_overlap_ms);
    if (score < best_score) best_score = score, best = {i, r, sat_add(base, prefix)};
  }
  if (best.index < 0 && has_infeasible) best.peak_bytes = min_infeasible;
  return best;
}

RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept {
  const int n = static_cast<int>(layer_bytes.size());
  if (n <= 0) return {0, 0};
  const std::array<Option, 2> options = {{
      {.ring_bytes = sat_add(ring_slot_bytes, ring_slot_bytes), .extra_ms = 0.0},
      {.ring_bytes = ring_slot_bytes, .extra_ms = 50.0},
  }};
  const Pick chosen = pick(avail_bytes, layer_bytes, options, pcie_gbps, block_compute_ms);
  if (chosen.index >= 0 && chosen.resident_blocks >= n) return {n, 0};
  return chosen.index >= 0 ? RingPlan{chosen.resident_blocks, chosen.index == 0 ? 2 : 1} : RingPlan{0, 1};
}

}  // namespace tela::vram

namespace tela::gpu {
namespace {

std::optional<Resource> invalid_limit(std::span<const Limit> limits) noexcept {
  for (auto it = limits.begin(); it != limits.end(); ++it) {
    bool ok = admission::valid(it->resource) &&
              std::ranges::find(limits, it->resource, &Limit::resource) == it &&
              (!it->is_unified_memory || it->resource.kind == ResourceKind::device);
    if (ok) {
      std::size_t own = it->account.owned_bytes, pend = it->account.pending_bytes, pown = it->account.pending_owned_bytes;
      for (const Limit& s : limits) {
        if (s.resource == it->resource || !admission::applies(s, it->resource)) continue;
        if (s.account.owned_bytes > own || s.account.pending_bytes > pend || s.account.pending_owned_bytes > pown) {
          ok = false; break;
        }
        own -= s.account.owned_bytes, pend -= s.account.pending_bytes, pown -= s.account.pending_owned_bytes;
      }
    }
    if (!ok) return it->resource;
  }
  return std::nullopt;
}

bool covers_sources(std::span<const Limit> limits, const Limit& source, std::size_t ret) noexcept {
  for (const Limit& lim : limits)
    if (admission::applies(source, lim.resource) && lim.account.owned_bytes < ret) return false;
  return source.account.owned_bytes >= ret;
}

bool project(Limit& limit, const PhaseCost& cost, Fit& fit) {
  fit.resource = limit.resource;
  if (!limit.is_resolved) { fit.status = FitStatus::unresolved; return false; }
  admission::Account& a = limit.account;
  if (cost.return_bytes > a.owned_bytes) return false;
  a.owned_bytes -= cost.return_bytes;
  a.returned_bytes = checked::add(a.returned_bytes, cost.return_bytes);
  if (a.observed_used_bytes > 0) a.observed_used_bytes = vram::sat_sub(a.observed_used_bytes, cost.return_bytes);
  const admission::Shortfall gap = a.check(cost.acquire_bytes, cost.acquire_bytes);
  if (cost.return_bytes > 0 && cost.acquire_bytes == 0) return true;
  if (gap.max_bytes() > 0) {
    fit.status = FitStatus::exhausted, fit.is_ownership = gap.is_ownership(), fit.shortfall_bytes = gap.max_bytes();
    return false;
  }
  a.owned_bytes = checked::add(a.owned_bytes, cost.acquire_bytes);
  a.charged_bytes = checked::add(a.charged_bytes, cost.acquire_bytes);
  if (a.observed_used_bytes > 0) a.observed_used_bytes = checked::add(a.observed_used_bytes, cost.acquire_bytes);
  return true;
}

bool is_vram_res(ResourceKind k) noexcept { return k == ResourceKind::device || k == ResourceKind::process; }
bool is_host_res(ResourceKind k) noexcept { return k == ResourceKind::ram || k == ResourceKind::commit || k == ResourceKind::cgroup; }

void release_stage(Snapshot& snap, const EvictableStage& stage, int dev_id, std::uint64_t& seq) {
  auto drop = [&](Resource res, std::size_t bytes) {
    if (bytes == 0) return;
    const auto it = std::ranges::find(snap.limits, res, &Limit::resource);
    if (it == snap.limits.end()) return;
    std::size_t owned_cap = it->account.owned_bytes;
    for (const Limit& lim : snap.limits) {
      if (!admission::applies(*it, lim.resource)) continue;
      std::size_t child_own = 0;
      for (const Limit& ch : snap.limits)
        if (ch.resource != lim.resource && !admission::applies(*it, ch.resource) && admission::applies(ch, lim.resource))
          child_own = vram::sat_add(child_own, ch.account.owned_bytes);
      owned_cap = std::min(owned_cap, vram::sat_sub(lim.account.owned_bytes, child_own));
    }
    const std::size_t tracked = std::min(bytes, owned_cap), extra = bytes - tracked;
    const Limit src = *it;
    if (tracked > 0) {
      const std::array<PhaseCost, 1> rel{{{Phase::release, seq++, res, 0, tracked}}};
      if (const Fit step = plan_memory(snap, rel)) snap = step.projection;
    }
    if (extra > 0) {
      for (Limit& lim : snap.limits) {
        if (!admission::applies(src, lim.resource)) continue;
        lim.account.free_bytes = vram::sat_add(lim.account.free_bytes, extra);
        lim.account.observed_used_bytes = vram::sat_sub(lim.account.observed_used_bytes, extra);
      }
    }
  };
  drop({ResourceKind::device, dev_id}, stage.vram_bytes);
  for (ResourceKind rk : {ResourceKind::ram, ResourceKind::commit, ResourceKind::cgroup}) drop({rk, 0}, stage.host_bytes);
}

}  // namespace

Fit plan_memory(const Snapshot& snapshot, std::span<const PhaseCost> costs) {
  Fit fit{.status = FitStatus::invalid};
  if (snapshot.limits.empty()) return fit;
  Snapshot next = snapshot;
  const auto find = [&](Resource target) { return std::ranges::find(next.limits, target, &Limit::resource); };
  if (const auto invalid = invalid_limit(next.limits)) { fit.resource = *invalid; return fit; }
  try {
    for (const PhaseCost& cost : costs) {
      fit.phase = cost.phase, fit.step = cost.step, fit.resource = cost.resource;
      if (cost.phase > Phase::release || !admission::valid(cost.resource)) return fit;
      const auto source = find(cost.resource);
      if (source == next.limits.end() || !source->is_resolved) { fit.status = FitStatus::unresolved; return fit; }
      if (source->is_unified_memory && find({ResourceKind::ram, 0}) == next.limits.end()) {
        fit.status = FitStatus::unresolved, fit.resource = {ResourceKind::ram, 0}; return fit;
      }
      if (cost.return_bytes > 0 && !covers_sources(next.limits, *source, cost.return_bytes)) return fit;
      const Limit src = *source;
      for (Limit& lim : next.limits)
        if (admission::applies(src, lim.resource) && !project(lim, cost, fit)) return fit;
    }
  } catch (const std::overflow_error&) { fit.status = FitStatus::overflow; return fit; }
  return {.status = FitStatus::fits, .projection = std::move(next)};
}

EvictionPlan pick_evictions(const Snapshot& snapshot, std::span<const EvictableStage> stages,
                            std::span<const PhaseCost> incoming_phase, int device_id) {
  EvictionPlan out{};
  out.fit = plan_memory(snapshot, incoming_phase);
  if (out.fit) { out.fits = true; return out; }
  if (out.fit.status != FitStatus::exhausted) return out;
  std::vector<const EvictableStage*> cands;
  cands.reserve(stages.size());
  for (const EvictableStage& s : stages)
    if (!s.pinned_required && (s.vram_bytes > 0 || s.host_bytes > 0)) cands.push_back(&s);
  std::ranges::sort(cands, [](const EvictableStage* a, const EvictableStage* b) {
    if (a->role != b->role) return a->role < b->role;
    if (a->reload_cost_ms != b->reload_cost_ms) return a->reload_cost_ms < b->reload_cost_ms;
    return a->stage_id < b->stage_id;
  });
  const auto dev_it = std::ranges::find(snapshot.limits, Resource{ResourceKind::device, device_id}, &Limit::resource);
  const bool unified = dev_it != snapshot.limits.end() && dev_it->is_unified_memory;
  Snapshot working = snapshot;
  std::uint64_t seq = 0;
  for (const EvictableStage* st : cands) {
    const ResourceKind b = out.fit.resource.kind;
    if (!((is_vram_res(b) && st->vram_bytes > 0) ||
          (is_host_res(b) && (st->host_bytes > 0 || (unified && st->vram_bytes > 0)))))
      continue;
    release_stage(working, *st, device_id, seq);
    out.stage_ids.push_back(st->stage_id);
    out.reclaimed_vram_bytes = vram::sat_add(out.reclaimed_vram_bytes, st->vram_bytes);
    out.reclaimed_host_bytes = vram::sat_add(out.reclaimed_host_bytes, st->host_bytes);
    out.fit = plan_memory(working, incoming_phase);
    if (out.fit) { out.fits = true; return out; }
    if (out.fit.status != FitStatus::exhausted) return out;
  }
  return out;
}

Snapshot snapshot_from_balance(const admission::Balance& b) { return {.limits = b.limits, .id = b.epoch}; }

Snapshot make_host_snapshot(const os::HostMemInfo& mem, std::size_t budget_cap_bytes,
                            std::optional<std::size_t> cgroup_avail_bytes, std::size_t process_rss_bytes) {
  Snapshot snap{};
  if (mem.total_bytes == 0) return snap;
  snap.limits.reserve(cgroup_avail_bytes ? 3u : 2u);
  const std::size_t reserve =
      os::host_reserve_bytes(budget_cap_bytes > 0 ? std::min(mem.total_bytes, budget_cap_bytes) : mem.total_bytes);
  const std::optional<std::size_t> cap_eff =
      budget_cap_bytes > 0 ? std::optional<std::size_t>(vram::sat_sub(budget_cap_bytes, reserve)) : std::nullopt;
  snap.limits.push_back({{ResourceKind::ram, 0}, {.free_bytes = mem.available_bytes, .floor_bytes = reserve, .cap_bytes = cap_eff, .observed_used_bytes = process_rss_bytes}, true, false});
  snap.limits.push_back({{ResourceKind::commit, 0}, {.free_bytes = mem.commit_available_bytes, .floor_bytes = reserve, .cap_bytes = cap_eff, .observed_used_bytes = process_rss_bytes}, true, false});
  if (cgroup_avail_bytes)
    snap.limits.push_back({{ResourceKind::cgroup, 0}, {.free_bytes = *cgroup_avail_bytes, .floor_bytes = reserve}, true, false});
  return snap;
}

void verify_host_fit(std::size_t need_bytes, std::string_view label, const os::HostMemInfo& mem,
                     std::size_t budget_cap_bytes, const Snapshot* live_snapshot,
                     std::optional<std::size_t> cgroup_avail_bytes, std::size_t process_rss_bytes,
                     HostFitCredit credit) {
  if (need_bytes == 0 || mem.total_bytes == 0) return;
  Snapshot snap = make_host_snapshot(mem, budget_cap_bytes, cgroup_avail_bytes, process_rss_bytes);
  const std::size_t eff_avail = mem.effective_available_bytes(), reserve = snap.limits.front().account.floor_bytes;
  if (live_snapshot) {
    for (Limit& lim : snap.limits) {
      const auto it = std::ranges::find(live_snapshot->limits, lim.resource, &Limit::resource);
      if (it == live_snapshot->limits.end() || !it->is_resolved) continue;
      lim.account.floor_bytes = std::max(lim.account.floor_bytes, it->account.floor_bytes);
      lim.account.owned_bytes = it->account.owned_bytes;
      const std::size_t pending_credit = std::min(credit.pending_bytes, it->account.pending_bytes);
      const std::size_t pending_owned_credit = std::min(credit.pending_bytes, it->account.pending_owned_bytes);
      lim.account.pending_bytes = it->account.pending_bytes - pending_credit;
      lim.account.pending_owned_bytes = it->account.pending_owned_bytes - pending_owned_credit;
      lim.account.charged_bytes = it->account.charged_bytes, lim.account.returned_bytes = it->account.returned_bytes;
      lim.account.observed_used_bytes = std::max(lim.account.observed_used_bytes, it->account.observed_used_bytes);
      if (it->account.cap_bytes)
        lim.account.cap_bytes = lim.account.cap_bytes ? std::min(*lim.account.cap_bytes, *it->account.cap_bytes) : it->account.cap_bytes;
    }
  }
  std::vector<PhaseCost> costs;
  costs.reserve(snap.limits.size());
  for (std::size_t i = 0; i < snap.limits.size(); ++i)
    costs.push_back({Phase::decode, i, snap.limits[i].resource, need_bytes, 0});
  const Fit fit = plan_memory(snap, costs);
  if (fit) return;

  constexpr double k_gib = double(std::size_t(1) << 30);
  std::size_t headroom = vram::sat_sub(eff_avail, reserve);
  for (const Limit& lim : snap.limits) {
    const auto& a = lim.account;
    const std::size_t phys = vram::sat_sub(vram::sat_add(a.free_bytes, a.returned_bytes),
                                           vram::sat_add(vram::sat_add(a.floor_bytes, a.charged_bytes), a.pending_bytes));
    const std::size_t used = std::max(a.owned_bytes, a.observed_used_bytes);
    headroom = std::min(headroom, a.cap_bytes ? std::min(phys, vram::sat_sub(*a.cap_bytes, vram::sat_add(used, a.pending_owned_bytes))) : phys);
  }
  const auto message = std::format(
      "{}: needs {:.2f} GiB host RAM, but only {:.2f} GiB headroom is available (available={:.2f} GiB{}, reserve={:.2f} GiB, total={:.2f} GiB{}); shorten the clip, lower resolution, {}use a streaming upscaler{}",
      label.empty() ? std::string_view("host allocation") : label, double(need_bytes) / k_gib, double(headroom) / k_gib,
      double(mem.available_bytes) / k_gib,
      mem.commit_available_bytes < mem.available_bytes
          ? std::format(", commit_available={:.2f} GiB, effective={:.2f} GiB", double(mem.commit_available_bytes) / k_gib, double(eff_avail) / k_gib)
          : std::string{},
      double(reserve) / k_gib, double(mem.total_bytes) / k_gib,
      budget_cap_bytes > 0 ? std::format(", --ram-budget={:.2f} GiB", double(budget_cap_bytes) / k_gib) : std::string{},
      fit.is_ownership ? "" : "or ", fit.is_ownership ? ", or raise --ram-budget" : "");
  throw admission::Exhausted(fit.resource, message.c_str(), {}, need_bytes);
}

void require_host_memory(std::size_t need_bytes, std::string_view label, HostFitCredit credit) {
  if (need_bytes == 0) return;
  if (!credit.skip_ledger_refresh) cuda::refresh_host_memory();
  const os::HostCapacity cap = os::host_capacity();
  const Snapshot live = snapshot_from_balance(cuda::memory_ledger().snapshot());
  verify_host_fit(need_bytes, label, cap.memory, cap.budget_cap_bytes, &live, cap.cgroup_available_bytes,
                  os::process_private_rss_bytes(), credit);
}

}  // namespace tela::gpu
