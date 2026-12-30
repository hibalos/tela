#include "core/capacity_host.h"

#include "core/checked.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {

struct RamBudgetState {
  struct Entry {
    std::uint64_t id = 0;
    std::optional<std::size_t> value;
  };
  std::mutex mu;
  std::uint64_t next_id = 0;
  std::vector<Entry> stack{Entry{}};
};

RamBudgetState& ram_budget_state() noexcept {
  static RamBudgetState state;
  return state;
}

}  // namespace

namespace tela::cuda {
namespace {

using namespace admission;

constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_commit{ResourceKind::commit};
constexpr Resource k_cgroup{ResourceKind::cgroup};
constexpr Resource k_pin{ResourceKind::pin};
constexpr Resource k_disk{ResourceKind::disk};
constexpr std::array k_host_scopes{k_ram, k_commit, k_pin, k_cgroup};

std::atomic<DeviceDiscoverFn>& device_discover_hook() noexcept {
  static std::atomic<DeviceDiscoverFn> fn{nullptr};
  return fn;
}

std::vector<Limit> dispatch_discover_resource(Resource r) {
  const DeviceDiscoverFn fn = device_discover_hook().load(std::memory_order_acquire);
  if (!fn) throw std::invalid_argument("missing memory resource");
  return fn(r);
}

std::size_t query_disk_free_bytes(const std::filesystem::path& dir) noexcept {
  std::error_code ec;
  std::filesystem::path cur = dir.empty() ? parse::default_spill_dir() : dir;
  while (!cur.empty() && !std::filesystem::exists(cur, ec) && cur.parent_path() != cur) cur = cur.parent_path();
  const auto sp = std::filesystem::space(cur.empty() ? std::filesystem::path(".") : cur, ec);
  constexpr auto k_cap = static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max() / 2);
  return ec ? static_cast<std::size_t>(k_cap) : static_cast<std::size_t>(std::min(sp.available, k_cap));
}

std::optional<Reading> observe_host(const Limit& lim, const os::HostCapacity& host) {
  const auto& mem = host.memory;
  if (!mem.total_bytes || lim.resource.id != 0) return {};
  const auto owned = lim.account.owned_bytes;
  const auto rem = vram::sat_sub(mem.total_bytes, owned);
  switch (lim.resource.kind) {
    case ResourceKind::ram:
      return Reading{.free_bytes = std::min(mem.available_bytes, rem), .cap_bytes = mem.total_bytes};
    case ResourceKind::commit:
      return Reading{.free_bytes = mem.commit_available_bytes};
    case ResourceKind::cgroup:
      if (host.cgroup_available_bytes) return Reading{.free_bytes = *host.cgroup_available_bytes};
      if (lim.is_resolved) {
        return Reading{.free_bytes = lim.account.free_bytes,
                       .cap_bytes = lim.account.cap_bytes,
                       .used_bytes = lim.account.observed_used_bytes};
      }
      return {};
    case ResourceKind::pin:
      return Reading{.free_bytes = std::min(vram::sat_sub(host.pin_limit_bytes, owned), rem),
                     .cap_bytes = host.pin_limit_bytes};
    case ResourceKind::disk:
      return Reading{.free_bytes = lim.account.free_bytes};
    default:
      return {};
  }
}

bool retry_host_exhausted(const Exhausted& e, bool only_win_host) {
  const bool is_win_host_res = e.resource == k_ram || e.resource == k_commit;
  if (e.shortfall.is_ownership() || (only_win_host && (!os::k_is_windows || !is_win_host_res))) return false;
  if (os::k_is_windows && is_win_host_res) os::trim_working_set(std::size_t(256) << 20);
  refresh_host_memory();
  return true;
}

template <class OnExhausted>
Ledger::Grant reserve_retry(Ledger& ledger, std::span<const Amount> req, OnExhausted&& on_exhausted) {
  try {
    return ledger.reserve(req);
  } catch (const Exhausted& e) {
    if (!on_exhausted(e)) throw;
    return ledger.reserve(req);
  }
}

struct LedgerHolder {
  Ledger ledger;
  std::mutex sync_mu;
  std::size_t active_cap = 0;
  Ledger::Budget active_budget;
};

LedgerHolder& ledger_holder() {
  static LedgerHolder holder{
      Ledger(
          [] {
            const os::HostCapacity host = os::host_capacity();
            std::vector<Limit> limits;
            for (Resource s : k_host_scopes) {
              if (s == k_cgroup && !host.cgroup_available_bytes) continue;
              Limit lim{s, {}};
              if (const auto r = observe_host(lim, host)) {
                lim.account.free_bytes = r->free_bytes;
                lim.account.cap_bytes = r->cap_bytes;
              } else {
                lim.is_resolved = false;
              }
              limits.push_back(lim);
            }
            limits.push_back(Limit{k_disk, Account{.free_bytes = query_disk_free_bytes({})}, true, false});
            return limits;
          }(),
          dispatch_discover_resource),
      {},
      0,
      {}};
  return holder;
}

void sync_ram_budget_locked(LedgerHolder& h) noexcept {
  std::lock_guard sync_lock(h.sync_mu);
  const std::size_t want = os::host_ram_budget_bytes();
  if (want == h.active_cap) return;
  Ledger::Budget next;
  if (want > 0) {
    try {
      next = Ledger::Budget(h.ledger, {{k_ram, 0, want}, {k_commit, 0, want}});
    } catch (...) {
      return;
    }
  }
  h.active_cap = want;
  std::swap(h.active_budget, next);
}

void refresh_disk_memory(const std::filesystem::path& dir) {
  memory_ledger().refresh([b = query_disk_free_bytes(dir)](const Limit&) { return Reading{.free_bytes = b}; }, false,
                          std::span(&k_disk, 1));
}

}  // namespace

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept {
  const std::size_t pool_reserved = vram::sat_add(in.graph_pool_reserved_bytes, in.default_mempool_reserved_bytes);
  const std::size_t owned_plus_pools = vram::sat_add(in.owned_bytes, pool_reserved);
  const std::size_t observed_used = std::max(in.nvml_process_usage_bytes.value_or(0), owned_plus_pools);
  const std::size_t cap = (in.is_unified_memory && in.host_total_ram_bytes > 0)
                              ? std::min(in.total_bytes, in.host_total_ram_bytes)
                              : in.total_bytes;
  const std::size_t remaining = vram::sat_sub(cap, std::max(in.owned_bytes, observed_used));
  return admission::Reading{
      .free_bytes = std::min(in.reported_free_bytes, remaining),
      .cap_bytes = cap,
      .used_bytes = observed_used,
  };
}

void register_device_discover(DeviceDiscoverFn fn) noexcept {
  device_discover_hook().store(fn, std::memory_order_release);
}

void sync_ram_budget_state() noexcept { sync_ram_budget_locked(ledger_holder()); }

Ledger& memory_ledger() {
  auto& h = ledger_holder();
  static const bool synced = (sync_ram_budget_locked(h), true);
  (void)synced;
  return h.ledger;
}

std::optional<Reading> observe_host_memory(const Limit& limit) { return observe_host(limit, os::host_capacity()); }

std::size_t refresh_host_memory() {
  auto& h = ledger_holder();
  const auto scopes = std::span(k_host_scopes).first(k_host_scopes.size() - !h.ledger.inspect(k_cgroup).has_value());
  std::optional<os::HostCapacity> host;
  h.ledger.refresh(
      [&](const Limit& l) {
        if (!host) host = os::host_capacity();
        return observe_host(l, *host);
      },
      false, scopes);
  sync_ram_budget_locked(h);
  return host ? host->pin_headroom_bytes : os::host_capacity().pin_headroom_bytes;
}

Ledger::Grant reserve_host_ram(std::size_t bytes) {
  auto& h = ledger_holder();
  sync_ram_budget_locked(h);
  std::array<Amount, 3> reqs{{{k_ram, bytes}, {k_commit, bytes}}};
  const auto span = std::span(reqs).first(h.ledger.inspect(k_cgroup) ? (reqs[2] = {k_cgroup, bytes}, 3) : 2);
  return reserve_retry(h.ledger, span, [](const Exhausted& e) { return retry_host_exhausted(e, false); });
}

Ledger::Grant reserve_host_pin(std::size_t span_bytes, std::size_t headroom_bytes) {
  auto& ledger = memory_ledger();
  const std::size_t floor = std::max(headroom_bytes, refresh_host_memory());
  const std::size_t budget = os::host_ram_budget_bytes();
  const std::optional<std::size_t> cap_eff =
      budget > 0 ? std::optional<std::size_t>(vram::sat_sub(budget, floor)) : std::nullopt;
  std::array<Amount, 4> reqs{{{k_ram, 0, floor, cap_eff}, {k_commit, 0, floor, cap_eff}, {k_pin, span_bytes}}};
  std::size_t n = 3;
  if (ledger.inspect(k_cgroup)) {
    reqs[2] = {k_cgroup, 0, floor};
    reqs[3] = {k_pin, span_bytes};
    n = 4;
  }
  const auto demand = std::span(reqs).first(n);
  auto do_reserve = [&] {
    try {
      return ledger.reserve(demand);
    } catch (const std::overflow_error&) {
      if (floor == 0) throw;
      throw Exhausted(k_ram, "host headroom", Shortfall{std::numeric_limits<std::size_t>::max(), 0}, span_bytes);
    }
  };
  try {
    return do_reserve();
  } catch (const Exhausted& e) {
    if (!retry_host_exhausted(e, true)) throw;
    return do_reserve();
  }
}

Ledger::Grant reserve_disk(const std::filesystem::path& dir, std::size_t bytes) {
  return reserve_retry(memory_ledger(), std::array{Amount{k_disk, bytes}}, [&](const Exhausted&) {
    refresh_disk_memory(dir);
    return true;
  });
}

}  // namespace tela::cuda

namespace tela::os {
namespace {

void pop_scope(std::uint64_t& token, bool commit_scope) noexcept {
  if (!token) return;
  {
    auto& st = ram_budget_state();
    std::lock_guard lock(st.mu);
    if (const auto it = std::ranges::find(st.stack, token, &RamBudgetState::Entry::id);
        it != st.stack.end() && it != st.stack.begin()) {
      if (commit_scope) st.stack[0].value = it->value;
      st.stack.erase(it);
    }
  }
  token = 0;
  cuda::sync_ram_budget_state();
}

}  // namespace

std::size_t currently_pinned_bytes() noexcept {
  const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::pin, 0});
  return lim ? lim->account.owned_bytes + lim->account.pending_owned_bytes : 0;
}

std::optional<std::size_t> explicit_host_ram_budget_bytes() noexcept {
  auto& st = ram_budget_state();
  std::lock_guard lock(st.mu);
  return st.stack.back().value;
}

std::size_t host_ram_budget_bytes() noexcept { return explicit_host_ram_budget_bytes().value_or(host_ram_env_bytes()); }

void set_host_ram_budget_bytes(std::size_t bytes) noexcept {
  {
    auto& st = ram_budget_state();
    std::lock_guard lock(st.mu);
    st.stack[0].value = bytes;
  }
  cuda::sync_ram_budget_state();
}

void clear_host_ram_budget_bytes() noexcept {
  {
    auto& st = ram_budget_state();
    std::lock_guard lock(st.mu);
    st.stack[0].value.reset();
  }
  cuda::sync_ram_budget_state();
}

ScopedRamBudget::ScopedRamBudget(std::optional<std::size_t> next_bytes, bool apply) noexcept {
  if (!apply) return;
  {
    auto& st = ram_budget_state();
    std::lock_guard lock(st.mu);
    st.stack.push_back({token_ = ++st.next_id, next_bytes});
  }
  cuda::sync_ram_budget_state();
}

void ScopedRamBudget::commit() noexcept { pop_scope(token_, true); }
ScopedRamBudget::~ScopedRamBudget() noexcept { pop_scope(token_, false); }

}  // namespace tela::os

namespace tela::admission {

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes) noexcept {
  const std::size_t raw_avail = vram::sat_sub(mem.effective_available_bytes(), floor_bytes);
  if (ledger == nullptr) return raw_avail;

  constexpr std::array<Resource, 3> k_scopes{{
      Resource{ResourceKind::ram, 0},
      Resource{ResourceKind::commit, 0},
      Resource{ResourceKind::cgroup, 0},
  }};
  std::size_t headroom = std::numeric_limits<std::size_t>::max();
  bool saw_scope = false;
  for (const Resource scope : k_scopes) {
    const auto inspected = ledger->inspect(scope);
    if (!inspected) continue;
    saw_scope = true;
    if (!inspected->is_resolved) return 0;
    const Account& account = inspected->account;
    const std::size_t avail = vram::sat_add(account.free_bytes, account.returned_bytes);
    const std::size_t effective_floor = std::max(account.floor_bytes, floor_bytes);
    const std::size_t committed =
        vram::sat_add(effective_floor, vram::sat_add(account.charged_bytes, account.pending_bytes));
    std::size_t scope_headroom = vram::sat_sub(avail, committed);
    if (account.cap_bytes) {
      const std::size_t owned =
          vram::sat_add(std::max(account.owned_bytes, account.observed_used_bytes), account.pending_owned_bytes);
      scope_headroom = std::min(scope_headroom, vram::sat_sub(*account.cap_bytes, owned));
    }
    headroom = std::min(headroom, scope_headroom);
  }
  if (!saw_scope) return raw_avail;
  return mem.total_bytes > 0 ? std::min(headroom, raw_avail) : headroom;
}

}  // namespace tela::admission
