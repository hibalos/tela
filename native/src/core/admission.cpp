#include "core/admission.h"

#include "core/checked.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace tela::admission {

Shortfall Account::check(std::size_t physical_bytes, std::size_t ownership_bytes) const {
  const auto avail = checked::add(free_bytes, returned_bytes);
  const auto req = checked::add(checked::add(floor_bytes, charged_bytes), checked::add(pending_bytes, physical_bytes));
  const auto own = checked::add(checked::add(std::max(owned_bytes, observed_used_bytes), pending_owned_bytes), ownership_bytes);
  return {req > avail ? req - avail : 0, cap_bytes && own > *cap_bytes ? own - *cap_bytes : 0};
}

struct Ledger::State {
  struct BudgetEntry { std::uint64_t id = 0; std::vector<Ceiling> ceilings; };

  std::mutex mu_;
  std::condition_variable cv_;
  Balance state_;
  bool retired_ = false;
  Discover discover_;
  std::vector<Ceiling> defaults_;
  std::vector<BudgetEntry> budgets_;
  std::uint64_t next_budget_id_ = 0;
  std::thread::id excl_{};
  std::size_t excl_depth_ = 0;
  std::vector<std::thread::id> shared_;

  void check_healthy() const {
    if (retired_) throw std::logic_error("closed memory ledger");
    if (!state_.healthy) throw std::runtime_error("memory backing lost during cleanup");
  }
  void poison() noexcept { std::lock_guard lock(mu_); state_.healthy = false; }
  void update_ceilings() noexcept {
    for (std::size_t i = 0; i < state_.limits.size(); ++i) {
      auto& a = state_.limits[i].account;
      a.floor_bytes = defaults_[i].floor_bytes;
      a.cap_bytes = defaults_[i].cap_bytes;
      for (const auto& b : budgets_)
        for (const auto& c : b.ceilings)
          if (c.resource == state_.limits[i].resource) {
            a.floor_bytes = std::max(a.floor_bytes, c.floor_bytes);
            if (c.cap_bytes && (!a.cap_bytes || *c.cap_bytes < *a.cap_bytes)) a.cap_bytes = c.cap_bytes;
          }
    }
  }
};

namespace {

class GateGuard {
 public:
  GateGuard(std::shared_ptr<Ledger::State> st, bool excl) : st_(std::move(st)), excl_(excl) {
    const auto self = std::this_thread::get_id();
    std::unique_lock lock(st_->mu_);
    if (excl_ && std::ranges::find(st_->shared_, self) != st_->shared_.end()) {
      throw std::logic_error("cannot upgrade shared ledger gate");
    }
    st_->cv_.wait(lock, [&] {
      return (st_->excl_ == std::thread::id{} || st_->excl_ == self) &&
             (!excl_ || st_->shared_.empty());
    });
    if (excl_) { st_->excl_ = self; ++st_->excl_depth_; }
    else st_->shared_.push_back(self);
  }
  GateGuard(const GateGuard&) = delete;
  GateGuard& operator=(const GateGuard&) = delete;
  ~GateGuard() noexcept {
    const auto self = std::this_thread::get_id();
    {
      std::lock_guard lock(st_->mu_);
      if (excl_) { if (--st_->excl_depth_ == 0) st_->excl_ = {}; }
      else if (const auto it = std::ranges::find(st_->shared_, self); it != st_->shared_.end()) st_->shared_.erase(it);
    }
    st_->cv_.notify_all();
  }
 private:
  std::shared_ptr<Ledger::State> st_;
  bool excl_ = false;
};

void validate_batch(std::span<const Limit> ls, bool require_zero, const char* msg) {
  for (auto it = ls.begin(); it != ls.end(); ++it) {
    bool ok = valid(it->resource) && std::ranges::find(ls, it->resource, &Limit::resource) == it &&
              (!it->is_unified_memory || it->resource.kind == ResourceKind::device);
    if (ok && require_zero) ok = !it->account.owned_bytes && !it->account.pending_bytes && !it->account.pending_owned_bytes;
    else if (ok) {
      auto own = it->account.owned_bytes, pend = it->account.pending_bytes, res = it->account.pending_owned_bytes;
      for (const auto& s : ls) {
        if (s.resource == it->resource || !applies(s, it->resource)) continue;
        if (s.account.owned_bytes > own || s.account.pending_bytes > pend || s.account.pending_owned_bytes > res) { ok = false; break; }
        own -= s.account.owned_bytes; pend -= s.account.pending_bytes; res -= s.account.pending_owned_bytes;
      }
    }
    if (!ok) throw std::invalid_argument(msg);
  }
}

void require_account(const Limit& l, std::size_t extra, std::size_t floor_override = 0,
                     std::optional<std::size_t> cap_override = {}) {
  if (!l.is_resolved) throw std::runtime_error("required memory observation unavailable");
  Account eff = l.account;
  eff.floor_bytes = std::max(eff.floor_bytes, floor_override);
  if (cap_override && (!eff.cap_bytes || *cap_override < *eff.cap_bytes)) eff.cap_bytes = cap_override;
  const Shortfall gap = eff.check(extra, extra);
  if (gap.max_bytes() == 0) return;
  const auto base = std::max(eff.owned_bytes, eff.observed_used_bytes);
  const auto demand = checked::add(checked::add(base, eff.pending_owned_bytes), extra);
  const std::string msg = std::format("memory admission denied (kind={} id={} free={} floor={} owned={} shortfall={})",
                                      int(l.resource.kind), l.resource.id, eff.free_bytes, eff.floor_bytes, base,
                                      gap.max_bytes());
  throw Exhausted(l.resource, msg.c_str(), gap, demand);
}

void verify_indices_locked(const Ledger::State& st, std::span<const std::size_t> idx, bool all) {
  st.check_healthy();
  if (all) {
    for (const auto& l : st.state_.limits) require_account(l, 0);
    return;
  }
  for (const std::size_t i : idx) require_account(st.state_.limits[i], 0);
}

void cancel_pending(Account& a, std::size_t n) noexcept { a.pending_bytes -= n; a.pending_owned_bytes -= n; }

void sample_locked(Ledger::State& st, const Ledger::Probe& observe, bool inv, std::span<const std::size_t> idx, bool all) {
  std::vector<std::pair<std::size_t, Limit>> targets;
  {
    std::lock_guard lock(st.mu_);
    for (std::size_t k = 0, n = all ? st.state_.limits.size() : idx.size(); k < n; ++k) {
      const std::size_t i = all ? k : idx[k];
      Limit c = st.state_.limits[i];
      c.account.floor_bytes = st.defaults_[i].floor_bytes; c.account.cap_bytes = st.state_.limits[i].account.cap_bytes;
      targets.emplace_back(i, c);
    }
  }
  std::vector<std::pair<std::size_t, std::optional<Reading>>> results;
  for (const auto& [i, copy] : targets) results.emplace_back(i, observe(copy));
  std::lock_guard lock(st.mu_);
  if (inv) st.state_.epoch = checked::add(st.state_.epoch, 1);
  for (const auto& [i, r] : results) {
    auto& lim = st.state_.limits[i];
    lim.is_resolved = r.has_value();
    if (!r) continue;
    lim.account.free_bytes = r->free_bytes; lim.account.observed_used_bytes = r->used_bytes;
    if (r->cap_bytes) st.defaults_[i].cap_bytes = r->cap_bytes;
    lim.account.charged_bytes = lim.account.returned_bytes = 0;
  }
  st.update_ceilings();
}

}  // namespace

Ledger::Ledger(std::vector<Limit> limits, Discover discover) : shared_(std::make_shared<State>()) {
  shared_->state_.limits = std::move(limits); shared_->discover_ = std::move(discover);
  const auto& ls = shared_->state_.limits;
  if (ls.empty()) throw std::invalid_argument("invalid memory limits");
  validate_batch(ls, false, "invalid memory limits");
  if (std::ranges::any_of(ls, &Limit::is_unified_memory) &&
      std::ranges::find(ls, Resource{ResourceKind::ram}, &Limit::resource) == ls.end())
    throw std::invalid_argument("missing shared memory resource");
  shared_->defaults_.reserve(ls.size());
  for (const auto& l : ls) shared_->defaults_.push_back({l.resource, l.account.floor_bytes, l.account.cap_bytes});
}

Ledger::~Ledger() noexcept { std::lock_guard lock(shared_->mu_); shared_->retired_ = true; }

bool Ledger::ensure(Resource resource) {
  {
    std::lock_guard lock(shared_->mu_);
    if (std::ranges::find(shared_->state_.limits, resource, &Limit::resource) != shared_->state_.limits.end()) return false;
    if (!shared_->discover_ || !valid(resource)) throw std::invalid_argument("unknown memory resource");
  }
  const std::vector<Limit> fresh = shared_->discover_(resource);
  validate_batch(fresh, true, "invalid discovered memory limit");
  if (std::ranges::find(fresh, resource, &Limit::resource) == fresh.end()) throw std::invalid_argument("invalid discovered memory limit");
  std::lock_guard lock(shared_->mu_);
  auto& ls = shared_->state_.limits;
  if (std::ranges::find(ls, resource, &Limit::resource) != ls.end()) return false;
  const bool has_ram = std::ranges::find(ls, Resource{ResourceKind::ram}, &Limit::resource) != ls.end();
  ls.reserve(checked::add(ls.size(), fresh.size()));
  shared_->defaults_.reserve(checked::add(shared_->defaults_.size(), fresh.size()));
  for (const auto& item : fresh) {
    if (std::ranges::find(ls, item.resource, &Limit::resource) != ls.end()) continue;
    if (item.is_unified_memory && !has_ram) throw std::invalid_argument("invalid discovered memory limit");
    ls.push_back(item);
    shared_->defaults_.push_back({item.resource, item.account.floor_bytes, item.account.cap_bytes});
  }
  shared_->update_ceilings();
  return true;
}

Ledger::Budget::Budget(Ledger& ledger, std::vector<Ceiling> ceilings) : ledger_(ledger.shared_) {
  for (const auto& c : ceilings) (void)ledger.ensure(c.resource);
  std::lock_guard lock(ledger_->mu_); ledger_->check_healthy();
  ledger_->budgets_.push_back({id_ = ++ledger_->next_budget_id_, std::move(ceilings)});
  ledger_->update_ceilings();
}
Ledger::Budget& Ledger::Budget::operator=(Budget&& o) noexcept {
  if (this != &o) { reset(); ledger_ = std::move(o.ledger_); id_ = std::exchange(o.id_, 0); }
  return *this;
}
Ledger::Budget::~Budget() noexcept { reset(); }
void Ledger::Budget::reset() noexcept {
  if (!ledger_ || !id_) return;
  std::lock_guard lock(ledger_->mu_);
  std::erase_if(ledger_->budgets_, [id = id_](const State::BudgetEntry& e) { return e.id == id; });
  ledger_->update_ceilings(); ledger_.reset(); id_ = 0;
}

std::optional<Limit> Ledger::inspect(Resource r) const noexcept {
  std::lock_guard lock(shared_->mu_);
  const auto it = std::ranges::find(shared_->state_.limits, r, &Limit::resource);
  return it == shared_->state_.limits.end() ? std::nullopt : std::optional<Limit>(*it);
}
Balance Ledger::snapshot() const { std::lock_guard lock(shared_->mu_); return shared_->state_; }
void Ledger::verify(std::span<const Resource> resources) const {
  std::lock_guard lock(shared_->mu_);
  if (resources.empty()) {
    verify_indices_locked(*shared_, {}, true);
    return;
  }
  const auto& ls = shared_->state_.limits;
  std::vector<std::size_t> idx;
  idx.reserve(resources.size());
  for (const Resource r : resources) {
    const auto it = std::ranges::find(ls, r, &Limit::resource);
    if (it == ls.end()) throw std::invalid_argument("unknown memory observation resource");
    const auto i = static_cast<std::size_t>(it - ls.begin());
    if (std::ranges::find(idx, i) == idx.end()) idx.push_back(i);
  }
  verify_indices_locked(*shared_, idx, false);
}

void Ledger::refresh(const Probe& observe, bool invalidate_pending, std::span<const Resource> resources) {
  std::vector<std::size_t> idx;
  if (!resources.empty()) {
    std::lock_guard lock(shared_->mu_);
    const auto& ls = shared_->state_.limits;
    for (const Resource r : resources) {
      const auto it = std::ranges::find(ls, r, &Limit::resource);
      if (it == ls.end()) throw std::invalid_argument("unknown memory observation resource");
      const auto i = static_cast<std::size_t>(it - ls.begin());
      if (std::ranges::find(idx, i) == idx.end()) idx.push_back(i);
    }
  }
  const GateGuard guard(shared_, true);
  sample_locked(*shared_, observe, invalidate_pending, idx, resources.empty());
}

void Ledger::opaque(const Action& fence, const Probe& observe, const Action& op, std::optional<Resource> target) {
  if (target) (void)ensure(*target);
  std::vector<std::size_t> idx;
  if (target) {
    std::lock_guard lock(shared_->mu_);
    const auto& ls = shared_->state_.limits;
    const auto src = std::ranges::find(ls, *target, &Limit::resource);
    if (src == ls.end()) throw std::invalid_argument("unknown memory observation resource");
    for (std::size_t i = 0; i < ls.size(); ++i) if (applies(*src, ls[i].resource)) idx.push_back(i);
  }
  const GateGuard guard(shared_, true);
  const bool all_scopes = !target.has_value();
  auto boundary = [&] {
    try { fence(); sample_locked(*shared_, observe, false, idx, all_scopes); }
    catch (...) { shared_->poison(); throw; }
  };
  auto verify_scope = [&] {
    std::lock_guard lock(shared_->mu_);
    verify_indices_locked(*shared_, idx, all_scopes);
  };
  boundary(); verify_scope();
  std::exception_ptr err;
  try { op(); } catch (...) { err = std::current_exception(); }
  boundary();
  if (err) { try { std::rethrow_exception(err); } catch (const Exhausted&) { verify_scope(); throw; } }
  verify_scope();
}

Ledger::Grant Ledger::reserve(std::span<const Amount> requests) {
  if (requests.empty()) throw std::invalid_argument("empty memory reservation");
  for (const auto& req : requests) (void)ensure(req.resource);
  const GateGuard guard(shared_, false);
  std::lock_guard lock(shared_->mu_);
  shared_->check_healthy();
  const auto& ls = shared_->state_.limits;
  std::vector<Grant::Debit> debits;
  for (const auto& req : requests) {
    const auto src = std::ranges::find(ls, req.resource, &Limit::resource);
    for (std::size_t i = 0; i < ls.size(); ++i) {
      if (!applies(*src, ls[i].resource)) continue;
      const auto it = std::ranges::find_if(debits, [i](const auto& e) { return e.index == i; });
      if (it == debits.end()) {
        debits.push_back({i, req.bytes, req.floor_bytes, req.cap_bytes});
      } else {
        it->bytes = checked::add(it->bytes, req.bytes);
        it->floor_bytes = std::max(it->floor_bytes, req.floor_bytes);
        if (req.cap_bytes && (!it->cap_bytes || *req.cap_bytes < *it->cap_bytes)) it->cap_bytes = req.cap_bytes;
      }
    }
  }
  for (const auto& d : debits) require_account(ls[d.index], d.bytes, d.floor_bytes, d.cap_bytes);
  for (const auto& d : debits) {
    shared_->state_.limits[d.index].account.pending_bytes += d.bytes;
    shared_->state_.limits[d.index].account.pending_owned_bytes += d.bytes;
  }
  Grant g;
  g.debits_ = std::move(debits); g.epoch_ = shared_->state_.epoch; g.owner_ = shared_;
  return g;
}

Ledger::Grant& Ledger::Grant::operator=(Grant&& o) noexcept {
  if (this != &o) { withdraw(); owner_ = std::move(o.owner_); debits_ = std::move(o.debits_); epoch_ = o.epoch_; backed_ = o.backed_; }
  return *this;
}
Ledger::Grant::~Grant() noexcept { withdraw(); }
void Ledger::Grant::withdraw() noexcept {
  if (!owner_) return;
  auto owner = std::exchange(owner_, nullptr);
  std::lock_guard lock(owner->mu_);
  if (backed_) owner->state_.healthy = false;
  else for (const auto& d : debits_) cancel_pending(owner->state_.limits[d.index].account, d.bytes);
}

void Ledger::Grant::back(const Action& acquire, const Action& undo) {
  if (!owner_ || backed_) throw std::logic_error("memory grant is not pending");
  auto owner = owner_;
  const GateGuard guard(owner, false);
  auto& state = owner->state_;
  bool started = false;
  try {
    {
      std::lock_guard lock(owner->mu_);
      owner->check_healthy();
      if (state.epoch != epoch_) throw std::logic_error("stale memory grant");
      for (const auto& d : debits_) {
        require_account(state.limits[d.index], 0, d.floor_bytes, d.cap_bytes);
        const auto& a = state.limits[d.index].account;
        (void)checked::add(a.charged_bytes, d.bytes); (void)checked::add(a.owned_bytes, d.bytes);
        if (a.observed_used_bytes) (void)checked::add(a.observed_used_bytes, d.bytes);
      }
    }
    started = true; acquire();
  } catch (...) {
    if (started && undo) { try { undo(); } catch (...) { owner->poison(); owner_.reset(); throw; } }
    std::lock_guard lock(owner->mu_);
    for (const auto& d : debits_) cancel_pending(state.limits[d.index].account, d.bytes);
    owner_.reset(); throw;
  }
  std::lock_guard lock(owner->mu_);
  for (const auto& d : debits_) {
    auto& a = state.limits[d.index].account;
    cancel_pending(a, d.bytes); a.charged_bytes += d.bytes; a.owned_bytes += d.bytes;
    if (a.observed_used_bytes) a.observed_used_bytes += d.bytes;
  }
  backed_ = true;
}

void Ledger::Grant::absorb(Grant&& o) {
  if (!o.owner_) return;
  if (!owner_) { *this = std::move(o); return; }
  if (!backed_ || !o.backed_ || owner_ != o.owner_) throw std::logic_error("cannot absorb incompatible memory grant");
  for (const auto& d : o.debits_) {
    const auto it = std::ranges::find_if(debits_, [idx = d.index](const auto& e) { return e.index == idx; });
    if (it == debits_.end()) debits_.push_back(d);
    else it->bytes = checked::add(it->bytes, d.bytes);
  }
  o.owner_.reset(); o.debits_.clear(); o.backed_ = false;
}

void Ledger::Grant::release_impl(std::optional<std::size_t> partial, const Action& fn) {
  if (!owner_ || !backed_) throw std::logic_error("memory grant is not backed");
  if (partial && *partial == 0) { fn(); return; }
  auto owner = owner_;
  const GateGuard guard(owner, false);
  auto& ls = owner->state_.limits;
  bool retiring = !partial.has_value();
  {
    std::lock_guard lock(owner->mu_);
    bool all_zero = true;
    for (const auto& d : debits_) {
      const std::size_t step = partial ? std::min(d.bytes, *partial) : d.bytes;
      if (partial && d.bytes < *partial) throw std::logic_error("partial release exceeds grant");
      if (ls[d.index].account.owned_bytes < step) throw std::logic_error("memory ownership lost");
      (void)checked::add(ls[d.index].account.returned_bytes, step);
      all_zero &= (d.bytes == step);
    }
    retiring |= all_zero;
  }
  try { fn(); } catch (...) { owner->poison(); owner_.reset(); throw; }
  std::lock_guard lock(owner->mu_);
  for (auto& d : debits_) {
    const std::size_t step = partial ? *partial : d.bytes;
    auto& a = ls[d.index].account;
    a.owned_bytes -= step; a.returned_bytes += step; d.bytes -= step;
    if (a.observed_used_bytes) a.observed_used_bytes = a.observed_used_bytes > step ? a.observed_used_bytes - step : 0;
  }
  if (retiring) { owner_.reset(); debits_.clear(); backed_ = false; }
}

void Ledger::Grant::teardown_impl(std::optional<std::size_t> partial, const Action& fn) noexcept {
  try { if (!is_backed() || (partial && *partial == 0)) fn(); else release_impl(partial, fn); }
  catch (const std::exception& e) { std::fprintf(stderr, "memory teardown failed: %s\n", e.what()); }
  catch (...) { std::fputs("memory teardown failed\n", stderr); }
}
void Ledger::Grant::release(const Action& fn) { release_impl(std::nullopt, fn); }
void Ledger::Grant::teardown(const Action& fn) noexcept { teardown_impl(std::nullopt, fn); }
void Ledger::Grant::teardown_bytes(std::size_t bytes, const Action& fn) noexcept { teardown_impl(bytes, fn); }

}  // namespace tela::admission
