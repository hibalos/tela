#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::admission {

enum class ResourceKind : std::uint8_t { device, process, ram, commit, cgroup, pin, disk };
inline constexpr std::size_t k_resource_kind_count = static_cast<std::size_t>(ResourceKind::disk) + 1;
static_assert(k_resource_kind_count == 7 && static_cast<std::size_t>(ResourceKind::device) == 0);

struct Resource {
  ResourceKind kind = ResourceKind::device;
  int id = 0;
  bool operator==(const Resource&) const = default;
};

struct Shortfall {
  std::size_t physical_shortfall_bytes = 0, ownership_shortfall_bytes = 0;
  constexpr bool is_ownership() const noexcept { return ownership_shortfall_bytes > 0 && physical_shortfall_bytes == 0; }
  constexpr std::size_t max_bytes() const noexcept { return physical_shortfall_bytes >= ownership_shortfall_bytes ? physical_shortfall_bytes : ownership_shortfall_bytes; }
};

struct Account {
  std::size_t free_bytes = 0, floor_bytes = 0, owned_bytes = 0;
  std::optional<std::size_t> cap_bytes{};
  std::size_t pending_bytes = 0, pending_owned_bytes = 0, charged_bytes = 0, returned_bytes = 0, observed_used_bytes = 0;
  [[nodiscard]] Shortfall check(std::size_t physical_bytes, std::size_t ownership_bytes) const;
};

struct Limit { Resource resource; Account account; bool is_resolved = true, is_unified_memory = false; };

constexpr bool valid(Resource r) noexcept { return r.id >= 0 && r.kind <= ResourceKind::disk; }

constexpr bool applies(const Limit& src, Resource scope) noexcept {
  if (src.resource == scope) return true;
  if (src.resource.kind != ResourceKind::device) return false;
  if (scope.kind == ResourceKind::process) return src.resource.id == scope.id;
  return src.is_unified_memory && scope.id == 0 &&
         (scope.kind == ResourceKind::ram || scope.kind == ResourceKind::commit || scope.kind == ResourceKind::cgroup);
}

struct Exhausted : std::runtime_error {
  Resource resource;
  Shortfall shortfall;
  std::size_t demand_bytes = 0;
  Exhausted(Resource target, const char* op, Shortfall gap = {}, std::size_t demand = 0)
      : std::runtime_error(op), resource(target), shortfall(gap), demand_bytes(demand) {}
};

struct Amount {
  Resource resource;
  std::size_t bytes = 0;
  std::size_t floor_bytes = 0;
  std::optional<std::size_t> cap_bytes{};
};
struct Reading { std::size_t free_bytes = 0; std::optional<std::size_t> cap_bytes{}; std::size_t used_bytes = 0; };
struct Balance { std::vector<Limit> limits; std::uint64_t epoch = 1; bool healthy = true; };

class Ledger {
 public:
  struct State;
  using Action = std::function<void()>;
  using Discover = std::function<std::vector<Limit>(Resource)>;
  using Probe = std::function<std::optional<Reading>(const Limit&)>;
  struct Ceiling { Resource resource; std::size_t floor_bytes = 0; std::optional<std::size_t> cap_bytes{}; };

  class Grant {
   public:
    Grant() = default;
    ~Grant() noexcept;
    Grant(Grant&&) noexcept = default;
    Grant& operator=(Grant&& o) noexcept;
    Grant(const Grant&) = delete;
    Grant& operator=(const Grant&) = delete;
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    bool is_backed() const noexcept { return owner_ != nullptr && backed_; }
    void back(const Action& acquire, const Action& undo = {});
    void absorb(Grant&& other);
    template <std::invocable F>
    void release(F&& fence_and_return) {
      release_impl(std::nullopt, borrow(fence_and_return));
    }
    template <std::invocable F>
    void teardown(F&& fence_and_return) noexcept {
      teardown_impl(std::nullopt, borrow(fence_and_return));
    }
    template <std::invocable F>
    void teardown_bytes(std::size_t bytes, F&& fence_and_return) noexcept {
      teardown_impl(bytes, borrow(fence_and_return));
    }
   private:
    friend class Ledger;
    struct ActionRef {
      void (*call)(void*) = nullptr;
      void* ctx = nullptr;
      void operator()() const { call(ctx); }
    };
    template <class F>
    static ActionRef borrow(F& fn) noexcept {
      return {+[](void* p) { (*static_cast<F*>(p))(); },
              const_cast<void*>(static_cast<const void*>(std::addressof(fn)))};
    }
    void withdraw() noexcept;
    void release_impl(std::optional<std::size_t> partial, ActionRef fn);
    void teardown_impl(std::optional<std::size_t> partial, ActionRef fn) noexcept;
    struct Debit {
      std::size_t index = 0;
      std::size_t bytes = 0;
      std::size_t floor_bytes = 0;
      std::optional<std::size_t> cap_bytes{};
    };
    std::shared_ptr<State> owner_;
    std::vector<Debit> debits_;
    std::uint64_t epoch_ = 0;
    bool backed_ = false;
  };

  class Budget {
   public:
    Budget() = default;
    Budget(Ledger& ledger, std::vector<Ceiling> ceilings);
    ~Budget() noexcept;
    Budget(Budget&&) noexcept = default;
    Budget& operator=(Budget&& o) noexcept;
    Budget(const Budget&) = delete;
    Budget& operator=(const Budget&) = delete;
    void reset() noexcept;
   private:
    std::shared_ptr<State> ledger_;
    std::uint64_t id_ = 0;
  };

  explicit Ledger(std::vector<Limit> limits, Discover discover = {});
  ~Ledger() noexcept;
  Ledger(const Ledger&) = delete;
  Ledger& operator=(const Ledger&) = delete;
  bool ensure(Resource resource);
  [[nodiscard]] Grant reserve(std::span<const Amount> requests);
  std::optional<Limit> inspect(Resource resource) const noexcept;
  Balance snapshot() const;
  void refresh(const Probe& observe, bool invalidate_pending = false, std::span<const Resource> resources = {});
  void opaque(const Action& fence, const Probe& observe, const Action& operation, std::optional<Resource> target = {});
  void verify(std::span<const Resource> resources = {}) const;

 private:
  std::shared_ptr<State> shared_;
};

}  // namespace tela::admission
