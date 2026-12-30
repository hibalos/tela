#pragma once

#include <atomic>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace tela {

template <class Fn>
class ScopeGuard {
 public:
  explicit ScopeGuard(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>) : fn_(std::move(fn)) {}
  ~ScopeGuard() noexcept {
    if (!active_) return;
    try {
      fn_();
    } catch (...) {}
  }
  ScopeGuard(const ScopeGuard&) = delete;
  ScopeGuard& operator=(const ScopeGuard&) = delete;
  void dismiss() noexcept { active_ = false; }

 private:
  Fn fn_;
  bool active_ = true;
};
template <class Fn>
ScopeGuard(Fn) -> ScopeGuard<Fn>;

inline void throw_if_cancelled(const std::atomic<bool>* flag) {
  if (flag && flag->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
}

}  // namespace tela

#define TELA_CHECK(cond, msg)                  \
  do {                                         \
    if (!(cond)) throw std::runtime_error(msg); \
  } while (0)
