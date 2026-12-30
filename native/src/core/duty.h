#pragma once

#include "core/check.h"
#include "core/duty_state.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <optional>
#include <thread>

namespace tela::gpu {

class DutyPacer {
 public:
  using Clock = std::chrono::steady_clock;

  static constexpr int k_min_duty = 10;
  static constexpr int k_max_duty = 100;
  static constexpr double k_min_sleep_ms = 16.0;
  static constexpr double k_max_debt_ms = 2000.0;
  static constexpr double k_max_credit_ms = 64.0;
  static constexpr double k_sleep_chunk_ms = 25.0;

  explicit DutyPacer(int duty, const std::atomic<bool>* stop = nullptr) noexcept
      : duty_(std::clamp(duty, k_min_duty, k_max_duty - 1)), stop_(stop) {}

  int duty() const noexcept { return duty_; }
  double debt_ms() const noexcept { return debt_ms_; }
  bool is_armed() const noexcept { return armed_; }

  void arm() noexcept {
    work_start_ = Clock::now();
    armed_ = true;
  }

  void disarm() noexcept { armed_ = false; }

  template <class SleepFn>
  void pace_elapsed(double busy_ms, SleepFn&& sleep_ms_fn) {
    if (busy_ms > 0.0) {
      debt_ms_ = std::min(debt_ms_ + busy_ms * double(k_max_duty - duty_) / double(duty_), k_max_debt_ms);
    }
    while (debt_ms_ >= k_min_sleep_ms && !stopped()) {
      const double req_ms = std::min(debt_ms_, k_sleep_chunk_ms);
      const double slept_ms = sleep_ms_fn(req_ms);
      debt_ms_ = std::max(debt_ms_ - (slept_ms > 0.0 ? slept_ms : req_ms), -k_max_credit_ms);
    }
  }

  void pace_elapsed(double busy_ms) {
    pace_elapsed(busy_ms, [](double req_ms) {
      const auto t0 = Clock::now();
      std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(req_ms));
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    });
  }

  void pace(cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto now = Clock::now();
    if (armed_) pace_elapsed(std::chrono::duration<double, std::milli>(now - work_start_).count());
    work_start_ = Clock::now();
    armed_ = true;
  }

 private:
  bool stopped() const noexcept { return stop_ && stop_->load(std::memory_order_acquire); }

  int duty_ = k_max_duty - 1;
  double debt_ms_ = 0.0;
  bool armed_ = false;
  Clock::time_point work_start_{};
  const std::atomic<bool>* stop_ = nullptr;
};

inline DutyPacer*& active_pacer_slot() noexcept {
  thread_local DutyPacer* slot = nullptr;
  return slot;
}

inline DutyPacer* active_pacer() noexcept { return active_pacer_slot(); }

inline bool is_paced() noexcept { return active_pacer_slot() != nullptr; }

inline void pace(cudaStream_t stream) {
  if (DutyPacer* p = active_pacer_slot()) p->pace(stream);
}

struct DutyScope {
  std::optional<DutyPacer> pacer;
  DutyPacer* prev = nullptr;
  int prev_duty = 0;
  bool active = false;

  explicit DutyScope(int duty, const std::atomic<bool>* stop = nullptr) noexcept {
    if (duty < DutyPacer::k_max_duty) {
      pacer.emplace(duty, stop);
      prev = active_pacer_slot();
      prev_duty = active_pacer_duty_slot();
      active_pacer_slot() = &*pacer;
      active_pacer_duty_slot() = pacer->duty();
      active = true;
    }
  }

  ~DutyScope() noexcept {
    if (active) {
      active_pacer_slot() = prev;
      active_pacer_duty_slot() = prev_duty;
    }
  }

  DutyScope(const DutyScope&) = delete;
  DutyScope& operator=(const DutyScope&) = delete;
};

struct PaceWindow {
  DutyPacer* pacer = active_pacer_slot();
  bool prev_armed = false;

  PaceWindow() noexcept {
    if (pacer) {
      prev_armed = pacer->is_armed();
      pacer->arm();
    }
  }

  ~PaceWindow() noexcept {
    if (pacer) {
      if (prev_armed) pacer->arm();
      else pacer->disarm();
    }
  }

  PaceWindow(const PaceWindow&) = delete;
  PaceWindow& operator=(const PaceWindow&) = delete;
};

}
