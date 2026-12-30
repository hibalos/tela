#pragma once

namespace tela::gpu {

inline int& active_pacer_duty_slot() noexcept {
  thread_local int duty = 0;
  return duty;
}

inline int active_pacer_duty() noexcept { return active_pacer_duty_slot(); }

}  // namespace tela::gpu
