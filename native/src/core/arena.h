#pragma once

#include "core/admission.h"

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace tela {

struct Slot {
  std::size_t bytes = 0;
  int first = 0, last = 0;
  std::size_t align_bytes = 0;
};

struct Placement {
  std::vector<std::size_t> offsets;
  std::size_t peak = 0;
};

namespace arena {

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256);

}

class Arena {
 public:
  Arena() = default;
  ~Arena() noexcept;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)),
        capacity_(std::exchange(other.capacity_, 0)),
        device_(std::exchange(other.device_, -1)),
        grant_(std::move(other.grant_)) {}
  Arena& operator=(Arena&& other) noexcept {
    if (this != &other) {
      release();
      base_ = std::exchange(other.base_, nullptr);
      capacity_ = std::exchange(other.capacity_, 0);
      device_ = std::exchange(other.device_, -1);
      grant_ = std::move(other.grant_);
    }
    return *this;
  }

  void resize(std::size_t bytes);
  bool try_resize(std::size_t bytes);
  void release() noexcept;
  std::byte* at(std::size_t offset) const noexcept { return base_ + offset; }
  std::size_t capacity() const noexcept { return capacity_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
  int device_ = -1;
  admission::Ledger::Grant grant_;
};

}
