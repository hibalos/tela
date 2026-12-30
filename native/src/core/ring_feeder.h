#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace tela {

struct RingWindow {
  int count = 0;
  int slots = 0;
  int issued = 0;
  int released = 0;

  int slot_of(int piece) const noexcept { return piece % slots; }
  bool can_issue() const noexcept { return issued < count && issued < released + slots; }
  int next_issue() noexcept { return issued++; }
  void check_acquire_range(int piece) const {
    if (piece < 0 || piece >= count)
      throw std::out_of_range("Ring::acquire: no piece " + std::to_string(piece));
  }
  void check_acquired(int piece) const {
    if (piece >= issued)
      throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                             std::to_string(piece - slots) + " to be released");
  }
  void check_release(int piece) const {
    if (piece != released)
      throw std::logic_error("Ring::release: pieces are released in order, expected " + std::to_string(released));
  }
};

class RingFeeder {
 public:
  using UploadFn = std::function<void(int)>;
  using OnErrorFn = std::function<void()>;

  RingFeeder(int count, int slots, UploadFn upload, OnErrorFn on_error = {})
      : count_(count), slots_(slots), upload_(std::move(upload)), on_error_(std::move(on_error)) {
    thread_ = std::thread([this] { loop(); });
  }
  ~RingFeeder() noexcept { stop(); }
  RingFeeder(const RingFeeder&) = delete;
  RingFeeder& operator=(const RingFeeder&) = delete;

  void prefetch() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      active_ = true;
    }
    cv_feeder_.notify_one();
  }

  void wait_issued(int piece) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!active_) {
      active_ = true;
      cv_feeder_.notify_one();
    }
    cv_main_.wait(lock, [&] { return issued_ > piece || error_ != nullptr || stop_; });
    if (error_) std::rethrow_exception(error_);
  }

  void notify_released(int released, bool rethrow_error) {
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lock(mu_);
      released_ = released;
      if (rethrow_error) err = error_;
    }
    cv_feeder_.notify_one();
    if (err) std::rethrow_exception(err);
  }

  void reset() {
    std::exception_ptr err;
    {
      std::unique_lock<std::mutex> lock(mu_);
      if (active_ && released_ < count_ && error_ == nullptr) {
        throw std::logic_error("RingFeeder::reset: previous pass not fully released");
      }
      cv_main_.wait(lock, [&] { return stop_ || !active_ || issued_ >= count_ || error_ != nullptr; });
      err = std::exchange(error_, nullptr);
      active_ = false;
      issued_ = 0;
      released_ = 0;
    }
    if (err) std::rethrow_exception(err);
  }

  void stop() noexcept {
    if (!thread_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_feeder_.notify_all();
    thread_.join();
  }

  bool had_activity() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return issued_ > 0 || active_;
  }

  bool has_error() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return error_ != nullptr;
  }

 private:
  void loop() noexcept {
    for (;;) {
      int piece = -1;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_feeder_.wait(lock, [&] {
          return stop_ || (active_ && error_ == nullptr && issued_ < count_ && issued_ < released_ + slots_);
        });
        if (stop_) return;
        piece = issued_;
      }
      try {
        upload_(piece);
        {
          std::lock_guard<std::mutex> lock(mu_);
          ++issued_;
        }
        cv_main_.notify_all();
      } catch (...) {
        if (on_error_) {
          try {
            on_error_();
          } catch (...) {
          }
        }
        {
          std::lock_guard<std::mutex> lock(mu_);
          error_ = std::current_exception();
        }
        cv_main_.notify_all();
      }
    }
  }

  int count_ = 0;
  int slots_ = 0;
  UploadFn upload_;
  OnErrorFn on_error_;
  mutable std::mutex mu_;
  std::condition_variable cv_feeder_;
  std::condition_variable cv_main_;
  std::thread thread_;
  int issued_ = 0;
  int released_ = 0;
  bool active_ = false;
  bool stop_ = false;
  std::exception_ptr error_;
};

}  // namespace tela
