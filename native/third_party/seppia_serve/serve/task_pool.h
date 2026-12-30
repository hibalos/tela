#pragma once

#include <atomic>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::serve {

enum class PumpStatus : uint8_t {
    more = 0,
    eof_clean = 1,
    abort_close = 2,
    wait = 3,
};

struct WriteBuf {
    std::string data;
    std::size_t head = 0;

    std::size_t pending() const noexcept {
        return head < data.size() ? (data.size() - head) : 0u;
    }
    bool empty() const noexcept { return head >= data.size(); }
    std::span<const std::byte> readable() const noexcept {
        return {reinterpret_cast<const std::byte*>(data.data() + head), pending()};
    }
    std::size_t capacity() const noexcept { return data.capacity(); }

    void advance(std::size_t n) noexcept;
    void compact() noexcept;
    void append(std::string_view src);
    void append_owned(std::string src);
    void append_chunked(std::string_view payload);
    void clear_and_trim(std::size_t max_keep_capacity) noexcept;
};

class MoveOnlyTask {
  public:
    MoveOnlyTask() noexcept = default;
    MoveOnlyTask(std::nullptr_t) noexcept {}

    template <class Fn>
        requires(!std::same_as<std::decay_t<Fn>, MoveOnlyTask> && std::invocable<std::decay_t<Fn>&>)
    MoveOnlyTask(Fn&& fn)
        : impl_(std::make_unique<Callable<std::decay_t<Fn>>>(std::forward<Fn>(fn))) {}

    MoveOnlyTask(MoveOnlyTask&&) noexcept = default;
    MoveOnlyTask& operator=(MoveOnlyTask&&) noexcept = default;
    MoveOnlyTask(const MoveOnlyTask&) = delete;
    MoveOnlyTask& operator=(const MoveOnlyTask&) = delete;

    explicit operator bool() const noexcept { return impl_ != nullptr; }
    void operator()() {
        if (impl_) impl_->run();
    }
    void reset() noexcept { impl_.reset(); }

  private:
    struct Node {
        virtual ~Node() = default;
        virtual void run() = 0;
    };

    template <class Fn>
    struct Callable final : Node {
        Fn fn;
        explicit Callable(Fn&& f) : fn(std::move(f)) {}
        explicit Callable(const Fn& f) : fn(f) {}
        void run() override { fn(); }
    };

    std::unique_ptr<Node> impl_;
};

class TaskPool {
  public:
    using ErrorLogFn = void (*)(std::string_view) noexcept;

    TaskPool(int num_threads, std::string_view label,
             std::size_t max_pending = std::numeric_limits<std::size_t>::max(),
             ErrorLogFn on_error = nullptr);
    ~TaskPool() noexcept;

    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    uint64_t alloc_id() noexcept;
    bool submit(uint64_t id, MoveOnlyTask fn);
    bool submit(MoveOnlyTask fn);
    bool cancel_queued(uint64_t id) noexcept;
    void stop() noexcept;

    int thread_count() const noexcept { return thread_count_.load(std::memory_order_acquire); }
    uint64_t caught_exceptions() const noexcept {  // dead-wiring-ok: test-hook
        return caught_exceptions_.load(std::memory_order_acquire);
    }

  private:
    void worker() noexcept;

    const std::string label_;
    const std::size_t max_pending_;
    const ErrorLogFn on_error_ = nullptr;
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint64_t> caught_exceptions_{0};
    std::atomic<int> thread_count_{0};
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_in_progress_ = false;
    bool stopped_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, MoveOnlyTask>> tasks_;
    bool stopping_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace seppia::serve
