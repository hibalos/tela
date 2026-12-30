#include "serve/task_pool.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>

namespace seppia::serve {
namespace {

constexpr std::size_t k_write_buf_compact_min_bytes = 4096;

}  // namespace

void WriteBuf::advance(std::size_t n) noexcept {
    const std::size_t rem = pending();
    if (n >= rem) {
        data.clear();
        head = 0;
        return;
    }
    head += n;
}

void WriteBuf::compact() noexcept {
    if (head == 0) return;
    if (head >= data.size()) {
        data.clear();
        head = 0;
        return;
    }
    if (head >= k_write_buf_compact_min_bytes && head * 2 >= data.size()) {
        const std::size_t rem = data.size() - head;
        std::memmove(data.data(), data.data() + head, rem);
        data.resize(rem);
        head = 0;
    }
}

void WriteBuf::append(std::string_view src) {
    if (src.empty()) return;
    if (empty()) {
        data.assign(src.data(), src.size());
        head = 0;
        return;
    }
    if (head > 0 && data.size() + src.size() > data.capacity()) {
        const std::size_t rem = data.size() - head;
        std::memmove(data.data(), data.data() + head, rem);
        data.resize(rem);
        head = 0;
    } else {
        compact();
    }
    data.append(src.data(), src.size());
}

void WriteBuf::append_owned(std::string src) {
    if (src.empty()) return;
    if (empty()) {
        data = std::move(src);
        head = 0;
        return;
    }
    append(src);
}

void WriteBuf::append_chunked(std::string_view payload) {
    if (payload.empty()) return;
    char hdr[32];
    const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    if (n > 0) append(std::string_view(hdr, static_cast<std::size_t>(n)));
    append(payload);
    append("\r\n");
}

void WriteBuf::clear_and_trim(std::size_t max_keep_capacity) noexcept {
    data.clear();
    head = 0;
    if (data.capacity() > max_keep_capacity) data.shrink_to_fit();
}

TaskPool::TaskPool(int num_threads, std::string_view label, std::size_t max_pending,
                   ErrorLogFn on_error)
    : label_(label), max_pending_(std::max<std::size_t>(1, max_pending)), on_error_(on_error) {
    const int n = std::max(1, num_threads);
    threads_.reserve(static_cast<std::size_t>(n));
    try {
        for (int i = 0; i < n; ++i) {
            threads_.emplace_back([this] { worker(); });
        }
    } catch (...) {
        stop();
        throw;
    }
    thread_count_.store(static_cast<int>(threads_.size()), std::memory_order_release);
}

TaskPool::~TaskPool() noexcept { stop(); }

uint64_t TaskPool::alloc_id() noexcept {
    return next_id_.fetch_add(1, std::memory_order_relaxed);
}

bool TaskPool::submit(uint64_t id, MoveOnlyTask fn) {
    {
        std::lock_guard lk(mu_);
        if (stopping_ || tasks_.size() >= max_pending_) return false;
        tasks_.emplace_back(id, std::move(fn));
    }
    cv_.notify_one();
    return true;
}

bool TaskPool::submit(MoveOnlyTask fn) { return submit(0, std::move(fn)); }

bool TaskPool::cancel_queued(uint64_t id) noexcept {
    MoveOnlyTask dropped;
    {
        std::lock_guard lk(mu_);
        for (auto it = tasks_.begin(); it != tasks_.end(); ++it) {
            if (it->first == id) {
                dropped = std::move(it->second);
                tasks_.erase(it);
                break;
            }
        }
    }
    const bool removed = static_cast<bool>(dropped);
    dropped.reset();
    return removed;
}

void TaskPool::stop() noexcept {
    std::vector<std::thread> local_threads;
    {
        std::unique_lock lk(stop_mu_);
        if (stopped_) return;
        if (stop_in_progress_) {
            stop_cv_.wait(lk, [&] { return !stop_in_progress_; });
            return;
        }
        stop_in_progress_ = true;
        local_threads.swap(threads_);
    }
    std::deque<std::pair<uint64_t, MoveOnlyTask>> dropped;
    {
        std::lock_guard lk(mu_);
        stopping_ = true;
        dropped.swap(tasks_);
    }
    dropped.clear();
    cv_.notify_all();
    for (std::thread& t : local_threads) {
        if (t.joinable()) t.join();
    }
    thread_count_.store(0, std::memory_order_release);
    {
        std::lock_guard lk(stop_mu_);
        stop_in_progress_ = false;
        stopped_ = true;
    }
    stop_cv_.notify_all();
}

void TaskPool::worker() noexcept {
    for (;;) {
        MoveOnlyTask fn;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [&] { return stopping_ || !tasks_.empty(); });
            if (stopping_) return;
            fn = std::move(tasks_.front().second);
            tasks_.pop_front();
        }
        try {
            if (fn) fn();
        } catch (const std::exception& e) {
            caught_exceptions_.fetch_add(1, std::memory_order_acq_rel);
            if (on_error_ != nullptr) {
                try {
                    on_error_(label_ + " worker error: " + e.what());
                } catch (...) {
                }
            }
        } catch (...) {
            caught_exceptions_.fetch_add(1, std::memory_order_acq_rel);
            if (on_error_ != nullptr) {
                try {
                    on_error_(label_ + " worker error: unknown exception");
                } catch (...) {
                }
            }
        }
    }
}

}  // namespace seppia::serve
