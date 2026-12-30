#include "core/log.h"

#include "core/scope_guard.h"

#include <cstdio>
#include <mutex>
#include <string>
#include <utility>

namespace tela {
namespace {

std::mutex g_log_mu;
std::mutex g_stderr_mu;
ScopedLogSink* g_head = nullptr;
thread_local int g_log_depth = 0;

void write_default(LogLevel level, std::string_view tag, std::string_view message) {
  std::string line;
  switch (level) {
    case LogLevel::info:
      line.assign(tag);
      if (!message.empty()) {
        line += ' ';
        line.append(message);
      }
      break;
    case LogLevel::notice:
      line.assign(message);
      break;
    case LogLevel::warn:
      line = "tela: warning: ";
      if (!tag.empty()) {
        line.append(tag);
        line += ": ";
      }
      line.append(message);
      break;
  }
  if (line.empty() || line.back() != '\n') line += '\n';
  write_stderr_locked(line);
}

}

ScopedLogSink::ScopedLogSink(LogSinkFn fn) : fn_(std::move(fn)) {
  if (!fn_) return;
  std::lock_guard<std::mutex> lk(g_log_mu);
  next_ = g_head;
  if (g_head) g_head->prev_ = this;
  g_head = this;
  active_ = true;
}

ScopedLogSink::~ScopedLogSink() noexcept {
  std::unique_lock<std::mutex> lk(g_log_mu);
  if (!active_) return;
  active_ = false;
  if (prev_) prev_->next_ = next_;
  else g_head = next_;
  if (next_) next_->prev_ = prev_;
  prev_ = next_ = nullptr;
  cv_.wait(lk, [this] { return in_flight_ == 0; });
}

void write_stderr_locked(std::string_view bytes) {
  if (bytes.empty()) return;
  std::lock_guard<std::mutex> lk(g_stderr_mu);
  (void)std::fwrite(bytes.data(), 1, bytes.size(), stderr);
  (void)std::fflush(stderr);
}

void ScopedLogSink::dispatch(LogLevel level, std::string_view tag, std::string_view message) {
  if (g_log_depth > 0) {
    write_default(level, tag, message);
    return;
  }
  ScopedLogSink* target = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_log_mu);
    target = g_head;
    if (target) ++target->in_flight_;
  }
  if (!target) {
    write_default(level, tag, message);
    return;
  }
  const ScopeGuard inflight{[target] {
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (--target->in_flight_ == 0 && !target->active_) target->cv_.notify_all();
  }};
  const ScopeGuard depth{[&] { --g_log_depth; }};
  ++g_log_depth;
  target->fn_(level, tag, message);
}

void log(std::string_view word, std::string_view fields) { ScopedLogSink::dispatch(LogLevel::info, word, fields); }
void notice(std::string_view text) { ScopedLogSink::dispatch(LogLevel::notice, {}, text); }
void warn(std::string_view tag, std::string_view message) { ScopedLogSink::dispatch(LogLevel::warn, tag, message); }

}
