#include "core/os.h"

#include <atomic>
#include <cstdio>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <io.h>
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace tela::os {

bool is_tty(int fd) noexcept {
  if (fd < 0) return false;
#ifdef _WIN32
  return ::_isatty(fd) != 0;
#else
  return ::isatty(fd) != 0;
#endif
}

void init_console_utf8() noexcept {
#ifdef _WIN32
  (void)::SetConsoleOutputCP(CP_UTF8);
  (void)::SetConsoleCP(CP_UTF8);
#endif
}

namespace {
std::atomic<PerfNoteSink> g_perf_note_sink{nullptr};
}

void set_perf_note_sink(PerfNoteSink sink) noexcept {
  g_perf_note_sink.store(sink, std::memory_order_release);
}

void emit_perf_note(const char* tag, const char* reason) noexcept {
  if (const PerfNoteSink sink = g_perf_note_sink.load(std::memory_order_acquire)) {
    try {
      sink(tag, reason);
    } catch (...) {
    }
    return;
  }
  std::fprintf(stderr, "[tela:perf] %s: %s\n", tag ? tag : "unknown", reason ? reason : "");
}

}
