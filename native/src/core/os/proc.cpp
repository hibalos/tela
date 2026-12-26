#include "core/os.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <shellapi.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <poll.h>
#  include <spawn.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

#ifndef _WIN32
bool make_cloexec_pipe(int fds[2]) noexcept {
#if defined(__linux__)
  return ::pipe2(fds, O_CLOEXEC) == 0;
#else
  if (::pipe(fds) != 0) return false;
  if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    fds[0] = fds[1] = -1;
    return false;
  }
  return true;
#endif
}

void ignore_sigpipe_once() noexcept {
  static std::once_flag once;
  std::call_once(once, [] { std::signal(SIGPIPE, SIG_IGN); });
}
#else
std::wstring utf8_to_wide(std::string_view s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("os: MultiByteToWideChar failed");
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

std::string wide_to_utf8(std::wstring_view s) {
  if (s.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) throw std::runtime_error("os: WideCharToMultiByte failed");
  std::string out(static_cast<std::size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n, nullptr, nullptr);
  return out;
}

std::wstring win_env_wide(const wchar_t* name) {
  DWORD cap = GetEnvironmentVariableW(name, nullptr, 0);
  while (cap > 0) {
    std::wstring out(static_cast<std::size_t>(cap), L'\0');
    const DWORD got = GetEnvironmentVariableW(name, out.data(), cap);
    if (got == 0) return {};
    if (got < cap) {
      out.resize(got);
      return out;
    }
    cap = got;
  }
  return {};
}

std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (std::size_t i = 0; i < arg.size();) {
    std::size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
    if (i == arg.size()) {
      out.append(slashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(slashes, L'\\');
      out.push_back(arg[i]);
    }
    ++i;
  }
  out.push_back(L'"');
  return out;
}
#endif

}

struct Process::StderrState {
  mutable std::mutex mu;
  std::string tail;
  std::thread drainer;

  void append(const char* data, std::size_t len) noexcept {
    if (len == 0) return;
    try {
      std::lock_guard<std::mutex> lk(mu);
      tail.append(data, len);
      constexpr std::size_t k_trim_trigger = Process::k_max_stderr_bytes * 2;
      if (tail.size() > k_trim_trigger) {
        tail.erase(0, tail.size() - Process::k_max_stderr_bytes);
      }
    } catch (...) {
    }
  }

  static void settle(std::shared_ptr<StderrState>& err, bool reaped) noexcept {
    if (!err || !err->drainer.joinable()) return;
    if (reaped) err->drainer.join();
    else {
      err->drainer.detach();
      err.reset();
    }
  }
};

Process::Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr,
                 bool capture_stderr) {
  if (args.empty()) throw std::invalid_argument("os::Process: empty args");
  if (merge_stderr && capture_stderr)
    throw std::invalid_argument("os::Process: merge_stderr and capture_stderr are mutually exclusive");
  name_ = args[0];
#ifdef _WIN32
  constexpr DWORD k_win_pipe_buf_bytes = DWORD(1) << 20;
  std::wstring cmdline;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(args[i]));
  }
  HANDLE in_rd = nullptr, in_wr = nullptr, out_rd = nullptr, out_wr = nullptr, err_rd = nullptr, err_wr = nullptr;
  auto close_all = [&]() noexcept {
    for (HANDLE h : {in_rd, in_wr, out_rd, out_wr, err_rd, err_wr})
      if (h) CloseHandle(h);
  };
  PROCESS_INFORMATION pi{};
  {
    static std::mutex win_spawn_mu;
    std::lock_guard<std::mutex> spawn_lk(win_spawn_mu);
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    if (pipe_stdin) {
      if (!CreatePipe(&in_rd, &in_wr, &sa, k_win_pipe_buf_bytes))
        throw std::runtime_error(name_ + ": CreatePipe(stdin) failed");
      SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
    }
    if (pipe_stdout) {
      if (!CreatePipe(&out_rd, &out_wr, &sa, k_win_pipe_buf_bytes)) {
        close_all();
        throw std::runtime_error(name_ + ": CreatePipe(stdout) failed");
      }
      SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
    }
    if (capture_stderr) {
      if (!CreatePipe(&err_rd, &err_wr, &sa, k_win_pipe_buf_bytes)) {
        close_all();
        throw std::runtime_error(name_ + ": CreatePipe(stderr) failed");
      }
      SetHandleInformation(err_rd, HANDLE_FLAG_INHERIT, 0);
    }

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si.StartupInfo);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = pipe_stdin ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
    si.StartupInfo.hStdOutput = pipe_stdout ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
    si.StartupInfo.hStdError = capture_stderr ? err_wr
                                              : ((pipe_stdout && merge_stderr) ? out_wr : GetStdHandle(STD_ERROR_HANDLE));

    std::vector<HANDLE> inherit_handles;
    auto add_handle = [&](HANDLE h) {
      if (!h || h == INVALID_HANDLE_VALUE) return;
      DWORD flags = 0;
      if (!GetHandleInformation(h, &flags) || (flags & HANDLE_FLAG_INHERIT) == 0) return;
      if (std::find(inherit_handles.begin(), inherit_handles.end(), h) == inherit_handles.end())
        inherit_handles.push_back(h);
    };
    add_handle(si.StartupInfo.hStdInput);
    add_handle(si.StartupInfo.hStdOutput);
    add_handle(si.StartupInfo.hStdError);

    std::vector<std::byte> attr_buf;
    struct AttrGuard {
      LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
      ~AttrGuard() noexcept {
        if (list) DeleteProcThreadAttributeList(list);
      }
    } attr_guard;

    DWORD create_flags = 0;
    BOOL inherit = FALSE;
    if (!inherit_handles.empty()) {
      SIZE_T attr_size = 0;
      InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
      attr_buf.resize(attr_size);
      auto* attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
      if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
        const DWORD err = GetLastError();
        close_all();
        throw std::runtime_error(name_ + ": InitializeProcThreadAttributeList failed (win32 error " +
                                 std::to_string(err) + ")");
      }
      attr_guard.list = attr_list;
      if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit_handles.data(),
                                     inherit_handles.size() * sizeof(HANDLE), nullptr, nullptr)) {
        const DWORD err = GetLastError();
        close_all();
        throw std::runtime_error(name_ + ": UpdateProcThreadAttribute failed (win32 error " + std::to_string(err) +
                                 ")");
      }
      si.StartupInfo.cb = sizeof(si);
      si.lpAttributeList = attr_list;
      create_flags |= EXTENDED_STARTUPINFO_PRESENT;
      inherit = TRUE;
    }

    const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, inherit, create_flags, nullptr, nullptr,
                                   &si.StartupInfo, &pi);
    if (in_rd) CloseHandle(in_rd), in_rd = nullptr;
    if (out_wr) CloseHandle(out_wr), out_wr = nullptr;
    if (err_wr) CloseHandle(err_wr), err_wr = nullptr;
    if (!ok) {
      const DWORD err = GetLastError();
      close_all();
      throw std::runtime_error(name_ + ": CreateProcessW failed (win32 error " + std::to_string(err) + ")");
    }
  }
  CloseHandle(pi.hThread);
  process_ = pi.hProcess;
  in_ = in_wr;
  out_ = out_rd;
  if (capture_stderr) {
    struct ErrRollback {
      Process* self;
      HANDLE& rd;
      bool armed = true;
      ~ErrRollback() noexcept {
        if (!armed) return;
        if (rd) CloseHandle(rd), rd = nullptr;
        self->terminate();
      }
    } rollback{this, err_rd, true};
    err_ = std::make_shared<StderrState>();
    std::shared_ptr<StderrState> st = err_;
    HANDLE rd = err_rd;
    err_->drainer = std::thread([st = std::move(st), rd]() noexcept {
      char buf[4096];
      for (;;) {
        DWORD got = 0;
        const BOOL ok = ReadFile(rd, buf, sizeof(buf), &got, nullptr);
        if (got > 0) st->append(buf, static_cast<std::size_t>(got));
        if (!ok || got == 0) break;
      }
      CloseHandle(rd);
    });
    err_rd = nullptr;
    rollback.armed = false;
  }
#else
  int in[2] = {-1, -1}, out[2] = {-1, -1}, err[2] = {-1, -1};
  auto close_pipes = [&]() noexcept {
    for (int fd : {in[0], in[1], out[0], out[1], err[0], err[1]})
      if (fd >= 0) ::close(fd);
  };
  if ((pipe_stdin && !make_cloexec_pipe(in)) || (pipe_stdout && !make_cloexec_pipe(out)) ||
      (capture_stderr && !make_cloexec_pipe(err))) {
    close_pipes();
    throw std::runtime_error(name_ + ": pipe failed");
  }
  std::vector<char*> c_args;
  c_args.reserve(args.size() + 1);
  for (const std::string& a : args) c_args.push_back(const_cast<char*>(a.c_str()));
  c_args.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawn_file_actions_init failed");
  }
  if (pipe_stdin) {
    posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO);
    if (in[0] != STDIN_FILENO) posix_spawn_file_actions_addclose(&actions, in[0]);
    if (in[1] != STDIN_FILENO) posix_spawn_file_actions_addclose(&actions, in[1]);
  }
  if (pipe_stdout) {
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    if (merge_stderr) posix_spawn_file_actions_adddup2(&actions, out[1], STDERR_FILENO);
    if (out[0] != STDOUT_FILENO && (!merge_stderr || out[0] != STDERR_FILENO))
      posix_spawn_file_actions_addclose(&actions, out[0]);
    if (out[1] != STDOUT_FILENO && (!merge_stderr || out[1] != STDERR_FILENO))
      posix_spawn_file_actions_addclose(&actions, out[1]);
  }
  if (capture_stderr) {
    posix_spawn_file_actions_adddup2(&actions, err[1], STDERR_FILENO);
    if (err[0] != STDERR_FILENO) posix_spawn_file_actions_addclose(&actions, err[0]);
    if (err[1] != STDERR_FILENO) posix_spawn_file_actions_addclose(&actions, err[1]);
  }
  pid_t child = -1;
  const int rc = ::posix_spawnp(&child, c_args[0], &actions, nullptr, c_args.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (rc != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawnp failed: " + std::string(std::strerror(rc)));
  }
  pid_ = static_cast<std::int64_t>(child);
  if (pipe_stdin) {
    ::close(in[0]);
    in_ = in[1];
    ignore_sigpipe_once();
  }
  if (pipe_stdout) {
    ::close(out[1]);
    out_ = out[0];
  }
  if (capture_stderr) {
    ::close(err[1]);
    struct ErrRollback {
      Process* self;
      int& fd;
      bool armed = true;
      ~ErrRollback() noexcept {
        if (!armed) return;
        if (fd >= 0) ::close(fd), fd = -1;
        self->terminate();
      }
    } rollback{this, err[0], true};
    err_ = std::make_shared<StderrState>();
    std::shared_ptr<StderrState> st = err_;
    const int err_fd = err[0];
    err_->drainer = std::thread([st = std::move(st), err_fd]() noexcept {
      char buf[4096];
      for (;;) {
        const ssize_t n = ::read(err_fd, buf, sizeof(buf));
        if (n > 0) st->append(buf, static_cast<std::size_t>(n));
        else if (n < 0 && errno == EINTR) continue;
        else break;
      }
      ::close(err_fd);
    });
    err[0] = -1;
    rollback.armed = false;
  }
#endif
}

Process::Process() noexcept = default;

Process::Process(Process&& other) noexcept
    : name_(std::move(other.name_)),
#ifdef _WIN32
      process_(std::exchange(other.process_, nullptr)),
      in_(std::exchange(other.in_, nullptr)),
      out_(std::exchange(other.out_, nullptr)),
#else
      pid_(std::exchange(other.pid_, 0)),
      in_(std::exchange(other.in_, -1)),
      out_(std::exchange(other.out_, -1)),
#endif
      err_(std::move(other.err_)) {}

Process& Process::operator=(Process&& other) noexcept {
  if (this != &other) {
    terminate();
    name_ = std::move(other.name_);
#ifdef _WIN32
    process_ = std::exchange(other.process_, nullptr);
    in_ = std::exchange(other.in_, nullptr);
    out_ = std::exchange(other.out_, nullptr);
#else
    pid_ = std::exchange(other.pid_, 0);
    in_ = std::exchange(other.in_, -1);
    out_ = std::exchange(other.out_, -1);
#endif
    err_ = std::move(other.err_);
  }
  return *this;
}

Process::~Process() noexcept { terminate(); }

void Process::terminate() noexcept {
  close_stdin();
  bool reaped = true;
#ifdef _WIN32
  if (out_) {
    CloseHandle(static_cast<HANDLE>(out_));
    out_ = nullptr;
  }
  if (process_) {
    HANDLE h = static_cast<HANDLE>(process_);
    if (WaitForSingleObject(h, 0) != WAIT_OBJECT_0) {
      if (!TerminateProcess(h, 1) && WaitForSingleObject(h, 0) != WAIT_OBJECT_0) reaped = false;
      else (void)WaitForSingleObject(h, INFINITE);
    }
    CloseHandle(h);
    process_ = nullptr;
  }
#else
  if (out_ >= 0) {
    ::close(out_);
    out_ = -1;
  }
  if (pid_ > 0) {
    const pid_t child = static_cast<pid_t>(pid_);
    int status = 0;
    pid_t rc = ::waitpid(child, &status, WNOHANG);
    if (rc == 0) {
      (void)::kill(child, SIGTERM);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
      while (rc == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        rc = ::waitpid(child, &status, WNOHANG);
        if (rc < 0 && errno == EINTR) rc = 0;
      }
      if (rc == 0) {
        if (::kill(child, SIGKILL) != 0 && errno != ESRCH) reaped = false;
        else {
          do {
            rc = ::waitpid(child, &status, 0);
          } while (rc < 0 && errno == EINTR);
        }
      }
    }
    pid_ = 0;
  }
#endif
  StderrState::settle(err_, reaped);
}

std::string Process::stderr_tail() const {
  if (!err_) return {};
  std::lock_guard<std::mutex> lk(err_->mu);
  if (err_->tail.size() <= k_max_stderr_bytes) return err_->tail;
  return err_->tail.substr(err_->tail.size() - k_max_stderr_bytes);
}

void Process::write_all(const void* data, std::size_t bytes, const std::atomic<bool>* cancel) const {
  if (bytes == 0) return;
  if (!data) throw std::invalid_argument(name_ + ": null write buffer");
  constexpr std::size_t k_write_chunk = std::size_t(1) << 20;
  const auto* p = static_cast<const std::uint8_t*>(data);
#ifdef _WIN32
  if (!in_) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error(name_ + ": cancelled");
    const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - sent, k_write_chunk));
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(in_), p + sent, chunk, &wrote, nullptr) || wrote == 0) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE || err == ERROR_NO_DATA)
        throw std::runtime_error(name_ + " stopped reading its input (broken pipe)");
      throw std::runtime_error(name_ + ": WriteFile failed (win32 error " + std::to_string(err) + ")");
    }
    sent += wrote;
  }
#else
  if (in_ < 0) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error(name_ + ": cancelled");
    if (cancel) {
      pollfd pfd{in_, POLLOUT, 0};
      const int prc = ::poll(&pfd, 1, 20);
      if (prc == 0 || (prc < 0 && errno == EINTR)) continue;
      if (prc < 0) throw std::runtime_error(name_ + ": poll(stdin) failed");
      if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
        throw std::runtime_error(name_ + " stopped reading its input");
    }
    const std::size_t chunk = std::min<std::size_t>(bytes - sent, k_write_chunk);
    const ssize_t n = ::write(in_, p + sent, chunk);
    if (n > 0) sent += static_cast<std::size_t>(n);
    else if (n < 0 && errno == EINTR) continue;
    else throw std::runtime_error(name_ + " stopped reading its input");
  }
#endif
}

bool Process::read_exact(void* dst, std::size_t bytes, const std::atomic<bool>* cancel) const {
  if (bytes == 0) return true;
  if (!dst) throw std::invalid_argument(name_ + ": null read buffer");
  constexpr std::size_t k_read_chunk = std::size_t(64) << 20;
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t got_total = 0;
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  while (got_total < bytes) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error(name_ + ": cancelled");
    if (cancel) {
      DWORD avail = 0;
      if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &avail, nullptr)) {
        const DWORD err = GetLastError();
        if (err == ERROR_BROKEN_PIPE) {
          if (got_total == 0) return false;
          throw std::runtime_error(name_ + ": truncated stdout stream (read " + std::to_string(got_total) + " of " +
                                   std::to_string(bytes) + " bytes)");
        }
        throw std::runtime_error(name_ + ": PeekNamedPipe failed (win32 error " + std::to_string(err) + ")");
      }
      if (avail == 0) {
        Sleep(5);
        continue;
      }
    }
    const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - got_total, k_read_chunk));
    DWORD got = 0;
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), p + got_total, chunk, &got, nullptr);
    if (got > 0) got_total += static_cast<std::size_t>(got);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) {
        if (got_total == bytes) return true;
        if (got_total == 0) return false;
        throw std::runtime_error(name_ + ": truncated stdout stream (read " + std::to_string(got_total) + " of " +
                                 std::to_string(bytes) + " bytes)");
      }
      throw std::runtime_error(name_ + ": ReadFile failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) {
      if (got_total == 0) return false;
      throw std::runtime_error(name_ + ": truncated stdout stream (read " + std::to_string(got_total) + " of " +
                               std::to_string(bytes) + " bytes)");
    }
  }
  return true;
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  while (got_total < bytes) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error(name_ + ": cancelled");
    if (cancel) {
      pollfd pfd{out_, POLLIN, 0};
      const int prc = ::poll(&pfd, 1, 20);
      if (prc == 0 || (prc < 0 && errno == EINTR)) continue;
      if (prc < 0) throw std::runtime_error(name_ + ": poll(stdout) failed");
    }
    const std::size_t chunk = std::min<std::size_t>(bytes - got_total, k_read_chunk);
    const ssize_t n = ::read(out_, p + got_total, chunk);
    if (n > 0) {
      got_total += static_cast<std::size_t>(n);
      continue;
    }
    if (n == 0) {
      if (got_total == 0) return false;
      throw std::runtime_error(name_ + ": truncated stdout stream (read " + std::to_string(got_total) + " of " +
                               std::to_string(bytes) + " bytes)");
    }
    if (errno == EINTR) continue;
    throw std::runtime_error(name_ + ": stdout read failed: " + std::string(std::strerror(errno)));
  }
  return true;
#endif
}

void Process::close_stdin() noexcept {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_)), in_ = nullptr;
#else
  if (in_ >= 0) ::close(in_), in_ = -1;
#endif
}

std::vector<std::uint8_t> Process::read_all(int timeout_ms) const {
  if (timeout_ms < 0) throw std::invalid_argument(name_ + ": negative read timeout");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  const auto remaining_ms = [&] {
    if (timeout_ms == 0) return -1;
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count();
    if (left > 0) return static_cast<int>(left);
#ifdef _WIN32
    if (process_ && !TerminateProcess(static_cast<HANDLE>(process_), 1) &&
        WaitForSingleObject(static_cast<HANDLE>(process_), 0) != WAIT_OBJECT_0)
      throw std::runtime_error(name_ + ": timed out; TerminateProcess failed");
#else
    if (pid_ > 0 && ::kill(static_cast<pid_t>(pid_), SIGKILL) != 0 && errno != ESRCH)
      throw std::runtime_error(name_ + ": timed out; kill failed");
#endif
    throw std::runtime_error(name_ + ": stdout read timed out after " + std::to_string(timeout_ms) + " ms");
  };
  std::vector<std::uint8_t> out;
  std::vector<std::uint8_t> chunk(1 << 16);
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    DWORD available = static_cast<DWORD>(chunk.size());
    if (timeout_ms > 0) {
      const int left_ms = remaining_ms();
      if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &available, nullptr)) {
        if (GetLastError() == ERROR_BROKEN_PIPE) break;
        throw std::runtime_error(name_ + ": PeekNamedPipe failed");
      }
      if (available == 0) {
        const DWORD wait_ms = static_cast<DWORD>(std::min(left_ms, 10));
        if (WaitForSingleObject(static_cast<HANDLE>(process_), wait_ms) == WAIT_OBJECT_0) {
          if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &available, nullptr)) {
            if (GetLastError() == ERROR_BROKEN_PIPE) break;
            throw std::runtime_error(name_ + ": PeekNamedPipe failed");
          }
          if (available == 0) Sleep(wait_ms);
        }
        continue;
      }
    }
    DWORD got = 0;
    const DWORD to_read = std::min<DWORD>(available, static_cast<DWORD>(chunk.size()));
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), chunk.data(), to_read, &got, nullptr);
    if (got > 0) out.insert(out.end(), chunk.data(), chunk.data() + got);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      throw std::runtime_error("reading " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) break;
  }
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    if (timeout_ms > 0) {
      pollfd fd{out_, POLLIN, 0};
      const int rc = ::poll(&fd, 1, remaining_ms());
      if (rc == 0 || (rc < 0 && errno == EINTR)) continue;
      if (rc < 0) throw std::runtime_error(name_ + ": poll failed");
    }
    const ssize_t n = ::read(out_, chunk.data(), chunk.size());
    if (n == 0) break;
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("reading " + name_ + " failed");
    }
    out.insert(out.end(), chunk.data(), chunk.data() + n);
  }
#endif
  return out;
}

int Process::finish(int timeout_ms, const std::atomic<bool>* cancel) {
  if (timeout_ms < 0) throw std::invalid_argument(name_ + ": negative finish timeout");
  close_stdin();
#ifdef _WIN32
  if (!process_) {
    StderrState::settle(err_, true);
    return -1;
  }
  const auto deadline = timeout_ms > 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                                       : std::chrono::steady_clock::time_point{};
  DWORD wait = WAIT_OBJECT_0;
  bool cancelled = false;
  if (!cancel) {
    wait = WaitForSingleObject(static_cast<HANDLE>(process_),
                               timeout_ms > 0 ? static_cast<DWORD>(timeout_ms) : INFINITE);
  } else {
    for (;;) {
      if (cancel->load(std::memory_order_acquire)) {
        cancelled = true;
        wait = WAIT_TIMEOUT;
        break;
      }
      DWORD slice_ms = 20;
      if (timeout_ms > 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now())
                              .count();
        if (left <= 0) {
          wait = WAIT_TIMEOUT;
          break;
        }
        slice_ms = static_cast<DWORD>(std::min<long long>(left, 20));
      }
      wait = WaitForSingleObject(static_cast<HANDLE>(process_), slice_ms);
      if (wait != WAIT_TIMEOUT) break;
    }
  }
  const bool timed_out = !cancelled && wait == WAIT_TIMEOUT;
  bool term_failed = false;
  if (wait != WAIT_OBJECT_0) {
    if (!TerminateProcess(static_cast<HANDLE>(process_), 1) &&
        WaitForSingleObject(static_cast<HANDLE>(process_), 0) != WAIT_OBJECT_0) {
      term_failed = true;
    } else {
      WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
    }
  }
  DWORD code = 1;
  if (!term_failed) GetExitCodeProcess(static_cast<HANDLE>(process_), &code);
  CloseHandle(static_cast<HANDLE>(process_));
  process_ = nullptr;
  if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
  StderrState::settle(err_, !term_failed);
  if (term_failed) throw std::runtime_error(name_ + ": TerminateProcess failed while waiting for exit");
  if (cancelled) return -1;
  if (wait == WAIT_FAILED) throw std::runtime_error(name_ + ": waiting for exit failed");
  if (timed_out) throw std::runtime_error(name_ + ": exit timed out after " + std::to_string(timeout_ms) + " ms");
  return static_cast<int>(code);
#else
  if (pid_ <= 0) {
    StderrState::settle(err_, true);
    return -1;
  }
  int status = 0;
  pid_t rc = -1;
  bool timed_out = false;
  bool cancelled = false;
  const bool poll = timeout_ms > 0 || cancel != nullptr;
  const auto deadline = timeout_ms > 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                                       : std::chrono::steady_clock::time_point{};
  auto kill_and_reap = [&] {
    if (::kill(static_cast<pid_t>(pid_), SIGKILL) != 0 && errno != ESRCH) {
      pid_ = 0;
      if (out_ >= 0) ::close(out_), out_ = -1;
      StderrState::settle(err_, false);
      throw std::runtime_error(name_ + ": kill failed while waiting for exit");
    }
    do {
      rc = ::waitpid(static_cast<pid_t>(pid_), &status, 0);
    } while (rc < 0 && errno == EINTR);
  };
  for (;;) {
    if (cancel && cancel->load(std::memory_order_acquire)) {
      cancelled = true;
      kill_and_reap();
      break;
    }
    rc = ::waitpid(static_cast<pid_t>(pid_), &status, poll ? WNOHANG : 0);
    if (rc < 0 && errno == EINTR) continue;
    if (rc != 0) break;
    if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
      timed_out = true;
      kill_and_reap();
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  pid_ = 0;
  if (out_ >= 0) ::close(out_), out_ = -1;
  if (err_ && err_->drainer.joinable()) err_->drainer.join();
  if (cancelled) return -1;
  if (timed_out) throw std::runtime_error(name_ + ": exit timed out after " + std::to_string(timeout_ms) + " ms");
  if (rc < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

const char* cuda_driver_library_name() noexcept {
#ifdef _WIN32
  return "nvcuda.dll";
#else
  return "libcuda.so.1";
#endif
}

bool has_cuda_driver() noexcept {
  // Win32 CUDA 13.4 cudart64_13 crashes on runtime queries when nvcuda.dll is absent.
  static const bool present = load_library(cuda_driver_library_name()) != nullptr;
  return present;
}

void* load_nvml_library() noexcept {
#ifdef _WIN32
  if (HMODULE lib = LoadLibraryW(L"nvml.dll")) return static_cast<void*>(lib);
  try {
    const std::wstring pf = win_env_wide(L"ProgramFiles");
    if (!pf.empty()) {
      const std::wstring path = pf + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      return static_cast<void*>(LoadLibraryW(path.c_str()));
    }
  } catch (...) {}
  return nullptr;
#else
  if (void* lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL)) return lib;
  return ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* load_library(const char* name) noexcept {
  if (!name || !*name) return nullptr;
#ifdef _WIN32
  try {
    return static_cast<void*>(LoadLibraryW(utf8_to_wide(name).c_str()));
  } catch (...) {
    return nullptr;
  }
#else
  return ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* load_symbol(void* lib, const char* name) noexcept {
  if (!lib || !name || !*name) return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return ::dlsym(lib, name);
#endif
}

std::string system_acp_to_utf8(std::string_view raw) noexcept {
#ifdef _WIN32
  if (raw.empty() || raw.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) return {};
  try {
    // Win32 UTF-8 manifest overrides GetACP()/CP_ACP to 65001; query the OS system default ACP directly.
    DWORD acp = 0;
    if (GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE | LOCALE_RETURN_NUMBER,
                        reinterpret_cast<LPWSTR>(&acp), static_cast<int>(sizeof(acp) / sizeof(wchar_t))) == 0 ||
        acp == 0 || acp == CP_UTF8) {
      return {};
    }
    const UINT cp = static_cast<UINT>(acp);
    const int wn =
        MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    if (wn <= 0) return {};
    std::wstring wide(static_cast<std::size_t>(wn), L'\0');
    if (MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, raw.data(), static_cast<int>(raw.size()), wide.data(), wn) <= 0)
      return {};
    const int un =
        WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), wn, nullptr, 0, nullptr, nullptr);
    if (un <= 0) return {};
    std::string out(static_cast<std::size_t>(un), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), wn, out.data(), un, nullptr, nullptr) <= 0)
      return {};
    return out;
  } catch (...) {
    return {};
  }
#else
  (void)raw;
  return {};
#endif
}

std::vector<std::string> command_line_args(int argc, char** argv) {
#ifdef _WIN32
  const LPCWSTR cmd = GetCommandLineW();
  if (cmd && *cmd) {
    int wargc = 0;
    struct ArgvGuard {
      LPWSTR* ptr = nullptr;
      ~ArgvGuard() noexcept {
        if (ptr) LocalFree(ptr);
      }
    } guard{CommandLineToArgvW(cmd, &wargc)};
    if (guard.ptr && wargc > 0) {
      std::vector<std::string> out;
      out.reserve(static_cast<std::size_t>(wargc));
      for (int i = 0; i < wargc; ++i) out.push_back(wide_to_utf8(guard.ptr[i]));
      return out;
    }
  }
#endif
  std::vector<std::string> out;
  if (argc > 0 && argv) {
    out.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i] ? argv[i] : "");
  }
  return out;
}

fs::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#else
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return (!ec && !exe.empty()) ? exe.parent_path() : fs::path{};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
  if (const std::wstring p = win_env_wide(L"USERPROFILE"); !p.empty()) return fs::path(p);
  const std::wstring drive = win_env_wide(L"HOMEDRIVE");
  const std::wstring path = win_env_wide(L"HOMEPATH");
  if (!drive.empty() && !path.empty()) return fs::path(drive + path);
  return {};
#else
  const std::string p = env_var("HOME");
  return p.empty() ? fs::path{} : fs::path(p);
#endif
}

std::string env_var(const char* name) {
  if (!name || !*name) return {};
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  wchar_t* buf = nullptr;
  std::size_t len = 0;
  if (_wdupenv_s(&buf, &len, wname.c_str()) != 0 || !buf) return {};
  struct FreeGuard {
    wchar_t* ptr = nullptr;
    ~FreeGuard() noexcept { std::free(ptr); }
  } guard{buf};
  return wide_to_utf8(guard.ptr);
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
  if (!name || !*name) return;
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  const std::wstring wval = value ? utf8_to_wide(value) : std::wstring{};
  _wputenv_s(wname.c_str(), wval.c_str());
#else
  if (value) ::setenv(name, value, 1);
  else ::unsetenv(name);
#endif
}

void unset_env(const char* name) {
  if (!name || !*name) return;
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  _wputenv_s(wname.c_str(), L"");
#else
  ::unsetenv(name);
#endif
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

bool is_process_alive(std::uint64_t pid) noexcept {
  if (pid == 0 || pid == process_id()) return true;
#ifdef _WIN32
  if (pid > std::numeric_limits<DWORD>::max()) return false;
  HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (!h) return ::GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = ::GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
  ::CloseHandle(h);
  return alive;
#else
  if (pid > static_cast<std::uint64_t>(std::numeric_limits<pid_t>::max())) return false;
  return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH;
#endif
}

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes,
                         const std::atomic<bool>* cancel) {
  if (stdin_bytes > 0 && !stdin_data) throw std::invalid_argument("run_subprocess_stdin: null stdin_data");
  if (cancel && cancel->load(std::memory_order_acquire)) return -1;
  Process proc(args, true, false);
  if (stdin_bytes > 0) proc.write_all(stdin_data, stdin_bytes, cancel);
  return proc.finish(0, cancel);
}

namespace detail {

bool is_wsl_osrelease(std::string_view osrelease) noexcept {
  auto contains_icase = [&](std::string_view needle) noexcept -> bool {
    if (needle.empty() || osrelease.size() < needle.size()) return false;
    for (std::size_t i = 0; i <= osrelease.size() - needle.size(); ++i) {
      std::size_t j = 0;
      for (; j < needle.size(); ++j) {
        const char c = osrelease[i + j];
        if (((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c) != needle[j]) break;
      }
      if (j == needle.size()) return true;
    }
    return false;
  };
  return contains_icase("microsoft") || contains_icase("wsl");
}

}  // namespace detail

bool is_wsl() noexcept {
  static const bool cached = []() noexcept -> bool {
#ifdef _WIN32
    char sim_buf[8]{};
    return GetEnvironmentVariableA("TELA_SIMULATE_WSL2", sim_buf, sizeof(sim_buf)) == 1 && sim_buf[0] == '1';
#else
    if (const char* sim = std::getenv("TELA_SIMULATE_WSL2"); sim && sim[0] == '1' && sim[1] == '\0') return true;
#if defined(__linux__)
    if (::access("/dev/dxg", F_OK) == 0) return true;
    for (const char* path : {"/proc/sys/kernel/osrelease", "/proc/version"}) {
      if (const int fd = ::open(path, O_RDONLY | O_CLOEXEC); fd >= 0) {
        char buf[256]{};
        ssize_t n = 0;
        do { n = ::read(fd, buf, sizeof(buf)); } while (n < 0 && errno == EINTR);
        ::close(fd);
        if (n > 0 && detail::is_wsl_osrelease(std::string_view(buf, static_cast<std::size_t>(n)))) return true;
      }
    }
#endif
    return false;
#endif
  }();
  return cached;
}

}
