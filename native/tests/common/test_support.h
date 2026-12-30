#pragma once

#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::test {

inline constexpr int k_skip_code = 77;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Skip : std::runtime_error {
  using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fail_at(const char* file, int line, const std::string& msg) {
  std::fprintf(stderr, "%s:%d: FAIL: %s\n", file, line, msg.c_str());
  throw Failure(msg);
}

[[noreturn]] inline void skip_at(const char* file, int line, const std::string& msg) {
  std::fprintf(stderr, "%s:%d: SKIP: %s\n", file, line, msg.c_str());
  throw Skip(msg);
}

template <class T>
std::string format_value(const T& val) {
  std::ostringstream oss;
  if constexpr (std::is_enum_v<T>) {
    oss << static_cast<long long>(static_cast<std::underlying_type_t<T>>(val));
  } else if constexpr (std::is_same_v<std::decay_t<T>, bool>) {
    oss << (val ? "true" : "false");
  } else if constexpr (requires(std::ostringstream& s, const T& v) { s << v; }) {
    oss << val;
  } else {
    oss << "<unprintable>";
  }
  return oss.str();
}

inline void check_true(bool ok, const char* expr, const char* file, int line) {
  if (!ok) fail_at(file, line, expr);
}

template <class A, class B>
void check_eq(const A& lhs, const B& rhs, const char* lhs_expr, const char* rhs_expr,
              const char* file, int line) {
  if (!(lhs == rhs)) {
    fail_at(file, line,
            std::string(lhs_expr) + " == " + rhs_expr + " (got " + format_value(lhs) +
                " vs " + format_value(rhs) + ")");
  }
}

template <class A, class B, class Tol>
void check_near(const A& lhs, const B& rhs, const Tol& tol, const char* lhs_expr,
                const char* rhs_expr, const char* tol_expr, const char* file, int line) {
  const double a = static_cast<double>(lhs);
  const double b = static_cast<double>(rhs);
  const double t = static_cast<double>(tol);
  if (!(std::fabs(a - b) <= t)) {
    std::ostringstream oss;
    oss << "|" << lhs_expr << " - " << rhs_expr << "| <= " << tol_expr
        << " (got " << a << " vs " << b << ", diff " << std::fabs(a - b) << ")";
    fail_at(file, line, oss.str());
  }
}

struct Timer {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

  double elapsed_s() const noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  double elapsed_ms() const noexcept { return elapsed_s() * 1e3; }
};

}  // namespace tela::test

namespace check {

inline constexpr int k_skip_code = ::tela::test::k_skip_code;

struct Skip {
  std::string reason;
};

inline void require(bool is_ok, const std::string& message) {
  if (!is_ok) throw std::runtime_error(message);
}

inline std::string error_of(auto&& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "";
}

class EnvGuard {
 public:
  explicit EnvGuard(const char* name, std::string value = "") : name_(name) {
    prev_ = tela::os::env_var(name);
    had_prev_ = !prev_.empty();
    if (value.empty()) tela::os::unset_env(name);
    else tela::os::set_env(name, value.c_str());
  }
  EnvGuard(const char* name, const char* value) : EnvGuard(name, value ? std::string(value) : std::string{}) {}
  ~EnvGuard() noexcept {
    if (had_prev_) tela::os::set_env(name_.c_str(), prev_.c_str());
    else tela::os::unset_env(name_.c_str());
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

inline std::filesystem::path data_root() {
  const std::string root = tela::os::env_var("H3_DATA");
  return root.empty() ? std::filesystem::path{} : std::filesystem::path(root);
}

inline std::filesystem::path data(const std::filesystem::path& relative) {
  const std::filesystem::path root = data_root();
  if (root.empty()) throw Skip{"H3_DATA is not set (needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

inline std::filesystem::path repo(const std::filesystem::path& relative) {
  return std::filesystem::weakly_canonical(std::filesystem::path(__FILE__))
             .parent_path()
             .parent_path()
             .parent_path()
             .parent_path() /
         relative;
}

inline std::filesystem::path models_dir() {
  if (const std::string env = tela::os::env_var("TELA_MODELS"); !env.empty()) return std::filesystem::path(env);
  if (const std::string env = tela::os::env_var("H3_MODELS"); !env.empty()) return std::filesystem::path(env);
  return tela::parse::resolve_models_dir();
}

inline std::filesystem::path model(const std::filesystem::path& relative) {
  const std::filesystem::path root = models_dir();
  if (root.empty()) {
    throw Skip{"models dir not found (set TELA_MODELS / H3_MODELS or populate ~/.tela/models; needed " +
               relative.string() + ")"};
  }
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

inline void write_text(const std::filesystem::path& path, std::string_view content) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  const std::string path_u8 = tela::parse::utf8_from_path(path);
  std::FILE* fp = tela::os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed: " + path_u8);
  require(content.empty() || std::fwrite(content.data(), 1, content.size(), fp) == content.size(),
          "fwrite failed: " + path_u8);
  require(std::fclose(fp) == 0, "fclose failed: " + path_u8);
}

struct CliResult {
  int code = -1;
  std::string output;
};

inline CliResult run_cli_subprocess(const std::filesystem::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(tela::parse::utf8_from_path(bin));
  argv.insert(argv.end(), args.begin(), args.end());
  tela::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

namespace detail {
template <class Fn>
struct ScopeExit {
  Fn cleanup;
  ~ScopeExit() noexcept { cleanup(); }
};
template <class Fn>
ScopeExit(Fn) -> ScopeExit<Fn>;
}  // namespace detail

template <class Fn>
inline std::string capture_stderr(const std::filesystem::path& log_file, Fn&& fn) {
  auto defer = [](auto f) { return detail::ScopeExit{std::move(f)}; };
  if (!log_file.parent_path().empty()) std::filesystem::create_directories(log_file.parent_path());
#ifdef _WIN32
  auto fd_dup = _dup;
  auto fd_dup2 = _dup2;
  auto fd_close = _close;
  auto fd_fileno = _fileno;
#else
  auto fd_dup = ::dup;
  auto fd_dup2 = ::dup2;
  auto fd_close = ::close;
  auto fd_fileno = ::fileno;
#endif
  const auto remove_file = defer([&] {
    std::error_code ec;
    std::filesystem::remove(log_file, ec);
  });
  {
    std::fflush(stderr);
    const int saved = fd_dup(2);
    require(saved >= 0, "stderr dup(2) failed");
    const auto close_saved = defer([&] { fd_close(saved); });
    std::FILE* out = tela::os::open_file_write(log_file);
    require(out != nullptr, "stderr capture open: " + tela::parse::utf8_from_path(log_file));
    const auto close_out = defer([&] { std::fclose(out); });
    require(fd_dup2(fd_fileno(out), 2) >= 0, "stderr dup2 failed");
    const auto restore_fd = defer([&] {
      std::fflush(stderr);
      fd_dup2(saved, 2);
    });
    fn();
  }
  std::ifstream in(log_file, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

inline std::filesystem::path scratch(const std::string& name) {
  const std::filesystem::path root = data_root();
  const std::filesystem::path dir = root.empty() ? (std::filesystem::temp_directory_path() / "tela-test") : (root / "tmp");
  std::filesystem::create_directories(dir);
  return dir / (std::to_string(tela::os::process_id()) + "-" + name);
}

inline std::filesystem::path disk_scratch(const std::string& name) {
  std::error_code ec;
  if (std::filesystem::is_directory("/var/tmp", ec)) {
    const std::filesystem::path dir = std::filesystem::path("/var/tmp/tela-test");
    std::filesystem::create_directories(dir, ec);
    if (!ec) return dir / (std::to_string(tela::os::process_id()) + "-" + name);
  }
  return scratch(name);
}

class TempDir {
 public:
  std::filesystem::path dir;

  explicit TempDir(std::string_view prefix = "tela_test", const std::filesystem::path& base_dir = {})
      : TempDir(RawPathTag{}, make_temp_path(prefix, base_dir)) {}
  ~TempDir() noexcept {
    std::error_code ec;
    if (!dir.empty()) std::filesystem::remove_all(dir, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  const std::filesystem::path& path() const noexcept { return dir; }
  std::filesystem::path child(std::string_view name) const { return dir / name; }

 protected:
  struct RawPathTag {};
  TempDir(RawPathTag, std::filesystem::path raw_dir) : dir(std::move(raw_dir)) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
  }

  static std::uint64_t next_seq() noexcept {
    static std::atomic<std::uint64_t> seq{0};
    return seq.fetch_add(1, std::memory_order_relaxed);
  }

 private:
  static std::filesystem::path make_temp_path(std::string_view prefix, const std::filesystem::path& base_dir) {
    const std::filesystem::path root = base_dir.empty() ? std::filesystem::temp_directory_path() : base_dir;
    return root / (std::string(prefix) + "_" + std::to_string(tela::os::process_id()) + "_" +
                   std::to_string(next_seq()));
  }
};

class ScratchDir : public TempDir {
 public:
  explicit ScratchDir(const std::string& suffix)
      : TempDir(RawPathTag{}, scratch(suffix + "-" + std::to_string(next_seq()))) {}
};

inline std::filesystem::path checkpoint() {
  if (const std::string env = tela::os::env_var("H3_CHECKPOINT"); !env.empty()) {
    const std::filesystem::path file(env);
    if (!std::filesystem::exists(file)) throw Skip{"no checkpoint at " + file.string()};
    return file;
  }
  return model("diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors");
}

template <class Body>
int run(const char* name, Body&& body) {
  try {
    body();
    std::printf("%s ok\n", name);
    return 0;
  } catch (const Skip& skip) {
    std::printf("%s skipped: %s\n", name, skip.reason.c_str());
    return k_skip_code;
  } catch (const ::tela::test::Skip& skip) {
    std::printf("%s skipped: %s\n", name, skip.what());
    return k_skip_code;
  } catch (const ::tela::test::Failure&) {
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s FAILED: %s\n", name, error.what());
    return 1;
  }
}

}  // namespace check

namespace tela::test {

using TempDir = ::check::TempDir;

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const std::string prev = tela::os::env_var(name);
    if (!prev.empty()) {
      had_prev_ = true;
      prev_ = prev;
    }
    if (value != nullptr) {
      tela::os::set_env(name, value);
    } else {
      tela::os::unset_env(name);
    }
  }

  ~ScopedEnv() noexcept {
    if (had_prev_) {
      tela::os::set_env(name_.c_str(), prev_.c_str());
    } else {
      tela::os::unset_env(name_.c_str());
    }
  }

  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

inline void write_text_file(const std::filesystem::path& path, std::string_view text) {
  ::check::write_text(path, text);
}

inline std::size_t perf_note_count(std::string_view tag) {
  return tela::perf::state().snapshot().note_count(tag);
}

inline std::string perf_note_reason(std::string_view tag) {
  return tela::perf::state().snapshot().note_reason(tag);
}

inline std::mutex& matrix_ledger_file_mutex() noexcept {
  static std::mutex ledger_mu;
  return ledger_mu;
}

inline std::string sanitize_ledger_name(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char ch : raw) {
    const unsigned char uc = static_cast<unsigned char>(ch);
    const bool ok = std::isalnum(uc) != 0 || ch == '_' || ch == '.' || ch == '-';
    out.push_back(ok ? ch : '_');
  }
  return out.empty() ? std::string("unknown_test") : out;
}

inline void append_json_str(std::string& out, std::string_view text) {
  out.push_back('"');
  for (unsigned char ch : text) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20u) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out.push_back('"');
}

inline std::string escape_json_str(std::string_view text) {
  std::string quoted;
  quoted.reserve(text.size() + 10);
  append_json_str(quoted, text);
  return quoted.substr(1, quoted.size() - 2);
}

inline std::string format_matrix_ledger_line(std::string_view axis, std::string_view item,
                                             std::string_view cell, bool is_positive,
                                             std::string_view proof_kind, int assertions_passed) {
  std::string line = "{\"assertions_passed\":";
  line += std::to_string(assertions_passed < 1 ? 1 : assertions_passed);
  line += ",\"axis\":";
  append_json_str(line, axis);
  line += ",\"cell\":";
  append_json_str(line, cell);
  line += ",\"item\":";
  append_json_str(line, item);
  line += ",\"mode\":";
  append_json_str(line, is_positive ? "positive" : "negative");
  line += ",";
  append_json_str(line, is_positive ? "oracle_kind" : "rejection_kind");
  line += ":";
  append_json_str(line, proof_kind);
  line += "}\n";
  return line;
}

inline void append_matrix_ledger_lines(const std::filesystem::path& dir,
                                       std::string_view sanitized_test_name,
                                       std::span<const std::string> lines) {
  if (lines.empty()) return;
  std::lock_guard lock(matrix_ledger_file_mutex());
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  const std::string fname =
      std::string(sanitized_test_name) + "." + std::to_string(tela::os::process_id()) + ".jsonl";
  const std::filesystem::path out_path = dir / fname;
  std::ofstream out(out_path, std::ios::binary | std::ios::app);
  if (!out.good()) {
    throw std::runtime_error("MatrixLedger: failed to open " + tela::parse::utf8_from_path(out_path));
  }
  for (const std::string& line : lines) {
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
  }
  out.flush();
  if (!out.good()) {
    throw std::runtime_error("MatrixLedger: write failed for " + tela::parse::utf8_from_path(out_path));
  }
}

inline void emit_matrix_ledger(std::string_view test_name, std::string_view axis,
                               std::string_view item, std::string_view cell,
                               bool is_positive, std::string_view proof_kind,
                               int assertions_passed = 1) {
  const std::string dir = tela::os::env_var("TELA_MATRIX_LEDGER_DIR");
  if (dir.empty()) return;
  const std::string line =
      format_matrix_ledger_line(axis, item, cell, is_positive, proof_kind, assertions_passed);
  const std::string lines[1] = {line};
  try {
    append_matrix_ledger_lines(tela::parse::path_from_utf8(dir), sanitize_ledger_name(test_name), lines);
  } catch (...) {
  }
}

template <class Fn>
int run(const char* suite_name, Fn&& fn) {
  try {
    const Timer t;
    fn();
    std::printf("%s: PASS (%.2f ms)\n", suite_name, t.elapsed_ms());
    return EXIT_SUCCESS;
  } catch (const Skip&) {
    return k_skip_code;
  } catch (const ::check::Skip& skip) {
    std::printf("%s skipped: %s\n", suite_name, skip.reason.c_str());
    return k_skip_code;
  } catch (const Failure&) {
    return EXIT_FAILURE;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: UNCAUGHT EXCEPTION: %s\n", suite_name, e.what());
    return EXIT_FAILURE;
  }
}

}  // namespace tela::test

#define TELA_TEST_SKIP(msg) ::tela::test::skip_at(__FILE__, __LINE__, (msg))

#define TELA_TEST_CHECK(...) \
  ::tela::test::check_true(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)

#define TELA_TEST_EQ(lhs, rhs) \
  ::tela::test::check_eq((lhs), (rhs), #lhs, #rhs, __FILE__, __LINE__)

#define TELA_TEST_NEAR(lhs, rhs, tol) \
  ::tela::test::check_near((lhs), (rhs), (tol), #lhs, #rhs, #tol, __FILE__, __LINE__)

#define TELA_TEST_THROWS(stmt, ExcType)                                                     \
  do {                                                                                      \
    bool tela_test_caught_ = false;                                                         \
    try {                                                                                   \
      stmt;                                                                                 \
    } catch (const ExcType&) {                                                              \
      tela_test_caught_ = true;                                                             \
    }                                                                                       \
    if (!tela_test_caught_) {                                                               \
      ::tela::test::fail_at(__FILE__, __LINE__, "expected " #ExcType " from: " #stmt);      \
    }                                                                                       \
  } while (false)
