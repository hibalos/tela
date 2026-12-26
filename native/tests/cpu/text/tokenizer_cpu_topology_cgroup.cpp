#include "common/test_support.h"
#include "core/os.h"
#include "core/perf.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;
using tela::text::EncodeOptions;
using tela::text::EncodePool;
using tela::text::EncodeStats;
using tela::text::Tokenizer;

namespace {

struct EnvGuard {
  const char* name;
  std::string prev;
  bool had_prev = false;

  explicit EnvGuard(const char* env_name) : name(env_name), prev(os::env_var(env_name)) {
    had_prev = !prev.empty();
  }
  ~EnvGuard() {
    if (had_prev) os::set_env(name, prev.c_str());
    else os::unset_env(name);
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;
};

void write_file(const fs::path& path, std::string_view text) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  require(static_cast<bool>(out), "write synthetic cgroup file");
}

void test_cgroup_and_env_clamp() {
  require(os::detail::parse_cgroup_cpu_quota("200000 100000") == 2, "200000 100000 -> 2");
  require(os::detail::parse_cgroup_cpu_quota("50000 100000") == 1, "50000 100000 -> 1");
  require(os::detail::parse_cgroup_cpu_quota("max 100000") == 0, "max 100000 -> fallback");

  const fs::path root = check::scratch("tokenizer_cpu_topology_cgroup");
  std::error_code ec;
  fs::remove_all(root, ec);

  write_file(root / "v2" / "box" / "cpu.max", "200000 100000\n");
  write_file(root / "proc_v2", "0::/box\n");
  require(os::detail::read_cgroup_cpu_quota_at(root / "proc_v2", root / "v2") == 2, "v2 tree quota 2");

  write_file(root / "cpu.max", "100000 100000\n");
  write_file(root / "proc_escape", "0::/box/../../escape\n");
  require(os::detail::read_cgroup_cpu_quota_at(root / "proc_escape", root / "v2") == 0,
          "cgroup '..' traversal rejected");

  write_file(root / "v1" / "cpu" / "box" / "cpu.cfs_quota_us", "50000\n");
  write_file(root / "v1" / "cpu" / "box" / "cpu.cfs_period_us", "100000\n");
  write_file(root / "proc_v1", "2:cpu:/box\n");
  require(os::detail::read_cgroup_cpu_quota_at(root / "proc_v1", root / "v1") == 1, "v1 sub-core quota -> 1");
  fs::remove_all(root, ec);

  require(EncodePool::resolve_thread_count(0, "0", 16) == 1, "env '0' -> 1");
  require(EncodePool::resolve_thread_count(0, "-5", 16) == 1, "env '-5' -> 1");
  require(EncodePool::resolve_thread_count(0, "99", 16) == 16, "env '99' -> 16");
  require(EncodePool::resolve_thread_count(0, "abc", 16) == 8, "env 'abc' -> default (effective/2)");
  require(EncodePool::resolve_thread_count(0, "", 1) == 1, "1 core -> 1");
  require(EncodePool::resolve_thread_count(0, "", 64) == 16, "64 cores -> clamped 16");

  EnvGuard guard("TELA_TOKENIZER_THREADS");
  os::unset_env("TELA_TOKENIZER_THREADS");
  const int base_default = EncodePool::default_thread_count();
  require(base_default >= 1 && base_default <= 16, "default_thread_count in [1, 16]");

  os::set_env("TELA_TOKENIZER_THREADS", "0");
  require(EncodePool::default_thread_count() == 1, "live env '0' -> 1");
  os::set_env("TELA_TOKENIZER_THREADS", "-5");
  require(EncodePool::default_thread_count() == 1, "live env '-5' -> 1");
  os::set_env("TELA_TOKENIZER_THREADS", "99");
  require(EncodePool::default_thread_count() == 16, "live env '99' -> 16");
  os::set_env("TELA_TOKENIZER_THREADS", "abc");
  require(EncodePool::default_thread_count() == base_default, "live env 'abc' -> fallback default");
}

void test_spawn_failure_fallback_and_perf_note() {
  tela::perf::RunScope perf_scope;
  const fs::path qwen_dir = check::repo("native/assets/qwen2-tokenizer");
  std::string doc;
  doc.reserve(88u * 1024u);
  while (doc.size() < 84u * 1024u) doc.append("Hello world! Fallback test line 123456.\n");

  const Tokenizer serial_tok(qwen_dir, {}, std::make_shared<EncodePool>(1));
  const auto oracle = serial_tok.encode(doc, EncodeOptions{.max_threads = 1});

  {
    tela::text::detail::ScopedSpawnFailure inject;
    auto failing_pool = std::make_shared<EncodePool>(4);
    const Tokenizer tok(qwen_dir, {}, failing_pool);
    EncodeStats stats{};
    const auto got = tok.encode(doc, EncodeOptions{.max_threads = 4}, &stats);
    require(failing_pool->fell_back_to_serial(), "pool must report serial fallback on std::system_error");
    require(!stats.used_parallel && stats.active_threads == 1, "fallback must run on caller thread (active=1)");
    require(got == oracle, "serial fallback output must match N=1 oracle bit-exact");

    auto failing_pool_2 = std::make_shared<EncodePool>(4);
    const Tokenizer tok2(qwen_dir, {}, failing_pool_2);
    require(tok2.encode(doc, EncodeOptions{.max_threads = 4}) == oracle, "second fallback matches oracle");
  }

  const auto snap = tela::perf::state().snapshot();
  require(snap.note_count("tokenizer_pool_serial_fallback") == 1u,
          "tokenizer_pool_serial_fallback perf note must be latched once");
}

void test_dll_unload_smoke() {
  const fs::path qwen_dir = check::repo("native/assets/qwen2-tokenizer");
  std::string doc;
  doc.reserve(88u * 1024u);
  while (doc.size() < 84u * 1024u) doc.append("Hello world! DLL unload safety line 123456.\n");

  std::weak_ptr<EncodePool> weak_pool;
  {
    auto pool = std::make_shared<EncodePool>(4);
    weak_pool = pool;
    Tokenizer tok(qwen_dir, {}, std::move(pool));
    EncodeStats stats{};
    const auto ids = tok.encode(doc, EncodeOptions{.max_threads = 4}, &stats);
    require(!ids.empty() && stats.used_parallel && stats.active_threads == 4, "parallel encode before unload");
  }
  require(weak_pool.expired(), "EncodePool must join and destroy deterministically when last Tokenizer closes");

#if defined(_WIN32) && defined(TELA_SHARED_LIB_PATH)
  std::string win_path(TELA_SHARED_LIB_PATH);
  for (char& ch : win_path) {
    if (ch == '/') ch = '\\';
  }
  HMODULE mod = LoadLibraryExA(win_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  require(mod != nullptr,
          "LoadLibraryExA failed for " + win_path + " (GetLastError=" + std::to_string(GetLastError()) + ")");
  using VersionFn = unsigned int (*)();
  const auto ver_fn = reinterpret_cast<VersionFn>(GetProcAddress(mod, "tela_abi_version"));
  require(ver_fn != nullptr && ver_fn() == 5u, "tela_abi_version symbol missing or != 5 in tela.dll");
  require(FreeLibrary(mod) != 0, "FreeLibrary(tela.dll) must succeed without Loader-Lock deadlock");
#endif
}

}  // namespace

int main() {
  return check::run("tokenizer_cpu_topology_cgroup", [] {
    test_cgroup_and_env_clamp();
    test_spawn_failure_fallback_and_perf_note();
    test_dll_unload_smoke();
    std::printf("tokenizer_cpu_topology_cgroup: cgroup + env clamp + spawn fallback + DLL unload smoke passed\n");
  });
}
