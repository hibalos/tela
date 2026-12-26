#include "core/os.h"

#include "core/checked.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#  if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#  endif
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <dxgi1_4.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_stream_min_bytes = std::size_t(256) << 10;
constexpr std::size_t k_huge_page_bytes = std::size_t(2) << 20;

std::optional<std::size_t> parse_env_mb_bytes(const char* name) noexcept {
  const std::string env = env_var(name);
  if (env.empty()) return std::nullopt;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str() || *end != 0) return std::nullopt;
  if (mb <= 0) return std::size_t(0);
  constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
  if (static_cast<std::size_t>(mb) >= k_max_mb) return std::numeric_limits<std::size_t>::max();
  return static_cast<std::size_t>(mb) << 20;
}

std::optional<std::size_t> parse_budget_env_str(std::string_view raw) noexcept {
  raw = parse::trim(raw);
  if (raw.empty()) return std::nullopt;
  const std::string low = parse::ascii_lower(raw);
  if (low == "auto") return std::size_t(0);
  std::size_t mult = 0;
  std::string_view num = low;
  if (num.ends_with("gib")) { mult = std::size_t(1) << 30; num.remove_suffix(3); }
  else if (num.ends_with("gb")) { mult = std::size_t(1) << 30; num.remove_suffix(2); }
  else if (num.ends_with("g")) { mult = std::size_t(1) << 30; num.remove_suffix(1); }
  else if (num.ends_with("mib")) { mult = std::size_t(1) << 20; num.remove_suffix(3); }
  else if (num.ends_with("mb")) { mult = std::size_t(1) << 20; num.remove_suffix(2); }
  else if (num.ends_with("m")) { mult = std::size_t(1) << 20; num.remove_suffix(1); }
  else return std::nullopt;
  if (num.empty()) return std::nullopt;
  const std::string num_s(num);
  char* end = nullptr;
  const double v = std::strtod(num_s.c_str(), &end);
  if (!end || end == num_s.c_str() || *end != '\0' || !(v > 0.0) || !std::isfinite(v)) return std::nullopt;
  const double bytes = v * static_cast<double>(mult);
  constexpr double k_lim = static_cast<double>(std::numeric_limits<std::size_t>::max() / 2 + 1) * 2.0;
  return bytes >= k_lim ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(bytes);
}

#if defined(__x86_64__) || defined(_M_X64)
bool detect_avx2() noexcept {
#  if defined(_MSC_VER) && !defined(__clang__)
  int regs[4] = {};
  __cpuid(regs, 0);
  if (regs[0] < 7) return false;
  __cpuid(regs, 1);
  const bool osxsave = (regs[2] & (1 << 27)) != 0;
  const bool avx = (regs[2] & (1 << 28)) != 0;
  if (!osxsave || !avx) return false;
  if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
  __cpuidex(regs, 7, 0);
  return (regs[1] & (1 << 5)) != 0;
#  else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#  endif
}

#  if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#  else
[[gnu::noinline, gnu::target("avx2")]]
#  endif
void copy_nt_avx2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (32u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 31u)) & 31u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 128) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    d += 128;
    s += 128;
    n -= 128;
  }
  while (n >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
    d += 32;
    s += 32;
    n -= 32;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}

void copy_nt_sse2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (16u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 15u)) & 15u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 64) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
    d += 64;
    s += 64;
    n -= 64;
  }
  while (n >= 16) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v);
    d += 16;
    s += 16;
    n -= 16;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}
#endif

std::optional<std::size_t> parse_u64(std::string_view sv) noexcept {
  sv = parse::trim(sv);
  if (sv.empty() || sv.front() < '0' || sv.front() > '9') return std::nullopt;
  std::size_t val = 0;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
  return (ec == std::errc{} && ptr == sv.data() + sv.size()) ? std::optional<std::size_t>(val) : std::nullopt;
}

std::optional<std::size_t> read_cgroup_u64(const fs::path& path) noexcept {
  try {
    std::ifstream in(path);
    std::string line, extra;
    if (!std::getline(in, line)) return std::nullopt;
    while (std::getline(in, extra)) if (!parse::trim(extra).empty()) return std::nullopt;
    return parse_u64(line);
  } catch (...) { return std::nullopt; }
}

std::size_t read_cgroup_reclaimable_file(const fs::path& path, bool is_v2) noexcept {
  try {
    std::ifstream in(path);
    std::optional<std::size_t> ti, ta, td, tw;
    std::size_t li = 0, la = 0, ld = 0, lw = 0;
    for (std::string line; std::getline(in, line);) {
      const std::string_view sv = parse::trim(line);
      const std::size_t sp = sv.find_first_of(" \t");
      if (sp == std::string_view::npos) continue;
      const std::string_view k = sv.substr(0, sp);
      const std::size_t v = parse_u64(sv.substr(sp + 1)).value_or(0);
      if (!is_v2 && k == "total_inactive_file") ti = v; else if (!is_v2 && k == "total_active_file") ta = v;
      else if (!is_v2 && k == "total_dirty") td = v; else if (!is_v2 && k == "total_writeback") tw = v;
      else if (k == "inactive_file") li = v; else if (k == "active_file") la = v;
      else if (k == (is_v2 ? "file_dirty" : "dirty")) ld = v;
      else if (k == (is_v2 ? "file_writeback" : "writeback")) lw = v;
    }
    return vram::sat_sub(vram::sat_add(ti.value_or(li), ta.value_or(la)),
                         vram::sat_add(td.value_or(ld), tw.value_or(lw)));
  } catch (...) { return 0; }
}

bool cgroup_chain(const fs::path& root, std::string_view rel, std::vector<fs::path>& dirs) {
  while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n' || rel.back() == '/')) rel.remove_suffix(1);
  dirs.clear();
  dirs.push_back(root);
  for (std::size_t pos = 0; pos < rel.size();) {
    const std::size_t slash = rel.find('/', pos);
    const std::string_view part = slash == std::string_view::npos ? rel.substr(pos) : rel.substr(pos, slash - pos);
    if (!part.empty() && part != ".") {
      if (part == ".." || dirs.size() >= 64) return false;
      dirs.push_back(dirs.back() / part);
    }
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return true;
}

bool cgroup_controllers_has_memory(std::string_view controllers) noexcept {
  while (!controllers.empty()) {
    const std::size_t comma = controllers.find(',');
    const std::string_view tok = (comma == std::string_view::npos) ? controllers : controllers.substr(0, comma);
    if (tok == "memory") return true;
    if (comma == std::string_view::npos) break;
    controllers.remove_prefix(comma + 1);
  }
  return false;
}

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
  const std::size_t pg = page_size_bytes();
  return (bytes + pg - 1) / pg * pg;
}

std::size_t round_up_page_checked(std::size_t bytes) {
  const std::size_t pg = page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  return (bytes + pg - 1) / pg * pg;
}

struct LinuxMemInfo {
  std::size_t total = 0, available = 0, cma_total = 0, cma_free = 0;
  bool has_cma_total = false;
  std::optional<std::size_t> commit_limit, committed;
};

LinuxMemInfo read_proc_meminfo() noexcept {
  LinuxMemInfo info;
  try {
    std::ifstream in("/proc/meminfo");
    std::size_t mem_free = 0;
    bool has_avail = false;
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("MemTotal:", 0) == 0) info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
      else if (line.rfind("MemAvailable:", 0) == 0) { info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL; has_avail = true; }
      else if (line.rfind("MemFree:", 0) == 0) mem_free = std::strtoull(line.c_str() + 8, nullptr, 10) * 1024ULL;
      else if (line.rfind("CmaTotal:", 0) == 0) {
        const detail::CmaMemInfo cma = detail::parse_proc_meminfo_cma_bytes(line);
        if (cma.has_total) { info.cma_total = cma.total_bytes; info.has_cma_total = true; }
      } else if (line.rfind("CmaFree:", 0) == 0) info.cma_free = detail::parse_proc_meminfo_cma_bytes(line).free_bytes;
      else if (line.rfind("CommitLimit:", 0) == 0) info.commit_limit = std::strtoull(line.c_str() + 12, nullptr, 10) * 1024ULL;
      else if (line.rfind("Committed_AS:", 0) == 0) info.committed = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
    }
    if (!has_avail) info.available = mem_free;
  } catch (...) {}
  return info;
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
std::size_t free_huge_buddy_bytes() noexcept {
  const std::size_t pg = page_size_bytes();
  if (pg == 0 || pg > k_huge_page_bytes) return 0;
  std::size_t huge_order = 0;
  while ((pg << huge_order) < k_huge_page_bytes) ++huge_order;
  std::size_t total = 0;
  try {
    std::ifstream in("/proc/buddyinfo");
    for (std::string line; std::getline(in, line);) {
      const std::size_t z = line.find("zone");
      if (z == std::string::npos) continue;
      const char* p = line.c_str() + z + 4;
      while (*p == ' ' || *p == '\t') ++p;
      if (std::strncmp(p, "DMA", 3) == 0 && (p[3] == ' ' || p[3] == '\t')) continue;
      while (*p && *p != ' ' && *p != '\t') ++p;
      for (std::size_t order = 0; *p; ++order) {
        char* end = nullptr;
        const unsigned long long cnt = std::strtoull(p, &end, 10);
        if (end == p) break;
        if (order >= huge_order && cnt > 0) {
          if (order >= sizeof(std::size_t) * 8 || pg > (std::numeric_limits<std::size_t>::max() >> order))
            return std::numeric_limits<std::size_t>::max();
          const std::size_t blk = pg << order;
          if (static_cast<std::size_t>(cnt) > (std::numeric_limits<std::size_t>::max() - total) / blk)
            return std::numeric_limits<std::size_t>::max();
          total += static_cast<std::size_t>(cnt) * blk;
        }
        p = end;
      }
    }
  } catch (...) {
  }
  return total;
}
#endif
#else
// NT ProcessVmCounters (3) VM_COUNTERS_EX2 ABI layout (x64 sizeof == 112).
struct VmCountersEx2 {
  SIZE_T peak_virtual_size;
  SIZE_T virtual_size;
  ULONG page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
  SIZE_T private_working_set_size;
  ULONGLONG shared_commit_usage;
};
#  if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(VmCountersEx2) == 112);
static_assert(offsetof(VmCountersEx2, working_set_size) == 32);
static_assert(offsetof(VmCountersEx2, private_working_set_size) == 96);
#  endif

struct ProcessMemoryCountersEx {
  DWORD cb;
  DWORD page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
};

struct WinProcMem {
  std::size_t ws_bytes = 0;
  std::size_t priv_bytes = 0;
  bool ok = false;
};

WinProcMem query_win_proc_mem() noexcept {
  using NtQueryInfoProcFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
  static const NtQueryInfoProcFn nt_query = []() noexcept -> NtQueryInfoProcFn {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    return ntdll ? reinterpret_cast<NtQueryInfoProcFn>(GetProcAddress(ntdll, "NtQueryInformationProcess")) : nullptr;
  }();
  if (nt_query) {
    VmCountersEx2 vm{};
    ULONG ret_len = 0;
    const LONG status = nt_query(GetCurrentProcess(), 3UL, &vm, static_cast<ULONG>(sizeof(vm)), &ret_len);
    if (status >= 0 && ret_len >= offsetof(VmCountersEx2, private_working_set_size) + sizeof(SIZE_T))
      return {static_cast<std::size_t>(vm.working_set_size),
              static_cast<std::size_t>(vm.private_working_set_size), true};
  }
  using K32GetMemInfoFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
  static const K32GetMemInfoFn k32_mem = []() noexcept -> K32GetMemInfoFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<K32GetMemInfoFn>(GetProcAddress(k32, "K32GetProcessMemoryInfo")) : nullptr;
  }();
  if (k32_mem) {
    ProcessMemoryCountersEx pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (k32_mem(GetCurrentProcess(), &pmc, pmc.cb))
      return {static_cast<std::size_t>(pmc.working_set_size),
              static_cast<std::size_t>(pmc.private_usage), true};
  }
  return {};
}

std::size_t query_reclaimable_ws_bytes() noexcept {
  constexpr std::size_t k_dll_allowance_bytes = std::size_t(64) << 20;
  const WinProcMem pm = query_win_proc_mem();
  if (!pm.ok) return 0;
  const std::size_t shared = pm.ws_bytes > pm.priv_bytes ? (pm.ws_bytes - pm.priv_bytes) : 0;
  return shared > k_dll_allowance_bytes ? (shared - k_dll_allowance_bytes) : 0;
}

// NT SystemPageFileInformationEx (144) SYSTEM_PAGEFILE_INFORMATION_EX ABI layout (x64 sizeof == 40).
struct PagefileInfoEx {
  ULONG next_entry_offset, total_size;
  ULONG total_in_use;         // dead-wiring-ok: nt-abi-layout
  ULONG peak_usage;           // dead-wiring-ok: nt-abi-layout
  USHORT name_length;
  USHORT name_maximum_length; // dead-wiring-ok: nt-abi-layout
  PWSTR name_buffer;
  ULONG minimum_size;         // dead-wiring-ok: nt-abi-layout
  ULONG maximum_size;
};
#  ifdef _WIN64
static_assert(sizeof(PagefileInfoEx) == 40 && offsetof(PagefileInfoEx, name_buffer) == 24 &&
              offsetof(PagefileInfoEx, maximum_size) == 36);
#  endif

bool job_limits_memory() noexcept {
  BOOL in_job = FALSE;
  if (!IsProcessInJob(GetCurrentProcess(), nullptr, &in_job)) return true;
  if (!in_job) return false;
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  if (!QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &limits, sizeof(limits), nullptr))
    return true;
  return (limits.BasicLimitInformation.LimitFlags & (JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY)) != 0;
}

std::optional<detail::Pagefile> parse_pagefile(const PagefileInfoEx& e, const std::byte* buf, std::size_t n) noexcept {
  const auto at = reinterpret_cast<std::uintptr_t>(e.name_buffer), base = reinterpret_cast<std::uintptr_t>(buf);
  if (at < base || at - base > n || e.name_length > n - (at - base)) return std::nullopt;
  const auto drive = detail::pagefile_drive(std::wstring_view(e.name_buffer, e.name_length / sizeof(wchar_t)));
  if (!drive) return std::nullopt;
  const wchar_t root[] = {*drive, L':', L'\\', L'\0'};
  ULARGE_INTEGER free_b{};
  if (!GetDiskFreeSpaceExW(root, nullptr, nullptr, &free_b)) return std::nullopt;
  const std::size_t pg = page_size_bytes();
  return detail::Pagefile{std::size_t(e.total_size) * pg, std::size_t(e.maximum_size) * pg, std::size_t(free_b.QuadPart), *drive};
}

std::size_t query_pagefile_growth_bytes() noexcept {
  if (job_limits_memory()) return 0;
  using Fn = LONG(WINAPI*)(ULONG, PVOID, ULONG, PULONG);
  static const Fn nt_query = []() noexcept -> Fn {
    HMODULE m = GetModuleHandleW(L"ntdll.dll");
    return m ? reinterpret_cast<Fn>(GetProcAddress(m, "NtQuerySystemInformation")) : nullptr;
  }();
  if (!nt_query) return 0;
  alignas(8) std::byte buf[4096];
  ULONG ret = 0;
  if (nt_query(144UL, buf, sizeof(buf), &ret) < 0 || ret > sizeof(buf)) return 0;
  std::array<detail::Pagefile, 16> files{};
  std::size_t count = 0;
  for (std::size_t off = 0; count < files.size() && off + sizeof(PagefileInfoEx) <= ret;) {
    PagefileInfoEx e{};
    std::memcpy(&e, buf + off, sizeof(e));
    if (const auto f = parse_pagefile(e, buf, ret)) files[count++] = *f;
    if (e.next_entry_offset == 0) break;
    off += e.next_entry_offset;
  }
  return detail::pagefile_growth_bytes(std::span(files.data(), count));
}

std::string win_alloc_error(const char* fn, std::size_t bytes) {
  const DWORD err = GetLastError();
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  const std::uint64_t avail_commit = GlobalMemoryStatusEx(&st) ? static_cast<std::uint64_t>(st.ullAvailPageFile) : 0;
  return std::string(fn) + ": VirtualAlloc of " + std::to_string(bytes) + " bytes failed (win32 error " +
         std::to_string(err) + ", avail_commit=" + std::to_string(avail_commit) + ")";
}
#endif

}

void* alloc_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!ptr) throw std::runtime_error(win_alloc_error("alloc_host", bytes));
  return ptr;
#else
  const std::size_t mapped = round_up_page_checked(bytes);
  void* ptr = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (ptr == MAP_FAILED) throw std::runtime_error("alloc_host: mmap of " + std::to_string(mapped) + " bytes failed");
#  ifdef MADV_NOHUGEPAGE
  // Explicit opt-out prevents Linux THP compaction stalls under [madvise] and [always].
  ::madvise(ptr, mapped, MADV_NOHUGEPAGE);
#  endif
  return ptr;
#endif
}

void* alloc_host_huge(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host_huge: size must be nonzero");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  const std::size_t mapped = round_up_page_checked(bytes);
  if (mapped < k_huge_page_bytes || mapped > std::numeric_limits<std::size_t>::max() - k_huge_page_bytes)
    return alloc_host(mapped);
  const std::size_t span = mapped + k_huge_page_bytes;
  void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) return alloc_host(mapped);
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + k_huge_page_bytes - 1) & ~(std::uintptr_t(k_huge_page_bytes) - 1);
  if (start > base) ::munmap(raw, start - base);
  if (base + span > start + mapped)
    ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
  void* ptr = reinterpret_cast<void*>(start);
  // Gate MADV_HUGEPAGE on a translating GPU IOMMU + free >=2 MiB buddy blocks so THP defrag=[madvise] never stalls.
  constexpr std::size_t k_buddy_headroom_bytes = std::size_t(512) << 20;
  const bool use_huge =
      has_translating_gpu_iommu() &&
      mapped <= std::numeric_limits<std::size_t>::max() - k_buddy_headroom_bytes &&
      free_huge_buddy_bytes() >= mapped + k_buddy_headroom_bytes;
#ifdef MADV_NOHUGEPAGE
  ::madvise(ptr, mapped, use_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
  if (use_huge) ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void free_host(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
#ifdef _WIN32
  (void)bytes;
  VirtualFree(ptr, 0, MEM_RELEASE);
#else
  if (bytes == 0) return;
  ::munmap(ptr, round_up_page(bytes));
#endif
}

void* reserve_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("reserve_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
  if (!ptr) throw std::runtime_error(win_alloc_error("reserve_host", bytes));
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes) {
  if (!base || bytes == 0) return;
#ifdef _WIN32
  const std::size_t pg = page_size_bytes();
  const std::size_t start = (offset_bytes / pg) * pg;
  if (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes) throw std::bad_alloc();
  const std::size_t raw_end = offset_bytes + bytes;
  if (raw_end > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  const std::size_t end = ((raw_end + pg - 1) / pg) * pg;
  if (!VirtualAlloc(static_cast<std::byte*>(base) + start, end - start, MEM_COMMIT, PAGE_READWRITE))
    throw std::runtime_error(win_alloc_error("commit_host", end - start));
#else
  (void)base;
  (void)offset_bytes;
  (void)bytes;
#endif
}

void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!base || bytes == 0) return;
  const std::size_t pg = page_size_bytes();
  if (offset_bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) return;
  const std::size_t begin = ((offset_bytes + pg - 1) / pg) * pg;
  const std::size_t raw_end = (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes)
                                  ? std::numeric_limits<std::size_t>::max()
                                  : (offset_bytes + bytes);
  const std::size_t end = (raw_end / pg) * pg;
  if (begin >= end) return;
#ifdef _WIN32
  (void)VirtualFree(static_cast<std::byte*>(base) + begin, end - begin, MEM_DECOMMIT);
#else
  (void)::madvise(static_cast<std::byte*>(base) + begin, end - begin, MADV_DONTNEED);
#endif
}

void release_host(void* ptr, std::size_t bytes) noexcept { free_host(ptr, bytes); }

void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept {
  if (bytes == 0 || dst == src) return;
  if (bytes < k_stream_min_bytes) {
    std::memcpy(dst, src, bytes);
    return;
  }
#if defined(__x86_64__) || defined(_M_X64)
  static const bool has_avx2 = detect_avx2();
  auto* d = static_cast<std::byte*>(dst);
  const auto* s = static_cast<const std::byte*>(src);
  if (has_avx2) copy_nt_avx2(d, s, bytes);
  else copy_nt_sse2(d, s, bytes);
#else
  std::memcpy(dst, src, bytes);
#endif
}

std::size_t page_size_bytes() noexcept {
  static const std::size_t page = [] {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t(4096);
#else
    const long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t(4096);
#endif
  }();
  return page;
}

std::size_t process_private_rss_bytes() noexcept {
#ifdef _WIN32
  return query_win_proc_mem().priv_bytes;
#elif defined(__linux__)
  std::size_t anon_kb = 0, shmem_kb = 0;
  bool got_anon = false, got_shmem = false;
  try {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("RssAnon:", 0) == 0) {
        anon_kb = static_cast<std::size_t>(std::strtoull(line.c_str() + 8, nullptr, 10));
        got_anon = true;
      } else if (line.rfind("RssShmem:", 0) == 0) {
        shmem_kb = static_cast<std::size_t>(std::strtoull(line.c_str() + 9, nullptr, 10));
        got_shmem = true;
      }
      if (got_anon && got_shmem) break;
    }
  } catch (...) {
  }
  constexpr std::size_t k_max_kb = std::numeric_limits<std::size_t>::max() >> 10;
  const std::size_t sum_kb = anon_kb > k_max_kb - shmem_kb ? k_max_kb : (anon_kb + shmem_kb);
  return sum_kb << 10;
#else
  return 0;
#endif
}

namespace {

HostCapacity read_host_capacity(bool live) noexcept {
  HostMemInfo info{};
  detail::CgroupMemCap cg;
  std::size_t cma_total_bytes = 0;
#ifdef _WIN32
  MEMORYSTATUSEX st{sizeof(st)};
  if (GlobalMemoryStatusEx(&st)) {
    info.total_bytes = std::size_t(st.ullTotalPhys);
    info.commit_available_bytes = detail::windows_commit_available_bytes(
        std::size_t(st.ullAvailPageFile), query_pagefile_growth_bytes());
    const std::size_t raw = std::size_t(st.ullAvailPhys);
    const std::size_t reclaim = live ? 0 : query_reclaimable_ws_bytes();
    info.reclaimable_ws_bytes = info.total_bytes > raw ? std::min(reclaim, info.total_bytes - raw) : 0;
    info.available_bytes = raw + info.reclaimable_ws_bytes;
  }
#else
  const LinuxMemInfo lm = read_proc_meminfo();
  cma_total_bytes = lm.cma_total;
  const std::size_t avail_adj = detail::apply_linux_cma_free_adjustment(
      lm.available, detail::CmaMemInfo{lm.cma_total, lm.cma_free, lm.has_cma_total});
  info = {lm.total, avail_adj, avail_adj, 0};
#ifdef __linux__
  if (live && read_cgroup_u64("/proc/sys/vm/overcommit_memory") == 2) {
    if (!lm.commit_limit || !lm.committed) return {};
    info.commit_available_bytes = vram::sat_sub(*lm.commit_limit, *lm.committed);
  }
  cg = detail::read_cgroup_v2_mem_at("/proc/self/cgroup", "/sys/fs/cgroup");
  if (cg.limit == std::numeric_limits<std::size_t>::max())
    cg = detail::read_cgroup_v1_mem_at("/proc/self/cgroup", "/sys/fs/cgroup",
                                       info.total_bytes > 0 ? info.total_bytes : std::numeric_limits<std::size_t>::max());
#endif
#endif
  return detail::finalize_host_capacity(info, cg, cma_total_bytes, host_ram_budget_bytes(),
                                        process_private_rss_bytes(), parse_env_mb_bytes("TELA_HOST_PIN_LIMIT_MB"),
                                        live, is_wddm_host());
}

}  // namespace

HostCapacity host_capacity() noexcept { return read_host_capacity(true); }
HostMemInfo host_mem_info() noexcept { return read_host_capacity(false).memory; }

HostBudget probe_host_budget(bool allow_pin, std::optional<std::size_t> dxgi_non_local_budget_bytes) noexcept {
  const HostCapacity cap = read_host_capacity(false);
  const auto explicit_limit = parse_env_mb_bytes("TELA_HOST_PIN_LIMIT_MB");
  const std::size_t pinned = currently_pinned_bytes();
  HostMemInfo pin_mem = cap.memory;
  if (cap.budget_cap_bytes > 0 && pin_mem.total_bytes > 0)
    pin_mem.total_bytes = std::min(pin_mem.total_bytes, cap.budget_cap_bytes);
  std::size_t pin_free =
      host_pin_free_bytes(pin_mem, pinned, explicit_limit, k_is_windows, is_wsl(), dxgi_non_local_budget_bytes);
  if (!explicit_limit.has_value()) pin_free = std::min(pin_free, vram::sat_sub(cap.pin_limit_bytes, pinned));
  return {
      .total_bytes = cap.memory.total_bytes,
      .avail_bytes = cap.memory.effective_available_bytes(),
      .pin_free_bytes = pin_free,
      .allow_pin = allow_pin && (explicit_limit.value_or(cap.pin_limit_bytes) > 0),
      .budget_cap_bytes = cap.budget_cap_bytes,
  };
}

HostRangeResidency host_range_residency(const void* ptr, std::size_t bytes) noexcept {
  HostRangeResidency out{};
  if (!ptr || bytes == 0) return out;
  const std::size_t pg = page_size_bytes();
  const auto start = reinterpret_cast<std::uintptr_t>(ptr);
  const auto mask = static_cast<std::uintptr_t>(pg - 1);
  constexpr auto k_max = std::numeric_limits<std::uintptr_t>::max();
  if (bytes > k_max - start || start > k_max - mask) return out;
  const std::uintptr_t lo = (start + mask) & ~mask;
  const std::uintptr_t hi = (start + bytes) & ~mask;
  if (hi <= lo) return out;
#ifdef _WIN32
  // PSAPI_WORKING_SET_EX_INFORMATION ABI layout (x64 sizeof == 16, attributes bit 0 = Valid).
  struct WsExInfo {
    PVOID addr;
    ULONG_PTR attrs;
  };
#  if defined(_M_X64) || defined(__x86_64__)
  static_assert(sizeof(WsExInfo) == 16);
#  endif
  using QueryWsExFn = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);
  static const QueryWsExFn query_ws_ex = []() noexcept -> QueryWsExFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<QueryWsExFn>(GetProcAddress(k32, "K32QueryWorkingSetEx")) : nullptr;
  }();
  constexpr std::size_t k_chunk = 1024;
  WsExInfo batch[k_chunk];
  HANDLE proc = GetCurrentProcess();
  for (std::uintptr_t cur = lo; cur < hi;) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi)) || mbi.RegionSize == 0) break;
    const auto base = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress);
    const std::uintptr_t end = mbi.RegionSize > k_max - base ? k_max : base + mbi.RegionSize;
    const std::uintptr_t step = std::min(hi, end) & ~mask;
    if (step <= cur) break;
    if (mbi.State == MEM_COMMIT) {
      out.committed_bytes += static_cast<std::size_t>(step - cur);
      for (std::uintptr_t p = cur; query_ws_ex && p < step;) {
        const std::size_t n = std::min(static_cast<std::size_t>((step - p) / pg), k_chunk);
        for (std::size_t i = 0; i < n; ++i) batch[i] = {reinterpret_cast<PVOID>(p + i * pg), 0};
        if (!query_ws_ex(proc, batch, static_cast<DWORD>(n * sizeof(WsExInfo)))) break;
        for (std::size_t i = 0; i < n; ++i) out.resident_bytes += (batch[i].attrs & ULONG_PTR(1)) ? pg : 0;
        p += n * pg;
      }
    }
    cur = step;
  }
#elif defined(__linux__)
  constexpr std::size_t k_chunk = 4096;
  unsigned char vec[k_chunk];
  std::size_t pages = 0;
  for (std::uintptr_t cur = lo; cur < hi;) {
    const std::size_t n = std::min(static_cast<std::size_t>((hi - cur) / pg), k_chunk);
    if (::mincore(reinterpret_cast<void*>(cur), n * pg, vec) != 0) break;
    for (std::size_t i = 0; i < n; ++i) pages += vec[i] & 1u;
    cur += n * pg;
  }
  out.resident_bytes = out.committed_bytes = pages * pg;
#endif
  return out;
}

std::size_t host_ram_env_bytes() noexcept { return parse_budget_env_str(env_var("TELA_RAM_BUDGET")).value_or(0); }
std::size_t checked_rgb_bytes(int frames, int height, int width) {
  if (frames <= 0 || height <= 0 || width <= 0) throw std::invalid_argument("checked_rgb_bytes: dimensions must be positive");
  return checked::mul(frames, checked::mul(checked::mul(height, width), 3u));
}

bool prefers_nvme_spill(std::size_t need_bytes) noexcept { return plan_host_tier(need_bytes, 0, probe_host_budget(false)) == HostTier::disk; }
bool prefers_parallel_direct() noexcept { return k_is_windows; }
bool supports_vmm_ram_parking() noexcept { return detail::supports_vmm_ram_parking(k_is_linux, is_wsl()); }
bool has_translating_gpu_iommu() noexcept {
#if defined(__linux__)
  static const bool has_translating = detail::sysfs_gpu_iommu_is_translating("/sys/bus/pci/devices");
  return has_translating;
#else
  return false;
#endif
}

namespace detail {

HostCapacity finalize_host_capacity(HostMemInfo info, const CgroupMemCap& cg, std::size_t cma_total_bytes,
                                    std::size_t budget_cap_bytes, std::size_t process_rss_bytes,
                                    std::optional<std::size_t> pin_limit_override_bytes, bool live,
                                    bool wddm_host) noexcept {
  HostCapacity host{};
  const std::size_t host_raw_total = info.total_bytes;
  if (cg.limit < std::numeric_limits<std::size_t>::max()) {
    host.cgroup_available_bytes = cg.available;
    if (!live) {
      info.total_bytes = info.total_bytes > 0 ? std::min(info.total_bytes, cg.limit) : cg.limit;
      const std::size_t max_avail = std::min(info.total_bytes, cg.available);
      info.available_bytes = std::min(info.available_bytes, max_avail);
      info.commit_available_bytes = std::min(info.commit_available_bytes, max_avail);
      info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
    }
  }
  if (budget_cap_bytes > 0) {
    host.budget_cap_bytes = budget_cap_bytes;
    if (!live) apply_ram_budget_cap(info, vram::sat_sub(budget_cap_bytes, process_rss_bytes));
  }
  const std::size_t cg_tot = info.total_bytes > 0
                                 ? std::min(info.total_bytes, cg.limit)
                                 : (cg.limit < std::numeric_limits<std::size_t>::max() ? cg.limit : 0);
  const std::size_t eff_tot =
      (host.budget_cap_bytes > 0 && cg_tot > 0) ? std::min(cg_tot, host.budget_cap_bytes) : cg_tot;
  const bool host_total_known = host_raw_total > 0 || cg_tot > 0;
  const std::size_t non_cma_host = host_raw_total > 0 ? pin_limit_base_bytes(host_raw_total, cma_total_bytes) : eff_tot;
  const std::size_t pin_base = host_total_known ? std::min(non_cma_host, eff_tot) : 0;
  if (pin_limit_override_bytes.has_value()) {
    host.pin_limit_bytes = *pin_limit_override_bytes;
  } else if (!host_total_known) {
    host.pin_limit_bytes = std::numeric_limits<std::size_t>::max();
  } else {
    host.pin_limit_bytes = pin_base == 0 ? 0 : host_pin_limit_for_total(pin_base, wddm_host);
  }
  host.pin_headroom_bytes = host_reserve_bytes(eff_tot);
  host.memory = info;
  return host;
}

CmaMemInfo parse_proc_meminfo_cma_bytes(std::string_view meminfo) noexcept {
  constexpr std::size_t k_max_kib = std::numeric_limits<std::size_t>::max() / 1024u;
  auto parse_kib = [&](std::string_view rest) noexcept -> std::optional<std::size_t> {
    const std::string_view trimmed = parse::trim(rest);
    const std::size_t sp = trimmed.find_first_of(" \t");
    if (const auto kib = parse_u64(sp == std::string_view::npos ? trimmed : trimmed.substr(0, sp))) {
      return *kib > k_max_kib ? std::numeric_limits<std::size_t>::max() : (*kib * 1024u);
    }
    return std::nullopt;
  };
  CmaMemInfo out{};
  for (std::size_t pos = 0; pos < meminfo.size();) {
    const std::size_t nl = meminfo.find('\n', pos);
    std::string_view line = meminfo.substr(pos, (nl == std::string_view::npos ? meminfo.size() : nl) - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.starts_with("CmaTotal:")) {
      if (const auto bytes = parse_kib(line.substr(9))) {
        out.total_bytes = *bytes;
        out.has_total = true;
      }
    } else if (line.starts_with("CmaFree:")) {
      if (const auto bytes = parse_kib(line.substr(8))) out.free_bytes = *bytes;
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  return out;
}

std::optional<wchar_t> pagefile_drive(std::wstring_view nt_path) noexcept {
  const std::size_t c = nt_path.find(L":\\");
  if (c == std::wstring_view::npos || c == 0 || (c >= 2 && nt_path[c - 2] != L'\\')) return std::nullopt;
  const wchar_t ch = nt_path[c - 1];
  if (ch >= L'a' && ch <= L'z') return static_cast<wchar_t>(ch - L'a' + L'A');
  return (ch >= L'A' && ch <= L'Z') ? std::optional<wchar_t>(ch) : std::nullopt;
}

std::size_t pagefile_growth_bytes(std::span<const Pagefile> files) noexcept {
  std::size_t growth = 0;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const wchar_t drv = files[i].drive;
    auto same = [drv](const Pagefile& f) noexcept { return f.drive == drv; };
    if (std::any_of(files.begin(), files.begin() + std::ptrdiff_t(i), same)) continue;
    std::size_t room = 0;
    for (const Pagefile& f : files.subspan(i)) if (same(f)) room = vram::sat_add(room, vram::sat_sub(f.max_bytes, f.size_bytes));
    growth = vram::sat_add(growth, std::min(room, vram::sat_sub(files[i].drive_free_bytes, k_pagefile_reserve_bytes)));
  }
  return growth;
}

CgroupMemCap read_cgroup_v2_mem_at(const fs::path& proc_cgroup_path, const fs::path& cgroup_root) noexcept {
  CgroupMemCap cap;
  try {
    std::ifstream cg(proc_cgroup_path);
    std::string rel;
    bool found = false;
    for (std::string line; std::getline(cg, line);) {
      if (line.rfind("0::", 0) == 0) { rel = line.substr(3); found = true; break; }
    }
    std::vector<fs::path> dirs;
    if (!found || !cgroup_chain(cgroup_root, rel, dirs)) return cap;
    for (std::size_t i = dirs.size(); i > 0; --i) {
      const fs::path& dir = dirs[i - 1];
      auto lim = read_cgroup_u64(dir / "memory.max");
      if (const auto high = read_cgroup_u64(dir / "memory.high")) lim = lim ? std::min(*lim, *high) : high;
      if (!lim) continue;
      cap.limit = std::min(cap.limit, *lim);
      const std::size_t cur = read_cgroup_u64(dir / "memory.current").value_or(0);
      const std::size_t reclaim = read_cgroup_reclaimable_file(dir / "memory.stat", true);
      cap.available = std::min(cap.available, vram::sat_sub(*lim, vram::sat_sub(cur, reclaim)));
    }
  } catch (...) {}
  return cap;
}

CgroupMemCap read_cgroup_v1_mem_at(const fs::path& proc_cgroup_path, const fs::path& cgroup_root,
                                   std::size_t host_total_bytes) noexcept {
  CgroupMemCap cap;
  constexpr std::size_t k_unlimited = std::size_t(1) << 60;
  try {
    std::ifstream cg(proc_cgroup_path);
    std::string rel;
    bool found = false;
    for (std::string line; std::getline(cg, line);) {
      const std::size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? std::string::npos : line.find(':', c1 + 1);
      if (c2 != std::string::npos && cgroup_controllers_has_memory(std::string_view(line.data() + c1 + 1, c2 - c1 - 1))) {
        rel = line.substr(c2 + 1);
        found = true;
        break;
      }
    }
    if (!found) return cap;
    std::error_code ec;
    fs::path root_dir = cgroup_root / "memory";
    if (!fs::is_directory(root_dir, ec) || ec) root_dir = cgroup_root;
    std::vector<fs::path> dirs;
    if (!cgroup_chain(root_dir, rel, dirs)) return cap;
    for (std::size_t i = dirs.size(); i > 0; --i) {
      const fs::path& dir = dirs[i - 1];
      if (const auto lim = read_cgroup_u64(dir / "memory.limit_in_bytes");
          lim && *lim > 0 && *lim < k_unlimited && *lim < host_total_bytes) {
        cap.limit = std::min(cap.limit, *lim);
        const std::size_t cur = read_cgroup_u64(dir / "memory.usage_in_bytes").value_or(0);
        const std::size_t reclaim = read_cgroup_reclaimable_file(dir / "memory.stat", false);
        cap.available = std::min(cap.available, vram::sat_sub(*lim, vram::sat_sub(cur, reclaim)));
      }
    }
  } catch (...) {}
  return cap;
}

}

std::size_t host_pin_headroom_bytes() noexcept { return host_capacity().pin_headroom_bytes; }

std::optional<std::size_t> windows_dxgi_non_local_budget_bytes(const std::array<char, 8>& luid,
                                                               std::uint32_t node_mask) noexcept {
#ifdef _WIN32
  if (node_mask == 0) return std::nullopt;
  using CreateFn = HRESULT(WINAPI*)(REFIID, void**);
  static const CreateFn create_factory = []() noexcept -> CreateFn {
    void* lib = load_library("dxgi.dll");
    return lib ? reinterpret_cast<CreateFn>(load_symbol(lib, "CreateDXGIFactory1")) : nullptr;
  }();
  if (!create_factory) return std::nullopt;
  LUID target_luid{};
  static_assert(sizeof(target_luid) == sizeof(luid));
  std::memcpy(&target_luid, luid.data(), sizeof(target_luid));
  UINT node = 0;
  for (std::uint32_t m = node_mask; (m & 1u) == 0u; m >>= 1u) ++node;
  struct ComRelease { IUnknown* p = nullptr; ~ComRelease() noexcept { if (p) p->Release(); } };
  IDXGIFactory4* factory = nullptr;
  if (FAILED(create_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) return std::nullopt;
  const ComRelease fg{factory};
  IDXGIAdapter3* adapter = nullptr;
  if (FAILED(factory->EnumAdapterByLuid(target_luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter))) || !adapter)
    return std::nullopt;
  const ComRelease ag{adapter};
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  if (FAILED(adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) return std::nullopt;
  const std::uint64_t rem = info.Budget > info.CurrentUsage ? (info.Budget - info.CurrentUsage) : 0ULL;
  constexpr auto k_max_sz = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
  return static_cast<std::size_t>(rem > k_max_sz ? k_max_sz : rem);
#else
  (void)luid; (void)node_mask;
  return std::nullopt;
#endif
}

void trim_working_set(std::size_t min_reclaimable_bytes) noexcept {
#ifdef _WIN32
  if (min_reclaimable_bytes > 0 && query_reclaimable_ws_bytes() < min_reclaimable_bytes) return;
  (void)::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#else
  (void)min_reclaimable_bytes;
#endif
}

}
