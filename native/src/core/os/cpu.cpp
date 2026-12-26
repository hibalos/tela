#include "core/os.h"

#include "core/parse.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sched.h>
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

std::optional<std::int64_t> parse_i64(std::string_view text) noexcept {
  text = parse::trim(text);
  if (text.empty()) return std::nullopt;
  std::int64_t val = 0;
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, val);
  if (ec != std::errc{} || ptr != end) return std::nullopt;
  return val;
}

std::optional<std::string> read_first_line(const fs::path& path) noexcept {
  try {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line)) return std::nullopt;
    return line;
  } catch (...) {
    return std::nullopt;
  }
}

int quota_cores(std::int64_t quota_us, std::int64_t period_us) noexcept {
  if (quota_us <= 0 || period_us <= 0) return 0;
  const std::int64_t cores = quota_us / period_us;
  return static_cast<int>(std::clamp<std::int64_t>(cores, 1, std::numeric_limits<int>::max()));
}

bool cgroup_has_controller(std::string_view controllers, std::string_view wanted) noexcept {
  for (std::size_t pos = 0; pos <= controllers.size();) {
    const std::size_t next = controllers.find(',', pos);
    const std::size_t len = (next == std::string_view::npos) ? (controllers.size() - pos) : (next - pos);
    if (controllers.substr(pos, len) == wanted) return true;
    if (next == std::string_view::npos) break;
    pos = next + 1;
  }
  return false;
}

bool has_parent_traversal(std::string_view rel) noexcept {
  for (std::size_t pos = 0; pos <= rel.size();) {
    const std::size_t next = rel.find_first_of("/\\", pos);
    const std::size_t len = (next == std::string_view::npos) ? (rel.size() - pos) : (next - pos);
    if (rel.substr(pos, len) == "..") return true;
    if (next == std::string_view::npos) break;
    pos = next + 1;
  }
  return false;
}

#if defined(__linux__)
std::optional<int> read_sysfs_int(const fs::path& path) noexcept {
  const auto line = read_first_line(path);
  if (!line) return std::nullopt;
  const auto val = parse_i64(*line);
  if (!val || *val < std::numeric_limits<int>::min() || *val > std::numeric_limits<int>::max()) return std::nullopt;
  return static_cast<int>(*val);
}

CpuTopology probe_cpu_topology_linux() noexcept {
  try {
    cpu_set_t allowed{};
    CPU_ZERO(&allowed);
    const bool has_affinity = (::sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

    std::set<std::pair<int, int>> usable_cores;
    int logical = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(fs::path("/sys/devices/system/cpu"), ec)) {
      if (ec) break;
      const std::string name = parse::utf8_from_path(entry.path().filename());
      if (name.size() <= 3 || !name.starts_with("cpu") || std::isdigit(static_cast<unsigned char>(name[3])) == 0) {
        continue;
      }
      const auto id_opt = parse_i64(std::string_view(name).substr(3));
      if (!id_opt || *id_opt < 0 || *id_opt >= CPU_SETSIZE) continue;
      const int cpu_id = static_cast<int>(*id_opt);
      if (const auto online = read_sysfs_int(entry.path() / "online"); online && *online == 0) continue;
      ++logical;
      if (!has_affinity || CPU_ISSET(cpu_id, &allowed) != 0) {
        const int pkg_id = read_sysfs_int(entry.path() / "topology/physical_package_id").value_or(0);
        const int core_id = read_sysfs_int(entry.path() / "topology/core_id").value_or(cpu_id);
        usable_cores.emplace(pkg_id, core_id);
      }
    }

    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    CpuTopology topo{};
    topo.logical_cpus = logical > 0 ? logical : hw;
    topo.usable_physical_cores =
        !usable_cores.empty() ? static_cast<int>(usable_cores.size())
                              : (has_affinity && CPU_COUNT(&allowed) > 0 ? CPU_COUNT(&allowed) : topo.logical_cpus);
    topo.usable_physical_cores = std::clamp(topo.usable_physical_cores, 1, topo.logical_cpus);
    topo.cgroup_cpu_quota = detail::read_cgroup_cpu_quota_at("/proc/self/cgroup", "/sys/fs/cgroup");
    if (topo.cgroup_cpu_quota > 0) {
      topo.usable_physical_cores = std::max(1, std::min(topo.usable_physical_cores, topo.cgroup_cpu_quota));
    }
    return topo;
  } catch (...) {
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    return CpuTopology{hw, hw, 0};
  }
}
#elif defined(_WIN32)
CpuTopology probe_cpu_topology_windows() noexcept {
  try {
    DWORD len = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<std::byte> buf(len);
    if (len == 0 || !GetLogicalProcessorInformationEx(
                        RelationProcessorCore,
                        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
      const int hw = std::max(1, static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)));
      return CpuTopology{hw, hw, 0};
    }

    USHORT group_count = 0;
    (void)GetProcessGroupAffinity(GetCurrentProcess(), &group_count, nullptr);
    std::vector<USHORT> proc_groups(group_count);
    if (group_count > 0 && !GetProcessGroupAffinity(GetCurrentProcess(), &group_count, proc_groups.data())) {
      proc_groups.clear();
    } else {
      proc_groups.resize(group_count);
    }
    DWORD_PTR proc_mask = 0;
    DWORD_PTR sys_mask = 0;
    const bool single_mask =
        (proc_groups.size() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) &&
         proc_mask != 0);

    auto core_allowed = [&](WORD group, KAFFINITY mask) noexcept -> bool {
      if (proc_groups.empty()) return mask != 0;
      for (USHORT pg : proc_groups) {
        if (pg != group) continue;
        const std::uint64_t allowed = single_mask ? static_cast<std::uint64_t>(proc_mask) : ~std::uint64_t{0};
        return (static_cast<std::uint64_t>(mask) & allowed) != 0;
      }
      return false;
    };

    int logical = 0;
    int usable = 0;
    constexpr std::size_t k_header_bytes = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    std::size_t off = 0;
    while (off + k_header_bytes <= len) {
      const auto* rec = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
      if (rec->Size < k_header_bytes || off + rec->Size > len) break;
      if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
        const std::size_t groups_off = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor.GroupMask);
        bool any_allowed = false;
        for (WORD gi = 0; gi < rec->Processor.GroupCount; ++gi) {
          if (groups_off + static_cast<std::size_t>(gi + 1) * sizeof(GROUP_AFFINITY) > rec->Size) break;
          const auto& gm = rec->Processor.GroupMask[gi];
          logical += std::popcount(static_cast<std::uint64_t>(gm.Mask));
          if (core_allowed(gm.Group, gm.Mask)) any_allowed = true;
        }
        if (any_allowed) ++usable;
      }
      off += rec->Size;
    }
    const int hw = std::max(1, static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)));
    const int resolved_logical = logical > 0 ? logical : hw;
    const int resolved_usable = usable > 0 ? std::clamp(usable, 1, resolved_logical) : resolved_logical;
    return CpuTopology{resolved_logical, resolved_usable, 0};
  } catch (...) {
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    return CpuTopology{hw, hw, 0};
  }
}
#endif

}  // namespace

namespace detail {

int parse_cgroup_cpu_quota(std::string_view cpu_max_line) noexcept {
  const std::string_view trimmed = parse::trim(cpu_max_line);
  const std::size_t sep = trimmed.find_first_of(" \t");
  if (sep == std::string_view::npos) return 0;
  const std::string_view quota_tok = trimmed.substr(0, sep);
  if (quota_tok == "max") return 0;
  const auto quota_us = parse_i64(quota_tok);
  const auto period_us = parse_i64(trimmed.substr(sep + 1));
  if (!quota_us || !period_us) return 0;
  return quota_cores(*quota_us, *period_us);
}

int parse_cgroup_v1_cpu_quota(std::string_view quota_us_text, std::string_view period_us_text) noexcept {
  const auto quota_us = parse_i64(quota_us_text);
  const auto period_us = parse_i64(period_us_text);
  if (!quota_us || !period_us) return 0;
  return quota_cores(*quota_us, *period_us);
}

int read_cgroup_cpu_quota_at(const fs::path& proc_cgroup_path, const fs::path& cgroup_root) noexcept {
  try {
    std::ifstream proc_cg(proc_cgroup_path);
    if (!proc_cg) return 0;
    std::string v2_rel;
    std::string v1_rel;
    for (std::string line; std::getline(proc_cg, line);) {
      const std::size_t c1 = line.find(':');
      if (c1 == std::string::npos) continue;
      const std::size_t c2 = line.find(':', c1 + 1);
      if (c2 == std::string::npos) continue;
      const std::string_view controllers = std::string_view(line).substr(c1 + 1, c2 - c1 - 1);
      const std::string_view rel = parse::trim(std::string_view(line).substr(c2 + 1));
      if (controllers.empty()) v2_rel = std::string(rel);
      else if (cgroup_has_controller(controllers, "cpu")) v1_rel = std::string(rel);
    }

    int best_quota = 0;
    auto tighten = [&](int q) noexcept {
      if (q > 0) best_quota = (best_quota == 0) ? q : std::min(best_quota, q);
    };

    if (!v2_rel.empty() && !has_parent_traversal(v2_rel)) {
      std::string rel = v2_rel;
      while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
      fs::path cur = rel.empty() ? cgroup_root : (cgroup_root / parse::path_from_utf8(rel));
      for (int depth = 0; depth < 64; ++depth) {
        if (const auto line = read_first_line(cur / "cpu.max")) tighten(parse_cgroup_cpu_quota(*line));
        if (cur == cgroup_root || !cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
      }
    }
    if (best_quota == 0 && !v1_rel.empty() && !has_parent_traversal(v1_rel)) {
      const std::array<fs::path, 4> roots = {
          cgroup_root / "cpu",
          cgroup_root / "cpu,cpuacct",
          cgroup_root / "cpuacct,cpu",
          cgroup_root,
      };
      std::string rel = v1_rel;
      while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
      std::error_code ec;
      for (const fs::path& root : roots) {
        if (!fs::is_directory(root, ec) || ec) continue;
        fs::path cur = rel.empty() ? root : (root / parse::path_from_utf8(rel));
        for (int depth = 0; depth < 64; ++depth) {
          const auto q_line = read_first_line(cur / "cpu.cfs_quota_us");
          const auto p_line = read_first_line(cur / "cpu.cfs_period_us");
          if (q_line && p_line) tighten(parse_cgroup_v1_cpu_quota(*q_line, *p_line));
          if (cur == root || !cur.has_parent_path() || cur == cur.parent_path()) break;
          cur = cur.parent_path();
        }
        if (best_quota > 0) break;
      }
    }
    return best_quota;
  } catch (...) {
    return 0;
  }
}

}  // namespace detail

CpuTopology probe_cpu_topology() noexcept {
#if defined(__linux__)
  return probe_cpu_topology_linux();
#elif defined(_WIN32)
  return probe_cpu_topology_windows();
#else
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  return CpuTopology{hw, hw, 0};
#endif
}

}  // namespace tela::os
