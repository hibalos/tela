#include "common/test_support.h"
#include "core/os.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

namespace {

void write_text(const fs::path& path, std::string_view content) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  require(static_cast<bool>(out), "write synthetic cgroup file");
}

void test_live_topology() {
  const os::CpuTopology topo = os::probe_cpu_topology();
  require(topo.logical_cpus >= 1, "logical_cpus >= 1");
  require(topo.usable_physical_cores >= 1, "usable_physical_cores >= 1");
  require(topo.usable_physical_cores <= topo.logical_cpus, "usable_physical_cores <= logical_cpus");
  require(topo.cgroup_cpu_quota >= 0, "cgroup_cpu_quota >= 0");
  if (topo.cgroup_cpu_quota > 0) {
    require(topo.usable_physical_cores <= topo.cgroup_cpu_quota, "usable_physical_cores <= cgroup_cpu_quota");
  }
}

void test_cgroup_v2_parser() {
  require(os::detail::parse_cgroup_cpu_quota("200000 100000") == 2, "200000/100000 -> 2");
  require(os::detail::parse_cgroup_cpu_quota("50000 100000") == 1, "50000/100000 -> 1");
  require(os::detail::parse_cgroup_cpu_quota("max 100000") == 0, "max 100000 -> 0");
  require(os::detail::parse_cgroup_cpu_quota("250000 100000\n") == 2, "250000/100000 -> 2");
  require(os::detail::parse_cgroup_cpu_quota("  400000\t100000  \r\n") == 4, "tab-separated 400000/100000 -> 4");
  require(os::detail::parse_cgroup_cpu_quota("0 100000") == 0, "zero quota -> 0");
  require(os::detail::parse_cgroup_cpu_quota("-1 100000") == 0, "negative quota -> 0");
  require(os::detail::parse_cgroup_cpu_quota("200000 0") == 0, "zero period -> 0");
  require(os::detail::parse_cgroup_cpu_quota("200000 -100") == 0, "negative period -> 0");
  require(os::detail::parse_cgroup_cpu_quota("") == 0, "empty -> 0");
  require(os::detail::parse_cgroup_cpu_quota("max") == 0, "single token -> 0");
  require(os::detail::parse_cgroup_cpu_quota("abc 100000") == 0, "non-numeric quota -> 0");
  require(os::detail::parse_cgroup_cpu_quota("200000 abc") == 0, "non-numeric period -> 0");
}

void test_cgroup_v1_parser() {
  require(os::detail::parse_cgroup_v1_cpu_quota("200000", "100000") == 2, "v1 200000/100000 -> 2");
  require(os::detail::parse_cgroup_v1_cpu_quota("50000", "100000") == 1, "v1 50000/100000 -> 1");
  require(os::detail::parse_cgroup_v1_cpu_quota("-1", "100000") == 0, "v1 -1 -> 0");
  require(os::detail::parse_cgroup_v1_cpu_quota("0", "100000") == 0, "v1 0 -> 0");
  require(os::detail::parse_cgroup_v1_cpu_quota("200000", "0") == 0, "v1 period 0 -> 0");
  require(os::detail::parse_cgroup_v1_cpu_quota("bad", "100000") == 0, "v1 bad -> 0");
}

void test_cgroup_tree_walk() {
  const fs::path root = check::scratch("os_cpu_topology_cgroup");
  std::error_code ec;
  fs::remove_all(root, ec);

  const fs::path v2_root = root / "v2";
  const fs::path v2_proc = root / "proc_v2";
  write_text(v2_proc, "0::/parent/child\n");
  write_text(v2_root / "parent" / "cpu.max", "400000 100000\n");
  write_text(v2_root / "parent" / "child" / "cpu.max", "200000 100000\n");
  require(os::detail::read_cgroup_cpu_quota_at(v2_proc, v2_root) == 2, "v2 child tightens to 2");

  write_text(v2_root / "parent" / "child" / "cpu.max", "max 100000\n");
  require(os::detail::read_cgroup_cpu_quota_at(v2_proc, v2_root) == 4, "v2 inherits parent quota 4");

  write_text(v2_root / "parent" / "cpu.max", "max 100000\n");
  require(os::detail::read_cgroup_cpu_quota_at(v2_proc, v2_root) == 0, "v2 unlimited -> 0");

  const fs::path v1_root = root / "v1";
  const fs::path v1_proc = root / "proc_v1";
  write_text(v1_proc, "4:cpu,cpuacct:/box\n");
  write_text(v1_root / "cpu,cpuacct" / "box" / "cpu.cfs_quota_us", "300000\n");
  write_text(v1_root / "cpu,cpuacct" / "box" / "cpu.cfs_period_us", "100000\n");
  require(os::detail::read_cgroup_cpu_quota_at(v1_proc, v1_root) == 3, "v1 quota 3");

  write_text(v1_root / "cpu,cpuacct" / "box" / "cpu.cfs_quota_us", "-1\n");
  require(os::detail::read_cgroup_cpu_quota_at(v1_proc, v1_root) == 0, "v1 unlimited -> 0");

  const fs::path evil_proc = root / "proc_evil";
  write_text(root / "cpu.max", "100000 100000\n");
  write_text(evil_proc, "0::/parent/../../escape\n");
  require(os::detail::read_cgroup_cpu_quota_at(evil_proc, v2_root) == 0, "v2 '..' path traversal rejected");
  write_text(evil_proc, "4:cpu:/../escape\n");
  require(os::detail::read_cgroup_cpu_quota_at(evil_proc, v1_root) == 0, "v1 '..' path traversal rejected");

  fs::remove_all(root, ec);
}

}  // namespace

int main() {
  return check::run("os_cpu_topology", [] {
    test_live_topology();
    test_cgroup_v2_parser();
    test_cgroup_v1_parser();
    test_cgroup_tree_walk();
  });
}
