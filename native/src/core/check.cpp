#include "core/check.h"
#include "core/admission.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace tela {
namespace {

constexpr std::size_t k_max_oom_procs = 8;
constexpr std::size_t k_max_proc_name = 48;
constexpr std::uint64_t k_min_context_mib = 512;
constexpr std::uint64_t k_min_other_proc_mib = 512;
constexpr int k_smi_timeout_ms = 5000;

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
  return s;
}

std::vector<std::string_view> split_csv(std::string_view line) {
  std::vector<std::string_view> out;
  std::size_t pos = 0;
  while (pos <= line.size()) {
    const std::size_t comma = line.find(',', pos);
    const std::size_t end = comma == std::string_view::npos ? line.size() : comma;
    out.push_back(trim(line.substr(pos, end - pos)));
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

bool parse_u64(std::string_view s, std::uint64_t& out) {
  s = trim(s);
  if (s.empty()) return false;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  return ec == std::errc{} && ptr == s.data() + s.size();
}

bool parse_mib(std::string_view s, std::uint64_t& out) {
  std::uint64_t mib = 0;
  if (!parse_u64(s, mib) || mib >= std::numeric_limits<std::uint32_t>::max()) return false;
  out = mib;
  return true;
}

std::vector<std::string> run_lines(const std::vector<std::string>& args) {
  std::vector<std::string> lines;
  try {
    os::Process proc(args, false, true);
    const auto bytes = proc.read_all(k_smi_timeout_ms);
    const int code = proc.finish(k_smi_timeout_ms);
    if (code != 0) throw std::runtime_error("exit code " + std::to_string(code));
    std::istringstream input(std::string(bytes.begin(), bytes.end()));
    for (std::string line; std::getline(input, line);) {
      if (!parse::is_valid_utf8(line)) {
        if (std::string utf8 = os::system_acp_to_utf8(line); !utf8.empty() && parse::is_valid_utf8(utf8))
          line = std::move(utf8);
      }
      lines.push_back(std::move(line));
    }
  } catch (const std::exception& e) {
    const char* label = args.size() > 1 ? args[1].c_str() : (args.empty() ? "nvidia-smi" : args[0].c_str());
    std::fprintf(stderr, "[tela:warn] GPU monitoring (%s) unavailable: %s\n", label, e.what());
  }
  return lines;
}

std::string sanitize_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    const std::size_t n = parse::utf8_char_len(s, i);
    if (n > 0) {
      out.append(s.substr(i, n));
      i += n;
    } else {
      out.push_back('?');
      ++i;
    }
  }
  return out;
}

bool is_interpreter(std::string_view name) {
  const std::string low = parse::ascii_lower(name);
  return low == "python" || low == "python3" || low.starts_with("python3.") || low == "uv" || low == "node";
}

std::string readable_process_name(std::uint64_t pid, std::string_view fallback) {
  std::string name = short_process_name(fallback);
#if !defined(_WIN32) && !defined(__APPLE__)
  std::ifstream in("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
  if (in.is_open()) {
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::string> args;
    std::size_t start = 0;
    while (start < raw.size() && args.size() < 6) {
      const std::size_t nul = raw.find('\0', start);
      const std::size_t end = nul == std::string::npos ? raw.size() : nul;
      if (end > start) args.push_back(raw.substr(start, end - start));
      if (nul == std::string::npos) break;
      start = nul + 1;
    }
    if (!args.empty()) {
      std::size_t idx = 0;
      if (is_interpreter(short_process_name(args[0])) && args.size() > 1) {
        idx = 1;
        while (idx + 1 < args.size() && (args[idx] == "-m" || args[idx] == "-u" || args[idx].starts_with("-"))) ++idx;
      }
      name = short_process_name(args[idx]);
      if (idx + 1 < args.size() && !args[idx + 1].starts_with("-") && args[idx + 1].size() <= 20)
        name += " " + short_process_name(args[idx + 1]);
    }
  }
#endif
  if (name.size() > k_max_proc_name) {
    std::size_t cut = k_max_proc_name - 1;
    while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xC0u) == 0x80u) --cut;
    name = name.substr(0, cut) + "~";
  }
  return name;
}

std::string format_commas(std::uint64_t n) {
  const std::string digits = std::to_string(n);
  std::string out;
  out.reserve(digits.size() + digits.size() / 3);
  for (std::size_t i = 0; i < digits.size(); ++i) {
    if (i > 0 && ((digits.size() - i) % 3) == 0) out.push_back(',');
    out.push_back(digits[i]);
  }
  return out;
}

int visible_gpu_index(int device) {
  const std::string env = os::env_var("CUDA_VISIBLE_DEVICES");
  if (env.empty()) return device;
  const auto parts = split_csv(env);
  if (device >= 0 && std::size_t(device) < parts.size()) {
    std::uint64_t mapped = 0;
    if (parse_u64(parts[std::size_t(device)], mapped)) return int(mapped);
  }
  return device;
}

bool bus_id_matches(std::string_view cuda_bus, std::string_view smi_bus) {
  if (cuda_bus.empty() || smi_bus.empty()) return false;
  const std::string a = parse::ascii_lower(cuda_bus);
  const std::string b = parse::ascii_lower(smi_bus);
  return a == b || b.ends_with(a) || a.ends_with(b);
}

void query_vram_processes(int matched_phys, std::string_view matched_uuid, std::string_view smi,
                          GpuVramSnapshot& snap) {
  std::unordered_map<std::uint64_t, GpuProcess> by_pid;
  if (!matched_uuid.empty() && matched_phys >= 0) {
    const std::vector<std::string> apps_cmd = {
        std::string(smi), "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "-i", std::to_string(matched_phys), "--format=csv,noheader,nounits"};
    for (const std::string& line : run_lines(apps_cmd)) {
      const auto f = split_csv(line);
      if (f.size() < 4 || f[0] != matched_uuid) continue;
      std::uint64_t pid = 0, mib = 0;
      if (!parse_u64(f[1], pid)) continue;
      (void)parse_mib(f[3], mib);
      auto& entry = by_pid[pid];
      entry.pid = pid;
      entry.used_mib += mib;
      if (entry.name.empty()) entry.name = readable_process_name(pid, f[2]);
    }
  }

  std::uint64_t accounted = 0;
  for (const auto& [_, proc] : by_pid) accounted += proc.used_mib;
  if (matched_phys >= 0 && (by_pid.empty() || accounted + 256 < snap.used_mib)) {
    const std::vector<std::string> pmon_cmd = {
        std::string(smi), "pmon", "-i", std::to_string(matched_phys), "-c", "1", "-s", "m"};
    for (const std::string& line : run_lines(pmon_cmd)) {
      const std::string_view sv = trim(line);
      if (sv.empty() || sv.front() == '#') continue;
      std::istringstream iss{std::string(sv)};
      int gpu_idx = -1;
      std::string pid_s, type_s, fb_s, ccpm_s, cmd_s;
      if (!(iss >> gpu_idx >> pid_s >> type_s >> fb_s >> ccpm_s >> cmd_s)) continue;
      if (gpu_idx != matched_phys) continue;
      std::uint64_t pid = 0, fb = 0;
      if (!parse_u64(pid_s, pid) || !parse_mib(fb_s, fb) || fb == 0) continue;
      auto& entry = by_pid[pid];
      if (entry.pid == 0) {
        entry.pid = pid;
        entry.used_mib = fb;
        entry.name = readable_process_name(pid, cmd_s);
      } else if (entry.used_mib == 0) {
        entry.used_mib = fb;
      }
    }
  }

  snap.processes.reserve(by_pid.size());
  for (auto& [_, proc] : by_pid) snap.processes.push_back(std::move(proc));
  std::sort(snap.processes.begin(), snap.processes.end(), [](const GpuProcess& a, const GpuProcess& b) {
    return a.used_mib != b.used_mib ? a.used_mib > b.used_mib : a.pid < b.pid;
  });
}

GpuVramSnapshot query_vram(int device, bool include_processes = true) noexcept {
  char bus_buf[64] = {};
  if (cudaDeviceGetPCIBusId(bus_buf, sizeof(bus_buf), device) != cudaSuccess) {
    (void)cudaGetLastError();
    bus_buf[0] = '\0';
  }
  return gpu::detail::query_vram(device, bus_buf, "nvidia-smi", include_processes);
}

}

GpuVramSnapshot gpu::detail::query_vram(int device, std::string_view cuda_bus, std::string_view smi,
                                        bool include_processes) noexcept {
  GpuVramSnapshot snap;
  snap.device = device;
  try {
    const int phys_fallback = visible_gpu_index(device);
    int matched_phys = -1;
    std::string matched_uuid;
    const std::vector<std::string> gpu_cmd = {
        std::string(smi), "--query-gpu=index,pci.bus_id,uuid,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits"};
    for (const std::string& line : run_lines(gpu_cmd)) {
      const auto f = split_csv(line);
      if (f.size() < 7) continue;
      std::uint64_t idx = 0, used = 0, free = 0, total = 0;
      if (!parse_u64(f[0], idx)) continue;
      const bool match = !cuda_bus.empty() ? bus_id_matches(cuda_bus, f[1]) : (int(idx) == phys_fallback);
      if (!match) continue;
      matched_phys = int(idx);
      matched_uuid = std::string(f[2]);
      snap.name = parse::clean_gpu_name(f[3]);
      (void)parse_mib(f[4], used);
      (void)parse_mib(f[5], free);
      (void)parse_mib(f[6], total);
      snap.used_mib = used;
      snap.free_mib = free;
      snap.total_mib = total;
      break;
    }

    if (include_processes) query_vram_processes(matched_phys, matched_uuid, smi, snap);
  } catch (...) {
    return snap;
  }
  return snap;
}

std::string short_process_name(std::string_view raw) noexcept {
  try {
    raw = trim(raw);
    if (raw.empty()) return "?";
    std::string normalized;
    if (parse::is_valid_utf8(raw)) {
      normalized.assign(raw);
    } else {
      normalized = os::system_acp_to_utf8(raw);
      if (normalized.empty() || !parse::is_valid_utf8(normalized)) normalized = sanitize_utf8(raw);
    }
    const std::string_view view = trim(normalized);
    if (view.empty()) return "?";
    const std::size_t sep = view.find_last_of("/\\");
    if (sep == std::string_view::npos) return std::string(view);
    const std::string_view base = trim(view.substr(sep + 1));
    return base.empty() ? std::string(view) : std::string(base);
  } catch (...) {
    return "?";
  }
}

std::string format_oom(const GpuVramSnapshot& snap, std::string_view detail, std::uint64_t self_pid) {
  std::string out;
  const std::string gpu_label =
      snap.name.empty() ? std::format("GPU {}", snap.device) : std::format("GPU {} ({})", snap.device, snap.name);
  if (snap.total_mib > 0) {
    out = std::format("{} out of memory: {:.1f} / {:.1f} GiB free ({:.1f} GiB used)",
                      gpu_label, double(snap.free_mib) / 1024.0, double(snap.total_mib) / 1024.0,
                      double(snap.used_mib) / 1024.0);
  } else {
    out = std::format("{} out of memory", gpu_label);
  }
  if (!detail.empty()) out += std::format(" [{}]", detail);

  if (!snap.processes.empty()) {
    out += std::format("\n\n  top processes holding VRAM on GPU {}:\n", snap.device);
    out += std::format("    {:<9} {:>11}  {}\n", "PID", "VRAM", "PROCESS");
    const std::size_t shown = std::min(snap.processes.size(), k_max_oom_procs);
    std::uint64_t top_other_pid = 0;
    std::uint64_t top_other_mib = 0;
    for (std::size_t i = 0; i < shown; ++i) {
      const GpuProcess& p = snap.processes[i];
      const bool is_self = self_pid != 0 && p.pid == self_pid;
      if (!is_self && top_other_pid == 0) top_other_pid = p.pid, top_other_mib = p.used_mib;
      const std::string vram = p.used_mib > 0 ? (format_commas(p.used_mib) + " MiB") : "n/a";
      const std::string pname = is_self ? (p.name + " (this process)") : p.name;
      out += std::format("    {:<9} {:>11}  {}\n", p.pid, vram, pname);
    }
    if (snap.processes.size() > shown)
      out += std::format("    ... and {} more\n", snap.processes.size() - shown);
    if (top_other_pid != 0 && top_other_mib >= 256) {
#ifdef _WIN32
      out += std::format("\n  free VRAM (e.g. taskkill /PID {} /F) or pass --device <n>", top_other_pid);
#else
      out += std::format("\n  free VRAM (e.g. kill {}) or pass --device <n>", top_other_pid);
#endif
    } else {
      out += "\n  lower --vram-budget (e.g. 6gb/12gb) or pass --device <n>";
    }
  }
  return out;
}

std::string oom_message(int device, std::string_view detail) {
  return format_oom(query_vram(device), detail, os::process_id());
}

bool is_preflight_oom(const GpuVramSnapshot& snap, std::uint64_t min_free_mib, std::uint64_t self_pid) noexcept {
  if (snap.total_mib == 0) return false;
  if (snap.free_mib < k_min_context_mib) return true;
  std::uint64_t other_mib = 0;
  std::uint64_t self_mib = 0;
  for (const GpuProcess& p : snap.processes) {
    if (self_pid != 0 && p.pid == self_pid) self_mib += p.used_mib;
    else other_mib += p.used_mib;
  }
  const std::uint64_t unaccounted_other_mib = snap.used_mib > self_mib ? snap.used_mib - self_mib : 0;
  const std::uint64_t external_mib = std::max(other_mib, unaccounted_other_mib);
  return snap.free_mib < min_free_mib && external_mib >= k_min_other_proc_mib;
}

void require_free_vram(int device, std::uint64_t min_free_mib) {
  const GpuVramSnapshot quick = query_vram(device, false);
  if (quick.total_mib == 0 || (quick.free_mib >= k_min_context_mib && quick.free_mib >= min_free_mib)) return;
  const GpuVramSnapshot snap = query_vram(device, true);
  const std::uint64_t self_pid = os::process_id();
  if (is_preflight_oom(snap, min_free_mib, self_pid))
    throw std::runtime_error(format_oom(snap, "preflight", self_pid));
}

void check(cudaError_t error, const char* expr, const char* file, int line) {
  if (error == cudaSuccess) return;
  if (error == cudaErrorMemoryAllocation) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      (void)cudaGetLastError();
      dev = 0;
    }
    throw admission::Exhausted({admission::ResourceKind::device, dev}, oom_message(dev, expr).c_str());
  }
  const char* fatal_tag = is_fatal_error(error) ? " [fatal CUDA context error]" : "";
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
                           cudaGetErrorString(error) + fatal_tag);
}

void verify_device_select(cudaError_t error, int device, const char* expr, const char* file, int line) {
  if (error == cudaSuccess) return;
  if (error == cudaErrorMemoryAllocation) throw std::runtime_error(oom_message(device, expr));
  const char* fatal_tag = is_fatal_error(error) ? " [fatal CUDA context error]" : "";
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
                           cudaGetErrorString(error) + fatal_tag);
}

}
