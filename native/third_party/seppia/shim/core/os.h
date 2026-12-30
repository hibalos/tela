#pragma once

#include "../../../../src/core/os.h"

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::os {

using CpuTopology = ::tela::os::CpuTopology;

inline CpuTopology probe_cpu_topology() noexcept {
  return ::tela::os::probe_cpu_topology();
}

}  // namespace seppia::os

namespace seppia::env {

inline std::optional<int> integer(const char* name) noexcept {
  const std::string raw = ::tela::os::env_var(name);
  if (raw.empty()) return std::nullopt;
  int out = 0;
  const char* const begin = raw.data();
  const char* const end = begin + raw.size();
  const auto res = std::from_chars(begin, end, out, 10);
  if (res.ec != std::errc{} || res.ptr != end) return std::nullopt;
  return out;
}

}  // namespace seppia::env
