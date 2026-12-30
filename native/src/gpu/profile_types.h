#pragma once

#include "core/os.h"
#include "kernels/attn/types.h"
#include "kernels/linear/types.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace tela::gpu {

struct Facts {
  int cc = 0;
  int sms = 0;
  std::size_t l2 = 0;
  std::size_t persisting_l2_max = 0;
  std::size_t smem_per_sm = 0;
  std::size_t smem = 0;
  std::size_t vram = 0;
  bool has_fp8 = false;
  bool has_fp4 = false;
  bool is_integrated = false;
  bool is_wddm = false;
};

using os::resolve_is_wddm;

enum class Support : std::uint8_t {
  tested,
  untested,
  unsupported,
};
inline constexpr std::size_t k_support_count = static_cast<std::size_t>(Support::unsupported) + 1;
static_assert(k_support_count == 3 && static_cast<std::size_t>(Support::tested) == 0);

enum class Residency : std::uint8_t {
  keep,
  park,
};
inline constexpr std::size_t k_residency_count = static_cast<std::size_t>(Residency::park) + 1;
static_assert(k_residency_count == 2 && static_cast<std::size_t>(Residency::keep) == 0);
inline constexpr std::pair<std::string_view, Residency> residency_names[] = {
    {"keep", Residency::keep}, {"park", Residency::park}};
static_assert(std::size(residency_names) == k_residency_count);

struct Precision {
  linear::Format weights;
  linear::Path linear;
  attn::Path dense;
  attn::Path sparse;
};
std::string name(const Precision& precision);

struct Overrides {
  std::optional<linear::Format> weights;
  std::optional<linear::Path> linear;
  std::optional<attn::Path> dense, sparse;
  std::optional<Residency> residency;
};

struct Profile {
  Facts facts;
  Support support;
  Precision precision;
  Residency residency;
};

double dram_peak_gbps(int mem_clock_khz, int bus_bits, bool is_integrated) noexcept;
attn::Device device(const Facts& facts);
Profile pick(const Facts& facts, const Overrides& overrides);

bool supported(linear::Format format, const Facts& facts);
bool supported(linear::Path path, const Facts& facts);
bool supported(linear::Format format, linear::Path path, const Facts& facts);
bool supported(attn::Path path, const Facts& facts);

}  // namespace tela::gpu
