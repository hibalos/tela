#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <utility>

namespace tela::attn {

inline constexpr int tile = 64;

enum class Path : std::uint8_t {
  mma_int8_f16,
  mma_fp8,
  mma_int8,
  mma_fp4,
};
inline constexpr std::size_t k_path_count = static_cast<std::size_t>(Path::mma_fp4) + 1;
static_assert(k_path_count == 4 && static_cast<std::size_t>(Path::mma_int8_f16) == 0);
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16},
    {"mma_fp8", Path::mma_fp8},
    {"mma_int8", Path::mma_int8},
    {"mma_fp4", Path::mma_fp4}};
static_assert(std::size(path_names) == k_path_count);

enum class Keys : std::uint8_t {
  all,
  routed,
  listed,
};
inline constexpr std::size_t k_keys_count = static_cast<std::size_t>(Keys::listed) + 1;
static_assert(k_keys_count == 3 && static_cast<std::size_t>(Keys::all) == 0);

enum class Reuse : std::uint8_t {
  none,
  store,
  load,
};
inline constexpr std::size_t k_reuse_count = static_cast<std::size_t>(Reuse::load) + 1;
static_assert(k_reuse_count == 3 && static_cast<std::size_t>(Reuse::none) == 0);

struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

enum class DenseKernel : std::uint8_t {
  none,
  int8_f16,
  fp8,
  fp8_tma_120a,
  int8,
  fp4_120a,
};

struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;
  std::size_t l2 = 0;
  bool has_fp8 = true;
  bool has_fp4 = false;
};

}  // namespace tela::attn
