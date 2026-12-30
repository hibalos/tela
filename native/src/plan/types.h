#pragma once

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tela::plan {

inline constexpr int k_reuse_auto = -1;
inline constexpr double k_default_reuse_ratio = 0.60;
inline constexpr double k_adaptive_step1_ratio = 0.48;
inline constexpr double k_adaptive_step2_ratio = 0.60;
inline constexpr double k_adaptive_max_ratio = 0.72;

inline int scaled_blocks(double ratio, int blocks) noexcept {
  return blocks > 0 ? std::clamp(int(std::lround(ratio * double(blocks))), 0, blocks) : 0;
}

enum class Variant : std::uint8_t { dense, spark };
inline constexpr std::size_t k_variant_count = static_cast<std::size_t>(Variant::spark) + 1;
static_assert(k_variant_count == 2 && static_cast<std::size_t>(Variant::dense) == 0);

enum class StepCache : std::uint8_t { off, reuse, tea, taylor, liteca };
inline constexpr std::size_t k_step_cache_count = static_cast<std::size_t>(StepCache::liteca) + 1;
static_assert(k_step_cache_count == 5 && static_cast<std::size_t>(StepCache::off) == 0);

enum class CudaGraph : std::uint8_t { off, on, auto_ };
inline constexpr std::size_t k_cuda_graph_count = static_cast<std::size_t>(CudaGraph::auto_) + 1;
static_assert(k_cuda_graph_count == 3 && static_cast<std::size_t>(CudaGraph::off) == 0);

enum class RefCache : std::uint8_t { off, on, auto_, steps };
inline constexpr std::size_t k_ref_cache_count = static_cast<std::size_t>(RefCache::steps) + 1;
static_assert(k_ref_cache_count == 4 && static_cast<std::size_t>(RefCache::off) == 0);

struct Settings {
  Variant variant = Variant::dense;
  float warmup = 0.2f;
  bool warmup_explicit = false;
  int min_rows = 12288;
  float topk = 0.2f;
  float tau = 1.f;
  bool reblock_reuse = true;
  StepCache step_cache = StepCache::off;
  int reuse_blocks = 0;
  int reuse_anchor = 0;
  bool reuse_adaptive = false;
  bool reuse_explicit = false;
  float tea_threshold = 0.22f;
  float taylor_alpha = -0.15f;
  int qkv_chunk = -1;
  bool swiglu_quant = true;
  CudaGraph cuda_graph = CudaGraph::auto_;
  RefCache ref_cache = RefCache::off;
  std::uint64_t ref_cache_mask = 0;
  bool operator==(const Settings&) const = default;
};

namespace detail {

inline std::string format_step_mask(std::uint64_t mask, int limit) {
  std::string out = "0";
  for (int s = 1; s < limit; ++s)
    if ((mask >> s) & 1ULL) out += "," + std::to_string(s);
  return out;
}

}  // namespace detail

inline CudaGraph parse_cuda_graph(std::string_view key, std::string_view value) {
  const std::string v = parse::ascii_lower(value);
  if (v.empty() || v == "on" || v == "1" || v == "true") return CudaGraph::on;
  if (v == "off" || v == "0" || v == "false") return CudaGraph::off;
  if (v == "auto") return CudaGraph::auto_;
  parse::fail(key, value, "off, on, or auto");
}

inline std::string ref_cache_mode_label(const Settings& settings) {
  if (settings.ref_cache == RefCache::off) return "off";
  if (settings.ref_cache == RefCache::on) return "dna";
  if (settings.ref_cache == RefCache::auto_) return "auto";
  return "dna:" + detail::format_step_mask(settings.ref_cache_mask, 64);
}

}  // namespace tela::plan
