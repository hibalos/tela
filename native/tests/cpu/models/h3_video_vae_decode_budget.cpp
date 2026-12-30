#include "common/test_support.h"
#include "core/checked.h"
#include "models/h3/video_vae.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace {

using namespace tela;
using check::require;

constexpr std::size_t k_mib = std::size_t(1) << 20;
constexpr std::size_t k_gib = std::size_t(1) << 30;
constexpr std::size_t k_size_max = std::numeric_limits<std::size_t>::max();

void test_resolve_decode_budget_matrix() {
  require(vae::resolve_decode_budget(0, std::nullopt) == k_size_max,
          "auto vram_budget=0 without live GPU reading falls back to SIZE_MAX");

  const std::size_t tight_live = 700u * k_mib;
  require(vae::resolve_decode_budget(0, tight_live) == tight_live,
          "auto vram_budget=0 with live GPU reading must return live_usable_bytes, not SIZE_MAX");

  require(vae::resolve_decode_budget(0, std::size_t(0)) == 0,
          "auto vram_budget=0 with 0 live_usable_bytes must return 0");

  const std::size_t explicit_raw = 2u * k_gib;
  require(vae::resolve_decode_budget(explicit_raw, std::nullopt) == vram::budget_from_raw(explicit_raw),
          "explicit vram_budget without live GPU reading uses vram::budget_from_raw");

  require(vae::resolve_decode_budget(explicit_raw, tight_live) == tight_live,
          "explicit vram_budget with live GPU reading returns live_usable_bytes");
}

void test_scratch_bytes_for_limit_and_arena_reuse() {
  constexpr std::array<std::pair<vae::DecodePrecision, const char*>, 4> k_precisions{{
      {vae::DecodePrecision::int8, "int8"},
      {vae::DecodePrecision::int8_bf16, "int8_bf16"},
      {vae::DecodePrecision::int4, "int4"},
      {vae::DecodePrecision::fp16, "fp16"},
  }};

  for (const auto& [prec, tag] : k_precisions) {
    const std::size_t full_limit = vae::resolve_decode_budget(0, std::nullopt);
    const std::size_t full_bytes = vae::Decoder::scratch_bytes_for_limit(22, 82, 46, prec, full_limit);
    const std::size_t min_bytes = vae::Decoder::scratch_bytes_for_limit(22, 82, 46, prec, 0);
    require(full_bytes > min_bytes && min_bytes > 0,
            std::string(tag) + ": full decode plan must exceed minimal streamed plan");

    const std::size_t tight_live = min_bytes + (full_bytes - min_bytes) / 2;
    const std::size_t auto_tight_limit = vae::resolve_decode_budget(0, tight_live);
    const std::size_t auto_tight_bytes = vae::Decoder::scratch_bytes_for_limit(22, 82, 46, prec, auto_tight_limit);
    require(auto_tight_bytes <= tight_live && auto_tight_bytes < full_bytes,
            std::string(tag) + ": auto budget with tight live VRAM must shrink plan below live budget");

    const std::size_t cpu_no_gpu_auto = vae::Decoder::scratch_bytes(22, 82, 46, prec, 0, 0);
    require(cpu_no_gpu_auto == full_bytes,
            std::string(tag) + ": CPU-only auto scratch_bytes matches SIZE_MAX full plan");

    const std::size_t free_vram = 256u * k_mib;
    const std::size_t floor_vram = vram::k_min_safety_bytes;
    const std::size_t arena_bytes = full_bytes;
    const std::size_t live_without_arena = vram::sat_sub(free_vram, floor_vram);
    const std::size_t live_with_arena = vram::sat_sub(vram::sat_add(free_vram, arena_bytes), floor_vram);

    const std::size_t plan_without_arena = vae::Decoder::scratch_bytes_for_limit(
        22, 82, 46, prec, vae::resolve_decode_budget(0, live_without_arena));
    const std::size_t plan_stage_bytes = vae::Decoder::scratch_bytes_for_limit(
        22, 82, 46, prec, vae::resolve_decode_budget(0, live_with_arena));
    const std::size_t plan_decode_outputs = vae::Decoder::scratch_bytes_for_limit(
        22, 82, 46, prec, vae::resolve_decode_budget(0, live_with_arena));
    const std::size_t plan_codecs_sink = vae::Decoder::scratch_bytes_for_limit(
        22, 82, 46, prec, vae::resolve_decode_budget(0, live_with_arena));
    const std::size_t plan_decode_impl = vae::Decoder::scratch_bytes_for_limit(
        22, 82, 46, prec, std::min(arena_bytes, vae::resolve_decode_budget(0, live_with_arena)));

    require(plan_without_arena < full_bytes,
            std::string(tag) + ": omitting arena owned_bytes under tight free VRAM shrinks plan");
    require(plan_stage_bytes == full_bytes && plan_decode_outputs == full_bytes && plan_codecs_sink == full_bytes &&
                plan_decode_impl == full_bytes,
            std::string(tag) + ": forwarding arena owned_bytes aligns all 3 callsites with decode_impl");

    std::printf("[%s] full=%.1f MiB tight=%.1f MiB (limit=%.1f MiB) min=%.1f MiB\n", tag,
                double(full_bytes) / double(k_mib), double(auto_tight_bytes) / double(k_mib),
                double(tight_live) / double(k_mib), double(min_bytes) / double(k_mib));
  }
}

}  // namespace

int main() {
  return check::run("h3_video_vae_decode_budget", [] {
    test_resolve_decode_budget_matrix();
    test_scratch_bytes_for_limit_and_arena_reuse();
  });
}
