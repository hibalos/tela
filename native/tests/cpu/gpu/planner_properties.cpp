#include "common/test_support.h"
#include "core/admission.h"
#include "gpu/memory_plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

struct SplitMix64 {
  std::uint64_t state = 0x5EED20261225ULL;
  std::uint64_t next() noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  std::size_t range(std::size_t lo, std::size_t hi) noexcept {
    return lo + static_cast<std::size_t>(next() % (hi - lo + 1));
  }
};

struct ModelProfile {
  const char* name;
  int blocks;
  std::size_t block_mib;
  std::size_t aux_mib;
  std::size_t codec_mib;
};

constexpr std::array<ModelProfile, 4> k_models{{
    {"h3", 50, 380, 18000, 1400},
    {"relayvsr", 40, 220, 0, 900},
    {"seedvr2", 32, 410, 0, 1200},
    {"ideogram4", 60, 290, 16000, 1100},
}};

constexpr std::array<std::size_t, 8> k_vram_gib{8, 12, 16, 24, 32, 48, 80, 96};
constexpr std::array<std::size_t, 7> k_ram_gib{16, 24, 32, 48, 64, 128, 256};

void replay_against_ledger(const gpu::Snapshot& snap, std::span<const gpu::PhaseCost> costs, const gpu::Fit& fit) {
  admission::Ledger ledger(snap.limits);
  struct LiveGrant {
    admission::Resource res;
    std::size_t bytes = 0;
    admission::Ledger::Grant grant;
  };
  std::vector<LiveGrant> live;
  bool ledger_exhausted = false;
  std::uint64_t failed_step = 0;
  admission::Resource failed_res{};
  std::size_t failed_shortfall = 0;

  for (const gpu::PhaseCost& cost : costs) {
    if (cost.return_bytes > 0) {
      const auto it = std::ranges::find_if(live, [&](const LiveGrant& lg) {
        return lg.res == cost.resource && lg.bytes == cost.return_bytes;
      });
      require(it != live.end(), "test sequence must return an exact live grant");
      it->grant.release([] {});
      live.erase(it);
      if (cost.acquire_bytes == 0) continue;
    }
    try {
      const std::array<admission::Amount, 1> req{{{cost.resource, cost.acquire_bytes}}};
      auto grant = ledger.reserve(req);
      grant.back([] {});
      live.push_back({cost.resource, cost.acquire_bytes, std::move(grant)});
    } catch (const admission::Exhausted& ex) {
      ledger_exhausted = true;
      failed_step = cost.step;
      failed_res = ex.resource;
      failed_shortfall = ex.shortfall.max_bytes();
      break;
    }
  }

  if (fit.status == gpu::FitStatus::fits) {
    require(!ledger_exhausted, "probe==commit violated: plan_memory fit but Ledger threw Exhausted");
    const admission::Balance bal = ledger.snapshot();
    require(bal.limits.size() == fit.projection.limits.size(), "limit count mismatch");
    for (std::size_t i = 0; i < bal.limits.size(); ++i) {
      const auto& a = bal.limits[i].account;
      const auto& b = fit.projection.limits[i].account;
      require(a.owned_bytes == b.owned_bytes, "probe==commit owned_bytes mismatch");
      require(a.charged_bytes == b.charged_bytes, "probe==commit charged_bytes mismatch");
      require(a.returned_bytes == b.returned_bytes, "probe==commit returned_bytes mismatch");
      require(a.observed_used_bytes == b.observed_used_bytes, "probe==commit observed_used_bytes mismatch");
    }
  } else {
    require(fit.status == gpu::FitStatus::exhausted, "expected exhausted status in fuzz replay");
    require(ledger_exhausted, "probe==commit violated: plan_memory exhausted but Ledger succeeded");
    require(failed_step == fit.step, "probe==commit failed step mismatch");
    require(failed_res == fit.resource, "probe==commit failed resource mismatch");
    require(failed_shortfall == fit.shortfall_bytes, "probe==commit shortfall bytes mismatch");
  }

  for (auto& lg : live) lg.grant.teardown([] {});
}

void verify_eviction_invariants(const gpu::Snapshot& snap, std::span<const gpu::EvictableStage> stages,
                                std::span<const gpu::PhaseCost> incoming, int dev_id) {
  const gpu::Fit base_fit = gpu::plan_memory(snap, incoming);
  const gpu::EvictionPlan ep = gpu::pick_evictions(snap, stages, incoming, dev_id);
  if (base_fit) {
    require(ep.fits && ep.stage_ids.empty() && ep.reclaimed_vram_bytes == 0 && ep.reclaimed_host_bytes == 0,
            "pick_evictions must evict 0 stages when incoming already fits");
    return;
  }

  std::size_t sum_vram = 0, sum_host = 0;
  const gpu::EvictableStage* prev = nullptr;
  for (std::uint32_t id : ep.stage_ids) {
    const auto it = std::ranges::find(stages, id, &gpu::EvictableStage::stage_id);
    require(it != stages.end(), "evicted stage_id must exist");
    require(!it->pinned_required, "pinned_required stage must never be evicted");
    if (prev != nullptr) {
      const bool ordered = (prev->role < it->role) ||
                           (prev->role == it->role && prev->reload_cost_ms < it->reload_cost_ms) ||
                           (prev->role == it->role && prev->reload_cost_ms == it->reload_cost_ms &&
                            prev->stage_id < it->stage_id);
      require(ordered, "pick_evictions violated strict (role, reload_cost_ms, stage_id) ordering");
    }
    prev = &*it;
    sum_vram = vram::sat_add(sum_vram, it->vram_bytes);
    sum_host = vram::sat_add(sum_host, it->host_bytes);
  }
  require(ep.reclaimed_vram_bytes == sum_vram, "reclaimed_vram_bytes exact sum mismatch");
  require(ep.reclaimed_host_bytes == sum_host, "reclaimed_host_bytes exact sum mismatch");

  if (ep.fits && !ep.stage_ids.empty()) {
    std::vector<gpu::EvictableStage> without_last;
    for (std::size_t i = 0; i + 1 < ep.stage_ids.size(); ++i) {
      const auto it = std::ranges::find(stages, ep.stage_ids[i], &gpu::EvictableStage::stage_id);
      without_last.push_back(*it);
    }
    const gpu::EvictionPlan prefix_only = gpu::pick_evictions(snap, without_last, incoming, dev_id);
    require(!prefix_only.fits, "pick_evictions was not minimal: prefix without last stage already fit");
  }
}

void test_10k_property_fuzz() {
  SplitMix64 rng;
  constexpr int k_cases = 10000;
  int fit_count = 0, exhausted_count = 0, evicted_fit_count = 0;

  for (int tc = 0; tc < k_cases; ++tc) {
    const std::size_t vram_total = k_vram_gib[rng.range(0, k_vram_gib.size() - 1)] * GiB;
    const std::size_t ram_total = k_ram_gib[rng.range(0, k_ram_gib.size() - 1)] * GiB;
    const int platform = static_cast<int>(rng.range(0, 3));
    const bool is_wddm = (platform == 1 || platform == 2);
    const bool is_uma = (platform == 3);
    const ModelProfile& mp = k_models[rng.range(0, k_models.size() - 1)];

    const std::size_t vram_free = rng.range(vram_total / 4, vram_total);
    const std::size_t ram_free = rng.range(ram_total / 4, ram_total);
    const std::size_t commit_free = rng.range(ram_free / 2, ram_free);
    const std::size_t vram_floor = vram::steady_floor_bytes(is_wddm, vram_total);
    const std::size_t ram_floor = os::host_reserve_bytes(ram_total);
    const std::optional<std::size_t> vram_cap =
        (rng.next() & 3u) == 0 ? std::optional<std::size_t>(rng.range(vram_total / 2, vram_total)) : std::nullopt;
    const std::optional<std::size_t> ram_cap =
        (rng.next() & 3u) == 0 ? std::optional<std::size_t>(rng.range(ram_total / 2, ram_total)) : std::nullopt;

    gpu::Snapshot snap{};
    snap.limits.push_back({{gpu::ResourceKind::device, 0},
                           {.free_bytes = vram_free, .floor_bytes = vram_floor},
                           true,
                           is_uma});
    snap.limits.push_back({{gpu::ResourceKind::process, 0},
                           {.free_bytes = vram_free, .floor_bytes = vram_floor, .cap_bytes = vram_cap},
                           true,
                           false});
    snap.limits.push_back({{gpu::ResourceKind::ram, 0},
                           {.free_bytes = ram_free, .floor_bytes = ram_floor, .cap_bytes = ram_cap},
                           true,
                           false});
    snap.limits.push_back({{gpu::ResourceKind::commit, 0},
                           {.free_bytes = commit_free, .floor_bytes = ram_floor, .cap_bytes = ram_cap},
                           true,
                           false});

    const std::size_t load_v = rng.range(1, static_cast<std::size_t>(mp.blocks)) * mp.block_mib * MiB / 4;
    const std::size_t enc_h = (mp.aux_mib > 0 ? rng.range(256, mp.aux_mib) : rng.range(64, 2048)) * MiB;
    const std::size_t samp_v = rng.range(256, 6144) * MiB;
    const std::size_t dec_v = rng.range(256, mp.codec_mib * 2) * MiB;
    const std::size_t dec_h = rng.range(64, 3072) * MiB;

    std::vector<gpu::PhaseCost> costs{
        {gpu::Phase::load, 0, {gpu::ResourceKind::device, 0}, load_v, 0},
        {gpu::Phase::encode, 1, {gpu::ResourceKind::ram, 0}, enc_h, 0},
        {gpu::Phase::encode, 2, {gpu::ResourceKind::commit, 0}, enc_h, 0},
        {gpu::Phase::sample, 3, {gpu::ResourceKind::device, 0}, samp_v, 0},
        {gpu::Phase::release, 4, {gpu::ResourceKind::device, 0}, 0, samp_v},
        {gpu::Phase::decode, 5, {gpu::ResourceKind::device, 0}, dec_v, 0},
        {gpu::Phase::decode, 6, {gpu::ResourceKind::ram, 0}, dec_h, 0},
        {gpu::Phase::decode, 7, {gpu::ResourceKind::commit, 0}, dec_h, 0},
        {gpu::Phase::upscale, 8, {gpu::ResourceKind::device, 0}, rng.range(128, 2048) * MiB, 0},
    };
    const gpu::Fit fit = gpu::plan_memory(snap, costs);
    if (fit) ++fit_count;
    else ++exhausted_count;
    replay_against_ledger(snap, costs, fit);

    gpu::Snapshot ev_snap = snap;
    const std::size_t s_scratch_v = rng.range(128, 2048) * MiB;
    const std::size_t s_codec_v = rng.range(128, 2048) * MiB;
    const std::size_t s_aux_h = rng.range(512, 8192) * MiB;
    const std::size_t s_ctrl_v = rng.range(256, 2048) * MiB;
    const std::size_t s_shad_h = rng.range(512, 8192) * MiB;
    const std::size_t s_res_v = rng.range(1024, 16384) * MiB;
    const std::size_t tot_v = s_scratch_v + s_codec_v + s_ctrl_v + s_res_v;
    const std::size_t tot_h = s_aux_h + s_shad_h + (is_uma ? tot_v : 0);
    ev_snap.limits[0].account.owned_bytes = tot_v;
    ev_snap.limits[1].account.owned_bytes = tot_v;
    ev_snap.limits[2].account.owned_bytes = tot_h;
    ev_snap.limits[3].account.owned_bytes = tot_h;

    std::array<gpu::EvictableStage, 7> stages{{
        {50u, gpu::StageRole::backbone_resident, s_res_v, 0, 500.0, false},
        {40u, gpu::StageRole::backbone_shadow, 0, s_shad_h, 250.0, false},
        {30u, gpu::StageRole::control_adapter, s_ctrl_v, 0, 120.0, (rng.next() & 7u) == 0},
        {20u, gpu::StageRole::aux_encoder, 0, s_aux_h, 90.0, false},
        {10u, gpu::StageRole::transient_codec, s_codec_v, 0, 40.0, false},
        {5u, gpu::StageRole::scratch, s_scratch_v, 0, 5.0, false},
        {99u, gpu::StageRole::scratch, 4096 * MiB, 4096 * MiB, 0.0, true},
    }};
    const std::array<gpu::PhaseCost, 3> incoming{{
        {gpu::Phase::decode, 0, {gpu::ResourceKind::device, 0}, rng.range(512, 12288) * MiB, 0},
        {gpu::Phase::decode, 1, {gpu::ResourceKind::ram, 0}, rng.range(512, 12288) * MiB, 0},
        {gpu::Phase::decode, 2, {gpu::ResourceKind::commit, 0}, rng.range(512, 12288) * MiB, 0},
    }};
    verify_eviction_invariants(ev_snap, stages, incoming, 0);
    if (gpu::pick_evictions(ev_snap, stages, incoming, 0).fits) ++evicted_fit_count;
  }

  require(fit_count > 0 && exhausted_count > 0 && evicted_fit_count > 0,
          "10k fuzz must exercise both fit, exhausted, and eviction-rescued regimes");
}

void test_overflow_and_invalid_guards() {
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  require(gpu::plan_memory({}, {}).status == gpu::FitStatus::invalid, "empty snapshot is invalid");

  const gpu::Snapshot uma_missing_ram{
      .limits = {{{gpu::ResourceKind::device, 0}, {.free_bytes = 16 * GiB}, true, true}},
  };
  const std::array<gpu::PhaseCost, 1> c1{{{gpu::Phase::load, 0, {gpu::ResourceKind::device, 0}, 1 * GiB, 0}}};
  const gpu::Fit uma_res = gpu::plan_memory(uma_missing_ram, c1);
  require(uma_res.status == gpu::FitStatus::unresolved && uma_res.resource.kind == gpu::ResourceKind::ram,
          "UMA device without ram limit must return unresolved on ram");

  const gpu::Snapshot ovf_snap{
      .limits = {{{gpu::ResourceKind::device, 0}, {.free_bytes = k_max - 10, .floor_bytes = 100}, true, false}},
  };
  const std::array<gpu::PhaseCost, 1> ovf_cost{{{gpu::Phase::sample, 0, {gpu::ResourceKind::device, 0}, k_max - 50, 0}}};
  require(gpu::plan_memory(ovf_snap, ovf_cost).status == gpu::FitStatus::overflow,
          "near-SIZE_MAX acquire must return FitStatus::overflow without UB");

  const gpu::Snapshot ret_snap{
      .limits = {{{gpu::ResourceKind::device, 0}, {.free_bytes = 8 * GiB, .owned_bytes = 1 * GiB}, true, false}},
  };
  const std::array<gpu::PhaseCost, 1> bad_ret{{{gpu::Phase::release, 0, {gpu::ResourceKind::device, 0}, 0, 2 * GiB}}};
  require(gpu::plan_memory(ret_snap, bad_ret).status == gpu::FitStatus::invalid,
          "returning more than owned_bytes must return FitStatus::invalid");
}

void test_partial_owned_and_uma_dual_byte_evictions() {
  // Multi-stage partial-owned eviction: owned_bytes (3 GiB) < stage0 (2 GiB) + stage1 (3 GiB).
  // Releasing stage0 + stage1 must NOT abort with FitStatus::invalid.
  {
    const gpu::Snapshot snap{
        .limits = {
            {{gpu::ResourceKind::device, 0}, {.free_bytes = 1 * GiB, .owned_bytes = 3 * GiB}, true, false},
            {{gpu::ResourceKind::process, 0}, {.free_bytes = 1 * GiB, .owned_bytes = 3 * GiB}, true, false},
        },
    };
    const std::array<gpu::EvictableStage, 2> stages{{
        {1u, gpu::StageRole::scratch, 2 * GiB, 0, 0.0, false},
        {2u, gpu::StageRole::backbone_resident, 3 * GiB, 0, 100.0, false},
    }};
    const std::array<gpu::PhaseCost, 1> incoming{{{gpu::Phase::decode, 0, {gpu::ResourceKind::device, 0}, 5 * GiB, 0}}};
    const gpu::EvictionPlan ep = gpu::pick_evictions(snap, stages, incoming, 0);
    require(ep.fits && ep.fit.status == gpu::FitStatus::fits && ep.stage_ids.size() == 2 &&
                ep.stage_ids[0] == 1u && ep.stage_ids[1] == 2u,
            "multi-stage partial-owned eviction must succeed instead of FitStatus::invalid");
  }

  // UMA dual-byte eviction: device applies to ram/commit; stage has both vram_bytes and host_bytes
  // whose sum exceeds ram.owned_bytes.
  {
    const gpu::Snapshot uma{
        .limits = {
            {{gpu::ResourceKind::device, 0}, {.free_bytes = 2 * GiB, .owned_bytes = 3 * GiB}, true, true},
            {{gpu::ResourceKind::ram, 0}, {.free_bytes = 2 * GiB, .owned_bytes = 4 * GiB}, true, false},
            {{gpu::ResourceKind::commit, 0}, {.free_bytes = 2 * GiB, .owned_bytes = 4 * GiB}, true, false},
        },
    };
    const std::array<gpu::EvictableStage, 2> stages{{
        {10u, gpu::StageRole::scratch, 2 * GiB, 2 * GiB, 0.0, false},
        {20u, gpu::StageRole::backbone_resident, 3 * GiB, 2 * GiB, 200.0, false},
    }};
    const std::array<gpu::PhaseCost, 2> incoming{{
        {gpu::Phase::decode, 0, {gpu::ResourceKind::ram, 0}, 6 * GiB, 0},
        {gpu::Phase::decode, 1, {gpu::ResourceKind::commit, 0}, 6 * GiB, 0},
    }};
    const gpu::EvictionPlan ep = gpu::pick_evictions(uma, stages, incoming, 0);
    require(ep.fits && ep.fit.status == gpu::FitStatus::fits && !ep.stage_ids.empty(),
            "UMA dual-byte eviction must succeed instead of FitStatus::invalid");
  }

  // ResourceKind::pin exhaustion must not select host-only eviction stages.
  {
    const gpu::Snapshot pin_snap{
        .limits = {
            {{gpu::ResourceKind::pin, 0}, {.free_bytes = 256 * MiB}, true, false},
            {{gpu::ResourceKind::ram, 0}, {.free_bytes = 16 * GiB, .owned_bytes = 4 * GiB}, true, false},
        },
    };
    const std::array<gpu::EvictableStage, 1> stages{{{7u, gpu::StageRole::aux_encoder, 0, 4 * GiB, 10.0, false}}};
    const std::array<gpu::PhaseCost, 1> incoming{{{gpu::Phase::decode, 0, {gpu::ResourceKind::pin, 0}, 1 * GiB, 0}}};
    const gpu::EvictionPlan ep = gpu::pick_evictions(pin_snap, stages, incoming, 0);
    require(!ep.fits && ep.stage_ids.empty(), "pin exhaustion must not evict non-pin host stages");
  }
}

}  // namespace

int main() {
  return check::run("planner_properties", [] {
    test_overflow_and_invalid_guards();
    test_partial_owned_and_uma_dual_byte_evictions();
    test_10k_property_fuzz();
  });
}
