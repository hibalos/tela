#include "core/perf.h"
#include "engine/options.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_liteca.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/dit_sampler_internal.h"
#include "plan/plan.h"
#include "common/test_support.h"

#include <array>
#include <iostream>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;

Request make_valid_request(int steps) {
  Request req;
  req.sampler = Sampler::euler;
  req.sigmas.resize(std::size_t(steps) + 1);
  for (int i = 0; i <= steps; ++i) req.sigmas[std::size_t(i)] = float(steps - i) / float(steps);
  return req;
}

void test_plan_parse() {
  plan::Settings s;
  check::require(plan::set(s, "reuse-blocks", "30", block_count), "reuse-blocks parses");
  check::require(plan::set(s, "step-cache", "liteca", block_count), "step-cache=liteca parses");
  check::require(s.step_cache == plan::StepCache::liteca && s.reuse_blocks == 0 && !s.reuse_adaptive && !s.reuse_explicit,
                 "step-cache=liteca sets enum and clears reuse flags");
}

void test_effective_step_attention_guards() {
  plan::Settings lc;
  lc.step_cache = plan::StepCache::liteca;
  lc.ref_cache = plan::RefCache::on;
  lc.reuse_blocks = 20;
  lc.reuse_adaptive = true;

  {
    const Request req = make_valid_request(25);
    const plan::Settings eff = effective_step_attention(req, lc, false);
    check::require(eff.step_cache == plan::StepCache::liteca, "25-step clean request keeps liteca");
    check::require(eff.ref_cache == plan::RefCache::off && eff.reuse_blocks == 0 && !eff.reuse_adaptive,
                   "active liteca must strip ref_cache and reuse");
  }
  {
    const Request req = make_valid_request(9);
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "steps < 10 must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.spectral.mode = spectral::Mode::online;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "spectral_trace must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.layout_no_kf.rows = 64;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "keyframe_until must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.sampler = Sampler::res_2s;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "res_2s multi-stage sampler must disable liteca");
  }
  {
    for (const auto& [name, sampler] : sampler_names) {
      Request req = make_valid_request(25);
      req.sampler = sampler;
      const bool expect_on = stage_count(sampler) == 1 && !needs_step_noise(sampler);
      const plan::Settings eff = effective_step_attention(req, lc, false);
      check::require(eff.step_cache == (expect_on ? plan::StepCache::liteca : plan::StepCache::off),
                     std::string("sampler ") + std::string(name) +
                         (expect_on ? " must keep liteca" : " must disable liteca"));
    }
    perf::state().reset();
    Request lcm_req = make_valid_request(25);
    lcm_req.sampler = Sampler::lcm;
    check::require(effective_step_attention(lcm_req, lc, true).step_cache == plan::StepCache::off,
                   "default/lcm stochastic sampler must disable liteca");
    const perf::Snapshot snap = perf::state().snapshot();
    check::require(snap.note_count("liteca_disable") == 1 && snap.note_reason("liteca_disable") == "stochastic_sampler",
                   "stochastic sampler bypass must emit liteca_disable=stochastic_sampler note");
  }
  {
    Request req = make_valid_request(25);
    req.guidance.slg_scale = 2.0f;
    req.guidance.slg_block_mask = 1ULL << 10;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "SLG must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.dwd_adapter = "dwd.safetensors";
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "dwd_adapter must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.stop_after_step = 5;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "stop_after_step must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.control_latent.assign(16, 0.f);
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "control_latent must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.mask_video.assign(64, 1.f);
    req.mask_audio.assign(64, 0.f);
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::liteca,
                   "uniform all-1 mask_video + uniform all-0 audio_forced keeps liteca");
    req.mask_audio[0] = 1.f;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "partial mask_audio must disable liteca");
    req.mask_audio.assign(64, 0.f);
    req.mask_video[0] = 0.f;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "heterogeneous mask_video must disable liteca");
  }
  {
    Request req = make_valid_request(25);
    req.diff_diffusion = true;
    check::require(effective_step_attention(req, lc, false).step_cache == plan::StepCache::off,
                   "diff_diffusion must disable liteca");
  }
  {
    perf::state().reset();
    const Request req = make_valid_request(25);
    const plan::Settings eff = effective_step_attention(req, lc, true, true);
    check::require(eff.step_cache == plan::StepCache::off && eff.ref_cache == plan::RefCache::off &&
                       eff.reuse_blocks == 0 && !eff.reuse_adaptive,
                   "sigma-gated LoRA must disable liteca, ref_cache, and block reuse");
    const perf::Snapshot snap = perf::state().snapshot();
    check::require(snap.note_count("liteca_disable") == 1 && snap.note_reason("liteca_disable") == "sigma_lora",
                   "sigma-gated LoRA must emit liteca_disable=sigma_lora note");
  }
  {
    const plan::Settings clean = windowed_attention(lc);
    check::require(clean.step_cache == plan::StepCache::off, "windowed_attention must disable liteca");
  }
}

void test_scratch_and_vram_footprint() {
  Model m;
  m.profile.precision.weights = linear::Format::int8;
  plan::Settings lc_attn;
  lc_attn.step_cache = plan::StepCache::liteca;
  const detail::DitScratchBytes fused =
      detail::measure_dit_scratch(m, 256, 32, 0, plan::Settings{}, 0, H3Mode{});
  const detail::DitScratchBytes unfused =
      detail::measure_dit_scratch(m, 256, 32, 0, lc_attn, 0, H3Mode{});
  check::require(!fused.needs_full_y && unfused.needs_full_y,
                 "StepCache::liteca must require full b.y even on INT8 profile");

  const std::size_t vram_cfg1 = liteca_vram_bytes(13000, 3, false, false);
  const std::size_t vram_cfg2 = liteca_vram_bytes(13000, 3, true, false);
  const std::size_t host_cfg1 = liteca_vram_bytes(13000, 3, false, true);
  const std::size_t host_cfg2 = liteca_vram_bytes(13000, 3, true, true);
  check::require(vram_cfg2 > vram_cfg1 && vram_cfg1 > host_cfg1,
                 "VRAM history must scale with CFG and exceed host-tiered VRAM");
  check::require(host_cfg1 == host_cfg2, "host-tiered VRAM footprint must stay identical between CFG=1 and CFG=2");
  check::require(host_cfg1 > (900ull << 20) && host_cfg1 < (1100ull << 20),
                 "0.57MP host-tiered LiteCa VRAM must be ~972 MiB");

  WarmShapeKey ws_off{}, ws_on{};
  ws_on.liteca_accum = true;
  check::require(!(ws_off == ws_on), "WarmShapeKey must distinguish liteca_accum");

  GraphKey gk_base{}, gk_lc{}, gk_va{}, gk_hash{};
  gk_lc.liteca_accum = true;
  gk_lc.liteca_w_ptr = 0x1000;
  gk_lc.liteca_accum_ptr = 0x2000;
  gk_lc.liteca_active_hash = 0xaaaa;
  gk_va = gk_lc;
  gk_va.liteca_va_begin = 64;
  gk_hash = gk_lc;
  gk_hash.liteca_active_hash = 0xbbbb;
  check::require(!(gk_base == gk_lc) && !(gk_lc == gk_va) && !(gk_lc == gk_hash),
                 "GraphKey must distinguish liteca bindings, va_begin, and active_modules hash");
}

void test_liteca_host_history_planner() {
  const H3Mode fast_m{0, 1, false, false, RingMode::block};
  const H3Mode q2k_m{2048, 1, false, false, RingMode::block};
  const H3Mode sb_m{2048, 1, true, false, RingMode::block};
  const H3Mode hg2_m{2048, 2, false, true, RingMode::linear_2slot};
  const H3Mode hg4_m{1024, 4, false, true, RingMode::linear_2slot};
  const vram::Pick full{0, block_count, 0};
  const vram::Pick partial{0, block_count - 4, 0};
  const vram::Pick oom{-1, 0, 0};

  check::require(!detail::prefer_liteca_host_history(full, &fast_m, full, &fast_m, true, os::HostTier::host_pinned),
                 "identical optimal mode must keep vram_history");
  check::require(detail::prefer_liteca_host_history(full, &hg4_m, full, &fast_m, true, os::HostTier::host_pinned),
                 "head_groups=4 degradation under vram_history must pick host_history");
  check::require(detail::prefer_liteca_host_history(full, &q2k_m, full, &fast_m, true, os::HostTier::host_pinned),
                 "qkv_chunk degradation under vram_history must pick host_history");
  check::require(detail::prefer_liteca_host_history(full, &sb_m, full, &q2k_m, true, os::HostTier::host_pinned),
                 "stream_branch degradation under vram_history must pick host_history");
  check::require(detail::prefer_liteca_host_history(partial, &fast_m, full, &fast_m, true, os::HostTier::host_pinned),
                 "fewer resident blocks under vram_history must pick host_history");
  check::require(!detail::prefer_liteca_host_history(full, &hg4_m, full, &fast_m, true, os::HostTier::disk),
                 "HostTier::disk must forbid host_history");
  check::require(!detail::prefer_liteca_host_history(full, &hg4_m, full, &fast_m, true, os::HostTier::host_pageable),
                 "non-pinned host tier must not trade same-resident mode for pageable copies");
  check::require(detail::prefer_liteca_host_history(oom, nullptr, full, &fast_m, true, os::HostTier::host_pageable),
                 "infeasible vram_history must fall back to pageable host_history");

  Model m;
  m.profile.precision.weights = linear::Format::int8;
  plan::Settings lc_attn;
  lc_attn.step_cache = plan::StepCache::liteca;
  constexpr int k_rows = 16500;
  constexpr int k_m_va = 13000;
  const std::array<H3Mode, 4> modes = {fast_m, q2k_m, hg2_m, hg4_m};
  std::array<std::size_t, block_count> block_vmm{};
  block_vmm.fill(std::size_t(390) << 20);
  const std::size_t non_block = std::size_t(512) << 20;
  const std::size_t ring_slot = std::size_t(420) << 20;
  auto pick_for = [&](std::size_t budget, bool host_history) {
    const std::size_t lc_b = liteca_vram_bytes(k_m_va, 3, false, host_history);
    std::array<vram::Option, 4> opts{};
    for (std::size_t i = 0; i < modes.size(); ++i) {
      const detail::DitScratchBytes sc = detail::measure_dit_scratch(m, k_rows, 512, 0, lc_attn, 0, modes[i]);
      const std::size_t ws = sc.attn_scratch + sc.out_scratch + sc.mlp_scratch;
      const double extra_ms = modes[i].head_groups == 4 ? 16.0 : modes[i].head_groups == 2 ? 6.0
                              : modes[i].qkv_chunk > 0  ? 2.0
                                                        : 0.0;
      opts[i] = {.fixed_bytes = non_block + lc_b,
                 .workspace_bytes = ws,
                 .ring_bytes = 2 * ring_slot,
                 .extra_ms = extra_ms,
                 .allow_graph = true};
    }
    return vram::pick(budget, block_vmm, opts, 24.0, 8.0);
  };

  const detail::DitScratchBytes sc_fast = detail::measure_dit_scratch(m, k_rows, 512, 0, lc_attn, 0, fast_m);
  const std::size_t ws_fast = sc_fast.attn_scratch + sc_fast.out_scratch + sc_fast.mlp_scratch;
  const std::size_t blocks_total = std::size_t(block_count) * (std::size_t(390) << 20);
  const std::size_t tight_24gb =
      non_block + blocks_total + ws_fast + liteca_vram_bytes(k_m_va, 3, false, true) + (std::size_t(128) << 20);
  const vram::Pick p24_vram = pick_for(tight_24gb, false);
  const vram::Pick p24_host = pick_for(tight_24gb, true);
  check::require(p24_host.index == 0 && p24_host.resident_blocks == block_count,
                 "24 GB tight budget with host_history must preserve optimal head_groups=1 qkv_chunk=0 mode");
  check::require(p24_vram.index != 0 || p24_vram.resident_blocks < block_count,
                 "24 GB tight budget with vram_history must degrade mode or residency");
  check::require(detail::prefer_liteca_host_history(p24_vram, p24_vram.index >= 0 ? &modes[std::size_t(p24_vram.index)] : nullptr,
                                                    p24_host, &modes[std::size_t(p24_host.index)], true,
                                                    os::HostTier::host_pinned),
                 "24 GB tight budget must prefer host_history to preserve faster H3Mode");

  const std::size_t abundant_48gb = std::size_t(46) << 30;
  const vram::Pick p48_vram = pick_for(abundant_48gb, false);
  const vram::Pick p48_host = pick_for(abundant_48gb, true);
  check::require(p48_vram.index == 0 && p48_vram.resident_blocks == block_count && p48_host.index == 0,
                 "48 GB abundant budget must fit optimal mode under both vram and host history");
  check::require(!detail::prefer_liteca_host_history(p48_vram, &modes[std::size_t(p48_vram.index)], p48_host,
                                                     &modes[std::size_t(p48_host.index)], true,
                                                     os::HostTier::host_pinned),
                 "48 GB abundant budget must keep vram_history");
  check::require(liteca_host_bytes(k_m_va, 3, false) > (900ull << 20),
                 "liteca_host_bytes must report non-zero host history size");
}

}

int main() {
  test_plan_parse();
  test_effective_step_attention_guards();
  test_scratch_and_vram_footprint();
  test_liteca_host_history_planner();
  std::cout << "PASS: liteca_compat_guards\n";
  return 0;
}
