#include "common/bf16_support.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "models/common/blob_store.h"
#include "models/common/codec_retain.h"
#include "gpu/memory_plan.h"
#include "models/h3/cache.h"
#include "models/h3/config.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/dit.h"
#include "models/ideogram4/vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/relayvsr/config.h"
#include "models/seedvr2/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

struct CheckLog {
  struct Entry {
    std::string section;
    std::string message;
  };
  std::vector<Entry> failures;
  std::size_t total_checks = 0;

  void check(bool cond, std::string_view section, const std::string& msg) {
    ++total_checks;
    if (!cond) failures.push_back(Entry{std::string(section), msg});
  }
};

struct VramTier {
  std::string_view name;
  std::size_t total_gib;
  std::size_t free_mib;
  int cc;
  int sms;
  std::size_t l2_mib;
  bool is_wddm;
};

constexpr std::array<VramTier, 9> k_vram_tiers{{
    {"4g_sm86", 4, 3600, 86, 28, 3, true},
    {"6g_sm86", 6, 5500, 86, 30, 3, true},
    {"8g_sm89", 8, 7400, 89, 34, 32, false},
    {"12g_sm89", 12, 11200, 89, 46, 36, false},
    {"16g_sm89", 16, 15000, 89, 76, 64, false},
    {"24g_4090", 24, 23244, 89, 128, 72, false},
    {"32g_5090", 32, 31200, 120, 170, 96, false},
    {"48g_sm89", 48, 47000, 89, 142, 96, false},
    {"96g_pro6000", 96, 95000, 120, 188, 128, false},
}};

enum class QuantMode : std::uint8_t { bf16, int8, w4a8, w4a4, nvfp4 };

struct QuantSpec {
  QuantMode mode;
  std::string_view name;
  linear::Format format;
  linear::Path path;
  double bytes_per_param;
};

constexpr std::array<QuantSpec, 5> k_quants{{
    {QuantMode::bf16, "bf16", linear::Format::bf16, linear::Path::base, 2.0},
    {QuantMode::int8, "int8", linear::Format::int8, linear::Path::base, 1.02},
    {QuantMode::w4a8, "w4a8", linear::Format::int4, linear::Path::w4a8, 0.56},
    {QuantMode::w4a4, "w4a4", linear::Format::int4, linear::Path::base, 0.54},
    {QuantMode::nvfp4, "nvfp4", linear::Format::nvfp4, linear::Path::base, 0.58},
}};

struct ShapeSpec {
  std::string_view label;
  int width;
  int height;
  int frames;
};

struct FamilySpec {
  std::string_view id;
  int blocks;
  int hidden;
  int ffn;
  int spatial_stride;
  int temporal_stride;
  int streams;
  double block_compute_ms;
  bool supports_4bit;
  std::array<ShapeSpec, 3> shapes;
};

constexpr std::array<FamilySpec, 6> k_families{{
    {"h3-ref2va",
     model::block_count,
     model::hidden,
     model::ffn,
     model::latent_pixels * model::patch,
     4,
     1,
     8.0,
     true,
     {{{"480p_22f", 832, 480, 22}, {"720p_45f", 1280, 704, 45}, {"1080p_73f", 1920, 1088, 73}}}},
    {"h3-fl2va",
     model::block_count,
     model::hidden,
     model::ffn,
     model::latent_pixels * model::patch,
     4,
     1,
     8.0,
     true,
     {{{"480p_22f", 832, 480, 22}, {"720p_45f", 1280, 704, 45}, {"1080p_73f", 1920, 1088, 73}}}},
    {"h3-image",
     model::block_count,
     model::hidden,
     model::ffn,
     model::latent_pixels * model::patch,
     1,
     1,
     5.0,
     true,
     {{{"1024_1f", 1024, 1024, 1}, {"1440x2560_1f", 1440, 2560, 1}, {"2048_1f", 2048, 2048, 1}}}},
    {"ideogram4",
     32,
     3584,
     10752,
     models::ideogram4::k_spatial_multiple,
     1,
     1,
     3.5,
     false,
     {{{"1024_1f", 1024, 1024, 1}, {"1536_1f", 1536, 1536, 1}, {"2048_1f", 2048, 2048, 1}}}},
    {"seedvr2",
     36,
     models::seedvr2::k_dim_7b,
     8192,
     16,
     4,
     2,
     4.5,
     false,
     {{{"720p_5f", 1280, 720, 5}, {"1080p_17f", 1920, 1088, 17}, {"4k_1f", 3840, 2160, 1}}}},
    {"relayvsr",
     models::relayvsr::k_dit_depth,
     models::relayvsr::k_dit_dim,
     models::relayvsr::k_dit_ffn_dim,
     models::relayvsr::k_flash_pixel_shuffle,
     4,
     1,
     4.0,
     false,
     {{{"720p_5f", 1280, 720, 5}, {"1080p_17f", 1920, 1088, 17}, {"1080p_33f", 1920, 1088, 33}}}},
}};

gpu::Facts make_facts(const VramTier& t) noexcept {
  return {
      .cc = t.cc,
      .sms = t.sms,
      .l2 = t.l2_mib * k_mib,
      .persisting_l2_max = (t.l2_mib / 2) * k_mib,
      .smem_per_sm = std::size_t{100} << 10,
      .smem = std::size_t{99} << 10,
      .vram = t.total_gib * k_gib,
      .has_fp8 = t.cc >= 89,
      .has_fp4 = t.cc == 120 || t.cc == 121,
      .is_integrated = false,
  };
}

std::size_t block_bytes_for(const FamilySpec& fam, const QuantSpec& q) noexcept {
  const std::size_t h = static_cast<std::size_t>(fam.hidden);
  const std::size_t f = static_cast<std::size_t>(fam.ffn);
  const std::size_t params = static_cast<std::size_t>(fam.streams) * (4 * h * h + 3 * h * f);
  const double raw = static_cast<double>(params) * q.bytes_per_param;
  return (static_cast<std::size_t>(raw) + k_mib - 1) / k_mib * k_mib;
}

std::size_t tokens_for(const FamilySpec& fam, const ShapeSpec& sh) noexcept {
  const std::size_t lat_t =
      (fam.temporal_stride > 1) ? static_cast<std::size_t>((sh.frames - 1) / fam.temporal_stride + 1) : 1u;
  const std::size_t gh = static_cast<std::size_t>(std::max(1, sh.height / fam.spatial_stride));
  const std::size_t gw = static_cast<std::size_t>(std::max(1, sh.width / fam.spatial_stride));
  return lat_t * gh * gw + 256u;
}

std::array<vram::Option, 3> build_options(const FamilySpec& fam, const ShapeSpec& sh, std::size_t blk_bytes) noexcept {
  const std::size_t tokens = tokens_for(fam, sh);
  const std::size_t act_base = tokens * static_cast<std::size_t>(fam.hidden) * sizeof(std::uint16_t);
  const std::size_t ws_base = std::clamp(act_base * 8, 512 * k_mib, 3200 * k_mib);
  const std::size_t ws_chunked = std::max(ws_base * 6 / 10, 384 * k_mib);
  const std::size_t ws_tight = std::max(ws_base * 4 / 10, 256 * k_mib);
  const std::size_t fixed = std::max(static_cast<std::size_t>(fam.hidden) * 4096, 8 * k_mib);
  return {{
      {.fixed_bytes = fixed, .workspace_bytes = ws_base, .ring_bytes = vram::sat_add(blk_bytes, blk_bytes), .extra_ms = 0.0, .allow_graph = true},
      {.fixed_bytes = fixed, .workspace_bytes = ws_chunked, .ring_bytes = vram::sat_add(blk_bytes, blk_bytes), .extra_ms = 2.0, .allow_graph = true},
      {.fixed_bytes = fixed, .workspace_bytes = ws_tight, .ring_bytes = blk_bytes, .extra_ms = 6.0, .non_overlap_ms = 1.5, .allow_graph = false},
  }};
}

const VramTier& tier_by_name(std::string_view name) noexcept {
  for (const auto& t : k_vram_tiers)
    if (t.name == name) return t;
  return k_vram_tiers.back();
}

const FamilySpec& family_by_id(std::string_view id) noexcept {
  for (const auto& f : k_families)
    if (f.id == id) return f;
  return k_families.front();
}

vram::Pick eval_pick(const FamilySpec& fam, std::size_t shape_idx, const QuantSpec& q, const VramTier& vt,
                     bool* out_allow_graph = nullptr) {
  const std::size_t blk = block_bytes_for(fam, q);
  const std::vector<std::size_t> blocks(static_cast<std::size_t>(fam.blocks), blk);
  const auto opts = build_options(fam, fam.shapes[shape_idx], blk);
  const std::size_t free_b = vt.free_mib * k_mib;
  const std::size_t usable =
      vram::usable_with_floor(free_b, vram::startup_floor_bytes(vt.is_wddm, free_b, vt.total_gib * k_gib), 0);
  const vram::Pick p = vram::pick(usable, blocks, opts, 24.0, fam.block_compute_ms);
  if (out_allow_graph) *out_allow_graph = (p.index >= 0) && opts[static_cast<std::size_t>(p.index)].allow_graph;
  return p;
}

void test_invariant1_footprint_conservation_and_monotonicity(CheckLog& log) {
  for (const FamilySpec& fam : k_families) {
    for (const ShapeSpec& sh : fam.shapes) {
      std::array<std::array<int, k_vram_tiers.size()>, k_quants.size()> res_grid{};
      std::array<std::array<int, k_vram_tiers.size()>, k_quants.size()> fit_grid{};

      for (std::size_t qi = 0; qi < k_quants.size(); ++qi) {
        const QuantSpec& q = k_quants[qi];
        if (!fam.supports_4bit && q.mode != QuantMode::bf16 && q.mode != QuantMode::int8) continue;

        const std::size_t blk_bytes = block_bytes_for(fam, q);
        const std::vector<std::size_t> blocks(static_cast<std::size_t>(fam.blocks), blk_bytes);
        const std::size_t total_block_bytes = blk_bytes * static_cast<std::size_t>(fam.blocks);
        const auto opts = build_options(fam, sh, blk_bytes);

        int prev_fit = 0;
        for (std::size_t vi = 0; vi < k_vram_tiers.size(); ++vi) {
          const VramTier& vt = k_vram_tiers[vi];
          const std::string tag =
              std::string(fam.id) + "/" + std::string(sh.label) + "/" + std::string(q.name) + "/" + std::string(vt.name);

          const std::size_t cuda_free = vt.is_wddm ? (vt.total_gib + 8) * k_gib : vt.free_mib * k_mib;
          const std::size_t nvml_free = vt.free_mib * k_mib;
          const std::size_t clamped_free = std::min(cuda_free, nvml_free);
          const std::size_t floor_b = vram::startup_floor_bytes(vt.is_wddm, clamped_free, vt.total_gib * k_gib);
          const std::size_t usable = vram::usable_with_floor(clamped_free, floor_b, 0);
          log.check(usable <= nvml_free && usable == vram::sat_sub(clamped_free, floor_b), "inv1_vram_clamp",
                    tag + ": WDDM/NVML clamp mismatch");

          const std::size_t same_opt_avail = vram::sat_sub(usable, vram::sat_add(opts[2].fixed_bytes, opts[2].workspace_bytes));
          const int fit_r = vram::fit_resident(same_opt_avail, blocks);
          log.check(fit_r >= prev_fit, "inv1_monotonic_vram", tag + ": fit_resident regressed as VRAM increased");
          prev_fit = fit_r;
          fit_grid[qi][vi] = fit_r;

          const vram::Pick p = vram::pick(usable, blocks, opts, 24.0, fam.block_compute_ms);
          if (p.index >= 0) {
            const vram::Option& chosen = opts[static_cast<std::size_t>(p.index)];
            log.check(p.resident_blocks >= 0 && p.resident_blocks <= fam.blocks && p.peak_bytes <= usable,
                      "inv1_conservation", tag + ": pick bounds or budget exceeded");
            const std::size_t expected_peak =
                (p.resident_blocks == fam.blocks)
                    ? vram::sat_add(vram::sat_add(chosen.fixed_bytes, total_block_bytes), chosen.workspace_bytes)
                    : vram::sat_add(vram::sat_add(chosen.fixed_bytes, chosen.workspace_bytes),
                                    vram::sat_add(chosen.ring_bytes, static_cast<std::size_t>(p.resident_blocks) * blk_bytes));
            log.check(p.peak_bytes == expected_peak, "inv1_conservation", tag + ": peak conservation mismatch");
          }
          res_grid[qi][vi] = p.index >= 0 ? p.resident_blocks : -1;

          const vram::RingPlan rp = vram::pick_ring_plan(same_opt_avail, blocks, blk_bytes, 24.0, fam.block_compute_ms);
          log.check(rp.resident_layers >= 0 && rp.resident_layers <= fam.blocks, "inv1_ring", tag + ": ring bounds");
          if (rp.resident_layers == fam.blocks) {
            log.check(rp.ring_slots == 0, "inv1_ring", tag + ": full resident plan wasted ring_slots");
          } else {
            log.check(rp.ring_slots == 1 || rp.ring_slots == 2, "inv1_ring", tag + ": streamed ring_slots not 1|2");
            if (same_opt_avail >= blk_bytes) {
              const std::size_t used =
                  (static_cast<std::size_t>(rp.resident_layers) + static_cast<std::size_t>(rp.ring_slots)) * blk_bytes;
              log.check(used <= same_opt_avail, "inv1_ring", tag + ": ring plan exceeded avail");
            }
          }
        }
      }

      for (std::size_t vi = 0; vi < k_vram_tiers.size(); ++vi) {
        const std::string tag =
            std::string(fam.id) + "/" + std::string(sh.label) + "/" + std::string(k_vram_tiers[vi].name);
        const int f_bf16 = fit_grid[static_cast<std::size_t>(QuantMode::bf16)][vi];
        const int f_int8 = fit_grid[static_cast<std::size_t>(QuantMode::int8)][vi];
        const int r_bf16 = res_grid[static_cast<std::size_t>(QuantMode::bf16)][vi];
        const int r_int8 = res_grid[static_cast<std::size_t>(QuantMode::int8)][vi];
        log.check(f_int8 >= f_bf16, "inv1_monotonic_quant", tag + ": int8 fit_resident < bf16");
        if (r_bf16 >= 0) log.check(r_int8 >= 0, "inv1_monotonic_quant", tag + ": int8 infeasible when bf16 feasible");
        if (r_bf16 == fam.blocks) log.check(r_int8 == fam.blocks, "inv1_monotonic_quant", tag + ": int8 dropped full residency");
        if (fam.supports_4bit) {
          const int f_w4a8 = fit_grid[static_cast<std::size_t>(QuantMode::w4a8)][vi];
          const int f_nvfp4 = fit_grid[static_cast<std::size_t>(QuantMode::nvfp4)][vi];
          const int r_w4a8 = res_grid[static_cast<std::size_t>(QuantMode::w4a8)][vi];
          const int r_nvfp4 = res_grid[static_cast<std::size_t>(QuantMode::nvfp4)][vi];
          log.check(f_w4a8 >= f_int8 && f_nvfp4 >= f_int8, "inv1_monotonic_quant", tag + ": 4-bit fit_resident < int8");
          if (r_int8 >= 0) log.check(r_w4a8 >= 0 && r_nvfp4 >= 0, "inv1_monotonic_quant", tag + ": 4-bit infeasible");
          if (r_int8 == fam.blocks) {
            log.check(r_w4a8 == fam.blocks && r_nvfp4 == fam.blocks, "inv1_monotonic_quant",
                      tag + ": 4-bit dropped full residency");
          }
        }
      }
    }
  }
}

void test_invariant2_feasibility_floors_and_arch_gates(CheckLog& log) {
  for (std::string_view fam_id : {"h3-ref2va", "h3-fl2va", "h3-image"}) {
    const FamilySpec& fam = family_by_id(fam_id);
    bool allow_graph_24 = false;
    const vram::Pick p24 = eval_pick(fam, 1, k_quants[static_cast<std::size_t>(QuantMode::int8)], tier_by_name("24g_4090"),
                                     &allow_graph_24);
    log.check(p24.index >= 0 && p24.resident_blocks == model::block_count && allow_graph_24, "inv2_24g_h3_int8_floor",
              std::string(fam_id) + " INT8 on 24G must stay 50/50 resident with cuda_graph=ON");

    for (std::string_view t48_96 : {"48g_sm89", "96g_pro6000"}) {
      const vram::Pick p_bf = eval_pick(fam, 1, k_quants[static_cast<std::size_t>(QuantMode::bf16)], tier_by_name(t48_96));
      log.check(p_bf.index >= 0 && p_bf.resident_blocks == model::block_count, "inv2_48g_96g_bf16",
                std::string(fam_id) + " BF16 on " + std::string(t48_96) + " must stay 50/50 resident");
    }
    for (QuantMode qm : {QuantMode::w4a8, QuantMode::w4a4, QuantMode::nvfp4}) {
      const vram::Pick p16 = eval_pick(fam, 1, k_quants[static_cast<std::size_t>(qm)], tier_by_name("16g_sm89"));
      log.check(p16.index >= 0 && p16.resident_blocks == model::block_count, "inv2_16g_4bit_floor",
                std::string(fam_id) + " 4-bit on 16G must stay 50/50 resident");
    }

    const vram::Pick p8 = eval_pick(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], tier_by_name("8g_sm89"));
    const vram::Pick p12 = eval_pick(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], tier_by_name("12g_sm89"));
    const vram::Pick p16 = eval_pick(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], tier_by_name("16g_sm89"));
    log.check(p8.index >= 0 && p12.index >= 0 && p16.index >= 0, "inv2_consumer_feasibility",
              std::string(fam_id) + " INT8 must remain feasible (0 OOM) on 8/12/16G");
    log.check(p16.resident_blocks > p12.resident_blocks && p12.resident_blocks > p8.resident_blocks,
              "inv2_consumer_floors", std::string(fam_id) + " INT8 resident blocks must climb 8G < 12G < 16G");
  }

  models::ideogram4::ArchConfig ig{};
  ig.emb_dim = 3584;
  ig.num_layers = 32;
  ig.num_heads = 14;
  ig.head_dim = 256;
  ig.intermediate_size = 10752;
  ig.adaln_dim = 2048;
  ig.in_channels = 128;
  ig.out_channels = 128;
  ig.ref_in_channels = 512;
  ig.llm_features_dim = 3584 * static_cast<int>(models::ideogram4::k_qwen3vl_tap_layers.size());
  const std::size_t ig_i8 = models::ideogram4::Ideogram4Dit::estimate_vram_bytes(ig, linear::Format::int8, 4352);
  const std::size_t ig_bf = models::ideogram4::Ideogram4Dit::estimate_vram_bytes(ig, linear::Format::bf16, 4352);
  log.check(ig_i8 > 0 && ig_bf > ig_i8, "inv2_ideogram4_est", "Ideogram4 estimate must satisfy 0 < int8 < bf16");
  const std::size_t vae_1k = flux2_vae::AutoEncoder::decode_working_bytes(1024, 1024);
  const std::size_t vae_2k = flux2_vae::AutoEncoder::decode_working_bytes(2048, 2048);
  log.check(vae_1k > 0 && vae_2k >= vae_1k, "inv2_ideogram4_vae", "Flux2 VAE working bytes must grow with res");

  for (const VramTier& vt : k_vram_tiers) {
    const gpu::Facts f = make_facts(vt);
    log.check(gpu::pick(f, {}).support == gpu::Support::tested, "inv2_gpu_pick", std::string(vt.name) + ": tested");
    log.check(gpu::supported(linear::Format::bf16, linear::Path::base, f) &&
                  gpu::supported(linear::Format::int8, linear::Path::base, f) &&
                  gpu::supported(linear::Format::int4, linear::Path::w4a8, f),
              "inv2_gpu_pick", std::string(vt.name) + ": bf16/int8/w4a8 must be supported");
    log.check(gpu::supported(linear::Format::int4, linear::Path::base, f) == (vt.cc < 90), "inv2_gpu_pick",
              std::string(vt.name) + ": w4a4 s4x4 MMA gate mismatch");
    log.check(gpu::supported(linear::Format::nvfp4, linear::Path::base, f) == (vt.cc == 120 || vt.cc == 121),
              "inv2_gpu_pick", std::string(vt.name) + ": nvfp4 gate mismatch");
  }
}

void test_invariant3_stage_handoff_and_host_spill(CheckLog& log) {
  struct HostCfg {
    std::string_view name;
    std::size_t total_gib, avail_gib, pin_cap_gib;
    bool allow_pin;
  };
  constexpr std::array<HostCfg, 6> k_hosts{{
      {"linux_16g", 16, 13, 12, true},
      {"linux_32g", 32, 27, 24, true},
      {"linux_64g", 64, 54, 48, true},
      {"linux_128g", 128, 108, 96, true},
      {"win_32g", 32, 26, 16, true},
      {"uma_128g", 128, 108, 0, false},
  }};

  text_encoder::Config qwen32{};
  qwen32.layers = 64;
  qwen32.hidden = model::text_dim;
  qwen32.q_heads = 64;
  qwen32.kv_heads = 8;
  qwen32.head_dim = text_encoder::k_head_dim;
  qwen32.ffn = 25600;
  qwen32.vocab = 151936;

  for (const VramTier& vt : k_vram_tiers) {
    const std::size_t cap = vt.total_gib * k_gib;
    const std::size_t te_bf = text_encoder::estimate_vram_bytes(text_encoder::WeightPrecision::bf16, 512, 0, 0, cap, false, qwen32);
    const std::size_t te_i8 = text_encoder::estimate_vram_bytes(text_encoder::WeightPrecision::int8, 512, 0, 0, cap, false, qwen32);
    const std::size_t te_w4 = text_encoder::estimate_vram_bytes(text_encoder::WeightPrecision::w4a8, 512, 0, 0, cap, false, qwen32);
    log.check(te_bf > 0 && te_i8 > 0 && te_w4 > 0, "inv3_stage_handoff", std::string(vt.name) + ": te_est > 0");
    if (vt.total_gib >= 24) {
      log.check(te_w4 <= te_i8 && te_i8 <= te_bf, "inv3_stage_handoff",
                std::string(vt.name) + ": roomy te_est ordering w4a8 <= int8 <= bf16");
    }
  }

  for (const HostCfg& hc : k_hosts) {
    const os::HostBudget hb{hc.total_gib * k_gib, hc.avail_gib * k_gib, hc.pin_cap_gib * k_gib, hc.allow_pin};
    const std::size_t reserve = os::host_reserve_bytes(hb.total_bytes);
    log.check(reserve <= hb.total_bytes / 4, "inv3_host_spill", std::string(hc.name) + ": reserve <= 25%");
    for (std::size_t spill_gib : {std::size_t{0}, std::size_t{4}, std::size_t{12}, std::size_t{26}, std::size_t{40}}) {
      const std::size_t need = spill_gib * k_gib;
      const os::HostTier tier = os::plan_host_tier(need, need, hb);
      const bool fits_ram = hb.avail_bytes > reserve && need <= (hb.avail_bytes - reserve);
      log.check((tier != os::HostTier::disk) == fits_ram, "inv3_host_spill", std::string(hc.name) + ": disk gate");
      if (!hc.allow_pin) log.check(tier != os::HostTier::host_pinned, "inv3_host_spill", std::string(hc.name) + ": UMA no pin");
      if (tier == os::HostTier::host_pinned) log.check(need <= hb.pin_free_bytes, "inv3_host_spill", std::string(hc.name) + ": pin cap");
    }
  }

  const os::HostBudget roomy_h{64 * k_gib, 54 * k_gib, 48 * k_gib, true};
  const os::HostBudget tight_h{16 * k_gib, 10 * k_gib, 8 * k_gib, true};
  constexpr std::size_t k_codec_vram = 1 * k_gib;
  log.check(vram::eval_codec_retention(8 * k_gib, roomy_h, 24 * k_gib, k_codec_vram, false, true) == vram::CodecRetain::oneshot,
            "inv3_codec_retain", "oneshot must always evict regardless of ample RAM/VRAM");
  log.check(vram::eval_codec_retention(26 * k_gib, tight_h, 24 * k_gib, k_codec_vram, true, false) == vram::CodecRetain::host_ram_insufficient,
            "inv3_codec_retain", "26 GiB aux on 16 GiB host must return host_ram_insufficient");
  log.check(vram::eval_codec_retention(4 * k_gib, roomy_h, 512 * k_mib, k_codec_vram, false, false) == vram::CodecRetain::vram_tight,
            "inv3_codec_retain", "512 MiB usable VRAM < 1 GiB codec footprint without preload must return vram_tight");
  log.check(vram::eval_codec_retention(4 * k_gib, roomy_h, 512 * k_mib, k_codec_vram, true, false) == vram::CodecRetain::keep,
            "inv3_codec_retain", "explicit preload with ample host RAM overrides vram_tight");
  log.check(vram::eval_codec_retention(8 * k_gib, roomy_h, 24 * k_gib, k_codec_vram, false, false) == vram::CodecRetain::keep,
            "inv3_codec_retain", "64 GiB RAM + 24 GiB VRAM keeps codec resident");
}

void test_invariant4_h3_geometry_and_windowing(CheckLog& log) {
  struct GeoCase {
    std::string_view name;
    int width, height, frames, win_frames, overlap_frames;
    bool is_image;
  };
  constexpr std::array<GeoCase, 9> k_cases{{
      {"img_1024", 1024, 1024, 1, 0, 0, true},
      {"img_1440x2560", 1440, 2560, 1, 0, 0, true},
      {"vid_480p_22f", 832, 480, 22, 0, 0, false},
      {"vid_720p_45f", 1280, 704, 45, 0, 0, false},
      {"vid_720p_73f_win", 1280, 704, 73, 45, 13, false},
      {"vid_720p_121f_win", 1280, 704, 121, 45, 13, false},
      {"vid_1080p_73f_win", 1920, 1088, 73, 37, 9, false},
      {"vid_720p_241f_win", 1280, 704, 241, 61, 17, false},
      {"vid_auto_mp_73f", 0, 0, 73, 45, 13, false},
  }};

  for (const GeoCase& gc : k_cases) {
    tela_inputs in{};
    in.width = gc.width;
    in.height = gc.height;
    in.frames = gc.frames;
    in.prompt = "matrix geometry probe";
    engine::PackSettings ps;
    ps.is_image_model = gc.is_image;
    ps.audio_mode = gc.is_image ? engine::AudioMode::none : engine::AudioMode::generate;
    const engine::Geometry g = engine::geometry(in, ps);
    const std::string tag = std::string(gc.name);

    log.check(g.width > 0 && g.height > 0 && (g.width % 32) == 0 && (g.height % 32) == 0 && g.video_t >= 1,
              "inv4_geometry", tag + ": invalid output geometry");
    log.check(gc.is_image ? (g.video_t == 1 && g.audio_t == 0) : (g.audio_t > 0), "inv4_geometry", tag + ": modality");

    const engine::WindowPlan wp = engine::plan_windows(g.video_t, g.audio_t, 0, gc.win_frames, gc.overlap_frames);
    log.check(!wp.windows.empty() && wp.windows.front().video_begin == 0 &&
                  wp.windows.back().video_begin + wp.windows.back().video_len == g.video_t,
              "inv4_windowing", tag + ": window coverage mismatch");

    std::vector<double> cov(static_cast<std::size_t>(g.video_t), 0.0);
    for (std::size_t wi = 0; wi < wp.windows.size(); ++wi) {
      const engine::Window& w = wp.windows[wi];
      log.check(w.video_len > 0 && w.video_begin >= 0 && w.video_begin + w.video_len <= g.video_t &&
                    w.video_weights.size() == static_cast<std::size_t>(w.video_len),
                "inv4_windowing", tag + ": window bounds");
      if (wi > 0) {
        log.check(w.video_begin > wp.windows[wi - 1].video_begin &&
                      w.video_begin <= wp.windows[wi - 1].video_begin + wp.windows[wi - 1].video_len,
                  "inv4_windowing", tag + ": non-monotonic or gapped windows");
      }
      for (int j = 0; j < w.video_len; ++j) {
        const float wt = w.video_weights[static_cast<std::size_t>(j)];
        log.check(std::isfinite(wt) && wt >= 0.f && wt <= 1.0001f, "inv4_windowing", tag + ": bad pyramid weight");
        cov[static_cast<std::size_t>(w.video_begin + j)] += static_cast<double>(wt);
      }
      log.check(engine::window_tokens_fit_int(engine::estimate_window_tokens(g, {}, w.video_len)),
                "inv4_windowing", tag + ": token estimate overflowed int32");
    }
    for (int t = 0; t < g.video_t; ++t) log.check(cov[static_cast<std::size_t>(t)] > 0.0, "inv4_windowing", tag + ": gap");

    const engine::WindowSchedule ws = engine::resolve_window_schedule({.mode = engine::WindowBlendMode::auto_}, 6, false);
    log.check(engine::plan_window_pins(wp, ws).size() == wp.windows.size(), "inv4_windowing", tag + ": pin count");
  }
}

void test_invariant5_cache_and_blob_eviction(CheckLog& log) {
  int prompt_calls = 0, sheet_calls = 0;
  engine::Encoders enc{};
  enc.prompt = [&](const tela_inputs& in, const engine::Geometry&) {
    ++prompt_calls;
    engine::Prompt p;
    const std::size_t len = std::max<std::size_t>(4, std::string_view(in.prompt ? in.prompt : "").size());
    p.tags.assign(len, 1);
    p.states.resize(len * model::text_dim, __float2bfloat16_rn(0.125f));
    return p;
  };
  enc.sheets = [&](const tela_inputs&, const engine::Geometry& g) {
    ++sheet_calls;
    const int sh = g.sheets[0].height / 16, sw = g.sheets[0].width / 16;
    return std::vector<engine::Sheet>{{std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw}};
  };

  engine::Cache cache("ckpt_a|int8", enc);
  std::vector<std::uint8_t> rgb_a(64 * 64 * 3, 42), rgb_b(64 * 64 * 3, 99);
  tela_inputs in{};
  in.width = 128;
  in.height = 128;
  in.frames = 1;
  in.prompt = "first prompt";
  in.sheet = rgb_a.data();
  in.sheet_width = 64;
  in.sheet_height = 64;
  engine::PackSettings ps;
  ps.is_image_model = true;
  ps.audio_mode = engine::AudioMode::none;
  const engine::Geometry g = engine::geometry(in, ps);

  log.check(!cache.refresh(in, g).is_hit && prompt_calls == 1 && sheet_calls == 1, "inv5_cache", "cold miss");
  log.check(cache.refresh(in, g).is_hit && prompt_calls == 1 && sheet_calls == 1, "inv5_cache", "warm hit");
  in.prompt = "second prompt";
  log.check(!cache.refresh(in, g).is_hit && prompt_calls == 2 && sheet_calls == 1, "inv5_cache", "prompt invalidation");
  in.sheet = rgb_b.data();
  log.check(!cache.refresh(in, g).is_hit && prompt_calls == 3 && sheet_calls == 2, "inv5_cache", "sheet invalidation");

  check::ScratchDir scratch("release_matrix_blobs");
  constexpr std::size_t k_blob_cap = 24 * 1024;
  const BlobStore store(scratch.dir, engine::k_prompt_blob_version, k_blob_cap);
  const std::vector<std::byte> payload(10 * 1024, std::byte{0x5A});
  auto hex_key = [](int idx) {
    char buf[65];
    std::snprintf(buf, sizeof(buf), "%064x", idx);
    return std::string(buf);
  };
  for (int i = 1; i <= 6; ++i) store.store(hex_key(i), payload);
  std::size_t total_disk = 0, file_count = 0;
  for (const auto& entry : fs::directory_iterator(scratch.dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".blob") {
      total_disk += static_cast<std::size_t>(entry.file_size());
      ++file_count;
    }
  }
  log.check(total_disk <= k_blob_cap && file_count >= 1 && file_count <= 2, "inv5_blob_eviction", "cap eviction");
  std::vector<std::byte> loaded;
  log.check(store.load(hex_key(6), loaded) && loaded.size() == payload.size(), "inv5_blob_eviction", "newest readable");
}

}

int main() {
  return check::run("release_matrix", [] {
    CheckLog log;
    test_invariant1_footprint_conservation_and_monotonicity(log);
    test_invariant2_feasibility_floors_and_arch_gates(log);
    test_invariant3_stage_handoff_and_host_spill(log);
    test_invariant4_h3_geometry_and_windowing(log);
    test_invariant5_cache_and_blob_eviction(log);

    std::printf("[release_matrix] total_checks=%zu failures=%zu\n", log.total_checks, log.failures.size());
    if (!log.failures.empty()) {
      for (std::size_t i = 0; i < std::min<std::size_t>(log.failures.size(), 25); ++i) {
        std::fprintf(stderr, "  FAIL [%s] %s\n", log.failures[i].section.c_str(), log.failures[i].message.c_str());
      }
      check::require(false, "release_matrix recorded " + std::to_string(log.failures.size()) + " invariant failures");
    }
    check::require(log.total_checks >= 2000, "release_matrix must exercise >= 2000 coupled invariant checks");
  });
}
