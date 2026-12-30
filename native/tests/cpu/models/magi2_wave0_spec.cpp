#include "common/test_support.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring_feeder.h"
#include "core/safetensors.h"
#include "core/tier_plan.h"
#include "lora/types.h"
#include "models/common/fit.h"
#include "models/common/quant_meta.h"
#include "models/common/resample.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using check::TempDir;
using namespace tela;

struct TensorBuf {
  std::string name;
  Dtype dtype = Dtype::u8;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs) {
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  }
  write_safetensors(path, views);
}

TensorBuf u8_buf(std::string name, std::string_view text) {
  std::vector<std::byte> bytes(text.size());
  std::memcpy(bytes.data(), text.data(), text.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(text.size())}, std::move(bytes)};
}

TensorBuf f32_buf(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  std::vector<std::byte> bytes(vals.size() * sizeof(float));
  std::memcpy(bytes.data(), vals.data(), bytes.size());
  return {std::move(name), Dtype::f32, std::move(shape), std::move(bytes)};
}

TensorBuf bf16_buf(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  std::vector<std::uint16_t> bits(vals.size());
  for (std::size_t i = 0; i < vals.size(); ++i) bits[i] = bf16::from_f32(vals[i]);
  std::vector<std::byte> bytes(bits.size() * sizeof(std::uint16_t));
  std::memcpy(bytes.data(), bits.data(), bytes.size());
  return {std::move(name), Dtype::bf16, std::move(shape), std::move(bytes)};
}

void test_quant_meta_pure_host() {
  TempDir td("magi2_wave0_quant_meta");
  const fs::path path = td.dir / "quant_meta.safetensors";
  write_pack(path, {
                       u8_buf("w4a8.comfy_quant",
                              R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256,"group_size":128})"),
                       u8_buf("nvfp4.comfy_quant", R"({"format":"nvfp4","group_size":16,"convrot_groupsize":null})"),
                       u8_buf("int8.comfy_quant",
                              R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})"),
                       u8_buf("int8_norot_null.comfy_quant",
                              R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":null})"),
                       u8_buf("int8_rot_null.comfy_quant",
                              R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":null})"),
                       u8_buf("bad_json.comfy_quant", "{not-json"),
                       u8_buf("bad_gs.comfy_quant", R"({"format":"asym_w4a8_int8","group_size":96})"),
                       u8_buf("bad_convrot_gs.comfy_quant",
                              R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":128})"),
                       u8_buf("zero_gs.comfy_quant", R"({"format":"asym_w4a8_int8","group_size":0})"),
                       u8_buf("bad_convrot_type.comfy_quant", R"({"format":"int8_tensorwise","convrot":"yes"})"),
                   });
  const Safetensors st(path);

  require(tela::is_pow2(1u) && tela::is_pow2(16u) && tela::is_pow2(256u) &&
              !tela::is_pow2(0u) && !tela::is_pow2(96u),
          "is_pow2 bounds");
  require(quant::is_power_of_four(4) && quant::is_power_of_four(16) && quant::is_power_of_four(256) &&
              !quant::is_power_of_four(1) && !quant::is_power_of_four(128) && !quant::is_power_of_four(-16),
          "is_power_of_four bounds");

  require(quant::has_comfy_quant(st, "w4a8"), "has_comfy_quant w4a8");
  require(!quant::has_comfy_quant(st, "missing"), "has_comfy_quant missing");

  const auto w4 = quant::parse_comfy_quant(st, "w4a8");
  require(w4.has_value() && w4->format == "asym_w4a8_int8" && w4->convrot == true && w4->convrot_groupsize == 256 &&
              w4->group_size == 128,
          "parse asym_w4a8_int8 spec");
  require(quant::require_convrot_groupsize(st, "w4a8", 6144, "asym_w4a8_int8") == 256,
          "require_convrot_groupsize asym_w4a8_int8");
  quant::verify_convrot_256(st, "w4a8", 6144, "asym_w4a8_int8");
  quant::verify_convrot_256(st, "int8", 6144);

  const auto fp4 = quant::parse_comfy_quant(st, "nvfp4");
  require(fp4.has_value() && fp4->format == "nvfp4" && fp4->group_size == 16 && !fp4->convrot.has_value() &&
              fp4->convrot_groupsize == 0,
          "parse nvfp4 spec with null convrot_groupsize");
  const auto norot = quant::parse_comfy_quant(st, "int8_norot_null");
  require(norot.has_value() && norot->convrot == false && norot->convrot_groupsize == 0,
          "convrot=false allows null convrot_groupsize");
  require(quant::require_convrot_groupsize(st, "int8_norot_null", 256, "int8_tensorwise") == 0,
          "convrot=false with null convrot_groupsize returns 0");
  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "int8_rot_null"); }).empty(),
          "convrot=true rejects null convrot_groupsize");

  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "bad_json"); }).empty(), "reject malformed JSON");
  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "bad_gs"); }).empty(), "reject non-pow2 group_size");
  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "bad_convrot_gs"); }).empty(),
          "reject non-pow4 convrot_groupsize");
  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "zero_gs"); }).empty(), "reject zero group_size");
  require(!error_of([&] { (void)quant::parse_comfy_quant(st, "bad_convrot_type"); }).empty(),
          "reject non-bool convrot");
  require(!error_of([&] { quant::verify_convrot_256(st, "w4a8", 6144, "int8_tensorwise"); }).empty(),
          "reject mismatched expected_format");
}

void test_tier_plan_wddm_beyond_32gib_and_ledger() {
  constexpr std::size_t MiB = std::size_t(1) << 20;
  constexpr std::size_t GiB = std::size_t(1) << 30;
  constexpr std::size_t k_piece_bytes = 480 * MiB;

  for (std::size_t total_gib : {std::size_t(4), std::size_t(32), std::size_t(128), std::size_t(256)}) {
    const std::size_t piece_count = (total_gib * GiB) / k_piece_bytes;
    std::vector<core::PieceSpec> pieces(piece_count, core::PieceSpec{k_piece_bytes, 0});
    const core::TierPlanInput input{
        .vram_budget_bytes = 0,
        .host_pin_budget_bytes = total_gib * GiB + 8 * GiB,
        .slab_max_bytes = 2 * GiB,
        .max_slabs = 256,
        .piece_align_bytes = 256,
    };
    const core::TierPlan plan = core::plan_tiers(pieces, input);
    require(plan.pieces.size() == piece_count, "placement count matches piece count");
    require(plan.vram_count == 0 && plan.disk_count == 0 && plan.host_pinned_count == int(piece_count),
            "all pieces fit in Tier 1");
    if (total_gib >= 128) {
      require(plan.slabs.size() > 16u, "must exceed legacy 16-slice 32 GiB ceiling");
    }
    for (std::size_t si = 0; si < plan.slabs.size(); ++si) {
      require(plan.slabs[si].bytes <= 2 * GiB, "slab respects 2 GiB WDDM ceiling");
      require(plan.slabs[si].piece_count > 0, "slab non-empty");
    }
    for (std::size_t i = 0; i < piece_count; ++i) {
      const core::PiecePlacement& pl = plan.pieces[i];
      require(pl.tier == core::ResidencyTier::host_pinned && pl.slab_index >= 0, "piece placed in slab");
      const core::SlabSpec& slab = plan.slabs[static_cast<std::size_t>(pl.slab_index)];
      require(pl.slab_offset_bytes + pieces[i].bytes <= slab.bytes, "zero cross-slab piece straddling");
    }
  }

  std::vector<core::PieceSpec> pieces(40, core::PieceSpec{480 * MiB, 0});
  auto make_ledger = [](std::size_t ram_bytes, std::size_t pin_bytes) {
    admission::Limit ram_lim{.resource = {admission::ResourceKind::ram, 0},
                             .account = {.free_bytes = ram_bytes, .floor_bytes = 0, .cap_bytes = ram_bytes}};
    admission::Limit pin_lim{.resource = {admission::ResourceKind::pin, 0},
                             .account = {.free_bytes = pin_bytes, .floor_bytes = 0, .cap_bytes = pin_bytes}};
    return std::make_unique<admission::Ledger>(std::vector<admission::Limit>{ram_lim, pin_lim});
  };

  auto admit_slabs_once = [](core::TierPlan& plan, admission::Ledger& ledger,
                             std::vector<admission::Ledger::Grant>& grants) -> bool {
    grants.clear();
    constexpr admission::Resource k_ram{admission::ResourceKind::ram, 0};
    constexpr admission::Resource k_pin{admission::ResourceKind::pin, 0};
    for (std::size_t si = 0; si < plan.slabs.size(); ++si) {
      const std::size_t b = plan.slabs[si].bytes;
      const admission::Amount reqs[2] = {{k_ram, b, 0}, {k_pin, b, 0}};
      try {
        grants.push_back(ledger.reserve(reqs));
      } catch (const admission::Exhausted&) {
        return core::spill_tier1_from_slab(plan, si);
      }
    }
    return false;
  };

  auto ledger = make_ledger(100 * GiB, 6 * GiB);
  core::TierPlan tight_plan = core::plan_tiers(
      pieces, core::TierPlanInput{.vram_budget_bytes = 0, .host_pin_budget_bytes = 64 * GiB, .slab_max_bytes = 2 * GiB});
  std::vector<admission::Ledger::Grant> grants;
  const bool spilled = admit_slabs_once(tight_plan, *ledger, grants);
  require(spilled, "mid-fill pin exhaustion must spill tail to Tier 2");
  require(grants.size() == tight_plan.slabs.size() && !grants.empty(), "kept admitted prefix slabs");
  require(tight_plan.disk_count > 0 && tight_plan.host_pinned_count + tight_plan.disk_count == int(pieces.size()),
          "spilled pieces moved cleanly to disk");
  ledger->verify();
  require(ledger->snapshot().healthy, "ledger healthy after partial-pin spillover");

  core::TierPlan roomy_plan = core::plan_tiers(
      pieces, core::TierPlanInput{.vram_budget_bytes = 4 * GiB, .host_pin_budget_bytes = 64 * GiB});
  auto big_ledger = make_ledger(96 * GiB, 96 * GiB);
  std::vector<admission::Ledger::Grant> conv_grants;
  require(!admit_slabs_once(roomy_plan, *big_ledger, conv_grants), "roomy fits 100%");
  core::TierPlan small_plan = core::plan_tiers(
      pieces, core::TierPlanInput{.vram_budget_bytes = 0, .host_pin_budget_bytes = 4 * GiB});
  require(!admit_slabs_once(small_plan, *big_ledger, conv_grants), "shrink converges");
  require(!admit_slabs_once(roomy_plan, *big_ledger, conv_grants), "regrow converges");
  conv_grants.clear();
  grants.clear();
  big_ledger->verify();
  require(big_ledger->snapshot().healthy, "big ledger healthy after bidirectional rebudget");
  for (const auto& lim : big_ledger->snapshot().limits) {
    require(lim.account.owned_bytes == 0 && lim.account.pending_bytes == 0, "0 leaked grants after teardown");
  }

  const std::vector<core::PieceSpec> mixed = {
      {0, 0}, {500 * MiB, 0}, {0, 0}, {3 * GiB, 0}, {500 * MiB, 0}, {500 * MiB, 0},
  };
  const core::TierPlan mixed_plan = core::plan_tiers(
      mixed, core::TierPlanInput{.vram_budget_bytes = 0, .host_pin_budget_bytes = 8 * GiB, .slab_max_bytes = 2 * GiB});
  require(mixed_plan.pieces[0].tier == core::ResidencyTier::vram &&
              mixed_plan.pieces[2].tier == core::ResidencyTier::vram,
          "0-byte pieces placed in vram without creating 0-byte slabs");
  require(mixed_plan.pieces[3].tier == core::ResidencyTier::disk, "piece > slab_max_bytes goes directly to disk");
  require(mixed_plan.pieces[1].tier == core::ResidencyTier::host_pinned &&
              mixed_plan.pieces[4].tier == core::ResidencyTier::host_pinned &&
              mixed_plan.pieces[5].tier == core::ResidencyTier::host_pinned,
          "normal pieces placed in Tier-1 slabs");
  for (const core::SlabSpec& slab : mixed_plan.slabs) {
    require(slab.bytes > 0 && slab.bytes <= 2 * GiB && slab.piece_count > 0, "no 0-byte slabs");
    for (int k = 0; k < slab.piece_count; ++k) {
      const core::PiecePlacement& pl = mixed_plan.pieces[static_cast<std::size_t>(slab.first_piece + k)];
      require(pl.tier == core::ResidencyTier::host_pinned, "slab piece range stays strictly contiguous");
    }
  }
}

void test_resample_polyphase_fp64_oracle() {
  constexpr double k_lp = 6.0;
  constexpr double k_rolloff = 0.99;
  constexpr double k_pi = std::numbers::pi_v<double>;

  const std::pair<int, int> cases[] = {{44100, 24000}, {48000, 16000}, {24000, 44100}};
  for (const auto& [in_rate, out_rate] : cases) {
    constexpr int count = 512;
    std::vector<float> pcm(count * 2);
    for (int i = 0; i < count; ++i) {
      pcm[std::size_t(i) * 2 + 0] = std::sin(0.037f * float(i)) + 0.4f * std::cos(0.11f * float(i));
      pcm[std::size_t(i) * 2 + 1] = std::cos(0.053f * float(i)) - 0.3f * std::sin(0.17f * float(i));
    }
    const media::ResampledAudio got = media::resample_polyphase(pcm.data(), count, 2, in_rate, 2, out_rate);

    const std::int64_t g = std::gcd(std::int64_t(in_rate), std::int64_t(out_rate));
    const std::int64_t orig = std::int64_t(in_rate) / g;
    const std::int64_t neu = std::int64_t(out_rate) / g;
    const double base_d = double(std::min(orig, neu)) * k_rolloff;
    const std::int64_t width = static_cast<std::int64_t>(std::ceil(k_lp * double(orig) / base_d));
    const std::int64_t taps = 2 * width + orig;
    require(got.count == int(div_up(neu * std::int64_t(count), orig)), "resample count exact");

    double worst = 0.0;
    for (int ch = 0; ch < 2; ++ch) {
      for (int o = 0; o < got.count; ++o) {
        const std::int64_t group = o / neu;
        const std::int64_t phase = o % neu;
        double sum = 0.0;
        for (std::int64_t j = 0; j < taps; ++j) {
          const std::int64_t at = group * orig + j - width;
          if (at < 0 || at >= count) continue;
          double t = double(-phase) / double(neu) + double(j - width) / double(orig);
          t = std::clamp(t * base_d, -k_lp, k_lp);
          const double win = std::pow(std::cos(t * k_pi / k_lp / 2.0), 2.0);
          const double tp = t * k_pi;
          const double sinc = (tp == 0.0) ? 1.0 : (std::sin(tp) / tp);
          sum += (sinc * win * (base_d / double(orig))) * double(pcm[std::size_t(at) * 2 + std::size_t(ch)]);
        }
        const float actual = got.samples[std::size_t(ch) * std::size_t(got.count) + std::size_t(o)];
        worst = std::max(worst, std::fabs(double(actual) - sum));
      }
    }
    require(worst < 1e-5, "resample_polyphase table tight bounds match unoptimized FP64 sinc oracle");
  }
}

void test_fit_pad_white() {
  std::vector<std::uint8_t> red(4 * 2 * 3);
  for (std::size_t i = 0; i < 4 * 2; ++i) {
    red[i * 3 + 0] = 200;
    red[i * 3 + 1] = 10;
    red[i * 3 + 2] = 20;
  }
  const std::vector<std::uint8_t> padded = vae::fit_pad_white(red.data(), 4, 2, 8, 8);
  require(padded.size() == 8 * 8 * 3, "fit_pad_white output size");
  require(padded[0] == 255 && padded[1] == 255 && padded[2] == 255, "top letterbox is pure white");
  const std::size_t center_px = (4 * 8 + 4) * 3;
  require(padded[center_px + 0] > 180 && padded[center_px + 1] < 30 && padded[center_px + 2] < 40,
          "center preserves input image");
  require(!error_of([&] { (void)vae::fit_pad_white(nullptr, 4, 2, 8, 8); }).empty(), "reject null rgb");
}

std::vector<lora::Alias> multi_modality_aliases(const void*, std::string_view raw_key) {
  if (raw_key == "layers.2.mlp.modality_gate_up_proj") {
    return {
        lora::Alias{"layers.2.mlp.video_gate_up_proj", 0, false, 0},
        lora::Alias{"layers.2.mlp.audio_gate_up_proj", 0, false, 1},
        lora::Alias{"layers.2.mlp.text_gate_up_proj", 0, false, 2},
    };
  }
  return {};
}

void test_lora_slice_axis0_and_aliases() {
  TempDir td("magi2_wave0_lora_3d");
  const fs::path lora_path = td.dir / "v4_stacked.safetensors";

  constexpr int M = 3;
  constexpr int R = 4;
  constexpr int K = 8;
  constexpr int N = 6;
  std::vector<float> down(M * R * K);
  std::vector<float> up(M * N * R);
  for (int m = 0; m < M; ++m) {
    for (int i = 0; i < R * K; ++i) down[std::size_t(m * R * K + i)] = float(m + 1) * 0.25f + float(i) * 0.01f;
    for (int i = 0; i < N * R; ++i) up[std::size_t(m * N * R + i)] = float(m + 1) * 0.5f - float(i) * 0.01f;
  }
  write_pack(lora_path, {
                            f32_buf("layers.2.mlp.modality_gate_up_proj.lora_down.weight", {M, R, K}, down),
                            f32_buf("layers.2.mlp.modality_gate_up_proj.lora_up.weight", {M, N, R}, up),
                            f32_buf("layers.2.mlp.modality_gate_up_proj.alpha", {1}, {4.0f}),
                        });

  const std::vector<lora::Linear> linears = {
      {.key = "layers.2.mlp.video_gate_up_proj", .rows = N, .cols = K, .block = 2},
      {.key = "layers.2.mlp.audio_gate_up_proj", .rows = N, .cols = K, .block = 2},
      {.key = "layers.2.mlp.text_gate_up_proj", .rows = N, .cols = K, .block = 2},
  };
  lora::BlockMask blocks;
  blocks.set(2);
  const std::vector<lora::File> files = {
      {.path = lora_path, .strength = 1.0f, .apply = lora::Apply::branch, .sigma = {0.1f, 0.9f}, .blocks = blocks},
  };
  lora::KeyOps ops{};
  ops.aliases = &multi_modality_aliases;

  const lora::Stack stack = lora::open(files, linears, ops);
  require(stack.stats[0].matched_adapters == 3, "3-D stacked adapter expanded into 3 targets");
  require(stack.stats[0].skipped_tensors == 0, "0 skipped tensors");

  std::vector<std::vector<std::uint16_t>> emitted_bf16;
  lora::detail::EmitOps emit{};
  emit.ctx = &emitted_bf16;
  emit.emit_bf16 = [](void* ctx, std::vector<std::uint16_t>&& vec) -> const void* {
    auto* store = static_cast<std::vector<std::vector<std::uint16_t>>*>(ctx);
    store->push_back(std::move(vec));
    return store->back().data();
  };
  emit.emit_raw = [](void*, const Safetensors&, const TensorView&, std::size_t) -> const void* { return nullptr; };
  emit.emit_f32 = [](void*, std::vector<float>&&) -> const float* { return nullptr; };

  const char* keys[3] = {"layers.2.mlp.video_gate_up_proj", "layers.2.mlp.audio_gate_up_proj",
                         "layers.2.mlp.text_gate_up_proj"};
  for (int m = 0; m < 3; ++m) {
    require(lora::has_entries(stack, lora::Apply::branch, keys[m]), "branch entry present for modality");
    const auto slots = lora::detail::emit_factor_slots(stack, lora::Apply::branch, keys[m], emit);
    require(slots.size() == 1 && slots[0].rank == 8 && slots[0].out_rows == N, "emitted padded rank-8 slot");
    require(slots[0].sigma.lo == 0.1f && slots[0].sigma.hi == 0.9f, "sigma gate propagated");
    const auto* a_ptr = static_cast<const std::uint16_t*>(slots[0].p0);
    const float got_a0 = bf16::to_f32(a_ptr[0]);
    const float want_a0 = float(m + 1) * 0.25f;
    require(std::fabs(got_a0 - want_a0) < 1e-2f, "slice_axis0 picked exact modality plane");
  }

  {
    const fs::path bf16_exact_path = td.dir / "v4_bf16_r8.safetensors";
    constexpr int R8 = 8;
    std::vector<float> down8(M * R8 * K), up8(M * N * R8);
    for (int m = 0; m < M; ++m) {
      for (int i = 0; i < R8 * K; ++i) down8[std::size_t(m * R8 * K + i)] = float(m + 1) * 0.5f;
      for (int i = 0; i < N * R8; ++i) up8[std::size_t(m * N * R8 + i)] = float(m + 1) * 0.25f;
    }
    write_pack(bf16_exact_path, {
                                    bf16_buf("layers.2.mlp.modality_gate_up_proj.lora_down.weight", {M, R8, K}, down8),
                                    bf16_buf("layers.2.mlp.modality_gate_up_proj.lora_up.weight", {M, N, R8}, up8),
                                });
    const std::vector<lora::File> bf16_files = {{.path = bf16_exact_path, .strength = 1.0f, .apply = lora::Apply::branch}};
    const lora::Stack bf16_stack = lora::open(bf16_files, linears, ops);
    struct RawCapture {
      int raw_calls = 0;
      std::vector<std::vector<std::uint16_t>> raw_planes;
      std::vector<std::vector<std::uint16_t>> conv_planes;
    } cap;
    lora::detail::EmitOps raw_emit{};
    raw_emit.ctx = &cap;
    raw_emit.emit_bf16 = [](void* ctx, std::vector<std::uint16_t>&& vec) -> const void* {
      auto* c = static_cast<RawCapture*>(ctx);
      c->conv_planes.push_back(std::move(vec));
      return c->conv_planes.back().data();
    };
    raw_emit.emit_raw = [](void* ctx, const Safetensors&, const TensorView& view, std::size_t bytes) -> const void* {
      auto* c = static_cast<RawCapture*>(ctx);
      ++c->raw_calls;
      std::vector<std::uint16_t> copy(bytes / sizeof(std::uint16_t));
      std::memcpy(copy.data(), view.data, bytes);
      c->raw_planes.push_back(std::move(copy));
      return c->raw_planes.back().data();
    };
    raw_emit.emit_f32 = [](void*, std::vector<float>&&) -> const float* { return nullptr; };
    for (int m = 0; m < M; ++m) {
      const auto slots = lora::detail::emit_factor_slots(bf16_stack, lora::Apply::branch, keys[m], raw_emit);
      require(slots.size() == 1 && slots[0].rank == R8, "BF16 rank-8 exact slot");
      const float a0 = bf16::to_f32(static_cast<const std::uint16_t*>(slots[0].p0)[0]);
      const float b0 = bf16::to_f32(static_cast<const std::uint16_t*>(slots[0].p1)[0]);
      require(std::fabs(a0 - float(m + 1) * 0.5f) < 1e-2f && std::fabs(b0 - float(m + 1) * 0.25f) < 1e-2f,
              "BF16 zero-copy emit_raw sub-view plane values exact");
    }
    require(cap.raw_calls == 6 && cap.conv_planes.empty(), "BF16 unpadded 3-D slices used zero-copy emit_raw");

    const fs::path bf16_pad_path = td.dir / "v4_bf16_r4.safetensors";
    write_pack(bf16_pad_path, {
                                  bf16_buf("layers.2.mlp.modality_gate_up_proj.lora_down.weight", {M, R, K}, down),
                                  bf16_buf("layers.2.mlp.modality_gate_up_proj.lora_up.weight", {M, N, R}, up),
                              });
    const std::vector<lora::File> stacked_files = {
        {.path = bf16_pad_path, .strength = 1.0f, .apply = lora::Apply::branch},
        {.path = lora_path, .strength = 0.5f, .apply = lora::Apply::branch},
    };
    const lora::Stack stacked = lora::open(stacked_files, linears, ops);
    cap = {};
    const auto packed_slots = lora::detail::emit_factor_slots(stacked, lora::Apply::branch, keys[1], raw_emit);
    require(packed_slots.size() == 1 && packed_slots[0].rank == 8 && cap.raw_calls == 0,
            "multi-entry stacked slice_axis0 packs ranks via read_bf16_2d");
    const auto* pa = static_cast<const std::uint16_t*>(packed_slots[0].p0);
    require(std::fabs(bf16::to_f32(pa[0]) - 0.5f) < 1e-2f && std::fabs(bf16::to_f32(pa[R * K]) - 0.5f) < 1e-2f,
            "stacked slice_axis0 planes match exact modality 1");
  }

  {
    const fs::path diff_path = td.dir / "v4_diff_3d.safetensors";
    std::vector<float> diff_w(M * N * K), diff_b(M * N);
    for (int m = 0; m < M; ++m) {
      for (int i = 0; i < N * K; ++i) diff_w[std::size_t(m * N * K + i)] = float(m + 1) * 0.125f;
      for (int i = 0; i < N; ++i) diff_b[std::size_t(m * N + i)] = float(m + 1) * 2.0f + float(i);
    }
    write_pack(diff_path, {
                              bf16_buf("layers.2.mlp.modality_gate_up_proj.diff", {M, N, K}, diff_w),
                              f32_buf("layers.2.mlp.modality_gate_up_proj.diff_b", {M, N}, diff_b),
                          });
    std::vector<lora::Linear> bias_linears = linears;
    for (auto& lin : bias_linears) lin.has_bias = true;
    const std::vector<lora::File> diff_files = {{.path = diff_path, .strength = 0.5f, .apply = lora::Apply::fold}};
    const lora::Stack diff_stack = lora::open(diff_files, bias_linears, ops);
    for (int m = 0; m < M; ++m) {
      require(lora::has_entries(diff_stack, lora::Apply::fold, keys[m]), "3-D diff matched");
      require(lora::has_bias_entries(diff_stack, lora::Apply::fold, keys[m]), "2-D diff_b matched");
      std::vector<float> bias(N, 1.0f);
      lora::fold_bias(diff_stack, lora::Apply::fold, keys[m], bias);
      for (int r = 0; r < N; ++r) {
        const float want = 1.0f + 0.5f * (float(m + 1) * 2.0f + float(r));
        require(std::fabs(bias[static_cast<std::size_t>(r)] - want) < 1e-5f, "2-D diff_b fold_bias exact");
      }
    }
  }

  {
    const fs::path oob_path = td.dir / "v4_oob.safetensors";
    write_pack(oob_path, {
                             f32_buf("layers.2.mlp.modality_gate_up_proj.lora_down.weight", {2, R, K},
                                     std::vector<float>(2 * R * K, 0.1f)),
                             f32_buf("layers.2.mlp.modality_gate_up_proj.lora_up.weight", {2, N, R},
                                     std::vector<float>(2 * N * R, 0.1f)),
                         });
    const std::vector<lora::File> oob_files = {{.path = oob_path, .strength = 1.0f, .apply = lora::Apply::branch}};
    require(!error_of([&] { (void)lora::open(oob_files, linears, ops); }).empty(),
            "reject slice_axis0 >= shape[0]");

    const fs::path mismatch_path = td.dir / "v4_axis0_mismatch.safetensors";
    write_pack(mismatch_path, {
                                  f32_buf("layers.2.mlp.modality_gate_up_proj.lora_down.weight", {3, R, K},
                                          std::vector<float>(3 * R * K, 0.1f)),
                                  f32_buf("layers.2.mlp.modality_gate_up_proj.lora_up.weight", {4, N, R},
                                          std::vector<float>(4 * N * R, 0.1f)),
                              });
    const std::vector<lora::File> mm_files = {{.path = mismatch_path, .strength = 1.0f, .apply = lora::Apply::branch}};
    require(!error_of([&] { (void)lora::open(mm_files, linears, ops); }).empty(),
            "reject mismatched 3-D lora_down/lora_up axis-0");
  }
}

void test_ring_feeder_reset_pure_host() {
  std::vector<int> uploaded;
  RingFeeder feeder(4, 2, [&](int piece) { uploaded.push_back(piece); });
  feeder.prefetch();
  for (int p = 0; p < 4; ++p) {
    feeder.wait_issued(p);
    if (p == 1) {
      require(!error_of([&] { feeder.reset(); }).empty(), "RingFeeder::reset rejects active unreleased pass");
    }
    feeder.notify_released(p + 1, true);
  }
  feeder.reset();
  feeder.prefetch();
  for (int p = 0; p < 4; ++p) {
    feeder.wait_issued(p);
    feeder.notify_released(p + 1, true);
  }
  feeder.stop();
  require(uploaded.size() == 8 && uploaded[0] == 0 && uploaded[4] == 0 && uploaded[7] == 3,
          "RingFeeder reused cleanly across reset()");
}

}  // namespace

int main() {
  return check::run("magi2_wave0_spec", [] {
    test_quant_meta_pure_host();
    test_tier_plan_wddm_beyond_32gib_and_ledger();
    test_resample_polyphase_fp64_oracle();
    test_fit_pad_white();
    test_lora_slice_axis0_and_aliases();
    test_ring_feeder_reset_pure_host();
  });
}
