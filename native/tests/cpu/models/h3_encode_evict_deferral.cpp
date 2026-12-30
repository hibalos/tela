#include "common/test_support.h"
#include "core/os.h"
#include "models/h3/cache.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr std::size_t GiB = std::size_t(1) << 30;

constexpr std::array<text_encoder::WeightPrecision, 6> k_all_precisions{{
    text_encoder::WeightPrecision::int8,
    text_encoder::WeightPrecision::int4,
    text_encoder::WeightPrecision::w4a8,
    text_encoder::WeightPrecision::nvfp4,
    text_encoder::WeightPrecision::nvfp4a8,
    text_encoder::WeightPrecision::bf16,
}};

text_encoder::Config small_qwen_config() noexcept {
  text_encoder::Config cfg = text_encoder::Config::qwen3vl_32b();
  cfg.hidden = 2048;
  cfg.layers = 24;
  cfg.q_heads = 16;
  cfg.kv_heads = 4;
  cfg.head_dim = 128;
  cfg.ffn = 8192;
  return cfg;
}

engine::Prompt make_dummy_prompt(int tokens, std::uint8_t tag) {
  engine::Prompt p;
  p.states.assign(std::size_t(tokens) * model::text_dim, __nv_bfloat16{});
  p.tags.assign(static_cast<std::size_t>(tokens), tag);
  return p;
}

void test_streaming_working_set_all_precisions() {
  const text_encoder::Config full_cfg = text_encoder::Config::qwen3vl_32b();
  const text_encoder::Config small_cfg = small_qwen_config();

  for (text_encoder::WeightPrecision prec : k_all_precisions) {
    const std::size_t ws_32b = text_encoder::streaming_working_set_bytes(full_cfg, prec);
    const std::size_t ws_small = text_encoder::streaming_working_set_bytes(small_cfg, prec);
    require(ws_32b > (std::size_t(256) << 20) && ws_32b < 2 * GiB,
            "32B streaming working set must be bounded to 1-layer staging + base");
    require(ws_small > (std::size_t(256) << 20) && ws_small < ws_32b,
            "streaming_working_set_bytes must derive 1-layer staging dynamically from Config dims");
  }
  require(text_encoder::streaming_working_set_bytes(full_cfg, text_encoder::WeightPrecision::bf16) >
              text_encoder::streaming_working_set_bytes(full_cfg, text_encoder::WeightPrecision::int8),
          "bf16 streaming staging exceeds int8");
  require(text_encoder::streaming_working_set_bytes(full_cfg, text_encoder::WeightPrecision::int8) >
              text_encoder::streaming_working_set_bytes(full_cfg, text_encoder::WeightPrecision::int4),
          "int8 streaming staging exceeds int4");
}

void test_encode_evict_host_need_all_precisions() {
  const text_encoder::Config cfg = text_encoder::Config::qwen3vl_32b();
  const os::HostBudget ample_pinned{
      .total_bytes = 128 * GiB,
      .avail_bytes = 100 * GiB,
      .pin_free_bytes = 80 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  const os::HostBudget host_pageable{
      .total_bytes = 128 * GiB,
      .avail_bytes = 100 * GiB,
      .pin_free_bytes = 1 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  const os::HostBudget disk_tight{
      .total_bytes = 32 * GiB,
      .avail_bytes = 14 * GiB,
      .pin_free_bytes = 10 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };

  for (text_encoder::WeightPrecision prec : k_all_precisions) {
    const std::size_t full_bytes = (prec == text_encoder::WeightPrecision::bf16) ? (60 * GiB)
                                   : (prec == text_encoder::WeightPrecision::int8) ? (24 * GiB)
                                                                                   : (16 * GiB);
    const std::size_t stream_bytes = text_encoder::streaming_working_set_bytes(cfg, prec);
    const bool is_packed_default = (prec == text_encoder::WeightPrecision::int4);

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = true,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = ample_pinned,
            }) == 0,
            "resident text needs 0 host bytes for encode_evict");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = true,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = ample_pinned,
            }) == 0,
            "dit_load_pending needs 0 host bytes for encode_evict");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = disk_tight,
            }) == stream_bytes,
            "disk-tier budget streams from disk for all 6 precisions");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = false,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = ample_pinned,
            }) == (is_packed_default ? full_bytes : stream_bytes),
            "!can_preload_text streams on load_host_layers, allocates RAM on load_packed_layers when tier!=disk");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = host_pageable,
            }) == (is_packed_default ? full_bytes : stream_bytes),
            "host_pageable tier streams on load_host_layers and allocates RAM on load_packed_layers");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = ample_pinned,
            }) == full_bytes,
            "ample host_pinned tier charges full_host_bytes for all 6 precisions");

    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = false,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 95 * GiB,
                .host_budget = ample_pinned,
            }) == stream_bytes,
            "peer_host_need_bytes pushing total into disk tier switches to streaming_working_set_bytes");
  }

  for (text_encoder::WeightPrecision prec :
       {text_encoder::WeightPrecision::nvfp4, text_encoder::WeightPrecision::nvfp4a8}) {
    const std::size_t full_bytes = 16 * GiB;
    const std::size_t stream_bytes = text_encoder::streaming_working_set_bytes(cfg, prec);
    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = false,
                .is_comfy_nvfp4 = true,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = host_pageable,
            }) == full_bytes,
            "Comfy NVFP4 follows load_packed_layers (allocates RAM when tier!=disk)");
    require(models::h3::encode_evict_host_need_bytes({
                .has_resident_text = false,
                .dit_load_pending = false,
                .can_preload_text = true,
                .is_comfy_nvfp4 = true,
                .precision = prec,
                .config = cfg,
                .full_host_bytes = full_bytes,
                .peer_host_need_bytes = 0,
                .host_budget = disk_tight,
            }) == stream_bytes,
            "Comfy NVFP4 streams from disk when tier==disk");
  }
}

void test_prompt_miss_deferral_both_sites() {
  std::vector<std::uint8_t> sheet_a(std::size_t(32) * 32 * 3, 17);
  std::vector<std::uint8_t> sheet_b(std::size_t(32) * 32 * 3, 99);
  tela_picture pic{sheet_a.data(), 32, 32, 0.0, 0};
  tela_inputs in{};
  in.prompt = "deferred encode_evict prompt";
  in.sheet = pic.rgb;
  in.sheet_width = pic.width;
  in.sheet_height = pic.height;
  in.width = 64;
  in.height = 64;
  in.frames = 1;

  engine::PackSettings pack{};
  pack.is_image_model = true;
  const engine::Geometry geom = engine::geometry(in, pack);

  int miss_calls = 0;
  int prompt_encodes = 0;
  int sheet_encodes = 0;
  bool disk_hit = false;
  const std::function<void()> on_miss = [&] { ++miss_calls; };

  engine::Encoders enc{
      .try_prompt_cache = [&](const tela_inputs&, const engine::Geometry&) -> std::optional<engine::Prompt> {
        return disk_hit ? std::optional<engine::Prompt>(make_dummy_prompt(8, 2)) : std::nullopt;
      },
      .prepare = [&](const tela_inputs&, const engine::Geometry&, bool np, bool, bool, bool, bool) {
        models::h3::invoke_on_prompt_miss(np, &on_miss);
      },
      .should_overlap = [] { return false; },
      .set_overlap = [](bool) {},
      .prompt = [&](const tela_inputs&, const engine::Geometry&) {
        ++prompt_encodes;
        return make_dummy_prompt(8, 1);
      },
      .sheets = [&](const tela_inputs&, const engine::Geometry& g) {
        ++sheet_encodes;
        return std::vector<engine::Sheet>{{{}, g.sheets[0].height / 16, g.sheets[0].width / 16, {}}};
      },
  };

  engine::Cache cache("deferral_id", enc);
  (void)cache.refresh(in, geom, false);
  require(miss_calls == 1 && prompt_encodes == 1 && sheet_encodes == 1,
          "prepare site: cold prompt miss invokes on_prompt_miss once");

  (void)cache.refresh(in, geom, false);
  require(miss_calls == 1 && prompt_encodes == 1 && sheet_encodes == 1,
          "prepare site: warm in-memory cache hit must NOT invoke on_prompt_miss");

  in.sheet = sheet_b.data();
  disk_hit = true;
  (void)cache.refresh(in, geom, false);
  require(miss_calls == 1 && prompt_encodes == 1 && sheet_encodes == 2,
          "prepare site: on-disk prompt cache hit with sheet miss must NOT invoke on_prompt_miss");

  engine::Cache fresh_cache("deferral_id", enc);
  const int before_disk_hit = miss_calls;
  (void)fresh_cache.refresh(in, geom, false);
  require(miss_calls == before_disk_hit && prompt_encodes == 1,
          "prepare site: cold in-memory + on-disk try_prompt_cache hit must NOT invoke on_prompt_miss");

  (void)fresh_cache.refresh(in, geom, true);
  require(miss_calls == before_disk_hit + 1 && prompt_encodes == 2,
          "prepare site: --encode-cache off bypass must invoke on_prompt_miss");

  int win_miss = 0;
  int win_encode = 0;
  std::vector<int> order;
  const std::function<void()> on_win_miss = [&] {
    ++win_miss;
    order.push_back(1);
  };

  const engine::Prompt hit_res = models::h3::resolve_window_prompt(
      true, [] { return std::optional<engine::Prompt>(make_dummy_prompt(4, 7)); }, &on_win_miss,
      [&] {
        ++win_encode;
        order.push_back(2);
        return make_dummy_prompt(4, 9);
      });
  require(win_miss == 0 && win_encode == 0 && hit_res.tags.size() == 4 && hit_res.tags[0] == 7,
          "prompt_for_window site: cache hit must NOT invoke on_prompt_miss");

  const engine::Prompt miss_res = models::h3::resolve_window_prompt(
      true, [] { return std::optional<engine::Prompt>{}; }, &on_win_miss,
      [&] {
        ++win_encode;
        order.push_back(2);
        return make_dummy_prompt(4, 9);
      });
  require(win_miss == 1 && win_encode == 1 && miss_res.tags.size() == 4 && miss_res.tags[0] == 9,
          "prompt_for_window site: cache miss must invoke on_prompt_miss once");
  require(order == std::vector<int>({1, 2}), "prompt_for_window site: on_prompt_miss runs before encode");

  order.clear();
  (void)models::h3::resolve_window_prompt(
      false, [] { return std::optional<engine::Prompt>(make_dummy_prompt(4, 7)); }, &on_win_miss,
      [&] {
        ++win_encode;
        order.push_back(2);
        return make_dummy_prompt(4, 3);
      });
  require(win_miss == 2 && win_encode == 2 && order == std::vector<int>({1, 2}),
          "prompt_for_window site: use_cache=false bypass invokes on_prompt_miss before encode");

  (void)models::h3::resolve_window_prompt(
      true, [] { return std::optional<engine::Prompt>{}; }, nullptr,
      [&] {
        ++win_encode;
        return make_dummy_prompt(2, 5);
      });
  require(win_encode == 3, "prompt_for_window site: null on_prompt_miss encodes cleanly");
}

void test_preload_degraded_log_includes_reserve_gib() {
  const os::HostBudget uncapped{
      .total_bytes = 32 * GiB,
      .avail_bytes = 20 * GiB,
      .pin_free_bytes = 10 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  const std::string line = engine::format_preload_degraded_log(24 * GiB, uncapped);
  require(line.find("preload_codecs degraded to disk") != std::string::npos, "missing degraded prefix: " + line);
  require(line.find("reason=host_ram_insufficient") != std::string::npos, "missing reason: " + line);
  require(line.find("need_gib=24.00") != std::string::npos, "missing need_gib: " + line);
  require(line.find("avail_gib=20.00") != std::string::npos, "missing avail_gib: " + line);
  require(line.find("reserve_gib=4.00") != std::string::npos, "missing reserve_gib=4.00: " + line);
  require(line.find("total_gib=32.00") != std::string::npos, "missing total_gib=32.00: " + line);

  const os::HostBudget capped{
      .total_bytes = 32 * GiB,
      .avail_bytes = 12 * GiB,
      .pin_free_bytes = 8 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 16 * GiB,
  };
  const std::string capped_line = engine::format_preload_degraded_log(16 * GiB, capped);
  require(capped_line.find("reserve_gib=2.00") != std::string::npos,
          "capped budget reserve_gib must derive from min(total, budget_cap): " + capped_line);
}

}  // namespace

int main() {
  return check::run("h3_encode_evict_deferral", [] {
    test_streaming_working_set_all_precisions();
    test_encode_evict_host_need_all_precisions();
    test_prompt_miss_deferral_both_sites();
    test_preload_degraded_log_includes_reserve_gib();
  });
}
