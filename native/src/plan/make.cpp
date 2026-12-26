#include "plan/plan.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::plan {

struct AdaptiveBoundary {
  std::unique_ptr<Pinned> h_step1, h_step2;
  std::size_t bytes = 0;

  void release() noexcept {
    h_step1.reset();
    h_step2.reset();
    bytes = 0;
  }

  void prepare(std::size_t boundary_bytes, std::size_t copy_bytes) {
    bytes = 0;
    if (boundary_bytes == 0) return;
    const std::size_t owned = (h_step1 ? h_step1->size() : 0) + (h_step2 ? h_step2->size() : 0);
    if (2 * boundary_bytes > host_pin_budget_bytes(owned)) {
      release();
      return;
    }
    const std::size_t headroom = os::host_pin_headroom_bytes();
    if (!h_step1 || h_step1->size() < boundary_bytes) h_step1 = try_pin(boundary_bytes, headroom);
    if (!h_step2 || h_step2->size() < boundary_bytes) h_step2 = try_pin(boundary_bytes, headroom);
    if (!h_step1 || !h_step2) {
      release();
      return;
    }
    bytes = copy_bytes;
  }
};

namespace {

using parse::fail;
using parse::number;

constexpr double k_ref_cache_auto_ratio = 0.35;

bool spark_rows_in_range(const plan::Layout& layout) {
  return spark::sparse_rows(layout) >= attn::k_spark_min_sparse_rows &&
         layout.rows <= attn::k_spark_max_rows;
}

bool spark_eligible(const Settings& settings, const plan::Layout& layout) {
  return settings.variant == Variant::spark && layout.rows >= settings.min_rows && spark_rows_in_range(layout);
}

bool use_active_spark_samples(const Settings& settings, const plan::Layout& layout, int blocks) {
  return ref_cache_active(settings, layout) || reuse_max_blocks(settings, layout, blocks) > 0;
}

void log_spark_fallback(const plan::Layout& layout) {
  log("plan", "spark_fallback=dense sparse_rows=" + std::to_string(spark::sparse_rows(layout)) +
                  " rows=" + std::to_string(layout.rows) +
                  " valid_sparse>=" + std::to_string(attn::k_spark_min_sparse_rows) +
                  " max_rows=" + std::to_string(attn::k_spark_max_rows));
}

int cached_reuse_blocks(const ReuseCache* cache, int reusable, int max_blocks) {
  if (!cache || reusable <= 0 || cache->heads() <= 0 || cache->head_dim() <= 0 || cache->hidden() <= 0 ||
      max_blocks <= 0)
    return 0;
  const std::size_t host = cache->host_bytes(),
                    b_bytes = ReuseCache::boundary_bytes(reusable, cache->hidden()),
                    s_bytes = ReuseCache::slot_bytes(reusable, cache->heads(), cache->head_dim());
  return (host >= b_bytes && s_bytes > 0) ? std::min(max_blocks, int((host - b_bytes) / s_bytes)) : 0;
}

bool parse_on_off(std::string_view key, std::string_view value) {
  if (value.empty() || value == "on" || value == "1") return true;
  if (value == "off" || value == "0") return false;
  fail(key, value, "on or off");
}

void parse_ref_cache(Settings& settings, std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(value);
  settings.ref_cache_mask = 0;
  if (low == "off" || low == "false") {
    settings.ref_cache = RefCache::off;
    return;
  }
  if (low.empty() || low == "dna" || low == "on" || low == "true") {
    settings.ref_cache = RefCache::on;
    return;
  }
  if (low == "auto") {
    settings.ref_cache = RefCache::auto_;
    return;
  }
  std::string_view steps_sv = low;
  if (steps_sv.starts_with("dna:")) steps_sv.remove_prefix(4);
  if (steps_sv.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
  std::uint64_t mask = 1ULL;
  for (std::size_t from = 0;;) {
    const std::size_t comma = steps_sv.find(',', from);
    const std::string_view part = steps_sv.substr(from, comma == std::string_view::npos ? comma : comma - from);
    if (part.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
    const int step = number<int>(key, value, part);
    if (step < 0 || step >= 64) fail(key, value, "step index must be in [0, 63]");
    mask |= (std::uint64_t(1) << step);
    if (comma == std::string_view::npos) break;
    from = comma + 1;
  }
  settings.ref_cache = RefCache::steps;
  settings.ref_cache_mask = mask;
}

bool ref_cache_is_full_step(const Settings& settings, int step, int steps) {
  if (settings.ref_cache == RefCache::off) return false;
  if (step == 0) return true;
  if (settings.ref_cache == RefCache::steps)
    return step > 0 && step < 64 && ((settings.ref_cache_mask >> step) & 1ULL) != 0;
  return steps > 8 && step == steps / 2;
}

std::string format_step_mask(std::uint64_t mask, int limit) {
  std::string out = "0";
  for (int s = 1; s < limit; ++s)
    if ((mask >> s) & 1ULL) out += "," + std::to_string(s);
  return out;
}

int step_reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.reuse_blocks == 0 || blocks <= 0) return 0;
  if (settings.reuse_adaptive) return scaled_blocks(k_adaptive_max_ratio, blocks);
  const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
  return std::min(base, blocks);
}

struct ReusePlan {
  int eff_max = 0, depth = 0;
  bool have_ab = false, is_store = false, is_load = false;
};

ReusePlan resolve_reuse(const Settings& settings, const Position& at, const ReuseCache* cache,
                        const AdaptiveBoundary* ab) {
  const int reusable = at.layout ? (at.layout->rows - reusable_begin(*at.layout)) : 0;
  const int max_blocks = at.layout ? reuse_max_blocks(settings, *at.layout, at.blocks) : 0;
  if (reusable <= 0 || max_blocks <= 0) return {};
  const bool ref_active = ref_cache_active(settings, *at.layout);
  const int eff_max = cache ? cached_reuse_blocks(cache, reusable, max_blocks) : max_blocks;
  const bool have_ab =
      !cache || (!ref_active && settings.reuse_adaptive && ab && ab->bytes > 0 && ab->h_step1 && ab->h_step2);
  const int depth = effective_reuse_depth(settings, at, eff_max, have_ab);
  const bool is_store =
      ref_active ? ref_cache_is_full_step(settings, at.step, at.steps) : (at.step == settings.reuse_anchor);
  const bool is_load = depth > 0 && (ref_active ? !is_store : (at.step > settings.reuse_anchor));
  return {eff_max, depth, have_ab, is_store, is_load};
}

attn::Rows rows_for(const plan::Layout& layout, int block, const ReusePlan& p) {
  if (p.depth <= 0 || block >= p.depth) return {layout.rows, attn::Reuse::none};
  if (p.is_store) return {layout.rows, attn::Reuse::store};
  if (p.is_load) return {reusable_begin(layout), attn::Reuse::load};
  return {layout.rows, attn::Reuse::none};
}

}

Resources::Resources() = default;
Resources::~Resources() = default;
Resources::Resources(Resources&&) noexcept = default;
Resources& Resources::operator=(Resources&&) noexcept = default;

int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t) {
  if (settings.qkv_chunk == 0) return 0;
  if (settings.qkv_chunk > 0) return rows > settings.qkv_chunk ? settings.qkv_chunk : 0;
  return rows > 32768 ? 4096 : 0;
}

bool is_dense_step(const Settings& settings, const Position& at) {
  return !spark_eligible(settings, *at.layout) || at.step < warmup_steps(settings, at.steps);
}

std::vector<std::int32_t> spark_samples(const Settings& settings, const plan::Layout& layout, int blocks) {
  return spark::samples(layout, use_active_spark_samples(settings, layout, blocks));
}

std::size_t dense_state_bytes(const plan::Layout& layout, int heads) {
  return 2 * std::size_t(heads) * layout.rows * sizeof(std::int32_t);
}

int warmup_steps(const Settings& settings, int steps) { return int(std::ceil(float(steps) * settings.warmup)); }

int reusable_begin(const plan::Layout& layout) { return layout.reusable_begin; }

bool ref_cache_active(const Settings& settings, const plan::Layout& layout) {
  if (settings.ref_cache == RefCache::off || layout.rows <= 0) return false;
  const int reusable = layout.rows - reusable_begin(layout);
  if (reusable <= 0) return false;
  if (settings.ref_cache == RefCache::auto_)
    return double(reusable) / double(layout.rows) >= k_ref_cache_auto_ratio;
  return true;
}

std::string ref_cache_steps_label(const Settings& settings, int steps) {
  if (settings.ref_cache == RefCache::off) return {};
  if (settings.ref_cache != RefCache::steps)
    return steps > 8 ? ("0," + std::to_string(steps / 2)) : std::string("0");
  return format_step_mask(settings.ref_cache_mask, std::min(64, std::max(1, steps)));
}

std::string ref_cache_mode_label(const Settings& settings) {
  if (settings.ref_cache == RefCache::off) return "off";
  if (settings.ref_cache == RefCache::on) return "dna";
  if (settings.ref_cache == RefCache::auto_) return "auto";
  return "dna:" + format_step_mask(settings.ref_cache_mask, 64);
}

void record_ref_cache_perf(const Settings& settings, const plan::Layout& layout, int steps,
                           const Resources& resources) {
  if (!ref_cache_active(settings, layout) || !resources.cache || resources.cache->host_bytes() == 0) return;
  const int reusable = layout.rows - reusable_begin(layout);
  const int ref_pct = int(std::lround(100.0 * double(reusable) / std::max(1, layout.rows)));
  perf::state().set_field("ref_cache", std::format("ON(steps={},ref={}%)", ref_cache_steps_label(settings, steps), ref_pct));
}

int reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_max_blocks(const Settings& settings, const plan::Layout& layout, int blocks) {
  if (ref_cache_active(settings, layout)) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, int step, int, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  if (settings.reuse_blocks == 0 || step < settings.reuse_anchor || blocks <= 0) return 0;
  if (!settings.reuse_adaptive) {
    const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
    return std::min(base, blocks);
  }
  const int rel = step - settings.reuse_anchor;
  if (rel == 1) return scaled_blocks(k_adaptive_step1_ratio, blocks);
  if (rel == 2) return scaled_blocks(k_adaptive_step2_ratio, blocks);
  return reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, const Position& at) {
  if (at.layout && ref_cache_active(settings, *at.layout)) return at.blocks;
  return reuse_blocks_for_step(settings, at.step, at.steps, at.blocks);
}

int effective_reuse_depth(const Settings& settings, const Position& at, int cached_blocks, bool have_ab) {
  if (!at.layout || cached_blocks <= 0 || at.layout->rows <= reusable_begin(*at.layout)) return 0;
  int depth = std::min(reuse_blocks_for_step(settings, at), cached_blocks);
  if (!ref_cache_active(settings, *at.layout) && settings.reuse_adaptive && !have_ab && depth > 0)
    depth = cached_blocks;
  return depth;
}

attn::Rows decide_rows(const Settings& settings, const Position& at) {
  return rows_for(*at.layout, at.block, resolve_reuse(settings, at, nullptr, nullptr));
}

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1, bool check_audio) {
  if (steps < 5) return false;
  if (settings.reuse_blocks != 0 && step == settings.reuse_anchor) return false;
  if (ref_cache_is_full_step(settings, step, steps)) return false;
  if (steps >= 12) {
    const int warmup = int(std::lround(0.24 * steps)), cooldown = int(std::lround(0.20 * steps));
    if (step < warmup || step >= steps - cooldown || consec_skips >= 2 || !have_metric) return false;
    if (settings.step_cache == StepCache::taylor && !have_prev2) return false;
    if (settings.step_cache != StepCache::tea && settings.step_cache != StepCache::taylor) return false;
    return last_rel_l1 <= settings.tea_threshold && (!check_audio || last_audio_rel_l1 <= settings.tea_threshold);
  }
  if (step < 3 || step >= steps - 1 || consec_skips > 0) return false;
  if (settings.step_cache == StepCache::tea) return have_metric && last_rel_l1 <= settings.tea_threshold;
  if (settings.step_cache == StepCache::taylor) return have_prev2 && step == steps - 2;
  return false;
}

bool wants_reblock_cache(const Settings& settings) noexcept {
  return settings.variant == Variant::spark && settings.reblock_reuse;
}

Resources open(const Settings& settings) {
  Resources resources;
  if (wants_reblock_cache(settings)) resources.reblock_cache = std::make_unique<ReblockCache>();
  if (settings.reuse_blocks != 0 || settings.ref_cache != RefCache::off) {
    resources.cache = std::make_unique<ReuseCache>();
    if (settings.reuse_adaptive) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
  }
  return resources;
}

void close(Resources& resources) {
  resources.cache.reset();
  resources.adaptive_boundaries.reset();
  resources.reblock_cache.reset();
  resources.step_cache = {};
}

void release_caches(Resources& resources) {
  sync(resources);
  if (resources.cache) resources.cache->release();
  if (resources.reblock_cache) resources.reblock_cache->release();
  if (resources.adaptive_boundaries) resources.adaptive_boundaries->release();
}

void sync(const Resources& resources) {
  if (resources.cache) gpu::sync_download(resources.cache->copy_stream());
  if (resources.reblock_cache) resources.reblock_cache->sync();
}

std::size_t state_bytes(const Settings& settings, const plan::Layout& layout, const ModelDims& dims) {
  const bool use_spark = spark_eligible(settings, layout);
  std::size_t bytes = dense_state_bytes(layout, dims.heads) + (use_spark ? spark::state_bytes(layout, dims.heads) : 0);
  if (reuse_max_blocks(settings, layout, dims.blocks) > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0) bytes = round_up(bytes, 256) + ReuseCache::slot_bytes(reusable, dims.heads, dims.head_dim);
  }
  return bytes;
}

std::size_t scratch_bytes(const Settings& settings, const plan::Layout& layout, int heads) {
  return spark_eligible(settings, layout) ? spark::scratch_bytes(layout, heads) : 0;
}

bool check_spark_eligible(const Settings& settings, const plan::Layout& layout) {
  if (settings.variant != Variant::spark) return false;
  if (spark_eligible(settings, layout)) return true;
  if (layout.rows >= settings.min_rows) {
    log_spark_fallback(layout);
    perf::state().note("spark_fallback", "dense");
  } else {
    log("plan", "spark_skipped=dense rows=" + std::to_string(layout.rows) +
                    " min_rows=" + std::to_string(settings.min_rows));
  }
  return false;
}

void begin(const Settings& settings, const plan::Layout& layout, const ModelDims& dims, Resources& resources,
           void* state, cudaStream_t stream, bool prepare_reblock) {
  const std::vector<std::int32_t> tables = dense::order(layout, dims.heads);
  CUDA_CHECK(cudaMemcpyAsync(state, tables.data(), tables.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  std::size_t used = dense_state_bytes(layout, dims.heads);
  const bool ref_active = ref_cache_active(settings, layout);
  const bool active_samples_only = use_active_spark_samples(settings, layout, dims.blocks);
  if (check_spark_eligible(settings, layout)) {
    spark::begin(layout, dims.heads, static_cast<char*>(state) + used, stream, active_samples_only);
    if (prepare_reblock && settings.reblock_reuse) {
      if (!resources.reblock_cache) resources.reblock_cache = std::make_unique<ReblockCache>();
      resources.reblock_cache->prepare(dims.blocks, spark::sparse_rows(layout), dims.heads);
    }
    used += spark::state_bytes(layout, dims.heads);
  }
  const int max_blocks = reuse_max_blocks(settings, layout, dims.blocks);
  const int reusable = max_blocks > 0 ? layout.rows - reusable_begin(layout) : 0;
  if (reusable <= 0) return;
  if (!resources.cache) throw std::runtime_error("plan::begin: reuse enabled without an open ReuseCache");
  resources.cache->prepare(max_blocks, reusable, dims.heads, dims.head_dim, dims.hidden,
                           static_cast<char*>(state) + round_up(used, 256), stream);
  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, max_blocks);
  if (!ref_active && settings.reuse_adaptive && eff_max > scaled_blocks(k_adaptive_step1_ratio, dims.blocks)) {
    if (!resources.adaptive_boundaries) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
    resources.adaptive_boundaries->prepare(ReuseCache::boundary_bytes(reusable, dims.hidden),
                                           std::size_t(reusable) * std::size_t(dims.hidden) * sizeof(__nv_bfloat16));
  } else if (resources.adaptive_boundaries) {
    resources.adaptive_boundaries->bytes = 0;
  }
}

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void*, __nv_bfloat16* h,
                       cudaStream_t stream) {
  const ReusePlan p = resolve_reuse(settings, at, resources.cache.get(), resources.adaptive_boundaries.get());
  const attn::Rows rows = rows_for(*at.layout, at.block, p);
  if (!resources.cache || p.eff_max <= 0) return rows;

  const auto& ab = resources.adaptive_boundaries;
  __nv_bfloat16* h_tail =
      h ? h + std::size_t(reusable_begin(*at.layout)) * std::size_t(resources.cache->hidden()) : nullptr;
  const int b_step1 = scaled_blocks(k_adaptive_step1_ratio, at.blocks);
  const int b_step2 = scaled_blocks(k_adaptive_step2_ratio, at.blocks);
  auto boundary_buf = [&](int b) -> void* {
    if (!p.have_ab || b >= p.eff_max) return nullptr;
    return b == b_step1 ? ab->h_step1->data() : (b == b_step2 ? ab->h_step2->data() : nullptr);
  };
  if (p.is_store && h_tail) {
    if (void* dst = boundary_buf(at.block))
      CUDA_CHECK(cudaMemcpyAsync(dst, h_tail, ab->bytes, cudaMemcpyDeviceToHost, stream));
    if (at.block == p.eff_max) resources.cache->store_boundary(h_tail, stream);
  } else if (p.is_load) {
    if (at.block == 0) {
      resources.cache->begin_load_step(stream);
    } else if (at.block == p.depth && h_tail) {
      if (void* src = boundary_buf(p.depth))
        CUDA_CHECK(cudaMemcpyAsync(h_tail, src, ab->bytes, cudaMemcpyHostToDevice, stream));
      else if (p.depth == p.eff_max)
        resources.cache->load_boundary(h_tail, stream);
    }
  }
  return rows;
}

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream) {
  if (rows.reuse == attn::Reuse::store) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse store without an open ReuseCache");
    __nv_bfloat16* slot = resources.cache->acquire_store(at.block, stream);
    attn::extract_reuse_kv(attn::source(args, args.rows), reusable_begin(*at.layout), args.rows, args.heads, slot, stream);
    resources.cache->commit_store(at.block, stream);
  } else if (rows.reuse == attn::Reuse::load) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse load without an open ReuseCache");
    const int depth = resolve_reuse(settings, at, resources.cache.get(), resources.adaptive_boundaries.get()).depth;
    const __nv_bfloat16* slot = resources.cache->acquire_load(at.block, stream);
    attn::fill_reuse_qkv(attn::source(args, rows.active_rows), rows.active_rows, args.rows, args.heads, slot,
                         const_cast<__nv_bfloat16*>(args.qkv), stream);
    resources.cache->release_load(at.block, stream, at.block + 1 < depth);
  }
  attn::Plan plan = is_dense_step(settings, at)
                        ? dense::make(at, args, state)
                        : spark::make(settings, at, rows, args, resources.reblock_cache.get(),
                                      static_cast<char*>(state) + dense_state_bytes(*at.layout, args.heads), scratch,
                                      stream);
  plan.rows = rows;
  return plan;
}

void finish(const Settings&, const Position&, const attn::Plan&, Resources& resources, void*, __nv_bfloat16*,
            cudaStream_t stream) {
  if (resources.reblock_cache) resources.reblock_cache->wait_d2h(stream);
}

CudaGraph parse_cuda_graph(std::string_view key, std::string_view value) {
  const std::string v = parse::ascii_lower(value);
  if (v.empty() || v == "on" || v == "1" || v == "true") return CudaGraph::on;
  if (v == "off" || v == "0" || v == "false") return CudaGraph::off;
  if (v == "auto") return CudaGraph::auto_;
  fail(key, value, "off, on, or auto");
}

bool set(Settings& settings, std::string_view key, std::string_view value, int max_blocks) {
  std::string k(key);
  std::replace(k.begin(), k.end(), '_', '-');
  const int default_reuse = max_blocks > 0 ? scaled_blocks(k_default_reuse_ratio, max_blocks) : k_reuse_auto;
  auto set_default_reuse = [&](bool enable_adaptive) {
    if (settings.reuse_explicit) return;
    settings.reuse_blocks = enable_adaptive ? default_reuse : 0;
    settings.reuse_adaptive = enable_adaptive;
  };
  if (k == "spark") {
    settings.variant = parse_on_off(key, value) ? Variant::spark : Variant::dense;
  } else if (k == "spark-warmup") {
    const float v = number<float>(key, value, value);
    if (!(v >= 0.f && v <= 1.f)) fail(key, value, "must be in [0, 1]");
    settings.warmup = v;
    settings.warmup_explicit = true;
  } else if (k == "spark-min-rows") {
    const int v = number<int>(key, value, value);
    if (v < 0) fail(key, value, "must be 0 or more");
    settings.min_rows = v;
  } else if (k == "spark-topk") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < 1.f)) fail(key, value, "must be in (0, 1)");
    settings.topk = v;
  } else if (k == "spark-tau") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < std::numeric_limits<float>::infinity())) fail(key, value, "must be positive and finite");
    settings.tau = v;
  } else if (k == "spark-reblock-reuse") {
    settings.reblock_reuse = parse_on_off(key, value);
  } else if (k == "step-cache") {
    if (value == "off") {
      settings.step_cache = StepCache::off;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = settings.reuse_explicit = false;
    } else if (value == "reuse") {
      settings.step_cache = StepCache::reuse;
      set_default_reuse(true);
    } else if (value == "tea" || value == "reuse+tea") {
      settings.step_cache = StepCache::tea;
      set_default_reuse(value == "reuse+tea");
    } else if (value == "taylor" || value == "reuse+taylor") {
      settings.step_cache = StepCache::taylor;
      set_default_reuse(value == "reuse+taylor");
    } else if (value == "liteca") {
      settings.step_cache = StepCache::liteca;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = settings.reuse_explicit = false;
    } else {
      fail(key, value, "off, reuse, tea, taylor, reuse+tea, reuse+taylor or liteca");
    }
  } else if (k == "step-cache-thresh") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && std::isfinite(v))) fail(key, value, "must be positive and finite");
    settings.tea_threshold = v;
  } else if (k == "step-cache-alpha") {
    const float v = number<float>(key, value, value);
    if (!(std::isfinite(v) && v >= -1.f && v <= 2.f)) fail(key, value, "must be finite and in [-1, 2]");
    settings.taylor_alpha = v;
  } else if (k == "qkv-chunk") {
    if (value == "auto") settings.qkv_chunk = -1;
    else if (value == "off" || value == "0" || value == "false") settings.qkv_chunk = 0;
    else {
      const int n = number<int>(key, value, value);
      if (n < 64 || (n % 64) != 0) fail(key, value, "must be auto, off, or a positive multiple of 64");
      settings.qkv_chunk = n;
    }
  } else if (k == "swiglu-quant") {
    settings.swiglu_quant = parse_on_off(key, value);
  } else if (k == "reuse-schedule") {
    if (value != "adaptive" && value != "flat") fail(key, value, "adaptive or flat");
    const bool adaptive = (value == "adaptive");
    settings.reuse_adaptive = adaptive;
    settings.reuse_explicit = !adaptive;
    settings.reuse_blocks = (!adaptive && settings.reuse_blocks != 0) ? settings.reuse_blocks : default_reuse;
    if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
  } else if (k == "reuse") {
    const bool on = parse_on_off(key, value);
    settings.reuse_explicit = on;
    settings.reuse_adaptive = false;
    settings.reuse_blocks = on ? (settings.reuse_blocks != 0 ? settings.reuse_blocks : default_reuse) : 0;
    if (on && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (!on && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-blocks") {
    const int n = number<int>(key, value, value);
    if (n < 0 || (max_blocks > 0 && n > max_blocks))
      fail(key, value, max_blocks > 0 ? ("must be in [0, " + std::to_string(max_blocks) + "]") : "must be 0 or more");
    settings.reuse_blocks = n;
    settings.reuse_adaptive = false;
    settings.reuse_explicit = n > 0;
    if (n > 0 && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (n == 0 && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-anchor") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    settings.reuse_anchor = n;
  } else if (k == "ref-cache") {
    parse_ref_cache(settings, key, value);
  } else {
    return false;
  }
  return true;
}

}
