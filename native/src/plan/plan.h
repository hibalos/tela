#pragma once

#include "kernels/attn/attn.h"
#include "plan/layout.h"
#include "plan/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tela::plan {

class ReuseCache;
class ReblockCache;
struct AdaptiveBoundary;

int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t l2_bytes);

struct ModelDims {
  int blocks = 0;
  int heads = 0;
  int head_dim = 0;
  int hidden = 0;
};

struct Position {
  int step = 0, steps = 0, block = 0, blocks = 0;
  const plan::Layout* layout = nullptr;
};

struct StepCacheState {
  float* prev_denoised = nullptr;
  float* prev2_denoised = nullptr;
  std::size_t video_floats = 0;
};

struct Resources {
  std::unique_ptr<ReuseCache> cache;
  std::unique_ptr<AdaptiveBoundary> adaptive_boundaries;
  std::unique_ptr<ReblockCache> reblock_cache;
  StepCacheState step_cache;

  Resources();
  ~Resources();
  Resources(Resources&&) noexcept;
  Resources& operator=(Resources&&) noexcept;
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;
};

Resources open(const Settings& settings);
void close(Resources& resources);
void release_caches(Resources& resources);
void sync(const Resources& resources);

int reusable_begin(const plan::Layout& layout);

bool ref_cache_active(const Settings& settings, const plan::Layout& layout);
std::string ref_cache_steps_label(const Settings& settings, int steps);
void record_ref_cache_perf(const Settings& settings, const plan::Layout& layout, int steps,
                           const Resources& resources);

int reuse_max_blocks(const Settings& settings, int blocks);
int reuse_max_blocks(const Settings& settings, const plan::Layout& layout, int blocks);

int reuse_blocks_for_step(const Settings& settings, int step, int steps, int blocks);
int reuse_blocks_for_step(const Settings& settings, const Position& at);
int effective_reuse_depth(const Settings& settings, const Position& at, int cached_blocks, bool have_ab);

attn::Rows decide_rows(const Settings& settings, const Position& at);

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1 = 0.f, bool check_audio = false);

std::size_t state_bytes(const Settings& settings, const plan::Layout& layout, const ModelDims& dims);
std::size_t scratch_bytes(const Settings& settings, const plan::Layout& layout, int heads);

void begin(const Settings& settings, const plan::Layout& layout, const ModelDims& dims, Resources& resources,
           void* state, cudaStream_t stream, bool prepare_reblock = true);

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void* state,
                       __nv_bfloat16* h, cudaStream_t stream);

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream);

void finish(const Settings& settings, const Position& at, const attn::Plan& plan, Resources& resources, void* state,
            __nv_bfloat16* out, cudaStream_t stream);

bool set(Settings& settings, std::string_view key, std::string_view value, int max_blocks);

int warmup_steps(const Settings& settings, int steps);

namespace dense {
std::vector<std::int32_t> order(const plan::Layout& layout, int heads);
attn::Plan make(const Position& at, const attn::Args& args, void* state);
}

struct SparkOrder {
  std::vector<std::int32_t> rows;
  int sparse_rows = 0;
};
struct SparkTables {
  const std::int32_t* order = nullptr;
  const std::int32_t* q_samples = nullptr;
  const std::int32_t* sample_slot = nullptr;
  int sparse_rows = 0, sample_count = 0;
};

namespace spark {
int sparse_rows(const plan::Layout& layout);
SparkOrder order(const plan::Layout& layout);
std::vector<std::int32_t> samples(const plan::Layout& layout, bool active_only);
std::size_t state_bytes(const plan::Layout& layout, int heads);
std::size_t scratch_bytes(const plan::Layout& layout, int heads);
void begin(const plan::Layout& layout, int heads, void* state, cudaStream_t stream,
           bool active_samples_only = false);
SparkTables tables(const plan::Layout& layout, int heads, const void* spark_state);
bool reuse_permutation(const Settings& settings, const Position& at, int warmup, bool cache_can_reuse);
attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                ReblockCache* reblock_cache, void* state, void* scratch, cudaStream_t stream);
}

std::vector<std::int32_t> spark_samples(const Settings& settings, const plan::Layout& layout, int blocks);
bool check_spark_eligible(const Settings& settings, const plan::Layout& layout);
bool wants_reblock_cache(const Settings& settings) noexcept;
bool is_dense_step(const Settings& settings, const Position& at);
std::size_t dense_state_bytes(const plan::Layout& layout, int heads);

}
