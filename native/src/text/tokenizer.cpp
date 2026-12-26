#include "text/detail.h"

#include "core/os.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace tela::text {
namespace {

namespace bridge = seppia_bridge;
namespace uni = seppia_bridge::unicode;

std::atomic<std::uint64_t> g_next_tokenizer_epoch{1u};
std::atomic<int> g_force_spawn_failure{0};
std::once_flag g_serial_fallback_note_once;

thread_local detail::ThreadScratch tl_scratch;

void latch_serial_fallback_note() noexcept {
  std::call_once(g_serial_fallback_note_once, [] {
    os::emit_perf_note("tokenizer_pool_serial_fallback",
                       "std::thread spawn failed; running tokenizer encode serially");
  });
}

std::optional<int> parse_clamped_thread_env(std::string_view raw) noexcept {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n')) {
    raw.remove_prefix(1u);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n')) {
    raw.remove_suffix(1u);
  }
  if (raw.empty()) return std::nullopt;
  std::int64_t val = 0;
  const char* begin = raw.data();
  const char* end = raw.data() + raw.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec == std::errc{} && ptr == end) {
    return static_cast<int>(std::clamp<std::int64_t>(val, EncodePool::k_min_threads, EncodePool::k_max_threads));
  }
  if (ec == std::errc::result_out_of_range && ptr == end) {
    return raw.front() == '-' ? EncodePool::k_min_threads : EncodePool::k_max_threads;
  }
  return std::nullopt;
}

struct SegmentSpan {
  std::size_t ord_begin = 0;
  std::size_t ord_end = 0;
  std::int32_t added_id = -1;
  bool has_added = false;
};

struct SpWorkChunk {
  std::size_t seg_begin = 0;
  std::size_t seg_end = 0;
};

struct ChunkSpan {
  std::uint32_t worker_slot = 0;
  std::size_t offset = 0;
  std::size_t count = 0;
};

struct alignas(64) WorkerSlab {
  std::vector<std::int32_t> ids;
};

struct ParallelJob {
  const void* owner = nullptr;
  void (*run_chunk_fn)(const void* owner, const ParallelJob& job, std::size_t chunk_idx,
                       detail::ThreadScratch& scratch, std::vector<std::int32_t>& out) = nullptr;
  std::span<const SegmentSpan> segments;
  std::span<const std::string_view> seg_views;
  std::span<const bridge::WorkChunk> bpe_chunks;
  std::span<const SpWorkChunk> sp_chunks;
  std::size_t chunk_count = 0;
  std::vector<WorkerSlab> worker_bufs;
  std::vector<ChunkSpan> spans;
  alignas(64) std::atomic<std::size_t> next_chunk{0};
  alignas(64) std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::exception_ptr first_err;
  std::mutex done_mu;
  std::condition_variable done_cv;
  std::size_t active_workers = 0;

  void prepare(int max_threads, std::size_t num_chunks) {
    chunk_count = num_chunks;
    worker_bufs.resize(static_cast<std::size_t>(std::max(1, max_threads)));
    spans.resize(num_chunks);
  }
};

void execute_job_chunk(ParallelJob& job, std::size_t chunk_idx, std::uint32_t worker_slot,
                       detail::ThreadScratch& scratch) noexcept {
  try {
    auto& buf = job.worker_bufs[worker_slot].ids;
    if (buf.empty()) {
      const std::size_t est_chunks = std::max<std::size_t>(1u, job.chunk_count / job.worker_bufs.size() + 1u);
      buf.reserve(est_chunks * (bridge::k_stable_chunk_bytes / 3u) + 64u);
    }
    const std::size_t start = buf.size();
    job.run_chunk_fn(job.owner, job, chunk_idx, scratch, buf);
    job.spans[chunk_idx] = ChunkSpan{worker_slot, start, buf.size() - start};
  } catch (...) {
    {
      std::lock_guard lk(job.err_mu);
      if (!job.first_err) job.first_err = std::current_exception();
    }
    job.failed.store(true, std::memory_order_release);
  }
}

void append_job_span(const ParallelJob& job, std::size_t chunk_idx, std::vector<std::int32_t>& ids) {
  const ChunkSpan sp = job.spans[chunk_idx];
  if (sp.count == 0u) return;
  const std::int32_t* src = job.worker_bufs[sp.worker_slot].ids.data() + sp.offset;
  ids.insert(ids.end(), src, src + sp.count);
}

}  // namespace

namespace detail {

bool is_all_ascii(std::string_view text) noexcept {
  std::size_t off = 0;
  while (off + 8u <= text.size()) {
    std::uint64_t word = 0;
    std::memcpy(&word, text.data() + off, 8u);
    if ((word & 0x8080808080808080ULL) != 0ULL) return false;
    off += 8u;
  }
  for (; off < text.size(); ++off) {
    if (static_cast<unsigned char>(text[off]) >= 0x80u) return false;
  }
  return true;
}

ScopedSpawnFailure::ScopedSpawnFailure() noexcept { g_force_spawn_failure.fetch_add(1, std::memory_order_acq_rel); }
ScopedSpawnFailure::~ScopedSpawnFailure() noexcept { g_force_spawn_failure.fetch_sub(1, std::memory_order_acq_rel); }

}  // namespace detail

struct EncodePool::State {
  explicit State(int max_threads) noexcept : max_threads_(max_threads) {}

  ~State() noexcept {
    {
      std::lock_guard lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  void ensure_started() noexcept {
    if (started_.load(std::memory_order_acquire) || max_threads_ <= 1) return;
    std::lock_guard start_lk(start_mu_);
    if (started_.load(std::memory_order_relaxed)) return;

    const std::size_t bg_count = static_cast<std::size_t>(max_threads_ - 1);
    std::vector<std::thread> spawned;
    spawned.reserve(bg_count);
    bool spawn_failed = false;
    try {
      if (g_force_spawn_failure.load(std::memory_order_acquire) > 0) {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                                "injected thread spawn failure");
      }
      for (std::size_t i = 0; i < bg_count; ++i) {
        const auto slot = static_cast<std::uint32_t>(i + 1u);
        spawned.emplace_back([this, slot] { worker_loop(slot); });
      }
    } catch (const std::system_error&) {
      spawn_failed = true;
    }

    if (spawn_failed) {
      {
        std::lock_guard lk(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      for (std::thread& worker : spawned) {
        if (worker.joinable()) worker.join();
      }
      {
        std::lock_guard lk(mu_);
        stop_ = false;
      }
      fell_back_to_serial_.store(true, std::memory_order_release);
      active_threads_.store(1, std::memory_order_release);
      latch_serial_fallback_note();
    } else {
      std::lock_guard lk(mu_);
      workers_ = std::move(spawned);
      active_threads_.store(1 + static_cast<int>(workers_.size()), std::memory_order_release);
    }
    started_.store(true, std::memory_order_release);
  }

  bool dispatch(ParallelJob& job) {
    ensure_started();
    if (fell_back_to_serial_.load(std::memory_order_acquire) ||
        active_threads_.load(std::memory_order_acquire) <= 1) {
      for (std::size_t i = 0; i < job.chunk_count && !job.failed.load(std::memory_order_acquire); ++i) {
        execute_job_chunk(job, i, 0u, tl_scratch);
      }
      rethrow_if_failed(job);
      return false;
    }

    {
      std::lock_guard lk(mu_);
      queue_.push_back(&job);
    }
    cv_.notify_all();

    while (!job.failed.load(std::memory_order_acquire)) {
      const std::size_t idx = job.next_chunk.fetch_add(1u, std::memory_order_relaxed);
      if (idx >= job.chunk_count) break;
      execute_job_chunk(job, idx, 0u, tl_scratch);
    }

    {
      std::lock_guard lk(mu_);
      if (const auto it = std::find(queue_.begin(), queue_.end(), &job); it != queue_.end()) queue_.erase(it);
    }
    {
      std::unique_lock lk(job.done_mu);
      job.done_cv.wait(lk, [&] { return job.active_workers == 0u; });
    }
    rethrow_if_failed(job);
    return true;
  }

  static void rethrow_if_failed(ParallelJob& job) {
    if (!job.failed.load(std::memory_order_acquire)) return;
    std::exception_ptr err;
    {
      std::lock_guard lk(job.err_mu);
      err = job.first_err;
    }
    if (err) std::rethrow_exception(err);
  }

  void worker_loop(std::uint32_t worker_slot) noexcept {
    detail::ThreadScratch scratch;
    while (true) {
      ParallelJob* job = nullptr;
      std::size_t first_idx = 0;
      {
        std::unique_lock lk(mu_);
        while (true) {
          cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
          if (stop_ && queue_.empty()) return;
          ParallelJob* candidate = queue_.front();
          if (candidate->failed.load(std::memory_order_acquire)) {
            queue_.pop_front();
            continue;
          }
          const std::size_t idx = candidate->next_chunk.fetch_add(1u, std::memory_order_relaxed);
          if (idx >= candidate->chunk_count) {
            queue_.pop_front();
            continue;
          }
          if (idx + 1u >= candidate->chunk_count) queue_.pop_front();
          {
            std::lock_guard jlk(candidate->done_mu);
            ++candidate->active_workers;
          }
          job = candidate;
          first_idx = idx;
          break;
        }
      }

      execute_job_chunk(*job, first_idx, worker_slot, scratch);
      while (!job->failed.load(std::memory_order_acquire)) {
        const std::size_t idx = job->next_chunk.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= job->chunk_count) break;
        execute_job_chunk(*job, idx, worker_slot, scratch);
      }

      {
        std::lock_guard jlk(job->done_mu);
        if (--job->active_workers == 0u) job->done_cv.notify_one();
      }
    }
  }

  int max_threads_ = 1;
  std::atomic<bool> started_{false};
  std::atomic<bool> fell_back_to_serial_{false};
  std::atomic<int> active_threads_{1};
  std::mutex start_mu_;
  bool stop_ = false;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<ParallelJob*> queue_;
  std::vector<std::thread> workers_;
};

int EncodePool::resolve_thread_count(int requested, std::string_view env_override, int effective_cores) noexcept {
  if (requested > 0) return std::clamp(requested, k_min_threads, k_max_threads);
  if (const auto forced = parse_clamped_thread_env(env_override)) return *forced;
  return std::clamp(std::max(1, effective_cores / 2), k_min_threads, k_max_threads);
}

int EncodePool::default_thread_count() noexcept {
  const std::string env_val = os::env_var("TELA_TOKENIZER_THREADS");
  if (const auto forced = parse_clamped_thread_env(env_val)) return *forced;
  const os::CpuTopology topo = os::probe_cpu_topology();
  int effective = topo.usable_physical_cores > 0 ? topo.usable_physical_cores : topo.logical_cpus;
  if (topo.cgroup_cpu_quota > 0) effective = std::min(effective, topo.cgroup_cpu_quota);
  return resolve_thread_count(0, {}, effective);
}

EncodePool::EncodePool(int max_threads) noexcept {
  const int resolved =
      max_threads > 0 ? std::clamp(max_threads, k_min_threads, k_max_threads) : default_thread_count();
  state_ = std::make_unique<State>(resolved);
}

EncodePool::~EncodePool() noexcept = default;
int EncodePool::max_threads() const noexcept { return state_ ? state_->max_threads_ : 1; }
int EncodePool::active_threads() const noexcept {
  return state_ ? state_->active_threads_.load(std::memory_order_acquire) : 1;
}
bool EncodePool::fell_back_to_serial() const noexcept {
  return state_ ? state_->fell_back_to_serial_.load(std::memory_order_acquire) : false;
}

struct Tokenizer::Impl {
  std::uint64_t epoch = g_next_tokenizer_epoch.fetch_add(1u, std::memory_order_relaxed);
  TokenizerConfig config{};
  SplitRule split_rule = SplitRule::qwen2;
  PrependMetaspace prepend_metaspace = PrependMetaspace::never;
  bool apply_nfc = false;

  std::string vocab_arena;
  std::vector<std::uint32_t> token_offsets;
  std::size_t vocab_count = 0;
  detail::FlatByteTable vocab_table;
  detail::BpeTables bpe;
  detail::SpTables sp;
  std::vector<AddedToken> added_tokens;
  detail::AddedTokenBuckets added_buckets;
  std::shared_ptr<EncodePool> pool;

  void build_arena(const std::vector<std::string>& raw_tokens, const std::vector<bool>& in_vocab) {
    vocab_count = raw_tokens.size();
    std::size_t total_bytes = 0;
    std::size_t vocab_entries = 0;
    for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
      total_bytes += raw_tokens[i].size();
      if (in_vocab[i]) ++vocab_entries;
    }
    if (total_bytes > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("tokenizer: vocab arena exceeds 4 GiB");
    }
    vocab_arena.clear();
    vocab_arena.reserve(total_bytes + 8u);
    token_offsets.resize(raw_tokens.size() + 1u);
    for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
      token_offsets[i] = static_cast<std::uint32_t>(vocab_arena.size());
      vocab_arena.append(raw_tokens[i]);
    }
    token_offsets[raw_tokens.size()] = static_cast<std::uint32_t>(vocab_arena.size());
    vocab_arena.append(8u, '\0');

    vocab_table.reset(vocab_entries);
    for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
      if (!in_vocab[i]) continue;
      const std::uint32_t start = token_offsets[i];
      const std::uint32_t end = token_offsets[i + 1u];
      (void)vocab_table.insert(std::string_view(vocab_arena.data() + start, end - start),
                               static_cast<std::int32_t>(i), vocab_arena.data(), token_offsets.data());
    }
  }

  void encode_gpt2_chunk(std::string_view text, detail::ThreadScratch& scratch,
                         std::vector<std::int32_t>& ids) const {
    if (text.empty()) return;
    if (split_rule == SplitRule::tekken_v15 && !detail::is_all_ascii(text) && !uni::is_valid_utf8(text)) {
      std::size_t off = 0;
      while (off < text.size()) {
        std::size_t valid_end = off;
        while (valid_end < text.size()) {
          utf8proc_int32_t cp = 0;
          const utf8proc_ssize_t len = utf8proc_iterate(
              reinterpret_cast<const utf8proc_uint8_t*>(text.data() + valid_end),
              static_cast<utf8proc_ssize_t>(text.size() - valid_end), &cp);
          if (len <= 0) break;
          valid_end += static_cast<std::size_t>(len);
        }
        if (valid_end > off) {
          encode_gpt2_chunk(text.substr(off, valid_end - off), scratch, ids);
          off = valid_end;
        } else {
          const std::int32_t id = bpe.byte_ids[static_cast<unsigned char>(text[off])];
          if (id < 0) throw std::runtime_error("tokenizer: GPT-2 byte token missing from vocab");
          ids.push_back(id);
          ++off;
        }
      }
      return;
    }
    struct EmitCtx {
      const Impl* self;
      detail::ThreadScratch* scratch;
      std::vector<std::int32_t>* out;
    };
    EmitCtx ctx{this, &scratch, &ids};
    bridge::scan_pieces(
        text, split_rule,
        [](void* raw, std::span<const std::string_view> pieces) {
          auto* emit_ctx = static_cast<EmitCtx*>(raw);
          const Impl* s = emit_ctx->self;
          for (const std::string_view piece : pieces) {
            detail::encode_bpe_piece(s->bpe, s->vocab_table, s->vocab_arena.data(), s->token_offsets.data(),
                                     s->epoch, piece, *emit_ctx->scratch, *emit_ctx->out);
          }
        },
        &ctx);
  }

  static void run_bpe_job_chunk(const void* raw_owner, const ParallelJob& job, std::size_t chunk_idx,
                                detail::ThreadScratch& scratch, std::vector<std::int32_t>& out) {
    const auto* self = static_cast<const Impl*>(raw_owner);
    const bridge::WorkChunk& chunk = job.bpe_chunks[chunk_idx];
    const std::string_view seg = job.seg_views[chunk.seg_index];
    self->encode_gpt2_chunk(seg.substr(chunk.byte_begin, chunk.byte_end - chunk.byte_begin), scratch, out);
  }

  static void run_sp_job_chunk(const void* raw_owner, const ParallelJob& job, std::size_t chunk_idx,
                               detail::ThreadScratch&, std::vector<std::int32_t>& out) {
    const auto* self = static_cast<const Impl*>(raw_owner);
    const SpWorkChunk& chunk = job.sp_chunks[chunk_idx];
    for (std::size_t s = chunk.seg_begin; s < chunk.seg_end; ++s) {
      const SegmentSpan& seg = job.segments[s];
      if (!job.seg_views[s].empty()) detail::encode_sp_segment(self->sp, job.seg_views[s], seg.ord_begin == 0u, out);
      if (seg.has_added) out.push_back(seg.added_id);
    }
  }

  std::vector<SegmentSpan> split_segments(std::string_view text, bool allow_special) const {
    std::vector<SegmentSpan> segments;
    if (!allow_special || added_buckets.buckets.empty()) {
      segments.push_back(SegmentSpan{0u, text.size(), -1, false});
      return segments;
    }
    std::size_t ord_begin = 0;
    std::size_t pos = 0;
    std::size_t match_pos = 0;
    std::int32_t added_idx = -1;
    while (added_buckets.find_next(text, pos, match_pos, added_idx)) {
      const AddedToken& token = added_tokens[static_cast<std::size_t>(added_idx)];
      segments.push_back(SegmentSpan{ord_begin, match_pos, token.id, true});
      pos = match_pos + token.content.size();
      ord_begin = pos;
    }
    if (ord_begin < text.size()) segments.push_back(SegmentSpan{ord_begin, text.size(), -1, false});
    return segments;
  }

  static std::shared_ptr<const Impl> build_from_spec(detail::LoadedSpec&& spec, std::shared_ptr<EncodePool> pool) {
    auto impl = std::make_shared<Impl>();
    impl->config = spec.config;
    impl->split_rule = spec.split_rule;
    impl->prepend_metaspace = spec.prepend_metaspace;
    impl->apply_nfc = spec.apply_nfc;
    impl->added_tokens = std::move(spec.added_tokens);
    impl->pool = pool ? std::move(pool) : std::make_shared<EncodePool>(0);

    const auto size = static_cast<std::size_t>(spec.max_id + 1);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> in_vocab(size, false);
    if (spec.config.pre_tokenizer == PreTokenizer::gpt2_bpe) {
      detail::build_bpe_tables(spec, raw_tokens, in_vocab, impl->bpe);
    } else {
      impl->sp = detail::build_sp_tables(spec, raw_tokens);
    }
    for (const AddedToken& token : impl->added_tokens) {
      raw_tokens[static_cast<std::size_t>(token.id)] = token.content;
    }
    impl->build_arena(raw_tokens, in_vocab);
    impl->added_buckets.build(impl->added_tokens);
    return impl;
  }
};

Tokenizer::Tokenizer(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

Tokenizer::Tokenizer(const std::filesystem::path& path,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added,
                     std::shared_ptr<EncodePool> pool)
    : impl_(Impl::build_from_spec(detail::load_spec_from_path(path, extra_added), std::move(pool))) {}

Tokenizer Tokenizer::from_json(std::string_view tokenizer_json,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added,
                               std::shared_ptr<EncodePool> pool) {
  return Tokenizer(Impl::build_from_spec(detail::load_spec_from_json(tokenizer_json, extra_added), std::move(pool)));
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
  return encode(text, EncodeOptions{.allow_special = true, .max_tokens = max_tokens, .max_threads = 0}, nullptr);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, const EncodeOptions& opts,
                                            EncodeStats* stats) const {
  EncodeStats local_stats{};
  auto finish = [&](std::vector<std::int32_t>&& ids) {
    if (opts.max_tokens > 0u && ids.size() > opts.max_tokens) ids.resize(opts.max_tokens);
    if (stats) *stats = local_stats;
    return std::move(ids);
  };

  std::vector<std::int32_t> ids;
  if (!impl_) return finish(std::move(ids));
  if (text.size() < bridge::k_parallel_min_bytes) ids.reserve(text.size() / 3u + 2u);
  if (impl_->config.add_bos_token && impl_->config.bos_id) ids.push_back(*impl_->config.bos_id);
  if (text.empty()) return finish(std::move(ids));

  const int requested = opts.max_threads > 0
                            ? std::clamp(opts.max_threads, EncodePool::k_min_threads, EncodePool::k_max_threads)
                            : impl_->pool->max_threads();
  std::unique_ptr<EncodePool> scoped_pool;
  EncodePool* active_pool = impl_->pool.get();
  if (opts.max_threads > 0 && requested > 1 && impl_->pool->max_threads() != requested) {
    scoped_pool = std::make_unique<EncodePool>(requested);
    active_pool = scoped_pool.get();
  }

  const std::vector<SegmentSpan> segments = impl_->split_segments(text, opts.allow_special);
  std::vector<std::string> nfc_storage;
  std::vector<std::string_view> seg_views(segments.size());
  std::size_t total_ordinary_bytes = 0;
  std::size_t non_empty_segments = 0;

  const bool pre_nfc = (impl_->config.pre_tokenizer == PreTokenizer::gpt2_bpe) && impl_->apply_nfc;
  if (pre_nfc) nfc_storage.resize(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::string_view raw = text.substr(segments[s].ord_begin, segments[s].ord_end - segments[s].ord_begin);
    if (pre_nfc && !raw.empty() && !detail::is_all_ascii(raw)) {
      nfc_storage[s] = uni::normalize_nfc(raw);
      seg_views[s] = nfc_storage[s];
    } else {
      seg_views[s] = raw;
    }
    if (!seg_views[s].empty()) {
      total_ordinary_bytes += seg_views[s].size();
      ++non_empty_segments;
    }
  }

  if (impl_->config.pre_tokenizer == PreTokenizer::gpt2_bpe) {
    std::vector<bridge::WorkChunk> chunks;
    if (total_ordinary_bytes >= bridge::k_parallel_min_bytes && requested > 1) {
      chunks.reserve(total_ordinary_bytes / bridge::k_stable_chunk_bytes + segments.size() + 2u);
      for (std::size_t s = 0; s < segments.size(); ++s) {
        if (!seg_views[s].empty()) bridge::split_ordinary_chunks(seg_views[s], 0u, s, impl_->split_rule, chunks);
      }
    }
    if (chunks.size() > 1u && requested > 1) {
      ParallelJob job;
      job.owner = impl_.get();
      job.run_chunk_fn = &Impl::run_bpe_job_chunk;
      job.segments = segments;
      job.seg_views = seg_views;
      job.bpe_chunks = chunks;
      job.prepare(active_pool->max_threads(), chunks.size());
      const bool ran_parallel = active_pool->state_->dispatch(job) && !active_pool->fell_back_to_serial();
      local_stats.used_parallel = ran_parallel;
      local_stats.active_threads = ran_parallel ? active_pool->active_threads() : 1;
      local_stats.chunk_count = chunks.size();

      std::size_t total_tokens = 0;
      for (const ChunkSpan& sp : job.spans) total_tokens += sp.count;
      for (const SegmentSpan& seg : segments) total_tokens += seg.has_added ? 1u : 0u;
      ids.reserve(ids.size() + total_tokens);
      std::size_t chunk_idx = 0;
      for (std::size_t s = 0; s < segments.size(); ++s) {
        while (chunk_idx < chunks.size() && chunks[chunk_idx].seg_index == s) append_job_span(job, chunk_idx++, ids);
        if (segments[s].has_added) ids.push_back(segments[s].added_id);
      }
      return finish(std::move(ids));
    }
    for (std::size_t s = 0; s < segments.size(); ++s) {
      if (!seg_views[s].empty()) impl_->encode_gpt2_chunk(seg_views[s], tl_scratch, ids);
      if (segments[s].has_added) ids.push_back(segments[s].added_id);
    }
    return finish(std::move(ids));
  }

  if (total_ordinary_bytes >= bridge::k_parallel_min_bytes && non_empty_segments >= 2u && requested > 1) {
    const std::size_t desired_chunks = std::max<std::size_t>(4u, static_cast<std::size_t>(requested) * 2u);
    const std::size_t target_bytes =
        std::min(bridge::k_stable_chunk_bytes, std::max<std::size_t>(1u, total_ordinary_bytes / desired_chunks));
    std::vector<SpWorkChunk> chunks;
    std::size_t seg_start = 0;
    std::size_t accum_bytes = 0;
    for (std::size_t s = 0; s < segments.size(); ++s) {
      accum_bytes += seg_views[s].size();
      if (accum_bytes >= target_bytes || s + 1u == segments.size()) {
        chunks.push_back(SpWorkChunk{seg_start, s + 1u});
        seg_start = s + 1u;
        accum_bytes = 0;
      }
    }
    if (chunks.size() > 1u) {
      ParallelJob job;
      job.owner = impl_.get();
      job.run_chunk_fn = &Impl::run_sp_job_chunk;
      job.segments = segments;
      job.seg_views = seg_views;
      job.sp_chunks = chunks;
      job.prepare(active_pool->max_threads(), chunks.size());
      const bool ran_parallel = active_pool->state_->dispatch(job) && !active_pool->fell_back_to_serial();
      local_stats.used_parallel = ran_parallel;
      local_stats.active_threads = ran_parallel ? active_pool->active_threads() : 1;
      local_stats.chunk_count = chunks.size();

      std::size_t total_tokens = 0;
      for (const ChunkSpan& sp : job.spans) total_tokens += sp.count;
      ids.reserve(ids.size() + total_tokens);
      for (std::size_t i = 0; i < chunks.size(); ++i) append_job_span(job, i, ids);
      return finish(std::move(ids));
    }
  }

  for (std::size_t s = 0; s < segments.size(); ++s) {
    if (!seg_views[s].empty()) detail::encode_sp_segment(impl_->sp, seg_views[s], segments[s].ord_begin == 0u, ids);
    if (segments[s].has_added) ids.push_back(segments[s].added_id);
  }
  return finish(std::move(ids));
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
  if (!impl_ || ids.empty()) return {};
  const std::size_t vocab_count = impl_->vocab_count;
  const std::uint32_t* offsets = impl_->token_offsets.data();
  const char* arena = impl_->vocab_arena.data();
  std::size_t total_bytes = 0;
  for (const std::int32_t id : ids) {
    if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
      const auto idx = static_cast<std::size_t>(id);
      total_bytes += static_cast<std::size_t>(offsets[idx + 1u] - offsets[idx]);
    }
  }
  std::string out(total_bytes + 8u, '\0');
  char* dst = out.data();
  for (const std::int32_t id : ids) {
    if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
      const auto idx = static_cast<std::size_t>(id);
      const std::uint32_t start = offsets[idx];
      const std::size_t len = static_cast<std::size_t>(offsets[idx + 1u] - start);
      if (len <= 8u) {
        std::uint64_t word = 0;
        std::memcpy(&word, arena + start, 8u);
        std::memcpy(dst, &word, 8u);
        dst += len;
      } else {
        std::memcpy(dst, arena + start, len);
        dst += len;
      }
    }
  }
  out.resize(total_bytes);
  if (impl_->config.pre_tokenizer == PreTokenizer::sentencepiece_bpe &&
      impl_->prepend_metaspace != PrependMetaspace::never && !out.empty() && out.front() == ' ') {
    out.erase(out.begin());
  }
  return out;
}

std::string Tokenizer::decode_lossy(std::span<const std::int32_t> ids) const {
  std::string out = decode(ids);
  if (detail::is_all_ascii(out) || uni::is_valid_utf8(out)) return out;
  return uni::utf8_lossy(out);
}

std::optional<std::int32_t> Tokenizer::find_special_id(std::string_view token) const {
  if (!impl_) return std::nullopt;
  if (const std::int32_t idx = impl_->added_buckets.lookup_added_index(token); idx >= 0) {
    return impl_->added_tokens[static_cast<std::size_t>(idx)].id;
  }
  if (impl_->config.pre_tokenizer == PreTokenizer::sentencepiece_bpe) {
    if (const auto it = impl_->sp.vocab.find(token); it != impl_->sp.vocab.end()) return it->second;
    return std::nullopt;
  }
  const std::int32_t id = impl_->vocab_table.find(token, impl_->vocab_arena.data(), impl_->token_offsets.data());
  return id >= 0 ? std::optional<std::int32_t>(id) : std::nullopt;
}

std::int32_t Tokenizer::special_id(std::string_view token) const {
  const auto id = find_special_id(token);
  if (!id) throw std::runtime_error("tokenizer: missing special token " + std::string(token));
  return *id;
}

const TokenizerConfig& Tokenizer::config() const noexcept { return impl_->config; }
SplitRule Tokenizer::split_rule() const noexcept { return impl_->split_rule; }

}  // namespace tela::text
