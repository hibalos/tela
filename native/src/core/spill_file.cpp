#include "core/spill_file.h"

#include "core/capacity.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela {
namespace {

namespace fs = std::filesystem;

std::atomic<std::uint64_t> g_session_seq{0};

std::size_t checked_align_up(std::size_t bytes, std::size_t align = SpillSession::k_align_bytes) {
  const std::size_t max_bytes = std::numeric_limits<std::size_t>::max() - (align - 1);
  if (bytes > max_bytes) throw std::overflow_error("SpillSession: byte size overflow");
  return round_up(bytes, align);
}

std::size_t next_shard_capacity(std::size_t shard_index, std::size_t aligned_need) {
  std::size_t cap = SpillSession::k_min_shard_bytes;
  for (std::size_t i = 0; i < shard_index && cap < SpillSession::k_max_shard_bytes; ++i) {
    cap = std::min(cap * 4, SpillSession::k_max_shard_bytes);
  }
  return std::max(cap, aligned_need);
}

}

SpillSession::SpillSession(const fs::path& spill_root, std::size_t min_free_bytes, bool allow_sparse)
    : allow_sparse_(allow_sparse) {
  if (spill_root.empty()) throw std::invalid_argument("SpillSession: empty spill_root");
  std::error_code ec;
  fs::create_directories(spill_root, ec);
  if (ec) {
    throw std::runtime_error("SpillSession: cannot create " + spill_root.string() + ": " + ec.message() +
                             "; pass --spill-dir <dir>");
  }
  sweep_stale(spill_root);
  if (min_free_bytes > 0) {
    const fs::space_info sp = fs::space(spill_root, ec);
    if (ec || sp.available < min_free_bytes) {
      const double req_mib = double(min_free_bytes) / double(std::size_t(1) << 20);
      const double avail_mib = ec ? 0.0 : (double(sp.available) / double(std::size_t(1) << 20));
      throw std::runtime_error("SpillSession: insufficient free space in " + spill_root.string() + " (need " +
                               std::to_string(std::size_t(req_mib)) + " MiB, available " +
                               std::to_string(std::size_t(avail_mib)) + " MiB); pass --spill-dir <dir>");
    }
  }
  const std::string pid_str = std::to_string(os::process_id());
  bool created = false;
  for (int attempt = 0; attempt < 32; ++attempt) {
    const std::uint64_t seq = g_session_seq.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t ns = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path cand = spill_root / ("run_" + pid_str + "_" + std::to_string(seq) + "_" + std::to_string(ns));
    ec.clear();
    if (fs::create_directory(cand, ec) && !ec) {
      dir_ = cand;
      created = true;
      break;
    }
  }
  if (!created) {
    throw std::runtime_error("SpillSession: cannot create unique session dir in " + spill_root.string() +
                             "; pass --spill-dir <dir>");
  }
  const fs::path probe = dir_ / ".writable";
  std::FILE* fp = os::open_file_write(probe);
  if (!fp) {
    fs::remove_all(dir_, ec);
    throw std::runtime_error("SpillSession: directory not writable: " + dir_.string() + "; pass --spill-dir <dir>");
  }
  std::fclose(fp);
  fs::remove(probe, ec);
}

std::shared_ptr<SpillSession> SpillSession::open(const fs::path& spill_dir, std::size_t min_free_bytes) {
  auto session = std::make_shared<SpillSession>(spill_dir.empty() ? parse::default_spill_dir() : spill_dir,
                                                min_free_bytes);
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true, std::memory_order_acq_rel)) {
    log("[tela:perf]", "event=weight_spill reason=tight_host_ram impact=nvme_stream");
  }
  return session;
}

SpillSession::~SpillSession() noexcept {
  unlink_all();
  if (!dir_.empty()) {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }
}

SpillSession::Reservation::~Reservation() noexcept {
  if (owner) owner->finish_write();
}

void SpillSession::finish_write() noexcept {
  bool notify = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_writes_ > 0 && --active_writes_ == 0) notify = true;
  }
  if (notify) cv_.notify_all();
}

SpillSession::Reservation SpillSession::reserve_span(std::size_t bytes) {
  const std::size_t aligned = checked_align_up(bytes);
  admission::Ledger::Grant disk_grant = cuda::reserve_disk(dir_, aligned);
  std::lock_guard<std::mutex> lock(mu_);
  if (closed_) throw std::runtime_error("SpillSession: session already closed");
  if (!shards_.empty()) {
    const std::shared_ptr<Shard>& cur = shards_.back();
    if (aligned <= cur->capacity - cur->cursor) {
      disk_grant.back([] {});
      cur->disk_grant.absorb(std::move(disk_grant));
      const std::size_t off = cur->cursor;
      cur->cursor += aligned;
      ++active_writes_;
      return {this, cur, off, aligned};
    }
  }
  const std::size_t idx = shards_.size();
  std::size_t cap = sparse_supported_ ? next_shard_capacity(idx, aligned) : aligned;
  const fs::path path = dir_ / ("shard_" + std::to_string(shard_seq_++) + ".spill");
  auto shard = std::make_shared<Shard>();
  shard->path = path;
  auto reset_shard = [&]() noexcept {
    shard->mapped.reset();
    shard->writer.close();
    std::error_code ec;
    fs::remove(path, ec);
  };
  shards_.reserve(shards_.size() + 1);
  disk_grant.back(
      [&] {
        for (;;) {
          try {
            shard->writer = os::DirectWriter(path, cap, allow_sparse_);
            shard->mapped = std::make_shared<os::MappedFile>(path);
            if (shard->writer.is_sparse() || cap == aligned) {
              if (!shard->writer.is_sparse()) sparse_supported_ = false;
              break;
            }
          } catch (...) {
            reset_shard();
            if (cap == aligned) throw;
            cap = aligned;
            continue;
          }
          sparse_supported_ = false;
          reset_shard();
          cap = aligned;
        }
      },
      reset_shard);
  shard->disk_grant = std::move(disk_grant);
  shard->capacity = cap;
  shard->cursor = aligned;
  shards_.push_back(shard);
  ++active_writes_;
  return {this, std::move(shard), 0, aligned};
}

SpillRange SpillSession::finish_range(const Reservation& res, std::size_t bytes) noexcept {
  res.shard->writer.flush_range(res.offset, res.aligned_bytes);
  if (!res.shard->writer.is_direct()) res.shard->mapped->advise_dontneed(res.offset, res.aligned_bytes);
  written_bytes_.fetch_add(bytes, std::memory_order_release);
  return {res.shard->mapped, res.offset, bytes};
}

SpillRange SpillSession::write_host(const std::byte* data, std::size_t bytes) {
  if (bytes == 0) return {};
  if (!data) throw std::invalid_argument("SpillSession::write_host: null data");
  Reservation res = reserve_span(bytes);
  res.shard->writer.write_at(res.offset, data, bytes);
  return finish_range(res, bytes);
}

SpillRange SpillSession::write_device(const void* dev_ptr, std::size_t bytes,
                                      cudaStream_t stream, PinnedUploader& bounce) {
  if (bytes == 0) return {};
  if (!dev_ptr) throw std::invalid_argument("SpillSession::write_device: null dev_ptr");
  Reservation res = reserve_span(bytes);
  struct SinkCtx {
    os::DirectWriter* writer;
    std::size_t cursor;
  } sink{&res.shard->writer, res.offset};
  bounce.download_chunks(
      dev_ptr, bytes, stream,
      [](void* raw, const std::byte* aligned_data, std::size_t chunk_bytes) {
        auto* s = static_cast<SinkCtx*>(raw);
        s->writer->write_at(s->cursor, aligned_data, chunk_bytes);
        s->cursor += round_up(chunk_bytes, SpillSession::k_align_bytes);
      },
      &sink);
  return finish_range(res, bytes);
}

void SpillSession::unlink_all() noexcept {
  std::vector<std::shared_ptr<Shard>> to_remove;
  {
    std::unique_lock<std::mutex> lock(mu_);
    closed_ = true;
    cv_.wait(lock, [this] { return active_writes_ == 0; });
    to_remove.swap(shards_);
  }
  std::error_code ec;
  for (std::shared_ptr<Shard>& s : to_remove) {
    const fs::path p = s->path;
    admission::Ledger::Grant grant = std::move(s->disk_grant);
    grant.teardown([&] { s->mapped.reset(); s->writer.close(); s.reset(); fs::remove(p, ec); });
  }
}

void SpillSession::sweep_stale(const fs::path& spill_root) noexcept {
  try {
    std::error_code ec;
    if (spill_root.empty() || !fs::is_directory(spill_root, ec)) return;
    for (const fs::directory_entry& entry : fs::directory_iterator(spill_root, ec)) {
      if (ec) break;
      std::error_code item_ec;
      if (!entry.is_directory(item_ec)) continue;
      const auto u8 = entry.path().filename().u8string();
      const std::string name(reinterpret_cast<const char*>(u8.data()), u8.size());
      if (!name.starts_with("run_")) continue;
      const std::size_t sep = name.find('_', 4);
      if (sep == std::string::npos || sep == 4) continue;
      std::uint64_t pid = 0;
      const char* begin = name.data() + 4;
      const char* end = name.data() + sep;
      const auto [stop, err] = std::from_chars(begin, end, pid);
      if (err != std::errc{} || stop != end) continue;
      if (!os::is_process_alive(pid)) fs::remove_all(entry.path(), item_ec);
    }
  } catch (...) {
  }
}

LayerTable LayerTable::open(std::size_t layer_bytes, int count, const fs::path& spill_dir,
                            std::size_t peer_host_need_bytes) {
  if (count <= 0 || layer_bytes == 0)
    throw std::invalid_argument("LayerTable::open: count and layer_bytes must be positive");
  std::vector<std::size_t> sizes(static_cast<std::size_t>(count), layer_bytes);
  return open(std::span<const std::size_t>(sizes), spill_dir, peer_host_need_bytes);
}

LayerTable LayerTable::open(std::span<const std::size_t> layer_bytes, const fs::path& spill_dir,
                            std::size_t peer_host_need_bytes) {
  if (layer_bytes.empty() || layer_bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("LayerTable::open: invalid layer count");
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  LayerTable t;
  const std::size_t n = layer_bytes.size();
  t.sizes_.resize(n);
  t.offsets_.resize(n);
  t.done_.assign(n, 0);
  std::size_t spill_free_bytes = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t sz = layer_bytes[i];
    if (sz == 0) throw std::invalid_argument("LayerTable::open: zero-byte layer");
    const std::size_t ram_aligned = checked_align_up(sz, k_align_bytes);
    const std::size_t spill_aligned = checked_align_up(sz, SpillSession::k_align_bytes);
    if (t.total_bytes_ > k_max - ram_aligned || spill_free_bytes > k_max - spill_aligned)
      throw std::overflow_error("LayerTable::open: total byte size overflow");
    t.sizes_[i] = sz;
    t.offsets_[i] = t.total_bytes_;
    t.total_bytes_ += ram_aligned;
    spill_free_bytes += spill_aligned;
    t.slot_bytes_ = std::max(t.slot_bytes_, sz);
  }
  const std::size_t need =
      (t.total_bytes_ > k_max - peer_host_need_bytes) ? k_max : (t.total_bytes_ + peer_host_need_bytes);
  if (os::prefers_nvme_spill(need)) {
    t.session_ = SpillSession::open(spill_dir, spill_free_bytes);
    t.spilled_.resize(n);
    t.stage_ = Pinned::unpinned(t.slot_bytes_);
  } else {
    t.ram_ = Pinned::unpinned(t.total_bytes_);
  }
  return t;
}

std::size_t LayerTable::ram_bytes(std::size_t layer_bytes, int count) noexcept {
  if (count <= 0 || layer_bytes == 0) return 0;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  const std::size_t aligned = (layer_bytes > k_max - (k_align_bytes - 1)) ? k_max : round_up(layer_bytes, k_align_bytes);
  const std::size_t n = static_cast<std::size_t>(count);
  const std::size_t total = (aligned > k_max / n) ? k_max : (aligned * n);
  return os::prefers_nvme_spill(total) ? layer_bytes : total;
}

void LayerTable::check_layer(int layer, const char* fn) const {
  if (layer < 0 || static_cast<std::size_t>(layer) >= sizes_.size())
    throw std::out_of_range(std::string(fn) + ": layer " + std::to_string(layer) + " out of range");
}

void LayerTable::mark_committed(int layer) {
  const std::size_t idx = static_cast<std::size_t>(layer);
  if (!done_[idx]) {
    done_[idx] = 1;
    ++committed_;
  }
  if (session_ && committed_ == sizes_.size()) {
    stage_.reset();
    staged_ = -1;
  }
}

std::byte* LayerTable::stage(int layer) {
  check_layer(layer, "LayerTable::stage");
  const std::size_t idx = static_cast<std::size_t>(layer);
  if (!session_) return ram_->data() + offsets_[idx];
  if (!stage_ || stage_->size() < slot_bytes_) stage_ = Pinned::unpinned(slot_bytes_);
  std::memset(stage_->data(), 0, sizes_[idx]);
  staged_ = layer;
  return stage_->data();
}

void LayerTable::commit(int layer) {
  check_layer(layer, "LayerTable::commit");
  const std::size_t idx = static_cast<std::size_t>(layer);
  if (session_) {
    if (staged_ != layer || !stage_ || stage_->size() < sizes_[idx])
      throw std::logic_error("LayerTable::commit: layer not staged");
    spilled_[idx] = session_->write_host(stage_->data(), sizes_[idx]);
    staged_ = -1;
  }
  mark_committed(layer);
}

void LayerTable::commit(int layer, const std::byte* data) {
  check_layer(layer, "LayerTable::commit");
  if (!data) throw std::invalid_argument("LayerTable::commit: null data");
  const std::size_t idx = static_cast<std::size_t>(layer);
  if (session_) {
    spilled_[idx] = session_->write_host(data, sizes_[idx]);
    if (staged_ == layer) staged_ = -1;
  } else {
    std::byte* dst = ram_->data() + offsets_[idx];
    if (dst != data) std::memcpy(dst, data, sizes_[idx]);
  }
  mark_committed(layer);
}

ByteSource LayerTable::source(int layer) const {
  check_layer(layer, "LayerTable::source");
  const std::size_t idx = static_cast<std::size_t>(layer);
  if (session_) {
    if (!spilled_[idx].file) throw std::logic_error("LayerTable::source: layer not committed");
    return spilled_[idx].source();
  }
  return {ram_->data() + offsets_[idx], sizes_[idx], nullptr, 0};
}

Pieces LayerTable::pieces(int passes) const {
  Pieces p;
  if (sizes_.empty() || passes <= 0) return p;
  p.slot_bytes = slot_bytes_;
  p.copies.reserve(static_cast<std::size_t>(passes) * sizes_.size());
  for (int pass = 0; pass < passes; ++pass) {
    for (std::size_t i = 0; i < sizes_.size(); ++i) {
      if (session_) {
        if (!spilled_[i].file) throw std::logic_error("LayerTable::pieces: layer not committed");
        p.copies.push_back({spilled_[i].copy()});
      } else {
        p.copies.push_back({Copy{ram_->data() + offsets_[i], 0, sizes_[i], nullptr}});
      }
    }
  }
  return p;
}

bool LayerTable::pin(std::size_t headroom_bytes, const char* perf_key) {
  if (session_ || !ram_ || total_bytes_ == 0) return false;
  if (ram_->is_pinned()) return true;
  return ram_->pin(0, total_bytes_, headroom_bytes, perf_key);
}

}
