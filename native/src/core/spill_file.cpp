#include "core/spill_file.h"

#include "core/capacity_host.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela {
namespace {

namespace fs = std::filesystem;

std::atomic<std::uint64_t> g_session_seq{0};

std::size_t next_shard_capacity(std::size_t shard_index, std::size_t aligned_need) {
  std::size_t cap = SpillSession::k_min_shard_bytes;
  for (std::size_t i = 0; i < shard_index && cap < SpillSession::k_max_shard_bytes; ++i) {
    cap = std::min(cap * 4, SpillSession::k_max_shard_bytes);
  }
  return std::max(cap, aligned_need);
}

}  // namespace

SpillSession::SpillSession(const fs::path& spill_root, std::size_t min_free_bytes, bool allow_sparse)
    : allow_sparse_(allow_sparse) {
  if (spill_root.empty()) throw std::invalid_argument("SpillSession: empty spill_root");
  std::error_code ec;
  fs::create_directories(spill_root, ec);
  if (ec) {
    throw std::runtime_error("SpillSession: cannot create " + parse::utf8_from_path(spill_root) + ": " + ec.message() +
                             "; pass --spill-dir <dir>");
  }
  sweep_stale(spill_root);
  if (min_free_bytes > 0) {
    const fs::space_info sp = fs::space(spill_root, ec);
    if (ec || sp.available < min_free_bytes) {
      const double req_mib = double(min_free_bytes) / double(std::size_t(1) << 20);
      const double avail_mib = ec ? 0.0 : (double(sp.available) / double(std::size_t(1) << 20));
      throw std::runtime_error("SpillSession: insufficient free space in " + parse::utf8_from_path(spill_root) +
                               " (need " + std::to_string(std::size_t(req_mib)) + " MiB, available " +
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
    throw std::runtime_error("SpillSession: cannot create unique session dir in " + parse::utf8_from_path(spill_root) +
                             "; pass --spill-dir <dir>");
  }
  const fs::path probe = dir_ / ".writable";
  std::FILE* fp = os::open_file_write(probe);
  if (!fp) {
    fs::remove_all(dir_, ec);
    throw std::runtime_error("SpillSession: directory not writable: " + parse::utf8_from_path(dir_) +
                             "; pass --spill-dir <dir>");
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
  const std::size_t aligned = checked::round_up(bytes, SpillSession::k_align_bytes);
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

SpillRange SpillSession::write_span(std::size_t bytes, WriteSpanFn fn, void* ctx) {
  if (bytes == 0) return {};
  if (!fn) throw std::invalid_argument("SpillSession::write_span: null callback");
  Reservation res = reserve_span(bytes);
  fn(ctx, res.shard->writer, res.offset);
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
    grant.teardown([&] {
      s->mapped.reset();
      s->writer.close();
      s.reset();
      fs::remove(p, ec);
    });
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

}  // namespace tela
