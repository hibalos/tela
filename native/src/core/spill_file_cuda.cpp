#include "core/spill_file_cuda.h"

#include "core/checked.h"
#include "core/math.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela {
namespace {

namespace fs = std::filesystem;

}  // namespace

SpillRange write_device(SpillSession& session, const void* dev_ptr, std::size_t bytes, cudaStream_t stream,
                        PinnedUploader& bounce) {
  if (bytes == 0) return {};
  if (!dev_ptr) throw std::invalid_argument("SpillSession::write_device: null dev_ptr");
  struct WriteCtx {
    const void* dev_ptr;
    std::size_t bytes;
    cudaStream_t stream;
    PinnedUploader* bounce;
  } ctx{dev_ptr, bytes, stream, &bounce};
  return session.write_span(
      bytes,
      [](void* raw_ctx, os::DirectWriter& writer, std::size_t offset) {
        auto* c = static_cast<WriteCtx*>(raw_ctx);
        struct SinkCtx {
          os::DirectWriter* writer;
          std::size_t cursor;
        } sink{&writer, offset};
        c->bounce->download_chunks(
            c->dev_ptr, c->bytes, c->stream,
            [](void* raw, const std::byte* aligned_data, std::size_t chunk_bytes) {
              auto* s = static_cast<SinkCtx*>(raw);
              s->writer->write_at(s->cursor, aligned_data, chunk_bytes);
              s->cursor += round_up(chunk_bytes, SpillSession::k_align_bytes);
            },
            &sink);
      },
      &ctx);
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
    const std::size_t ram_aligned = checked::round_up(sz, k_align_bytes);
    const std::size_t spill_aligned = checked::round_up(sz, SpillSession::k_align_bytes);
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
        p.copies.push_back({spill_copy(spilled_[i])});
      } else {
        std::vector<Copy> layer_copies;
        ram_->append_copies(offsets_[i], 0, sizes_[i], layer_copies);
        p.copies.push_back(std::move(layer_copies));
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

}  // namespace tela
