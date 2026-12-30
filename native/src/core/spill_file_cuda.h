#pragma once

#include "core/ring.h"
#include "core/spill_file.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace tela {

class PinnedUploader;

inline Copy spill_copy(const SpillRange& range, std::size_t dst_offset = 0) noexcept {
  return range.file ? Copy{range.file->data() + range.file_offset, dst_offset, range.bytes, range.file.get()} : Copy{};
}

SpillRange write_device(SpillSession& session, const void* dev_ptr, std::size_t bytes, cudaStream_t stream,
                        PinnedUploader& bounce);

class LayerTable {
 public:
  static constexpr std::size_t k_align_bytes = 256;

  LayerTable() = default;
  LayerTable(const LayerTable&) = delete;
  LayerTable& operator=(const LayerTable&) = delete;
  LayerTable(LayerTable&&) noexcept = default;
  LayerTable& operator=(LayerTable&&) noexcept = default;
  ~LayerTable() noexcept = default;

  static LayerTable open(std::size_t layer_bytes, int count, const std::filesystem::path& spill_dir = {},
                         std::size_t peer_host_need_bytes = 0);
  static LayerTable open(std::span<const std::size_t> layer_bytes, const std::filesystem::path& spill_dir = {},
                         std::size_t peer_host_need_bytes = 0);
  static std::size_t ram_bytes(std::size_t layer_bytes, int count) noexcept;

  std::byte* stage(int layer);
  void commit(int layer);
  void commit(int layer, const std::byte* data);

  ByteSource source(int layer) const;
  Pieces pieces(int passes = 1) const;

  bool pin(std::size_t headroom_bytes = 0, const char* perf_key = "layer_table_pin");

  explicit operator bool() const noexcept { return !sizes_.empty(); }
  bool spilled() const noexcept { return session_ != nullptr; }
  bool is_pinned() const noexcept { return ram_ && ram_->is_pinned(); }
  int count() const noexcept { return static_cast<int>(sizes_.size()); }
  std::size_t slot_bytes() const noexcept { return slot_bytes_; }
  std::size_t total_bytes() const noexcept { return total_bytes_; }
  std::size_t stage_bytes() const noexcept { return stage_ ? stage_->size() : 0; }
  Pinned* ram() const noexcept { return ram_.get(); }

 private:
  void check_layer(int layer, const char* fn) const;
  void mark_committed(int layer);

  std::shared_ptr<SpillSession> session_;
  std::vector<SpillRange> spilled_;
  std::unique_ptr<Pinned> ram_;
  std::unique_ptr<Pinned> stage_;
  std::vector<std::size_t> sizes_;
  std::vector<std::size_t> offsets_;
  std::vector<std::uint8_t> done_;
  std::size_t committed_ = 0;
  std::size_t slot_bytes_ = 0;
  std::size_t total_bytes_ = 0;
  int staged_ = -1;
};

}  // namespace tela
