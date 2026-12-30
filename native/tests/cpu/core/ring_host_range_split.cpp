#include "common/test_support.h"
#include "core/ring.h"

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using Segment = std::pair<std::size_t, std::size_t>;

constexpr std::size_t KiB = std::size_t(1) << 10;
constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

std::vector<Segment> run_split(std::size_t offset_bytes, std::size_t bytes, bool is_pinned,
                               std::size_t pin_offset_bytes, std::size_t pin_bytes,
                               std::span<const cuda::PinSlice> slices) {
  std::vector<Segment> out;
  cuda::split_registered_host_range(
      offset_bytes, bytes, is_pinned, pin_offset_bytes, pin_bytes, slices,
      [&](std::size_t sub_off, std::size_t sub_bytes) { out.emplace_back(sub_off, sub_bytes); });
  return out;
}

void require_partition_and_containment(std::size_t offset_bytes, std::size_t bytes, bool is_pinned,
                                       std::size_t pin_offset_bytes, std::size_t pin_bytes,
                                       std::span<const cuda::PinSlice> slices,
                                       const std::vector<Segment>& got) {
  std::size_t cursor = offset_bytes;
  const std::size_t pin_end = pin_offset_bytes + pin_bytes;
  for (const auto& [seg_off, seg_bytes] : got) {
    require(seg_bytes > 0, "emitted segment must be nonzero");
    require(seg_off == cursor, "emitted segments must be contiguous");
    const std::size_t seg_end = seg_off + seg_bytes;
    if (is_pinned && pin_bytes > 0) {
      const bool disjoint = seg_end <= pin_offset_bytes || seg_off >= pin_end;
      const bool inside_pin = seg_off >= pin_offset_bytes && seg_end <= pin_end;
      require(disjoint || inside_pin, "segment must not straddle pin boundary");
      if (inside_pin && !slices.empty()) {
        bool contained_in_one_slice = false;
        for (const cuda::PinSlice& s : slices) {
          const std::size_t s_lo = pin_offset_bytes + s.offset_bytes;
          const std::size_t s_hi = s_lo + s.bytes;
          if (seg_off >= s_lo && seg_end <= s_hi) {
            contained_in_one_slice = true;
            break;
          }
        }
        require(contained_in_one_slice, "pinned segment must lie strictly inside one PinSlice");
      }
    }
    cursor = seg_end;
  }
  require(cursor == offset_bytes + bytes, "emitted segments must cover full requested range");
}

void test_unpinned_and_single_slice_fast_path() {
  const auto slices = cuda::plan_pin_slices(6 * GiB, 4096, 2 * GiB);
  require(slices.size() == 3, "6 GiB splits into 3x2 GiB slices");

  const auto unpinned = run_split(128, 5 * GiB, false, 0, 6 * GiB, slices);
  require(unpinned.size() == 1 && unpinned[0] == Segment{128, 5 * GiB},
          "unpinned fast path emits single segment");

  const auto zero_pin = run_split(64, 5 * GiB, true, 0, 0, slices);
  require(zero_pin.size() == 1 && zero_pin[0] == Segment{64, 5 * GiB},
          "zero pin_bytes fast path emits single segment");

  const auto single_contig = run_split(1 * MiB, 4 * MiB, true, 0, 8 * MiB, {});
  require(single_contig.size() == 1 && single_contig[0] == Segment{1 * MiB, 4 * MiB},
          "single contiguous registration emits 1 segment");
  require_partition_and_containment(1 * MiB, 4 * MiB, true, 0, 8 * MiB, {}, single_contig);

  for (std::size_t i = 0; i < slices.size(); ++i) {
    const std::size_t off = slices[i].offset_bytes + 64 * KiB;
    const std::size_t len = 512 * MiB;
    const auto got = run_split(off, len, true, 0, 6 * GiB, slices);
    require(got.size() == 1 && got[0] == Segment{off, len},
            "range strictly inside one slice emits 1 segment");
    require_partition_and_containment(off, len, true, 0, 6 * GiB, slices, got);
  }
}

void test_2gib_and_3slice_straddles() {
  const auto slices = cuda::plan_pin_slices(6 * GiB, 4096, 2 * GiB);
  require(slices.size() == 3, "expected 3x2 GiB slices");

  const std::size_t straddle_off = 2 * GiB - 64 * KiB;
  const std::size_t straddle_len = 128 * KiB;
  const auto two = run_split(straddle_off, straddle_len, true, 0, 6 * GiB, slices);
  require(two.size() == 2, "2 GiB boundary straddle splits into 2 segments");
  require(two[0] == Segment{2 * GiB - 64 * KiB, 64 * KiB}, "first straddle half");
  require(two[1] == Segment{2 * GiB, 64 * KiB}, "second straddle half");
  require_partition_and_containment(straddle_off, straddle_len, true, 0, 6 * GiB, slices, two);

  const auto three = run_split(0, 5 * GiB, true, 0, 6 * GiB, slices);
  require(three.size() == 3, "0..5 GiB straddle splits into 3 segments");
  require(three[0] == Segment{0, 2 * GiB}, "slice 0 full");
  require(three[1] == Segment{2 * GiB, 2 * GiB}, "slice 1 full");
  require(three[2] == Segment{4 * GiB, 1 * GiB}, "slice 2 tail");
  require_partition_and_containment(0, 5 * GiB, true, 0, 6 * GiB, slices, three);

  const auto mid_three = run_split(1 * GiB, 4 * GiB, true, 0, 6 * GiB, slices);
  require(mid_three.size() == 3, "1..5 GiB straddle splits into 3 segments");
  require(mid_three[0] == Segment{1 * GiB, 1 * GiB}, "mid slice 0");
  require(mid_three[1] == Segment{2 * GiB, 2 * GiB}, "mid slice 1");
  require(mid_three[2] == Segment{4 * GiB, 1 * GiB}, "mid slice 2");
  require_partition_and_containment(1 * GiB, 4 * GiB, true, 0, 6 * GiB, slices, mid_three);
}

void test_partial_pin_boundaries() {
  const auto full = run_split(0, 6 * MiB, true, 2 * MiB, 2 * MiB, {});
  require(full.size() == 3, "span across unpinned+pinned+unpinned emits 3 segments");
  require(full[0] == Segment{0, 2 * MiB}, "unpinned prefix");
  require(full[1] == Segment{2 * MiB, 2 * MiB}, "pinned middle");
  require(full[2] == Segment{4 * MiB, 2 * MiB}, "unpinned suffix");
  require_partition_and_containment(0, 6 * MiB, true, 2 * MiB, 2 * MiB, {}, full);

  const auto left = run_split(0, 3 * MiB, true, 2 * MiB, 2 * MiB, {});
  require(left.size() == 2 && left[0] == Segment{0, 2 * MiB} && left[1] == Segment{2 * MiB, 1 * MiB},
          "unpinned+pinned split at pin_offset");

  const auto right = run_split(3 * MiB, 3 * MiB, true, 2 * MiB, 2 * MiB, {});
  require(right.size() == 2 && right[0] == Segment{3 * MiB, 1 * MiB} && right[1] == Segment{4 * MiB, 2 * MiB},
          "pinned+unpinned split at pin_end");

  const auto before = run_split(0, 2 * MiB, true, 2 * MiB, 2 * MiB, {});
  require(before.size() == 1 && before[0] == Segment{0, 2 * MiB}, "disjoint before pin emits 1 segment");

  const auto after = run_split(4 * MiB, 2 * MiB, true, 2 * MiB, 2 * MiB, {});
  require(after.size() == 1 && after[0] == Segment{4 * MiB, 2 * MiB}, "disjoint after pin emits 1 segment");

  const auto slices = cuda::plan_pin_slices(6 * MiB, 4096, 2 * MiB);
  const auto mixed = run_split(1 * MiB, 8 * MiB, true, 2 * MiB, 6 * MiB, slices);
  require(mixed.size() == 5, "unpinned + 3 slices + unpinned emits 5 segments");
  require(mixed[0] == Segment{1 * MiB, 1 * MiB}, "mixed prefix");
  require(mixed[1] == Segment{2 * MiB, 2 * MiB}, "mixed slice 0");
  require(mixed[2] == Segment{4 * MiB, 2 * MiB}, "mixed slice 1");
  require(mixed[3] == Segment{6 * MiB, 2 * MiB}, "mixed slice 2");
  require(mixed[4] == Segment{8 * MiB, 1 * MiB}, "mixed suffix");
  require_partition_and_containment(1 * MiB, 8 * MiB, true, 2 * MiB, 6 * MiB, slices, mixed);
}

void test_zero_bytes_and_out_of_range() {
  const auto slices = cuda::plan_pin_slices(6 * MiB, 4096, 2 * MiB);
  require(run_split(0, 0, false, 0, 0, {}).empty(), "zero-byte unpinned emits nothing");
  require(run_split(2 * MiB, 0, true, 0, 6 * MiB, slices).empty(), "zero-byte at slice boundary emits nothing");

  bool threw_overflow = false;
  try {
    (void)run_split(std::numeric_limits<std::size_t>::max() - 10, 20, true, 0, 6 * MiB, slices);
  } catch (const std::out_of_range&) {
    threw_overflow = true;
  }
  require(threw_overflow, "split_registered_host_range rejects offset+bytes overflow");

  auto buf = Pinned::unpinned(16 * KiB);
  std::vector<Copy> copies;
  buf->append_copies(256, 128, 4 * KiB, copies);
  require(copies.size() == 1 && copies[0].host == buf->data() + 256 && copies[0].offset == 128 &&
              copies[0].bytes == 4 * KiB && copies[0].file == nullptr,
          "Pinned::append_copies emits exact single copy for unpinned buffer");

  copies.clear();
  buf->append_copies(buf->size(), 0, 0, copies);
  require(copies.empty(), "Pinned::append_copies allows zero-byte span at exact end");

  auto expect_oor = [&](std::size_t off, std::size_t len, const char* msg) {
    bool threw = false;
    try {
      buf->append_copies(off, 0, len, copies);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    require(threw, msg);
  };
  expect_oor(buf->size() + 1, 0, "offset > size throws std::out_of_range");
  expect_oor(buf->size(), 1, "offset == size with bytes == 1 throws std::out_of_range");
  expect_oor(8 * KiB, buf->size() - 8 * KiB + 1, "offset + bytes > size throws std::out_of_range");
  expect_oor(1, std::numeric_limits<std::size_t>::max(), "bytes overflow throws std::out_of_range");

  Pieces valid_pieces;
  valid_pieces.slot_bytes = 4 * KiB;
  valid_pieces.copies.push_back({Copy{buf->data(), 0, 4 * KiB, nullptr}});
  bool threw_null_dev = false;
  try {
    Ring bad_ring(valid_pieces, 1, nullptr, nullptr, nullptr);
    (void)bad_ring;
  } catch (const std::invalid_argument&) {
    threw_null_dev = true;
  }
  require(threw_null_dev, "Ring rejects null device buffer with std::invalid_argument");
}

}  // namespace

int main() {
  return check::run("ring_host_range_split", [] {
    test_unpinned_and_single_slice_fast_path();
    test_2gib_and_3slice_straddles();
    test_partial_pin_boundaries();
    test_zero_bytes_and_out_of_range();
  });
}
