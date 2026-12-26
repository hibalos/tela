#include <algorithm>
#include <random>
#include <string>

#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/checked.h"

namespace {

using check::require;
using tela::Slot;

std::size_t most_alive(const std::vector<Slot>& slots) {
  std::size_t most = 0;
  for (int phase = 0; phase <= 20; ++phase) {
    std::size_t alive = 0;
    for (const Slot& slot : slots)
      if (slot.first <= phase && phase <= slot.last) alive += slot.bytes;
    most = std::max(most, alive);
  }
  return most;
}

void check_placement(const std::vector<Slot>& slots, const tela::Placement& placement, int set) {
  const std::string where = " in set " + std::to_string(set);
  require(placement.offsets.size() == slots.size(), "one offset per slot" + where);
  std::size_t end = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    require(placement.offsets[i] % 256 == 0, "offset not aligned" + where);
    end = std::max(end, placement.offsets[i] + slots[i].bytes);
    for (std::size_t j = i + 1; j < slots.size(); ++j) {
      const bool is_alive_together = slots[i].first <= slots[j].last && slots[j].first <= slots[i].last;
      const bool is_disjoint = placement.offsets[i] + slots[i].bytes <= placement.offsets[j] ||
                               placement.offsets[j] + slots[j].bytes <= placement.offsets[i];
      require(!is_alive_together || is_disjoint, "two live slots share a byte" + where);
    }
  }
  require(placement.peak == end, "peak is not the end of the highest slot" + where);
  require(placement.peak >= most_alive(slots), "peak below the bytes alive at one phase" + where);
}

}  // namespace

int main() {
  return check::run("core_arena", [] {
    std::mt19937 random(20261127);
    auto draw = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
    for (int set = 0; set < 1000; ++set) {
      std::vector<Slot> slots(draw(1, 60));
      for (Slot& slot : slots) {
        slot.bytes = draw(0, 100000);
        slot.first = draw(0, 20);
        slot.last = draw(slot.first, 20);
      }
      check_placement(slots, tela::arena::pack_slots(slots), set);
    }
    for (int set = 0; set < 1000; ++set) {
      const std::size_t bytes = 256 * draw(1, 40);
      std::vector<Slot> slots(draw(1, 60));
      for (Slot& slot : slots) {
        slot.bytes = bytes;
        slot.first = draw(0, 20);
        slot.last = draw(slot.first, 20);
      }
      const tela::Placement placement = tela::arena::pack_slots(slots);
      check_placement(slots, placement, set);
      require(placement.peak == most_alive(slots), "equal sizes: peak is not the most bytes alive, set " + std::to_string(set));
    }

    tela::Bump m = tela::Bump::measure();
    require(m.alloc<float>(3) == nullptr && m.offset == 12, "measure returns null and advances offset");
    tela::Bump ma = m.fork(), mb = m.fork();
    ma.alloc<double>(10);
    mb.alloc<float>(40);
    m.take_max(ma);
    m.take_max(mb);
    require(m.offset == 256 + 160, "take_max keeps larger forked branch");
    alignas(256) std::byte backing[512];
    tela::Bump b = tela::Bump::over(backing, m.offset);
    float* p0 = b.alloc<float>(3);
    tela::Bump ba = b.fork(), bb = b.fork();
    double* pa = ba.alloc<double>(10);
    float* pb = bb.alloc<float>(40);
    b.take_max(ba);
    b.take_max(bb);
    require(p0 == reinterpret_cast<float*>(backing), "first alloc at base");
    require(reinterpret_cast<std::byte*>(pa) == backing + 256 && reinterpret_cast<std::byte*>(pb) == backing + 256,
            "forked branches alias at aligned offset");
    require(b.offset == m.offset, "over matches measure size");
    require(!check::error_of([&] { tela::Bump::over(backing, m.offset - 1).alloc<std::byte>(m.offset); }).empty(),
            "overflow throws");
    require(!check::error_of([&] { (void)tela::Bump::over(nullptr, 16); }).empty(), "null base throws");

    const tela::Placement empty_p = tela::arena::pack_slots({});
    require(empty_p.offsets.empty() && empty_p.peak == 0, "empty slots pack to empty placement with peak=0");
    const std::vector<Slot> one_slot = {{64, 0, 1}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(one_slot, 0); }).empty(),
            "align_bytes=0 must throw");
    require(!check::error_of([&] { (void)tela::arena::pack_slots(one_slot, 3); }).empty(),
            "non-power-of-two align_bytes must throw");
    const std::vector<Slot> bad_range = {{64, 2, 1}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(bad_range); }).empty(),
            "inverted slot lifetime must throw");
    const std::vector<Slot> huge = {{std::numeric_limits<std::size_t>::max(), 0, 0}, {256, 0, 0}};
    require(!check::error_of([&] { (void)tela::arena::pack_slots(huge); }).empty(),
            "SIZE_MAX slot overflow must throw");

    const std::vector<Slot> per_slot_align = {
        {64, 0, 2, 0},
        {0, 0, 2, 4096},
        {128, 0, 2, 4096},
        {64, 1, 2, 512},
    };
    const tela::Placement aligned_p = tela::arena::pack_slots(per_slot_align, 256);
    require(aligned_p.offsets[1] == 0, "0-byte slot stays at offset 0 and is skipped");
    require(aligned_p.offsets[2] % 4096 == 0, "per-slot 4096B alignment honored");
    require(aligned_p.offsets[3] % 512 == 0, "per-slot 512B alignment honored");
    require(aligned_p.offsets[0] % 256 == 0, "default 256B alignment honored when align_bytes=0");
    require(!check::error_of([&] {
              const std::vector<Slot> bad_align = {{64, 0, 0, 3}};
              (void)tela::arena::pack_slots(bad_align);
            }).empty(),
            "non-power-of-two per-slot align_bytes must throw");
    const std::vector<Slot> only_zero = {{0, 0, 5, 0}, {0, 0, 5, 4096}};
    const tela::Placement zero_p = tela::arena::pack_slots(only_zero);
    require(zero_p.peak == 0 && zero_p.offsets[0] == 0 && zero_p.offsets[1] == 0,
            "all-zero slots pack with peak=0");

    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    require(tela::checked::narrow<std::size_t>(42) == 42u, "checked::narrow positive");
    require(!check::error_of([] { (void)tela::checked::narrow<std::size_t>(-1); }).empty(),
            "checked::narrow rejects negative");
    require(!check::error_of([] { (void)tela::checked::narrow<int>(k_max); }).empty(),
            "checked::narrow rejects out-of-range");
    require(tela::checked::add(10u, 20u) == 30u, "checked::add normal");
    require(!check::error_of([] { (void)tela::checked::add(k_max, 1u); }).empty(),
            "checked::add throws on overflow");
    require(tela::checked::mul(12u, 34u) == 408u, "checked::mul normal");
    require(tela::checked::mul(k_max, 0u) == 0u, "checked::mul by zero");
    require(!check::error_of([] { (void)tela::checked::mul(k_max, 2u); }).empty(),
            "checked::mul throws on overflow");
    require(tela::checked::ceil_div(0u, 8u) == 0u && tela::checked::ceil_div(9u, 8u) == 2u,
            "checked::ceil_div normal");
    require(!check::error_of([] { (void)tela::checked::ceil_div(8u, 0u); }).empty(),
            "checked::ceil_div throws on zero divisor");
    require(tela::checked::round_up(17u, 16u) == 32u && tela::checked::align_up(17u, 16u) == 32u,
            "checked::round_up and align_up");
    require(!check::error_of([] { (void)tela::checked::align_up(17u, 12u); }).empty(),
            "checked::align_up rejects non-pow2");
    require(!check::error_of([] { (void)tela::checked::align_up(k_max, 16u); }).empty(),
            "checked::align_up throws on overflow");

    require(tela::vram::sat_add(k_max - 5, 10) == k_max, "vram::sat_add saturates");
    require(tela::vram::sat_sub(5, 10) == 0u, "vram::sat_sub saturates");
    require(tela::vram::usable_with_floor(1000, 200, 0, 100, 0) == 700u,
            "vram::usable_with_floor uncapped");
    require(tela::vram::usable_with_floor(1000, 200, 600, 100, 150) == 350u,
            "vram::usable_with_floor capped by cap - owned");
    require(tela::vram::fits(100, 40, 30, 20, 10) && !tela::vram::fits(99, 40, 30, 20, 10),
            "vram::fits exact boundary");
    require(!tela::vram::fits(k_max, k_max, 1, 0, 0), "vram::fits overflow-safe");
  });
}
