#include "common/test_support.h"
#include "core/arena.h"
#include "core/checked.h"
#include "core/math.h"
#include "gpu/memory_plan.h"
#include "kernels/linear/linear.h"
#include "models/h3/config.h"
#include "models/h3/controlnet.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr std::size_t k_mib = std::size_t(1) << 20;
constexpr std::size_t k_gib = std::size_t(1) << 30;
constexpr std::size_t k_granule = 2 * k_mib;
constexpr int k_control_blocks = 10;

std::size_t dit_block_payload_bytes(linear::Format fmt) noexcept {
  constexpr int inner = model::heads * model::head_dim;
  std::size_t bytes =
      round_up(linear::weight_bytes(fmt, 3 * inner, model::hidden), std::size_t(256)) +
      round_up(linear::weight_bytes(fmt, model::hidden, inner), std::size_t(256)) +
      round_up(linear::weight_bytes(fmt, 2 * model::ffn, model::hidden), std::size_t(256)) +
      round_up(linear::weight_bytes(fmt, model::hidden, model::ffn), std::size_t(256));
  bytes += 2 * round_up(std::size_t(model::hidden) * 2, std::size_t(256)) +
           2 * round_up(std::size_t(model::head_dim) * 2, std::size_t(256)) +
           round_up(std::size_t(6 * model::modalities * model::hidden) * model::curve_dim * 2, std::size_t(256));
  return bytes;
}

std::size_t control_block_payload_bytes(linear::Format fmt) noexcept {
  return dit_block_payload_bytes(fmt) +
         round_up(linear::weight_bytes(linear::Format::bf16, model::hidden, model::hidden), std::size_t(256)) +
         round_up(std::size_t(model::hidden) * sizeof(float), std::size_t(256));
}

std::size_t control_non_block_bytes() noexcept {
  const std::size_t raw =
      round_up(linear::weight_bytes(linear::Format::bf16, model::hidden, model::hidden), std::size_t(256)) +
      round_up(std::size_t(model::hidden) * model::video_in * 2, std::size_t(256)) +
      2 * round_up(std::size_t(model::hidden) * sizeof(float), std::size_t(256));
  return round_up(raw, k_granule);
}

std::size_t workspace_bytes_for_frames(int frames) noexcept {
  const int latent_t = std::max(1, (frames - 1) / 8 + 1);
  const int rows = latent_t * 32 * 48 + 256;
  return round_up(std::size_t(rows) * model::hidden * 24, k_mib) + 512 * k_mib;
}

void test_matrix_vram_frames_formats() {
  constexpr std::array<int, 5> k_vram_gib{8, 12, 16, 24, 32};
  constexpr std::array<int, 3> k_frames{39, 65, 121};
  constexpr std::array<linear::Format, 2> k_formats{linear::Format::int8, linear::Format::bf16};

  const std::size_t cn_non_block = control_non_block_bytes();
  require(cn_non_block > 0 && (cn_non_block % k_granule) == 0, "non_block_bytes must be non-zero and granule-aligned");

  for (linear::Format fmt : k_formats) {
    const std::size_t dit_blk_payload = dit_block_payload_bytes(fmt);
    const std::size_t dit_blk_vmm = round_up(dit_blk_payload, k_granule);
    const std::size_t dit_non_block = 640 * k_mib;
    const std::size_t dit_blocks_total = std::size_t(model::block_count) * dit_blk_vmm;
    const std::size_t dit_total = dit_non_block + dit_blocks_total;

    const std::size_t cn_blk_payload = control_block_payload_bytes(fmt);
    const std::size_t cn_blk_vmm = round_up(cn_blk_payload, k_granule);
    const std::vector<std::size_t> cn_vmm(k_control_blocks, cn_blk_vmm);
    const std::vector<std::size_t> cn_payload(k_control_blocks, cn_blk_payload);

    for (int frames : k_frames) {
      const std::size_t ws = workspace_bytes_for_frames(frames);
      const std::size_t dit_ring = 2 * round_up(dit_blk_payload, std::size_t(256));
      const std::size_t dit_full = dit_total + ws;
      const std::size_t dit_min = dit_non_block + ws + dit_ring;

      int prev_resident = -1;
      for (int gib : k_vram_gib) {
        const std::size_t raw_vram = std::size_t(gib) * k_gib;
        const std::size_t floor = vram::steady_floor_bytes(false, raw_vram);
        const std::size_t budget = vram::sat_sub(raw_vram, floor);

        const model::JointControlPlan jp = model::controlnet::plan_joint_budget(
            budget, dit_full, dit_min, dit_blocks_total, cn_non_block, cn_vmm, cn_payload, 18.0, 2.0);
        const model::ControlRingPlan& cn = jp.control;

        require(cn.resident_blocks >= 0 && cn.resident_blocks <= k_control_blocks,
                "control_resident_blocks must lie in [0, N]");
        require(cn.resident_blocks >= prev_resident,
                "control_resident_blocks must be monotonic across 8/12/16/24/32 GiB");
        prev_resident = cn.resident_blocks;

        require(cn.keep_bytes >= cn_non_block, "keep_bytes must always include always-resident non_block_bytes");
        require(cn.keep_bytes == cn_non_block + std::size_t(cn.resident_blocks) * cn_blk_vmm,
                "keep_bytes must equal non_block_bytes + prefix VMM block spans");

        const int streamed = k_control_blocks - cn.resident_blocks;
        if (streamed == 0) {
          require(cn.ring_slots == 0 && cn.ring_bytes == 0, "fully resident ControlNet must reserve 0 ring bytes");
        } else {
          require(cn.ring_slots >= 1 && cn.ring_slots <= std::min(2, streamed),
                  "streamed ControlNet must reserve 1..2 ring slots bounded by streamed blocks");
          require(cn.slot_bytes == round_up(cn_blk_payload, std::size_t(256)),
                  "slot_bytes must match 256B-aligned max block payload");
          require(cn.ring_bytes == std::size_t(cn.ring_slots) * cn.slot_bytes,
                  "ring_bytes must equal ring_slots * slot_bytes");
        }
        require(jp.dit_budget_bytes == vram::sat_sub(budget, cn.keep_bytes),
                "dit_budget_bytes must equal total_budget - control.keep_bytes (no double-count of ring_bytes)");

        if (cn.ring_bytes > 0) {
          enum Stage { setup = 0, refiner = 1, inputs = 2, attention_in = 3, attend = 4, attention_out = 5, mlp = 6, head = 7 };
          const std::array<Slot, 4> slots{{
              {64 * k_mib, inputs, inputs},
              {cn.ring_bytes, inputs, mlp},
              {dit_ring, attention_in, mlp},
              {128 * k_mib, inputs, head},
          }};
          const Placement placed = arena::pack_slots(slots, 256);
          auto disjoint = [&](std::size_t a, std::size_t b) noexcept {
            const std::size_t a0 = placed.offsets[a], a1 = a0 + slots[a].bytes;
            const std::size_t b0 = placed.offsets[b], b1 = b0 + slots[b].bytes;
            return a1 <= b0 || b1 <= a0;
          };
          require(disjoint(1, 0), "control_stream_ring must be disjoint from video_rows");
          require(disjoint(1, 2), "control_stream_ring must be disjoint from DiT stream_ring");
          require(disjoint(1, 3), "control_stream_ring must be disjoint from h");
          require((placed.offsets[1] % 256) == 0, "control_stream_ring must be 256B aligned");
        }

        if (fmt == linear::Format::int8 && gib == 32 && frames == 39)
          require(cn.resident_blocks == k_control_blocks && cn.ring_bytes == 0,
                  "32 GiB INT8 39f must keep all ControlNet blocks resident");
        if (fmt == linear::Format::int8 && gib == 24 && frames == 39)
          require(cn.resident_blocks > 0 && cn.resident_blocks < k_control_blocks && cn.ring_bytes > 0,
                  "24 GiB INT8 39f (~25.5 GiB combined) must stream ControlNet cleanly with partial residency");
        if (fmt == linear::Format::bf16 && gib <= 24)
          require(cn.resident_blocks < k_control_blocks && cn.ring_slots >= 1 && cn.ring_bytes > 0,
                  "<=24 GiB BF16 must stream ControlNet blocks");
        if (fmt == linear::Format::int8 && gib <= 16)
          require(cn.resident_blocks < k_control_blocks && cn.ring_slots >= 1 && cn.ring_bytes > 0,
                  "<=16 GiB INT8 must stream ControlNet blocks");

        std::printf("  fmt=%-4s frames=%-3d vram=%2dGiB -> cn_res=%2d/%d slots=%d ring=%.1fMiB keep=%.1fMiB\n",
                    fmt == linear::Format::int8 ? "int8" : "bf16", frames, gib, cn.resident_blocks, k_control_blocks,
                    cn.ring_slots, double(cn.ring_bytes) / double(k_mib), double(cn.keep_bytes) / double(k_mib));
      }
    }
  }
}

void test_plan_ring_edges_and_rebase() {
  const std::vector<std::size_t> vmm{4 * k_mib, 4 * k_mib, 4 * k_mib, 4 * k_mib};
  const std::vector<std::size_t> payload{3 * k_mib + 128, 3 * k_mib + 512, 3 * k_mib, 3 * k_mib + 64};
  const std::size_t non_block = 2 * k_mib;

  const model::ControlRingPlan zero_budget = model::controlnet::plan_ring(0, non_block, vmm, payload, 18.0, 2.0);
  require(zero_budget.resident_blocks == 0 && zero_budget.ring_slots == 1 && zero_budget.keep_bytes == non_block,
          "zero budget must pick resident=0, slots=1, keep=non_block");

  const std::vector<std::size_t> single_vmm{4 * k_mib};
  const std::vector<std::size_t> single_payload{3 * k_mib + 512};
  const model::ControlRingPlan one_left =
      model::controlnet::plan_ring(non_block + 3 * k_mib + 1024, non_block, single_vmm, single_payload, 18.0, 2.0);
  require(one_left.resident_blocks == 0 && one_left.ring_slots == 1,
          "when only 1 control block streams, ring_slots must cap to 1");

  const model::ControlRingPlan full =
      model::controlnet::plan_ring(non_block + 16 * k_mib, non_block, vmm, payload, 18.0, 2.0);
  require(full.resident_blocks == 4 && full.ring_slots == 0 && full.ring_bytes == 0 &&
              full.keep_bytes == non_block + 16 * k_mib,
          "full budget must keep all 4 blocks resident with 0 ring");

  constexpr std::uintptr_t old_base = 0x10000000ull;
  constexpr std::uintptr_t new_base = 0x20004000ull;
  model::ControlBlock src{};
  src.base.qkv.codes = reinterpret_cast<void*>(old_base + 0x100);
  src.base.qkv.scale = reinterpret_cast<float*>(old_base + 0x200);
  src.base.norm1 = reinterpret_cast<const __nv_bfloat16*>(old_base + 0x300);
  src.base.adaln = reinterpret_cast<const __nv_bfloat16*>(old_base + 0x400);
  src.after_proj.codes = reinterpret_cast<void*>(old_base + 0x800);
  src.after_bias = reinterpret_cast<const float*>(old_base + 0x900);
  src.inject_layer = 15;

  const model::ControlBlock dst = model::controlnet::rebase_block(src, old_base, new_base);
  require(reinterpret_cast<std::uintptr_t>(dst.base.qkv.codes) == new_base + 0x100, "base.qkv.codes rebased");
  require(reinterpret_cast<std::uintptr_t>(dst.base.qkv.scale) == new_base + 0x200, "base.qkv.scale rebased");
  require(reinterpret_cast<std::uintptr_t>(dst.base.norm1) == new_base + 0x300, "base.norm1 rebased");
  require(reinterpret_cast<std::uintptr_t>(dst.base.adaln) == new_base + 0x400, "base.adaln rebased");
  require(reinterpret_cast<std::uintptr_t>(dst.after_proj.codes) == new_base + 0x800, "after_proj.codes rebased");
  require(reinterpret_cast<std::uintptr_t>(dst.after_bias) == new_base + 0x900, "after_bias rebased");
  require(dst.after_proj.scale == nullptr && dst.base.out.codes == nullptr && dst.inject_layer == 15,
          "null pointers and metadata preserved across rebase");
}

}  // namespace

int main() {
  test_matrix_vram_frames_formats();
  test_plan_ring_edges_and_rebase();
  std::printf("controlnet_plan: PASS\n");
  return 0;
}
