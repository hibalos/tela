#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "gpu/memory_plan.h"

#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

void test_checked_rgb_bytes_and_overflow() {
  require(os::checked_rgb_bytes(1, 16, 16) == 768u, "1x16x16 rgb bytes");
  const std::size_t four_k_long = os::checked_rgb_bytes(3898, 2160, 3840);
  require(four_k_long == std::size_t(3898) * 2160u * 3840u * 3u, "3898x3840x2160 exact 64-bit byte count");
  require(four_k_long > (std::size_t(90) << 30), "3898x3840x2160 exceeds 90 GiB");

  require(!error_of([] { (void)os::checked_rgb_bytes(0, 16, 16); }).empty(), "0 frames rejected");
  require(!error_of([] { (void)os::checked_rgb_bytes(1, -4, 16); }).empty(), "negative height rejected");
  require(!error_of([] { (void)os::checked_rgb_bytes(1, 16, 0); }).empty(), "0 width rejected");

  constexpr int k_imax = std::numeric_limits<int>::max();
  require(!error_of([] { (void)os::checked_rgb_bytes(k_imax, k_imax, k_imax); }).empty(),
          "INT_MAX^3*3 overflows cleanly without UB");
  require(!error_of([] { (void)os::checked_rgb_bytes(k_imax, k_imax, 1024); }).empty(),
          "INT_MAX*INT_MAX*1024*3 overflows cleanly without UB");
}

void test_headroom_and_synthetic_commit_cap() {
  constexpr std::size_t GiB = std::size_t(1) << 30;

  const os::HostMemInfo unknown{};
  require(os::host_alloc_headroom_bytes(unknown) == std::numeric_limits<std::size_t>::max(),
          "total_bytes==0 returns SIZE_MAX headroom");
  gpu::verify_host_fit(std::size_t(100) * GiB, "unknown_host", unknown);

  const os::HostMemInfo tight_commit{64 * GiB, 48 * GiB, 10 * GiB, 0};
  const std::size_t reserve64 = os::host_reserve_bytes(64 * GiB);
  require(os::host_alloc_headroom_bytes(tight_commit) == 10 * GiB - reserve64,
          "commit_available_bytes < available_bytes governs headroom");
  gpu::verify_host_fit(10 * GiB - reserve64, "fits_commit", tight_commit);
  const std::string err = error_of([&] { gpu::verify_host_fit(10 * GiB - reserve64 + 1, "exceeds_commit", tight_commit); });
  require(err.find("commit_available=") != std::string::npos && err.find("exceeds_commit") != std::string::npos,
          "commit-capped error names commit_available and label: " + err);

  const os::HostMemInfo host32{32 * GiB, 24 * GiB, 24 * GiB, 0};
  const std::size_t clip_4k = os::checked_rgb_bytes(3898, 2160, 3840);
  for (const char* family_label : {"relayvsr output frames", "seedvr2 materialized clip", "h3 decoded video frames"}) {
    const std::string ferr = error_of([&] { gpu::verify_host_fit(clip_4k, family_label, host32); });
    require(ferr.find(family_label) != std::string::npos && ferr.find("GiB") != std::string::npos,
            std::string("3898x3840x2160 rejected on ") + family_label + ": " + ferr);
  }

  // BUG-1 regression: budget_cap_bytes + live_snapshot with owned_bytes > 0 and process_rss_bytes >= owned_bytes
  // must use max(owned_bytes, process_rss_bytes), NEVER double-counting owned_bytes + process_rss_bytes.
  const std::size_t budget = 16 * GiB;
  const std::size_t reserve16 = os::host_reserve_bytes(budget);
  const std::size_t rss = 6 * GiB;
  const std::size_t owned = 5 * GiB;
  const std::size_t expected_headroom = budget - reserve16 - rss;
  const gpu::Snapshot live{
      .limits = {
          {{gpu::ResourceKind::ram, 0}, {.free_bytes = 24 * GiB, .floor_bytes = reserve16, .owned_bytes = owned}, true, false},
          {{gpu::ResourceKind::commit, 0}, {.free_bytes = 24 * GiB, .floor_bytes = reserve16, .owned_bytes = owned}, true, false},
      },
  };
  gpu::verify_host_fit(expected_headroom, "no_double_count_fit", host32, budget, &live, std::nullopt, rss);
  const std::string over = error_of([&] {
    gpu::verify_host_fit(expected_headroom + (std::size_t(1) << 20), "no_double_count_over", host32, budget, &live,
                         std::nullopt, rss);
  });
  require(over.find("no_double_count_over") != std::string::npos && over.find("--ram-budget") != std::string::npos,
          "exceeding max(owned, rss) cap must fail cleanly: " + over);
  const std::string over_double = std::format("{:.2f} GiB headroom", double(expected_headroom) / double(GiB));
  require(over.find(over_double) != std::string::npos,
          "formatted headroom must use max(owned, observed), expected '" + over_double + "' in: " + over);
}

void test_host_fit_credit_boundaries() {
  constexpr std::size_t GiB = std::size_t(1) << 30;
  const os::HostMemInfo host32{32 * GiB, 24 * GiB, 24 * GiB, 0};
  const std::size_t budget = 16 * GiB;
  const std::size_t reserve16 = os::host_reserve_bytes(budget);
  const std::size_t rss = 6 * GiB;
  const std::size_t owned = 5 * GiB;
  const std::size_t self_pending = 3 * GiB;
  const std::size_t sibling_pending = 1 * GiB;
  const std::size_t total_pending = self_pending + sibling_pending;

  const gpu::Snapshot live_pending{
      .limits = {
          {{gpu::ResourceKind::ram, 0},
           {.free_bytes = 24 * GiB,
            .floor_bytes = reserve16,
            .owned_bytes = owned,
            .pending_bytes = total_pending,
            .pending_owned_bytes = total_pending},
           true,
           false},
          {{gpu::ResourceKind::commit, 0},
           {.free_bytes = 24 * GiB,
            .floor_bytes = reserve16,
            .owned_bytes = owned,
            .pending_bytes = total_pending,
            .pending_owned_bytes = total_pending},
           true,
           false},
      },
  };

  const std::size_t expected_with_credit = budget - reserve16 - rss - sibling_pending;
  const gpu::HostFitCredit self_credit{.pending_bytes = self_pending, .skip_ledger_refresh = true};
  gpu::verify_host_fit(expected_with_credit, "credit_exact_fit", host32, budget, &live_pending, std::nullopt, rss,
                       self_credit);
  require(!error_of([&] {
             gpu::verify_host_fit(expected_with_credit + 1, "credit_exceeds_sibling", host32, budget, &live_pending,
                                  std::nullopt, rss, self_credit);
           }).empty(),
          "HostFitCredit must preserve sibling pending_bytes");
  require(!error_of([&] {
             gpu::verify_host_fit(expected_with_credit, "no_credit_double_counts", host32, budget, &live_pending,
                                  std::nullopt, rss);
           }).empty(),
          "without credit, self pending_bytes reduces headroom");

  const gpu::Snapshot owned_dominant{
      .limits = {
          {{gpu::ResourceKind::ram, 0},
           {.free_bytes = 24 * GiB,
            .floor_bytes = reserve16,
            .owned_bytes = 7 * GiB,
            .pending_bytes = 1 * GiB,
            .pending_owned_bytes = 1 * GiB},
           true,
           false},
          {{gpu::ResourceKind::commit, 0},
           {.free_bytes = 24 * GiB,
            .floor_bytes = reserve16,
            .owned_bytes = 7 * GiB,
            .pending_bytes = 1 * GiB,
            .pending_owned_bytes = 1 * GiB},
           true,
           false},
      },
  };
  const std::size_t owned_headroom = budget - reserve16 - 7 * GiB;
  const gpu::HostFitCredit over_credit{.pending_bytes = 10 * GiB, .skip_ledger_refresh = true};
  gpu::verify_host_fit(owned_headroom, "over_credit_clamps_pending_only", host32, budget, &owned_dominant,
                       std::nullopt, rss, over_credit);
  require(!error_of([&] {
             gpu::verify_host_fit(owned_headroom + 1, "over_credit_must_not_touch_owned", host32, budget,
                                  &owned_dominant, std::nullopt, rss, over_credit);
           }).empty(),
          "HostFitCredit must never credit owned_bytes even when credit > pending_bytes");

  const os::HostMemInfo host16{16 * GiB, 6 * GiB, 6 * GiB, 0};
  const std::size_t reserve_phys = os::host_reserve_bytes(16 * GiB);
  const gpu::Snapshot phys_live{
      .limits = {
          {{gpu::ResourceKind::ram, 0},
           {.free_bytes = 6 * GiB,
            .floor_bytes = reserve_phys,
            .owned_bytes = 1 * GiB,
            .pending_bytes = 3 * GiB,
            .pending_owned_bytes = 3 * GiB},
           true,
           false},
          {{gpu::ResourceKind::commit, 0},
           {.free_bytes = 6 * GiB,
            .floor_bytes = reserve_phys,
            .owned_bytes = 1 * GiB,
            .pending_bytes = 3 * GiB,
            .pending_owned_bytes = 3 * GiB},
           true,
           false},
      },
  };
  const std::size_t phys_headroom = 6 * GiB - reserve_phys - 1 * GiB;
  const gpu::HostFitCredit phys_credit{.pending_bytes = 2 * GiB, .skip_ledger_refresh = true};
  gpu::verify_host_fit(phys_headroom, "phys_credit_exact_fit", host16, 0, &phys_live, std::nullopt, 0, phys_credit);
  require(!error_of([&] {
             gpu::verify_host_fit(phys_headroom + 1, "phys_credit_protects_peer", host16, 0, &phys_live, std::nullopt,
                                  0, phys_credit);
           }).empty(),
          "physical-RAM HostFitCredit must protect concurrent pending_bytes when --ram-budget is unset");
}

void test_clip_read_bounds() {
  const engine::ClipProbe p12{.width = 64, .height = 48, .fps = 12.0, .fps_num = 12, .fps_den = 1, .nb_frames = 12};
  const engine::ClipReadBounds up = engine::clip_read_bounds(p12, 0, 24.0);
  require(up.source_frames == 12 && up.target_frames == 24 && !up.compacts_on_read, "12->24fps bounds");
  require(up.source_rgb_bytes == os::checked_rgb_bytes(12, 48, 64), "12fps source rgb bytes");
  require(up.target_rgb_bytes == os::checked_rgb_bytes(24, 48, 64), "24fps target rgb bytes");
  require(up.peak_rgb_bytes() == up.source_rgb_bytes + up.target_rgb_bytes,
          "upsampling peak accounts for simultaneous source + target buffers");

  const engine::ClipProbe p60{.width = 64, .height = 48, .fps = 60.0, .fps_num = 60, .fps_den = 1, .nb_frames = 120};
  const engine::ClipReadBounds dn = engine::clip_read_bounds(p60, 24, 24.0);
  require(dn.source_frames == 62 && dn.target_frames == 24 && dn.compacts_on_read, "60->24fps bounded by max_frames");
  require(dn.source_rgb_bytes > dn.target_rgb_bytes && dn.peak_rgb_bytes() == dn.target_rgb_bytes,
          "CFR downsampling peak equals compacted target_rgb_bytes");

  const engine::ClipReadBounds native = engine::clip_read_bounds(p60, 20, 0.0);
  require(native.source_frames == 20 && native.target_frames == 20 && !native.compacts_on_read,
          "native fps keeps max_frames");

  const engine::ClipProbe p4k{.width = 3840, .height = 2160, .fps = 24.0, .fps_num = 24, .fps_den = 1, .nb_frames = 243};
  const engine::ClipScale mp023{engine::ClipScaleMode::max_megapixels, 0, 0, 0.23, "area"};
  const engine::ClipReadBounds b4k_full = engine::clip_read_bounds(p4k, 0, 24.0);
  const engine::ClipReadBounds b4k_scaled = engine::clip_read_bounds(p4k, 0, 24.0, mp023);
  require(b4k_scaled.target_rgb_bytes == os::checked_rgb_bytes(243, 368, 654) &&
              b4k_full.target_rgb_bytes / b4k_scaled.target_rgb_bytes >= 30u,
          "4K 0.23MP ClipScale cuts pre-sized RGB bytes >30x");

  const engine::ClipProbe pvfr{.width = 1920,
                               .height = 1080,
                               .fps = 24.39,
                               .fps_num = 1488,
                               .fps_den = 61,
                               .r_fps_num = 48,
                               .r_fps_den = 1,
                               .r_fps = 48.0,
                               .duration_s = 3.8125,
                               .has_avg_fps = true,
                               .is_vfr = true,
                               .nb_frames = 93};
  const engine::ClipReadBounds bvfr = engine::clip_read_bounds(pvfr, 0, 24.0);
  require(bvfr.source_frames == 92 && bvfr.target_frames == 92 &&
              bvfr.peak_rgb_bytes() == os::checked_rgb_bytes(92, 1080, 1920),
          "VFR clip_read_bounds sizes via ceil(duration_s * eff_fps)");
  const engine::ClipReadBounds bvfr_cap = engine::clip_read_bounds(pvfr, 30, 24.0);
  require(bvfr_cap.source_frames == 30 && bvfr_cap.target_frames == 30, "VFR clip_read_bounds caps at max_frames");

  const engine::ClipReadBounds bad = engine::clip_read_bounds({}, 10, 24.0);
  require(bad.source_frames == 0 && bad.target_frames == 0 && bad.peak_rgb_bytes() == 0, "empty probe yields 0 bounds");
}

void test_cfr_compaction_and_scale_under_tight_ram_budget() {
  (void)engine::require_media_tool("ffmpeg", "host_ram_guard CFR compaction test");
  (void)engine::require_media_tool("ffprobe", "host_ram_guard CFR compaction test");
  check::ScratchDir scratch("host_ram_guard_compact");
  constexpr int w = 640, h = 480, frames = 120;
  const fs::path mp4 = scratch.dir / "cfr_60fps_640x480.mp4";
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 17 + 3) & 0xFF);
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = w;
  out.height = h;
  engine::write_clip(out, mp4, {28, "yuv420p", "libx264", "ultrafast"}, 60.0);
  rgb.clear();
  rgb.shrink_to_fit();

  const engine::ClipProbe probe = engine::probe_clip(mp4);
  const engine::ClipReadBounds bounds = engine::clip_read_bounds(probe, 0, 24.0);
  require(bounds.compacts_on_read && bounds.source_rgb_bytes > bounds.target_rgb_bytes,
          "60->24fps clip has source_rgb_bytes > target_rgb_bytes");

  auto make_tight_budget = [](std::size_t desired_headroom) {
    const std::size_t rss = os::process_private_rss_bytes();
    std::size_t budget = rss + desired_headroom;
    for (int iter = 0; iter < 6; ++iter) budget = rss + desired_headroom + os::host_reserve_bytes(budget);
    return budget;
  };
  const std::size_t desired_headroom = (bounds.source_rgb_bytes + bounds.target_rgb_bytes) / 2u;

  {
    const os::ScopedRamBudget ram_guard(make_tight_budget(desired_headroom));
    const std::string native_err = error_of([&] { (void)engine::read_clip(mp4, 0, 0.0); });
    require(native_err.find("--ram-budget") != std::string::npos,
            "native 60fps read exceeds tight budget (source_rgb_bytes > headroom): " + native_err);

    const engine::Clip compacted = engine::read_clip(mp4, 0, 24.0);
    require(compacted.count == 48 && compacted.width == w && compacted.height == h,
            "60->24fps incremental compaction succeeds under source_rgb_bytes > headroom > target_rgb_bytes");
  }

  {
    const engine::ClipScale down_scale{engine::ClipScaleMode::max_megapixels, 0, 0, 0.05, "area"};
    const os::ScopedRamBudget ram_guard(make_tight_budget(desired_headroom));
    const engine::Clip scaled = engine::read_clip(mp4, 0, 0.0, {}, down_scale);
    require(scaled.count == frames && scaled.width < w && scaled.height < h,
            "decode-time ClipScale lets native 60fps succeed under tight --ram-budget");
  }
}

void test_ram_budget_and_streaming_differential() {
  check::ScratchDir scratch("host_ram_guard");
  constexpr int w = 128, h = 128, frames = 20;
  const fs::path mp4 = scratch.dir / "clip.mp4";
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 37 + 5) & 0xFF);
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = w;
  out.height = h;
  engine::write_clip(out, mp4, {16, "yuv420p", "libx264", "ultrafast"}, 24.0);

  struct RamBudgetReset {
    ~RamBudgetReset() noexcept { os::clear_host_ram_budget_bytes(); }
  } reset_guard;

  os::set_host_ram_budget_bytes(std::size_t(1) << 20);
  const std::string err = error_of([&] { (void)engine::read_clip(mp4, 0, 0.0); });
  require(err.find("read_clip") != std::string::npos && err.find("--ram-budget") != std::string::npos,
          "tight --ram-budget rejects materialized read_clip with clear diagnostic: " + err);

  engine::VideoReader reader(mp4);
  const fs::path streamed_mp4 = scratch.dir / "streamed.mp4";
  engine::VideoWriter writer(streamed_mp4, {{16, "yuv420p", "libx264", "ultrafast"}});
  writer.open(w, h, frames, reader.fps(), {}, reader.fps_num(), reader.fps_den());
  std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
  int streamed_count = 0;
  while (reader.read_frame(frame.data())) {
    writer.write_frame(frame.data());
    ++streamed_count;
  }
  reader.close();
  writer.finish();
  require(streamed_count == frames && fs::exists(streamed_mp4) && fs::file_size(streamed_mp4) > 0,
          "streaming VideoReader->VideoWriter succeeds under the exact same tight --ram-budget");
}

}

int main() {
  return check::run("host_ram_guard", [] {
    test_checked_rgb_bytes_and_overflow();
    test_headroom_and_synthetic_commit_cap();
    test_host_fit_credit_boundaries();
    test_clip_read_bounds();
    test_ram_budget_and_streaming_differential();
    test_cfr_compaction_and_scale_under_tight_ram_budget();
  });
}
