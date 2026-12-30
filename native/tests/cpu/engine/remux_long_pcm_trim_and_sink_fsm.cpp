#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::TempDir;
using check::error_of;
using check::require;
using namespace tela;

void test_memory_and_spill_sink_fsm() {
  constexpr int k_w = 8;
  constexpr int k_h = 8;
  const std::vector<std::uint8_t> f0(std::size_t(k_w) * k_h * 3, 0x33u);
  const std::vector<std::uint8_t> f1(std::size_t(k_w) * k_h * 3, 0x77u);

  {
    engine::MemoryFrameSink sink;
    require(!error_of([&] { sink.write_frame(f0.data()); }).empty(),
            "MemoryFrameSink must reject write_frame before open");
    require(!error_of([&] { sink.finish(); }).empty(),
            "MemoryFrameSink must reject finish before open");

    sink.open(k_w, k_h, 2, 24.0);
    sink.write_frame(f0.data());
    sink.write_frame(f1.data());
    require(sink.frame_count() == 2, "MemoryFrameSink wrote 2 frames");

    sink.finish();
    require(sink.is_finished(), "MemoryFrameSink finished after first finish()");
    sink.finish();
    require(sink.is_finished(), "MemoryFrameSink double finish() must be idempotent");
    require(!error_of([&] { sink.write_frame(f0.data()); }).empty(),
            "MemoryFrameSink must reject write_frame after finish");
  }

  {
    TempDir tmp("tela_spill_sink_fsm");
    engine::SpillFrameSink sink(tmp.path());
    require(!error_of([&] { sink.write_frame(f0.data()); }).empty(),
            "SpillFrameSink must reject write_frame before open");
    require(!error_of([&] { sink.finish(); }).empty(),
            "SpillFrameSink must reject finish before open");

    sink.open(k_w, k_h, 2, 24.0);
    sink.write_frame(f0.data());
    sink.write_frame(f1.data());
    require(sink.frame_count() == 2, "SpillFrameSink wrote 2 frames");

    sink.finish();
    require(sink.is_finished(), "SpillFrameSink finished after first finish()");
    sink.finish();
    require(sink.is_finished(), "SpillFrameSink double finish() must be idempotent");
    require(!error_of([&] { sink.write_frame(f0.data()); }).empty(),
            "SpillFrameSink must reject write_frame after finish");

    const std::vector<SpillRange> moved_ranges = std::move(sink.ranges());
    require(sink.ranges().empty() && sink.frame_count() == 2,
            "SpillFrameSink::frame_count must remain 2 after moving ranges()");

    engine::SpillFrameSource src(moved_ranges, sink.frame_count(), k_w, k_h, sink.fps());
    std::vector<std::uint8_t> out(f0.size(), 0u);
    require(src.read_frame(out.data()) && out == f0, "SpillFrameSource frame 0 matches");
    require(src.read_frame(out.data()) && out == f1, "SpillFrameSource frame 1 matches");
    require(!src.read_frame(out.data()), "SpillFrameSource EOF after frame 1");

    sink.open(k_w, k_h, 1, 24.0);
    require(sink.frame_count() == 0, "SpillFrameSink::open must reset frame_count to 0");
    sink.write_frame(f0.data());
    sink.finish();
    require(sink.frame_count() == 1, "SpillFrameSink::frame_count after reopen");
  }
}

double probe_format_duration_s(const fs::path& file) {
  const std::string ffprobe = engine::require_media_tool("ffprobe", "probing remux duration");
  const std::string u8 = parse::utf8_from_path(file);
  os::Process proc({ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", u8}, false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  require(proc.finish() == 0, "ffprobe format=duration failed");
  double dur = 0.0;
  require(std::sscanf(std::string(raw.begin(), raw.end()).c_str(), "%lf", &dur) == 1 && std::isfinite(dur) && dur > 0.0,
          "ffprobe returned invalid duration");
  return dur;
}

void test_remux_long_pcm_trim() {
  if (!engine::find_media_tool("ffmpeg") || !engine::find_media_tool("ffprobe")) return;
  TempDir tmp("tela_remux_trim");
  const fs::path src_mp4 = tmp.path() / "src_1s.mp4";
  const fs::path out_mp4 = tmp.path() / "remuxed.mp4";

  constexpr int k_frames = 24;
  constexpr int k_w = 64;
  constexpr int k_h = 64;
  std::vector<std::uint8_t> frames(std::size_t(k_frames) * k_w * k_h * 3, 96u);
  for (int f = 0; f < k_frames; ++f) {
    frames[std::size_t(f) * k_w * k_h * 3] = static_cast<std::uint8_t>(f * 10);
  }
  tela_outputs clip_out{};
  clip_out.frames = frames.data();
  clip_out.frame_count = k_frames;
  clip_out.width = k_w;
  clip_out.height = k_h;
  engine::write_clip(clip_out, src_mp4, {}, 24.0);

  constexpr int k_rate = 48000;
  constexpr int k_samples = k_rate * 3;
  std::vector<float> pcm(std::size_t(k_samples) * 2u, 0.f);
  for (int i = 0; i < k_samples; ++i) {
    const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * float(i) / float(k_rate));
    pcm[std::size_t(i) * 2u] = v;
    pcm[std::size_t(i) * 2u + 1u] = v;
  }

  engine::remux_video_with_audio(src_mp4, pcm.data(), k_samples, k_rate, out_mp4);

  const engine::ClipProbe probe = engine::probe_clip(out_mp4);
  require(probe.has_audio, "remuxed output must contain audio stream");
  const double dur_s = probe_format_duration_s(out_mp4);
  require(dur_s >= 0.90 && dur_s <= 1.05,
          "3s PCM remuxed onto 1s video must trim to <= 1.05s, got " + std::to_string(dur_s));
}

}  // namespace

int main() {
  return check::run("remux_long_pcm_trim_and_sink_fsm", [] {
    test_memory_and_spill_sink_fsm();
    test_remux_long_pcm_trim();
  });
}
