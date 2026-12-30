#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/h3/pipeline.h"
#include "output_name.h"
#include "spec/render_spec.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

int count_open_fds() {
#if defined(__linux__)
  int n = 0;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd", ec)) {
    (void)entry;
    ++n;
  }
  return ec ? -1 : n;
#else
  return -1;
#endif
}

std::vector<std::uint8_t> make_pattern_frames(int frames, int w, int h) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t off = ((std::size_t(f) * h + y) * w + x) * 3;
        rgb[off + 0] = static_cast<std::uint8_t>((x * 5 + f * 17 + 11) & 0xFF);
        rgb[off + 1] = static_cast<std::uint8_t>((y * 7 + f * 9 + 23) & 0xFF);
        rgb[off + 2] = static_cast<std::uint8_t>(((x + y) * 3 + f * 13 + 37) & 0xFF);
      }
    }
  }
  return rgb;
}

std::vector<float> make_stereo_sine(int samples, int rate) {
  std::vector<float> pcm(std::size_t(samples) * 2);
  for (int i = 0; i < samples; ++i) {
    const float v = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(rate));
    pcm[2 * std::size_t(i)] = v;
    pcm[2 * std::size_t(i) + 1] = -v;
  }
  return pcm;
}

double rms_audio(const std::vector<float>& pcm) {
  if (pcm.empty()) return 0.0;
  double sum = 0.0;
  for (float v : pcm) sum += double(v) * double(v);
  return std::sqrt(sum / double(pcm.size()));
}

void run_ffmpeg_ok(const std::vector<std::string>& args) {
  os::Process proc(args, false, true, false, true);
  (void)proc.read_all();
  const int rc = proc.finish();
  require(rc == 0, "ffmpeg fixture command failed (rc=" + std::to_string(rc) + "): " + proc.stderr_tail());
}

void check_no_leftover_temps(const fs::path& dir, const char* label) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    const std::string name = parse::utf8_from_path(entry.path().filename());
    require(name.find(".tela.tmp.") == std::string::npos && name.find(".f32") == std::string::npos,
            std::string(label) + ": leftover temp file " + name);
  }
}

void test_reader_writer_parity_and_audio(const fs::path& dir) {
  constexpr int w = 64, h = 48;
  const engine::VideoEncodeOptions lossless{0, "yuv444p", "libx264", "ultrafast"};

  for (int t : {1, 15, 16, 17, 33}) {
    const std::vector<std::uint8_t> src_rgb = make_pattern_frames(t, w, h);
    const fs::path src_mp4 = dir / ("src_t" + std::to_string(t) + ".mp4");
    tela_outputs src_out{};
    src_out.frames = src_rgb.data();
    src_out.frame_count = t;
    src_out.width = w;
    src_out.height = h;
    engine::write_clip(src_out, src_mp4, lossless, 24.0);

    const engine::Clip mat_clip = engine::read_clip(src_mp4, 0, 0.0);
    require(mat_clip.count == t && mat_clip.width == w && mat_clip.height == h,
            "materialized read_clip shape for t=" + std::to_string(t));

    const fs::path mat_mp4 = dir / ("mat_t" + std::to_string(t) + ".mp4");
    tela_outputs mat_out{};
    mat_out.frames = mat_clip.frames.data();
    mat_out.frame_count = mat_clip.count;
    mat_out.width = mat_clip.width;
    mat_out.height = mat_clip.height;
    engine::write_clip(mat_out, mat_mp4, lossless, 24.0);

    const fs::path stream_mp4 = dir / ("stream_t" + std::to_string(t) + ".mp4");
    const fs::path last_png = dir / ("last_t" + std::to_string(t) + ".png");
    engine::VideoReader reader(src_mp4);
    require(reader.width() == w && reader.height() == h, "VideoReader dims");

    const std::size_t fbytes = os::checked_rgb_bytes(1, h, w);
    std::vector<std::uint8_t> pass1_rgb;
    std::vector<std::uint8_t> frame(fbytes);
    int p1_count = 0;
    while (reader.read_frame(frame.data())) {
      pass1_rgb.insert(pass1_rgb.end(), frame.begin(), frame.end());
      ++p1_count;
    }
    require(p1_count == t && pass1_rgb == mat_clip.frames,
            "Pass-1 VideoReader bit-exact RGB parity for t=" + std::to_string(t));

    reader.reset();
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.save_last_frame_png = last_png;
    engine::VideoWriter writer(stream_mp4, std::move(wopts));
    writer.open(w, h, t, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    int p2_count = 0;
    std::vector<std::uint8_t> pass2_rgb;
    while (reader.read_frame(frame.data())) {
      pass2_rgb.insert(pass2_rgb.end(), frame.begin(), frame.end());
      writer.write_frame(frame.data());
      ++p2_count;
    }
    reader.close();
    writer.finish();
    require(p2_count == t && pass2_rgb == pass1_rgb,
            "Pass-2 reset() VideoReader bit-exact RGB parity for t=" + std::to_string(t));

    const engine::Clip mat_back = engine::read_clip(mat_mp4, 0, 0.0);
    const engine::Clip stream_back = engine::read_clip(stream_mp4, 0, 0.0);
    require(stream_back.count == t && stream_back.frames == mat_back.frames,
            "VideoReader->VideoWriter bit-exact RGB parity vs read_clip->write_clip for t=" + std::to_string(t));

    const engine::Picture last_pic = engine::read_picture(last_png);
    require(last_pic.width == w && last_pic.height == h &&
                std::memcmp(last_pic.rgb.data(), pass2_rgb.data() + std::size_t(t - 1) * fbytes, fbytes) == 0,
            "save_last_frame_png bit-exact parity for t=" + std::to_string(t));
  }

  const fs::path ntsc_mp4 = dir / "ntsc_30000_1001.mp4";
  const std::vector<std::uint8_t> ntsc_rgb = make_pattern_frames(12, w, h);
  const std::vector<float> pcm = make_stereo_sine(24000, 48000);
  {
    engine::VideoWriter writer(ntsc_mp4, {lossless});
    engine::VideoAudioSource aud{engine::AudioSourceKind::pcm_f32, {}, {}, {pcm.data(), 24000, 48000}};
    writer.open(w, h, 12, 30000.0 / 1001.0, aud, 30000, 1001);
    const std::size_t fbytes = os::checked_rgb_bytes(1, h, w);
    for (int f = 0; f < 12; ++f) writer.write_frame(ntsc_rgb.data() + std::size_t(f) * fbytes);
    writer.finish();
  }
  const engine::ClipProbe ntsc_probe = engine::probe_clip(ntsc_mp4);
  require(ntsc_probe.has_audio && ntsc_probe.audio_codec == "aac", "NTSC fixture probed with AAC audio");
  require(ntsc_probe.fps_num > 0 && ntsc_probe.fps_den > 0 &&
              std::abs(double(ntsc_probe.fps_num) / double(ntsc_probe.fps_den) - 30000.0 / 1001.0) < 0.05,
          "NTSC rational fps preserved");

  const fs::path copied_mp4 = dir / "ntsc_audio_copy.mp4";
  {
    engine::VideoReader reader(ntsc_mp4);
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, ntsc_mp4, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(copied_mp4, std::move(wopts));
    writer.open(w, h, 12, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
    while (reader.read_frame(frame.data())) writer.write_frame(frame.data());
    reader.close();
    writer.finish();
  }
  const engine::Clip copied_back = engine::read_clip(copied_mp4, 0, 0.0);
  require(copied_back.count == 12 && copied_back.audio_samples > 0 && rms_audio(copied_back.audio) > 0.05,
          "audio copy_from_file preserved AAC audio in MP4");
  const engine::ClipProbe copied_probe = engine::probe_clip(copied_mp4);
  require(std::abs(copied_probe.fps - 30000.0 / 1001.0) < 0.05, "copied NTSC clip preserved 30000/1001 fps");

  const fs::path pcm_mkv = dir / "pcm_audio.mkv";
  const std::string ffmpeg_bin = engine::require_media_tool("ffmpeg", "streaming_video_io");
  run_ffmpeg_ok({ffmpeg_bin, "-v", "error", "-y", "-i", parse::utf8_from_path(ntsc_mp4), "-c:v", "copy", "-c:a",
                 "pcm_s16le", parse::utf8_from_path(pcm_mkv)});
  const engine::ClipProbe mkv_probe = engine::probe_clip(pcm_mkv);
  require(mkv_probe.has_audio && mkv_probe.audio_codec == "pcm_s16le", "MKV fixture has pcm_s16le audio");

  const fs::path transcoded_mp4 = dir / "pcm_transcoded.mp4";
  {
    engine::VideoReader reader(pcm_mkv);
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, pcm_mkv, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(transcoded_mp4, std::move(wopts));
    writer.open(w, h, 12, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
    while (reader.read_frame(frame.data())) writer.write_frame(frame.data());
    reader.close();
    writer.finish();
  }
  const engine::ClipProbe tr_probe = engine::probe_clip(transcoded_mp4);
  const engine::Clip tr_back = engine::read_clip(transcoded_mp4, 0, 0.0);
  require(tr_probe.has_audio && tr_probe.audio_codec == "aac" && tr_back.count == 12 &&
              rms_audio(tr_back.audio) > 0.05,
          "incompatible pcm_s16le audio transcoded cleanly to AAC in MP4");

  check_no_leftover_temps(dir, "parity_and_audio");
}

void set_binary_stdio() {
#ifdef _WIN32
  (void)_setmode(_fileno(stdin), _O_BINARY);
  (void)_setmode(_fileno(stdout), _O_BINARY);
#else
  std::signal(SIGPIPE, SIG_IGN);
#endif
}

int run_mock_ffmpeg(const fs::path& dir, int argc, char** argv) {
  set_binary_stdio();
  bool is_nvenc = false;
  bool is_lossless = false;
  bool is_slow = false;
  std::string last;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-encoders") {
      std::fputs(" V....D libx264\n V....D h264_nvenc\n", stdout);
      std::fflush(stdout);
      return 0;
    }
    if (arg == "h264_nvenc") is_nvenc = true;
    if (arg == "lossless") is_lossless = true;
    if (arg == "112x64") is_slow = true;
    last = std::string(arg);
  }
  std::vector<char> sink(65536);
  while (std::fread(sink.data(), 1, sink.size(), stdin) > 0) {}

  std::error_code ec;
  const fs::path done_flag = dir / "slow_done.flag";
  if (is_slow && !fs::exists(done_flag, ec)) {
    check::write_text(done_flag, "1");
    const fs::path ready_tmp = dir / "slow_ready.tmp";
    check::write_text(ready_tmp, "1");
    os::atomic_replace(ready_tmp, dir / "slow_ready.flag");
    for (int i = 0; i < 2000; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if (is_nvenc && is_lossless) {
    std::fputs("nvenc lossless unsupported\n", stderr);
    std::fflush(stderr);
    return 1;
  }
  if (!last.empty() && last != "-") {
    check::write_text(parse::path_from_utf8(last), "");
  }
  return 0;
}

int maybe_run_child_helper(int argc, char** argv) {
  if (argc >= 2 && std::string_view(argv[1]).starts_with("--helper=")) {
    set_binary_stdio();
    const std::string_view mode = std::string_view(argv[1]).substr(9);
    if (mode == "cat-file" && argc >= 3) {
      std::ifstream in(parse::path_from_utf8(argv[2]), std::ios::binary);
      if (!in) return 2;
      std::vector<char> buf(65536);
      while (in.read(buf.data(), static_cast<std::streamsize>(buf.size())) || in.gcount() > 0) {
        const auto got = static_cast<std::size_t>(in.gcount());
        if (std::fwrite(buf.data(), 1, got, stdout) != got) return 3;
      }
      std::fflush(stdout);
      return 0;
    }
    if (mode == "sink-file" && argc >= 3) {
      std::FILE* fp = os::open_file_write(parse::path_from_utf8(argv[2]));
      if (!fp) return 2;
      std::vector<char> buf(65536);
      for (;;) {
        const std::size_t got = std::fread(buf.data(), 1, buf.size(), stdin);
        if (got > 0 && std::fwrite(buf.data(), 1, got, fp) != got) {
          std::fclose(fp);
          return 3;
        }
        if (got < buf.size()) break;
      }
      return std::fclose(fp) == 0 ? 0 : 4;
    }
    if (mode == "head100" && argc >= 3) {
      std::ifstream in(parse::path_from_utf8(argv[2]), std::ios::binary);
      if (!in) return 2;
      char buf[100]{};
      in.read(buf, sizeof(buf));
      const auto got = static_cast<std::size_t>(in.gcount());
      if (got > 0 && std::fwrite(buf, 1, got, stdout) != got) return 3;
      std::fflush(stdout);
      return 0;
    }
    if (mode == "infinite-zeros") {
      std::vector<char> zeros(65536, 0);
      while (std::fwrite(zeros.data(), 1, zeros.size(), stdout) == zeros.size()) {
        if (std::fflush(stdout) != 0) break;
      }
      return 0;
    }
    if (mode == "stderr-flood-read") {
      std::vector<char> chunk(4096, 'E');
      for (int i = 0; i < 72; ++i) std::fwrite(chunk.data(), 1, chunk.size(), stderr);
      std::fflush(stderr);
      std::fwrite("OK", 1, 2, stdout);
      std::fflush(stdout);
      return 0;
    }
    if (mode == "stderr-flood-write") {
      std::vector<char> chunk(4096, 'W');
      for (int i = 0; i < 72; ++i) std::fwrite(chunk.data(), 1, chunk.size(), stderr);
      std::fflush(stderr);
      std::vector<char> sink(65536);
      while (std::fread(sink.data(), 1, sink.size(), stdin) > 0) {}
      return 0;
    }
    return 2;
  }
  if (const std::string mock_dir = os::env_var("TELA_MOCK_FFMPEG_DIR"); !mock_dir.empty()) {
    return run_mock_ffmpeg(parse::path_from_utf8(mock_dir), argc, argv);
  }
  return -1;
}

std::string resolve_self_exe(int argc, char** argv) {
  const std::vector<std::string> args = os::command_line_args(argc, argv);
  if (!args.empty() && !args[0].empty()) {
    const fs::path p = parse::path_from_utf8(args[0]);
    std::error_code ec;
    if (fs::exists(p, ec)) {
      const fs::path canon = fs::weakly_canonical(p, ec);
      return parse::utf8_from_path(ec ? p : canon);
    }
  }
  const fs::path fallback =
      os::executable_dir() / (os::k_is_windows ? "test_streaming_video_io.exe" : "test_streaming_video_io");
  return parse::utf8_from_path(fallback);
}

void test_binary_pipe_control_bytes_and_truncation(const fs::path& dir, const std::string& self_exe) {
  constexpr std::size_t k_total = (std::size_t(192) << 10) + 137;
  std::vector<std::uint8_t> payload(k_total);
  static constexpr std::uint8_t k_ctrl[5] = {0x0A, 0x0D, 0x1A, 0x00, 0xFF};
  for (std::size_t i = 0; i < k_total; ++i) {
    payload[i] = (i % 7 == 0) ? k_ctrl[i % 5] : static_cast<std::uint8_t>((i * 131 + 19) & 0xFF);
  }

  const fs::path bin_file = dir / "binary_pipe_payload.bin";
  {
    std::FILE* fp = os::open_file_write(bin_file);
    require(fp != nullptr && std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size() &&
                std::fclose(fp) == 0,
            "write binary fixture");
  }

  {
    os::Process proc({self_exe, "--helper=cat-file", parse::utf8_from_path(bin_file)}, false, true, false, true);
    std::vector<std::uint8_t> got(k_total);
    require(proc.read_exact(got.data(), k_total), "read_exact read full >128 KiB control-byte payload");
    require(got == payload, "binary pipe preserved {0x0A,0x0D,0x1A,0x00,0xFF} bit-exact");
    std::uint8_t extra = 0;
    require(!proc.read_exact(&extra, 1), "read_exact returns false on clean EOF at byte 0");
    require(proc.finish() == 0, "cat-file helper exited 0");
  }

  {
    const fs::path echo_out = dir / "binary_pipe_echo.bin";
    os::Process proc({self_exe, "--helper=sink-file", parse::utf8_from_path(echo_out)}, true, false, false, true);
    proc.write_all(payload.data(), payload.size());
    require(proc.finish() == 0, "write_all sink-file exited 0");
    std::ifstream in(echo_out, std::ios::binary);
    std::vector<std::uint8_t> got((std::istreambuf_iterator<char>(in)), {});
    require(got == payload, "write_all preserved binary control bytes bit-exact");
  }

  {
    os::Process proc({self_exe, "--helper=head100", parse::utf8_from_path(bin_file)}, false, true, false, true);
    std::vector<std::uint8_t> buf(256);
    const std::string err = error_of([&] { (void)proc.read_exact(buf.data(), buf.size()); });
    require(err.find("truncated") != std::string::npos, "partial EOF throws truncated error: " + err);
    proc.terminate();
  }
}

void test_abort_fd_leaks_and_stderr_deadlock_stress(const fs::path& dir, const std::string& self_exe) {
  const int fd_before = count_open_fds();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 8; ++i) {
    os::Process proc({self_exe, "--helper=infinite-zeros"}, false, true, false, true);
    std::vector<std::uint8_t> blk(4096);
    require(proc.read_exact(blk.data(), blk.size()), "streaming producer emitted first block");
    proc.terminate();
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  require(elapsed_ms < 10000, "mid-stream abort completed in <10s (got " + std::to_string(elapsed_ms) + " ms)");
  const int fd_after = count_open_fds();
  if (fd_before >= 0 && fd_after >= 0) {
    require(fd_after == fd_before,
            "0 FD leaks across 8 aborted processes (before=" + std::to_string(fd_before) +
                ", after=" + std::to_string(fd_after) + ")");
  }

  {
    os::Process proc({self_exe, "--helper=stderr-flood-read"}, false, true, false, true);
    char ok[2]{};
    require(proc.read_exact(ok, 2) && ok[0] == 'O' && ok[1] == 'K', "reader completed despite >256 KiB stderr");
    require(proc.finish() == 0, "stderr stress reader exited 0");
    const std::string tail = proc.stderr_tail();
    require(tail.size() == os::Process::k_max_stderr_bytes && tail.find_first_not_of('E') == std::string::npos,
            "stderr tail bounded at 64 KiB");
  }

  {
    os::Process proc({self_exe, "--helper=stderr-flood-write"}, true, false, false, true);
    std::vector<std::uint8_t> data(std::size_t(128) << 10, 0x42);
    proc.write_all(data.data(), data.size());
    require(proc.finish() == 0, "writer completed despite >256 KiB stderr");
    const std::string tail = proc.stderr_tail();
    require(tail.size() == os::Process::k_max_stderr_bytes && tail.find_first_not_of('W') == std::string::npos,
            "writer stderr tail bounded at 64 KiB");
  }

  {
    const fs::path sentinel_mp4 = dir / "existing_overwrite.mp4";
    check::write_text(sentinel_mp4, "ORIGINAL_GOOD_MP4_BYTES");
    const cli::output_name::Spec ow_spec{sentinel_mp4, {}, {}, false, true};
    {
      cli::output_name::ReservedPath res = cli::output_name::reserve(ow_spec, {});
      engine::VideoWriter writer(res.path(), {{16, "yuv420p", "libx264", "ultrafast"}});
      writer.open(64, 48, 4, 24.0);
      std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x77);
      writer.write_frame(frame.data());
    }
    std::ifstream in(sentinel_mp4, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), {});
    require(got == "ORIGINAL_GOOD_MP4_BYTES", "aborted VideoWriter left pre-existing --overwrite target intact");

    const fs::path fresh_mp4 = dir / "aborted_fresh.mp4";
    const cli::output_name::Spec fresh_spec{fresh_mp4, {}, {}, false, false};
    {
      cli::output_name::ReservedPath res = cli::output_name::reserve(fresh_spec, {});
      engine::VideoWriter writer(res.path(), {{16, "yuv420p", "libx264", "ultrafast"}});
      writer.open(64, 48, 4, 24.0);
      std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x77);
      writer.write_frame(frame.data());
    }
    std::error_code ec;
    require(!fs::exists(fresh_mp4, ec), "aborted fresh ReservedPath + VideoWriter left no corrupt MP4");
    check_no_leftover_temps(dir, "abort_safety");
  }
}

void test_nvenc_auto_probe_and_cache(const fs::path& dir, const std::string& self_exe) {
  check::EnvGuard mock_dir_guard("TELA_MOCK_FFMPEG_DIR", parse::utf8_from_path(dir));
  check::EnvGuard ff_guard("TELA_FFMPEG", self_exe);

  {
    perf::RunScope scope;
    engine::VideoWriter writer(dir / "gt4096.mp4", {{16, "yuv420p", "auto", "p4"}});
    writer.open(4098, 64, 1, 24.0);
    require(writer.resolved_codec() == "libx264", "width > 4096 fast-path rejects h264_nvenc to libx264");
    const perf::Snapshot snap = perf::state().snapshot();
    require(snap.note_count("nvenc_fallback") == 1, "nvenc_fallback perf note latched on >4096 fallback");
    writer.abort();
  }

  {
    perf::RunScope scope;
    engine::VideoWriter w1(dir / "vbr_ok.mp4", {{16, "yuv420p", "auto", "p4"}});
    w1.open(64, 48, 1, 24.0);
    require(w1.resolved_codec() == "h264_nvenc", "VBR auto probe selects h264_nvenc");
    w1.abort();

    engine::VideoWriter w2(dir / "lossless_fb.mp4", {{0, "yuv444p", "auto", "p4"}});
    w2.open(64, 48, 1, 24.0);
    require(w2.resolved_codec() == "libx264",
            "lossless/yuv444p auto probe uses isolated cache key and falls back to libx264");
    const perf::Snapshot snap = perf::state().snapshot();
    require(snap.note_count("nvenc_fallback") == 1, "nvenc_fallback perf note emitted on probe failure");
    w2.abort();
  }

  {
    perf::RunScope scope;
    std::atomic<bool> cancel{true};
    engine::VideoWriterOptions cancel_opts;
    cancel_opts.encode = {16, "yuv420p", "auto", "p4"};
    cancel_opts.cancel = &cancel;
    engine::VideoWriter w_cancel(dir / "nvenc_cancel.mp4", std::move(cancel_opts));
    const std::string cerr = error_of([&] { w_cancel.open(96, 64, 1, 24.0); });
    require(cerr.find("cancel") != std::string::npos, "cancelled NVENC probe throws cancellation: " + cerr);
    require(perf::state().snapshot().note_count("nvenc_fallback") == 0,
            "cancelled NVENC probe must not emit nvenc_fallback");

    engine::VideoWriter w_after(dir / "nvenc_after_cancel.mp4", {{16, "yuv420p", "auto", "p4"}});
    w_after.open(96, 64, 1, 24.0);
    require(w_after.resolved_codec() == "h264_nvenc",
            "cancelled NVENC probe must not poison cache for subsequent renders");
    w_after.abort();

    const fs::path ready_flag = dir / "slow_ready.flag";
    std::atomic<bool> mid_cancel{false};
    std::atomic<bool> stop_canceller{false};
    std::thread canceller([&] {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      std::error_code ec;
      while (!stop_canceller.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < deadline) {
        if (fs::exists(ready_flag, ec)) {
          mid_cancel.store(true, std::memory_order_release);
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      mid_cancel.store(true, std::memory_order_release);
    });
    engine::VideoWriterOptions mid_opts;
    mid_opts.encode = {16, "yuv420p", "auto", "p4"};
    mid_opts.cancel = &mid_cancel;
    engine::VideoWriter w_mid(dir / "nvenc_mid_cancel.mp4", std::move(mid_opts));
    const std::string merr = error_of([&] { w_mid.open(112, 64, 1, 24.0); });
    stop_canceller.store(true, std::memory_order_release);
    canceller.join();
    require(merr.find("cancel") != std::string::npos, "mid-probe cancelled NVENC throws cancellation: " + merr);
    require(perf::state().snapshot().note_count("nvenc_fallback") == 0,
            "mid-probe cancelled NVENC must not emit nvenc_fallback");

    engine::VideoWriter w_after_mid(dir / "nvenc_after_mid_cancel.mp4", {{16, "yuv420p", "auto", "p4"}});
    w_after_mid.open(112, 64, 1, 24.0);
    require(w_after_mid.resolved_codec() == "h264_nvenc",
            "mid-probe cancelled NVENC must not poison cache for subsequent renders");
    w_after_mid.abort();
  }

  {
    engine::VideoWriter w_exp(dir / "explicit_nvenc.mp4", {{0, "yuv444p", "h264_nvenc", "p4"}});
    w_exp.open(64, 48, 1, 24.0);
    require(w_exp.resolved_codec() == "h264_nvenc", "explicit h264_nvenc never silently falls back");
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x11);
    const std::string err = error_of([&] {
      w_exp.write_frame(frame.data());
      w_exp.finish();
    });
    require(!err.empty(), "explicit h264_nvenc surfaces ffmpeg failure loudly");
  }
}

int probe_read_video_frames(const fs::path& file) {
  const std::string ffprobe_bin = engine::require_media_tool("ffprobe", "streaming_video_io");
  os::Process proc({ffprobe_bin, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_read_frames", "-of", "default=nw=1:nk=1", parse::utf8_from_path(file)},
                   false, true, false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int rc = proc.finish();
  require(rc == 0, "ffprobe nb_read_frames failed for " + parse::utf8_from_path(file));
  const std::string text(parse::trim(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size())));
  return std::stoi(text);
}

void test_audio_truncation_and_duration_matrix(const fs::path& dir) {
  constexpr int k_w = 64;
  constexpr int k_h = 48;
  constexpr int k_rate = 48000;
  constexpr int k_aac_frame_samples = 1024;
  const engine::VideoEncodeOptions fast_enc{23, "yuv420p", "libx264", "ultrafast"};
  const std::string ffmpeg_bin = engine::require_media_tool("ffmpeg", "streaming_video_io");

  enum class AudioLen : std::uint8_t { half, minus_1_sample, minus_1_aac, exact, one_point_five };
  enum class ExpectedMode : std::uint8_t { zero, exact, under_50_vs_73, over_100_vs_73 };

  struct MatrixCase {
    const char* name;
    engine::AudioSourceKind mode;
    AudioLen audio_len;
    ExpectedMode expected;
    int written_frames;
    int fps_num;
    int fps_den;
    const char* out_ext;
    const char* src_ext;
  };

  constexpr MatrixCase k_cases[24] = {
      {"copy_half_exact_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::exact, 73, 24,
       1, ".mp4", ".mp4"},
      {"copy_m1samp_exact_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::minus_1_sample,
       ExpectedMode::exact, 73, 24, 1, ".mp4", ".mp4"},
      {"copy_m1aac_exact_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::minus_1_aac, ExpectedMode::exact,
       73, 24, 1, ".mp4", ".mp4"},
      {"copy_exact_exact_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::exact, ExpectedMode::exact, 73, 24,
       1, ".mp4", ".mp4"},
      {"copy_1p5_exact_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five, ExpectedMode::exact,
       73, 24, 1, ".mp4", ".mp4"},
      {"copy_half_zero_25_mkv", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::zero, 73, 25, 1,
       ".mkv", ".mkv"},
      {"copy_1p5_zero_25_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five, ExpectedMode::zero,
       73, 25, 1, ".mp4", ".mp4"},
      {"copy_m1aac_zero_ntsc_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::minus_1_aac, ExpectedMode::zero,
       73, 30000, 1001, ".mp4", ".mp4"},
      {"copy_1p5_zero_ntsc_mkv", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five, ExpectedMode::zero,
       73, 30000, 1001, ".mkv", ".mkv"},
      {"copy_half_under_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::under_50_vs_73,
       73, 24, 1, ".mp4", ".mp4"},
      {"copy_1p5_under_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five,
       ExpectedMode::under_50_vs_73, 73, 24, 1, ".mp4", ".mp4"},
      {"copy_half_over_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::over_100_vs_73,
       73, 24, 1, ".mp4", ".mp4"},
      {"copy_1p5_over_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five,
       ExpectedMode::over_100_vs_73, 73, 24, 1, ".mp4", ".mp4"},
      {"copy_1p5_over_ntsc_mkv", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five,
       ExpectedMode::over_100_vs_73, 73, 30000, 1001, ".mkv", ".mkv"},
      {"copy_half_exact_60_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::exact, 73, 60,
       1, ".mp4", ".mp4"},
      {"copy_1p5_exact_60_mkv", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five, ExpectedMode::exact,
       73, 60, 1, ".mkv", ".mkv"},
      {"copy_webm_half_exact_24_mkv", engine::AudioSourceKind::copy_from_file, AudioLen::half, ExpectedMode::exact, 73,
       24, 1, ".mkv", ".webm"},
      {"copy_webm_1p5_over_24_mp4", engine::AudioSourceKind::copy_from_file, AudioLen::one_point_five,
       ExpectedMode::over_100_vs_73, 73, 24, 1, ".mp4", ".webm"},
      {"pcm_half_exact_24_mp4", engine::AudioSourceKind::pcm_f32, AudioLen::half, ExpectedMode::exact, 73, 24, 1,
       ".mp4", ".mp4"},
      {"pcm_m1samp_exact_ntsc_mp4", engine::AudioSourceKind::pcm_f32, AudioLen::minus_1_sample, ExpectedMode::exact, 73,
       30000, 1001, ".mp4", ".mp4"},
      {"pcm_1p5_exact_24_mp4", engine::AudioSourceKind::pcm_f32, AudioLen::one_point_five, ExpectedMode::exact, 73, 24,
       1, ".mp4", ".mp4"},
      {"pcm_1p5_zero_25_mkv", engine::AudioSourceKind::pcm_f32, AudioLen::one_point_five, ExpectedMode::zero, 73, 25, 1,
       ".mkv", ".mkv"},
      {"pcm_1p5_under_60_mp4", engine::AudioSourceKind::pcm_f32, AudioLen::one_point_five, ExpectedMode::under_50_vs_73,
       73, 60, 1, ".mp4", ".mp4"},
      {"pcm_1p5_over_ntsc_mp4", engine::AudioSourceKind::pcm_f32, AudioLen::one_point_five,
       ExpectedMode::over_100_vs_73, 73, 30000, 1001, ".mp4", ".mp4"},
  };

  const std::vector<std::uint8_t> frames_73 = make_pattern_frames(73, k_w, k_h);
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  const fs::path matrix_dir = dir / "audio_trunc_matrix";
  fs::create_directories(matrix_dir);

  for (const MatrixCase& c : k_cases) {
    const double fps = double(c.fps_num) / double(c.fps_den);
    const double video_dur_s = (double(c.written_frames) * double(c.fps_den)) / double(c.fps_num);
    const int exact_samples = std::max(1, static_cast<int>(std::llround(video_dur_s * double(k_rate))));
    int audio_samples = exact_samples;
    switch (c.audio_len) {
      case AudioLen::half: audio_samples = std::max(1, exact_samples / 2); break;
      case AudioLen::minus_1_sample: audio_samples = std::max(1, exact_samples - 1); break;
      case AudioLen::minus_1_aac: audio_samples = std::max(1, exact_samples - k_aac_frame_samples); break;
      case AudioLen::exact: audio_samples = exact_samples; break;
      case AudioLen::one_point_five: audio_samples = (exact_samples * 3) / 2; break;
    }

    int expected_frames = c.written_frames;
    switch (c.expected) {
      case ExpectedMode::zero: expected_frames = 0; break;
      case ExpectedMode::exact: expected_frames = c.written_frames; break;
      case ExpectedMode::under_50_vs_73: expected_frames = 50; break;
      case ExpectedMode::over_100_vs_73: expected_frames = 100; break;
    }

    const std::vector<float> pcm = make_stereo_sine(audio_samples, k_rate);
    engine::VideoAudioSource audio{};
    if (c.mode == engine::AudioSourceKind::pcm_f32) {
      audio.kind = engine::AudioSourceKind::pcm_f32;
      audio.pcm = {pcm.data(), audio_samples, k_rate};
    } else {
      const fs::path raw_f32 = matrix_dir / (std::string(c.name) + "_src.f32");
      {
        std::FILE* fp = os::open_file_write(raw_f32);
        const std::size_t nbytes = pcm.size() * sizeof(float);
        require(fp != nullptr && std::fwrite(pcm.data(), 1, nbytes, fp) == nbytes && std::fclose(fp) == 0,
                std::string(c.name) + ": write raw audio fixture");
      }
      const fs::path src_media = matrix_dir / (std::string(c.name) + "_src" + c.src_ext);
      const std::string src_codec = (std::string_view(c.src_ext) == ".webm") ? "libopus" : "aac";
      run_ffmpeg_ok({ffmpeg_bin, "-v", "error", "-y", "-f", "f32le", "-ar", std::to_string(k_rate), "-ac", "2", "-i",
                     parse::utf8_from_path(raw_f32), "-c:a", src_codec, "-b:a", "192k",
                     parse::utf8_from_path(src_media)});
      std::error_code ec;
      fs::remove(raw_f32, ec);
      audio.kind = engine::AudioSourceKind::copy_from_file;
      audio.src_file = src_media;
      audio.src_codec = (std::string_view(c.src_ext) == ".webm") ? "opus" : "aac";
    }

    const fs::path out_file = matrix_dir / (std::string(c.name) + c.out_ext);
    {
      engine::VideoWriter writer(out_file, {fast_enc});
      writer.open(k_w, k_h, expected_frames, fps, audio, c.fps_num, c.fps_den);
      for (int f = 0; f < c.written_frames; ++f) {
        writer.write_frame(frames_73.data() + std::size_t(f) * frame_bytes);
      }
      writer.finish();
    }

    const int got_frames = probe_read_video_frames(out_file);
    require(got_frames == c.written_frames,
            std::string(c.name) + ": video frame count mismatch (expected " + std::to_string(c.written_frames) +
                ", got " + std::to_string(got_frames) + ")");

    const engine::Pcm got_pcm = engine::read_pcm(out_file);
    require(got_pcm.count > 0 && rms_audio(got_pcm.samples) > 0.05,
            std::string(c.name) + ": output missing non-silent audio");
    const double audio_dur_s = double(got_pcm.count) / double(got_pcm.rate);
    const double max_audio_dur_s = video_dur_s + std::max(1.0 / fps, double(k_aac_frame_samples) / double(k_rate));
    require(audio_dur_s <= max_audio_dur_s,
            std::string(c.name) + ": audio duration exceeded video duration (audio=" + std::to_string(audio_dur_s) +
                "s, video=" + std::to_string(video_dur_s) + "s, limit=" + std::to_string(max_audio_dur_s) + "s)");
  }

  check_no_leftover_temps(matrix_dir, "audio_trunc_matrix");
}

void write_minimal_safetensors(const fs::path& path, const std::string& header_json, std::size_t payload_bytes) {
  std::ofstream out(path, std::ios::binary);
  require(bool(out), "open safetensors fixture");
  const std::uint64_t hlen = header_json.size();
  out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  out.write(header_json.data(), std::streamsize(header_json.size()));
  const std::vector<char> zeros(payload_bytes, 0);
  out.write(zeros.data(), std::streamsize(zeros.size()));
}

void test_image_streaming_sink_guard(const fs::path& dir) {
  const fs::path img_ckpt = dir / "image_only_probe.safetensors";
  write_minimal_safetensors(
      img_ckpt,
      R"({"model.diffusion_model.blocks.0.attn.qkv_proj.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})",
      8);
  const auto img_spec = models::h3::family().probe(Safetensors(img_ckpt));
  require(img_spec && !img_spec->supports_video && !img_spec->supports_streaming_sink,
          "H3 image-only checkpoint must report supports_video=false and supports_streaming_sink=false");

  const fs::path vid_ckpt = dir / "video_probe.safetensors";
  write_minimal_safetensors(
      vid_ckpt,
      R"({"model.diffusion_model.blocks.0.attn.qkv_proj.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"model.diffusion_model.audio_patch_proj.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}})",
      16);
  const auto vid_spec = models::h3::family().probe(Safetensors(vid_ckpt));
  require(vid_spec && vid_spec->supports_video && vid_spec->supports_streaming_sink,
          "H3 video checkpoint must report supports_video=true and supports_streaming_sink=true");

  // Runtime-resolved 1-frame output with omitted -o resolves to .png; writing via engine::write_image succeeds
  // without invoking VideoWriter onto a .png path.
  const cli::output_name::Spec out_spec{dir, {}, "still_guard", false, true};
  const cli::output_name::Fields fields{.model = "h3", .width = 32, .height = 32, .frames = 1};
  auto reserved = cli::output_name::reserve(out_spec, fields);
  require(cli::is_image_output_ext(reserved.path()), "1-frame omitted -o must reserve an image extension");
  const std::vector<std::uint8_t> rgb = make_pattern_frames(1, 32, 32);
  tela_outputs view{};
  view.frames = rgb.data(), view.frame_count = 1, view.width = 32, view.height = 32;
  engine::write_image(view, reserved.path(), R"({"guard":"1frame"})");
  reserved.commit();
  const auto meta = engine::read_png_metadata(reserved.path());
  require(meta && *meta == R"({"guard":"1frame"})", "1-frame image sink write must preserve PNG metadata");
}

}

int main(int argc, char** argv) {
  if (const int child_rc = maybe_run_child_helper(argc, argv); child_rc >= 0) return child_rc;
  const std::string self_exe = resolve_self_exe(argc, argv);
  return check::run("streaming_video_io", [&] {
    check::ScratchDir scratch("streaming_video_io");
    test_image_streaming_sink_guard(scratch.dir);
    test_reader_writer_parity_and_audio(scratch.dir);
    test_audio_truncation_and_duration_matrix(scratch.dir);
    test_binary_pipe_control_bytes_and_truncation(scratch.dir, self_exe);
    test_abort_fd_leaks_and_stderr_deadlock_stress(scratch.dir, self_exe);
    test_nvenc_auto_probe_and_cache(scratch.dir, self_exe);
  });
}
