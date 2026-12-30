#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/capacity.h"
#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/scope_guard.h"
#include "engine/media.h"
#include "serve/http.h"
#include "serve_cuda.h"
#include "spec/render_spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;
using check::TempDir;
using tela::serve_test::MultipartPart;
using tela::serve_test::SseClient;

void write_bytes(const fs::path& p, std::string_view data) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed for " + parse::utf8_from_path(p));
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  const int rc = std::fclose(fp);
  require(ok && rc == 0, "fwrite/fclose failed for " + parse::utf8_from_path(p));
}

std::string make_rgba_png(int width, int height, std::uint8_t alpha) {
  auto push_be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 24));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  };
  auto crc32 = [](const std::uint8_t* p, std::size_t n) {
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
  };
  std::vector<std::uint8_t> raw;
  raw.reserve(std::size_t(height) * (1 + std::size_t(width) * 4));
  for (int y = 0; y < height; ++y) {
    raw.push_back(0);
    for (int x = 0; x < width; ++x) {
      raw.push_back(static_cast<std::uint8_t>((x * 17 + y * 3) & 0xFF));
      raw.push_back(static_cast<std::uint8_t>((y * 29 + 11) & 0xFF));
      raw.push_back(static_cast<std::uint8_t>((x + y) & 0xFF));
      raw.push_back(alpha);
    }
  }
  std::uint32_t s1 = 1, s2 = 0;
  for (std::uint8_t b : raw) {
    s1 = (s1 + b) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  std::vector<std::uint8_t> idat{'I', 'D', 'A', 'T', 0x78, 0x01, 0x01};
  const auto len = static_cast<std::uint16_t>(raw.size());
  const auto nlen = static_cast<std::uint16_t>(~len);
  idat.insert(idat.end(), {static_cast<std::uint8_t>(len & 0xFFu), static_cast<std::uint8_t>(len >> 8),
                           static_cast<std::uint8_t>(nlen & 0xFFu), static_cast<std::uint8_t>(nlen >> 8)});
  idat.insert(idat.end(), raw.begin(), raw.end());
  push_be32(idat, (s2 << 16) | s1);

  std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::uint8_t ihdr[17] = {'I', 'H', 'D', 'R', 0, 0, 0, static_cast<std::uint8_t>(width),
                           0, 0, 0, static_cast<std::uint8_t>(height), 8, 6, 0, 0, 0};
  push_be32(png, 13u);
  png.insert(png.end(), ihdr, ihdr + 17);
  push_be32(png, crc32(ihdr, 17));
  push_be32(png, static_cast<std::uint32_t>(idat.size() - 4));
  png.insert(png.end(), idat.begin(), idat.end());
  push_be32(png, crc32(idat.data(), idat.size()));
  push_be32(png, 0u);
  png.insert(png.end(), {'I', 'E', 'N', 'D'});
  push_be32(png, 0xAE426082u);
  return std::string(reinterpret_cast<const char*>(png.data()), png.size());
}

struct InRenderReset {
  std::mutex& mu;
  std::condition_variable& cv;
  bool& flag;
  ~InRenderReset() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    flag = false;
    cv.notify_all();
  }
};

void test_multirequest_media_matrix_100x() {
  const TempDir tmp("tela_mr_media_matrix");
  const fs::path work_dir = tmp.path() / "work";
  serve::Clock vclock(1'700'000'000);

  std::mutex render_mu;
  std::mutex st_mu;
  std::condition_variable st_cv;
  bool hold_video = false;
  bool in_render = false;
  bool overlapped_free = false;
  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};

  serve::RenderBackend backend;
  backend.default_model = "h3-matrix";
  backend.vram_info = [&] {
    return serve::VramInfo{free_calls.load() > 0 ? 14000u : 10000u, 16384u};
  };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> rlk(render_mu);
    std::lock_guard<std::mutex> lk(st_mu);
    if (in_render) overlapped_free = true;
    free_calls.fetch_add(1, std::memory_order_relaxed);
    st_cv.notify_all();
    return serve::VramInfo{16384u, 16384u};
  };
  backend.render = [&](const cli::RenderSpec& spec, const serve::RenderContext& ctx) -> cli::RenderResult {
    std::lock_guard<std::mutex> rlk(render_mu);
    {
      std::unique_lock<std::mutex> lk(st_mu);
      in_render = true;
      st_cv.notify_all();
      if (hold_video && spec.frames > 1) {
        st_cv.wait_for(lk, std::chrono::milliseconds(80), [&] { return !hold_video; });
      }
    }
    InRenderReset reset_guard{st_mu, st_cv, in_render};

    render_calls.fetch_add(1, std::memory_order_relaxed);
    if (ctx.on_progress) {
      ctx.on_progress(25);
      ctx.on_progress(75);
    }
    write_bytes(parse::path_from_utf8(spec.out), spec.frames > 1 ? "MP4_PAYLOAD" : make_rgba_png(8, 8, 255));
    return cli::RenderResult{spec.out, 0.2, 0.1, 0.05, 0.0, 0.0, 0.05, 0.01, 0.0, false,
                             spec.frames > 0 ? spec.frames : 1, 64, 64, 0, 0};
  };

  serve::ServerOptions opts;
  opts.work_dir = work_dir;
  opts.start_free = true;
  opts.idle_unload_s = 60;
  opts.virtual_clock = true;
  opts.reactor_shards = 2;
  opts.parse_threads = 4;
  opts.io_threads = 4;

  serve::Server server(std::move(backend), std::move(opts), &vclock);
  server.start();
  const int port = server.port();

  constexpr std::array<std::pair<int, int>, 6> k_odd_dims{{
      {7, 11}, {13, 17}, {19, 23}, {31, 33}, {64, 64}, {96, 64},
  }};
  std::array<std::string, 6> rgba_pngs;
  std::array<std::string, 6> mask_pngs;
  for (std::size_t i = 0; i < k_odd_dims.size(); ++i) {
    rgba_pngs[i] = make_rgba_png(k_odd_dims[i].first, k_odd_dims[i].second, 200);
    mask_pngs[i] = make_rgba_png(k_odd_dims[i].first, k_odd_dims[i].second, 128);
  }

  constexpr int k_iterations = 100;
  std::atomic<int> ok_json{0}, ok_multipart{0}, ok_video{0}, ok_free{0}, ok_cancel{0};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string err_msg;
  auto record_fail = [&](const std::string& msg) {
    failed.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (err_msg.empty()) err_msg = msg;
  };

  {
    const auto h = tela::serve_test::get(port, "/health", {}, 5000);
    require(h.status == 200, "warmup /health must return 200");
  }

  constexpr int k_threads = 4;
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      for (int iter = t; iter < k_iterations && !failed.load(std::memory_order_relaxed); iter += k_threads) {
        const std::size_t idx = std::size_t(iter) % k_odd_dims.size();
        const int mode = iter % 5;
        if (mode == 0) {
          const auto [w, h] = k_odd_dims[idx];
          const std::string body = nlohmann::json{
              {"prompt", "matrix_img_" + std::to_string(iter)},
              {"size", std::to_string(w) + "x" + std::to_string(h)},
              {"response_format", "b64_json"},
          }.dump();
          const auto res = tela::serve_test::post(port, "/v1/images/generations", body, "application/json", {}, 15000);
          if (res.status != 200 && res.status != 400) {
            record_fail("img gen unexpected status on iter " + std::to_string(iter));
            return;
          }
          ok_json.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == 1) {
          const std::array<MultipartPart, 5> items = {{
              {"prompt", "", "", "matrix_edit_" + std::to_string(iter)},
              {"size", "", "", "64x64"},
              {"response_format", "", "", "b64_json"},
              {"image", "in.png", "image/png", rgba_pngs[idx]},
              {"mask", "mask.png", "image/png", mask_pngs[idx]},
          }};
          const auto res = tela::serve_test::post_multipart(port, "/v1/images/edits", items, {}, 15000);
          if (res.status != 200) {
            record_fail("multipart RGBA+mask edit failed on iter " + std::to_string(iter) +
                        " status=" + std::to_string(res.status));
            return;
          }
          ok_multipart.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == 2) {
          const std::string body = nlohmann::json{
              {"prompt", "matrix_vid_" + std::to_string(iter)},
              {"frames", 8},
              {"size", "64x64"},
          }.dump();
          const auto post = tela::serve_test::post(port, "/v1/videos", body, "application/json", {}, 15000);
          if (post.status != 202) {
            record_fail("video submit failed on iter " + std::to_string(iter));
            return;
          }
          const std::string job_id = nlohmann::json::parse(post.body)["id"].get<std::string>();
          SseClient sse = SseClient::open(port, "/v1/videos/" + job_id + "/events", {}, 15000);
          std::string status;
          while (const auto frame = sse.next_frame(15000)) {
            if (frame->event == "completed" || frame->event == "failed") {
              status = frame->event;
              break;
            }
          }
          sse.close();
          if (status != "completed") {
            record_fail("video job did not complete on iter " + std::to_string(iter) + " (status=" + status + ")");
            return;
          }
          const auto content = tela::serve_test::get(port, "/v1/videos/" + job_id + "/content", {}, 15000);
          if (content.status != 200 || content.body != "MP4_PAYLOAD") {
            record_fail("video content mismatch on iter " + std::to_string(iter));
            return;
          }
          (void)tela::serve_test::del(port, "/v1/videos/" + job_id, {}, 15000);
          ok_video.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == 3) {
          {
            std::lock_guard<std::mutex> lk(st_mu);
            hold_video = true;
          }
          const std::string body = nlohmann::json{
              {"prompt", "matrix_cancel_" + std::to_string(iter)},
              {"frames", 8},
              {"size", "64x64"},
          }.dump();
          const auto post = tela::serve_test::post(port, "/v1/videos", body, "application/json", {}, 15000);
          if (post.status == 202) {
            const std::string job_id = nlohmann::json::parse(post.body)["id"].get<std::string>();
            std::thread sse_reader([&, job_id] {
              try {
                SseClient sse = SseClient::open(port, "/v1/videos/" + job_id + "/events", {}, 2000);
                (void)sse.next_frame(100);
                sse.close_rst();
              } catch (...) {
              }
            });
            (void)tela::serve_test::del(port, "/v1/videos/" + job_id, {}, 15000);
            if (sse_reader.joinable()) sse_reader.join();
            ok_cancel.fetch_add(1, std::memory_order_relaxed);
          }
          {
            std::lock_guard<std::mutex> lk(st_mu);
            hold_video = false;
            st_cv.notify_all();
          }
        } else {
          const auto fr = tela::serve_test::post(port, "/free", "{}", "application/json", {}, 15000);
          if (fr.status != 200) {
            record_fail("POST /free failed on iter " + std::to_string(iter));
            return;
          }
          ok_free.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (std::thread& w : workers) w.join();

  require(!failed.load(), "multirequest_media_matrix failure: " + err_msg);
  {
    std::lock_guard<std::mutex> lk(st_mu);
    require(!overlapped_free, "POST /free or idle unload must NEVER overlap active render");
  }

  const int frees_before_idle = free_calls.load(std::memory_order_relaxed);
  {
    const auto post = tela::serve_test::post(
        port, "/v1/images/generations", R"({"prompt":"idle_probe","size":"64x64","response_format":"b64_json"})",
        "application/json", {}, 15000);
    require(post.status == 200, "post-matrix render reloads cleanly");
  }
  vclock.advance_clock_for_test(std::chrono::seconds(61));
  server.notify_clock_advanced();
  {
    std::unique_lock<std::mutex> lk(st_mu);
    const bool unloaded = st_cv.wait_for(lk, std::chrono::seconds(5), [&] {
      return free_calls.load(std::memory_order_relaxed) > frees_before_idle;
    });
    require(unloaded, "--idle-unload must fire cleanly after 100x burst");
  }

  server.stop();
  std::printf(
      "multirequest_media_matrix: PASS (iters=%d json=%d multipart=%d video=%d cancel=%d free=%d renders=%d total_frees=%d)\n",
      k_iterations, ok_json.load(), ok_multipart.load(), ok_video.load(), ok_cancel.load(), ok_free.load(),
      render_calls.load(), free_calls.load());
}

void write_test_png(const fs::path& p, int w, int h, std::uint8_t seed) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(1, h, w));
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 13 + seed) & 0xFF);
  engine::write_png(rgb.data(), w, h, p);
}

void write_test_clip(const fs::path& p, int w, int h, int frames, double fps, std::uint8_t seed) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 29 + seed) & 0xFF);
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = w;
  out.height = h;
  engine::write_clip(out, p, {16, "yuv420p", "libx264", "ultrafast"}, fps);
}

admission::Account ram_account() {
  const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
  require(lim.has_value(), "ram ledger limit must exist");
  return lim->account;
}

struct MediaFixtures {
  fs::path img1, img2, img3, corrupt_png;
  fs::path vid1, vid2, vid12, bad_mp4;
  fs::path big1, big2;
};

MediaFixtures make_media_fixtures(const fs::path& dir) {
  (void)engine::require_media_tool("ffmpeg", "multirequest_media_matrix fixtures");
  (void)engine::require_media_tool("ffprobe", "multirequest_media_matrix fixtures");
  MediaFixtures f{
      .img1 = dir / "img1.png",
      .img2 = dir / "img2.png",
      .img3 = dir / "img3.png",
      .corrupt_png = dir / "corrupt.png",
      .vid1 = dir / "vid1.mp4",
      .vid2 = dir / "vid2.mp4",
      .vid12 = dir / "vid12.mp4",
      .bad_mp4 = dir / "bad.mp4",
      .big1 = dir / "big1.mp4",
      .big2 = dir / "big2.mp4",
  };
  write_test_png(f.img1, 64, 64, 1);
  write_test_png(f.img2, 96, 64, 2);
  write_test_png(f.img3, 64, 96, 3);
  write_bytes(f.corrupt_png, "not-a-valid-png");
  write_test_clip(f.vid1, 64, 64, 8, 24.0, 10);
  write_test_clip(f.vid2, 64, 64, 8, 24.0, 20);
  write_test_clip(f.vid12, 64, 64, 12, 12.0, 30);
  write_bytes(f.bad_mp4, "not-a-valid-mp4");
  write_test_clip(f.big1, 256, 256, 24, 24.0, 40);
  write_test_clip(f.big2, 256, 256, 24, 24.0, 50);
  return f;
}

void test_serve_ref_ledger_gate_matrix(const MediaFixtures& f) {
  auto verify_ok = [](const cli::RefBundle& refs, int frames, double fps, std::size_t want_sheets,
                      std::size_t want_clips, int min_clip0_frames = 0) {
    cuda::refresh_host_memory();
    const admission::Account before = ram_account();
    {
      serve::DecodedRefs<cli::LoadedRefs> media = cli::load_request_refs(refs, frames, fps);
      require(media.is_backed(), "successful ref load must leave ref_grant backed");
      require(media.value().sheets.size() == want_sheets, "sheet count mismatch");
      require(media.value().clips.size() == want_clips, "clip count mismatch");
      if (min_clip0_frames > 0) {
        require(!media.value().clips.empty() && media.value().clips[0].count >= min_clip0_frames,
                "clip0 frame count too small");
      }
    }
    const admission::Account after = ram_account();
    require(cuda::memory_ledger().snapshot().healthy, "ledger healthy after ref teardown");
    require(after.owned_bytes == before.owned_bytes, "owned_bytes restored after ref teardown");
    require(after.pending_bytes == 0, "pending_bytes == 0 after ref teardown");
  };

  auto verify_fail_rollback = [](const cli::RefBundle& refs, int frames, double fps, std::string_view label) {
    cuda::refresh_host_memory();
    const admission::Account before = ram_account();
    require(before.returned_bytes == 0 && before.pending_bytes == 0, "clean baseline before failing ref load");
    bool threw_bad_request = false;
    try {
      (void)cli::load_request_refs(refs, frames, fps);
    } catch (const cli::BadRequest&) {
      threw_bad_request = true;
    }
    require(threw_bad_request, std::string(label) + ": expected cli::BadRequest");
    const admission::Account after = ram_account();
    require(cuda::memory_ledger().snapshot().healthy, std::string(label) + ": ledger healthy after rollback");
    require(after.owned_bytes == before.owned_bytes, std::string(label) + ": owned_bytes unchanged after rollback");
    require(after.pending_bytes == 0, std::string(label) + ": pending_bytes == 0 after rollback");
    require(after.returned_bytes == 0, std::string(label) + ": zero phantom returned_bytes after rollback");
  };

  verify_ok(cli::parse_refs({parse::utf8_from_path(f.img1)}), 0, 24.0, 1, 0);
  verify_ok(cli::parse_refs({parse::utf8_from_path(f.vid1)}), 0, 24.0, 0, 1, 8);
  verify_ok(cli::parse_refs({parse::utf8_from_path(f.vid1), parse::utf8_from_path(f.vid2)}), 0, 24.0, 0, 2, 8);
  verify_ok(cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.vid1)}), 0, 24.0, 1, 1, 8);
  verify_ok(cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.vid1),
                             parse::utf8_from_path(f.vid2)}),
            0, 24.0, 1, 2, 8);
  verify_ok(cli::parse_refs({parse::utf8_from_path(f.vid12)}), 0, 24.0, 0, 1, 22);

  verify_fail_rollback(cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.bad_mp4)}), 0, 24.0,
                       "png+failed_probe_mp4");
  verify_fail_rollback(cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.corrupt_png)}), 0, 24.0,
                       "corrupt_second_png");

  const cli::RefBundle two_big = cli::parse_refs({parse::utf8_from_path(f.big1), parse::utf8_from_path(f.big2)});
  {
    const engine::Family* h3_fam = nullptr;
    const engine::Family* up_fam = nullptr;
    for (const engine::Family& fam : engine::families()) {
      if (std::string_view(fam.name) == "h3") h3_fam = &fam;
      else if (std::string_view(fam.name) == "seedvr2") up_fam = &fam;
    }
    require(h3_fam != nullptr && up_fam != nullptr, "h3 and seedvr2 families registered");
    const engine::Options default_opts;
    const auto h3_scales = cli::resolve_guide_scales(two_big, h3_fam, &default_opts);
    const auto up_scales = cli::resolve_guide_scales(two_big, up_fam, &default_opts);
    require(h3_scales.size() == 2 && h3_scales[0].mode == engine::ClipScaleMode::max_megapixels &&
                up_scales.size() == 2 && up_scales[0].mode == engine::ClipScaleMode::none,
            "resolve_guide_scales routes through Family::guide_decode_scale cleanly");
    const std::vector<engine::ClipScale> tiny_scales(2, {engine::ClipScaleMode::cover, 64, 64, 0.0, "area"});
    serve::DecodedRefs<cli::LoadedRefs> scaled = cli::load_request_refs(two_big, 0, 24.0, tiny_scales);
    require(scaled.is_backed() && scaled.value().clips.size() == 2 && scaled.value().clips[0].width == 64 &&
                scaled.value().clips[0].height == 64,
            "load_request_refs applies guide_scales during ref_grant.back");
  }
  {
    const os::ScopedRamBudget tight(std::size_t(1) << 20);
    verify_fail_rollback(two_big, 0, 24.0, "tight_ram_budget_serve");
    const std::string cli_err = check::error_of([&] { (void)cli::load_refs(two_big, 0, 24.0); });
    require(cli_err.find("load_refs combined guide clips") != std::string::npos &&
                cli_err.find("--ram-budget") != std::string::npos,
            "tight --ram-budget must reject combined CLI multi-guide load upfront: " + cli_err);
  }
}

void test_serve_ref_ledger_tsan_stress(const MediaFixtures& f) {
  constexpr int k_threads = 8;
  const os::ScopedRamBudget unset_budget(std::nullopt);
  const std::string prev_env = os::env_var("TELA_RAM_BUDGET_MB");
  if (!prev_env.empty()) os::unset_env("TELA_RAM_BUDGET_MB");
  const ScopeGuard restore_env([&] {
    if (!prev_env.empty()) os::set_env("TELA_RAM_BUDGET_MB", prev_env.c_str());
  });
  require(os::host_ram_budget_bytes() == 0, "stress test requires unset --ram-budget");

  const cli::RefBundle two_mp4 = cli::parse_refs({parse::utf8_from_path(f.vid1), parse::utf8_from_path(f.vid2)});
  const cli::RefBundle img_and_up = cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.vid12)});
  const cli::RefBundle bad_img = cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.corrupt_png)});
  const cli::RefBundle bad_vid = cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.bad_mp4)});
  const cli::RefBundle img_and_two =
      cli::parse_refs({parse::utf8_from_path(f.img2), parse::utf8_from_path(f.vid1), parse::utf8_from_path(f.vid2)});
  const cli::RefBundle three_png =
      cli::parse_refs({parse::utf8_from_path(f.img1), parse::utf8_from_path(f.img2), parse::utf8_from_path(f.img3)});

  cuda::refresh_host_memory();
  const admission::Account base = ram_account();

  std::barrier sync_round(k_threads);
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string err_msg;
  auto record_err = [&](const std::string& msg) {
    failed.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (err_msg.empty()) err_msg = msg;
  };

  {
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      workers.emplace_back([&, t] {
        for (int round = 0; round < 3; ++round) {
          sync_round.arrive_and_wait();
          const bool expect_fail = (t == 4 || t == 5);
          try {
            serve::DecodedRefs<cli::LoadedRefs> loaded;
            if (t == 0 || t == 1) loaded = cli::load_request_refs(two_mp4, 0, 24.0);
            else if (t == 2 || t == 3) loaded = cli::load_request_refs(img_and_up, 0, 24.0);
            else if (t == 4) loaded = cli::load_request_refs(bad_img, 0, 24.0);
            else if (t == 5) loaded = cli::load_request_refs(bad_vid, 0, 24.0);
            else loaded = cli::load_request_refs(img_and_two, 0, 24.0);
            if (expect_fail) record_err("failing ref combo unexpectedly succeeded on thread " + std::to_string(t));
            if (!loaded.is_backed()) record_err("successful thread missing backed ref_grant");
          } catch (const cli::BadRequest&) {
            if (!expect_fail) record_err("unexpected BadRequest on thread " + std::to_string(t));
          } catch (const std::exception& ex) {
            record_err(std::string("unexpected exception on thread ") + std::to_string(t) + ": " + ex.what());
          }
          sync_round.arrive_and_wait();
        }
      });
    }
    for (std::thread& w : workers) w.join();
  }
  require(!failed.load(), "8-thread serve ref stress failed: " + err_msg);
  const admission::Account after_mixed = ram_account();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy after mixed 8-thread stress");
  require(after_mixed.owned_bytes == base.owned_bytes && after_mixed.pending_bytes == 0,
          "ledger clean after mixed 8-thread stress");

  cuda::refresh_host_memory();
  const os::HostCapacity cap = os::host_capacity();
  const auto cg_lim = cuda::memory_ledger().inspect({admission::ResourceKind::cgroup, 0});
  const std::size_t strict_floor = cap.memory.total_bytes;
  require(strict_floor > 0, "host total_bytes must be positive");

  constexpr std::size_t k_balloon_bytes = std::size_t(1) << 20;
  admission::Ledger::Grant balloon = cuda::reserve_host_ram(k_balloon_bytes);
  std::vector<admission::Ledger::Ceiling> ceilings = {
      {{admission::ResourceKind::ram, 0}, strict_floor, std::nullopt},
      {{admission::ResourceKind::commit, 0}, strict_floor, std::nullopt},
  };
  if (cg_lim) ceilings.push_back({{admission::ResourceKind::cgroup, 0}, strict_floor, std::nullopt});
  const admission::Ledger::Budget floor_guard(cuda::memory_ledger(), std::move(ceilings));

  std::barrier phys_barrier(k_threads);
  std::atomic<int> phys_ok{0}, phys_rejected{0};
  {
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      workers.emplace_back([&] {
        phys_barrier.arrive_and_wait();
        try {
          serve::DecodedRefs<cli::LoadedRefs> loaded = cli::load_request_refs(three_png, 0, 24.0);
          phys_ok.fetch_add(1, std::memory_order_relaxed);
        } catch (const cli::BadRequest&) {
          phys_rejected.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& ex) {
          record_err(std::string("tight physical RAM threw non-BadRequest: ") + ex.what());
        }
        phys_barrier.arrive_and_wait();
      });
    }
    for (std::thread& w : workers) w.join();
  }
  require(!failed.load(), "tight physical RAM stress failed: " + err_msg);
  require(phys_ok.load() == 0 && phys_rejected.load() == k_threads,
          "all 8 concurrent ref loads must reject under exhausted physical headroom with --ram-budget unset");
  const admission::Account during_balloon = ram_account();
  require(during_balloon.owned_bytes == base.owned_bytes && during_balloon.pending_bytes == k_balloon_bytes &&
              during_balloon.returned_bytes == 0,
          "rejected tight physical RAM loads must leave zero phantom returned_bytes");
  balloon = {};
  const admission::Account final_acc = ram_account();
  require(cuda::memory_ledger().snapshot().healthy && final_acc.owned_bytes == base.owned_bytes &&
              final_acc.pending_bytes == 0,
          "ledger completely clean after tight physical RAM stress");
}

}  // namespace

int main() {
  const TempDir fixtures_dir("tela_mr_media_fixtures");
  const MediaFixtures fixtures = make_media_fixtures(fixtures_dir.path());
  test_serve_ref_ledger_gate_matrix(fixtures);
  test_serve_ref_ledger_tsan_stress(fixtures);
  test_multirequest_media_matrix_100x();
  return 0;
}
