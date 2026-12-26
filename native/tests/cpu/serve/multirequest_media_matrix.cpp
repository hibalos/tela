#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "render_spec.h"
#include "serve.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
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
using check::require;
using check::TempDir;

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

  std::mutex render_mu;
  std::mutex st_mu;
  std::condition_variable st_cv;
  bool hold_video = false;
  bool in_render = false;
  bool overlapped_free = false;
  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};

  cli::RenderBackend backend;
  backend.default_model = "h3-matrix";
  backend.work_dir = work_dir;
  backend.start_free = true;
  backend.idle_unload_ms = 40;
  backend.vram_mb = [&] {
    return std::pair<std::uint64_t, std::uint64_t>{free_calls.load() > 0 ? 14000 : 10000, 16384};
  };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> rlk(render_mu);
    std::lock_guard<std::mutex> lk(st_mu);
    if (in_render) overlapped_free = true;
    free_calls.fetch_add(1, std::memory_order_relaxed);
    st_cv.notify_all();
    return std::pair<std::uint64_t, std::uint64_t>{16384, 16384};
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& progress) -> cli::RenderResult {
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
    if (progress) {
      progress(25);
      progress(75);
    }
    write_bytes(spec.out, spec.frames > 1 ? "MP4_PAYLOAD" : make_rgba_png(8, 8, 255));
    return cli::RenderResult{spec.out, 0.2, 0.1, 0.05, 0.0, 0.0, 0.05, 0.01, 0.0, false,
                             spec.frames > 0 ? spec.frames : 1, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 32);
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
    httplib::Client warmup("127.0.0.1", port);
    warmup.set_read_timeout(5, 0);
    warmup.set_connection_timeout(5, 0);
    const auto h = warmup.Get("/health");
    require(h && h->status == 200, "warmup /health must return 200");
  }

  constexpr int k_threads = 4;
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      httplib::Client cli("127.0.0.1", port);
      cli.set_read_timeout(15, 0);
      cli.set_connection_timeout(5, 0);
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
          const auto res = cli.Post("/v1/images/generations", body, "application/json");
          if (!res || (res->status != 200 && res->status != 400)) {
            record_fail("img gen unexpected status on iter " + std::to_string(iter));
            return;
          }
          ok_json.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == 1) {
          const httplib::UploadFormDataItems items = {
              {"prompt", "matrix_edit_" + std::to_string(iter), "", ""},
              {"size", "64x64", "", ""},
              {"response_format", "b64_json", "", ""},
              {"image", rgba_pngs[idx], "in.png", "image/png"},
              {"mask", mask_pngs[idx], "mask.png", "image/png"},
          };
          const auto res = cli.Post("/v1/images/edits", items);
          if (!res || res->status != 200) {
            record_fail("multipart RGBA+mask edit failed on iter " + std::to_string(iter) +
                        " status=" + std::to_string(res ? res->status : -1));
            return;
          }
          ok_multipart.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == 2) {
          const std::string body = nlohmann::json{
              {"prompt", "matrix_vid_" + std::to_string(iter)},
              {"frames", 8},
              {"size", "64x64"},
          }.dump();
          const auto post = cli.Post("/v1/videos", body, "application/json");
          if (!post || post->status != 202) {
            record_fail("video submit failed on iter " + std::to_string(iter));
            return;
          }
          const std::string job_id = nlohmann::json::parse(post->body)["id"].get<std::string>();
          std::string status;
          for (int poll = 0; poll < 2500; ++poll) {
            const auto st = cli.Get(("/v1/videos/" + job_id).c_str());
            if (!st || st->status != 200) break;
            status = nlohmann::json::parse(st->body)["status"].get<std::string>();
            if (status == "completed" || status == "failed") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          if (status != "completed") {
            record_fail("video job did not complete on iter " + std::to_string(iter) + " (status=" + status + ")");
            return;
          }
          const auto content = cli.Get(("/v1/videos/" + job_id + "/content").c_str());
          if (!content || content->status != 200 || content->body != "MP4_PAYLOAD") {
            record_fail("video content mismatch on iter " + std::to_string(iter));
            return;
          }
          (void)cli.Delete(("/v1/videos/" + job_id).c_str());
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
          const auto post = cli.Post("/v1/videos", body, "application/json");
          if (post && post->status == 202) {
            const std::string job_id = nlohmann::json::parse(post->body)["id"].get<std::string>();
            std::thread sse_reader([&, job_id] {
              httplib::Client scli("127.0.0.1", port);
              scli.set_read_timeout(2, 0);
              (void)scli.Get(("/v1/videos/" + job_id + "/events").c_str(),
                             [](const char*, std::size_t) { return false; });
            });
            (void)cli.Delete(("/v1/videos/" + job_id).c_str());
            if (sse_reader.joinable()) sse_reader.join();
            ok_cancel.fetch_add(1, std::memory_order_relaxed);
          }
          {
            std::lock_guard<std::mutex> lk(st_mu);
            hold_video = false;
            st_cv.notify_all();
          }
        } else {
          const auto fr = cli.Post("/free", "{}", "application/json");
          if (!fr || fr->status != 200) {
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
    httplib::Client cli("127.0.0.1", port);
    const auto post = cli.Post("/v1/images/generations", R"({"prompt":"idle_probe","size":"64x64","response_format":"b64_json"})",
                               "application/json");
    require(post && post->status == 200, "post-matrix render reloads cleanly");
  }
  {
    std::unique_lock<std::mutex> lk(st_mu);
    const bool unloaded = st_cv.wait_for(lk, std::chrono::seconds(10), [&] {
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

}  // namespace

int main() {
  test_multirequest_media_matrix_100x();
  return 0;
}
