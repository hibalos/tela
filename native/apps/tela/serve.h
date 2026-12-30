#pragma once

#include "core/log.h"
#include "engine/media.h"
#include "spec/render_spec.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::os {
class SignalWaiter;
}

namespace tela::serve {
class Server;
}

namespace tela::cli {

inline constexpr std::size_t k_max_video_jobs = 64;
inline constexpr std::size_t k_max_image_artifacts = 32;
inline constexpr int k_default_video_fps = 24;
inline constexpr int k_default_video_seconds = 4;
inline constexpr std::string_view k_default_video_size = "720x1280";

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 8765;
  int device = 0;
  std::string api_key;
  std::string cors_origin;
  std::filesystem::path work_dir;
  std::string log_format = "text";
  int job_ttl_s = 3600;
  std::size_t max_work_mb = 0;
  std::size_t max_body_mb = 256;
  std::size_t max_video_jobs = k_max_video_jobs;
  std::size_t max_image_artifacts = k_max_image_artifacts;
  int max_connections = 1024;
  int reactor_shards = 0;
  int parse_threads = 0;
  int io_threads = 0;
  int drain_timeout_s = 30;
  bool allow_local_paths = false;
  bool allow_legacy_render = false;
  bool start_free = false;
  int idle_unload_seconds = 0;
  std::vector<std::string> engine_options;
  engine::VideoEncodeOptions video_encode{};
};

bool has_header_crlf(std::string_view value) noexcept;
std::pair<std::string, int> parse_listen_addr(std::string_view addr);
ServeConfig parse_serve_args(const std::vector<std::string>& args);
std::string help_text();
void print_serve_help();
std::unique_ptr<ScopedLogSink> install_serve_log_sink(std::string_view log_format);
void run_with_loader(serve::Server& server, seppia::os::SignalWaiter& signals,
                     std::function<void()> load_weights, std::int64_t drain_timeout_s);
int serve(const ServeConfig& cfg);

}  // namespace tela::cli
