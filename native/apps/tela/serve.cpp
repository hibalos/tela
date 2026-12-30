#include "serve.h"

#include "cli.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/scope_guard.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve_cuda.h"
#include "tela/engine.h"
#include "tela/version.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

std::string strip_ansi_escapes(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size() &&
             !(static_cast<unsigned char>(s[i]) >= '@' && static_cast<unsigned char>(s[i]) <= '~')) {
        ++i;
      }
      if (i < s.size()) ++i;
      continue;
    }
    out.push_back(s[i++]);
  }
  return out;
}

}  // namespace

bool has_header_crlf(std::string_view value) noexcept { return serve::auth::has_crlf(value); }

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
  if (addr.empty()) usage("--listen requires <host:port>");
  std::string host;
  std::string_view port_sv;
  if (addr.front() == '[') {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 2 > addr.size() || addr[close + 1] != ':') {
      usage("--listen IPv6 address must be [host]:port");
    }
    host = std::string(addr.substr(1, close - 1));
    port_sv = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) usage("--listen requires <host:port>");
    host = std::string(addr.substr(0, colon));
    port_sv = addr.substr(colon + 1);
  }
  if (host.empty()) host = "0.0.0.0";
  int port = 0;
  if (!read_integer(port_sv, port) || port < 0 || port > 65535) {
    usage("--listen port must be in 0..65535");
  }
  return {std::move(host), port};
}

std::string help_text() {
  return
      "usage: tela serve [options] [--<engine-opt> <value> ...]\n"
      "\n"
      "Network & Auth:\n"
      "  --listen <host:port>          Bind address (default: 127.0.0.1:8765, env: TELA_LISTEN)\n"
      "  --port <1..65535>             Override listen port\n"
      "  --api-key <key>               Require API key on /v1/*, /free, /render (env: TELA_API_KEY)\n"
      "  --api-key-file <path>         Read API key from file (mutually exclusive with --api-key)\n"
      "  --cors-origin <origin>        Enable CORS headers for origin (env: TELA_CORS_ORIGIN)\n"
      "\n"
      "Concurrency & Limits:\n"
      "  --max-connections <N>         Maximum concurrent TCP connections (default: 1024)\n"
      "  --reactor-shards <N>          Event-loop reactor shard count (default: 0 = auto, uncapped)\n"
      "  --parse-threads <N>           Async request parse/dispatch worker threads (default: 0 = auto, uncapped)\n"
      "  --io-threads <N>              Non-blocking file stream & unlink I/O threads (default: 0 = auto, uncapped)\n"
      "  --drain-timeout-s <S>         Graceful shutdown drain timeout in seconds (default: 30)\n"
      "  --max-body-mb <MB>            Maximum HTTP request body size in MiB (default: 256)\n"
      "  --max-queue <N>               Maximum queued/retained video jobs (default: 64)\n"
      "\n"
      "Storage & Jobs:\n"
      "  --work-dir <dir>              Working directory for uploads/artifacts (env: TELA_WORK_DIR)\n"
      "  --job-ttl-s <S>               Completed job retention TTL in seconds (alias: --job-ttl, default: 3600)\n"
      "  --max-work-mb <MB>            Disk quota for work directory in MiB (0 = unlimited)\n"
      "\n"
      "Model & VRAM:\n"
      "  --device <N>                  CUDA device index (default: 0)\n"
      "  --models <dir>                Primary models root directory (env: TELA_MODELS)\n"
      "  --checkpoint <file>           Default diffusion checkpoint\n"
      "  --preset <name|path>          Default preset file\n"
      "  --start-free                  Defer weight loading until first render request\n"
      "  --idle-unload-seconds <S>     Unload VRAM after S idle seconds (0 = disabled)\n"
      "  --preload-codecs [on|off]     Keep auxiliary codecs resident in host RAM\n"
      "  --no-preload-codecs           Disable auxiliary codec host preloading\n"
      "  --strict-fastpath [on|off]    Fail closed on degraded fastpath fallbacks\n"
      "  --offline [on|off]            Disable startup network downloads (HTTP requests are always offline)\n"
      "  --crf / --pix-fmt / --video-codec / --video-preset\n"
      "                                Default MP4 encoding options\n"
      "\n"
      "Logging & Compat:\n"
      "  --log-format <text|json>      Log output format (default: text)\n"
      "  --allow-local-paths           Allow local filesystem media paths on HTTP endpoints\n"
      "  --allow-legacy-render         Enable deprecated POST /render endpoint\n";
}

void print_serve_help() {
  std::printf("sfumato tela %s (abi v%u)\n%s", TELA_VERSION, tela_abi_version(),
              help_text().c_str());
}

std::unique_ptr<ScopedLogSink> install_serve_log_sink(std::string_view log_format) {
  if (log_format != "json") return nullptr;
  return std::make_unique<ScopedLogSink>(
      [](LogLevel level, std::string_view tag, std::string_view message) {
        const char* lvl =
            level == LogLevel::warn ? "warn" : (level == LogLevel::notice ? "notice" : "info");
        const std::string line =
            nlohmann::json{{"ts", unix_now()},
                           {"level", lvl},
                           {"tag", tag},
                           {"msg", strip_ansi_escapes(message)}}
                .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
            "\n";
        write_stderr_locked(line);
      });
}

ServeConfig parse_serve_args(const std::vector<std::string>& args) {
  ServeConfig cfg;
  cfg.cors_origin = os::env_var("TELA_CORS_ORIGIN");
  if (const std::string wd = os::env_var("TELA_WORK_DIR"); !wd.empty()) {
    cfg.work_dir = parse::path_from_utf8(wd);
  }
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) {
    std::tie(cfg.host, cfg.port) = parse_listen_addr(ls);
  }

  VideoEncodeFlags video_flags;
  bool has_api_key = false;
  bool has_api_key_file = false;
  std::string raw_api_key;
  std::string api_key_file;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") {
      std::tie(cfg.host, cfg.port) = parse_listen_addr(cur.need(key, eq));
    } else if (key == "device") {
      const std::string v = cur.need(key, eq);
      cfg.device = parse_flag_int<int>(key, v);
      cfg.engine_options.push_back("device=" + v);
    } else if (key == "api-key") {
      has_api_key = true;
      raw_api_key = cur.need(key, eq);
    } else if (key == "api-key-file") {
      has_api_key_file = true;
      api_key_file = cur.need(key, eq);
    } else if (key == "cors-origin") {
      cfg.cors_origin = cur.need(key, eq);
      if (has_header_crlf(cfg.cors_origin)) usage("--cors-origin must not contain CR or LF");
    } else if (key == "work-dir") {
      cfg.work_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "job-ttl-s" || key == "job-ttl") {
      cfg.job_ttl_s = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.job_ttl_s < 0) usage("--job-ttl-s must be 0 or more");
    } else if (key == "max-work-mb") {
      cfg.max_work_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq));
    } else if (key == "max-body-mb") {
      cfg.max_body_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq));
      if (cfg.max_body_mb == 0) usage("--max-body-mb must be positive");
    } else if (key == "max-queue") {
      cfg.max_video_jobs = parse_flag_int<std::size_t>(key, cur.need(key, eq));
      if (cfg.max_video_jobs == 0) usage("--max-queue must be positive");
    } else if (key == "max-connections") {
      cfg.max_connections = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.max_connections <= 0) usage("--max-connections must be positive");
    } else if (key == "reactor-shards") {
      cfg.reactor_shards = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.reactor_shards < 0) usage("--reactor-shards must be 0 or more");
    } else if (key == "parse-threads") {
      cfg.parse_threads = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.parse_threads < 0) usage("--parse-threads must be 0 or more");
    } else if (key == "io-threads") {
      cfg.io_threads = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.io_threads < 0) usage("--io-threads must be 0 or more");
    } else if (key == "drain-timeout-s") {
      cfg.drain_timeout_s = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.drain_timeout_s < 0) usage("--drain-timeout-s must be 0 or more");
    } else if (key == "log-format") {
      cfg.log_format = ascii_lower(cur.need(key, eq));
      if (cfg.log_format != "text" && cfg.log_format != "json") {
        usage("--log-format must be text or json");
      }
    } else if (key == "allow-local-paths") {
      cfg.allow_local_paths = eq ? parse::toggle(key, *eq) : true;
    } else if (key == "allow-legacy-render") {
      cfg.allow_legacy_render = eq ? parse::toggle(key, *eq) : true;
    } else if (key == "start-free") {
      cfg.start_free = eq ? parse::toggle(key, *eq) : true;
    } else if (key == "idle-unload-seconds") {
      cfg.idle_unload_seconds = parse_flag_int<int>(key, cur.need(key, eq));
      constexpr int k_max_idle_unload_s = 86400 * 365;
      if (cfg.idle_unload_seconds < 0 || cfg.idle_unload_seconds > k_max_idle_unload_s) {
        usage("--idle-unload-seconds must be in 0.." + std::to_string(k_max_idle_unload_s));
      }
    } else if (key == "no-preload-codecs") {
      if (eq) usage("--no-preload-codecs does not take a value");
      cfg.engine_options.emplace_back("preload-codecs=off");
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, video_flags)) {
      push_engine_opt(cfg.engine_options, key, cur.opt(eq));
    }
  }
  cfg.api_key = serve::auth::resolve_key(has_api_key, raw_api_key, has_api_key_file, api_key_file,
                                         os::env_var("TELA_API_KEY"));
  resolve_video_encode(cfg.video_encode, video_flags);
  return cfg;
}

void run_with_loader(serve::Server& server, seppia::os::SignalWaiter& signals,
                     std::function<void()> load_weights, std::int64_t drain_timeout_s) {
  std::exception_ptr load_error;
  std::atomic<bool> load_failed{false};
  std::thread loader;
  if (load_weights) {
    loader = std::thread([&, fn = std::move(load_weights)] {
      try {
        fn();
      } catch (...) {
        load_error = std::current_exception();
        load_failed.store(true, std::memory_order_release);
        signals.trigger();
      }
    });
  }
  const ScopeGuard cleanup{[&] {
    signals.trigger();
    server.stop();
    if (loader.joinable()) loader.join();
  }};

  while (!signals.is_signaled()) {
    if (signals.wait(250)) break;
  }

  (void)server.start_drain();
  if (drain_timeout_s > 0 && !load_failed.load(std::memory_order_acquire)) {
    (void)server.wait_drain(std::chrono::seconds(drain_timeout_s));
  }
  server.stop();
  if (loader.joinable()) loader.join();

  if (load_error) std::rethrow_exception(load_error);
}

int serve(const ServeConfig& cfg) {
  const auto start_tp = std::chrono::steady_clock::now();
  const auto log_sink = install_serve_log_sink(cfg.log_format);
  seppia::os::SignalWaiter signals;

  CudaServeRuntime runtime(cfg);
  serve::ServerOptions opts;
  opts.host = cfg.host;
  opts.port = cfg.port;
  opts.work_dir = cfg.work_dir;
  opts.api_key = cfg.api_key;
  opts.cors_origin = cfg.cors_origin;
  opts.log_format = cfg.log_format;
  opts.max_body_mb = cfg.max_body_mb;
  opts.max_video_jobs = cfg.max_video_jobs;
  opts.max_image_artifacts = cfg.max_image_artifacts;
  opts.job_ttl_s = cfg.job_ttl_s;
  opts.max_work_mb = cfg.max_work_mb;
  opts.allow_local_paths = cfg.allow_local_paths;
  opts.allow_legacy_render = cfg.allow_legacy_render;
  opts.start_free = cfg.start_free;
  opts.initially_ready = cfg.start_free;
  opts.idle_unload_s = cfg.idle_unload_seconds;
  opts.max_connections = cfg.max_connections;
  opts.reactor_shards = cfg.reactor_shards;
  opts.parse_threads = cfg.parse_threads;
  opts.io_threads = cfg.io_threads;
  opts.drain_timeout_s = cfg.drain_timeout_s;

  const serve::ResolvedThreadCounts tc = serve::resolve_thread_counts(opts);
  serve::Server server(runtime.make_backend(), std::move(opts));
  server.start();

  const std::string host_port = seppia::os::format_http_host_port(server.host(), server.port());
  const std::string bound_url = "http://" + host_port;
  const std::string auth_mode = cfg.api_key.empty() ? "none" : "api-key";
  const std::string residency_mode =
      cfg.start_free
          ? (cfg.idle_unload_seconds > 0
                 ? std::format("start-free(idle={}s)", cfg.idle_unload_seconds)
                 : std::string("start-free"))
          : (cfg.idle_unload_seconds > 0
                 ? std::format("eager(idle={}s)", cfg.idle_unload_seconds)
                 : std::string("eager"));

  log("serve", std::format("listening on {} (url={} gpu={} shards={} parse={} io={} auth={} residency={} work_dir={})",
                           host_port, bound_url, runtime.gpu_name(), tc.reactor_shards, tc.parse_threads,
                           tc.io_threads, auth_mode, residency_mode, parse::utf8_from_path(server.work_dir())));
  if (cfg.api_key.empty() && !serve::auth::is_loopback_host(server.host())) {
    warn("serve", std::format("listening on {} with no --api-key: anyone able to reach this port can submit renders",
                              server.host()));
  } else if (!cfg.api_key.empty()) {
    log("serve", "API key required on /v1/* routes");
  }

  const ScopeGuard close_engine{[&] { runtime.close_engine(); }};
  std::function<void()> loader_fn;
  if (!cfg.start_free) {
    loader_fn = [&] { runtime.load_startup_weights(server, start_tp); };
  }
  run_with_loader(server, signals, std::move(loader_fn), cfg.drain_timeout_s);
  log("serve", std::format("shutdown complete (renders={})",
                           static_cast<unsigned long long>(server.metrics().renders_total())));
  return 0;
}

namespace http {

int run(const std::vector<std::string>& args) {
  if (!args.empty() && (args[0] == "--help" || args[0] == "-h")) {
    print_serve_help();
    return 0;
  }
  return serve(parse_serve_args(args));
}

}  // namespace http

}  // namespace tela::cli
