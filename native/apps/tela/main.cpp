#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "doctor.h"
#include "tela/engine.h"
#include "tela/version.h"
#include "preview.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  tela::os::init_console_utf8();
  tela::cli::install_cli_signal_handlers();
  if (tela::os::env_var("TELA_RAM_BUDGET").empty()) {
    if (const std::string legacy = tela::os::env_var("H3_HOST_RAM_MB"); !legacy.empty()) {
      char* end = nullptr;
      const long long mb = std::strtoll(legacy.c_str(), &end, 10);
      if (end != legacy.c_str() && *end == '\0' && mb > 0)
        tela::os::set_env("TELA_RAM_BUDGET", (std::to_string(mb) + "mb").c_str());
    }
  }
  if (tela::os::env_var("TELA_HOST_PIN_LIMIT_MB").empty()) {
    if (const std::string legacy = tela::os::env_var("H3_HOST_PIN_LIMIT_MB"); !legacy.empty())
      tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", legacy.c_str());
  }
  try {
    const std::vector<std::string> args = tela::os::command_line_args(argc, argv);
    std::size_t cmd_i = 1;
    while (cmd_i < args.size()) {
      const std::string_view a = args[cmd_i];
      if (a == "--offline") { tela::fetch::set_offline(true); ++cmd_i; continue; }
      if (a.starts_with("--offline=")) {
        tela::fetch::set_offline(tela::parse::toggle("offline", a.substr(10)));
        ++cmd_i;
        continue;
      }
      break;
    }
    if (cmd_i >= args.size())
      tela::cli::usage("the command is `render`, `decode`, `refmod`, `serve`, `doctor`, `quantize`, or `pull`");
    const std::string& cmd = args[cmd_i];
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u)\n", TELA_VERSION, tela_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), tela::cli::usage_text().c_str());
      return 0;
    }
    const std::vector<std::string> rest(args.begin() + static_cast<std::ptrdiff_t>(cmd_i + 1), args.end());
    if (cmd == "render") return tela::cli::render::run(rest);
    if (cmd == "decode") return tela::cli::decode::run(rest);
    if (cmd == "refmod") return tela::cli::refmod::run(rest);
    if (cmd == "serve") return tela::cli::http::run(rest);
    if (cmd == "doctor") return tela::cli::doctor::run(rest);
    if (cmd == "quantize") return tela::cli::quantize::run(rest);
    if (cmd == "pull") return tela::cli::pull::run(rest);
    tela::cli::usage("the command is `render`, `decode`, `refmod`, `serve`, `doctor`, `quantize`, or `pull`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}
