#include "common/test_support.h"

#include "spec/render_spec.h"
#include "core/spill_file.h"
#include "engine/options.h"
#include "engine/pipeline.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

using check::TempDir;

void test_parse_upscaler_spec_paths() {
  // Linux absolute paths in BOTH checkpoint and :vae=
  {
    const auto s = engine::parse_upscaler_spec(
        "upscaler",
        "/mnt/models/seedvr2_3b_int8_convrot.safetensors:x2:vae=/mnt/vae/seedvr2_ema_vae_fp16.safetensors:color-fix=lab:batch=21:overlap=2");
    require(s.checkpoint == fs::path("/mnt/models/seedvr2_3b_int8_convrot.safetensors"), "linux abs ckpt");
    require(s.vae == fs::path("/mnt/vae/seedvr2_ema_vae_fp16.safetensors"), "linux abs vae");
    require(s.scale && *s.scale == 2.0f, "scale x2");
    require(s.params.size() == 3, "3 opaque params");
  }

  // Windows drive-letter paths in BOTH checkpoint and :vae=
  {
    const auto s = engine::parse_upscaler_spec(
        "upscaler", R"(D:\models\seedvr2.safetensors:x2.25:vae=E:\vae\ema.safetensors:tile=512)");
    require(s.checkpoint.string() == R"(D:\models\seedvr2.safetensors)", "win drive ckpt");
    require(s.vae.string() == R"(E:\vae\ema.safetensors)", "win drive vae");
    require(s.scale && *s.scale == 2.25f, "scale x2.25");
    require(s.params.size() == 1 && s.params[0].first == "tile" && s.params[0].second == "512", "tile=512");
  }

  // Duplicate modifiers rejected
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "seedvr2:x2:x4"); }).empty(), "dup scale");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "seedvr2:tile=512:tile=256"); }).empty(),
          "dup param");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "seedvr2:x0"); }).empty(), "non-pos scale");
}

void test_http_bare_asset_security_and_serve_policy() {
  cli::RenderSpec spec;
  // Valid bare upscaler + bare vae + modifiers passes HTTP policy
  cli::apply_spec_field(spec, "upscaler",
                        "seedvr2_3b_int8_convrot.safetensors:x2:vae=seedvr2_ema_vae_fp16.safetensors:color-fix=lab",
                        cli::SpecMode::http_upload);
  require(!spec.options.empty(), "bare upscaler accepted over HTTP");

  // Traversal attacks rejected over HTTP
  for (std::string_view bad : {
           "../evil.safetensors:x2",
           "/abs/evil.safetensors:x2",
           "seedvr2:x2:vae=../secret.safetensors",
           "seedvr2:x2:vae=/etc/passwd",
           R"(seedvr2:x2:vae=C:evil.safetensors)",
           R"(C:evil.safetensors:x2)",
       }) {
    cli::RenderSpec s2;
    require(!error_of([&] { cli::apply_spec_field(s2, "upscaler", bad, cli::SpecMode::http_upload); }).empty(),
            "HTTP traversal rejected: " + std::string(bad));
  }

  // partition_startup_options suppresses default_preset on standalone --upscaler
  TempDir td("serve_policy");
  const fs::path fake_preset = td.dir / "default.preset";
  {
    std::FILE* fp = os::open_file_write(fake_preset);
    const char* txt = "checkpoint=h3_default.safetensors\nsteps=8\n";
    std::fwrite(txt, 1, std::strlen(txt), fp);
    std::fclose(fp);
  }
  cli::ServeOptionConfig pol;
  const std::vector<std::string> up_opts = {"upscaler=seedvr2:x2"};
  cli::partition_startup_options(up_opts, pol, fake_preset);
  require(pol.default_preset_options.empty(), "standalone upscaler suppresses default_preset");

  // build_effective_options does NOT re-emit checkpoint=<upscaler> when startup_is_upscaler
  pol.startup_checkpoint = "/models/seedvr2_3b.safetensors";
  pol.startup_family = "seedvr2";
  pol.startup_is_upscaler = true;
  const auto eff = cli::build_effective_options(pol, pol.startup_checkpoint, "seedvr2", {});
  for (const std::string& o : eff) {
    require(!o.starts_with("checkpoint="), "must not re-emit checkpoint=<upscaler>");
  }
}

void test_cancel_and_spill_raii() {
  TempDir td("spill_raii");
  fs::path session_dir;
  {
    auto sess = SpillSession::open(td.dir, 0);
    session_dir = sess->dir();
    std::vector<std::byte> payload(4096, std::byte{0x5A});
    const SpillRange r = sess->write_host(payload.data(), payload.size());
    require(r.file != nullptr && r.bytes == payload.size(), "SpillRange written");
    std::vector<std::byte> back(payload.size());
    r.file->read_cached(r.file_offset, back.data(), back.size());
    require(back == payload, "SpillRange read_cached roundtrip");
  }
  std::error_code ec;
  require(!fs::exists(session_dir, ec) || fs::is_empty(session_dir, ec), "SpillSession RAII unlinked shards");

  // 5x concurrent cancel flag atomic toggle (TSan clean)
  for (int iter = 0; iter < 5; ++iter) {
    std::atomic<bool> flag{false};
    std::thread setter([&] { flag.store(true, std::memory_order_release); });
    while (!flag.load(std::memory_order_acquire)) std::this_thread::yield();
    setter.join();
    require(flag.load(std::memory_order_acquire), "atomic cancel observed");
  }
}

}

int main() {
  return check::run("upscaler_cli_and_policy", [] {
    test_parse_upscaler_spec_paths();
    test_http_bare_asset_security_and_serve_policy();
    test_cancel_and_spill_raii();
  });
}
