#ifndef _WIN32
#include <unistd.h>
#endif

#include <regex>
#include <string>

#include "common/test_support.h"
#include "engine/banner.h"
#include "tela/engine.h"
#include "tela/version.h"

namespace {

using check::require;
using namespace tela::engine;

constexpr std::size_t gib = 1024ull * 1024 * 1024;
constexpr std::size_t text_column = 15;  // 2 margin + 10 Bayer square + 3 gap

Banner short_banner() {
  Banner b;
  b.model = "Singularity v1.3 INT8";
  b.ready_s = 7.9;
  b.gpu = "RTX 3090";
  b.profile = tela::gpu::pick({.cc = 86, .sms = 82}, {});
  b.power_limit_w = 300;
  b.loras = {{"loras/pika_h3_flex.safetensors", 1.0f}, {"loras/realism slider.safetensors", 1.5f}};
  b.attention = {.variant = tela::plan::Variant::spark, .topk = 0.2f};
  b.dense_steps = 2;
  b.weights_bytes = std::size_t(19.5 * gib);
  b.arena_bytes = std::size_t(2.1 * gib);
  b.peak_bytes = 22 * gib;
  b.vram_bytes = 24 * gib;
  return b;
}

Banner long_banner() {
  Banner b = short_banner();
  b.gpu = "NVIDIA H100 80GB HBM3";
  b.profile = tela::gpu::pick({.cc = 90, .sms = 132, .has_fp8 = true},
                            {.dense = tela::attn::Path::mma_int8_f16, .residency = tela::gpu::Residency::park});
  b.power_limit_w.reset();
  b.loras = {};
  b.attention = {.variant = tela::plan::Variant::dense, .reuse_blocks = 30};
  b.peak_bytes = 100 * gib;
  b.vram_bytes = 128 * gib;
  return b;
}

std::vector<std::string> lines_of(const std::string& text) {
  std::vector<std::string> lines;
  for (std::size_t from = 0, to; from <= text.size(); from = to + 1) {
    to = text.find('\n', from);
    if (to == std::string::npos) to = text.size();
    lines.push_back(text.substr(from, to - from));
  }
  return lines;
}

std::string strip_ansi(const std::string& text) {
  return std::regex_replace(text, std::regex("\x1b\\[[0-9;]*m"), "");
}

void check_fixed_text() {
  const std::string expected =
      "  . : = +###   sfumato - tela v" TELA_VERSION "  ready in 7.9 s\n"
      "   : = +####   gpu        RTX 3090 (sm_86, 24.0 GiB) | int8.base.mma_int8.mma_int8 | 300 W\n"
      "  . : = +###   weights    Singularity v1.3 INT8 | 19.5 GiB resident\n"
      "   : = +####   LoRAs      pika_h3_flex 1.0 fold | realism slider 1.5 fold\n"
      "  . : = +###   attention  Spark fidelity | top-k 20 % | 2 dense steps\n"
      "               memory     22.0 GiB of 24.0 GiB in use | arena 2.1 GiB\n"
      "               license    BUSL-1.1 (free < $1M) | enterprise@scrapegraphai.com";
  const std::string got = banner(short_banner());
  require(got == expected, "plain ASCII banner text differs, got:\n" + got);
  for (unsigned char c : got) {
    require(c < 128, "plain non-TTY banner must be 7-bit ASCII");
  }

  RenderLine r{"crush", 3.0, 0.92, 61.2, 48.1, 4.0, 6.3, 13100.0};
  const std::string line = "render \xc2\xb7 crush \xc2\xb7 3.0 s at 0.92 MP \xc2\xb7 61.2 s (DiT 48.1 \xc2\xb7 encode 4.0 \xc2\xb7 decode 6.3 \xc2\xb7 other 2.8) \xc2\xb7 "
                           "13.1 kJ \xc2\xb7 20.4 s per output second";
  require(render_line(r) == line, "render line differs, got:\n" + render_line(r));

  RenderLine dit_only{"crush", 3.0, 0.92, 61.2, 48.1, std::nullopt, std::nullopt, std::nullopt};
  require(render_line(dit_only) == "render \xc2\xb7 crush \xc2\xb7 3.0 s at 0.92 MP \xc2\xb7 61.2 s (DiT 48.1 \xc2\xb7 other 13.1) \xc2\xb7 20.4 s per output second",
          "a render line without encode, decode and joules differs, got:\n" + render_line(dit_only));

  RenderLine still{"portrait", 0.0, 1.00, 4.2, 2.5, 1.1, 0.4, std::nullopt, 1};
  require(render_line(still) == "render \xc2\xb7 portrait \xc2\xb7 still at 1.00 MP \xc2\xb7 4.2 s (DiT 2.5 \xc2\xb7 encode 1.1 \xc2\xb7 decode 0.4 \xc2\xb7 other 0.2)",
          "still-frame render line differs, got:\n" + render_line(still));
}

void check_alignment() {
  const auto a = lines_of(banner(short_banner())), b = lines_of(banner(long_banner()));
  require(a.size() == 7 && b.size() == 7, "seven rows");
  for (std::size_t i = 0; i < 7; ++i) {
    require(a[i].substr(0, text_column) == b[i].substr(0, text_column), "the mark column moves with the values, row " + std::to_string(i));
    require(a[i].size() > text_column + 1 && a[i][text_column] != ' ', "the text starts at the same column, row " + std::to_string(i));
  }
  for (const auto& rows : {a, b})
    for (std::size_t i = 1; i < 7; ++i)
      require(rows[i].compare(text_column + 9, 2, "  ") == 0 && rows[i][text_column + 11] != ' ',
              "the labelled values start at the same column, row " + std::to_string(i));
  require(b[1].ends_with("(sm_90, 128.0 GiB) untested (self-built, not verified) | int8.base.mma_int8_f16.mma_fp8"),
          "untested GPU, no power limit: " + b[1]);
  require(b[2].ends_with("Singularity v1.3 INT8 | 19.5 GiB parked"), "parked weights");
  require(b[3].ends_with("LoRAs      none"), "no LoRAs");
  require(b[4].ends_with("attention  dense | reuse blocks 0-29"), "dense attention with reuse");
  require(b[5].ends_with("100.0 GiB of 128.0 GiB in use | arena 2.1 GiB"), "long sizes");

  Banner no_img = short_banner();
  no_img.kernel_image_ok = false;
  require(banner(no_img).find(" unsupported: no kernel image in this build") != std::string::npos,
          "missing kernel image banner status");

  Banner unsup = short_banner();
  unsup.gpu = "NVIDIA A100";
  unsup.profile = tela::gpu::pick({.cc = 80, .sms = 108}, {});
  const std::string unsup_txt = banner(unsup);
  require(unsup_txt.find(" unsupported |") != std::string::npos && unsup_txt.find("untested") == std::string::npos,
          "unsupported GPU banner status: " + unsup_txt);

  Banner streamed = short_banner();
  streamed.resident_blocks = 19;
  streamed.total_blocks = 50;
  require(banner(streamed).find("streamed (19/50)") != std::string::npos, "streamed block residency");

  Banner with_auto_preset = short_banner();
  with_auto_preset.preset = "default.txt (auto)";
  const auto preset_rows = lines_of(banner(with_auto_preset));
  require(preset_rows.size() == 8 && preset_rows[2].ends_with("preset     default.txt (auto)"),
          "auto preset row rendered in banner");

  Banner with_explicit_preset = short_banner();
  with_explicit_preset.preset = "viggle-remake.txt";
  const auto exp_rows = lines_of(banner(with_explicit_preset));
  require(exp_rows.size() == 8 && exp_rows[2].ends_with("preset     viggle-remake.txt"),
          "explicit preset row rendered in banner");
}

void check_colour_monochrome_doctrine() {
  Banner coloured = short_banner();
  coloured.is_colour = true;
  const std::string text = banner(coloured), plain = banner(short_banner());
  require(plain.find('\x1b') == std::string::npos, "no colour unless asked");
  require(text.find("\x1b[38;2;89;84;80m\xc2\xb7") != std::string::npos, "smoke-600 sparse dot");
  require(text.find("\x1b[38;2;132;127;122m\xe2\x96\x91") != std::string::npos, "smoke-500 light shade");
  require(text.find("\x1b[38;2;163;157;152m\xe2\x96\x92") != std::string::npos, "smoke-400 medium shade");
  require(text.find("\x1b[38;2;200;195;189m\xe2\x96\x93") != std::string::npos, "smoke-300 dark shade");
  require(text.find("\x1b[38;2;244;239;231m\xe2\x96\x88") != std::string::npos, "bone-100 solid block");

  for (const char* cinnabar : {"238;75;43", "247;111;77", "204;54;30"}) {
    require(text.find(cinnabar) == std::string::npos, std::string("forbidden cinnabar accent in banner: ") + cinnabar);
  }
  const std::string stripped = strip_ansi(text);
  const auto rows = lines_of(stripped);
  require(rows.size() == 7, "coloured banner has 7 rows");
  require(rows[0].starts_with("  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   sfumato \xc2\xb7 tela v" TELA_VERSION "  ready in 7.9 s"),
          "row 0 Bayer square lockup mismatch: " + rows[0]);
  require(rows[1].starts_with("   \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   gpu"),
          "row 1 Bayer odd phase mismatch: " + rows[1]);
  require(rows[5].starts_with("               memory"), "row 5 blank gutter alignment: " + rows[5]);
  require(rows[6].starts_with("               license    BUSL-1.1 (free < $1M)"), "row 6 license alignment: " + rows[6]);

#ifndef _WIN32
  int pipe_fds[2];
  require(::pipe(pipe_fds) == 0, "pipe");
  require(!has_colour(pipe_fds[1]), "a pipe gets no colour");
  ::close(pipe_fds[0]);
  ::close(pipe_fds[1]);
#endif
}

}  // namespace

int main() {
  return check::run("engine_banner", [] {
    check_fixed_text();
    check_alignment();
    check_colour_monochrome_doctrine();
  });
}
