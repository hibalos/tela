#include "common/test_support.h"
#include "core/log.h"
#include "core/os.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "preview.h"

#ifdef _WIN32
#include <io.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

engine::Options parse_opts(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

std::string strip_ansi(const std::string& text) {
  return std::regex_replace(text, std::regex("\x1b\\[[0-9;?]*[A-Za-z]"), "");
}

int utf8_cols(std::string_view text) {
  int cols = 0;
  for (std::size_t i = 0; i < text.size();) {
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    if ((lead & 0xE0) == 0xC0) i += 2;
    else if ((lead & 0xF0) == 0xE0) i += 3;
    else if ((lead & 0xF8) == 0xF0) i += 4;
    else ++i;
    ++cols;
  }
  return cols;
}

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) {
      lines.push_back(text.substr(pos));
      break;
    }
    lines.push_back(text.substr(pos, nl - pos));
    pos = nl + 1;
  }
  return lines;
}

void test_preview_option_and_tty() {
  const engine::Options def{};
  require(def.preview == engine::PreviewMode::auto_, "default preview must be auto");
  require(parse_opts({"preview=on"}).preview == engine::PreviewMode::on, "preview=on");
  require(parse_opts({"preview=ON"}).preview == engine::PreviewMode::on, "preview=ON");
  require(parse_opts({"preview=1"}).preview == engine::PreviewMode::on, "preview=1");
  require(parse_opts({"preview=off"}).preview == engine::PreviewMode::off, "preview=off");
  require(parse_opts({"preview=0"}).preview == engine::PreviewMode::off, "preview=0");
  require(parse_opts({"preview=auto"}, parse_opts({"preview=on"})).preview == engine::PreviewMode::auto_, "preview=auto");

  const std::string bad = check::error_of([] { (void)parse_opts({"preview=bogus"}); });
  require(bad.find("preview") != std::string::npos, "bad preview must name option: " + bad);

  require(cli::is_preview_enabled(0, true, "xterm-256color"), "auto on TTY -> enabled");
  require(!cli::is_preview_enabled(0, false, "xterm-256color"), "auto on pipe -> disabled");
  require(!cli::is_preview_enabled(0, true, "dumb"), "auto on TERM=dumb -> disabled");
  require(cli::is_preview_enabled(1, false, "dumb"), "on forced even when piped/dumb");
  require(!cli::is_preview_enabled(2, true, "xterm-256color"), "off forced even on TTY");

#ifndef _WIN32
  int pipe_fds[2];
  require(::pipe(pipe_fds) == 0, "pipe");
  require(!cli::is_preview_enabled(0, pipe_fds[1]), "auto on real pipe fd -> disabled");
  require(cli::is_preview_enabled(1, pipe_fds[1]), "on on real pipe fd -> enabled");
  ::close(pipe_fds[0]);
  ::close(pipe_fds[1]);
#endif
}

void test_latent_to_rgb_matrix() {
  constexpr int H = 4, W = 5, HW = H * W;
  std::vector<float> z0(std::size_t(24) * HW, 0.0f);
  std::vector<std::uint8_t> rgb(std::size_t(HW) * 3, 0);

  cli::project_latent_rgb(z0.data(), H, W, rgb.data());
  for (int i = 0; i < HW; ++i) {
    require(rgb[i * 3 + 0] == 146 && rgb[i * 3 + 1] == 139 && rgb[i * 3 + 2] == 130,
            "zero latent must match rounded k_latent_to_rgb_bias");
  }

  for (int c = 0; c < 24; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const int idx = y * W + x;
        float val = std::sin(float(c * 13 + idx * 7)) * 2.2f;
        if (idx == 0) val = (c == 2) ? 8.0f : 0.0f;    // force >255 saturation
        if (idx == 1) val = (c == 2) ? -8.0f : 0.0f;   // force <0 clamping
        z0[std::size_t(c) * HW + idx] = val;
      }
    }
  }
  cli::project_latent_rgb(z0.data(), H, W, rgb.data());

  for (int idx = 0; idx < HW; ++idx) {
    for (int ch = 0; ch < 3; ++ch) {
      double acc = double(cli::k_latent_to_rgb_bias[ch]);
      for (int c = 0; c < 24; ++c) acc += double(cli::k_latent_to_rgb[ch][c]) * double(z0[std::size_t(c) * HW + idx]);
      const auto expected = static_cast<std::uint8_t>(std::clamp(acc, 0.0, 255.0) + 0.5);
      require(rgb[idx * 3 + ch] == expected, "3x24 projection mismatch at idx=" + std::to_string(idx));
    }
  }
  require(rgb[0] == 255 && rgb[1] == 255 && rgb[2] == 255, "upper saturation clamp");
  require(rgb[3] == 0 && rgb[4] == 0 && rgb[5] == 0, "lower zero clamp");
}

void test_grid_and_resize() {
  const cli::PreviewGrid portrait = cli::fit_preview_grid(46, 82, 120, 34);
  require(portrait.rows == 20 && portrait.cols >= 16 && portrait.cols <= 44, "wide portrait expands to 20 rows");
  const double p_ratio = double(portrait.px_w()) / double(portrait.px_h());
  require(std::abs(p_ratio - (46.0 / 82.0)) < 0.04, "portrait aspect preserved");

  const cli::PreviewGrid dama = cli::fit_preview_grid(68, 92, 96, 34);
  require(dama.rows == 20 && dama.cols == 30 && dama.cols + 2 + 56 <= 96, "3:4 portrait on 96x34 -> 30x40 px");

  const cli::PreviewGrid square = cli::fit_preview_grid(64, 64, 120, 34);
  require(square.rows == 20 && square.cols == 40, "square on wide terminal -> 40x40 px");

  const cli::PreviewGrid landscape = cli::fit_preview_grid(82, 46, 120, 34);
  require(landscape.rows >= 12 && landscape.rows <= 20 && landscape.cols >= 42 && landscape.cols <= 44,
          "wide landscape fits within 44 cols");
  const double l_ratio = double(landscape.px_w()) / double(landscape.px_h());
  require(std::abs(l_ratio - (82.0 / 46.0)) < 0.04, "landscape aspect preserved");

  const cli::PreviewGrid compact = cli::fit_preview_grid(46, 82, 80, 24);
  require(compact.rows <= 14 && compact.cols + 2 + 56 <= 80, "80x24 terminal stays compact");

  const cli::PreviewGrid narrow = cli::fit_preview_grid(82, 46, 74);
  require(narrow.cols + 2 + 56 <= 74, "narrow terminal shrinks preview to prevent wrap");

  const auto half = cli::fit_preview_grid(64, 64, 160, 60, 0.5f);
  const auto twice = cli::fit_preview_grid(64, 64, 160, 60, 2.0f);
  require(half.rows == 10 && half.cols == 20, "half scale keeps all five HUD lines");
  require(twice.rows == 40 && twice.cols == 80, "double scale on a roomy terminal");

  const auto clipped = cli::fit_preview_grid(46, 82, 80, 24, 4.0f);
  require(clipped.rows == compact.rows && clipped.cols == compact.cols, "large preview respects terminal bounds");
  require(cli::fit_preview_grid(82, 46, 80, 24, 0.5f).rows >= 9, "compact HUD retains its status lines");

  const auto pane = cli::fit_preview_grid(64, 64, 36, 24, 4.0f);
  require(pane.cols <= 12 && pane.rows <= 24, "scaled preview fits a split terminal");
  const auto tiny = cli::fit_preview_grid(64, 64, 5, 6, 4.0f);
  require(tiny.cols <= 5 && tiny.rows <= 6, "preview fits even when status lines must be clipped");

  std::vector<std::uint8_t> src = {
      0, 100, 200,  200, 100, 0,
      0, 100, 200,  200, 100, 0,
  };
  std::vector<std::uint8_t> dst(3, 0);
  cli::resize_rgb(src.data(), 2, 2, dst.data(), 1, 1);
  require(dst[0] == 100 && dst[1] == 100 && dst[2] == 100, "bilinear midpoint exact");

  {
    std::vector<std::uint8_t> solid(16 * 16 * 3);
    for (int i = 0; i < 16 * 16; ++i) {
      solid[std::size_t(i) * 3 + 0] = 37;
      solid[std::size_t(i) * 3 + 1] = 142;
      solid[std::size_t(i) * 3 + 2] = 231;
    }
    std::vector<std::uint8_t> out_solid(3 * 5 * 3, 0);
    cli::downsample_rgb_box(solid.data(), 16, 16, out_solid.data(), 3, 5);
    for (int i = 0; i < 15; ++i) {
      require(out_solid[std::size_t(i) * 3 + 0] == 37 &&
                  out_solid[std::size_t(i) * 3 + 1] == 142 &&
                  out_solid[std::size_t(i) * 3 + 2] == 231,
              "sRGB box downsample preserves constant color exactly");
    }

    std::vector<std::uint8_t> checker(4 * 4 * 3, 0);
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        const std::uint8_t v = ((x + y) & 1) ? 255 : 0;
        const std::size_t off = (std::size_t(y) * 4 + std::size_t(x)) * 3;
        checker[off + 0] = checker[off + 1] = checker[off + 2] = v;
      }
    }
    std::vector<std::uint8_t> avg(3, 0);
    cli::downsample_rgb_box(checker.data(), 4, 4, avg.data(), 1, 1);
    require(avg[0] == 188 && avg[1] == 188 && avg[2] == 188,
            "sRGB linear-light 50% average must be 188, got " + std::to_string(avg[0]));

    std::vector<std::uint8_t> split(16 * 8 * 3, 0);
    for (int y = 0; y < 8; ++y) {
      for (int x = 0; x < 16; ++x) {
        const std::size_t off = (std::size_t(y) * 16 + std::size_t(x)) * 3;
        if (x < 8) split[off + 0] = 240;
        else split[off + 2] = 240;
      }
    }
    std::vector<std::uint8_t> ds(4 * 2 * 3, 0);
    cli::downsample_rgb_box(split.data(), 16, 8, ds.data(), 4, 2);
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        const std::size_t off = (std::size_t(y) * 4 + std::size_t(x)) * 3;
        if (x < 2) require(ds[off + 0] == 240 && ds[off + 2] == 0, "left half pure red");
        else require(ds[off + 0] == 0 && ds[off + 2] == 240, "right half pure blue");
      }
    }
  }
}

std::vector<std::uint8_t> decode_b64_test(std::string_view b64) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<std::uint8_t> out;
  require(b64.size() % 4 == 0, "base64 length multiple of 4");
  for (std::size_t i = 0; i < b64.size(); i += 4) {
    const int v0 = val(b64[i]), v1 = val(b64[i + 1]);
    const int v2 = (b64[i + 2] == '=') ? 0 : val(b64[i + 2]);
    const int v3 = (b64[i + 3] == '=') ? 0 : val(b64[i + 3]);
    require(v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0, "valid base64 chars");
    const std::uint32_t t = (std::uint32_t(v0) << 18) | (std::uint32_t(v1) << 12) |
                            (std::uint32_t(v2) << 6) | std::uint32_t(v3);
    out.push_back(std::uint8_t((t >> 16) & 0xFFu));
    if (b64[i + 2] != '=') out.push_back(std::uint8_t((t >> 8) & 0xFFu));
    if (b64[i + 3] != '=') out.push_back(std::uint8_t(t & 0xFFu));
  }
  return out;
}

void test_kitty_graphics() {
  auto b64_str = [](std::string_view s) {
    return cli::base64_encode(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
  };
  require(b64_str("") == "", "b64 empty");
  require(b64_str("f") == "Zg==", "b64 f");
  require(b64_str("fo") == "Zm8=", "b64 fo");
  require(b64_str("foo") == "Zm9v", "b64 foo");
  require(b64_str("foobar") == "Zm9vYmFy", "b64 foobar");

  require(cli::supports_kitty_graphics("kitty", "", "", "xterm-256color", ""), "TELA_PREVIEW_PROTO=kitty forces on");
  require(!cli::supports_kitty_graphics("ansi", "1", "ghostty", "xterm-kitty", ""), "TELA_PREVIEW_PROTO=ansi forces off");
  require(!cli::supports_kitty_graphics("kitty", "1", "ghostty", "xterm-kitty", "1"), "NO_COLOR forces off");
  require(cli::supports_kitty_graphics("", "42", "", "xterm-256color", ""), "KITTY_WINDOW_ID enables");
  require(cli::supports_kitty_graphics("auto", "", "ghostty", "xterm-256color", ""), "TERM_PROGRAM=ghostty enables");
  require(cli::supports_kitty_graphics("", "", "WezTerm", "xterm-256color", ""), "TERM_PROGRAM=WezTerm enables");
  require(cli::supports_kitty_graphics("", "", "Konsole", "xterm-256color", ""), "TERM_PROGRAM=Konsole enables");
  require(cli::supports_kitty_graphics("", "", "", "xterm-kitty", ""), "TERM=xterm-kitty enables");
  require(cli::supports_kitty_graphics("", "", "", "xterm-ghostty", ""), "TERM=xterm-ghostty enables");
  require(!cli::supports_kitty_graphics("", "", "Apple_Terminal", "xterm-256color", ""), "plain xterm disables");
  require(!cli::supports_kitty_graphics("auto", "42", "ghostty", "xterm-ghostty", "", "/tmp/tmux-1000/default,1,0", ""),
          "TMUX disables auto Kitty APC");
  require(!cli::supports_kitty_graphics("auto", "42", "kitty", "xterm-kitty", "", "", "1234.pts-0.host"),
          "STY (GNU screen) disables auto Kitty APC");
  require(!cli::supports_kitty_graphics("", "42", "ghostty", "tmux-256color", ""), "TERM=tmux* disables auto Kitty APC");
  require(!cli::supports_kitty_graphics("", "42", "ghostty", "screen-256color", ""), "TERM=screen* disables auto Kitty APC");
  require(cli::supports_kitty_graphics("kitty", "", "", "tmux-256color", "", "/tmp/tmux", ""),
          "TELA_PREVIEW_PROTO=kitty still overrides TMUX");

  require(cli::kitty_preview_size(1088, 1472) == std::pair<int, int>(189, 256), "3:4 portrait -> 189x256");
  require(cli::kitty_preview_size(1280, 720) == std::pair<int, int>(256, 144), "16:9 landscape -> 256x144");
  require(cli::kitty_preview_size(1024, 1024) == std::pair<int, int>(256, 256), "square -> 256x256");
  require(cli::kitty_preview_size(128, 96) == std::pair<int, int>(128, 96), "small input not upscaled");

  require(cli::kitty_preview_size(1280, 720, 0.5f) == std::pair<int, int>(128, 72), "half-scale Kitty image");
  require(cli::kitty_preview_size(720, 1280, 2.0f) == std::pair<int, int>(288, 512), "double-scale Kitty image");
  require(cli::kitty_preview_size(320, 240, 4.0f) == std::pair<int, int>(320, 240), "scale capped by decoded size");

  const std::vector<std::uint8_t> small_rgb = {10, 20, 30, 40, 50, 60};
  const std::string small_apc = cli::render_kitty_image(small_rgb.data(), 2, 1, 10, 5);
  require(small_apc.starts_with("\x1b_Ga=T,f=24,s=2,v=1,c=10,r=5,C=1,q=2,m=0;"), "single-chunk Kitty header");
  require(small_apc.ends_with("\x1b\\"), "single-chunk Kitty ST terminator");

  constexpr int kw = 64, kh = 48;  // 9216 RGB bytes -> 12288 b64 bytes -> 3 chunks of 4096
  std::vector<std::uint8_t> img(std::size_t(kw) * std::size_t(kh) * 3);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = std::uint8_t((i * 37 + 13) & 0xFFu);
  const std::string apc = cli::render_kitty_image(img.data(), kw, kh, 30, 20);

  std::string joined_b64;
  int chunks = 0;
  std::size_t pos = 0;
  while (pos < apc.size()) {
    require(apc.substr(pos, 3) == "\x1b_G", "chunk starts with APC G");
    const std::size_t semi = apc.find(';', pos + 3);
    const std::size_t st = apc.find("\x1b\\", semi + 1);
    require(semi != std::string::npos && st != std::string::npos, "chunk has header + ST");
    const std::string hdr = apc.substr(pos + 3, semi - (pos + 3));
    const std::string payload = apc.substr(semi + 1, st - (semi + 1));
    require(payload.size() <= 4096, "chunk payload <= 4096 bytes");
    const bool is_last = (st + 2 == apc.size());
    if (chunks == 0) {
      require(hdr == "a=T,f=24,s=64,v=48,c=30,r=20,C=1,q=2,m=1", "first chunk exact header: " + hdr);
    } else {
      require(hdr == (is_last ? "m=0" : "m=1"), "continuation chunk header: " + hdr);
    }
    joined_b64 += payload;
    ++chunks;
    pos = st + 2;
  }
  require(chunks == 3, "expected 3 chunks of 4096 b64 bytes, got " + std::to_string(chunks));
  const std::vector<std::uint8_t> decoded = decode_b64_test(joined_b64);
  require(decoded == img, "Kitty APC base64 round-trip matches input RGB bytes exactly");
}

void test_halfblock_ansi() {
  const std::vector<std::uint8_t> rgb = {
      10, 20, 30,   40, 50, 60,
      70, 80, 90,   100, 110, 120,
  };
  std::string out;
  cli::encode_halfblock_row(rgb.data(), 2, 0, 1, out);
  const std::string expected =
      "\x1b[38;2;10;20;30m\x1b[48;2;70;80;90m\xe2\x96\x80"
      "\x1b[38;2;40;50;60m\x1b[48;2;100;110;120m\xe2\x96\x80"
      "\x1b[0m";
  require(out == expected, "half-block TrueColor ANSI exact encoding");
}

void test_sfumato_bar() {
  const std::string g0 = cli::sfumato_glyphs(cli::sfumato_levels(0.0f, 24));
  const std::string g50 = cli::sfumato_glyphs(cli::sfumato_levels(0.5f, 24));
  const std::string g100 = cli::sfumato_glyphs(cli::sfumato_levels(1.0f, 24));

  require(utf8_cols(g0) == 24 && g0 == "························", "0% bar all dots");
  require(utf8_cols(g50) == 24 && g50 == "██████████▓▒░···········", "50% Sfumato exact feather");
  require(utf8_cols(g100) == 24 && g100 == "████████████████████████", "100% bar all solid");

  int prev_energy = -1;
  for (int t = 0; t <= 60; ++t) {
    const auto lv = cli::sfumato_levels(float(t) / 60.0f, 24);
    require(lv.size() == 24, "sfumato width always 24");
    int energy = 0;
    for (std::uint8_t v : lv) energy += int(v);
    require(energy >= prev_energy, "sfumato fill energy monotonic");
    prev_energy = energy;
  }

  const std::string ansi50 = cli::sfumato_bar(0.5f, 24);
  require(ansi50.ends_with("\x1b[0m"), "sfumato_bar resets SGR");
  require(strip_ansi(ansi50) == g50, "sfumato_bar visible glyphs match sfumato_glyphs");
}

void test_full_hud_layout() {
  require(std::abs(cli::effective_tops(30310, 3500.0, false, 0.2f) - ((1168.0 + 1317.0 * 0.24) / 3.5)) < 1e-4, "effective Spark TOPS at 0.92 MP");
  require(std::abs(cli::effective_tops(30310, 5300.0, true, 0.2f) - ((1168.0 + 1317.0) / 5.3)) < 1e-4, "effective Dense TOPS at 0.92 MP");

  const cli::PreviewGrid grid = cli::fit_preview_grid(46, 82, 100);
  const auto ph = cli::make_placeholder_rgb(grid.px_w(), grid.px_h());

  cli::HudSnapshot s;
  s.phase = cli::HudPhase::sample;
  s.output_name = "crush.mp4";
  s.gpu_name = "RTX 4090";
  s.quant = "W4A4";
  s.cc = 89;
  s.frames = 73;
  s.width = 736;
  s.height = 1312;
  s.step = 2;
  s.steps = 6;
  s.block = 50;
  s.blocks = 50;
  s.packed_rows = 30310;
  s.resident_blocks = 50;
  s.total_blocks = 50;
  s.is_spark = true;
  s.spark_topk = 0.2f;
  s.vram_used_bytes = std::size_t(7.0 * 1024.0 * 1024.0 * 1024.0);
  s.vram_total_bytes = std::size_t(24.0 * 1024.0 * 1024.0 * 1024.0);
  s.elapsed_s = 14.7;
  s.stage_elapsed_s = 12.7;
  s.last_step_ms = 3500.0;
  s.encode_ms = 1900.0;
  s.dit_ms = 12700.0;

  const std::string first = cli::format_hud(s, ph.data(), grid.rows, grid.cols, 100, false);
  const std::string redraw = cli::format_hud(s, ph.data(), grid.rows, grid.cols, 100, true);
  require(first.starts_with("\x1b[?25l"), "first frame hides cursor");
  require(redraw.starts_with("\x1b[" + std::to_string(grid.rows) + "A\r"), "redraw moves cursor up exact rows");

  const std::string plain = strip_ansi(first);
  const auto lines = split_lines(plain);
  require(int(lines.size()) == grid.rows, "exact HUD row count");
  for (const char* forbidden : {"┌", "┐", "└", "┘", "│", "─", "╭", "╮", "╰", "╯"}) {
    require(plain.find(forbidden) == std::string::npos, "zero ASCII box chrome allowed");
  }
  require(plain.find("\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93\xe2\x96\x88 tela  0.92 MP \xc2\xb7 73f \xc2\xb7 RTX 4090 (sm_89) \xc2\xb7 W4A4") != std::string::npos,
          "line 1 Sfumato tela lockup: " + plain);
  require(first.find("\x1b[38;2;132;127;122m\xe2\x96\x91") != std::string::npos, "HUD mark smoke-500");
  require(first.find("\x1b[38;2;244;239;231m\xe2\x96\x88") != std::string::npos, "HUD mark/bar bone-100");
  for (const char* cinnabar : {"238;75;43", "247;111;77", "204;54;30"}) {
    require(first.find(cinnabar) == std::string::npos, std::string("HUD must contain ZERO cinnabar: ") + cinnabar);
  }
  const std::string exp_bar = cli::sfumato_glyphs(cli::sfumato_levels(cli::weighted_step_fraction(s.step, s.steps, s.block, s.blocks, s.is_spark), 24));
  require(plain.find("step 3/6   " + exp_bar) != std::string::npos, "line 2 step + bar");
  require(plain.find("7.0 / 24.0 GiB · 50/50 res · ring idle") != std::string::npos, "line 3 vram + idle ring");
  require(plain.find("spark 20% · 3.5 s/step · 424 TOPS") != std::string::npos, "line 4 compute + live TOPS");
  require(plain.find("→ crush.mp4  (enc 1.9 s · dit 12.7 s · dec --)") != std::string::npos, "line 5 output + timings");

  s.phase = cli::HudPhase::done;
  s.resident_blocks = 19;
  s.stream_bytes = std::size_t(7) * 1000 * 1000 * 1000;
  s.vram_budget_bytes = std::size_t(8) << 30;
  s.decode_ms = 1300.0;
  const cli::PreviewGrid tight = cli::fit_preview_grid(46, 82, 74);
  const auto ph_tight = cli::make_placeholder_rgb(tight.px_w(), tight.px_h());
  const std::string done_txt = strip_ansi(cli::format_hud(s, ph_tight.data(), tight.rows, tight.cols, 74, true));
  require(done_txt.find("done 6/6") != std::string::npos, "done label");
  require(done_txt.find("19/50 res") != std::string::npos, "streamed residency");
  require(done_txt.find("✓ crush.mp4") != std::string::npos, "done checkmark");
  for (const std::string& ln : split_lines(done_txt)) {
    require(utf8_cols(ln) <= 74, "tight terminal line never wraps: cols=" + std::to_string(utf8_cols(ln)));
  }
}


void test_preview_hud_branches() {
  {
    cli::PreviewHud hud("qwen_image.png");
    std::vector<std::uint8_t> rgb(std::size_t(32) * 32 * 3, 180);

    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = 3;
    ev.steps = 20;
    ev.blocks = 28;
    ev.total_blocks = 28;
    ev.denoised = nullptr;
    ev.decoded_rgb = rgb.data();
    ev.decoded_w = 32;
    ev.decoded_h = 32;
    ev.latent_channels = 16;
    ev.step_tflops = 180.0;
    ev.stage_ms = 500.0;
    ev.dit_ms = 2000.0;

    cli::PreviewHud::callback(&hud, &ev);
    const cli::HudSnapshot snap = hud.snapshot();
    const bool has_rgb = hud.has_decoded_preview();
    hud.finish();

    require(has_rgb, "Branch 1 direct RGB24 preview sets has_decoded_rgb");
    require(snap.step == 3 && snap.steps == 20 && std::fabs(snap.last_step_ms - 500.0) < 1e-6 &&
                std::fabs(snap.step_tflops - 180.0) < 1e-6 && std::fabs(snap.dit_ms - 2000.0) < 1e-6,
            "Branch 1 updates step, timing, and step_tflops");
    const auto lines = cli::format_hud_lines(snap);
    const std::string line4 = strip_ansi(lines[3]);
    require(line4.find("360 TOPS") != std::string::npos,
            "format_hud_lines uses step_tflops / last_step_s -> 360 TOPS, got: " + line4);
  }

  {
    cli::PreviewHud hud("tela_video.mp4");
    constexpr int H = 4, W = 4, T = 1;
    std::vector<float> z24(std::size_t(24) * T * H * W, 0.25f);

    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = 2;
    ev.steps = 6;
    ev.video_t = T;
    ev.video_h = H;
    ev.video_w = W;
    ev.denoised = z24.data();
    ev.is_device = 0;
    ev.latent_channels = 24;
    ev.stage_ms = 400.0;
    ev.dit_ms = 1200.0;
    ev.step_tflops = 160.0;

    cli::PreviewHud::callback(&hud, &ev);
    const cli::HudSnapshot snap = hud.snapshot();
    const bool has_rgb = hud.has_decoded_preview();
    hud.finish();

    require(!has_rgb, "Branch 2 24-ch path does not set decoded_rgb");
    require(snap.step == 2 && snap.steps == 6 && std::fabs(snap.last_step_ms - 400.0) < 1e-6 &&
                std::fabs(snap.step_tflops - 160.0) < 1e-6 && std::fabs(snap.dit_ms - 1200.0) < 1e-6,
            "Branch 2 host 24-ch latent updates snapshot cleanly");
  }

  {
    cli::PreviewHud hud("krea_16ch.png");
    constexpr int H = 8, W = 8, T = 1;
    std::vector<float> z16(std::size_t(16) * T * H * W, 0.5f);

    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = 4;
    ev.steps = 28;
    ev.video_t = T;
    ev.video_h = H;
    ev.video_w = W;
    ev.denoised = z16.data();
    ev.is_device = 0;
    ev.decoded_rgb = nullptr;
    ev.latent_channels = 16;
    ev.stage_ms = 250.0;
    ev.dit_ms = 1000.0;

    cli::PreviewHud::callback(&hud, &ev);
    const cli::HudSnapshot snap = hud.snapshot();
    hud.finish();

    require(snap.step == 4 && snap.steps == 28 && std::fabs(snap.last_step_ms - 250.0) < 1e-6 &&
                std::fabs(snap.dit_ms - 1000.0) < 1e-6,
            "Branch 3 16-ch denoised skips 24-ch projection (zero ASan OOB) and updates timing");
  }

  {
    cli::PreviewHud hud("timing_only.png");
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = 5;
    ev.steps = 10;
    ev.denoised = nullptr;
    ev.decoded_rgb = nullptr;
    ev.stage_ms = 125.0;
    ev.dit_ms = 750.0;

    cli::PreviewHud::callback(&hud, &ev);
    const cli::HudSnapshot snap = hud.snapshot();
    hud.finish();

    require(snap.step == 5 && snap.steps == 10 && std::fabs(snap.last_step_ms - 125.0) < 1e-6 &&
                std::fabs(snap.dit_ms - 750.0) < 1e-6,
            "Branch 3 null denoised and null decoded_rgb still advances timing");
  }

  {
    const cli::HudSnapshot def_snap{};
    require(def_snap.quant == "INT8", "HudSnapshot::quant default must be INT8, got: " + def_snap.quant);

    tela_progress_event captured{};
    auto cap_cb = [](void* raw, const tela_progress_event* ev) { *static_cast<tela_progress_event*>(raw) = *ev; };
    engine::emit_progress(cap_cb, &captured, TELA_STAGE_ENCODE_START, 0, 1, 0, 24, 1280, 720, 25);
    require(captured.encode_ms < 0.0 && captured.dit_ms < 0.0 && captured.decode_ms < 0.0,
            "emit_progress defaults encode_ms/dit_ms/decode_ms to -1.0");

    cli::PreviewHud hud("upscaled.mp4");
    engine::ProgressMeta pm{
        .gpu_name = "RTX 4090",
        .quant = "INT8",
        .cc = 89,
        .resident_blocks = 24,
        .total_blocks = 24,
        .vram_budget = std::size_t(16) << 30,
    };
    engine::emit_progress(cli::PreviewHud::callback, &hud, TELA_STAGE_ENCODE_START, 0, 1, 0, 24, 1280, 720, 25, pm);
    const cli::HudSnapshot snap = hud.snapshot();
    hud.finish();
    require(snap.gpu_name == "RTX 4090" && snap.cc == 89 && snap.quant == "INT8" &&
                snap.resident_blocks == 24 && snap.total_blocks == 24 &&
                snap.encode_ms < 0.0 && snap.dit_ms < 0.0 && snap.decode_ms < 0.0,
            "emit_progress with ProgressMeta populates GPU/quant and keeps uncompleted stage timers < 0");
    const auto lines = cli::format_hud_lines(snap);
    const std::string line1 = strip_ansi(lines[0]);
    const std::string line5 = strip_ansi(lines[4]);
    require(line1.find("RTX 4090 (sm_89)") != std::string::npos && line1.find("INT8") != std::string::npos,
            "HUD line 1 renders real GPU and quant: " + line1);
    require(line5.find("enc --") != std::string::npos && line5.find("dit --") != std::string::npos &&
                line5.find("dec --") != std::string::npos,
            "HUD line 5 shows -- instead of 0.0 s before stages complete: " + line5);
  }
}

void test_preview_defer_sync_race() {
  constexpr int k_steps = 10;
  constexpr int H = 16, W = 16, T = 4;
  const std::size_t elems = std::size_t(24) * T * H * W;

  cli::PreviewHud hud("defer_sync_host.mp4");
  tela_progress_event start{};
  start.stage = TELA_STAGE_SAMPLE_START;
  start.steps = k_steps;
  start.video_t = T;
  start.video_h = H;
  start.video_w = W;
  start.latent_channels = 24;
  cli::PreviewHud::callback(&hud, &start);

  std::vector<float> z(elems, 0.f);
  for (int s = 0; s < k_steps; ++s) {
    std::fill(z.begin(), z.end(), float(s - 5) * 0.25f);
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0;
    ev.step = s;
    ev.steps = k_steps;
    ev.video_t = T;
    ev.video_h = H;
    ev.video_w = W;
    ev.denoised = z.data();
    ev.is_device = 0;
    ev.latent_channels = 24;
    ev.stage_ms = 0.0;
    ev.dit_ms = double(s + 1) * 5.0;
    cli::PreviewHud::callback(&hud, &ev);
  }
  hud.finish();
  const cli::HudSnapshot snap = hud.snapshot();
  require(snap.step == k_steps - 1 && snap.steps == k_steps, "preview_defer_sync_race host final step mismatch");
}

void test_preview_hud_log_capture() {
  check::ScratchDir scratch("preview_hud_log_capture");
  const std::string basic = check::capture_stderr(scratch.dir / "basic.log", [] {
    cli::PreviewHud hud("hud_capture.mp4");
    log("h3", "suppressed info");
    std::fprintf(stderr, "stray_fprintf\n");
    std::fflush(stderr);
    notice("[tela:perf] ok");
    warn("h3", "careful");
    hud.finish();
  });
  require(basic.find("[tela:perf] ok\n") != std::string::npos, "PreviewHud flushes notice: " + basic);
  require(basic.find("tela: warning: h3: careful\n") != std::string::npos, "PreviewHud flushes warn: " + basic);
  require(basic.find("suppressed info") == std::string::npos, "PreviewHud suppresses LogLevel::info");
  require(basic.find("stray_fprintf") == std::string::npos, "PreviewHud absorbs raw stderr fprintf");

  const std::string ovf = check::capture_stderr(scratch.dir / "overflow.log", [] {
    {
      cli::PreviewHud hud("hud_overflow.mp4");
      for (int i = 0; i < 270; ++i) warn("cap", std::to_string(i));
    }
    warn("after", "restored");
  });
  require(ovf.find("tela: warning: cap: 0\n") != std::string::npos &&
              ovf.find("tela: warning: cap: 255\n") != std::string::npos &&
              ovf.find("tela: warning: cap: 256\n") == std::string::npos,
          "PreviewHud caps buffered logs at 256");
  require(ovf.find("tela: warning: 14 log line(s) dropped during preview HUD\n") != std::string::npos,
          "PreviewHud reports exact dropped log count on unwind: " + ovf);
  require(ovf.find("tela: warning: after: restored\n") != std::string::npos,
          "PreviewHud restores stderr and uninstalls sink on destructor unwind");
}

}  // namespace

int main() {
  return check::run("engine_preview", [] {
    test_preview_hud_branches();
    test_preview_defer_sync_race();
    test_preview_hud_log_capture();
    test_preview_option_and_tty();
    test_latent_to_rgb_matrix();
    test_grid_and_resize();
    test_kitty_graphics();
    test_halfblock_ansi();
    test_sfumato_bar();
    test_full_hud_layout();
    {
      const std::string cal_col = cli::format_calibrate_line(28, 50, 5.2, "a1b2c3d4", true, 24);
      const std::string cal_plain = strip_ansi(cal_col);
      require(cal_plain.starts_with("\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93\xe2\x96\x88 calibrate  "), "cal prefix: " + cal_plain);
      require(cal_plain.find("28/50 blocks \xc2\xb7 5.2 s / ~9 s \xc2\xb7 a1b2c3d4") != std::string::npos,
              "cal ETA + key: " + cal_plain);
      require(cal_col.find("238;75;43") == std::string::npos, "zero cinnabar in calibrate bar");
      require(cal_col.find("[38;2;57;52;49m") != std::string::npos, "smoke-700 track tone");
      require(cal_col.find("[38;2;244;239;231m") != std::string::npos, "bone-100 fill tone");

      const std::string cal_done = strip_ansi(cli::format_calibrate_line(50, 50, 9.1, {}, true, 24));
      require(cal_done.find("50/50 blocks \xc2\xb7 9.1 s \xc2\xb7 cached") != std::string::npos,
              "cal done cached: " + cal_done);

      const std::string cal_ascii = cli::format_calibrate_line(10, 50, 2.0, "deadbeef", false, 24);
      require(cal_ascii.find('') == std::string::npos &&
                  cal_ascii == ".:=# calibrate  10/50 blocks | 2.0 s / ~10 s | deadbeef",
              "cal plain ASCII fallback: " + cal_ascii);

      const std::string load_plain = strip_ansi(cli::format_calibrate_line(28, 50, 3.1, "load:model.safetensors", true, 24));
      require(load_plain.starts_with("\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93\xe2\x96\x88 loading    ") &&
                  load_plain.find("28/50 blocks \xc2\xb7 3.1 s / ~6 s \xc2\xb7 model.safetensors") != std::string::npos,
              "load bar: " + load_plain);

      cli::HudSnapshot cs;
      cs.phase = cli::HudPhase::calibrate;
      cs.block = 25;
      cs.blocks = 50;
      cs.stage_elapsed_s = 4.5;
      const auto clines = cli::format_hud_lines(cs);
      const std::string c2 = strip_ansi(clines[1]);
      require(c2.find("calibrate") != std::string::npos && c2.find("25/50") != std::string::npos,
              "HudPhase::calibrate line 2: " + c2);
    }
    {
      const auto k3s = tela::cli::select_keyframe_indices(22);
      require(k3s == std::vector<int>({0, 5, 10, 15, 20}), "3s selects all 5 I-frame keyframes");
      const auto k6s = tela::cli::select_keyframe_indices(42);
      require(k6s.size() == 8 && k6s.front() == 0 && k6s.back() == 40, "6s selects 8 evenly spaced keyframes");
      for (int t : k6s) require(t % 5 == 0, "every selected preview frame is a t%5==0 keyframe");
      const auto k1 = tela::cli::select_keyframe_indices(1);
      require(k1 == std::vector<int>({0}), "1-frame clip selects frame 0");
    }
  });
}
