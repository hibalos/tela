#include "common/test_support.h"
#include "gpu/memory_plan.h"
#include "models/h3/video_vae.h"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {

std::filesystem::path data() {
  const std::filesystem::path root = check::data_root();
  return root.empty() ? std::filesystem::path{} : (root / "r3vae" / "fit");
}

std::vector<std::uint8_t> load(const std::string& name) {
  std::ifstream f(data() / name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

void same(const char* what, const std::vector<std::uint8_t>& ours, const std::vector<std::uint8_t>& ref) {
  std::size_t differ = ours.size() == ref.size() ? 0 : ref.size();
  for (std::size_t i = 0; i < ref.size() && i < ours.size(); ++i) differ += ours[i] != ref[i];
  std::printf("%s: %zu of %zu bytes differ\n", what, differ, ref.size());
  check::require(differ == 0, what);
}

void check_fit_cover() {
  constexpr int w_in = 160, h_in = 80, w_out = 64, h_out = 64;
  std::vector<std::uint8_t> wide(std::size_t(h_in) * w_in * 3, 0);
  for (int y = 0; y < h_in; ++y)
    for (int x = 40; x < 120; ++x) {
      wide[(std::size_t(y) * w_in + x) * 3 + 0] = 200;
      wide[(std::size_t(y) * w_in + x) * 3 + 1] = 100;
      wide[(std::size_t(y) * w_in + x) * 3 + 2] = 50;
    }
  const auto wide_out = tela::vae::fit_cover(wide.data(), w_in, h_in, w_out, h_out);
  for (std::size_t i = 0; i < std::size_t(h_out) * w_out; ++i)
    check::require(wide_out[i * 3 + 0] == 200 && wide_out[i * 3 + 1] == 100 && wide_out[i * 3 + 2] == 50,
                   "fit_cover wide crop leaked border pixel at " + std::to_string(i));

  constexpr int tw = 80, th = 160;
  std::vector<std::uint8_t> tall(std::size_t(th) * tw * 3, 0);
  for (int y = 40; y < 120; ++y)
    for (int x = 0; x < tw; ++x) {
      tall[(std::size_t(y) * tw + x) * 3 + 0] = 30;
      tall[(std::size_t(y) * tw + x) * 3 + 1] = 180;
      tall[(std::size_t(y) * tw + x) * 3 + 2] = 90;
    }
  const auto tall_out = tela::vae::fit_cover(tall.data(), tw, th, w_out, h_out);
  for (std::size_t i = 0; i < std::size_t(h_out) * w_out; ++i)
    check::require(tall_out[i * 3 + 0] == 30 && tall_out[i * 3 + 1] == 180 && tall_out[i * 3 + 2] == 90,
                   "fit_cover tall crop leaked border pixel at " + std::to_string(i));
  const auto eq_cover = tela::vae::fit_cover(tall_out.data(), w_out, h_out, w_out, h_out);
  const auto eq_sheet = tela::vae::fit_sheet(tall_out.data(), w_out, h_out, w_out, h_out);
  check::require(eq_cover == eq_sheet, "fit_cover equal aspect differed from fit_sheet");
  std::vector<std::uint8_t> multi_in, multi_want;
  for (int f = 0; f < 4; ++f) {
    std::vector<std::uint8_t> frame = wide;
    for (std::uint8_t& px : frame) px = std::uint8_t((int(px) + f * 7) % 256);
    multi_in.insert(multi_in.end(), frame.begin(), frame.end());
    const auto want_f = tela::vae::fit_cover(frame.data(), w_in, h_in, w_out, h_out);
    multi_want.insert(multi_want.end(), want_f.begin(), want_f.end());
  }
  check::require(tela::vae::fit_cover(multi_in.data(), 4, w_in, h_in, w_out, h_out) == multi_want,
                 "multi-frame fit_cover differed from per-frame fit_cover");
  std::printf("fit_cover: wide, tall, equal-aspect, and multi-frame bit-exact ok\n");
}


void check_decode_scratch_budgets() {
  using namespace tela;
  constexpr std::size_t exhausted_cap = vram::k_min_safety_bytes;
  for (const auto& [prec, tag] :
       std::vector<std::pair<vae::DecodePrecision, const char*>>{{vae::DecodePrecision::int8, "int8"},
                                                                 {vae::DecodePrecision::int8_bf16, "int8:bf16"},
                                                                 {vae::DecodePrecision::int4, "int4"},
                                                                 {vae::DecodePrecision::fp16, "fp16"}}) {
    const std::size_t def_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, 0);
    const std::size_t def_60s = vae::Decoder::scratch_bytes(360, 82, 46, prec, 0);
    const std::size_t low_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, std::size_t(1024) << 20);
    const std::size_t low_60s = vae::Decoder::scratch_bytes(360, 82, 46, prec, std::size_t(1024) << 20);
    const std::size_t tight_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, std::size_t(600) << 20);
    const std::size_t exhausted = vae::Decoder::scratch_bytes(22, 82, 46, prec, exhausted_cap);
    std::printf("scratch [%s] c092: default=%.1f MiB (60s=%.1f) 1GiB=%.1f MiB 600MiB=%.1f MiB exhausted=%.1f MiB\n",
                tag, double(def_3s) / 1048576.0, double(def_60s) / 1048576.0,
                double(low_3s) / 1048576.0, double(tight_3s) / 1048576.0, double(exhausted) / 1048576.0);
    check::require(def_60s == def_3s, std::string(tag) + ": default decode scratch grew with video length");
    check::require(low_60s == low_3s, std::string(tag) + ": 1 GiB decode scratch grew with video length");
    check::require(low_3s <= (std::size_t(800) << 20), std::string(tag) + ": 1 GiB budget exceeded 800 MiB");
    check::require(tight_3s <= (std::size_t(600) << 20), std::string(tag) + ": 600 MiB budget exceeded 600 MiB");
    check::require(exhausted > 0 && exhausted <= tight_3s && exhausted < def_3s,
                   std::string(tag) + ": exhausted VRAM budget must keep the reduced decode plan");
  }
}

void check_fit_guide_and_sheet_synthetic() {
  constexpr int in_w = 128, in_h = 96, feed_w = 64, feed_h = 48, out_w = 80, out_h = 64;
  std::vector<std::uint8_t> solid(std::size_t(2) * in_h * in_w * 3);
  for (std::size_t i = 0; i < solid.size(); i += 3) {
    solid[i + 0] = 42;
    solid[i + 1] = 137;
    solid[i + 2] = 211;
  }
  const auto fed = tela::vae::fit_guide(solid.data(), 2, in_w, in_h, feed_w, feed_h, feed_w, feed_h);
  check::require(fed.size() == std::size_t(2) * feed_h * feed_w * 3, "fit_guide area output size");
  for (std::size_t i = 0; i < fed.size(); i += 3) {
    check::require(fed[i + 0] == 42 && fed[i + 1] == 137 && fed[i + 2] == 211,
                   "fit_guide area must preserve constant color");
  }
  const auto canvas = tela::vae::fit_guide(solid.data(), 2, in_w, in_h, feed_w, feed_h, out_w, out_h);
  check::require(canvas.size() == std::size_t(2) * out_h * out_w * 3, "fit_guide area+Lanczos output size");
  for (std::size_t i = 0; i < canvas.size(); i += 3) {
    check::require(canvas[i + 0] == 42 && canvas[i + 1] == 137 && canvas[i + 2] == 211,
                   "fit_guide Lanczos must preserve constant color");
  }

  std::vector<std::uint8_t> grad(std::size_t(in_h) * in_w * 3);
  for (int y = 0; y < in_h; ++y)
    for (int x = 0; x < in_w; ++x) {
      const std::size_t idx = (std::size_t(y) * in_w + x) * 3;
      grad[idx + 0] = static_cast<std::uint8_t>((x * 255) / (in_w - 1));
      grad[idx + 1] = static_cast<std::uint8_t>((y * 255) / (in_h - 1));
      grad[idx + 2] = static_cast<std::uint8_t>(((x / 8 + y / 8) & 1) ? 200 : 40);
    }
  const auto sh = tela::vae::fit_sheet(grad.data(), in_w, in_h, out_w, out_h);
  check::require(sh.size() == std::size_t(out_h) * out_w * 3, "fit_sheet synthetic output size");
  const int left_r = sh[(std::size_t(out_h / 2) * out_w + 2) * 3 + 0];
  const int mid_r = sh[(std::size_t(out_h / 2) * out_w + out_w / 2) * 3 + 0];
  const int right_r = sh[(std::size_t(out_h / 2) * out_w + out_w - 3) * 3 + 0];
  check::require(left_r < mid_r && mid_r < right_r, "fit_sheet must preserve horizontal gradient monotonicity");
  const int top_g = sh[(std::size_t(2) * out_w + out_w / 2) * 3 + 1];
  const int bot_g = sh[(std::size_t(out_h - 3) * out_w + out_w / 2) * 3 + 1];
  check::require(top_g < bot_g, "fit_sheet must preserve vertical gradient monotonicity");
}

}

int main() {
  return check::run("vae_fit", [] {
    check_fit_cover();
    check_fit_guide_and_sheet_synthetic();
    check_decode_scratch_budgets();
    const std::filesystem::path data_dir = data();
    const std::filesystem::path guide_fit = data_dir.empty() ? std::filesystem::path{} : (data_dir / "guide_fit.u8");
    if (!guide_fit.empty() && std::filesystem::exists(guide_fit)) {
      const auto guide = load("guide_in.u8"), sheet = load("sheet_in.u8");
      same("guide feed (area)", tela::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 368, 656), load("guide_fed.u8"));
      same("guide canvas (area, Lanczos)", tela::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 384, 640),
           load("guide_fit.u8"));
      same("sheet canvas (Lanczos)", tela::vae::fit_sheet(sheet.data(), 2836, 3544, 864, 1088), load("sheet_fit.u8"));
    }
  });
}
