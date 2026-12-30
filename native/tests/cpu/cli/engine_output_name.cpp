#include "common/test_support.h"
#include "output_name.h"
#include "spec/render_spec.h"

#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace tela::cli;
namespace on = tela::cli::output_name;
namespace fs = std::filesystem;

namespace {

std::tm make_tm(int year, int mon, int mday, int hour, int min, int sec) {
  std::tm t{};
  t.tm_year = year - 1900;
  t.tm_mon = mon - 1;
  t.tm_mday = mday;
  t.tm_hour = hour;
  t.tm_min = min;
  t.tm_sec = sec;
  return t;
}

void expect_err(auto&& fn, std::string_view needle, const std::string& label) {
  const std::string err = check::error_of(fn);
  check::require(!err.empty(), label + ": expected error");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

void touch(const fs::path& p, std::string_view data = "x") {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

}

int main() {
  return check::run("engine_output_name", [] {
    const fs::path root = check::scratch("output_name");
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleaner {
      fs::path p;
      ~Cleaner() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{root};

    const std::tm t_pm = make_tm(2026, 12, 2, 15, 7, 9);
    const std::tm t_mid = make_tm(2026, 1, 5, 0, 30, 0);
    check::require(on::format_date("yyyy-MM-dd", t_pm) == "2026-12-02", "yyyy-MM-dd");
    check::require(on::format_date("yyMMdd_HH-hh-mm-ss", t_pm) == "261202_15-03-07-09", "full date/time tokens");
    check::require(on::format_date("HH-hh", t_mid) == "00-12", "midnight 12h clock");

    check::require(on::prompt_slug("<Picture 1> dancing in <Video 1> <d>Neon Rain!</d> <|cutoff|>") == "dancing_in_neon_rain",
                   "strip tags & lowercase slug");
    check::require(on::prompt_slug("a cinematic shot of a golden retriever running fast", 32) == "a_cinematic_shot_of_a_golden",
                   "word-boundary trim");
    check::require(on::prompt_slug("hello world test", 11) == "hello_world", "exact boundary trim");
    check::require(on::prompt_slug("supercalifragilistic", 8) == "supercal", "single long word hard cut");
    check::require(on::prompt_slug("<Picture 1> <d></d> !!!") == "", "tags-only prompt empties");
    check::require(on::prompt_slug("x < 5 and y > 2") == "x_5_and_y_2", "preserve non-tag angle brackets");
    check::require(on::sanitize_stem("..My Clip (v1.3)..") == "My_Clip_v1.3", "sanitize stem");

    on::Fields full{.prompt = "<Picture 1> Red Fox", .guide = "clip_01", .ref = "hero_sheet",
                    .model = "Minimax-h3_v1.3_nvfp4", .quant = "NVFP4A8",
                    .seed = 42, .width = 1024, .height = 576, .frames = 65, .local_time = t_pm};
    const fs::path all_tok = on::preview(
        on::Spec{{}, "%date%_%time%_%counter:03d%_%guide%_%ref%_%prompt:10%_%model%_%quant%_%w%x%h%_%frames%f_s%seed%_100%%",
                 root / "tok"},
        full);
    check::require(all_tok.filename() == "2026-12-02_150709_001_clip_01_hero_sheet_red_fox_Minimax-h3_v1.3_nvfp4_nvfp4a8_1024x576_65f_s42_100%.mp4",
                   "all tokens + literal %%: " + all_tok.string());

    on::Fields no_model = full;
    no_model.model.clear();
    check::require(on::preview(on::Spec{{}, "%model%_%counter:15d%_%counter:0d%", root / "clamp"}, no_model).filename() ==
                       "tela_000000001_000000001.mp4",
                   "model fallback & counter width clamp 1..9");
    check::require(on::preview(on::Spec{{}, "%counter:0d%", root / "clamp"}, no_model).filename() == "1.mp4",
                   "counter lower clamp to 1");

    const fs::path sub = on::preview(on::Spec{{}, "%date:yyyy-MM-dd%/ComfyUI_%counter%", root / "sub"}, full);
    check::require(sub == root / "sub" / "2026-12-02" / "ComfyUI_00001.mp4", "ComfyUI subfolder: " + sub.string());

    on::Fields no_guide = full;
    no_guide.guide.clear();
    on::Fields no_prompt = full;
    no_prompt.prompt.clear();
    on::Fields neither = no_guide;
    neither.prompt.clear();
    check::require(on::preview(on::Spec{{}, "", root / "col"}, full).filename() == "2026-12-02_00001_clip_01_red_fox_s42.mp4", "default full");
    check::require(on::preview(on::Spec{{}, "", root / "col"}, no_guide).filename() == "2026-12-02_00001_red_fox_s42.mp4", "collapse empty guide");
    check::require(on::preview(on::Spec{{}, "", root / "col"}, no_prompt).filename() == "2026-12-02_00001_clip_01_s42.mp4", "collapse empty prompt");
    check::require(on::preview(on::Spec{{}, "", root / "col"}, neither).filename() == "2026-12-02_00001_s42.mp4", "collapse both empty");
    check::require(on::preview(on::Spec{{}, "%guide%-%ref%-%prompt%", root / "col"}, no_guide).filename() == "hero_sheet-red_fox.mp4", "leading empty collapse");
    check::require(on::preview(on::Spec{{}, "%prompt%_%guide%.png", root / "col"}, no_guide).filename() == "red_fox.png", "trailing empty before ext");
    check::require(on::preview(on::Spec{{}, "%guide%_%prompt%", root / "col"}, neither).filename() == "tela.mp4", "all-empty fallback");
    check::require(on::preview(on::Spec{{}, "ComfyUI_%counter%_", root / "col"}, full).filename() == "ComfyUI_00001_.mp4", "preserve trailing _ on non-empty");

    expect_err([] { on::validate_template("%bogus%"); }, "unknown", "unknown token");
    expect_err([] { on::validate_template("%seed:5%"); }, "unknown", "unexpected arg on seed");
    expect_err([] { on::validate_template("clip_%date"); }, "unclosed", "unclosed percent");
    expect_err([] { on::validate_template("%date:%"); }, "empty", "empty date format");
    expect_err([] { on::validate_template("%prompt:0%"); }, "positive", "zero prompt len");
    expect_err([] { on::validate_template("%counter:abc%"); }, "invalid", "bad counter arg");
    expect_err([] { on::validate_template("../escape_%counter%"); }, "..", "parent traversal");
    expect_err([] { on::validate_template("a/../b"); }, "..", "mid traversal");
    expect_err([] { on::validate_template("/etc/passwd"); }, "relative", "absolute root");
    expect_err([] { on::validate_template("C:/win/out"); }, "relative", "drive root");
    expect_err([] { on::validate_template("sub/"); }, "separator", "trailing slash");
    expect_err([] { on::validate_template("%date:../yy%"); }, "..", "traversal inside date fmt");
    expect_err([] { on::validate_template("%counter%/out"); }, "filename", "counter in dir");
    on::validate_output_spec(fs::path("/abs/out/%date%_%counter%.mp4"), "");
    expect_err([] { on::validate_output_spec(fs::path("/abs/out/%nope%.mp4"), ""); }, "unknown", "bad token in -o");

    on::Fields still = no_guide;
    still.frames = 1;
    check::require(on::preview(on::Spec{{}, "", root / "ext"}, still).extension() == ".png", "1-frame auto .png");
    check::require(on::preview(on::Spec{{}, "", root / "ext"}, full).extension() == ".mp4", "multi-frame auto .mp4");
    check::require(on::has_explicit_image_ext("out.png", ""), "explicit -o .png");
    check::require(on::has_explicit_image_ext({}, "%prompt%.webp"), "explicit --name .webp");
    check::require(on::has_explicit_image_ext(root / "%prompt%.jpg", ""), "explicit tokenized -o .jpg");
    check::require(!on::has_explicit_image_ext(root / "prefix", ""), "extensionless prefix not image");
    check::require(!on::has_explicit_image_ext({}, ""), "default template not explicit image");

    const fs::path scan_dir = root / "scan";
    touch(scan_dir / "2026-12-02_00001_cat_s1.mp4");
    touch(scan_dir / "2026-12-02_00005_dog_s2.png");
    check::require(on::preview(on::Spec{scan_dir, "", {}}, no_guide).filename() == "2026-12-02_00006_red_fox_s42.mp4", "counter scans max+1");
    on::Fields next_day = no_guide;
    next_day.local_time = make_tm(2026, 12, 3, 9, 0, 0);
    check::require(on::preview(on::Spec{scan_dir, "", {}}, next_day).filename() == "2026-12-03_00001_red_fox_s42.mp4", "new date resets counter");
    check::require(on::preview(on::Spec{scan_dir, "%counter%_%prompt%", {}}, no_guide).filename() == "00001_red_fox.mp4",
                   "empty-prefix counter ignores YYYY-MM-DD");

    const fs::path exact = root / "lit" / "exact.png";
    {
      on::ReservedPath r1 = on::reserve(on::Spec{exact, "", {}}, still);
      check::require(r1.path() == exact, "first literal write uses exact path");
      touch(r1.path(), "png1");
      r1.commit();
      on::ReservedPath r2 = on::reserve(on::Spec{exact, "", {}}, still);
      check::require(r2.path() == root / "lit" / "exact_00001.png", "second auto-bumps to _00001");
      touch(r2.path(), "png2");
      r2.commit();
      on::ReservedPath r3 = on::reserve(on::Spec{exact, "", {}}, still);
      check::require(r3.path() == root / "lit" / "exact_00002.png", "third auto-bumps to _00002");
      r3.commit();
      on::ReservedPath ow = on::reserve(on::Spec{exact, "", {}, false, true}, still);
      check::require(ow.path() == exact, "TELA_OVERWRITE=1 keeps exact path");
    }
    check::require(fs::exists(exact) && fs::file_size(exact) == 4, "overwrite guard never unlinks existing file");

    tela::os::set_env("TELA_OVERWRITE", "1");
    check::require(on::overwrite_enabled(), "TELA_OVERWRITE=1 env");
    tela::os::unset_env("TELA_OVERWRITE");
    check::require(!on::overwrite_enabled(), "TELA_OVERWRITE unset");

    const fs::path pfx_base = root / "pfx" / "shot";
    {
      on::ReservedPath p1 = on::reserve(on::Spec{pfx_base, "", {}}, still);
      check::require(p1.path() == root / "pfx" / "shot_00001.png", "prefix single still: " + p1.path().string());
      p1.commit();
      on::ReservedPath p2 = on::reserve(on::Spec{pfx_base, "", {}}, full);
      check::require(p2.path() == root / "pfx" / "shot_00002.mp4", "prefix single video: " + p2.path().string());
      p2.commit();
    }

    const fs::path batch_dir = root / "batch_out";
    {
      on::Fields g1 = full;
      g1.guide = "alpha";
      on::Fields g2 = full;
      g2.guide = "beta";
      on::ReservedPath b1 = on::reserve(on::Spec{batch_dir, "", {}, true, false}, g1);
      b1.commit();
      on::ReservedPath b2 = on::reserve(on::Spec{batch_dir, "", {}, true, false}, g2);
      b2.commit();
      check::require(b1.path() == batch_dir / "2026-12-02_00001_alpha_red_fox_s42.mp4", "batch clip 1: " + b1.path().string());
      check::require(b2.path() == batch_dir / "2026-12-02_00002_beta_red_fox_s42.mp4", "batch clip 2: " + b2.path().string());
    }

    const fs::path tok_out = on::preview(on::Spec{root / "direct" / "%model%_%w%x%h%.png", "", {}}, still);
    check::require(tok_out == root / "direct" / "Minimax-h3_v1.3_nvfp4_1024x576.png", "tokenized -o expansion");

    const fs::path tok_wav = on::preview(on::Spec{root / "direct" / "out_%seed%.wav", "", {}}, full);
    check::require(tok_wav == root / "direct" / "out_42.wav",
                   "tokenized audio output keeps .wav extension instead of appending .mp4");

    const fs::path tok_dir_out = on::preview(on::Spec{fs::path((root / "tdir" / "%date%").string() + "/"), "shot_%counter%", {}}, still);
    check::require(tok_dir_out == root / "tdir" / "2026-12-02" / "shot_00001.png", "tokenized dir -o with trailing /");

    const fs::path no_ctr_dir = root / "no_ctr";
    {
      on::ReservedPath a = on::reserve(on::Spec{{}, "%prompt%_s%seed%", no_ctr_dir}, no_guide);
      a.commit();
      on::ReservedPath b = on::reserve(on::Spec{no_ctr_dir, "%prompt%_s%seed%", {}}, no_guide);
      b.commit();
      check::require(a.path() == no_ctr_dir / "red_fox_s42.mp4", "template without counter run 1");
      check::require(b.path() == no_ctr_dir / "red_fox_s42_00001.mp4", "existing dir without counter auto-bumps run 2");
    }

    tela::os::set_env("TELA_OUTPUT_NAME", "env_%prompt%_%counter%");
    check::require(on::default_template() == "env_%prompt%_%counter%", "TELA_OUTPUT_NAME env fallback");
    check::require(on::preview(on::Spec{fs::path((root / "envdir").string() + "/"), "", {}}, still) ==
                       root / "envdir" / "env_red_fox_00001.png",
                   "trailing slash dir uses TELA_OUTPUT_NAME");
    tela::os::unset_env("TELA_OUTPUT_NAME");

    fs::path aborted_path;
    {
      on::ReservedPath tmp = on::reserve(on::Spec{root / "abort" / "ghost.png", "", {}}, still);
      aborted_path = tmp.path();
      check::require(fs::exists(aborted_path), "placeholder exists while reserved");
    }
    check::require(!fs::exists(aborted_path), "uncommitted 0-byte placeholder unlinked on abort");

    const fs::path race_dir = root / "race";
    constexpr int k_threads = 8, k_per_thread = 4;
    std::vector<fs::path> reserved_paths(k_threads * k_per_thread);
    std::vector<std::thread> workers;
    for (int t = 0; t < k_threads; ++t) {
      workers.emplace_back([&, t] {
        for (int k = 0; k < k_per_thread; ++k) {
          on::ReservedPath r = on::reserve(on::Spec{race_dir / "out.png", "", {}}, still);
          reserved_paths[std::size_t(t * k_per_thread + k)] = r.path();
          r.commit();
        }
      });
    }
    for (auto& w : workers) w.join();
    const std::set<fs::path> uniq(reserved_paths.begin(), reserved_paths.end());
    check::require(uniq.size() == reserved_paths.size(), "atomic O_EXCL race test produced unique paths");

    for (int i = 0; i < 256; ++i) {
      const std::uint64_t s = random_seed();
      check::require(s >= 1 && s <= 0xFFFFFFFFull, "random_seed clamped to 32-bit 1..4294967295");
    }

    check::require(!output_needs_ffmpeg(fs::path("out.png")), ".png does not need ffmpeg");
    check::require(!output_needs_ffmpeg(fs::path("out.PNG")), ".PNG does not need ffmpeg");
    check::require(!output_needs_ffmpeg(fs::path("latent.safetensors")), ".safetensors does not need ffmpeg");
    check::require(!output_needs_ffmpeg(fs::path("latent.SAFETENSORS")), ".SAFETENSORS does not need ffmpeg");
    check::require(output_needs_ffmpeg(fs::path("out.mp4")), ".mp4 needs ffmpeg");
    check::require(output_needs_ffmpeg(fs::path("out.mov")), ".mov needs ffmpeg");
    check::require(output_needs_ffmpeg(fs::path("out.jpg")), ".jpg needs ffmpeg");
    check::require(output_needs_ffmpeg(fs::path("out.jpeg")), ".jpeg needs ffmpeg");
    check::require(output_needs_ffmpeg(fs::path("out.webp")), ".webp needs ffmpeg");
    check::require(output_needs_ffmpeg(fs::path{}), "empty path needs ffmpeg");
    check::require(!output_needs_ffmpeg(on::preview(on::Spec{{}, "", root / "ffchk"}, on::Fields{.frames = 1})),
                   "default output with --frames 1 resolves to .png and does not need ffmpeg");
    check::require(output_needs_ffmpeg(on::preview(on::Spec{{}, "", root / "ffchk"}, on::Fields{.frames = 22})),
                   "default output with --frames 22 resolves to .mp4 and needs ffmpeg");
    check::require(output_needs_ffmpeg(on::preview(on::Spec{{}, "shot_%counter%.jpg", root / "ffchk"}, on::Fields{.frames = 1})),
                   "template with .jpg needs ffmpeg even for --frames 1");
  });
}
