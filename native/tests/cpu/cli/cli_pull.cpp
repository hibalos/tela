#include "common/test_support.h"
#include "pull.h"

#include "core/fetch.h"
#include "engine/options.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::EnvGuard;
using check::error_of;
using check::require;
using check::ScratchDir;
using check::write_text;
using cli::pull::Component;
using cli::pull::Item;
using cli::pull::Recipe;
using cli::pull::Variant;

namespace {

// sha256("abc"), the canonical one-block vector.
const std::string k_abc_sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

std::string sha(std::string tag) { return std::string(64 - tag.size(), '0') + tag; }

std::string fixture() {
  return R"({
  "recipes": {
    "test": {
      "description": "fixture",
      "license": {"name": "MIT", "url": "https://example.com/license"},
      "components": [
        {"name": "dit", "default": "int8", "auto": {"ada": "int4"}, "variants": [
          {"format": "int8", "repo": "org/repo", "path": "dit/int8.safetensors",
           "dest": "diffusion_models/int8.safetensors", "sha256": "PLACEHOLDER_A", "bytes": 1024},
          {"format": "int4", "repo": "org/repo", "path": "dit/int4.safetensors",
           "dest": "diffusion_models/int4.safetensors", "sha256": "PLACEHOLDER_B", "bytes": 512}
        ]},
        {"name": "text", "default": "int8", "variants": [
          {"format": "int8", "repo": "org/repo", "path": "text/int8.safetensors",
           "dest": "text_encoders/int8.safetensors", "sha256": "PLACEHOLDER_C", "bytes": 2048}
        ]}
      ]
    }
  }
})";
}

std::string replaced(std::string text, std::string_view needle, const std::string& value) {
  const std::size_t at = text.find(needle);
  require(at != std::string::npos, "fixture placeholder missing: " + std::string(needle));
  text.replace(at, needle.size(), value);
  return text;
}

std::string hashed_fixture(const std::string& a = sha("a"), const std::string& b = sha("b"),
                           const std::string& c = sha("c")) {
  std::string text = fixture();
  text = replaced(text, "PLACEHOLDER_A", a);
  text = replaced(text, "PLACEHOLDER_B", b);
  return replaced(text, "PLACEHOLDER_C", c);
}

std::string read_text_of(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  require(static_cast<bool>(in), "cannot open " + file.string());
  std::string out;
  char buf[4096];
  while (in.read(buf, sizeof buf) || in.gcount() > 0) out.append(buf, static_cast<std::size_t>(in.gcount()));
  return out;
}

std::string write_blob(const fs::path& path, std::size_t bytes, char fill = 'x') {
  write_text(path, std::string(bytes, fill));
  return fetch::sha256_file(path);
}

Variant variant_of(std::uint64_t bytes, std::string sha256) {
  Variant variant;
  variant.bytes = bytes;
  variant.sha256 = std::move(sha256);
  return variant;
}

}  // namespace

int main() {
  int status = 0;
  auto step = [&](const char* name, auto&& body) {
    const int code = check::run(name, body);
    status = code == 1 ? 1 : (status == 0 ? code : status);
  };

  step("parse_ok", [] {
    const std::vector<Recipe> recipes = cli::pull::parse_recipes(hashed_fixture());
    require(recipes.size() == 1 && recipes[0].name == "test", "one recipe");
    require(recipes[0].license_name == "MIT" && recipes[0].license_url == "https://example.com/license", "license");
    require(recipes[0].components.size() == 2 && recipes[0].components[0].name == "dit", "components");
    require(recipes[0].components[0].variants.size() == 2, "variants");
    require(recipes[0].components[0].variants[0].bytes == 1024, "byte count");
    const Recipe& recipe = cli::pull::find_recipe(recipes, "test");
    const Item dflt = cli::pull::select(recipe, recipe.components[0], "");
    require(dflt.variant != nullptr && dflt.variant->format == "int8", "default variant");
    const Item int4 = cli::pull::select(recipe, recipe.components[0], "int4");
    require(int4.variant->dest == "diffusion_models/int4.safetensors", "explicit variant");
    require(error_of([&] { cli::pull::select(recipe, recipe.components[0], "fp8"); }).find("available: int8|int4") !=
                std::string::npos,
            "unknown format lists the alternatives");
    require(error_of([&] { cli::pull::find_recipe(recipes, "nope"); }).find("known: test") != std::string::npos,
            "unknown recipe lists the known names");
  });

  step("recipe_rev", [] {
    const std::vector<Recipe> defaults = cli::pull::parse_recipes(hashed_fixture());
    require(defaults[0].components[0].variants[0].rev == "main", "rev defaults to main");
    const std::string pinned_sha = "8d84e5ea06fcb341efb78478c2f5a947452f34d9";
    std::string pinned = replaced(hashed_fixture(), "\"path\": \"text/int8.safetensors\"",
                                  "\"rev\": \"" + pinned_sha + "\", \"path\": \"text/int8.safetensors\"");
    const std::vector<Recipe> pinned_recipes = cli::pull::parse_recipes(pinned);
    require(pinned_recipes[0].components[1].variants[0].rev == pinned_sha, "an explicit rev is kept");
    Variant v;
    v.repo = "org/repo";
    v.path = "dit/x.safetensors";
    require(cli::pull::variant_url("", v) ==
                "https://huggingface.co/org/repo/resolve/main/dit/x.safetensors?download=true",
            "the default rev builds /resolve/main/");
    v.rev = "deadbeef";
    require(cli::pull::variant_url("https://hf.example", v) ==
                "https://hf.example/org/repo/resolve/deadbeef/dit/x.safetensors?download=true",
            "a pinned rev builds /resolve/<rev>/");
    std::string bad = replaced(hashed_fixture(), "\"path\": \"dit/int8.safetensors\"",
                               "\"rev\": \"main/../x\", \"path\": \"dit/int8.safetensors\"");
    require(error_of([&] { cli::pull::parse_recipes(bad); }).find(".rev") != std::string::npos,
            "a rev with separators is rejected");
  });

  step("pack_resolution", [] {
    const std::vector<Recipe> recipes = cli::pull::parse_recipes(hashed_fixture());
    const Recipe& recipe = cli::pull::find_recipe(recipes, "test");
    const Component& dit = recipe.components[0];
    const Component& text = recipe.components[1];
    require(dit.auto_pack.size() == 1 && dit.auto_pack[0].arch == "ada" && dit.auto_pack[0].format == "int4",
            "the auto pack is parsed");
    require(text.auto_pack.empty(), "a component without an auto map carries no pack");
    require(cli::pull::resolve_format(dit, "", "ada") == "int4", "the listed class takes the pack");
    require(cli::pull::resolve_format(dit, "", "ampere") == "int8", "an unlisted class keeps the default");
    require(cli::pull::resolve_format(dit, "", "") == "int8", "no pack requested keeps the default");
    require(cli::pull::resolve_format(dit, "int8", "ada") == "int8", "--quant wins over the pack");
    require(cli::pull::select(recipe, dit, cli::pull::resolve_format(dit, "", "ada")).variant->dest ==
                "diffusion_models/int4.safetensors",
            "the pack reaches a variant");
    require(cli::pull::arch_name(86) == "ampere" && cli::pull::arch_name(89) == "ada", "arch classes");
    require(cli::pull::arch_name(120) == "blackwell" && cli::pull::arch_name(75) == "turing", "arch classes 2");
    require(cli::pull::arch_name(80).empty(), "unsupported sm_80 keeps the default");
    require(cli::pull::arch_name(90).empty() && cli::pull::arch_name(100).empty(),
            "hopper and an unmapped blackwell part keep the default");
  });

  step("parse_rejects", [] {
    require(error_of([] { cli::pull::parse_recipes("{oops}"); }).find("not valid JSON") != std::string::npos, "bad json");
    require(error_of([] { cli::pull::parse_recipes("{}"); }).find("recipes") != std::string::npos, "no recipes map");

    require(error_of([] { cli::pull::parse_recipes(hashed_fixture(std::string(63, 'a'))); }).find("64 lowercase hex") !=
                std::string::npos,
            "short sha");

    require(error_of([] { cli::pull::parse_recipes(hashed_fixture(std::string(64, 'A'))); }).find("lowercase") !=
                std::string::npos,
            "uppercase sha");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"license\": {\"name\": \"MIT\", \"url\": \"https://example.com/license\"},\n", "");
              cli::pull::parse_recipes(text);
            }).find("license") != std::string::npos,
            "missing license");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"format\": \"int4\"", "\"format\": \"int8\"");
              cli::pull::parse_recipes(text);
            }).find("repeats format") != std::string::npos,
            "duplicate format");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"default\": \"int8\"", "\"default\": \"int2\"");
              cli::pull::parse_recipes(text);
            }).find("is not a variant") != std::string::npos,
            "default format must exist");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"bytes\": 512", "\"bytes\": 0");
              cli::pull::parse_recipes(text);
            }).find("positive integer") != std::string::npos,
            "zero bytes");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"dest\": \"diffusion_models/int4.safetensors\"",
                              "\"dest\": \"diffusion_models\\\\int4.safetensors\"");
              cli::pull::parse_recipes(text);
            }).find("'/' separators") != std::string::npos,
            "backslash dest");

    require(error_of([&] { cli::pull::parse_recipes(hashed_fixture(sha("a"), sha("b"), sha("c"))); }).empty(), "ok");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"ada\": \"int4\"", "\"hopper\": \"int4\"");
              cli::pull::parse_recipes(text);
            }).find("unknown architecture") != std::string::npos,
            "an unknown arch class is rejected");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"ada\": \"int4\"", "\"ada\": \"int2\"");
              cli::pull::parse_recipes(text);
            }).find("is not a variant") != std::string::npos,
            "a pack format must exist");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"repo\": \"org/repo\"", "\"repo\": \"org/re po\"");
              cli::pull::parse_recipes(text);
            }).find("owner/name") != std::string::npos,
            "repo with a space");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"repo\": \"org/repo\"", "\"repo\": \"org\"");
              cli::pull::parse_recipes(text);
            }).find("owner/name") != std::string::npos,
            "repo without an owner");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"path\": \"dit/int8.safetensors\"", "\"path\": \"../etc/passwd\"");
              cli::pull::parse_recipes(text);
            }).find(".path must be") != std::string::npos,
            "path with ..");

    require(error_of([] {
              std::string text = hashed_fixture();
              text = replaced(text, "\"path\": \"dit/int8.safetensors\"", "\"path\": \"dit//int8.safetensors\"");
              cli::pull::parse_recipes(text);
            }).find(".path must be") != std::string::npos,
            "path with an empty segment");
  });

  step("real_manifest", [] {
    const fs::path manifest = check::repo("native/presets/recipes.json");
    require(fs::is_regular_file(manifest), "shipped recipes.json is missing: " + manifest.string());
    const std::vector<Recipe> recipes = cli::pull::parse_recipes(read_text_of(manifest));
    require(!recipes.empty(), "shipped recipes.json declares no recipes");
    for (const Recipe& recipe : recipes) {
      require(!recipe.license_name.empty() && !recipe.license_url.empty(), "license of " + recipe.name);
      for (const Component& component : recipe.components)
        for (const Variant& variant : component.variants) {
          require(variant.bytes > 0, "byte count of " + variant.dest);
          require(variant.sha256.size() == 64, "sha256 of " + variant.dest);
          const fs::path child = cli::pull::child_path(fs::path("models-root"), variant.dest);
          require(child.parent_path() != fs::path("models-root"), "dest of " + variant.dest + " sits at the root");
        }
    }
  });

  step("https_and_curl_config", [] {
    require(fetch::is_https_url("https://huggingface.co"), "plain https is accepted");
    require(!fetch::is_https_url("http://huggingface.co"), "http is refused");
    require(!fetch::is_https_url("file:///etc/passwd"), "file scheme is refused");
    require(!fetch::is_https_url("smb://share/x"), "smb scheme is refused");
    require(!fetch::is_https_url("https://user:pass@host/x"), "credentials are refused");
    require(!fetch::is_https_url("https://host/x\nheader = \"X: y\""), "control characters are refused");
    require(error_of([] { fetch::build_curl_config("http://host/x", fetch::ParsedUrl::Host::huggingface); })
                .find("only https://") != std::string::npos,
            "build_curl_config refuses http");

    {
      const EnvGuard token("HF_TOKEN", "a\"b\\c");
      const std::string cfg = fetch::build_curl_config("https://host/x", fetch::ParsedUrl::Host::huggingface);
      require(cfg.find("url = \"https://host/x\"") != std::string::npos, "url is quoted");
      require(cfg.find("header = \"Authorization: Bearer a\\\"b\\\\c\"") != std::string::npos,
              "token is escaped inside -K - quotes: " + cfg);
    }
    {
      const EnvGuard token("HF_TOKEN", std::string("bad\ntoken"));
      const std::string cfg = fetch::build_curl_config("https://host/x", fetch::ParsedUrl::Host::huggingface);
      require(cfg.find("header") == std::string::npos, "a token with control characters is dropped: " + cfg);
    }
  });

  step("endpoint_rules", [] {
    require(cli::pull::endpoint("") == "https://huggingface.co", "default endpoint");
    require(cli::pull::endpoint("  https://hf-mirror.com//  ") == "https://hf-mirror.com", "trailing slashes trimmed");
    for (const std::string bad : {"http://mirror.example", "https://user@mirror.example",
                                  "https://mirror.example\nheader = \"X: y\""}) {
      const std::string message = error_of([&] { cli::pull::endpoint(bad); });
      require(message.find("https://") != std::string::npos, "endpoint refused: " + bad + " -> " + message);
    }
    for (const std::string bad : {"https://mirror.example/a b", "https://mirror.example?raw=1", "https://mirror.example#frag"}) {
      const std::string message = error_of([&] { cli::pull::endpoint(bad); });
      require(message.find("must not contain") != std::string::npos, "query, fragment and whitespace refused: " + bad);
    }
  });

  step("dest_safety", [] {
    const fs::path root = fs::temp_directory_path() / "tela_pull_root";
    require(cli::pull::child_path(root, "vae/x.safetensors") == root / "vae" / "x.safetensors", "nested dest");
    require(error_of([&] { cli::pull::child_path(root, "../escape.safetensors"); }).find("'..'") != std::string::npos,
            "leading ..");
    require(error_of([&] { cli::pull::child_path(root, "a/../../escape.safetensors"); }).find("'..'") != std::string::npos,
            "embedded ..");
    require(error_of([&] { cli::pull::child_path(root, "/etc/passwd"); }).find("relative") != std::string::npos,
            "posix absolute");
    require(error_of([&] { cli::pull::child_path(root, "C:/Windows/x.safetensors"); }).find("relative") != std::string::npos,
            "windows drive with a slash");
    require(error_of([&] { cli::pull::child_path(root, "C:Windows/x.safetensors"); }).find("relative") != std::string::npos,
            "windows drive-relative");
    require(error_of([&] { cli::pull::child_path(root, "C:\\Windows\\x.safetensors"); }).find("'/' separators") !=
                std::string::npos,
            "windows drive with a backslash");
    require(error_of([&] { cli::pull::child_path(root, "a\\..\\..\\escape.safetensors"); }).find("'/' separators") !=
                std::string::npos,
            "backslash escape");
    require(error_of([&] { cli::pull::child_path(root, "\\\\server\\share\\x.safetensors"); }).find("'/' separators") !=
                std::string::npos,
            "unc path");
  });

  step("digest_and_sizes", [] {
    ScratchDir dir("sha");
    const fs::path abc = dir.dir / "abc.bin";
    write_text(abc, "abc");
    require(fetch::sha256_file(abc) == k_abc_sha256, "sha256 of \"abc\" matches the vector");
    require(fetch::sha256_file(check::repo("native/tests/cpu/cli/cli_pull.cpp")).size() == 64, "64 hex digits");
    require(cli::pull::human_bytes(20ull * 1000 * 1000 * 1000).find("GB") != std::string::npos, "gigabytes");
    require(cli::pull::human_bytes(512ull * 1024).find("kB") != std::string::npos, "kilobytes");
  });

  step("existing_file_rules", [] {
    ScratchDir dir("exists");
    const fs::path good = dir.dir / "good.bin";
    const Variant variant = variant_of(8, write_blob(good, 8));
    require(cli::pull::existing_matches(variant, good), "a matching file is accepted");

    const fs::path empty = dir.dir / "empty.bin";
    write_text(empty, "");
    require(error_of([&] { cli::pull::existing_matches(variant, empty); }).find("empty") != std::string::npos,
            "a zero-byte file is refused instead of overwritten");

    const fs::path short_file = dir.dir / "short.bin";
    write_blob(short_file, 4);
    require(error_of([&] { cli::pull::existing_matches(variant, short_file); }).find("expected 8") != std::string::npos,
            "a wrong byte count is refused before hashing");

    const fs::path corrupt = dir.dir / "corrupt.bin";
    write_blob(corrupt, 8, 'y');
    require(error_of([&] { cli::pull::existing_matches(variant, corrupt); }).find("different sha256") !=
                std::string::npos,
            "a wrong sha256 is refused");

    const fs::path directory = dir.dir / "dirdest";
    fs::create_directories(directory);
    require(error_of([&] { cli::pull::existing_matches(variant, directory); }).find("not a regular file") !=
                std::string::npos,
            "a directory is refused");

    const fs::path link = dir.dir / "link.bin";
    std::error_code ec;
    fs::create_symlink(good, link, ec);
    if (!ec)
      require(error_of([&] { cli::pull::existing_matches(variant, link); }).find("not a regular file") !=
                  std::string::npos,
              "a symlink is refused");
    else
      std::printf("existing_file_rules: symlink skipped (%s)\n", ec.message().c_str());
  });

  step("part_verification", [] {
    ScratchDir dir("part");
    const Variant variant = variant_of(8, sha("c"));

    const fs::path short_part = dir.dir / "short.part";
    write_blob(short_part, 4);
    require(error_of([&] { cli::pull::verify_part(variant, short_part); }).find("expected 8") != std::string::npos,
            "a short part is refused");
    require(!fs::exists(short_part), "a short part is removed");

    const fs::path wrong_sha = dir.dir / "wrong.part";
    write_blob(wrong_sha, 8);
    require(error_of([&] { cli::pull::verify_part(variant, wrong_sha); }).find("sha256 mismatch") != std::string::npos,
            "a wrong sha256 is refused");
    require(!fs::exists(wrong_sha), "a wrong-sha part is removed");
  });

  step("cwd_hijack", [] {
    // A recipes.json planted in the working directory must never win over the exe-anchored search.
    ScratchDir dir("cwd");
    const fs::path hostile_presets = dir.dir / "presets" / "recipes.json";
    const fs::path hostile_native = dir.dir / "native" / "presets" / "recipes.json";
    fs::create_directories(hostile_presets.parent_path());
    fs::create_directories(hostile_native.parent_path());
    write_text(hostile_presets, R"({"recipes": {"hijack": {}}})");
    write_text(hostile_native, R"({"recipes": {"hijack": {}}})");

    const EnvGuard guard("TELA_RECIPES");
    const fs::path previous = fs::current_path();
    std::filesystem::path found;
    bool thrown = false;
    fs::current_path(dir.dir);
    try {
      found = cli::pull::recipes_path();
    } catch (const std::exception&) {
      thrown = true;
    }
    fs::current_path(previous);

    const fs::path planted_presets = fs::weakly_canonical(hostile_presets);
    const fs::path planted_native = fs::weakly_canonical(hostile_native);
    auto planted = [&](const fs::path& candidate) { return candidate == planted_presets || candidate == planted_native; };
    require(thrown || !planted(found), "recipes_path ignores ./presets and ./native/presets in the working directory");
    require(!planted(engine::find_data_file("recipes.json")), "find_data_file ignores the working directory too");
    require(engine::find_data_file("C:recipes.json", dir.dir / "bin").empty(), "a drive prefix is refused");
  });

  step("offline_refuses", [] {
    ScratchDir dir("offline");
    const fs::path recipes = dir.dir / "recipes.json";
    write_text(recipes, hashed_fixture());
    const EnvGuard guard("TELA_RECIPES", recipes.string());
    const fs::path models = dir.dir / "models";
    fs::create_directories(models);
    require(cli::pull::run({"--list"}) == 0, "--list exits 0");
    const std::string refused = error_of([&] { cli::pull::run({"--offline", "test", "--models", models.string()}); });
    require(refused.find("--offline") != std::string::npos, "offline refusal names --offline: " + refused);
    require(refused.find("kB") != std::string::npos, "offline refusal reports the missing size: " + refused);
    require(error_of([&] { cli::pull::run({"--offline", "--yes=false", "test", "--models", models.string()}); })
                .find("takes no value") != std::string::npos,
            "boolean flags reject =value");
    require(error_of([&] { cli::pull::run({"test", "--models", ""}); }).find("needs a directory") != std::string::npos,
            "an empty --models is rejected");
    require(error_of([&] { cli::pull::run({"test", "--gpu", "hopper"}); }).find("wanted auto, off or sm_<n>") !=
                std::string::npos,
            "--gpu rejects a non-arch value");
    require(error_of([&] { cli::pull::run({"test", "--gpu", "sm_99999999999999999999"}); })
                .find("wanted auto, off or sm_<n>") != std::string::npos,
            "--gpu rejects overflowing sm_<n> cleanly");
    require(error_of([&] { cli::pull::run({"test", "--gpu", "sm_0"}); }).find("wanted auto, off or sm_<n>") !=
                std::string::npos,
            "--gpu rejects non-positive sm_0");
    const std::string forced =
        error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "sm_89", "--models", models.string()}); });
    require(forced.find("--offline") != std::string::npos, "a pinned class reaches the same gate: " + forced);
    const std::string auto_upper =
        error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "AUTO", "--models", models.string()}); });
    require(auto_upper.find("--offline") != std::string::npos, "case-insensitive AUTO reaches offline gate: " + auto_upper);
    const std::string sm_upper =
        error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "SM_89", "--models", models.string()}); });
    require(sm_upper.find("--offline") != std::string::npos, "case-insensitive SM_89 reaches offline gate: " + sm_upper);
    const std::string off_flag =
        error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "off", "--models", models.string()}); });
    require(off_flag.find("--offline") != std::string::npos, "--gpu off reaches offline gate: " + off_flag);
  });

  step("offline_passes", [] {
    ScratchDir dir("present");
    const fs::path models = dir.dir / "models";
    const fs::path dit_int8 = models / "diffusion_models" / "int8.safetensors";
    const fs::path dit_int4 = models / "diffusion_models" / "int4.safetensors";
    const std::string hash_dit = write_blob(dit_int8, 1024, 'a');
    const std::string hash_dit_int4 = write_blob(dit_int4, 512, 'd');
    const std::string hash_text = write_blob(models / "text_encoders" / "int8.safetensors", 2048, 'b');
    const fs::path recipes = dir.dir / "recipes.json";
    write_text(recipes, hashed_fixture(hash_dit, hash_dit_int4, hash_text));
    const EnvGuard guard("TELA_RECIPES", recipes.string());

    fs::remove(dit_int4);
    require(cli::pull::run({"--offline", "test", "--models", models.string()}) == 0,
            "offline passes when every file on disk matches the manifest");
    require(cli::pull::run({"--offline", "test", "--gpu", "off", "--models", models.string()}) == 0,
            "--gpu off keeps recipe defaults");
    require(error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "SM_89", "--models", models.string()}); })
                .find("--offline") != std::string::npos,
            "SM_89 demands the ada int4 pack, not the int8 default");

    write_blob(dit_int4, 512, 'd');
    fs::remove(dit_int8);
    require(cli::pull::run({"--offline", "test", "--gpu", "SM_89", "--models", models.string()}) == 0,
            "case-insensitive SM_89 resolves the ada pack");
    require(error_of([&] { cli::pull::run({"--offline", "test", "--gpu", "off", "--models", models.string()}); })
                .find("--offline") != std::string::npos,
            "--gpu off still demands the int8 default");
  });

  return status;
}
