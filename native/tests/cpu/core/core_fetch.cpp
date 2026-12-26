#include "common/test_support.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

using check::require;
namespace fs = std::filesystem;
namespace fetch = tela::fetch;
namespace parse = tela::parse;

namespace {

using ScopedEnv = check::EnvGuard;

void test_is_url_and_parse_hf() {
  require(fetch::is_url("https://huggingface.co/org/repo/resolve/main/m.safetensors"), "https is_url");
  require(fetch::is_url("HTTPS://huggingface.co/org/repo/resolve/main/m.safetensors"), "HTTPS case-insensitive");
  require(fetch::is_url("http://huggingface.co/org/repo/resolve/main/m.safetensors"), "http is_url for rejection");
  require(fetch::is_url("hf://org/repo/m.safetensors"), "hf is_url");
  require(fetch::is_url("HF://org/repo/m.safetensors"), "HF case-insensitive");
  require(!fetch::is_url("local_model.safetensors"), "bare filename is not url");
  require(!fetch::is_url("/abs/path/model.safetensors"), "abs path is not url");
  require(!fetch::is_url("C:\\models\\model.safetensors"), "win path is not url");
  require(!fetch::is_url("file:///etc/passwd"), "file:// is not url");

  const fetch::ParsedUrl p1 =
      fetch::parse_url("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/foo.safetensors");
  require(p1.host == fetch::ParsedUrl::Host::huggingface, "hf host");
  require(p1.url == "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/foo.safetensors",
          "hf resolve url");
  require(p1.filename == "foo.safetensors", "hf resolve filename");

  const fetch::ParsedUrl p2 =
      fetch::parse_url("https://huggingface.co/Comfy-Org/MiniMax-H3/blob/v1.0/dir/my%20lora.safetensors?download=true#top");
  require(p2.url == "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/v1.0/dir/my%20lora.safetensors",
          "hf blob rewritten to resolve");
  require(p2.filename == "my lora.safetensors", "hf query stripped and %20 decoded");

  const fetch::ParsedUrl p3 = fetch::parse_url("hf://org/repo/sub/model.safetensors");
  require(p3.host == fetch::ParsedUrl::Host::huggingface, "hf:// host");
  require(p3.url == "https://huggingface.co/org/repo/resolve/main/sub/model.safetensors", "hf:// default main");
  require(p3.filename == "model.safetensors", "hf:// filename");

  const fetch::ParsedUrl p4 = fetch::parse_url("hf://org/repo@rev2/weights%20v2.safetensors?download=true");
  require(p4.url == "https://huggingface.co/org/repo/resolve/rev2/weights%20v2.safetensors", "hf://@rev");
  require(p4.filename == "weights v2.safetensors", "hf://@rev decoded filename");
}

void test_parse_civitai() {
  const fetch::ParsedUrl c1 = fetch::parse_url("https://civitai.com/models/2890588");
  require(c1.host == fetch::ParsedUrl::Host::civitai, "civitai host");
  require(c1.url == "https://civitai.com/api/v1/models/2890588", "civitai model api");
  require(c1.civitai_version_id.empty(), "civitai latest version empty");

  const fetch::ParsedUrl c2 =
      fetch::parse_url("https://civitai.com/models/2890588/cool-lora?modelVersionId=987654&foo=bar");
  require(c2.url == "https://civitai.com/api/v1/models/2890588", "civitai slug api");
  require(c2.civitai_version_id == "987654", "civitai version id from query");

  const fetch::ParsedUrl c3 = fetch::parse_url("https://civitai.com/models/2890588/");
  require(c3.url == "https://civitai.com/api/v1/models/2890588", "civitai trailing slash");

  const fetch::ParsedUrl c4 = fetch::parse_url("https://civitai.com/api/download/models/445566?type=Model&format=SafeTensor");
  require(c4.url == "https://civitai.com/api/v1/model-versions/445566", "civitai direct download api");
  require(c4.civitai_version_id == "445566", "civitai direct version id");

  const fetch::ParsedUrl c5 = fetch::parse_url("https://civitai.red/models/12345?modelVersionId=67890");
  require(c5.host == fetch::ParsedUrl::Host::civitai, "civitai.red host");
  require(c5.url == "https://civitai.red/api/v1/models/12345", "civitai.red api url");
  require(c5.civitai_version_id == "67890", "civitai.red version id");
}

void test_select_civitai_asset() {
  constexpr std::string_view k_sha =
      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  const std::string model_json = R"({
    "id": 2890588,
    "modelVersions": [
      {
        "id": 1002,
        "files": [
          {"name": "preview.zip", "primary": true, "downloadUrl": "https://civitai.com/api/download/models/1002?type=Archive"},
          {"name": "latest.safetensors", "primary": false, "downloadUrl": "https://civitai.com/api/download/models/1002", "hashes": {"SHA256": "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"}}
        ]
      },
      {
        "id": 1001,
        "files": [
          {"name": "other.safetensors", "primary": false, "downloadUrl": "https://civitai.com/api/download/models/1001?a=1"},
          {"name": "primary_v1.safetensors", "primary": true, "downloadUrl": "https://cdn.civitai.red/api/download/models/1001"}
        ]
      }
    ]
  })";

  const fetch::CivitaiAsset a1 = fetch::select_civitai_asset(model_json, "");
  require(a1.filename == "latest.safetensors", "prefers safetensors over non-safetensors primary");
  require(a1.download_url == "https://civitai.com/api/download/models/1002", "latest url");
  require(a1.sha256_hex == k_sha, "lowercased 64-hex sha256");

  const fetch::CivitaiAsset a2 = fetch::select_civitai_asset(model_json, "1001");
  require(a2.filename == "primary_v1.safetensors", "selects matching modelVersionId and primary safetensors");
  require(a2.download_url == "https://cdn.civitai.red/api/download/models/1001", "civitai.red subdomain allowed");
  require(a2.sha256_hex.empty(), "missing sha256 leaves empty");

  const std::string version_json = R"({
    "id": 445566,
    "files": [
      {"name": "model_v3.safetensors", "primary": true, "downloadUrl": "https://civitai.com/api/download/models/445566", "hashes": {"SHA256": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"}}
    ]
  })";
  const fetch::CivitaiAsset a3 = fetch::select_civitai_asset(version_json, "445566");
  require(a3.filename == "model_v3.safetensors", "model-versions single object");
  require(a3.sha256_hex == std::string(64, 'f'), "model-versions sha256");

  require(!check::error_of([&] { (void)fetch::select_civitai_asset(model_json, "9999"); }).empty(),
          "unknown modelVersionId throws");
  require(!check::error_of([] {
            (void)fetch::select_civitai_asset(
                R"({"files":[{"name":"../evil.safetensors","primary":true,"downloadUrl":"https://civitai.com/api/download/models/1"}]})",
                "");
          }).empty(),
          "traversal filename in Civitai JSON throws");
  for (std::string_view bad_dl : {
           "http://civitai.com/api/download/models/1",
           "https://evil.com/api/download/models/1",
           "https://127.0.0.1/api/download/models/1",
           "https://civitai.com.evil.com/api/download/models/1",
           "https://notcivitai.com/api/download/models/1",
           "https://civitai.com@evil.com/api/download/models/1",
       }) {
    const std::string body =
        R"({"files":[{"name":"a.safetensors","primary":true,"downloadUrl":")" + std::string(bad_dl) + R"("}]})";
    require(!check::error_of([&] { (void)fetch::select_civitai_asset(body, ""); }).empty(),
            "off-host/invalid Civitai downloadUrl rejected: " + std::string(bad_dl));
  }
}

void test_security_rejections() {
  const std::vector<std::string_view> bad_urls = {
      "",
      "http://huggingface.co/org/repo/resolve/main/m.safetensors",
      "file:///etc/passwd",
      "ftp://huggingface.co/org/repo/resolve/main/m.safetensors",
      "https://evil.com/org/repo/resolve/main/m.safetensors",
      "https://127.0.0.1/org/repo/resolve/main/m.safetensors",
      "https://169.254.169.254/latest/meta-data/",
      "https://huggingface.co.evil.com/org/repo/resolve/main/m.safetensors",
      "https://huggingface.co@evil.com/org/repo/resolve/main/m.safetensors",
      "https://user:pass@huggingface.co/org/repo/resolve/main/m.safetensors",
      "https://huggingface.co/org/repo/resolve/main/m.safetensors\r\nX-Inject: 1",
      "https://huggingface.co/org/repo/resolve/main/m.safetensors\nheader = evil",
      "https://huggingface.co/org/repo",
      "https://huggingface.co/org/repo/tree/main/loras",
      "hf://org/repo",
      "hf://org/repo/",
      "hf://org/repo/../secret.safetensors",
      "https://huggingface.co/org/repo/resolve/main/..%2Fsecret.safetensors",
      "https://civitai.com/models/notdigits",
      "https://civitai.com/models/12345?modelVersionId=abc",
      "https://civitai.com/api/download/models/123..45",
      "https://civitai.com/user/profile",
  };
  for (std::string_view u : bad_urls) {
    const std::string err = check::error_of([&] { (void)fetch::parse_url(u); });
    require(!err.empty(), "expected rejection for URL: " + std::string(u));
  }

  std::string nul_url = "https://huggingface.co/org/repo/resolve/main/a.safetensors";
  nul_url.push_back('\0');
  nul_url += "b";
  require(!check::error_of([&] { (void)fetch::parse_url(nul_url); }).empty(), "NUL in URL rejected");

  const std::vector<std::string_view> bad_names = {
      "", ".", "..", "a/b.safetensors", "a\\b.safetensors", "C:evil.safetensors", "bad\nname", "bad\rname",
  };
  for (std::string_view n : bad_names) {
    require(!check::error_of([&] { (void)fetch::sanitize_filename(n); }).empty(),
            "expected sanitize_filename rejection for: " + std::string(n));
  }
  std::string nul_name = "ok";
  nul_name.push_back('\0');
  require(!check::error_of([&] { (void)fetch::sanitize_filename(nul_name); }).empty(), "NUL in filename rejected");
}

void test_cache_offline_and_comfy_readonly() {
  check::ScratchDir scratch("core_fetch_cache");
  const ScopedEnv guard_hf("HF_HOME", "off"), guard_hfc("HF_HUB_CACHE", "off");
  const fs::path root_primary = scratch.dir / "primary";
  const fs::path root_comfy = scratch.dir / "comfy";
  const fs::path cached = root_comfy / "loras" / "cached_lora.safetensors";
  check::write_text(cached, "stub");

  const std::vector<parse::ModelRoot> roots = {
      {root_primary, "tela"},
      {root_comfy, "comfyui"},
  };

  {
    const fetch::ScopedOffline offline(true);
    const fs::path hit = parse::resolve_model(
        parse::path_from_utf8("https://huggingface.co/org/repo/resolve/main/loras/cached_lora.safetensors"),
        "loras", roots, "lora", true, false);
    require(hit == cached, "cached HF URL resolves locally even under ScopedOffline(true)");

    const fs::path hit_hf = parse::resolve_model(
        parse::path_from_utf8("hf://org/repo/cached_lora.safetensors"), "loras", roots, "lora", true, false);
    require(hit_hf == cached, "cached hf:// URL resolves locally even under ScopedOffline(true)");

    const std::string err = check::error_of([&] {
      (void)parse::resolve_model(
          parse::path_from_utf8("https://huggingface.co/org/repo/resolve/main/uncached_model.safetensors"),
          "diffusion_models", roots, "checkpoint", true, false);
    });
    require(err.find("offline") != std::string::npos || err.find("TELA_OFFLINE") != std::string::npos,
            "uncached URL blocked under ScopedOffline(true), got: " + err);

    const std::string http_err = check::error_of([&] {
      (void)parse::resolve_model(
          parse::path_from_utf8("http://huggingface.co/org/repo/resolve/main/m.safetensors"),
          "diffusion_models", roots, "checkpoint", true, false);
    });
    require(http_err.find("https://") != std::string::npos, "http:// rejected via resolve_model, got: " + http_err);
  }

  {
    const fs::path tela_writable = scratch.dir / "tela_writable";
    const fs::path in_writable = tela_writable / "loras" / "in_tela_only.safetensors";
    check::write_text(in_writable, "stub");
    const std::string writable_str = parse::utf8_from_path(tela_writable);
    const ScopedEnv env_models("TELA_MODELS", writable_str.c_str());
    const std::vector<parse::ModelRoot> comfy_only = {{root_comfy, "comfyui"}};
    const fetch::ScopedOffline offline(true);
    const fs::path resolved = fetch::resolve_url("hf://org/repo/in_tela_only.safetensors", "loras", comfy_only, "lora", false);
    require(resolved == in_writable, "comfyui-only roots route write_base to writable TELA_MODELS, never comfyui");
    require(!fs::exists(root_comfy / "loras" / "in_tela_only.safetensors"), "comfyui root stays untouched");

    const fs::path hf_home = scratch.dir / "hf_home";
    const fs::path hf_snap = hf_home / "hub" / "models--org--repo" / "snapshots" / "deadbeef";
    const fs::path hf_snap_v2 = hf_home / "hub" / "models--org--repo" / "snapshots" / "cafebabe";
    const fs::path hf_file = hf_snap / "diffusion_models" / "cached_hf.safetensors";
    const fs::path hf_file_v2 = hf_snap_v2 / "diffusion_models" / "cached_hf.safetensors";
    const fs::path hf_file_sp = hf_snap / "dit" / "my model.safetensors";
    check::write_text(hf_file, "hf_stub_main");
    check::write_text(hf_file_v2, "hf_stub_v2");
    check::write_text(hf_file_sp, "hf_stub_space");
    check::write_text(hf_home / "hub" / "models--org--repo" / "refs" / "main", "deadbeef\n");
    check::write_text(hf_home / "hub" / "models--org--repo" / "refs" / "v2", "cafebabe\n");

    const fs::path hf_nomain = hf_home / "hub" / "models--org--branchonly" / "snapshots" / "111111";
    check::write_text(hf_nomain / "m.safetensors", "branch_only");

    const std::string hf_home_str = parse::utf8_from_path(hf_home);
    const ScopedEnv env_hf("HF_HOME", hf_home_str.c_str()), env_hfc("HF_HUB_CACHE", "");

    const std::vector<parse::ModelRoot> hf_only = {{hf_snap, "hf_cache"}};
    const std::vector<parse::ModelRoot> roots_with_hf = {{root_primary, "tela"}, {root_comfy, "comfyui"}, {hf_snap, "hf_cache"}};
    require(fetch::resolve_url("hf://org/repo/in_tela_only.safetensors", "loras", hf_only, "lora", false) == in_writable,
            "hf_cache-only roots route write_base to writable TELA_MODELS, never hf_cache");
    require(fetch::resolve_url("hf://org/repo/diffusion_models/cached_hf.safetensors", "diffusion_models", roots_with_hf, "checkpoint", false) == hf_file,
            "hf:// URL hits local HuggingFace Hub cache under ScopedOffline(true)");
    require(fetch::resolve_url("hf://org/repo@v2/diffusion_models/cached_hf.safetensors", "diffusion_models", roots_with_hf, "checkpoint", false) == hf_file_v2,
            "hf://@v2 resolves exact @v2 snapshot even when roots includes hf_cache main");
    require(fetch::resolve_url("https://huggingface.co/org/repo/resolve/v2/diffusion_models/cached_hf.safetensors",
                               "diffusion_models", roots_with_hf, "checkpoint", false) == hf_file_v2,
            "https://huggingface.co/resolve/v2 hits exact @v2 snapshot");
    require(fetch::resolve_url("https://huggingface.co/org/repo/resolve/main/dit/my%20model.safetensors",
                               "diffusion_models", roots_with_hf, "checkpoint", false) == hf_file_sp,
            "URL-decoded %20 path hits local HF Hub cache");
    require(!check::error_of([&] {
              (void)fetch::resolve_url("hf://other-org/other-repo/diffusion_models/cached_hf.safetensors",
                                       "diffusion_models", roots_with_hf, "checkpoint", false);
            }).empty(),
            "different HF repo is never hijacked by bare filename in hf_cache root");
    require(!check::error_of([&] {
              (void)fetch::resolve_url("https://huggingface.co/org/branchonly/resolve/main/m.safetensors",
                                       "diffusion_models", roots_with_hf, "checkpoint", false);
            }).empty(),
            "explicit /resolve/main does not silently fall back to unrelated snapshot when refs/main is absent");
    const std::vector<parse::ModelRoot> iso = {{root_primary, "explicit"}};
    require(!check::error_of([&] {
              (void)fetch::resolve_url("hf://org/repo/diffusion_models/cached_hf.safetensors", "diffusion_models", iso, "checkpoint", false);
            }).empty(),
            "--models isolation prevents HF URL from reading global HF Hub cache");
  }

  const auto toks = parse::split_colon_modifiers(
      "https://huggingface.co/org/repo/resolve/main/up.safetensors:x2:vae=hf://org/repo/vae.safetensors");
  require(toks.size() == 3, "split_colon_modifiers preserves URL schemes");
  require(toks[0] == "https://huggingface.co/org/repo/resolve/main/up.safetensors", "first token is full URL");
  require(toks[1] == "x2", "second token is scale");
  require(toks[2] == "vae=hf://org/repo/vae.safetensors", "third token keeps hf:// scheme");
}

void test_download_verification() {
  check::ScratchDir scratch("core_fetch_verify");
  for (std::string_view payload : {"<!DOCTYPE html><html><body>Login</body></html>",
                                   "  \n<HTML><head></head></HTML>",
                                   "\xEF\xBB\xBF<html>login</html>"}) {
    const fs::path part = scratch.dir / "gated.safetensors.part";
    check::write_text(part, payload);
    const std::string err = check::error_of([&] { fetch::verify_downloaded_file(part, "gated.safetensors"); });
    require(err.find("HTML") != std::string::npos && err.find("CIVITAI_TOKEN") != std::string::npos,
            "HTML disguised as safetensors rejected, got: " + err);
    require(!fs::exists(part), "HTML .part file removed on rejection");
  }

  const fs::path empty_part = scratch.dir / "zero.safetensors.part";
  check::write_text(empty_part, "");
  const std::string empty_err = check::error_of([&] { fetch::verify_downloaded_file(empty_part, "zero.safetensors"); });
  require(empty_err.find("empty") != std::string::npos, "0-byte safetensors rejected, got: " + empty_err);
  require(!fs::exists(empty_part), "0-byte .part file removed on rejection");

  const fs::path gguf_part = scratch.dir / "gated.gguf.part";
  check::write_text(gguf_part, "<!doctype html>login");
  require(!check::error_of([&] { fetch::verify_downloaded_file(gguf_part, "gated.gguf"); }).empty(),
          "HTML disguised as gguf rejected");
  require(!fs::exists(gguf_part), "HTML gguf .part removed");

  const fs::path bin_part = scratch.dir / "real.safetensors.part";
  const std::string valid_hdr = std::string("\x3c\x00\x00\x00\x00\x00\x00\x00{}", 10);
  check::write_text(bin_part, valid_hdr);
  fetch::verify_downloaded_file(bin_part, "real.safetensors");
  require(fs::exists(bin_part), "valid safetensors starting with 0x3c ('<') passes");

  const fs::path html_other = scratch.dir / "notes.html.part";
  check::write_text(html_other, "<!DOCTYPE html>");
  fetch::verify_downloaded_file(html_other, "notes.html");
  require(fs::exists(html_other), "non-weight filename is not rejected");
}

}

int main() {
  return check::run("core_fetch", [] {
    test_is_url_and_parse_hf();
    test_parse_civitai();
    test_select_civitai_asset();
    test_security_rejections();
    test_cache_offline_and_comfy_readonly();
    test_download_verification();
  });
}
