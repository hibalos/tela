#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "serve.h"
#include "serve/auth.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
namespace auth = tela::serve::auth;
namespace serve = tela::serve;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;

void require_err(const std::string& label, const std::string& err, std::string_view needle) {
  require(!err.empty(), label + ": expected error, got none");
  require(err.find(needle) != std::string::npos,
          label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

void assert_401_response(const ClientResponse& res, std::string_view label) {
  require(res.status == 401, std::string(label) + ": expected 401, got " + std::to_string(res.status));
  require(res.header("WWW-Authenticate") == "Bearer",
          std::string(label) + ": missing WWW-Authenticate: Bearer");
  const nlohmann::json j = nlohmann::json::parse(res.body);
  require(j.is_object() && j.contains("error") && j["error"].is_object(),
          std::string(label) + ": missing error envelope");
  const auto& e = j["error"];
  require(e.at("type").get<std::string>() == "authentication_error",
          std::string(label) + ": error.type mismatch");
  require(e.at("code").get<std::string>() == "invalid_api_key",
          std::string(label) + ": error.code mismatch");
  require(!e.at("message").get<std::string>().empty(),
          std::string(label) + ": empty error.message");
}

void test_keys_match() {
  require(auth::keys_match("s3cret", "s3cret"), "exact key match");
  require(!auth::keys_match("s3cret", "s3creT"), "case mismatch rejected");
  require(!auth::keys_match("s3cre", "s3cret"), "short prefix rejected");
  require(!auth::keys_match("s3crett", "s3cret"), "extra suffix rejected");
  require(!auth::keys_match("", "s3cret"), "empty presented rejected");
  require(!auth::keys_match("s3cret", ""), "empty expected rejected");
  require(auth::keys_match("", ""), "empty matches empty");
  require(!auth::keys_match("aaaaaaab", "aaaaaaaa"), "trailing byte mismatch rejected");
  require(!auth::keys_match("baaaaaaa", "aaaaaaaa"), "leading byte mismatch rejected");
}

void test_presented_key() {
  require(auth::presented_key("from-x", "Bearer from-auth") == "from-x", "x-api-key takes precedence");

  require(auth::presented_key("", "Bearer tok") == "tok", "Bearer scheme");
  require(auth::presented_key("", "bearer tok") == "tok", "lowercase bearer scheme");
  require(auth::presented_key("", "BEARER tok") == "tok", "uppercase BEARER scheme");
  require(auth::presented_key("", "BeArEr tok") == "tok", "mixed-case BeArEr scheme");
  require(auth::presented_key("", "Bearer\ttok") == "tok", "tab separator after Bearer");

  require(auth::presented_key("  spaced  ", "") == "spaced", "x-api-key whitespace trimmed");
  require(auth::presented_key("", "  Bearer   tok  ") == "tok", "Bearer whitespace trimmed");

  require(auth::presented_key("", "").empty(), "empty headers yield empty key");
  require(auth::presented_key("   ", "").empty(), "whitespace x-api-key yields empty");
  require(auth::presented_key("", "Bearer").empty(), "bare Bearer yields empty");
  require(auth::presented_key("", "Bearer ").empty(), "Bearer with trailing space yields empty");
  require(auth::presented_key("", "Bearertok").empty(), "missing separator after Bearer rejected");
  require(auth::presented_key("", "Basic dXNlcjpwYXNz").empty(), "Basic scheme rejected");
  require(auth::presented_key("", "tok").empty(), "raw Authorization without scheme rejected");
  require(auth::presented_key("", "Bearer a.b-c_d") == "a.b-c_d", "punctuation preserved");
}

void test_route_needs_key() {
  for (const char* p : {"/v1/models", "/v1/models/h3-int4", "/v1/images/generations", "/v1/images/edits",
                        "/v1/images/img_1/content", "/v1/videos", "/v1/videos/vid_1",
                        "/v1/videos/vid_1/content", "/v1/videos/vid_1/events", "/v1/nope",
                        "/free", "/render"}) {
    require(auth::route_needs_key(p), std::string("route must require key: ") + p);
  }
  for (const char* p : {"/", "/index.html", "/health", "/livez", "/readyz", "/metrics",
                        "/v1", "/v10/models", "/api/v1/models", ""}) {
    require(!auth::route_needs_key(p), std::string("route must stay open: ") + p);
  }
}

void test_is_loopback_host() {
  for (const char* h : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LOCALHOST",
                        "  localhost  ", "::1", "[::1]"}) {
    require(auth::is_loopback_host(h), std::string("expected loopback: ") + h);
  }
  for (const char* h : {"0.0.0.0", "::", "192.168.1.10", "10.0.0.1", "example.com",
                        "127.", "127.0.0", "127.0.0.256", "127..0.1", "127.0.0.1.", ""}) {
    require(!auth::is_loopback_host(h), std::string("expected non-loopback: ") + h);
  }
}

void test_resolve_key_and_cli_validation() {
  const check::ScratchDir tmp("serve_auth_cli");
  const fs::path ok_file = tmp.dir / "api.key";
  const fs::path crlf_file = tmp.dir / "crlf.key";
  const fs::path empty_file = tmp.dir / "empty.key";
  const fs::path multi_file = tmp.dir / "multi.key";
  const fs::path missing_file = tmp.dir / "does_not_exist.key";
  check::write_text(ok_file, "file-secret-42\n");
  check::write_text(crlf_file, "  file-crlf-99 \r\n");
  check::write_text(empty_file, "  \r\n\t ");
  check::write_text(multi_file, "line1\nline2\n");

  require(auth::resolve_key(false, "", false, "", "").empty(), "no key leaves auth off");
  require(auth::resolve_key(false, "", false, "", "  env-key\n") == "env-key", "env fallback trimmed");
  require(auth::resolve_key(true, "inline-key", false, "", "env-key") == "inline-key", "inline overrides env");
  require(auth::resolve_key(false, "", true, ok_file.string(), "env-key") == "file-secret-42", "file overrides env");
  require(auth::resolve_key(false, "", true, crlf_file.string(), "") == "file-crlf-99", "file trailing CRLF trimmed");

  require_err("both flags",
              check::error_of([&] { (void)auth::resolve_key(true, "a", true, ok_file.string(), ""); }),
              "not both");
  require_err("empty inline",
              check::error_of([&] { (void)auth::resolve_key(true, "", false, "", "env-key"); }),
              "empty");
  require_err("whitespace inline",
              check::error_of([&] { (void)auth::resolve_key(true, "   \t ", false, "", ""); }),
              "empty");
  require_err("inline LF",
              check::error_of([&] { (void)auth::resolve_key(true, "abc\ndef", false, "", ""); }),
              "CR or LF");
  require_err("inline CR",
              check::error_of([&] { (void)auth::resolve_key(true, "abc\rdef", false, "", ""); }),
              "CR or LF");
  require_err("inline trailing LF",
              check::error_of([&] { (void)auth::resolve_key(true, "abc\n", false, "", ""); }),
              "CR or LF");
  require_err("missing key file",
              check::error_of([&] { (void)auth::resolve_key(false, "", true, missing_file.string(), ""); }),
              "cannot read --api-key-file");
  require_err("directory key file",
              check::error_of([&] { (void)auth::resolve_key(false, "", true, tmp.dir.string(), ""); }),
              "directory");
  require_err("empty key file",
              check::error_of([&] { (void)auth::resolve_key(false, "", true, empty_file.string(), ""); }),
              "empty");
  require_err("multiline key file",
              check::error_of([&] { (void)auth::resolve_key(false, "", true, multi_file.string(), ""); }),
              "newline");
  require_err("multiline env",
              check::error_of([&] { (void)auth::resolve_key(false, "", false, "", "a\nb"); }),
              "newline");

  {
    check::EnvGuard clear_key("TELA_API_KEY", "");
    require(tela::cli::parse_serve_args({}).api_key.empty(), "parse_serve_args default empty");
    require(tela::cli::parse_serve_args({"--api-key", "k1"}).api_key == "k1", "parse_serve_args --api-key");
    require(tela::cli::parse_serve_args({"--api-key-file", ok_file.string()}).api_key == "file-secret-42",
            "parse_serve_args --api-key-file");
    require_err("parse_serve_args both",
                check::error_of([&] {
                  (void)tela::cli::parse_serve_args({"--api-key", "k1", "--api-key-file", ok_file.string()});
                }),
                "not both");
    require_err("parse_serve_args empty inline",
                check::error_of([&] { (void)tela::cli::parse_serve_args({"--api-key", ""}); }),
                "empty");
  }
  {
    check::EnvGuard set_key("TELA_API_KEY", "from-env-77");
    require(tela::cli::parse_serve_args({}).api_key == "from-env-77", "parse_serve_args env fallback");
    require(tela::cli::parse_serve_args({"--api-key", "override"}).api_key == "override",
            "parse_serve_args flag overrides env");
    require_err("parse_serve_args empty inline still fails closed with env set",
                check::error_of([&] { (void)tela::cli::parse_serve_args({"--api-key="}); }),
                "empty");
  }

  require_err("Server rejects CRLF api_key",
              check::error_of([&] {
                serve::RenderBackend bad;
                serve::ServerOptions opts;
                opts.api_key = "bad\r\nkey";
                serve::Server srv(std::move(bad), std::move(opts));
              }),
              "api_key");

  const fs::path bin = tela::os::executable_dir() / (tela::os::k_is_windows ? "tela.exe" : "tela");
  require(fs::exists(bin), "missing tela binary at " + bin.string());

  auto expect_cli_fail = [&](const std::vector<std::string>& args, std::string_view needle,
                             const std::string& label) {
    const auto [code, out] = check::run_cli_subprocess(bin, args);
    require(code != 0, label + ": expected non-zero exit, got 0 out=" + out);
    require_err(label, out, needle);
  };
  expect_cli_fail({"serve", "--api-key", "a", "--api-key-file", ok_file.string()}, "not both",
                  "CLI both --api-key and --api-key-file");
  expect_cli_fail({"serve", "--api-key", ""}, "empty", "CLI empty --api-key");
  expect_cli_fail({"serve", "--api-key", "bad\nkey"}, "CR or LF", "CLI newline --api-key");
  expect_cli_fail({"serve", "--api-key-file", missing_file.string()}, "cannot read --api-key-file",
                  "CLI missing --api-key-file");
  expect_cli_fail({"serve", "--api-key-file", empty_file.string()}, "empty", "CLI empty --api-key-file");
  expect_cli_fail({"serve", "--api-key-file", multi_file.string()}, "newline", "CLI multiline --api-key-file");

  const auto [help_code, help_out] = check::run_cli_subprocess(bin, {"serve", "--help"});
  require(help_code == 0, "tela serve --help failed: " + help_out);
  require(help_out.find("--api-key") != std::string::npos &&
              help_out.find("--api-key-file") != std::string::npos &&
              help_out.find("TELA_API_KEY") != std::string::npos,
          "tela serve --help documents --api-key, --api-key-file, and TELA_API_KEY");
}

void test_live_http_auth() {
  const check::ScratchDir tmp("serve_auth_http");
  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);

  auto make_server_pair = [&](std::string api_key) {
    serve::RenderBackend b;
    b.default_model = "test-model.safetensors";
    b.list_models = [] {
      return nlohmann::json{{"object", "list"},
                            {"data", nlohmann::json::array({{{"id", "test-model.safetensors"}}})}};
    };
    b.vram_info = [] { return serve::VramInfo{8192, 24576}; };
    b.free_vram = [] { return serve::VramInfo{16384, 24576}; };
    b.render = [&](const tela::cli::RenderSpec& spec, const serve::RenderContext&) -> tela::cli::RenderResult {
      check::write_text(spec.out, fake_png);
      return {.out = spec.out, .frames = 1, .width = 64, .height = 64};
    };
    serve::ServerOptions opts;
    opts.work_dir = tmp.dir / (api_key.empty() ? "work_open" : "work_auth");
    opts.api_key = std::move(api_key);
    opts.cors_origin = "https://app.example.com";
    return std::pair<serve::RenderBackend, serve::ServerOptions>{std::move(b), std::move(opts)};
  };

  {
    auto [b, opts] = make_server_pair("");
    serve::Server open_srv(std::move(b), std::move(opts));
    open_srv.start();
    const int p = open_srv.port();
    require(tela::serve_test::get(p, "/v1/models").status == 200, "no-auth /v1/models 200");
    require(tela::serve_test::post(p, "/free", "").status == 200, "no-auth /free 200");
    require(tela::serve_test::get(p, "/health").status == 200, "no-auth /health 200");
    open_srv.stop();
  }

  const std::string key = "s3cret-key-99";
  auto [b, opts] = make_server_pair(key);
  serve::Server srv(std::move(b), std::move(opts));
  srv.start();
  const int port = srv.port();

  for (const char* path : {"/v1/models", "/v1/videos", "/v1/nope"}) {
    assert_401_response(tela::serve_test::get(port, path), std::string("unauth GET ") + path);
  }
  for (const char* path : {"/v1/images/generations", "/v1/videos", "/free", "/render"}) {
    assert_401_response(tela::serve_test::post(port, path, "{}"), std::string("unauth POST ") + path);
  }
  assert_401_response(tela::serve_test::del(port, "/v1/videos/vid_missing"),
                      "unauth DELETE /v1/videos/vid_missing");

  for (const char* bad : {"wrong", "", "s3cret-key-9", "s3cret-key-999", "S3cret-key-99"}) {
    const Header h{"x-api-key", bad};
    assert_401_response(tela::serve_test::get(port, "/v1/models", std::span<const Header>(&h, 1)),
                        std::string("bad x-api-key: ") + bad);
  }
  for (const char* bad_auth : {"Bearer", "Basic dXNlcjpwYXNz", "s3cret-key-99",
                               "Bearer wrong", "Bearer s3cret-key-9", "Bearer s3cret-key-999",
                               "Bearer S3cret-key-99"}) {
    const Header h{"Authorization", bad_auth};
    assert_401_response(tela::serve_test::get(port, "/v1/models", std::span<const Header>(&h, 1)),
                        std::string("bad Authorization: ") + bad_auth);
  }

  for (const std::string scheme : {"Bearer ", "bearer ", "BEARER ", "BeArEr ", "Bearer   "}) {
    const Header h{"Authorization", scheme + key};
    const auto r = tela::serve_test::get(port, "/v1/models", std::span<const Header>(&h, 1));
    require(r.status == 200, "valid Authorization scheme '" + scheme + "' returns 200");
  }

  for (const char* hdr : {"x-api-key", "X-API-Key"}) {
    const Header h{hdr, key};
    const auto r = tela::serve_test::get(port, "/v1/models", std::span<const Header>(&h, 1));
    require(r.status == 200, std::string("valid ") + hdr + " returns 200");
  }

  {
    const Header xk{"x-api-key", key};
    const Header bearer{"Authorization", "bearer " + key};
    const auto r_nope = tela::serve_test::get(port, "/v1/nope", std::span<const Header>(&xk, 1));
    require(r_nope.status == 404, "authenticated /v1/nope returns 404");

    const auto r_free =
        tela::serve_test::post(port, "/free", "", "application/json", std::span<const Header>(&xk, 1));
    require(r_free.status == 200, "authenticated POST /free returns 200");

    const auto r_img = tela::serve_test::post(port, "/v1/images/generations",
                                              R"({"prompt":"ok","size":"64x64"})", "application/json",
                                              std::span<const Header>(&bearer, 1));
    require(r_img.status == 200, "authenticated POST /v1/images/generations returns 200");

    const auto r_del =
        tela::serve_test::del(port, "/v1/videos/vid_missing", std::span<const Header>(&xk, 1));
    require(r_del.status == 404, "authenticated DELETE /v1/videos/vid_missing returns 404");
  }

  for (const char* open_path : {"/health", "/livez", "/readyz", "/metrics"}) {
    const auto r = tela::serve_test::get(port, open_path);
    require(r.status == 200, std::string("open route ") + open_path + " returns 200 without auth");
  }
  {
    const auto r_root = tela::serve_test::get(port, "/");
    require(r_root.status == 404, "/ stays unauthenticated (404, not 401)");
  }
  {
    const Header origin{"Origin", "https://app.example.com"};
    const auto r_opt =
        tela::serve_test::options(port, "/v1/models", std::span<const Header>(&origin, 1));
    require(r_opt.status == 204, "CORS OPTIONS preflight stays open");
    const std::string allow_hdrs =
        tela::parse::ascii_lower(r_opt.header("Access-Control-Allow-Headers"));
    require(allow_hdrs.find("authorization") != std::string::npos &&
                allow_hdrs.find("x-api-key") != std::string::npos,
            "CORS Access-Control-Allow-Headers includes authorization and x-api-key");
  }

  srv.stop();
}

}  // namespace

int main() {
  return check::run("serve_auth", [] {
    test_keys_match();
    test_presented_key();
    test_route_needs_key();
    test_is_loopback_host();
    test_resolve_key_and_cli_validation();
    test_live_http_auth();
  });
}
