#include "common/test_support.h"
#include "serve/multipart.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;

std::string build_part(std::string_view boundary, std::string_view headers,
                       std::string_view payload) {
    std::string out;
    out += "--";
    out += boundary;
    out += "\r\n";
    out += headers;
    out += "\r\n\r\n";
    out += payload;
    out += "\r\n";
    return out;
}

std::string read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "failed to open seed: " + path.string());
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

void test_boundary_parsing_and_rejection() {
    std::string b;
    std::string err;

    require(serve::MultipartForm::parse_boundary("multipart/form-data; boundary=abc123", b, err) &&
                b == "abc123",
            "plain boundary failed");
    require(serve::MultipartForm::parse_boundary("MULTIPART/FORM-DATA; charset=utf-8; BOUNDARY=\"q\\\"\\\\_b\"",
                                                 b, err) &&
                b == "q\"\\_b",
            "quoted escaped boundary failed");
    require(serve::MultipartForm::parse_boundary("multipart/form-data; boundary=" +
                                                     std::string(serve::k_max_boundary_bytes, 'x'),
                                                 b, err) &&
                b.size() == serve::k_max_boundary_bytes,
            "70-byte boundary must be accepted");

    require(!serve::MultipartForm::parse_boundary("application/json; boundary=abc", b, err),
            "non-multipart media type must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data", b, err),
            "missing boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=", b, err),
            "empty boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=\"\"", b, err),
            "empty quoted boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=" +
                                                      std::string(serve::k_max_boundary_bytes + 1, 'x'),
                                                  b, err),
            "71-byte boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=\"abc\r\ndef\"", b, err),
            "CRLF-injected boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=\"abc\ndef\"", b, err),
            "LF-injected boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=\"unclosed", b, err),
            "unclosed quoted boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=a; boundary=b", b, err),
            "duplicate boundary must fail");
    require(!serve::MultipartForm::parse_boundary("multipart/form-data; boundary=\"trail \"", b, err),
            "trailing space in boundary must fail");
}

void test_prefix_trap_and_bare_lf() {
    const std::string ct = "multipart/form-data; boundary=bnd";
    std::string body;
    body += "--bnd_extra\r\nignored preamble\r\n";
    body += build_part("bnd", "Content-Disposition: form-data; name=\"a\"",
                       "before\r\n--bnd_extra\r\nafter");
    body += "--bnd--\r\n";

    const serve::MultipartResult ok = serve::MultipartForm::parse(ct, body);
    require(ok.ok && ok.status == 200 && ok.form.size() == 1, "prefix trap should parse cleanly");
    require(ok.form.parts()[0].bytes() == "before\r\n--bnd_extra\r\nafter",
            "prefix trap inside payload must stay intact");

    const std::string bare_lf_open =
        "--bnd\nContent-Disposition: form-data; name=\"a\"\r\n\r\nval\r\n--bnd--\r\n";
    const serve::MultipartResult r1 = serve::MultipartForm::parse(ct, bare_lf_open);
    require(!r1.ok && r1.status == 400, "bare LF after opening boundary must reject");

    const std::string bare_lf_close =
        "--bnd\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nval\r\n--bnd--\n";
    const serve::MultipartResult r2 = serve::MultipartForm::parse(ct, bare_lf_close);
    require(!r2.ok && r2.status == 400, "bare LF after closing boundary must reject");

    const std::string bare_lf_hdr =
        "--bnd\r\nContent-Disposition: form-data; name=\"a\"\n\nval\r\n--bnd--\r\n";
    const serve::MultipartResult r3 = serve::MultipartForm::parse(ct, bare_lf_hdr);
    require(!r3.ok && r3.status == 400, "bare LF in part headers must reject");

    const std::string bare_lf_between =
        "--bnd\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nval\r\n"
        "--bnd\nContent-Disposition: form-data; name=\"b\"\r\n\r\nval2\r\n--bnd--\r\n";
    const serve::MultipartResult r4 = serve::MultipartForm::parse(ct, bare_lf_between);
    require(!r4.ok && r4.status == 400, "bare LF after mid-body boundary must reject");
}

void test_limits_parts_and_headers() {
    const std::string ct = "multipart/form-data; boundary=lim";
    std::string exact_parts;
    for (std::size_t i = 0; i < serve::k_max_parts; ++i) {
        exact_parts += build_part("lim",
                                  "Content-Disposition: form-data; name=\"p" + std::to_string(i) + "\"",
                                  "v");
    }
    exact_parts += "--lim--\r\n";
    const serve::MultipartResult ok_parts = serve::MultipartForm::parse(ct, exact_parts);
    require(ok_parts.ok && ok_parts.form.size() == serve::k_max_parts,
            "exact k_max_parts must succeed");

    std::string too_many = exact_parts.substr(0, exact_parts.size() - 9);
    too_many += build_part("lim", "Content-Disposition: form-data; name=\"overflow\"", "v");
    too_many += "--lim--\r\n";
    const serve::MultipartResult fail_parts = serve::MultipartForm::parse(ct, too_many);
    require(!fail_parts.ok && fail_parts.status == 413, "k_max_parts + 1 must fail with 413");

    const std::string base_hdr = "Content-Disposition: form-data; name=\"a\"\r\nX-Pad: ";
    const std::size_t max_pad = serve::k_max_part_header_bytes - base_hdr.size();
    const std::string ok_hdr_body =
        build_part("lim", base_hdr + std::string(max_pad, 'z'), "ok") + "--lim--\r\n";
    const serve::MultipartResult ok_hdr = serve::MultipartForm::parse(ct, ok_hdr_body);
    require(ok_hdr.ok && ok_hdr.form.size() == 1 && ok_hdr.form.parts()[0].bytes() == "ok",
            "exact 8 KiB part header must succeed");

    const std::string bad_hdr_body =
        build_part("lim", base_hdr + std::string(max_pad + 1, 'z'), "no") + "--lim--\r\n";
    const serve::MultipartResult bad_hdr = serve::MultipartForm::parse(ct, bad_hdr_body);
    require(!bad_hdr.ok && bad_hdr.status == 413, ">8 KiB part header must fail with 413");
}

void test_anti_quadratic_1mib_partial_boundary() {
    const std::string boundary = "tela_linear_boundary_123456";
    const std::string ct = "multipart/form-data; boundary=" + boundary;
    const std::string decoy = "\r\n--" + boundary + "_extra";
    std::string payload;
    payload.reserve((std::size_t{1} << 20) + 128);
    while (payload.size() < (std::size_t{1} << 20)) payload += decoy;

    std::string body = build_part(boundary, "Content-Disposition: form-data; name=\"big\"", payload);
    body += "--" + boundary + "--\r\n";

    const auto t0 = std::chrono::steady_clock::now();
    const serve::MultipartResult res = serve::MultipartForm::parse(ct, std::move(body));
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    require(res.ok && res.form.size() == 1, "1 MiB partial boundary payload must parse");
    require(res.form.parts()[0].bytes() == payload, "1 MiB payload bytes mismatch");
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    const double max_ms = 200.0;
#else
    const double max_ms = 20.0;
#endif
    require(elapsed_ms < max_ms,
            "anti-quadratic multipart scan exceeded budget: " + std::to_string(elapsed_ms) + " ms");
}

void test_binary_nul_repeated_keys_sniffing_and_filename_sanitization() {
    const std::string ct = "multipart/form-data; boundary=binb";
    static constexpr char k_nul_blob[] = "\x89PNG\r\n\x1A\n\x00\x01\x00\xFF\x00" "end";
    const std::string nul_blob(k_nul_blob, sizeof(k_nul_blob) - 1);
    static constexpr char k_raw_bin[] = "\x00\x01\x02\x03" "raw";
    const std::string raw_bin(k_raw_bin, sizeof(k_raw_bin) - 1);

    std::string body;
    body += build_part("binb",
                       "Content-Disposition: form-data; name=\"image[]\"; filename=\"../../etc/passwd\"\r\n"
                       "Content-Type: image/png",
                       nul_blob);
    body += build_part("binb",
                       "Content-Disposition: form-data; name=\"IMAGE[]\"; filename=\"C:\\\\tmp\\\\sub\\\\pic.jpg\"\r\n"
                       "Content-Type: image/jpeg",
                       "\xFF\xD8\xFF\xE0jpeg");
    body += build_part("binb", "Content-Disposition: form-data; name=\"ref\"", raw_bin);
    body += build_part("binb", "Content-Disposition: form-data; name=\"ref\"",
                       "data:image/png;base64,iVBORw0KGgo=");
    body += build_part("binb",
                       "Content-Disposition: form-data; name=\"empty_name\"; filename=\"..\"",
                       "plain text");
    body += "--binb--\r\n";

    const serve::MultipartResult res = serve::MultipartForm::parse(ct, std::move(body));
    require(res.ok && res.form.size() == 5, "expected 5 parts");

    const auto imgs = res.form.find_all_ci("image[]");
    require(imgs.size() == 2, "expected 2 repeated image[] parts");
    require(imgs[0]->has_filename && imgs[0]->filename == "passwd",
            "path traversal filename must sanitize to basename");
    require(imgs[0]->content_type == "image/png", "per-part Content-Type mismatch");
    require(imgs[0]->bytes().size() == nul_blob.size() && imgs[0]->bytes() == nul_blob,
            "embedded NUL binary payload must preserve every byte");
    require(imgs[0]->is_binary(), "PNG part must classify as binary");

    require(imgs[1]->has_filename && imgs[1]->filename == "pic.jpg",
            "Windows backslash path must sanitize to basename");
    require(imgs[1]->content_type == "image/jpeg", "second part Content-Type mismatch");

    const auto refs = res.form.find_all_ci("ref");
    require(refs.size() == 2, "expected 2 repeated ref parts");
    require(!refs[0]->has_filename && refs[0]->is_binary(),
            "binary-without-filename must be sniffed as binary");
    require(refs[0]->bytes() == raw_bin, "raw NUL binary bytes mismatch");
    require(!refs[1]->has_filename && !refs[1]->is_binary(),
            "data: URI text ref must not sniff as raw binary");

    require(res.form.parts()[4].has_filename && res.form.parts()[4].filename.empty(),
            "'..' filename must sanitize to empty");
    require(res.form.field_ci("REF") == std::optional<std::string_view>("data:image/png;base64,iVBORw0KGgo="),
            "field_ci must match case-insensitively with last-wins semantics");
    require(!res.form.field_ci("missing_key").has_value(), "field_ci missing key must be nullopt");
    require(serve::sanitize_filename("a/b/c\x01\x7f.png") == "c.png",
            "control characters in filename must be stripped");
}

void test_move_stability_sso_and_large_bodies() {
    auto make_and_move = [](std::string payload) {
        const std::string ct = "multipart/form-data; boundary=m";
        std::string body = build_part("m", "Content-Disposition: form-data; name=\"k\"", payload);
        body += "--m--\r\n";
        serve::MultipartResult r = serve::MultipartForm::parse(ct, std::move(body));
        require(r.ok && r.form.size() == 1, "parse failed");
        const char* ptr_before = r.form.parts()[0].bytes().data();
        serve::MultipartForm moved_ctor(std::move(r.form));
        require(moved_ctor.parts()[0].bytes().data() == ptr_before,
                "move-ctor relocated part bytes pointer");
        require(moved_ctor.parts()[0].bytes() == payload, "move-ctor corrupted bytes");

        serve::MultipartForm moved_assign;
        moved_assign = std::move(moved_ctor);
        require(moved_assign.parts()[0].bytes().data() == ptr_before,
                "move-assign relocated part bytes pointer");
        require(moved_assign.parts()[0].bytes() == payload, "move-assign corrupted bytes");

        const serve::MultipartPart detached_part = moved_assign.parts()[0];
        moved_assign = serve::MultipartForm{};
        require(detached_part.bytes().data() == ptr_before && detached_part.bytes() == payload,
                "MultipartPart must co-own body safely after form reset");
    };

    make_and_move("");
    make_and_move("x");
    make_and_move("small_sso_12");
    make_and_move(std::string(std::size_t{2} << 20, 'M'));
}

void test_prefix_truncation_loop() {
    const std::string ct = "multipart/form-data; boundary=trunc";
    std::string body;
    static constexpr char k_trunc_blob[] = "abc\x00" "def";
    body += build_part("trunc",
                       "Content-Disposition: form-data; name=\"a\"; filename=\"f.bin\"\r\n"
                       "Content-Type: application/octet-stream",
                       std::string_view(k_trunc_blob, sizeof(k_trunc_blob) - 1));
    body += build_part("trunc", "Content-Disposition: form-data; name=\"b\"", "");
    body += "--trunc--\r\n";

    const serve::MultipartResult full = serve::MultipartForm::parse(ct, body);
    require(full.ok && full.form.size() == 2 && full.form.parts()[1].bytes().empty(),
            "full payload must parse");

    const std::size_t no_crlf_close_len = body.size() - 2;
    for (std::size_t len = 0; len < body.size(); ++len) {
        const serve::MultipartResult r = serve::MultipartForm::parse(ct, body.substr(0, len));
        if (len == no_crlf_close_len) {
            require(r.ok && r.form.size() == 2, "closing boundary at EOF without trailing CRLF is valid");
        } else {
            require(!r.ok, "strict prefix len=" + std::to_string(len) + " must fail cleanly");
        }
    }
}

void test_replay_committed_corpus_seeds() {
    const fs::path dir = fs::path(TELA_FUZZ_CORPUS_DIR) / "multipart";
    require(fs::is_directory(dir), "missing multipart fuzz corpus dir");
    std::vector<fs::path> seeds;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) seeds.push_back(entry.path());
    }
    std::sort(seeds.begin(), seeds.end());
    require(seeds.size() >= 10, "expected >= 10 committed multipart corpus seeds");

    for (const fs::path& seed : seeds) {
        const std::string raw = read_bytes(seed);
        const std::size_t sep = raw.find("\r\n\r\n");
        require(sep != std::string::npos, "seed missing header/body split: " + seed.filename().string());
        const std::string ct = raw.substr(0, sep);
        const std::string body = raw.substr(sep + 4);
        const std::string name = seed.filename().string();
        const serve::MultipartResult res = serve::MultipartForm::parse(ct, body);
        if (name.starts_with("valid_")) {
            require(res.ok, "valid seed must pass: " + name + " (" + res.error + ")");
        } else if (name.starts_with("bad_")) {
            require(!res.ok, "bad seed must reject: " + name);
        }
    }
}

}  // namespace

int main() {
    return check::run("serve_multipart", [] {
        test_boundary_parsing_and_rejection();
        test_prefix_trap_and_bare_lf();
        test_limits_parts_and_headers();
        test_anti_quadratic_1mib_partial_boundary();
        test_binary_nul_repeated_keys_sniffing_and_filename_sanitization();
        test_move_stability_sso_and_large_bodies();
        test_prefix_truncation_loop();
        test_replay_committed_corpus_seeds();
    });
}
