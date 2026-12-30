#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/base64.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::MultipartPart;
using tela::serve_test::SseClient;
using tela::serve_test::SseFrame;

void write_bytes_file(const fs::path& path, std::string_view data) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    if (!data.empty()) {
        require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite failed");
    }
    require(std::fclose(fp) == 0, "fclose failed");
}

std::string read_bytes_file(const fs::path& path) {
    tela::os::FileReader reader(path);
    std::string out;
    std::array<std::byte, 4096> buf{};
    for (;;) {
        const std::size_t n = reader.read_some(buf);
        if (n == 0) break;
        out.append(reinterpret_cast<const char*>(buf.data()), n);
    }
    return out;
}

void test_full_route_contract() {
    std::mutex mu;
    std::condition_variable cv;
    bool hold_video = false;
    bool video_entered = false;
    bool release_video = false;
    std::string remix_seen_source_bytes;
    std::vector<std::string> log_lines;
    std::mutex log_mu;

    serve::RenderBackend backend;
    backend.gpu_name = "RTX-Contract";
    backend.default_model = "h3_mini";
    backend.preload_codecs = true;
    backend.list_models = [] {
        return nlohmann::json{
            {"object", "list"},
            {"data",
             nlohmann::json::array({
                 {{"id", "h3_mini"}, {"object", "model"}, {"owned_by", "tela"}},
                 {{"id", "flux_test.safetensors"}, {"object", "model"}, {"owned_by", "tela"}},
             })},
        };
    };
    backend.list_refmods = [] {
        return nlohmann::json{
            {"object", "list"},
            {"data", nlohmann::json::array({{{"id", "char_a"}, {"object", "refmod"}, {"bytes", 4096}}})},
        };
    };
    backend.residency = [] {
        serve::ResidencyInfo ri{};
        ri.has_aux_stages = true;
        ri.preload_requested = true;
        ri.aux_resident = true;
        ri.aux_tier = tela::os::HostTier::host_pinned;
        ri.host_resident_bytes = 123456;
        return ri;
    };
    backend.vram_info = [] { return serve::VramInfo{18000, 24000}; };
    backend.free_vram = [] { return serve::VramInfo{23000, 24000}; };
    backend.render_image = [](const serve::ImageRenderRequest& req, const serve::RenderContext&) {
        const std::string payload =
            req.is_edit ? ("EDITED_PNG:" + std::to_string(req.refs.size())) : "GEN_PNG_BYTES";
        write_bytes_file(req.output_path, payload);
        return serve::ImageRenderResult{req.width > 0 ? req.width : 128,
                                        req.height > 0 ? req.height : 128, req.output_path, 2.5};
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req,
                               const serve::RenderContext& ctx) {
        if (req.prompt == "fail_me") {
            throw std::runtime_error("intentional render failure");
        }
        if (req.remixed_from_video_id.has_value()) {
            const std::string src = req.payload_json.value("remix_source_path", "");
            require(!src.empty(), "remix_source_path must be present");
            const std::string data = read_bytes_file(tela::parse::path_from_utf8(src));
            {
                std::lock_guard lk(mu);
                remix_seen_source_bytes = data;
            }
        }
        {
            std::lock_guard lk(mu);
            if (hold_video) {
                video_entered = true;
                cv.notify_all();
            }
        }
        serve::PreviewFrame pf;
        pf.png = std::make_shared<const std::string>("\x89PNG\r\n\x1A\nPREVIEW");
        pf.step = 3;
        pf.steps = 10;
        pf.width = 64;
        pf.height = 64;
        ctx.on_preview(std::move(pf));
        ctx.on_progress(42);
        {
            std::unique_lock lk(mu);
            if (hold_video) {
                cv.wait(lk, [&] { return release_video || ctx.check_cancelled(); });
            }
        }
        if (ctx.check_cancelled()) throw std::runtime_error("cancelled");
        const std::string mp4 = "MP4_PAYLOAD_" + req.prompt;
        write_bytes_file(req.output_path, mp4);
        return serve::VideoRenderResult{24, 320, 240, 12.0, 8.0, 2.0, 1.0, 1.0, false, {}};
    };
    backend.render_legacy = [](const serve::LegacyRenderRequest& req, const serve::RenderContext&) {
        return serve::LegacyRenderResult{req.out, 8, 64, 64, 4.0, 2.0, 1.0, 0.5, 0.5, true};
    };

    serve::ServerOptions cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.api_key = "secret-key-123";
    cfg.cors_origin = "https://studio.example";
    cfg.log_format = "json";
    cfg.log_sink = [&](std::string_view line) {
        std::lock_guard lk(log_mu);
        log_lines.emplace_back(line);
    };
    cfg.max_body_mb = 1;
    cfg.initially_ready = false;
    cfg.allow_legacy_render = false;

    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const Header auth_hdr{"Authorization", "BeArEr secret-key-123"};
    const Header ct_json{"Content-Type", "application/json"};
    const Header req_id_hdr{"X-Request-Id", "req-custom-42"};

    const ClientResponse opt = tela::serve_test::request(
        port, "OPTIONS", "/v1/videos", std::span<const Header>(&req_id_hdr, 1));
    require(opt.status == 204, "OPTIONS must return 204");
    require(opt.header("Access-Control-Allow-Origin") == "https://studio.example",
            "OPTIONS CORS header mismatch");
    require(opt.header("X-Request-Id") == "req-custom-42", "OPTIONS X-Request-Id echo");

    const ClientResponse livez = tela::serve_test::request(port, "GET", "/livez");
    require(livez.status == 200, "GET /livez 200");
    require(nlohmann::json::parse(livez.body)["alive"].get<bool>(), "/livez alive=true");

    const ClientResponse readyz_loading = tela::serve_test::request(port, "GET", "/readyz");
    require(readyz_loading.status == 503, "/readyz must return 503 while loading");
    require(readyz_loading.header("Retry-After") == "2", "/readyz loading Retry-After: 2");
    require(nlohmann::json::parse(readyz_loading.body)["status"] == "loading",
            "/readyz status == loading");

    server.set_ready(true);
    const ClientResponse readyz_ok = tela::serve_test::request(port, "GET", "/readyz");
    require(readyz_ok.status == 200, "/readyz must return 200 when ready");
    require(nlohmann::json::parse(readyz_ok.body)["ready"].get<bool>(), "/readyz ready=true");

    const ClientResponse health = tela::serve_test::request(port, "GET", "/health");
    require(health.status == 200, "/health 200");
    const auto health_j = nlohmann::json::parse(health.body);
    require(health_j["vram_loaded"].get<bool>(), "/health vram_loaded=true");
    require(health_j["preload_codecs"].get<bool>(), "/health preload_codecs=true");
    require(health_j["residency"]["aux_resident"].get<bool>(), "/health residency.aux_resident");
    require(health_j["residency"]["aux_tier"] == "host_pinned", "/health residency.aux_tier");

    const ClientResponse unauth = tela::serve_test::request(port, "GET", "/v1/models");
    require(unauth.status == 401, "missing auth must return 401");
    require(unauth.header("WWW-Authenticate") == "Bearer", "401 WWW-Authenticate: Bearer");
    require(nlohmann::json::parse(unauth.body)["error"]["code"] == "invalid_api_key",
            "401 error.code == invalid_api_key");

    const std::array<Header, 2> x_api_precedence_bad = {
        Header{"x-api-key", "wrong-key"},
        Header{"Authorization", "Bearer secret-key-123"},
    };
    require(tela::serve_test::request(port, "GET", "/v1/models", x_api_precedence_bad).status == 401,
            "x-api-key must take precedence over Authorization Bearer");

    const std::array<Header, 2> x_api_precedence_good = {
        Header{"x-api-key", "secret-key-123"},
        Header{"Authorization", "Bearer wrong-key"},
    };
    require(tela::serve_test::request(port, "GET", "/v1/models", x_api_precedence_good).status == 200,
            "valid x-api-key must override bad Authorization Bearer");

    const ClientResponse models = tela::serve_test::request(
        port, "GET", "/v1/models", std::span<const Header>(&auth_hdr, 1));
    require(models.status == 200, "GET /v1/models 200");
    require(nlohmann::json::parse(models.body)["data"].size() == 2, "2 models listed");

    const ClientResponse model_hit = tela::serve_test::request(
        port, "GET", "/v1/models/flux_test", std::span<const Header>(&auth_hdr, 1));
    require(model_hit.status == 200, "GET /v1/models/flux_test 200");
    require(nlohmann::json::parse(model_hit.body)["id"] == "flux_test.safetensors",
            "model suffix lookup");

    const ClientResponse model_miss = tela::serve_test::request(
        port, "GET", "/v1/models/nonexistent", std::span<const Header>(&auth_hdr, 1));
    require(model_miss.status == 404, "missing model 404");
    require(nlohmann::json::parse(model_miss.body)["error"]["code"] == "model_not_found",
            "model_not_found code");

    const ClientResponse refmods = tela::serve_test::request(
        port, "GET", "/v1/refmods", std::span<const Header>(&auth_hdr, 1));
    require(refmods.status == 200, "GET /v1/refmods 200");
    require(nlohmann::json::parse(refmods.body)["data"][0]["id"] == "char_a", "refmod char_a");

    const ClientResponse free_res = tela::serve_test::request(
        port, "POST", "/free", std::span<const Header>(&auth_hdr, 1));
    require(free_res.status == 200, "POST /free 200");
    const auto free_j = nlohmann::json::parse(free_res.body);
    require(free_j["ok"].get<bool>() && free_j["vram_free_mb"] == 23000, "POST /free payload");

    const std::array<Header, 3> auth_json_reqid = {auth_hdr, ct_json, req_id_hdr};
    const ClientResponse img_b64 = tela::serve_test::request(
        port, "POST", "/v1/images/generations", auth_json_reqid,
        R"({"prompt":"sun","size":"128x128","response_format":"b64_json"})");
    require(img_b64.status == 200, "images/generations b64_json 200");
    require(img_b64.header("X-Request-Id") == "req-custom-42", "X-Request-Id echoed");
    const auto img_b64_j = nlohmann::json::parse(img_b64.body);
    require(tela::base64::decode_string(img_b64_j["data"][0]["b64_json"].get<std::string>()) ==
                "GEN_PNG_BYTES",
            "b64_json payload parity");

    const ClientResponse img_url = tela::serve_test::request(
        port, "POST", "/v1/images/generations", auth_json_reqid,
        R"({"prompt":"moon","response_format":"url"})");
    require(img_url.status == 200, "images/generations url 200");
    const std::string url = nlohmann::json::parse(img_url.body)["data"][0]["url"].get<std::string>();
    const std::size_t path_pos = url.find("/v1/images/");
    require(path_pos != std::string::npos, "image url path present");
    const ClientResponse img_dl = tela::serve_test::request(
        port, "GET", url.substr(path_pos), std::span<const Header>(&auth_hdr, 1));
    require(img_dl.status == 200, "GET /v1/images/{id}/content 200");
    require(img_dl.header("Content-Length") == std::to_string(std::string_view("GEN_PNG_BYTES").size()),
            "image content Content-Length");
    require(img_dl.body == "GEN_PNG_BYTES", "streamed image content bytes");

    const std::string data_uri =
        "data:image/png;base64," + tela::base64::encode(std::string_view("\x89PNG\r\n\x1A\nIMG"));
    const ClientResponse edit_json = tela::serve_test::request(
        port, "POST", "/v1/images/edits", auth_json_reqid,
        nlohmann::json{{"prompt", "edit"}, {"image", data_uri}}.dump());
    require(edit_json.status == 200, "POST /v1/images/edits JSON 200");
    require(tela::base64::decode_string(
                nlohmann::json::parse(edit_json.body)["data"][0]["b64_json"].get<std::string>()) ==
                "EDITED_PNG:1",
            "edit JSON ref count");

    const std::array<MultipartPart, 3> mp_parts = {{
        {"prompt", "", "", "edit mp"},
        {"image[]", "a.png", "image/png", "\x89PNG\r\n\x1A\nAAA"},
        {"image[]", "b.png", "image/png", "\x89PNG\r\n\x1A\nBBB"},
    }};
    const auto [mp_ct, mp_body] = tela::serve_test::build_multipart(mp_parts);
    const std::array<Header, 2> mp_hdrs = {auth_hdr, Header{"Content-Type", mp_ct}};
    const ClientResponse edit_mp =
        tela::serve_test::request(port, "POST", "/v1/images/edits", mp_hdrs, mp_body);
    require(edit_mp.status == 200, "POST /v1/images/edits multipart 200");
    require(tela::base64::decode_string(
                nlohmann::json::parse(edit_mp.body)["data"][0]["b64_json"].get<std::string>()) ==
                "EDITED_PNG:2",
            "edit multipart 2 refs");

    {
        std::lock_guard lk(mu);
        hold_video = true;
        video_entered = false;
        release_video = false;
    }
    const ClientResponse v_create = tela::serve_test::request(
        port, "POST", "/v1/videos", auth_json_reqid, R"({"prompt":"clip1","size":"320x240"})");
    require(v_create.status == 202, "POST /v1/videos MUST return strictly 202");
    const std::string vid1 = nlohmann::json::parse(v_create.body)["id"].get<std::string>();

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return video_entered; }),
                "vid1 did not enter render_video");
    }

    const ClientResponse v_poll = tela::serve_test::request(
        port, "GET", "/v1/videos/" + vid1, std::span<const Header>(&auth_hdr, 1));
    require(v_poll.status == 200, "GET /v1/videos/{id} 200");
    require(v_poll.header("openai-poll-after-ms") == "1000",
            "active video must send openai-poll-after-ms: 1000");

    const ClientResponse v_content_409 = tela::serve_test::request(
        port, "GET", "/v1/videos/" + vid1 + "/content", std::span<const Header>(&auth_hdr, 1));
    require(v_content_409.status == 409, "in-progress video content must return 409");
    require(v_content_409.header("x-should-retry") == "false", "409 x-should-retry: false");

    const ClientResponse v_preview = tela::serve_test::request(
        port, "GET", "/v1/videos/" + vid1 + "/preview", std::span<const Header>(&auth_hdr, 1));
    require(v_preview.status == 200, "GET /v1/videos/{id}/preview 200");
    require(v_preview.header("Cache-Control") == "no-store", "preview Cache-Control: no-store");
    require(v_preview.header("X-Tela-Preview-Step") == "3", "X-Tela-Preview-Step");
    require(v_preview.header("X-Tela-Preview-Steps") == "10", "X-Tela-Preview-Steps");
    require(v_preview.header("X-Tela-Preview-Seq") == "1", "X-Tela-Preview-Seq");
    require(v_preview.body == "\x89PNG\r\n\x1A\nPREVIEW", "preview PNG body");

    SseClient sse =
        SseClient::open(port, "/v1/videos/" + vid1 + "/events", std::span<const Header>(&auth_hdr, 1));
    require(sse.response_head().status == 200, "SSE 200");
    const std::optional<SseFrame> ev0 = sse.next_frame();
    require(ev0.has_value() && ev0->event == "progress", "initial SSE progress event");

    {
        std::lock_guard lk(mu);
        release_video = true;
    }
    cv.notify_all();

    bool saw_completed = false;
    for (int i = 0; i < 8; ++i) {
        const std::optional<SseFrame> ev = sse.next_frame();
        if (!ev.has_value()) break;
        if (ev->event == "completed") {
            saw_completed = true;
            break;
        }
    }
    require(saw_completed, "SSE must emit terminal completed event");
    require(!sse.next_frame(1000).has_value(), "SSE must clean-FIN after completed event");
    sse.close();

    const ClientResponse v_content_200 = tela::serve_test::request(
        port, "GET", "/v1/videos/" + vid1 + "/content", std::span<const Header>(&auth_hdr, 1));
    require(v_content_200.status == 200, "completed video content 200");
    require(v_content_200.body == "MP4_PAYLOAD_clip1", "completed video content payload");
    require(v_content_200.header("Content-Length") == std::to_string(v_content_200.body.size()),
            "completed video Content-Length");

    {
        std::lock_guard lk(mu);
        hold_video = true;
        video_entered = false;
        release_video = false;
    }
    const ClientResponse v_remix = tela::serve_test::request(
        port, "POST", "/v1/videos/" + vid1 + "/remix", auth_json_reqid,
        R"({"prompt":"remix1"})");
    require(v_remix.status == 202, "POST /v1/videos/{id}/remix must return 202");
    const std::string vid_remix = nlohmann::json::parse(v_remix.body)["id"].get<std::string>();

    const ClientResponse del_src = tela::serve_test::request(
        port, "DELETE", "/v1/videos/" + vid1, std::span<const Header>(&auth_hdr, 1));
    require(del_src.status == 200, "DELETE source video while remix is active/queued");
    require(nlohmann::json::parse(del_src.body)["deleted"].get<bool>(), "deleted=true");

    {
        std::lock_guard lk(mu);
        release_video = true;
        hold_video = false;
    }
    cv.notify_all();

    SseClient remix_sse = SseClient::open(port, "/v1/videos/" + vid_remix + "/events",
                                          std::span<const Header>(&auth_hdr, 1));
    bool remix_done = false;
    for (int i = 0; i < 8; ++i) {
        const auto ev = remix_sse.next_frame();
        if (!ev.has_value()) break;
        if (ev->event == "completed") {
            remix_done = true;
            break;
        }
    }
    require(remix_done, "remix job must complete cleanly after source DELETE (ref_pins TOCTOU)");
    remix_sse.close();
    {
        std::lock_guard lk(mu);
        require(remix_seen_source_bytes == "MP4_PAYLOAD_clip1",
                "remix job must read intact pinned source artifact after source DELETE");
    }

    const ClientResponse v_fail = tela::serve_test::request(
        port, "POST", "/v1/videos", auth_json_reqid, R"({"prompt":"fail_me"})");
    require(v_fail.status == 202, "fail_me enqueue 202");
    const std::string vid_fail = nlohmann::json::parse(v_fail.body)["id"].get<std::string>();
    SseClient fail_sse = SseClient::open(port, "/v1/videos/" + vid_fail + "/events",
                                         std::span<const Header>(&auth_hdr, 1));
    bool saw_failed = false;
    for (int i = 0; i < 8; ++i) {
        const auto ev = fail_sse.next_frame();
        if (!ev.has_value()) break;
        if (ev->event == "failed") {
            saw_failed = true;
            break;
        }
    }
    require(saw_failed, "failed job SSE event");
    fail_sse.close();

    const ClientResponse fail_content = tela::serve_test::request(
        port, "GET", "/v1/videos/" + vid_fail + "/content", std::span<const Header>(&auth_hdr, 1));
    require(fail_content.status == 400, "failed video content must return 400");
    require(nlohmann::json::parse(fail_content.body)["error"]["code"] == "video_failed",
            "failed video error code == video_failed");

    const ClientResponse list_p1 = tela::serve_test::request(
        port, "GET", "/v1/videos?limit=1&order=asc", std::span<const Header>(&auth_hdr, 1));
    require(list_p1.status == 200, "GET /v1/videos?limit=1&order=asc 200");
    const auto p1_j = nlohmann::json::parse(list_p1.body);
    require(p1_j["data"].size() == 1 && p1_j["has_more"].get<bool>(), "page 1 has_more=true");
    const std::string after_id = p1_j["last_id"].get<std::string>();
    const ClientResponse list_p2 = tela::serve_test::request(
        port, "GET", "/v1/videos?limit=10&order=asc&after=" + after_id,
        std::span<const Header>(&auth_hdr, 1));
    require(list_p2.status == 200, "page 2 200");
    require(nlohmann::json::parse(list_p2.body)["data"].size() == 1, "page 2 has remaining 1 job");

    const ClientResponse del_missing = tela::serve_test::request(
        port, "DELETE", "/v1/videos/vid_missing", std::span<const Header>(&auth_hdr, 1));
    require(del_missing.status == 404, "DELETE missing video 404");

    const ClientResponse legacy_off = tela::serve_test::request(
        port, "POST", "/render", auth_json_reqid, R"({"out":"a.mp4"})");
    require(legacy_off.status == 404, "POST /render disabled must return 404");

    const ClientResponse m405 = tela::serve_test::request(
        port, "DELETE", "/v1/models", std::span<const Header>(&auth_hdr, 1));
    require(m405.status == 405, "DELETE /v1/models must return 405");
    require(m405.header("Allow") == "GET", "405 Allow: GET");

    const ClientResponse m404 = tela::serve_test::request(
        port, "GET", "/v1/does_not_exist", std::span<const Header>(&auth_hdr, 1));
    require(m404.status == 404, "unknown path must return 404");

    const ClientResponse vid_obj_ref = tela::serve_test::request(
        port, "POST", "/v1/videos", auth_json_reqid,
        nlohmann::json{{"prompt", "objref"}, {"refs", {{"data", data_uri}}}}.dump());
    require(vid_obj_ref.status == 202, "POST /v1/videos must accept single-object JSON ref");
    const std::string vid_obj_id = nlohmann::json::parse(vid_obj_ref.body)["id"].get<std::string>();
    SseClient obj_sse = SseClient::open(port, "/v1/videos/" + vid_obj_id + "/events",
                                        std::span<const Header>(&auth_hdr, 1));
    for (int i = 0; i < 8; ++i) {
        const auto ev = obj_sse.next_frame();
        if (!ev.has_value() || ev->event == "completed" || ev->event == "failed") break;
    }
    obj_sse.close();

    const ClientResponse vid_u64_ovf = tela::serve_test::request(
        port, "POST", "/v1/videos", auth_json_reqid,
        R"({"prompt":"ovf","width":18446744073709551615,"height":64})");
    require(vid_u64_ovf.status == 400, "unsigned uint64 overflow in width must return 400");

    const std::string big_free(serve::k_control_max_body_bytes + 1024, 'x');
    const ClientResponse free_413 =
        tela::serve_test::request(port, "POST", "/free", std::span<const Header>(&auth_hdr, 1), big_free);
    require(free_413.status == 413, "POST /free > 64 KiB must early-reject with 413");

    const std::string big_vid((std::size_t{1} << 20) + 1024, 'y');
    const ClientResponse vid_413 =
        tela::serve_test::request(port, "POST", "/v1/videos", auth_json_reqid, big_vid);
    require(vid_413.status == 413, "POST /v1/videos > max_body_mb must early-reject with 413");

    const ClientResponse metrics = tela::serve_test::request(port, "GET", "/metrics");
    require(metrics.status == 200, "GET /metrics 200");
    require(metrics.body.find("tela_jobs_queued") != std::string::npos, "tela_jobs_queued");
    require(metrics.body.find("tela_jobs_active") != std::string::npos, "tela_jobs_active");
    require(metrics.body.find("tela_requests_total") != std::string::npos, "tela_requests_total");
    require(metrics.body.find("tela_job_duration_seconds") != std::string::npos,
            "tela_job_duration_seconds");
    require(metrics.body.find("tela_active_connections") != std::string::npos,
            "tela_active_connections");
    require(metrics.body.find("tela_work_dir_bytes") != std::string::npos, "tela_work_dir_bytes");

    {
        std::lock_guard lk(log_mu);
        require(!log_lines.empty(), "structured JSON log sink must receive request logs");
        const auto parsed_log = nlohmann::json::parse(log_lines.back());
        require(parsed_log.contains("req_id") && parsed_log.contains("status") &&
                    parsed_log.contains("wall_ms"),
                "JSON request log fields");
    }

    server.stop();
}

void test_legacy_render_enabled_delete_409_and_concurrent_idempotent_stop() {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool release = false;

    serve::RenderBackend backend;
    backend.render_video = [&](const serve::VideoRenderRequest& req,
                               const serve::RenderContext& ctx) {
        {
            std::lock_guard lk(mu);
            entered = true;
        }
        cv.notify_all();
        {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return release || ctx.check_cancelled(); });
        }
        if (ctx.check_cancelled()) throw std::runtime_error("cancelled");
        write_bytes_file(req.output_path, "OK");
        return serve::VideoRenderResult{8, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };
    backend.render_legacy = [](const serve::LegacyRenderRequest& req, const serve::RenderContext&) {
        return serve::LegacyRenderResult{req.out, 12, 128, 128, 3.0, 1.5, 0.5, 0.5, 0.5, false};
    };

    serve::ServerOptions cfg;
    cfg.allow_legacy_render = true;
    cfg.allow_cancel_in_progress = false;
    cfg.reactor_shards = 2;
    cfg.parse_threads = 3;
    cfg.io_threads = 3;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse leg = tela::serve_test::request(
        port, "POST", "/render", std::span<const Header>(&ct_json, 1), R"({"out":"demo.mp4"})");
    require(leg.status == 200, "enabled POST /render must return 200");
    require(leg.header("Deprecation") == "true", "POST /render Deprecation: true");
    require(nlohmann::json::parse(leg.body)["ok"].get<bool>(), "POST /render ok=true");

    const ClientResponse created = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1), R"({"prompt":"busy"})");
    require(created.status == 202, "POST /v1/videos 202");
    const std::string vid_id = nlohmann::json::parse(created.body)["id"].get<std::string>();
    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered; }),
                "busy video did not enter");
    }
    const ClientResponse del_409 = tela::serve_test::request(port, "DELETE", "/v1/videos/" + vid_id);
    require(del_409.status == 409, "DELETE in_progress when cancel disabled must return 409");
    require(del_409.header("x-should-retry") == "false", "DELETE 409 x-should-retry: false");

    std::atomic<bool> traffic_stop{false};
    std::barrier traffic_ready(2);
    std::thread traffic([&] {
        traffic_ready.arrive_and_wait();
        while (!traffic_stop.load(std::memory_order_acquire)) {
            try {
                (void)tela::serve_test::raw_exchange(
                    port, "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                    true, 200);
            } catch (...) {
            }
        }
    });
    traffic_ready.arrive_and_wait();

    std::barrier stop_barrier(4);
    std::vector<std::thread> stoppers;
    stoppers.reserve(4);
    for (int i = 0; i < 4; ++i) {
        stoppers.emplace_back([&] {
            stop_barrier.arrive_and_wait();
            server.stop();
        });
    }
    {
        std::lock_guard lk(mu);
        release = true;
    }
    cv.notify_all();
    for (std::thread& t : stoppers) t.join();
    traffic_stop.store(true, std::memory_order_release);
    traffic.join();

    require(server.phase() == serve::ServerPhase::stopped,
            "concurrent idempotent stop() must leave server stopped");
    server.stop();
}

void test_store_image_work_cap_evicts_and_never_starves_videos() {
    constexpr std::size_t k_img_bytes = 700u << 10;
    const std::string img_payload(k_img_bytes, 'I');

    serve::RenderBackend backend;
    backend.render_image = [&](const serve::ImageRenderRequest& req, const serve::RenderContext&) {
        write_bytes_file(req.output_path, img_payload);
        return serve::ImageRenderResult{64, 64, req.output_path, 1.0};
    };
    backend.render_video = [](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
        write_bytes_file(req.output_path, "VID_SMALL");
        return serve::VideoRenderResult{8, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };

    serve::ServerOptions cfg;
    cfg.max_work_mb = 1;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const Header ct_json{"Content-Type", "application/json"};
    auto extract_img_id = [](const ClientResponse& resp) {
        const std::string url = nlohmann::json::parse(resp.body)["data"][0]["url"].get<std::string>();
        const std::size_t p = url.find("/v1/images/");
        require(p != std::string::npos, "missing /v1/images/ prefix");
        const std::size_t start = p + std::string_view("/v1/images/").size();
        const std::size_t end = url.find("/content", start);
        require(end != std::string::npos, "missing /content suffix");
        return url.substr(start, end - start);
    };

    const ClientResponse r1 = tela::serve_test::request(
        port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"img1","response_format":"url"})");
    require(r1.status == 200, "img1 200");
    const std::string id1 = extract_img_id(r1);

    serve::ImagePin pin1 = server.jobs().pin_image(id1);
    require(static_cast<bool>(pin1), "pin_image(id1) must succeed");
    const fs::path img1_path = pin1.pin.local_path();

    const ClientResponse r2 = tela::serve_test::request(
        port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"img2","response_format":"url"})");
    require(r2.status == 200, "img2 200 under tight max_work_mb");
    const std::string id2 = extract_img_id(r2);

    const ClientResponse get1 = tela::serve_test::request(port, "GET", "/v1/images/" + id1 + "/content");
    require(get1.status == 404, "evicted img1 must return 404 to new requests");
    require(fs::exists(img1_path), "pinned img1 file must survive eviction until ImagePin releases");
    require(server.jobs().stats().pinned_orphan_bytes == k_img_bytes,
            "evicted pinned img1 must be accounted in pinned_orphan_bytes");

    pin1.pin.release();
    require(server.jobs().stats().pinned_orphan_bytes == 0,
            "releasing pin1 must clear pinned_orphan_bytes");
    require(server.jobs().stats().live_bytes == k_img_bytes,
            "only img2 remains live under 1 MiB work cap");

    const ClientResponse get2 = tela::serve_test::request(port, "GET", "/v1/images/" + id2 + "/content");
    require(get2.status == 200 && get2.body.size() == k_img_bytes, "img2 remains downloadable");

    const ClientResponse r3 = tela::serve_test::request(
        port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"img3","response_format":"url"})");
    require(r3.status == 200, "img3 200");
    require(server.jobs().stats().total_work_bytes() <= (std::size_t{1} << 20),
            "store_image must enforce max_work_mb cap");

    const ClientResponse vid = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"never_starved"})");
    require(vid.status == 202, "stored images must NEVER starve POST /v1/videos under max_work_mb");
    const std::string vid_id = nlohmann::json::parse(vid.body)["id"].get<std::string>();
    SseClient sse = SseClient::open(port, "/v1/videos/" + vid_id + "/events");
    bool completed = false;
    for (int i = 0; i < 8; ++i) {
        const auto ev = sse.next_frame();
        if (!ev.has_value()) break;
        if (ev->event == "completed") {
            completed = true;
            break;
        }
    }
    require(completed, "video after image eviction must complete cleanly");
    sse.close();

    server.stop();

    check::TempDir stopped_tmp("tela_stopped_img");
    const fs::path orphan_path = stopped_tmp.child("after_stop.png");
    write_bytes_file(orphan_path, "ORPHAN");
    server.jobs().store_image("img_after_stop", orphan_path, 6, "image/png");
    require(!fs::exists(orphan_path), "store_image after stop() must unlink file immediately");
    require(!static_cast<bool>(server.jobs().pin_image("img_after_stop")),
            "store_image after stop() must not retain artifact");
}

void test_image_streaming_guards_disconnect_and_stalled_reader() {
    auto parse_sse_events = [](const std::string& body) {
        std::vector<nlohmann::json> out;
        for (std::size_t pos = 0; (pos = body.find("data: ", pos)) != std::string::npos;) {
            const std::size_t end = body.find('\n', pos);
            const std::string line =
                end == std::string::npos ? body.substr(pos + 6) : body.substr(pos + 6, end - pos - 6);
            out.push_back(nlohmann::json::parse(line));
            if (end == std::string::npos) break;
            pos = end;
        }
        return out;
    };

    const Header ct_json{"Content-Type", "application/json"};

    {
        std::mutex mu;
        std::condition_variable cv;
        bool endless = false;
        int stopped = 0;
        std::atomic<int> render_calls{0};
        const auto preview_png = std::make_shared<const std::string>("preview_png");

        serve::RenderBackend backend;
        backend.default_model = "image-test";
        backend.render_image = [&](const serve::ImageRenderRequest& req,
                                   const serve::RenderContext& ctx) {
            render_calls.fetch_add(1, std::memory_order_acq_rel);
            if (req.prompt == "invalid") {
                throw tela::parse::ValidationError("bad \xff path", "size");
            }
            if (req.prompt == "zero_steps") {
                if (ctx.on_preview) {
                    ctx.on_preview(serve::PreviewFrame{preview_png, 0, 4, 8, 8, 1});
                    ctx.on_preview(serve::PreviewFrame{preview_png, 0, 0, 8, 8, 2});
                    ctx.on_preview(serve::PreviewFrame{preview_png, 0, -2, 8, 8, 3});
                    ctx.on_preview(serve::PreviewFrame{preview_png, -1, 4, 8, 8, 4});
                    ctx.on_preview(serve::PreviewFrame{preview_png, 4, 4, 8, 8, 5});
                    ctx.on_preview(serve::PreviewFrame{preview_png, 3, 4, 8, 8, 6});
                }
                write_bytes_file(req.output_path, "final");
                return serve::ImageRenderResult{64, 32, req.output_path, 1.0};
            }
            for (int step = 0;; ++step) {
                if (ctx.on_preview) {
                    ctx.on_preview(serve::PreviewFrame{preview_png, step % 4, 4, 8, 8,
                                                       static_cast<std::uint64_t>(step)});
                }
                if (ctx.on_progress) ctx.on_progress(step);
                if (ctx.check_cancelled()) {
                    {
                        std::lock_guard lk(mu);
                        ++stopped;
                    }
                    cv.notify_all();
                    throw std::runtime_error("cancelled");
                }
                bool keep_looping = false;
                {
                    std::unique_lock lk(mu);
                    keep_looping = endless;
                    if (keep_looping) {
                        cv.wait_for(lk, std::chrono::milliseconds(5),
                                    [&] { return !endless || ctx.check_cancelled(); });
                    }
                }
                if (!keep_looping && step + 1 >= 4) break;
            }
            write_bytes_file(req.output_path, "final");
            return serve::ImageRenderResult{64, 32, req.output_path, 1.0};
        };

        serve::ServerOptions cfg;
        cfg.initially_ready = false;
        serve::Server server(std::move(backend), cfg);
        server.start();
        const int port = server.port();

        const ClientResponse loading_res = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","stream":true,"partial_images":4})");
        require(loading_res.status == 503 &&
                    loading_res.header("Content-Type").find("application/json") != std::string::npos &&
                    nlohmann::json::parse(loading_res.body)["error"]["code"] == "service_unavailable" &&
                    render_calls.load() == 0,
                "stream=true must return 503 JSON while server is loading");

        server.set_ready(true);

        const ClientResponse all = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","stream":true,"partial_images":4})");
        require(all.status == 200 &&
                    all.header("Content-Type").starts_with("text/event-stream"),
                "streamed image returns text/event-stream");
        const auto all_events = parse_sse_events(all.body);
        require(all_events.size() == 5, "expected 4 partial images + 1 completed");
        for (int i = 0; i < 4; ++i) {
            require(all_events[static_cast<std::size_t>(i)]["type"] == "image_generation.partial_image" &&
                        all_events[static_cast<std::size_t>(i)]["partial_image_index"] == i &&
                        all_events[static_cast<std::size_t>(i)]["step"] == i + 1 &&
                        all_events[static_cast<std::size_t>(i)]["steps"] == 4 &&
                        all_events[static_cast<std::size_t>(i)]["b64_json"] ==
                            tela::base64::encode("preview_png"),
                    "partial image event mismatch");
        }
        require(all_events[4]["type"] == "image_generation.completed" &&
                    all_events[4]["b64_json"] == tela::base64::encode("final") &&
                    all_events[4]["size"] == "64x32",
                "completed event mismatch");

        const ClientResponse zero_steps = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"zero_steps","stream":true,"partial_images":4})");
        require(zero_steps.status == 200, "f.steps == 0 must not crash");
        const auto zero_events = parse_sse_events(zero_steps.body);
        require(zero_events.size() == 3 &&
                    zero_events[0]["partial_image_index"] == 0 && zero_events[0]["step"] == 1 &&
                    zero_events[1]["partial_image_index"] == 1 && zero_events[1]["step"] == 4 &&
                    zero_events[2]["type"] == "image_generation.completed",
                "malformed step/steps frames must be ignored cleanly");

        const ClientResponse two = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","stream":true,"partial_images":2})");
        require(two.status == 200 && parse_sse_events(two.body).size() == 3,
                "partial_images=2 caps partial events");

        const ClientResponse none = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","stream":true})");
        require(none.status == 200 && parse_sse_events(none.body).size() == 1,
                "stream without partial_images sends only completed");

        for (const auto& [body, param] : {
                 std::pair{R"({"prompt":"x","stream":"yes"})", "stream"},
                 std::pair{R"({"prompt":"x","stream":true,"n":2})", "n"},
                 std::pair{R"({"prompt":"x","stream":true,"response_format":"url"})", "response_format"},
                 std::pair{R"({"prompt":"x","stream":true,"partial_images":65})", "partial_images"},
             }) {
            const ClientResponse bad = tela::serve_test::request(
                port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1), body);
            require(bad.status == 400 &&
                        nlohmann::json::parse(bad.body)["error"]["param"] == param,
                    std::string("rejected bad streamed param: ") + param);
        }

        const std::vector<MultipartPart> edit_parts = {
            {"prompt", "", "", "x"},
            {"stream", "", "", "true"},
            {"partial_images", "", "", "4"},
            {"image", "ref.png", "image/png", "rgb"},
        };
        const ClientResponse edited =
            tela::serve_test::post_multipart(port, "/v1/images/edits", edit_parts);
        const auto edit_events = parse_sse_events(edited.body);
        require(edited.status == 200 && edit_events.size() == 5 &&
                    edit_events[0]["type"] == "image_edit.partial_image" &&
                    edit_events[4]["type"] == "image_edit.completed",
                "multipart edits stream with image_edit.* events");

        const ClientResponse invalid = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"invalid","stream":true})");
        const auto err_events = parse_sse_events(invalid.body);
        require(invalid.status == 200 && err_events.size() == 1 &&
                    err_events[0]["type"] == "error" &&
                    err_events[0]["error"]["param"] == "size" &&
                    err_events[0]["error"]["type"] == "invalid_request_error",
                "failed streamed render emits error event");

        {
            std::lock_guard lk(mu);
            endless = true;
        }
        for (const bool abrupt : {false, true}) {
            int prior_stopped = 0;
            {
                std::lock_guard lk(mu);
                prior_stopped = stopped;
            }
            auto caller = tela::serve_test::OwnedSocket::connect(port, 5000);
            const std::vector<Header> hdrs{ct_json};
            require(tela::serve_test::send_all(
                        caller.get(),
                        tela::serve_test::format_request(
                            "POST", "/v1/images/generations", hdrs,
                            R"({"prompt":"x","stream":true,"partial_images":4})", true),
                        5000),
                    "raw streamed request sent");
            require(tela::serve_test::recv_until(caller.get(), "event:", 5000).ends_with("event:"),
                    "first preview arrived before disconnect");
            if (abrupt) caller.close_rst();
            else caller.close();
            std::unique_lock lk(mu);
            require(cv.wait_for(lk, std::chrono::seconds(10),
                                [&] { return stopped == prior_stopped + 1; }),
                    std::string("streamed render must cancel on ") + (abrupt ? "RST" : "FIN"));
        }
        {
            std::lock_guard lk(mu);
            endless = false;
        }
        cv.notify_all();

        const int before_drain = render_calls.load(std::memory_order_acquire);
        require(server.start_drain(), "start_drain succeeded");
        const ClientResponse drain_res = tela::serve_test::request(
            port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","stream":true,"partial_images":4})");
        require(drain_res.status == 503 &&
                    drain_res.header("Content-Type").find("application/json") != std::string::npos &&
                    nlohmann::json::parse(drain_res.body)["error"]["code"] == "service_unavailable" &&
                    render_calls.load(std::memory_order_acquire) == before_drain,
                "stream=true must return 503 JSON while server is draining");
        server.stop();
    }

    for (const bool transition_to_loading : {false, true}) {
        std::atomic<int> render_calls{0};
        serve::Server* server_ptr = nullptr;
        std::atomic<bool> trigger_transition{false};

        serve::RenderBackend backend;
        backend.default_model = "image-test";
        backend.list_models = [&] {
            if (trigger_transition.exchange(false, std::memory_order_acq_rel) && server_ptr) {
                if (transition_to_loading) server_ptr->set_ready(false);
                else (void)server_ptr->start_drain();
            }
            return nlohmann::json{
                {"object", "list"},
                {"data", nlohmann::json::array({{{"id", "alt-image"}, {"object", "model"}}})},
            };
        };
        backend.render_image = [&](const serve::ImageRenderRequest& req, const serve::RenderContext&) {
            render_calls.fetch_add(1, std::memory_order_acq_rel);
            write_bytes_file(req.output_path, "final");
            return serve::ImageRenderResult{64, 32, req.output_path, 1.0};
        };

        serve::ServerOptions cfg;
        serve::Server server(std::move(backend), cfg);
        server_ptr = &server;
        server.start();
        trigger_transition.store(true, std::memory_order_release);

        const ClientResponse mid_res = tela::serve_test::request(
            server.port(), "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
            R"({"prompt":"x","model":"alt-image","stream":true,"partial_images":4})");
        require(mid_res.status == 503 &&
                    mid_res.header("Content-Type").find("application/json") != std::string::npos &&
                    nlohmann::json::parse(mid_res.body)["error"]["code"] == "service_unavailable" &&
                    render_calls.load(std::memory_order_acquire) == 0,
                "mid-request phase transition before start_sse must return 503 JSON without opening SSE");
        server.stop();
    }

    {
        const auto big_png = std::make_shared<const std::string>(std::size_t{1} << 20, 'p');
        std::promise<void> rendered;
        serve::RenderBackend backend;
        backend.default_model = "image-test";
        backend.render_image = [&](const serve::ImageRenderRequest& req,
                                   const serve::RenderContext& ctx) {
            for (int step = 0; step < 32; ++step) {
                ctx.on_preview(serve::PreviewFrame{big_png, step, 32, 8, 8,
                                                   static_cast<std::uint64_t>(step)});
            }
            write_bytes_file(req.output_path, "final");
            rendered.set_value();
            return serve::ImageRenderResult{64, 32, req.output_path, 1.0};
        };

        serve::ServerOptions cfg;
        serve::Server server(std::move(backend), cfg);
        server.start();

        auto reader = tela::serve_test::OwnedSocket::connect(server.port(), 5000);
        const std::vector<Header> hdrs{ct_json};
        require(tela::serve_test::send_all(
                    reader.get(),
                    tela::serve_test::format_request(
                        "POST", "/v1/images/generations", hdrs,
                        R"({"prompt":"x","stream":true,"partial_images":32})", false),
                    5000),
                "stalled reader request sent");
        require(rendered.get_future().wait_for(std::chrono::seconds(20)) == std::future_status::ready,
                "stalled reader must not block image render");
        const std::string body = tela::serve_test::recv_all(reader.get(), 20000);
        require(body.find("event: image_generation.completed") != std::string::npos &&
                    body.size() > 32 * tela::base64::encode(*big_png).size(),
                "stalled reader receives all queued events");
        server.stop();
    }
}

}  // namespace

int main() {
    test_full_route_contract();
    test_legacy_render_enabled_delete_409_and_concurrent_idempotent_stop();
    test_store_image_work_cap_evicts_and_never_starves_videos();
    test_image_streaming_guards_disconnect_and_stalled_reader();
    return 0;
}
