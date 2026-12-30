#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/capacity_host.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/http.h"
#include "serve/router.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::OwnedSocket;

void write_bytes_file(const fs::path& path, std::string_view data) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    if (!data.empty()) {
        require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite failed");
    }
    require(std::fclose(fp) == 0, "fclose failed");
}

std::size_t current_ram_owned_bytes() {
    const auto lim = tela::cuda::memory_ledger().inspect(
        tela::admission::Resource{tela::admission::ResourceKind::ram, 0});
    return lim ? lim->account.owned_bytes : 0;
}

void test_model_phase_start_free_and_virtual_clock_idle_unload() {
    serve::Clock vclock(1700000000LL);
    std::mutex mu;
    std::condition_variable cv;
    int free_calls = 0;

    serve::RenderBackend backend;
    backend.gpu_name = "TestGPU";
    backend.default_model = "test_model";
    backend.vram_info = [] { return serve::VramInfo{20480, 24576}; };
    backend.free_vram = [&] {
        {
            std::lock_guard lk(mu);
            ++free_calls;
        }
        cv.notify_all();
        return serve::VramInfo{24000, 24576};
    };
    backend.render_image = [](const serve::ImageRenderRequest& req, const serve::RenderContext&) {
        write_bytes_file(req.output_path, "\x89PNG\r\n\x1A\nfake_png_bytes");
        return serve::ImageRenderResult{64, 64, req.output_path, 1.5};
    };

    serve::ServerOptions cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.start_free = true;
    cfg.initially_ready = false;
    cfg.idle_unload_s = 60;
    cfg.virtual_clock = true;

    serve::Server server(std::move(backend), cfg, &vclock);
    server.start();
    const int port = server.port();

    require(server.model_phase() == serve::ModelPhase::unloaded,
            "start_free must begin in ModelPhase::unloaded");
    require(serve::name_of(serve::ModelPhase::unloaded) == "unloaded", "name_of unloaded");
    require(serve::name_of(serve::ModelPhase::parked) == "parked", "name_of parked");

    const ClientResponse readyz0 = tela::serve_test::request(port, "GET", "/readyz");
    require(readyz0.status == 200, "start_free /readyz must return 200");
    const auto readyz0_j = nlohmann::json::parse(readyz0.body);
    require(readyz0_j["ready"].get<bool>(), "start_free /readyz ready must be true");

    const ClientResponse health0 = tela::serve_test::request(port, "GET", "/health");
    require(health0.status == 200, "/health must return 200");
    const auto health0_j = nlohmann::json::parse(health0.body);
    require(!health0_j["vram_loaded"].get<bool>(), "start_free vram_loaded must start false");

    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse img = tela::serve_test::request(
        port, "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"red cube","size":"64x64"})");
    require(img.status == 200, "image render must return 200");
    require(server.model_phase() == serve::ModelPhase::ready,
            "render must transition model_phase to ready");

    const ClientResponse health1 = tela::serve_test::request(port, "GET", "/health");
    require(nlohmann::json::parse(health1.body)["vram_loaded"].get<bool>(),
            "vram_loaded must be true after render");

    vclock.advance_clock_for_test(std::chrono::seconds(59));
    server.notify_clock_advanced();
    require(!server.router().check_idle_unload(), "must not idle-unload before threshold");
    require(server.model_phase() == serve::ModelPhase::ready, "still ready at 59s");

    vclock.advance_clock_for_test(std::chrono::seconds(2));
    server.notify_clock_advanced();
    {
        std::unique_lock lk(mu);
        const bool unloaded = cv.wait_for(lk, std::chrono::seconds(5), [&] { return free_calls == 1; });
        require(unloaded, "virtual clock idle unload did not trigger");
    }
    require(server.router().wait_drain(std::chrono::seconds(5)), "router must drain after idle unload");
    require(server.model_phase() == serve::ModelPhase::parked,
            "idle unload must transition model_phase to parked");

    const ClientResponse readyz1 = tela::serve_test::request(port, "GET", "/readyz");
    require(readyz1.status == 200, "start_free /readyz must stay 200 while parked");
    const ClientResponse health2 = tela::serve_test::request(port, "GET", "/health");
    require(!nlohmann::json::parse(health2.body)["vram_loaded"].get<bool>(),
            "vram_loaded must be false after idle unload");

    server.stop();
}

void test_epoch_guarded_free_races_active_render_and_drain_timeout() {
    serve::Clock vclock(1700000100LL);
    std::mutex mu;
    std::condition_variable cv;
    bool render_entered = false;
    bool release_render = false;
    bool render_active = false;
    std::atomic<bool> overlapped_free{false};
    std::atomic<int> free_calls{0};

    serve::RenderBackend backend;
    backend.vram_info = [] { return serve::VramInfo{16000, 24000}; };
    backend.free_vram = [&] {
        {
            std::lock_guard lk(mu);
            if (render_active) overlapped_free.store(true, std::memory_order_release);
        }
        free_calls.fetch_add(1, std::memory_order_acq_rel);
        return serve::VramInfo{23500, 24000};
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
        {
            std::lock_guard lk(mu);
            render_entered = true;
            render_active = true;
        }
        cv.notify_all();
        {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return release_render; });
            render_active = false;
        }
        write_bytes_file(req.output_path, "FAKE_MP4_DATA");
        return serve::VideoRenderResult{16, 128, 128, 5.0, 2.0, 1.0, 1.0, 1.0, false, {}};
    };

    serve::ServerOptions cfg;
    cfg.virtual_clock = true;
    serve::Server server(std::move(backend), cfg, &vclock);
    server.start();
    const int port = server.port();

    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse created = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"ocean waves"})");
    require(created.status == 202, "POST /v1/videos must return 202");

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return render_entered; }),
                "video render did not enter");
    }

    require(server.start_drain(), "start_drain must succeed");
    require(!server.router().wait_drain(std::chrono::milliseconds(0)),
            "wait_drain(0) must return false while render is active");

    ClientResponse free_resp;
    std::thread free_thread([&] {
        free_resp = tela::serve_test::request(port, "POST", "/free");
    });

    {
        std::lock_guard lk(mu);
        release_render = true;
    }
    cv.notify_all();
    free_thread.join();

    require(free_resp.status == 200, "POST /free must succeed after active render finishes");
    require(!overlapped_free.load(std::memory_order_acquire),
            "free_vram must NEVER overlap with an active render");
    require(free_calls.load(std::memory_order_acquire) == 1, "free_vram must run exactly once");
    require(server.router().wait_drain(std::chrono::seconds(5)),
            "wait_drain must succeed after render + free finish");
    require(server.model_phase() == serve::ModelPhase::parked, "POST /free must park model");
    require(server.resume(), "resume after drain must succeed");

    server.stop();
}

void test_cancel_state_entry_reset_and_no_cross_job_kill() {
    serve::CancelState cs;
    std::atomic<bool> engine_flag{false};
    std::atomic<int> hook_calls{0};

    auto hook = [&] {
        engine_flag.store(true, std::memory_order_release);
        hook_calls.fetch_add(1, std::memory_order_acq_rel);
    };

    const std::uint64_t ep_a = cs.begin_run(hook);
    require(ep_a > 0, "begin_run must return non-zero epoch");
    require(cs.request_cancel(ep_a), "request_cancel(ep_a) must succeed");
    require(engine_flag.load(std::memory_order_acquire), "hook must fire on request_cancel");
    require(hook_calls.load(std::memory_order_acquire) == 1, "hook count == 1");

    // Simulate engine.cpp CancelScope entry resetting engine_flag to false.
    engine_flag.store(false, std::memory_order_release);
    require(cs.check_cancelled(ep_a), "check_cancelled must observe cancelled state");
    require(engine_flag.load(std::memory_order_acquire),
            "check_cancelled must re-arm engine_flag after CancelScope reset");
    require(hook_calls.load(std::memory_order_acquire) == 2, "hook re-fired on check_cancelled");

    cs.end_run(ep_a);
    require(!cs.check_cancelled(ep_a), "check_cancelled(ep_a) must return false after end_run");
    engine_flag.store(false, std::memory_order_release);
    const std::uint64_t ep_b = cs.begin_run(hook);
    require(ep_b > ep_a, "second epoch must advance");
    require(!cs.request_cancel(ep_a), "late cancel for Job A must be ignored during Job B");
    require(!cs.is_cancelled(), "Job B must not be marked cancelled");
    require(!engine_flag.load(std::memory_order_acquire), "Job B engine_flag must stay false");
    require(cs.request_cancel(ep_b), "cancelling Job B must succeed");
    const int hooks_after_b = hook_calls.load(std::memory_order_acquire);
    require(!cs.check_cancelled(ep_a),
            "stale check_cancelled(ep_a) must return false even while newer ep_b is cancelled");
    require(hook_calls.load(std::memory_order_acquire) == hooks_after_b,
            "stale check_cancelled(ep_a) must not re-fire cancel hook");
    cs.end_run(ep_b);

    serve::Clock vclock(1700000200LL);
    std::mutex mu;
    std::condition_variable cv;
    bool job_a_entered = false;
    bool job_a_may_progress = false;
    bool job_a_saw_cancel = false;
    bool job_b_done = false;
    bool job_b_saw_cancel = false;
    std::atomic<bool> live_engine_flag{false};

    serve::RenderBackend backend;
    backend.cancel_hook = [&] { live_engine_flag.store(true, std::memory_order_release); };
    backend.render_video = [&](const serve::VideoRenderRequest& req,
                               const serve::RenderContext& ctx) {
        live_engine_flag.store(false, std::memory_order_release);
        if (req.prompt == "job_a") {
            {
                std::lock_guard lk(mu);
                job_a_entered = true;
            }
            cv.notify_all();
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return job_a_may_progress; });
            }
            // Simulate CancelScope entry reset before first progress event.
            live_engine_flag.store(false, std::memory_order_release);
            ctx.on_progress(10);
            if (live_engine_flag.load(std::memory_order_acquire) || ctx.check_cancelled()) {
                {
                    std::lock_guard lk(mu);
                    job_a_saw_cancel = true;
                }
                cv.notify_all();
                throw std::runtime_error("cancelled");
            }
        } else {
            ctx.on_progress(50);
            if (live_engine_flag.load(std::memory_order_acquire) || ctx.check_cancelled()) {
                std::lock_guard lk(mu);
                job_b_saw_cancel = true;
            }
            write_bytes_file(req.output_path, "JOB_B_MP4");
            {
                std::lock_guard lk(mu);
                job_b_done = true;
            }
            cv.notify_all();
            return serve::VideoRenderResult{16, 64, 64, 2.0, 1.0, 0.5, 0.25, 0.25, false, {}};
        }
        return serve::VideoRenderResult{};
    };

    serve::ServerOptions cfg;
    cfg.virtual_clock = true;
    serve::Server server(std::move(backend), cfg, &vclock);
    server.start();
    const int port = server.port();

    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse resp_a = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1), R"({"prompt":"job_a"})");
    require(resp_a.status == 202, "job_a enqueue 202");
    const std::string id_a = nlohmann::json::parse(resp_a.body)["id"].get<std::string>();

    const ClientResponse resp_b = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1), R"({"prompt":"job_b"})");
    require(resp_b.status == 202, "job_b enqueue 202");
    const std::string id_b = nlohmann::json::parse(resp_b.body)["id"].get<std::string>();

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return job_a_entered; }),
                "job_a did not enter");
    }

    const ClientResponse del_a = tela::serve_test::request(port, "DELETE", "/v1/videos/" + id_a);
    require(del_a.status == 200, "DELETE active job_a must return 200");

    {
        std::lock_guard lk(mu);
        job_a_may_progress = true;
    }
    cv.notify_all();

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return job_b_done; }),
                "job_b did not complete");
        require(job_a_saw_cancel, "job_a must be deterministically cancelled after CancelScope reset");
        require(!job_b_saw_cancel, "job_b must NEVER be collaterally cancelled");
    }

    {
        tela::serve_test::SseClient sse_b =
            tela::serve_test::SseClient::open(port, "/v1/videos/" + id_b + "/events");
        bool saw_completed = false;
        for (int i = 0; i < 8; ++i) {
            const auto ev = sse_b.next_frame();
            if (!ev.has_value()) break;
            if (ev->event == "completed") {
                saw_completed = true;
                break;
            }
        }
        require(saw_completed, "job_b SSE must observe completed");
        sse_b.close();
    }

    const ClientResponse get_b = tela::serve_test::request(port, "GET", "/v1/videos/" + id_b);
    require(get_b.status == 200, "GET job_b must return 200");
    require(nlohmann::json::parse(get_b.body)["status"].get<std::string>() == "completed",
            "job_b status must be completed");

    server.stop();
}

void test_sync_image_rst_cancels_only_sync_not_async_video() {
    serve::Clock vclock(1700000300LL);
    std::mutex mu;
    std::condition_variable cv;
    bool sync_entered = false;
    bool sync_cancelled = false;
    bool video_done = false;
    bool video_cancelled = false;

    serve::RenderBackend backend;
    backend.cancel_hook = [&] {
        { std::lock_guard lk(mu); }
        cv.notify_all();
    };
    backend.render_image = [&](const serve::ImageRenderRequest& req,
                               const serve::RenderContext& ctx) {
        {
            std::lock_guard lk(mu);
            sync_entered = true;
        }
        cv.notify_all();
        {
            std::unique_lock lk(mu);
            cv.wait_for(lk, std::chrono::seconds(5),
                        [&] { return ctx.cancel != nullptr && ctx.cancel->is_cancelled(); });
        }
        if (ctx.check_cancelled()) {
            {
                std::lock_guard lk(mu);
                sync_cancelled = true;
            }
            cv.notify_all();
            throw std::runtime_error("cancelled");
        }
        write_bytes_file(req.output_path, "PNG");
        return serve::ImageRenderResult{64, 64, req.output_path, 1.0};
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req,
                               const serve::RenderContext& ctx) {
        ctx.on_progress(50);
        if (ctx.check_cancelled()) {
            std::lock_guard lk(mu);
            video_cancelled = true;
        }
        write_bytes_file(req.output_path, "MP4_OK");
        {
            std::lock_guard lk(mu);
            video_done = true;
        }
        cv.notify_all();
        return serve::VideoRenderResult{16, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };

    serve::ServerOptions cfg;
    cfg.virtual_clock = true;
    serve::Server server(std::move(backend), cfg, &vclock);
    server.start();
    const int port = server.port();

    OwnedSocket img_sock = OwnedSocket::connect(port);
    const Header ct_json{"Content-Type", "application/json"};
    const std::string req_wire = tela::serve_test::format_request(
        "POST", "/v1/images/generations", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"sync image"})");
    require(tela::serve_test::send_all(img_sock.get(), req_wire), "send sync image request");

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return sync_entered; }),
                "sync image render did not enter");
    }

    const ClientResponse vid_resp = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"async video"})");
    require(vid_resp.status == 202, "async video enqueue must return 202 while sync is running");
    const std::string vid_id = nlohmann::json::parse(vid_resp.body)["id"].get<std::string>();

    img_sock.close_rst();

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5),
                            [&] { return sync_cancelled && video_done; }),
                "sync RST must cancel sync image and let queued video complete");
        require(!video_cancelled, "queued async video must NEVER be cancelled by sync RST");
    }

    {
        tela::serve_test::SseClient sse_v =
            tela::serve_test::SseClient::open(port, "/v1/videos/" + vid_id + "/events");
        bool saw_completed = false;
        for (int i = 0; i < 8; ++i) {
            const auto ev = sse_v.next_frame();
            if (!ev.has_value()) break;
            if (ev->event == "completed") {
                saw_completed = true;
                break;
            }
        }
        require(saw_completed, "async video SSE must observe completed");
        sse_v.close();
    }

    const ClientResponse get_vid = tela::serve_test::request(port, "GET", "/v1/videos/" + vid_id);
    require(get_vid.status == 200, "GET video 200");
    require(nlohmann::json::parse(get_vid.body)["status"].get<std::string>() == "completed",
            "async video must finish completed");

    server.stop();
}

void test_http_request_blocks_remote_fetch_without_offline_flag() {
    tela::fetch::set_offline(false);
    require(!tela::fetch::is_offline(), "precondition: process offline flag must be false");

    std::atomic<int> models_offline_ok{0};
    std::atomic<int> image_offline_ok{0};
    std::atomic<int> video_offline_ok{0};
    std::atomic<int> free_offline_ok{0};
    std::atomic<int> backend_reject_leak{0};
    std::mutex mu;
    std::condition_variable cv;
    bool video_finished = false;

    serve::RenderBackend backend;
    backend.list_models = [&] {
        if (tela::fetch::is_offline()) models_offline_ok.fetch_add(1, std::memory_order_acq_rel);
        return nlohmann::json{
            {"object", "list"},
            {"data", nlohmann::json::array({{{"id", "m0"}, {"object", "model"}}})},
        };
    };
    backend.free_vram = [&] {
        if (tela::fetch::is_offline()) free_offline_ok.fetch_add(1, std::memory_order_acq_rel);
        return serve::VramInfo{20000, 24000};
    };
    backend.render_image = [&](const serve::ImageRenderRequest& req, const serve::RenderContext&) {
        if (req.is_edit) backend_reject_leak.fetch_add(1, std::memory_order_acq_rel);
        if (tela::fetch::is_offline()) image_offline_ok.fetch_add(1, std::memory_order_acq_rel);
        write_bytes_file(req.output_path, "PNG_DATA");
        return serve::ImageRenderResult{64, 64, req.output_path, 1.0};
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
        if (tela::fetch::is_offline()) video_offline_ok.fetch_add(1, std::memory_order_acq_rel);
        write_bytes_file(req.output_path, "MP4_DATA");
        {
            std::lock_guard lk(mu);
            video_finished = true;
        }
        cv.notify_all();
        return serve::VideoRenderResult{16, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };

    serve::ServerOptions cfg;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    require(tela::serve_test::request(port, "GET", "/v1/models").status == 200, "GET /v1/models");
    const Header ct_json{"Content-Type", "application/json"};
    require(tela::serve_test::request(port, "POST", "/v1/images/generations",
                                      std::span<const Header>(&ct_json, 1),
                                      R"({"prompt":"offline test"})")
                .status == 200,
            "POST /v1/images/generations");

    const ClientResponse ssrf_img = tela::serve_test::request(
        port, "POST", "/v1/images/edits", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"edit","image":"https://example.com/evil.png"})");
    require(ssrf_img.status == 400, "https:// image ref must be rejected with 400");

    const ClientResponse ssrf_vid = tela::serve_test::request(
        port, "POST", "/v1/videos", std::span<const Header>(&ct_json, 1),
        R"({"prompt":"vid","input_reference":"hf://org/repo/secret.png"})");
    require(ssrf_vid.status == 400, "hf:// video input_reference must be rejected with 400");
    require(backend_reject_leak.load(std::memory_order_acquire) == 0,
            "SSRF URL must never reach backend");

    require(tela::serve_test::request(port, "POST", "/v1/videos",
                                      std::span<const Header>(&ct_json, 1),
                                      R"({"prompt":"offline video"})")
                .status == 202,
            "POST /v1/videos");
    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return video_finished; }),
                "video did not finish");
    }
    require(tela::serve_test::request(port, "POST", "/free").status == 200, "POST /free");

    require(models_offline_ok.load(std::memory_order_acquire) == 1,
            "list_models must observe fetch::is_offline() == true");
    require(image_offline_ok.load(std::memory_order_acquire) == 1,
            "render_image must observe fetch::is_offline() == true");
    require(video_offline_ok.load(std::memory_order_acquire) == 1,
            "render_video must observe fetch::is_offline() == true");
    require(free_offline_ok.load(std::memory_order_acquire) == 1,
            "free_vram must observe fetch::is_offline() == true");
    require(!tela::fetch::is_offline(),
            "ScopedOffline must restore process offline flag on scope exit");

    server.stop();
}

void test_decoded_refs_move_assign_and_pre_stream_fallback() {
    (void)tela::cuda::refresh_host_memory();
    const std::size_t baseline_owned = current_ram_owned_bytes();
    check::TempDir tmp("tela_decoded_refs");
    const fs::path temp_file = tmp.child("upload.bin");

    {
        serve::TempFiles temps;
        write_bytes_file(temp_file, "temp_payload");
        temps.push(temp_file);
        require(fs::exists(temp_file), "temp file must exist before unwind");

        constexpr std::size_t k_one_mb = std::size_t{1} << 20;
        constexpr std::size_t k_two_mb = std::size_t{2} << 20;
        constexpr std::size_t k_half_mb = std::size_t{512} << 10;

        serve::DecodedGrant a;
        a.reserve_and_back(k_one_mb, [] { return std::vector<std::byte>(k_one_mb); });
        require(a.is_backed() && a.has_value(), "grant a must be backed");

        serve::DecodedGrant b;
        b.reserve_and_back(k_two_mb, [] { return std::vector<std::byte>(k_two_mb); });
        require(b.is_backed() && b.has_value(), "grant b must be backed");

        a = std::move(b);
        require(a.is_backed() && a.value().size() == k_two_mb,
                "move-assign over backed DecodedGrant must transfer payload cleanly");
        require(!b.is_backed() && !b.has_value(), "moved-from DecodedGrant must be empty");
        tela::cuda::memory_ledger().verify();
        require(tela::cuda::memory_ledger().snapshot().healthy,
                "ledger must remain healthy after move-assign over backed DecodedGrant");
        require(current_ram_owned_bytes() == baseline_owned + k_two_mb,
                "old grant a bytes must have been released on move-assign");

        a.absorb_decode(k_half_mb, [](std::optional<std::vector<std::byte>>& payload) {
            if (!payload) payload.emplace();
            payload->resize(payload->size() + k_half_mb);
        });
        require(current_ram_owned_bytes() == baseline_owned + k_two_mb + k_half_mb,
                "absorb_decode must accumulate fallback decode bytes");

        bool threw = false;
        try {
            a.absorb_decode(k_half_mb, [](std::optional<std::vector<std::byte>>&) {
                throw std::runtime_error("simulated decode failure");
            });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "simulated decode failure must throw");
        require(current_ram_owned_bytes() == baseline_owned + k_two_mb + k_half_mb,
                "failed absorb_decode must not leak pending or owned bytes");
    }

    tela::cuda::memory_ledger().verify();
    require(tela::cuda::memory_ledger().snapshot().healthy,
            "ledger must remain healthy after DecodedGrant teardown");
    require(current_ram_owned_bytes() == baseline_owned,
            "0 leaked owned_bytes after DecodedGrant unwind");
    require(!fs::exists(temp_file), "0 leaked temp files after unwind");
}

}  // namespace

int main() {
    test_model_phase_start_free_and_virtual_clock_idle_unload();
    test_epoch_guarded_free_races_active_render_and_drain_timeout();
    test_cancel_state_entry_reset_and_no_cross_job_kill();
    test_sync_image_rst_cancels_only_sync_not_async_video();
    test_http_request_blocks_remote_fetch_without_offline_flag();
    test_decoded_refs_move_assign_and_pre_stream_fallback();
    return 0;
}
