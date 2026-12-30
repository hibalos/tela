#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "core/sha256.h"
#include "serve/jobs.h"
#include "serve/protocol.h"
#include "serve/transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;

std::array<std::uint8_t, 32> write_prng_file(const fs::path& path, std::size_t total_bytes) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    tela::Sha256 sha;
    std::uint64_t state = 0xd1b54a32d192ed03ULL;
    std::vector<std::uint8_t> chunk(std::size_t{32} << 10);
    std::size_t written = 0;
    while (written < total_bytes) {
        const std::size_t n = std::min(chunk.size(), total_bytes - written);
        for (std::size_t i = 0; i < n; ++i) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            chunk[i] = static_cast<std::uint8_t>((state * 0x2545F4914F6CDD1DULL) >> 56);
        }
        require(std::fwrite(chunk.data(), 1, n, fp) == n, "fwrite failed");
        sha.update(chunk.data(), n);
        written += n;
    }
    require(std::fclose(fp) == 0, "fclose failed");
    return sha.digest();
}

serve::JobSpec make_spec(std::string id, std::string prompt = "cat") {
    serve::JobSpec spec;
    spec.id = std::move(id);
    spec.model = "h3";
    spec.prompt = std::move(prompt);
    spec.size_label = "720x1280";
    spec.frames = 96;
    spec.seconds = 4.0;
    return spec;
}

template <class MakeStoreFn>
void run_job_queue_conformance(MakeStoreFn make_store) {
    const check::ScratchDir tmp("serve_queue_conformance");

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{.max_jobs = 32, .job_ttl_s = 3600}, nullptr);

        auto prep_state = [&](serve::JobStatus target, const std::string& id,
                              std::uint64_t& epoch_out) {
            epoch_out = 0;
            require(store->enqueue(make_spec(id)).has_value(), "enqueue failed: " + id);
            if (target == serve::JobStatus::queued) return;
            auto claimed = store->try_claim("w0", 60);
            require(claimed.has_value() && claimed->id == id, "claim failed: " + id);
            epoch_out = claimed->claim_epoch;
            if (target == serve::JobStatus::in_progress) return;
            if (target == serve::JobStatus::completed) {
                const fs::path p = tmp.dir / (id + ".mp4");
                check::write_text(p, "mp4data");
                require(store->complete(id, epoch_out, p, 7), "complete failed: " + id);
                return;
            }
            if (target == serve::JobStatus::failed) {
                require(store->fail(id, epoch_out, "err", "boom"), "fail failed: " + id);
                return;
            }
            if (target == serve::JobStatus::cancelled) {
                require(store->cancel(id) == serve::DeleteResult::ok, "cancel failed: " + id);
            }
        };

        const std::array<serve::JobStatus, 5> statuses = {
            serve::JobStatus::queued,
            serve::JobStatus::in_progress,
            serve::JobStatus::completed,
            serve::JobStatus::failed,
            serve::JobStatus::cancelled,
        };
        int idx = 0;
        for (serve::JobStatus st : statuses) {
            const bool is_queued = (st == serve::JobStatus::queued);
            const bool is_active = (st == serve::JobStatus::in_progress);
            const bool is_non_terminal = (is_queued || is_active);

            {
                const std::string id = "m_claim_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                const auto c = store->try_claim("w_check", 30);
                require(c.has_value() == is_queued, "try_claim matrix mismatch");
                if (c) require(store->fail(c->id, c->claim_epoch, "x", "y"), "cleanup fail");
            }
            {
                const std::string id = "m_renew_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                require(store->renew_claim(id, ep == 0 ? 1 : ep, 30) == is_active,
                        "renew_claim matrix mismatch");
                if (is_queued) (void)store->cancel(id);
                if (is_active) (void)store->cancel(id);
            }
            {
                const std::string id = "m_prog_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                require(store->record_progress(id, ep == 0 ? 1 : ep, 50) == is_active,
                        "record_progress matrix mismatch");
                if (is_non_terminal) (void)store->cancel(id);
            }
            {
                const std::string id = "m_comp_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                const fs::path out_p = tmp.dir / (id + "_out.mp4");
                check::write_text(out_p, "payload");
                const bool ok = store->complete(id, ep == 0 ? 1 : ep, out_p, 7);
                require(ok == is_active, "complete matrix mismatch");
                if (!ok) require(!fs::exists(out_p), "rejected complete must unlink orphan file");
                if (is_queued) (void)store->cancel(id);
            }
            {
                const std::string id = "m_fail_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                require(store->fail(id, ep == 0 ? 1 : ep, "e", "m") == is_active,
                        "fail matrix mismatch");
                if (is_queued) (void)store->cancel(id);
            }
            {
                const std::string id = "m_nack_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                require(store->nack(id, ep == 0 ? 1 : ep, false) == is_active,
                        "nack matrix mismatch");
                if (is_queued) (void)store->cancel(id);
            }
            {
                const std::string id = "m_cancel_" + std::to_string(idx++);
                std::uint64_t ep = 0;
                prep_state(st, id, ep);
                const serve::DeleteResult expected =
                    is_non_terminal ? serve::DeleteResult::ok : serve::DeleteResult::conflict;
                require(store->cancel(id) == expected, "cancel matrix mismatch");
            }
        }
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{.max_jobs = 128}, nullptr);
        constexpr int k_jobs = 64;
        constexpr int k_workers = 8;
        for (int i = 0; i < k_jobs; ++i) {
            require(store->enqueue(make_spec("ex_" + std::to_string(i))).has_value(),
                    "enqueue exclusivity job failed");
        }
        std::barrier start_gate(k_workers);
        std::mutex res_mu;
        std::vector<std::string> claimed_ids;
        std::vector<std::uint64_t> epochs;
        std::vector<std::thread> workers;
        for (int w = 0; w < k_workers; ++w) {
            workers.emplace_back([&, w] {
                start_gate.arrive_and_wait();
                for (;;) {
                    auto c = store->try_claim("w" + std::to_string(w), 60);
                    if (!c) break;
                    std::lock_guard lk(res_mu);
                    claimed_ids.push_back(c->id);
                    epochs.push_back(c->claim_epoch);
                }
            });
        }
        for (auto& t : workers) t.join();
        require(claimed_ids.size() == k_jobs, "expected all 64 jobs claimed");
        const std::set<std::string> uniq_ids(claimed_ids.begin(), claimed_ids.end());
        const std::set<std::uint64_t> uniq_epochs(epochs.begin(), epochs.end());
        require(uniq_ids.size() == k_jobs, "duplicate claim detected across 8 workers");
        require(uniq_epochs.size() == k_jobs, "claim_epoch must be strictly unique");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        std::barrier ready_gate(2);
        std::atomic<bool> returned{false};
        std::chrono::steady_clock::time_point t_stop{};
        std::chrono::steady_clock::time_point t_done{};

        std::thread waiter([&] {
            ready_gate.arrive_and_wait();
            const auto c = store->try_claim("w_wait", 30, std::chrono::milliseconds(5000));
            t_done = std::chrono::steady_clock::now();
            require(!c.has_value(), "stopped try_claim must return nullopt");
            returned.store(true, std::memory_order_release);
        });
        ready_gate.arrive_and_wait();
        t_stop = std::chrono::steady_clock::now();
        store->stop();
        waiter.join();
        require(returned.load(std::memory_order_acquire), "waiter did not exit");
        const double wake_ms =
            std::chrono::duration<double, std::milli>(t_done - t_stop).count();
        require(wake_ms < 50.0, "stop() failed to wake try_claim promptly: " + std::to_string(wake_ms));
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        require(store->enqueue(make_spec("fence_1")).has_value(), "enqueue fence_1 failed");
        const auto c1 = store->try_claim("w1", 10);
        require(c1.has_value(), "claim fence_1 failed");
        const std::uint64_t stale_epoch = c1->claim_epoch;

        clock.advance_clock_for_test(std::chrono::seconds(11));
        require(store->reclaim_expired(clock.unix_now()) == 1, "reclaim_expired expected 1");
        const auto c2 = store->try_claim("w2", 30);
        require(c2.has_value() && c2->claim_epoch > stale_epoch, "reclaimed job must get higher epoch");

        require(!store->renew_claim("fence_1", stale_epoch, 30), "stale renew_claim must fail");
        require(!store->record_progress("fence_1", stale_epoch, 42), "stale record_progress must fail");
        require(!store->fail("fence_1", stale_epoch, "err", "stale"), "stale fail must fail");
        require(!store->nack("fence_1", stale_epoch, true), "stale nack must fail");
        const fs::path orphan_out = tmp.dir / "stale_orphan.mp4";
        check::write_text(orphan_out, "orphan bytes");
        require(fs::exists(orphan_out), "orphan file setup failed");
        require(!store->complete("fence_1", stale_epoch, orphan_out, 12), "stale complete must fail");
        require(!fs::exists(orphan_out), "stale complete MUST unlink orphan output file");

        const fs::path good_out = tmp.dir / "good_out.mp4";
        check::write_text(good_out, "good bytes");
        require(store->complete("fence_1", c2->claim_epoch, good_out, 10),
                "current epoch complete must succeed");
        require(fs::exists(good_out), "valid artifact must remain on disk");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{.job_ttl_s = 120}, nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        require(store->enqueue(make_spec("ttl_1")).has_value(), "enqueue ttl_1");
        const auto c = store->try_claim("w1", 60);
        require(c.has_value(), "claim ttl_1");
        const fs::path out_p = tmp.dir / "ttl_1.mp4";
        check::write_text(out_p, "ttl_payload");
        require(store->complete("ttl_1", c->claim_epoch, out_p, 11), "complete ttl_1");

        clock.advance_clock_for_test(std::chrono::seconds(119));
        require(store->sweep_expired(clock.unix_now()) == 0, "must not expire before TTL");
        require(store->get("ttl_1").has_value() && fs::exists(out_p), "job must survive before TTL");

        clock.advance_clock_for_test(std::chrono::seconds(1));
        require(store->sweep_expired(clock.unix_now()) == 1, "must expire at TTL");
        require(!store->get("ttl_1").has_value() && !fs::exists(out_p),
                "expired job and file must be removed");
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        require(wall_ms < 500.0, "virtual clock TTL sweep must complete in < 500 ms");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{.max_jobs = 64}, nullptr);
        std::vector<std::string> inserted;
        for (int i = 0; i < 20; ++i) {
            const std::string id = "same_sec_" + std::to_string(i);
            require(store->enqueue(make_spec(id)).has_value(), "enqueue same_sec");
            inserted.push_back(id);
        }

        std::vector<std::string> asc_seen;
        std::string cursor;
        for (;;) {
            const serve::JobListPage page = store->list(3, cursor, true);
            for (const auto& item : page.items) asc_seen.push_back(item.id);
            if (!page.has_more) break;
            require(page.last_id.has_value(), "expected last_id on non-final page");
            cursor = *page.last_id;
        }
        require(asc_seen == inserted, "ascending same-second pagination mismatch");

        std::vector<std::string> desc_seen;
        cursor.clear();
        for (;;) {
            const serve::JobListPage page = store->list(3, cursor, false);
            for (const auto& item : page.items) desc_seen.push_back(item.id);
            if (!page.has_more) break;
            cursor = *page.last_id;
        }
        std::vector<std::string> reversed(inserted.rbegin(), inserted.rend());
        require(desc_seen == reversed, "descending same-second pagination mismatch");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(
            clock, serve::JobStoreConfig{.allow_cancel_in_progress = false}, nullptr);
        require(store->cancel("missing") == serve::DeleteResult::not_found, "missing -> not_found");
        require(store->erase("missing") == serve::DeleteResult::not_found, "erase missing -> not_found");
        require(store->enqueue(make_spec("no_cancel")).has_value(), "enqueue no_cancel");
        const auto c = store->try_claim("w", 60);
        require(c.has_value(), "claim no_cancel");
        require(store->cancel("no_cancel") == serve::DeleteResult::conflict,
                "disallowed in_progress cancel -> conflict");
        require(store->erase("no_cancel") == serve::DeleteResult::conflict,
                "disallowed in_progress erase -> conflict");
        require(store->fail("no_cancel", c->claim_epoch, "e", "m"), "fail no_cancel");
        require(store->erase("no_cancel") == serve::DeleteResult::ok, "erase failed -> ok");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{.max_jobs = 16, .max_work_mb = 2}, nullptr);
        const fs::path p1 = tmp.dir / "quota_1.mp4";
        const std::uint64_t sz_2mb = std::uint64_t{2} << 20;
        check::write_text(p1, "q1");
        require(store->enqueue(make_spec("q1")).has_value(), "enqueue q1");
        const auto c1 = store->try_claim("w", 60);
        require(c1.has_value(), "claim q1");
        require(store->complete("q1", c1->claim_epoch, p1, sz_2mb), "complete q1");

        serve::ArtifactPin pin = store->pin_artifact("q1");
        require(bool(pin), "pin_artifact failed");
        require(store->stats().live_bytes == sz_2mb && store->stats().pinned_orphan_bytes == 0,
                "live_bytes mismatch before erase");

        require(store->erase("q1") == serve::DeleteResult::ok, "erase pinned q1 must succeed");
        require(!store->get("q1").has_value(), "erased job must return nullopt");
        require(fs::exists(p1), "pinned orphan file must survive erase");
        const serve::JobStats st_pinned = store->stats();
        require(st_pinned.live_bytes == 0 && st_pinned.pinned_orphan_bytes == sz_2mb &&
                    st_pinned.total_work_bytes() == sz_2mb,
                "pinned_orphan_bytes must be tracked in total_work_bytes");
        require(!store->enqueue(make_spec("q_blocked")).has_value(),
                "max_work_mb must reject new enqueue while pinned_orphan_bytes fills cap");

        pin.release();
        require(!fs::exists(p1), "releasing last pin must unlink orphan file");
        const serve::JobStats st_after = store->stats();
        require(st_after.pinned_orphan_bytes == 0 && st_after.total_work_bytes() == 0,
                "pinned_orphan_bytes must drop to 0 after pin release");
        require(store->enqueue(make_spec("q_allowed")).has_value(),
                "enqueue must succeed after pinned orphan released");

        const auto c_exact = store->try_claim("w", 60);
        require(c_exact.has_value() && c_exact->id == "q_allowed", "claim q_allowed");
        const fs::path p_exact = tmp.dir / "quota_exact_2mb.mp4";
        check::write_text(p_exact, "exact");
        require(store->complete("q_allowed", c_exact->claim_epoch, p_exact, sz_2mb),
                "complete q_allowed at exact cap");
        require(store->enqueue(make_spec("q_evicts_exact")).has_value(),
                "enqueue must evict unpinned terminal job at exact max_work_mb cap");
        require(!store->get("q_allowed").has_value() && !fs::exists(p_exact),
                "evicted exact-cap job and file must be removed");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        require(store->enqueue(make_spec("vid_00000002")).has_value(), "enqueue explicit vid_00000002");
        const auto auto1 = store->enqueue(make_spec(""));
        require(auto1.has_value() && auto1->id == "vid_00000003",
                "auto id must skip colliding explicit id");

        const auto big_page = store->list(std::numeric_limits<std::size_t>::max(), "vid_00000002", true);
        require(big_page.items.size() == 1 && big_page.items[0].id == "vid_00000003" && !big_page.has_more,
                "list() with huge limit must not overflow");

        const auto c = store->try_claim("w", 60);
        require(c.has_value(), "claim for preview test");
        auto png1 = std::make_shared<std::string>("png_frame_1");
        auto png2 = std::make_shared<std::string>("png_frame_2");
        require(store->record_preview(c->id, c->claim_epoch,
                                      serve::PreviewFrame{png1, 1, 4, 64, 64, 0}),
                "record_preview 1");
        require(store->record_preview(c->id, c->claim_epoch,
                                      serve::PreviewFrame{png2, 2, 4, 64, 64, 0}),
                "record_preview 2");
        const auto snap_pv = store->get(c->id);
        require(snap_pv.has_value() && snap_pv->preview.seq == 2 &&
                    snap_pv->preview.png == png2,
                "preview_seq must be monotonic");
        const auto pv_json = serve::format_video_job_json(*snap_pv);
        require(pv_json.at("preview_available") == true && pv_json.at("preview_seq") == 2,
                "format_video_job_json preview fields mismatch");

        const fs::path pv_out = tmp.dir / "preview_done.mp4";
        check::write_text(pv_out, "mp4");
        require(store->complete(c->id, c->claim_epoch, pv_out, 3), "complete preview job");
        const auto snap_done = store->get(c->id);
        require(snap_done.has_value() && snap_done->preview.png == nullptr,
                "terminal complete must clear preview");
        require(serve::format_video_job_json(*snap_done).at("preview_available") == false,
                "terminal JSON must report preview_available=false");

        serve::ArtifactPin p_orig = store->pin_artifact(c->id);
        serve::ArtifactPin p_clone = p_orig.clone();
        require(bool(p_orig) && bool(p_clone), "ArtifactPin::clone failed");
        require(store->erase(c->id) == serve::DeleteResult::ok, "erase cloned-pin job");
        p_orig.release();
        require(fs::exists(pv_out), "artifact must survive until cloned pin releases");
        p_clone.release();
        require(!fs::exists(pv_out), "artifact must unlink once cloned pin releases");

        const fs::path tf_del = tmp.dir / "temp_auto_unlink.bin";
        const fs::path tf_keep = tmp.dir / "temp_released_keep.bin";
        check::write_text(tf_del, "d");
        check::write_text(tf_keep, "k");
        {
            serve::TempFiles auto_rm;
            auto_rm.push(tf_del);
        }
        require(!fs::exists(tf_del), "TempFiles destructor must auto-unlink");
        {
            serve::TempFiles kept;
            kept.push(tf_keep);
            kept.release_without_delete();
        }
        require(fs::exists(tf_keep), "TempFiles::release_without_delete must preserve file");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        const fs::path src_path = tmp.dir / "remix_src.mp4";
        check::write_text(src_path, "source_video_bytes");
        require(store->enqueue(make_spec("src_vid")).has_value(), "enqueue src_vid");
        const auto cs = store->try_claim("w", 60);
        require(cs.has_value(), "claim src_vid");
        require(store->complete("src_vid", cs->claim_epoch, src_path, 18), "complete src_vid");

        serve::ArtifactPin src_pin = store->pin_artifact("src_vid");
        require(bool(src_pin), "source pin failed");
        serve::JobSpec remix = make_spec("remix_vid");
        remix.remixed_from_video_id = "src_vid";
        remix.ref_pins.push_back(std::move(src_pin));
        require(store->enqueue(std::move(remix)).has_value(), "enqueue remix_vid");

        require(store->erase("src_vid") == serve::DeleteResult::ok, "erase source video");
        require(!store->get("src_vid").has_value(), "source job must be gone");
        require(fs::exists(src_path), "source artifact must survive DELETE while remix ref_pin held");

        const auto cr = store->try_claim("w", 60);
        require(cr.has_value() && cr->id == "remix_vid", "claim remix_vid");
        const fs::path rmx_out = tmp.dir / "remix_out.mp4";
        check::write_text(rmx_out, "remixed");
        require(store->complete("remix_vid", cr->claim_epoch, rmx_out, 7), "complete remix_vid");
        require(!fs::exists(src_path), "source artifact must unlink once remix finishes");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        require(store->enqueue(make_spec("reent_1")).has_value(), "enqueue reent_1");
        const auto c = store->try_claim("w", 60);
        require(c.has_value(), "claim reent_1");

        std::atomic<std::uint64_t> self_wid{0};
        std::atomic<int> hits{0};
        const serve::SubscribeResult sub = store->subscribe("reent_1", 0, [&] {
            hits.fetch_add(1, std::memory_order_acq_rel);
            const auto snap = store->get("reent_1");
            require(snap.has_value(), "re-entrant get() failed");
            store->unsubscribe(self_wid.load(std::memory_order_acquire));
        });
        require(sub.snapshot.has_value() && sub.watch_id != 0, "subscribe failed");
        self_wid.store(sub.watch_id, std::memory_order_release);

        require(store->record_progress("reent_1", c->claim_epoch, 25), "progress 25");
        require(hits.load(std::memory_order_acquire) == 1, "expected 1 re-entrant watch hit");
        require(store->record_progress("reent_1", c->claim_epoch, 50), "progress 50");
        require(hits.load(std::memory_order_acquire) == 1, "unsubscribed watch must not fire again");
    }

    {
        serve::Clock clock(1700000000LL);
        auto store = make_store(clock, serve::JobStoreConfig{}, nullptr);
        require(store->enqueue(make_spec("torture_1")).has_value(), "enqueue torture_1");
        const auto c = store->try_claim("w", 60);
        require(c.has_value(), "claim torture_1");

        constexpr int k_watchers = 8;
        std::barrier gate(k_watchers + 1);
        std::atomic<int> terminal_seen{0};
        std::vector<std::thread> threads;

        struct WaitBox {
            std::mutex mu;
            std::condition_variable cv;
            bool woke = false;
        };

        for (int i = 0; i < k_watchers; ++i) {
            threads.emplace_back([&, i] {
                auto box = std::make_shared<WaitBox>();
                std::weak_ptr<WaitBox> weak_box = box;
                auto sub = store->subscribe("torture_1", 0, [weak_box] {
                    if (auto b = weak_box.lock()) {
                        {
                            std::lock_guard lk(b->mu);
                            b->woke = true;
                        }
                        b->cv.notify_all();
                    }
                });
                require(sub.snapshot.has_value(), "watch torture subscribe failed");
                gate.arrive_and_wait();
                if (i % 2 == 0) {
                    for (;;) {
                        const auto snap =
                            sub.watch_id != 0 ? store->poll_watch(sub.watch_id) : store->get("torture_1");
                        if (snap && serve::is_terminal(snap->status)) {
                            terminal_seen.fetch_add(1, std::memory_order_acq_rel);
                            break;
                        }
                        std::unique_lock lk(box->mu);
                        box->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return box->woke; });
                        box->woke = false;
                    }
                    store->unsubscribe(sub.watch_id);
                } else {
                    store->unsubscribe(sub.watch_id);
                }
            });
        }

        gate.arrive_and_wait();
        for (int pct = 10; pct <= 90; pct += 10) {
            require(store->record_progress("torture_1", c->claim_epoch, pct), "torture progress");
        }
        const fs::path out_p = tmp.dir / "torture_1.mp4";
        check::write_text(out_p, "done");
        require(store->complete("torture_1", c->claim_epoch, out_p, 4), "torture complete");

        for (auto& t : threads) t.join();
        require(terminal_seen.load(std::memory_order_acquire) == k_watchers / 2,
                "every subscribed watcher must observe terminal event");
        require(store->stats().active_watches == 0, "all watches must be unsubscribed");
    }
}

void test_conformance_in_memory() {
    run_job_queue_conformance([](serve::Clock& clock, serve::JobStoreConfig cfg,
                                 serve::TaskPool* io_pool) {
        return std::make_unique<serve::JobStore>(clock, cfg, io_pool);
    });
}

void test_deferred_unlink_artifact_pin_over_live_file_stream() {
    const check::ScratchDir tmp("serve_queue_deferred_unlink");
    const fs::path work_dir = tmp.dir / "ephemeral_work";
    fs::create_directories(work_dir);
    const fs::path mp4_path = work_dir / "vid_stream.mp4";
    constexpr std::size_t k_size = std::size_t{256} << 10;
    const auto want_sha = write_prng_file(mp4_path, k_size);

    serve::Clock clock(1700000000LL);
    serve::TaskPool io_pool(2, "test_io");
    serve::JobStore store(clock, serve::JobStoreConfig{}, &io_pool);

    require(store.enqueue(make_spec("vid_stream")).has_value(), "enqueue vid_stream");
    const auto c = store.try_claim("w", 60);
    require(c.has_value(), "claim vid_stream");
    require(store.complete("vid_stream", c->claim_epoch, mp4_path, k_size), "complete vid_stream");

    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool stream_opened = false;
    bool release_read = false;

    struct StreamRoutes final : serve::HttpRoutes {
        serve::JobStore& store;
        serve::TaskPool& io_pool;
        std::mutex& gate_mu;
        std::condition_variable& gate_cv;
        bool& stream_opened;
        bool& release_read;

        StreamRoutes(serve::JobStore& s, serve::TaskPool& io, std::mutex& mu,
                     std::condition_variable& cv, bool& opened, bool& rel)
            : store(s), io_pool(io), gate_mu(mu), gate_cv(cv), stream_opened(opened),
              release_read(rel) {}

        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            if (req.path == "/v1/videos/vid_stream/content") {
                serve::ArtifactPin pin = store.pin_artifact("vid_stream");
                if (!pin) {
                    handle.send(serve::openai_error_response(404, "not found"));
                    return;
                }
                tela::os::FileReader reader(pin.local_path());
                const std::uint64_t sz = reader.size_bytes();
                serve::FileReadOps ops;
                ops.read_some = [this](tela::os::FileReader& f, std::span<std::byte> dst) {
                    {
                        std::unique_lock lk(gate_mu);
                        if (!stream_opened) {
                            stream_opened = true;
                            gate_cv.notify_all();
                        }
                        gate_cv.wait(lk, [&] { return release_read; });
                    }
                    return f.read_some(dst);
                };
                auto stream = std::make_shared<serve::FileBodyStream>(
                    io_pool, std::move(reader), handle, std::move(pin), std::move(ops));
                handle.start_stream(200, "video/mp4", sz, std::move(stream));
                return;
            }
            handle.send(serve::openai_error_response(404, "no route"));
        }
    } routes{store, io_pool, gate_mu, gate_cv, stream_opened, release_read};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();

    std::string downloaded;
    int status = 0;
    std::thread client_thr([&] {
        auto resp = tela::serve_test::request(srv.port(), "GET", "/v1/videos/vid_stream/content");
        status = resp.status;
        downloaded = std::move(resp.body);
    });

    {
        std::unique_lock lk(gate_mu);
        require(gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return stream_opened; }),
                "timed out waiting for FileBodyStream to open FileReader");
    }

    require(store.erase("vid_stream") == serve::DeleteResult::ok, "DELETE while streaming must succeed");
    require(!store.get("vid_stream").has_value(), "new lookup after DELETE must be 404/nullopt");
    require(fs::exists(mp4_path), "file must remain alive while active FileBodyStream holds pin");

    {
        std::lock_guard lk(gate_mu);
        release_read = true;
    }
    gate_cv.notify_all();
    client_thr.join();

    require(status == 200 && downloaded.size() == k_size,
            "active stream must receive 100% of bytes");
    tela::Sha256 got_sha;
    got_sha.update(downloaded.data(), downloaded.size());
    require(got_sha.digest() == want_sha, "downloaded bytes SHA-256 mismatch");

    srv.stop();
    io_pool.stop();
    require(!fs::exists(mp4_path), "file must be unlinked once FileBodyStream closes");
    std::error_code rm_ec;
    fs::remove_all(work_dir, rm_ec);
    require(!rm_ec && !fs::exists(work_dir), "ephemeral work_dir must remove cleanly");
}

void test_video_sse_end_to_end_and_clean_fin_disconnect() {
    serve::Clock clock(1700000000LL);
    serve::JobStore store(clock, serve::JobStoreConfig{});

    struct SseRoutes final : serve::HttpRoutes {
        serve::JobStore& store;
        explicit SseRoutes(serve::JobStore& s) : store(s) {}

        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            const std::string_view p = req.path;
            constexpr std::string_view k_pfx = "/v1/videos/";
            constexpr std::string_view k_sfx = "/events";
            if (p.starts_with(k_pfx) && p.ends_with(k_sfx) &&
                p.size() > k_pfx.size() + k_sfx.size()) {
                const std::string_view id = p.substr(k_pfx.size(), p.size() - k_pfx.size() - k_sfx.size());
                if (!serve::VideoSse::attach(store, id, handle)) {
                    handle.send(serve::openai_error_response(404, "video job not found", "id"));
                }
                return;
            }
            handle.send(serve::openai_error_response(404, "not found"));
        }
    } routes{store};

    serve::AsyncServerOptions opts;
    opts.reactor_shards = 1;
    opts.parse_threads = 2;
    opts.heartbeat_interval_ms = 50;
    serve::AsyncServer srv(opts, routes);
    require(srv.bind("127.0.0.1", 0), "bind failed");
    srv.start();
    const int port = srv.port();

    auto next_event = [](tela::serve_test::SseClient& cli, int timeout_ms = 2000)
        -> std::optional<tela::serve_test::SseFrame> {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const int rem = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                 deadline - std::chrono::steady_clock::now())
                                                 .count());
            if (rem <= 0) return std::nullopt;
            auto f = cli.next_frame(rem);
            if (!f.has_value()) return std::nullopt;
            if (!f->event.empty() || !f->data.empty()) return f;
        }
    };

    {
        require(store.enqueue(make_spec("sse_done")).has_value(), "enqueue sse_done");
        const auto c = store.try_claim("w", 60);
        require(c.has_value(), "claim sse_done");

        auto cli = tela::serve_test::SseClient::open(port, "/v1/videos/sse_done/events");
        require(cli.response_head().status == 200, "expected 200 SSE response");
        const auto ev0 = next_event(cli);
        require(ev0.has_value() && ev0->event == "progress",
                "expected initial progress SSE event");

        require(store.record_progress("sse_done", c->claim_epoch, 55), "progress 55");
        const auto ev1 = next_event(cli);
        require(ev1.has_value() && ev1->data.find("\"progress\":55") != std::string::npos,
                "expected progress=55 SSE event");

        require(store.complete("sse_done", c->claim_epoch, {}, 0), "complete sse_done");
        const auto ev2 = next_event(cli);
        require(ev2.has_value() && ev2->event == "completed" &&
                    ev2->data.find("\"status\":\"completed\"") != std::string::npos,
                "expected completed SSE event");
        require(!next_event(cli).has_value(), "SSE stream must terminate cleanly after completed");
        require(store.stats().active_watches == 0, "watch must be cleaned up after completed");
    }

    {
        require(store.enqueue(make_spec("sse_cancel")).has_value(), "enqueue sse_cancel");
        const auto c = store.try_claim("w", 60);
        require(c.has_value(), "claim sse_cancel");

        auto cli = tela::serve_test::SseClient::open(port, "/v1/videos/sse_cancel/events");
        require(cli.response_head().status == 200, "expected 200 SSE cancel response");
        require(next_event(cli).has_value(), "expected initial event before cancel");

        require(store.erase("sse_cancel") == serve::DeleteResult::ok, "erase active job");
        const auto ev_fin = next_event(cli);
        require(ev_fin.has_value() && ev_fin->event == "failed" &&
                    ev_fin->data.find("\"status\":\"failed\"") != std::string::npos &&
                    ev_fin->data.find("\"cancelled\"") != std::string::npos,
                "erased active job must emit failed/cancelled SSE event");
    }

    {
        require(store.enqueue(make_spec("sse_fin")).has_value(), "enqueue sse_fin");
        const auto c = store.try_claim("w", 60);
        require(c.has_value(), "claim sse_fin");

        {
            auto cli = tela::serve_test::SseClient::open(port, "/v1/videos/sse_fin/events");
            require(cli.response_head().status == 200, "expected 200 SSE fin response");
            require(next_event(cli).has_value(), "expected initial SSE event");
            require(store.stats().active_watches == 1, "expected 1 active SSE watch");
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (store.stats().active_watches > 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(store.stats().active_watches == 0,
                "idle clean-FIN SSE client disconnect must remove watch promptly");
    }

    store.stop();
    srv.stop();
}

}  // namespace

int main() {
    return check::run("serve_queue", [] {
        test_conformance_in_memory();
        test_deferred_unlink_artifact_pin_over_live_file_stream();
        test_video_sse_end_to_end_and_clean_fin_disconnect();
    });
}
