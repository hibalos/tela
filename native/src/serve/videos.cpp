#include "serve/http.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr double k_default_video_fps = 24.0;
constexpr double k_default_video_seconds = 4.0;
constexpr std::string_view k_default_video_size = "720x1280";

std::optional<std::string_view> video_ref_fallback_ext(std::string_view norm) noexcept {
    if (norm == "input_reference" || norm == "image" || norm == "image[]" || norm == "images" ||
        norm == "ref" || norm == "refs") {
        return ".png";
    }
    if (norm == "video" || norm == "videos") return ".mp4";
    if (norm == "audio" || norm == "audios") return ".wav";
    return std::nullopt;
}

struct SseCounterPin {
    std::atomic<int>* counter = nullptr;

    explicit SseCounterPin(std::atomic<int>* c) noexcept : counter(c) {
        if (counter != nullptr) counter->fetch_add(1, std::memory_order_acq_rel);
    }
    ~SseCounterPin() noexcept {
        if (counter != nullptr) counter->fetch_sub(1, std::memory_order_acq_rel);
    }
    SseCounterPin(const SseCounterPin&) = delete;
    SseCounterPin& operator=(const SseCounterPin&) = delete;
};

struct ParsedVideoBody {
    const engine::Family* family = nullptr;
    std::optional<engine::ModelSpec> mspec;
    std::optional<std::string> size_val;
    std::optional<std::string> width_val;
    std::optional<std::string> height_val;
    std::string mask_path;
    std::string mask_suffix;
    std::vector<cli::ShotEntry> shots;
    bool has_preview = false;
    bool standalone_up = false;
};

}  // namespace

void Server::on_videos_create(const HttpRequest& req, std::string_view remix_from,
                              AsyncResponseHandle handle, std::string_view req_id,
                              RouteId route_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, route_id, req_id, t0);
    if (!pin) return;

    cli::ScopedTempFiles temps;
    const cli::MediaResolver resolver = make_media_resolver(temps, false);
    JobSpec job;
    job.has_render_spec = true;

    std::string remix_model;
    std::string remix_size;
    int remix_width = 0;
    int remix_height = 0;
    int remix_frames = 0;
    std::optional<double> remix_seconds;
    std::string remix_preview;
    std::string remix_source_path;

    if (!remix_from.empty()) {
        ArtifactPin src_pin = jobs_.pin_artifact(remix_from);
        const std::optional<JobSnapshot> src_snap = jobs_.get(remix_from);
        if (!src_pin) {
            if (!src_snap.has_value()) {
                throw cli::BadRequest("video job not found: " + std::string(remix_from),
                                      "video_id", 404, "not_found");
            }
            throw cli::BadRequest("video job must be completed before remixing", "video_id", 400,
                                  "invalid_value");
        }
        job.remixed_from_video_id = std::string(remix_from);
        remix_source_path = parse::utf8_from_path(src_pin.local_path());
        job.payload_json["remix_source_path"] = remix_source_path;
        job.ref_pins.push_back(std::move(src_pin));
        if (src_snap.has_value()) {
            remix_model = src_snap->model;
            if (src_snap->has_render_spec) {
                remix_size = src_snap->render_spec.size;
                remix_width = src_snap->render_spec.width;
                remix_height = src_snap->render_spec.height;
                remix_frames = src_snap->render_spec.frames;
                remix_seconds = src_snap->render_spec.seconds;
                remix_preview = src_snap->render_spec.preview;
            } else {
                remix_size = src_snap->size_label;
                remix_frames = src_snap->frames;
                if (src_snap->seconds > 0.0) remix_seconds = src_snap->seconds;
            }
        }
    }

    ParsedVideoBody parsed;
    if (is_multipart_request(req)) {
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) throw ServeError(mp.status, mp.error);

        resolve_model_or_default(find_multipart_value_ci(mp.form, "model"), remix_model,
                                 job.render_spec.model, parsed.family, parsed.mspec);
        MaskModifiers mask_mods{};
        bool has_prompt = false;

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (norm == "model") continue;
            if (try_parse_multipart_mask_mod(norm, part.bytes(), mask_mods)) continue;
            if (norm == "prompt") {
                cli::apply_spec_field(job.render_spec, "prompt", part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
                has_prompt = true;
            } else if (norm == "shots") {
                parsed.shots = cli::load_shots_json(std::string(part.bytes()),
                                                    cli::SpecMode::http_upload, parsed.family,
                                                    &resolver);
            } else if (norm == "preview") {
                const std::string low = parse::ascii_lower(parse::trim(part.bytes()));
                if (low == "true" || low == "1") {
                    job.render_spec.preview = "on";
                } else if (low == "false" || low == "0") {
                    job.render_spec.preview = "off";
                } else {
                    job.render_spec.preview = cli::validate_http_preview(part.bytes());
                }
                parsed.has_preview = true;
            } else if (norm == "size") {
                parsed.size_val = std::string(part.bytes());
            } else if (norm == "width") {
                parsed.width_val = std::string(part.bytes());
            } else if (norm == "height") {
                parsed.height_val = std::string(part.bytes());
            } else if (norm == "input_reference[image_url]") {
                job.render_spec.refs.push_back(
                    resolver.resolve_media("input_reference", part.bytes(), ".png"));
            } else if (norm == "input_reference[file_id]") {
                throw cli::BadRequest(
                    "Files API 'file_id' is not supported for 'input_reference'; pass a data URI or multipart upload",
                    "input_reference", 400, "invalid_value");
            } else if (const auto ext = video_ref_fallback_ext(norm)) {
                job.render_spec.refs.push_back(materialize_or_resolve_part(resolver, part, *ext));
            } else if (norm == "mask" || norm == "inpaint_mask") {
                const std::string low = parse::ascii_lower(parse::trim(part.bytes()));
                if (norm == "mask" && !part.is_binary() && (low == "off" || low == "none")) {
                    cli::apply_spec_field(job.render_spec, part.name, part.bytes(),
                                          cli::SpecMode::http_upload, parsed.family, &resolver);
                } else {
                    assign_mask_once(parsed.mask_path,
                                     materialize_or_resolve_part(resolver, part, ".png"),
                                     part.name);
                }
            } else if (norm == "options" || norm == "options[]") {
                apply_multipart_options(job.render_spec, part.bytes(), parsed.family, resolver);
            } else if (!part.filename.empty()) {
                apply_multipart_upload_option(job.render_spec, resolver, part.name, part.bytes(),
                                              part.filename, part.content_type, parsed.family);
            } else if (const engine::OptionDef* def =
                           cli::find_known_option(normalize_option_key(part.name), parsed.family);
                       def && def->http == engine::HttpMode::upload_only && part.is_binary()) {
                apply_multipart_upload_option(job.render_spec, resolver, part.name, part.bytes(),
                                              {}, part.content_type, parsed.family);
            } else {
                cli::apply_spec_field(job.render_spec, part.name, part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
            }
        }
        parsed.standalone_up = validate_http_upscaler_and_prompt(
            job.render_spec, parsed.mspec, parsed.family, has_prompt || !parsed.shots.empty(), true,
            false);
        apply_http_geometry(job.render_spec, parsed.size_val, parsed.width_val, parsed.height_val,
                            parsed.family, resolver);
        parsed.mask_suffix = build_mask_suffix(mask_mods, !parsed.mask_path.empty());
    } else {
        nlohmann::json j = parse_json_object(req.body);
        resolve_json_model(j, remix_model, job.render_spec.model, parsed.family, parsed.mspec);
        if (j.contains("input_reference") && !j["input_reference"].is_null()) {
            const auto& ir = j["input_reference"];
            if (ir.is_string()) {
                job.render_spec.refs.push_back(
                    resolver.resolve_media("input_reference", ir.get<std::string>(), ".png"));
            } else if (ir.is_object()) {
                if (ir.contains("file_id") && !ir["file_id"].is_null()) {
                    throw cli::BadRequest(
                        "Files API 'file_id' is not supported for 'input_reference'; pass 'image_url' or multipart upload",
                        "input_reference", 400, "invalid_value");
                }
                if (!ir.contains("image_url") || !ir["image_url"].is_string()) {
                    throw cli::BadRequest("'input_reference' object requires string 'image_url'",
                                          "input_reference", 400, "invalid_value");
                }
                job.render_spec.refs.push_back(resolver.resolve_media(
                    "input_reference", ir["image_url"].get<std::string>(), ".png"));
            } else {
                throw cli::BadRequest("'input_reference' must be a string or object",
                                      "input_reference");
            }
            j.erase("input_reference");
        }
        if (j.contains("shots") && !j["shots"].is_null()) {
            parsed.shots =
                cli::parse_shots_array(j["shots"], cli::SpecMode::http_upload, parsed.family,
                                       &resolver);
            j.erase("shots");
        }
        if (j.contains("preview") && !j["preview"].is_null()) {
            const auto& pv = j["preview"];
            if (pv.is_boolean()) {
                job.render_spec.preview = pv.get<bool>() ? "on" : "off";
            } else if (pv.is_string()) {
                job.render_spec.preview = cli::validate_http_preview(pv.get<std::string>());
            } else {
                throw cli::BadRequest("'preview' must be a boolean or string", "preview");
            }
            parsed.has_preview = true;
            j.erase("preview");
        }
        extract_typed_refs_and_inpaint_mask(j, job.render_spec, resolver, parsed.mask_path,
                                            parsed.mask_suffix);
        extract_json_geometry(j, parsed.size_val, parsed.width_val, parsed.height_val);
        cli::parse_spec_json(j, job.render_spec, cli::SpecMode::http_upload, parsed.family,
                             &resolver, false);
        parsed.standalone_up = validate_http_upscaler_and_prompt(
            job.render_spec, parsed.mspec, parsed.family,
            !job.render_spec.prompt.empty() || !parsed.shots.empty(), true, true);
        apply_http_geometry(job.render_spec, parsed.size_val, parsed.width_val, parsed.height_val,
                            parsed.family, resolver);
    }

    if (!remix_from.empty()) {
        if (!parsed.size_val && !parsed.width_val && !parsed.height_val &&
            !cli::has_option_key(job.render_spec.options, "megapixels")) {
            if (!remix_size.empty()) {
                cli::apply_spec_field(job.render_spec, "size", remix_size,
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
            } else {
                job.render_spec.width = remix_width;
                job.render_spec.height = remix_height;
            }
        }
        if (job.render_spec.frames == 0 && !job.render_spec.seconds) {
            job.render_spec.frames = remix_frames;
            job.render_spec.seconds = remix_seconds;
        }
        if (!parsed.has_preview && !remix_preview.empty()) {
            job.render_spec.preview = remix_preview;
        }
    }

    wire_mask(job.render_spec, parsed.mask_path, temps, parsed.family, parsed.mask_suffix, false);

    const std::string def_model = router_.default_model();
    if (!parsed.standalone_up && parsed.mspec && !parsed.mspec->supports_video) {
        throw cli::BadRequest("model '" +
                                  (job.render_spec.model.empty() ? def_model
                                                                 : job.render_spec.model) +
                                  "' does not support video",
                              "model");
    }

    const double fps = (parsed.mspec && parsed.mspec->default_fps > 0.f)
                           ? static_cast<double>(parsed.mspec->default_fps)
                           : k_default_video_fps;
    job.fps = fps;
    if (job.render_spec.frames == 0 && job.render_spec.seconds) {
        job.render_spec.frames =
            std::max(1, static_cast<int>(std::nearbyint(*job.render_spec.seconds * fps)));
    }
    cli::validate_spec_geometry(job.render_spec);
    preflight_validate_spec(job.render_spec, parsed.family, parsed.mspec);

    if (!parsed.shots.empty()) {
        if (!remix_from.empty()) {
            throw cli::BadRequest("shots cannot be combined with remix", "shots");
        }
        if (!job.render_spec.prompt.empty()) {
            throw cli::BadRequest("shots cannot be combined with prompt", "shots");
        }
        engine::ModelSpec standalone_spec{};
        standalone_spec.is_upscaler = true;
        const engine::ModelSpec* eff_sp =
            parsed.mspec ? &*parsed.mspec : (parsed.standalone_up ? &standalone_spec : nullptr);
        cli::validate_shots_upfront(job.render_spec, cli::parse_refs(job.render_spec.refs),
                                    parsed.shots, cli::SpecMode::http_upload, parsed.family,
                                    eff_sp);
        job.shots = std::move(parsed.shots);
        job.family = parsed.family;
    }

    if (!remix_from.empty()) {
        job.render_spec.refs.insert(job.render_spec.refs.begin(), remix_source_path);
    }

    job.id = next_id("vid");
    job.model = job.render_spec.model.empty() ? def_model : job.render_spec.model;
    job.prompt =
        (!job.shots.empty() && job.render_spec.prompt.empty()) ? job.shots[0].spec.prompt
                                                               : job.render_spec.prompt;
    job.size_label = !job.render_spec.size.empty()
                         ? job.render_spec.size
                         : (job.render_spec.width > 0
                                ? std::to_string(job.render_spec.width) + "x" +
                                      std::to_string(job.render_spec.height)
                                : std::string(k_default_video_size));
    if (!job.shots.empty()) {
        int total_frames = 0;
        for (const cli::ShotEntry& sh : job.shots) {
            const int sf = cli::resolve_frames_for_fps(sh.spec, job.fps);
            total_frames += sf > 0 ? sf : cli::resolve_frames_for_fps(job.render_spec, job.fps);
        }
        job.frames = total_frames;
        job.seconds = total_frames > 0 ? (static_cast<double>(total_frames) / job.fps)
                                       : k_default_video_seconds;
    } else {
        job.frames = job.render_spec.frames;
        job.seconds = job.render_spec.seconds
                          ? *job.render_spec.seconds
                          : (job.frames > 0 ? (static_cast<double>(job.frames) / job.fps)
                                            : k_default_video_seconds);
    }
    job.output_path = work_dir_ / parse::path_from_utf8(job.id + ".mp4");
    job.render_spec.out = parse::utf8_from_path(job.output_path);
    for (fs::path& p : temps.paths) job.temp_files.push(std::move(p));
    temps.paths.clear();

    const std::optional<JobSnapshot> queued = router_.enqueue_video(std::move(job));
    if (!queued.has_value()) {
        metrics_.record_rejection(RejectReason::queue_full);
        finish_async(req, handle, route_id,
                     fail(503, "video job queue is full", {{"Retry-After", "5"}},
                          "service_unavailable"),
                     req_id, t0);
        return;
    }
    finish_async(req, handle, route_id, json_response(202, format_video_job_json(*queued)), req_id,
                 t0);
}

HttpResponse Server::on_videos_list(const HttpRequest& req) {
    int limit = 20;
    if (const auto raw_limit = query_param(req.query, "limit")) {
        limit = parse_int_range(*raw_limit, "limit", 1, 100);
    }
    const std::string after = query_param(req.query, "after").value_or(std::string{});
    const std::string order =
        parse::ascii_lower(query_param(req.query, "order").value_or(std::string("desc")));
    if (order != "asc" && order != "desc") {
        throw cli::BadRequest("'order' must be asc or desc", "order");
    }

    const JobListPage page = jobs_.list(static_cast<std::size_t>(limit), after, order == "asc");
    nlohmann::json data = nlohmann::json::array();
    for (const JobSnapshot& snap : page.items) {
        data.push_back(format_video_job_json(snap));
    }
    return json_response(200,
                         {{"object", "list"},
                          {"data", std::move(data)},
                          {"first_id", page.first_id ? nlohmann::json(*page.first_id)
                                                     : nlohmann::json(nullptr)},
                          {"last_id", page.last_id ? nlohmann::json(*page.last_id)
                                                   : nlohmann::json(nullptr)},
                          {"has_more", page.has_more}});
}

HttpResponse Server::on_videos_get(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    std::vector<std::pair<std::string, std::string>> headers;
    if (snap->status == JobStatus::queued || snap->status == JobStatus::in_progress) {
        headers.emplace_back("openai-poll-after-ms", "1000");
    }
    return json_response(200, format_video_job_json(*snap), std::move(headers));
}

void Server::on_videos_content(const HttpRequest& req, std::string_view video_id,
                               AsyncResponseHandle handle, std::string_view req_id,
                               Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    if (const auto variant = query_param(req.query, "variant")) {
        const std::string low = parse::ascii_lower(*variant);
        if (!low.empty() && low != "video") {
            throw cli::BadRequest("unsupported variant '" + low + "'", "variant");
        }
    }

    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    if (snap->status == JobStatus::failed || snap->status == JobStatus::cancelled) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(400, "video job failed; no content available", {}, "video_failed", "id"),
                     req_id, t0);
        return;
    }
    if (snap->status != JobStatus::completed) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(409, "video job is not completed yet", {{"x-should-retry", "false"}},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }

    ArtifactPin pin = jobs_.pin_artifact(video_id);
    if (!pin) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video artifact missing: " + std::string(video_id), {},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }
    stream_pinned_file(req, std::move(handle), std::move(pin), "video/mp4",
                       std::string(video_id) + ".mp4", req_id, RouteId::videos_content, t0);
}

HttpResponse Server::on_videos_preview(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    if (is_terminal(snap->status)) {
        return fail(404, "preview is only available while a video job is in_progress", {},
                    "preview_unavailable", "id");
    }
    if (snap->status != JobStatus::in_progress || !snap->preview.png ||
        snap->preview.png->empty()) {
        return fail(404, "no preview frame available yet", {}, "preview_not_ready", "id");
    }

    HttpResponse res;
    res.status = 200;
    res.content_type = "image/png";
    res.body = *snap->preview.png;
    res.set_header("Cache-Control", "no-store");
    res.set_header("X-Tela-Preview-Step", std::to_string(snap->preview.step));
    res.set_header("X-Tela-Preview-Steps", std::to_string(snap->preview.steps));
    res.set_header("X-Tela-Preview-Seq", std::to_string(snap->preview.seq));
    return res;
}

void Server::on_videos_events(const HttpRequest& req, std::string_view video_id,
                              AsyncResponseHandle handle, std::string_view req_id,
                              Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    auto sse_pin = std::make_shared<SseCounterPin>(&active_sse_streams_);
    auto headers = base_headers(req_id);
    const bool attached = VideoSse::attach(
        jobs_, video_id, handle, std::move(headers),
        [sse_pin = std::move(sse_pin)](const JobSnapshot& snap) {
            (void)sse_pin;
            return format_video_sse_event(snap);
        });
    if (!attached) {
        finish_async(req, handle, RouteId::videos_events,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    metrics_.record_request(RouteId::videos_events, 200);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, 200, wall_ms);
}

HttpResponse Server::on_videos_delete(std::string_view video_id) {
    JobSnapshot snap;
    const DeleteResult res = jobs_.erase(video_id, &snap);
    switch (res) {
        case DeleteResult::ok:
            if (snap.status == JobStatus::cancelled) {
                (void)router_.cancel_video_job(video_id);
            }
            return json_response(
                200, {{"id", std::string(video_id)}, {"object", "video.deleted"}, {"deleted", true}});
        case DeleteResult::not_found:
            return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                        "id");
        case DeleteResult::conflict:
            return fail(409, "cannot delete a video job while in_progress",
                        {{"x-should-retry", "false"}}, std::nullopt, "id");
    }
    return fail(500, "unexpected delete result");
}

void Server::on_legacy_render(const HttpRequest& req, AsyncResponseHandle handle,
                              std::string_view req_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    if (!config_.allow_legacy_render) {
        finish_async(req, handle, RouteId::legacy_render,
                     fail(404,
                          "legacy POST /render is disabled (pass --allow-legacy-render to enable)"),
                     req_id, t0);
        return;
    }

    RequestPin pin = admit_or_reject_503(req, handle, RouteId::legacy_render, req_id, t0);
    if (!pin) return;

    warn("serve", "POST /render is deprecated; use /v1/videos or /v1/images/generations");

    try {
        nlohmann::json body = parse_json_object(req.body);
        cli::ScopedTempFiles temps;
        const cli::MediaResolver resolver = make_media_resolver(temps, true);
        LegacyRenderRequest legacy_req;
        const bool require_prompt = !static_cast<bool>(router_.backend().render_legacy);
        cli::parse_spec_json(body, legacy_req.spec, cli::SpecMode::local_fs, nullptr, &resolver,
                             require_prompt);
        if (legacy_req.spec.out.empty()) {
            throw cli::BadRequest("missing required string field 'out'", "out");
        }
        cli::validate_spec_geometry(legacy_req.spec);
        legacy_req.out = legacy_req.spec.out;
        legacy_req.body_json = std::move(body);

        const std::shared_ptr<SyncCancelToken> sync_token = attach_sync_disconnect(handle);
        if (sync_token->is_cancelled()) return;

        const LegacyRenderResult rr = router_.run_sync_legacy(legacy_req, sync_token);
        temps.clear();
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(200,
                                   {{"ok", true},
                                    {"out", rr.out},
                                    {"frames", rr.frames},
                                    {"width", rr.width},
                                    {"height", rr.height},
                                    {"wall_ms", rr.wall_ms},
                                    {"dit_ms", rr.dit_ms},
                                    {"encode_ms", rr.encode_ms},
                                    {"decode_ms", rr.decode_ms},
                                    {"io_ms", rr.io_ms},
                                    {"cache_hit", rr.cache_hit}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const ServeError& e) {
        if (e.status == 499 && handle.is_closed()) return;
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(e.status, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const cli::BadRequest& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(e.status, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const parse::ValidationError& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(400, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const std::exception& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(500, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    }
}

}  // namespace tela::serve
