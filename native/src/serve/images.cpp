#include "serve/http.h"

#include "core/base64.h"
#include "core/fetch.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr std::array<std::string_view, 8> k_ignored_image_keys = {
    "quality", "background", "style", "user", "input_fidelity", "moderation",
    "safety_identifier", "complexity",
};

constexpr int k_max_partial_images = 64;

bool is_ignored_image_key(std::string_view key) noexcept {
    for (std::string_view k : k_ignored_image_keys) {
        if (key == k) return true;
    }
    return false;
}

bool is_image_ref_field(std::string_view norm) noexcept {
    return norm == "image" || norm == "image[]" || norm == "images" || norm == "ref" ||
           norm == "refs";
}

struct ParsedImageBody {
    cli::RenderSpec spec;
    std::string response_format = "b64_json";
    std::string output_format = "png";
    std::string mask_path;
    std::string mask_suffix;
    const engine::Family* family = nullptr;
    std::optional<engine::ModelSpec> mspec;
    int count = 1;
    bool stream = false;
    int partial_images = 0;
};

nlohmann::json image_event(const ImageRenderRequest& item, std::string_view kind,
                           std::string_view image, int width, int height, std::string_view format,
                           std::int64_t created_at) {
    return {{"type", std::string(item.is_edit ? "image_edit." : "image_generation.") + std::string(kind)},
            {"b64_json", base64::encode(image)},
            {"created_at", created_at},
            {"size", std::to_string(width) + "x" + std::to_string(height)},
            {"background", "opaque"},
            {"output_format", format}};
}

class ImageSse final : public SseStream {
  public:
    ImageSse(AsyncResponseHandle handle_in, std::shared_ptr<SyncCancelToken> token_in,
             std::atomic<int>& active_in) noexcept
        : handle_(std::move(handle_in)), token_(std::move(token_in)), active_(active_in) {
        active_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ImageSse() noexcept override { active_.fetch_sub(1, std::memory_order_acq_rel); }

    void push(const nlohmann::json& event) {
        std::string text = "event: " + event.at("type").get<std::string>() + "\ndata: " +
                           event.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                           "\n\n";
        {
            std::lock_guard lk(mu_);
            if (gone_) return;
            events_.push_back(std::move(text));
        }
        handle_.wake_sse();
    }

    void close() noexcept {
        {
            std::lock_guard lk(mu_);
            closed_ = true;
        }
        handle_.wake_sse();
    }

    PumpStatus pump(std::string& out) override {
        std::lock_guard lk(mu_);
        if (events_.empty()) return closed_ ? PumpStatus::eof_clean : PumpStatus::wait;
        out += events_.front();
        events_.pop_front();
        return PumpStatus::more;
    }

    void on_disconnect() override {
        {
            std::lock_guard lk(mu_);
            gone_ = true;
            events_.clear();
        }
        token_->trigger_disconnect();
    }

  private:
    const AsyncResponseHandle handle_;
    const std::shared_ptr<SyncCancelToken> token_;
    std::atomic<int>& active_;
    std::mutex mu_;
    std::deque<std::string> events_;
    bool closed_ = false;
    bool gone_ = false;
};

}  // namespace

void Server::on_images_generations(const HttpRequest& req, AsyncResponseHandle handle,
                                   std::string_view req_id, Clock::SteadyPoint t0) {
    on_images_render(req, std::move(handle), false, req_id, RouteId::images_generations, t0);
}

void Server::on_images_edits(const HttpRequest& req, AsyncResponseHandle handle,
                             std::string_view req_id, Clock::SteadyPoint t0) {
    on_images_render(req, std::move(handle), true, req_id, RouteId::images_edits, t0);
}

void Server::on_images_render(const HttpRequest& req, AsyncResponseHandle handle, bool is_edit,
                              std::string_view req_id, RouteId route_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, route_id, req_id, t0);
    if (!pin) return;

    cli::ScopedTempFiles temps;
    const cli::MediaResolver resolver = make_media_resolver(temps, false);
    ParsedImageBody parsed;

    if (is_multipart_request(req)) {
        if (!is_edit) {
            throw cli::BadRequest("multipart/form-data is only supported on /v1/images/edits");
        }
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) {
            throw ServeError(mp.status, mp.error);
        }

        resolve_model_or_default(find_multipart_value_ci(mp.form, "model"), {}, parsed.spec.model,
                                 parsed.family, parsed.mspec);
        std::optional<std::string> size_val;
        std::optional<std::string> width_val;
        std::optional<std::string> height_val;
        MaskModifiers mask_mods{};
        bool has_prompt = false;

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (norm == "model" || is_ignored_image_key(norm)) continue;
            if (try_parse_multipart_mask_mod(norm, part.bytes(), mask_mods)) continue;
            if (norm == "prompt") {
                cli::apply_spec_field(parsed.spec, "prompt", part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
                has_prompt = true;
            } else if (norm == "size") {
                size_val = std::string(part.bytes());
            } else if (norm == "width") {
                width_val = std::string(part.bytes());
            } else if (norm == "height") {
                height_val = std::string(part.bytes());
            } else if (norm == "n") {
                parsed.count = parse_int_range(part.bytes(), "n", 1, 10);
            } else if (norm == "response_format") {
                parsed.response_format = parse::ascii_lower(parse::trim(part.bytes()));
            } else if (norm == "output_format") {
                parsed.output_format = parse::ascii_lower(parse::trim(part.bytes()));
            } else if (norm == "output_compression") {
                parsed.spec.output_compression =
                    parse_int_range(part.bytes(), "output_compression", 0, 100);
            } else if (norm == "stream") {
                parsed.stream =
                    parse::toggle("stream", parse::ascii_lower(parse::trim(part.bytes())));
            } else if (norm == "partial_images") {
                parsed.partial_images =
                    parse_int_range(part.bytes(), "partial_images", 0, k_max_partial_images);
            } else if (is_image_ref_field(norm)) {
                parsed.spec.refs.push_back(materialize_or_resolve_part(resolver, part, ".png"));
            } else if (norm == "mask" || norm == "inpaint_mask") {
                assign_mask_once(parsed.mask_path,
                                 materialize_or_resolve_part(resolver, part, ".png"), part.name);
            } else if (norm == "options" || norm == "options[]") {
                apply_multipart_options(parsed.spec, part.bytes(), parsed.family, resolver);
            } else if (!part.filename.empty()) {
                apply_multipart_upload_option(parsed.spec, resolver, part.name, part.bytes(),
                                              part.filename, part.content_type, parsed.family);
            } else if (const engine::OptionDef* def =
                           cli::find_known_option(normalize_option_key(part.name), parsed.family);
                       def && def->http == engine::HttpMode::upload_only && part.is_binary()) {
                apply_multipart_upload_option(parsed.spec, resolver, part.name, part.bytes(), {},
                                              part.content_type, parsed.family);
            } else {
                cli::apply_spec_field(parsed.spec, part.name, part.bytes(),
                                      cli::SpecMode::http_upload, parsed.family, &resolver);
            }
        }
        (void)validate_http_upscaler_and_prompt(parsed.spec, parsed.mspec, parsed.family,
                                                has_prompt, false, false);
        apply_http_geometry(parsed.spec, size_val, width_val, height_val, parsed.family, resolver);
        parsed.mask_suffix = build_mask_suffix(mask_mods, !parsed.mask_path.empty());
    } else {
        nlohmann::json j = parse_json_object(req.body);
        resolve_json_model(j, {}, parsed.spec.model, parsed.family, parsed.mspec);
        auto take_str = [&](const char* k, std::string& dst) {
            if (!j.contains(k) || j[k].is_null()) return;
            if (!j[k].is_string()) {
                throw cli::BadRequest("'" + std::string(k) + "' must be a string", k);
            }
            dst = parse::ascii_lower(j[k].get<std::string>());
            j.erase(k);
        };
        if (j.contains("n") && !j["n"].is_null()) {
            parsed.count = parse_json_int_range(j["n"], "n", 1, 10);
            j.erase("n");
        }
        if (j.contains("stream") && !j["stream"].is_null()) {
            if (!j["stream"].is_boolean()) {
                throw cli::BadRequest("'stream' must be a boolean", "stream");
            }
            parsed.stream = j["stream"].get<bool>();
            j.erase("stream");
        }
        if (j.contains("partial_images")) {
            if (!j["partial_images"].is_null()) {
                parsed.partial_images = parse_json_int_range(j["partial_images"], "partial_images",
                                                             0, k_max_partial_images);
            }
            j.erase("partial_images");
        }
        if (j.contains("output_compression") && !j["output_compression"].is_null()) {
            parsed.spec.output_compression =
                parse_json_int_range(j["output_compression"], "output_compression", 0, 100);
            j.erase("output_compression");
        }
        take_str("response_format", parsed.response_format);
        take_str("output_format", parsed.output_format);
        for (std::string_view k : k_ignored_image_keys) j.erase(std::string(k));

        if (is_edit) {
            for (const char* field : {"image", "images"}) {
                if (!j.contains(field) || j[field].is_null()) continue;
                const auto& v = j[field];
                if (v.is_string() || v.is_object()) {
                    parsed.spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ".png"));
                } else if (v.is_array()) {
                    for (const auto& item : v) {
                        parsed.spec.refs.push_back(
                            resolve_ref_json_item(item, field, resolver, ".png"));
                    }
                } else {
                    throw cli::BadRequest(
                        "'" + std::string(field) + "' must be a string, object, or array", field);
                }
                j.erase(field);
            }
        }
        std::optional<std::string> size_val;
        std::optional<std::string> width_val;
        std::optional<std::string> height_val;
        extract_typed_refs_and_inpaint_mask(j, parsed.spec, resolver, parsed.mask_path,
                                            parsed.mask_suffix);
        extract_json_geometry(j, size_val, width_val, height_val);
        cli::parse_spec_json(j, parsed.spec, cli::SpecMode::http_upload, parsed.family, &resolver,
                             false);
        (void)validate_http_upscaler_and_prompt(parsed.spec, parsed.mspec, parsed.family,
                                                !parsed.spec.prompt.empty(), false, true);
        apply_http_geometry(parsed.spec, size_val, width_val, height_val, parsed.family, resolver);
    }

    const engine::OptionDef* edit_canvas_def =
        cli::find_known_role(engine::OptionRole::edit_canvas, parsed.family);
    const bool has_edit_canvas =
        edit_canvas_def && cli::has_option_key(parsed.spec.options, edit_canvas_def->key);
    if (is_edit && parsed.spec.refs.empty() && !has_edit_canvas) {
        throw cli::BadRequest(is_multipart_request(req) ? "missing required 'image' file upload"
                                                        : "missing required 'image' input",
                              "image");
    }
    if (parsed.response_format != "b64_json" && parsed.response_format != "url") {
        throw cli::BadRequest("'response_format' must be b64_json or url", "response_format");
    }
    if (parsed.stream && parsed.count != 1) {
        throw cli::BadRequest("'n' must be 1 when stream is true", "n");
    }
    if (parsed.stream && parsed.response_format != "b64_json") {
        throw cli::BadRequest("'response_format' must be b64_json when stream is true",
                              "response_format");
    }
    if (parsed.output_format == "jpg") parsed.output_format = "jpeg";
    if (parsed.output_format != "png" && parsed.output_format != "jpeg" &&
        parsed.output_format != "webp") {
        throw cli::BadRequest("'output_format' must be png, jpeg, or webp", "output_format");
    }
    if (!cli::dub_source_video(parsed.spec.options).empty()) {
        throw cli::BadRequest("--dub requires a video endpoint", "dub");
    }

    wire_mask(parsed.spec, parsed.mask_path, temps, parsed.family, parsed.mask_suffix, is_edit);
    parsed.spec.frames = 1;
    cli::validate_spec_geometry(parsed.spec);
    preflight_validate_spec(parsed.spec, parsed.family, parsed.mspec);

    const std::string ext = parsed.output_format == "jpeg"
                                ? ".jpg"
                                : (parsed.output_format == "webp" ? ".webp" : ".png");
    const std::string ctype = parsed.output_format == "jpeg"
                                  ? "image/jpeg"
                                  : (parsed.output_format == "webp" ? "image/webp"
                                                                    : "image/png");
    const std::string url_base =
        parsed.response_format == "url" ? safe_url_base(req) : std::string{};
    const std::uint64_t base_seed = parsed.spec.seed;

    const auto make_item = [&](std::uint64_t seed, const std::string& img_id) {
        ImageRenderRequest item;
        item.spec = parsed.spec;
        item.spec.seed = seed;
        item.output_path = work_dir_ / parse::path_from_utf8(img_id + ext);
        item.spec.out = parse::utf8_from_path(item.output_path);
        item.model = item.spec.model;
        item.prompt = item.spec.prompt;
        item.size = item.spec.size;
        item.width = item.spec.width;
        item.height = item.spec.height;
        item.seed = item.spec.seed;
        item.response_format = parsed.response_format;
        item.output_format = parsed.output_format;
        item.output_compression = item.spec.output_compression;
        item.is_edit = is_edit;
        item.refs = item.spec.refs;
        item.mask_path = parsed.mask_path;
        item.mask_suffix = parsed.mask_suffix;
        return item;
    };

    if (parsed.stream) {
        if (const ServerPhase phase = gate_.phase(); phase != ServerPhase::ready) {
            throw ServeError(503,
                             phase == ServerPhase::loading ? "server is still loading weights"
                                                           : "server is shutting down",
                             std::nullopt, "service_unavailable", {{"Retry-After", "2"}});
        }
        metrics_.record_request(route_id, 200);
        stream_image(handle,
                     make_item(base_seed == 0 ? cli::random_seed() : base_seed, next_id("img")),
                     parsed.partial_images, req_id);
        log_request(req_id, req.method, req.path, 200,
                    std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count());
        return;
    }

    const std::shared_ptr<SyncCancelToken> sync_token = attach_sync_disconnect(handle);
    if (sync_token->is_cancelled()) return;

    struct StagedImage {
        std::string id;
        fs::path path;
        std::uint64_t bytes = 0;
    };
    std::vector<StagedImage> staged;
    staged.reserve(static_cast<std::size_t>(parsed.count));
    TempFiles output_rollback;
    nlohmann::json data = nlohmann::json::array();
    int out_w = parsed.spec.width;
    int out_h = parsed.spec.height;

    for (int i = 0; i < parsed.count; ++i) {
        if (gate_.phase() != ServerPhase::ready) {
            throw ServeError(503, "server is shutting down", std::nullopt, "service_unavailable");
        }
        std::uint64_t seed = cli::random_seed();
        if (base_seed != 0) {
            seed = base_seed + static_cast<std::uint64_t>(i);
            if (seed < base_seed) ++seed;
        }
        const std::string img_id = next_id("img");
        const ImageRenderRequest item = make_item(seed, img_id);
        const fs::path& out_path = item.output_path;
        output_rollback.push(out_path);

        const ImageRenderResult rr = router_.run_sync_image(item, sync_token);
        const fs::path final_path = rr.output_path.empty() ? out_path : rr.output_path;
        if (rr.width > 0) out_w = rr.width;
        if (rr.height > 0) out_h = rr.height;

        std::error_code sz_ec;
        const std::uint64_t sz = fs::file_size(final_path, sz_ec);
        if (parsed.response_format == "url") {
            staged.push_back(StagedImage{img_id, final_path, sz_ec ? 0ULL : sz});
            data.push_back({{"url", url_base + "/v1/images/" + img_id + "/content"}});
        } else {
            data.push_back({{"b64_json", base64::encode(read_file_bytes(final_path))}});
        }
    }

    if (parsed.response_format == "url") {
        output_rollback.release_without_delete();
        for (StagedImage& img : staged) {
            jobs_.store_image(std::move(img.id), img.path, img.bytes, ctype);
        }
    }

    const std::string resolved_model =
        parsed.spec.model.empty() ? router_.default_model() : parsed.spec.model;
    const nlohmann::json body = {
        {"created", clock_.unix_now()},
        {"model", resolved_model},
        {"data", std::move(data)},
        {"background", "opaque"},
        {"output_format", parsed.output_format},
        {"size", std::to_string(out_w) + "x" + std::to_string(out_h)},
    };
    temps.clear();
    output_rollback.clear();
    finish_async(req, handle, route_id, json_response(200, body), req_id, t0);
}

void Server::stream_image(AsyncResponseHandle handle, ImageRenderRequest item, int partial_images,
                          std::string_view req_id) {
    const std::shared_ptr<SyncCancelToken> token = router_.make_sync_cancel_token();
    const auto events = std::make_shared<ImageSse>(handle, token, active_sse_streams_);
    handle.start_sse(events, base_headers(req_id));

    TempFiles output_rollback;
    output_rollback.push(item.output_path);
    int sent = 0;
    const PreviewFn on_preview = [&](const PreviewFrame& frame) {
        if (!frame.png || frame.steps <= 0 || frame.step < 0 || frame.step >= frame.steps ||
            partial_images <= 0) {
            return;
        }
        const int limit = std::min(partial_images, frame.steps);
        if (limit <= 0 || sent >= limit) return;
        const std::int64_t current_bucket =
            (static_cast<std::int64_t>(frame.step) + 1) * limit / frame.steps;
        const std::int64_t prior_bucket =
            static_cast<std::int64_t>(frame.step) * limit / frame.steps;
        if (current_bucket == prior_bucket) return;
        nlohmann::json event = image_event(item, "partial_image", *frame.png, frame.width,
                                           frame.height, "png", clock_.unix_now());
        event["partial_image_index"] = sent++;
        event["step"] = frame.step + 1;
        event["steps"] = frame.steps;
        events->push(event);
    };
    const auto push_error = [&](int status, std::string_view message,
                                const std::optional<std::string>& code,
                                const std::optional<std::string>& param) {
        nlohmann::json event = openai_error_json(status, message, param, code);
        event["type"] = "error";
        events->push(event);
    };

    try {
        const ImageRenderResult result =
            router_.run_sync_image(item, token, partial_images > 0 ? on_preview : PreviewFn{});
        const fs::path& path = result.output_path.empty() ? item.output_path : result.output_path;
        events->push(image_event(item, "completed", read_file_bytes(path),
                                 result.width > 0 ? result.width : item.width,
                                 result.height > 0 ? result.height : item.height,
                                 item.output_format, clock_.unix_now()));
    } catch (const ServeError& err) {
        push_error(err.status, err.what(), err.code, err.param);
    } catch (const cli::BadRequest& err) {
        push_error(err.status, err.what(), err.code, err.param);
    } catch (const parse::ValidationError& err) {
        push_error(400, err.what(), std::nullopt,
                   err.param.empty() ? std::nullopt : std::optional<std::string>(err.param));
    } catch (const std::exception& err) {
        push_error(500, err.what(), std::nullopt, std::nullopt);
    }
    events->close();
}

void Server::on_images_content(const HttpRequest& req, std::string_view image_id,
                               AsyncResponseHandle handle, std::string_view req_id,
                               Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    ImagePin img = jobs_.pin_image(image_id);
    if (!img) {
        finish_async(req, handle, RouteId::images_content,
                     fail(404, "image artifact not found: " + std::string(image_id), {},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }
    const std::string disp = parse::utf8_from_path(img.pin.local_path().filename());
    stream_pinned_file(req, std::move(handle), std::move(img.pin), std::move(img.content_type),
                       disp, req_id, RouteId::images_content, t0);
}

}  // namespace tela::serve
