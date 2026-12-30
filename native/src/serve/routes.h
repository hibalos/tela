#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace tela::serve {

inline constexpr std::size_t k_control_max_body_bytes = std::size_t{64} << 10;

enum class RouteId : std::uint8_t {
    unknown = 0,
    options_any,
    livez,
    readyz,
    health,
    metrics,
    models_list,
    models_get,
    refmods_list,
    free_vram,
    images_generations,
    images_edits,
    images_content,
    videos_create,
    videos_remix,
    videos_list,
    videos_get,
    videos_content,
    videos_preview,
    videos_events,
    videos_delete,
    legacy_render,
};

inline constexpr std::size_t k_route_id_count =
    static_cast<std::size_t>(RouteId::legacy_render) + 1;

constexpr std::string_view name_of(RouteId id) noexcept {
    switch (id) {
        case RouteId::unknown: return "unknown";
        case RouteId::options_any: return "options";
        case RouteId::livez: return "livez";
        case RouteId::readyz: return "readyz";
        case RouteId::health: return "health";
        case RouteId::metrics: return "metrics";
        case RouteId::models_list: return "models_list";
        case RouteId::models_get: return "models_get";
        case RouteId::refmods_list: return "refmods_list";
        case RouteId::free_vram: return "free";
        case RouteId::images_generations: return "images_generations";
        case RouteId::images_edits: return "images_edits";
        case RouteId::images_content: return "images_content";
        case RouteId::videos_create: return "videos_create";
        case RouteId::videos_remix: return "videos_remix";
        case RouteId::videos_list: return "videos_list";
        case RouteId::videos_get: return "videos_get";
        case RouteId::videos_content: return "videos_content";
        case RouteId::videos_preview: return "videos_preview";
        case RouteId::videos_events: return "videos_events";
        case RouteId::videos_delete: return "videos_delete";
        case RouteId::legacy_render: return "legacy_render";
    }
    return "unknown";
}

struct RouteMatch {
    RouteId id = RouteId::unknown;
    std::string_view param{};
};

namespace detail {

constexpr std::string_view route_single_segment_suffix(std::string_view path,
                                                       std::string_view prefix) noexcept {
    if (path.size() <= prefix.size() || !path.starts_with(prefix)) return {};
    const std::string_view id = path.substr(prefix.size());
    return id.find('/') == std::string_view::npos ? id : std::string_view{};
}

constexpr std::string_view route_single_segment_between(std::string_view path,
                                                        std::string_view prefix,
                                                        std::string_view suffix) noexcept {
    if (path.size() <= prefix.size() + suffix.size() || !path.starts_with(prefix) ||
        !path.ends_with(suffix)) {
        return {};
    }
    const std::string_view id =
        path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
    return id.find('/') == std::string_view::npos ? id : std::string_view{};
}

}  // namespace detail

constexpr RouteMatch match_route(std::string_view method, std::string_view path) noexcept {
    if (method == "OPTIONS") return {RouteId::options_any, {}};
    if (method == "GET") {
        if (path == "/livez") return {RouteId::livez, {}};
        if (path == "/readyz") return {RouteId::readyz, {}};
        if (path == "/health") return {RouteId::health, {}};
        if (path == "/metrics") return {RouteId::metrics, {}};
        if (path == "/v1/models") return {RouteId::models_list, {}};
        if (const std::string_view id = detail::route_single_segment_suffix(path, "/v1/models/");
            !id.empty()) {
            return {RouteId::models_get, id};
        }
        if (path == "/v1/refmods") return {RouteId::refmods_list, {}};
        if (const std::string_view id =
                detail::route_single_segment_between(path, "/v1/images/", "/content");
            !id.empty()) {
            return {RouteId::images_content, id};
        }
        if (path == "/v1/videos") return {RouteId::videos_list, {}};
        if (const std::string_view id =
                detail::route_single_segment_between(path, "/v1/videos/", "/content");
            !id.empty()) {
            return {RouteId::videos_content, id};
        }
        if (const std::string_view id =
                detail::route_single_segment_between(path, "/v1/videos/", "/preview");
            !id.empty()) {
            return {RouteId::videos_preview, id};
        }
        if (const std::string_view id =
                detail::route_single_segment_between(path, "/v1/videos/", "/events");
            !id.empty()) {
            return {RouteId::videos_events, id};
        }
        if (const std::string_view id = detail::route_single_segment_suffix(path, "/v1/videos/");
            !id.empty()) {
            return {RouteId::videos_get, id};
        }
        return {RouteId::unknown, {}};
    }
    if (method == "POST") {
        if (path == "/free") return {RouteId::free_vram, {}};
        if (path == "/v1/images/generations") return {RouteId::images_generations, {}};
        if (path == "/v1/images/edits") return {RouteId::images_edits, {}};
        if (path == "/v1/videos") return {RouteId::videos_create, {}};
        if (const std::string_view id =
                detail::route_single_segment_between(path, "/v1/videos/", "/remix");
            !id.empty()) {
            return {RouteId::videos_remix, id};
        }
        if (path == "/render") return {RouteId::legacy_render, {}};
        return {RouteId::unknown, {}};
    }
    if (method == "DELETE") {
        if (const std::string_view id = detail::route_single_segment_suffix(path, "/v1/videos/");
            !id.empty()) {
            return {RouteId::videos_delete, id};
        }
        return {RouteId::unknown, {}};
    }
    return {RouteId::unknown, {}};
}

constexpr bool is_fast_route(RouteId id) noexcept {
    switch (id) {
        case RouteId::options_any:
        case RouteId::livez:
        case RouteId::readyz:
        case RouteId::health:
        case RouteId::metrics:
        case RouteId::models_list:
        case RouteId::models_get:
        case RouteId::refmods_list:
        case RouteId::videos_list:
        case RouteId::videos_get:
        case RouteId::videos_preview:
            return true;
        case RouteId::unknown:
        case RouteId::free_vram:
        case RouteId::images_generations:
        case RouteId::images_edits:
        case RouteId::images_content:
        case RouteId::videos_create:
        case RouteId::videos_remix:
        case RouteId::videos_content:
        case RouteId::videos_events:
        case RouteId::videos_delete:
        case RouteId::legacy_render:
            return false;
    }
    return false;
}

constexpr bool requires_auth(RouteId id) noexcept {
    switch (id) {
        case RouteId::models_list:
        case RouteId::models_get:
        case RouteId::refmods_list:
        case RouteId::free_vram:
        case RouteId::images_generations:
        case RouteId::images_edits:
        case RouteId::images_content:
        case RouteId::videos_create:
        case RouteId::videos_remix:
        case RouteId::videos_list:
        case RouteId::videos_get:
        case RouteId::videos_content:
        case RouteId::videos_preview:
        case RouteId::videos_events:
        case RouteId::videos_delete:
        case RouteId::legacy_render:
            return true;
        case RouteId::unknown:
        case RouteId::options_any:
        case RouteId::livez:
        case RouteId::readyz:
        case RouteId::health:
        case RouteId::metrics:
            return false;
    }
    return false;
}

constexpr std::size_t route_max_body_bytes(RouteId id, std::size_t max_upload_bytes) noexcept {
    switch (id) {
        case RouteId::images_generations:
        case RouteId::images_edits:
        case RouteId::videos_create:
        case RouteId::videos_remix:
        case RouteId::legacy_render:
            return max_upload_bytes;
        case RouteId::unknown:
        case RouteId::options_any:
        case RouteId::livez:
        case RouteId::readyz:
        case RouteId::health:
        case RouteId::metrics:
        case RouteId::models_list:
        case RouteId::models_get:
        case RouteId::refmods_list:
        case RouteId::free_vram:
        case RouteId::images_content:
        case RouteId::videos_list:
        case RouteId::videos_get:
        case RouteId::videos_content:
        case RouteId::videos_preview:
        case RouteId::videos_events:
        case RouteId::videos_delete:
            return k_control_max_body_bytes;
    }
    return k_control_max_body_bytes;
}

constexpr std::string_view allowed_methods_for_path(std::string_view path,
                                                    bool allow_legacy_render = true) noexcept {
    if (path == "/livez" || path == "/readyz" || path == "/health" || path == "/metrics" ||
        path == "/v1/models" || path == "/v1/refmods" ||
        !detail::route_single_segment_suffix(path, "/v1/models/").empty() ||
        !detail::route_single_segment_between(path, "/v1/images/", "/content").empty() ||
        !detail::route_single_segment_between(path, "/v1/videos/", "/content").empty() ||
        !detail::route_single_segment_between(path, "/v1/videos/", "/preview").empty() ||
        !detail::route_single_segment_between(path, "/v1/videos/", "/events").empty()) {
        return "GET";
    }
    if (path == "/free" || (path == "/render" && allow_legacy_render) ||
        path == "/v1/images/generations" || path == "/v1/images/edits" ||
        !detail::route_single_segment_between(path, "/v1/videos/", "/remix").empty()) {
        return "POST";
    }
    if (path == "/v1/videos") return "GET, POST";
    if (!detail::route_single_segment_suffix(path, "/v1/videos/").empty()) return "GET, DELETE";
    return {};
}

}  // namespace tela::serve
