#include "serve/multipart.h"

#include "core/parse.h"
#include "serve/transport.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace tela::serve {
namespace {

constexpr std::size_t k_max_filename_bytes = 255;

std::string_view trim_ows(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool is_tchar(unsigned char c) noexcept {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    switch (c) {
        case '!':
        case '#':
        case '$':
        case '%':
        case '&':
        case '\'':
        case '*':
        case '+':
        case '-':
        case '.':
        case '^':
        case '_':
        case '`':
        case '|':
        case '~':
            return true;
        default:
            return false;
    }
}

bool valid_token(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!is_tchar(c)) return false;
    }
    return true;
}

bool valid_boundary_chars(std::string_view b) noexcept {
    if (b.empty() || b.size() > k_max_boundary_bytes) return false;
    if (b.back() == ' ') return false;
    for (unsigned char c : b) {
        if (c < 0x20 || c >= 0x7f) return false;
    }
    return true;
}

struct HeaderParam {
    std::string key_lower;
    std::string value;
};

bool parse_semicolon_params(std::string_view raw, std::vector<HeaderParam>& out,
                            std::string& error_out) {
    std::size_t pos = 0;
    while (pos < raw.size()) {
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == ';')) ++pos;
        if (pos >= raw.size()) break;

        const std::size_t eq = raw.find('=', pos);
        const std::size_t semi = raw.find(';', pos);
        if (eq == std::string_view::npos || (semi != std::string_view::npos && semi < eq)) {
            error_out = "malformed header parameter";
            return false;
        }
        const std::string_view key = trim_ows(raw.substr(pos, eq - pos));
        if (!valid_token(key)) {
            error_out = "invalid header parameter name";
            return false;
        }
        pos = eq + 1;
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
        if (pos >= raw.size()) {
            error_out = "missing header parameter value";
            return false;
        }

        std::string val;
        if (raw[pos] == '"') {
            ++pos;
            bool closed = false;
            while (pos < raw.size()) {
                const char c = raw[pos++];
                if (c == '\\') {
                    if (pos >= raw.size()) {
                        error_out = "unterminated escape in quoted header parameter";
                        return false;
                    }
                    const unsigned char esc = static_cast<unsigned char>(raw[pos++]);
                    if (esc == '\r' || esc == '\n' || esc == '\0') {
                        error_out = "control character in quoted header parameter";
                        return false;
                    }
                    val.push_back(static_cast<char>(esc));
                } else if (c == '"') {
                    closed = true;
                    break;
                } else if (c == '\r' || c == '\n' || c == '\0') {
                    error_out = "control character in quoted header parameter";
                    return false;
                } else {
                    val.push_back(c);
                }
            }
            if (!closed) {
                error_out = "unterminated quoted header parameter";
                return false;
            }
            while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
            if (pos < raw.size() && raw[pos] != ';') {
                error_out = "unexpected trailing characters after quoted parameter";
                return false;
            }
        } else {
            const std::size_t end = raw.find(';', pos);
            const std::string_view tok =
                trim_ows(raw.substr(pos, end == std::string_view::npos ? raw.size() - pos : end - pos));
            for (unsigned char c : tok) {
                if (c < 0x20 || c >= 0x7f || c == '"') {
                    error_out = "invalid character in header parameter value";
                    return false;
                }
            }
            val.assign(tok);
            pos = end == std::string_view::npos ? raw.size() : end;
        }
        out.push_back({parse::ascii_lower(key), std::move(val)});
    }
    return true;
}

enum class DelimKind : std::uint8_t {
    none = 0,
    part,
    close,
    bare_lf,
};

DelimKind classify_after_delim(std::string_view data, std::size_t after_pos,
                               std::size_t& next_pos_out) noexcept {
    if (after_pos >= data.size()) return DelimKind::none;
    const char c0 = data[after_pos];
    if (c0 == '\n') return DelimKind::bare_lf;
    if (c0 == '\r') {
        if (after_pos + 1 < data.size() && data[after_pos + 1] == '\n') {
            next_pos_out = after_pos + 2;
            return DelimKind::part;
        }
        return DelimKind::none;
    }
    if (c0 == '-' && after_pos + 1 < data.size() && data[after_pos + 1] == '-') {
        const std::size_t tail = after_pos + 2;
        if (tail == data.size()) {
            next_pos_out = tail;
            return DelimKind::close;
        }
        if (data[tail] == '\n') return DelimKind::bare_lf;
        if (data[tail] == '\r' && tail + 1 < data.size() && data[tail + 1] == '\n') {
            next_pos_out = tail + 2;
            return DelimKind::close;
        }
        return DelimKind::none;
    }
    return DelimKind::none;
}

struct BoundaryHit {
    DelimKind kind = DelimKind::none;
    std::size_t delim_start = 0;
    std::size_t next_start = 0;
};

BoundaryHit find_next_boundary(std::string_view data, std::size_t search_from,
                               std::string_view crlf_delim) noexcept {
    std::size_t cursor = search_from;
    const std::size_t needle_len = crlf_delim.size();
    while (cursor < data.size()) {
        const std::size_t hit = data.find(crlf_delim, cursor);
        if (hit == std::string_view::npos) return {};
        const std::size_t after = hit + needle_len;
        std::size_t next_pos = 0;
        const DelimKind kind = classify_after_delim(data, after, next_pos);
        if (kind == DelimKind::part || kind == DelimKind::close || kind == DelimKind::bare_lf) {
            return {kind, hit, next_pos};
        }
        cursor = after;
    }
    return {};
}

bool parse_part_headers(std::string_view hdr_block, MultipartPart& part, std::string& error_out) {
    bool has_disposition = false;
    bool has_content_type = false;
    std::size_t pos = 0;
    while (pos <= hdr_block.size()) {
        const std::size_t crlf = hdr_block.find("\r\n", pos);
        const std::string_view line =
            crlf == std::string_view::npos ? hdr_block.substr(pos) : hdr_block.substr(pos, crlf - pos);
        if (line.empty()) {
            error_out = "empty header line in multipart part";
            return false;
        }
        if (line.front() == ' ' || line.front() == '\t') {
            error_out = "folded header line not allowed in multipart part";
            return false;
        }
        for (unsigned char c : line) {
            if (c == '\r' || c == '\n' || c == '\0') {
                error_out = "bare control character in multipart part header";
                return false;
            }
        }
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            error_out = "malformed multipart part header";
            return false;
        }
        const std::string_view hname = line.substr(0, colon);
        if (!valid_token(hname)) {
            error_out = "invalid multipart part header name";
            return false;
        }
        const std::string_view hval = trim_ows(line.substr(colon + 1));
        if (ascii_ieq(hname, "Content-Disposition")) {
            if (has_disposition) {
                error_out = "duplicate Content-Disposition header";
                return false;
            }
            has_disposition = true;
            const std::size_t semi = hval.find(';');
            const std::string_view disp_type =
                trim_ows(semi == std::string_view::npos ? hval : hval.substr(0, semi));
            if (!ascii_ieq(disp_type, "form-data")) {
                error_out = "Content-Disposition must be form-data";
                return false;
            }
            if (semi == std::string_view::npos) {
                error_out = "Content-Disposition missing name parameter";
                return false;
            }
            std::vector<HeaderParam> params;
            if (!parse_semicolon_params(hval.substr(semi + 1), params, error_out)) {
                return false;
            }
            bool seen_name = false;
            for (const HeaderParam& p : params) {
                if (p.key_lower == "name") {
                    if (seen_name) {
                        error_out = "duplicate Content-Disposition name parameter";
                        return false;
                    }
                    seen_name = true;
                    part.name = p.value;
                } else if (p.key_lower == "filename") {
                    part.has_filename = true;
                    part.filename = sanitize_filename(p.value);
                }
            }
            if (!seen_name || part.name.empty()) {
                error_out = "Content-Disposition missing non-empty name";
                return false;
            }
        } else if (ascii_ieq(hname, "Content-Type")) {
            if (has_content_type) {
                error_out = "duplicate Content-Type header in multipart part";
                return false;
            }
            has_content_type = true;
            part.content_type.assign(hval);
        }

        if (crlf == std::string_view::npos) break;
        pos = crlf + 2;
    }

    if (!has_disposition) {
        error_out = "multipart part missing Content-Disposition";
        return false;
    }
    return true;
}

}  // namespace

bool MultipartPart::is_binary() const noexcept {
    return has_filename || is_binary_upload_content_type(content_type) ||
           looks_like_binary_media(bytes());
}

std::optional<std::string_view> MultipartForm::field_ci(std::string_view name_lower) const noexcept {
    std::optional<std::string_view> found;
    for (const MultipartPart& part : parts_) {
        if (ascii_ieq(part.name, name_lower)) found = part.bytes();
    }
    return found;
}

std::vector<const MultipartPart*> MultipartForm::find_all_ci(std::string_view name_lower) const {
    std::vector<const MultipartPart*> matches;
    for (const MultipartPart& part : parts_) {
        if (ascii_ieq(part.name, name_lower)) matches.push_back(&part);
    }
    return matches;
}

bool is_binary_upload_content_type(std::string_view content_type) noexcept {
    const std::size_t semi = content_type.find(';');
    const std::string_view base =
        trim_ows(semi == std::string_view::npos ? content_type : content_type.substr(0, semi));
    return ascii_istarts_with(base, "image/") || ascii_istarts_with(base, "video/") ||
           ascii_istarts_with(base, "audio/") || ascii_ieq(base, "application/octet-stream") ||
           ascii_ieq(base, "application/x-safetensors") ||
           ascii_ieq(base, "application/vnd.safetensors");
}

bool looks_like_binary_media(std::string_view bytes) noexcept {
    if (bytes.empty() || bytes.starts_with("data:")) return false;
    if (bytes.starts_with("\x89PNG\r\n\x1A\n") || bytes.starts_with("\xFF\xD8\xFF") ||
        bytes.starts_with("\x1A\x45\xDF\xA3") ||
        (bytes.size() >= 12 && bytes.starts_with("RIFF") &&
         (bytes.substr(8, 4) == "WEBP" || bytes.substr(8, 4) == "WAVE" ||
          bytes.substr(8, 4) == "AVI "))) {
        return true;
    }
    const std::size_t probe = std::min<std::size_t>(bytes.size(), 512u);
    for (std::size_t i = 0; i < probe; ++i) {
        const unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (c == 0 || (c < 0x20 && c != '\t' && c != '\n' && c != '\r')) return true;
    }
    return false;
}

std::string sanitize_filename(std::string_view raw) {
    const std::size_t slash = raw.find_last_of("/\\");
    const std::string_view base =
        slash == std::string_view::npos ? raw : raw.substr(slash + 1);
    std::string out;
    out.reserve(std::min(base.size(), k_max_filename_bytes));
    for (unsigned char c : base) {
        if (c < 0x20 || c >= 0x7f) continue;
        if (out.size() >= k_max_filename_bytes) break;
        out.push_back(static_cast<char>(c));
    }
    if (out == "." || out == "..") out.clear();
    return out;
}

bool MultipartForm::parse_boundary(std::string_view content_type, std::string& boundary_out,
                                   std::string& error_out) {
    boundary_out.clear();
    error_out.clear();
    const std::size_t semi = content_type.find(';');
    const std::string_view media_type =
        trim_ows(semi == std::string_view::npos ? content_type : content_type.substr(0, semi));
    if (!ascii_ieq(media_type, "multipart/form-data")) {
        error_out = "Content-Type is not multipart/form-data";
        return false;
    }
    if (semi == std::string_view::npos) {
        error_out = "multipart Content-Type missing boundary parameter";
        return false;
    }
    std::vector<HeaderParam> params;
    if (!parse_semicolon_params(content_type.substr(semi + 1), params, error_out)) {
        return false;
    }
    bool found = false;
    for (const HeaderParam& p : params) {
        if (p.key_lower != "boundary") continue;
        if (found) {
            error_out = "duplicate multipart boundary parameter";
            return false;
        }
        found = true;
        boundary_out = p.value;
    }
    if (!found || boundary_out.empty()) {
        error_out = "empty or missing multipart boundary";
        return false;
    }
    if (!valid_boundary_chars(boundary_out)) {
        error_out = "invalid multipart boundary (length or characters)";
        boundary_out.clear();
        return false;
    }
    return true;
}

MultipartResult MultipartForm::parse(std::string_view content_type, std::string body) {
    return parse(content_type, std::make_shared<const std::string>(std::move(body)));
}

MultipartResult MultipartForm::parse(std::string_view content_type,
                                     std::shared_ptr<const std::string> body) {
    MultipartResult res;
    std::string boundary;
    if (!parse_boundary(content_type, boundary, res.error)) {
        res.status = 400;
        return res;
    }
    if (!body) {
        res.status = 400;
        res.error = "empty multipart body";
        return res;
    }
    const std::string_view data(*body);
    const std::string delim = "--" + boundary;
    const std::string crlf_delim = "\r\n--" + boundary;

    std::size_t part_start = 0;
    bool open_found = false;
    if (data.starts_with(delim)) {
        std::size_t next_pos = 0;
        const DelimKind kind = classify_after_delim(data, delim.size(), next_pos);
        if (kind == DelimKind::bare_lf) {
            res.status = 400;
            res.error = "bare LF after multipart boundary";
            return res;
        }
        if (kind == DelimKind::close) {
            res.ok = true;
            res.status = 200;
            res.form = MultipartForm(std::move(body), {});
            return res;
        }
        if (kind == DelimKind::part) {
            part_start = next_pos;
            open_found = true;
        }
    }
    if (!open_found) {
        const BoundaryHit first = find_next_boundary(data, 0, crlf_delim);
        if (first.kind == DelimKind::bare_lf) {
            res.status = 400;
            res.error = "bare LF after multipart boundary";
            return res;
        }
        if (first.kind == DelimKind::close) {
            res.ok = true;
            res.status = 200;
            res.form = MultipartForm(std::move(body), {});
            return res;
        }
        if (first.kind != DelimKind::part) {
            res.status = 400;
            res.error = "missing opening multipart boundary";
            return res;
        }
        part_start = first.next_start;
    }

    std::vector<MultipartPart> parts;
    for (;;) {
        if (parts.size() >= k_max_parts) {
            res.status = 413;
            res.error = "multipart part count exceeds limit";
            return res;
        }
        if (part_start >= data.size()) {
            res.status = 400;
            res.error = "truncated multipart part";
            return res;
        }

        const std::size_t hdr_window =
            std::min(data.size() - part_start, k_max_part_header_bytes + 4);
        const std::string_view hdr_slice = data.substr(part_start, hdr_window);
        const std::size_t sep = hdr_slice.find("\r\n\r\n");
        if (sep == std::string_view::npos) {
            const std::size_t lf = hdr_slice.find('\n');
            if (lf != std::string_view::npos && (lf == 0 || hdr_slice[lf - 1] != '\r')) {
                res.status = 400;
                res.error = "bare LF in multipart part headers";
                return res;
            }
            if (data.size() - part_start > k_max_part_header_bytes) {
                res.status = 413;
                res.error = "multipart part headers exceed 8 KiB limit";
                return res;
            }
            res.status = 400;
            res.error = "unterminated multipart part headers";
            return res;
        }

        MultipartPart part;
        part.body = body;
        if (!parse_part_headers(hdr_slice.substr(0, sep), part, res.error)) {
            res.status = 400;
            return res;
        }

        const std::size_t payload_start = part_start + sep + 4;
        const BoundaryHit next = find_next_boundary(data, payload_start, crlf_delim);
        if (next.kind == DelimKind::bare_lf) {
            res.status = 400;
            res.error = "bare LF after multipart boundary";
            return res;
        }
        if (next.kind == DelimKind::none) {
            res.status = 400;
            res.error = "missing closing multipart boundary";
            return res;
        }

        part.offset = payload_start;
        part.len = next.delim_start - payload_start;
        parts.push_back(std::move(part));

        if (next.kind == DelimKind::close) {
            res.ok = true;
            res.status = 200;
            res.form = MultipartForm(std::move(body), std::move(parts));
            return res;
        }
        part_start = next.next_start;
    }
}

}  // namespace tela::serve
