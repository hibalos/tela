#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::serve {

inline constexpr std::size_t k_max_parts = 64;
inline constexpr std::size_t k_max_part_header_bytes = 8192;
inline constexpr std::size_t k_max_boundary_bytes = 70;

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    bool has_filename = false;
    std::size_t offset = 0;
    std::size_t len = 0;
    std::shared_ptr<const std::string> body;

    std::string_view bytes() const noexcept {
        if (!body || offset > body->size() || len > body->size() - offset) return {};
        return std::string_view(body->data() + offset, len);
    }

    bool is_binary() const noexcept;
};

struct MultipartResult;

class MultipartForm {
  public:
    MultipartForm() = default;
    MultipartForm(std::shared_ptr<const std::string> body_in,
                  std::vector<MultipartPart> parts_in) noexcept
        : body_(std::move(body_in)), parts_(std::move(parts_in)) {}

    static bool parse_boundary(std::string_view content_type, std::string& boundary_out,
                               std::string& error_out);
    static MultipartResult parse(std::string_view content_type,
                                 std::string body);
    static MultipartResult parse(std::string_view content_type,
                                 std::shared_ptr<const std::string> body);

    const std::vector<MultipartPart>& parts() const noexcept { return parts_; }
    std::size_t size() const noexcept { return parts_.size(); }
    bool empty() const noexcept { return parts_.empty(); }
    std::string_view raw_body() const noexcept {
        return body_ ? std::string_view(*body_) : std::string_view{};
    }

    std::optional<std::string_view> field_ci(std::string_view name_lower) const noexcept;
    std::vector<const MultipartPart*> find_all_ci(std::string_view name_lower) const;

  private:
    std::shared_ptr<const std::string> body_;
    std::vector<MultipartPart> parts_;
};

struct MultipartResult {
    bool ok = false;
    int status = 400;
    std::string error;
    MultipartForm form;
};

bool is_binary_upload_content_type(std::string_view content_type) noexcept;
bool looks_like_binary_media(std::string_view bytes) noexcept;
std::string sanitize_filename(std::string_view raw);

}  // namespace tela::serve
