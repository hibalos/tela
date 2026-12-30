#include "engine/pipeline_types.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <exception>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <system_error>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

}  // namespace

namespace detail {

std::optional<ProbedModel> probe_all_families(const Safetensors& st, std::exception_ptr* captured_err) noexcept {
  for (const Family& f : families()) {
    if (!f.probe) continue;
    try {
      if (std::optional<ModelSpec> spec = f.probe(st)) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, static_cast<std::uint64_t>(st.total_bytes())};
      }
    } catch (const parse::ValidationError&) {
      if (captured_err && !*captured_err) *captured_err = std::current_exception();
    } catch (...) {}
  }
  return std::nullopt;
}

}  // namespace detail

std::optional<ProbedModel> probe_model(const fs::path& path) {
  if (path.empty()) return std::nullopt;
  try {
    const Safetensors st(path);
    return detail::probe_all_families(st, nullptr);
  } catch (...) {
    return std::nullopt;
  }
}

const Family* probe_family_path(const fs::path& path) {
  const auto probed = probe_model(path);
  return probed ? probed->family : nullptr;
}

fs::path resolve_upscaler_path(const fs::path& spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  if (spec.empty()) throw parse::ValidationError("upscaler: checkpoint is empty", "upscaler");
  if (fetch::is_url(parse::utf8_from_path(spec)))
    return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
  if (!parse::is_bare_filename(spec))
    return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
  std::error_code ec;
  for (const char* folder : {"diffusion_models", "upscale_models"}) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path cand = rt.dir / folder / spec;
      if (fs::exists(cand, ec) && !ec) {
        if (emit_log)
          log("model", "upscaler=" + parse::utf8_from_path(cand) + " [" + (rt.source ? rt.source : "") + "]");
        return cand;
      }
      if (!spec.has_extension()) {
        const fs::path with_ext =
            rt.dir / folder / parse::path_from_utf8(parse::utf8_from_path(spec) + ".safetensors");
        if (fs::exists(with_ext, ec) && !ec) {
          if (emit_log)
            log("model", "upscaler=" + parse::utf8_from_path(with_ext) + " [" + (rt.source ? rt.source : "") + "]");
          return with_ext;
        }
      }
    }
  }
  const std::string alias = parse::utf8_from_path(spec);
  for (const Family& f : families()) {
    if (!f.resolve_alias) continue;
    if (const fs::path hit = f.resolve_alias(alias, roots); !hit.empty()) {
      if (emit_log) log("model", "upscaler=" + parse::utf8_from_path(hit) + " [alias:" + alias + "]");
      return hit;
    }
  }
  return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
}

}  // namespace tela::engine
