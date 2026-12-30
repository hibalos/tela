#pragma once

#include "core/check.h"
#include "core/capacity.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/banner.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "tela/engine.h"
#include "tela/version.h"
#include "kernels/common/l2.h"
#include "spec/render_spec.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <map>
#include <span>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {

struct DoctorRootEntry {
  std::filesystem::path path;
  std::string source;
  bool exists = false;
};

struct DoctorFileEntry {
  std::string name, family, tag;
  std::uint64_t bytes = 0;
  std::string source;
  std::vector<std::string> shadows;
  bool supports_video = false;
  bool supports_audio = false;
  bool supports_image = true;
  bool is_upscaler = false;
};

struct DoctorCacheSubdir {
  std::string name;
  std::size_t files = 0;
  std::uint64_t bytes = 0;
};

struct DoctorReport {
  bool cuda_ok = false, kernel_image_ok = false, ffmpeg_ok = false, ffprobe_ok = false, codec_gazer = false,
       l2_hints = false;
  bool unified_memory = false, allow_pin = true;
  int device = 0, cc = 0, driver_version = 0, runtime_version = 0;
  std::string os_name = os::k_is_windows ? "windows" : "linux";
  std::string gpu_name, support_status = "unknown", kernel_image_error, compiled_archs, ffmpeg_version, cuda_toolkit,
      l2_hints_reason;
  std::uint64_t vram_free_bytes = 0, vram_total_bytes = 0, ram_total_bytes = 0, ram_avail_bytes = 0;
  std::uint64_t pin_free_bytes = 0, ram_budget_bytes = 0;
  std::filesystem::path models_dir, write_dir, preset_path, cache_dir, spill_dir;
  std::vector<DoctorRootEntry> roots;
  std::vector<DoctorFileEntry> checkpoints, cache_keys;
  std::vector<DoctorCacheSubdir> cache_subdirs;
  std::vector<std::string> text_encoders, vaes, loras, missing_components, presets;
  std::map<std::string, std::string> env_overrides;
  std::uint64_t models_free_bytes = 0, cache_free_bytes = 0, spill_free_bytes = 0;
  bool cache_writable = false, spill_writable = false;

  bool is_healthy() const {
    return cuda_ok && kernel_image_ok && support_status != "unsupported" && ffmpeg_ok && ffprobe_ok &&
           (!models_dir.empty() || !roots.empty()) && !checkpoints.empty() && cache_writable && spill_writable;
  }
};

inline std::string probe_media_tool_version(std::string_view name) {
  const std::optional<std::string> bin = engine::find_media_tool(name);
  if (!bin) return {};
  try {
    os::Process proc({*bin, "-version"}, false, true, true);
    const std::vector<std::uint8_t> out = proc.read_all(5000);
    if (proc.finish(5000) != 0) return {};
    std::string_view sv(reinterpret_cast<const char*>(out.data()), out.size());
    if (const std::size_t nl = sv.find('\n'); nl != std::string_view::npos) sv = sv.substr(0, nl);
    while (!sv.empty() && sv.back() == '\r') sv.remove_suffix(1);
    return std::string(sv);
  } catch (...) {
    return {};
  }
}

inline bool is_dir_writable(const std::filesystem::path& dir) {
  std::error_code ec;
  const auto probe = dir / (".tela_probe_" + std::to_string(os::process_id()));
  if (std::FILE* out = os::open_file_write(probe)) {
    std::fclose(out);
    std::filesystem::remove(probe, ec);
    return true;
  }
  return false;
}

inline std::filesystem::path existing_ancestor(std::filesystem::path p) {
  std::error_code ec;
  while (!p.empty() && !std::filesystem::exists(p, ec) && p != p.parent_path()) p = p.parent_path();
  return (!p.empty() && std::filesystem::exists(p, ec) && !ec) ? p : std::filesystem::path{};
}

inline std::uint64_t probe_free_bytes(const std::filesystem::path& p) {
  const auto base = existing_ancestor(p);
  if (base.empty()) return 0;
  std::error_code ec;
  const auto sp = std::filesystem::space(base, ec);
  return ec ? 0ull : static_cast<std::uint64_t>(sp.available);
}

inline bool probe_dir_writable(const std::filesystem::path& p) {
  const auto base = existing_ancestor(p);
  return !base.empty() && is_dir_writable(base);
}

inline void scan_models(DoctorReport& r, std::span<const parse::ModelRoot> active_roots) {
  namespace fs = std::filesystem;
  if (active_roots.empty()) return;
  std::map<std::string, std::size_t> ckpt_idx;
  for (const parse::ModelRoot& rt : active_roots) {
    for (const char* folder : {"diffusion_models", "upscale_models"}) {
      std::error_code d_ec;
      const fs::path diff_dir = rt.dir / folder;
      if (!fs::is_directory(diff_dir, d_ec) || d_ec) continue;
      for (const auto& entry : fs::directory_iterator(diff_dir, fs::directory_options::skip_permission_denied, d_ec)) {
        if (!is_probeable_model_entry(entry.path())) continue;
        const auto probed = engine::probe_model(entry.path());
        if (!probed || !probed->family) continue;
        const std::string name = entry.path().filename().string();
        const auto [it, inserted] = ckpt_idx.emplace(name, r.checkpoints.size());
        if (inserted) {
          r.checkpoints.push_back({
              name,
              probed->spec.family ? std::string(probed->spec.family) : std::string(probed->family->name),
              checkpoint_format_label(name),
              probed->total_bytes,
              rt.source ? rt.source : "",
              {},
              probed->spec.supports_video,
              probed->spec.supports_audio,
              probed->spec.supports_image,
              probed->spec.is_upscaler,
          });
        } else {
          r.checkpoints[it->second].shadows.push_back(entry.path().string());
        }
      }
    }
  }
  std::sort(r.checkpoints.begin(), r.checkpoints.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
  auto scan_subdir = [&](const char* sub, std::vector<std::string>& out) {
    std::set<std::string> seen;
    const bool allow_sharded = std::string_view(sub) == "text_encoders";
    const bool allow_depth2 = parse::allows_nested_lookup(sub);
    for (const parse::ModelRoot& rt : active_roots) {
      std::error_code ec;
      const fs::path d = rt.dir / sub;
      if (!fs::is_directory(d, ec) || ec) continue;
      for (const auto& entry : fs::directory_iterator(d, fs::directory_options::skip_permission_denied, ec)) {
        std::error_code f_ec;
        const fs::path p = entry.path();
        const std::string fn = parse::utf8_from_path(p.filename());
        if (fs::is_regular_file(p, f_ec) && !f_ec) {
          if (ascii_lower(p.extension().string()) == ".safetensors" && seen.insert(fn).second) out.push_back(fn);
          continue;
        }
        if (allow_sharded) {
          std::error_code d2_ec;
          if (fs::is_directory(p, d2_ec) && !d2_ec) {
            std::error_code idx_ec;
            if (fs::is_regular_file(p / "model.safetensors.index.json", idx_ec) && !idx_ec && seen.insert(fn).second)
              out.push_back(fn);
          }
        }
      }
      if (allow_depth2) {
        for (const fs::path& p : parse::sorted_subdirs(d)) {
          const std::string fn = parse::utf8_from_path(p.filename());
          std::error_code d2_ec;
          for (const auto& sub_entry : fs::directory_iterator(p, fs::directory_options::skip_permission_denied, d2_ec)) {
            std::error_code sf_ec;
            const fs::path sp = sub_entry.path();
            if (fs::is_regular_file(sp, sf_ec) && !sf_ec && ascii_lower(sp.extension().string()) == ".safetensors") {
              const std::string rel = fn + "/" + parse::utf8_from_path(sp.filename());
              if (seen.insert(rel).second) out.push_back(rel);
            }
          }
        }
      }
    }
    std::sort(out.begin(), out.end());
  };
  scan_subdir("text_encoders", r.text_encoders);
  scan_subdir("vae", r.vaes);
  scan_subdir("loras", r.loras);
  if (r.text_encoders.empty()) r.missing_components.push_back("text_encoders");
  if (r.vaes.empty()) r.missing_components.push_back("vae");
}

inline std::string format_cuda_version(int ver) {
  if (ver <= 0) return {};
  return std::format("{}.{}", ver / 1000, (ver % 1000) / 10);
}

inline std::string l2_hints_off_reason(int cuda_toolkit_ver, const std::string& cuda_toolkit) {
  if (cuda_toolkit_ver >= 13040) return "disabled at build time (TELA_L2_HINTS=0)";
  if (cuda_toolkit.empty()) return "needs CUDA 13.4+ toolkit";
  return std::format("built with CUDA {}, needs 13.4+", cuda_toolkit);
}

inline void probe_gpu_device(DoctorReport& r, int device) {
  if (!os::has_cuda_driver()) {
    r.cuda_ok = false;
    r.kernel_image_ok = false;
    r.kernel_image_error = "cudaErrorInsufficientDriver";
    r.support_status = "cuda_error";
    return;
  }

  auto fail = [&](cudaError_t err) {
    (void)cudaGetLastError();
    const char* name = cudaGetErrorName(err);
    r.cuda_ok = false;
    r.kernel_image_ok = false;
    r.kernel_image_error = name ? name : "cuda_error";
    r.support_status = "cuda_error";
  };

  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err == cudaSuccess && count <= 0) err = cudaErrorNoDevice;
  if (err == cudaSuccess && (device < 0 || device >= count)) err = cudaErrorInvalidDevice;
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    fail(err);
    return;
  }

  int prev_dev = -1;
  const bool have_prev = cudaGetDevice(&prev_dev) == cudaSuccess;
  if (!have_prev) (void)cudaGetLastError();
  const ScopeGuard restore([&] {
    if (have_prev && cudaSetDevice(prev_dev) != cudaSuccess) (void)cudaGetLastError();
  });

  err = cudaSetDevice(device);
  cudaDeviceProp prop{};
  if (err == cudaSuccess) err = cudaGetDeviceProperties(&prop, device);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    fail(err);
    return;
  }

  r.cuda_ok = true;
  r.gpu_name = parse::clean_gpu_name(prop.name);
  r.cc = prop.major * 10 + prop.minor;
  r.unified_memory = (prop.integrated != 0);
  if (const auto info = cuda::try_device_vram_info(device))
    r.vram_free_bytes = info->free_bytes, r.vram_total_bytes = info->total_bytes;
  (void)cudaDriverGetVersion(&r.driver_version);
  (void)cudaRuntimeGetVersion(&r.runtime_version);

  const l2::KernelProbe kp = l2::probe_kernel_image(device);
  r.kernel_image_ok = kp.ok;
  r.kernel_image_error = kp.error_name ? kp.error_name : "";
  if (!kp.ok) {
    r.support_status = kp.missing_image ? "no_kernel_image" : "cuda_error";
    return;
  }
  switch (gpu::pick(gpu::read(device), {}).support) {
    case gpu::Support::tested: r.support_status = "supported"; break;
    case gpu::Support::untested: r.support_status = "untested"; break;
    case gpu::Support::unsupported: r.support_status = "unsupported"; break;
  }
}

inline DoctorReport collect_doctor_report(int device = 0, const std::filesystem::path& models_override = {}) {
  namespace fs = std::filesystem;
  DoctorReport r;
  r.device = device;
  r.codec_gazer = engine::codec_gazer_available();
  const int toolkit_ver = l2::cuda_toolkit_version();
  r.cuda_toolkit = format_cuda_version(toolkit_ver);
  r.compiled_archs = std::string(l2::compiled_cuda_architectures());
  r.l2_hints = l2::hints_enabled();
  if (!r.l2_hints) r.l2_hints_reason = l2_hints_off_reason(toolkit_ver, r.cuda_toolkit);

  probe_gpu_device(r, device);

  r.os_name = os::k_is_windows ? "windows" : "linux";
  const os::HostBudget budget = os::probe_host_budget(!r.unified_memory);
  r.ram_total_bytes = budget.total_bytes, r.ram_avail_bytes = budget.avail_bytes;
  r.pin_free_bytes = budget.pin_free_bytes, r.allow_pin = budget.allow_pin;
  r.ram_budget_bytes = os::host_ram_budget_bytes();
  for (const char* env_name :
       {"TELA_MODELS", "COMFYUI_MODELS", "HF_HUB_CACHE", "HF_HOME", "TELA_CACHE", "TELA_SPILL_DIR", "TELA_VRAM_BUDGET",
        "TELA_RAM_BUDGET", "TELA_GPU_LIMIT", "TELA_PRELOAD_CODECS", "TELA_STRICT_FASTPATH", "TELA_OUTPUT_DIR",
        "TELA_CRF", "TELA_PREVIEW_PROTO", "TELA_FFMPEG", "TELA_FFPROBE"}) {
    if (const std::string val = os::env_var(env_name); !val.empty()) r.env_overrides.emplace(env_name, val);
  }
  r.ffmpeg_version = probe_media_tool_version("ffmpeg");
  r.ffmpeg_ok = !r.ffmpeg_version.empty();
  r.ffprobe_ok = !probe_media_tool_version("ffprobe").empty();
  const fs::path exe_dir = os::executable_dir();
  r.preset_path = engine::find_default_preset(exe_dir);
  r.presets = engine::list_presets(exe_dir);
  const auto active_roots = parse::model_search_roots(models_override);
  r.models_dir = parse::resolve_models_dir(models_override);
  r.write_dir = parse::writable_models_dir(models_override);
  {
    std::error_code rt_ec;
    if (models_override.empty()) {
      if (const fs::path env_tela = parse::expand_env_path(os::env_var("TELA_MODELS"));
          !env_tela.empty() && !fs::is_directory(env_tela, rt_ec)) {
        r.roots.push_back({env_tela, "tela", false});
      }
    }
    for (const parse::ModelRoot& rt : active_roots)
      r.roots.push_back({rt.dir, rt.source ? rt.source : "", fs::is_directory(rt.dir, rt_ec)});
  }

  scan_models(r, active_roots);

  const fs::path cache_root = parse::default_cache_dir();
  r.cache_dir = cache_root / "w4a4";
  r.spill_dir = parse::default_spill_dir();
  r.models_free_bytes = r.models_dir.empty() ? 0ull : probe_free_bytes(r.models_dir);
  r.cache_free_bytes = probe_free_bytes(cache_root);
  r.spill_free_bytes = probe_free_bytes(r.spill_dir);
  r.spill_writable = probe_dir_writable(r.spill_dir);
  std::error_code ec;
  if (fs::is_directory(r.cache_dir, ec)) {
    r.cache_writable = is_dir_writable(r.cache_dir);
    for (const auto& entry : fs::directory_iterator(r.cache_dir, ec)) {
      std::error_code f_ec;
      if (!fs::is_regular_file(entry.path(), f_ec)) continue;
      if (!entry.path().filename().string().ends_with(".safetensors")) continue;
      const std::uint64_t sz = f_ec ? 0ull : std::uint64_t(fs::file_size(entry.path(), f_ec));
      r.cache_keys.push_back({entry.path().stem().string(), "", "W4A4", sz});
    }
    std::sort(r.cache_keys.begin(), r.cache_keys.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
  } else {
    r.cache_writable = probe_dir_writable(r.cache_dir);
  }
  for (const char* sub : {"nvfp4", "text-w4a16", "text-nvfp4-comfy", "prompts", "spill"}) {
    std::error_code d_ec;
    const fs::path d = cache_root / sub;
    if (!fs::is_directory(d, d_ec) || d_ec) continue;
    DoctorCacheSubdir info{.name = sub};
    for (const auto& entry : fs::recursive_directory_iterator(d, fs::directory_options::skip_permission_denied, d_ec)) {
      std::error_code f_ec;
      if (!entry.is_regular_file(f_ec) || f_ec) continue;
      ++info.files;
      const std::uint64_t sz = fs::file_size(entry.path(), f_ec);
      if (!f_ec) info.bytes += sz;
    }
    r.cache_subdirs.push_back(std::move(info));
  }
  return r;
}

namespace doctor {

inline nlohmann::json to_json(const DoctorReport& r) {
  nlohmann::json ckpts = nlohmann::json::array(), keys = nlohmann::json::array(), roots = nlohmann::json::array(),
                 subdirs = nlohmann::json::array(), env_json = nlohmann::json::object();
  for (const auto& rt : r.roots) roots.push_back({{"path", rt.path.string()}, {"source", rt.source}, {"exists", rt.exists}});
  for (const auto& c : r.checkpoints) {
    nlohmann::json item = {
        {"name", c.name},
        {"family", c.family},
        {"format", c.tag},
        {"bytes", c.bytes},
        {"upscaler", c.is_upscaler},
        {"capabilities", {{"image", c.supports_image}, {"video", c.supports_video}, {"audio", c.supports_audio}}},
    };
    if (!c.source.empty()) item["source"] = c.source;
    if (!c.shadows.empty()) item["shadows"] = c.shadows;
    ckpts.push_back(std::move(item));
  }
  for (const auto& k : r.cache_keys) keys.push_back({{"key", k.name}, {"bytes", k.bytes}});
  for (const auto& s : r.cache_subdirs) subdirs.push_back({{"name", s.name}, {"files", s.files}, {"bytes", s.bytes}});
  for (const auto& [k, v] : r.env_overrides) env_json[k] = v;
  nlohmann::json build_json = {
      {"cuda_toolkit", r.cuda_toolkit},
      {"cuda_architectures", r.compiled_archs},
      {"l2_hints", r.l2_hints},
  };
  if (!r.l2_hints && !r.l2_hints_reason.empty()) build_json["l2_hints_reason"] = r.l2_hints_reason;
  return {
      {"ok", r.is_healthy()},
      {"version", TELA_VERSION},
      {"abi_version", tela_abi_version()},
      {"build", std::move(build_json)},
      {"gpu", {{"ok", r.cuda_ok}, {"device", r.device}, {"name", r.gpu_name}, {"cc", r.cc},
               {"support", r.support_status}, {"kernel_image_ok", r.kernel_image_ok},
               {"kernel_image_error", r.kernel_image_error}, {"vram_free_mb", r.vram_free_bytes >> 20},
               {"vram_total_mb", r.vram_total_bytes >> 20}, {"driver_version", r.driver_version},
               {"runtime_version", r.runtime_version}, {"unified", r.unified_memory}}},
      {"host", {{"os", r.os_name}, {"ram_total_mb", r.ram_total_bytes >> 20},
                {"ram_avail_mb", r.ram_avail_bytes >> 20}, {"effective_available_bytes", r.ram_avail_bytes},
                {"pin_free_bytes", r.pin_free_bytes}, {"allow_pin", r.allow_pin},
                {"ram_budget_bytes", r.ram_budget_bytes}, {"unified", r.unified_memory},
                {"env", std::move(env_json)}}},
      {"media", {{"ffmpeg", r.ffmpeg_ok}, {"ffprobe", r.ffprobe_ok}, {"codec_gazer", r.codec_gazer},
                 {"version", r.ffmpeg_version}}},
      {"assets", {{"default_preset", r.preset_path.string()}, {"presets", r.presets}}},
      {"models", {{"dir", r.models_dir.string()}, {"write_dir", r.write_dir.string()},
                  {"roots", roots}, {"checkpoints", ckpts},
                  {"text_encoders", r.text_encoders}, {"vaes", r.vaes}, {"loras", r.loras},
                  {"missing_components", r.missing_components},
                  {"free_bytes", r.models_free_bytes}}},
      {"cache", {{"dir", r.cache_dir.string()}, {"writable", r.cache_writable}, {"keys", keys},
                 {"subdirs", std::move(subdirs)}, {"free_bytes", r.cache_free_bytes}}},
      {"spill", {{"dir", r.spill_dir.string()}, {"writable", r.spill_writable}, {"free_bytes", r.spill_free_bytes}}},
  };
}

}

inline std::string format_doctor_text(const DoctorReport& r, bool is_colour) {
  namespace pal = engine::palette;
  const std::string_view sep = is_colour ? " \xc2\xb7 " : " | ";
  const std::string mark = is_colour ? std::format("  {}  ", pal::sfumato_mark) : std::string("  .:=#  ");
  auto fmt_gib = [](std::uint64_t b) { return std::format("{:.1f} GiB", double(b) / (1024.0 * 1024.0 * 1024.0)); };
  auto row = [&](int idx, std::string_view label, const std::string& value) {
    const std::string_view g = (idx < 4) ? std::string_view(mark) : std::string_view("        ");
    return is_colour ? std::format("{}{}{:<10}{}  {}{}{}\n", g, pal::smoke500, label, pal::reset, pal::bone100, value, pal::reset)
                     : std::format("{}{:<10}  {}\n", g, label, value);
  };

  std::string out = is_colour
                        ? std::format("{}{}sfumato \xc2\xb7 tela doctor{}  {}v{} (abi v{}){}\n",
                                      mark, pal::bone_bold, pal::reset, pal::smoke400, TELA_VERSION, tela_abi_version(), pal::reset)
                        : std::format("{}sfumato - tela doctor  v{} (abi v{})\n", mark, TELA_VERSION, tela_abi_version());
  std::string gpu_str;
  if (r.cuda_ok) {
    gpu_str = std::format("{} (sm_{}){}{} / {} free{}{}", r.gpu_name, r.cc, sep,
                          fmt_gib(r.vram_free_bytes), fmt_gib(r.vram_total_bytes), sep, r.support_status);
    if (r.support_status == "no_kernel_image") {
      const std::string archs = r.compiled_archs.empty() ? std::string("unknown") : r.compiled_archs;
      gpu_str += std::format(" (built for [{}]; rebuild with -DCMAKE_CUDA_ARCHITECTURES={})", archs, r.cc);
    } else if (!r.kernel_image_ok && !r.kernel_image_error.empty()) {
      gpu_str += std::format(" ({})", r.kernel_image_error);
    }
    if (r.driver_version > 0 || r.runtime_version > 0) {
      const std::string drv = r.driver_version > 0 ? format_cuda_version(r.driver_version) : "?";
      const std::string rt = r.runtime_version > 0 ? format_cuda_version(r.runtime_version) : "?";
      gpu_str += std::format("{}driver={}/rt={}", sep, drv, rt);
    }
    if (r.unified_memory) gpu_str += std::format("{}unified", sep);
  } else {
    gpu_str = r.kernel_image_error.empty()
                  ? std::string("not detected (CUDA device unavailable)")
                  : std::format("not detected (CUDA device unavailable: {})", r.kernel_image_error);
  }
  out += row(1, "gpu", gpu_str);
  const std::string cuda_str = r.cuda_toolkit.empty() ? std::string("CUDA unknown") : std::format("CUDA {}", r.cuda_toolkit);
  const std::string l2_str =
      r.l2_hints ? std::string("l2_hints=on")
                 : std::format("l2_hints=off ({})", r.l2_hints_reason.empty() ? "needs CUDA 13.4+ toolkit" : r.l2_hints_reason);
  std::string build_str = std::format("{}{}{}", cuda_str, sep, l2_str);
  if (!r.compiled_archs.empty()) build_str += std::format("{}archs={}", sep, r.compiled_archs);
  out += row(2, "build", build_str);
  std::string host_str =
      r.ram_total_bytes > 0 ? std::format("{} / {} free RAM", fmt_gib(r.ram_avail_bytes), fmt_gib(r.ram_total_bytes)) : "unknown";
  if (!r.os_name.empty()) host_str += std::format("{}os={}", sep, r.os_name);
  if (r.ram_total_bytes > 0 || r.pin_free_bytes > 0 || !r.allow_pin) {
    host_str += r.allow_pin ? std::format("{}pin=on ({} free)", sep, fmt_gib(r.pin_free_bytes))
                            : std::format("{}pin=off", sep);
  }
  if (r.unified_memory) host_str += std::format("{}unified=on", sep);
  if (r.ram_budget_bytes > 0) host_str += std::format("{}TELA_RAM_BUDGET={}", sep, fmt_gib(r.ram_budget_bytes));
  if (!r.env_overrides.empty()) {
    std::string env_s;
    for (const auto& [k, v] : r.env_overrides) {
      if (!env_s.empty()) env_s += ",";
      env_s += k + "=" + v;
    }
    host_str += std::format("{}env={}", sep, env_s);
  }
  out += row(3, "host", host_str);
  std::string roots_str;
  for (std::size_t i = 0; i < r.roots.size(); ++i) {
    if (i) roots_str += ", ";
    roots_str += r.roots[i].path.string() + " [" + r.roots[i].source + "]" + (r.roots[i].exists ? "" : " (missing)");
  }
  const bool any_root_exists =
      !r.roots.empty() ? std::any_of(r.roots.begin(), r.roots.end(), [](const DoctorRootEntry& rt) { return rt.exists; })
                       : !r.models_dir.empty();
  if (roots_str.empty() && !r.models_dir.empty()) roots_str = r.models_dir.string();
  const std::string write_part = r.write_dir.empty() ? std::string{} : (std::string(sep) + "write=" + r.write_dir.string());
  std::string models_str;
  if (!any_root_exists) {
    const std::string hint =
        "not found (create ~/.tela/models/{diffusion_models,text_encoders,vae,loras}, set TELA_MODELS / "
        "COMFYUI_MODELS, or pass --models <dir>)";
    models_str = roots_str.empty() ? hint : (roots_str + std::string(sep) + hint);
  } else {
    models_str = std::format("{}{}{}{} checkpoints{}te={} vae={} lora={}", roots_str, write_part, sep,
                             r.checkpoints.size(), sep, r.text_encoders.size(), r.vaes.size(), r.loras.size());
    if (r.models_free_bytes > 0) models_str += std::format("{}free={}", sep, fmt_gib(r.models_free_bytes));
    if (!r.missing_components.empty()) {
      std::string miss;
      for (std::size_t i = 0; i < r.missing_components.size(); ++i) {
        if (i) miss += ",";
        miss += r.missing_components[i];
      }
      models_str += std::format("{}missing={}", sep, miss);
    }
  }
  out += row(4, "models", models_str);
  if (!r.checkpoints.empty()) {
    std::string list;
    const std::size_t show = std::min<std::size_t>(r.checkpoints.size(), 4);
    for (std::size_t i = 0; i < show; ++i) {
      const auto& c = r.checkpoints[i];
      std::string caps = c.supports_image ? "image" : "";
      if (c.supports_video) caps += (caps.empty() ? "video" : "+video");
      if (c.supports_audio) caps += (caps.empty() ? "audio" : "+audio");
      if (c.is_upscaler) caps += (caps.empty() ? "upscaler" : "+upscaler");
      std::string sh;
      for (std::size_t j = 0; j < c.shadows.size(); ++j) sh += (j ? ", " : " (shadows ") + c.shadows[j];
      if (!sh.empty()) sh += ")";
      list += (i ? std::string(sep) : std::string{}) +
              std::format("{} [{}{}{}{}{}{}{}{}]{}", c.name, c.family.empty() ? "unknown" : c.family,
                          sep, c.tag, sep, fmt_gib(c.bytes), sep, caps,
                          c.source.empty() ? "" : (std::string(sep) + c.source), sh);
    }
    if (r.checkpoints.size() > show) list += std::format(" (+{} more)", r.checkpoints.size() - show);
    out += row(5, "weights", list);
  }
  std::uint64_t cache_bytes = 0;
  for (const auto& k : r.cache_keys) cache_bytes += k.bytes;
  std::string cache_str = std::format("{}{}{}{}{} keys ({})", r.cache_dir.string(), sep,
                                      r.cache_writable ? "writable" : "read-only", sep, r.cache_keys.size(), fmt_gib(cache_bytes));
  if (!r.cache_keys.empty()) {
    cache_str += " [";
    const std::size_t show = std::min<std::size_t>(r.cache_keys.size(), 3);
    for (std::size_t i = 0; i < show; ++i) cache_str += (i ? ", " : "") + r.cache_keys[i].name;
    if (r.cache_keys.size() > show) cache_str += ", ...";
    cache_str += "]";
  }
  for (const auto& sub : r.cache_subdirs) {
    if (sub.files > 0) cache_str += std::format("{}{}={} ({})", sep, sub.name, sub.files, fmt_gib(sub.bytes));
  }
  if (r.cache_free_bytes > 0) cache_str += std::format("{}free={}", sep, fmt_gib(r.cache_free_bytes));
  out += row(6, "cache", cache_str);
  if (!r.spill_dir.empty()) {
    std::string spill_str = std::format("{}{}{}", r.spill_dir.string(), sep, r.spill_writable ? "writable" : "read-only");
    if (r.spill_free_bytes > 0) spill_str += std::format("{}free={}", sep, fmt_gib(r.spill_free_bytes));
    out += row(7, "spill", spill_str);
  }
  std::string assets_str = std::format("preset={}", r.preset_path.empty() ? "none" : r.preset_path.string());
  if (!r.presets.empty()) {
    std::string plist;
    for (std::size_t i = 0; i < r.presets.size(); ++i) {
      if (i) plist += ", ";
      plist += r.presets[i];
    }
    assets_str += std::format("{}presets=[{}]", sep, plist);
  }
  out += row(8, "assets", assets_str);
  const std::string ff_short = r.ffmpeg_ok ? r.ffmpeg_version.substr(0, r.ffmpeg_version.find(" Copyright")) : "missing";
  out += row(9, "media", std::format("ffmpeg={} ({}ffprobe={}){}codec_gazer={}", r.ffmpeg_ok ? "ok" : "missing",
                                     r.ffmpeg_ok ? ff_short + std::string(sep) : std::string{},
                                     r.ffprobe_ok ? "ok" : "missing", sep, r.codec_gazer ? "on" : "off"));
  return out;
}

namespace doctor {

inline int run(const std::vector<std::string>& args) {
  bool as_json = false;
  int device = 0;
  std::filesystem::path models_dir;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const std::size_t eq = arg.find('=');
    const std::string_view flag = (eq == std::string_view::npos) ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size() || args[i + 1].starts_with("--"))
        throw std::runtime_error("doctor: missing value for " + std::string(flag));
      return args[++i];
    };
    if (flag == "--json" && eq == std::string_view::npos) as_json = true;
    else if (flag == "--device") {
      if (!read_integer(need_val(), device) || device < 0) throw std::runtime_error("doctor: --device must be a non-negative integer");
    } else if (flag == "--models") {
      models_dir = need_val();
      if (models_dir.empty()) throw std::runtime_error("doctor: missing value for --models");
    } else {
      throw std::runtime_error("doctor: unknown flag '" + std::string(arg) + "' (supported: --json, --device <n>, --models <dir>)");
    }
  }
  const DoctorReport report = collect_doctor_report(device, models_dir);
  const std::string out = as_json ? (to_json(report).dump(2) + "\n") : format_doctor_text(report, engine::has_colour(1));
  std::fwrite(out.data(), 1, out.size(), stdout);
  return report.is_healthy() ? 0 : 1;
}

}

}
