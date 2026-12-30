#include "common/test_support.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/capacity_host.h"
#include "core/duty_state.h"
#include "core/json.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/scope_guard.h"
#include "core/spill_file.h"
#include "gpu/memory_plan.h"
#include "gpu/profile_types.h"
#include "kernels/attn/types.h"
#include "kernels/conv/types.h"
#include "kernels/linear/types.h"
#include "kernels/moe/types.h"
#include "lora/types.h"
#include "plan/types.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::error_of;
using check::require;
namespace fs = std::filesystem;

static_assert(tela::linear::k_format_count == 4);
static_assert(tela::linear::k_path_count == 2);
static_assert(tela::linear::k_input_count == 3);
static_assert(tela::linear::k_swiglu_quant_gate_count == 5);
static_assert(tela::linear::k_quant_mode_count == 7);
static_assert(tela::attn::k_path_count == 4);
static_assert(tela::attn::k_keys_count == 3);
static_assert(tela::attn::k_reuse_count == 3);
static_assert(tela::conv::k_path_count == 2);
static_assert(tela::conv::k_format_count == 3);
static_assert(tela::kernels::moe::k_format_count == 2);
static_assert(tela::kernels::moe::k_act_kind_count == 1);
static_assert(tela::plan::k_variant_count == 2);
static_assert(tela::plan::k_step_cache_count == 5);
static_assert(tela::plan::k_cuda_graph_count == 3);
static_assert(tela::plan::k_ref_cache_count == 4);
static_assert(tela::lora::k_apply_count == 2);
static_assert(tela::lora::k_adapter_kind_count == 4);
static_assert(tela::lora::k_branch_kind_count == 2);
static_assert(tela::lora::k_key_role_count == 20);
static_assert(tela::gpu::k_support_count == 3);
static_assert(tela::gpu::k_residency_count == 2);
static_assert(tela::gpu::k_phase_count == 6);
static_assert(tela::gpu::k_fit_status_count == 5);
static_assert(tela::gpu::k_stage_role_count == 6);
static_assert(tela::os::k_host_tier_count == 4);
static_assert(tela::admission::k_resource_kind_count == 7);
static_assert(tela::k_dtype_count == 9);

std::vector<std::byte> read_all_chunks(tela::os::FileReader& reader, std::size_t chunk_bytes) {
  std::vector<std::byte> out;
  std::vector<std::byte> buf(chunk_bytes);
  for (;;) {
    const std::size_t got = reader.read_some(buf);
    if (got == 0) break;
    out.insert(out.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(got));
  }
  return out;
}

void test_file_reader() {
  check::TempDir tmp("tela_file_reader");
  const fs::path payload_path = tmp.child("payload.bin");
  std::vector<std::byte> expected(200 * 1024 + 137);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<std::byte>((i * 131u + (i >> 8) * 17u + 0x5Au) & 0xFFu);
  }
  {
    std::FILE* fp = tela::os::open_file_write(payload_path);
    require(fp != nullptr, "open_file_write failed");
    require(std::fwrite(expected.data(), 1, expected.size(), fp) == expected.size(), "fwrite failed");
    require(std::fclose(fp) == 0, "fclose failed");
  }

  {
    tela::os::FileReader reader(payload_path);
    require(reader.is_open() && static_cast<bool>(reader), "FileReader must be open");
    require(reader.size_bytes() == expected.size(), "FileReader size_bytes mismatch");
    require(reader.read_some({}) == 0, "empty span read_some must return 0");
    const std::vector<std::byte> got = read_all_chunks(reader, 4096);
    require(got == expected, "FileReader 4 KiB chunk read mismatch");
    std::array<std::byte, 16> tail{};
    require(reader.read_some(tail) == 0, "FileReader past EOF must return 0");
    reader.close();
    reader.close();
    require(!reader.is_open() && reader.size_bytes() == 0, "closed FileReader must report closed and size 0");
    require(!error_of([&] { (void)reader.read_some(tail); }).empty(), "read_some on closed FileReader must throw");
  }

  {
    tela::os::FileReader r1(payload_path);
    tela::os::FileReader r2(std::move(r1));
    require(!r1.is_open() && r2.is_open() && r2.size_bytes() == expected.size(), "move ctor transfers FileReader");
    tela::os::FileReader r3;
    r3 = std::move(r2);
    require(!r2.is_open() && r3.is_open(), "move assign transfers FileReader");
    const std::vector<std::byte> got = read_all_chunks(r3, 137);
    require(got == expected, "moved FileReader odd-chunk read mismatch");
  }

  {
    const fs::path empty_path = tmp.child("empty.bin");
    check::write_text(empty_path, "");
    tela::os::FileReader reader(empty_path);
    require(reader.is_open() && reader.size_bytes() == 0, "empty file opens with size 0");
    std::array<std::byte, 8> buf{};
    require(reader.read_some(buf) == 0, "empty file read_some returns 0");
  }

  {
    const fs::path unlink_path = tmp.child("delete_while_open.bin");
    check::write_text(unlink_path, "delete-while-open-payload");
    tela::os::FileReader reader(unlink_path);
    std::error_code ec;
    require(fs::remove(unlink_path, ec) && !ec, "unlinking open FileReader path must succeed");
    const std::vector<std::byte> got = read_all_chunks(reader, 7);
    const std::string text(reinterpret_cast<const char*>(got.data()), got.size());
    require(text == "delete-while-open-payload", "open FileReader must finish reading after unlink");
  }

  require(!error_of([&] { tela::os::FileReader bad(tmp.child("does_not_exist.bin")); }).empty(),
          "missing file must throw");
  require(!error_of([&] { tela::os::FileReader dir(tmp.path()); }).empty(), "directory must throw");
}

void test_sweep_stale_temps() {
  check::TempDir tmp("tela_sweep_temps");
  const std::string live_pid = std::to_string(tela::os::process_id());
  const fs::path dead_a = tmp.child("weights.safetensors.tmp.4194303.1");
  const fs::path dead_b = tmp.child("cache.blob.tmp.4194302.7");
  const fs::path live = tmp.child("active.safetensors.tmp." + live_pid + ".2");
  const fs::path keep = tmp.child("final.safetensors");
  check::write_text(dead_a, "x");
  check::write_text(dead_b, "y");
  check::write_text(live, "z");
  check::write_text(keep, "k");

  const std::size_t swept = tela::os::sweep_stale_temps(tmp.path(), "test_sweep");
  require(swept == 2, "must sweep exactly 2 dead-pid temp files");
  require(!fs::exists(dead_a) && !fs::exists(dead_b), "dead-pid temp files must be removed");
  require(fs::exists(live) && fs::exists(keep), "live-pid temp and final files must remain");
  require(tela::os::sweep_stale_temps(tmp.child("missing"), "test_sweep") == 0, "missing dir returns 0");
}

void test_json_checked() {
  const auto obj = tela::parse::json_checked(R"({"b": 2, "a": [1, "{[[[[[[["]})", 1024, 2);
  require(obj.is_object() && obj["b"] == 2 && obj["a"].size() == 2, "valid json_checked with brackets inside string");

  const auto ordered = tela::parse::ordered_json_checked(R"({"z": 1, "a": 2, "m": 3})", 1024, 2);
  std::vector<std::string> keys;
  for (const auto& [k, _] : ordered.items()) keys.push_back(k);
  require(keys == std::vector<std::string>({"z", "a", "m"}), "ordered_json_checked preserves insertion order");

  const auto escaped = tela::parse::json_checked(R"({"s": "quote\"{{{[[[\\"})", 1024, 1);
  require(escaped["s"] == "quote\"{{{[[[\\", "escaped quotes/backslashes inside strings must not bump depth");

  const auto scalar = tela::parse::json_checked("42", 2, 0);
  require(scalar == 42, "scalar json passes max_depth=0 and exact max_bytes");

  require(!error_of([] { (void)tela::parse::json_checked("123", 2, 4); }).empty(), "max_bytes+1 must throw");
  require(!error_of([] { (void)tela::parse::json_checked("{}", 16, 0); }).empty(), "depth 1 exceeds max_depth=0");
  require(tela::parse::json_checked("[[[1]]]", 64, 3).is_array(), "depth 3 passes max_depth=3");
  require(!error_of([] { (void)tela::parse::json_checked("[[[[1]]]]", 64, 3); }).empty(), "depth 4 exceeds max_depth=3");
  require(!error_of([] { (void)tela::parse::json_checked("{bad", 64, 8); }).empty(), "malformed json must throw");
  require(!error_of([] { (void)tela::parse::json_checked("1", 64, -1); }).empty(), "negative max_depth must throw");

  std::string deep(100000, '[');
  deep.append(100000, ']');
  const std::string deep_err = error_of([&] { (void)tela::parse::json_checked(deep, deep.size(), 64); });
  require(deep_err.find("max_depth") != std::string::npos, "100k deep json rejected without stack overflow");
}

void test_pure_host_seams() {
  int guard_hits = 0;
  {
    const tela::ScopeGuard g([&] { ++guard_hits; });
  }
  {
    tela::ScopeGuard g([&] { ++guard_hits; });
    g.dismiss();
  }
  require(guard_hits == 1, "ScopeGuard executes once when active and skips when dismissed");

  std::atomic<bool> cancel{false};
  tela::throw_if_cancelled(&cancel);
  cancel.store(true, std::memory_order_release);
  require(error_of([&] { tela::throw_if_cancelled(&cancel); }) == "cancelled", "throw_if_cancelled fires");
  TELA_CHECK(guard_hits == 1, "TELA_CHECK ok");
  require(error_of([] { TELA_CHECK(false, "boom"); }) == "boom", "TELA_CHECK throws");

  {
    tela::perf::State st;
    const int prev = tela::gpu::active_pacer_duty_slot();
    const tela::ScopeGuard restore([&] { tela::gpu::active_pacer_duty_slot() = prev; });
    tela::gpu::active_pacer_duty_slot() = 65;
    require(tela::gpu::active_pacer_duty() == 65, "active_pacer_duty reflects slot");
    const std::string line = st.format_summary({});
    require(line.find("gpu_limit=65%") != std::string::npos, "perf summary includes pure-host gpu_limit");
  }

  {
    check::TempDir spill_tmp("tela_pure_host_spill");
    tela::SpillSession session(spill_tmp.path());
    std::vector<std::byte> data(16384);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::byte>((i * 29u) & 0xFFu);
    const tela::SpillRange range = session.write_host(data.data(), data.size());
    const tela::ByteSource src = range.source();
    require(src.bytes == data.size() && src.ptr() != nullptr && std::memcmp(src.ptr(), data.data(), data.size()) == 0,
            "pure-host SpillSession write_host + SpillRange::source round-trip");
  }

  {
    check::TempDir st_tmp("tela_pure_host_st");
    const fs::path st_path = st_tmp.child("lora_pure.safetensors");
    const std::array<float, 8> down_f32 = {1.f, -2.f, 0.5f, 0.25f, -0.5f, 1.5f, 2.f, -1.f};
    std::array<std::uint16_t, 8> up_bf16{};
    for (std::size_t i = 0; i < 8; ++i) up_bf16[i] = tela::bf16::from_f32(0.5f * float(i + 1));
    const std::array<float, 4> diff_b_f32 = {0.25f, -0.5f, 0.75f, 1.0f};
    const float alpha_val = 4.0f;

    const std::array<std::pair<std::string, tela::TensorView>, 4> tensors = {{
        {"blk.0.proj.lora_down.weight",
         {tela::Dtype::f32, {2, 4}, reinterpret_cast<const std::byte*>(down_f32.data()), sizeof(down_f32), 0}},
        {"blk.0.proj.lora_up.weight",
         {tela::Dtype::bf16, {4, 2}, reinterpret_cast<const std::byte*>(up_bf16.data()), sizeof(up_bf16), 0}},
        {"blk.0.proj.diff_b",
         {tela::Dtype::f32, {4}, reinterpret_cast<const std::byte*>(diff_b_f32.data()), sizeof(diff_b_f32), 0}},
        {"blk.0.proj.alpha",
         {tela::Dtype::f32, {}, reinterpret_cast<const std::byte*>(&alpha_val), sizeof(alpha_val), 0}},
    }};
    tela::write_safetensors(st_path, tensors);

    const tela::Safetensors st(st_path);
    std::array<std::uint16_t, 8> down_bf16{};
    tela::read_bf16_bits_into(st, "blk.0.proj.lora_down.weight", down_bf16.data(), down_bf16.size());
    require(std::fabs(tela::bf16::to_f32(down_bf16[1]) - (-2.f)) < 1e-3f, "read_bf16_bits_into converts F32->BF16");
    std::array<std::uint16_t, 8> down_f16{};
    tela::read_f16_bits_into(st, "blk.0.proj.lora_down.weight", down_f16.data(), down_f16.size());
    require(down_f16[0] == 0x3C00u, "read_f16_bits_into encodes 1.0f as 0x3C00");
    require(std::fabs(tela::read_scalar_f64(st, "blk.0.proj.alpha") - 4.0) < 1e-6, "read_scalar_f64 reads scalar");

    const std::array<tela::lora::File, 1> files = {{{st_path, 0.5f, tela::lora::Apply::fold}}};
    const std::array<tela::lora::Linear, 1> linears = {{{"blk.0.proj", 4, 4, 0, tela::lora::BranchKind::kernel, true}}};
    const tela::lora::Stack stack = tela::lora::open(files, linears);
    require(tela::lora::has_entries(stack, tela::lora::Apply::fold, "blk.0.proj"), "pure-host lora::open matched");
    require(tela::lora::has_bias_entries(stack, tela::lora::Apply::fold, "blk.0.proj"), "pure-host bias matched");
    require(tela::lora::factor_bytes(stack, tela::lora::Apply::fold, "blk.0.proj") >= 512, "factor_bytes aligned");
    std::array<float, 4> bias = {1.f, 1.f, 1.f, 1.f};
    tela::lora::fold_bias(stack, tela::lora::Apply::fold, "blk.0.proj", bias);
    require(std::fabs(bias[0] - 1.125f) < 1e-6f && std::fabs(bias[1] - 0.75f) < 1e-6f, "pure-host fold_bias matches");
  }

  {
    tela::gpu::Facts f{};
    f.cc = 89;
    f.sms = 128;
    f.l2 = std::size_t(72) << 20;
    f.vram = std::size_t(24) << 30;
    f.has_fp8 = true;
    f.has_fp4 = false;
    const tela::gpu::Profile prof = tela::gpu::pick(f, {});
    require(prof.support == tela::gpu::Support::tested, "sm_89 profile tested");
    require(tela::gpu::name(prof.precision) == "int8.base.mma_fp8.mma_fp8", "pure-host gpu::name mismatch");
    require(!tela::gpu::supported(tela::linear::Format::nvfp4, f), "sm_89 does not support nvfp4");
    require(tela::gpu::dram_peak_gbps(10501000, 384, false) > 1000.0, "pure-host dram_peak_gbps");
    tela::gpu::require_host_memory(0, "zero");
  }

  {
    require(tela::plan::parse_cuda_graph("cuda-graph", "auto") == tela::plan::CudaGraph::auto_, "parse_cuda_graph auto");
    tela::plan::Settings s{};
    s.ref_cache = tela::plan::RefCache::steps;
    s.ref_cache_mask = (1ULL << 0) | (1ULL << 3);
    require(tela::plan::ref_cache_mode_label(s) == "dna:0,3", "pure-host ref_cache_mode_label");
  }
}

}  // namespace

int main() {
  return check::run("core_file_reader_and_json", [] {
    test_file_reader();
    test_sweep_stale_temps();
    test_json_checked();
    test_pure_host_seams();
  });
}
