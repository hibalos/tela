#include "common/test_support.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "nn/mlp.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using namespace tela;
using check::require;

struct ArchProfile {
  const char* name;
  gpu::Facts facts;
};

constexpr std::array<ArchProfile, 4> k_arches{{
    {"sm_86", {.cc = 86, .sms = 82, .l2 = 6u << 20, .smem_per_sm = 102400, .smem = 101376, .vram = 24ull << 30, .has_fp8 = false, .has_fp4 = false}},
    {"sm_89", {.cc = 89, .sms = 128, .l2 = 72u << 20, .smem_per_sm = 102400, .smem = 101376, .vram = 24ull << 30, .has_fp8 = true, .has_fp4 = false}},
    {"sm_120", {.cc = 120, .sms = 170, .l2 = 96u << 20, .smem_per_sm = 102400, .smem = 101376, .vram = 32ull << 30, .has_fp8 = true, .has_fp4 = true}},
    {"sm_121", {.cc = 121, .sms = 48, .l2 = 24u << 20, .smem_per_sm = 102400, .smem = 101376, .vram = 128ull << 30, .has_fp8 = true, .has_fp4 = true, .is_integrated = true}},
}};

struct FormatEntry {
  const char* name;
  linear::Format format;
  linear::Path path;
};

constexpr std::array<FormatEntry, 6> k_formats{{
    {"BF16", linear::Format::bf16, linear::Path::base},
    {"INT8", linear::Format::int8, linear::Path::base},
    {"W4A4", linear::Format::int4, linear::Path::base},
    {"W4A8", linear::Format::int4, linear::Path::w4a8},
    {"NVFP4", linear::Format::nvfp4, linear::Path::base},
    {"NVFP4A8", linear::Format::nvfp4, linear::Path::w4a8},
}};

constexpr std::array<nn::EpilogueKind, 5> k_epilogues{{
    nn::EpilogueKind::plain,
    nn::EpilogueKind::swiglu,
    nn::EpilogueKind::gelu_tanh,
    nn::EpilogueKind::adaln,
    nn::EpilogueKind::branch_lora,
}};

constexpr std::array<int, 20> k_rows{{
    1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 513, 1024, 4096, 16384, 32768, 65536,
}};

constexpr std::size_t k_path_count = static_cast<std::size_t>(nn::DispatchPath::nvfp4a8_swiglu) + 1;

void test_single_router_matrix() {
  constexpr int k_hidden = 4096;
  constexpr int k_ffn = 12288;

  std::array<std::size_t, k_path_count> path_hits{};
  std::array<std::array<std::size_t, k_epilogues.size()>, k_formats.size()> fmt_epi_hits{};
  std::size_t total_cells = 0;

  for (const ArchProfile& arch : k_arches) {
    const nn::DeviceCaps caps{.cc = arch.facts.cc, .smem_optin_bytes = arch.facts.smem, .has_fp4 = arch.facts.has_fp4};
    for (std::size_t fi = 0; fi < k_formats.size(); ++fi) {
      const FormatEntry& fe = k_formats[fi];
      const bool arch_fmt_ok = gpu::supported(fe.format, fe.path, arch.facts);
      const bool expect_arch_fmt =
          fe.format == linear::Format::nvfp4
              ? arch.facts.has_fp4
              : !(fe.format == linear::Format::int4 && fe.path == linear::Path::base && arch.facts.cc >= 90);
      require(arch_fmt_ok == expect_arch_fmt,
              std::string("gpu::supported mismatch for ") + arch.name + "/" + fe.name);

      for (std::size_t ei = 0; ei < k_epilogues.size(); ++ei) {
        const nn::EpilogueKind epi = k_epilogues[ei];
        bool seen_supported = false;
        nn::DispatchPath first_path = nn::DispatchPath::unsupported;
        std::size_t prev_coded = 0;

        for (const int rows : k_rows) {
          ++total_cells;
          const nn::DispatchPath picked =
              nn::pick_dispatch_path(caps, fe.format, fe.path, epi, rows, k_hidden, k_ffn, 256, 32);
          const bool sup = picked != nn::DispatchPath::unsupported;
          require(sup == arch_fmt_ok, "supported format/epilogue must agree with gpu::supported across all M");

          if (sup) {
            if (!seen_supported) {
              seen_supported = true;
              first_path = picked;
            } else {
              require(picked == first_path, "dispatch path must remain stable across M = 1..65536");
            }
            ++path_hits[static_cast<std::size_t>(picked)];
            ++fmt_epi_hits[fi][ei];
          } else {
            require(!seen_supported, "dispatch support must be monotonic in M (never regress supported -> unsupported)");
          }

          if (epi == nn::EpilogueKind::plain || epi == nn::EpilogueKind::swiglu || epi == nn::EpilogueKind::gelu_tanh) {
            const linear::Input in_kind = epi == nn::EpilogueKind::swiglu     ? linear::Input::swiglu
                                          : epi == nn::EpilogueKind::gelu_tanh ? linear::Input::gelu_tanh
                                                                               : linear::Input::plain;
            const std::size_t cb = linear::coded_bytes(fe.format, in_kind, rows, k_hidden, fe.path);
            const bool expect_zero = (fe.format == linear::Format::bf16 && in_kind == linear::Input::plain);
            require(expect_zero ? (cb == 0) : (cb > 0 && cb >= prev_coded),
                    "coded_bytes must be 0 for bf16/plain and positive monotonic in M otherwise");
            prev_coded = cb;
          }
        }
      }
    }
  }

  for (std::size_t pi = 1; pi < k_path_count; ++pi) {
    require(path_hits[pi] > 0, "unreachable DispatchPath enumerator index=" + std::to_string(pi));
  }
  for (std::size_t fi = 0; fi < k_formats.size(); ++fi) {
    for (std::size_t ei = 0; ei < k_epilogues.size(); ++ei) {
      require(fmt_epi_hits[fi][ei] > 0,
              std::string("unreachable (Format, Epilogue) cell ") + k_formats[fi].name + "/" + std::to_string(ei));
    }
  }

  require(nn::pick_dispatch_path({86, 101376, false}, linear::Format::int4, linear::Path::base,
                                 nn::EpilogueKind::swiglu, 64, k_hidden, k_ffn, 128, 64) ==
              nn::DispatchPath::int4_swiglu_quant,
          "W4A4 g=128 r=64 plain swiglu selects int4_swiglu_quant on sm_86");
  require(nn::pick_dispatch_path({86, 101376, false}, linear::Format::int4, linear::Path::base,
                                 nn::EpilogueKind::branch_lora, 64, k_hidden, k_ffn, 128, 64) ==
              nn::DispatchPath::int4_split,
          "W4A4 g=128 branch_lora falls back to int4_split");
  require(nn::pick_dispatch_path({120, 101376, true}, linear::Format::nvfp4, linear::Path::base,
                                 nn::EpilogueKind::swiglu, 64, k_hidden, 320, 16, 0) ==
              nn::DispatchPath::nvfp4_split,
          "NVFP4 odd ffn_dim % 128 != 0 falls back to nvfp4_split instead of unsupported");
  require(nn::pick_dispatch_path({120, 101376, true}, linear::Format::nvfp4, linear::Path::w4a8,
                                 nn::EpilogueKind::branch_lora, 64, k_hidden, 320, 16, 0) ==
              nn::DispatchPath::nvfp4a8_split,
          "NVFP4A8 odd ffn_dim % 128 != 0 falls back to nvfp4a8_split instead of unsupported");

  require(linear::swiglu_quant_gate_for(linear::Format::int8, linear::Path::base, 0, 75, 65536) ==
              linear::SwiGLUQuantGate::old_arch,
          "INT8 swiglu_quant requires sm_80+");
  require(linear::swiglu_quant_gate_for(linear::Format::int8, linear::Path::base, 0, 86, 65536) ==
              linear::SwiGLUQuantGate::ready,
          "INT8 swiglu_quant ready on sm_86");
  require(linear::swiglu_quant_gate_for(linear::Format::int4, linear::Path::w4a8, 256, 86, 65536) ==
              linear::SwiGLUQuantGate::small_smem,
          "W4A8 swiglu_quant requires >= 100992B opt-in SMEM");
  require(linear::swiglu_quant_gate_for(linear::Format::int4, linear::Path::w4a8, 256, 86, 101376) ==
              linear::SwiGLUQuantGate::ready,
          "W4A8 swiglu_quant ready at 101376B SMEM");
  require(linear::swiglu_quant_gate_for(linear::Format::int4, linear::Path::base, 256, 120, 101376) ==
              linear::SwiGLUQuantGate::unsupported_format,
          "W4A4 s4x4 MMA rejected on sm_120");
  require(nn::pick_dispatch_path({89, 101376, false}, linear::Format::int8, linear::Path::base,
                                 nn::EpilogueKind::plain, 0, k_hidden, k_ffn) == nn::DispatchPath::unsupported,
          "M=0 must map to DispatchPath::unsupported");

  std::printf("dispatch_matrix: PASS (%zu cells, all %zu paths hit > 0)\n", total_cells, k_path_count - 1);
}

}  // namespace

int main() {
  test_single_router_matrix();
  return 0;
}
