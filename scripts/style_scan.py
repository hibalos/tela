#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import collections
from dataclasses import dataclass
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

CPP_EXTS = {".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".c"}
TEXT_EXTS = {".md", ".txt", ".py", ".sh", ".cmake", ".yml", ".yaml", ".json"}

INVARIANT_KEYWORDS = re.compile(
    r"\b(ptx|ptxas|spills?|swizzle|mma\.sync|m16n8k\d+|cp\.async|bar\.sync|mbarrier|smem|bank|lane|"
    r"warp|__CUDA_ARCH__|sm_\d+|perf-lint-ok|NOLINT|clang-format|SPDX|Copyright|License|ABI|"
    r"endian|aliasing|alignas|ub|race|fence|barrier|ldmatrix|stmatrix|tma|cvt\.|xor|bits?\b|"
    r"permutation|layout|register|occupancy|cta|ieee|ulp|nan|inf|utf-?8|win32|posix|pdl(?:_\w+)?|"
    r"griddepcontrol|thp|iommu|wddm|sfence|fma|subnormals?|cody-waite|movmatrix|prmt|evict_first|"
    r"acq-rel|acquire|release|(?:ld|st)\.global|ldg|stg)\b",
    re.I,
)
BANNER_RE = re.compile(r"^\s*//\s*[-=*#_~]{4,}")
PRAGMA_RE = re.compile(r"//\s*(perf-lint-ok|NOLINT)")
WIN32_RE = re.compile(r"\b_WIN32\b")
NARROW_IO_RE = re.compile(
    r"\b(?:std::)?fopen\s*\(|\b(?:std::)?ofstream\s*(?:[A-Za-z_]\w*\s*)?(?:\(|\{)|\b(?:std::filesystem|fs)::rename\s*\("
)
NARROW_PATH_CAST_RE = re.compile(
    r"\b(?:std::filesystem|fs)::path\s*\(\s*(?!\)|\"\"|std::u8string|\*)"
)
NARROW_PATH_VAR_RE = re.compile(
    r"(?:^|\s)(?:const\s+)?(?:std::filesystem|fs)::path\s+[A-Za-z_]\w*\s*\(\s*(?!\)|\"\"|std::u8string)[^),;{}\n]+\)\s*;"
)
FS_PATH_DECL_RE = re.compile(
    r"\b(?:std::filesystem|fs)::path\s*(?:const\s*)?[&*]?\s*([A-Za-z_]\w*)\b"
)
PRINTF_CALL_RE = re.compile(r"\b(?:std::)?(?:f?printf|snprintf)\s*\(")
PATH_ACCESSOR_CSTR_RE = re.compile(
    r"\.(?:filename|stem|extension|parent_path|root_path|lexically_normal)\s*\(\s*\)\s*\.c_str\s*\(\s*\)"
)
PATH_STRING_CALL_RE = re.compile(
    r"(?:\.(?:filename|stem|extension|parent_path|root_path|path)\s*\(\s*\)|\b(?:path|file|file_|dir|out_path|tmp_path|src_path|dst_path|sidecar)\b)\.string\s*\(\s*\)"
)
LOADER_PATH_UTF8_FILES: frozenset[str] = frozenset({
    "src/core/safetensors.cpp",
    "src/core/parse.h",
    "src/models/h3/refmod.cpp",
    "src/models/h3/refmod_build.cpp",
    "src/models/h3/codecopsd.cpp",
    "src/models/seedvr2/pipeline.cpp",
    "src/models/relayvsr/pipeline.cpp",
    "src/models/ideogram4/pipeline.cpp",
    "src/engine/engine.cpp",
    "src/engine/media.cpp",
    "src/engine/media/stream.cpp",
    "src/engine/media/png.cpp",
    "src/serve/http.cpp",
    "src/serve/images.cpp",
    "src/serve/jobs.cpp",
    "src/serve/protocol.cpp",
    "src/serve/router.cpp",
    "src/serve/videos.cpp",
    "src/spec/render_spec.cpp",
    "src/spec/shots.cpp",
    "apps/tela/render.cpp",
    "apps/tela/serve.cpp",
    "apps/tela/serve_cuda.cpp",
    "apps/tela/refmod.cpp",
    "apps/tela/output_name.h",
    "apps/tela/pull.cpp",
})
UNCHECKED_CUDA_RE = re.compile(r"^\s*(?:cuda(?:Malloc|Free|Memcpy|MemcpyAsync|Memset|MemsetAsync|StreamSynchronize|DeviceSynchronize|EventSynchronize|HostRegister|HostUnregister))\s*\(")
BARE_CUDA_ARCH_RE = re.compile(r"^\s*#\s*(?:if|elif)\b[^\n]*\b__CUDA_ARCH__\b")
DEFINED_CUDA_ARCH_RE = re.compile(r"\bdefined\s*(?:\(\s*__CUDA_ARCH__\s*\)|__CUDA_ARCH__\b)")
MARKER_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b|#\s*\[Agent\]|//\s*\[Agent\]")
LEGACY_H3_RE = re.compile(
    r"\bnamespace\s+h3\b"
    r"|(?<![A-Za-z0-9_])::h3::"
    r"|(?<![A-Za-z0-9_:])h3::"
    r"|\binclude/h3/"
    r'|["<]h3/(?:engine|w4a4_c)\.h[">]'
    r"|\b(?:H3_CHECK|H3_ABI_VERSION|H3_API|H3_STATIC|H3_BUILDING_SHARED|H3_VERSION"
    r"|H3_STAGE_[A-Z0-9_]+|H3_PREVIEW_[A-Z0-9_]+|H3_ASSETS_DIR|H3_TESTS)\b"
    r"|\b(?:h3_engine|h3_inputs|h3_outputs|h3_picture|h3_video|h3_audio_ref"
    r"|h3_output_spec|h3_progress_event|h3_progress_fn|h3_stage|h3_preview"
    r"|h3_open|h3_open_ex|h3_set|h3_render|h3_close|h3_error|h3_free_vram"
    r"|h3_cancel|h3_abi_version|h3_quantize_checkpoint|h3_get_output_spec"
    r"|h3_get_audio_latent|h3_set_progress|h3_preview_mode)\b"
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
ANGLE_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*<([^>]+)>')
CONSTEXPR_VAR_RE = re.compile(
    r"^\s*(?:(?:inline|static)\s+)*constexpr\s+(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?(?:=|\{)"
)
NAMESPACE_OPEN_RE = re.compile(r"^\s*(?:inline\s+)?namespace(?:\s+[A-Za-z_][\w:]*)?\s*\{")
TYPE_OPEN_RE = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:struct|class|union|enum(?:\s+class)?)\b")
LUT_DECL_RE = re.compile(
    r"(?:static\s+|inline\s+|__device__\s+|__constant__\s+)*(?:constexpr\s+|const\s+)[\w:<>,\s]+?\b([A-Za-z_]\w*)\s*\[[^\]]*\]\s*=\s*\{([^;{}]{40,})\}",
    re.S,
)
FUNC_DEF_RE = re.compile(
    r"^(?:(?:template\s*<[^>]+>\s*)?(?:(?:static|inline|__device__|__host__|__global__|__forceinline__|__noinline__|constexpr|extern)\s+)*)"
    r"(?:[\w:<>&\*\s]+?)\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept(?:\([^)]*\))?\s*)?\{$"
)
SKIP_FUNC_NAMES = {
    "if", "for", "while", "switch", "catch", "else", "namespace", "struct", "class", "enum", "union", "main",
    "__launch_bounds__",
}
PUBLIC_API_VERBS = {
    "attend", "multiply", "quantize", "dequantize", "dequantize_weight", "coded_bytes",
    "weight_bytes", "place_weight", "dense_gemm", "add_inplace", "rms_norm", "layer_norm",
    "multiply_swiglu", "multiply_swiglu_quantize", "scratch_bytes", "state_bytes",
    "workspace_bytes", "measure", "prepare", "release", "reset", "forward", "encode", "decode",
    "prefill", "launch", "validate", "bytes",
}
CPP_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "return",
    "const", "constexpr", "static", "inline", "auto", "void", "bool", "int", "float", "double",
    "char", "short", "long", "unsigned", "signed", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "std", "true", "false", "nullptr",
    "struct", "class", "enum", "template", "typename", "using", "namespace", "throw", "try", "catch",
}


REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL_MODEL_FILENAME_DENYLIST: dict[str, str] = {
    "runtime_internal.h": "internal.h",
    "pipeline_encode.h": "pipeline/encode.h",
    "pipeline_encode.cpp": "pipeline/encode.cpp",
    "pipeline_inpaint.h": "pipeline/inpaint.h",
    "pipeline_inpaint.cpp": "pipeline/inpaint.cpp",
    "pipeline_upscale.h": "pipeline/upscale.h",
    "pipeline_upscale.cpp": "pipeline/upscale.cpp",
}
CANONICAL_SERVE_FILENAME_DENYLIST: dict[str, str] = {
    "async_server.h": "reactor.h",
    "async_server.cpp": "reactor.cpp",
    "stats_history.h": "history.h",
    "stats_history.cpp": "history.cpp",
}
ALLOWED_MODEL_SUBDIRS: frozenset[str] = frozenset({"kernels", "pipeline"})
SLOP_FILENAME_RE = re.compile(r"_(?:helpers?|utils?|misc)\.(?:h|hpp|cuh|cpp|cc|cu|c)$", re.IGNORECASE)
COMMON_STUTTER_RE = re.compile(r"_common\.[^.]+$", re.IGNORECASE)
HOST_SPLIT_FILENAME_RE = re.compile(r"_(?:host|core|cuda)$", re.IGNORECASE)
CUDA_IFDEF_HEADER_RE = re.compile(
    r"^\s*#\s*(?:ifn?def|if|elif)\b[^\n]*\b(?:TELA|SEPPIA)_HAS_CUDA\b"
)
CUDA_IFDEF_BANNED_HEADER_PREFIXES: tuple[str, ...] = (
    "src/spec/",
    "src/models/common/",
    "src/serve/",
    "src/text/",
    "src/plan/",
)
CALLBACK_BAG_TYPE_RE = re.compile(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\b[^{;]*\{")
CALLBACK_BAG_ACCESS_RE = re.compile(r"^(?:\s*(?:public|private|protected)\s*:\s*)+")
CALLBACK_BAG_FIELD_RE = re.compile(r"^\s*(?:mutable\s+)?std::function\s*<")
CALLBACK_BAG_DECL_NAME_RE = re.compile(r"^[A-Za-z_]\w*(?:\s*\[[^\]]*\])?$")
SHARED_FAMILY_STEM_RE = re.compile(
    r"^(?:h3|ideogram4|seedvr2|relayvsr|qwen3vl|wan(?:[^a-z]|$))",
    re.IGNORECASE,
)
SHARED_FAMILY_DIRS: tuple[str, ...] = (
    "src/text/",
    "src/serve/",
    "src/models/common/",
    "src/nn/",
    "src/kernels/",
    "src/lora/",
    "src/plan/",
)
LARGE_FILE_ADVISORY_CPP = 1000
LARGE_FILE_ADVISORY_CUDA = 1500

SLOP_FILENAME_ALLOWLIST: frozenset[str] = frozenset()
SHARED_FAMILY_FILENAME_ALLOWLIST: frozenset[str] = frozenset()
CANONICAL_FILENAME_ALLOWLIST: frozenset[str] = frozenset()
HOST_SPLIT_FILENAME_ALLOWLIST: frozenset[str] = frozenset({
    "src/core/capacity_host.cpp",
    "src/core/capacity_host.h",
    "src/core/safetensors_cuda.cpp",
    "src/core/safetensors_cuda.h",
    "src/core/spill_file_cuda.cpp",
    "src/core/spill_file_cuda.h",
    "src/engine/families_stub_host.cpp",
    "src/engine/probe_host.cpp",
    "src/gpu/profile_host.cpp",
})
CALLBACK_BAG_ALLOWLIST: frozenset[tuple[str, str]] = frozenset({
    ("src/models/h3/cache.h", "Encoders"),
    ("src/serve/protocol.h", "FileReadOps"),
    ("src/serve/router.h", "RenderBackend"),
})

JAVA_SLOP_NAME_RE = re.compile(
    r"(?:Manager|Controller|Coercer|Policy|PolicyConfig|Base|Desc|Machine|"
    r"Factory|Service|Provider|Lease|Registry|Handler|Strategy|Tracker|"
    r"Subscriber|Bank|BankSnapshot|Banks)$|[a-z0-9]Tx$|[A-Za-z0-9]+Engine$"
)
JAVA_SLOP_NAME_PRECHECK_RE = re.compile(
    r"\b\w*(?:Manager|Controller|Coercer|Policy|PolicyConfig|Base|Desc|Machine|"
    r"Factory|Service|Provider|Lease|Registry|Handler|Strategy|Tracker|"
    r"Subscriber|Bank|BankSnapshot|Banks|[a-z0-9]Tx|[A-Za-z0-9]Engine)\b"
)
JAVA_SLOP_NAME_ALLOWLIST: frozenset[str] = frozenset()


def _norm_rel(rel: str, pfx: str = "") -> str:
    norm = rel.replace("\\", "/")
    norm_pfx = pfx.replace("\\", "/")
    return norm[len(norm_pfx) :] if norm_pfx and norm.startswith(norm_pfx) else norm


def check_canonical_filename(rel: str, pfx: str = "") -> dict | None:
    trimmed = _norm_rel(rel, pfx)
    parts = PurePosixPath(trimmed).parts
    if len(parts) == 4 and parts[0:2] == ("src", "models") and parts[2] != "common":
        if trimmed in CANONICAL_FILENAME_ALLOWLIST:
            return None
        replacement = CANONICAL_MODEL_FILENAME_DENYLIST.get(parts[3])
        if replacement:
            return {
                "line": 1,
                "rule": "canonical_filename",
                "detail": f"non-canonical model family filename '{parts[3]}' (use '{replacement}')",
            }
    if len(parts) == 3 and parts[0:2] == ("src", "serve"):
        replacement = CANONICAL_SERVE_FILENAME_DENYLIST.get(parts[2])
        if replacement:
            return {
                "line": 1,
                "rule": "canonical_filename",
                "detail": f"non-canonical serve filename '{parts[2]}' (use '{replacement}')",
            }
    return None


def _is_owned_std_function_field(stmt: str) -> bool:
    s = CALLBACK_BAG_ACCESS_RE.sub("", stmt).strip()
    m = CALLBACK_BAG_FIELD_RE.match(s)
    if not m:
        return False
    lt = m.end() - 1
    close_end = _skip_balanced(s, lt, "<", ">")
    if close_end <= lt or close_end > len(s) or s[close_end - 1] != ">":
        return False
    tail = s[close_end:].strip()
    if not tail or tail[0] in ("&", "*"):
        return False
    decl_head = re.split(r"[={]", tail, maxsplit=1)[0].strip()
    return bool(CALLBACK_BAG_DECL_NAME_RE.match(decl_head))


def _count_owned_std_function_fields(body: str) -> int:
    owned = 0
    buf: list[str] = []
    depth_paren = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "(":
            depth_paren += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            if depth_paren > 0:
                depth_paren -= 1
            buf.append(ch)
            i += 1
        elif ch == "{":
            end_brace = _skip_balanced(body, i, "{", "}")
            if depth_paren == 0:
                prefix = "".join(buf)
                if _is_owned_std_function_field(prefix):
                    buf.append("{}")
                else:
                    buf.clear()
            else:
                buf.append("{}")
            i = end_brace if end_brace > i else i + 1
        elif ch == ";" and depth_paren == 0:
            if _is_owned_std_function_field("".join(buf)):
                owned += 1
            buf.clear()
            i += 1
        else:
            buf.append(ch)
            i += 1
    return owned


def check_wave4b_anti_slop(
    rel: str,
    text: str,
    lines: list[str],
    pfx: str = "",
    seen_callback_bags: set[tuple[str, str]] | None = None,
) -> list[dict]:
    trimmed = _norm_rel(rel, pfx)
    hits: list[dict] = []
    if trimmed.startswith(CUDA_IFDEF_BANNED_HEADER_PREFIXES) and trimmed.endswith((".h", ".hpp")):
        for idx, line in enumerate(lines, 1):
            if CUDA_IFDEF_HEADER_RE.match(line):
                hits.append({
                    "line": idx,
                    "rule": "cuda_ifdef_in_shared_header",
                    "detail": f"#ifdef TELA_HAS_CUDA/SEPPIA_HAS_CUDA banned in shared header '{trimmed}'",
                })
    if trimmed.startswith("src/") and "std::function" in text:
        stripped = _strip_comments_and_strings(text)
        starts = _line_starts(stripped)
        n = len(stripped)
        for m in CALLBACK_BAG_TYPE_RE.finditer(stripped):
            brace = m.end() - 1
            end_brace = _skip_balanced(stripped, brace, "{", "}")
            if end_brace > n or end_brace <= brace or stripped[end_brace - 1] != "}":
                continue
            body = stripped[brace + 1 : end_brace - 1]
            owned_fn_fields = _count_owned_std_function_fields(body)
            if owned_fn_fields >= 3:
                type_name = m.group(1)
                if seen_callback_bags is not None:
                    seen_callback_bags.add((trimmed, type_name))
                if (trimmed, type_name) not in CALLBACK_BAG_ALLOWLIST:
                    hits.append({
                        "line": _offset_to_line(starts, m.start()),
                        "rule": "callback_bag_struct",
                        "detail": (
                            f"type '{type_name}' has {owned_fn_fields} owned std::function fields; "
                            "use a Sans-I/O stepper or small virtual interface instead"
                        ),
                    })
    return hits


def check_src_guardrails(rel: str, pfx: str = "") -> list[dict]:
    trimmed = _norm_rel(rel, pfx)
    hits: list[dict] = []
    fn_hit = check_canonical_filename(trimmed)
    if fn_hit is not None:
        hits.append(fn_hit)

    if trimmed.startswith(("src/", "tests/")):
        p_check = PurePosixPath(trimmed)
        if HOST_SPLIT_FILENAME_RE.search(p_check.stem) and trimmed not in HOST_SPLIT_FILENAME_ALLOWLIST:
            hits.append({
                "line": 1,
                "rule": "host_split_filename",
                "detail": f"banned fake split filename '{p_check.name}' (*_host/*_core/*_cuda prohibited)",
            })

    if not trimmed.startswith("src/"):
        return hits
    path = PurePosixPath(trimmed)
    parts = path.parts
    name = path.name

    if len(parts) >= 5 and parts[0:2] == ("src", "models") and parts[2] != "common":
        subdir = parts[3]
        if subdir not in ALLOWED_MODEL_SUBDIRS:
            hits.append({
                "line": 1,
                "rule": "model_family_allowlist",
                "detail": f"non-canonical model family subdir '{subdir}/' (only kernels/, pipeline/ allowed)",
            })
        elif subdir == "pipeline":
            if len(parts) > 5:
                hits.append({
                    "line": 1,
                    "rule": "model_family_allowlist",
                    "detail": f"nested subdir inside src/models/{parts[2]}/{subdir}/ not allowed",
                })
            elif path.stem.lower().startswith(subdir + "_"):
                hits.append({
                    "line": 1,
                    "rule": "model_family_allowlist",
                    "detail": f"stuttering filename '{name}' inside {subdir}/ (drop '{subdir}_' prefix)",
                })

    is_slop = bool(SLOP_FILENAME_RE.search(name))
    is_common_stutter = len(parts) >= 3 and parts[-2] == "common" and bool(COMMON_STUTTER_RE.search(name))
    if (is_slop or is_common_stutter) and trimmed not in SLOP_FILENAME_ALLOWLIST:
        reason = "redundant '_common' inside common/" if is_common_stutter else "slop suffix (_helper/_util/_misc)"
        hits.append({
            "line": 1,
            "rule": "slop_filename",
            "detail": f"forbidden filename '{name}' ({reason})",
        })

    if trimmed.startswith(SHARED_FAMILY_DIRS):
        if SHARED_FAMILY_STEM_RE.search(path.stem) and trimmed not in SHARED_FAMILY_FILENAME_ALLOWLIST:
            hits.append({
                "line": 1,
                "rule": "shared_family_filename",
                "detail": f"model-family prefix in shared layer filename '{name}'",
            })

    return hits


def build_slices(root: Path) -> list[tuple[str, tuple[str, ...]]]:
    pfx = "native/" if (root / "native" / "src").is_dir() else ""
    return [
        ("1_kernels", (f"{pfx}src/kernels/",)),
        ("2_models_nn", (f"{pfx}src/models/", f"{pfx}src/nn/", f"{pfx}src/plan/", f"{pfx}src/lora/")),
        (
            "3_core_engine_cli",
            (
                f"{pfx}src/core/", f"{pfx}src/text/", f"{pfx}src/gpu/",
                f"{pfx}src/engine/", f"{pfx}src/spec/", f"{pfx}src/serve/",
                f"{pfx}apps/", f"{pfx}include/",
            ),
        ),
        (
            "4_tests_build_docs",
            (
                f"{pfx}tests/", f"{pfx}CMakeLists.txt", "CMakeLists.txt", "scripts/", "benchmark/",
                "tools/", "docs/", "skills/", "README.md", "DESIGN.md", "AGENTS.md",
            ),
        ),
    ]


def classify_slice(rel: str, slices: list[tuple[str, tuple[str, ...]]]) -> str | None:
    if rel.startswith("third_party/") or "/third_party/" in rel:
        return None
    for name, prefixes in slices:
        for p in prefixes:
            if p.endswith("/"):
                if rel.startswith(p):
                    return name
            elif rel == p:
                return name
    return None


def strip_strings(line: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', line)


def is_allowed_math_const(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][A-Z0-9_]{0,5}", name))


def is_allowed_pragma_file(rel: str) -> bool:
    name = Path(rel).name
    return name in ("heap.cpp", "bench.cpp", "bench_suite.cpp") or "/bench/" in rel


def is_public_c_header(rel: str) -> bool:
    norm = f"/{rel}"
    return ("/include/" in norm) and Path(rel).suffix in (".h", ".hpp")


def is_allowed_win32_file(rel: str) -> bool:
    name = Path(rel).name
    norm = f"/{rel}"
    return (
        is_public_c_header(rel)
        or name in ("os.h", "check.cpp")
        or "/core/os/" in norm
        or "/cli/" in norm
        or "/apps/" in norm
    )


def normalize_func_body(body_lines: list[str]) -> str:
    joined = " ".join(re.sub(r"//.*", "", strip_strings(l)).strip() for l in body_lines)
    joined = re.sub(r"\s+", " ", joined).strip()
    ident_map: dict[str, str] = {}

    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in CPP_KEYWORDS:
            return tok
        if tok not in ident_map:
            ident_map[tok] = f"v{len(ident_map)}"
        return ident_map[tok]

    return re.sub(r"\b[A-Za-z_]\w*\b", repl, joined)


def detect_indent_style(lines: list[str]) -> int:
    two = four = 0
    for ln in lines:
        if not ln or ln[0] != " " or ln.lstrip().startswith(("*", "//")):
            continue
        sp = len(ln) - len(ln.lstrip(" "))
        if sp == 2:
            two += 1
        elif sp == 4:
            four += 1
    if two >= 15 and two > four * 2:
        return 2
    if four >= 15 and four > two * 2:
        return 4
    return 0


def scan_cpp_file(
    rel: str,
    text: str,
    lines: list[str],
    slice_name: str,
    helper_defs: dict[str, list[tuple[str, int]]],
    block_hashes: dict[tuple[str, ...], list[tuple[str, int]]],
    lut_hashes: dict[str, list[tuple[str, int, str]]],
    body_hashes: dict[str, list[tuple[str, int, str]]],
) -> list[dict]:
    hits: list[dict] = []
    is_test_or_tool = slice_name == "4_tests_build_docs"
    is_public_hdr = is_public_c_header(rel)
    stem = Path(rel).stem.lower()
    parent = Path(rel).parent.name.lower()
    norm_rel = f"/{rel}"

    if not is_public_hdr and detect_indent_style(lines) == 2:
        hits.append({"line": 1, "rule": "indent_2space", "detail": "2-space indentation"})

    for m in LUT_DECL_RE.finditer(text):
        vals = re.sub(r"//[^\n]*", "", m.group(2))
        tokens = [t.strip() for t in vals.split(",") if t.strip()]
        if len(tokens) >= 8:
            key = ",".join(tokens)
            line_no = text.count("\n", 0, m.start()) + 1
            lut_hashes[key].append((rel, line_no, m.group(1)))

    comment_run: list[int] = []

    def flush_comment_run() -> None:
        nonlocal comment_run
        if not comment_run:
            return
        start = comment_run[0]
        block_text = " ".join(lines[i - 1].strip() for i in comment_run)
        is_banner = any(BANNER_RE.match(lines[i - 1]) for i in comment_run)
        if is_banner:
            hits.append({"line": start, "rule": "comment_banner", "detail": lines[start - 1].strip()[:90]})
        elif not is_public_hdr and len(comment_run) >= 3 and not INVARIANT_KEYWORDS.search(block_text):
            hits.append({"line": start, "rule": "comment_prose_block", "detail": f"{len(comment_run)} lines: {lines[start - 1].strip()[:75]}"})
        elif not is_public_hdr and len(comment_run) in (1, 2) and not is_test_or_tool:
            raw = lines[start - 1].strip()
            if not INVARIANT_KEYWORDS.search(block_text) and len(raw) > 28:
                hits.append({"line": start, "rule": "comment_prose", "detail": raw[:90]})
        comment_run = []

    in_func_name: str | None = None
    in_func_start = 0
    in_func_depth = 0
    in_func_is_global = False
    scope_stack: list[str] = []
    in_block_comment = False
    norm_lines: list[tuple[int, str]] = []
    prev_code = ""
    path_vars = set(FS_PATH_DECL_RE.findall(text))
    trimmed_rel = rel[len("native/"):] if rel.startswith("native/") else rel
    enforce_utf8_path_string = trimmed_rel in LOADER_PATH_UTF8_FILES

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()

        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            flush_comment_run()
            if not is_public_hdr and not INVARIANT_KEYWORDS.search(stripped) and not is_test_or_tool:
                hits.append({"line": idx, "rule": "comment_block", "detail": stripped[:90]})
            if "*/" not in stripped[2:]:
                in_block_comment = True
            continue

        if stripped.startswith("//"):
            comment_run.append(idx)
            if MARKER_RE.search(stripped):
                hits.append({"line": idx, "rule": "marker", "detail": stripped[:90]})
            if PRAGMA_RE.search(stripped) and not is_test_or_tool and not is_allowed_pragma_file(rel):
                hits.append({"line": idx, "rule": "lint_pragma", "detail": stripped[:90]})
            continue
        else:
            flush_comment_run()

        no_str = strip_strings(line)
        code_part, _, inline_cmt = no_str.partition("//")
        if inline_cmt:
            if PRAGMA_RE.search("//" + inline_cmt) and not is_test_or_tool and not is_allowed_pragma_file(rel):
                hits.append({"line": idx, "rule": "lint_pragma", "detail": ("//" + inline_cmt).strip()[:90]})
            if MARKER_RE.search(inline_cmt):
                hits.append({"line": idx, "rule": "marker", "detail": ("//" + inline_cmt).strip()[:90]})

        inc_m = INCLUDE_RE.match(line)
        if inc_m and not is_test_or_tool:
            inc = inc_m.group(1)
            if "/src/core/" in norm_rel and (inc.startswith(("text/", "kernels/", "lora/", "nn/", "models/", "engine/", "serve/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"core includes {inc}"})
            if "/src/text/" in norm_rel and (
                inc.startswith(("gpu/", "kernels/", "lora/", "nn/", "plan/", "models/", "engine/", "serve/", "cuda", "cublas", "curand", "nvtx3"))
            ):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"text includes {inc}"})
            if "/src/kernels/" in norm_rel and (inc.startswith(("lora/", "nn/", "models/", "engine/", "serve/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"kernels includes {inc}"})
            if "/src/lora/" in norm_rel and (inc.startswith(("nn/", "models/", "engine/", "serve/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"lora includes {inc}"})
            if "/src/nn/" in norm_rel and (inc.startswith(("models/", "engine/", "serve/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"nn includes {inc}"})
            if "/src/plan/" in norm_rel and (inc.startswith(("models/", "engine/", "serve/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"plan includes {inc}"})
            if "/src/models/common/" in norm_rel and (
                (inc.startswith("models/") and not inc.startswith("models/common/")) or inc.startswith(("engine/", "serve/"))
            ):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"models/common includes {inc}"})
            if "/src/spec/" in norm_rel and (
                inc.startswith(("kernels/", "nn/", "serve/", "apps/", "cuda", "cublas", "curand", "nvtx3"))
                or inc == "lora/lora.h"
                or (inc.startswith("models/") and not inc.startswith("models/common/"))
            ):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"spec includes {inc}"})
            if "/src/serve/" in norm_rel and (
                inc.startswith(("kernels/", "lora/", "nn/", "apps/", "cuda", "cublas", "curand", "nvtx3"))
                or (inc.startswith("models/") and not inc.startswith("models/common/"))
            ):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"serve includes {inc}"})
        ang_m = ANGLE_INCLUDE_RE.match(line)
        if ang_m and not is_test_or_tool:
            ang = ang_m.group(1)
            if "/src/text/" in norm_rel and ang.startswith(("cuda", "cublas", "curand", "nvtx3")):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"text includes <{ang}>"})
            if "/src/spec/" in norm_rel and ang.startswith(("cuda", "cublas", "curand", "nvtx3")):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"spec includes <{ang}>"})
            if "/src/serve/" in norm_rel and ang.startswith(("cuda", "cublas", "curand", "nvtx3")):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"serve includes <{ang}>"})

        if not is_test_or_tool and WIN32_RE.search(code_part) and not is_allowed_win32_file(rel):
            hits.append({"line": idx, "rule": "win32_leak", "detail": stripped[:90]})

        if not is_test_or_tool and NARROW_IO_RE.search(code_part) and "/core/os/" not in norm_rel:
            hits.append({"line": idx, "rule": "narrow_io", "detail": stripped[:90]})

        if not is_test_or_tool and "/core/os/" not in norm_rel and Path(rel).name != "parse.h":
            if NARROW_PATH_CAST_RE.search(code_part) or (in_func_name is not None and NARROW_PATH_VAR_RE.search(code_part)):
                hits.append({"line": idx, "rule": "narrow_path", "detail": stripped[:90]})

        if not is_test_or_tool and "/core/os/" not in norm_rel and PRINTF_CALL_RE.search(code_part) and ".c_str()" in code_part:
            if PATH_ACCESSOR_CSTR_RE.search(code_part):
                hits.append({"line": idx, "rule": "printf_path_c_str", "detail": stripped[:90]})
            else:
                for cm in re.finditer(r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*\.c_str\s*\(\s*\)", code_part):
                    if cm.group(1) in path_vars:
                        hits.append({"line": idx, "rule": "printf_path_c_str", "detail": stripped[:90]})
                        break

        if not is_test_or_tool and enforce_utf8_path_string and ".string()" in code_part:
            is_path_str = bool(PATH_STRING_CALL_RE.search(code_part))
            if not is_path_str and path_vars:
                for sm in re.finditer(r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*\.string\s*\(\s*\)", code_part):
                    if sm.group(1) in path_vars:
                        is_path_str = True
                        break
            if is_path_str:
                hits.append({"line": idx, "rule": "narrow_path_string", "detail": stripped[:90]})

        if (
            not is_test_or_tool
            and UNCHECKED_CUDA_RE.match(code_part)
            and not prev_code.endswith(("CUDA_CHECK(", "(", "="))
        ):
            hits.append({"line": idx, "rule": "unchecked_cuda", "detail": stripped[:90]})

        if BARE_CUDA_ARCH_RE.match(code_part) and not DEFINED_CUDA_ARCH_RE.search(code_part):
            hits.append({"line": idx, "rule": "bare_cuda_arch", "detail": stripped[:90]})

        if m := LEGACY_H3_RE.search(line.split("//", 1)[0]):
            hits.append({"line": idx, "rule": "legacy_h3_symbol", "detail": f"use tela::/TELA_*/tela_* instead of '{m.group(0)}'"})

        in_ns_scope = all(s == "ns" for s in scope_stack)
        if not is_test_or_tool:
            cm = CONSTEXPR_VAR_RE.match(code_part)
            if cm:
                cname = cm.group(1)
                if cname.startswith("k") and len(cname) > 1 and cname[1].isupper():
                    hits.append({"line": idx, "rule": "constexpr_camel", "detail": f"{cname} -> k_snake_case"})
                elif in_ns_scope and not cname.startswith("k_") and not is_allowed_math_const(cname):
                    hits.append({"line": idx, "rule": "constexpr_naming", "detail": f"{cname} -> k_{cname.lower()}"})

        started_func = False
        if in_func_name is None and in_ns_scope:
            fm = FUNC_DEF_RE.match(code_part.strip())
            if fm:
                fname = fm.group(1)
                if fname not in SKIP_FUNC_NAMES and not fname.startswith("operator"):
                    in_func_name = fname
                    in_func_start = idx
                    in_func_depth = len(scope_stack)
                    in_func_is_global = "__global__" in code_part
                    started_func = True
                    if not is_test_or_tool and len(fname) >= 6:
                        if fname not in PUBLIC_API_VERBS:
                            helper_defs[fname].append((rel, idx))
                        low = fname.lower()
                        for tok in {stem, parent}:
                            if len(tok) >= 4 and tok not in ("main", "core", "common", "base", "make", "test", "src", "apps", "host", "cuda"):
                                if tok == stem and parent == "common" and f"::{stem}" not in text:
                                    continue
                                if low.startswith(tok + "_") or low.endswith("_" + tok):
                                    hits.append({"line": idx, "rule": "stutter_name", "detail": f"{fname}() repeats '{tok}'"})
                                    break

        first_open_kind = (
            "ns"
            if NAMESPACE_OPEN_RE.match(code_part)
            else ("func" if started_func else ("type" if TYPE_OPEN_RE.match(code_part) else "block"))
        )
        used_first_open = False
        closes = 0
        for ch in code_part:
            if ch == "{":
                scope_stack.append(first_open_kind if not used_first_open else "block")
                used_first_open = True
            elif ch == "}":
                closes += 1
                if scope_stack:
                    scope_stack.pop()
        if in_func_name is not None and len(scope_stack) <= in_func_depth and closes > 0:
            span = idx - in_func_start + 1
            limit = 220 if in_func_is_global else 90
            if not is_test_or_tool and span > limit:
                hits.append({"line": in_func_start, "rule": "long_func", "detail": f"{in_func_name}() is {span} LOC (limit {limit})"})
            if not is_test_or_tool and 5 <= span <= 45 and in_func_name not in PUBLIC_API_VERBS:
                sig = normalize_func_body(lines[in_func_start : idx - 1])
                if len(sig) >= 80:
                    body_hashes[sig].append((rel, in_func_start, in_func_name))
            in_func_name = None

        stripped_code = code_part.strip()
        if stripped_code:
            prev_code = stripped_code
        if not is_test_or_tool:
            norm = re.sub(r"\s+", " ", code_part).strip()
            if len(norm) >= 24 and not norm.startswith("#") and norm not in ("{", "}", "};"):
                norm_lines.append((idx, norm))

    flush_comment_run()

    win = 7
    seen_local: set[tuple[str, ...]] = set()
    for i in range(len(norm_lines) - win + 1):
        chunk = tuple(n for _, n in norm_lines[i : i + win])
        if chunk not in seen_local:
            seen_local.add(chunk)
            block_hashes[chunk].append((rel, norm_lines[i][0]))

    return hits


def git_changed_files(root: Path, base: str) -> set[str]:
    out = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--name-only", f"{base}...HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "-uall"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    files = {ln.strip() for ln in out.splitlines() if ln.strip()}
    for ln in dirty.splitlines():
        if len(ln) > 3:
            files.add(ln[3:].strip().split(" -> ")[-1])
    return files


def find_dead_headers(root: Path, pfx: str, changed: set[str] | None) -> list[str]:
    base_dir = root / pfx if pfx else root
    cand_dirs = [base_dir / "src", base_dir / "apps"]
    candidates: list[str] = []
    for d in cand_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in {".h", ".cuh"}:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            candidates.append(rel)
    if not candidates:
        return []

    search_roots = [
        base_dir / "src",
        base_dir / "include",
        base_dir / "apps" / "tela",
        base_dir / "apps" / "bench",
        base_dir / "apps",
        base_dir / "tests",
    ]
    inc_re = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.M)
    included: set[str] = set()
    scan_dirs = [base_dir / "src", base_dir / "apps", base_dir / "include", base_dir / "tests"]
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix not in CPP_EXTS:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            file_roots = (
                (p.parent, base_dir / "apps" / "tela", *search_roots)
                if "/apps/" in f"/{rel}"
                else (p.parent, *search_roots)
            )
            for m in inc_re.finditer(txt):
                inc = m.group(1)
                for origin in file_roots:
                    cand = origin / inc
                    if cand.is_file():
                        try:
                            included.add(cand.resolve().relative_to(root).as_posix())
                        except ValueError:
                            pass
                        break
    return [rel for rel in candidates if rel not in included and (changed is None or rel in changed)]


def find_dead_sources(root: Path, pfx: str, include_tests: bool, changed: set[str] | None) -> list[str]:
    base_dir = root / pfx if pfx else root
    cmake_path = base_dir / "CMakeLists.txt"
    if not cmake_path.is_file():
        return []
    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    cmake_text = re.sub(r"#[^\n]*", "", cmake_raw)
    cmake_norm = re.sub(r"\$\{(?:PROJECT|CMAKE)_SOURCE_DIR\}/", "", cmake_text)

    compiled: set[str] = set()

    def mark(p: Path) -> None:
        if p.is_file():
            try:
                compiled.add(p.resolve().relative_to(root).as_posix())
            except ValueError:
                pass

    for m in re.finditer(r'([A-Za-z0-9_./-]+\.(?:cpp|cc|cu|c))\b', cmake_norm):
        mark(base_dir / m.group(1))

    def add_glob(pattern: str, recursive: bool) -> None:
        pat = pattern.strip().strip('"')
        if not any(pat.endswith(ext) for ext in (".cpp", ".cc", ".cu", ".c")):
            return
        if recursive:
            parent_str, _, leaf = pat.rpartition("/")
            start = (base_dir / parent_str) if parent_str else base_dir
            if start.is_dir():
                for p in start.rglob(leaf):
                    mark(p)
        else:
            for p in base_dir.glob(pat):
                mark(p)

    def add_dir_sources(rel_dir: str) -> None:
        d = base_dir / rel_dir.strip().strip('"')
        if d.is_dir():
            for ext in ("*.cpp", "*.cc", "*.cu", "*.c"):
                for p in d.glob(ext):
                    mark(p)

    for m in re.finditer(r"\bfile\s*\(\s*(GLOB_RECURSE|GLOB)\b([^)]*)\)", cmake_norm, re.S):
        recursive = m.group(1) == "GLOB_RECURSE"
        for tok in m.group(2).split():
            add_glob(tok, recursive)

    for fm in re.finditer(r"\bforeach\s*\(\s*(\w+)\s+([^)]+)\)(.*?)\bendforeach\s*\(", cmake_norm, re.S):
        var_name = fm.group(1)
        items = [t for t in fm.group(2).split() if t not in ("IN", "LISTS", "ITEMS")]
        body = fm.group(3)
        for lm in re.finditer(r"\btela_library\s*\(([^)]*)\)", body, re.S):
            toks = lm.group(1).split()
            for tok in toks[1:]:
                if f"${{{var_name}}}" in tok:
                    for item in items:
                        expanded = tok.replace(f"${{{var_name}}}", item)
                        if any(expanded.endswith(ext) for ext in (".cpp", ".cc", ".cu", ".c")):
                            add_glob(expanded, recursive=True)
                        else:
                            add_dir_sources(expanded)
        for sm in re.finditer(r'([A-Za-z0-9_./${}-]+\.(?:cpp|cc|cu|c))\b', body):
            tok = sm.group(1)
            if f"${{{var_name}}}" in tok:
                for item in items:
                    mark(base_dir / tok.replace(f"${{{var_name}}}", item))

    for m in re.finditer(r"\btela_library\s*\(([^)]*)\)", cmake_norm, re.S):
        toks = m.group(1).split()
        for tok in toks[1:]:
            if "${" not in tok:
                add_glob(tok, recursive=True)

    cand_dirs = [base_dir / "src", base_dir / "apps"]
    if include_tests:
        cand_dirs.append(base_dir / "tests")
    dead: list[str] = []
    for d in cand_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in {".cpp", ".cc", ".cu", ".c"}:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            if rel not in compiled and (changed is None or rel in changed):
                dead.append(rel)
    return dead


MT_TEST_RE = re.compile(r"\b(std::thread|pthread_create|serve::Server)\b")


def check_ctest_labels(root: Path, pfx: str, changed: set[str] | None) -> list[tuple[str, dict]]:
    base_dir = root / pfx if pfx else root
    cmake_path = base_dir / "CMakeLists.txt"
    if not cmake_path.is_file():
        return []
    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    cmake_text = re.sub(r"#[^\n]*", "", cmake_raw)
    cmake_rel = cmake_path.relative_to(root).as_posix()

    labels_by_test: dict[str, set[str]] = collections.defaultdict(set)
    for m in re.finditer(r"\bset_tests_properties\s*\((.*?)\bPROPERTIES\b(.*?)\)", cmake_text, re.S):
        names = m.group(1).split()
        lm = re.search(r'\bLABELS\s+"([^"]+)"', m.group(2))
        if lm:
            labs = {t.strip() for t in lm.group(1).split(";") if t.strip()}
            for nm in names:
                labels_by_test[nm].update(labs)

    out: list[tuple[str, dict]] = []
    for m in re.finditer(r"\btela_add_test\s*\(\s*(\w+)\s+(\w+)\s+([^\s)]+)", cmake_text):
        label, name, rel_src = m.group(1), m.group(2), m.group(3).strip('"')
        src_path = base_dir / rel_src
        if not src_path.is_file():
            continue
        full_rel = src_path.relative_to(root).as_posix()
        if changed is not None and full_rel not in changed and cmake_rel not in changed:
            continue
        try:
            src_text = src_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        line_no = cmake_text.count("\n", 0, m.start()) + 1
        labs = labels_by_test.get(name, {label})
        code_only = "\n".join(re.sub(r"//.*", "", ln) for ln in src_text.splitlines())
        if label == "cpu":
            mt_m = MT_TEST_RE.search(code_only)
            if mt_m and "mt" not in labs:
                out.append((
                    cmake_rel,
                    {
                        "line": line_no,
                        "rule": "ctest_missing_mt",
                        "detail": f"CPU test '{name}' ({rel_src}) references '{mt_m.group(1)}' without 'mt' CTest label",
                    },
                ))
        elif label == "l0":
            if '"--fast"' in code_only and "sanitizer_fast" not in labs:
                out.append((
                    cmake_rel,
                    {
                        "line": line_no,
                        "rule": "ctest_missing_sanitizer_fast",
                        "detail": f"L0 test '{name}' ({rel_src}) accepts '--fast' without 'sanitizer_fast' CTest label",
                    },
                ))
    return out


_STRIP_COMMENTS_STRINGS_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r'|R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'
    r"|(?:\b0[xXbB][0-9A-Fa-f']+\b|\b\d[\d']*(?:\.[\d']*)?(?:[eEpP][+-]?\d[\d']*)?)"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
)
_TOK_RE = re.compile(
    r'"[^"]*"'
    r"|'[^']*'"
    r"|::|->|\.\.\.|<=|>=|==|!=|&&|\|\|"
    r"|[A-Za-z_]\w*"
    r"|\d[\d'\.A-Za-z]*"
    r"|[{}()\[\]<>;:,.=~&*+\-/%^!?|]"
)
_DEAD_WIRING_OK_RE = re.compile(r"//\s*dead-wiring-ok:\s*\S+")
_PADDING_FIELD_RE = re.compile(r"^_*(?:pad|padding|reserved|unused)\d*_?$", re.I)
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_NON_FUNC_PAREN_KW = frozenset({
    "decltype", "sizeof", "alignof", "alignas", "noexcept", "explicit", "requires",
    "__launch_bounds__", "__attribute__", "__declspec", "static_assert",
    "if", "for", "while", "switch", "catch", "return", "co_return", "co_yield",
})
_PROTOCOL_FUNC_NAMES = frozenset({
    "begin", "end", "cbegin", "cend", "rbegin", "rend",
    "to_json", "from_json", "swap",
})
_BUILTIN_TYPE_KW = frozenset({
    "void", "bool", "char", "wchar_t", "char8_t", "char16_t", "char32_t",
    "short", "int", "long", "signed", "unsigned", "float", "double", "auto",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
})
_DECL_SKIP_KW = frozenset({
    "using", "typedef", "friend", "static_assert", "concept", "return", "delete", "default",
})
_STORAGE_QUAL_KW = frozenset({
    "static", "inline", "constexpr", "consteval", "constinit", "extern", "mutable",
    "thread_local", "virtual", "explicit", "const", "volatile", "typename", "struct",
    "class", "union", "enum", "__device__", "__host__", "__global__", "__forceinline__",
    "__noinline__", "__managed__", "__constant__", "__shared__", "__restrict__", "__restrict",
})
_NON_TYPE_VAR_ARG_TOKENS = frozenset({"true", "false", "nullptr", "NULL"})
_SRC_IMPL_EXTS = frozenset({".cpp", ".cc", ".cu", ".c"})


@dataclass
class _SymbolDecl:
    kind: str
    name: str
    qualified_name: str
    file: str
    line: int
    name_offset: int
    owner_type: str | None
    is_definition: bool
    is_internal: bool
    exempt_reason: str | None
    body_span: tuple[int, int] | None = None


@dataclass
class _Scope:
    kind: str
    name: str = ""
    is_anon_ns: bool = False
    is_extern_c: bool = False
    is_std_ns: bool = False
    decl_idx: int | None = None
    body_start: int = 0


def _strip_comments_and_strings(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s[0].isdigit():
            return s
        if s.startswith("//"):
            return " " * len(s)
        if s.startswith("/*"):
            return "".join("\n" if ch == "\n" else " " for ch in s)
        if s.startswith('R"') or s.startswith('"'):
            inner = "".join("\n" if ch == "\n" else " " for ch in s[1:-1])
            return '"' + inner + '"'
        if s.startswith("'"):
            inner = "".join("\n" if ch == "\n" else " " for ch in s[1:-1])
            return "'" + inner + "'"
        return s

    return _STRIP_COMMENTS_STRINGS_RE.sub(repl, text)


def _mask_preprocessor_directives(stripped: str) -> str:
    out: list[str] = []
    in_pp = False
    for line in stripped.splitlines(keepends=True):
        eol = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
        body = line[:-len(eol)] if eol else line
        if in_pp or body.lstrip(" \t").startswith("#"):
            out.append(" " * len(body) + eol)
            in_pp = body.rstrip(" \t").endswith("\\")
        else:
            out.append(line)
    return "".join(out)


def _line_starts(text: str) -> list[int]:
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def _offset_to_line(starts: list[int], offset: int) -> int:
    return bisect.bisect_right(starts, offset)


def _skip_balanced(tokens: list[tuple[str, int, int]], idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(tokens)
    while idx < n:
        t = tokens[idx][0]
        if t == open_ch:
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth <= 0:
                return idx + 1
        idx += 1
    return n


def _strip_stmt_attributes(stmt: list[tuple[str, int, int]]) -> tuple[list[tuple[str, int, int]], set[str]]:
    out: list[tuple[str, int, int]] = []
    flags: set[str] = set()
    i = 0
    n = len(stmt)
    while i < n:
        t = stmt[i][0]
        if t == "[" and i + 1 < n and stmt[i + 1][0] == "[":
            end = _skip_balanced(stmt, i, "[", "]")
            attr_toks = [x[0] for x in stmt[i:end]]
            if "maybe_unused" in attr_toks or "unused" in attr_toks:
                flags.add("maybe_unused")
            if "constructor" in attr_toks or "destructor" in attr_toks:
                flags.add("constructor_attr")
            i = end
            continue
        if t in ("__launch_bounds__", "__attribute__", "__declspec", "alignas"):
            if i + 1 < n and stmt[i + 1][0] == "(":
                end = _skip_balanced(stmt, i + 1, "(", ")")
                attr_toks = [x[0] for x in stmt[i:end]]
                if t == "__attribute__" and ("constructor" in attr_toks or "destructor" in attr_toks):
                    flags.add("constructor_attr")
                if t == "__attribute__" and "unused" in attr_toks:
                    flags.add("maybe_unused")
                if t == "__attribute__" and "visibility" in attr_toks:
                    flags.add("exported")
                if t == "__declspec" and "dllexport" in attr_toks:
                    flags.add("exported")
                i = end
                continue
        if t in ("TELA_API", "TELA_W4A4_API"):
            flags.add("exported")
            i += 1
            continue
        out.append(stmt[i])
        i += 1
    return out, flags


def _strip_leading_templates(toks: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    i = 0
    n = len(toks)
    while i < n:
        if toks[i][0] == "template" and i + 1 < n and toks[i + 1][0] == "<":
            i = _skip_balanced(toks, i + 1, "<", ">")
            if i < n and toks[i][0] == "requires":
                i += 1
                pdepth = 0
                adepth = 0
                while i < n:
                    tk = toks[i][0]
                    if tk == "(":
                        pdepth += 1
                    elif tk == ")":
                        pdepth = max(0, pdepth - 1)
                    elif tk == "<" and pdepth == 0:
                        adepth += 1
                    elif tk == ">" and pdepth == 0:
                        adepth = max(0, adepth - 1)
                    elif pdepth == 0 and adepth == 0 and tk in (
                        "void", "bool", "int", "float", "double", "auto", "static", "inline",
                        "constexpr", "const", "struct", "class", "union", "virtual", "explicit",
                        "__device__", "__host__", "__global__", "__forceinline__",
                    ):
                        break
                    i += 1
            continue
        break
    return toks[i:]


def _skip_angles_rev(toks: list[tuple[str, int, int]], idx: int) -> int:
    if idx < 0 or toks[idx][0] != ">":
        return idx
    depth = 0
    while idx >= 0:
        if toks[idx][0] == ">":
            depth += 1
        elif toks[idx][0] == "<":
            depth -= 1
            if depth == 0:
                return idx - 1
        idx -= 1
    return idx


def _iter_top_level(toks: list[tuple[str, int, int]]):
    pdepth = bdepth = adepth = 0
    n = len(toks)
    for i, tok in enumerate(toks):
        tk = tok[0]
        was_top = pdepth == 0 and bdepth == 0 and adepth == 0
        if tk == "(":
            pdepth += 1
        elif tk == ")":
            pdepth = max(0, pdepth - 1)
        elif tk == "[":
            bdepth += 1
        elif tk == "]":
            bdepth = max(0, bdepth - 1)
        elif tk == "<" and pdepth == 0 and bdepth == 0:
            if not (i > 0 and toks[i - 1][0] == "operator"):
                if not (i + 1 < n and toks[i + 1][0] == "<" and tok[2] == toks[i + 1][1]):
                    adepth += 1
        elif tk == ">" and pdepth == 0 and bdepth == 0:
            if adepth > 0:
                adepth -= 1
        yield i, tok, was_top and pdepth == 0 and bdepth == 0 and adepth == 0, was_top


def _split_top_level_commas(toks: list[tuple[str, int, int]]) -> list[list[tuple[str, int, int]]]:
    chunks: list[list[tuple[str, int, int]]] = []
    cur: list[tuple[str, int, int]] = []
    for _, tok, at_top, _ in _iter_top_level(toks):
        if at_top and tok[0] == ",":
            chunks.append(cur)
            cur = []
            continue
        cur.append(tok)
    if cur:
        chunks.append(cur)
    return chunks


def _has_top_level_eq(toks: list[tuple[str, int, int]]) -> bool:
    return any(at_top and tok[0] == "=" for _, tok, at_top, _ in _iter_top_level(toks))


def _is_ident(tok: str) -> bool:
    return bool(tok) and (tok[0].isalpha() or tok[0] == "_")


def _classify_open_brace(stmt: list[tuple[str, int, int]]) -> tuple[str, str]:
    clean, _ = _strip_stmt_attributes(stmt)
    if not clean:
        return ("block", "")
    if clean[0][0] == "extern" and len(clean) == 2 and clean[1][0].startswith('"'):
        return ("extern_c", "")
    if clean[0][0] == "namespace" or (len(clean) >= 2 and clean[0][0] == "inline" and clean[1][0] == "namespace"):
        if not _has_top_level_eq(clean):
            idx = 2 if clean[0][0] == "inline" else 1
            ns_parts = [t[0] for t in clean[idx:] if t[0] != "::"]
            return ("namespace", "::".join(ns_parts))
    no_tpl = _strip_leading_templates(clean)
    if not no_tpl:
        return ("block", "")
    if no_tpl[0][0] == "enum" and not _has_top_level_eq(no_tpl):
        i = 1
        if i < len(no_tpl) and no_tpl[i][0] in ("class", "struct"):
            i += 1
        ename = no_tpl[i][0] if i < len(no_tpl) and _is_ident(no_tpl[i][0]) else ""
        if i + 1 < len(no_tpl) and no_tpl[i + 1][0] not in (":",):
            return ("init", "")
        return ("enum", ename)
    if no_tpl[0][0] in ("struct", "class", "union") and not _has_top_level_eq(no_tpl):
        has_paren = any(tk == "(" for tk, _, _ in no_tpl)
        if not has_paren:
            rest = no_tpl[1:]
            if not rest:
                return ("type", "")
            colon_idx = next((i for i, (tk, _, _) in enumerate(rest) if tk == ":"), len(rest))
            head = rest[:colon_idx]
            if head and head[-1][0] == "final":
                head = head[:-1]
            compact: list[str] = []
            j = 0
            while j < len(head):
                if head[j][0] == "<":
                    j = _skip_balanced(head, j, "<", ">")
                else:
                    compact.append(head[j][0])
                    j += 1
            if compact and all(_is_ident(c) or c == "::" for c in compact):
                non_sep = [c for c in compact if c != "::"]
                sep_count = compact.count("::")
                if len(non_sep) == sep_count + 1:
                    return ("type", non_sep[-1])
    return ("other", "")


def _find_func_paren(toks: list[tuple[str, int, int]]) -> int | None:
    adepth = 0
    bdepth = 0
    n = len(toks)
    i = 0
    while i < n:
        tk = toks[i][0]
        if tk == "operator":
            i += 1
            while i < n and toks[i][0] != "(":
                if toks[i][0] == "(" and i + 1 < n and toks[i + 1][0] == ")":
                    i += 2
                    break
                i += 1
            if i < n and toks[i][0] == "(":
                if i + 2 < n and toks[i + 1][0] == ")" and toks[i + 2][0] == "(":
                    return i + 2
                return i
            return None
        if tk == "[":
            bdepth += 1
        elif tk == "]":
            bdepth = max(0, bdepth - 1)
        elif tk == "<" and bdepth == 0:
            if not (i + 1 < n and toks[i + 1][0] == "<" and toks[i][2] == toks[i + 1][1]):
                adepth += 1
        elif tk == ">" and bdepth == 0:
            if adepth > 0:
                adepth -= 1
        elif tk == "=" and adepth == 0 and bdepth == 0:
            return None
        elif tk == "(" and adepth == 0 and bdepth == 0:
            prev = toks[i - 1][0] if i > 0 else ""
            if prev in _NON_FUNC_PAREN_KW:
                i = _skip_balanced(toks, i, "(", ")")
                continue
            return i
        i += 1
    return None


def _looks_like_var_ctor_args(params: list[tuple[str, int, int]], has_func_kw: bool, is_impl_file: bool) -> bool:
    if not params:
        return False
    for raw_arg in _split_top_level_commas(params):
        arg: list[tuple[str, int, int]] = []
        for _, tok, at_top, _ in _iter_top_level(raw_arg):
            if at_top and tok[0] == "=":
                break
            arg.append(tok)
        if not arg:
            continue
        first = arg[0][0]
        if first.startswith('"') or first.startswith("'") or first[0].isdigit():
            return True
        if first in ("&", "!", "+", "-", "*", ".") or first in _NON_TYPE_VAR_ARG_TOKENS:
            return True
        if any(tk == "(" for tk, _, _ in arg) and not any(tk == "*" for tk, _, _ in arg):
            return True
        if (
            is_impl_file
            and not has_func_kw
            and len(arg) == 1
            and _is_ident(first)
            and first.islower()
            and not first.endswith("_t")
            and first not in _BUILTIN_TYPE_KW
        ):
            return True
    return False


def _has_ctor_init_colon(after_paren: list[tuple[str, int, int]]) -> bool:
    return any(at_top and tok[0] == ":" for _, tok, at_top, _ in _iter_top_level(after_paren))


def _parse_func_or_fnptr_decl(
    stmt: list[tuple[str, int, int]],
    rel: str,
    starts: list[int],
    scope_stack: list[_Scope],
    dead_ok_lines: set[int],
    is_definition: bool,
) -> tuple[_SymbolDecl | None, bool]:
    clean, flags = _strip_stmt_attributes(stmt)
    if not clean:
        return None, False
    if clean[0][0] in _DECL_SKIP_KW:
        return None, True
    if clean[0][0] == "template" and len(clean) >= 2 and clean[1][0] != "<":
        return None, True

    is_extern_c = any(s.is_extern_c for s in scope_stack)
    if len(clean) >= 2 and clean[0][0] == "extern" and clean[1][0].startswith('"'):
        is_extern_c = True
        clean = clean[2:]
    no_tpl = _strip_leading_templates(clean)
    if not no_tpl:
        return None, False

    paren_idx = _find_func_paren(no_tpl)
    if paren_idx is None:
        return None, False
    close_idx = _skip_balanced(no_tpl, paren_idx, "(", ")")
    if close_idx > len(no_tpl):
        return None, False

    in_type = bool(scope_stack and scope_stack[-1].kind == "type")
    enclosing_type = scope_stack[-1].name if in_type else None
    in_anon_ns = any(s.is_anon_ns for s in scope_stack)
    in_std_ns = any(s.is_std_ns for s in scope_stack)
    is_impl_file = Path(rel).suffix.lower() in _SRC_IMPL_EXTS

    inner = no_tpl[paren_idx + 1 : close_idx - 1]
    if not is_definition and close_idx < len(no_tpl) and no_tpl[close_idx][0] == "(":
        star_idx = next((i for i, (tk, _, _) in enumerate(inner) if tk == "*"), None)
        if star_idx is not None and star_idx + 1 < len(inner) and _is_ident(inner[star_idx + 1][0]):
            if not in_type:
                return None, True
            fn_name, fn_off, _ = inner[star_idx + 1]
            line = _offset_to_line(starts, fn_off)
            exempt = _field_exempt_reason(fn_name, flags, line, dead_ok_lines, in_std_ns)
            qname = f"{enclosing_type}::{fn_name}" if enclosing_type else fn_name
            return (
                _SymbolDecl(
                    kind="field",
                    name=fn_name,
                    qualified_name=qname,
                    file=rel,
                    line=line,
                    name_offset=fn_off,
                    owner_type=enclosing_type,
                    is_definition=False,
                    is_internal=is_impl_file and in_anon_ns,
                    exempt_reason=exempt,
                ),
                True,
            )

    before = no_tpl[:paren_idx]
    after = no_tpl[close_idx:]
    if not before:
        return None, False

    if any(tk == "operator" for tk, _, _ in before):
        op_tok = next(t for t in before if t[0] == "operator")
        line = _offset_to_line(starts, op_tok[1])
        return (
            _SymbolDecl(
                kind="function",
                name="operator",
                qualified_name=f"{enclosing_type}::operator" if enclosing_type else "operator",
                file=rel,
                line=line,
                name_offset=op_tok[1],
                owner_type=enclosing_type,
                is_definition=is_definition,
                is_internal=False,
                exempt_reason="operator",
            ),
            True,
        )

    name_end = _skip_angles_rev(before, len(before) - 1)
    if name_end < 0 or not _is_ident(before[name_end][0]):
        return None, False
    name, name_off, _ = before[name_end]
    if name in CPP_KEYWORDS or name in SKIP_FUNC_NAMES:
        return None, False

    is_dtor = name_end > 0 and before[name_end - 1][0] == "~"
    prefix_end = name_end - 1 if is_dtor else name_end

    qual_owner: str | None = None
    scan_i = prefix_end - 1
    if scan_i >= 0 and before[scan_i][0] == "::":
        scan_i = _skip_angles_rev(before, scan_i - 1)
        if scan_i >= 0 and _is_ident(before[scan_i][0]):
            qual_owner = before[scan_i][0]
            scan_i -= 1
        while scan_i >= 0 and before[scan_i][0] == "::":
            scan_i = _skip_angles_rev(before, scan_i - 1)
            if scan_i >= 0 and _is_ident(before[scan_i][0]):
                scan_i -= 1
        ret_tokens = before[: scan_i + 1]
    else:
        ret_tokens = before[:prefix_end]

    owner_type = enclosing_type or qual_owner
    is_ctor = (
        not is_dtor
        and not ret_tokens
        and ((enclosing_type is not None and name == enclosing_type) or (qual_owner is not None and name == qual_owner))
    )
    if not is_ctor and not is_dtor:
        if all(tk in _STORAGE_QUAL_KW for tk, _, _ in ret_tokens) and (
            (enclosing_type is not None and name == enclosing_type)
            or (qual_owner is not None and name == qual_owner)
        ):
            is_ctor = True
        elif not ret_tokens:
            return None, False

    if not is_definition and not in_type and not is_ctor and not is_dtor:
        has_func_kw = any(
            tk in ("void", "extern", "static", "inline", "constexpr", "consteval", "__device__", "__host__", "__global__")
            for tk, _, _ in ret_tokens
        )
        if _looks_like_var_ctor_args(inner, has_func_kw, is_impl_file):
            return None, True

    after_toks = [t[0] for t in after]
    has_virtual = any(tk == "virtual" for tk, _, _ in ret_tokens)
    has_override = "override" in after_toks or "final" in after_toks
    has_pure_zero = False
    has_del_or_def = False
    for idx_a, tk in enumerate(after_toks):
        if tk == "=" and idx_a + 1 < len(after_toks):
            nxt = after_toks[idx_a + 1]
            if nxt == "0":
                has_pure_zero = True
            elif nxt in ("delete", "default"):
                has_del_or_def = True

    line = _offset_to_line(starts, name_off)
    exempt: str | None = None
    if is_ctor:
        exempt = "ctor"
    elif is_dtor:
        exempt = "dtor"
    elif has_override:
        exempt = "override"
    elif has_virtual or has_pure_zero:
        exempt = "virtual"
    elif has_del_or_def:
        exempt = "deleted"
    elif name == "main" and owner_type is None:
        exempt = "main"
    elif is_extern_c:
        exempt = "extern_c"
    elif "exported" in flags:
        exempt = "exported"
    elif "constructor_attr" in flags:
        exempt = "constructor_attr"
    elif "maybe_unused" in flags:
        exempt = "maybe_unused"
    elif line in dead_ok_lines or (line - 1) in dead_ok_lines:
        exempt = "dead_wiring_ok"
    elif in_std_ns:
        exempt = "std_namespace"
    elif name in _PROTOCOL_FUNC_NAMES:
        exempt = "protocol"

    has_static = any(tk == "static" for tk, _, _ in ret_tokens)
    is_internal = is_impl_file and (in_anon_ns or (not in_type and qual_owner is None and has_static))
    qname = f"{owner_type}::{name}" if owner_type else name
    return (
        _SymbolDecl(
            kind="function",
            name=name,
            qualified_name=qname,
            file=rel,
            line=line,
            name_offset=name_off,
            owner_type=owner_type,
            is_definition=is_definition,
            is_internal=is_internal,
            exempt_reason=exempt,
        ),
        True,
    )


def _field_exempt_reason(
    name: str,
    flags: set[str],
    line: int,
    dead_ok_lines: set[int],
    in_std_ns: bool,
) -> str | None:
    if "maybe_unused" in flags:
        return "maybe_unused"
    if line in dead_ok_lines or (line - 1) in dead_ok_lines:
        return "dead_wiring_ok"
    if in_std_ns:
        return "std_namespace"
    if _PADDING_FIELD_RE.match(name):
        return "padding"
    return None


def _parse_field_decls(
    stmt: list[tuple[str, int, int]],
    rel: str,
    starts: list[int],
    scope_stack: list[_Scope],
    dead_ok_lines: set[int],
    just_closed_type: bool = False,
) -> list[_SymbolDecl]:
    if not scope_stack or scope_stack[-1].kind != "type":
        return []
    clean, flags = _strip_stmt_attributes(stmt)
    if not clean:
        return []
    first = clean[0][0]
    if first in _DECL_SKIP_KW or first in ("template", "public", "protected", "private", "enum", "namespace"):
        return []
    if first in ("struct", "class", "union") and len(clean) == 2 and _is_ident(clean[1][0]):
        return []

    enclosing_type = scope_stack[-1].name
    in_anon_ns = any(s.is_anon_ns for s in scope_stack)
    in_std_ns = any(s.is_std_ns for s in scope_stack)
    is_impl_file = Path(rel).suffix.lower() in _SRC_IMPL_EXTS

    decls: list[_SymbolDecl] = []
    for c_idx, chunk in enumerate(_split_top_level_commas(clean)):
        head: list[tuple[str, int, int]] = []
        saw_bitfield = False
        for _, tok, at_top, was_top in _iter_top_level(chunk):
            if was_top and tok[0] == "[":
                break
            if at_top and tok[0] in ("=", ":"):
                saw_bitfield = tok[0] == ":"
                break
            head.append(tok)
        if not head:
            continue
        if saw_bitfield:
            non_qual = [t for t in head if t[0] not in _STORAGE_QUAL_KW]
            if len(non_qual) <= 1 or all(t[0] in _BUILTIN_TYPE_KW for t in non_qual):
                continue
        if c_idx == 0 and not just_closed_type:
            if len(head) < 2:
                continue
        last_tok = head[-1]
        fname, foff, _ = last_tok
        if not _is_ident(fname) or fname in CPP_KEYWORDS or fname in _STORAGE_QUAL_KW or fname in _BUILTIN_TYPE_KW:
            continue
        line = _offset_to_line(starts, foff)
        exempt = _field_exempt_reason(fname, flags, line, dead_ok_lines, in_std_ns)
        qname = f"{enclosing_type}::{fname}" if enclosing_type else fname
        decls.append(
            _SymbolDecl(
                kind="field",
                name=fname,
                qualified_name=qname,
                file=rel,
                line=line,
                name_offset=foff,
                owner_type=enclosing_type,
                is_definition=False,
                is_internal=is_impl_file and in_anon_ns,
                exempt_reason=exempt,
            )
        )
    return decls


def _extract_cpp_declarations(rel: str, text: str) -> tuple[list[_SymbolDecl], str]:
    stripped = _strip_comments_and_strings(text)
    decl_text = _mask_preprocessor_directives(stripped)
    starts = _line_starts(text)
    dead_ok_lines: set[int] = set()
    for m in _DEAD_WIRING_OK_RE.finditer(text):
        dead_ok_lines.add(_offset_to_line(starts, m.start()))

    tokens: list[tuple[str, int, int]] = [(m.group(0), m.start(), m.end()) for m in _TOK_RE.finditer(decl_text)]
    decls: list[_SymbolDecl] = []
    scope_stack: list[_Scope] = []
    stmt: list[tuple[str, int, int]] = []
    pdepth = 0
    bdepth = 0
    just_closed_type = False
    i = 0
    n = len(tokens)

    while i < n:
        tk, start_off, end_off = tokens[i]
        cur_kind = scope_stack[-1].kind if scope_stack else "namespace"

        if cur_kind not in ("namespace", "type"):
            if tk == "{":
                scope_stack.append(_Scope("block"))
            elif tk == "}":
                popped = scope_stack.pop()
                if popped.kind == "func" and popped.decl_idx is not None:
                    decls[popped.decl_idx].body_span = (popped.body_start, end_off)
            i += 1
            continue

        if tk == "(":
            pdepth += 1
            stmt.append(tokens[i])
            i += 1
            continue
        if tk == ")":
            pdepth = max(0, pdepth - 1)
            stmt.append(tokens[i])
            i += 1
            continue
        if tk == "[":
            bdepth += 1
            stmt.append(tokens[i])
            i += 1
            continue
        if tk == "]":
            bdepth = max(0, bdepth - 1)
            stmt.append(tokens[i])
            i += 1
            continue

        if pdepth == 0 and bdepth == 0:
            if tk == ":" and cur_kind == "type" and len(stmt) == 1 and stmt[0][0] in ("public", "protected", "private"):
                stmt.clear()
                just_closed_type = False
                i += 1
                continue

            if tk == ";":
                if stmt:
                    decl, handled = _parse_func_or_fnptr_decl(
                        stmt, rel, starts, scope_stack, dead_ok_lines, is_definition=False
                    )
                    if decl is not None:
                        decls.append(decl)
                    elif not handled and cur_kind == "type":
                        decls.extend(
                            _parse_field_decls(stmt, rel, starts, scope_stack, dead_ok_lines, just_closed_type)
                        )
                    stmt.clear()
                just_closed_type = False
                i += 1
                continue

            if tk == "}":
                stmt.clear()
                if scope_stack:
                    popped = scope_stack.pop()
                    just_closed_type = popped.kind in ("type", "enum")
                else:
                    just_closed_type = False
                i += 1
                continue

            if tk == "{":
                just_closed_type = False
                brace_kind, brace_name = _classify_open_brace(stmt)
                if brace_kind == "namespace":
                    is_anon = brace_name == ""
                    is_std = brace_name == "std" or brace_name.startswith("std::")
                    scope_stack.append(_Scope("namespace", brace_name, is_anon_ns=is_anon, is_std_ns=is_std))
                    stmt.clear()
                    i += 1
                    continue
                if brace_kind == "extern_c":
                    scope_stack.append(_Scope("namespace", "extern_c", is_extern_c=True))
                    stmt.clear()
                    i += 1
                    continue
                if brace_kind == "enum":
                    scope_stack.append(_Scope("enum", brace_name))
                    stmt.clear()
                    i += 1
                    continue
                if brace_kind == "type":
                    scope_stack.append(_Scope("type", brace_name))
                    stmt.clear()
                    i += 1
                    continue

                clean_stmt, _ = _strip_stmt_attributes(stmt)
                no_tpl = _strip_leading_templates(clean_stmt)
                if _has_top_level_eq(no_tpl):
                    end_i = _skip_balanced(tokens, i, "{", "}")
                    if end_i < n and tokens[end_i][0] in (";", ",", "."):
                        i = end_i
                        continue
                    scope_stack.append(_Scope("init"))
                    stmt.clear()
                    i += 1
                    continue

                paren_idx = _find_func_paren(no_tpl)
                if paren_idx is not None:
                    close_idx = _skip_balanced(no_tpl, paren_idx, "(", ")")
                    after_p = no_tpl[close_idx:]
                    if _has_ctor_init_colon(after_p) and stmt and (_is_ident(stmt[-1][0]) or stmt[-1][0] == ">"):
                        end_i = _skip_balanced(tokens, i, "{", "}")
                        stmt.append(("}", start_off, end_off))
                        i = end_i
                        continue
                    decl, _ = _parse_func_or_fnptr_decl(
                        stmt, rel, starts, scope_stack, dead_ok_lines, is_definition=True
                    )
                    decl_idx: int | None = None
                    if decl is not None:
                        decl_idx = len(decls)
                        decls.append(decl)
                    scope_stack.append(_Scope("func", decl.name if decl else "", decl_idx=decl_idx, body_start=start_off))
                    stmt.clear()
                    i += 1
                    continue

                end_i = _skip_balanced(tokens, i, "{", "}")
                if stmt and end_i < n and tokens[end_i][0] in (";", ","):
                    i = end_i
                    continue
                scope_stack.append(_Scope("block"))
                stmt.clear()
                i += 1
                continue

        stmt.append(tokens[i])
        i += 1

    return decls, stripped


def _resolve_git_base(root: Path, base_ref: str) -> str:
    mb = subprocess.run(
        ["git", "-C", str(root), "merge-base", base_ref, "HEAD"],
        capture_output=True,
        text=True,
    )
    if mb.returncode == 0 and mb.stdout.strip():
        return mb.stdout.strip()
    rv = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", base_ref],
        capture_output=True,
        text=True,
    )
    if rv.returncode == 0 and rv.stdout.strip():
        return rv.stdout.strip()
    raise RuntimeError(f"unable to resolve git base ref '{base_ref}' in '{root}'")


def check_java_slop_names(rel: str, text: str, pfx: str = "") -> list[dict]:
    trimmed = _norm_rel(rel, pfx)
    if not trimmed.startswith(("src/", "include/", "apps/")):
        return []
    if not JAVA_SLOP_NAME_PRECHECK_RE.search(text):
        return []

    stripped = _strip_comments_and_strings(text)
    decl_text = _mask_preprocessor_directives(stripped)
    starts = _line_starts(text)
    tokens: list[tuple[str, int, int]] = [(m.group(0), m.start(), m.end()) for m in _TOK_RE.finditer(decl_text)]

    hits: list[dict] = []
    std_stack: list[bool] = []
    stmt: list[tuple[str, int, int]] = []
    pdepth = 0
    bdepth = 0

    def record_if_slop(kind_label: str, name: str, off: int) -> None:
        if not name or name in JAVA_SLOP_NAME_ALLOWLIST:
            return
        if JAVA_SLOP_NAME_RE.search(name):
            hits.append({
                "line": _offset_to_line(starts, off),
                "rule": "java_slop_name",
                "detail": (
                    f"banned Java-enterprise type name '{name}' ({kind_label}); "
                    f"use C++20 category postfix (Mode/Config/Args/Spec/Offsets/Ops/Fn/Pin) or bare noun"
                ),
            })

    for tok in tokens:
        tk = tok[0]
        if tk == "(":
            pdepth += 1
            stmt.append(tok)
            continue
        if tk == ")":
            pdepth = max(0, pdepth - 1)
            stmt.append(tok)
            continue
        if tk == "[":
            bdepth += 1
            stmt.append(tok)
            continue
        if tk == "]":
            bdepth = max(0, bdepth - 1)
            stmt.append(tok)
            continue

        if pdepth == 0 and bdepth == 0:
            if tk == ":" and len(stmt) == 1 and stmt[0][0] in ("public", "protected", "private"):
                stmt.clear()
                continue

            in_std = std_stack[-1] if std_stack else False

            if tk == ";":
                if stmt and not in_std:
                    clean, _ = _strip_stmt_attributes(stmt)
                    no_tpl = _strip_leading_templates(clean)
                    if (
                        len(no_tpl) >= 3
                        and no_tpl[0][0] == "using"
                        and _is_ident(no_tpl[1][0])
                        and no_tpl[2][0] == "="
                    ):
                        record_if_slop("using", no_tpl[1][0], no_tpl[1][1])
                stmt.clear()
                continue

            if tk == "}":
                stmt.clear()
                if std_stack:
                    std_stack.pop()
                continue

            if tk == "{":
                brace_kind, brace_name = _classify_open_brace(stmt)
                if brace_kind == "namespace":
                    is_std = in_std or brace_name == "std" or brace_name.startswith("std::")
                    std_stack.append(is_std)
                else:
                    std_stack.append(in_std)
                    if not in_std and brace_kind in ("type", "enum") and brace_name:
                        name_off = stmt[0][1]
                        for st_tk, st_off, _ in stmt:
                            if st_tk == ":":
                                break
                            if st_tk == brace_name:
                                name_off = st_off
                        record_if_slop(brace_kind, brace_name, name_off)
                stmt.clear()
                continue

        stmt.append(tok)

    return hits


def _git_added_src_lines(
    root: Path,
    resolved_base: str,
    pfx: str,
    head_ref: str | None = None,
) -> tuple[dict[str, set[int]], set[str], dict[str, str]]:
    src_prefix = f"{pfx}src"
    diff_cmd = ["git", "-C", str(root), "diff", "-M", "-U0", "--no-color", "--diff-filter=AMCR", resolved_base]
    if head_ref is not None:
        diff_cmd.append(head_ref)
    diff_cmd += ["--", src_prefix]
    proc = subprocess.run(diff_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed ({proc.returncode}): {proc.stderr.strip()}")

    added: dict[str, set[int]] = collections.defaultdict(set)
    new_files: set[str] = set()
    old_paths: dict[str, str] = {}
    cur_file: str | None = None
    saw_dev_null = False
    prev_old_file: str | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("--- "):
            saw_dev_null = line == "--- /dev/null"
            prev_old_file = line[6:].strip() if line.startswith("--- a/") else None
        elif line.startswith("+++ b/"):
            rel = line[6:].strip()
            if Path(rel).suffix in CPP_EXTS and "/third_party/" not in f"/{rel}":
                cur_file = rel
                if saw_dev_null:
                    new_files.add(rel)
                elif prev_old_file is not None and prev_old_file != rel:
                    old_paths[rel] = prev_old_file
            else:
                cur_file = None
        elif cur_file is not None and line.startswith("@@ "):
            hm = _HUNK_RE.match(line)
            if hm:
                start = int(hm.group(1))
                count = int(hm.group(2)) if hm.group(2) is not None else 1
                if count > 0:
                    added[cur_file].update(range(start, start + count))

    if head_ref is None:
        untracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "--", src_prefix],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if untracked.returncode == 0:
            for raw in untracked.stdout.splitlines():
                rel = raw.strip()
                if not rel or Path(rel).suffix not in CPP_EXTS or "/third_party/" in f"/{rel}":
                    continue
                fp = root / rel
                if fp.is_file():
                    nlines = len(fp.read_text(encoding="utf-8", errors="replace").splitlines())
                    if nlines > 0:
                        added[rel].update(range(1, nlines + 1))
                        new_files.add(rel)

    return dict(added), new_files, old_paths


def _git_file_at_ref(root: Path, ref: str, rel: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{rel}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def find_dead_wiring(
    root: Path,
    pfx: str,
    base_ref: str,
    prod_texts: dict[str, str],
    head_ref: str | None = None,
) -> list[dict]:
    resolved_base = _resolve_git_base(root, base_ref)
    added_by_file, new_files, old_paths = _git_added_src_lines(root, resolved_base, pfx, head_ref=head_ref)
    if not added_by_file:
        return []

    parsed_cache: dict[str, tuple[list[_SymbolDecl], str]] = {}

    def get_parsed(rel: str) -> tuple[list[_SymbolDecl], str]:
        hit = parsed_cache.get(rel)
        if hit is not None:
            return hit
        text = prod_texts.get(rel)
        if text is None:
            fp = root / rel
            text = fp.read_text(encoding="utf-8", errors="replace") if fp.is_file() else ""
        res = _extract_cpp_declarations(rel, text)
        parsed_cache[rel] = res
        return res

    candidates: list[_SymbolDecl] = []
    for rel, added_lines in sorted(added_by_file.items()):
        cur_decls, _ = get_parsed(rel)
        if not cur_decls:
            continue
        base_keys: set[tuple[str, str]] = set()
        base_owners: set[str] = set()
        renamed_owner_members: set[tuple[str, str]] = set()
        if rel not in new_files:
            base_rel = old_paths.get(rel, rel)
            base_text = _git_file_at_ref(root, resolved_base, base_rel)
            if base_text is not None:
                base_decls, _ = _extract_cpp_declarations(base_rel, base_text)
                base_keys = {(d.kind, d.qualified_name) for d in base_decls}
                base_owners = {d.owner_type for d in base_decls if d.owner_type}
                cur_owners = {d.owner_type for d in cur_decls if d.owner_type}
                renamed_owner_members = {
                    (d.kind, d.name)
                    for d in base_decls
                    if d.owner_type and d.owner_type not in cur_owners
                }
        for d in cur_decls:
            if d.exempt_reason is not None:
                continue
            if d.line not in added_lines:
                continue
            if (d.kind, d.qualified_name) in base_keys:
                continue
            if d.owner_type and d.owner_type not in base_owners and (d.kind, d.name) in renamed_owner_members:
                continue
            candidates.append(d)

    if not candidates:
        return []

    cand_names = sorted({c.name for c in candidates})
    name_re = re.compile(r"\b(?:" + "|".join(re.escape(nm) for nm in cand_names) + r")\b")

    include_prefix = f"{pfx}include/"
    include_refs: set[str] = set()
    matches_by_name: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    matched_files: set[str] = set()

    for rel, text in prod_texts.items():
        if not name_re.search(text):
            continue
        if rel in parsed_cache:
            stripped = parsed_cache[rel][1]
        else:
            stripped = _strip_comments_and_strings(text)
        if rel.startswith(include_prefix):
            for m in name_re.finditer(stripped):
                include_refs.add(m.group(0))
            continue
        for m in name_re.finditer(stripped):
            matches_by_name[m.group(0)].append((rel, m.start()))
            matched_files.add(rel)

    for rel in matched_files:
        if rel not in parsed_cache:
            get_parsed(rel)

    func_decl_offsets: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
    field_decl_offsets: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
    exempt_methods: set[tuple[str, str]] = set()
    exempt_free_funcs: set[str] = set()

    for decls, _ in parsed_cache.values():
        for d in decls:
            if d.name not in matches_by_name and d.name not in cand_names:
                continue
            if d.kind == "function":
                func_decl_offsets[d.name].add((d.file, d.name_offset))
                if d.exempt_reason in ("virtual", "override", "maybe_unused", "dead_wiring_ok", "extern_c", "exported", "deleted"):
                    if d.owner_type:
                        exempt_methods.add((d.owner_type, d.name))
                    else:
                        exempt_free_funcs.add(d.name)
            elif d.kind == "field":
                field_decl_offsets[d.name].add((d.file, d.name_offset))

    active: list[_SymbolDecl] = []
    for c in candidates:
        if not c.is_internal and c.name in include_refs:
            continue
        if c.kind == "function":
            if c.owner_type and (c.owner_type, c.name) in exempt_methods:
                continue
            if c.owner_type is None and c.name in exempt_free_funcs:
                continue
        active.append(c)

    if not active:
        return []

    dead_indices: set[int] = set()
    dead_spans_by_file: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)

    def _in_spans(spans: list[tuple[int, int]], off: int) -> bool:
        return any(s <= off < e for s, e in spans)

    changed_fp = True
    while changed_fp:
        changed_fp = False
        for idx, c in enumerate(active):
            if idx in dead_indices:
                continue
            decl_offs = func_decl_offsets[c.name] if c.kind == "function" else field_decl_offsets[c.name]
            has_live_ref = False
            for mfile, moff in matches_by_name.get(c.name, ()):
                if c.is_internal and mfile != c.file:
                    continue
                if (mfile, moff) in decl_offs:
                    continue
                if c.kind == "function" and c.body_span is not None and mfile == c.file:
                    if c.body_span[0] <= moff < c.body_span[1]:
                        continue
                if dead_spans_by_file.get(mfile) and _in_spans(dead_spans_by_file[mfile], moff):
                    continue
                has_live_ref = True
                break
            if not has_live_ref:
                dead_indices.add(idx)
                if c.kind == "function" and c.body_span is not None:
                    dead_spans_by_file[c.file].append(c.body_span)
                changed_fp = True

    chosen: dict[tuple[str, str, str], _SymbolDecl] = {}
    for idx in sorted(dead_indices):
        c = active[idx]
        key = (c.kind, c.file if c.is_internal else "", c.qualified_name)
        prev = chosen.get(key)
        if prev is None or (c.is_definition and not prev.is_definition):
            chosen[key] = c

    findings: list[dict] = []
    for c in sorted(chosen.values(), key=lambda x: (x.file, x.line, x.qualified_name)):
        noun = "callers" if c.kind == "function" else "readers/references"
        findings.append({
            "file": c.file,
            "line": c.line,
            "kind": c.kind,
            "name": c.name,
            "qualified_name": c.qualified_name,
            "detail": f"newly added {c.kind} '{c.qualified_name}' has 0 production {noun} in src/",
        })
    return findings


def scan_repo(
    root: Path,
    include_tests: bool = False,
    strict_cosmetic: bool = False,
    diff_base: str | None = None,
    check_stale_allowlists: bool | None = None,
    dead_wiring_base: str | None = None,
    enable_ctest_labels: bool = True,
) -> dict:
    slices = build_slices(root)
    pfx = "native/" if (root / "native" / "src").is_dir() else ""
    check_stale = check_stale_allowlists if check_stale_allowlists is not None else (root.resolve() == REPO_ROOT)
    changed = git_changed_files(root, diff_base) if diff_base else None
    slice_files: dict[str, list[dict]] = collections.defaultdict(list)
    totals: dict[str, int] = collections.Counter()
    rule_counts: dict[str, int] = collections.Counter()
    helper_defs: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    block_hashes: dict[tuple[str, ...], list[tuple[str, int]]] = collections.defaultdict(list)
    lut_hashes: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    body_hashes: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    all_text_corpus: list[str] = []
    prod_cpp_texts: dict[str, str] = {}
    candidate_assets: list[str] = []
    seen_src_files: set[str] = set()
    seen_callback_bags: set[tuple[str, str]] = set()
    large_files: list[dict] = []
    two_space_files = 0
    four_space_files = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_path = p.relative_to(root)
        if any(part.startswith(".git") or part.startswith("build") or part == ".agents" for part in rel_path.parts):
            continue
        rel = rel_path.as_posix()
        sl = classify_slice(rel, slices)
        if sl is None:
            continue
        is_cpp = p.suffix in CPP_EXTS
        is_text = p.suffix in TEXT_EXTS or p.name == "CMakeLists.txt"
        if not is_cpp and not is_text:
            continue
        if p.suffix == ".json" and "/golden/" in f"/{rel}":
            candidate_assets.append(rel)
        if sl == "4_tests_build_docs" and is_cpp and not include_tests:
            continue

        totals[f"{sl}_total_files"] += 1
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if p.suffix != ".json":
            all_text_corpus.append(text)
        lines = text.splitlines()

        hits: list[dict] = []
        if is_cpp:
            trimmed_rel = rel[len(pfx) :] if pfx and rel.startswith(pfx) else rel
            if trimmed_rel.startswith(("src/", "apps/", "include/")):
                prod_cpp_texts[rel] = text
            if trimmed_rel.startswith("src/"):
                seen_src_files.add(trimmed_rel)
                thresh = LARGE_FILE_ADVISORY_CUDA if Path(rel).suffix.lower() in {".cu", ".cuh"} else LARGE_FILE_ADVISORY_CPP
                if len(lines) > thresh and (changed is None or rel in changed):
                    large_files.append({"file": rel, "loc": len(lines), "threshold": thresh})
            style = detect_indent_style(lines)
            if style == 2:
                two_space_files += 1
            elif style == 4:
                four_space_files += 1
            hits = scan_cpp_file(rel, text, lines, sl, helper_defs, block_hashes, lut_hashes, body_hashes)
            hits.extend(check_src_guardrails(rel, pfx))
            hits.extend(check_java_slop_names(rel, text, pfx))
            hits.extend(check_wave4b_anti_slop(rel, text, lines, pfx, seen_callback_bags))
        else:
            for idx, line in enumerate(lines, 1):
                if Path(rel).name != "style_scan.py" and MARKER_RE.search(line):
                    hits.append({"line": idx, "rule": "marker", "detail": line.strip()[:90]})
                if not rel.startswith("docs/") and Path(rel).name != "style_scan.py":
                    if m := LEGACY_H3_RE.search(line):
                        hits.append({"line": idx, "rule": "legacy_h3_symbol", "detail": f"use tela::/TELA_*/tela_* instead of '{m.group(0)}'"})

        if hits:
            slice_files[sl].append({"file": rel, "loc": len(lines), "hit_count": len(hits), "hits": hits})

    effective_dw_base = dead_wiring_base if dead_wiring_base is not None else diff_base
    dead_wiring: list[dict] = []
    if effective_dw_base:
        dead_wiring = find_dead_wiring(root, pfx, effective_dw_base, prod_cpp_texts)
        if dead_wiring:
            dw_by_file: dict[str, list[dict]] = collections.defaultdict(list)
            for item in dead_wiring:
                dw_by_file[item["file"]].append({
                    "line": item["line"],
                    "rule": "dead_wiring",
                    "detail": item["detail"],
                })
            for dw_rel, dw_hits in sorted(dw_by_file.items()):
                sl_dw = classify_slice(dw_rel, slices) or "3_core_engine_cli"
                existing = next((e for e in slice_files[sl_dw] if e["file"] == dw_rel), None)
                if existing is not None:
                    existing["hits"].extend(dw_hits)
                    existing["hit_count"] = len(existing["hits"])
                else:
                    loc_dw = len(prod_cpp_texts.get(dw_rel, "").splitlines())
                    slice_files[sl_dw].append({
                        "file": dw_rel,
                        "loc": loc_dw,
                        "hit_count": len(dw_hits),
                        "hits": dw_hits,
                    })

    if check_stale:
        stale_by_file: dict[str, list[dict]] = collections.defaultdict(list)
        for allowlist_name, entries in (
            ("SLOP_FILENAME_ALLOWLIST", SLOP_FILENAME_ALLOWLIST),
            ("SHARED_FAMILY_FILENAME_ALLOWLIST", SHARED_FAMILY_FILENAME_ALLOWLIST),
            ("CANONICAL_FILENAME_ALLOWLIST", CANONICAL_FILENAME_ALLOWLIST),
            ("HOST_SPLIT_FILENAME_ALLOWLIST", HOST_SPLIT_FILENAME_ALLOWLIST),
        ):
            for entry_rel in sorted(entries):
                if entry_rel not in seen_src_files:
                    full_rel = f"{pfx}{entry_rel}"
                    stale_by_file[full_rel].append({
                        "line": 1,
                        "rule": "stale_allowlist",
                        "detail": f"missing/deleted file listed in {allowlist_name}; remove stale entry",
                    })
        for entry_rel, type_name in sorted(CALLBACK_BAG_ALLOWLIST):
            if (entry_rel, type_name) not in seen_callback_bags:
                full_rel = f"{pfx}{entry_rel}"
                stale_by_file[full_rel].append({
                    "line": 1,
                    "rule": "stale_allowlist",
                    "detail": f"retired callback bag '{type_name}' listed in CALLBACK_BAG_ALLOWLIST; remove stale entry",
                })
        for full_rel, shs in sorted(stale_by_file.items()):
            sl_stale = classify_slice(full_rel, slices) or "2_models_nn"
            existing = next((e for e in slice_files[sl_stale] if e["file"] == full_rel), None)
            if existing is not None:
                existing["hits"].extend(shs)
                existing["hit_count"] = len(existing["hits"])
            else:
                slice_files[sl_stale].append({"file": full_rel, "loc": 0, "hit_count": len(shs), "hits": shs})

    if enable_ctest_labels:
        for rel_file, hit in check_ctest_labels(root, pfx, changed):
            sl_lbl = classify_slice(rel_file, slices) or "4_tests_build_docs"
            existing = next((e for e in slice_files[sl_lbl] if e["file"] == rel_file), None)
            if existing is not None:
                existing["hits"].append(hit)
                existing["hit_count"] = len(existing["hits"])
            else:
                slice_files[sl_lbl].append({"file": rel_file, "loc": 0, "hit_count": 1, "hits": [hit]})

    # If the repo itself uses 2-space indentation (>= 50% of C++ files), drop indent_2space noise
    repo_is_2space = two_space_files >= four_space_files
    drop_rules = set()
    if repo_is_2space:
        drop_rules.add("indent_2space")
    if not strict_cosmetic:
        drop_rules.update({"constexpr_camel", "constexpr_naming", "long_func"})

    for sl in list(slice_files.keys()):
        kept = []
        for entry in slice_files[sl]:
            filtered = [h for h in entry["hits"] if h["rule"] not in drop_rules]
            if changed is not None and entry["file"] not in changed:
                filtered = [h for h in filtered if h["rule"] == "dead_wiring"]
            if filtered:
                entry["hits"] = filtered
                entry["hit_count"] = len(filtered)
                kept.append(entry)
                totals[f"{sl}_dirty_files"] += 1
                for h in filtered:
                    rule_counts[h["rule"]] += 1
        if kept:
            slice_files[sl] = kept
        else:
            del slice_files[sl]

    corpus = "\n".join(all_text_corpus)
    dead_goldens = [rel for rel in candidate_assets if Path(rel).name not in corpus and (changed is None or rel in changed)]
    dead_headers = find_dead_headers(root, pfx, changed)
    dead_sources = find_dead_sources(root, pfx, include_tests, changed)

    def touches_changed(files_iter) -> bool:
        return changed is None or any(f in changed for f in files_iter)

    dup_helpers = [
        {"name": name, "locations": [f"{f}:{ln}" for f, ln in locs]}
        for name, locs in sorted(helper_defs.items())
        if len({f for f, _ in locs}) >= 2 and touches_changed(f for f, _ in locs)
    ]
    dup_luts = [
        {"entries": len(k.split(",")), "locations": [f"{f}:{ln} ({nm})" for f, ln, nm in locs]}
        for k, locs in lut_hashes.items()
        if len({f for f, _, _ in locs}) >= 2 and touches_changed(f for f, _, _ in locs)
    ]
    dup_bodies = [
        {"locations": [f"{f}:{ln} ({nm})" for f, ln, nm in locs]}
        for _, locs in body_hashes.items()
        if len({f for f, _, _ in locs}) >= 2 and touches_changed(f for f, _, _ in locs)
    ]

    dup_blocks_by_pair: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for chunk, locs in block_hashes.items():
        files = sorted({f for f, _ in locs})
        if len(files) >= 2 and touches_changed(files):
            pair = (files[0], files[1])
            if len(dup_blocks_by_pair[pair]) < 3:
                sample = f"{locs[0][0]}:{locs[0][1]} == {locs[1][0]}:{locs[1][1]} ({chunk[0][:50]})"
                dup_blocks_by_pair[pair].append(sample)

    return {
        "repo": root.name,
        "diff_base": diff_base,
        "dead_wiring_base": effective_dw_base,
        "changed_files": sorted(changed) if changed is not None else None,
        "slices_order": [name for name, _ in slices],
        "totals": dict(totals),
        "rule_counts": dict(sorted(rule_counts.items(), key=lambda kv: -kv[1])),
        "slices": {k: sorted(v, key=lambda x: -x["hit_count"]) for k, v in sorted(slice_files.items())},
        "dup_helpers": dup_helpers[:40],
        "dup_luts": dup_luts[:25],
        "dup_bodies": dup_bodies[:25],
        "dead_goldens": dead_goldens,
        "dead_headers": dead_headers,
        "dead_sources": dead_sources,
        "dead_wiring": dead_wiring,
        "large_files": sorted(large_files, key=lambda x: -x["loc"]),
        "dup_blocks": [
            {"pair": list(pair), "samples": samples}
            for pair, samples in sorted(dup_blocks_by_pair.items(), key=lambda kv: -len(kv[1]))[:25]
        ],
    }


def format_markdown(report: dict) -> str:
    lines = ["<!-- style-scan-bot -->", "### 🧹 `style_scan` Pre-Unslop Report"]
    total_hits = sum(report["rule_counts"].values())
    total_dups = (
        len(report["dup_helpers"])
        + len(report["dup_luts"])
        + len(report["dup_bodies"])
        + len(report["dup_blocks"])
        + len(report["dead_goldens"])
        + len(report["dead_headers"])
        + len(report["dead_sources"])
        + len(report.get("dead_wiring", []))
    )
    if total_hits == 0 and total_dups == 0:
        lines.append("✅ **Clean** — 0 style, bug-pattern, or cross-repo duplicate hits in changed files.")
        return "\n".join(lines) + "\n"

    if report["rule_counts"]:
        lines.append("| Rule | Hits |")
        lines.append("|---|---:|")
        for rule, cnt in report["rule_counts"].items():
            lines.append(f"| `{rule}` | {cnt} |")
        lines.append("")

    for sl, files in report["slices"].items():
        lines.append(f"**{sl}**")
        for f in files[:15]:
            for h in f["hits"][:8]:
                lines.append(f"- `{f['file']}:{h['line']}` `{h['rule']}` — `{h['detail']}`")
        lines.append("")

    if report["dup_luts"]:
        lines.append("**Duplicate LUTs / constexpr arrays**")
        for d in report["dup_luts"][:8]:
            lines.append(f"- `[{d['entries']} entries]` {', '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_bodies"]:
        lines.append("**Structural function clones**")
        for d in report["dup_bodies"][:8]:
            lines.append(f"- {' == '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_helpers"]:
        lines.append("**Cross-file duplicate internal helpers**")
        for d in report["dup_helpers"][:8]:
            lines.append(f"- `{d['name']}`: {', '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_blocks"]:
        lines.append("**Cross-file 7-line copy-paste blocks**")
        for b in report["dup_blocks"][:8]:
            lines.append(f"- `{b['pair'][0]}` ↔ `{b['pair'][1]}`")
        lines.append("")
    if report["dead_goldens"]:
        lines.append("**Unreferenced golden JSON fixtures**")
        for g in report["dead_goldens"][:8]:
            lines.append(f"- `{g}`")
    if report["dead_headers"]:
        lines.append("**Unincluded internal headers**")
        for h in report["dead_headers"][:12]:
            lines.append(f"- `{h}`")
    if report["dead_sources"]:
        lines.append("**Uncompiled source files**")
        for s in report["dead_sources"][:12]:
            lines.append(f"- `{s}`")
    if report.get("dead_wiring"):
        lines.append("**Dead-wired newly added symbols (0 production references in src/)**")
        for item in report["dead_wiring"][:15]:
            lines.append(f"- `{item['file']}:{item['line']}` — `{item['detail']}`")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal 0-token style, LUT & duplicate pre-scanner for C++/CUDA repos")
    ap.add_argument("repo", nargs="?", default=".", help="Path to repo root")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--strict-cosmetic", action="store_true", help="Include cosmetic constexpr naming / long_func hits")
    ap.add_argument("--strict", action="store_true", help="Exit nonzero if any rule hit or dead fixture/header/source/wiring is found")
    ap.add_argument("--check-stale-allowlists", action="store_true", default=None, help="Enforce stale allowlist checks even outside REPO_ROOT")
    ap.add_argument("--diff", "--base", dest="diff_base", help="Per-PR mode: report findings only for files changed vs <base> (auto-enables dead-wiring check)")
    ap.add_argument("--check-dead-wiring", dest="dead_wiring_base", help="Diff-scoped anti-half-wiring gate vs <base-ref>: fail if newly added src/ helpers or fields have 0 production references in src/")
    ap.add_argument(
        "--check-ctest-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Audit CMakeLists.txt for missing mt/sanitizer_fast CTest labels (default: enabled)",
    )
    ap.add_argument("--markdown", action="store_true", help="Print GitHub PR comment markdown")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()

    try:
        report = scan_repo(
            Path(args.repo).resolve(),
            include_tests=args.include_tests,
            strict_cosmetic=args.strict_cosmetic,
            diff_base=args.diff_base,
            check_stale_allowlists=args.check_stale_allowlists,
            dead_wiring_base=args.dead_wiring_base,
            enable_ctest_labels=args.check_ctest_labels,
        )
    except RuntimeError as exc:
        print(f"style-scan ERROR: {exc}", file=sys.stderr)
        return 1
    scanned = sum(v for k, v in report["totals"].items() if k.endswith("_total_files"))
    if not scanned:
        # An empty scan surface is indistinguishable from a clean repo in the totals above:
        # a mistyped path, an empty checkout, or a `--diff` tree with nothing checked out all
        # print "0 / 0 dirty files" and exit 0 under --strict. Refuse to call that clean.
        print(
            f"style-scan SELF-CHECK FAILED: scanned 0 files under '{report['repo']}' "
            f"(no file matched slices {report['slices_order']}); refusing to report this as clean.",
            file=sys.stderr,
        )
        return 1
    strict_fail = (
        sum(report["rule_counts"].values()) > 0
        or bool(report["dead_goldens"])
        or bool(report["dead_headers"])
        or bool(report["dead_sources"])
        or bool(report.get("dead_wiring"))
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    if args.markdown:
        print(format_markdown(report))
        return 1 if args.strict and strict_fail else 0

    print(f"=== {report['repo'].upper()} 0-TOKEN STYLE & DUPLICATE PRE-SCAN ===")
    for sl in report["slices_order"]:
        tot = report["totals"].get(f"{sl}_total_files", 0)
        dirty = report["totals"].get(f"{sl}_dirty_files", 0)
        print(f"  {sl:20s}: {dirty:3d} / {tot:3d} dirty files (skip {tot - dirty} clean files!)")
    print("\nRule hit counts:")
    for rule, cnt in report["rule_counts"].items():
        print(f"  {rule:22s}: {cnt}")

    if report["dead_goldens"]:
        print(f"\nDead golden JSON fixtures (0 references): {len(report['dead_goldens'])}")
        for g in report["dead_goldens"]:
            print(f"  {g}")
    if report["dead_headers"]:
        print(f"\nUnincluded internal headers (0 includes): {len(report['dead_headers'])}")
        for h in report["dead_headers"]:
            print(f"  {h}")
    if report["dead_sources"]:
        print(f"\nUncompiled source files (not in CMakeLists.txt): {len(report['dead_sources'])}")
        for s in report["dead_sources"]:
            print(f"  {s}")
    if report.get("dead_wiring"):
        print(f"\nDead-wired newly added symbols (0 production references in src/): {len(report['dead_wiring'])}")
        for item in report["dead_wiring"]:
            print(f"  {item['file']}:{item['line']}: {item['detail']}")

    if report["dup_luts"]:
        print(f"\nDuplicate lookup tables / constexpr arrays: {len(report['dup_luts'])}")
        for d in report["dup_luts"][:10]:
            print(f"  [{d['entries']} entries] {', '.join(d['locations'][:4])}")

    if report["dup_bodies"]:
        print(f"\nRenamed copy-pasted functions (structural clones): {len(report['dup_bodies'])}")
        for d in report["dup_bodies"][:12]:
            print(f"  {' == '.join(d['locations'][:4])}")

    print(f"\nCross-file same-name duplicate helpers: {len(report['dup_helpers'])}")
    for d in report["dup_helpers"][:12]:
        print(f"  {d['name']}: {', '.join(d['locations'][:4])}")

    print(f"\nCross-file 7-line copy-paste pairs: {len(report['dup_blocks'])}")
    for b in report["dup_blocks"][:10]:
        print(f"  {b['pair'][0]} <-> {b['pair'][1]}")

    if report.get("large_files"):
        print(
            f"\nLarge files (advisory only — split into <folder>/{{a,b,c}} only along clean semantic seams): "
            f"{len(report['large_files'])}"
        )
        for lf in report["large_files"][:10]:
            print(f"  {lf['file']}: {lf['loc']} LOC (>{lf['threshold']})")

    for sl, files in report["slices"].items():
        if not files:
            continue
        print(f"\n--- {sl} (top {args.top}) ---")
        for f in files[: args.top]:
            print(f"  {f['file']} ({f['hit_count']} hits)")
            for h in f["hits"][:6]:
                print(f"    L{h['line']}: [{h['rule']}] {h['detail']}")

    if args.strict and strict_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
