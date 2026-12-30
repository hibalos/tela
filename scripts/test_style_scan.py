#!/usr/bin/env python3
"""Regression tests for scripts/style_scan.py; no compiler, CUDA toolkit or GPU required.

The gate must not report an empty scan surface as clean. A mistyped path, an empty checkout,
or a tree whose every candidate lands in `third_party/` all printed `0 / 0 dirty files` and
exited 0 under --strict, which is indistinguishable from a genuinely clean repo.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE = Path(__file__).resolve().parent / "style_scan.py"

CLEAN_CU = """\
#include <cstdint>

namespace tela {

int add(int a, int b) {
    return a + b;
}

}  // namespace tela
"""


@dataclass(frozen=True)
class Case:
    cid: str
    layout: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]


CASES = (
    Case("empty-strict", "empty", ("--strict",), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("empty-no-strict", "empty", (), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("empty-markdown-strict", "empty", ("--strict", "--markdown"), 1, ("SELF-CHECK FAILED",)),
    Case("empty-json-strict", "empty", ("--strict", "--json", "{json}"), 1, ("SELF-CHECK FAILED",)),
    Case("missing-path-strict", "missing", ("--strict",), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("third-party-only-strict", "thirdparty", ("--strict",), 1, ("SELF-CHECK FAILED",)),
    Case("clean-strict", "clean", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("dirty-strict", "dirty", ("--strict",), 1, ("marker", "1 /   1 dirty files")),
    Case("builds-parent-dir", "builds_parent", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("bare-cuda-arch-bad", "bare_cuda_arch", ("--strict",), 1, ("bare_cuda_arch",)),
    Case("defined-cuda-arch-ok", "defined_cuda_arch", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("dead-header-strict", "dead_header", ("--strict",), 1, ("Unincluded internal headers", "orphan.cuh")),
    Case("dead-source-strict", "dead_source", ("--strict",), 1, ("Uncompiled source files", "orphan.cpp")),
    Case("reachable-all-ok", "reachable_all", ("--strict",), 0, ("1_kernels", "0 /   2 dirty files")),
    Case("slop-filename-bad", "slop_filename_bad", ("--strict",), 1, ("slop_filename",)),
    Case("slop-filename-ok", "slop_filename_ok", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("shared-family-bad", "shared_family_bad", ("--strict",), 1, ("shared_family_filename",)),
    Case("shared-family-ok", "shared_family_ok", ("--strict",), 0, ("2_models_nn", "0 /   3 dirty files")),
    Case("large-file-advisory-ok", "large_file_advisory", ("--strict",), 0, ("Large files (advisory only",)),
    Case("canonical-filename-bad", "canonical_filename_bad", ("--strict",), 1, ("canonical_filename", "pipeline/encode.cpp")),
    Case("family-subdir-bad", "family_subdir_bad", ("--strict",), 1, ("model_family_allowlist", "mtp/")),
    Case("family-pipeline-ok", "family_pipeline_ok", ("--strict",), 0, ("2_models_nn", "0 /   2 dirty files")),
    Case("family-pipeline-stutter-bad", "family_pipeline_stutter_bad", ("--strict",), 1, ("model_family_allowlist", "stuttering filename")),
    Case("multiline-cuda-check-ok", "multiline_cuda_check_ok", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("cmake-foreach-sources-ok", "cmake_foreach_sources_ok", ("--strict",), 0, ("2_models_nn", "0 /   2 dirty files")),
    Case("ctest-missing-mt-default-bad", "ctest_missing_mt_bad", ("--strict", "--include-tests"), 1, ("ctest_missing_mt", "foo_mt")),
    Case("ctest-missing-mt-bad", "ctest_missing_mt_bad", ("--strict", "--include-tests", "--check-ctest-labels"), 1, ("ctest_missing_mt", "foo_mt")),
    Case("ctest-missing-sanfast-bad", "ctest_missing_sanfast_bad", ("--strict", "--include-tests", "--check-ctest-labels"), 1, ("ctest_missing_sanitizer_fast", "bar_l0")),
    Case("ctest-labels-ok", "ctest_labels_ok", ("--strict", "--include-tests"), 0, ("4_tests_build_docs", "0 /")),
    Case("printf-path-cstr-bad", "printf_path_cstr_bad", ("--strict",), 1, ("printf_path_c_str",)),
    Case("narrow-path-string-bad", "narrow_path_string_bad", ("--strict",), 1, ("narrow_path_string",)),
    Case("utf8-path-loader-ok", "utf8_path_loader_ok", ("--strict",), 0, ("3_core_engine_cli", "0 /   1 dirty files")),
    Case("java-slop-name-bad", "java_slop_name_bad", ("--strict",), 1, ("java_slop_name", "CacheManager", "ServeOptionPolicy")),
    Case("java-slop-name-ok", "java_slop_name_ok", ("--strict",), 0, ("3_core_engine_cli", "0 /")),
    Case("serve-layer-bad", "serve_layer_bad", ("--strict",), 1, ("layer_violation", "serve includes")),
    Case("serve-layer-ok", "serve_layer_ok", ("--strict",), 0, ("3_core_engine_cli", "0 /   1 dirty files")),
    Case("per-file-hits-printed", "dirty", (), 0, ("--- 1_kernels", "src/kernels/bad.cu", "[marker]")),
)


def make_repo(root: Path, layout: str) -> Path:
    """Materialize one stub repo layout under `root` and return the path to scan."""
    if layout == "missing":
        return root / "does-not-exist"
    if layout == "empty":
        root.mkdir(parents=True, exist_ok=True)
        return root
    if layout == "thirdparty":
        vendor = root / "third_party" / "vendor"
        vendor.mkdir(parents=True, exist_ok=True)
        (vendor / "x.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout in ("clean", "dirty"):
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        # The marker word is split so this test file itself stays clean for style_scan.
        body = CLEAN_CU if layout == "clean" else CLEAN_CU + "\n// T" + "ODO: tighten this kernel\n"
        (kernels / ("ok.cu" if layout == "clean" else "bad.cu")).write_text(body, encoding="utf-8")
        return root
    if layout == "builds_parent":
        repo = root / "builds" / "tela"
        kernels = repo / "native" / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        (kernels / "ok.cu").write_text(CLEAN_CU, encoding="utf-8")
        return repo
    if layout == "bare_cuda_arch":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        body = CLEAN_CU + "\n#if __CUDA_ARCH__ >= 890\n#endif\n"
        (kernels / "bad.cu").write_text(body, encoding="utf-8")
        return root
    if layout == "defined_cuda_arch":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        body = CLEAN_CU + "\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n#endif\n"
        (kernels / "ok.cu").write_text(body, encoding="utf-8")
        return root
    if layout == "dead_header":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        (kernels / "ok.cu").write_text(CLEAN_CU, encoding="utf-8")
        (kernels / "orphan.cuh").write_text("#pragma once\n", encoding="utf-8")
        return root
    if layout == "dead_source":
        core = root / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "used.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (core / "orphan.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text("add_library(t STATIC src/core/used.cpp)\n", encoding="utf-8")
        return root
    if layout == "reachable_all":
        kernels = root / "src" / "kernels"
        pub = root / "include" / "tela"
        kernels.mkdir(parents=True, exist_ok=True)
        pub.mkdir(parents=True, exist_ok=True)
        (pub / "public_api.h").write_text("#pragma once\n", encoding="utf-8")
        (kernels / "helper.cuh").write_text("#pragma once\n", encoding="utf-8")
        (kernels / "ok.cu").write_text('#include "kernels/helper.cuh"\n' + CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text("file(GLOB_RECURSE k src/kernels/*.cu)\n", encoding="utf-8")
        return root
    if layout == "slop_filename_bad":
        for rel in (
            "native/src/models/common/foo_helpers.cpp",
            "native/src/nn/math_utils.cpp",
            "native/src/core/junk_misc.cpp",
            "native/src/kernels/moe/bar_helper.cu",
            "native/src/models/common/bar_common.cpp",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "slop_filename_ok":
        attn = root / "native" / "src" / "kernels" / "attn"
        attn.mkdir(parents=True, exist_ok=True)
        (attn / "gqa_common.cu").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "shared_family_bad":
        for rel in (
            "native/src/models/common/h3_ops.cpp",
            "native/src/models/common/ideogram4_attn.cpp",
            "native/src/nn/seedvr2_norm.cpp",
            "native/src/kernels/moe/relayvsr_route.cu",
            "native/src/lora/qwen3vl_keys.cpp",
            "native/src/plan/wan_schedule.cpp",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "shared_family_ok":
        common = root / "native" / "src" / "models" / "common"
        fam = root / "native" / "src" / "models" / "h3"
        common.mkdir(parents=True, exist_ok=True)
        fam.mkdir(parents=True, exist_ok=True)
        (common / "want_ops.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (common / "sampler.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (fam / "h3_dit.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "large_file_advisory":
        fam = root / "native" / "src" / "models" / "h3"
        kdir = root / "native" / "src" / "kernels" / "dense"
        fam.mkdir(parents=True, exist_ok=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (fam / "big.cpp").write_text("namespace tela {\n" + "\n" * 999 + "}\n", encoding="utf-8")
        (kdir / "big.cu").write_text("namespace tela {\n" + "\n" * 1499 + "}\n", encoding="utf-8")
        return root
    if layout == "stale_allowlist_bad":
        core = root / "native" / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "ok.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "canonical_filename_bad":
        fam = root / "native" / "src" / "models" / "h3"
        fam.mkdir(parents=True, exist_ok=True)
        (fam / "pipeline_encode.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "family_subdir_bad":
        sub = root / "native" / "src" / "models" / "h3" / "mtp"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "load.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "family_pipeline_ok":
        for rel in (
            "native/src/models/h3/pipeline/encode.cpp",
            "native/src/models/h3/kernels/ops.cu",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "family_pipeline_stutter_bad":
        sub = root / "native" / "src" / "models" / "h3" / "pipeline"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "pipeline_encode.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "multiline_cuda_check_ok":
        k = root / "native" / "src" / "kernels"
        k.mkdir(parents=True, exist_ok=True)
        body = (
            "namespace tela {\n"
            "void f(void* p) {\n"
            "    CUDA_CHECK(\n"
            "        cudaFree(p));\n"
            "}\n"
            "}\n"
        )
        (k / "ok.cu").write_text(body, encoding="utf-8")
        return root
    if layout == "cmake_foreach_sources_ok":
        for name in ("alpha", "beta"):
            p = root / "native" / "src" / "models" / name / "dit.cpp"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        cmake = (
            "foreach(fam alpha beta)\n"
            "  add_library(tela_${fam} STATIC src/models/${fam}/dit.cpp)\n"
            "endforeach()\n"
        )
        (root / "native" / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
        return root
    if layout == "ctest_missing_mt_bad":
        (root / "native" / "src").mkdir(parents=True, exist_ok=True)
        t = root / "native" / "tests" / "cpu"
        t.mkdir(parents=True, exist_ok=True)
        (t / "foo_mt.cpp").write_text("#include <thread>\nint main() { std::thread t; return 0; }\n", encoding="utf-8")
        (root / "native" / "CMakeLists.txt").write_text("tela_add_test(cpu foo_mt tests/cpu/foo_mt.cpp)\n", encoding="utf-8")
        return root
    if layout == "ctest_missing_sanfast_bad":
        (root / "native" / "src").mkdir(parents=True, exist_ok=True)
        t = root / "native" / "tests" / "l0"
        t.mkdir(parents=True, exist_ok=True)
        (t / "bar_l0.cpp").write_text('int main(int argc, char** argv) { return argc > 1 && argv[1] == "--fast"; }\n', encoding="utf-8")
        (root / "native" / "CMakeLists.txt").write_text("tela_add_test(l0 bar_l0 tests/l0/bar_l0.cpp)\n", encoding="utf-8")
        return root
    if layout == "ctest_labels_ok":
        (root / "native" / "src").mkdir(parents=True, exist_ok=True)
        tc = root / "native" / "tests" / "cpu"
        tl = root / "native" / "tests" / "l0"
        tc.mkdir(parents=True, exist_ok=True)
        tl.mkdir(parents=True, exist_ok=True)
        (tc / "foo_mt.cpp").write_text("#include <thread>\nint main() { std::thread t; return 0; }\n", encoding="utf-8")
        (tl / "bar_l0.cpp").write_text('int main(int argc, char** argv) { return argc > 1 && argv[1] == "--fast"; }\n', encoding="utf-8")
        cmake = (
            "tela_add_test(cpu foo_mt tests/cpu/foo_mt.cpp)\n"
            'set_tests_properties(foo_mt PROPERTIES LABELS "cpu;mt")\n'
            "tela_add_test(l0 bar_l0 tests/l0/bar_l0.cpp)\n"
            'set_tests_properties(bar_l0 PROPERTIES LABELS "l0;sanitizer_fast")\n'
        )
        (root / "native" / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
        return root
    if layout == "printf_path_cstr_bad":
        core = root / "native" / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "log_path.cpp").write_text(
            "#include <cstdio>\n#include <filesystem>\n"
            "namespace tela {\n"
            "void show(const std::filesystem::path& p) {\n"
            '    std::printf("%s\\n", p.c_str());\n'
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        return root
    if layout == "narrow_path_string_bad":
        core = root / "native" / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "safetensors.cpp").write_text(
            "#include <filesystem>\n#include <string>\n"
            "namespace tela {\n"
            "std::string leaf(const std::filesystem::path& p) {\n"
            "    return p.filename().string();\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        return root
    if layout == "utf8_path_loader_ok":
        core = root / "native" / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "safetensors.cpp").write_text(
            "#include <cstdio>\n#include <filesystem>\n#include <string>\n"
            "namespace tela {\n"
            "void show(const std::filesystem::path& p) {\n"
            '    std::printf("%s\\n", parse::utf8_from_path(p).c_str());\n'
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        return root
    if layout == "java_slop_name_bad":
        core = root / "native" / "src" / "core"
        apps = root / "native" / "apps" / "tela"
        core.mkdir(parents=True, exist_ok=True)
        apps.mkdir(parents=True, exist_ok=True)
        (root / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_core STATIC src/core/bad.cpp apps/tela/app.cpp)\n",
            encoding="utf-8",
        )
        (core / "bad.cpp").write_text(
            "namespace tela {\n"
            "struct CacheManager { int x; };\n"
            "struct Manager { int x; };\n"
            "class L2Controller { int x; };\n"
            "enum class HttpPolicy { deny, allow };\n"
            "struct WindowDesc { int q; };\n"
            "struct QkvStatsBank { int n; };\n"
            "struct DiskTx { int fd; };\n"
            "struct aTx { int fd; };\n"
            "class SpecEngine { int y; };\n"
            "class XEngine { int y; };\n"
            "using AdapterFactory = int;\n"
            "struct ProgressTracker { int p; };\n"
            "}  // namespace tela\n",
            encoding="utf-8",
        )
        (apps / "app.cpp").write_text(
            "namespace tela::cli {\n"
            "struct ServeOptionPolicy { int mode; };\n"
            "}  // namespace tela::cli\n",
            encoding="utf-8",
        )
        return root
    if layout == "java_slop_name_ok":
        core = root / "native" / "src" / "core"
        apps = root / "native" / "apps" / "tela"
        tests = root / "native" / "tests" / "cpu"
        core.mkdir(parents=True, exist_ok=True)
        apps.mkdir(parents=True, exist_ok=True)
        tests.mkdir(parents=True, exist_ok=True)
        (root / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_core STATIC src/core/good.cpp apps/tela/app.cpp)\n",
            encoding="utf-8",
        )
        (core / "good.cpp").write_text(
            "namespace std { struct CustomManager { int x; }; }\n"
            "namespace tela {\n"
            "struct Engine { int x; };\n"
            "enum class HttpMode { deny, allow };\n"
            "struct TailConfig { int steps; };\n"
            "struct WindowSpec { int q; };\n"
            "struct KeyOps { int k; };\n"
            "struct ProgressBands { int b; };\n"
            "struct QkvStats { int n; };\n"
            'const char* msg = "struct FakeManager { int x; };";\n'
            "}  // namespace tela\n",
            encoding="utf-8",
        )
        (apps / "app.cpp").write_text(
            "namespace tela::cli {\n"
            "enum class SpecMode { local_fs, http_upload };\n"
            "struct ServeOptionConfig { int mode; };\n"
            "}  // namespace tela::cli\n",
            encoding="utf-8",
        )
        (tests / "t.cpp").write_text(
            "struct TestFakeManager { int x; };\n",
            encoding="utf-8",
        )
        return root
    if layout == "serve_layer_bad":
        srv = root / "native" / "src" / "serve"
        srv.mkdir(parents=True, exist_ok=True)
        (root / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_serve_host STATIC src/serve/bad.cpp)\n",
            encoding="utf-8",
        )
        (srv / "bad.cpp").write_text(
            '#include "kernels/linear/types.h"\n'
            '#include "models/h3/config.h"\n'
            "#include <cuda_runtime.h>\n"
            + CLEAN_CU,
            encoding="utf-8",
        )
        return root
    if layout == "serve_layer_ok":
        srv = root / "native" / "src" / "serve"
        srv.mkdir(parents=True, exist_ok=True)
        (root / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_serve_host STATIC src/serve/ok.cpp)\n",
            encoding="utf-8",
        )
        (srv / "ok.cpp").write_text(
            '#include "core/os.h"\n'
            '#include "models/common/fit.h"\n'
            + CLEAN_CU,
            encoding="utf-8",
        )
        return root
    raise AssertionError(f"unknown layout {layout}")


def run_gate(repo: Path, flags: tuple[str, ...], json_path: Path) -> tuple[int, str]:
    argv = [sys.executable, str(GATE), str(repo)]
    for flag in flags:
        argv.append(str(json_path) if flag == "{json}" else flag)
    proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.returncode, f"{proc.stdout}\n{proc.stderr}"


def main() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for case in CASES:
            checks += 1
            repo = make_repo(base / case.cid, case.layout)
            json_path = base / f"{case.cid}.json"
            rc, out = run_gate(repo, case.flags, json_path)
            missing = [e for e in case.expect if e not in out]
            # A refused (empty) scan must not leave a machine-readable report behind either.
            json_ok = (not json_path.is_file()) if "--json" in case.flags else True
            ok = rc == case.rc and not missing and json_ok
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} json_ok={json_ok}\n  out={out[:400]}")

        for cid, layout, rule, expected_hits in (
            ("slop-filename-bad-count", "slop_filename_bad", "slop_filename", 5),
            ("shared-family-bad-count", "shared_family_bad", "shared_family_filename", 6),
            ("java-slop-name-bad-count", "java_slop_name_bad", "java_slop_name", 13),
        ):
            checks += 1
            repo = make_repo(base / cid, layout)
            json_path = base / f"{cid}.json"
            rc, out = run_gate(repo, ("--strict", "--json", "{json}"), json_path)
            report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
            got = report.get("rule_counts", {}).get(rule, 0)
            ok = rc == 1 and got == expected_hits
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} {rule}={got} expected={expected_hits}")
            if not ok:
                failures += 1
                print(f"  out={out[:400]}")

        checks += 1
        repo = make_repo(base / "large-file-advisory-json", "large_file_advisory")
        json_path = base / "large-file-advisory-json.json"
        rc, out = run_gate(repo, ("--strict", "--json", "{json}"), json_path)
        report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        lf_files = {lf["file"] for lf in report.get("large_files", [])}
        ok = rc == 0 and lf_files == {"native/src/models/h3/big.cpp", "native/src/kernels/dense/big.cu"}
        print(f"{'PASS' if ok else 'FAIL'} large-file-advisory-json: rc={rc} files={sorted(lf_files)}")
        if not ok:
            failures += 1
            print(f"  out={out[:400]}")

        sys.path.insert(0, str(GATE.parent))
        import style_scan as ss  # noqa: E402

        checks += 1
        repo = make_repo(base / "stale-missing-detail", "stale_allowlist_bad")
        orig_allow = ss.SLOP_FILENAME_ALLOWLIST
        orig_host_allow = ss.HOST_SPLIT_FILENAME_ALLOWLIST
        orig_cb_allow = ss.CALLBACK_BAG_ALLOWLIST
        try:
            ss.SLOP_FILENAME_ALLOWLIST = frozenset({"src/models/common/ghost_helpers.h"})
            ss.HOST_SPLIT_FILENAME_ALLOWLIST = frozenset()
            ss.CALLBACK_BAG_ALLOWLIST = frozenset()
            report = ss.scan_repo(repo, check_stale_allowlists=True)
        finally:
            ss.SLOP_FILENAME_ALLOWLIST = orig_allow
            ss.HOST_SPLIT_FILENAME_ALLOWLIST = orig_host_allow
            ss.CALLBACK_BAG_ALLOWLIST = orig_cb_allow
        has_missing = any(
            h["rule"] == "stale_allowlist" and "missing/deleted" in h["detail"]
            for files in report.get("slices", {}).values()
            for entry in files
            for h in entry["hits"]
        )
        ok = report.get("rule_counts", {}).get("stale_allowlist", 0) == 1 and has_missing
        print(f"{'PASS' if ok else 'FAIL'} stale-allowlist-missing: missing={has_missing}")
        if not ok:
            failures += 1
            print(f"  report={report.get('rule_counts')}")

        checks += 1
        win_slop = ss.check_src_guardrails(r"native\src\nn\math_utils.cpp", pfx="native/")
        win_fam = ss.check_src_guardrails(r"native\src\models\common\seedvr2_ops.cpp", pfx="native/")
        ok = any(h["rule"] == "slop_filename" for h in win_slop) and any(
            h["rule"] == "shared_family_filename" for h in win_fam
        )
        print(f"{'PASS' if ok else 'FAIL'} windows-backslash-paths: ok={ok}")
        if not ok:
            failures += 1

        checks += 1
        dw_repo = base / "dead-wiring-repo"
        src_core = dw_repo / "native" / "src" / "core"
        src_core.mkdir(parents=True, exist_ok=True)
        (src_core / "live.cpp").write_text("namespace tela {\nint live_fn() { return 1; }\n}\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(dw_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(dw_repo), "config", "user.email", "t@t.invalid"], check=True)
        subprocess.run(["git", "-C", str(dw_repo), "config", "user.name", "t"], check=True)
        subprocess.run(["git", "-C", str(dw_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(dw_repo), "commit", "-q", "-m", "base"], check=True)
        (src_core / "live.cpp").write_text(
            "namespace tela {\n"
            "int orphan_helper(int x) { return x + 1; }\n"
            "int used_helper(int x) { return x * 2; }\n"
            "int live_fn() { return used_helper(1); }\n"
            "}\n",
            encoding="utf-8",
        )
        rc, out = run_gate(dw_repo, ("--strict", "--check-dead-wiring", "HEAD"), base / "dw.json")
        ok = rc == 1 and "orphan_helper" in out and "used_helper" not in out
        print(f"{'PASS' if ok else 'FAIL'} dead-wiring-catches-orphan: rc={rc}")
        if not ok:
            failures += 1
            print(f"  out={out[:400]}")

        checks += 1
        ren_repo = base / "dead-wiring-rename-repo"
        ren_core = ren_repo / "native" / "src" / "core"
        ren_core.mkdir(parents=True, exist_ok=True)
        (ren_repo / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_core STATIC src/core/old_tier.cpp src/core/main.cpp)\n",
            encoding="utf-8",
        )
        (ren_core / "old_tier.h").write_text(
            "#pragma once\nnamespace tela {\nstruct OldTier {\n"
            "    int pre_dead(int x) const;\n"
            "    int live_fn(int x) const;\n"
            "    int scale_a = 1;\n"
            "    int scale_b = 2;\n"
            "    int scale_c = 3;\n"
            "};\n}\n",
            encoding="utf-8",
        )
        (ren_core / "old_tier.cpp").write_text(
            '#include "core/old_tier.h"\nnamespace tela {\n'
            "int OldTier::pre_dead(int x) const {\n"
            "    int v = x + scale_a;\n"
            "    v += scale_b;\n"
            "    v += scale_c;\n"
            "    return v;\n"
            "}\n"
            "int OldTier::live_fn(int x) const {\n"
            "    int v = x * scale_a;\n"
            "    v += scale_b;\n"
            "    v += scale_c;\n"
            "    return v;\n"
            "}\n}\n",
            encoding="utf-8",
        )
        (ren_core / "main.cpp").write_text(
            '#include "core/old_tier.h"\nint main() { tela::OldTier t; return t.live_fn(1); }\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(ren_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "config", "user.email", "t@t.invalid"], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "config", "user.name", "t"], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "commit", "-q", "-m", "base"], check=True)
        ren_base_sha = subprocess.check_output(
            ["git", "-C", str(ren_repo), "rev-parse", "HEAD"], text=True
        ).strip()
        subprocess.run(["git", "-C", str(ren_repo), "mv", "native/src/core/old_tier.h", "native/src/core/new_tier.h"], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "mv", "native/src/core/old_tier.cpp", "native/src/core/new_tier.cpp"], check=True)
        (ren_repo / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_core STATIC src/core/new_tier.cpp src/core/main.cpp)\n",
            encoding="utf-8",
        )
        (ren_core / "new_tier.h").write_text(
            "#pragma once\nnamespace tela {\nstruct NewTier {\n"
            "    int pre_dead(int x) const;\n"
            "    int brand_new_dead(int x) const;\n"
            "    int live_fn(int x) const;\n"
            "    int scale_a = 1;\n"
            "    int scale_b = 2;\n"
            "    int scale_c = 3;\n"
            "};\n}\n",
            encoding="utf-8",
        )
        (ren_core / "new_tier.cpp").write_text(
            '#include "core/new_tier.h"\nnamespace tela {\n'
            "int NewTier::pre_dead(int x) const {\n"
            "    int v = x + scale_a;\n"
            "    v += scale_b;\n"
            "    v += scale_c;\n"
            "    return v;\n"
            "}\n"
            "int NewTier::brand_new_dead(int x) const { return x + 9; }\n"
            "int NewTier::live_fn(int x) const {\n"
            "    int v = x * scale_a;\n"
            "    v += scale_b;\n"
            "    v += scale_c;\n"
            "    return v;\n"
            "}\n}\n",
            encoding="utf-8",
        )
        (ren_core / "main.cpp").write_text(
            '#include "core/new_tier.h"\nint main() { tela::NewTier t; return t.live_fn(1); }\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(ren_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(ren_repo), "commit", "-q", "-m", "rename"], check=True)
        ren_json = base / "dw-rename.json"
        rc_ren, out_ren = run_gate(ren_repo, ("--strict", "--check-dead-wiring", ren_base_sha, "--json", "{json}"), ren_json)
        ren_rep = json.loads(ren_json.read_text(encoding="utf-8")) if ren_json.is_file() else {}
        ren_names = {item["qualified_name"] for item in ren_rep.get("dead_wiring", [])}
        ok_ren = rc_ren == 1 and ren_names == {"NewTier::brand_new_dead"}
        print(f"{'PASS' if ok_ren else 'FAIL'} dead-wiring-renamed-class: rc={rc_ren} dead={sorted(ren_names)}")
        if not ok_ren:
            failures += 1
            print(f"  out={out_ren[:400]}")

        checks += 1
        ex_repo = base / "dead-wiring-existing-owner-repo"
        ex_core = ex_repo / "native" / "src" / "core"
        ex_core.mkdir(parents=True, exist_ok=True)
        (ex_repo / "native" / "CMakeLists.txt").write_text(
            "add_library(tela_core STATIC src/core/keep.cpp)\n",
            encoding="utf-8",
        )
        (ex_core / "keep.cpp").write_text(
            "namespace tela {\n"
            "struct Removed { int reset() const { return 1; } };\n"
            "struct Keep { int live() const { return 2; } };\n"
            "int use_it() { Keep k; return k.live(); }\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(ex_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(ex_repo), "config", "user.email", "t@t.invalid"], check=True)
        subprocess.run(["git", "-C", str(ex_repo), "config", "user.name", "t"], check=True)
        subprocess.run(["git", "-C", str(ex_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(ex_repo), "commit", "-q", "-m", "base"], check=True)
        ex_base_sha = subprocess.check_output(
            ["git", "-C", str(ex_repo), "rev-parse", "HEAD"], text=True
        ).strip()
        (ex_core / "keep.cpp").write_text(
            "namespace tela {\n"
            "struct Keep {\n"
            "    int live() const { return 2; }\n"
            "    int reset() const { return 3; }\n"
            "};\n"
            "int use_it() { Keep k; return k.live(); }\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(ex_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(ex_repo), "commit", "-q", "-m", "del-removed-add-keep-reset"], check=True)
        ex_json = base / "dw-existing-owner.json"
        rc_ex, out_ex = run_gate(ex_repo, ("--strict", "--check-dead-wiring", ex_base_sha, "--json", "{json}"), ex_json)
        ex_rep = json.loads(ex_json.read_text(encoding="utf-8")) if ex_json.is_file() else {}
        ex_names = {item["qualified_name"] for item in ex_rep.get("dead_wiring", [])}
        ok_ex = rc_ex == 1 and ex_names == {"Keep::reset"}
        print(f"{'PASS' if ok_ex else 'FAIL'} dead-wiring-existing-owner-not-exempt: rc={rc_ex} dead={sorted(ex_names)}")
        if not ok_ex:
            failures += 1
            print(f"  out={out_ex[:400]}")

        # Wave 4B anti-slop ratchets: cuda_ifdef_in_shared_header, CANONICAL_SERVE_FILENAME_DENYLIST,
        # callback_bag_struct, host_split_filename (incl. ratcheted baseline allowlists).
        checks += 1
        w4_repo = base / "wave4b-ratchets"
        (w4_repo / "native" / "src" / "engine").mkdir(parents=True, exist_ok=True)
        (w4_repo / "native" / "src" / "spec").mkdir(parents=True, exist_ok=True)
        (w4_repo / "native" / "src" / "serve").mkdir(parents=True, exist_ok=True)
        (w4_repo / "native" / "src" / "models" / "common").mkdir(parents=True, exist_ok=True)
        (w4_repo / "native" / "tests").mkdir(parents=True, exist_ok=True)
        (w4_repo / "native" / "src" / "engine" / "foo_host.cpp").write_text("namespace tela::engine {}\n", encoding="utf-8")
        (w4_repo / "native" / "src" / "engine" / "baz_cuda.cpp").write_text("namespace tela::engine {}\n", encoding="utf-8")
        (w4_repo / "native" / "tests" / "bar_core.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
        (w4_repo / "native" / "src" / "serve" / "async_server.h").write_text("#pragma once\n", encoding="utf-8")
        (w4_repo / "native" / "src" / "serve" / "stats_history.cpp").write_text("namespace tela::serve {}\n", encoding="utf-8")
        (w4_repo / "native" / "src" / "engine" / "bag.h").write_text(
            "#pragma once\n"
            "#include <functional>\n"
            "#include <optional>\n"
            "#include <vector>\n"
            "namespace tela::engine {\n"
            "struct BadOps {\n"
            "  std::function<void()> a;\n"
            "  std::function<int(int)> b;\n"
            "  std::function<bool()> c;\n"
            "};\n"
            "struct WrappedNestedOps {\n"
            "  void noop() { int v = 1; (void)v; }\n"
            " public:\n"
            "  std::function<std::optional<int>(int)> first;\n"
            "  std::function<std::vector<int>(int,\n"
            "                                 int)> second;\n"
            "  std::function<void()> third{};\n"
            "};\n"
            "struct TwoCallbacksAndMethodsOk {\n"
            "  std::function<void()> a;\n"
            "  std::function<void()> b;\n"
            "  std::function<int()> make_fn() const;\n"
            "  std::function<int()> make_inline() const { return {}; }\n"
            "  using CallbackAlias = std::function<void()>;\n"
            "};\n"
            "}\n",
            encoding="utf-8",
        )
        (w4_repo / "native" / "src" / "spec" / "bad_ifdef.h").write_text(
            "#pragma once\n"
            "#ifdef TELA_HAS_CUDA\n"
            "int x();\n"
            "#elif defined(TELA_HAS_CUDA)\n"
            "int x2();\n"
            "#endif\n",
            encoding="utf-8",
        )
        (w4_repo / "native" / "src" / "spec" / "bad_ifndef.hpp").write_text(
            "#pragma once\n"
            "#ifndef TELA_HAS_CUDA\n"
            "int z();\n"
            "#endif\n"
            "#if defined( TELA_HAS_CUDA )\n"
            "int z2();\n"
            "#endif\n",
            encoding="utf-8",
        )
        (w4_repo / "native" / "src" / "models" / "common" / "bad_seppia_ifdef.h").write_text(
            "#pragma once\n"
            "#if defined(SEPPIA_HAS_CUDA)\n"
            "int y();\n"
            "#endif\n",
            encoding="utf-8",
        )
        (w4_repo / "native" / "src" / "serve" / "ok_clean.h").write_text("#pragma once\nint ok();\n", encoding="utf-8")
        w4_rep = ss.scan_repo(w4_repo, include_tests=True, check_stale_allowlists=False)
        w4_rc = w4_rep.get("rule_counts", {})
        w4_ok = (
            w4_rc.get("host_split_filename", 0) == 3
            and w4_rc.get("canonical_filename", 0) == 2
            and w4_rc.get("callback_bag_struct", 0) == 2
            and w4_rc.get("cuda_ifdef_in_shared_header", 0) == 5
        )
        print(f"{'PASS' if w4_ok else 'FAIL'} wave4b-anti-slop-ratchets: rules={w4_rc}")
        if not w4_ok:
            failures += 1

        # Verify stale_allowlist catches retired HOST_SPLIT_FILENAME_ALLOWLIST and CALLBACK_BAG_ALLOWLIST entries
        # and merges hits into existing dirty file entries without double-counting dirty_files.
        checks += 1
        stale_repo = base / "wave4b-stale"
        (stale_repo / "native" / "src" / "core").mkdir(parents=True, exist_ok=True)
        (stale_repo / "native" / "src" / "serve").mkdir(parents=True, exist_ok=True)
        (stale_repo / "native" / "src" / "core" / "clean.h").write_text("#pragma once\n", encoding="utf-8")
        (stale_repo / "native" / "src" / "serve" / "protocol.h").write_text(
            "#pragma once\n"
            "#ifdef TELA_HAS_CUDA\n"
            "struct FileReadOps {};\n"
            "#endif\n",
            encoding="utf-8",
        )
        stale_rep = ss.scan_repo(stale_repo, include_tests=True, check_stale_allowlists=True)
        stale_rc = stale_rep.get("rule_counts", {})
        expected_stale = len(ss.HOST_SPLIT_FILENAME_ALLOWLIST) + len(ss.CALLBACK_BAG_ALLOWLIST)
        proto_entries = [
            e
            for files in stale_rep.get("slices", {}).values()
            for e in files
            if e["file"] == "native/src/serve/protocol.h"
        ]
        stale_ok = (
            stale_rc.get("stale_allowlist", 0) == expected_stale
            and len(proto_entries) == 1
            and {h["rule"] for h in proto_entries[0]["hits"]} == {"cuda_ifdef_in_shared_header", "stale_allowlist"}
        )
        print(
            f"{'PASS' if stale_ok else 'FAIL'} wave4b-stale-allowlist-ratchet: "
            f"got={stale_rc.get('stale_allowlist', 0)} expected={expected_stale} proto_entries={len(proto_entries)}"
        )
        if not stale_ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
