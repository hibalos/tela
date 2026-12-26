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
        try:
            ss.SLOP_FILENAME_ALLOWLIST = frozenset({"src/models/common/ghost_helpers.h"})
            report = ss.scan_repo(repo, check_stale_allowlists=True)
        finally:
            ss.SLOP_FILENAME_ALLOWLIST = orig_allow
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

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
