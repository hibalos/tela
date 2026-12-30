#!/usr/bin/env python3
"""Self-tests for scripts/check_refactor_parity.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import copy
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TOOL = SCRIPTS_DIR / "check_refactor_parity.py"
sys.path.insert(0, str(SCRIPTS_DIR))
import check_refactor_parity as rp  # noqa: E402


def _write_stub(work: Path, name: str, stdout_lines: tuple[str, ...]) -> str:
    if os.name == "nt":
        p = work / f"{name}.cmd"
        body = ["@echo off"] + [f"echo {line}" for line in stdout_lines] + ["exit /b 0"]
        p.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(p)
    p = work / f"{name}.sh"
    body = ["#!/bin/sh"]
    if stdout_lines:
        body.append("printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in stdout_lines))
    body.append("exit 0")
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def _write_cuobjdump_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...]) -> str:
    if os.name == "nt":
        p = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {ln}" for ln in res] + ["  exit /b 0", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {ln}" for ln in sass] + ["  exit /b 0", ")", "exit /b 1"]
        p.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(p)
    p = work / f"{name}.sh"
    body = [
        "#!/bin/sh",
        'case "$1" in',
        "--dump-resource-usage)",
        "  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in res),
        "  exit 0 ;;",
        "--dump-sass)",
        "  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in sass),
        "  exit 0 ;;",
        "esac",
        "exit 1",
    ]
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_windows_paths_and_flag_extraction() -> None:
    win_repo = Path(r"C:\My Work\tela")
    assert rp.to_repo_rel(r"C:\My Work\tela\native\src\models\common\sampler.cpp", win_repo) == (
        "native/src/models/common/sampler.cpp"
    )
    assert rp.to_repo_rel(r"..\native\src\models\common\vram.cpp", win_repo, r"C:\My Work\tela\build") == (
        "native/src/models/common/vram.cpp"
    )
    assert rp.to_repo_rel(r"native\src\models\seedvr2\dit.cpp", win_repo) == "native/src/models/seedvr2/dit.cpp"

    win_cmd = (
        r'"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" '
        r'-O3 -Xcompiler="/O2 /arch:AVX512 /fp:fast" -Xptxas=-maxrregcount=64 '
        r'-gencode arch=compute_120a,code=sm_120a '
        r'"-DTELA_CORPUS=\"C:\Program Files\tela\native\tests\"" '
        r'-DTELA_HAS_CUDA=1 "-IC:\Program Files\foo\\" -c "C:\My Work\tela\native\src\a.cu"'
    )
    win_toks = rp._tokenize_command({"command": win_cmd})
    assert win_toks[0] == r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe", win_toks
    assert r"-IC:\Program Files\foo\\" not in win_toks and r"-IC:\Program Files\foo\ " not in win_toks
    assert r"-IC:\Program Files\foo" + "\\" in win_toks, win_toks
    win_flags = rp.extract_critical_flags(win_toks)
    assert win_flags == [
        "--generate-code=arch=compute_120a,code=sm_120a",
        "-DTELA_HAS_CUDA=1",
        "-O3",
        "-maxrregcount=64",
        "/O2",
        "/arch:AVX512",
        "/fp:fast",
    ], f"got {win_flags}"

    arg_toks = rp._tokenize_command({
        "arguments": [
            r"C:\MSVC\cl.exe", "/O2", "/arch:AVX512", "/fp:fast",
            "/DTELA_HAS_CUDA=1", r'/DTELA_CORPUS_DIR="C:\Program Files\corpus"',
            "/I", r"C:\My Work\tela\native\src",
        ],
        "command": "ignored when arguments present",
    })
    assert rp.extract_critical_flags(arg_toks) == ["/DTELA_HAS_CUDA=1", "/O2", "/arch:AVX512", "/fp:fast"]

    nvcc_posix = rp.extract_critical_flags(rp._tokenize_command({
        "command": (
            '/usr/local/cuda/bin/nvcc -O3 -DNDEBUG -DTELA_HAS_CUDA=1 '
            '-DTELA_FUZZ_CORPUS_DIR="/home/u/repo/native/tests/fuzz" '
            '-Xcompiler=-fno-fast-math,-ffp-contract=off '
            '-Xcompiler "-mavx512f -mfma" '
            '"--generate-code=arch=compute_89,code=[compute_89,sm_89]" '
            '--use_fast_math -maxrregcount 64 -MD -MF foo.d'
        ),
    }))
    assert nvcc_posix == [
        "--generate-code=arch=compute_89,code=[compute_89,sm_89]",
        "--use_fast_math",
        "-DNDEBUG",
        "-DTELA_HAS_CUDA=1",
        "-O3",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-mavx512f",
        "-maxrregcount=64",
        "-mfma",
    ], f"got {nvcc_posix}"


def test_source_markers_ignore_comments_strings_and_include_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_markers_") as td:
        root = Path(td)
        h = root / "native" / "src" / "models" / "demo" / "demo.h"
        c = root / "native" / "src" / "models" / "demo" / "demo.cpp"
        h.parent.mkdir(parents=True, exist_ok=True)
        h.write_text(
            "#ifndef TELA_DEMO_H\n"
            "#define TELA_DEMO_H\n"
            "// perf::state().note(\"commented_out\");\n"
            "/* register_family(); TELA_NVTX_RANGE(\"ignored\"); perf::Range r(\"x\"); */\n"
            "void register_family();\n"
            "#ifdef TELA_HAS_CUDA\n"
            "void launch();\n"
            "#endif\n"
            "#endif\n",
            encoding="utf-8",
        )
        c.write_text(
            "#include \"demo.h\"\n"
            "void launch() {\n"
            "  perf::state().note(\"fallback\", \"http://example.com\");\n"
            "  perf::state().note_engine(\"engine_fb\", \"perf::state().note(\");\n"
            "  perf::Range r(\"step\");\n"
            "  nvtxRangePushA(\"step2\");\n"
            "  const char* msg = \"models::register_factory: bad\";\n"
            "  (void)msg;\n"
            "}\n"
            "void register_family() { register_factory(Family::demo, &open); }\n",
            encoding="utf-8",
        )
        m = rp.collect_source_markers(root, ["native/src/models"])
        assert m["perf_note"] == 2, m
        assert m["perf_note_tags"] == ["engine_fb", "fallback"], m
        assert m["nvtx"] == 2, m
        assert m["register_model"] == 3, m
        assert m["ifdef_guard"] == 1, m
        assert m["files_scanned"] == 2, m
        assert m["total_code_lines"] > 0, m


def test_cuda_kernels_overloads_and_anon_ns_normalization() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_krn_") as td:
        work = Path(td)
        b1 = work / "b1"
        b2 = work / "b2"
        (b1 / "CMakeFiles" / "tela_kernels.dir").mkdir(parents=True)
        (b2 / "CMakeFiles" / "tela_kernels.dir").mkdir(parents=True)
        (b1 / "CMakeFiles" / "tela_kernels.dir" / "old.cu.o").write_bytes(b"obj")
        (b2 / "CMakeFiles" / "tela_kernels.dir" / "moved.cu.o").write_bytes(b"obj")

        m_f1 = "_ZN4tela38_GLOBAL__N__11111111_6_old_cu_aaaaaaaa3krnEPf"
        m_i1 = "_ZN4tela38_GLOBAL__N__11111111_6_old_cu_aaaaaaaa3krnEPi"
        m_f2 = "_ZN4tela40_GLOBAL__N__22222222_8_moved_cu_bbbbbbbb3krnEPf"
        m_i2 = "_ZN4tela40_GLOBAL__N__22222222_8_moved_cu_bbbbbbbb3krnEPi"

        c1 = _write_cuobjdump_stub(
            work, "cuobj1",
            res=(
                "arch = sm_89",
                f"Function {m_f1}:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
                f"Function {m_i1}:", "  REG:48 STACK:0 SHARED:0 LOCAL:0",
            ),
            sass=("arch = sm_89", f"Function : {m_f1}", f"Function : {m_i1}"),
        )
        c2 = _write_cuobjdump_stub(
            work, "cuobj2",
            res=(
                "arch = sm_89",
                f"Function {m_f2}:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
                f"Function {m_i2}:", "  REG:48 STACK:0 SHARED:0 LOCAL:0",
            ),
            sass=("arch = sm_89", f"Function : {m_f2}", f"Function : {m_i2}"),
        )
        k1 = rp.collect_cuda_kernels(b1, False, c1, 2)
        k2 = rp.collect_cuda_kernels(b2, False, c2, 2)
        assert k1 is not None and k2 is not None
        assert len(k1) == 2 and k1 == k2, (k1, k2)


def test_end_to_end_snapshot_and_compare_cases() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_e2e_") as td:
        work = Path(td)
        repo = work / "repo"
        build = work / "build"
        (repo / "native" / "src" / "models" / "common").mkdir(parents=True)
        (build / "CMakeFiles" / "tela_common.dir").mkdir(parents=True)
        (build / "CMakeFiles" / "test_dummy.dir").mkdir(parents=True)

        (repo / "native" / "src" / "models" / "common" / "sampler.cpp").write_text(
            "void run() { perf::state().note(\"a\", \"b\"); }\nvoid register_family() {}\n",
            encoding="utf-8",
        )
        (repo / "native" / "src" / "models" / "common" / "vram.cpp").write_text(
            "void step() { nvtxRangePushA(\"vr\"); }\n",
            encoding="utf-8",
        )
        (build / "CMakeFiles" / "tela_common.dir" / "k.cu.o").write_bytes(b"obj")
        (build / "CMakeFiles" / "test_dummy.dir" / "ignored_test.cu.o").write_bytes(b"obj")
        (build / "CTestTestfile.cmake").write_text("# stub\n", encoding="utf-8")
        (build / "tela").write_bytes(b"bin")

        cc = [
            {
                "directory": str(build),
                "file": str(repo / "native" / "src" / "models" / "common" / "sampler.cpp"),
                "command": (
                    "/usr/bin/c++ -O3 -DNDEBUG -mavx512f -mavx512bw -mfma -c "
                    + str(repo / "native" / "src" / "models" / "common" / "sampler.cpp")
                ),
            },
            {
                "directory": str(build),
                "file": str(repo / "native" / "src" / "models" / "common" / "vram.cpp"),
                "command": (
                    "/usr/bin/c++ -O3 -DNDEBUG -DTELA_HAS_CUDA=1 -c "
                    + str(repo / "native" / "src" / "models" / "common" / "vram.cpp")
                ),
            },
        ]
        (build / "compile_commands.json").write_text(json.dumps(cc), encoding="utf-8")

        cuobj = _write_cuobjdump_stub(
            work,
            "cuobjdump",
            res=("arch = sm_89", "Function _Z7hot_krnPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0"),
            sass=("arch = sm_89", "Function : _Z7hot_krnPf", "  /*0000*/ MOV R1, R2 ;"),
        )
        ctest = _write_stub(
            work,
            "ctest",
            ("Test project /build", "  Test #1: core_math", "  Test #2: seedvr2_probe", "Total Tests: 2"),
        )
        nm = _write_stub(
            work,
            "nm",
            (
                "0000000000001000 T tela::engine::detail::builtin_families()",
                "0000000000001010 T tela::models::(anonymous namespace)::local_fn()",
                "0000000000001020 t tela::models::internal_static()",
            ),
        )

        before_json = work / "before.json"
        snap = _run_cli([
            "snapshot", "--repo", str(repo), "--build", str(build), "--out", str(before_json),
            "--cuobjdump", cuobj, "--ctest", ctest, "--nm", nm,
        ])
        assert snap.returncode == 0, f"snapshot failed:\n{snap.stdout}\n{snap.stderr}"
        before = json.loads(before_json.read_text(encoding="utf-8"))
        assert before["ctest_tests"] == ["core_math", "seedvr2_probe"], before["ctest_tests"]
        assert before["exported_symbols"]["tela_T"] == ["tela::engine::detail::builtin_families()"]
        assert len(before["cuda_kernels"]) == 1

        after_split = copy.deepcopy(before)
        s_fl = after_split["compile_flags"].pop("native/src/models/common/sampler.cpp")
        v_fl = after_split["compile_flags"].pop("native/src/models/common/vram.cpp")
        after_split["compile_flags"]["native/src/models/common/sampler/core.cpp"] = s_fl
        after_split["compile_flags"]["native/src/models/common/vram/budget.cpp"] = v_fl
        after_split["compile_flags"]["native/src/models/common/vram/pick.cpp"] = v_fl
        after_split["ctest_tests"].append("models_new_unit")
        after_split_json = work / "after_split.json"
        after_split_json.write_text(json.dumps(after_split), encoding="utf-8")

        cmp_ok = _run_cli([
            "compare", "--before", str(before_json), "--after", str(after_split_json),
            "--rename-map", r"native\src\models\common\sampler.cpp=native\src\models\common\sampler\core.cpp",
            "--rename-map", "native/src/models/common/vram.cpp=native/src/models/common/vram/budget.cpp,native/src/models/common/vram/pick.cpp",
        ])
        assert cmp_ok.returncode == 0, f"expected PASS:\n{cmp_ok.stdout}\n{cmp_ok.stderr}"
        assert "(+1 new)" in cmp_ok.stdout, cmp_ok.stdout

        bad_simd = copy.deepcopy(after_split)
        bad_simd["compile_flags"]["native/src/models/common/sampler/core.cpp"] = [
            f for f in s_fl if f != "-mavx512f"
        ]
        bad_simd_json = work / "bad_simd.json"
        bad_simd_json.write_text(json.dumps(bad_simd), encoding="utf-8")
        cmp_simd = _run_cli([
            "compare", "--before", str(before_json), "--after", str(bad_simd_json),
            "--rename-map", "native/src/models/common/sampler.cpp=native/src/models/common/sampler/core.cpp",
            "--rename-map", "native/src/models/common/vram.cpp=native/src/models/common/vram/budget.cpp,native/src/models/common/vram/pick.cpp",
        ])
        assert cmp_simd.returncode == 1, cmp_simd.stdout
        assert "sampler/core.cpp" in cmp_simd.stdout and "-mavx512f" in cmp_simd.stdout, cmp_simd.stdout

        bad_missing_k = copy.deepcopy(before)
        bad_missing_k["cuda_kernels"] = {}
        ok, rep = rp.compare_snapshots(before, bad_missing_k, {})
        assert not ok and any("missing kernel" in ln for ln in rep), rep

        reg_k = copy.deepcopy(before)
        kname = next(iter(reg_k["cuda_kernels"]))
        reg_k["cuda_kernels"][kname]["regs"] += 4
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=False)
        assert not ok and any("regs 40->44" in ln for ln in rep), rep
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=True)
        assert ok, rep
        reg_k["cuda_kernels"][kname]["stl"] = 2
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=True)
        assert not ok and any("stl 0->2" in ln for ln in rep), rep

        bad_ctest = copy.deepcopy(before)
        bad_ctest["ctest_tests"] = ["core_math"]
        ok, rep = rp.compare_snapshots(before, bad_ctest, {})
        assert not ok and any("seedvr2_probe" in ln for ln in rep), rep

        bad_mark = copy.deepcopy(before)
        bad_mark["source_markers"]["perf_note"] = 0
        bad_mark["source_markers"]["register_model"] = 0
        ok, rep = rp.compare_snapshots(before, bad_mark, {})
        assert not ok and any("perf_note" in ln for ln in rep) and any("register_model" in ln for ln in rep), rep

        bad_sym = copy.deepcopy(before)
        bad_sym["exported_symbols"]["tela_T"] = []
        ok_nonstrict, _ = rp.compare_snapshots(before, bad_sym, {}, strict_symbols=False)
        ok_strict, rep_strict = rp.compare_snapshots(before, bad_sym, {}, strict_symbols=True)
        assert ok_nonstrict and not ok_strict and any("builtin_families" in ln for ln in rep_strict), rep_strict

        for field in ("compile_flags", "cuda_kernels", "ctest_tests", "source_markers"):
            dropped = copy.deepcopy(before)
            dropped[field] = None
            ok_d, rep_d = rp.compare_snapshots(before, dropped, {})
            assert not ok_d, f"{field}=None must fail: {rep_d}"
            omitted = copy.deepcopy(before)
            omitted.pop(field, None)
            ok_o, rep_o = rp.compare_snapshots(before, omitted, {})
            assert not ok_o, f"omitted {field} must fail: {rep_o}"

        dropped_sym = copy.deepcopy(before)
        dropped_sym["exported_symbols"] = None
        ok_ds_ns, _ = rp.compare_snapshots(before, dropped_sym, {}, strict_symbols=False)
        ok_ds_s, _ = rp.compare_snapshots(before, dropped_sym, {}, strict_symbols=True)
        assert ok_ds_ns and not ok_ds_s

        zero_before = {"source_markers": {"perf_note": 0, "nvtx": 0, "register_model": 0, "files_scanned": 5}}
        zero_after = {"source_markers": {"perf_note": 0, "nvtx": 0, "register_model": 0, "files_scanned": 0}}
        ok_z, rep_z = rp.compare_snapshots(zero_before, zero_after, {})
        assert not ok_z and any("scanned 0" in ln for ln in rep_z), rep_z

        ok_empty, rep_empty = rp.compare_snapshots({}, {}, {})
        assert not ok_empty and any("no checkable" in ln for ln in rep_empty), rep_empty

        # Conserved CTest labels + TIMEOUT + RESOURCE_LOCK
        lbl_before = {
            "ctest_tests": ["t_cpu", "t_gpu"],
            "ctest_labels": {"t_cpu": ["cpu", "mt"], "t_gpu": ["l0", "sanitizer_kernel"]},
            "ctest_properties": {
                "t_cpu": {"labels": ["cpu", "mt"], "timeout": 60.0, "resource_lock": []},
                "t_gpu": {"labels": ["l0", "sanitizer_kernel"], "timeout": 120.0, "resource_lock": ["gpu"]},
            },
        }
        ok_lbl, rep_lbl = rp.compare_snapshots(lbl_before, copy.deepcopy(lbl_before), {})
        assert ok_lbl, rep_lbl

        drop_mt = copy.deepcopy(lbl_before)
        drop_mt["ctest_labels"]["t_cpu"] = ["cpu"]
        ok_mt, rep_mt = rp.compare_snapshots(lbl_before, drop_mt, {})
        assert not ok_mt and any("mt" in ln for ln in rep_mt), rep_mt

        drop_lock = copy.deepcopy(lbl_before)
        drop_lock["ctest_properties"]["t_gpu"]["resource_lock"] = []
        ok_lk, rep_lk = rp.compare_snapshots(lbl_before, drop_lock, {})
        assert not ok_lk and any("RESOURCE_LOCK" in ln for ln in rep_lk), rep_lk

        shrink_to = copy.deepcopy(lbl_before)
        shrink_to["ctest_properties"]["t_gpu"]["timeout"] = 30.0
        ok_to, rep_to = rp.compare_snapshots(lbl_before, shrink_to, {})
        assert not ok_to and any("TIMEOUT" in ln for ln in rep_to), rep_to


def test_test_and_prod_consolidation_modes() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_consol_") as td:
        work = Path(td)
        good_matrix = work / "matrix.json"
        good_matrix.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "missing_cells": 0,
                    "missing_binaries": [],
                    "invalid_entries": 0,
                    "total_entries": 42,
                }
            ),
            encoding="utf-8",
        )
        good_purge = work / "purge.json"
        good_purge.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "killed_by_old": 5,
                    "killed_by_new": 5,
                    "uncovered_by_new": [],
                    "covered_branches_old": 12,
                    "covered_branches_new": 12,
                    "equiv_ok_before": 0,
                    "equiv_ok_after": 0,
                    "protected_ifdef_dropped": [],
                }
            ),
            encoding="utf-8",
        )
        bad_purge = work / "bad_purge.json"
        bad_purge.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "killed_by_old": 0,
                    "killed_by_new": 0,
                    "uncovered_by_new": [],
                    "covered_branches_old": 10,
                    "covered_branches_new": 10,
                }
            ),
            encoding="utf-8",
        )

        before = {
            "compile_flags": {
                "native/src/engine/fake.cpp": ["-O3"],
                "native/src/models/h3/a.cpp": ["-O3"],
                "native/src/models/ideogram4/a.cpp": ["-O3"],
                "native/tests/l0/old_clone.cpp": ["-O3", "-fno-fast-math", "-ffp-contract=off"],
                "native/tests/l0/surviving.cpp": ["-O3", "-fno-fast-math", "-ffp-contract=off"],
            },
            "cuda_kernels": {
                "sm_89::keep_kernel": {"regs": 40, "stack": 0, "local": 0, "stl": 0, "ldl": 0},
                "sm_89::dead_kernel": {"regs": 32, "stack": 0, "local": 0, "stl": 0, "ldl": 0},
            },
            "ctest_tests": ["cpu_a", "cpu_b", "l0_old", "l0_surviving", "l0_life"],
            "ctest_labels": {
                "cpu_a": ["cpu", "mt"],
                "cpu_b": ["cpu"],
                "l0_old": ["l0", "sanitizer_kernel"],
                "l0_surviving": ["l0", "sanitizer_kernel"],
                "l0_life": ["l0", "sanitizer_lifecycle"],
            },
            "source_markers": {
                "perf_note": 4,
                "nvtx": 2,
                "register_model": 6,
                "files_scanned": 10,
                "perf_note_tags": ["qkv_chunk_fallback", "unpinned_host"],
            },
        }

        # 1. --allow-test-consolidation fails without receipts
        after_tc = copy.deepcopy(before)
        after_tc["compile_flags"].pop("native/tests/l0/old_clone.cpp")
        after_tc["ctest_tests"] = ["cpu_a", "l0_surviving", "l0_life"]
        after_tc["ctest_labels"] = {
            "cpu_a": ["cpu", "mt"],
            "l0_surviving": ["l0", "sanitizer_kernel"],
            "l0_life": ["l0", "sanitizer_lifecycle"],
        }
        ok, rep = rp.compare_snapshots(before, after_tc, {}, allow_test_consolidation=True)
        assert not ok and any("--matrix-receipt" in ln for ln in rep), rep

        # Fails with vacuous purge receipt
        ok, rep = rp.compare_snapshots(
            before, after_tc, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=bad_purge
        )
        assert not ok and any("invalid purge receipt" in ln for ln in rep), rep

        # Passes with both valid receipts
        ok, rep = rp.compare_snapshots(
            before, after_tc, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert ok, rep

        # Fails if conserved label class (sanitizer_lifecycle) is emptied
        emptied_lbl = copy.deepcopy(after_tc)
        emptied_lbl["ctest_labels"].pop("l0_life")
        ok, rep = rp.compare_snapshots(
            before, emptied_lbl, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert not ok and any("sanitizer_lifecycle" in ln for ln in rep), rep

        # Fails if surviving L0 test drops -fno-fast-math / -ffp-contract=off
        bad_fp = copy.deepcopy(after_tc)
        bad_fp["compile_flags"]["native/tests/l0/surviving.cpp"] = ["-O3"]
        ok, rep = rp.compare_snapshots(
            before, bad_fp, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert not ok and any("-fno-fast-math" in ln for ln in rep), rep

        # 2. --allow-prod-consolidation with --deleted-tu, --deleted-kernel, N:1 --rename-map, unique perf_note_tags
        after_pc = copy.deepcopy(before)
        after_pc["compile_flags"].pop("native/src/engine/fake.cpp")
        after_pc["compile_flags"].pop("native/src/models/h3/a.cpp")
        after_pc["compile_flags"].pop("native/src/models/ideogram4/a.cpp")
        after_pc["compile_flags"]["native/src/models/common/a.cpp"] = ["-O3"]
        after_pc["cuda_kernels"].pop("sm_89::dead_kernel")
        after_pc["source_markers"]["perf_note"] = 2
        after_pc["source_markers"]["perf_note_tags"] = ["qkv_chunk_fallback", "unpinned_host"]
        rmap = {
            "native/src/models/h3/a.cpp": ["native/src/models/common/a.cpp"],
            "native/src/models/ideogram4/a.cpp": ["native/src/models/common/a.cpp"],
        }
        # --deleted-kernel requires --matrix-receipt
        ok, rep = rp.compare_snapshots(
            before,
            after_pc,
            rmap,
            allow_prod_consolidation=True,
            deleted_tus={"native/src/engine/fake.cpp"},
            deleted_kernels={"dead_kernel"},
        )
        assert not ok and any("--deleted-kernel requires --matrix-receipt" in ln for ln in rep), rep

        ok, rep = rp.compare_snapshots(
            before,
            after_pc,
            rmap,
            allow_prod_consolidation=True,
            matrix_receipt=good_matrix,
            deleted_tus={"native/src/engine/fake.cpp"},
            deleted_kernels={"dead_kernel"},
        )
        assert ok, rep

        # Fails if a unique perf_note tag disappears
        drop_tag = copy.deepcopy(after_pc)
        drop_tag["source_markers"]["perf_note_tags"] = ["unpinned_host"]
        ok, rep = rp.compare_snapshots(
            before,
            drop_tag,
            rmap,
            allow_prod_consolidation=True,
            matrix_receipt=good_matrix,
            deleted_tus={"native/src/engine/fake.cpp"},
            deleted_kernels={"dead_kernel"},
        )
        assert not ok and any("qkv_chunk_fallback" in ln for ln in rep), rep

        # Fails if register_model drops
        drop_reg = copy.deepcopy(after_pc)
        drop_reg["source_markers"]["register_model"] = 5
        ok, rep = rp.compare_snapshots(
            before,
            drop_reg,
            rmap,
            allow_prod_consolidation=True,
            matrix_receipt=good_matrix,
            deleted_tus={"native/src/engine/fake.cpp"},
            deleted_kernels={"dead_kernel"},
        )
        assert not ok and any("register_model" in ln for ln in rep), rep


def main() -> int:
    test_windows_paths_and_flag_extraction()
    test_source_markers_ignore_comments_strings_and_include_guards()
    test_cuda_kernels_overloads_and_anon_ns_normalization()
    test_end_to_end_snapshot_and_compare_cases()
    test_test_and_prod_consolidation_modes()
    print("PASS test_check_refactor_parity (5/5 suites)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
