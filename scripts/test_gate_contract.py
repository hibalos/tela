#!/usr/bin/env python3
"""Unit self-tests for scripts/gate_contract.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402


class GateContractTest(unittest.TestCase):
    def test_verify_ctest_zero_skip_log_pass_and_fail_modes(self) -> None:
        ok_log = (
            "    Start 1: core_math\n"
            "1/2 Test #1: core_math ........................   Passed    0.05 sec\n"
            "    Start 2: core_parse\n"
            "2/2 Test #2: core_parse .......................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok, _ = gc.verify_ctest_zero_skip_log(ok_log, expected=2, repeat=1, label="cpu")
        self.assertTrue(ok)

        skip_log = (
            "1/2 Test #1: core_math ........................***Skipped   0.01 sec\n"
            "2/2 Test #2: core_parse .......................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok_skip, msg_skip = gc.verify_ctest_zero_skip_log(skip_log, expected=2, repeat=1, label="cpu")
        self.assertFalse(ok_skip)
        self.assertIn("skipped=True", msg_skip)

        not_run_log = (
            "1/2 Test #1: core_math ........................   Passed    0.01 sec\n"
            "2/2 Test #2: core_parse .......................***Not Run   0.00 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        self.assertFalse(gc.verify_ctest_zero_skip_log(not_run_log, expected=2, repeat=1, label="cpu")[0])
        self.assertFalse(gc.verify_ctest_zero_skip_log(ok_log, expected=2, repeat=3, label="mt")[0])
        self.assertFalse(gc.verify_ctest_zero_skip_log(ok_log, expected=0, repeat=1, label="cpu")[0])

    def test_verify_sanitizer_output_requires_zero_error_summary(self) -> None:
        st, summary = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 0 errors\n")
        self.assertEqual(st, "PASS")
        self.assertIn("0 errors", summary)

        st_race, _ = gc.verify_sanitizer_output(0, "========= RACECHECK SUMMARY: 0 hazards displayed\n")
        self.assertEqual(st_race, "PASS")

        st_sync, _ = gc.verify_sanitizer_output(0, "========= SYNCCHECK SUMMARY: 0 errors\n")
        self.assertEqual(st_sync, "PASS")

        st_init, _ = gc.verify_sanitizer_output(0, "========= INITCHECK SUMMARY: 0 errors\n")
        self.assertEqual(st_init, "PASS")

        st_missing, msg_missing = gc.verify_sanitizer_output(0, "test passed\n")
        self.assertEqual(st_missing, "FAIL")
        self.assertIn("missing", msg_missing)

        st_nonzero, _ = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 2 errors\n")
        self.assertEqual(st_nonzero, "FAIL")

        st_skip, _ = gc.verify_sanitizer_output(77, "SKIP: no GPU\n", skip_return_code=77)
        self.assertEqual(st_skip, "SKIP")

    def test_evaluate_sanitizer_totals_fail_closed_on_any_skip_or_zero_pass(self) -> None:
        self.assertTrue(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=1, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=0, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=1))

    def test_ctest_zero_skip_normalizes_relative_lsan_suppressions_and_fails_on_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            supp_rel = Path("scripts") / "lsan.supp"
            supp_abs = root / supp_rel
            supp_abs.parent.mkdir(parents=True, exist_ok=True)
            supp_abs.write_text("leak:test\n", encoding="utf-8")

            captured_env: dict[str, str] = {}

            class _FakeProc:
                def __init__(self, lines: list[str], rc: int = 0) -> None:
                    self.stdout = iter(lines)
                    self._rc = rc

                def wait(self) -> int:
                    return self._rc

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0, stdout="Total Tests: 1\n", stderr="")

            def fake_popen(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return _FakeProc([
                    "1/1 Test #1: core_math ........................   Passed    0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.dict(
                os.environ,
                {"LSAN_OPTIONS": f"detect_leaks=1:suppressions={supp_rel.as_posix()}:print_suppressions=0"},
                clear=False,
            ), mock.patch.object(gc.subprocess, "run", side_effect=fake_run), mock.patch.object(
                gc.subprocess, "Popen", side_effect=fake_popen
            ):
                gc.ctest_zero_skip(build_dir, "cpu", hide_gpu=True, jobs=1, cwd=root)

            self.assertEqual(
                captured_env.get("LSAN_OPTIONS"),
                f"detect_leaks=1:suppressions={supp_abs.resolve()}:print_suppressions=0",
            )
            self.assertEqual(captured_env.get("CUDA_VISIBLE_DEVICES"), "")

            def fake_popen_skip(cmd, **kwargs):
                return _FakeProc([
                    "1/1 Test #1: l0_sm120 .........................***Skipped   0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.object(gc.subprocess, "run", side_effect=fake_run), mock.patch.object(
                gc.subprocess, "Popen", side_effect=fake_popen_skip
            ):
                with self.assertRaises(SystemExit) as ctx:
                    gc.ctest_zero_skip(build_dir, "l0", hide_gpu=False, jobs=1, cwd=root)
                self.assertEqual(ctx.exception.code, 1)

    def test_scan_public_headers_passes_repo_and_catches_abi_traps(self) -> None:
        self.assertEqual(gc.scan_public_headers(gc.ROOT / "native" / "include" / "tela"), [])

        with tempfile.TemporaryDirectory() as td:
            inc = Path(td)
            (inc / "good.h").write_text(
                "#pragma once\n"
                "namespace tela {\n"
                "enum class Mode : uint8_t { fast, safe };\n"
                "struct Plain {\n"
                "    int x = (std::min)(1, 2);\n"
                "    int y = (std::max)(3, 4);\n"
                "};\n"
                "#if defined(TELA_HAS_CUDA)\n"
                "void launch_free_fn();\n"
                "#endif\n"
                "}  // namespace tela\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.scan_public_headers(inc), [])

            cases = [
                ("unparen_min.h", "int f(int a, int b) { return std::min(a, b); }\n", "unparenthesized min/max"),
                ("unparen_max.h", "int f(int a, int b) { return std::max(a, b); }\n", "unparenthesized min/max"),
                ("cuda_inc.h", "#include <cuda_runtime.h>\n", "must not include CUDA headers"),
                ("sm120_odr.h", "#ifdef TELA_HAS_SM120A\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cudart_odr.h", "#if CUDART_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cuda_ver_odr.h", "#if CUDA_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("enable_cuda_odr.h", "#ifdef TELA_ENABLE_CUDA\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("static_crt_odr.h", "#ifdef TELA_STATIC_CRT\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                (
                    "mutex_ctor_odr.h",
                    "#ifdef _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR\ninline bool f() { return true; }\n#endif\n",
                    "ODR skew",
                ),
                (
                    "struct_cuda_field.h",
                    "struct Bad {\n"
                    "    int a = 0;\n"
                    "#if defined(TELA_HAS_CUDA)\n"
                    "    void* dev = nullptr;\n"
                    "#endif\n"
                    "};\n",
                    "inside struct/class body",
                ),
            ]
            for fname, body, expected_substr in cases:
                sub = Path(td) / fname.replace(".", "_")
                sub.mkdir()
                (sub / fname).write_text(body, encoding="utf-8")
                errs = gc.scan_public_headers(sub)
                self.assertTrue(
                    any(expected_substr in e for e in errs),
                    f"expected {expected_substr!r} in errors for {fname}, got {errs}",
                )

    def test_verify_sdk_config_crt_guard_and_receipt_validators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "TelaConfig.cmake"
            cfg.write_text(
                'set(TELA_STATIC_CRT "OFF")\n'
                'set(TELA_SDK_MSVC_CRT "MD")\n'
                "if(MSVC AND DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)\n"
                '  message(FATAL_ERROR "LNK2038")\n'
                "endif()\n"
                "foreach(_v IN ITEMS CMAKE_CXX_FLAGS)\n"
                "endforeach()\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.verify_sdk_config_crt_guard(cfg), [])

            cfg.write_text(
                'set(TELA_STATIC_CRT "ON")\n'
                'set(TELA_SDK_MSVC_CRT "MD")\n'
                "CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_CXX_FLAGS FATAL_ERROR LNK2038\n",
                encoding="utf-8",
            )
            self.assertTrue(any("TELA_STATIC_CRT=ON" in e for e in gc.verify_sdk_config_crt_guard(cfg)))

            m_path = Path(td) / "matrix.json"
            m_path.write_text(
                json.dumps({"status": "PASS", "missing_cells": 0, "missing_binaries": [], "invalid_entries": 0, "total_entries": 5}),
                encoding="utf-8",
            )
            self.assertTrue(gc.validate_matrix_receipt(m_path)[0])

            p_doc = {
                "status": "PASS",
                "killed_by_old": 3,
                "killed_by_new": 3,
                "uncovered_by_new": [],
                "covered_branches_old": 10,
                "covered_branches_new": 10,
                "equiv_ok_before": 0,
                "equiv_ok_after": 0,
                "protected_ifdef_dropped": [],
            }
            p_doc["receipt_sha256"] = gc.compute_receipt_sha256(p_doc)
            p_path = Path(td) / "purge.json"
            p_path.write_text(json.dumps(p_doc), encoding="utf-8")
            self.assertTrue(gc.validate_purge_receipt(p_path)[0])

            p_doc["killed_by_new"] = 999
            p_path.write_text(json.dumps(p_doc), encoding="utf-8")
            self.assertFalse(gc.validate_purge_receipt(p_path)[0])


if __name__ == "__main__":
    unittest.main()
