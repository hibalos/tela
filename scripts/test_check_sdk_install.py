#!/usr/bin/env python3
"""Unit self-tests for scripts/check_sdk_install.py and public SDK header/CRT guards."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import check_sdk_install as mod  # noqa: E402
import gate_contract as gc  # noqa: E402


class CheckSdkInstallTest(unittest.TestCase):
    def test_repo_public_headers_pass_scan(self) -> None:
        self.assertEqual(gc.scan_public_headers(gc.ROOT / "native" / "include" / "tela"), [])

    def test_verify_build_cache_crt_rejects_mt_builds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            (bdir / "CMakeCache.txt").write_text(
                "CMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreadedDLL\n"
                "CMAKE_CXX_FLAGS_RELEASE:STRING=/MD /O2\n"
                "TELA_STATIC_CRT:BOOL=OFF\n",
                encoding="utf-8",
            )
            self.assertEqual(mod.verify_build_cache_crt(bdir), [])

            (bdir / "CMakeCache.txt").write_text(
                "CMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded\n",
                encoding="utf-8",
            )
            errs_rt = mod.verify_build_cache_crt(bdir)
            self.assertTrue(any("MultiThreaded" in e for e in errs_rt), errs_rt)

            (bdir / "CMakeCache.txt").write_text(
                "CMAKE_CXX_FLAGS_RELEASE:STRING=/MT /O2\n",
                encoding="utf-8",
            )
            errs_fl = mod.verify_build_cache_crt(bdir)
            self.assertTrue(any("/MT" in e for e in errs_fl), errs_fl)

            (bdir / "CMakeCache.txt").write_text("TELA_STATIC_CRT:BOOL=ON\n", encoding="utf-8")
            errs_opt = mod.verify_build_cache_crt(bdir)
            self.assertTrue(any("TELA_STATIC_CRT=ON" in e for e in errs_opt), errs_opt)

    def test_generated_consumer_sources_include_nominmax_and_we4062(self) -> None:
        cm = mod.consumer_cmake()
        self.assertIn("nominmax_abi.cpp", cm)
        self.assertIn("/we4062", cm)
        self.assertIn("-Werror=switch", cm)
        self.assertNotIn("find_package(Tela", cm)
        cm_pkg = mod.consumer_cmake(use_find_package=True)
        self.assertIn("find_package(Tela REQUIRED)", cm_pkg)
        nom = mod.build_nominmax_cpp(["engine.h", "w4a4_c.h"])
        self.assertIn("#undef NOMINMAX", nom)
        self.assertIn("#include <windows.h>", nom)
        self.assertIn('#include "tela/engine.h"', nom)
        self.assertIn('#include "tela/w4a4_c.h"', nom)
        cxx = mod.build_consumer_cpp(["engine.h", "w4a4_c.h"])
        self.assertIn("verify_nominmax_abi()", cxx)

    def test_check_windows_mt_rejection_enforces_lnk2038_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok_reject = subprocess.CompletedProcess(["cmake"], 1, stdout="", stderr="FATAL_ERROR: LNK2038 CRT mismatch\n")
            with mock.patch.object(mod.subprocess, "run", return_value=ok_reject):
                mod.check_windows_mt_rejection(root, root / "prefix", root / "src")
            mt_cmake = (root / "consumer_mt_reject_src" / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn("find_package(Tela REQUIRED)", mt_cmake)

            bad_accept = subprocess.CompletedProcess(["cmake"], 0, stdout="Configuring done\n", stderr="")
            with mock.patch.object(mod.subprocess, "run", return_value=bad_accept):
                with self.assertRaises(RuntimeError):
                    mod.check_windows_mt_rejection(root, root / "prefix", root / "src")

    def test_verify_sdk_config_crt_guard_rejects_broken_configs(self) -> None:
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
                'set(TELA_STATIC_CRT "@TELA_STATIC_CRT@")\n'
                'set(TELA_SDK_MSVC_CRT "MD")\n'
                "CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_CXX_FLAGS FATAL_ERROR LNK2038\n",
                encoding="utf-8",
            )
            self.assertTrue(any('TELA_STATIC_CRT "OFF"' in e for e in gc.verify_sdk_config_crt_guard(cfg)))

            cfg.write_text('set(TELA_STATIC_CRT "OFF")\n', encoding="utf-8")
            self.assertGreaterEqual(len(gc.verify_sdk_config_crt_guard(cfg)), 5)


if __name__ == "__main__":
    unittest.main()
