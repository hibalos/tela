#!/usr/bin/env python3
"""Cross-platform unit tests for scripts/premerge_gate.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import premerge_gate as pg  # noqa: E402
import release_gate_gpu as rg  # noqa: E402


class PremergeGateTests(unittest.TestCase):
    def test_default_ctest_jobs_capped_at_four(self) -> None:
        with mock.patch.object(pg.os, "cpu_count", return_value=32):
            self.assertEqual(pg._default_ctest_jobs(), 4)
        with mock.patch.object(pg.os, "cpu_count", return_value=2):
            self.assertEqual(pg._default_ctest_jobs(), 2)
        with mock.patch.object(pg.os, "cpu_count", return_value=None):
            self.assertEqual(pg._default_ctest_jobs(), 1)

    def test_detect_spills_baseline_cu128_cu134_and_empty_omission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "scripts").mkdir()
            (root / "scripts" / "spills_baseline.json").write_text(
                json.dumps({"entries": [{"arch": "sm_89"}]}), encoding="utf-8"
            )
            (root / "scripts" / "spills_baseline_cu134.json").write_text(
                json.dumps({"entries": []}), encoding="utf-8"
            )
            b12 = root / "b12"
            b12.mkdir()
            (b12 / "CMakeCache.txt").write_text("CMAKE_CUDA_COMPILER_VERSION:STRING=12.8.93\n", encoding="utf-8")
            b13 = root / "b13"
            b13.mkdir()
            (b13 / "CMakeCache.txt").write_text("CMAKE_CUDA_COMPILER_VERSION:STRING=13.4.0\n", encoding="utf-8")

            with mock.patch.object(pg, "ROOT", root):
                self.assertEqual(pg._detect_spills_baseline(b12, None), "scripts/spills_baseline.json")
                # 0-entry cu134 baseline must be omitted so check_spills.py does not fail-closed on empty entries.
                self.assertIsNone(pg._detect_spills_baseline(b13, None))
                self.assertEqual(pg._detect_spills_baseline(b13, "custom.json"), "custom.json")
                self.assertNotIn("--baseline", pg._spills_cmd(b13, None))
                self.assertIn("--baseline", pg._spills_cmd(b12, None))

            # Non-empty cu134 baseline is selected automatically on CUDA 13.x builds.
            (root / "scripts" / "spills_baseline_cu134.json").write_text(
                json.dumps({"entries": [{"arch": "sm_120"}]}), encoding="utf-8"
            )
            with mock.patch.object(pg, "ROOT", root):
                self.assertEqual(pg._detect_spills_baseline(b13, None), "scripts/spills_baseline_cu134.json")

    def test_step_release_gpu_forwards_args(self) -> None:
        seen: list[list[str]] = []
        with mock.patch.object(pg, "_run", side_effect=lambda cmd, env=None: seen.append(cmd)):
            rc = pg.main(
                [
                    "--step",
                    "release-gpu",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--work-dir",
                    "/tmp/work",
                    "--bin",
                    "/fake/tela",
                    "--tier",
                    "quick",
                    "--compare-baseline",
                    "/tmp/base.json",
                    "--hwm-baseline",
                    "/tmp/hwm.json",
                    "--ledger-dir",
                    "/tmp/ledger",
                    "--guard-cmd",
                    "sfumato-guard gpu",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen), 1)
        cmd = seen[0]
        self.assertEqual(cmd[1], "scripts/release_gate_gpu.py")
        # Validate the forwarded argv directly against release_gate_gpu's real CLI parser!
        parsed = rg.build_parser().parse_args(cmd[2:])
        self.assertEqual(parsed.manifest, Path("/tmp/manifest.json"))
        self.assertEqual(parsed.work_dir, Path("/tmp/work"))
        self.assertEqual(parsed.tela_bin, Path("/fake/tela"))
        self.assertEqual(parsed.tier, "quick")
        self.assertEqual(parsed.compare_baseline, Path("/tmp/base.json"))
        self.assertEqual(parsed.hwm_baseline, Path("/tmp/hwm.json"))
        self.assertEqual(parsed.ledger_dir, Path("/tmp/ledger"))
        self.assertEqual(parsed.guard_cmd, "sfumato-guard gpu")
        self.assertTrue(parsed.dry_run)

    def test_step_release_gpu_windows_release_exe_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            (bdir / "Release").mkdir()
            rel_exe = bdir / "Release" / "tela.exe"
            rel_exe.write_bytes(b"fake")
            seen: list[list[str]] = []
            with mock.patch.object(pg, "_is_windows", return_value=True), mock.patch.object(
                pg, "_run", side_effect=lambda cmd, env=None: seen.append(cmd)
            ):
                rc = pg.main(["--step", "release-gpu", "--build", str(bdir), "--manifest", "/tmp/m.json", "--dry-run"])
            self.assertEqual(rc, 0)
            parsed = rg.build_parser().parse_args(seen[0][2:])
            self.assertEqual(parsed.tela_bin, rel_exe)

    def test_step_abi_requires_all_manifest_libs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            tela_lib = "tela.dll" if pg.os.name == "nt" else "libtela.so"
            w4a4_lib = "tela_w4a4.dll" if pg.os.name == "nt" else "libtela_w4a4.so"
            (bdir / tela_lib).write_bytes(b"fake")
            seen: list[list[str]] = []
            with mock.patch.object(pg, "_run", side_effect=lambda cmd, env=None: seen.append(cmd)):
                with self.assertRaises(SystemExit) as ctx:
                    pg.main(["--step", "abi", "--build", str(bdir)])
                self.assertEqual(ctx.exception.code, 1)
                self.assertEqual(seen, [])

                (bdir / w4a4_lib).write_bytes(b"fake")
                rc = pg.main(["--step", "abi", "--build", str(bdir)])
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), 1)
            self.assertIn("scripts/check_abi.py", seen[0])
            self.assertIn("scripts/abi_exports_tela.txt", seen[0])
            self.assertIn("scripts/abi_exports_w4a4.txt", seen[0])

    def test_ctest_l0_and_step_gpu_route_through_gate_contract_zero_skip_and_fail_closed_dead_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            calls: list[tuple] = []
            with mock.patch.object(
                pg.gate_contract,
                "ctest_zero_skip",
                side_effect=lambda bd, lbl, **kw: calls.append((bd, lbl, kw)),
            ):
                rc = pg.main(["--step", "ctest-l0", "--build", str(bdir), "--filter", "foo"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "l0")
            self.assertEqual(calls[0][2]["filt"], "foo")
            self.assertEqual(calls[0][2]["jobs"], 1)
            self.assertFalse(calls[0][2]["hide_gpu"])

            # On Linux, step_gpu MUST fail closed if CMakeFiles object dirs for check_dead_kernels are missing.
            with mock.patch.object(pg.sys, "platform", "linux"), mock.patch.object(pg, "_run"):
                with self.assertRaises(SystemExit) as ctx:
                    pg.step_gpu(bdir, None, None)
                self.assertEqual(ctx.exception.code, 1)

            # With CMakeFiles/tela-cli.dir present, step_gpu runs spills + dead_kernels + zero-skip l0 + sanitizers.
            (bdir / "CMakeFiles" / "tela-cli.dir").mkdir(parents=True)
            ran: list[list[str]] = []
            l0_calls: list[tuple] = []
            with mock.patch.object(pg.sys, "platform", "linux"), mock.patch.object(
                pg, "_run", side_effect=lambda cmd, env=None: ran.append(cmd)
            ), mock.patch.object(
                pg.gate_contract,
                "ctest_zero_skip",
                side_effect=lambda bd, lbl, **kw: l0_calls.append((bd, lbl, kw)),
            ):
                pg.step_gpu(bdir, "bar", None)
            self.assertTrue(any("check_spills.py" in " ".join(c) for c in ran))
            self.assertTrue(any("check_dead_kernels.py" in " ".join(c) for c in ran))
            self.assertTrue(any("check_cuda_sanitizers.py" in " ".join(c) for c in ran))
            self.assertEqual(len(l0_calls), 1)
            self.assertEqual(l0_calls[0][1], "l0")
            self.assertEqual(l0_calls[0][2]["filt"], "bar")


if __name__ == "__main__":
    unittest.main()
