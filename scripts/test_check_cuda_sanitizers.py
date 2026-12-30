#!/usr/bin/env python3
"""Unit self-tests for scripts/check_cuda_sanitizers.py."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_cuda_sanitizers as mod  # noqa: E402
import gate_contract as gc  # noqa: E402


def _make_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class CheckCudaSanitizersTest(unittest.TestCase):
    def test_parse_ctest_json_tiers_and_filter(self) -> None:
        payload = {
            "tests": [
                {
                    "name": "kernels_norm",
                    "command": ["/tmp/build/test_kernels_norm"],
                    "properties": [
                        {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                        {"name": "SKIP_RETURN_CODE", "value": 77},
                        {"name": "WORKING_DIRECTORY", "value": "/tmp/build"},
                    ],
                },
                {
                    "name": "vmm_ram_park",
                    "command": ["/tmp/build/test_vmm_ram_park"],
                    "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_lifecycle"]}],
                },
                {
                    "name": "unbuilt_target",
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
            ]
        }
        tests = mod.parse_ctest_json(payload)
        self.assertEqual(len(tests), 3)
        self.assertEqual(tests[0].tier, "kernel")
        self.assertEqual(tests[0].skip_return_code, 77)
        self.assertEqual(tests[1].tier, "lifecycle")
        self.assertEqual(tests[2].tier, "kernel")
        self.assertEqual(tests[2].command, ())

        filtered = mod.filter_tests(tests, "vmm_ram_park")
        self.assertEqual([t.name for t in filtered], ["vmm_ram_park"])

    def test_tiered_tools_no_fast_truncation_and_zero_skip_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_kern = _make_exec(root / "test_kern_one", "#!/bin/sh\nexit 0\n")
            bin_life = _make_exec(root / "test_life_one", "#!/bin/sh\nexit 0\n")
            bin_skip = _make_exec(root / "test_skip_one", "#!/bin/sh\nexit 77\n")
            bin_fail = _make_exec(root / "test_fail_one", "#!/bin/sh\nexit 1\n")

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    payload = {
                        "tests": [
                            {
                                "name": "kern_one",
                                "command": [str(bin_kern)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "life_one",
                                "command": [str(bin_life)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_lifecycle"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "skip_one",
                                "command": [str(bin_skip)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "fail_one",
                                "command": [str(bin_fail)],
                                "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                            },
                            {
                                "name": "unbuilt_one",
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                        ]
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

                seen_cmds.append(list(cmd))
                target = cmd[-1]
                if target in (str(bin_kern), str(bin_life)):
                    return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")
                if target == str(bin_skip):
                    return subprocess.CompletedProcess(cmd, 77, stdout="SKIP no sm_120\n", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="========= ERROR SUMMARY: 1 error\n", stderr="")

            with mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_run
            ), mock.patch.object(gc.subprocess, "run", side_effect=fake_run):
                seen_cmds.clear()
                rc = mod.main(["--build", str(root), "--filter", "(kern_one|life_one)"])
                self.assertEqual(rc, 0)
                # kernel gets 4 tools (memcheck, synccheck, racecheck, initcheck); lifecycle gets memcheck only.
                self.assertEqual(len(seen_cmds), 5)
                for c in seen_cmds:
                    self.assertNotIn("--fast", c)
                    self.assertIn("--target-processes", c)
                    self.assertEqual(c[c.index("--target-processes") + 1], "all")
                    if "memcheck" in c:
                        self.assertIn("--leak-check", c)
                        self.assertEqual(c[c.index("--leak-check") + 1], "no")
                    if "initcheck" in c:
                        self.assertIn("--initcheck-address-space", c)
                        self.assertEqual(c[c.index("--initcheck-address-space") + 1], "all")

                # Positional build_dir argument works identically to --build.
                seen_cmds.clear()
                rc_pos = mod.main([str(root), "--filter", "^kern_one$", "--tools", "racecheck"])
                self.assertEqual(rc_pos, 0)
                self.assertEqual(len(seen_cmds), 1)

                # Any skip even alongside a pass MUST fail closed (rc=1).
                rc_partial_skip = mod.main(["--build", str(root), "--filter", "(kern_one|skip_one)", "--tools", "memcheck"])
                self.assertEqual(rc_partial_skip, 1)

                # --full keeps lifecycle on memcheck only, upgraded to --leak-check full.
                seen_cmds.clear()
                rc_full = mod.main(["--build", str(root), "--full", "--filter", "^life_one$"])
                self.assertEqual(rc_full, 0)
                self.assertEqual(len(seen_cmds), 1)
                mem_cmd = seen_cmds[0]
                self.assertIn("memcheck", mem_cmd)
                self.assertEqual(mem_cmd[mem_cmd.index("--leak-check") + 1], "full")

                rc_fail = mod.main(["--build", str(root), "--filter", "^fail_one$", "--tools", "memcheck"])
                self.assertEqual(rc_fail, 1)

                rc_missing = mod.main(["--build", str(root), "--filter", "(kern_one|unbuilt_one)", "--tools", "memcheck"])
                self.assertEqual(rc_missing, 1)

                with mock.patch.dict(os.environ, {"CI": ""}, clear=False):
                    rc_allow = mod.main(
                        ["--build", str(root), "--filter", "(kern_one|unbuilt_one)", "--tools", "memcheck", "--allow-missing"]
                    )
                    self.assertEqual(rc_allow, 0)

                # --allow-missing MUST fail closed in CI!
                with mock.patch.dict(os.environ, {"CI": "true"}, clear=False):
                    rc_ci_allow = mod.main(
                        ["--build", str(root), "--filter", "(kern_one|unbuilt_one)", "--tools", "memcheck", "--allow-missing"]
                    )
                    self.assertEqual(rc_ci_allow, 2)

                rc_empty = mod.main(["--build", str(root), "--filter", "does_not_exist"])
                self.assertEqual(rc_empty, 2)

                rc_all_skip = mod.main(["--build", str(root), "--filter", "^skip_one$", "--tools", "memcheck"])
                self.assertEqual(rc_all_skip, 1)

    def test_sanitizer_fast_build_maps_fast_to_kernel_and_other_l0_to_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_fast = _make_exec(root / "test_kernels_norm", "#!/bin/sh\nexit 0\n")
            bin_heavy = _make_exec(root / "test_h3_serve_lifecycle", "#!/bin/sh\nexit 0\n")

            payload = {
                "tests": [
                    {
                        "name": "kernels_norm",
                        "command": [str(bin_fast)],
                        "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_fast"]}],
                    },
                    {
                        "name": "h3_serve_lifecycle",
                        "command": [str(bin_heavy)],
                        "properties": [{"name": "LABELS", "value": ["l0"]}],
                    },
                ]
            }
            parsed = mod.parse_ctest_json(payload)
            by_name = {t.name: t for t in parsed}
            self.assertEqual(by_name["kernels_norm"].tier, "kernel")
            self.assertEqual(by_name["h3_serve_lifecycle"].tier, "lifecycle")
            self.assertEqual(
                mod.tools_for_test(by_name["kernels_norm"], None, False),
                ["memcheck", "synccheck", "racecheck", "initcheck"],
            )
            self.assertEqual(mod.tools_for_test(by_name["h3_serve_lifecycle"], None, False), ["memcheck"])
            self.assertEqual(mod.tools_for_test(by_name["h3_serve_lifecycle"], None, True), ["memcheck"])

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")

            with mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_run
            ), mock.patch.object(gc.subprocess, "run", side_effect=fake_run):
                rc = mod.main(["--build", str(root)])
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_cmds), 5)
            for c in seen_cmds:
                self.assertNotIn("--fast", c)

    def test_always_target_processes_all_and_missing_summary_fails_closed(self) -> None:
        direct = mod.DiscoveredTest(
            name="kernels_norm",
            command=("/build/test_kernels_norm",),
            tier="kernel",
        )
        cmd_direct = mod.build_sanitizer_cmd("/fake/compute-sanitizer", direct, "memcheck", False)
        self.assertIn("--target-processes", cmd_direct)
        self.assertEqual(cmd_direct[cmd_direct.index("--target-processes") + 1], "all")

        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="plain test output\n", stderr=""),
        ):
            res = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", False, 30)
        self.assertEqual(res.status, "FAIL")
        self.assertIn("missing", res.summary)

        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="========= ERROR SUMMARY: 2 errors\n", stderr=""),
        ):
            res2 = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", False, 30)
        self.assertEqual(res2.status, "FAIL")

    def test_timeout_expired_decodes_bytes_stdout(self) -> None:
        t = mod.DiscoveredTest(name="slow_one", command=("/fake/test_slow",), tier="kernel")
        err = subprocess.TimeoutExpired(cmd=["compute-sanitizer"], timeout=1, output=b"partial\xffoutput\n")
        with mock.patch.object(mod.subprocess, "run", side_effect=err):
            res = mod.run_one("/fake/compute-sanitizer", t, "memcheck", False, 1)
        self.assertEqual(res.status, "TIMEOUT")
        self.assertEqual(res.returncode, 124)
        self.assertIn("partial", res.output)
        self.assertIn("output", res.output)

    def test_find_sanitizer_cuda_path_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cuda_bin = Path(td) / "bin"
            cuda_bin.mkdir(parents=True)
            fake_san = cuda_bin / "compute-sanitizer"
            fake_san.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch.object(mod.shutil, "which", return_value=None), mock.patch.dict(
                mod.os.environ, {"CUDA_PATH": td}, clear=False
            ):
                self.assertEqual(mod.find_sanitizer(), str(fake_san))


if __name__ == "__main__":
    unittest.main()
