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


def _make_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class CheckCudaSanitizersTest(unittest.TestCase):
    def test_parse_ctest_json_and_filter(self) -> None:
        payload = {
            "tests": [
                {
                    "name": "kernels_norm",
                    "command": ["/tmp/build/test_kernels_norm"],
                    "properties": [
                        {"name": "LABELS", "value": ["l0", "sanitizer_fast"]},
                        {"name": "SKIP_RETURN_CODE", "value": 77},
                        {"name": "WORKING_DIRECTORY", "value": "/tmp/build"},
                    ],
                },
                {
                    "name": "wan_vae_ops",
                    "command": ["/tmp/build/test_wan_vae_ops"],
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
                {
                    "name": "unbuilt_target",
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
            ]
        }
        tests = mod.parse_ctest_json(payload)
        self.assertEqual(len(tests), 3)
        self.assertTrue(tests[0].supports_fast)
        self.assertEqual(tests[0].skip_return_code, 77)
        self.assertFalse(tests[1].supports_fast)
        self.assertEqual(tests[2].command, ())

        filtered = mod.filter_tests(tests, "wan_vae")
        self.assertEqual([t.name for t in filtered], ["wan_vae_ops"])

    def test_fast_flag_skip77_filter_full_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_fast = _make_exec(root / "test_fast_one", "#!/bin/sh\nexit 0\n")
            bin_skip = _make_exec(root / "test_skip_one", "#!/bin/sh\nexit 77\n")
            bin_fail = _make_exec(root / "test_fail_one", "#!/bin/sh\nexit 1\n")

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    payload = {
                        "tests": [
                            {
                                "name": "fast_one",
                                "command": [str(bin_fast)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_fast"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "skip_one",
                                "command": [str(bin_skip)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "fail_one",
                                "command": [str(bin_fail)],
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                            {
                                "name": "unbuilt_one",
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                        ]
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

                seen_cmds.append(list(cmd))
                target = cmd[-2] if cmd[-1] == "--fast" else cmd[-1]
                if target == str(bin_fast):
                    return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")
                if target == str(bin_skip):
                    return subprocess.CompletedProcess(cmd, 77, stdout="SKIP no sm_120\n", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="========= ERROR SUMMARY: 1 error\n", stderr="")

            with mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_run
            ):
                # 1. Default PR mode on fast_one + skip_one: passes --fast ONLY to fast_one, honors exit 77 as SKIP.
                seen_cmds.clear()
                rc = mod.main(["--build", str(root), "--filter", "(fast_one|skip_one)"])
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_cmds), 6)  # 2 tests x 3 tools (memcheck, synccheck, racecheck)
                for c in seen_cmds:
                    if str(bin_fast) in c:
                        self.assertEqual(c[-1], "--fast")
                    if str(bin_skip) in c:
                        self.assertNotIn("--fast", c)
                    if "memcheck" in c:
                        self.assertIn("--leak-check", c)
                        self.assertEqual(c[c.index("--leak-check") + 1], "no")

                # 1b. Optional positional build_dir argument works identically to --build.
                seen_cmds.clear()
                rc_pos = mod.main([str(root), "--filter", "^fast_one$", "--tools", "racecheck"])
                self.assertEqual(rc_pos, 0)
                self.assertEqual(len(seen_cmds), 1)
                self.assertEqual(seen_cmds[0][-1], "--fast")

                # 2. --full mode: adds initcheck with --initcheck-address-space all, memcheck --leak-check full, no --fast.
                seen_cmds.clear()
                rc_full = mod.main(["--build", str(root), "--full", "--filter", "^fast_one$"])
                self.assertEqual(rc_full, 0)
                self.assertEqual(len(seen_cmds), 4)
                for c in seen_cmds:
                    self.assertNotIn("--fast", c)
                mem_cmd = [c for c in seen_cmds if "memcheck" in c][0]
                self.assertEqual(mem_cmd[mem_cmd.index("--leak-check") + 1], "full")
                init_cmd = [c for c in seen_cmds if "initcheck" in c][0]
                self.assertIn("--initcheck-address-space", init_cmd)
                self.assertEqual(init_cmd[init_cmd.index("--initcheck-address-space") + 1], "all")

                # 2b. Fail closed (exit 1) when every invocation skips (passed == 0).
                rc_all_skip = mod.main(["--build", str(root), "--filter", "^skip_one$", "--tools", "memcheck"])
                self.assertEqual(rc_all_skip, 1)

                # 3. Failure propagates exit code 1.
                rc_fail = mod.main(["--build", str(root), "--filter", "^fail_one$", "--tools", "memcheck"])
                self.assertEqual(rc_fail, 1)

                # 4. Unbuilt binary errors without --allow-missing and passes with --allow-missing.
                rc_missing = mod.main(["--build", str(root), "--filter", "(fast_one|unbuilt_one)", "--tools", "memcheck"])
                self.assertEqual(rc_missing, 1)
                rc_allow = mod.main(
                    ["--build", str(root), "--filter", "(fast_one|unbuilt_one)", "--tools", "memcheck", "--allow-missing"]
                )
                self.assertEqual(rc_allow, 0)

                # 5. Non-matching --filter exits 2.
                rc_empty = mod.main(["--build", str(root), "--filter", "does_not_exist"])
                self.assertEqual(rc_empty, 2)

    def test_timeout_expired_decodes_bytes_stdout(self) -> None:
        t = mod.DiscoveredTest(name="slow_one", command=("/fake/test_slow",), supports_fast=False)
        err = subprocess.TimeoutExpired(cmd=["compute-sanitizer"], timeout=1, output=b"partial\xffoutput\n")
        with mock.patch.object(mod.subprocess, "run", side_effect=err):
            res = mod.run_one("/fake/compute-sanitizer", t, "memcheck", False, False, 1)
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
