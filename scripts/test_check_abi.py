#!/usr/bin/env python3
"""Cross-platform unit tests for scripts/check_abi.py (POSIX nm + Windows dumpbin)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_abi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

NM_SAMPLE = """\
0000000000001000 T _init
0000000000001010 T __cxa_finalize
0000000000001020 T tela_abi_version@@TELA_5
0000000000001030 T tela_open
0000000000001040 T tela_close
"""

DUMPBIN_SAMPLE = """\
Dump of file tela.dll

File Type: DLL

  Section contains the following exports for tela.dll

    ordinal hint RVA      name

          1    0 00001000 NvOptimusEnablementCuda
          2    1 00001010 tela_abi_version
          3    2 00001020 tela_close
          4    3 00001030 tela_open

  Summary

        1000 .text
"""


class CheckAbiTests(unittest.TestCase):
    def test_real_manifests_sorted_and_nonempty(self) -> None:
        tela_syms = check_abi.read_manifest(ROOT / "scripts" / "abi_exports_tela.txt")
        w4a4_syms = check_abi.read_manifest(ROOT / "scripts" / "abi_exports_w4a4.txt")
        self.assertGreaterEqual(len(tela_syms), 20)
        self.assertIn("tela_abi_version", tela_syms)
        self.assertIn("tela_w4a4_abi_version", w4a4_syms)

    def test_unsorted_or_empty_manifest_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.txt"
            p.write_text("# comment only\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                check_abi.read_manifest(p)
            p.write_text("tela_z\ntela_a\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                check_abi.read_manifest(p)

    def test_exports_posix_and_windows_parsers(self) -> None:
        with mock.patch.object(check_abi.shutil, "which", return_value="/usr/bin/nm"), mock.patch.object(
            check_abi.subprocess, "check_output", return_value=NM_SAMPLE
        ):
            syms = check_abi.exports_posix(Path("/fake/libtela.so"))
            self.assertEqual(syms, {"tela_abi_version", "tela_open", "tela_close"})

        with mock.patch.object(check_abi.shutil, "which", return_value="dumpbin.exe"), mock.patch.object(
            check_abi.subprocess, "check_output", return_value=DUMPBIN_SAMPLE
        ):
            syms = check_abi.exports_windows(Path("/fake/tela.dll"))
            self.assertEqual(syms, {"tela_abi_version", "tela_open", "tela_close"})

    def test_check_pair_exact_missing_and_leaked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "libtela.so"
            lib.write_bytes(b"fake")
            man = Path(td) / "manifest.txt"
            man.write_text("tela_abi_version\ntela_close\ntela_open\n", encoding="utf-8")

            with mock.patch.object(check_abi.os, "name", "posix"), mock.patch.object(
                check_abi, "exports_posix", return_value={"tela_abi_version", "tela_close", "tela_open"}
            ):
                self.assertTrue(check_abi.check_pair(lib, man))
                self.assertEqual(check_abi.main(["--lib", str(lib), "--manifest", str(man)]), 0)

            with mock.patch.object(check_abi.os, "name", "posix"), mock.patch.object(
                check_abi, "exports_posix", return_value={"tela_abi_version", "tela_open"}
            ):
                self.assertFalse(check_abi.check_pair(lib, man))

            with mock.patch.object(check_abi.os, "name", "posix"), mock.patch.object(
                check_abi,
                "exports_posix",
                return_value={"tela_abi_version", "tela_close", "tela_open", "leaked_internal"},
            ):
                self.assertFalse(check_abi.check_pair(lib, man))

            self.assertEqual(check_abi.main(["--lib", str(lib), "--manifest", str(man), "--lib", str(lib)]), 2)


if __name__ == "__main__":
    unittest.main()
