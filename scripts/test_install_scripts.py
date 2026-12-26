#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL_PS1 = ROOT / "install.ps1"
INSTALL_SH = ROOT / "install.sh"

CLASSIC_CU128_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 570.124.06             Driver Version: 570.124.06     CUDA Version: 12.8     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)

CLASSIC_CU132_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)

UMD_CU135_BANNER = (
    "Tue Dec 22 10:07:34 2026\n"
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |\n"
    "+-----------------------------------------+------------------------+----------------------+\n"
)

UMD_CU129_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 580.10                 KMD Version: 580.10        CUDA UMD Version: 12.9     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)


class InstallScriptCudaDetectionTests(unittest.TestCase):
    def test_install_ps1_regex_matches_classic_and_umd_banners(self) -> None:
        text = INSTALL_PS1.read_text(encoding="utf-8")
        m = re.search(r"\$SmiOut\s+-match\s+'([^']+)'", text)
        self.assertIsNotNone(m, "install.ps1 must match $SmiOut against a single-quoted regex")
        pattern = re.compile(m.group(1))

        cases = [
            (CLASSIC_CU128_BANNER, ("12", "8")),
            (CLASSIC_CU132_BANNER, ("13", "2")),
            (UMD_CU135_BANNER, ("13", "5")),
            (UMD_CU129_BANNER, ("12", "9")),
            ("No GPU banner here\n", None),
        ]
        for banner, expected in cases:
            hit = pattern.search(banner)
            if expected is None:
                self.assertIsNone(hit)
            else:
                self.assertIsNotNone(hit, f"failed to match banner: {banner!r}")
                self.assertEqual((hit.group(1), hit.group(2)), expected)

    @unittest.skipIf(os.name == "nt", "POSIX /bin/sh test runs on Unix")
    def test_install_sh_detect_driver_cuda_matches_classic_and_umd_banners(self) -> None:
        script = INSTALL_SH.read_text(encoding="utf-8")
        fn_match = re.search(r"detect_driver_cuda\(\)\s*\{.*?\n\}", script, re.DOTALL)
        self.assertIsNotNone(fn_match, "detect_driver_cuda() not found in install.sh")
        fn_src = fn_match.group(0)

        cases = [
            (CLASSIC_CU128_BANNER, 0, "12.8"),
            (CLASSIC_CU132_BANNER, 0, "13.2"),
            (UMD_CU135_BANNER, 0, "13.5"),
            (UMD_CU129_BANNER, 0, "12.9"),
            ("No GPU banner here\n", 1, ""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fake_smi = Path(tmp) / "nvidia-smi"
            env = dict(os.environ)
            env["PATH"] = f"{tmp}:{env.get('PATH', '')}"
            for banner, expected_rc, expected_ver in cases:
                fake_smi.write_text(f"#!/bin/sh\ncat <<'EOF'\n{banner}EOF\n", encoding="utf-8")
                fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)
                proc = subprocess.run(
                    ["/bin/sh", "-c", f"{fn_src}\ndetect_driver_cuda\n"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, expected_rc, proc.stderr)
                self.assertEqual(proc.stdout.strip(), expected_ver)


if __name__ == "__main__":
    unittest.main()
