#!/usr/bin/env python3
"""Unit tests for scripts/verify_seppia_sync.py."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_seppia_sync as vss  # noqa: E402


class VerifySeppiaSyncTests(unittest.TestCase):
    def test_repo_manifest_passes(self) -> None:
        self.assertEqual(vss.main([]), 0)

    def test_synthetic_manifest_passes_and_detects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "tela"
            seppia = Path(td) / "seppia"
            tela_file = root / "native" / "third_party" / "seppia_text" / "text" / "unicode.h"
            seppia_file = seppia / "src" / "text" / "unicode.h"
            tela_file.parent.mkdir(parents=True)
            seppia_file.parent.mkdir(parents=True)
            payload = b"#pragma once\n// byte-identical\n"
            tela_file.write_bytes(payload)
            seppia_file.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            manifest = root / "native" / "third_party" / "seppia.sha256"
            manifest.write_text(
                f"# comment\n{digest}  native/third_party/seppia_text/text/unicode.h  src/text/unicode.h\n",
                encoding="utf-8",
            )

            self.assertEqual(vss.main(["--root", str(root)]), 0)
            self.assertEqual(vss.main(["--root", str(root), "--seppia-dir", str(seppia)]), 0)

            # Tamper with vendored tela file -> fail closed.
            tela_file.write_bytes(payload + b" ")
            self.assertEqual(vss.main(["--root", str(root)]), 1)
            tela_file.write_bytes(payload)

            # Upstream drift in seppia -> fail closed when --seppia-dir is passed.
            seppia_file.write_bytes(payload + b"\n")
            self.assertEqual(vss.main(["--root", str(root)]), 0)
            self.assertEqual(vss.main(["--root", str(root), "--seppia-dir", str(seppia)]), 1)

            # Missing tela file -> fail closed.
            tela_file.unlink()
            self.assertEqual(vss.main(["--root", str(root)]), 1)

    def test_malformed_and_empty_manifests_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "seppia.sha256"
            manifest.write_text("# empty\n\n", encoding="utf-8")
            self.assertEqual(vss.main(["--root", str(root), "--manifest", str(manifest)]), 1)

            manifest.write_text("notahash  native/third_party/a.h\n", encoding="utf-8")
            self.assertEqual(vss.main(["--root", str(root), "--manifest", str(manifest)]), 1)

            good_hash = "0" * 64
            manifest.write_text(f"{good_hash}  ../escape.h\n", encoding="utf-8")
            self.assertEqual(vss.main(["--root", str(root), "--manifest", str(manifest)]), 1)


if __name__ == "__main__":
    unittest.main()
