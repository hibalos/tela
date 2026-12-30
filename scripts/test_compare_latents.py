#!/usr/bin/env python3
"""Unit tests for scripts/compare_latents.py (zero torch / zero external deps required)."""

from __future__ import annotations

import array
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_latents as cl  # noqa: E402


def encode_bf16_values(values: list[float] | tuple[float, ...]) -> bytes:
    flat = [float(x) for x in values]
    if not flat:
        return b""
    u32s = struct.unpack(f"<{len(flat)}I", struct.pack(f"<{len(flat)}f", *flat))
    out = array.array("H")
    for u in u32s:
        if (u & 0x7FFFFFFF) > 0x7F800000:
            out.append(((u >> 16) | 0x0040) & 0xFFFF)
        else:
            lsb = (u >> 16) & 1
            out.append(((u + 0x7FFF + lsb) >> 16) & 0xFFFF)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def write_test_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], list[float]]],
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_raw, shape, values) in tensors.items():
        dtype = dtype_raw.upper()
        elem_size, fmt_char, _ = cl._DTYPE_SPECS[dtype]
        if dtype == "BF16":
            raw = encode_bf16_values(values)
        else:
            raw = struct.pack(f"<{len(values)}{fmt_char}", *values) if values else b""
        assert len(raw) == (math.prod(shape) if shape else 1) * elem_size
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    os.replace(tmp, path)


def _gauss_vec(rng: random.Random, n: int, std: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, std) for _ in range(n)]


class CompareLatentsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_compare_latents_")
        self.tmp = Path(self._tmp.name)
        self.rng = random.Random(2026)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(
        self,
        name: str,
        tensors: dict[str, tuple[str, list[int], list[float]]],
        meta: dict[str, str] | None = None,
    ) -> Path:
        path = self.tmp / name
        write_test_safetensors(path, tensors, meta)
        return path

    def test_exact_match_latent_and_request(self) -> None:
        video = _gauss_vec(self.rng, 24 * 2 * 4 * 4)
        audio = _gauss_vec(self.rng, 32 * 2 * 8)
        text = _gauss_vec(self.rng, 12 * 64)
        cond_video = _gauss_vec(self.rng, 6 * 96)
        cond_audio = _gauss_vec(self.rng, 2 * 32)

        before = self._write(
            "before.safetensors",
            {
                "video": ("F32", [24, 2, 4, 4], video),
                "audio": ("F32", [32, 2, 8], audio),
                "text": ("BF16", [12, 64], text),
                "cond_video": ("F32", [6, 96], cond_video),
                "cond_audio": ("F32", [2, 32], cond_audio),
            },
            meta={"format": "tela_av_latent_v1"},
        )
        after = self._write(
            "after.safetensors",
            {
                "video": ("F32", [24, 2, 4, 4], list(video)),
                "audio": ("F32", [32, 2, 8], list(audio)),
                "text": ("BF16", [12, 64], list(text)),
                "cond_video": ("F32", [6, 96], list(cond_video)),
                "cond_audio": ("F32", [2, 32], list(cond_audio)),
            },
            meta={"format": "tela_av_latent_v1"},
        )

        report = cl.compare_files(before, after, mode="exact")
        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual([t["name"] for t in report["tensors"]], ["video", "audio", "text", "cond_video", "cond_audio"])
        by_name = {t["name"]: t for t in report["tensors"]}
        for name in ("video", "audio", "text", "cond_video", "cond_audio"):
            self.assertTrue(by_name[name]["sha256_match"])
            self.assertEqual(by_name[name]["max_abs"], 0.0)
            self.assertEqual(by_name[name]["rmse"], 0.0)
            self.assertEqual(by_name[name]["rel_l2"], 0.0)
            self.assertEqual(by_name[name]["global_cos"], 1.0)
            self.assertEqual(by_name[name]["min_row_cos"], 1.0)

    def test_exact_fails_on_single_ulp_change(self) -> None:
        video = [1.0] * (24 * 1 * 2 * 2)
        perturbed = list(video)
        perturbed[0] = struct.unpack("<f", struct.pack("<I", 0x3F800001))[0]
        a = self._write("a.safetensors", {"video": ("F32", [24, 1, 2, 2], video)})
        b = self._write("b.safetensors", {"video": ("F32", [24, 1, 2, 2], perturbed)})
        report = cl.compare_files(a, b, mode="exact")
        self.assertFalse(report["passed"])
        self.assertFalse(report["tensors"][0]["sha256_match"])

    def test_bf16_roundtrip_and_rne_ties(self) -> None:
        vals = [0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 3.140625, -42.5, 256.0]
        self.assertEqual(cl.decode_bf16_list(encode_bf16_values(vals)), vals)
        tie_floats = list(struct.unpack("<2f", struct.pack("<2I", 0x3F808000, 0x3F818000)))
        got = struct.unpack("<2H", encode_bf16_values(tie_floats))
        self.assertEqual(got, (0x3F80, 0x3F82))

    def test_tight_pass_and_fail_and_no_private_json_keys(self) -> None:
        base_video = _gauss_vec(self.rng, 24 * 2 * 4 * 4)
        base_text = _gauss_vec(self.rng, 16 * 128)
        p_base = self._write(
            "base.safetensors",
            {"video": ("F32", [24, 2, 4, 4], base_video), "text": ("BF16", [16, 128], base_text)},
        )
        p_good = self._write(
            "good.safetensors",
            {
                "video": ("F32", [24, 2, 4, 4], [v + 2e-4 for v in base_video]),
                "text": ("BF16", [16, 128], [v + 1e-4 for v in base_text]),
            },
        )
        rep_ok = cl.compare_files(p_base, p_good, mode="tight", threshold_overrides={"max_abs": 0.08})
        self.assertTrue(rep_ok["passed"], rep_ok["failures"])
        self.assertFalse(any(k.startswith("_") for k in rep_ok["thresholds"]))

        p_bad = self._write(
            "bad.safetensors",
            {"video": ("F32", [24, 2, 4, 4], [v + 0.05 for v in base_video]), "text": ("BF16", [16, 128], base_text)},
        )
        rep_bad = cl.compare_files(p_base, p_bad, mode="tight")
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(any("max_abs" in f for f in rep_bad["failures"]))

        bad_row_text = list(base_text)
        for c in range(128):
            bad_row_text[7 * 128 + c] = -bad_row_text[7 * 128 + c]
        p_bad_row = self._write(
            "bad_row.safetensors",
            {"video": ("F32", [24, 2, 4, 4], base_video), "text": ("BF16", [16, 128], bad_row_text)},
        )
        rep_row = cl.compare_files(p_base, p_bad_row, mode="tight")
        self.assertFalse(rep_row["passed"])
        self.assertTrue(any("min_row_cos" in f for f in rep_row["failures"]))

    def test_quant_pass_and_fail(self) -> None:
        base = _gauss_vec(self.rng, 24 * 2 * 4 * 4)
        p_base = self._write("q_base.safetensors", {"video": ("F32", [24, 2, 4, 4], base)})
        p_ok = self._write(
            "q_ok.safetensors",
            {"video": ("F32", [24, 2, 4, 4], [v + self.rng.gauss(0.0, 0.015) for v in base])},
        )
        p_bad = self._write(
            "q_bad.safetensors",
            {"video": ("F32", [24, 2, 4, 4], [v + self.rng.gauss(0.0, 0.25) for v in base])},
        )
        self.assertTrue(cl.compare_files(p_base, p_ok, mode="quant")["passed"])
        rep_bad = cl.compare_files(p_base, p_bad, mode="quant")
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(any("rmse" in f or "rel_l2" in f for f in rep_bad["failures"]))

    def test_stdlib_fallback_matches_default_path(self) -> None:
        base_video = _gauss_vec(self.rng, 24 * 1 * 4 * 4)
        base_text = _gauss_vec(self.rng, 8 * 32)
        p_a = self._write(
            "fb_a.safetensors",
            {"video": ("F32", [24, 1, 4, 4], base_video), "text": ("BF16", [8, 32], base_text)},
        )
        p_b = self._write(
            "fb_b.safetensors",
            {
                "video": ("F32", [24, 1, 4, 4], [v + 3e-4 for v in base_video]),
                "text": ("BF16", [8, 32], [v + 2e-4 for v in base_text]),
            },
        )
        rep_default = cl.compare_files(p_a, p_b, mode="tight")
        with mock.patch.object(cl, "np", None):
            rep_stdlib = cl.compare_files(p_a, p_b, mode="tight")
        self.assertEqual(rep_default["passed"], rep_stdlib["passed"])
        for t1, t2 in zip(rep_default["tensors"], rep_stdlib["tensors"]):
            for metric in ("max_abs", "rmse", "rel_l2", "global_cos"):
                self.assertAlmostEqual(float(t1[metric]), float(t2[metric]), places=12)
            if t1["min_row_cos"] is not None:
                self.assertAlmostEqual(float(t1["min_row_cos"]), float(t2["min_row_cos"]), places=12)

    def test_shape_mismatch_and_missing_tensor(self) -> None:
        p1 = self._write(
            "m1.safetensors",
            {"video": ("F32", [24, 1, 4, 4], [0.0] * 384), "audio": ("F32", [32, 2, 4], [0.0] * 256)},
        )
        p2 = self._write("m2.safetensors", {"video": ("F32", [24, 2, 4, 4], [0.0] * 768)})
        rep = cl.compare_files(p1, p2, mode="quant")
        self.assertFalse(rep["passed"])
        by_name = {t["name"]: t for t in rep["tensors"]}
        self.assertTrue(any("shape mismatch" in r for r in by_name["video"]["reasons"]))
        self.assertTrue(any("missing in --after" in r for r in by_name["audio"]["reasons"]))

    def test_nan_and_inf_fail_closed_even_when_identical(self) -> None:
        for bad_val in (math.nan, math.inf, -math.inf):
            arr = [1.0] * (24 * 1 * 2 * 2)
            arr[0] = bad_val
            p_a = self._write("nf_a.safetensors", {"video": ("F32", [24, 1, 2, 2], arr)})
            p_b = self._write("nf_b.safetensors", {"video": ("F32", [24, 1, 2, 2], list(arr))})
            for mode in ("exact", "tight", "quant"):
                rep = cl.compare_files(p_a, p_b, mode=mode)
                self.assertFalse(rep["passed"])
                self.assertTrue(any("non-finite" in f for f in rep["failures"]))

    def test_bf16_nan_fail_closed(self) -> None:
        arr = [1.0] * (4 * 8)
        arr[2 * 8 + 3] = math.nan
        p_a = self._write("bf_nan_a.safetensors", {"text": ("BF16", [4, 8], arr)})
        p_b = self._write("bf_nan_b.safetensors", {"text": ("BF16", [4, 8], list(arr))})
        rep = cl.compare_files(p_a, p_b, mode="exact")
        self.assertFalse(rep["passed"])
        self.assertTrue(any("non-finite" in f for f in rep["failures"]))

    def test_empty_tensor_numel_zero_fails_closed(self) -> None:
        p_a = self._write("empty_a.safetensors", {"cond_audio": ("F32", [0, 32], [])})
        p_b = self._write("empty_b.safetensors", {"cond_audio": ("F32", [0, 32], [])})
        for mode in ("exact", "tight", "quant"):
            rep = cl.compare_files(p_a, p_b, mode=mode)
            self.assertFalse(rep["passed"], f"mode={mode} must fail closed on numel=0")
            self.assertTrue(any("empty tensor" in f for f in rep["failures"]), rep["failures"])

    def test_nd_min_row_cos_detects_single_corrupted_slice_numpy_and_stdlib(self) -> None:
        # 4D video latent [24, 2, 4, 4]: flip ONE inner row of length 4.
        video = [1.0 + 0.01 * (i % 13) for i in range(24 * 2 * 4 * 4)]
        bad_video = list(video)
        for c in range(4):
            bad_video[4 + c] = -bad_video[4 + c]
        p_a = self._write("nd_a.safetensors", {"video": ("F32", [24, 2, 4, 4], video)})
        p_b = self._write("nd_b.safetensors", {"video": ("F32", [24, 2, 4, 4], bad_video)})

        rep_np = cl.compare_files(p_a, p_b, mode="quant", threshold_overrides={"max_abs": 10.0, "rmse": 10.0, "rel_l2": 10.0, "global_cos": 0.5})
        self.assertFalse(rep_np["passed"])
        self.assertAlmostEqual(float(rep_np["tensors"][0]["min_row_cos"]), -1.0, places=6)
        self.assertTrue(any("min_row_cos" in f for f in rep_np["failures"]), rep_np["failures"])

        with mock.patch.object(cl, "np", None):
            rep_py = cl.compare_files(p_a, p_b, mode="quant", threshold_overrides={"max_abs": 10.0, "rmse": 10.0, "rel_l2": 10.0, "global_cos": 0.5})
        self.assertFalse(rep_py["passed"])
        self.assertAlmostEqual(float(rep_py["tensors"][0]["min_row_cos"]), -1.0, places=6)
        self.assertTrue(any("min_row_cos" in f for f in rep_py["failures"]), rep_py["failures"])

    def test_cli_json_out_and_exit_codes(self) -> None:
        arr = _gauss_vec(self.rng, 24 * 1 * 2 * 2)
        p_a = self._write("cli_a.safetensors", {"video": ("F32", [24, 1, 2, 2], arr)})
        p_b = self._write("cli_b.safetensors", {"video": ("F32", [24, 1, 2, 2], list(arr))})
        p_c = self._write("cli_c.safetensors", {"video": ("F32", [24, 1, 2, 2], [x + 1.0 for x in arr])})
        json_out = self.tmp / "report.json"

        ok = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_latents.py"),
                "--before",
                str(p_a),
                "--after",
                str(p_b),
                "--mode",
                "exact",
                "--json-out",
                str(json_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        doc = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(doc["passed"])
        self.assertEqual(doc["schema_version"], cl.SCHEMA_VERSION)

        bad = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_latents.py"),
                "--before",
                str(p_a),
                "--after",
                str(p_c),
                "--mode",
                "tight",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)

        err = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_latents.py"),
                "--before",
                str(self.tmp / "missing.safetensors"),
                "--after",
                str(p_b),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(err.returncode, 2, err.stdout + err.stderr)


if __name__ == "__main__":
    unittest.main()
