#!/usr/bin/env python3
"""Standalone golden latent & request safetensors comparator (zero torch dependency)."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None

SCHEMA_VERSION = 1
MAX_HEADER_BYTES = 128 * 1024 * 1024
GOLDEN_TENSOR_KEYS: tuple[str, ...] = ("video", "audio", "text", "cond_video", "cond_audio")

MODE_THRESHOLDS: dict[str, dict[str, Any]] = {
    "exact": {"require_sha256": True, "require_same_dtype": True, "max_abs": 0.0, "rmse": 0.0, "rel_l2": 0.0, "global_cos": 1.0, "min_row_cos": 1.0},
    "tight": {"require_sha256": False, "require_same_dtype": False, "max_abs": 1e-2, "max_abs_lowprec": 6.25e-2, "rmse": 2e-3, "rel_l2": 5e-3, "global_cos": 0.9999, "min_row_cos": 0.999},
    "quant": {"require_sha256": False, "require_same_dtype": False, "max_abs": 0.5, "rmse": 5e-2, "rel_l2": 8e-2, "global_cos": 0.995, "min_row_cos": 0.99},
}

_DTYPE_SPECS: dict[str, tuple[int, str, str | None]] = {
    "BOOL": (1, "?", "bool"), "U8": (1, "B", "<u1"), "I8": (1, "b", "<i1"),
    "U16": (2, "H", "<u2"), "I16": (2, "h", "<i2"), "F16": (2, "e", "<f2"), "BF16": (2, "H", None),
    "U32": (4, "I", "<u4"), "I32": (4, "i", "<i4"), "F32": (4, "f", "<f4"),
    "U64": (8, "Q", "<u8"), "I64": (8, "q", "<i8"), "F64": (8, "d", "<f8"),
}


class SafetensorsFormatError(ValueError):
    pass


def decode_bf16_list(raw: bytes) -> list[float]:
    if not raw:
        return []
    u16 = array.array("H")
    u16.frombytes(raw)
    if sys.byteorder != "little":
        u16.byteswap()
    u32 = array.array("I", (v << 16 for v in u16))
    if sys.byteorder != "little":
        u32.byteswap()
    return list(struct.unpack(f"<{len(raw) // 2}f", u32.tobytes()))


def _decode_f64(raw: bytes, dtype: str, shape: tuple[int, ...], use_np: bool) -> Any:
    if use_np:
        assert np is not None
        if not raw:
            return np.empty(shape, dtype=np.float64)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << np.uint32(16)).view("<f4").reshape(shape).astype(np.float64)
        return np.frombuffer(raw, dtype=np.dtype(_DTYPE_SPECS[dtype][2])).reshape(shape).astype(np.float64)
    if not raw:
        return []
    if dtype == "BF16":
        return decode_bf16_list(raw)
    elem_size, fmt_char, _ = _DTYPE_SPECS[dtype]
    return [float(v) for v in struct.unpack(f"<{len(raw) // elem_size}{fmt_char}", raw)]


def load_safetensors(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    if not path.is_file():
        raise SafetensorsFormatError(f"file not found: {path}")
    data = path.read_bytes()
    if len(data) < 8:
        raise SafetensorsFormatError(f"{path}: truncated header length ({len(data)} bytes)")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > len(data):
        raise SafetensorsFormatError(f"{path}: invalid header length {header_len}")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsFormatError(f"{path}: malformed JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsFormatError(f"{path}: header must be a JSON object")

    payload = memoryview(data)[8 + header_len :]
    payload_len = len(payload)
    metadata: dict[str, str] = {}
    tensors: dict[str, dict[str, Any]] = {}
    for key, entry in header.items():
        if key == "__metadata__":
            if isinstance(entry, dict):
                metadata = {str(k): str(v) for k, v in entry.items()}
            continue
        if not isinstance(entry, dict):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} entry must be an object")
        dtype = str(entry.get("dtype", "")).upper()
        if dtype not in _DTYPE_SPECS:
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has unsupported dtype {dtype!r}")
        shape_raw = entry.get("shape")
        if not isinstance(shape_raw, list) or any(not isinstance(d, int) or d < 0 for d in shape_raw):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has invalid shape {shape_raw!r}")
        shape = tuple(int(d) for d in shape_raw)
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(x, int) for x in offsets):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has invalid data_offsets {offsets!r}")
        start, end = int(offsets[0]), int(offsets[1])
        numel = math.prod(shape) if shape else 1
        expected = numel * _DTYPE_SPECS[dtype][0]
        if start < 0 or end < start or end > payload_len or (end - start) != expected:
            raise SafetensorsFormatError(f"{path}: tensor {key!r} offsets [{start}, {end}] invalid (expected {expected} bytes)")
        raw = bytes(payload[start:end])
        tensors[str(key)] = {"dtype": dtype, "shape": list(shape), "numel": int(numel), "sha256": hashlib.sha256(raw).hexdigest(), "raw": raw}
    return tensors, metadata


def _finalize_metrics(
    max_abs: float, sum_d2: float, sum_b2: float, sum_a2: float, dot_ba: float, n: int, min_row_cos: float | None
) -> dict[str, Any]:
    norm_b, norm_a, norm_d = math.sqrt(sum_b2), math.sqrt(sum_a2), math.sqrt(sum_d2)
    rel_l2 = (0.0 if norm_d == 0.0 else float("inf")) if norm_b == 0.0 else (norm_d / norm_b)
    if max_abs == 0.0 or (norm_b == 0.0 and norm_a == 0.0):
        global_cos = 1.0
    elif norm_b == 0.0 or norm_a == 0.0:
        global_cos = 0.0
    else:
        global_cos = max(-1.0, min(1.0, dot_ba / (norm_b * norm_a)))
    return {"max_abs": max_abs, "rmse": math.sqrt(sum_d2 / n), "rel_l2": rel_l2, "global_cos": global_cos, "min_row_cos": min_row_cos}


def _compute_metrics(
    raw_b: bytes, dtype_b: str, raw_a: bytes, dtype_a: str, shape: tuple[int, ...]
) -> tuple[dict[str, Any] | None, str | None]:
    numel = math.prod(shape) if shape else 1
    if numel == 0:
        return None, f"empty tensor (numel=0, shape={list(shape)})"
    use_np = np is not None
    arr_b = _decode_f64(raw_b, dtype_b, shape, use_np)
    arr_a = _decode_f64(raw_a, dtype_a, shape, use_np)
    if use_np:
        nf_b = int(arr_b.size - np.count_nonzero(np.isfinite(arr_b)))
        nf_a = int(arr_a.size - np.count_nonzero(np.isfinite(arr_a)))
        if nf_b or nf_a:
            return None, f"non-finite values detected (before={nf_b}, after={nf_a})"
        diff = arr_a - arr_b
        max_abs = float(np.max(np.abs(diff)))
        min_rc: float | None = None
        if len(shape) >= 2:
            if max_abs == 0.0:
                min_rc = 1.0
            else:
                cols = shape[-1]
                rb = arr_b.reshape(-1, cols)
                ra = arr_a.reshape(-1, cols)
                row_eq = np.all(rb == ra, axis=1)
                nb, na = np.linalg.norm(rb, axis=1), np.linalg.norm(ra, axis=1)
                denom = nb * na
                cos = np.zeros(rb.shape[0], dtype=np.float64)
                nz = denom > 0.0
                cos[nz] = np.clip(np.sum(rb * ra, axis=1)[nz] / denom[nz], -1.0, 1.0)
                cos[((nb == 0.0) & (na == 0.0)) | row_eq] = 1.0
                min_rc = float(np.min(cos))
        return _finalize_metrics(
            max_abs,
            float(np.dot(diff.ravel(), diff.ravel())),
            float(np.dot(arr_b.ravel(), arr_b.ravel())),
            float(np.dot(arr_a.ravel(), arr_a.ravel())),
            float(np.dot(arr_b.ravel(), arr_a.ravel())),
            int(arr_b.size),
            min_rc,
        ), None

    nf_b = sum(1 for v in arr_b if not math.isfinite(v))
    nf_a = sum(1 for v in arr_a if not math.isfinite(v))
    if nf_b or nf_a:
        return None, f"non-finite values detected (before={nf_b}, after={nf_a})"
    max_abs = sum_d2 = sum_b2 = sum_a2 = dot_ba = 0.0
    for vb, va in zip(arr_b, arr_a):
        d = va - vb
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
        sum_d2 += d * d
        sum_b2 += vb * vb
        sum_a2 += va * va
        dot_ba += vb * va
    min_rc = None
    if len(shape) >= 2:
        if max_abs == 0.0:
            min_rc = 1.0
        else:
            cols = shape[-1]
            rows = numel // cols
            min_rc = 1.0
            for r in range(rows):
                off = r * cols
                rb2 = ra2 = rdot = 0.0
                all_eq = True
                for c in range(cols):
                    vb, va = arr_b[off + c], arr_a[off + c]
                    all_eq = all_eq and (vb == va)
                    rb2 += vb * vb
                    ra2 += va * va
                    rdot += vb * va
                rc = 1.0 if (all_eq or (rb2 == 0.0 and ra2 == 0.0)) else (0.0 if (rb2 == 0.0 or ra2 == 0.0) else max(-1.0, min(1.0, rdot / (math.sqrt(rb2) * math.sqrt(ra2)))))
                if rc < min_rc:
                    min_rc = rc
    return _finalize_metrics(max_abs, sum_d2, sum_b2, sum_a2, dot_ba, len(arr_b), min_rc), None


def compare_tensor(
    name: str,
    before_entry: dict[str, Any] | None,
    after_entry: dict[str, Any] | None,
    thresholds: dict[str, Any],
    *,
    has_max_abs_override: bool = False,
) -> dict[str, Any]:
    if before_entry is None:
        return {"name": name, "status": "FAIL", "reasons": ["missing in --before"], "sha256_before": None, "sha256_after": after_entry["sha256"] if after_entry else None}
    if after_entry is None:
        return {"name": name, "status": "FAIL", "reasons": ["missing in --after"], "sha256_before": before_entry["sha256"], "sha256_after": None}

    sha_b, sha_a = str(before_entry["sha256"]), str(after_entry["sha256"])
    shape_b, shape_a = list(before_entry["shape"]), list(after_entry["shape"])
    dtype_b, dtype_a = str(before_entry["dtype"]), str(after_entry["dtype"])
    base: dict[str, Any] = {
        "name": name, "dtype_before": dtype_b, "dtype_after": dtype_a,
        "shape_before": shape_b, "shape_after": shape_a, "numel": int(before_entry["numel"]),
        "sha256_before": sha_b, "sha256_after": sha_a, "sha256_match": sha_b == sha_a,
        "max_abs": None, "rmse": None, "rel_l2": None, "global_cos": None, "min_row_cos": None,
    }
    if shape_b != shape_a:
        return {**base, "status": "FAIL", "reasons": [f"shape mismatch: before={shape_b} after={shape_a}"]}

    metrics, err = _compute_metrics(before_entry["raw"], dtype_b, after_entry["raw"], dtype_a, tuple(shape_b))
    if err is not None or metrics is None:
        return {**base, "status": "FAIL", "reasons": [err or "metric computation failed"]}

    base.update(metrics)
    is_lowprec = dtype_b in ("BF16", "F16") or dtype_a in ("BF16", "F16")
    max_abs_limit = float(thresholds["max_abs_lowprec"] if (is_lowprec and "max_abs_lowprec" in thresholds and not has_max_abs_override) else thresholds["max_abs"])
    reasons: list[str] = []
    if thresholds.get("require_same_dtype") and dtype_b != dtype_a:
        reasons.append(f"dtype mismatch: before={dtype_b} after={dtype_a}")
    if thresholds.get("require_sha256") and sha_b != sha_a:
        reasons.append("sha256 mismatch in exact mode")
    if float(metrics["max_abs"]) > max_abs_limit:
        reasons.append(f"max_abs={float(metrics['max_abs']):.6g} > {max_abs_limit:.6g}")
    if float(metrics["rmse"]) > float(thresholds["rmse"]):
        reasons.append(f"rmse={float(metrics['rmse']):.6g} > {thresholds['rmse']:.6g}")
    if not math.isfinite(float(metrics["rel_l2"])) or float(metrics["rel_l2"]) > float(thresholds["rel_l2"]):
        reasons.append(f"rel_l2={float(metrics['rel_l2']):.6g} > {thresholds['rel_l2']:.6g}")
    if float(metrics["global_cos"]) < float(thresholds["global_cos"]):
        reasons.append(f"global_cos={float(metrics['global_cos']):.6f} < {thresholds['global_cos']:.6f}")
    if metrics["min_row_cos"] is not None and float(metrics["min_row_cos"]) < float(thresholds["min_row_cos"]):
        reasons.append(f"min_row_cos={float(metrics['min_row_cos']):.6f} < {thresholds['min_row_cos']:.6f}")
    return {**base, "status": "PASS" if not reasons else "FAIL", "reasons": reasons}


def select_tensor_keys(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]],
    explicit_tensors: list[str] | None = None, all_tensors: bool = False,
) -> list[str]:
    if explicit_tensors:
        out: list[str] = []
        for raw in explicit_tensors:
            for item in raw.split(","):
                if (name := item.strip()) and name not in out:
                    out.append(name)
        return out
    union = set(before.keys()) | set(after.keys())
    return sorted(union) if all_tensors else [k for k in GOLDEN_TENSOR_KEYS if k in union]


def compare_files(
    before_path: Path, after_path: Path, *, mode: str = "tight",
    explicit_tensors: list[str] | None = None, all_tensors: bool = False,
    threshold_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    if mode not in MODE_THRESHOLDS:
        raise ValueError(f"unknown mode {mode!r}")
    thresholds = dict(MODE_THRESHOLDS[mode])
    has_max_abs_override = False
    if threshold_overrides:
        for k, v in threshold_overrides.items():
            if v is not None:
                thresholds[k] = float(v)
                has_max_abs_override = has_max_abs_override or (k == "max_abs")

    before_tensors, before_meta = load_safetensors(before_path)
    after_tensors, after_meta = load_safetensors(after_path)
    keys = select_tensor_keys(before_tensors, after_tensors, explicit_tensors, all_tensors)

    failures: list[str] = []
    results: list[dict[str, Any]] = []
    if not keys:
        failures.append(f"no comparable golden tensors found (expected any of {', '.join(GOLDEN_TENSOR_KEYS)})")
    else:
        for key in keys:
            res = compare_tensor(key, before_tensors.get(key), after_tensors.get(key), thresholds, has_max_abs_override=has_max_abs_override)
            results.append(res)
            if res["status"] != "PASS":
                failures.extend(f"{key}: {r}" for r in res["reasons"])

    return {
        "schema_version": SCHEMA_VERSION, "mode": mode, "before": str(before_path), "after": str(after_path),
        "before_format": before_meta.get("format", ""), "after_format": after_meta.get("format", ""),
        "thresholds": thresholds, "passed": not failures, "tensors": results, "failures": failures,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"[compare_latents] mode={report['mode']} status={'PASS' if report['passed'] else 'FAIL'}",
        f"  before: {report['before']}",
        f"  after : {report['after']}",
        f"  {'tensor':<12} {'dtype':<9} {'shape':<20} {'sha256':<15} {'max_abs':>10} {'rmse':>10} {'rel_l2':>10} {'global_cos':>10} {'min_row_cos':>11} {'res':>4}",
    ]
    fmt = lambda v, spec: "-" if v is None else format(float(v), spec)
    for t in report["tensors"]:
        dt = t.get("dtype_before", "-") if t.get("dtype_before") == t.get("dtype_after") else f"{t.get('dtype_before', '-')}/{t.get('dtype_after', '-')}"
        sha = f"{t['sha256_before'][:12]}{'=' if t.get('sha256_match') else '!'}" if t.get("sha256_before") else "missing"
        lines.append(
            f"  {t['name']:<12} {dt:<9} {str(t.get('shape_before', t.get('shape_after', '-'))):<20} {sha:<15} "
            f"{fmt(t.get('max_abs'), '.3e'):>10} {fmt(t.get('rmse'), '.3e'):>10} {fmt(t.get('rel_l2'), '.3e'):>10} "
            f"{fmt(t.get('global_cos'), '.6f'):>10} {fmt(t.get('min_row_cos'), '.6f'):>11} {t['status']:>4}"
        )
    if report["failures"]:
        lines.append("  failures:")
        lines.extend(f"    - {msg}" for msg in report["failures"])
    return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return "NaN" if math.isnan(obj) else (("Infinity" if obj > 0 else "-Infinity") if math.isinf(obj) else obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare tela_av_latent_v1 or request.safetensors bundles without torch.")
    p.add_argument("--before", required=True, type=Path)
    p.add_argument("--after", required=True, type=Path)
    p.add_argument("--mode", choices=tuple(MODE_THRESHOLDS.keys()), default="tight")
    p.add_argument("--tensors", action="append", default=None)
    p.add_argument("--all-tensors", action="store_true")
    p.add_argument("--max-abs", type=float, default=None)
    p.add_argument("--max-rmse", type=float, default=None)
    p.add_argument("--max-rel-l2", type=float, default=None)
    p.add_argument("--min-cos", type=float, default=None)
    p.add_argument("--min-row-cos", type=float, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {"max_abs": args.max_abs, "rmse": args.max_rmse, "rel_l2": args.max_rel_l2, "global_cos": args.min_cos, "min_row_cos": args.min_row_cos}
    try:
        report = compare_files(args.before, args.after, mode=args.mode, explicit_tensors=args.tensors, all_tensors=args.all_tensors, threshold_overrides=overrides)
    except (SafetensorsFormatError, OSError, ValueError) as exc:
        print(f"compare_latents: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(format_report(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.json_out.with_name(f"{args.json_out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(_json_safe(report), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.json_out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
