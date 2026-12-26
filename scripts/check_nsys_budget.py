#!/usr/bin/env python3
"""Nsight Systems SQLite fast-path budget gate for tela.

Audits steady-state CUDA traces (scoped by NVTX range such as `dit_step` via
CUPTI `correlationId`, or an explicit time window) for forbidden regressions:
  - cudaMalloc / cudaFree / cudaMallocAsync / cudaFreeAsync / cudaMallocManaged
  - Pageable host-to-device memcpy (CUPTI_ACTIVITY_KIND_MEMCPY HTOD + PAGEABLE)
  - cudaDeviceSynchronize / cudaStreamSynchronize / cudaEventSynchronize
  - Live cudaGraphInstantiate* and inactive CUDA graphs (cudaGraphLaunch == 0)
  - Optional GPU / wall-time regression diff against a saved JSON baseline.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Any

API_MATCHERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cuda_alloc", ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync", "cudaMallocManaged")),
    ("device_sync", ("cudaDeviceSynchronize",)),
    ("stream_sync", ("cudaStreamSynchronize",)),
    ("event_sync", ("cudaEventSynchronize",)),
    ("live_graph_inst", ("cudaGraphInstantiate",)),
    ("graph_launch", ("cudaGraphLaunch",)),
    ("eager_launch", ("cudaLaunchKernelExC", "cudaLaunchKernel")),
)


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _cols(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})")}


def _api_match(name: str, base: str) -> bool:
    return name == base or name.startswith(base + "_") or name.startswith(base + "With")


def _detect_gpu_arch(con: sqlite3.Connection, arch_override: str | None = None) -> str:
    if arch_override and arch_override.strip():
        return arch_override.strip()
    if _has_table(con, "TARGET_INFO_GPU"):
        gcols = _cols(con, "TARGET_INFO_GPU")
        if {"computeCapabilityMajor", "computeCapabilityMinor"} <= gcols:
            row = con.execute(
                "SELECT computeCapabilityMajor, computeCapabilityMinor "
                "FROM TARGET_INFO_GPU WHERE computeCapabilityMajor IS NOT NULL LIMIT 1"
            ).fetchone()
            if row is not None and row[0] is not None and row[1] is not None:
                return f"sm_{int(row[0])}{int(row[1])}"
    return "unknown"


def _analyze_startup(
    con: sqlite3.Connection,
    active_w0: int,
) -> dict[str, Any]:
    t0_candidates: list[int] = []
    for tbl in (
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "NVTX_EVENTS",
    ):
        if not _has_table(con, tbl) or "start" not in _cols(con, tbl):
            continue
        row = con.execute(f"SELECT MIN(start) FROM {tbl} WHERE start IS NOT NULL").fetchone()
        if row is not None and row[0] is not None:
            t0_candidates.append(int(row[0]))

    trace_t0 = min(t0_candidates) if t0_candidates else active_w0
    host_register_calls = 0
    host_register_ms = 0.0
    if _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME") and _has_table(con, "StringIds"):
        for nm, cnt, ns in con.execute(
            "SELECT s.value, COUNT(*), COALESCE(SUM(r.end - r.start), 0) "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
            "WHERE r.start >= ? AND r.start < ? GROUP BY s.value",
            (trace_t0, active_w0),
        ):
            if _api_match(str(nm or ""), "cudaHostRegister"):
                host_register_calls += int(cnt)
                host_register_ms += float(ns) / 1e6

    has_driver = _has_table(con, "CUPTI_ACTIVITY_KIND_DRIVER")
    vmm_create_calls = 0
    vmm_map_calls = 0
    vmm_set_access_calls = 0
    vmm_api_ms = 0.0
    warnings: list[str] = []
    if has_driver and _has_table(con, "StringIds"):
        for nm, cnt, ns in con.execute(
            "SELECT s.value, COUNT(*), COALESCE(SUM(d.end - d.start), 0) "
            "FROM CUPTI_ACTIVITY_KIND_DRIVER d JOIN StringIds s ON d.nameId = s.id "
            "WHERE d.start >= ? AND d.start < ? GROUP BY s.value",
            (trace_t0, active_w0),
        ):
            n = str(nm or "")
            c, ms = int(cnt), float(ns) / 1e6
            if _api_match(n, "cuMemCreate"):
                vmm_create_calls += c
                vmm_api_ms += ms
            elif _api_match(n, "cuMemMap"):
                vmm_map_calls += c
                vmm_api_ms += ms
            elif _api_match(n, "cuMemSetAccess"):
                vmm_set_access_calls += c
                vmm_api_ms += ms
    elif not has_driver:
        warnings.append("CUPTI_ACTIVITY_KIND_DRIVER table missing (VMM ioctl counts unavailable)")

    load_and_capture_ms = max(0.0, (active_w0 - trace_t0) / 1e6)
    return {
        "trace_t0_ns": trace_t0,
        "startup_window_ms": round(max(0.0, (active_w0 - trace_t0) / 1e6), 3),
        "load_and_capture_ms": round(load_and_capture_ms, 3),
        "host_register_calls": host_register_calls,
        "host_register_ms": round(host_register_ms, 3),
        "has_driver_table": has_driver,
        "vmm_create_calls": vmm_create_calls,
        "vmm_map_calls": vmm_map_calls,
        "vmm_set_access_calls": vmm_set_access_calls,
        "vmm_api_ms": round(vmm_api_ms, 3),
        "warnings": warnings,
    }


def _in_spans(ts: int, spans: list[tuple[int, int]], starts: list[int]) -> bool:
    idx = bisect_right(starts, ts) - 1
    return idx >= 0 and ts <= spans[idx][1]


def _clip_to_spans(s: int, e: int, spans: list[tuple[int, int]], starts: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    idx = max(0, bisect_right(starts, s) - 1)
    while idx < len(spans) and spans[idx][0] < e:
        lo = max(s, spans[idx][0])
        hi = min(e, spans[idx][1])
        if hi > lo:
            out.append((lo, hi))
        idx += 1
    return out


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _query_nvtx_spans(con: sqlite3.Connection, range_name: str) -> list[tuple[int, int]]:
    if not range_name or not _has_table(con, "NVTX_EVENTS"):
        return []
    cols = _cols(con, "NVTX_EVENTS")
    if not {"start", "end"} <= cols:
        return []
    spans: list[tuple[int, int]] = []
    if "text" in cols:
        spans.extend(
            (int(s), int(e))
            for s, e in con.execute(
                "SELECT start, end FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL AND end > start", (range_name,)
            )
        )
    if "textId" in cols and _has_table(con, "StringIds"):
        spans.extend(
            (int(s), int(e))
            for s, e in con.execute(
                "SELECT n.start, n.end FROM NVTX_EVENTS n JOIN StringIds s ON n.textId=s.id "
                "WHERE s.value=? AND n.end IS NOT NULL AND n.end > n.start",
                (range_name,),
            )
        )
    return _merge_intervals(spans)


def _trace_bounds_ns(con: sqlite3.Connection) -> tuple[int, int]:
    lo: int | None = None
    hi: int | None = None
    for tbl in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_MEMCPY", "NVTX_EVENTS"):
        if not _has_table(con, tbl) or not {"start", "end"} <= _cols(con, tbl):
            continue
        row = con.execute(
            f"SELECT MIN(start), MAX(end) FROM {tbl} WHERE start IS NOT NULL AND end IS NOT NULL AND end >= start"
        ).fetchone()
        if row and row[0] is not None and row[1] is not None:
            lo = int(row[0]) if lo is None else min(lo, int(row[0]))
            hi = int(row[1]) if hi is None else max(hi, int(row[1]))
    return (0, 0) if lo is None or hi is None else (lo, hi)


def _resolve_memcpy_enums(con: sqlite3.Connection) -> tuple[int, int]:
    htod_kind, pageable_kind = 1, 0
    if _has_table(con, "ENUM_CUDA_MEMCPY_OPER"):
        hit = con.execute("SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name='CUDA_MEMCPY_KIND_HTOD'").fetchone()
        if hit is not None:
            htod_kind = int(hit[0])
    if _has_table(con, "ENUM_CUDA_MEM_KIND"):
        hit = con.execute("SELECT id FROM ENUM_CUDA_MEM_KIND WHERE name='CUDA_MEMOPR_MEMORY_KIND_PAGEABLE'").fetchone()
        if hit is not None:
            pageable_kind = int(hit[0])
    return htod_kind, pageable_kind


def analyze_sqlite(
    sqlite_path: Path,
    *,
    nvtx_range: str | None = "dit_step",
    skip_first_nvtx: int = 0,
    require_nvtx_range: bool = False,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    arch: str | None = None,
    max_cuda_alloc: int = 0,
    max_pageable_h2d: int | None = 0,
    max_device_sync: int = 0,
    max_stream_sync: int | None = None,
    max_event_sync_ms: float | None = None,
    max_live_graph_inst: int = 0,
    max_eager_launches: int | None = None,
    require_graph: bool = True,
    min_gpu_busy_pct: float | None = None,
    max_host_register_ms: float | None = None,
    max_vmm_handles: int | None = None,
    max_load_and_capture_ms: float | None = None,
    strict_startup: bool = False,
) -> dict[str, Any]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")
    if skip_first_nvtx < 0:
        raise ValueError("skip_first_nvtx must be >= 0")

    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        t0, t1 = _trace_bounds_ns(con)
        nvtx_matched = 0
        if window_start_s is not None or window_end_s is not None:
            w0 = t0 + int((window_start_s or 0.0) * 1e9)
            w1 = t0 + int(window_end_s * 1e9) if window_end_s is not None else t1
            if w1 < w0:
                raise ValueError(f"window_end_s ({window_end_s}) < window_start_s ({window_start_s})")
            spans, window_mode = [(w0, w1)], "explicit_window"
        elif nvtx_range:
            raw_spans = _query_nvtx_spans(con, nvtx_range)
            nvtx_matched = len(raw_spans)
            if raw_spans:
                if skip_first_nvtx >= len(raw_spans):
                    raise ValueError(f"skip_first_nvtx={skip_first_nvtx} >= matched NVTX ranges ({len(raw_spans)}) for '{nvtx_range}'")
                spans, window_mode = raw_spans[skip_first_nvtx:], f"nvtx:{nvtx_range}"
            elif require_nvtx_range:
                raise ValueError(f"NVTX range '{nvtx_range}' not found in {sqlite_path}")
            else:
                spans, window_mode = [(t0, t1)], "full_trace_fallback"
        else:
            spans, window_mode = [(t0, t1)], "full_trace"

        starts = [s for s, _ in spans]
        span_min, span_max = spans[0][0], spans[-1][1]
        detected_arch = _detect_gpu_arch(con, arch)
        startup = _analyze_startup(con, span_min)
        is_nvtx_mode = window_mode.startswith("nvtx:")
        has_strings = _has_table(con, "StringIds")

        api = {k: 0 for k, _ in API_MATCHERS}
        api_ms = {f"{k}_ms": 0.0 for k, _ in API_MATCHERS}
        has_rt = _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME") and has_strings
        corr_ids: set[int] = set()
        use_corr = False
        if has_rt:
            rt_cols = _cols(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
            has_rt_corr = "correlationId" in rt_cols
            use_corr = is_nvtx_mode and has_rt_corr
            c_expr = "r.correlationId" if has_rt_corr else "NULL"
            for s, e, nm, cid in con.execute(
                f"SELECT r.start, r.end, s.value, {c_expr} FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id WHERE r.start >= ? AND r.start <= ?",
                (span_min, span_max),
            ):
                si, ei = int(s), int(e)
                if not _in_spans(si, spans, starts):
                    continue
                if use_corr and cid is not None:
                    corr_ids.add(int(cid))
                name = str(nm or "")
                dur_ms = max(0, ei - si) / 1e6
                for key, bases in API_MATCHERS:
                    if any(_api_match(name, b) for b in bases):
                        api[key] += 1
                        api_ms[f"{key}_ms"] += dur_ms
                        break

        krows: list[tuple[int, int, str, int]] = []
        if _has_table(con, "CUPTI_ACTIVITY_KIND_KERNEL"):
            kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = "shortName" if "shortName" in kcols else ("demangledName" if "demangledName" in kcols else None)
            gid_expr = "COALESCE(k.graphNodeId, 0)" if "graphNodeId" in kcols else "0"
            k_has_corr = "correlationId" in kcols
            k_use_corr = use_corr and k_has_corr and bool(corr_ids)
            cid_expr = "k.correlationId" if k_has_corr else "NULL"
            join_sql = f"LEFT JOIN StringIds s ON k.{name_col}=s.id" if (name_col and has_strings) else ""
            nm_expr = "COALESCE(s.value, '')" if (name_col and has_strings) else "''"
            if k_use_corr:
                rows_it = con.execute(
                    f"SELECT k.start, k.end, {nm_expr}, {gid_expr}, {cid_expr} FROM CUPTI_ACTIVITY_KIND_KERNEL k {join_sql}"
                )
            else:
                rows_it = con.execute(
                    f"SELECT k.start, k.end, {nm_expr}, {gid_expr}, {cid_expr} FROM CUPTI_ACTIVITY_KIND_KERNEL k {join_sql} "
                    "WHERE k.end >= ? AND k.start <= ?",
                    (span_min, span_max),
                )
            for s, e, nm, gid, cid in rows_it:
                si, ei = int(s), int(e)
                if k_use_corr:
                    if cid is None or int(cid) not in corr_ids:
                        continue
                elif not _clip_to_spans(si, ei, spans, starts):
                    continue
                krows.append((si, ei, str(nm or ""), int(gid)))

        has_memcpy = _has_table(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
        pageable_h2d_count = 0
        pageable_h2d_bytes = 0
        pageable_h2d_ms = 0.0
        if has_memcpy:
            mcols = _cols(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
            if {"start", "end", "copyKind", "srcKind"} <= mcols:
                htod_kind, pageable_kind = _resolve_memcpy_enums(con)
                b_col = "COALESCE(bytes, 0)" if "bytes" in mcols else "0"
                m_has_corr = "correlationId" in mcols
                m_use_corr = use_corr and m_has_corr and bool(corr_ids)
                cid_expr = "correlationId" if m_has_corr else "NULL"
                if m_use_corr:
                    m_rows = con.execute(
                        f"SELECT start, end, {b_col}, {cid_expr} FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=? AND srcKind=?",
                        (htod_kind, pageable_kind),
                    )
                else:
                    m_rows = con.execute(
                        f"SELECT start, end, {b_col}, {cid_expr} FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                        "WHERE start >= ? AND start <= ? AND copyKind=? AND srcKind=?",
                        (span_min, span_max, htod_kind, pageable_kind),
                    )
                for s, e, nb, cid in m_rows:
                    si, ei = int(s), int(e)
                    if m_use_corr:
                        if cid is None or int(cid) not in corr_ids:
                            continue
                    elif not _in_spans(si, spans, starts):
                        continue
                    pageable_h2d_count += 1
                    pageable_h2d_bytes += int(nb or 0)
                    pageable_h2d_ms += max(0, ei - si) / 1e6
    finally:
        con.close()

    kernel_intervals: list[tuple[int, int]] = []
    kernel_stats: dict[str, list[Any]] = {}
    gpu_sum_ns = graph_k = eager_k = 0
    matched_by_corr = use_corr and bool(corr_ids)
    for s, e, nm, gid in krows:
        segs = [(s, e)] if matched_by_corr else _clip_to_spans(s, e, spans, starts)
        dur = sum(max(0, b - a) for a, b in segs)
        gpu_sum_ns += dur
        kernel_intervals.extend(segs)
        graph_k += 1 if gid != 0 else 0
        eager_k += 1 if gid == 0 else 0
        st = kernel_stats.get(nm)
        if st is None:
            kernel_stats[nm] = [dur, 1, 0 if gid != 0 else 1]
        else:
            st[0] += dur
            st[1] += 1
            if gid == 0:
                st[2] += 1

    merged_k = _merge_intervals(kernel_intervals)
    busy_ns = sum(max(0, e - s) for s, e in merged_k)
    nvtx_wall_ns = sum(max(0, e - s) for s, e in spans)
    if matched_by_corr and merged_k:
        gpu_span_ns = merged_k[-1][1] - merged_k[0][0]
        wall_ns = max(nvtx_wall_ns, gpu_span_ns)
        win_lo, win_hi = min(span_min, merged_k[0][0]), max(span_max, merged_k[-1][1])
    else:
        wall_ns = nvtx_wall_ns
        win_lo, win_hi = span_min, span_max

    wall_ms = wall_ns / 1e6
    gpu_sum_ms = gpu_sum_ns / 1e6
    gpu_busy_ms = busy_ns / 1e6
    gpu_busy_pct = min(100.0, (100.0 * busy_ns / wall_ns) if wall_ns > 0 else 0.0)
    top_k = [
        {
            "name": nm or "<unknown>",
            "total_ms": round(st[0] / 1e6, 3),
            "pct_gpu": round((100.0 * st[0] / gpu_sum_ns) if gpu_sum_ns > 0 else 0.0, 2),
            "calls": st[1],
            "eager_calls": st[2],
        }
        for nm, st in sorted(kernel_stats.items(), key=lambda kv: (-kv[1][0], kv[0]))[:10]
    ]

    viols: list[dict[str, str]] = []
    if not has_rt:
        viols.append({"gate": "missing_runtime_table", "detail": "CUPTI_ACTIVITY_KIND_RUNTIME missing from SQLite trace"})
    if max_pageable_h2d is not None and not has_memcpy:
        viols.append({"gate": "missing_memcpy_table", "detail": "CUPTI_ACTIVITY_KIND_MEMCPY missing from SQLite trace"})

    budget_checks: tuple[tuple[str, float | int, float | int | None, str], ...] = (
        ("cuda_alloc", api["cuda_alloc"], max_cuda_alloc, f"cudaMalloc/cudaFree={api['cuda_alloc']} ({api_ms['cuda_alloc_ms']:.2f} ms)"),
        ("pageable_h2d", pageable_h2d_count, max_pageable_h2d if has_memcpy else None, f"pageable H2D memcpy={pageable_h2d_count} ({pageable_h2d_bytes} B, {pageable_h2d_ms:.2f} ms)"),
        ("device_sync", api["device_sync"], max_device_sync, f"cudaDeviceSynchronize={api['device_sync']} ({api_ms['device_sync_ms']:.2f} ms)"),
        ("stream_sync", api["stream_sync"], max_stream_sync, f"cudaStreamSynchronize={api['stream_sync']} ({api_ms['stream_sync_ms']:.2f} ms)"),
        ("event_sync_ms", api_ms["event_sync_ms"], max_event_sync_ms, f"cudaEventSynchronize={api_ms['event_sync_ms']:.2f} ms"),
        ("live_graph_inst", api["live_graph_inst"], max_live_graph_inst, f"live cudaGraphInstantiate*={api['live_graph_inst']} ({api_ms['live_graph_inst_ms']:.2f} ms)"),
        ("eager_launch", api["eager_launch"], max_eager_launches if has_rt else None, f"eager kernel launches={api['eager_launch']}"),
    )
    for gate, val, limit, label in budget_checks:
        if limit is not None and val > limit:
            viols.append({"gate": gate, "detail": f"{label} > max {limit}"})
    if has_rt and require_graph and (krows or api["eager_launch"] > 0) and api["graph_launch"] == 0:
        viols.append({"gate": "graph_inactive", "detail": f"cudaGraphLaunch=0 in active window ({api['eager_launch']} eager launches)"})
    if min_gpu_busy_pct is not None and gpu_busy_pct < min_gpu_busy_pct:
        viols.append({"gate": "gpu_busy_pct", "detail": f"gpu_busy={gpu_busy_pct:.1f}% < min {min_gpu_busy_pct:.1f}%"})
    if strict_startup and not startup["has_driver_table"]:
        viols.append({"gate": "missing_driver_table", "detail": "CUPTI_ACTIVITY_KIND_DRIVER missing under --strict-startup"})
    if max_host_register_ms is not None and startup["host_register_ms"] > max_host_register_ms:
        viols.append({"gate": "startup_host_register_ms", "detail": f"startup cudaHostRegister={startup['host_register_ms']:.2f} ms > max {max_host_register_ms:.2f} ms"})
    if max_vmm_handles is not None and startup["vmm_create_calls"] > max_vmm_handles:
        viols.append({"gate": "startup_vmm_handles", "detail": f"startup cuMemCreate={startup['vmm_create_calls']} > max {max_vmm_handles}"})
    if max_load_and_capture_ms is not None and startup["load_and_capture_ms"] > max_load_and_capture_ms:
        viols.append({"gate": "startup_load_and_capture_ms", "detail": f"load_and_capture={startup['load_and_capture_ms']:.2f} ms > max {max_load_and_capture_ms:.2f} ms"})

    return {
        "sqlite": str(sqlite_path),
        "gpu_arch": detected_arch,
        "startup": startup,
        "window": {
            "mode": window_mode,
            "nvtx_range": nvtx_range or "",
            "nvtx_matched": nvtx_matched,
            "spans": len(spans),
            "correlation_scoped": matched_by_corr,
            "window_start_s": round((win_lo - t0) / 1e9, 4) if t1 >= t0 else 0.0,
            "window_end_s": round((win_hi - t0) / 1e9, 4) if t1 >= t0 else 0.0,
            "wall_ms": round(wall_ms, 3),
        },
        "total_kernels": len(krows),
        "graph_kernels": graph_k,
        "eager_kernels": eager_k,
        "gpu_sum_ms": round(gpu_sum_ms, 3),
        "gpu_busy_ms": round(gpu_busy_ms, 3),
        "gpu_busy_pct": round(gpu_busy_pct, 2),
        "api": {
            **api,
            **{k: round(v, 3) for k, v in api_ms.items()},
            "has_runtime_table": has_rt,
            "has_memcpy_table": has_memcpy,
            "pageable_h2d_count": pageable_h2d_count,
            "pageable_h2d_bytes": pageable_h2d_bytes,
            "pageable_h2d_ms": round(pageable_h2d_ms, 3),
        },
        "top_kernels": top_k,
        "violations": viols,
        "passed": len(viols) == 0,
    }


def compare_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_regress_pct: float = 3.0,
    min_regress_ms: float = 0.05,
) -> dict[str, Any]:
    if not isinstance(baseline, dict) or not isinstance(baseline.get("window"), dict):
        raise ValueError("malformed baseline JSON: missing 'window' object")
    regressions: list[dict[str, Any]] = []
    deltas: dict[str, dict[str, float]] = {}
    for key, cur_v, base_v in (
        ("wall_ms", float(current["window"]["wall_ms"]), float(baseline["window"]["wall_ms"])),
        ("gpu_sum_ms", float(current["gpu_sum_ms"]), float(baseline["gpu_sum_ms"])),
    ):
        diff_ms = cur_v - base_v
        pct = (100.0 * diff_ms / base_v) if base_v > 0.0 else 0.0
        deltas[key] = {"base_ms": round(base_v, 3), "cur_ms": round(cur_v, 3), "diff_ms": round(diff_ms, 3), "pct": round(pct, 2)}
        if base_v > 0.0 and diff_ms >= min_regress_ms and pct > max_regress_pct:
            regressions.append({"metric": key, "detail": f"{key} regressed +{pct:.2f}% (+{diff_ms:.3f} ms: {base_v:.3f} -> {cur_v:.3f} ms) > max {max_regress_pct:.2f}%"})
    return {"deltas": deltas, "regressions": regressions, "passed": len(regressions) == 0}


def format_report(r: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    w, a = r["window"], r["api"]
    st = r.get("startup") or {}
    lines = [
        f"SQLite     : {r['sqlite']} (arch={r.get('gpu_arch', 'unknown')})",
        f"Window     : mode={w['mode']} [{w['window_start_s']:.3f}s .. {w['window_end_s']:.3f}s] spans={w['spans']} wall={w['wall_ms']:.2f} ms",
        f"GPU        : kernels={r['total_kernels']} (graph={r['graph_kernels']}, eager={r['eager_kernels']}) | gpu_sum={r['gpu_sum_ms']:.2f} ms | busy={r['gpu_busy_pct']:.1f}% ({r['gpu_busy_ms']:.2f} ms)",
        (
            f"CUDA API   : graph={a['graph_launch']} ({a['graph_launch_ms']:.2f} ms) | eager={a['eager_launch']} | "
            f"inst={a['live_graph_inst']} | alloc={a['cuda_alloc']} ({a['cuda_alloc_ms']:.2f} ms) | "
            f"pageable_h2d={a['pageable_h2d_count']} ({a['pageable_h2d_bytes']} B, {a['pageable_h2d_ms']:.2f} ms) | "
            f"dev_sync={a['device_sync']} | stream_sync={a['stream_sync']} | ev_sync={a['event_sync']} ({a['event_sync_ms']:.2f} ms)"
        ),
    ]
    if st:
        lines.append(
            f"Startup    : load+capture={st.get('load_and_capture_ms', 0.0):.2f} ms | "
            f"host_reg={st.get('host_register_calls', 0)} ({st.get('host_register_ms', 0.0):.2f} ms) | "
            f"vmm=create:{st.get('vmm_create_calls', 0)}/map:{st.get('vmm_map_calls', 0)}/access:{st.get('vmm_set_access_calls', 0)} ({st.get('vmm_api_ms', 0.0):.2f} ms)"
        )
    if r["top_kernels"]:
        lines.append("\nTop Kernels:")
        for k in r["top_kernels"][:5]:
            lines.append(f"  {k['name'][:56]:<56} {k['total_ms']:8.2f} ms ({k['pct_gpu']:5.1f}%) calls={k['calls']} eager={k['eager_calls']}")
    if diff is not None:
        lines.append("\nBaseline Diff:")
        for metric, d in diff["deltas"].items():
            lines.append(f"  {metric:<12} base={d['base_ms']:.3f} ms -> cur={d['cur_ms']:.3f} ms ({d['diff_ms']:+.3f} ms, {d['pct']:+.2f}%)")
        for reg in diff["regressions"]:
            lines.append(f"  REGRESSION: {reg['detail']}")
    lines.append(f"\nViolations ({len(r['violations'])}):" if r["violations"] else "\nBudget Gate: PASS (0 violations)")
    for v in r["violations"]:
        lines.append(f"  - [{v['gate']}] {v['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nsight Systems SQLite fast-path budget gate for tela")
    ap.add_argument("--sqlite", required=True, help="Path to nsys exported .sqlite trace")
    ap.add_argument("--nvtx-range", default="dit_step", help="NVTX range name to scope (default: dit_step; empty for full trace)")
    ap.add_argument("--skip-first-nvtx", type=int, default=0, help="Skip first N matched NVTX ranges")
    ap.add_argument("--require-nvtx-range", action="store_true", help="Fail if --nvtx-range is missing from NVTX_EVENTS")
    ap.add_argument("--window-start-s", type=float, default=None)
    ap.add_argument("--window-end-s", type=float, default=None)
    ap.add_argument("--max-cuda-alloc", type=int, default=0)
    ap.add_argument("--max-pageable-h2d", type=int, default=0)
    ap.add_argument("--max-device-sync", type=int, default=0)
    ap.add_argument("--max-stream-sync", type=int, default=None)
    ap.add_argument("--max-event-sync-ms", type=float, default=None)
    ap.add_argument("--max-live-graph-inst", type=int, default=0)
    ap.add_argument("--max-eager-launches", type=int, default=None)
    ap.add_argument("--no-require-graph", action="store_true")
    ap.add_argument("--min-gpu-busy-pct", type=float, default=None)
    ap.add_argument("--arch", default=None, help="Optional GPU arch override (e.g. sm_89)")
    ap.add_argument("--max-host-register-ms", type=float, default=None)
    ap.add_argument("--max-vmm-handles", type=int, default=None)
    ap.add_argument("--max-load-and-capture-ms", type=float, default=None)
    ap.add_argument("--strict-startup", action="store_true")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--save-baseline", default=None)
    ap.add_argument("--max-regress-pct", type=float, default=3.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)

    try:
        rep = analyze_sqlite(
            Path(a.sqlite),
            nvtx_range=a.nvtx_range,
            skip_first_nvtx=a.skip_first_nvtx,
            require_nvtx_range=a.require_nvtx_range,
            window_start_s=a.window_start_s,
            window_end_s=a.window_end_s,
            max_cuda_alloc=a.max_cuda_alloc,
            max_pageable_h2d=a.max_pageable_h2d if a.max_pageable_h2d >= 0 else None,
            max_device_sync=a.max_device_sync,
            max_stream_sync=a.max_stream_sync,
            max_event_sync_ms=a.max_event_sync_ms,
            max_live_graph_inst=a.max_live_graph_inst,
            max_eager_launches=a.max_eager_launches,
            require_graph=not a.no_require_graph,
            min_gpu_busy_pct=a.min_gpu_busy_pct,
            arch=a.arch,
            max_host_register_ms=a.max_host_register_ms,
            max_vmm_handles=a.max_vmm_handles,
            max_load_and_capture_ms=a.max_load_and_capture_ms,
            strict_startup=a.strict_startup,
        )
        diff: dict[str, Any] | None = None
        if a.baseline:
            base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
            diff = compare_baseline(rep, base, max_regress_pct=a.max_regress_pct)
            rep["baseline_diff"] = diff
            if not diff["passed"]:
                rep["passed"] = False
    except (FileNotFoundError, ValueError, KeyError, TypeError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if a.save_baseline:
        Path(a.save_baseline).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(format_report(rep, diff))
    return 1 if (a.strict and not rep["passed"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
