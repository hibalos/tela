#!/usr/bin/env python3
"""Self-tests for scripts/check_nsys_budget.py; no GPU or Nsight CLI required."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_nsys_budget as cnb  # noqa: E402


def _make_nsys_db(
    path: Path,
    *,
    kernels: list[tuple[int, int, str, int, int]],
    runtimes: list[tuple[int, int, str, int]],
    memcpys: list[tuple[int, int, int, int, int, int]] | None = None,
    nvtx_ranges: list[tuple[int, int, str]] | None = None,
    use_nvtx_text_id: bool = False,
    omit_runtime_table: bool = False,
    omit_memcpy_table: bool = False,
) -> Path:
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, shortName INTEGER, graphNodeId INTEGER, correlationId INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES
            (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device'),
            (2, 'CUDA_MEMCPY_KIND_DTOH', 'Device-to-Host'),
            (8, 'CUDA_MEMCPY_KIND_DTOD', 'Device-to-Device');
        INSERT INTO ENUM_CUDA_MEM_KIND VALUES
            (0, 'CUDA_MEMOPR_MEMORY_KIND_PAGEABLE', 'Pageable'),
            (1, 'CUDA_MEMOPR_MEMORY_KIND_PINNED', 'Pinned'),
            (2, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE', 'Device');
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        """
    )
    if not omit_runtime_table:
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER)")
    if not omit_memcpy_table:
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER, srcKind INTEGER, correlationId INTEGER)")

    str_map: dict[str, int] = {}

    def sid(val: str) -> int:
        if val not in str_map:
            idx = len(str_map) + 1
            str_map[val] = idx
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (idx, val))
        return str_map[val]

    for s, e, kname, gid, cid in kernels:
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (s, e, sid(kname), gid, cid))
    if not omit_runtime_table:
        for s, e, api, cid in runtimes:
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", (s, e, sid(api), cid))
    if not omit_memcpy_table:
        for s, e, nbytes, ckind, skind, cid in memcpys or []:
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?, ?)", (s, e, nbytes, ckind, skind, cid))
    for s, e, label in nvtx_ranges or []:
        if use_nvtx_text_id:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?)", (s, e, sid(label)))
        else:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)", (s, e, label))
    con.commit()
    con.close()
    return path


def _build_dit_trace(
    path: Path,
    *,
    steps: int = 3,
    step_ms: int = 10,
    extra_step_apis: list[tuple[str, int]] | None = None,
    extra_step_memcpys: list[tuple[int, int, int]] | None = None,
    include_cold_encode_alloc: bool = True,
    use_graph: bool = True,
    use_nvtx_text_id: bool = False,
) -> Path:
    t = 1_000_000_000
    cid = 100
    kernels: list[tuple[int, int, str, int, int]] = []
    runtimes: list[tuple[int, int, str, int]] = []
    memcpys: list[tuple[int, int, int, int, int, int]] = []
    nvtx: list[tuple[int, int, str]] = []

    if include_cold_encode_alloc:
        nvtx.append((t, t + 5_000_000, "encode"))
        cid += 1
        runtimes.append((t + 100_000, t + 500_000, "cudaMalloc_v3020", cid))
        cid += 1
        runtimes.append((t + 550_000, t + 590_000, "cudaMemcpyAsync", cid))
        memcpys.append((t + 600_000, t + 700_000, 4096, 1, 0, cid))
        t += 10_000_000

    for st in range(steps):
        s0 = t
        s1 = t + step_ms * 1_000_000
        nvtx.append((s0, s1, "dit_step"))
        cid += 1
        if use_graph:
            runtimes.append((s0 + 10_000, s0 + 50_000, "cudaGraphLaunch_v10000", cid))
            kernels.append((s0 + 100_000, s0 + (step_ms - 1) * 1_000_000, "int8_gemm_kernel", 42, cid))
        else:
            runtimes.append((s0 + 10_000, s0 + 30_000, "cudaLaunchKernel_v7000", cid))
            kernels.append((s0 + 100_000, s0 + (step_ms - 1) * 1_000_000, "int8_gemm_kernel", 0, cid))
        cid += 1
        runtimes.append((s0 + 4_000, s0 + 6_000, "cudaMemcpyAsync", cid))
        memcpys.append((s0 + 5_000, s0 + 8_000, 512, 1, 1, cid))
        if st == steps - 1:
            for api, us in extra_step_apis or []:
                cid += 1
                runtimes.append((s0 + 200_000, s0 + 200_000 + us * 1000, api, cid))
            for nb, ck, sk in extra_step_memcpys or []:
                cid += 1
                runtimes.append((s0 + 280_000, s0 + 290_000, "cudaMemcpyAsync", cid))
                memcpys.append((s0 + 300_000, s0 + 350_000, nb, ck, sk, cid))
        t = s1 + 1_000_000

    return _make_nsys_db(
        path, kernels=kernels, runtimes=runtimes, memcpys=memcpys, nvtx_ranges=nvtx, use_nvtx_text_id=use_nvtx_text_id
    )


def test_clean_dit_step_ignores_cold_encode_allocs() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_clean_") as td:
        db = _build_dit_trace(Path(td) / "clean.sqlite", steps=3, include_cold_encode_alloc=True)
        rep = cnb.analyze_sqlite(db)
        assert rep["passed"], f"expected clean pass, got {rep['violations']}"
        assert rep["window"]["mode"] == "nvtx:dit_step"
        assert rep["window"]["correlation_scoped"] is True
        assert rep["api"]["cuda_alloc"] == 0
        assert rep["api"]["pageable_h2d_count"] == 0
        assert rep["api"]["graph_launch"] == 3
        assert rep["gpu_busy_pct"] <= 100.0
        assert cnb.main(["--sqlite", str(db), "--strict"]) == 0

        db_tid = _build_dit_trace(Path(td) / "clean_tid.sqlite", steps=2, use_nvtx_text_id=True)
        assert cnb.main(["--sqlite", str(db_tid), "--require-nvtx-range", "--strict"]) == 0


def test_deferred_sync_correlation_id_catches_async_gpu_work_after_nvtx() -> None:
    """CPU NVTX range closes in 50 us while GPU kernel + pageable H2D execute 10 ms later."""
    with tempfile.TemporaryDirectory(prefix="nsys_corr_") as td:
        t0 = 1_000_000_000
        db = _make_nsys_db(
            Path(td) / "deferred.sqlite",
            nvtx_ranges=[(t0, t0 + 50_000, "dit_step")],  # 50 us CPU launch window
            runtimes=[
                (t0 + 5_000, t0 + 15_000, "cudaMemcpyAsync", 501),
                (t0 + 20_000, t0 + 40_000, "cudaGraphLaunch_v10000", 502),
            ],
            # GPU work executes 10 ms AFTER CPU dit_step NVTX range already closed!
            memcpys=[(t0 + 10_000_000, t0 + 10_200_000, 256, 1, 0, 501)],
            kernels=[(t0 + 10_200_000, t0 + 19_200_000, "int8_gemm_kernel", 77, 502)],
        )
        rep = cnb.analyze_sqlite(db)
        assert rep["window"]["correlation_scoped"] is True
        assert rep["total_kernels"] == 1, rep
        assert rep["api"]["pageable_h2d_count"] == 1, rep
        assert rep["api"]["pageable_h2d_bytes"] == 256, rep
        assert 0.0 < rep["gpu_busy_pct"] <= 100.0, rep["gpu_busy_pct"]
        assert any(v["gate"] == "pageable_h2d" for v in rep["violations"]), rep["violations"]
        assert cnb.main(["--sqlite", str(db), "--strict"]) == 1


def test_catches_cuda_alloc_pageable_h2d_sync_and_live_inst() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_bad_") as td:
        db = _build_dit_trace(
            Path(td) / "broken.sqlite",
            steps=3,
            extra_step_apis=[
                ("cudaMalloc_v3020", 400),
                ("cudaFree_v3020", 200),
                ("cudaDeviceSynchronize", 150),
                ("cudaStreamSynchronize", 80),
                ("cudaGraphInstantiateWithFlags", 900),
            ],
            extra_step_memcpys=[(64, 1, 0), (128, 1, 0)],
        )
        rep = cnb.analyze_sqlite(db, max_stream_sync=0)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"cuda_alloc", "pageable_h2d", "device_sync", "stream_sync", "live_graph_inst"} <= gates, gates
        assert rep["api"]["pageable_h2d_bytes"] == 192
        assert cnb.main(["--sqlite", str(db), "--max-stream-sync", "0", "--strict"]) == 1
        assert cnb.main(["--sqlite", str(db)]) == 0


def test_graph_inactive_and_missing_cupti_tables_fail_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_tables_") as td:
        eager_db = _build_dit_trace(Path(td) / "eager.sqlite", steps=2, use_graph=False)
        rep = cnb.analyze_sqlite(eager_db, max_eager_launches=1)
        assert {"graph_inactive", "eager_launch"} <= {v["gate"] for v in rep["violations"]}
        assert cnb.main(["--sqlite", str(eager_db), "--strict"]) == 1
        assert cnb.main(["--sqlite", str(eager_db), "--no-require-graph", "--strict"]) == 0

        no_rt_db = _make_nsys_db(
            Path(td) / "no_rt.sqlite",
            kernels=[(1_000, 5_000, "k", 1, 1)],
            runtimes=[],
            omit_runtime_table=True,
            omit_memcpy_table=True,
        )
        rep_no_rt = cnb.analyze_sqlite(no_rt_db)
        gates = {v["gate"] for v in rep_no_rt["violations"]}
        assert {"missing_runtime_table", "missing_memcpy_table"} <= gates, gates
        assert cnb.main(["--sqlite", str(no_rt_db), "--strict"]) == 1


def test_skip_first_nvtx_and_explicit_window_clipping() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_win_") as td:
        db = _build_dit_trace(Path(td) / "warmup.sqlite", steps=3, include_cold_encode_alloc=False)
        con = sqlite3.connect(str(db))
        sid = con.execute("SELECT MAX(id) FROM StringIds").fetchone()[0] + 1
        con.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, "cudaGraphInstantiate_v12000"))
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", (1_000_500_000, 1_000_900_000, sid, 999))
        con.commit()
        con.close()

        assert cnb.main(["--sqlite", str(db), "--strict"]) == 1
        assert cnb.main(["--sqlite", str(db), "--skip-first-nvtx", "1", "--strict"]) == 0
        rep_win = cnb.analyze_sqlite(db, window_start_s=0.011, window_end_s=0.035)
        assert rep_win["passed"] and rep_win["gpu_busy_pct"] <= 100.0


def test_baseline_save_compare_and_malformed_errors() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_base_") as td:
        base_db = _build_dit_trace(Path(td) / "base.sqlite", steps=3, step_ms=10)
        slow_db = _build_dit_trace(Path(td) / "slow.sqlite", steps=3, step_ms=12)
        base_json = Path(td) / "base.json"
        bad_json = Path(td) / "bad.json"
        bad_shape_json = Path(td) / "bad_shape.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        bad_shape_json.write_text('{"window": {}}', encoding="utf-8")

        assert cnb.main(["--sqlite", str(base_db), "--save-baseline", str(base_json), "--strict"]) == 0
        assert cnb.main(["--sqlite", str(base_db), "--baseline", str(base_json), "--strict"]) == 0
        assert cnb.main(["--sqlite", str(slow_db), "--baseline", str(base_json), "--max-regress-pct", "3.0", "--strict"]) == 1
        assert cnb.main(["--sqlite", str(base_db), "--baseline", str(bad_json), "--strict"]) == 2
        assert cnb.main(["--sqlite", str(base_db), "--baseline", str(bad_shape_json), "--strict"]) == 2
        assert cnb.main(["--sqlite", str(Path(td) / "missing.sqlite")]) == 2
        assert cnb.main(["--sqlite", str(base_db), "--nvtx-range", "missing_range", "--require-nvtx-range"]) == 2


def test_startup_vmm_host_register_and_arch_detection() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_startup_") as td:
        db = Path(td) / "startup.sqlite"
        con = sqlite3.connect(db)
        try:
            con.executescript(
                """
                CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE TARGET_INFO_GPU (computeCapabilityMajor INTEGER, computeCapabilityMinor INTEGER);
                CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start INTEGER, end INTEGER, nameId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER, graphNodeId INTEGER, correlationId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, srcKind INTEGER, bytes INTEGER, correlationId INTEGER);
                """
            )
            con.execute("INSERT INTO TARGET_INFO_GPU VALUES (8, 9)")
            con.executemany(
                "INSERT INTO StringIds VALUES (?, ?)",
                [(1, "cudaHostRegister"), (2, "cuMemCreate"), (3, "cuMemMap"), (4, "cuMemSetAccess"),
                 (5, "cudaGraphLaunch"), (6, "int8_gemm_kernel")],
            )
            # Startup phase [0ms..50ms] before dit_step [50ms..70ms]
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1000000, 16000000, 1, 1)")
            con.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (?, ?, ?)",
                [(20000000, 21000000, 2), (21000000, 22000000, 2), (22000000, 23000000, 3), (23000000, 24000000, 4)],
            )
            con.execute("INSERT INTO NVTX_EVENTS VALUES (50000000, 70000000, 'dit_step', NULL)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (51000000, 51100000, 5, 10)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (51200000, 69000000, 6, 42, 10)")
            con.commit()
        finally:
            con.close()

        rep = cnb.analyze_sqlite(db, strict_startup=True)
        assert rep["passed"], rep
        assert rep["gpu_arch"] == "sm_89", rep["gpu_arch"]
        st = rep["startup"]
        assert st["host_register_calls"] == 1 and st["host_register_ms"] == 15.0, st
        assert st["vmm_create_calls"] == 2 and st["vmm_map_calls"] == 1 and st["vmm_set_access_calls"] == 1, st
        assert st["has_driver_table"] is True and st["load_and_capture_ms"] == 49.0, st

        rep_fail = cnb.analyze_sqlite(db, max_host_register_ms=5.0, max_vmm_handles=1, max_load_and_capture_ms=20.0)
        gates = {v["gate"] for v in rep_fail["violations"]}
        assert gates == {"startup_host_register_ms", "startup_vmm_handles", "startup_load_and_capture_ms"}, gates


def main() -> int:
    test_clean_dit_step_ignores_cold_encode_allocs()
    test_deferred_sync_correlation_id_catches_async_gpu_work_after_nvtx()
    test_catches_cuda_alloc_pageable_h2d_sync_and_live_inst()
    test_graph_inactive_and_missing_cupti_tables_fail_closed()
    test_skip_first_nvtx_and_explicit_window_clipping()
    test_baseline_save_compare_and_malformed_errors()
    test_startup_vmm_host_register_and_arch_detection()
    print("PASS test_check_nsys_budget (7/7)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
