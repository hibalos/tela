#!/usr/bin/env python3
"""Unit tests for scripts/check_allocation_trace.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_allocation_trace as cat  # noqa: E402


VALID_TRACE = """
trace begin
trace granule 0 2097152 1 0 0
trace reserve 0 4294967296 8388608 2097152 0 0
trace create 0 100 2097152 1 1 0 0
trace map 0 4294967296 2097152 0 100 0
trace access 0 4294967296 2097152 1 1 0 3
trace malloc 0 8589934592 262144
trace mmap 0 140000000000 65536 0 0 0
trace pin 0 140000000000 65536 1
trace hot_begin
trace copy 0 8589934592 140000000000 65536 1 99
trace copy 0 85899999999 8589934592 65536 3 99
trace hot_end
trace unpin 0 140000000000
trace munmap 0 140000000000 65536
trace free 0 8589934592
trace unmap 0 4294967296 2097152
trace release 0 100
trace unreserve 0 4294967296 8388608
trace end
"""


class CheckAllocationTraceTest(unittest.TestCase):
    def test_valid_cold_and_hot_trace(self) -> None:
        events = cat.read_events(VALID_TRACE)
        report = cat.TraceVerifier(events).verify()
        self.assertEqual(report["hot_windows"], 1)
        self.assertEqual(report["hot_ops"], {"copy": 2})
        self.assertEqual(report["peaks"]["device"]["bytes"], 2097152 + 262144)
        self.assertEqual(report["peaks"]["pinned"]["bytes"], 65536)

    def test_hot_window_rejects_malloc_free_drain_mmap(self) -> None:
        for bad_line in (
            "trace malloc 0 999999 4096",
            "trace free 0 999999",
            "trace drain 0",
            "trace fence 0 99",
            "trace truncate 0 3 4096",
            "trace write 0 3 0 4096",
            "trace mmap 0 150000000000 4096 0 0 0",
            "trace pin 0 150000000000 4096 1",
        ):
            with self.subTest(bad_line=bad_line):
                bad = VALID_TRACE.replace("trace hot_end", f"{bad_line}\ntrace hot_end")
                with self.assertRaisesRegex(ValueError, "forbidden syscall"):
                    cat.TraceVerifier(cat.read_events(bad)).verify()

    def test_detects_leaked_resource(self) -> None:
        leaked = VALID_TRACE.replace("trace free 0 8589934592\n", "")
        with self.assertRaisesRegex(ValueError, "leaked live resources"):
            cat.TraceVerifier(cat.read_events(leaked)).verify()

    def test_detects_overlapping_allocations(self) -> None:
        overlap = VALID_TRACE.replace(
            "trace malloc 0 8589934592 262144",
            "trace malloc 0 8589934592 262144\ntrace malloc 0 8589934600 4096",
        )
        with self.assertRaisesRegex(ValueError, "overlapping"):
            cat.TraceVerifier(cat.read_events(overlap)).verify()

    def test_munmap_prefix_suffix_trim_and_middle_split(self) -> None:
        # Prefix + suffix trim (os::alloc_host_huge 2 MiB alignment trimming) + file-backed middle split.
        trace = VALID_TRACE.replace(
            "trace mmap 0 140000000000 65536 0 0 0",
            "\n".join(
                [
                    "trace mmap 0 140000000000 65536 0 0 0",
                    # Anonymous 6 MiB mapping trimmed at prefix (1 MiB) and suffix (1 MiB), leaving 4 MiB aligned middle.
                    "trace mmap 0 200000000000 6291456 0 0 0",
                    "trace munmap 0 200000000000 1048576",
                    "trace munmap 0 200005242880 1048576",
                    # File-backed 3 MiB mapping split by unmapping the middle 1 MiB.
                    "trace mmap 0 300000000000 3145728 0 1 42",
                    "trace munmap 0 300001048576 1048576",
                    # Re-mapping the vacated middle must succeed without overlap.
                    "trace mmap 0 300001048576 1048576 0 0 0",
                ]
            ),
        ).replace(
            "trace munmap 0 140000000000 65536",
            "\n".join(
                [
                    "trace munmap 0 140000000000 65536",
                    "trace munmap 0 200001048576 4194304",
                    "trace munmap 0 300000000000 1048576",
                    "trace munmap 0 300001048576 1048576",
                    "trace munmap 0 300002097152 1048576",
                ]
            ),
        )
        report = cat.TraceVerifier(cat.read_events(trace)).verify()
        self.assertEqual(report["hot_windows"], 1)

        # Forgetting to free the remaining suffix after a middle split must still fail as a leak.
        leaked_suffix = trace.replace("trace munmap 0 300002097152 1048576\n", "")
        with self.assertRaisesRegex(ValueError, "leaked live resources"):
            cat.TraceVerifier(cat.read_events(leaked_suffix)).verify()

        # Forgetting to trim the unaligned suffix must still fail as a leak.
        leaked_tail = trace.replace("trace munmap 0 200005242880 1048576\n", "")
        with self.assertRaisesRegex(ValueError, "leaked live resources"):
            cat.TraceVerifier(cat.read_events(leaked_tail)).verify()


if __name__ == "__main__":
    unittest.main()
