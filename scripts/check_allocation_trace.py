#!/usr/bin/env python3
"""Verify Linux --wrap= allocation, VMM mapping, pin parity, and hot-window zero-syscall law."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FORBIDDEN_HOT_OPS = frozenset(
    {
        "malloc",
        "free",
        "drain",
        "fence",
        "mmap",
        "munmap",
        "truncate",
        "write",
        "reserve",
        "unreserve",
        "create",
        "map",
        "unmap",
        "release",
        "pin",
        "unpin",
        "host",
        "unhost",
    }
)


def read_events(text: str) -> list[tuple[str, tuple[int, ...]]]:
    events: list[tuple[str, tuple[int, ...]]] = []
    for line in text.splitlines():
        if not line.startswith("trace "):
            continue
        _, name, *fields = line.split()
        values = tuple(int(v) for v in fields)
        if any(not 0 <= v < 2**64 for v in values):
            raise ValueError(f"invalid u64 field at event {len(events) + 1}")
        events.append((name, values))
    return events


class TraceVerifier:
    def __init__(self, events: list[tuple[str, tuple[int, ...]]]):
        self.events = events
        self.live: dict[str, dict[int, tuple[int, int, int]]] = {}
        self.peaks: dict[str, dict[str, object]] = {}
        self.counts: dict[str, int] = {}
        self.hot_counts: dict[str, int] = {}
        self.hot_windows = 0

    def _acquire(self, kind: str, identity: int, size: int, idx: int) -> None:
        if identity == 0 or size == 0:
            raise ValueError(f"zero identity/size for {kind} at event {idx}")
        end = identity + (1 if kind == "handles" else size)
        if end > 2**64:
            raise ValueError(f"overflowing range for {kind} at event {idx}")
        shared = ("reservations", "buffers", "anonymous", "mapped_host", "file")
        for key in shared if kind in shared else (kind,):
            for start, (old_end, _, _) in self.live.get(key, {}).items():
                if identity < old_end and start < end:
                    raise ValueError(f"overlapping {key} and {kind} at event {idx}")
        self.live.setdefault(kind, {})[identity] = (end, size, idx)
        groups = {
            "device": ("handles", "buffers"),
            "host": ("anonymous", "mapped_host"),
            "pinned": ("pins", "mapped_host"),
            "virtual": ("reservations",),
            "file_map": ("file",),
        }
        for group, kinds in groups.items():
            if kind not in kinds:
                continue
            active = [entry for k in kinds for entry in self.live.get(k, {}).values()]
            total = sum(sz for _, sz, _ in active)
            if total > int(self.peaks.get(group, {}).get("bytes", 0)):
                self.peaks[group] = {
                    "bytes": total,
                    "event": idx,
                    "live_count": len(active),
                }

    def _release(self, kind: str, identity: int, idx: int) -> None:
        if identity == 0:
            return
        if self.live.get(kind, {}).pop(identity, None) is None:
            raise ValueError(f"released missing {kind} ({identity:#x}) at event {idx}")

    def _unmap_range(self, ptr: int, size: int, idx: int) -> None:
        if ptr == 0 or size == 0:
            return
        end = ptr + size
        if end > 2**64:
            raise ValueError(f"overflowing range for munmap at event {idx}")
        for kind in ("file", "anonymous"):
            live_kind = self.live.get(kind)
            if not live_kind:
                continue
            for start, (old_end, _old_size, orig_idx) in list(live_kind.items()):
                if ptr >= old_end or start >= end:
                    continue
                del live_kind[start]
                if start < ptr:
                    live_kind[start] = (ptr, ptr - start, orig_idx)
                if end < old_end:
                    live_kind[end] = (old_end, old_end - end, orig_idx)

    def verify(self) -> dict[str, object]:
        if not self.events or self.events[0][0] != "begin" or self.events[-1][0] != "end":
            raise ValueError("trace must start with 'begin' and finish with 'end'")

        in_hot = False
        for idx, (op, vals) in enumerate(self.events, start=1):
            self.counts[op] = self.counts.get(op, 0) + 1
            if op == "hot_begin":
                if in_hot:
                    raise ValueError(f"nested hot_begin at event {idx}")
                in_hot = True
                self.hot_windows += 1
                continue
            if op == "hot_end":
                if not in_hot:
                    raise ValueError(f"unmatched hot_end at event {idx}")
                in_hot = False
                continue

            if in_hot:
                self.hot_counts[op] = self.hot_counts.get(op, 0) + 1
                if op in FORBIDDEN_HOT_OPS:
                    raise ValueError(f"forbidden syscall '{op}' inside hot window at event {idx}")

            if op in {"begin", "end"}:
                continue

            code = vals[0]
            if code != 0:
                continue

            if op == "reserve":
                self._acquire("reservations", vals[1], vals[2], idx)
            elif op == "unreserve":
                self._release("reservations", vals[1], idx)
            elif op == "create":
                self._acquire("handles", vals[1], vals[2], idx)
            elif op == "release":
                self._release("handles", vals[1], idx)
            elif op == "malloc":
                self._acquire("buffers", vals[1], vals[2], idx)
            elif op == "free":
                self._release("buffers", vals[1], idx)
            elif op == "host":
                self._acquire("mapped_host", vals[1], vals[2], idx)
            elif op == "unhost":
                self._release("mapped_host", vals[1], idx)
            elif op == "pin":
                self._acquire("pins", vals[1], vals[2], idx)
            elif op == "unpin":
                self._release("pins", vals[1], idx)
            elif op == "mmap":
                ptr, size, _off, _dev, inode = vals[1], vals[2], vals[3], vals[4], vals[5]
                self._acquire("file" if inode != 0 else "anonymous", ptr, size, idx)
            elif op == "munmap":
                self._unmap_range(vals[1], vals[2], idx)

        if in_hot:
            raise ValueError("unclosed hot_begin window before trace end")
        if self.hot_windows < 1:
            raise ValueError("trace did not execute any hot_begin..hot_end window")
        if self.hot_counts.get("copy", 0) < 1:
            raise ValueError("hot window must execute real async Ring copies")

        leaks = {k: len(v) for k, v in self.live.items() if v}
        if leaks:
            raise ValueError(f"leaked live resources at trace end: {leaks}")

        for req_op in ("reserve", "create", "map", "unmap", "release", "unreserve", "malloc", "free", "pin", "unpin"):
            if self.counts.get(req_op, 0) < 1:
                raise ValueError(f"cold lifecycle missing expected operation '{req_op}'")

        return {
            "events": len(self.events),
            "hot_windows": self.hot_windows,
            "hot_ops": self.hot_counts,
            "cold_ops": self.counts,
            "peaks": self.peaks,
        }


def run_probe(probe: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    capture = out / "allocations.trace"
    summary = out / "proof.json"
    digest = hashlib.sha256()
    with probe.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)

    report: dict[str, object] = {
        "probe_sha256": digest.hexdigest(),
        "page_bytes": os.sysconf("SC_PAGE_SIZE"),
    }
    try:
        with tempfile.TemporaryDirectory(dir=out) as td:
            scratch = Path(td) / "upload.bin"
            with capture.open("w", encoding="utf-8") as log:
                res = subprocess.run([str(probe), str(scratch)], stdout=log, stderr=subprocess.PIPE, text=True)
            if res.stderr:
                print(res.stderr, file=sys.stderr, end="")
            if res.returncode == 77:
                print("SKIP allocation_trace (no CUDA VMM device available)")
                return 77
            res.check_returncode()
            events = read_events(capture.read_text(encoding="utf-8"))
            report.update(TraceVerifier(events).verify())
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        report["error"] = str(err)
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS allocation_trace: {report['events']} events, hot_windows={report['hot_windows']}, "
        f"hot_ops={report['hot_ops']}, peaks={ {k: v['bytes'] for k, v in report['peaks'].items()} }"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="built test_allocation_trace executable")
    parser.add_argument("--out", type=Path, help="output directory for raw trace and proof.json")
    args = parser.parse_args()
    probe = args.probe.resolve()
    if args.out is not None:
        return run_probe(probe, args.out.resolve())
    with tempfile.TemporaryDirectory(prefix="tela-alloc-trace-") as td:
        return run_probe(probe, Path(td))


if __name__ == "__main__":
    raise SystemExit(main())
