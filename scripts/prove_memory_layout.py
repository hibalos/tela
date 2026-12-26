#!/usr/bin/env python3
"""Verify production 64-bit byte arithmetic in core/checked.h against 128-bit references using CBMC."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = "native/tests/formal/memory_cost.cpp"
EXPECTED_CLAIMS = 7


def verify(command: list[str], properties: list[str]) -> int:
    flags = [item for name in properties for item in ("--property", name)]
    result = subprocess.run(
        [*command, *flags, "--stop-on-fail", "--slice-formula"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    proved = re.findall(r"^\[([^]]+)\] .*: SUCCESS$", result.stdout, re.MULTILINE)
    if result.returncode or set(proved) != set(properties) or "VERIFICATION SUCCESSFUL" not in result.stdout:
        raise RuntimeError(f"Unverified properties {properties}\n{result.stdout}\n{result.stderr}")
    for line in result.stdout.splitlines():
        if line.startswith("[main.assertion."):
            print(line, flush=True)
    return len(properties)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cbmc", default="cbmc", help="CBMC executable (tested with 6.x)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    command = [
        args.cbmc,
        HARNESS,
        "--cpp11",
        "--64",
        "-I",
        "native/src",
        "--unsigned-overflow-check",
        "--unwinding-assertions",
        "--verbosity",
        "6",
    ]
    listing = subprocess.check_output([*command, "--show-properties"], cwd=ROOT, text=True)
    properties = re.findall(r"^Property (\S+):$", listing, re.MULTILINE)
    claims = [name for name in properties if name.startswith("main.assertion.")]
    checks = [name for name in properties if name not in claims]
    if len(claims) != EXPECTED_CLAIMS or not checks or len(properties) != len(set(properties)):
        raise RuntimeError(f"Unexpected set of verification conditions {properties}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = [pool.submit(verify, command, group) for group in [checks, *([c] for c in claims)]]
        total = sum(result.result() for result in results)
    print(f"Verified {total} properties ({len(claims)} contracts, {len(checks)} safety checks)")


if __name__ == "__main__":
    main()
