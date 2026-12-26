#!/usr/bin/env python3
"""Run NVIDIA compute-sanitizer (memcheck/synccheck/racecheck/initcheck) across all CTest L0 GPU tests."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_TOOLS = ("memcheck", "synccheck", "racecheck", "initcheck")
DEFAULT_PR_TOOLS = ("memcheck", "synccheck", "racecheck")
FULL_TOOLS = ("memcheck", "synccheck", "racecheck", "initcheck")
SUMMARY_RE = re.compile(r"(?:ERROR SUMMARY|RACECHECK SUMMARY|SYNCCHECK SUMMARY|INITCHECK SUMMARY):.*")
FAST_LABEL = "sanitizer_fast"


@dataclass(frozen=True)
class DiscoveredTest:
    name: str
    command: tuple[str, ...]
    supports_fast: bool
    skip_return_code: int = 77
    working_directory: str | None = None


@dataclass
class RunResult:
    name: str
    binary: str
    tool: str
    status: str
    returncode: int
    seconds: float
    summary: str
    output: str = ""


def find_sanitizer() -> str | None:
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        for name in ("compute-sanitizer.exe", "compute-sanitizer"):
            cand = Path(cuda_path) / "bin" / name
            if cand.is_file():
                return str(cand)
    cuda_bin = Path("/usr/local/cuda/bin/compute-sanitizer")
    return str(cuda_bin) if cuda_bin.is_file() else None


def resolve_build_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    return Path("build") if Path("build").is_dir() else Path("native/build")


def ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def parse_tools(spec: str | None, full: bool) -> list[str]:
    if spec is None:
        return list(FULL_TOOLS if full else DEFAULT_PR_TOOLS)
    tools = [t.strip() for t in spec.split(",") if t.strip()]
    if not tools:
        raise ValueError("--tools must specify at least one compute-sanitizer tool")
    bad = [t for t in tools if t not in VALID_TOOLS]
    if bad:
        raise ValueError(f"unsupported sanitizer tool(s): {bad}; choose from {VALID_TOOLS}")
    return tools


def parse_ctest_json(payload: dict) -> list[DiscoveredTest]:
    tests: list[DiscoveredTest] = []
    for entry in payload.get("tests", []):
        name = str(entry.get("name", ""))
        if not name:
            continue
        raw_cmd = entry.get("command") or []
        cmd = tuple(str(x) for x in raw_cmd)
        props = {p.get("name"): p.get("value") for p in entry.get("properties", []) if isinstance(p, dict)}
        labels = set(props.get("LABELS") or [])
        skip_rc_raw = props.get("SKIP_RETURN_CODE", 77)
        try:
            skip_rc = int(skip_rc_raw)
        except (TypeError, ValueError):
            skip_rc = 77
        workdir = props.get("WORKING_DIRECTORY")
        tests.append(
            DiscoveredTest(
                name=name,
                command=cmd,
                supports_fast=(FAST_LABEL in labels),
                skip_return_code=skip_rc,
                working_directory=str(workdir) if workdir else None,
            )
        )
    return tests


def discover_l0_tests(build_dir: Path, label: str = "l0") -> list[DiscoveredTest]:
    cmd = ["ctest", "--test-dir", str(build_dir), *ctest_cfg_flags(build_dir), "--show-only=json-v1", "-L", label]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ctest discovery failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from ctest --show-only=json-v1: {exc}") from exc
    return parse_ctest_json(payload)


def filter_tests(tests: list[DiscoveredTest], pattern: str | None) -> list[DiscoveredTest]:
    if not pattern:
        return list(tests)
    rx = re.compile(pattern)
    out: list[DiscoveredTest] = []
    for t in tests:
        bin_name = Path(t.command[0]).name if t.command else ""
        if rx.search(t.name) or (bin_name and rx.search(bin_name)):
            out.append(t)
    return out


def extract_summary(output: str) -> str:
    matches = SUMMARY_RE.findall(output)
    return matches[-1].strip() if matches else ""


def build_sanitizer_cmd(
    sanitizer: str,
    test: DiscoveredTest,
    tool: str,
    use_fast: bool,
    full: bool,
) -> list[str]:
    cmd = [sanitizer, "--tool", tool, "--error-exitcode", "1"]
    if tool == "memcheck":
        cmd += ["--leak-check", "full" if full else "no"]
    elif tool == "initcheck":
        cmd += ["--initcheck-address-space", "all"]
    cmd.extend(test.command)
    if use_fast and test.supports_fast and "--fast" not in test.command:
        cmd.append("--fast")
    return cmd


def run_one(
    sanitizer: str,
    test: DiscoveredTest,
    tool: str,
    use_fast: bool,
    full: bool,
    timeout_s: int,
) -> RunResult:
    cmd = build_sanitizer_cmd(sanitizer, test, tool, use_fast, full)
    bin_name = Path(test.command[0]).name if test.command else test.name
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=test.working_directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        dt = time.monotonic() - t0
        out = proc.stdout or ""
        summary = extract_summary(out)
        if proc.returncode == 0:
            return RunResult(test.name, bin_name, tool, "PASS", 0, dt, summary)
        if proc.returncode == test.skip_return_code:
            return RunResult(test.name, bin_name, tool, "SKIP", proc.returncode, dt, summary)
        return RunResult(test.name, bin_name, tool, "FAIL", proc.returncode, dt, summary, out)
    except subprocess.TimeoutExpired as exc:
        dt = time.monotonic() - t0
        if isinstance(exc.stdout, bytes):
            out = exc.stdout.decode("utf-8", errors="replace")
        elif isinstance(exc.stdout, str):
            out = exc.stdout
        else:
            out = ""
        return RunResult(test.name, bin_name, tool, "TIMEOUT", 124, dt, f"timed out after {timeout_s}s", out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run compute-sanitizer sweeps across CTest L0 GPU tests")
    ap.add_argument("build_pos", nargs="?", default=None, help="Optional positional CMake build directory")
    ap.add_argument("--build", "--build-dir", dest="build_dir", help="CMake build directory (default: build)")
    ap.add_argument(
        "--tools",
        default=None,
        help="Comma-separated compute-sanitizer tools (default: memcheck,synccheck,racecheck; --full adds initcheck)",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Full sweep: add initcheck (--initcheck-address-space all), memcheck --leak-check full, disable --fast",
    )
    ap.add_argument("--filter", dest="pattern", help="Regex filter over CTest names or binary names")
    ap.add_argument("--fast", dest="fast", action="store_true", default=None, help="Pass --fast to tests declaring sanitizer_fast")
    ap.add_argument("--no-fast", dest="fast", action="store_false", help="Do not pass --fast even to sanitizer_fast tests")
    ap.add_argument("--label", default="l0", help="CTest label to discover (default: l0)")
    ap.add_argument("--timeout", type=int, default=180, help="Per-invocation timeout in seconds (default: 180)")
    ap.add_argument("--allow-missing", action="store_true", help="Skip tests whose binaries are not built yet")
    ap.add_argument("--list", action="store_true", help="List discovered/filtered tests and exit")
    ap.add_argument("--json", dest="json_out", help="Write structured results JSON to path")
    args = ap.parse_args(argv)

    try:
        tools = parse_tools(args.tools, args.full)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    use_fast = (not args.full) if args.fast is None else bool(args.fast)
    build_dir = resolve_build_dir(args.build_dir or args.build_pos)

    try:
        discovered = discover_l0_tests(build_dir, label=args.label)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tests = filter_tests(discovered, args.pattern)
    if not tests:
        msg = f"--filter '{args.pattern}' matched 0 tests" if args.pattern else f"0 tests discovered for label '{args.label}'"
        print(f"error: {msg}", file=sys.stderr)
        return 2

    if args.list:
        for t in tests:
            suffix = " --fast" if (use_fast and t.supports_fast) else ""
            target = Path(t.command[0]).name if t.command else "<unbuilt>"
            print(f"{t.name} ({target}){suffix}")
        return 0

    sanitizer = find_sanitizer()
    if not sanitizer:
        print("error: compute-sanitizer not found in PATH or /usr/local/cuda/bin", file=sys.stderr)
        return 1

    ready: list[DiscoveredTest] = []
    missing: list[str] = []
    for t in tests:
        if t.command and Path(t.command[0]).is_file():
            ready.append(t)
        else:
            missing.append(t.name)

    if missing and not args.allow_missing:
        print(f"error: {len(missing)} test binary(ies) not built in {build_dir}:", file=sys.stderr)
        for m in missing[:10]:
            print(f"  {m}", file=sys.stderr)
        return 1
    if not ready:
        print(f"error: 0 built test binaries found in {build_dir}", file=sys.stderr)
        return 1

    start = time.monotonic()
    results: list[RunResult] = []
    passed = skipped = failed = 0

    for t in ready:
        label = f"{t.name}{' --fast' if (use_fast and t.supports_fast) else ''}"
        for tool in tools:
            res = run_one(sanitizer, t, tool, use_fast, args.full, args.timeout)
            results.append(res)
            if res.status == "PASS":
                passed += 1
                print(f"PASS  {label:<44s} {tool:<10s} {res.seconds:6.2f}s  {res.summary}", flush=True)
            elif res.status == "SKIP":
                skipped += 1
                print(f"SKIP  {label:<44s} {tool:<10s} {res.seconds:6.2f}s  {res.summary}", flush=True)
            else:
                failed += 1
                print(
                    f"{res.status:<5s} {label:<44s} {tool:<10s} {res.seconds:6.2f}s  rc={res.returncode}  {res.summary}",
                    file=sys.stderr,
                    flush=True,
                )
                lines = res.output.splitlines()
                tail = lines[-45:] if len(lines) > 45 else lines
                for ln in tail:
                    print(f"  | {ln}", file=sys.stderr)

    total_s = time.monotonic() - start
    print(f"\ncompute-sanitizer summary: {passed} passed, {skipped} skipped, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "build_dir": str(build_dir),
                    "tools": tools,
                    "full": args.full,
                    "fast": use_fast,
                    "passed": passed,
                    "skipped": skipped,
                    "failed": failed,
                    "total_seconds": round(total_s, 2),
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if failed > 0:
        return 1
    if passed == 0:
        print(
            f"error: 0 compute-sanitizer invocations passed ({skipped} skipped); failing closed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
