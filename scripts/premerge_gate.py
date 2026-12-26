#!/usr/bin/env python3
"""Single-command pre-merge verification gate for tela (local contributors, agents, and CI)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n==> {_fmt_cmd(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)


def _ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def _default_ctest_jobs() -> int:
    return min(max(1, os.cpu_count() or 1), 4)


def _ctest_zero_skip(
    build_dir: Path, label: str, filt: str | None, repeat: int = 1, hide_gpu: bool = False, jobs: int | None = None
) -> None:
    cfg = _ctest_cfg_flags(build_dir)
    list_cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", label, "-N"]
    if filt:
        list_cmd += ["-R", filt]
    list_out = subprocess.check_output(list_cmd, cwd=ROOT, text=True)
    m = re.search(r"Total Tests:\s*(\d+)", list_out)
    expected = int(m.group(1)) if m else 0
    if expected <= 0:
        print(f"\nPREMERGE GATE FAILED: 0 tests matched label '{label}' (cmd: {_fmt_cmd(list_cmd)})", file=sys.stderr)
        raise SystemExit(1)

    n_jobs = _default_ctest_jobs() if jobs is None else max(1, jobs)
    cmd = [
        "ctest",
        "--test-dir",
        str(build_dir),
        *cfg,
        "-L",
        label,
        "-j",
        str(n_jobs),
        "--no-tests=error",
        "--output-on-failure",
    ]
    if filt:
        cmd += ["-R", filt]
    if repeat > 1:
        cmd += ["--repeat", f"until-fail:{repeat}"]
    env = os.environ.copy()
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f"\n==> CUDA_VISIBLE_DEVICES=\"\" {_fmt_cmd(cmd)}", flush=True)
    else:
        print(f"\n==> {_fmt_cmd(cmd)}", flush=True)

    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)

    passed = sum(1 for ln in lines if re.search(r"   Passed\s+\d", ln))
    expected_runs = expected * repeat
    skipped = re.search(r"\*\*\*Skipped|Not Run|did not run", log)
    summary_ok = re.search(rf"100% tests passed(, 0 tests failed)? out of {expected}\b", log)
    if skipped or not summary_ok or passed != expected_runs:
        print(
            f"\nPREMERGE GATE FAILED: expected {expected}/{expected} '{label}' tests passed ({expected_runs} runs) "
            f"with 0 skipped (counted passed={passed}, skipped={bool(skipped)})",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _detect_dead_wiring_base() -> str | None:
    refs: list[str] = []
    gh_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if gh_base:
        refs.append(f"origin/{gh_base}")
    if "origin/main" not in refs:
        refs.append("origin/main")

    for ref in refs:
        if subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode != 0:
            continue
        mb = subprocess.run(
            ["git", "merge-base", ref, "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if mb.returncode != 0 or not mb.stdout.strip():
            continue
        merge_base = mb.stdout.strip()
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip() != merge_base:
            return merge_base
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "-uall", "--", "native/src/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return merge_base
        return None
    return None


def _detect_spills_baseline(build_dir: Path, explicit: str | None) -> str | None:
    if explicit is not None:
        return explicit if explicit.strip() else None
    cuda_major = 12
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        m = re.search(
            r"^CMAKE_CUDA_COMPILER_VERSION:[^=]*=(\d+)",
            cache.read_text(encoding="utf-8", errors="replace"),
            re.M,
        )
        if m:
            cuda_major = int(m.group(1))
    cand_rel = "scripts/spills_baseline_cu134.json" if cuda_major >= 13 else "scripts/spills_baseline.json"
    cand_path = ROOT / cand_rel
    if not cand_path.is_file():
        return None
    try:
        data = json.loads(cand_path.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else None
        if not entries:
            return None
    except (OSError, json.JSONDecodeError):
        return cand_rel
    return cand_rel


def _spills_cmd(build_dir: Path, baseline: str | None) -> list[str]:
    resolved = _detect_spills_baseline(build_dir, baseline)
    cmd = [sys.executable, "scripts/check_spills.py", str(build_dir), "--strict-hot"]
    if resolved:
        cmd += ["--baseline", resolved]
    return cmd


def _find_shared_lib(build_dir: Path, stem: str) -> Path | None:
    if os.name == "nt":
        cands = [build_dir / "Release" / f"{stem}.dll", build_dir / f"{stem}.dll"]
    else:
        cands = [build_dir / f"lib{stem}.so", build_dir / "lib" / f"lib{stem}.so"]
    return next((p for p in cands if p.is_file()), None)


def step_abi(build_dir: Path) -> None:
    py = sys.executable
    cmd = [py, "scripts/check_abi.py"]
    pairs = (
        ("tela", "scripts/abi_exports_tela.txt"),
        ("tela_w4a4", "scripts/abi_exports_w4a4.txt"),
    )
    found_any = False
    for stem, manifest in pairs:
        lib = _find_shared_lib(build_dir, stem)
        if lib is not None:
            cmd += ["--lib", str(lib), "--manifest", manifest]
            found_any = True
    if not found_any:
        print(f"\nPREMERGE GATE FAILED: no libtela/libtela_w4a4 shared libraries found in {build_dir}", file=sys.stderr)
        raise SystemExit(1)
    _run(cmd)


def _run_parallel(cmds: list[list[str]]) -> None:
    def _exec(cmd: list[str]) -> tuple[list[str], int, str]:
        p = subprocess.run(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        return cmd, p.returncode, p.stdout

    workers = min(max(1, os.cpu_count() or 1), 4, len(cmds)) if cmds else 1
    failed: tuple[list[str], int] | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cmd, rc, out in pool.map(_exec, cmds):
            print(f"\n==> {_fmt_cmd(cmd)}", flush=True)
            if out:
                print(out, end="" if out.endswith("\n") else "\n", flush=True)
            if rc != 0 and failed is None:
                failed = (cmd, rc)
    if failed is not None:
        cmd, rc = failed
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)


def step_lint(base: str | None = None) -> None:
    py = sys.executable
    dw_base = base or _detect_dead_wiring_base()
    style_cmd = [py, "scripts/style_scan.py", ".", "--include-tests", "--strict"]
    if dw_base:
        style_cmd += ["--check-dead-wiring", dw_base]
    cmds: list[list[str]] = [
        style_cmd,
        [py, "scripts/perf_lint.py", "--strict"],
        [py, "scripts/verify_seppia_sync.py"],
        [py, "scripts/test_verify_seppia_sync.py"],
        [py, "scripts/test_perf_lint.py"],
        [py, "scripts/test_check_nsys_budget.py"],
        [py, "scripts/test_style_scan.py"],
        [py, "scripts/test_check_refactor_parity.py"],
        [py, "scripts/test_check_spills.py"],
        [py, "scripts/test_check_dead_kernels.py"],
        [py, "scripts/test_allocation_trace.py"],
        [py, "scripts/test_check_cuda_sanitizers.py"],
        [py, "scripts/test_check_abi.py"],
        [py, "scripts/test_premerge_gate.py"],
        [py, "scripts/test_install_scripts.py"],
        [py, "scripts/test_compare_latents.py"],
        [py, "scripts/test_release_gate_gpu.py"],
        [py, "-m", "unittest", "discover", "-s", "comfyui", "-p", "test_*.py", "-v"],
    ]
    _run_parallel(cmds)
    if sys.platform.startswith("linux"):
        _run([py, "scripts/test_profile_mem.py"])


def step_gpu(build_dir: Path, filt: str | None, baseline: str | None) -> None:
    py = sys.executable
    _run(_spills_cmd(build_dir, baseline))
    if sys.platform.startswith("linux") and (
        (build_dir / "CMakeFiles" / "tela-cli.dir").is_dir() or (build_dir / "CMakeFiles" / "tela.dir").is_dir()
    ):
        _run([py, "scripts/check_dead_kernels.py", "--build", str(build_dir)])
    cfg = _ctest_cfg_flags(build_dir)
    l0_cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", "l0", "--no-tests=error", "--output-on-failure"]
    if filt:
        l0_cmd += ["-R", filt]
    _run(l0_cmd)
    san_cmd = [py, str(ROOT / "scripts" / "check_cuda_sanitizers.py"), "--build", str(build_dir)]
    if filt:
        san_cmd += ["--filter", filt]
    _run(san_cmd)


def has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    return subprocess.run([smi, "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical pre-merge verification gate for tela")
    ap.add_argument("--mode", choices=("lint", "cpu", "gpu", "auto"), default="auto")
    ap.add_argument(
        "--step",
        choices=("lint", "ctest-cpu", "ctest-mt", "abi", "spills", "dead-kernels", "ctest-l0", "gpu", "release-gpu"),
        default=None,
    )
    ap.add_argument("--build", default="build", help="CMake build directory (default: build)")
    ap.add_argument("--filter", default=None, help="Optional regex passed to ctest -R / cuda sanitizers")
    ap.add_argument("--baseline", default=None, help="Spills ratchet baseline JSON (default: auto-detect cu128/cu134 from CMakeCache.txt)")
    ap.add_argument("--base", default=None, help="Optional git base ref for diff-scoped dead-wiring lint check")
    ap.add_argument("--repeat", type=int, default=5, help="Repeat count for ctest-mt (default: 5)")
    ap.add_argument("-j", "--jobs", type=int, default=None, help="Parallel ctest jobs for CPU/MT suites (default: min(nproc, 4))")
    ap.add_argument("--bin", dest="tela_bin", default=None, help="tela binary for --step release-gpu")
    ap.add_argument("--manifest", default=None, help="Asset manifest JSON for --step release-gpu")
    ap.add_argument("--work-dir", default=None, help="Persistent artifact work dir for --step release-gpu")
    ap.add_argument("--tier", choices=("quick", "release"), default="release", help="Tier for --step release-gpu")
    ap.add_argument("--compare-baseline", default=None, help="Release baseline JSON for --step release-gpu")
    ap.add_argument("--record-baseline", default=None, help="Write release baseline JSON for --step release-gpu")
    ap.add_argument("--hwm-baseline", default=None, help="All-time High-Water-Mark baseline JSON for --step release-gpu")
    ap.add_argument("--ledger-dir", default=None, help="Ledger output directory for --step release-gpu")
    ap.add_argument("--guard-cmd", default=None, help="Per-case GPU lock command for --step release-gpu")
    ap.add_argument("--dry-run", action="store_true", help="Dry-run mode for --step release-gpu")
    args = ap.parse_args(argv)
    build_dir = Path(args.build) if Path(args.build).is_absolute() else (ROOT / args.build)

    if args.step == "release-gpu":
        if not args.manifest:
            ap.error("--manifest is required with --step release-gpu")
        if args.tela_bin:
            bin_path = args.tela_bin
        elif os.name == "nt":
            rel_exe = build_dir / "Release" / "tela.exe"
            bin_path = str(rel_exe if rel_exe.is_file() else (build_dir / "tela.exe"))
        else:
            bin_path = str(build_dir / "tela")
        cmd = [
            sys.executable,
            "scripts/release_gate_gpu.py",
            "--manifest",
            args.manifest,
            "--bin",
            bin_path,
            "--tier",
            args.tier,
        ]
        if args.work_dir:
            cmd += ["--work-dir", args.work_dir]
        if args.compare_baseline:
            cmd += ["--compare-baseline", args.compare_baseline]
        if args.record_baseline:
            cmd += ["--record-baseline", args.record_baseline]
        if args.hwm_baseline:
            cmd += ["--hwm-baseline", args.hwm_baseline]
        if args.ledger_dir:
            cmd += ["--ledger-dir", args.ledger_dir]
        if args.guard_cmd:
            cmd += ["--guard-cmd", args.guard_cmd]
        if args.dry_run:
            cmd.append("--dry-run")
        _run(cmd)
        return 0

    if args.step == "lint":
        step_lint(args.base)
        return 0
    if args.step == "ctest-cpu":
        _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True, jobs=args.jobs)
        return 0
    if args.step == "ctest-mt":
        _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True, jobs=args.jobs)
        return 0
    if args.step == "abi":
        step_abi(build_dir)
        return 0
    if args.step == "spills":
        _run(_spills_cmd(build_dir, args.baseline))
        return 0
    if args.step == "dead-kernels":
        if not sys.platform.startswith("linux"):
            print("SKIP dead-kernels (Linux ELF only)")
            return 0
        _run([sys.executable, "scripts/check_dead_kernels.py", "--build", str(build_dir)])
        return 0
    if args.step == "ctest-l0":
        cfg = _ctest_cfg_flags(build_dir)
        cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", "l0", "--no-tests=error", "--output-on-failure"]
        if args.filter:
            cmd += ["-R", args.filter]
        _run(cmd)
        return 0
    if args.step == "gpu":
        step_gpu(build_dir, args.filter, args.baseline)
        return 0

    step_lint(args.base)
    if args.mode == "lint":
        print("\nPREMERGE GATE OK (mode=lint)")
        return 0

    _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True, jobs=args.jobs)
    _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True, jobs=args.jobs)
    if args.mode == "cpu":
        print("\nPREMERGE GATE OK (mode=cpu)")
        return 0

    if args.mode == "auto" and not has_nvidia_gpu():
        print("\n=== SKIPPED GPU GATES (no NVIDIA GPU detected via nvidia-smi) ===", flush=True)
        print("PREMERGE GATE OK (mode=auto, cpu-only)")
        return 0

    step_gpu(build_dir, args.filter, args.baseline)
    print(f"\nPREMERGE GATE OK (mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
