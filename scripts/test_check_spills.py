#!/usr/bin/env python3
"""Regression tests for scripts/check_spills.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check_spills.py"
sys.path.insert(0, str(GATE.parent))
import check_spills as gate

RES_CLEAN = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0")
RES_SPILL = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:24 SHARED:1024 LOCAL:0")

# A reserved ABI frame with zero local traffic: ptxas allocates `IADD3 R1, R1, -0x8` for an out-of-line
# block and never stores anything, so this must not be reported as a register spill.
RES_FRAME = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:8 SHARED:1024 LOCAL:0")
SASS_CLEAN = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;")
SASS_FRAME = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       LDC R1, c[0x0][0x37c] ;",
              "        /*0060*/       IADD3 R1, PT, PT, R1, -0x8, RZ ;",
              "        /*02a0*/       R2UR UR4, R1 ;",
              "        /*0070*/       CALL.REL.NOINC 0xc0 ;")
SASS_SPILL = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;",
              "        /*fff0*/       STL [R1+0x8], R44 ;",
              "        /*ffe0*/       LDL R16, [R1+0x8] ;")
# `--dump-elf` excerpt: one `.nv.info.<mangled>` section per kernel, then numbered attributes.
ELF_AT_CAP = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
              "    Value: 0x28", ".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAX_THREADS",
              "    Format: EIFMT_SVAL", "    Value: 0x100 0x1 0x1")
# No `__launch_bounds__` budget: ptxas reports the architectural maximum (255) for anything uncapped.
ELF_HEAD_ROOM = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
                 "    Value: 0xff")


@dataclass(frozen=True)
class Case:
    cid: str
    dumper: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]
    absent: tuple[str, ...] = ()


CASES = (
    Case("clean-strict-all", "clean", ("--strict-all",), 0, ("All inspected kernels compiled",)),
    Case("spill-strict-hot", "spill", ("--strict-hot",), 1, ("FAIL(hot)", "**24**")),
    # A reserved frame is not a spill: --strict-hot must stay green, but the row keeps being reported.
    Case("frame-strict-hot", "frame", ("--strict-hot",), 0,
         ("No kernel moves a value through local memory", "reserved stack frame(s) without local traffic")),
    # --strict-all keeps its previous reach and still rejects the unused frame.
    Case("frame-strict-all", "frame", ("--strict-all",), 1,
         ("Reserved stack frames", "reserved stack frame(s) without local traffic")),
    Case("unparsed-strict-all", "fail", ("--strict-all",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-strict-hot", "fail", ("--strict-hot",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-opt-out", "fail", ("--strict-all", "--allow-unparsed"), 0, ("could not be inspected",)),
    Case("unparsed-informational", "fail", (), 0, ("could not be inspected",)),
    Case("resdump-rc1-strict-all", "resfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-resource-usage failed (rc=1)")),
    Case("sassdump-rc1-strict-all", "sassfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "**24**")),
    Case("sassdump-clean-strict-all", "sassfail_clean", ("--full-sass", "--strict-all"), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("sassdump-clean-strict-hot", "sassfail_clean", ("--full-sass", "--strict-hot"), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("two-pass-clean-skips-sassfail", "sassfail_clean", ("--strict-all",), 0,
         ("All inspected kernels compiled",)),
    Case("empty-strict-all", "empty", ("--strict-all",), 1, ("0 functions parsed",)),
    Case("empty-allow-unparsed", "empty", ("--strict-all", "--allow-unparsed"), 0,
         ("All inspected kernels",)),
    # 40 registers used of a 40-register `__launch_bounds__` budget: the spill can only be cleared
    # by fewer live values, so the row must say so instead of implying ptxas had head-room.
    Case("ceiling-strict-hot", "ceiling", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/40", "256", "at their register budget")),
    # Same spill with no explicit budget (0xff): reported, but not blamed on a register ceiling.
    Case("headroom-strict-hot", "headroom", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/255"), ("register budget",)),
    # An unreadable `--dump-elf` is an annotation gap, not a gate failure.
    Case("elfdump-fail-strict-hot", "elffail", ("--strict-hot",), 1,
         ("FAIL(hot)", "| 40 |"), ("register budget",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...],
               res_rc: int = 0, sass_rc: int = 0, stderr_line: str = "",
               elf: tuple[str, ...] = (), elf_rc: int = 0) -> str:
    """Build a fake `cuobjdump` that ignores its input and prints fixed dumps with the given exits.

    `stderr_line` is echoed to stderr on the failing dump so `_first_stderr_line()` is exercised;
    `elf` feeds the `--dump-elf` branch that carries the per-kernel register budget.
    """
    if os.name == "nt":
        path = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {line}" for line in res]
        if stderr_line and res_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {res_rc}", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {line}" for line in sass]
        if stderr_line and sass_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {sass_rc}", ")"]
        body += ['if "%1"=="--dump-elf" (']
        body += [f"  echo {line}" for line in elf]
        body += [f"  exit /b {elf_rc}", ")"]
        body += ["exit /b 1"]
        path.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(path)
    path = work / f"{name}.sh"
    script = ['#!/bin/sh', 'case "$1" in']
    script.append("--dump-resource-usage)")
    if res:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in res))
    if stderr_line and res_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
    script += [f"  exit {res_rc}", "  ;;", "--dump-sass)"]
    if sass:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in sass))
    if stderr_line and sass_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
    script += [f"  exit {sass_rc}", "  ;;", "--dump-elf)"]
    if elf:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in elf))
    script += [f"  exit {elf_rc}", "  ;;", "esac", "exit 1"]
    path.write_text("\n".join(script) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def run_gate(dumper: str, flags: tuple[str, ...], work: Path) -> tuple[int, str]:
    target = work / "fake.cu.o"
    target.write_bytes(b"\x7fELF")
    cmd = [sys.executable, str(GATE), str(target), "--cuobjdump", dumper, *flags]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    return p.returncode, p.stdout + p.stderr


def baseline_entry(**over) -> dict:
    """One entry matching the `spill` stub: `fake.cu.o` -> source `fake.cu`, one spilling kernel."""
    entry = {"arch": "sm_89", "source": "fake.cu", "mangled_stem": "_Z6kernelPf",
             "stl": 1, "ldl": 1, "stack": 24, "local": 0, "regs": 40, "max_regs": 40}
    entry.update(over)
    return entry


def write_baseline(work: Path, name: str, entries: list[dict] | None = None, text: str | None = None) -> str:
    path = work / f"{name}.json"
    path.write_text(text if text is not None else json.dumps({"entries": entries}),
                    encoding="utf-8", newline="")
    return str(path)


def main() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stubs = {
            "clean": write_stub(work, "clean", RES_CLEAN, SASS_CLEAN),
            "spill": write_stub(work, "spill", RES_SPILL, SASS_SPILL),
            # reserved ABI frame, zero local traffic: a false positive under the old stack-only rule
            "frame": write_stub(work, "frame", RES_FRAME, SASS_FRAME),
            # both dumps fail: nothing inspectable at all
            "fail": write_stub(work, "fail", (), (), res_rc=1, sass_rc=1),
            # --dump-resource-usage exits 1 but still prints a clean row to stdout
            "resfail": write_stub(work, "resfail", RES_CLEAN, SASS_CLEAN, res_rc=1),
            # resource-usage fine, --dump-sass exits 1 -> STL/LDL would collapse to 0 silently
            "sassfail": write_stub(work, "sassfail", RES_SPILL, SASS_CLEAN, sass_rc=1),
            # same, but the resource row itself is clean: only the uninspected gate can fail it
            "sassfail_clean": write_stub(work, "sassfail_clean", RES_CLEAN, SASS_CLEAN, sass_rc=1,
                                         stderr_line="cuobjdump: error: sass dump failed"),
            # rc=0 with no parsed entries: a host-only / stripped object
            "empty": write_stub(work, "empty", (), (), 0, 0),
            # spilling kernel compiled under a 40-register launch-bounds budget
            "ceiling": write_stub(work, "ceiling", RES_SPILL, SASS_SPILL, elf=ELF_AT_CAP),
            # same spill, but ptxas was never held to a budget (0xff = architectural maximum)
            "headroom": write_stub(work, "headroom", RES_SPILL, SASS_SPILL, elf=ELF_HEAD_ROOM),
            # `--dump-elf` unsupported / failing: the gate still judges, it just cannot say "at cap"
            "elffail": write_stub(work, "elffail", RES_SPILL, SASS_SPILL, elf_rc=1),
        }
        for case in CASES:
            checks += 1
            rc, out = run_gate(stubs[case.dumper], case.flags, work)
            missing = [e for e in case.expect if e not in out]
            leaked = [e for e in case.absent if e in out]
            ok = rc == case.rc and not missing and not leaked
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} leaked={leaked}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))

        def run_json(cid: str, dumper: str, path: Path, predicate, extra_flags: tuple[str, ...] = ()) -> None:
            nonlocal failures, checks
            checks += 1
            rc, _ = run_gate(stubs[dumper], ("--strict-all", *extra_flags, "--json", str(path)), work)
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            ok, why = predicate(rc, report)
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} uninspected={len(report.get('uninspected') or [])} "
                  f"empty={len(report.get('empty_targets') or [])}")
            if not ok:
                failures += 1
                print(f"  {why}\n  report={json.dumps(report, indent=None)[:400]}")

        run_json("json-report-clean", "clean", work / "report.json",
                 lambda rc, r: (rc == 0 and r.get("uninspected") == [] and r.get("empty_targets") == [],
                                "expected rc=0 with empty uninspected/empty_targets"))
        run_json("json-report-empty", "empty", work / "report_empty.json",
                 lambda rc, r: (rc == 1 and r.get("uninspected") == [] and len(r.get("empty_targets") or []) == 1,
                                "expected rc=1 fail-closed on non-empty target with 0 parsed functions"))
        run_json("json-report-sassfail", "sassfail", work / "report_bad.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or ""),
                                "expected rc=1 and one uninspected entry mentioning dump-sass"))
        run_json("json-report-sassfail-clean", "sassfail_clean", work / "report_bad_clean.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or "")
                                and all((x.get("stack") or 0) == 0 for x in (r.get("spills") or [])),
                                "expected rc=1, one uninspected entry mentioning dump-sass, no spill rows"),
                 extra_flags=("--full-sass",))
        run_json("json-report-register-ceiling", "ceiling", work / "report_ceiling.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 1
                                and any(x.get("at_cap") and x.get("max_regs") == 40 and x.get("threads") == 256
                                        for x in (r.get("spills") or [])),
                                "expected one row at its 40-register ceiling with 256 threads/block"))
        run_json("json-report-register-headroom", "headroom", work / "report_headroom.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 0
                                and all(not x.get("at_cap") for x in (r.get("spills") or [])),
                                "expected an uncapped (0xff) budget to clear at_cap"))

        # Directory discovery must accept both POSIX (*.cu.o) and MSVC/Ninja (*.cu.obj) naming.
        checks += 1
        scan = work / "scan"
        scan.mkdir()
        (scan / "posix.cu.o").write_bytes(b"\x7fELF")
        (scan / "msvc.cu.obj").write_bytes(b"\x7fELF")
        (scan / "test_ignored.cu.obj").write_bytes(b"\x7fELF")
        p = subprocess.run([sys.executable, str(GATE), str(scan), "--cuobjdump", stubs["clean"]],
                           capture_output=True, text=True, cwd=work)
        out = p.stdout + p.stderr
        ok = p.returncode == 0 and "2 target(s)" in out and "test_ignored" not in out
        print(f"{'PASS' if ok else 'FAIL'} dir-discovery-both-suffixes: rc={p.returncode}")
        if not ok:
            failures += 1
            print("\n".join("  | " + line for line in out.strip().splitlines()))

        # Windows toolchains ship no demangler, so the cold allowlist must also match mangled
        # identifiers: `ns::sym` hits only when every part is present. Tokens are also matched
        # case-insensitively, or the mixed-case `DeviceRadixSort` entry could never hit a lowercased row.
        checks += 1
        ok = (gate.is_cold_allowlisted("_ZN4tela5embed11rope_kernelEPKf")
              and gate.is_cold_allowlisted("tela::embed::rope_kernel")
              and not gate.is_cold_allowlisted("_ZN4tela5embed4copyEPf")
              and not gate.is_cold_allowlisted("_ZN4tela6linear4int413gemm_swiglu_quant128_kernel")
              and gate.is_cold_allowlisted(
                  "cub::cub_200700_860_890_1200_ns::deviceradixsortdownsweepkernel<policy900,false,"
                  "float,int,unsigned int,detail::identity_decomposer_t> color_fix.cu.obj")
              and gate.is_cold_allowlisted(
                  "cub_200700_860_890_1200_ns::deviceradixsortonesweepkernel<policy900,false,float,int,"
                  "unsigned int,int,int,detail::identity_decomposer_t> color_fix.cu.obj"))
        print(f"{'PASS' if ok else 'FAIL'} allowlist-mangled-fallback")
        if not ok:
            failures += 1

        # A reserved frame is not a spill; an unreadable SASS dump must not be read as an unused frame.
        checks += 1
        ok = (not gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_frame({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 0, "stl": 1, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 16, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0, "sass_unknown": True}))
        print(f"{'PASS' if ok else 'FAIL'} spill-vs-frame-semantics")
        if not ok:
            failures += 1

        # `--dump-elf` caps: the budget and the launch-block shape come from different attributes,
        # a fatbin re-declares the same section once per cubin (so the arch has to key the lookup),
        # and a spilling row within one register of its budget is a ceiling case (ptxas keeps 1 spare).
        checks += 1
        caps = gate.parse_elf_caps("\n".join(ELF_AT_CAP))
        two_archs = gate.parse_elf_caps("\n".join((
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x20",
            "Fatbin elf code:", "arch = sm_120",
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x40")))
        ok = (caps == {(None, "_Z6kernelPf"): (40, 256)}
              and gate.parse_elf_caps("\n".join(ELF_HEAD_ROOM)) == {(None, "_Z6kernelPf"): (255, None)}
              and two_archs == {(None, "_Za"): (32, None), ("sm_120", "_Za"): (64, None)}
              and gate.lookup_caps(two_archs, "sm_120", "_Za") == (64, None)
              and gate.lookup_caps(two_archs, "sm_89", "_Za") == (32, None)
              and gate.lookup_caps({}, "sm_89", "_Za") == (None, None)
              and gate.at_register_ceiling({"regs": 40, "max_regs": 40})
              and gate.at_register_ceiling({"regs": 55, "max_regs": 56})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": 255})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": None}))
        print(f"{'PASS' if ok else 'FAIL'} elf-register-budget-parsing caps={caps}")
        if not ok:
            failures += 1

        # `--baseline` ratchet: a baselined row must pass, new debt and regressions must fail, and a
        # baseline that cannot be read is fatal instead of being treated as "nothing is known".
        def run_base(cid: str, entries: list[dict] | None, flags: tuple[str, ...], want_rc: int,
                     expect: tuple[str, ...] = (), absent: tuple[str, ...] = (),
                     text: str | None = None, dumper: str = "spill", delete: bool = False) -> None:
            nonlocal failures, checks
            checks += 1
            path = write_baseline(work, f"bl_{cid}", entries, text=text)
            if delete:
                Path(path).unlink()
            rc, out = run_gate(stubs[dumper], flags + ("--baseline", path), work)
            missing = [e for e in expect if e not in out]
            leaked = [e for e in absent if e in out]
            ok = rc == want_rc and not missing and not leaked
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} expected={want_rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} leaked={leaked}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))

        run_base("baseline-match", [baseline_entry()], ("--strict-hot",), 0,
                 ("BASELINE", "**1** baselined", "**0** new"))
        run_base("baseline-new-debt", [baseline_entry(mangled_stem="_Zother")], ("--strict-hot",), 1,
                 ("FAIL(hot)", "**1** new"))
        # stl 1 -> 0 recorded: the row spills more than the baseline allows.
        run_base("baseline-regression", [baseline_entry(stl=0)], ("--strict-hot",), 1,
                 ("FAIL(regression)", "**1** regressed"))
        run_base("baseline-fail-closed-missing", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), delete=True)
        run_base("baseline-fail-closed-malformed", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), text="{not json")
        # Only `{"entries": [...]}` is a baseline: a bare array is not documented, so it must not be
        # silently accepted as one.
        run_base("baseline-fail-closed-bare-list", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), text='[{"arch": "sm_89"}]')
        # An entry for an arch this run never scanned must not be reported as resolved.
        run_base("baseline-stale-arch-scoped",
                 [baseline_entry(), baseline_entry(arch="sm_120", mangled_stem="_Zfar")],
                 ("--strict-hot",), 0, ("not covered by this run",), absent=("no longer spills",))
        # ... while an entry on a scanned arch that stopped spilling is a prune hint.
        run_base("baseline-stale-prune",
                 [baseline_entry(), baseline_entry(mangled_stem="_Zgone")],
                 ("--strict-hot",), 0, ("no longer spills", "prune"))
        # A kernel that was fixed is still listed as a row (with 0 STL/LDL), so it must retire its
        # entry rather than count as "this entry is still needed".
        run_base("baseline-stale-after-fix", [baseline_entry()], ("--strict-hot",), 0,
                 ("no longer spills", "prune"), absent=("BASELINE",), dumper="clean")
        # `--strict-all` keeps rejecting everything, baseline or not.
        run_base("baseline-strict-all-ignores", [baseline_entry()], ("--strict-all",), 1,
                 ("FAIL(hot)", "ignores --baseline"), absent=("BASELINE",))

        # JSON has to expose the ratchet counters for CI dashboards and for regenerating the file.
        checks += 1
        path = write_baseline(work, "bl_json", [baseline_entry()])
        report_path = work / "report_baseline.json"
        p = subprocess.run([sys.executable, str(GATE), str(work / "fake.cu.o"), "--cuobjdump", stubs["spill"],
                            "--strict-hot", "--baseline", path, "--json", str(report_path)],
                           capture_output=True, text=True, cwd=work)
        rep = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        ok = (p.returncode == 0 and rep.get("baselined_count") == 1 and rep.get("new_hot_spill_count") == 0
              and rep.get("regression_count") == 0 and (rep.get("baseline") or "").endswith("bl_json.json")
              and all(x.get("baselined") for x in (rep.get("spills") or [])))
        print(f"{'PASS' if ok else 'FAIL'} json-report-baseline: rc={p.returncode} "
              f"baselined={rep.get('baselined_count')} new={rep.get('new_hot_spill_count')}")
        if not ok:
            failures += 1
            print(f"  report={json.dumps(rep, indent=None)[:400]}")

        # Helper contract: object path -> source key, anonymous-namespace tag stripped, regression rule.
        checks += 1
        anon = "_ZN4tela6linear5nvfp46detail52_GLOBAL__N__87f4764b_19_nvfp4_quant_120a_cu_fdd10ba730quantize"
        ok = (gate.source_of("CMakeFiles/tela_kernels.dir/src/kernels/flash/flash.cu.o") == "src/kernels/flash/flash.cu"
              and gate.source_of("CMakeFiles\\tela_kernels.dir\\src\\kernels\\flash\\flash.cu.obj") == "src/kernels/flash/flash.cu"
              and gate.source_of("probe_120a.obj") == "probe_120a.obj"
              and gate.mangled_stem(anon) == "_ZN4tela6linear5nvfp46detail30quantize"
              and gate.regresses({"stl": 2, "ldl": 2, "stack": 8, "local": 0},
                                 {"stl": 2, "ldl": 2, "stack": 8, "local": 0}) is False
              and gate.regresses({"stl": 3, "ldl": 2, "stack": 8, "local": 0},
                                 {"stl": 2, "ldl": 2, "stack": 8, "local": 0}) is True)
        print(f"{'PASS' if ok else 'FAIL'} baseline-helpers")
        if not ok:
            failures += 1

        # Cross-arch CUDA ODR collision (same mangled kernel in sm_120 and sm_120a)
        checks += 1
        odr_stub = write_stub(
            work, "odr_collide",
            ("arch = sm_120", "Function _Z13quantize_kernPf:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
             "arch = sm_120a", "Function _Z13quantize_kernPf:", "  REG:40 STACK:0 SHARED:0 LOCAL:0"),
            (),
        )
        odr_json = work / "report_odr.json"
        rc_odr, out_odr = run_gate(odr_stub, ("--strict-hot", "--json", str(odr_json)), work)
        rep_odr = json.loads(odr_json.read_text(encoding="utf-8")) if odr_json.is_file() else {}
        ok = rc_odr == 1 and "Cross-arch CUDA ODR" in out_odr and rep_odr.get("odr_collision_count") == 1
        print(f"{'PASS' if ok else 'FAIL'} cross-arch-odr-collision: rc={rc_odr}")
        if not ok:
            failures += 1
            print(f"  out={out_odr[:300]}")

        # CUDA 13.4 sm_120f cubin emits `arch = sm_120f` + `\tcode for sm_120` in --dump-sass;
        # must stay unified under sm_120f (no split row, no false ODR collision).
        checks += 1
        sm120f_stub = write_stub(
            work,
            "sm120f_cu134",
            ("arch = sm_120f", "Function _Z10fp4_kernelv:", "  REG:128 STACK:16 SHARED:0 LOCAL:0"),
            (
                "  arch = sm_120f",
                "\tcode for sm_120",
                "\t\tFunction : _Z10fp4_kernelv",
                "        /*0010*/ STL [R1], R0 ;",
                "        /*0020*/ LDL R0, [R1] ;",
            ),
        )
        sm120f_json = work / "report_sm120f.json"
        rc_120f, out_120f = run_gate(sm120f_stub, ("--strict-hot", "--json", str(sm120f_json)), work)
        rep_120f = json.loads(sm120f_json.read_text(encoding="utf-8")) if sm120f_json.is_file() else {}
        spills_120f = rep_120f.get("spills") or []
        standalone_sass = gate.parse_sass_spills(
            "code for sm_89\n\tFunction : _Z3foov\n/*0010*/ STL [R1], R0 ;\n"
        )
        ok = (
            rc_120f == 1
            and rep_120f.get("odr_collision_count") == 0
            and rep_120f.get("frame_count") == 0
            and len(spills_120f) == 1
            and spills_120f[0].get("arch") == "sm_120f"
            and spills_120f[0].get("regs") == 128
            and spills_120f[0].get("stack") == 16
            and spills_120f[0].get("stl") == 1
            and spills_120f[0].get("ldl") == 1
            and standalone_sass == {("sm_89", "_Z3foov"): (1, 0)}
        )
        print(f"{'PASS' if ok else 'FAIL'} sm120f-cu134-code-for-base: rc={rc_120f} odr={rep_120f.get('odr_collision_count')}")
        if not ok:
            failures += 1
            print(f"  out={out_120f[:300]}")

        # Chunking respects max_count and Windows 16000 char cap
        checks += 1
        syms_130 = [f"_Z7suspect{i:03d}v" for i in range(130)]
        chunks = gate.chunk_symbols(syms_130, max_count=64, max_chars=16000)
        long_syms = [f"_Z{'x' * 5000}{i}v" for i in range(5)]
        char_chunks = gate.chunk_symbols(long_syms, max_count=64, max_chars=16000)
        ok = (len(chunks) == 3 and all(len(c) <= 64 for c in chunks)
              and all(len(",".join(c)) <= 16000 for c in char_chunks) and len(char_chunks) >= 2)
        print(f"{'PASS' if ok else 'FAIL'} sass-fun-chunking: counts={[len(c) for c in chunks]} char_chunks={len(char_chunks)}")
        if not ok:
            failures += 1

        # Fail-closed on 0 parsed functions from non-empty binary (0-byte file allowed)
        checks += 1
        rc_info, out_info = run_gate(stubs["empty"], (), work)
        zero_target = work / "zero_bytes.cu.o"
        zero_target.write_bytes(b"")
        p_zero = subprocess.run([sys.executable, str(GATE), str(zero_target), "--cuobjdump", stubs["empty"], "--strict-hot"],
                                capture_output=True, text=True, cwd=work)
        corrupt_stub = write_stub(work, "corrupt_res",
                                  ("arch = sm_89", "Function _Z3foov:", "  CORRUPT_RESOURCE_LINE"), ())
        rc_corrupt, _ = run_gate(corrupt_stub, ("--strict-hot",), work)
        ok = rc_info == 1 and "0 functions parsed" in out_info and p_zero.returncode == 0 and rc_corrupt == 1
        print(f"{'PASS' if ok else 'FAIL'} fail-closed-zero-parsed: info={rc_info} zero={p_zero.returncode} corrupt={rc_corrupt}")
        if not ok:
            failures += 1

        # CUDA_PATH fallback in find_tool()
        checks += 1
        fake_cuda = work / "fake_cuda" / "bin"
        fake_cuda.mkdir(parents=True)
        fake_bin = fake_cuda / "my_fake_cuobjdump"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        old_cuda_path = os.environ.get("CUDA_PATH")
        try:
            os.environ["CUDA_PATH"] = str(work / "fake_cuda")
            found = gate.find_tool("my_fake_cuobjdump")
            ok = Path(found).resolve() == fake_bin.resolve()
        finally:
            if old_cuda_path is None:
                os.environ.pop("CUDA_PATH", None)
            else:
                os.environ["CUDA_PATH"] = old_cuda_path
        print(f"{'PASS' if ok else 'FAIL'} cuda-path-fallback: ok={ok}")
        if not ok:
            failures += 1

        # "test_" must NOT allowlist production substrings like fastest_/latest_; only boundary test_* names
        checks += 1
        ok = (
            not gate.is_cold_allowlisted("fastest_attn_kernel kernels/attn.cu.o")
            and not gate.is_cold_allowlisted("latest_state_kernel kernels/state.cu.o")
            and gate.is_cold_allowlisted("test_dummy_kernel kernels/foo.cu.o")
            and gate.is_cold_allowlisted("my_kernel CMakeFiles/test_foo.dir/bar.cu.o")
            and "test_" not in gate.COLD_ALLOWLIST
        )
        print(f"{'PASS' if ok else 'FAIL'} cold-allowlist-test-boundary: ok={ok}")
        if not ok:
            failures += 1

        # 0-match --filter or --arch MUST fail closed (exit 2)
        checks += 1
        rc_filt0, out_filt0 = run_gate(stubs["clean"], ("--strict-hot", "--filter", "no_such_kernel_xyz"), work)
        rc_arch0, out_arch0 = run_gate(stubs["clean"], ("--strict-hot", "--arch", "sm_999"), work)
        ok = (
            rc_filt0 == 2
            and "matched 0 kernel-arch entries" in out_filt0
            and rc_arch0 == 2
            and "matched 0 kernel-arch entries" in out_arch0
        )
        print(f"{'PASS' if ok else 'FAIL'} zero-match-filter-and-arch-fail-closed: filt={rc_filt0} arch={rc_arch0}")
        if not ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
