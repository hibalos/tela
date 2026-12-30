#!/usr/bin/env python3
"""5-way mechanical refactor conservation guard (compile flags, kernels, CTest, markers, symbols)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import check_spills  # noqa: E402
import gate_contract  # noqa: E402

CPP_EXTS = frozenset({".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".c"})
WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
WIN_PATH_IN_CMD_RE = re.compile(r"[A-Za-z]:\\")
POSIX_OPT_RE = re.compile(r"^-O(?:[0-3]|fast|s|z|g)?$")
MSVC_OPT_RE = re.compile(r"^/O[012bdgistxy][0-9\-]?$")
MSVC_ARCH_FP_RE = re.compile(r"^/(?:arch|fp):[A-Za-z0-9._-]+$", re.IGNORECASE)
DEFINE_RE = re.compile(r"^[-/]D([A-Za-z_][A-Za-z0-9_]*)(?:=(.*))?$")
MAXRREG_RE = re.compile(r"^--?maxrregcount[=:]?(\d+)$")
FP_FLAG_RE = re.compile(
    r"^(?:-fno-.+|-ffast-math|-ffp-contract=.+|-funsafe-math-optimizations|-ffinite-math-only"
    r"|-freciprocal-math|-fassociative-math|-frounding-math|-ftrapping-math"
    r"|--?(?:fmad|ftz|prec-div|prec-sqrt)(?:=.+)?)$"
)
WRAPPER_FLAGS = frozenset({"-Xcompiler", "--compiler-options", "-Xptxas", "--ptxas-options"})
WRAPPER_FLAG_PREFIXES = ("-Xcompiler=", "--compiler-options=", "-Xptxas=", "--ptxas-options=")

COMMENT_OR_STR_RE = re.compile(r'("(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/)')
PERF_NOTE_RE = re.compile(r"\bperf::state\s*\(\s*\)\s*\.\s*note(?:_engine)?\s*\(")
NVTX_RE = re.compile(r"\b(?:perf::Range|nvtx::\w+|TELA_NVTX\w*|NVTX_RANGE\w*|ScopedRange|nvtxRange\w*)\b")
REG_MODEL_RE = re.compile(r"\b(?:REGISTER_MODEL\w*|register_family|register_factory|register_model|builtin_families)\b")
IFDEF_LINE_RE = re.compile(r"^\s*#\s*(?:(?:ifdef|ifndef)\b|if\b.*\bdefined\b)")
INCLUDE_GUARD_RE = re.compile(r"^\s*#\s*ifndef\s+(?:TELA_)?[A-Z0-9_]+_H(?:PP|UH)?_?\s*$")

CTEST_LINE_RE = re.compile(r"^\s*Test\s+#\d+:\s+(.+?)\s*$")
ANON_NS_DEMANGLED_RE = re.compile(r"(?:\(anonymous namespace\)|_GLOBAL__N_[A-Za-z0-9_.]+)::")
NM_LINE_RE = re.compile(r"^[0-9a-fA-F]+\s+([A-Za-z?])\s+(.+)$")
INTERNAL_SYM_TOKENS = ("(anonymous namespace)", "{lambda", ".cold", ".constprop", ".isra", ".part", ".lto_priv", "[clone ")
CONSERVED_MARKERS = ("perf_note", "nvtx", "register_model")
CONSERVED_CTEST_LABELS = gate_contract.CONSERVED_CTEST_LABELS
CONSERVED_TEST_FP_FLAGS = frozenset({"-fno-fast-math", "-ffp-contract=off"})
PERF_NOTE_TAG_RE = re.compile(
    r'\bperf::state\s*\(\s*\)\s*\.\s*note(?:_engine)?\s*\(\s*"((?:\\.|[^"\\\n])*)"'
)


def norm_posix_path(raw: str) -> str:
    s = raw.replace("\\", "/")
    if WIN_DRIVE_RE.match(s):
        return s[:2] + posixpath.normpath(s[2:])
    out = posixpath.normpath(s)
    return out[2:] if out.startswith("./") else out


def to_repo_rel(raw_file: str, repo_root: Path, raw_dir: str = "") -> str | None:
    f, d = raw_file.replace("\\", "/"), raw_dir.replace("\\", "/")
    prefixes = list(dict.fromkeys(norm_posix_path(str(c)).rstrip("/") for c in (repo_root, repo_root.resolve())))

    def _strip(path_s: str) -> str | None:
        ci = bool(WIN_DRIVE_RE.match(path_s)) or os.name == "nt"
        cmp_s = path_s.lower() if ci else path_s
        for pfx in prefixes:
            if cmp_s.startswith((pfx.lower() if ci else pfx) + "/"):
                return path_s[len(pfx) + 1:]
        return None

    if not (f.startswith("/") or WIN_DRIVE_RE.match(f)):
        if d and (rel := _strip(norm_posix_path(f"{d.rstrip('/')}/{f}"))) is not None:
            return rel
        rel = norm_posix_path(f)
        return None if rel.startswith("..") else rel

    if (rel := _strip(norm_posix_path(f))) is not None:
        return rel
    p = Path(raw_file)
    if p.exists() and (rp := p.resolve()).is_relative_to(rr := repo_root.resolve()):
        return rp.relative_to(rr).as_posix()
    return None


def _split_win_cmd(cmd: str) -> list[str]:
    toks: list[str] = []
    buf: list[str] = []
    in_quote = False
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\":
            bs = 0
            while i + bs < n and cmd[i + bs] == "\\":
                bs += 1
            if i + bs < n and cmd[i + bs] == '"':
                buf.append("\\" * (bs // 2))
                if bs % 2 == 1:
                    buf.append('"')
                    i += bs + 1
                else:
                    i += bs
            else:
                buf.append("\\" * bs)
                i += bs
            continue
        if ch == '"':
            in_quote = not in_quote
            i += 1
            continue
        if ch.isspace() and not in_quote:
            if buf:
                toks.append("".join(buf))
                buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        toks.append("".join(buf))
    return toks


def _tokenize_command(entry: dict) -> list[str]:
    if isinstance(entry.get("arguments"), list):
        return [str(x) for x in entry["arguments"]]
    cmd = str(entry.get("command", ""))
    if not cmd:
        return []
    win = os.name == "nt" or bool(WIN_PATH_IN_CMD_RE.search(cmd))
    return _split_win_cmd(cmd) if win else shlex.split(cmd, posix=True)


def _expand_wrapper_flags(tokens: list[str]) -> list[str]:
    expanded: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        i += 1
        payload: str | None = None
        if tok in WRAPPER_FLAGS and i < n:
            payload, i = tokens[i], i + 1
        else:
            for pfx in WRAPPER_FLAG_PREFIXES:
                if tok.startswith(pfx):
                    payload = tok[len(pfx):]
                    break
        if payload is not None:
            expanded.extend(p for p in re.split(r"[\s,]+", payload.strip("\"'")) if p)
        else:
            expanded.append(tok)
    return expanded


def extract_critical_flags(tokens: list[str]) -> list[str]:
    expanded = _expand_wrapper_flags(tokens)
    out: set[str] = set()
    i, n = 0, len(expanded)
    while i < n:
        tok = expanded[i]
        i += 1
        if tok in ("-D", "/D") and i < n:
            tok, i = tok + expanded[i], i + 1
        elif tok in ("-maxrregcount", "--maxrregcount") and i < n and expanded[i].isdigit():
            out.add(f"-maxrregcount={expanded[i]}")
            i += 1
            continue
        elif tok in ("-gencode", "--generate-code") and i < n:
            out.add(f"--generate-code={expanded[i]}")
            i += 1
            continue
        elif tok in ("-arch", "--gpu-architecture") and i < n:
            out.add(f"--gpu-architecture={expanded[i]}")
            i += 1
            continue

        if m := MAXRREG_RE.match(tok):
            out.add(f"-maxrregcount={m.group(1)}")
        elif tok.startswith(("-gencode=", "--generate-code=")):
            out.add("--generate-code=" + tok.split("=", 1)[1])
        elif tok.startswith(("-arch=", "--gpu-architecture=")):
            out.add("--gpu-architecture=" + tok.split("=", 1)[1])
        elif (tok.startswith("-m") and len(tok) > 2) or FP_FLAG_RE.match(tok):
            out.add(tok)
        elif tok in ("--use_fast_math", "-use_fast_math"):
            out.add("--use_fast_math")
        elif POSIX_OPT_RE.match(tok) or MSVC_OPT_RE.match(tok) or MSVC_ARCH_FP_RE.match(tok):
            out.add(tok)
        elif m := DEFINE_RE.match(tok):
            val = m.group(2)
            if val is None or ("/" not in val and "\\" not in val):
                out.add(tok)
    return sorted(out)


def collect_compile_flags(repo_root: Path, build_dir: Path | None) -> dict[str, list[str]]:
    if build_dir is None or not (cc_path := build_dir / "compile_commands.json").is_file():
        return {}
    by_file: dict[str, set[str]] = {}
    for entry in json.loads(cc_path.read_text(encoding="utf-8")):
        if not isinstance(entry, dict) or "file" not in entry:
            continue
        rel = to_repo_rel(str(entry["file"]), repo_root, str(entry.get("directory", "")))
        if rel:
            by_file.setdefault(rel, set()).update(extract_critical_flags(_tokenize_command(entry)))
    return {k: sorted(v) for k, v in sorted(by_file.items())}


def strip_cpp_comments(text: str, *, keep_strings: bool = False) -> str:
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith("//"):
            return ""
        if s.startswith("/*"):
            return "\n" * s.count("\n")
        if keep_strings:
            return s
        return '""' if s.startswith('"') else "''"

    return COMMENT_OR_STR_RE.sub(_repl, text)


def collect_source_markers(repo_root: Path, scopes: list[str]) -> dict[str, object]:
    counts: dict[str, object] = {
        "perf_note": 0,
        "nvtx": 0,
        "register_model": 0,
        "ifdef_guard": 0,
        "total_code_lines": 0,
        "files_scanned": 0,
    }
    perf_note_tags: set[str] = set()
    seen: set[Path] = set()
    for scope in scopes:
        base = (repo_root / norm_posix_path(scope)).resolve()
        if not base.exists():
            continue
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for path in files:
            if path.suffix.lower() not in CPP_EXTS or path in seen:
                continue
            seen.add(path)
            counts["files_scanned"] = int(counts["files_scanned"]) + 1
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            stripped = strip_cpp_comments(raw_text)
            keep_str = strip_cpp_comments(raw_text, keep_strings=True)
            counts["perf_note"] = int(counts["perf_note"]) + len(PERF_NOTE_RE.findall(stripped))
            counts["nvtx"] = int(counts["nvtx"]) + len(NVTX_RE.findall(stripped))
            counts["register_model"] = int(counts["register_model"]) + len(REG_MODEL_RE.findall(stripped))
            for tag_m in PERF_NOTE_TAG_RE.finditer(keep_str):
                if tag_m.group(1):
                    perf_note_tags.add(tag_m.group(1))
            for line in stripped.splitlines():
                if line.strip():
                    counts["total_code_lines"] = int(counts["total_code_lines"]) + 1
                if IFDEF_LINE_RE.match(line) and not INCLUDE_GUARD_RE.match(line):
                    counts["ifdef_guard"] = int(counts["ifdef_guard"]) + 1
    counts["perf_note_tags"] = sorted(perf_note_tags)
    return counts


def collect_ctest_tests(build_dir: Path | None, ctest_bin: str = "ctest") -> list[str] | None:
    if build_dir is None or not (build_dir / "CTestTestfile.cmake").is_file():
        return None
    cmd = [ctest_bin, "--test-dir", str(build_dir), *gate_contract.ctest_cfg_flags(build_dir), "-N"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ctest -N failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return sorted({m.group(1) for line in proc.stdout.splitlines() if (m := CTEST_LINE_RE.match(line))})


def collect_ctest_metadata(build_dir: Path | None, ctest_bin: str = "ctest") -> dict[str, dict[str, object]] | None:
    if build_dir is None or not (build_dir / "CTestTestfile.cmake").is_file():
        return None
    cmd = [
        ctest_bin,
        "--test-dir",
        str(build_dir),
        *gate_contract.ctest_cfg_flags(build_dir),
        "--show-only=json-v1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return None
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    tests = doc.get("tests")
    if not isinstance(tests, list):
        return None
    out: dict[str, dict[str, object]] = {}
    for item in tests:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        props = {
            p.get("name"): p.get("value")
            for p in (item.get("properties") or [])
            if isinstance(p, dict) and p.get("name")
        }
        raw_labels = props.get("LABELS") or []
        labels = sorted(
            {
                str(lbl)
                for lbl in (raw_labels if isinstance(raw_labels, list) else [raw_labels])
                if str(lbl) in CONSERVED_CTEST_LABELS
            }
        )
        raw_locks = props.get("RESOURCE_LOCK") or []
        locks = sorted(
            {
                str(lk)
                for lk in (raw_locks if isinstance(raw_locks, list) else [raw_locks])
                if str(lk)
            }
        )
        timeout = props.get("TIMEOUT")
        timeout_val = float(timeout) if isinstance(timeout, (int, float)) else None
        out[str(item["name"])] = {
            "labels": labels,
            "timeout": timeout_val,
            "resource_lock": locks,
        }
    return dict(sorted(out.items()))


def collect_cuda_kernels(build_dir: Path | None, skip: bool, cuobjdump_arg: str | None, jobs: int) -> dict[str, dict[str, int]] | None:
    if build_dir is None or skip or not build_dir.exists():
        return None
    targets = check_spills.discover_targets([str(build_dir)], include_tests=False)
    if not targets:
        return None
    try:
        cuobjdump = check_spills.find_tool("cuobjdump", cuobjdump_arg)
    except FileNotFoundError as exc:
        print(f"check_refactor_parity: skipping cuda_kernels ({exc})", file=sys.stderr)
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        inspected = list(ex.map(lambda t: check_spills.inspect_file(cuobjdump, t, build_dir), targets))
    if errors := [(rel, err) for _rows, rel, err in inspected if err]:
        raise RuntimeError(f"cuobjdump failed on {errors[0][0]}: {errors[0][1]}")
    raw = [row for rows, _rel, _err in inspected for row in rows]
    demangled = check_spills.demangle_batch([r[2] for r in raw])

    kernels: dict[str, dict[str, int]] = {}
    for _rel, arch, mangled, regs, _smem, stack, local, stl, ldl in raw:
        clean = ANON_NS_DEMANGLED_RE.sub("", demangled.get(mangled, mangled)).strip()
        if clean == mangled:
            clean = check_spills.mangled_stem(mangled)
        key = f"{arch}::{clean}"
        metrics = {"regs": regs, "stack": stack, "local": local, "stl": stl, "ldl": ldl}
        if key not in kernels:
            kernels[key] = metrics
        else:
            kernels[key] = {k: max(kernels[key][k], v) for k, v in metrics.items()}
    return dict(sorted(kernels.items()))


def collect_exported_symbols(build_dir: Path | None, binary_arg: str | None, nm_arg: str | None) -> dict[str, object] | None:
    cands = [Path(binary_arg)] if binary_arg else (
        [build_dir / "tela", build_dir / "tela.exe", build_dir / "Release" / "tela.exe"] if build_dir else []
    )
    bin_path = next((p for p in cands if p.is_file()), None)
    nm = nm_arg or shutil.which("nm")
    if bin_path is None or not nm:
        return None
    proc = subprocess.run([nm, "-C", "--defined-only", str(bin_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return None
    syms = sorted({
        sym for line in proc.stdout.splitlines()
        if (m := NM_LINE_RE.match(line)) and m.group(1) == "T"
        and (sym := m.group(2).strip()).startswith("tela::")
        and not any(tok in sym for tok in INTERNAL_SYM_TOKENS)
    })
    return {
        "binary": bin_path.name,
        "tela_T_count": len(syms),
        "tela_T_sha256": hashlib.sha256("\n".join(syms).encode("utf-8")).hexdigest(),
        "tela_T": syms,
    }


def parse_rename_map(raw_items: list[str]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"invalid --rename-map '{item}' (expected old=new or old=new1,new2)")
        old, rhs = item.split("=", 1)
        old_n = norm_posix_path(old.strip())
        targets = [norm_posix_path(p.strip()) for p in rhs.split(",") if p.strip()]
        if not old_n or not targets:
            raise ValueError(f"invalid --rename-map '{item}' (empty source or target)")
        mapping[old_n] = list(dict.fromkeys([*mapping.get(old_n, []), *targets]))
    return mapping


def _is_test_tu(path_s: str) -> bool:
    return path_s.startswith(("native/tests/", "tests/"))


def compare_snapshots(
    before: dict,
    after: dict,
    rename_map: dict[str, list[str]],
    allow_reg_delta: bool = False,
    strict_symbols: bool = False,
    *,
    allow_test_consolidation: bool = False,
    allow_prod_consolidation: bool = False,
    matrix_receipt: Path | None = None,
    purge_receipt: Path | None = None,
    deleted_tus: set[str] | None = None,
    deleted_kernels: set[str] | None = None,
    protected_tests: set[str] | None = None,
) -> tuple[bool, list[str]]:
    lines: list[str] = []
    ok = True
    checked = 0
    norm_deleted_tus = {norm_posix_path(p) for p in (deleted_tus or set())}
    norm_deleted_kernels = set(deleted_kernels or set())
    norm_protected_tests = set(protected_tests or set())

    if allow_test_consolidation:
        if matrix_receipt is None:
            ok = False
            lines.append("[FAIL] test_consolidation: --allow-test-consolidation requires --matrix-receipt")
        else:
            m_ok, m_errs = gate_contract.validate_matrix_receipt(matrix_receipt)
            if not m_ok:
                ok = False
                lines.extend(["[FAIL] test_consolidation: invalid matrix receipt", *(f"  {e}" for e in m_errs)])
            else:
                lines.append(f"[PASS] test_consolidation: matrix receipt verified ({matrix_receipt.name})")
        if purge_receipt is None:
            ok = False
            lines.append("[FAIL] test_consolidation: --allow-test-consolidation requires --purge-receipt")
        else:
            p_ok, p_errs = gate_contract.validate_purge_receipt(purge_receipt)
            if not p_ok:
                ok = False
                lines.extend(["[FAIL] test_consolidation: invalid purge receipt", *(f"  {e}" for e in p_errs)])
            else:
                lines.append(f"[PASS] test_consolidation: purge receipt verified ({purge_receipt.name})")

    if allow_prod_consolidation and norm_deleted_kernels:
        if matrix_receipt is None:
            ok = False
            lines.append("[FAIL] prod_consolidation: --deleted-kernel requires --matrix-receipt")
        else:
            m_ok, m_errs = gate_contract.validate_matrix_receipt(matrix_receipt)
            if not m_ok:
                ok = False
                lines.extend(["[FAIL] prod_consolidation: invalid matrix receipt", *(f"  {e}" for e in m_errs)])

    b_flags, a_flags = before.get("compile_flags") or {}, after.get("compile_flags") or {}
    if b_flags:
        checked += 1
        if not a_flags:
            ok = False
            lines.append(f"[FAIL] compile_flags: present in before ({len(b_flags)} TU(s)) but missing/empty in after")
        else:
            errs: list[str] = []
            for old_p, old_fl in sorted(b_flags.items()):
                if allow_test_consolidation and _is_test_tu(old_p) and old_p not in a_flags and old_p not in rename_map:
                    continue
                if allow_prod_consolidation and old_p in norm_deleted_tus:
                    continue
                for new_p in rename_map.get(old_p, [old_p]):
                    if new_p not in a_flags:
                        errs.append(f"  missing TU: {old_p} -> {new_p}")
                    elif a_flags[new_p] != old_fl:
                        missing_fl = sorted(set(old_fl) - set(a_flags[new_p]))
                        added_fl = sorted(set(a_flags[new_p]) - set(old_fl))
                        if allow_prod_consolidation and old_p in rename_map and not missing_fl:
                            continue
                        tag = f"{old_p} -> {new_p}" if new_p != old_p else old_p
                        errs.append(f"  flag drift in {tag}: missing={missing_fl} added={added_fl}")
            if allow_test_consolidation:
                for p, old_fl in sorted(b_flags.items()):
                    if _is_test_tu(p) and p in a_flags:
                        req_fp = CONSERVED_TEST_FP_FLAGS & set(old_fl)
                        dropped_fp = sorted(req_fp - set(a_flags[p]))
                        if dropped_fp:
                            errs.append(f"  dropped FP flags on surviving test TU {p}: {dropped_fp}")
            ok &= not errs
            lines.extend([f"[FAIL] compile_flags: {len(errs)} violation(s) across {len(b_flags)} TU(s)", *errs[:30]] if errs else [f"[PASS] compile_flags: {len(b_flags)} TU(s) conserved"])
    else:
        lines.append("[SKIP] compile_flags: not present in before snapshot")

    b_kern, a_kern = before.get("cuda_kernels"), after.get("cuda_kernels")
    if b_kern is not None:
        checked += 1
        if a_kern is None:
            ok = False
            lines.append(f"[FAIL] cuda_kernels: present in before ({len(b_kern)}) but missing in after")
        else:
            errs = []
            for k, bm in sorted(b_kern.items()):
                if (am := a_kern.get(k)) is None:
                    k_short = k.split("::", 1)[-1]
                    if allow_prod_consolidation and (k in norm_deleted_kernels or k_short in norm_deleted_kernels):
                        continue
                    errs.append(f"  missing kernel: {k}")
                    continue
                bad = [f"{m} {bm[m]}->{am[m]}" for m in ("stl", "ldl", "local") if am[m] > bm[m]]
                if not allow_reg_delta and am["regs"] != bm["regs"]:
                    bad.append(f"regs {bm['regs']}->{am['regs']}")
                if bad:
                    errs.append(f"  kernel regression {k}: {', '.join(bad)}")
            ok &= not errs
            lines.extend([f"[FAIL] cuda_kernels: {len(errs)} violation(s) across {len(b_kern)} kernel(s)", *errs[:30]] if errs else [f"[PASS] cuda_kernels: {len(b_kern)} kernel(s) conserved (0 spill/reg regressions)"])
    else:
        lines.append("[SKIP] cuda_kernels: not present in before snapshot")

    b_tests, a_tests = before.get("ctest_tests"), after.get("ctest_tests")
    if b_tests is not None:
        checked += 1
        if a_tests is None:
            ok = False
            lines.append(f"[FAIL] ctest_tests: present in before ({len(b_tests)}) but missing in after")
        elif allow_test_consolidation:
            missing_prot = sorted((norm_protected_tests & set(b_tests)) - set(a_tests))
            if not a_tests:
                ok = False
                lines.append("[FAIL] ctest_tests: after snapshot has 0 tests under --allow-test-consolidation")
            elif missing_prot:
                ok = False
                lines.append(f"[FAIL] ctest_tests: protected test(s) dropped: {missing_prot}")
            else:
                lines.append(f"[PASS] ctest_tests: consolidated {len(b_tests)}->{len(a_tests)} test(s) (receipt-verified)")
        elif missing_t := sorted(set(b_tests) - set(a_tests)):
            ok = False
            lines.append(f"[FAIL] ctest_tests: {len(missing_t)} dropped test(s): {missing_t[:20]}")
        else:
            added_t = sorted(set(a_tests) - set(b_tests))
            extra = f" (+{len(added_t)} new)" if added_t else ""
            lines.append(f"[PASS] ctest_tests: {len(b_tests)}/{len(b_tests)} test(s) conserved{extra}")
    else:
        lines.append("[SKIP] ctest_tests: not present in before snapshot")

    b_lbls, a_lbls = before.get("ctest_labels"), after.get("ctest_labels")
    if b_lbls is not None:
        checked += 1
        if a_lbls is None:
            ok = False
            lines.append(f"[FAIL] ctest_labels: present in before ({len(b_lbls)}) but missing in after")
        elif allow_test_consolidation:
            errs = []
            before_classes = {str(lbl) for lbls in b_lbls.values() for lbl in lbls if str(lbl) in CONSERVED_CTEST_LABELS}
            after_classes = {str(lbl) for lbls in a_lbls.values() for lbl in lbls if str(lbl) in CONSERVED_CTEST_LABELS}
            emptied = sorted(before_classes - after_classes)
            if emptied:
                errs.append(f"  conserved CTest label class(es) emptied: {emptied}")
            for tname in sorted(norm_protected_tests):
                if tname in b_lbls:
                    req = {str(l) for l in b_lbls[tname] if str(l) in CONSERVED_CTEST_LABELS}
                    got = {str(l) for l in a_lbls.get(tname, [])}
                    dropped = sorted(req - got)
                    if dropped:
                        errs.append(f"  protected test '{tname}' dropped labels: {dropped}")
            ok &= not errs
            lines.extend(
                [f"[FAIL] ctest_labels: {len(errs)} violation(s) under --allow-test-consolidation", *errs[:30]]
                if errs
                else [f"[PASS] ctest_labels: all conserved label classes preserved ({','.join(sorted(before_classes))})"]
            )
        else:
            errs = []
            for tname, old_labs in sorted(b_lbls.items()):
                old_set = {l for l in old_labs if l in CONSERVED_CTEST_LABELS}
                if not old_set:
                    continue
                new_set = set(a_lbls.get(tname, []))
                dropped = sorted(old_set - new_set)
                if dropped:
                    errs.append(f"  {tname}: dropped conserved label(s) {dropped}")
            ok &= not errs
            lines.extend(
                [f"[FAIL] ctest_labels: {len(errs)} violation(s)", *errs[:30]]
                if errs
                else [f"[PASS] ctest_labels: {len(b_lbls)} test(s) conserved ({'/'.join(sorted(CONSERVED_CTEST_LABELS))})"]
            )
    else:
        lines.append("[SKIP] ctest_labels: not present in before snapshot")

    b_meta, a_meta = before.get("ctest_properties"), after.get("ctest_properties")
    if b_meta is not None:
        checked += 1
        if a_meta is None:
            ok = False
            lines.append(f"[FAIL] ctest_properties: present in before ({len(b_meta)}) but missing in after")
        else:
            errs = []
            for tname, old_info in sorted(b_meta.items()):
                if allow_test_consolidation and tname not in a_meta and tname not in norm_protected_tests:
                    continue
                new_info = a_meta.get(tname) or {}
                old_locks = set(old_info.get("resource_lock") or [])
                new_locks = set(new_info.get("resource_lock") or [])
                if missing_locks := sorted(old_locks - new_locks):
                    errs.append(f"  {tname}: dropped RESOURCE_LOCK {missing_locks}")
                old_to = old_info.get("timeout")
                new_to = new_info.get("timeout")
                if old_to is not None:
                    if new_to is None:
                        errs.append(f"  {tname}: dropped TIMEOUT ({old_to}s)")
                    elif float(new_to) < float(old_to):
                        errs.append(f"  {tname}: shrank TIMEOUT ({old_to}s -> {new_to}s)")
            ok &= not errs
            lines.extend(
                [f"[FAIL] ctest_properties: {len(errs)} violation(s)", *errs[:30]]
                if errs
                else [f"[PASS] ctest_properties: {len(b_meta)} test(s) conserved TIMEOUT & RESOURCE_LOCK"]
            )
    else:
        lines.append("[SKIP] ctest_properties: not present in before snapshot")

    b_m, a_m = before.get("source_markers"), after.get("source_markers")
    if b_m:
        checked += 1
        if not a_m:
            ok = False
            lines.append("[FAIL] source_markers: present in before but missing/empty in after")
        elif int(b_m.get("files_scanned", 0)) > 0 and int(a_m.get("files_scanned", 0)) == 0:
            ok = False
            lines.append(f"[FAIL] source_markers: before scanned {int(b_m['files_scanned'])} file(s) but after scanned 0")
        elif allow_prod_consolidation:
            errs = []
            if int(b_m.get("register_model", 0)) != int(a_m.get("register_model", 0)):
                errs.append(
                    f"  register_model: before={int(b_m.get('register_model', 0))} after={int(a_m.get('register_model', 0))}"
                )
            b_tags = set(b_m.get("perf_note_tags") or [])
            a_tags = set(a_m.get("perf_note_tags") or [])
            dropped_tags = sorted(b_tags - a_tags)
            if dropped_tags:
                errs.append(f"  dropped unique perf_note tag(s): {dropped_tags}")
            ok &= not errs
            if errs:
                lines.extend([f"[FAIL] source_markers: {len(errs)} prod-consolidation violation(s)", *errs])
            else:
                lines.append(
                    f"[PASS] source_markers: unique perf_note_tags conserved ({len(b_tags)}->{len(a_tags)}), "
                    f"register_model={b_m.get('register_model', 0)}"
                )
        else:
            errs = [f"  {k}: before={int(b_m.get(k, 0))} after={int(a_m.get(k, 0))} (delta={int(a_m.get(k, 0)) - int(b_m.get(k, 0)):+d})" for k in CONSERVED_MARKERS if int(b_m.get(k, 0)) != int(a_m.get(k, 0))]
            ok &= not errs
            if errs:
                lines.extend([f"[FAIL] source_markers: {len(errs)} marker count mismatch(es)", *errs])
            else:
                summary = ", ".join(f"{k}={b_m.get(k, 0)}" for k in CONSERVED_MARKERS)
                lines.append(f"[PASS] source_markers: {summary} (ifdef_guard={b_m.get('ifdef_guard', 0)}->{a_m.get('ifdef_guard', 0)}, code_lines={b_m.get('total_code_lines', 0)}->{a_m.get('total_code_lines', 0)})")
    else:
        lines.append("[SKIP] source_markers: not present in before snapshot")

    b_sym, a_sym = before.get("exported_symbols"), after.get("exported_symbols")
    if b_sym:
        checked += 1
        if not a_sym:
            if strict_symbols:
                ok = False
                lines.append(f"[FAIL] exported_symbols: present in before ({len(b_sym.get('tela_T', []))}) but missing in after")
            else:
                lines.append("[INFO] exported_symbols: present in before but missing in after (pass --strict-symbols to fail)")
        else:
            b_set, a_set = set(b_sym.get("tela_T", [])), set(a_sym.get("tela_T", []))
            missing_s = sorted(b_set - a_set)
            if missing_s and strict_symbols:
                ok = False
                lines.extend([f"[FAIL] exported_symbols: {len(missing_s)} missing tela:: T symbol(s)", *(f"  missing symbol: {s}" for s in missing_s[:20])])
            elif missing_s:
                lines.append(f"[INFO] exported_symbols: {len(b_set)}->{len(a_set)} tela:: T symbols ({len(missing_s)} renamed/removed; pass --strict-symbols to fail)")
            else:
                lines.append(f"[PASS] exported_symbols: {len(b_set)} tela:: T symbols conserved")
    elif strict_symbols:
        ok = False
        lines.append("[FAIL] exported_symbols: --strict-symbols requested but missing in before snapshot")
    else:
        lines.append("[SKIP] exported_symbols: not present in before snapshot")

    if checked == 0:
        ok = False
        lines.append("[FAIL] compare: no checkable conservation sections present in before snapshot")

    return ok, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-way mechanical refactor conservation guard.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("snapshot", help="Capture deterministic conservation receipt JSON")
    sp.add_argument("--repo", default=".", help="Repository root directory")
    sp.add_argument("--build", default=None, help="CMake build directory")
    sp.add_argument("--scope", action="append", default=None, help="Source marker scope relative to --repo (repeatable; default: native/src/models)")
    sp.add_argument("--out", default=None, help="Output JSON file path (default: stdout)")
    sp.add_argument("--skip-kernels", action="store_true", help="Skip cuobjdump kernel inspection")
    sp.add_argument("--binary", default=None, help="Optional binary path for exported symbol capture")
    sp.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    sp.add_argument("--ctest", default="ctest", help="Explicit path to ctest")
    sp.add_argument("--nm", default=None, help="Explicit path to nm")
    sp.add_argument("--jobs", type=int, default=min(16, max(1, os.cpu_count() or 4)), help="Parallel cuobjdump workers")

    cp = sub.add_parser("compare", help="Verify zero silent drops between two snapshots")
    cp.add_argument("--before", required=True, help="Before-refactor snapshot JSON")
    cp.add_argument("--after", required=True, help="After-refactor snapshot JSON")
    cp.add_argument("--rename-map", action="append", default=[], help="TU rename/split mapping: old=new or old=new1,new2 (repeatable)")
    cp.add_argument("--allow-reg-delta", action="store_true", help="Allow CUDA kernel register count changes (still blocks spill regressions)")
    cp.add_argument("--strict-symbols", action="store_true", help="Fail if any defined tela:: T symbol disappears")
    cp.add_argument("--allow-test-consolidation", action="store_true", help="Approve N:1 test collapse (requires --matrix-receipt and --purge-receipt)")
    cp.add_argument("--allow-prod-consolidation", action="store_true", help="Approve production consolidation (--deleted-tu, N:1 --rename-map, unique perf_note_tags)")
    cp.add_argument("--matrix-receipt", default=None, help="Passing receipt JSON from matrix ledger verification")
    cp.add_argument("--purge-receipt", default=None, help="Passing receipt JSON from mutation purge verification")
    cp.add_argument("--deleted-tu", action="append", default=[], help="Explicitly deleted production TU path (with --allow-prod-consolidation)")
    cp.add_argument("--deleted-kernel", action="append", default=[], help="Explicitly deleted CUDA kernel name (with --allow-prod-consolidation + --matrix-receipt)")
    cp.add_argument("--protected-test", action="append", default=[], help="Protected CTest name that must not be dropped under --allow-test-consolidation")

    args = ap.parse_args(argv)
    if args.cmd == "snapshot":
        repo_root, build_dir, scopes = Path(args.repo), Path(args.build) if args.build else None, args.scope or ["native/src/models"]
        ctest_meta = collect_ctest_metadata(build_dir, args.ctest)
        payload = {
            "schema_version": 1,
            "scope": scopes,
            "compile_flags": collect_compile_flags(repo_root, build_dir),
            "source_markers": collect_source_markers(repo_root, scopes),
            "ctest_tests": collect_ctest_tests(build_dir, args.ctest),
            "ctest_labels": (
                {name: list(info["labels"]) for name, info in ctest_meta.items()} if ctest_meta is not None else None
            ),
            "ctest_properties": ctest_meta,
            "cuda_kernels": collect_cuda_kernels(build_dir, args.skip_kernels, args.cuobjdump, args.jobs),
            "exported_symbols": collect_exported_symbols(build_dir, args.binary, args.nm),
        }
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
            m = payload["source_markers"]
            print(
                f"snapshot written to {out_p} (TUs={len(payload['compile_flags'])}, "
                f"kernels={len(payload['cuda_kernels']) if payload['cuda_kernels'] is not None else 'skip'}, "
                f"tests={len(payload['ctest_tests']) if payload['ctest_tests'] is not None else 'skip'}, "
                f"markers={m['perf_note']} perf_note/{m['nvtx']} nvtx/{m['register_model']} register_model)"
            )
        else:
            sys.stdout.write(text)
        return 0

    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    after = json.loads(Path(args.after).read_text(encoding="utf-8"))
    try:
        rename_map = parse_rename_map(args.rename_map)
    except ValueError as exc:
        print(f"check_refactor_parity: {exc}", file=sys.stderr)
        return 2
    ok, report = compare_snapshots(
        before,
        after,
        rename_map,
        args.allow_reg_delta,
        args.strict_symbols,
        allow_test_consolidation=args.allow_test_consolidation,
        allow_prod_consolidation=args.allow_prod_consolidation,
        matrix_receipt=Path(args.matrix_receipt) if args.matrix_receipt else None,
        purge_receipt=Path(args.purge_receipt) if args.purge_receipt else None,
        deleted_tus=set(args.deleted_tu),
        deleted_kernels=set(args.deleted_kernel),
        protected_tests=set(args.protected_test),
    )
    print("\n".join(report))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
