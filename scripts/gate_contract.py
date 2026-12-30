#!/usr/bin/env python3
"""Shared fail-closed verification gate primitives for tela CI & local gates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSERVED_CTEST_LABELS: frozenset[str] = frozenset(
    {"cpu", "mt", "l0", "l1", "sanitizer_fast", "sanitizer_kernel", "sanitizer_lifecycle", "bench"}
)
SANITIZER_FAST_LABEL = "sanitizer_fast"
SANITIZER_KERNEL_LABEL = "sanitizer_kernel"
SANITIZER_LIFECYCLE_LABEL = "sanitizer_lifecycle"

VALID_SANITIZER_TOOLS: tuple[str, ...] = ("memcheck", "synccheck", "racecheck", "initcheck")
SANITIZER_KERNEL_TOOLS: tuple[str, ...] = ("memcheck", "synccheck", "racecheck", "initcheck")
SANITIZER_LIFECYCLE_TOOLS: tuple[str, ...] = ("memcheck",)

SANITIZER_SUMMARY_RE = re.compile(
    r"(?:ERROR SUMMARY|RACECHECK SUMMARY|SYNCCHECK SUMMARY|INITCHECK SUMMARY):.*"
)
SANITIZER_ZERO_ERRORS_RE = re.compile(
    r"(?:ERROR|RACECHECK|SYNCCHECK|INITCHECK)\s+SUMMARY:\s*0\s+(?:errors?|hazards?)\b",
    re.IGNORECASE,
)

_SKIPPED_LOG_RE = re.compile(r"\*\*\*Skipped|Not Run|did not run")
_PASSED_LINE_RE = re.compile(r"   Passed\s+\d")


def is_ci_env(env: dict[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    raw = str(src.get("CI", "")).strip().lower()
    return bool(raw) and raw not in ("0", "false", "no")


def fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(
        r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M
    ):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def default_ctest_jobs() -> int:
    return max(1, os.cpu_count() or 1)


def discover_ctest_json(
    build_dir: Path,
    label: str | None = None,
    ctest_bin: str = "ctest",
) -> list[dict]:
    cmd = [ctest_bin, "--test-dir", str(build_dir), *ctest_cfg_flags(build_dir), "--show-only=json-v1"]
    if label:
        cmd += ["-L", label]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"ctest discovery failed (rc={proc.returncode}): {detail}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from ctest --show-only=json-v1: {exc}") from exc
    tests = payload.get("tests")
    if not isinstance(tests, list):
        raise RuntimeError("ctest --show-only=json-v1 returned non-list 'tests'")
    return tests


def verify_ctest_zero_skip_log(
    log: str,
    expected: int,
    repeat: int = 1,
    label: str = "",
) -> tuple[bool, str]:
    if expected <= 0:
        return False, f"expected > 0 '{label}' tests, got {expected}"
    if repeat <= 0:
        return False, f"repeat must be >= 1, got {repeat}"
    lines = log.splitlines()
    passed = sum(1 for ln in lines if _PASSED_LINE_RE.search(ln))
    expected_runs = expected * repeat
    skipped = bool(_SKIPPED_LOG_RE.search(log))
    summary_ok = bool(re.search(rf"100% tests passed(, 0 tests failed)? out of {expected}\b", log))
    if skipped or not summary_ok or passed != expected_runs:
        return (
            False,
            f"expected {expected}/{expected} '{label}' tests passed ({expected_runs} runs) "
            f"with 0 skipped (counted passed={passed}, skipped={skipped}, summary_ok={summary_ok})",
        )
    return True, f"{expected}/{expected} passed ({expected_runs} runs, 0 skipped)"


def ctest_zero_skip(
    build_dir: Path,
    label: str,
    filt: str | None = None,
    repeat: int = 1,
    hide_gpu: bool = False,
    jobs: int | None = None,
    env_extra: dict[str, str] | None = None,
    ctest_bin: str = "ctest",
    cwd: Path | None = None,
) -> None:
    work_dir = cwd or ROOT
    cfg = ctest_cfg_flags(build_dir)
    list_cmd = [ctest_bin, "--test-dir", str(build_dir), *cfg, "-L", label, "-N"]
    if filt:
        list_cmd += ["-R", filt]
    list_proc = subprocess.run(
        list_cmd,
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if list_proc.returncode != 0:
        print(
            f"\nGATE FAILED: ctest -N failed (rc={list_proc.returncode}): "
            f"{list_proc.stderr.strip() or list_proc.stdout.strip()}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    m = re.search(r"Total Tests:\s*(\d+)", list_proc.stdout)
    expected = int(m.group(1)) if m else 0
    if expected <= 0:
        print(
            f"\nGATE FAILED: 0 tests matched label '{label}' (cmd: {fmt_cmd(list_cmd)})",
            file=sys.stderr,
        )
        raise SystemExit(1)

    n_jobs = default_ctest_jobs() if jobs is None else max(1, jobs)
    cmd = [
        ctest_bin,
        "--test-dir",
        str(build_dir),
        *cfg,
        "-L",
        label,
        "--no-tests=error",
        "--output-on-failure",
    ]
    if n_jobs > 1:
        cmd += ["-j", str(n_jobs)]
    if filt:
        cmd += ["-R", filt]
    if repeat > 1:
        cmd += ["--repeat", f"until-fail:{repeat}"]

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    if "LSAN_OPTIONS" in env:
        parts = []
        for token in env["LSAN_OPTIONS"].split(":"):
            if token.startswith("suppressions="):
                raw_path = token[len("suppressions="):]
                p = Path(raw_path)
                if not p.is_absolute() and (work_dir / p).is_file():
                    token = f"suppressions={(work_dir / p).resolve()}"
            parts.append(token)
        env["LSAN_OPTIONS"] = ":".join(parts)
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f'\n==> CUDA_VISIBLE_DEVICES="" {fmt_cmd(cmd)}', flush=True)
    else:
        print(f"\n==> {fmt_cmd(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=work_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)
    if rc != 0:
        print(f"\nGATE FAILED (exit {rc}): {fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)

    ok, detail = verify_ctest_zero_skip_log(log, expected, repeat=repeat, label=label)
    if not ok:
        print(f"\nGATE FAILED: {detail}", file=sys.stderr)
        raise SystemExit(1)


def extract_sanitizer_summary(output: str) -> str:
    matches = SANITIZER_SUMMARY_RE.findall(output)
    return matches[-1].strip() if matches else ""


def verify_sanitizer_output(
    returncode: int,
    output: str,
    skip_return_code: int = 77,
) -> tuple[str, str]:
    summary = extract_sanitizer_summary(output)
    if returncode == 0:
        if not summary or not SANITIZER_ZERO_ERRORS_RE.search(summary):
            return "FAIL", summary or "missing compute-sanitizer 0-error summary"
        return "PASS", summary
    if returncode == skip_return_code:
        return "SKIP", summary or f"process exited with skip code {skip_return_code}"
    return "FAIL", summary or f"non-zero exit code {returncode}"


def evaluate_sanitizer_totals(passed: int, skipped: int, failed: int) -> bool:
    """Fail closed if any sanitizer run failed, skipped, or 0 runs passed."""
    return failed == 0 and skipped == 0 and passed > 0


def compute_receipt_sha256(doc: dict) -> str:
    payload = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_matrix_receipt(path: Path) -> tuple[bool, list[str]]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"cannot read matrix receipt '{path}': {exc}"]
    if not isinstance(doc, dict):
        return False, [f"matrix receipt '{path}' is not a JSON object"]
    errs: list[str] = []
    if doc.get("status") != "PASS":
        errs.append(f"matrix receipt status is {doc.get('status')!r} (expected 'PASS')")
    if doc.get("missing_cells", 1) != 0:
        errs.append(f"matrix receipt has missing_cells={doc.get('missing_cells')}")
    if doc.get("missing_binaries"):
        errs.append(f"matrix receipt has missing_binaries={doc.get('missing_binaries')}")
    if doc.get("invalid_entries", 1) != 0:
        errs.append(f"matrix receipt has invalid_entries={doc.get('invalid_entries')}")
    if int(doc.get("total_entries", 0)) <= 0:
        errs.append("matrix receipt has 0 total_entries")
    return not errs, errs


def validate_purge_receipt(path: Path) -> tuple[bool, list[str]]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"cannot read purge receipt '{path}': {exc}"]
    if not isinstance(doc, dict):
        return False, [f"purge receipt '{path}' is not a JSON object"]
    errs: list[str] = []
    if doc.get("status") != "PASS":
        errs.append(f"purge receipt status is {doc.get('status')!r} (expected 'PASS')")
    killed_old = doc.get("killed_by_old")
    killed_new = doc.get("killed_by_new")
    if not isinstance(killed_old, int) or killed_old <= 0:
        errs.append(f"purge receipt requires killed_by_old > 0 (got {killed_old!r})")
    if not isinstance(killed_new, int) or (isinstance(killed_old, int) and killed_new < killed_old):
        errs.append(f"purge receipt requires killed_by_new >= killed_by_old (got {killed_new!r} < {killed_old!r})")
    uncovered = doc.get("uncovered_by_new")
    if not isinstance(uncovered, list) or len(uncovered) > 0:
        errs.append(f"purge receipt has uncovered mutants: {uncovered!r}")
    cov_old = doc.get("covered_branches_old")
    cov_new = doc.get("covered_branches_new")
    if not isinstance(cov_old, int) or not isinstance(cov_new, int) or cov_new < cov_old:
        errs.append(f"purge receipt branch conservation failed: {cov_old!r} -> {cov_new!r}")
    eq_before = doc.get("equiv_ok_before", 0)
    eq_after = doc.get("equiv_ok_after", 0)
    if not isinstance(eq_before, int) or not isinstance(eq_after, int) or eq_after > eq_before:
        errs.append(f"purge receipt equiv_ok count increased: {eq_before!r} -> {eq_after!r}")
    prot_dropped = doc.get("protected_ifdef_dropped", [])
    if not isinstance(prot_dropped, list) or len(prot_dropped) > 0:
        errs.append(f"purge receipt dropped protected #ifdef test blocks: {prot_dropped!r}")
    if "receipt_sha256" in doc:
        expected_hash = compute_receipt_sha256(doc)
        if doc.get("receipt_sha256") != expected_hash:
            errs.append("purge receipt_sha256 mismatch (tampered or corrupt receipt)")
    return not errs, errs


_CPP_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
)
_UNPAREN_MINMAX_RE = re.compile(r"\b(?:min|max)\s*\(")
_CUDA_HEADER_INC_RE = re.compile(r'^\s*#\s*include\s*[<"]cuda', re.IGNORECASE)
_CUDA_ODR_MACRO_RE = re.compile(
    r"\b(?:TELA_HAS_SM\d+\w*|CUDART_VERSION|CUDA_VERSION|TELA_ENABLE_CUDA|TELA_STATIC_CRT|_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)\b"
)
_CUDA_PP_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*\bTELA_HAS_CUDA(?:_RUNTIME)?\b")
_SCOPE_TOKEN_RE = re.compile(r"\b(?:namespace|struct|class|union)\b|[{};]")


def _strip_comments_and_strings(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return '""' if tok.startswith('"') else "''"

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, text)


def scan_public_headers(include_dir: Path) -> list[str]:
    """Audit public SDK headers (native/include/tela/*.h) for Windows/CUDA ABI & ODR traps."""
    if not include_dir.is_dir():
        return [f"public header directory missing: {include_dir}"]
    headers = sorted(include_dir.glob("*.h"))
    if not headers:
        return [f"no public headers found in {include_dir}"]

    errors: list[str] = []
    for hdr in headers:
        raw = hdr.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw.splitlines()
        clean = _strip_comments_and_strings(raw)
        brace_stack: list[str] = []
        pending_scope: str | None = None

        for ln, line in enumerate(clean.splitlines(), 1):
            raw_line = raw_lines[ln - 1]
            if _CUDA_HEADER_INC_RE.search(raw_line):
                errors.append(f"{hdr.name}:{ln}: public SDK header must not include CUDA headers")
            m = _CUDA_ODR_MACRO_RE.search(line)
            if m:
                errors.append(
                    f"{hdr.name}:{ln}: CUDA build-macro ({m.group(0)}) "
                    "in public SDK header causes ODR skew"
                )
            if _UNPAREN_MINMAX_RE.search(line):
                errors.append(
                    f"{hdr.name}:{ln}: unparenthesized min/max call breaks <windows.h> without NOMINMAX; "
                    "use (std::min)/(std::max)"
                )
            if _CUDA_PP_GUARD_RE.search(line):
                if "type" in brace_stack:
                    errors.append(
                        f"{hdr.name}:{ln}: TELA_HAS_CUDA guard inside struct/class body; "
                        "allowed strictly on free functions"
                    )
                continue
            if line.lstrip().startswith("#"):
                continue

            scrubbed = re.sub(r"\benum\s+(?:class|struct)\b", "enum", line)
            scrubbed = re.sub(r"\btemplate\s*<[^>]*>", "", scrubbed)
            for tok in _SCOPE_TOKEN_RE.findall(scrubbed):
                if tok == "namespace":
                    pending_scope = "namespace"
                elif tok in ("struct", "class", "union"):
                    pending_scope = "type"
                elif tok == "{":
                    brace_stack.append(pending_scope or "other")
                    pending_scope = None
                elif tok == "}":
                    if brace_stack:
                        brace_stack.pop()
                    pending_scope = None
                elif tok == ";":
                    pending_scope = None

    return errors


def verify_sdk_config_crt_guard(config_path: Path) -> list[str]:
    if not config_path.is_file():
        return [f"TelaConfig missing: {config_path}"]
    text = config_path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    if 'TELA_SDK_MSVC_CRT "MD"' not in text:
        errors.append(f'{config_path.name}: missing TELA_SDK_MSVC_CRT "MD" declaration')
    if "CMAKE_MSVC_RUNTIME_LIBRARY" not in text:
        errors.append(f"{config_path.name}: missing CMAKE_MSVC_RUNTIME_LIBRARY CRT guard")
    if "CMAKE_CXX_FLAGS" not in text:
        errors.append(f"{config_path.name}: missing CMAKE_CXX_FLAGS /MT CRT guard")
    if "FATAL_ERROR" not in text:
        errors.append(f"{config_path.name}: missing FATAL_ERROR on CRT mismatch")
    if "LNK2038" not in text:
        errors.append(f"{config_path.name}: missing LNK2038 CRT mismatch diagnostic")
    if re.search(r'set\s*\(\s*TELA_STATIC_CRT\s+"?(?:ON|1|TRUE)"?\s*\)', text, re.IGNORECASE):
        errors.append(f"{config_path.name}: SDK packaged with TELA_STATIC_CRT=ON (/MT)")
    elif not config_path.name.endswith(".in") and not re.search(
        r'set\s*\(\s*TELA_STATIC_CRT\s+"OFF"\s*\)', text
    ):
        errors.append(
            f'{config_path.name}: installed SDK config must declare set(TELA_STATIC_CRT "OFF")'
        )
    return errors
