#!/usr/bin/env python3
"""Law 4 Zero-Spill Gate (cuobjdump --dump-resource-usage + --dump-sass + --dump-elf).

A spill means a value moved through local memory, so the gate keys on `STL`/`LDL` (plus static
`LOCAL` bytes). A non-zero `STACK` that no SASS instruction ever touches is a ptxas reservation —
it is reported in its own section instead of being counted as a spill.

Each hot row is annotated with the register budget ptxas was held to (`EIATTR_MAXREG_COUNT` from
`--dump-elf`), so a reviewer can tell "ptxas left registers unused" from "this kernel is already at
its `__launch_bounds__` ceiling, so only fewer live values can clear it".

`--baseline FILE` turns the report into a ratchet: the spills listed in the file are reported as
`BASELINE` and `--strict-hot` then fails only on spills that are new or that got worse, so CI can
block new debt while a set of known, hardware-blocked spills is still being cleaned up.
"""

from __future__ import annotations

import argparse, concurrent.futures, json, os, re, shutil, subprocess, sys
from pathlib import Path

ARCH_RE = re.compile(r"^\s*(?:arch\s*=\s*|code for\s+)(sm_\w+)\s*$")
FATBIN_ARCH_RE = re.compile(r"^\s*arch\s*=\s*(sm_\w+)\s*$")
CODE_ARCH_RE = re.compile(r"^\s*code for\s+(sm_\w+)\s*$")
ARCH_FAMILY_RE = re.compile(r"^(sm_\d+)([af])$")
RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:\s*$")
RES_LINE_RE = re.compile(r"REG:(\d+).*?STACK:(\d+).*?SHARED:(\d+).*?LOCAL:(\d+)")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SASS_OP_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
ELF_SECTION_RE = re.compile(r"^\.nv\.info\.(\S+)$")
ELF_ATTR_RE = re.compile(r"^Attribute:\s+(EIATTR_[A-Z0-9_]+)$")
ELF_VALUE_RE = re.compile(r"^Value:\s+(.*)$")
# `EIATTR_MAXREG_COUNT` is the budget ptxas was held to (255 when the kernel has none) and
# `EIATTR_MAX_THREADS` the launch-block shape it was compiled for.
ELF_REG_BUDGET = "EIATTR_MAXREG_COUNT"
ELF_BLOCK_SHAPE = "EIATTR_MAX_THREADS"

COLD_ALLOWLIST = (
    "calibrate_", "hessian_", "gptq", "quantize_weight", "dequantize_weight",
    "quantize_residual_weight", "add_dequant_residual_weight", "quantize_res_err",
    "eval_weight_mse", "eval_act_mse", "quantize_w4", "pack_weight_scales",
    "unpack_weight_scales", "fold_smooth", "build_rope", "embed::rope_kernel",
    "fill_gaussian_", "DeviceRadixSort", "stream_read_f4",
    "stream_copy_f4", "fill_pattern_u32", "fill_bf16_small", "fill_f16_small",
    "fill_f32_const", "fill_identity_i32", "fill_small",
)
COLD_TEST_NAME_RE = re.compile(r"(?:^|[/\\:\s(<,])test_")


def find_tool(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    cands: list[str | None] = [shutil.which(name)]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cands.append(str(Path(cuda_path) / "bin" / f"{name}.exe"))
        cands.append(str(Path(cuda_path) / "bin" / name))
    cands.extend([f"/usr/local/cuda/bin/{name}", f"/usr/bin/{name}"])
    for cand in cands:
        if cand and Path(cand).is_file() and (os.name == "nt" or os.access(cand, os.X_OK)):
            return cand
    raise FileNotFoundError(f"Required tool '{name}' not found in PATH, CUDA_PATH, or /usr/local/cuda/bin")


# MSVC/Ninja (Windows) names CUDA objects `*.cu.obj`; POSIX toolchains use `*.cu.o`.
CU_OBJECT_GLOBS = ("*.cu.o", "*.cu.obj")


def _discover_cuda_objects(root: Path) -> list[Path]:
    found: dict[Path, None] = {}
    for pattern in CU_OBJECT_GLOBS:
        for c in root.rglob(pattern):
            found[c] = None
    return sorted(found)


def discover_targets(paths: list[str], include_tests: bool) -> list[Path]:
    out: dict[Path, None] = {}
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        for c in ([p] if p.is_file() else _discover_cuda_objects(p)):
            if not p.is_file() and not include_tests and ("/test_" in c.as_posix() or "CMakeFiles/test_" in c.as_posix()):
                continue
            out[c.resolve()] = None
    return list(out)


def parse_resource_usage(text: str) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    res, arch, fn = {}, "unknown", None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := RES_FUNC_RE.match(line):
            fn = m.group(1)
        elif fn is not None and (m := RES_LINE_RE.search(line)):
            regs, stack, smem, local = (int(m.group(i)) for i in range(1, 5))
            res[(arch, fn)], fn = (regs, smem, stack, local), None
    return res


def parse_sass_spills(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    counts: dict[tuple[str, str], list[int]] = {}
    arch, fn = "unknown", None
    for line in text.splitlines():
        if m := FATBIN_ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := CODE_ARCH_RE.match(line):
            # CUDA 13.4+ cuobjdump emits `arch = sm_120f` followed by `\tcode for sm_120` for a
            # single family-specific cubin; keep the authoritative fatbin arch instead of downgrading
            # to the base ISA (which would split resource/SASS rows and trigger a false ODR hit).
            code_arch = m.group(1)
            fm = ARCH_FAMILY_RE.match(arch)
            if not (fm and fm.group(1) == code_arch):
                arch = code_arch
            fn = None
        elif m := SASS_FUNC_RE.match(line):
            fn = m.group(1)
            counts.setdefault((arch, fn), [0, 0])
        elif fn is not None and (m := SASS_OP_RE.search(line)):
            root = m.group(1).split(".", 1)[0]
            if root in ("STL", "LDL"):
                counts[(arch, fn)][root == "LDL"] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def _first_stderr_line(p: subprocess.CompletedProcess[str]) -> str:
    """First non-empty stderr line, so the gate can report cuobjdump's own reason."""
    return next((line.strip() for line in (p.stderr or "").splitlines() if line.strip()), "")


def rel_name(path: Path, base_dir: Path | None) -> str:
    return str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else path.name


def parse_elf_caps(text: str) -> dict[tuple[str | None, str], tuple[int | None, int | None]]:
    """Per-kernel `(register budget, launch-block threads)` from `cuobjdump --dump-elf`.

    The dump lists one `.nv.info.<mangled>` section per kernel followed by numbered attributes; a
    fatbin object repeats that block once per embedded cubin, each introduced by its own
    `arch = sm_XX` line, so the returned keys are `(arch, mangled)` — a kernel can be held to a
    different budget on sm_89 than on sm_120.

    `EIATTR_MAXREG_COUNT` is what `__launch_bounds__` (or `-maxrregcount`) held ptxas to, and 255
    means "no explicit budget". Together with the allocated `REG:` count it separates a spill caused
    by pressure (`regs == budget`) from one ptxas could have avoided.
    """
    caps: dict[tuple[str | None, str], dict[str, int]] = {}
    arch: str | None = None
    sym: str | None = None
    attr: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if m := ARCH_RE.match(s):
            arch, sym, attr = m.group(1), None, None
        elif m := ELF_SECTION_RE.match(s):
            sym, attr = m.group(1), None
        elif m := ELF_ATTR_RE.match(s):
            attr = m.group(1)
        elif attr is not None and sym is not None and (m := ELF_VALUE_RE.match(s)):
            if attr in (ELF_REG_BUDGET, ELF_BLOCK_SHAPE):
                value = m.group(1).split()
                if value:
                    key = "regs" if attr == ELF_REG_BUDGET else "threads"
                    caps.setdefault((arch, sym), {})[key] = int(value[0], 16)
            attr = None
    return {k: (v.get("regs"), v.get("threads")) for k, v in caps.items()}


def lookup_caps(caps: dict[tuple[str | None, str], tuple[int | None, int | None]],
                arch: str, mangled: str) -> tuple[int | None, int | None]:
    """Caps for one row, falling back to the arch-less key of a dump that never named its cubin."""
    return caps.get((arch, mangled)) or caps.get((None, mangled)) or (None, None)


def elf_caps_of(cuobjdump: str, path: Path) -> dict[tuple[str | None, str], tuple[int | None, int | None]]:
    """Best-effort `--dump-elf` caps; an unreadable dump leaves the annotation off, never fails the gate."""
    p = subprocess.run([cuobjdump, "--dump-elf", str(path)], capture_output=True, text=True)
    return parse_elf_caps(p.stdout) if p.returncode == 0 and p.stdout else {}


def at_register_ceiling(r: dict) -> bool:
    """True when a spilling kernel already spends its ptxas register budget (one slot of slack).

    ptxas keeps one register of slack in practice (`55` used of a `56` budget on
    `nvfp4::quantize_norm_fast_120a_kernel`), so a row within one register of its budget is a
    ceiling case, not a compiler that forgot to allocate.
    """
    budget = r.get("max_regs")
    return budget is not None and r["regs"] >= budget - 1


# The fields a baseline row can regress on. `regs` is deliberately absent: a fix that frees
# registers (wider launch bounds, fewer live values) legitimately *raises* the allocated count.
BASELINE_ROW_FIELDS = ("stl", "ldl", "stack", "local")

# `_GLOBAL__N__<tu hash>_<line>_<file>_<hash>` is an anonymous-namespace tag that changes whenever the
# translation unit is edited, so a baseline keyed on the raw mangled name would go stale on any
# unrelated change to that kernel's file.
ANON_NS_TAG_RE = re.compile(r"_GLOBAL__N__[0-9a-f]+_\d+_[A-Za-z0-9_.]*?_[0-9a-f]{8}")


def mangled_stem(mangled: str) -> str:
    """Mangled identifier without the volatile anonymous-namespace TU tag.

    The tag is a length-prefixed component, and a namespace whose own name ends in a digit (`w4a8`,
    `int4`) has its length prefix glued to the tag's (`...4w4a8` + `47_GLOBAL__N__...` = `847`), so
    the digit run is split by the only suffix that actually measures the tag.
    """
    out, i = "", 0
    while (k := mangled.find("_GLOBAL__N__", i)) != -1:
        tag = ANON_NS_TAG_RE.match(mangled, k)
        if tag is None:
            out, i = out + mangled[i:k + len("_GLOBAL__N__")], k + len("_GLOBAL__N__")
            continue
        j = k
        while j > i and mangled[j - 1].isdigit():
            j -= 1
        cut = j
        for c in range(j, k):
            if mangled[c:k].isdigit() and int(mangled[c:k]) == len(tag.group(0)):
                cut = c  # keep the namespace length prefix, drop the tag's
                break
        out, i = out + mangled[i:cut], tag.end()
    return out + mangled[i:]


def source_of(file: str) -> str:
    """The source path a baseline entry is keyed on, from the object path a report prints.

    Builds name objects `CMakeFiles/<target>.dir/<source>.cu.o` (POSIX) or `...cu.obj` (MSVC/Ninja);
    standalone probes keep whatever name they have.
    """
    path = file.replace("\\", "/")
    if ".dir/" in path:
        path = path.split(".dir/", 1)[1]
    for suffix in (".cu.o", ".cu.obj"):
        if path.endswith(suffix):
            return path[: -len(suffix)] + ".cu"
    return path


def load_baseline(path: str) -> list[dict]:
    """Read `--baseline`, raising ValueError on anything that is not a usable entry list.

    A baseline is the ratchet's floor: if it cannot be read the gate must refuse to guess whether
    the spills it is looking at are known, so every problem here is fatal rather than a warning.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("no 'entries' list")
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or "arch" not in entry or "source" not in entry:
            raise ValueError(f"entry {i} is missing 'arch' or 'source'")
        if not (entry.get("name") or entry.get("mangled_stem")):
            raise ValueError(f"entry {i} has neither 'name' nor 'mangled_stem'")
        for field in BASELINE_ROW_FIELDS:
            if not isinstance(entry.get(field), int):
                raise ValueError(f"entry {i} field '{field}' must be an integer")
    return entries


def match_baseline(row: dict, entries: list[dict]) -> dict | None:
    """The baseline entry that owns this row, keyed on (arch, source) + name or mangled stem.

    Matching on the mangled stem as well as the printed name keeps the file usable on a toolchain
    without `c++filt` (the row is then printed under its mangled identifier) and across the
    anonymous-namespace tag churn described in `mangled_stem`.
    """
    src, stem = source_of(row["file"]), mangled_stem(row["mangled"])
    for entry in entries:
        if entry["arch"] == row["arch"] and entry["source"] == src and (
            entry.get("name") == row["name"] or entry.get("mangled_stem") == stem
        ):
            return entry
    return None


def find_arch_odr_collisions(records: list[dict]) -> list[dict]:
    by_sym: dict[str, dict[str, set[str]]] = {}
    names: dict[str, str] = {}
    for r in records:
        sym = r["mangled"]
        names[sym] = r["name"]
        by_sym.setdefault(sym, {}).setdefault(r["arch"], set()).add(r["file"])
    collisions: list[dict] = []
    for sym, arch_files in sorted(by_sym.items()):
        arches = sorted(arch_files)
        base_set = set(arches)
        hit_arches: set[str] = set()
        for a in arches:
            m = ARCH_FAMILY_RE.match(a)
            if m and m.group(1) in base_set:
                hit_arches.add(m.group(1))
                hit_arches.add(a)
        if hit_arches:
            collisions.append({
                "mangled": sym,
                "name": names[sym],
                "arches": sorted(hit_arches),
                "files": sorted({f for a in hit_arches for f in arch_files[a]}),
            })
    return collisions


def regresses(row: dict, entry: dict) -> bool:
    """True when a baselined row spills more than the baseline recorded for it."""
    return any(row[field] > entry[field] for field in BASELINE_ROW_FIELDS)


SASS_FUN_CHUNK_MAX = 64
SASS_FUN_CHUNK_CHARS = 16000 if os.name == "nt" else 24000


def chunk_symbols(
    symbols: list[str],
    max_count: int = SASS_FUN_CHUNK_MAX,
    max_chars: int = SASS_FUN_CHUNK_CHARS,
) -> list[list[str]]:
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_chars = 0
    for sym in symbols:
        add_chars = len(sym) + (1 if cur else 0)
        if cur and (len(cur) >= max_count or cur_chars + add_chars > max_chars):
            chunks.append(cur)
            cur = [sym]
            cur_chars = len(sym)
        else:
            cur.append(sym)
            cur_chars += add_chars
    if cur:
        chunks.append(cur)
    return chunks


def inspect_file(
    cuobjdump: str,
    path: Path,
    base_dir: Path | None,
    full_sass: bool = False,
    arches_want: set[str] | None = None,
) -> tuple[list[tuple], str, str]:
    """Return (rows, rel, error). A non-empty error means cuobjdump produced no usable dump."""
    rel = rel_name(path, base_dir)
    res_p = subprocess.run([cuobjdump, "--dump-resource-usage", str(path)], capture_output=True, text=True)
    # Fail on any non-zero exit, even when partial stdout was emitted: real cuobjdump returns 0
    # on every valid .cu.o (host-only units included), so rc!=0 means the dump is untrustworthy.
    if res_p.returncode != 0:
        detail = _first_stderr_line(res_p)
        err = f"--dump-resource-usage failed (rc={res_p.returncode})"
        return [], rel, err + (f": {detail}" if detail else "")
    res_map = parse_resource_usage(res_p.stdout)
    if not res_map and any(RES_FUNC_RE.match(ln) or RES_LINE_RE.search(ln) for ln in res_p.stdout.splitlines()):
        return [], rel, "--dump-resource-usage contained unparsed function entries"

    sass_map: dict[tuple[str, str], tuple[int, int]] = {}
    sass_err = ""
    if full_sass:
        sass_p = subprocess.run([cuobjdump, "--dump-sass", str(path)], capture_output=True, text=True)
        if sass_p.stdout:
            sass_map = parse_sass_spills(sass_p.stdout)
        if sass_p.returncode != 0:
            detail = _first_stderr_line(sass_p)
            err = f"--dump-sass failed (rc={sass_p.returncode})"
            sass_err = err + (f": {detail}" if detail else "")
    else:
        suspect_fns = sorted({
            fn for (arch, fn), (_regs, _smem, stack, local) in res_map.items()
            if (stack > 0 or local > 0) and (not arches_want or arch in arches_want)
        })
        for chunk in chunk_symbols(suspect_fns):
            sass_p = subprocess.run(
                [cuobjdump, "--dump-sass", "-fun", ",".join(chunk), str(path)],
                capture_output=True, text=True,
            )
            if sass_p.stdout:
                sass_map.update(parse_sass_spills(sass_p.stdout))
            if sass_p.returncode != 0:
                detail = _first_stderr_line(sass_p)
                err = f"--dump-sass failed (rc={sass_p.returncode})"
                sass_err = err + (f": {detail}" if detail else "")
                break

    rows = [
        (rel, arch, fn, *res_map.get((arch, fn), (0, 0, 0, 0)), *sass_map.get((arch, fn), (0, 0)))
        for arch, fn in sorted(res_map.keys() | sass_map.keys())
    ]
    return rows, rel, sass_err


def demangle_batch(symbols: list[str]) -> dict[str, str]:
    unique = sorted(set(symbols))
    if not unique:
        return {}
    # `c++filt` ships with binutils; Windows toolchains usually only have `llvm-cxxfilt`.
    cppfilt = next((p for name in ("c++filt", "llvm-cxxfilt") if (p := shutil.which(name))), None)
    if cppfilt is None:
        print("check_spills: no c++filt/llvm-cxxfilt on PATH; cold-spill allowlist is matched against mangled identifiers",
              file=sys.stderr)
        return {s: s for s in unique}
    p = subprocess.run([cppfilt], input="\n".join(unique) + "\n", capture_output=True, text=True)
    lines = p.stdout.splitlines() if p.returncode == 0 else []
    return dict(zip(unique, lines)) if len(lines) == len(unique) else {s: s for s in unique}


def shorten_symbol(name: str) -> str:
    clean = re.sub(r"_GLOBAL__N_[A-Za-z0-9_]+::", "", name.replace("(anonymous namespace)::", ""))
    depth = 0
    for i, ch in enumerate(clean):
        depth += (ch == "<") - (ch == ">" and depth > 0)
        if ch == "(" and depth == 0:
            clean = clean[:i]
            break
    return re.sub(r"^void\s+", "", clean.strip())


def is_cold_allowlisted(low: str) -> bool:
    """Match a COLD_ALLOWLIST token against demangled or, without a demangler, mangled identifiers.

    Windows toolchains ship neither `c++filt` nor `llvm-cxxfilt`, so `demangle_batch` returns the
    mangled name and `embed::rope_kernel` becomes `_ZN4tela5embed...11rope_kernelE...`; requiring
    every `::` part to be present keeps that row on the cold allowlist instead of a false hot spill.

    Callers always pass a lowercased haystack, so tokens are lowered too: `DeviceRadixSort` is the
    only mixed-case entry, and case-sensitive matching left the two vendored CUB radix-sort
    instantiations in `seedvr2/kernels/color_fix.cu` reported as hot on `sm_120`.
    """
    low = low.lower()
    if COLD_TEST_NAME_RE.search(low):
        return True
    for tok in COLD_ALLOWLIST:
        tok = tok.lower()
        if tok in low:
            return True
        if "::" in tok and all(part in low for part in tok.split("::")):
            return True
    return False


def has_spill(r: dict) -> bool:
    """True only when a value actually moves through local memory.

    `STACK` alone is ptxas' *reservation*, not traffic: on sm_120 the compiler splits
    `vae::prepare_qkv_dec_quant_kernel<true>` into an out-of-line block, allocates an 8 B ABI frame
    for it (`IADD3 R1, R1, -0x8` on the stack pointer, then `R2UR UR4, R1`) and never writes to it —
    the whole object holds 0 STL and 0 LDL. Counting such a reservation as a register spill is a
    false positive that no kernel edit can remove; the same kernel is `STACK:0` on sm_86.

    When `--dump-sass` failed, `stl`/`ldl` are unknown rather than zero, so the reservation is
    still treated as a spill: a missing dump must never be read as proof of an unused frame.
    """
    if r.get("sass_unknown"):
        return (r["stack"] | r["local"]) > 0
    return (r["local"] | r["stl"] | r["ldl"]) > 0


def has_frame(r: dict) -> bool:
    """A reserved ABI stack slice with no local-memory traffic and no static LOCAL bytes."""
    return r["stack"] > 0 and not has_spill(r)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Law 4 zero-spill gate (cuobjdump resource usage + SASS STL/LDL).")
    ap.add_argument("paths", nargs="+", help=".cu.o files, binaries, or build directories to scan")
    ap.add_argument("--strict-hot", action="store_true", help="Exit 1 if any hot kernel spills")
    ap.add_argument("--strict-all", action="store_true",
                    help="Exit 1 if any kernel (including cold) spills, or reserves an unused stack frame")
    ap.add_argument("--full-sass", action="store_true",
                    help="Run full --dump-sass across all kernels instead of 2-pass suspect filtering")
    ap.add_argument("--allow-unparsed", action="store_true", help="With --strict-*, do not fail when cuobjdump cannot inspect a target")
    ap.add_argument("--include-tests", action="store_true", help="Include test_*.cu.o when scanning build directories")
    ap.add_argument("--arch", action="append", default=[], help="Filter to specific arch (e.g. sm_89); repeatable")
    ap.add_argument("--filter", default="", help="Substring filter on demangled kernel name or file")
    ap.add_argument("--all", action="store_true", help="Print all inspected kernels, not just spilling ones")
    ap.add_argument("--json", dest="json_path", default="", help="Write JSON report to path")
    ap.add_argument("--baseline", default="", metavar="FILE",
                    help="Ratchet against known hot spills: entries that match are reported as BASELINE and "
                         "only unbaselined spills or rows that got worse fail --strict-hot")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    ap.add_argument("--jobs", type=int, default=min(16, max(1, os.cpu_count() or 4)), help="Parallel workers")
    args = ap.parse_args(argv)

    # A baseline is the ratchet's floor, so an unusable one is fatal before any scanning happens:
    # guessing here would either hide new debt or fail on rows that are perfectly fine.
    baseline_entries: list[dict] = []
    if args.baseline:
        try:
            loaded = load_baseline(args.baseline)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"check_spills: cannot use --baseline {args.baseline}: {exc}", file=sys.stderr)
            return 1
        if args.strict_all:
            # It still has to be readable, but `--strict-all` rejects every spill by design, so a
            # baseline must not blur that verdict.
            print("check_spills: --strict-all ignores --baseline (it rejects every spill)", file=sys.stderr)
        else:
            baseline_entries = loaded

    cuobjdump, targets = find_tool("cuobjdump", args.cuobjdump), discover_targets(args.paths, args.include_tests)
    if not targets:
        print("check_spills: no CUDA objects or binaries found", file=sys.stderr)
        return 2

    base = Path(args.paths[0]).resolve() if len(args.paths) == 1 and Path(args.paths[0]).is_dir() else None
    arches_want = set(args.arch)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        inspected = list(ex.map(lambda t: inspect_file(cuobjdump, t, base, args.full_sass, arches_want), targets))
    raw = [row for rows, _rel, _err in inspected for row in rows]
    uninspected = [(rel, err) for rows, rel, err in inspected if err]
    uninspected_files = {rel for rel, _err in uninspected}
    empty_targets = [rel for rows, rel, err in inspected if not err and not rows]
    has_nonempty_target = any(t.stat().st_size > 0 for t in targets)
    zero_parsed_fail = (not raw) and (not uninspected) and has_nonempty_target and (not args.allow_unparsed)

    demangled, filt = demangle_batch([r[2] for r in raw]), args.filter.lower()
    records: list[dict] = []
    for rel, arch, mangled, regs, smem, stack, local, stl, ldl in raw:
        if arches_want and arch not in arches_want:
            continue
        short = shorten_symbol(demangled.get(mangled, mangled))
        low = f"{short} {rel}".lower()
        if filt and filt not in low:
            continue
        allow = is_cold_allowlisted(low)
        records.append({
            "file": rel, "arch": arch, "mangled": mangled, "name": short,
            "mangled_stem": mangled_stem(mangled),
            "regs": regs, "smem": smem, "stack": stack, "local": local, "stl": stl, "ldl": ldl,
            "hot": not allow, "allowlisted": allow, "sass_unknown": rel in uninspected_files,
        })

    if (args.filter or args.arch) and not records:
        print(
            f"check_spills: --filter={args.filter!r} / --arch={args.arch!r} matched 0 kernel-arch entries; failing closed",
            file=sys.stderr,
        )
        return 2

    records.sort(key=lambda r: (-(r["stack"] + r["local"]), -(r["stl"] + r["ldl"]), r["arch"], r["name"]))
    spilling = [r for r in records if has_spill(r)]
    hot_spills = [r for r in spilling if r["hot"]]
    frames = [r for r in records if has_frame(r)]
    arches = sorted({r["arch"] for r in records})
    odr_collisions = find_arch_odr_collisions(records)

    # Annotate with the ptxas register budget. Only targets that actually spill pay for the extra
    # `--dump-elf` dump (`--all` pays for all of them, and an unreadable one leaves the column blank
    # instead of failing the gate).
    capped: dict[str, dict[tuple[str | None, str], tuple[int | None, int | None]]] = {}
    need = {r["file"] for r in spilling} | ({r["file"] for r in records} if args.all else set())
    if need:
        picked = [(rel, t) for rel, t in ((rel_name(t, base), t) for t in targets) if rel in need]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            picked_caps = list(ex.map(lambda item: elf_caps_of(cuobjdump, item[1]), picked))
        capped = {rel: caps for (rel, _t), caps in zip(picked, picked_caps)}
    # Entry ids are stable because the file is parsed once and its dicts are never copied, so the
    # pruning pass below can tell "this row accounted for the entry" from "this entry is stale".
    matched_baseline: set[int] = set()
    for r in records:
        r["max_regs"], r["threads"] = lookup_caps(capped.get(r["file"], {}), r["arch"], r["mangled"])
        r["at_cap"] = r["max_regs"] is not None and at_register_ceiling(r)
        # Only a row that still spills can account for an entry: a fixed kernel is still listed here
        # with `0` STL/LDL, and letting it "match" would hide the entry from the prune hints instead
        # of retiring it.
        spills = has_spill(r)
        entry = match_baseline(r, baseline_entries) if baseline_entries and spills else None
        r["baselined"] = entry is not None
        r["regression"] = bool(entry is not None and regresses(r, entry))
        if entry is not None:
            matched_baseline.add(id(entry))
    ceiling = [r for r in hot_spills if r["at_cap"]]
    new_debt = [r for r in hot_spills if not r["baselined"]]
    regressions = [r for r in hot_spills if r["regression"]]

    print(f"## Law 4 Zero-Spill Audit (`cuobjdump`) — {len(targets)} target(s), {len(records)} kernel-arch entries ({', '.join(arches) or 'none'})\n")
    shown = records if args.all else spilling
    if shown:
        print("| Status | Arch | Kernel | File | REGS/cap | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in shown:
            if r["regression"]:
                st = "FAIL(regression)"
            elif r["baselined"] and has_spill(r):
                st = "BASELINE(ceiling)" if r["at_cap"] else "BASELINE"
            elif has_spill(r):
                st = "FAIL(hot)" if r["hot"] else "ALLOWLIST(cold)"
            else:
                st = "PASS(frame)" if r["stack"] else "PASS"
            cap = r["regs"] if r["max_regs"] is None else f"{r['regs']}/{r['max_regs']}"
            print(f"| {st} | `{r['arch']}` | `{r['name']}` | `{r['file']}` | {cap} | {r['smem']} | **{r['stack']}** | **{r['local']}** | **{r['stl']}** | **{r['ldl']}** |")
        print("")
    else:
        if uninspected:
            print(f"No spills in the inspected kernels, but **{len(uninspected)}** target(s) could not be fully inspected.\n")
        elif frames:
            print(f"No kernel moves a value through local memory; **{len(frames)}** reserves an unused stack frame (listed below).\n")
        else:
            print("All inspected kernels compiled with `STACK:0 LOCAL:0 0 STL/LDL`.\n")
    if frames and not args.all:
        print(f"### Reserved stack frames — `0` STL and `0` LDL, so no value was ever spilled ({len(frames)})\n")
        print("| Arch | Kernel | File | REGS | STACK (B) |")
        print("|---|---|---|---:|---:|")
        for r in frames:
            print(f"| `{r['arch']}` | `{r['name']}` | `{r['file']}` | {r['regs']} | **{r['stack']}** |")
        print("")
    # With a baseline the ceiling section only lists what is *not* already accepted, so it keeps
    # pointing at work that is new instead of repeating the baselined table.
    ceiling_new = [r for r in ceiling if not r["baselined"]]
    if ceiling_new:
        print(f"### Hot spills already at their register budget — no free registers left to spill less ({len(ceiling_new)})\n")
        print("| Arch | Kernel | File | REGS/cap | Threads/block |")
        print("|---|---|---|---:|---:|")
        for r in ceiling_new:
            print(f"| `{r['arch']}` | `{r['name']}` | `{r['file']}` | {r['regs']}/{r['max_regs']} | {r['threads'] if r['threads'] is not None else '?'} |")
        print("")
    if odr_collisions:
        print(f"### Cross-arch CUDA ODR kernel collisions — same symbol compiled for base and family-specific SM ({len(odr_collisions)})\n")
        print("| Arches | Kernel | Files |")
        print("|---|---|---|")
        for c in odr_collisions:
            print(f"| `{', '.join(c['arches'])}` | `{c['name']}` | {', '.join(f'`{f}`' for f in c['files'])} |")
        print("")
    known = f" (**{len(hot_spills) - len(new_debt)}** baselined, **{len(new_debt)}** new, **{len(regressions)}** regressed)" if baseline_entries else ""
    print(f"Summary: **{len(hot_spills)}** hot spill(s){known}, **{len(spilling) - len(hot_spills)}** allowlisted cold spill(s), "
          f"**{len(frames)}** reserved stack frame(s) without local traffic, **{len(records)}** total kernel-arch entries checked.")
    if ceiling:
        print(f"**{len(ceiling)}** hot spill(s) sit on their `EIATTR_MAXREG_COUNT` budget, so only fewer live values "
              "or a wider `__launch_bounds__` (fewer blocks per SM) can clear them.")
    if baseline_entries:
        # Only hint at prunable entries for arches this run actually scanned: a local `--arch sm_89`
        # run must not report fifteen "resolved" sm_120/sm_120a entries it never looked at.
        stale = [e for e in baseline_entries if id(e) not in matched_baseline and e["arch"] in arches]
        if stale and not args.filter:
            print(f"\n**{len(stale)}** baseline entr{'y' if len(stale) == 1 else 'ies'} no longer spills — "
                  f"prune them from `{args.baseline}`:")
            for e in stale:
                print(f"- `{e['arch']}` `{e.get('name') or e['mangled_stem']}` ({e['source']})")
        skipped = [e for e in baseline_entries if e["arch"] not in arches]
        if skipped:
            print(f"\n{len(skipped)} baseline entr{'y' if len(skipped) == 1 else 'ies'} not covered by this run "
                  f"({', '.join(sorted({e['arch'] for e in skipped}))}); they were left untouched.")
    if uninspected:
        print(f"\n**{len(uninspected)} target(s) could not be inspected** — this gate cannot vouch for them:")
        for rel, err in uninspected:
            print(f"- `{rel}`: {err}")
    if empty_targets:
        print(f"\n{len(empty_targets)} target(s) parsed with zero kernel entries (host-only, empty, or stripped object): " + ", ".join(f"`{e}`" for e in empty_targets))
    if zero_parsed_fail:
        print("check_spills: 0 functions parsed from non-empty target(s); failing closed", file=sys.stderr)

    if args.json_path:
        out_p = Path(args.json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "targets": len(targets), "arches": arches, "total_entries": len(records),
            "hot_spill_count": len(hot_spills), "cold_spill_count": len(spilling) - len(hot_spills),
            "frame_count": len(frames), "register_ceiling_count": len(ceiling),
            "baseline": args.baseline or None,
            "baselined_count": sum(1 for r in hot_spills if r["baselined"]),
            "new_hot_spill_count": len(new_debt), "regression_count": len(regressions),
            "baseline_stale": [{"arch": e["arch"], "source": e["source"],
                                "name": e.get("name") or e.get("mangled_stem")}
                               for e in baseline_entries
                               if id(e) not in matched_baseline and e["arch"] in arches],
            "uninspected": [{"file": rel, "error": err} for rel, err in uninspected],
            "empty_targets": empty_targets,
            "odr_collision_count": len(odr_collisions),
            "odr_collisions": odr_collisions,
            "spills": spilling, "frames": frames, "all": records if args.all else None,
        }, indent=2) + "\n", encoding="utf-8")

    strict = args.strict_all or args.strict_hot
    if zero_parsed_fail:
        return 1
    if uninspected and strict and not args.allow_unparsed:
        return 1
    if strict and odr_collisions:
        return 1
    # `--strict-all` keeps its old reach and ignores the baseline: it also rejects a frame that was
    # reserved but never used. `--strict-hot` accepts baselined rows but fails on new debt or on a
    # baselined row that got worse.
    if args.strict_all:
        return 1 if (spilling or frames) else 0
    return 1 if (args.strict_hot and (new_debt or regressions)) else 0


if __name__ == "__main__":
    sys.exit(main())
