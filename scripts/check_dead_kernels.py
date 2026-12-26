#!/usr/bin/env python3
"""Static ELF call-graph reachability checker for dead CUDA __global__ kernels.

Scans all production static archives (libtela*.a) and production CLI/C-API
objects in a CMake build directory via `nm -f sysv --defined-only`,
`objdump -dr --no-show-raw-insn` (for direct/PC-relative calls, lambdas, and
relocations), and `objdump -r` (for vtables and dispatch tables in data
sections), ignoring CUDA registration edges (`.init_array*`, `.text.startup`
`__sti__*`, `__cudaRegister*`) so uncalled `__global__` kernels cannot appear
falsely alive.

Supports a shrinking JSON allowlist that fails closed on BOTH newly dead
kernels AND stale allowlist entries.
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWLIST = ROOT / "scripts" / "dead_kernels_allowlist.json"

SKIP_RELOC_SECTION_PREFIXES = (
    ".init_array",
    ".fini_array",
    ".ctors",
    ".dtors",
    ".eh_frame",
    ".debug",
    ".nv",
    ".note",
    ".comment",
    ".gcc_except_table",
)

CUDA_REG_SUBSTRINGS = (
    "__sti__",
    "__cudaRegister",
    "__cudaUnregister",
    "__nv_cudaEntityRegisterCallback",
)

CLONE_SUFFIX_RE = re.compile(r"(?:\.(?:cold|part\.\d+|isra\.\d+|constprop\.\d+|lto_priv\.\d+))+$")
NM_HEADER_RE = re.compile(r"^Symbols from (.+?)(?:\[([^\]]+)\])?:$")
OBJDUMP_MEMBER_RE = re.compile(r"^(.+?):\s+file format\s+")
OBJDUMP_SEC_RE = re.compile(r"^RELOCATION RECORDS FOR \[([^\]]+)\]:$")
OBJDUMP_DISASM_SEC_RE = re.compile(r"^Disassembly of section ([^:]+):$")
OBJDUMP_FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:$")
OBJDUMP_RELOC_RE = re.compile(r"^([0-9a-fA-F]+):?\s+(R_\S+)\s+(\S+)$")
OBJDUMP_INSN_SYM_RE = re.compile(r"<([^>+]+)(?:\+0x[0-9a-fA-F]+)?>")
RELOC_SPLIT_RE = re.compile(r"^(.+?)([+-])0x([0-9a-fA-F]+)$")
ANON_NS_RE = re.compile(r"\(anonymous namespace\)::")


@dataclass
class SymInfo:
    name: str
    section: str
    addr: int
    size: int
    sym_type: str
    bind: str


@dataclass
class MemberGraph:
    unit_id: str
    archive_name: str
    member_name: str
    symbols: dict[str, SymInfo] = field(default_factory=dict)
    sec_intervals: dict[str, tuple[list[int], list[tuple[int, int, str]]]] = field(default_factory=dict)
    edges: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    registered_kernels: set[str] = field(default_factory=set)
    is_cuda_tu: bool = False


@dataclass
class DeadKernelReport:
    canonical_key: str
    archive: str
    member: str
    kernel_name: str
    instantiations: int
    dead_wrappers: list[str]
    arch_tag: str = "all"


def _run_tool(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"required tool not found: {cmd[0]} (install binutils)") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc.stdout


def _is_registration_func(sym_name: str, section: str) -> bool:
    if section == ".text.startup" and ("__sti__" in sym_name or "__cudaRegister" in sym_name):
        return True
    return any(
        tok in sym_name
        for tok in (
            "__sti____cudaRegisterAll",
            "__cudaRegisterAll",
            "__cudaRegisterLinkedBinary",
            "__nv_cudaEntityRegisterCallback",
        )
    )


def _strip_clone_suffix(sym_name: str) -> str:
    return CLONE_SUFFIX_RE.sub("", sym_name)


def _strip_demangled_signature(demangled: str) -> str:
    text = demangled.strip()
    depth = 0
    param_pos = -1
    for i in range(len(text) - 1, -1, -1):
        ch = text[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                param_pos = i
                break
    if param_pos > 0:
        text = text[:param_pos].strip()
    angle = 0
    last_space = -1
    for i, ch in enumerate(text):
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == " " and angle == 0:
            last_space = i
    if last_space >= 0:
        prefix = text[:last_space].strip()
        if not prefix.endswith("operator"):
            text = text[last_space + 1 :].strip()
    out: list[str] = []
    angle = 0
    for ch in text:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif angle == 0:
            out.append(ch)
    return "".join(out)


def _canonical_demangled_base(demangled: str) -> str:
    text = ANON_NS_RE.sub("", _strip_demangled_signature(demangled))
    if "::" in text:
        text = text.rsplit("::", 1)[-1]
    return text


def demangle_batch(names: list[str]) -> dict[str, str]:
    if not names:
        return {}
    try:
        proc = subprocess.run(
            ["c++filt"],
            input="\n".join(names) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {n: n for n in names}
    if proc.returncode != 0:
        return {n: n for n in names}
    lines = proc.stdout.splitlines()
    if len(lines) != len(names):
        return {n: n for n in names}
    return dict(zip(names, lines))


def _member_key(member: str, seen: dict[str, int]) -> str:
    idx = seen[member]
    seen[member] = idx + 1
    return member if idx == 0 else f"{member}#{idx}"


def parse_nm_sysv(nm_out: str, archive_name: str) -> dict[str, MemberGraph]:
    members: dict[str, MemberGraph] = {}
    seen: dict[str, int] = defaultdict(int)
    cur: MemberGraph | None = None
    for raw_line in nm_out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = NM_HEADER_RE.match(line)
        if m:
            container = Path(m.group(1)).name
            member = m.group(2) if m.group(2) else container
            key = _member_key(member, seen)
            unit_id = f"{archive_name}:{key}"
            cur = MemberGraph(unit_id=unit_id, archive_name=archive_name, member_name=member)
            members[key] = cur
            continue
        if cur is None or "|" not in line or line.startswith("Name"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 7:
            continue
        name, val_s, bind, sym_type, size_s, _line_s, section = parts[:7]
        if not section or section in ("*UND*", "*ABS*", "*COM*"):
            continue
        try:
            addr = int(val_s, 16) if val_s else 0
            size = int(size_s, 16) if size_s else 0
        except ValueError:
            continue
        info = SymInfo(
            name=name,
            section=section,
            addr=addr,
            size=size,
            sym_type=sym_type,
            bind=bind,
        )
        cur.symbols[name] = info
        if section == ".nvFatBinSegment" or "__sti____cudaRegisterAll" in name:
            cur.is_cuda_tu = True

    for mg in members.values():
        by_sec: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for info in mg.symbols.values():
            if info.sym_type in ("FUNC", "OBJECT", "NOTYPE"):
                end = info.addr + (info.size if info.size > 0 else 1)
                by_sec[info.section].append((info.addr, end, info.name))
        for sec, ivs in by_sec.items():
            ivs.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            starts = [x[0] for x in ivs]
            mg.sec_intervals[sec] = (starts, ivs)
        for info in mg.symbols.values():
            if info.section.startswith((".rodata", ".data")):
                mg.edges[f"__sec__:{info.section}"].add(info.name)
        by_addr: dict[tuple[str, int, int], list[str]] = defaultdict(list)
        for info in mg.symbols.values():
            if info.sym_type in ("FUNC", "OBJECT") and info.size > 0:
                by_addr[(info.section, info.addr, info.size)].append(info.name)
        for names in by_addr.values():
            if len(names) > 1:
                head = names[0]
                for other in names[1:]:
                    mg.edges[head].add(other)
                    mg.edges[other].add(head)
        for name in list(mg.symbols):
            base = _strip_clone_suffix(name)
            if base != name and base in mg.symbols:
                mg.edges[base].add(name)
                mg.edges[name].add(base)
    return members


def _find_enclosing_symbol(mg: MemberGraph, section: str, offset: int) -> str | None:
    entry = mg.sec_intervals.get(section)
    if entry is None:
        return None
    starts, ivs = entry
    idx = bisect.bisect_right(starts, offset) - 1
    while idx >= 0:
        lo, hi, name = ivs[idx]
        if lo <= offset < hi:
            return name
        if offset - lo > 0x100000:
            break
        idx -= 1
    return None


def _resolve_target(cur: MemberGraph, reloc_type: str, raw_target: str) -> str | None:
    addend: int | None = None
    target = raw_target
    ms = RELOC_SPLIT_RE.match(raw_target)
    if ms:
        target = ms.group(1)
        sign = 1 if ms.group(2) == "+" else -1
        addend = sign * int(ms.group(3), 16)
    if not target or target.startswith((".LC", ".L", "DW.ref.")):
        return None
    if target in cur.sec_intervals:
        if addend is not None:
            cand_offsets = [addend + 4, addend] if ("PC32" in reloc_type or "PLT32" in reloc_type) else [addend]
            for off in cand_offsets:
                if off >= 0:
                    sym = _find_enclosing_symbol(cur, target, off)
                    if sym is not None:
                        return sym
        else:
            sym = _find_enclosing_symbol(cur, target, 0)
            if sym is not None and not target.startswith((".rodata", ".data")):
                return sym
        if target.startswith((".rodata", ".data")):
            return f"__sec__:{target}"
        return None
    if target.startswith((".rodata", ".data")) and target not in cur.symbols:
        return f"__sec__:{target}"
    return target


def _record_edge_or_reg(cur: MemberGraph, src: str, sec: str, target: str) -> None:
    if target == src:
        return
    if _is_registration_func(src, sec):
        tinfo = cur.symbols.get(target)
        if (
            tinfo is not None
            and tinfo.sym_type == "FUNC"
            and not any(tok in target for tok in CUDA_REG_SUBSTRINGS)
            and "__device_stub__" not in target
        ):
            cur.registered_kernels.add(target)
        return
    cur.edges[src].add(target)


def parse_objdump_relocs(objdump_out: str, members: dict[str, MemberGraph]) -> None:
    """Parse `objdump -r` output (primarily for data/rodata vtables and tables)."""
    seen: dict[str, int] = defaultdict(int)
    cur: MemberGraph | None = None
    cur_sec: str | None = None
    skip_sec = True
    for raw_line in objdump_out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        mm = OBJDUMP_MEMBER_RE.match(line)
        if mm:
            key = _member_key(Path(mm.group(1)).name, seen)
            cur = members.get(key)
            cur_sec = None
            skip_sec = True
            continue
        if cur is None:
            continue
        ms = OBJDUMP_SEC_RE.match(line)
        if ms:
            cur_sec = ms.group(1)
            skip_sec = cur_sec.startswith(SKIP_RELOC_SECTION_PREFIXES)
            continue
        if skip_sec or cur_sec is None:
            continue
        mr = OBJDUMP_RELOC_RE.match(line)
        if not mr:
            continue
        offset = int(mr.group(1), 16)
        target = _resolve_target(cur, mr.group(2), mr.group(3))
        if target is None:
            continue
        src = _find_enclosing_symbol(cur, cur_sec, offset)
        if src is None:
            if cur_sec.startswith(".data"):
                src = f"__sec__:{cur_sec}"
            else:
                continue
        _record_edge_or_reg(cur, src, cur_sec, target)


def parse_objdump_disasm(disasm_out: str, members: dict[str, MemberGraph]) -> None:
    """Parse `objdump -dr --no-show-raw-insn` for direct PC-relative & relocated edges."""
    seen: dict[str, int] = defaultdict(int)
    cur: MemberGraph | None = None
    cur_sec: str | None = None
    cur_func: str | None = None
    skip_sec = True
    pending_syms: list[str] = []

    def flush_pending() -> None:
        nonlocal pending_syms
        if pending_syms and cur is not None and cur_sec is not None and cur_func is not None:
            for sym in pending_syms:
                _record_edge_or_reg(cur, cur_func, cur_sec, sym)
        pending_syms = []

    for raw_line in disasm_out.splitlines():
        if not raw_line:
            flush_pending()
            continue
        if raw_line[0] not in (" ", "\t"):
            flush_pending()
            if "file format" in raw_line:
                mm = OBJDUMP_MEMBER_RE.match(raw_line)
                if mm:
                    key = _member_key(Path(mm.group(1)).name, seen)
                    cur = members.get(key)
                    cur_sec = None
                    cur_func = None
                    skip_sec = True
                continue
            if raw_line.startswith("Disassembly of section "):
                ms = OBJDUMP_DISASM_SEC_RE.match(raw_line)
                if ms:
                    cur_sec = ms.group(1)
                    cur_func = None
                    skip_sec = cur_sec.startswith(SKIP_RELOC_SECTION_PREFIXES)
                continue
            if cur is not None and not skip_sec and raw_line.endswith(">:"):
                mf = OBJDUMP_FUNC_RE.match(raw_line)
                if mf:
                    cur_func = mf.group(1)
            continue

        if cur is None or skip_sec or cur_sec is None or cur_func is None:
            continue

        if "R_" in raw_line:
            line = raw_line.strip()
            mr = OBJDUMP_RELOC_RE.match(line)
            if mr:
                pending_syms = []
                target = _resolve_target(cur, mr.group(2), mr.group(3))
                if target is not None:
                    _record_edge_or_reg(cur, cur_func, cur_sec, target)
                continue

        flush_pending()
        if "<" in raw_line:
            for ms in OBJDUMP_INSN_SYM_RE.finditer(raw_line):
                sym = ms.group(1)
                if sym == cur_func or sym.startswith((".LC", ".L", "DW.ref.")):
                    continue
                if sym in cur.symbols:
                    pending_syms.append(sym)
                elif sym.startswith((".rodata", ".data")):
                    pending_syms.append(f"__sec__:{sym}")
    flush_pending()


def _scan_one_container(path: Path, archive_name: str) -> list[MemberGraph]:
    nm_out = _run_tool(["nm", "-f", "sysv", "--defined-only", str(path)])
    members = parse_nm_sysv(nm_out, archive_name)
    od_rel = _run_tool(["objdump", "-r", str(path)])
    parse_objdump_relocs(od_rel, members)
    od_dis = _run_tool(["objdump", "-dr", "--no-show-raw-insn", str(path)])
    parse_objdump_disasm(od_dis, members)
    return list(members.values())


def scan_build_objects(build_dir: Path) -> list[MemberGraph]:
    archives = sorted(
        p for p in build_dir.glob("libtela*.a") if "test" not in p.name.lower() and p.is_file()
    )
    cmake_files = build_dir / "CMakeFiles"
    obj_dirs: list[tuple[Path, str]] = []
    for target_name in ("tela-cli", "tela", "tela_w4a4"):
        d = cmake_files / f"{target_name}.dir"
        if d.is_dir():
            obj_dirs.append((d, target_name))
    cli_objs: list[tuple[Path, str]] = []
    for d, label in obj_dirs:
        for obj in sorted(d.rglob("*.o")):
            cli_objs.append((obj, label))

    if not archives:
        raise RuntimeError(f"no production libtela*.a archives found in {build_dir}")
    if not cli_objs:
        raise RuntimeError(
            f"no tela CLI/library object files found under {cmake_files}/tela*.dir (build `--target tela-cli` first)"
        )

    tasks: list[tuple[Path, str]] = [(arc, arc.name) for arc in archives]
    tasks.extend(cli_objs)

    workers = min(8, max(1, os.cpu_count() or 4))
    all_members: list[MemberGraph] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(lambda item: _scan_one_container(item[0], item[1]), tasks):
            all_members.extend(res)
    return all_members


def analyze_reachability(members: list[MemberGraph]) -> tuple[list[DeadKernelReport], dict[str, int]]:
    strong_defs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    weak_defs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_unit: dict[str, MemberGraph] = {}
    for mg in members:
        by_unit[mg.unit_id] = mg
        for name, info in mg.symbols.items():
            if info.bind in ("T", "D", "R", "B"):
                strong_defs[name].append((mg.unit_id, name))
            elif info.bind in ("W", "V", "u"):
                weak_defs[name].append((mg.unit_id, name))

    global_defs: dict[str, list[tuple[str, str]]] = {}
    for name in set(strong_defs) | set(weak_defs):
        if name in strong_defs:
            global_defs[name] = strong_defs[name]
        else:
            global_defs[name] = weak_defs[name]

    roots: set[tuple[str, str]] = set()
    for mg in members:
        for name, info in mg.symbols.items():
            if name == "main" and mg.archive_name in ("tela-cli", "tela"):
                roots.add((mg.unit_id, name))
            elif (
                mg.archive_name in ("tela", "tela_w4a4", "libtela.a", "libtela_w4a4.a")
                and name.startswith("tela_")
                and info.bind.isupper()
            ):
                roots.add((mg.unit_id, name))
            elif (
                info.sym_type == "FUNC"
                and name.startswith("_GLOBAL__sub_I_")
                and not _is_registration_func(name, info.section)
            ):
                roots.add((mg.unit_id, name))

    if not roots:
        raise RuntimeError("no production root entrypoints (main / tela_*) discovered")

    visited: set[tuple[str, str]] = set(roots)
    queue: deque[tuple[str, str]] = deque(roots)

    while queue:
        uid, sym = queue.popleft()
        mg = by_unit.get(uid)
        if mg is None:
            continue
        for tgt in mg.edges.get(sym, ()):
            if tgt in mg.symbols or tgt.startswith("__sec__:"):
                node = (uid, tgt)
                if node not in visited:
                    visited.add(node)
                    queue.append(node)
            for def_node in global_defs.get(tgt, ()):
                if def_node not in visited:
                    visited.add(def_node)
                    queue.append(def_node)

    all_reg_raw: set[str] = set()
    total_kernels = 0
    cuda_tus = 0
    has_120a = False
    for mg in members:
        if mg.is_cuda_tu:
            cuda_tus += 1
        if "_120a.cu" in mg.member_name:
            has_120a = True
        total_kernels += len(mg.registered_kernels)
        all_reg_raw.update(mg.registered_kernels)

    demangled_reg = demangle_batch(sorted(all_reg_raw))

    def kernel_group_key(mg: MemberGraph, ksym: str) -> tuple[str, str]:
        dem = demangled_reg.get(ksym, ksym)
        kbase = _canonical_demangled_base(dem)
        if "(anonymous namespace)::" in dem:
            return f"{mg.archive_name}:{mg.member_name}:{kbase}", kbase
        fq_clean = _strip_demangled_signature(dem)
        if "::" in fq_clean:
            return f"shared:{fq_clean}", kbase
        return f"{mg.archive_name}:{mg.member_name}:{kbase}", kbase

    group_live: dict[str, bool] = defaultdict(bool)
    group_entries: dict[str, list[tuple[MemberGraph, str, str]]] = defaultdict(list)
    for mg in members:
        for ksym in mg.registered_kernels:
            gkey, kbase = kernel_group_key(mg, ksym)
            if (mg.unit_id, ksym) in visited:
                group_live[gkey] = True
            group_entries[gkey].append((mg, ksym, kbase))

    dead_keys = sorted(k for k in group_entries if not group_live[k])

    dead_wrapper_raw: set[str] = set()
    wrappers_per_group: dict[str, set[str]] = defaultdict(set)
    rev_cache: dict[str, dict[str, set[str]]] = {}
    for gkey in dead_keys:
        for mg, ksym, _ in group_entries[gkey]:
            rev = rev_cache.get(mg.unit_id)
            if rev is None:
                rev = defaultdict(set)
                for src, tgts in mg.edges.items():
                    for tgt in tgts:
                        rev[tgt].add(src)
                rev_cache[mg.unit_id] = rev
            seen_rev = {ksym}
            q = deque([ksym])
            while q:
                cur_s = q.popleft()
                for prev_s in rev.get(cur_s, ()):
                    if prev_s in seen_rev:
                        continue
                    seen_rev.add(prev_s)
                    q.append(prev_s)
                    info = mg.symbols.get(prev_s)
                    if (
                        info is not None
                        and info.sym_type == "FUNC"
                        and info.bind == "T"
                        and "__device_stub__" not in prev_s
                        and prev_s not in mg.registered_kernels
                        and (mg.unit_id, prev_s) not in visited
                    ):
                        wrappers_per_group[gkey].add(prev_s)
                        dead_wrapper_raw.add(prev_s)

    demangled_wrappers = demangle_batch(sorted(dead_wrapper_raw))

    reports: list[DeadKernelReport] = []
    for gkey in dead_keys:
        entries = group_entries[gkey]
        first_mg, _, kbase = entries[0]
        arch_tag = "sm120a" if all("_120a.cu" in m.member_name for m, _, _ in entries) else "all"
        wrappers = sorted(
            {
                _canonical_demangled_base(demangled_wrappers.get(w, w))
                for w in wrappers_per_group.get(gkey, ())
            }
        )
        reports.append(
            DeadKernelReport(
                canonical_key=gkey,
                archive=first_mg.archive_name,
                member=first_mg.member_name,
                kernel_name=kbase,
                instantiations=len(entries),
                dead_wrappers=wrappers,
                arch_tag=arch_tag,
            )
        )

    stats = {
        "members": len(members),
        "cuda_tus": cuda_tus,
        "roots": len(roots),
        "reachable_nodes": len(visited),
        "total_kernel_instantiations": total_kernels,
        "dead_kernel_groups": len(reports),
        "has_120a": int(has_120a),
    }
    return sorted(reports, key=lambda r: r.canonical_key), stats


def load_allowlist(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    allow = raw.get("allow", {})
    out: dict[str, dict[str, str]] = {}
    for key, val in allow.items():
        if isinstance(val, str):
            out[key] = {"reason": val, "arch": "all"}
        elif isinstance(val, dict):
            out[key] = {"reason": str(val.get("reason", "")), "arch": str(val.get("arch", "all"))}
    return out


def evaluate_allowlist(
    dead_reports: list[DeadKernelReport],
    allowlist: dict[str, dict[str, str]],
    has_120a: bool,
) -> tuple[list[DeadKernelReport], list[str]]:
    dead_keys = {r.canonical_key for r in dead_reports}
    new_dead = [r for r in dead_reports if r.canonical_key not in allowlist]
    stale: list[str] = []
    for key, meta in sorted(allowlist.items()):
        arch = meta.get("arch", "all")
        if arch == "sm120a" and not has_120a:
            continue
        if arch == "non_sm120a" and has_120a:
            continue
        if key not in dead_keys:
            stale.append(key)
    return new_dead, stale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check for dead (0-prod-caller) CUDA __global__ kernels")
    ap.add_argument("--build", default="build", help="CMake build directory (default: build)")
    ap.add_argument(
        "--allowlist",
        default=str(DEFAULT_ALLOWLIST),
        help="Path to shrinking JSON allowlist (default: scripts/dead_kernels_allowlist.json)",
    )
    ap.add_argument("--no-allowlist", action="store_true", help="Ignore allowlist and flag every dead kernel")
    ap.add_argument("--report", action="store_true", help="Print full report and exit 0")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    build_dir = Path(args.build)
    if not build_dir.is_absolute():
        build_dir = ROOT / build_dir

    members = scan_build_objects(build_dir)
    dead_reports, stats = analyze_reachability(members)
    allowlist = {} if args.no_allowlist else load_allowlist(Path(args.allowlist))
    new_dead, stale = evaluate_allowlist(dead_reports, allowlist, bool(stats["has_120a"]))

    if args.json_out:
        payload = {
            "stats": stats,
            "dead": [
                {
                    "key": r.canonical_key,
                    "archive": r.archive,
                    "member": r.member,
                    "kernel": r.kernel_name,
                    "instantiations": r.instantiations,
                    "dead_wrappers": r.dead_wrappers,
                    "allowed": r.canonical_key in allowlist,
                }
                for r in dead_reports
            ],
            "new_dead": [r.canonical_key for r in new_dead],
            "stale_allowlist": stale,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"dead-kernels scan ({build_dir.name}): cuda_tus={stats['cuda_tus']} "
        f"kernel_insts={stats['total_kernel_instantiations']} "
        f"dead_groups={stats['dead_kernel_groups']} "
        f"allowlisted={len(dead_reports) - len(new_dead)} "
        f"new_dead={len(new_dead)} stale_allowlist={len(stale)}"
    )

    if new_dead:
        print("\nNEW DEAD KERNELS (0 production callers):")
        for r in new_dead:
            w_str = f"  wrappers=[{', '.join(r.dead_wrappers)}]" if r.dead_wrappers else ""
            print(f"  - {r.canonical_key} (insts={r.instantiations}){w_str}")

    if stale:
        print("\nSTALE ALLOWLIST ENTRIES (delete from scripts/dead_kernels_allowlist.json):")
        for key in stale:
            print(f"  - {key}")

    if args.report:
        if dead_reports:
            print("\nALL DEAD KERNELS:")
            for r in dead_reports:
                tag = "ALLOW" if r.canonical_key in allowlist else "DEAD "
                w_str = f"  wrappers=[{', '.join(r.dead_wrappers)}]" if r.dead_wrappers else ""
                print(f"  [{tag}] {r.canonical_key} (insts={r.instantiations}){w_str}")
        return 0

    if new_dead or stale:
        return 1
    print("check_dead_kernels OK (0 new dead kernels, 0 stale allowlist entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
