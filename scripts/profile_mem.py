#!/usr/bin/env python3
from __future__ import annotations

import argparse, contextlib, ctypes, json, os, platform, shutil, signal, subprocess, sys, tempfile, time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

MIB, KIB, NVML_INSUFFICIENT_SIZE, NVML_NA = 1024 * 1024, 1024, 7, (1 << 64) - 1
CG_FILES = ("memory.peak", "memory.swap.peak", "memory.events", "memory.events.local", "io.stat")
GATES: tuple[tuple[str, str, type, str, bool], ...] = (
    ("max-wall-s", "wall_s", float, "s", False), ("max-rss-mb", "peak_rss_mb", float, "MB", False),
    ("max-pss-mb", "peak_pss_mb", float, "MB", False), ("max-swap-mb", "peak_swap_mb", float, "MB", False),
    ("max-major-faults", "major_faults", int, "", False), ("max-minor-faults", "minor_faults", int, "", False),
    ("max-read-mb", "read_mb", float, "MB", False), ("max-write-mb", "write_mb", float, "MB", False),
    ("max-rchar-mb", "rchar_mb", float, "MB", False), ("max-wchar-mb", "wchar_mb", float, "MB", False),
    ("max-vram-mb", "peak_vram_mb", float, "MiB", False), ("max-vram-delta-mb", "peak_gpu_delta_mb", float, "MiB", False),
    ("max-vram-leak-mb", "vram_leak_mb", float, "MiB", False), ("max-fds", "peak_fds", int, "", False),
    ("max-vmas", "peak_vmas", int, "", False), ("max-threads", "peak_threads", int, "", False),
    ("max-syscw", "syscw", int, "", False), ("warm-max-write-mb", "write_mb", float, "MB", True),
    ("warm-max-wall-s", "wall_s", float, "s", True), ("warm-max-major-faults", "major_faults", int, "", True),
    ("warm-max-read-mb", "read_mb", float, "MB", True), ("warm-max-rss-mb", "peak_rss_mb", float, "MB", True),
)
# systemd 255 destroys scope cgroups on exit; trap TERM and snapshot before shell returns.
CG_SNAP_SH = (
    'out=$1; hint=$2; shift 2; dump_cg() { cg=""; if [ -r "$hint/memory.events" ]; then cg="$hint"; else '
    'rel=""; while IFS= read -r l; do case "$l" in 0::*) rel=${l#0::};; esac; done < /proc/self/cgroup; '
    '[ -n "$rel" ] && [ "$rel" != "/" ] && [ -r "/sys/fs/cgroup${rel}/memory.events" ] && cg="/sys/fs/cgroup${rel}"; fi; '
    '[ -n "$cg" ] && { for f in memory.peak memory.swap.peak memory.events memory.events.local io.stat; do '
    '[ -r "$cg/$f" ] && { printf "@@@%s\\n" "$f"; while IFS= read -r ln || [ -n "$ln" ]; do printf "%s\\n" "$ln"; done < "$cg/$f"; }; '
    'done; } > "$out" 2>/dev/null; }; trap \'dump_cg; exit 143\' TERM; "$@"; rc=$?; dump_cg; exit $rc'
)

class _NvmlMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

class _NvmlProc(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]

def resolve_gpu_index(explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit if explicit >= 0 else None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None:
        return 0
    if (vis := vis.strip()) in ("", "-1", "NoDevFiles"):
        return None
    return int(first) if (first := vis.split(",")[0].strip()).isdigit() else 0

class GpuMonitor:
    def __init__(self, gpu_index: int | None) -> None:
        self.available, self.index, self.total_bytes = False, None, 0
        self._nvml, self._handle, self._proc_fns, self._use_smi = None, ctypes.c_void_p(), [], False
        if (idx := resolve_gpu_index(gpu_index)) is None:
            return
        if self._init_nvml(idx):
            self.available, self.index = True, idx
        elif shutil.which("nvidia-smi") and (out := self._smi(idx, "--query-gpu=memory.total", 5.0).strip()):
            with contextlib.suppress(ValueError, IndexError):
                self.total_bytes, self._use_smi, self.available, self.index = int(float(out.splitlines()[0]) * MIB), True, True, idx

    def _init_nvml(self, idx: int) -> bool:
        for lib in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                nvml = ctypes.CDLL(lib)
            except OSError:
                continue
            if nvml.nvmlInit_v2() != 0:
                continue
            h, mem = ctypes.c_void_p(), _NvmlMem()
            if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(h)) != 0 or nvml.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) != 0:
                nvml.nvmlShutdown()
                return False
            self._nvml, self._handle, self.total_bytes = nvml, h, int(mem.total)
            for names in (("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"), ("nvmlDeviceGetGraphicsRunningProcesses_v3",)):
                if (fn := next((getattr(nvml, n) for n in names if hasattr(nvml, n)), None)) is not None:
                    self._proc_fns.append(fn)
            return True
        return False

    def _smi(self, idx: int, flag: str, timeout: float = 3.0) -> str:
        try:
            r = subprocess.run(["nvidia-smi", "-i", str(idx), flag, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=timeout)
            return r.stdout if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    def close(self) -> None:
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
            self._nvml = None

    def _query_procs(self, fn: Any) -> dict[int, int]:
        cap = 64
        for _ in range(3):
            cnt, arr = ctypes.c_uint(cap), (_NvmlProc * cap)()
            if (rc := fn(self._handle, ctypes.byref(cnt), arr)) == NVML_INSUFFICIENT_SIZE:
                cap = max(cap * 2, int(cnt.value) + 8)
                continue
            if rc != 0:
                return {}
            out: dict[int, int] = {}
            for i in range(int(cnt.value)):
                if (u := int(arr[i].usedGpuMemory)) != NVML_NA and (self.total_bytes == 0 or u <= self.total_bytes):
                    out[int(arr[i].pid)] = max(out.get(int(arr[i].pid), 0), u)
            return out
        return {}

    def sample(self) -> tuple[float, dict[int, float]]:
        if not self.available:
            return 0.0, {}
        if self._nvml is not None:
            mem = _NvmlMem()
            used = mem.used / MIB if self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0 else 0.0
            procs: dict[int, int] = {}
            for fn in self._proc_fns:
                for p, b in self._query_procs(fn).items():
                    procs[p] = max(procs.get(p, 0), b)
            return used, {p: b / MIB for p, b in procs.items()}
        if self._use_smi and self.index is not None:
            u_out = self._smi(self.index, "--query-gpu=memory.used").strip()
            sprocs = {}
            for line in self._smi(self.index, "--query-compute-apps=pid,used_gpu_memory").splitlines():
                if len(parts := [x.strip() for x in line.split(",")]) == 2 and parts[0].isdigit():
                    with contextlib.suppress(ValueError):
                        sprocs[int(parts[0])] = float(parts[1])
            return (float(u_out.splitlines()[0]) if u_out else 0.0), sprocs
        return 0.0, {}

@contextlib.contextmanager
def balloon_guard(leave_mib: int | None, balloon_bin: str | None, gpu_index: int) -> Iterator[None]:
    if leave_mib is None:
        yield
        return
    exe = balloon_bin or shutil.which("vram_balloon")
    if not exe or not Path(exe).is_file():
        raise RuntimeError(f"vram_balloon binary not found: {exe!r} (pass --balloon-bin)")
    proc = subprocess.Popen([str(exe), "--leave-mib", str(leave_mib), "--device", str(gpu_index)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line.startswith("READY "):
            raise RuntimeError(f"vram_balloon failed to become READY: {line!r} {(proc.stderr.read() if proc.stderr else '').strip()}")
        yield
    finally:
        with contextlib.suppress(OSError):
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

def read_text(path: Path | str) -> str | None:
    with contextlib.suppress(OSError):
        return Path(path).read_text(encoding="utf-8", errors="replace")
    return None

def detect_systemd_mode() -> str | None:
    if not shutil.which("systemd-run"):
        return None
    base = ["--scope", "--quiet", "-p", "MemoryAccounting=yes", "--", "/bin/true"]
    if subprocess.run(["systemd-run", "--user", *base], capture_output=True, timeout=10.0).returncode == 0:
        return "user"
    return "sudo-system" if shutil.which("sudo") and subprocess.run(["sudo", "-n", "systemd-run", f"--uid={os.getuid()}", f"--gid={os.getgid()}", *base], capture_output=True, timeout=10.0).returncode == 0 else None

def wrap_ram_cap(cmd: list[str], ram_cap: str, mode: str, unit: str, snap_path: Path) -> tuple[list[str], Path]:
    uid = os.getuid()
    props = ["-p", "MemoryAccounting=yes", "-p", "IOAccounting=yes", "-p", f"MemoryMax={ram_cap}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
    cg_hint = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}" if mode == "user" else f"/sys/fs/cgroup/system.slice/{unit}")
    prefix = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}"] if mode == "user" else ["sudo", "-n", "systemd-run", "--scope", "--quiet", f"--unit={unit}", f"--uid={uid}", f"--gid={os.getgid()}"]
    return [*prefix, *props, "--", "/bin/sh", "-c", CG_SNAP_SH, "profmem_cg", str(snap_path), str(cg_hint), *cmd], cg_hint

def parse_proc_stat(pid: int) -> tuple[int, ...] | None:
    if (raw := read_text(f"/proc/{pid}/stat")) and (rp := raw.rfind(")")) >= 0 and len(f := raw[rp + 2 :].split()) >= 20:
        with contextlib.suppress(ValueError):
            return tuple(int(f[i]) for i in (1, 2, 3, 7, 8, 9, 10, 19))
    return None

def parse_kv(path: str, keys: tuple[str, ...] | None = None, scale_kib: set[str] | None = None) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in (read_text(path) or "").splitlines():
        k, sep, rest = line.partition(":")
        k = k.strip()
        if sep and (keys is None or k in keys) and (toks := rest.split()) and toks[0].isdigit():
            out[k] = int(toks[0]) * (KIB if scale_kib and k in scale_kib else 1)
    return out

def discover_cgroup_dir(pid: int, unit: str, hint: Path) -> Path | None:
    if hint.is_dir():
        return hint
    return next((c for ln in (read_text(f"/proc/{pid}/cgroup") or "").splitlines() if "::" in ln and unit in (r := ln.split("::", 1)[1].lstrip("/")) and (c := Path("/sys/fs/cgroup") / r).is_dir()), None)

def merge_cgroup(dst: dict[str, int], cg_dir: Path | None, snap: Path | None = None) -> None:
    sources = [{f: raw for f in CG_FILES if (raw := read_text(cg_dir / f)) is not None}] if (cg_dir and cg_dir.is_dir()) else []
    if snap and (raw := read_text(snap)):
        sources.append({hdr.strip(): body for ch in raw.split("@@@")[1:] for hdr, _, body in (ch.partition("\n"),)})
    for secs in sources:
        for key, fn in (("memory_peak", "memory.peak"), ("swap_peak", "memory.swap.peak")):
            if (v := (secs.get(fn) or "").strip()).isdigit():
                dst[key] = max(dst.get(key, 0), int(v))
        for ev in ("memory.events", "memory.events.local"):
            for ln in (secs.get(ev) or "").splitlines():
                if len(p := ln.split()) == 2 and p[1].isdigit() and p[0] in ("oom_kill", "oom_group_kill"):
                    dst[p[0]] = max(dst.get(p[0], 0), int(p[1]))
        if "io.stat" in secs:
            toks = [t for ln in secs["io.stat"].splitlines() for t in ln.split()[1:]]
            dst["io_rbytes"] = max(dst.get("io_rbytes", 0), sum(int(t[7:]) for t in toks if t.startswith("rbytes=")))
            dst["io_wbytes"] = max(dst.get("io_wbytes", 0), sum(int(t[7:]) for t in toks if t.startswith("wbytes=")))

def discover_tree(root_pid: int, known_start: dict[int, int], cg_dir: Path | None) -> tuple[set[int], dict[int, tuple[int, ...]]]:
    stats, children = {}, {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return set(), {}
    for name in entries:
        if name.isdigit() and (st := parse_proc_stat(int(name))) is not None:
            stats[int(name)] = st
            children.setdefault(st[0], []).append(int(name))
    live = {p for p, st in stats.items() if p == root_pid or st[1] == root_pid or st[2] == root_pid or known_start.get(p) == st[7]}
    if cg_dir and (raw := read_text(cg_dir / "cgroup.procs")):
        live |= {int(x) for x in raw.split() if x.isdigit() and int(x) in stats}
    stack = list(live)
    while stack:
        for ch in children.get(stack.pop(), ()):
            if ch not in live:
                live.add(ch)
                stack.append(ch)
    for p in live:
        known_start.setdefault(p, stats[p][7])
    return live, stats

def kill_pids(root_pid: int, pids: set[int], sig: int) -> None:
    for fn, target in ((os.killpg, root_pid), *((os.kill, p) for p in pids)):
        with contextlib.suppress(OSError):
            fn(target, sig)

def classify_exit(status: int, timed_out: bool, oom_killed: bool) -> tuple[int, str | None, str]:
    sigs = signal.Signals._value2member_map_
    if os.WIFEXITED(status):
        c = os.WEXITSTATUS(status)
        sig = signal.Signals(c - 128).name if 128 < c <= 192 and (c - 128) in sigs else None
        return (c, sig, "TIMEOUT") if timed_out else ((c, sig or "SIGKILL", "OOM_KILL") if oom_killed else ((0, None, "OK") if c == 0 else (c, sig, sig or f"EXIT({c})")))
    if os.WIFSIGNALED(status):
        s = os.WTERMSIG(status)
        sig = signal.Signals(s).name if s in sigs else f"SIG{s}"
        return 128 + s, sig, ("TIMEOUT" if timed_out else ("OOM_KILL" if oom_killed else sig))
    return 1, None, "UNKNOWN"

def sample_tree(root_pid: int, live: set[int], stats: dict[int, tuple[int, ...]], acc: dict[str, Any]) -> None:
    parent_of, last_io, dead_io, peak_io = acc["parent"], acc["last_io"], acc["dead_io"], acc["peak_io"]
    for gone in acc["prev_live"] - live:
        # Linux folds reaped child /proc/io into parent on wait(); only keep orphaned dead I/O.
        if (ppid := parent_of.get(gone, -1)) not in live and ppid != root_pid:
            for k, v in last_io.get(gone, {}).items():
                dead_io[k] = dead_io.get(k, 0) + v
    rss = pss = pd = swap = vm = fds = vmas = threads = 0
    saw_smaps, live_io = False, {}
    kib = {"VmPeak", "VmSize", "VmHWM", "VmRSS", "VmSwap", "Pss", "Private_Dirty"}
    for pid in live:
        if (st := stats.get(pid)) is not None:
            parent_of[pid] = st[0]
            pf = acc["faults"].get(pid, (0, 0))
            acc["faults"][pid] = (max(pf[0], st[3]), max(pf[1], st[5]))
            if pid == root_pid:
                acc["root_min"], acc["root_maj"] = max(acc["root_min"], st[3] + st[4]), max(acc["root_maj"], st[5] + st[6])
        if kv := parse_kv(f"/proc/{pid}/status", ("VmPeak", "VmSize", "VmHWM", "VmRSS", "VmSwap", "Threads"), kib):
            rss, swap, vm, threads = rss + kv.get("VmRSS", 0), swap + kv.get("VmSwap", 0), vm + kv.get("VmSize", 0), threads + kv.get("Threads", 0)
            acc["vm_peak"], acc["vmhwm"] = max(acc["vm_peak"], kv.get("VmPeak", 0)), max(acc["vmhwm"], kv.get("VmHWM", 0))
        if sm := parse_kv(f"/proc/{pid}/smaps_rollup", ("Pss", "Private_Dirty"), kib):
            saw_smaps, pss, pd = True, pss + sm.get("Pss", 0), pd + sm.get("Private_Dirty", 0)
        if io_kv := parse_kv(f"/proc/{pid}/io"):
            prev = last_io.setdefault(pid, {})
            for k, v in io_kv.items():
                prev[k] = max(prev.get(k, 0), v)
        for k, v in last_io.get(pid, {}).items():
            live_io[k] = live_io.get(k, 0) + v
        with contextlib.suppress(OSError):
            fds += len(os.listdir(f"/proc/{pid}/fd"))
        vmas += (read_text(f"/proc/{pid}/maps") or "").count("\n")
    for k in set(live_io) | set(dead_io):
        peak_io[k] = max(peak_io.get(k, 0), live_io.get(k, 0) + dead_io.get(k, 0))
    acc["prev_live"] = live
    for key, val in (("rss", rss), ("swap", swap), ("vm_peak", vm), ("fds", fds), ("vmas", vmas), ("threads", threads)):
        acc[key] = max(acc[key], val)
    if saw_smaps:
        acc["pss"], acc["pd"] = (pss if acc["pss"] is None else max(acc["pss"], pss)), (pd if acc["pd"] is None else max(acc["pd"], pd))

def finalize_cgroup(
    root_pid: int, known_start: dict[int, int], cg_dir: Path | None, cg_hint: Path | None,
    cg_snap: Path | None, cg_stats: dict[str, int], gpu: GpuMonitor, base_vram: float | None, keep_orphans: bool,
) -> tuple[list[int], float | None]:
    cg_dir = cg_hint if (cg_dir is None and cg_hint and cg_hint.is_dir()) else cg_dir
    merge_cgroup(cg_stats, cg_dir, cg_snap)
    time.sleep(0.03)
    surviving, _ = discover_tree(root_pid, known_start, cg_dir)
    surviving.discard(root_pid)
    orphans, vram_leak = sorted(surviving), None
    if gpu.available and base_vram is not None:
        deadline = time.monotonic() + 0.5
        while True:
            post_tot, post_procs = gpu.sample()
            ov, delta = sum(post_procs.get(p, 0.0) for p in orphans), max(0.0, post_tot - base_vram)
            vram_leak = max(ov, delta)
            if ov > 0.0 or delta <= 4.0 or time.monotonic() >= deadline:
                break
            time.sleep(0.04)
    if orphans and not keep_orphans:
        kill_pids(root_pid, set(orphans), signal.SIGTERM)
        time.sleep(0.05)
        kill_pids(root_pid, set(orphans), signal.SIGKILL)
    return orphans, vram_leak

def evaluate_gates(m: dict[str, Any], args: argparse.Namespace, is_warm: bool) -> list[str]:
    fails = [
        msg for cond, msg in (
            (m["timed_out"], f"timeout-s: timed out after {m['wall_s']:.2f}s (limit {args.timeout_s}s)"),
            (args.forbid_oom and m["oom_killed"], f"forbid-oom: cgroup OOM kill detected (oom_kill={m['cgroup_oom_kills']})"),
            (args.forbid_nonzero and m["exit_code"] != 0, f"forbid-nonzero: process exited with {m['status']} (code {m['exit_code']})"),
            (args.forbid_orphans and m["orphan_count"] > 0, f"forbid-orphans: {m['orphan_count']} surviving orphan pid(s) {m['orphan_pids']}"),
        ) if cond
    ]
    for flag, key, _, unit, warm_only in GATES:
        if not (warm_only and not is_warm) and (limit := getattr(args, flag.replace("-", "_"))) is not None and (val := m[key]) is not None and val > limit:
            suf = f" {unit}" if unit else ""
            fails.append(f"{flag}: {val}{suf} > {limit}{suf}" if isinstance(limit, int) and isinstance(val, int) else f"{flag}: {val:.2f}{suf} > {limit:.2f}{suf}")
    return fails

def _poll_until_exit(
    root_pid: int, cg_unit: str | None, cg_hint: Path | None, args: argparse.Namespace,
    gpu: GpuMonitor, base_vram: float | None, t0: float,
) -> tuple[dict[str, Any], dict[int, int], Path | None, dict[str, int], tuple[float, float, float], bool, int, Any]:
    known_start: dict[int, int] = {}
    cg_dir: Path | None = None
    cg_stats: dict[str, int] = {}
    acc: dict[str, Any] = {
        "parent": {}, "last_io": {}, "dead_io": {}, "peak_io": {}, "prev_live": set(), "faults": {},
        "root_min": 0, "root_maj": 0, "vmhwm": 0, "rss": 0, "pss": None, "pd": None, "swap": 0, "vm_peak": 0, "fds": 0, "vmas": 0, "threads": 0,
    }
    peak_pid_vram, peak_gpu_tot, peak_gpu_delta, last_gpu = 0.0, base_vram or 0.0, 0.0, 0.0
    poll_s = max(0.005, args.poll_ms / 1000.0)
    gpu_poll_s = poll_s if gpu._nvml is not None else max(0.06, poll_s)
    while True:
        if cg_hint and cg_dir is None and cg_unit:
            cg_dir = discover_cgroup_dir(root_pid, cg_unit, cg_hint)
        live, stats = discover_tree(root_pid, known_start, cg_dir)
        sample_tree(root_pid, live, stats, acc)
        merge_cgroup(cg_stats, cg_dir)
        now = time.monotonic()
        if gpu.available and (last_gpu == 0.0 or now - last_gpu >= gpu_poll_s):
            last_gpu = now
            tot_mb, proc_vram = gpu.sample()
            peak_gpu_tot = max(peak_gpu_tot, tot_mb)
            if base_vram is not None:
                peak_gpu_delta = max(peak_gpu_delta, max(0.0, tot_mb - base_vram))
            peak_pid_vram = max(peak_pid_vram, sum(proc_vram.get(p, 0.0) for p in live))
        if (w := os.wait4(root_pid, os.WNOHANG))[0] == root_pid:
            return acc, known_start, cg_dir, cg_stats, (peak_pid_vram, peak_gpu_tot, peak_gpu_delta), False, w[1], w[2]
        if args.timeout_s is not None and (now - t0) >= args.timeout_s:
            kill_pids(root_pid, live, signal.SIGTERM)
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                if (w := os.wait4(root_pid, os.WNOHANG))[0] == root_pid:
                    return acc, known_start, cg_dir, cg_stats, (peak_pid_vram, peak_gpu_tot, peak_gpu_delta), True, w[1], w[2]
                time.sleep(0.01)
            kill_pids(root_pid, live | discover_tree(root_pid, known_start, cg_dir)[0], signal.SIGKILL)
            _, st_val, ru = os.wait4(root_pid, 0)
            return acc, known_start, cg_dir, cg_stats, (peak_pid_vram, peak_gpu_tot, peak_gpu_delta), True, st_val, ru
        time.sleep(0.002 if (now - t0) < 0.04 else poll_s)

def run_once(cmd: list[str], run_index: int, label: str, args: argparse.Namespace, gpu: GpuMonitor, systemd_mode: str | None) -> dict[str, Any]:
    cg_unit = cg_hint = cg_snap_dir = cg_snap = None
    launch_cmd = cmd
    if args.ram_cap is not None:
        assert systemd_mode is not None
        cg_unit = f"profmem-{os.getpid()}-{run_index}-{int(time.monotonic() * 1000)}.scope"
        cg_snap_dir = Path(tempfile.mkdtemp(prefix="profmem_cg_"))
        cg_snap = cg_snap_dir / "snap"
        cg_snap.touch()
        os.chmod(cg_snap_dir, 0o755)
        os.chmod(cg_snap, 0o666)
        launch_cmd, cg_hint = wrap_ram_cap(cmd, args.ram_cap, systemd_mode, cg_unit, cg_snap)
    try:
        base_vram, t0 = (gpu.sample()[0] if gpu.available else None), time.monotonic()
        stdio = subprocess.DEVNULL if args.quiet_cmd else None
        proc = subprocess.Popen(launch_cmd, stdout=stdio, stderr=stdio, start_new_session=True)
        acc, known_start, cg_dir, cg_stats, (peak_pid_vram, peak_gpu_tot, peak_gpu_delta), timed_out, wait_status, ru = _poll_until_exit(
            proc.pid, cg_unit, cg_hint, args, gpu, base_vram, t0
        )
        proc.returncode, wall_s = classify_exit(wait_status, timed_out, False)[0], time.monotonic() - t0
        orphans, vram_leak = finalize_cgroup(proc.pid, known_start, cg_dir, cg_hint, cg_snap, cg_stats, gpu, base_vram, args.keep_orphans)
        cg_oom = cg_stats.get("oom_kill", 0) + cg_stats.get("oom_group_kill", 0)
        exit_code, sig_name, status = classify_exit(wait_status, timed_out, cg_oom > 0)
        pio, fs_in, fs_out = acc["peak_io"], (int(ru.ru_inblock) * 512 if ru else 0), (int(ru.ru_oublock) * 512 if ru else 0)
        cg_rb, cg_wb = cg_stats.get("io_rbytes"), cg_stats.get("io_wbytes")
        read_b, write_b = max(pio.get("read_bytes", 0), fs_in, cg_rb or 0), max(pio.get("write_bytes", 0), fs_out, cg_wb or 0)
        mb = lambda b: round(b / MIB, 2) if b is not None else None
        r1 = lambda v: round(v, 1) if v is not None else None
        m: dict[str, Any] = {
            "run_index": run_index, "label": label, "exit_code": exit_code, "signal_name": sig_name, "status": status,
            "timed_out": timed_out, "oom_killed": cg_oom > 0, "cgroup_oom_kills": cg_oom, "wall_s": round(wall_s, 4),
            "cpu_user_s": round(float(ru.ru_utime) if ru else 0.0, 4), "cpu_sys_s": round(float(ru.ru_stime) if ru else 0.0, 4),
            "peak_rss_mb": mb(max((int(ru.ru_maxrss) * KIB if ru else 0), acc["vmhwm"], acc["rss"])),
            "peak_pss_mb": mb(acc["pss"]), "peak_private_dirty_mb": mb(acc["pd"]),
            "peak_swap_mb": mb(max(acc["swap"], cg_stats.get("swap_peak", 0))), "peak_vm_mb": mb(acc["vm_peak"]),
            "cgroup_peak_mb": mb(cg_stats.get("memory_peak")),
            "major_faults": max(int(ru.ru_majflt) if ru else 0, sum(v[1] for v in acc["faults"].values()), acc["root_maj"]),
            "minor_faults": max(int(ru.ru_minflt) if ru else 0, sum(v[0] for v in acc["faults"].values()), acc["root_min"]),
            "read_mb": mb(read_b), "write_mb": mb(write_b), "cancelled_write_mb": mb(pio.get("cancelled_write_bytes", 0)),
            "rchar_mb": mb(pio.get("rchar", 0)), "wchar_mb": mb(max(pio.get("wchar", 0), write_b)),
            "syscr": pio.get("syscr", 0), "syscw": pio.get("syscw", 0), "fs_in_mb": mb(fs_in), "fs_out_mb": mb(fs_out),
            "cgroup_io_read_mb": mb(cg_rb), "cgroup_io_write_mb": mb(cg_wb),
            "peak_fds": acc["fds"], "peak_vmas": acc["vmas"], "peak_threads": acc["threads"], "orphan_pids": orphans, "orphan_count": len(orphans),
            "gpu_available": gpu.available, "gpu_index": gpu.index, "baseline_vram_mb": r1(base_vram),
            "peak_vram_mb": r1(peak_pid_vram) if gpu.available else None, "peak_gpu_delta_mb": r1(peak_gpu_delta) if gpu.available else None,
            "peak_gpu_total_mb": r1(peak_gpu_tot) if gpu.available else None, "vram_leak_mb": r1(vram_leak),
        }
        m["failures"] = evaluate_gates(m, args, is_warm=(run_index >= 2))
        return m
    finally:
        if cg_snap_dir is not None:
            shutil.rmtree(cg_snap_dir, ignore_errors=True)

def fmt_opt(val: float | None, unit: str = "") -> str:
    return "n/a" if val is None else (f"{val:.2f} {unit}".strip() if unit else f"{val:.2f}")

def print_scorecard(runs: list[dict[str, Any]], cmd: list[str], ram_cap: str | None, vram_leave: int | None) -> None:
    caps = ([f"ram-cap={ram_cap}"] if ram_cap else []) + ([f"vram-leave={vram_leave}MiB"] if vram_leave is not None else [])
    cap_s = f" [{', '.join(caps)}]" if caps else ""
    print(f"\n=== profile_mem scorecard{cap_s} ===\nCommand: {' '.join(cmd)}")
    for m in runs:
        print(f"\n--- Run {m['run_index']} ({m['label']}) : {'PASS' if not m['failures'] else 'FAIL'} [{m['status']}, exit={m['exit_code']}] ---")
        gpu_v = f"{fmt_opt(m['baseline_vram_mb'], 'MiB')} / {fmt_opt(m['peak_vram_mb'], 'MiB')} / {fmt_opt(m['peak_gpu_delta_mb'], 'MiB')} / {fmt_opt(m['vram_leak_mb'], 'MiB')}" if m["gpu_available"] else "n/a (no GPU visible)"
        rows = [
            ("Wall / CPU (user + sys)", f"{m['wall_s']:.3f} s  (user {m['cpu_user_s']:.3f} s, sys {m['cpu_sys_s']:.3f} s)"),
            ("Host RAM (Peak RSS / PSS / PrivDirty)", f"{m['peak_rss_mb']:.2f} MB  /  {fmt_opt(m['peak_pss_mb'], 'MB')}  /  {fmt_opt(m['peak_private_dirty_mb'], 'MB')}"),
            ("Swap / Virtual / Cgroup Peak", f"{m['peak_swap_mb']:.2f} MB  /  {m['peak_vm_mb']:.2f} MB  /  {fmt_opt(m['cgroup_peak_mb'], 'MB')}"),
            ("Page Faults (Major [disk] / Minor)", f"{m['major_faults']}  /  {m['minor_faults']}"),
            ("Disk I/O (Read / Write / Cancelled)", f"{m['read_mb']:.2f} MB  /  {m['write_mb']:.2f} MB  /  {m['cancelled_write_mb']:.2f} MB"),
            ("Syscall I/O (rchar / wchar / syscr / syscw)", f"{m['rchar_mb']:.2f} MB / {m['wchar_mb']:.2f} MB / {m['syscr']} / {m['syscw']}"),
            ("Process Hygiene (FDs / VMAs / Threads / Orphans)", f"{m['peak_fds']} / {m['peak_vmas']} / {m['peak_threads']} / {m['orphan_count']}"),
            (f"GPU[{m['gpu_index']}] VRAM (Base / Peak PID / Delta / Leak)" if m["gpu_available"] else "GPU VRAM", gpu_v),
        ]
        if m["cgroup_io_read_mb"] is not None or m["cgroup_io_write_mb"] is not None:
            rows.append(("Cgroup io.stat (Read / Write)", f"{fmt_opt(m['cgroup_io_read_mb'], 'MB')}  /  {fmt_opt(m['cgroup_io_write_mb'], 'MB')}"))
        if m["oom_killed"]:
            rows.append(("Cgroup OOM Kills", str(m["cgroup_oom_kills"])))
        for k, v in rows:
            print(f"  {k:<48s} : {v}")
        for f in m["failures"]:
            print(f"  FAIL -> {f}")

def parse_mib_spec(raw: str) -> int:
    s = raw.strip().lower()
    if not s:
        raise ValueError("empty MiB specification")
    mult = 1.0
    for suffix, factor in (("gib", 1024.0), ("gb", 1024.0), ("g", 1024.0), ("mib", 1.0), ("mb", 1.0), ("m", 1.0)):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
            mult = factor
            break
    val = float(s)
    if val <= 0.0:
        raise ValueError(f"VRAM balloon size must be > 0 (got {raw!r})")
    return int(round(val * mult))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Measure OS/kernel/GPU memory, page faults, disk I/O, process hygiene, and VRAM with pass/fail gates.")
    for name, kw in (("--ram-cap", {}), ("--vram-leave-mib", {"type": int}), ("--vram-balloon", {"help": "Leave-VRAM balloon target (e.g. 12288, 12288M, 12G) simulating desktop VRAM pressure"}), ("--balloon-bin", {}), ("--gpu-index", {"type": int}), ("--poll-ms", {"type": int, "default": 20}), ("--repeat", {"type": int, "default": 1}), ("--timeout-s", {"type": float}), ("--json", {"dest": "json_path", "type": Path}), ("--quiet-cmd", {"action": "store_true"}), ("--keep-orphans", {"action": "store_true"})):
        ap.add_argument(name, **kw)  # type: ignore[arg-type]
    for flag, _, typ, _, _ in GATES:
        ap.add_argument(f"--{flag}", type=typ, default=None)
    for flag in ("forbid-nonzero", "forbid-oom", "forbid-orphans"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Target command (prefix with --)")
    return ap


def resolve_vram_leave_mib(args: argparse.Namespace) -> int | None:
    balloon_mib: int | None = None
    if args.vram_balloon is not None:
        balloon_mib = parse_mib_spec(args.vram_balloon)
    if args.vram_leave_mib is not None and args.vram_leave_mib <= 0:
        raise ValueError(f"--vram-leave-mib must be > 0 (got {args.vram_leave_mib})")
    if balloon_mib is not None and args.vram_leave_mib is not None and balloon_mib != args.vram_leave_mib:
        raise ValueError(f"conflicting --vram-balloon ({balloon_mib} MiB) and --vram-leave-mib ({args.vram_leave_mib} MiB)")
    return balloon_mib if balloon_mib is not None else args.vram_leave_mib


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cmd = list(args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd)
    if not cmd or args.repeat < 1:
        ap.error("missing target command (pass after --)" if not cmd else "--repeat must be >= 1")
    try:
        effective_leave_mib = resolve_vram_leave_mib(args)
    except ValueError as exc:
        return print(f"error: {exc}", file=sys.stderr) or 2
    if platform.system() != "Linux":
        return print("profile_mem.py requires Linux (/proc).", file=sys.stderr) or 2
    systemd_mode = detect_systemd_mode() if args.ram_cap is not None else None
    if args.ram_cap is not None and systemd_mode is None:
        return print("error: --ram-cap requires systemd-run (--user or passwordless sudo)", file=sys.stderr) or 2
    gpu, runs = GpuMonitor(args.gpu_index), []
    try:
        with balloon_guard(effective_leave_mib, args.balloon_bin, gpu.index or 0):
            for idx in range(1, args.repeat + 1):
                runs.append(run_once(cmd, idx, ("single" if args.repeat == 1 else ("cold" if idx == 1 else f"warm-{idx - 1}")), args, gpu, systemd_mode))
    finally:
        gpu.close()
    all_failures = [f"run {m['run_index']} ({m['label']}): {f}" for m in runs for f in m["failures"]]
    print_scorecard(runs, cmd, args.ram_cap, effective_leave_mib)
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps({"schema_version": 1, "command": cmd, "ram_cap": args.ram_cap, "vram_leave_mib": effective_leave_mib, "gpu_available": gpu.available, "gpu_index": gpu.index, "passed": not all_failures, "failures": all_failures, "runs": runs}, indent=2) + "\n", encoding="utf-8")
    return 1 if all_failures else next((m["exit_code"] for m in runs if m["exit_code"] != 0), 0)

if __name__ == "__main__":
    raise SystemExit(main())
