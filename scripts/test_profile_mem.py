#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILER = Path(__file__).resolve().parent / "profile_mem.py"


@dataclass(frozen=True)
class Case:
    cid: str
    cat: str
    name: str
    flags: list[str] = ()  # type: ignore[assignment]
    code: str = ""
    expect: tuple[str, ...] = ()
    expect_any: tuple[str, ...] = ()
    gpu: bool = False
    prep: Callable[[], None] | None = None
    check: Callable[[dict[str, Any]], str] | None = None
    custom: Callable[[], str] | None = None


def pick_disk_tmp() -> Path:
    mounts: list[tuple[str, str]] = []
    try:
        mounts = [(p[1], p[2]) for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines() if len(p := line.split()) >= 3]
    except OSError:
        pass
    for cand in (Path("/var/tmp"), Path("/tmp")):
        if cand.is_dir() and os.access(cand, os.W_OK):
            s = str(cand.resolve())
            best = max(((mp, fs) for mp, fs in mounts if s == mp or s.startswith(mp.rstrip("/") + "/") or mp == "/"), key=lambda x: len(x[0]), default=("", ""))
            if best[1] != "tmpfs":
                return cand
    return Path(tempfile.gettempdir())


def run_prof(flags: list[str], code: str, work_dir: Path, use_gpu: bool = False) -> tuple[int, dict[str, Any], str]:
    jp = work_dir / f"rep_{time.monotonic_ns()}.json"
    cmd = [sys.executable, str(PROFILER), "--quiet-cmd", "--poll-ms", "15", "--json", str(jp), *flags, "--", sys.executable, "-c", code]
    env = dict(os.environ)
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60.0)
    data = json.loads(jp.read_text(encoding="utf-8")) if jp.is_file() else {}
    jp.unlink(missing_ok=True)
    return res.returncode, data, res.stdout + "\n" + res.stderr


def has_fail(data: dict[str, Any], needle: str) -> bool:
    return any(needle in str(f) for f in data.get("failures", []))


def assert_dead(pid: int) -> None:
    time.sleep(0.05)
    try:
        os.kill(pid, 0)
        raise AssertionError(f"pid {pid} was not cleaned up!")
    except ProcessLookupError:
        pass


def make_file(path: Path, size_mb: int, byte: bytes) -> None:
    with open(path, "wb") as f:
        f.write(byte * (size_mb << 20))
        f.flush()
        os.fsync(f.fileno())


def fadvise_code(path: Path, size_mb: int, body: str) -> str:
    return (
        f"import ctypes, mmap, os, random, time\n"
        f"libc = ctypes.CDLL('libc.so.6'); fd = os.open({str(path)!r}, os.O_RDONLY); sz = {size_mb}<<20\n"
        f"assert libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(4)) == 0\n"
        f"{body}\n"
    )


def cuda_code(body: str) -> str:
    return f"import ctypes, os, sys, time\nrt = ctypes.CDLL('libcudart.so')\n{body}\n"


def touch_ba(mb: int, sleep_s: float = 0.12) -> str:
    return f"import time\nb = bytearray({mb}<<20)\nb[::4096] = b'\\x01' * (({mb}<<20)//4096)\ntime.sleep({sleep_s})\n"


def write_sync(path: Path, mb: int, byte: str = "A", sleep_s: float = 0.05) -> str:
    return f"import os, time\nwith open({str(path)!r}, 'wb') as f: f.write(b'{byte}'*({mb}<<20)); f.flush(); os.fsync(f.fileno())\ntime.sleep({sleep_s})\n"


def build_host_cases(d: Path) -> list[Case]:
    def a03() -> str:
        rc0, d0, o0 = run_prof(["--max-rss-mb", "64"], "import mmap, time\nm = mmap.mmap(-1, 256<<20); time.sleep(0.08); m.close()", d)
        assert rc0 == 0, o0
        rc1, d1, o1 = run_prof(["--max-rss-mb", "64"], "import mmap, time\nm = mmap.mmap(-1, 256<<20); m[:128<<20] = b'\\x02'*(128<<20); time.sleep(0.08); m.close()", d)
        assert rc1 == 1 and has_fail(d1, "max-rss-mb"), o1
        return f"untouched={d0['runs'][0]['peak_rss_mb']} MB vs touched={d1['runs'][0]['peak_rss_mb']} MB"

    def e33() -> str:
        code = touch_ba(72, 0.1)
        rc0, d0, o0 = run_prof(["--ram-cap", "160M", "--forbid-oom", "--max-rss-mb", "130"], code, d)
        assert rc0 == 0, o0
        r0 = d0["runs"][0]
        assert r0["cgroup_peak_mb"] is not None and float(r0["cgroup_peak_mb"]) >= 60.0, r0
        rc1, d1, o1 = run_prof(["--ram-cap", "160M", "--forbid-oom", "--max-rss-mb", "40"], code, d)
        assert rc1 == 1 and has_fail(d1, "max-rss-mb"), o1
        return f"cg_peak={r0['cgroup_peak_mb']} MB rss={r0['peak_rss_mb']} MB"

    def chk_warm(data: dict[str, Any], key: str) -> str:
        assert not data["runs"][0]["failures"], data
        return f"cold={data['runs'][0][key]} warm={data['runs'][1][key]}"

    def chk_orphans(data: dict[str, Any]) -> str:
        opids = data["runs"][0]["orphan_pids"]
        assert isinstance(opids, list) and len(opids) >= 1
        for pid in opids:
            assert_dead(int(pid))
        return f"orphans={opids} (cleaned)"

    def chk_oom(data: dict[str, Any], require_status: bool = False) -> str:
        r = data["runs"][0]
        assert r["oom_killed"] is True and int(r["cgroup_oom_kills"]) >= 1, r
        if require_status:
            assert r["status"] == "OOM_KILL", r
        return f"status={r['status']} oom_kills={r['cgroup_oom_kills']} cg_peak={r['cgroup_peak_mb']} MB"

    def chk_sig(sig: str, oom_false: bool = False) -> Callable[[dict[str, Any]], str]:
        def _fn(data: dict[str, Any]) -> str:
            r = data["runs"][0]
            assert r["signal_name"] == sig and r["status"] == sig and (not oom_false or r["oom_killed"] is False), r
            return f"status={r['status']} code={r['exit_code']}"
        return _fn

    def chk_timeout(pid_file: Path) -> Callable[[dict[str, Any]], str]:
        def _fn(data: dict[str, Any]) -> str:
            r = data["runs"][0]
            assert r["timed_out"] is True and r["status"] == "TIMEOUT", r
            if pid_file.is_file():
                cpid = int(pid_file.read_text().strip())
                pid_file.unlink(missing_ok=True)
                assert_dead(cpid)
            return f"status={r['status']} wall={r['wall_s']}s"
        return _fn

    f40_pid = d / "F40.pid"
    b15_ch = f"import os, time; f=open({str(d/'B15.bin')!r},'wb'); f.write(b'F'*(24<<20)); f.flush(); os.fsync(f.fileno()); f.close(); time.sleep(0.06)"
    e32_ch = "b = bytearray(128<<20)\nfor i in range(0, len(b), 4096): b[i] = 1"
    return [
        Case("A01", "A.HostRAM", "Steady RSS leak", ["--max-rss-mb", "60"],
             "import time\nc = [bytearray(10<<20) for _ in range(12)]\ntime.sleep(0.1)", ("max-rss-mb",),
             check=lambda x: f"peak_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A02", "A.HostRAM", "Transient mid-run RSS spike freed before exit", ["--max-rss-mb", "64"],
             "import mmap, time\nm=mmap.mmap(-1,128<<20); m[:]=b'\\x01'*(128<<20); time.sleep(0.12); m.close(); time.sleep(0.08)",
             ("max-rss-mb",), check=lambda x: f"peak_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A03", "A.HostRAM", "Zero-page touched vs untouched huge mmap", custom=a03),
        Case("A04", "A.HostRAM", "Forked child RSS spike (tree aggregation)", ["--max-rss-mb", "64"],
             f"import subprocess, sys; subprocess.check_call([sys.executable, '-c', {touch_ba(120)!r}])",
             ("max-rss-mb",), check=lambda x: f"tree_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A05", "A.HostRAM", "Multi-thread heap arena bloat", ["--max-rss-mb", "70"],
             "import threading, time\nbar=threading.Barrier(16)\ndef w():\n b=bytearray(8<<20)\n for i in range(0,len(b),4096): b[i]=1\n bar.wait(); time.sleep(0.12)\nts=[threading.Thread(target=w) for _ in range(16)]\nfor t in ts: t.start()\nfor t in ts: t.join()",
             ("max-rss-mb",), check=lambda x: f"mt_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A06", "A.HostRAM", "libc malloc without free across loop", ["--max-rss-mb", "64"],
             "import ctypes, time\nl=ctypes.CDLL('libc.so.6'); l.malloc.restype=ctypes.c_void_p\nfor _ in range(12): p=l.malloc(ctypes.c_size_t(10<<20)); assert p; ctypes.memset(p,7,10<<20)\ntime.sleep(0.1)",
             ("max-rss-mb",), check=lambda x: f"leak_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A07", "A.HostRAM", "Buffer copy amplification (2x peak)", ["--max-rss-mb", "120"],
             "import time; a=bytearray(80<<20); b=bytes(a); time.sleep(0.1); assert len(b)==len(a)",
             ("max-rss-mb",), check=lambda x: f"2x_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("A08", "A.HostRAM", "High private-dirty PSS bloat", ["--max-pss-mb", "55"], touch_ba(100),
             ("max-pss-mb",), check=lambda x: f"pss={x['runs'][0]['peak_pss_mb']} MB priv_dirty={x['runs'][0]['peak_private_dirty_mb']} MB"),
        Case("B09", "B.DiskIO", "#190 cold+warm cache rewrite bug", ["--repeat", "2", "--warm-max-write-mb", "2"],
             write_sync(d / "B09.bin", 20, "A"), ("warm-max-write-mb",), check=lambda x: chk_warm(x, "write_mb")),
        Case("B10", "B.DiskIO", "Large buffered write + fsync hitting SSD", ["--max-write-mb", "10"],
             write_sync(d / "B10.bin", 28, "B"), ("max-write-mb",), check=lambda x: f"write={x['runs'][0]['write_mb']} MB"),
        Case("B11", "B.DiskIO", "O_SYNC synchronous write storm", ["--max-write-mb", "4", "--max-syscw", "100"],
             f"import os\nfd=os.open({str(d/'B11.bin')!r},os.O_CREAT|os.O_WRONLY|os.O_TRUNC|os.O_SYNC,0o600)\nblk=b'C'*65536\nfor _ in range(160): os.write(fd,blk)\nos.close(fd)",
             ("max-write-mb", "max-syscw"), check=lambda x: f"write={x['runs'][0]['write_mb']} MB syscw={x['runs'][0]['syscw']}"),
        Case("B12", "B.DiskIO", "O_DIRECT aligned write storm", ["--max-write-mb", "6"],
             f"import mmap, os, time\nfd=os.open({str(d/'B12.bin')!r},os.O_CREAT|os.O_WRONLY|os.O_TRUNC|os.O_DIRECT,0o600)\nb=mmap.mmap(-1,1<<20); b[:]=b'D'*(1<<20)\nfor _ in range(16): os.write(fd,b)\nos.close(fd); b.close(); time.sleep(0.05)",
             ("max-write-mb",), check=lambda x: f"odirect_write={x['runs'][0]['write_mb']} MB"),
        Case("B13", "B.DiskIO", "Write-then-unlink temp spill file", ["--max-write-mb", "8", "--max-wchar-mb", "8"],
             f"import os, time\np={str(d/'B13.bin')!r}; fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_TRUNC,0o600)\nos.write(fd,b'E'*(24<<20)); os.unlink(p); time.sleep(0.08); os.close(fd)",
             ("max-write-mb", "max-wchar-mb"), check=lambda x: f"write={x['runs'][0]['write_mb']} MB cancelled={x['runs'][0]['cancelled_write_mb']} MB"),
        Case("B14", "B.DiskIO", "Tiny-write syscall storm (12k x 1B)", ["--max-syscw", "3000"],
             f"import os, time\nfd=os.open({str(d/'B14.bin')!r},os.O_CREAT|os.O_WRONLY|os.O_TRUNC,0o600)\nfor _ in range(12000): os.write(fd,b'x')\nos.close(fd); time.sleep(0.05)",
             ("max-syscw",), check=lambda x: f"syscw={x['runs'][0]['syscw']}"),
        Case("B15", "B.DiskIO", "Child process hidden disk write", ["--max-write-mb", "8"],
             f"import subprocess, sys; subprocess.check_call([sys.executable, '-c', {b15_ch!r}])",
             ("max-write-mb",), check=lambda x: f"child_write={x['runs'][0]['write_mb']} MB"),
        Case("B16", "B.DiskIO", "Repeated fdatasync latency stall", ["--max-wall-s", "0.20"],
             f"import os, time\nfd=os.open({str(d/'B16.bin')!r},os.O_CREAT|os.O_WRONLY|os.O_TRUNC,0o600); t0=time.monotonic()\nwhile time.monotonic()-t0<0.35: os.write(fd,b'G'*4096); os.fdatasync(fd)\nos.close(fd)",
             ("max-wall-s",), check=lambda x: f"wall={x['runs'][0]['wall_s']}s"),
        Case("C17", "C.Faults", "Random mmap major page faults (DONTNEED)", ["--max-major-faults", "5"],
             fadvise_code(d / "C17.bin", 16, "mm=mmap.mmap(fd,sz,access=mmap.ACCESS_READ); mm.madvise(mmap.MADV_RANDOM); rng=random.Random(42); s=sum(mm[rng.randrange(0,sz//4096)*4096] for _ in range(128)); mm.close(); os.close(fd); assert s>0"),
             ("max-major-faults",), prep=lambda: make_file(d / "C17.bin", 16, b"\x5a"), check=lambda x: f"majflt={x['runs'][0]['major_faults']}"),
        Case("C18", "C.Faults", "Sequential cold-file mmap major faults", ["--max-major-faults", "5"],
             fadvise_code(d / "C18.bin", 24, "mm=mmap.mmap(fd,sz,access=mmap.ACCESS_READ); s=sum(mm[o] for o in range(0,sz,524288)); mm.close(); os.close(fd); assert s>0"),
             ("max-major-faults",), prep=lambda: make_file(d / "C18.bin", 24, b"\x3c"), check=lambda x: f"majflt={x['runs'][0]['major_faults']}"),
        Case("C19", "C.Faults", "Warm-run mmap cache eviction regression", ["--repeat", "2", "--warm-max-major-faults", "2"],
             fadvise_code(d / "C19.bin", 16, "mm=mmap.mmap(fd,sz,access=mmap.ACCESS_READ); mm.madvise(mmap.MADV_RANDOM); s=sum(mm[o] for o in range(0,sz,65536)); mm.close(); os.close(fd); assert s>0"),
             ("warm-max-major-faults",), prep=lambda: make_file(d / "C19.bin", 16, b"\x7e"), check=lambda x: chk_warm(x, "major_faults")),
        Case("C20", "C.Faults", "Massive anonymous minor page fault storm", ["--max-minor-faults", "15000"],
             "b=bytearray(200<<20); b[::4096]=b'\\x01'*((200<<20)//4096)", ("max-minor-faults",), check=lambda x: f"minflt={x['runs'][0]['minor_faults']}"),
        Case("C21", "C.Faults", "Repeated mmap/munmap churn", ["--max-minor-faults", "15000"],
             "import mmap\nfor _ in range(400): m=mmap.mmap(-1,512<<10); m[::4096]=b'\\x01'*128; m.close()",
             ("max-minor-faults",), check=lambda x: f"churn_minflt={x['runs'][0]['minor_faults']}"),
        Case("C22", "C.Faults", "madvise(MADV_DONTNEED) re-fault storm", ["--max-minor-faults", "20000"],
             "import mmap\nsz=32<<20; m=mmap.mmap(-1,sz); p=b'\\x01'*(sz//4096)\nfor _ in range(6): m[::4096]=p; m.madvise(mmap.MADV_DONTNEED)\nm.close()",
             ("max-minor-faults",), check=lambda x: f"refault_minflt={x['runs'][0]['minor_faults']}"),
        Case("C23", "C.Faults", "Large physical disk pread storm", ["--max-read-mb", "8"],
             fadvise_code(d / "C23.bin", 28, "tot=sum(len(os.pread(fd,1<<20,o)) for o in range(0,sz,1<<20)); os.close(fd); time.sleep(0.05); assert tot==sz"),
             ("max-read-mb",), prep=lambda: make_file(d / "C23.bin", 28, b"\x99"), check=lambda x: f"read={x['runs'][0]['read_mb']} MB"),
        Case("D24", "D.Hygiene", "Unclosed file descriptor leak (200 files)", ["--max-fds", "100"],
             "import time\nfs=[open('/dev/null','rb') for _ in range(200)]; time.sleep(0.12)\nfor f in fs: f.close()",
             ("max-fds",), check=lambda x: f"peak_fds={x['runs'][0]['peak_fds']}"),
        Case("D25", "D.Hygiene", "Pipe FD leak (100 os.pipe)", ["--max-fds", "100"],
             "import os, time\nps=[os.pipe() for _ in range(100)]; time.sleep(0.12)\nfor r,w in ps: os.close(r); os.close(w)",
             ("max-fds",), check=lambda x: f"pipe_fds={x['runs'][0]['peak_fds']}"),
        Case("D26", "D.Hygiene", "Socketpair FD leak (100 socketpairs)", ["--max-fds", "100"],
             "import socket, time\nss=[socket.socketpair() for _ in range(100)]; time.sleep(0.12)\nfor a,b in ss: a.close(); b.close()",
             ("max-fds",), check=lambda x: f"sock_fds={x['runs'][0]['peak_fds']}"),
        Case("D27", "D.Hygiene", "VMA fragmentation leak (320 disjoint mmaps)", ["--max-vmas", "200"],
             "import mmap, time\nms=[mmap.mmap(-1,4096,prot=(mmap.PROT_READ if i%2==0 else mmap.PROT_READ|mmap.PROT_WRITE)) for i in range(320)]; time.sleep(0.12)\nfor m in ms: m.close()",
             ("max-vmas",), check=lambda x: f"peak_vmas={x['runs'][0]['peak_vmas']}"),
        Case("D28", "D.Hygiene", "Thread explosion (64 concurrent threads)", ["--max-threads", "32"],
             "import threading, time\nbar=threading.Barrier(64)\nts=[threading.Thread(target=lambda:(bar.wait(),time.sleep(0.12))) for _ in range(64)]\nfor t in ts: t.start()\nfor t in ts: t.join()",
             ("max-threads",), check=lambda x: f"peak_threads={x['runs'][0]['peak_threads']}"),
        Case("D29", "D.Hygiene", "Orphan background child surviving exit", ["--forbid-orphans"],
             "import subprocess, sys, time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); time.sleep(0.06)",
             ("forbid-orphans",), check=chk_orphans),
        Case("D30", "D.Hygiene", "Temp spill write + open FD leak combined", ["--max-fds", "100", "--max-write-mb", "6"],
             f"import os, tempfile, time\nfs=[]\nfor i in range(150):\n f=tempfile.NamedTemporaryFile(dir={str(d)!r},prefix='d30_',delete=False)\n if i<16: f.write(b'H'*(1<<20)); f.flush(); os.fsync(f.fileno())\n fs.append(f)\ntime.sleep(0.12)\nfor f in fs: n=f.name; f.close(); os.unlink(n)",
             ("max-fds", "max-write-mb"), check=lambda x: f"fds={x['runs'][0]['peak_fds']} write={x['runs'][0]['write_mb']} MB"),
        Case("E31", "E.Cgroup", "Parent allocation exceeding --ram-cap OOM kill", ["--ram-cap", "64M", "--forbid-oom"],
             "import time; time.sleep(0.04); b=bytearray(128<<20)\nfor i in range(0,len(b),4096): b[i]=1",
             ("forbid-oom",), check=lambda x: chk_oom(x, True)),
        Case("E32", "E.Cgroup", "Child process exceeding --ram-cap OOM kill", ["--ram-cap", "64M", "--forbid-oom"],
             f"import subprocess, sys, time; time.sleep(0.04); subprocess.run([sys.executable,'-c',{e32_ch!r}]); sys.exit(0)",
             ("forbid-oom",), check=chk_oom),
        Case("E33", "E.Cgroup", "Cgroup memory.peak measurement under --ram-cap", custom=e33),
        Case("E34", "E.Cgroup", "Disk write burst inside --ram-cap scope", ["--ram-cap", "256M", "--forbid-oom", "--max-write-mb", "8"],
             write_sync(d / "E34.bin", 24, "I", 0.06), ("max-write-mb",), check=lambda x: f"cg_scope_write={x['runs'][0]['write_mb']} MB"),
        Case("E35", "E.Cgroup", "SIGKILL clearly distinguished from OOM & OK", ["--forbid-nonzero"],
             "import os, signal; os.kill(os.getpid(), signal.SIGKILL)", ("forbid-nonzero",), check=chk_sig("SIGKILL", True)),
        Case("F36", "F.Crash", "SIGFPE divide-by-zero (#187 signal)", ["--forbid-nonzero"],
             "import os, signal; os.kill(os.getpid(), signal.SIGFPE)", ("forbid-nonzero",), check=chk_sig("SIGFPE")),
        Case("F37", "F.Crash", "SIGSEGV hardware null dereference", ["--forbid-nonzero"],
             "import ctypes; ctypes.c_int.from_address(0).value", ("forbid-nonzero",), check=chk_sig("SIGSEGV")),
        Case("F38", "F.Crash", "SIGABRT libc abort()", ["--forbid-nonzero"],
             "import ctypes; ctypes.CDLL('libc.so.6').abort()", ("forbid-nonzero",), check=chk_sig("SIGABRT")),
        Case("F39", "F.Crash", "Non-zero exit code (exit 1)", ["--forbid-nonzero"], "import sys; sys.exit(1)",
             ("forbid-nonzero",), check=lambda x: (assert_eq(x["runs"][0]["exit_code"], 1) or assert_eq(x["runs"][0]["status"], "EXIT(1)") or f"status={x['runs'][0]['status']}")),
        Case("F40", "F.Crash", "Hung process + child killed on --timeout-s", ["--timeout-s", "0.35"],
             f"import subprocess, sys, time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); open({str(f40_pid)!r},'w').write(str(p.pid)); time.sleep(30)",
             ("timeout-s",), check=chk_timeout(f40_pid)),
    ]


def assert_eq(a: Any, b: Any) -> str:
    assert a == b, f"{a!r} != {b!r}"
    return ""


def build_gpu_cases(d: Path, gpu_idx: int) -> list[Case]:
    gf = ["--gpu-index", str(gpu_idx)]

    def g50() -> str:
        ready, pidf = d / "G50.ready", d / "G50.pid"
        holder = cuda_code(
            f"p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(512<<20))==0\n"
            f"open({str(pidf)!r},'w').write(str(os.getpid())); open({str(ready)!r},'w').write('ok'); time.sleep(30)"
        )
        code = f"import os, subprocess, sys, time\nsubprocess.Popen([sys.executable,'-c',{holder!r}])\nfor _ in range(200):\n if os.path.exists({str(ready)!r}): break\n time.sleep(0.02)"
        try:
            rc, data, out = run_prof([*gf, "--max-vram-leak-mb", "100", "--forbid-orphans"], code, d, use_gpu=True)
            assert rc == 1 and has_fail(data, "max-vram-leak-mb") and has_fail(data, "forbid-orphans"), out
            r = data["runs"][0]
            return f"vram_leak={r['vram_leak_mb']} MiB orphans={r['orphan_pids']} (cleaned)"
        finally:
            if pidf.is_file():
                try:
                    os.kill(int(pidf.read_text().strip()), 9)
                except OSError:
                    pass
                pidf.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)

    g48_ch = cuda_code("p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(1024<<20))==0; time.sleep(0.25); rt.cudaFree(p)")
    return [
        Case("G41", "G.GPU", "Steady VRAM allocation exceeding --max-vram-mb", [*gf, "--max-vram-mb", "600"],
             cuda_code("p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(1024<<20))==0; time.sleep(0.25); rt.cudaFree(p)"),
             ("max-vram-mb",), gpu=True, check=lambda x: f"peak_vram={x['runs'][0]['peak_vram_mb']} MiB"),
        Case("G42", "G.GPU", "Transient mid-run VRAM spike freed before exit", [*gf, "--max-vram-mb", "1024"],
             cuda_code("p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(1536<<20))==0; time.sleep(0.30); assert rt.cudaFree(p)==0; time.sleep(0.20)"),
             ("max-vram-mb",), gpu=True, check=lambda x: f"peak_vram={x['runs'][0]['peak_vram_mb']} MiB leak={x['runs'][0]['vram_leak_mb']} MiB"),
        Case("G43", "G.GPU", "cudaMalloc OOM failure caught", [*gf, "--forbid-nonzero"],
             cuda_code("p=ctypes.c_void_p(); sys.exit(int(rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(256<<30))))"),
             ("forbid-nonzero",), gpu=True, check=lambda x: f"cuda_oom_rc={x['runs'][0]['exit_code']}"),
        Case("G44", "G.GPU", "VRAM fragmentation (50 x 32 MiB blocks)", [*gf, "--max-vram-mb", "1024"],
             cuda_code("ps=[]\nfor _ in range(50): p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(32<<20))==0; ps.append(p)\ntime.sleep(0.25)\nfor p in ps: rt.cudaFree(p)"),
             ("max-vram-mb",), gpu=True, check=lambda x: f"50x32MiB peak_vram={x['runs'][0]['peak_vram_mb']} MiB"),
        Case("G45", "G.GPU", "CUDA context + cuBLAS init overhead visibility", [*gf, "--max-vram-mb", "50"],
             cuda_code("assert rt.cudaFree(ctypes.c_void_p(0))==0\nfor n in ('libcublas.so','libcublas.so.12','libcublas.so.11'):\n try:\n  bl=ctypes.CDLL(n); h=ctypes.c_void_p()\n  if bl.cublasCreate_v2(ctypes.byref(h))==0: time.sleep(0.20); bl.cublasDestroy_v2(h); break\n except OSError: continue\nelse: time.sleep(0.20)"),
             ("max-vram-mb",), gpu=True, check=lambda x: f"ctx_vram={x['runs'][0]['peak_vram_mb']} MiB"),
        Case("G46", "G.GPU", "Pinned host memory (cudaHostAlloc) RSS spike", [*gf, "--max-rss-mb", "150"],
             cuda_code("p=ctypes.c_void_p(); assert rt.cudaHostAlloc(ctypes.byref(p),ctypes.c_size_t(256<<20),ctypes.c_uint(0))==0; ctypes.memset(p.value,1,256<<20); time.sleep(0.15); rt.cudaFreeHost(p)"),
             ("max-rss-mb",), gpu=True, check=lambda x: f"pinned_rss={x['runs'][0]['peak_rss_mb']} MB"),
        Case("G47", "G.GPU", "Pinned host memory hitting --ram-cap OOM", [*gf, "--ram-cap", "64M", "--forbid-oom", "--forbid-nonzero"],
             cuda_code("time.sleep(0.04); p=ctypes.c_void_p(); e=rt.cudaHostAlloc(ctypes.byref(p),ctypes.c_size_t(160<<20),ctypes.c_uint(0))\nif e==0: ctypes.memset(p.value,1,160<<20); rt.cudaFreeHost(p)\nsys.exit(int(e))"),
             expect_any=("forbid-oom", "forbid-nonzero"), gpu=True, check=lambda x: f"status={x['runs'][0]['status']} oom_kills={x['runs'][0]['cgroup_oom_kills']}"),
        Case("G48", "G.GPU", "Child GPU process VRAM spike (tree tracking)", [*gf, "--max-vram-mb", "600"],
             f"import subprocess, sys; subprocess.check_call([sys.executable,'-c',{g48_ch!r}])",
             ("max-vram-mb",), gpu=True, check=lambda x: f"child_vram={x['runs'][0]['peak_vram_mb']} MiB"),
        Case("G49", "G.GPU", "Simultaneous VRAM + host RAM + SSD write combo", [*gf, "--max-vram-mb", "600", "--max-rss-mb", "100", "--max-write-mb", "8"],
             cuda_code(f"gp=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(gp),ctypes.c_size_t(1024<<20))==0; ram=bytearray(160<<20); ram[::4096]=b'\\x01'*((160<<20)//4096)\nwith open({str(d/'G49.bin')!r},'wb') as f: f.write(b'Z'*(24<<20)); f.flush(); os.fsync(f.fileno())\ntime.sleep(0.25); rt.cudaFree(gp)"),
             ("max-vram-mb", "max-rss-mb", "max-write-mb"), gpu=True,
             check=lambda x: f"vram={x['runs'][0]['peak_vram_mb']} MiB rss={x['runs'][0]['peak_rss_mb']} MB write={x['runs'][0]['write_mb']} MB"),
        Case("G50", "G.GPU", "Persistent orphan GPU VRAM holder leak", custom=g50),
    ]


def build_controls(d: Path, use_gpu: bool, gpu_idx: int) -> list[Case]:
    n02_p = str(d / "N02.bin")
    n02_code = (
        f"import os, time\nif not os.path.exists({n02_p!r}):\n"
        f" with open({n02_p!r},'wb') as f: f.write(b'K'*(12<<20)); f.flush(); os.fsync(f.fileno())\n"
        f"else:\n with open({n02_p!r},'rb') as f: assert len(f.read())==(12<<20)\ntime.sleep(0.04)"
    )
    out = [
        Case("N01", "Control", "Clean CPU workload (0 false positives)",
             ["--max-wall-s", "5", "--max-rss-mb", "128", "--max-pss-mb", "128", "--max-major-faults", "0", "--max-minor-faults", "20000",
              "--max-write-mb", "1", "--max-fds", "64", "--max-vmas", "250", "--max-threads", "8", "--forbid-nonzero", "--forbid-oom", "--forbid-orphans"],
             "import time; x=sum(range(10000)); time.sleep(0.05); assert x>0",
             check=lambda x: f"rss={x['runs'][0]['peak_rss_mb']} MB write={x['runs'][0]['write_mb']} MB majflt={x['runs'][0]['major_faults']}"),
        Case("N02", "Control", "Clean cold+warm cached workload",
             ["--repeat", "2", "--warm-max-write-mb", "1", "--warm-max-major-faults", "0", "--forbid-nonzero"], n02_code,
             check=lambda x: f"cold_write={x['runs'][0]['write_mb']} MB warm_write={x['runs'][1]['write_mb']} MB"),
        Case("N03", "Control", "Clean --ram-cap 256M workload",
             ["--ram-cap", "256M", "--forbid-oom", "--forbid-nonzero", "--max-rss-mb", "128"], touch_ba(24, 0.06),
             check=lambda x: f"rss={x['runs'][0]['peak_rss_mb']} MB cg_peak={x['runs'][0]['cgroup_peak_mb']} MB"),
    ]
    if use_gpu:
        out.append(Case(
            "N04", "Control", "Clean GPU CUDA alloc/free within budget",
            ["--gpu-index", str(gpu_idx), "--max-vram-mb", "1500", "--max-vram-leak-mb", "32", "--forbid-oom", "--forbid-orphans", "--forbid-nonzero"],
            cuda_code("p=ctypes.c_void_p(); assert rt.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(256<<20))==0; time.sleep(0.15); assert rt.cudaFree(p)==0"),
            gpu=True, check=lambda x: f"vram={x['runs'][0]['peak_vram_mb']} MiB leak={x['runs'][0]['vram_leak_mb']} MiB",
        ))
    return out


def run_case(c: Case, d: Path) -> str:
    if c.custom is not None:
        return c.custom()
    if c.prep is not None:
        c.prep()
    try:
        rc, data, out = run_prof(list(c.flags), c.code, d, use_gpu=c.gpu)
        if c.expect or c.expect_any:
            assert rc == 1, out
            for needle in c.expect:
                assert has_fail(data, needle), out
            if c.expect_any:
                assert any(has_fail(data, n) for n in c.expect_any), out
        else:
            assert rc == 0 and data.get("passed") is True, out
        return c.check(data) if c.check else "ok"
    finally:
        (d / f"{c.cid}.bin").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify profile_mem.py detects 50 real OS/kernel/GPU bugs with 0 false positives.")
    ap.add_argument("--gpu", action="store_true", help="Include the 10 real CUDA/VRAM bug scenarios + GPU clean control")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for --gpu scenarios (default: 0)")
    args = ap.parse_args(argv)

    work_dir = Path(tempfile.mkdtemp(prefix="test_profile_mem_", dir=str(pick_disk_tmp())))
    t_all = time.monotonic()
    bugs = ctrls = bugs_ok = ctrls_ok = 0
    try:
        cases = build_host_cases(work_dir) + (build_gpu_cases(work_dir, args.gpu_index) if args.gpu else []) + build_controls(work_dir, args.gpu, args.gpu_index)
        for c in cases:
            t0 = time.monotonic()
            is_ctrl = c.cat == "Control"
            ctrls += int(is_ctrl)
            bugs += int(not is_ctrl)
            try:
                detail = run_case(c, work_dir)
                ctrls_ok += int(is_ctrl)
                bugs_ok += int(not is_ctrl)
                print(f"PASS  {c.cid} [{c.cat:<9s}] {c.name:<48s} {time.monotonic() - t0:5.2f}s  ({detail})", flush=True)
            except Exception as exc:
                print(f"FAIL  {c.cid} [{c.cat:<9s}] {c.name:<48s} {time.monotonic() - t0:5.2f}s  ({exc})", file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    fp = ctrls - ctrls_ok
    # Unit checks for parse_mib_spec, resolve_vram_leave_mib, --vram-balloon, and OOMPolicy=continue.
    import importlib.util
    spec = importlib.util.spec_from_file_location("profile_mem", Path(__file__).resolve().parent / "profile_mem.py")
    assert spec and spec.loader
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    assert pm.parse_mib_spec("12288") == 12288
    assert pm.parse_mib_spec("12G") == 12288
    assert pm.parse_mib_spec("12.5GiB") == 12800
    assert pm.parse_mib_spec("2048MB") == 2048
    p = pm.build_parser()
    ns = p.parse_args(["--vram-balloon", "12G", "--", "/bin/true"])
    assert pm.resolve_vram_leave_mib(ns) == 12288
    ns_conflict = p.parse_args(["--vram-balloon", "12G", "--vram-leave-mib", "8192", "--", "/bin/true"])
    try:
        pm.resolve_vram_leave_mib(ns_conflict)
        raise AssertionError("expected ValueError on conflicting --vram-balloon and --vram-leave-mib")
    except ValueError:
        pass
    wrapped, _ = pm.wrap_ram_cap(["/bin/true"], "16G", "user", "test.scope", Path("/tmp/snap"))
    assert "OOMPolicy=continue" in wrapped, wrapped

    print(f"\nSummary: {bugs_ok}/{bugs} real bugs detected, {ctrls_ok}/{ctrls} clean controls passed ({fp} false positives) in {time.monotonic() - t_all:.2f}s")
    return 0 if (bugs_ok == bugs and fp == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
