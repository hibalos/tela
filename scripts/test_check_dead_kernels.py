#!/usr/bin/env python3
"""Unit tests for scripts/check_dead_kernels.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_dead_kernels as cdk


def _build_synthetic_graph() -> list[cdk.MemberGraph]:
    nm_cli = """
Symbols from tela-cli[main.cpp.o]:
Name                  |   Value          | Class| Type             | Size             | Line | Section
main                  |0000000000000000  |   T  |              FUNC|0000000000000040  |      |.text
"""
    od_cli = """
main.cpp.o:     file format elf64-x86-64
RELOCATION RECORDS FOR [.text]:
0000000000000010 R_X86_64_PLT32 live_wrapper-0x0000000000000004
0000000000000020 R_X86_64_PC32  _ZTV9LiveModel+0x0000000000000010
"""
    cli_members = cdk.parse_nm_sysv(nm_cli, "tela-cli")
    cdk.parse_objdump_relocs(od_cli, cli_members)

    nm_model = """
Symbols from libtela_h3.a[fake.cpp.o]:
Name                  |   Value          | Class| Type             | Size             | Line | Section
_ZTV9LiveModel        |0000000000000000  |   V  |            OBJECT|0000000000000020  |      |.data.rel.ro
_ZN9LiveModel4stepEv  |0000000000000000  |   T  |              FUNC|0000000000000030  |      |.text
"""
    od_model = """
fake.cpp.o:     file format elf64-x86-64
RELOCATION RECORDS FOR [.data.rel.ro]:
0000000000000010 R_X86_64_64    _ZN9LiveModel4stepEv
RELOCATION RECORDS FOR [.text]:
0000000000000010 R_X86_64_PLT32 vtable_wrapper-0x0000000000000004
"""
    model_members = cdk.parse_nm_sysv(nm_model, "libtela_h3.a")
    cdk.parse_objdump_relocs(od_model, model_members)

    nm_cu = """
Symbols from libtela_kernels.a[ops.cu.o]:
Name                                    |   Value          | Class| Type             | Size             | Line | Section
_ZL24__sti____cudaRegisterAllv          |0000000000000000  |   t  |              FUNC|0000000000000100  |      |.text.startup
live_kernel                             |0000000000000100  |   T  |              FUNC|0000000000000040  |      |.text
vtable_kernel                           |0000000000000140  |   T  |              FUNC|0000000000000040  |      |.text
dead_kernel                             |0000000000000180  |   T  |              FUNC|0000000000000040  |      |.text
orphan_kernel                           |00000000000001c0  |   T  |              FUNC|0000000000000040  |      |.text
__device_stub__live_kernel              |0000000000000200  |   T  |              FUNC|0000000000000040  |      |.text
__device_stub__dead_kernel              |0000000000000240  |   T  |              FUNC|0000000000000040  |      |.text
live_wrapper                            |0000000000000280  |   T  |              FUNC|0000000000000040  |      |.text
vtable_wrapper                          |00000000000002c0  |   T  |              FUNC|0000000000000040  |      |.text
dead_wrapper                            |0000000000000300  |   T  |              FUNC|0000000000000040  |      |.text
"""
    od_cu = """
ops.cu.o:     file format elf64-x86-64
RELOCATION RECORDS FOR [.init_array]:
0000000000000000 R_X86_64_64    _ZL24__sti____cudaRegisterAllv
RELOCATION RECORDS FOR [.text.startup]:
0000000000000010 R_X86_64_PC32  live_kernel-0x0000000000000004
0000000000000020 R_X86_64_PC32  vtable_kernel-0x0000000000000004
0000000000000030 R_X86_64_PC32  dead_kernel-0x0000000000000004
0000000000000040 R_X86_64_PC32  orphan_kernel-0x0000000000000004
RELOCATION RECORDS FOR [.text]:
0000000000000210 R_X86_64_PC32  live_kernel-0x0000000000000004
0000000000000250 R_X86_64_PC32  dead_kernel-0x0000000000000004
0000000000000290 R_X86_64_PLT32 __device_stub__live_kernel-0x0000000000000004
00000000000002d0 R_X86_64_PC32  vtable_kernel-0x0000000000000004
0000000000000310 R_X86_64_PLT32 __device_stub__dead_kernel-0x0000000000000004
"""
    cu_members = cdk.parse_nm_sysv(nm_cu, "libtela_kernels.a")
    cdk.parse_objdump_relocs(od_cu, cu_members)

    return [*cli_members.values(), *model_members.values(), *cu_members.values()]


def test_sti_immunity_and_dead_detection() -> None:
    members = _build_synthetic_graph()
    dead, stats = cdk.analyze_reachability(members)
    assert stats["total_kernel_instantiations"] == 4, stats
    dead_map = {r.canonical_key: r for r in dead}
    expected_keys = {
        "libtela_kernels.a:ops.cu.o:dead_kernel",
        "libtela_kernels.a:ops.cu.o:orphan_kernel",
    }
    assert set(dead_map) == expected_keys, f"unexpected dead set: {dead_map}"
    assert dead_map["libtela_kernels.a:ops.cu.o:dead_kernel"].dead_wrappers == ["dead_wrapper"]
    assert dead_map["libtela_kernels.a:ops.cu.o:orphan_kernel"].dead_wrappers == []


def test_allowlist_and_stale_detection() -> None:
    members = _build_synthetic_graph()
    dead, _ = cdk.analyze_reachability(members)

    new_dead, stale = cdk.evaluate_allowlist(dead, {}, has_120a=False)
    assert len(new_dead) == 2 and stale == []

    exact = {
        "libtela_kernels.a:ops.cu.o:dead_kernel": {"reason": "test-only", "arch": "all"},
        "libtela_kernels.a:ops.cu.o:orphan_kernel": {"reason": "test-only", "arch": "all"},
        "libtela_kernels.a:ops_120a.cu.o:sm120_only_kernel": {"reason": "120a", "arch": "sm120a"},
    }
    new_dead, stale = cdk.evaluate_allowlist(dead, exact, has_120a=False)
    assert new_dead == [] and stale == [], (new_dead, stale)

    new_dead, stale = cdk.evaluate_allowlist(dead, exact, has_120a=True)
    assert new_dead == [] and stale == ["libtela_kernels.a:ops_120a.cu.o:sm120_only_kernel"], stale

    with_non120 = dict(exact)
    with_non120["shared:demo::nvfp4_only"] = {"reason": "120a caller", "arch": "non_sm120a"}
    _, stale_non120_on_89 = cdk.evaluate_allowlist(dead, with_non120, has_120a=False)
    assert stale_non120_on_89 == ["shared:demo::nvfp4_only"], stale_non120_on_89
    _, stale_non120_on_120 = cdk.evaluate_allowlist(dead, with_non120, has_120a=True)
    assert "shared:demo::nvfp4_only" not in stale_non120_on_120, stale_non120_on_120

    with_stale = dict(exact)
    with_stale["libtela_kernels.a:ops.cu.o:live_kernel"] = {"reason": "retired", "arch": "all"}
    new_dead, stale = cdk.evaluate_allowlist(dead, with_stale, has_120a=False)
    assert new_dead == [] and stale == ["libtela_kernels.a:ops.cu.o:live_kernel"], stale

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "allow.json"
        p.write_text(json.dumps({"allow": {"a:b:c": "note", "d:e:f": {"reason": "x", "arch": "sm120a"}}}), encoding="utf-8")
        loaded = cdk.load_allowlist(p)
        assert loaded == {
            "a:b:c": {"reason": "note", "arch": "all"},
            "d:e:f": {"reason": "x", "arch": "sm120a"},
        }, loaded


def test_canonical_demangled_base() -> None:
    cases = {
        "void tela::linear::int4::(anonymous namespace)::gemm_swiglu_quant128_kernel(int const*, long*)": "gemm_swiglu_quant128_kernel",
        "void tela::attn::(anonymous namespace)::dense_kernel<true, 128>(unsigned char const*)": "dense_kernel",
        "tela::models::h3::kernels::video_vae_patch_kernel(__nv_bfloat16 const*)": "video_vae_patch_kernel",
    }
    for raw, want in cases.items():
        got = cdk._canonical_demangled_base(raw)
        assert got == want, f"{raw!r} -> {got!r} != {want!r}"


def test_duplicate_archive_member_isolation() -> None:
    nm_out = "\n".join([
        "Symbols from libtela_kernels.a[route.cu.o]:",
        "Name | Value | Class | Type | Size | Line | Section",
        "__sti____cudaRegisterAll | 0000000000000000 | t | FUNC | 00000010 | | .text.startup",
        "spark_route_kernel | 0000000000000000 | t | FUNC | 00000020 | | .text",
        "spark_route | 0000000000000020 | T | FUNC | 00000020 | | .text",
        "Symbols from libtela_kernels.a[route.cu.o]:",
        "Name | Value | Class | Type | Size | Line | Section",
        "__sti____cudaRegisterAll | 0000000000000000 | t | FUNC | 00000010 | | .text.startup",
        "moe_dead_kernel | 0000000000000000 | t | FUNC | 00000020 | | .text",
        "moe_dead_wrapper | 0000000000000020 | T | FUNC | 00000020 | | .text",
    ])
    members = cdk.parse_nm_sysv(nm_out, "libtela_kernels.a")
    assert set(members.keys()) == {"route.cu.o", "route.cu.o#1"}, members.keys()

    disasm_out = "\n".join([
        "route.cu.o:     file format elf64-x86-64",
        "Disassembly of section .text.startup:",
        "0000000000000000 <__sti____cudaRegisterAll>:",
        "  0: lea spark_route_kernel(%rip),%rdi",
        "        0: R_X86_64_PC32 spark_route_kernel-0x4",
        "Disassembly of section .text:",
        "0000000000000020 <spark_route>:",
        "  20: call 0 <spark_route_kernel>",
        "",
        "route.cu.o:     file format elf64-x86-64",
        "Disassembly of section .text.startup:",
        "0000000000000000 <__sti____cudaRegisterAll>:",
        "  0: lea moe_dead_kernel(%rip),%rdi",
        "        0: R_X86_64_PC32 moe_dead_kernel-0x4",
        "Disassembly of section .text:",
        "0000000000000020 <moe_dead_wrapper>:",
        "  20: call 0 <moe_dead_kernel>",
    ])
    cdk.parse_objdump_disasm(disasm_out, members)
    cli = cdk.MemberGraph(unit_id="tela-cli:main.cpp.o", archive_name="tela-cli", member_name="main.cpp.o")
    cli.symbols["main"] = cdk.SymInfo("main", ".text", 0, 16, "FUNC", "GLOBAL")
    cli.edges["main"].add("spark_route")
    dead, _ = cdk.analyze_reachability(list(members.values()) + [cli])
    assert [d.canonical_key for d in dead] == ["libtela_kernels.a:route.cu.o:moe_dead_kernel"], dead


def main() -> int:
    test_sti_immunity_and_dead_detection()
    test_allowlist_and_stale_detection()
    test_canonical_demangled_base()
    test_duplicate_archive_member_isolation()
    print("test_check_dead_kernels OK (4/4 tests passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
