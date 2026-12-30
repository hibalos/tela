#!/usr/bin/env python3
"""Install Tela C11/C++20 SDK (libtela + libtela_w4a4) into a prefix and verify headers, CRT guards & isolated consumer."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract  # noqa: E402

ROOT = gate_contract.ROOT


def consumer_cmake(*, include_nominmax_tu: bool = True, use_find_package: bool = False) -> str:
    cxx_sources = "main.cpp nominmax_abi.cpp" if include_nominmax_tu else "main.cpp"
    find_pkg = "\nfind_package(Tela REQUIRED)\n" if use_find_package else "\n"
    return f"""\
cmake_minimum_required(VERSION 3.24)
project(tela_sdk_consumer LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
{find_pkg}find_library(TELA_LIB NAMES tela REQUIRED PATHS "${{TELA_PREFIX}}/lib" "${{TELA_PREFIX}}/bin" NO_DEFAULT_PATH)
find_library(TELA_W4A4_LIB NAMES tela_w4a4 REQUIRED PATHS "${{TELA_PREFIX}}/lib" "${{TELA_PREFIX}}/bin" NO_DEFAULT_PATH)

add_executable(consumer_c main.c)
target_include_directories(consumer_c PRIVATE "${{TELA_PREFIX}}/include")
target_link_libraries(consumer_c PRIVATE "${{TELA_LIB}}" "${{TELA_W4A4_LIB}}")

add_executable(consumer_cxx {cxx_sources})
target_include_directories(consumer_cxx PRIVATE "${{TELA_PREFIX}}/include")
target_link_libraries(consumer_cxx PRIVATE "${{TELA_LIB}}" "${{TELA_W4A4_LIB}}")

if(MSVC)
  target_compile_options(consumer_c PRIVATE /W4 /WX /utf-8)
  target_compile_options(consumer_cxx PRIVATE /W4 /WX /utf-8 /Zc:__cplusplus /we4062)
else()
  target_compile_options(consumer_c PRIVATE -Wall -Wextra -Werror)
  target_compile_options(consumer_cxx PRIVATE -Wall -Wextra -Werror -Werror=switch)
endif()
"""


def build_consumer_c(headers: list[str]) -> str:
    includes = "\n".join(f'#include "tela/{h}"' for h in headers)
    return f"""\
{includes}

#include <stdio.h>

int main(void) {{
    if (tela_abi_version() != TELA_ABI_VERSION) return 1;
    if (tela_w4a4_abi_version() != TELA_W4A4_ABI_VERSION) return 2;
    if (tela_inputs_bytes() != sizeof(tela_inputs)) return 3;
    if (tela_outputs_bytes() != sizeof(tela_outputs)) return 4;
    printf("tela_sdk_c11_ok abi=%u w4a4=%u\\n",
           (unsigned)tela_abi_version(), (unsigned)tela_w4a4_abi_version());
    return 0;
}}
"""


def build_consumer_cpp(headers: list[str], *, call_nominmax_check: bool = True) -> str:
    includes = "\n".join(f'#include "tela/{h}"' for h in headers)
    nominmax_decl = "int verify_nominmax_abi();\n" if call_nominmax_check else ""
    nominmax_call = "    if (const int rc = verify_nominmax_abi(); rc != 0) return rc;\n" if call_nominmax_check else ""
    return f"""\
{includes}

#include <cstdio>

{nominmax_decl}int main() {{
{nominmax_call}    if (tela_abi_version() != TELA_ABI_VERSION) return 1;
    if (tela_w4a4_abi_version() != TELA_W4A4_ABI_VERSION) return 2;
    if (tela_inputs_bytes() != sizeof(tela_inputs)) return 3;
    if (tela_outputs_bytes() != sizeof(tela_outputs)) return 4;
    std::printf("tela_sdk_cxx20_ok abi=%u w4a4=%u\\n",
                static_cast<unsigned>(tela_abi_version()),
                static_cast<unsigned>(tela_w4a4_abi_version()));
    return 0;
}}
"""


def build_nominmax_cpp(headers: list[str]) -> str:
    includes = "\n".join(f'#include "tela/{h}"' for h in headers)
    return f"""\
#if defined(_WIN32)
#ifdef NOMINMAX
#undef NOMINMAX
#endif
#include <windows.h>
#if !defined(min) || !defined(max)
#error "Expected <windows.h> without NOMINMAX to define min/max macros"
#endif
#else
#include <cstddef>
#include <cstdint>
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

{includes}

#undef min
#undef max

int verify_nominmax_abi() {{
    if (tela_abi_version() != TELA_ABI_VERSION) return 11;
    if (tela_w4a4_abi_version() != TELA_W4A4_ABI_VERSION) return 12;
    return 0;
}}
"""


def find_installed_config(install_prefix: Path) -> Path | None:
    for libdir in ("lib", "lib64"):
        cand = install_prefix / libdir / "cmake" / "Tela" / "TelaConfig.cmake"
        if cand.is_file():
            return cand
    found = sorted(install_prefix.rglob("TelaConfig.cmake"))
    return found[0] if found else None


def verify_build_cache_crt(build_dir: Path) -> list[str]:
    """Fail closed if a Windows CMake build directory was configured with static /MT CRT."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return []
    text = cache.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    if re.search(r"^TELA_STATIC_CRT:[^=]*=(?:ON|1|TRUE)\s*$", text, re.M | re.IGNORECASE):
        errors.append(f"{cache}: SDK built with TELA_STATIC_CRT=ON (/MT)")
    m_rt = re.search(r"^CMAKE_MSVC_RUNTIME_LIBRARY:[^=]*=(.+)$", text, re.M)
    if m_rt:
        rt_val = m_rt.group(1).strip()
        if "MultiThreaded" in rt_val and "DLL" not in rt_val:
            errors.append(f"{cache}: SDK built with static CRT CMAKE_MSVC_RUNTIME_LIBRARY={rt_val!r} (/MT)")
    for m_fl in re.finditer(r"^CMAKE_(?:C|CXX)_FLAGS(?:_RELEASE)?:[^=]*=(.*)$", text, re.M):
        if re.search(r"(?:^|\s)[-/]MTd?(?:\s|$)", m_fl.group(1)):
            errors.append(f"{cache}: SDK built with /MT flag in {m_fl.group(0).split(':', 1)[0]}")
    return errors


def check_windows_mt_rejection(work_root: Path, install_prefix: Path, consumer_src: Path) -> None:
    mt_src = work_root / "consumer_mt_reject_src"
    if mt_src.exists():
        shutil.rmtree(mt_src)
    mt_src.mkdir(parents=True, exist_ok=True)
    (mt_src / "CMakeLists.txt").write_text(
        consumer_cmake(include_nominmax_tu=False, use_find_package=True),
        encoding="utf-8",
    )
    for fname in ("main.c", "main.cpp"):
        src_f = consumer_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, mt_src / fname)
        else:
            (mt_src / fname).write_text("int main(void) { return 0; }\n", encoding="utf-8")

    for label, extra_flag in (
        ("runtime_lib", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"),
        ("cxx_flags", "-DCMAKE_CXX_FLAGS=/MT"),
    ):
        mt_bld = work_root / f"consumer_mt_reject_{label}_bld"
        if mt_bld.exists():
            shutil.rmtree(mt_bld)
        res = subprocess.run(
            [
                "cmake",
                "-S",
                str(mt_src),
                "-B",
                str(mt_bld),
                f"-DCMAKE_PREFIX_PATH={install_prefix}",
                f"-DTELA_PREFIX={install_prefix.as_posix()}",
                "-DCMAKE_BUILD_TYPE=Release",
                extra_flag,
            ],
            capture_output=True,
            text=True,
        )
        log = res.stdout + res.stderr
        if res.returncode == 0 or "LNK2038" not in log:
            raise RuntimeError(
                f"expected TelaConfig.cmake to reject {extra_flag} consumer with LNK2038 diagnostic, "
                f"got rc={res.returncode}: {log}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Tela CMake install() & downstream C11/C++20 SDK consumer")
    ap.add_argument("--build", required=True, help="Configured & built Tela CMake build directory")
    ap.add_argument("--prefix", default=None, help="Install prefix (default: temporary directory)")
    ap.add_argument("--keep", action="store_true", help="Do not delete prefix/consumer dir after run")
    ap.add_argument(
        "--require-cmake-config",
        action="store_true",
        help="Fail closed if installed TelaConfig.cmake is absent",
    )
    args = ap.parse_args(argv)

    build_dir = Path(args.build).resolve()
    if not build_dir.is_dir():
        print(f"error: build directory not found: {build_dir}", file=sys.stderr)
        return 2

    cache_crt_errors = verify_build_cache_crt(build_dir)
    if cache_crt_errors:
        print("error: SDK build CRT violations:", file=sys.stderr)
        for err in cache_crt_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    tmp_ctx = tempfile.TemporaryDirectory(prefix="tela_sdk_check_") if not args.prefix else None
    work_root = Path(args.prefix).resolve() if args.prefix else Path(tmp_ctx.name)
    install_prefix = work_root / "prefix"
    consumer_src = work_root / "consumer_src"
    consumer_bld = work_root / "consumer_bld"

    try:
        if install_prefix.exists():
            shutil.rmtree(install_prefix)
        install_prefix.mkdir(parents=True, exist_ok=True)
        consumer_src.mkdir(parents=True, exist_ok=True)
        if consumer_bld.exists():
            shutil.rmtree(consumer_bld)

        subprocess.run(
            ["cmake", "--install", str(build_dir), "--config", "Release", "--prefix", str(install_prefix)],
            check=True,
        )

        inc_dir = install_prefix / "include" / "tela"
        installed_headers = sorted(p.name for p in inc_dir.glob("*.h"))
        source_headers = sorted(p.name for p in (ROOT / "native" / "include" / "tela").glob("*.h"))
        if installed_headers != source_headers or not installed_headers:
            print(
                f"error: installed header mismatch: installed={installed_headers} vs source={source_headers}",
                file=sys.stderr,
            )
            return 1

        hdr_errors = gate_contract.scan_public_headers(inc_dir)
        if hdr_errors:
            print("error: installed public SDK header ABI violations:", file=sys.stderr)
            for err in hdr_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        cfg_path = find_installed_config(install_prefix)
        if cfg_path is None:
            if args.require_cmake_config:
                print(f"error: installed TelaConfig.cmake not found under {install_prefix}", file=sys.stderr)
                return 1
        else:
            cfg_errors = gate_contract.verify_sdk_config_crt_guard(cfg_path)
            if cfg_errors:
                print("error: installed TelaConfig.cmake CRT guard violations:", file=sys.stderr)
                for err in cfg_errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1

        (consumer_src / "CMakeLists.txt").write_text(
            consumer_cmake(use_find_package=(cfg_path is not None)), encoding="utf-8"
        )
        (consumer_src / "main.c").write_text(build_consumer_c(installed_headers), encoding="utf-8")
        (consumer_src / "main.cpp").write_text(build_consumer_cpp(installed_headers), encoding="utf-8")
        (consumer_src / "nominmax_abi.cpp").write_text(build_nominmax_cpp(installed_headers), encoding="utf-8")

        subprocess.run(
            [
                "cmake",
                "-S",
                str(consumer_src),
                "-B",
                str(consumer_bld),
                f"-DTELA_PREFIX={install_prefix.as_posix()}",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(consumer_bld), "--config", "Release", "--parallel"],
            check=True,
        )

        env = dict(os.environ)
        lib_dir = str(install_prefix / "lib")
        bin_dir = str(install_prefix / "bin")
        if sys.platform == "win32":
            env["PATH"] = f"{bin_dir};{lib_dir};{env.get('PATH', '')}"
        else:
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

        outputs: list[str] = []
        for stem in ("consumer_c", "consumer_cxx"):
            exe = consumer_bld / (f"{stem}.exe" if sys.platform == "win32" else stem)
            if not exe.is_file():
                exe = consumer_bld / "Release" / (f"{stem}.exe" if sys.platform == "win32" else stem)
            proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True, env=env)
            outputs.append(proc.stdout.strip())

        if sys.platform == "win32" and cfg_path is not None:
            check_windows_mt_rejection(work_root, install_prefix, consumer_src)

        print(f"SDK INSTALL CHECK OK ({len(installed_headers)} headers, nominmax+crt_guard): {' | '.join(outputs)}")
        return 0
    finally:
        if tmp_ctx is not None and not args.keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
