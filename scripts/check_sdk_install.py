#!/usr/bin/env python3
"""Install Tela C11/C++ SDK (libtela + libtela_w4a4) into a prefix and compile+link+run an isolated consumer."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSUMER_CMAKE = """\
cmake_minimum_required(VERSION 3.24)
project(tela_sdk_consumer LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_library(TELA_LIB NAMES tela REQUIRED PATHS "${TELA_PREFIX}/lib" "${TELA_PREFIX}/bin" NO_DEFAULT_PATH)
find_library(TELA_W4A4_LIB NAMES tela_w4a4 REQUIRED PATHS "${TELA_PREFIX}/lib" "${TELA_PREFIX}/bin" NO_DEFAULT_PATH)

add_executable(consumer_c main.c)
target_include_directories(consumer_c PRIVATE "${TELA_PREFIX}/include")
target_link_libraries(consumer_c PRIVATE "${TELA_LIB}" "${TELA_W4A4_LIB}")

add_executable(consumer_cxx main.cpp)
target_include_directories(consumer_cxx PRIVATE "${TELA_PREFIX}/include")
target_link_libraries(consumer_cxx PRIVATE "${TELA_LIB}" "${TELA_W4A4_LIB}")

if(MSVC)
  target_compile_options(consumer_c PRIVATE /W4 /WX /utf-8)
  target_compile_options(consumer_cxx PRIVATE /W4 /WX /utf-8 /Zc:__cplusplus)
else()
  target_compile_options(consumer_c PRIVATE -Wall -Wextra -Werror)
  target_compile_options(consumer_cxx PRIVATE -Wall -Wextra -Werror)
endif()
"""

CONSUMER_C = """\
#include "tela/engine.h"
#include "tela/w4a4_c.h"

#include <stdio.h>

int main(void) {
    if (tela_abi_version() != TELA_ABI_VERSION) return 1;
    if (tela_w4a4_abi_version() != TELA_W4A4_ABI_VERSION) return 2;
    if (tela_inputs_bytes() != sizeof(tela_inputs)) return 3;
    if (tela_outputs_bytes() != sizeof(tela_outputs)) return 4;
    printf("tela_sdk_c11_ok abi=%u w4a4=%u\\n",
           (unsigned)tela_abi_version(), (unsigned)tela_w4a4_abi_version());
    return 0;
}
"""

CONSUMER_CXX = """\
#include "tela/engine.h"
#include "tela/w4a4_c.h"

#include <cstdio>

int main() {
    if (tela_abi_version() != TELA_ABI_VERSION) return 1;
    if (tela_w4a4_abi_version() != TELA_W4A4_ABI_VERSION) return 2;
    if (tela_inputs_bytes() != sizeof(tela_inputs)) return 3;
    if (tela_outputs_bytes() != sizeof(tela_outputs)) return 4;
    std::printf("tela_sdk_cxx20_ok abi=%u w4a4=%u\\n",
                static_cast<unsigned>(tela_abi_version()),
                static_cast<unsigned>(tela_w4a4_abi_version()));
    return 0;
}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Tela CMake install() & downstream C11/C++20 SDK consumer")
    ap.add_argument("--build", required=True, help="Configured & built Tela CMake build directory")
    ap.add_argument("--prefix", default=None, help="Install prefix (default: temporary directory)")
    ap.add_argument("--keep", action="store_true", help="Do not delete prefix/consumer dir after run")
    args = ap.parse_args(argv)

    build_dir = Path(args.build).resolve()
    if not build_dir.is_dir():
        print(f"error: build directory not found: {build_dir}", file=sys.stderr)
        return 2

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

        (consumer_src / "CMakeLists.txt").write_text(CONSUMER_CMAKE, encoding="utf-8")
        (consumer_src / "main.c").write_text(CONSUMER_C, encoding="utf-8")
        (consumer_src / "main.cpp").write_text(CONSUMER_CXX, encoding="utf-8")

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
        print(f"SDK INSTALL CHECK OK ({len(installed_headers)} headers): {' | '.join(outputs)}")
        return 0
    finally:
        if tmp_ctx is not None and not args.keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
