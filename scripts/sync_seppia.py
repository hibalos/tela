#!/usr/bin/env python3
"""Copy 1:1 vendored files from a local sfumato-ai/seppia checkout and verify SHA-256 sync."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from verify_seppia_sync import DEFAULT_MANIFEST, ROOT, parse_manifest, sha256_file, verify


def sync_manifest(
    root: Path,
    manifest_path: Path,
    seppia_dir: Path,
    update: bool,
    prefixes: list[str] | None = None,
) -> int:
    try:
        entries = parse_manifest(manifest_path)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if prefixes:
        entries = [e for e in entries if any(e[1].startswith(p) for p in prefixes)]
        if not entries:
            print(f"FAIL: no entries match prefixes {prefixes}", file=sys.stderr)
            return 1

    updated_digests: dict[str, str] = {}
    for _, tela_rel, seppia_rel in entries:
        if not seppia_rel:
            print(f"FAIL: missing seppia upstream path for {tela_rel}", file=sys.stderr)
            return 1
        src = seppia_dir / seppia_rel
        if not src.is_file():
            print(f"FAIL: missing upstream seppia file: {src}", file=sys.stderr)
            return 1
        dst = root / tela_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if update:
            updated_digests[tela_rel] = sha256_file(dst)

    if update:
        out_lines: list[str] = []
        for raw in manifest_path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                out_lines.append(raw)
                continue
            parts = stripped.split()
            tela_rel = parts[1]
            if tela_rel in updated_digests:
                out_lines.append(f"{updated_digests[tela_rel]}  {tela_rel}  {parts[2]}")
            else:
                out_lines.append(raw)
        manifest_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    count, errors = verify(root, manifest_path, seppia_dir, prefixes)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    mode = "synced+updated" if update else "synced"
    print(f"OK: {mode} and verified {count} seppia files from {seppia_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sync 1:1 vendored files from sfumato-ai/seppia.")
    ap.add_argument("--seppia-dir", type=Path, required=True, help="Local seppia checkout path")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to seppia.sha256 manifest (default: <root>/native/third_party/seppia.sha256)",
    )
    ap.add_argument(
        "--prefix",
        action="append",
        default=None,
        help="Optional tela-path prefix filter (repeatable), e.g. native/third_party/seppia/",
    )
    ap.add_argument(
        "--update",
        action="store_true",
        help="Refresh SHA-256 digests in seppia.sha256 from the copied upstream files",
    )
    args = ap.parse_args(argv)
    root = args.root.resolve()
    manifest = args.manifest if args.manifest is not None else (root / DEFAULT_MANIFEST)
    if not manifest.is_absolute():
        manifest = (root / manifest).resolve()
    return sync_manifest(root, manifest, args.seppia_dir.resolve(), args.update, args.prefix)


if __name__ == "__main__":
    raise SystemExit(main())
