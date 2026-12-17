#!/usr/bin/env python
"""T7a J1: add the newly installed ONNX-export dependencies to repo/envs/requirements.lock.

The lock file is UTF-16 LE (BOM) with CRLF endings; this script preserves that exactly
and only inserts lines that are missing from the lock relative to
`pip freeze --exclude-editable`. Existing lines are never edited, reordered or removed.

Run: repo\\\\.venv\\\\Scripts\\\\python.exe code\\\\t7a_j1_update_lock.py [--check]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim\envs") / "requirements.lock"
PY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\.venv") / "Scripts" / "python.exe"
ENCODING = "utf-16-le"


def read_lock() -> list[str]:
    raw = LOCK.read_bytes()
    assert raw.startswith(b"\xff\xfe"), "lock file is expected to be UTF-16 LE with a BOM"
    text = raw.decode("utf-16")  # the codec consumes the BOM
    assert text.endswith("\r\n"), "lock file is expected to end with CRLF"
    return text[:-2].split("\r\n")


def freeze() -> list[str]:
    out = subprocess.run(
        [str(PY), "-m", "pip", "freeze", "--exclude-editable"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def write_lock(lines: list[str]) -> None:
    body = "\ufeff" + "\r\n".join(lines) + "\r\n"
    LOCK.write_bytes(body.encode(ENCODING))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report, do not write")
    args = ap.parse_args()

    cur = read_lock()
    frozen = freeze()
    cur_l = {ln.lower(): ln for ln in cur}
    frozen_l = {ln.lower(): ln for ln in frozen}
    missing = [ln for ln in frozen if ln.lower() not in cur_l]
    extra = [ln for ln in cur if ln.lower() not in frozen_l]
    print(f"lock lines={len(cur)} freeze lines={len(frozen)}")
    print(f"missing from lock ({len(missing)}): {missing}")
    print(f"in lock but not in freeze ({len(extra)}): {extra}")
    if extra:
        print("refusing to write: the lock contains packages absent from pip freeze")
        return 2
    if args.check:
        return 0

    def name_key(line: str) -> str:
        return line.split("==", 1)[0].strip().lower()

    merged = sorted(cur + missing, key=name_key)
    if [name_key(ln) for ln in merged] != [name_key(ln) for ln in frozen]:
        print("refusing to write: merged order/content does not match pip freeze")
        for ln in merged:
            print("  merged:", ln)
        return 3

    write_lock(merged)
    back = read_lock()
    print(f"wrote {LOCK} ({LOCK.stat().st_size} bytes); round-trip lines={len(back)}; identical={back == merged}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
