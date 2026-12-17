# -*- coding: utf-8 -*-
"""Local CI for the otus-fastsim skeleton (T5 F8).

Runs four steps in order: unit tests, data tests, ONNX consistency, and the
paper-number check.  Each step prints PASS or FAIL with its wall-clock time;
the summary lists all four and the exit code is non-zero when any step failed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT.parent


def run_step(name: str, cmd: list[str]) -> dict:
    print("=" * 70, flush=True)
    print("[step] %s" % name, flush=True)
    print("[cmd]  %s" % " ".join(cmd), flush=True)
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True)
    elapsed = time.perf_counter() - start
    ok = proc.returncode == 0
    print(
        "[%s] %s (%.1f s, exit %d)" % ("PASS" if ok else "FAIL", name, elapsed, proc.returncode),
        flush=True,
    )
    return {"name": name, "ok": ok, "seconds": round(elapsed, 2), "exit": proc.returncode}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", default=None, help="LaTeX file for the number check")
    args = ap.parse_args(argv)

    py = sys.executable
    steps = [
        run_step("unit", [py, "-m", "pytest", "-q", "-m", "not data and not onnx", "tests/unit"]),
        run_step("data", [py, "-m", "pytest", "-q", "-m", "data", "tests/data"]),
        run_step("onnx", [py, "-m", "pytest", "-q", "-m", "onnx", "tests/unit"]),
    ]
    number_cmd = [py, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\tools") / "check_numbers.py")]
    if args.paper:
        number_cmd += ["--paper", args.paper]
    steps.append(run_step("numbers", number_cmd))

    print("=" * 70, flush=True)
    print("summary:", flush=True)
    for s in steps:
        print(
            "  %-8s %s  (%s s, exit %s)"
            % (s["name"], "PASS" if s["ok"] else "FAIL", s["seconds"], s["exit"]),
            flush=True,
        )
    failed = [s["name"] for s in steps if not s["ok"]]
    if failed:
        print("FAILED steps: " + ", ".join(failed), flush=True)
        return 1
    print("all steps passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
