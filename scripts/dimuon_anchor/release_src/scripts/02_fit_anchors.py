#!/usr/bin/env python
"""Stage 02 - anchor-mass histograms and per-cell resonance fits.

Thin wrapper around dimuon_anchor.measure_anchor.  The module streams the pair
dataset, histograms the five mass windows, fits a peak position and a
Gaussian/Voigt width per (eta, pt) cell, and writes both the histograms and the
fit summary.

Usage:
    python scripts/02_fit_anchors.py
    python scripts/02_fit_anchors.py --splits all train test
    python scripts/02_fit_anchors.py --nmuon2

Artifacts:
    <data>/hists/anchor_mass_hists[_nmu2|_train|_test].npz
    <out>/anchoring/summary[_nmu2|_train|_test].json

The histograms are written next to the data on purpose: stages 03-04 read them
from the same data root.  Point --data-dir at a writable copy of the deposit
when the extracted Zenodo directory is read-only.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    env = os.environ.get("DIMUON_ANCHOR_REPO")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[1]


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    root = _repo_root()
    data = (Path(args.data_dir).resolve() if args.data_dir
            else Path(os.environ.get("DIMUON_ANCHOR_DATA", root / "data" / "zenodo")).resolve())
    out = (Path(args.out_dir).resolve() if args.out_dir
           else Path(os.environ.get("DIMUON_ANCHOR_OUT", root / "output")).resolve())
    return data, out


def _child_env(data: Path, out: Path) -> dict[str, str]:
    env = dict(os.environ)
    src = _repo_root() / "src"
    if (src / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["DIMUON_ANCHOR_DATA"] = str(data)
    env["DIMUON_ANCHOR_OUT"] = str(out)
    return env


def _run(module: str, argv: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-m", f"dimuon_anchor.{module}", *argv]
    print("run:", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(_repo_root()), env=env)
    if proc.returncode:
        raise SystemExit(f"stage failed: dimuon_anchor.{module} exited {proc.returncode}")


def _print_artifact(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"expected artifact was not written: {path}")
    print(path)


def _suffix(split: str, nmuon2: bool) -> str:
    # measure_anchor overwrites the nmuon2 suffix when --split is not "all".
    suffix = "_nmu2" if nmuon2 else ""
    if split != "all":
        suffix = f"_{split}"
    return suffix


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=None,
                    help="data root mirroring the Zenodo deposit (default: DIMUON_ANCHOR_DATA)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT)")
    ap.add_argument("--splits", nargs="+", choices=("all", "train", "test"), default=["all"],
                    help="event splits to measure (default: all)")
    ap.add_argument("--nmuon2", action="store_true",
                    help="restrict to events with exactly two muons")
    args = ap.parse_args()

    if args.nmuon2 and any(s != "all" for s in args.splits):
        raise SystemExit("measure_anchor overwrites the --nmuon2 filename suffix when "
                         "--split is train/test; run --nmuon2 and --splits separately")

    data, out = _resolve_paths(args)
    for split in args.splits:
        argv = [f"--split={split}"]
        if args.nmuon2:
            argv.append("--nmuon2")
        _run("measure_anchor", argv, _child_env(data, out))
        suffix = _suffix(split, args.nmuon2)
        _print_artifact(data / "hists" / f"anchor_mass_hists{suffix}.npz")
        _print_artifact(out / "anchoring" / f"summary{suffix}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
