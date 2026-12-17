#!/usr/bin/env python
"""Stage 05 - Fisher-information chain (rank, analytic Jacobian, anchor scaling,
common mode, selection).

Runs the exported modules in their required order.  fisher_rank must run first:
it writes <out>/ml/fisher_jacobian.npz, which analytic_jacobian then reloads and
cross-checks before writing its own report.  anchor_scaling then turns that
Jacobian plus <out>/anchoring/summary.json into anchor_scaling.json, the input
selection_recheck requires.

Optional extras (off by default):
    --numeric         numeric_jacobian_fixed.json (finite-difference overlay of Fig. 2)
    --pair-matrix     pair_matrix_cov.json; requires <out>/response/anchor_calibration.json,
                      which the exported chain does not produce (known provenance gap)

Usage:
    python scripts/05_fisher.py
    python scripts/05_fisher.py --numeric

Artifacts (<out>/ml):
    fisher_jacobian.npz, fisher_rank.json, analytic_jacobian.json,
    anchor_scaling.json, fisher_common_mode.json, selection_recheck.json
    numeric_jacobian_fixed.json   (with --numeric)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=None,
                    help="data root mirroring the Zenodo deposit (default: DIMUON_ANCHOR_DATA)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT)")
    ap.add_argument("--numeric", action=argparse.BooleanOptionalAction, default=True,
                    help="also run numeric_jacobian_fixed (finite-difference overlay)")
    ap.add_argument("--pair-matrix", action="store_true",
                    help="also run pair_matrix_cov (needs a calibration file the deposit lacks)")
    ap.add_argument("--fixture", action="store_true",
                    help="miniature-fixture smoke run: skip the common-mode analysis, which "
                         "encodes the full-data 19-usable-cell invariant; the selection "
                         "recheck runs because the fixture now covers all 20 cells")
    ap.add_argument("--pair-matrix-shards", type=int, default=0)
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    env = _child_env(data, out)
    ml = out / "ml"
    ml.mkdir(parents=True, exist_ok=True)

    _run("fisher_rank", [], env)
    _print_artifact(ml / "fisher_jacobian.npz")
    _print_artifact(ml / "fisher_rank.json")

    _run("analytic_jacobian", [], env)
    _print_artifact(ml / "analytic_jacobian.json")

    # selection_recheck loads <out>/ml/anchor_scaling.json as a required input;
    # anchor_scaling is the exported generator for it (fisher_jacobian.npz plus
    # anchoring/summary.json from stage 02).
    _run("anchor_scaling", [], env)
    _print_artifact(ml / "anchor_scaling.json")

    if args.fixture:
        print("fixture mode: skipping fisher_common_mode (requires the full-data "
              "19-usable-cell set)", file=sys.stderr)
    else:
        _run("fisher_common_mode", [], env)
        _print_artifact(ml / "fisher_common_mode.json")

    _run("selection_recheck", [], env)
    _print_artifact(ml / "selection_recheck.json")

    if args.numeric:
        _run("numeric_jacobian_fixed", [], env)
        _print_artifact(ml / "numeric_jacobian_fixed.json")

    if args.pair_matrix:
        calib = out / "response" / "anchor_calibration.json"
        if not calib.is_file():
            raise SystemExit(f"--pair-matrix needs {calib}, which the exported chain does not "
                             "produce; see the provenance notes in docs/reproduce.md")
        argv = ["--out", str(ml / "pair_matrix_cov.json")]
        if args.pair_matrix_shards:
            argv = ["--shards", str(args.pair_matrix_shards), *argv]
        _run("pair_matrix_cov", argv, env)
        _print_artifact(ml / "pair_matrix_cov.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
