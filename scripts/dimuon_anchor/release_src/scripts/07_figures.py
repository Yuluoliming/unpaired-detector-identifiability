#!/usr/bin/env python
"""Stage 07 - paper Figures 1-4.

Runs the exported figure modules in order and prints every rendered file:

    fig_mass_response_v26        -> figures/paper/mass_response_three_regions.{png,pdf}  (Fig. 1)
    fig_fisher_analytic          -> figures/paper/fisher_information.{png,pdf}          (Fig. 2)
    fig_anchor_scaling_analytic  -> figures/paper/anchor_scaling.{png,pdf}              (Fig. 3)
    fig_extrapolation            -> figures/paper/extrapolation_closure.{png,pdf}       (Fig. 4)

Figure 2 additionally overlays <out>/ml/numeric_jacobian_fixed.json and
<out>/ml/pair_matrix_cov.json when those files exist (both optional in the
module; see docs/reproduce.md).

Usage:
    python scripts/07_figures.py

Artifacts (<out>): the eight PNG/PDF files above plus the four JSON reports
under <out>/ml/.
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
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    env = _child_env(data, out)
    ml = out / "ml"
    fig = out / "figures" / "paper"

    for required in (ml / "neural_response_v26_meanlim.pt",
                     ml / "analytic_jacobian.json",
                     ml / "selection_recheck.json",
                     ml / "v26_meanlim" / "hist_validation.json",
                     ml / "closure_uncertainties.json"):
        if not required.is_file():
            raise SystemExit(f"missing input: {required}\nRun stages 03-06 first.")

    _run("fig_mass_response_v26", [], env)
    _print_artifact(fig / "mass_response_three_regions.png")
    _print_artifact(fig / "mass_response_three_regions.pdf")
    _print_artifact(ml / "fig_mass_response_v26.json")

    _run("fig_fisher_analytic", [], env)
    _print_artifact(fig / "fisher_information.png")
    _print_artifact(fig / "fisher_information.pdf")
    _print_artifact(ml / "fig_fisher_analytic.json")

    _run("fig_anchor_scaling_analytic", [], env)
    _print_artifact(fig / "anchor_scaling.png")
    _print_artifact(fig / "anchor_scaling.pdf")
    _print_artifact(ml / "fig_anchor_scaling_analytic.json")

    _run("fig_extrapolation", [], env)
    _print_artifact(fig / "extrapolation_closure.png")
    _print_artifact(fig / "extrapolation_closure.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
