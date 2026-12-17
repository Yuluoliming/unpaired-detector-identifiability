#!/usr/bin/env python
"""Stage 06 - benchmark and closure tables, plus the CSV/snippet provenance files.

Runs the exported table generators in dependency order:

    rochester_baseline      -> ml/rochester_baseline.json
    baseline_benchmark      -> ml/baseline_benchmark.json
    family_hist_benchmark   -> ml/family_hist_benchmark.json
    rerun_same_estimator    -> ml/same_estimator_rerun.json
    rochester_baseline_matched -> ml/protocol_matched_benchmark.json (Table I family rows)
    make_table1             -> paper/tables/benchmark.tex        (Table I)
    make_table2             -> paper/tables/closure.tex          (Table II)
    make_table_z            -> paper/tables/higpt.tex            (Table III, --paper-tables)
    make_table_cells        -> paper/tables/cells.tex            (Table IV,  --paper-tables)
    make_tables_round5      -> tables/anchors_jpsi_v1.csv, tables/closure_v26_v1.csv,
                               paper/snippets/anchor_table.tex, paper/snippets/closure_table.tex

rerun_same_estimator is not optional: make_table2 and make_tables_round5 load
its JSON.  rochester_baseline_matched refits the five-parameter family on the
same 12 cells, loss and reconstructed-kinematics binning as the network, with
five seeds; make_table1 reads its representative-seed rows for Table I when the
file is present.  family_hist_benchmark supplies the archived estimator values.
The fixture mode passes --no-paper-tables: Table III asserts the full-data
usable-anchor count and Table IV asserts all eight paper counts, so both are
skipped on the fixture.

Usage:
    python scripts/06_tables.py
    python scripts/06_tables.py --n-resample 20000 --no-paper-tables

Artifacts (<out>):
    ml/rochester_baseline.json, ml/baseline_benchmark.json,
    ml/family_hist_benchmark.json, ml/same_estimator_rerun.json,
    ml/protocol_matched_benchmark.json,
    paper/tables/benchmark.tex, paper/tables/closure.tex,
    paper/tables/higpt.tex, paper/tables/cells.tex,
    paper/snippets/anchor_table.tex, paper/snippets/closure_table.tex,
    tables/anchors_jpsi_v1.csv, tables/closure_v26_v1.csv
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
    ap.add_argument("--n-resample", type=int, default=120_000,
                    help="resample count for rerun_same_estimator")
    ap.add_argument("--min-data", type=int, default=None,
                    help="minimum data counts per cell for family_hist_benchmark; "
                         "fixture runs pass 5000")
    ap.add_argument("--paper-tables", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run the Table III/IV generators and make_tables_round5 "
                         "(they assert exact paper counts; disable for fixture runs)")
    ap.add_argument("--matched-benchmark", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="refit the five-parameter family with the matched protocol "
                         "before Table I (default: on with --paper-tables, off otherwise)")
    ap.add_argument("--fsr-kernel", default=None,
                    help="optional FSR kernel JSON; applies final-state radiation to "
                         "simulated truth in the matched refit and the soft-estimator rerun")
    ap.add_argument("--hist-validation", default=None,
                    help="optional hist_validation.json used as the data side of the "
                         "soft-estimator rerun (default: the module default)")
    ap.add_argument("--baseline-maxiter", type=int, default=900,
                    help="Nelder-Mead iteration cap for rochester_baseline "
                         "(default: 900; fixture runs pass 100)")
    ap.add_argument("--baseline-n-truth", type=int, default=120_000,
                    help="truth pairs per resonance for rochester_baseline "
                         "(default: 120000; fixture runs pass 20000)")
    ap.add_argument("--benchmark-maxiter", type=int, default=700,
                    help="Nelder-Mead iteration cap for baseline_benchmark "
                         "(default: 700; fixture runs pass 100)")
    ap.add_argument("--benchmark-n-truth", type=int, default=120_000,
                    help="truth pairs per resonance for baseline_benchmark "
                         "(default: 120000; fixture runs pass 20000)")
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    env = _child_env(data, out)
    ml = out / "ml"
    ml.mkdir(parents=True, exist_ok=True)

    for required in (out / "anchoring" / "summary.json",
                     ml / "v26_meanlim" / "hist_validation.json",
                     ml / "fit_report_v26_meanlim.json"):
        if not required.is_file():
            raise SystemExit(f"missing input: {required}\n"
                             "Run stages 02-04 first (04 writes the validation report).")

    roch_args = ["--maxiter", str(args.baseline_maxiter),
                 "--n-truth", str(args.baseline_n_truth)]
    _run("rochester_baseline", roch_args, env)
    _print_artifact(ml / "rochester_baseline.json")

    bench_args = ["--maxiter", str(args.benchmark_maxiter),
                  "--n-truth", str(args.benchmark_n_truth)]
    _run("baseline_benchmark", bench_args, env)
    _print_artifact(ml / "baseline_benchmark.json")

    fam_args = [] if args.min_data is None else ["--min-data", str(args.min_data)]
    _run("family_hist_benchmark", fam_args, env)
    _print_artifact(ml / "family_hist_benchmark.json")

    rerun_args = ["--n-resample", str(args.n_resample),
                  "--ckpt", str(ml / "neural_response_v26_meanlim.pt"),
                  "--out", str(ml / "same_estimator_rerun.json")]
    if args.fsr_kernel:
        rerun_args += ["--fsr-kernel", str(Path(args.fsr_kernel).resolve())]
    if args.hist_validation:
        rerun_args += ["--hist-validation", str(Path(args.hist_validation).resolve())]
    _run("rerun_same_estimator", rerun_args, env)
    _print_artifact(ml / "same_estimator_rerun.json")

    run_matched = (args.matched_benchmark if args.matched_benchmark is not None
                   else args.paper_tables)
    if run_matched:
        matched_args = ["--seeds", "11,12,13,14,15", "--maxiter", "500", "--n-truth", "60000",
                        "--out", str(ml / "protocol_matched_benchmark.json")]
        if args.fsr_kernel:
            matched_args += ["--fsr-kernel", str(Path(args.fsr_kernel).resolve())]
        _run("rochester_baseline_matched", matched_args, env)
        _print_artifact(ml / "protocol_matched_benchmark.json")
    else:
        print("skip: rochester_baseline_matched (--no-matched-benchmark); "
              "make_table1 falls back to the archived family rows", file=sys.stderr)

    _run("make_table1", [], env)
    _print_artifact(out / "paper" / "tables" / "benchmark.tex")

    _run("make_table2", [], env)
    _print_artifact(out / "paper" / "tables" / "closure.tex")

    if not args.paper_tables:
        print("skip: make_table_z, make_table_cells, make_tables_round5 "
              "(--no-paper-tables); their exact counts are asserted against "
              "the paper numbers and do not apply to fixture data", file=sys.stderr)
        return 0

    # The generators write into <out>/paper/tables and <out>/paper/snippets;
    # make_tables_round5 also needs <out>/tables.
    (out / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "paper" / "snippets").mkdir(parents=True, exist_ok=True)

    _run("make_table_z", [], env)
    _print_artifact(out / "paper" / "tables" / "higpt.tex")

    _run("make_table_cells", [], env)
    _print_artifact(out / "paper" / "tables" / "cells.tex")

    _run("make_tables_round5", [], env)
    _print_artifact(out / "tables" / "anchors_jpsi_v1.csv")
    _print_artifact(out / "tables" / "closure_v26_v1.csv")
    _print_artifact(out / "paper" / "snippets" / "anchor_table.tex")
    _print_artifact(out / "paper" / "snippets" / "closure_table.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())