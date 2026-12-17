#!/usr/bin/env python
"""End-to-end reproduction driver for the dimuon-anchor release.

Two modes:

--fixture   Stage the committed miniature deposit under <out>/_data, then run
            stages 02-08 with deliberately tiny settings (two training steps,
            two seeds, small resample counts).  Proves the whole flow in
            minutes; the numbers it writes are smoke-test values, not paper
            numbers.

--full      Run stages 01-08 against the released deposit
            (DIMUON_ANCHOR_DATA, default <repo>/data/zenodo) and then the
            paper-number audit when an internal manuscript tree is available.

Usage:
    python scripts/reproduce.py --fixture
    python scripts/reproduce.py --full --data-dir "$DIMUON_ANCHOR_DATA"
    python scripts/reproduce.py --full --reference archived/hist_validation.json

Exit code is 0 only when every requested stage succeeded; the first failing
stage is named in the error message.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# The exported trainer keeps a training bin only when a bin receives >= 1500
# sampled truth pairs; the stratified fixture is dominated by the two J/psi
# cells that pass the 20k window gate, so 40000 sampled pairs keeps both active
# with two optimisation steps (a few seconds of CPU).
FIXTURE_TRAIN = ["--tag", "v26_meanlim", "--steps", "2", "--n-pairs", "40000"]
FIXTURE_CLOSURE = ["--n-resample", "20000", "--kin-cap", "200000", "--min-data", "5000"]
# make_tables_round5 asserts the exact paper-number closure counts (21/30), which
# a miniature fixture cannot satisfy; its diagnostic tables are full-mode only.
FIXTURE_TABLES = ["--n-resample", "20000", "--no-paper-tables",
                  "--min-data", "5000",
                  "--baseline-maxiter", "100", "--baseline-n-truth", "20000",
                  "--benchmark-maxiter", "100", "--benchmark-n-truth", "20000"]
FIXTURE_SEED = ["--n-seeds", "2", "--steps", "2", "--n-pairs", "40000",
                "--n-resample", "20000", "--kin-cap", "200000", "--min-data", "5000"]

FIGURES = (
    ("Figure 1", "mass_response_three_regions"),
    ("Figure 2", "fisher_information"),
    ("Figure 3", "anchor_scaling"),
    ("Figure 4", "extrapolation_closure"),
)


def _repo_root() -> Path:
    env = os.environ.get("DIMUON_ANCHOR_REPO")
    return Path(env).resolve() if env else HERE.parent


def _default_data(root: Path) -> Path:
    return Path(os.environ.get("DIMUON_ANCHOR_DATA", root / "data" / "zenodo")).resolve()


def _default_out(root: Path) -> Path:
    return Path(os.environ.get("DIMUON_ANCHOR_OUT", root / "output")).resolve()


def _child_env(data: Path, out: Path) -> dict[str, str]:
    env = dict(os.environ)
    src = _repo_root() / "src"
    if (src / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["DIMUON_ANCHOR_DATA"] = str(data)
    env["DIMUON_ANCHOR_OUT"] = str(out)
    return env


def _run_stage(script: str, argv: list[str], data: Path, out: Path, label: str) -> None:
    path = HERE / script
    if not path.is_file():
        raise SystemExit(f"stage script not found: {path}")
    cmd = [sys.executable, str(path), "--data-dir", str(data), "--out-dir", str(out), *argv]
    print(f"\n=== {label}: {script}", file=sys.stderr)
    print("run:", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(_repo_root()), env=_child_env(data, out))
    if proc.returncode:
        raise SystemExit(f"stage failed: {label} ({script}) exited {proc.returncode}")


def _stage_fixture(fixture: Path, out: Path) -> Path:
    if not fixture.is_dir():
        raise SystemExit(f"fixture data not found: {fixture}\n"
                         "It is produced by scripts/make_fixture.py and shipped as data/fixture/.")
    canonical = fixture / "datasets" / "dimuon_pairs_v1"
    source = canonical if canonical.is_dir() else fixture
    shards = sorted(source.glob("part-*.npz"))
    if not shards:
        raise SystemExit(f"no part-*.npz shards found under {source}")

    staging = out / "_data"
    if staging.exists():
        shutil.rmtree(staging)
    target = staging / "datasets" / "dimuon_pairs_v1"
    target.mkdir(parents=True)
    for shard in shards:
        shutil.copy2(shard, target / shard.name)
    manifest = source / "manifest.json"
    if manifest.is_file():
        shutil.copy2(manifest, target / "manifest.json")
    for sub in ("hists", "zpriors"):
        if (fixture / sub).is_dir():
            shutil.copytree(fixture / sub, staging / sub)
    print(f"staged fixture data: {fixture} -> {staging}", file=sys.stderr)
    return staging


def _drop_empty_regions(data: Path) -> None:
    """Remove zero-count region histograms from the staged fixture data.

    The committed fixture covers the three signal mass windows only, so the
    higher-mass histograms written by stage 02 are all-zero. validate_hist
    visits a region whenever its key exists and currently calls
    np.concatenate on an empty selection for such a region, so a zero-count
    histogram has to be absent rather than empty.  Dropping it cannot change
    any closure row (those need n_data >= MIN_DATA counts).  Staged copies
    only; real data directories are never modified.
    """
    hists = data / "hists" / "anchor_mass_hists.npz"
    if not hists.is_file():
        return
    with np.load(hists) as payload:
        arrays = {key: payload[key] for key in payload.files}
    dropped = [key[2:] for key in list(arrays)
               if key.startswith("h_") and arrays[key].size
               and float(np.asarray(arrays[key], dtype=float).sum()) == 0.0]
    if not dropped:
        return
    for region in dropped:
        arrays.pop(f"h_{region}", None)
        arrays.pop(f"m_edges_{region}", None)
    np.savez(hists, **arrays)
    print("fixture staging: removed zero-count region histograms: "
          + ", ".join(sorted(dropped)), file=sys.stderr)


def _manuscript(args: argparse.Namespace, root: Path) -> Path | None:
    candidates: list[Path] = []
    if args.paper:
        candidates.append(Path(args.paper))
    env_paper = os.environ.get("DIMUON_ANCHOR_PAPER")
    if env_paper:
        candidates.append(Path(env_paper))
    sources = Path(os.environ.get("DIMUON_ANCHOR_SOURCES", str(root)))
    candidates.append(sources / "paper" / "main.tex")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _audit(args: argparse.Namespace, root: Path, out: Path) -> None:
    manuscript = _manuscript(args, root)
    if manuscript is None:
        print("paper-number audit skipped: manuscript not found (set DIMUON_ANCHOR_SOURCES)")
        return
    checker = root / "paper_numbers" / "check_paper_numbers.py"
    if not checker.is_file():
        print(f"paper-number audit skipped: checker not found - {checker}")
        return
    env = dict(os.environ)
    src = root / "src"
    if (src / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["DIMUON_ANCHOR_OUT"] = str(out)
    env["DIMUON_ANCHOR_PAPER"] = str(manuscript)
    cmd = [sys.executable, str(checker)]
    print(f"\n=== paper-number audit: {checker}", file=sys.stderr)
    print("run:", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(root), env=env)
    if proc.returncode:
        raise SystemExit(f"stage failed: paper-number audit (exit {proc.returncode})")


def _closure_summary(out: Path) -> str:
    path = out / "ml" / "v26_meanlim" / "hist_validation.json"
    if not path.is_file():
        return "closure: validation report not found"
    report = json.loads(path.read_text(encoding="utf-8"))
    overall = report.get("overall_primary", {})
    parts = [f"{region} {block.get('n_pass', '?')}/{block.get('n_bins', '?')}"
             for region, block in report.get("regions", {}).items()]
    return (f"closure (10% band, primary): {overall.get('n_pass', '?')}/"
            f"{overall.get('n_bins', '?')} slices; " + ", ".join(parts))


def _seed_summary(out: Path) -> str:
    path = out / "ml" / "seed40_closure_summary.json"
    if not path.is_file():
        return "seed scatter: summary not found"
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = summary.get("rows", [])
    passes = [row.get("pass") for row in rows if isinstance(row.get("pass"), int)]
    if not passes:
        return "seed scatter: no completed seeds"
    return (f"seed scatter: {len(rows)} seeds, accepted slices min {min(passes)} "
            f"median {summary.get('pass_median', '?')} max {max(passes)}")


def _report(out: Path, fixture: bool) -> None:
    print("\n=== reproduced artifacts ===")
    rows = [
        ("Table I (benchmark)", out / "paper" / "tables" / "benchmark.tex"),
        ("Table II (closure)", out / "paper" / "tables" / "closure.tex"),
        ("Table III (high-pT J/psi and Z, --paper-tables)",
         out / "paper" / "tables" / "higpt.tex"),
        ("Table IV (cell sets, --paper-tables)", out / "paper" / "tables" / "cells.tex"),
        ("Table V (anchor-table snippet)", out / "paper" / "snippets" / "anchor_table.tex"),
        ("closure-table snippet", out / "paper" / "snippets" / "closure_table.tex"),
        ("anchor CSV (tables/anchors_jpsi_v1.csv)", out / "tables" / "anchors_jpsi_v1.csv"),
        ("closure CSV (tables/closure_v26_v1.csv)", out / "tables" / "closure_v26_v1.csv"),
    ]
    # Tables III/IV and the number-check tables need the full-data run.
    full_only = {path for _, path in rows[2:]}
    for label, path in rows:
        if fixture and path in full_only:
            state = "skipped"
        elif path.is_file():
            state = "written"
        elif fixture:
            state = "skipped"
        else:
            state = "MISSING"
        print(f"  {state:8s} {path}  [{label}]")
    for label, name in FIGURES:
        for suffix in ("png", "pdf"):
            path = out / "figures" / "paper" / f"{name}.{suffix}"
            state = "written" if path.is_file() else "MISSING"
            print(f"  {state:8s} {path}  [{label}]")
    print(" " + _closure_summary(out))
    print(" " + _seed_summary(out))
    if fixture:
        print("  fixture mode: these values are a smoke test, not the paper's numbers; "
              "use --full on the released deposit for the publication quantities")
    print(f"  output root: {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true",
                      help="run the miniature committed deposit end to end")
    mode.add_argument("--full", action="store_true",
                      help="run the released deposit end to end, then the paper-number audit")
    ap.add_argument("--data-dir", default=None,
                    help="full mode only: data root mirroring the Zenodo deposit "
                         "(default: DIMUON_ANCHOR_DATA or <repo>/data/zenodo)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT or <repo>/output in "
                         "full mode; <repo>/output/fixture in fixture mode)")
    ap.add_argument("--fixture-dir", default=None,
                    help="fixture data directory (default: <repo>/data/fixture)")
    ap.add_argument("--reference", default=None,
                    help="full mode only: archived hist_validation.json for the leaf check")
    ap.add_argument("--paper", default=None,
                    help="full mode only: manuscript main.tex for the paper-number audit")
    ap.add_argument("--skip-numeric", action="store_true",
                    help="full mode only: skip numeric_jacobian_fixed in stage 05")
    args = ap.parse_args()

    root = _repo_root()
    if args.fixture and args.data_dir:
        raise SystemExit("--fixture stages its own read-only copy; --data-dir is a --full option")

    if args.fixture:
        fixture = (Path(args.fixture_dir).resolve() if args.fixture_dir
                   else root / "data" / "fixture")
        out = (Path(args.out_dir).resolve() if args.out_dir
               else (root / "output" / "fixture").resolve())
        data = _stage_fixture(fixture, out)
        _run_stage("02_fit_anchors.py", ["--splits", "all"], data, out, "stage 02 anchor fits")
        _drop_empty_regions(data)
        _run_stage("03_train.py", FIXTURE_TRAIN, data, out, "stage 03 train (2 steps)")
        _run_stage("04_closure.py", FIXTURE_CLOSURE, data, out, "stage 04 closure")
        _run_stage("05_fisher.py", ["--no-numeric", "--fixture"], data, out,
               "stage 05 Fisher chain")
        _run_stage("06_tables.py", FIXTURE_TABLES, data, out, "stage 06 tables")
        _run_stage("08_seed_scatter.py", FIXTURE_SEED, data, out,
               "stage 08 seed scatter (2 seeds, 2 steps)")
        _run_stage("07_figures.py", [], data, out, "stage 07 figures")
        _report(out, fixture=True)
        print("\npaper-number audit skipped: --fixture does not run the audit")
        return 0

    data = (Path(args.data_dir).resolve() if args.data_dir else _default_data(root))
    out = (Path(args.out_dir).resolve() if args.out_dir else _default_out(root))
    if not data.is_dir():
        raise SystemExit(f"data directory not found: {data}\n"
                         "Set DIMUON_ANCHOR_DATA or pass --data-dir (see docs/reproduce.md).")
    print(f"data root: {data}\noutput root: {out}", file=sys.stderr)

    _run_stage("01_build_pairs.py", [], data, out, "stage 01 build pairs")
    _run_stage("02_fit_anchors.py", ["--splits", "all"], data, out, "stage 02 anchor fits")
    _run_stage("03_train.py", [], data, out, "stage 03 train (delivered recipe)")
    closure = ["--n-resample", "120000", "--kin-cap", "16000000"]
    if args.reference:
        closure += ["--reference", str(Path(args.reference).resolve())]
    _run_stage("04_closure.py", closure, data, out, "stage 04 closure")
    _run_stage("05_fisher.py", ["--no-numeric"] if args.skip_numeric else [],
               data, out, "stage 05 Fisher chain")
    _run_stage("06_tables.py", [], data, out, "stage 06 tables")
    _run_stage("08_seed_scatter.py", [], data, out, "stage 08 seed scatter (40 seeds)")
    _run_stage("07_figures.py", [], data, out, "stage 07 figures")
    _audit(args, root, out)
    _report(out, fixture=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
