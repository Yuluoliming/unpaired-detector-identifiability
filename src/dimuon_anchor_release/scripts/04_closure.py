#!/usr/bin/env python
"""Stage 04 - closure: Gaussian width of the simulated response vs the data anchor.

Runs the exported validate_hist (histogram validation of the trained response
against the anchor fits) and closure_uncertainties (per-slice uncertainty on the
closure ratio), then reports the acceptance count in the declared 10% band.

With --reference it also performs the leaf-by-leaf comparison against the
archived validation JSON (the 526/526 reproducibility check of the release
notes) and writes <out>/ml/closure_reproducibility.json.

Usage:
    python scripts/04_closure.py --n-resample 120000 --kin-cap 16000000
    python scripts/04_closure.py --reference results/ml/v26_meanlim/hist_validation.json

Artifacts (<out>):
    ml/v26_meanlim/hist_validation.json   closure report (histogram rows)
    ml/closure_uncertainties.json         per-slice uncertainty summary
    ml/closure_reproducibility.json       only with --reference
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

# Runs validate_hist in-process so MIN_DATA can be lowered for a miniature
# fixture; --full runs always keep the module default (20000).
_BOOTSTRAP = (
    "import sys\n"
    "import dimuon_anchor.validate_hist as vh\n"
    "vh.MIN_DATA = int(sys.argv[1])\n"
    "sys.argv = ['validate_hist'] + sys.argv[2:]\n"
    "raise SystemExit(vh.main())\n"
)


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


def _run(cmd: list[str], env: dict[str, str], label: str) -> None:
    print("run:", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(_repo_root()), env=env)
    if proc.returncode:
        raise SystemExit(f"stage failed: {label} exited {proc.returncode}")


def _print_artifact(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"expected artifact was not written: {path}")
    print(path)


def _walk(obj, prefix: str = ""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _walk(value, f"{prefix}.{key}" if prefix else key)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _walk(value, f"{prefix}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield prefix, obj


def _isnan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _same(a, b) -> bool:
    if _isnan(a) and _isnan(b):
        return True
    return a == b


def _compare(archived_path: Path, rerun_path: Path, dest: Path) -> dict:
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    rerun = json.loads(rerun_path.read_text(encoding="utf-8"))
    old = dict(_walk(archived))
    new = dict(_walk(rerun))
    common = [key for key in old if key in new]
    diffs = [{"path": key, "archived": old[key], "rerun": new[key]}
             for key in common if not _same(old[key], new[key])]
    report = {
        "purpose": "leaf-by-leaf comparison of the closure rerun with the archived validation",
        "definition": "numeric leaves = JSON int/float values anywhere in the tree; NaN equals NaN",
        "archived": str(archived_path),
        "rerun": str(rerun_path),
        "n_numeric_leaves_archived": len(old),
        "n_numeric_leaves_rerun": len(new),
        "n_common_paths": len(common),
        "n_identical": len(common) - len(diffs),
        "n_differing": len(diffs),
        "n_only_archived": len([key for key in old if key not in new]),
        "n_only_rerun": len([key for key in new if key not in old]),
        "diffs": diffs,
        "diffs_first20": diffs[:20],
        "overall_primary": rerun.get("overall_primary"),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=None,
                    help="data root mirroring the Zenodo deposit (default: DIMUON_ANCHOR_DATA)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT)")
    ap.add_argument("--ckpt", default=None,
                    help="response checkpoint (default: <out>/ml/neural_response_v26_meanlim.pt)")
    ap.add_argument("--closure-dir", default=None,
                    help="directory for hist_validation.json "
                         "(default: <out>/ml/v26_meanlim; stages 06-07 read this path)")
    ap.add_argument("--n-resample", type=int, default=120_000)
    ap.add_argument("--kin-cap", type=int, default=16_000_000)
    ap.add_argument("--split", choices=("all", "train", "test"), default="all")
    ap.add_argument("--anchor-split", choices=("all", "train", "test"), default="all")
    ap.add_argument("--common-rho", type=float, default=0.0)
    ap.add_argument("--min-data", type=int, default=20_000,
                    help="per-slice data gate; only lower it for a miniature fixture")
    ap.add_argument("--reference", default=None,
                    help="archived hist_validation.json for the leaf-by-leaf comparison")
    ap.add_argument("--fsr-kernel", default=None,
                    help="optional FSR kernel JSON; applies final-state radiation to simulated truth")
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    ckpt = Path(args.ckpt).resolve() if args.ckpt else out / "ml" / "neural_response_v26_meanlim.pt"
    if not ckpt.is_file():
        raise SystemExit(f"response checkpoint not found: {ckpt}\n"
                         "Run scripts/03_train.py first (tag v26_meanlim).")
    closure_dir = Path(args.closure_dir).resolve() if args.closure_dir else out / "ml" / "v26_meanlim"
    if closure_dir != (out / "ml" / "v26_meanlim").resolve():
        print(f"warning: closure_uncertainties reads {out / 'ml' / 'v26_meanlim'}/hist_validation.json; "
              f"the downstream scripts will not see {closure_dir}", file=sys.stderr)

    env = _child_env(data, out)
    validate_argv = [
        "--ckpt", str(ckpt),
        "--n-resample", str(args.n_resample),
        "--split", args.split,
        "--anchor-split", args.anchor_split,
        "--kin-cap", str(args.kin_cap),
        "--common-rho", str(args.common_rho),
        "--out", str(closure_dir),
    ]
    if args.fsr_kernel:
        validate_argv += ["--fsr-kernel", str(Path(args.fsr_kernel).resolve())]
    if args.min_data == 20_000:
        _run([sys.executable, "-m", "dimuon_anchor.validate_hist", *validate_argv],
             env, "validate_hist")
    else:
        print(f"lowering the validate_hist per-slice data gate to {args.min_data} "
              "(fixture/smoke mode only)", file=sys.stderr)
        _run([sys.executable, "-c", _BOOTSTRAP, str(args.min_data), *validate_argv],
             env, "validate_hist")

    _run([sys.executable, "-m", "dimuon_anchor.closure_uncertainties"], env,
         "closure_uncertainties")

    validation = closure_dir / "hist_validation.json"
    uncertainties = out / "ml" / "closure_uncertainties.json"
    _print_artifact(validation)
    _print_artifact(uncertainties)

    report = json.loads(validation.read_text(encoding="utf-8"))
    overall = report.get("overall_primary", {})
    print(f"closure acceptance (10% band, primary regions): "
          f"{overall.get('n_pass', '?')}/{overall.get('n_bins', '?')} slices", file=sys.stderr)
    for region, block in report.get("regions", {}).items():
        print(f"  {region}: {block.get('n_pass', '?')}/{block.get('n_bins', '?')}", file=sys.stderr)

    if args.reference:
        archived = Path(args.reference).resolve()
        if not archived.is_file():
            raise SystemExit(f"reference validation JSON not found: {archived}")
        report = _compare(archived, validation, out / "ml" / "closure_reproducibility.json")
        _print_artifact(out / "ml" / "closure_reproducibility.json")
        print(f"closure replication: {report['n_identical']}/{report['n_common_paths']} "
              f"numeric leaves identical, {report['n_differing']} differing, "
              f"{report['n_only_archived']} only archived, {report['n_only_rerun']} only rerun",
              file=sys.stderr)
        if report["n_differing"]:
            raise SystemExit(f"closure rerun differs from the archive in "
                             f"{report['n_differing']} numeric leaves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())