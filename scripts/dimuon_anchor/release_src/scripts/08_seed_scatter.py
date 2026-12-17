#!/usr/bin/env python
"""Stage 08 - retrain the response on N seeds and rerun the closure validation.

One command reproduces the seed-to-seed closure scatter quoted in the paper:
for each seed it trains a fresh response with the delivered recipe, runs the
histogram closure against the data anchors, and writes one summary row with
the number of accepted slices in the declared 10% band.

The default forty seeds are 100-139, matching the archived
results/ml/seed40_training_manifest.json and the closure directory names used
by the internal seed-covariance scripts (ml/closure_seed40_<seed>).

Usage:
    python scripts/08_seed_scatter.py                 # 40 seeds, full data
    python scripts/08_seed_scatter.py --n-seeds 2     # smoke test
    python scripts/08_seed_scatter.py --n-seeds 2 --steps 2 --n-pairs 40000 \
        --n-resample 20000 --kin-cap 200000 --min-data 5000

Artifacts (<out>/ml):
    neural_response_seed40_<seed>.pt
    closure_seed40_<seed>/hist_validation.json
    seed40_closure_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Lower the validate_hist data gate only for the miniature fixture.  Full-data
# runs use the module default (20000 per slice).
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


def _train(seed: int, args: argparse.Namespace, data: Path, out: Path,
           env: dict[str, str]) -> Path:
    tag = f"{args.tag_prefix}_{seed}"
    ckpt = out / "ml" / f"neural_response_{tag}.pt"
    if ckpt.is_file():
        print(f"seed {seed}: reusing {ckpt}", file=sys.stderr)
        return ckpt
    train = _repo_root() / "scripts" / "03_train.py"
    cmd = [
        sys.executable, str(train),
        "--data-dir", str(data), "--out-dir", str(out),
        "--tag", tag, "--seed", str(seed),
        "--steps", str(args.steps), "--n-pairs", str(args.n_pairs),
    ]
    _run(cmd, env, f"train seed {seed}")
    if not ckpt.is_file():
        raise SystemExit(f"training seed {seed} did not write {ckpt}")
    return ckpt


def _validate(seed: int, ckpt: Path, args: argparse.Namespace, data: Path,
              out: Path, env: dict[str, str]) -> Path:
    closure_dir = out / "ml" / f"closure_{args.tag_prefix}_{seed}"
    report = closure_dir / "hist_validation.json"
    if report.is_file():
        print(f"seed {seed}: reusing {report}", file=sys.stderr)
        return report
    argv = [
        "--ckpt", str(ckpt),
        "--n-resample", str(args.n_resample),
        "--kin-cap", str(args.kin_cap),
        "--split", "all",
        "--anchor-split", "all",
        "--common-rho", "0.0",
        "--out", str(closure_dir),
    ]
    if args.min_data == 20000:
        cmd = [sys.executable, "-m", "dimuon_anchor.validate_hist", *argv]
    else:
        print(f"seed {seed}: lowering the validate_hist data gate to {args.min_data} "
              "(fixture/smoke mode only)", file=sys.stderr)
        cmd = [sys.executable, "-c", _BOOTSTRAP, str(args.min_data), *argv]
    _run(cmd, env, f"validate seed {seed}")
    if not report.is_file():
        raise SystemExit(f"validation seed {seed} did not write {report}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=None,
                    help="data root mirroring the Zenodo deposit (default: DIMUON_ANCHOR_DATA)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT)")
    ap.add_argument("--n-seeds", type=int, default=40,
                    help="number of seeds to train and validate (default: 40)")
    ap.add_argument("--seed-start", type=int, default=100,
                    help="first seed (default: 100, matching the archived 100-139 run)")
    ap.add_argument("--tag-prefix", default="seed40",
                    help="checkpoint/closure tag prefix (default: seed40)")
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--n-pairs", type=int, default=200_000)
    ap.add_argument("--n-resample", type=int, default=120_000)
    ap.add_argument("--kin-cap", type=int, default=16_000_000)
    ap.add_argument("--min-data", type=int, default=20_000,
                    help="per-slice data gate; lower it only for a miniature fixture")
    ap.add_argument("--summary", default=None,
                    help="summary JSON (default: <out>/ml/seed40_closure_summary.json)")
    args = ap.parse_args()
    if args.n_seeds < 1:
        raise SystemExit("--n-seeds must be at least 1")

    data, out = _resolve_paths(args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ml").mkdir(parents=True, exist_ok=True)
    env = _child_env(data, out)

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(f"seed scatter: {len(seeds)} seeds ({seeds[0]}-{seeds[-1]}), "
          f"{args.steps} steps, {args.n_pairs} pairs per seed", file=sys.stderr)
    rows = []
    for seed in seeds:
        ckpt = _train(seed, args, data, out, env)
        report = _validate(seed, ckpt, args, data, out, env)
        payload = json.loads(report.read_text(encoding="utf-8"))
        overall = payload.get("overall_primary", {})
        n = int(overall.get("n_bins", 0))
        k = int(overall.get("n_pass", 0))
        row = {
            "tag": f"{args.tag_prefix}_{seed}",
            "seed": seed,
            "n": n,
            "pass": k,
            "fraction": (k / n) if n else None,
        }
        rows.append(row)
        print(f"seed {seed}: {k}/{n} slices in the 10% band", file=sys.stderr)

    passes = [row["pass"] for row in rows]
    summary = {
        "n_seeds": len(rows),
        "seed_start": seeds[0],
        "seed_stop": seeds[-1],
        "steps": args.steps,
        "n_pairs": args.n_pairs,
        "n_resample": args.n_resample,
        "kin_cap": args.kin_cap,
        "min_data": args.min_data,
        "definition": "overall_primary n_pass/n_bins of validate_hist, 10% band",
        "rows": rows,
        "pass_median": float(sorted(passes)[len(passes) // 2]) if len(passes) % 2 else
                       float(0.5 * (sorted(passes)[len(passes) // 2 - 1]
                                    + sorted(passes)[len(passes) // 2])),
        "pass_min": min(passes),
        "pass_max": max(passes),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    dest = Path(args.summary).resolve() if args.summary else out / "ml" / "seed40_closure_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(dest)
    print(f"seed scatter: {len(rows)} seeds, pass counts min {min(passes)} "
          f"median {summary['pass_median']:g} max {max(passes)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
