#!/usr/bin/env python
"""Stage 03 - train the neural detector response on the J/psi anchor.

Thin wrapper around dimuon_anchor.fit_anchors_v2 with the configuration used for
the delivered model (tag v26_meanlim, two components, mean-residual bound).
Training is the expensive stage: 700 steps with 200000 pairs, GPU recommended.

Usage:
    python scripts/03_train.py
    python scripts/03_train.py --steps 50          # smoke test, not paper numbers
    python scripts/03_train.py --tag my_run

Artifacts (<out>/ml):
    fit_history_<tag>.json
    neural_response_<tag>.pt
    fit_report_<tag>.json

The checkpoint tag must stay v26_meanlim for stages 04-07, which read
<out>/ml/neural_response_v26_meanlim.pt and <out>/ml/v26_meanlim/.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULTS = dict(
    regions="jpsi",
    steps=700,
    lr=1e-3,
    n_pairs=200_000,
    components=2,
    sig_hi_a=0.06,
    sig_hi_bc=0.01,
    ftail=0.06,
    mu_err=0.045,
    w_mean=200.0,
    w_skew=0.0,
    mean_limit_bc=0.002,
    seed=0,
    common_dim=0,
    common_hidden=32,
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
    ap.add_argument("--tag", default="v26_meanlim",
                    help="run tag; stages 04-07 expect v26_meanlim")
    ap.add_argument("--regions", default=DEFAULTS["regions"],
                    help="training regions, comma separated")
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--n-pairs", type=int, default=DEFAULTS["n_pairs"])
    ap.add_argument("--components", type=int, default=DEFAULTS["components"])
    ap.add_argument("--sig-hi-a", type=float, default=DEFAULTS["sig_hi_a"])
    ap.add_argument("--sig-hi-bc", type=float, default=DEFAULTS["sig_hi_bc"])
    ap.add_argument("--ftail", type=float, default=DEFAULTS["ftail"])
    ap.add_argument("--mu-err", type=float, default=DEFAULTS["mu_err"])
    ap.add_argument("--w-mean", type=float, default=DEFAULTS["w_mean"])
    ap.add_argument("--w-skew", type=float, default=DEFAULTS["w_skew"])
    ap.add_argument("--mean-limit-bc", type=float, default=DEFAULTS["mean_limit_bc"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--common-dim", type=int, default=DEFAULTS["common_dim"])
    ap.add_argument("--common-hidden", type=int, default=DEFAULTS["common_hidden"])
    ap.add_argument("--init-checkpoint", default="",
                    help="start from this checkpoint instead of a fresh model")
    ap.add_argument("--freeze-base", action="store_true")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="allow Upsilon in the training set (off by default)")
    ap.add_argument("--truth-source", choices=("data", "prior", "prior_rw"), default="data")
    ap.add_argument("--truth-override", default="")
    ap.add_argument("--prior-npz", default=None,
                    help="prior npz for prior/prior_rw truth (default: work/zpriors/dimuon_zprior.npz)")
    ap.add_argument("--prior-fiducial", action="store_true",
                    help="apply the single-muon acceptance to the prior sample")
    ap.add_argument("--prior-out-of-grid", choices=("clamp", "drop"), default="clamp")
    ap.add_argument("--rw-grid", choices=("legacy", "wide"), default="legacy")
    ap.add_argument("--sim-out-of-grid", choices=("clamp", "drop"), default="clamp")
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    argv = [
        "--regions", args.regions,
        "--steps", str(args.steps),
        "--lr", str(args.lr),
        "--n-pairs", str(args.n_pairs),
        "--components", str(args.components),
        "--sig-hi-a", str(args.sig_hi_a),
        "--sig-hi-bc", str(args.sig_hi_bc),
        "--ftail", str(args.ftail),
        "--mu-err", str(args.mu_err),
        "--w-mean", str(args.w_mean),
        "--w-skew", str(args.w_skew),
        "--mean-limit-bc", str(args.mean_limit_bc),
        "--seed", str(args.seed),
        "--common-dim", str(args.common_dim),
        "--common-hidden", str(args.common_hidden),
        "--tag", args.tag,
        "--truth-source", args.truth_source,
    ]
    if args.init_checkpoint:
        argv += ["--init-checkpoint", args.init_checkpoint]
    if args.freeze_base:
        argv.append("--freeze-base")
    if args.allow_heldout:
        argv.append("--allow-heldout")
    if args.truth_override:
        argv += ["--truth-override", args.truth_override]
    if args.prior_npz:
        argv += ["--prior-npz", args.prior_npz]
    if args.prior_fiducial:
        argv.append("--prior-fiducial")
    if args.prior_out_of_grid != "clamp":
        argv += ["--prior-out-of-grid", args.prior_out_of_grid]
    if args.rw_grid != "legacy":
        argv += ["--rw-grid", args.rw_grid]
    if args.sim_out_of_grid != "clamp":
        argv += ["--sim-out-of-grid", args.sim_out_of_grid]

    print(f"training tag={args.tag} steps={args.steps} pairs={args.n_pairs}; "
          "700 steps at 200000 pairs took about 85 s (script-reported) on an idle laptop RTX 4080-class GPU",
          file=sys.stderr)
    _run("fit_anchors_v2", argv, _child_env(data, out))
    ml = out / "ml"
    _print_artifact(ml / f"fit_history_{args.tag}.json")
    _print_artifact(ml / f"neural_response_{args.tag}.pt")
    _print_artifact(ml / f"fit_report_{args.tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
