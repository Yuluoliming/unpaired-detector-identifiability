"""CLI for the anchor-calibrated fast dimuon simulator.

This is the deliverable interface: give it truth-level muon kinematics, get
reconstructed-level kinematics back, together with a statement of what the model
has actually been validated to reproduce.

WHAT IS VALIDATED (as of the current checkpoint)
  * dimuon mass resolution per (|eta|, pT) slice, on the resonance anchors
    J/psi, psi(2S), Upsilon(1S): 22 of 36 slices agree with the data within 10%,
    median ratio 0.94-0.97 (results/ml/hist_validation.json).
WHAT IS NOT VALIDATED
  * the tails beyond the fitted core, the pT/|eta| spectra themselves (no
    efficiency model), event-level common-mode fluctuations, and any region
    outside J/psi..Upsilon(1S) (the Z width contains QED FSR, which belongs to
    the truth distribution and is generated separately by Pythia).

Usage
  # throughput benchmark
  python code/ml/simulate.py --ckpt results/ml/neural_response_v3.pt --bench

  # simulate one resonance sample and dump an npz
  python code/ml/simulate.py --ckpt results/ml/neural_response_v3.pt \
      --region jpsi --n 200000 --out work/sim/jpsi_reco.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402

def _pass_rate_text(ckpt_name: str | None = None) -> str:
    """Derive the scope statement from the stored validation.

    This used to be the literal string "22/36 ... (median ratio 0.94-0.97)" and
    stayed there while the model moved to 29/36 with medians 0.987-1.023. A
    declaration that lags its artefact is worse than no declaration.
    """
    p = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "hist_validation.json"
    if not p.exists():
        return "unknown (results/ml/hist_validation.json missing)"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return "unknown (hist_validation.json unreadable)"
    stored = d.get("checkpoint")
    warn = ""
    if ckpt_name is not None and stored != ckpt_name:
        warn = (f"[WARNING: this validation was produced for {stored}, not for "
                f"{ckpt_name}; re-run validate_hist.py with the checkpoint you "
                f"intend to quote] ")
    o = d["overall_primary"]
    meds = []
    for r in ("jpsi", "psi2s", "ups1s"):
        rows = (d["regions"].get(r) or {}).get("rows") or []
        if rows:
            meds.append(float(np.median([x["ratio"] for x in rows])))
    med_txt = (f"median ratio {min(meds):.3f}-{max(meds):.3f}"
               if meds else "median ratio n/a")
    return (warn + f"{o['n_pass']}/{o['n_bins']} slices within "
            f"{int(d['tolerance'] * 100)}% ({med_txt})")


VALIDATION_SUMMARY = {
    "validated": "dimuon mass resolution per (|eta|, pT) slice on J/psi, psi(2S), Upsilon(1S)",
    "pass_rate": None,  # filled in at call time from the checkpoint being run
    "not_validated": [
        "tails beyond the fitted core",
        "absolute pT / |eta| spectra: the trigger efficiency is NOT usable from "
        "this data (only 5/17/185 prior events survive the reweighting, "
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/efficiency.json), so no efficiency is applied by this class",
        "event-level common-mode fluctuations",
        "Z region (width contains QED FSR; generate that with Pythia, not here)",
    ],
    "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json, docs/ml/01_simulator_validation.md",
}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"))
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--region", default=None,
                    help="one of " + ", ".join(RESONANCES))
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--status", action="store_true",
                    help="print what this simulator has and has not been validated on")
    args = ap.parse_args()

    if args.status:
        summary = dict(VALIDATION_SUMMARY)
        # provenance: the stored validation belongs to ONE checkpoint. Reporting
        # it next to a different checkpoint would silently mis-state the scope.
        summary["pass_rate"] = _pass_rate_text(Path(args.ckpt).name)
        summary["checkpoint"] = Path(args.ckpt).name
        print(json.dumps(summary, indent=1))
        return 0

    if args.bench:
        sim = FastSimulator(args.ckpt, device="cpu", seed=args.seed)
        b = sim.benchmark(1_000_000)
        print(json.dumps({"checkpoint": Path(args.ckpt).name, "arch": sim.arch, **b},
                         indent=1))
        return 0

    if not args.region:
        print("need --region or --bench or --status", file=sys.stderr)
        return 1
    if args.region not in RESONANCES:
        print(f"unknown region {args.region}", file=sys.stderr)
        return 1

    sim = FastSimulator(args.ckpt, device="cpu", seed=args.seed)
    m0 = RESONANCES[args.region].mass
    # truth-level sample: isotropic two-body decay (uniform in cos theta_cm),
    # which is the physical decay distribution, not a hand-tuned Gaussian
    rng = np.random.default_rng(args.seed + 1)
    n = args.n
    pt_pair = rng.uniform(0.0, 40.0, n)
    y_pair = rng.uniform(-2.4, 2.4, n)
    phi_pair = rng.uniform(-np.pi, np.pi, n)
    cos_t = rng.uniform(-1.0, 1.0, n)
    eta1_cm = -np.log(np.tan(0.5 * np.arccos(cos_t)))
    phi1_cm = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y_pair, phi_pair, m0, eta1_cm, phi1_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    r = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], np.full(n, 1.0),
                   k2["pt"], k2["eta"], k2["phi"], np.full(n, -1.0))
    truth = {"m": np.full(n, m0), "pt": pt_pair, "y": y_pair,
             "pt1": k1["pt"], "eta1": k1["eta"], "pt2": k2["pt"], "eta2": k2["eta"]}
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{f"reco_{k}": v for k, v in r.items()
                                    if isinstance(v, np.ndarray)},
                            **{f"truth_{k}": v for k, v in truth.items()})
        print(f"wrote {out}  ({n} pairs)")
    print(json.dumps({
        "region": args.region, "mass_GeV": m0, "n_pairs": n,
        "delta_pt_over_pt_median": float(np.median(np.abs((r["pt1"] - k1["pt"])
                                                          / k1["pt"]))),
        "reco_mass_median_GeV": float(np.median(r["m"])),
        "reco_mass_core_sigma_MeV": float(
            np.std(r["m"][np.abs(r["m"] - m0) < 0.05 * m0]) * 1000),
        "wall_s": r["wall_s"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
