"""Measure how the pseudo-data anchor widths move with the injected angular smearing.

This is a diagnostic for the full-chain injection: it runs the same pseudo-data
generation and anchor fits as code/ml/injection_chain.py, but stops before
training, so the pseudo-anchor table can be compared across injected sigma_phi.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.injection_chain import (A0, B_SLOPE, M0, SIGMA_ETA,  # noqa: E402
                                anchors_from_pseudo, inject, truth_from_pairs)
from ml.validate_hist import load_kinematics  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", nargs="+", type=float, default=[1e-4, 1e-3])
    ap.add_argument("--n-data", type=int, default=1_200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json")
    args = ap.parse_args()

    kin = load_kinematics(2.55, 3.60, cap=args.n_data, split="all")
    truth0 = truth_from_pairs(kin["pt1"], kin["eta1"], kin["phi1"],
                              kin["pt2"], kin["eta2"], kin["phi2"], M0, "cpu")
    out = {"injected": {"a0": A0, "b_slope": B_SLOPE, "sigma_eta": SIGMA_ETA},
           "n_data": int(kin["pt1"].size), "runs": []}
    for sigma_phi in args.sigmas:
        rng = np.random.default_rng(args.seed + 17)
        d = inject(truth0, sigma_phi, rng)
        targets = anchors_from_pseudo(d, rng)
        rows = []
        for (e, p), t in sorted(targets.items()):
            rows.append({"ieta": e, "ipt": p, "sigma_MeV": 1000.0 * t["sigma"],
                         "mu_GeV": t["mu"], "yield": t["yield"]})
        out["runs"].append({"sigma_phi_injected": sigma_phi,
                            "n_anchors": len(targets), "anchors": rows})
        print(f"sigma_phi={sigma_phi:.1e}: {len(targets)} anchors, "
              f"median width={np.median([r['sigma_MeV'] for r in rows]):.2f} MeV")

    # ratio of each cell between the first and last run
    a = {(r["ieta"], r["ipt"]): r["sigma_MeV"] for r in out["runs"][0]["anchors"]}
    b = {(r["ieta"], r["ipt"]): r["sigma_MeV"] for r in out["runs"][-1]["anchors"]}
    common = sorted(set(a) & set(b))
    ratios = [b[k] / a[k] for k in common]
    out["comparison"] = {"first": out["runs"][0]["sigma_phi_injected"],
                         "last": out["runs"][-1]["sigma_phi_injected"],
                         "n_common": len(common),
                         "median_ratio": float(np.median(ratios)) if ratios else None,
                         "range": [float(min(ratios)), float(max(ratios))] if ratios else None,
                         "cells": [{"ieta": k[0], "ipt": k[1], "ratio": b[k] / a[k]} for k in common]}
    path = Path(args.out)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
