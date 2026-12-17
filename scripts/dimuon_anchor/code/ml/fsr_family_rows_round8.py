"""Recover per-seed held-out rows for an FSR family fit JSON (Round 8, I6).

The fit script keeps only representative cells in its output; the paired
bootstrap and McNemar comparison need every seed's 20 held-out rows.  This
re-scores the stored parameter vectors deterministically with the same truth
sample construction and RNG seeds as the fit, without re-fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml import fsr as fsr_mod  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from ml.rochester_baseline_matched import (BB, _anchor, _data_hist,  # noqa: E402
                                           _score)

REGIONS = ("jpsi", "psi2s", "ups1s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    doc = json.loads(Path(args.family).read_text(encoding="utf-8"))
    proto = doc["protocol"]
    n_truth = int(proto.get("n_truth", 60000))
    kernel = fsr_mod.load_kernel(args.kernel)

    bins = {r: _anchor(r) for r in REGIONS}
    data = {r: _data_hist(r) for r in ("psi2s", "ups1s")}
    bb = json.loads(BB.read_text(encoding="utf-8"))
    common = {r: [(x["ieta"], x["ipt"]) for x in bb["cells"]["roch-full"][r]]
              for r in ("psi2s", "ups1s")}
    summary_sigmas = {r: {(ie, ip): bins[r][(ie, ip)]["sigma"]
                          for ie, ip in common[r]} for r in common}
    truths = {r: TruthMixture(r, n_truth, 0, "cpu", fsr_kernel=kernel)
              for r in REGIONS}

    names = ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")
    out = {"family": args.family, "kernel": args.kernel,
           "n_truth": n_truth, "seeds": []}
    for fit in doc["fits"]:
        p = np.array([fit["params"][k] for k in names], dtype=float)
        rows = _score(p, int(fit["seed"]), common, summary_sigmas, data, truths)
        out["seeds"].append({"seed": int(fit["seed"]),
                             "params": {k: float(v) for k, v in zip(names, p)},
                             "rows": rows})
        soft = [r["soft_fit"] for r in rows if r.get("soft_fit") is not None]
        hist = [r["hist_fit"] for r in rows if r.get("hist_fit") is not None]
        print(fit["seed"], "soft", len(soft), "hist", len(hist), flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
