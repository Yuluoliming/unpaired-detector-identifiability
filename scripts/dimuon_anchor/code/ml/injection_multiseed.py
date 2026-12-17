"""Aggregate the injection-chain replicates (Q1).

Seed 0 is results/ml/injection_chain.json; seeds 1 and 2 are written by
injection_chain.py --seed N --out.  The point of the replicate is not a new
central value but a check that the instrument bias (a low, b about one third,
c flat) is stable enough to quote as a limitation.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILES = [("seed0", "injection_chain.json"),
         ("seed1", "injection_chain_seed1.json"),
         ("seed2", "injection_chain_seed2.json")]
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_multiseed.json"


def main() -> int:
    runs = {}
    for name, fn in FILES:
        p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / fn
        if not p.exists():
            print("missing", p)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["runs"]:
            s = float(r["sigma_phi_injected"])
            lc = r["learned_core"]
            runs.setdefault(s, []).append({
                "seed": name,
                "a": float(lc["a_core_median"]),
                "b": float(lc["b_core_median"]),
                "c": float(lc["c_core_median"]),
                "n_pass": int(r["closure"]["n_pass"]),
                "n": int(r["closure"]["n"]),
                "median_ratio": float(r["closure"]["median_ratio"]),
            })
    rows = []
    for s in sorted(runs):
        rr = runs[s]
        rows.append({
            "sigma_phi_injected": s,
            "n_seeds": len(rr),
            "a_median": float(np.median([x["a"] for x in rr])),
            "a_range": [float(min(x["a"] for x in rr)), float(max(x["a"] for x in rr))],
            "b_median": float(np.median([x["b"] for x in rr])),
            "b_range": [float(min(x["b"] for x in rr)), float(max(x["b"] for x in rr))],
            "c_median": float(np.median([x["c"] for x in rr])),
            "c_range": [float(min(x["c"] for x in rr)), float(max(x["c"] for x in rr))],
            "closure_pass": [int(x["n_pass"]) for x in rr],
            "closure_n": [int(x["n"]) for x in rr],
            "median_ratio": [float(x["median_ratio"]) for x in rr],
            "rows": rr,
        })
    rep = {"injected": {"a0": 0.0090, "b_slope": 3.3e-4,
                        "sigma_eta": 3.0e-4, "sb": 3.8},
           "files": [f for _, f in FILES],
           "rows": rows,
           "reading": ("a is recovered 7-13% low, b about one third of the injected "
                       "value, and c stays near 1.5e-4 while the injected c changes "
                       "by a factor of ten; the closure can still pass most slices, "
                       "so it does not certify the angular response."),
           "caveat": "three training seeds per injected value, one truth sample each; "
                     "not a covariance and not an independent detector truth."}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("sigma_phi_injected","n_seeds","a_median",
                                         "b_median","c_median","closure_pass")}
                      for r in rows], indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
