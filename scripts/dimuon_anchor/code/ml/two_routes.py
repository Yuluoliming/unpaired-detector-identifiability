"""Regenerate the two-truth-route comparison from the two closure artifacts.

This producer was missing from the checkout while results/ml/two_truth_routes.json
was quoted in the paper. It does not retrain anything: it reads the delivered
data-truth arm (v26_meanlim) and the prior-reweighted arm (v29_prior) and applies
the declared |ratio-1| <= 0.10 criterion cell by cell.

Run: python code/ml/two_routes.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
B = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v29_prior" / "hist_validation.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "two_truth_routes.json"
BAND = 0.10


def cells(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for reg, blk in d.get("regions", {}).items():
        for r in blk.get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = float(r["ratio"])
    return out


def main() -> int:
    a, b = cells(A), cells(B)
    keys = sorted(set(a) | set(b))
    flips = sum(1 for k in keys if (abs(a.get(k, 99) - 1) <= BAND)
                != (abs(b.get(k, 99) - 1) <= BAND))
    diffs = [abs(a[k] - b[k]) for k in keys if k in a and k in b]
    per_region = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        ka = [k for k in keys if k[0] == reg and k in a]
        kb = [k for k in keys if k[0] == reg and k in b]
        per_region[reg] = {
            "A": [sum(1 for k in ka if abs(a[k] - 1) <= BAND), len(ka)],
            "B": [sum(1 for k in kb if abs(b[k] - 1) <= BAND), len(kb)],
        }
    rep = {
        "total": {
            "A": [sum(1 for k in keys if k in a and abs(a[k] - 1) <= BAND),
                  sum(1 for k in keys if k in a)],
            "B": [sum(1 for k in keys if k in b and abs(b[k] - 1) <= BAND),
                  sum(1 for k in keys if k in b)],
        },
        "per_region": per_region,
        "band": BAND,
        "A": "data-derived truth",
        "B": "prior-reweighted truth",
        "per_cell": {
            "flips": flips,
            "median_abs_ratio_diff": float(np.median(diffs)),
            "max_abs_ratio_diff": float(np.max(diffs)),
        },
        "sources": {"A": str(A.relative_to(ROOT)).replace("\\", "/"),
                    "B": str(B.relative_to(ROOT)).replace("\\", "/")},
        "note": "recomputed from the two v26-era hist_validation files; convention |ratio-1|<=0.10",
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
