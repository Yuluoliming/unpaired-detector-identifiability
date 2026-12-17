"""Does the claimed 13% mass spread survive a matched (|eta|, pT) comparison?

The mass-independence test compares sigma_m/mu at the three resonances, whose
median muon pT differ (12.7, 10.8, 9.4 GeV). A pT-dependent response can therefore
produce a mass trend with no mass dependence at all. This script:

  1. lists every (|eta|, pT) cell where all three resonances have a usable anchor;
  2. compares sigma_m/mu inside those common cells;
  3. forward-folds the five-parameter Rochester family fitted on J/psi only
     (results/ml/rochester_baseline.json) to psi(2S) and Upsilon, and checks
     whether the family reproduces the same spread.

No new fit is invented: the family parameters and per-bin predictions are the
existing delivered artifact. The point is to see whether "mass independence" is
a mass effect or a kinematics effect.

Run: python code/ml/mass_independence_matched.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
ROCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "mass_independence_matched.json"


def cell_of(s):
    ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * sum(s["abseta"]), side="right") - 1,
                     0, len(ETA_EDGES) - 2))
    ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * sum(s["apt"]), side="right") - 1,
                     0, len(PT_EDGES) - 2))
    return ie, ip


def main() -> int:
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    roch = json.loads(ROCH.read_text(encoding="utf-8"))
    cells = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        for s in summ["regions"][region]["slices"]:
            f = s.get("fit")
            if not s.get("usable") or not f:
                continue
            cells.setdefault(cell_of(s), {})[region] = {
                "sigma": float(f["sigma"]), "mu": float(f["mu"]),
                "rel": float(f["sigma"] / f["mu"]),
            }
    common = {k: v for k, v in cells.items() if len(v) == 3}
    print(f"common usable cells: {len(common)}")

    rows = []
    for k, v in sorted(common.items()):
        j = v["jpsi"]["rel"]
        row = {"ieta": k[0], "ipt": k[1],
               "jpsi_rel": j, "psi2s_rel": v["psi2s"]["rel"],
               "ups1s_rel": v["ups1s"]["rel"],
               "psi2s_over_jpsi": v["psi2s"]["rel"] / j,
               "ups1s_over_jpsi": v["ups1s"]["rel"] / j}
        rows.append(row)
        print(f"  eta {k[0]} pt {k[1]}: J/psi {j*100:.3f}%  "
              f"psi2s {row['psi2s_over_jpsi']:.3f}  ups {row['ups1s_over_jpsi']:.3f}")

    def med(region):
        return float(np.median([v[region]["rel"] for v in common.values()]))

    # family: ratio = sigma_family / sigma_measured; forward prediction per cell
    fam = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        for b in roch["regions"][region]["per_bin"]:
            fam[(region, b["ieta"], b["ipt"])] = b["ratio"]
    fam_rel = {}
    for k, v in common.items():
        for region in ("jpsi", "psi2s", "ups1s"):
            r = fam.get((region, k[0], k[1]))
            if r is not None:
                fam_rel.setdefault(region, []).append(v[region]["sigma"] * r / v[region]["mu"])

    rep = {
        "n_common_cells": len(common),
        "common_cells": rows,
        "measured_median_rel_sigma_over_mu": {
            r: med(r) for r in ("jpsi", "psi2s", "ups1s")},
        "measured_ratio_to_jpsi": {
            "psi2s": med("psi2s") / med("jpsi"),
            "ups1s": med("ups1s") / med("jpsi"),
        },
        "family_median_rel_sigma_over_mu": {
            r: float(np.median(fam_rel[r])) for r in fam_rel},
        "family_ratio_to_jpsi": (
            {k: float(np.median(fam_rel[k]) / np.median(fam_rel["jpsi"]))
             for k in ("psi2s", "ups1s")} if all(r in fam_rel for r in ("jpsi", "psi2s", "ups1s")) else {}),
        "reading": ("if the measured ratios to J/psi stay away from unity in "
                    "common cells while the family predicts them, the spread is a "
                    "kinematic response, not a mass dependence; if both are near "
                    "unity, the 13% inclusive spread was a pT-mixture effect"),
        "sources": {"anchors": str(SUMMARY), "family": str(ROCH)},
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print()
    print("median rel sigma/mu (common cells):",
          {k: round(v * 100, 3) for k, v in rep["measured_median_rel_sigma_over_mu"].items()})
    print("ratios to J/psi:", {k: round(v, 3) for k, v in rep["measured_ratio_to_jpsi"].items()})
    print("family ratios to J/psi:", {k: round(v, 3) for k, v in rep["family_ratio_to_jpsi"].items()})
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
