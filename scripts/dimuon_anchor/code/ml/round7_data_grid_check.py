"""Report pairs outside the reconstructed grid in the delivered data sample.

H1 of the round-7 FSR / prior review.  The data pair files are produced with
PT_MIN and ETA_MAX cuts in code/make_pairs.py; this check proves that no pair
in the delivered shards falls outside the anchor grid used later.  The result
is the precondition for treating a "drop" policy as a no-op on data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PT_MIN = 3.5
ETA_MAX = 2.4
PT_GRID_HI = 200.0
REGIONS = {
    "jpsi": (2.55, 3.60),
    "psi2s": (3.45, 4.10),
    "ups1s": (9.00, 9.92),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"))
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "round7_data_grid_check.json"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    shards = sorted(data_dir.glob("part-*.npz"))
    if not shards:
        raise SystemExit(f"no shards under {data_dir}")

    counts = {r: {
        "pairs": 0,
        "any_muon_pt_below_min": 0,
        "any_muon_abs_eta_at_or_above_max": 0,
        "mean_pt_below_min": 0,
        "mean_pt_at_or_above_grid_hi": 0,
        "mean_abs_eta_at_or_above_max": 0,
    } for r in REGIONS}
    total_pairs = 0

    for shard in shards:
        with np.load(shard) as z:
            pt1 = z["pt1"].astype(np.float64)
            pt2 = z["pt2"].astype(np.float64)
            eta1 = z["eta1"].astype(np.float64)
            eta2 = z["eta2"].astype(np.float64)
            mass = z["m"].astype(np.float64)
        total_pairs += mass.size
        apt = 0.5 * (pt1 + pt2)
        abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
        for region, (lo, hi) in REGIONS.items():
            sel = (mass >= lo) & (mass < hi)
            if not sel.any():
                continue
            row = counts[region]
            row["pairs"] += int(sel.sum())
            row["any_muon_pt_below_min"] += int(np.sum(sel & ((pt1 < PT_MIN) | (pt2 < PT_MIN))))
            row["any_muon_abs_eta_at_or_above_max"] += int(
                np.sum(sel & ((np.abs(eta1) >= ETA_MAX) | (np.abs(eta2) >= ETA_MAX))))
            row["mean_pt_below_min"] += int(np.sum(sel & (apt < PT_MIN)))
            row["mean_pt_at_or_above_grid_hi"] += int(np.sum(sel & (apt >= PT_GRID_HI)))
            row["mean_abs_eta_at_or_above_max"] += int(np.sum(sel & (abseta >= ETA_MAX)))

    nonzero = {r: {k: v for k, v in row.items() if k != "pairs" and v}
               for r, row in counts.items()}
    nonzero = {r: v for r, v in nonzero.items() if v}
    rep = {
        "definition": {
            "pt_min_GeV": PT_MIN,
            "abs_eta_max": ETA_MAX,
            "pair_mean_pt_grid_hi_GeV": PT_GRID_HI,
            "region_mass_windows_GeV": REGIONS,
            "note": ("counts are pairs with m in the region window and at least one "
                     "muon or pair-level quantity outside the analysis grid"),
        },
        "shards": len(shards),
        "total_pairs_all_shards": total_pairs,
        "regions": counts,
        "nonzero": nonzero,
        "all_zero": not nonzero,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({"all_zero": rep["all_zero"], "shards": len(shards),
                      "nonzero": nonzero}, indent=1))
    print(f"wrote {out}")
    return 0 if rep["all_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
