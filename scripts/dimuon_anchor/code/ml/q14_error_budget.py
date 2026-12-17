"""Q14: total per-slice error budget and the 2-sigma closure count.

Starts from closure_uncertainties.json (anchor fit + truth bootstrap + 1% tail),
adds the six-seed per-cell scatter and a 2% anchor background-order term, and
recomputes both the fixed 10% pass count and the 2-sigma count.  Correlated
components are combined in quadrature; this is stated as an approximation.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json"
SEEDS = [
    "v26_meanlim", "v26_seed1", "v26_seed2",
    "v30_seed3", "v30_seed4", "v30_seed5",
]
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_error_budget.json"


def load_seed(name: str) -> dict:
    p = ROOT / f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{name}/hist_validation.json"
    d = json.loads(p.read_text())
    out = {}
    for reg, block in d["regions"].items():
        for row in block.get("rows", []):
            if row.get("ratio") is None or not np.isfinite(row["ratio"]):
                continue
            out[(reg, row["ieta"], row["ipt"])] = float(row["ratio"])
    return out


def main() -> None:
    base = json.loads(BASE.read_text())
    seed_maps = {s: load_seed(s) for s in SEEDS}
    rows = []
    for r in base["rows"]:
        key = (r["region"], r["ieta"], r["ipt"])
        ratios = [m[key] for m in seed_maps.values() if key in m]
        seed_rel = float(np.std(ratios, ddof=1)) if len(ratios) >= 2 else 0.0
        bg_rel = 0.02  # inclusive anchor width spread across linear/quadratic/cubic
        total = float(np.sqrt(r["stat_anchor"] ** 2 + r["stat_truth"] ** 2
                              + r["tail"] ** 2 + seed_rel ** 2 + bg_rel ** 2))
        rows.append({**r, "seed_rel_std": seed_rel, "bg_order": bg_rel,
                     "total_with_seed_bg": total,
                     "within_10pct": abs(r["ratio"] - 1) <= 0.10,
                     "within_2sigma": abs(r["ratio"] - 1) <= 2 * total})
    n = len(rows)
    totals = np.array([r["total_with_seed_bg"] for r in rows])
    per_seed = {}
    for name, m in seed_maps.items():
        vals = []
        for r in rows:
            key = (r["region"], r["ieta"], r["ipt"])
            if key not in m:
                continue
            ratio = m[key]
            err = float(np.sqrt(r["stat_anchor"] ** 2 + r["stat_truth"] ** 2
                                + r["tail"] ** 2))
            vals.append({"ratio": ratio, "within_10pct": abs(ratio - 1) <= 0.10,
                         "within_2sigma": abs(ratio - 1) <= 2 * err})
        per_seed[name] = {
            "n": len(vals),
            "pass_fixed_band": int(sum(v["within_10pct"] for v in vals)),
            "pass_2sigma_base_error": int(sum(v["within_2sigma"] for v in vals)),
        }
    rep = {
        "n_slices": n,
        "components": "anchor fit + truth bootstrap + 1% tail (base) + six-seed per-cell std + 2% anchor background order",
        "caution": "components are combined in quadrature although seed and anchor scatter are correlated; the result is an approximate budget, not a covariance.",
        "median_total_rel_unc": float(np.median(totals)),
        "min_total_rel_unc": float(totals.min()),
        "max_total_rel_unc": float(totals.max()),
        "pass_fixed_band": int(sum(r["within_10pct"] for r in rows)),
        "pass_2sigma": int(sum(r["within_2sigma"] for r in rows)),
        "base_pass_2sigma": base["pass_2sigma"],
        "median_seed_rel_std": float(np.median([r["seed_rel_std"] for r in rows])),
        "max_seed_rel_std": float(np.max([r["seed_rel_std"] for r in rows])),
        "per_seed": per_seed,
        "rows": rows,
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in rep if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()