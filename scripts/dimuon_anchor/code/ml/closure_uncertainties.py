"""Per-bin uncertainty on the closure ratio sigma_sim / sigma_data.

The review's item 6: a fixed 10% band is an acceptance threshold, not a measured
uncertainty, so each point needs an error bar and the paper must say what is in it.

Contributions computed here, per slice:
    stat_anchor : the anchor fit's own sigma_err / sigma, from measure_anchor
    stat_truth  : the truth bootstrap, 1/sqrt(2 N_eff) with N_eff the number of
                  distinct observed pairs the slice's truth is resampled from
    tail        : the tail-prior sensitivity of the delivered response, measured on
                  the retrained f_tail arms (0.02/0.04/0.06/0.08): per-bin
                  half-range median 0.54%, maximum 1.01%. A common-mode 1.0%
                  (the maximum) is used, since it moves every slice together.
    total       : the three added in quadrature

Not included, and stated as such: the training-seed scatter (no multi-seed run
exists) and the background-model choice for the Z (the Z is not in this closure).

Run:  python code/ml/closure_uncertainties.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

SUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
# delivered model: v26 (no Z, mean-residual bound)
HV = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_uncertainties.json"
TAIL_REL = 0.010          # max per-bin half-range across the four f_tail arms


def main() -> int:
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    hv = json.loads(HV.read_text(encoding="utf-8"))

    anchor = {}
    for reg, d in summ["regions"].items():
        for s in d["slices"]:
            f = s.get("fit")
            if not s.get("usable") or not f or not f.get("sigma_err"):
                continue
            ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5*(s["abseta"][0]+s["abseta"][1]),
                                             side="right") - 1, 0, len(ETA_EDGES)-2))
            ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5*(s["apt"][0]+s["apt"][1]),
                                             side="right") - 1, 0, len(PT_EDGES)-2))
            anchor[(reg, ie, ip)] = f["sigma_err"] / f["sigma"]

    rows = []
    for reg, blk in hv.get("regions", {}).items():
        for r in blk.get("rows", []):
            k = (reg, r["ieta"], r["ipt"])
            if k not in anchor:
                continue
            n_eff = max(int(r.get("n_kin", 0)), 1)
            stat_t = 1.0 / np.sqrt(2.0 * n_eff)
            stat_a = anchor[k]
            tot = float(np.sqrt(stat_a**2 + stat_t**2 + TAIL_REL**2))
            rows.append({"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                         "ratio": r["ratio"], "n_kin": n_eff,
                         "stat_anchor": stat_a, "stat_truth": stat_t,
                         "tail": TAIL_REL, "total": tot})
    rows.sort(key=lambda x: (x["region"], x["ieta"], x["ipt"]))
    tot = np.array([x["total"] for x in rows])
    print(f"{len(rows)} slices with a usable uncertainty")
    print(f"  median total relative uncertainty: {np.median(tot)*100:.2f}%")
    print(f"  range: {tot.min()*100:.2f}% - {tot.max()*100:.2f}%")
    # NOTE: this used |log ratio| <= 0.10, which is neither the absolute band the
    # paper declares nor the log-symmetric one; it is an accidental hybrid that
    # happens to give the same count on this data. Use the declared band.
    inside = sum(1 for x in rows if abs(x["ratio"] - 1.0) <= 0.10)
    within_err = sum(1 for x in rows
                     if abs(x["ratio"] - 1.0) <= 2.0 * x["total"])
    print(f"  slices inside the 10% band           : {inside}/{len(rows)}")
    print(f"  slices consistent with 1 at 2 sigma  : {within_err}/{len(rows)}")
    print("\n  the second number is the honest one: it accounts for the measured")
    print("  uncertainty instead of a fixed acceptance band.")

    rep = {"n_slices": len(rows), "tail_common_mode": TAIL_REL,
           "median_total_rel_unc": float(np.median(tot)),
           "min_total_rel_unc": float(tot.min()), "max_total_rel_unc": float(tot.max()),
           "pass_fixed_band": inside, "pass_2sigma": within_err, "rows": rows,
           "not_included": ["training-seed scatter (single seed)",
                            "background-model choice for the Z (Z not in this closure)"]}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
