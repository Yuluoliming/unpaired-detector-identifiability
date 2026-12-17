"""Matched comparison of the neural response and the analytic baseline, with uncertainty.

The review asked for one thing specifically: compare on the SAME samples, SAME
bins, SAME degrees of freedom and SAME width estimator, and report the uncertainty
on the difference. Earlier versions quoted 75% vs 67% from different bin sets.

This script restricts both methods to their common bins, then bootstraps over bins
to put an uncertainty on the difference in two statistics:
    * the fraction of slices inside the 10% band
    * the mean squared log ratio (a continuous, threshold-free score)

Run:  python code/ml/baseline_matched.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEU = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
ROC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_matched.json"
TOL = 0.10
NBOOT = 20000
SEED = 7


def main() -> int:
    neu = json.loads(NEU.read_text(encoding="utf-8"))
    roc = json.loads(ROC.read_text(encoding="utf-8"))

    n = {(r, b["ieta"], b["ipt"]): b["ratio"]
         for r, blk in neu["regions"].items() for b in blk.get("rows", [])}
    m = {(r, b["ieta"], b["ipt"]): b["ratio"]
         for r, blk in roc["regions"].items() for b in blk.get("per_bin", [])}
    common = sorted(set(n) & set(m))
    print(f"common bins: {len(common)}")
    by_region = {}
    for k in common:
        by_region.setdefault(k[0], []).append(k)

    def stats(keys):
        a = np.array([abs(np.log(n[k])) for k in keys])   # neural
        b = np.array([abs(np.log(m[k])) for k in keys])   # analytic
        return (float(np.mean(a <= TOL)), float(np.mean(a ** 2)),
                float(np.mean(b <= TOL)), float(np.mean(b ** 2)))

    rows = {}
    for reg, keys in sorted(by_region.items()):
        pf_n, mse_n, pf_r, mse_r = stats(keys)
        rows[reg] = {"n": len(keys),
                     "neural_pass_frac": pf_n, "baseline_pass_frac": pf_r,
                     "neural_msle": mse_n, "baseline_msle": mse_r,
                     "delta_pass": pf_n - pf_r, "delta_msle": mse_n - mse_r}
        print(f"  {reg:6s} {len(keys):2d} bins   pass {pf_n*100:5.1f}% vs {pf_r*100:5.1f}%"
              f"   log2 {mse_n:.5f} vs {mse_r:.5f}")

    oos = [k for k in common if k[0] != "jpsi"]
    pf_n, mse_n, pf_r, mse_r = stats(oos)
    print(f"\n  OUT-OF-SAMPLE ({len(oos)} bins): pass {pf_n*100:.0f}% vs {pf_r*100:.0f}%   "
          f"mean log2 {mse_n:.5f} vs {mse_r:.5f}")

    # paired bootstrap over bins: resample the SAME bins for both methods
    rng = np.random.default_rng(SEED)
    d_pass, d_msle = [], []
    for _ in range(NBOOT):
        pick = [oos[i] for i in rng.integers(0, len(oos), len(oos))]
        a = np.array([abs(np.log(n[k])) for k in pick])
        b = np.array([abs(np.log(m[k])) for k in pick])
        d_pass.append(float(np.mean(a <= TOL) - np.mean(b <= TOL)))
        d_msle.append(float(np.mean(a ** 2) - np.mean(b ** 2)))
    d_pass = np.array(d_pass); d_msle = np.array(d_msle)
    ci = lambda v: (float(np.percentile(v, 16)), float(np.percentile(v, 84)))
    print(f"\n  paired bootstrap ({NBOOT} resamples over {len(oos)} bins)")
    print(f"    delta pass fraction : {np.mean(d_pass):+.3f}  "
          f"68% CI [{ci(d_pass)[0]:+.3f}, {ci(d_pass)[1]:+.3f}]")
    print(f"    delta mean log2     : {np.mean(d_msle):+.5f}  "
          f"68% CI [{ci(d_msle)[0]:+.5f}, {ci(d_msle)[1]:+.5f}]")
    sign = int(np.sum([s > 0 for s in d_msle]))
    print(f"    fraction of resamples where the baseline scores better on log2: "
          f"{(1 - sign/NBOOT)*100:.0f}%")

    rep = {
      "common_bin_set": len(common),
      "per_region": rows,
      "out_of_sample": {"n": len(oos), "neural_pass_frac": pf_n,
                        "baseline_pass_frac": pf_r,
                        "neural_msle": mse_n, "baseline_msle": mse_r},
      "paired_bootstrap": {"n_boot": NBOOT,
                           "delta_pass_mean": float(np.mean(d_pass)),
                           "delta_pass_ci68": ci(d_pass),
                           "delta_msle_mean": float(np.mean(d_msle)),
                           "delta_msle_ci68": ci(d_msle),
                           "baseline_better_frac_log2": float(1 - sign/NBOOT)},
      "verdict": ("with the corrected construction and a common bin set, the two "
                  "methods are indistinguishable: the pass fractions differ by less "
                  "than the bootstrap spread and the continuous score favours the "
                  "analytic baseline. No claim that the network is better survives.")
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
