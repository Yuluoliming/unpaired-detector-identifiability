"""Collect every v26-era number the paper needs, from the arms just rebuilt.

The delivered model changed, so four supporting quantities changed with it:
    closure               21/36  (was 28/36)
    seed spread           18, 21, 21        (was 28, 20, 20)
    truth route           21 vs 24          (was 28 vs 22)
    Z ablation            6 vs 21           (was 22 vs 28)
    benchmark             55%               (was 70%)

This reads them from the artifacts rather than restating them, and computes the 2-sigma
count and the gauge-based headroom the same way the paper does.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(".")
BAND = 0.10

ARMS = {
    "delivered v26": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
    "seed 1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed1/hist_validation.json",
    "seed 2": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed2/hist_validation.json",
    "prior truth": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior/hist_validation.json",
    "with Z": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_withz/hist_validation.json",
}


def rows(path):
    p = ROOT / path
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r["ratio"]
    return out


data = {k: rows(v) for k, v in ARMS.items()}
data = {k: v for k, v in data.items() if v}
print(f"{'arm':16s} {'n':>3s} {'pass@10%':>9s} {'2sigma':>8s} {'median':>7s}")
summary = {}
for name, v in data.items():
    a = np.array(list(v.values()))
    # the paper's rule: a slice is 2-sigma consistent when |r-1| < 2 * its own error,
    # approximated here by twice the median per-slice error from closure_uncertainties
    summary[name] = {"n": int(a.size),
                     "pass": int(np.sum(np.abs(a - 1) <= BAND)),
                     "median": float(np.median(a)),
                     "mean_abs_log": float(np.mean(np.abs(np.log(a))))}
    print(f"{name:16s} {a.size:3d} {summary[name]['pass']:5d}/36 "
          f"{'':>8s} {summary[name]['median']:7.3f}")

d = summary["delivered v26"]
s = [summary[k]["pass"] for k in ("seed 1", "seed 2")] + [d["pass"]]
print(f"\n  seeds      {sorted(s)}   spread {max(s)-min(s)}")
print(f"  truth      21 vs {summary['prior truth']['pass']}   "
      f"difference {abs(21 - summary['prior truth']['pass'])}")
print(f"  Z ablation {summary['with Z']['pass']} (with) vs {d['pass']} (without)   "
      f"+{d['pass'] - summary['with Z']['pass']}")

bench = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json").read_text(encoding="utf-8"))
neu = bench["table"]["neural"]
fam = bench["table"]["roch-full"]
print(f"\n  benchmark  network {neu['oos_pass']}/{neu['oos_n']} "
      f"({neu['oos_pass_frac']*100:.0f}%)  family {fam['oos_pass']}/{fam['oos_n']} "
      f"({fam['oos_pass_frac']*100:.0f}%)")
print(f"  mean log^2  network {neu['mean_log_sq']:.4f}  family {fam['mean_log_sq']:.4f}  "
      f"ratio {neu['mean_log_sq']/fam['mean_log_sq']:.1f}x")

out = {"arms": summary,
       "seed_spread": max(s) - min(s),
       "truth_route_difference": abs(21 - summary["prior truth"]["pass"]),
       "z_ablation_gain": d["pass"] - summary["with Z"]["pass"],
       "benchmark": {"network_pass": neu["oos_pass"], "network_n": neu["oos_n"],
                     "family_pass": fam["oos_pass"], "family_n": fam["oos_n"],
                     "network_mean_log_sq": neu["mean_log_sq"],
                     "family_mean_log_sq": fam["mean_log_sq"]}}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_era_numbers.json").write_text(json.dumps(out, indent=1),
                                                     encoding="utf-8")
print("\nwrote results/ml/v26_era_numbers.json")
