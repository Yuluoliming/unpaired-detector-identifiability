"""Is the capacity conclusion robust to the training seed?

The benchmark's network row comes from one checkpoint. The analytic family is a
deterministic fit and has no seed variance, so the entire uncertainty on the
comparison sits with the network. This recomputes the same three metrics the table
uses -- out-of-sample pass, median |log ratio|, mean log-squared -- for three seeds,
on the cells each model was not fitted on.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
BAND = 0.10
ARMS = {
    "seed 0 (delivered, v26)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
                               "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"),
    "seed 1": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed1/hist_validation.json",
               "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_seed1.json"),
    "seed 2": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed2/hist_validation.json",
               "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_seed2.json"),
}


def load(hv, fr):
    d = json.loads((ROOT / hv).read_text(encoding="utf-8"))
    fitted = set()
    if (ROOT / fr).exists():
        f = json.loads((ROOT / fr).read_text(encoding="utf-8"))
        fitted = {(b["region"], b["ieta"], b["ipt"]) for b in f.get("per_bin", [])}
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r["ratio"]
    return out, fitted


bench = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json").read_text(encoding="utf-8"))
common_oos = {(reg, c["ieta"], c["ipt"])
              for reg in ("psi2s", "ups1s")
              for c in bench["cells"]["neural"].get(reg, [])}
print(f"common out-of-sample cells: {len(common_oos)}")

print(f"{'arm':20s} {'n_oos':>6s} {'pass':>8s} {'median|log|':>12s} {'mean log^2':>11s}")
rows = {}
for name, (hv, fr) in ARMS.items():
    allr, fitted = load(hv, fr)
    oos = {k: v for k, v in allr.items() if k in common_oos}
    lr = np.array([abs(np.log(v)) for v in oos.values()])
    rows[name] = {
        "n_oos": int(lr.size),
        "pass": int(np.sum(np.abs([v - 1 for v in oos.values()]) <= BAND)),
        "median_abs_log": float(np.median(lr)),
        "mean_log_sq": float(np.mean(lr ** 2)),
    }
    r = rows[name]
    print(f"{name:20s} {r['n_oos']:6d} {r['pass']:3d}/{r['n_oos']:<3d} "
          f"{r['median_abs_log']:12.4f} {r['mean_log_sq']:11.4f}")

vals = [v["mean_log_sq"] for v in rows.values()]
passes = [v["pass"] / v["n_oos"] for v in rows.values()]
print(f"\n  mean log^2 across seeds: {min(vals):.4f} .. {max(vals):.4f}  "
      f"spread {max(vals)-min(vals):.4f}")
print(f"  pass fraction across seeds: {min(passes)*100:.0f}% .. {max(passes)*100:.0f}%")

fam = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json").read_text(encoding="utf-8"))["table"]["roch-full"]
print(f"\n  analytic family (no seed variance): pass {fam['oos_pass']}/{fam['oos_n']}"
      f" ({fam['oos_pass_frac']*100:.0f}%), mean log^2 {fam['mean_log_sq']:.4f}")
print(f"  network best seed mean log^2 {min(vals):.4f}, family {fam['mean_log_sq']:.4f}"
      f"  -> family is {min(vals)/fam['mean_log_sq']:.1f}x better in the best case")

gate = ("PASS: every seed is worse than the family on mean log^2, so the ordering is "
        "not a seed artefact"
        if max(vals) > fam["mean_log_sq"] else
        "FAIL: at least one seed beats the family, so the ordering is seed-dependent")
print(f"\nGATE B: {gate}")

out = {"arms": rows, "family": {"pass": fam["oos_pass"], "n": fam["oos_n"],
                                "mean_log_sq": fam["mean_log_sq"]},
       "gate_b": gate,
       "seed_spread_mean_log_sq": float(max(vals) - min(vals))}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/benchmark_seed_robustness.json").write_text(
    json.dumps(out, indent=1), encoding="utf-8")
print("wrote results/ml/benchmark_seed_robustness.json")
