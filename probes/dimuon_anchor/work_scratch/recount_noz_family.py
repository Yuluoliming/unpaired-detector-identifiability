"""Recount every closure on the no-Z family, now that v17 is the delivered model.

All supporting arms (v11, v12, v13, v14, v15) were trained with `--regions jpsi`;
only the old delivered checkpoint v10 carried the three Z position bins. That means
the previous comparisons mixed the Z effect with whatever the arm was meant to vary.
This recounts every arm under one convention and reports the honest spread.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAND = 0.10

ARMS = {
    "delivered v17 (no Z)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json",
    "old v10 (with Z)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
    "seed 1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json",
    "seed 2": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json",
    "f_tail 0.02": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail002/hist_validation.json",
    "f_tail 0.04": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json",
    "f_tail 0.08": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json",
    "truth: prior (all events)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json",
    "held-out: data truth": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json",
    "held-out: prior truth": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json",
}


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return {(reg, r["ieta"], r["ipt"]): r["ratio"]
            for reg in ("jpsi", "psi2s", "ups1s")
            for r in d["regions"].get(reg, {}).get("rows", [])}


print(f"{'arm':30s} {'pass':>8s}   per-region")
counts = {}
for name, path in ARMS.items():
    if not (ROOT / path).exists():
        print(f"{name:30s}   MISSING")
        continue
    r = rows(path)
    ok = sum(1 for v in r.values() if abs(v - 1) <= BAND)
    counts[name] = ok
    per = []
    for reg in ("jpsi", "psi2s", "ups1s"):
        sub = [v for k, v in r.items() if k[0] == reg]
        per.append(f"{sum(1 for v in sub if abs(v-1) <= BAND)}/{len(sub)}")
    print(f"{name:30s} {ok:3d}/{len(r):<3d}   {' '.join(per)}")

print()
seeds = [counts.get("delivered v17 (no Z)"), counts.get("seed 1"), counts.get("seed 2")]
tails = [counts.get("f_tail 0.02"), counts.get("f_tail 0.04"),
         counts.get("delivered v17 (no Z)"), counts.get("f_tail 0.08")]
print(f"seed scatter  : {seeds}  spread {max(seeds)-min(seeds)}")
print(f"tail sweep    : {tails}  spread {max(tails)-min(tails)}")
print(f"truth routes  : {counts.get('delivered v17 (no Z)')} vs "
      f"{counts.get('truth: prior (all events)')}")
print(f"held-out      : {counts.get('held-out: data truth')} vs "
      f"{counts.get('held-out: prior truth')}")
