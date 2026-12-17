"""What is the total uncertainty on the headline count, and what survives it?

Each contribution measured so far: reference +/-8, truth route +/-6, seed +/-4,
tail +/-7. If they are independent they add in quadrature. This also computes the
alternative headline -- the median ratio and its scatter -- because a pass count whose
error bar is a third of its range cannot be the paper's central number.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r["ratio"]
    return out


delivered = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json")
prior = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json")
s1 = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json")
s2 = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json")

src = {"reference": 8, "truth route": 6, "seed": 4, "tail": 7}
quad = float(np.sqrt(sum(v * v for v in src.values())))
print("uncertainty on the pass count")
for k, v in src.items():
    print(f"  {k:12s} +/-{v}")
print(f"  quadrature   +/-{quad:.1f}  slices out of 36  ({quad/36*100:.0f}%)")

print("\nthe alternative headline: median ratio")
arms = {"delivered v17": delivered, "seed 1": s1, "seed 2": s2, "prior truth": prior}
for name, d in arms.items():
    v = np.array(list(d.values()))
    print(f"  {name:14s} median {np.median(v):.3f}  "
          f"IQR [{np.percentile(v,25):.3f}, {np.percentile(v,75):.3f}]  "
          f"mean |log| {np.mean(np.abs(np.log(v))):.4f}")

print("\nper-region medians (the bias pattern)")
for reg in ("jpsi", "psi2s", "ups1s"):
    v = np.array([r for k, r in delivered.items() if k[0] == reg])
    print(f"  {reg:7s} median {np.median(v):.3f}  n={v.size}")

# in vs out
fr = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v17_jpsi_only.json").read_text(encoding="utf-8"))
fitted = {(b["region"], b["ieta"], b["ipt"]) for b in fr.get("per_bin", [])}
ins = np.array([r for k, r in delivered.items() if k in fitted])
oos = np.array([r for k, r in delivered.items() if k not in fitted])
print(f"\n  in-sample      median {np.median(ins):.3f}  n={ins.size}")
print(f"  out-of-sample  median {np.median(oos):.3f}  n={oos.size}")
print(f"  difference     {np.median(oos)-np.median(ins):+.3f}")
