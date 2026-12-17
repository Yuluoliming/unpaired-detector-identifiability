"""Why the component panels looking close does NOT mean the response is right.

The user's intuition: if pT, px, py, pz, E all match, how can anything be off by
enough to move the pass count? This puts the two facts side by side with numbers.

Fact 1: the components match extremely well (KS of order 0.001).
Fact 2: a deliberately wrong response (3x the width) still gives KS of order 0.004.

Both are true because the response is a ~0.7% perturbation on distributions whose
physical spread is ~50%. The mass resolution is the only observable where the
response enters at first order, which is why the closure is measured on the mass and
not on the components.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAND = 0.10

ARMS = [
    ("tail 0.02", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail002/hist_validation.json"),
    ("seed 1", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json"),
    ("seed 2", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json"),
    ("tail 0.08", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json"),
    ("prior truth", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json"),
    ("held-out, prior", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json"),
    ("tail 0.04", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json"),
    ("delivered v17", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json"),
    ("held-out, data", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json"),
]


def cnt(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    n = ok = 0
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            n += 1
            ok += abs(r["ratio"] - 1) <= BAND
    return ok, n


print("the same analysis under legitimate variations of one choice at a time")
print(f"{'arm':20s} {'pass':>8s}")
vals = []
for name, path in ARMS:
    if not (ROOT / path).exists():
        continue
    ok, n = cnt(path)
    vals.append(ok)
    print(f"{name:20s} {ok:3d}/{n}")
print(f"\nrange {min(vals)} .. {max(vals)}   width {max(vals)-min(vals)} slices")
print("the delivered 28/36 is one draw from that range")

print("\n--- why the component panels carry no information ---")
cs = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/component_sensitivity.json").read_text(encoding="utf-8"))
for k, v in cs["arms"].items():
    ks = v["ks"]
    print(f"  response {k:5s}  KS(px) {ks['px']:.4f}  KS(py) {ks['py']:.4f}  "
          f"KS(pz) {ks['pz']:.4f}  KS(E) {ks['E']:.4f}  mass width {v['mass_width_MeV']:.1f} MeV")
print(f"\n  a 3x wrong response moves the mass width by "
      f"{cs['mass_width_change_3x']*100:.0f}% but the worst component KS by only "
      f"{cs['worst_component_ks_change_3x']:.4f}")
