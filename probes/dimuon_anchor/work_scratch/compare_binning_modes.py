"""Compare the observed-binned and reconstructed-binned closures cell by cell."""
import json
import pathlib

import numpy as np

BAND = 0.10


def load(path):
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r
    return out


a = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json")
b = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_recobinning/hist_validation.json")
ks = sorted(set(a) & set(b))
print(f"common cells {len(ks)}  (observed {len(a)}, reco {len(b)})")
dev = np.array([b[k]["ratio"] / a[k]["ratio"] - 1 for k in ks])
print(f"ratio change: median {np.median(dev)*100:+.2f}%  "
      f"range {dev.min()*100:+.1f}%..{dev.max()*100:+.1f}%")
print("  worst four cells:")
for k in sorted(ks, key=lambda k: -abs(b[k]["ratio"] / a[k]["ratio"] - 1))[:4]:
    print(f"    {k}: observed {a[k]['ratio']:.3f} -> reco {b[k]['ratio']:.3f}")


def cnt(d):
    return sum(1 for v in d.values() if abs(v["ratio"] - 1) <= BAND), len(d)


print(f"\npass: observed {cnt(a)[0]}/{cnt(a)[1]}   reco-binned {cnt(b)[0]}/{cnt(b)[1]}")
flip = [k for k in ks
        if (abs(a[k]["ratio"] - 1) <= BAND) != (abs(b[k]["ratio"] - 1) <= BAND)]
print(f"cells that change pass/fail: {len(flip)}")
for k in flip:
    print(f"  {k}: {a[k]['ratio']:.3f} -> {b[k]['ratio']:.3f}")
