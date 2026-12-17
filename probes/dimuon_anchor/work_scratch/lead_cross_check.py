"""Independent recomputation of the headline closure numbers (Lead's cross-check).

Deliberately does NOT import the project's helpers: it reads the raw per-row ratios
and recounts with plain arithmetic, so it is a third opinion next to the two
auditors. A disagreement here is a real problem; an agreement between all three is
the strongest statement this project can make about its own numbers.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAND = 0.10


def rows(path, regions=("jpsi", "psi2s", "ups1s")):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = []
    for r in regions:
        for x in d["regions"].get(r, {}).get("rows", []):
            out.append((r, x["ieta"], x["ipt"], x["ratio"]))
    return out


def count(rs):
    return sum(1 for *_, ratio in rs if abs(ratio - 1.0) <= BAND), len(rs)


print("=== closure, recounted from raw rows with |ratio-1| <= 0.10 ===")
v10 = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json")
for reg in ("jpsi", "psi2s", "ups1s"):
    sub = [x for x in v10 if x[0] == reg]
    print(f"  {reg:6s} {count(sub)[0]:2d}/{count(sub)[1]}")
print(f"  total  {count(v10)[0]}/{count(v10)[1]}")

print("\n=== same count with the log band, for comparison ===")
nlog = sum(1 for *_, r in v10 if abs(math.log(r)) <= math.log(1.10))
print(f"  |log ratio| <= log 1.10 : {nlog}/{len(v10)}")

print("\n=== truth routes ===")
for tag, path in (("A data", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),
                  ("B prior", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json")):
    p, n = count(rows(path))
    print(f"  {tag:10s} {p}/{n}")

print("\n=== tail sweep, recounted ===")
for ft in ("002", "004", "008"):
    path = f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail{ft}/hist_validation.json"
    if (ROOT / path).exists():
        p, n = count(rows(path))
        print(f"  f_tail 0.{ft[1:]}  {p}/{n}")
print(f"  f_tail 0.06  {count(v10)[0]}/{count(v10)[1]}  (delivered)")

print("\n=== seeds ===")
for tag, path in (("seed0", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),
                  ("seed1", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json"),
                  ("seed2", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json")):
    if (ROOT / path).exists():
        p, n = count(rows(path))
        print(f"  {tag}  {p}/{n}")

print("\n=== in/out of sample split ===")
fitted = set()
fr = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v10_fixedboost.json"
if fr.exists():
    for b in json.loads(fr.read_text(encoding="utf-8")).get("per_bin", []):
        fitted.add((b.get("region"), b.get("ieta"), b.get("ipt")))
ins = [x for x in v10 if (x[0], x[1], x[2]) in fitted]
oos = [x for x in v10 if (x[0], x[1], x[2]) not in fitted]
print(f"  in-sample     {count(ins)[0]}/{count(ins)[1]}")
print(f"  out-of-sample {count(oos)[0]}/{count(oos)[1]}")

print("\n=== per-row ratio extremes (any absurd values?) ===")
rr = sorted(abs(x[3] - 1) for x in v10)
print(f"  min |ratio-1| {rr[0]:.4f}   median {rr[len(rr)//2]:.4f}   max {rr[-1]:.4f}")
print(f"  rows with ratio > 3 or < 0.33: {sum(1 for *_, r in v10 if r > 3 or r < 0.33)}")
