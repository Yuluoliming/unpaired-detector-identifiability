import json, math, sys
import numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/Users/AhrixMarin/Desktop/otus_program/studies/"
CELLS = ["width_ratio_pos_bar", "width_ratio_neg_bar", "width_ratio_pos_end", "width_ratio_neg_end"]

def Ffac(n):
    t = stats.t.ppf(1 - (1 - 0.997) / 4 / 2, n - 1)
    return t * math.sqrt(1 + 1 / n)

def band(vals):  # vals: list of dict cell->value
    n = len(vals); F = Ffac(n); out = {}
    for c in CELLS:
        x = np.array([v[c] for v in vals], float)
        sd = float(x.std(ddof=1))
        out[c] = {"center": float(x.mean()), "sd": sd, "half": 0.033 + F * sd}
    return out

def ok(v, ref, half):
    for c in CELLS:
        x = v.get(c)
        if x is None or not math.isfinite(x): return False
        if abs(x - ref[c]) > half[c]: return False
    return True

def in_band(v, b): return ok(v, {c: b[c]["center"] for c in CELLS}, {c: b[c]["half"] for c in CELLS})
def at_truth(v, b): return ok(v, {c: 1.0 for c in CELLS}, {c: b[c]["half"] for c in CELLS})

def verdict(k, n, level=0.003):
    if stats.binom.cdf(k, n, 0.5) < level: return "response_not_found"
    if stats.binom.sf(k - 1, n, 0.5) < level: return "response_found"
    return "undetermined"

# made-up checks
print("verdict checks (expected nf, undet, found, undet, nf?)")
for k, n in [(0,10),(1,10),(10,10),(7,30),(8,30)]:
    print(k, n, verdict(k, n), "cdf=%.6f sf=%.6f" % (stats.binom.cdf(k,n,0.5), stats.binom.sf(k-1,n,0.5)))
toy = [{c: x for c in CELLS} for x in (0.99,0.995,1.0,1.005,1.01)]
b = band(toy); F5 = Ffac(5)
print("toy F5=%.6f t=%.6f" % (F5, F5/math.sqrt(1.2)))
print("toy center=%.6f sd=%.6f (expect 1.0, 0.0079057) half=%.6f (expect 0.033+F*sd)" % (b[CELLS[0]]["center"], b[CELLS[0]]["sd"], b[CELLS[0]]["half"]))
print("toy in_band 1.0:", in_band(toy[2], b), "at_truth 1.0:", at_truth(toy[2], b),
      "in_band of 1.0+half+1e-3 (expect False):", in_band({c: 1.0+b[c]["half"]+1e-3 for c in CELLS}, b))
print("nan ->", in_band({c: float('nan') for c in CELLS}, b))

P = json.load(open(R + "IDN-B5/S2_paired_runs.json", encoding="utf-8"))["runs"]
U = json.load(open(R + "IDN-B5/S4_unpaired_runs.json", encoding="utf-8"))["runs"]
allr = P + U
print("records", len(P), len(U))
from collections import Counter
print(Counter((r["arch"], r["training"]) for r in allr))
nonfin = [(r["arch"], r["training"], r["seed"]) for r in allr if not all(c in r["test"] and r["test"][c] is not None and math.isfinite(r["test"][c]) for c in CELLS)]
print("nonfinite/missing:", nonfin)
print("keys of first rec:", sorted(P[0].keys()))

def sel(rs, arch, tr): return [r["test"] for r in rs if r["arch"] == arch and r["training"] == tr]
res = {"F_for_n_10": Ffac(10), "bands": {}, "counts": {}, "n_records": [len(P), len(U)]}
for arch in ["mlp_s","mlp_m","mlp_l","fac_m","flow_m"]:
    pr = sel(allr, arch, "paired"); un = sel(allr, arch, "unpaired")
    bd = band(pr); res["bands"][arch] = {"paired": bd}
    k1 = sum(at_truth(v, bd) for v in pr); k2 = sum(in_band(v, bd) for v in un)
    cnt = {"paired_at_truth": [k1, len(pr), verdict(k1, len(pr))],
           "unpaired_in_band": [k2, len(un), verdict(k2, len(un))]}
    if arch == "flow_m":
        pn = sel(allr, arch, "paired_nll"); bn = band(pn); res["bands"][arch]["paired_nll"] = bn
        k3 = sum(at_truth(v, bn) for v in pn); k4 = sum(in_band(v, bn) for v in un)
        cnt["paired_nll_at_truth"] = [k3, len(pn), verdict(k3, len(pn))]
        cnt["unpaired_in_band_paired_nll"] = [k4, len(un), verdict(k4, len(un))]
    res["counts"][arch] = cnt
json.dump(res, open(R + "REV6/REV6_result.json", "w", encoding="utf-8"), indent=1)
print("F10 = %.6f" % res["F_for_n_10"])
for a, d in res["bands"].items():
    for k, bb in d.items():
        print(a, k, " ".join("%s c=%.4f h=%.4f" % (c[12:], bb[c]["center"], bb[c]["half"]) for c in CELLS))
for a, d in res["counts"].items(): print(a, d)
