"""Third-round read-only arithmetic on the 10-31 package results (no project code is run)."""
import itertools
import json
import math
import os
import random
import sys

import numpy as np

R = sys.argv[1]
ml = os.path.join(R, "results", "ml")
d = np.load(os.path.join(ml, "fisher_jacobian.npz"), allow_pickle=False)
J, w, cells = d["J"], d["widths"], d["cells"].astype(int)
th = np.array([0.009, 3.3e-4, 3e-4, 1e-4])
Jn = J * th / w[:, None]
names = ("a0", "b", "eta", "phi")


def rep(sel, rel, label):
    C = np.asarray(rel)[sel] if np.ndim(rel) else np.full(sel.sum(), rel)
    F = (Jn[sel] / C[:, None]).T @ (Jn[sel] / C[:, None])
    cond = 100 / np.sqrt(np.diag(F))
    marg = 100 * np.sqrt(np.diag(np.linalg.pinv(F)))
    print(f"  {label:44s} conditional " + " ".join(f"{x:8.2f}" for x in cond) + "  | marginal " + " ".join(f"{x:9.2f}" for x in marg))


print("== (a) conditional and marginal, % of theta0: a0 b eta phi")
allc = np.ones(len(w), bool)
rep(allc, 0.01, "all 20, flat 1%")

a = json.load(open(os.path.join(R, "results", "anchoring", "summary.json")))["regions"]["jpsi"]
meas = {}
for s in a["slices"]:
    ie = [0, .6, 1.2, 1.8].index(s["abseta"][0]); ip = [3.5, 5, 8, 15, 40].index(s["apt"][0])
    f = s["fit"]
    meas[(ie, ip)] = (f["sigma"], f["sigma_err"], s["usable"], f["yield_events"], s["n_window"], f["mu"])
err = np.array([meas[tuple(c)][1] / meas[tuple(c)][0] if meas[tuple(c)][2] else 1e9 for c in cells])
print("  measured rel. errors %:", {tuple(int(x) for x in c): round(100 * e, 2) for c, e in zip(cells, err) if e < 1e8})
print("  median over usable:", round(100 * float(np.median(err[err < 1e8])), 3), "%")
rep(allc, 0.0043, "all 20, flat 0.43% (the 'measured median')")
rep(allc, np.maximum(err, 1e-9), "per-cell measured errors, unusable cell removed")
syst = np.sqrt(err ** 2 + 0.02 ** 2)
rep(allc, syst, "per-cell measured + 2% background order")
ipt = cells[:, 1]
keep = np.isin(ipt, [1, 2, 3])
rep(ipt != 4, np.maximum(err, 1e-9), "no 40-200, per-cell errors")
rep(keep, np.maximum(err, 1e-9), "12 training cells, per-cell errors")

print("\n== (b) best 4-cell subsets on the saved Jacobian (flat 1%, absolute units as in the paper)")
Fc = (J / (0.01 * w)[:, None])
res = []
for S in itertools.combinations(range(20), 4):
    F = Fc[list(S)].T @ Fc[list(S)]
    ev = np.linalg.eigvalsh(F)
    res.append((1 / math.sqrt(max(ev[0], 1e-30)), S))
res.sort()
vals = np.array([r[0] for r in res])
F20 = Fc.T @ Fc
print("  20-cell", 1 / math.sqrt(np.linalg.eigvalsh(F20)[0]), " best4", vals[0], " median4", np.median(vals))
for v, S in res[:5]:
    print("   ", round(v, 7), [tuple(int(x) for x in cells[i]) for i in S], "n(40-200)=", sum(cells[i][1] == 4 for i in S))
n4 = np.array([sum(cells[i][1] == 4 for i in S) for _, S in res])
for k in range(5):
    if (n4 == k).any():
        print(f"   subsets with {k} of the 40-200 cells: n={int((n4 == k).sum())}, median {np.median(vals[n4 == k]):.2e}, best {vals[n4 == k].min():.2e}")

print("\n== (c) 20 held-out cells (psi2s+ups1s): network hist vs family")
fam = json.load(open(os.path.join(ml, "rochester_baseline.json")))
net = json.load(open(os.path.join(ml, "v26_meanlim", "hist_validation.json")))
rows = []
for reg in ("psi2s", "ups1s"):
    nr = {(r["ieta"], r["ipt"]): r for r in net["regions"][reg]["rows"]}
    for b in fam["regions"][reg]["per_bin"]:
        k = (b["ieta"], b["ipt"])
        if k in nr:
            rows.append((reg, k, b["ratio"], nr[k]["ratio"]))


def stats(sel, label):
    f = [math.log(x[2]) ** 2 for x in sel]; n = [math.log(x[3]) ** 2 for x in sel]
    D = [a - b for a, b in zip(n, f)]; obs = sum(D) / len(D)
    r = random.Random(1); T = 40000
    hit = sum(abs(sum(x * r.choice((-1, 1)) for x in D)) / len(D) >= abs(obs) for _ in range(T))
    pf = sum(abs(x[2] - 1) <= .1 for x in sel); pn = sum(abs(x[3] - 1) <= .1 for x in sel)
    print(f"  {label:26s} n={len(sel)} family(soft) {sum(f) / len(f):.4f} network(hist) {sum(n) / len(n):.4f} ratio {sum(n) / max(sum(f), 1e-9):.2f} sign-flip p {hit / T:.3f} pass {pf} vs {pn}")
    # med |log|
    print(f"  {'':26s} median|log| family {np.median([abs(math.log(x[2])) for x in sel]):.4f} network {np.median([abs(math.log(x[3])) for x in sel]):.4f}")


stats(rows, "all")
stats([x for x in rows if not (x[0] == "ups1s" and x[1] == (3, 2))], "drop failed fit")

print("\n== (d) anchor mixture FWHM with different cell sets and weights")


def fwhm(cs, wkey):
    xs = np.linspace(2.9, 3.3, 16001); ys = np.zeros_like(xs)
    for k in cs:
        s, _, _, y, nw, mu = meas[k]
        W = y if wkey == "yield" else nw
        ys += W / (s * math.sqrt(2 * math.pi)) * np.exp(-.5 * ((xs - mu) / s) ** 2)
    i = np.where(ys >= ys.max() / 2)[0]
    return 1e3 * (xs[i[-1]] - xs[i[0]])


us19 = [k for k, v in meas.items() if v[2]]
tr12 = [k for k in us19 if k[1] in (1, 2, 3)]
for nm, cs in (("19 usable", us19), ("12 training", tr12)):
    for wk in ("yield", "n_window"):
        print(f"  {nm:12s} weight {wk:9s}: FWHM {fwhm(cs, wk):6.1f} MeV")
print("  scaling the 19-cell yield mixture by the paper's per-cell 0.965:", round(0.965 * fwhm(us19, "yield"), 1))
