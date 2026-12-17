"""Read-only arithmetic on the project's JSON/NPZ results, for the second-round reply."""
import glob
import json
import os
import sys

import numpy as np

R = sys.argv[1]
ml = os.path.join(R, "results", "ml")

# 1. the 0.269 cell across all arms
print("== Upsilon(1S) |eta| 1.8-2.4, pT 8-15 across arms (data, sim, ratio)")
for p in sorted(glob.glob(os.path.join(ml, "*", "hist_validation.json"))):
    try:
        h = json.load(open(p))
        for r in h["regions"]["ups1s"]["rows"]:
            if r["ieta"] == 3 and r["ipt"] == 2:
                print(f"  {os.path.basename(os.path.dirname(p)):24s} {r['sigma_data_MeV']:7.1f} {r['sigma_sim_MeV']:7.1f} {r['ratio']:.3f}")
    except Exception as e:
        print("  skip", p, e)

# 2. network vs family per cell
rb = json.load(open(os.path.join(ml, "rochester_baseline.json")))
print("\n== rochester_baseline keys", {k: type(v).__name__ for k, v in rb.items()})
print(json.dumps(rb["out_of_sample"])[:400])
print(json.dumps(rb["regions"])[:600])
bm = os.path.join(ml, "baseline_matched.json")
if os.path.exists(bm):
    b = json.load(open(bm))
    print("\nbaseline_matched keys", {k: type(v).__name__ for k, v in b.items()})
    print(json.dumps(b)[:900])

# 3. Fisher from the saved Jacobian, by cell subset
d = np.load(os.path.join(ml, "fisher_jacobian.npz"), allow_pickle=False)
J, w, cells = d["J"], d["widths"], d["cells"]
th = np.array([0.009, 3.3e-4, 3e-4, 1e-4])
Jn = J * th / w[:, None]
print("\n== cells (ieta,ipt) width at theta0 [MeV]:")
print([(int(a), int(b), round(x * 1e3, 1)) for (a, b), x in zip(cells, w)])


def marg(sel, rel=0.01):
    F = Jn[sel].T @ Jn[sel] / rel ** 2
    return 100 * np.sqrt(np.diag(np.linalg.pinv(F))), np.linalg.cond(Jn[sel])


allc = np.ones(len(w), bool)
ipt = cells[:, 1]
for name, sel in (("all 20", allc), ("drop 40-200 (16 cells in closure)", ipt != 4),
                  ("ipt 1,2,3 (the 12 training cells)", np.isin(ipt, [1, 2, 3]))):
    m, c = marg(sel)
    print(f"  {name:36s} marginal % a0 {m[0]:.2f} b {m[1]:.2f} eta {m[2]:.1f} phi {m[3]:.0f}  cond {c:.0f}")
print("  phi information share by cell (Jn_phi^2 / sum):", np.round(Jn[:, 3] ** 2 / (Jn[:, 3] ** 2).sum(), 3))
neg = (J[:, 3] < 0).sum()
print(f"  cells with d(width)/d(sigma_phi) < 0: {neg} of {len(w)}; a variance can only grow, so these are numerical noise")
