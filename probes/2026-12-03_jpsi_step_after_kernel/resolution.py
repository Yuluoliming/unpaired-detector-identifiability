# -*- coding: utf-8 -*-
"""Kernel pT resolution at the steps, and the leakage of rows from below a loose generator-level edge
(probe level, seed 20261201; measured before the main script's predictions were written).

Rows: 5 lo files (pT_onium from 9 GeV) with the generator-level muon-pT cut at (5.5, 10.5), W1 weights.
1. relative smear r_s = ptk / gpt - 1 of single muons with gpt in 7.5-8.5 and 12.5-13.5 GeV, by |eta| group;
2. per candidate loose edge (soft e_s, hard e_h): weight of pairs that are above the steps after the kernel and in the
   mass window, split in  A  generator above the steps,  B  generator below the steps but inside the loose edge,
   C  generator below the loose edge (the part a loose pool with that edge would miss).
"""
import json
import numpy as np
import jsa_common as C
import torch

SEED = 20261201
rec5 = np.load(C.REC5)
rec5 = {k: rec5[k] for k in rec5.files}
fs = C.files(0, 5)[1]
res = {"r_s": {}, "leak": {}}
grp = {}
leak = {}
cands = [(7.5, 12.5), (7.0, 12.0), (6.5, 11.5), (6.0, 11.0)]
for f in fs:
    out = C.load_loose(f, rec5, (5.5, 10.5))
    pool, w1, w2, pto = out
    n = pool["n"]
    import g3fit3_gpu as GG
    import kbackend as KB
    if "ready" not in C._GG:
        GG.setup(); C._GG["ready"] = True
    P = GG.pool_to_device(pool)
    m = GG.make_model("J", P, np.arange(n), [SEED], n_rep=1, weights=None)
    for ch in m["chunks"]:
        r = ch["r"]; gpt = ch["gpt"]; eta = ch["eta"].abs()
        good = r > -1.5
        ptk = gpt / (1.0 + r)
        for name, lo, hi in (("soft_8", 7.5, 8.5), ("hard_13", 12.5, 13.5)):
            for e0, e1 in ((0, 1.2), (1.2, 2.4)):
                sel = good & (gpt >= lo) & (gpt < hi) & (eta >= e0) & (eta < e1)
                x = (ptk[sel] / gpt[sel] - 1.0).cpu().numpy()
                grp.setdefault("%s_eta%.1f-%.1f" % (name, e0, e1), []).append(x)
    GG.free(m)
    # the pair-level leakage with the weights
    specs = {}
    for (es, eh) in cands:
        gl = lambda c, es=es, eh=eh: (c["lo_g"] >= es) & (c["hi_g"] >= eh)
        ra = lambda c: (c["lo_r"] >= C.STEP_LO) & (c["hi_r"] >= C.STEP_HI)
        ga = lambda c: (c["lo_g"] >= C.STEP_LO) & (c["hi_g"] >= C.STEP_HI)
        key = "%.1f_%.1f" % (es, eh)
        specs["A_" + key] = lambda c, ra=ra, ga=ga: c["w1"] * (ra(c) & ga(c)).to(torch.float64)
        specs["B_" + key] = lambda c, ra=ra, ga=ga, gl=gl: c["w1"] * (ra(c) & ~ga(c) & gl(c)).to(torch.float64)
        specs["C_" + key] = lambda c, ra=ra, gl=gl: c["w1"] * (ra(c) & ~gl(c)).to(torch.float64)
    part = C.kernel_pass(pool, {"w1": w1}, specs, SEED)
    C.add_into(leak, part)
    print(f, n, flush=True)
for k, v in grp.items():
    x = np.concatenate(v)
    q = np.percentile(x, [0.1, 2.5, 16, 50, 84, 97.5, 99.9])
    res["r_s"][k] = {"n": int(x.size), "mean": float(x.mean()), "sd": float(x.std()),
                     "half_68": float(0.5 * (q[4] - q[2])), "pct": [float(a) for a in q]}
    print(k, res["r_s"][k]["n"], "sd %.4f  68%%-half-width %.4f  median %.4f  p0.1 %.4f p99.9 %.4f" % (
        x.std(), 0.5 * (q[4] - q[2]), q[3], q[0], q[6]))
for (es, eh) in cands:
    key = "%.1f_%.1f" % (es, eh)
    tot = {n: sum(leak["%s_%s" % (n, key)][c]["n_win"] for c in leak["A_" + key]) for n in "ABC"}
    res["leak"][key] = tot
    print("edge %s: A %.4g  B %.4g  C %.4g   C/(A+B+C) = %.2e   C/B = %.3f" % (
        key, tot["A"], tot["B"], tot["C"], tot["C"] / sum(tot.values()), tot["C"] / max(tot["B"], 1e-300)))
json.dump(res, open("resolution.json", "w"), indent=1)
