import json, sys
import numpy as np
sys.path.insert(0, "probes/2026-11-29_background_layer")
import bg_fitlayer as BF
import bg_layer as B
z = np.load(B.CACHE)
keys = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2")
th = json.load(open("studies/BGREV1/numbers.json"))["resonances"]
recs = {}
for R in ("Z", "J"):
    summ, a = BF.layer(z, R)
    for cell in B.SETUP[R]["cells"]:
        recs[(R, cell)] = {k: a["%s_%d_%s" % (R, cell, k)] for k in keys}
def cmp(s, t):
    vals = {"k0": s["u"][2], "k1": s["u"][3], "B": s["B"], "t": s["u"][1] / s["u"][0]}
    mx, where = 0.0, None
    for k, a in vals.items():
        b = float(t[k])
        d = abs(a - b) / max(abs(a), abs(b), 1e-30)
        if d > mx:
            mx, where = d, k
    return mx, where
for mode in ("single", "two", "single30", "two30"):
    mx, where, cell = 0.0, None, None
    for (R, c), rec in recs.items():
        t = th[R]["cells"][str(c)]
        N_m0 = float(rec["dw"].sum()) * 0.9
        if mode.startswith("single"):
            it = 6 if mode == "single" else 30
            s = BF.fit(rec, N_m0=N_m0, iters=it)
        else:
            it = 6 if mode == "two" else 30
            s1 = BF.fit(rec, N_m0=N_m0, iters=it)
            s = BF.fit(rec, N_m0=float(s1["u"][0]), iters=it)
        d, w = cmp(s, t)
        if d > mx:
            mx, where, cell = d, w, (R, c)
    print(mode, "max rel diff %.3e" % mx, where, cell)
