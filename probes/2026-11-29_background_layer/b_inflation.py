# -*- coding: utf-8 -*-
# What the K1b finding costs the data stage: the layer's systematic sd, and the total sd
# (systematic plus counting), with B's error scaled by the factor K1b measured per cell.
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F, bg_like as L

KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq")
MRES = {"Z": 91.1876, "J": 3.0969}
CELLS = {"Z": (4, 8, 9, 13, 14, 19), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
FACT = {"Z": {4: 1.0, 8: 1.0, 9: 1.0, 13: 1.028, 14: 1.0, 19: 1.0},
        "J": {2: 1.212, 3: 1.008, 7: 1.172, 8: 1.001, 12: 1.202, 13: 1.070, 17: 1.416, 18: 1.242}}

a = np.load(F.OUTN); d = json.load(open(F.OUTJ))
out = {}
for res, cells in CELLS.items():
    out[res] = {}
    for cell in cells:
        ff = d[res][str(cell)]["fit"]
        if ff["B"] <= 0:
            out[res][str(cell)] = {"skipped": "B <= 0"}; continue
        rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
        ck = a["%s_%d_cov_k_cond" % (res, cell)]
        N_m, k0, k1 = ff["N_m"], ff["k0"], ff["k1"]
        m_m, v_m, q_m = MRES[res] + 0.02, 0.25, 0.0
        p = L.predict(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=MRES[res])
        Cp = L.poisson_cov(p)
        f = FACT[res][cell]
        sd = {}
        for tag, fac in (("f1", 1.0), ("fk", f)):
            Cs = L.syst_cov(rec, N_m, m_m, v_m, q_m, k0, k1, ck * fac ** 2, m_res=MRES[res])
            sd[tag] = {"syst": np.sqrt(np.diag(Cs)), "tot": np.sqrt(np.diag(Cs + Cp))}
        r = sd["fk"]["tot"] / sd["f1"]["tot"]
        out[res][str(cell)] = {
            "factor": f,
            "sd_data": np.sqrt(np.diag(Cp)).tolist(),
            "syst_over_data_f1": (sd["f1"]["syst"] / np.sqrt(np.diag(Cp))).tolist(),
            "total_sd_change_percent": ((r - 1.0) * 100.0).tolist(),
            "count_sd": [float(sd["f1"]["tot"][0]), float(sd["fk"]["tot"][0]), float(p["n"])]}
json.dump(out, open(os.path.join(HERE, "bg_like_b_inflation.json"), "w"), indent=1)
rows = [(r, c, v) for r in out for c, v in out[r].items() if "factor" in v]
print("B-pull factors from K1b, and the change they make to the total sd (systematic + counting):")
print("  cell       f   syst/data at f=1 (count, mean, var, charge)   total sd change %")
for r, c, v in rows:
    print("  %-4s %2s  %5.3f  %s  %s" % (r, c, v["factor"],
          " ".join("%5.2f" % x for x in v["syst_over_data_f1"]),
          " ".join("%+6.2f" % x for x in v["total_sd_change_percent"])))
mx = max(max(abs(x) for x in v["total_sd_change_percent"]) for _, _, v in rows)
print("  worst change in any of the four total sds: %.2f percent" % mx)