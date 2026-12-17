# -*- coding: utf-8 -*-
"""K6: the fit-end systematic covariance of the window's four numbers, against toys of the layer's inputs."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F, bg_like as L

KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq")
MRES = {"Z": 91.1876, "J": 3.0969}
CELLS = {"Z": (4, 8, 9, 13, 14, 19), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
T = 4000
LINE = 0.06          # 2.7 times the 2.2% noise of a variance ratio at T = 4000

a = np.load(F.OUTN)
d = json.load(open(F.OUTJ))
out = {}
for res, cells in CELLS.items():
    out[res] = {}
    for cell in cells:
        ff = d[res][str(cell)]["fit"]
        rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
        ck = a["%s_%d_cov_k_cond" % (res, cell)]
        N_m, k0, k1 = ff["N_m"], ff["k0"], ff["k1"]
        m_m, v_m, q_m = MRES[res] + 0.02, 0.25, 0.0
        if ff["B"] <= 0:
            out[res][str(cell)] = {"skipped": "B <= 0 (the layer's background is consistent with zero)"}
            continue
        K6 = L.K6_syst_toy(rec, N_m, m_m, v_m, q_m, k0, k1, ck, T=T, m_res=MRES[res])
        rd = np.asarray(K6["ratio_diag"])
        out[res][str(cell)] = {"T": T, "ratio_diag": rd.tolist(), "max_abs_dev": float(np.max(np.abs(rd - 1.0))),
                               "corr_emp": K6["corr_emp"], "corr_ana": K6["corr_ana"],
                               "sd_emp": K6["sd_emp"], "sd_ana": K6["sd_ana"]}
json.dump(out, open(os.path.join(HERE, "bg_like_K6.json"), "w"), indent=1)
rows = [(r, c, v) for r in out for c, v in out[r].items() if "max_abs_dev" in v]
bad = [(r, c, round(v["max_abs_dev"], 3)) for r, c, v in rows if v["max_abs_dev"] > LINE]
print("K6 line %.2f, %d cells tested, %d over: %s" % (LINE, len(rows), len(bad), bad))
print("  worst ratio_diag values: max %.4f  min %.4f" % (max(max(v["ratio_diag"]) for _, _, v in rows),
                                                          min(min(v["ratio_diag"]) for _, _, v in rows)))
print("  skipped:", [(r, c) for r in out for c, v in out[r].items() if "skipped" in v])
for r, c, v in rows:
    print("%s %2s diag %s corr_emp(0,1) %+.3f corr_ana %+.3f" % (
        r, c, np.array2string(np.array(v["ratio_diag"]), precision=3),
        v["corr_emp"][0][1], v["corr_ana"][0][1]))
