import json, sys
import numpy as np
sys.path.insert(0, "probes/2026-11-29_background_layer")
import bg_fitlayer as BF, bg_layer as B, bg_like as BL
z = np.load(B.CACHE)
keys = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2")
th = json.load(open("studies/BGREV1/numbers.json"))["resonances"]
MRES = {"Z": 91.1876, "J": 3.0969}
for R, c in (("Z", 4), ("J", 2)):
    summ, a = BF.layer(z, R)
    rec = {k: a["%s_%d_%s" % (R, c, k)] for k in keys}
    s1 = BF.fit(rec, N_m0=float(rec["dw"].sum()) * 0.9)
    s = BF.fit(rec, N_m0=float(s1["u"][0]))
    t = th[R]["cells"][str(c)]
    cp = t["cov4_test_point"]
    mm, vm, qm = cp["m_m"], cp["v_m"], cp["q_m"]
    mine = BL.syst_cov(rec, float(cp["N_m_used"]), mm, vm, qm, s["u"][2], s["u"][3], s["Ck_cond"], m_res=MRES[R])
    theirs = np.array(cp["matrix"])
    rel = np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-30)
    print(R, c, "max rel element diff %.3e" % rel.max())
    print("  mine diag", ["%.6g" % x for x in np.diag(mine)])
    print("  thrs diag", ["%.6g" % x for x in np.diag(theirs)])
