import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F, bg_like as L
a = np.load(F.OUTN)
keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0","mu_b","v_b","var_mu","var_v","cov_muv","q_b","Vq")
d = json.load(open(F.OUTJ))
for res, cell, mres in (("Z", 4, 91.1876), ("Z", 19, 91.1876), ("J", 2, 3.0969), ("J", 18, 3.0969)):
    rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in keys}
    ck = a["%s_%d_cov_k_cond" % (res, cell)]
    ff = d[res][str(cell)]["fit"]; N_m, k0, k1 = ff["N_m"], ff["k0"], ff["k1"]
    m_m, v_m, q_m = mres + 0.02, 0.25, 0.0
    p = L.predict(rec, N_m, m_m, v_m, q_m, k0, k1)
    V = L.syst_cov(rec, N_m, m_m, v_m, q_m, k0, k1, ck)
    K6 = L.K6_syst_toy(rec, N_m, m_m, v_m, q_m, k0, k1, ck, T=1500)
    rr = np.asarray(K6["ratio"])
    print("%s %2d syst sd %s  K6 diag %s  off01 %.3f off02 %.3f off12 %.3f" % (
        res, cell, np.array2string(np.sqrt(np.diag(V)), precision=3),
        np.array2string(np.diag(rr), precision=3), rr[0,1], rr[0,2], rr[1,2]))
