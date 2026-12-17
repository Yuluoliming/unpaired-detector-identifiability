import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F, bg_like as L
a = np.load(F.OUTN)
keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0","mu_b","v_b","var_mu","var_v","cov_muv","q_b","Vq")
d = json.load(open(F.OUTJ))
for res, cell in (("J", 2), ("Z", 4)):
    rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in keys}
    ck = a["%s_%d_cov_k_cond" % (res, cell)]
    cu = a["%s_%d_cov_u" % (res, cell)]
    ff = d[res][str(cell)]["fit"]; N_m, k0, k1 = ff["N_m"], ff["k0"], ff["k1"]
    print(res, cell, "k", k0, k1)
    print("  Cov marginal k block sd", np.sqrt(np.diag(cu[2:,2:])))
    print("  Ck_cond sd", np.sqrt(np.diag(ck)), "corr %.4f" % (ck[0,1]/np.sqrt(ck[0,0]*ck[1,1])))
    C = L.cov_bmqv(rec, k0, k1, ck)
    print("  cov(B,M,V,Q) sd", np.array2string(np.sqrt(np.diag(C)), precision=4), "corr(B,M) %.4f" % (C[0,1]/np.sqrt(C[0,0]*C[1,1])))
    # empirical from the same draw as K6
    rng = np.random.default_rng(1); T = 1500
    ev, evec = np.linalg.eigh(ck); root = evec @ np.diag(np.sqrt(np.clip(ev,0,None)))
    dk = rng.normal(size=(T,2)) @ root.T
    print("  dk sd", dk.std(0), "corr", np.corrcoef(dk.T)[0,1])
    sw = rec["sw"]; w = k0 + k1*rec["xw"]; ws = w*sw
    Bt = (ws[None,:] + dk[:,0:1]*sw[None,:] + dk[:,1:2]*(rec["xw"]*sw)[None,:]).sum(1)
    print("  B sd empirical %.1f  analytic %.1f" % (Bt.std(), np.sqrt(C[0,0])))
