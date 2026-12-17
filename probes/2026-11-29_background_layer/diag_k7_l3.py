# -*- coding: utf-8 -*-
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import bg_fitlayer as F, bg_like as L, k7

a = np.load(F.OUTN); d = json.load(open(F.OUTJ))
KEYS = k7.KEYS
rng = np.random.default_rng(7)
for res, cell in (("J", 17), ("Z", 4), ("J", 18)):
    rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
    N_m0 = max(float(rec["dw"].sum()) * 0.9, 1.0)
    ref = F.fit(rec, N_m0, iters=30)
    A, y, nc, R = k7.design_from_rows(rec, N_m0)
    su = np.sqrt(np.diag(np.linalg.inv((A * ref["w"][:, None]).T @ A)))
    P = k7.toys(rec, rng, 800, tuple(ref["u"]), N_m0)
    emp = P.std(axis=0)
    dif = P[:, 1] - P[:, 0]
    print("%s_%d  u = %s" % (res, cell, ["%.6g" % x for x in ref["u"]]))
    print("   analytic sd %s" % ["%.4g" % x for x in su])
    print("   empirical sd %s" % ["%.4g" % x for x in emp])
    print("   ratio emp/ana %s" % ["%.3f" % (e / s) for e, s in zip(emp, su)])
    print("   sd(N_c-N_m) emp %.4g  ana %.4g  | sig %.4g  | mean(N_c-N_m) %+.4g" % (
        dif.std(), np.sqrt(su[1] ** 2 + su[0] ** 2 - 2 * (np.linalg.inv((A * ref["w"][:, None]).T @ A))[0, 1]),
        max(L.TAIL_SIGMA * N_m0, 1.0), dif.mean()))
    print("   corr(N_m,N_c) %.3f  corr(N_c,k0) %.3f" % (np.corrcoef(P[:, 0], P[:, 1])[0, 1], np.corrcoef(P[:, 1], P[:, 2])[0, 1]))
