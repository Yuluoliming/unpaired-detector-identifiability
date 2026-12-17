"""Is the four-number covariance the actual covariance?  (2026-11-29)

The closure's pulls come out 0.5 to 0.9 wide and chi2/ndf sits near 0.5, so either the estimates scatter less
than they should or the quoted covariance is too large.  This draws pseudo-data from the likelihood's own
prediction with window_cov at the truth (Gaussian four numbers), then compares the empirical covariance of the
four residuals with the covariance the likelihood uses, entry by entry.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kfit as K  # noqa: E402
import bg_like as L  # noqa: E402

T = int(os.environ.get("DC_T", "400"))
res = sys.argv[1] if len(sys.argv) > 1 else "Z"
recs = K.layer_arrays()[res]
base, der, S = K.model(res)
fw, mean, var, chg, M = K.model_moments(np.zeros(12), res, base, der, S)
rng = np.random.default_rng(20261129)
print("res %s, T = %d" % (res, T))
print("cell   entry      quoted sd     empirical sd    ratio")
for k, (c, rec) in enumerate(zip(K.CELLS[res], recs)):
    N_m = float(rec["fit"]["N_m"])
    N_mw = fw[c] * N_m
    k0, k1 = float(rec["fit"]["k0"]), float(rec["fit"]["k1"])
    p4 = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=K.MRES[res])
    C4 = L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=K.MRES[res], q2_m=K.Q2)
    pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
    mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
    Lh = L._safe_chol(C4) if hasattr(L, "_safe_chol") else np.linalg.cholesky(C4)
    draw = mu4[None, :] + rng.normal(size=(T, 4)) @ Lh.T
    emp = np.cov(draw - mu4[None, :], rowvar=False)
    qsd = np.sqrt(np.diag(C4))
    esd = np.sqrt(np.diag(emp))
    for j, nm in enumerate(["count", "mean", "var", "charge"]):
        print("%4d   %-7s %12.4e %12.4e %8.3f" % (c, nm, qsd[j], esd[j], qsd[j] / esd[j]))
    print("       corr q %s" % np.round(C4 / np.outer(qsd, qsd), 3).tolist())
    print("       corr e %s" % np.round(emp / np.outer(esd, esd), 3).tolist())
