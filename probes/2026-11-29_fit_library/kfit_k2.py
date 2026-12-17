# -*- coding: utf-8 -*-
"""Sandbox: refit the twelve parameters with a quadratic background shape, and measure what it does to them.

The layer's background is (k0 + k1 x) times the same-sign template, with x = m - m_res.  The control rows of
both fits carry an excess chi2 -- 395/320 in J/psi, 165/150 in Z (kctrl.json) -- and the same-sign template's
own bin-to-bin scatter explains five sixths of it (kctrl5: 380.7 predicted for 394.98 observed, rho = 1 at
2.96 sigma), so freeing the shape is not the repair of a real background deficiency.  But the systematic table
has to say how large the effect of a quadratic term WOULD be on the twelve parameters, because the data's own
control rows prefer one (a free quadratic saved 55.3 units on 8 parameters in J/psi and 25.9 on 5 in Z,
kctrl.json k2_test).

This script therefore fits the same data with (k0, k1, k2) per cell -- 12 + 5 n_cell parameters -- from the
adopted solution with k2 = 0, and reports the twelve parameters' shifts in units of the adopted fit's sigma.

Predictions, written before running.
  K1  freeing k2 lowers chi2_sol by 25 to 60 in J/psi and by 15 to 30 in Z (the control rows' k2 test).
  K2  the twelve parameters move by at most 0.5 sigma; the largest is a_g0 or kappa_g0.
  K3  k2 is significantly nonzero (|k2| / sigma > 2) in at least half of the cells.

usage: python -B kfit_k2.py [J|Z|both]   (writes ksyst_k2.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

BASELINE = {"Z": "data_fit_floor_Z.json", "J": "data_fit_floor_J_jpg2full.json"}


def prepare(res):
    """The adopted fit's pieces, with the model pool that fit used."""
    if res == "J":
        os.environ["KF_J_MODEL"] = os.path.join(HERE, "ktheta_v5_J_jpg2full_full.json")
    import kfit as KF
    KF.MEAN_FLOOR[res] = KF.MEAN_FLOOR_MEASURED[res]
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return KF, recs, base, der, S, data, N_m0


def unpack5(par, res, KF):
    cells = KF.CELLS[res]
    theta = par[:12]
    i, per = 12, {}
    for c in cells:
        per[c] = par[i:i + 5]
        i += 5
    return theta, sum(float(per[c][0]) for c in cells), per


def residuals5(par, res, recs, data, base, der, S, N_m0, C4=None):
    KF, L, J8 = KF_tuple
    cells = KF.CELLS[res]
    sd = KF.SIG_DELTA[res]
    theta, Lr, per = unpack5(par, res, KF)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = []
    for k, c in enumerate(cells):
        rec, dat = recs[k], data[c]
        N_m, N_c, k0, k1, k2 = per[c]
        N_mw = fw[c] * N_m
        kv_c = k0 + k1 * rec["xc"] + k2 * rec["xc"] ** 2
        sdc = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
        out.extend(list((dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sdc))
        p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res], k2=k2)
        pred_w = (N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
                  + k2 * float((rec["xw"] ** 2 * rec["sw"]).sum()))
        if C4 is None:
            C4c = L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res],
                               q2_m=KF.Q2, k2=k2)
            Lh = J8._safe_chol(C4c)
        else:
            Lh = C4[k]
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                       dat["mom"][2] - p["charge"]])
        out.extend(list(np.linalg.solve(Lh, d4)))
        sig = max(L.TAIL_SIGMA * N_m0[c], 1.0)
        out.append((N_c - N_m) / sig)
    out.extend(list(theta / KF.PRIOR))
    for c in cells:
        out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd)
    return np.array(out)


def whiteners5(par, res, recs, data, base, der, S):
    KF, L, J8 = KF_tuple
    cells = KF.CELLS[res]
    theta, Lr, per = unpack5(par, res, KF)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = []
    for c in cells:
        rec = recs[cells.index(c)]
        N_m, N_c, k0, k1, k2 = per[c]
        C4c = np.array(L.window_cov(rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1,
                                    m_res=KF.MRES[res], q2_m=KF.Q2, k2=k2), float)
        if KF.MEAN_FLOOR[res]:
            C4c[1, 1] += KF.MEAN_FLOOR[res] ** 2
        out.append(J8._safe_chol(C4c))
    return out


def steps5(par, res, KF):
    st = np.zeros(par.size)
    st[:12] = 1e-3 * KF.PRIOR
    i = 12
    for c in KF.CELLS[res]:
        st[i] = 1e-4 * max(abs(par[i]), 1.0)
        st[i + 1] = 1e-4 * max(abs(par[i + 1]), 1.0)
        st[i + 2] = 1e-4 * max(abs(par[i + 2]), 1e-3)
        st[i + 3] = 1e-4 * max(abs(par[i + 3]), 1e-4)
        st[i + 4] = 1e-4 * max(abs(par[i + 4]), 1e-3)
        i += 5
    return st


def fit5(par0, res, recs, data, base, der, S, N_m0, iters=40, tol=1e-2):
    KF, L, J8 = KF_tuple
    par = np.array(par0, float)
    st = steps5(par, res, KF)
    C4 = whiteners5(par, res, recs, data, base, der, S)
    hist = []
    for it in range(iters):
        r0 = residuals5(par, res, recs, data, base, der, S, N_m0, C4)
        J = np.zeros((r0.size, par.size))
        for j in range(par.size):
            pp, pm = par.copy(), par.copy()
            pp[j] += st[j]
            pm[j] -= st[j]
            J[:, j] = (residuals5(pp, res, recs, data, base, der, S, N_m0, C4)
                       - residuals5(pm, res, recs, data, base, der, S, N_m0, C4)) / (2 * st[j])
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        par = par + d
        hist.append(float(r0 @ r0))
        scale = np.sqrt(np.maximum(np.diag(cov), 1e-300))
        if np.max(np.abs(d) / scale) < tol:
            break
    C4s = whiteners5(par, res, recs, data, base, der, S)
    r0 = residuals5(par, res, recs, data, base, der, S, N_m0, C4s)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        pp, pm = par.copy(), par.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (residuals5(pp, res, recs, data, base, der, S, N_m0, C4s)
                   - residuals5(pm, res, recs, data, base, der, S, N_m0, C4s)) / (2 * st[j])
    return {"par": par, "cov_sol": KF.scaled_cov(J.T @ J), "chi2_sol": float(r0 @ r0),
            "nrow": int(r0.size), "ndf": int(r0.size - par.size), "iters": it + 1, "hist": hist}


KF_tuple = None


def one(res):
    global KF_tuple
    KF, recs, base, der, S, data, N_m0 = prepare(res)
    import bg_like as L
    import bg_joint as J8
    KF_tuple = (KF, L, J8)
    old = json.load(open(os.path.join(HERE, BASELINE[res]), encoding="utf-8"))
    oldpar = np.array(old["par"], float)
    sig0 = np.array(old["sigma_sol"], float)[:12]
    # the adopted par is laid out 12 + 4 n_cell; rebuild it block by block with k2 = 0
    par0 = np.zeros(12 + 5 * len(KF.CELLS[res]))
    par0[:12] = oldpar[:12]
    i4, i5 = 12, 12
    for c in KF.CELLS[res]:
        par0[i5:i5 + 4] = oldpar[i4:i4 + 4]
        par0[i5 + 4] = 0.0
        i4 += 4
        i5 += 5
    o = fit5(par0, res, recs, data, base, der, S, N_m0)
    sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))
    shift = (o["par"][:12] - oldpar[:12]) / np.maximum(sig0, 1e-30)
    print("\n== %s: chi2_sol %.3f (linear %.3f) ndf %d iters %d" % (res, o["chi2_sol"], old["chi2_sol"],
                                                                   o["ndf"], o["iters"]), flush=True)
    print("%-9s %12s %10s %12s %10s %8s" % ("param", "linear", "sigma0", "quadratic", "sigma", "shift/s0"))
    for k in range(12):
        print("%-9s %12.6g %10.3g %12.6g %10.3g %+8.3f" % (KF.NAMES[k], oldpar[k], sig0[k], o["par"][k],
                                                           sig[k], shift[k]), flush=True)
    cells = {}
    j = 12
    for c in KF.CELLS[res]:
        N_m, N_c, k0, k1, k2 = o["par"][j:j + 5]
        sk2 = sig[j + 4]
        cells[str(c)] = {"k0": float(k0), "k1": float(k1), "k2": float(k2), "s_k2": float(sk2),
                         "k2_over_s": float(k2 / max(sk2, 1e-300)),
                         "k0_linear": float(oldpar[12 + 4 * list(KF.CELLS[res]).index(c)]),
                         "N_m": float(N_m), "N_c": float(N_c)}
        print("  cell %-3s k2 %+10.4g +- %8.3g (=%+6.2f s)  k0 %.3f -> %.3f" %
              (c, k2, sk2, k2 / max(sk2, 1e-300), cells[str(c)]["k0_linear"], k0), flush=True)
        j += 5
    return {"res": res, "baseline": BASELINE[res], "chi2_linear": float(old["chi2_sol"]),
            "chi2_quad": float(o["chi2_sol"]), "ndf": int(o["ndf"]), "iters": int(o["iters"]),
            "par": o["par"].tolist(), "sigma_sol": sig.tolist(), "shift_over_sigma0": shift.tolist(),
            "names": KF.NAMES, "cells": cells, "cov_sol": o["cov_sol"].tolist(),
            "predictions": {"K1": "chi2 falls by 25-60 (J) / 15-30 (Z)", "K2": "|shift| <= 0.5 sigma",
                            "K3": "|k2|/s > 2 in at least half the cells"}}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = {}
    for res in (("J", "Z") if which == "both" else (which,)):
        out[res] = one(res)
    path = os.path.join(HERE, "ksyst_k2.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
