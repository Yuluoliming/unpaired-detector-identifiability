# -*- coding: utf-8 -*-
"""Why the zero-injection pulls are narrow: the mean-row floor is in the fit and not in the pseudo-data.

The fit adds MEAN_FLOOR[res]^2 in quadrature to the window mean row (kfit.py:186), and toy_gauss (kfit.py:334)
does not, so pseudo-data drawn at the truth carry less mean-row noise than the fit's error budget allows.  This
runs fifty zero-injection toys three ways and reports the empirical pull widths against 1:

  off     MEAN_FLOOR = 0 for both resonances (the fit's error is statistical only)
  toyfloor  MEAN_FLOOR as measured, and toy_gauss draws the mean row with the floor added in quadrature
  nominal MEAN_FLOOR as measured, toys without it (what kruninj.py does; the widths it printed)

usage: python -B kfloorpull.py   (writes kfloorpull.json)
"""
import json
import os
import sys

os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

import kfit as KF  # noqa: E402
import bg_joint as J8  # noqa: E402
import kinject as KI  # noqa: E402


def toy_gauss_floor(recs, res, base, der, S, rng, par_truth):
    """kfit.toy_gauss with the fit's mean-row floor added to the drawn covariance."""
    cells = KF.CELLS[res]
    theta, Lr, per = KF.unpack(par_truth, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = {}
    for c, rec in zip(cells, recs):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        mu_c = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        out[c] = {"dc": rng.poisson(mu_c).astype(float)}
        p4 = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        C4 = KF.L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1,
                             m_res=KF.MRES[res], q2_m=KF.Q2)
        C4 = np.array(C4, float)
        C4[1, 1] += KF.MEAN_FLOOR[res] ** 2
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
        draw = mu4 + J8._safe_chol(C4) @ rng.normal(size=4)
        out[c]["n_tot"] = float(draw[0])
        out[c]["mom"] = draw[1:]
    return out

N = 50


def run(tag, floor_mode):
    KF._toy_gauss_saved = KF._toy_gauss_saved if hasattr(KF, "_toy_gauss_saved") else KF.toy_gauss
    KF.MEAN_FLOOR["Z"] = 0.0 if floor_mode == "off" else KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = 0.0 if floor_mode == "off" else KF.MEAN_FLOOR_MEASURED["J"]
    KF.toy_gauss = toy_gauss_floor if floor_mode == "toyfloor" else KF._toy_gauss_saved
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x = np.array(base["par"], float)
    ctx = KI.make_ctx()
    pulls = []
    for i in range(N):
        r = KI.pull_one(x, np.zeros(12), np.random.default_rng(770000 + i), ctx)
        pulls.append(r["pull"])
    p = np.array(pulls)
    w = p.std(axis=0, ddof=1)
    print("%-9s widths %s" % (tag, " ".join("%.2f" % v for v in w)), flush=True)
    return {"tag": tag, "widths": w.tolist(), "means": p.mean(axis=0).tolist(), "pulls": pulls}


def main():
    out = {"n": N, "runs": []}
    # the toy_gauss floor switch lives in kinject.py; see the patch note there
    for tag, mode in (("off", "off"), ("toyfloor", "toyfloor"), ("nominal", "nominal")):
        out["runs"].append(run(tag, mode))
    json.dump(out, open(os.path.join(HERE, "kfloorpull.json"), "w", encoding="utf-8"))
    print("wrote kfloorpull.json", flush=True)


if __name__ == "__main__":
    main()