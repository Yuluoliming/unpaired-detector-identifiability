"""Where the J/psi window-mean rows come from: the background share, or the signal?

Run before looking (2026-11-29):

  The fit to the data leaves the window-mean row of the eight J/psi cells off by four to six sigma,
  alternating in sign between neighbouring pT cells (cell 7 +5.99, 8 -4.15, 12 +4.72, 13 -4.61, 18 -3.85).
  The pool swap and the derivative table did not move it.  Write d_c = (m_data,c - m_pred,c) / f_c, f_c the
  background share B/(N_mw + B) of the window: d_c is the shift of the background's window mean that would
  remove the residual, since the predicted mean is (N_mw*m_m + B*m_B)/(N_mw + B).

  P1  a single constant explains the eight d_c: chi2/dof <= 2                     (0.50)
  P2  that constant sits between 0.5 and 5 MeV, i.e. a per-mille-level shift of
      the same-sign template's window mean (m_B ~ 3.1 GeV)                        (0.60)
  P3  |corr(residual, f)| > 0.5                                                    (0.55)

  If P1 fails the mean rows are not a background normalisation story and the next suspect is the model's
  line shape (the model variance is low by 13 to 21 percent in the same cells).
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
                os.path.join(ROOT, "task_book", "G3_payload"),
                os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")]
import kfit as KF
import bg_like as L

def main():
    recs = KF.layer_arrays()["J"]
    base, der, S = KF.model("J")
    data = KF.data_four("J")
    sol = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    par = np.array(sol["par"], float)
    theta, Lr, per = KF.unpack(par, "J")
    fw, mean, var, chg, M = KF.model_moments(theta, "J", base, der, S)
    out = {"cells": {}, "source": "data_fit_floor_J_v5.json"}
    ds, ws = [], []
    for c, rec in zip(KF.CELLS["J"], recs):
        N_m, N_c, k0, k1 = [float(v) for v in per[c]]
        N_mw = fw[c] * N_m
        p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES["J"])
        B, M1, M2, Q, _ = L._background_aggregates(rec, k0, k1, KF.MRES["J"])
        C4 = L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1,
                          m_res=KF.MRES["J"], q2_m=KF.Q2)
        sd = np.sqrt(np.maximum(np.diag(C4), 1e-300))
        f = B / (N_mw + B)
        m_dat = float(data[c]["mom"][0])
        r = m_dat - float(p["mean"])
        d = r / f
        w = (f / sd[1]) ** 2
        ds.append(d); ws.append(w)
        out["cells"][str(c)] = {"N_mw": N_mw, "B": B, "f_bg": f, "k0": k0, "k1": k1,
                                "m_data": m_dat, "m_pred": float(p["mean"]),
                                "m_model_signal": float(mean[c]), "m_template": M1 / B,
                                "sd_count": float(sd[0]), "sd_mean": float(sd[1]),
                                "sd_var": float(sd[2]), "residual_MeV": 1e3 * r,
                                "whitened_mean": float(r / sd[1]),
                                "delta_needed_MeV": 1e3 * d, "weight": w}
    ds = np.array(ds); ws = np.array(ws)
    sw = ws.sum()
    mu = float((ws * ds).sum() / sw)
    chi2 = float((ws * (ds - mu) ** 2).sum())
    dof = len(ds) - 1
    fs = np.array([out["cells"][str(c)]["f_bg"] for c in KF.CELLS["J"]])
    rs = np.array([out["cells"][str(c)]["residual_MeV"] for c in KF.CELLS["J"]])
    corr = float(np.corrcoef(fs, rs)[0, 1])
    out["fit"] = {"delta_common_MeV": 1e3 * mu, "sd_of_mean_MeV": 1e3 / np.sqrt(sw),
                  "chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof,
                  "corr_residual_f": corr,
                  "P1": bool(chi2 / dof <= 2.0),
                  "P2": bool(0.5e-3 <= abs(mu) <= 5.0e-3),
                  "P3": bool(abs(corr) > 0.5)}
    for c in KF.CELLS["J"]:
        e = out["cells"][str(c)]
        print("cell %2d  f %.3f  m_dat %.5f  m_pred %.5f  r %+7.2f MeV (%.2f sd)  m_sig %.5f  m_tpl %.5f  d %+7.2f MeV"
              % (c, e["f_bg"], e["m_data"], e["m_pred"], e["residual_MeV"], e["whitened_mean"],
                 e["m_model_signal"], e["m_template"], e["delta_needed_MeV"]))
    print("common delta %.3f +/- %.3f MeV  chi2/dof %.2f  corr(r,f) %+.2f"
          % (1e3 * mu, 1e3 / np.sqrt(sw), chi2 / dof, corr))
    print("P1", out["fit"]["P1"], "P2", out["fit"]["P2"], "P3", out["fit"]["P3"])
    json.dump(out, open(os.path.join(HERE, "kmean.json"), "w"), indent=1)
    print("wrote kmean.json")

if __name__ == "__main__":
    main()