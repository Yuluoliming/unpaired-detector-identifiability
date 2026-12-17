# -*- coding: utf-8 -*-
"""The data-stage injection run (kruninj.py -> kinject.json) read with the frozen pull, and one batch of toys from
the generator that kjoint_toy.py adopted on 2026-11-29.

Why.  Frozen 6.4 defines  pull = (theta_hat - m) / sqrt(V_tot):  m is the expected centre (the estimator applied
to noiseless data at the truth; "the prior is centred at zero, so m is not theta*"), and V_tot is the covariance
of the recovered values under the data's fluctuation, A^-1 F A^-1, not the posterior A^-1.  kinject.pull_one
computes (theta_hat - theta*) / sigma_posterior instead.  For a fit with priors those differ in the mean (by the
prior-row term) and in the width (by sqrt(V_stat / V_post), below 1 for every parameter the prior touches).
Second, kinject draws with kfit.toy_gauss, which kjoint_toy.py's docstring withdrew: it has no mean floor in the
drawn window covariance and it keeps the same-sign template fixed, while the fit charges both.

Part A (no fitting; kbase.json's 64 x 64 covariance V and kinject.json's stored pulls):
  b      = -V g,  g[:12] = 2 theta / P^2 (the joint residual vector carries the twelve prior rows twice, once per
           resonance block), the expected shift of the recovered values;
  V_stat = V F_d V,  F_d = V^-1 - 2 diag(1/P^2) on the twelve, the rows that fluctuate;
  the stored pulls are re-expressed as  z = (pull * sigma - b) / sqrt(diag V_stat)  with kbase's sigma (the per-toy
  sigma is not stored; it moves by a few per cent).  For an injection of delta in parameter k the expected centre
  moves with the truth: g = 2 (theta + delta e_k) / P^2.
Part B (toys, seeds 88261210 + i, none shared with kruninj): the kinject pipeline unchanged except for the draw,
  which is kjoint_toy.toy_draw's (floor in the mean row, same-sign template redrawn per toy).

Known answer:
  KG0  with kfit.toy_gauss and the seeds 20261210 + i, i = 0, 1, 2, the pulls equal kinject.json's zero pulls to
       1e-6.

Predictions, written before the run:
  A1  the forty injection groups: (observed self mean) - (expected-centre shift + the zero-injection residual of
      that parameter) is within 2.5 standard errors of zero in at least 36 of 40                          (0.7);
  A2  the zero-injection residual means (stored run, after b) differ from zero by more than 3 standard errors
      for kappa_g0 and at most three others                                                                (0.6);
  B1  median chi2/ndf of the new batch is 0.88 to 1.00 (kjoint_toy's two-pass world gave 0.946)            (0.7);
  B2  the widths of z are 0.85 to 1.15 for all twelve                                                      (0.5);
  B3  the residual mean of kappa_g0 (posterior-sigma units, after b) is between -0.25 and -0.05, and that of
      kappa_g1 within 0.15 of zero                                                                         (0.5);
  B4  N zbar^T R^-1 zbar, R the correlation matrix of V_stat, is above the frozen line 29.8                (0.65).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kinject as KI          # sets the path, the J/psi model and the mean floors
import kfit as KF

NTOY = int(os.environ.get("KGEN_TOYS", "200"))
SEED0 = 88261210
LINE_E = 29.8


def toy_draw(recs, res, base, der, S, rng, par_truth):
    """kjoint_toy.toy_draw: window four numbers from the fit's own covariance with the floor, template redrawn."""
    theta, Lr, per = KF.unpack(par_truth, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = {}
    for c, rec in zip(KF.CELLS[res], recs):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        st = rng.poisson(np.clip(rec["sc"], 0, None)).astype(float)
        dc = rng.poisson(np.clip(rec["fc"] * N_c + kv * st, 0, None)).astype(float)
        p4 = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        C4 = np.array(KF.L.window_cov(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res],
                                      q2_m=KF.Q2), float)
        if KF.MEAN_FLOOR[res]:
            C4[1, 1] += KF.MEAN_FLOOR[res] ** 2
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
        draw = mu4 + KF.J8._safe_chol(C4) @ rng.normal(size=4)
        out[c] = {"dc": dc, "n_tot": float(draw[0]), "mom": draw[1:]}
    return out


def algebra():
    P = np.array(KF.PRIOR, float)
    b = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    V = np.array(b["cov"], float)
    s = np.sqrt(np.diag(V))
    F = np.linalg.inv(V / np.outer(s, s)) / np.outer(s, s)
    Fd = F.copy()
    Fd[np.arange(12), np.arange(12)] -= 2.0 / P ** 2
    Vs = (V @ Fd @ V)[:12, :12]
    return {"P": P, "theta": np.array(b["theta"], float), "x": np.array(b["par"], float), "V": V,
            "sig": s[:12], "sd_stat": np.sqrt(np.diag(Vs)), "R": Vs / np.sqrt(np.outer(np.diag(Vs), np.diag(Vs)))}


def shift(al, delta=None):
    """Expected (theta_hat - truth) from the prior rows, for truth = theta + delta."""
    g = np.zeros(al["V"].shape[0])
    g[:12] = 2.0 * (al["theta"] + (0.0 if delta is None else delta)) / al["P"] ** 2
    return -(al["V"] @ g)[:12]


def summary(dth, al, bias):
    """dth: theta_hat - truth, shape (n, 12)."""
    n = dth.shape[0]
    z = (dth - bias) / al["sd_stat"]
    zb = z.mean(axis=0)
    return {"n": int(n), "z_mean": zb.tolist(), "z_se": (z.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
            "z_width": z.std(axis=0, ddof=1).tolist(),
            "resid_over_sigma": ((dth - bias).mean(axis=0) / al["sig"]).tolist(),
            "resid_se": (dth.std(axis=0, ddof=1) / np.sqrt(n) / al["sig"]).tolist(),
            "e": float(n * zb @ np.linalg.inv(al["R"]) @ zb),
            "in1": np.sum(np.abs(z) <= 1.0, axis=0).astype(int).tolist()}


def main():
    t0 = time.time()
    al = algebra()
    names = list(KF.NAMES)
    kin = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
    out = {"names": names, "sigma": al["sig"].tolist(),
           "width_theory": (al["sd_stat"] / al["sig"]).tolist(),
           "mean_theory": (shift(al) / al["sig"]).tolist()}

    # ---- part A: the stored run, read with the frozen pull
    p0 = np.array(kin["zero"]["pulls"], float)
    A = summary(p0 * al["sig"], al, shift(al))
    A["raw_mean"], A["raw_width"] = p0.mean(axis=0).tolist(), p0.std(axis=0, ddof=1).tolist()
    out["stored_zero"] = A
    groups, n_in = [], 0
    for g in kin["groups"]:
        k = g["index"]
        d = np.zeros(12)
        d[k] = g["size"]
        pk = np.array(g["pulls"], float)[:, k]
        exp = shift(al, d)[k] / al["sig"][k] + A["resid_over_sigma"][k]
        se = float(pk.std(ddof=1) / np.sqrt(pk.size))
        ok = abs(pk.mean() - exp) <= 2.5 * se
        n_in += int(ok)
        groups.append({"name": g["name"], "sign": g["sign"], "size": g["size"], "observed": float(pk.mean()),
                       "expected": float(exp), "centre_only": float(shift(al, d)[k] / al["sig"][k]), "se": se,
                       "within_2p5": bool(ok)})
    out["stored_groups"] = groups
    out["A1_groups_within"] = n_in
    print("part A  e(frozen pull) %.2f  line %.1f   groups within 2.5 se: %d / 40" % (A["e"], LINE_E, n_in))
    print("%-9s %7s %7s | %7s %7s %7s | %7s %7s" % ("", "raw mu", "raw w", "theory", "th. w", "resid", "z mean", "z w"))
    for i, nm in enumerate(names):
        print("%-9s %+7.3f %7.2f | %+7.3f %7.2f %+7.3f | %+7.3f %7.2f   (%.1f se)"
              % (nm, A["raw_mean"][i], A["raw_width"][i], out["mean_theory"][i], out["width_theory"][i],
                 A["resid_over_sigma"][i], A["z_mean"][i], A["z_width"][i],
                 A["resid_over_sigma"][i] / A["resid_se"][i]), flush=True)

    # ---- known answer KG0
    ctx = KI.make_ctx()
    ka = 0.0
    for i in range(3):
        r = KI.pull_one(al["x"], np.zeros(12), np.random.default_rng(20261210 + i), ctx)
        ka = max(ka, float(np.max(np.abs(np.array(r["pull"]) - p0[i]))))
    out["KG0_abs"] = ka
    print("KG0 max |pull - stored| %.2e  (%.0f s)" % (ka, time.time() - t0), flush=True)

    # ---- part B: the adopted generator
    saved = KF.toy_gauss
    KF.toy_gauss = toy_draw
    dth, chi, sg = [], [], []
    for i in range(NTOY):
        r = KI.pull_one(al["x"], np.zeros(12), np.random.default_rng(SEED0 + i), ctx)
        dth.append(np.array(r["theta"]) - al["theta"])
        sg.append(r["sigma"])
        chi.append(r["chi2"] / r["ndf"])
        if (i + 1) % 50 == 0:
            print("  toy %d / %d  (%.0f s)" % (i + 1, NTOY, time.time() - t0), flush=True)
    KF.toy_gauss = saved
    dth, sg = np.array(dth), np.array(sg)
    B = summary(dth, al, shift(al))
    praw = dth / sg
    B["raw_mean"], B["raw_width"] = praw.mean(axis=0).tolist(), praw.std(axis=0, ddof=1).tolist()
    B["chi2_ndf_median"] = float(np.median(chi))
    B["chi2_ndf_range"] = [float(np.min(chi)), float(np.max(chi))]
    B["sigma_toy_over_base"] = (sg.mean(axis=0) / al["sig"]).tolist()
    B["dtheta"], B["seed0"] = dth.tolist(), SEED0
    out["new_generator"] = B
    print("part B  chi2/ndf median %.3f (%.3f to %.3f)   e %.2f  line %.1f   pooled |z|<1: %d of %d"
          % (B["chi2_ndf_median"], B["chi2_ndf_range"][0], B["chi2_ndf_range"][1], B["e"], LINE_E,
             sum(B["in1"]), 12 * NTOY))
    for i, nm in enumerate(names):
        print("%-9s raw %+7.3f %5.2f | resid %+7.3f (%.1f se) | z mean %+7.3f +- %.3f  width %5.2f  |z|<1 %d"
              % (nm, B["raw_mean"][i], B["raw_width"][i], B["resid_over_sigma"][i],
                 B["resid_over_sigma"][i] / B["resid_se"][i], B["z_mean"][i], B["z_se"][i], B["z_width"][i],
                 B["in1"][i]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kgen.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kgen.json  (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
