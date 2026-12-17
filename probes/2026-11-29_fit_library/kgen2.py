# -*- coding: utf-8 -*-
"""The expected centre as frozen 6.4 defines it -- the fit applied to noiseless pseudo-data at the truth -- for the
data-stage joint fit, and kgen.py's two null batches re-read against it.

kgen.py subtracted only the shift from the twelve prior rows (carried twice).  The joint residual vector has two
more kinds of row that do not fluctuate in a toy and are not zero at the truth: the tail row of each cell,
(N_c - N_m) / sig (the truth has N_c / N_m = 0.84 to 1.20), and the yield-prior row of each cell.  The frozen
expected centre contains all of them by construction.

  m       the kinject pipeline (start at theta = 0, pass one Neyman, pass two with frozen denominators) on
          pseudo-data without noise: control bins equal to their expectation, window numbers equal to the
          prediction;
  linear  -A^-1 J^T r at the truth, r restricted to one group of rows at a time (theta priors, tail rows, yield
          priors), A = J^T J from the Jacobian at m: which rows push which parameter;
  V_stat  A^-1 F A^-1, F from the fluctuating rows only (control bins and the four window rows).

Known answers:
  KC1  the sum of the three linear pieces equals m - theta* to 0.05 of the posterior error for all twelve;
  KC2  the theta-prior piece equals kgen.py's b (computed from kbase.json's covariance) to 0.03.

Predictions, written before the run:
  C1  against m the new batch's z means of kappa_g0 and kappa_g1 are within 2.5 standard errors of zero   (0.6);
  C2  the new batch's N zbar^T R^-1 zbar falls below the frozen line 29.8                                 (0.5);
  C3  the tail rows carry more than half of (m - theta*) minus the theta-prior piece for both kappas      (0.6).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kinject as KI
import kfit as KF
import kbase as KB
import kgen as KG

LINE_E = 29.8


def noiseless(recs, res, base, der, S, rng, par_truth):
    theta, Lr, per = KF.unpack(par_truth, res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
    out = {}
    for c, rec in zip(KF.CELLS[res], recs):
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv = k0 + k1 * rec["xc"]
        p4 = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        out[c] = {"dc": np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None),
                  "n_tot": float(pred_w), "mom": np.array([p4["mean"], p4["var"], p4["charge"]])}
    return out


def row_groups(ctx):
    """Index sets of the joint residual vector: [Z block | J block], each block = per cell (control bins, four
    window rows, one tail row), then twelve theta-prior rows, then one yield-prior row per cell."""
    g = {"fluct": [], "prior": [], "tail": [], "yield": []}
    i = 0
    for res in ("Z", "J"):
        for rec in ctx[res]["recs"]:
            nb = len(rec["xc"])
            g["fluct"] += list(range(i, i + nb + 4))
            g["tail"].append(i + nb + 4)
            i += nb + 5
        g["prior"] += list(range(i, i + 12))
        i += 12
        nc = len(ctx[res]["recs"])
        g["yield"] += list(range(i, i + nc))
        i += nc
    return {k: np.array(v, int) for k, v in g.items()}, i


def main():
    t0 = time.time()
    al = KG.algebra()
    names = list(KF.NAMES)
    kg = json.load(open(os.path.join(HERE, "kgen.json"), encoding="utf-8"))
    kin = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
    ctx = KI.make_ctx()

    saved = KF.toy_gauss
    KF.toy_gauss = noiseless
    r = KI.pull_one(al["x"], np.zeros(12), np.random.default_rng(0), ctx, tol=1e-6)
    KF.toy_gauss = saved
    m_shift = np.array(r["theta"]) - al["theta"]
    print("noiseless fit: iters %s  chi2 %.3f  (%.0f s)" % (r["iters"], r["chi2"], time.time() - t0), flush=True)

    # the Jacobian and the residual at the truth, on the noiseless data, in the metric the pipeline ends with
    x_m = np.concatenate([np.array(r["theta"]), al["x"][12:]])
    st = KB.stats(al["x"], ctx, True)          # whiteners refrozen at the truth; ctx["sd"] is the pass-two one
    J, r0 = st["J"], st["r"]
    grp, nrow = row_groups(ctx)
    assert nrow == r0.size, (nrow, r0.size)
    s = np.sqrt(np.sum(J * J, axis=0))
    Ai = np.linalg.inv((J.T @ J) / np.outer(s, s)) / np.outer(s, s)
    sig = np.sqrt(np.diag(Ai))[:12]
    pieces = {}
    for k in ("prior", "tail", "yield", "fluct"):
        rr = np.zeros_like(r0)
        rr[grp[k]] = r0[grp[k]]
        pieces[k] = (-(Ai @ (J.T @ rr)))[:12]
    lin = pieces["prior"] + pieces["tail"] + pieces["yield"]
    Jf = J[grp["fluct"]]
    Vs = (Ai @ (Jf.T @ Jf) @ Ai)[:12, :12]
    sd_stat = np.sqrt(np.diag(Vs))
    R = Vs / np.outer(sd_stat, sd_stat)
    b_kgen = KG.shift(al)
    ka1 = float(np.max(np.abs(lin - m_shift) / al["sig"]))
    ka2 = float(np.max(np.abs(pieces["prior"] - b_kgen) / al["sig"]))
    print("KC1 max |linear sum - (m - truth)| / sigma %.3f   KC2 max |prior piece - kgen b| / sigma %.3f"
          % (ka1, ka2), flush=True)
    print("residual at the truth, chi2 by group: prior %.2f  tail %.2f  yield %.2f  fluct %.2e"
          % tuple(float(r0[grp[k]] @ r0[grp[k]]) for k in ("prior", "tail", "yield", "fluct")))
    print("%-9s %8s | %8s %8s %8s | %8s %8s" % ("", "m-truth", "prior", "tail", "yield", "sd_stat", "kgen sd"))
    for i, nm in enumerate(names):
        print("%-9s %+8.3f | %+8.3f %+8.3f %+8.3f | %8.3f %8.3f"
              % (nm, m_shift[i] / al["sig"][i], pieces["prior"][i] / al["sig"][i], pieces["tail"][i] / al["sig"][i],
                 pieces["yield"][i] / al["sig"][i], sd_stat[i] / al["sig"][i], al["sd_stat"][i] / al["sig"][i]),
              flush=True)

    def read(dth):
        n = dth.shape[0]
        z = (dth - m_shift) / sd_stat
        zb = z.mean(axis=0)
        return {"n": int(n), "z_mean": zb.tolist(), "z_se": (z.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
                "z_width": z.std(axis=0, ddof=1).tolist(), "e": float(n * zb @ np.linalg.inv(R) @ zb),
                "e_empirical_R": float(n * zb @ np.linalg.inv(np.corrcoef(z.T)) @ zb),
                "in1": np.sum(np.abs(z) <= 1.0, axis=0).astype(int).tolist(),
                "in196": np.sum(np.abs(z) <= 1.96, axis=0).astype(int).tolist()}

    out = {"names": names, "m_minus_truth": m_shift.tolist(), "m_minus_truth_over_sigma": (m_shift / al["sig"]).tolist(),
           "pieces_over_sigma": {k: (v / al["sig"]).tolist() for k, v in pieces.items()},
           "sd_stat": sd_stat.tolist(), "sd_stat_over_sigma": (sd_stat / al["sig"]).tolist(),
           "sigma_here_over_kbase": (sig / al["sig"]).tolist(), "R_stat": R.tolist(),
           "KC1": ka1, "KC2": ka2, "noiseless_iters": r["iters"], "line_e": LINE_E}
    for tag, dth in (("new_generator", np.array(kg["new_generator"]["dtheta"], float)),
                     ("stored_zero", np.array(kin["zero"]["pulls"], float) * al["sig"])):
        o = read(dth)
        out[tag] = o
        print("%s: e %.2f (empirical R %.2f)  line %.1f   pooled |z|<1 %d of %d"
              % (tag, o["e"], o["e_empirical_R"], LINE_E, sum(o["in1"]), 12 * o["n"]))
        for i, nm in enumerate(names):
            print("   %-9s z mean %+7.3f +- %.3f (%+.1f se)  width %5.2f  |z|<1 %d"
                  % (nm, o["z_mean"][i], o["z_se"][i], o["z_mean"][i] / o["z_se"][i], o["z_width"][i], o["in1"][i]),
                  flush=True)
    json.dump(out, open(os.path.join(HERE, "kgen2.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kgen2.json  (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
