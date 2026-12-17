# -*- coding: utf-8 -*-
"""The twelve parameters the data stage reports, and the directions the data determine.

Decision of 2026-11-29 (fit library design, item 4a): report the twelve numbers with their errors, the 12x12
covariance, rho = sigma/prior and the tier of each parameter, and an eigen-direction table.  The eigen table also
answers the probe promised on 2026-11-27 -- at the data's sample size, how many combinations of the twelve
parameters does the data determine -- in its direction-wise form.

Nothing is refitted.  The input is the adopted joint fit (kjoint.json: Z and J/psi on one set of twelve
parameters, 64 parameters, 572 rows) and the Jacobian at its stored solution gives two covariances:

  posterior  all rows, i.e. the fit as it is reported; the twelve prior rows theta/PRIOR of both resonances are in
             it, so this is the marginal posterior of the twelve parameters;
  data only  the same Jacobian with those twenty-four rows removed; this is what the data alone measure, with the
             per-cell block parameters still marginalised.

Rows of the joint residual vector, per resonance: per cell nb control rows + 4 window rows + 1 tail row (nb+5
each), then the twelve prior rows, then n_cell rows (N_m/(L M_c) - 1)/sigma_delta.  So nrow = n_cell (nb+5) + 12
+ n_cell fixes nb, and that identity is checked here.

Both covariances are put in prior units, Ct = C / (prior prior^T): the diagonal entries are rho^2 and the
eigenvalues are the variance of the twelve eigen-directions in units of the prior.  A direction is data determined
when sqrt(lambda) <= 0.316 and back at the prior when >= 0.949 (the rule of 2026-11-26).

Predictions, written before the run:
  M1  the largest off-diagonal |correlation| is between a_g0 and eps_g0, at least 0.70: both move the window mean,
      and the mean row is what sets the scale of both.
  M2  two to four of the twelve parameters are data determined in the posterior; kappa_g1 and d_g1 are in that
      set and a_g0 is the first borderline one.
  M3  in the data-only covariance three to six of the twelve directions have sqrt(lambda) <= 0.316.
  M4  the least determined posterior direction (largest sqrt(lambda)) is dominated by eps_g0 and eps_g1 with a
      combined loading of at least 0.60.

Usage: python -B kreport.py    (reads kjoint.json, writes kreport.json, prints the tables)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

RES = ("Z", "J")
MODEL_J = "ktheta_v5_J_jpg2full_full.json"
OUT = "kreport.json"
THRESH = (0.316, 0.949)


def tier(r):
    return "data" if r <= THRESH[0] else ("prior" if r >= THRESH[1] else "partial")


def load():
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF
    import kjoint as KJ
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    KJ.KF = KF
    ctx = {r: KJ.setup(r) for r in RES}
    ctx["sig_delta"] = None
    return KF, KJ, ctx


def freeze(KF, KJ, ctx, x):
    for res in RES:
        b = ctx[res]
        bp = KJ.block_par(x, res)
        b["C4"] = KF.whiteners(bp, res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = int(KF.residuals(bp, res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                     b["N_m0"], b["C4"], None).size)


def prior_rows(KF, ctx, res):
    nrow = int(ctx[res]["nrow"])
    ncell = len(KF.CELLS[res])
    if (nrow - 12 - ncell) % ncell:
        raise SystemExit("row layout does not close for %s: nrow %d ncell %d" % (res, nrow, ncell))
    nb = (nrow - 12 - ncell) // ncell - 5
    start = ncell * (nb + 5)
    return start, start + 12, nb


def directions(C, prior):
    W, V = np.linalg.eigh(C / np.outer(prior, prior))
    order = np.argsort(W)
    out = []
    for i in order:
        lam = float(W[i])
        v = V[:, i].copy()
        if v[int(np.argmax(np.abs(v)))] < 0:
            v = -v
        base = float(np.sqrt(max(lam, 0.0)))
        out.append({"lambda": lam, "sqrt_lambda": base, "tier": tier(base), "vector": v.tolist()})
    return out


def top(vec, names, k=3):
    idx = list(np.argsort(-np.abs(np.asarray(vec, float)))[:k])
    return [[names[j], float(vec[j])] for j in idx]


def main():
    joint = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    KF, KJ, ctx = load()
    names = list(KF.NAMES)
    prior = np.array(KF.PRIOR, float)
    x = np.array(joint["par"], float)

    freeze(KF, KJ, ctx, x)
    nz, nj = int(ctx["Z"]["nrow"]), int(ctx["J"]["nrow"])
    r0 = KJ.r_of(x, ctx)
    J = KJ.jac_of(x, ctx)
    if J.shape != (nz + nj, 64) or r0.size != nz + nj:
        raise SystemExit("unexpected shape %s / %d" % (str(J.shape), r0.size))

    pz = prior_rows(KF, ctx, "Z")
    pj = prior_rows(KF, ctx, "J")
    keep = np.ones(nz + nj, bool)
    keep[pz[0]:pz[1]] = False
    keep[nz + pj[0]:nz + pj[1]] = False

    cov = KF.scaled_cov(J.T @ J)
    covd = KF.scaled_cov(J[keep].T @ J[keep])
    sig = np.sqrt(np.maximum(np.diag(cov)[:12], 0.0))
    sigd = np.sqrt(np.maximum(np.diag(covd)[:12], 0.0))
    rho = sig / prior
    rhod = sigd / prior
    c12 = cov[:12, :12]
    corr = c12 / np.outer(sig, sig)
    ed = directions(c12, prior)
    edd = directions(covd[:12, :12], prior)

    chi2 = float(r0 @ r0)
    print("joint solution: chi2 %.3f (stored chi2_sol %.3f), nrow %d, ndf %d"
          % (chi2, joint["chi2_sol"], nz + nj, nz + nj - 64), flush=True)
    print("rows: Z %d (nb %d, prior %d..%d), J %d (nb %d, prior %d..%d), kept %d"
          % (nz, pz[2], pz[0], pz[1] - 1, nj, pj[2], nz + pj[0], nz + pj[1] - 1, int(keep.sum())), flush=True)
    print("", flush=True)
    print("%-9s %12s %12s %6s %-8s %12s %6s %-8s"
          % ("name", "theta", "sigma", "rho", "tier", "sigma_data", "rhod", "tier_d"), flush=True)
    for k in range(12):
        print("%-9s %12.5g %12.5g %6.3f %-8s %12.5g %6.3f %-8s"
              % (names[k], x[k], sig[k], rho[k], tier(rho[k]), sigd[k], rhod[k], tier(rhod[k])), flush=True)

    print("", flush=True)
    print("correlations above 0.3 in absolute value:", flush=True)
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(corr[i, j]) >= 0.30:
                print("  %-9s %-9s %+0.3f" % (names[i], names[j], corr[i, j]), flush=True)

    print("", flush=True)
    print("posterior eigen-directions, sorted by variance in prior units:", flush=True)
    for i, d in enumerate(ed):
        print("  %2d sqrt_lambda %8.4f %-8s %s"
              % (i, d["sqrt_lambda"], d["tier"],
                 " ".join("%s %+0.2f" % (a, b) for a, b in top(d["vector"], names))), flush=True)
    print("", flush=True)
    print("data-only eigen-directions:", flush=True)
    for i, d in enumerate(edd):
        print("  %2d sqrt_lambda %8.4f %-8s %s"
              % (i, d["sqrt_lambda"], d["tier"],
                 " ".join("%s %+0.2f" % (a, b) for a, b in top(d["vector"], names))), flush=True)

    nd = int(sum(1 for k in range(12) if rho[k] <= THRESH[0]))
    npri = int(sum(1 for k in range(12) if rho[k] >= THRESH[1]))
    ndd = int(sum(1 for d in ed if d["tier"] == "data"))
    nddd = int(sum(1 for d in edd if d["tier"] == "data"))
    print("", flush=True)
    print("parameters data determined %d, partial %d, back at prior %d" % (nd, 12 - nd - npri, npri), flush=True)
    print("directions data determined: posterior %d, data only %d (of 12)" % (ndd, nddd), flush=True)

    off = np.abs(corr - np.diag(np.diag(corr)))
    i, j = np.unravel_index(int(np.argmax(off)), off.shape)
    print("M1 largest off-diagonal |corr| %.3f between %s and %s" % (off[i, j], names[i], names[j]), flush=True)
    print("M2 data-determined parameters: %s" % ", ".join(names[k] for k in range(12)
                                                          if rho[k] <= THRESH[0]), flush=True)
    print("M3 data-only directions with sqrt_lambda <= 0.316: %d" % nddd, flush=True)
    worst = ed[-1]
    tops = dict(top(worst["vector"], names, 12))
    print("M4 least determined direction: sqrt_lambda %.3f, eps_g0 %+0.2f eps_g1 %+0.2f, top %s"
          % (worst["sqrt_lambda"], tops.get("eps_g0", 0.0), tops.get("eps_g1", 0.0),
             " ".join("%s %+0.2f" % (a, b) for a, b in top(worst["vector"], names))), flush=True)

    # Known answer, checked after the run: this is the same construction kjoint.py quoted, so the twelve sigmas
    # must reproduce kjoint.json's sigma_theta, and each must sit below the smaller per-resonance sigma.
    st = np.array(joint["sigma_theta"], float)
    rel = float(np.max(np.abs(sig - st) / st))
    sz = json.load(open(os.path.join(HERE, "data_fit_floor_Z.json"), encoding="utf-8"))["sigma_sol"][:12]
    sj = json.load(open(os.path.join(HERE, "data_fit_floor_J_jpg2full.json"), encoding="utf-8"))["sigma_sol"][:12]
    above = [names[k] for k in range(12) if sig[k] > min(sz[k], sj[k]) * (1.0 + 1e-12)]
    print("K0 sigma vs kjoint.json sigma_theta: max relative difference %.2e; above the smaller "
          "per-resonance sigma: %s" % (rel, above if above else "none"), flush=True)

    out = {"names": names, "prior": prior.tolist(), "theta": x[:12].tolist(), "sigma": sig.tolist(),
           "rho": rho.tolist(), "tier": [tier(r) for r in rho],
           "sigma_data": sigd.tolist(), "rho_data": rhod.tolist(), "tier_data": [tier(r) for r in rhod],
           "corr": corr.tolist(), "cov_theta": c12.tolist(), "cov_data_theta": covd[:12, :12].tolist(),
           "eig_posterior": [{"sqrt_lambda": d["sqrt_lambda"], "tier": d["tier"],
                              "vector": d["vector"], "top": top(d["vector"], names, 3)} for d in ed],
           "eig_data": [{"sqrt_lambda": d["sqrt_lambda"], "tier": d["tier"],
                         "vector": d["vector"], "top": top(d["vector"], names, 3)} for d in edd],
           "chi2": chi2, "chi2_stored": joint["chi2_sol"], "nrow": nz + nj,
           "nb": {"Z": pz[2], "J": pj[2]},
           "n_parameters_data": nd, "n_directions_data_posterior": ndd, "n_directions_data_only": nddd,
           "source": "kjoint.json (adopted joint fit, whitening frozen at its solution)",
           "note": "rho = sigma/prior; tier from the 2026-11-26 rule (data <= 0.316, prior >= 0.949); the "
                   "data-only covariance drops the twenty-four theta prior rows and keeps the per-cell rows"}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
