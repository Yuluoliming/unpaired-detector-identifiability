# -*- coding: utf-8 -*-
"""The twelve-number report re-hung on the two-pass baseline (Ziqing, 2026-11-29).

kreport.py measures rho, the tiers, the correlations and the eigen-direction spectrum of the twelve shape
parameters at the adopted joint solution.  The adopted solution is now kbase.json (pass two, control-bin
denominators frozen at the pass-one solution), so the same analysis is repeated there with the same freeze
convention kbase uses: the whitening of both resonances frozen at the solution, the covariance the numerical
Jacobian of that whitened residual.

Usage: python -B krehang.py   (reads kbase.json, writes krehang.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import kbase as KB
import kreport as KR

KF = KB.KF
NAMES = list(KF.NAMES)
PRIOR = np.array(KF.PRIOR, float)


def main():
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x = np.array(base["par"], float)
    ctx = {r: KB.setup(r) for r in KB.RES}
    ctx["sd"] = None
    ctx["sd"] = KB.sd_of(np.array(base["par_pass1"], float), ctx)   # pass-one denominators, frozen
    KB.refreeze(x, ctx)
    r0 = KB.r_of(x, ctx)
    J = KB.jac_of(x, ctx)
    nrow = {}
    for res in KB.RES:
        b = ctx[res]
        b["nrow"] = int(KF.residuals(KB.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"],
                                     b["S"], b["N_m0"], b["C4"], None).size)
        nrow[res] = b["nrow"]
    if r0.size != sum(nrow.values()) or J.shape != (r0.size, 64):
        raise SystemExit("unexpected shape %s / %d" % (str(J.shape), r0.size))

    keep = np.ones(r0.size, bool)
    pz = KR.prior_rows(KF, ctx, "Z")
    pj = KR.prior_rows(KF, ctx, "J")
    keep[pz[0]:pz[1]] = False
    keep[nrow["Z"] + pj[0]:nrow["Z"] + pj[1]] = False

    cov = KF.scaled_cov(J.T @ J)
    covd = KF.scaled_cov(J[keep].T @ J[keep])
    sig = np.sqrt(np.maximum(np.diag(cov)[:12], 0.0))
    sigd = np.sqrt(np.maximum(np.diag(covd)[:12], 0.0))
    rho, rhod = sig / PRIOR, sigd / PRIOR
    corr = cov[:12, :12] / np.outer(sig, sig)
    ed = KR.directions(cov[:12, :12], PRIOR)
    edd = KR.directions(covd[:12, :12], PRIOR)
    chi2 = float(r0 @ r0)

    sigk = np.array(base["sigma"], float)[:12]
    print("solution chi2 %.3f (kbase chi2_pass2 %.3f), nrow %d, ndf %d"
          % (chi2, base["chi2_pass2"], r0.size, r0.size - 64), flush=True)
    print("K0 sigma vs kbase.json sigma: max relative difference %.2e" % np.max(np.abs(sig / sigk - 1.0)), flush=True)
    print("rows: Z %d (nb %d), J %d (nb %d), kept %d"
          % (nrow["Z"], pz[2], nrow["J"], pj[2], int(keep.sum())), flush=True)
    print("", flush=True)
    print("%-9s %12s %12s %7s %-8s %12s %7s %-8s" % ("parameter", "theta", "sigma", "rho", "tier",
                                                      "sigma_data", "rho_d", "tier_d"), flush=True)
    for k in range(12):
        print("%-9s %12.5g %12.5g %7.3f %-8s %12.5g %7.3f %-8s"
              % (NAMES[k], base["par"][k], sig[k], rho[k], KR.tier(rho[k]), sigd[k], rhod[k],
                 KR.tier(rhod[k])), flush=True)
    print("", flush=True)
    print("correlations with |r| >= 0.30:", flush=True)
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(corr[i, j]) >= 0.30:
                print("   %-9s %-9s %+.3f" % (NAMES[i], NAMES[j], corr[i, j]), flush=True)
    print("", flush=True)
    print("eigen directions (posterior | data side):", flush=True)
    for i, (a, b) in enumerate(zip(ed, edd)):
        print("   d%-2d %.4f/%.4f %-8s %-8s " % (i, a["sqrt_lambda"], b["sqrt_lambda"], a["tier"], b["tier"])
              + " ".join("%s %+.2f" % (n, v) for n, v in KR.top(a["vector"], NAMES, 3)), flush=True)
    out = {"par": base["par"], "sigma": sig.tolist(), "rho": rho.tolist(),
           "tier": [KR.tier(r) for r in rho], "sigma_data": sigd.tolist(), "rho_data": rhod.tolist(),
           "tier_data": [KR.tier(r) for r in rhod], "corr": corr.tolist(),
           "eig_post": ed, "eig_data": edd, "chi2": chi2, "nrow": int(r0.size),
           "n_kept": int(keep.sum()), "nb": {"Z": pz[2], "J": pj[2]},
           "source": "kbase.json (two-pass joint fit, whitening frozen at the solution)"}
    json.dump(out, open(os.path.join(HERE, "krehang.json"), "w", encoding="utf-8"), indent=1)
    print("wrote krehang.json", flush=True)


if __name__ == "__main__":
    main()
