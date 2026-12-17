# -*- coding: utf-8 -*-
"""The twelve-number report on the one-prior baseline (kbase1.json), 2026-12-02.

Same analysis as krehang.py (rho, tiers, correlations, eigen directions in prior units, posterior and data
side), on the joint fit that carries the prior once.  Two whitening conventions are both reported, because
c_g0 sits within 1.3 per cent of the 0.316 line and the convention moves sigma by about one per cent:

    start     window whiteners frozen at kjoint.json's solution (what kbase1.py quotes its sigma from);
    solution  window whiteners refrozen at the kbase1 solution (what krehang.py did for kbase.json).

The data side drops the twelve prior rows (there are twelve now, not twenty-four).

Known answers, written before the run:
  K0  under "start" the twelve sigma equal kbase1.json's to 1e-6 relative, chi2 620.2158 to 1e-3;
  K1  under "solution" with the prior in both blocks (ctx prior_once False, kbase.json's point) the rho of
      krehang.json come back to 1e-3 relative: the script is the old one plus a switch.
Predictions:
  R1  the data-side sigma (no prior rows) does not depend on how many copies the prior had: under "solution"
      at kbase1's point it is within 3 per cent of krehang.json's sigma_data for the six parameters the data
      fix, and the three that were data-side "data" (kappa_g0, kappa_g1, d_g1) stay so;
  R2  posterior eigen directions at or under 0.316: six or seven (seven with two copies);
  R3  the largest correlation is still c_g1 - s_g1, and it drops from +0.855 (a weaker prior leaves more of
      the data's own degeneracy... so it should RISE; written: it rises, to between 0.86 and 0.93).

usage: python -B krehang1.py   (reads kbase1.json, writes krehang1.json)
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


def analyse(x, x_pass1, freeze_at, prior_once):
    ctx = {r: KB.setup(r) for r in KB.RES}
    ctx["prior_once"] = prior_once
    ctx["sd"] = None
    ctx["sd"] = KB.sd_of(x_pass1, ctx)
    KB.refreeze(freeze_at, ctx)
    r0 = KB.r_of(x, ctx)
    J = KB.jac_of(x, ctx)
    nz = sum(r["dc"].size + 5 for r in ctx["Z"]["recs"])
    nj = sum(r["dc"].size + 5 for r in ctx["J"]["recs"])
    keep = np.ones(r0.size, bool)
    keep[nz:nz + 12] = False
    if not prior_once:
        off = nz + 12 + len(KF.CELLS["Z"])
        keep[off + nj:off + nj + 12] = False
    # the rows dropped must be exactly theta / PRIOR
    chk = np.abs(r0[~keep].reshape(-1, 12) - x[:12] / PRIOR).max()
    cov = KF.scaled_cov(J.T @ J)
    covd = KF.scaled_cov(J[keep].T @ J[keep])
    sig = np.sqrt(np.diag(cov)[:12])
    sigd = np.sqrt(np.diag(covd)[:12])
    return {"chi2": float(r0 @ r0), "nrow": int(r0.size), "n_kept": int(keep.sum()), "prior_row_check": float(chk),
            "sigma": sig, "sigma_data": sigd, "corr": cov[:12, :12] / np.outer(sig, sig),
            "eig_post": KR.directions(cov[:12, :12], PRIOR), "eig_data": KR.directions(covd[:12, :12], PRIOR)}


def show(tag, a, theta):
    rho, rhod = a["sigma"] / PRIOR, a["sigma_data"] / PRIOR
    print("\n== %s: chi2 %.4f, rows %d, kept %d, prior-row check %.1e"
          % (tag, a["chi2"], a["nrow"], a["n_kept"], a["prior_row_check"]), flush=True)
    print("%-9s %12s %11s %7s %-8s %11s %7s %-8s" % ("parameter", "theta", "sigma", "rho", "tier", "sigma_data",
                                                    "rho_d", "tier_d"), flush=True)
    for k in range(12):
        print("%-9s %+12.5e %11.4e %7.3f %-8s %11.4e %7.3f %-8s"
              % (NAMES[k], theta[k], a["sigma"][k], rho[k], KR.tier(rho[k]), a["sigma_data"][k], rhod[k],
                 KR.tier(rhod[k])), flush=True)
    print("correlations with |r| >= 0.30: " + ", ".join(
        "%s-%s %+.3f" % (NAMES[i], NAMES[j], a["corr"][i, j])
        for i in range(12) for j in range(i + 1, 12) if abs(a["corr"][i, j]) >= 0.30), flush=True)
    print("eigen directions sqrt(lambda), posterior / data side:", flush=True)
    for i, (p, d) in enumerate(zip(a["eig_post"], a["eig_data"])):
        print("   d%-2d %.4f / %.4f  %-8s %-8s " % (i, p["sqrt_lambda"], d["sqrt_lambda"], p["tier"], d["tier"])
              + " ".join("%s %+.2f" % (n, v) for n, v in KR.top(p["vector"], NAMES, 3)), flush=True)


def pack(a):
    rho, rhod = a["sigma"] / PRIOR, a["sigma_data"] / PRIOR
    return {"chi2": a["chi2"], "nrow": a["nrow"], "n_kept": a["n_kept"], "sigma": a["sigma"].tolist(),
            "rho": rho.tolist(), "tier": [KR.tier(r) for r in rho], "sigma_data": a["sigma_data"].tolist(),
            "rho_data": rhod.tolist(), "tier_data": [KR.tier(r) for r in rhod], "corr": a["corr"].tolist(),
            "eig_post": a["eig_post"], "eig_data": a["eig_data"]}


def main():
    b1 = json.load(open(os.path.join(HERE, "kbase1.json"), encoding="utf-8"))
    b2 = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    old = json.load(open(os.path.join(HERE, "krehang.json"), encoding="utf-8"))
    x, x1, x0 = np.array(b1["par"]), np.array(b1["par_pass1"]), np.array(b1["par_start"])

    a_start = analyse(x, x1, x0, True)
    k0 = float(np.max(np.abs(a_start["sigma"] / np.array(b1["sigma"][:12]) - 1)))
    print("K0 sigma vs kbase1.json: max relative %.2e; chi2 %.4f (kbase1 %.4f)" % (k0, a_start["chi2"], b1["chi2_pass2"]))
    xo, xo1 = np.array(b2["par"]), np.array(b2["par_pass1"])
    a_old = analyse(xo, xo1, xo, False)
    k1 = float(np.max(np.abs(a_old["sigma"] / PRIOR / np.array(old["rho"]) - 1)))
    k1d = float(np.max(np.abs(a_old["sigma_data"] / PRIOR / np.array(old["rho_data"]) - 1)))
    print("K1 two copies at kbase.json's point: rho vs krehang.json max relative %.2e, rho_data %.2e" % (k1, k1d))

    a_sol = analyse(x, x1, x, True)
    show("prior once, whiteners frozen at the start", a_start, x[:12])
    show("prior once, whiteners refrozen at the solution", a_sol, x[:12])
    r1 = a_sol["sigma_data"] / np.array(old["sigma_data"])
    print("\nR1 data-side sigma, one copy / two copies (both refrozen at their solution): "
          + " ".join("%.3f" % v for v in r1))
    n_post = {t: sum(1 for d in a["eig_post"] if d["sqrt_lambda"] <= 0.316) for t, a in (("start", a_start), ("solution", a_sol))}
    n_data = {t: sum(1 for d in a["eig_data"] if d["sqrt_lambda"] <= 0.316) for t, a in (("start", a_start), ("solution", a_sol))}
    print("R2 eigen directions at or under 0.316: posterior %s, data side %s" % (n_post, n_data))
    print("R3 corr(c_g1, s_g1): start %+.3f, solution %+.3f (two copies %+.3f)"
          % (a_start["corr"][8, 9], a_sol["corr"][8, 9], np.array(old["corr"])[8][9]))
    out = {"par": b1["par"], "names": NAMES, "start": pack(a_start), "solution": pack(a_sol),
           "two_copies_recomputed": pack(a_old),
           "known_answers": {"K0": k0, "K1_rho": k1, "K1_rho_data": k1d},
           "R1_sigma_data_ratio": r1.tolist(), "R2_n_post": n_post, "R2_n_data": n_data,
           "source": "kbase1.json (prior once, two-pass joint fit); two whitening conventions"}
    json.dump(out, open(os.path.join(HERE, "krehang1.json"), "w", encoding="utf-8"), indent=1)
    print("wrote krehang1.json")


if __name__ == "__main__":
    main()
