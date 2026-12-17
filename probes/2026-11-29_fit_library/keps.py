# -*- coding: utf-8 -*-
"""Decision 3 of the fit library: the energy-loss prior in the joint likelihood.

The design (2026-11-29) is that the 3 MeV Gaussian prior on eps enters the likelihood, as it did in G3's
configuration, and that the a-eps correlation is reported.  kfit.py already carries the prior rows theta/PRIOR
with PRIOR[5] = PRIOR[11] = 0.003, so the design variant is the adopted likelihood; this script measures what the
prior's width does, which is the part of decision 3 the table cannot show.

Variants of the eps prior width only (everything else fixed: same start point = kjoint.json's adopted par, same
whitening frozen at that point, same sigma_delta = 20/30 per cent):
  design  3 MeV (0.003)
  tight   1 MeV (0.0003)
  free    no prior (1e6; the row is numerically zero)

Predictions, written before the run:
  E1  the design variant reproduces kjoint.json's twelve parameters to 0.01 sigma (this checks the
      re-implementation, not the physics);
  E2  freeing eps moves a_g0 by less than 0.3 sigma and grows sigma(a_g0) by at most 8 per cent (kreport's
      posterior correlation a_g0-eps_g0 is +0.27, so 1/sqrt(1-rho^2) = 1.04) -- if either fails, the twelve are
      more entangled with the prior than the correlation matrix suggests;
  E3  tightening to 1 MeV moves a_g0 by 0.1 to 0.5 sigma towards zero eps and shrinks sigma(a_g0) by less than
      5 per cent;
  E4  in the design variant |rho(a_g0, eps_g0)| is between 0.20 and 0.35 and |rho(a_g1, eps_g1)| is below 0.20.

Known answers, written before the run:
  K1  the design variant's chi2 at the start point equals kjoint.json's chi2_sol to 0.01, and its first GN step is
      below 0.01 sigma (the adopted solution is stationary under the prior rows);
  K2  chi2(free) <= chi2(tight) <= chi2(design) on their own metrics, and the ordering of the freed-vs-design chi2
      is within one unit (the constraint is weak);
  K3  the twelve parameters at the free variant are unchanged by more than 1 sigma (E2 is the quantitative form).

usage: python -B keps.py      (writes keps.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

MODEL_J = os.environ.get("KE_MODEL", "ktheta_v5_J_jpg2full_full.json")
RES = ("Z", "J")
OUT = "keps.json"
KF = None
KJ = None
PRIOR_D = None
FREE = 1.0e6
VARIANTS = (("design", 0.003), ("tight", 0.0003), ("free", FREE))
EPS_SLOTS = (5, 11)


def steps_of_design(par, res):
    cells = KF.CELLS[res]
    st = np.zeros(par.size)
    st[:12] = 1e-3 * PRIOR_D
    i = 12
    for c in cells:
        st[i] = 1e-4 * max(abs(par[i]), 1.0)
        st[i + 1] = 1e-4 * max(abs(par[i + 1]), 1.0)
        st[i + 2] = 1e-4 * max(abs(par[i + 2]), 1e-3)
        st[i + 3] = 1e-4 * max(abs(par[i + 3]), 1e-4)
        i += 4
    return st


def r_of(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(KJ.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"]))
    return np.concatenate(out)


def jac_of(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        Jb = KF._jac(KJ.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                     b["C4"])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J


def fit(x, ctx, iters=60, tol=1e-2, label=""):
    hist = []
    for it in range(iters):
        r0 = r_of(x, ctx)
        J = jac_of(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        step = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        x = x + d
        hist.append(float(r0 @ r0))
        print("%s iter %d chi2 %.3f max step %.5f sigma" % (label, it, hist[-1], step), flush=True)
        if step < tol:
            break
    r0 = r_of(x, ctx)
    J = jac_of(x, ctx)
    cov = KF.scaled_cov(J.T @ J)
    return {"x": x, "cov": cov, "chi2": float(r0 @ r0), "nrow": int(r0.size), "iters": it + 1,
            "hist": hist, "sig": np.sqrt(np.maximum(np.diag(cov), 1e-300))}


def corr_of(cov):
    s = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    return cov / np.outer(s, s)


def main():
    global KF, KJ, PRIOR_D
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    import kjoint as KJ0
    KJ = KJ0
    KJ.KF = KF
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    PRIOR_D = np.array(KF.PRIOR, float)
    adopted = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    x0 = np.array(adopted["par"], float)
    ctx = {r: KJ.setup(r) for r in RES}
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                 b["N_m0"], b["C4"]).size
    print("rows Z %d J %d" % (ctx["Z"]["nrow"], ctx["J"]["nrow"]), flush=True)
    print("prior at start: eps rows Z %.4g J %.4g ; expected chi2_sol %.6f"
          % (PRIOR_D[5], PRIOR_D[11], 0.0 + json.load(open(os.path.join(HERE, "kjoint.json"),
                                                           encoding="utf-8"))["chi2_sol"]), flush=True)
    out = {"model_J": MODEL_J, "variants": {}, "eps_slots": list(EPS_SLOTS),
           "prior_widths": {name: w for name, w in VARIANTS}}
    fits = {}
    for name, w in VARIANTS:
        pr = np.array(PRIOR_D, float)
        for s in EPS_SLOTS:
            pr[s] = w
        KF.PRIOR = pr
        KF.steps_of = steps_of_design
        print("== %s eps prior %.4g (both groups)" % (name, w), flush=True)
        o = fit(x0.copy(), ctx, label=name)
        fits[name] = o
        out["variants"][name] = {"eps_prior": w, "theta": o["x"][:12].tolist(),
                                 "sigma_theta": o["sig"][:12].tolist(), "chi2": o["chi2"],
                                 "nrow": o["nrow"], "iters": o["iters"], "hist": o["hist"],
                                 "par": o["x"].tolist()}
        C = corr_of(o["cov"])
        out["variants"][name]["corr_theta"] = C[:12, :12].tolist()
        out["variants"][name]["rho_a_eps"] = {"0": float(C[0, 5]), "1": float(C[6, 11])}
    th_d = fits["design"]["x"][:12]
    sig_d = fits["design"]["sig"][:12]
    out["theta_design"] = th_d.tolist()
    out["sigma_at_design"] = sig_d.tolist()
    out["names"] = KF.NAMES
    for name in ("tight", "free"):
        d = fits[name]["x"][:12] - th_d
        out["variants"][name]["shift"] = d.tolist()
        out["variants"][name]["shift_over_sigma"] = (d / sig_d).tolist()
        out["variants"][name]["max_shift_over_sigma"] = float(np.max(np.abs(d / sig_d)))
    out["sigma_a_design"] = [float(sig_d[0]), float(sig_d[6])]
    out["sigma_a_variants"] = {name: [float(fits[name]["sig"][0]), float(fits[name]["sig"][6])]
                               for name, _ in VARIANTS}
    out["eps_theta_design"] = [float(th_d[5]), float(th_d[11])]
    out["eps_theta_variants"] = {name: [float(fits[name]["x"][5]), float(fits[name]["x"][11])]
                                 for name, _ in VARIANTS}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    nm = out["names"]
    for name, _ in VARIANTS:
        v = out["variants"][name]
        print("%-7s chi2 %10.3f  eps_g0 %+.5g  eps_g1 %+.5g  sig_a0 %.4g  sig_a1 %.4g"
              % (name, v["chi2"], v["theta"][5], v["theta"][11], v["sigma_theta"][0], v["sigma_theta"][6]),
              flush=True)
    for k in range(12):
        print("%-9s design %+10.5g +- %9.4g  tight %+7.3f  free %+7.3f"
              % (nm[k], th_d[k], sig_d[k], out["variants"]["tight"]["shift_over_sigma"][k],
                 out["variants"]["free"]["shift_over_sigma"][k]), flush=True)
    C = np.array(out["variants"]["design"]["corr_theta"])
    print("rho(a_g0,eps_g0) %+.3f  rho(a_g1,eps_g1) %+.3f  max |rho(a,eps)| %.3f"
          % (C[0, 5], C[6, 11], max(abs(C[0, 5]), abs(C[6, 11]))), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
