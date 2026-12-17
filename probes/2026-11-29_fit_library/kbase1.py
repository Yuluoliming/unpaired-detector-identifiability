# -*- coding: utf-8 -*-
"""The data-stage baseline with the prior counted once (Ziqing, 2026-12-02: "改成一份").

kbase.py builds the joint residual vector by concatenating the two resonance blocks, and each block ends with
its own twelve rows theta_k / PRIOR_k.  The twelve parameters are shared, so the prior entered twice, which is
a prior narrower by sqrt(2) (frozen text 6.3 has it once; the G3 driver g3fit.fit has it once).  Here the J/psi
block leaves its prior rows out (kfit.residuals(with_prior=False)); nothing else changes:

    start   kjoint.json's solution, window whiteners frozen there (as kbase does);
    pass 1  Gauss-Newton with Neyman denominators;
    pass 2  the same with the control-bin denominators frozen at the pass-one solution;
    errors  the Jacobian at the pass-two solution.

The tolerance is 1e-4 of a sigma instead of kbase's 1e-2: at 1e-2 the second pass-two step is 1.0e-2 and the
stop is a coin toss (probes/2026-12-02_fitrev1_kit/NOTE.md); the two stops differ by 3e-5 sigma.

Known answers, written before the run (2026-12-02):
  K0  with ctx["prior_once"] absent, the residual vector at the start is 572 rows with chi2 615.9708
      (kbase.json's chi2_kjoint) to 1e-6: the switch changes nothing by default;
  K1  with the prior once: 560 rows; chi2 612.0662 after pass one and 620.2158 after pass two, to 1e-3
      (probes/2026-12-02_fitrev1_kit/reference.json, P1_tight_, produced by masking rows instead of the switch);
  K2  theta within 1e-3 sigma of that reference, sigma within 1e-4 relative;
  K3  chi2(two copies) - chi2(one copy) at the start equals sum (theta/PRIOR)^2 to 1e-9.
Check, reported and not judged:
  C1  refreezing the window whiteners at the new solution and repeating the two passes moves theta by less
      than 0.05 sigma (the solution moved by at most 0.29 sigma, the whitening is a slow function of it).

usage: python -B kbase1.py   (writes kbase1.json; kbase.json is left as the record of the two-copy baseline)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kbase as KB

KF = KB.KF
RES = KB.RES
TOL = 1e-4
REF = os.path.join(ROOT, "probes", "2026-12-02_fitrev1_kit", "reference.json")


def context(prior_once=True):
    ctx = {r: KB.setup(r) for r in RES}
    ctx["sd"] = None
    ctx["prior_once"] = prior_once
    return ctx


def two_pass(x0, ctx, tol=TOL):
    ctx["sd"] = None
    x1, h1, it1, mv1, c1 = KB.gn(x0, ctx, tol=tol)
    s1 = KB.stats(x1, ctx, False)
    sd = KB.sd_of(x1, ctx)
    ctx["sd"] = sd
    x2, h2, it2, mv2, c2 = KB.gn(x1, ctx, tol=tol)
    s2 = KB.stats(x2, ctx, False)
    return {"x1": x1, "x2": x2, "chi2_1": s1["chi2"], "chi2_2": s2["chi2"], "iters": [int(it1), int(it2)],
            "last_move": [mv1, mv2], "sigma": s2["sigma"], "sigma_1": s1["sigma"], "cov": s2["cov"],
            "nrow": s2["nrow"], "ndf": s2["ndf"], "sd": sd, "hist": [h1, h2]}


def main():
    t0 = time.time()
    kj = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    kb = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    ref = json.load(open(REF, encoding="utf-8"))["P1_tight_"]
    x0 = np.array(kj["par"], float)
    prior = np.array(KF.PRIOR, float)

    # K0, K3: the switch
    c2 = context(prior_once=False)
    KB.refreeze(x0, c2)
    r2 = KB.r_of(x0, c2)
    ctx = context(prior_once=True)
    KB.refreeze(x0, ctx)
    r1 = KB.r_of(x0, ctx)
    k0 = float(r2 @ r2) - kb["chi2_kjoint"]
    k3 = float(r2 @ r2) - float(r1 @ r1) - float(np.sum((x0[:12] / prior) ** 2))
    print("K0 rows %d chi2 %.6f  (kbase.json %.6f, diff %+.2e)" % (r2.size, r2 @ r2, kb["chi2_kjoint"], k0), flush=True)
    print("K3 rows %d  chi2 difference minus sum (theta/prior)^2 = %+.2e" % (r1.size, k3), flush=True)

    o = two_pass(x0, ctx)
    th, sig = o["x2"][:12], o["sigma"][:12]
    dth = (th - np.array(ref["theta"])) / np.array(ref["sigma_theta"])
    dsg = sig / np.array(ref["sigma_theta"]) - 1.0
    print("K1 rows %d  chi2 %.6f %.6f  (reference %.6f %.6f)  iters %s"
          % (o["nrow"], o["chi2_1"], o["chi2_2"], ref["chi2"][0], ref["chi2"][1], o["iters"]), flush=True)
    print("K2 max |dtheta| %.2e sigma, max |dsigma| %.2e relative" % (np.abs(dth).max(), np.abs(dsg).max()), flush=True)

    # C1: refreeze the window whiteners at the new solution and repeat
    cr = context(prior_once=True)
    KB.refreeze(o["x2"], cr)
    orf = two_pass(o["x2"], cr)
    c1 = (orf["x2"][:12] - th) / sig
    print("C1 whiteners refrozen at the solution: chi2 %.4f, max |move| %.4f sigma, max |sigma ratio - 1| %.4f"
          % (orf["chi2_2"], np.abs(c1).max(), np.abs(orf["sigma"][:12] / sig - 1).max()), flush=True)

    old_th, old_sig = np.array(kb["theta"]), np.array(kb["sigma"][:12])
    move = (th - old_th) / old_sig
    rho, rho_old = sig / prior, old_sig / prior
    tier = lambda r: "data" if r <= 0.316 else ("prior" if r >= 0.949 else "partial")
    print("%-9s %13s %11s %8s %8s  %-8s  %8s %-8s %8s" % ("name", "theta", "sigma", "rho", "rho_old", "tier",
                                                         "move", "tier_old", "s/s_old"), flush=True)
    for k, nm in enumerate(KF.NAMES):
        print("%-9s %+13.6e %11.4e %8.3f %8.3f  %-8s  %+8.3f %-8s %8.3f"
              % (nm, th[k], sig[k], rho[k], rho_old[k], tier(rho[k]), move[k], tier(rho_old[k]), sig[k] / old_sig[k]),
              flush=True)
    out = {"names": list(KF.NAMES), "prior_copies": 1, "tol": TOL,
           "chi2_pass1": o["chi2_1"], "chi2_pass2": o["chi2_2"], "nrow": o["nrow"], "ndf": o["ndf"],
           "iters": o["iters"], "last_move": o["last_move"],
           "theta_pass1": o["x1"][:12].tolist(), "theta": th.tolist(), "sigma": o["sigma"].tolist(),
           "sigma_pass1": o["sigma_1"].tolist(), "cov": o["cov"].tolist(),
           "par": o["x2"].tolist(), "par_pass1": o["x1"].tolist(), "par_start": x0.tolist(),
           "rho": rho.tolist(), "tier": [tier(r) for r in rho],
           "vs_two_copies": {"move_over_old_sigma": move.tolist(), "sigma_ratio": (sig / old_sig).tolist(),
                             "rho_old": rho_old.tolist(), "tier_old": [tier(r) for r in rho_old],
                             "dchi2_pass2": o["chi2_2"] - kb["chi2_pass2"]},
           "known_answers": {"K0_dchi2": k0, "K1_dchi2": [o["chi2_1"] - ref["chi2"][0], o["chi2_2"] - ref["chi2"][1]],
                             "K2_max_dtheta_sigma": float(np.abs(dth).max()),
                             "K2_max_dsigma_rel": float(np.abs(dsg).max()), "K3": k3},
           "refrozen_check": {"chi2_pass2": orf["chi2_2"], "move_over_sigma": c1.tolist(),
                              "sigma_ratio": (orf["sigma"][:12] / sig).tolist(), "theta": orf["x2"][:12].tolist()},
           "sd_frozen_mean": {r: [float(np.mean(v)) for v in o["sd"][r]] for r in RES},
           "hist_pass1": o["hist"][0], "hist_pass2": o["hist"][1],
           "note": "prior rows once (Z block only); two-pass metric; window whiteners frozen at kjoint.json's "
                   "solution, as kbase does; errors from the Jacobian at the pass-two solution"}
    json.dump(out, open(os.path.join(HERE, "kbase1.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kbase1.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
