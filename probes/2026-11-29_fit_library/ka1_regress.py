# -*- coding: utf-8 -*-
"""KA-L0: the library against bg_joint.py's mode B.

Three checks on the same toy, per resonance:
  (a) identity of the likelihood: at the reference fit's parameters, my residual vector equals bg_joint's row for
      row (relative to 1e-9 of each vector's scale);
  (b) warm start: my fit started from the reference's minimum must stay there -- the relative shift in (a, s) and
      in the covariance block below 1e-6;
  (c) cold start from (a, s) = (0, 1) and the truth's cell parameters, my own two passes: reported, not judged --
      the two codes take different step sequences, and the whitening is frozen per iteration, so the converged
      point can differ at the order the frozen-whitening iteration allows (party of the design, not an error).

Lines, written before the run: (a) below 1e-9, (b) below 1e-6, (c) reported.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))

import bg_joint as BJ
import fitlib as FL

TOL_ROWS = 1e-9
TOL_WARM = 1e-6


def map_par(par_ref, rs):
    """bg_joint's (N_m, N_c, k0, k1) per cell -> the library's (N_mw, N_c, k0, k1)."""
    out = [float(par_ref[0]), float(par_ref[1])]
    for k, r in enumerate(rs):
        N_m, N_c, k0, k1 = par_ref[2 + 4 * k: 2 + 4 * k + 4]
        out += [float(r["fw"].sum()) * float(N_m), float(N_c), float(k0), float(k1)]
    return np.array(out)


def main():
    rng = np.random.default_rng(20261201)
    recs_all = BJ.load()
    out = {"tol_rows": TOL_ROWS, "tol_warm": TOL_WARM, "cells": {},
           "note": "library with free yield against bg_joint.py mode B on the same toy"}
    ok = True
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                       BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
        par0 = [0.0, 1.0]
        steps = [1e-5, 1e-5]
        for t in truth:
            par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
            steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
        par, Cov, chi2, ndf = BJ.fit_joint(par0, rs, res, data, "B", N_m0, np.array(steps))
        st2 = np.array(steps)
        st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
        par, Cov, chi2, ndf = BJ.fit_joint(par, rs, res, data, "B", N_m0, st2)

        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0,
                "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data, backend, spec)

        # (a) the same likelihood at the same point
        Cfix_ref = BJ.whiteners(par, rs, res, data, "B", N_m0)
        r_ref = BJ.residuals(par, rs, res, data, "B", N_m0, Cfix_ref)
        mpar = map_par(par, rs)
        r_lib = fit.residuals(mpar, fit.whiteners(mpar))
        rel_rows = float(np.max(np.abs(r_ref - r_lib)) / max(np.max(np.abs(r_ref)), 1e-30))

        # (b) warm start from the reference minimum
        fw = fit.fit(mpar, st2 if False else np.array(steps))
        fw = fit.fit(fw["par"], st2)
        rel_aw = abs(fw["par"][0] - par[0]) / max(abs(par[0]), 1e-12)
        rel_sw = abs(fw["par"][1] - par[1]) / max(abs(par[1]), 1e-12)
        sc = np.maximum(np.abs(np.diag(Cov)[:2]), 1e-30)
        cov_w = float(np.max(np.abs(fw["cov"][:2, :2] - Cov[:2, :2]) / np.sqrt(sc[:, None] * sc[None, :])))

        # (c) cold start, my own two passes
        my0 = [0.0, 1.0]
        mysteps = [1e-5, 1e-5]
        for r, t in zip(rs, truth):
            N_mw = float(r["fw"].sum()) * t["N_m"]
            my0 += [N_mw, t["N_c"], t["k0"], t["k1"]]
            mysteps += [max(N_mw * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
        fc = fit.fit(my0, mysteps)
        stm = list(mysteps)
        stm[0] = max(1e-3 * np.sqrt(abs(fc["cov"][0, 0])), 1e-9)
        stm[1] = max(1e-3 * np.sqrt(abs(fc["cov"][1, 1])), 1e-9)
        fc = fit.fit(fc["par"], np.array(stm))
        cell = {"ref_a": float(par[0]), "ref_s": float(par[1]), "ref_chi2": float(chi2), "ndf_ref": int(ndf),
                "rows_rel": rel_rows,
                "warm_rel_a": float(rel_aw), "warm_rel_s": float(rel_sw), "warm_cov_scaled": float(cov_w),
                "warm_chi2": float(fw["chi2"]),
                "cold_a": float(fc["par"][0]), "cold_s": float(fc["par"][1]),
                "cold_rel_a": float(abs(fc["par"][0] - par[0]) / max(abs(par[0]), 1e-12)),
                "cold_rel_s": float(abs(fc["par"][1] - par[1]) / max(abs(par[1]), 1e-12)),
                "cold_chi2": float(fc["chi2"]), "ndf_lib": int(fc["ndf"])}
        out["cells"][res] = cell
        print(res, cell)
        if not (rel_rows < TOL_ROWS and rel_aw < TOL_WARM and rel_sw < TOL_WARM and cov_w < TOL_WARM):
            ok = False
    out["ok"] = bool(ok)
    print("ok" if ok else "DISAGREEMENT", "rows", TOL_ROWS, "warm", TOL_WARM)
    import json
    json.dump(out, open(os.path.join(HERE, "ka1_regress.json"), "w"), indent=1)
    print("written ka1_regress.json")


main()
