# -*- coding: utf-8 -*-
"""The trajectory of bg_joint.py's whitening-refresh Gauss-Newton on one K8 toy, for the record.

Writes drift_trace.json: per resonance, per iteration, chi2 and (a, s), for the plain scheme (damping 1) and for
the inner-outer scheme (converge at frozen whitening, then refresh it).  plot_drift.py draws it.
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))

import bg_joint as BJ


def jac(par, steps, rs, res, data, N_m0, Cfix):
    r0 = BJ.residuals(par, rs, res, data, "B", N_m0, Cfix)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        h = steps[j]
        pp, pm = par.copy(), par.copy()
        pp[j] += h
        pm[j] -= h
        J[:, j] = (BJ.residuals(pp, rs, res, data, "B", N_m0, Cfix)
                   - BJ.residuals(pm, rs, res, data, "B", N_m0, Cfix)) / (2.0 * h)
    return J, r0


def plain(par, steps, rs, res, data, N_m0, iters=120):
    par = np.array(par, float)
    tr = []
    for it in range(iters):
        Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
        J, r0 = jac(par, steps, rs, res, data, N_m0, Cfix)
        A = J.T @ J
        d = np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, -(J.T @ r0))
        par = par + d
        tr.append((it + 1, float(r0 @ r0), float(par[0]), float(par[1])))
    return tr


def inner(par, steps, rs, res, data, N_m0, Cfix, iters=40, tol=1e-9):
    par = np.array(par, float)
    for _ in range(iters):
        J, r0 = jac(par, steps, rs, res, data, N_m0, Cfix)
        A = J.T @ J
        d = np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, -(J.T @ r0))
        par = par + d
        if np.max(np.abs(d)) < tol:
            break
    return par, float(r0 @ r0)


def outer(par, steps, rs, res, data, N_m0, rounds=30):
    par = np.array(par, float)
    tr = []
    for r in range(rounds):
        Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
        par, chi2 = inner(par, steps, rs, res, data, N_m0, Cfix)
        tr.append((r + 1, float(chi2), float(par[0]), float(par[1])))
    return tr


def main():
    rng = np.random.default_rng(20261201)
    recs_all = BJ.load()
    out = {"seed": 20261201, "note": "one toy per resonance, the same as ka1_regress.py", "cells": {}}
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
        steps = np.array(steps)
        out["cells"][res] = {"truth": {"a": BJ.A_TRUE[res], "s": BJ.S_TRUE[res]},
                             "plain": plain(par0, steps, rs, res, data, N_m0, 120),
                             "outer": outer(par0, steps, rs, res, data, N_m0, 30)}
        print(res, "plain last", out["cells"][res]["plain"][-1], "outer last", out["cells"][res]["outer"][-1])
    json.dump(out, open(os.path.join(HERE, "drift_trace.json"), "w"), indent=1)
    print("written drift_trace.json")


main()
