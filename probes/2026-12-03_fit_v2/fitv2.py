# -*- coding: utf-8 -*-
"""The data-stage joint fit, version 2 (the baseline adopted on 2026-12-03, Ziqing: "定为新基线").

One place to import the likelihood from.  It is the fit library of probes/2026-11-29_fit_library (kfit, kbase,
kbase1: prior once, two passes, tolerance 1e-4) with these changes, each made by wrapping, no file edited:

  J/psi model   table with the trigger steps cut after the kernel and the correction layer, weights W1
                (probes/2026-12-03_jpsi_table_cut_after_kernel/jtc_table.json)
  Z model       table on the pool weighted by A x T x U (probes/2026-12-03_z_table_weighted)
  mean rows     no floor
  charge rows   variance of the charge statistic measured in the data's window (kcharge.py)
  control rows  the template's count noise times its own dispersion rho_c = max(1, kctrl3.dispersion)
  window rows   plus the model's sampling error and derivative-table noise (both resonances) and the J/psi
                weight choice W2 - W1 (deviation D3)

API
  new_context()            a context with every switch of version 2 on
  freeze(ctx, x)           measure the charge variances and build the model terms at x, freeze the whiteners
  fit(x0)                  freeze, two passes, repeat until theta stops moving (1e-3 sigma); -> (dict, ctx)
  residuals(x, ctx)        the residual vector with ctx's frozen whiteners and control denominators
  jacobian(x, ctx)         central differences, as kbase.jac_of
  blocks(ctx)              {block name: row indices}, number of rows
The switches are module globals of the wrapped libraries: use one context at a time, and do not import the
older driver scripts' run() functions next to this module (they switch things off when they return).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_rebuild"))
import rebuild2 as R  # noqa: E402

MC, JR, CB, KC, K1, KB, KF, RES = R.MC, R.JR, R.CB, R.KC, R.K1, R.KB, R.KF, R.RES
PRIOR = np.array(KF.PRIOR, float)
NAMES = list(KF.NAMES)
TOL = K1.TOL


def _switch_on():
    os.environ["KF_J_MODEL"] = JR.TABLE
    R.ZSW["weighted"] = True
    for r in RES:
        KF.MEAN_FLOOR[r] = 0.0
    MC.SW["rho"] = True


def new_context():
    _switch_on()
    ctx = K1.context(prior_once=True)
    for res in RES:
        for k in range(len(KF.CELLS[res])):
            rec = ctx[res]["recs"][k]
            MC.RHO[id(rec)] = max(1.0, MC.dispersion(rec))
    return ctx


def freeze(ctx, x):
    _switch_on()
    KC.MODE["on"] = False
    MC.SW["model"] = False
    KC.measured(ctx, x)                      # fills kcharge's table for this context's cells
    KC.MODE["on"] = True
    for k, c in enumerate(KF.CELLS[RES[1]]):
        MC.MTAB[id(ctx[RES[1]]["recs"][k])] = MC.model_cov(c, x[:12], ("sampling", "derivative", "weight"))
    for k, c in enumerate(KF.CELLS[RES[0]]):
        MC.MTAB[id(ctx[RES[0]]["recs"][k])] = R.z_cov(c, x[:12])
    MC.SW["model"] = True
    KB.refreeze(x, ctx)


def residuals(x, ctx):
    return KB.r_of(x, ctx)


def jacobian(x, ctx):
    return KB.jac_of(x, ctx)


def blocks(ctx):
    return CB.blocks(ctx)


def fit(x0, n_freeze=None, ctx=None, tol=TOL, tol_freeze=1e-3, max_freeze=12):
    """Freeze at the current point, two passes, and repeat.

    n_freeze = None (the baseline's rule, 2026-12-03): repeat until no theta moves by more than tol_freeze of
    its error between two cycles.  The cycle converges geometrically (each cycle moves about 0.22 of the
    previous one: 0.38, 0.10, 0.022, 0.0047, 0.0010, 0.0002 sigma from kjoint.json's solution), so the fixed
    point does not depend on the start.  n_freeze = k: exactly k cycles (k = 2 is rebuild2.py's V8, which is
    0.1 sigma short of the fixed point).
    """
    ctx = new_context() if ctx is None else ctx
    x = np.array(x0, float)
    o, moves = None, []
    for i in range(max_freeze if n_freeze is None else n_freeze):
        freeze(ctx, x)
        o = K1.two_pass(x, ctx, tol=tol)
        moves.append(float(np.max(np.abs(o["x2"][:12] - x[:12]) / np.asarray(o["sigma"], float)[:12])))
        x = o["x2"]
        if n_freeze is None and moves[-1] < tol_freeze:
            break
    r = residuals(x, ctx)
    b, n = blocks(ctx)
    out = {"par": x, "theta": x[:12], "sigma": np.asarray(o["sigma"], float), "cov": np.asarray(o["cov"], float),
           "chi2": float(r @ r), "nrow": int(n), "ndf": int(n - x.size), "iters": o["iters"], "r": r,
           "blocks": {k: [float(r[v] @ r[v]), len(v)] for k, v in b.items()}, "rows": b,
           "freeze_cycles": len(moves), "freeze_moves": moves}
    return out, ctx
