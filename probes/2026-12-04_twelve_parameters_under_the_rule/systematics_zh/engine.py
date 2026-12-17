# -*- coding: utf-8 -*-
"""Engine for the version-2 systematic table: refits inside fitv2's joint likelihood.  Probe, sandbox.

No file outside this directory is written or edited.  fitv2's own fit() is not used, because it cannot (a) vary the
data after the charge variance has been measured (KC.measured looks the window up in cache.npz by the data's own
count, so a varied count would break it), nor (b) iterate the whitener freeze to its fixed point.  The loop here is
fitv2.fit's loop with those two differences:

    repeat:  restore the baseline data; F.freeze(ctx, x)   (measures the charge variances, builds the model terms,
                                                            freezes the whiteners, exactly as fitv2.freeze)
             apply the variation to the data (after the freeze, so the frozen tables are the baseline's)
             K1.two_pass(x, ctx)  (Neyman pass, then pass with the control denominators frozen)
    until the largest step of the twelve is below TOL sigma (baseline sigma).

Why a fixed point: kbase2.json is the second iterate of the freeze iteration, not its fixed point (the iteration
converges to chi2 567.535, 0.0775 sigma from kbase2's twelve).  Entries are differences of two fixed points.
"""
import copy
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)                           # probes/2026-12-04_twelve_parameters_under_the_rule
V2 = V4                                              # kept name: where kbase json and the fit module live
sys.path.insert(0, V4)
import fitv4 as F  # noqa: E402
KBASE = F.configure_from(os.path.join(V4, "kbase4_Vzh.json"))   # must precede every use of the library

KF, KB, KC, K1, MC, RES = F.KF, F.KB, F.KC, F.K1, F.MC, F.RES
L = KF.L
NAMES = list(F.NAMES)
SIG = np.array(KBASE["sigma"][:12], float)           # the statistical error every entry is quoted in
PRIOR = np.array(KF.PRIOR, float).copy()
SIG_DELTA0 = dict(KF.SIG_DELTA)
_BWF = json.load(open(os.path.join(V4, "..", "2026-11-29_background_layer", "b_for_weights.json"),
                      encoding="utf-8"))["cells"]
_LAY = json.load(open(os.path.join(KBASE["configuration"]["layer"], "bg_fitlayer.json"), encoding="utf-8"))
# Z: b_for_weights.json as on 2026-12-03.  J/psi: B and sB of the configured layer's own fit; sB times the per-cell
# K1b factor of b_for_weights.json (its sB / its sB_unscaled), as the J/psi sB of 2026-12-03 carried it.
BW = {"Z": _BWF["Z"], "J": {}}
for _c, _v in _LAY["J"].items():
    _f = _BWF["J"][_c]["sB"] / _BWF["J"][_c]["sB_unscaled"]
    BW["J"][_c] = {"B": _v["fit"]["B"], "sB": _v["fit"]["sB"] * _f, "sB_layer_unscaled": _v["fit"]["sB"], "k1b_factor": _f}
TAILSHIFT = {"Z": 0.0, "J": 0.0}                     # tail row's centre moved by this many row-sigmas
_RES_ORIG = KF.residuals


def _residuals(par, res, recs, data, *a, **k):
    out = _RES_ORIG(par, res, recs, data, *a, **k)
    s = TAILSHIFT[res]
    if s:
        out = np.array(out, float)
        pos = 0
        for rec in recs:
            nb = len(rec["xc"])
            out[pos + nb + 4] -= s                   # (N_c - N_m - s*sig)/sig
            pos += nb + 5
    return out


KF.residuals = _residuals


def snap(ctx):
    return {r: {c: {"n_tot": float(d["n_tot"]), "mom": np.array(d["mom"], float).copy(), "dc": d.get("dc")}
                for c, d in ctx[r]["data"].items()} for r in RES}


def restore(ctx, s):
    for r in RES:
        ctx[r]["data"] = {c: {"n_tot": d["n_tot"], "mom": d["mom"].copy(), "dc": d.get("dc")} for c, d in s[r].items()}


def pooled(d, n_add, bm, vb, qb):
    """Add n_add pairs (mean bm, variance vb about it, mean charge qb) to a cell's window numbers.  Linear in
    n_add, so n_add = 0 is the identity and +n / -n are exact opposites."""
    if n_add == 0.0:
        return d
    n, m, v, q = float(d["n_tot"]), float(d["mom"][0]), float(d["mom"][1]), float(d["mom"][2])
    n2 = n + n_add
    s1 = n * m + n_add * bm
    ss = (n - 1.0) * v + n * m * m + n_add * (vb + bm * bm)
    mean2 = s1 / n2
    var2 = (ss - n2 * mean2 * mean2) / (n2 - 1.0)
    q2 = (n * q + n_add * qb) / n2
    return {"n_tot": n2, "mom": np.array([mean2, var2, q2]), "dc": d.get("dc")}


def _model_at(ctx, x, res):
    b = ctx[res]
    theta, Lr, per = KF.unpack(KB.block_par(x, res), res)
    fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
    return per, mean, var, chg


def mod_background(res, frac_of_B=None, sB_mult=None, amp=1.0):
    """Add amp * (frac * B  or  sB_mult * sB) background pairs per cell of one resonance (background moments)."""
    def f(ctx, x):
        per, mean, var, chg = _model_at(ctx, x, res)
        for k, c in enumerate(KF.CELLS[res]):
            rec = ctx[res]["recs"][k]
            N_m, N_c, k0, k1 = per[c]
            p = L.predict(rec, 0.0, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
            B, sB = float(BW[res][str(c)]["B"]), float(BW[res][str(c)]["sB"])
            n_add = amp * (frac_of_B * B if frac_of_B is not None else sB_mult * sB)
            ctx[res]["data"][c] = pooled(ctx[res]["data"][c], n_add, p["mean"], p["var"], p["charge"])
    return f


def mod_eps_truth(res, amp=1.0, mev=3.0):
    """Shift the data's window mean by amp * (d mean/d eps_g0 + d mean/d eps_g1) * 3 MeV (the old row's rule)."""
    def f(ctx, x):
        b = ctx[res]
        for c in KF.CELLS[res]:
            sh = amp * (b["der"][c][5]["mean"] + b["der"][c][11]["mean"]) * (mev * 1e-3)
            d = b["data"][c]
            b["data"][c] = {"n_tot": d["n_tot"], "mom": np.array([d["mom"][0] + sh, d["mom"][1], d["mom"][2]]),
                            "dc": d.get("dc")}
    return f


def fit_conv(x0, ctx, modify=None, max_freeze=14, tol=2e-4, sig_delta=None, prior=None, tail=None, quiet=True):
    """The converged fit (see module docstring).  sig_delta {res: width}, prior (12-array), tail {res: row-sigmas}
    are applied for the duration of the call and restored."""
    s0 = snap(ctx)
    old = (dict(KF.SIG_DELTA), KF.PRIOR.copy(), dict(TAILSHIFT))
    try:
        if sig_delta:
            KF.SIG_DELTA.update(sig_delta)
        if prior is not None:
            KF.PRIOR = np.array(prior, float)
        if tail:
            TAILSHIFT.update(tail)
        x = np.array(x0, float)
        steps = []
        o = None
        for i in range(max_freeze):
            restore(ctx, s0)
            F.freeze(ctx, x)
            if modify:
                modify(ctx, x)
            o = K1.two_pass(x, ctx)
            st = float(np.max(np.abs(o["x2"][:12] - x[:12]) / SIG))
            steps.append(st)
            x = o["x2"]
            if st < tol:
                break
        r = F.residuals(x, ctx)
        b, n = F.blocks(ctx)
        out = {"par": x, "theta": x[:12].copy(), "sigma": np.asarray(o["sigma"], float)[:12].copy(),
               "chi2": float(r @ r), "nrow": int(n), "ndf": int(n - x.size), "nfreeze": len(steps),
               "steps": steps, "r": r, "rows": b, "converged": bool(steps[-1] < tol),
               "gn_iters": [int(v) for v in o["iters"]], "gn_last_move": [float(v) for v in o["last_move"]]}
        return out
    finally:
        KF.SIG_DELTA.clear()
        KF.SIG_DELTA.update(old[0])
        KF.PRIOR = old[1]
        TAILSHIFT.update(old[2])
        restore(ctx, s0)
