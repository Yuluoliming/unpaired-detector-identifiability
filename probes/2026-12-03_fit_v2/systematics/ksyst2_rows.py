# -*- coding: utf-8 -*-
"""Systematic table, fit version 2: the rows that are pure refits inside the joint likelihood.  Probe, sandbox.

Written BEFORE the run (2026-12-03).  Machinery: engine.py (fitv2's freeze + two passes, repeated to the fixed point,
tol 2e-4 sigma; the data are varied after the freeze, so the charge-variance table is the baseline's).  Start of every
refit: the converged baseline; reference = that converged refit (a fixed point).  Entry = |theta_var - theta_ref| / sigma,
sigma = kbase2.json's statistical error.  A pair row (+ and -) has entry = half the spread |theta+ - theta-| / 2 / sigma.
Each row is moved in one resonance at a time (Z, J/psi); the joint entry is the quadrature of the two.

Rows and the size moved (measured / assumed):
  yield     sigma_delta 5 per cent and free (1e6) against the design 20 (Z) / 30 (J) per cent; the pair is the
            5 per cent and the free fit (assumed: the old row's bracket)
  tail      tail row's centre moved by +-1 row sigma = +-TAIL_SIGMA (0.20) N_m0 (assumed 0.20, rounded from the
            measured t = N_c/N_m = 0.99-1.30).  The old row (ksyst_bg.py) instead ADDED +-0.2 N_m pairs of signal to
            the window; same size, different place; that version is run too (tail_legacy, reported, not in the sum).
  bg_stat   +-sB pairs of background added to the window (sB of b_for_weights.json, K1b factor applied: measured)
  bg_method J/psi: +-8 per cent of B (assumed: half of the measured 7-23 per cent gap, as the old row); Z: no measured
            size, so +-1 per cent of B is run and reported as a lever per 1 per cent, not as an entry
  eps_truth data window mean moved by +-3 MeV x (d mean/d eps_g0 + d mean/d eps_g1) (assumed 3 MeV: the prior's width)
  eps_prior diagnostic (not an entry): prior width 1 MeV and 30 MeV (x10) against 3 MeV
  low_tail  carried lever, not an entry: data window mean +-Delta_c (kwin_tail.json, measured against the OLD J/psi
            model; needs a core-window kernel pass on the new table to be a row)

Known answers:
  KA  a refit started at kbase2.json's par reproduces chi2 567.5337 to 0.01 and every theta to 2e-3 sigma.
  KB  every variation at zero amplitude (same code path) reproduces the reference: every theta to 1e-5 sigma, chi2 1e-4.
  KC  bg_stat, eps_truth, bg_method, tail in both directions: antisymmetry measured per parameter as
      |theta+ + theta- - 2 theta_ref| / (|theta+ - theta-|/2 + 0.1 sigma); stated tolerance 0.3, asymmetry reported.
Predictions (probability):
  P1 (0.8) J/psi bg_method +-8 per cent moves kappa_g0 by more than 2 sigma (old per-resonance entry 2.89).
  P2 (0.7) eps_truth (3 MeV) on J/psi: the largest entry is an a (a_g0 or a_g1) and above 3 sigma (no floor now).
  P3 (0.8) all yield entries below 0.1 sigma.
  P4 (0.6) all tail (centre) entries below 0.5 sigma.
  P5 (0.7) KC passes (ratio < 0.3) for every parameter with a joint entry above 0.2 sigma in bg_stat and eps_truth.
  P6 (0.6) Z bg_method lever per 1 per cent of B is below 0.3 sigma for every parameter.
  P7 (0.6) freeing eps's prior (30 MeV) grows sigma(a_g0) by more than 30 per cent.
  P8 (0.7) at least one parameter changes tier statistical-only -> total once these rows are added.
usage: python -B ksyst2_rows.py -> ksyst2_rows.json
"""
import json
import os
import sys
import time

import numpy as np

import engine as E

HERE = E.HERE
KF = E.KF
NAMES = E.NAMES
SIG = E.SIG
DESIGN = dict(E.SIG_DELTA0)


def ent(a, b=None, ref=None):
    return (np.abs(a - b) / 2.0 / SIG) if b is not None else (np.abs(a - ref) / SIG)


def main():
    t0 = time.time()
    ctx = E.F.new_context()
    x0 = np.array(E.KBASE["par"], float)
    ref = E.fit_conv(x0, ctx, tol=1e-5)
    th0 = ref["theta"]
    ka = {"chi2": ref["chi2"], "dchi2_vs_567.5337": ref["chi2"] - 567.5337, "max_dtheta_sigma_vs_kbase2": float(np.max(np.abs(th0 - np.array(E.KBASE["theta"])) / SIG)),
          "pass": bool(abs(ref["chi2"] - 567.5337) < 0.01 and np.max(np.abs(th0 - np.array(E.KBASE["theta"])) / SIG) < 2e-3)}
    print("KA", ka, "cycles", ref["nfreeze"], flush=True)
    xr = ref["par"]
    runs = {}

    def go(tag, **kw):
        o = E.fit_conv(xr, ctx, **kw)
        runs[tag] = {"theta": o["theta"].tolist(), "sigma": o["sigma"].tolist(), "chi2": o["chi2"], "nfreeze": o["nfreeze"],
                     "converged": o["converged"], "shift_sigma": ((o["theta"] - th0) / SIG).tolist()}
        print("%-22s chi2 %8.3f cycles %2d conv %s | max|shift| %.3f (%s)" % (
            tag, o["chi2"], o["nfreeze"], o["converged"], np.max(np.abs((o["theta"] - th0) / SIG)),
            NAMES[int(np.argmax(np.abs(o["theta"] - th0)))]), flush=True)
        return o

    # KB: zero amplitude through each code path
    kb = {}
    for tag, kw in (("bg_stat_J", dict(modify=E.mod_background("J", sB_mult=1.0, amp=0.0))),
                    ("bg_method_Z", dict(modify=E.mod_background("Z", frac_of_B=0.01, amp=0.0))),
                    ("eps_truth_J", dict(modify=E.mod_eps_truth("J", amp=0.0))),
                    ("tail_J", dict(tail={"J": 0.0})), ("yield_Z", dict(sig_delta=dict(DESIGN))),
                    ("eps_prior", dict(prior=E.PRIOR))):
        o = E.fit_conv(xr, ctx, **kw)
        kb[tag] = {"max_dtheta_sigma": float(np.max(np.abs(o["theta"] - th0) / SIG)), "dchi2": o["chi2"] - ref["chi2"]}
    kb["pass"] = bool(all(v["max_dtheta_sigma"] < 1e-5 and abs(v["dchi2"]) < 1e-4 for v in kb.values() if isinstance(v, dict)))
    print("KB", kb, flush=True)

    for res in ("Z", "J"):
        go("yield5_" + res, sig_delta={res: 0.05})
        go("yieldfree_" + res, sig_delta={res: 1e6})
        go("tail+_" + res, tail={res: +1.0})
        go("tail-_" + res, tail={res: -1.0})
        go("bgstat+_" + res, modify=E.mod_background(res, sB_mult=1.0, amp=+1.0))
        go("bgstat-_" + res, modify=E.mod_background(res, sB_mult=1.0, amp=-1.0))
        f = 0.08 if res == "J" else 0.01
        go("bgmeth+_" + res, modify=E.mod_background(res, frac_of_B=f, amp=+1.0))
        go("bgmeth-_" + res, modify=E.mod_background(res, frac_of_B=f, amp=-1.0))
        go("epstruth+_" + res, modify=E.mod_eps_truth(res, +1.0))
        go("epstruth-_" + res, modify=E.mod_eps_truth(res, -1.0))
    # legacy tail (pairs of signal added to the window)
    for res in ("Z", "J"):
        for sgn, nm in ((+1.0, "+"), (-1.0, "-")):
            def mod(ctx_, x, res=res, sgn=sgn):
                per, mean, var, chg = E._model_at(ctx_, x, res)
                for c in KF.CELLS[res]:
                    ctx_[res]["data"][c] = E.pooled(ctx_[res]["data"][c], sgn * KF.L.TAIL_SIGMA * float(per[c][0]),
                                                    mean[c], var[c], chg[c])
            go("taillegacy%s_%s" % (nm, res), modify=mod)
    # eps prior diagnostics
    for nm, w in (("tight1MeV", 0.001), ("free30MeV", 0.03)):
        p = E.PRIOR.copy()
        p[5] = p[11] = w
        o = go("epsprior_" + nm, prior=p)
        runs["epsprior_" + nm]["sigma_ratio"] = (o["sigma"] / SIG).tolist()
    # low-tail lever (carried Delta_c, J/psi)
    kt = json.load(open(os.path.join(E.V2, "..", "2026-11-29_fit_library", "kwin_tail.json"), encoding="utf-8"))["delta_MeV"]
    for sgn, nm in ((+1.0, "+"), (-1.0, "-")):
        def mod(ctx_, x, sgn=sgn):
            for c in KF.CELLS["J"]:
                d = ctx_["J"]["data"][c]
                ctx_["J"]["data"][c] = {"n_tot": d["n_tot"], "mom": np.array([d["mom"][0] + sgn * kt[str(c)] * 1e-3, d["mom"][1], d["mom"][2]]), "dc": d.get("dc")}
        go("lowtail%s_J" % nm, modify=mod)

    # entries
    S = lambda k: np.array(runs[k]["shift_sigma"])
    rows = {}
    for res in ("Z", "J"):
        rows.setdefault("yield", {})[res] = (np.abs(S("yield5_" + res) - S("yieldfree_" + res)) / 2).tolist()
        rows.setdefault("tail", {})[res] = (np.abs(S("tail+_" + res) - S("tail-_" + res)) / 2).tolist()
        rows.setdefault("tail_legacy", {})[res] = (np.abs(S("taillegacy+_" + res) - S("taillegacy-_" + res)) / 2).tolist()
        rows.setdefault("bg_stat", {})[res] = (np.abs(S("bgstat+_" + res) - S("bgstat-_" + res)) / 2).tolist()
        rows.setdefault("bg_method", {})[res] = (np.abs(S("bgmeth+_" + res) - S("bgmeth-_" + res)) / 2).tolist()
        rows.setdefault("eps_truth", {})[res] = (np.abs(S("epstruth+_" + res) - S("epstruth-_" + res)) / 2).tolist()
    rows["low_tail_lever"] = {"J": (np.abs(S("lowtail+_J") - S("lowtail-_J")) / 2).tolist(), "Z": [0.0] * 12}
    # KC antisymmetry
    kc = {}
    for nm, a, b in (("bg_stat", "bgstat", None), ("bg_method", "bgmeth", None), ("eps_truth", "epstruth", None), ("tail", "tail", None)):
        for res in ("Z", "J"):
            p, m = S("%s+_%s" % (a, res)), S("%s-_%s" % (a, res))
            ratio = np.abs(p + m) / (np.abs(p - m) / 2 + 0.1)
            kc["%s_%s" % (nm, res)] = ratio.tolist()
    print("KC max ratio", {k: round(max(v), 3) for k, v in kc.items()}, flush=True)
    out = {"label": "probe, sandbox; fit version 2 systematic rows (pure refits)", "names": NAMES, "sigma": SIG.tolist(),
           "ref_theta": th0.tolist(), "ref_chi2": ref["chi2"], "ref_cycles": ref["nfreeze"], "KA": ka, "KB": kb,
           "KC_ratio": kc, "runs": runs, "rows_entry_sigma": rows, "eps_prior_diag": {
               k: {"shift_sigma": runs["epsprior_" + k]["shift_sigma"], "sigma_ratio": runs["epsprior_" + k]["sigma_ratio"]} for k in ("tight1MeV", "free30MeV")},
           "tail_delta_MeV_carried": kt, "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "ksyst2_rows.json"), "w", encoding="utf-8"), indent=1)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
