# -*- coding: utf-8 -*-
"""Would a wider control region shrink the background-shape (k2) systematic?

ksyst_k2.json measures what a quadratic background does to the twelve parameters when the linear shape
is fitted to the adopted control bands: J/psi a_g0 +1.20, kappa_g1 -1.10; Z kappa_g1 +0.63.  The note
records as an open question whether that shift is an artefact of the bands' width -- a wider region has
a longer lever arm on k2 and more bins, so a curvature fitted only by the near-window bins would be
pinned better and the window's background would move less.

This script repeats the measurement with the control mask widened, everything else fixed: same cache,
same edges (the x normalisation must not move), same model, same whitening protocol, same window.  For
each band set it refits the LINEAR model to convergence on that band's own data, then the quadratic one
from that solution, and reports the shift in units of the band's own solution-frozen sigma.

Band sets (masses in GeV; the window is 81-101 for Z and 2.95-3.25 for J/psi and is untouched):
  Z  adopted 60-76, 106-120 (30 control bins per cell)
      wide1   60-79, 103-120 (36)      wide2   60-80.4, 101.4-120 (39)
  J  adopted 2.70-2.90, 3.30-3.50 (40 bins)
      wide1   2.62-2.92, 3.28-3.52 (54)   wide2  2.61-2.94, 3.26-3.54 (61)

Predictions, written before running.
  C1  the adopted band reproduces ksyst_k2.json's shifts to within 0.05 sigma in all twelve parameters
      (both resonances) -- the refit-then-quadratic protocol is the same measurement.
  P1  the median per-cell sigma(k2) with wide2 is at least 20 percent below the adopted band, both
      resonances (more rows and a longer lever arm).
  P2  the largest |shift| over the twelve is SMALLEST with wide2, in both resonances, and stays above
      0.5 sigma (the row would shrink but not disappear).
  P3  the Z kappa_g1 shift changes by less than 0.5 sigma between wide1 and wide2 (the answer stops
      depending on the band once the band is wide).

usage: python -B kwide.py [Z|J|both]   (writes kwide.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL
import bg_fitlayer as F
import bg_like as L_BG
import bg_joint as J8
import kfit as KF
import kfit_k2 as K2

BASELINE = {"Z": "data_fit_floor_Z.json", "J": "data_fit_floor_J_jpg2full.json"}
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "sd2")
BANDS = {
    "Z": [("adopted", ((60.0, 76.0), (106.0, 120.0))),
          ("wide1", ((60.0, 79.0), (103.0, 120.0))),
          ("wide2", ((60.0, 80.4), (101.4, 120.0)))],
    "J": [("adopted", ((2.70, 2.90), (3.30, 3.50))),
          ("wide1", ((2.62, 2.92), (3.28, 3.52))),
          ("wide2", ((2.61, 2.94), (3.26, 3.54)))],
}


def rebuild(res, bands):
    """The layer arrays for one control mask, from the cache; the layer fit is rerun on those bins."""
    BL.SETUP[res]["ctrl"] = bands
    z = np.load(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz"))
    _, arrs = F.layer(z, res)
    recs = []
    for cell in BL.SETUP[res]["cells"]:
        rec = {k: arrs["%s_%d_%s" % (res, cell, k)] for k in KEYS}
        s = F.fit(rec, N_m0=float(rec["dw"].sum()) * 0.9)
        s = F.fit(rec, N_m0=float(s["u"][0]))
        rec["ck"] = s["Ck_cond"]
        rec["cell"] = cell
        rec["fit"] = {"u": s["u"], "N_m": float(s["u"][0]), "N_c": float(s["u"][1]),
                      "chi2": s["chi2"], "ndf": s["ndf"], "B": s["B"], "sB": s["sB"]}
        recs.append(rec)
    return recs


def pieces(res, recs):
    if res == "J":
        os.environ["KF_J_MODEL"] = os.path.join(HERE, "ktheta_v5_J_jpg2full_full.json")
    KF.MEAN_FLOOR[res] = KF.MEAN_FLOOR_MEASURED[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return base, der, S, data, N_m0


def expand5(par, res):
    par5 = np.zeros(12 + 5 * len(KF.CELLS[res]))
    par5[:12] = par[:12]
    i4, i5 = 12, 12
    for _ in KF.CELLS[res]:
        par5[i5:i5 + 4] = par[i4:i4 + 4]
        i4, i5 = i4 + 4, i5 + 5
    return par5


def one(res, tag, bands):
    recs = rebuild(res, bands)
    base, der, S, data, N_m0 = pieces(res, recs)
    old = json.load(open(os.path.join(HERE, BASELINE[res]), encoding="utf-8"))
    par0 = np.array(old["par"], float)
    sig_store = np.array(old["sigma_sol"], float)[:12]
    o = KF.fit(par0.copy(), res, recs, data, base, der, S, N_m0, iters=80, tol=1e-7)
    sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))
    K2.KF_tuple = (KF, L_BG, J8)
    oq = K2.fit5(expand5(o["par"], res), res, recs, data, base, der, S, N_m0, iters=40, tol=1e-2)
    shift = (oq["par"][:12] - o["par"][:12]) / np.maximum(sig[:12], 1e-30)
    dev = (o["par"][:12] - par0[:12]) / np.maximum(sig_store, 1e-30)
    cells = {}
    j = 12
    for c in KF.CELLS[res]:
        k2 = float(oq["par"][j + 4])
        sk2 = float(np.sqrt(max(oq["cov_sol"][j + 4, j + 4], 1e-300)))
        cells[str(c)] = {"k2": k2, "s_k2": sk2, "k2_over_s": k2 / max(sk2, 1e-300),
                         "n_ctrl": int(recs[KF.CELLS[res].index(c)]["xc"].size)}
        j += 5
    print("\n== %s %-7s n_ctrl %s  chi2_lin %.1f/%d  chi2_quad %.1f/%d  iters %d/%d"
          % (res, tag, cells[str(KF.CELLS[res][0])]["n_ctrl"], o["chi2_sol"], o["ndf"],
             oq["chi2_sol"], oq["ndf"], o["iters"], oq["iters"]), flush=True)
    print("%-9s %12s %10s %8s" % ("param", "linear", "sigma", "shift/s"))
    for k in range(12):
        print("%-9s %12.6g %10.3g %+8.3f" % (KF.NAMES[k], o["par"][k], sig[k], shift[k]), flush=True)
    print("  max |linear - stored|/sigma_stored: %.3f" % float(np.max(np.abs(dev))), flush=True)
    for c in KF.CELLS[res]:
        d = cells[str(c)]
        print("  cell %-3s k2 %+10.4g +- %8.3g (=%+6.2f s)  n_ctrl %d"
              % (c, d["k2"], d["s_k2"], d["k2_over_s"], d["n_ctrl"]), flush=True)
    return {"res": res, "band": tag, "bands": [list(bands[0]), list(bands[1])],
            "par_lin": o["par"].tolist(), "sigma_lin": sig.tolist(), "chi2_lin": float(o["chi2_sol"]),
            "ndf_lin": int(o["ndf"]), "par_quad": oq["par"].tolist(), "chi2_quad": float(oq["chi2_sol"]),
            "ndf_quad": int(oq["ndf"]), "shift_over_sigma": shift.tolist(),
            "lin_vs_stored": dev.tolist(), "cells": cells, "names": KF.NAMES,
            "sigma_k2_median": float(np.median([v["s_k2"] for v in cells.values()]))}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = {}
    for res in (("J", "Z") if which == "both" else (which,)):
        out[res] = {}
        for tag, bands in BANDS[res]:
            out[res][tag] = one(res, tag, bands)
            json.dump(out, open(os.path.join(HERE, "kwide.json"), "w", encoding="utf-8"), indent=1)
    print("\nwrote", os.path.join(HERE, "kwide.json"))


if __name__ == "__main__":
    main()
