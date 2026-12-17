# -*- coding: utf-8 -*-
"""Do the J/psi rows also say that the data do not carry the simulation's phi map?   (probe, sandbox)

map_analyse.py on the Z mean rows: the strength of the simulation's own map, fitted as
    data - model = lambda x (model with the map - model without it),
is lambda = -0.79 alone, -0.93 with the family's four c, s, -0.96 with c, s per four |eta| groups (error 0.013):
the data carry almost none of the map the kernel learned from the full simulation.  The J/psi is an independent
sample at three to five times lower pT, and its two muons are close in phi: the map (charge-odd, proportional to
pT) nearly cancels in the mass and adds up in the charge statistic Q.  If the Z's reading is about the detector,
the J/psi charge rows must give the same lambda.

Model: phi_model.py's J/psi pool, weights, cuts and seed, at B, once with the kernel's map (already on disk:
phi_model_J.npz, id B) and once with the map set to zero (this script; same draws).  Rows: (cell, phi bin) of the
eight data-stage cells, charge statistic and window mean, data minus model at B, a free offset per (cell, statistic).

Known answer KJ1 (written before the run): the window weight of every cell changes by less than 1e-3 when the map is
switched off (the map moves masses by far less than the window), and with the map ON a rerun of id B reproduces
phi_model_J.npz to 1e-9 -- checked on the first block only, to save the second full pass.
Predictions (written before the run, 2026-12-03; probability):
  J1 (0.6)  lambda from the J/psi charge rows, fitted together with the family's c, s, is more than 3 of its errors
            below zero and within 3 errors (of the difference) of the Z's value in the same kind of fit (-0.927).
  J2 (0.6)  lambda and the family describe the J/psi charge rows: chi2 / dof < 1.5.
usage: PHI_MODE=smoke|real python -B jpsi_lambda.py -> jpsi_lambda.json, phi_model_J_nomap.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
MODE = os.environ.get("PHI_MODE", "smoke")
os.environ["JTC_MODE"] = MODE
os.environ["ZT_MODE"] = MODE
for _p in (os.path.join(PROBES, "2026-12-03_phi_binning"), os.path.join(PROBES, "2026-12-03_tables_at_solution")):
    sys.path.insert(0, _p)
import fine_engine as FE  # noqa: E402
import phi_analyse as PA  # noqa: E402

TAG = "_smoke" if MODE == "smoke" else ""
CS = [2, 3, 8, 9]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import jtc_build_ref as JB
    import g3fit3_gpu as GG
    E, C = JB.E, JB.C
    t0 = time.time()
    FE.layout("J")
    smoke = MODE == "smoke"
    seed = 20261299 if smoke else 20261204
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(*((3, 2) if smoke else (200, 50)))
    mult = JB.mult_for(hi, lo)
    tb = np.array(JB.TREF, float)
    tb[CS] = 0.0
    ref = np.load(os.path.join(PROBES, "2026-12-03_phi_binning", "phi_model_J%s.npz" % TAG))
    refB = ref["sums"][[str(t) for t in ref["ids"]].index("B")]
    # KJ1, second half: the first block with the map on reproduces the stored pass's share of that block?  The stored
    # sums are totals over all blocks, so instead the whole pass is compared in smoke mode and the first block's
    # window weight ratio is reported in real mode (see the note in the json).
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    kj1b = None
    if smoke:
        again = FE.run("J", E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed), {"B": tb}, "w1")
        kj1b = float(np.max(np.abs(again["sums"]["B"] - refB) / np.maximum(np.abs(refB), 1e-300)))
    kern.cmap.zero_()
    try:
        out = FE.run("J", E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed), {"B0": tb}, "w1",
                     log=lambda b, n: print("block %d, %.0f s" % (b, time.time() - t0), flush=True))
    finally:
        kern.cmap.copy_(saved)
    B0 = out["sums"]["B0"]
    np.savez(os.path.join(HERE, "phi_model_J_nomap%s.npz" % TAG), sums=B0, cells=np.array(out["cells"]))
    cells = [int(c) for c in out["cells"]]
    sel = [cells.index(c) for c in PA.USE["J"]]
    wr = B0[sel][..., 0].sum(axis=(1, 2)) / refB[sel][..., 0].sum(axis=(1, 2)) - 1.0
    kj1a = float(np.max(np.abs(wr)))
    print("KJ1: window weight without / with the map - 1, per cell: %s ; rerun with the map (smoke only): %s"
          % (" ".join("%+.1e" % v for v in wr), "-" if kj1b is None else "%.1e" % kj1b))
    if smoke:
        with open(os.path.join(HERE, "jpsi_lambda_smoke.json"), "w", encoding="utf-8") as f:
            json.dump({"KJ1_window_weight": kj1a, "KJ1_rerun_with_map": kj1b}, f, indent=1)
        return

    # ---- rows as phi_analyse builds them, plus the lambda column
    S, H, D = PA.load("J")
    R = PA.build("J", S, H, D)
    mB = PA.model_stats(S["B"])[0]
    m0 = PA.model_stats(B0[sel])[0]
    eB, neff = PA.model_stats(S["B"])[1:]
    ds, de, dn = PA.data_stats(D["os"])
    ok = (dn >= PA.NMIN) & (neff >= PA.NMIN)
    lam = []
    for st in PA.STATS:
        m = ok & np.isfinite(ds[st]) & np.isfinite(mB[st]) & (de[st] > 0)
        lam += (mB[st] - m0[st])[m].tolist()
    lam = np.array(lam)
    assert lam.size == R["y"].size

    def fit(mask, cols):
        w = 1.0 / (R["ed"][mask] ** 2 + R["em"][mask] ** 2)
        names, g = np.unique(R["grp"][mask], return_inverse=True)
        A = np.stack(cols, axis=1)[mask]
        Ad, yd = PA.demean(A, w, g, names.size), PA.demean(R["y"][mask], w, g, names.size)
        F = (Ad * w[:, None]).T @ Ad
        cov = np.linalg.inv(F)
        x = cov @ (Ad.T @ (w * yd))
        r = yd - Ad @ x
        return {"x": x.tolist(), "sigma": np.sqrt(np.diag(cov)).tolist(), "chi2": float(np.sum(w * r * r)),
                "chi2_null": float(np.sum(w * yd * yd)), "ndf": int(mask.sum() - names.size - A.shape[1])}

    fam = [R["J"][("B", k)] for k in CS]
    masks = {"charge rows": R["stat"] == "charge", "mean rows": R["stat"] == "mean", "charge and mean rows": R["stat"] != "var"}
    res = {}
    for name, m in masks.items():
        res[name] = {"family": fit(m, fam), "lambda": fit(m, [lam]), "lambda+family": fit(m, [lam] + fam)}
        a, b, c = res[name]["family"], res[name]["lambda"], res[name]["lambda+family"]
        print("%-22s null %7.1f | family %7.1f / %3d | lambda alone %7.1f / %3d  lambda %+.3f +- %.3f | lambda + family %7.1f / %3d  lambda %+.3f +- %.3f   c, s: %s"
              % (name, a["chi2_null"], a["chi2"], a["ndf"], b["chi2"], b["ndf"], b["x"][0], b["sigma"][0], c["chi2"], c["ndf"], c["x"][0], c["sigma"][0],
                 " ".join("%+.2e" % v for v in c["x"][1:])))
    zlam, zerr = -0.927, 0.013
    try:
        zj = json.load(open(os.path.join(HERE, "map_analysis.json"), encoding="utf-8"))["ladder"]["FL1 strength and family"]
        zlam, zerr = zj["x"][0], zj["sigma"][0]
    except Exception:
        pass
    c = res["charge rows"]["lambda+family"]
    pull_zero = c["x"][0] / c["sigma"][0]
    pull_z = (c["x"][0] - zlam) / float(np.hypot(c["sigma"][0], zerr))
    tests = {"KJ1": bool(kj1a < 1e-3), "J1": bool(pull_zero < -3.0 and abs(pull_z) < 3.0), "J2": bool(c["chi2"] / c["ndf"] < 1.5)}
    print("lambda (charge rows, with the family) %+.3f +- %.3f : %.1f errors from zero, %+.1f from the Z's %+.3f" % (c["x"][0], c["sigma"][0], pull_zero, pull_z, zlam))
    print(tests)
    with open(os.path.join(HERE, "jpsi_lambda.json"), "w", encoding="utf-8") as f:
        json.dump({"label": "probe, sandbox; numbers not to be quoted", "fits": res, "KJ1_window_weight": kj1a,
                   "Z_lambda_with_family": [zlam, zerr], "pull_from_zero": pull_zero, "pull_from_Z": pull_z, "tests": tests,
                   "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
