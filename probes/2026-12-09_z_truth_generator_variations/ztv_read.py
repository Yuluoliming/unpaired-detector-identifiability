# -*- coding: utf-8 -*-
"""Reader of the Z truth files for the generator-variation probe (2026-12-09; probe, CPU only).
Reuses, by import, the reading / cell / weight code of probes/2026-12-09_z_truth_window_means (ztw.py), i.e.
  rn_z_truth_shape.mass / cell_of / CELLS        (mass and cell from the muons after radiation)
  zang.read, cs_angles, binning, harmonics, accum, target_tables   (the angular-coefficient weight A)
  zuw.t_of, u_of with z_weight_recipe_v3.npz     (T and U), exactly as zt_build_ref.build_pool does.
For every stored row (22 float32) it forms
  m1 = mass of the two muons AFTER radiation (columns 3-5, 7-9)   [cell from the same muons]
  m2 = mass of the two muons BEFORE radiation (columns 16-21)
and for the window [81,101) per cell and for the union of the five cells it returns, unweighted and with the
weight A x T x U, the sums (sum w, sum w m, n) of the pairs with m1 in the window and (the same) of the pairs
with m2 in the window.  The weight function is that of the nominal sample ZTG1-r (its own coefficients from its
first 8 'full' files) and is applied unchanged to every sample.
usage:  python -B ztv_read.py <outdir> <label> <file1> <file2> ...     (one json per file in outdir)
"""
import glob
import json
import os
import pickle
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_remaining_nonclosure"))
sys.path.insert(0, os.path.join(PROBES, "2026-11-29_fit_library"))
import rn_z_truth_shape as T  # noqa: E402
import zang as Z  # noqa: E402
import zuw as ZW  # noqa: E402

LO, HI = 81.0, 101.0
CELLS = T.CELLS
STATE = os.path.join(HERE, "weights_state.pkl")


def build_state():
    """The nominal sample's own coefficients (first 8 full files of ZTG1-r) and the targets, as zt_build_ref does."""
    if os.path.exists(STATE):
        return pickle.load(open(STATE, "rb"))
    rec = {k: np.load(ZW.RECIPE)[k] for k in np.load(ZW.RECIPE).files}
    tab = json.load(open(Z.TAB, encoding="utf-8"))
    fr = sorted(glob.glob(os.path.join(Z.DATADIR, "full_*.bin")))
    own = {"ATLAS": Z.accum(fr[:8], tab["ATLAS_regularised"])}
    tgt = Z.target_tables(tab, own)
    st = {"rec": rec, "tab_atlas": tab["ATLAS_regularised"], "own": own, "tgt": tgt, "full_files": [os.path.basename(p) for p in fr[:8]]}
    pickle.dump(st, open(STATE, "wb"))
    return st


def weight_of(a, col, st):
    tabA, own, tgt, rec = st["tab_atlas"], st["own"], st["tgt"], st["rec"]
    use = tgt["ATLAS"]["use"]
    ny, npt = own["ATLAS"]["n"].shape
    c, phi, _ = Z.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
    ptb, absyb = col(14), np.abs(col(15))
    ip, iy, _, _ = Z.binning(tabA, ptb, absyb)
    ci, cj = np.clip(iy, 0, ny - 1), ip
    base, Hh = 1.0 + c * c, Z.harmonics(c, phi)
    f_t, f_o = base.copy(), base.copy()
    for i in use:
        f_t = f_t + tgt["ATLAS"]["A"][ci, cj, i] * Hh[i]
        f_o = f_o + own["ATLAS"]["A"][ci, cj, i] * Hh[i]
    wA = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
    wA[iy < 0] = 1.0
    pt1, pt2 = col(3), col(7)
    t = ZW.t_of(rec, col(1), np.abs(col(2)))
    u = ZW.u_of(rec, np.minimum(pt1, pt2), np.maximum(pt1, pt2))
    return wA * t * u


def process(path, st):
    a, col = Z.read(path)
    pt1, e1, p1, pt2, e2, p2 = col(3), col(4), col(5), col(7), col(8), col(9)
    m1 = T.mass(pt1, e1, p1, pt2, e2, p2)
    m2 = T.mass(col(16), col(17), col(18), col(19), col(20), col(21))
    cell = T.cell_of(pt1, e1, pt2, e2)
    w = weight_of(a, col, st)
    out = {"file": os.path.basename(path), "rows": int(a.shape[0]), "max_abs_m1_minus_m2": float(np.max(np.abs(m1 - m2))),
           "max_abs_stored_m_minus_mboson": float(np.max(np.abs(col(0) - col(11)))), "n_equal_1e9": int(np.sum(np.abs(m1 - m2) < 1e-9)),
           "mean_ngamma": float(col(12).mean()), "cells": {}}
    keys = [(str(c), cell == c) for c in CELLS] + [("all5", np.isin(cell, CELLS))]
    for name, sel in keys:
        r = {}
        for wn, ww in (("unw", None), ("wgt", w)):
            for mn, m in (("1", m1), ("2", m2)):
                k = sel & (m >= LO) & (m < HI)
                ws = np.ones(int(k.sum())) if ww is None else ww[k]
                r["%s_%s" % (wn, mn)] = [float(ws.sum()), float((ws * m[k]).sum()), int(k.sum())]
        out["cells"][name] = r
    return out


if __name__ == "__main__":
    outdir, label, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    st = build_state()
    for p in files:
        fn = os.path.join(outdir, os.path.basename(p).replace(".bin", ".json"))
        if os.path.exists(fn):
            continue
        r = process(p, st)
        json.dump(r, open(fn, "w"))
        print("done", os.path.basename(p), r["rows"], flush=True)
