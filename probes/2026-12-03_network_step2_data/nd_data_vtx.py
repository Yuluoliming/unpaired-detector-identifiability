# -*- coding: utf-8 -*-
"""J/psi data sums of step two with the muons' phi moved to the decay point: four variants (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  A variant of nd_data.py for the J/psi only; the
data treatment of the project is NOT changed by this file (that is Ziqing's decision).

Why.  The J/psi group rows of step two do not close on data because the mass depends on which charge sits at the larger
phi (nd_ordering.py).  ../2026-12-03_displaced_charmonium/dc_origin.py shows the cause directly: about a third of the
J/psi candidates decay millimetres from the beam line (b hadrons), the stored muon directions are those at the closest
approach to the beam line, and moving each muon's phi to the decay point (from the two impact parameters, B = 3.8 T,
nothing adjustable) takes the split from -5.27 to +0.05 +- 0.08 MeV for the pairs that have a decay point.
12.6% of the J/psi pairs (barrel, frozen window) have no decay point (a muon without a global track), 87% of them in
one charge ordering.

Source: D:/otus_program_data/dimuon_dxy_v1/charm_*.npz (dc_extract.py; the same events as the project's pair files).
Selection, rows, windows, sums and side bands exactly as nd_data.py; folds by the event's index in its file mod 10
(the pair files' event_id is not in this source: per-fold arrays differ from nd_data_J.npz, fold sums do not).
Variants (file suffix):
    _same      nothing moved, nothing dropped                 -> the known answer KD6
    _drop      nothing moved, pairs without a decay point dropped   (the selection alone)
    _vtx       phi moved where there is a decay point, the other pairs kept as stored
    _vtxdrop   phi moved, pairs without a decay point dropped      (every pair treated alike)
"Moved": the mass is recomputed from (pT, eta, phi'), and the row is taken from phi' as well.
The same-sign array is copied from nd_data_J.npz unchanged (the J/psi rows of step two do not use it).

Known answer (written before the run):
  KD6  variant _same, summed over the folds: every one of the eight sums in every window and row, and the two band
       counts, equal nd_data_J.npz's fold sums: largest difference below 1e-9 of the row total's scale (sum s times
       h^k), bands exactly.
usage: python -B nd_data_vtx.py -> nd_data_J_same.npz, _drop, _vtx, _vtxdrop, nd_data_vtx.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import nd_data as D  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

SRC = "D:/otus_program_data/dimuon_dxy_v1"
VARIANTS = {"_same": (False, False), "_drop": (False, True), "_vtx": (True, False), "_vtxdrop": (True, True)}      # (moved, dropped)
NF, NBIN = D.NF, D.NBIN


def main():
    t0 = time.time()
    cfg = D.RES["J"]
    hw = np.load(os.path.join(HERE, "nd_windows.npz"))["hw_J"]
    acc = {v: (np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 2))) for v in VARIANTS}
    n = {v: 0 for v in VARIANTS}
    n_all = n_ok = 0
    for p in sorted(glob.glob(os.path.join(SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            entry = np.asarray(d["entry"]).astype(np.int64)
        steps = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)          # pT > 3.5, |eta| < 2.4, two muons, opposite sign: at extraction
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        pos1 = q1 > 0
        fold = entry % NF
        for var, (moved, dropped) in VARIANTS.items():
            mm = mc if moved else m
            a1, a2 = (v["f1v"], v["f2v"]) if moved else (f1, f2)
            keep = steps & (mm >= cfg["read"][0]) & (mm < cfg["read"][1])
            if dropped:
                keep &= v["ok"]
            ep, en = np.where(pos1, e1, e2)[keep], np.where(pos1, e2, e1)[keep]
            fp, fn = np.where(pos1, a1, a2)[keep], np.where(pos1, a2, a1)[keep]
            row, fo, mk = D.row_of(ep, fp, en, fn), fold[keep], mm[keep]
            os_, band = acc[var]
            D.fill(os_, cfg, hw, row, fo, mk, 1.0)
            x = mk - cfg["m0"]
            for b, sel in enumerate(((x >= -D.BAND_J[1]) & (x < -D.BAND_J[0]), (x >= D.BAND_J[0]) & (x < D.BAND_J[1]))):
                band[:, :, b] += np.bincount((fo * NBIN + row)[sel], minlength=NF * NBIN).reshape(NF, NBIN)
            n[var] += int(keep.sum())
        w = steps & (m >= cfg["read"][0]) & (m < cfg["read"][1])
        n_all += int(w.sum())
        n_ok += int((w & v["ok"]).sum())
        print("  %s: %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    ref = np.load(os.path.join(HERE, "nd_data_J.npz"))
    ro, rb = ref["os"].sum(axis=0), ref["band"].sum(axis=0)                             # [row, window, 8], [row, 2]
    so, sb = acc["_same"][0].sum(axis=0), acc["_same"][1].sum(axis=0)
    h0 = 0.5 * (cfg["hi"] - cfg["lo"])
    scale = np.maximum(ro[:, :, 0:1], 1.0) * np.array([1.0, h0, h0 ** 2, 1.0, h0, h0 ** 2, h0 ** 3, h0 ** 4])[None, None, :]
    kd6 = float(np.max(np.abs(so - ro) / scale))
    kd6b = float(np.abs(sb - rb).max())
    rep = {"label": "probe, sandbox", "pairs_read_in_the_J_range": n_all, "pairs_with_a_decay_point": n_ok, "pairs_per_variant": n,
           "KD6": {"largest_relative_difference": kd6, "largest_band_difference": kd6b, "pass": bool(kd6 < 1e-9 and kd6b == 0.0)},
           "sum_s_per_window": {v: [float(acc[v][0][:, :, wi, 0].sum()) for wi in range(4)] for v in VARIANTS},
           "band_counts": {v: [float(acc[v][1][:, :, 0].sum()), float(acc[v][1][:, :, 1].sum())] for v in VARIANTS}}
    print("KD6: _same against nd_data_J.npz, fold sums: largest relative difference %.1e, bands %.1f -> %s" % (kd6, kd6b, rep["KD6"]["pass"]), flush=True)
    for var in VARIANTS:
        np.savez_compressed(os.path.join(HERE, "nd_data_J%s.npz" % var), os=acc[var][0], ss=ref["ss"], band=acc[var][1])
        print("%-9s pairs %d ; sum s per window %s ; bands %s" % (var, n[var], " ".join("%.0f" % t for t in rep["sum_s_per_window"][var]), " ".join("%.0f" % t for t in rep["band_counts"][var])), flush=True)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "nd_data_vtx.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
