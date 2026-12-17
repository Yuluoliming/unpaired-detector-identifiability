# -*- coding: utf-8 -*-
"""J/psi data sums of step two under the settled rule "move to the decay point, drop what cannot be moved" (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Why.  Ziqing 2026-12-03: for the J/psi and the psi(2S), each muon's phi is moved to the decay point and the pairs that
cannot be moved are dropped.  ds_rule.py settled what "cannot be moved" means in the open-data files:
    kept    both muons have a stored impact parameter inside the guards |dxy| < 50 cm, 0 < error < 10 cm
            (= both muons have a global track; the guards touch 5 pairs in 1.97 million)
    moved   phi' = phi - q KB s / pT with the decay point from the two impact parameters, where |sin(phi2 - phi1)| > 1e-3
    kept, not moved   the nearly parallel pairs (|sin| <= 1e-3, 0.28% of the J/psi window): the decay point is not
            defined for them, and the move they would need is below 0.04 MeV for 99% of them (ds_rule.py)
The sandbox variant "_vtxdrop" (../2026-12-03_network_step2_data/nd_data_vtx.py), on which the decision was taken,
dropped the nearly parallel pairs as well.  This script writes the variant "_rule" next to it, in the layout
nd_step2.BlockD reads:  ../2026-12-03_network_step2_data/nd_data_J_rule.npz  (a new file; nothing there is changed).

Selection, rows, windows, sums and side bands exactly as nd_data_vtx.py; the mass and the row are taken from phi'.
The same-sign array is copied from nd_data_J.npz unchanged (the J/psi rows of step two do not use it).

Known answers (written before the run):
  KS1  the sandbox variant "_vtxdrop", recomputed here in the same pass, equals the stored nd_data_J_vtxdrop.npz:
       every sum within 1e-9 of the row total's scale, the band counts exactly.
  KS2  "_rule" minus "_vtxdrop" is the nearly parallel pairs and nothing else: in the wide window (stored mass
       2.95 to 3.25 GeV, above the steps) the pairs kept by the rule and not by the sandbox number 5,433
       (ds_rule.json: J/psi, all eta, "both_tracks_guards_pass_but_nearly_parallel").
Also written (for ds_apply.py): the share of D > 0 among the kept pairs of the peak alone (core minus two side bands,
as ds_pass.signal_only), all eta and barrel, D = phi(mu-) - phi(mu+) from the stored directions.
usage: python -B ds_data.py -> ../2026-12-03_network_step2_data/nd_data_J_rule.npz, ds_data.json
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
STEP2 = os.path.join(PROBES, "2026-12-03_network_step2_data")
sys.path.insert(0, STEP2)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import nd_data as D  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

SRC = "D:/otus_program_data/dimuon_dxy_v1"
NF, NBIN = D.NF, D.NBIN
CORE, BAND = 0.060, (0.17, 0.23)            # the peak alone, as ds_pass.py
M0 = 3.0969


def main():
    t0 = time.time()
    cfg = D.RES["J"]
    hw = np.load(os.path.join(STEP2, "nd_windows.npz"))["hw_J"]
    acc = {v: (np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 2))) for v in ("_vtxdrop", "_rule")}
    n = {"_vtxdrop": 0, "_rule": 0}
    extra_wide = 0
    sh = {r: np.zeros(4) for r in ("all_eta", "barrel")}       # signed sums: all kept, kept with D > 0, all read, read with D > 0
    for p in sorted(glob.glob(os.path.join(SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            entry = np.asarray(d["entry"]).astype(np.int64)
        steps = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)          # the stored mass where nothing is moved
        pos1 = q1 > 0
        fold = entry % NF
        inread = steps & (mc >= cfg["read"][0]) & (mc < cfg["read"][1])
        for var, flag in (("_vtxdrop", v["ok"]), ("_rule", v["valid"])):
            keep = inread & flag
            ep, en = np.where(pos1, e1, e2)[keep], np.where(pos1, e2, e1)[keep]
            fp, fn = np.where(pos1, v["f1v"], v["f2v"])[keep], np.where(pos1, v["f2v"], v["f1v"])[keep]
            row, fo, mk = D.row_of(ep, fp, en, fn), fold[keep], mc[keep]
            os_, band = acc[var]
            D.fill(os_, cfg, hw, row, fo, mk, 1.0)
            x = mk - cfg["m0"]
            for b, sel in enumerate(((x >= -D.BAND_J[1]) & (x < -D.BAND_J[0]), (x >= D.BAND_J[0]) & (x < D.BAND_J[1]))):
                band[:, :, b] += np.bincount((fo * NBIN + row)[sel], minlength=NF * NBIN).reshape(NF, NBIN)
            n[var] += int(keep.sum())
        extra_wide += int((steps & (m >= 2.95) & (m < 3.25) & v["valid"] & ~v["ok"]).sum())
        # ---- the share of D > 0 of the peak alone, before and after the drop
        fpos, fneg = np.where(pos1, f1, f2), np.where(pos1, f2, f1)
        Dd = (fneg - fpos + math.pi) % (2.0 * math.pi) - math.pi
        xa = np.abs(mc - M0)
        sgn = np.where(xa < CORE, 1.0, np.where((xa >= BAND[0]) & (xa < BAND[1]), -1.0, 0.0)) * steps
        for r, sel in (("all_eta", np.ones(m.size, bool)), ("barrel", (np.abs(e1) < 1.2) & (np.abs(e2) < 1.2))):
            w = sgn * sel
            sh[r] += np.array([(w * v["valid"]).sum(), (w * v["valid"] * (Dd > 0)).sum(), w.sum(), (w * (Dd > 0)).sum()])
        print("  %s: %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    # ---- KS1: the sandbox variant reproduced
    ref = np.load(os.path.join(STEP2, "nd_data_J_vtxdrop.npz"))
    ro, rb = ref["os"].sum(axis=0), ref["band"].sum(axis=0)
    so, sb = acc["_vtxdrop"][0].sum(axis=0), acc["_vtxdrop"][1].sum(axis=0)
    h0 = 0.5 * (cfg["hi"] - cfg["lo"])
    scale = np.maximum(ro[:, :, 0:1], 1.0) * np.array([1.0, h0, h0 ** 2, 1.0, h0, h0 ** 2, h0 ** 3, h0 ** 4])[None, None, :]
    ks1 = float(np.max(np.abs(so - ro) / scale))
    ks1b = float(np.abs(sb - rb).max())
    ks1f = float(np.max(np.abs(acc["_vtxdrop"][0] - ref["os"])))          # per fold as well (the same fold rule)
    rule = json.load(open(os.path.join(HERE, "ds_rule.json"), encoding="utf-8"))
    expect = int(rule["J/psi"]["all_eta"]["both_tracks_guards_pass_but_nearly_parallel"])
    rep = {"label": "probe, sandbox; data only",
           "rule": "kept: both impact parameters stored, |dxy| < 50 cm, 0 < error < 10 cm; phi moved to the decay point where |sin(dphi)| > 1e-3, stored otherwise",
           "pairs_in_the_read_range": n,
           "KS1": {"largest_relative_difference": ks1, "largest_band_difference": ks1b, "largest_per_fold_difference": ks1f, "pass": bool(ks1 < 1e-9 and ks1b == 0.0)},
           "KS2": {"pairs_kept_by_the_rule_only_in_the_wide_window": extra_wide, "expected": expect, "pass": bool(extra_wide == expect)},
           "sum_s_per_window": {v: [float(acc[v][0][:, :, wi, 0].sum()) for wi in range(4)] for v in acc},
           "band_counts": {v: [float(acc[v][1][:, :, 0].sum()), float(acc[v][1][:, :, 1].sum())] for v in acc},
           "peak_alone": {r: {"signal_pairs_before_the_drop": float(a[2]), "signal_pairs_kept": float(a[0]), "pass_fraction": float(a[0] / a[2]),
                              "share_D_positive_before_the_drop": float(a[3] / a[2]), "share_D_positive_kept": float(a[1] / a[0])} for r, a in sh.items()}}
    print("KS1: _vtxdrop recomputed against the stored file: largest relative difference %.1e, bands %.1f, per fold %.1e -> %s" % (ks1, ks1b, ks1f, rep["KS1"]["pass"]), flush=True)
    print("KS2: pairs kept by the rule and not by the sandbox, wide window: %d (ds_rule.json: %d) -> %s" % (extra_wide, expect, rep["KS2"]["pass"]), flush=True)
    for var in acc:
        print("%-9s pairs %d ; sum s per window %s ; bands %s" % (var, n[var], " ".join("%.0f" % t for t in rep["sum_s_per_window"][var]), " ".join("%.0f" % t for t in rep["band_counts"][var])), flush=True)
    for r, a in rep["peak_alone"].items():
        print("peak alone, %-8s: signal pairs %.0f -> %.0f kept (%.4f) ; share of D > 0: %.4f before, %.4f kept" % (r, a["signal_pairs_before_the_drop"], a["signal_pairs_kept"], a["pass_fraction"], a["share_D_positive_before_the_drop"], a["share_D_positive_kept"]), flush=True)
    np.savez_compressed(os.path.join(STEP2, "nd_data_J_rule.npz"), os=acc["_rule"][0], ss=np.load(os.path.join(STEP2, "nd_data_J.npz"))["ss"], band=acc["_rule"][1])
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "ds_data.json"), "w", encoding="utf-8"), indent=1)
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
