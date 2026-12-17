# -*- coding: utf-8 -*-
"""Z data sums of step two under the rule "both muons have a global track" (probe; CPU; data only).

Label: probe; my check (Fable), no second implementation.  Numbers not to be quoted.
Ziqing 2026-12-09: the Z and Upsilon data keep only pairs in which both muons have a global track.

Source: D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm?.npz (zw_extract.py: events with exactly two
muons, both pT > 3.5 GeV and |eta| < 2.4, 60 <= m < 120 GeV, both signs, with the stored impact parameters).
Selection, rows, windows and sums exactly as nd_data.py (fill() and row_of() are imported); folds by the event's index
in its file mod 10 (per-fold arrays differ from nd_data_Z.npz, fold sums do not).  Same-sign pairs enter with weight
1/2 in each of the two orderings, as in nd_data.py.
Variants (file suffix; the rule is put on opposite-sign AND same-sign pairs):
    _same      every pair                                            -> the known answer KG1, not saved
    _glob      both muons with a stored impact parameter (gt_common.has_ip)        <- the rule
    _globdxy   the rule and |dxy| < 0.05 cm for both muons (the kernel's sample B')  <- control
The two saved files go next to nd_data_Z.npz (nd_step2.BlockD reads variants from its own folder, as it does for
nd_data_J_rule.npz); no existing file is changed.

Known answer (written before the run, 2026-12-09):
  KG1  variant _same, summed over the folds: pairs read in [77, 105) equal nd_data.json (opposite and same sign)
       exactly; every one of the eight sums in every window and row, opposite and same sign, equals nd_data_Z.npz's
       fold sums with a largest difference below 1e-6 of the row total's scale (the two extractions compute the mass
       from the same single-precision muons; a soft window edge of 0.25 GeV turns a 1e-9 relative difference in mass
       into at most 4e-7 in a pair's weight).
usage: python -B gt_data_z.py -> ../2026-12-03_network_step2_data/nd_data_Z_glob.npz, nd_data_Z_globdxy.npz, gt_data_z.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
NDIR = os.path.join(PROBES, "2026-12-03_network_step2_data")
sys.path.insert(0, NDIR)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import nd_data as D  # noqa: E402
import gt_common as G  # noqa: E402

SRC = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
VARIANTS = ("_same", "_glob", "_globdxy")
NF, NBIN = D.NF, D.NBIN


def main():
    t0 = time.time()
    cfg = D.RES["Z"]
    hw = np.load(os.path.join(NDIR, "nd_windows.npz"))["hw_Z"]
    acc = {v: (np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 4, 8))) for v in VARIANTS}
    n = {v: [0, 0] for v in VARIANTS}
    for p in sorted(glob.glob(os.path.join(SRC, "pairs_dm?.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            opp = np.asarray(d["os"]).astype(bool)
            fold = np.asarray(d["entry"]).astype(np.int64) % NF
        base = (m >= cfg["read"][0]) & (m < cfg["read"][1])
        ok = G.has_ip(r1, r2, s1, s2)
        sel = {"_same": base, "_glob": base & ok, "_globdxy": base & ok & (np.abs(r1) < 0.05) & (np.abs(r2) < 0.05)}
        pos1 = q1 > 0
        for var in VARIANTS:
            os_, ss_ = acc[var]
            k = sel[var] & opp
            ep, en = np.where(pos1, e1, e2)[k], np.where(pos1, e2, e1)[k]
            fp, fn = np.where(pos1, f1, f2)[k], np.where(pos1, f2, f1)[k]
            D.fill(os_, cfg, hw, D.row_of(ep, fp, en, fn), fold[k], m[k], 1.0)
            n[var][0] += int(k.sum())
            k = sel[var] & ~opp
            D.fill(ss_, cfg, hw, D.row_of(e1[k], f1[k], e2[k], f2[k]), fold[k], m[k], 0.5)
            D.fill(ss_, cfg, hw, D.row_of(e2[k], f2[k], e1[k], f1[k]), fold[k], m[k], 0.5)
            n[var][1] += int(k.sum())
        print("  %s: %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    ref = np.load(os.path.join(NDIR, "nd_data_Z.npz"))
    rec = json.load(open(os.path.join(NDIR, "nd_data.json"), encoding="utf-8"))["Z"]
    h0 = 0.5 * (cfg["hi"] - cfg["lo"])
    pw = np.array([1.0, h0, h0 ** 2, 1.0, h0, h0 ** 2, h0 ** 3, h0 ** 4])[None, None, :]
    kg = {}
    for name, mine, theirs in (("opposite_sign", acc["_same"][0].sum(axis=0), ref["os"].sum(axis=0)), ("same_sign", acc["_same"][1].sum(axis=0), ref["ss"].sum(axis=0))):
        scale = np.maximum(ref["os"].sum(axis=0)[:, :, 0:1], 1.0) * pw
        kg[name] = float(np.max(np.abs(mine - theirs) / scale))
    counts_ok = bool(n["_same"][0] == rec["pairs_read_OS"] and n["_same"][1] == rec["pairs_read_SS"])
    rep = {"label": "probe; Z data sums under the rule 'both muons have a global track'", "pairs_read_opposite_same": {v: n[v] for v in VARIANTS},
           "record_pairs_read": [rec["pairs_read_OS"], rec["pairs_read_SS"]],
           "KG1": {"largest_relative_difference": kg, "counts_equal": counts_ok, "pass": bool(counts_ok and max(kg.values()) < 1e-6)},
           "sum_s_per_window": {v: {"opposite_sign": [float(acc[v][0][:, :, wi, 0].sum()) for wi in range(4)], "same_sign": [float(acc[v][1][:, :, wi, 0].sum()) for wi in range(4)]} for v in VARIANTS}}
    print("KG1: _same against nd_data_Z.npz: pairs %s (record %s) ; largest relative difference OS %.1e SS %.1e -> %s"
          % (n["_same"], rep["record_pairs_read"], kg["opposite_sign"], kg["same_sign"], rep["KG1"]["pass"]), flush=True)
    for v in VARIANTS:
        s = rep["sum_s_per_window"][v]
        print("%-9s pairs OS %d SS %d ; sum s per window (frozen, 1.5, 2, 2.5 sigma68): OS %s | SS %s" % (v, n[v][0], n[v][1], " ".join("%.0f" % t for t in s["opposite_sign"]), " ".join("%.0f" % t for t in s["same_sign"])), flush=True)
    a, b = rep["sum_s_per_window"]["_same"], rep["sum_s_per_window"]["_glob"]
    rep["kept_share_per_window"] = {"opposite_sign": [y / x for x, y in zip(a["opposite_sign"], b["opposite_sign"])], "same_sign": [y / x for x, y in zip(a["same_sign"], b["same_sign"])]}
    print("kept share per window: OS %s | SS %s" % (" ".join("%.4f" % t for t in rep["kept_share_per_window"]["opposite_sign"]), " ".join("%.4f" % t for t in rep["kept_share_per_window"]["same_sign"])), flush=True)
    if rep["KG1"]["pass"]:
        for v in VARIANTS[1:]:
            np.savez_compressed(os.path.join(NDIR, "nd_data_Z%s.npz" % v), os=acc[v][0], ss=acc[v][1], band=np.zeros((NF, NBIN, 2)))
    else:
        print("KG1 failed: nothing saved", flush=True)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "gt_data_z.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
