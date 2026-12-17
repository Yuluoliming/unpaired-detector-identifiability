# -*- coding: utf-8 -*-
"""The data of the phi rows: sums per cell, sub-cell and mass bin (probe; CPU; data only).

Label: probe; my implementation (Fable), no second implementation.  Numbers not to be quoted.
Ziqing 2026-12-04: "现在提交 然后把phi分格接进拟合"; 2026-12-03: "可以照实报，网络版提前" (the phi binning of the frozen
text is put back, the twelve parameters are not touched, no tolerance is added to those rows).

Frozen text (task_book/PREREG_v1_SECTIONS_2_TO_6_FROZEN_2026-11-26.md), section 3:
  phi bin    of the positive muon's reconstructed phi, 12 bins, bin k = [-pi + k pi/6, -pi + (k+1) pi/6)
  class      Z only: 2 x (group of the positive muon) + (group of the negative muon), group 1 where |eta| >= 1.2
  sub-cell   = (phi bin, class): index phi * 4 + class for the Z (48 per cell), phi for the J/psi (12 per cell)
This script fills, for every sub-cell and every mass bin of the background layer's binning, the layer's nine sums
    count, sum x, x^2, x^3, x^4, sum q, q^2, sum x q, x^2 q       x = m - m_res, q = 1/pT(mu+) - 1/pT(mu-)
for the opposite-sign pairs, and the same nine for the same-sign pairs, each same-sign pair entered TWICE, once
with either muon in the role of the positive one (the sub-cell and q follow the role; the mass sums do not change).

  resonance  opposite sign                                          same sign
  Z          D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1, the        dimuon_pairs_ss_v1, same selection
             selection of bg_layer.data_hists (nMuon == 2,
             60 <= m < 120, the anchor grid's cell), stored phi
  J/psi      D:/otus_program_data/dimuon_dxy_v1/charm_*.npz under    dimuon_dxy_v1_ss, every pair, stored mass and phi
             the rule (2026-12-03 "挪，丢掉挪不了的"): kept where        (a same-sign pair has no common decay point;
             both muons have a stored impact parameter, each          the main template of 2026-12-04 is all pairs)
             muon's phi moved to the decay point, mass from the
             moved phi; trigger steps 8 and 13 GeV on the stored pT;
             the phi bin is that of the positive muon's MOVED phi

Choices
  choice                                   who     reason                                         check
  the layer's cells, bins and selection     -      the new rows must add up to the rows the        KD1 to KD4
                                                   stored fit used
  J/psi phi bin from the moved phi         Fable   the rule defines the muon's direction at the    the move is about 1e-4 rad against
                                                   decay point; the model's phi is that one too    bins of 0.52 rad; share of pairs that
                                                                                                   change bin is reported
  same-sign pair entered in both roles     Fable   a same-sign pair has no positive muon; a        the two roles' totals are equal by
                                                   charge-symmetric background has every pair      construction; what the sums are used
                                                   equally often in either order                   for is decided in pr_like.py

Known answers (written before the first run, 2026-12-04):
  KD1  Z, opposite sign: summed over sub-cells, every channel of every cell and bin equals cache.npz's os_Z
       (probes/2026-12-04_twelve_parameters_under_the_rule/layer_all_cs0: the cache of the stored fit) to 1e-9
       relative to the channel's largest |value|.
  KD2  Z, same sign: half the sum over sub-cells equals ss_Z (five channels), same line.
  KD3  J/psi, opposite sign under the rule: the same against os_J, counts exactly, other channels 1e-9.
  KD4  J/psi, same sign: half the sum over sub-cells against ss_J, same line.
  KD5  same-sign q sums: the two roles of a pair carry opposite q, so sum q over ALL sub-cells of a cell and bin
       is zero to 1e-9 of sum |q|.
Predictions (written before the first run; probability):
  PD1 (0.8)  J/psi: fewer than 0.5 percent of the kept window pairs change phi bin when the stored phi is replaced
             by the moved one.
  PD2 (0.7)  Z: every sub-cell of class 0 in cells 4, 8, 9 and of classes 1, 2 in cells 8, 9, 13, 14 and of class 3
             in cells 13, 14 has at least 1,000 window pairs; no other sub-cell has 100.
usage: python -B pr_data.py   (PR_SMOKE=1: the first 200,000 pairs of each file; known answers not judged)
       -> pr_data.npz, pr_data.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
for _p in (os.path.join(PROBES, "2026-12-03_displaced_charmonium"), os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
from otus_fastsim.anchors import cells as grid  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

SMOKE = os.environ.get("PR_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
NPHI, NCH = 12, 9
SETUP = {"Z": {"cells": (4, 8, 9, 13, 14, 19), "edges": np.arange(60.0, 120.01, 1.0), "m0": 91.1876, "ncls": 4, "steps": None, "win": (81.0, 101.0)},
         "J": {"cells": (2, 3, 7, 8, 12, 13, 17, 18), "edges": np.round(np.arange(2.60, 3.5501, 0.01), 2), "m0": 3.0969, "ncls": 1,
               "steps": (8.0, 13.0), "win": (2.95, 3.25)}}
CACHE = os.path.join(TP, "layer_all_cs0", "cache.npz")


def phibin(phi):
    return np.clip(np.floor((phi + np.pi) / (2.0 * np.pi / NPHI)).astype(np.int64), 0, NPHI - 1)


def fill(h, res, cell, m, sub, q, sel):
    """h (cells, sub-cells, bins, 9) += the nine sums of the selected pairs; sub: sub-cell index of every pair."""
    s = SETUP[res]
    e, nb, nsub = s["edges"], s["edges"].size - 1, h.shape[1]
    sel = sel & (m >= e[0]) & (m < e[-1])
    ci = np.full(cell.size, -1, dtype=np.int64)
    for j, c in enumerate(s["cells"]):
        ci[cell == c] = j
    sel = sel & (ci >= 0)
    ib = np.clip(np.searchsorted(e, m[sel], side="right") - 1, 0, nb - 1)
    idx = (ci[sel] * nsub + sub[sel]) * nb + ib
    x, qq = m[sel] - s["m0"], q[sel]
    feats = (np.ones_like(x), x, x ** 2, x ** 3, x ** 4, qq, qq * qq, x * qq, x * x * qq)
    size = len(s["cells"]) * nsub * nb
    for a, w in enumerate(feats):
        h[..., a] += np.bincount(idx, weights=w, minlength=size).reshape(len(s["cells"]), nsub, nb)


def roles(q1, pt1, e1, f1, pt2, e2, f2, ncls, same_sign):
    """[(sub-cell, q)] per role.  Opposite sign: one role (the positive muon is the one with positive charge)."""
    g1, g2 = (np.abs(e1) >= 1.2).astype(np.int64), (np.abs(e2) >= 1.2).astype(np.int64)
    j1, j2 = phibin(f1), phibin(f2)
    c12, c21 = (2 * g1 + g2, 2 * g2 + g1) if ncls > 1 else (np.zeros_like(g1), np.zeros_like(g1))
    i1, i2 = 1.0 / pt1, 1.0 / pt2
    if same_sign:
        return [(j1 * ncls + c12, i1 - i2), (j2 * ncls + c21, i2 - i1)]
    pos1 = q1 > 0
    return [(np.where(pos1, j1 * ncls + c12, j2 * ncls + c21), np.where(pos1, i1 - i2, i2 - i1))]


def main():
    t0 = time.time()
    H = {}
    for res, s in SETUP.items():
        shape = (len(s["cells"]), NPHI * s["ncls"], s["edges"].size - 1, NCH)
        H["os_" + res], H["ss_" + res] = np.zeros(shape), np.zeros(shape)
    info = {}
    # ------------------------------------------------------------------ Z: the layer's sources, stored phi
    s = SETUP["Z"]
    for folder, ss in (("dimuon_pairs_v1", False), ("dimuon_pairs_ss_v1", True)):
        for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
            with np.load(p) as d:
                m = np.asarray(d["m"], dtype=np.float64)
                keep = (np.asarray(d["nMuon"]) == 2) & (m >= s["edges"][0]) & (m < s["edges"][-1])
                if SMOKE:
                    keep[200_000:] = False
                v = {k: np.asarray(d[k][keep], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
                m = m[keep]
            cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
            for sub, q in roles(v["q1"], v["pt1"], v["eta1"], v["phi1"], v["pt2"], v["eta2"], v["phi2"], 4, ss):
                fill(H["ss_Z" if ss else "os_Z"], "Z", cell, m, sub, q, np.ones(m.size, dtype=bool))
        print("Z %s  %.0f s" % (folder, time.time() - t0), flush=True)
    # ------------------------------------------------------------------ J/psi: the pair files with impact parameters
    s = SETUP["J"]
    moved_bin = [0, 0]
    for p in sorted(glob.glob("D:/otus_program_data/dimuon_dxy_v1/charm_*.npz")):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k][:200_000] if SMOKE else d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (np.minimum(pt1, pt2) >= s["steps"][0]) & (np.maximum(pt1, pt2) >= s["steps"][1])
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mv = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        (sub, q), = roles(q1, pt1, e1, v["f1v"], pt2, e2, v["f2v"], 1, False)
        (sub0, _), = roles(q1, pt1, e1, f1, pt2, e2, f2, 1, False)
        sel = steps & v["valid"]
        fill(H["os_J"], "J", cell, mv, sub, q, sel)
        inw = sel & (mv >= s["win"][0]) & (mv < s["win"][1]) & np.isin(cell, s["cells"])
        moved_bin[0] += int(inw.sum())
        moved_bin[1] += int((inw & (sub != sub0)).sum())
        print("J/psi %s  %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    for p in sorted(glob.glob("D:/otus_program_data/dimuon_dxy_v1_ss/charm_*.npz")):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k][:200_000] if SMOKE else d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (np.minimum(pt1, pt2) >= s["steps"][0]) & (np.maximum(pt1, pt2) >= s["steps"][1])
        for sub, q in roles(None, pt1, e1, f1, pt2, e2, f2, 1, True):
            fill(H["ss_J"], "J", cell, m, sub, q, steps)
        print("J/psi same sign %s  %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    np.savez_compressed(os.path.join(HERE, "pr_data%s.npz" % TAG), edges_Z=SETUP["Z"]["edges"], edges_J=SETUP["J"]["edges"],
                        cells_Z=np.array(SETUP["Z"]["cells"]), cells_J=np.array(SETUP["J"]["cells"]), **H)
    # ------------------------------------------------------------------ known answers
    old = np.load(CACHE)
    K = {}

    def against(new, ref, exact_counts=False):
        scale = np.abs(ref).max(axis=(0, 2))
        rel = float((np.abs(new - ref).max(axis=(0, 2)) / np.maximum(scale, 1e-300)).max())
        r = {"largest_relative_difference": rel, "largest_count_difference": float(np.abs(new[:, 0] - ref[:, 0]).max()), "pass": bool(rel < 1e-9)}
        if exact_counts:
            r["pass"] = bool(r["pass"] and r["largest_count_difference"] == 0.0)
        return r

    tr = lambda a: np.transpose(a.sum(axis=1), (0, 2, 1))                # (cells, 9, bins)
    K["KD1"] = against(tr(H["os_Z"]), old["os_Z"])
    K["KD2"] = against(0.5 * tr(H["ss_Z"])[:, :5], old["ss_Z"])
    K["KD3"] = against(tr(H["os_J"]), old["os_J"], exact_counts=True)
    K["KD4"] = against(0.5 * tr(H["ss_J"])[:, :5], old["ss_J"])
    qs = max(float(np.abs(H["ss_" + r][..., 5].sum(axis=1)).max() / max(np.abs(H["ss_" + r][..., 5]).sum(axis=1).max(), 1e-300)) for r in ("Z", "J"))
    K["KD5"] = {"largest_relative_sum": qs, "pass": bool(qs < 1e-9)}
    # ------------------------------------------------------------------ predictions and counts
    P = {"PD1": {"window_pairs": moved_bin[0], "changed_bin": moved_bin[1], "share": moved_bin[1] / max(moved_bin[0], 1),
                 "pass": bool(moved_bin[1] / max(moved_bin[0], 1) < 0.005)}}
    for res, s in SETUP.items():
        c = 0.5 * (s["edges"][1:] + s["edges"][:-1])
        w = (c > s["win"][0]) & (c < s["win"][1])
        info["window_pairs_" + res] = H["os_" + res][:, :, w, 0].sum(axis=2).tolist()
        info["window_same_sign_entries_" + res] = H["ss_" + res][:, :, w, 0].sum(axis=2).tolist()
    nz = np.array(info["window_pairs_Z"]).reshape(6, NPHI, 4)
    want = np.zeros((6, 4), dtype=bool)
    want[0, 0] = want[1, 0] = want[2, 0] = True
    want[1:5, 1] = want[1:5, 2] = True
    want[3, 3] = want[4, 3] = True
    big, small = nz[:5][np.broadcast_to(want[:5, None, :], nz[:5].shape)], nz[:5][~np.broadcast_to(want[:5, None, :], nz[:5].shape)]
    P["PD2"] = {"smallest_expected_populated": float(big.min()), "largest_other": float(small.max()), "pass": bool(big.min() >= 1000 and small.max() < 100)}
    out = {"label": "probe; the data of the phi rows", "smoke": SMOKE, "known_answers": K, "predictions": P, "wall_s": time.time() - t0, **info}
    json.dump(out, open(os.path.join(HERE, "pr_data%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    print("known answers " + json.dumps(K))
    print("predictions " + json.dumps(P))
    for res in ("Z", "J"):
        a = np.array(info["window_pairs_" + res])
        print("%s window pairs per cell: %s   smallest populated sub-cell (>= 100): %.0f" % (res, a.sum(axis=1).astype(int).tolist(), a[a >= 100].min()))


if __name__ == "__main__":
    main()
