# -*- coding: utf-8 -*-
"""5(b) probe, CPU only (CUDA_VISIBLE_DEVICES=-1): per-cell weighted mean |dphi| and softer-muon pT over the model pairs.
Kinematics: GENERATED (post-FSR, pre-detector) pT, eta, phi of the pool (not the kernel-corrected ones); cell = (mean |eta| bin of the
four |eta| groups, pair-mean pT bin) as the kernel's grid, ipt 2 = 8-15, ipt 3 = 15-40 GeV; steps 8/13 GeV on generated pT; generated
pair mass inside the fit range of the region.  Weights: the template weights of the pool (HM.blocks), without any pass weight.
usage: HO_LINE=<Jpsi|psi2S|Y1S> HO_MODE=real CUDA_VISIBLE_DEVICES=-1 python -B g5b_kin.py"""
import os, sys, json, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-12-03_heldout_interpolation")
import ho_model as HM
import ho_common as H
LINE = HM.LINE
ed = H.edges(HM.REG)
cells = (2, 3, 7, 8, 12, 13, 17, 18)
ETA = np.array([0.0, 0.6, 1.2, 1.8, 2.4]); PT = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
acc = {c: np.zeros(7) for c in cells}   # sumw, sumw*|dphi|, sumw*pt_soft, sumw^2, sumw*dphi^2, sumw*pt_soft^2, n
for pool, wv, _ in HM.blocks():
    n = int(pool["n"]); w = np.asarray(wv, float)
    g = lambda k: np.asarray(pool[k], float)
    p1, p2, e1, e2, f1, f2 = g("gpt")[:n], g("gpt")[n:], g("eta")[:n], g("eta")[n:], g("phi")[:n], g("phi")[n:]
    m = HM.pool_mass(pool)
    q1 = np.asarray(pool["q"])[:n]
    dphi = np.abs((f1 - f2 + np.pi) % (2 * np.pi) - np.pi)
    ps, ph = np.minimum(p1, p2), np.maximum(p1, p2)
    pb, ab = 0.5 * (p1 + p2), 0.5 * (np.abs(e1) + np.abs(e2))
    ok = (m >= ed[0]) & (m < ed[-1]) & (ps >= 8.0) & (ph >= 13.0) & (pb >= PT[0]) & (pb < PT[-1]) & (ab < 2.4)
    ie = np.searchsorted(ETA, ab, side="right") - 1; ip = np.searchsorted(PT, pb, side="right") - 1
    cell = ie * 5 + ip
    for c in cells:
        s = ok & (cell == c); ww = w[s]
        acc[c] += [ww.sum(), (ww * dphi[s]).sum(), (ww * ps[s]).sum(), (ww * ww).sum(), (ww * dphi[s] ** 2).sum(), (ww * ps[s] ** 2).sum(), s.sum()]
out = {}
for c in cells:
    a = acc[c]
    out[str(c)] = {"sum_w": a[0], "mean_abs_dphi": a[1] / a[0], "mean_softer_pt": a[2] / a[0], "n_pairs": a[6],
                   "sd_abs_dphi": float(np.sqrt(max(a[4] / a[0] - (a[1] / a[0]) ** 2, 0))), "sd_softer_pt": float(np.sqrt(max(a[5] / a[0] - (a[2] / a[0]) ** 2, 0)))}
    print(LINE, c, "w %.4g  |dphi| %.4f  pt_soft %.2f  (n %d)" % (a[0], a[1] / a[0], a[2] / a[0], a[6]), flush=True)
json.dump({"label": "probe; generated kinematics, template weights, no pass weight", "line": LINE, "cells": out}, open("g5b_kin_%s.json" % LINE, "w"), indent=1)
