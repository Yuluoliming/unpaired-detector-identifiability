# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the psi(2S) weight, first version.

The chain of the J/psi fifth version (probes/2026-11-28_jpsi_weights/jpsi_weights_v5.py), with the window and the
bands replaced by the psi(2S) table of probes/2026-11-29_resonance_windows/res_tables.json:
    window 3.5661-3.8061, low band 3.4461-3.5661, high band 3.8061-3.9261, pole 3.68610.
Everything else is inherited: w = b x S(pT_pre, |y|_pre) x T1[mUon pT bins, |y|] x T2[opening angle, |eta| of the
harder muon], b = (pT_onium / 30)^4, seven |y| bins, the spectrum fit with its two efficiency tables open below 14 and
20 GeV, the ten percent validity rules, and the angle of the sideband pairs scaled by the quantile rule.
The design, with the checks and the predictions, was written before this script:
task_book/OTUS_PROJECT_PSI2S_WEIGHTING_DESIGN_DRAFT_2026-11-29.md

The model: D:/otus_program_data/PSI2S/hi_*.bin (16 float32 per row), rows in the window, softer muon >= 7.5 and
harder >= 12.5 GeV, the twelve onia cells.  The data: dimuon_pairs_v1 and dimuon_pairs_ss_v1, the same selection.

The background of the window per cell, from the same-sign template with a linear k: bins of 5 MeV on
np.arange(3.44, 3.9601, 0.005); k0, k1 fitted per cell on the bins outside |m - pole| >= 0.10, weights 1/clip(OS, 1)
(the rule of probe.py in probes/2026-11-29_resonance_windows); B(cell) = sum over the window's bins of
(k0 + k1 x) x SS(bin), pairs above the steps (8.0, 13.0).

Known answers (written before running):
 K0  the model loader: the rows of one file in the window above the steps are 306,726 (measured while writing this).
 K1  the k fit pooled over the twelve cells reproduces res_tables.json["psi2S"]["all"]: k0 1.09068, k1 -0.01786,
     chi2/ndf 3.8046 / 46.
 K2  the weight of a row above the steps is positive and finite; the share of the data's signal in cells with no
     model row (lost) is below 5 percent (J/psi's v5: 0.0 for the twelve cells; the design's line is 1/sqrt(N)).

Predictions (from section 6 of the design draft):
 P1  the weights move the model's own mean mass per cell by 0.10 to 0.50 MeV.  Probability 0.55.
 P2  T1 and T2 reach a move below 1e-4 within 40 rounds, and the closure chi2 per bin is below 2.  Probability 0.7.
 P3  the equivalent pairs of the model per cell are more than 100 times the data's signal.  Probability 0.8.
 P4  the half-sideband rule and the same-sign template give signals within 5 percent.  Probability 0.4.

The pass/fail closure of section 5 (3), written before it was run:
 Q1 with the full chain's weights, the model closes on the decay angle and on pbar within 2 chi2 per bin.
    Probability 0.6.
 Q2 weights trained on half A leave the closure on half B within 0.3 chi2 per bin of the same weights on
    half A, i.e. the training half is not what limits the closure.  Probability 0.7.
 Q3 half A against half B of the data sits between 0.5 and 2 chi2 per bin on the same bins.  Probability 0.8.

usage: python -B psi2s_weight.py [n_files]     (one CPU core, a few minutes)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-11-28_jpsi_weights"))
import jpsi_weights_v4 as V4  # noqa: E402
import jpsi_weights as W1  # noqa: E402
import sideband_target_mass_rule as R  # noqa: E402

V2, W2, S5, F, P1 = V4.W2, V4.W2, V4.S5, V4.F, V4.F.P1
Y7, CELLS, N_FIRST = V4.Y7, V4.CELLS, V4.N_FIRST
STUDY = "D:/otus_program_data/PSI2S"
CACHE = "D:/otus_program_data/probe_cache/psi2s_weights_2026-11-29"
WIN, LOW, HIGH = (3.5661, 3.8061), (3.4461, 3.5661), (3.8061, 3.9261)
POLE, CORE = 3.68610, 0.10
EDGES = np.arange(3.44, 3.9601, 0.005)
MU = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
KIN = ("pt", "absy", "cos", "mu_lo", "mu_hi", "pbar", "dphi", "abs_eta_hi")
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")


def load_model(n_files):
    """Rows of the first n_files model files in the psi(2S) window, above 7.5 and 12.5 GeV, in the twelve cells."""
    cache = os.path.join(CACHE, "model_hi_%03d.npz" % n_files)
    if not os.path.exists(cache):
        os.makedirs(CACHE, exist_ok=True)
        files = sorted(glob.glob(os.path.join(STUDY, "hi_*.bin")))[:n_files]
        if not files:
            raise RuntimeError("no model files under " + STUDY)
        out = {}
        for p in files:
            a = np.fromfile(p, dtype=np.float32).reshape(-1, len(COLS))
            lo, hi = np.minimum(a[:, 3], a[:, 7]), np.maximum(a[:, 3], a[:, 7])
            keep = (a[:, 0] >= WIN[0]) & (a[:, 0] < WIN[1]) & (lo >= 7.5) & (hi >= 12.5)
            a = a[keep].astype(np.float64)
            v = {k: a[:, i] for i, k in enumerate(COLS)}
            v["q1"], v["q2"] = -v["q1"], -v["q2"]
            d = P1.derived(v)
            ok = np.isin(d["cell"], P1.ONIA)
            row = {k: d[k][ok] for k in KIN}
            row.update({"cell": d["cell"][ok], "mass": v["m"][ok], "pt_pre": v["pt_onium"][ok],
                        "absy_pre": np.abs(v["y_onium"][ok])})
            row.update({k: v[k][ok] for k in MU})
            for k, x in row.items():
                out.setdefault(k, []).append(x.astype(np.int16 if k == "cell" else np.float32))
        np.savez(cache, **{k: np.concatenate(x) for k, x in out.items()})
    with np.load(cache) as z:
        return {k: (z[k].astype(np.int64) if k == "cell" else z[k] if k in MU else z[k].astype(np.float64)) for k in z.files}


def load_regions(folder):
    """Data rows in the window and the two bands, two muons, the twelve cells."""
    DK = P1.DK
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    out = {}
    for p in sorted(glob.glob(os.path.join(os.path.dirname(DK.PAIRS), folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - DK.JLO) / DK.JW).astype(np.int64)
            reg = np.full(bj.size, 9)
            reg[(bj >= i(WIN[0])) & (bj < i(WIN[1]))] = 0
            reg[(bj >= i(LOW[0])) & (bj < i(LOW[1]))] = -1
            reg[(bj >= i(HIGH[0])) & (bj < i(HIGH[1]))] = 1
            pre = (reg != 9) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in MU}
            reg, m = reg[pre], m[pre]
            half = (np.flatnonzero(pre) % 2).astype(np.int64)
        dv = P1.derived(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        for k, x in dv.items():
            out.setdefault(k, []).append(x[ok])
        out.setdefault("region", []).append(reg[ok])
        out.setdefault("m", []).append(m[ok])
        out.setdefault("half", []).append(half[ok])
    return {k: np.concatenate(x) for k, x in out.items()}

def fit_k(os_h, ss_h, x, keep):
    """The same weighted linear fit as probe.py: OS_i = (k0 + k1 x_i) SS_i, weights 1/clip(OS, 1)."""
    A = np.vstack([ss_h[keep], x[keep] * ss_h[keep]]).T
    w = 1.0 / np.clip(os_h[keep], 1.0, None)
    M = (A * w[:, None]).T @ A
    u = np.linalg.solve(M, (A * w[:, None]).T @ os_h[keep])
    chi2 = float(np.sum(((os_h[keep] - A @ u) ** 2) * w))
    return float(u[0]), float(u[1]), chi2, int(keep.sum() - 2)


def k_table(OS, SS):
    """Per cell: k0, k1 on the bins outside the core (all pairs; the rule of the resonance probe), B from the
    same-sign pairs above the steps, and the pooled fit for the known answer."""
    abo, abs_ = W1.above(OS), W1.above(SS)
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    x = c - POLE
    keep = np.abs(x) >= CORE
    win = (c >= WIN[0]) & (c < WIN[1])
    out, sum_o, sum_s = {}, np.zeros(c.size), np.zeros(c.size)
    for cell in CELLS:
        os_h = np.histogram(OS["m"][OS["cell"] == cell], bins=EDGES)[0].astype(np.float64)
        ss_h = np.histogram(SS["m"][SS["cell"] == cell], bins=EDGES)[0].astype(np.float64)
        ss_st = np.histogram(SS["m"][abs_ & (SS["cell"] == cell)], bins=EDGES)[0].astype(np.float64)
        k0, k1, chi2, ndf = fit_k(os_h, ss_h, x, keep)
        B = float(np.sum((k0 + k1 * x[win]) * ss_st[win]))
        out[cell] = {"k0": k0, "k1": k1, "chi2": chi2, "ndf": ndf, "B": B,
                     "os_window": float(np.histogram(OS["m"][abo & (OS["cell"] == cell)], bins=EDGES)[0][win].sum()),
                     "ss_window": float(ss_st[win].sum()), "ss_window_all": float(ss_h[win].sum())}
        sum_o += os_h
        sum_s += ss_h
    k0, k1, chi2, ndf = fit_k(sum_o, sum_s, x, keep)
    out["pooled"] = {"k0": k0, "k1": k1, "chi2": chi2, "ndf": ndf}
    return out, c, x, win


def main_set(OS, ss_window, B):
    """The data's rows with their signed weights and the angle of the sideband pairs scaled by the quantile rule."""
    ab = W1.above(OS)
    a_lo, a_hi = np.zeros(20), np.zeros(20)
    for cell in CELLS:
        nl = float((ab & (OS["cell"] == cell) & (OS["region"] == -1)).sum())
        nh = float((ab & (OS["cell"] == cell) & (OS["region"] == 1)).sum())
        if nl <= 0 or nh <= 0 or B.get(cell, 0.0) <= 0:
            a_lo[cell] = a_hi[cell] = 0.0
            continue
        a, b = 0.5 * B[cell] / nl, 0.5 * B[cell] / nh
        if max(a, b) > 1.0:
            # half and half would subtract more than the band holds (the band's own count is small);
            # the written fallback: one common factor, B / (n_low + n_high)
            a = b = B[cell] / (nl + nh)
        a_lo[cell], a_hi[cell] = a, b
    DD = {"m": OS["m"], "region": OS["region"], "cell": OS["cell"]}
    for k in KIN:
        DD[k] = OS[k]
    ss = {"m": ss_window["m"], "cell": ss_window["cell"], "region": np.zeros(ss_window["m"].size, dtype=np.int64)}
    DD["dphi"] = OS["dphi"] * R.quantile_targets({k: OS[k] for k in ("m", "cell", "region")}, ss) / OS["m"]
    DD["w"] = np.where(OS["region"] == 0, 1.0,
                       np.where(OS["region"] == -1, -a_lo[OS["cell"]], -a_hi[OS["cell"]]))
    DD["half"] = OS["half"]
    return DD, a_lo, a_hi


def merged_y(DD, keep, Y0, min_bins=5, min_counts=300.0):
    """The |y| edges after the written fallback rule: from the largest |y| bin down, merge a bin that has fewer
    than min_bins pair-pT bins with more than min_counts signal pairs into its low neighbour, until every bin
    has min_bins of them.  The rule is in section 3 (2) of the design draft; the pT bins are never merged."""
    Y = [float(v) for v in Y0]
    rep = []
    while len(Y) > 2:
        dh = S5.data_hists(DD, keep, np.asarray(Y))
        good = [(dh["pt"][j] > min_counts).sum() for j in range(len(Y) - 1)]
        bad = [j for j, g in enumerate(good) if g < min_bins]
        rep.append({"edges": list(Y), "bins_over": good})
        if not bad:
            break
        j = max(bad)
        lo, mid, hi = Y[j], Y[j + 1], Y[j + 2] if j + 2 < len(Y) else None
        if hi is None:
            Y = Y[:-2] + [Y[-1]]
        else:
            Y = Y[:j + 1] + Y[j + 2:]
    return np.asarray(Y, dtype=np.float64), rep


def shape_chi2(d, m, nb):
    """Two shapes compared bin by bin at the data's total, the data's counts as the error: chi2 and the bins used."""
    e = np.linspace(float(np.min(d)), float(np.max(d)), nb + 1)
    d = np.histogram(d, bins=e)[0].astype(np.float64)
    m = np.histogram(m, bins=e)[0].astype(np.float64)
    use = d >= 20
    if not use.any() or m[use].sum() <= 0:
        return None, 0
    f = d[use].sum() / m[use].sum()
    chi = float(np.sum((d - f * m)[use] ** 2 / (d + f * f * m)[use]))
    return chi, int(use.sum())


CHK = {"mu_lo": [3.5, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 30, np.inf],
       "mu_hi": [3.5, 8, 10, 12, 13, 14, 16, 18, 20, 24, 30, 40, np.inf],
       "pbar": [5, 8, 10, 11, 12, 13, 14, 15, 17, 20, 25, 40],
       "dphi": list(np.linspace(0.0, 0.6, 13)) + [3.2],
       "abs_eta_hi": [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4],
       "pt": [0, 8, 10, 12, 14, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 30, 32, 36, 40, 50, 60, 80, np.inf],
       "cos": list(np.linspace(-1.0, 1.0, 21))}
VAR = ("cos", "pbar", "abs_eta_hi", "dphi", "mu_lo", "mu_hi", "pt")


def closure(DD, M, w, rows=None, min_data=400.0):
    """Model over data, both normalised, in the bins of CHK; chi2 over the bins with at least min_data data pairs.

    The data enter with their signed weights (window +1, the two bands -a_low and -a_high), the model with the
    weights of the chain; each variable's model total is rescaled to the data's total, so this tests shapes only.
    """
    d8 = W1.above(DD)
    if rows is not None:
        d8 = d8 & rows
    win = W1.above(M) & (M["mass"] >= WIN[0]) & (M["mass"] < WIN[1]) & (w > 0)
    out = {}
    for k in VAR:
        e = np.asarray(CHK[k], dtype=np.float64)
        wd = DD["w"][d8]
        hd = np.histogram(DD[k][d8], bins=e, weights=wd)[0]
        vd = np.histogram(DD[k][d8], bins=e, weights=wd * wd)[0]
        wm = w[win]
        hm = np.histogram(M[k][win], bins=e, weights=wm)[0]
        vm = np.histogram(M[k][win], bins=e, weights=wm * wm)[0]
        ok = hd >= min_data
        if not ok.any() or hm[ok].sum() <= 0:
            out[k] = {"chi2": None, "bins": 0, "note": "no bin above the threshold"}
            continue
        s = hd[ok].sum() / hm[ok].sum()
        chi = float(np.sum((hm * s - hd)[ok] ** 2 / (vd + vm * s * s)[ok]))
        out[k] = {"chi2": chi, "bins": int(ok.sum()), "chi2_per_bin": chi / int(ok.sum()),
                  "lower_edges": [float(x) for x in e[:-1][ok]],
                  "model_over_data": [float(x) for x in (hm * s)[ok] / hd[ok]]}
    return out


def halves_chi2(DD, min_data=400.0):
    """Half A against half B of the data on the same bins: the noise floor the closure is read against."""
    d8 = W1.above(DD)
    out = {}
    for k in VAR:
        e = np.asarray(CHK[k], dtype=np.float64)
        a, b = DD["half"] == 0, DD["half"] == 1
        ha = np.histogram(DD[k][d8 & a], bins=e, weights=DD["w"][d8 & a])[0]
        va = np.histogram(DD[k][d8 & a], bins=e, weights=DD["w"][d8 & a] ** 2)[0]
        hb = np.histogram(DD[k][d8 & b], bins=e, weights=DD["w"][d8 & b])[0]
        vb = np.histogram(DD[k][d8 & b], bins=e, weights=DD["w"][d8 & b] ** 2)[0]
        ok = (ha + hb) >= 2.0 * min_data
        if not ok.any():
            out[k] = {"chi2": None, "bins": 0}
            continue
        chi = float(np.sum((ha - hb)[ok] ** 2 / (va + vb)[ok]))
        out[k] = {"chi2": chi, "bins": int(ok.sum()), "chi2_per_bin": chi / int(ok.sum())}
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    n_files = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    M = load_model(n_files)
    b = (M["pt_pre"] / 30.0) ** 4
    print("model: %d rows in the window, %d above the steps" % (M["mass"].size, int(W1.above(M).sum())))
    OS, SS = load_regions("dimuon_pairs_v1"), load_regions("dimuon_pairs_ss_v1")
    print("data: %d opposite-sign rows, %d same-sign rows in the three regions" % (OS["m"].size, SS["m"].size))
    kt, cent, x, win = k_table(OS, SS)
    print("pooled k: k0 %.5f k1 %+.5f chi2/ndf %.4f / %d" % (kt["pooled"]["k0"], kt["pooled"]["k1"],
          kt["pooled"]["chi2"] / max(kt["pooled"]["ndf"], 1), kt["pooled"]["ndf"]))
    for cell in CELLS:
        q = kt[cell]
        print(" cell %2d | k0 %.4f k1 %+.4f chi2/ndf %.2f | B %.0f | OS window %.0f SS window %.0f"
              % (cell, q["k0"], q["k1"], q["chi2"] / max(q["ndf"], 1), q["B"], q["os_window"], q["ss_window"]))
    B = {cell: kt[cell]["B"] for cell in CELLS}
    sw = SS["region"] == 0
    DD, a_lo, a_hi = main_set(OS, {"cell": SS["cell"][sw], "m": SS["m"][sw]}, B)
    ab, abd = W1.above(M), W1.above(DD)
    Y, yrep = merged_y(DD, abd, Y7)
    print("|y| edges after the rule of section 3 (2): %s (from %d to %d bins)" % (np.round(Y, 2).tolist(), len(Y7) - 1, len(Y) - 1))
    for q in yrep:
        print("   edges %s ; pairs above 300 per pT bin %s" % (np.round(q["edges"], 2).tolist(), q["bins_over"]))
    c = V4.chain4(DD, M, b, Y, True, window=WIN)
    r = c["r"]
    sig_cell = {cell: float(DD["w"][abd & (DD["cell"] == cell)].sum()) for cell in CELLS}
    res = {"n_files": n_files, "model_rows": int(M["mass"].size), "model_rows_above": int(ab.sum()),
           "data_rows": int(OS["m"].size), "signal": float(DD["w"][abd].sum()),
           "chi2": float(r["chi2"]), "ndf": int(r["bins"] - r["parameters"]), "passes": int(r["iterations"]),
           "rounds": int(c["rounds"]), "last_move": float(c["move"]), "lost": float(c["lost"]),
           "a_low": {str(cell): float(a_lo[cell]) for cell in CELLS}, "a_high": {str(cell): float(a_hi[cell]) for cell in CELLS},
           "k": {str(cell): {k: kt[cell][k] for k in ("k0", "k1", "chi2", "ndf", "B", "os_window", "ss_window")} for cell in CELLS},
           "k_pooled": kt["pooled"], "cells": {}, "predictions": {}, "y_edges": [float(v) for v in Y],
           "y_rule": yrep}
    w = c["w"]
    for cell in CELLS:
        k = ab & (M["cell"] == cell) & (w > 0)
        n_win = float((abd & (DD["cell"] == cell) & (DD["region"] == 0)).sum())
        n_lo = float((abd & (DD["cell"] == cell) & (DD["region"] == -1)).sum())
        n_hi = float((abd & (DD["cell"] == cell) & (DD["region"] == 1)).sum())
        # The two bands' straight-line estimate of the window's background.  The rule is about densities, so each
        # band enters with its own width: for this window and these bands the window is twice as wide as each
        # band, and the estimate is n_lo + n_hi, not 0.5 (n_lo + n_hi).
        half_bg = (WIN[1] - WIN[0]) * 0.5 * (n_lo / (LOW[1] - LOW[0]) + n_hi / (HIGH[1] - HIGH[0]))
        half = n_win - half_bg                 # what that leaves as signal
        if not k.any():
            continue
        sw_c = float(w[k].sum())
        eq = sw_c * sw_c / max(float((w[k] ** 2).sum()), 1e-30)
        before = float(np.average(M["mass"][k]))
        after = float(np.average(M["mass"][k], weights=w[k]))
        res["cells"][str(cell)] = {"model_rows": int(k.sum()), "equiv_pairs": float(eq),
                                   "ratio_equiv_to_data": float(eq / max(sig_cell[cell], 1.0)),
                                   "signal": sig_cell[cell], "signal_half_bands": float(half),
                                   "mean_mass_before": before, "mean_mass_after": after,
                                   "mean_mass_shift_MeV": 1000.0 * (after - before),
                                   "B": kt[cell]["B"], "B_half_bands": float(half_bg),
                                   "B_minus_half_bands": float(kt[cell]["B"] - half_bg)}
    # Closure on quantities the weight does not use.  (1) The mass shape over the range the model covers: the
    # gun's FSR tail stops at the pole plus the resolution, so the upper part of the window has model rows only
    # through the resolution tail and is not compared.  (2) The |y| shape inside the |y| bins: the weight only
    # carries each |y| bin's total.
    m_lo, m_hi = max(WIN[0], float(np.quantile(M["mass"][ab], 0.001))), min(WIN[1], float(np.quantile(M["mass"][ab], 0.9996)))
    km = ab & (M["mass"] >= m_lo) & (M["mass"] < m_hi)
    dm = abd & (DD["region"] == 0) & (DD["m"] >= m_lo) & (DD["m"] < m_hi)
    kmw = km & (c["w"] > 0)
    chi_m, nb_m = shape_chi2(DD["m"][dm], M["mass"][km], 20)
    chi_y, nb_y = shape_chi2(DD["absy"][dm], M["absy_pre"][km], 8)
    res["closure"] = {"mass_range": [m_lo, m_hi], "mass_shape_chi2": chi_m, "mass_shape_bins": nb_m,
                      "absy_shape_chi2": chi_y, "absy_shape_bins": nb_y,
                      "note": ("diagnostic only: the model has no detector resolution and no background, so its "
                               "mass shape cannot match the data's.  The pass/fail closure is closure_halves.")}
    cA = V4.chain4(W1.sub(DD, DD["half"] == 0), M, b, Y, True, window=WIN)
    ch = {"weights_from_half_A_on_half_A": closure(DD, M, cA["w"], DD["half"] == 0),
          "weights_from_half_A_on_half_B": closure(DD, M, cA["w"], DD["half"] == 1),
          "weights_from_full_data": closure(DD, M, c["w"]),
          "data_half_A_against_half_B": halves_chi2(DD),
          "half_A_chain": {"rounds": int(cA["rounds"]), "last_move": float(cA["move"])}}
    res["closure_halves"] = ch
    q1 = {k: ch["weights_from_full_data"][k].get("chi2_per_bin") for k in VAR}
    q2 = {k: ((ch["weights_from_half_A_on_half_B"][k].get("chi2_per_bin") or 0.0)
              - (ch["weights_from_half_A_on_half_A"][k].get("chi2_per_bin") or 0.0)) for k in VAR}
    q3 = {k: ch["data_half_A_against_half_B"][k].get("chi2_per_bin") for k in VAR}
    res["closure_predictions"] = {"Q1_chi2_per_bin_full": q1,
                                  "Q1_passed": bool(all((q1[k] or 99.0) <= 2.0 for k in ("cos", "pbar"))),
                                  "Q2_shift_halfB_minus_halfA": q2,
                                  "Q2_passed": bool(all(abs(float(v)) <= 0.3 for v in q2.values())),
                                  "Q3_data_halves_chi2_per_bin": q3,
                                  "Q3_passed": bool(all(0.5 <= (v or 0.0) <= 2.0 for v in q3.values()))}
    print("\nclosure on quantities the weight does not use (chi2 per bin):")
    for k in VAR:
        print("  %-10s full-data weights %6.2f ; half A on B %6.2f ; half A on A %6.2f ; data halves %6.2f"
              % (k, ch["weights_from_full_data"][k].get("chi2_per_bin") or -1.0,
                 ch["weights_from_half_A_on_half_B"][k].get("chi2_per_bin") or -1.0,
                 ch["weights_from_half_A_on_half_A"][k].get("chi2_per_bin") or -1.0,
                 ch["data_half_A_against_half_B"][k].get("chi2_per_bin") or -1.0))
    p1 = [res["cells"][str(cell)]["mean_mass_shift_MeV"] for cell in CELLS if str(cell) in res["cells"]]
    p3 = [res["cells"][str(cell)]["ratio_equiv_to_data"] for cell in CELLS if str(cell) in res["cells"]]
    p4 = [abs(res["cells"][str(cell)]["B_minus_half_bands"]) / max(res["cells"][str(cell)]["B_half_bands"], 1.0)
          for cell in CELLS if str(cell) in res["cells"]]
    res["predictions"] = {"P1_shift_MeV_min_max": [float(np.min(p1)), float(np.max(p1))],
                          "P1_inside_0.10_0.50": bool(np.min(p1) >= 0.10 and np.max(p1) <= 0.50),
                          "P2_rounds": int(c["rounds"]), "P2_last_move": float(c["move"]),
                          "P2_passed": bool(c["rounds"] < 200 and c["move"] < 1e-4),
                          "P3_ratio_min": float(np.min(p3)), "P3_passed": bool(np.min(p3) > 100.0),
                          "P4_largest_relative_difference": float(np.max(p4)), "P4_passed": bool(np.max(p4) < 0.05)}
    print("\ncell | signal | half-bands | B | equiv pairs | ratio to data | mean mass shift MeV")
    for cell in CELLS:
        if str(cell) not in res["cells"]:
            print(" %2d | (no model rows)" % cell)
            continue
        q = res["cells"][str(cell)]
        print(" %2d | %7.0f | %7.0f | %7.0f | %9.0f | %7.1f | %+.3f" % (cell, q["signal"], q["signal_half_bands"], q["B"],
              q["equiv_pairs"], q["ratio_equiv_to_data"], q["mean_mass_shift_MeV"]))
    print("\nclosure over mass %.3f-%.3f: chi2 %s / %d bins ; over |y|: chi2 %s / %d bins"
          % (m_lo, m_hi, "%.1f" % chi_m if chi_m is not None else "none", nb_m,
             "%.1f" % chi_y if chi_y is not None else "none", nb_y))
    print("P1 shift %.3f to %.3f MeV inside 0.10-0.50: %s" % (res["predictions"]["P1_shift_MeV_min_max"][0],
          res["predictions"]["P1_shift_MeV_min_max"][1], res["predictions"]["P1_inside_0.10_0.50"]))
    print("P2 rounds %d last move %.2e passed %s" % (c["rounds"], c["move"], res["predictions"]["P2_passed"]))
    print("P3 smallest ratio %.1f passed %s" % (np.min(p3), res["predictions"]["P3_passed"]))
    print("P4 largest relative difference %.4f passed %s" % (np.max(p4), res["predictions"]["P4_passed"]))
    print("fit: chi2 %.1f / %d = %.3f ; %d passes ; lost share %.4f" % (res["chi2"], res["ndf"],
          res["chi2"] / max(res["ndf"], 1), res["passes"], res["lost"]))
    res["index_at_30"] = [float(v) for v in r["par"][:, 1]]
    res["nodes"] = [float(v) for v in c["yc"]]
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "psi2s_weight.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez(os.path.join(HERE, "psi2s_weight_recipe.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=Y,
             y_nodes=c["yc"], x_low=V4.H.XL, T1=c["t1"], T2=c["t2"],
             T1_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), T1_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64),
             T1_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64), T2_edges_dphi=W2.E_D,
             T2_edges_abs_eta_hi=W2.E_H, base_power=4.0, base_pt=30.0, window=np.asarray(WIN), cells=np.asarray(CELLS),
             B_per_cell=np.array([B[cell] for cell in CELLS]),
             a_low=np.array([a_lo[cell] for cell in CELLS]), a_high=np.array([a_hi[cell] for cell in CELLS]),
             check_weights_first_rows=w[:N_FIRST])
    print("wrote psi2s_weight.json and psi2s_weight_recipe.npz ; %.0f s" % res["seconds"])


if __name__ == "__main__":
    main()

