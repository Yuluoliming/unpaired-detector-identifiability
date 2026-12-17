# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): one way of handling the background for every resonance,
tried on the Z.  Ziqing, 2026-11-28: find a method that serves the J/psi and the Z, and possibly the Upsilon and
the psi(2S).

The method ("regions"): per cell, the data's counts in mass regions away from the peak and in the window as one
number are described by
        data = N_s x (the model's share of signal pairs in that region) + polynomial in the mass,
N_s and the polynomial's coefficients enter linearly and are solved by weighted least squares.  The polynomial,
integrated over the window, is the background to take off the window's statistics.  The only thing that changes
from one resonance to the next is the table of regions.  For the J/psi this is the sideband method already in
use (two sidebands, a parabola), with the signal that leaks into the sidebands taken from the model.

Here: the Z, six cells, mass 60 to 120 GeV in 1 GeV bins.  Control regions [60, 76) and [106, 120); the window
[81, 101) as one bin; the shoulders [76, 81) and [101, 106) are not used and not printed (they carry the
resolution, which the fit is there to measure).  Signal shares from ZTG1-r through the frozen kernel at theta = 0
(no weights yet).  Background: a straight line; a parabola as the variant.

Known answer on real data: the same-sign pairs (almost no signal).  The polynomial fitted to their control
regions must give their count in the window.

Written before looking (2026-11-28, 06:00):
 B1  same-sign pairs, straight line: predicted over observed count in the window between 0.9 and 1.1 in every
     cell.  Probability 0.6.
 B2  opposite-sign pairs: the background share of the window is between 0.3% and 3% in every cell, and within a
     factor 3 of the same-sign share of that cell.  Probability 0.5.
 B3  chi2 / ndf of the control regions below 3 in every cell with the straight line.  Probability 0.4 (the
     model's radiative tail and continuum are unweighted LO PYTHIA).
 B4  leaving out the control bins nearest the peak ([72, 76) and [106, 110)) changes the background share by
     less than a third of itself.  Probability 0.5.

usage: python -B z_regions.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
import g3fit3_gpu as GG  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

CELLS = (4, 8, 9, 13, 14, 19)
EDGES = np.arange(60.0, 120.01, 1.0)
CEN = 0.5 * (EDGES[1:] + EDGES[:-1])
NB = CEN.size
WIN = (CEN > 81.0) & (CEN < 101.0)
CTRL = (CEN < 76.0) | (CEN > 106.0)
CTRL_FAR = (CEN < 72.0) | (CEN > 110.0)
X = (CEN - 91.0) / 30.0


def data_hist(folder):
    h = np.zeros((len(CELLS), NB))
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            k = (np.asarray(d["nMuon"]) == 2) & (m >= 60.0) & (m < 120.0)
            v = {x: np.asarray(d[x][k], dtype=np.float64) for x in ("pt1", "eta1", "pt2", "eta2")}
            m = m[k]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        for i, c in enumerate(CELLS):
            h[i] += np.histogram(m[cell == c], bins=EDGES)[0]
    return h


def model_hist(seed, n_files=24):
    files = sorted(glob.glob("D:/otus_program_data/ZTG1-r/part_*.bin"))[:n_files]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    pool = {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
            "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}       # ZTG1-r: columns 6, 10 are the charges
    del a
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=1)
    par = GG.G.par4(None)
    h = torch.zeros(len(CELLS) * NB, dtype=torch.float64, device=GG.S["dev"])
    e = torch.as_tensor(EDGES, device=GG.S["dev"])
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, _, _ = GG.chunk_entries("Z", ch, par)
            ok = (b >= 0) & (mass >= 60.0) & (mass < 120.0)
            row = torch.div(b[ok], 48, rounding_mode="floor")
            ib = torch.clamp(torch.searchsorted(e, mass[ok].contiguous(), right=True) - 1, 0, NB - 1)
            h.index_add_(0, row * NB + ib, torch.ones_like(mass[ok]))
    GG.free(m)
    return h.reshape(len(CELLS), NB).cpu().numpy(), pool["n"]


def solve(d, f, use, order, with_signal=True):
    """Weighted least squares of d = N_s f + polynomial(X) on the bins `use` plus the window as one bin.
    Returns N_s, the polynomial in every bin, chi2, ndf."""
    cols = ([f] if with_signal else []) + [X ** k for k in range(order + 1)]
    A = np.stack(cols, axis=1)
    rows = [A[use]]
    y = [d[use]]
    if with_signal:
        rows.append(A[WIN].sum(axis=0, keepdims=True))
        y.append(np.array([d[WIN].sum()]))
    A2, y2 = np.concatenate(rows), np.concatenate(y)
    w = 1.0 / np.clip(y2, 1.0, None)
    coef = np.linalg.solve(A2.T @ (A2 * w[:, None]), A2.T @ (w * y2))
    res = y2 - A2 @ coef
    n_s = coef[0] if with_signal else 0.0
    poly = A[:, 1:] @ coef[1:] if with_signal else A @ coef
    ndf = y2.size - coef.size
    return float(n_s), poly, float(np.sum(w * res * res)), int(ndf)


def main():
    GG.setup()
    os_h, ss_h = data_hist("dimuon_pairs_v1"), data_hist("dimuon_pairs_ss_v1")
    mod, n_pool = model_hist([74180901])
    res = {"model_pairs": n_pool, "cells": {}}
    print("cell | OS window  SS window  SS/OS  | SS known answer: predicted/observed (line, parabola) | background share: line  far bins only  parabola | chi2/ndf line, parabola")
    for i, c in enumerate(CELLS):
        f = mod[i] / mod[i].sum()
        d, s = os_h[i], ss_h[i]
        row = {"OS_window": float(d[WIN].sum()), "SS_window": float(s[WIN].sum())}
        row["SS_over_OS"] = row["SS_window"] / row["OS_window"]
        for name, order in (("line", 1), ("parabola", 2)):
            _, poly, chi2, ndf = solve(s, f, CTRL, order, with_signal=False)
            row["SS_predicted_over_observed_" + name] = float(poly[WIN].sum() / s[WIN].sum())
            row["SS_chi2_ndf_" + name] = [chi2, ndf]
            n_s, poly, chi2, ndf = solve(d, f, CTRL, order)
            row["background_share_" + name] = float(poly[WIN].sum() / d[WIN].sum())
            row["chi2_ndf_" + name] = [chi2, ndf]
            bw = poly[WIN]
            mu_b = float((bw * CEN[WIN]).sum() / bw.sum()) if bw.sum() != 0 else float("nan")
            row["background_mean_mass_in_window_" + name] = mu_b
        _, poly, chi2, ndf = solve(d, f, CTRL_FAR, 1)
        row["background_share_line_far_bins_only"] = float(poly[WIN].sum() / d[WIN].sum())
        res["cells"][str(c)] = row
        print("%4d | %9.0f %9.0f  %.4f | %.3f  %.3f | %.4f  %.4f  %.4f | %.1f/%d  %.1f/%d" % (
            c, row["OS_window"], row["SS_window"], row["SS_over_OS"], row["SS_predicted_over_observed_line"], row["SS_predicted_over_observed_parabola"],
            row["background_share_line"], row["background_share_line_far_bins_only"], row["background_share_parabola"],
            *row["chi2_ndf_line"], *row["chi2_ndf_parabola"]))
    np.savez(os.path.join(HERE, "z_regions_hists.npz"), edges=EDGES, cells=np.array(CELLS), opposite_sign=os_h, same_sign=ss_h, model=mod)
    with open(os.path.join(HERE, "z_regions.json"), "w", encoding="utf-8", newline="\n") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
