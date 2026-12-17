# -*- coding: utf-8 -*-
"""The Upsilon interval table with the gun radiation tail subtracted bin by bin.

The linear k of tables.py assumes the control bands hold only background.  The gun says they also hold
2.2 per cent of the signal, all of it in the band below the window.  This script puts that shape into the
same linear least squares as a third column, so k0, k1 and the window signal are solved together.

Predictions written before the run:
  P1 the eight cells whose linear k had chi2/ndf 8-62 drop below 5;
  P2 the window signal moves by less than 5 per cent;
  P3 the cells with negative k0 (1, 2, 4, 5, 7, 8, 10, 11) turn positive.
Known answer K1: with the tail column set to zero the fit reproduces tables.py (k0, k1, signal).
"""
import json
import numpy as np

EDGES = np.arange(8.55, 10.5501, 0.02)
C = 0.5 * (EDGES[1:] + EDGES[:-1])
WIN = (9.2103, 9.7103)
CL = (8.9603, 9.2103)
CH = (9.7103, 9.9603)
win = (C >= WIN[0]) & (C < WIN[1])
cl = (C >= CL[0]) & (C < CL[1])
ch = (C > CH[0]) & (C <= CH[1])
ctrl = cl | ch


def gun_shape():
    """Normalised reconstructed-mass density of the gun, per 0.02 GeV bin."""
    h = np.zeros(C.size)
    import glob, os
    for p in sorted(glob.glob("smoke/up_*.bin")):
        a = np.fromfile(p, np.float32).reshape(-1, 16)
        h += np.histogram(a[:, 0], bins=EDGES)[0]
    return h / max(h.sum(), 1.0)


def fit(os_rows, ss_rows, f, use_tail=True):
    if not use_tail:
        # the reference: k on the two control bands alone, signal = window total minus its background, as
        # tables.py does it.  Without this branch the zero tail column leaves the signal unconstrained.
        A2 = np.vstack([ss_rows, ss_rows * C]).T
        w2 = 1.0 / np.clip(os_rows, 1.0, None)
        sw2 = np.sqrt(w2[ctrl])
        u2 = np.linalg.lstsq(A2[ctrl] * sw2[:, None], os_rows[ctrl] * sw2, rcond=None)[0]
        k0, k1 = float(u2[0]), float(u2[1])
        b = np.clip(k0 + k1 * C, 0.0, None) * ss_rows
        sig = float(os_rows[win].sum() - b[win].sum())
        chi2 = float((((os_rows - b) ** 2) * w2)[ctrl].sum()) / max(int(ctrl.sum()) - 2, 1)
        return dict(k0=k0, k1=k1, signal=sig, chi2_ndf=chi2)
    """Linear least squares for (k0, k1, S) on the control bands."""
    # control bins, one per row, plus one row for the window total: the window signal is what the tail column
    # and the background have to add up to there, so the signal is not free to absorb the control bands.
    A = np.vstack([ss_rows, ss_rows * C, f]).T
    A = np.vstack([A[ctrl], [ss_rows[win].sum(), (ss_rows * C)[win].sum(), f[win].sum()]])
    y = np.append(os_rows[ctrl], os_rows[win].sum())
    w = 1.0 / np.clip(y, 1.0, None)
    sw = np.sqrt(w)
    u = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    k0, k1, sig = (float(x) for x in u)
    pred = np.clip(k0 + k1 * C, 0.0, None) * ss_rows + sig * f
    chi2 = float((((os_rows - pred) ** 2) / np.clip(os_rows, 1.0, None))[ctrl].sum())
    chi2 += float((os_rows[win].sum() - pred[win].sum()) ** 2 / max(os_rows[win].sum(), 1.0))
    return dict(k0=k0, k1=k1, signal=sig, chi2_ndf=chi2 / max(int(ctrl.sum()) + 1 - 3, 1))


def main():
    d = np.load("../2026-11-29_resonance_windows/res_hist.npz")
    os_rows, ss_rows = d["os_Ups1S"].astype(float), d["ss_Ups1S"].astype(float)
    f = gun_shape()
    print("gun tail: %.4f in the low band, %.4f in the high band, %.4f in the window"
          % (f[cl].sum(), f[ch].sum(), f[win].sum()))
    out = {"edges": EDGES.tolist(), "f_lo": float(f[cl].sum()), "f_hi": float(f[ch].sum()),
           "f_win": float(f[win].sum()), "cells": {}}
    print("cell  k0       k1      chi2/ndf  S_win    S_naive   dS%   k0_naive  chi2_naive")
    for j in range(12):
        plain = fit(os_rows[j], ss_rows[j], f, use_tail=False)
        sub = fit(os_rows[j], ss_rows[j], f)
        s_naive = float(os_rows[j][win].sum() - (np.clip(plain["k0"] + plain["k1"] * C, 0, None) * ss_rows[j])[win].sum())
        out["cells"][j] = dict(plain=plain, sub=sub, s_naive=s_naive)
        print("%2d %8.4f %+8.4f %6.2f %8.0f %9.0f %6.2f %9.4f %8.2f"
              % (j, sub["k0"], sub["k1"], sub["chi2_ndf"], sub["signal"], s_naive,
                 100.0 * (sub["signal"] / max(s_naive, 1e-9) - 1.0), plain["k0"], plain["chi2_ndf"]))
    json.dump(out, open("ups_tail_sub.json", "w", encoding="utf-8"), indent=1)


main()