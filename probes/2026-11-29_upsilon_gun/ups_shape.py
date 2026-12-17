# -*- coding: utf-8 -*-
"""Which background shape do the Upsilon control bands actually need?

Three parameterisations on the same tail-subtracted data, solved with k0, k1 (and k2 or a second band pair)
plus the window signal S as before:

  A  linear k, shared by both bands (the current table plus the gun tail);
  B  quadratic k, shared;
  C  linear k per band (four coefficients).

Predictions, written before the run:
  Q1 B closes every cell below chi2/ndf 5;
  Q2 C closes every cell below 5;
  Q3 the window signal moves by less than 5 per cent between A and C.
"""
import json
import numpy as np

EDGES = np.arange(8.55, 10.5501, 0.02)
C = 0.5 * (EDGES[1:] + EDGES[:-1])
U = (C - 9.46) / 0.5
win = (C >= 9.2103) & (C < 9.7103)
cl = (C >= 8.9603) & (C < 9.2103)
ch = (C > 9.7103) & (C <= 9.9603)
ctrl = cl | ch


def gun_shape():
    import glob
    h = np.zeros(C.size)
    for p in sorted(glob.glob("smoke/up_*.bin")):
        a = np.fromfile(p, np.float32).reshape(-1, 16)
        h += np.histogram(a[:, 0], bins=EDGES)[0]
    return h / max(h.sum(), 1.0)


def cols(kind, ss):
    if kind == "A":
        return [ss, ss * U]
    if kind == "B":
        return [ss, ss * U, ss * U * U]
    return [ss * cl, ss * cl * U, ss * ch, ss * ch * U]


def fit(os_rows, ss, f, kind):
    base = cols(kind, ss)
    A = np.vstack([np.array(c) for c in base] + [f]).T
    # every bin of the two control bands and of the window enters, the window bins included: without them
    # the background and the signal trade off against each other without limit (first attempt: cell 0 needed
    # S = 48,706 against a window total of 47,000).
    m = ctrl | win
    A = A[m]
    y = os_rows[m]
    w = 1.0 / np.clip(y, 1.0, None)
    sw = np.sqrt(w)
    u = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    sig = float(u[-1])
    pred = np.zeros_like(os_rows)
    for i, c in enumerate(base):
        pred += u[i] * c
    pred += sig * f
    chi2 = float((((os_rows - pred) ** 2) / np.clip(os_rows, 1.0, None))[m].sum())
    ndf = int(m.sum()) - (len(base) + 1)
    return dict(signal=sig, chi2_ndf=chi2 / max(ndf, 1))


d = np.load("../2026-11-29_resonance_windows/res_hist.npz")
OS, SS = d["os_Ups1S"].astype(float), d["ss_Ups1S"].astype(float)
f = gun_shape()
out = {"f_lo": float(f[cl].sum()), "cells": {}}
print("cell   A: chi2/ndf  S      B: chi2/ndf  S      C: chi2/ndf  S      dS(C-A)%")
sums = {"A": 0.0, "B": 0.0, "C": 0.0}
for j in range(12):
    r = {k: fit(OS[j], SS[j], f, k) for k in "ABC"}
    out["cells"][j] = r
    for k in r:
        sums[k] += r[k]["chi2_ndf"]
    print("%2d    %8.2f %8.0f   %8.2f %8.0f   %8.2f %8.0f   %+7.2f"
          % (j, r["A"]["chi2_ndf"], r["A"]["signal"], r["B"]["chi2_ndf"], r["B"]["signal"],
             r["C"]["chi2_ndf"], r["C"]["signal"], 100.0 * (r["C"]["signal"] / r["A"]["signal"] - 1.0)))
out["sum_chi2_ndf"] = sums
print("")
print("the mechanism: OS/SS in the low band, the window, the high band")
print("cell   low    window   high")
for j in range(12):
    r_lo = OS[j][cl].sum() / max(SS[j][cl].sum(), 1.0)
    r_w = OS[j][win].sum() / max(SS[j][win].sum(), 1.0)
    r_hi = OS[j][ch].sum() / max(SS[j][ch].sum(), 1.0)
    out["cells"][j]["ratio"] = dict(low=float(r_lo), window=float(r_w), high=float(r_hi))
    print("%2d   %6.2f %7.2f %7.2f" % (j, r_lo, r_w, r_hi))
print("sum chi2/ndf: A %.1f  B %.1f  C %.1f" % (sums["A"], sums["B"], sums["C"]))
json.dump(out, open("ups_shape.json", "w", encoding="utf-8"), indent=1)