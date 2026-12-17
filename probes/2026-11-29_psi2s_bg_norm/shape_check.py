# -*- coding: utf-8 -*-
"""psi(2S) background normalisation: is the 32-50 per cent gap the template's linear k or signal in the bands?

Data only, from probes/2026-11-29_resonance_windows/res_hist.npz (OS and SS histograms per cell, 3.44-3.96 GeV
in 5 MeV bins, all pairs of the onia grid).  Three estimates of the background in the window, per cell:

  E1 two bands   B = w_win * 0.5 * (n_lo / w_lo + n_hi / w_hi)          (window twice as wide as each band)
  E2 linear k    B = sum over the window's bins of (k0 + k1 x) * SS     (k fitted outside |m - pole| >= 0.10)
  E3 constant k  B = kbar * SS_window                                    (kbar fitted on the same outside bins)
  E4 linear k on the band totals only (two points): the same straight line the two-band average implies.

Predictions, written before the run:
  D1 E3 and E1 agree within 10 per cent in every cell, because both are local level estimates and the SS shape
     is close to the OS shape outside the core.
  D2 E2 is 20 to 50 per cent below them in cells 2, 7, 12, 17 (|eta| 0.6-1.2, the four the weight NOTE names)
     and within 10 per cent elsewhere.
  D3 in those four cells the OS/SS ratio in the low band exceeds the ratio in the high band by more than 10 per
     cent, i.e. the ratio rises toward the window, which is what a straight line fitted outside gets wrong.

usage: python -B shape_check.py       (CPU, a few seconds)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "probes", "2026-11-29_resonance_windows")
sys.stdout.reconfigure(encoding="utf-8")

WIN = (3.5661, 3.8061)
LOW = (3.4461, 3.5661)
HIGH = (3.8061, 3.9261)
POLE, CORE = 3.68610, 0.10
EDGES = np.arange(3.44, 3.9601, 0.005)
CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]   # (ieta, ipt); cell id = 5*ieta + ipt


def wls(A, y, w):
    M = (A * w[:, None]).T @ A
    u = np.linalg.solve(M, (A * w[:, None]).T @ y)
    cov = np.linalg.inv(M)
    chi2 = float(np.sum(((y - A @ u) ** 2) * w))
    return u, cov, chi2


def main():
    h = dict(np.load(os.path.join(RES, "res_hist.npz")))
    os_h, ss_h = h["os_psi2S"], h["ss_psi2S"]
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    lo, hi = WIN
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    x = (c - mid) / half
    win = (c >= lo) & (c <= hi)
    cl = (c >= LOW[0]) & (c < LOW[1])
    ch = (c > HIGH[0]) & (c <= HIGH[1])
    ctrl = cl | ch
    keep = np.abs(c - POLE) >= CORE
    w_win, w_b = 2.0 * half, LOW[1] - LOW[0]
    print("window %.4f-%.4f (width %.3f), bands width %.3f, %d window bins, %d control bins, %d fit bins"
          % (lo, hi, w_win, w_b, win.sum(), ctrl.sum(), (ctrl & keep).sum()), flush=True)
    out = {}
    print("%4s %5s | %9s %9s %9s | %7s %7s %6s | %7s %7s %6s | %s"
          % ("cell", "n", "E1 2band", "E2 lin-k", "E3 const-k", "k0", "k1", "chi2", "kbar", "chi2c", "E2/E1", "E3/E1"))
    for j, (ie, ip) in enumerate(CELLS):
        cell = 5 * ie + ip
        o, s = os_h[j].astype(np.float64), ss_h[j].astype(np.float64)
        b1 = w_win * 0.5 * (o[cl].sum() / w_b + o[ch].sum() / w_b)
        A = np.vstack([s, x * s]).T
        w = 1.0 / np.clip(o, 1.0, None)
        u, cov, chi2 = wls(A[ctrl], o[ctrl], w[ctrl])
        ndf = int(ctrl.sum() - 2)
        b2 = float(np.sum((u[0] + u[1] * x[win]) * s[win]))
        Ac = np.vstack([s]).T
        uc, covc, chi2c = wls(Ac[ctrl], o[ctrl], w[ctrl])
        ndfc = int(ctrl.sum() - 1)
        b3 = float(uc[0] * s[win].sum())
        # the band totals, as the two-point line would have them
        r_lo = o[cl].sum() / max(s[cl].sum(), 1.0)
        r_hi = o[ch].sum() / max(s[ch].sum(), 1.0)
        out[str(cell)] = {"n": int(ie * 3 + ip - 1), "ieta": int(ie), "ipt": int(ip), "B_E1": b1, "B_E2": b2,
                          "B_E3": b3, "k0": float(u[0]), "k1": float(u[1]), "chi2": chi2, "ndf": ndf,
                          "chi2_ndf": chi2 / ndf, "kbar": float(uc[0]), "chi2c_ndf": chi2c / ndfc,
                          "ratio_low_band": float(r_lo), "ratio_high_band": float(r_hi),
                          "os_window": float(o[win].sum()), "ss_window": float(s[win].sum())}
        print("%4d %5d | %9.1f %9.1f %9.1f | %7.3f %+7.3f %6.2f | %7.3f %7.2f | %5.2f %5.2f"
              % (cell, ie * 3 + ip - 1, b1, b2, b3, u[0], u[1], chi2 / ndf, uc[0], chi2c / ndfc, b2 / b1, b3 / b1))
    # pooled over the twelve cells, as the weight chain's known answer does
    o, s = os_h.sum(axis=0).astype(np.float64), ss_h.sum(axis=0).astype(np.float64)
    A = np.vstack([s, x * s]).T
    w = 1.0 / np.clip(o, 1.0, None)
    u, cov, chi2 = wls(A[ctrl], o[ctrl], w[ctrl])
    b2 = float(np.sum((u[0] + u[1] * x[win]) * s[win]))
    uc, covc, chi2c = wls(np.vstack([s]).T[ctrl], o[ctrl], w[ctrl])
    b1 = w_win * 0.5 * (o[cl].sum() / w_b + o[ch].sum() / w_b)
    b3 = float(uc[0] * s[win].sum())
    print("pooled: k0 %.5f k1 %+.5f chi2/ndf %.3f ; E1 %.1f E2 %.1f E3 %.1f ; E2/E1 %.3f E3/E1 %.3f"
          % (u[0], u[1], chi2 / int(ctrl.sum() - 2), b1, b2, b3, b2 / b1, b3 / b1), flush=True)
    out["pooled"] = {"k0": float(u[0]), "k1": float(u[1]), "chi2_ndf": chi2 / int(ctrl.sum() - 2),
                     "B_E1": b1, "B_E2": b2, "B_E3": b3, "kbar": float(uc[0])}
    json.dump(out, open(os.path.join(HERE, "shape_check.json"), "w"), indent=1)
    print("written shape_check.json", flush=True)


if __name__ == "__main__":
    main()
