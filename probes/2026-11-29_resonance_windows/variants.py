# -*- coding: utf-8 -*-
"""How far from a linear k are psi(2S) and Upsilon(1S)?  Profile OS/SS across the range, then fit k on the
two control bands with a linear and a quadratic form."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
RES = {"psi2S": {"pole": 3.68610, "edges": np.arange(3.44, 3.9601, 0.005), "core": 0.10,
                 "windows": (0.06, 0.0925, 0.12)},
       "Ups1S": {"pole": 9.46030, "edges": np.arange(8.55, 10.5501, 0.02), "core": 0.30,
                 "windows": (0.20, 0.30, 0.37)}}
CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]
h = dict(np.load(os.path.join(HERE, "res_hist.npz")))


def wls(A, y, w):
    M = (A * w[:, None]).T @ A
    u = np.linalg.solve(M, (A * w[:, None]).T @ y)
    cov = np.linalg.inv(M)
    chi2 = float(np.sum(((y - A @ u) ** 2) * w))
    return u, cov, chi2


def profile(name, rows):
    r = RES[name]
    e = r["edges"]
    c = 0.5 * (e[1:] + e[:-1])
    os_h = h["os_" + name][rows].sum(axis=0)
    ss_h = h["ss_" + name][rows].sum(axis=0)
    w = 10 if name == "psi2S" else 4
    print("== %s, %s cells: OS/SS in %d-bin groups, and a linear fit to them" % (name, "ipt1" if rows == [0, 3, 6, 9] else "ipt2-3", w))
    kk = np.where(ss_h > 0, os_h / np.maximum(ss_h, 1), np.nan)
    for i in range(0, c.size - w + 1, w):
        print("   %7.4f  OS %8.0f  SS %8.0f  k %.4f" % (c[i:i + w].mean(), os_h[i:i + w].sum(),
                                                         ss_h[i:i + w].sum(), np.nansum(os_h[i:i + w]) / max(np.sum(ss_h[i:i + w]), 1)))
    for half in r["windows"]:
        lo, hi = r["pole"] - half, r["pole"] + half
        width = hi - lo
        band = (c >= lo) & (c <= hi)
        clo = (c >= lo - width) & (c < lo)
        chi = (c > hi) & (c <= hi + width)
        x = (c - 0.5 * (lo + hi)) / (0.5 * width)
        for order in (1, 2):
            keep = clo | chi
            cols = [ss_h] + [x ** j * ss_h for j in range(1, order + 1)]
            A = np.vstack(cols)[:, keep].T
            u, cov, chi2 = wls(A, os_h[keep], 1.0 / np.clip(os_h[keep], 1.0, None))
            ndf = int(keep.sum() - A.shape[1])
            print("   half %.4f order %d: k0 %.4f +- %.4f  k1 %+.4f  chi2/ndf %.2f (%d)"
                  % (half, order, u[0], np.sqrt(cov[0][0]), u[1] if order >= 1 else 0,
                     chi2 / max(ndf, 1), ndf))


IDS = {"ipt1": [0, 3, 6, 9], "ipt23": [1, 2, 4, 5, 7, 8, 10, 11]}
for name in RES:
    for tag, rows in IDS.items():
        profile(name, rows)
