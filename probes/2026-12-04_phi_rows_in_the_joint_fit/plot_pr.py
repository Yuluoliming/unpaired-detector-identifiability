# -*- coding: utf-8 -*-
"""Figure of the joint fit with the phi rows: residuals against phi and chi2 per row by block (probe).
usage: python -B plot_pr.py  -> figures/2026-12-04_phi_rows_in_the_joint_fit/phi_rows_in_the_fit.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_phi_rows_in_the_joint_fit")
os.makedirs(OUT, exist_ok=True)
F = json.load(open(os.path.join(HERE, "pr_like_fit.json"), encoding="utf-8"))
R = np.load(os.path.join(HERE, "pr_like_fit.npz"))["rows"]
COL = {0: "#2a78d6", 1: "#eb6834", 2: "#7b5bd6", 3: "#1baf7a"}
INK, MUTED = "#1f2328", "#6b7280"
PHI = -180.0 + 30.0 * (np.arange(12) + 0.5)

fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.2))
z, j = R[R[:, 0] == 0], R[R[:, 0] == 1]
a = ax[0, 0]
for cell in np.unique(z[:, 1]):
    for cls in np.unique(z[z[:, 1] == cell][:, 3]):
        s = z[(z[:, 1] == cell) & (z[:, 3] == cls)]
        s = s[np.argsort(s[:, 2])]
        a.plot(PHI[s[:, 2].astype(int)], 1e3 * (s[:, 5] - s[:, 8]), color=COL[int(cls)], lw=1.4, alpha=0.85)
for cls, lab in ((0, "class 0: both |eta| < 1.2"), (1, "class 1: mu+ barrel, mu- endcap"), (2, "class 2: mu+ endcap, mu- barrel"), (3, "class 3: both |eta| >= 1.2")):
    a.plot([], [], color=COL[cls], lw=2, label=lab)
a.axhline(0, color=MUTED, lw=0.8)
a.set_title("Z: window mean mass, data minus fitted model, one line per (cell, class)", fontsize=10, color=INK)
a.set_xlabel("phi of the positive muon (degrees)")
a.set_ylabel("MeV")
a.legend(fontsize=8, frameon=False)
for a, col, unit, scale, name in ((ax[0, 1], 5, "MeV", 1e3, "window mean mass"), (ax[1, 0], 7, "1e-4 / GeV", 1e4, "charge statistic Q")):
    for i, cell in enumerate(np.unique(j[:, 1])):
        s = j[j[:, 1] == cell]
        s = s[np.argsort(s[:, 2])]
        a.plot(PHI[s[:, 2].astype(int)], scale * (s[:, col] - s[:, col + 3]), color=plt.cm.viridis(i / 7.0), lw=1.4, label="cell %d" % cell)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_title("J/psi: %s, data minus fitted model, one line per cell" % name, fontsize=10, color=INK)
    a.set_xlabel("phi of the positive muon (degrees)")
    a.set_ylabel(unit)
    a.legend(fontsize=7, frameon=False, ncol=4)
a = ax[1, 1]
keys = [k for k in F["blocks"] if "control" not in k and "count" not in k and "window" not in k]
val = [F["blocks"][k][0] / F["blocks"][k][1] for k in keys]
a.barh(range(len(keys)), val, color="#2a78d6", height=0.6)
for i, k in enumerate(keys):
    a.text(val[i], i, "  %.0f / %d rows" % tuple(F["blocks"][k]), va="center", fontsize=8, color=INK)
a.set_yticks(range(len(keys)))
a.set_yticklabels(keys, fontsize=8)
a.invert_yaxis()
a.axvline(1.0, color=MUTED, lw=0.8)
a.set_xscale("log")
a.set_xlabel("chi2 per row (each group's rows alone, with their own covariance)")
a.set_title("Which rows the twelve-parameter family describes", fontsize=10, color=INK)
for a in ax.ravel():
    a.spines[["top", "right"]].set_visible(False)
    a.grid(color="#e5e7eb", lw=0.6)
    a.set_axisbelow(True)
fig.suptitle("Twelve-parameter joint fit of J/psi and Z with the phi rows of the frozen text (probe; sandbox numbers): chi2 %.0f for %d rows, 64 parameters"
             % (F["chi2"], F["nrow"]), fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(OUT, "phi_rows_in_the_fit.png"), dpi=150)
print(os.path.join(OUT, "phi_rows_in_the_fit.png"))
