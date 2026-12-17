# -*- coding: utf-8 -*-
"""Figure for kreport.json: what the data determine in the joint twelve-parameter fit."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "data_report.png")
D = json.load(open(os.path.join(HERE, "kreport.json"), encoding="utf-8"))
SHORT = {"a_g0": "a0", "kappa_g0": "k0", "c_g0": "c0", "s_g0": "s0", "d_g0": "d0", "eps_g0": "e0",
         "a_g1": "a1", "kappa_g1": "k1", "c_g1": "c1", "s_g1": "s1", "d_g1": "d1", "eps_g1": "e1"}
NAMES = D["names"]
TH = (0.316, 0.949)

fig = plt.figure(figsize=(24.0, 7.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.06, 1.34], wspace=0.30, left=0.045, right=0.988,
                      top=0.845, bottom=0.155)

# (a) rho per parameter
ax = fig.add_subplot(gs[0, 0])
x = np.arange(12)
w = 0.38
ax.axhspan(1e-3, TH[0], color="#54A24B", alpha=0.10)
ax.axhspan(TH[0], TH[1], color="#F58518", alpha=0.10)
ax.axhspan(TH[1], 3e1, color="#9E9E9E", alpha=0.16)
ax.bar(x - w / 2, D["rho"], w, color="#4C78A8", label="posterior (prior rows in)")
ax.bar(x + w / 2, D["rho_data"], w, color="#F58518", alpha=0.85, label="data only (prior rows out)")
ax.set_yscale("log")
ax.set_ylim(2.5e-2, 1.2e1)
ax.axhline(TH[0], color="#2E7D32", ls="--", lw=1.2)
ax.axhline(TH[1], color="#666666", ls="--", lw=1.2)
box = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.6)
ax.text(11.45, TH[0] * 1.06, "data determined at 0.316", ha="right", va="bottom", fontsize=10,
        color="#2E7D32", bbox=box)
ax.text(11.45, TH[1] * 0.94, "back at the prior at 0.949", ha="right", va="top", fontsize=10,
        color="#555555", bbox=box)
ax.set_xticks(x)
ax.set_xticklabels([SHORT[n] for n in NAMES], rotation=45, ha="right", fontsize=11)
ax.set_ylabel("sigma / prior width", fontsize=11)
ax.set_title("(a) each parameter: six are data determined, and eps is\nthe one the data alone cannot hold at all", fontsize=12.5)
ax.legend(fontsize=9.5, loc="upper left", framealpha=0.9)

# (b) correlation matrix
ax = fig.add_subplot(gs[0, 1])
C = np.array(D["corr"], float)
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(12):
    for j in range(12):
        v = C[i, j]
        if i == j:
            continue
        if abs(v) >= 0.25:
            ax.text(j, i, "%+.2f" % v, ha="center", va="center", fontsize=7.2,
                    color="white" if abs(v) > 0.62 else "#222222")
ax.set_xticks(range(12))
ax.set_yticks(range(12))
ax.set_xticklabels([SHORT[n] for n in NAMES], rotation=90, fontsize=9.5)
ax.set_yticklabels([SHORT[n] for n in NAMES], fontsize=9.5)
ax.set_title("(b) the twelve are not independent: c_g1 and s_g1\nmove together at +0.85", fontsize=12.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="correlation")

# (c) eigen directions
ax = fig.add_subplot(gs[0, 2])
ep = np.array([d["sqrt_lambda"] for d in D["eig_posterior"]], float)
ed = np.array([d["sqrt_lambda"] for d in D["eig_data"]], float)
xi = np.arange(12)
ax.axhspan(3e-3, TH[0], color="#54A24B", alpha=0.10)
ax.axhspan(TH[0], TH[1], color="#F58518", alpha=0.10)
ax.axhspan(TH[1], 3e1, color="#9E9E9E", alpha=0.16)
ax.plot(xi, ep, "o-", color="#4C78A8", ms=7, lw=1.6, label="posterior")
ax.plot(xi, ed, "s--", color="#F58518", ms=6, lw=1.4, alpha=0.9, label="data only")
ax.set_yscale("log")
ax.set_ylim(1.5e-2, 1.2e1)
ax.axhline(TH[0], color="#2E7D32", ls="--", lw=1.2)
ax.axhline(TH[1], color="#666666", ls="--", lw=1.2)
lab = ["+".join(SHORT[a] for a, _ in d["top"][:2]) for d in D["eig_posterior"]]
ax.set_xticks(xi)
ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=10.0)
ax.set_ylabel("sqrt(lambda): this direction's sigma, in prior widths", fontsize=11)
ax.set_xlabel("eigen-direction, most determined first", fontsize=11)
ax.set_title("(c) seven combinations the data determine, five they do not;\n"
             "the last three come back only when the priors are in", fontsize=12.5)
ax.legend(fontsize=9.5, loc="upper left", framealpha=0.9)
ax.grid(axis="y", alpha=0.25)

fig.suptitle("Six parameters and seven combinations: what the joint twelve-parameter fit leaves to the data "
             "(Z and J/psi together, chi2 615.97 / 508)", fontsize=15.0, y=0.962)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=105)
print("wrote", OUT)
print("posterior rho", np.round(D["rho"], 3).tolist())
print("data-only rho", np.round(D["rho_data"], 3).tolist())
print("directions data-determined: posterior", D["n_directions_data_posterior"], "data only",
      D["n_directions_data_only"])
