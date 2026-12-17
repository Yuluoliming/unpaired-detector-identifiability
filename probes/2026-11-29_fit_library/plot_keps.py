# -*- coding: utf-8 -*-
"""Three panels for the energy-loss prior study: how sigma(a) scales with the prior width, where eps lands, and
how far the twelve move.  Reads keps.json; writes figures/2026-11-29_fit_library/eps_prior.png."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
sys.stdout.reconfigure(encoding="utf-8")

D = json.load(open(os.path.join(HERE, "keps.json"), encoding="utf-8"))
names = D["names"]
short = [n.replace("kappa", "k").replace("eps", "e") for n in names]
VAR = ("design", "tight", "free")
COL = {"design": "#3B82F6", "tight": "#F59E0B", "free": "#10B981"}
LBL = {"design": "design, 3 MeV", "tight": "1 MeV", "free": "no prior"}
sig_a = {v: np.array(D["sigma_a_variants"][v], float) for v in VAR}
eps = {v: np.array(D["eps_theta_variants"][v], float) for v in VAR}
sige = {v: np.array([D["variants"][v]["sigma_theta"][5], D["variants"][v]["sigma_theta"][11]], float) for v in VAR}
TH = np.array(D["theta_design"], float)
SG = np.array(D["sigma_at_design"], float)

fig = plt.figure(figsize=(24.0, 8.0))
gs = fig.add_gridspec(1, 3, width_ratios=[0.78, 1.02, 1.35], wspace=0.26, left=0.05, right=0.988,
                      top=0.80, bottom=0.20)

# (a) sigma(a) against the prior width
ax = fig.add_subplot(gs[0, 0])
x = np.arange(2)
for j, v in enumerate(VAR):
    ax.bar(x + (j - 1) * 0.27, sig_a[v] * 1e4, 0.25, color=COL[v], label=LBL[v],
           edgecolor="black", linewidth=0.4)
for j, v in enumerate(VAR):
    for i in range(2):
        ax.text(x[i] + (j - 1) * 0.27, sig_a[v][i] * 1e4 + 0.15, "%.2f" % (sig_a[v][i] * 1e4),
                ha="center", va="bottom", fontsize=9.5, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(["a_g0", "a_g1"])
ax.set_ylabel("sigma(a), in units of 1e-4")
ax.set_ylim(0, 11.0)
ax.set_title("(a) sigma(a) without the eps prior:\n+57 per cent on a_g0, +94 per cent on a_g1")
ax.legend(loc="upper left", fontsize=9.5, frameon=True)

# (b) where eps lands
ax = fig.add_subplot(gs[0, 1])
ax.axhspan(-3.0, 3.0, color="#93C5FD", alpha=0.25, lw=0)
ax.axhline(0.0, color="black", lw=1.0)
ylab = ["eps_g0", "eps_g1"]
for j, v in enumerate(VAR):
    ax.errorbar(eps[v] * 1e3, np.arange(2) + (j - 1) * 0.22, xerr=sige[v] * 1e3, fmt="o", ms=6,
                color=COL[v], ecolor=COL[v], elinewidth=1.4, capsize=4, label=LBL[v])
for j, v in enumerate(VAR):
    for i in range(2):
        _mm = eps[v][i] * 1e3
        _lab = "0.00 mm" if abs(_mm) < 0.005 else "%+.2f mm" % _mm
        ax.text(eps[v][i] * 1e3, i + (j - 1) * 0.22 + 0.075, _lab,
                ha="center", va="bottom", fontsize=8.5, color=COL[v])
ax.set_yticks(np.arange(2))
ax.set_yticklabels(ylab)
ax.set_xlabel("eps, in mm of mass shift")
ax.set_xlim(-16.0, 16.0)
ax.set_ylim(-0.55, 1.6)
ax.set_title("(b) the data put eps at zero, not the prior:\n0.04 sigma away, and the 1 MeV row agrees to 0.01 sigma")
ax.text(-15.4, 1.45, "the shaded band is the design prior, +-3 MeV", fontsize=9.5, color="#374151")
ax.legend(loc="lower right", fontsize=9.5, frameon=True)

# (c) the twelve shifts
ax = fig.add_subplot(gs[0, 2])
xx = np.arange(12)
wd = 0.38
for j, v in enumerate(("tight", "free")):
    s = np.array(D["variants"][v]["shift_over_sigma"], float)
    ax.bar(xx + (j - 0.5) * wd, s, wd - 0.04, color=COL[v], label=LBL[v], edgecolor="black", linewidth=0.3)
for y, c, ls in ((0.3, "#B91C1C", "--"), (-0.3, "#B91C1C", "--"), (1.0, "#6B7280", ":"), (-1.0, "#6B7280", ":")):
    ax.axhline(y, color=c, ls=ls, lw=1.1)
ax.set_xticks(xx)
ax.set_xticklabels(short, rotation=45, ha="right")
ax.set_ylabel("shift from the design fit, in its sigma")
ax.set_ylim(-1.25, 0.92)
ax.set_title("(c) only eps and the two a's move (up to 0.87 sigma);\nthe other nine stay inside 0.10 sigma")
ax.axhspan(-0.3, 0.3, color="#F3F4F6", zorder=0)
ax.text(0.05, 0.315, "0.3 sigma", ha="left", va="bottom", fontsize=9.5, color="#B91C1C")
ax.text(0.05, 0.80, "freeing the prior is worth chi2 0.043", ha="left", va="center", fontsize=9.5, color="#374151")
ax.legend(loc="lower left", fontsize=9.5, frameon=True)

fig.suptitle("The 3 MeV energy-loss prior is load bearing for the two a's: removing it widens sigma(a) by 57 and 94 "
             "per cent and leaves the fit unchanged", fontsize=15.5)
fig.savefig(os.path.join(FIG, "eps_prior.png"), dpi=150)
print("wrote", os.path.join(FIG, "eps_prior.png"), flush=True)
print("sigma(a) design/tight/free", {v: (sig_a[v] * 1e4).round(3).tolist() for v in VAR})
print("rho a-eps", {v: D["variants"][v]["rho_a_eps"] for v in VAR})
