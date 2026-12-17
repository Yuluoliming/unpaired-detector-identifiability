# -*- coding: utf-8 -*-
"""Figure: the three candidate fits of the twelve-parameter side (probe).

Reads kbase4.json (A: the frozen family, c and s free, converged), kbase4_Vzh.json (B: c = s = 0), tp_hold_phi.json
(C: c, s at the phi rows' values), tp_bg_scan_Vq_lm.json, tp_bg_scan_Vzh.json; writes
figures/2026-12-04_twelve_parameters_under_the_rule/three_candidates.png.  usage: python -B plot_tp_candidates.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_twelve_parameters_under_the_rule")
BLUE, ORANGE, GREEN, MUTE, SURF, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
A, B, C = J("kbase4.json"), J("kbase4_Vzh.json"), J("tp_hold_phi.json")["runs"]["phi"]
EIGHT = [0, 1, 4, 5, 6, 7, 10, 11]
LAB = ["$a_{g0}$", "$\kappa_{g0}$", "$d_{g0}$", "$\epsilon_{g0}$", "$a_{g1}$", "$\kappa_{g1}$", "$d_{g1}$", "$\epsilon_{g1}$"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8), layout="constrained", facecolor=SURF)
for a in ax:
    a.set_facecolor(SURF)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

tb, sb = np.array(B["theta"])[EIGHT], np.array(B["sigma"][:12])[EIGHT]
x = np.arange(8)
ax[0].axhspan(-1, 1, color=BAND, zorder=0)
ax[0].axhline(0, color=INK2, lw=0.9)
for fit, dx, col, lab, mk in ((A, -0.15, ORANGE, "A: frozen family, c and s free (converged)", "o"), (C, 0.15, GREEN, "C: c, s held at the $\phi$ rows' values", "s")):
    t, s = np.array(fit["theta"])[EIGHT], np.array(fit["sigma"][:12])[EIGHT]
    ax[0].errorbar(x + dx, (t - tb) / sb, s / sb, fmt=mk, color=col, ms=5, lw=1.3, mec=SURF, mew=0.8, label=lab)
ax[0].set_xticks(x)
ax[0].set_xticklabels(LAB)
ax[0].set_ylabel("(value $-$ value of B) / statistical error of B")
ax[0].set_title("(a) the eight readable parameters, against B (c = s = 0)", fontsize=9.5, fontweight="bold", color=INK, loc="left")
ax[0].legend(frameon=False, fontsize=8, loc="lower right")
ax[0].text(0.02, 0.04, "band: $\pm$1 statistical error of B", transform=ax[0].transAxes, fontsize=8, color=INK2)

blocks = ["Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge"]
nrow = [5, 5, 5, 8, 8, 8]
w = 0.26
for i, (fit, col, lab) in enumerate(((A, ORANGE, "A"), (B, BLUE, "B"), (C, GREEN, "C"))):
    v = [float(np.dot(fit["rows"][k], fit["rows"][k])) for k in blocks]
    bars = ax[1].bar(np.arange(6) + (i - 1) * (w + 0.02), v, w, color=col, label=lab)
    for b_, val in zip(bars, v):
        ax[1].text(b_.get_x() + b_.get_width() / 2, val + 0.4, "%.1f" % val, ha="center", fontsize=7, color=INK2)
for i, n in enumerate(nrow):
    ax[1].plot([i - 0.45, i + 0.45], [n, n], color=INK2, lw=1.0, ls="--")
ax[1].set_xticks(np.arange(6))
ax[1].set_xticklabels(["Z mean", "Z variance", "Z charge", "J/$\psi$ mean", "J/$\psi$ variance", "J/$\psi$ charge"], fontsize=8)
ax[1].set_ylabel("sum of squared residuals of the window rows")
ax[1].set_title("(b) which rows close (dashed: the number of rows)", fontsize=9.5, fontweight="bold", color=INK, loc="left")
ax[1].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")

for name, col, lab in (("tp_bg_scan_Vq_lm.json", ORANGE, "A"), ("tp_bg_scan_Vzh.json", BLUE, "B")):
    sc = J(name)
    s = np.array([r["s"] for r in sc["runs"]])
    c2 = np.array([r["chi2"] for r in sc["runs"]])
    o = np.argsort(s)
    base = c2[np.argmin(np.abs(s - 1.0))]
    p = sc["parabola"]
    ax[2].plot(s[o], (c2 - base)[o], "o-", color=col, ms=4.5, lw=1.6, mec=SURF, mew=0.8, label="%s: minimum at %.3f $\pm$ %.3f" % (lab, p["s_min"], p["width"]))
ax[2].axhline(0, color=INK2, lw=0.9)
ax[2].axvline(1.0, color=INK2, lw=0.9, ls="--")
ax[2].set_ylim(-10, 45)
ax[2].set_xlabel("multiplier of the J/$\psi$ window background")
ax[2].set_ylabel("$\chi^2$ of the joint fit $-$ $\chi^2$ at 1")
ax[2].set_title("(c) the J/$\psi$ window asks for more background only in A", fontsize=9.5, fontweight="bold", color=INK, loc="left")
ax[2].legend(frameon=False, fontsize=8, loc="upper center")
fig.suptitle("Twelve-parameter side under the rule: three candidate fits (probe; sandbox numbers)", fontsize=11, fontweight="bold", color=INK)
p = os.path.join(FIG, "three_candidates.png")
fig.savefig(p, dpi=120, facecolor=SURF)
print("wrote", p)
