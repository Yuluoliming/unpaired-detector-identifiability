"""Figure for floor_test_by_fable.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
d = json.load(open(os.path.join(HERE, "floor_test_by_fable.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL = {"none": MUTED, "W1": "#2a78d6", "W2": "#eb6834"}
LAB = {"none": "cut on generator pT (as now)", "W1": "cut after the kernel, weights clamped (W1)",
       "W2": "cut after the kernel, second weight choice (W2)"}
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), facecolor=SURFACE, gridspec_kw={"wspace": 0.3})
floors = [0.0, 0.0005, 0.00267]
x = np.arange(3)
for i, t in enumerate(("none", "W1", "W2")):
    chi = [d["%g_%s" % (f, t)]["chi2"] for f in floors]
    ax[0].bar(x + (i - 1) * 0.26, chi, width=0.24, color=COL[t], label=LAB[t])
    for xi, c in zip(x + (i - 1) * 0.26, chi):
        ax[0].text(xi, c + 4, "%.0f" % c, ha="center", fontsize=8, color=INK2)
    for j, (k, a) in enumerate(((5, ax[1]), (11, ax[2]))):
        v = [d["%g_%s" % (f, t)]["theta_over_prior"][k] for f in floors]
        a.plot(x, v, "o-", color=COL[t], lw=2, ms=7)
        a.text(x[0] - 0.08, v[0], "%+.1f" % v[0], ha="right", va="center", fontsize=9, color=COL[t])
ax[0].set_ylim(400, 670)
ax[0].set_ylabel("chi2 of the J/psi block (336 degrees of freedom)")
ax[0].set_title("chi2", loc="left", fontsize=11, fontweight="bold")
ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, -0.42), frameon=False, fontsize=9)
for a, nm in ((ax[1], "eps_g0"), (ax[2], "eps_g1")):
    a.axhline(0, color=AXIS, lw=1)
    a.set_ylim(-1.2, 6.6)
    a.set_xlim(-0.6, 2.3)
    a.set_ylabel("%s / prior width" % nm)
    a.set_title(nm, loc="left", fontsize=11, fontweight="bold")
for a in ax:
    a.set_facecolor(SURFACE)
    a.set_xticks(x)
    a.set_xticklabels(["no floor", "0.5 MeV", "2.67 MeV\n(adopted)"])
    a.set_xlabel("floor on the window-mean rows")
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
out = os.path.join(ROOT, "figures", "2026-12-03_jpsi_step_after_kernel")
fig.savefig(os.path.join(out, "floor_test.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
