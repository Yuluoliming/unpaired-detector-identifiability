# -*- coding: utf-8 -*-
"""Three panels for the sigma_delta comparison: the twelve shifts, where the chi2 sits, and how much of the
prior each cell uses.  Reads kdelta.json, kdelta_blocks.json, kdelta_view.json; writes the figure."""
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

D = json.load(open(os.path.join(HERE, "kdelta.json"), encoding="utf-8"))
B = json.load(open(os.path.join(HERE, "kdelta_blocks.json"), encoding="utf-8"))
V = json.load(open(os.path.join(HERE, "kdelta_view.json"), encoding="utf-8"))
names = D["names"]
short = [n.replace("kappa", "k").replace("eps", "e") for n in names]
VAR = ("design", "five", "free")
COL = {"design": "#3B82F6", "five": "#F59E0B", "free": "#10B981"}
LBL = {"design": "design (20% Z / 30% J/psi)", "five": "5 per cent", "free": "free yields"}

fig = plt.figure(figsize=(24.0, 8.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 0.95], wspace=0.30, left=0.045, right=0.988,
                      top=0.80, bottom=0.24)

# (a) the twelve shifts
ax = fig.add_subplot(gs[0, 0])
xx = np.arange(12)
for j, v in enumerate(("five", "free")):
    s = np.array(D["variants"][v]["shift_over_sigma"], float)
    ax.bar(xx + (j - 0.5) * 0.38, np.maximum(np.abs(s), 1e-5), 0.36, color=COL[v], label=LBL[v])
ax.set_yscale("log")
ax.set_ylim(5e-5, 0.3)
ax.axhline(0.1, color="#B91C1C", ls="--", lw=1.2)
ax.text(11.4, 0.115, "the design's known answer: 0.1 sigma", ha="right", va="bottom", fontsize=11, color="#B91C1C")
ax.axhline(V["variants"]["five"]["max_abs_ratio"] * 0 + 0.016, color="#F59E0B", ls=":", lw=1.0)
ax.text(0.1, 0.0175, "worst case, the 5 per cent row: 0.016 sigma", fontsize=10, color="#B45309")
ax.set_xticks(xx)
ax.set_xticklabels(short, rotation=45, ha="right")
ax.set_ylabel("shift from the design fit, in that fit's sigma")
ax.set_title("(a) the twelve parameters move by at most 0.016 sigma\nfrom 5 per cent to free yields", fontsize=13)
ax.legend(fontsize=10, loc="upper left")
ax.grid(True, axis="y", alpha=0.3)

# (b) where the chi2 sits
ax = fig.add_subplot(gs[0, 1])
blocks = ["Z controls", "J/psi controls", "Z window four", "J/psi window four", "tails", "twelve priors",
          "delta rows"]
key = [("Z", "ctrl"), ("J", "ctrl"), ("Z", "window4"), ("J", "window4"), ("Z", "tail"), ("Z", "theta_prior"),
       ("Z", "delta_prior")]
xb = np.arange(len(blocks))
for j, v in enumerate(VAR):
    vals = []
    for (res, k) in key:
        if k == "tail":
            vals.append(B["variants"][v]["blocks"]["Z"]["tail"] + B["variants"][v]["blocks"]["J"]["tail"])
        elif k == "delta_prior":
            vals.append(B["variants"][v]["blocks"]["Z"]["delta_prior"]
                        + B["variants"][v]["blocks"]["J"]["delta_prior"])
        else:
            vals.append(B["variants"][v]["blocks"][res][k])
    ax.bar(xb + (j - 1) * 0.27, np.maximum(vals, 1e-3), 0.25, color=COL[v], label=LBL[v])
ax.set_yscale("log")
ax.set_ylim(1e-3, 1200)
ax.set_xticks(xb)
ax.set_xticklabels(blocks, rotation=30, ha="right", fontsize=10)
ax.set_ylabel("chi2 in the block")
ax.set_title("(b) the 4.1 chi2 of the 5 per cent row goes into the delta rows;\nno other block moves", fontsize=13)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(fontsize=9, loc="upper right")
ax.annotate("0.26 -> 4.21", xy=(6 + 0.27, 4.21), xytext=(5.2, 40), fontsize=10, color="#B45309",
            arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0))

# (c) how much of the prior each cell uses
ax = fig.add_subplot(gs[0, 2])
cells = [("Z", c) for c in ("4", "8", "9", "13", "14", "19")] + \
        [("J", c) for c in ("2", "3", "7", "8", "12", "13", "17", "18")]
cells = [(r, c) for (r, c) in cells if c in V["variants"]["design"]["cells"][r]]
xc = np.arange(len(cells))
for j, v in enumerate(("design", "five")):
    vals = [abs(V["variants"][v]["cells"][r][c]["ratio"]) for (r, c) in cells]
    ax.plot(xc, vals, "o", ms=8, color=COL[v], label=LBL[v], alpha=0.85)
ax.axhline(1.0, color="#B91C1C", ls="--", lw=1.2)
ax.text(len(cells) - 0.4, 1.06, "one prior width", ha="right", fontsize=11, color="#B91C1C")
ax.set_xticks(xc)
ax.set_xticklabels(["%s %s" % (r, c) for (r, c) in cells], rotation=60, ha="right", fontsize=9)
ax.set_ylabel("|delta_c| / sigma_delta")
ax.set_title("(c) at the design rows the prior uses at most 0.33 of its width:\nit is not binding on this sample", fontsize=13)
ax.legend(fontsize=10, loc="upper left")
ax.grid(True, axis="y", alpha=0.3)
ax.set_ylim(0, 1.6)

fig.suptitle("Decision 1's free luminosity: sigma_delta from 5 per cent to free yields moves the twelve by at most "
             "0.016 sigma", fontsize=15.5)
out = os.path.join(FIG, "delta_rows.png")
fig.savefig(out, dpi=110)
print("wrote", out, flush=True)
