"""The systematic table as a figure: which knob moves which parameter, and how the tiers change.

Panels: (a) Z and (b) J/psi heat maps of the one-sigma systematic entry of every source in units of that
parameter's statistical error (signed: blue = the parameter moves down when the knob goes up); (c) and (d) the
tier statement: the data-only rho (circle) and the rho once the systematics are added in quadrature (bar), with the
two lines 0.316 (data) and 0.949 (back to the prior) that the project adopted on 2026-11-26.

Reads ksyst_table.json, writes figures/2026-11-29_fit_library/systematic_table.png.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
T = json.load(open(os.path.join(HERE, os.environ.get("KSYST_OUT", "ksyst_table.json")), encoding="utf-8"))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)
NAMES = T["Z"]["names"]
SHORT = ["a", "kappa", "c", "s", "d", "eps"] * 2
LAB = ["%s/%s" % (s, g) for s, g in zip(SHORT, ["g0"] * 6 + ["g1"] * 6)]
SRC = ["floor", "bg_stat", "bg_method", "bg_shape", "weight", "pool", "deriv", "charge", "tail",
       "low_tail", "eps", "yield", "truth", "class", "u_boundary"]
SRCLAB = {"floor": "window mean floor", "bg_stat": "background (sB)", "bg_method": "background method",
          "weight": "model weight (v5)", "pool": "model pool (JPG2)", "deriv": "derivative table",
           "bg_shape": "background shape (k2)",
          "charge": "charge row", "tail": "signal tail",
           "low_tail": "low-mass tail (core-wide)",
          "eps": "energy loss (3 MeV)", "yield": "yield prior",
           "truth": "truth inputs (spectrum)",
           "class": "response classes (a, c, d)", "u_boundary": "U boundary (25 vs 30 GeV)"}

fig = plt.figure(figsize=(16.4, 11.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.34,
                      left=0.115, right=0.985, top=0.90, bottom=0.07)

for col, (res, colr) in enumerate((("Z", "#3B5BA5"), ("J", "#E07B1A"))):
    ax = fig.add_subplot(gs[0, col])
    rows = [s for s in SRC if np.any(np.abs(np.array(T[res]["entries_sigma0"][s])) > 1e-12)]
    M = np.array([T[res]["entries_sigma0"][s] for s in rows])
    vmax = max(3.0, float(np.max(np.abs(M))))
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if abs(M[i, j]) >= 0.05:
                ax.text(j, i, "%+.1f" % M[i, j], ha="center", va="center", fontsize=8.5,
                        color="white" if abs(M[i, j]) > 0.55 * vmax else "#1F2937")
    ax.set_xticks(range(12), LAB, fontsize=9.5)
    ax.set_yticks(range(len(rows)), [SRCLAB[s] for s in rows], fontsize=9.5)
    ax.set_title("(%s) %s: one-sigma entry of each source, in units of the statistical error" %
                 ("a" if res == "Z" else "b", "Z" if res == "Z" else "J/psi"), fontsize=12, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.015)
    cb.set_label("shift / stat. error", fontsize=8.5, labelpad=2)
    cb.ax.tick_params(labelsize=8.5)

    ax2 = fig.add_subplot(gs[1, col])
    stat = np.array(T[res]["sigma"]) / np.array(
        [0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
    tot = np.array(T[res]["total_abs"]) / np.array(
        [0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
    x = np.arange(12)
    ax2.bar(x, tot, color=colr, alpha=0.35, edgecolor=colr, label="statistics + systematics")
    ax2.plot(x, stat, "o", color="#1F2937", ms=5.5, label="statistics only")
    for thr, txt in ((0.316, "data-determined at 0.316"), (0.949, "back to the prior at 0.949")):
        ax2.axhline(thr, color="#6B7280", ls="--", lw=1.1)
        ax2.text(11.6, thr * 1.06, txt, ha="right", va="bottom", fontsize=8.5, color="#374151")
    ax2.set_yscale("log")
    ax2.set_ylim(0.02, 6.0)
    ax2.set_xticks(x, LAB, fontsize=9.5)
    ax2.set_ylabel("error / prior width", fontsize=10)
    ax2.set_title("(%s) %s: what the tiers become when the systematics are added" %
                  ("c" if res == "Z" else "d", "Z" if res == "Z" else "J/psi"), fontsize=12, loc="left")
    ax2.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax2.grid(axis="y", alpha=0.25)

fig.suptitle("The systematic table: the model chain fixes kappa_g0 and a_g0, the background method sets "
             "the floor, and the shape adds to kappa_g1", fontsize=14.0, y=0.965)
p = os.environ.get("KSYST_FIG", os.path.join(FIG, "systematic_table.png"))
fig.savefig(p, dpi=110)
print("wrote", p, os.path.getsize(p))
