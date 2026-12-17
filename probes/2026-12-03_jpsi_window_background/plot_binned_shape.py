"""Figure for binned_shape.json: per-bin pulls in the J/psi window for the two model shapes."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
d = json.load(open(os.path.join(HERE, "binned_shape.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
x = np.array(d["bin_centres"])
cells = [2, 3, 7, 8, 12, 13, 17, 18]
lab = {2: "|eta| < 0.6, pT bin 2", 3: "|eta| < 0.6, pT bin 3", 7: "0.6-1.2, pT bin 2", 8: "0.6-1.2, pT bin 3",
       12: "1.2-1.8, pT bin 2", 13: "1.2-1.8, pT bin 3", 17: "1.8-2.4, pT bin 2", 18: "1.8-2.4, pT bin 3"}
fig, axs = plt.subplots(2, 4, figsize=(16, 6.4), facecolor=SURFACE, sharex=True, sharey=True,
                        gridspec_kw={"wspace": 0.08, "hspace": 0.28})
for a, c in zip(axs.T.ravel(), cells):
    A, B = d["cells"][str(c)]["theta_A"], d["cells"][str(c)]["theta_B"]
    a.axhline(0, color=AXIS, lw=1)
    a.plot(x, A["resid"], "-o", color=BLUE, lw=1.6, ms=3.5, label="baseline core (kappa 0.143, 0.148)")
    a.plot(x, B["resid"], "-o", color=ORANGE, lw=1.6, ms=3.5, label="narrower core (kappa 0.089, 0.123)")
    a.set_title("cell %d: %s" % (c, lab[c]), loc="left", fontsize=10, fontweight="bold")
    a.text(0.03, 0.05, "chi2 / 28:  %.0f   |   %.0f\nflat part b:  %.2f   |   %.2f" % (A["chi2"], B["chi2"], A["b"], B["b"]),
           transform=a.transAxes, fontsize=8.5, color=INK2, va="bottom")
    a.set_facecolor(SURFACE)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
for a in axs[1]:
    a.set_xlabel("pair mass (GeV)")
for a in axs[:, 0]:
    a.set_ylabel("(data - fit) / error, per 10 MeV bin")
axs[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.14), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("The J/psi window bin by bin, signal and flat-part amplitudes free (blue | orange in the insets)",
             x=0.125, y=1.03, ha="left", fontsize=12, fontweight="bold")
out = os.path.join(ROOT, "figures", "2026-12-03_jpsi_window_background")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "binned_shape.png"), dpi=150, facecolor=SURFACE, bbox_inches="tight")
