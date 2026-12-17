"""Figure for fitexp.json: what each block of J/psi rows costs, and the two scans."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
d = json.load(open(os.path.join(HERE, "fitexp.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), facecolor=SURFACE, gridspec_kw={"wspace": 0.34})
c0 = d["base"]["chi2"]
labs = [("a cell 3 variance row", "variance row\nof cell 3 (1 row)"), ("b all J/psi variance rows", "all variance\nrows (8)"),
        ("c all J/psi charge rows", "all charge\nrows (8)"), ("d all J/psi mean rows", "all mean\nrows (8)")]
v = [c0 - d["X1"][k]["chi2"] for k, _ in labs]
n = [1, 8, 8, 8]
x = np.arange(4)
ax[0].bar(x, v, width=0.55, color=BLUE)
ax[0].bar(x, n, width=0.55, color=MUTED)
for xi, vi, ni in zip(x, v, n):
    ax[0].text(xi, vi + 1.2, "%.1f" % vi, ha="center", fontsize=9, color=INK2)
ax[0].set_xticks(x)
ax[0].set_xticklabels([l for _, l in labs], fontsize=9)
ax[0].set_ylabel("chi2 removed by leaving the rows out")
ax[0].set_title("Leaving J/psi rows out (grey: the rows' own number)", loc="left", fontsize=10.5, fontweight="bold")
for a, key, par, xl, sc, ttl in ((ax[1], "X2", "q0", "constant added to the J/psi model's mean charge (1e-4)", 1e4,
                                  "A common charge offset in J/psi"),
                                 (ax[2], "X3", "f", "f (per cent): variance x (1 + f) for |eta| < 0.6, x (1 - f) for 0.6 to 1.2", 1e2,
                                  "The two |eta| rows of group 0 pulled apart")):
    xs = np.array(d[key][par]) * sc
    ys = np.array([r["chi2"] for r in d[key]["runs"]])
    o = np.argsort(xs)
    a.plot(xs[o], ys[o], "o-", color=ORANGE, lw=2, ms=6)
    b = d[key]["best"]
    a.axhline(c0, color=MUTED, lw=1, ls="--")
    a.annotate("minimum at %.2f +- %.2f\nchi2 lower by %.1f" % (b[0] * sc, b[2] * sc, c0 - b[1]), xy=(b[0] * sc, b[1]),
               xytext=(0.5, 0.82), textcoords="axes fraction", ha="center", fontsize=9, color=INK2,
               arrowprops=dict(arrowstyle="-", color=AXIS))
    a.set_xlabel(xl, fontsize=9)
    a.set_ylabel("chi2 of the joint fit")
    a.set_title(ttl, loc="left", fontsize=10.5, fontweight="bold")
for a in ax:
    a.set_facecolor(SURFACE)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
out = os.path.join(ROOT, "figures", "2026-12-03_fit_v2")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fit_experiments.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
