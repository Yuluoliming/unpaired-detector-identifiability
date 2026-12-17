"""The background shape as a measurement: how far k1 sits from zero, and what switching it off would do.

Panel (a) Z and (b) J/psi: the fitted linear coefficient of the same-sign template in units of its own error, per
cell, with the chi2 cost of forcing it to zero in the title.  Panel (c): the shift of the twelve parameters when the
linear term is switched off, in units of the statistical error -- a lever, not a one-sigma entry, because the
k1 = 0 model is excluded by the data.

Reads data_fit_floor_<res>.json and ksyst_shape_<res>.json, writes
figures/2026-11-29_fit_library/systematic_shape.png.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)
CELLS = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
LAB = ["%s/%s" % (s, g) for s, g in zip(["a", "kappa", "c", "s", "d", "eps"] * 2, ["g0"] * 6 + ["g1"] * 6)]
COL = {"Z": "#3B5BA5", "J": "#E07B1A"}


def load(res):
    bl = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % res), encoding="utf-8"))
    sh = json.load(open(os.path.join(HERE, "ksyst_shape_%s.json" % res), encoding="utf-8"))
    par = np.array(bl["par"], float)
    sd = np.sqrt(np.maximum(np.diag(np.array(bl["cov_sol"], float)), 1e-300))
    n = len(CELLS[res])
    k1 = np.array([par[12 + 4 * k + 3] for k in range(n)])
    s1 = np.array([sd[12 + 4 * k + 3] for k in range(n)])
    return {"chi2": bl["chi2_sol"], "ndf": bl["ndf"], "k1": k1, "s1": s1,
            "entry": np.array(sh["rows"]["k1_zero"]["entry_stat"], float),
            "chi2_zero": sh["rows"]["k1_zero"]["chi2"]}


D = {r: load(r) for r in ("Z", "J")}

fig = plt.figure(figsize=(16.6, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.9], wspace=0.30,
                      left=0.065, right=0.975, top=0.78, bottom=0.20)

for col, res in enumerate(("Z", "J")):
    ax = fig.add_subplot(gs[0, col])
    d = D[res]
    z = d["k1"] / d["s1"]
    x = np.arange(z.size)
    ax.bar(x, z, color=[COL[res] if v > 0 else "#B4453A" for v in z], alpha=0.85, width=0.62)
    ax.axhline(0, color="#1F2937", lw=0.9)
    for xi, v in zip(x, z):
        ax.text(xi, v + (0.55 if v >= 0 else -0.55), "%+.1f" % v, ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8.5, clip_on=False)
    ax.set_xticks(x, ["%d" % c for c in CELLS[res]], fontsize=9.5)
    ax.set_xlabel("cell", fontsize=10)
    if col == 0:
        ax.set_ylabel("fitted k1 / its own error", fontsize=10)
    lim = 1.30 * float(np.max(np.abs(z)))
    ax.set_ylim(-lim, lim)
    ax.grid(alpha=0.25, axis="y")
    ax.set_title("(%s) %s: k1 in units of its error\nk1 = 0 costs chi2 %+.0f (%.0f -> %.0f)"
                 % ("ab"[col], "Z" if res == "Z" else "J/psi", d["chi2_zero"] - d["chi2"],
                    d["chi2"], d["chi2_zero"]), fontsize=10.5, loc="left")

ax = fig.add_subplot(gs[0, 2])
x = np.arange(12)
for i, res in enumerate(("Z", "J")):
    e = D[res]["entry"]
    ax.bar(x + (i - 0.5) * 0.38, e, width=0.36, color=COL[res], alpha=0.9,
           label="Z" if res == "Z" else "J/psi")
    for xi, v in zip(x, e):
        if abs(v) >= 2.5:
            ax.text(xi + (i - 0.5) * 0.38, v + (0.9 if v > 0 else -0.9), "%+.0f" % v,
                    ha="center", va="bottom" if v > 0 else "top", fontsize=8)
ax.axhline(0, color="#1F2937", lw=0.9)
ax.set_xticks(x, LAB, fontsize=8.5, rotation=35, ha="right")
ax.set_ylabel("shift when k1 = 0  (x statistical error)", fontsize=10)
ax.grid(alpha=0.25, axis="y")
ax.legend(fontsize=9.5, frameon=False)
ax.set_title("(c) the shift if the shape were switched off: a lever, not an entry",
             fontsize=10.5, loc="left")
fig.suptitle("The background's linear term is measured by the data, so it is a fitted parameter, not a systematic entry",
             fontsize=12.5, y=0.975)
out = os.path.join(FIG, "systematic_shape.png")
fig.savefig(out, dpi=140)
fig.savefig(os.path.join(HERE, "_shape_preview.png"), dpi=140)
print("wrote", out)
