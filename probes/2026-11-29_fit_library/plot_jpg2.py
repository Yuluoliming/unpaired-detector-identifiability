# -*- coding: utf-8 -*-
"""Figure for the JPG2 pool swap: the mass-cut lesson, the pool moments, and the twelve parameters."""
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
CELLS = [2, 3, 7, 8, 12, 13, 17, 18]
BUG = {"dmean": [0.186, 0.152, 0.197, 0.255, 0.189, 0.149, -0.110, -0.001],
       "dvar": [-2.10, -1.97, -0.05, -0.27, -0.69, -0.76, 5.24, 8.67]}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 110})


def main():
    pol = json.load(open(os.path.join(HERE, "kpool_v5.json"), encoding="utf-8"))
    ref = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    new = json.load(open(os.path.join(HERE, "data_fit_floor_J_jpg2.json"), encoding="utf-8"))
    d100 = [pol["cells"][str(c)]["dmean_first100_MeV"] for c in CELLS]
    dv100 = [pol["cells"][str(c)]["dvar_first100_percent"] for c in CELLS]
    dall = [pol["cells"][str(c)]["dmean_all_MeV"] for c in CELLS]
    dvall = [pol["cells"][str(c)]["dvar_all_percent"] for c in CELLS]
    hv = [pol["cells"][str(c)]["halves_dvar_percent"] for c in CELLS]
    x = np.arange(len(CELLS))
    w = 0.27
    fig, ax = plt.subplots(1, 3, figsize=(17.2, 5.6))

    a = ax[0]
    a.bar(x - w, BUG["dmean"], w, color="#C0504D", label="cut at the window on the generator mass")
    a.bar(x, d100, w, color="#4472C4", label="wide cut, first 100 hi files")
    a.bar(x + w, dall, w, color="#8FAADC", label="wide cut, all 250 files")
    a.axhline(0, color="k", lw=0.6)
    a.axhline(0.15, color="#C0504D", ls="--", lw=1.0)
    a.axhline(-0.15, color="#C0504D", ls="--", lw=1.0)
    a.set_xticks(x)
    a.set_xticklabels(["cell %d" % c for c in CELLS], rotation=30, ha="right")
    a.set_ylabel("model window mean, JPG2 - cached (MeV)")
    a.set_title("(a) the generator-level mass cut was the shift")
    a.legend(fontsize=8.5, loc="upper left")
    a.set_ylim(-0.45, 0.42)

    b = ax[1]
    b.bar(x - w, BUG["dvar"], w, color="#C0504D")
    b.bar(x, dv100, w, color="#4472C4")
    b.bar(x + w, dvall, w, color="#8FAADC")
    b.axhline(0, color="k", lw=0.6)
    b.axhline(1.0, color="#C0504D", ls="--", lw=1.0)
    b.axhline(-1.0, color="#C0504D", ls="--", lw=1.0)
    b.set_xticks(x)
    b.set_xticklabels(["cell %d" % c for c in CELLS], rotation=30, ha="right")
    b.set_ylabel("model window variance, JPG2 / cached - 1 (percent)")
    b.set_title("(b) the same cut made the model too narrow")
    b.set_ylim(-3.2, 9.6)
    b.annotate("cells 17, 18: +5.2 and +8.7 percent with the cut,\n+0.44 and +0.14 percent without it",
               xy=(-0.35, 9.0), fontsize=8.2, ha="left", va="top", color="#C0504D")

    c = ax[2]
    names = [r["name"] for r in new["rows"]]
    sh = [r["shift_over_cached_sigma"] for r in new["rows"]]
    col = ["#4472C4" if abs(v) < 0.2 else "#ED7D31" for v in sh]
    c.bar(np.arange(len(sh)), sh, 0.62, color=col)
    c.axhline(0, color="k", lw=0.6)
    c.axhline(1.0, color="#7F7F7F", ls=":", lw=1.0)
    c.axhline(-1.0, color="#7F7F7F", ls=":", lw=1.0)
    c.set_xticks(np.arange(len(sh)))
    c.set_xticklabels(names, rotation=60, ha="right", fontsize=9)
    c.set_ylabel("parameter shift (cached-pool sigma)")
    c.set_title("(c) the twelve parameters move by at most 0.32 sigma")
    c.set_ylim(-0.55, 0.55)
    for i, v in enumerate(sh):
        c.text(i, v + (0.02 if v >= 0 else -0.045), "%+.2f" % v, ha="center", fontsize=7.5)

    fig.suptitle("The J/psi model pool can be the JPG2 gun pool: what the swap does to the model and to the fit",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "jpg2_pool_swap.png")
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
