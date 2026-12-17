"""
The cached J/psi model pool against the JPG2 gun pool, through the same kernel.

Figure: figures/2026-11-29_fit_library/pool_compare.png
 (a) window mean mass, cached minus JPG2, in MeV, per cell; (b) the same for the variance, in percent.
 Unit weights on both sides: this is about the rows, not about the weight recipe.  The statistical error of a
 cell's mean from two million pairs is about 0.02 MeV, far below the line of 1 MeV the prediction used.
usage: python -B plot_kpool.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "figures", "2026-11-29_fit_library", "pool_compare.png")


def main():
    d = json.load(open(os.path.join(HERE, "kpool_compare.json")))
    cells = sorted(int(k) for k in d["cells"])
    dm = [1000.0 * (d["cells"][str(c)]["cached"]["mean"] - d["cells"][str(c)]["jpg2"]["mean"]) for c in cells]
    dv = [100.0 * (d["cells"][str(c)]["cached"]["var"] / d["cells"][str(c)]["jpg2"]["var"] - 1.0) for c in cells]
    x = np.arange(len(cells))
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 7.0))
    g = ax[0]
    g.bar(x, dm, 0.55, color="#3B82F6")
    g.axhline(0.0, color="#374151", lw=1.0)
    g.axhline(1.0, color="#EF4444", ls="--", lw=1.1, label="P1 line, 1 MeV")
    g.axhline(-1.0, color="#EF4444", ls="--", lw=1.1)
    for i, v in enumerate(dm):
        g.annotate("%+.2f" % v, (i, v), textcoords="offset points", xytext=(0, 4 if v >= 0 else -12),
                   ha="center", fontsize=8.5)
    g.set_xticks(x)
    g.set_xticklabels(["cell %d" % c for c in cells])
    g.set_ylabel("cached minus JPG2, mean (MeV)")
    g.set_title("(a) the two pools put the window mean within 0.3 MeV of each other", loc="left")
    g.set_ylim(-1.5, 1.5)
    g.legend(fontsize=8.5, loc="lower left")
    g2 = ax[1]
    g2.bar(x, dv, 0.55, color="#10B981")
    g2.axhline(0.0, color="#374151", lw=1.0)
    g2.axhline(10.0, color="#EF4444", ls="--", lw=1.1, label="P2 line, 10 percent")
    g2.axhline(-10.0, color="#EF4444", ls="--", lw=1.1)
    for i, v in enumerate(dv):
        g2.annotate("%+.2f%%" % v, (i, v), textcoords="offset points", xytext=(0, 4 if v >= 0 else -12),
                    ha="center", fontsize=8.5)
    g2.set_xticks(x)
    g2.set_xticklabels(["cell %d" % c for c in cells])
    g2.set_ylabel("cached / JPG2 - 1, variance (percent)")
    g2.set_title("(b) the variances agree to 1.0 percent: the cached rows are not detector-level", loc="left")
    g2.set_ylim(-12.0, 12.0)
    g2.legend(fontsize=8.5, loc="lower left")
    fig.suptitle("The J/psi model pool the fit uses and the JPG2 gun pool are the same kind of rows", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    print("dmean MeV", ["%+.2f" % v for v in dm])
    print("dvar pct", ["%+.2f" % v for v in dv])


if __name__ == "__main__":
    main()
