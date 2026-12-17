# -*- coding: utf-8 -*-
"""Figure: the pass rate of each peak alone under the rule, by cell and by the sign of D (probe; data only).

Reads ni_pass_table.json -> figures/2026-12-04_network_interpolation/pass_rate_by_cell.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-12-04_network_interpolation")
BLUE, ORANGE, SURF, INK, INK2, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ETA = ("0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")


def main():
    os.makedirs(FIG, exist_ok=True)
    t = json.load(open(os.path.join(HERE, "ni_pass_table.json"), encoding="utf-8"))
    cells = t["cells"]
    x = np.arange(len(cells))
    lab = ["%s\n%s" % (ETA[k // 2], "8-15 GeV" if k % 2 == 0 else "15-40 GeV") for k in range(len(cells))]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, layout="constrained")
    fig.patch.set_facecolor(SURF)
    for a, key, title in ((ax[0], "D_negative", "muons bending towards each other  ($D = \\varphi(\\mu^-) - \\varphi(\\mu^+) < 0$)"),
                          (ax[1], "D_positive", "muons bending apart  ($D > 0$)")):
        a.set_facecolor(SURF)
        a.grid(True, axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, labelsize=8)
        for (res, col, dx, name) in (("Jpsi", BLUE, -0.08, "J/$\\psi$"), ("psi2S", ORANGE, +0.08, "$\\psi$(2S)")):
            r = t["resonances"][res]
            y, e, u = np.array(r["rate_%s_by_cell" % key]), np.array(r["error_%s_by_cell" % key]), np.array(r["used_%s_by_cell" % key])
            a.errorbar(x + dx, y, yerr=e, fmt="o", ms=5, color=col, elinewidth=1.4, label="%s, measured" % name, zorder=3)
            diff = np.abs(u - y) > 1e-9
            if diff.any():
                a.plot((x + dx)[diff], u[diff], ls="none", marker="o", ms=9, mfc="none", mec=col, mew=1.5, label="%s, value used (error above 0.03, or above 1)" % name, zorder=4)
        a.set_xticks(x)
        a.set_xticklabels(lab)
        a.set_title(title, fontsize=10, color=INK, loc="left")
        a.set_xlabel("cell: mean $|\\eta|$ of the two muons (upper line) and their mean $p_T$ (lower line)", fontsize=8.5, color=INK2)
        a.legend(fontsize=8, frameon=False, loc="lower left")
    ax[0].set_ylabel("fraction of the peak's pairs with two global tracks", fontsize=9, color=INK2)
    ax[0].set_ylim(0.3, 1.1)
    fig.suptitle("Pass rate of the peak alone under the rule 'both muons have a global track' (core minus side bands; data)", fontsize=10.5, color=INK, x=0.01, ha="left")
    p = os.path.join(FIG, "pass_rate_by_cell.png")
    fig.savefig(p, dpi=140, facecolor=SURF)
    print(p)


if __name__ == "__main__":
    main()
