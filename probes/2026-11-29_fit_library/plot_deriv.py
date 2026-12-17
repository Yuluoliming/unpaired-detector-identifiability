# -*- coding: utf-8 -*-
"""The two halves of the pool give the same kappa derivative and different s, d ones, and that moves the fit.

(a) the window-variance derivative with respect to kappa_g0, cell by cell: the cached table and the two halves of
    the JPG2 pool agree, so this direction is stable;
(b) the same for s_g0: the two halves of one pool disagree in sign, so this direction is sample noise -- s enters
    the shift x*(c cos phi + s sin phi + d), whose linear effect on the variance cancels over phi;
(c) how far the twelve parameters move when the derivative table is recompiled on the JPG2 pool: the even half, the
    odd half and their average, in units of the cached table's sigma;
(d) chi2_sol of the same four fits on the same data.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-11-29_fit_library")
CELLS = ("2", "3", "7", "8", "12", "13", "17", "18")


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def main():
    cur = load("ktheta_v5_J.json")
    ev = load("ktheta_v5_J_jpg2_d.json")
    od = load("ktheta_v5_J_jpg2_d_odd.json")
    fu = load("ktheta_v5_J_jpg2_d_full.json")
    rc = load("data_fit_floor_J_jpg2.json")
    re_ = load("data_fit_floor_J_jpg2d.json")
    ro = load("data_fit_floor_J_jpg2odd.json")
    ra = load("data_fit_floor_J_jpg2avg.json")
    rf = load("data_fit_floor_J_jpg2full.json")

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.45), hspace=0.55, wspace=0.26)

    # (a) kappa_g0, variance
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(CELLS)); wd = 0.27
    for i, (tab, lab, col) in enumerate(((cur, "cached pool", "#9E9E9E"), (ev, "JPG2, even rows", "#1f77b4"),
                                         (od, "JPG2, odd rows", "#ff7f0e"), (fu, "JPG2, every row", "#2ca02c"))):
        v = [1e4 * tab["d"]["1"][c]["var"] for c in CELLS]
        ax.bar(x + (i - 1.5) * wd, v, wd, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(CELLS, rotation=30)
    ax.set_xlabel("cell")
    ax.set_ylabel(r"$10^{4}\,\partial\,\mathrm{var}/\partial\kappa_{g0}$ (GeV$^2$)")
    ax.set_title(r"(a) $\kappa_{g0}$: the same table twice")
    ax.legend(fontsize=8, frameon=False)
    ax.axhline(0, color="k", lw=0.8)

    # (b) s_g0, variance
    ax = fig.add_subplot(gs[0, 1])
    for i, (tab, lab, col) in enumerate(((cur, "cached pool", "#9E9E9E"), (ev, "JPG2, even rows", "#1f77b4"),
                                         (od, "JPG2, odd rows", "#ff7f0e"), (fu, "JPG2, every row", "#2ca02c"))):
        v = [1e4 * tab["d"]["3"][c]["var"] for c in CELLS]
        ax.bar(x + (i - 1.5) * wd, v, wd, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(CELLS, rotation=30)
    ax.set_xlabel("cell")
    ax.set_ylabel(r"$10^{4}\,\partial\,\mathrm{var}/\partial s_{g0}$ (GeV$^2$)")
    ax.set_title(r"(b) $s_{g0}$: the sign changes between halves")
    ax.legend(fontsize=8, frameon=False)
    ax.axhline(0, color="k", lw=0.8)

    # (c) parameter shifts
    ax = fig.add_subplot(gs[1, 0])
    names = rc["names"][:12]
    sig = np.array(rc["sigma_sol"])[:12]
    xs = np.arange(12); wd = 0.27
    for i, (r, lab, col) in enumerate(((re_, "recompiled, even rows", "#1f77b4"),
                                       (ro, "recompiled, odd rows", "#ff7f0e"),
                                       (ra, "average of the halves", "#2ca02c"),
                                       (rf, "recompiled, every row", "#9467bd"))):
        d = (np.array(r["par"])[:12] - np.array(rc["par"])[:12]) / sig
        ax.bar(xs + (i - 1.5) * wd, d, wd, color=col, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace("_", "\\_") for n in names], fontsize=7, rotation=45)
    ax.set_ylabel(r"shift from the cached solution ($\sigma$)")
    ax.set_title("(c) twelve parameters against the cached table")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(1, color="0.6", ls=":", lw=0.8); ax.axhline(-1, color="0.6", ls=":", lw=0.8)
    ax.legend(fontsize=8, frameon=False)

    # (d) chi2
    ax = fig.add_subplot(gs[1, 1])
    labs = ["cached\ntable", "even\nrows", "odd\nrows", "average\nof halves", "every\nrow"]
    chi = [rc["chi2_sol"], re_["chi2_sol"], ro["chi2_sol"], ra["chi2_sol"], rf["chi2_sol"]]
    cols = ["#9E9E9E", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    b = ax.bar(np.arange(5), chi, color=cols)
    for i, v in enumerate(chi):
        ax.text(i, v + 1.5, "%.1f" % v, ha="center", fontsize=8)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(labs)
    ax.set_ylabel(r"$\chi^2$ at the solution (336 rows)")
    ax.set_title("(d) the fitted chi2 for the same data")
    ax.set_ylim(min(chi) - 20, max(chi) + 15)

    fig.suptitle("The J/psi fit keeps its model pool but not, yet, its derivative table", fontsize=12)
    out = os.path.join(FIG, "derivative_table.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
