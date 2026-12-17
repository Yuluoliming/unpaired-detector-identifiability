# -*- coding: utf-8 -*-
"""Three panels: the joint closure with a coherent generator, against the generator it replaces.

(a) the twelve pull widths with the coherent draw (bars) and with the legacy draw (markers), reference 1.0;
(b) the twelve pull means with the +-0.15 band the prediction named;
(c) chi2/ndf of the three variants that were kept (coherent, theta = 0, legacy), reference 1.0.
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


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def main():
    coh = load("kjoint_toy.json")
    leg = load("kjoint_toy_legacy.json")
    th0 = load("kjoint_toy_theta0.json")
    names = [n.replace("_", " ") for n in coh["names"]]
    x = np.arange(12)
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4))

    a = ax[0]
    w = np.array(coh["pull_width"])
    wl = np.array(leg["pull_width"])
    a.bar(x - 0.2, w, 0.4, color="#3b6ea5", label="coherent draw (200 toys)")
    a.plot(x + 0.2, wl, "o", color="#d1743a", ms=6, label="legacy draw (60 toys)")
    a.axhline(1.0, color="k", lw=1.2)
    a.axhspan(0.9, 1.1, color="k", alpha=0.08)
    a.set_xticks(x)
    a.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    a.set_ylabel("pull width (median |pull| / 0.6745)")
    a.set_title("(a) the coherent draw calibrates all but the prior-dominated\nand the c_g0 / kappa_g1 directions")
    a.legend(fontsize=8, loc="upper left")
    a.set_ylim(0, 1.65)
    for k, v in enumerate(w):
        a.text(x[k] - 0.2, v + 0.03, "%.2f" % v, ha="center", fontsize=7.5)

    b = ax[1]
    m = np.array(coh["pull_mean"])
    b.bar(x, m, 0.6, color=["#b03030" if abs(v) > 0.15 else "#6a9955" for v in m])
    b.axhline(0.0, color="k", lw=1.0)
    b.axhspan(-0.15, 0.15, color="k", alpha=0.08)
    b.set_xticks(x)
    b.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    b.set_ylabel("pull mean over 200 toys")
    b.set_title("(b) two means sit at 0.8-0.9 sigma:\nc_g0 up, kappa_g1 down")
    b.set_ylim(-1.05, 1.05)
    for k, v in enumerate(m):
        b.text(x[k], v + (0.04 if v >= 0 else -0.07), "%+.2f" % v, ha="center", fontsize=7.5)

    c = ax[2]
    bins = np.linspace(0.25, 1.15, 46)
    for d, lab, col in ((leg, "legacy draw (median 0.389)", "#d1743a"),
                        (th0, "coherent, theta = 0 (0.918)", "#8a7fc4"),
                        (coh, "coherent, at the solution (0.938)", "#3b6ea5")):
        c.hist(d["chi2_over_ndf"], bins=bins, histtype="step", lw=1.6, color=col, label=lab)
    c.axvline(1.0, color="k", lw=1.2)
    c.set_xlabel("chi2_sol / ndf")
    c.set_ylabel("toys")
    c.set_title("(c) the deficit was the generator, not the estimator")
    c.legend(fontsize=8)

    fig.suptitle("The joint fit on pseudodata: the metric has to be the metric the pseudodata were drawn from",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(FIG, "joint_closure.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()