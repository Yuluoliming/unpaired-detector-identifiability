# -*- coding: utf-8 -*-
"""Figure: the joint closure's two pull offsets, the prior-row prediction, and what survives the priors."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-11-29_fit_library")


def main():
    a = json.load(open(os.path.join(HERE, "kjoint_toy_stage.json"), encoding="utf-8"))
    k = json.load(open(os.path.join(HERE, "kja.json"), encoding="utf-8"))
    c = json.load(open(os.path.join(HERE, "kjoint_toy_center.json"), encoding="utf-8"))
    names = [n.replace("kappa", "$\\kappa$").replace("eps", "$\\epsilon$") for n in a["names"]]
    meas = np.array(a["pull_mean"])
    prior = np.array(k["prior_term"])
    centre = np.array(c["pull_mean"])
    n = 12
    x = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    w = 0.27
    ax.bar(x - w, meas, w, color="#3B82F6", label="measured at the adopted truth")
    ax.bar(x, prior, w, color="#F59E0B", label="prior rows alone, exact")
    ax.bar(x + w, centre, w, color="#10B981", label="measured with the twelve priors centred")
    ax.axhline(0.0, color="#374151", lw=1.0)
    ax.axhline(1.0, color="#9CA3AF", ls=":", lw=1.0)
    ax.axhline(-1.0, color="#9CA3AF", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=10)
    ax.set_ylabel("pull mean  (units of the fitted sigma)")
    ax.set_title("(a) the prior-row term explains d_g0 fully, and about half of c_g0 and $\\kappa_{g1}$", fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(-1.25, 1.25)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    res = meas - prior
    col = ["#EF4444" if abs(v) > 0.3 else "#94A3B8" for v in res]
    ax.bar(x, res, 0.6, color=col)
    ax.axhline(0.0, color="#374151", lw=1.0)
    ax.axhspan(-1.0, 1.0, color="#E5E7EB", alpha=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=10)
    ax.set_ylabel("measured minus the prior-row term")
    ax.set_title("(b) what the priors do not explain: +0.40 for c_g0, -0.57 for $\\kappa_{g1}$", fontsize=11)
    ax.set_ylim(-0.75, 0.75)
    ax.grid(axis="y", alpha=0.25)
    for kk in (2, 7):
        ax.annotate("%+.2f" % res[kk], (x[kk], res[kk]), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9)

    fig.suptitle("The joint closure on pseudodata: the twelve priors carry part of the two pull offsets, the rest is the estimator",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, "joint_bias.png")
    fig.savefig(p, dpi=150)
    print(p)


if __name__ == "__main__":
    main()