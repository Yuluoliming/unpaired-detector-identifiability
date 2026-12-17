# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): what "the kinematics of the background" means, as a picture.

Ziqing (2026-11-28): "what is the kinematics of the background?"
Under the J/psi peak some pairs are not J/psi.  We know how many (the same-sign template gives the count), but
not which ones, so we do not know how THEY are spread in the pair pT, the muon pT, |y|, the opening angle.  The
weight needs the signal's spread in those quantities, i.e. the window's minus the background's.  Two stand-ins
for the background's spread are at hand:
   opposite-sign pairs of the sidebands (mass 2.70-2.90 and 3.30-3.50), or
   same-sign pairs of the window (mass 2.95-3.25).
The figure shows the pair pT of the two stand-ins and of all window pairs, each normalised to 1, for the four
cells with a mean muon pT below 15 GeV (2, 7, 12, 17) and the four above (3, 8, 13, 18).  Pairs above the
trigger steps.  Nothing here depends on the charge of a particular muon.

usage: python -B background_kinematics_figure.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_weights_v4 as V4  # noqa: E402

W1, P2 = V4.W1, V4.P2
GROUPS = (("the four cells with mean muon $p_T$ below 15 GeV", (2, 7, 12, 17), np.arange(20.0, 32.01, 1.0)),
          ("the four cells with mean muon $p_T$ above 15 GeV", (3, 8, 13, 18), np.array([29, 31, 33, 35, 37, 40, 43, 46, 50, 55, 60, 70, 80.0])))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = P2.load_data()
    SS = V4.load_window("dimuon_pairs_ss_v1")
    dab, sab = W1.above(D), W1.above(SS)
    sets = {"all pairs of the window": (D, dab & (D["w"] > 0)), "opposite-sign pairs of the sidebands": (D, dab & (D["w"] < 0)), "same-sign pairs of the window": (SS, sab)}
    res = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    col = {"all pairs of the window": "#8a8983", "opposite-sign pairs of the sidebands": "#184f95", "same-sign pairs of the window": "#c44d1c"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor=surface)
    for ax, (title, cells, edges) in zip(axes, GROUPS):
        ax.set_facecolor(surface)
        res[title] = {}
        for name, (X, base) in sets.items():
            k = base & np.isin(X["cell"], cells)
            pt = X["pt"][k]
            h = np.histogram(pt, bins=edges)[0].astype(np.float64)
            n_in = h.sum()
            share, err = h / n_in / np.diff(edges), np.sqrt(h) / n_in / np.diff(edges)
            res[title][name] = {"pairs": int(k.sum()), "mean_pair_pt": float(pt.mean()), "error_of_the_mean": float(pt.std() / np.sqrt(pt.size)),
                                "mean_softer_muon_pt": float(X["mu_lo"][k].mean()), "mean_abs_y": float(X["absy"][k].mean()), "mean_opening_angle": float(X["dphi"][k].mean())}
            ax.stairs(share, edges, color=col[name], lw=2.0 if name != "all pairs of the window" else 1.4, label="%s (%s pairs, mean %.2f GeV)" % (name, format(int(k.sum()), ","), pt.mean()))
            c = 0.5 * (edges[1:] + edges[:-1])
            if name != "all pairs of the window":
                ax.errorbar(c, share, yerr=err, fmt="none", ecolor=col[name], elinewidth=1.0)
            print("%-48s %-38s pairs %8d ; mean pair pT %.3f +- %.3f ; mean softer muon pT %.3f ; mean |y| %.3f ; mean opening angle %.4f" % (
                title[:48], name, k.sum(), pt.mean(), pt.std() / np.sqrt(pt.size), X["mu_lo"][k].mean(), X["absy"][k].mean(), X["dphi"][k].mean()))
        ax.set_yscale("log")
        ax.set_xlabel("pair $p_T$ [GeV]")
        ax.set_ylabel("share of the pairs per GeV")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", frameon=False, fontsize=8.8)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink)
    fig.suptitle("J/$\\psi$ data, pairs above the trigger steps: two stand-ins for how the background under the peak is spread in the pair $p_T$.\n"
                 "Probe of 2026-11-28, not to be quoted.", x=0.01, ha="left", fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(HERE, "background_kinematics_figure.png"), dpi=125, facecolor=surface)
    with open(os.path.join(HERE, "background_kinematics_figure.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
