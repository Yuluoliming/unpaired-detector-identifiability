# -*- coding: utf-8 -*-
"""Figure: what the Z's excess at 97-101 GeV is and is not (probe; reads the stored products, fits nothing).

Reads rn_z_wing_in_variance.json, rn_z_regions_network.json, rn_z_wing_by_run.json.
usage: python -B plot_rn_wing.py -> figures/2026-12-04_remaining_nonclosure/z_wing_what_it_is_not.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-04_remaining_nonclosure")
BLUE, ORANGE, GREEN, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
L = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
V, N, R = L("rn_z_wing_in_variance.json"), L("rn_z_regions_network.json"), L("rn_z_wing_by_run.json")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.4), layout="constrained")


def style(a, title):
    a.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)


# A: pairs per 1 GeV bin
a = ax[0, 0]
pb = V["cells_4_plus_9_excess_pairs_per_bin"]
x = np.array(pb["bin_low_edge_GeV"]) + 0.5
e, s = np.array(pb["excess"]), np.array(pb["error"])
inw = (x > 97) & (x < 101)
a.axvspan(97, 101, color=BAND, lw=0)
a.bar(x[~inw], e[~inw], width=0.84, color=MUTE, label="other bins")
a.bar(x[inw], e[inw], width=0.84, color=ORANGE, label="97 to 101 GeV")
a.errorbar(x, e, yerr=s, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
a.axhline(0, color=INK2, lw=0.8)
a.axvline(101, color=INK, lw=1.0, ls=(0, (4, 3)))
a.text(101.15, -1500, "upper edge of the\nfrozen window", fontsize=8, color=INK2, va="bottom")
a.set_xlabel("dimuon mass (GeV), 1 GeV bins")
a.set_ylabel("data signal minus model signal (pairs)")
a.set_xticks(range(93, 107))
a.legend(frameon=False, fontsize=8, loc="upper right")
style(a, "A  Too many pairs in four bins: +2,057 ± 266 at 97 to 101 GeV\n    (cells 4 + 9: mean |eta| < 1.2, mean pT > 40 GeV; model with c = s = 0)")

# B: the same region with ten response models
a = ax[0, 1]
names = [("zh", "twelve parameters, c = s = 0"), ("V1", "twelve parameters of kbase3, simulated map"), ("V0", "kernel with simulated map, no parameter"),
         ("B", "bare kernel, no map, no field"), ("N", "network route: fields, 2.0 sigma68"), ("N15", "network route: 1.5 sigma68"),
         ("N25", "network route: 2.5 sigma68"), ("Nfz", "network route: frozen window"), ("Noff", "network route: no direction term"),
         ("Nold", "network route: old prior of the scale")]
yy = np.arange(len(names))[::-1]
val = np.array([100 * (N["models"][k]["sums"]["4+9"]["97-101"][0] - 1) for k, _ in names])
err = np.array([100 * N["models"][k]["sums"]["4+9"]["97-101"][1] for k, _ in names])
a.axvline(0, color=INK2, lw=0.8)
a.errorbar(val, yy, xerr=err, fmt="o", ms=6, color=BLUE, ecolor=INK2, elinewidth=1.0, capsize=2.5)
for v, y, (k, _) in zip(val, yy, names):
    a.text(v + 0.62, y, "%+.2f %%   chi2 %.0f" % (v, N["models"][k]["chi2_five"]), va="center", fontsize=8, color=INK2)
a.set_yticks(yy)
a.set_yticklabels([n for _, n in names], fontsize=8)
a.set_xlim(-0.6, 6.4)
a.set_xlabel("data signal / model signal - 1 at 97 to 101 GeV, cells 4 + 9 (%)")
a.set_title("B  The excess does not depend on the response model\n    (chi2 of the five cells' spectra, 300 bins)", loc="left", fontsize=10, color=INK, pad=8)
a.grid(axis="x", color=GRID, lw=0.8)
a.set_axisbelow(True)

# C: the window variance
a = ax[1, 0]
cells = ["4", "9", "14", "8", "13"]
lab = {"4": "cell 4\n|eta|<0.6\npT>40", "9": "cell 9\n0.6-1.2\npT>40", "14": "cell 14\n1.2-1.8\npT>40", "8": "cell 8\n0.6-1.2\npT 15-40", "13": "cell 13\n1.2-1.8\npT 15-40"}
xs = np.arange(len(cells))
for off, key, col, name, mk in ((-0.2, "R_81_101", ORANGE, "frozen window 81 to 101 GeV", "o"),
                                (0.0, "R_81_101_with_97_101_replaced_by_the_model", BLUE, "the same, bins 97 to 101 taken from the model", "s"),
                                (0.2, "R_85_97", GREEN, "window 85 to 97 GeV", "D")):
    v = np.array([V["cells"][c][key][0] for c in cells])
    er = np.array([V["cells"][c]["R_81_101"][1] if key != "R_85_97" else V["cells"][c][key][1] for c in cells])
    a.errorbar(xs + off, v, yerr=er, fmt=mk, ms=6, color=col, ecolor=INK2, elinewidth=0.9, capsize=2, label=name)
a.axhline(1.0, color=INK2, lw=0.8)
a.set_xticks(xs)
a.set_xticklabels([lab[c] for c in cells], fontsize=8)
a.set_ylabel("variance of the mass, data signal / model")
a.legend(frameon=False, fontsize=8, loc="upper right")
style(a, "C  The open Z variance rows of cells 4 and 9 are those pairs\n    (60 % and 84 % of the excess of the window variance)")

# D: by run
a = ax[1, 1]
t = np.array(R["tenths_of_the_data_in_run_order"], float)
sh = R["totals"]["share_wing_over_peak"]
xi = np.arange(1, t.shape[0] + 1)
a.axhline(100 * sh, color=INK2, lw=0.9, ls=(0, (4, 3)))
a.text(10.35, 100 * sh + 0.012, "all runs\n%.3f %%" % (100 * sh), fontsize=8, color=INK2, va="bottom")
a.errorbar(xi, 100 * t[:, 2], yerr=100 * t[:, 3], fmt="o", ms=6, color=BLUE, ecolor=INK2, elinewidth=0.9, capsize=2)
a.set_xticks(xi)
a.set_xticklabels(["%d\n%d" % (r0, r1) for r0, r1 in t[:, :2].astype(int)], fontsize=6.5)
a.set_xlim(0.4, 11.6)
a.set_xlabel("tenths of the data in order of run number (first and last run)")
a.set_ylabel("pairs at 97-101 / pairs at 89-93 (%)")
pg = R["per_group"]
style(a, "D  It is there in the whole data taking, not in a few runs\n    (%d runs or run groups: chi2 %.0f / %d, largest %+.1f errors)" % (pg["groups"], pg["chi2"], pg["ndf"], pg["largest_pull"]))

os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "z_wing_what_it_is_not.png")
fig.savefig(p, dpi=150)
print(p)
