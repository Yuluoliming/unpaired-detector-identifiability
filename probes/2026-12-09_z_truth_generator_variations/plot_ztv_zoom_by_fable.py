# -*- coding: utf-8 -*-
"""Zoom of ztv_shifts.png on the variations that are settings one could argue for (probe; written by Fable, 2026-12-09).
Reads ztv.json only.  F4 (no QED shower, a control) and F5 (Vincia; the generator program's bookkeeping fails there)
are left out; their sizes are printed in the title of the figure."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Z = json.load(open(os.path.join(HERE, "ztv.json"), encoding="utf-8"))["shifts"]
TAGS = [("A0", "nominal,\nnew seeds"), ("F1", "alphaEM\nfixed"), ("F2", "shower\ncutoff 5e-4"), ("F3", "ME correction\noff"),
        ("P1", "CTEQ6L1"), ("P2", "NNPDF2.3\nQED"), ("P3", "NNPDF3.1\nluxQED"), ("M1", "MPI on")]
CELLS = ["4", "8", "9", "13", "14"]
COL = {"4": "#1b9e77", "8": "#d95f02", "9": "#7570b3", "13": "#e7298a", "14": "#66a61e"}
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
for a, (key, title) in zip(ax, (("unw", "unweighted"), ("wgt", "weight A x T x U"))):
    a.axhspan(6.6 - 1.9, 6.6 + 1.9, color="0.85", zorder=0, label="full-simulation generator minus ours,\nafter the width convention: +6.6 +- 1.9 MeV")
    a.axhline(0.0, color="0.4", lw=0.8)
    for i, (t, lab) in enumerate(TAGS):
        S = Z[t].get(key)
        if S is None:
            continue
        for j, c in enumerate(CELLS):
            r = S[c]["R1"]
            a.errorbar(i - 0.3 + 0.1 * j, r["shift_MeV"], r["err_MeV"], fmt="o", ms=3.5, color=COL[c], lw=1, label=("cell %s" % c) if i == 0 else None)
        r = S["all5"]["R1"]
        a.errorbar(i + 0.32, r["shift_MeV"], r["err_MeV"], fmt="s", ms=6, color="k", lw=1.5, capsize=3, label="all five cells" if i == 0 else None)
    a.set_xticks(range(len(TAGS)))
    a.set_xticklabels([l for _, l in TAGS], fontsize=8)
    a.set_title("Window mean of the mass after radiation, 81-101 GeV: %s" % title, fontsize=10)
    a.grid(alpha=0.3)
ax[0].set_ylabel("variation minus ZTG1-r  [MeV]")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, ncol=7, loc="lower center", frameon=False)
fig.suptitle("Z truth: one generator setting changed at a time (PYTHIA 8.318; errors = scatter over 1e6-event jobs).  Probe; switches, not 1-sigma variations.\n"
             "Left out: no QED shower (+434 MeV, control) and Vincia (-344 MeV; the generator program's photon bookkeeping fails there, not usable)", fontsize=9)
fig.tight_layout(rect=(0, 0.1, 1, 0.93))
out = os.path.join(HERE, "..", "..", "figures", "2026-12-09_z_truth_generator_variations", "ztv_plausible_variations.png")
fig.savefig(out, dpi=130)
print("wrote", os.path.normpath(out))
