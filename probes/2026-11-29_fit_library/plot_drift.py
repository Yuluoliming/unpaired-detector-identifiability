# -*- coding: utf-8 -*-
"""Draw the whitening-refresh trajectories recorded by drift.py."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(OUT, exist_ok=True)

d = json.load(open(os.path.join(HERE, "drift_trace.json")))
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
for col, res in enumerate(("Z", "J")):
    c = d["cells"][res]
    truth = c["truth"]
    for row, (key, lab, ylab) in enumerate((
            ("s", "resolution scale s", "s"),
            ("a", "mass shift a [GeV]", "a"))):
        ax = axes[row][col]
        for scheme, style in (("plain", "-o"), ("outer", "-s")):
            tr = np.array(c[scheme])
            x = tr[:, 0] if scheme == "plain" else tr[:, 0] * 4      # outer rounds cost ~4 plain iterations
            y = tr[:, 3] if key == "s" else tr[:, 2]
            ax.plot(x, y, style, ms=3, lw=1.2, label=("refresh every iteration" if scheme == "plain"
                                                      else "converged inner, refresh outer"))
        ax.axhline(truth[key], color="0.55", ls="--", lw=1.0, label="injected truth")
        ax.set_xlabel("iteration (plain) / outer round x4 (inner-outer)")
        ax.set_ylabel(ylab + (" [GeV]" if key == "a" else ""))
        ax.set_title("%s: %s" % (("Z" if res == "Z" else "J/psi"), lab))
        ax.grid(alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(fontsize=8, loc="best")
fig.suptitle("The whitening-refresh Gauss-Newton never settles: K8's fitter at its iteration cap (one toy)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "drift.png"), dpi=150)
print("written", os.path.join(OUT, "drift.png"))
