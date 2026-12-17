# -*- coding: utf-8 -*-
"""Figure for kwin_tail_free.py: where the four moving parameters land, and which rows pay for it."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = json.load(open(os.path.join(HERE, "kwin_tail_free.json"), encoding="utf-8"))
R = D["runs"]
RUNS = (("base", "no amplitude (adopted)", "0.35"),
        ("A", r"A: $t\,\Delta_c$, $t$ = %.2f $\pm$ %.2f" % (R["A"]["amp"][0], R["A"]["amp_sigma"][0]), "tab:blue"),
        ("B", r"B: flat, $u$ = %.1f $\pm$ %.1f MeV" % (R["B"]["amp"][0], R["B"]["amp_sigma"][0]), "tab:red"),
        ("A_floor0p5", r"A, 0.5 MeV floor: $t$ = %.2f $\pm$ %.2f" % (R["A_floor0p5"]["amp"][0],
                                                                    R["A_floor0p5"]["amp_sigma"][0]), "tab:green"))
IDX = (0, 6, 1, 7)
fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.3))
for j, (tag, lab, col) in enumerate(RUNS):
    y = [R[tag]["theta_over_prior"][k] for k in IDX]
    e = [R[tag]["sigma_over_prior"][k] for k in IDX]
    ax[0].errorbar(np.arange(4) + 0.18 * (j - 1.5), y, yerr=e, fmt="o", color=col, capsize=3, label=lab)
ax[0].axhline(0.0, color="0.6", lw=0.8)
for s in (-1.0, 1.0):
    ax[0].axhline(s, color="0.8", lw=0.8, ls="--")
ax[0].set_xticks(np.arange(4))
ax[0].set_xticklabels([D["names"][k] for k in IDX])
ax[0].set_ylabel("fitted value / prior width (dashed: one prior width)")
ax[0].set_title(r"J/$\psi$ fit, free amplitude on the model's window mean")
ax[0].legend(fontsize=7, loc="lower right")
keys = ("control", "win_count", "win_mean", "win_var", "win_charge", "tail", "prior")
labs = ("control bins", "window count", "window mean", "window variance", "window charge", "tail row", "priors")
x = np.arange(len(keys))
for j, (tag, col) in enumerate((("A", "tab:blue"), ("B", "tab:red"))):
    d = [R[tag]["blocks"][k] - R["base"]["blocks"][k] for k in keys]
    ax[1].bar(x + 0.38 * (j - 0.5), d, 0.36, color=col,
              label="%s: total %+.1f" % (tag, R[tag]["chi2_sol"] - R["base"]["chi2_sol"]))
ax[1].axhline(0.0, color="0.4", lw=0.8)
ax[1].set_xticks(x)
ax[1].set_xticklabels(labs, rotation=30, ha="right", fontsize=8)
ax[1].set_ylabel(r"change of $\chi^2$ in the block, against no amplitude")
ax[1].set_title("which rows gain and which pay")
ax[1].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "low_mass_tail_free.png")
fig.savefig(out, dpi=200)
print("wrote", out)
