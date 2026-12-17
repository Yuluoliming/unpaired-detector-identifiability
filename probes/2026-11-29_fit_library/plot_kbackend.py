# -*- coding: utf-8 -*-
"""Model (kernel, theta = 0) against the data's background-subtracted window moments, and the twelve derivatives."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)
CMP = json.load(open(os.path.join(HERE, "kbackend_vs_data.json")))
BGS = json.load(open(os.path.join(HERE, "kbackend_bg_subtracted.json")))
DER = json.load(open(os.path.join(HERE, "ktheta_full.json")))
NAMES = ["a", "kappa", "c", "s", "d", "eps"]
CELLS = {"Z": (4, 8, 9, 13, 14, 19), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.8))
for col, res in enumerate(("Z", "J")):
    tag = "Z -> mu mu" if res == "Z" else "J/psi -> mu mu"
    keys = ["%s_%d" % (res, c) for c in CELLS[res]]
    cells = [str(c) for c in CELLS[res]]
    x = np.arange(len(keys))
    dmean = [CMP[k]["model"][1] - CMP[k]["data"][1] for k in keys]
    rvar = []
    for c in cells:
        sv = BGS[res][c]["signal_var_implied"]
        mv = BGS[res][c]["model_var"]
        rvar.append(mv / sv - 1.0 if (sv == sv and sv > 0) else np.nan)
    rvar = np.array(rvar)
    ax = axes[0, col]
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.plot(x, dmean, "o-", color="tab:blue")
    ax.set_xticks(x); ax.set_xticklabels(cells)
    ax.set_xlabel("cell"); ax.set_ylabel("model mean - data mean [GeV]")
    ax.set_title(tag + ": the model window mean sits high")
    ax2 = ax.twinx()
    ax2.axhline(0.0, color="0.5", lw=0.8, ls=":")
    ax2.plot(x, rvar * 100.0, "s--", color="tab:red")
    ax2.set_ylabel("model var / data signal var - 1  [%]", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    if res == "J":
        ax2.set_ylim(-5, 25)
    else:
        ax2.set_ylim(-18, 6)
    mat = np.zeros((len(CELLS[res]), len(NAMES)))
    for j in range(len(NAMES)):
        dd = DER["res"][res]["d"][str(j)]
        for i, c in enumerate(cells):
            mat[i, j] = dd[str(c)]["mean"]
    ax = axes[1, col]
    vmax = np.nanmax(np.abs(mat))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES)
    ax.set_yticks(range(len(CELLS[res]))); ax.set_yticklabels(cells)
    ax.set_xlabel("parameter (muons with |eta| < 1.2)"); ax.set_ylabel("cell")
    ax.set_title("d(window mean)/d(parameter), " + res + ", barrel group [GeV per unit]")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
fig.suptitle("Kernel world at theta = 0: the model window moments against the data's signal, and their slopes")
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(FIG, "model_vs_data.png")
fig.savefig(out, dpi=140)
print("wrote", out)
