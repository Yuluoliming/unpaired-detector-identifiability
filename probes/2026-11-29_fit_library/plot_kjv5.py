"""The v5 weight recipe against the J/psi mean rows.

Left: shift of the model window mean when the model pool is weighted with the v5 recipe instead of the
old step4 one (same cached rows, same kernel, stride 2).  Shaded band: the mean row counting width
(0.09 to 0.44 MeV, kfit.py); dashed line: the measured floor the fit adds in quadrature (2.67 MeV).
Right: ratio of window variances.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
HERE = os.path.join(ROOT, "probes", "2026-11-29_fit_library")
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
d = json.load(open(os.path.join(HERE, "kjv5_moments.json"), encoding="utf-8"))
cells = [c for c in sorted(d["cells"], key=int) if np.isfinite(d["cells"][c]["dmean_MeV"])]
dm = np.array([d["cells"][c]["dmean_MeV"] for c in cells])
vr = np.array([d["cells"][c]["var_ratio"] for c in cells])
print("cells", cells)
print("dmean", np.round(dm, 3).tolist())
print("ratio", np.round(vr, 4).tolist())
print("max |dmean| %.3f MeV, max |ratio-1| %.4f" % (np.abs(dm).max(), np.abs(vr - 1).max()))
FLOOR = 2.67
fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.7))
x = np.arange(len(cells))
ax[0].axhspan(0.09, 0.44, color="#94A3B8", alpha=0.25, lw=0)
ax[0].text(0.02, 0.74, "floor the fit adds: %.2f MeV (off this scale)" % FLOOR, transform=ax[0].transAxes, fontsize=7.8, color="#B91C1C")
ax[0].bar(x, dm, color="#3B82F6", width=0.62)
ax[0].axhline(0.0, color="#1F2937", lw=0.8)
for i, v in enumerate(dm):
    ax[0].annotate("%.2f" % v, (i, v), textcoords="offset points", xytext=(0, 4 if v >= 0 else -12),
                   ha="center", fontsize=8.5, clip_on=True)
ax[0].set_xticks(x); ax[0].set_xticklabels(cells)
ax[0].set_xlabel("J/psi cell"); ax[0].set_ylabel("model window mean shift [MeV]")
ax[0].set_title("(a) the recipe moves the model mean by at most %.2f MeV" % np.abs(dm).max(), fontsize=10.5)
ax[0].set_ylim(-0.35, 0.35)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax[0].legend(handles=[Patch(facecolor="#94A3B8", alpha=0.25, label="mean row width, 0.09-0.44 MeV"),
                      ], fontsize=7.6, loc="upper right")
ax[1].axhline(0.0, color="#1F2937", lw=0.9)
ax[1].bar(x, vr - 1.0, color="#8B5CF6", width=0.62)
for i, v in enumerate(vr):
    ax[1].annotate("%.3f" % v, (i, v - 1.0), textcoords="offset points", xytext=(0, 4 if v >= 1 else -12),
                   ha="center", fontsize=8.5, clip_on=True)
ax[1].set_xticks(x); ax[1].set_xticklabels(cells)
ax[1].set_xlabel("J/psi cell"); ax[1].set_ylabel("window variance ratio v5 / step4")
ax[1].set_title("(b) the variances follow to %.1f per cent" % (100 * np.abs(vr - 1).max()), fontsize=10.5)
ax[1].set_ylim(-0.06, 0.06)
fig.suptitle("The v5 weight recipe is not what the J/psi fit is missing: it moves the model window mean by at most 0.10 MeV", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = os.path.join(FIG, "weight_recipe_lever.png")
fig.savefig(out, dpi=200)
print("saved", out)