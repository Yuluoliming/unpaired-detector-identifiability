# -*- coding: utf-8 -*-
"""Figure for kfsr.py: where the J/psi model's low-mass tail comes from.

(a) the core-minus-wide-window interval, per cell, for the gun itself (FSR only), the gun through the kernel at the
    fitted theta (kcore2) and the data (kcore);
(b) the window and core means relative to the J/psi pole for the same three samples -- the data's core sits above
    the pole while both model stages sit below it.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "fsr_tail.png")
POLE = 3.0969

g = json.load(open(os.path.join(HERE, "kfsr.json"), encoding="utf-8"))
c1 = json.load(open(os.path.join(HERE, "kcore.json"), encoding="utf-8"))
c2 = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))
order = [str(r["cell"]) for r in c1["cells"]]
d_iv = dict(zip(order, c1["splits"]["core_minus_wide_per_cell_MeV"]))
d_wide = {str(r["cell"]): r["wide_mean"] for r in c1["cells"]}
d_core = {str(r["cell"]): r["core40"]["mean_bg_sub"] for r in c1["cells"]}
cells = sorted(g["cells"], key=int)
gun_iv = [g["cells"][k]["interval_MeV"] for k in cells]
ker_iv = [c2["cells"][k]["core_minus_wide_model_MeV"] for k in cells]
dat_iv = [d_iv[k] for k in cells]
gun_wide = [1e3 * (g["cells"][k]["mean_window"] - POLE) for k in cells]
gun_core = [1e3 * (g["cells"][k]["mean_core"] - POLE) for k in cells]
ker_wide = [1e3 * (c2["cells"][k]["model_wide"] - POLE) for k in cells]
ker_core = [1e3 * (c2["cells"][k]["model_core"] - POLE) for k in cells]
dat_wide = [1e3 * (d_wide[k] - POLE) for k in cells]
dat_core = [1e3 * (d_core[k] - POLE) for k in cells]

fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.2))
x = np.arange(len(cells))
w = 0.26
for i, (vals, lab, col) in enumerate([(gun_iv, "gun itself (FSR only)", "#8B5CF6"),
                                     (ker_iv, "gun through the kernel", "#3B82F6"),
                                     (dat_iv, "data", "#EF4444")]):
    ax[0].bar(x + (i - 1) * w, vals, w, label=lab, color=col)
ax[0].set_xticks(x)
ax[0].set_xticklabels(cells)
ax[0].set_xlabel("cell")
ax[0].set_ylabel("core minus wide-window mean (MeV)")
ax[0].set_title("(a) the tail: the gun has 2.4 MeV, the kernel adds the |eta| growth")
ax[0].legend(frameon=False)
ax[0].grid(axis="y", alpha=0.25)

for i, (vals, col) in enumerate([(gun_wide, "#8B5CF6"), (gun_core, "#C4B5FD")]):
    pass
ax[1].axhline(0.0, color="0.3", lw=1.0)
for vals, lab, col, mk in [(dat_wide, "data, window", "#EF4444", "s"), (dat_core, "data, core", "#FCA5A5", "^"),
                           (ker_wide, "kernel, window", "#3B82F6", "o"), (ker_core, "kernel, core", "#93C5FD", "v"),
                           (gun_wide, "gun, window", "#8B5CF6", "D"), (gun_core, "gun, core", "#C4B5FD", "P")]:
    ax[1].plot(np.arange(len(cells)), vals, marker=mk, color=col, label=lab, lw=1.2, ms=5)
ax[1].set_xticks(np.arange(len(cells)))
ax[1].set_xticklabels(cells)
ax[1].set_xlabel("cell")
ax[1].set_ylabel("mean mass minus the pole (MeV)")
ax[1].set_title("(b) the data's core sits above the pole, the model's two stages below it")
ax[1].legend(frameon=False, fontsize=8, ncol=2)
ax[1].grid(alpha=0.25)

fig.suptitle("The J/psi model's low-mass tail: 2.4 MeV in the gun, 1.7 to 7.0 through the kernel, 7.0 to 9.5 in the data", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
os.makedirs(os.path.dirname(FIG), exist_ok=True)
fig.savefig(FIG, dpi=130)
print("wrote", FIG)
