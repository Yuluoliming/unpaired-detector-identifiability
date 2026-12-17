# -*- coding: utf-8 -*-
"""Pull widths of a and s, the two whitening schemes, T=200 (ka2_schemes.json)."""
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

d = json.load(open(os.path.join(HERE, "ka2_schemes.json")))
labels = [("Z", "frozen"), ("Z", "refr"), ("J", "frozen"), ("J", "refr")]
names = {"frozen": "frozen at start", "refr": "refreshed every iteration"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, key, title in ((axes[0], "pull_a_width", "a (mass shift)"), (axes[1], "pull_s_width", "s (resolution scale)")):
    vals = [d["cells"][r][s][key] for r, s in labels]
    x = np.arange(len(labels))
    colors = ["#2b6cb0" if s == "frozen" else "#dd6b20" for _, s in labels]
    ax.bar(x, vals, color=colors, width=0.6)
    ax.axhspan(0.90, 1.10, color="0.75", alpha=0.5, zorder=0)
    ax.axhline(1.0, color="0.2", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%s" % ("Z" if r == "Z" else "J/psi", names[s]) for r, s in labels], fontsize=8)
    ax.set_ylabel("pull width")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, "%.2f" % v, ha="center", fontsize=8)
fig.suptitle("The fit library on the K8 toy family (T=%d): pull widths, grey band = the known-answer line" % d["T"])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pull_widths.png"), dpi=150)
print("written", os.path.join(OUT, "pull_widths.png"))
